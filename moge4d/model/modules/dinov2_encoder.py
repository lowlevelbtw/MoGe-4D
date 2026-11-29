from typing import *
from numbers import Number
import importlib
import itertools
import functools
import sys
from copy import deepcopy, copy
import os
import math

import torch
from torch import Tensor, LongTensor
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.varlen import varlen_attn

from .dinov2.models.vision_transformer import DinoVisionTransformer
from .dinov2.layers.attention import Attention
from .dinov2.layers.block import Block
from .rope import TimeRoPE, apply_rope_half
from .utils import wrap_module_with_gradient_checkpointing, unwrap_module
from .varlen import VarlenMeta


class GlobalBlock(Block):
    "Altered DINOv2 block that runs attention across all tokens"
    def forward(self, x: Tensor, varlen: VarlenMeta | None = None, rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
        original_shape = x.shape
        if x.ndim == 3:
            # x: (T, N, C) -> (1, T * N, C) 
            x = x.flatten(0, 1).unsqueeze(0)
        else:
            # x: (N_total, C) -> (1, N_total, C)
            x = x.unsqueeze(0)
        if rope is not None:
            rope_cos, rope_sin = rope
            rope_cos = rope_cos.expand(original_shape[:-1]).reshape(x.shape[:-1])
            rope_sin = rope_sin.expand(original_shape[:-1]).reshape(x.shape[:-1])
            rope = (rope_cos, rope_sin)
        x = super().forward(x, varlen=None, rope=rope)
        x = x.reshape(original_shape)
        return x


def replace_block_with_global_(block: Block) -> GlobalBlock:
    block.__class__ = GlobalBlock
    return block


class DINOv2Encoder(nn.Module):
    """Wrapped DINOv2 encoder.
    - Supports global attention by replacing specified blocks with GlobalBlock.
    - Supports multiple special tokens by replicating the cls_token.
    - Supports nested list input by padding tokens and using padding masks.
    - Support gradient checkpointing.
    """
    backbone: DinoVisionTransformer
    image_mean: Tensor
    image_std: Tensor
    dim_features: int

    def __init__(
        self, 
        backbone: str, 
        global_layers: Sequence[int], 
        time_rope: dict | None = None,
        end_layer: int | None = None,
        num_cls_tokens: int = 1,
    ):
        super(DINOv2Encoder, self).__init__()

        self.global_layers = global_layers
        # Use DINOv2 backbone loader to construct the backbone
        self.backbone_name = backbone
        self.backbone_loader = getattr(importlib.import_module(".dinov2.hub.backbones", __package__), backbone)
        self.backbone = self.backbone_loader(pretrained=False)
        if end_layer is not None:
            self.backbone.blocks = self.backbone.blocks[:end_layer]

        self.dim_features = self.backbone.embed_dim
        self.num_cls_tokens = num_cls_tokens
        self.num_prefix_tokens = self.num_cls_tokens + self.backbone.num_register_tokens

        # Overwrite original single cls_token and pos_embed
        self.backbone.cls_token = nn.Parameter(torch.zeros(1, num_cls_tokens, self.backbone.embed_dim)) 
        self.backbone.pos_embed = nn.Parameter(torch.zeros(1, num_cls_tokens + self.backbone.num_register_tokens + self.backbone.num_patches, self.backbone.embed_dim))
        self.backbone.num_cls_tokens = num_cls_tokens

        if time_rope is not None:
            self.time_rope = TimeRoPE(**time_rope, dim=self.backbone.embed_dim // self.backbone.num_heads)

        # Replace specified blocks with GlobalBlock to support global attention
        for i in global_layers:
            self.backbone.blocks[i] = replace_block_with_global_(self.backbone.blocks[i])

        # Store image normalization stats as buffers. Image normalization is done in this module
        self.register_buffer("image_mean", Tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("image_std", Tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    
    def init_weights(self, pretrained_backbone: DinoVisionTransformer | None = None, pretrained_path: str | os.PathLike | None = None):
        if pretrained_backbone is None:
            pretrained_backbone = self.backbone_loader(pretrained=True, pretrained_path=pretrained_path)
        
        self.backbone.cls_token.data.copy_(pretrained_backbone.cls_token)
        self.backbone.pos_embed.data[:, :self.num_cls_tokens, :].copy_(pretrained_backbone.pos_embed[:, :1, :])
        self.backbone.pos_embed.data[:, self.num_cls_tokens:, :].copy_(pretrained_backbone.pos_embed[:, 1:, :])
        pretrained_state_dict = pretrained_backbone.state_dict()
        del pretrained_state_dict["cls_token"], pretrained_state_dict["pos_embed"]
        self.backbone.load_state_dict(pretrained_state_dict, strict=False)

    def enable_gradient_checkpointing(self):
        for i in range(len(self.backbone.blocks)):
            wrap_module_with_gradient_checkpointing(self.backbone.blocks[i])

    def tokenize(self, images: Tensor | list[Tensor], token_shapes: tuple[int, int] | list[tuple[int, int]]) -> tuple[Tensor, VarlenMeta | None]:
        """Patchify and embed 0~1 RGB image to tokens. Layout follows ``images``:

        - ``images`` a ``(B, 3, H, W)`` Tensor: returns dense batched
          ``(tokens (B, N, D), None)`` for the SDPA path.
        - ``images`` a list of ``(3, H, W)`` tensors: returns packed
          ``(tokens (N_total, D), VarlenMeta)`` for varlen attention.
        """
        return self.backbone.tokenize(images, token_shapes, self.image_mean, self.image_std)
    
    def build_time_rope(self, times: Tensor, varlen: VarlenMeta | None) -> tuple[Tensor, Tensor]:
        """Build per-token time rotary embeddings.

        Returns ``(cos, sin)``

        - Packed (``varlen`` given): expand to ``(N_total, Dh // 2)``
        - Batched (``varlen is None``): unsequeeze to the ``(T, 1, Dh // 2)`` shape to match the per-frame token layout.
        """
        rope_cos, rope_sin = self.time_rope(times)  # each (T, Dh // 2)

        if varlen is None:
            rope_cos = rope_cos[:, None, :]  # (T, 1, Dh // 2)
            rope_sin = rope_sin[:, None, :]  # (T, 1, Dh // 2)
        else:
            rope_cos = rope_cos.repeat_interleave(varlen.seqlens_t, dim=0)  # (N_total, Dh // 2)
            rope_sin = rope_sin.repeat_interleave(varlen.seqlens_t, dim=0)

        return rope_cos, rope_sin

    def forward(
        self, 
        images: Tensor | list[Tensor], 
        times: Tensor | None = None, 
        token_shapes: tuple[int, int] | list[tuple[int, int]] = None, 
        layers: Sequence[int] = None,
    ) -> tuple[list[Tensor], VarlenMeta | None]:
        layers = [i % len(self.backbone.blocks) for i in layers]
        layers_set = set(layers)

        tokens, varlen = self.tokenize(images, token_shapes)
        batched = varlen is None

        # Prepare time RoPE (one cos/sin per token) if applicable. Batched
        # tokens are (B, N, D) with a uniform per-frame token count N.
        if hasattr(self, "time_rope") and times is not None:
            time_rope = self.build_time_rope(times, varlen)
        else:
            time_rope = None

        # Forward pass to extract features
        extracted_features = {}
        for idx, block in enumerate(self.backbone.blocks):
            tokens = block(tokens, varlen, 
                           rope=time_rope if isinstance(block, GlobalBlock) else None)
            if idx in layers_set:
                extracted_features[idx] = tokens

        # Gather extracted features in requested order.
        intermediate_features = [extracted_features[idx] for idx in layers]

        return intermediate_features, varlen

    def extract_cls_tokens(self, feature: Tensor, varlen: VarlenMeta | None = None) -> Tensor:
        """Extract the per-frame cls tokens ``(B, num_cls_tokens, D)`` from a raw
        layer feature (one entry returned by :meth:`forward`).

        The prefix layout is ``[cls (num_cls_tokens), register (num_register),
        patch]``, so the cls tokens are the first ``num_cls_tokens`` of each
        frame's prefix (registers, which follow, are excluded).

        - Batched (``varlen is None``): ``feature`` is ``(B, N, D)`` with the
          prefix first -> ``feature[:, :num_cls_tokens]``.
        - Packed (``varlen`` given): ``feature`` is ``(N_total, D)`` with the
          prefix at each segment start -> gather ``cu_seqlens[b] + k``.
        """
        num_cls = self.num_cls_tokens
        if varlen is None:
            return feature[:, :num_cls]
        seg_starts = varlen.cu_seqlens[:-1]
        offsets = torch.arange(num_cls, dtype=seg_starts.dtype, device=feature.device)
        gather = (seg_starts[:, None] + offsets[None, :]).reshape(-1)
        return feature.index_select(0, gather).unflatten(0, (seg_starts.shape[0], num_cls))


    
