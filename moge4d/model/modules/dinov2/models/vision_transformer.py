# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

# References:
#   https://github.com/facebookresearch/dino/blob/main/vision_transformer.py
#   https://github.com/rwightman/pytorch-image-models/tree/master/timm/models/vision_transformer.py
import os
from functools import partial
from itertools import chain
import math
import logging
from typing import Sequence, Tuple, Union, Callable, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.nn.init import trunc_normal_

from ..layers import Mlp, PatchEmbed, SwiGLUFFNFused, Attention, Block
from ...varlen import VarlenMeta


def named_apply(fn: Callable, module: nn.Module, name="", depth_first=True, include_root=False) -> nn.Module:
    if not depth_first and include_root:
        fn(module=module, name=name)
    for child_name, child_module in module.named_children():
        child_name = ".".join((name, child_name)) if name else child_name
        named_apply(fn=fn, module=child_module, name=child_name, depth_first=depth_first, include_root=True)
    if depth_first and include_root:
        fn(module=module, name=name)
    return module


class BlockChunk(nn.ModuleList):
    def forward(self, x):
        for b in self:
            x = b(x)
        return x


class DinoVisionTransformer(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        ffn_bias=True,
        proj_bias=True,
        drop_path_rate=0.0,
        drop_path_uniform=False,
        init_values=None,  # for layerscale: None or 0 => no layerscale
        embed_layer=PatchEmbed,
        act_layer=nn.GELU,
        block_fn=Block,
        ffn_layer="mlp",
        block_chunks=1,
        num_register_tokens=0,
        interpolate_antialias=False,
        interpolate_offset=0.1,
    ):
        """
        Args:
            img_size (int, tuple): input image size
            patch_size (int, tuple): patch size
            in_chans (int): number of input channels
            embed_dim (int): embedding dimension
            depth (int): depth of transformer
            num_heads (int): number of attention heads
            mlp_ratio (int): ratio of mlp hidden dim to embedding dim
            qkv_bias (bool): enable bias for qkv if True
            proj_bias (bool): enable bias for proj in attn if True
            ffn_bias (bool): enable bias for ffn if True
            drop_path_rate (float): stochastic depth rate
            drop_path_uniform (bool): apply uniform drop rate across blocks
            weight_init (str): weight init scheme
            init_values (float): layer-scale init values
            embed_layer (nn.Module): patch embedding layer
            act_layer (nn.Module): MLP activation layer
            block_fn (nn.Module): transformer block class
            ffn_layer (str): "mlp", "swiglu", "swiglufused" or "identity"
            block_chunks: (int) split block sequence into block_chunks units for FSDP wrap
            num_register_tokens: (int) number of extra cls tokens (so-called "registers")
            interpolate_antialias: (str) flag to apply anti-aliasing when interpolating positional embeddings
            interpolate_offset: (float) work-around offset to apply when interpolating positional embeddings
        """
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)

        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
        self.n_blocks = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.num_cls_tokens = 1
        self.num_register_tokens = num_register_tokens
        self.interpolate_antialias = interpolate_antialias
        self.interpolate_offset = interpolate_offset

        self.patch_embed = embed_layer(img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        self.num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, self.num_cls_tokens, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_cls_tokens + self.num_patches, embed_dim))
        assert num_register_tokens >= 0
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim)) if num_register_tokens else None
        )

        if drop_path_uniform is True:
            dpr = [drop_path_rate] * depth
        else:
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule

        if ffn_layer == "mlp":
            ffn_layer = Mlp
        elif ffn_layer == "swiglufused" or ffn_layer == "swiglu":
            ffn_layer = SwiGLUFFNFused
        elif ffn_layer == "identity":
            def f(*args, **kwargs):
                return nn.Identity()

            ffn_layer = f
        else:
            raise NotImplementedError

        blocks_list = [
            block_fn(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                proj_bias=proj_bias,
                ffn_bias=ffn_bias,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                act_layer=act_layer,
                ffn_layer=ffn_layer,
                init_values=init_values,
            )
            for i in range(depth)
        ]
        if block_chunks > 0:
            self.chunked_blocks = True
            chunked_blocks = []
            chunksize = depth // block_chunks
            for i in range(0, depth, chunksize):
                # this is to keep the block index consistent if we chunk the block list
                chunked_blocks.append([nn.Identity()] * i + blocks_list[i : i + chunksize])
            self.blocks = nn.ModuleList([BlockChunk(p) for p in chunked_blocks])
        else:
            self.chunked_blocks = False
            self.blocks = nn.ModuleList(blocks_list)

        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()

        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))

        self.init_weights()
    
    def init_weights(self):
        trunc_normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=1e-6)
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=1e-6)
        named_apply(init_weights_vit_timm, self)

    # --- MoGe4D fast batched tokenize path ---------------------------------
    # The originals above are kept for backward compatibility with `forward_features`
    # and any third-party caller. MoGe4D wrappers (`DINOv2Encoder`, `DINOv2QuerierDeep`)
    # use the methods below, which:
    #   * accept a (possibly heterogeneous) batch of raw [0, 1] RGB images with
    #     per-image target token shapes (in patches);
    #   * collapse the per-image python loop in three places: F.interpolate is
    #     batched per unique (src_pixel_shape, tgt_token_shape) group;
    #     ``patch_embed`` runs ONCE over all images regardless of size by
    #     unfolding to (N_total_patches, 3*p*p) and using F.linear with the
    #     conv weight flattened (equivalent to the Conv2d when stride==kernel and
    #     ``patch_embed.norm`` is Identity); pos_embed is interpolated once per
    #     unique tgt token shape.
    #   * return ``(tokens, seqlens, seqlens_t, cu_seqlens, max_seqlen)`` where
    #     ``tokens`` is packed ``(N_total, D)``, ``seqlens`` is a python
    #     ``list[int]`` of per-image sequence lengths (incl. prefix),
    #     ``seqlens_t`` is the int32 ``(B,)`` tensor counterpart,
    #     ``cu_seqlens`` is the int32 ``(B + 1,)`` cumulative-seqlens tensor
    #     expected by ``torch.nn.attention.varlen.varlen_attn``, and
    #     ``max_seqlen`` is the per-batch max segment length.

    def interpolate_patch_pos_embed(self, h: int, w: int) -> torch.Tensor:
        """Interpolate the patch portion of ``pos_embed`` to a (h, w) grid.

        Returns shape ``(h * w, D)`` cast back to ``pos_embed.dtype``.
        """
        pos_embed = self.pos_embed
        D = pos_embed.shape[-1]
        # Slice that works for both the stock pos_embed (1, num_cls + num_patches, D)
        # and MoGe4D's enlarged pos_embed (1, num_cls + num_register + num_patches, D).
        offset = self.num_cls_tokens + (self.register_tokens.shape[1] if self.register_tokens is not None and pos_embed.shape[1] > self.num_cls_tokens + self.num_patches else 0)
        M = int(round(self.num_patches ** 0.5))
        patch_pos = pos_embed[:, offset:offset + self.num_patches, :].float()  # (1, M*M, D)
        patch_pos = patch_pos.unflatten(1, (M, M)).permute(0, 3, 1, 2)         # (1, D, M, M)
        patch_pos = F.interpolate(
            patch_pos, size=(h, w), mode="bicubic", align_corners=False, antialias=False,
        )                                                                       # (1, D, h, w)
        return patch_pos.permute(0, 2, 3, 1).reshape(h * w, D).to(pos_embed.dtype)

    def tokenize(
        self,
        images: Union[torch.Tensor, List[torch.Tensor]],
        token_shapes: Union[Tuple[int, int], List[Tuple[int, int]]],
        image_mean: torch.Tensor,
        image_std: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[VarlenMeta]]:
        """Batched patchify + pos-embed for heterogeneous images.

        The output layout follows the input type, chosen directly by the caller:

        - ``images`` a ``(B, 3, H, W)`` tensor (``token_shapes`` a single
          ``(h, w)``): returns a dense batched ``(B, num_prefix + P, D)`` tensor
          with ``varlen`` ``None`` (the SDPA path).
        - ``images`` a list of ``(3, H_i, W_i)`` tensors (``token_shapes`` a list
          of per-image ``(h_i, w_i)``): returns packed ``(N_total, D)`` plus a
          :class:`VarlenMeta` describing the per-image segmentation, even when
          all images happen to share a size.

        ``image_mean`` / ``image_std`` must be broadcastable to ``(1, 3, 1, 1)``.

        Flatten-patch + F.linear is exact-equivalent to the Conv2d-based
        ``patch_embed`` only when ``patch_embed.norm`` is Identity, which is
        asserted here.
        """
        assert isinstance(self.patch_embed.norm, nn.Identity), (
            "DinoVisionTransformer.tokenize requires patch_embed.norm to be "
            "Identity (the flatten-patch + F.linear path assumes no post-conv norm)."
        )
        p = self.patch_size
        num_cls = self.num_cls_tokens
        proj = self.patch_embed.proj

        # cls + register prefix (constant across images), shared by both layouts.
        cls_with_pos = self.cls_token + self.pos_embed[:, :num_cls, :]       # (1, num_cls, D)
        if self.register_tokens is not None:
            prefix = torch.cat([cls_with_pos, self.register_tokens], dim=1)  # (1, num_prefix, D)
        else:
            prefix = cls_with_pos
        prefix_flat = prefix.squeeze(0)                                      # (num_prefix, D)
        num_prefix = prefix_flat.shape[0]

        # ---- Batched shortcut: a (B, 3, H, W) Tensor with one shared token_shape.
        # The whole batch is uniform, so patchify / project / add-pos run on the
        # dense tensor directly (no unbind, no per-image grouping) and we return
        # the dense (B, num_prefix + P, D) layout for the SDPA path.
        if isinstance(images, torch.Tensor):
            assert isinstance(token_shapes, tuple) and len(token_shapes) == 2, (
                "DinoVisionTransformer.tokenize: when `images` is a Tensor, "
                "`token_shapes` must be a single (h, w) tuple, not a list of tuples."
            )
            B, h, w = images.shape[0], int(token_shapes[0]), int(token_shapes[1])
            batch = F.interpolate(images, (h * p, w * p), mode="bilinear", align_corners=False, antialias=False)
            batch = (batch - image_mean) / image_std
            # (B, 3, h*p, w*p) -> (B, h, w, 3, p, p) -> (B, h*w, 3*p*p) in (c, dy, dx) order.
            patches = (
                batch.unflatten(-2, (h, p)).unflatten(-1, (w, p))
                .permute(0, 2, 4, 1, 3, 5).reshape(B, h * w, 3 * p * p)
            )
            feats = F.linear(patches, proj.weight.flatten(1), proj.bias)                 # (B, h*w, D)
            feats = feats + self.interpolate_patch_pos_embed(h, w).to(feats.dtype)
            tokens = torch.cat([prefix.expand(B, -1, -1), feats], dim=1)                 # (B, num_prefix + P, D)
            return tokens, None

        # ---- Packed path: per-image list, possibly heterogeneous shapes ----
        images_list = list(images)
        shapes_list = [tuple(s) for s in token_shapes]
        B = len(images_list)

        # ---- Phase 1: per (src_pixel_shape, tgt_token_shape) batched resize+norm+unfold.
        # Output per image: (h_i*w_i, 3*p*p) patch vectors, in canonical (c, dy, dx) order.
        per_image_patches: List[Optional[torch.Tensor]] = [None] * B
        g1: dict = {}
        for i, (img, ts) in enumerate(zip(images_list, shapes_list)):
            g1.setdefault((tuple(img.shape), ts), []).append(i)
        for (src_shape, (h, w)), idxs in g1.items():
            H_tgt, W_tgt = h * p, w * p
            batch = torch.stack([images_list[i] for i in idxs], dim=0)  # (G, 3, H_in, W_in)
            batch = F.interpolate(
                batch, (H_tgt, W_tgt), mode="bilinear", align_corners=False, antialias=False,
            )
            batch = (batch - image_mean) / image_std
            # (G, 3, h*p, w*p) -> (G, h, w, 3, p, p) -> (G, h*w, 3*p*p) in (c, dy, dx) order
            patches = (
                batch
                .unflatten(-2, (h, p))
                .unflatten(-1, (w, p))
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(len(idxs), h * w, 3 * p * p)
            )
            for g_idx, orig_i in enumerate(idxs):
                per_image_patches[orig_i] = patches[g_idx]

        # ---- Phase 2: Concat all patches & patch_embed.proj with a single F.linear
        sizes = [t.shape[0] for t in per_image_patches]               # h_i*w_i per image
        all_patches = torch.cat(per_image_patches, dim=0)             # (N_total, 3*p*p)
        all_patches = F.linear(all_patches, proj.weight.flatten(1) , proj.bias)  # (N_total, D)

        # ---- Prepare per-shape pos_embed (one bicubic interpolate per unique target shape).
        unique_shapes = set(shapes_list)
        patch_pos_by_shape = {
            ts: self.interpolate_patch_pos_embed(*ts).to(all_patches.dtype) for ts in unique_shapes
        }

        # ---- Phase 3: add pos and assemble packed tokens.
        # One cat over 2B views (prefix, feats, prefix, feats, ...).
        pos_per_patch = torch.cat([patch_pos_by_shape[shapes_list[b]] for b in range(B)], dim=0)
        all_patches = all_patches + pos_per_patch                                         # (N_total_patches, D)
        tokens = torch.cat(
            list(chain.from_iterable((prefix_flat, f) for f in all_patches.split(sizes, dim=0))),
            dim=0,
        )                                                                                  # (N_total, D)

        seqlens = [num_prefix + s for s in sizes]
        return tokens, VarlenMeta(seqlens=seqlens, device=tokens.device)



def init_weights_vit_timm(module: nn.Module, name: str = ""):
    """ViT weight initialization, original timm impl (for reproducibility)"""
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def vit_small(patch_size=16, num_register_tokens=0, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=Attention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )
    return model


def vit_base(patch_size=16, num_register_tokens=0, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=Attention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )
    return model


def vit_large(patch_size=16, num_register_tokens=0, **kwargs):
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=Attention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )
    return model


def vit_giant2(patch_size=16, num_register_tokens=0, **kwargs):
    """
    Close to ViT-giant, with embed-dim 1536 and 24 heads => embed-dim per head 64
    """
    model = DinoVisionTransformer(
        patch_size=patch_size,
        embed_dim=1536,
        depth=40,
        num_heads=24,
        mlp_ratio=4,
        block_fn=partial(Block, attn_class=Attention),
        num_register_tokens=num_register_tokens,
        **kwargs,
    )
    return model
