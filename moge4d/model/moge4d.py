from typing import *
from numbers import Number
from functools import partial
from pathlib import Path
import importlib
import os
import math

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import torch.utils
import torch.utils.checkpoint
import torch.amp
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d
from huggingface_hub import hf_hub_download

from .base import MoGe4DModelBase, InferenceSessionBase
from .modules.mlp import MLP
from .modules.varlen import VarlenMeta
from .modules.conv_stack import ConvStack
from .modules.utils import (
    wrap_module_with_gradient_checkpointing, unwrap_module, wrap_module_with_autocast
)
from .utils import (
    concat_uv_map, reassemble_sequence_to_map, pad_feature_pyramid
)
from ..utils.geometry_torch import (
    recover_focal_shift, recover_shared_focal_shifts,
    recover_shift_with_known_focal, exponetial_vector_remap
)
from ..utils.torch_utils import (
    make_explicit_dependency, pad_map, unpad_map
)
from ..utils.toolbox import timeit


class MoGe4DModel(MoGe4DModelBase):

    """Predict scene geometry and motion from source/target queries over an image sequence."""

    _HEAD_OUTPUT_CHANNELS = {
        'point_map_allo_head': 3,
        'point_map_ego_head': 3,
        'tangent_map_head': 12,
        'aux_mask_head': 5,
    }

    if TYPE_CHECKING:
        from .modules.dinov2_encoder import DINOv2Encoder
        from .modules.dinov2_querier import DINOv2Querier
        context_encoder: DINOv2Encoder
        query_encoder: DINOv2Querier   
        scale_head: MLP

    def __init__(
        self, 
        context_encoder: dict[str, Any],
        query_encoder: dict[str, Any],
        bridges: Optional[list[tuple[int, int]]],
        neck: dict[str, Any],
        tangent_map_head: dict[str, Any] = None,
        aux_mask_head: dict[str, Any] = None,
        scale_head: dict[str, Any] = None,
        covisibility_head: dict[str, Any] = None,
        num_tokens_context: list[int] | None = None,
        num_tokens_query: list[int] = [1200, 3600],
        up_direction_head: dict[str, Any] | None = None,
        *,
        point_map_allo_head: dict[str, Any] | None,
        point_map_ego_head: dict[str, Any] | None = None,
    ):
        super().__init__()
        if up_direction_head is not None and up_direction_head['dims'][-1] != 3:
            raise ValueError("up_direction_head must output 3 channels")

        self.num_tokens_context = [1200, 3600] if num_tokens_context is None else num_tokens_context
        self.num_tokens_query = num_tokens_query

        if context_encoder['backbone'].startswith("dinov2"):
            from .modules.dinov2_encoder import DINOv2Encoder as Encoder
        else:
            raise NotImplementedError(f"Unsupported backbone: {context_encoder['backbone']}")

        if query_encoder['backbone'].startswith("dinov2"):
            from .modules.dinov2_querier import DINOv2Querier as Querier
        else:
            raise NotImplementedError(f"Unsupported backbone: {query_encoder['backbone']}")

        num_cls_tokens = 1 + int(scale_head is not None) + int(covisibility_head is not None) + int(up_direction_head is not None)
        self.context_encoder = Encoder(
            **context_encoder,
            num_cls_tokens=num_cls_tokens,
        )
        self.query_encoder = Querier(**query_encoder)
        # Match bridge outputs to the features consumed before each cross-attention layer.
        required_querier_input_indices = tuple(idx - 1 for idx in self.query_encoder.cross_layer_indices)
        if bridges is not None:
            bridge_encoder_indices, bridge_querier_indices = zip(*bridges)
            assert required_querier_input_indices == bridge_querier_indices, \
                f"Each bridge target layer index must match corresponding querier cross attention layer index - 1. Expected {required_querier_input_indices}, got {bridge_querier_indices}."

            from .modules.bridge import Bridge
            self.bridge_indices = [tuple(b) for b in bridges]
            self.bridges = nn.ModuleList([Bridge(self.context_encoder.dim_features, self.query_encoder.backbone.embed_dim) for _ in self.bridge_indices])
            self.extract_encoder_layers = bridge_encoder_indices
        else:
            assert self.context_encoder.backbone_name == self.query_encoder.backbone_name, "If no bridges are used, encoder and querier must share the same backbone."
            self.extract_encoder_layers = required_querier_input_indices

        self.neck = ConvStack(**neck)
        if tangent_map_head is not None:
            self.tangent_map_head = ConvStack(**tangent_map_head)
        if aux_mask_head is not None:
            self.aux_mask_head = ConvStack(**aux_mask_head)

        # Reserve the first CLS token for the backbone and assign one to each auxiliary head.
        cls_token_count = 1
        if scale_head is not None:
            self.scale_token_index = cls_token_count
            cls_token_count += 1
            self.scale_head = MLP(**scale_head)
        if covisibility_head is not None:
            self.covisibility_token_index = cls_token_count
            cls_token_count += 1
            self.COVISIBILITY_CORRELATION_GROUPS = 64
            self.COVISIBILITY_CORRELATION_DIM = 32
            self.covisibility_proj = nn.Linear(self.context_encoder.dim_features, self.COVISIBILITY_CORRELATION_GROUPS * self.COVISIBILITY_CORRELATION_DIM)
            self.covisibility_head = MLP(**covisibility_head)
        if up_direction_head is not None:
            self.up_direction_token_index = cls_token_count
            cls_token_count += 1
            self.up_direction_head = MLP(**up_direction_head)
        assert cls_token_count == self.context_encoder.num_cls_tokens

        if point_map_allo_head is not None:
            self.point_map_allo_head = ConvStack(**point_map_allo_head)
        if point_map_ego_head is not None:
            self.point_map_ego_head = ConvStack(**point_map_ego_head)

        for head_name, expected_channels in self._HEAD_OUTPUT_CHANNELS.items():
            head = getattr(self, head_name, None)
            if head is not None and head.dim_out[-1] != expected_channels:
                raise ValueError(f"{head_name} must output {expected_channels} channels, got {head.dim_out[-1]!r}")

    def enable_mixed_precision(self, mode: Literal['bf16', 'fp16', 'none'] = 'bf16', inference: bool = False):
        """Enable or disable mixed-precision computation without changing parameter storage.

        Point-map heads disable autocast by default to preserve local geometry precision.
        With `inference=True`, they use fp16 even in bf16 mode.
        Each call replaces the previous wrappers; `mode='none'` removes them.
        Calling this after `convert_precision` raises RuntimeError.

        Parameters
        ----------
        - `mode`:
            - `'bf16'`: use bfloat16 autocast outside the point-map heads.
            - `'fp16'`: use float16 autocast outside the point-map heads.
            - `'none'`: remove the installed autocast wrappers.
        - `inference`: use fp16 autocast for point-map heads; ignored when `mode='none'`.
        """
        if getattr(self, '_precision_converted', False):
            raise RuntimeError(
                "enable_mixed_precision() cannot be called after convert_precision(); "
                "parameters have already been cast in-place and the autocast wrappers must stay."
            )

        for handle in getattr(self, '_autocast_handles', []):
            handle.remove()
        self._autocast_handles = []

        if mode == 'none':
            return

        if mode == 'bf16':
            low_dtype = torch.bfloat16
        elif mode == 'fp16':
            low_dtype = torch.float16
        else:
            raise ValueError(f"Unsupported mixed precision mode: {mode!r}. Expected 'bf16', 'fp16', or 'none'.")

        for name, dtype in self._precision_dtype_by_name(low_dtype, inference=inference).items():
            module = getattr(self, name, None)
            if module is None:
                continue
            for sub in self._modules_to_wrap(module):
                handle = wrap_module_with_autocast(sub, device_type='cuda', dtype=dtype)
                self._autocast_handles.append(handle)

    def convert_precision(self, mode: Literal['bf16', 'fp16'] = 'bf16'):
        """Reduce model storage precision for lower-memory execution.

        Convert floating-point parameters and buffers to bf16 or fp16, except in point-map heads and normalization layers.
        Starting from an fp32 model therefore keeps these parameters in fp32.
        Conversion loses the original parameter precision and prevents later calls to `enable_mixed_precision`.

        Parameters
        ----------
        - `mode`:
            - `'bf16'`: cast floating-point storage outside the skipped layers to bfloat16.
            - `'fp16'`: cast the same storage to float16.
        """
        if mode == 'bf16':
            low_dtype = torch.bfloat16
        elif mode == 'fp16':
            low_dtype = torch.float16
        else:
            raise ValueError(f"Unsupported precision mode: {mode!r}. Expected 'bf16' or 'fp16'.")

        for handle in getattr(self, '_autocast_handles', []):
            handle.remove()
        self._autocast_handles = []

        for name, dtype in self._precision_dtype_by_name(low_dtype).items():
            module = getattr(self, name, None)
            if module is None:
                continue
            if dtype != torch.float32:
                self._cast_module_skip_norms(module, dtype)
            for sub in self._modules_to_wrap(module):
                handle = wrap_module_with_autocast(sub, device_type='cuda', dtype=dtype)
                self._autocast_handles.append(handle)

        self._precision_converted = True

    @staticmethod
    def _cast_module_skip_norms(module: nn.Module, dtype: torch.dtype) -> None:
        """Cast floating-point parameters and buffers in-place, leaving normalization layers unchanged."""
        norm_types: tuple[type, ...] = (
            nn.LayerNorm,
            nn.GroupNorm,
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
        )
        if hasattr(nn, 'RMSNorm'):
            norm_types = norm_types + (nn.RMSNorm,)

        for sub in module.modules():
            if isinstance(sub, norm_types):
                continue
            for p in sub.parameters(recurse=False):
                if p.is_floating_point():
                    p.data = p.data.to(dtype=dtype)
            for b in sub.buffers(recurse=False):
                if b.is_floating_point():
                    b.data = b.data.to(dtype=dtype)

    @staticmethod
    def _precision_dtype_by_name(low_dtype: torch.dtype, inference: bool = False) -> dict[str, torch.dtype]:
        """Define the per-module precision policy shared by computation and storage conversion."""
        return {
            'context_encoder': low_dtype,
            'query_encoder': low_dtype,
            'bridges': low_dtype,
            'neck': low_dtype,
            'point_map_allo_head': torch.float16 if inference else torch.float32,
            'point_map_ego_head': torch.float16 if inference else torch.float32,
            'tangent_map_head': low_dtype,
            'aux_mask_head': low_dtype,
            'scale_head': low_dtype,
            'up_direction_head': low_dtype,
            'covisibility_proj': low_dtype,
            'covisibility_head': low_dtype,
        }

    @staticmethod
    def _modules_to_wrap(module: nn.Module) -> list[nn.Module]:
        """Return the callable modules that need their own autocast context."""
        # Wrap ModuleList children directly because the container has no forward call.
        if isinstance(module, nn.ModuleList):
            return list(module)
        return [module]

    def init_weights(self, pretrained_encoder_backbone_path: str | os.PathLike | None = None, pretrained_querier_backbone_path: str | os.PathLike | None = None, pretrained_bridge_path: str | os.PathLike | None = None):
        """Initialize the context/query backbones and optionally load pretrained bridge weights."""
        self.context_encoder.init_weights(pretrained_path=pretrained_encoder_backbone_path)
        self.query_encoder.init_weights(pretrained_path=pretrained_querier_backbone_path)
        if hasattr(self, 'bridges') and pretrained_bridge_path is not None:
            state_dict = torch.load(pretrained_bridge_path, map_location='cpu')
            for bridge_pair, bridge in zip(self.bridge_indices, self.bridges):
                bridge.load_state_dict(state_dict[tuple(bridge_pair)])

    def enable_gradient_checkpointing(self):
        """Reduce training activation memory by enabling recomputation in the encoders and map decoders."""
        self.context_encoder.enable_gradient_checkpointing()
        self.query_encoder.enable_gradient_checkpointing()
        self.neck.enable_gradient_checkpointing()
        for head in ['tangent_map_head', 'aux_mask_head', 'point_map_allo_head', 'point_map_ego_head']:
            if hasattr(self, head):
                getattr(self, head).enable_gradient_checkpointing()

    def encode_context(self, images: Tensor | list[Tensor], num_tokens: int, times: Tensor | list[float] | None = None) -> Dict[str, Union[Tensor, Any]]:
        """Prepare reusable sequence context for map queries and per-frame predictions.

        A `(T, 3, H, W)` tensor uses batched tokens; a list of `(3, H, W)` tensors uses packed tokens.
        Return encoded features together with the input images and spatial/temporal metadata needed by prediction methods.
        `num_tokens` is the target spatial token count per frame.
        """
        device, dtype = self.device, self.dtype

        batched = isinstance(images, Tensor)

        # Choose token grids near the requested budget while preserving each image's aspect ratio.
        if batched:
            # Use a shared grid for uniform-size tensor inputs.
            H, W = images.shape[-2:]
            ar = W / H
            encoder_token_shapes = (round((num_tokens / ar) ** 0.5), round((num_tokens * ar) ** 0.5))
            original_sizes = [(H, W)] * images.shape[0]
            aspect_ratios = [ar] * images.shape[0]
        else:
            # Use per-image grids for potentially mixed-size list inputs.
            original_sizes = [tuple(img.shape[-2:]) for img in images]
            aspect_ratios = [w / h for h, w in original_sizes]
            encoder_token_shapes = [(round((num_tokens / a) ** 0.5), round((num_tokens * a) ** 0.5)) for a in aspect_ratios]

        if times is not None:
            times = torch.as_tensor(times, dtype=dtype, device=device)
            assert times.shape[0] == len(images), "Length of `times` must match number of input images."
        
        out = {
            "images": images,
            "times": times,
            "original_sizes": original_sizes,
            "token_shapes": encoder_token_shapes,
            "aspect_ratios": aspect_ratios,
        }

        # Extract bridge inputs and final-layer CLS features in one encoder pass.
        features, varlen = self.context_encoder(
            images, 
            times=times,
            token_shapes=encoder_token_shapes, 
            layers=self.extract_encoder_layers + (-1,)
        )
        *intermediate_features, out_features = features

        if hasattr(self, 'bridges'):
            intermediate_features = [bridge(feat) for feat, bridge in zip(intermediate_features, self.bridges)]
        out.update({
            "intermediate_features": intermediate_features,
            "varlen": varlen,
        })

        out["frame_cls_tokens"] = self.context_encoder.extract_cls_tokens(out_features, varlen)

        return out
    
    def predict_up_direction(self, encoded: dict[str, Tensor | Any]) -> Tensor | None:
        """Predict the physical up direction in each frame's camera coordinates.

        Return an fp32 `(N, 3)` tensor of unit vectors, or None without an up-direction head.
        """
        if getattr(self, 'up_direction_head', None) is None:
            return None
        features = encoded['frame_cls_tokens'][:, self.up_direction_token_index]
        return F.normalize(self.up_direction_head(features).float(), dim=-1, eps=1e-6)

    def predict_covisibility(self, encoded: dict[str, Tensor | Any], queries: Tensor | None = None) -> Tensor:
        """Estimate how much scene content is shared by each source/target frame pair.

        Return symmetric scores in [0, 1] as an fp32 `(Q,)` tensor for `(Q, 2)` source/target index pairs,
        or an `(N, N)` matrix for all frame pairs when `queries` is None.
        """
        covisibility_features = self.covisibility_proj(encoded['frame_cls_tokens'][:, self.covisibility_token_index])
        if queries is not None:
            f_a, f_b = covisibility_features.index_select(0, queries.flatten(0, 1))\
                        .reshape((queries.shape[0], queries.shape[1], self.COVISIBILITY_CORRELATION_GROUPS, self.COVISIBILITY_CORRELATION_DIM))\
                        .unbind(1)
            corr = torch.cosine_similarity(f_a, f_b, dim=-1)
        else:
            covisibility_features = covisibility_features.unflatten(-1, (self.COVISIBILITY_CORRELATION_GROUPS, self.COVISIBILITY_CORRELATION_DIM))
            corr = torch.cosine_similarity(
                covisibility_features[:, None, :, :],
                covisibility_features[None, :, :, :], 
                dim=-1
            )
        covisibility = torch.sigmoid(self.covisibility_head(corr).float().squeeze(-1))
        return covisibility

    def predict_scale(self, encoded: dict[str, Tensor | Any]) -> Tensor | None:
        """Estimate per-frame factors for converting predicted geometry to metric scale.

        Return positive factors as an fp32 `(N,)` tensor, or None without a scale head.
        """
        if getattr(self, 'scale_head', None) is None:
            return None
        scale_features = encoded['frame_cls_tokens'][:, self.scale_token_index]
        scale = self.scale_head(scale_features).float().squeeze(-1).exp()
        return scale
    
    def _encode_query(self, encoded: dict[str, Tensor | Any], queries: Tensor, num_tokens: int,
               disable_source_group: bool = False, disable_target_group: bool = False) -> dict[str, Any]:
        """Produce source/target-conditioned features for dense map prediction.

        Return normalized query features and the spatial/layout metadata required by `_decode`.
        Source/target grouped attention sees only the queries supplied to this call.
        Features are batched with `query_varlen=None` for tensor images, or packed with VarlenMeta for lists.
        """
        images = encoded['images']
        intermediate_features = encoded['intermediate_features']
        encoder_varlen = encoded['varlen']
        encoder_aspect_ratios = encoded['aspect_ratios']

        sources = queries[:, 0].tolist()

        token_shapes = [(round((num_tokens / encoder_aspect_ratios[i]) ** 0.5), round((num_tokens * encoder_aspect_ratios[i]) ** 0.5)) for i in sources]
        aspect_ratios = [encoder_aspect_ratios[i] for i in sources]

        # Select source images while preserving the context's batched or packed layout.
        if isinstance(images, Tensor):
            # Batch source images with a shared grid for uniform-size inputs.
            query_images = images.index_select(0, queries[:, 0])   # (Q, 3, H, W)
            query_token_shapes = token_shapes[0]
        else:
            # Keep separate source images and grids for potentially mixed-size inputs.
            query_images = [images[i] for i in sources]
            query_token_shapes = token_shapes

        features, query_varlen = self.query_encoder(
            query_images,
            query_token_shapes,
            intermediate_features,
            queries,
            encoder_varlen=encoder_varlen,
            disable_source_group=disable_source_group,
            disable_target_group=disable_target_group,
        )

        features = F.layer_norm(features, (features.shape[-1],))

        # Share grid metadata across a uniform batch; retain per-query metadata for packed tokens.
        if query_varlen is None:
            token_shapes = token_shapes[0]
            aspect_ratios = aspect_ratios[0]

        return {
            'features': features,
            'query_varlen': query_varlen,
            'token_shapes': token_shapes,
            'aspect_ratios': aspect_ratios,
            'sources': sources,
        }

    @staticmethod
    def _postprocess_point_maps(point_map_allo: Tensor | None, point_map_ego: Tensor | None) -> dict[str, Tensor]:
        """Convert point-head outputs into named xyz maps in network prediction coordinates."""
        outputs = {}
        if point_map_allo is not None:
            outputs['point_map_allo'] = exponetial_vector_remap(point_map_allo.movedim(-3, -1))
        if point_map_ego is not None:
            outputs['point_map_ego'] = exponetial_vector_remap(point_map_ego.movedim(-3, -1))
        return outputs

    @staticmethod
    def _postprocess_tangent_map(tangent_map: Tensor) -> dict[str, Tensor]:
        """Convert tangent-head outputs into paired ego/allo surface tangent maps."""
        # Decode tangent channels in (ego/allo, two tangent directions, xyz) order.
        tangent_maps = tangent_map.movedim(-3, -1).unflatten(-1, (2, 2, 3))
        tangent_map_ego, tangent_map_allo = exponetial_vector_remap(tangent_maps).unbind(-3)
        return {
            'tangent_map_ego': tangent_map_ego,
            'tangent_map_allo': tangent_map_allo,
        }

    @staticmethod
    def _postprocess_aux_mask(aux_mask: Tensor) -> dict[str, Tensor]:
        """Convert auxiliary-head outputs into positive uncertainties and mask probabilities."""
        # Decode negative log-uncertainties for ego/allo and logits for the three shared masks.
        uncertainty_target, uncertainty_source, sky_mask, visibility_mask, dynamic_mask = \
            aux_mask.movedim(-3, -1).unbind(-1)
        return {
            'uncertainty_map_ego': torch.exp(-uncertainty_target),
            'uncertainty_map_allo': torch.exp(-uncertainty_source),
            'sky_mask': torch.sigmoid(sky_mask),
            'visibility_mask': torch.sigmoid(visibility_mask),
            'dynamic_mask': torch.sigmoid(dynamic_mask),
        }

    def _postprocess_decoder_outputs(
        self,
        point_map_allo: Tensor | None,
        point_map_ego: Tensor | None,
        tangent_map: Tensor | None,
        aux_mask: Tensor | None,
    ) -> dict[str, Tensor]:
        """Assemble named prediction maps from the available decoder outputs."""
        outputs = {}
        if point_map_allo is not None or point_map_ego is not None:
            outputs.update(self._postprocess_point_maps(point_map_allo, point_map_ego))
        if tangent_map is not None:
            outputs.update(self._postprocess_tangent_map(tangent_map))
        if aux_mask is not None:
            outputs.update(self._postprocess_aux_mask(aux_mask))
        return outputs

    def _decode(
        self,
        encoded: dict[str, Tensor | Any],
        queried: dict[str, Any],
        return_point_map: bool = True,
        return_tangent_map: bool = True,
        return_aux_masks: bool = True,
        return_as_original_sizes: bool = True,
        *,
        return_point_map_allo: bool | None = None,
        return_point_map_ego: bool | None = None,
    ) -> dict[str, Tensor | list[Tensor]]:
        """Produce the requested geometry and auxiliary maps from encoded query features.

        Return fp32 batched tensors for tensor inputs or per-query lists for list inputs.
        Resize to source-image sizes when requested; otherwise retain decoder output sizes.
        The per-point-head flags override `return_point_map` when provided.
        """
        device, dtype = self.device, self.dtype
        original_sizes = encoded['original_sizes']
        features, query_varlen, token_shapes, aspect_ratios, sources = queried['features'], queried['query_varlen'], queried['token_shapes'], queried['aspect_ratios'], queried['sources']
        batched = isinstance(encoded['images'], Tensor)
        num_prefix_tokens = self.query_encoder.num_prefix_tokens

        # Build one feature pyramid for all decoder heads.
        if batched:
            # Reassemble uniform-size features as a dense batch.
            feature_map = reassemble_sequence_to_map(features, token_shapes, num_prefix_tokens=num_prefix_tokens)
            num_queries, height, width = feature_map.shape[0], token_shapes[0], token_shapes[1]
            feature_pyramid = [feature_map] + [torch.empty((num_queries, 0, height * 2 ** level, width * 2 ** level), dtype=dtype, device=device) for level in range(1, 5)]
            feature_pyramid = [concat_uv_map(feature, aspect_ratios) for feature in feature_pyramid]
            feature_pyramid_padding = [None] * len(feature_pyramid)
        else:
            # Reassemble and pad potentially mixed-size feature maps for convolution.
            feature_map = reassemble_sequence_to_map(list(features.split(query_varlen.seqlens, dim=0)), token_shapes, num_prefix_tokens=num_prefix_tokens)
            feature_pyramid = [feature_map] + [[torch.empty((0, height * 2 ** level, width * 2 ** level), dtype=dtype, device=device) for height, width in token_shapes] for level in range(1, 5)]
            feature_pyramid = [concat_uv_map(feature, aspect_ratios) for feature in feature_pyramid]
            feature_pyramid, feature_pyramid_padding = pad_feature_pyramid(feature_pyramid)

        feature_pyramid[:self.neck.num_stages] = self.neck(feature_pyramid[:self.neck.num_stages], feature_pyramid_padding[:self.neck.num_stages])

        # Select enabled heads, allowing either point map to be requested independently.
        return_point_map_allo = return_point_map if return_point_map_allo is None else return_point_map_allo
        return_point_map_ego = return_point_map if return_point_map_ego is None else return_point_map_ego
        heads = [
            getattr(self, 'point_map_allo_head', None) if return_point_map_allo else None,
            getattr(self, 'point_map_ego_head', None) if return_point_map_ego else None,
            getattr(self, 'tangent_map_head', None) if return_tangent_map else None,
            getattr(self, 'aux_mask_head', None) if return_aux_masks else None,
        ]
        outputs = [head(feature_pyramid[-head.num_stages:], feature_pyramid_padding[-head.num_stages:])[-1].float() if head is not None else None for head in heads]

        if batched:
            # Resize uniform-size outputs together.
            if return_as_original_sizes:
                outputs = [F.interpolate(output, original_sizes[0], mode='bilinear', align_corners=False, antialias=False) if output is not None else None for output in outputs]
            return self._postprocess_decoder_outputs(*outputs)

        # Restore potentially mixed-size outputs separately.
        outputs = [unpad_map(output, feature_pyramid_padding[-1]) if output is not None else None for output in outputs]
        if return_as_original_sizes:
            resize: Callable[[list[Tensor]], list[Tensor]] = lambda maps: [F.interpolate(map_[None], original_sizes[source], mode='bilinear', align_corners=False, antialias=False)[0] for map_, source in zip(maps, sources)]
            outputs = [resize(output) if output is not None else None for output in outputs]
        processed = [self._postprocess_decoder_outputs(*(output[index] if output is not None else None for output in outputs)) for index in range(len(sources))]
        return {name: [query_output[name] for query_output in processed] for name in processed[0]}

    def _query_and_decode(
        self,
        encoded: dict[str, Tensor | Any],
        queries: Tensor,
        num_tokens: int,
        return_point_map: bool = True,
        return_tangent_map: bool = True,
        return_aux_masks: bool = True,
        disable_source_group: bool = False,
        disable_target_group: bool = False,
        return_as_original_sizes: bool = True,
    ) -> dict[str, Tensor | list[Tensor]]:
        """Predict requested maps for one query group from reusable sequence context."""
        queried = self._encode_query(
            encoded, queries, num_tokens,
            disable_source_group=disable_source_group,
            disable_target_group=disable_target_group,
        )
        return self._decode(
            encoded, queried,
            return_point_map=return_point_map,
            return_tangent_map=return_tangent_map,
            return_aux_masks=return_aux_masks,
            return_as_original_sizes=return_as_original_sizes,
        )

    def predict_maps(
        self,
        encoded: dict[str, Tensor | Any],
        queries: Tensor,
        num_tokens: int,
        max_chunk_tokens: int | None = 25600,
        return_point_map: bool = True,
        return_tangent_map: bool = True,
        return_aux_masks: bool = True,
        disable_source_group: bool = False,
        disable_target_group: bool = False,
        return_as_original_sizes: bool = True,
    ):
        """Predict raw geometry, uncertainties, and masks for source/target frame pairs.

        Support memory-limited prediction through query chunking. Grouped attention is confined to each chunk;
        set `max_chunk_tokens=None` to preserve attention across all queries.

        Parameters
        ----------
        - `encoded`: output of `encode_context`.
        - `queries`: integer tensor of shape `(Q, 2)` containing `(source, target)` frame indices.
        - `num_tokens`: target spatial token count per query.
        - `max_chunk_tokens`: token budget used to choose the number of query chunks, or None.
        - `return_point_map`, `return_tangent_map`, `return_aux_masks`: select output head groups.
        - `disable_source_group`, `disable_target_group`: disable the corresponding grouped-attention paths.
        - `return_as_original_sizes`: resize maps to source-image sizes; otherwise retain decoder output sizes.

        Returns
        -------
        A dict of fp32 maps in query order, omitting disabled or unconfigured head outputs.
        Tensor image inputs produce batched tensors; list inputs produce length-Q lists with these per-query shapes:
        - `point_map_allo`, `point_map_ego`: `(H, W, 3)`.
        - `tangent_map_allo`, `tangent_map_ego`: `(H, W, 2, 3)`.
        - `uncertainty_map_allo`, `uncertainty_map_ego`, `sky_mask`, `visibility_mask`, `dynamic_mask`: `(H, W)`.

        Both point maps locate source pixels at target time, in source (`allo`) or target (`ego`)
        prediction coordinates before camera shift/scale recovery. Tangent and uncertainty suffixes follow the same convention.
        Tangent maps predict two surface derivatives, defined at source time as `(dP/du) / z` and `(dP/dv) / z`,
        where P is the source-camera point, z is its depth, and u/v are horizontal/vertical image coordinates in [0, 1].
        These vectors describe the surface at target time; dividing by source depth makes their magnitudes independent of global scene scale.
        """
        num_queries = len(queries)
        if max_chunk_tokens is not None:
            num_chunks = min(num_queries, math.ceil(num_tokens * num_queries / max_chunk_tokens))
        else:
            num_chunks = 1

        if num_chunks == 1:
            return self._query_and_decode(
                encoded, queries, num_tokens,
                return_point_map=return_point_map,
                return_tangent_map=return_tangent_map,
                return_aux_masks=return_aux_masks,
                disable_source_group=disable_source_group,
                disable_target_group=disable_target_group,
                return_as_original_sizes=return_as_original_sizes,
            )

        # Checkpoint contiguous query groups and retain their output order.
        chunk_outputs: dict[str, list] = {}
        previous_chunk_out = None
        for query_indices in np.array_split(np.arange(num_queries), num_chunks):
            if len(query_indices) == 0:
                continue
            q0, q1 = int(query_indices[0]), int(query_indices[-1]) + 1
            chunk_queries = queries[q0:q1]
            chunk_queries_dep, _ = make_explicit_dependency((chunk_queries, previous_chunk_out))
            chunk_out = torch.utils.checkpoint.checkpoint(
                self._query_and_decode,
                encoded,
                chunk_queries_dep,
                num_tokens,
                return_point_map,
                return_tangent_map,
                return_aux_masks,
                disable_source_group,
                disable_target_group,
                return_as_original_sizes,
                use_reentrant=False,
            )
            for k, v in chunk_out.items():
                chunk_outputs.setdefault(k, []).append(v)
            previous_chunk_out = chunk_out

        # Reassemble query order without changing the tensor/list output layout.
        return_dict: dict[str, Tensor | list[Tensor]] = {}
        for k, chunk_values in chunk_outputs.items():
            if isinstance(chunk_values[0], Tensor):
                return_dict[k] = torch.cat(chunk_values, dim=0)
            else:
                return_dict[k] = [x for chunk in chunk_values for x in chunk]
        return return_dict
        
    def forward(
        self, 
        images: list[Tensor] | None = None,
        times: Tensor | list[float] | None = None,
        queries: Tensor = None, 
        intrinsics_queries: Tensor | None = None,
        num_tokens_context: int = None, 
        num_tokens_query: int = None,
        max_tokens_query_chunk: int | None = None,
        disable_source_group: bool = False,
        disable_target_group: bool = False,
        dummy: bool = False
    ) -> Tensor | Dict[str, torch.Tensor]:
        """Provide end-to-end geometry, motion, and auxiliary predictions for training.

        With `dummy=True`, return a zero scalar connected to every nonempty trainable parameter.
        Use `infer` to create a session with camera calibration and world-coordinate outputs.
        """
        if dummy:
            dummy_output = sum(0.0 * p.view(-1)[0].float() for p in self.parameters() if p.requires_grad and p.numel() > 0)
            return dummy_output
        
        encoded = self.encode_context(images, num_tokens=num_tokens_context, times=times)
        
        return_dict = self.predict_maps(encoded, queries, num_tokens=num_tokens_query, max_chunk_tokens=max_tokens_query_chunk,
                                        disable_source_group=disable_source_group, disable_target_group=disable_target_group)
            
        if hasattr(self, 'scale_head'):
            return_dict['scale'] = self.predict_scale(encoded)
        if hasattr(self, 'covisibility_head'):
            return_dict['covisibility'] = self.predict_covisibility(encoded, queries)
        if hasattr(self, 'up_direction_head'):
            return_dict['up_direction'] = self.predict_up_direction(encoded)
        
        return return_dict
    
    @torch.inference_mode()
    def infer(
        self,
        images: Tensor | list[Tensor],
        times: Tensor | list[float] | None = None,
        *,
        num_tokens_context: int | None = None,
        apply_metric_scale: bool = True,
        align_world_direction: bool = True,
        shared_focal: bool | None = None,
        fov: float | Tensor | None = None,
        pose_graph_mode: Literal['rigid', 'similar'] = 'similar',
        pose_graph_robust: bool = False,
        pose_graph_edge_budget: int | None = None,
    ) -> 'InferenceSession':
        """Create a reusable inference session for calibrated geometry and motion queries.

        Encode the input sequence immediately; solve camera calibration and poses only when requested outputs need them.
        By default, use 500 spatial context tokens per frame, matching the visualization CLI.
        Metric scaling and world alignment are fixed options for the session.
        `fov` supplies horizontal FOV in radians, shared or per frame; otherwise focal lengths are estimated.
        """
        return InferenceSession(self, images, times, num_tokens_context=num_tokens_context, apply_metric_scale=apply_metric_scale, align_world_direction=align_world_direction, shared_focal=shared_focal, fov=fov, pose_graph_mode=pose_graph_mode, pose_graph_robust=pose_graph_robust, pose_graph_edge_budget=pose_graph_edge_budget)


def _world_fusion_weight(uncertainty_allo: Tensor, uncertainty_ego: Tensor) -> Tensor:
    """Compute per-pixel weights for fusing allo/ego predictions in world coordinates.

    Return the ego contribution to the blend (0 = allo, 1 = ego).
    """
    # Normalize inverse-variance weights in log space to avoid squaring extreme uncertainties.
    tiny = torch.finfo(uncertainty_allo.dtype).tiny
    return torch.sigmoid(2 * (uncertainty_allo.clamp_min(tiny).log() - uncertainty_ego.clamp_min(tiny).log()))


class InferenceSession(InferenceSessionBase):
    """Provide camera parameters and geometry/motion maps in a consistent coordinate system for one sequence."""

    SHARED_FOCAL_FOV_SPREAD_THRESHOLD_DEGREES = 10.0
    NUM_TOKENS_QUERY_CAMERA = 300
    NUM_TOKENS_QUERY_SUPPORT_FRAME_SELECTION = 300
    POSE_GRAPH_EDGE_BUDGET = 2
    POSE_SOLVER_SAMPLE_SIZE = (32, 32)

    pose_graph_robust = False
    pose_graph_robust_info: dict | None = None

    camera_scales: Tensor
    "Final per-camera factors, including the session's global metric scale."
    camera_shifts: Tensor
    "Offsets in network prediction units: p_camera = (p_raw + camera_shifts) * camera_scales."

    camera_intrinsics: Tensor
    camera_extrinsics: Tensor
    support_frame_indices: list[int] | None
    pose_graph_diagnostics: dict | None
    "The undirected MST and augmented edges selected for the most recent pose graph."

    @torch.inference_mode()
    def __init__(
        self, model: MoGe4DModel, images: Tensor | list[Tensor],
        times: Tensor | list[float] | None = None, num_tokens_context: int | None = None,
        *, apply_metric_scale: bool = True, align_world_direction: bool = True,
        shared_focal: bool | None = None, fov: float | Tensor | None = None,
        pose_graph_mode: Literal['rigid', 'similar'] = 'similar',
        pose_graph_robust: bool = False, pose_graph_edge_budget: int | None = None,
    ):
        for name, enabled in (('apply_metric_scale', apply_metric_scale), ('align_world_direction', align_world_direction)):
            if type(enabled) is not bool:
                raise ValueError(f"{name} must be a bool")
        self._apply_metric_scale = apply_metric_scale
        self._align_world_direction = align_world_direction
        if type(pose_graph_robust) is not bool:
            raise ValueError("pose_graph_robust must be a bool")
        if pose_graph_edge_budget is not None and (type(pose_graph_edge_budget) is not int or pose_graph_edge_budget < 1):
            raise ValueError("pose_graph_edge_budget must be a positive integer or None")
        self.pose_graph_robust = pose_graph_robust
        self.pose_graph_robust_info = None
        if pose_graph_edge_budget is not None:
            self.POSE_GRAPH_EDGE_BUDGET = pose_graph_edge_budget
        self.model = model
        self.images = images
        self.times = times
        self.num_tokens_context = 500 if num_tokens_context is None else num_tokens_context
        self.shared_focal = shared_focal
        if pose_graph_mode not in ('rigid', 'similar'):
            raise ValueError(f"Unsupported pose graph mode: {pose_graph_mode!r}")
        self.pose_graph_mode = pose_graph_mode
        self._focal_shift_solved = False
        self._camera_pose_solved = False
        self.pose_graph_diagnostics = None
        self._metric_scale: Tensor | None = None
        self._up_direction: Tensor | None = None
        if fov is None:
            self.fov = None
        else:
            try:
                self.fov = torch.as_tensor(fov, device=self.device, dtype=torch.float32,).broadcast_to((self.num_frames,))
            except RuntimeError as error:
                raise ValueError(f"fov must be a scalar or have shape ({self.num_frames},)") from error
            if not torch.isfinite(self.fov).all() or not ((self.fov > 0) & (self.fov < torch.pi)).all():
                raise ValueError("fov must contain finite values in the open interval (0, pi)")

        self.encoded_features = self.model.encode_context(
            self.images, 
            times=self.times, 
            num_tokens=self.num_tokens_context
        )
        self.support_frame_indices = None
    
    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype
    
    @property
    def num_frames(self) -> int:
        return len(self.images)

    @property
    def apply_metric_scale(self) -> bool:
        return self._apply_metric_scale

    @property
    def align_world_direction(self) -> bool:
        return self._align_world_direction

    def _get_metric_scale(self) -> Tensor | None:
        """Provide a shared metric scale factor for all geometry in the session.

        Return the cached mean of per-frame predictions, or None when metric scaling is unavailable or disabled.
        """
        if self._metric_scale is None and self.apply_metric_scale:
            predicted_scales = self.model.predict_scale(self.encoded_features)
            if predicted_scales is not None:
                self._metric_scale = predicted_scales.float().mean()
        return self._metric_scale

    def _finalize_camera_pose(self, affine_poses: Tensor) -> None:
        """Apply session calibration, scale, and orientation to the solved camera geometry.

        Accept solver-world-to-prediction transforms and store final camera scales and world-to-camera extrinsics.
        """
        # Recover camera rotations and scales from the solver's uncalibrated affine transforms.
        if self.pose_graph_mode == 'similar':
            scales = 3 ** 0.5 / torch.linalg.norm(affine_poses[:, :3, :3], dim=(1, 2), ord='fro')
            rotations = affine_poses[:, :3, :3] * scales[:, None, None]
        else:
            scales = affine_poses.new_ones(affine_poses.shape[0])
            rotations = affine_poses[:, :3, :3]
        translations = affine_poses[:, :3, 3]
        metric_scale = self._get_metric_scale()
        if metric_scale is not None:
            scales = scales * metric_scale
        if self.align_world_direction:
            # Set world up from the prediction or the average camera up.
            up_camera = self.predict_up_direction(return_tensor=True)
            if up_camera is not None:
                up_world = torch.einsum('nji,nj->i', rotations, up_camera.to(rotations))
            else:
                up_world = -rotations[:, 1, :].sum(0)
            up_world = torch.where(up_world.norm() < 1e-6, up_world.new_tensor([0., 0., 1.]), F.normalize(up_world, dim=0))

            # Project mean forward onto the horizontal plane; a double cross avoids subtractive cancellation near vertical.
            default_forward = torch.where(up_world[0].abs() < up_world[1].abs(), up_world.new_tensor([1., 0., 0.]), up_world.new_tensor([0., 1., 0.]))
            default_forward = F.normalize(default_forward - default_forward.dot(up_world) * up_world, dim=0)
            forward_world = torch.linalg.cross(up_world, torch.linalg.cross(rotations[:, 2, :].sum(0), up_world))
            forward_world = torch.where(forward_world.norm() < 1e-6, default_forward, F.normalize(forward_world, dim=0))

            right_world = torch.linalg.cross(forward_world, up_world)
            rotations = rotations @ torch.stack((right_world, forward_world, up_world), dim=-1)
        
        # Fold the prediction-space shift and final length scale into camera translations.
        self.camera_scales = scales
        self.camera_extrinsics = utils3d.pt.make_affine_matrix(rotations, (translations + self.camera_shifts) * scales[:, None])
        self._camera_pose_solved = True

    @torch.inference_mode()
    def _solve_focal_shift(self) -> Tensor | list[Tensor] | None:
        """Calibrate each camera's projection and the depth offset of its predicted geometry.

        Store normalized intrinsics and prediction-space z shifts for subsequent geometry queries.
        Return the averaged point maps on the first solve, or None if calibration is already cached.
        """
        if self._focal_shift_solved:
            return None

        # Query self maps and average both coordinate predictions for calibration.
        frame_indices = torch.arange(self.num_frames, dtype=torch.int32, device=self.device)
        queries = torch.stack((frame_indices, frame_indices), dim=1)
        raw_maps = self.model.predict_maps(
            self.encoded_features,
            queries,
            num_tokens=self.NUM_TOKENS_QUERY_CAMERA,
            return_point_map=True, return_tangent_map=False, return_aux_masks=True,
            return_as_original_sizes=False,
        )

        aspect_ratios = [image.shape[-1] / image.shape[-2] for image in self.images]
        if isinstance(raw_maps['point_map_ego'], Tensor):
            # Combine uniform-size calibration maps in a batch.
            point_maps = (raw_maps['point_map_ego'] + raw_maps['point_map_allo']) / 2
            uncertainty_maps = (raw_maps['uncertainty_map_ego'] + raw_maps['uncertainty_map_allo']) / 2
            masks = (1 - raw_maps['sky_mask']) / uncertainty_maps.clamp_min(1e-3)
        else:
            # Combine potentially mixed-size calibration maps per frame.
            point_maps = [
                (point_map_ego + point_map_allo) / 2
                for point_map_ego, point_map_allo in zip(
                    raw_maps['point_map_ego'], raw_maps['point_map_allo']
                )
            ]
            masks = [
                (1 - sky_mask) / ((uncertainty_target + uncertainty_source) / 2).clamp_min(1e-3)
                for sky_mask, uncertainty_target, uncertainty_source in zip(
                    raw_maps['sky_mask'],
                    raw_maps['uncertainty_map_ego'],
                    raw_maps['uncertainty_map_allo'],
                )
            ]

        # Solve shifts with fixed FOV, or jointly estimate focal and shift.
        if self.fov is not None:
            fx = utils3d.pt.fov_to_focal(self.fov)
            fy = torch.stack([fx[index] * image.shape[-1] / image.shape[-2] for index, image in enumerate(self.images)])
            shifts = recover_shift_with_known_focal(point_maps, fx, masks, aspect_ratio=aspect_ratios)
            if isinstance(shifts, list):
                shifts = torch.stack(shifts)
        else:
            first_size = tuple(self.images[0].shape[-2:])
            same_image_size = all(tuple(image.shape[-2:]) == first_size for image in self.images)
            if self.shared_focal is True and same_image_size:
                point_map_stack = point_maps if isinstance(point_maps, Tensor) else torch.stack(point_maps, dim=0)
                mask_stack = masks if isinstance(masks, Tensor) else torch.stack(masks, dim=0)
                shared_fx, shared_fy, shifts = recover_shared_focal_shifts(
                    point_map_stack, mask_stack, aspect_ratio=aspect_ratios[0]
                )
                fx = shared_fx.expand(self.num_frames)
                fy = shared_fy.expand(self.num_frames)
            else:
                fx, fy, shifts = recover_focal_shift(point_maps, masks, aspect_ratio=aspect_ratios)
                if isinstance(fx, list):
                    fx = torch.stack(fx)
                    fy = torch.stack(fy)
                    shifts = torch.stack(shifts)

                if self.shared_focal is None and same_image_size:
                    # Refit with a shared focal length when independently estimated FOVs agree.
                    fov_degrees = torch.rad2deg(torch.maximum(
                        utils3d.focal_to_fov(fx.float()),
                        utils3d.focal_to_fov(fy.float()),
                    ))
                    fov_spread = fov_degrees.max() - fov_degrees.min()
                    if fov_spread.item() < self.SHARED_FOCAL_FOV_SPREAD_THRESHOLD_DEGREES:
                        point_map_stack = point_maps if isinstance(point_maps, Tensor) else torch.stack(point_maps, dim=0)
                        mask_stack = masks if isinstance(masks, Tensor) else torch.stack(masks, dim=0)
                        height, width = point_map_stack.shape[1:3]
                        aspect_ratio = width / height
                        diagonal_factor = (1 + aspect_ratio ** 2) ** 0.5
                        initial_focal = (fx * (2 * aspect_ratio / diagonal_factor)).mean()
                        shared_fx, shared_fy, shifts = recover_shared_focal_shifts(
                            point_map_stack,
                            mask_stack,
                            initial_focal=initial_focal,
                            initial_shifts=shifts,
                            aspect_ratio=aspect_ratios[0],
                        )
                        fx = shared_fx.expand(self.num_frames)
                        fy = shared_fy.expand(self.num_frames)

        # Store normalized intrinsics with a centered principal point and prediction-space z offsets.
        zeros = torch.zeros_like(shifts)
        self.camera_intrinsics = utils3d.pt.intrinsics_from_focal_center(fx, fy, 0.5, 0.5)
        self.camera_shifts = torch.stack([zeros, zeros, shifts], dim=-1)
        self._focal_shift_solved = True
        return point_maps

    @torch.inference_mode()
    def _make_covisibility_pose_graph_edges(
        self,
        *,
        min_covisibility: float = 0.1,
    ) -> list[tuple[int, int]]:
        """Select a sparse set of frame pairs to constrain global camera pose estimation.

        Return sorted undirected pairs that connect all frames within the session's edge budget.
        Store selection diagnostics in `pose_graph_diagnostics`.
        """
        n = self.num_frames
        if n <= 1:
            self.pose_graph_diagnostics = {"mst_edges": [], "selected_edges": [], "covisibility": []}
            return []

        # Symmetrize covisibility scores and keep graph conductances positive.
        covis = self.model.predict_covisibility(self.encoded_features)
        covis = covis.to(device='cpu', dtype=torch.float32)
        covis = (0.5 * (covis + covis.mT)).clamp_(1e-6, 1.0).numpy()

        max_edges = self.POSE_GRAPH_EDGE_BUDGET * n
        max_edges = int(min(max(max_edges, n - 1), n * (n - 1) // 2))  # at least a spanning tree

        selected: set[tuple[int, int]] = set()

        # Connect all frames with a maximum-covisibility spanning tree using Prim's algorithm.
        in_tree = np.zeros(n, dtype=bool)
        in_tree[0] = True
        best = covis[0].copy()
        best_from = np.zeros(n, dtype=np.int64)
        for _ in range(n - 1):
            cand = np.where(in_tree, -np.inf, best)
            j = int(np.argmax(cand))
            i = int(best_from[j])
            selected.add((min(i, j), max(i, j)))
            in_tree[j] = True
            upd = (~in_tree) & (covis[j] > best)
            best = np.where(upd, covis[j], best)
            best_from = np.where(upd, j, best_from)

        mst_edges = sorted(selected)
        augmentation_order = []

        conductance = covis.copy()
        np.fill_diagonal(conductance, 0.0)

        # Compute the tree Laplacian pseudoinverse for effective-resistance edge scoring.
        laplacian = np.zeros((n, n), dtype=np.float64)
        for i, j in selected:
            w = conductance[i, j]
            laplacian[i, i] += w
            laplacian[j, j] += w
            laplacian[i, j] -= w
            laplacian[j, i] -= w
        j_over_n = np.full((n, n), 1.0 / n, dtype=np.float64)
        X = np.linalg.inv(laplacian + j_over_n) - j_over_n

        # Restrict augmentation to reliable undirected pairs outside the spanning tree.
        iu, ju = np.triu_indices(n, k=1)
        reliable = covis[iu, ju] >= min_covisibility
        ci, cj = iu[reliable], ju[reliable]
        cw = conductance[ci, cj]
        alive = np.ones(ci.shape[0], dtype=bool)
        for i, j in selected:
            alive &= ~((ci == i) & (cj == j))

        # Add edges by log-determinant gain and update the pseudoinverse with a rank-one correction.
        while len(selected) < max_edges and alive.any():
            x_diag = np.diag(X)
            r_eff = (x_diag[ci] + x_diag[cj] - 2.0 * X[ci, cj]).clip(min=0.0)
            gains = np.where(alive, np.log1p(cw * r_eff), -np.inf)
            best_idx = int(np.argmax(gains))
            if not np.isfinite(gains[best_idx]) or gains[best_idx] <= 0.0:
                break
            i, j, w = int(ci[best_idx]), int(cj[best_idx]), float(cw[best_idx])
            selected.add((i, j))
            augmentation_order.append((i, j))
            alive[best_idx] = False
            u = X[:, i] - X[:, j]
            X = X - np.outer(u, u) * (w / (1.0 + w * (u[i] - u[j])))

        edges = sorted(selected)
        self.pose_graph_diagnostics = {
            "mst_edges": mst_edges,
            "selected_edges": edges,
            "augmentation_order": augmentation_order,
            "covisibility": [float(covis[i, j]) for i, j in edges],
        }
        return edges

    @torch.inference_mode()
    def _solve_camera_pose(self) -> None:
        """Establish a common world coordinate system for all cameras in the session.

        Solve and cache world-to-camera extrinsics and per-camera scales, including the session's calibration,
        metric-scale, and world-orientation settings. Reuse the solution on subsequent calls.
        """
        if self._camera_pose_solved:
            return

        # Recover the camera shifts used by robust weighting and pose finalization.
        self._solve_focal_shift()
        num_frames = self.num_frames

        # Build directed pose edges in both query directions.
        edges = self._make_covisibility_pose_graph_edges()
        edge_queries = sorted(set(edges) | {edge[::-1] for edge in edges})
        edges_tensor = torch.tensor(edge_queries, dtype=torch.int32, device=self.device)
        if not edges:
            # Initialize an identity pose when no relative edges exist.
            self._finalize_camera_pose(torch.eye(4, device=self.device).expand(num_frames, -1, -1))
            return

        edge_stats_batches = []
        inverse_range_sums = []

        def accumulate_moments(points_source: Tensor, points_target: Tensor, weights: Tensor, queries: Tensor) -> None:
            """Collect correspondence statistics needed by the pose optimizer for this edge batch."""
            moments = utils3d.pt.pose_graph_edge_moments(points_source, points_target, weights)
            edge_stats_batches.append(moments)
            if not self.pose_graph_robust:
                return

            # Measure range from each shifted camera origin; guard near-zero ranges symmetrically in local units.
            ranges_source = torch.linalg.vector_norm(points_source + self.camera_shifts[queries[:, 0], None, :], dim=-1)
            ranges_target = torch.linalg.vector_norm(points_target + self.camera_shifts[queries[:, 1], None, :], dim=-1)
            weight_sum = moments[-1]
            rms_source = ((weights * ranges_source.square()).sum(-1) / weight_sum).sqrt()
            rms_target = ((weights * ranges_target.square()).sum(-1) / weight_sum).sqrt()
            ranges_source = torch.maximum(ranges_source, 1e-3 * rms_source[:, None])
            ranges_target = torch.maximum(ranges_target, 1e-3 * rms_target[:, None])
            inverse_range_sums.append(torch.stack(((weights / ranges_source).sum(-1), (weights / ranges_target).sum(-1)), dim=-1))

        max_edge_queries_per_batch = max(num_frames, 64)
        num_edge_query_batches = math.ceil(len(edge_queries) / max_edge_queries_per_batch)
        for edge_queries_batch in edges_tensor.tensor_split(num_edge_query_batches):
            edge_maps = self.model.predict_maps(
                self.encoded_features,
                edge_queries_batch,
                num_tokens=self.NUM_TOKENS_QUERY_CAMERA,
                return_point_map=True, return_tangent_map=False, return_aux_masks=True,
                return_as_original_sizes=False,
            )
            # Weight static, visible, non-sky correspondences by the less certain head's inverse variance.
            if isinstance(edge_maps['point_map_ego'], Tensor):
                # Accumulate uniform-size correspondences in a batch.
                points_source = edge_maps['point_map_allo'].flatten(-3, -2)
                points_target = edge_maps['point_map_ego'].flatten(-3, -2)
                weights = ((1 - edge_maps['dynamic_mask']) * (1 - edge_maps['sky_mask']) * edge_maps['visibility_mask'] / torch.maximum(edge_maps['uncertainty_map_ego'], edge_maps['uncertainty_map_allo']).square()).flatten(-2)
                accumulate_moments(points_source, points_target, weights, edge_queries_batch)
            else:
                # Accumulate mixed-size correspondences per query.
                for index, (points_source, points_target, uncertainty_source, uncertainty_target, dynamic_mask, sky_mask, visibility_mask) in enumerate(zip(
                    edge_maps['point_map_allo'],
                    edge_maps['point_map_ego'],
                    edge_maps['uncertainty_map_allo'],
                    edge_maps['uncertainty_map_ego'],
                    edge_maps['dynamic_mask'],
                    edge_maps['sky_mask'],
                    edge_maps['visibility_mask'],
                )):
                    weights = (1 - dynamic_mask) * (1 - sky_mask) * visibility_mask / torch.maximum(uncertainty_source, uncertainty_target).clamp_min(1e-3).square()
                    accumulate_moments(points_source.flatten(0, 1)[None], points_target.flatten(0, 1)[None], weights.flatten()[None], edge_queries_batch[index:index + 1])

        # Optimize global poses from the edge moments.
        edge_stats = tuple(torch.cat(values, dim=0) for values in zip(*edge_stats_batches))
        if self.pose_graph_robust:
            harmonic_ranges = edge_stats[-1][:, None] / torch.cat(inverse_range_sums)
            affine_poses, robust_weights, info = utils3d.pt.pose_graph_optimization_huber(num_frames, edges_tensor, *edge_stats, harmonic_ranges=harmonic_ranges, threshold=0.3, niter=10, mode=self.pose_graph_mode)
        else:
            affine_poses = utils3d.pt.pose_graph_optimization(num_frames, edges_tensor, *edge_stats, niter=10, mode=self.pose_graph_mode)

        self._finalize_camera_pose(affine_poses)

    @overload
    def predict_up_direction(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[False] = False) -> dict[int, Tensor] | None: ...
    @overload
    def predict_up_direction(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[True]) -> Tensor | None: ...
    @torch.inference_mode()
    def predict_up_direction(self, frames: Iterable[int] | None = None, *, return_tensor: bool = False) -> dict[int, Tensor] | Tensor | None:
        """Return camera-space unit up vectors for selected frames, or None without an up-direction head.

        Return a frame-indexed dict by default, or an `(N, 3)` tensor in requested frame order.
        With `frames=None`, select all frames; tensor output then shares the cached prediction.
        """
        if self._up_direction is None:
            self._up_direction = self.model.predict_up_direction(self.encoded_features)
        if self._up_direction is None:
            return None
        if return_tensor:
            return self._up_direction if frames is None else self._up_direction[torch.tensor(list(frames), dtype=torch.int32, device=self.device)]
        frames = range(self.num_frames) if frames is None else frames
        return {i: self._up_direction[i] for i in frames}

    @overload
    def predict_camera_intrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[False] = False) -> dict[int, Tensor]: ...
    @overload
    def predict_camera_intrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[True]) -> Tensor: ...
    @torch.inference_mode()
    def predict_camera_intrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: bool = False) -> dict[int, Tensor] | Tensor:
        """Return normalized 3x3 camera intrinsics for selected frames, solving calibration if needed.

        Return a frame-indexed dict by default, or an `(N, 3, 3)` tensor in requested frame order.
        With `frames=None`, select all frames; tensor output then shares the cache.
        """
        self._solve_focal_shift()
        if return_tensor:
            return self.camera_intrinsics if frames is None else self.camera_intrinsics[torch.tensor(list(frames), dtype=torch.int32, device=self.device)]
        if frames is None:
            frames = list(range(self.num_frames))
        intrinsics = {i: self.camera_intrinsics[i] for i in frames}
        return intrinsics
    
    @overload
    def predict_camera_extrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[False] = False) -> dict[int, Tensor]: ...
    @overload
    def predict_camera_extrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[True]) -> Tensor: ...
    @torch.inference_mode()
    def predict_camera_extrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: bool = False) -> dict[int, Tensor] | Tensor:
        """Return 4x4 world-to-camera extrinsics for selected frames, solving the pose graph if needed.

        Return a frame-indexed dict by default, or an `(N, 4, 4)` tensor in requested frame order.
        With `frames=None`, select all frames; tensor output then shares the cache.
        """
        frames = list(frames) if frames is not None else None
        if frames == [] and not return_tensor:
            return {}
        self._solve_camera_pose()
        if return_tensor:
            return self.camera_extrinsics if frames is None else self.camera_extrinsics[torch.tensor(frames, dtype=torch.int32, device=self.device)]
        frames = range(self.num_frames) if frames is None else frames
        return {i: self.camera_extrinsics[i] for i in frames}

    @torch.inference_mode()
    def predict_support_frame_indices(self, coverage: float = 0.95, max_support_frames: int | None = None) -> list[int]:
        """Select target frames that together cover the sequence's visible scene content.

        `coverage` sets the target fraction of pixels visible from the selected targets in each remaining frame.
        `max_support_frames` optionally limits the selection size, which can leave the coverage target unmet.
        Return sorted indices; subsequent calls reuse the first selection regardless of arguments.
        """
        if self.support_frame_indices is not None:
            return self.support_frame_indices

        # Seed coverage with visibility to the first frame.
        support_frames = [0]
        frame_indices = torch.arange(self.num_frames, dtype=torch.int32, device=self.device)
        queries = torch.stack((frame_indices, torch.zeros_like(frame_indices)), dim=1)
        raw_maps = self.model.predict_maps(
            self.encoded_features,
            queries,
            num_tokens=self.NUM_TOKENS_QUERY_SUPPORT_FRAME_SELECTION,
            return_tangent_map=False, return_point_map=False, return_aux_masks=True,
        )
        visibility_masks = raw_maps['visibility_mask']

        if isinstance(visibility_masks, Tensor):
            # Track coverage for uniform-size maps in a batch.
            not_yet_covered = frame_indices[1:]
            while not_yet_covered.numel() > 0:
                if max_support_frames is not None and len(support_frames) >= max_support_frames:
                    break

                # Retain frames that have not reached the requested pixel coverage at visibility 0.5.
                candidate_visibility = visibility_masks.index_select(0, not_yet_covered)
                still_uncovered = candidate_visibility.flatten(1).quantile(1. - coverage, dim=1) < 0.5
                not_yet_covered = not_yet_covered[still_uncovered]
                if not_yet_covered.numel() == 0:
                    break

                candidate_visibility = candidate_visibility[still_uncovered]
                # Add the candidate least covered by the current support set.
                new_support_frame = int(not_yet_covered[candidate_visibility.flatten(1).mean(dim=1).argmin()].item())
                support_frames.append(new_support_frame)

                # Merge the new support frame's visibility with the best visibility from previous supports.
                queries = torch.stack((not_yet_covered, torch.full_like(not_yet_covered, new_support_frame)), dim=1)
                new_visibility = self.model.predict_maps(
                    self.encoded_features,
                    queries,
                    num_tokens=self.NUM_TOKENS_QUERY_SUPPORT_FRAME_SELECTION,
                    return_point_map=False, return_tangent_map=False, return_aux_masks=True,
                )['visibility_mask']
                visibility_masks[not_yet_covered] = torch.maximum(candidate_visibility, new_visibility)
        else:
            # Track coverage for mixed-size maps per frame.
            not_yet_covered = list(range(1, self.num_frames))

            while not_yet_covered:
                if max_support_frames is not None and len(support_frames) >= max_support_frames:
                    break

                not_yet_covered = [
                    index for index in not_yet_covered
                    if visibility_masks[index].quantile(1. - coverage).item() < 0.5
                ]
                if not not_yet_covered:
                    break

                # Add the candidate least covered by the current support set.
                new_support_frame = min(not_yet_covered, key=lambda index: visibility_masks[index].mean().item())
                support_frames.append(new_support_frame)

                # Merge support visibility per frame without resizing mixed-size maps.
                queries = torch.tensor([(index, new_support_frame) for index in not_yet_covered], dtype=torch.int32, device=self.device)
                new_visibility = self.model.predict_maps(
                    self.encoded_features,
                    queries,
                    num_tokens=self.NUM_TOKENS_QUERY_SUPPORT_FRAME_SELECTION,
                    return_point_map=False, return_tangent_map=False, return_aux_masks=True,
                )['visibility_mask']
                for batch_index, frame_index in enumerate(not_yet_covered):
                    visibility_masks[frame_index] = torch.maximum(visibility_masks[frame_index], new_visibility[batch_index])

        self.support_frame_indices = support_frames = sorted(support_frames)
        return support_frames

    @torch.inference_mode()
    def predict_maps(
        self,
        queries: Iterable[tuple[int, int]],
        *,
        num_tokens_query: int = 900,
        max_chunk_tokens: int | None = 25600,
        max_chunk_frames: int | None = 256,
        return_point_map_allo: bool = False,
        return_point_map_ego: bool = False,
        return_point_map_world: bool = False,
        return_depth_map: bool = False,
        return_tangent_map_allo: bool = False,
        return_tangent_map_ego: bool = False,
        return_tangent_map_world: bool = False,
        return_normal_map_allo: bool = False,
        return_normal_map_ego: bool = False,
        return_normal_map_world: bool = False,
        return_uncertainty_map: bool = False,
        return_dynamic_mask: bool = False,
        return_visibility_mask: bool = False,
        return_sky_mask: bool = False,
    ) -> dict[tuple[int, int], dict[str, Tensor]]:
        """Provide calibrated geometry, motion, and auxiliary maps for source/target frame pairs.

        `max_chunk_frames` bounds query pairs per outer batch; `max_chunk_tokens` controls inner query chunking.
        Grouped attention is confined to each chunk.

        Returns
        -------
        A dict mapping `(source, target)` pairs to dicts of requested tensors. Repeated pairs share one entry.
        H and W are the source-image dimensions; geometry describes source pixels at target time.
        Points, depths, and absolute uncertainties use the session's fixed length unit.
        Each output is selected by its corresponding `return_*` flag; `return_uncertainty_map` selects all three uncertainties.

        - `point_map_allo`: `(H, W, 3)` points in source-camera coordinates.
        - `point_map_ego`: `(H, W, 3)` points in target-camera coordinates.
        - `point_map_world`: `(H, W, 3)` world points fused from allo/ego predictions with inverse-variance weights.
        - `depth_map`: `(H, W)` target-camera z coordinates from `point_map_ego`.
        - `tangent_map_allo`: `(H, W, 2, 3)` surface derivatives along normalized source-image u/v, divided by source depth, in source-camera axes.
        - `tangent_map_ego`: `(H, W, 2, 3)` tangents with the same definition, in target-camera axes.
        - `tangent_map_world`: `(H, W, 2, 3)` world tangents fused from allo/ego predictions with inverse-variance weights.
        - `normal_map_allo`: `(H, W, 3)` unit surface normals in source-camera axes, from the vertical tangent crossed with the horizontal tangent.
        - `normal_map_ego`: `(H, W, 3)` unit surface normals derived from target-camera tangents.
        - `normal_map_world`: `(H, W, 3)` unit surface normals derived from fused world tangents.
        - `uncertainty_map_allo`: `(H, W)` absolute uncertainty of the source-camera point prediction.
        - `uncertainty_map_ego`: `(H, W)` absolute uncertainty of the target-camera point prediction.
        - `uncertainty_map_world`: `(H, W)` per-pixel minimum of the allo/ego absolute uncertainties.
        - `dynamic_mask`: `(H, W)` probabilities that source pixels belong to moving scene content.
        - `visibility_mask`: `(H, W)` probabilities that source pixels are visible in the target frame.
        - `sky_mask`: `(H, W)` probabilities that source pixels depict sky.
        """
        queries = list(queries)
        if not queries:
            return {}
        if max_chunk_tokens is not None and max_chunk_tokens <= 0:
            raise ValueError("max_chunk_tokens must be positive or None")
        if max_chunk_frames is not None and max_chunk_frames <= 0:
            raise ValueError("max_chunk_frames must be positive or None")

        # Deduplicate pairs and request the raw heads needed to derive each output.
        raw_queries = list(dict.fromkeys(queries))
        queries_tensor = torch.tensor(raw_queries, dtype=torch.int32, device=self.device)
        return_tangent_world = return_tangent_map_world or return_normal_map_world
        needs_world = return_point_map_world or return_tangent_world
        needs_points = return_point_map_allo or return_point_map_ego or return_point_map_world or return_depth_map or return_tangent_world
        needs_tangents = return_tangent_map_allo or return_tangent_map_ego or return_tangent_world or return_normal_map_allo or return_normal_map_ego
        needs_aux = needs_world or return_uncertainty_map or return_dynamic_mask or return_visibility_mask or return_sky_mask

        # Solve the calibration and pose state required by the requested outputs.
        if needs_world or ((needs_points or return_uncertainty_map) and self.pose_graph_mode == 'similar'):
            self._solve_camera_pose()
        elif needs_points or return_uncertainty_map:
            if needs_points:
                self._solve_focal_shift()
            metric_scale = self._get_metric_scale()
            self.camera_scales = metric_scale.expand(self.num_frames) if metric_scale is not None else torch.ones(self.num_frames, device=self.device)

        # Bound each batch by query-pair count independently of the model's token chunking.
        num_batches = math.ceil(len(raw_queries) / max_chunk_frames) if max_chunk_frames is not None else 1
        results: dict[tuple[int, int], dict[str, Tensor]] = {}
        query_offset = 0
        for queries_batch_tensor in queries_tensor.tensor_split(num_batches):
            queries_batch = raw_queries[query_offset:query_offset + len(queries_batch_tensor)]
            query_offset += len(queries_batch_tensor)
            raw_maps = self.model.predict_maps(
                self.encoded_features,
                queries_batch_tensor,
                num_tokens=num_tokens_query,
                max_chunk_tokens=max_chunk_tokens,
                return_point_map=needs_points,
                return_tangent_map=needs_tangents,
                return_aux_masks=needs_aux,
            )

            if not raw_maps or isinstance(next(iter(raw_maps.values())), Tensor):
                # Process uniform-size maps as a dense batch.
                processed_maps: dict[str, Tensor] = {}
                source_indices, target_indices = queries_batch_tensor.unbind(1)
                if needs_points or needs_world or return_uncertainty_map:
                    source_scales = self.camera_scales.index_select(0, source_indices)[:, None, None]
                    target_scales = self.camera_scales.index_select(0, target_indices)[:, None, None]
                if needs_world or return_uncertainty_map:
                    uncertainty_allo = raw_maps['uncertainty_map_allo'] * source_scales
                    uncertainty_ego = raw_maps['uncertainty_map_ego'] * target_scales
                if needs_world:
                    source_extrinsics = self.camera_extrinsics.index_select(0, source_indices)
                    target_extrinsics = self.camera_extrinsics.index_select(0, target_indices)
                    ego_weight = _world_fusion_weight(uncertainty_allo, uncertainty_ego)

                if needs_points:
                    # Restore both affine point maps to camera space.
                    point_map_allo = raw_maps['point_map_allo'] + self.camera_shifts.index_select(0, source_indices)[:, None, None, :]
                    point_map_ego = raw_maps['point_map_ego'] + self.camera_shifts.index_select(0, target_indices)[:, None, None, :]
                    point_map_allo = source_scales[..., None] * point_map_allo
                    point_map_ego = target_scales[..., None] * point_map_ego

                    if return_point_map_allo:
                        processed_maps['point_map_allo'] = point_map_allo
                    if return_point_map_ego:
                        processed_maps['point_map_ego'] = point_map_ego
                    if return_depth_map:
                        processed_maps['depth_map'] = point_map_ego[..., 2]

                    if return_point_map_world:
                        allo_world = torch.einsum('q...j,qjk->q...k', point_map_allo - source_extrinsics[:, None, None, :3, 3], source_extrinsics[:, :3, :3])
                        ego_world = torch.einsum('q...j,qjk->q...k', point_map_ego - target_extrinsics[:, None, None, :3, 3], target_extrinsics[:, :3, :3])
                        processed_maps['point_map_world'] = torch.lerp(allo_world, ego_world, ego_weight[..., None])

                tangent_map_world = None
                if needs_tangents:
                    tangent_map_allo = raw_maps['tangent_map_allo']
                    tangent_map_ego = raw_maps['tangent_map_ego']
                    if return_tangent_map_allo:
                        processed_maps['tangent_map_allo'] = tangent_map_allo
                    if return_tangent_map_ego:
                        processed_maps['tangent_map_ego'] = tangent_map_ego
                    if return_normal_map_allo:
                        processed_maps['normal_map_allo'] = F.normalize(torch.cross(tangent_map_allo[..., 1, :], tangent_map_allo[..., 0, :], dim=-1), dim=-1)
                    if return_normal_map_ego:
                        processed_maps['normal_map_ego'] = F.normalize(torch.cross(tangent_map_ego[..., 1, :], tangent_map_ego[..., 0, :], dim=-1), dim=-1)
                    if return_tangent_world:
                        allo_world = torch.einsum('q...j,qjk->q...k', tangent_map_allo, source_extrinsics[:, :3, :3])
                        ego_world = torch.einsum('q...j,qjk->q...k', tangent_map_ego, target_extrinsics[:, :3, :3])
                        tangent_map_world = torch.lerp(allo_world, ego_world, ego_weight[..., None, None])
                        if return_tangent_map_world:
                            processed_maps['tangent_map_world'] = tangent_map_world
                        if return_normal_map_world:
                            processed_maps['normal_map_world'] = F.normalize(torch.cross(tangent_map_world[..., 1, :], tangent_map_world[..., 0, :], dim=-1), dim=-1)

                if return_uncertainty_map:
                    processed_maps['uncertainty_map_allo'] = uncertainty_allo
                    processed_maps['uncertainty_map_ego'] = uncertainty_ego
                    processed_maps['uncertainty_map_world'] = torch.minimum(uncertainty_allo, uncertainty_ego)
                if return_dynamic_mask:
                    processed_maps['dynamic_mask'] = raw_maps['dynamic_mask']
                if return_visibility_mask:
                    processed_maps['visibility_mask'] = raw_maps['visibility_mask']
                if return_sky_mask:
                    processed_maps['sky_mask'] = raw_maps['sky_mask']

                for batch_index, query in enumerate(queries_batch):
                    results[query] = {name: maps[batch_index] for name, maps in processed_maps.items()}

            else:
                # Process mixed-size maps per query.
                for batch_index, (source, target) in enumerate(queries_batch):
                    maps = {name: values[batch_index] for name, values in raw_maps.items()}
                    result: dict[str, Tensor] = {}
                    if needs_world or return_uncertainty_map:
                        uncertainty_allo = maps['uncertainty_map_allo'] * self.camera_scales[source]
                        uncertainty_ego = maps['uncertainty_map_ego'] * self.camera_scales[target]
                    if needs_world:
                        ego_weight = _world_fusion_weight(uncertainty_allo, uncertainty_ego)

                    if needs_points:
                        # Restore both affine point maps to camera space.
                        point_map_allo = maps['point_map_allo'] + self.camera_shifts[source]
                        point_map_ego = maps['point_map_ego'] + self.camera_shifts[target]
                        point_map_allo = self.camera_scales[source] * point_map_allo
                        point_map_ego = self.camera_scales[target] * point_map_ego

                        if return_point_map_allo:
                            result['point_map_allo'] = point_map_allo
                        if return_point_map_ego:
                            result['point_map_ego'] = point_map_ego
                        if return_depth_map:
                            result['depth_map'] = point_map_ego[..., 2]

                        if return_point_map_world:
                            allo_world = (point_map_allo - self.camera_extrinsics[source, :3, 3]) @ self.camera_extrinsics[source, :3, :3]
                            ego_world = (point_map_ego - self.camera_extrinsics[target, :3, 3]) @ self.camera_extrinsics[target, :3, :3]
                            result['point_map_world'] = torch.lerp(allo_world, ego_world, ego_weight[..., None])
                    tangent_map_allo = tangent_map_ego = tangent_map_world = None
                    if needs_tangents:
                        # Return requested camera-space tangent and normal maps.
                        tangent_map_allo = maps['tangent_map_allo']
                        tangent_map_ego = maps['tangent_map_ego']
                        if return_tangent_map_allo:
                            result['tangent_map_allo'] = tangent_map_allo
                        if return_tangent_map_ego:
                            result['tangent_map_ego'] = tangent_map_ego
                        if return_normal_map_allo:
                            result['normal_map_allo'] = F.normalize(torch.cross(tangent_map_allo[..., 1, :], tangent_map_allo[..., 0, :], dim=-1), dim=-1)
                        if return_normal_map_ego:
                            result['normal_map_ego'] = F.normalize(torch.cross(tangent_map_ego[..., 1, :], tangent_map_ego[..., 0, :], dim=-1), dim=-1)

                        if return_tangent_world:
                            # Transform and fuse tangents before deriving world normals.
                            tangent_map_world = torch.lerp(tangent_map_allo @ self.camera_extrinsics[source, :3, :3], tangent_map_ego @ self.camera_extrinsics[target, :3, :3], ego_weight[..., None, None])
                            if return_tangent_map_world:
                                result['tangent_map_world'] = tangent_map_world
                            if return_normal_map_world:
                                result['normal_map_world'] = F.normalize(torch.cross(tangent_map_world[..., 1, :], tangent_map_world[..., 0, :], dim=-1), dim=-1)

                    if return_uncertainty_map:
                        result['uncertainty_map_allo'] = uncertainty_allo
                        result['uncertainty_map_ego'] = uncertainty_ego
                        result['uncertainty_map_world'] = torch.minimum(uncertainty_allo, uncertainty_ego)
                    if return_dynamic_mask:
                        result['dynamic_mask'] = maps['dynamic_mask']
                    if return_visibility_mask:
                        result['visibility_mask'] = maps['visibility_mask']
                    if return_sky_mask:
                        result['sky_mask'] = maps['sky_mask']
                    results[(source, target)] = result

        return {query: results[query] for query in queries}