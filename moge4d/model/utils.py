from typing import *

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F

from ..utils.torch_utils import pad_map
from ..utils.geometry_torch import normalized_view_plane_uv


def concat_uv_map(features: Tensor | list[Tensor], aspect_ratio: float | list[float]) -> list[Tensor]:
    if isinstance(features, Tensor):
        dtype, device = features.dtype, features.device
        uv = normalized_view_plane_uv(*features.shape[-2:], aspect_ratio=aspect_ratio, dtype=dtype, device=device)
        uv = uv.permute(2, 0, 1).expand(features.shape[0], -1, -1, -1)
        features = torch.cat((features, uv), dim=1)
    elif isinstance(features, list):
        dtype, device = features[0].dtype, features[0].device
        uv = []
        for f, ar in zip(features, aspect_ratio):
            uv_ = normalized_view_plane_uv(*f.shape[-2:], aspect_ratio=ar, dtype=dtype, device=device)
            uv.append(uv_.permute(2, 0, 1))
        features = [torch.cat((f, u), dim=0) for f, u in zip(features, uv)]        
    return features


def reassemble_sequence_to_map(features: Tensor | list[Tensor], token_shape: tuple[int, int] | list[tuple[int, int]], num_prefix_tokens: int) -> list[Tensor]:
    if isinstance(token_shape, tuple):
        out = features[:, num_prefix_tokens:num_prefix_tokens + token_shape[0] * token_shape[1]]
        out = out.permute(0, 2, 1).unflatten(2, token_shape).contiguous()
    else:
        out = [feat[num_prefix_tokens:num_prefix_tokens + ts[0] * ts[1]].swapaxes(0, 1).unflatten(1, ts) for feat, ts in zip(features, token_shape)]
    return out


def pad_feature_pyramid(feature_pyramid: list[list[Tensor]]) -> tuple[list[Tensor], list[Any]]:
    padded_feature_pyramid = []
    padding_info = []
    for features_i in feature_pyramid:
        if features_i is not None:
            features_i, padding_info_i = pad_map(features_i, mode='replicate')
            padded_feature_pyramid.append(features_i)
            padding_info.append(padding_info_i)
        else:
            padded_feature_pyramid.append(None)
            padding_info.append(None)
    return padded_feature_pyramid, padding_info