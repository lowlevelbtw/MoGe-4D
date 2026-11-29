import functools
import contextlib
from copy import copy
from typing import *
import itertools
import functools

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F

from .utils import wrap_module_with_gradient_checkpointing
from ...utils.torch_utils import pad_map, unpad_map, pad_map_apply


class ResidualConvBlock(nn.Module):  
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int = None, 
        hidden_channels: int = None, 
        kernel_size: int = 3, 
        padding_mode: str = 'replicate', 
        activation: Literal['relu', 'leaky_relu', 'silu', 'elu'] = 'relu', 
        norm: Literal['group_norm', 'layer_norm', 'instance_norm', 'none'] = 'none',
    ):  
        super(ResidualConvBlock, self).__init__()  
        if out_channels is None:  
            out_channels = in_channels
        if hidden_channels is None:
            hidden_channels = in_channels

        if activation =='relu':
            activation_cls = nn.ReLU
        elif activation == 'leaky_relu':
            activation_cls = functools.partial(nn.LeakyReLU, negative_slope=0.2)
        elif activation =='silu':
            activation_cls = nn.SiLU
        elif activation == 'elu':
            activation_cls = nn.ELU
        else:
            raise ValueError(f'Unsupported activation function: {activation}')

        self.layers = nn.Sequential(
            nn.GroupNorm(in_channels // 32, in_channels) if norm == 'group_norm' else \
                nn.GroupNorm(1, in_channels) if norm == 'layer_norm' else \
                nn.InstanceNorm2d(in_channels) if norm == 'instance_norm' else \
                nn.Identity(),
            activation_cls(),
            nn.Conv2d(in_channels, hidden_channels, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode=padding_mode),
            nn.GroupNorm(hidden_channels // 32, hidden_channels) if norm == 'group_norm' else \
                nn.GroupNorm(1, hidden_channels) if norm == 'layer_norm' else \
                nn.InstanceNorm2d(hidden_channels) if norm == 'instance_norm' else\
                nn.Identity(),
            activation_cls(),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2, padding_mode=padding_mode)
        )
        
        self.skip_connection = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0) if in_channels != out_channels else nn.Identity()  
  
    def forward(self, x: Tensor, padding: Any | None = None):  
        skip = self.skip_connection(x)
        if padding is not None:  
            x = pad_map_apply(x, padding)
        x = self.layers(x)
        x = x + skip
        return x  

class NoneLayer(nn.Module):
    "A dummy layer that returns None. Used for placeholder input or output blocks in ConvStack."
    def forward(self, *args, **kwargs):
        return None


class ConditionedSequential(nn.Sequential):
    "Sequential module that passes the first argument to each module as variable and other arguments as condition."
    def forward(self, x: Tensor, *args, **kwargs):
        for module in list(self):
            x = module(x, *args, **kwargs)
        return x


class Resampler(nn.Sequential):
    def __init__(self, 
        in_channels: int, 
        out_channels: int, 
        type_: Literal['pixel_shuffle', 'nearest', 'bilinear', 'bilinear_conv', 'conv_transpose', 'conv_transpose_4x', 'pixel_unshuffle', 'avg_pool', 'max_pool'],
        scale_factor: int = 2, 
    ):
        if type_ == 'pixel_shuffle':
            nn.Sequential.__init__(self,
                nn.Conv2d(in_channels, out_channels * (scale_factor ** 2), kernel_size=3, stride=1, padding=1, padding_mode='replicate'),
                nn.PixelShuffle(scale_factor),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
            )
            for i in range(1, scale_factor ** 2):
                self[0].weight.data[i::scale_factor ** 2] = self[0].weight.data[0::scale_factor ** 2]
                self[0].bias.data[i::scale_factor ** 2] = self[0].bias.data[0::scale_factor ** 2]
        elif type_ in ['nearest', 'bilinear']:
            nn.Sequential.__init__(self,
                nn.Upsample(scale_factor=scale_factor, mode=type_, align_corners=False if type_ == 'bilinear' else None),
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
            )
        elif type_ == 'bilinear_conv':
            nn.Sequential.__init__(self,
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0),
                nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
            )
        elif type_ == 'conv_transpose':
            nn.Sequential.__init__(self,
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=scale_factor, stride=scale_factor),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
            )
            self[0].weight.data[:] = self[0].weight.data[:, :, :1, :1]
        elif type_ == 'conv_transpose_4x':
            # Single-step 4x upsample. Ignores `scale_factor` (always 4).
            nn.Sequential.__init__(self,
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=4),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
            )
            self[0].weight.data[:] = self[0].weight.data[:, :, :1, :1]
        elif type_ == 'pixel_unshuffle':
            nn.Sequential.__init__(self,
                nn.PixelUnshuffle(scale_factor),
                nn.Conv2d(in_channels * (scale_factor ** 2), out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate')
            )
        elif type_ == 'avg_pool': 
            nn.Sequential.__init__(self,
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate'),
                nn.AvgPool2d(kernel_size=scale_factor, stride=scale_factor),
            )
        elif type_ == 'max_pool':
            nn.Sequential.__init__(self,
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, padding_mode='replicate'),
                nn.MaxPool2d(kernel_size=scale_factor, stride=scale_factor),
            )
        else:
            raise ValueError(f'Unsupported resampler type: {type_}')
        
    
class ConvStack(nn.Module):
    def __init__(self, 
        dim_in: list[int | Literal['identity', 'none']],
        dim_res_blocks: list[int],
        dim_out: list[int | Literal['identity', 'none']],
        resamplers: Union[Literal['pixel_shuffle', 'nearest', 'bilinear', 'bilinear_conv', 'conv_transpose', 'conv_transpose_4x', 'pixel_unshuffle', 'avg_pool', 'max_pool'], List],
        dim_times_res_block_hidden: int = 1,
        num_res_blocks: int | list[int] = 1,
        conv_kernel_size: int = 3,
        norm: Literal['layer_norm', 'group_norm' , 'instance_norm', 'none'] = 'none',
        activation: Literal['relu', 'leaky_relu', 'silu', 'elu'] = 'relu',
        fp32_output_projection: bool = False,
        **deprecated_kwargs
    ):
        if deprecated_kwargs:
            import warnings
            warnings.warn(f'Deprecated kwargs {deprecated_kwargs} are ignored.', DeprecationWarning)
        super().__init__()
        # NOTE: dim_in_ / dim_out_ may be None for backward compatibility, but it is recommended to explicitly use "identity" for clarity.
        self.num_stages = len(dim_res_blocks)
        if not isinstance(dim_in, (list, tuple)):
            dim_in = (dim_in,) * self.num_stages
        if not isinstance(dim_out, (list, tuple)):
            dim_out = (dim_out,) * self.num_stages
        if not all(isinstance(dim_in_, int) or dim_in_ in ("identity", "none") for dim_in_ in dim_in):
            raise ValueError(f"Invalid dim_in values: {dim_in}")
        if not all(isinstance(dim_out_, int) or dim_out_ in ("identity", "none") for dim_out_ in dim_out):
            raise ValueError(f"Invalid dim_out values: {dim_out}")
        
        self.dim_in_args = dim_in
        self.dim_out_args = dim_out
        self.fp32_output_projection = fp32_output_projection
        self.dim_in = [dim_in_ if isinstance(dim_in_, int) else dim_res_blocks_ if dim_in_ == "identity" else None for dim_in_, dim_res_blocks_ in zip(dim_in, dim_res_blocks)]
        self.dim_out = [dim_out_ if isinstance(dim_out_, int) else dim_res_blocks_ if dim_out_ == "identity" else None for dim_out_, dim_res_blocks_ in zip(dim_out, dim_res_blocks)]

        self.input_blocks = nn.ModuleList([
            nn.Identity() if dim_in_ is None or dim_in_ == "identity" else
            NoneLayer() if dim_in_ == "none" else
            nn.Conv2d(dim_in_, dim_res_block_, kernel_size=1, stride=1, padding=0)
                for dim_in_, dim_res_block_ in zip(dim_in, dim_res_blocks)
        ])
        self.resamplers = nn.ModuleList([
            NoneLayer() if dim_prev == "none" or dim_succ == "none" else
            Resampler(dim_prev, dim_succ, scale_factor=2, type_=resampler) 
                for i, (dim_prev, dim_succ, resampler) in enumerate(zip(
                    dim_res_blocks[:-1], 
                    dim_res_blocks[1:], 
                    resamplers if isinstance(resamplers, list) else itertools.repeat(resamplers)
                ))
        ])
        self.res_blocks = nn.ModuleList([
            ConditionedSequential(
                *(
                    NoneLayer() if dim_res_block_ == "none" else
                    ResidualConvBlock(
                        dim_res_block_, dim_res_block_, dim_times_res_block_hidden * dim_res_block_, 
                        kernel_size=conv_kernel_size, activation=activation, norm=norm
                    ) for _ in range(num_res_blocks[i] if isinstance(num_res_blocks, list) else num_res_blocks)
                )
            ) for i, dim_res_block_ in enumerate(dim_res_blocks)
        ])
        self.output_blocks = nn.ModuleList([
            nn.Identity() if dim_out_ == "identity" or dim_out_ is None else
            NoneLayer() if dim_out_ == "none" else
            nn.Conv2d(dim_res_block_, dim_out_, kernel_size=1, stride=1, padding=0)
                for dim_out_, dim_res_block_ in zip(dim_out, dim_res_blocks)
        ])

    def pad_inputs(self, in_features: list[list[Tensor]]) -> tuple[list[Tensor], list[Any]]:
        padded_in_features = []
        padding_info = []
        for in_features_i in in_features:
            if in_features_i is not None:
                in_features_i, padding_info_i = pad_map(in_features_i, mode='replicate')
                padded_in_features.append(in_features_i)
                padding_info.append(padding_info_i)
            else:
                padded_in_features.append(None)
                padding_info.append(None)
        return padded_in_features, padding_info

    def unpad_outputs(self, padded_out_features: list[Tensor], padding_info: list[Any]) -> list[list[Tensor]]:
        out_features = []
        for padded_out_features_i, padding_info_i in zip(padded_out_features, padding_info):
            if padded_out_features_i is not None:
                out_features_i = unpad_map(padded_out_features_i, padding_info_i)
                out_features.append(out_features_i)
            else:
                out_features.append(None)
        return out_features

    def enable_gradient_checkpointing(self):
        for i in range(len(self.resamplers)):
            wrap_module_with_gradient_checkpointing(self.resamplers[i])
        for i in range(len(self.res_blocks)):
            wrap_module_with_gradient_checkpointing(self.res_blocks[i])
        from torch.utils.checkpoint import checkpoint
        self.pad_inputs = functools.partial(checkpoint, self.pad_inputs, use_reentrant=False)
        self.unpad_outputs = functools.partial(checkpoint, self.unpad_outputs, use_reentrant=False)

    def forward(self, in_features: list[Tensor | list[Tensor]], padding_info: list[Any] | None = None) -> list[Tensor]:
        # Padding for nested inputs
        if isinstance(in_features[0], list):
            is_nested_inputs = True
            in_features, padding_info = self.pad_inputs(in_features)
        else:
            is_nested_inputs = False
        
        # Forward pass
        out_features = []
        for i in range(len(self.res_blocks)):
            feature = self.input_blocks[i](in_features[i])
            if i == 0:
                x = feature
            elif feature is not None:
                x = x + feature
            x = self.res_blocks[i](x, padding_info[i] if padding_info is not None else None)
            # Optionally force the 1x1 output projection to run in fp32
            with (
                torch.autocast(device_type=x.device.type, dtype=torch.float32, enabled=True)
                if self.fp32_output_projection
                else contextlib.nullcontext()
            ):
                out_features.append(self.output_blocks[i](x))
            if i < len(self.res_blocks) - 1:
                x = self.resamplers[i](x)

        # Unpad output if input is nested
        if is_nested_inputs:
            out_features = self.unpad_outputs(out_features, padding_info)
        return out_features
