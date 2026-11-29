from typing import *
import itertools
import contextlib

import torch
from torch import Tensor
import torch.nn as nn


class MLP(nn.Sequential):
    def __init__(self, dims: Sequence[int], fp32_output_projection: bool = False):
        nn.Sequential.__init__(self,
            *itertools.chain(*[
                (nn.Linear(dim_in, dim_out), nn.ReLU(inplace=True))
                    for dim_in, dim_out in zip(dims[:-2], dims[1:-1])
            ]),
            nn.Linear(dims[-2], dims[-1]),
        )
        self.fp32_output_projection = fp32_output_projection

    def forward(self, x: Tensor) -> Tensor:
        # Run all but the last Linear under the ambient autocast context.
        for module in list(self)[:-1]:
            x = module(x)
        # Optionally force the final Linear projection to run in fp32 so its
        # output is numerically stable regardless of the outer bf16/fp16 autocast
        # context. When disabled, fall back to a nullcontext so the ambient
        # autocast is preserved (passing `enabled=False` to `torch.autocast` would
        # turn the outer autocast off inside this block).
        with (
            torch.amp.autocast(device_type=x.device.type, dtype=torch.float32, enabled=True)
            if self.fp32_output_projection
            else contextlib.nullcontext()
        ):
            x = self[-1](x)
        return x
