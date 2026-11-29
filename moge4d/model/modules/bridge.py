import torch
import torch.nn as nn


class Bridge(nn.Module):
    """Map context features to query features while preserving the token layout."""

    def __init__(self, dim_in: int, dim_out: int):
        super(Bridge, self).__init__()
        self.norm = nn.LayerNorm(dim_in)
        self.linear = nn.Linear(dim_in, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.norm(x))