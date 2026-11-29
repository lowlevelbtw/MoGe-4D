from typing import *

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F


def seqlens_to_cu_seqlens(seqlens: Sequence[int], device: torch.device | str) -> Tensor:
    """Build a varlen ``cu_seqlens`` int32 tensor ``(len(seqlens) + 1,)`` from
    a python list of sequence lengths.

    Computes the prefix-sum in pure python and uploads once — avoiding the
    ``torch.zeros + tensor() + cumsum + slice-assign`` chain (4+ kernel
    launches) for the small-B varlen metadata that is rebuilt every block.
    """
    cu = [0]
    s = 0
    for n in seqlens:
        s += n
        cu.append(s)
    return torch.tensor(cu, dtype=torch.int32, device=device)


def wrap_module_with_gradient_checkpointing(module: nn.Module):
    from torch.utils.checkpoint import checkpoint
    class _CheckpointingWrapper(module.__class__):
        _restore_cls = module.__class__
        _is_checkpointing_wrapper = True
        def forward(self, *args, **kwargs):
            return checkpoint(super().forward, *args, **kwargs, use_reentrant=False)

    module.__class__ = _CheckpointingWrapper
    return module


class AutocastHandle:
    """Handle returned by :func:`wrap_module_with_autocast`. Call :meth:`remove` to undo the wrapping."""

    def __init__(self, pre_handle, post_handle):
        self._pre_handle = pre_handle
        self._post_handle = post_handle
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        self._pre_handle.remove()
        self._post_handle.remove()
        self._removed = True


def wrap_module_with_autocast(module: nn.Module, **autocast_kwargs) -> AutocastHandle:
    """Wrap ``module``'s forward in a ``torch.autocast(**autocast_kwargs)`` context via forward hooks.

    Implementation notes
    --------------------
    - Uses a pre-hook to enter the autocast context and a post-hook (registered
      with ``always_call=True``) to exit it, so the context is properly closed
      even if forward raises.
    - The post-hook is registered with ``prepend=True`` so that, when multiple
      wrappers are stacked on the same module, post-hooks fire in reverse
      registration order. Combined with pre-hooks firing in registration order,
      this gives correct LIFO nesting of the autocast contexts.
    - Each call returns its own :class:`AutocastHandle`; call ``handle.remove()``
      to undo just that one wrapping without affecting others.
    """
    cm_slot: list = []  # holds the active context manager between pre- and post-hook

    def _pre_hook(_mod, _args, _kwargs):
        cm = torch.autocast(**autocast_kwargs)
        cm.__enter__()
        cm_slot.append(cm)

    def _post_hook(_mod, _args, _kwargs, output):
        if cm_slot:
            cm_slot.pop().__exit__(None, None, None)
        return output

    pre_handle = module.register_forward_pre_hook(_pre_hook, with_kwargs=True)
    post_handle = module.register_forward_hook(_post_hook, with_kwargs=True, always_call=True, prepend=True)
    return AutocastHandle(pre_handle, post_handle)


def unwrap_module(module: nn.Module):
    if hasattr(module.__class__, '_restore_cls'):
        module.__class__ = module.__class__._restore_cls

