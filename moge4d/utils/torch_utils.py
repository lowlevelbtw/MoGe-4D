from typing import *
import itertools
import math

import numpy as np
from numpy.typing import NDArray
import torch
from torch import Tensor
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence as _torch_pad_sequence


T = TypeVar('T')


def rank_cutoff(values: Iterable[Tensor], keep: float, *, largest: bool) -> float:
    """Inclusive cutoff for the largest or smallest ceil(keep * n) finite values."""
    if not 0 <= keep <= 1:
        raise ValueError('Keep fraction must be in [0, 1].')
    if keep in (0, 1):
        return math.inf if (keep == 0) == largest else -math.inf
    if not (chunks := [v.detach().flatten() for v in values]):
        return -math.inf if largest else math.inf
    flat = torch.cat(chunks).float()
    finite = flat[torch.isfinite(flat)]
    k = math.ceil(keep * finite.numel())
    return finite.kthvalue(finite.numel() + 1 - k if largest else k).values.item() if k else math.nan


def to_device_dtype(data: T, device: Optional[Union[str, torch.device]] = None, dtype: Optional[torch.dtype] = None) -> T:
    """Move nested tensors, submitting CPU/CUDA copies asynchronously and waiting once per involved CUDA stream."""
    target_device = torch.device(device) if device is not None else None
    pending_devices: set[torch.device] = set()

    def move(item):
        if isinstance(item, torch.Tensor):
            destination = target_device if target_device is not None else item.device
            non_blocking = item.device.type in ('cpu', 'cuda') and destination.type in ('cpu', 'cuda')
            result = item.to(device=target_device, dtype=dtype, non_blocking=non_blocking)
            if non_blocking and result.device != item.device:
                pending_devices.update(endpoint for endpoint in (item.device, result.device) if endpoint.type == 'cuda')
            return result
        elif isinstance(item, (list, tuple)):
            return type(item)(move(value) for value in item)
        elif isinstance(item, dict):
            return {key: move(value) for key, value in item.items()}
        else:
            return item

    # Finish queued transfers before returning or propagating a later leaf's conversion error.
    try:
        return move(data)
    finally:
        for pending_device in pending_devices:
            torch.cuda.current_stream(pending_device).synchronize()


TNonTensor = TypeVar('TNonTensor')
TensorTree = Union[Tensor, list['TensorTree'], tuple['TensorTree', ...], dict[Any, 'TensorTree']]
NumpyTree = Union[NDArray[Any], list['NumpyTree'], tuple['NumpyTree', ...], dict[Any, 'NumpyTree']]
@overload
def to_numpy(data: TensorTree) -> NumpyTree: ...
@overload
def to_numpy(data: TNonTensor) -> TNonTensor: ...
def to_numpy(data: Any) -> Any:
    """Convert nested tensors to NumPy arrays after all queued CPU transfers have completed."""
    def convert(item):
        if isinstance(item, torch.Tensor):
            return item.numpy()
        elif isinstance(item, (list, tuple)):
            return type(item)(convert(value) for value in item)
        elif isinstance(item, dict):
            return {key: convert(value) for key, value in item.items()}
        else:
            return item

    return convert(to_device_dtype(data, device='cpu'))


TNonNumpy = TypeVar('TNonNumpy')
@overload
def to_tensors(data: NumpyTree, device: Union[str, torch.device]) -> TensorTree: ...
@overload
def to_tensors(data: TNonNumpy, device: Union[str, torch.device]) -> TNonNumpy: ...
def to_tensors(data: Any, device: Union[str, torch.device]) -> Any:
    "Convert numpy arrays in data to torch tensors on the target device. Works recursively for nested structures (list, tuple, dict)."
    if isinstance(data, np.ndarray):
        return torch.from_numpy(data).to(device)
    elif isinstance(data, (list, tuple)):
        return type(data)(to_tensors(item, device) for item in data)
    elif isinstance(data, dict):
        return {k: to_tensors(v, device) for k, v in data.items()}
    else:
        return data  # For other types (e.g., int, float, str), return as is


def iterate_nested_tensors(data: Any) -> Generator[torch.Tensor, None, None]:
    if isinstance(data, torch.Tensor):
        yield data
    elif isinstance(data, (list, tuple)):
        yield from itertools.chain.from_iterable(iterate_nested_tensors(item) for item in data)
    elif isinstance(data, dict):
        yield from itertools.chain.from_iterable(iterate_nested_tensors(v) for v in data.values())
    else:
        yield from tuple()  # For other types (e.g., int, float, str), yield nothing


class _TensorPlaceHolder(int):
    pass


def flatten_nested_tensors(nested: Tensor | Any, offset: int = 0) -> tuple[list[Tensor, ...], Any]:
    if isinstance(nested, Tensor):
        return [nested], _TensorPlaceHolder(offset)
    elif isinstance(nested, (list, tuple)):
        flat, structure = [], []
        for s in nested:
            f, st = flatten_nested_tensors(s, offset)
            offset += len(f)
            flat.extend(f)
            structure.append(st)
        return flat, type(nested)(structure)
    elif isinstance(nested, dict):
        flat, structure = [], {}
        for k, s in nested.items():
            f, st = flatten_nested_tensors(s, offset)
            offset += len(f)
            flat.extend(f)
            structure[k] = st
        return flat, structure
    else:
        return [], nested


def unflatten_nested_tensors(flattened: tuple[Tensor, ...], structure: Any) -> Any:
    if isinstance(structure, _TensorPlaceHolder):
        return flattened[structure]
    elif isinstance(structure, (list, tuple)):
        return type(structure)(unflatten_nested_tensors(flattened, s) for s in structure)
    elif isinstance(structure, dict):
        return {k: unflatten_nested_tensors(flattened, s) for k, s in structure.items()}
    else:
        return structure


T = TypeVar("T", bound="Base")
def gradient_relay(tensors: T) -> T:
    """Relay gradients by detaching tensors from their original computation graph and treating them as new leaf tensors.
        This decouples upstream and downstream graphs, hence allowing accumulating gradients from multiple downstream foward-backward passes.
    """
    if isinstance(tensors, torch.Tensor):
        if tensors.is_leaf and not tensors.requires_grad:
            return tensors
        if hasattr(tensors, '_relay_origin'):
            raise RuntimeError("Tensor has already been relayed.")
        relayed = tensors.detach().requires_grad_(True)
        relayed._relay_origin = tensors
        return relayed
    elif isinstance(tensors, (list, tuple)):
        return type(tensors)(gradient_relay(item) for item in tensors)
    elif isinstance(tensors, dict):
        return {k: gradient_relay(v) for k, v in tensors.items()}
    else:
        return tensors  # For other types (e.g., int, float, str), return as is


def gradient_relay_backward(tensors: Tensor | Any, retrain_graph: bool = False, retrain_grad: bool = False):
    """Backward the relayed gradients to original upstream graph.

    - `retrain_graph`: whether to retain the computation graph for further backward passes. 
        Set to True the relayed tensors can be used in another round of backward.
    - `retrain_grad`: whether to retain the gradients in the relayed tensors.
    """
    relay_origins, grads = [], []
    for x in iterate_nested_tensors(tensors):
        if hasattr(x, '_relay_origin'):
            if x.grad is not None:
                relay_origins.append(x._relay_origin)
                grads.append(x.grad)
                if not retrain_grad:
                    x.grad = None 
            if not retrain_graph:
                del x._relay_origin
    if relay_origins:
        torch.autograd.backward(relay_origins, grads, retain_graph=retrain_graph)


def gradient_relay_fake_loss_for_backward(tensors: Tensor | Any, retrain_graph: bool = False, retrain_grad: bool = False) -> Tensor:
    """Generate a fake loss that `fake_loss.backward()` will equivalently backward the relayed gradients to original upstream graph.

    - `retrain_graph`: whether to retain the computation graph for further backward passes. 
        Set to True the relayed tensors can be used in another round of backward.
    - `retrain_grad`: whether to retain the gradients in the relayed tensors.
    """
    relay_origins, grads = [], []
    device = next(iterate_nested_tensors(tensors)).device
    for x in iterate_nested_tensors(tensors):
        if hasattr(x, '_relay_origin'):
            if x.grad is not None:
                relay_origins.append(x._relay_origin)
                grads.append(x.grad)
                if not retrain_grad:
                    x.grad = None 
            if not retrain_graph:
                del x._relay_origin
    fake_loss = sum(((x * x_grad).sum() for x, x_grad in zip(relay_origins, grads)), start=torch.tensor(0., device=device))  # Return a fake loss to trigger backward
    return fake_loss


def pad_sequence(sequences: List[Tensor], pad_value: float = 0.0, return_padding_mask: bool = True) -> Tuple[Tensor, Optional[Tensor], List[int]]:
    lengths = [x.shape[0] for x in sequences]
    tokens = _torch_pad_sequence(sequences, batch_first=True)
    padding_mask = torch.arange(tokens.shape[1], device=tokens.device)[None, :] >= torch.tensor(lengths, dtype=torch.long, device=tokens.device)[:, None]
    if return_padding_mask:
        return tokens, padding_mask, lengths
    else:
        return tokens, None, lengths


def unpad_sequence(padded_sequence: Tensor, lengths: List[int]) -> List[Tensor]:
    sequences = [t[:l] for t, l in zip(padded_sequence, lengths)]
    return sequences


def make_replicate_padding_grid(sizes: list[tuple[int, int]], pad_h: int, pad_w: int, device: torch.device) -> Tensor:
    # The normalized grid is always built and stored in fp32. In bf16 the per-pixel
    # step 1/pad_{h,w} (~1e-2) is below the bf16 mantissa resolution near 1
    # (~7.8e-3), which quantizes neighbouring coordinates to the same value
    # and silently corrupts grid_sample alignment (geometric, not just numerical).
    # Consumers (`pad_map_apply`) upcast the input to fp32 for the grid_sample
    # call rather than downcasting the grid.
    bounds = [(2 * (h - 0.5) / pad_h - 1, 2 * ((w - 0.5) / pad_w) - 1) for h, w in sizes]

    bounds_y, bounds_x = torch.tensor(bounds, device=device, dtype=torch.float32).unbind(-1)

    grid_y = torch.linspace(-1 + 1 / pad_h, 1 - 1 / pad_h, pad_h, device=device, dtype=torch.float32).view(1, pad_h, 1)
    grid_x = torch.linspace(-1 + 1 / pad_w, 1 - 1 / pad_w, pad_w, device=device, dtype=torch.float32).view(1, 1, pad_w)

    grid = torch.stack([
        grid_x.clamp_max(bounds_x.view(len(sizes), 1, 1)).expand(len(sizes), pad_h, pad_w), 
        grid_y.clamp_max(bounds_y.view(len(sizes), 1, 1)).expand(len(sizes), pad_h, pad_w)
    ], dim=-1)

    return grid


def make_constant_padding_mask(sizes: list[tuple[int, int]], pad_h: int, pad_w: int, device: torch.device) -> Tensor:
    bounds_i, bounds_j = torch.tensor(sizes, device=device).unbind(-1)
    i = torch.arange(pad_h, device=device).view(1, pad_h, 1)
    j = torch.arange(pad_w, device=device).view(1, 1, pad_w)
    mask = (i >= bounds_i.view(len(sizes), 1, 1)) | (j >= bounds_j.view(len(sizes), 1, 1))
    return mask


def pad_map(maps: list[Tensor], mode: str = 'replicate', value: float = None) -> tuple[Tensor, list[tuple[int, int]] | None]:
    sizes = [x.shape[-2:] for x in maps]
    pad_h, pad_w = max(h for h, w in sizes), max(w for h, w in sizes)

    # Hot path: all maps already share the same spatial size. No actual padding
    # work needed; downstream pad_map_apply / unpad_map treat ``None`` as a
    # no-op so the conv stack skips replicate-grid sample entirely.
    if all(h == pad_h and w == pad_w for h, w in sizes):
        return torch.stack(maps, dim=0), None

    padded_map = torch.stack([
        F.pad(x, (0, pad_w - w, 0, pad_h - h), mode=mode, value=value) 
        for x, (h, w) in zip(maps, sizes)
    ], dim=0)
    if mode == 'replicate':
        grid = make_replicate_padding_grid(sizes, pad_h, pad_w, padded_map.device)
        padding_info = {
            'mode': 'replicate',
            'sizes': sizes,
            'grid': grid
        }
    elif mode == 'constant':
        mask = make_constant_padding_mask(sizes, pad_h, pad_w, padded_map.device)
        padding_info = {
            'mode': 'constant',
            'sizes': sizes,
            'value': value,
            'mask': mask
        }
    else:
        raise ValueError(f'Unsupported padding mode: {mode}')

    return padded_map, padding_info


def pad_map_apply(x: torch.Tensor, padding_info: dict) -> torch.Tensor:
    """Replicate border padding on a batch of feature maps with varying spatial sizes.
    """
    if padding_info['mode'] == 'replicate':
        grid = padding_info['grid']  # fp32, see make_replicate_padding_grid
        # grid_sample requires input and grid to share dtype, and the grid must stay
        # fp32 to keep coordinate quantization from corrupting `nearest` lookups in bf16.
        # Upcast x to fp32 just for this op (cheap: replicate-padding is invoked only at
        # neck/head boundaries) and cast the result back to the original dtype.
        x_dtype = x.dtype
        if x_dtype != grid.dtype:
            x = x.to(dtype=grid.dtype)
        out = F.grid_sample(x, grid, mode='nearest', padding_mode='border', align_corners=False)
        if out.dtype != x_dtype:
            out = out.to(dtype=x_dtype)
        return out
    elif padding_info['mode'] == 'constant':
        mask = padding_info['mask']
        value = padding_info['value']
        return x.masked_fill(mask.unsqueeze(1), value)
    else:
        raise ValueError(f'Unsupported padding mode: {padding_info["mode"]}')


def unpad_map(padded_map: Tensor, padding_info: dict | None, channel_last: bool = False) -> list[Tensor]:
    """Unpad a batch of padded feature maps to a list of unpadded feature maps of original spatial sizes.
    Args:
        padded_map: (B, C, H, W) tensor of padded feature maps.
        padding_info: dict containing padding information returned by `pad_map`,
            or ``None`` (returned by `pad_map` when all inputs share the same
            spatial size and no padding was actually applied).
        channel_last: whether to move the channel dimension to the last dimension of the output maps
    """
    if padding_info is None:
        maps = list(padded_map.unbind(0))
    else:
        sizes = padding_info['sizes']
        maps = [x[..., :h, :w] for x, (h, w) in zip(padded_map.unbind(0), sizes)]
    if channel_last:
        maps = [x.permute(1, 2, 0) for x in maps]
    return maps


def flatten_padded_map(padded_map: Tensor, padding_info: dict) -> tuple[Tensor, Tensor]:
    """Flatten a batch of padded feature maps of varying spatial sizes into a sequence.
    Args:
        padded_map: (B, C, H, W) tensor of padded feature maps.
        padding_info: dict containing padding information returned by `pad_map`.

    Returns:
        flattened_map: (sum(H_i * W_i), C) tensor of flattened feature maps.
        lengths: (B,) tensor of original spatial sizes (H_i * W_i) before padding.
    """
    sizes = padding_info['sizes']
    lengths = [h * w for h, w in sizes]
    if lengths:
        flattened = [
            x[..., :h, :w].permute(1, 2, 0).flatten(0, 1)
            for x, (h, w) in zip(padded_map.unbind(0), sizes)
        ]
        flattened_map = torch.cat(flattened, dim=0)
    else:
        flattened_map = padded_map.new_empty((0, padded_map.shape[1]))
    lengths = torch.tensor(lengths, dtype=torch.long, device=padded_map.device)
    return flattened_map, lengths


def unpad_flattened_map(flattened_map: Tensor, padding_info: dict, channel_last: bool = False) -> list[Tensor]:
    """Unflatten a sequence of features into a batch of padded feature maps of varying spatial sizes.
    Args:
        flattened_map: (sum(H_i * W_i), C) tensor of flattened feature maps.
        padding_info: dict containing padding information returned by `pad_map`.
        channel_last: whether to put the channel dimension to the last dimension of the output maps

    Returns:
        maps: list of (C, H_i, W_i) tensors of unpadded feature maps if channel_first is True, else list of (H_i, W_i, C) tensors.
    """
    sizes = padding_info['sizes']
    lengths = [h * w for h, w in sizes]
    if not lengths:
        return []
    if sum(lengths) != flattened_map.shape[0]:
        raise ValueError("Flattened map length does not match padding_info sizes.")
    splits = torch.split(flattened_map, lengths, dim=0)
    maps = [
        x.reshape(h, w, -1) if channel_last else x.transpose(0, 1).reshape(-1, h, w)
        for x, (h, w) in zip(splits, sizes)
    ]
    return maps


def pad_flattened_map(flattened_map: Tensor, padding_info: dict) -> Tensor:
    """Pad a batch of flattened feature maps of varying spatial sizes into a batch of padded feature maps.
    Args:
        flattened_map: (sum(H_i * W_i), C) tensor of flattened feature maps.
        padding_info: dict containing padding information returned by `pad_map`.

    Returns:
        padded_map: (B, C, H, W) tensor of padded feature maps.
    """
    sizes = padding_info['sizes']
    if not sizes:
        return flattened_map.new_empty((0, flattened_map.shape[1], 0, 0))
    maps = unpad_flattened_map(flattened_map, padding_info)
    mode = padding_info['mode']
    value = padding_info.get('value', None)
    if mode == 'constant' and value is None:
        value = 0.0
    padded_map, _ = pad_map(maps, mode=mode, value=value)
    return padded_map


class _ExplicitDependency(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *input):
        return input

    @staticmethod
    def backward(ctx, *grad_output):
        return grad_output


T = TypeVar("T")
def make_explicit_dependency(tensors: T) -> T:
    """Make a group of tensors have explicit dependency in the compute graph, without actual computation.
    """
    flat_tensors, structure = flatten_nested_tensors(tensors)
    if not flat_tensors:
        return tensors
    flat_tensors = _ExplicitDependency.apply(*flat_tensors)
    return unflatten_nested_tensors(flat_tensors, structure)