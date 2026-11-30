from typing import *
from numbers import Number
from functools import partial
from pathlib import Path
import warnings
import importlib
import os

import numpy as np
import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
import torch.utils
import torch.utils.checkpoint
import torch.amp
import torch.version
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d
from huggingface_hub import PyTorchModelHubMixin, snapshot_download
from abc import abstractmethod

from ..utils.geometry_torch import normalized_view_plane_uv


T = TypeVar("T", bound="MoGe4DModelBase")

class MoGe4DModelBase(nn.Module, PyTorchModelHubMixin):

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @classmethod
    def from_pretrained(cls: Type[T], pretrained_model_name_or_path: Union[str, Path, IO[bytes]], model_kwargs: Optional[Dict[str, Any]] = None, *, strict: bool = True, **hf_kwargs) -> T:
        """
        Load a bundled PyTorch checkpoint, a release directory, or a Hugging Face repo.

        ### Parameters:
        - `pretrained_model_name_or_path`: local checkpoint file/stream, directory containing
          `config.json` and `model.safetensors`, or Hugging Face repo id.
        - `model_kwargs`: additional keyword arguments to override the parameters in the checkpoint.
        - `strict`: require matching state-dict keys. Set False explicitly for partial legacy checkpoints.
        - `hf_kwargs`: arguments to `snapshot_download`, such as revision, token, cache_dir,
          and local_files_only. Ignored for local inputs.

        ### Returns:
        - A model with constructor-defined parameter dtypes, independent of checkpoint storage dtype.
          Release directories and Hub models are in eval mode; bundled checkpoints retain their
          constructor's mode for backwards compatibility.
        """
        if isinstance(pretrained_model_name_or_path, (str, Path)):
            path = Path(pretrained_model_name_or_path).expanduser()
            if not path.exists():
                name = str(pretrained_model_name_or_path)
                if isinstance(pretrained_model_name_or_path, Path) or path.is_absolute() or name.startswith(('.', '~')) or path.suffix in ('.pt', '.pth', '.safetensors') or name.count('/') > 1:
                    raise FileNotFoundError(f'Local checkpoint does not exist: {path}')
                # Fetch both release files from one resolved revision to prevent config/weight mismatches.
                path = Path(snapshot_download(repo_id=name, allow_patterns=['config.json', 'model.safetensors'], **hf_kwargs))
            if path.is_dir():
                for filename in ('config.json', 'model.safetensors'):
                    if not (path / filename).is_file():
                        raise FileNotFoundError(f'Release file does not exist: {path / filename}')
                return super().from_pretrained(path, strict=strict, **(model_kwargs or {}))
            pretrained_model_name_or_path = path
        checkpoint = torch.load(pretrained_model_name_or_path, map_location='cpu', weights_only=True)
        
        model_config = dict(checkpoint['model_config'])
        if model_kwargs is not None:
            model_config.update(model_kwargs)
        model = cls(**model_config)
        incompatible = model.load_state_dict(checkpoint['model'], strict=strict)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            warnings.warn(f'Partial checkpoint load: {incompatible}', stacklevel=2)
        
        return model
    
    def init_weights(self, *args, **kwargs):
        ...

    def enable_mixed_precision(self, mode: str, inference: bool = False):
        ...

    def convert_precision(self, mode: str):
        "Convert the model's parameter precision to the specified mode."
        ...

    def enable_gradient_checkpointing(self):
        ...

    def encode_context(self, *args, **kwargs) -> Dict[str, Union[Tensor, Any]]:
        """Encode input images into encoded features."""
        raise NotImplementedError()
    
    def predict_maps(self, encoded: dict[str, Tensor | Any], queries: Tensor, **kwargs) -> dict[str, Tensor]:
        """Predict per-query maps for (source, target) pair queries."""
        raise NotImplementedError()
    
    def predict_camera_intrinsics(self, encoded: dict[str, Tensor | Any], queries: Tensor) -> Tensor:
        """Predict per-view camera intrinsics. Apply these intrinsics to point map predictions to obtain camera-centric coordinates.
        """
        ...

    def predict_camera_transformations(self, encoded: dict[str, Tensor | Any], queries: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Predict relative camera transformation (4 dim quaternion + 3 dim translation + 1 dim uncertainty) between (source, target) pair queries.
        NOTE: The camera transformation is a prior-driven prediction.
        """
        raise NotImplementedError()

    def predict_covisibility(self, encoded: dict[str, Tensor | Any], queries: Tensor | None = None) -> Tensor:
        """Predict covisibility between (source, target) pair queries.
        If `queries` is None, all pairs are considered and returning a (N, N) matrix.
        """
        raise NotImplementedError()
    
    def infer(self, *args, **kwargs) -> 'InferenceSessionBase':
        """
        Create an inference session for motion & geometry tasks.
        """
        raise NotImplementedError()


class InferenceSessionBase:
    camera_scales: Tensor
    "The camera scale and shift converts the affine prediction to metric camera space by p_cam = (p_affine + shift) * scale"
    camera_shifts: Tensor
    "The camera scale and shift converts the affine prediction to metric camera space by p_cam = (p_affine + shift) * scale"

    camera_intrinsics: Tensor
    camera_extrinsics: Tensor
    support_frame_indices: list[int] | None

    def __init__(
        self, 
        model: 'MoGe4DModelBase', 
        images: List[Tensor], 
        times: Tensor | list[float] | None = None,
        num_tokens_context: Optional[int] = None,
        *,
        apply_metric_scale: bool = True,
        align_world_direction: bool = True,
        shared_focal: bool | None = None,
        fov: float | Tensor | None = None,
        pose_graph_mode: Literal['rigid', 'similar'] = 'similar',
    ):
        raise NotImplementedError()
    
    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def dtype(self) -> torch.dtype:
        return self.model.dtype
    
    @property
    def num_frames(self) -> int:
        return len(self.images)

    @overload
    def predict_up_direction(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[False] = False) -> dict[int, Tensor] | None: ...
    @overload
    def predict_up_direction(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[True]) -> Tensor | None: ...
    def predict_up_direction(self, frames: Iterable[int] | None = None, *, return_tensor: bool = False) -> dict[int, Tensor] | Tensor | None:
        raise NotImplementedError()

    @overload
    def predict_camera_intrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[False] = False) -> dict[int, Tensor]: ...
    @overload
    def predict_camera_intrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: Literal[True]) -> Tensor: ...
    def predict_camera_intrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: bool = False) -> dict[int, Tensor] | Tensor:
        "Retrieve camera intrinsic parameters."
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
    def predict_camera_extrinsics(self, frames: Iterable[int] | None = None, *, return_tensor: bool = False) -> dict[int, Tensor] | Tensor:
        "Get global camera extrinsics. It will trigger a global pose graph optimization if for the first time, fusing pairwise camera transformations."
        raise NotImplementedError()

    def predict_support_frame_indices(self, coverage: float = 0.95, max_support_frames: int | None = None) -> list[int]:
        "Get indices of support frames selected using predicted visibility coverage."
        raise NotImplementedError()

    def predict_maps(
        self, 
        queries: Iterable[tuple[int, int]],
        **kwargs
    ) -> dict[tuple[int, int], dict[str, Tensor]]:
        """General purpose map querying. 
        """
        raise NotImplementedError()