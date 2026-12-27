# MoGe-4D: Efficient, Flexible, and Unified Dense 4D Reconstruction and Tracking

<div align="center">
  <a href="https://arxiv.org/abs/2611.32198"><img src="https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://microsoft.github.io/MoGe-4D"><img src="https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/microsoft/MoGe-4D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue" alt="Hugging Face Model"></a>
</div>

MoGe-4D is a unified model for dynamic 4D reconstruction, camera estimation, and dense 3D tracking from RGB videos or unordered image collections. See the [Project Page](https://microsoft.github.io/MoGe-4D) for video results and method overview.

## 🌟 Features

- **Unified metric 4D geometry and motion**: Recovers metric 3D point maps, depth, camera intrinsics and poses, and dense 3D trajectories, together with uncertainty, visibility, dynamic, and sky masks.
- **Context-query inference**: Encodes input frames once as shared scene context, then queries arbitrary `(source, target)` frame pairs on demand, covering video depth `(i, i)`, multi-view 3D reconstruction `({i}, j)`, and dense 3D tracking `(i, {j})` through one interface.

Additional capabilities:

- **Gravity-aligned world frame\***: Predicts per-frame camera up directions to align the world frame with physical vertical (`+Z` up).
- **Surface tangents and normals\***: Predicts surface tangent maps yielding unit surface normals and local per-pixel affine surface deformations across frames (e.g., for 2D/3D Gaussian deformation).
- **Arbitrary resolutions and aspect ratios**: Accepts uniform or mixed-resolution frame lists, with separate token budgets for context encoding and pairwise queries.
- **Automatic support frame selection**: Selects a compact subset of source frames from predicted visibility coverage for efficient 4D reconstruction.

<sub>\* Gravity/up direction and surface tangents/normals are jointly trained auxiliary outputs and are not separately benchmarked in the paper.</sub>

## 📦 Installation

Requires Python `>= 3.10`, PyTorch `>= 2.10` (for `torch.nn.attention.varlen`), and a CUDA GPU.

```bash
git clone https://github.com/microsoft/MoGe-4D.git
cd MoGe-4D

# With uv
uv sync
source .venv/bin/activate

# Or with pip (in your active environment)
pip install -e .
```

To install directly without cloning:

```bash
pip install git+https://github.com/microsoft/MoGe-4D.git
```

Make sure the installed PyTorch build (`>= 2.10`) matches your CUDA driver (for example, `uv pip install --torch-backend=auto "torch>=2.10" --reinstall` or `pip install --force-reinstall "torch>=2.10" --index-url https://download.pytorch.org/whl/cu128`).

## 💡 Usage

### Python API

Pretrained weights are hosted at [`microsoft/MoGe-4D`](https://huggingface.co/microsoft/MoGe-4D) and downloaded automatically by `MoGe4DModel.from_pretrained("microsoft/MoGe-4D")`. Local `.pt` checkpoints and directories containing `config.json` and `model.safetensors` are also supported.

Replace `path/to/video.mp4` with a short clip. The Python example keeps dense maps for every requested frame pair in GPU memory.

```python
import torch
from moge4d.model import MoGe4DModel
from moge4d.utils.io import read_video

device = torch.device("cuda")

model = MoGe4DModel.from_pretrained("microsoft/MoGe-4D").to(device).eval()
model.enable_mixed_precision("bf16", inference=True)

# Load frames as (N, 3, H, W) float32 in [0, 1]; a list of (3, H_i, W_i) tensors also works.
frames_np, _ = read_video("path/to/video.mp4")
frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float().div_(255.0).to(device)

# Encode the sequence once into a reusable session.
session = model.infer(frames)

# Camera parameters (solved lazily and cached in the session).
intrinsics = session.predict_camera_intrinsics(return_tensor=True)  # (N, 3, 3) normalized
extrinsics = session.predict_camera_extrinsics(return_tensor=True)  # (N, 4, 4) world-to-camera (OpenCV)

# Per-frame geometry via self-queries (i, i).
self_queries = [(i, i) for i in range(session.num_frames)]
depth_out = session.predict_maps(
    self_queries,
    return_depth_map=True,
    return_point_map_world=True,
    return_normal_map_world=True,
    return_sky_mask=True,
    return_dynamic_mask=True,
)
# depth_out[(i, i)] keys:
#   "depth_map"         (H, W)     metric depth in camera i
#   "point_map_world"   (H, W, 3)  metric 3D points in world coordinates (+Z up)
#   "normal_map_world"  (H, W, 3)  unit surface normals in world coordinates
#   "sky_mask"          (H, W)     sky probability in [0, 1]
#   "dynamic_mask"      (H, W)     dynamic content probability in [0, 1]

# Dense 3D tracking / 4D reconstruction via cross-frame queries (src, tgt).
support_frames = session.predict_support_frame_indices(coverage=0.95, max_support_frames=16)
track_queries = [(src, tgt) for src in support_frames for tgt in range(session.num_frames)]
track_out = session.predict_maps(
    track_queries,
    return_point_map_world=True,
    return_visibility_mask=True,
    return_uncertainty_map=True,
)
# track_out[(src, tgt)] describes every pixel of frame `src` at frame `tgt`'s time:
#   "point_map_world"        (H, W, 3)  tracked 3D positions in world coordinates
#   "visibility_mask"        (H, W)     visibility probability in target frame
#   "uncertainty_map_world"  (H, W)     absolute point uncertainty (allo/ego maps also returned)
```

#### `InferenceSession` Methods

| Method | Description |
| --- | --- |
| `predict_camera_intrinsics(frames=None, return_tensor=False)` | Normalized `3×3` camera intrinsics. |
| `predict_camera_extrinsics(frames=None, return_tensor=False)` | `4×4` world-to-camera extrinsics in OpenCV convention (`+X` right, `+Y` down, `+Z` forward; world `+Z` up). |
| `predict_maps(queries, ...)` | Returns `{(src, tgt): {...}}` for requested outputs (`point_map_{allo,ego,world}`, `depth_map`, `tangent_map_{allo,ego,world}`, `normal_map_{allo,ego,world}`, `uncertainty_map_{allo,ego,world}`, `dynamic_mask`, `visibility_mask`, `sky_mask`). |
| `predict_support_frame_indices(coverage=0.95, max_support_frames=None)` | Greedily selects a sorted subset of source frames covering the visible scene. |
| `predict_up_direction(frames=None, return_tensor=False)` | Unit world-up (anti-gravity) vectors in each camera's coordinates (`(0, -1, 0)` for a level camera). |

See the docstrings in [`moge4d/model/moge4d.py`](moge4d/model/moge4d.py) for additional options such as fixed `fov`, `apply_metric_scale`, `align_world_direction`, `num_tokens_context`, `num_tokens_query`, and chunking parameters.

### Visualization Demo (CLI)

`moge4d.scripts.infer` is a CLI for rendering visualization videos and quick inspection. For downstream integration, use `MoGe4DModel` and `InferenceSession` directly from Python.

By default, `recon4d` renders with 2D Gaussian splatting (`--render-mode gs`), which requires the optional [`gsplat`](https://github.com/nerfstudio-project/gsplat) dependency. If no prebuilt extension is available, the first run requires a compatible CUDA toolkit and C++ compiler. Pass `--render-mode pcd` for point-cloud rendering without `gsplat`, or install the demo extra:

```bash
pip install -e ".[demo]"   # or: uv sync --extra demo
```

The CLI chains `input` with one or more task subcommands (`recon4d`, `recon3d`, `depth`):

```bash
# Dynamic 4D reconstruction video (writes overview.mp4; add --save-all-views for individual views)
python -m moge4d.scripts.infer \
    --pretrained microsoft/MoGe-4D \
    --output ./infer_output \
    input --path path/to/video.mp4 --slice 0:100:1 \
    recon4d

# Chain multiple tasks on the same encoded input
python -m moge4d.scripts.infer \
    --pretrained microsoft/MoGe-4D \
    --output ./infer_output \
    input --path path/to/video.mp4 \
    recon4d \
    recon3d --render-video \
    depth --render-video
```

Run `python -m moge4d.scripts.infer --help` or `python -m moge4d.scripts.infer <subcommand> --help` for all options.

## 🧩 RigIDTrack

[`rigidtrack/`](rigidtrack/) provides the RigIDTrack 4D motion representation and its Blender compression and rendering pipeline. Given an animated `.blend` scene (rigid, articulated, or deforming), it compresses per-pixel 3D motion into a compact set of affine-moving bodies and exports RGB-D frames, camera metadata, and motion annotations (`id.png` and `track.npz`).

RigIDTrack requires a separate Python 3.11 / Blender 4.5.2 environment (`requirements-rigidtrack.txt`). See [`rigidtrack/README.md`](rigidtrack/README.md) for setup and usage, and the [Project Page](https://microsoft.github.io/MoGe-4D#rigidtrack) for an overview.

## ⚖️ License

| Component | License |
| --- | --- |
| MoGe-4D and RigIDTrack source code, excluding the DINOv2 code below | [MIT](LICENSE) |
| [DINOv2 code](moge4d/model/modules/dinov2/) from Meta AI | [Apache 2.0](moge4d/model/modules/dinov2/LICENSE) |
| [Pretrained MoGe-4D weights](https://huggingface.co/microsoft/MoGe-4D) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (attribution required, noncommercial use only) |

The non-commercial license for the model weights reflects usage restrictions imposed by some of the non-commercial datasets used for training.

## 📜 Citation

```bibtex
@misc{wang2026moge4d,
  title         = {MoGe-4D: Efficient, Flexible, and Unified Dense 4D Reconstruction and Tracking},
  author        = {Ruicheng Wang and Linlin Xin and Sicheng Xu and Jianfeng Xiang and Zelong Lv and Yu Deng and Yue Dong and Guangzhong Sun and Tong Zhang and Jiaolong Yang},
  year          = {2026},
  eprint        = {2611.32198},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.32198}
}
```
