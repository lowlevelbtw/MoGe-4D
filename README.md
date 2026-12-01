# MoGe-4D: Efficient, Flexible, and Unified Dense 4D Reconstruction and Tracking

<div align="center">
  <a href="https://arxiv.org/abs/2611.32198"><img src="https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://microsoft.github.io/MoGe-4D"><img src="https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/microsoft/MoGe-4D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue" alt="Hugging Face Model"></a>
</div>

MoGe-4D is a unified model for dynamic 4D reconstruction, camera estimation, and dense 3D tracking from RGB videos or image collections. ***Check our [Project Page](https://microsoft.github.io/MoGe-4D) for video showcases and a concise blog-style walkthrough of our method!***

## 🌟 Features

* **Unified metric 4D geometry & motion**: One model recovers metric 3D point maps, depth, camera intrinsics & poses, and dense 3D trajectories—plus uncertainty, visibility, dynamic, and sky masks—from RGB videos or unordered image collections.
* **On-demand context–query inference**: Encodes input frames once as shared scene context, then queries any `(source, target)` frame pairs on demand—unifying video depth `(i, i)`, multi-view 3D reconstruction `({i}, j)`, and dense 3D tracking `(i, {j})` through a single interface.

It also comes with several practical extras:

* **Gravity-aligned world frame\***: Predicts the gravity (up) direction to align the reconstructed world frame with physical vertical (`+Z` up).
* **Surface tangents, normals & per-pixel affine motion\***: Predicts surface tangent maps that yield both surface normals and local per-pixel affine transformations of surface points across frames (useful e.g. for 2D/3D Gaussian deformation).
* **Flexible resolution & aspect ratio**: Works with arbitrary or mixed frame resolutions and aspect ratios, with independent control over context and query resolutions.
* **Automatic support frame selection**: Selects a compact set of key frames by predicted visibility coverage for efficient 4D reconstruction.

<sub>\* *Surface tangents/normals and gravity/up direction are jointly trained auxiliary capabilities and are not separately benchmarked in the paper.*</sub>

## 📦 Installation

Requires **Python >= 3.10**, **PyTorch >= 2.10** (for `torch.nn.attention.varlen`), and a CUDA-capable GPU.

### Using `uv` (recommended for a fresh environment)

```bash
git clone https://github.com/microsoft/MoGe-4D.git
cd MoGe-4D
uv sync
```

This creates a `.venv/` and installs `moge4d` in editable mode. Run commands via `uv run ...` or activate with `source .venv/bin/activate`. If you need a specific CUDA build of PyTorch matching your driver, run:

```bash
uv pip install --torch-backend=auto "torch>=2.10" --reinstall
```

### Using `pip` (recommended for an existing environment)

```bash
# Optional: create an isolated environment first
python -m venv .venv && source .venv/bin/activate

git clone https://github.com/microsoft/MoGe-4D.git
cd MoGe-4D
pip install -e .
```

Or install directly from GitHub without cloning:

```bash
pip install git+https://github.com/microsoft/MoGe-4D.git
```

> **Note on PyTorch CUDA builds:** Make sure your installed PyTorch (`>= 2.10`) matches your local CUDA driver (e.g. `pip install "torch>=2.10" --index-url https://download.pytorch.org/whl/cu128`).

For the **RigIDTrack** Blender data-generation pipeline (which requires a separate Python 3.11 / Blender 4.5.2 environment), see [`rigidtrack/README.md`](rigidtrack/README.md) and [`requirements-rigidtrack.txt`](requirements-rigidtrack.txt).

## 🤗 Pretrained Models

Pretrained weights are hosted on the Hugging Face Hub at [`microsoft/MoGe-4D`](https://huggingface.co/microsoft/MoGe-4D) and are downloaded automatically when passed to `MoGe4DModel.from_pretrained("microsoft/MoGe-4D")`. You can also pass a local checkpoint `.pt` file or a local release directory containing `config.json` and `model.safetensors`.

## 💡 Minimal Code Example

MoGe-4D follows a **context–query** Python API: call `model.infer(images)` to encode the input frames into an `InferenceSession` as shared context, then call `session.predict_*` to retrieve camera parameters and query arbitrary `(source, target)` frame pairs on demand.

```python
import torch
from moge4d.model import MoGe4DModel
from moge4d.utils.io import read_video

device = torch.device("cuda")

# 1. Load the pretrained model (downloads automatically from Hugging Face Hub)
model = MoGe4DModel.from_pretrained("microsoft/MoGe-4D").to(device).eval()
model.enable_mixed_precision("bf16", inference=True)

# 2. Load input frames as float32 tensor (N, 3, H, W) in [0, 1]
#    (A list of (3, H_i, W_i) tensors is also supported for mixed resolutions.)
frames_np, _ = read_video("path/to/video.mp4")
frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float().div_(255.0).to(device)

# 3. Encode the sequence once to create a reusable inference session
session = model.infer(frames)

# 4. Predict camera parameters (solved lazily and cached in the session)
intrinsics = session.predict_camera_intrinsics(return_tensor=True)   # (N, 3, 3) normalized intrinsics
extrinsics = session.predict_camera_extrinsics(return_tensor=True)   # (N, 4, 4) world-to-camera (OpenCV)

# 5a. Query per-frame depth & geometry via self-queries (i, i)
self_queries = [(i, i) for i in range(session.num_frames)]
depth_out = session.predict_maps(
    self_queries,
    return_depth_map=True,
    return_point_map_world=True,
    return_normal_map_world=True,
    return_sky_mask=True,
    return_dynamic_mask=True,
)
# depth_out[(i, i)] contains:
#   "depth_map":         (H, W) metric depth in camera i
#   "point_map_world":   (H, W, 3) metric 3D points in world coordinates (+Z up)
#   "normal_map_world":  (H, W, 3) unit surface normals in world coordinates
#   "sky_mask":          (H, W) sky probability in [0, 1]
#   "dynamic_mask":      (H, W) dynamic content probability in [0, 1]

# 5b. Query dense 3D tracking / 4D reconstruction via cross-frame queries (src, tgt)
#     Select key support frames automatically by visibility coverage, then track them across all frames:
support_frames = session.predict_support_frame_indices(coverage=0.95, max_support_frames=16)
track_queries = [(src, tgt) for src in support_frames for tgt in range(session.num_frames)]
track_out = session.predict_maps(
    track_queries,
    return_point_map_world=True,
    return_visibility_mask=True,
    return_uncertainty_map=True,
)
# track_out[(src, tgt)] describes every pixel of frame `src` at frame `tgt`'s time:
#   "point_map_world":       (H, W, 3) tracked 3D locations in world coordinates
#   "visibility_mask":       (H, W) visibility probability of source pixels in target frame
#   "uncertainty_map_world": (H, W) absolute point uncertainty
```

### Key `InferenceSession` Methods

| Method | Description |
| --- | --- |
| `session.predict_camera_intrinsics(frames=None, return_tensor=False)` | Normalized `3×3` camera intrinsics. |
| `session.predict_camera_extrinsics(frames=None, return_tensor=False)` | `4×4` world-to-camera extrinsics in OpenCV camera convention (`+X` right, `+Y` down, `+Z` forward; world `+Z` up). |
| `session.predict_maps(queries, ...)` | Returns a dict `{(src, tgt): {...}}` of requested maps (`point_map_{allo,ego,world}`, `depth_map`, `tangent_map_{allo,ego,world}`, `normal_map_{allo,ego,world}`, `uncertainty_map_{allo,ego,world}`, `dynamic_mask`, `visibility_mask`, `sky_mask`). |
| `session.predict_support_frame_indices(coverage=0.95, max_support_frames=None)` | Greedily selects a sorted subset of source frames covering the sequence's visible scene content. |
| `session.predict_up_direction(frames=None, return_tensor=False)` | Unit world-up (anti-gravity) vectors in each camera's coordinates (`(0, -1, 0)` for a level camera). |

For full parameter details (such as fixed `fov`, `apply_metric_scale`, `align_world_direction`, `num_tokens_context`, `num_tokens_query`, and chunking options), see the docstrings in [`moge4d/model/moge4d.py`](moge4d/model/moge4d.py).

## 🎬 Inference Demo (CLI)

> **Note:** The CLI inference script is provided as a **visualization demo** — it primarily renders and saves visualization videos for quick inspection and reference. For practical use and downstream applications, we strongly recommend calling `MoGe4DModel` and `InferenceSession` directly from Python (as shown above) so you can query only the specific frames and outputs you need.

Gaussian splatting video rendering (`--render-mode gs`, the default for `recon4d`) uses [`gsplat`](https://github.com/nerfstudio-project/gsplat), which is kept optional so core Python usage requires no CUDA compilation. Install it if you want GS-rendered demo videos, or pass `--render-mode pcd` for point-cloud rendering without `gsplat`:

```bash
# Install optional gsplat dependency for GS demo rendering
pip install -e ".[demo]"      # or: uv sync --extra demo
# (requires a matching CUDA toolkit if no prebuilt wheel is available)
```

`moge4d.scripts.infer` supports chaining `input` with task subcommands (`recon4d`, `recon3d`, `depth`):

```bash
# Dynamic 4D reconstruction demo video (writes overview.mp4 by default; add --save-all-views for standalone views)
python -m moge4d.scripts.infer \
    --pretrained microsoft/MoGe-4D \
    --output ./infer_output \
    input --path path/to/video.mp4 --slice 0:100:1 \
    recon4d --source support_frames

# Chain multiple tasks on the same encoded input (or chain multiple inputs)
python -m moge4d.scripts.infer \
    --pretrained microsoft/MoGe-4D \
    --output ./infer_output \
    input --path path/to/video.mp4 --resize 640 \
    recon4d \
    recon3d --render-video \
    depth --render-video
```

Run `python -m moge4d.scripts.infer --help` (and `--help` on each subcommand, e.g. `python -m moge4d.scripts.infer recon4d --help`) for all available options.

## 🧩 RigIDTrack

This repository also includes **RigIDTrack** ([`rigidtrack/`](rigidtrack/)), a **compact dense 4D representation** together with a **Blender compression & rendering pipeline**. Feed **any animated Blender scene** (rigid, articulated, or deforming) into the pipeline to automatically export photorealistic **RGB-D**, camera parameters, and **RigIDTrack** motion annotations (`id.png` + `track.npz`).

By compressing per-pixel 3D motion into a compact set of affine-moving bodies, RigIDTrack makes it practical to build, store, and load large-scale, pixel-accurate 4D ground truth for training and evaluating dynamic 4D models. Learn more on the [RigIDTrack section of our Project Page](https://microsoft.github.io/MoGe-4D#rigidtrack), or see [`rigidtrack/README.md`](rigidtrack/README.md) for setup and usage instructions.

## ⚖️ License

MoGe-4D code is released under the MIT license, except for DINOv2 code in [`moge4d/model/modules/dinov2`](moge4d/model/modules/dinov2) which is released by Meta AI under the Apache 2.0 license.
See [`LICENSE`](LICENSE) and [`moge4d/model/modules/dinov2/LICENSE`](moge4d/model/modules/dinov2/LICENSE) for more details.

## 📜 Citation

If you find our work useful in your research, please consider citing our paper:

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
