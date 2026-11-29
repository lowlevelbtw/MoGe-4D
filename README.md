# MoGe-4D: Accurate Monocular 4D Geometry and Motion Estimation

<div align="center">
  <a href="https://arxiv.org/abs/XXXX.XXXXX"><img src="https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://microsoft.github.io/MoGe-4D"><img src="https://img.shields.io/badge/Project_Page-Website-green?logo=googlechrome&logoColor=white" alt="Project Page"></a>
  <a href="https://huggingface.co/microsoft/MoGe-4D"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-blue" alt="Hugging Face Model"></a>
</div>

MoGe-4D is a unified model for dynamic 4D reconstruction, camera estimation, and dense 3D tracking from monocular RGB videos or image collections. ***Check our [Project Page](https://microsoft.github.io/MoGe-4D) for interactive results and videos!***

## 🌟 Features

* **Unified 4D geometry & motion**: Recovers metric 3D point maps, depth maps, surface tangents & normals, camera intrinsics & extrinsics, up direction, and dense 3D trajectories along with uncertainty, visibility, dynamic, and sky masks — all from a single model.
* **Encode-once, query-many architecture**: Encodes an input video or image set once into a reusable `InferenceSession`, then answers arbitrary `(source, target)` frame-pair queries on demand:
  * `(i, i)` — video depth, normals, and per-frame geometry
  * `({i_1, i_2, ...}, j)` — multi-view 3D reconstruction in a common frame
  * `(i, {j_1, j_2, ...})` — dense 3D point tracking and scene flow
* **Metric scale & gravity-aligned world frame**: Predicts global metric scale and camera up-direction to produce metric reconstructions in a consistent world coordinate frame (`+Z` up), with optional known horizontal FOV input.
* **Flexible resolution & aspect ratio**: Accepts uniform-size tensors `(N, 3, H, W)` or lists of variable-size frames `[(3, H_i, W_i), ...]`. Context encoding resolution (`num_tokens_context`) and query decoding resolution (`num_tokens_query`) are decoupled.
* **Visibility-based support frame selection**: Automatically selects a compact set of key source frames (`session.predict_support_frame_indices()`) that cover the visible scene content for efficient 4D reconstruction.

## 📦 Installation

Requires **Python >= 3.10**, **PyTorch >= 2.10** (for `torch.nn.attention.varlen`), and a CUDA-capable GPU.

```bash
git clone https://github.com/microsoft/MoGe-4D.git
cd MoGe-4D
pip install -e .
```

Or install directly from GitHub:

```bash
pip install git+https://github.com/microsoft/MoGe-4D.git
```

> **Note on PyTorch & `gsplat`:** Make sure your installed PyTorch (`>= 2.10`) matches your local CUDA toolkit (for example, `pip install torch --index-url https://download.pytorch.org/whl/cu128`). `gsplat>=1.4` is used for 2D Gaussian Splatting visualization in the inference demo script.

For the **RigIDTrack** Blender data-generation pipeline (which requires a separate Python 3.11 / Blender 4.5.2 environment), see [`rigidtrack/README.md`](rigidtrack/README.md) and [`requirements-rigidtrack.txt`](requirements-rigidtrack.txt).

## 🤗 Pretrained Models

Pretrained weights are hosted on the Hugging Face Hub at [`microsoft/MoGe-4D`](https://huggingface.co/microsoft/MoGe-4D) and are downloaded automatically when passed to `MoGe4DModel.from_pretrained("microsoft/MoGe-4D")`. You can also pass a local checkpoint `.pt` file or a local release directory containing `config.json` and `model.safetensors`.

## 💡 Minimal Code Example

MoGe-4D exposes an **encode-once, query-many** Python API: call `model.infer(images)` to encode the clip into an `InferenceSession`, then call `session.predict_*` to retrieve camera parameters and query arbitrary `(source, target)` frame pairs on demand.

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
up_dir = session.predict_up_direction(return_tensor=True)            # (N, 3) camera-space up vectors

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
| `session.predict_up_direction(frames=None, return_tensor=False)` | Camera-space unit up vectors (`(0, -1, 0)` for a level camera). |
| `session.predict_support_frame_indices(coverage=0.95, max_support_frames=None)` | Greedily selects a sorted subset of source frames covering the sequence's visible scene content. |
| `session.predict_maps(queries, ...)` | Returns a dict `{(src, tgt): {...}}` of requested maps (`point_map_{allo,ego,world}`, `depth_map`, `tangent_map_{allo,ego,world}`, `normal_map_{allo,ego,world}`, `uncertainty_map_{allo,ego,world}`, `dynamic_mask`, `visibility_mask`, `sky_mask`). |

For full parameter details (such as fixed `fov`, `apply_metric_scale`, `align_world_direction`, `num_tokens_context`, `num_tokens_query`, and chunking options), see the docstrings in [`moge4d/model/moge4d.py`](moge4d/model/moge4d.py).

## 🎬 Inference Demo (CLI)

> **Note:** The CLI inference script is provided as a **visualization demo** — it primarily renders and saves visualization videos for quick inspection and reference. For practical use and downstream applications, we strongly recommend calling `MoGe4DModel` and `InferenceSession` directly from Python (as shown above) so you can query only the specific frames and outputs you need.

`moge4d.scripts.infer` supports chaining `input` with task subcommands (`recon4d`, `recon3d`, `depth`):

```bash
# Dynamic 4D reconstruction demo video
python -m moge4d.scripts.infer \
    --pretrained microsoft/MoGe-4D \
    --output ./infer_output \
    input --path path/to/video.mp4 --slice 0:100:1 \
    recon4d --source support_frames --render-video

# Chain multiple tasks on the same encoded input (or chain multiple inputs)
python -m moge4d.scripts.infer \
    --pretrained microsoft/MoGe-4D \
    --output ./infer_output \
    input --path path/to/video.mp4 --resize 640 \
    recon4d --render-video \
    recon3d --render-video \
    depth --render-video
```

Run `python -m moge4d.scripts.infer --help` (and `--help` on each subcommand, e.g. `python -m moge4d.scripts.infer recon4d --help`) for all available options.

## 🧩 RigIDTrack

This repository also includes **RigIDTrack** ([`rigidtrack/`](rigidtrack/)), our compact 4D motion representation and Blender rendering/compression pipeline for generating dense 4D supervision from dynamic 3D scenes. Instead of storing dense per-pixel trajectories across all frame pairs, RigIDTrack stores a per-frame pixel ID map (`id.png`) paired with per-ID affine transformations (`track.npz`), enabling exact on-the-fly reconstruction of dense 3D correspondences between arbitrary frame pairs.

Please refer to [`rigidtrack/README.md`](rigidtrack/README.md) for setup (Blender 4.5.2 / Python 3.11) and usage instructions.

## ⚖️ License

MoGe-4D code is released under the MIT license, except for DINOv2 code in [`moge4d/model/modules/dinov2`](moge4d/model/modules/dinov2) which is released by Meta AI under the Apache 2.0 license.
See [`LICENSE`](LICENSE) and [`moge4d/model/modules/dinov2/LICENSE`](moge4d/model/modules/dinov2/LICENSE) for more details.

## 📜 Citation

If you find our work useful in your research, please consider citing our paper:

```bibtex
@misc{wang2026moge4d,
  title={MoGe-4D: ...}, % TODO: update with final paper title
  author={...},         % TODO: update with full author list
  year={2026},
  eprint={XXXX.XXXXX},  % TODO: update with arXiv ID
  archivePrefix={arXiv},
  primaryClass={cs.CV}
}
```
