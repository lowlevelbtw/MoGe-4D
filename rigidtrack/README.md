# RigIDTrack

**RigIDTrack** is a **compact dense 4D representation** paired with a **Blender compression & rendering pipeline**. Given **any animated `.blend` scene**—rigid, articulated, or deforming—it automatically compresses scene motion into a compact set of affine-moving bodies and renders photorealistic **RGB-D**, camera parameters, and per-frame **RigIDTrack** annotations (`id.png` + `track.npz`).

With RigIDTrack, dense 3D correspondences and long-range trajectories between **any** pair of frames can be reconstructed on the fly at a fraction of the storage cost of per-pixel tracks, making it practical to generate and train on large-scale synthetic 4D datasets. See the [RigIDTrack section on the MoGe-4D Project Page](https://microsoft.github.io/MoGe-4D#rigidtrack) for visual illustrations and method details.

## 📦 Environment Setup

RigIDTrack relies on Blender as a Python module (`bpy==4.5.2`), which requires **Python 3.11** and should be installed in a **separate environment** from `moge4d`. Dependencies are listed in [`requirements-rigidtrack.txt`](../requirements-rigidtrack.txt).

### Using `uv` (recommended)

```bash
uv venv .venv-rigidtrack --python 3.11
source .venv-rigidtrack/bin/activate
uv pip install -r requirements-rigidtrack.txt
```

### Using `pip` / `conda`

```bash
conda create -n rigidtrack python=3.11 -y
conda activate rigidtrack
pip install -r requirements-rigidtrack.txt
```

## 🚀 Usage

Run both scripts from the repository root against the same `--blend` file and `--output` directory:

```bash
# 1. Render photorealistic RGB frames (Cycles)
python -m rigidtrack.render_rgb \
    --blend path/to/scene.blend \
    --output ./rigidtrack_output/scene \
    --cycles-device GPU

# 2. Compress scene motion into affine bodies & render depth, camera, and RigIDTrack
python -m rigidtrack.render_rigidtrack \
    --blend path/to/scene.blend \
    --output ./rigidtrack_output/scene \
    --cycles-device GPU
```

### Common Options

- `--frame-start`, `--frame-end`: Override the frame range defined in the `.blend` file.
- `--cycles-device [CPU|GPU]`: Cycles rendering device (`render_rgb` defaults to `CPU`; `render_rigidtrack` defaults to `GPU`, using OptiX/CUDA when available and falling back to CPU).
- `--samples` / `--max-bounces` / `--motion-blur` (`render_rgb` only): Control Cycles quality and motion blur.
- `--verbose-render`: Print Blender's raw render logs.

Run `python -m rigidtrack.render_rgb --help` or `python -m rigidtrack.render_rigidtrack --help` for full option lists.

## 📁 Output Format

Running both commands produces a self-contained scene directory:

```text
rigidtrack_output/scene/
├── scene_meta.json          # {"frames": ["0001", "0002", ...]}
├── 0001/
│   ├── image.jpg            # RGB image (JPEG)
│   ├── depth.png            # 16-bit quantized log-depth (inf = sky/background)
│   ├── id.png               # Per-pixel integer body ID map (-1 = invalid/sky)
│   ├── track.npz            # Per-body 4x4 canonical-to-world affine transforms
│   └── meta.json            # Normalized 3x3 intrinsics & 4x4 OpenCV world-to-camera extrinsics
├── 0002/
│   └── ...
```

### Representation Details

- **`id.png`**: Encodes an `int32` body ID per pixel (`-1` for invalid/sky; static background shares a single body ID). Read with [`moge4d.utils.io.read_index_map`](../moge4d/utils/io.py).
- **`track.npz`**: Contains `transformations` of shape `(B, 4, 4)` (`float32`), where `transformations[b]` is the `4×4` affine matrix $M_{b,t}$ mapping body `b`'s canonical rest frame to world coordinates at frame `t`.
- **`depth.png`**: 16-bit log-quantized metric depth (`inf` for sky/empty background, `nan` for invalid). Read with [`moge4d.utils.io.read_depth`](../moge4d/utils/io.py).
- **`meta.json`**: Camera `intrinsics` (`3×3`, normalized to `[0, 1]`) and `extrinsics` (`4×4`, OpenCV world-to-camera: `+X` right, `+Y` down, `+Z` forward).

## ⚙️ Supported Blender Features & Limitations

### Well-Supported
- **General polygonal meshes at scale**: Works with arbitrary face valences (triangles, quads, and n-gons) and scales to complex production scenes with thousands of objects and millions of polygons.
- **Non-destructive modifiers & Geometry Nodes**: Supports skeletal/armature animation, shape keys, physics/soft-body deformation, subdivision, boolean modifiers, and Geometry Nodes, as long as polygon attributes propagate through evaluation.
- **Alpha-mapped materials & shader node trees**: Automatically traces material node graphs (`Principled BSDF`, `Transparent BSDF`, `Mix`/`Add Shader`, and shader node groups) and thresholds opacity at `alpha > 0.1` (`<= 0.1` is treated as fully transparent; `> 0.1` as a solid surface). This cleanly supports alpha-cutout geometry (e.g., foliage, decals) while ensuring tracked IDs and depths are never corrupted by semi-transparent blending.
- **Object instancing**: Tracks multiple instances of the same mesh independently.

### Known Limitations & Edge Cases
- **Single-polygon tracking granularity**: Each mesh polygon is the finest unit of affine tracking. If a single polygon is split apart into independently moving pieces, expanded by modifiers/Geometry Nodes into complex non-rigid geometry, or disappears mid-sequence, its tracking may be inaccurate and is not guaranteed to be filtered out automatically.
- **Volumes**: Volume-only objects/shaders are preserved in RGB rendering (`render_rgb`) but treated as transparent and ignored in `render_rigidtrack` (`depth.png`, `id.png`, `track.npz`), so they are neither tracked nor occlude surfaces behind them.
- **Massive instancing (ID collisions)**: Instance IDs combine an object's `pass_index` with a `float32` per-instance random value. When one object is instanced hundreds to thousands of times, `float32` precision can cause collisions between instances; colliding dynamic instances are marked as invalid (colliding static instances are still merged into static body `0`).

## 💡 Reading & Reconstructing Dense 3D Correspondences

For any source frame $i$ and target frame $j$, a pixel $p$ with body ID $b = \text{id}_i(p)$ transforms from source camera coordinates to target camera coordinates via:

$$T_{i \to j}(p) = E_j \, M_{b,j} \, M_{b,i}^{-1} \, E_i^{-1}$$

Use [`moge4d.utils.rigidtrack.get_transformation_map`](../moge4d/utils/rigidtrack.py) to compute this per-pixel map and warp source 3D points to any target frame:

```python
import json
from pathlib import Path
import numpy as np
import utils3d_moge4d as utils3d
from moge4d.utils.io import read_depth, read_index_map
from moge4d.utils.rigidtrack import get_transformation_map

scene_dir = Path("rigidtrack_output/scene")
src_dir, tgt_dir = scene_dir / "0001", scene_dir / "0010"

# Load source depth, body IDs, and per-frame transforms & camera metadata
src_depth = read_depth(src_dir / "depth.png")
src_id = read_index_map(src_dir / "id.png")
src_M = np.load(src_dir / "track.npz")["transformations"]
tgt_M = np.load(tgt_dir / "track.npz")["transformations"]
src_meta = json.loads((src_dir / "meta.json").read_text())
tgt_meta = json.loads((tgt_dir / "meta.json").read_text())

src_K = np.array(src_meta["intrinsics"], dtype=np.float32)
src_E = np.array(src_meta["extrinsics"], dtype=np.float32)
tgt_E = np.array(tgt_meta["extrinsics"], dtype=np.float32)

# Unproject source depth to source-camera 3D points (H, W, 3)
pts_src = utils3d.np.depth_map_to_point_map(src_depth, intrinsics=src_K)

# Compute per-pixel camera_src -> camera_tgt affine transform map (H, W, 4, 4)
T_src_to_tgt, valid = get_transformation_map(
    src_id,
    src_transformations=src_M,
    src_extrinsics=src_E,
    tgt_transformations=tgt_M,
    tgt_extrinsics=tgt_E,
)

# Warp every source pixel's 3D location to target frame's time and camera coordinates
pts_src_at_tgt = (T_src_to_tgt[..., :3, :3] @ pts_src[..., None])[..., 0] + T_src_to_tgt[..., :3, 3]
```
