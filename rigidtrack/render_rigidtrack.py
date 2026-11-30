import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import sys
import bpy
from time import time
from pathlib import Path
import json
from typing import *
import itertools
from dataclasses import dataclass
from contextlib import redirect_stdout, nullcontext
from concurrent.futures import ThreadPoolExecutor
import io

import click
import numpy as np
import cv2
from tqdm import tqdm, trange
from PIL import Image, PngImagePlugin
try:
    import utils3d_moge4d as utils3d
except ImportError:
    import utils3d
import unicodedata

from .shader import set_shader_rigidtrack
from .tracker import compress_scene_motion
from .utils import BlenderSilent, is_mesh_object_locally_static


def set_mesh_attribute_rigidtrack(mesh: bpy.types.Mesh, offset: int = 1):
    """
    Append `poly_id` and `poly_uv` attributes to a mesh.
    offset starts from at least 1 to avoid black (0, 0, 0) color
    """
    # polygon index
    if "poly_id" in mesh.attributes:
        mesh.attributes.remove(mesh.attributes["poly_id"])
    poly_id_layer = mesh.attributes.new(name="poly_id", type='INT', domain='FACE')
    poly_id_layer.data.foreach_set('value', np.arange(offset, offset + len(mesh.polygons), dtype=np.int32) % 2 ** 24)

    # polygon uv
    if "poly_uv" in mesh.attributes:
        mesh.attributes.remove(mesh.attributes["poly_uv"])
    poly_uv_layer = mesh.attributes.new(name="poly_uv", type='FLOAT2', domain='CORNER')

    loop_start_array = np.empty(len(mesh.polygons), dtype=np.int32)
    loop_total_array = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get('loop_start', loop_start_array)
    mesh.polygons.foreach_get('loop_total', loop_total_array)
    angle = -0.75 * np.pi + (2 * np.pi) * (np.arange(0, len(mesh.loops), dtype=np.float32) - np.repeat(loop_start_array, loop_total_array)) / np.repeat(loop_total_array, loop_total_array) 
    uv_array = 0.5 + 2 ** 0.5 * 0.5 * np.stack([np.cos(angle), np.sin(angle)], axis=-1).reshape(-1).astype(np.float32)
    poly_uv_layer.data.foreach_set('vector', uv_array)


def clear_mesh_attribute_rigidtrack(mesh: bpy.types.Mesh):
    """Remove `poly_id` and `poly_uv` attributes from a mesh."""
    if "poly_id" in mesh.attributes:
        mesh.attributes.remove(mesh.attributes["poly_id"])
    if "poly_uv" in mesh.attributes:
        mesh.attributes.remove(mesh.attributes["poly_uv"])


def get_total_polycount(objects):
    return sum(len(obj.data.polygons) for obj in objects if obj.type == 'MESH')


def run_pre_check():
    print(f"Number of scenes", len(bpy.data.scenes))
    print(f"Number of objects", len(bpy.data.objects))
    print(f"Number of polygons", get_total_polycount(bpy.data.objects))
    print(f"Number of materials", len(bpy.data.materials))
    print(f"Number of textures", len(bpy.data.textures))
    print(f'Number of objects (scene)', len(bpy.context.scene.objects))
    print(f"Number of polygons (scene)", get_total_polycount(bpy.context.scene.objects))


def make_all_linked_local():
    for datablock in (
        bpy.data.objects,
        bpy.data.collections,
        bpy.data.materials,
        bpy.data.meshes,
        bpy.data.actions,
        bpy.data.armatures,
        bpy.data.lights,
        bpy.data.cameras,
        bpy.data.curves,
        bpy.data.textures,
        bpy.data.node_groups,
    ):
        for datablock_item in datablock:
            datablock_item.make_local()


def apply_modifiers(obj, modifiers):
    # Store current modifier visibility
    old_visibility = {m.name: m.show_viewport for m in obj.modifiers}

    # Only enable the target modifier
    for m in obj.modifiers:
        m.show_viewport = m.show_viewport and m.name in modifiers

    # Evaluate object with only the target modifier
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = obj.evaluated_get(depsgraph)
    new_mesh = bpy.data.meshes.new_from_object(obj_eval)

    # Replace mesh data and remove applied modifier
    for m in modifiers:
        if m.type == 'PARTICLE_SYSTEM': 
            continue    # Cannot apply particle system modifiers
        obj.modifiers.remove(m)
    obj.data = new_mesh
    
    # Restore visibility of remaining modifiers
    for m in obj.modifiers:
        if m.name in old_visibility:
            m.show_viewport = old_visibility[m.name]


def apply_all_mesh_modifiers(obj):
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(deps)
    new_mesh = bpy.data.meshes.new_from_object(eval_obj)
    obj.modifiers.clear()
    obj.data = new_mesh


def set_render_rigidtrack():
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES' 
    scene.view_settings.view_transform = 'Raw'  
    scene.view_settings.look = 'None'
    scene.render.resolution_percentage = 100
    scene.render.use_motion_blur = False
    scene.render.film_transparent = True  
    scene.render.use_persistent_data = True
    scene.camera.data.dof.use_dof = False
    scene.cycles.pixel_filter_type = 'GAUSSIAN'
    scene.cycles.filter_width = 0.01
    scene.cycles.samples = 1
    scene.cycles.preview_samples = 1
    scene.cycles.film_exposure = 1.0
    scene.cycles.use_denoising = False
    scene.cycles.sample_clamp_direct = 0
    scene.cycles.sample_clamp_indirect = 0
    scene.render.film_transparent = True
    

def set_world_rigidtrack(component=None, world=None):
    if world is None:
        world = bpy.context.scene.world
    if world is None or not world.use_nodes:
        return

    nodes = world.node_tree.nodes
    links = world.node_tree.links

    try:
        original_output = next(n for n in nodes if n.type == 'OUTPUT_WORLD' and n.is_active_output)
    except StopIteration:
        original_output = None

    output_node = nodes.new("ShaderNodeOutputWorld")
    if original_output is not None:
        output_node.name = f"polytrack:output@{original_output.name}"
    else:
        output_node.name = "polytrack:output"
    output_node.label = output_node.name
    output_node.location = (400, 0)
    output_node.is_active_output = True

    # transparent background
    bg_node = nodes.new("ShaderNodeBackground")
    bg_node.label = bg_node.name
    bg_node.name = "polytrack:background"
    bg_node.inputs[0].default_value = (0, 0, 0, 0)
    bg_node.inputs[1].default_value = 0
    bg_node.location = (0, 0)

    links.new(bg_node.outputs[0], output_node.inputs['Surface'])


def clear_world_rigidtrack(world=None):
    if world is None:
        world = bpy.context.scene.world
    if world is None or not world.use_nodes:
        return

    nodes = world.node_tree.nodes

    try:
        polytrack_output = next(n for n in nodes if n.name.startswith("polytrack:output"))
        if '@' in polytrack_output.name and (original_output_name := polytrack_output.name.split('@')[1]) in nodes:
            original_output = nodes[original_output_name]
        else:
            original_output = None
    except StopIteration:
        original_output = None

    if original_output is not None:
        original_output.is_active_output = True

    for node in list(nodes):
        if node.name.startswith("polytrack:"):
            nodes.remove(node)
    

def create_view_layer_rigidtrack():
    scene = bpy.context.scene
    polytrack_layer_name = "PolyTrack"
    if polytrack_layer_name in scene.view_layers:
        scene.view_layers.remove(scene.view_layers[polytrack_layer_name])
    polytrack_layer = scene.view_layers.new(name=polytrack_layer_name)
    other_view_layers = [view_layer for view_layer in scene.view_layers if view_layer.name != polytrack_layer_name]
    for obj in scene.objects:
        if not any(obj.visible_get(view_layer=view_layer) for view_layer in other_view_layers):
            obj.hide_render = True
    return polytrack_layer


def set_composition_rigidtrack(view_layer: str = None, base_path: str = None):
    "Set up compositor nodes for polytrack output"
    clear_composition_rigidtrack()
    scene = bpy.context.scene

    scene.use_nodes = True
    scene.render.use_compositing = True

    tree = scene.node_tree
    nodes, links = tree.nodes, tree.links

    render_layers = nodes.new(type="CompositorNodeRLayers")
    render_layers.location = (0, 0)
    if view_layer is None:
        view_layer = bpy.context.view_layer
    render_layers.layer = view_layer.name
    render_layers.scene = scene
    render_layers.name = "polytrack:render_layers"

    file_output = nodes.new(type="CompositorNodeOutputFile")
    file_output.location = (400, 0)
    file_output.base_path = base_path if base_path is not None else scene.render.filepath
    file_output.save_as_render = False
    file_output.format.file_format = 'OPEN_EXR'
    file_output.format.color_mode = 'RGB'
    file_output.format.color_depth = '32'
    file_output.format.linear_colorspace_settings.name = 'Non-Color'
    file_output.file_slots.clear()
    file_output.file_slots.new("polytrack")
    links.new(render_layers.outputs["Image"], file_output.inputs["polytrack"])
    file_output.name = "polytrack:output"

def clear_composition_rigidtrack():
    scene = bpy.context.scene
    if not scene.node_tree:
        return
    # Remove nodes
    for node in list(scene.node_tree.nodes):
        if node.name.startswith('polytrack'):
            scene.node_tree.nodes.remove(node)


def set_pipeline_rigidtrack():
    create_view_layer_rigidtrack()
    set_shader_rigidtrack()
    set_world_rigidtrack()
    set_render_rigidtrack()
    set_composition_rigidtrack()


def write_index_map(path: Union[str, os.PathLike, IO[bytes]], id_map: np.ndarray):
    """
    Write an IUV map as an RGB uint16 png.
    - I map: (H, W) int32 array of indices;
    - UV map: (H, W, 2) float32 array of UV coordinates.
    """
    bgr = id_map.astype('<u4').view(np.uint8).reshape((*id_map.shape, 4))[:, :, :3]
    data = cv2.imencode('.png', bgr)[1].tobytes()
    if isinstance(path, (str, os.PathLike)):
        Path(path).write_bytes(data)
    else:
        path.write(data)

def write_depth(
    path: Union[str, os.PathLike, IO[bytes]], 
    depth: np.ndarray, 
    max_range: float = 1e5,
    compression_level: int = 7,
):
    """
    Encode and write a depth image as 16-bit PNG format.
    ### Parameters:
    - `path: Union[str, os.PathLike, IO]`
        The file path or file object to write to.
    - `depth: np.ndarray`
        The depth array, float32 array of shape (H, W).
    - `unit: float = None`
        The unit of the depth values.
    
    Depth values are encoded as follows:
    - 0: unknown
    - 1 ~ 65534: depth values in logarithmic
    - 65535: infinity
    
    metadata is stored in the PNG file as text fields:
    - `near`: the minimum depth value
    - `far`: the maximum depth value
    - `unit`: the unit of the depth values (optional)
    """
    mask_values, mask_nan, mask_inf = np.isfinite(depth), np.isnan(depth),np.isinf(depth)

    depth = depth.astype(np.float32)
    near = max(depth[mask_values].min(), 1e-5)
    far = max(near * 1.1, min(depth[mask_values].max(), near * max_range))
    depth = 1 + np.round((np.log(np.nan_to_num(depth, nan=0).clip(near, far) / near) / np.log(far / near)).clip(0, 1) * 65533).astype(np.uint16) # 1~65534
    depth[mask_nan] = 0
    depth[mask_inf] = 65535

    pil_image = Image.fromarray(depth)
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text('near', str(near))
    pnginfo.add_text('far', str(far))
    pil_image.save(path, pnginfo=pnginfo, compress_level=compression_level)


def get_camera_intrinsics(scene: bpy.types.Scene | None = None) -> np.ndarray:
    if scene is None:
        scene = bpy.context.scene
    camera_data = scene.camera.data
    aspect_ratio = (scene.render.resolution_x * scene.render.pixel_aspect_x) / (scene.render.resolution_y * scene.render.pixel_aspect_y)
    cx = 0.5 + camera_data.shift_x
    cy = 0.5 - camera_data.shift_y
    if camera_data.sensor_fit == 'VERTICAL':
        intrinsics = utils3d.np.intrinsics_from_fov(
            fov_y=camera_data.angle_y, cx=cx, cy=cy, aspect_ratio=aspect_ratio,
        )
    elif camera_data.sensor_fit == 'HORIZONTAL':
        intrinsics = utils3d.np.intrinsics_from_fov(
            fov_x=camera_data.angle_x, cx=cx, cy=cy, aspect_ratio=aspect_ratio,
        )
    else:   # 'AUTO'
        intrinsics = utils3d.np.intrinsics_from_fov(
            fov_max=camera_data.angle, cx=cx, cy=cy, aspect_ratio=aspect_ratio,
        )
    return intrinsics


def run(output_path: Optional[Union[str, os.PathLike]] = None, verbose_render: bool = False):
    scene = bpy.context.scene
    num_frames = scene.frame_end - scene.frame_start + 1

    # === Preprocess ===
    scene = bpy.context.scene
    mesh_objects = {obj for obj in bpy.data.objects if obj.type == 'MESH'}
    print("Total number of objects:", len(bpy.data.objects))
    print("Number of mesh objects:", len(mesh_objects))

    offset = 1
    for i, obj in enumerate(tqdm(mesh_objects, desc='Set attributes for mesh objects')):
        obj.pass_index = i + 1
        if obj.hide_render:
            continue    # skip hidden objects
        if is_mesh_object_locally_static(obj):
            continue    # skip static objects
        # Clear library overrides and make copy for writing tracking attributes 
        if obj.override_library:
            obj.make_local(clear_liboverride=True)
        if obj.data.override_library:
            obj.data.make_local(clear_liboverride=True)
        obj.data = obj.data.copy()
        set_mesh_attribute_rigidtrack(obj.data, offset)
        offset += len(obj.data.polygons)
        offset %= 2 ** 24   # avoid overflow
    
    print("Synchronize viewport & render modifiers visibility")
    for obj in bpy.data.objects:
        for mod in obj.modifiers:
            mod.show_viewport = mod.show_render

    # === Set Blender output filepath ===
    output_path =  Path(output_path).absolute()
    output_path.mkdir(parents=True, exist_ok=True)

    # === Compress scene motion into affine bodies ===
    instance_body_ids, face_body_ids, body_transforms_world = compress_scene_motion()
    print(f"Total number of bodies: {body_transforms_world.shape[1]}")
    
    # === Set up rendering pipeline for RigIDTrack rendering ===
    # create_view_layer_rigidtrack() # Using default view layer works for most cases
    set_shader_rigidtrack()
    set_world_rigidtrack()
    set_render_rigidtrack()
    set_composition_rigidtrack(base_path=output_path.as_posix())
    
    # # # DEBUG
    # bpy.ops.wm.save_as_mainfile(filepath=Path('debug/agent.blend').absolute().as_posix())

    bpy.context.scene.render.filepath = ""  # Disable default output. Only use File Output node in compositor to save files.
    
    # === Render frames and save outputs ===
    blend_name = Path(bpy.data.filepath).name
    for i_frame, frame_idx in enumerate(trange(scene.frame_start, scene.frame_end + 1, desc=f'Render {blend_name}')):
        scene.frame_set(frame_idx)
        with BlenderSilent(silent=not verbose_render):
            bpy.ops.render.render(write_still=False)
        
        frame_name = f'{frame_idx:04d}'
        
        # Load polytrack output
        polytrack_map = cv2.cvtColor(cv2.imread(str(output_path / f'polytrack{frame_idx:04d}.exr'), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB)

        # Map rigid/static instances and deforming faces to their global body IDs.
        if instance_body_ids[0].size:
            body_id_map = utils3d.np.lookup_get(*instance_body_ids, polytrack_map[:, :, 0], -1)
        else:
            body_id_map = np.full(polytrack_map.shape[:2], -1, dtype=np.int32)
        
        # Skip empty face tables in scenes without deforming surfaces.
        if face_body_ids[0].size:
            fill_mask = body_id_map == -1
            body_id_map[fill_mask] = utils3d.np.lookup_get(*face_body_ids, polytrack_map[fill_mask][..., :2], -1)
        frame_output_path = output_path / frame_name
        frame_output_path.mkdir(parents=True, exist_ok=True)
        write_index_map(frame_output_path / 'id.png', body_id_map)

        # Save depth map
        depth_map = polytrack_map[:, :, 2]
        depth_map[depth_map <= 0] = np.inf
        write_depth(frame_output_path / 'depth.png', depth_map)
    
        # Save canonical-to-world body transforms.
        np.savez_compressed(
            frame_output_path / 'track.npz',
            transformations=body_transforms_world[i_frame]
        )

        # Save metadata (intrinsics, extrinsics)
        camera_matrix_world = np.array(scene.camera.matrix_world, dtype=np.float32)
        extrinsics = utils3d.np.view_to_extrinsics(np.linalg.inv(camera_matrix_world))
        intrinsics = get_camera_intrinsics(scene=scene)
        with open(frame_output_path / 'meta.json', 'w') as f:
            json.dump({
                'intrinsics': intrinsics.tolist(),
                'extrinsics': extrinsics.tolist(),
            }, f)

        # Remove temporary files
        (output_path / f'polytrack{frame_idx:04d}.exr').unlink()

    # Write scene_meta.json
    frame_names = [f'{frame_idx:04d}' for frame_idx in range(scene.frame_start, scene.frame_end + 1)]
    with open(output_path / 'scene_meta.json', 'w') as f:
        json.dump({
            "frames": frame_names,
        }, fp=f)


@click.command()
@click.option('--blend', 'blend_filepath', type=click.Path(exists=True))
@click.option('--output', 'output_path', type=click.Path(), default='./output/', help='Output directory.')
@click.option('--frame-start', type=int, default=None, help='Start frame index.')
@click.option('--frame-end', type=int, default=None, help='End frame index.')
@click.option('--verbose-render', is_flag=True, default=False, help='Enable verbose render output.')
@click.option('--cycles-device', type=click.Choice(['CPU', 'GPU'], case_sensitive=False), default='GPU', help='Device to use for rendering with Cycles.')
def main(blend_filepath: str, output_path: str, frame_start: int, frame_end: int, verbose_render: bool, cycles_device: str):
    try:
        bpy.ops.wm.open_mainfile(filepath=Path(blend_filepath).resolve().as_posix())
        scene = bpy.context.scene

        if frame_start is not None:
            scene.frame_start = frame_start
        if frame_end is not None:
            scene.frame_end = frame_end
        
        # Cycles device settings
        cyc_prefs = bpy.context.preferences.addons['cycles'].preferences
        cyc_prefs.get_devices()
        if cycles_device.upper() == 'GPU' and any(d.type == 'OPTIX' for d in cyc_prefs.devices):
            # Enable OptiX if available
            for d in cyc_prefs.devices:
                d.use = (d.type == 'OPTIX')
            cyc_prefs.compute_device_type = 'OPTIX'
            scene.cycles.device = 'GPU'
            print("Using GPU with OptiX for rendering.")
        elif cycles_device.upper() == 'GPU' and any(d.type == 'CUDA' for d in cyc_prefs.devices):
            # Enable CUDA if available
            for d in cyc_prefs.devices:
                d.use = (d.type == 'CUDA')
            cyc_prefs.compute_device_type = 'CUDA'
            scene.cycles.device = 'GPU'
            print("Using GPU with CUDA for rendering.")
        else:
            # If no GPU device is found, fall back to CPU rendering
            cyc_prefs.compute_device_type = 'NONE'
            scene.cycles.device = 'CPU'
            print("Using CPU for rendering.")
        
        run(output_path=output_path, verbose_render=verbose_render)
        print("render finished!!!")
    except Exception as e:
        print(f"{e}")
        print("render failed!!!")
        raise
    finally:
        sys.stdout.flush()
    

if __name__ == "__main__":
    main()