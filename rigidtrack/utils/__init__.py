import bpy
import mathutils
from mathutils import Vector, Matrix, Euler
import bmesh

import os
import math
import json
import random
from pathlib import Path
from contextlib import contextmanager
import time
import dataclasses
from typing import *
import unicodedata

import numpy as np
from tqdm import tqdm, trange



def read_mesh_vertices(mesh: bpy.types.Mesh, matrix: Matrix | np.ndarray | None) -> np.ndarray:
    """Read all vertex positions of a mesh."""
    vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
    mesh.vertices.foreach_get("co", vertices.ravel())
    if matrix is not None:
        matrix = np.asarray(matrix, dtype=np.float32)
        vertices = vertices @ matrix[:3, :3].T + matrix[:3, 3]
    return vertices


def get_world_aabb(obj: bpy.types.Object) -> Tuple[Vector, Vector]:
    """
    Get axis-aligned bounding box (AABB) min and max in world space for the given object. Uses the object's bound_box.
    Fast if the object has no rotation or shear; otherwise, falls back to reading all vertices.
    """
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj: bpy.types.Object = obj.evaluated_get(deps)

    matrix_world = np.array(eval_obj.matrix_world)
    nonzero = matrix_world[:3, :3] != 0
    if np.all(np.sum(nonzero, axis=1) == 1) and np.all(np.sum(nonzero, axis=0) == 1):
        # If no rotation or shear, directly compute AABB from object-space bbox
        bbox_corners = np.array([eval_obj.matrix_world @ Vector(corner) for corner in eval_obj.bound_box])
        bmin = Vector(np.min(bbox_corners, axis=0))
        bmax = Vector(np.max(bbox_corners, axis=0))
    else:
        # Otherwise, read all vertices in world space to compute a tight AABB
        eval_mesh: bpy.types.Mesh = eval_obj.to_mesh()
        verts = read_mesh_vertices(eval_mesh, eval_obj.matrix_world)
        bmin = Vector(np.min(verts, axis=0))
        bmax = Vector(np.max(verts, axis=0))
        eval_obj.to_mesh_clear()
        
    return bmin, bmax


def get_world_aabb_over_time(obj: bpy.types.Object, frame_start: int | None = None, frame_end: int | None = None, frame_step: int = 1) -> Tuple[Vector, Vector]:
    """
    Get axis-aligned bounding box (AABB) min and max in world space for the given object over a range of frames.
    Samples the object's vertices at each frame to compute a tight AABB that encompasses all motion.
    """
    bmin = tuple(float('inf') for _ in range(3))
    bmax = tuple(float('-inf') for _ in range(3))

    if frame_start is None:
        frame_start = bpy.context.scene.frame_start
    if frame_end is None:
        frame_end = bpy.context.scene.frame_end

    for frame in range(frame_start, frame_end + 1, frame_step):
        bpy.context.scene.frame_set(frame)
        frame_bmin, frame_bmax = get_world_aabb(obj)
        bmin = tuple(min(bmin[i], frame_bmin[i]) for i in range(3))
        bmax = tuple(max(bmax[i], frame_bmax[i]) for i in range(3))

    return Vector(bmin), Vector(bmax)


def ray_intersect_aabb(ray_origin: Vector, ray_dir: Vector, aabb: tuple[Vector, Vector]) -> bool:
    """
    Test if a ray intersects an axis-aligned bounding box (AABB).
    Uses the slab method for efficient intersection testing.
    
    Args:
        ray_origin: The origin point of the ray
        ray_dir: The direction vector of the ray (does not need to be normalized)
        aabb: A tuple of (min_corner, max_corner) vectors defining the AABB
        
    Returns:
        True if the ray intersects the AABB, False otherwise
    """
    bmin, bmax = aabb
    
    # Initialize with full range
    tmin = float('-inf')
    tmax = float('inf')
    
    # Test intersection with each slab (X, Y, Z)
    for i in range(3):
        if abs(ray_dir[i]) < 1e-8:  # Ray is parallel to slab
            # Check if ray origin is outside the slab
            if ray_origin[i] < bmin[i] or ray_origin[i] > bmax[i]:
                return False
        else:
            # Compute intersection t values for near and far planes
            inv_dir = 1.0 / ray_dir[i]
            t1 = (bmin[i] - ray_origin[i]) * inv_dir
            t2 = (bmax[i] - ray_origin[i]) * inv_dir
            
            # Ensure t1 is the near intersection and t2 is the far
            if t1 > t2:
                t1, t2 = t2, t1
            
            # Update tmin and tmax
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            
            # Check if the slabs don't overlap
            if tmin > tmax:
                return False
    
    # Ray intersects if tmax >= 0 (intersection is not behind the ray origin)
    return tmax >= 0


def aabb_overlap(aabb1: tuple[Vector, Vector], aabb2: tuple[Vector, Vector]) -> bool:
    min1, max1 = aabb1
    min2, max2 = aabb2
    return (
        min1.x <= max2.x and max1.x >= min2.x and
        min1.y <= max2.y and max1.y >= min2.y and
        min1.z <= max2.z and max1.z >= min2.z
    )


def point_in_aabb(point: Vector, aabb: tuple[Vector, Vector]) -> bool:
    bmin, bmax = aabb
    return (bmin.x <= point.x <= bmax.x and
            bmin.y <= point.y <= bmax.y and
            bmin.z <= point.z <= bmax.z)


def draw_trajectory_curve(
    trajectory: list[mathutils.Vector],
    name: str = "Trajectory",
    curve_type: Literal['BEZIER', 'NURBS', 'POLY'] = 'BEZIER',
    as_path=False,
    duration_sec=None,
    closed=False,
    bevel_depth=0.01,
    color: tuple[float, ...] | None = None,
    resolution_u=12,
):
    if not trajectory or len(trajectory) < 2:
        raise ValueError("Too few points...")
    curve_data = bpy.data.curves.new(name, 'CURVE')
    curve_data.dimensions = '3D'
    curve_data.resolution_u = resolution_u
    if hasattr(curve_data, "twist_mode"):
        curve_data.twist_mode = 'Z_UP'
    t = curve_type.upper()
    if t == "BEZIER":
        spline = curve_data.splines.new('BEZIER')
        spline.bezier_points.add(len(trajectory) - 1)
        for i, p in enumerate(trajectory):
            x, y, z = (p.x, p.y, p.z) if hasattr(p, "x") else p
            bp = spline.bezier_points[i]
            bp.co = (x, y, z)
            bp.handle_left_type = 'AUTO'
            bp.handle_right_type = 'AUTO'
        spline.use_cyclic_u = closed
    elif t == "NURBS":
        spline = curve_data.splines.new('NURBS')
        spline.points.add(len(trajectory) - 1)
        for i, p in enumerate(trajectory):
            x, y, z = (p.x, p.y, p.z) if hasattr(p, "x") else p
            spline.points[i].co = (x, y, z, 1.0)
        spline.order_u = min(4, len(spline.points))
        spline.use_endpoint_u = True
        spline.use_cyclic_u = closed
    elif t == "POLY":
        spline = curve_data.splines.new('POLY')
        spline.points.add(len(trajectory) - 1)
        for i, p in enumerate(trajectory):
            x, y, z = (p.x, p.y, p.z) if hasattr(p, "x") else p
            spline.points[i].co = (x, y, z, 1.0)
        spline.use_cyclic_u = closed
    if bevel_depth and bevel_depth > 0:
        curve_data.bevel_depth = float(bevel_depth)
        curve_data.bevel_resolution = 2
    if as_path:
        curve_data.use_path = True
        if duration_sec is not None:
            fps = bpy.context.scene.render.fps or 24
            curve_data.path_duration = max(2, int(round(duration_sec * fps)))
    curve_obj = bpy.data.objects.new(name, curve_data)
    bpy.context.scene.collection.objects.link(curve_obj)
    if color is not None and len(color) in (3, 4):
        mat = bpy.data.materials.new(name + "_Mat")
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        emi = nt.nodes.new("ShaderNodeEmission")
        emi.inputs["Color"].default_value = (color[0], color[1], color[2], 1.0)
        emi.inputs["Strength"].default_value = 2.0
        nt.links.new(emi.outputs["Emission"], out.inputs["Surface"])
        if curve_obj.data.materials:
            curve_obj.data.materials[0] = mat
        else:
            curve_obj.data.materials.append(mat)
    return curve_obj


def clean_up():
    def purge_orphans(max_passes=10):
        for i in range(max_passes):
            try:
                result = bpy.ops.outliner.orphans_purge(do_local_ids=True,
                                                        do_linked_ids=True,
                                                        do_recursive=True)
            except TypeError:
                result = bpy.ops.outliner.orphans_purge()
            if result != {'FINISHED'}:
                break

    def clean_unused_datablocks():
        datablock_groups = (
            bpy.data.meshes,
            bpy.data.materials,
            bpy.data.images,
            bpy.data.textures,
            bpy.data.curves,
            bpy.data.cameras,
            bpy.data.lights,
            bpy.data.armatures,
            bpy.data.actions,
        )

        for collection in datablock_groups:
            for datablock in list(collection):
                if datablock.users == 0:
                    # print(f"[Cleanup] Remove {collection.__class__.__name__[:-5]}: {datablock.name}")
                    collection.remove(datablock)

    def clean_scene_objects(only_hidden=True):
        scene = bpy.context.scene
        for obj in list(scene.objects):
            if only_hidden:
                if obj.hide_viewport and obj.hide_render:
                    bpy.data.objects.remove(obj, do_unlink=True)
            else:
                pass

    # clean_scene_objects(only_hidden=True)
    clean_unused_datablocks()
    purge_orphans(max_passes=10)
    print("Cleanup Done")

def is_mesh_object_locally_static(obj):
    assert obj.type == 'MESH', "Can only check mesh objects"

    if obj.animation_data is not None and obj.animation_data.action is not None:
        fcurves = obj.animation_data.action.fcurves
        animated_data_paths = {fc.data_path for fc in fcurves}
    else:
        animated_data_paths = set()
    # (1) shape_keys
    if obj.data.shape_keys and len(obj.data.shape_keys.key_blocks) > 1:
        return False
    # (2) mesh animation_data
    if obj.data.animation_data is not None:
        if obj.data.animation_data.action is not None or obj.data.animation_data.drivers is not None:
            return False
    # (3) modifiers
    for m in obj.modifiers:
        # Modifier has property animated
        if any(dp.startswith(m.path_from_id()) for dp in animated_data_paths):
            return False
        # Modifier relies on other ID data, hard to trace
        if any(isinstance(getattr(m, attr), bpy.types.ID) for attr in dir(m)):
            return False
        # Physical modifiers (except collision)
        if m.type in {
            'CLOTH', 'DYNAMIC_PAINT', 'EXPLODE', 'FLUID',
            'OCEAN', 'PARTICLE_INSTANCE', 'PARTICLE_SYSTEM', 'SMOKE',
            'SOFT_BODY'
        }:
            return False
        # Geometry nodes, too complex to analyze
        # NOTE: Allow modifiers named "smooth", as they are very frequently used while do not indicate animation.
        if m.type == 'NODES' and 'smooth' not in m.name.lower():    
            return False

    return True




def is_instance_viewport_visible(inst: bpy.types.DepsgraphObjectInstance) -> bool:
    """Check if the object instance is visible in the viewport (current viewlayer)."""
    if inst.parent:
        # Instanced object's visibility depends on its instantiator's visibility.
        return inst.parent.original.visible_get()
    else:
        # Otherwise, check the original object's own visibility.
        return inst.object.original.visible_get()


def is_instance_render_visible(inst: bpy.types.DepsgraphObjectInstance) -> bool:
    """Check if the object instance is visible in rendering.
    NOTE: Not fully accurate. Can only check its own and parent's hide_render flags and collections' hide_render flags.
    Collection visibility and hierarchy instantiators visibility are not checked.
    """
    return not (inst.object.hide_render or (inst.parent and inst.parent.hide_render))

    




def compute_convex_hull_from_points(points: np.ndarray) -> bmesh.types.BMesh:
    """Create a convex hull mesh from given 3D points using bmesh.
    
    Args:
        points (np.ndarray): An (N, 3) array of 3D points.
    
    Returns:
        bmesh.types.BMesh: The convex hull bmesh.
    """

    # Use bmesh to compute convex hull mesh
    bm: bmesh.types.BMesh = bmesh.new()
    for p in points:
        bm.verts.new(p)
    bm.verts.ensure_lookup_table()
    result = bmesh.ops.convex_hull(bm, input=bm.verts)
    bmesh.ops.delete(bm, geom=result['geom_interior'], context='VERTS')
    
    return bm


def get_planar_edges(bm: bmesh.types.BMesh, threshold: float = 0.1):
    planar_edges = []
    for edge in bm.edges:
        edge: bmesh.types.BMEdge
        if not edge.is_boundary and len(edge.link_faces) == 2:
            # 计算两个相邻面的夹角
            angle = edge.calc_face_angle_signed()
            if abs(angle) < threshold:
                planar_edges.append(edge)
    return planar_edges


def collapse_decimate(bm: bmesh.types.BMesh, *, ratio: float | None = None, tolerance: float = 0.01) -> None:
    "Collapse decimation by modifier. Create a temporary object to apply the modifier."
    if len(bm.faces) <= 3:
        return
    
    # Create temporary object
    temp_mesh = bpy.data.meshes.new("TempMesh")
    bm.to_mesh(temp_mesh)
    temp_obj = bpy.data.objects.new("TempObject", temp_mesh)
    bpy.context.scene.collection.objects.link(temp_obj)

    # Read original vertices
    original_verts = read_mesh_vertices(temp_mesh, None)

    # Add decimate modifier
    mod: bpy.types.Modifier = temp_obj.modifiers.new(name="Decimate", type='DECIMATE')
    if ratio is None:
        # Find the maximum ratio that preserves all original vertices
        for ratio in [0.01, 0.05, 0.1, 0.2, 0.5]:
            mod.ratio = ratio
            bvh: mathutils.bvhtree.BVHTree = mathutils.bvhtree.BVHTree.FromObject(temp_obj, bpy.context.evaluated_depsgraph_get())
            flag = True
            for v in original_verts:
                loc, normal, index, dist = bvh.find_nearest(v, tolerance)
                if dist is None:
                    flag = False
                    break
            if flag:
                break
    else:
        mod.ratio = ratio
        flag = True
    
    if flag:
        bm.clear()
        bm.from_object(temp_obj, bpy.context.evaluated_depsgraph_get())
    else:
        pass # Cannot decimate at all. Keep original.

    # Cleanup
    bpy.data.objects.remove(temp_obj)
    bpy.data.meshes.remove(temp_mesh)


@dataclasses.dataclass
class ObjectInstance:
    name: str
    bm: bmesh.types.BMesh
    matrices: list[Matrix]
    bound_box: list[Vector]


def compute_lowpoly_proxy_from_collection(
    collection: bpy.types.Collection, 
    visibility: Literal['viewport', 'render'] = 'viewport', 
    tolerance: float = 0.02,
    count_to_use_convex_hull: int = 10,
    count_to_use_bbox: int = 100,
    count_to_ignore: int = 10000,
    max_faces_per_object: int = 10000,
    verbose: bool = False,
) -> bmesh.types.BMesh:
    """Create a low-poly proxy object for all mesh objects in the collection.
    NOTE: Captures geometry under current frame and specified visibility.
    
    Args:
        collection (bpy.types.Collection): The collection containing objects to generate the proxy from.
        visibility (Literal['viewport', 'render']): Whether to consider viewport or render visibility.
        verbose (bool): Whether to show progress bars.
        tolerance (float): Tolerance for decimation and merging vertices.
        count_to_use_convex_hull (int): If an object has more than this number of instances, use convex hull as proxy.
        count_to_use_bbox (int): If an object has more than this number of instances, use bounding box as proxy.
        count_to_ignore (int): If an object has more than this number of instances, ignore it.
        max_faces_per_object (int): Maximum number of faces allowed per object proxy.
        max_faces_total (int): Maximum total number of faces allowed in the final proxy.

    Returns:
        bpy.types.Object: The proxy object.
    """
    # Create a temporary object that instances the collection
    tmp = bpy.data.objects.new("TempInstanceCollection", None)
    tmp.instance_collection = collection
    tmp.instance_type = 'COLLECTION'
    bpy.context.scene.collection.objects.link(tmp)

    bpy.context.view_layer.update()
    depsgraph: bpy.types.Depsgraph = bpy.context.evaluated_depsgraph_get()

    # Count total instances
    visibility_fn = is_instance_viewport_visible if visibility == 'viewport' else is_instance_render_visible

    def is_included(inst: bpy.types.DepsgraphObjectInstance) -> bool:
        return inst.is_instance and inst.parent.original is tmp and inst.object.type == 'MESH' and visibility_fn(inst)

    # Collect instance data
    object_instances: dict[tuple[int, int], ObjectInstance] = {}
    for inst in tqdm(depsgraph.object_instances, desc="Collecting Instances", disable=not verbose):
        inst_name = inst.object.name        # NOTE: Force loading name, otherwise may lose some instances
        obj_ptr = (inst.object.as_pointer(), inst.object.original.as_pointer()) # NOTE: evaluated pointers may not be unique, use original as well
        if not is_included(inst):
            continue
        if obj_ptr not in object_instances:
            bm: bmesh.types.BMesh = bmesh.new()
            bm.from_object(inst.object, depsgraph, face_normals=False, vertex_normals=False)
            matrices = []
            object_instances[obj_ptr] = ObjectInstance(
                name=inst_name,
                bm=bm, 
                matrices=matrices, 
                bound_box=np.array(inst.object.bound_box, dtype=np.float32)
            )
        object_instances[obj_ptr].matrices.append(inst.matrix_world.copy())

    # Free tmp data
    bpy.data.objects.remove(tmp, do_unlink=True)

    # Build proxy bmesh for each object (many instances may share the same object proxy)
    for obj_ptr, instances in (pbar := tqdm(object_instances.items(), desc="Building Object Proxies", disable=not verbose)):
        count = len(instances.matrices)
        scales = np.array([m.to_scale() for m in instances.matrices], dtype=np.float32)
        max_scale = np.max(scales)
        size = np.max(np.ptp(instances.bound_box, axis=0))
        tol = max(tolerance / max_scale, tolerance * size)
        
        if count < count_to_use_convex_hull:
            # If few instances, compute a low-poly proxy
            bm = instances.bm
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=tol)
            bmesh.ops.dissolve_degenerate(bm, dist=0.0001, edges=bm.edges)
            collapse_decimate(bm, tolerance=tol)
            if len(bm.faces) > max_faces_per_object:
                if verbose:
                    pbar.write(f"[Warning] Object '{instances.name}' has too many faces ({len(bm.faces)}) after decimation. Further decimating.")
                collapse_decimate(bm, ratio=max_faces_per_object / len(bm.faces))
        elif count < count_to_use_bbox:
            # If moderate instances use convex hull
            bm = instances.bm
            result = bmesh.ops.convex_hull(bm, input=bm.verts)
            bmesh.ops.delete(bm, geom=result['geom_interior'], context='VERTS')
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=tol)
            bmesh.ops.dissolve_degenerate(bm, dist=0.0001, edges=bm.edges)
            collapse_decimate(bm, tolerance=tol)
        elif count < count_to_ignore:
            # If too many instances, maybe particles, use bounding box
            bm = compute_convex_hull_from_points(instances.bound_box)
            instances.bm = bm
        else:
            instances.bm.free()
            instances.bm = None
            if verbose:
                pbar.write(f"[Warning] Ignoring object '{instances.name}' with too many instances ({count}).")
        
    # Join all instances into a single bmesh
    bm_main: bmesh.types.BMesh = bmesh.new()
    tmp_mesh = bpy.data.meshes.new("Tmp")
    for obj_ptr, instances in (pbar := tqdm(object_instances.items(), desc="Join Proxy Meshes", disable=not verbose)):
        if instances.bm is None:
            continue
        for matrix in instances.matrices:
            instances.bm.to_mesh(tmp_mesh)
            tmp_mesh.transform(matrix)
            bm_main.from_mesh(tmp_mesh, vertex_normals=False, face_normals=False)
            tmp_mesh.clear_geometry()
        pbar.set_postfix({"verts": len(bm_main.verts), "faces": len(bm_main.faces)})
    bpy.data.meshes.remove(tmp_mesh)

    return bm_main
    

def build_bvh_from_collection(collection: bpy.types.Collection, visibility: Literal['viewport', 'render'] = 'render', verbose: bool = False) -> mathutils.bvhtree.BVHTree:
    """Get BVH tree for all mesh objects in the collection in world space."""
    # Create a temporary object that instances the collection
    tmp = bpy.data.objects.new("TempBVHObject", None)
    tmp.instance_collection = collection
    tmp.instance_type = 'COLLECTION'
    bpy.context.scene.collection.objects.link(tmp)

    bm: bmesh.types.BMesh = bmesh.new()
    deps: bpy.types.Depsgraph = bpy.context.evaluated_depsgraph_get()

    # Count total instances
    visibility_fn = is_instance_viewport_visible if visibility == 'viewport' else is_instance_render_visible

    def is_included(inst: bpy.types.DepsgraphObjectInstance) -> bool:
        return inst.is_instance and inst.parent.original is tmp and inst.object.type == 'MESH' and visibility_fn(inst)

    total = sum(1 for inst in deps.object_instances if is_included(inst))
    with tqdm(total=total, desc="Building BVH", disable=not verbose) as pbar:
        for inst in deps.object_instances:
            inst: bpy.types.DepsgraphObjectInstance
            if is_included(inst):
                # Get evaluated mesh, transform to world space, and add to bmesh
                mesh_eval: bpy.types.Mesh = inst.object.to_mesh()
                mesh_eval.transform(inst.matrix_world)
                bm.from_mesh(mesh_eval, face_normals=False, vertex_normals=False)
                inst.object.to_mesh_clear()
                pbar.update(1)
    
    # Build BVH
    bvh = mathutils.bvhtree.BVHTree.FromBMesh(bm)
    # Free tmp data
    bm.free()
    bpy.data.objects.remove(tmp, do_unlink=True)
    return bvh


def build_bvh_from_object(obj: bpy.types.Object) -> mathutils.bvhtree.BVHTree:
    """Get BVH tree for the given object in world space."""
    bm: bmesh.types.BMesh = bmesh.new()
    bm.from_object(obj, bpy.context.evaluated_depsgraph_get())
    bm.transform(obj.matrix_world)
    bvh = mathutils.bvhtree.BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def create_cube_bmesh_aabb(aabb: tuple[mathutils.Vector, mathutils.Vector]) -> bmesh.types.BMesh:
    "Create a cube bmesh from the given AABB."
    bmin, bmax = aabb
    bm: bmesh.types.BMesh = bmesh.new()
    bmesh.ops.create_cube(bm, 
        size=1.0,
        matrix=mathutils.Matrix.LocRotScale((bmin + bmax) / 2, mathutils.Quaternion(), bmax - bmin)
    )
    return bm


def create_cube_object_aabb(aabb: tuple[mathutils.Vector, mathutils.Vector], name: str) -> bpy.types.Object:
    "Create a cube object from the given AABB. NOTE: the object is not linked to any collection."
    bm = create_cube_bmesh_aabb(aabb)
    mesh = bpy.data.meshes.new(name=name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name=name, object_data=mesh)
    return obj


def move_origin(obj: bpy.types.Object, new_origin: mathutils.Vector | np.ndarray | Sequence[float], keep_geometry: bool = True, keep_children: bool = True):
    """
    Move the origin of an object to a new location in world space.

    Args:
        obj (bpy.types.Object): The object whose origin is to be moved.
        new_origin (mathutils.Vector | np.ndarray | Sequence[float]): The new origin location in world space.
        keep_geometry (bool): If True, the geometry of the object will be adjusted to keep its visual position unchanged.
        keep_children (bool): If True, the child objects will be adjusted to keep their visual positions unchanged.
    """
    assert obj.type == 'MESH', "Only mesh objects are supported."

    old_origin = obj.matrix_world.translation
    old_matrix_world = obj.matrix_world.copy()
    if not isinstance(new_origin, mathutils.Vector):
        new_origin = mathutils.Vector(new_origin)

    transform = mathutils.Matrix.Translation(new_origin - old_origin)   # World space translation
    new_matrix_world = transform @ old_matrix_world
    inverse_transform = new_matrix_world.inverted() @ old_matrix_world  

    if keep_geometry:
        obj.data.transform(inverse_transform)

    if keep_children:
        for child_obj in obj.children:
            child_obj.matrix_local = inverse_transform @ child_obj.matrix_local

    obj.matrix_world = new_matrix_world


def add_to_bmesh(bm: bmesh.types.BMesh, other: Union[bpy.types.Object, bpy.types.Mesh, bmesh.types.BMesh]):
    if isinstance(other, bpy.types.Object):
        mesh = other.to_mesh()
        mesh.transform(other.matrix_world)
        bm.from_mesh(mesh)
        other.to_mesh_clear()
    elif isinstance(other, bpy.types.Mesh):
        bm.from_mesh(other)
    elif isinstance(other, bmesh.types.BMesh):
        tmp_mesh = bpy.data.meshes.new("tmp_mesh")
        other.to_mesh(tmp_mesh)
        bm.from_mesh(tmp_mesh)
        bpy.data.meshes.remove(tmp_mesh)


@contextmanager
def timeit(name: str = None, sync: Callable = None):
    if sync is not None:
        sync()
    start_t = time.time()
    yield
    if sync is not None:
        sync()
    end_t = time.time()
    if name:
        print(f"[{name}] Elapsed time: {end_t - start_t:.4f} seconds")
    else:
        print(f"Elapsed time: {end_t - start_t:.4f} seconds")


@dataclasses.dataclass
class BlendDataContainer:
    actions: list[bpy.types.Action] = dataclasses.field(default_factory=list)
    armatures: list[bpy.types.Armature] = dataclasses.field(default_factory=list)
    brushes: list[bpy.types.Brush] = dataclasses.field(default_factory=list)
    cache_files: list[bpy.types.CacheFile] = dataclasses.field(default_factory=list)
    cameras: list[bpy.types.Camera] = dataclasses.field(default_factory=list)
    collections: list[bpy.types.Collection] = dataclasses.field(default_factory=list)
    curves: list[bpy.types.Curve] = dataclasses.field(default_factory=list)
    fonts: list[bpy.types.VectorFont] = dataclasses.field(default_factory=list)
    grease_pencils: list[bpy.types.GreasePencil] = dataclasses.field(default_factory=list)
    grease_pencils_v3: list[bpy.types.GreasePencil] = dataclasses.field(default_factory=list)
    hair_curves: list[bpy.types.Curve] = dataclasses.field(default_factory=list)
    images: list[bpy.types.Image] = dataclasses.field(default_factory=list)
    lattices: list[bpy.types.Lattice] = dataclasses.field(default_factory=list)
    libraries: list[bpy.types.Library] = dataclasses.field(default_factory=list)
    lightprobes: list[bpy.types.LightProbe] = dataclasses.field(default_factory=list)
    lights: list[bpy.types.Light] = dataclasses.field(default_factory=list)
    linestyles: list[bpy.types.FreestyleLineStyle] = dataclasses.field(default_factory=list)
    masks: list[bpy.types.Mask] = dataclasses.field(default_factory=list)
    materials: list[bpy.types.Material] = dataclasses.field(default_factory=list)
    meshes: list[bpy.types.Mesh] = dataclasses.field(default_factory=list)
    metaballs: list[bpy.types.MetaBall] = dataclasses.field(default_factory=list)
    movieclips: list[bpy.types.MovieClip] = dataclasses.field(default_factory=list)
    node_groups: list[bpy.types.NodeTree] = dataclasses.field(default_factory=list)
    objects: list[bpy.types.Object] = dataclasses.field(default_factory=list)
    paint_curves: list[bpy.types.PaintCurve] = dataclasses.field(default_factory=list)
    palettes: list[bpy.types.Palette] = dataclasses.field(default_factory=list)
    particles: list[bpy.types.ParticleSettings] = dataclasses.field(default_factory=list)
    pointclouds: list[bpy.types.PointCloud] = dataclasses.field(default_factory=list)
    scenes: list[bpy.types.Scene] = dataclasses.field(default_factory=list)
    screens: list[bpy.types.Screen] = dataclasses.field(default_factory=list)
    shape_keys: list[bpy.types.ShapeKey] = dataclasses.field(default_factory=list)
    sounds: list[bpy.types.Sound] = dataclasses.field(default_factory=list)
    speakers: list[bpy.types.Speaker] = dataclasses.field(default_factory=list)
    texts: list[bpy.types.Text] = dataclasses.field(default_factory=list)
    textures: list[bpy.types.Texture] = dataclasses.field(default_factory=list)
    volumes: list[bpy.types.Volume] = dataclasses.field(default_factory=list)
    window_managers: list[bpy.types.WindowManager] = dataclasses.field(default_factory=list)
    workspaces: list[bpy.types.WorkSpace] = dataclasses.field(default_factory=list)
    worlds: list[bpy.types.World] = dataclasses.field(default_factory=list)


def import_blend(
    filepath: str | os.PathLike,
    **filters: bool | str | Iterable[str] | Callable[[str], bool]
) -> BlendDataContainer:
    "Import data blocks from a .blend file with filtering options."
    data_before = {field.name: set(getattr(bpy.data, field.name)) for field in dataclasses.fields(BlendDataContainer)}

    with bpy.data.libraries.load(str(Path(filepath).resolve()), link=False) as (data_from, data_to):
        for data_type, filter_ in filters.items():
            props = getattr(data_from, data_type)
            if isinstance(filter_, bool):
                props = props if filter_ else []
            elif isinstance(filter_, str):
                props = [name for name in props if name == filter_]
            elif isinstance(filter_, Iterable):
                props = [name for name in props if name in set(filter_)]
            elif callable(filter_):
                props = [name for name in props if filter_(name)]
            else:
                raise ValueError(f"Unsupported filter type for {data_type}: {type(filter_)}")
            setattr(data_to, data_type, props)

    data = {k: list(set(getattr(bpy.data, k)) - data_before[k]) for k in data_before.keys()}
    data = BlendDataContainer(**data)

    return data


class BlenderSilent:
    def __init__(self, silent: bool = True):
        self.silent = silent

    def __enter__(self):
        if not self.silent:
            return
        # save original fds
        self.stdout_fd = os.dup(1)
        self.stderr_fd = os.dup(2)

        # open /dev/null
        self.devnull = os.open(os.devnull, os.O_WRONLY)

        # redirect Blender's C stdout/stderr -> devnull
        os.dup2(self.devnull, 1)
        os.dup2(self.devnull, 2)

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.silent:
            return
        # restore fds
        os.dup2(self.stdout_fd, 1)
        os.dup2(self.stderr_fd, 2)

        # close temp files
        os.close(self.devnull)
        os.close(self.stdout_fd)
        os.close(self.stderr_fd)


def rot(x, k):
    return ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF


def final(a, b, c):
    c ^= b; c = (c - rot(b, 14)) & 0xFFFFFFFF
    a ^= c; a = (a - rot(c, 11)) & 0xFFFFFFFF
    b ^= a; b = (b - rot(a, 25)) & 0xFFFFFFFF
    c ^= b; c = (c - rot(b, 16)) & 0xFFFFFFFF
    a ^= c; a = (a - rot(c, 4))  & 0xFFFFFFFF
    b ^= a; b = (b - rot(a, 14)) & 0xFFFFFFFF
    c ^= b; c = (c - rot(b, 24)) & 0xFFFFFFFF
    return a, b, c

def hash_uint2(kx, ky):
    a = b = c = (0xdeadbeef + (2 << 2) + 13) & 0xFFFFFFFF
    b = (b + ky) & 0xFFFFFFFF
    a = (a + kx) & 0xFFFFFFFF
    a, b, c = final(a, b, c)
    return c

def bli_hash_string(s):
    s = unicodedata.normalize("NFC", s)
    i = 0
    for b in s.encode("utf-8"):
        i = (i * 37 + b) & 0xFFFFFFFF
    return i


def get_object_random_float(obj: bpy.types.Object):
    return np.float32(hash_uint2(bli_hash_string(obj.name), 0) / 0xFFFFFFFF)


def get_instance_random_float(inst: bpy.types.DepsgraphObjectInstance) -> np.float32:
    if inst.is_instance:
        return np.float32((inst.random_id % 0x100000000) / 0xFFFFFFFF)
    else:
        return get_object_random_float(inst.object)
    


def triangles_intersect(triangles: np.ndarray, eps: float = 1e-5):
    T = len(triangles)

    edges = np.stack([
        triangles[:, 1, :] - triangles[:, 0, :], 
        triangles[:, 2, :] - triangles[:, 1, :], 
        triangles[:, 0, :] - triangles[:, 2, :]
    ], axis=1)  # (T, 3, 2),
    axes = np.stack([-edges[..., 1], edges[..., 0]], axis=-1) # (T, 3, 2)

    projections = (triangles[None, :, None, :, :] * axes[:, None, :, None, :]).sum(axis=-1)     # (T, 3, T, 3)
    pmin, pmax = np.min(projections, axis=-1), np.max(projections, axis=-1)                     # (T, T, 3)  [i, j, k]: j-th triangle's projection on i-th triange's axis
    pmin, pmax = np.concatenate([pmin, pmin.swapaxes(0, 1)], axis=1), np.concatenate([pmax, pmax.swapaxes(0, 1)], axis=1)  # (T, T, 6)
    
    # Vectorized enumerating all pairs of triangles
    i, j = np.meshgrid(np.arange(T), np.arange(T), indexing='ij')
    valid = np.where(i < j)
    i, j = i[valid], j[valid]

    mini, maxi = pmin[i, i], pmax[i, i]
    minj, maxj = pmin[i, j], pmax[i, j]
    
    pair_overlap = np.minimum(maxi - minj, maxj - mini).min(axis=-1) # (T * (T - 1) / 2)
    any_overlap = (pair_overlap > eps).any(axis=-1)

    return any_overlap