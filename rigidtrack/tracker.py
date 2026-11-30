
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

from .utils import get_instance_random_float, is_mesh_object_locally_static


def get_instance_id(inst: bpy.types.DepsgraphObjectInstance) -> np.float32:
    assert inst.object.original.pass_index is not None, f"Object {inst.object.original.name} has no pass_index set."
    return np.float32(inst.object.original.pass_index) + get_instance_random_float(inst)


def interpolate_triangular_uv(uvxyz: np.ndarray, offsets: np.ndarray, sample_uv: np.ndarray):
    """
    Given sample_uv, find the triangle containing the uv and interpolate the 3D position.
    There must be one and only one triangle containing each uv. Otherwise valid mask is False.

    Parameters
    ----------
    uvxyz : (N, 3, 5)
    offsets : (M + 1,)
    sample_uv : (K, 2)

    Returns
    -------
    sample_xyz : (M, K, 3)
        Interpolated 3D coordinates.
    valids : (M, K,)
        Boolean mask indicating valid samples.
    """

    e1 = uvxyz[:, 1, :2] - uvxyz[:, 0, :2]
    e2 = uvxyz[:, 2, :2] - uvxyz[:, 0, :2]

    p = sample_uv[None, :, :] - uvxyz[:, None, 0, :2]  # (N, K, 2)

    # Compute dot products
    dot11 = e1[..., 0] * e1[..., 0] + e1[..., 1] * e1[..., 1]  # (N,)
    dot12 = e1[..., 0] * e2[..., 0] + e1[..., 1] * e2[..., 1]  # (N,)
    dot22 = e2[..., 0] * e2[..., 0] + e2[..., 1] * e2[..., 1]  # (N,)
    dotp1 = p[..., 0] * e1[..., None, 0] + p[..., 1] * e1[..., None, 1]  # (N, K)
    dotp2 = p[..., 0] * e2[..., None, 0] + p[..., 1] * e2[..., None, 1]  # (N, K)

    denom = np.maximum(dot11 * dot22 - np.square(dot12), np.finfo(dot11.dtype).tiny)        # (N,)
    w1 = (dot22[..., None] * dotp1 - dot12[..., None] * dotp2) / denom[..., None]     # (N, K)
    w2 = (dot11[..., None] * dotp2 - dot12[..., None] * dotp1) / denom[..., None]     # (N, K)

    # Check inside triangle
    eps = np.finfo(w1.dtype).eps
    is_inside = (w1 > eps) & (w2 > eps) & (w1 + w2 < 1 - eps)  # (N, K)

    # There should be exactly one triangle per point
    n_inside = np.add.reduceat(is_inside, offsets[:-1], axis=0)               # (M, K)
    valid = (n_inside == 1) & np.all(n_inside <= 1, axis=1, keepdims=True) # (M, K)
    sample_tri_idx = utils3d.np.segment_argmax(is_inside, offsets)            # (M, K)

    w1 = np.take_along_axis(w1, sample_tri_idx, axis=0)  # (M, K)
    w2 = np.take_along_axis(w2, sample_tri_idx, axis=0)  # (M, K)

    sample_tri_xyz = np.take_along_axis(uvxyz[:, None, :, 2:], sample_tri_idx[:, :, None, None], axis=0)  # (M, K, 3, 3)
    sample_xyz = (1 - w1 - w2)[..., None] * sample_tri_xyz[:, :, 0, :] + \
                 w1[..., None] * sample_tri_xyz[:, :, 1, :] + w2[..., None] * sample_tri_xyz[:, :, 2, :]  # (M, K, 3)

    sample_xyz = np.where(valid[..., None], sample_xyz, 0.0)

    return sample_xyz, valid


def motion_consistent_grouping(
    canonical_stats: Tuple[np.ndarray, np.ndarray, np.ndarray],
    element_poses_camera: np.ndarray,
    valid: np.ndarray,
    compression_tolerance: float,
    max_iters: Optional[int] = None,
    min_coverage: int = 8,
    verbose: bool = True,
) -> np.ndarray:
    """Group motion-consistent elements into affine bodies.

    Elements are mesh faces in the synthetic pipeline; the grouping also supports
    fitted surface patches. It returns labels only, without refitting body poses.

    - canonical_stats: (canonical_means, canonical_covariances, distance_weights)
        - canonical_means: (N, 3), uniformly accumulated canonical centers
        - canonical_covariances: (N, 3, 3), canonical spatial covariances
        - distance_weights: (N,), summed inverse-squared camera-distance weights for seed priority
    - element_poses_camera: (T, N, 4, 4), canonical-to-camera affine poses
    - valid: (T, N), usable geometry, not image visibility
    - compression_tolerance: maximum per-frame spatial RMS divided by that frame's element-center camera distance
    - max_iters: maximum bodies attempted; defaults to N, leaving unresolved elements as singletons
    - min_coverage: minimum shared valid frames for extending a body's seed trajectory

    Returns
    -------
    - body_labels: (N,), element-to-body labels; not necessarily contiguous.
    """
    dtype = element_poses_camera.dtype
    num_frames, num_elements = element_poses_camera.shape[:2]

    canonical_means, canonical_covariances, distance_weights = canonical_stats
    unassigned_elements = np.arange(num_elements)
    num_bodies = 0
    body_labels = np.arange(num_elements, dtype=int)

    valid_sum = np.sum(valid, axis=0)

    seed_priority = distance_weights * np.trace(canonical_covariances, axis1=-2, axis2=-1)
    canonical_moments = np.block([
        [canonical_covariances + utils3d.np.vector_outer(canonical_means), canonical_means[..., None]],
        [canonical_means[:, None, :], np.ones((num_elements, 1, 1), dtype=dtype)]
    ])  # (N, 4, 4)

    max_iters = max_iters if max_iters is not None else num_elements
    with trange(num_elements, desc='Motion-consistent grouping', leave=False, disable=not verbose) as pbar:
        for i_iter in range(max_iters):
            candidates, verified = unassigned_elements, np.array([], dtype=int)
            if len(unassigned_elements) == 0:
                break
            
            canonical_offsets = np.repeat(np.eye(4, dtype=dtype)[None], num_elements, axis=0)
            seed_poses_camera = np.repeat(np.eye(4, dtype=dtype)[None], num_frames, axis=0)
            included_frames = np.array([], dtype=int)
            while len(candidates) > 0:
                # Select the highest-priority element with sufficient overlap in included frames.
                feasible_seeds = candidates[np.sum(valid[included_frames[:, None], candidates[None, :]], axis=0) >= min(len(included_frames), min_coverage)]
                if len(feasible_seeds) == 0:
                    break
                seed = feasible_seeds[np.argmax(seed_priority[feasible_seeds])]

                # Extend seed poses
                new_frames = np.setdiff1d(np.where(valid[:, seed])[0], included_frames)
                seed_poses_camera[new_frames] = element_poses_camera[new_frames, seed] @ np.linalg.pinv(canonical_offsets[seed][None, :, :])
                included_frames = np.concatenate([included_frames, new_frames])

                # Test included frames progressively so that many candidates can be eliminated early
                test_skip = max(len(included_frames) // 4, 1)
                while True:
                    test_frames = included_frames[::test_skip]

                    # Align candidates to seed poses
                    candidate_included_valid = valid[test_frames[:, None], candidates[None, :]]
                    candidate_poses_masked = candidate_included_valid[:, :, None, None] * element_poses_camera[test_frames[:, None], candidates[None, :]]
                    seed_poses_masked = candidate_included_valid[:, :, None, None] * seed_poses_camera[test_frames, None, :, :]
                    rhs = np.concatenate([
                        candidate_poses_masked[:, :, :3, :3].swapaxes(0, 1).reshape(len(candidates), -1, 3),
                        (candidate_poses_masked[:, :, :3, 3] - seed_poses_masked[:, :, :3, 3]).swapaxes(0, 1).reshape(len(candidates), -1, 1)
                    ], axis=-1)
                    lhs = seed_poses_masked[:, :, :3, :3].transpose(1, 0, 2, 3).reshape(len(candidates), -1, 3)
                    canonical_offsets[candidates, :3, :] = np.linalg.pinv(lhs) @ rhs
                    
                    # Normalize each frame by its transformed element center, without expanding sampled points.
                    frame_centers = (candidate_poses_masked[..., :3, :3] @ canonical_means[candidates, :, None])[..., 0] + candidate_poses_masked[..., :3, 3]
                    frame_distance_sqr = np.einsum('tni,tni->tn', frame_centers, frame_centers)
                    delta_pose = candidate_poses_masked[..., :3, :] - seed_poses_masked[..., :3, :] @ canonical_offsets[None, candidates]
                    frame_error_sqr = np.einsum('tnij,tnij->tn', delta_pose @ canonical_moments[candidates], delta_pose) / np.maximum(frame_distance_sqr, np.finfo(dtype).eps)
                    # Invalid frames have zero residual; retain the worst valid frame's relative RMS.
                    relative_rms_error = np.sqrt(np.maximum(frame_error_sqr.max(axis=0), 0))
                    # Remove inconsistent candidates
                    candidates = candidates[relative_rms_error < compression_tolerance]

                    if test_skip == 1 or len(candidates) == 0:
                        break
                    test_skip = test_skip // 2

                # Verify elements whose valid frames are all covered by included_frames.
                new_verified = candidates[np.sum(valid[included_frames[:, None], candidates[None, :]], axis=0) == valid_sum[candidates]]
                verified = np.concatenate([verified, new_verified])
                candidates = np.setdiff1d(candidates, new_verified)

            if len(verified) > 0:
                body_labels[verified] = verified[0]
                num_bodies += 1
            pbar.update(len(verified))
            pbar.set_postfix({'num_bodies': num_bodies})
            unassigned_elements = np.setdiff1d(unassigned_elements, verified)

    return body_labels


class ObjectTracker:
    object_id: int
    triangles: tuple[np.ndarray, ...] | list[tuple[np.ndarray, ...]]
    frame_indices: list[int]

    def __init__(self, evaluated_object: bpy.types.Object):
        self.original_object = evaluated_object.original
        if is_mesh_object_locally_static(evaluated_object.original):
            self.triangles = None
        else:
            mesh = evaluated_object.to_mesh()
            self.triangles = self.extract_mesh_triangles(mesh)
            evaluated_object.to_mesh_clear()
        frame_idx = bpy.context.scene.frame_current
        self.frame_indices = [frame_idx]

    @staticmethod
    def extract_mesh_triangles(mesh: bpy.types.Mesh) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        "poly_id -> (uv_triangles, xyz_triangles). XYZ in local object space."
        # Get polygons
        poly_id_array = np.empty(len(mesh.polygons), dtype=np.int32)
        mesh.attributes['poly_id'].data.foreach_get('value', poly_id_array)

        poly_uv_array = np.empty((len(mesh.loops), 2), dtype=np.float32)
        mesh.attributes['poly_uv'].data.foreach_get('vector', poly_uv_array.ravel())

        poly_co_array = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get('co', poly_co_array.ravel())

        triangle_vertices_array = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get('vertices', triangle_vertices_array.ravel())

        triangle_loops_array = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
        mesh.loop_triangles.foreach_get('loops', triangle_loops_array.ravel())

        triangle_polygon_index_array = np.empty(len(mesh.loop_triangles), dtype=np.int32)
        mesh.loop_triangles.foreach_get('polygon_index', triangle_polygon_index_array)

        triangle_poly_id = poly_id_array[triangle_polygon_index_array]
        triangle_uvxyz = np.concatenate([
            poly_uv_array[triangle_loops_array],
            poly_co_array[triangle_vertices_array]
        ], axis=2)  # (num_triangles, 3, 5)

        valid = np.where(triangle_poly_id > 0)[0]
        triangle_poly_id = triangle_poly_id[valid]
        triangle_uvxyz = triangle_uvxyz[valid]

        poly_id, triangle_uvxyz, offsets = utils3d.np.group_as_segments(triangle_poly_id, triangle_uvxyz)
        return poly_id, triangle_uvxyz, offsets
    
    @staticmethod
    def triangles_equal(p1, p2):
        return all(np.array_equal(a, b) for a, b in zip(p1, p2))

    @property
    def num_frames(self):
        return len(self.frame_indices)
    
    @property
    def dynamics_type(self):
        if self.triangles is None:
            return "static"
        elif isinstance(self.triangles, list):
            return "nonrigid"
        else:
            if self.triangles[0].shape[0] == 0:
                return "invalid"
            else:
                return "static"
        
    def update(self, evaluated_object: bpy.types.Object):
        if self.triangles is None:
            return   # Always static
        
        frame_idx = bpy.context.scene.frame_current
        if frame_idx in self.frame_indices:
            return  # Already updated for this frame
        self.frame_indices.append(frame_idx)

        # Extract triangles from evaluated object
        mesh = evaluated_object.to_mesh()
        curr_triangles = self.extract_mesh_triangles(mesh)
        evaluated_object.to_mesh_clear()

        # Update triangles
        if isinstance(self.triangles, list):
            # Already dynamic
            self.triangles.append(curr_triangles)
        else:
            if not self.triangles_equal(self.triangles, curr_triangles):
                self.triangles = [self.triangles] * (self.num_frames - 1) + [curr_triangles]
    
    def fit_face_poses(self, verbose: bool = True) -> None:
        """Sample face trajectories and fit rigidity-regularized canonical-to-object affine poses."""
        if self.dynamics_type != "nonrigid":
            return
        
        # Extract trajectories
        sample_uv = utils3d.np.uv_map(3, 3).reshape(-1, 2)
        sample_uv += np.random.uniform(-0.001, 0.001, size=sample_uv.shape)   # add small noise in case of coincides with triangle edge
        num_samples = len(sample_uv)

        face_ids, all_put_indices = np.unique(np.concatenate([pids for pids, _, _ in self.triangles], axis=0), return_inverse=True)
        all_put_indices = np.split(all_put_indices, np.cumsum([len(pids) for pids, _, _ in self.triangles[:-1]]))
        num_faces = len(face_ids)

        trajs_xyz_local = np.zeros((self.num_frames, num_faces, num_samples, 3), dtype=np.float32)
        trajs_valid = np.zeros((self.num_frames, num_faces, num_samples), dtype=bool)
        for i_frame in trange(self.num_frames, desc='Extracting trajectories', leave=False, disable=not verbose):
            _, tri_uvxyz, offsets = self.triangles[i_frame]  
            put_indices = all_put_indices[i_frame]
            trajs_xyz_local[i_frame, put_indices], trajs_valid[i_frame, put_indices] = interpolate_triangular_uv(tri_uvxyz, offsets, sample_uv)

        self.face_ids = face_ids
        self.trajs_valid = trajs_valid
        self.trajs_xyz_local = trajs_xyz_local

        # Fit face poses against accumulated canonical observations in object-local space.
        accum = None
        chunk_size = 4
        face_poses = np.zeros((self.num_frames, num_faces, 4, 4), dtype=np.float32)
        face_valid = np.zeros((self.num_frames, num_faces), dtype=bool)
        for chunk_start in trange(0, self.num_frames, chunk_size, desc='Fitting face poses', leave=False, disable=not verbose):
            chunk_end = min(chunk_start + chunk_size, self.num_frames)
            face_poses[chunk_start:chunk_end], face_valid[chunk_start:chunk_end], face_stats, *_, accum = utils3d.np.solve_poses_sequential(
                self.trajs_xyz_local[chunk_start:chunk_end],
                self.trajs_valid[chunk_start:chunk_end].astype(np.float32),
                mode='affine-no-flip',
                accum=accum,
            )
        self.face_stats = face_stats
        self.face_valid = face_valid
        self.face_poses_local = face_poses


class InstanceTracker:
    instance_id: np.float32
    original_object: bpy.types.Object
    matrix: np.ndarray | list[np.ndarray]
    duplicated_matrices: set[tuple[tuple[float, ...], ...]]
    object_tracker: ObjectTracker
    num_frames: int

    def __init__(self, instance: bpy.types.DepsgraphObjectInstance, object_tracker: ObjectTracker):
        self.instance_id = get_instance_id(instance)
        self.original_object = instance.object.original
        self.object_tracker = object_tracker
        self.matrix = np.array(instance.matrix_world, dtype=np.float32)
        self.duplicated_matrices = None
        self.is_static_duplicated = True
        frame_idx = bpy.context.scene.frame_current
        self.frame_indices = [frame_idx]
    
    def add_duplicated(self, instance: bpy.types.DepsgraphObjectInstance):
        "Add another instance with the same instance ID. This can happen when there are duplicated instance IDs in the first frame. "
        if not self.is_duplicated:
            self.duplicated_matrices = {tuple(map(tuple, self.matrix))}
        self.duplicated_matrices.add(tuple(map(tuple, instance.matrix_world)))

    def update(self, instance: bpy.types.DepsgraphObjectInstance):
        frame_idx = bpy.context.scene.frame_current
        if self.duplicated_matrices is not None:
            matrix = tuple(map(tuple, instance.matrix_world))
            if matrix not in self.duplicated_matrices:
                self.is_static_duplicated = False
            return
        
        if frame_idx in self.frame_indices:
            return  # Already updated for this frame
        self.frame_indices.append(frame_idx)

        curr_matrix = np.array(instance.matrix_world, dtype=np.float32)
        if isinstance(self.matrix, list):
            self.matrix.append(curr_matrix)
        else:
            if not np.array_equal(self.matrix, curr_matrix):
                self.matrix = [self.matrix] * (self.num_frames - 1) + [curr_matrix]
        
    @property
    def num_frames(self):
        return len(self.frame_indices)

    @property
    def is_duplicated(self):
        return self.duplicated_matrices is not None
    
    @property
    def dynamics_type(self):
        if self.is_duplicated:
            if self.is_static_duplicated and self.object_tracker.dynamics_type == "static":
                return "static"
            else:
                return "invalid"
        else:
            if self.object_tracker.dynamics_type == "static":
                if isinstance(self.matrix, list):
                    return "rigid"
                else:
                    return "static"
            elif self.object_tracker.dynamics_type == "nonrigid":
                return "nonrigid"
            else:
                return "invalid"

    def group_and_refit_bodies(self, camera_to_world: np.ndarray, compression_tolerance: float = 0.001, verbose: bool = True) -> None:
        """Group faces by motion consistency, then refit shared affine body poses.

        camera_to_world maps Blender camera coordinates to world coordinates.
        Grouping uses canonical-to-camera face poses; refitting uses object-local
        samples and exports canonical-to-world body poses.
        """
        if self.object_tracker.dynamics_type != "nonrigid":
            return
        
        object_to_world = np.stack(self.matrix, axis=0) if isinstance(self.matrix, list) else np.repeat(self.matrix[None, :, :], self.num_frames, axis=0)
        object_to_camera = np.linalg.inv(camera_to_world) @ object_to_world  # (T, 4, 4)
        
        face_ids, trajs_xyz_local, trajs_valid = self.object_tracker.face_ids, self.object_tracker.trajs_xyz_local, self.object_tracker.trajs_valid
        _, num_faces, num_samples = trajs_xyz_local.shape[:3]
        num_frames = self.num_frames
        trajs_weights = trajs_valid.astype(np.float32) / np.square(utils3d.np.transform_points(trajs_xyz_local, object_to_camera[:, None, None])).sum(axis=-1).clip(np.finfo(np.float32).eps, None)

        face_stats = self.object_tracker.face_stats
        face_poses_local = self.object_tracker.face_poses_local
        face_valid = self.object_tracker.face_valid

        # Keep accumulated point weights for seed priority; grouping uses each frame's face-center distance.
        canonical_means, canonical_covariances = face_stats[:2]
        distance_weights = np.sum(trajs_weights, axis=(0, 2))
        face_labels = motion_consistent_grouping((canonical_means, canonical_covariances, distance_weights), object_to_camera[:, None, :, :] @ face_poses_local, face_valid, compression_tolerance=compression_tolerance, min_coverage=8, verbose=verbose)
        face_labels = np.unique(face_labels, return_inverse=True)[1]   # re-label to continuous labels
        body_labels, body_face_indices, body_face_offsets = utils3d.np.group_as_segments(face_labels)
        trajs_xyz_local = trajs_xyz_local[:, body_face_indices].reshape(num_frames, -1, 3)
        trajs_weights = trajs_weights[:, body_face_indices].reshape(num_frames, -1)
        body_sample_offsets = body_face_offsets * num_samples

        # Refit shared affine body poses from all member samples in object-local space.
        accum = None
        chunk_size = 4
        body_poses_local = np.zeros((num_frames, len(body_labels), 4, 4), dtype=np.float32)
        body_valid = np.zeros((num_frames, len(body_labels)), dtype=bool)
        for chunk_start in trange(0, num_frames, chunk_size, desc='Refitting body poses', leave=False, disable=not verbose):
            chunk_end = min(chunk_start + chunk_size, num_frames)
            body_poses_local[chunk_start:chunk_end], body_valid[chunk_start:chunk_end], *_, accum = utils3d.np.segment_solve_poses_sequential(
                trajs_xyz_local[chunk_start:chunk_end],
                trajs_weights[chunk_start:chunk_end],
                offsets=body_sample_offsets,
                mode='affine-no-flip',
                accum=accum,
            )
        body_poses_local = np.where(body_valid[:, :, None, None], body_poses_local, np.nan)
        body_poses_world_array = object_to_world[:, None, :, :] @ body_poses_local
        face_body_labels = {pid: label for pid, label in zip(face_ids, face_labels)}
        body_poses_world = {label: body_poses_world_array[:, i] for i, label in enumerate(body_labels)}

        self.body_poses_world = body_poses_world
        self.face_body_labels = face_body_labels

    def __str__(self):
        triangles = self.object_tracker.triangles
        if isinstance(triangles, list):
            min_triangles = min(len(t) for p, t, o in triangles)
            max_triangles = max(len(t) for p, t, o in triangles)
            if min_triangles == max_triangles:
                num_triangles = f'{min_triangles}'
            else:
                num_triangles = f'{min_triangles}~{max_triangles}'
        elif triangles is not None:
            num_triangles = len(triangles[1])
        else:
            num_triangles = 'N/A'
        
        return f"Instance(original_object=\"{self.original_object.name}\", dynamics_type={self.dynamics_type}, num_original_polygons={len(self.original_object.data.polygons)}, num_triangles={num_triangles})"
        

def compress_scene_motion(frame_range: Iterable[int] | None = None) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Compress scene motion into global affine bodies.

    Return instance-to-body and (instance, face)-to-body lookup tables as
    (keys, values) pairs, plus canonical-to-world body transforms (T, B, 4, 4).
    Body 0 represents static geometry; invalid body poses remain NaN.
    """
    scene = bpy.context.scene
    if frame_range is None:
        frame_range = range(scene.frame_start, scene.frame_end + 1)
    frame_range = list(frame_range)

    num_frames = len(frame_range)

    instance_trackers: dict[np.float32, InstanceTracker] = {}
    object_trackers: dict[int, ObjectTracker] = {}

    camera_to_world = []

    # Create trackers
    for i, frame_idx in enumerate(pbar := tqdm(frame_range, desc='Extracting dynamics')):
        bpy.context.scene.frame_set(frame_idx)
        depsgraph: bpy.types.Depsgraph = bpy.context.evaluated_depsgraph_get()    
        camera_to_world.append(np.array(scene.camera.matrix_world).astype(np.float32))
        for inst in depsgraph.object_instances:
            original_obj = inst.object.original
            evaluated_obj = inst.object
            if evaluated_obj.type != 'MESH' or original_obj.type != 'MESH':   
                continue    # If the instance is not a mesh, skip
            if original_obj.hide_render:
                continue    # If the original object is hidden in render, skip
            inst_id = get_instance_id(inst)
            if not is_mesh_object_locally_static(original_obj) and not all(attr in evaluated_obj.data.attributes for attr in ['poly_id', 'poly_uv']):
                if i == 0:
                    print(f"Warning: Instance ID {inst_id} for object {original_obj.name} at frame {frame_idx} may be dynamic but missing required attributes. This instance will be ignored.")
                continue

            obj_id = original_obj.pass_index
            if i == 0:  # First frame, initialize trackers
                if obj_id not in object_trackers:
                    object_trackers[obj_id] = ObjectTracker(evaluated_obj)
                
                if inst_id in instance_trackers:
                    # Duplicate instance ID in the first frame
                    instance_trackers[inst_id].add_duplicated(inst)
                else:
                    instance_trackers[inst_id] = InstanceTracker(inst, object_tracker=object_trackers[obj_id])
            else: # Subsequent frames
                if obj_id in object_trackers:
                    object_trackers[obj_id].update(evaluated_obj)
                if inst_id in instance_trackers:
                    instance_trackers[inst_id].update(inst)
                   
        counts = {
            k: sum(1 for instance in instance_trackers.values() if instance.dynamics_type == k)
            for k in ['static', 'rigid', 'nonrigid', 'invalid']
        }
        pbar.set_postfix(counts)

    camera_to_world = np.array(camera_to_world, dtype=np.float32)

    # Fit face poses once per shared object before grouping its individual instances.
    max_workers = (os.cpu_count() or 64) // 2
    nonrigid_objects = [tracker for tracker in object_trackers.values() if tracker.dynamics_type == 'nonrigid']
    with (
        ThreadPoolExecutor(max_workers=max_workers) as executor,
        tqdm(total=len(nonrigid_objects), desc='Fitting non-rigid object faces') as pbar
    ):
        def _task(object_tracker: ObjectTracker):
            object_tracker.fit_face_poses(verbose=False)
            pbar.update(1)
        list(executor.map(_task, nonrigid_objects))

    # Group motion-consistent faces and refit affine bodies separately for each instance.
    nonrigid_instances = [instance for instance in instance_trackers.values() if instance.object_tracker.dynamics_type == 'nonrigid']
    with (
        ThreadPoolExecutor(max_workers=max_workers) as executor,
        tqdm(total=len(nonrigid_instances), desc='Compressing non-rigid instance motion') as pbar
    ): 
        def _task(instance_tracker: InstanceTracker):
            instance_tracker.group_and_refit_bodies(camera_to_world, verbose=False)
            pbar.update(1)  
        list(executor.map(_task, nonrigid_instances))

    # Assign global body IDs and collect canonical-to-world body transforms.
    next_body_id = 1
    instance_to_body = {}
    face_body_ids = {}
    body_transforms_world = []
    body_transforms_world.append(np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0))  # Body 0 is static geometry.
    for inst_id, instance in tqdm(instance_trackers.items(), desc='Collect body IDs and transforms'):
        if instance.dynamics_type == 'invalid':
            continue
        elif instance.dynamics_type == 'static':
            instance_to_body[inst_id] = 0
        elif instance.dynamics_type == 'rigid':
            instance_to_body[inst_id] = next_body_id
            if isinstance(instance.matrix, list):
                object_to_world = np.stack(instance.matrix, axis=0)  # (T, 4, 4)
            else:
                object_to_world = np.repeat(instance.matrix[None, :, :], num_frames, axis=0)  # (T, 4, 4)
            body_transforms_world.append(object_to_world)
            next_body_id += 1
        elif instance.dynamics_type == 'nonrigid':
            local_to_global_body_ids = {}
            for body_id, poses in instance.body_poses_world.items():
                body_transforms_world.append(poses)
                local_to_global_body_ids[body_id] = next_body_id
                next_body_id += 1
            for poly_id, body_id in instance.face_body_labels.items():
                face_body_ids[(inst_id, poly_id)] = local_to_global_body_ids[body_id]

    instance_id_keys = np.array(list(instance_to_body.keys()), dtype=np.float32)
    instance_body_id_values = np.array(list(instance_to_body.values()), dtype=np.int32)
    instance_body_ids = (instance_id_keys, instance_body_id_values)

    face_id_keys = np.array(list(face_body_ids.keys()), dtype=np.float32).reshape(-1, 2)
    face_body_id_values = np.array(list(face_body_ids.values()), dtype=np.int32)
    face_body_ids = (face_id_keys, face_body_id_values)

    body_transforms_world = np.stack(body_transforms_world, axis=1)  # (T, num_bodies, 4, 4)
    
    return instance_body_ids, face_body_ids, body_transforms_world