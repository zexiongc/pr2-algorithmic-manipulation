"""Latest-snapshot RGB-D and friction processing, independent of the servo loop.

All OpenGL contexts and observer state belong to one worker thread. Simulation
state is copied, never shared/mutated. Only geometry IDs provide segmentation;
object pose, normals, dimensions and contact candidates are derived from clouds.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import queue
import threading
import time

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .point_cloud import PointCloudCamera, voxel_downsample
from .point_cloud_grasp import analyze_cloud, estimate_normals, load_support
from .section_pose import section_reference, section_rotation
from .pose_filter import AttachmentPoseFilter,measurement_covariance


@dataclass
class Observation:
    sequence: int
    epoch: int
    source_time: float
    completed_wall: float
    mode: str
    center: np.ndarray | None
    rotation: np.ndarray | None
    half_length: float | None
    cloud: object | None
    analysis: dict | None
    transform: np.ndarray | None
    error: str | None
    processing_ms: float
    registration_error_m: float | None = None
    estimation: dict | None = None
    raw_center: np.ndarray | None = None
    raw_rotation: np.ndarray | None = None


def rigid_fit(source, target):
    a, b = source.mean(axis=0), target.mean(axis=0)
    U, _, Vt = np.linalg.svd((source-a).T@(target-b))
    R = Vt.T@U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T@U.T
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = b-R@a
    return T


def register_cloud(reference, observed, prior, iterations=12):
    """Trimmed point-to-point ICP near an encoder-motion prior; returns quality."""
    source = reference[::max(1, len(reference)//1800)]
    target = observed[::max(1, len(observed)//3000)]
    if min(len(source), len(target)) < 40:
        raise ValueError('Too few observed object points for tracking')
    tree = cKDTree(target)
    transform = prior.copy()
    for _ in range(iterations):
        moved = source@transform[:3, :3].T+transform[:3, 3]
        distances, index = tree.query(moved)
        threshold = min(.012, max(.002, float(np.percentile(distances, 45))))
        keep = distances <= threshold
        if keep.sum() < 30:
            raise ValueError('Insufficient cloud overlap for object registration')
        delta = rigid_fit(moved[keep], target[index[keep]])
        transform = delta@transform
        if np.linalg.norm(delta[:3, 3]) < 1e-5 and np.linalg.norm(Rotation.from_matrix(delta[:3, :3]).as_rotvec()) < 1e-4:
            break
    moved = source@transform[:3, :3].T+transform[:3, 3]
    distances, _ = tree.query(moved)
    backward, _ = cKDTree(moved).query(target)
    # Visibility-aware quality: trimmed bidirectional residual + minimum overlap.
    error = max(float(np.percentile(distances, 40)), float(np.percentile(backward, 40)))
    coverage = min(float(np.mean(distances < .006)), float(np.mean(backward < .006)))
    if error > .006 or coverage < .25:
        raise ValueError(f'Object registration residual too large: {error:.4f} m')
    return transform, error


def cylinder_pose_from_cloud(points):
    """Convex cylinder axis from normal covariance; initial sign convention -Y."""
    center = (points.min(axis=0)+points.max(axis=0))/2
    p, _ = voxel_downsample(points, np.zeros_like(points, dtype=np.uint8), .002)
    normals, curvature, planar = estimate_normals(p, center)
    keep = (curvature < .015) & (planar > .15)
    if keep.sum() < 40:
        raise ValueError('Insufficient reliable surface normals for cylinder pose')
    _, vectors = np.linalg.eigh(normals[keep].T@normals[keep])
    axis = vectors[:, 0]
    if axis[1] > 0:
        axis = -axis
    x = np.array([1., 0., 0.]); x -= (x@axis)*axis; x /= np.linalg.norm(x)
    rotation = np.column_stack([x, np.cross(axis, x), axis])
    half_length = float(np.ptp((p-center)@axis)/2)
    if not .015 < half_length < .10:
        raise ValueError('Observed object dimensions do not match the cylinder task')
    return center, rotation, half_length


def object_pose_from_cloud(points, prior_rotation=None):
    """Estimate the frame of a convex flat-ended elongated object from normals.

    The reset prior puts its long axis near -Y, resolving symmetric frames.
    Face normals and support dimensions are measured from the point cloud.
    This is not a semantic pose estimator for arbitrary household items.
    """
    center = (points.min(0)+points.max(0))/2
    p, _ = voxel_downsample(points, np.zeros_like(points,dtype=np.uint8), .002)
    normals, curvature, planar = estimate_normals(p, center)
    reliable = (curvature < .01) & (planar > .15)
    prior = Rotation.from_euler('x',np.pi/2).as_matrix() if prior_rotation is None else prior_rotation
    cap_projection=normals@prior[:,2]
    caps = normals[reliable & (abs(cap_projection) > .98)]
    if len(caps) < 12:
        raise ValueError('Flat end faces are insufficiently observed for object-axis estimation')
    caps *= np.where(caps@prior[:,2] < 0,-1.,1.)[:,None]
    axis = np.median(caps,axis=0); axis /= np.linalg.norm(axis)
    x = prior[:,0].copy(); x -= (x@axis)*axis; x /= np.linalg.norm(x)
    sides = normals[reliable & (abs(normals@x) > .98)]
    if prior_rotation is None and len(sides) >= 12:
        sides *= np.where(sides@x < 0,-1.,1.)[:,None]
        x = np.median(sides,axis=0); x -= (x@axis)*axis; x /= np.linalg.norm(x)
    rotation = np.column_stack([x,np.cross(axis,x),axis])
    local = p@rotation
    lo,hi = local.min(0),local.max(0)
    center = rotation@((lo+hi)/2)
    half_length = float((hi[2]-lo[2])/2)
    if prior_rotation is None and not .025 < half_length < .10:
        raise ValueError('Observed object is outside the supported size range')
    return center,rotation,half_length


def convex_support_center(reference_relative, observed, change_rotation, prior_center):
    """Constrain translation with visible convex support planes, without a mesh.

    For an outward surface normal n, n.c = n.p - max_q n.R.q.
    An encoder prior retains translation along unobserved directions. This avoids
    the unconstrained sliding of partial-view point-to-point ICP along a face.
    """
    p,_=voxel_downsample(observed,np.zeros_like(observed,dtype=np.uint8),.002)
    # A visible-cloud box center can lie ON the only visible end face.
    # Orienting normals from it randomly flips that face under rounding.
    # The tracked interior center disambiguates outward support planes.
    n,curvature,planar=estimate_normals(p,prior_center)
    keep=(curvature<.002)&(planar>.2)
    p,n=p[keep],n[keep]
    if len(p)<12:raise ValueError('Insufficient observed support planes for translation')
    stride=max(1,len(p)//160);p,n=p[::stride],n[::stride]
    reference=reference_relative[::max(1,len(reference_relative)//2400)]@change_rotation.T
    support=np.max(reference@n.T,axis=0)
    b=np.sum(n*p,axis=1)-support
    # Work in residuals around the prior for a well-scaled regularizer.
    residual=b-n@prior_center
    regularization=.002*len(n)
    correction=np.linalg.solve(n.T@n+regularization*np.eye(3),n.T@residual)
    return prior_center+correction


class OnlinePerception:
    def __init__(self, scene, *, width=320, height=240, candidates=48, mass=.15, mu=.8, generic_object=False):
        self.scene = str(scene)
        self.width, self.height, self.candidates = width, height, candidates
        self.mass, self.mu = mass, mu
        self.generic_object = generic_object
        self._queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest = None
        self._epoch = 0
        self._mode = 'search'
        self._reference = None
        self._sequence = 0
        self.dropped_snapshots = 0
        self.history = []
        self._thread = threading.Thread(target=self._worker, name='rgbd-friction-worker', daemon=True)
        self._thread.start()

    @property
    def epoch(self):
        with self._lock:
            return self._epoch

    def submit(self, data, ee_transform, contact_forces=None, jaw_angles=None):
        with self._lock:
            self._sequence += 1
            job = {'sequence': self._sequence, 'epoch': self._epoch, 'mode': self._mode,
                   'reference': self._reference, 'time': float(data.time),
                   'qpos': data.qpos.copy(), 'qvel': data.qvel.copy(), 'ctrl': data.ctrl.copy(),
                   'eq_active': data.eq_active.copy(), 'ee': ee_transform.copy(),
                   'forces':None if contact_forces is None else np.array(contact_forces).copy(),
                   'jaws':None if jaw_angles is None else np.array(jaw_angles).copy()}
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            try:
                self._queue.get_nowait(); self.dropped_snapshots += 1
            except queue.Empty:
                pass
            self._queue.put_nowait(job)
        return job['sequence']

    def latest(self):
        with self._lock:
            return self._latest

    def lock_grasp(self, observation, selected, ee_transform):
        if observation.cloud is None or observation.center is None:
            raise ValueError('Cannot commit a grasp without a valid visual observation')
        reference = {'points': observation.cloud.points.copy(), 'center': observation.center.copy(),
                     'rotation': observation.rotation.copy(), 'half_length': observation.half_length,
                     'selected': selected, 'ee': ee_transform.copy(),
                     'section':section_reference(observation.cloud.points,observation.rotation) if self.generic_object else None}
        with self._lock:
            self._epoch += 1; self._mode = 'held'; self._reference = reference; self._latest = None

    def release(self):
        with self._lock:
            self._epoch += 1; self._mode = 'released'; self._latest = None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=20)
        if self._thread.is_alive():
            raise RuntimeError('Perception worker did not stop within 20 seconds')

    def _worker(self):
        observers = []
        try:
            model = mujoco.MjModel.from_xml_path(self.scene)
            data = mujoco.MjData(model)
            observers.append(PointCloudCamera(model, width=self.width, height=self.height))
            for azimuth in (0., 180.):
                camera = mujoco.MjvCamera(); camera.type = mujoco.mjtCamera.mjCAMERA_FREE
                camera.distance = .65; camera.elevation = -25; camera.azimuth = azimuth
                observers.append(PointCloudCamera(model, camera=camera, camera_name=f'online_scan_{azimuth}',
                                                 width=self.width, height=self.height))
            prior_transform = np.eye(4)
            previous_ee = None
            previous_epoch = None
            pose_filter=None;filter_epoch=None
            while not self._stop.is_set():
                try:
                    job = self._queue.get(timeout=.1)
                except queue.Empty:
                    continue
                start = time.perf_counter()
                try:
                    data.qpos[:] = job['qpos']; data.qvel[:] = job['qvel']; data.ctrl[:] = job['ctrl']
                    data.eq_active[:] = job['eq_active']; data.time = job['time']
                    mujoco.mj_forward(model, data)
                    captures = []
                    initial = observers[0].capture(data, voxel_size=0)
                    target = (initial.points.min(axis=0)+initial.points.max(axis=0))/2
                    captures.append(initial)
                    for observer in observers[1:]:
                        observer.camera_id.lookat[:] = target
                        try:
                            captures.append(observer.capture(data, voxel_size=0))
                        except RuntimeError:
                            pass  # one obstructed camera is allowed, but tracking still needs overlap
                    raw = np.concatenate([c.raw_points for c in captures])
                    colors = np.concatenate([c.rgb[c.pixels[:, 1], c.pixels[:, 0]] for c in captures])
                    points, colors = voxel_downsample(raw, colors, .0015)
                    cloud = replace(initial, points=points, colors=colors,
                                    metadata={**initial.metadata, 'view_count': len(captures),
                                              'point_count': len(points), 'bounds_min_m': points.min(0).tolist(),
                                              'bounds_max_m': points.max(0).tolist(), 'used_by_grasp_analysis': True,
                                              'used_by_planner_or_controller': True})
                    error = None
                    estimation={'method':'inactive','mode':job['mode'],'slip_suspected':False,'event_new':False}
                    raw_center=None;raw_rotation=None
                    if job['mode'] == 'search':
                        pose_estimator = object_pose_from_cloud if self.generic_object else cylinder_pose_from_cloud
                        center, rotation, half_length = pose_estimator(points)
                        analysis = analyze_cloud(points, mass=self.mass, mu=self.mu,
                                                 max_candidates=self.candidates, spatial_diversity=True)
                        transform = np.eye(4)
                        registration_error = None
                    else:
                        ref = job['reference']
                        if job['mode'] == 'held':
                            if previous_epoch == job['epoch'] and previous_ee is not None:
                                prior = job['ee']@np.linalg.inv(previous_ee)@prior_transform
                            else:
                                prior = job['ee']@np.linalg.inv(ref['ee'])
                        else:
                            prior = prior_transform
                        measured_section_rotation=None
                        if self.generic_object:
                            # Visible support planes also seed reacquisition after
                            # a release/drop or motion inside the closing jaws.
                            predicted_rotation=prior[:3,:3]@ref['rotation']
                            _,face_rotation,_=object_pose_from_cloud(points,predicted_rotation)
                            if ref.get('section') is not None:
                                face_rotation=section_rotation(points,face_rotation,ref['section'])
                                measured_section_rotation=face_rotation.copy()
                            change=face_rotation@ref['rotation'].T
                            predicted_center=prior[:3,:3]@ref['center']+prior[:3,3]
                            seeded_center=convex_support_center(ref['points']-ref['center'],points,change,predicted_center)
                            prior=prior.copy();prior[:3,:3]=change
                            prior[:3,3]=seeded_center-change@ref['center']
                        transform, registration_error = register_cloud(ref['points'], points, prior)
                        center = transform[:3, :3]@ref['center']+transform[:3, 3]
                        rotation = transform[:3, :3]@ref['rotation']
                        if self.generic_object:
                            # Partial-view ICP may tilt a prism while matching only
                            # one side face. Observed end-face normals constrain
                            # that unobservable rotation without simulator pose.
                            _, rotation, _ = object_pose_from_cloud(points, rotation)
                            if measured_section_rotation is not None:rotation=measured_section_rotation
                            change=rotation@ref['rotation'].T
                            predicted_center=prior[:3,:3]@ref['center']+prior[:3,3]
                            center=convex_support_center(ref['points']-ref['center'],points,change,predicted_center)
                            transform[:3,:3] = rotation@ref['rotation'].T
                            transform[:3,3] = center-transform[:3,:3]@ref['center']
                        raw_transform=transform.copy()
                        raw_center=center.copy();raw_rotation=rotation.copy()
                        if job['mode']=='held':
                            if pose_filter is None or filter_epoch!=job['epoch']:
                                pose_filter=AttachmentPoseFilter(yaw_observable=self.generic_object,
                                    symmetry_order=2 if self.generic_object else 0)
                                filter_epoch=job['epoch']
                            covariance=measurement_covariance(registration_error,len(points),
                                yaw_observable=self.generic_object,section=ref.get('section'))
                            estimate=pose_filter.observe(job['time'],job['ee'],center,rotation,covariance,
                                forces=job['forces'],jaws=job['jaws'])
                            center,rotation,estimation=estimate.center,estimate.rotation,estimate.diagnostics
                            if estimation['status']=='measurement_rejected':
                                error='Pose measurement rejected by Kalman innovation gate'
                            transform=transform.copy()
                            transform[:3,:3]=rotation@ref['rotation'].T
                            transform[:3,3]=center-transform[:3,:3]@ref['center']
                        else:
                            pose_filter=None;filter_epoch=None
                        if job['mode']!='held' or estimation.get('measurement_used'):
                            previous_ee=job['ee'].copy();previous_epoch=job['epoch']
                            prior_transform=raw_transform
                        # Registration's next encoder prior remains RAW above;
                        # feeding the fused posterior back into ICP would count
                        # the same motion information twice.
                        half_length = ref['half_length']
                        selected = dict(ref['selected'])
                        contacts = np.array(selected['contacts_m'])@transform[:3, :3].T+transform[:3, 3]
                        normals = np.array(selected['inward_normals'])@transform[:3, :3].T
                        required = load_support(contacts, normals, center, self.mass, self.mu, 8.)
                        selected.update(contacts_m=contacts.tolist(), inward_normals=normals.tolist(),
                                        center_m=contacts.mean(0).tolist(),
                                        required_normal_force_N=required)
                        analysis = {'selected': selected, 'required_normal_force_N': required,
                                    'status': 'load_supported' if required is not None else 'load_unsupported',
                                    'mode': job['mode'], 'geometry_source': 'registered live cloud and committed cloud contacts'}
                    result = Observation(job['sequence'], job['epoch'], job['time'], time.monotonic(),
                                         job['mode'], center, rotation, half_length, cloud, analysis,
                                         transform, error, (time.perf_counter()-start)*1000, registration_error,estimation,
                                         center.copy() if raw_center is None else raw_center,
                                         rotation.copy() if raw_rotation is None else raw_rotation)
                except Exception as exc:
                    # Missing/invalid camera data is never published as fresh
                    # vision. Only grow uncertainty until a valid image returns.
                    if pose_filter is not None and filter_epoch==job['epoch'] and job['mode']=='held':
                        try:pose_filter.predict_to(job['time'])
                        except ValueError:pass
                    prediction={'method':'prediction_only','mode':job['mode'],'slip_suspected':False,'event_new':False}
                    if pose_filter is not None and pose_filter.P is not None and filter_epoch==job['epoch']:
                        prediction.update(method='relative_pose_error_state_ekf',status='prediction_only',
                            covariance_relative=pose_filter.P.tolist(),
                            last_measurement_time_s=pose_filter.last_accepted,
                            slip_suspected=pose_filter.latched,event_id=pose_filter.event_id)
                    result = Observation(job['sequence'], job['epoch'], job['time'], time.monotonic(),
                                         job['mode'], None, None, None, None, None, None,
                                         f'{type(exc).__name__}: {exc}', (time.perf_counter()-start)*1000,
                                         estimation=prediction)
                with self._lock:
                    if job['epoch'] != self._epoch:
                        continue
                    self._latest = result
                    self.history.append({'sequence': result.sequence, 'epoch': result.epoch,
                                         'source_time_s': result.source_time, 'mode': result.mode,
                                         'points': 0 if result.cloud is None else len(result.cloud.points),
                                         'processing_ms': result.processing_ms, 'error': result.error,
                                         'center_m': None if result.center is None else result.center.tolist(),
                                         'registration_error_m': result.registration_error_m,'estimation':result.estimation,
                                         'raw_center_m':None if result.raw_center is None else result.raw_center.tolist(),
                                         'raw_rotation_world':None if result.raw_rotation is None else result.raw_rotation.tolist(),
                                         'axis_world': None if result.rotation is None else result.rotation[:,2].tolist(),
                                         'rotation_world': None if result.rotation is None else result.rotation.tolist(),
                                         'required_normal_force_N': None if result.analysis is None else
                                         (result.analysis.get('required_normal_force_N') if result.mode != 'search' else
                                          (result.analysis['selected'] or {}).get('required_normal_force_N'))})
        except Exception as exc:
            with self._lock:
                self._latest = Observation(-1, self._epoch, 0, time.monotonic(), self._mode,
                                           None, None, None, None, None, None,
                                           f'Worker initialization failed: {exc}', 0.)
        finally:
            for observer in observers:
                observer.close()
