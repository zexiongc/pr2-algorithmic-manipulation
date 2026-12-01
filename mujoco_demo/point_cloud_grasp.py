"""Observed-surface grasp screening for the independent point-cloud demo.

Only points, assumed mass/friction and known table elevation enter the scorer.
No simulator object pose, radius, analytic normals or contact locations are used.
The finite sampled search is not a global optimum or a robot motion plan.
"""
from dataclasses import replace
import json
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .point_cloud import PointCloudCamera, voxel_downsample


def fuse_scan_views(model, data, initial, *, width=640, height=480,
                    voxel_size=.001, max_depth=5.):
    """Two additional virtual RGB-D views; no physical robot/camera state changes."""
    target = (initial.points.min(axis=0)+initial.points.max(axis=0))/2
    captures = [initial]
    for azimuth in (0., 180.):
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = target
        camera.distance = .65
        camera.azimuth = azimuth
        camera.elevation = -25.
        with PointCloudCamera(model, camera=camera, camera_name=f'scan_{azimuth:.0f}_deg',
                              width=width, height=height) as observer:
            captures.append(observer.capture(data, voxel_size=0, max_depth=max_depth))
    fusion_start = time.perf_counter()
    raw = np.concatenate([c.raw_points for c in captures])
    rgb = np.concatenate([c.rgb[c.pixels[:, 1], c.pixels[:, 0]] for c in captures])
    points, colors = voxel_downsample(raw, rgb, voxel_size)
    fusion_ms = (time.perf_counter()-fusion_start)*1000
    metadata = dict(initial.metadata)
    metadata.update(point_count=len(points), raw_point_count=len(initial.raw_points), fused_input_point_count=len(raw),
                    bounds_min_m=points.min(axis=0).tolist(), bounds_max_m=points.max(axis=0).tolist(),
                    observation='three fused visible-surface views; no shape completion',
                    view_count=len(captures),
                    scan_views=[{'name': c.metadata['camera'], 'point_count': len(c.raw_points),
                                 'intrinsics': c.intrinsics.tolist(),
                                 'world_from_camera_cv': c.world_from_camera.tolist()} for c in captures])
    # Initial images/calibration and pixel correspondence remain initial-view data.
    # Keep fused arrays explicit so capture.npz does not suggest a pixel mapping for the fusion.
    metadata['raw_point_count_initial_view'] = len(initial.raw_points)
    metadata['fusion_note'] = 'RGB/depth/segmentation and source_pixels_uv describe the initial view; points_world is fused.'
    metadata['timing_ms'] = {'render_rgb_depth_segmentation': sum(c.metadata['timing_ms']['render_rgb_depth_segmentation'] for c in captures),
                             'reconstruction_filtering_downsample': sum(c.metadata['timing_ms']['reconstruction_filtering_downsample'] for c in captures)+fusion_ms,
                             'fusion_downsample': fusion_ms,
                             'capture_total_excluding_context_creation_and_output': sum(c.metadata['timing_ms']['capture_total_excluding_context_creation_and_output'] for c in captures)+fusion_ms}
    metadata.pop('evaluation_only', None)  # old single-view truth errors do not describe this fused set
    return replace(initial, points=points, colors=colors, metadata=metadata)


def estimate_normals(points, center, neighbors=24):
    """Local PCA; orient outward from an interior COM proxy for this convex object."""
    k = min(neighbors, len(points))
    if k < 8:
        raise ValueError('At least eight reconstructed points are needed for contact normals')
    _, indices = cKDTree(points).query(points, k=k)
    patches = points[indices]
    offsets = patches-patches.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', offsets, offsets)/k
    values, vectors = np.linalg.eigh(covariance)
    normals = vectors[:, :, 0]
    normals *= np.where(np.sum(normals*(points-center), axis=1) < 0, -1., 1.)[:, None]
    curvature = values[:, 0]/np.maximum(values.sum(axis=1), 1e-15)
    planar = values[:, 1]/np.maximum(values[:, 2], 1e-15)
    return normals, curvature, planar


def load_support(contacts, inward, com, mass, mu, max_force, torsion=.02):
    """Minimum maximum contact normal force for static gravity + moment balance."""
    columns, owners, directions = [], [], []
    for i, (point, normal) in enumerate(zip(contacts, inward)):
        helper = np.eye(3)[np.argmin(abs(normal))]
        t1 = np.cross(normal, helper); t1 /= np.linalg.norm(t1)
        t2 = np.cross(normal, t1)
        for angle in np.linspace(0, 2*np.pi, 16, endpoint=False):
            force = normal+mu*(np.cos(angle)*t1+np.sin(angle)*t2)
            for sign in (-1., 1.):
                columns.append(np.r_[force, np.cross(point-com, force)+sign*torsion*normal])
                owners.append(i); directions.append(force)
    A = np.array(columns).T
    normal_rows = np.array([[float(i == owner) for owner in owners] for i in range(2)])
    result = linprog(np.r_[np.zeros(len(columns)), 1.],
                     A_ub=np.c_[normal_rows, -np.ones(2)], b_ub=np.zeros(2),
                     A_eq=np.c_[A, np.zeros(6)], b_eq=[0, 0, mass*9.81, 0, 0, 0],
                     bounds=[(0, None)]*len(columns)+[(0, max_force)], method='highs')
    if not result.success:
        return None
    return float(result.x[-1])


def _spread_indices(points, count):
    """Deterministic farthest-point subsampling, not biased by raw point density."""
    first = int(np.argmin(points[:, 0]))
    selected, distances = [first], np.full(len(points), np.inf)
    for _ in range(min(count, len(points))-1):
        distances = np.minimum(distances, np.sum((points-points[selected[-1]])**2, axis=1))
        selected.append(int(np.argmax(distances)))
    return np.array(selected)


def analyze_cloud(points, *, mass=.15, mu=.8, max_normal_force=8., max_width=.10,
                  table_height=.70, max_candidates=60, spatial_diversity=False):
    """Return best observed pair under an explicit finite candidate/load criterion."""
    start = time.perf_counter()
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 30 or not np.isfinite(points).all():
        raise ValueError('Need at least 30 finite 3D points for grasp screening')
    if not all(np.isfinite(x) and x > 0 for x in (mass, max_normal_force, max_width)):
        raise ValueError('Mass, maximum force and opening must be finite and positive')
    if not np.isfinite(mu) or mu < 0:
        raise ValueError('Friction must be finite and nonnegative')
    if not np.isfinite(table_height) or max_candidates < 1:
        raise ValueError('Invalid table elevation or candidate budget')
    # Reduce dense view overlap before PCA and pair generation.
    p, _ = voxel_downsample(points, np.zeros_like(points, dtype=np.uint8), .002)
    com = (p.min(axis=0)+p.max(axis=0))/2
    normals, curvature, planar = estimate_normals(p, com)
    # Avoid uncertain cap/rim transitions and finger/table collisions.
    good = ((curvature < .025) & (planar > .15) &
            (p[:, 2] > table_height+.023))
    eligible = np.flatnonzero(good)
    phi = np.arctan(mu)
    pairs = []
    seen = set()
    if len(eligible) >= 2:
        seeds = eligible[_spread_indices(p[eligible], 120)]
        for i in seeds:
            delta = p[eligible]-p[i]
            width = np.linalg.norm(delta, axis=1)
            directions = delta/np.maximum(width[:, None], 1e-12)
            cos1 = directions@(-normals[i])
            cos2 = np.sum(directions*normals[eligible], axis=1)
            valid = (width >= .025) & (width <= max_width) & (abs(directions[:, 2]) < .42)
            valid &= (cos1 >= np.cos(phi)) & (cos2 >= np.cos(phi))
            choices = np.flatnonzero(valid)
            if len(choices) == 0:
                continue
            # Keep multiple good opposing patches for each sampled contact.
            heuristic = (np.linalg.norm((p[i]+p[eligible[choices]])/2-com, axis=1)/.04 +
                         np.arccos(np.clip(np.minimum(cos1[choices], cos2[choices]), -1, 1))/max(phi, 1e-12))
            for k in choices[np.argsort(heuristic)[:5]]:
                j = int(eligible[k]); key = tuple(sorted((int(i), j)))
                if key in seen:
                    continue
                seen.add(key)
                contacts = p[list(key)]
                d = (contacts[1]-contacts[0])/np.linalg.norm(contacts[1]-contacts[0])
                inward = -normals[list(key)]
                angles = np.arccos(np.clip([inward[0]@d, inward[1]@(-d)], -1, 1))
                approach = np.array([0., 0., -1.])
                approach -= (approach@d)*d
                approach /= np.linalg.norm(approach)
                side = np.cross(approach, d)
                bottom = contacts[:, 2]-.022*(abs(approach[2])+abs(side[2]))
                if min(bottom) < table_height+.001:
                    continue
                center = contacts.mean(axis=0)
                pairs.append({'contacts': contacts, 'inward': inward, 'center': center,
                              'approach': approach, 'rotation': np.column_stack([approach, d, side]),
                              'angle': float(max(angles)), 'margin': float(phi-max(angles)),
                              'lever': float(np.linalg.norm(center-com)),
                              'width': float(np.linalg.norm(contacts[1]-contacts[0]))})
    pairs.sort(key=lambda c: (c['lever']/.04+c['angle']/max(phi, 1e-12), c['angle']))
    if spatial_diversity and len(pairs) > max_candidates:
        quality_count = max(1, max_candidates//3)
        quality = pairs[:quality_count]
        remaining = pairs[quality_count:]
        indices = _spread_indices(np.array([c['center'] for c in remaining]), max_candidates-quality_count)
        pairs = quality+[remaining[i] for i in indices]
    else:
        pairs = pairs[:max_candidates]
    feasible = []
    for candidate_id, candidate in enumerate(pairs):
        worst = 0.
        for angle in np.linspace(0, -np.pi/2, 9):
            Q = Rotation.from_euler('x', angle).as_matrix()
            required = load_support((candidate['contacts']-com)@Q.T,
                                    candidate['inward']@Q.T, np.zeros(3), mass, mu, max_normal_force)
            if required is None:
                break
            worst = max(worst, required)
        else:
            feasible.append({'candidate_id': candidate_id,
                             'contacts_m': candidate['contacts'].tolist(),
                             'inward_normals': candidate['inward'].tolist(),
                             'center_m': candidate['center'].tolist(),
                             'approach_direction': candidate['approach'].tolist(),
                             'gripper_rotation_world': candidate['rotation'].tolist(),
                             'tool_site_m': (candidate['center']-.008*candidate['approach']).tolist(),
                             'width_m': candidate['width'], 'com_lever_arm_m': candidate['lever'],
                             'antipodal_angle_max_deg': float(np.rad2deg(candidate['angle'])),
                             'friction_cone_half_angle_deg': float(np.rad2deg(phi)),
                             'angular_margin_deg': float(np.rad2deg(candidate['margin'])),
                             'required_normal_force_N': worst,
                             'force_budget_margin_N': max_normal_force-worst})
    feasible.sort(key=lambda c: (round(c['required_normal_force_N'], 2), c['com_lever_arm_m'],
                                -c['angular_margin_deg']))
    selected = feasible[0] if feasible else None
    return {'status': 'feasible_candidate_found' if selected else 'no_feasible_candidate',
            'scope': 'best of finite point-cloud candidates; not a global optimum or executable robot grasp',
            'geometry_source': 'fused rendered points and local PCA normals; no analytic cylinder contacts',
            'normal_orientation_assumption': 'convex object; outward normals point away from interior COM proxy',
            'com_proxy_m': com.tolist(), 'com_assumption': 'AABB midpoint, approximately uniform convex object; not measured mass center',
            'assumed_mass_kg': mass, 'assumed_sliding_friction': mu, 'assumed_soft_contact_torsion_m': .02,
            'table_height_m': table_height, 'normal_force_budget_N': max_normal_force, 'max_width_m': max_width,
            'ranking': 'min worst-case required normal force, rounded to 0.01 N; then min COM lever arm; then max angular margin',
            'pose_checks': 'nine quasi-static world-X rolls from 0 to -90 degrees; yaw does not change gravity',
            'limitations': 'No robot IK, swept gripper collision check, dynamic loading, friction uncertainty or physical execution. '
                           'Sliding/torsion LP bounds approximate the coupled simulator cone.',
            'input_point_count': len(points), 'normal_point_count': len(p),
            'reliable_patch_point_count': len(eligible), 'candidate_budget': max_candidates,
            'evaluated_pair_count': len(pairs), 'feasible_pair_count': len(feasible),
            'selected': selected, 'ranked_candidates': feasible,
            'analysis_time_ms': (time.perf_counter()-start)*1000}


def cone_lines(selected, mu, length=.025):
    """Wireframe contact cones pointing inward, suitable for plots and HTML."""
    lines = []
    for index, (point, normal) in enumerate(zip(selected['contacts_m'], selected['inward_normals'])):
        p, n = np.array(point), np.array(normal)
        helper = np.eye(3)[np.argmin(abs(n))]
        t1 = np.cross(n, helper); t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        ring = [p+length*(n+mu*(np.cos(t)*t1+np.sin(t)*t2))
                for t in np.linspace(0, 2*np.pi, 17)]
        for k in range(16):
            lines.append({'a': p.tolist(), 'b': ring[k].tolist(), 'contact': index})
            lines.append({'a': ring[k].tolist(), 'b': ring[k+1].tolist(), 'contact': index})
    return lines


def save_analysis(capture, analysis, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    best = analysis['selected']
    if best:
        analysis['cone_lines'] = cone_lines(best, analysis['assumed_sliding_friction'])
    (directory/'grasp_analysis.json').write_text(json.dumps(analysis, indent=2, allow_nan=False))
    fig = plt.figure(figsize=(12, 6), layout='constrained')
    ax = fig.add_subplot(121, projection='3d')
    points = capture.points
    ax.scatter(*points[::2].T, color='#899aa5', s=2, alpha=.35, depthshade=False)
    center = np.array(analysis['com_proxy_m'])
    ax.scatter(*center, color='black', marker='x', s=45, label='COM proxy')
    if best:
        contacts = np.array(best['contacts_m']); grip = np.array(best['center_m'])
        for i, color in enumerate(('#c49400', '#008bd1')):
            ax.scatter(*contacts[i], color=color, s=75, label=f'Contact {i+1}', depthshade=False)
        for line in analysis['cone_lines']:
            a, b = np.array(line['a']), np.array(line['b'])
            ax.plot(*np.array([a, b]).T, color=['#b28b00', '#008bd1'][line['contact']], lw=.65, alpha=.8)
        ax.plot(*contacts.T, color='#7435bd', lw=2, label='Pinch line')
        approach = np.array(best['approach_direction'])
        back = contacts-.05*approach
        ax.plot(*np.vstack([contacts[0], back[0], back[1], contacts[1]]).T,
                color='#485b69', lw=2, label='Idealized jaws')
        ax.scatter(*grip, color='#7435bd', marker='*', s=110, label='Grasp center', depthshade=False)
        approach = np.array(best['approach_direction'])
        pre = grip-.07*approach
        ax.quiver(*pre, *(.05*approach), color='#238252', arrow_length_ratio=.2, linewidth=2, label='Approach')
    ax.set_xlabel('World x (m)'); ax.set_ylabel('World y (m)'); ax.set_zlabel('World z (m)')
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=24, azim=-50)
    ax.legend(fontsize=8, loc='upper left')
    ax.set_title('Cloud contacts and inward friction cones')
    ax2 = fig.add_subplot(122)
    ranked = analysis['ranked_candidates'][:8]
    if ranked:
        values = [c['required_normal_force_N'] for c in ranked]
        labels = [f'Candidate {c["candidate_id"]}' for c in ranked]
        ax2.barh(labels, values, color=['#7435bd']+['#a5b5c0']*(len(values)-1))
        ax2.invert_yaxis(); ax2.set_xlabel('Worst-case required normal force (N/contact)')
        ax2.set_title(f'Best {len(ranked)} load-feasible sampled pairs')
        info = (f'Best grasp center: {np.round(best["center_m"], 4)} m\n'
                f'Opening: {best["width_m"]*1000:.1f} mm\n'
                f'Required force: {best["required_normal_force_N"]:.2f} N/contact\n'
                f'Friction angular margin: {best["angular_margin_deg"]:.1f}°')
        ax2.text(.02, -.24, info, transform=ax2.transAxes, va='top', fontsize=10)
    else:
        ax2.axis('off'); ax2.text(.1, .6, 'No feasible grasp under the given\nfriction, force, opening and clearance limits.', fontsize=12)
    fig.suptitle(f'Best of {analysis["evaluated_pair_count"]} cloud-based pairs · μ={analysis["assumed_sliding_friction"]} · mass={analysis["assumed_mass_kg"]} kg', fontsize=13)
    fig.text(.5, -.05, 'Quasi-static geometry/load screening only. Robot reachability and execution are not checked.', ha='center', fontsize=10)
    fig.savefig(directory/'grasp_preview.png', dpi=160, bbox_inches='tight', pad_inches=.2)
    plt.close(fig)
