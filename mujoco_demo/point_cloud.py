"""Independent RGB-D reconstruction of the demo cylinder.

python -m mujoco_demo.point_cloud             # save capture, open HTML viewer
python -m mujoco_demo.point_cloud --no-gui    # save without opening a browser

Only rendered depth, segmentation and camera calibration generate the points.
Known cylinder geometry is used separately for evaluation. Optional grasp
screening uses only observed points/normals and stated mass/friction assumptions;
its result is never sent to robot motion planning or control.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
import json
from pathlib import Path
import time
import webbrowser

import mujoco
import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parent / 'assets'
DEFAULT_OUTPUT = Path.cwd() / 'outputs' / 'point_cloud'


@dataclass
class Capture:
    rgb: np.ndarray
    depth: np.ndarray
    segmentation: np.ndarray
    mask: np.ndarray
    intrinsics: np.ndarray
    world_from_camera: np.ndarray
    points: np.ndarray
    colors: np.ndarray
    raw_points: np.ndarray
    pixels: np.ndarray
    metadata: dict


def camera_calibration(camera, width: int, height: int):
    """Read the actual mono OpenGL frustum, including its principal offset.

    Pixel indices address centers: the optical center of a centered even-sized
    image is ((width-1)/2, (height-1)/2). Returned camera axes are right/down/forward.
    """
    if camera.orthographic:
        raise ValueError('Point-cloud reconstruction currently requires a perspective camera')
    span_y = float(camera.frustum_top - camera.frustum_bottom)
    near = float(camera.frustum_near)
    if width <= 0 or height <= 0 or span_y <= 0 or near <= 0:
        raise ValueError('Invalid image dimensions or camera frustum')
    # Classic MuJoCo rendering matches horizontal frustum span to viewport aspect.
    span_x = span_y * width / height
    left = float(camera.frustum_center) - span_x / 2
    K = np.array([[near * width / span_x, 0, -left * width / span_x - .5],
                  [0, near * height / span_y, float(camera.frustum_top) * height / span_y - .5],
                  [0, 0, 1.]])
    forward = np.asarray(camera.forward, dtype=float).copy()
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, camera.up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([right, -up, forward])
    transform[:3, 3] = camera.pos
    return K, transform


def unproject(depth, mask, intrinsics, world_from_camera, *, max_depth=5.):
    """Unproject selected finite positive metric z-depths into world coordinates."""
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError('Depth and mask must have matching H x W shapes')
    if max_depth <= 0 or not np.isfinite(max_depth):
        raise ValueError('max_depth must be finite and positive')
    K = np.asarray(intrinsics, dtype=float)
    T = np.asarray(world_from_camera, dtype=float)
    if K.shape != (3, 3) or T.shape != (4, 4) or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError('Invalid camera calibration')
    valid = mask & np.isfinite(depth) & (depth > 0) & (depth < max_depth)
    v, u = np.nonzero(valid)
    z = depth[v, u].astype(np.float64)
    camera_points = np.column_stack([(u - K[0, 2]) * z / K[0, 0],
                                     (v - K[1, 2]) * z / K[1, 1], z])
    world_points = camera_points @ T[:3, :3].T + T[:3, 3]
    return world_points, np.column_stack([u, v])


def voxel_downsample(points, colors, voxel_size=.001):
    """Average positions/colors per world-frame voxel; zero disables downsampling."""
    if not np.isfinite(voxel_size) or voxel_size < 0:
        raise ValueError('voxel_size must be finite and nonnegative')
    if voxel_size == 0 or len(points) == 0:
        return points.copy(), colors.copy()
    cells = np.floor(points / voxel_size).astype(np.int64)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    mean_points = np.zeros((len(counts), 3))
    mean_colors = np.zeros((len(counts), 3))
    np.add.at(mean_points, inverse, points)
    np.add.at(mean_colors, inverse, colors)
    mean_points /= counts[:, None]
    mean_colors /= counts[:, None]
    return mean_points, np.rint(mean_colors).clip(0, 255).astype(np.uint8)


def cylinder_surface_errors(points, center, rotation, radius, half_length):
    """Evaluation only: absolute signed distance to a known capped cylinder."""
    local = (points - center) @ rotation
    radial = np.linalg.norm(local[:, :2], axis=1) - radius
    axial = abs(local[:, 2]) - half_length
    d = np.column_stack([radial, axial])
    signed = np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(np.max(d, axis=1), 0)
    return abs(signed)


class PointCloudCamera:
    """Read-only observer of a caller-supplied model/data pair.

    Owns only renderer resources. Does not step dynamics, call controllers,
    change qpos/qvel/ctrl, or change model contact/visualization settings.
    """
    def __init__(self, model, *, camera='demo_cam', geom='cup_geom', width=640, height=480, camera_name=None):
        self.model = model
        self.camera_name = camera_name or (camera if isinstance(camera, str) else 'virtual_scan')
        self.geom_name = geom
        self.camera_id = (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
                          if isinstance(camera, str) else camera)
        self.geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
        if isinstance(self.camera_id, int) and self.camera_id < 0:
            raise ValueError(f'Unknown camera: {camera}')
        if self.geom_id < 0:
            raise ValueError(f'Unknown geometry: {geom}')
        if width <= 0 or height <= 0:
            raise ValueError('Image dimensions must be positive')
        if width > model.vis.global_.offwidth or height > model.vis.global_.offheight:
            raise ValueError('Resolution exceeds the scene offscreen framebuffer; use at most '
                             f'{model.vis.global_.offwidth} x {model.vis.global_.offheight}')
        self.renderer = mujoco.Renderer(model, width=width, height=height)
        self.width, self.height = width, height
        self.option = mujoco.MjvOption()
        self.option.geomgroup[5] = 0  # exclude the nonphysical target-pose overlay
        self.option.sitegroup[:] = 0  # hide tool/COM debug markers, not physical geometry

    def capture(self, data, *, voxel_size=.001, max_depth=5.):
        start = time.perf_counter()
        renderer = self.renderer
        renderer.disable_depth_rendering()
        renderer.disable_segmentation_rendering()
        renderer.update_scene(data, camera=self.camera_id, scene_option=self.option)
        gl_camera = mujoco.mjv_averageCamera(renderer.scene.camera[0], renderer.scene.camera[1])
        K, T = camera_calibration(gl_camera, self.width, self.height)
        try:
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            depth = renderer.render().copy()  # metric forward-axis depth, NOT ray range
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render().copy()
        finally:
            renderer.disable_depth_rendering()
            renderer.disable_segmentation_rendering()
        rendered = time.perf_counter()
        # IDs are only meaningful together with their object type.
        mask = ((segmentation[..., 0] == self.geom_id) &
                (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
        mask &= np.isfinite(depth) & (depth > float(gl_camera.frustum_near))
        mask &= depth < min(max_depth, float(gl_camera.frustum_far))
        points_raw, pixels = unproject(depth, mask, K, T, max_depth=max_depth)
        if len(points_raw) == 0:
            raise RuntimeError(f'{self.geom_name} has no visible pixels in {self.camera_name}; '
                               'choose a camera that sees the object or increase --max-depth')
        colors_raw = rgb[pixels[:, 1], pixels[:, 0]]
        points, colors = voxel_downsample(points_raw, colors_raw, voxel_size)
        reconstructed = time.perf_counter()
        metadata = {
            'camera': self.camera_name, 'geometry': self.geom_name,
            'width': self.width, 'height': self.height,
            'simulation_time_s': float(data.time), 'mujoco_version': mujoco.__version__,
            'coordinate_frame': 'world', 'length_unit': 'meter',
            'camera_axes': 'x right, y down, z forward',
            'depth_definition': 'positive camera-z depth, not Euclidean ray distance',
            'pixel_convention': 'integer indices are pixel centers; centered cx=(width-1)/2',
            'segmentation_source': 'MuJoCo geometry ID/type (simulator ground truth)',
            'observation': 'single-view visible surface only; no shape completion or cylinder fitting',
            'used_by_grasp_analysis': False, 'used_by_planner_or_controller': False,
            'raw_point_count': len(points_raw), 'point_count': len(points),
            'voxel_size_m': float(voxel_size), 'max_depth_m': float(max_depth),
            'camera_intrinsics': K.tolist(), 'world_from_camera_cv': T.tolist(),
            'bounds_min_m': points.min(axis=0).tolist(), 'bounds_max_m': points.max(axis=0).tolist(),
            'timing_ms': {'render_rgb_depth_segmentation': (rendered-start)*1000,
                          'reconstruction_filtering_downsample': (reconstructed-rendered)*1000,
                          'capture_total_excluding_context_creation_and_output': (reconstructed-start)*1000},
        }
        # Ground truth is deliberately kept out of unprojection/downsampling.
        if self.model.geom_type[self.geom_id] == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            errors = cylinder_surface_errors(
                points_raw, data.geom_xpos[self.geom_id], data.geom_xmat[self.geom_id].reshape(3, 3),
                *self.model.geom_size[self.geom_id, :2])
            metadata['evaluation_only'] = {
                'reference': 'known analytic cylinder surface (not input to reconstruction)',
                'raw_surface_error_mean_m': float(errors.mean()),
                'raw_surface_error_p95_m': float(np.percentile(errors, 95)),
                'raw_surface_error_max_m': float(errors.max()),
                'note': 'Rendered cylinder tessellation and finite depth precision affect this error. '
                        'Partial-cloud centroid is not an estimate of cylinder center or mass center.',
            }
        return Capture(rgb, depth, segmentation, mask, K, T, points, colors,
                       points_raw, pixels, metadata)

    def close(self):
        self.renderer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_ply(path, points, colors):
    """Portable ASCII PLY, world coordinates in meters, RGB colors."""
    with Path(path).open('w') as stream:
        stream.write('ply\nformat ascii 1.0\ncomment world coordinates in meters\n')
        stream.write(f'element vertex {len(points)}\n')
        stream.write('property float x\nproperty float y\nproperty float z\n')
        stream.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(points, colors):
            stream.write(f'{p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {int(c[0])} {int(c[1])} {int(c[2])}\n')


def make_preview(capture, output):
    """Static inspection figure; interactive rotation is provided by the HTML viewer."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    c = capture
    fig = plt.figure(figsize=(11, 6.5), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.05])
    ax = fig.add_subplot(grid[0, 0])
    ax.imshow(c.rgb); ax.contour(c.mask, levels=[.5], colors=['cyan'], linewidths=.7)
    ax.set_title('RGB camera / cylinder mask outline'); ax.axis('off')
    ax = fig.add_subplot(grid[1, 0])
    y, x = np.nonzero(c.mask)
    x0, x1 = max(0, x.min()-8), min(c.depth.shape[1], x.max()+9)
    y0, y1 = max(0, y.min()-8), min(c.depth.shape[0], y.max()+9)
    depth = np.where(c.mask[y0:y1, x0:x1], c.depth[y0:y1, x0:x1], np.nan)
    im = ax.imshow(depth, cmap='viridis')
    fig.colorbar(im, ax=ax, label='Camera-z depth (m)', shrink=.8)
    ax.set_title('Visible cylinder depth (zoomed)'); ax.axis('off')
    ax = fig.add_subplot(grid[:, 1], projection='3d')
    p = c.points
    ax.scatter(*p.T, c=c.colors/255., s=5, depthshade=False)
    center = (p.min(axis=0)+p.max(axis=0))/2
    half = max(np.ptp(p, axis=0).max()*.65, .02)
    ax.set_xlim(center[0]-half, center[0]+half)
    ax.set_ylim(center[1]-half, center[1]+half)
    ax.set_zlim(center[2]-half, center[2]+half)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=25, azim=-55)
    ax.set_xlabel('World x (m)'); ax.set_ylabel('World y (m)'); ax.set_zlabel('World z (m)')
    ax.set_title(f'{len(p):,} reconstructed points\n{c.metadata.get("view_count", 1)} depth view(s)')
    fig.suptitle('Cylinder point cloud — independent of robot execution', fontsize=13)
    fig.savefig(output, dpi=160, bbox_inches="tight", pad_inches=.2)
    plt.close(fig)


def save_capture(capture, directory, grasp_analysis=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    c = capture
    Image.fromarray(c.rgb).save(directory/'rgb.png')
    Image.fromarray((c.mask*255).astype(np.uint8)).save(directory/'cylinder_mask.png')
    np.save(directory/'depth_m.npy', c.depth)
    np.savez_compressed(directory/'capture.npz', rgb=c.rgb, depth_m=c.depth,
                        segmentation=c.segmentation, cylinder_mask=c.mask,
                        intrinsics=c.intrinsics, world_from_camera_cv=c.world_from_camera,
                        points_world_raw=c.raw_points, source_pixels_uv=c.pixels,
                        points_world=c.points, colors_rgb=c.colors)
    write_ply(directory/'cylinder_world.ply', c.points, c.colors)
    (directory/'metadata.json').write_text(json.dumps(c.metadata, indent=2))
    make_preview(c, directory/'preview.png')
    payload = {'points': c.points.round(7).tolist(), 'colors': c.colors.tolist(),
               'metadata': c.metadata, 'grasp_analysis': grasp_analysis,
               'rgb': 'data:image/png;base64,'+base64.b64encode((directory/'rgb.png').read_bytes()).decode(),
               'mask': 'data:image/png;base64,'+base64.b64encode((directory/'cylinder_mask.png').read_bytes()).decode()}
    template = (ASSETS/'point_cloud_viewer.html').read_text()
    # Data are numeric arrays and fixed-schema strings, not executable scene input.
    encoded = json.dumps(payload).replace('<', '\\u003c')
    (directory/'point_cloud.html').write_text(template.replace('__CAPTURE_JSON__', encoded))
    return directory/'point_cloud.html'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--no-gui', action='store_true', help='Save capture without opening the HTML viewer')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--camera', default='demo_cam')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--voxel-size', type=float, default=.001, help='World voxel size in meters; 0 disables it')
    parser.add_argument('--grasp-analysis', action='store_true', help='Fuse extra views and visualize the best friction-cone grasp candidate')
    parser.add_argument('--friction', type=float, default=.8, help='Assumed pad/object sliding coefficient for grasp analysis')
    parser.add_argument('--mass', type=float, default=.15, help='Assumed object mass in kg')
    parser.add_argument('--max-normal-force', type=float, default=8., help='Normal-force budget per contact, N')
    parser.add_argument('--max-width', type=float, default=.10, help='Maximum contact separation, m')
    parser.add_argument('--table-height', type=float, default=.70, help='Known table surface elevation, m')
    parser.add_argument('--max-depth', type=float, default=5., help='Maximum valid camera depth in meters')
    args = parser.parse_args()
    model = mujoco.MjModel.from_xml_path(str(ASSETS/'scene_pr2.xml'))
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, 'home')
    if key < 0:
        parser.error('The scene has no home keyframe')
    mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    try:
        with PointCloudCamera(model, camera=args.camera, width=args.width, height=args.height) as camera:
            capture = camera.capture(data, voxel_size=args.voxel_size, max_depth=args.max_depth)
        analysis = None
        if args.grasp_analysis:
            from .point_cloud_grasp import fuse_scan_views, analyze_cloud, save_analysis
            capture = fuse_scan_views(model, data, capture, width=args.width, height=args.height,
                                      voxel_size=args.voxel_size, max_depth=args.max_depth)
            analysis = analyze_cloud(capture.points, mass=args.mass, mu=args.friction,
                                     max_normal_force=args.max_normal_force,
                                     max_width=args.max_width, table_height=args.table_height)
            save_analysis(capture, analysis, args.out_dir)
            capture.metadata['used_by_grasp_analysis'] = True
            capture.metadata['grasp_analysis_scope'] = 'point-cloud demo only; no robot execution'
        viewer = save_capture(capture, args.out_dir, analysis)
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f'Point-cloud capture failed: {error}\n')
    print(f'Cylinder cloud: {capture.metadata.get("fused_input_point_count", len(capture.raw_points))} visible pixels across {capture.metadata.get("view_count", 1)} view(s) -> {len(capture.points)} points')
    print(f'World-coordinate PLY: {args.out_dir / "cylinder_world.ply"}')
    print(f'Interactive viewer: {viewer}')
    if analysis is not None:
        if analysis['selected'] is None:
            print('No load-feasible grasp candidate under the supplied assumptions. See grasp_analysis.json.')
        else:
            best = analysis['selected']
            print(f'Best sampled grasp center: {np.round(best["center_m"], 4)} m')
            print(f'Worst-case required force: {best["required_normal_force_N"]:.3f} N/contact')
            print(f'Grasp visualization: {args.out_dir / "grasp_preview.png"}')
    print('Segmentation is simulator ground truth; robot grasp execution, planning and control are unchanged.')
    if not args.no_gui and not webbrowser.open(viewer.resolve().as_uri()):
        print('Browser did not open automatically; open point_cloud.html from the output directory.')


if __name__ == '__main__':
    main()
