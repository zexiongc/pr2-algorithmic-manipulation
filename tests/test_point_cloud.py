"""Projection, segmentation, renderer integration and read-only observer checks.

MUJOCO_GL=egl .venv/bin/python -m unittest discover -s tests -v
"""
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np
from mujoco_demo.point_cloud import (
    ASSETS, PointCloudCamera, camera_calibration, cylinder_surface_errors,
    unproject, voxel_downsample, write_ply,
)


class ProjectionTests(unittest.TestCase):
    def test_pixel_centers_and_camera_axes(self):
        camera = mujoco.MjvGLCamera()
        camera.pos[:] = [.1, .2, 1.]
        camera.forward[:] = [0, 0, -1]
        camera.up[:] = [0, 1, 0]
        camera.frustum_near = 1
        camera.frustum_top = .5
        camera.frustum_bottom = -.5
        K, T = camera_calibration(camera, 4, 4)
        np.testing.assert_allclose(K, [[4, 0, 1.5], [0, 4, 1.5], [0, 0, 1]])
        np.testing.assert_allclose(T[:3, :3], np.diag([1, -1, -1]))
        points, pixels = unproject(np.ones((4, 4)), np.ones((4, 4), dtype=bool), K, T)
        np.testing.assert_allclose(points[0], [-.275, .575, 0], atol=1e-7)
        np.testing.assert_array_equal(pixels[0], [0, 0])

    def test_invalid_depth_and_nonidentity_world_transform(self):
        depth = np.array([[2., np.nan], [0., 10.]])
        T = np.eye(4)
        T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        T[:3, 3] = [1, 2, 3]
        K = np.array([[2., 0, .5], [0, 2., .5], [0, 0, 1.]])
        points, pixels = unproject(depth, np.ones_like(depth, dtype=bool), K, T, max_depth=5)
        np.testing.assert_allclose(points, [[1.5, 1.5, 5.]])
        np.testing.assert_array_equal(pixels, [[0, 0]])
        with self.assertRaises(ValueError):
            unproject(depth, np.ones_like(depth, dtype=bool), K, T, max_depth=-1)

    def test_voxel_mean_and_ply_round_trip(self):
        points = np.array([[.0001, 0, 0], [.0003, 0, 0], [.002, 0, 0]])
        colors = np.array([[10, 20, 30], [30, 40, 50], [100, 100, 100]], dtype=np.uint8)
        p, c = voxel_downsample(points, colors, .001)
        np.testing.assert_allclose(p, [[.0002, 0, 0], [.002, 0, 0]])
        np.testing.assert_array_equal(c, [[20, 30, 40], [100, 100, 100]])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'test.ply'
            write_ply(path, p, c)
            text = path.read_text()
            self.assertIn('element vertex 2\n', text)
            rows = np.loadtxt(text.split('end_header\n')[1].splitlines())
            np.testing.assert_allclose(rows[:, :3], p)
            np.testing.assert_allclose(rows[:, 3:], c)


class RenderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mujoco.MjModel.from_xml_path(str(ASSETS/'scene_pr2.xml'))
        cls.data = mujoco.MjData(cls.model)
        cls.camera = PointCloudCamera(cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.camera.close()

    def setUp(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)

    def test_reconstruction_matches_surface_and_preserves_physical_state(self):
        d, m = self.data, self.model
        state = {name: getattr(d, name).copy() for name in ['qpos', 'qvel', 'ctrl', 'qacc_warmstart', 'eq_active']}
        masks = (m.geom_contype.copy(), m.geom_conaffinity.copy())
        t = float(d.time)
        c = self.camera.capture(d)
        self.assertGreater(len(c.points), 100)
        self.assertTrue(np.isfinite(c.points).all())
        self.assertLess(c.metadata['evaluation_only']['raw_surface_error_p95_m'], .0005)
        self.assertTrue(np.all(c.segmentation[c.mask, 0] == self.camera.geom_id))
        self.assertTrue(np.all(c.segmentation[c.mask, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)))
        self.assertFalse(c.metadata['used_by_grasp_analysis'])
        for name, before in state.items():
            np.testing.assert_array_equal(getattr(d, name), before, err_msg=name)
        np.testing.assert_array_equal(m.geom_contype, masks[0])
        np.testing.assert_array_equal(m.geom_conaffinity, masks[1])
        self.assertEqual(d.time, t)

    def test_non_square_resolution_uses_correct_frustum(self):
        with PointCloudCamera(self.model, width=320, height=200) as camera:
            c = camera.capture(self.data, voxel_size=.002)
            self.assertGreater(len(c.points), 30)
            self.assertLess(c.metadata['evaluation_only']['raw_surface_error_p95_m'], .0006)
            self.assertEqual(c.rgb.shape, (200, 320, 3))

    def test_observer_tracks_changed_object_pose_without_shape_completion(self):
        m, d = self.model, self.data
        joint = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, 'cup_free')
        address = m.jnt_qposadr[joint]
        d.qpos[address:address+3] = [.52, .09, .9]
        # Different orientation from the lying home pose.
        d.qpos[address+3:address+7] = [np.cos(.35), np.sin(.35), 0, 0]
        mujoco.mj_forward(m, d)
        c = self.camera.capture(d)
        self.assertLess(c.metadata['evaluation_only']['raw_surface_error_p95_m'], .0006)
        self.assertGreater(c.points[:, 2].min(), .85)
        # The point set contains one point per visible depth pixel before voxel filtering.
        self.assertEqual(len(c.raw_points), int(c.mask.sum()))
        self.assertEqual(c.pixels.shape, (len(c.raw_points), 2))

    def test_fused_views_and_grasp_screening_are_read_only(self):
        from mujoco_demo.point_cloud_grasp import fuse_scan_views, analyze_cloud
        m, d = self.model, self.data
        before = {name: getattr(d, name).copy() for name in ['qpos', 'qvel', 'ctrl', 'eq_active']}
        camera_positions = m.cam_pos.copy()
        initial = self.camera.capture(d)
        fused = fuse_scan_views(m, d, initial, width=320, height=240)
        self.assertEqual(fused.metadata['view_count'], 3)
        self.assertGreater(len(fused.points), len(initial.points))
        self.assertEqual(len(fused.raw_points), len(fused.pixels))
        result = analyze_cloud(fused.points, max_candidates=20)
        self.assertIsNotNone(result['selected'])
        self.assertLess(np.linalg.norm(np.array(result['selected']['center_m'])-[.48, .02, .731]), .007)
        for name, value in before.items():
            np.testing.assert_array_equal(getattr(d, name), value)
        np.testing.assert_array_equal(m.cam_pos, camera_positions)

    def test_unknown_camera_fails_before_rendering(self):
        with self.assertRaisesRegex(ValueError, 'Unknown camera'):
            PointCloudCamera(self.model, camera='does_not_exist')


if __name__ == '__main__':
    unittest.main()
