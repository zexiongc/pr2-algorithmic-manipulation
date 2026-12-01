"""Online mailbox, vision registration, force coupling, freshness and full-stack tests."""
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from mujoco_demo.demo import Simulation, load_sim, run
from mujoco_demo.online_perception import (
    OnlinePerception, Observation, cylinder_pose_from_cloud, register_cloud, rigid_fit,
)


class OnlineGeometryTests(unittest.TestCase):
    def test_partial_cloud_registration_recovers_motion(self):
        rng = np.random.default_rng(4)
        source = rng.uniform(-.04, .04, (1200, 3))
        R = Rotation.from_euler('xyz', [.15, -.04, .08]).as_matrix()
        t = np.array([.02, -.03, .10])
        target = (source@R.T+t)[::2]+rng.normal(0, .00015, (600, 3))
        prior = np.eye(4); prior[:3,:3] = R; prior[:3,3] = t+[.001, -.001, .0005]
        fitted, residual = register_cloud(source, target, prior)
        self.assertLess(residual, .002)
        np.testing.assert_allclose(fitted[:3,3], t, atol=.0006)
        self.assertLess(np.linalg.norm(Rotation.from_matrix(fitted[:3,:3]@R.T).as_rotvec()), .02)
        exact = rigid_fit(source, source@R.T+t)
        np.testing.assert_allclose(exact[:3,:3], R, atol=1e-12)

    def test_nonoverlapping_cloud_is_rejected(self):
        rng = np.random.default_rng(2)
        source = rng.normal(0, .01, (100, 3))
        with self.assertRaises(ValueError):
            register_cloud(source, source+1, np.eye(4))

    def test_cylinder_axis_and_dimensions_come_from_points(self):
        angle, y = np.meshgrid(np.linspace(0, 2*np.pi, 64, endpoint=False), np.linspace(-.04,.04,32))
        points = np.column_stack([.48+.03*np.cos(angle.ravel()), .02+y.ravel(), .73+.03*np.sin(angle.ravel())])
        center, R, half_length = cylinder_pose_from_cloud(points)
        np.testing.assert_allclose(center, [.48,.02,.73], atol=1e-6)
        self.assertGreater(R[:,2]@np.array([0,-1,0]), .999)
        self.assertAlmostEqual(half_length, .04, places=4)


class OnlineSchedulingTests(unittest.TestCase):
    def test_latest_only_queue_copies_state_and_closes(self):
        gate = threading.Event()
        with patch.object(OnlinePerception, '_worker', lambda self: gate.wait(5)):
            worker = OnlinePerception('unused.xml')
        _, m, d = load_sim()
        try:
            for i in range(3):
                d.time = i
                worker.submit(d, np.eye(4))
            d.qpos[:] += .1
            job = worker._queue.get_nowait()
            self.assertEqual(job['time'], 2)
            self.assertEqual(worker.dropped_snapshots, 2)
            self.assertFalse(np.array_equal(job['qpos'], d.qpos))
            self.assertEqual(worker._queue.qsize(), 0)
        finally:
            gate.set(); worker.close()
        self.assertFalse(worker._thread.is_alive())

    def test_live_friction_updates_force_and_rejects_unsafe_load(self):
        sim = Simulation(gui=False, online=False)
        sim.require_grasp = True
        frame = Observation(1, 0, 0, 0, 'held', np.zeros(3), np.eye(3), .04,
                            None, {'required_normal_force_N':2.6}, np.eye(4), None, 1.)
        sim.perception = SimpleNamespace(latest=lambda:frame, close=lambda:None)
        sim.consume_perception()
        self.assertAlmostEqual(sim.ctrl.force_target, 6.5)
        frame = Observation(2, 0, 0, 0, 'held', np.zeros(3), np.eye(3), .04,
                            None, {'required_normal_force_N':4.}, np.eye(4), None, 1.)
        with self.assertRaisesRegex(RuntimeError, 'force margin'):
            sim.consume_perception()
        sim.close()

    def test_stale_observation_times_out_while_servo_keeps_stepping(self):
        sim = Simulation(gui=False, online=False)
        frame = Observation(1, 0, -10, 0, 'search', np.zeros(3), np.eye(3), .04,
                            None, {'selected':None}, np.eye(4), None, 1.)
        sim.perception = SimpleNamespace(latest=lambda:frame, epoch=0,
                                         submit=lambda *args:None, close=lambda:None)
        before = sim.data.time
        with self.assertRaisesRegex(RuntimeError, 'Timed out'):
            sim.wait_observation(timeout=.015)
        self.assertGreater(sim.data.time, before)
        self.assertTrue(np.isfinite(sim.data.qpos).all())
        sim.close()


class OnlineExecutionTests(unittest.TestCase):
    def test_cloud_grasp_drives_complete_physical_execution(self):
        # Fail the test if the online path ever silently uses analytic grasps.
        with patch('mujoco_demo.demo.analyze', side_effect=AssertionError('analytic fallback')):
            result = run(gui=False, online=True, object_kind="cylinder")
        self.assertTrue(result['success'])
        self.assertEqual(result['grasp_source'], 'online_point_cloud')
        frames = result['perception']['frames']
        valid = [f for f in frames if not f['error']]
        self.assertGreater(len(valid), 10)
        self.assertGreater(sum(f['mode']=='held' for f in valid), 5)
        self.assertTrue(any(f['mode']=='released' for f in valid))
        held=[f for f in valid if f['mode']=='held']
        self.assertTrue(all(f['estimation']['method']=='relative_pose_error_state_ekf' for f in held))
        self.assertTrue(all(not f['estimation']['yaw_observable'] for f in held))
        self.assertTrue(all(not (f['estimation'] or {}).get('slip_suspected',False)
                            for f in valid if f['mode']=='released'))
        self.assertLess(np.linalg.norm(np.array(result['perception']['final_visual_center_m'])-result['position']), .008)
        self.assertLess(result['xy_error_m'], .02)
        self.assertLess(result['tilt_deg'], 8)
        self.assertFalse(any(t.name=='rgbd-friction-worker' and t.is_alive() for t in threading.enumerate()))

    def test_reported_random_seed_meets_full_pose_target_with_birrt(self):
        with patch('mujoco_demo.demo.analyze',side_effect=AssertionError('analytic fallback')):
            result=run(gui=False,online=True,object_kind='random',seed=4179554139)
        self.assertTrue(result['success'])
        self.assertEqual(result['object']['family'],'elliptic_prism')
        self.assertLess(result['orientation_error_deg'],8)
        self.assertLess(result['xy_error_m'],.02)
        self.assertTrue(all(p['method']=='bidirectional_rrt' for p in result['motion_plans']))
        self.assertLess(result['endpoint_feedback'][-1]['orientation_error_deg'],3)
        self.assertTrue(result['slip_events'])
        event=result['slip_events'][0]
        self.assertGreater(event['anchor_nis'],event['nis_threshold'])
        def relative_at(t):
            sample=min(result['samples'],key=lambda s:abs(s['time']-t))
            hand_R=np.array(sample['ee_rotation']).reshape(3,3)
            object_R=Rotation.from_quat(sample['cup_quat'],scalar_first=True).as_matrix()
            p=hand_R.T@(np.array(sample['cup_pos'])-sample['ee_pos'])
            return p,hand_R.T@object_R
        p0,R0=relative_at(event['anchor_time_s'])
        p1,R1=relative_at(event['event_time_s'])
        angle=np.rad2deg(np.linalg.norm(Rotation.from_matrix(R1@R0.T).as_rotvec()))
        self.assertTrue(np.linalg.norm(p1-p0)>.006 or angle>6.)



if __name__ == '__main__':
    unittest.main()
