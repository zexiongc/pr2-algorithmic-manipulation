"""Headless regressions for the physical manipulation pipeline.

Run: .venv/bin/python -m unittest discover -s tests -v
"""
import unittest
import numpy as np
from mujoco_demo.demo import load_sim, run
from mujoco_demo.controller import ArmController
from mujoco_demo.grasp import analyze, cone_force
from mujoco_demo.planning import Planner, PlanningError
from mujoco_demo.trajectory import Trajectory


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.mj, self.model, self.data = load_sim()
        self.controller = ArmController(self.model, self.data)
        self.planner = Planner(self.model, self.data, self.controller)

    def test_initial_clearance_and_original_collision(self):
        self.assertAlmostEqual(self.model.opt.timestep, .001)
        q = self.controller.arm_q()
        self.assertTrue(self.planner.valid(q))
        q[1] = .5
        self.assertFalse(self.planner.valid(q))
        with self.assertRaises(PlanningError):
            self.planner.joint_path(self.controller.arm_q(), q)

    def test_home_dynamics_settle_without_pose_resets(self):
        for _ in range(1500):
            self.controller.step()
        self.assertLess(np.max(abs(self.data.qvel)), .005)
        self.assertLess(np.max(abs(self.controller.goal-self.controller.arm_q())), .001)
        self.assertNotIn(self.mj.mjtEq.mjEQ_WELD, self.model.eq_type)

    def test_cone_force_scales_with_friction_and_mass(self):
        com = np.zeros(3)
        contacts = np.array([[.03, 0, 0], [-.03, 0, 0]])
        normals = np.array([[-1., 0, 0], [1., 0, 0]])
        force = cone_force(com, contacts, normals, .15, .8)
        self.assertAlmostEqual(force, .15*9.81/(2*.8), places=5)
        self.assertAlmostEqual(cone_force(com, contacts, normals, .15, .4), 2*force, places=5)
        self.assertFalse(np.isfinite(cone_force(com, contacts, normals, .15, 0)))
        self.assertTrue(analyze(np.array([.48, .02, .73])))

    def test_bidirectional_rrt_routes_around_blocked_joint_connection(self):
        # A blocked region in configuration space forces the real RRT branch.
        planner=Planner.__new__(Planner)
        planner.limits=np.array([[-1.,1.],[-1.,1.]])
        planner.rng=np.random.default_rng(7)
        planner.valid=lambda q: bool(np.all(abs(q)<=1) and np.linalg.norm(q)>.3)
        start,goal=np.array([-.8,0.]),np.array([.8,0.])
        self.assertFalse(planner.edge(start,goal))
        path=planner.joint_path(start,goal)
        self.assertEqual(planner.last_path_method,'bidirectional_rrt')
        np.testing.assert_allclose(path[0],start)
        np.testing.assert_allclose(path[-1],goal)
        self.assertTrue(all(planner.edge(a,b) for a,b in zip(path[:-1],path[1:])))

    def test_clear_move_still_uses_bidirectional_rrt(self):
        start=self.controller.arm_q();goal=start.copy();goal[0]+=.05
        path=self.planner.joint_path(start,goal)
        self.assertEqual(self.planner.last_path_method,'bidirectional_rrt')
        self.assertGreaterEqual(self.planner.last_rrt_iterations,1)
        self.assertTrue(all(self.planner.edge(a,b) for a,b in zip(path[:-1],path[1:])))
        self.assertFalse(hasattr(self.planner,'cartesian'))
        self.assertFalse(hasattr(self.planner,'connect_poses'))

    def test_smooth_trajectory_endpoint_velocities(self):
        start = self.controller.arm_q()
        end = start.copy(); end[0] += .05
        trajectory = Trajectory([start, end], 2., self.planner)
        np.testing.assert_allclose(trajectory.sample(0)[0], start)
        np.testing.assert_allclose(trajectory.sample(trajectory.duration)[0], end)
        np.testing.assert_allclose(trajectory.sample(0)[1], 0, atol=1e-12)
        np.testing.assert_allclose(trajectory.sample(trajectory.duration)[1], 0, atol=1e-12)


class PhysicalExecutionTests(unittest.TestCase):
    def test_pick_reorient_place_from_contacts(self):
        result = run(gui=False, online=False)
        self.assertTrue(result['success'])
        self.assertEqual(result['motion_planner'],'bidirectional_rrt_all_stages')
        plans=result['motion_plans']
        self.assertEqual([p['connection'] for p in plans if not p['connection'].startswith('preplace_visual_correction_')],['home_to_pregrasp','pregrasp_to_grasp',
            'grasp_to_lift','lift_to_preplace','preplace_to_place','place_to_retreat'])
        self.assertTrue(all(p['method']=='bidirectional_rrt' for p in plans))
        self.assertTrue(next(p for p in plans if p['connection']=='lift_to_preplace')['carried_object_collision_check'])
        self.assertLess(result['xy_error_m'], .02)
        self.assertLess(result['tilt_deg'], 8)
        self.assertLess(result['cup_speed_m_s'], .01)
        samples = result['samples']
        carry = [s for s in samples if s['phase'] == '6. lift, relocate and reorient']
        self.assertGreater(len(carry), 100)
        self.assertGreater(min(min(s['forces']) for s in carry), .5)
        self.assertGreater(max(s['cup_pos'][2] for s in carry), .9)
        pause = [s for s in samples if s['phase'] == '4. pregrasp pause']
        self.assertGreater(pause[-1]['time']-pause[0]['time'], 1.9)
        self.assertLess(max(s['arm_error'] for s in pause), .005)
        settled = [s for s in samples if s['phase'] == 'settled result']
        self.assertLess(max(s['cup_speed'] for s in settled[-20:]), .005)


if __name__ == '__main__':
    unittest.main()
