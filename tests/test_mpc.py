"""MPC preview, constraints and physical tracking regressions."""
import unittest
import numpy as np
from mujoco_demo.mpc import JointMPC,MPCError
from mujoco_demo.demo import load_sim
from mujoco_demo.controller import ArmController


class MPCOptimizationTests(unittest.TestCase):
    def test_torque_bounds_are_enforced_inside_prediction(self):
        mpc=JointMPC(np.array([-1.]),np.array([1.]),torque_limit=.4)
        action=mpc.solve(np.array([0.]),np.array([0.]),np.full((20,1),.2),
                         np.zeros((20,1)),np.array([[2.]]),np.array([.1]))
        self.assertGreater(action[0],0)
        self.assertLessEqual(np.max(abs(mpc.last_prediction['torque'])),.401)

    def test_future_reference_changes_action_with_same_current_state(self):
        hold=JointMPC(np.array([-1.]),np.array([1.]))
        moving=JointMPC(np.array([-1.]),np.array([1.]))
        zero=np.zeros((20,1));t=moving.times
        s=np.clip((t-.05)/.15,0,1)
        future=(.05*s**3)[:,None];velocity=(s*s)[:,None]
        self.assertEqual(future[0,0],zero[0,0])
        a=hold.solve(np.zeros(1),np.zeros(1),zero,zero,np.eye(1),np.zeros(1))
        b=moving.solve(np.zeros(1),np.zeros(1),future,velocity,np.eye(1),np.zeros(1))
        self.assertGreater(abs(b[0]-a[0]),.01)

    def test_joint_boundary_requires_predictive_braking(self):
        mpc=JointMPC(np.array([-1.]),np.array([1.]))
        a=mpc.solve(np.array([.999]),np.array([.1]),np.ones((20,1)),
                    np.zeros((20,1)),np.eye(1),np.zeros(1))
        self.assertLess(a[0],0)
        self.assertLessEqual(np.max(mpc.last_prediction['q']),1.0002)

    def test_infeasible_motion_stops_without_pd_fallback(self):
        mpc=JointMPC(np.array([0.]),np.array([.001]))
        with self.assertRaises(MPCError):
            mpc.solve(np.zeros(1),np.ones(1),np.zeros((20,1)),
                      np.zeros((20,1)),np.eye(1),np.zeros(1))

    def test_tiny_rrt_edges_are_timed_with_feasible_acceleration(self):
        from mujoco_demo.trajectory import Trajectory
        epsilon=.0001
        class CornerPlanner:
            def valid(self,q):
                x,y=q
                return bool((abs(y)<1e-10 and 0<=x<=epsilon) or
                            (abs(x-epsilon)<1e-10 and 0<=y<=epsilon))
            def edge(self,a,b):
                return all(self.valid((1-t)*a+t*b) for t in np.linspace(0,1,20))
        trajectory=Trajectory([[0.,0.],[epsilon,0.],[epsilon,epsilon]],.001,CornerPlanner())
        self.assertFalse(trajectory.smooth)
        time=np.linspace(0,trajectory.duration,1500)
        velocity=np.array([trajectory.sample(t)[1] for t in time])
        acceleration=np.gradient(velocity,time,axis=0)
        self.assertLessEqual(abs(velocity).max(),.4001)
        self.assertLessEqual(abs(acceleration).max(),.651)


class MPCPhysicsTests(unittest.TestCase):
    def test_sinusoidal_reference_tracking_with_preview(self):
        _,model,data=load_sim();controller=ArmController(model,data)
        initial=controller.arm_q()
        class Reference:
            def sample(self,t):
                q=initial.copy();v=np.zeros(7)
                q[0]+=.05*np.sin(np.pi*t);v[0]=.05*np.pi*np.cos(np.pi*t)
                return q,v
        reference=Reference();errors=[]
        for _ in range(3000):
            controller.track(reference,data.time);controller.step()
            if data.time>.5:errors.append(controller.arm_q()-reference.sample(data.time)[0])
        rms=float(np.sqrt(np.mean(np.array(errors)**2)))
        self.assertLess(rms,.003)
        self.assertLess(np.max(np.abs(errors)),.015)
        self.assertGreater(controller.mpc.solve_count,250)
        self.assertFalse(hasattr(controller,'kp'))
        self.assertFalse(hasattr(controller,'kd'))

    def test_camera_pause_freezes_preview_and_restores_it(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from mujoco_demo.demo import Simulation
        from mujoco_demo.online_perception import Observation
        sim=Simulation(gui=False,online=False)
        initial=sim.ctrl.arm_q()
        class MovingReference:
            def sample(self,t):
                q=initial.copy();v=np.zeros(7);q[0]+=.1*t;v[0]=.1
                return q,v
        reference=MovingReference();sim.ctrl.track(reference,0.)
        stale=Observation(1,0,-10.,0.,'search',np.zeros(3),np.eye(3),.04,
                          None,{'selected':None},np.eye(4),None,1.)
        sim.perception=SimpleNamespace(latest=lambda:stale,epoch=0,
            submit=lambda *args:None,close=lambda:None)
        try:
            with patch.object(sim.ctrl.mpc,'solve',wraps=sim.ctrl.mpc.solve) as solve:
                with self.assertRaisesRegex(RuntimeError,'Timed out'):
                    sim.wait_observation(timeout=.03)
                self.assertGreater(solve.call_count,0)
                for call in solve.call_args_list:
                    np.testing.assert_allclose(call.args[2],np.tile(initial,(20,1)))
                    np.testing.assert_allclose(call.args[3],0.)
            self.assertIs(sim.ctrl.reference,reference)
            self.assertAlmostEqual(sim.ctrl.velocity[0],.1)
        finally:sim.close()

    def test_disturbance_estimate_removes_static_load_offset(self):
        _,model,data=load_sim();controller=ArmController(model,data)
        goal=controller.arm_q();data.qfrc_applied[controller.arm_dadr[-1]]=.5
        for _ in range(2000):controller.step()
        self.assertLess(np.max(abs(controller.arm_q()-goal)),.001)
        self.assertLessEqual(np.max(abs(data.ctrl[controller.arm_act])),150.)
