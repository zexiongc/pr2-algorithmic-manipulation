"""Noise, slip, observability, timestamps and controller-policy regressions."""
import unittest
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from mujoco_demo.pose_filter import AttachmentPoseFilter,transform
from mujoco_demo.demo import Simulation
from mujoco_demo.online_perception import Observation

COV=np.diag([.001**2]*3+[np.deg2rad(.5)**2]*3)
REL=transform(np.array([.03,0.,-.09]),Rotation.from_euler('x',.2).as_matrix())


def hand(t):
    return transform(np.array([.4+.04*np.sin(t),.2+.02*np.cos(t),1.+.005*t]),
                     Rotation.from_euler('zy',[.2*t,.1*np.sin(t)]).as_matrix())


def observe(filter,t,relative=REL,rng=None,mode='held'):
    H=hand(t);T=H@relative;p=T[:3,3].copy();R=T[:3,:3].copy()
    if rng is not None:
        p+=rng.normal(0,.001,3)
        R=Rotation.from_rotvec(rng.normal(0,np.deg2rad(.5),3)).as_matrix()@R
    return filter.observe(t,H,p,R,COV,mode=mode,forces=[6.,6.],jaws=[.1,.1]),T


class PoseFilterTests(unittest.TestCase):
    def test_filters_noise_without_flagging_stable_hand_motion(self):
        f=AttachmentPoseFilter();rng=np.random.default_rng(24);raw=[];filtered=[]
        for k in range(300):
            estimate,truth=observe(f,k*.05,rng=rng)
            if k>20:
                raw.append(np.array(estimate.diagnostics['raw_center_m'])-truth[:3,3])
                filtered.append(estimate.center-truth[:3,3])
            self.assertFalse(estimate.diagnostics['slip_suspected'])
            self.assertGreaterEqual(np.linalg.eigvalsh(f.P).min(),-1e-12)
            np.testing.assert_allclose(estimate.rotation.T@estimate.rotation,np.eye(3),atol=1e-10)
        self.assertLess(np.sqrt(np.mean(np.array(filtered)**2)),.8*np.sqrt(np.mean(np.array(raw)**2)))

    def test_persistent_translation_and_twist_are_detected_before_adaptation_hides_them(self):
        f=AttachmentPoseFilter()
        for k in range(20):observe(f,k*.05)
        slipped=REL.copy();slipped[:3,3]+=[.018,0.,0.]
        slipped[:3,:3]=Rotation.from_euler('z',15,degrees=True).as_matrix()@slipped[:3,:3]
        first,_=observe(f,1.,slipped)
        self.assertFalse(first.diagnostics['slip_suspected'])
        second,truth=observe(f,1.05,slipped)
        self.assertTrue(second.diagnostics['event_new'])
        self.assertTrue(second.diagnostics['slip_suspected'])
        self.assertLess(np.linalg.norm(second.center-truth[:3,3]),.002)
        third,_=observe(f,1.1,slipped)
        self.assertFalse(third.diagnostics['event_new'])
        self.assertGreater(third.diagnostics['anchor_nis'],third.diagnostics['nis_threshold'])

    def test_single_camera_outlier_is_rejected_without_slip_alert(self):
        f=AttachmentPoseFilter()
        for k in range(20):observe(f,k*.05)
        bad=REL.copy();bad[:3,3]+=[.05,0.,0.]
        estimate,truth=observe(f,1.,bad)
        self.assertFalse(estimate.diagnostics['measurement_used'])
        self.assertFalse(estimate.diagnostics['slip_suspected'])
        good,truth=observe(f,1.05)
        self.assertFalse(good.diagnostics['slip_suspected'])
        self.assertLess(np.linalg.norm(good.center-truth[:3,3]),.002)

    def test_cylinder_spin_is_unobservable_and_does_not_trigger_slip(self):
        f=AttachmentPoseFilter(yaw_observable=False,symmetry_order=0)
        for k in range(20):observe(f,k*.05)
        spun=REL.copy();spun[:3,:3]=REL[:3,:3]@Rotation.from_euler('z',60,degrees=True).as_matrix()
        for k in range(20,30):
            estimate,_=observe(f,k*.05,spun)
            self.assertFalse(estimate.diagnostics['slip_suspected'])
            self.assertEqual(estimate.diagnostics['dof'],5)
        axis=f.R[:,2]
        self.assertGreater(axis@f.P[3:,3:]@axis,1.)

    def test_random_unobservable_spin_does_not_corrupt_noisy_axis_estimate(self):
        f=AttachmentPoseFilter(yaw_observable=False,symmetry_order=0)
        rng=np.random.default_rng(7);axis_errors=[]
        for k in range(150):
            t=k*.05;H=hand(t)
            noisy=Rotation.from_rotvec(rng.normal(0,np.deg2rad(.5),3)).as_matrix()@REL[:3,:3]
            noisy=noisy@Rotation.from_euler('z',rng.uniform(-np.pi,np.pi)).as_matrix()
            estimate=f.observe(t,H,(H@REL)[:3,3],H[:3,:3]@noisy,COV)
            predicted_axis=H[:3,:3].T@estimate.rotation[:,2]
            axis_errors.append(np.rad2deg(np.arccos(np.clip(predicted_axis@REL[:3,2],-1,1))))
            self.assertFalse(estimate.diagnostics['slip_suspected'])
        self.assertLess(np.mean(axis_errors[20:]),.5)

    def test_slow_slip_is_detected_even_when_pose_filter_tracks_it(self):
        f=AttachmentPoseFilter()
        for k in range(20):observe(f,k*.05)
        event=False
        for k in range(20,50):
            slipped=REL.copy();slipped[:3,3]+=[.0004*(k-19),0.,0.]
            estimate,_=observe(f,k*.05,slipped)
            event|=estimate.diagnostics['slip_suspected']
        self.assertTrue(event)

    def test_cylinder_translation_is_detectable_despite_unobservable_spin(self):
        f=AttachmentPoseFilter(yaw_observable=False,symmetry_order=0)
        for k in range(20):observe(f,k*.05)
        slipped=REL.copy();slipped[:3,3]+=[.02,0.,0.]
        slipped[:3,:3]=REL[:3,:3]@Rotation.from_euler('z',60,degrees=True).as_matrix()
        observe(f,1.,slipped);estimate,truth=observe(f,1.05,slipped)
        self.assertTrue(estimate.diagnostics['slip_suspected'])
        self.assertLess(np.linalg.norm(estimate.center-truth[:3,3]),.001)
        axis=f.R[:,2];self.assertGreater(axis@f.P[3:,3:]@axis,1.)

    def test_timestamps_drops_and_duplicate_frames_do_not_fake_slip(self):
        f=AttachmentPoseFilter()
        with self.assertRaisesRegex(ValueError,'no initial observation'):f.predict_to(0.)
        for t in (0.,.1,.2):observe(f,t)
        before=f.P.copy();f.predict_to(.8)
        self.assertGreater(np.trace(f.P),np.trace(before))
        estimate,truth=observe(f,1.)
        self.assertFalse(estimate.diagnostics['slip_suspected'])
        current_p,current_R=f.world_pose(hand(1.4))
        expected=hand(1.4)@REL
        np.testing.assert_allclose(current_p,expected[:3,3],atol=1e-9)
        duplicate,_=observe(f,1.)
        self.assertEqual(duplicate.diagnostics['status'],'duplicate')
        with self.assertRaisesRegex(ValueError,'Out-of-order'):observe(f,.5)

    def test_release_disables_no_slip_assumption_and_regrasp_reinitializes(self):
        f=AttachmentPoseFilter()
        for k in range(20):observe(f,k*.05)
        fallen=REL.copy();fallen[:3,3]+=[0.,0.,-.2]
        released,_=observe(f,1.,fallen,mode='released')
        self.assertFalse(released.diagnostics['slip_suspected'])
        self.assertEqual(released.diagnostics['method'],'inactive')
        new,_=observe(f,1.1,fallen)
        self.assertEqual(new.diagnostics['status'],'initializing')

    def test_consistent_rotation_across_symmetry_seam_still_confirms_change(self):
        f=AttachmentPoseFilter()
        for k in range(20):observe(f,k*.05)
        a=REL.copy();a[:3,:3]=REL[:3,:3]@Rotation.from_euler('z',89.9,degrees=True).as_matrix()
        b=REL.copy();b[:3,:3]=REL[:3,:3]@Rotation.from_euler('z',90.1,degrees=True).as_matrix()
        observe(f,1.,a);estimate,_=observe(f,1.05,b)
        self.assertTrue(estimate.diagnostics['slip_suspected'])
        self.assertTrue(estimate.diagnostics['event_new'])

    def test_half_turn_symmetry_does_not_create_false_rotation_event(self):
        f=AttachmentPoseFilter()
        for k in range(20):observe(f,k*.05)
        equivalent=REL.copy();equivalent[:3,:3]=REL[:3,:3]@Rotation.from_euler('z',180,degrees=True).as_matrix()
        for k in range(20,24):
            estimate,_=observe(f,k*.05,equivalent)
            self.assertFalse(estimate.diagnostics['slip_suspected'])


class SlipPolicyTests(unittest.TestCase):
    def test_prediction_timestamp_does_not_masquerade_as_fresh_vision(self):
        sim=Simulation(gui=False,online=False)
        frame=Observation(1,0,0.,0.,'held',np.zeros(3),np.eye(3),.04,None,
            {'selected':None},np.eye(4),None,1.,
            estimation={'method':'relative_pose_error_state_ekf','last_measurement_time_s':-10.})
        sim.perception=SimpleNamespace(latest=lambda:frame,epoch=0,submit=lambda *args:None,close=lambda:None)
        try:
            with self.assertRaisesRegex(RuntimeError,'Timed out'):sim.wait_observation(timeout=.02)
            self.assertGreater(sim.data.time,0.)
        finally:sim.close()

    def test_latched_alert_survives_skipped_transition_is_logged_once_and_strict_mode_stops(self):
        sim=Simulation(gui=False,online=False);sim.require_grasp=True
        diagnostics={'event_new':False,'event_id':1,'slip_suspected':True,
            'translation_change_m':.015,'observable_rotation_change_deg':12.,'anchor_nis':50.,'nis_threshold':16.8}
        frame=Observation(1,1,0.,0.,'held',np.zeros(3),np.eye(3),.04,None,
            {'selected':None,'required_normal_force_N':1.},np.eye(4),None,1.,estimation=diagnostics)
        sim.perception=SimpleNamespace(latest=lambda:frame,close=lambda:None)
        try:
            sim.consume_perception();sim.consume_perception()
            self.assertEqual(len(sim.slip_events),1)
            sim.stop_on_slip=True;frame.sequence=2
            with self.assertRaisesRegex(RuntimeError,'Suspected slip'):sim.consume_perception()
        finally:sim.close()
