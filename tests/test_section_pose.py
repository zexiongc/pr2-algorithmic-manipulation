"""Yaw observability and symmetry regression tests using surface points only."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from mujoco_demo.section_pose import section_reference,section_rotation
from mujoco_demo.demo import task_rotation_error


def side_cloud(rx,ry):
    angle,z=np.meshgrid(np.linspace(0,2*np.pi,120,endpoint=False),np.linspace(-.04,.04,30))
    return np.c_[rx*np.cos(angle.ravel()),ry*np.sin(angle.ravel()),z.ravel()]


class SectionPoseTests(unittest.TestCase):
    def test_partial_ellipse_yaw_corrects_biased_motion_prior(self):
        reference=side_cloud(.030,.032)
        model=section_reference(reference,np.eye(3))
        self.assertIsNotNone(model)
        actual=Rotation.from_euler('z',.25).as_matrix()
        # Occlusion removes a sector; points retain the rest of the side surface.
        observed=reference[~((reference[:,0]>0)&(reference[:,1]>.02))]@actual.T+[.36,.32,.94]
        observed+=np.random.default_rng(4).normal(0,2e-5,observed.shape)
        prior=Rotation.from_euler('z',.45).as_matrix()
        estimated=section_rotation(observed,prior,model)
        error=np.rad2deg(np.linalg.norm(Rotation.from_matrix(estimated@actual.T).as_rotvec()))
        self.assertLess(error,2.)

    def test_circle_does_not_claim_observable_yaw(self):
        self.assertIsNone(section_reference(side_cloud(.03,.03),np.eye(3)))

    def test_box_is_not_classified_as_ellipse(self):
        u,v=np.meshgrid(np.linspace(-1,1,25),np.linspace(-1,1,25));faces=[]
        for axis in (0,1):
            for sign in (-1,1):
                p=np.empty((u.size,3));p[:,axis]=sign
                other=[i for i in range(3) if i!=axis]
                p[:,other[0]]=u.ravel();p[:,other[1]]=v.ravel();faces.append(p)
        self.assertIsNone(section_reference(np.vstack(faces)*[.03,.032,.04],np.eye(3)))

    def test_orientation_error_checks_yaw_and_preserves_symmetry(self):
        R=lambda degrees:Rotation.from_euler('z',degrees,degrees=True).as_matrix()
        self.assertAlmostEqual(task_rotation_error(R(80),R(90),'elliptic_prism'),10.)
        self.assertAlmostEqual(task_rotation_error(R(270),R(90),'elliptic_prism'),0.)
        self.assertAlmostEqual(task_rotation_error(R(0),R(90),'cylinder'),0.)
