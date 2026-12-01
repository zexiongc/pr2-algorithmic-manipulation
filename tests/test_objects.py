"""Random scene reproducibility and cloud-only geometry estimates."""
import tempfile
import xml.etree.ElementTree as ET
import unittest
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from mujoco_demo.objects import FAMILIES, sample_object, write_scene
from mujoco_demo.online_perception import object_pose_from_cloud, convex_support_center


class ObjectLibraryTests(unittest.TestCase):
    def test_seed_reproduces_geometry_and_all_families_compile(self):
        with tempfile.TemporaryDirectory() as directory:
            for family in FAMILIES:
                a,b = sample_object(family,5),sample_object(family,5)
                self.assertEqual(a.metadata(),b.metadata())
                path = write_scene(a,Path(directory)/f'{family}.xml')
                if a.vertices is not None:
                    mesh=ET.parse(path).find("./asset/mesh[@name='generated_object_mesh']")
                    vertices=np.fromstring(mesh.get('vertex'),sep=' ').reshape(-1,3)
                    faces=np.fromstring(mesh.get('face'),sep=' ',dtype=int).reshape(-1,3)
                    t=vertices[faces]
                    normals=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
                    # Every face must point away from this convex interior point.
                    self.assertTrue(np.all(np.sum(normals*(t.mean(1)-vertices.mean(0)),axis=1)>0))
                m = mujoco.MjModel.from_xml_path(path)
                d = mujoco.MjData(m)
                mujoco.mj_resetDataKeyframe(m,d,0); mujoco.mj_forward(m,d)
                geom = mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'cup_geom')
                self.assertAlmostEqual(m.body_mass[m.geom_bodyid[geom]],a.mass,places=6)
                self.assertTrue(np.isfinite(d.qpos).all())
                ghost=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,"object_goal")
                self.assertEqual(m.geom_group[ghost],5)
                self.assertEqual(m.geom_contype[ghost],0)
                self.assertEqual(m.geom_conaffinity[ghost],0)
                # Two independently loaded scenes must match: servo and observer.
                observer = mujoco.MjModel.from_xml_path(path)
                np.testing.assert_array_equal(m.geom_type,observer.geom_type)
                np.testing.assert_array_equal(m.geom_size,observer.geom_size)
                self.assertFalse(any(c.dist<-.0001 for c in d.contact))

    def test_random_sampler_has_variety_and_rejects_unknown_shapes(self):
        kinds={sample_object('random',s).kind for s in range(30)}
        self.assertEqual(kinds,set(FAMILIES))
        self.assertFalse(np.array_equal(sample_object('cuboid',1).half_extents,
                                       sample_object('cuboid',2).half_extents))
        with self.assertRaises(ValueError):sample_object('unknown',1)

    def test_box_frame_from_surface_points_not_simulator_pose(self):
        # Densely sample the six visible/occluded faces of a non-cylinder.
        grid=np.linspace(-1,1,25)
        u,v=np.meshgrid(grid,grid)
        faces=[]
        for fixed in range(3):
            other=[i for i in range(3) if i!=fixed]
            for sign in (-1,1):
                p=np.empty((u.size,3)); p[:,fixed]=sign
                p[:,other[0]]=u.ravel();p[:,other[1]]=v.ravel();faces.append(p)
        local=np.vstack(faces)*[.03,.031,.045]
        R=Rotation.from_euler('x',np.pi/2+.02).as_matrix()
        center=np.array([.48,.02,.731])
        estimated,frame,half=object_pose_from_cloud(local@R.T+center)
        np.testing.assert_allclose(estimated,center,atol=.0002)
        self.assertGreater(frame[:,2]@R[:,2],.999)
        self.assertAlmostEqual(half,.045,places=3)

    def test_live_cap_normals_remove_rotation_bias_in_encoder_icp_prior(self):
        u,v=np.meshgrid(np.linspace(-1,1,30),np.linspace(-1,1,30))
        # End faces plus two side faces, representing partial multi-view data.
        points=[]
        for axis in (0,2):
            other=[i for i in range(3) if i!=axis]
            for sign in (-1,1):
                face=np.empty((u.size,3));face[:,axis]=sign
                face[:,other[0]]=u.ravel();face[:,other[1]]=v.ravel();points.append(face)
        points=np.vstack(points)*[.03,.031,.045]
        true=Rotation.from_euler('xyz',[.15,.1,1.2]).as_matrix()
        observed=points@true.T+[.36,.32,.95]
        biased=Rotation.from_rotvec([.1,.08,0]).as_matrix()@true
        _,estimated,_=object_pose_from_cloud(observed,biased)
        self.assertGreater(estimated[:,2]@true[:,2],.9999)

    def test_visible_support_planes_recover_center_after_release_drop(self):
        u,v=np.meshgrid(np.linspace(-1,1,30),np.linspace(-1,1,30))
        all_faces=[];visible=[]
        for axis in range(3):
            other=[i for i in range(3) if i!=axis]
            for sign in (-1,1):
                face=np.empty((u.size,3));face[:,axis]=sign
                face[:,other[0]]=u.ravel();face[:,other[1]]=v.ravel()
                face*=np.array([.03,.031,.045]);all_faces.append(face)
                if sign==1:visible.append(face)
        reference=np.vstack(all_faces)
        R=Rotation.from_euler('xyz',[.04,-.02,1.4]).as_matrix()
        actual=np.array([.36,.32,.745])
        observed=np.vstack(visible)@R.T+actual
        estimated=convex_support_center(reference,observed,R,actual+[.015,-.010,.025])
        np.testing.assert_allclose(estimated,actual,atol=.0006)

    def test_single_visible_cap_keeps_outward_normal_and_center_height(self):
        u,v=np.meshgrid(np.linspace(-.025,.025,30),np.linspace(-.025,.025,30))
        cap=np.c_[u.ravel(),v.ravel(),np.full(u.size,.045)]
        reference=np.vstack([cap,cap-[0,0,.09]])
        actual=np.array([.36,.32,.745])
        R=Rotation.from_euler('xyz',[.03,.07,1.4]).as_matrix()
        prior=actual+R@np.array([.003,-.002,.025])
        observed=cap@R.T+actual+np.random.default_rng(11).normal(0,5e-6,cap.shape)
        estimated=convex_support_center(reference,observed,R,prior)
        error=R.T@(estimated-actual)
        self.assertAlmostEqual(error[2],0.,delta=.0002)
        np.testing.assert_allclose(error[:2],[.003,-.002],atol=.0002)

    def test_target_overlay_does_not_enter_rgbd_images(self):
        from mujoco_demo.point_cloud import PointCloudCamera
        with tempfile.TemporaryDirectory() as directory:
            path=write_scene(sample_object('cuboid',5),Path(directory)/'scene.xml')
            m=mujoco.MjModel.from_xml_path(path);d=mujoco.MjData(m)
            mujoco.mj_resetDataKeyframe(m,d,0);mujoco.mj_forward(m,d)
            ghost=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,'object_goal')
            with PointCloudCamera(m,width=320,height=240) as observer:
                a=observer.capture(d)
                m.geom_rgba[ghost]=[1.,0.,0.,1.]
                b=observer.capture(d)
                np.testing.assert_array_equal(a.rgb,b.rgb)
                np.testing.assert_array_equal(a.depth,b.depth)
                observer.option.geomgroup[5]=1
                visible=observer.capture(d)
                self.assertFalse(np.array_equal(b.rgb,visible.rgb))


if __name__=='__main__':unittest.main()
