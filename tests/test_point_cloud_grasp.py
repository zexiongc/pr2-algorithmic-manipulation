"""Point-cloud-only contact geometry, friction and load-support tests."""
import unittest
import numpy as np

from mujoco_demo.point_cloud_grasp import analyze_cloud, estimate_normals, load_support


def cylinder_cloud():
    theta = np.linspace(0, 2*np.pi, 64, endpoint=False)
    axial = np.linspace(-.038, .038, 32)
    t, y = np.meshgrid(theta, axial)
    return np.column_stack([.48+.03*np.cos(t.ravel()), .02+y.ravel(),
                            .731+.03*np.sin(t.ravel())])


class CloudGraspTests(unittest.TestCase):
    def test_pca_side_normals_match_observed_cylinder(self):
        points = cylinder_cloud()
        center = np.array([.48, .02, .731])
        normals, curvature, planar = estimate_normals(points, center)
        radial = points-center; radial[:, 1] = 0
        radial /= np.linalg.norm(radial, axis=1)[:, None]
        interior = abs(points[:, 1]-.02) < .025
        self.assertGreater(np.percentile(np.sum(normals[interior]*radial[interior], axis=1), 5), .99)
        self.assertTrue(np.all(curvature >= 0))

    def test_load_support_matches_static_formula_and_mass_scaling(self):
        contacts = np.array([[-.03, 0, 0], [.03, 0, 0]])
        inward = np.array([[1., 0, 0], [-1., 0, 0]])
        force = load_support(contacts, inward, np.zeros(3), .15, .8, 8)
        self.assertAlmostEqual(force, .15*9.81/(2*.8), places=6)
        doubled = load_support(contacts, inward, np.zeros(3), .30, .8, 8)
        self.assertAlmostEqual(doubled, 2*force, places=6)
        self.assertIsNone(load_support(contacts, inward, np.zeros(3), .15, 0, 8))
        self.assertIsNone(load_support(contacts, inward, np.zeros(3), .15, .8, .1))

    def test_selected_contacts_pass_cones_and_remain_observed_points(self):
        points = cylinder_cloud()
        before = points.copy()
        result = analyze_cloud(points, max_candidates=20)
        best = result['selected']
        self.assertIsNotNone(best)
        self.assertLess(best['required_normal_force_N'], 1.3)
        self.assertGreater(best['angular_margin_deg'], 30)
        self.assertLess(np.linalg.norm(np.array(best['center_m'])-[.48,.02,.731]), .006)
        d = np.diff(best['contacts_m'], axis=0)[0]; d /= np.linalg.norm(d)
        n = np.array(best['inward_normals'])
        self.assertGreaterEqual(min(n[0]@d, n[1]@(-d)), np.cos(np.arctan(.8)))
        self.assertLessEqual(best['width_m'], .1)
        for contact in np.array(best['contacts_m']):
            self.assertLess(np.linalg.norm(points-contact, axis=1).min(), .002)
        np.testing.assert_allclose(np.array(best['gripper_rotation_world']).T@best['gripper_rotation_world'], np.eye(3), atol=1e-8)
        np.testing.assert_array_equal(points, before)

    def test_tiny_force_budget_returns_no_grasp(self):
        result = analyze_cloud(cylinder_cloud(), max_normal_force=.1, max_candidates=12)
        self.assertIsNone(result['selected'])
        self.assertEqual(result['status'], 'no_feasible_candidate')
        self.assertEqual(result['feasible_pair_count'], 0)

    def test_invalid_physical_assumptions_are_rejected(self):
        with self.assertRaises(ValueError):
            analyze_cloud(cylinder_cloud(), mu=-.1)
        with self.assertRaises(ValueError):
            analyze_cloud(cylinder_cloud(), mass=0)
        with self.assertRaises(ValueError):
            analyze_cloud(np.zeros((5, 3)))


if __name__ == '__main__':
    unittest.main()
