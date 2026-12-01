"""Finite-force friction-cone analysis for antipodal cylinder grasps.

A linear program balances gravity and moment with forces on an inscribed
16-sided cone, plus a bounded soft-contact torsional moment. It checks the
entire planned 90-degree reorientation, not just the initial lying pose.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.transform import Rotation

@dataclass
class Grasp:
    contacts: np.ndarray
    normals: np.ndarray
    center: np.ndarray
    rotation: np.ndarray
    normal_force: float
    required_force: float
    angle: float
    offset: float


def cone_force(com, contacts, normals, mass, mu, torsion=.02):
    columns, normal_rows = [], []
    for i, (p, n) in enumerate(zip(contacts, normals)):
        helper = np.eye(3)[np.argmin(abs(n))]
        t1 = np.cross(n, helper); t1 /= np.linalg.norm(t1)
        t2 = np.cross(n, t1)
        for angle in np.linspace(0, 2*np.pi, 16, endpoint=False):
            f = n + mu*(np.cos(angle)*t1 + np.sin(angle)*t2)
            for sign in [-1, 1]:
                columns.append(np.r_[f, np.cross(p-com, f)+sign*torsion*n])
                normal_rows.append([float(i == 0), float(i == 1)])
    A = np.array(columns).T
    normal_rows = np.array(normal_rows).T
    # Minimize the larger of the two required normal forces.
    result = linprog(np.r_[np.zeros(A.shape[1]), 1.],
        A_ub=np.c_[normal_rows, -np.ones(2)], b_ub=np.zeros(2),
        A_eq=np.c_[A, np.zeros(6)], b_eq=[0,0,mass*9.81,0,0,0],
        bounds=[(0,None)]*A.shape[1]+[(0,8)], method='highs')
    return float(result.x[-1]) if result.success else np.inf


def analyze(com, radius=.03, mass=.15, mu=.8):
    com = np.asarray(com)
    candidates = []
    for angle in [0., -10., 10.]:
        a = np.deg2rad(angle)
        radial = np.array([np.cos(a), 0, np.sin(a)])
        approach = np.cross(radial, [0,1,0]) * -1  # mostly downward
        R = np.column_stack([approach, radial, np.cross(approach, radial)])
        for offset in [0., -.018, .018]:
            center = com + [0,offset,0]
            contacts = np.array([center+radius*radial, center-radius*radial])
            normals = np.array([-radial, radial])
            required = 0.
            for theta in np.linspace(0, -np.pi/2, 9):
                Q = Rotation.from_euler('x', theta).as_matrix()
                required = max(required, cone_force(np.zeros(3), (contacts-com)@Q.T, normals@Q.T, mass, mu))
            candidates.append(Grasp(contacts, normals, center, R,
                max(6., 2.5*required), required, angle, offset))
    candidates.sort(key=lambda c: (c.required_force, abs(c.angle), abs(c.offset)))
    return [g for g in candidates if np.isfinite(g.required_force) and g.normal_force <= 8]
