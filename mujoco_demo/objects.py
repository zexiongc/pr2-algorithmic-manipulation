"""Reproducible, grasp-sized convex objects with stable end faces.

The generator owns scene construction. Perception and grasp scoring receive
RGB-D points and mass/friction priors. Physics and model-based collision checking
use the generated scene geometry.
Names cup/cup_geom remain internal identifiers for backwards compatibility.
"""
import copy
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull

ASSETS = Path(__file__).resolve().parent / 'assets'
FAMILIES = ('cuboid', 'tapered_box', 'hexagonal_prism', 'elliptic_prism')


@dataclass
class ObjectSpec:
    kind: str
    seed: int
    half_extents: np.ndarray
    mass: float
    color: np.ndarray
    vertices: np.ndarray | None = None

    def metadata(self):
        return {'family': self.kind, 'seed': self.seed,
                'dimensions_m': (2*self.half_extents).tolist(), 'mass_kg': self.mass,
                'rgba': self.color.tolist(), 'source': 'procedural convex library',
                'task': 'relocate and align the long axis upright on a flat end face',
                'vertices_local_m': None if self.vertices is None else self.vertices.tolist()}


def sample_object(kind='random', seed=None):
    seed = int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else int(seed)
    rng = np.random.default_rng(seed)
    if kind == 'random':
        kind = str(rng.choice(FAMILIES))
    if kind not in (*FAMILIES, 'cylinder'):
        raise ValueError(f'Unknown object {kind!r}; choose random, cylinder, or {FAMILIES}')
    if kind == 'cylinder':
        return ObjectSpec(kind, seed, np.array([.03,.03,.04]), .15, np.array([.78,.12,.10,1.]))
    # These bounds match PR2 jaw opening, pad height and reachable table area.
    half = rng.uniform([.028,.029,.040], [.031,.032,.046])
    mass = float(rng.uniform(.13,.16))
    color = np.r_[rng.uniform(.12,.85,3),1.]
    vertices = None
    if kind != 'cuboid':
        if kind == 'tapered_box':
            ring = np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*half[:2]
            # Mild taper preserves broad, nearly antipodal finger surfaces.
            taper = float(rng.uniform(.84,.94))
            vertices = np.vstack([np.c_[ring,np.full(4,-half[2])],
                                  np.c_[ring*taper,np.full(4,half[2])]])
        else:
            n = 6 if kind == 'hexagonal_prism' else 24
            a = (np.arange(n)+(0 if n==6 else .5))*2*np.pi/n
            ring = np.c_[np.cos(a),np.sin(a)]
            ring /= np.max(abs(ring),axis=0)
            ring *= half[:2]
            vertices = np.vstack([np.c_[ring,np.full(n,-half[2])],
                                  np.c_[ring,np.full(n,half[2])]])
    return ObjectSpec(kind, seed, half, mass, color, vertices)


def write_scene(spec, path, target_xy=(.36,.32), target_yaw=90.):
    """Write an isolated, absolute-path scene shared by physics and RGB-D worker."""
    root = ET.parse(ASSETS/'scene_pr2.xml').getroot()
    include = root.find('include')
    robot = ET.parse(ASSETS/'pr2_robot.xml').getroot()
    robot.find('compiler').set('meshdir', str(ASSETS/'third_party/pr2_mjcf/meshes'))
    index = list(root).index(include)
    root.remove(include)
    for child in robot:
        root.insert(index, child); index += 1
    # Multiple asset/worldbody sections are valid MJCF and retain include order.
    body = root.find("./worldbody/body[@name='cup']")
    geom = body.find('geom')
    geom.set('mass', str(spec.mass))
    root.find("./asset/material[@name='cup_mat']").set('rgba', ' '.join(map(str,spec.color)))
    if spec.kind == 'cuboid':
        geom.set('type','box'); geom.set('size',' '.join(map(str,spec.half_extents)))
    elif spec.vertices is not None:
        hull = ConvexHull(spec.vertices)
        faces=hull.simplices.copy()
        triangles=spec.vertices[faces]
        normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        flip=np.sum(normals*hull.equations[:,:3],axis=1)<0
        faces[flip]=faces[flip][:,[0,2,1]]
        asset = ET.SubElement(root,'asset')
        ET.SubElement(asset,'mesh',name='generated_object_mesh',
                      vertex=' '.join(map(str,spec.vertices.ravel())),
                      face=' '.join(map(str,faces.ravel())))
        geom.set('type','mesh'); geom.set('mesh','generated_object_mesh'); geom.attrib.pop('size',None)
    # Noncolliding translucent goal geometry makes the target orientation visible.
    ghost=copy.deepcopy(geom)
    ghost.set('name','object_goal'); ghost.set('pos',f'{target_xy[0]} {target_xy[1]} {.70+spec.half_extents[2]}')
    angle=np.deg2rad(target_yaw)/2
    ghost.set('quat',f'{np.cos(angle)} 0 0 {np.sin(angle)}')
    ghost.set('contype','0'); ghost.set('conaffinity','0'); ghost.set('group','5')
    ghost.attrib.pop('material',None); ghost.set('rgba','.12 .8 .8 .18')
    root.findall('worldbody')[-1].append(ghost)
    root.find("./worldbody/geom[@name='place_marker']").set('pos',f'{target_xy[0]} {target_xy[1]} .703')
    initial = np.array([.48,.02,.70+spec.half_extents[1]+.001])
    body.set('pos',' '.join(map(str,initial)))
    key = root.find('./keyframe/key')
    qpos = np.fromstring(key.get('qpos'),sep=' ')
    qpos[-7:-4] = initial
    key.set('qpos',' '.join(map(str,qpos)))
    root.set('model',f'pr2_{spec.kind}_{spec.seed}')
    Path(path).write_text(ET.tostring(root,encoding='unicode'))
    return str(path)
