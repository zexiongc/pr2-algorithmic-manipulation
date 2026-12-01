"""Endpoint IK and collision-checked bidirectional RRT in joint space."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .ik import ARM_JOINTS, solve_ik, mat_to_quat

class PlanningError(RuntimeError):
    pass

class Planner:
    def __init__(self, model, data, controller):
        self.model = model
        self.data = mujoco.MjData(model)
        self.data.qpos[:] = data.qpos
        self.qadr = controller.arm_qadr
        self.site = controller.ee_site
        self.cup_body, self.cup_geom = controller.cup_body, controller.cup_geom
        self.pad_ids = set(controller.pad_ids)
        self.cup_adr = model.jnt_qposadr[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'cup_free')]
        self.table = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'table')
        self.robot = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'base_footprint')
        self.rng = np.random.default_rng(7)
        self.jids = [mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,n) for n in ARM_JOINTS]
        self.limits = np.array([model.jnt_range[j] if model.jnt_limited[j] else [-2*np.pi,2*np.pi] for j in self.jids])
        self.attachment = None

    def sync(self, data):
        self.data.qpos[:] = data.qpos
        self.data.qvel[:] = 0

    def set_q(self, q):
        self.data.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, self.data)
        if self.attachment is not None:
            offset, relative_R = self.attachment
            R = self.data.site_xmat[self.site].reshape(3,3)
            self.data.qpos[self.cup_adr:self.cup_adr+3] = self.data.site_xpos[self.site] + R@offset
            self.data.qpos[self.cup_adr+3:self.cup_adr+7] = mat_to_quat(R@relative_R)
            mujoco.mj_forward(self.model, self.data)

    def valid(self, q, margin=.001):
        self.invalid_reason="joint limits"
        if np.any(q<self.limits[:,0]-1e-8) or np.any(q>self.limits[:,1]+1e-8): return False
        self.set_q(q)
        for c in self.data.contact:
            bodies = self.model.geom_bodyid[c.geom]
            robot = [self.model.body_rootid[b] == self.robot for b in bodies]
            # Allow intended finger/cup contact. Table support contact is allowed
            # for the cup, but robot/table penetration is never allowed.
            if any(robot) and self.table in bodies and c.dist < margin:
                self.invalid_reason=f"robot/table contact clearance {c.dist:.5f} m"; return False
            if any(robot) and self.cup_geom in c.geom:
                other = next(g for g in c.geom if g != self.cup_geom)
                if other not in self.pad_ids and c.dist < 0:
                    self.invalid_reason=f"object intersects {mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,other)} ({c.dist:.5f} m)"; return False
            if self.attachment is not None and self.cup_geom in c.geom and self.table in bodies and c.dist < -.001: return False
        # Contact generation alone misses positive clearance; query distance.
        table_geoms = np.flatnonzero(self.model.geom_bodyid == self.table)
        for a in range(self.model.ngeom):
            if self.model.body_rootid[self.model.geom_bodyid[a]] != self.robot: continue
            if not (self.model.geom_contype[a] or self.model.geom_conaffinity[a]): continue
            for b in table_geoms:
                distance=mujoco.mj_geomDistance(self.model,self.data,a,b,margin,None)
                if distance < margin:
                    self.invalid_reason=f"{mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,a)}/table clearance {distance:.5f} m"; return False
        return True

    def edge(self, a, b):
        return all(self.valid(a+(b-a)*t) for t in np.linspace(0,1,max(2,int(np.max(abs(b-a))/.025)+2)))

    def ik(self, pos, R, seed, attempts=24):
        saved = self.data.qpos.copy()
        best = None
        for k in range(attempts):
            self.data.qpos[:] = saved
            q = seed if k==0 else seed+self.rng.normal(0,.5 if k<12 else 1.2,7)
            self.data.qpos[self.qadr] = np.clip(q,self.limits[:,0],self.limits[:,1])
            ok,q = solve_ik(self.model,self.data,np.array(pos),mat_to_quat(R),max_iters=180,tol_pos=.0006,tol_rot=.008,damping=.025)
            for i,j in enumerate(self.jids):
                if not self.model.jnt_limited[j]:
                    q[i]=seed[i]+np.arctan2(np.sin(q[i]-seed[i]),np.cos(q[i]-seed[i]))
            self.set_q(q)
            error = np.linalg.norm(self.data.site_xpos[self.site]-pos)
            rotation_error = np.linalg.norm(Rotation.from_matrix(R@self.data.site_xmat[self.site].reshape(3,3).T).as_rotvec())
            if ok and error<.001 and rotation_error<.015 and self.valid(q):
                best=q.copy();break
        self.data.qpos[:] = saved
        mujoco.mj_forward(self.model,self.data)
        if best is None: raise PlanningError(f'No collision-free IK at {np.round(pos,3)}')
        return best

    def joint_path(self, start, goal):
        if not self.valid(start) or not self.valid(goal): raise PlanningError('Path endpoint collides with table')
        trees = [([start.copy()],[-1]),([goal.copy()],[-1])]
        for iteration in range(1800):
            flip=iteration%2
            nodes,parents=trees[flip]; other,oparents=trees[1-flip]
            sample=other[0] if self.rng.random()<.25 else self.rng.uniform(self.limits[:,0],self.limits[:,1])
            near=int(np.argmin([np.linalg.norm(n-sample) for n in nodes])); delta=sample-nodes[near]
            q=nodes[near]+delta*min(1,.3/(np.linalg.norm(delta)+1e-12))
            if not self.edge(nodes[near],q):continue
            nodes.append(q);parents.append(near)
            j=int(np.argmin([np.linalg.norm(n-q) for n in other]))
            if not self.edge(q,other[j]):continue
            def trace(ns,ps,i):
                path=[]
                while i>=0:path.append(ns[i]);i=ps[i]
                return path[::-1]
            a=trace(nodes,parents,len(nodes)-1);b=trace(other,oparents,j)
            path=a+b[::-1] if flip==0 else b+a[::-1]
            # Shortcut only when the shortcut itself has passed collision checks.
            for _ in range(100):
                if len(path)<3:break
                i,j=sorted(self.rng.choice(len(path),2,replace=False))
                if j>i+1 and self.edge(path[i],path[j]):path=path[:i+1]+path[j:]
            self.last_path_method='bidirectional_rrt'
            self.last_rrt_iterations=iteration+1
            return path
        raise PlanningError('RRT could not find a collision-free arm path')

