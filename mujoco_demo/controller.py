"""Inverse-dynamics MPC arm tracking and contact-feedback gripper force control."""
from __future__ import annotations
import mujoco
import numpy as np
from .ik import ARM_JOINTS
from .mpc import JointMPC

class ArmController:
    def __init__(self, model, data):
        self.model, self.data = model, data
        jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
        aid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n)
        self.arm_qadr = np.array([model.jnt_qposadr[jid(n)] for n in ARM_JOINTS])
        self.arm_dadr = np.array([model.jnt_dofadr[jid(n)] for n in ARM_JOINTS])
        self.arm_act = np.array([aid('act_' + n.removesuffix('_joint')) for n in ARM_JOINTS])
        self.finger_joints = [jid(f'l_gripper_{s}_finger_joint') for s in ('l', 'r')]
        self.finger_qadr = model.jnt_qposadr[self.finger_joints]
        self.finger_dadr = model.jnt_dofadr[self.finger_joints]
        self.finger_act = [aid('act_l_gripper_' + s) for s in ('l', 'r')]
        self.tip_act = [aid('act_l_gripper_' + s + '_tip') for s in ('l', 'r')]
        self.pad_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'pad_' + s) for s in ('l', 'r')]
        self.cup_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'cup_geom')
        self.cup_body = model.geom_bodyid[self.cup_geom]
        self.ee_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'ee_site')
        self.dt = model.opt.timestep
        self.goal = self.arm_q()
        self.velocity = np.zeros(7)
        limits=np.array([model.jnt_range[jid(name)] if model.jnt_limited[jid(name)] else [-np.inf,np.inf]
                         for name in ARM_JOINTS])
        self.mpc=JointMPC(limits[:,0],limits[:,1])
        self.reference=None;self.reference_time=0.
        self._next_mpc=0.;self._acceleration=np.zeros(7)
        self._disturbance=np.zeros(7);self._previous_velocity=None;self._previous_solve_time=None
        self._mass_full=np.zeros((model.nv,model.nv))
        try:
            mujoco.mj_fullM(model,data,self._mass_full);self._new_mass_api=True
        except TypeError:
            mujoco.mj_fullM(model,self._mass_full,data.qM);self._new_mass_api=False
        self.opening = .45
        self.force_target = None
        self.filtered_forces = np.zeros(2)
        self.force_integral = np.zeros(2)

    def arm_q(self):
        return self.data.qpos[self.arm_qadr].copy()

    def ee_pose(self):
        return self.data.site_xpos[self.ee_site].copy(), self.data.site_xmat[self.ee_site].reshape(3, 3).copy()

    def cup_pose(self):
        return self.data.xpos[self.cup_body].copy(), self.data.xquat[self.cup_body].copy()

    def contact_forces(self):
        forces = np.zeros(2)
        for i, contact in enumerate(self.data.contact):
            if self.cup_geom not in contact.geom:
                continue
            for side, pad in enumerate(self.pad_ids):
                if pad in contact.geom:
                    wrench = np.zeros(6)
                    mujoco.mj_contactForce(self.model, self.data, i, wrench)
                    forces[side] += max(0., wrench[0])
        return forces

    def open_gripper(self):
        self.force_target = None
        self.opening = .45
        self.force_integral[:] = 0

    def grasp(self, normal_force):
        self.force_target = float(normal_force)
        self.force_integral[:] = 0

    def track(self,trajectory,t):
        if self.reference is not trajectory:self._next_mpc=0.
        self.reference=trajectory;self.reference_time=t
        self.goal,self.velocity=trajectory.sample(t)

    def set_hold(self,goal=None):
        if self.reference is not None or np.any(self.velocity):self._next_mpc=0.
        self.reference=None
        if goal is not None:self.goal=np.array(goal).copy()
        self.velocity[:]=0

    def update(self):
        m,d=self.model,self.data
        if self._new_mass_api:mujoco.mj_fullM(m,d,self._mass_full)
        else:mujoco.mj_fullM(m,self._mass_full,d.qM)
        mass=self._mass_full[np.ix_(self.arm_dadr,self.arm_dadr)]
        bias=d.qfrc_bias[self.arm_dadr]-d.qfrc_passive[self.arm_dadr]
        velocity=d.qvel[self.arm_dadr]
        if d.time+1e-10>=self._next_mpc:
            if self._previous_velocity is not None:
                elapsed=d.time-self._previous_solve_time
                if elapsed>1e-6:
                    residual=(velocity-self._previous_velocity)/elapsed-self._acceleration
                    self._disturbance=np.clip(self._disturbance+.05*residual,-30.,30.)
            self._previous_velocity=velocity.copy();self._previous_solve_time=float(d.time)
            times=self.mpc.times
            if self.reference is None:
                qr=self.goal+times[:,None]*self.velocity
                vr=np.tile(self.velocity,(self.mpc.N,1))
            else:
                preview=[self.reference.sample(self.reference_time+t) for t in times]
                qr=np.array([r[0] for r in preview]);vr=np.array([r[1] for r in preview])
            # Decision variables are net accelerations. The disturbance estimate
            # compensates steady external load in both the QP and torque mapping.
            effective_bias=bias-mass@self._disturbance
            self._acceleration=self.mpc.solve(self.arm_q(),velocity,qr,vr,mass,effective_bias)
            self._next_mpc=d.time+self.mpc.dt
        torque=mass@(self._acceleration-self._disturbance)+bias
        d.ctrl[self.arm_act]=np.clip(torque,-150,150)
        self.filtered_forces += .04 * (self.contact_forces() - self.filtered_forces)
        q, v = d.qpos[self.finger_qadr], d.qvel[self.finger_dadr]
        if self.force_target is None:
            finger_torque = 12 * (self.opening - q) - .5 * v
        else:
            error = self.force_target - self.filtered_forces
            self.force_integral = np.clip(self.force_integral + error*self.dt, -3, 3)
            # Lever arm converts target pad normal force to closing joint torque.
            # Positive joint rotation opens a jaw; negative torque closes it.
            finger_torque = -.09 * (self.force_target + .35*error + .25*self.force_integral) - .15*v
        d.ctrl[self.finger_act] = np.clip(finger_torque, -2, 2)
        d.ctrl[self.tip_act] = 0  # tip joints follow their mechanical couplings

    def step(self):
        self.update()
        mujoco.mj_step(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
