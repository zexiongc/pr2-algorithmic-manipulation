"""Damped-least-squares IK for the PR2 left-arm EE site."""

from __future__ import annotations

import numpy as np
import mujoco


ARM_JOINTS = (
    "l_shoulder_pan_joint",
    "l_shoulder_lift_joint",
    "l_upper_arm_roll_joint",
    "l_elbow_flex_joint",
    "l_forearm_roll_joint",
    "l_wrist_flex_joint",
    "l_wrist_roll_joint",
)


def _joint_addrs(model: mujoco.MjModel):
    qpos_ids = []
    dof_ids = []
    for name in ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        qpos_ids.append(model.jnt_qposadr[jid])
        dof_ids.append(model.jnt_dofadr[jid])
    return np.asarray(qpos_ids, dtype=int), np.asarray(dof_ids, dtype=int)


def quat_error(q_cur: np.ndarray, q_des: np.ndarray) -> np.ndarray:
    q_cur = q_cur / (np.linalg.norm(q_cur) + 1e-12)
    q_des = q_des / (np.linalg.norm(q_des) + 1e-12)
    if np.dot(q_cur, q_des) < 0.0:
        q_des = -q_des
    q_conj = np.array([q_cur[0], -q_cur[1], -q_cur[2], -q_cur[3]])
    w0, x0, y0, z0 = q_des
    w1, x1, y1, z1 = q_conj
    qe = np.array(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ]
    )
    if qe[0] < 0.0:
        qe = -qe
    return 2.0 * qe[1:]


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.reshape(9))
    return q


def gripper_quat_for_lying_cup(approach: np.ndarray) -> np.ndarray:
    """Palm +X along approach, palm +Y along world +X (pinch)."""
    x = np.asarray(approach, dtype=float)
    x = x / (np.linalg.norm(x) + 1e-12)
    y = np.array([1.0, 0.0, 0.0])
    y = y - np.dot(y, x) * x
    if np.linalg.norm(y) < 1e-6:
        y = np.array([0.0, 0.0, 1.0])
        y = y - np.dot(y, x) * x
    y = y / (np.linalg.norm(y) + 1e-12)
    z = np.cross(x, y)
    z /= np.linalg.norm(z) + 1e-12
    y = np.cross(z, x)
    return mat_to_quat(np.column_stack([x, y, z]))


def gripper_quat_upright(approach: np.ndarray) -> np.ndarray:
    """Palm +X along approach, pinch along world ±Y for upright cup."""
    x = np.asarray(approach, dtype=float)
    x = x / (np.linalg.norm(x) + 1e-12)
    y = np.array([0.0, 1.0, 0.0])
    y = y - np.dot(y, x) * x
    if np.linalg.norm(y) < 1e-6:
        y = np.array([1.0, 0.0, 0.0])
        y = y - np.dot(y, x) * x
    y = y / (np.linalg.norm(y) + 1e-12)
    z = np.cross(x, y)
    z /= np.linalg.norm(z) + 1e-12
    y = np.cross(z, x)
    return mat_to_quat(np.column_stack([x, y, z]))


def solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    target_pos: np.ndarray,
    target_quat: np.ndarray,
    site_name: str = "ee_site",
    max_iters: int = 120,
    tol_pos: float = 0.012,
    tol_rot: float = 0.10,
    damping: float = 0.10,
) -> tuple[bool, np.ndarray]:
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    qadr, dadr = _joint_addrs(model)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for _ in range(max_iters):
        mujoco.mj_forward(model, data)
        pos = data.site_xpos[site_id].copy()
        R = data.site_xmat[site_id].reshape(3, 3).copy()
        quat = mat_to_quat(R)

        e_pos = target_pos - pos
        e_rot = quat_error(quat, target_quat)
        if np.linalg.norm(e_pos) < tol_pos and np.linalg.norm(e_rot) < tol_rot:
            return True, data.qpos[qadr].copy()

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        J = np.vstack([jacp[:, dadr], jacr[:, dadr]])
        dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(6), np.concatenate([e_pos, e_rot]))
        data.qpos[qadr] = data.qpos[qadr] + dq
        for i, name in enumerate(ARM_JOINTS):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if model.jnt_limited[jid]:
                lo, hi = model.jnt_range[jid]
                data.qpos[qadr[i]] = np.clip(data.qpos[qadr[i]], lo, hi)

    mujoco.mj_forward(model, data)
    pos = data.site_xpos[site_id]
    ok = np.linalg.norm(target_pos - pos) < tol_pos * 2.5
    return ok, data.qpos[qadr].copy()
