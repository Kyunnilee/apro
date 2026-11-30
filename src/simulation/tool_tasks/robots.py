"""The robots of the tool scenes: iiwa 14 + Sharpa hand, Franka Panda, or the floating Sharpa hand (R3-4).

Arm provides IK on the end effector.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
STR = ASSETS / 'simtoolreal'
IIWA = ASSETS / 'kuka_iiwa_14' / 'iiwa14.xml'
SHARPA = STR / 'left_sharpa_ha4' / 'left_sharpa_ha4_v2_1_offset.xml'
PANDA = ASSETS / 'franka_emika_panda' / 'panda.xml'
TABLE_TOP = 0.53

ROBOTS = {
    'sharpa': dict(base=(0.0, 0.8, 0.0), home=[-1.571, 1.571, 0.0, 1.376, 0.0, 1.485, 1.308], prefix='iiwa_'),
    'franka': dict(base=(0.0, 0.62, TABLE_TOP), home=[0.107, -0.203, -0.103, -2.291, -0.024, 2.089, -0.767], prefix='panda_'),
}
PANDA_QUAT = (0.7071068, 0.0, 0.0, -0.7071068)    # -90 deg about z: the Panda's +x -> -y (toward the table)
PEDESTAL = (0.12, 0.12)
PANDA_OPEN = 0.08
PANDA_TCP = 0.1034
HAND_MU = 0.8

# the floating hand's palm starts at the iiwa home palm pose (pos, quat wxyz)
FLOAT_HOME = ([-0.0001, 0.1275, 0.7332], [0.47168, 0.52633, 0.52675, -0.47225])

# Sharpa HA4 joint torque limits (SimToolReal's URDF effort limits) and the open-hand preshape
SHARPA_PRESHAPE = {'thumb_CMC_FE': 0.25}
SHARPA_EFFORT = {'thumb_CMC_FE': 3.3, 'thumb_CMC_AA': 3.3, 'pinky_CMC': 0.5285}
for _f in ('thumb', 'index', 'middle', 'ring', 'pinky'):
    SHARPA_EFFORT[f'{_f}_MCP_FE'] = SHARPA_EFFORT[f'{_f}_MCP_AA'] = 1.864
for _j in ('thumb_IP', 'index_PIP', 'middle_PIP', 'ring_PIP', 'pinky_PIP'):
    SHARPA_EFFORT[_j] = 0.638
for _f in ('index', 'middle', 'ring', 'pinky'):
    SHARPA_EFFORT[f'{_f}_DIP'] = 0.189369


def short(name):
    """'iiwa_palmleft_index_PIP_ctrl' -> 'index_PIP_ctrl'"""
    return name[name.index('left_') + 5:] if 'left_' in name else name


def _attach_float_hand(world):
    hand = mujoco.MjSpec.from_file(str(SHARPA))
    hb = hand.worldbody.first_body()
    off_p, off_q = np.array(hb.pos, float), np.array(hb.quat, float)
    Rp, Ro = np.zeros(9), np.zeros(9)
    mujoco.mju_quat2Mat(Rp, np.array(FLOAT_HOME[1], float))
    mujoco.mju_quat2Mat(Ro, off_q / np.linalg.norm(off_q))
    Rp, Ro = Rp.reshape(3, 3), Ro.reshape(3, 3)
    R_root = Rp @ Ro.T
    p_root = np.array(FLOAT_HOME[0]) - R_root @ off_p
    q_root = np.zeros(4)
    mujoco.mju_mat2Quat(q_root, R_root.reshape(-1))
    root = world.worldbody.add_body(name='iiwa_hand_root', pos=list(p_root), quat=list(q_root), mass=0.2,
                                    inertia=[1e-3, 1e-3, 1e-3], gravcomp=1.0)
    root.add_freejoint(name='hand_free')
    root.add_frame().attach_body(hb, 'iiwa_palm', '')
    world.worldbody.add_body(name='hand_target', mocap=True, pos=list(p_root), quat=list(q_root))
    eq = world.add_equality()
    eq.name, eq.type, eq.objtype = 'hand_drive', mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY
    eq.name1, eq.name2 = 'hand_target', 'iiwa_hand_root'
    eq.solref = [0.005, 1.0]
    for b in world.bodies:
        if b.name.startswith('iiwa_'):
            b.gravcomp = 1.0


def attach(world: mujoco.MjSpec, robot: str, float_hand=False):
    """add the robot to `world` (in place)"""
    if float_hand and robot == 'sharpa':
        _attach_float_hand(world)
        return
    cfg = ROBOTS[robot]
    if robot == 'sharpa':
        arm = mujoco.MjSpec.from_file(str(IIWA))
        hand = mujoco.MjSpec.from_file(str(SHARPA))
        site = next(s for s in arm.sites if s.name == 'attachment_site')
        site.attach_body(hand.worldbody, 'palm', '')
        for b in arm.bodies:
            b.gravcomp = 1.0
        frame = world.worldbody.add_frame(pos=list(cfg['base']))
        frame.attach_body(arm.body('base'), cfg['prefix'], '')
    else:
        arm = mujoco.MjSpec.from_file(str(PANDA))
        for k in list(arm.keys):
            arm.delete(k)
        arm.body('hand').add_site(name='tcp', pos=[0, 0, PANDA_TCP])
        act = arm.actuator('actuator8')
        kp = 2 * 2000.0
        act.gainprm[0] = kp
        act.biasprm[0], act.biasprm[1], act.biasprm[2] = 0.0, -kp, -40.0
        act.ctrlrange = [0.0, PANDA_OPEN / 2]
        act.forcerange = [-140.0, 140.0]
        for b in arm.bodies:
            b.gravcomp = 1.0
        bx, by, bz = cfg['base']
        world.worldbody.add_geom(name='pedestal', type=mujoco.mjtGeom.mjGEOM_BOX, pos=[bx, by, bz / 2],
                                 size=[PEDESTAL[0], PEDESTAL[1], bz / 2], rgba=[0.30, 0.32, 0.35, 1])
        frame = world.worldbody.add_frame(pos=list(cfg['base']), quat=list(PANDA_QUAT))
        frame.attach_body(arm.body('link0'), cfg['prefix'], '')


class FloatArm:
    """stands in for Arm when the Sharpa hand floats (no arm joints): the palm body; the skills drive 'hand_target'"""
    def __init__(self, m):
        self.m, self.robot = m, 'sharpa'
        self.body = m.body('iiwa_palmleft_hand_C_MC').id
        self.mocap = int(m.body_mocapid[m.body('hand_target').id])
        self.site = None
        self.qadr, self.dadr, self.act = np.zeros(0, int), np.zeros(0, int), []
        self.lo, self.hi, self.home_q = np.zeros(0), np.zeros(0), np.zeros(0)
        self.d = mujoco.MjData(m)

    def ee(self, d):
        return d.xpos[self.body].copy(), d.xmat[self.body].reshape(3, 3).copy()


class Arm:
    """7 arm joints, DLS IK on the end effector (Sharpa palm body / Panda TCP site)"""
    def __init__(self, m, robot):
        self.m, self.robot = m, robot
        cfg = ROBOTS[robot]
        p = cfg['prefix']
        jids = [m.joint(f'{p}joint{i}').id for i in range(1, 8)]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jids])
        self.lo, self.hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
        self.home_q = np.array(cfg['home'])
        self.act = [m.actuator(f'{p}actuator{i}').id for i in range(1, 8)]
        if robot == 'sharpa':
            self.body = m.body(p + 'palmleft_hand_C_MC').id
            self.site = None
        else:
            self.site = m.site(p + 'tcp').id
            self.body = None
            self.grip = m.actuator(p + 'actuator8').id
            self.fq = np.array([m.jnt_qposadr[m.joint(p + f'finger_joint{i}').id] for i in (1, 2)])
        self.d = mujoco.MjData(m)            # scratch data for FK / IK (never the simulated state)

    def ee(self, d):
        if self.site is not None:
            return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()
        return d.xpos[self.body].copy(), d.xmat[self.body].reshape(3, 3).copy()

    def ik(self, pos, R, q0=None, iters=400):
        m, d = self.m, self.d
        q = np.array(self.home_q if q0 is None else q0, float)
        tq = np.zeros(4)
        mujoco.mju_mat2Quat(tq, np.asarray(R, float).reshape(-1))
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        ep = er = np.zeros(3)
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p, Rm = self.ee(d)
            ep = pos - p
            cur = np.zeros(4)
            mujoco.mju_mat2Quat(cur, Rm.reshape(-1))
            er = np.zeros(3)
            mujoco.mju_subQuat(er, tq, cur)
            er = Rm @ er                                   # body-frame error -> world
            if np.linalg.norm(ep) < 2e-4 and np.linalg.norm(er) < 2e-3:
                break
            if self.site is not None:
                mujoco.mj_jacSite(m, d, jp, jr, self.site)
            else:
                mujoco.mj_jacBody(m, d, jp, jr, self.body)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), np.concatenate([ep, er]))
            null = (np.eye(7) - np.linalg.pinv(J) @ J) @ (self.home_q - q) * 0.05
            q = np.clip(q + np.clip(dq + null, -0.2, 0.2), self.lo, self.hi)
        return q, float(np.linalg.norm(ep)) * 1000, float(np.degrees(np.linalg.norm(er)))
