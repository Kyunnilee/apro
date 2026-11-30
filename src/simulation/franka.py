"""The scripted Franka Panda for R3-1 and R3-2: robot model, joint control, IK and a small motion planner.

The planner turns steps (grasp, move, release, ...) into a joint trajectory.
"""
import copy
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

PANDA_XML = Path(__file__).resolve().parent / 'assets' / 'franka_emika_panda' / 'panda.xml'
ARM_JOINTS = [f'panda_joint{i}' for i in range(1, 8)]
FINGER_JOINTS = ['panda_finger_joint1', 'panda_finger_joint2']
LINKS = [f'panda_link{i}' for i in range(8)] + ['panda_hand', 'panda_leftfinger', 'panda_rightfinger']
HOME = [0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785, 0.04, 0.04]
KP = [4500, 4500, 3500, 3500, 2000, 2000, 2000, 2000, 2000]
KD = [450, 450, 350, 350, 200, 200, 200, 100, 100]
GRIP_FORCE_N = 30.0
FMAX = [87, 87, 87, 87, 12, 12, 12, GRIP_FORCE_N, GRIP_FORCE_N]
ARMATURE = [0.1] * 7 + [0.0, 0.0]
LOWER = [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0.0, 0.0]
UPPER = [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.04, 0.04]
TCP_OFFSET = 0.1034            # hand origin -> between the finger pads, along hand z
FINGER_OPEN, FINGER_CLOSED_TARGET = 0.04, -0.02


# ------------------------------------------------------------------------------------------------ rotations
def quat_normalize(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


def quat_to_mat(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    R = np.asarray(R, float)
    tr = np.trace(R)
    if tr > 0:
        s = math.sqrt(tr + 1) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(max(1e-12, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    return quat_normalize(q)


def quat_z(yaw):
    return np.array([math.cos(yaw / 2), *(math.sin(yaw / 2) * np.array([0.0, 0.0, 1.0]))])


def rot_log(R):
    """rotation vector (axis * angle) of R"""
    c = min(1.0, max(-1.0, (np.trace(R) - 1) / 2))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if ang > math.pi - 1e-6:
        M = (R + np.eye(3)) / 2
        i = int(np.argmax(np.diag(M)))
        return M[:, i] / math.sqrt(max(M[i, i], 1e-12)) * ang
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * math.sin(ang))
    return v * ang


def slerp(q0, q1, s):
    q0, q1 = quat_normalize(q0), np.asarray(q1, float) / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        return quat_normalize(q0 + s * (q1 - q0))
    th = math.acos(d)
    return quat_normalize((math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th))


def frame_from_axes(z, y):
    """rotation matrix with columns (x, y, z): z = the given axis, y = the given axis made orthogonal to z"""
    z = np.asarray(z, float) / np.linalg.norm(z)
    y = np.asarray(y, float) - np.dot(y, z) * z
    y /= np.linalg.norm(y)
    return np.stack([np.cross(y, z), y, z], 1)


def T_from(pos, quat):
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(quat)
    T[:3, 3] = pos
    return T


def pose_from_T(T):
    return np.array(T[:3, 3], float), mat_to_quat(T[:3, :3])


def min_jerk(s):
    s = np.clip(s, 0.0, 1.0)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def camera_xml(name, eye, lookat, fovy):
    """a MuJoCo <camera> looking from eye at lookat, world z up"""
    eye, tgt = np.array(eye, float), np.array(lookat, float)
    fwd = (tgt - eye) / np.linalg.norm(tgt - eye)
    xa = np.cross(fwd, [0, 0, 1])
    xa /= np.linalg.norm(xa)
    ya = np.cross(xa, fwd)
    return (f'<camera name="{name}" pos="{" ".join(f"{v:.4f}" for v in eye)}" fovy="{fovy}" '
            f'xyaxes="{" ".join(f"{v:.5f}" for v in np.concatenate([xa, ya]))}"/>')


# ------------------------------------------------------------------------------------------------ robot
class Franka:
    """one Panda with its parallel gripper; joint order = ARM_JOINTS + FINGER_JOINTS"""
    joints = ARM_JOINTS + FINGER_JOINTS

    def __init__(self, base_pos, base_yaw):
        self.base_pos, self.base_quat = np.array(base_pos, float), quat_normalize(quat_z(base_yaw))
        self.home, self.kp, self.kd = np.array(HOME, float), np.array(KP, float), np.array(KD, float)
        self.lower, self.upper = np.array(LOWER, float), np.array(UPPER, float)
        self.arm_cols, self.finger_cols = list(range(7)), [7, 8]

    def build(self, xml):
        """compile the scene MJCF with the robot inserted (and bind this robot to the model)"""
        spec = mujoco.MjSpec.from_string(xml)
        panda = mujoco.MjSpec.from_file(str(PANDA_XML))
        for m in panda.meshes:
            m.file = str(PANDA_XML.parent / (panda.meshdir or '') / m.file)
        panda.meshdir = ''
        for coll in (panda.actuators, panda.tendons, panda.equalities, panda.keys, panda.lights, panda.sensors):
            for e in list(coll):
                panda.delete(e)
        spec.attach(panda, prefix='panda_', frame=spec.worldbody.add_frame(pos=self.base_pos, quat=self.base_quat))
        spec.body('panda_left_finger').name, spec.body('panda_right_finger').name = 'panda_leftfinger', 'panda_rightfinger'
        for bd in spec.bodies:
            if bd.name in LINKS:
                bd.gravcomp = 1.0
        for j in spec.joints:
            if j.name in self.joints:
                i = self.joints.index(j.name)
                j.armature = ARMATURE[i]
                j.damping = np.zeros(3)
                j.frictionloss = 0.0
                j.range = [LOWER[i], UPPER[i]]
                j.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        spec.body('panda_hand').add_site(name='tcp', pos=[0, 0, TCP_OFFSET], quat=[1.0, 0, 0, 0], size=[0.006, 0, 0],
                                         rgba=[1, 0.2, 0.2, 0.0], group=5)
        for f in FINGER_JOINTS:
            for gm in spec.joint(f).parent.geoms:
                if gm.contype or gm.conaffinity:
                    gm.friction = [1.0, 0.01, 0.0001]
        for i, jn in enumerate(self.joints):
            spec.add_actuator(name=jn, target=jn, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                              gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
                              gainprm=[KP[i]] + [0] * 9, biasprm=[0, -KP[i], -KD[i]] + [0] * 7,
                              forcelimited=mujoco.mjtLimited.mjLIMITED_TRUE, forcerange=[-FMAX[i], FMAX[i]],
                              ctrllimited=mujoco.mjtLimited.mjLIMITED_FALSE)
        spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=FINGER_JOINTS[1], name2=FINGER_JOINTS[0],   # coupled fingers
                          data=[0, 1, 0, 0, 0] + [0] * 6, solref=[0.005, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
        model = spec.compile()
        self.bind(model)
        return model

    def bind(self, model):
        jid = [model.joint(n).id for n in self.joints]
        self.qadr = np.array([model.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([model.jnt_dofadr[j] for j in jid])
        self.act = np.array([model.actuator(n).id for n in self.joints])
        self.site = model.site('tcp').id
        self.bodies = {model.body(n).id for n in LINKS}
        self.finger_bodies = {model.body(n).id for n in LINKS if 'finger' in n}
        self.base_body = model.body('panda_link0').id

    def ctrl(self, q_ref, qd_ref):
        return np.asarray(q_ref) + self.kd / self.kp * np.asarray(qd_ref)

    def finger_cmd(self, closed):
        return FINGER_CLOSED_TARGET if closed else FINGER_OPEN

    def set_q(self, data, q):
        data.qpos[self.qadr] = q
        data.qvel[self.dadr] = 0

    def get_q(self, data):
        return data.qpos[self.qadr].copy()

    def tcp(self, data):
        return data.site_xpos[self.site].copy(), data.site_xmat[self.site].reshape(3, 3).copy()


# ------------------------------------------------------------------------------------------------ planning
@dataclass
class Grasp:
    pos: list                      # TCP target (world)
    approach: list                 # unit: the direction the gripper moves into the object (TCP z)
    closing: list                  # unit, perpendicular to approach: the finger closing axis (TCP y)
    obj: str = None                # body name of the object (attached after closing)


@dataclass
class Plan:
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    events: list                   # [(t, label)] segment starts
    ok: bool = True
    warnings: list = field(default_factory=list)

    @property
    def duration(self):
        return float(self.t[-1])

    def sample(self, t):
        """q_ref, qd_ref at time t (linear interpolation; holds the last sample after the end)"""
        if t <= self.t[0]:
            return self.q[0].copy(), np.zeros(self.q.shape[1])
        if t >= self.t[-1]:
            return self.q[-1].copy(), np.zeros(self.q.shape[1])
        i = int(np.searchsorted(self.t, t)) - 1
        a = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        return (1 - a) * self.q[i] + a * self.q[i + 1], (1 - a) * self.qd[i] + a * self.qd[i + 1]


class PlanFail(Exception):
    pass


class Planner:
    """kinematic planning on its own copy of the model state. q_world0: the non-robot joint values to plan with."""
    DT = 0.01
    PEN_TOL = 0.003                # a contact deeper than this is a collision

    def __init__(self, robot, model, speeds=None, ik_opts=None):
        self.robot, self.model = robot, model
        self.speeds = {'joint': 1.2, 'lin': 0.20, 'approach': 0.08, 'ang': 1.0, 't_min': 0.4, **(speeds or {})}
        self.ik_opts = {'tol_pos': 5e-4, 'tol_rot': 5e-3, 'iters': 300, 'damping': 0.03, 'w_rot': 0.35,
                        'null_gain': 0.05, 'restarts': 10, **(ik_opts or {})}
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        self.q_world0 = self.data.qpos.copy()
        self.fcols = robot.finger_cols

    # ---------------------------------------------------------------- kinematics
    def _set(self, q, objs=None):
        d, r = self.data, self.robot
        d.qpos[:] = self.q_world0
        qq = np.array(q, float)
        for c in self.fcols:
            qq[c] = min(max(qq[c], r.lower[c]), r.upper[c])
        d.qpos[r.qadr] = qq
        for o, (p, qu) in (objs or {}).items():
            j = self._free_qadr(o)
            if j is not None:
                d.qpos[j:j + 3] = p
                d.qpos[j + 3:j + 7] = qu
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)

    def _free_qadr(self, obj):
        ja = self.model.body_jntadr[self.model.body(obj).id]
        if ja < 0 or self.model.jnt_type[ja] != mujoco.mjtJoint.mjJNT_FREE:
            return None
        return int(self.model.jnt_qposadr[ja])

    def tcp_T(self, q):
        self._set(q)
        p, R = self.robot.tcp(self.data)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return T

    def obj_T(self, obj, state):
        if obj in state:
            return T_from(*state[obj])
        self._set(self.robot.home)
        b = self.model.body(obj).id
        T = np.eye(4)
        T[:3, :3] = self.data.xmat[b].reshape(3, 3)
        T[:3, 3] = self.data.xpos[b]
        return T

    def ik(self, T_target, q_init, restarts=None, tol_scale=1.0, check=None):
        """damped-least-squares IK of the TCP to T_target (4x4), nullspace pull to home, fixed-seed restarts.
        check(q) -> False rejects a converged solution. Returns (q, ok, pos_err_m, rot_err_rad)."""
        r, o, m = self.robot, self.ik_opts, self.model
        cols = r.arm_cols
        dadr = r.dadr[cols]
        lo, hi = r.lower[cols] + 1e-3, r.upper[cols] - 1e-3
        rest = r.home
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        best = None
        rng = np.random.default_rng(0)
        tp, tr = o['tol_pos'] * tol_scale, o['tol_rot'] * tol_scale

        def errs(q):
            self._set(q)
            return (T_target[:3, 3] - self.data.site_xpos[r.site],
                    rot_log(T_target[:3, :3] @ self.data.site_xmat[r.site].reshape(3, 3).T))
        for attempt in range(o['restarts'] if restarts is None else restarts):
            q = np.array(q_init if attempt == 0 else (r.home if attempt == 1 else q_init), float)
            if attempt == 2:                     # home posture with the base joint turned to the target
                q[cols] = r.home[cols]
                self._set(q)
                d = self.data.xmat[r.base_body].reshape(3, 3).T @ (T_target[:3, 3] - self.data.xpos[r.base_body])
                q[cols[0]] = np.clip(math.atan2(d[1], d[0]), r.lower[cols[0]], r.upper[cols[0]])
            elif attempt > 2:
                q[cols] = np.clip((q_init if attempt % 2 else r.home)[cols] + rng.normal(0, 0.5, len(cols)), lo, hi)
            for _ in range(o['iters']):
                ep, er = errs(q)
                if np.linalg.norm(ep) < tp and np.linalg.norm(er) < tr:
                    break
                mujoco.mj_jacSite(m, self.data, jp, jr, r.site)
                J = np.zeros((6, len(cols)))
                J[:3], J[3:] = jp[:, dadr], o['w_rot'] * jr[:, dadr]
                e = np.concatenate([ep, o['w_rot'] * er])
                JJt = J @ J.T + o['damping'] ** 2 * np.eye(6)
                dq = J.T @ np.linalg.solve(JJt, e)
                Jp = J.T @ np.linalg.solve(JJt, J)
                dq += (np.eye(len(cols)) - Jp) @ (o['null_gain'] * (rest[cols] - q[cols]))
                n = np.linalg.norm(dq)
                if n > 0.25:
                    dq *= 0.25 / n
                q[cols] = np.clip(q[cols] + dq, lo, hi)
            ep, er = errs(q)
            pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            ok = pe < 2 * tp and re < 2 * tr
            pe_c = pe
            if ok and check is not None and not check(q):
                ok, pe_c = False, pe + 1e-3      # converged but rejected: ranks after converged ones
            if best is None or (ok and not best[1]) or (ok == best[1] and pe_c + 0.1 * re < best[2] + 0.1 * best[3]):
                best = (q.copy(), ok, pe_c, re)
            if ok:
                break
        return best

    def self_ok(self, q):
        """True if at q the robot touches neither itself nor static scene geometry"""
        self._set(q)
        mujoco.mj_collision(self.model, self.data)
        m, robot = self.model, self.robot.bodies
        for c in self.data.contact[:self.data.ncon]:
            if c.dist > -self.PEN_TOL:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            r1, r2 = b1 in robot, b2 in robot
            if (r1 and r2) or (r1 and m.body_weldid[b2] == 0) or (r2 and m.body_weldid[b1] == 0):
                return False
        return True

    def collisions(self, q, objs, allow, carried=()):
        """robot / carried-object contacts deeper than PEN_TOL, except the allowed body pairs: [(a, b, depth)]"""
        self._set(q, objs)
        mujoco.mj_collision(self.model, self.data)
        m, robot = self.model, self.robot.bodies
        carried = {m.body(o).id for o in carried}
        out = []
        for c in self.data.contact[:self.data.ncon]:
            if c.dist > -self.PEN_TOL:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if not ({b1, b2} & (robot | carried)) or (b1, b2) in allow or (b2, b1) in allow:
                continue
            n1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b1) if b1 in robot else mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
            n2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b2) if b2 in robot else mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)
            out.append((n1 or str(b1), n2 or str(b2), round(float(-c.dist), 4)))
        return out

    # ---------------------------------------------------------------- planning
    def plan(self, steps, q0, state):
        """steps (see the module docstring) from configuration q0 with the free objects at state {obj: (pos, quat)}"""
        st = _State(self, np.array(q0, float), state)
        for k, s in enumerate(steps):
            try:
                getattr(self, '_op_' + s['op'])(st, s)
            except PlanFail as e:
                st.ok = False
                st.warnings.append(f"FAILED step {k} ({s['op']}): {e}")
                break
        return st.finish()

    def _op_home(self, st, s):
        q1 = st.q.copy()
        q1[self.robot.arm_cols] = self.robot.home[self.robot.arm_cols]
        st.free_move(q1, st.allow(), 'home')

    def _op_grasp(self, st, s):
        g = copy.deepcopy(s['grasp'])
        pre = s.get('pre', 0.10)
        best = None
        for sgn in (1, -1):                     # a parallel gripper is symmetric under a half turn
            T = np.eye(4)
            T[:3, :3] = frame_from_axes(g.approach, sgn * np.asarray(g.closing))
            T[:3, 3] = g.pos
            qg, ok, pe, re = self.ik(T, st.q, check=self.self_ok)
            cols = self.robot.arm_cols
            margin = float(np.min(np.minimum(qg[cols] - self.robot.lower[cols], self.robot.upper[cols] - qg[cols])))
            cost = float(np.abs(qg - st.q)[cols].sum()) + 5.0 * max(0.0, 0.35 - margin) + (0 if ok else 100)
            if best is None or cost < best[0]:
                best = (cost, qg, ok, pe, re, T)
        cost, qg, ok, pe, re, T = best
        if not ok:
            raise PlanFail(f'grasp IK failed for arm arm: pos err {pe * 1000:.1f} mm, rot err {math.degrees(re):.1f} deg')
        Tp = T.copy()
        Tp[:3, 3] = T[:3, 3] - pre * np.asarray(g.approach) / np.linalg.norm(g.approach)
        qp, okp, pe2, _ = self.ik(Tp, qg, check=self.self_ok)
        if not okp:
            raise PlanFail(f'pre-grasp IK failed for arm arm ({pe2 * 1000:.1f} mm)')
        q_pre, q_grasp = qp.copy(), qg.copy()
        for c in self.fcols:
            q_pre[c] = q_grasp[c] = st.q[c]
            q_pre[c] = FINGER_OPEN              # open the fingers on the way
        allow = st.allow(g)
        st.free_move(q_pre, allow, 'to pre-grasp', T_pre=Tp)
        st.cart_move(T, allow, 'approach', speed=self.speeds['approach'])
        st.fingers(True, s.get('close_s', 0.6), 'close')
        st.hold(s.get('hold_s', 0.3), 'grasp hold')
        if g.obj:
            st.attach_obj(g.obj)

    def _target(self, st, s):
        """the TCP target of a move / lift step"""
        if s.get('obj'):
            o = s['obj']
            if st.attached != o:
                raise PlanFail(f'object {o} is not held')
            T = st.objT(o)
        else:
            T = st.tcpT()
        T1 = T.copy()
        if s.get('pos') is not None:
            T1[:3, 3] = s['pos']
        if s.get('quat') is not None:
            T1[:3, :3] = quat_to_mat(s['quat'])
        if s.get('delta') is not None:
            T1[:3, 3] = T1[:3, 3] + np.asarray(s['delta'], float)
        if s['op'] == 'lift':
            T1[:3, 3] = T1[:3, 3] + [0, 0, s.get('dz', 0.15)]
        return T1 @ np.linalg.inv(st.T_tcp_obj) if s.get('obj') else T1

    def _op_move(self, st, s):
        T = self._target(st, s)
        label = s.get('label', s['op'])
        if s.get('linear', True):
            st.cart_move(T, st.allow(), label, speed=s.get('speed', self.speeds['lin']))
        else:
            q1, ok, pe, re = self.ik(T, st.q, check=self.self_ok)
            if not ok:
                raise PlanFail(f"IK failed for arms ['arm'] ({pe * 1000:.1f} mm, {math.degrees(re):.1f} deg)")
            q1[self.fcols] = st.q[self.fcols]
            st.free_move(q1, st.allow(), label)

    _op_lift = _op_move

    def _op_attach(self, st, s):
        st.q[self.fcols] = self.robot.finger_cmd(True)     # keep squeezing the box already in the hand
        st.attach_obj(s['obj'])

    def _op_close(self, st, s):
        st.fingers(True, s.get('s', 0.3), 'close')

    def _op_release(self, st, s):
        st.fingers(False, s.get('open_s', 0.5), 'release')
        st.attached = None
        st.hold(s.get('hold_s', 0.2), 'release hold')

    def _op_retreat(self, st, s):
        T = st.tcpT()
        T[:3, 3] = T[:3, 3] + s.get('dist', 0.10) * -T[:3, 2] / np.linalg.norm(T[:3, 2])
        st.cart_move(T, st.allow(), 'retreat', speed=self.speeds['lin'])


class _State:
    """the planner's running state: configuration, object poses, what is held, the trajectory segments"""
    def __init__(self, P, q0, state):
        self.P = P
        self.q = q0.copy()
        self.segs, self.events = [], []
        self.t, self.ok, self.warnings = 0.0, True, []
        self.attached, self.T_tcp_obj = None, None
        m = P.model
        free = [m.body(i).name for i in range(m.nbody) if m.body_jntadr[i] >= 0 and m.jnt_type[m.body_jntadr[i]] == 0]
        self.objs = {o: P.obj_T(o, state or {}) for o in free}

    def objT(self, o):
        return self.objs[o].copy()

    def tcpT(self):
        return self.P.tcp_T(self.q)

    def obj_poses(self):
        return {o: pose_from_T(T) for o, T in self.objs.items()}

    def allow(self, grasp=None):
        """expected contacts: the fingers with the object being grasped, the held object with the robot"""
        m, r = self.P.model, self.P.robot
        out = set()
        if grasp is not None and grasp.obj:
            out |= {(b, m.body(grasp.obj).id) for b in r.finger_bodies}
        if self.attached:
            out |= {(b, m.body(self.attached).id) for b in r.bodies}
        return out

    def _append(self, T, fn, label):
        self.segs.append((T, fn))
        self.events.append((round(self.t, 4), label))
        self.t += T

    def hold(self, T, label):
        q = self.q.copy()
        self._append(T, lambda s: np.repeat(q[None], len(s), 0), label)

    def fingers(self, close, T, label):
        q0, q1 = self.q.copy(), self.q.copy()
        q1[self.P.fcols] = self.P.robot.finger_cmd(close)
        self._append(T, lambda s, q0=q0, q1=q1: q0[None] + (q1 - q0)[None] * np.asarray(s)[:, None], label)
        self.q = q1

    def _carried_along(self, qs):
        if not self.attached:
            return None
        out = []
        for q in qs:
            poses = self.obj_poses()
            poses[self.attached] = pose_from_T(self.P.tcp_T(q) @ self.T_tcp_obj)
            out.append(poses)
        return out

    def _check(self, qs, allow):
        carried = self._carried_along(qs)
        held = [self.attached] if self.attached else []
        bad = []
        for k, q in enumerate(qs):
            c = self.P.collisions(q, carried[k] if carried else self.obj_poses(), allow, held)
            if c:
                bad.append((k, c))
        if bad:
            return bad

    def _warn(self, label, bad):
        self.warnings.append(f'{label}: {len(bad)} colliding knots, e.g. {bad[0][1][:3]}')

    def free_move(self, q1, allow, label, T_pre=None):
        """joint-space min-jerk move; for a pre-grasp move (T_pre) whose direct path collides: lift, move above
        the pre-grasp pose, descend"""
        P = self.P
        q0 = self.q.copy()
        n = 25
        qs = [q0 + (q1 - q0) * min_jerk(k / n) for k in range(n + 1)]
        bad = self._check(qs, allow)
        if bad and T_pre is not None:
            for h in (0.15, 0.10, 0.06):
                lift = self.tcpT()
                lift[:3, 3] += [0, 0, h]
                above = T_pre.copy()
                above[:3, 3] += [0, 0, h]
                ql, okl, _, _ = P.ik(lift, self.q, check=P.self_ok)
                qa, ok, _, _ = P.ik(above, self.q, check=P.self_ok)
                if not (ok and okl):
                    continue
                self.cart_move(lift, allow, label + ' (lift)', speed=P.speeds['lin'])
                qa[P.fcols] = q1[P.fcols]
                self.free_move(qa, allow, label + ' (above)')
                self.cart_move(T_pre, allow, label + ' (descend)', speed=P.speeds['lin'])
                return
            self.warnings.append(f'{label}: no via path found')
        if bad:
            self._warn(label, bad)
        dq = np.abs(q1 - q0)
        dq[P.fcols] = 0
        T = max(P.speeds['t_min'], 1.875 * float(dq.max()) / P.speeds['joint'])
        self._append(T, lambda s, q0=q0, q1=q1: q0[None] + (q1 - q0)[None] * min_jerk(np.asarray(s))[:, None], label)
        self.q = q1.copy()
        self._move_carried()

    def cart_move(self, T1, allow, label, speed, K=40):
        """straight TCP line (position lerp, rotation slerp) with IK at K+1 knots; if that is infeasible, a
        joint-space move to the end pose (with a warning)"""
        P = self.P
        q = self.q.copy()
        T0 = self.tcpT()
        dl = np.linalg.norm(T1[:3, 3] - T0[:3, 3])
        da = np.linalg.norm(rot_log(T1[:3, :3] @ T0[:3, :3].T))
        qs = [q.copy()]
        failed = None
        for k in range(1, K + 1):
            s = k / K
            qk = qs[-1].copy()
            Tk = np.eye(4)
            Tk[:3, 3] = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
            Tk[:3, :3] = quat_to_mat(slerp(mat_to_quat(T0[:3, :3]), mat_to_quat(T1[:3, :3]), s))
            qa, ok, pe, re = P.ik(Tk, qk, restarts=1, tol_scale=2.0 if k == K else 4.0)
            if not ok or np.abs(np.delete(qa - qk, P.fcols)).max() > 0.35:
                failed = (s, pe, re)
                break
            qa[P.fcols] = qk[P.fcols]
            qs.append(qa)
        if failed:
            q1, ok, pe, re = P.ik(T1, self.q, check=P.self_ok)
            if not ok:
                raise PlanFail(f"{label}: IK failed for arms ['arm'] at the end pose ({pe * 1000:.1f} mm, {math.degrees(re):.1f} deg)")
            q1[P.fcols] = self.q[P.fcols]
            self.warnings.append(f"{label}: straight line infeasible for arm ['arm'] at s="
                                 f'{failed[0]:.2f} (IK err {failed[1] * 1000:.1f} mm '
                                 f'/ {math.degrees(failed[2]):.1f} deg); joint-space move instead')
            self.free_move(q1, allow, label + ' (joint)')
            return
        qs = np.array(qs)
        bad = self._check(qs, allow)
        if bad:
            self._warn(label, bad)
        dq = np.abs(np.diff(qs, axis=0)).sum(0)
        dq[P.fcols] = 0
        T = max(P.speeds['t_min'], 1.875 * max(dl / speed, da / P.speeds['ang'], float(dq.max()) / P.speeds['joint']))

        def fn(s, qs=qs):
            u = min_jerk(np.asarray(s)) * K
            i = np.clip(np.floor(u).astype(int), 0, K - 1)
            a = (u - i)[:, None]
            return (1 - a) * qs[i] + a * qs[i + 1]
        self._append(T, fn, label)
        self.q = qs[-1].copy()
        self._move_carried()

    def _move_carried(self):
        if self.attached:
            self.objs[self.attached] = self.P.tcp_T(self.q) @ self.T_tcp_obj

    def attach_obj(self, o):
        self.attached = o
        self.T_tcp_obj = np.linalg.inv(self.tcpT()) @ self.objs[o]

    def finish(self):
        ts, qs = [0.0], [self.segs[0][1](np.array([0.0]))[0] if self.segs else self.q]
        t0 = 0.0
        for T, fn in self.segs:
            n = max(1, int(round(T / self.P.DT)))
            s = np.arange(1, n + 1) / n
            ts += list(t0 + s * T)
            qs += list(fn(s))
            t0 += T
        t, q = np.array(ts), np.array(qs)
        qd = np.gradient(q, t, axis=0) if len(t) > 2 else np.zeros_like(q)
        qd[:, self.P.fcols] = 0.0               # fingers: position targets only
        return Plan(t, q, qd, self.events, self.ok, self.warnings)
