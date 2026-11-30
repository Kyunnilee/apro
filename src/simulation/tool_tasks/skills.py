"""The R3-4 simulation: the same scenes and judges as env.py, with a floating Sharpa hand driven by four skills.

grasp(point, ...), move(to, ...), rotate(axis, degrees, ...), release(); a skill that cannot be done moves nothing.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import robots as R
from .env import CHECK_EVERY, ToolEnv
from .mechanics import geom_points

WS_LO, WS_HI = np.array([-0.70, -0.45, 0.45]), np.array([0.70, 0.70, 1.20])   # the floating hand's workspace (palm), m
STEP_M, STEP_DEG = 0.01, 3.0        # waypoint spacing
PRE_M = 0.08                        # the grasp approach starts this far back along the approach
SPEED_MAX, DPS_MAX = 1.0, 360.0
POINT_TOL = 0.015                   # a grasp point must be within this of the tool's surface
FINGERS = ('index', 'middle', 'ring', 'pinky')
HAND_SHAPES = {     # joint -> rad (unlisted joints 0); the springs stop where the tool blocks them
    'open': {'thumb_CMC_FE': 1.2, 'thumb_MCP_FE': -0.3},
    'power': {'thumb_CMC_FE': 1.5, 'thumb_CMC_AA': 0.2, 'thumb_MCP_FE': 0.7, 'thumb_IP': 0.6, 'pinky_CMC': 0.2,
              **{f'{f}_{j}': v for f in FINGERS for j, v in (('MCP_FE', 1.3), ('PIP', 1.5), ('DIP', 1.0))}},
    # pinch_meet: the thumb tip meets the index + middle tips (3 mm apart); pinch squeezes past it
    'pinch_meet': {'thumb_CMC_FE': 1.6, 'thumb_CMC_AA': -0.3, 'thumb_MCP_FE': 0.6, 'thumb_MCP_AA': 0.3, 'thumb_IP': 0.3,
                   **{f'{f}_{j}': v for f in ('index', 'middle') for j, v in (('MCP_FE', 1.0), ('PIP', 0.8), ('DIP', 0.2))},
                   **{f'{f}_{j}': v for f in ('ring', 'pinky') for j, v in (('MCP_FE', 1.5), ('PIP', 1.6), ('DIP', 1.2))}},
    'pinch': {'thumb_CMC_FE': 1.75, 'thumb_CMC_AA': -0.3, 'thumb_MCP_FE': 0.8, 'thumb_MCP_AA': 0.3, 'thumb_IP': 0.5,
              **{f'{f}_{j}': v for f in ('index', 'middle') for j, v in (('MCP_FE', 1.2), ('PIP', 1.0), ('DIP', 0.4))},
              **{f'{f}_{j}': v for f in ('ring', 'pinky') for j, v in (('MCP_FE', 1.5), ('PIP', 1.6), ('DIP', 1.2))}},
}
GRASP_Z = {'power': 0.10}                   # palm-local z (along the fingers) of the power-grasp centre (pinch: SkillEnv.pinch_local, by FK)
PINCH_PRE = 0.8
HOLD_GAP = 0.02                     # held: >= 2 hand parts touch the tool, or 1 does and the tool is within this of the grasp centre
PALM_GAP = 0.020                             # palm-local x of the grasp centre = the tool's extent toward the palm + this


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    if not np.isfinite(v).all() or n < 1e-9:
        raise ValueError('a direction must be a non-zero vector of 3 numbers')
    return v / n


def rot_about(axis, deg):
    a = unit(axis)
    q = np.array([math.cos(math.radians(deg) / 2), *(a * math.sin(math.radians(deg) / 2))])
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, q)
    return Rm.reshape(3, 3)


def slerp_R(R0, R1, s):
    """rotation s of the way from R0 to R1"""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R0.T @ R1).reshape(-1))
    if q[0] < 0:
        q = -q
    ang = 2 * math.acos(max(-1.0, min(1.0, q[0])))
    if ang < 1e-6:
        return R0.copy()
    ax = q[1:] / max(1e-12, math.sin(ang / 2))
    return R0 @ rot_about(ax, math.degrees(ang) * s)


class SkillError(Exception):
    pass


class SkillEnv(ToolEnv):
    # the palm follows the skills' target pose through the mocap weld 'hand_drive'
    BUILD_KW = {'grasp_weld': True, 'float_hand': True}

    def __init__(self, record):
        super().__init__(record)
        m = self.model
        self.weld = m.equality('grasp').id
        m.eq_solref[self.weld] = (0.01, 1.0)      # stiffer welds blow up with the pan held by its handle
        self.hidx = {n: i for i, n in enumerate(self.hand_names)}
        pb = self.arm.body                               # the palm's fixed pose in the free root body
        Ro = np.zeros(9)
        mujoco.mju_quat2Mat(Ro, m.body_quat[pb])
        self.off_p, self.off_R = m.body_pos[pb].copy(), Ro.reshape(3, 3)
        self.tgt = None
        self.shapes = {k: self._shape(v) for k, v in HAND_SHAPES.items()}
        # the pinch comes down pre-shaped 80 % of the way to pinch_meet (thumb and fingertips 3.6 cm apart) so both sides
        # descend beside the object
        self.shapes['pinch_pre'] = self.shapes['open'] + PINCH_PRE * (self.shapes['pinch_meet'] - self.shapes['open'])
        self.pinch_local = self._pinch_centre()
        self.held = None

    # ---------------------------------------------------------------- hand shapes / frames
    def _shape(self, d):
        v = np.zeros(len(self.hand_names))
        for n, a in d.items():
            v[self.hidx[n]] = a
        lo, hi = self.lo[-len(self.hand_names):], self.hi[-len(self.hand_names):]
        return np.clip(v, lo, hi)

    def _pinch_centre(self):
        """palm-local midpoint between the thumb tip and the index/middle tips in the pinch_pre shape"""
        d = mujoco.MjData(self.model)
        d.qpos[self.hand_qadr] = self.shapes['pinch_pre']
        mujoco.mj_kinematics(self.model, d)
        pp, Rp = self.palm(d)
        tips = {k: Rp.T @ (np.asarray(v) - pp) for k, v in self.fingertips(d).items()}
        fing = (tips['index'] + tips['middle']) / 2
        return (tips['thumb'] + fing) / 2

    def palm(self, d=None):
        d = self.data if d is None else d
        return d.xpos[self.arm.body].copy(), d.xmat[self.arm.body].reshape(3, 3).copy()

    def grasp_point(self):
        """world point the hand grasps around: the held point while holding, else the power-grasp centre"""
        p, Rp = self.palm()
        if self.held:
            return p + Rp @ self.held['palm_local']
        return p + Rp @ np.array([PALM_GAP + 0.012, 0.0, GRASP_Z['power']])

    def tool_frame(self):
        b = self.tool
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    # ---------------------------------------------------------------- motion
    def _plan(self, poses):
        """the floating hand reaches any pose: only a workspace box (above the floor, around the table) is checked"""
        for i, (p, Rm) in enumerate(poses):
            if not (WS_LO <= p).all() or not (p <= WS_HI).all():
                raise SkillError(f'out of the workspace {round(100 * (i + 1) / len(poses))} % of the way: palm at '
                                 f'{np.round(p, 3).tolist()} (the hand works within x {WS_LO[0]}..{WS_HI[0]}, y {WS_LO[1]}..{WS_HI[1]}, '
                                 f'z {WS_LO[2]}..{WS_HI[2]})')
        return list(poses)

    def _line(self, p1, R1, p0=None, R0=None):
        p0, R0 = (self.tgt if p0 is None else (p0, R0))
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R0.T @ R1).reshape(-1))
        ang = math.degrees(2 * math.acos(max(-1.0, min(1.0, abs(q[0])))))
        n = max(1, int(math.ceil(max(np.linalg.norm(p1 - p0) / STEP_M, ang / STEP_DEG))))
        return [(p0 + (p1 - p0) * (k / n), slerp_R(R0, R1, k / n)) for k in range(1, n + 1)]

    def _drive(self, p, Rm):
        """the mocap target of the free root for a palm pose"""
        Rr = Rm @ self.off_R.T
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, Rr.reshape(-1))
        self.data.mocap_pos[self.arm.mocap] = p - Rr @ self.off_p
        self.data.mocap_quat[self.arm.mocap] = q

    def _exec(self, poses, seconds, hand=None):
        """move the palm target through the waypoints over `seconds`, the hand ramping to `hand` meanwhile; then settle"""
        if self.over:
            raise SkillError('the episode is over')
        hand_now = self.ctrl[self.hand_act].copy()
        hand_to = hand_now if hand is None else hand
        pts = [self.tgt] + list(poses)
        n = max(1, int(round(seconds / self.dt)))
        self.n_chunks += 1
        for k in range(n):
            s = (k + 1) / n
            x = s * (len(pts) - 1)
            i = min(int(x), len(pts) - 2)
            f = x - i
            (pa, Ra), (pb, Rb) = pts[i], pts[i + 1]
            self._drive(pa + (pb - pa) * f, slerp_R(Ra, Rb, f))
            self.ctrl[self.hand_act] = hand_now + (hand_to - hand_now) * s
            self._step()
            if k % CHECK_EVERY == 0 and self._check():
                break
        self.tgt = (pts[-1][0].copy(), pts[-1][1].copy())
        if not self.over:
            for k in range(int(round(0.3 / self.dt))):
                self._step()
                if k % CHECK_EVERY == 0 and self._check():
                    break

    def _hand(self, shape, seconds=0.6):
        self._exec([self.tgt], seconds, hand=self.shapes[shape])

    def _path_time(self, poses, speed, dps):
        p0, R0 = self.tgt
        dist = sum(np.linalg.norm(b[0] - a[0]) for a, b in zip([(p0, R0)] + poses[:-1], poses))
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R0.T @ poses[-1][1]).reshape(-1))
        ang = math.degrees(2 * math.acos(max(-1.0, min(1.0, abs(q[0])))))
        return max(0.2, dist / speed, ang / dps)

    # ---------------------------------------------------------------- contacts / weld
    def touching(self):
        touch, force = self.contacts()
        return [k for k, v in touch.items() if v], force

    def _attach(self, point):
        m, d = self.model, self.data
        p1, R1 = self.palm()
        p2, R2 = self.tool_frame()
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (R1.T @ R2).reshape(-1))
        m.eq_data[self.weld][0:3] = 0.0
        m.eq_data[self.weld][3:6] = R1.T @ (p2 - p1)
        m.eq_data[self.weld][6:10] = q
        d.eq_active[self.weld] = 1
        self.held = {'palm_local': R1.T @ (np.asarray(point, float) - p1), 'tool_local': R2.T @ (np.asarray(point, float) - p2)}

    def _detach(self):
        self.data.eq_active[self.weld] = 0
        self.held = None

    # ---------------------------------------------------------------- the skills
    def grasp(self, point, approach=(0, 0, -1), axis=None, grip='power', dry_run=False):
        if self.held:
            raise SkillError('already holding the tool: release() first')
        if grip not in ('power', 'pinch'):
            raise SkillError("grip is 'power' (whole hand wraps around) or 'pinch' (thumb against index + middle tips)")
        point = np.asarray(point, float).reshape(3)
        a = unit(approach)
        pt, Rt = self.tool_frame()
        P = self._tool_points()
        dist = np.linalg.norm(P - point, axis=1)
        if dist.min() > POINT_TOL:
            raise SkillError(f'the point is not on the {self.record["tool"]["name"]}: nearest tool surface is '
                             f'{dist.min() * 100:.1f} cm away')
        ax = Rt[:, 0] if axis is None else unit(axis)
        y = ax - a * (ax @ a)
        if np.linalg.norm(y) < 0.2:
            raise SkillError('axis is (nearly) parallel to the approach: the fingers must wrap around a line across the approach')
        y = unit(y)
        near = P[np.linalg.norm(np.cross(P - point, y), axis=1) < 0.02]      # the tool's cross-section around the wrap line
        reach = float(max(0.0, ((point - near) @ a).max())) if len(near) else 0.01   # how far it sticks out toward the palm
        width = float(np.ptp((near - point) @ np.cross(a, y))) if len(near) else 0.0
        if grip == 'power':
            local = np.array([reach + PALM_GAP, 0.0, GRASP_Z['power']])
        else:       # the pinch squeezes across the middle of the tool's cross-section under the given surface point
            depth = float(np.mean([((near - point) @ a).min(), ((near - point) @ a).max()])) if len(near) else 0.0
            point = point + a * depth
            local = self.pinch_local.copy()
        if width > 0.11:
            raise SkillError(f'too wide to grasp there: the tool is {width * 100:.0f} cm across the hand (the hand closes around '
                             f'at most 11 cm)')
        best, err = None, None
        for sgn in (1, -1):
            Rp = np.column_stack([a, sgn * y, np.cross(a, sgn * y)])
            pg = point - Rp @ local
            pre = pg - a * PRE_M
            try:
                path = self._line(pre, Rp) + self._line(pg, Rp, pre, Rp)
                qs = self._plan(path)
                best = (Rp, pg, pre, qs, len(self._line(pre, Rp)))
                break
            except SkillError as e:
                err = e
        if best is None:
            raise err
        Rp, pg, pre, qs, n_pre = best
        if dry_run:
            return {'ok': True, 'palm_at_grasp': [round(float(v), 4) for v in pg]}
        self._hand('open' if grip == 'power' else 'pinch_pre', 0.4)
        self._exec(qs[:n_pre], self._path_time(self._line(pre, Rp), 0.25, 90))
        self._exec(qs[n_pre:], PRE_M / 0.08)
        self._hand(grip, 0.8)
        parts, force = self.touching()
        gp = self.palm()[0] + self.palm()[1] @ local      # the grasp centre after closing
        gap = float(np.linalg.norm(self._tool_points() - gp, axis=1).min())
        # held: the hand touches the tool and the tool is still at the grasp centre (an assisted grasp: the model chooses
        # where and how, the fingers' exact contact is not the test)
        ok = len(parts) >= 2 or (bool(parts) and gap <= HOLD_GAP)
        if not ok:
            self._hand('open', 0.4)
            back = self._plan(self._line(pre, Rp))
            self._exec(back, 0.6)
            why = 'did not touch the tool' if not parts else f'the tool is not between the fingers ({gap * 100:.1f} cm from the grasp centre)'
            return {'held': False, 'reason': f'the hand closed but {why}',
                    'touching': parts}
        self._attach(point)
        return {'held': True, 'touching': parts, 'grip_force_N': round(force, 1),
                'held_at_tool_frame': [round(float(v), 4) for v in self.held['tool_local']]}

    def move(self, to, tool_point=None, speed=0.15, dry_run=False):
        to = np.asarray(to, float).reshape(3)
        speed = float(min(max(speed, 0.01), SPEED_MAX))
        p, Rp = self.tgt
        if tool_point is None:
            src = self.grasp_point()
        else:
            if not self.held:
                raise SkillError('tool_point needs the tool in hand: grasp it first (or move the hand with tool_point=None)')
            pt, Rt = self.tool_frame()
            src = pt + Rt @ np.asarray(tool_point, float).reshape(3)
        p1 = p + (to - src)
        poses = self._line(p1, Rp)
        qs = self._plan(poses)
        if dry_run:
            return {'ok': True, 'palm_end': [round(float(v), 4) for v in poses[-1][0]]}
        self._exec(qs, self._path_time(poses, speed, DPS_MAX))
        return self._after()

    def rotate(self, axis, degrees, about=None, speed=45.0, dry_run=False):
        degrees = float(degrees)
        if not np.isfinite(degrees) or abs(degrees) > 360:
            raise SkillError('degrees must be a number in [-360, 360]')
        speed = float(min(max(speed, 1.0), DPS_MAX))
        ax = unit(axis)
        c = self.grasp_point() if about is None else np.asarray(about, float).reshape(3)
        p, Rp = self.tgt
        n = max(1, int(math.ceil(abs(degrees) / STEP_DEG)))
        poses = []
        for k in range(1, n + 1):
            Rk = rot_about(ax, degrees * k / n)
            poses.append((c + Rk @ (p - c), Rk @ Rp))
        qs = self._plan(poses)
        if dry_run:
            return {'ok': True, 'palm_end': [round(float(v), 4) for v in poses[-1][0]]}
        self._exec(qs, max(0.2, abs(degrees) / speed))
        return self._after()

    def release(self):
        if not self.held:
            self._hand('open', 0.4)
            return self._after()
        self._detach()
        self._hand('open', 0.4)
        p, Rp = self.tgt
        try:
            back = self._plan(self._line(p - Rp[:, 0] * 0.06, Rp))
            self._exec(back, 0.5)
        except SkillError:
            pass
        return self._after()

    def _after(self):
        parts, force = self.touching()
        return {'holding': bool(self.held), 'touching': parts, 'palm_pose': self.palm_pose(), 'tool_pose': self.tool_pose(),
                'grasp_point': [round(float(v), 4) for v in self.grasp_point()]}

    def _tool_points(self):
        return np.vstack([geom_points(self.model, self.data, g) for g in self.tool_geoms])

    def hand_state(self):
        parts, force = self.touching()
        return {'palm_pose': self.palm_pose(), 'grasp_point': [round(float(v), 4) for v in self.grasp_point()],
                'holding': bool(self.held), 'held_at_tool_frame': ([round(float(v), 4) for v in self.held['tool_local']]
                                                                   if self.held else None),
                'touching': parts, 'grip_force_N': round(force, 1), 'fingertips': self.fingertips()}

    def reset(self):
        self.held = None
        self.data.eq_active[self.weld] = 0
        self.tgt = (np.array(R.FLOAT_HOME[0], float), self._R(R.FLOAT_HOME[1]))
        self._drive(*self.tgt)
        super().reset()

    @staticmethod
    def _R(q):
        Rm = np.zeros(9)
        mujoco.mju_quat2Mat(Rm, np.asarray(q, float))
        return Rm.reshape(3, 3)
