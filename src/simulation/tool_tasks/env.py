"""The R3-3 simulation: plays the submitted joint rows (iiwa + Sharpa, or Franka) in MuJoCo and runs the judge.

The episode ends on success, when the tool falls off the table, at done(), or when the robot time is used up.
"""
from __future__ import annotations

import math
import os

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from . import robots as R  # noqa: E402
from . import scenes as S  # noqa: E402
from .judges import Judge  # noqa: E402
from .mechanics import geom_points  # noqa: E402

CHECK_EVERY = 25               # physics steps (0.05 s) between judge checks
HOLD_OK_S = 1.0                # a success must still hold this long later
SIM_BUDGET_S = 600.0           # robot time per episode
MAX_CHUNK_S = 10.0
MAX_DT = 0.5
SETTLE_S = 0.3                 # the last row is held this long after a chunk
W, H = 1200, 800
CAMERAS = ('wide', 'top')
PARTS = ('palm', 'thumb', 'index', 'middle', 'ring', 'pinky')
FRANKA_PARTS = ('hand', 'left_finger', 'right_finger')


def robot_of(record):
    return 'franka' if str(record.get('embodiment', '')).startswith('franka') else 'sharpa'


def quat_wxyz(Rm):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(Rm, float).reshape(-1))
    return [round(float(v), 5) for v in q]


def mat_from_quat(q):
    Rm = np.zeros(9)
    mujoco.mju_quat2Mat(Rm, np.asarray(q, float))
    return Rm.reshape(3, 3)


class ToolEnv:
    BUILD_KW = {}            # extra scenes.build arguments (SkillEnv: the floating hand + the grasp weld)

    def __init__(self, record):
        self.record = record
        self.scene = record['scene']
        self.robot = robot_of(record)
        self.model, self.info = S.build(self.scene, self.robot, **self.BUILD_KW)
        m = self.model
        self.data = mujoco.MjData(m)
        self.arm = R.FloatArm(m) if self.BUILD_KW.get('float_hand') else R.Arm(m, self.robot)
        self.dt = float(m.opt.timestep)
        self.return_on_fall = bool(record.get('tool_returns_on_fall'))   # a fallen tool is put back at its start pose
        if self.robot == 'franka':
            self._init_franka()
            return
        for g in range(m.ngeom):                       # the hand's pad friction
            if 'left_' in m.body(m.geom_bodyid[g]).name and m.geom_contype[g]:
                m.geom_friction[g, 0] = R.HAND_MU
        self.hand_act = [i for i in range(m.nu) if 'left_' in m.actuator(i).name]
        self.hand_names = [R.short(m.actuator(i).name).removesuffix('_ctrl') for i in self.hand_act]
        for i, n in zip(self.hand_act, self.hand_names):
            m.actuator_forcelimited[i] = 1
            m.actuator_forcerange[i] = (-R.SHARPA_EFFORT[n], R.SHARPA_EFFORT[n])
        self.hand_qadr = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]]) for i in self.hand_act]
        self.hand_dadr = [int(m.jnt_dofadr[m.actuator_trnid[i, 0]]) for i in self.hand_act]
        hand_range = [[float(v) for v in m.jnt_range[m.actuator_trnid[i, 0]]] for i in self.hand_act]
        self.layout = [f'iiwa_joint{i}' for i in range(1, 8)] + self.hand_names
        self.lo = np.array(list(self.arm.lo) + [r[0] for r in hand_range])
        self.hi = np.array(list(self.arm.hi) + [r[1] for r in hand_range])
        self.act_index = list(self.arm.act) + self.hand_act
        self.part_geoms = {p: set() for p in PARTS}
        for g in range(m.ngeom):
            b = m.body(m.geom_bodyid[g]).name
            if 'left_' not in b or not m.geom_contype[g]:
                continue
            n = R.short(b)
            part = 'palm' if n.startswith('hand') else next((p for p in PARTS[1:] if n.startswith(p)), None)
            if part:
                self.part_geoms[part].add(g)
        # fingertips: the distal-phalanx collision point farthest from the phalanx's joint, fixed in that body's frame
        d0 = mujoco.MjData(m)
        mujoco.mj_forward(m, d0)
        self.tips = {}
        for f in PARTS[1:]:
            b = m.body(f'iiwa_palmleft_{f}_DP').id
            P = np.vstack([geom_points(m, d0, g) for g in range(m.ngeom) if m.geom_bodyid[g] == b])
            L = (P - d0.xpos[b]) @ d0.xmat[b].reshape(3, 3)
            self.tips[f] = (b, L[np.argmax(np.linalg.norm(L, axis=1))])
        self.act_scale = np.ones(len(self.layout))
        self._init_common()

    def _init_franka(self):
        """7 arm joints + the gripper (one tendon actuator; ctrl = per-finger travel = opening / 2)"""
        m, arm = self.model, self.arm
        p = R.ROBOTS['franka']['prefix']
        self.part_geoms = {q: {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == p + q and m.geom_contype[g]}
                           for q in FRANKA_PARTS}
        for gs in self.part_geoms.values():          # the pads' friction, as the Sharpa hand's
            for g in gs:
                m.geom_friction[g, 0] = R.HAND_MU
        self.hand_act, self.hand_names, self.tips = [arm.grip], ['gripper'], {}
        self.hand_qadr, self.hand_dadr = list(arm.fq), [int(m.jnt_dofadr[m.joint(p + f'finger_joint{i}').id]) for i in (1, 2)]
        self.layout = [f'panda_joint{i}' for i in range(1, 8)] + ['gripper']
        self.lo = np.array(list(arm.lo) + [0.0])
        self.hi = np.array(list(arm.hi) + [R.PANDA_OPEN])
        self.act_index = list(arm.act) + [arm.grip]
        self.act_scale = np.array([1.0] * 7 + [0.5])  # the gripper row value is the opening; its actuator takes one finger's travel
        self._init_common()

    def _init_common(self):
        m = self.model
        self.judge = Judge(self.scene, m, self.info)
        self.tool = self.judge.tool
        self.tool_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in self.judge.tool_bodies and m.geom_contype[g]}
        self.renderer = mujoco.Renderer(m, H, W)
        self.cams = [k for k in S.CAMS if k in CAMERAS]
        self.ctrl = np.zeros(m.nu)
        self.t, self.n_chunks, self.result, self.clipped = 0.0, 0, None, 0

    # ---------------------------------------------------------------- stepping / rendering
    def _step(self):
        self.data.ctrl[:] = self.ctrl
        mujoco.mj_step(self.model, self.data)
        for h in self.judge.hooks:
            h(self.data)
        self.t += self.dt

    def rgb(self, cam='wide'):
        if self.judge.surface is not None:
            self.judge.surface.upload(self.renderer)
        self.renderer.update_scene(self.data, camera=cam)
        return np.array(self.renderer.render(), dtype=np.uint8)

    def depth(self, cam='wide'):
        r = self.renderer
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=cam)
        d = np.array(r.render(), dtype=np.float32)
        r.disable_depth_rendering()
        d[~np.isfinite(d) | (d > 5.0)] = 0.0
        return d

    def close(self):
        self.renderer.close()

    # ---------------------------------------------------------------- readouts
    def q(self):
        d = self.data
        if self.robot == 'franka':
            return np.concatenate([d.qpos[self.arm.qadr], [d.qpos[self.hand_qadr].sum()]])
        return np.concatenate([d.qpos[self.arm.qadr], d.qpos[self.hand_qadr]])

    def qdot(self):
        d = self.data
        if self.robot == 'franka':
            return np.concatenate([d.qvel[self.arm.dadr], [d.qvel[self.hand_dadr].sum()]])
        return np.concatenate([d.qvel[self.arm.dadr], d.qvel[self.hand_dadr]])

    def palm_pose(self, d=None):
        """the end effector's pose: the Sharpa palm body / the Panda TCP site"""
        p, Rm = self.arm.ee(self.data if d is None else d)
        return [round(float(v), 4) for v in p] + quat_wxyz(Rm)

    def contacts(self):
        """per hand part: touching the tool; and the total normal force (N) between the hand and the tool"""
        d, m = self.data, self.model
        touch = {p: 0 for p in self.part_geoms}
        f6, tot = np.zeros(6), 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = int(c.geom1), int(c.geom2)
            if (a in self.tool_geoms) == (b in self.tool_geoms):
                continue
            other = b if a in self.tool_geoms else a
            for p, gs in self.part_geoms.items():
                if other in gs:
                    touch[p] = 1
                    mujoco.mj_contactForce(m, d, i, f6)
                    tot += abs(float(f6[0]))
                    break
        return touch, tot

    def proprio(self):
        touch, tot = self.contacts()
        if self.robot == 'franka':
            return {'joint_pos': [round(float(v), 4) for v in self.q()], 'joint_vel': [round(float(v), 3) for v in self.qdot()],
                    'tcp_pose': self.palm_pose(), 'tool_pose': self.tool_pose(), 'contact': touch, 'tool_force_N': round(tot, 2)}
        return {'joint_pos': [round(float(v), 4) for v in self.q()], 'joint_vel': [round(float(v), 3) for v in self.qdot()],
                'palm_pose': self.palm_pose(), 'fingertips': self.fingertips(), 'tool_pose': self.tool_pose(),
                'contact': touch, 'tool_force_N': round(tot, 2)}

    def tool_pose(self):
        d = self.data
        return [round(float(v), 4) for v in d.xpos[self.tool]] + quat_wxyz(d.xmat[self.tool])

    def fingertips(self, d=None):
        d = self.data if d is None else d
        return {f: [round(float(v), 4) for v in d.xpos[b] + d.xmat[b].reshape(3, 3) @ off] for f, (b, off) in self.tips.items()}

    def _box(self, d, body):
        """world axis-aligned box of a body's geoms: centre + size (m)"""
        b = self.model.body(body).id
        P = np.vstack([geom_points(self.model, d, g) for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == b])
        lo, hi = P.min(0), P.max(0)
        return {'centre': [round(float(v), 4) for v in (lo + hi) / 2], 'size': [round(float(v), 4) for v in hi - lo]}

    def situation(self):
        """observation['objects']: where the scene's objects are and the state that matters for how to do the task
        (never progress or thresholds)"""
        m, d, sc, P = self.model, self.data, self.scene, self.info['props']
        r4 = lambda v: [round(float(x), 4) for x in v]  # noqa: E731
        top = lambda body: float(max(self._box(d, body)['centre'][2] + self._box(d, body)['size'][2] / 2, 0))  # noqa: E731
        if sc == 'sweep':
            b = P['bin']
            return {'trash_pieces': [r4(d.xpos[m.body(n).id]) for n in P['debris']['names']],
                    'trash_can': {'opening_centre': r4([*b['xy'], b['h']]), 'opening_radius_m': b['r'],
                                  'note': 'on the floor beside the table; its rim is just below the table top'}}
        if sc == 'hammer':
            nb = m.body('nail').id
            return {'block': self._box(d, 'block'), 'nail_head_top': r4([*d.xpos[nb][:2], top('nail')])}
        if sc == 'pull':
            nb, N = m.body('nail').id, P['nail']
            return {'block': self._box(d, 'block'), 'nail_head_top': r4([*d.xpos[nb][:2], top('nail')]),
                    'nail_head_diameter_m': round(2 * N['head_r'], 4), 'nail_shank_diameter_m': round(2 * N['shaft_r'], 4)}
        if sc == 'stir':
            bw = m.body('bowl').id
            red = [d.xpos[m.body(n).id] for n, s in P['bead']['names'] if s == 0]
            yel = [d.xpos[m.body(n).id] for n, s in P['bead']['names'] if s == 1]
            return {'bowl': {'centre_bottom': r4(d.xpos[bw]), 'rim_radius_m': P['bowl']['r_top'], 'depth_m': P['bowl']['h']},
                    'red_pieces': [r4(p) for p in red], 'yellow_pieces': [r4(p) for p in yel]}
        if sc == 'wipe':
            sp = P['spill']
            return {'spill': {'centre': r4([*sp['spill_xy'], sp['z']]), 'radius_m': sp['spill_r'],
                              'note': 'a blob on the table top; what is left of it shows in the camera images'}}
        if sc in ('draw', 'erase'):
            cv = P['whiteboard']['canvas']
            out = {'whiteboard': {'writing_surface_centre': r4([*cv['xy'], cv['z']]), 'writing_surface_size_m': [cv['w'], cv['h']]}}
            if sc == 'draw':
                out['marker_cap'] = r4(d.xpos[m.body('marker_cap').id])
            else:
                out['drawn_circle'] = {'centre': r4([*cv['xy'], cv['z']]), 'radius_m': 0.06, 'line_width_m': 0.005}
            return out
        if sc == 'pan':
            st = P['stove']
            food = [d.xpos[m.body(n).id] for n, _ in P['food']['names']]
            return {'stove': {**self._box(d, 'stove'), 'burner_centre': r4([*st['burner_xy'], st['top']]), 'burner_radius_m': st['burner_r']},
                    'food_pieces': [r4(p) for p in food]}
        if sc == 'screw':
            s = m.body('screw').id
            slot = d.xmat[s].reshape(3, 3)[:, 0]
            return {'block': self._box(d, 'sblock'), 'screw_head_top': r4([*d.xpos[s][:2], top('screw')]),
                    'screw_slot_direction': r4([slot[0], slot[1], 0.0]),
                    'note': 'a right-hand thread: turning it clockwise seen from above drives it in'}
        if sc == 'flip':
            g, pc = P['griddle'], m.body('pancake').id
            return {'griddle': {'top_centre': r4([*g['xy'], g['top']]), 'size_m': g['size']},
                    'pancake': {'centre': r4(d.xpos[pc]), 'radius_m': P['pancake']['r'], 'thickness_m': P['pancake']['h'],
                                'raw_side_normal': r4(d.xmat[pc].reshape(3, 3)[:, 2])}}
        return {}

    # ---------------------------------------------------------------- kinematics (stateless: scratch data)
    def fk(self, q):
        """Sharpa: 7 arm joints -> the palm pose; all 29 joints -> also the fingertips. Franka: 7 (or 8) -> the TCP pose"""
        m, d = self.model, self.arm.d
        q = np.asarray(q, float).reshape(-1)
        if self.robot == 'franka':
            d.qpos[self.arm.qadr] = q[:7]
            mujoco.mj_kinematics(m, d)
            pose = self.palm_pose(d)
            return {'pos': pose[:3], 'quat_wxyz': pose[3:]}
        d.qpos[self.arm.qadr] = q[:7]
        if len(q) >= 29:
            d.qpos[self.hand_qadr] = q[7:29]
        mujoco.mj_kinematics(m, d)
        out = {'pos': [round(float(v), 4) for v in d.xpos[self.arm.body]], 'quat_wxyz': quat_wxyz(d.xmat[self.arm.body])}
        if len(q) >= 29:
            out['fingertips'] = self.fingertips(d)
        return out

    def ik(self, pos, quat, q0=None):
        q0 = np.asarray(q0 if q0 is not None else self.q()[:7], float)
        if not (np.isfinite(np.asarray(pos, float)).all() and np.isfinite(np.asarray(quat, float)).all() and np.isfinite(q0).all()):
            raise ValueError('ik: pos, quat_wxyz and q0 must be finite numbers')
        q, e_mm, e_deg = self.arm.ik(np.asarray(pos, float), mat_from_quat(quat), q0)
        return {'q_arm': [round(float(v), 4) for v in q], 'pos_err_mm': round(e_mm, 2), 'rot_err_deg': round(e_deg, 2)}

    # ---------------------------------------------------------------- the episode
    @property
    def over(self):
        return self.result is not None

    def reset(self):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[self.arm.qadr] = self.arm.home_q
        self.ctrl[:] = 0.0
        if self.robot == 'franka':                     # the gripper starts fully open
            d.qpos[self.hand_qadr] = R.PANDA_OPEN / 2
            self.ctrl[self.arm.grip] = R.PANDA_OPEN / 2
        else:
            for i, n in zip(self.hand_act, self.hand_names):
                self.ctrl[i] = R.SHARPA_PRESHAPE.get(n, 0.0)
                d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]] = self.ctrl[i]
        self.ctrl[self.arm.act] = self.arm.home_q
        self.judge.setup(d)
        self.t, self.result, self.n_chunks, self.clipped = 0.0, None, 0, 0
        self.violations, self.events = [], []
        for _ in range(int(round(0.5 / self.dt))):
            self._step()
        ja = m.body_jntadr[self.tool]
        self.tool_qadr, self.tool_dadr = int(m.jnt_qposadr[ja]), int(m.jnt_dofadr[ja])
        self.tool_start = d.qpos[self.tool_qadr:self.tool_qadr + 7].copy()
        self.n_returns = 0

    def _return_tool(self):
        """the tool fell off the table: put it back at its start pose, at rest"""
        m, d = self.model, self.data
        d.qpos[self.tool_qadr:self.tool_qadr + 7] = self.tool_start
        d.qvel[self.tool_dadr:self.tool_dadr + 6] = 0.0
        mujoco.mj_forward(m, d)
        self.n_returns += 1
        self.events.append({'time_s': round(self.t, 2), 'tool_returned': f'the {self.judge.tool_name} fell off the table and was put '
                                                                        f'back where it started (return {self.n_returns})'})

    def _end(self, success, reason):
        st = self.judge.status(self.data, final=True)
        self.result = {'success': bool(success), 'reason': reason, 'score': round(float(st['score']), 3), 'detail': st['detail']}

    def _check(self):
        """-> True when the episode ended"""
        d = self.data
        self.judge.hand_check(d)
        if self.return_on_fall and d.xpos[self.tool][2] < S.T - 0.10:
            self._return_tool()
        why = self.judge.failure(d)
        if why and 'fell off' in why:
            self._end(False, why)
            return True
        if why and why not in self.violations:         # a forbidden hand contact is recorded, not ended on
            self.violations.append(why)
            self.events.append({'time_s': round(self.t, 2), 'violation': why})
        if self.t >= SIM_BUDGET_S:
            self._end(False, 'robot time used up')
            return True
        if self.scene != 'draw' and self.judge.status(d)['success']:
            hold = self.ctrl[self.act_index].copy()
            self._run(lambda _: hold, int(round(HOLD_OK_S / self.dt)), check=False)
            if self.judge.status(d)['success']:
                self._end(True, 'task accomplished')
                return True
        return False

    def _run(self, targets, n_steps, check=True):
        for k in range(n_steps):
            self.ctrl[self.act_index] = targets(k)
            self._step()
            if check and k % CHECK_EVERY == 0 and self._check():
                return k + 1
        return n_steps

    def submit(self, rows, dt=0.02, interpolate='linear'):
        self.n_chunks += 1
        rows = np.asarray(rows, float)
        err = None
        if self.over:
            err = 'the episode is over'
        elif rows.ndim != 2 or rows.shape[1] != len(self.layout):
            err = f'rows must be an array of shape (T, {len(self.layout)}) in the layout order'
        elif not np.isfinite(rows).all():
            err = 'rows contain NaN or inf'
        dt = float(dt)
        if err is None and (dt <= 0 or dt > MAX_DT or abs(dt / self.dt - round(dt / self.dt)) > 1e-6):
            err = f'dt must be a multiple of {self.dt} s and at most {MAX_DT} s'
        if err is None and len(rows) * dt > MAX_CHUNK_S:
            err = f'a chunk covers at most {MAX_CHUNK_S:g} s (rows x dt)'
        if err is None and interpolate not in ('linear', 'hold'):
            err = "interpolate is 'linear' or 'hold'"
        played, clipped = 0, 0
        if err is None and len(rows):
            clipped = int(((rows < self.lo) | (rows > self.hi)).sum())
            rows = np.clip(rows, self.lo, self.hi) * self.act_scale      # layout units -> actuator targets (Panda gripper: / 2)
            self.clipped += clipped
            per = int(round(dt / self.dt))
            q_now = self.ctrl[self.act_index].copy()

            def target(step):
                i, s = divmod(step, per)
                a = rows[i - 1] if i >= 1 else q_now
                b = rows[i]
                return b if interpolate == 'hold' else a + (b - a) * ((s + 1) / per)
            played = self._run(target, per * len(rows))
            if not self.over:
                self._run(lambda _: rows[-1], int(round(SETTLE_S / self.dt)))
        return {'rows': int(len(rows)) if rows.ndim == 2 else 0,
                'executed_rows': int(math.ceil(played / max(1, int(round(dt / self.dt))))) if err is None else 0,
                'clipped': clipped, 'error': err}

    def done(self):
        """the agent is finished: judged now (final), the episode ends"""
        if self.over:
            return self.result
        st = self.judge.status(self.data, final=True)
        self._end(bool(st['success']), 'task accomplished' if st['success'] else 'not accomplished at done()')
        return self.result
