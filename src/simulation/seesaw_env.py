"""R3-1 Seesaw balancing: each trial the model picks a box and a distance, a scripted Franka places it, and the
seesaw settles.

Success: level within 1 degree, within 10 trials.
"""
import functools
import json
import math
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from common import parse_action
from franka import Franka, Grasp, Planner, camera_xml, mat_to_quat, quat_to_mat

TASK = 'R3-1'
MAX_TRIALS = 10
BALANCED_DEG = 1.0
SETTLE_S = 4.0                 # free seesaw motion after each action
DT = 0.001
W, H = 1200, 800               # rendered image size
G = 9.81
PIVOT_Z = 0.20                 # axle height (plank centre line)
PLANK = dict(length=1.0, width=0.16, thick=0.008, mass=0.8)
WALL = dict(thick=0.008, height=0.05, mass=0.02)            # end walls
CW = dict(mass=12.0, depth=0.11, size=(0.14, 0.10, 0.07))   # counterweight below the axle: the seesaw self-levels
DAMPING = 1.0                  # axle damping (N m s / rad)
TOP_Z = PIVOT_Z + PLANK['thick'] / 2
GAP = 0.01                     # min clearance between boxes on the plank, and to the end wall
FLOOR_Y = 0.10                 # the candidate boxes wait in a row on the floor at this y
PLANK_MU = 0.001               # ~frictionless plank: each box's own friction decides (MuJoCo takes the larger)
FRANKA_BASE = ([0.20, 0.32, 0.0], -math.pi / 2)
CAMERA = dict(eye=[0.22, -1.40, 1.00], lookat=[0.22, 0.10, 0.14], fovy=45)
HOLD_S = 0.3                   # hold after each planned motion
WAIT_MAX_S = 5.0               # after a pick: wait (max) for the seesaw to stop swinging
PLACE_GAP = 0.0005             # box bottom above the plank when let go (m)
CLEAR = 0.05                   # carried box bottom above the highest point of the seesaw (m)
HOME_TOL = 0.03                # a box this far from its floor spot and on the floor fell off the seesaw (m)
DROP_TOL = 0.015               # box centre farther than half its size + this from the TCP = dropped (m)
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'

HISTORY_HEAD = 'Your earlier trials (angle_deg: + = right side down):'
FELL_NOTE = 'A box that fell off the seesaw has been put back in its floor spot; you can use it again.'


# ------------------------------------------------------------------------------------------------ scene
def scene_from_row(row):
    """the simulator scene from a data row: left box + candidate boxes (dims, mass, friction, floor spot), box colour"""
    s = row['scene']
    boxes = s['boxes']
    m = s['gt_masses_kg']
    return {'id': row['id'], 'rgb': s['rgb'],
            'left': {'name': 'L', 'dims_m': [round(d / 100, 4) for d in s['left_box']['dims_cm']], 'mass_kg': m['left box'],
                     'u_m': -round(s['left_box']['distance_cm'] / 100, 4)},
            'candidates': [{'name': b['name'], 'dims_m': [round(d / 100, 4) for d in b['dims_cm']], 'mass_kg': m[b['name']],
                            'mu': s['gt_mu'][b['name']], 'x_m': b['x_m']} for b in boxes]}


def floor_spot(b):
    return [b['x_m'], FLOOR_Y, b['dims_m'][2] / 2]


def u_range(length):
    """allowed centre distances on the right arm for a box this long along the plank"""
    return round(length / 2 + GAP, 4), round(PLANK['length'] / 2 - WALL['thick'] - length / 2 - GAP, 4)


@functools.lru_cache(maxsize=None)
def plank_body():
    """mass, COM and diagonal inertia (about the COM) of board + end walls + counterweight, origin at the axle"""
    P, Wl = PLANK, WALL
    parts = [(P['mass'], (0.0, 0, 0), (P['length'], P['width'], P['thick']))]
    for k in (-1, 1):
        parts.append((Wl['mass'], (k * (P['length'] / 2 - Wl['thick'] / 2), 0, P['thick'] / 2 + Wl['height'] / 2),
                      (Wl['thick'], P['width'], Wl['height'])))
    parts.append((CW['mass'], (0, 0, -CW['depth']), CW['size']))
    m = sum(p[0] for p in parts)
    com = [sum(p[0] * p[1][i] for p in parts) / m for i in range(3)]
    inertia = [0.0, 0.0, 0.0]
    for mi, (x, y, z), (a, b, h) in parts:
        d = (x - com[0], y - com[1], z - com[2])
        own = (mi * (b * b + h * h) / 12, mi * (a * a + h * h) / 12, mi * (a * a + b * b) / 12)
        inertia[0] += own[0] + mi * (d[1] ** 2 + d[2] ** 2)
        inertia[1] += own[1] + mi * (d[0] ** 2 + d[2] ** 2)
        inertia[2] += own[2] + mi * (d[0] ** 2 + d[1] ** 2)
    return m, com, inertia


def settled_deg(sc, us):
    """static equilibrium angle (deg) with the candidate boxes at us = {name: u} (used to plan the carry height)"""
    boxes = [sc['left']] + [dict(b, u_m=us[b['name']]) for b in sc['candidates'] if b['name'] in us]
    m, com, _ = plank_body()

    def torque(th_deg):
        t = math.radians(th_deg)
        arm = lambda x, z: x * math.cos(t) + z * math.sin(t)       # noqa: E731
        tau = m * arm(com[0], com[2])
        for b in boxes:
            tau += b['mass_kg'] * arm(b['u_m'], PLANK['thick'] / 2 + b['dims_m'][2] / 2)
        return G * tau
    hi = math.degrees(math.asin(min(1.0, (PIVOT_Z - PLANK['thick'] / 2) / (PLANK['length'] / 2))))   # an end on the floor
    lo = -hi
    if torque(hi) > 0:
        return hi
    if torque(lo) < 0:
        return lo
    a, b = lo, hi
    for _ in range(40):
        mid = (a + b) / 2
        if torque(mid) > 0:
            a = mid
        else:
            b = mid
    return (a + b) / 2


def _font(px):
    try:
        return ImageFont.truetype(FONT, px)
    except OSError:
        return ImageFont.load_default()


def write_textures(sc, d):
    """plain wooden plank (no scale marks) and one texture per box (letter on the candidates)"""
    L, Wd, ppm = PLANK['length'], PLANK['width'], 2000
    w, h = int(L * ppm), int(Wd * ppm)
    rng = np.random.default_rng(3)
    grain = (rng.normal(0, 4, (1, w)).repeat(h, 0) + rng.normal(0, 3, (h, w)))[..., None]
    tex = {'plank': str(d / 'plank.png')}
    Image.fromarray(np.clip(np.array([214, 190, 150], float) + grain, 0, 255).astype(np.uint8)).save(tex['plank'])
    for b in [sc['left']] + sc['candidates']:
        letter = '' if b is sc['left'] else b['name']
        im = Image.new('RGB', (256, 256), tuple(int(c * 255) for c in sc['rgb']))
        dr = ImageDraw.Draw(im)
        dr.rectangle([6, 6, 249, 249], outline=(235, 235, 230), width=6)
        if letter:
            f = _font(170)
            dr.text(((256 - dr.textlength(letter, font=f)) / 2, 22), letter, font=f, fill=(245, 245, 240))
        tex[b['name']] = str(d / f"box_{b['name']}.png")
        im.save(tex[b['name']])
    return tex


def scene_xml(sc, tex):
    P, Wl, pz = PLANK, WALL, PIVOT_Z
    half = P['length'] / 2
    m, com, inertia = plank_body()
    boxes, assets = [], []
    for b in [sc['left']] + sc['candidates']:
        n, (lx, ly, lz) = b['name'], b['dims_m']
        t = tex[n]
        assets.append(f'<texture name="t_{n}" type="cube" fileright="{t}" fileleft="{t}" fileup="{t}" filedown="{t}" '
                      f'filefront="{t}" fileback="{t}"/><material name="m_{n}" texture="t_{n}" specular="0.2"/>')
        pos = [b['u_m'], 0, TOP_Z + lz / 2] if b is sc['left'] else floor_spot(b)
        boxes.append(f'<body name="{n}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2] + 0.0005:.5f}"><freejoint name="{n}/free"/>'
                     f'<geom name="{n}/body" type="box" size="{lx / 2:.4f} {ly / 2:.4f} {lz / 2:.4f}" mass="{b["mass_kg"]}" '
                     f'material="m_{n}" friction="{b.get("mu", 1.0)} 0.005 0.0001"/></body>')
    wz = P['thick'] / 2 + Wl['height'] / 2
    walls = ''.join(f'<geom name="plank/wall_{s}" type="box" size="{Wl["thick"] / 2} {P["width"] / 2} {Wl["height"] / 2}" '
                    f'pos="{k * (half - Wl["thick"] / 2):.4f} 0 {wz:.4f}" material="wood"/>' for s, k in (('left', -1), ('right', 1)))
    py, foot = P['width'] / 2 + 0.03, 0.09
    leg, ang = math.hypot(foot, pz), math.degrees(math.atan2(foot, pz))
    stand = ''.join(f'<geom type="box" size="0.008 0.008 {leg / 2:.4f}" pos="{k * foot / 2:.4f} {s * py:.4f} {pz / 2:.4f}" '
                    f'euler="0 {-k * ang:.3f} 0" material="stand" contype="0" conaffinity="0"/>'
                    for k in (-1, 1) for s in (-1, 1))
    left = sc['left']['name']
    return f'''<mujoco model="{sc['id']}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{DT}" gravity="0 0 -{G}" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="10"/>
  <visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="8192"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.32 0.32 0.32"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.82 0.85 0.88" rgb2="0.46 0.50 0.55" width="256" height="256"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.77 0.75 0.71" rgb2="0.70 0.68 0.64" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="8 8"/>
    <texture name="board" type="2d" file="{tex['plank']}"/><material name="board" texture="board" specular="0.2"/>
    <material name="wood" rgba="0.70 0.58 0.42 1" specular="0.2"/>
    <material name="stand" rgba="0.30 0.32 0.36 1" specular="0.4"/>
    <material name="cw" rgba="0.20 0.21 0.23 1" specular="0.6" shininess="0.5"/>
    {''.join(assets)}
  </asset>
  <worldbody>
    <light name="key" pos="-0.8 -1.6 2.6" dir="0.3 0.6 -1" diffuse="0.72 0.72 0.72" castshadow="true"/>
    <light name="fill" pos="1.5 1.2 2.0" dir="-0.5 -0.3 -1" diffuse="0.28 0.28 0.28" castshadow="false"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" friction="0.8 0.005 0.0001"/>
    {stand}
    <geom type="cylinder" size="0.008 {py:.4f}" pos="0 0 {pz}" euler="{math.pi / 2} 0 0" material="stand" contype="0" conaffinity="0"/>
    <body name="plank" pos="0 0 {pz}">
      <joint name="pivot" type="hinge" axis="0 1 0" damping="{DAMPING}"/>
      <inertial pos="{com[0]:.5f} {com[1]:.5f} {com[2]:.5f}" mass="{m:.4f}" diaginertia="{inertia[0]:.5f} {inertia[1]:.5f} {inertia[2]:.5f}"/>
      <geom name="plank/board" type="box" size="{half} {P['width'] / 2} {P['thick'] / 2}" material="board" friction="{PLANK_MU} 0.005 0.0001"/>
      {walls}
      <geom type="box" size="0.006 0.006 {CW['depth'] / 2:.4f}" pos="0 0 {-CW['depth'] / 2:.4f}" material="stand" contype="0" conaffinity="0"/>
      <geom name="plank/counterweight" type="box" size="{CW['size'][0] / 2} {CW['size'][1] / 2} {CW['size'][2] / 2}" pos="0 0 {-CW['depth']}"
            material="cw" contype="0" conaffinity="0" mass="0"/>
    </body>
    {''.join(boxes)}
    {camera_xml('wide', **CAMERA)}
  </worldbody>
  <equality>
    <joint name="lock" joint1="pivot" polycoef="0 0 0 0 0" active="false" solref="0.01 1"/>
    <weld name="w_{left}" body1="plank" body2="{left}" active="false" solref="0.004 1"/>
  </equality>
</mujoco>'''


# ------------------------------------------------------------------------------------------------ environment
class SeesawEnv:
    """one running simulation: the plank angle, the boxes and the robot carry over from trial to trial"""

    def __init__(self, sc, out_dir):
        self.sc, self.out = sc, Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.robot = Franka(*FRANKA_BASE)
        with tempfile.TemporaryDirectory() as td:
            self.model = self.robot.build(scene_xml(sc, write_textures(sc, Path(td))))
        m = self.model
        self.data = mujoco.MjData(m)
        self.planner = Planner(self.robot, m, ik_opts=dict(iters=500, restarts=30))
        self.qa = m.jnt_qposadr[m.joint('pivot').id]
        self.va = m.jnt_dofadr[m.joint('pivot').id]
        self.lock = m.equality('lock').id
        self.left_weld = m.equality('w_' + sc['left']['name']).id
        self.boxes = {b['name']: b for b in sc['candidates']}
        self.names_all = [sc['left']['name']] + list(self.boxes)
        self.bid = {b: m.body(b).id for b in self.names_all}
        self.plank = m.body('plank').id
        self.dims = {b['name']: b['dims_m'] for b in [sc['left']] + sc['candidates']}     # along, across, height
        self.renderer = mujoco.Renderer(m, height=H, width=W)

    # ---------------------------------------------------------------- state
    def angle_deg(self):
        return float(math.degrees(self.data.qpos[self.qa]))

    def on_plank(self):
        """{box: u (m from the pivot along the plank)} for the candidate boxes resting on the plank"""
        out = {}
        R = self.data.xmat[self.plank].reshape(3, 3)
        for b in self.boxes:
            loc = R.T @ (self.data.xpos[self.bid[b]] - self.data.xpos[self.plank])
            h = PLANK['thick'] / 2 + self.dims[b][2] / 2
            if abs(loc[0]) <= PLANK['length'] / 2 and abs(loc[1]) <= PLANK['width'] / 2 + 0.02 and abs(loc[2] - h) < 0.02:
                out[b] = round(float(loc[0]), 4)
        return out

    def _weld_left(self):
        """weld the left box to the plank at their current relative pose"""
        b = self.sc['left']['name']
        m, d = self.model, self.data
        q1i, rel, rq = np.zeros(4), np.zeros(3), np.zeros(4)
        mujoco.mju_negQuat(q1i, d.xquat[self.plank])
        mujoco.mju_rotVecQuat(rel, d.xpos[self.bid[b]] - d.xpos[self.plank], q1i)
        mujoco.mju_mulQuat(rq, q1i, d.xquat[self.bid[b]])
        e = self.left_weld
        m.eq_data[e, :3] = 0
        m.eq_data[e, 3:6], m.eq_data[e, 6:10], m.eq_data[e, 10] = rel, rq, 1
        d.eq_active[e] = 1

    def _poses(self):
        return {b: (self.data.xpos[self.bid[b]].copy(), self.data.xquat[self.bid[b]].copy()) for b in self.names_all}

    def _tcp_gap(self, b):
        return float(np.linalg.norm(self.data.xpos[self.bid[b]] - self.robot.tcp(self.data)[0]))

    # ---------------------------------------------------------------- stepping
    def _step(self, qr, qdr=None):
        self.data.ctrl[self.robot.act] = self.robot.ctrl(qr, np.zeros(len(qr)) if qdr is None else qdr)
        mujoco.mj_step(self.model, self.data)

    def _settle(self, q_hold):
        """let the seesaw go: SETTLE_S of free motion with the robot holding still"""
        self.data.eq_active[self.lock] = 0
        for _ in range(int(round(SETTLE_S / DT))):
            self._step(q_hold)

    def _observe(self, trial, info=None):
        img = self.out / f'trial_{trial:02d}.png'
        self.renderer.update_scene(self.data, camera='wide')
        Image.fromarray(self.renderer.render()).save(img)
        th, on = self.angle_deg(), self.on_plank()
        return {'trial': trial, 'image': str(img), 'angle_deg': round(th, 2), 'balanced': abs(th) <= BALANCED_DEG,
                'on_plank_cm': {k: round(v * 100, 1) for k, v in on.items()}, 'on_floor': [b for b in self.boxes if b not in on],
                **(info or {})}

    def _plan(self, steps):
        """plan from the current robot configuration, with the plank at its current angle"""
        self.planner.q_world0[self.qa] = self.data.qpos[self.qa]
        return self.planner.plan(steps, self.robot.get_q(self.data), self._poses())

    def _run(self, plan, on_t=()):
        """follow the plan with the PD drives; on_t: [(plan time, fn)] called once when reached"""
        todo = sorted(on_t, key=lambda x: x[0])
        for i in range(int(round(plan.duration / DT))):
            tp = (i + 1) * DT
            while todo and tp >= todo[0][0]:
                todo.pop(0)[1]()
            self._step(*plan.sample(tp))
        for _, fn in todo:
            fn()
        q = plan.sample(plan.duration)[0]
        for _ in range(int(round(HOLD_S / DT))):
            self._step(q)
        return q

    def _wait_still(self, q_hold):
        """hold the robot still until the seesaw stops moving (or WAIT_MAX_S)"""
        for k in range(int(round(WAIT_MAX_S / DT))):
            self._step(q_hold)
            if k * DT > 0.5 and abs(math.degrees(self.data.qvel[self.va])) < 0.05:
                break

    def _teleport_home(self, b):
        j = self.model.jnt_qposadr[self.model.body_jntadr[self.bid[b]]]
        dj = self.model.jnt_dofadr[self.model.body_jntadr[self.bid[b]]]
        self.data.qpos[j:j + 3], self.data.qpos[j + 3:j + 7] = floor_spot(self.boxes[b]), [1, 0, 0, 0]
        self.data.qvel[dj:dj + 6] = 0
        mujoco.mj_forward(self.model, self.data)

    def _fallen(self):
        """candidate boxes on the floor away from their floor spot (slid off the plank)"""
        floor = self.model.geom('floor').id
        out = []
        for b in self.boxes:
            if np.linalg.norm(self.data.xpos[self.bid[b]] - np.asarray(floor_spot(self.boxes[b]))) <= HOME_TOL:
                continue
            gs = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.bid[b]}
            if any({c.geom1, c.geom2} & gs and floor in (c.geom1, c.geom2) for c in self.data.contact[:self.data.ncon]):
                out.append(b)
        return out

    def _reset_fingers(self):
        """fingers that closed on nothing pass each other and lock: set them open"""
        r = self.robot
        for i in r.finger_cols:
            self.data.qpos[r.qadr[i]], self.data.qvel[r.dadr[i]] = r.finger_cmd(False), 0
        mujoco.mj_forward(self.model, self.data)

    def z_carry(self, b):
        """carry height of box b's centre: its bottom clears the higher plank end and the tallest thing on the plank by
        CLEAR, at the current angle and at the angle the seesaw swings to once b is off it"""
        on = self.on_plank()
        after = math.radians(settled_deg(self.sc, {k: v for k, v in on.items() if k != b}))
        th = max(abs(float(self.data.qpos[self.qa])), abs(after))
        top = PIVOT_Z + PLANK['length'] / 2 * math.sin(th) + PLANK['thick'] / 2 + max([WALL['height']] + [self.dims[x][2] for x in on if x != b])
        return top + CLEAR + self.dims[b][2] / 2

    def _pick_steps(self, b):
        """grasp along the box's own -z (top-down on the floor, along the plank normal on the plank), then up"""
        s = self.dims[b][2]
        p, q = self._poses()[b]
        R = quat_to_mat(q)
        tcp = p + R[:, 2] * (s / 2 - min(0.018, s / 2 - 0.004))
        return [{'op': 'grasp', 'grasp': Grasp(list(tcp), list(-R[:, 2]), list(R[:, 1]), obj=b)},
                {'op': 'lift', 'obj': b, 'dz': self.z_carry(b) - p[2]}]

    def _place_steps(self, b, a):
        """carry box b to the plank spot u at the current angle (or to its floor spot for remove) and let go"""
        if a['action'] == 'remove':
            c, q = np.array(floor_spot(self.boxes[b])) + [0, 0, 0.003], np.array([1.0, 0, 0, 0])
        else:
            R = self.data.xmat[self.plank].reshape(3, 3)
            c = self.data.xpos[self.plank] + R @ [a['u'], 0, PLANK['thick'] / 2 + self.dims[b][2] / 2 + PLACE_GAP]
            q = mat_to_quat(R)
        above = c + [0, 0, max(0.0, self.z_carry(b) - c[2])]
        p = self.data.xpos[self.bid[b]]
        up = [p[0], p[1], max(p[2], self.z_carry(b))]
        return [{'op': 'attach', 'obj': b}, {'op': 'move', 'obj': b, 'pos': up, 'label': 'up'},
                {'op': 'move', 'obj': b, 'pos': list(above), 'quat': list(q)},
                {'op': 'move', 'obj': b, 'pos': list(c), 'speed': 0.05, 'label': 'lower'},
                {'op': 'release'}, {'op': 'retreat', 'dist': 0.10}, {'op': 'home'}]

    def _check(self, a):
        """the action normalised ({'action', 'box', 'u'}), or why it cannot be done"""
        if not isinstance(a, dict):
            return 'the reply is not a JSON object'
        act = str(a.get('action', '')).strip().lower()
        box = str(a.get('box', '')).strip().upper()
        if act not in ('add', 'move', 'remove'):
            return f'unknown action {a.get("action")!r} (add, move or remove)'
        if box not in self.boxes:
            return f'unknown box {a.get("box")!r} (one of {", ".join(self.boxes)})'
        on = self.on_plank()
        if act == 'add' and box in on:
            return f'box {box} is already on the seesaw (use move)'
        if act in ('move', 'remove') and box not in on:
            return f'box {box} is not on the seesaw'
        if act == 'remove':
            return {'action': act, 'box': box}
        try:
            u = float(a.get('distance_cm')) / 100
        except (TypeError, ValueError):
            return 'distance_cm missing or not a number'
        lo, hi = u_range(self.dims[box][0])
        if not lo - 1e-9 <= u <= hi + 1e-9:
            return f'box {box} does not fit on the right side at {u * 100:g} cm from the centre'
        hit = next((k for k, v in on.items() if k != box and abs(v - u) < (self.dims[k][0] + self.dims[box][0]) / 2 + GAP), None)
        if hit:
            return f'box {box} at {u * 100:.1f} cm would overlap box {hit} already on the seesaw'
        return {'action': act, 'box': box, 'u': u}

    # ---------------------------------------------------------------- API
    def reset(self):
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        self.robot.set_q(d, self.robot.home)
        d.eq_active[:] = 0
        mujoco.mj_forward(m, d)
        self._weld_left()                                  # the left box stays where it is
        self.trial = 0
        for _ in range(int(round(0.3 / DT))):              # the robot settles at home, the seesaw held level
            d.eq_active[self.lock] = 1
            self._step(self.robot.home)
        self._settle(self.robot.home)
        return self._observe(0)

    def _failed(self, plan, q_hold):
        self._settle(q_hold)
        return self._observe(self.trial, {'error': 'the robot could not do it: ' + '; '.join(plan.warnings)[:300]})

    def step(self, action):
        """one trial; returns the observation (image, settled angle, balanced, error, fell_off)"""
        self.trial += 1
        a = self._check(action)
        if isinstance(a, str):
            return self._observe(self.trial, {'error': a})
        b = a['box']
        u_before = self.on_plank().get(b)
        # 1. pick (off the floor or off the tilted plank); taking a box off lets the seesaw swing: wait until still
        plan = self._plan(self._pick_steps(b))
        if not plan.ok:
            return self._failed(plan, self.robot.get_q(self.data))
        q = self._run(plan)
        self._wait_still(q)
        gap = self._tcp_gap(b)
        if gap > max(self.dims[b]) / 2 + DROP_TOL:      # knocked out of the hand: back to its floor spot
            self._teleport_home(b)
            self._reset_fingers()
            plan_h = self._plan([{'op': 'home'}])
            q = self._run(plan_h) if plan_h.ok else q
            self._settle(q)
            fail = a['action'] != 'remove'
            return self._observe(self.trial, {'robot_failure': fail, 'error': f'the robot dropped box {b} while picking it '
                                              'up (put back on the floor)' if fail else None})
        # 2. place, planned at the angle the seesaw has now; if the spot cannot be reached, the box goes back
        back = {'action': 'remove', 'box': b} if a['action'] == 'add' else {'action': 'move', 'box': b, 'u': u_before}
        for alt in (a, back):
            plan2 = self._plan(self._place_steps(b, alt))
            if plan2.ok:
                break
        if not plan2.ok:
            return self._failed(plan2, q)
        not_done = None if alt is a else f'the robot could not reach that spot and put box {b} back'
        dropped = []

        def let_go():
            gap = self._tcp_gap(b)
            if gap > max(self.dims[b]) / 2 + DROP_TOL:
                dropped.append(round(gap, 3))
        q = self._run(plan2, [(next(t for t, lb in plan2.events if lb == 'release'), let_go)])
        if dropped:                                        # a robot failure: the box goes back to its floor spot
            self._teleport_home(b)
            self._reset_fingers()
        # 3. settle and read the angle
        self._settle(q)
        fell = self._fallen()
        obs = self._observe(self.trial, {'fell_off': fell, 'robot_failure': bool(dropped),
                                         'error': f'the robot dropped box {b} on the way (put back on the floor)' if dropped else not_done})
        if alt['action'] != 'remove':
            got = obs['on_plank_cm'].get(b)
            obs['requested_cm'] = round(alt['u'] * 100, 1)
            obs['slid_cm'] = None if got is None else round(got - alt['u'] * 100, 2)
        if fell:                                           # shown where it fell; then back to its floor spot
            for b_ in fell:
                self._teleport_home(b_)
            self._settle(q)
            obs['angle_after_return_deg'] = round(self.angle_deg(), 2)
        return obs

    def close(self):
        self.renderer.close()


# ------------------------------------------------------------------------------------------------ prompts
def history_line(h):
    """one earlier trial: the action as given, then the settled angle or why it was not done, and boxes that fell off"""
    a = h['action'] if isinstance(h['action'], dict) else {'reply': 'no JSON action'}
    out = {'trial': h['trial'], **{k: a[k] for k in ('action', 'box', 'distance_cm', 'reply') if k in a}}
    if h['error']:
        out['not_done'] = h['error']
    else:
        out['angle_deg'] = round(h['angle_deg'], 1)
    if h['fell_off']:
        out['fell_off'] = ', '.join(h['fell_off'])
    return json.dumps(out)


def trial_prompt(head, history):
    if not history:
        return head
    q = head + '\n\n' + HISTORY_HEAD + '\n' + '\n'.join(history_line(h) for h in history)
    if any(h['fell_off'] for h in history):
        q += '\n' + FELL_NOTE
    return q


# ------------------------------------------------------------------------------------------------ episode
def run_episode(row, out_dir, policy, oracle=False, actions=None):
    """one episode. policy(prompt, [image path]) -> reply text or None; actions: replay these instead (a non-dict
    entry = a reply without a JSON action). Writes out_dir/trial_NN.png and log.jsonl; returns the result."""
    out = Path(out_dir)
    env = SeesawEnv(scene_from_row(row), out)
    head = row['prompt_oracle'] if oracle else row['prompt']      # oracle: the boxes' mass, size and friction given
    obs = env.reset()
    history = []
    with open(out / 'log.jsonl', 'w') as log:
        for k in range(1, MAX_TRIALS + 1):
            prompt, image_in = trial_prompt(head, history), obs['image']
            if actions is not None:
                if k > len(actions):
                    break
                reply, act = None, actions[k - 1] if isinstance(actions[k - 1], dict) else None
            else:
                reply = policy(prompt, [image_in])
                act = parse_action(reply, 'action')
            obs = env.step(act)
            if act is None:
                obs['error'] = 'no JSON action found in the reply'
            history.append({'trial': k, 'action': act, 'angle_deg': obs['angle_deg'], 'error': obs.get('error'),
                            'fell_off': obs.get('fell_off') or []})
            log.write(json.dumps({'trial': k, 'prompt': prompt, 'images_in': [Path(image_in).name], 'reply': reply,
                                  'action': act, **obs, 'image': Path(obs['image']).name}) + '\n')
            log.flush()
            if obs['balanced'] and not obs.get('error'):
                break
    env.close()
    ok = bool(obs['balanced'])
    return {'id': row['id'], 'task': TASK, 'oracle': oracle, 'success': ok, 'trials': len(history),
            'score_trials': len(history) if ok else MAX_TRIALS, 'invalid_trials': sum(bool(h['error']) for h in history),
            'fell_off': sum(len(h['fell_off']) for h in history), 'final_angle_deg': obs['angle_deg'],
            'final_on_plank_cm': obs['on_plank_cm'], 'actions': [h['action'] for h in history]}
