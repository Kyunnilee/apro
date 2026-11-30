"""R3-2 Force push: each trial the model picks a push speed, a scripted Franka pushes the object, it slides to a stop.

Success: the object stops inside the green zone, within 10 trials.
"""
import json
import math
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from common import parse_action
from franka import Franka, Planner, camera_xml, mat_to_quat

TASK = 'R3-2'
MAX_TRIALS = 10
DT = 0.001
W, H = 1200, 800
HOLD_S = 0.2
SETTLE_MAX_S = 6.0             # after a push: wait until the object stops (or this)
LANE = dict(x0=-0.40, x1=0.85, width=0.30, thick=0.012)    # the mat
LANE_TOP = LANE['thick']
OFF_MAT_Y = LANE['width'] / 2  # object centre farther sideways than this = off the mat
START_LINE_MM = 4              # black line across the mat under the object's start position
FRANKA_BASE = ([0.15, 0.42, 0.0], -math.pi / 2)
CAMERA = dict(eye=[0.22, -1.05, 0.70], lookat=[0.22, 0.15, 0.10], fovy=50)
SPECULAR = {'wood': 0.15, 'plastic': 0.35, 'rubber': 0.05, 'metal': 0.9}
OBJ_FRICTION = '0.001 0.0001 0.00001'      # ~0: MuJoCo takes the larger of the two geoms', so the mat decides
# push profile: the hand starts `runup` behind the object, speeds up evenly to v, meets it at v, keeps v for `contact`,
# then brakes at `decel` (faster than any mat stops the object, so it leaves the hand); TCP height = object centre
# height clamped to [z_min, z_max]
PUSH = dict(runup=0.06, contact=0.02, decel=8.0, finger_half=0.012, pre_up=0.10, z_min=0.028, z_max=0.045,
            v_min=0.02, v_max=1.00)
TCP_R = np.array([[-1.0, 0, 0], [0, 1, 0], [0, 0, -1]]).T     # TCP pointing down, fingers closing along y

HISTORY_HEAD = 'Your earlier pushes:'
NOW_LINE = 'The image shows the object now.'
PUT_BACK_LINE = 'The image shows where the object stopped after push {k}; it is now back at the start.'


# ------------------------------------------------------------------------------------------------ scene
def height(o):
    d, sh = o['dims_m'], o['shape']
    return d[2] if sh == 'box' else d[1] if sh == 'puck' else 2 * d[0]


def write_textures(sc, d):
    """light mat with the green zone and the black start line painted on (no scale marks); object colour (+ a dark
    band on round objects so rolling shows)"""
    ppm = 1000
    w, h = int((LANE['x1'] - LANE['x0']) * ppm), int(LANE['width'] * ppm)
    rng = np.random.default_rng(5)
    im = np.array([196, 200, 204], float) + rng.normal(0, 2.5, (h, w, 1))
    z0, z1 = (int(round((z - LANE['x0']) * ppm)) for z in sc['zone_m'])
    im[:, z0:z1] = np.array([92, 178, 98]) + rng.normal(0, 2.5, (h, z1 - z0, 1))
    c = int(round((sc['x_m'] - LANE['x0']) * ppm))
    im[:, c - START_LINE_MM // 2:c + START_LINE_MM - START_LINE_MM // 2] = 18
    tex = {'lane': str(d / 'lane.png'), 'obj': str(d / 'obj.png')}
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(tex['lane'])
    o = sc['obj']
    rng = np.random.default_rng(7)
    base = np.array(o['rgb'], float) * 255
    if o['look'] == 'wood':
        im = base + rng.normal(0, 6, (1, 256)).repeat(256, 0)[..., None] + rng.normal(0, 3, (256, 256, 1))
    else:
        im = base + rng.normal(0, 1.5, (256, 256, 1))
    if o['shape'] != 'box':
        im[:, 128 - 14:128 + 14] *= 0.6
    Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(tex['obj'])
    return tex


def scene_xml(sc, tex):
    o, L, m = sc['obj'], LANE, sc['mat']
    d, sh = o['dims_m'], o['shape']
    common = f'name="obj/body" mass="{o["mass_kg"]:.4f}" material="obj" friction="{OBJ_FRICTION}" condim="6"'
    geom = (f'<geom type="box" size="{d[0] / 2:.4f} {d[1] / 2:.4f} {d[2] / 2:.4f}" {common}/>' if sh == 'box' else
            f'<geom type="sphere" size="{d[0]:.4f}" {common}/>' if sh == 'ball' else
            f'<geom type="cylinder" size="{d[0]:.4f} {d[1] / 2:.4f}" {common}/>')        # body z = cylinder axis
    quat = f'{math.cos(math.pi / 4):.6f} {-math.sin(math.pi / 4):.6f} 0 0' if sh == 'roller' else '1 0 0 0'   # roller axis along y
    z = LANE_TOP + height(o) / 2 + 0.0005
    return f'''<mujoco model="{sc['id']}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="10"/>
  <visual><global offwidth="{W}" offheight="{H}"/><quality shadowsize="8192"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.32 0.32 0.32"/></visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.82 0.85 0.88" rgb2="0.46 0.50 0.55" width="256" height="256"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.77 0.75 0.71" rgb2="0.70 0.68 0.64" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="8 8"/>
    <texture name="lane" type="2d" file="{tex['lane']}"/><material name="lane" texture="lane" specular="0.15"/>
    <texture name="obj" type="cube" file="{tex['obj']}"/><material name="obj" texture="obj" specular="{SPECULAR[o['look']]}" shininess="{0.8 if o['look'] == 'metal' else 0.3}"/>
  </asset>
  <worldbody>
    <light name="key" pos="-0.8 -1.6 2.6" dir="0.3 0.6 -1" diffuse="0.72 0.72 0.72" castshadow="true"/>
    <light name="fill" pos="1.5 1.2 2.0" dir="-0.5 -0.3 -1" diffuse="0.28 0.28 0.28" castshadow="false"/>
    <geom name="floor" type="plane" size="4 4 0.1" material="floor" friction="0.8 0.005 0.0001"/>
    <geom name="lane" type="box" size="{(L['x1'] - L['x0']) / 2:.4f} {L['width'] / 2:.4f} {L['thick'] / 2:.4f}"
          pos="{(L['x0'] + L['x1']) / 2:.4f} 0 {L['thick'] / 2:.4f}" material="lane" friction="{m['mu']:.4f} 0.005 {m['roll']:.5f}"/>
    <body name="obj" pos="{sc['x_m']:.4f} 0 {z:.4f}" quat="{quat}"><freejoint name="obj/free"/>
      {geom}</body>
    {camera_xml('wide', **CAMERA)}
  </worldbody>
</mujoco>'''


# ------------------------------------------------------------------------------------------------ environment
class PushEnv:
    """one running simulation: the object stays where it stopped from push to push"""

    def __init__(self, sc, out_dir):
        self.sc, self.o, self.out = sc, sc['obj'], Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.robot = Franka(*FRANKA_BASE)
        with tempfile.TemporaryDirectory() as td:
            self.model = self.robot.build(scene_xml(sc, write_textures(sc, Path(td))))
        self.data = mujoco.MjData(self.model)
        self.planner = Planner(self.robot, self.model, speeds=dict(joint=2.5, t_min=0.05), ik_opts=dict(iters=500, restarts=30))
        self.bid = self.model.body('obj').id
        self.qadr = self.model.jnt_qposadr[self.model.joint('obj/free').id]
        self.bv = self.model.jnt_dofadr[self.model.joint('obj/free').id]
        self.renderer = mujoco.Renderer(self.model, height=H, width=W)

    # ---------------------------------------------------------------- state
    def obj_x(self):
        return float(self.data.xpos[self.bid][0])

    def span(self):
        """(rear, front) x of the object's footprint"""
        R = self.data.xmat[self.bid].reshape(3, 3)
        d, sh = self.o['dims_m'], self.o['shape']
        if sh == 'box':
            ext = sum(abs(R[0, j]) * d[j] / 2 for j in range(3))
        elif sh == 'ball':
            ext = d[0]
        else:                                   # cylinder, axis = body z
            ax = abs(R[0, 2])
            ext = d[0] * math.sqrt(max(0.0, 1 - ax * ax)) + d[1] / 2 * ax
        x = self.obj_x()
        return x - ext, x + ext

    def status(self):
        """'short' (before the zone), 'in', 'past' or 'off_mat'"""
        if abs(float(self.data.xpos[self.bid][1])) > OFF_MAT_Y or self.data.xpos[self.bid][2] < LANE_TOP * 0.5:
            return 'off_mat'
        r, f = self.span()
        z0, z1 = self.sc['zone_m']
        if f > z1:
            return 'past'
        return 'in' if r >= z0 else 'short'

    def zone_offset_cm(self):
        """signed distance from the zone: < 0 short (rear to near edge), 0 inside, > 0 past (front to far edge)"""
        r, f = (round(x * 100, 2) for x in self.span())
        z0, z1 = (z * 100 for z in self.sc['zone_m'])
        return round(f - z1, 2) if f > z1 else round(r - z0, 2) if r < z0 else 0.0

    def _speed(self):
        return float(np.linalg.norm(self.data.qvel[self.bv:self.bv + 3]))

    # ---------------------------------------------------------------- stepping
    def _step(self, qr, qdr=None):
        self.data.ctrl[self.robot.act] = self.robot.ctrl(qr, np.zeros(len(qr)) if qdr is None else qdr)
        mujoco.mj_step(self.model, self.data)

    def _run_plan(self, plan):
        q = None
        for i in range(int(round(plan.duration / DT))):
            q, qd = plan.sample((i + 1) * DT)
            self._step(q, qd)
        return q

    def _settle(self, q_hold, max_s=SETTLE_MAX_S):
        for k in range(int(round(max_s / DT))):
            self._step(q_hold)
            if k * DT > 0.3 and self._speed() < 1e-3 and np.abs(self.data.qvel[self.bv + 3:self.bv + 6]).max() < 0.02:
                break
            if self.status() == 'off_mat' and self._speed() < 0.02:
                break
        for _ in range(int(round(HOLD_S / DT))):
            self._step(q_hold)

    def _observe(self, trial, info=None):
        img = self.out / f'trial_{trial:02d}.png'
        self.renderer.update_scene(self.data, camera='wide')
        Image.fromarray(self.renderer.render()).save(img)
        r, f = self.span()
        return {'trial': trial, 'image': str(img), 'status': self.status(), 'obj_x_cm': round(self.obj_x() * 100, 2),
                'rear_front_cm': [round(r * 100, 2), round(f * 100, 2)], 'zone_offset_cm': self.zone_offset_cm(), **(info or {})}

    def _push_line(self):
        """(x where the run-up starts, push height, y) for the object as it is now"""
        z = LANE_TOP + min(max(height(self.o) / 2, PUSH['z_min']), PUSH['z_max'])
        return self.span()[0] - PUSH['finger_half'] - PUSH['runup'], z, float(self.data.xpos[self.bid][1])

    def _state(self):
        return {'obj': (self.data.xpos[self.bid].copy(), self.data.xquat[self.bid].copy())}

    def _push_traj(self, q0, v):
        """the +x stroke as joint knots (IK every 2 mm, warm-started) timed by the push profile: (q(t), qd(t)) or None"""
        P = PUSH
        xs, z, y = self._push_line()
        L = P['runup'] + P['contact'] + v * v / (2 * P['decel'])
        n = max(10, int(math.ceil(L / 0.002)))
        qs = [np.array(q0, float)]
        for s_ in np.linspace(0, L, n + 1)[1:]:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = TCP_R, [xs + s_, y, z]
            q, ok, _, _ = self.planner.ik(T, qs[-1], restarts=1, tol_scale=2.0)
            if not ok:
                return None
            q[self.robot.finger_cols] = qs[-1][self.robot.finger_cols]
            qs.append(q)
        qs = np.array(qs)
        a1 = v * v / (2 * P['runup'])
        t1 = v / a1
        t2 = t1 + P['contact'] / v
        t3 = t2 + v / P['decel']
        ts = np.arange(0, t3 + DT, DT)
        sp = np.where(ts < t1, 0.5 * a1 * ts ** 2,
                      np.where(ts < t2, P['runup'] + v * (ts - t1),
                               P['runup'] + P['contact'] + v * (ts - t2) - 0.5 * P['decel'] * (ts - t2) ** 2))
        sd = np.where(ts < t1, a1 * ts, np.where(ts < t2, v, np.maximum(0.0, v - P['decel'] * (ts - t2))))
        u = np.clip(sp, 0, L) / L * n
        i = np.clip(np.floor(u).astype(int), 0, n - 1)
        f = (u - i)[:, None]
        q = (1 - f) * qs[i] + f * qs[i + 1]
        qd = (qs[i + 1] - qs[i]) / (L / n) * sd[:, None]
        qd[:, self.robot.finger_cols] = 0
        return q, qd

    # ---------------------------------------------------------------- API
    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.robot.set_q(self.data, self.robot.home)
        mujoco.mj_forward(self.model, self.data)
        self.trial = 0
        self._settle(self.robot.home, 0.5)
        self._start = self.data.qpos[self.qadr:self.qadr + 7].copy()
        return self._observe(0)

    def step(self, action):
        """one push; returns the observation (image, status, moved_cm, error)"""
        self.trial += 1
        try:
            v = float(action['push_speed_cm_s']) / 100
        except (KeyError, TypeError, ValueError):
            v = None
        if v is None or not PUSH['v_min'] - 1e-9 <= v <= PUSH['v_max'] + 1e-9:
            return self._observe(self.trial, {'error': f"push_speed_cm_s must be a number from {PUSH['v_min'] * 100:g} "
                                                       f"to {PUSH['v_max'] * 100:g}"})
        xs, z, y = self._push_line()
        plan = self.planner.plan([{'op': 'close'},       # fingers closed, above the run-up start, down to push height
                                  {'op': 'move', 'pos': [xs, y, z + PUSH['pre_up']], 'quat': list(mat_to_quat(TCP_R)),
                                   'linear': False, 'label': 'above'},
                                  {'op': 'move', 'pos': [xs, y, z], 'speed': 0.15, 'label': 'lower'}],
                                 self.robot.get_q(self.data), self._state())
        x_before = self.obj_x()
        tr = self._push_traj(self._run_plan(plan), v) if plan.ok else None
        if tr is None:
            return self._observe(self.trial, {'robot_failure': True,
                                              'error': f"the robot could not reach the object ({'push' if plan.ok else 'pre'})"})
        for qq, qqd in zip(*tr):
            self._step(qq, qqd)
        q = tr[0][-1]
        for _ in range(int(round(0.3 / DT))):
            self._step(q)
        plan2 = self.planner.plan([{'op': 'move', 'delta': [0, 0, PUSH['pre_up']], 'speed': 0.2, 'label': 'up'},
                                   {'op': 'home'}], self.robot.get_q(self.data), self._state())
        if plan2.ok:
            q = self._run_plan(plan2)
        self._settle(q)
        return self._observe(self.trial, {'moved_cm': round((self.obj_x() - x_before) * 100, 2)})

    def put_back(self):
        """the object back at its start pose, at rest (the robot is at home), then a short hold"""
        self.data.qpos[self.qadr:self.qadr + 7] = self._start
        self.data.qvel[self.bv:self.bv + 6] = 0
        mujoco.mj_forward(self.model, self.data)
        q = self.robot.get_q(self.data)
        for _ in range(int(round(0.5 / DT))):
            self._step(q)

    def close(self):
        self.renderer.close()


# ------------------------------------------------------------------------------------------------ prompts
def history_line(h):
    """one earlier push: the speed as given, then why it was not done or that the object went back to the start"""
    a = h['action'] if isinstance(h['action'], dict) else {'reply': 'no JSON action'}
    out = {'trial': h['trial'], **{k: a[k] for k in ('push_speed_cm_s', 'reply') if k in a}}
    if h['error']:
        out['not_done'] = h['error']
    elif h['put_back']:
        out['start_from_beginning'] = True
    return json.dumps(out)


def trial_prompt(head, history):
    if not history:
        return head
    last = history[-1]
    return '\n'.join([head, '', HISTORY_HEAD] + [history_line(h) for h in history] +
                     [PUT_BACK_LINE.format(k=last['trial']) if last['put_back'] else NOW_LINE])


# ------------------------------------------------------------------------------------------------ episode
def run_episode(row, out_dir, policy, oracle=False, actions=None):
    """one episode. policy(prompt, [image path]) -> reply text or None; actions: replay these instead (a non-dict
    entry = a reply without a JSON action). Writes out_dir/trial_NN.png and log.jsonl; returns the result."""
    out = Path(out_dir)
    s = row['scene']
    env = PushEnv({'id': row['id'], 'obj': s['obj'], 'mat': s['mat'], 'x_m': s['x_m'], 'zone_m': s['zone_m']}, out)
    head = row['prompt_oracle'] if oracle else row['prompt']      # oracle: the object's size, mass and friction given
    obs = env.reset()
    history, success = [], False
    with open(out / 'log.jsonl', 'w') as log:
        for k in range(1, MAX_TRIALS + 1):
            prompt, image_in = trial_prompt(head, history), obs['image']
            if actions is not None:
                if k > len(actions):
                    break
                reply, act = None, actions[k - 1] if isinstance(actions[k - 1], dict) else None
            else:
                reply = policy(prompt, [image_in])
                act = parse_action(reply, 'push_speed_cm_s')
            obs = env.step(act)
            if act is None:
                obs['error'] = 'no JSON action found in the reply'
            put_back = not obs.get('error') and obs['status'] in ('past', 'off_mat')
            if put_back:                       # the image shows where it stopped; the next push starts at the start
                env.put_back()
            history.append({'trial': k, 'action': act, 'error': obs.get('error'), 'put_back': put_back})
            log.write(json.dumps({'trial': k, 'prompt': prompt, 'images_in': [Path(image_in).name], 'reply': reply,
                                  'action': act, **obs, 'image': Path(obs['image']).name, 'put_back': put_back}) + '\n')
            log.flush()
            if not obs.get('error') and obs['status'] == 'in':
                success = True
                break
    env.close()
    return {'id': row['id'], 'task': TASK, 'oracle': oracle, 'success': success, 'trials': len(history),
            'score_trials': len(history) if success else MAX_TRIALS, 'invalid_trials': sum(bool(h['error']) for h in history),
            'put_backs': [h['trial'] for h in history if h['put_back']], 'final_zone_offset_cm': env.zone_offset_cm(),
            'actions': [h['action'] for h in history]}
