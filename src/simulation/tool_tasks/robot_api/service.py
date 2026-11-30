"""The `robot` API the model's code calls.

ToolService (R3-3): spec, observe, submit (joint rows), kinematics, done.
SkillService (R3-4): spec, observe, grasp, move, rotate, release, done.
"""
import numpy as np
from PIL import Image

from . import spec as SP
from ..env import ToolEnv
from ..skills import SkillEnv, SkillError

FRAME_HZ = 2.0          # frames returned by observe(seconds > 0)


class _Service:
    """what both services share. The public calls are defined on each class: their names show in the model's error
    messages (e.g. "SkillService.rotate() missing 1 required positional argument")"""
    env: ToolEnv

    def _observe(self, cameras, seconds):
        if isinstance(cameras, str):
            cameras = (cameras,)
        cameras = [c for c in cameras if c in self.env.cams] or ['wide']
        seconds = float(max(0.0, min(seconds, 30.0)))
        frames = []
        if seconds > 0 and not self.env.over:
            n, every = int(round(seconds / self.env.dt)), int(round(1 / FRAME_HZ / self.env.dt))
            hold = self.env.ctrl[self.env.act_index].copy()
            for i in range(n):
                self.env.ctrl[self.env.act_index] = hold
                self.env._step()
                if i % 25 == 0 and self.env._check():
                    break
                if (i + 1) % every == 0:
                    frames.append(self.env.rgb(cameras[0]))
        out = self._observation(cameras)
        if seconds > 0:
            out['frames'] = frames
        return out

    def done(self):
        return self.env.done()

    @property
    def over(self):
        return self.env.over

    def result(self):
        e = self.env
        if e.result is None:
            st = e.judge.status(e.data, final=True)
            r = {'success': False, 'reason': 'episode not finished', 'score': round(float(st['score']), 3), 'detail': st['detail']}
        else:
            r = e.result
        return {'success': bool(r['success']), 'reason': r['reason'], 'score': r.get('score'), 'detail': r.get('detail'),
                'robot_time_s': round(e.t, 2), 'violations': list(e.violations), 'events': list(e.events),
                **({'tool_returns': e.n_returns} if e.return_on_fall else {})}

    def save_view(self, path):
        Image.fromarray(self.env.rgb()).save(path)
        return str(path)

    def close(self):
        self.env.close()


class ToolService(_Service):
    def __init__(self, record):
        self.record = record
        self.env = ToolEnv(record)
        self.env.reset()

    def spec(self):
        return SP.spec(self.record)

    def observe(self, cameras=('wide',), seconds=0.0):
        return self._observe(cameras, seconds)

    def submit(self, rows, dt=0.02, interpolate='linear', cameras=('wide',)):
        o = self.env.submit(rows, dt=dt, interpolate=interpolate)
        if isinstance(cameras, str):
            cameras = (cameras,)
        out = self._observation([c for c in cameras if c in self.env.cams] or ['wide'])
        out['meta'] = {'executed_rows': o['executed_rows'], 'rows': o['rows'], 'clipped': o['clipped'], 'error': o['error'],
                       'episode_over': self.env.over}
        return out

    def kinematics(self, fk=None, ik=None):
        if fk is not None:
            return self.env.fk(fk)
        if ik is not None:
            return self.env.ik(ik['pos'], ik['quat_wxyz'], ik.get('q0'))
        raise ValueError('kinematics(fk=q_arm) or kinematics(ik={"pos", "quat_wxyz", "q0"})')

    def _observation(self, cameras):
        e = self.env
        return {'rgb': {c: e.rgb(c) for c in cameras} if len(cameras) > 1 else e.rgb(cameras[0]),
                'depth': {c: e.depth(c) for c in cameras} if len(cameras) > 1 else e.depth(cameras[0]),
                'cameras': list(cameras), 'proprio': e.proprio(), 'objects': e.situation(),
                'time_s': round(float(e.t), 2),
                **({'tool_returns': e.n_returns} if e.return_on_fall else {})}


def _vec(v, n=3, name='value'):
    a = np.asarray(v, float).reshape(-1)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise SkillError(f'{name} must be {n} finite numbers')
    return a


class SkillService(_Service):
    SKILLS = ('grasp', 'move', 'rotate', 'release')

    def __init__(self, record):
        self.record = record
        self.env = SkillEnv(record)
        self.env.reset()

    def spec(self):
        return SP.skill_spec(self.record)

    def observe(self, cameras=('wide',), seconds=0.0):
        return self._observe(cameras, seconds)

    def _observation(self, cameras):
        e = self.env
        return {'rgb': {c: e.rgb(c) for c in cameras} if len(cameras) > 1 else e.rgb(cameras[0]),
                'depth': {c: e.depth(c) for c in cameras} if len(cameras) > 1 else e.depth(cameras[0]),
                'cameras': list(cameras), 'hand': e.hand_state(), 'tool_pose': e.tool_pose(), 'objects': e.situation(),
                'time_s': round(float(e.t), 2)}

    def _guard(self):
        if self.env.over:
            raise SkillError('the episode is over')

    @staticmethod
    def _dry(fn, *args, **kw):
        """plan only: {ok: True, ...} or {ok: False, reason} (nothing moves, no robot time)"""
        try:
            return fn(*args, **kw)
        except SkillError as e:
            return {'ok': False, 'reason': str(e)}

    def grasp(self, point, approach=(0, 0, -1), axis=None, grip='power', dry_run=False):
        self._guard()
        args = (_vec(point, name='point'), _vec(approach, name='approach'), None if axis is None else _vec(axis, name='axis'), str(grip))
        if dry_run:
            return self._dry(self.env.grasp, *args, dry_run=True)
        return self.env.grasp(*args)

    def move(self, to, tool_point=None, speed=0.15, dry_run=False):
        self._guard()
        args = (_vec(to, name='to'), None if tool_point is None else _vec(tool_point, name='tool_point'), float(speed))
        if dry_run:
            return self._dry(self.env.move, *args, dry_run=True)
        return self.env.move(*args)

    def rotate(self, axis, degrees, about=None, speed=45.0, dry_run=False):
        self._guard()
        args = (_vec(axis, name='axis'), float(degrees), None if about is None else _vec(about, name='about'), float(speed))
        if dry_run:
            return self._dry(self.env.rotate, *args, dry_run=True)
        return self.env.rotate(*args)

    def release(self):
        self._guard()
        return self.env.release()
