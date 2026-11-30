"""The round loop of the tool tasks: prompt + view, the model's Python block, run it, print() output back.

The code runs in a restricted sandbox with `robot` in scope; the episode ends at robot.done(), on success or failure,
or at the round / time cap. Must run in the main thread (the per-round time limit uses SIGALRM).
"""
import contextlib
import io
import json
import re
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .robot_api import spec as SP
from .robot_api.service import SkillService, ToolService

ROUND_WALL_S = 900           # one round of model code may run this long
SIM_DIR = str(Path(__file__).resolve().parents[1]) + '/'     # src/simulation/: tracebacks show paths relative to it
OUT_CHARS = 6000             # printed output returned per round
ALLOWED_IMPORTS = {'math', 'numpy', 'json', 'itertools', 'functools', 'collections', 're', 'copy', 'random',
                   'dataclasses', 'typing', 'statistics', 'operator', 'time'}
BLOCKED_BUILTINS = ('open', 'exec', 'eval', 'compile', 'input', 'exit', 'quit', 'breakpoint', 'getattr', 'setattr', 'delattr',
                    'vars', 'globals', 'locals', 'object', 'type', 'super', 'memoryview')
RETRY_NOTE = '\n(Your previous reply came back empty or cut off; retry {}. Keep the reasoning short and reply with the code block.)'


class EpisodeOver(Exception):
    pass


def _svc(robot):
    return object.__getattribute__(robot, '_svc')


class Robot:
    """what the model's code sees: spec / observe / submit / kinematics / done, or the skills of a skill service"""
    def __init__(self, svc):
        object.__setattr__(self, '_svc', svc)

    def __getattribute__(self, name):
        if name.startswith('_'):
            raise AttributeError(f'{name!r} is not part of the API (robot.spec, robot.observe, robot.submit, robot.kinematics, robot.done)')
        svc = object.__getattribute__(self, '_svc')
        if name in getattr(svc, 'SKILLS', ()):

            def skill(*args, **kwargs):
                if svc.over:
                    raise EpisodeOver('the episode is over')
                r = getattr(svc, name)(*args, **kwargs)
                if svc.over:
                    raise EpisodeOver('the episode is over')
                return r
            skill.__name__ = name
            return skill
        return object.__getattribute__(self, name)

    def __setattr__(self, name, value):
        raise AttributeError('robot is read-only')

    def spec(self):
        return json.loads(json.dumps(_svc(self).spec()))

    def observe(self, *args, **kwargs):
        return _svc(self).observe(*args, **kwargs)

    def submit(self, rows, **kwargs):
        rows = np.asarray(rows, dtype=float)
        rows = [[float(v) for v in r] for r in (rows.reshape(1, -1) if rows.ndim == 1 else rows)]
        svc = _svc(self)
        if svc.over:
            raise EpisodeOver('the episode is over')
        o = svc.submit(rows, **kwargs)
        if svc.over:
            raise EpisodeOver('the episode is over')
        return o

    def done(self):
        svc = _svc(self)
        if not hasattr(svc, 'done'):
            raise AttributeError('this robot has no done call')
        svc.done()
        raise EpisodeOver('the episode is over')

    def kinematics(self, **kwargs):
        svc = _svc(self)
        if not hasattr(svc, 'kinematics'):
            raise AttributeError('this robot has no kinematics call')
        return svc.kinematics(**{k: (json.loads(json.dumps(v, default=lambda x: x.tolist() if hasattr(x, 'tolist') else x)))
                                 for k, v in kwargs.items()})


def code_of(raw):
    m = re.findall(r'```(?:python|py)?\s*\n(.*?)```', raw or '', re.S)
    return '\n\n'.join(m).strip() if m else None


def broken_reply(raw):
    """no reply, or a code fence that never closes: asked again, not taken as the model finishing"""
    return raw is None or (raw.count('```') % 2 == 1 and code_of(raw) is None)


def _import(allowed):
    real = __import__

    def imp(name, *a, **k):
        if name.split('.')[0] not in allowed:
            raise ImportError(f'import of {name!r} is not available here (allowed: {sorted(allowed)})')
        return real(name, *a, **k)
    return imp


def run_code(code, robot, wall_left):
    """-> (printed output, status: ok / error / timeout / episode over / refused)"""
    import builtins
    import math
    if '__' in code:
        return '[refused: names containing "__" are not allowed in this environment]', 'refused'
    g = {'__builtins__': {**{k: getattr(builtins, k) for k in dir(builtins) if not k.startswith('_') and k not in BLOCKED_BUILTINS},
                          '__import__': _import(ALLOWED_IMPORTS)},
         'robot': robot, 'np': np, 'math': math, 'json': json}
    buf = io.StringIO()
    status = 'ok'

    def alarm(*_):
        raise TimeoutError('round wall time exceeded')
    signal.signal(signal.SIGALRM, alarm)
    signal.alarm(max(1, int(min(ROUND_WALL_S, wall_left))))
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(code, '<model>', 'exec'), g)
    except EpisodeOver:
        status, _ = 'episode over', buf.write('\n[episode over]')
    except TimeoutError as e:
        status, _ = 'timeout', buf.write(f'\n[stopped: {e}]')
    except Exception:
        status = 'error'
        buf.write('\n' + short_paths(''.join(traceback.format_exception(*sys.exc_info(), limit=-3))))
    finally:
        signal.alarm(0)
    out = buf.getvalue()
    if len(out) > OUT_CHARS:
        out = out[:OUT_CHARS] + f'\n[... {len(out) - OUT_CHARS} more characters cut]'
    return out or '(no output)', status


def short_paths(tb):
    """file paths in a traceback without the local directories: tool_tasks/agent.py, numpy/..., or the file name"""
    def short(m):
        f = m.group(1)
        if f.startswith(SIM_DIR):
            f = f[len(SIM_DIR):]
        elif 'site-packages/' in f:
            f = f.split('site-packages/', 1)[1]
        elif f.startswith('/'):
            f = Path(f).name
        return f'File "{f}"'
    return re.sub(r'File "([^"]+)"', short, tb)


def round_prompt(prompt, rounds, k):
    parts = [prompt, '']
    for r in rounds:
        parts.append(f'--- ROUND {r["round"]}: your code ---\n{r["code"]}\n--- output ---\n{r["output"]}')
    parts.append(f'--- ROUND {k} --- (the front view now is attached)')
    return '\n'.join(parts)


def run_episode(row, out_dir, policy, actions=None):
    """Run one tool-task episode: row = a dataset item, policy(prompt, images) -> reply text.

        actions: optional list of code strings run instead of asking the policy (replay / testing).
        Writes out_dir/log.jsonl and out_dir/r<NN>.png; returns the result.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    skills = row['task'] == 'R3-4'
    svc = (SkillService if skills else ToolService)(row['scene'])
    max_rounds = (SP.SKILL_BUDGET if skills else SP.BUDGET)['rounds']
    wall_clock_s = (SP.SKILL_BUDGET if skills else SP.BUDGET)['wall_clock_s']
    robot = Robot(svc)
    t0, rounds, k, stop = time.time(), [], 0, None
    with open(out / 'log.jsonl', 'w') as log:
        while not svc.over and k < max_rounds and time.time() - t0 < wall_clock_s:
            k += 1
            img = svc.save_view(out / f'r{k:02d}.png')
            text = round_prompt(row['prompt'], rounds, k)
            entry = {'round': k, 'prompt': text, 'images': [img]}
            if actions is not None:
                raw, code = None, (actions[k - 1] if k <= len(actions) else None)
            else:
                raw = policy(text, [img])
                for retry in (1, 2):              # an empty or cut-off reply is asked again with a note
                    if not broken_reply(raw):
                        break
                    entry.setdefault('broken_replies', []).append(raw)
                    raw = policy(text + RETRY_NOTE.format(retry), [img])
                code = code_of(raw)
            entry.update(reply=raw, code=code)
            if code is None:
                stop = 'no reply' if actions is None and broken_reply(raw) else 'the model finished (no code)'
                log.write(json.dumps({**entry, 'stop': stop}) + '\n')
                break
            output, status = run_code(code, robot, wall_clock_s - (time.time() - t0))
            rounds.append({'round': k, 'code': code, 'output': output})
            log.write(json.dumps({**entry, 'output': output, 'status': status, 'robot_time_s': round(svc.env.t, 2)}) + '\n')
            log.flush()
    if stop is None and not svc.over:
        stop = 'wall clock' if time.time() - t0 >= wall_clock_s else 'round cap'
    res = {'id': row['id'], 'task': row['task'], 'scene': row['scene']['scene'], **svc.result(), 'rounds': len(rounds),
           'stop': stop, 'wall_s': round(time.time() - t0, 1), 'actions': [r['code'] for r in rounds]}
    svc.close()
    return res
