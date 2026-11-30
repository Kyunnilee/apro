"""The hidden success rule of each tool scene (never shown to the model), checked during the episode and at done().

e.g. sweep: 8 of 10 pieces in the can; pull: at most 1 cm of nail left; flip: pancake cooked side up.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import mechanics as MX
from . import robots as R
from . import scenes as S

T = R.TABLE_TOP
TOOL = {'sweep': 'brush', 'hammer': 'hammer', 'pull': 'hammer', 'stir': 'spoon', 'wipe': 'sponge', 'draw': 'marker',
        'erase': 'eraser', 'pan': 'pan', 'screw': 'screwdriver', 'flip': 'spatula'}
FORBID = {'sweep': ('debris',), 'hammer': ('nail',), 'pull': ('nail',), 'stir': ('bead',), 'flip': ('pancake',)}  # hand-touch targets


class Judge:
    def __init__(self, scene, m, info):
        self.scene, self.m, self.info = scene, m, info
        self.tool_name = TOOL[scene]
        self.hooks = []
        self.surface = None
        self.tool = m.body(info['tool']).id
        self.tool_bodies = {self.tool} | {b for b in range(m.nbody) if m.body_parentid[b] == self.tool}
        if info.get('robot') == 'franka':
            hb = {'panda_hand', 'panda_left_finger', 'panda_right_finger'}
            self.hand_geoms = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name in hb and m.geom_contype[g]}
        else:
            self.hand_geoms = {g for g in range(m.ngeom) if 'left_' in m.body(m.geom_bodyid[g]).name and m.geom_contype[g]}
        forbid = FORBID.get(scene, ())
        self.forbid = {g for g in range(m.ngeom) if any(m.body(m.geom_bodyid[g]).name.startswith(f) for f in forbid)}
        self.touched = set()            # forbidden bodies the hand touched

    # ---------------------------------------------------------------- start state
    def setup(self, d):
        m, sc, P = self.m, self.scene, self.info['props']
        if sc == 'wipe':
            sp = P['spill']
            self.surface = MX.Surface(m, 'spill', sp, 'wipe', 'sponge', ['table'], S.SPILL_COLOR, fmin=0.05)
            self.surface.paint_blob(sp['spill_xy'], sp['spill_r'], seed=3)
            self.c0 = self.surface.covered()
        elif sc in ('draw', 'erase'):
            cv = P['whiteboard']['canvas']
            if sc == 'draw':
                self.surface = MX.Surface(m, 'board', cv, 'ink', 'marker', ['wb'], S.INK_COLOR, tol=0.0008, fmin=0.02, pad=0.0008,
                                          geoms=['marker_nib'])
            else:
                self.surface = MX.Surface(m, 'board', cv, 'erase', 'eraser', ['wb'], S.INK_COLOR, fmin=0.2, pad=0.002)
                self.surface.paint_circle(np.array(cv['xy']), 0.06, 0.005)
                self.c0 = self.surface.covered()
        elif sc == 'screw':
            sp = P['screw']
            self.drive = MX.ScrewDrive(m, 'screwdriver', sp['pitch'], sp['out0'])
            self.hooks.append(self.drive.step)
        if self.surface is not None:
            self.hooks.append(self.surface.step)
        mujoco.mj_forward(m, d)
        if sc == 'stir':
            self.bowl = m.body('bowl').id
            self.beads = [(m.body(n).id, side) for n, side in P['bead']['names']]
        if sc == 'pan':
            self.food = [m.body(n).id for n, _ in P['food']['names']]

    # ---------------------------------------------------------------- contacts
    def hand_check(self, d):
        """record forbidden hand contacts"""
        if not self.forbid:
            return
        for c in d.contact[:d.ncon]:
            a, b = int(c.geom[0]), int(c.geom[1])
            if (a in self.hand_geoms and b in self.forbid) or (b in self.hand_geoms and a in self.forbid):
                self.touched.add(self.m.body(self.m.geom_bodyid[b if a in self.hand_geoms else a]).name)

    def hand_on(self, d, body):
        for c in d.contact[:d.ncon]:
            a, b = int(c.geom[0]), int(c.geom[1])
            ba, bb = self.m.geom_bodyid[a], self.m.geom_bodyid[b]
            if (a in self.hand_geoms and bb == body) or (b in self.hand_geoms and ba == body):
                return True
        return False

    def failure(self, d):
        if self.touched:
            return f'the hand touched {sorted(self.touched)[0].rstrip("0123456789") or "the target"}'
        if d.xpos[self.tool][2] < T - 0.10:
            return f'the {self.tool_name} fell off the table'
        return None

    # ---------------------------------------------------------------- the success rule
    def status(self, d, final=False):
        m, sc, P = self.m, self.scene, self.info['props']
        if sc == 'sweep':
            b = P['bin']
            ids = [m.body(n).id for n in P['debris']['names']]
            inb = [i for i in ids if np.linalg.norm(d.xpos[i][:2] - np.array(b['xy'])) < b['r'] and d.xpos[i][2] < T]
            return dict(success=len(inb) >= 8, score=len(inb) / len(ids), detail={'in_bin': len(inb), 'pieces': len(ids)})
        if sc == 'hammer':
            dep = -float(d.qpos[m.jnt_qposadr[m.joint('nail').id]])
            proud = P['nail']['out0'] - dep
            return dict(success=proud <= 0.002, score=min(1.0, dep / P['nail']['out0']), detail={'nail_proud_mm': round(proud * 1000, 1)})
        if sc == 'pull':
            up = float(d.qpos[m.jnt_qposadr[m.joint('nail').id]])
            left = P['nail']['embedded'] - up
            return dict(success=left <= 0.01, score=float(min(1.0, max(0.0, up) / (P['nail']['embedded'] - 0.01))),
                        detail={'nail_left_in_wood_mm': round(left * 1000, 1), 'nail_proud_mm': round((P['nail']['out0'] + up) * 1000, 1)})
        if sc == 'stir':
            c = d.xpos[self.bowl]
            inside = [(i, s) for i, s in self.beads if np.linalg.norm(d.xpos[i][:2] - c[:2]) < P['bowl']['r_top'] and d.xpos[i][2] > T]
            wrong = sum((d.xpos[i][0] > c[0]) == (s == 0) for i, s in inside)
            mix = 2 * wrong / max(1, len(inside))
            up = d.xmat[self.bowl][8] > 0.9 and c[2] > T - 0.01
            out = len(self.beads) - len(inside)
            ok = mix >= 0.8 and out <= 2 and up
            return dict(success=ok, score=min(1.0, mix / 0.8) if out <= 2 and up else 0.0,
                        detail={'mixing_index': round(mix, 2), 'out_of_bowl': out, 'bowl_upright': bool(up)})
        if sc in ('wipe', 'erase'):
            left = self.surface.covered() / self.c0
            lim = 0.10 if sc == 'wipe' else 0.05
            return dict(success=left <= lim, score=float(min(1.0, (1 - left) / (1 - lim))), detail={'left_frac': round(left, 3)})
        if sc == 'draw':
            q = ring_quality(self.surface)
            ok = q['coverage'] >= 0.9 and 0.02 <= q['radius_m'] <= 0.10 and q['spread'] <= 0.15
            return dict(success=bool(final and ok), score=float(final and ok), detail=q)
        if sc == 'pan':
            pan = m.body('pan').id
            bx, by = P['stove']['burner_xy']
            off = float(np.hypot(d.xpos[pan][0] - bx, d.xpos[pan][1] - by))
            tilt = math.degrees(math.acos(min(1.0, d.xmat[pan][8])))
            on = d.xpos[pan][2] > P['stove']['top'] - 0.005
            inside = sum(np.linalg.norm(d.xpos[i][:2] - d.xpos[pan][:2]) < P['pan']['r'] and d.xpos[i][2] > d.xpos[pan][2] for i in self.food)
            free = not self.hand_on(d, pan)
            ok = on and off <= 0.04 and tilt <= 10 and inside >= 13 and free and np.abs(d.cvel[pan]).max() < 0.05
            return dict(success=bool(ok), score=float(ok), detail={'off_burner_cm': round(off * 100, 1), 'tilt_deg': round(tilt, 1),
                                                                   'on_stove': bool(on), 'food_in_pan': int(inside), 'hand_off': bool(free)})
        if sc == 'screw':
            proud = self.drive.proud_m()
            return dict(success=proud <= 0.001, score=float(min(1.0, self.drive.sunk() / P['screw']['out0'])),
                        detail={'screw_proud_mm': round(proud * 1000, 1), 'turns': round(self.drive.angle / (2 * math.pi), 2)})
        if sc == 'flip':
            pc = m.body('pancake').id
            g = P['griddle']
            upz = float(d.xmat[pc][8])
            on = (abs(d.xpos[pc][0] - g['xy'][0]) < g['size'][0] / 2 and abs(d.xpos[pc][1] - g['xy'][1]) < g['size'][1] / 2
                  and g['top'] - 0.002 < d.xpos[pc][2] < g['top'] + 0.02)
            still = np.abs(d.cvel[pc]).max() < 0.05
            ok = upz < -0.9 and on and still
            return dict(success=bool(ok), score=float(ok), detail={'cooked_side_up': upz < -0.9, 'on_griddle': bool(on)})
        raise KeyError(sc)


def ring_quality(surf):
    """the drawn ink as a ring: centre = ink centroid, radius = mean distance, spread = sd / mean, coverage = share of
    5-deg sectors around the centre that hold ink"""
    X, Y = surf.grid()
    ink = surf.A > 0.5
    if ink.sum() < 30:
        return {'ink_cm2': round(float(ink.sum()) * surf.w * surf.h / (surf.W * surf.H) * 1e4, 2), 'radius_m': 0.0, 'spread': 1.0, 'coverage': 0.0}
    x, y = X[ink], Y[ink]
    cx, cy = x.mean(), y.mean()
    r = np.hypot(x - cx, y - cy)
    ang = np.degrees(np.arctan2(y - cy, x - cx))
    return {'ink_cm2': round(float(ink.sum()) * surf.w * surf.h / (surf.W * surf.H) * 1e4, 2), 'radius_m': round(float(r.mean()), 4),
            'spread': round(float(r.std() / max(r.mean(), 1e-6)), 3), 'coverage': round(len(np.unique(np.floor((ang + 180) / 5))) / 72, 3)}
