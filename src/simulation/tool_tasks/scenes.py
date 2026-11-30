"""The ten tool scenes (sweep, hammer, pull, stir, wipe, draw, erase, pan, screw, flip), built for a given robot.

build(scene, robot) -> (MuJoCo model, info).
"""
from __future__ import annotations

import mujoco

from . import props as P
from . import robots as R

T = R.TABLE_TOP
CAMS = {   # name -> eye, look-at, fovy
    'wide': ((0.46, -0.44, 0.92), (0.0, 0.08, 0.56), 44),
    'top': ((0.0, 0.05, 1.50), (0.0, 0.0501, 0.0), 38),
}
SPILL_COLOR = (0.42, 0.24, 0.10)
INK_COLOR = (0.08, 0.10, 0.45)
TABLE_COLOR = (0.55, 0.42, 0.30)
# the model statistics of the paper runs (their scenes held a helper body at z 1.5): extent and centre height set the
# renderer's near / far planes and shadow range, so the images and depth maps match the paper runs
EXTENT, CENTER_Z = 3.303638725378425, 1.3481806373107874
SCENES = ['sweep', 'hammer', 'pull', 'stir', 'wipe', 'draw', 'erase', 'pan', 'screw', 'flip']

# the claw hammer's claw in the 1.5x scan frame: solid root from y 0.026, slot from y 0.045 between |z| < 5.5 mm
CLAW = dict(y0=0.026, y_slot=0.045, half_gap=0.0055)
# the nail to pull: 7 cm long, 3 cm proud, 19 mm head over an 8 mm shank that fits the claw's slot
PULL_NAIL = dict(frictionloss=100.0, out0=0.03, shaft=0.07, head_r=0.0095, shaft_r=0.004, pull=True, size=(0.075, 0.06))


def _scene_props(scene):
    """-> props, the tool's body name"""
    tb = P.table()
    if scene == 'sweep':
        tool = P.dtb_tool('brush', 'brush', 'blue_brush', (-0.22, 0.15), yaw=0, mass=0.18,
                          materials=[(0, 0.535, 'plastic'), (0, 0.60, 'ferrule'), (0, 1.01, 'bristle')])
        return [tb, tool, P.debris((0.12, 0.03), n=10), P.trash_bin((0.45 + 0.13 + 0.01, 0.04))], 'brush'
    if scene in ('hammer', 'pull'):
        tool = P.dtb_tool('hammer', 'hammer', 'claw_hammer', (-0.34, 0.15), yaw=0, scale=1.5, mass=0.45,
                          materials=[(0, 0.72, 'ash'), (0, 1.01, 'steel')], claw=CLAW if scene == 'pull' else None)
        nb = P.nail_block((0.12, 0.05), **PULL_NAIL) if scene == 'pull' else P.nail_block((0.12, 0.05))
        return [tb, tool, nb], 'hammer'
    if scene == 'stir':
        return [tb, P.bowl((0.08, 0.05)), P.beads((0.08, 0.05), n=36, ring=0.035, z0=T + 0.015),
                P.wooden_spoon((-0.30, 0.15), yaw=0)], 'spoon'
    if scene == 'wipe':     # the spill canvas covers the whole table top (no edge shadow)
        sp = P.canvas('spill', (0.0, 0.025), 0.90, 0.45, T + 0.0003, base=TABLE_COLOR, spec=0.15, shin=0.2)
        sp.meta.update(spill_xy=[0.08, 0.03], spill_r=0.08)
        return [tb, sp, P.sponge((-0.22, 0.15))], 'sponge'
    if scene == 'draw':
        return [tb, P.whiteboard((0.08, 0.03)), P.marker_open((-0.30, 0.15), yaw=0)], 'marker'
    if scene == 'erase':
        tool = P.dtb_tool('eraser', 'eraser', 'handle_eraser', (-0.32, 0.15), yaw=0, mass=0.12,
                          materials=[(2, 0.25, 'felt'), (2, 1.01, 'shell')])
        return [tb, P.whiteboard((0.08, 0.03)), tool], 'eraser'
    if scene == 'pan':
        return [tb, P.saucepan((-0.10, 0.05), yaw=-30),
                P.beads((-0.10, 0.05), n=14, r=0.008, ring=0.045, z0=T + 0.02, name='food',
                        colors=((0.92, 0.85, 0.70, 1), (0.30, 0.55, 0.25, 1))),
                P.stove((0.24, 0.05))], 'pan'
    if scene == 'screw':
        tool = P.dtb_tool('screwdriver', 'screwdriver', 'short_screwdriver', (-0.28, 0.15), yaw=0, mass=0.08, tip_site=True,
                          materials=[(0, 0.60, 'plastic'), (0, 1.01, 'steel')])
        return [tb, tool, P.screw_block((0.10, 0.05), slot_deg=30.0)], 'screwdriver'
    if scene == 'flip':
        gr = P.griddle((0.08, 0.04))
        tool = P.dtb_tool('spatula', 'spatula', 'flat_spatula', (-0.32, 0.17), yaw=0, mass=0.12,
                          materials=[(0, 0.60, 'plastic'), (0, 1.01, 'stainless')], thin_plate=(0.62, 2, 0.002, 'stainless'))
        return [tb, gr, P.pancake((0.09, 0.04), gr.meta['top']), tool], 'spatula'
    raise KeyError(scene)


def scene_xml(scene):
    props, tool = _scene_props(scene)
    assets = ''.join(a for p in props for a in p.asset)
    bodies = ''.join(p.body for p in props).replace('<site name=', '<site group="4" name=')   # helper sites stay hidden
    cams = ''.join(f'<body name="look_{k}" pos="{P.f3(t, 4)}"/><camera name="{k}" mode="targetbody" target="look_{k}" '
                   f'pos="{P.f3(p, 3)}" fovy="{f}"/>' for k, (p, t, f) in CAMS.items())
    xml = f'''<mujoco model="str_{scene}">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" cone="elliptic" impratio="10" integrator="implicitfast" iterations="60"/>
  <visual><global offwidth="1600" offheight="1200"/><quality shadowsize="4096"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5"/></visual>
  <asset>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.82 0.83 0.84" rgb2="0.74 0.75 0.77" width="512" height="512"/>
    <material name="floor" texture="floor" texrepeat="6 6"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.94 0.96" rgb2="0.78 0.80 0.84" width="256" height="256"/>
    {assets}
  </asset>
  <worldbody>
    <light pos="0.6 -0.6 2.0" dir="-0.3 0.4 -1" diffuse="0.7 0.7 0.7" castshadow="true"/>
    <light pos="-0.8 0.3 1.8" dir="0.4 -0.2 -1" diffuse="0.25 0.25 0.25" castshadow="false"/>
    <geom name="floor" type="plane" size="3 3 0.1" material="floor"/>
    {bodies}
    {cams}
  </worldbody>
</mujoco>'''
    files = {k: v for p in props for k, v in p.files.items()}
    return xml, files, props, tool


def build(scene, robot, float_hand=False, grasp_weld=False):
    """robot 'sharpa' or 'franka'. float_hand: the Sharpa hand without the arm (R3-4). grasp_weld: an inactive weld
    'grasp' between the palm and the tool, switched on by the skills once the hand holds the tool."""
    xml, files, props, tool = scene_xml(scene)
    spec = mujoco.MjSpec.from_string(xml, assets=files)
    R.attach(spec, robot, float_hand=float_hand)
    if grasp_weld and robot == 'sharpa':
        eq = spec.add_equality()
        eq.name, eq.type, eq.objtype = 'grasp', mujoco.mjtEq.mjEQ_WELD, mujoco.mjtObj.mjOBJ_BODY
        eq.name1, eq.name2, eq.active = 'iiwa_palmleft_hand_C_MC', tool, False
    m = spec.compile()
    for p in props:                              # rescale a body with a stated mass (the scans carry the URDF mass)
        if p.meta.get('mass') and p.name in [m.body(b).name for b in range(m.nbody)]:
            b = m.body(p.name).id
            k = p.meta['mass'] / m.body_mass[b]
            m.body_mass[b] *= k
            m.body_inertia[b] *= k
    if scene == 'pull':                          # the nail's shank (contype 2) meets the hammer only, not its block
        hb = m.body(tool).id
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == hb and m.geom_contype[g]:
                m.geom_contype[g] |= 2
                m.geom_conaffinity[g] |= 2
    mujoco.mj_setConst(m, mujoco.MjData(m))     # derived constants (invweight0 ...) follow the new masses
    m.stat.extent, m.stat.center[2] = EXTENT, CENTER_Z
    return m, dict(scene=scene, robot=robot, tool=tool, props={p.name: p.meta for p in props})
