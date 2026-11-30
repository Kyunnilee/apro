"""The objects of the tool scenes as MuJoCo XML: scanned DexToolBench tools and parametric props.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .robots import STR, TABLE_TOP

T = TABLE_TOP
DTB = STR / 'dextoolbench'

# material name -> rgba, density kg/m^3, friction
MAT = {
    'pine':      ((0.80, 0.63, 0.42, 1), 500, 0.6),
    'steel':     ((0.62, 0.64, 0.67, 1), 7850, 0.4),
    'stainless': ((0.78, 0.79, 0.81, 1), 8000, 0.4),
    'aluminium': ((0.70, 0.71, 0.73, 1), 2700, 0.4),
    'ash':       ((0.84, 0.69, 0.48, 1), 670, 0.5),
    'beech':     ((0.86, 0.70, 0.52, 1), 720, 0.5),
    'paper':     ((0.97, 0.97, 0.95, 1), 700, 0.5),
    'paper_c':   ((0.90, 0.88, 0.82, 1), 60, 0.5),    # crumpled paper ball (mostly air)
    'sponge':    ((0.98, 0.82, 0.20, 1), 30, 1.0),
    'scrub':     ((0.20, 0.55, 0.30, 1), 60, 1.0),
    'glass_blk': ((0.06, 0.06, 0.07, 1), 2500, 0.3),
    'plastic':   ((0.20, 0.45, 0.60, 1), 1100, 0.5),
    'ferrule':   ((0.15, 0.15, 0.16, 1), 2500, 0.4),   # thin tinplate band: effective density of its solid hull part
    'bristle':   ((0.90, 0.80, 0.55, 1), 350, 0.6),    # packed hog bristle, air included
    'felt':      ((0.90, 0.80, 0.30, 1), 450, 0.6),
    'shell':     ((0.15, 0.30, 0.45, 1), 300, 0.5),    # hollow moulded plastic handle, air included
    'bakelite':  ((0.10, 0.10, 0.11, 1), 1300, 0.6),
}


@dataclass
class Prop:
    name: str
    asset: list = field(default_factory=list)
    body: str = ''
    meta: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)


def f3(v, nd=4):
    return ' '.join(f'{x:.{nd}f}' for x in v)


def mat_xml(name, rgba, spec=0.3, shin=0.3, refl=0.0, tex=None):
    t = f' texture="{tex}"' if tex else ''
    return f'<material name="{name}" rgba="{f3(rgba, 3)}" specular="{spec}" shininess="{shin}" reflectance="{refl}"{t}/>'


# ---------------------------------------------------------------- meshes
def obj_text(V, F, UV=None):
    lines = [f'v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n' for v in V]
    if UV is not None:
        lines += [f'vt {t[0]:.6f} {t[1]:.6f}\n' for t in UV]
        lines += ['f ' + ' '.join(f'{i + 1}/{i + 1}' for i in f) + '\n' for f in F]
    else:
        lines += ['f ' + ' '.join(str(i + 1) for i in f) + '\n' for f in F]
    return ''.join(lines)


def read_obj_v(lines):
    """vertex positions of an OBJ (a path or its lines)"""
    if not isinstance(lines, (list, tuple)):
        lines = open(lines).read().splitlines(True)
    return np.array([[float(x) for x in l.split()[1:4]] for l in lines if l.startswith('v ')])


def lathe(profile, n=48):
    """closed (r, z) polyline revolved about z -> V, F"""
    P = np.asarray(profile, float)
    V, F = [], []
    for k in range(n):
        a = 2 * math.pi * k / n
        for r, z in P:
            V.append((r * math.cos(a), r * math.sin(a), z))
    m = len(P)
    for k in range(n):
        k2 = (k + 1) % n
        for i in range(m - 1):
            a, b, c, d = k * m + i, k * m + i + 1, k2 * m + i + 1, k2 * m + i
            F += [(a, b, c), (a, c, d)]
    return np.array(V), F


def container_profile(r_bot, r_top, h, wall, lip=0.0):
    """solid-walled open container profile: outer bottom -> outer rim -> inner rim -> inner floor -> axis"""
    return [(0, 0), (r_bot, 0), (r_top, h), (r_top + lip, h), (r_top + lip, h + 0.001), (r_top - wall, h + 0.001),
            (r_bot - wall, wall), (0, wall)]


def container_collision(name, r_bot, r_top, h, wall, mat, n=20):
    """bottom cylinder + n wall boxes on the cone between r_bot and r_top (body frame, base at z = 0)"""
    tilt = math.atan2(r_top - r_bot, h)
    slant = math.hypot(h, r_top - r_bot)
    rm = (r_bot + r_top) / 2 - wall / 2
    seg = 2 * math.pi * (rm + wall) / n * 0.62
    gs = [f'<geom name="{name}_floor" type="cylinder" size="{r_bot:.4f} {wall / 2:.4f}" pos="0 0 {wall / 2:.4f}" '
          f'material="{mat}" group="3"/>']
    for k in range(n):
        a = 2 * math.pi * k / n
        ca, sa = math.cos(a), math.sin(a)
        R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array(
            [[math.cos(tilt), 0, math.sin(tilt)], [0, 1, 0], [-math.sin(tilt), 0, math.cos(tilt)]])
        q = mat2quat(R)
        gs.append(f'<geom name="{name}_wall{k}" type="box" size="{wall / 2:.4f} {seg:.4f} {slant / 2:.4f}" '
                  f'pos="{rm * ca:.4f} {rm * sa:.4f} {h / 2:.4f}" quat="{f3(q, 6)}" material="{mat}" group="3"/>')
    return gs


def mat2quat(R):
    R = np.asarray(R, float)
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return np.array([w, x, y, z])


def yaw_quat(deg):
    a = math.radians(deg) / 2
    return np.array([math.cos(a), 0, 0, math.sin(a)])


# ---------------------------------------------------------------- DexToolBench tools
def _part_material(c, lo, hi, materials):
    for ax, upto, mat in materials:
        if (c[ax] - lo[ax]) / (hi[ax] - lo[ax]) <= upto:
            return mat
    return materials[-1][2]


def dtb_tool(name, category, obj, xy, yaw=0.0, scale=1.0, mass=None, materials=None, tip_site=False, thin_plate=None,
             claw=None):
    """a scanned DexToolBench tool lying on the table.

        materials: per-part materials along the scan; thin_plate: a thin blade as boxes; claw: a solid claw head.
    """
    d = DTB / category / obj
    vis = d / f'{obj}.obj'
    parts = sorted((d / f'{obj}_collision').glob('decomp_*.obj'), key=lambda p: int(re.findall(r'\d+', p.stem)[-1]))
    files = {}
    vis_file = str(vis)
    if thin_plate:     # flatten the blade along its length (the scan's turner curves up toward its edge)
        V0 = read_obj_v(vis)
        lo0, hi0 = V0[:, 0].min(), V0[:, 0].max()
        xb = lo0 + thin_plate[0] * (hi0 - lo0)
        B = V0[V0[:, 0] >= xb]
        cf = np.polyfit(B[:, 0], B[:, 2], 3)
        lines = []
        for l in open(vis):
            if l.startswith('v '):
                x, y, z = (float(v) for v in l.split()[1:4])
                if x >= xb:
                    z -= np.polyval(cf, x) - np.polyval(cf, xb)
                l = f'v {x:.6f} {y:.6f} {z:.6f}\n'
            lines.append(l)
        vis_file = f'{obj}_flat.obj'
        files[vis_file] = ''.join(lines).encode()
        V = read_obj_v(lines) * scale
    else:
        V = read_obj_v(vis) * scale
    zmin = V[:, 2].min()
    x0, x1 = V[:, 0].min(), V[:, 0].max()
    lo, hi = V.min(0), V.max(0)
    s = f'{scale:.4f} ' * 3
    asset = [f'<texture name="{name}_tex" type="2d" file="{d / "material_0.png"}"/>',
             mat_xml(f'{name}_mat', (1, 1, 1, 1), 0.3, 0.3, 0.0, f'{name}_tex'),
             f'<mesh name="{name}_vis" file="{vis_file}" scale="{s}"/>']
    geoms = [f'<geom name="{name}_vis" type="mesh" mesh="{name}_vis" material="{name}_mat" contype="0" conaffinity="0" '
             f'group="1" mass="0"/>']
    plate_from = thin_plate[0] if thin_plate else None
    for i, p in enumerate(parts):
        c = read_obj_v(p).mean(0) * scale
        if plate_from is not None and (c[0] - x0) / (x1 - x0) > plate_from:
            continue
        if claw and (c[0] - x0) / (x1 - x0) > 0.75 and c[1] > claw['y0']:
            continue
        asset.append(f'<mesh name="{name}_c{i}" file="{p}" scale="{s}"/>')
        mat = _part_material(c, lo, hi, materials)
        geoms.append(f'<geom name="{name}_c{i}" type="mesh" mesh="{name}_c{i}" density="{MAT[mat][1]}" '
                     f'friction="{MAT[mat][2]} 0.005 0.0001" condim="4" group="3" rgba="0.8 0.3 0.3 0.5"/>')
    if thin_plate:
        fr, nseg, th, pm = thin_plate
        xs = np.linspace(x0 + fr * (x1 - x0), x1, nseg + 1)
        for k in range(nseg):
            S_ = V[(V[:, 0] >= xs[k]) & (V[:, 0] <= xs[k + 1])]
            b, a = np.polyfit(S_[:, 0], S_[:, 2], 1)
            xm = (xs[k] + xs[k + 1]) / 2
            zm = a + b * xm
            ym = (S_[:, 1].max() + S_[:, 1].min()) / 2
            hy = np.ptp(S_[:, 1]) / 2
            hx = (xs[k + 1] - xs[k]) / 2 / math.cos(math.atan(b)) + 0.002
            pitch = -math.atan(b)
            q = np.array([math.cos(pitch / 2), 0, math.sin(pitch / 2), 0])
            geoms.append(f'<geom name="{name}_plate{k}" type="box" size="{hx:.4f} {hy:.4f} {th / 2:.4f}" pos="{xm:.4f} {ym:.4f} {zm:.4f}" '
                         f'quat="{f3(q, 6)}" density="{MAT[pm][1]}" friction="0.2 0.005 0.0001" condim="4" group="3"/>')   # an oiled turner
    if claw:
        Hd = V[(V[:, 0] - x0) / (x1 - x0) > 0.75 - 0.15]
        sets = [('root', Hd[(Hd[:, 1] > claw['y0'] - 0.002) & (Hd[:, 1] <= claw['y_slot'] + 0.001)]),
                ('pos', Hd[(Hd[:, 1] > claw['y_slot']) & (Hd[:, 2] > claw['half_gap'])]),
                ('neg', Hd[(Hd[:, 1] > claw['y_slot']) & (Hd[:, 2] < -claw['half_gap'])])]
        for k, (tag, Q) in enumerate(sets):
            Q = np.unique(np.round(Q, 4), axis=0)
            asset.append(f'<mesh name="{name}_claw{k}" vertex="{" ".join(f"{v:.4f}" for v in Q.reshape(-1))}"/>')
            geoms.append(f'<geom name="{name}_claw_{tag}" type="mesh" mesh="{name}_claw{k}" density="{MAT["steel"][1]}" '
                         f'friction="{MAT["steel"][2]} 0.005 0.0001" condim="4" group="3" rgba="0.3 0.3 0.8 0.5"/>')
    if tip_site:  # the +x end's centre (screwdriver blade tip)
        E = V[V[:, 0] > x1 - 0.003]
        geoms.append(f'<site name="{name}_tip" pos="{x1:.4f} {E[:, 1].mean():.4f} {E[:, 2].mean():.4f}" size="0.001"/>')
    q = yaw_quat(yaw)
    body = (f'<body name="{name}" pos="{xy[0]:.4f} {xy[1]:.4f} {T - zmin + 0.003:.4f}" quat="{f3(q, 6)}">'
            f'<freejoint name="{name}"/>{"".join(geoms)}</body>')
    return Prop(name, asset, body, dict(mass=mass), files)


# ---------------------------------------------------------------- parametric props
def table(hx=0.45, y0=-0.20, y1=0.25, color=(0.55, 0.42, 0.30, 1)):
    hy, yc = (y1 - y0) / 2, (y0 + y1) / 2
    return Prop('table', [mat_xml('table', color, 0.15, 0.2)],
                f'<geom name="table" type="box" pos="0 {yc:.3f} {T / 2:.4f}" size="{hx} {hy:.3f} {T / 2:.4f}" '
                f'material="table" friction="0.5 0.005 0.0001"/>', dict(hx=hx, y0=y0, y1=y1))


def debris(xy, n=10, seed=0, spread=0.06):
    """crumpled-paper balls and flat scraps"""
    rng = np.random.default_rng(seed)
    bodies, names = [], []
    for i in range(n):
        x, y = xy[0] + rng.uniform(-spread, spread), xy[1] + rng.uniform(-spread * 0.7, spread * 0.7)
        nm = f'debris{i}'
        names.append(nm)
        if i % 3 == 2:          # flat scrap
            sz = (rng.uniform(0.012, 0.02), rng.uniform(0.008, 0.014), 0.0015)
            g = (f'<geom type="box" size="{f3(sz)}" material="m_paper" density="700" friction="0.5 0.005 0.0001"/>')
            z = T + sz[2] + 0.001
        else:                   # crumpled ball (ellipsoid; rolling friction keeps it from rolling away)
            r = rng.uniform(0.010, 0.016)
            g = (f'<geom type="ellipsoid" size="{r:.4f} {r * 0.85:.4f} {r * 0.75:.4f}" material="m_paper_c" density="60" '
                 f'friction="0.6 0.01 0.004" condim="6"/>')
            z = T + r * 0.75 + 0.001
        bodies.append(f'<body name="{nm}" pos="{x:.4f} {y:.4f} {z:.4f}" quat="{f3(yaw_quat(rng.uniform(0, 360)), 5)}">'
                      f'<freejoint name="{nm}"/>{g}</body>')
    asset = [mat_xml('m_paper', MAT['paper'][0]), mat_xml('m_paper_c', MAT['paper_c'][0])]
    return Prop('debris', asset, ''.join(bodies), dict(names=names))


def trash_bin(xy, r=0.13, h=None, wall=0.006):
    """an open bin on the floor beside the table, its rim 2 cm below the table top"""
    h = (T - 0.02) if h is None else h
    V, F = lathe(container_profile(r * 0.85, r, h, wall, lip=0.004), 48)
    asset = [mat_xml('m_bin', (0.20, 0.42, 0.62, 1), 0.3, 0.3), '<mesh name="bin_vis" file="bin.obj"/>']
    g = ['<geom name="bin_vis" type="mesh" mesh="bin_vis" material="m_bin" contype="0" conaffinity="0" group="1"/>']
    g += container_collision('bin', r * 0.85, r, h, wall, 'm_bin', n=24)
    body = f'<body name="bin" pos="{xy[0]:.4f} {xy[1]:.4f} 0">{"".join(g)}</body>'
    return Prop('bin', asset, body, dict(r=r, h=h, xy=list(xy)), {'bin.obj': obj_text(V, F).encode()})


def nail_block(xy, yaw=0.0, frictionloss=600.0, out0=0.035, shaft=0.06, head_r=0.0055, shaft_r=0.0022, pull=False,
               size=(0.075, 0.05)):
    """a pine block fixed to the table with a nail in it: the nail slides along z against Coulomb friction
    `frictionloss` N (hammer: it can only go in, by up to out0).
    pull: the nail can only come out (up to 2 mm short of the length in the wood), and its shaft (contype/conaffinity 2)
    collides with the hammer only, so the shank can sit in the claw's slot."""
    bx, by, bz = size[0], size[1], 0.03
    top = T + 2 * bz
    asset = [mat_xml('m_pine', MAT['pine'][0], 0.1, 0.2), mat_xml('m_nail', MAT['steel'][0], 0.8, 0.8, 0.1)]
    q = yaw_quat(yaw)
    rng = f'-0.003 {shaft - out0 - 0.002:.4f}' if pull else f'{-out0:.4f} 0'
    sc = 'contype="2" conaffinity="2"' if pull else 'contype="0" conaffinity="0"'
    fr = ' friction="0.4 0.005 0.0001"' if pull else ''
    body = (f'<body name="block" pos="{xy[0]:.4f} {xy[1]:.4f} {T + bz:.4f}" quat="{f3(q, 6)}">'
            f'<geom name="block" type="box" size="{bx} {by} {bz}" material="m_pine" friction="0.6 0.005 0.0001"/>'
            f'<site name="block_top" pos="0 0 {bz}" size="0.002"/>'
            f'<body name="nail" pos="0 0 {bz + out0 - shaft / 2:.4f}" gravcomp="1">'
            f'<joint name="nail" type="slide" axis="0 0 1" range="{rng}" frictionloss="{frictionloss}" damping="2" armature="0.001"/>'
            f'<geom name="nail_shaft" type="cylinder" size="{shaft_r} {shaft / 2:.4f}" material="m_nail" {sc} density="7850"{fr}/>'
            f'<geom name="nail_head" type="cylinder" size="{head_r} {0.0015 if pull else 0.001}" pos="0 0 {shaft / 2:.4f}" material="m_nail" density="7850" condim="4"/>'
            f'</body></body>')
    return Prop('nail', asset, body, dict(out0=out0, top=top, shaft=shaft, head_r=head_r, shaft_r=shaft_r,
                                          embedded=round(shaft - out0, 4)))


def bowl(xy, r_top=0.085, r_bot=0.045, h=0.065, wall=0.005):
    V, F = lathe(container_profile(r_bot, r_top, h, wall, lip=0.002), 48)
    asset = [mat_xml('m_bowl', (0.93, 0.93, 0.90, 1), 0.5, 0.6, 0.02), '<mesh name="bowl_vis" file="bowl.obj"/>']
    g = ['<geom name="bowl_vis" type="mesh" mesh="bowl_vis" material="m_bowl" contype="0" conaffinity="0" group="1"/>']
    g += [s.replace('group="3"', 'group="3" density="2300" friction="0.5 0.005 0.0001"')
          for s in container_collision('bowl', r_bot, r_top, h, wall, 'm_bowl', n=20)]
    body = f'<body name="bowl" pos="{xy[0]:.4f} {xy[1]:.4f} {T + 0.0005:.4f}"><freejoint name="bowl"/>{"".join(g)}</body>'
    return Prop('bowl', asset, body, dict(r_top=r_top, r_bot=r_bot, h=h, xy=list(xy), mass=0.30),
                {'bowl.obj': obj_text(V, F).encode()})


def beads(center, n=36, r=0.0065, colors=((0.85, 0.20, 0.15, 1), (0.95, 0.80, 0.20, 1)), ring=0.035, seed=1, z0=None,
          name='bead'):
    """pieces in a container, two colours on two halves (x < 0 colour 0, x > 0 colour 1)"""
    rng = np.random.default_rng(seed)
    asset = [mat_xml(f'm_{name}{k}', c, 0.4, 0.5) for k, c in enumerate(colors)]
    bodies, names = [], []
    z0 = (T + 0.02) if z0 is None else z0
    for i in range(n):
        side = i % 2
        a = rng.uniform(-math.pi / 2, math.pi / 2) + (math.pi if side == 0 else 0)
        rr = math.sqrt(rng.uniform(0, 1)) * ring
        x, y = center[0] + rr * math.cos(a), center[1] + rr * math.sin(a)
        z = z0 + (i // 12) * 2.2 * r
        nm = f'{name}{i}'
        names.append((nm, side))
        bodies.append(f'<body name="{nm}" pos="{x:.4f} {y:.4f} {z:.4f}"><freejoint name="{nm}"/><geom type="sphere" size="{r}" '
                      f'material="m_{name}{side}" density="1000" friction="0.4 0.005 0.0001" condim="4"/></body>')
    return Prop(name, asset, ''.join(bodies), dict(names=names))


def wooden_spoon(xy, yaw=0.0, L=0.26):
    """beech spoon: a handle capsule along +x from 0, an ellipsoid bowl at the far end"""
    asset = [mat_xml('m_beech', MAT['beech'][0], 0.2, 0.3)]
    bowl_a, bowl_b, bowl_c = 0.032, 0.022, 0.006
    hl = L - 2 * bowl_a
    q = yaw_quat(yaw)
    body = (f'<body name="spoon" pos="{xy[0]:.4f} {xy[1]:.4f} {T + bowl_c + 0.001:.4f}" quat="{f3(q, 6)}"><freejoint name="spoon"/>'
            f'<geom name="spoon_handle" type="capsule" fromto="0 0 0 {hl:.4f} 0 0" size="0.0065" material="m_beech" density="720" '
            f'friction="0.5 0.005 0.0001" condim="4"/>'
            f'<geom name="spoon_bowl" type="ellipsoid" size="{bowl_a} {bowl_b} {bowl_c}" pos="{hl + bowl_a * 0.9:.4f} 0 0" '
            f'material="m_beech" density="720"/><site name="spoon_tip" pos="{hl + 2 * bowl_a * 0.9:.4f} 0 0" size="0.002"/></body>')
    return Prop('spoon', asset, body)


def sponge(xy, yaw=0.0, size=(0.05, 0.034, 0.016)):
    """kitchen sponge: yellow foam with a green scrub layer on top, soft contact (solref 0.02)"""
    sx, sy, sz = size
    asset = [mat_xml('m_sponge', MAT['sponge'][0], 0.05, 0.05), mat_xml('m_scrub', MAT['scrub'][0], 0.05, 0.05)]
    q = yaw_quat(yaw)
    body = (f'<body name="sponge" pos="{xy[0]:.4f} {xy[1]:.4f} {T + sz + 0.001:.4f}" quat="{f3(q, 6)}"><freejoint name="sponge"/>'
            f'<geom name="sponge_foam" type="box" size="{sx} {sy} {sz * 0.75:.4f}" pos="0 0 {-sz * 0.25:.4f}" material="m_sponge" '
            f'density="30" friction="1.0 0.01 0.001" condim="6" solref="0.02 1" solimp="0.8 0.95 0.004"/>'
            f'<geom name="sponge_scrub" type="box" size="{sx} {sy} {sz * 0.25:.4f}" pos="0 0 {sz * 0.75:.4f}" material="m_scrub" density="60"/>'
            f'</body>')
    return Prop('sponge', asset, body)


def canvas(name, xy, w, h, z, res=1000, base=(1, 1, 1), spec=0.15, shin=0.3):
    """a dynamic-texture surface (draw / erase / wipe): a uv quad at height z with texture `<name>_tex` (res px per m),
    visual only; mechanics.Surface paints into it"""
    W, H = int(round(w * res)), int(round(h * res))
    V = np.array([[-w / 2, -h / 2, 0], [w / 2, -h / 2, 0], [w / 2, h / 2, 0], [-w / 2, h / 2, 0]])
    UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    asset = [f'<texture name="{name}_tex" type="2d" builtin="flat" width="{W}" height="{H}" rgb1="{f3(base, 3)}" rgb2="{f3(base, 3)}"/>',
             f'<material name="{name}_mat" texture="{name}_tex" specular="{spec}" shininess="{shin}"/>',
             f'<mesh name="{name}_quad" file="{name}.obj" inertia="shell"/>']
    body = (f'<geom name="{name}" type="mesh" mesh="{name}_quad" pos="{xy[0]:.4f} {xy[1]:.4f} {z:.5f}" material="{name}_mat" '
            f'contype="0" conaffinity="0" group="1"/>')
    return Prop(name, asset, body, dict(xy=list(xy), w=w, h=h, z=z, W=W, H=H, base=list(base)),
                {f'{name}.obj': obj_text(V, [(0, 1, 2), (0, 2, 3)], UV).encode()})


def whiteboard(xy, w=0.36, h=0.26, thick=0.012):
    """a whiteboard lying on the table (aluminium frame), with a canvas on its writing face"""
    top = T + thick
    asset = [mat_xml('m_wb', (0.96, 0.96, 0.97, 1), 0.4, 0.6, 0.02), mat_xml('m_frame', MAT['aluminium'][0], 0.7, 0.6, 0.1)]
    fr = 0.012
    g = [f'<geom name="wb" type="box" pos="{xy[0]:.4f} {xy[1]:.4f} {T + thick / 2:.4f}" size="{w / 2:.4f} {h / 2:.4f} {thick / 2:.4f}" '
         f'material="m_wb" friction="0.25 0.005 0.0001"/>']
    for k, (dx, dy, sx, sy) in enumerate([(0, h / 2 + fr / 2, w / 2 + fr, fr / 2), (0, -h / 2 - fr / 2, w / 2 + fr, fr / 2),
                                          (w / 2 + fr / 2, 0, fr / 2, h / 2), (-w / 2 - fr / 2, 0, fr / 2, h / 2)]):
        g.append(f'<geom name="wb_frame{k}" type="box" pos="{xy[0] + dx:.4f} {xy[1] + dy:.4f} {T + thick * 0.6:.4f}" '
                 f'size="{sx:.4f} {sy:.4f} {thick * 0.6:.4f}" material="m_frame"/>')
    cv = canvas('board', xy, w - 0.004, h - 0.004, top + 0.0003)
    return Prop('whiteboard', asset + cv.asset, ''.join(g) + cv.body, dict(top=top, canvas=cv.meta, w=w, h=h), cv.files)


def stove(xy, size=(0.15, 0.17, 0.025)):
    """a portable induction cooker: black glass top with an orange burner ring"""
    sx, sy, sz = size
    top = T + 2 * sz
    asset = [mat_xml('m_stove', (0.16, 0.16, 0.17, 1), 0.3, 0.3), mat_xml('m_glass', MAT['glass_blk'][0], 0.9, 0.9, 0.2),
             mat_xml('m_ring', (0.85, 0.30, 0.10, 1), 0.5, 0.5)]
    V, F = lathe([(0.075, 0), (0.082, 0), (0.082, 0.0008), (0.075, 0.0008), (0.075, 0)], 64)
    asset.append('<mesh name="ring" file="ring.obj"/>')
    yb = xy[1] - sy + 0.025
    g = (f'<body name="stove" pos="{xy[0]:.4f} {xy[1]:.4f} {T + sz:.4f}">'
         f'<geom name="stove" type="box" size="{sx} {sy} {sz * 0.92:.4f}" pos="0 0 {-sz * 0.08:.4f}" material="m_stove"/>'
         f'<geom name="stove_glass" type="box" size="{sx - 0.005:.4f} {sy - 0.005:.4f} {sz * 0.08:.4f}" pos="0 0 {sz * 0.92:.4f}" '
         f'material="m_glass" friction="0.4 0.005 0.0001"/>'
         f'<geom name="burner_ring" type="mesh" mesh="ring" pos="0 0.012 {sz + 0.0002:.4f}" material="m_ring" contype="0" conaffinity="0"/>'
         f'<geom name="stove_panel" type="box" size="0.05 0.008 0.0005" pos="0 {yb - xy[1]:.4f} {sz + 0.0002:.4f}" rgba="0.3 0.6 0.9 1" '
         f'contype="0" conaffinity="0"/><site name="burner" pos="0 0.012 {sz:.4f}" size="0.003"/></body>')
    return Prop('stove', asset, g, dict(top=top, burner_xy=[xy[0], xy[1] + 0.012], burner_r=0.082),
                {'ring.obj': obj_text(V, F).encode()})


# ---------------------------------------------------------------- open marker (the scan split at its cap line)
def _split_obj(src, x_cut, x_cut_b=None):
    """split an OBJ with v/vt faces by face centroid: x < x_cut -> part 0, x >= x_cut_b (default x_cut) -> part 1
    (faces in between are dropped). Returns [(obj text, vertices)] for the two parts."""
    x_cut_b = x_cut if x_cut_b is None else x_cut_b
    V, VT, F = [], [], []
    for l in open(src):
        if l.startswith('v '):
            V.append([float(x) for x in l.split()[1:4]])
        elif l.startswith('vt '):
            VT.append([float(x) for x in l.split()[1:3]])
        elif l.startswith('f '):
            F.append([tuple(int(i) - 1 if i else -1 for i in (w.split('/') + ['', ''])[:2]) for w in l.split()[1:]])
    V, VT = np.array(V), np.array(VT)
    outs = []
    for side in (0, 1):
        cx = lambda f: V[[i for i, _ in f]][:, 0].mean()  # noqa: E731
        keep = [f for f in F if (cx(f) >= x_cut_b if side else cx(f) < x_cut)]
        vi = sorted({i for f in keep for i, _ in f})
        ti = sorted({j for f in keep for _, j in f if j >= 0})
        vm, tm = {o: n for n, o in enumerate(vi)}, {o: n for n, o in enumerate(ti)}
        lines = ['mtllib material.mtl\n']
        lines += ['v %.6f %.6f %.6f\n' % tuple(V[i]) for i in vi]
        lines += ['vt %.6f %.6f\n' % tuple(VT[j]) for j in ti]
        lines += ['f ' + ' '.join(f'{vm[i] + 1}/{tm[j] + 1}' if j >= 0 else f'{vm[i] + 1}' for i, j in f) + '\n' for f in keep]
        outs.append((''.join(lines), V[vi]))
    return outs


def marker_open(xy, yaw=0.0, x_cap=0.040, mass_barrel=0.012, mass_cap=0.004):
    """the DexToolBench Sharpie with its cap off: body 'marker' = the scanned barrel + a grey tapered tip + the black felt
    nib (geom 'marker_nib'), body 'marker_cap' = the scanned cap lying a few cm past the open tip"""
    d = DTB / 'marker' / 'sharpie_marker'
    (barrel_obj, B), (cap_obj, C) = _split_obj(d / 'sharpie_marker.obj', x_cap, x_cut_b=x_cap + 0.005)
    cy, cz = B[:, 1].mean(), B[:, 2].mean()                 # barrel axis
    rb = (np.ptp(B[:, 1]) + np.ptp(B[:, 2])) / 4
    xb0, xb1 = B[:, 0].min(), B[:, 0].max()
    tip_len, nib_len = 0.011, 0.005
    V, F = lathe([(0, 0), (rb * 0.92, 0), (rb * 0.80, tip_len * 0.35), (0.0032, tip_len), (0, tip_len)], 32)
    V = V[:, [2, 0, 1]]                                      # lathe axis z -> x
    files = {'marker_barrel.obj': barrel_obj.encode(), 'marker_cap.obj': cap_obj.encode(),
             'marker_tip.obj': obj_text(V, F).encode()}
    asset = [f'<texture name="marker_tex" type="2d" file="{d / "material_0.png"}"/>',
             mat_xml('marker_mat', (1, 1, 1, 1), 0.3, 0.3, 0.0, 'marker_tex'),
             mat_xml('m_tipgrey', (0.55, 0.56, 0.58, 1), 0.3, 0.3), mat_xml('m_felt', (0.05, 0.05, 0.07, 1), 0.0, 0.0),
             '<mesh name="marker_barrel" file="marker_barrel.obj"/>', '<mesh name="marker_cap" file="marker_cap.obj"/>',
             '<mesh name="marker_tip" file="marker_tip.obj"/>']
    xt = xb1 - 0.001                                         # the tip starts at the barrel's front end
    xn = xt + tip_len
    m_tip = 0.0015
    barrel = (f'<geom name="marker_vis" type="mesh" mesh="marker_barrel" material="marker_mat" contype="0" conaffinity="0" group="1" mass="0"/>'
              f'<geom name="marker_body" type="capsule" fromto="{xb0 + rb:.4f} {cy:.4f} {cz:.4f} {xb1 - rb * 0.3:.4f} {cy:.4f} {cz:.4f}" size="{rb:.4f}" '
              f'mass="{mass_barrel:.4f}" friction="0.5 0.005 0.0001" condim="4" group="3"/>'
              f'<geom name="marker_tipvis" type="mesh" mesh="marker_tip" pos="{xt:.4f} {cy:.4f} {cz:.4f}" material="m_tipgrey" contype="0" conaffinity="0" mass="0"/>'
              f'<geom name="marker_tipcol" type="capsule" fromto="{xt:.4f} {cy:.4f} {cz:.4f} {xn - 0.002:.4f} {cy:.4f} {cz:.4f}" size="0.0042" '
              f'mass="{m_tip}" group="3"/>'
              f'<geom name="marker_feltvis" type="capsule" fromto="{xn - 0.001:.4f} {cy:.4f} {cz:.4f} {xn + nib_len - 0.0016:.4f} {cy:.4f} {cz:.4f}" size="0.0016" '
              f'material="m_felt" contype="0" conaffinity="0" mass="0"/>'
              f'<geom name="marker_nib" type="sphere" size="0.0016" pos="{xn + nib_len - 0.0016:.4f} {cy:.4f} {cz:.4f}" material="m_felt" mass="0.0002" '
              f'friction="0.3 0.005 0.0001" condim="4"/>'
              f'<site name="marker_tip" pos="{xn + nib_len:.4f} {cy:.4f} {cz:.4f}" size="0.001"/>')
    zmin = cz - rb
    q = yaw_quat(yaw)
    body = (f'<body name="marker" pos="{xy[0]:.4f} {xy[1]:.4f} {T - zmin + 0.002:.4f}" quat="{f3(q, 6)}"><freejoint name="marker"/>{barrel}</body>')
    cxy = (xy[0] + 0.12, xy[1] - 0.01)
    ccy, ccz = C[:, 1].mean(), C[:, 2].mean()
    rc = (np.ptp(C[:, 1]) + np.ptp(C[:, 2])) / 4
    body += (f'<body name="marker_cap" pos="{cxy[0] - C[:, 0].mean():.4f} {cxy[1]:.4f} {T - C[:, 2].min() + 0.002:.4f}" quat="{f3(yaw_quat(yaw + 55), 6)}">'
             f'<freejoint name="marker_cap"/><geom name="marker_capvis" type="mesh" mesh="marker_cap" material="marker_mat" contype="0" conaffinity="0" group="1" mass="0"/>'
             f'<geom name="marker_capcol" type="capsule" fromto="{C[:, 0].min() + rc:.4f} {ccy:.4f} {ccz:.4f} {C[:, 0].max() - rc:.4f} {ccy:.4f} {ccz:.4f}" '
             f'size="{rc:.4f}" mass="{mass_cap}" group="3"/></body>')
    return Prop('marker', asset, body, {}, files)


# ---------------------------------------------------------------- one-handed saucepan
def saucepan(xy, yaw=-30.0, r=0.085, h=0.07, handle_len=0.17, m_base=0.26, m_wall=0.20, m_handle=0.09):
    """stainless saucepan with a clad (heavier) base and one long bakelite handle along body -x; geom masses are set
    directly (the centre of mass sits in the pan, slightly toward the handle)"""
    wall = 0.0025
    V, F = lathe(container_profile(r * 0.96, r, h, wall * 2, lip=0.003), 64)
    asset = [mat_xml('m_pan', MAT['stainless'][0], 0.9, 0.8, 0.15), mat_xml('m_pan_h', MAT['bakelite'][0], 0.3, 0.3),
             mat_xml('m_broth', (0.70, 0.30, 0.10, 1), 0.6, 0.8, 0.05), '<mesh name="pan_vis" file="pan.obj"/>']
    g = ['<geom name="pan_vis" type="mesh" mesh="pan_vis" material="m_pan" contype="0" conaffinity="0" group="1" mass="0"/>']
    col = container_collision('pan', r * 0.96 - 0.002, r - 0.002, h, 0.004, 'm_pan', n=24)   # inner face on the visual inner wall
    nw = len(col) - 1
    for s in col:
        mass = m_base if '_floor' in s else m_wall / nw
        g.append(s.replace('group="3"', f'group="3" mass="{mass:.5f}" friction="0.4 0.005 0.0001"'))
    zh = h - 0.012              # handle: a riveted bracket at the rim, then a slightly raised bakelite grip along -x
    a = (-(r + 0.002), 0, zh)
    b = (-(r + 0.035), 0, zh + 0.004)
    c = (-(r + handle_len), 0, zh + 0.022)
    g.append(f'<geom name="pan_bracket" type="capsule" fromto="{f3(a)} {f3(b)}" size="0.006" material="m_pan" mass="{m_handle * 0.25:.4f}"/>')
    g.append(f'<geom name="pan_handle" type="capsule" fromto="{f3(b)} {f3(c)}" size="0.0105" material="m_pan_h" mass="{m_handle * 0.75:.4f}" '
             f'friction="0.7 0.005 0.0001" condim="4"/>')
    g.append(f'<geom name="broth" type="cylinder" size="{r * 0.96 - 0.008:.4f} 0.001" pos="0 0 {h * 0.45:.4f}" material="m_broth" contype="0" conaffinity="0" mass="0"/>')
    g.append(f'<site name="pan_grip" pos="{f3([(b[i] + c[i]) / 2 for i in range(3)])}" size="0.003"/>')
    q = yaw_quat(yaw)
    body = f'<body name="pan" pos="{xy[0]:.4f} {xy[1]:.4f} {T + 0.0005:.4f}" quat="{f3(q, 6)}"><freejoint name="pan"/>{"".join(g)}</body>'
    return Prop('pan', asset, body, dict(r=r, h=h, xy=list(xy)), {'pan.obj': obj_text(V, F).encode()})


# ---------------------------------------------------------------- screw in a block
def screw_block(xy, yaw=0.0, out0=0.010, pitch=0.005, slot_deg=30.0):
    """a pine block with a slotted wood screw standing out0 proud: hinge 'screw_turn' + slide 'screw_depth', both driven
    only by mechanics.ScrewDrive (pitch m per turn, clockwise from above drives it in); the slot lies along slot_deg"""
    bx, by, bz = 0.07, 0.05, 0.03
    head_r, head_h = 0.0055, 0.003
    asset = [mat_xml('m_pine2', MAT['pine'][0], 0.1, 0.2), mat_xml('m_screw', (0.80, 0.70, 0.35, 1), 0.8, 0.8, 0.1),
             mat_xml('m_slot', (0.15, 0.13, 0.08, 1), 0.2, 0.2)]
    q = yaw_quat(yaw)
    sq = yaw_quat(slot_deg)
    body = (f'<body name="sblock" pos="{xy[0]:.4f} {xy[1]:.4f} {T + bz:.4f}" quat="{f3(q, 6)}">'
            f'<geom name="sblock" type="box" size="{bx} {by} {bz}" material="m_pine2" friction="0.6 0.005 0.0001"/>'
            f'<body name="screw" pos="0 0 {bz + out0:.4f}" quat="{f3(sq, 6)}">'
            f'<joint name="screw_depth" type="slide" axis="0 0 1" range="{-out0:.4f} 0" damping="50" armature="1"/>'
            f'<joint name="screw_turn" type="hinge" axis="0 0 1" damping="5" armature="0.1"/>'
            f'<geom name="screw_head" type="cylinder" size="{head_r} {head_h / 2}" pos="0 0 {-head_h / 2:.4f}" material="m_screw" condim="4" friction="0.6 0.005 0.0001"/>'
            f'<geom name="screw_slot" type="box" size="{head_r * 0.98:.4f} 0.0006 0.0002" pos="0 0 0.0001" material="m_slot" contype="0" conaffinity="0"/>'
            f'<geom name="screw_shank" type="cylinder" size="0.0022 0.02" pos="0 0 -0.02" material="m_screw" contype="0" conaffinity="0"/>'
            f'</body></body>')
    return Prop('screw', asset, body, dict(out0=out0, pitch=pitch))


# ---------------------------------------------------------------- griddle + pancake
def griddle(xy, size=(0.13, 0.10, 0.006)):
    """a flat cast-iron griddle plate on two low feet (no rim, so a spatula can slide under what lies on it)"""
    sx, sy, sz = size
    top = T + 0.012 + 2 * sz
    asset = [mat_xml('m_griddle', (0.12, 0.12, 0.13, 1), 0.4, 0.3)]
    body = (f'<body name="griddle" pos="{xy[0]:.4f} {xy[1]:.4f} {T + 0.012 + sz:.4f}">'
            f'<geom name="griddle" type="box" size="{sx} {sy} {sz}" material="m_griddle" friction="0.8 0.005 0.0001"/>'
            f'<geom name="griddle_foot0" type="box" size="0.012 {sy * 0.9:.4f} 0.006" pos="{-sx * 0.7:.4f} 0 {-sz - 0.006:.4f}" material="m_griddle"/>'
            f'<geom name="griddle_foot1" type="box" size="0.012 {sy * 0.9:.4f} 0.006" pos="{sx * 0.7:.4f} 0 {-sz - 0.006:.4f}" material="m_griddle"/>'
            f'</body>')
    return Prop('griddle', asset, body, dict(top=top, xy=list(xy), size=[2 * sx, 2 * sy]))


def pancake(xy, top, r=0.045, h=0.008, mass=0.03):
    """a lens-shaped pancake with its cooked face DOWN and a pale raw layer on top; flipped = its z axis points down"""
    asset = [mat_xml('m_cooked', (0.78, 0.52, 0.22, 1), 0.2, 0.2), mat_xml('m_raw', (0.96, 0.90, 0.70, 1), 0.1, 0.1)]
    body = (f'<body name="pancake" pos="{xy[0]:.4f} {xy[1]:.4f} {top + h / 2 + 0.0005:.4f}"><freejoint name="pancake"/>'
            f'<geom name="pancake" type="ellipsoid" size="{r} {r} {h / 2:.4f}" mass="{mass}" material="m_cooked" friction="0.3 0.005 0.0001" condim="4"/>'
            f'<geom name="pancake_top" type="ellipsoid" size="{r * 0.985:.4f} {r * 0.985:.4f} {h / 2 * 0.9:.4f}" pos="0 0 {h * 0.08:.4f}" '
            f'material="m_raw" contype="0" conaffinity="0" mass="0"/>'
            f'</body>')
    return Prop('pancake', asset, body, dict(r=r, h=h, mass=mass))
