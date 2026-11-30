"""Physics MuJoCo has no model for, run beside each step: drawing / erasing / wiping surfaces and the turning screw.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np
from PIL import Image, ImageDraw


def geom_points(m, d, g, n_box=5):
    """world points of a geom: mesh vertices, or a grid on the box faces / sphere-ish samples."""
    R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    t = int(m.geom_type[g])
    G = mujoco.mjtGeom
    if t == int(G.mjGEOM_MESH):
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        V = m.mesh_vert[a:a + n]
    elif t == int(G.mjGEOM_BOX):
        s = m.geom_size[g]
        u = np.linspace(-1, 1, n_box)
        V = np.array([(x * s[0], y * s[1], z * s[2]) for x in u for y in u for z in (-1, 1)] +
                     [(x * s[0], y * s[1], z * s[2]) for x in (-1, 1) for y in u for z in u])
    elif t in (int(G.mjGEOM_CAPSULE), int(G.mjGEOM_CYLINDER)):
        r, h = m.geom_size[g][0], m.geom_size[g][1]
        V = np.array([(r * math.cos(a), r * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)
                      for z in np.linspace(-h, h, 5)] +
                     ([(0, 0, h + r), (0, 0, -h - r)] if t == int(G.mjGEOM_CAPSULE) else [(0, 0, h), (0, 0, -h)]))
    else:   # sphere / ellipsoid
        s = m.geom_size[g]
        V = np.array([(s[0] * math.cos(a) * math.cos(b), s[1] * math.sin(a) * math.cos(b), s[2] * math.sin(b))
                      for a in np.linspace(0, 2 * math.pi, 12, endpoint=False) for b in np.linspace(-1.5, 1.5, 7)])
    return V @ R.T + p


def contact_force(m, d, geoms_a, geoms_b):
    f = np.zeros(6)
    tot = 0.0
    for i, c in enumerate(d.contact[:d.ncon]):
        if (c.geom[0] in geoms_a and c.geom[1] in geoms_b) or (c.geom[1] in geoms_a and c.geom[0] in geoms_b):
            mujoco.mj_contactForce(m, d, i, f)
            tot += abs(f[0])
    return tot


class Surface:
    RATE = {'erase': 30.0, 'wipe': 12.0}

    def __init__(self, m, canvas_name, meta, mode, tool_body, support_geoms, color, tol=0.002, fmin=0.05, pad=0.0015,
                 every=5, geoms=None):
        self.m, self.mode, self.color, self.tol, self.fmin, self.pad, self.every = m, mode, np.array(color), tol, fmin, pad, every
        self.tex = m.texture(canvas_name + '_tex').id
        self.W, self.H = int(m.tex_width[self.tex]), int(m.tex_height[self.tex])
        self.nc = int(m.tex_nchannel[self.tex])
        self.adr = int(m.tex_adr[self.tex])
        self.cx, self.cy = meta['xy']
        self.w, self.h, self.z = meta['w'], meta['h'], meta['z']
        self.base = np.array(meta['base'], float)
        self.A = np.zeros((self.H, self.W), np.float32)
        tb = m.body(tool_body).id
        self.tool_geoms = ([m.geom(n).id for n in geoms] if geoms else
                           [g for g in range(m.ngeom) if m.geom_bodyid[g] == tb and m.geom_contype[g] | m.geom_conaffinity[g]])
        self.support = set(m.geom(n).id for n in support_geoms)
        self.top = self.z - 0.0003
        self.k = 0
        self.dirty = True
        self.version = 0
        self.uploaded = {}          # renderer id -> version

    # world xy <-> pixel (col, row); row 0 is the canvas edge at +y (MuJoCo flips v)
    def px(self, x, y):
        return ((x - (self.cx - self.w / 2)) / self.w * self.W, ((self.cy + self.h / 2) - y) / self.h * self.H)

    def grid(self):
        yy, xx = np.mgrid[0:self.H, 0:self.W]
        return (self.cx - self.w / 2 + (xx + 0.5) / self.W * self.w, self.cy + self.h / 2 - (yy + 0.5) / self.H * self.h)

    def mask_from_points(self, P):
        im = Image.new('L', (self.W, self.H), 0)
        dr = ImageDraw.Draw(im)
        pts = [self.px(x, y) for x, y in P[:, :2]]
        hull = _hull2d(pts) if len(pts) >= 3 else []
        if len(hull) >= 3:
            dr.polygon(hull, fill=255)
        rp = self.pad / self.w * self.W
        for u, v in pts:
            dr.ellipse([u - rp, v - rp, u + rp, v + rp], fill=255)
        return np.asarray(im, np.float32) / 255.0

    def paint_circle(self, center, radius, width, amount=1.0):
        """pre-draw a ring (the erase scene's circle)."""
        x, y = self.grid()
        r = np.hypot(x - center[0], y - center[1])
        self.A = np.maximum(self.A, (np.abs(r - radius) < width / 2).astype(np.float32) * amount)
        self.dirty = True

    def paint_blob(self, center, radius, seed=0, amount=1.0):
        """an irregular spill: union of random disks."""
        rng = np.random.default_rng(seed)
        x, y = self.grid()
        M = np.zeros_like(self.A)
        for k in range(14):
            a, rr = rng.uniform(0, 2 * math.pi), rng.uniform(0, radius * 0.7)
            c = (center[0] + rr * math.cos(a) * 1.3, center[1] + rr * math.sin(a) * 0.8)
            M = np.maximum(M, (np.hypot(x - c[0], y - c[1]) < rng.uniform(0.3, 0.55) * radius).astype(np.float32))
        self.A = np.maximum(self.A, M * amount)
        self.dirty = True

    def step(self, d):
        self.k += 1
        if self.k % self.every:
            return
        dt = self.m.opt.timestep * self.every
        if contact_force(self.m, d, self.tool_geoms, self.support) < self.fmin:
            return
        P = np.vstack([geom_points(self.m, d, g) for g in self.tool_geoms])
        P = P[P[:, 2] < self.top + self.tol]
        if not len(P):
            return
        M = self.mask_from_points(P)
        if self.mode == 'ink':
            self.A = np.maximum(self.A, M)
        else:
            self.A *= np.exp(-self.RATE[self.mode] * dt * M)
        self.dirty = True

    def rgb(self):
        a = self.A[..., None]
        return (self.base[None, None] * (1 - a) + self.color[None, None] * a)

    def upload(self, renderer):
        """write the texture into the model and push it to this renderer's GL context (each renderer has its own)."""
        if self.dirty:
            self.version += 1
            self.dirty = False
        if self.uploaded.get(id(renderer)) == self.version:
            return
        self.uploaded[id(renderer)] = self.version
        img = (np.clip(self.rgb(), 0, 1) * 255).astype(np.uint8)
        if self.nc == 4:
            img = np.concatenate([img, np.full(img.shape[:2] + (1,), 255, np.uint8)], -1)
        self.m.tex_data[self.adr:self.adr + self.W * self.H * self.nc] = img.reshape(-1)
        renderer._gl_context.make_current()
        mujoco.mjr_uploadTexture(self.m, renderer._mjr_context, self.tex)

    def covered(self, thr=0.5):
        return float((self.A > thr).mean())


def _hull2d(pts):
    P = sorted(set((round(a, 3), round(b, 3)) for a, b in pts))
    if len(P) < 3:
        return P

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]


class ScrewDrive:
    """the slotted screw turns with an engaged screwdriver: engaged while the driver's blade tip is within RADIUS of the
    head centre and within GAP above it, the driver's shaft is within AXIS_DEG of vertical, the blade lies within
    SLOT_DEG of the slot (mod 180 deg) and the driver presses the head (>= F_MIN N). While engaged, the screw turns by the
    driver's own rotation about its shaft and sinks pitch per turn (clockwise from above = in). Not engaged: it stays put."""
    RADIUS, GAP, AXIS_DEG, SLOT_DEG, F_MIN = 0.003, 0.003, 20.0, 25.0, 0.3

    def __init__(self, m, tool='screwdriver', pitch=0.005, out0=0.010):
        self.m = m
        self.tool = m.body(tool).id
        self.tip = m.site(f'{tool}_tip').id
        self.turn = m.joint('screw_turn').id
        self.depth = m.joint('screw_depth').id
        self.qt, self.qd = m.jnt_qposadr[self.turn], m.jnt_qposadr[self.depth]
        self.vt, self.vd = m.jnt_dofadr[self.turn], m.jnt_dofadr[self.depth]
        self.head = m.geom('screw_head').id
        self.screw = m.body('screw').id
        self.tool_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == self.tool and m.geom_contype[g]]
        self.pitch, self.out0 = pitch, out0
        self.prev = None
        self.angle = 0.0          # accumulated screw turn (rad, + = tightening)

    def _blade_dir(self, d):
        R = d.xmat[self.tool].reshape(3, 3)
        return R[:, 0], R[:, 1]       # shaft (+x toward the tip), blade width (body y: the scan's flat blade)

    def step(self, d):
        m = self.m
        shaft, blade = self._blade_dir(d)
        tip = d.site_xpos[self.tip]
        hc = d.geom_xpos[self.head]
        top = hc[2] + m.geom_size[self.head][1]
        # twist of the driver about the world vertical (its shaft is near vertical while engaged)
        ang = math.atan2(blade[1], blade[0])
        engaged = False
        if np.hypot(*(tip[:2] - hc[:2])) < self.RADIUS and -0.003 < tip[2] - top < self.GAP:
            vert = math.degrees(math.acos(min(1.0, abs(shaft[2]))))
            slot = d.xmat[self.screw].reshape(3, 3)[:, 0]
            rel = abs(math.degrees(math.atan2(slot[0] * blade[1] - slot[1] * blade[0], slot[0] * blade[0] + slot[1] * blade[1]))) % 180
            rel = min(rel, 180 - rel)
            if vert < self.AXIS_DEG and rel < self.SLOT_DEG and shaft[2] < 0 and contact_force(m, d, self.tool_geoms, [self.head]) >= self.F_MIN:
                engaged = True
        if engaged and self.prev is not None:
            da = math.atan2(math.sin(ang - self.prev), math.cos(ang - self.prev))
            self.angle = min(max(self.angle - da, 0.0), self.out0 / self.pitch * 2 * math.pi)   # clockwise from above (da < 0) = in
        self.prev = ang if engaged else None
        d.qpos[self.qt] = -self.angle
        d.qpos[self.qd] = -self.angle / (2 * math.pi) * self.pitch
        d.qvel[self.vt] = d.qvel[self.vd] = 0.0

    def sunk(self):
        return self.angle / (2 * math.pi) * self.pitch       # m driven in

    def proud_m(self):
        return self.out0 - self.sunk()
