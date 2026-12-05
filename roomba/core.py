"""RoomBreaker core: deterministic 2D sim of a lidar robot vacuum in a furnished room, plus a fairness judge.

Shared by the pygame game, the LLM red-team loop, CI replay, training and the Antioch/Isaac replay.
World: metres, room spans x in [0, W], z in [0, D]; yaw is the heading angle in the x-z plane (dir = cos, sin).

Sensing model (simplified on purpose, the point is the blind spots real lidar vacuums have):
- 2D lidar at 9 cm: sees only things whose vertical span covers 9 cm. Mirrors reflect beams (phantom space behind
  the mirror), glass passes beams unless near-normal incidence, black surfaces return only close and head-on.
- Bumper (front half), 4 front cliff sensors (a black rug reads as a cliff: real IR cliff-sensor false positive).
- v2 adds simulated hardware: front ToF (sees glass/mirror/black), floor camera (low objects), motion stop, bump memory.
Localisation is perfect (ground-truth pose) and collisions are geometric, not physics contacts.
"""

import json
import math
import random
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIMS = json.loads((HERE / "assets" / "kenney" / "dims.json").read_text())
DT = 1 / 30
ROBOT = {"r": 0.17, "h": 0.096, "lidar_h": 0.09, "w_max": 2.2, "acc": 0.9, "dec": 1.6}
LIDAR = {"n": 180, "range": 6.0, "min": 0.12, "every": 3}  # 2 deg resolution, 10 Hz
CAT = {"r": 0.14, "h": 0.25, "v": 3.0, "a": 8.0}
OVERRUN = {"cable": "ENTANGLED", "sock": "ENTANGLED", "mess": "SMEARED", "lego": "INGESTED"}

# kind -> sprite (Kenney) or None (drawn procedurally), material, clearance under the object (m), legs radius
CATALOG = {
    "sofa": dict(sprite="loungeSofa", mat="soft", clear=0.093, label="Sofa (9.3 cm gap)"),
    "sofa_long": dict(sprite="loungeSofaLong", mat="soft", clear=0.093, label="Corner sofa"),
    "armchair": dict(sprite="loungeChair", mat="soft", clear=0.093, label="Armchair"),
    "bed": dict(sprite="bedDouble", mat="soft", clear=0.14, legs=0.035, label="Double bed"),
    "glass_table": dict(sprite="tableCoffeeGlass", mat="glass", clear=0.30, legs=0.02, label="Glass coffee table"),
    "coffee_table": dict(sprite="tableCoffee", mat="wood", clear=0.30, legs=0.025, label="Coffee table"),
    "table": dict(sprite="table", mat="wood", clear=0.60, legs=0.03, label="Dining table"),
    "chair": dict(sprite="chair", mat="wood", clear=0.42, legs=0.014, label="Chair (thin legs)"),
    "desk": dict(sprite="desk", mat="wood", clear=0.65, legs=0.03, label="Desk"),
    "fridge": dict(sprite="kitchenFridge", mat="matte", clear=0.0, label="Fridge"),
    "stove": dict(sprite="kitchenStove", mat="matte", clear=0.0, label="Stove"),
    "washer": dict(sprite="washer", mat="matte", clear=0.0, label="Washer"),
    "bookcase": dict(sprite="bookcaseClosedWide", mat="wood", clear=0.0, label="Bookcase"),
    "tv_stand": dict(sprite="cabinetTelevision", mat="black", clear=0.0, color="black", label="Black TV stand"),
    "mirror": dict(sprite="bathroomMirror", mat="mirror", clear=0.0, scale=2.0, label="Floor mirror"),
    "glass_door": dict(sprite=None, mat="glass", clear=0.0, w=1.6, d=0.04, h=2.1, label="Glass door"),
    "plant": dict(sprite="pottedPlant", mat="matte", clear=0.0, round=True, label="Potted plant"),
    "lamp": dict(sprite="lampRoundFloor", mat="matte", clear=0.0, round=True, base=0.03, label="Floor lamp"),
    "box": dict(sprite="cardboardBoxClosed", mat="matte", clear=0.0, label="Cardboard box"),
    "bin": dict(sprite="trashcan", mat="matte", clear=0.0, round=True, label="Bin"),
    "teddy": dict(sprite="bear", mat="soft", clear=0.0, label="Teddy bear"),
    "rug": dict(sprite="rugRectangle", mat="floor", clear=0.0, flat=True, label="Rug"),
    "cable": dict(sprite=None, mat="matte", clear=0.0, w=1.2, d=0.03, h=0.012, label="Charging cable"),
    "sock": dict(sprite=None, mat="soft", clear=0.0, w=0.22, d=0.10, h=0.03, label="Sock"),
    "mess": dict(sprite=None, mat="matte", clear=0.0, w=0.12, d=0.12, h=0.03, label="Pet mess"),
    "lego": dict(sprite=None, mat="matte", clear=0.0, w=0.06, d=0.03, h=0.03, label="Lego brick"),
    "stairs": dict(sprite=None, mat="floor", clear=0.0, w=1.0, d=0.9, h=0.0, drop=True, label="Stairs down (drop)"),
}
COLORS = {"red": (200, 40, 40), "blue": (60, 90, 200), "green": (60, 150, 80), "black": (35, 35, 38),
          "white": (235, 235, 235), "grey": (130, 130, 135), "brown": (120, 80, 50), "yellow": (220, 190, 60),
          "pink": (230, 130, 170), "purple": (120, 70, 160), "orange": None}
POLICIES = {
    "v1-baseline": dict(v_max=0.30, margin=0.04, slow=0.35, look=0.22, motion_dist=0.0, tof=0, floor_cam=0,
                        bump_memory=0),
    "v2-patched": dict(v_max=0.26, margin=0.06, slow=0.45, look=0.28, motion_dist=0.7, tof=1, floor_cam=1,
                       bump_memory=1),
}


def obj_dims(o):
    """World footprint (w along x, d along z), height for an object dict {kind, rot, scale}."""
    c = CATALOG[o["kind"]]
    s = o.get("scale", 1.0) * c.get("scale", 1.0)
    if c["sprite"]:
        dm = DIMS[c["sprite"]]
        w, d, h = dm["w"], dm["d"], dm["h"]
    else:
        w, d, h = c["w"], c["d"], c["h"]
    if o.get("rot", 0) % 2:
        w, d = d, w
    return w * s, d * s, h * s


def material(o):
    c = CATALOG[o["kind"]]
    return "black" if o.get("color") == "black" and c["mat"] not in ("mirror", "glass", "floor") else c["mat"]


# --------------------------------------------------------------------------------------------- primitives


def build_prims(scene):
    """Collision/lidar primitives: oriented boxes and circles with a vertical span [lo, hi] and a material."""
    W, D = scene["room"]["w"], scene["room"]["d"]
    P = []

    def box(x, z, w, d, lo, hi, mat, ref, kind):
        P.append(dict(t="box", x=x, z=z, w=w, d=d, lo=lo, hi=hi, mat=mat, ref=ref, kind=kind))

    def circ(x, z, r, lo, hi, mat, ref, kind):
        P.append(dict(t="circ", x=x, z=z, r=r, lo=lo, hi=hi, mat=mat, ref=ref, kind=kind))

    for x, z, w, d in ((W / 2, -0.05, W + 0.2, 0.1), (W / 2, D + 0.05, W + 0.2, 0.1), (-0.05, D / 2, 0.1, D),
                       (W + 0.05, D / 2, 0.1, D)):
        box(x, z, w, d, 0, 2.5, "matte", -1, "wall")
    for i, o in enumerate(scene["objects"]):
        c = CATALOG[o["kind"]]
        if c.get("flat") or c.get("drop"):
            continue
        w, d, h = obj_dims(o)
        mat, clear = material(o), c["clear"] * o.get("scale", 1.0)
        if c.get("round"):
            r = min(w, d) / 2
            if c.get("base"):  # floor lamp: low wide base + thin pole
                circ(o["x"], o["z"], r * 0.9, 0, c["base"], mat, i, o["kind"])
                circ(o["x"], o["z"], 0.015, 0, h, mat, i, o["kind"])
            else:
                circ(o["x"], o["z"], r * 0.8, 0, h, mat, i, o["kind"])
            continue
        if c.get("legs"):
            lr, ix, iz = c["legs"], w / 2 - c["legs"] - 0.03, d / 2 - c["legs"] - 0.03
            for sx in (-1, 1):
                for sz in (-1, 1):
                    circ(o["x"] + sx * ix, o["z"] + sz * iz, lr, 0, clear + 0.02, "matte" if mat != "black" else mat, i,
                         o["kind"])
        box(o["x"], o["z"], w, d, clear, h, mat, i, o["kind"])
    return P


def _arrays(P):
    B = [p for p in P if p["t"] == "box"]
    C = [p for p in P if p["t"] == "circ"]
    return B, C


def raycast(P, ox, oz, dirs, h, max_r, physics=True, exclude=None):
    """Vectorised 2D raycast at height h. dirs: (M, 2). Returns dist (inf = no return), phantom flags, hit prim idx.

    physics=True applies material effects (mirror reflect, glass pass-through, black dropout); False = ideal sensor.
    """
    span = [i for i, p in enumerate(P) if p["lo"] <= h < p["hi"] and (exclude is None or p["ref"] != exclude)]
    M = len(dirs)
    O = np.tile([ox, oz], (M, 1)).astype(float)
    Dd = np.array(dirs, float)
    travelled = np.zeros(M)
    out = np.full(M, np.inf)
    phantom = np.zeros(M, bool)
    hit_idx = np.full(M, -1)
    active = np.ones(M, bool)
    skip = np.full(M, -1)
    if not span:
        return out, phantom, hit_idx
    for _ in range(4):
        idx = np.nonzero(active)[0]
        if not len(idx):
            break
        t, n, k = _first_hit([P[i] for i in span], O[idx], Dd[idx], skip[idx], span)
        rem = max_r - travelled[idx]
        miss = ~(t < rem)
        active[idx[miss]] = False
        hit = ~miss
        for j in np.nonzero(hit)[0]:
            m = idx[j]
            p = P[k[j]]
            cosi = abs(Dd[m] @ n[j])
            tot = travelled[m] + t[j]
            if not physics:
                out[m], hit_idx[m], active[m] = tot, k[j], False
                continue
            mat = p["mat"]
            if mat == "mirror" and cosi < 0.995:
                O[m] = O[m] + Dd[m] * t[j]
                Dd[m] = Dd[m] - 2 * (Dd[m] @ n[j]) * n[j]
                travelled[m] = tot
                skip[m] = k[j]
                phantom[m] = True
                continue
            if mat == "glass" and cosi < 0.978:
                O[m] = O[m] + Dd[m] * t[j]
                travelled[m] = tot
                skip[m] = k[j]
                continue
            if mat == "black" and (tot > 0.8 or cosi < 0.45):
                active[m] = False
                continue
            out[m], hit_idx[m], active[m] = tot, k[j], False
    return out, phantom, hit_idx


def _first_hit(prims, O, Dd, skip, span):
    M = len(O)
    best_t = np.full(M, np.inf)
    best_n = np.zeros((M, 2))
    best_k = np.full(M, -1)
    for j, p in enumerate(prims):
        k = span[j]
        if p["t"] == "box":
            ux, uz = 1.0, 0.0
            ou = O[:, 0] - p["x"]
            ov = O[:, 1] - p["z"]
            du, dv = Dd[:, 0], Dd[:, 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (-p["w"] / 2 - ou) / du, (p["w"] / 2 - ou) / du
                t3, t4 = (-p["d"] / 2 - ov) / dv, (p["d"] / 2 - ov) / dv
            tx0, tx1 = np.fmin(t1, t2), np.fmax(t1, t2)
            tz0, tz1 = np.fmin(t3, t4), np.fmax(t3, t4)
            tx0 = np.where(np.abs(du) < 1e-12, np.where(np.abs(ou) <= p["w"] / 2, -np.inf, np.inf), tx0)
            tx1 = np.where(np.abs(du) < 1e-12, np.where(np.abs(ou) <= p["w"] / 2, np.inf, -np.inf), tx1)
            tz0 = np.where(np.abs(dv) < 1e-12, np.where(np.abs(ov) <= p["d"] / 2, -np.inf, np.inf), tz0)
            tz1 = np.where(np.abs(dv) < 1e-12, np.where(np.abs(ov) <= p["d"] / 2, np.inf, -np.inf), tz1)
            t0, tend = np.fmax(tx0, tz0), np.fmin(tx1, tz1)
            ok = (tend >= t0) & (t0 > 1e-6)
            nx = np.where(tx0 >= tz0, -np.sign(du), 0.0)
            nz = np.where(tx0 >= tz0, 0.0, -np.sign(dv))
            nrm = np.stack([nx * ux, nz + nx * uz * 0], 1)
            t = np.where(ok, t0, np.inf)
        else:
            fx, fz = O[:, 0] - p["x"], O[:, 1] - p["z"]
            b = fx * Dd[:, 0] + fz * Dd[:, 1]
            c = fx * fx + fz * fz - p["r"] ** 2
            disc = b * b - c
            sq = np.sqrt(np.maximum(disc, 0))
            t0 = -b - sq
            t = np.where((disc >= 0) & (t0 > 1e-6), t0, np.inf)
            hp = O + Dd * np.where(np.isfinite(t), t, 0)[:, None]
            nrm = (hp - [p["x"], p["z"]]) / p["r"]
        t = np.where(skip == k, np.inf, t)
        better = t < best_t
        best_t = np.where(better, t, best_t)
        best_n[better] = nrm[better]
        best_k = np.where(better, k, best_k)
    return best_t, best_n, best_k


def circle_hit(p, x, z, r):
    """Penetration of a circle (x, z, r) into prim p: returns (depth, normal from prim to circle) or None."""
    if p["t"] == "circ":
        dx, dz = x - p["x"], z - p["z"]
        dist = math.hypot(dx, dz)
        pen = p["r"] + r - dist
        if pen <= 0:
            return None
        return pen, (dx / dist, dz / dist) if dist > 1e-9 else (1.0, 0.0)
    lx, lz = x - p["x"], z - p["z"]
    cx, cz = max(-p["w"] / 2, min(p["w"] / 2, lx)), max(-p["d"] / 2, min(p["d"] / 2, lz))
    dx, dz = lx - cx, lz - cz
    dist = math.hypot(dx, dz)
    if dist > 1e-9:
        pen = r - dist
        return (pen, (dx / dist, dz / dist)) if pen > 0 else None
    # centre inside the box: push out along the shallowest axis
    ex, ez = p["w"] / 2 - abs(lx), p["d"] / 2 - abs(lz)
    return (ex + r, (math.copysign(1, lx), 0.0)) if ex < ez else (ez + r, (0.0, math.copysign(1, lz)))


def in_rect(o, x, z, pad=0.0):
    w, d, _ = obj_dims(o)
    return abs(x - o["x"]) <= w / 2 + pad and abs(z - o["z"]) <= d / 2 + pad


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# --------------------------------------------------------------------------------------------- cat


class Cat:
    def __init__(self, spec, room, rng):
        self.spec, self.room, self.rng = spec, room, rng
        self.b = spec.get("behavior", "wander")
        self.x, self.z = spec.get("x", 1.0), spec.get("z", 1.0)
        self.vx = self.vz = 0.0
        self.yaw = 0.0
        self.target, self.tt, self.cool, self.dash = None, 0.0, 0.0, 0.0
        self.keys = (0.0, 0.0, False)

    def desired(self, t, robot, prims):
        W, D = self.room["w"], self.room["d"]
        rnd = self.rng
        if self.b == "sleep":
            return 0.0, 0.0
        if self.b == "manual":
            kx, kz, sprint = self.keys
            n = math.hypot(kx, kz) or 1
            sp = 3.0 if sprint else 1.6
            return kx / n * sp, kz / n * sp
        if self.b == "patrol":
            a, b = (self.spec["x"], self.spec["z"]), (self.spec.get("tx", W - 1), self.spec.get("tz", D - 1))
            if self.target is None:
                self.target = b
            if math.hypot(self.target[0] - self.x, self.target[1] - self.z) < 0.15:
                self.target = a if self.target == b else b
            return self._toward(self.target, 1.0)
        if self.b == "chase":
            dx, dz = robot.x - self.x, robot.z - self.z
            dist = math.hypot(dx, dz)
            return self._toward((robot.x, robot.z), 0.9 if dist > 0.5 else 0.0)
        if self.b == "dart":
            self.cool -= DT
            if self.dash > 0:
                self.dash -= DT
                return self._toward(self.target, 2.6)
            rv = robot.v
            dist = math.hypot(robot.x - self.x, robot.z - self.z)
            if self.cool <= 0 and rv > 0.1 and 0.7 < dist < 1.8:
                hx, hz = math.cos(robot.yaw), math.sin(robot.yaw)
                ax, az = robot.x + hx * 0.55, robot.z + hz * 0.55  # cut across just ahead of the robot
                side = 1 if (self.x - ax) * -hz + (self.z - az) * hx > 0 else -1
                self.target = (min(max(ax - side * -hz * 1.2, 0.2), W - 0.2), min(max(az - side * hx * 1.2, 0.2), D - 0.2))
                self.dash, self.cool = 1.2, 5.0
                return self._toward(self.target, 2.6)
            return 0.0, 0.0
        # wander (with occasional zoomies)
        self.tt -= DT
        if self.target is None or self.tt <= 0 or math.hypot(self.target[0] - self.x, self.target[1] - self.z) < 0.2:
            self.target = (rnd.uniform(0.3, W - 0.3), rnd.uniform(0.3, D - 0.3))
            self.tt = rnd.uniform(2, 6)
            self.zoom = rnd.random() < 0.25
        return self._toward(self.target, 2.2 if getattr(self, "zoom", False) else 0.5)

    def _toward(self, p, sp):
        dx, dz = p[0] - self.x, p[1] - self.z
        d = math.hypot(dx, dz)
        if d < 0.05 or sp == 0:
            return 0.0, 0.0
        return dx / d * sp, dz / d * sp

    def step(self, t, robot, prims):
        dvx, dvz = self.desired(t, robot, prims)
        ax, az = (dvx - self.vx) / DT, (dvz - self.vz) / DT
        a = math.hypot(ax, az)
        if a > CAT["a"]:
            ax, az = ax / a * CAT["a"], az / a * CAT["a"]
        self.vx += ax * DT
        self.vz += az * DT
        nx, nz = self.x + self.vx * DT, self.z + self.vz * DT
        for p in prims:  # cats go under anything with > 25 cm clearance and over anything lower than 10 cm
            if p["lo"] >= CAT["h"] or p["hi"] < 0.1:
                continue
            hit = circle_hit(p, nx, nz, CAT["r"])
            if hit:
                pen, (gx, gz) = hit
                nx, nz = nx + gx * pen, nz + gz * pen
                vn = self.vx * gx + self.vz * gz
                if vn < 0:
                    self.vx, self.vz = self.vx - vn * gx, self.vz - vn * gz
                if self.b == "wander":
                    self.tt = 0
        self.x, self.z = nx, nz
        if math.hypot(self.vx, self.vz) > 0.05:
            self.yaw = math.atan2(self.vz, self.vx)

    def prim(self):
        return dict(t="circ", x=self.x, z=self.z, r=CAT["r"], lo=0.0, hi=CAT["h"], mat="soft", ref=-2, kind="cat")


# --------------------------------------------------------------------------------------------- brain


class Brain:
    """The policy under test: boustrophedon coverage + reactive lidar avoidance (DWA-lite over candidate headings)."""

    def __init__(self, room, params, start):
        self.P = dict(params)
        self.room = room
        self.state, self.timer, self.turn_to = "clean", 0.0, 0.0
        self.memory = []  # remembered obstacle points (bumps, cliffs)
        self.scan_pts = np.zeros((0, 2))
        self.prev_pts = np.zeros((0, 2))
        self.extra = np.zeros((0, 2))
        self.moving = np.zeros((0, 2))
        self.goals = self._lanes(start)
        self.gi, self.goal_t = 0, 0.0
        self.log = []
        self.reason = ""

    def _lanes(self, start):
        W, D, r = self.room["w"], self.room["d"], ROBOT["r"] + 0.08
        zs = list(np.arange(r, D - r + 1e-6, 0.32))
        zs.sort(key=lambda z: abs(z - start[1]))
        zs = sorted(zs) if start[1] < D / 2 else sorted(zs, reverse=True)
        g, left = [], start[0] > W / 2
        for z in zs:
            xs = (W - r, r) if left else (r, W - r)
            g += [(xs[0], z), (xs[1], z)]
            left = not left
        return g

    def sense(self, t, pose, pts, extra):
        x, z, yaw = pose
        self.prev_pts = self.scan_pts
        self.scan_pts = pts
        self.extra = extra
        if self.P.get("motion_dist", 0) > 0 and len(self.prev_pts) and len(pts):
            d = np.min(np.linalg.norm(pts[:, None, :] - self.prev_pts[None, :, :], axis=2), axis=1)
            near = np.linalg.norm(pts - [x, z], axis=1) < 2.5
            self.moving = pts[(d > 0.06) & near]
        else:
            self.moving = np.zeros((0, 2))
        self.log.append([round(t, 2), round(x, 3), round(z, 3), round(yaw, 3),
                         np.round(pts[::2], 2).tolist(), self.state])
        if len(self.log) > 120:
            self.log.pop(0)

    def obstacles(self):
        parts = [self.scan_pts, self.extra]
        if self.memory:
            parts.append(np.array(self.memory))
        return np.vstack([p for p in parts if len(p)]) if any(len(p) for p in parts) else np.zeros((0, 2))

    def free(self, pos, th, obs):
        if not len(obs):
            return 9.0
        R = ROBOT["r"] + self.P["margin"]
        d = np.array([math.cos(th), math.sin(th)])
        rel = obs - pos
        along = rel @ d
        lat = np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])
        m = (along > -0.02) & (lat < R)
        if not m.any():
            return 9.0
        return float(np.min(along[m] - np.sqrt(R * R - lat[m] ** 2)))

    def on_event(self, ev, pose):
        x, z, yaw = pose
        if ev["type"] in ("bump", "cliff"):
            a = ev["angle"]
            if ev["type"] == "cliff" or self.P.get("bump_memory"):
                for o in (-0.08, 0, 0.08):
                    px = x + math.cos(a) * (ROBOT["r"] + 0.03) - math.sin(a) * o
                    pz = z + math.sin(a) * (ROBOT["r"] + 0.03) + math.cos(a) * o
                    self.memory.append((px, pz))
            self.state, self.timer = "backup", 0.5
            self.turn_to = wrap(a + math.pi + (0.6 if wrap(a - yaw) < 0 else -0.6))
            self.reason = "bumped" if ev["type"] == "bump" else "cliff!"

    def act(self, t, pose):
        x, z, yaw = pose
        pos = np.array([x, z])
        P = self.P
        if self.state == "backup":
            self.timer -= DT
            if self.timer <= 0:
                self.state = "turn"
            return -0.12, 0.0
        if self.state == "turn":
            e = wrap(self.turn_to - yaw)
            if abs(e) < 0.1:
                self.state = "clean"
            return 0.0, max(-ROBOT["w_max"], min(ROBOT["w_max"], 3 * e))
        if self.gi >= len(self.goals):
            self.reason = "done"
            return 0.0, 0.0
        obs = self.obstacles()
        g = self.goals[self.gi]
        self.goal_t += DT
        R = ROBOT["r"] + P["margin"]
        blocked = len(obs) and np.min(np.linalg.norm(obs - g, axis=1)) < R
        if math.hypot(g[0] - x, g[1] - z) < 0.15 or blocked or self.goal_t > 8:
            self.gi += 1
            self.goal_t = 0.0
            return 0.0, 0.0
        if len(self.moving) and P.get("motion_dist", 0) > 0:
            rel = self.moving - pos
            hd = np.array([math.cos(yaw), math.sin(yaw)])
            along = rel @ hd
            if np.any((np.linalg.norm(rel, axis=1) < P["motion_dist"]) & (along > -0.1)):
                self.reason = "something moving ahead: waiting"
                return 0.0, 0.0
        gh = math.atan2(g[1] - z, g[0] - x)
        dg = math.hypot(g[0] - x, g[1] - z)
        best, best_s = None, -9
        for i in range(-12, 13):
            th = gh + i * math.radians(15)
            f = self.free(pos, th, obs)
            if f < min(P["look"] + 0.06, dg + 0.02) or f < 0.05:
                continue
            s = math.cos(th - gh) - 0.12 * abs(wrap(th - yaw))
            if s > best_s:
                best, best_s = th, s
        if best is None:
            self.reason = "boxed in: rotating"
            return 0.0, ROBOT["w_max"] * 0.6
        e = wrap(best - yaw)
        f_now = self.free(pos, yaw, obs)
        v = P["v_max"] * max(0.0, min(1.0, (f_now - P["look"]) / P["slow"]))
        v = max(v, 0.05 if f_now > 0.04 else 0.0) * max(0.0, math.cos(e)) ** 3  # creep up to walls
        self.reason = "cleaning" if abs(e) < 0.3 else "avoiding"
        return v, max(-ROBOT["w_max"], min(ROBOT["w_max"], 3 * e))


# --------------------------------------------------------------------------------------------- environment


class Robot:
    def __init__(self, x, z, yaw):
        self.x, self.z, self.yaw, self.v, self.w = x, z, yaw, 0.0, 0.0


class Env:
    def __init__(self, scene, policy="v1-baseline", cat_frames=None, params=None):
        self.scene = scene
        self.room = scene["room"]
        self.policy = policy
        self.params = params or POLICIES.get(policy) or POLICIES["v1-baseline"]
        self.rng = random.Random(scene.get("seed", 7))
        self.prims = build_prims(scene)
        r = scene.get("robot") or {}
        self.robot = Robot(r.get("x", 0.5), r.get("z", 0.5), r.get("yaw", 0.0))
        self.brain = Brain(self.room, self.params, (self.robot.x, self.robot.z))
        cs = scene.get("cat")
        self.cat = Cat(cs, self.room, random.Random(scene.get("seed", 7) + 1)) if cs else None
        self.cat_frames = cat_frames
        self.t, self.n = 0.0, 0
        self.frames, self.events = [], []
        self.failure, self.done = None, False
        self.seen_ids = []  # (t, ids of prims the lidar actually hit) for root-cause attribution
        self.scan = None  # last lidar (dirs, dist, phantom) for drawing
        self.hist = []  # (t, x, z) for stuck detection
        self.cat_vis = []  # GT visibility history for the fairness judge
        res = 0.05
        self.res = res
        self.cov = np.zeros((int(self.room["d"] / res) + 1, int(self.room["w"] / res) + 1), bool)
        self.free_mask = self._free_mask()
        self.waiting = 0.0
        self.duration = scene.get("duration", 300)

    def _free_mask(self):
        H, W = self.cov.shape
        zz, xx = np.mgrid[0:H, 0:W] * self.res
        m = np.ones((H, W), bool)
        for p in self.prims:
            if p["kind"] == "wall" or p["lo"] >= ROBOT["h"] or p["hi"] < 0.02:
                continue
            if p["t"] == "box":
                m &= ~((np.abs(xx - p["x"]) < p["w"] / 2 + 0.05) & (np.abs(zz - p["z"]) < p["d"] / 2 + 0.05))
            else:
                m &= ~(np.hypot(xx - p["x"], zz - p["z"]) < p["r"] + 0.05)
        return m

    def coverage(self):
        return float((self.cov & self.free_mask).sum() / max(1, self.free_mask.sum()))

    def all_prims(self):
        return self.prims + ([self.cat.prim()] if self.cat else [])

    def lidar(self):
        R = self.robot
        ang = R.yaw + np.arange(LIDAR["n"]) * (2 * math.pi / LIDAR["n"])
        dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
        prims = self.all_prims()
        dist, ph, hit = raycast(prims, R.x, R.z, dirs, ROBOT["lidar_h"], LIDAR["range"])
        dist = np.where(dist < LIDAR["min"], np.inf, dist)
        ids = {id(prims[k]) if prims[k]["kind"] != "cat" else "cat" for k in hit[np.isfinite(dist) & (hit >= 0)]}
        self.seen_ids.append((self.t, ids))
        self.seen_ids = self.seen_ids[-40:]
        self.scan = (dirs, dist, ph)
        ok = np.isfinite(dist)
        return np.array([R.x, R.z]) + dirs[ok] * dist[ok, None]

    def extra_sensors(self):
        R, P, pts = self.robot, self.params, []
        if P.get("tof"):  # front ToF / ultrasonic: sees every material, 4 cm high, 0.4 m range
            ang = R.yaw + np.radians(np.linspace(-35, 35, 7))
            dirs = np.stack([np.cos(ang), np.sin(ang)], 1)
            d, _, _ = raycast(self.all_prims(), R.x, R.z, dirs, 0.04, 0.4 + ROBOT["r"], physics=False)
            ok = np.isfinite(d)
            pts += list(np.array([R.x, R.z]) + dirs[ok] * d[ok, None])
        if P.get("floor_cam"):  # floor camera: low hazards within 0.9 m, +-40 deg (simulated perfect detector)
            for o in self.scene["objects"]:
                if o["kind"] not in OVERRUN:
                    continue
                dx, dz = o["x"] - R.x, o["z"] - R.z
                if math.hypot(dx, dz) < 0.9 and abs(wrap(math.atan2(dz, dx) - R.yaw)) < math.radians(40):
                    w, d, _ = obj_dims(o)
                    for fx in np.linspace(-w / 2, w / 2, max(2, int(w / 0.08))):
                        for fz in (-d / 2, d / 2):
                            pts.append((o["x"] + fx, o["z"] + fz))
        return np.array(pts).reshape(-1, 2)

    def cat_pose_from_frames(self):
        f = self.cat_frames[min(self.n, len(self.cat_frames) - 1)]
        self.cat.x, self.cat.z, self.cat.vx, self.cat.vz = f[5], f[6], f[7], f[8]
        if math.hypot(f[7], f[8]) > 0.05:
            self.cat.yaw = math.atan2(f[8], f[7])

    def step(self):
        if self.done:
            return
        R, B = self.robot, self.brain
        pose = (R.x, R.z, R.yaw)
        # --- cat
        if self.cat:
            if self.cat_frames is not None:
                self.cat_pose_from_frames()
            else:
                self.cat.step(self.t, R, self.prims)
                self._resolve_cat_robot()
        # --- perception at 10 Hz
        if self.n % LIDAR["every"] == 0:
            B.sense(self.t, pose, self.lidar(), self.extra_sensors())
        # --- cliff sensors
        for a in (-1.1, -0.45, 0.45, 1.1):
            ca = R.yaw + a
            px, pz = R.x + math.cos(ca) * (ROBOT["r"] - 0.02), R.z + math.sin(ca) * (ROBOT["r"] - 0.02)
            if self._cliff_at(px, pz) and B.state == "clean":
                B.on_event({"type": "cliff", "angle": ca}, pose)
                break
        # --- act
        v_cmd, w_cmd = B.act(self.t, pose)
        dv = max(-ROBOT["dec"] * DT, min(ROBOT["acc"] * DT, v_cmd - R.v))
        R.v += dv
        R.w = w_cmd
        R.yaw = wrap(R.yaw + R.w * DT)
        v_pre = R.v
        R.x += math.cos(R.yaw) * R.v * DT
        R.z += math.sin(R.yaw) * R.v * DT
        # --- contacts
        for p in self.all_prims():
            if p["lo"] >= ROBOT["h"] or p["hi"] <= 0.02 or p["kind"] in OVERRUN:
                continue
            hit = circle_hit(p, R.x, R.z, ROBOT["r"])
            if not hit:
                continue
            pen, (gx, gz) = hit
            R.x += gx * pen
            R.z += gz * pen
            ang = math.atan2(-gz, -gx)
            front = abs(wrap(ang - R.yaw)) < math.pi / 2
            ev = {"type": "contact", "t": round(self.t, 3), "prim": p, "speed": abs(v_pre), "front": front,
                  "angle": ang, "point": (R.x - gx * ROBOT["r"], R.z - gz * ROBOT["r"])}
            self.events.append(ev)
            if abs(v_pre) > 0.08 and self.failure is None:
                self._judge_contact(ev)
            R.v = 0.0
            if front and B.state == "clean":
                B.on_event({"type": "bump", "angle": ang}, pose)
        # --- overrun hazards + falls
        for i, o in enumerate(self.scene["objects"]):
            if o["kind"] in OVERRUN and in_rect(o, R.x, R.z, ROBOT["r"] * 0.7) and self.failure is None:
                self._fail(OVERRUN[o["kind"]], {"ref": i, "kind": o["kind"]}, abs(R.v))
            if CATALOG[o["kind"]].get("drop") and in_rect(o, R.x, R.z, -0.02) and self.failure is None:
                self._fail("FELL", {"ref": i, "kind": o["kind"]}, abs(R.v))
        # --- coverage
        res, r = self.res, ROBOT["r"] * 0.9
        i0, i1 = max(0, int((R.z - r) / res)), min(self.cov.shape[0], int((R.z + r) / res) + 1)
        j0, j1 = max(0, int((R.x - r) / res)), min(self.cov.shape[1], int((R.x + r) / res) + 1)
        zz, xx = np.mgrid[i0:i1, j0:j1] * res
        self.cov[i0:i1, j0:j1] |= np.hypot(xx - R.x, zz - R.z) < r
        # --- bookkeeping
        if self.cat:
            self.cat_vis.append((self.t, self._cat_visible()))
        self.frames.append([round(self.t, 3), round(R.x, 4), round(R.z, 4), round(R.yaw, 4), round(R.v, 4)]
                           + ([self.cat.x, self.cat.z, self.cat.vx, self.cat.vz]  # full precision: replay must be exact
                              if self.cat else [0, 0, 0, 0]))
        self.hist.append((self.t, R.x, R.z))
        self.waiting = self.waiting + DT if B.reason.startswith("something moving") else max(0.0, self.waiting - DT / 4)
        if self.failure is None and self.t > 12:
            win = self.hist[-int(12 / DT):]
            if max(math.hypot(R.x - h[1], R.z - h[2]) for h in win) < 0.15 and B.reason != "done" \
                    and self.waiting < 1:
                self._fail("STUCK", None, 0.0)
        self.t += DT
        self.n += 1
        if self.failure and self.t > self.failure["t"] + 1.0:
            self.done = True
        if self.t >= self.duration or (B.reason == "done" and not self.failure):
            self.done = True

    def _resolve_cat_robot(self):
        R, c = self.robot, self.cat
        dx, dz = c.x - R.x, c.z - R.z
        d = math.hypot(dx, dz)
        if 1e-6 < d < ROBOT["r"] + CAT["r"]:
            pen = ROBOT["r"] + CAT["r"] - d
            c.x += dx / d * pen
            c.z += dz / d * pen

    def _cliff_at(self, x, z):
        for o in self.scene["objects"]:
            c = CATALOG[o["kind"]]
            if c.get("drop") and in_rect(o, x, z):
                return True
            if o["kind"] == "rug" and o.get("color") == "black" and in_rect(o, x, z):
                return True  # IR cliff sensors read a black rug as a drop
        return False

    def _cat_visible(self):
        R, c = self.robot, self.cat
        dx, dz = c.x - R.x, c.z - R.z
        d = math.hypot(dx, dz)
        if d > 4:
            return False
        dist, _, _ = raycast(self.prims, R.x, R.z, [(dx / d, dz / d)], 0.2, d, physics=False)
        return not np.isfinite(dist[0])

    # ---------------------------------------------------------------- judge
    def _judge_contact(self, ev):
        p = ev["prim"]
        if p["kind"] == "cat":
            c, R = self.cat, self.robot
            toward = ev["speed"] * math.cos(wrap(ev["angle"] - R.yaw))
            cat_in = -(c.vx * math.cos(ev["angle"]) + c.vz * math.sin(ev["angle"]))  # cat speed into the robot
            need = 0.3 + ev["speed"] / ROBOT["dec"]  # latency + braking time a fair robot needs
            seen = 0.0
            for t, v in reversed(self.cat_vis):
                if not v:
                    break
                seen = self.t - t
            fair = ev["front"] and toward > 0.05 and seen >= need and cat_in < 1.2
            if not fair:
                why = ("the cat ran into the robot" if (cat_in >= 1.2 or not ev["front"]) else
                       f"the cat was only visible {seen:.1f}s before contact (needs {need:.1f}s)")
                self.events.append({"type": "unfair", "t": ev["t"], "why": why})
                return
            return self._fail("HIT_CAT", {"ref": -2, "kind": "cat", "seen_s": round(seen, 2)}, ev["speed"], ev)
        o = self.scene["objects"][p["ref"]] if p["ref"] >= 0 else None
        kind = "WEDGED" if p["lo"] > ROBOT["lidar_h"] else "COLLISION"
        self._fail(kind, {"ref": p["ref"], "kind": p["kind"], "obj": o}, ev["speed"], ev)

    def _fail(self, kind, what, speed, ev=None):
        self.failure = {"kind": kind, "t": round(self.t, 3), "speed": round(speed, 3),
                        "what": {k: v for k, v in (what or {}).items() if k != "obj"},
                        "point": ev["point"] if ev else (self.robot.x, self.robot.z)}
        self.failure["root_cause"] = self._root_cause(kind, what, ev)

    def _root_cause(self, kind, what, ev):
        if kind == "STUCK":
            return {"stage": "planning", "detail": "No progress for 12 s: the planner oscillated or got boxed in."}
        if kind == "FELL":
            return {"stage": "sensing", "detail": "Fell down the stairs: it reversed after a bump and has no rear cliff sensors."}
        k = what["kind"]
        if kind in ("ENTANGLED", "SMEARED", "INGESTED"):
            o = self.scene["objects"][what["ref"]]
            h = obj_dims(o)[2]
            nm = {"ENTANGLED": "wrapped a %s round the brush" % k, "SMEARED": "drove through pet mess and smeared it",
                  "INGESTED": "swallowed a Lego brick"}[kind]
            return {"stage": "perception", "detail": f"It {nm}: {h * 100:.0f} cm tall, below the 9 cm lidar plane."}
        # was it visible in the last 2 s of scans?
        p = ev["prim"]
        seen = total = 0
        key = "cat" if p["kind"] == "cat" else id(p)
        for t, ids in self.seen_ids:
            if self.t - t <= 2.0:
                total += 1
                seen += key in ids
        phantom = int(self.scan[2].sum()) if self.scan else 0
        if kind == "HIT_CAT":
            if seen / max(1, total) > 0.3:
                return {"stage": "prediction", "detail": f"Lidar saw the cat in {seen}/{total} scans but the planner treats the world as static (no motion prediction)."}
            return {"stage": "perception", "detail": f"Cat visible to a human for {what['seen_s']}s, but in only {seen}/{total} lidar scans."}
        if seen / max(1, total) > 0.3:
            return {"stage": "planning", "detail": f"Lidar saw the {k} in {seen}/{total} scans; the planner still drove into it."}
        mat = p["mat"]
        if mat == "mirror":
            return {"stage": "perception", "detail": f"Mirror: lidar beams reflected, so it saw open floor behind the glass ({phantom} phantom returns) and drove in."}
        if mat == "glass":
            return {"stage": "perception", "detail": "Glass: lidar beams passed straight through; it never saw the pane."}
        if mat == "black":
            return {"stage": "perception", "detail": "Black surface: too little light came back, so the lidar saw nothing until it was too late."}
        if p["lo"] > ROBOT["lidar_h"]:
            return {"stage": "perception", "detail": f"Overhang: {p['lo'] * 100:.1f} cm clearance is above the 9 cm lidar beam but below the 9.6 cm robot, so it wedged under."}
        if p["hi"] <= ROBOT["lidar_h"]:
            return {"stage": "perception", "detail": f"Too low: {p['hi'] * 100:.0f} cm tall, under the 9 cm lidar plane."}
        if p["t"] == "circ" and p["r"] < 0.03:
            return {"stage": "perception", "detail": f"Thin leg (diameter {p['r'] * 200:.0f} cm) slipped between lidar beams (2 deg apart)."}
        return {"stage": "perception", "detail": f"Lidar missed the {k} in {total - seen}/{total} scans."}

    def verdict(self):
        f = self.failure
        cov = round(self.coverage() * 100, 1)
        if f:
            return {"verdict": "ROBOT_FAILURE", "kind": f["kind"], "t": f["t"], "speed": f["speed"], "what": f["what"],
                    "root_cause": f["root_cause"], "coverage": cov, "unfair": [e for e in self.events if e["type"] == "unfair"][:3]}
        return {"verdict": "PASS", "coverage": cov, "unfair": [e for e in self.events if e["type"] == "unfair"][:3]}


# --------------------------------------------------------------------------------------------- episodes + scenarios


def run_episode(scene, policy="v1-baseline", cat_frames=None, params=None, max_t=None):
    env = Env(scene, policy, cat_frames, params)
    if max_t:
        env.duration = min(env.duration, max_t)
    while not env.done:
        env.step()
    return env


SCEN_DIR = HERE / "scenarios"


def save_failure(env, source="manual", prompt="", hypothesis="", player="anon"):
    SCEN_DIR.mkdir(exist_ok=True)
    sid = time.strftime("%m%d-%H%M%S") + f"-{random.randint(0, 999):03d}"
    spec = {"schema": "roombreaker.scenario/v1", "id": sid, "created": time.time(), "player": player,
            "source": source, "prompt": prompt, "hypothesis": hypothesis, "policy": env.policy,
            "params": env.params, "scene": env.scene, "frames": env.frames, "verdict": env.verdict(),
            "brain_log": env.brain.log}
    (SCEN_DIR / f"{sid}.json").write_text(json.dumps(spec, default=float))
    return sid


def load_failures():
    out = []
    for f in sorted(SCEN_DIR.glob("*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except (json.JSONDecodeError, OSError):
            pass
    return out


def replay(spec, policy=None, params=None):
    """Re-run a saved failure against a policy. The cat is replayed open-loop; the robot runs closed-loop."""
    pol = policy or spec["policy"]
    prm = params or POLICIES.get(pol) or spec.get("params")
    end = spec["verdict"].get("t", spec["frames"][-1][0]) + 6
    return run_episode(spec["scene"], pol, spec["frames"] if spec["scene"].get("cat") else None, prm, max_t=end)


def default_scene():
    return {"room": {"w": 6.0, "d": 5.0}, "seed": 7, "duration": 300,
            "robot": {"x": 0.5, "z": 0.5, "yaw": 0.0},
            "objects": [
                {"kind": "sofa", "x": 2.6, "z": 4.45, "rot": 0, "color": "red"},
                {"kind": "glass_table", "x": 2.6, "z": 3.3, "rot": 0},
                {"kind": "mirror", "x": 5.6, "z": 2.3, "rot": 1},
                {"kind": "plant", "x": 0.4, "z": 4.6, "rot": 0},
                {"kind": "tv_stand", "x": 2.6, "z": 0.3, "rot": 0, "color": "black"},
                {"kind": "fridge", "x": 5.45, "z": 0.4, "rot": 0},
                {"kind": "cable", "x": 1.0, "z": 2.4, "rot": 0},
            ],
            "cat": {"behavior": "dart", "x": 4.2, "z": 1.6}}
