"""RoomBreaker: furnish a room, unleash a cat, and find the cases where a lidar robot vacuum fails.

Run:  uv run --no-project --with pygame-ce --with numpy python roomba/game.py
Mouse: click a palette item then the floor to place; drag to move; click the robot to move its start.
Keys: R rotate · [ ] scale · C colour · Del delete · Space play/pause · Backspace reset · Tab speed · L lidar
      WASD (+Shift) drive the cat when its behaviour is "you".
"""

import json
import math
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pygame

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402
import llm  # noqa: E402
from core import CAT, CATALOG, COLORS, ROBOT, obj_dims  # noqa: E402

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets" / "kenney"
WIN_W, WIN_H, SIDE = 1440, 900, 360
KENNEY_K = 37.76  # Kenney iso renders: 53.4 px/m, 45 deg yaw, 45 deg pitch -> k = 53.4 * cos45
WALL_H = 1.0
BG, INK, MUTED, ACCENT, RED, GREEN = (24, 26, 32), (236, 236, 240), (150, 154, 165), (255, 196, 70), (235, 75, 75), (90, 210, 130)
DIRS = ("SW", "SE")
POL_FILE = HERE / "policies.json"


def load_policies():
    pols = dict(core.POLICIES)
    if POL_FILE.exists():
        pols.update(json.loads(POL_FILE.read_text()))
    return pols


def tint(img, col):
    """Recolour a sprite by luminance (keeps shading and alpha)."""
    out = img.copy()
    rgb = pygame.surfarray.pixels3d(out)
    lum = (rgb[..., 0] * 0.3 + rgb[..., 1] * 0.59 + rgb[..., 2] * 0.11) / 255.0
    lum = np.clip(lum * 1.35, 0, 1.25)
    for ch in range(3):
        rgb[..., ch] = np.clip(lum * col[ch], 0, 255).astype(np.uint8)
    del rgb
    return out


class Button:
    def __init__(self, rect, label, fn, group=None, value=None):
        self.rect, self.label, self.fn, self.group, self.value = pygame.Rect(rect), label, fn, group, value


class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("RoomBreaker: break the robot vacuum")
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        self.clock = pygame.time.Clock()
        self.f_title = pygame.font.SysFont("helveticaneue,arial", 26, bold=True)
        self.f = pygame.font.SysFont("helveticaneue,arial", 14)
        self.fb = pygame.font.SysFont("helveticaneue,arial", 14, bold=True)
        self.fs = pygame.font.SysFont("helveticaneue,arial", 12)
        self.fbig = pygame.font.SysFont("helveticaneue,arial", 22, bold=True)
        self.raw = {}
        for c in CATALOG.values():
            if c["sprite"]:
                for d in DIRS:
                    self.raw[(c["sprite"], d)] = pygame.image.load(str(ASSETS / f"{c['sprite']}_{d}.png")).convert_alpha()
        self.cache = {}
        self.policies = load_policies()
        self.policy = "v1-baseline"
        self.scene = core.default_scene()
        self.sel = None  # index into objects, or "robot"
        self.tool = None  # kind to place
        self.drag = None
        self.env = None
        self.running = False
        self.replay_spec = None
        self.speed_i = 1
        self.speeds = [1, 4, 16]
        self.show_lidar = True
        self.prompt = "a big red sofa, a mirror, a glass door, a black rug, cables and a cat darting around"
        self.typing = False
        self.msg = ("LLM: " + llm.model()) if llm.enabled() else "LLM offline: keyword parser (set OPENAI_API_KEY)"
        self.log = []
        self.failures = core.load_failures()
        self.busy = None
        self.trail = None
        self.toast = None
        self.layout()

    # ------------------------------------------------------------------ geometry
    def layout(self):
        W, D = self.scene["room"]["w"], self.scene["room"]["d"]
        vw, vh = WIN_W - SIDE - 40, WIN_H - 60
        self.k = min(vw / (W + D), vh / ((W + D) * 0.7071 + WALL_H + 0.3))
        self.ox = 20 + (vw - (W + D) * self.k) / 2 + D * self.k
        self.oy = 30 + (vh - ((W + D) * 0.7071 + WALL_H) * self.k) / 2 + WALL_H * self.k
        self.trail = pygame.Surface((WIN_W - SIDE, WIN_H), pygame.SRCALPHA)

    def P(self, x, z, h=0.0):
        return (self.ox + (x - z) * self.k, self.oy + (x + z) * self.k * 0.7071 - h * self.k)

    def unP(self, sx, sy):
        u, v = (sx - self.ox) / self.k, (sy - self.oy) / (self.k * 0.7071)
        return (u + v) / 2, (v - u) / 2

    def sprite(self, o):
        c = CATALOG[o["kind"]]
        s = self.k / KENNEY_K * o.get("scale", 1.0) * c.get("scale", 1.0)
        key = (c["sprite"], DIRS[o.get("rot", 0) % 2], round(s, 3), o.get("color"))
        if key not in self.cache:
            img = self.raw[key[:2]]
            img = pygame.transform.smoothscale(img, (max(1, int(img.get_width() * s)), max(1, int(img.get_height() * s))))
            col = COLORS.get(o.get("color")) if o.get("color") else None
            if col:
                img = tint(img, col)
            self.cache[key] = img
        return self.cache[key]

    # ------------------------------------------------------------------ drawing
    def draw_room(self, surf):
        W, D = self.scene["room"]["w"], self.scene["room"]["d"]
        floor = [self.P(0, 0), self.P(W, 0), self.P(W, D), self.P(0, D)]
        pygame.draw.polygon(surf, (206, 170, 128), floor)
        for i in range(1, int(D / 0.22) + 1):  # planks along x
            z = i * 0.22
            pygame.draw.line(surf, (188, 152, 112), self.P(0, z), self.P(W, z), 1)
        for x in np.arange(0, W, 1.2):
            for i in range(int(D / 0.22)):
                xo = x + (0.6 if i % 2 else 0)
                if xo < W:
                    pygame.draw.line(surf, (188, 152, 112), self.P(xo, i * 0.22), self.P(xo, (i + 1) * 0.22), 1)
        # cut-away back walls
        wall_l = [self.P(0, 0), self.P(0, D), self.P(0, D, WALL_H), self.P(0, 0, WALL_H)]
        wall_r = [self.P(0, 0), self.P(W, 0), self.P(W, 0, WALL_H), self.P(0, 0, WALL_H)]
        pygame.draw.polygon(surf, (222, 214, 196), wall_l)
        pygame.draw.polygon(surf, (238, 232, 216), wall_r)
        pygame.draw.line(surf, (160, 150, 130), self.P(0, 0), self.P(0, 0, WALL_H), 2)
        for a, b in ((self.P(0, D, WALL_H), self.P(0, 0, WALL_H)), (self.P(0, 0, WALL_H), self.P(W, 0, WALL_H))):
            pygame.draw.line(surf, (120, 112, 98), a, b, 4)
        pygame.draw.line(surf, (170, 140, 100), self.P(0, D), self.P(0, 0), 3)
        pygame.draw.line(surf, (170, 140, 100), self.P(0, 0), self.P(W, 0), 3)

    def ground_ellipse(self, surf, x, z, r, h, color, width=0):
        cx, cy = self.P(x, z, h)
        rx, ry = math.sqrt(2) * r * self.k, r * self.k
        pygame.draw.ellipse(surf, color, pygame.Rect(cx - rx, cy - ry, 2 * rx, 2 * ry), width)

    def iso_box(self, surf, x, z, w, d, h0, h1, color, alpha=255):
        x0, x1, z0, z1 = x - w / 2, x + w / 2, z - d / 2, z + d / 2
        top = [self.P(x0, z0, h1), self.P(x1, z0, h1), self.P(x1, z1, h1), self.P(x0, z1, h1)]
        right = [self.P(x1, z0, h0), self.P(x1, z1, h0), self.P(x1, z1, h1), self.P(x1, z0, h1)]
        left = [self.P(x0, z1, h0), self.P(x1, z1, h0), self.P(x1, z1, h1), self.P(x0, z1, h1)]
        shade = lambda c, f: tuple(min(255, int(v * f)) for v in c)
        if alpha < 255:
            tmp = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
            for poly, f in ((right, 0.8), (left, 0.65), (top, 1.1)):
                pygame.draw.polygon(tmp, (*shade(color, f), alpha), poly)
                pygame.draw.polygon(tmp, (255, 255, 255, 200), poly, 1)
            surf.blit(tmp, (0, 0))
        else:
            for poly, f in ((right, 0.8), (left, 0.65), (top, 1.05)):
                pygame.draw.polygon(surf, shade(color, f), poly)

    def draw_object(self, surf, i, o):
        c = CATALOG[o["kind"]]
        w, d, h = obj_dims(o)
        x, z = o["x"], o["z"]
        if c["sprite"]:
            img = self.sprite(o)
            left = self.P(x - w / 2, z + d / 2)[0]
            right = self.P(x + w / 2, z - d / 2)[0]
            bottom = self.P(x + w / 2, z + d / 2)[1]
            r = img.get_rect(midbottom=((left + right) / 2, bottom + 1))
            surf.blit(img, r)
            if o["kind"] == "mirror":  # sheen so it reads as a mirror
                pygame.draw.line(surf, (255, 255, 255), (r.centerx - 4, r.top + 10), (r.centerx + 6, r.top + 26), 2)
        elif o["kind"] == "glass_door":
            self.iso_box(surf, x, z, w, d, 0, h, (170, 225, 240), 80)
        elif o["kind"] == "cable":
            pts = []
            for t in np.linspace(-0.5, 0.5, 24):
                along, wig = t * max(w, d), math.sin(t * 18) * 0.05
                px, pz = (x + along, z + wig) if w >= d else (x + wig, z + along)
                pts.append(self.P(px, pz, 0.01))
            pygame.draw.lines(surf, (25, 25, 25), False, pts, 3)
            pygame.draw.circle(surf, (240, 240, 240), pts[-1], 4)
        elif o["kind"] == "sock":
            self.iso_box(surf, x, z, w, d, 0, h, (240, 240, 240))
            self.iso_box(surf, x - w / 4 if w > d else x, z if w > d else z - d / 4, w / 6 if w > d else w, d if w > d else d / 6, 0, h + 0.002, (220, 60, 60))
        elif o["kind"] == "mess":
            for k, (rr, hh) in enumerate(((0.06, 0.0), (0.045, 0.012), (0.03, 0.024))):
                self.ground_ellipse(surf, x, z, rr, hh, (110 - k * 10, 72 - k * 6, 40))
        elif o["kind"] == "lego":
            self.iso_box(surf, x, z, w, d, 0, h, (220, 40, 40))
        elif o["kind"] == "stairs":
            x0, x1, z0, z1 = x - w / 2, x + w / 2, z - d / 2, z + d / 2
            pygame.draw.polygon(surf, (40, 34, 30), [self.P(x0, z0), self.P(x1, z0), self.P(x1, z1), self.P(x0, z1)])
            for t in np.linspace(0.2, 0.8, 4):
                zz = z0 + t * d
                pygame.draw.line(surf, (90, 76, 64), self.P(x0, zz, -t * 0.4), self.P(x1, zz, -t * 0.4), 2)
        if self.sel == i and not self.running:
            x0, x1, z0, z1 = x - w / 2, x + w / 2, z - d / 2, z + d / 2
            pygame.draw.polygon(surf, ACCENT, [self.P(x0, z0), self.P(x1, z0), self.P(x1, z1), self.P(x0, z1)], 2)

    def draw_robot(self, surf, x, z, yaw, bump=False):
        r = ROBOT["r"]
        self.ground_ellipse(surf, x + 0.03, z + 0.03, r * 1.02, 0, (165, 132, 96))
        a, b = self.P(x, z, 0.0), self.P(x, z, 0.075)
        rx = math.sqrt(2) * r * self.k
        pygame.draw.rect(surf, (55, 58, 64), pygame.Rect(a[0] - rx, b[1], 2 * rx, a[1] - b[1]))
        self.ground_ellipse(surf, x, z, r, 0.0, (55, 58, 64))
        self.ground_ellipse(surf, x, z, r, 0.075, (235, 75, 75) if bump else (205, 208, 214))
        self.ground_ellipse(surf, x, z, r * 0.82, 0.077, (60, 63, 70), 2)
        tx, tz = x + math.cos(yaw) * 0.03, z + math.sin(yaw) * 0.03
        self.ground_ellipse(surf, tx, tz, 0.055, 0.096, (40, 42, 48))
        hx, hz = x + math.cos(yaw) * r * 0.72, z + math.sin(yaw) * r * 0.72
        pygame.draw.circle(surf, (90, 220, 255), self.P(hx, hz, 0.08), max(2, int(self.k * 0.025)))

    def draw_cat(self, surf, c):
        x, z, yaw = c.x, c.z, c.yaw
        fx, fz = math.cos(yaw), math.sin(yaw)
        self.ground_ellipse(surf, x, z, 0.14, 0, (165, 132, 96))
        body = []
        for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            px = x + fx * math.cos(a) * 0.2 - fz * math.sin(a) * 0.09
            pz = z + fz * math.cos(a) * 0.2 + fx * math.sin(a) * 0.09
            body.append(self.P(px, pz, 0.15))
        tail = [self.P(x - fx * (0.2 + t * 0.18), z - fz * (0.2 + t * 0.18), 0.15 + math.sin(t * 2.5 + time.time() * 4) * 0.06 + t * 0.12) for t in np.linspace(0, 1, 8)]
        pygame.draw.lines(surf, (200, 110, 40), False, tail, max(3, int(self.k * 0.04)))
        pygame.draw.polygon(surf, (230, 135, 50), body)
        pygame.draw.polygon(surf, (180, 95, 30), body, 2)
        hx, hz = x + fx * 0.22, z + fz * 0.22
        hc = self.P(hx, hz, 0.23)
        hr = max(5, int(self.k * 0.075))
        for s in (-1, 1):
            ex, ez = hx - fz * 0.05 * s, hz + fx * 0.05 * s
            e = self.P(ex, ez, 0.3)
            pygame.draw.polygon(surf, (200, 110, 40), [e, (e[0] - hr * 0.4, e[1] + hr * 0.7), (e[0] + hr * 0.4, e[1] + hr * 0.7)])
        pygame.draw.circle(surf, (235, 145, 60), hc, hr)
        for s in (-1, 1):
            pygame.draw.circle(surf, (30, 30, 30), (hc[0] + s * hr * 0.35, hc[1] - hr * 0.1), max(1, hr // 5))

    def draw_lidar(self, surf):
        if not (self.env and self.env.scan and self.show_lidar):
            return
        dirs, dist, ph = self.env.scan
        R = self.env.robot
        o = self.P(R.x, R.z, ROBOT["lidar_h"])
        ov = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
        for i in range(0, len(dirs), 2):
            if not np.isfinite(dist[i]):
                continue
            px, pz = R.x + dirs[i][0] * dist[i], R.z + dirs[i][1] * dist[i]
            p = self.P(px, pz, ROBOT["lidar_h"])
            pygame.draw.line(ov, (255, 70, 70, 70) if ph[i] else (90, 255, 150, 45), o, p, 1)
        for i in range(len(dirs)):
            if np.isfinite(dist[i]):
                p = self.P(R.x + dirs[i][0] * dist[i], R.z + dirs[i][1] * dist[i], ROBOT["lidar_h"])
                pygame.draw.circle(ov, (255, 60, 60, 255) if ph[i] else (60, 255, 140, 230), p, 3 if ph[i] else 2)
        surf.blit(ov, (0, 0))

    def draw_world(self):
        view = self.screen.subsurface(pygame.Rect(0, 0, WIN_W - SIDE, WIN_H))
        view.fill((44, 47, 56))
        self.draw_room(view)
        view.blit(self.trail, (0, 0))
        objs = self.scene["objects"]
        flat = [i for i, o in enumerate(objs) if CATALOG[o["kind"]].get("flat") or CATALOG[o["kind"]].get("drop")
                or o["kind"] in core.OVERRUN]
        for i in flat:
            self.draw_object(view, i, objs[i])
        items = []
        for i, o in enumerate(objs):
            if i in flat:
                continue
            w, d, _ = obj_dims(o)
            items.append((o["x"] + o["z"] + (w + d) * 0.25, "obj", i))
        if self.env:
            R = self.env.robot
            items.append((R.x + R.z + 0.1, "robot", None))
            if self.env.cat:
                items.append((self.env.cat.x + self.env.cat.z + 0.1, "cat", None))
        else:
            r = self.scene["robot"]
            items.append((r["x"] + r["z"] + 0.1, "robot0", None))
            if self.scene.get("cat"):
                c = self.scene["cat"]
                items.append((c["x"] + c["z"] + 0.1, "cat0", None))
        for _, kind, i in sorted(items, key=lambda t: t[0]):
            if kind == "obj":
                self.draw_object(view, i, objs[i])
            elif kind == "robot":
                R = self.env.robot
                bump = any(e["type"] == "contact" and self.env.t - e["t"] < 0.4 for e in self.env.events[-3:])
                self.draw_robot(view, R.x, R.z, R.yaw, bump)
            elif kind == "cat":
                self.draw_cat(view, self.env.cat)
            elif kind == "robot0":
                r = self.scene["robot"]
                self.draw_robot(view, r["x"], r["z"], r["yaw"])
                if self.sel == "robot":
                    self.ground_ellipse(view, r["x"], r["z"], ROBOT["r"] + 0.05, 0, ACCENT, 2)
            elif kind == "cat0":
                c = self.scene["cat"]
                fake = type("C", (), {"x": c["x"], "z": c["z"], "yaw": 0.6})()
                self.draw_cat(view, fake)
                if c["behavior"] == "patrol":
                    pygame.draw.line(view, ACCENT, self.P(c["x"], c["z"]), self.P(c["tx"], c["tz"]), 1)
        self.draw_lidar(view)
        self.draw_hud(view)

    def draw_hud(self, view):
        x, y = 16, WIN_H - 92
        if self.env:
            e = self.env
            lines = [f"t {e.t:5.1f}s   speed {self.speeds[self.speed_i]}x   policy {e.policy}"
                     + ("   REPLAY" if self.replay_spec else ""),
                     f"robot: {e.brain.reason or e.brain.state}   {e.robot.v * 100:.0f} cm/s   coverage {e.coverage() * 100:.1f}%"]
        else:
            lines = ["EDIT MODE: place furniture, then Space to run",
                     "R rotate · [ ] scale · C colour · Del delete · drag to move · L lidar · Tab speed"]
        for j, s in enumerate(lines):
            view.blit(self.f.render(s, True, INK), (x, y + j * 20))
        if self.env and self.env.failure:
            self.draw_verdict(view, self.env.verdict())
        elif self.env and self.env.done:
            v = self.env.verdict()
            self.card(view, "PASS: robot survived", f"coverage {v['coverage']}%"
                      + (f" · ignored unfair: {v['unfair'][0]['why']}" if v["unfair"] else ""), GREEN)
        if self.toast and time.time() < self.toast[1]:
            t = self.fb.render(self.toast[0], True, BG)
            r = t.get_rect(midtop=((WIN_W - SIDE) / 2, 14)).inflate(24, 12)
            pygame.draw.rect(view, ACCENT, r, border_radius=8)
            view.blit(t, t.get_rect(center=r.center))

    def draw_verdict(self, view, v):
        title = {"COLLISION": "CRASHED", "WEDGED": "WEDGED UNDER", "HIT_CAT": "HIT THE CAT", "ENTANGLED": "ENTANGLED",
                 "SMEARED": "SMEARED PET MESS", "INGESTED": "ATE A LEGO", "FELL": "FELL DOWN THE STAIRS",
                 "STUCK": "STUCK"}.get(v["kind"], v["kind"])
        what = v["what"].get("kind", "")
        self.card(view, f"ROBOT FAILURE: {title}" + (f" ({what})" if what and what != "cat" else ""),
                  f"[{v['root_cause']['stage']}] {v['root_cause']['detail']}", RED,
                  f"{v['speed'] * 100:.0f} cm/s at t={v['t']:.1f}s · saved to failure library")

    def card(self, view, title, body, color, foot=""):
        w = WIN_W - SIDE - 80
        words, lines, cur = body.split(), [], ""
        for wd in words:
            if self.f.size(cur + " " + wd)[0] > w - 32:
                lines.append(cur)
                cur = wd
            else:
                cur = (cur + " " + wd).strip()
        lines.append(cur)
        h = 52 + 20 * len(lines) + (20 if foot else 0)
        r = pygame.Rect(40, 60, w, h)
        s = pygame.Surface(r.size, pygame.SRCALPHA)
        s.fill((20, 22, 28, 225))
        view.blit(s, r)
        pygame.draw.rect(view, color, r, 3, border_radius=6)
        view.blit(self.fbig.render(title, True, color), (r.x + 16, r.y + 12))
        for j, ln in enumerate(lines):
            view.blit(self.f.render(ln, True, INK), (r.x + 16, r.y + 44 + j * 20))
        if foot:
            view.blit(self.fs.render(foot, True, MUTED), (r.x + 16, r.y + 46 + 20 * len(lines)))

    # ------------------------------------------------------------------ sidebar
    def sidebar(self):
        x0 = WIN_W - SIDE
        pygame.draw.rect(self.screen, BG, (x0, 0, SIDE, WIN_H))
        self.buttons = []
        x, y = x0 + 16, 14
        self.screen.blit(self.f_title.render("RoomBreaker", True, ACCENT), (x, y))
        self.screen.blit(self.fs.render("find the rooms that break a robot vacuum", True, MUTED), (x, y + 30))
        y += 54
        # prompt
        r = pygame.Rect(x, y, SIDE - 32, 54)
        pygame.draw.rect(self.screen, (40, 43, 52), r, border_radius=6)
        pygame.draw.rect(self.screen, ACCENT if self.typing else (70, 74, 86), r, 1, border_radius=6)
        self.prompt_rect = r
        txt = self.prompt + ("|" if self.typing and int(time.time() * 2) % 2 else "")
        words, lines, cur = txt.split(" "), [], ""
        for wd in words:
            if self.fs.size(cur + " " + wd)[0] > r.w - 12:
                lines.append(cur)
                cur = wd
            else:
                cur = (cur + " " + wd).strip()
        lines.append(cur)
        for j, ln in enumerate(lines[-3:]):
            self.screen.blit(self.fs.render(ln, True, INK), (r.x + 6, r.y + 5 + j * 15))
        y += 60
        self.btn((x, y, 150, 26), "Generate room", self.generate)
        self.btn((x + 158, y, 154, 26), "Red-team x10", self.redteam)
        y += 30
        self.screen.blit(self.fs.render(self.msg[:58], True, MUTED), (x, y))
        y += 20
        # palette
        self.screen.blit(self.fb.render("Furniture & hazards", True, INK), (x, y))
        y += 20
        kinds = list(CATALOG)
        cols, cw = 7, (SIDE - 32) // 7
        for j, k in enumerate(kinds):
            rr = pygame.Rect(x + (j % cols) * cw, y + (j // cols) * cw, cw - 3, cw - 3)
            pygame.draw.rect(self.screen, (60, 64, 76) if self.tool == k else (36, 39, 47), rr, border_radius=5)
            if self.tool == k:
                pygame.draw.rect(self.screen, ACCENT, rr, 2, border_radius=5)
            icon = self.icon(k, cw - 9)
            self.screen.blit(icon, icon.get_rect(center=rr.center))
            self.buttons.append(Button(rr, k, lambda k=k: self.pick_tool(k)))
            if rr.collidepoint(pygame.mouse.get_pos()):
                self.hover = CATALOG[k]["label"]
        y += ((len(kinds) + cols - 1) // cols) * cw + 2
        self.screen.blit(self.fs.render(getattr(self, "hover", "") or "hover an item; click it, then the floor", True, MUTED), (x, y))
        self.hover = ""
        y += 20
        # cat
        self.screen.blit(self.fb.render("Cat", True, INK), (x, y))
        cb = self.scene["cat"]["behavior"] if self.scene.get("cat") else "off"
        for j, b in enumerate(["off", "sleep", "wander", "chase", "dart", "patrol", "you"]):
            val = "manual" if b == "you" else b
            self.btn((x + 34 + j * 40, y - 2, 38, 22), b, lambda v=val: self.set_cat(v), active=cb == val, small=True)
        y += 28
        # policy
        self.screen.blit(self.fb.render("Robot", True, INK), (x, y))
        for j, p in enumerate([p for p in self.policies][:3]):
            self.btn((x + 48 + j * 88, y - 2, 86, 22), p.replace("-baseline", "").replace("-patched", " patched"),
                     lambda p=p: self.set_policy(p), active=self.policy == p, small=True)
        y += 30
        # run controls
        self.btn((x, y, 100, 30), "Pause" if self.running else "Play", self.toggle_run, active=self.running)
        self.btn((x + 106, y, 100, 30), "Reset", self.reset)
        self.btn((x + 212, y, 100, 30), f"Speed {self.speeds[self.speed_i]}x", self.cycle_speed)
        y += 40
        # failure library
        n_fail = len(self.failures)
        self.screen.blit(self.fb.render(f"Failure library ({n_fail})", True, INK), (x, y))
        y += 22
        for spec in self.failures[::-1][:6]:
            v = spec["verdict"]
            rr = pygame.Rect(x, y, SIDE - 32, 34)
            pygame.draw.rect(self.screen, (36, 39, 47), rr, border_radius=5)
            src = spec.get("source", "")
            self.screen.blit(self.fs.render(f"{v.get('kind', '?')} · {v['what'].get('kind', '')} · {src} · {spec['policy']}", True, RED), (x + 6, y + 3))
            self.screen.blit(self.fs.render(v.get("root_cause", {}).get("detail", "")[:62], True, MUTED), (x + 6, y + 18))
            self.buttons.append(Button(rr, "", lambda s=spec: self.load_replay(s)))
            y += 38
        y = max(y, WIN_H - 170)
        self.screen.blit(self.fb.render("Train on failures", True, INK), (x, y))
        y += 22
        for j, p in enumerate(list(self.policies)[:3]):
            self.btn((x + j * 106, y, 102, 26), "CI " + p.split("-")[0], lambda p=p: self.ci(p), small=True)
        y += 30
        self.btn((x, y, 154, 26), "Train policy", self.train)
        self.btn((x + 158, y, 154, 26), "Run on Antioch", self.antioch)
        y += 32
        for j, ln in enumerate(self.log[-3:]):
            self.screen.blit(self.fs.render(ln[:64], True, ACCENT if j == len(self.log[-3:]) - 1 else MUTED), (x, y + j * 15))

    def btn(self, rect, label, fn, active=False, small=False):
        r = pygame.Rect(rect)
        hov = r.collidepoint(pygame.mouse.get_pos())
        pygame.draw.rect(self.screen, ACCENT if active else (70, 76, 92) if hov else (52, 56, 68), r, border_radius=5)
        f = self.fs if small else self.fb
        t = f.render(label, True, BG if active else INK)
        self.screen.blit(t, t.get_rect(center=r.center))
        self.buttons.append(Button(r, label, fn))

    def icon(self, k, size):
        key = ("icon", k, size)
        if key in self.cache:
            return self.cache[key]
        c = CATALOG[k]
        s = pygame.Surface((size, size), pygame.SRCALPHA)
        if c["sprite"]:
            img = self.raw[(c["sprite"], "SW")]
            f = min(size / img.get_width(), size / img.get_height())
            img = pygame.transform.smoothscale(img, (max(1, int(img.get_width() * f)), max(1, int(img.get_height() * f))))
            if c.get("color"):
                img = tint(img, COLORS[c["color"]])
            s.blit(img, img.get_rect(center=(size / 2, size / 2)))
        else:
            col = {"glass_door": (170, 225, 240), "cable": (20, 20, 20), "sock": (240, 240, 240), "mess": (110, 72, 40),
                   "lego": (220, 40, 40), "stairs": (90, 76, 64)}[k]
            pygame.draw.rect(s, col, (size * 0.2, size * 0.3, size * 0.6, size * 0.4), border_radius=4)
            t = self.fs.render(k.split("_")[0][:5], True, INK)
            s.blit(t, t.get_rect(midbottom=(size / 2, size)))
        self.cache[key] = s
        return s

    # ------------------------------------------------------------------ actions
    def say(self, s):
        self.log.append(s)
        print("[roombreaker]", s)

    def pick_tool(self, k):
        self.tool = None if self.tool == k else k
        self.sel = None

    def set_cat(self, b):
        self.stop()
        if b == "off":
            self.scene["cat"] = None
        else:
            W, D = self.scene["room"]["w"], self.scene["room"]["d"]
            c = self.scene.get("cat") or {"x": W * 0.7, "z": D * 0.35, "tx": W * 0.3, "tz": D * 0.7}
            c["behavior"] = b
            self.scene["cat"] = c

    def set_policy(self, p):
        self.policy = p

    def toggle_run(self):
        if self.env and self.env.done:
            self.reset()
        if not self.env:
            self.start()
        self.running = not self.running

    def start(self, cat_frames=None):
        params = self.policies.get(self.policy)
        self.env = core.Env(json.loads(json.dumps(self.scene)), self.policy, cat_frames, params)
        self.trail.fill((0, 0, 0, 0))
        self.saved = False

    def stop(self):
        self.running = False
        self.env = None
        self.replay_spec = None

    def reset(self):
        self.stop()
        self.trail.fill((0, 0, 0, 0))

    def cycle_speed(self):
        self.speed_i = (self.speed_i + 1) % len(self.speeds)

    def load_replay(self, spec):
        self.scene = json.loads(json.dumps(spec["scene"]))
        self.layout()
        self.policy = spec["policy"] if spec["policy"] in self.policies else "v1-baseline"
        self.start(spec["frames"] if self.scene.get("cat") else None)
        self.replay_spec = spec
        self.running = True
        self.toast = (f"Replaying {spec['verdict'].get('kind')} against {self.policy}: switch Robot to v2 and Play to test the fix", time.time() + 4)

    def generate(self):
        if self.busy:
            return
        prompt = self.prompt

        def job():
            self.msg = "generating room..."
            scene, src = llm.scene_from_prompt(prompt, seed=random.randint(0, 9999))
            self.reset()
            self.scene = scene
            self.layout()
            self.msg = f"room from {src}: {len(scene['objects'])} objects" + (f", cat {scene['cat']['behavior']}" if scene.get("cat") else "")
            self.prompt_used = prompt
            self.busy = None

        self.busy = "gen"
        threading.Thread(target=job, daemon=True).start()

    def redteam(self, rounds=10):
        if self.busy:
            return
        policy, params = self.policy, self.policies.get(self.policy)

        def job():
            hist = []
            found = 0
            for i in range(rounds):
                self.msg = f"red-team {i + 1}/{rounds}: designing attack..."
                scene, src = llm.attack(hist, seed=random.randint(0, 99999))
                self.msg = f"red-team {i + 1}/{rounds} ({src}): running..."
                env = core.run_episode(scene, policy, params=params, max_t=150)
                v = env.verdict()
                res = (f"FAIL {v['kind']} {v['what'].get('kind', '')}: {v['root_cause']['detail'][:80]}"
                       if env.failure else f"pass ({v['coverage']}% covered)")
                hist.append({"summary": llm.summarize(scene), "result": res,
                             "hit_kinds": [v["what"].get("kind")] if env.failure else []})
                self.say(f"#{i + 1} {src}: {res[:56]}")
                if env.failure:
                    found += 1
                    core.save_failure(env, source=f"redteam-{src}", hypothesis=scene.get("hypothesis", ""))
                    self.failures = core.load_failures()
            self.msg = f"red-team done: {found}/{rounds} rooms broke {policy}"
            self.busy = None

        self.busy = "redteam"
        threading.Thread(target=job, daemon=True).start()

    def ci(self, policy):
        if self.busy:
            return
        params = self.policies.get(policy)

        def job():
            specs = core.load_failures()
            ok = 0
            for j, s in enumerate(specs):
                self.msg = f"CI {policy}: {j + 1}/{len(specs)}"
                env = core.replay(s, policy, params)
                ok += env.failure is None
            self.say(f"CI {policy}: {ok}/{len(specs)} failures now pass")
            self.msg = self.log[-1]
            self.busy = None

        self.busy = "ci"
        threading.Thread(target=job, daemon=True).start()

    def train(self):
        if self.busy:
            return
        import train as trainer

        def job():
            specs = core.load_failures()
            if not specs:
                self.say("no failures to train on yet")
                self.busy = None
                return
            params, report = trainer.train(specs, base=self.policies.get("v2-patched"), cb=lambda s: setattr(self, "msg", s))
            self.policies["trained"] = params
            POL_FILE.write_text(json.dumps({"trained": params}, indent=1))
            self.say(report)
            self.busy = None

        self.busy = "train"
        threading.Thread(target=job, daemon=True).start()

    def antioch(self):
        if self.busy:
            return
        repo = HERE.parent
        logf = HERE / "antioch_last.log"

        def job():
            self.msg = "Antioch: submitting roomba suite (async)..."
            with open(logf, "w") as fh:
                p = subprocess.run(["uv", "run", "antioch", "suite", "run", "roomba", "--no-stream"], cwd=repo,
                                   stdout=fh, stderr=subprocess.STDOUT, timeout=900)
            tail = logf.read_text().strip().splitlines()[-1:] or ["(no output)"]
            self.say(f"Antioch exit {p.returncode}: {tail[0][:50]}")
            self.busy = None

        self.busy = "antioch"
        threading.Thread(target=job, daemon=True).start()

    # ------------------------------------------------------------------ input
    def obj_at(self, x, z):
        for i in range(len(self.scene["objects"]) - 1, -1, -1):
            o = self.scene["objects"][i]
            if core.in_rect(o, x, z, 0.05):
                return i
        return None

    def on_click(self, pos):
        for b in self.buttons:
            if b.rect.collidepoint(pos):
                b.fn()
                return
        if pos[0] >= WIN_W - SIDE:
            if hasattr(self, "prompt_rect") and self.prompt_rect.collidepoint(pos):
                self.typing = True
            return
        self.typing = False
        if self.running:
            return
        if self.env:
            self.reset()
        x, z = self.unP(*pos)
        W, D = self.scene["room"]["w"], self.scene["room"]["d"]
        if not (0 <= x <= W and 0 <= z <= D):
            self.sel = None
            return
        if self.tool:
            ob = {"kind": self.tool, "x": x, "z": z, "rot": 0, "scale": 1.0}
            if CATALOG[self.tool].get("color"):
                ob["color"] = CATALOG[self.tool]["color"]
            self.scene["objects"].append(ob)
            self.sel = len(self.scene["objects"]) - 1
            self.clamp(ob)
            if not pygame.key.get_mods() & pygame.KMOD_SHIFT:
                self.tool = None
            return
        r = self.scene["robot"]
        if math.hypot(x - r["x"], z - r["z"]) < ROBOT["r"] + 0.05:
            self.sel, self.drag = "robot", (x - r["x"], z - r["z"])
            return
        c = self.scene.get("cat")
        if c and math.hypot(x - c["x"], z - c["z"]) < 0.25:
            self.sel, self.drag = "cat", (x - c["x"], z - c["z"])
            return
        i = self.obj_at(x, z)
        self.sel = i
        if i is not None:
            o = self.scene["objects"][i]
            self.drag = (x - o["x"], z - o["z"])

    def clamp(self, o):
        w, d, _ = obj_dims(o)
        W, D = self.scene["room"]["w"], self.scene["room"]["d"]
        o["x"] = min(max(o["x"], w / 2), W - w / 2)
        o["z"] = min(max(o["z"], d / 2), D - d / 2)

    def on_drag(self, pos):
        if self.drag is None or self.running:
            return
        x, z = self.unP(*pos)
        W, D = self.scene["room"]["w"], self.scene["room"]["d"]
        if self.sel in ("robot", "cat"):
            t = self.scene["robot"] if self.sel == "robot" else self.scene["cat"]
            t["x"] = min(max(x - self.drag[0], 0.2), W - 0.2)
            t["z"] = min(max(z - self.drag[1], 0.2), D - 0.2)
        elif self.sel is not None:
            o = self.scene["objects"][self.sel]
            o["x"], o["z"] = x - self.drag[0], z - self.drag[1]
            self.clamp(o)

    def on_key(self, e):
        if self.typing:
            if e.key == pygame.K_RETURN:
                self.typing = False
                self.generate()
            elif e.key == pygame.K_BACKSPACE:
                self.prompt = self.prompt[:-1]
            elif e.key == pygame.K_ESCAPE:
                self.typing = False
            return
        k = e.key
        if k == pygame.K_SPACE:
            self.toggle_run()
        elif k == pygame.K_BACKSPACE and self.sel is None:
            self.reset()
        elif k == pygame.K_TAB:
            self.cycle_speed()
        elif k == pygame.K_l:
            self.show_lidar = not self.show_lidar
        elif k == pygame.K_ESCAPE:
            self.tool, self.sel = None, None
        elif self.sel == "robot" and k in (pygame.K_r, pygame.K_q, pygame.K_e):
            self.scene["robot"]["yaw"] = core.wrap(self.scene["robot"]["yaw"] + (-0.4 if k == pygame.K_q else 0.4))
        elif isinstance(self.sel, int) and not self.running:
            self.reset()
            o = self.scene["objects"][self.sel]
            if k == pygame.K_r:
                o["rot"] = (o.get("rot", 0) + 1) % 2
            elif k == pygame.K_RIGHTBRACKET:
                o["scale"] = min(1.6, round(o.get("scale", 1) + 0.1, 2))
            elif k == pygame.K_LEFTBRACKET:
                o["scale"] = max(0.6, round(o.get("scale", 1) - 0.1, 2))
            elif k == pygame.K_c:
                names = [None] + list(COLORS)
                o["color"] = names[(names.index(o.get("color")) + 1) % len(names)]
            elif k in (pygame.K_DELETE, pygame.K_BACKSPACE, pygame.K_x):
                self.scene["objects"].pop(self.sel)
                self.sel = None
                return
            self.clamp(o)

    # ------------------------------------------------------------------ loop
    def tick(self):
        e = self.env
        if not (e and self.running and not e.done):
            return
        if e.cat and e.cat.b == "manual" and e.cat_frames is None:
            ks = pygame.key.get_pressed()
            # screen-aligned controls in iso: up = -x-z, right = +x-z
            ux = (ks[pygame.K_d] - ks[pygame.K_a]) - (ks[pygame.K_w] - ks[pygame.K_s])
            uz = -(ks[pygame.K_d] - ks[pygame.K_a]) - (ks[pygame.K_w] - ks[pygame.K_s])
            e.cat.keys = (ux, uz, bool(pygame.key.get_mods() & pygame.KMOD_SHIFT))
        for _ in range(self.speeds[self.speed_i]):
            e.step()
            R = e.robot
            cx, cy = self.P(R.x, R.z)
            rx, ry = math.sqrt(2) * ROBOT["r"] * 0.85 * self.k, ROBOT["r"] * 0.85 * self.k
            pygame.draw.ellipse(self.trail, (255, 255, 255, 22), pygame.Rect(cx - rx, cy - ry, 2 * rx, 2 * ry))
            if e.done:
                break
        if e.failure and not self.saved and not self.replay_spec:
            self.saved = True
            sid = core.save_failure(e, source="manual", prompt=getattr(self, "prompt_used", ""))
            self.failures = core.load_failures()
            self.say(f"saved failure {sid}")

    def run(self):
        pygame.key.set_repeat(300, 40)
        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit()
                    return
                if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                    self.on_click(ev.pos)
                elif ev.type == pygame.MOUSEBUTTONUP:
                    self.drag = None
                elif ev.type == pygame.MOUSEMOTION and ev.buttons[0]:
                    self.on_drag(ev.pos)
                elif ev.type == pygame.TEXTINPUT and self.typing:
                    self.prompt += ev.text
                elif ev.type == pygame.KEYDOWN:
                    self.on_key(ev)
            self.tick()
            self.draw_world()
            self.sidebar()
            pygame.display.flip()
            self.clock.tick(30)


if __name__ == "__main__":
    Game().run()
