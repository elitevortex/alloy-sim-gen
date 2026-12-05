"""RoomBreaker CI on Antioch: replay every saved robot-vacuum failure in Isaac Sim against each policy.

Each fair failure from the game (roomba/scenarios/*.json, verdict ROBOT_FAILURE) becomes one case per policy. The room
is rebuilt in USD from the same scene spec (furniture as boxes/cylinders with material colours, mirror and glass
panes), the cat is replayed open-loop from the recorded trajectory, and the vacuum runs the same Python core
(roomba/core.py: lidar model, planner, judge) in closed loop. Check: the policy no longer fails.

Mocked / simplified (also in roomba/README.md): the lidar is the core's geometric 2D model, not Isaac's RTX lidar;
Isaac renders the scene and records video; furniture is primitive geometry, not the Kenney meshes; collisions are
geometric, not PhysX contacts.
"""

import json
import math
import sys
from pathlib import Path
from typing import Literal

import antioch

ROOT = Path(__file__).resolve().parents[1]
ROOMBA = ROOT / "roomba"
if str(ROOMBA) not in sys.path:
    sys.path.insert(0, str(ROOMBA))
SCEN_DIR = ROOMBA / "scenarios"
logger = antioch.Logger("roombreaker")
MAT_COLOR = {
    "soft": (0.75, 0.2, 0.2),
    "wood": (0.78, 0.6, 0.38),
    "matte": (0.85, 0.85, 0.82),
    "black": (0.04, 0.04, 0.05),
    "mirror": (0.9, 0.95, 1.0),
    "glass": (0.7, 0.9, 0.95),
    "floor": (0.5, 0.4, 0.3),
}


def _suite_ids():
    ids = []
    for f in sorted(SCEN_DIR.glob("*.json")):
        try:
            s = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if (s.get("verdict") or {}).get("verdict") == "ROBOT_FAILURE":
            ids.append(s["id"])
    return ids or ["none"]


CASES = [
    antioch.case(
        grid={"scenario_id": _suite_ids(), "policy": ["v1-baseline", "v2-patched", "trained"]},
        id="{scenario_id}-{policy}",
    )
]


def _load_core():
    """Load roomba/core.py by path (robust to whatever sys.path the runner uses); explain if it was not synced."""
    import importlib.util
    import os

    if "roomba_core" in sys.modules:
        return sys.modules["roomba_core"]
    cands = [ROOMBA / "core.py", Path(os.environ.get("ANTIOCH_PROJECT_DIR", "/workspace/project")) / "roomba" / "core.py"]
    for c in cands:
        if c.exists():
            spec = importlib.util.spec_from_file_location("roomba_core", c)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["roomba_core"] = mod
            spec.loader.exec_module(mod)
            return mod
    proj = Path(os.environ.get("ANTIOCH_PROJECT_DIR", "/workspace/project"))
    listing = sorted(p.name for p in proj.iterdir()) if proj.exists() else "missing"
    raise FileNotFoundError(f"roomba/core.py not synced; tried {cands}; {proj} has {listing}; __file__={__file__}")


def _iso(x, z, y=0.0):
    """Game (x, z, height) -> Isaac (X, Y, Z-up)."""
    return (float(x), float(-z), float(y))


@antioch.scenario(
    tags=["roomba"],
    cases=CASES,
    config=antioch.SimulationConfig(
        physics_dt=1 / 30,
        render_dt=1 / 30,
        renderer_quality="balanced",
        extensions=["isaacsim.sensors.experimental.rtx"],
        timeout_s=900,
    ),
)
def replay_vacuum_failure(
    run: antioch.ScenarioRun,
    scenario_id: str = "none",
    policy: Literal["v1-baseline", "v2-patched", "trained"] = "v1-baseline",
) -> None:
    """Replay one RoomBreaker failure in Isaac Sim; pass if this policy avoids it."""
    core = _load_core()

    if scenario_id == "none":
        run.skip("no failures in roomba/scenarios yet")
    spec = json.loads((SCEN_DIR / f"{scenario_id}.json").read_text())
    pols = dict(core.POLICIES)
    pf = ROOMBA / "policies.json"
    if pf.exists():
        pols.update(json.loads(pf.read_text()))
    if policy not in pols:
        run.skip(f"policy {policy} not trained yet")
    scene = spec["scene"]
    env = core.Env(scene, policy, spec["frames"] if scene.get("cat") else None, pols[policy])
    env.duration = min(env.duration, spec["verdict"].get("t", spec["frames"][-1][0]) + 6)

    stage, world = antioch.stage(), antioch.world()
    robot_prim, cat_prim = _build(stage, scene, env.prims)
    W, D = scene["room"]["w"], scene["room"]["d"]
    print("[roombreaker] scene built; creating isaac camera", flush=True)
    try:  # Isaac's own render of the room from the game's isometric angle (RTX camera, created before play)
        iso_cam = _iso_camera(W, D)
        cam_err = ""
    except Exception as e:  # noqa: BLE001  keep the evaluation running even if the camera API differs
        iso_cam, cam_err = None, repr(e)
        print(f"[roombreaker] isaac camera unavailable: {e}")
    world.reset()
    import isaacsim.core.experimental.utils.app as app_utils
    from isaacsim.core.utils.viewports import set_camera_view

    app_utils.play(commit=True)
    set_camera_view(eye=[W + 2.5, -D - 2.5, 4.5], target=[W / 2, -D / 2, 0.0])
    # record_video is missing from older engine images (0.5.748); fall back to logged top-down frames only
    video = run.record_video(name="room.mp4", camera=None, size=(960, 540), fps=30) if hasattr(run, "record_video") else None
    stills, last_rgb, cam_stats = {}, None, {"empty": 0, "ok": 0, "warmup": 0}
    if iso_cam is not None:  # the first RTX frames arrive a few renders after play: wait with a bounded deadline
        _pose(robot_prim, env.robot.x, env.robot.z, env.robot.yaw)
        import time as _t

        t0 = _t.time()
        while True:  # deadline in wall time, not render count: the first RTX frame arrives asynchronously
            world.step(render=True)
            cam_stats["warmup"] += 1
            rgb = _rgb(iso_cam)
            if rgb is not None:
                stills["start"] = rgb
                break
            _t.sleep(0.05)
            if cam_stats["warmup"] % 100 == 0:
                print(f"[roombreaker] warm-up {cam_stats['warmup']} renders, {_t.time() - t0:.0f}s", flush=True)
            if _t.time() - t0 > 600:  # a fresh session compiles RTX shaders first (observed ~5 min); keep the camera
                print("[roombreaker] warm-up still waiting after 10 min; continuing, frames may arrive later", flush=True)
                break
        print(f"[roombreaker] isaac camera warm-up: {cam_stats['warmup']} renders, frame={'start' in stills}")
    print("[roombreaker] replay loop starting", flush=True)
    while not env.done:
        run.raise_if_cancelled()
        env.step()
        R = env.robot
        _pose(robot_prim, R.x, R.z, R.yaw)
        if env.cat:
            _pose(cat_prim, env.cat.x, env.cat.z, env.cat.yaw)
        world.step(render=True)
        if env.n % 3 == 0:
            logger.scalar("robot/speed", R.v)
            logger.scalar("robot/coverage", env.coverage())
        if env.n % 6 == 0:
            logger.image("room/topdown", _topdown(env, core))
            if iso_cam is not None:
                rgb = _rgb(iso_cam)
                cam_stats["ok" if rgb is not None else "empty"] += 1
                if rgb is not None:
                    logger.image("room/isaac", rgb)
                    last_rgb = rgb
                    stills.setdefault("start", rgb)
                    if env.failure and "failure" not in stills:
                        stills["failure"] = rgb
    if video:
        video.stop()
    if last_rgb is not None:
        stills["end"] = last_rgb
    for name, img in stills.items():
        pth = Path("outputs") / f"isaac_{name}_{scenario_id}_{policy}.png"
        pth.parent.mkdir(parents=True, exist_ok=True)
        _write_png(pth, img)
        run.add_artifact(str(pth), description=f"Isaac Sim RTX render of the room ({name})")
    v = env.verdict()
    run.add_results(
        {
            "scenario_id": scenario_id,
            "policy": policy,
            "original_failure": spec["verdict"].get("kind", ""),
            "found_by": spec.get("source", ""),
            "failed": env.failure is not None,
            "failure_kind": v.get("kind", ""),
            "root_cause": (v.get("root_cause") or {}).get("detail", ""),
            "coverage_pct": v["coverage"],
            "sim_seconds": round(env.t, 2),
            "isaac_frames": cam_stats["ok"],
            "isaac_empty_frames": cam_stats["empty"],
            "isaac_warmup_renders": cam_stats["warmup"],
            "isaac_camera_error": cam_err[:200],
        }
    )
    out = Path("outputs") / f"brain_{scenario_id}_{policy}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"frames": env.frames, "brain_log": env.brain.log, "verdict": v}, default=float)
    )
    run.add_artifact(str(out), description="Trajectory, lidar scans and verdict (training data)")
    run.check(
        "vacuum avoids the failure",
        env.failure is None,
        detail=f"{v.get('kind')}: {(v.get('root_cause') or {}).get('detail', '')}"
        if env.failure
        else f"coverage {v['coverage']}%",
    )


def _build(stage, scene, prims):
    """Room in USD: Kenney furniture meshes (from roomba/assets/kenney/meshes), primitive walls and hazards."""
    from pxr import Gf, UsdGeom, UsdLux

    core = _load_core()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdLux.DomeLight.Define(stage, "/World/Sky").CreateIntensityAttr(350)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(1400)
    sun.CreateAngleAttr(1.0)
    UsdGeom.Xformable(sun).AddRotateXYZOp().Set(Gf.Vec3f(-50, 20, 35))
    W, D = scene["room"]["w"], scene["room"]["d"]

    def cube(path, x, z, w, d, h0, h1, col, opacity=None):
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.0)
        g.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        if opacity is not None:
            g.CreateDisplayOpacityAttr([opacity])
        xf = UsdGeom.Xformable(g)
        xf.AddTranslateOp().Set(Gf.Vec3d(*_iso(x, z, (h0 + h1) / 2)))
        xf.AddScaleOp().Set(Gf.Vec3f(w, d, max(0.004, h1 - h0)))
        return g

    cube("/World/Floor", W / 2, D / 2, W, D, -0.02, 0.0, (0.78, 0.6, 0.42))
    for i, p in enumerate(prims):  # walls only (cut-away height like the game)
        if p["kind"] == "wall":
            cube(f"/World/Walls/w{i}", p["x"], p["z"], p["w"], p["d"], 0, 1.0, (0.93, 0.9, 0.84))
    mesh_dir = ROOMBA / "assets" / "kenney" / "meshes"
    hazard_col = {"cable": (0.05, 0.05, 0.05), "sock": (0.95, 0.95, 0.95), "mess": (0.4, 0.25, 0.12),
                  "lego": (0.9, 0.1, 0.1), "stairs": (0.08, 0.07, 0.06), "glass_door": (0.7, 0.9, 0.95)}
    for i, o in enumerate(scene["objects"]):
        c = core.CATALOG[o["kind"]]
        w, d, h = core.obj_dims(o)
        mf = mesh_dir / f"{c['sprite']}.json" if c["sprite"] else None
        if mf is not None and mf.exists():
            _furniture(stage, f"/World/Furniture/o{i}", json.loads(mf.read_text()), o, c, core)
        elif o["kind"] == "glass_door":
            cube(f"/World/Furniture/o{i}", o["x"], o["z"], w, d, 0, h, hazard_col["glass_door"], 0.25)
        elif c.get("drop"):
            cube(f"/World/Furniture/o{i}", o["x"], o["z"], w, d, -0.01, 0.002, hazard_col["stairs"])
        else:  # low hazards: true footprint, bright colours so they read on camera
            cube(f"/World/Furniture/o{i}", o["x"], o["z"], w, d, 0, max(h, 0.012), hazard_col.get(o["kind"], (0.7, 0.7, 0.7)))
    # vacuum: white body, grey bumper ring, dark lidar puck, blue heading LED
    robot = UsdGeom.Xform.Define(stage, "/World/Vacuum")
    for name, r, hh, z, col in (("bumper", 0.172, 0.05, 0.03, (0.25, 0.26, 0.3)), ("body", 0.165, 0.075, 0.045, (0.92, 0.93, 0.95)),
                                ("lidar", 0.05, 0.02, 0.09, (0.08, 0.08, 0.1))):
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/Vacuum/{name}")
        cyl.CreateRadiusAttr(r)
        cyl.CreateHeightAttr(hh)
        cyl.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        UsdGeom.Xformable(cyl).AddTranslateOp().Set(Gf.Vec3d(0.03 if name == "lidar" else 0, 0, z))
    led = UsdGeom.Sphere.Define(stage, "/World/Vacuum/led")
    led.CreateRadiusAttr(0.02)
    led.CreateDisplayColorAttr([Gf.Vec3f(0.2, 0.7, 1.0)])
    UsdGeom.Xformable(led).AddTranslateOp().Set(Gf.Vec3d(0.13, 0, 0.085))
    UsdGeom.Xformable(robot).AddTranslateOp()
    UsdGeom.Xformable(robot).AddRotateZOp()
    # cat: body, head, ears, tail (faces +X)
    cat = UsdGeom.Xform.Define(stage, "/World/Cat")
    orange, dark = (0.92, 0.55, 0.2), (0.75, 0.4, 0.12)
    body = UsdGeom.Capsule.Define(stage, "/World/Cat/body")
    body.CreateRadiusAttr(0.08)
    body.CreateHeightAttr(0.22)
    body.CreateAxisAttr("X")
    body.CreateDisplayColorAttr([Gf.Vec3f(*orange)])
    UsdGeom.Xformable(body).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.16))
    head = UsdGeom.Sphere.Define(stage, "/World/Cat/head")
    head.CreateRadiusAttr(0.075)
    head.CreateDisplayColorAttr([Gf.Vec3f(*orange)])
    UsdGeom.Xformable(head).AddTranslateOp().Set(Gf.Vec3d(0.2, 0, 0.24))
    for s in (-1, 1):
        ear = UsdGeom.Cone.Define(stage, f"/World/Cat/ear{'LR'[s > 0]}")
        ear.CreateRadiusAttr(0.025)
        ear.CreateHeightAttr(0.05)
        ear.CreateDisplayColorAttr([Gf.Vec3f(*dark)])
        UsdGeom.Xformable(ear).AddTranslateOp().Set(Gf.Vec3d(0.21, s * 0.04, 0.32))
    tail = UsdGeom.Capsule.Define(stage, "/World/Cat/tail")
    tail.CreateRadiusAttr(0.02)
    tail.CreateHeightAttr(0.2)
    tail.CreateAxisAttr("Z")
    tail.CreateDisplayColorAttr([Gf.Vec3f(*dark)])
    txf = UsdGeom.Xformable(tail)
    txf.AddTranslateOp().Set(Gf.Vec3d(-0.2, 0, 0.27))
    txf.AddRotateYOp().Set(-35.0)
    UsdGeom.Xformable(cat).AddTranslateOp().Set(Gf.Vec3d(0, 0, -5 if not scene.get("cat") else 0))
    UsdGeom.Xformable(cat).AddRotateZOp()
    return robot.GetPrim(), cat.GetPrim()


def _furniture(stage, path, mesh, o, c, core):
    """One Kenney model as USD meshes. Points are (x, z, h) in metres for rot 0; rot 1 turns it 90 deg."""
    from pxr import Gf, UsdGeom, Vt

    s = o.get("scale", 1.0) * c.get("scale", 1.0)
    rot = o.get("rot", 0) % 2
    tint = core.COLORS.get(o.get("color")) if o.get("color") else None
    main = max(range(len(mesh["parts"])), key=lambda k: len(mesh["parts"][k]["faces"]))  # recolour the dominant part
    xf = UsdGeom.Xform.Define(stage, path)
    UsdGeom.Xformable(xf).AddTranslateOp().Set(Gf.Vec3d(*_iso(o["x"], o["z"])))
    for k, part in enumerate(mesh["parts"]):
        pts = []
        for px, pz, ph in part["points"]:
            if rot:
                px, pz = -pz, px
            pts.append(Gf.Vec3f(px * s, -pz * s, ph * s))  # game (x, z, h) -> Isaac (X, -Y, Z)
        m = UsdGeom.Mesh.Define(stage, f"{path}/{part['mat']}_{k}")
        m.CreatePointsAttr(Vt.Vec3fArray(pts))
        m.CreateFaceVertexCountsAttr([3] * len(part["faces"]))
        # Isaac flips z -> -Y, which mirrors the model: reverse winding to keep normals outward
        m.CreateFaceVertexIndicesAttr([i for f in part["faces"] for i in (f[0], f[2], f[1])])
        col = part["color"]
        if tint and (k == main or o.get("color") == "black") and part["mat"] != "metal":
            col = [v / 255 for v in tint]
        m.CreateDisplayColorAttr([Gf.Vec3f(*col)])
        m.CreateDoubleSidedAttr(True)
        if c["mat"] == "mirror" and part["mat"] not in ("wood",):
            m.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.95, 1.0)])
        if c["mat"] == "glass" and "glass" in part["mat"].lower():
            m.CreateDisplayOpacityAttr([0.35])


def _topdown(env, core, px=60):
    """Top-down raster of the replay (floor, cleaned area, obstacles, lidar returns, robot, cat) for telemetry."""
    import numpy as np

    W, D = env.room["w"], env.room["d"]
    img = np.full((int(D * px), int(W * px), 3), (205, 170, 128), np.uint8)
    cov = np.kron(env.cov[: img.shape[0] // 3, : img.shape[1] // 3], np.ones((3, 3), bool))
    img[: cov.shape[0], : cov.shape[1]][cov] = (232, 214, 186)
    col = {"soft": (190, 50, 50), "wood": (150, 110, 70), "matte": (220, 220, 215), "black": (20, 20, 22),
           "mirror": (120, 200, 255), "glass": (150, 230, 240)}
    for p in env.prims:
        if p["kind"] == "wall":
            continue
        c = col.get(p["mat"], (160, 160, 160))
        if p["t"] == "box":
            x0, x1 = int((p["x"] - p["w"] / 2) * px), int((p["x"] + p["w"] / 2) * px)
            z0, z1 = int((p["z"] - p["d"] / 2) * px), int((p["z"] + p["d"] / 2) * px)
            img[max(0, z0):z1, max(0, x0):x1] = c
        else:
            r = max(1, int(p["r"] * px))
            cx, cz = int(p["x"] * px), int(p["z"] * px)
            img[max(0, cz - r):cz + r, max(0, cx - r):cx + r] = c

    def dot(x, z, r, c):
        cx, cz = int(x * px), int(z * px)
        img[max(0, cz - r):cz + r, max(0, cx - r):cx + r] = c

    if env.scan:
        dirs, dist, ph = env.scan
        for d, L, f in zip(dirs, dist, ph):
            if np.isfinite(L):
                dot(env.robot.x + d[0] * L, env.robot.z + d[1] * L, 1, (255, 40, 40) if f else (40, 220, 120))
    dot(env.robot.x, env.robot.z, int(0.17 * px), (60, 63, 70))
    dot(env.robot.x + np.cos(env.robot.yaw) * 0.12, env.robot.z + np.sin(env.robot.yaw) * 0.12, 3, (90, 220, 255))
    if env.cat:
        dot(env.cat.x, env.cat.z, int(0.12 * px), (240, 140, 40))
    return img


def _iso_camera(W, D):
    """RTX camera at the game's view (45 deg yaw, 45 deg pitch, from the +x,+z corner) aimed at the room centre."""
    import numpy as np
    from isaacsim.sensors.experimental.rtx import CameraSensor, RtxCamera

    tgt = np.array(_iso(W / 2, D / 2, 0.0))
    dist = (W + D) * 0.62
    # game viewer sits at +x,+z (Isaac +X,-Y), 45 deg above the floor
    eye = tgt + np.array([1.0, -1.0, 0.0]) / np.sqrt(2) * dist * np.cos(np.radians(45)) + [0, 0, dist * np.sin(np.radians(45))]
    cam = RtxCamera("/World/IsoCam", tick_rate=30.0)
    cam.camera.set_focal_lengths(0.024)
    cam.camera.set_apertures(horizontal_apertures=0.036, vertical_apertures=0.02025)  # 16:9
    cam.camera.set_clipping_ranges(0.05, 200.0)
    f = (tgt - eye) / np.linalg.norm(tgt - eye)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    rot = np.stack([r, u, -f], axis=1)  # USD camera looks down -Z with +Y up
    cam.set_world_poses(positions=[eye.tolist()], orientations=[_quat_wxyz(rot)])
    return CameraSensor(cam, resolution=(540, 960), annotators=["rgb"])


def _quat_wxyz(m):
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        q = math.sqrt(tr + 1.0) * 2
        return [0.25 * q, (m[2, 1] - m[1, 2]) / q, (m[0, 2] - m[2, 0]) / q, (m[1, 0] - m[0, 1]) / q]
    i = int(max(range(3), key=lambda k: m[k, k]))
    j, k = (i + 1) % 3, (i + 2) % 3
    q = math.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k]) * 2
    out = [0.0] * 4
    out[0] = (m[k, j] - m[j, k]) / q
    out[1 + i] = 0.25 * q
    out[1 + j] = (m[j, i] + m[i, j]) / q
    out[1 + k] = (m[k, i] + m[i, k]) / q
    return out


def _rgb(sensor):
    import numpy as np

    out = sensor.get_data("rgb")
    data = out[0] if isinstance(out, tuple) else out
    if data is None:
        return None
    arr = data.numpy() if hasattr(data, "numpy") else np.asarray(data)
    if arr.ndim == 2 and arr.size:  # flat buffer: reshape to the sensor resolution
        arr = arr.reshape(540, 960, -1)
    if arr.ndim != 3 or arr.shape[0] == 0 or not arr.any():
        return None
    return arr[..., :3].astype(np.uint8)


def _write_png(path, rgb):
    import struct
    import zlib

    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                          + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def _pose(prim, x, z, yaw):
    from pxr import Gf, UsdGeom

    ops = UsdGeom.Xformable(prim).GetOrderedXformOps()
    ops[0].Set(Gf.Vec3d(*_iso(x, z)))
    ops[1].Set(-math.degrees(yaw))
