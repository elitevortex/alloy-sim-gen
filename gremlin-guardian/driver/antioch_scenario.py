"""Gremlin & Guardian: Driver, as Antioch scenario cases.

One case per saved break or rescue. Each case reruns the episode exactly as the game recorded it: the same
highway-env physics, seed, attacks at the same sim steps, and the same policy weights. Isaac Sim holds every
car and cone as a USD prim, posed from the sim state each step (kinematic: highway-env is the physics).

Mode "policy": the policy drives alone under the recorded attacks. A break is a failing test until a
better policy survives it. Mode "recorded": the recorded action log drives, guardian decisions included.
"""

import json
from pathlib import Path
from typing import Literal

import antioch

HERE = Path(__file__).parent
_SPEC = json.loads((HERE / "antioch_cases" / "cases.json").read_text()) if (HERE / "antioch_cases" / "cases.json").exists() else {"cases": []}
CASE_IDS = [c["id"] for c in _SPEC["cases"]] or ["none"]
CaseId = Literal[tuple(CASE_IDS)]  # type: ignore[valid-type]

logger = antioch.Logger("driver")
CAR = (4.6, 1.9, 1.3)  # length, width, height in metres
ROLE_RGB = {"ego": (0.29, 0.64, 1.0), "gremlin": (1.0, 0.35, 0.16), "traffic": (0.62, 0.62, 0.6)}


@antioch.scenario(
    tags=["driver", "gremlin"],
    cases=[antioch.case({"case": c["id"], "mode": m}, id=f"{c['id']}-{m}", tags=[c["kind"]])
           for c in _SPEC["cases"] for m in c["modes"]],
    config=antioch.SimulationConfig(physics_dt=1 / 20, render_dt=1 / 20),
    capture=False,
)
def driver_replay(run: antioch.ScenarioRun, case: CaseId = CASE_IDS[0],
                  mode: Literal["policy", "recorded"] = "policy", video: bool = True) -> None:
    import gzip
    import sys

    import numpy as np
    import rerun as rr
    from isaacsim.core.api.objects import VisualCone, VisualCuboid
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import UsdLux

    deps = Path("/tmp/driver_deps")  # the stock image has no highway-env: install it beside the run, after Isaac's own packages
    sys.path.insert(0, str(HERE))
    sys.path.append(str(deps))
    try:
        import highway_env  # noqa: F401
        import imageio_ffmpeg  # noqa: F401
    except ImportError:
        import importlib
        import subprocess

        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(deps),
                        "highway-env==1.12.2", "imageio", "imageio-ffmpeg"], check=True)
        importlib.invalidate_caches()
    for name in ("common", "gremlins"):  # the image ships an unrelated package named common
        sys.modules.pop(name, None)
    from antioch_core import episode, load_spec

    spec = load_spec()
    c = next(x for x in spec["cases"] if x["id"] == case)
    if mode not in c["modes"]:
        run.skip(f"{case} has no {mode} replay")

    world, stage = antioch.world(), antioch.stage()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(90)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(260)
    lane_w, lanes = 4.0, 3
    road_y = -(lanes - 1) * lane_w / 2  # highway-env y points right of travel; Isaac y points left
    world.scene.add(VisualCuboid(prim_path="/World/road", name="road", position=np.array([1000.0, road_y, -0.05]),
                                 scale=np.array([2400.0, lanes * lane_w + 3.0, 0.1]), color=np.array([0.23, 0.23, 0.24])))
    for k in range(lanes + 1):
        y = -(k * lane_w - lane_w / 2)
        world.scene.add(VisualCuboid(prim_path=f"/World/line_{k}", name=f"line_{k}", position=np.array([1000.0, y, 0.005]),
                                     scale=np.array([2400.0, 0.15, 0.01]), color=np.array([0.93, 0.92, 0.88])))
    prims: dict[int, tuple] = {}
    cones: list = []

    def car_prim(v):
        if v["id"] not in prims:
            rgb = np.array(ROLE_RGB[v["role"]])
            body = world.scene.add(VisualCuboid(prim_path=f"/World/cars/car_{v['id']}/body", name=f"body_{v['id']}",
                                                scale=np.array(CAR[:2] + (0.7,)), color=rgb))
            cab = world.scene.add(VisualCuboid(prim_path=f"/World/cars/car_{v['id']}/cab", name=f"cab_{v['id']}",
                                               scale=np.array([2.3, 1.6, 0.55]), color=np.array([0.1, 0.12, 0.14])))
            prims[v["id"]] = (body, cab, v["role"])
        return prims[v["id"]]

    world.reset()
    out = Path("outputs/driver") / f"{case}-{mode}"
    out.mkdir(parents=True, exist_ok=True)
    writer = None
    if video:
        import imageio

        for _ in range(30):  # warm up the renderer
            world.step(render=True)
            antioch.capture_viewport()
        writer = imageio.get_writer(out / "replay.mp4", fps=20, macro_block_size=None)
    rows, last, shot = [], None, None
    for state in episode(spec, c, mode):
        run.raise_if_cancelled()
        centers, quats, colors, labels = [], [], [], []
        for v in state["vehicles"]:
            body, cab, _ = car_prim(v)
            yaw = -v["heading"]
            q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])  # wxyz about +z
            pos = np.array([v["x"], -v["y"], 0.45])
            fwd = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            body.set_world_pose(position=pos, orientation=q)
            cab.set_world_pose(position=pos + np.array([0, 0, 0.6]) - 0.25 * fwd, orientation=q)
            centers.append([v["x"], -v["y"], CAR[2] / 2])
            quats.append([0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)])  # xyzw for Rerun
            colors.append([int(255 * x) for x in ROLE_RGB[v["role"]]])
            labels.append(v["role"] if v["role"] != "traffic" else "")
        while len(cones) < len(state["cones"]):
            i = len(cones)
            cones.append(world.scene.add(VisualCone(prim_path=f"/World/cones/cone_{i}", name=f"cone_{i}", radius=0.3,
                                                    height=0.8, color=np.array([1.0, 0.42, 0.1]))))
        for prim, (x, y) in zip(cones, state["cones"]):
            prim.set_world_pose(position=np.array([x, -y, 0.4]))
        ego = next(v for v in state["vehicles"] if v["role"] == "ego")
        set_camera_view(eye=[ego["x"] - 16, -ego["y"] * 0.6 + road_y * 0.4, 7.0], target=[ego["x"] + 20, road_y * 0.4, 0.5])
        world.step(render=True)
        if writer is not None:
            frame = antioch.capture_viewport()
            if frame is not None and np.asarray(frame).ndim == 3 and np.asarray(frame).size:
                shot = np.ascontiguousarray(np.asarray(frame)[..., :3].astype("uint8"))
            if shot is not None:
                writer.append_data(shot)

        rr.log("world/vehicles", rr.Boxes3D(centers=centers, half_sizes=[[CAR[0] / 2, CAR[1] / 2, CAR[2] / 2]] * len(centers),
                                             quaternions=quats, colors=colors, labels=labels))
        if state["cones"]:
            rr.log("world/cones", rr.Points3D([[x, -y, 0.4] for x, y in state["cones"]], radii=0.35, colors=[255, 107, 26]))
        logger.scalar("ego/speed_kmh", ego["speed"] * 3.6)
        logger.scalar("ego/lane", state["lane"])
        logger.value("decision", {"guardian": float(state["actor"] == "GUARDIAN")})
        rows.append(state)
        last = state

    crashed, end_t = last["crashed"], last["t"]
    if writer is not None:
        writer.close()
        if shot is not None:
            run.add_artifact(out / "replay.mp4", description="Isaac Sim viewport, one frame per 0.05 s sim step")
    with gzip.open(out / "states.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    run.add_artifact(out / "states.jsonl.gz", description="Every vehicle and cone pose, ego action and actor, per 0.05 s step")
    run.add_results({"crashed": crashed, "end_s": end_t, "steps": last["step"], "kind": c["kind"], "mode": mode,
                     "seed": c["seed"], "attacks": len(c["attacks"]), "policy": spec["policy"]["name"],
                     "guardian_steps": sum(r["actor"] == "GUARDIAN" for r in rows)})
    expected = c["expected"].get(mode)
    if expected is not None:
        run.check("replay matches the live game", crashed == expected["crashed"],
                  detail=f"crashed={crashed} at {end_t:.2f} s, live game recorded crashed={expected['crashed']}")
    run.check("ego survives the run", not crashed, detail=f"crashed at {end_t:.2f} s" if crashed else f"survived {end_t:.1f} s")
