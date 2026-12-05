"""Live mirror of the Gremlin & Guardian driving game in Isaac Sim on Antioch.

The game server (app.py) stays the single source of truth. This script reads its 20 Hz pose stream over the
game's own WebSocket and poses one USD prim per car and cone. Watch it in Antioch Mission Control next to the game.

usage, from the repo root:  uv run antioch service exec --stream -- python driver/antioch_live.py wss://<game host>/ws
"""

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]  # driver/common.py must not shadow Antioch's common package

import antioch  # noqa: E402

CAR = (4.6, 1.9, 0.7)
ROLE_RGB = [(0.24, 0.6, 1.0), (0.62, 0.62, 0.6), (1.0, 0.3, 0.1)]  # ego, traffic, gremlin


def main(url: str) -> None:
    deps = Path("/tmp/driver_deps")
    sys.path.append(str(deps))
    try:
        import websocket
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(deps), "websocket-client"], check=True)
        import importlib

        importlib.invalidate_caches()
        import websocket

    antioch.start_simulation(antioch.SimulationConfig(physics_dt=1 / 20, render_dt=1 / 20, stream=True, keyboard_navigation=False))
    import numpy as np
    from isaacsim.core.api.objects import VisualCone, VisualCuboid
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import UsdLux

    world, stage = antioch.world(), antioch.stage()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(90)
    UsdLux.DistantLight.Define(stage, "/World/Sun").CreateIntensityAttr(260)
    lane_w, lanes = 4.0, 3
    road_y = -(lanes - 1) * lane_w / 2  # highway-env y points right of travel; Isaac y points left
    road = world.scene.add(VisualCuboid(prim_path="/World/road", name="road", scale=np.array([1200.0, lanes * lane_w + 3.0, 0.1]),
                                        color=np.array([0.23, 0.23, 0.24])))
    lines = [world.scene.add(VisualCuboid(prim_path=f"/World/line_{k}", name=f"line_{k}", scale=np.array([1200.0, 0.15, 0.01]),
                                          color=np.array([0.93, 0.92, 0.88]))) for k in range(lanes + 1)]
    world.reset()
    cars: dict[tuple, tuple] = {}
    cones: list = []
    episode, far = None, np.array([0.0, 0.0, -50.0])

    def car_prim(key, role):
        if key not in cars:
            n = len(cars)
            body = world.scene.add(VisualCuboid(prim_path=f"/World/cars/car_{n}/body", name=f"body_{n}", scale=np.array(CAR),
                                                color=np.array(ROLE_RGB[min(role, 2)])))
            cab = world.scene.add(VisualCuboid(prim_path=f"/World/cars/car_{n}/cab", name=f"cab_{n}", scale=np.array([2.3, 1.6, 0.55]),
                                               color=np.array([0.1, 0.12, 0.14])))
            cars[key] = (body, cab)
        return cars[key]

    import io

    from PIL import Image

    def connect():  # the game server can restart: keep trying, never exit
        while True:
            try:
                return websocket.create_connection(url, timeout=10)
            except Exception:
                time.sleep(1)

    ws = connect()
    ws.settimeout(0.001)
    out = connect()  # the Isaac picture goes back to the game page on its own socket
    frame, tick, sent, empty, mark = None, 0, 0, 0, time.monotonic()
    print("mirror: connected, loop starts", flush=True)
    while antioch.application().is_running():
        try:
            while True:  # drain the socket: only the newest frame matters
                m = json.loads(ws.recv())
                if m.get("type") == "frame":
                    frame = m
        except websocket.WebSocketTimeoutException:
            pass
        except (websocket.WebSocketConnectionClosedException, OSError):
            ws = connect()
            ws.settimeout(0.001)
        if frame is not None:
            if frame["episode"] != episode:  # a new run: park every prim, they are reused by (id, role)
                episode = frame["episode"]
                for body, cab in cars.values():
                    body.set_world_pose(position=far)
                    cab.set_world_pose(position=far)
                for c in cones:
                    c.set_world_pose(position=far)
            seen = set()
            for cid, x, y, heading, role, _crashed, _speed in frame["cars"]:
                body, cab = car_prim((cid, role), role)
                seen.add((cid, role))
                yaw = -heading
                q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
                pos = np.array([x, -y, 0.45])
                body.set_world_pose(position=pos, orientation=q)
                cab.set_world_pose(position=pos + np.array([-0.25 * np.cos(yaw), -0.25 * np.sin(yaw), 0.6]), orientation=q)
                if role == 0:
                    road.set_world_pose(position=np.array([x + 300, road_y, -0.05]))
                    for k, line in enumerate(lines):
                        line.set_world_pose(position=np.array([x + 300, -(k * lane_w - lane_w / 2), 0.005]))
                    set_camera_view(eye=[x - 16, -y * 0.6 + road_y * 0.4, 7.0], target=[x + 20, road_y * 0.4, 0.5])
            for key, (body, cab) in cars.items():
                if key not in seen:
                    body.set_world_pose(position=far)
                    cab.set_world_pose(position=far)
            while len(cones) < len(frame["cones"]):
                i = len(cones)
                cones.append(world.scene.add(VisualCone(prim_path=f"/World/cones/cone_{i}", name=f"cone_{i}", radius=0.3, height=0.8,
                                                        color=np.array([1.0, 0.42, 0.1]))))
            for i, c in enumerate(cones):
                c.set_world_pose(position=np.array([frame["cones"][i][0], -frame["cones"][i][1], 0.4]) if i < len(frame["cones"]) else far)
        tick += 1
        if time.monotonic() - mark > 10:
            print(f"mirror: {tick} loops, {sent} pictures sent, {empty} empty captures, frame {'yes' if frame else 'no'}", flush=True)
            mark = time.monotonic()
        if True:  # the capture renders the frame itself, so no separate render step is needed
            try:
                shot = antioch.capture_viewport()
                if shot is not None and np.asarray(shot).ndim == 3 and np.asarray(shot).size:
                    buf = io.BytesIO()
                    Image.fromarray(np.asarray(shot)[..., :3].astype("uint8")).resize((512, 288)).save(buf, "JPEG", quality=66)
                    out.send_binary(buf.getvalue())
                    sent += 1
                else:  # no picture yet: step the app once so the renderer makes one
                    empty += 1
                    world.step(render=True)
            except (websocket.WebSocketException, OSError):
                out = connect()
            except Exception as e:  # a failed capture must not stop the mirror
                if tick % 200 == 0:
                    print("capture failed:", repr(e), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
