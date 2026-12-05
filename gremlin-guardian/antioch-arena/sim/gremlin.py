"""Gremlin arena: an SO-101 does pick-and-place while remote players attack it mid-run.

Grasp is a "magnet" (cube snaps to the gripper within 2.5 cm); labelled as mocked in the README.
"""

import antioch

PORT = 56321  # reuses the starter's already-declared tunnel port


@antioch.scenario(tags=["gremlin"], config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def gremlin_arena(run: antioch.ScenarioRun, max_seconds: float = antioch.param(900.0, ge=10, le=3600)) -> None:
    import json
    import random
    import socket
    import threading
    import time
    from collections import deque

    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    from isaacsim.core.utils.viewports import set_camera_view
    from pxr import Usd, UsdLux, UsdPhysics

    log = antioch.Logger("gremlin")
    world = antioch.world()
    stage = antioch.stage()
    world.scene.add_ground_plane()
    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(1500)
    antioch.load_asset("robots/so101-follower", prim_path="/World/so101", version="v2")
    cube = world.scene.add(
        DynamicCuboid(prim_path="/World/cube", name="cube", position=np.array([0.22, 0.08, 0.015]),
                      size=0.03, mass=0.03, color=np.array([0.9, 0.3, 0.1]))
    )
    goal = world.scene.add(
        VisualCuboid(prim_path="/World/goal", name="goal", position=np.array([0.2, -0.12, 0.001]),
                     scale=np.array([0.07, 0.07, 0.002]), color=np.array([0.1, 0.7, 0.3]))
    )
    world.reset()
    set_camera_view(eye=[0.65, -0.55, 0.5], target=[0.18, 0, 0.05])

    prims = list(Usd.PrimRange(stage.GetPrimAtPath("/World/so101")))
    root = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)][0]
    link_paths = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    robot = Articulation(root)
    links = XformPrim(link_paths)
    ee_index = list(robot.link_names).index("gripper_frame_link")
    jac_index = ee_index - 1  # fixed base: the Jacobian excludes the root link
    lower, upper = (a.numpy()[0] for a in robot.get_dof_limits())
    base_gains = robot.get_dof_gains()
    q_home = robot.get_dof_positions().numpy()[0].copy()
    q_target = q_home.copy()
    GRIP_OPEN, GRIP_CLOSED = 1.0, 0.05

    class Link:
        """One TCP client (the laptop game server): attacks in, JSON events out."""

        def __init__(self):
            self.sock = socket.socket()
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.sock.bind(("0.0.0.0", PORT))
            self.sock.listen(1)
            self.sock.settimeout(0.2)
            self.conn = None
            self.inbox = deque(maxlen=64)
            self.lock = threading.Lock()
            self.stop = threading.Event()
            threading.Thread(target=self.serve, daemon=True).start()

        def serve(self):
            while not self.stop.is_set():
                try:
                    conn, _ = self.sock.accept()
                except (TimeoutError, OSError):
                    continue
                conn.settimeout(0.2)
                self.conn = conn
                log.info("game server connected")
                buffer = b""
                while not self.stop.is_set():
                    try:
                        chunk = conn.recv(4096)
                    except TimeoutError:
                        continue
                    except OSError:
                        break
                    if not chunk:
                        break
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        try:
                            self.inbox.append(json.loads(line))
                        except ValueError:
                            pass
                self.conn = None

        def send(self, message):
            conn = self.conn
            if conn is None:
                return
            try:
                with self.lock:
                    conn.sendall((json.dumps(message) + "\n").encode())
            except OSError:
                self.conn = None

    rng = random.Random(3)
    state = {"phase": "APPROACH", "holding": False, "episode": 0, "ep_start": 0.0,
             "attacks": [], "weak_until": 0.0, "lag_until": 0.0, "dark_until": 0.0}
    stats = {"episodes": 0, "successes": 0, "failures": 0, "attacks": 0}

    def ee_position():
        return links.get_world_poses()[0].numpy()[ee_index]

    def new_episode(now):
        state.update(phase="APPROACH", holding=False, attacks=[], ep_start=now)
        state["episode"] += 1
        robot.set_dof_positions([q_home])
        robot.set_dof_velocities([np.zeros_like(q_home)])
        q_target[:] = q_home
        cube.set_world_pose(np.array([rng.uniform(0.17, 0.25), rng.uniform(0.04, 0.13), 0.015]))
        cube.set_linear_velocity(np.zeros(3))
        cube.set_angular_velocity(np.zeros(3))
        goal.set_world_pose(np.array([rng.uniform(0.17, 0.24), rng.uniform(-0.14, -0.06), 0.001]))

    def finish(now, success, reason):
        stats["episodes"] += 1
        stats["successes" if success else "failures"] += 1
        breaker = state["attacks"][-1] if (not success and state["attacks"]) else None
        link.send({"type": "episode", "episode": state["episode"], "success": success, "reason": reason,
                   "duration": round(now - state["ep_start"], 2), "attacks": state["attacks"], "breaker": breaker})
        log.info(f"episode {state['episode']} {'SUCCESS' if success else 'FAIL'} ({reason})")
        new_episode(now)

    def apply_attack(attack, now):
        kind = attack.get("type")
        record = {"type": kind, "player": str(attack.get("player", "?"))[:24], "phase": state["phase"],
                  "t": round(now - state["ep_start"], 2)}
        if kind == "drag":
            x, y = (float(np.clip(c, -0.5, 0.5)) for c in attack.get("pos", [0.2, 0])[:2])
            state["holding"] = False
            cube.set_world_pose(np.array([x, y, 0.04]))
            cube.set_linear_velocity(np.zeros(3))
            if not attack.get("start"):
                return
            kind = record["type"] = "grab"
        elif kind == "fling":
            vx, vy = (float(np.clip(c, -2.5, 2.5)) for c in attack.get("vel", [0, 0])[:2])
            state["holding"] = False
            cube.set_linear_velocity(np.array([vx, vy, 0.25]))
        elif kind == "push":
            angle = rng.uniform(0, 2 * np.pi)
            speed = 1.8 * float(np.clip(attack.get("strength", 0.6), 0.1, 1.5))
            state["holding"] = False
            cube.set_linear_velocity(np.array([np.cos(angle) * speed, np.sin(angle) * speed, 0.4]))
        elif kind == "slip":
            if not state["holding"]:
                record["fizzled"] = True
            state["holding"] = False
        elif kind == "weak":
            state["weak_until"] = now + 3.0
            robot.set_dof_gains(base_gains[0].numpy() * 0.08, base_gains[1].numpy())
        elif kind == "lag":
            state["lag_until"] = now + 1.0
        elif kind == "dark":
            state["dark_until"] = now + 4.0
            light.GetIntensityAttr().Set(60)
        elif kind == "move_goal":
            goal.set_world_pose(np.array([rng.uniform(0.15, 0.26), rng.uniform(-0.16, -0.04), 0.001]))
        else:
            return
        stats["attacks"] += 1
        state["attacks"].append(record)
        link.send({**record, "kind": kind, "type": "attack"})

    def target_for_phase(cube_pos, goal_pos):
        phase = state["phase"]
        if phase == "APPROACH":
            return cube_pos + [0, 0, 0.07], GRIP_OPEN
        if phase == "DESCEND":
            return cube_pos + [0, 0, 0.005], GRIP_OPEN
        if phase in ("LIFT", "TRANSPORT"):
            return (cube_pos if phase == "LIFT" else goal_pos) * [1, 1, 0] + [0, 0, 0.09], GRIP_CLOSED
        if phase == "PLACE":
            return goal_pos * [1, 1, 0] + [0, 0, 0.03], GRIP_CLOSED
        return goal_pos * [1, 1, 0] + [0, 0, 0.09], GRIP_OPEN

    link = Link()
    start = time.monotonic()
    new_episode(0.0)
    tick = 0
    release_at = 0.0
    try:
        while time.monotonic() - start < max_seconds:
            tick_start = time.monotonic()
            run.raise_if_cancelled()
            now = tick / 60
            while link.inbox:
                apply_attack(link.inbox.popleft(), now)
            if state["weak_until"] and now > state["weak_until"]:
                state["weak_until"] = 0.0
                robot.set_dof_gains(base_gains[0].numpy(), base_gains[1].numpy())
            if state["dark_until"] and now > state["dark_until"]:
                state["dark_until"] = 0.0
                light.GetIntensityAttr().Set(1500)

            ee = ee_position()
            cube_pos = cube.get_world_pose()[0].numpy() if hasattr(cube.get_world_pose()[0], "numpy") else np.asarray(cube.get_world_pose()[0])
            goal_pos = np.asarray(goal.get_world_pose()[0])
            phase = state["phase"]

            if state["holding"]:
                cube.set_world_pose(ee + np.array([0, 0, -0.012]))
                cube.set_linear_velocity(np.zeros(3))
                cube_pos = ee + np.array([0, 0, -0.012])
            elif phase in ("LIFT", "TRANSPORT", "PLACE"):
                state["phase"] = "APPROACH"  # lost the cube: recover by re-approaching

            target, grip = target_for_phase(cube_pos, goal_pos)
            error = target - ee
            distance = float(np.linalg.norm(error))
            phase = state["phase"]
            if phase == "APPROACH" and distance < 0.015:
                state["phase"] = "DESCEND"
            elif phase == "DESCEND" and np.linalg.norm(ee - cube_pos) < 0.025:
                state["holding"] = True
                state["phase"] = "LIFT"
            elif phase == "LIFT" and distance < 0.02:
                state["phase"] = "TRANSPORT"
            elif phase == "TRANSPORT" and distance < 0.015:
                state["phase"] = "PLACE"
            elif phase == "PLACE" and distance < 0.012:
                state["holding"] = False
                state["phase"] = "RELEASE"
                release_at = now
            elif phase == "RELEASE" and now - release_at > 0.8:
                on_goal = np.linalg.norm((cube_pos - goal_pos)[:2]) < 0.045 and cube_pos[2] < 0.03
                finish(now, bool(on_goal), "placed on goal" if on_goal else "missed the goal")
            if cube_pos[2] < -0.05 or np.linalg.norm(cube_pos[:2]) > 0.40:
                finish(now, False, "cube knocked out of reach")
            elif now - state["ep_start"] > 25:
                finish(now, False, "ran out of time")

            if now >= state["lag_until"]:
                jac = robot.get_jacobian_matrices().numpy()[0, jac_index, :3, :4]
                step = error * min(1.0, 0.003 / max(distance, 1e-6))
                dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.0004 * np.eye(3), step)
                q_target[:4] = np.clip(q_target[:4] + dq, lower[:4], upper[:4])
                q_target[5] = grip
                robot.set_dof_position_targets([q_target])
            world.step(render=True)
            tick += 1

            if tick % 4 == 0:
                link.send({
                    "type": "state", "t": round(now, 2), "episode": state["episode"], "phase": state["phase"],
                    "holding": state["holding"], "links": links.get_world_poses()[0].numpy().round(4).tolist(),
                    "cube": np.round(cube_pos, 4).tolist(), "goal": np.round(goal_pos, 4).tolist(),
                    "weak": bool(state["weak_until"]), "lag": now < state["lag_until"],
                    "dark": bool(state["dark_until"]), "stats": stats,
                })
            time.sleep(max(0, 1 / 60 - (time.monotonic() - tick_start)))
    finally:
        link.stop.set()
        run.add_results(stats)
    run.check("ran episodes", stats["episodes"] > 0)
