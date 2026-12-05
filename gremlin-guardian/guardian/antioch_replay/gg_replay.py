"""Replay recorded Gremlin & Guardian episodes (MuJoCo ALOHA) in Isaac Sim on the SO-101 arena.

Mapped 1:1 (scaled): cube start, attack time, cube drop point, guardian takeover time, outcome.
Not mapped: robot joints. The SO-101 runs a scripted controller; its grasp is a magnet (mocked).
"""

import antioch


@antioch.scenario(tags=["gremlin", "replay"], capture=False,
                  config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def gg_replay(run: antioch.ScenarioRun, cases_file: str = "sim/gg_cases.json", every: int = 3) -> None:
    import json
    import tarfile
    from pathlib import Path

    import numpy as np
    from isaacsim.core.api.objects import DynamicCuboid, VisualCuboid
    from isaacsim.core.experimental.prims import Articulation, XformPrim
    from isaacsim.core.utils.viewports import set_camera_view
    from PIL import Image
    from pxr import Usd, UsdLux, UsdPhysics

    spec = json.loads(Path(cases_file).read_text())
    m = spec["mapping"]
    hz = m["aloha_hz"]

    def to_arena(xy):  # ALOHA table frame -> SO-101 arena frame
        return (np.array(xy) - m["aloha_origin"]) * m["scale"] + m["so101_origin"]

    world, stage = antioch.world(), antioch.stage()
    world.scene.add_ground_plane()
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(1500)
    antioch.load_asset("robots/so101-follower", prim_path="/World/so101", version="v2")
    cube = world.scene.add(DynamicCuboid(prim_path="/World/cube", name="cube", position=np.array([0.2, 0.1, 0.015]),
                                         size=0.03, mass=0.03, color=np.array([0.9, 0.15, 0.1])))
    goal_pos = np.array([0.2, -0.12, 0.001])
    world.scene.add(VisualCuboid(prim_path="/World/goal", name="goal", position=goal_pos,
                                 scale=np.array([0.07, 0.07, 0.002]), color=np.array([0.1, 0.7, 0.3])))
    drop_mark = world.scene.add(VisualCuboid(prim_path="/World/drop", name="drop", position=np.array([0.2, 0.0, 0.0005]),
                                             scale=np.array([0.04, 0.04, 0.001]), color=np.array([1.0, 0.6, 0.1])))
    world.reset()
    set_camera_view(eye=[0.62, -0.5, 0.48], target=[0.18, 0, 0.05])

    prims = list(Usd.PrimRange(stage.GetPrimAtPath("/World/so101")))
    root = [str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)][0]
    robot = Articulation(root)
    links = XformPrim([str(p.GetPath()) for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)])
    ee_index = list(robot.link_names).index("gripper_frame_link")
    lower, upper = (a.numpy()[0] for a in robot.get_dof_limits())
    q_home = robot.get_dof_positions().numpy()[0].copy()
    OPEN, CLOSED = 1.0, 0.05

    out = Path("outputs/gg_replay")
    out.mkdir(parents=True, exist_ok=True)
    for _ in range(90):  # warm up the renderer
        world.step(render=True)
        antioch.capture_viewport()

    results = {}
    for case in spec["cases"]:
        name = case["name"]
        frames_dir = out / name
        frames_dir.mkdir(exist_ok=True)
        start = np.append(to_arena(case["cube_start"]), 0.015)
        drop = np.append(to_arena(case["attack"]["drop"]), 0.04)
        t_attack, t_drop = case["attack"]["step"] / hz, case["attack"]["drop_step"] / hz
        t_guard = None if case["first_intervention"] is None else case["first_intervention"] / hz
        t_end = case["frames"] / hz

        robot.set_dof_positions([q_home])
        robot.set_dof_velocities([np.zeros_like(q_home)])
        q_target = q_home.copy()
        cube.set_world_pose(start)
        cube.set_linear_velocity(np.zeros(3))
        cube.set_angular_velocity(np.zeros(3))
        drop_mark.set_world_pose(np.array([drop[0], drop[1], 0.0005]))
        world.step(render=True)

        phase, holding, mode, belief = "APPROACH", False, "POLICY", start.copy()
        success, done_at, release_at, n, last = False, None, 0.0, 0, None
        rows = []
        for tick in range(int(t_end * 60) + 60):
            run.raise_if_cancelled()
            t = tick / 60
            ee = links.get_world_poses()[0].numpy()[ee_index]
            attacking = t_attack <= t < t_drop
            if attacking:  # the gremlin holds the cube at the recorded drop point
                holding = False
                cube.set_world_pose(drop)
                cube.set_linear_velocity(np.zeros(3))
            if t_guard is not None and mode == "POLICY" and t >= t_guard:
                mode, phase, holding = "GUARDIAN", "APPROACH", False
            if holding:
                cube.set_world_pose(ee + np.array([0, 0, -0.012]))
                cube.set_linear_velocity(np.zeros(3))
            cube_pos = np.asarray(cube.get_world_pose()[0].numpy() if hasattr(cube.get_world_pose()[0], "numpy")
                                  else cube.get_world_pose()[0])
            # The policy is open loop after the attack (like an ACT action chunk): it keeps its old belief.
            if mode == "GUARDIAN" or t < t_attack:
                belief = cube_pos.copy()
            flat = np.array([1, 1, 0])
            target, grip = {
                "APPROACH": (belief + [0, 0, 0.07], OPEN), "DESCEND": (belief + [0, 0, 0.005], OPEN),
                "LIFT": (belief * flat + [0, 0, 0.09], CLOSED), "TRANSPORT": (goal_pos * flat + [0, 0, 0.09], CLOSED),
                "PLACE": (goal_pos * flat + [0, 0, 0.03], CLOSED), "RELEASE": (goal_pos * flat + [0, 0, 0.09], OPEN),
                "DONE": (goal_pos * flat + [0, 0, 0.09], OPEN),
            }[phase]
            error = target - ee
            dist = float(np.linalg.norm(error))
            if phase == "APPROACH" and dist < 0.015:
                phase = "DESCEND"
            elif phase == "DESCEND" and (np.linalg.norm(ee - cube_pos) < 0.03 or dist < 0.012):
                holding = bool(np.linalg.norm(ee - cube_pos) < 0.03)  # magnet grasp (mocked contact)
                phase = "LIFT"
            elif phase == "LIFT" and dist < 0.02:
                phase = "TRANSPORT"
            elif phase == "TRANSPORT" and dist < 0.015:
                phase = "PLACE"
            elif phase == "PLACE" and dist < 0.012:
                holding, phase, release_at = False, "RELEASE", t
            elif phase == "RELEASE" and t - release_at > 0.8:
                success = bool(np.linalg.norm((cube_pos - goal_pos)[:2]) < 0.045 and cube_pos[2] < 0.03)
                phase, done_at = "DONE", t
            speed = 0.003 if mode == "GUARDIAN" else 0.0015
            jac = robot.get_jacobian_matrices().numpy()[0, ee_index - 1, :3, :4]
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 0.0004 * np.eye(3), error * min(1.0, speed / max(dist, 1e-6)))
            q_target[:4] = np.clip(q_target[:4] + dq, lower[:4], upper[:4])
            q_target[5] = grip
            robot.set_dof_position_targets([q_target])
            world.step(render=True)
            if tick % every == 0:
                frame = antioch.capture_viewport()
                if frame is not None and np.asarray(frame).ndim == 3 and np.asarray(frame).size:
                    last = np.asarray(frame)[..., :3].astype("uint8")
                if last is not None:
                    Image.fromarray(last).save(frames_dir / f"f_{n:04d}.jpg", quality=82)
                    rows.append({"frame": n, "t": round(t, 3), "mode": mode, "phase": phase, "attacking": attacking,
                                 "holding": holding, "cube": np.round(cube_pos, 4).tolist(), "ee": np.round(ee, 4).tolist()})
                    n += 1
            if done_at is not None and t - done_at > 1.0:
                break
        (frames_dir / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        results[name] = {"success": success, "recorded_success": case["success"], "frames": n, "episode": case["episode"]}
        run.check(f"{name}: outcome matches the recorded episode", success == case["success"])

    with tarfile.open(out / "frames.tar", "w") as tar:
        tar.add(out, arcname="gg_replay", filter=lambda i: None if i.name.endswith("frames.tar") else i)
    run.add_artifact(out / "frames.tar", description="Viewport frames and state for each replayed episode")
    run.add_results(results)
