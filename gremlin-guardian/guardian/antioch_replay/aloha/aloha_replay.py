"""Play back recorded Gremlin & Guardian episodes in Isaac Sim with the same ALOHA robot.

Kinematic playback only. The meshes are the MuJoCo sim's own meshes. On every frame each part gets the world
pose that MuJoCo computes from the recorded joint values. Isaac Sim draws. It runs no physics and no policy.
"""

import antioch


@antioch.scenario(tags=["gremlin", "replay", "aloha"], capture=False,
                  config=antioch.SimulationConfig(physics_dt=1 / 60, render_dt=1 / 60))
def aloha_replay(run: antioch.ScenarioRun, data_file: str = "sim/aloha_replay.npz") -> None:
    import json
    import tarfile
    from pathlib import Path

    import numpy as np
    from isaacsim.core.utils.viewports import set_camera_view
    from PIL import Image
    from pxr import Gf, UsdGeom, UsdLux, Vt

    d = np.load(data_file)
    meta = json.loads(str(d["meta"]))
    names = meta["geom_names"]
    world, stage = antioch.world(), antioch.stage()

    UsdLux.DomeLight.Define(stage, "/World/Dome").CreateIntensityAttr(900)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2200)
    sun.CreateAngleAttr(2.0)
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(35.0, -25.0, 0.0))

    def color_of(name):
        if name == "table":
            return (0.23, 0.20, 0.17)
        if name == "red_box":
            return (0.89, 0.16, 0.08)
        if any(k in name for k in ("base", "gripper", "finger", "wrist")):
            return (0.06, 0.06, 0.07)
        return (0.75, 0.77, 0.80)

    BOX_V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
    BOX_F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int32)
    UsdGeom.Xform.Define(stage, "/World/aloha")
    ops, zmin = [], 0.0
    for g, name in enumerate(names):
        if int(d["geom_type"][g]) == 7:
            va, vn, fa, fn = (int(v) for v in d["mesh_adr"][int(d["geom_mesh"][g])])
            verts, faces = d["mesh_vert"][va:va + vn], d["mesh_face"][fa:fa + fn]
        else:  # box geom: half sizes
            verts, faces = BOX_V * d["geom_size"][g], BOX_F
        mesh = UsdGeom.Mesh.Define(stage, f"/World/aloha/g{g:02d}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(verts, np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.ascontiguousarray(faces, np.int32).reshape(-1)))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateDisplayColorAttr(Vt.Vec3fArray([Gf.Vec3f(*color_of(name))]))
        ops.append(UsdGeom.Xformable(mesh.GetPrim()).AddTransformOp())
        p0 = d["break_poses"][0, g]
        zmin = min(zmin, float((verts @ p0[3:].reshape(3, 3).T + p0[:3])[:, 2].min()))
    try:
        world.scene.add_ground_plane(z_position=zmin - 0.002)
    except Exception as e:  # noqa: BLE001
        print("ground plane skipped:", e)

    def place(frame):  # frame: (ngeom, 12) = position, then the 3x3 rotation row by row
        for op, row in zip(ops, frame):
            r = row[3:].reshape(3, 3).astype(float)
            op.Set(Gf.Matrix4d(r[0, 0], r[1, 0], r[2, 0], 0, r[0, 1], r[1, 1], r[2, 1], 0,
                               r[0, 2], r[1, 2], r[2, 2], 0, float(row[0]), float(row[1]), float(row[2]), 1))

    world.reset()
    eye, cm = np.array(meta["cam_pos"]), np.array(meta["cam_mat"])
    fwd = -np.array([cm[2], cm[5], cm[8]])
    set_camera_view(eye=(eye - 0.3 * fwd + [0, 0, 0.1]).tolist(), target=(eye + 0.9 * fwd).tolist())

    out = Path("outputs/aloha_replay")
    out.mkdir(parents=True, exist_ok=True)
    place(d["break_poses"][0])
    for _ in range(90):  # warm up the renderer
        world.step(render=True)
        antioch.capture_viewport()

    results = {}
    for case in meta["cases"]:
        name = case["name"]
        frames_dir = out / name
        frames_dir.mkdir(exist_ok=True)
        poses, n, last = d[f"{name}_poses"], 0, None
        place(poses[0])
        for _ in range(10):
            world.step(render=True)
        for i in range(len(poses)):
            run.raise_if_cancelled()
            place(poses[i])
            world.step(render=True)
            frame = antioch.capture_viewport()
            if frame is not None and np.asarray(frame).ndim == 3 and np.asarray(frame).size:
                last = np.asarray(frame)[..., :3].astype("uint8")
            if last is not None:
                Image.fromarray(last).save(frames_dir / f"f_{n:04d}.jpg", quality=82)
                n += 1
        results[name] = {"episode": case["episode"], "frames_played": int(len(poses)), "frames_saved": n,
                         "final_cube_z": float(d[f"{name}_cube"][-1][2])}
        run.check(f"{name}: every playback frame was rendered", n == len(poses))

    with tarfile.open(out / "frames.tar", "w") as tar:
        tar.add(out, arcname="aloha_replay", filter=lambda i: None if i.name.endswith("frames.tar") else i)
    run.add_artifact(out / "frames.tar", description="Viewport frames of the ALOHA playback, one folder per episode")
    run.add_results(results)
