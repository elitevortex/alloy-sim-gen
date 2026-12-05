"""Build the playback data for the ALOHA replay in Isaac Sim.

Re-runs two recorded episodes in MuJoCo (same seed, the recorded actions, the recorded attack) and logs the
world pose of every geom on every frame. Also exports the sim's own meshes. Output: aloha_replay.npz.

Usage (from guardian/): MUJOCO_GL=glfw .venv/bin/python antioch_replay/aloha/build_data.py [break_id rescue_id]
"""

import json
import sys
from pathlib import Path

import gym_aloha  # noqa: F401
import gymnasium as gym
import mujoco
import numpy as np
from gym_aloha.constants import unnormalize_puppet_gripper_position as UNNORM

HERE = Path(__file__).parent
EXPORT = HERE.parents[1] / "export"
EVERY = 2  # keep every 2nd frame: 25 fps playback
ids = [int(a) for a in sys.argv[1:3]] or [3, 5]
catalog = {r["id"]: r for r in map(json.loads, (EXPORT / "catalog.jsonl").read_text().splitlines())}

env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
physics = env.unwrapped._env.physics
model = physics.model.ptr
body = {s: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"vx300s_{s}/camera_focus") for s in ("left", "right")}
GRIP = {"left": 6, "right": 13}


def magnet(action, held):
    """Same mocked grasp as the game (app.py magnet): a closed gripper near the cube holds it."""
    box = physics.named.data.xpos["box"]
    near = {s: np.linalg.norm(physics.data.xpos[body[s]] - box) for s in body}
    closed = {s: action[GRIP[s]] < 0.5 for s in body}
    if held and not closed[held[0]]:
        held = None
    if closed["left"] and near["left"] < 0.04 and (held is None or held[0] == "right"):
        held = ("left", box - physics.data.xpos[body["left"]])
    elif held is None and closed["right"] and near["right"] < 0.045:
        held = ("right", box - physics.data.xpos[body["right"]])
    if held:
        physics.named.data.qpos["red_box_joint"][:3] = physics.data.xpos[body[held[0]]] + held[1]
        physics.named.data.qvel["red_box_joint"][:] = 0
    return held


def replay(row):
    """Re-run the episode for the cube path. Take the arm joints from the recording, not from the re-run."""
    ep = np.load(EXPORT / row["file"])
    atk = row["attacks"][0]
    obs, _ = env.reset(seed=row["seed"])
    play = mujoco.MjData(model)  # playback copy: recorded arm joints + cube, forward kinematics only
    held, poses, cube, img_err, drift, finger_err = None, [], [], [], 0.0, 0.0
    for t in range(row["frames"]):
        st = ep["state"][t]
        drift = max(drift, float(np.abs(obs["agent_pos"] - st).max()))
        if t % 50 == 0 or t == row["frames"] - 1:  # compare the camera image with the recorded one
            img_err.append(float(np.abs(obs["pixels"]["top"].astype(int) - ep["top"][t].astype(int)).mean()))
        if t % EVERY == 0:
            for k, half in ((0, st[:7]), (8, st[7:])):
                play.qpos[k:k + 6] = half[:6]
                play.qpos[k + 6], play.qpos[k + 7] = UNNORM(half[6]), -UNNORM(half[6])
            if t == 0:
                finger_err = float(np.abs(play.qpos[:16] - physics.data.qpos[:16]).max())
            play.qpos[16:23] = physics.data.qpos[16:23]
            if held:  # keep the held cube in the recorded gripper, not in the re-run gripper
                mujoco.mj_kinematics(model, play)
                play.qpos[16:19] = play.xpos[body[held[0]]] + held[1]
            mujoco.mj_forward(model, play)
            poses.append(np.concatenate([play.geom_xpos, play.geom_xmat], axis=1).astype(np.float32))
            cube.append(play.qpos[16:23].astype(np.float32))
        action = ep["action"][t]
        if ep["intervention"][t]:
            held = magnet(action, held)
        if atk["step"] <= t < atk["drop_step"]:  # the gremlin holds the cube
            physics.named.data.qpos["red_box_joint"][:3] = [*atk["drop"], 0.05]
            physics.named.data.qvel["red_box_joint"][:] = 0
        obs, *_ = env.step(action)
    print(f"episode {row['id']} ({row['kind']}): frames {row['frames']}, arm joints = recorded values (error 0 by construction), "
          f"finger mapping check at frame 0 {finger_err:.6f}, re-run drift {drift:.4f}, "
          f"camera image error mean {np.mean(img_err):.2f} max {max(img_err):.2f} (0 to 255), final cube z {cube[-1][2]:.3f}")
    return np.stack(poses), np.stack(cube), 0.0, img_err, drift, 0


out = {}
names = ["break", "rescue"]
meta = {"fps": 50 / EVERY, "cases": []}
for name, i in zip(names, ids):
    row = catalog[i]
    poses, cube, jerr, ierr, drift, fixed = replay(row)
    out[f"{name}_poses"], out[f"{name}_cube"] = poses, cube
    atk = row["attacks"][0]
    meta["cases"].append({"name": name, "episode": i, "kind": row["kind"], "seed": row["seed"], "frames": row["frames"],
                          "attack_step": atk["step"], "drop_step": atk["drop_step"], "drop": atk["drop"],
                          "first_intervention": row["first_intervention"], "success": row["success"], "every": EVERY,
                          "max_joint_error_rad": jerr, "rerun_drift": drift,  "camera_image_error_mean": float(np.mean(ierr)),
                          "camera_image_error_max": float(max(ierr))})

out["mesh_vert"] = model.mesh_vert.astype(np.float32)
out["mesh_face"] = model.mesh_face.astype(np.int32)
out["mesh_adr"] = np.stack([model.mesh_vertadr, model.mesh_vertnum, model.mesh_faceadr, model.mesh_facenum], 1).astype(np.int32)
out["geom_type"], out["geom_mesh"] = model.geom_type.astype(np.int32), model.geom_dataid.astype(np.int32)
out["geom_size"], out["geom_rgba"] = model.geom_size.astype(np.float32), model.geom_rgba.astype(np.float32)
out["geom_group"] = model.geom_group.astype(np.int32)
meta["geom_names"] = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "angle")
meta["cam_pos"], meta["cam_mat"] = physics.data.cam_xpos[cam].tolist(), physics.data.cam_xmat[cam].tolist()
out["meta"] = np.array(json.dumps(meta))
np.savez_compressed(HERE / "aloha_replay.npz", **out)
print("geoms", model.ngeom, "meshes", model.nmesh, "->", HERE / "aloha_replay.npz", (HERE / "aloha_replay.npz").stat().st_size // 1024, "KB")
