"""Gremlin & Guardian: a real ACT policy runs live; players break it, then rescue it by taking over an arm.

Breaks are saved as replayable test cases (seed + attack + step). Rescues are saved as demonstrations.
"""

import asyncio
import base64
import io
import json
import os
import time
from pathlib import Path

import gym_aloha  # noqa: F401
import gymnasium as gym
import mujoco
import numpy as np
import torch
from aiohttp import WSMsgType, web
from dm_control.mujoco.engine import Camera
from lerobot.envs import preprocess_observation
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy
from PIL import Image

import recorder

HERE = Path(__file__).parent
REPO = "lerobot/act_aloha_sim_transfer_cube_human"
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
MAX_STEPS = 500
VIEW_CAM = "angle"  # what players see; the policy still sees "top"
GRIP_OPEN, GRIP_CLOSED = 1.0, 0.0
GRASP_QUAT = np.array([0.914, 0.04, -0.41, 0.07]); GRASP_QUAT /= np.linalg.norm(GRASP_QUAT)  # wxyz: gripper pitched ~48 deg down, reachable from home
_R = np.zeros(9); mujoco.mju_quat2Mat(_R, GRASP_QUAT)
APPROACH = _R.reshape(3, 3)[:, 0]
HANDOVER = np.array([0.005, 0.50, 0.29])  # where ACT hands the cube over, measured from clean runs  # gripper forward axis at grasp: come in along it, not straight down

device = "mps" if torch.backends.mps.is_available() else "cpu"
policy = ACTPolicy.from_pretrained(REPO).to(device).eval()
policy.config.device = device
# Replan every 25 actions, not 100: 10/20 on held-out breaks vs 4/20 open loop (finetune/eval_breaks.py).
policy.config.n_action_steps = int(os.environ.get("ACT_STEPS", 25))
pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=REPO,
                                     preprocessor_overrides={"device_processor": {"device": device}})
env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")
physics = env.unwrapped._env.physics
model, data = physics.model.ptr, physics.data.ptr
RIGHT = [f"vx300s_right/{j}" for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")]
right_dofs = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in RIGHT]
right_qpos = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in RIGHT]
grip_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "vx300s_right/camera_focus")


def arm(side):
    joints = [f"vx300s_{side}/{j}" for j in ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate")]
    return {"dofs": [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joints],
            "qpos": [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in joints],
            "body": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"vx300s_{side}/camera_focus"),
            "act": slice(0, 6) if side == "left" else slice(7, 13), "grip": 6 if side == "left" else 13}


ARMS = {"left": arm("left"), "right": arm("right")}

def scene_description():
    """Exact sim meshes + the view camera, sent once so the browser renders the sim 1:1."""
    meshes = []
    for i in range(model.nmesh):
        va, vn, fa, fn = model.mesh_vertadr[i], model.mesh_vertnum[i], model.mesh_faceadr[i], model.mesh_facenum[i]
        meshes.append({"v": base64.b64encode(model.mesh_vert[va:va + vn].astype(np.float32).tobytes()).decode(),
                       "f": base64.b64encode(model.mesh_face[fa:fa + fn].astype(np.int32).tobytes()).decode()})
    geoms = [{"name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g), "type": int(model.geom_type[g]),
              "mesh": int(model.geom_dataid[g]), "size": model.geom_size[g].tolist(), "rgba": model.geom_rgba[g].tolist()}
             for g in range(model.ngeom)]
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, VIEW_CAM)
    return {"meshes": meshes, "geoms": geoms, "cam_pos": physics.data.cam_xpos[cam].tolist(),
            "cam_mat": physics.data.cam_xmat[cam].tolist(), "fovy": float(model.cam_fovy[cam])}


def poses_b64():
    return base64.b64encode(np.concatenate([physics.data.geom_xpos, physics.data.geom_xmat], axis=1)
                            .astype(np.float32).tobytes()).decode()


clients: set[web.WebSocketResponse] = set()
inbox: asyncio.Queue = asyncio.Queue()
game = {"episode": 0, "seed": 0, "step": 0, "mode": "POLICY", "attacks": [], "rescued_by": None,
        "stats": {"runs": 0, "policy_wins": 0, "rescues": 0, "breaks": 0, "breaks_saved": 0},
        "guard": {"xy": None, "z": 0.12, "grip": GRIP_OPEN}, "rescue": [], "last_action": None,
        "drag": None, "max": MAX_STEPS, "snap": None, "q_cmd": None, "reward": 0, "magnet": None, "rescue_done": False}


def batch_of(obs):
    batch = preprocess_observation({"pixels": {c: im[None] for c, im in obs["pixels"].items()},
                                    "agent_pos": obs["agent_pos"][None]})
    batch["task"] = [""]
    return batch


def table_point(u, v, z):
    """Pixel in the 640x480 view camera -> world (x, y) on the plane at height z."""
    m = Camera(physics, 480, 640, camera_id=VIEW_CAM).matrix
    a = np.array([[m[0, 0] - u * m[2, 0], m[0, 1] - u * m[2, 1]], [m[1, 0] - v * m[2, 0], m[1, 1] - v * m[2, 1]]])
    b = -np.array([m[0, 2] * z + m[0, 3] - u * (m[2, 2] * z + m[2, 3]), m[1, 2] * z + m[1, 3] - v * (m[2, 2] * z + m[2, 3])])
    return np.linalg.solve(a, b)


def ik_step(target, quat=None, side="right", speed=0.02):
    """Damped least squares toward a gripper position (and optional orientation). Returns position error."""
    a = ARMS[side]
    right_dofs, right_qpos, body = a["dofs"], a["qpos"], a["body"]
    here = physics.data.xpos[body]
    error = target - here
    rot_err = 0.0
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, jacr, body)
    step = error * min(1.0, speed / max(np.linalg.norm(error), 1e-6))
    if quat is not None:
        rot = np.zeros(3)
        mujoco.mju_subQuat(rot, quat, physics.data.xquat[body])
        j, step = np.vstack([jacp, 0.3 * jacr])[:, right_dofs], np.concatenate([step, 0.3 * np.clip(rot, -0.1, 0.1)])
        rot_err = float(np.linalg.norm(rot))
    else:
        j = jacp[:, right_dofs]
    dq = j.T @ np.linalg.solve(j @ j.T + 4e-3 * np.eye(len(step)), step)
    dq *= min(1.0, 0.04 / max(np.abs(dq).max(), 1e-9))  # cap joint change per tick so the arm never flails
    cmd = game["q_cmd"] or {}
    here_q = physics.data.qpos[right_qpos]
    q = cmd.get(side, here_q.copy()) + dq  # accumulate the command so gravity sag gets corrected
    cmd[side] = here_q + np.clip(q - here_q, -0.35, 0.35)
    game["q_cmd"] = cmd
    return cmd[side].copy(), float(np.linalg.norm(error))


def snap_target():
    """Snap assist: approach above the cube, descend, close, lift. Returns (target, quat, grip) or None when done."""
    snap, box = game["snap"], physics.named.data.xpos["box"].copy()
    snap["t"] += 1
    phase = snap["phase"]
    if phase == "home":  # back to the reset pose first: the grasp below is reliable from there
        return None, GRIP_OPEN, 0.05, "approach", 60
    if phase == "approach":
        return box + 0.07 * APPROACH, GRIP_OPEN, 0.006, "descend", 200
    if phase == "descend":
        return box + [0, 0, 0.0], GRIP_OPEN, 0.008, "close", 80
    if phase == "close":
        return snap["hold"], GRIP_CLOSED, -1, "lift", 25
    if phase == "lift":
        return snap["hold"] + [0, 0, 0.12], GRIP_CLOSED, 0.015, "carry", 120
    if phase == "carry":
        return HANDOVER, GRIP_CLOSED, 0.015, "left_approach", 200
    # scripted left-arm take: ACT's own left arm never reaches for a cube it was not expecting
    if phase == "left_approach":
        return HANDOVER, GRIP_CLOSED, 0.006, "left_in", 250, box + [-0.07, 0, 0], GRIP_OPEN
    if phase == "left_in":
        return HANDOVER, GRIP_CLOSED, 0.008, "left_close", 100, box + [-0.005, 0, 0], GRIP_OPEN
    if phase == "left_close":
        return HANDOVER, GRIP_CLOSED, -1, "release", 30, snap["lhold"], GRIP_CLOSED
    if phase == "release":
        return HANDOVER + [0.12, 0, 0.04], GRIP_OPEN, -1, "done", 250, snap["lhold"], GRIP_CLOSED  # hold until scored


def guardian_action(policy_action):
    """Left arm stays on the live policy; the right arm follows the player (or the snap assist)."""
    action = policy_action.copy()
    guard = game["guard"]
    if game["snap"]:
        target, grip, tol, nxt, limit, *left = snap_target()
        quat = GRASP_QUAT if game["snap"]["phase"] in ("approach", "descend", "close") else None
        if target is None:
            here_q = physics.data.qpos[ARMS["right"]["qpos"]]
            action[7:13] = here_q + np.clip(HOME_Q - here_q, -0.05, 0.05)
            err, target = float(np.abs(HOME_Q - here_q).max()), physics.data.xpos[grip_body].copy()
            game["q_cmd"] = None
        else:
            action[7:13], err = ik_step(target, quat)
        if left:
            action[0:6], err = ik_step(left[0], None, "left", 0.004 if game["snap"]["phase"] == "left_in" else 0.012)
            action[6] = left[1]
        guard.update(xy=[float(target[0]), float(target[1])], z=float(target[2]), grip=grip)
        if (0 <= err < tol) or game["snap"]["t"] > limit:
            hold = game["snap"]["hold"] if left else physics.data.xpos[grip_body].copy()
            game["snap"].update(phase=nxt, t=0, hold=hold, lhold=physics.data.xpos[ARMS["left"]["body"]].copy())
            if nxt == "done":
                game["snap"] = None
                pass
    elif guard["xy"] is not None:
        action[7:13], _ = ik_step(np.array([*guard["xy"], guard["z"]]))
    action[13] = guard["grip"]
    return action


def magnet(action):
    """MOCKED grasp: a closed gripper within ~4 cm of the cube holds it. Only in Guardian mode."""
    box = physics.named.data.xpos["box"]
    near = {s: np.linalg.norm(physics.data.xpos[ARMS[s]["body"]] - box) for s in ARMS}
    closed = {s: action[ARMS[s]["grip"]] < 0.5 for s in ARMS}
    held = game["magnet"]
    if held and not closed[held[0]]:
        held = None
    if closed["left"] and near["left"] < 0.04 and (held is None or held[0] == "right"):
        held = ("left", box - physics.data.xpos[ARMS["left"]["body"]])
    elif held is None and closed["right"] and near["right"] < 0.045:
        held = ("right", box - physics.data.xpos[grip_body])
    game["magnet"] = held
    if held and held[0] == "left" and box[2] > 0.15 and not closed["right"] and near["right"] > 0.05:
        game["rescue_done"] = True  # handed over in the air: the task is done
    if held:
        physics.named.data.qpos["red_box_joint"][:3] = physics.data.xpos[ARMS[held[0]]["body"]] + held[1]
        physics.named.data.qvel["red_box_joint"][:] = 0


def hand_back(player):
    game["blend"] = {"from": game["last_action"].copy(), "k": 0}  # ease back into the policy, no snap
    game["mode"] = "POLICY"
    game["snap"] = None
    game["q_cmd"] = None
    game["magnet"] = None
    policy.reset(); pre.reset(); post.reset()
    broadcast_soon({"type": "event", "text": f"{player} handed control back to the policy"})


BUDGET = 150  # steps a gremlin may hold the cube per run (3 s)
FAIR_X, FAIR_Y = (-0.10, 0.34), (0.30, 0.70)  # where the right arm can still grasp
PHASES = [(60, "before the reach"), (110, "at the grasp"), (180, "during the lift"), (10**9, "at the handover")]


def failure_type(attack):
    x = (attack.get("drop") or [attack["x"], attack["y"]])[0]
    phase = next(name for limit, name in PHASES if attack["step"] < limit)
    zone = "left" if x < 0.05 else "centre" if x < 0.2 else "right"
    return f"{phase} / {zone}"


def host_numbers():
    rows = recorder.catalog()
    traps = [r for r in rows if r["attacks"]]
    breaks = [r for r in traps if r["kind"] == "break"]
    types = {}
    for r in breaks:
        t = failure_type(r["attacks"][0]); types[t] = types.get(t, 0) + 1
    recent = [{"id": r["id"], "kind": r["kind"], "player": r["attacks"][0].get("player"), "type": failure_type(r["attacks"][0]),
               "time": r["time"]} for r in traps[-12:]][::-1]
    return {"traps": len(traps), "rejected": sum(r["kind"] == "rejected" for r in traps), "breaks": len(breaks),
            "recovered": sum(r["kind"] == "recovered" for r in traps), "types": types, "recent": recent,
            "scores": game["stats"].get("scores", {}), "phases": [p[1] for p in PHASES], "zones": ["left", "centre", "right"]}


def release(why=None):
    if not game["drag"]:
        return
    x, y = game["drag"]
    game["attacks"][-1:] and game["attacks"][-1].update(drop=game["drag"], drop_step=game["step"])
    game["drag"] = None
    if not (FAIR_X[0] <= x <= FAIR_X[1] and FAIR_Y[0] <= y <= FAIR_Y[1]) and game["mode"] == "POLICY":
        game["rejected"] = True
    elif why:
        broadcast_soon({"type": "event", "text": why})


game.update(hold=0, rejected=False, types=set(host_numbers()["types"]))


def save_break(reason):
    record = {"seed": game["seed"], "attacks": game["attacks"], "reason": reason, "episode": game["episode"]}
    with (DATA / "breaks.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    game["stats"]["breaks_saved"] += 1


def save_rescue():
    frames = game["rescue"]
    if len(frames) < 10:
        return 0
    path = DATA / f"rescue_{int(time.time())}_{game['episode']}.npz"
    np.savez_compressed(path, top=np.stack([f[0] for f in frames]), state=np.stack([f[1] for f in frames]),
                        action=np.stack([f[2] for f in frames]), seed=game["seed"])
    return len(frames)


def new_episode():
    game["episode"] += 1
    game["seed"] = int(np.random.randint(0, 100000))
    game.update(step=0, mode="POLICY", attacks=[], rescued_by=None, rescue=[], drag=None, max=MAX_STEPS, snap=None, q_cmd=None, blend=None, magnet=None, rescue_done=False, traj=[], hold=0, rejected=False)
    game["guard"].update(xy=None, z=0.12, grip=GRIP_OPEN)
    obs, _ = env.reset(seed=game["seed"])
    global HOME_Q
    HOME_Q = physics.data.qpos[ARMS["right"]["qpos"]].copy()
    policy.reset(); pre.reset(); post.reset()
    return obs


def handle(msg, obs):
    kind, player = msg.get("type"), str(msg.get("player", "player"))[:20]
    box = physics.named.data.qpos["red_box_joint"]
    if kind == "drag" and game["hold"] >= BUDGET:
        return
    if kind == "drag":
        x, y = (float(msg["x"]), float(msg["y"])) if "x" in msg else table_point(float(msg["u"]) * 640, float(msg["v"]) * 480, 0.05)
        box[:3] = [x, y, 0.05]
        physics.named.data.qvel["red_box_joint"][:] = 0
        if msg.get("start"):
            game["attacks"].append({"type": "grab", "player": player, "step": game["step"], "x": float(x), "y": float(y)})
        game["drag"] = (float(x), float(y))
    elif kind == "release":
        release()
    elif kind == "takeover" and game["mode"] == "POLICY":
        game["mode"] = "GUARDIAN"
        game["rescued_by"] = player
        game["max"] = game["step"] + 1500  # humans need ~30 s to rescue
        here = physics.data.xpos[grip_body]
        game["guard"].update(xy=[float(here[0]), float(here[1])], z=float(here[2]))
        broadcast_soon({"type": "event", "text": f"{player} took over the right arm"})
    elif kind == "handback" and game["mode"] == "GUARDIAN":
        hand_back(player)
    elif kind == "guard" and game["mode"] == "GUARDIAN":
        if "x" in msg:
            game["guard"]["xy"] = [float(msg["x"]), float(msg["y"])]
        elif "u" in msg:
            game["guard"]["xy"] = list(table_point(float(msg["u"]) * 640, float(msg["v"]) * 480, game["guard"]["z"]))
        if "dz" in msg:
            game["guard"]["z"] = float(np.clip(game["guard"]["z"] + msg["dz"], 0.03, 0.35))
        if msg.get("snap") and not game["snap"]:
            game["snap"] = {"phase": "home", "t": 0, "hold": None}
            broadcast_soon({"type": "event", "text": f"{player} snapped the gripper to the cube"})
        elif "grip" in msg and not game["snap"]:
            game["guard"]["grip"] = GRIP_CLOSED if game["guard"]["grip"] == GRIP_OPEN else GRIP_OPEN


pending: list[dict] = []


def broadcast_soon(message):
    pending.append(message)


async def broadcast(message: str):
    for ws in list(clients):
        try:
            await ws.send_str(message)
        except ConnectionError:
            clients.discard(ws)


async def sim_loop():
    obs = new_episode()
    reward_best = 0
    while True:
        tick = time.monotonic()
        while not inbox.empty():
            handle(inbox.get_nowait(), obs)
        with torch.inference_mode():
            policy_action = post(policy.select_action(pre(batch_of(obs)))).cpu().numpy()[0]
        if game["mode"] == "GUARDIAN":
            action = guardian_action(policy_action)
            magnet(action)
            game["rescue"].append((obs["pixels"]["top"], obs["agent_pos"].copy(), action.copy()))
        else:
            action = policy_action
            blend = game.get("blend")
            if blend:
                blend["k"] += 1
                a = min(1.0, blend["k"] / 30)
                action = (1 - a) * blend["from"] + a * policy_action
                if a >= 1.0:
                    game["blend"] = None
        game["last_action"] = action
        game["traj"].append((obs["pixels"]["top"], obs["agent_pos"].copy(), np.asarray(action, np.float32).copy(),
                             game["mode"] == "GUARDIAN"))
        if game["drag"]:
            game["hold"] += 1
            if game["hold"] >= BUDGET:
                release("Budget spent. The cube is dropped.")
        if game["drag"]:
            physics.named.data.qpos["red_box_joint"][:3] = [*game["drag"], 0.05]
            physics.named.data.qvel["red_box_joint"][:] = 0
        obs, reward, terminated, _, _ = env.step(action)
        game["reward"] = reward
        reward_best = max(reward_best, reward)
        game["step"] += 1

        done_reason = None
        if game["rescue_done"] or ((terminated or reward >= 4) and physics.named.data.xpos["box"][2] > 0.08):
            done_reason = "success"
        elif game["rejected"]:
            done_reason = "rejected"
        elif game["step"] >= game["max"]:
            done_reason = "timeout"
        if done_reason:
            stats = game["stats"]
            stats["runs"] += 1
            attacked = bool(game["attacks"])
            if done_reason == "rejected":
                text, cls = "REJECTED: unavoidable. The cube was out of the arm's reach.", "fail"
            elif done_reason == "success":
                if game["rescued_by"]:
                    stats["rescues"] += 1
                    n = save_rescue()
                    text, cls = f"RESCUED by {game['rescued_by']} ({n} frames saved as a recovery demo)", "rescue"
                else:
                    stats["policy_wins"] += 1
                    stats["survived"] = stats.get("survived", 0) + attacked
                    text, cls = ("ROBOT RECOVERED: that attack was not enough" if attacked else "CLEAN RUN"), "win"
            else:
                stats["breaks"] += 1
                if attacked:
                    save_break(done_reason)
                if attacked and not game["rescued_by"]:
                    kind = failure_type(game["attacks"][0])
                    new = kind not in game["types"]
                    game["types"].add(kind)
                    who = game["attacks"][0]["player"]
                    scores = stats.setdefault("scores", {})
                    scores[who] = scores.get(who, 0) + 150 + 100 * new
                text, cls = (f"BREAK +{250 if new else 150}: {'new failure type, ' if new else ''}{kind}", "fail") if attacked and not game["rescued_by"] else ("RESCUE FAILED" if game["rescued_by"] else "BROKEN: you found a real failure (saved as a test)" if attacked
                             else "POLICY FAILED on its own"), "fail"
            recorder.record(game["traj"], success=done_reason == "success", seed=game["seed"], attacks=game["attacks"],
                            rescued_by=game["rescued_by"], stage=reward_best, reason=done_reason)
            await broadcast(json.dumps({"type": "result", "text": text, "cls": cls, "episode": game["episode"]}))
            obs, reward_best = new_episode(), 0

        if game["step"] % 2 == 0:
            img = None
            if game["step"] % 6 == 0:
                buf = io.BytesIO()
                Image.fromarray(obs["pixels"]["top"]).resize((320, 240)).save(buf, format="JPEG", quality=60)
                img = base64.b64encode(buf.getvalue()).decode()
            await broadcast(json.dumps({
                "type": "frame", "img": img, "poses": poses_b64(), "episode": game["episode"],
                "step": game["step"], "max": game["max"], "mode": game["mode"], "reward": int(reward_best),
                "stats": game["stats"], "budget": 1 - game["hold"] / BUDGET, "guard": game["guard"] if game["mode"] == "GUARDIAN" else None, "snap": game["snap"]["phase"] if game["snap"] else None,
            }))
        while pending:
            await broadcast(json.dumps(pending.pop(0)))
        await asyncio.sleep(max(0.0, 0.02 - (time.monotonic() - tick)))


async def socket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    clients.add(ws)
    async for message in ws:
        if message.type == WSMsgType.TEXT:
            await inbox.put(json.loads(message.data))
    clients.discard(ws)
    return ws


async def scene(_):
    return web.json_response(SCENE)


async def data_page(_):
    return web.FileResponse(HERE / "data.html")


async def host_api(_):
    return web.json_response(host_numbers())


async def catalog_api(_):
    rows = recorder.catalog()
    return web.json_response({"rows": rows, "frames": sum(r["frames"] for r in rows),
                              "intervention_frames": sum(r["intervention_frames"] for r in rows)})


_export_lock = asyncio.Lock()


async def export_zip(_):
    import build_export
    async with _export_lock:  # building encodes video; one build at a time, off the sim loop
        path = await asyncio.to_thread(build_export.build)
    return web.FileResponse(path, headers={"Content-Disposition": "attachment; filename=gremlin_guardian_export.zip"})


async def index(_):
    return web.FileResponse(HERE / "index.html")


def _episode_video(ep_id: int):
    """Encode one recorded episode's top-camera frames to mp4 once, then serve it from disk."""
    import subprocess
    out = recorder.EXPORT / "videos" / f"ep_{ep_id:05d}.mp4"
    src = recorder.EPISODES / f"ep_{ep_id:05d}.npz"
    if out.exists() or not src.exists():
        return out
    out.parent.mkdir(exist_ok=True)
    top = np.load(src)["top"]
    tmp = out.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{top.shape[2]}x{top.shape[1]}",
                    "-r", "50", "-i", "-", "-pix_fmt", "yuv420p", "-crf", "27", "-movflags", "+faststart", str(tmp)],
                   input=top.tobytes(), check=True)
    tmp.rename(out)
    return out


async def episode_video(request):
    path = await asyncio.to_thread(_episode_video, int(request.match_info["id"]))
    if not path.exists():
        raise web.HTTPNotFound()
    return web.FileResponse(path)


DRIVER = HERE.parent / "driver"
HAZARDS = {"cone": "cone", "brake": "brake check", "cutin": "cut-in", "tyre": "tyre", "stall": "stalled car", "works": "road works",
           "wrongway": "wrong-way car", "trex": "T-rex"}


def car_rows():
    path = DRIVER / "data" / "breaks.jsonl"
    rows = []
    for n, line in enumerate(path.read_text().splitlines() if path.exists() else []):
        c = json.loads(line)
        hazard = c["attacks"][0]["type"] if c["attacks"] else None
        kind = "rescue" if c.get("reason") == "takeover" else "break" if hazard else "policy_failed"
        rows.append({"id": f"c{n + 1}", "n": n, "car": True, "kind": kind, "hazard": HAZARDS.get(hazard, hazard), "seed": c["seed"],
                     "step": c.get("step", 0), "frames": c.get("step", 0) + 40, "fps": c.get("sim_hz", 20), "end": c.get("reason"),
                     "isaac": (DRIVER / "antioch_videos" / f"case_{n:04d}.mp4").exists(),
                     "model": Path(c.get("model", "")).name, "attacks": [{"step": x["step"], "type": x["type"]} for x in c["attacks"]]})
    return rows


async def car_api(_):
    return web.json_response({"rows": await asyncio.to_thread(car_rows)})


_car_lock = asyncio.Lock()


async def car_isaac(request):
    path = DRIVER / "antioch_videos" / f"case_{int(request.match_info['n']):04d}.mp4"
    if not path.exists():
        raise web.HTTPNotFound()
    return web.FileResponse(path)


async def car_video(request):
    n = int(request.match_info["n"])
    out = HERE / "export" / "car_videos" / f"car_{n:04d}.mp4"
    async with _car_lock:
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".part.mp4")
            proc = await asyncio.create_subprocess_exec("nice", "-n", "10", str(DRIVER / ".venv/bin/python"), "render_case.py", str(n), str(tmp), cwd=DRIVER)
            if await proc.wait() == 0 and tmp.exists():
                tmp.rename(out)
    if not out.exists():
        raise web.HTTPNotFound()
    return web.FileResponse(out)


async def tests_api(_):
    import build_export
    return web.json_response(list(build_export.test_cases(recorder.catalog())))


async def on_start(app):
    app["sim"] = asyncio.create_task(sim_loop())


SCENE = scene_description()
app = web.Application()
app.router.add_get("/", lambda _: web.FileResponse(HERE / "home.html"))
app.router.add_get("/play", index)


async def car(request):  # the driver game runs as its own server; CAR_URL is its public address when tunnelled
    url = os.environ.get("CAR_URL") or f"http://{request.host.split(':')[0]}:8790/"
    if request.query.get("replay", "").isdigit():
        url = url.split("?")[0] + f"?replay={request.query['replay']}"
    raise web.HTTPFound(url)


app.router.add_get("/car", car)
app.router.add_get("/recordings", lambda _: web.FileResponse(HERE / "recordings.html"))
app.router.add_get(r"/api/episode/{id:\d+}.mp4", episode_video)
app.router.add_get("/api/tests", tests_api)
async def cors(request, response):
    if request.path.startswith("/api/"):
        response.headers["Access-Control-Allow-Origin"] = "*"


app.on_response_prepare.append(cors)
app.router.add_get("/api/host", host_api)
app.router.add_get("/api/car", car_api)
app.router.add_get(r"/api/car/isaac/{n:\d+}.mp4", car_isaac)
app.router.add_get(r"/api/car/episode/{n:\d+}.mp4", car_video)
app.router.add_get("/host", lambda _: web.FileResponse(HERE / "host.html"))
app.router.add_static("/antioch/", HERE / "antioch_replay")
app.router.add_static("/media/", HERE / "eli5")
app.router.add_get("/site.css", lambda _: web.FileResponse(HERE / "site.css"))
app.router.add_get("/ws", socket_handler)
app.router.add_get("/scene.json", scene)
app.router.add_get("/data", data_page)
app.router.add_get("/api/catalog", catalog_api)
app.router.add_get("/export.zip", export_zip)
app.router.add_get("/camera", lambda _: web.FileResponse(HERE / "camera.html"))
app.on_startup.append(on_start)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=8788)
