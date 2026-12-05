"""Headless break / rescue / eval on the same sim and policy as the game (imports app.py, no server)."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402
from app import env, game, physics  # noqa: E402

MAX_EVAL_STEPS = 600
HERE = Path(__file__).resolve().parent
DATA_OUT = HERE / "rescues"
DATA_OUT.mkdir(exist_ok=True)


def make_break(rng):
    """The gremlin attack we train and test on: mid-task, the cube is grabbed and held somewhere else in reach."""
    return {"step": int(rng.integers(60, 160)), "hold": 40,
            "x": float(rng.uniform(0.0, 0.13)), "y": float(rng.uniform(0.38, 0.56))}


def act(policy, pre, post, obs):
    with torch.inference_mode():
        return post(policy.select_action(pre(app.batch_of(obs)))).cpu().numpy()[0]


def success():
    return game["reward"] >= 4 and physics.named.data.xpos["box"][2] > 0.08


def pin(brk, t):
    if brk["step"] <= t < brk["step"] + brk["hold"]:
        physics.named.data.qpos["red_box_joint"][:3] = [brk["x"], brk["y"], 0.05]
        physics.named.data.qvel["red_box_joint"][:] = 0


def reset(seed, policy, pre, post):
    obs, _ = env.reset(seed=seed)
    policy.reset(); pre.reset(); post.reset()
    game.update(reward=0, snap=None, q_cmd=None, magnet=None, rescue_done=False, mode="POLICY")
    app.HOME_Q = physics.data.qpos[app.ARMS["right"]["qpos"]].copy()
    return obs


def evaluate(policy, pre, post, seed, brk):
    """Policy alone, no human, no magnet. True if it completes the transfer despite the break."""
    obs = reset(seed, policy, pre, post)
    for t in range(MAX_EVAL_STEPS):
        a = act(policy, pre, post, obs)
        pin(brk, t)
        obs, r, *_ = env.step(a)
        game["reward"] = r
        if t >= brk["step"] + brk["hold"] and success():
            return True
    return False


def rescue(policy, pre, post, seed, brk, max_steps=900):
    """Break, then the scripted expert rescues. Returns (top, state, action) frames of the rescue, or None."""
    obs = reset(seed, policy, pre, post)
    frames = []
    for t in range(max_steps):
        pa = act(policy, pre, post, obs)
        pin(brk, t)
        if t == brk["step"] + brk["hold"]:
            game.update(mode="GUARDIAN", snap={"phase": "home", "t": 0, "hold": None})
        if game["mode"] == "GUARDIAN":
            a = app.guardian_action(pa)
            app.magnet(a)
            frames.append((obs["pixels"]["top"], obs["agent_pos"].copy(), a.copy()))
        else:
            a = pa
        game["last_action"] = a
        obs, r, *_ = env.step(a)
        game["reward"] = r
        if game["rescue_done"]:
            return frames
    return None
