"""Run the pretrained ACT policy in the ALOHA transfer-cube sim and report success."""

import sys
import time

import gym_aloha  # noqa: F401  registers the envs
import gymnasium as gym
import numpy as np
import torch
from lerobot.envs import preprocess_observation
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy

REPO = "lerobot/act_aloha_sim_transfer_cube_human"
device = "mps" if torch.backends.mps.is_available() else "cpu"
policy = ACTPolicy.from_pretrained(REPO).to(device).eval()
policy.config.device = device
pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=REPO,
                                     preprocessor_overrides={"device_processor": {"device": device}})
env = gym.make("gym_aloha/AlohaTransferCube-v0", obs_type="pixels_agent_pos", render_mode="rgb_array")

episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 2
for ep in range(episodes):
    obs, _ = env.reset(seed=ep)
    policy.reset(); pre.reset(); post.reset()
    t0, best = time.time(), 0.0
    for step in range(400):
        batch = preprocess_observation({k: (v if k != "pixels" else {c: im[None] for c, im in v.items()})
                                        if k == "pixels" else v[None] for k, v in obs.items()})
        batch["task"] = [""]
        with torch.inference_mode():
            action = post(policy.select_action(pre(batch)))
        obs, reward, terminated, truncated, _ = env.step(action.cpu().numpy()[0])
        best = max(best, reward)
        if terminated:
            break
    print(f"episode {ep}: max_reward={best} steps={step+1} success={best >= 4} {time.time()-t0:.1f}s "
          f"({(step+1)/(time.time()-t0):.0f} steps/s)", flush=True)
print("keys", list(obs.keys()), {k: v.shape for k, v in obs["pixels"].items()}, obs["agent_pos"].shape)
