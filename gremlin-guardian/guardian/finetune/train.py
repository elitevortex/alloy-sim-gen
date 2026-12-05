"""Fine-tune the pretrained ACT on rescue demos, mixed 50/50 with the original human demos to avoid forgetting.

Usage: train.py <steps> <out_dir>
"""

import glob
import sys
import time

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy

REPO = "lerobot/act_aloha_sim_transfer_cube_human"
steps, out = int(sys.argv[1]), sys.argv[2]
device = "mps" if torch.backends.mps.is_available() else "cpu"
HALF = 4  # batch = 4 rescue + 4 human frames
CHUNK = 100

policy = ACTPolicy.from_pretrained(REPO).to(device)
policy.config.device = device
pre, _ = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=REPO,
                                  preprocessor_overrides={"device_processor": {"device": device}})
human = LeRobotDataset("lerobot/aloha_sim_transfer_cube_human",
                       delta_timestamps={"action": [i / 50 for i in range(CHUNK)]})
rescues = [np.load(f) for f in sorted(glob.glob("rescues/gen_*.npz"))]
rescues = [{k: r[k] for k in ("top", "state", "action")} for r in rescues]
print(f"{len(rescues)} rescue episodes, {sum(len(r['action']) for r in rescues)} frames; {len(human)} human frames",
      flush=True)
rng = np.random.default_rng(0)


def rescue_item():
    r = rescues[rng.integers(len(rescues))]
    i, n = int(rng.integers(len(r["action"]))), len(r["action"])
    idx = np.minimum(np.arange(i, i + CHUNK), n - 1)
    return {"observation.images.top": torch.from_numpy(r["top"][i]).permute(2, 0, 1).float() / 255,
            "observation.state": torch.from_numpy(r["state"][i]).float(),
            "action": torch.from_numpy(r["action"][idx]).float(),
            "action_is_pad": torch.from_numpy(np.arange(i, i + CHUNK) >= n)}


def batch():
    items = [rescue_item() for _ in range(HALF)] + [human[int(rng.integers(len(human)))] for _ in range(HALF)]
    b = {k: torch.stack([it[k] for it in items]) for k in
         ("observation.images.top", "observation.state", "action", "action_is_pad")}
    b["task"] = [""] * len(items)
    return pre(b)


policy.train()
opt = torch.optim.AdamW(policy.parameters(), lr=1e-5, weight_decay=1e-4)
t0 = time.time()
for step in range(1, steps + 1):
    loss, info = policy.forward(batch())
    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
    opt.step()
    if step % 25 == 0 or step == 1:
        print(f"step {step}/{steps} loss {loss.item():.4f} {info} {(time.time() - t0) / step:.2f}s/step", flush=True)
policy.save_pretrained(out)
print("saved", out)
