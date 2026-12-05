"""Replay held-out gremlin breaks (seeds 5000+) with no human and no magnet. Usage: eval_breaks.py [checkpoint_dir] [n]."""

import json
import sys
import time

import numpy as np
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy

from harness import HERE, evaluate, make_break
import app

ckpt = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "base" else app.REPO
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
policy = ACTPolicy.from_pretrained(ckpt).to(app.device).eval()
policy.config.device = app.device
pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=app.REPO,
                                     preprocessor_overrides={"device_processor": {"device": app.device}})
rng = np.random.default_rng(5)
wins, rows = 0, []
for i in range(n):
    seed, brk = 5000 + i, make_break(rng)
    t0 = time.time()
    ok = evaluate(policy, pre, post, seed, brk)
    wins += ok
    rows.append({"seed": seed, "break": brk, "success": ok})
    print(f"seed {seed} {'OK  ' if ok else 'FAIL'} {time.time() - t0:.0f}s  running {wins}/{i + 1}", flush=True)
name = "base" if ckpt == app.REPO else "finetuned"
(HERE / f"eval_{name}.json").write_text(json.dumps({"model": ckpt, "success": wins, "n": n, "rows": rows}, indent=1))
print(f"{name}: {wins}/{n} under held-out breaks")
