"""Replay held-out gremlin breaks (seeds 5000+) with no human and no magnet. Usage: eval_breaks.py [checkpoint_dir] [n]."""

import json
import os
import sys
import time

import numpy as np
from lerobot.policies import make_pre_post_processors
from lerobot.policies.act.modeling_act import ACTPolicy

from harness import HERE, evaluate, make_break
import app

ckpt = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "base" else app.REPO
n = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 20
policy = ACTPolicy.from_pretrained(ckpt).to(app.device).eval()
policy.config.device = app.device
STEPS = int(os.environ.get("ACT_STEPS", policy.config.n_action_steps))  # replan every STEPS actions (100 = open loop)
policy.config.n_action_steps = STEPS
pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=app.REPO,
                                     preprocessor_overrides={"device_processor": {"device": app.device}})
rng = np.random.default_rng(5)
tests_file = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith(".jsonl") else None
if tests_file:  # a client's test suite from the export: seed + held cube position
    cases = [json.loads(line) for line in open(tests_file) if line.strip()]
    cases = [(c["seed"], {k: c[k] for k in ("step", "hold", "x", "y")}) for c in cases]
else:
    cases = [(5000 + i, make_break(rng)) for i in range(n)]
n = len(cases)
wins, rows = 0, []
for i, (seed, brk) in enumerate(cases):
    t0 = time.time()
    ok = evaluate(policy, pre, post, seed, brk)
    wins += ok
    rows.append({"seed": seed, "break": brk, "success": ok})
    print(f"seed {seed} {'OK  ' if ok else 'FAIL'} {time.time() - t0:.0f}s  running {wins}/{i + 1}", flush=True)
name = ("base" if ckpt == app.REPO else "finetuned") + (f"_replan{STEPS}" if STEPS != 100 else "")
(HERE / f"eval_{name}.json").write_text(json.dumps({"model": ckpt, "success": wins, "n": n, "rows": rows}, indent=1))
print(f"{name}: {wins}/{n} under held-out breaks")
