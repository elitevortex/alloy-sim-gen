"""Export the game's breaks and rescues as Antioch scenario cases, plus the policy weights as plain numpy.

usage: python export_antioch.py [models/hf_dqn_1hz]
writes antioch_cases/cases.json and antioch_cases/policy_<name>.npz
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np

from common import HERE, LIVE_SIM_HZ, load_model

model_path = sys.argv[1] if len(sys.argv) > 1 else "models/hf_dqn_1hz"
OUT = HERE / "antioch_cases"
OUT.mkdir(exist_ok=True)

model, cfg, decide_every = load_model(model_path)
linear = [m for m in model.q_net.q_net if hasattr(m, "weight")]
weights = OUT / f"policy_{Path(model_path).name}.npz"
np.savez(weights, **{f"w{i}": m.weight.detach().numpy() for i, m in enumerate(linear)},
         **{f"b{i}": m.bias.detach().numpy() for i, m in enumerate(linear)})

cases = []
for i, line in enumerate((HERE / "data" / "breaks.jsonl").read_text().splitlines()):
    b = json.loads(line)
    if b.get("model") != model_path:
        continue
    kinds = "+".join(a["type"] for a in b["attacks"]) or "none"
    has_log = bool(b.get("log")) and b["reason"] == "crash"
    cases.append({"id": f"break-{i:02d}-{kinds}", "kind": "break", "seed": b["seed"], "attacks": b["attacks"],
                  "log": b.get("log") if has_log else None, "end_step": b["step"] + 1, "reason": b["reason"],
                  "modes": ["policy", "recorded"] if has_log else ["policy"],
                  # the live game saw the policy crash; after a takeover the policy's own outcome was never observed
                  "expected": {"policy": {"crashed": True} if b["reason"] == "crash" else None,
                               "recorded": {"crashed": True}}})
for path in sorted(glob.glob(str(HERE / "data" / "rescue_*.npz"))):
    d = np.load(path)
    if "log" not in d or str(d["model"]) != model_path:
        continue  # recorded before the game logged decision steps; it cannot replay exactly
    attacks = json.loads(str(d["attacks"]))
    kinds = "+".join(a["type"] for a in attacks) or "none"
    cases.append({"id": f"rescue-{Path(path).stem.split('_')[-1]}-{kinds}", "kind": "rescue", "seed": int(d["seed"]),
                  "attacks": attacks, "log": json.loads(str(d["log"])), "end_step": int(d["end_step"]),
                  "reason": "rescued", "modes": ["recorded", "policy"],
                  "expected": {"recorded": {"crashed": False}, "policy": None},
                  "demo": {"obs_shape": list(d["obs"].shape), "decisions": int(len(d["action"]))}})

spec = {"policy": {"name": model_path, "weights": f"antioch_cases/{weights.name}", "env": cfg,
                   "decide_every": decide_every, "sim_hz": LIVE_SIM_HZ},
        "horizon_steps": 30 * LIVE_SIM_HZ, "cases": cases}
(OUT / "cases.json").write_text(json.dumps(spec, indent=1))
print(f"wrote {len(cases)} cases ({sum(c['kind'] == 'break' for c in cases)} breaks, "
      f"{sum(c['kind'] == 'rescue' for c in cases)} rescues) and {weights.name}")
