"""Train the vacuum's policy parameters on the failure library (black-box policy search).

Objective over every saved failure (replayed with the cat open-loop): +1 per failure avoided, + 0.5 x coverage, so a
robot that "passes" by standing still scores badly. Optimiser: a small cross-entropy method over the continuous
planner parameters; sensor hardware flags are kept from the base policy (training cannot fix a missing sensor).

CLI: uv run --no-project --with numpy python roomba/train.py [--base v2-patched] [--gens 6]
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core  # noqa: E402

SPACE = {"v_max": (0.12, 0.35), "margin": (0.02, 0.12), "slow": (0.15, 0.8), "look": (0.12, 0.45),
         "motion_dist": (0.0, 1.2)}


def evaluate(args):
    params, specs = args
    score, passed = 0.0, 0
    for s in specs:
        env = core.replay(s, "trained", params)
        ok = env.failure is None
        passed += ok
        score += ok + 0.5 * env.coverage()
    return score / max(1, len(specs)), passed


def train(specs, base=None, gens=6, pop=10, cb=print, workers=4):
    base = dict(base or core.POLICIES["v2-patched"])
    keys = list(SPACE)
    mu = np.array([base[k] for k in keys], float)
    lo, hi = np.array([SPACE[k][0] for k in keys]), np.array([SPACE[k][1] for k in keys])
    sig = (hi - lo) * 0.25
    rng = np.random.default_rng(0)
    best, best_s, best_pass = dict(base), *evaluate((base, specs))
    cb(f"train: base passes {best_pass}/{len(specs)} (score {best_s:.2f})")
    with ProcessPoolExecutor(workers) as ex:
        for g in range(gens):
            cands = [np.clip(mu + sig * rng.standard_normal(len(keys)), lo, hi) for _ in range(pop)]
            ps = [{**base, **{k: float(v) for k, v in zip(keys, c)}} for c in cands]
            res = list(ex.map(evaluate, [(p, specs) for p in ps]))
            order = np.argsort([-r[0] for r in res])
            elite = np.array([cands[i] for i in order[: max(2, pop // 4)]])
            mu, sig = elite.mean(0), np.maximum(elite.std(0), (hi - lo) * 0.03)
            if res[order[0]][0] > best_s:
                best, (best_s, best_pass) = ps[order[0]], res[order[0]]
            cb(f"train gen {g + 1}/{gens}: best passes {best_pass}/{len(specs)} (score {best_s:.2f})")
    best = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in best.items()}
    return best, f"trained: passes {best_pass}/{len(specs)} failures (score {best_s:.2f})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="v2-patched")
    ap.add_argument("--gens", type=int, default=6)
    a = ap.parse_args()
    specs = core.load_failures()
    params, report = train(specs, core.POLICIES[a.base], a.gens)
    (core.HERE / "policies.json").write_text(json.dumps({"trained": params}, indent=1))
    print(report, params)
