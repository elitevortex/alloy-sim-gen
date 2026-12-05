"""Replay every saved break against a policy, with no human in the loop. Prints the crash rate.

usage: python replay.py models/dqn_base [models/dqn_guarded ...]
"""

import json
import sys
from pathlib import Path

from common import LIVE_SIM_HZ, load_model, make_env
from gremlins import ATTACKS

HERE = Path(__file__).parent


def run_case(model, env, case, decide_every, horizon_s=30):
    u = env.unwrapped
    env.reset(seed=case["seed"])
    marked = set()
    by_step: dict[int, list] = {}
    for a in case["attacks"]:
        by_step.setdefault(a["step"], []).append(a)
    for t in range(horizon_s * LIVE_SIM_HZ):
        for a in by_step.get(t, []):
            ATTACKS[a["type"]](u, a, marked)
        if t % decide_every == 0:
            action, _ = model.predict(u.observation_type.observe(), deterministic=True)
            u.action_type.act(int(action))
        u.road.act()
        u.road.step(1 / LIVE_SIM_HZ)
        u.steps += 1
        if u.vehicle.crashed or not u.vehicle.on_road:
            return True
    return False


def load_cases():
    path = HERE / "data" / "breaks.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def crash_rate(model_path, cases):
    model, cfg, decide_every = load_model(model_path)
    env = make_env(sim_hz=LIVE_SIM_HZ, **cfg)
    crashes = [run_case(model, env, c, decide_every) for c in cases]
    return sum(crashes), crashes


if __name__ == "__main__":
    if sys.argv[1:2] == ["--clean"]:  # crash rate in clean traffic: no attacks, seeds 0..n-1
        n = int(sys.argv[2])
        for path in sys.argv[3:]:
            k, _ = crash_rate(path, [{"seed": s, "attacks": []} for s in range(n)])
            print(f"{path}: crashed in {k}/{n} clean runs")
        sys.exit()
    cases = load_cases()
    for path in sys.argv[1:] or ["models/dqn_base"]:
        n, per_case = crash_rate(path, cases)
        print(f"{path}: crashed on {n}/{len(cases)} saved breaks ({100 * n / max(1, len(cases)):.0f}%)  {per_case}")
