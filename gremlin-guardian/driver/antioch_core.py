"""Exact replay of a Gremlin & Guardian driving episode, with no Isaac and no stable-baselines3.

The same highway-env physics, the same seed, the same gremlin attacks at the same sim steps, and the same
policy weights (a numpy forward pass of the DQN Q-network) as the live game. The Antioch scenario renders
these states in Isaac Sim; this module also runs on a laptop to prove the replay matches the game.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import ACTIONS, LIVE_SIM_HZ, make_env
from gremlins import ATTACKS

HERE = Path(__file__).parent
CASES = HERE / "antioch_cases" / "cases.json"


class NumpyPolicy:
    """Q-network forward pass: Linear-ReLU-Linear-ReLU-Linear on the flattened kinematics observation."""

    def __init__(self, path: Path):
        w = np.load(path)
        self.layers = [(w[f"w{i}"], w[f"b{i}"]) for i in range(3)]

    def __call__(self, obs: np.ndarray) -> int:
        x = obs.reshape(-1).astype(np.float32)
        for i, (weight, bias) in enumerate(self.layers):
            x = weight @ x + bias
            if i < 2:
                x = np.maximum(x, 0)
        return int(np.argmax(x))


def load_spec(path: Path = CASES) -> dict:
    return json.loads(path.read_text())


def episode(spec: dict, case: dict, mode: str):
    """Yield one state dict per sim step.

    mode "policy": the policy drives alone under the recorded attacks (the test case).
    mode "recorded": the recorded action log drives, guardian decisions included (what happened live).
    """
    pol = spec["policy"]
    policy = NumpyPolicy(HERE / pol["weights"])
    env = make_env(sim_hz=LIVE_SIM_HZ, **pol["env"])
    u = env.unwrapped
    env.reset(seed=case["seed"])
    marked: set[int] = set()
    attacks: dict[int, list] = {}
    for a in case["attacks"]:
        attacks.setdefault(a["step"], []).append(a)
    log = {}
    for step, actor, action in case.get("log") or []:
        log.setdefault(step, []).append((actor, action))
    if mode == "recorded" and not log:
        raise ValueError(f"case {case['id']} has no recorded action log")
    ids: dict[int, int] = {}
    action, actor = 1, "POLICY"
    horizon = case["end_step"] if mode == "recorded" else spec["horizon_steps"]
    for t in range(horizon):
        for a in attacks.get(t, []):
            ATTACKS[a["type"]](u, a, marked)
        if mode == "recorded":
            for actor, action in log.get(t, []):
                u.action_type.act(action)
        elif t % pol["decide_every"] == 0:
            action, actor = policy(u.observation_type.observe()), "POLICY"
            u.action_type.act(action)
        u.road.act()
        u.road.step(1 / LIVE_SIM_HZ)
        u.steps += 1
        car = u.vehicle
        vehicles = []
        for v in u.road.vehicles:
            key = ids.setdefault(id(v), len(ids))
            role = "ego" if v is car else "gremlin" if id(v) in marked else "traffic"
            vehicles.append({"id": key, "role": role, "x": float(v.position[0]), "y": float(v.position[1]),
                             "heading": float(v.heading), "speed": float(v.speed), "crashed": bool(v.crashed)})
        crashed = bool(car.crashed or not car.on_road)
        yield {"step": t + 1, "t": (t + 1) / LIVE_SIM_HZ, "actor": actor, "action": ACTIONS[action],
               "lane": int(car.lane_index[2]), "vehicles": vehicles,
               "cones": [[float(o.position[0]), float(o.position[1])] for o in u.road.objects], "crashed": crashed}
        if crashed:
            return


def outcome(spec: dict, case: dict, mode: str) -> dict:
    last = None
    for last in episode(spec, case, mode):
        pass
    return {"crashed": last["crashed"], "end_step": last["step"]}


if __name__ == "__main__":  # local check: every case's replay against what the game recorded
    spec = load_spec()
    for c in spec["cases"]:
        for mode in c["modes"]:
            got = outcome(spec, c, mode)
            want = c["expected"].get(mode)
            tag = "NEW" if want is None else "OK" if got["crashed"] == want["crashed"] else "MISMATCH"
            print(f"{tag:<8} {c['id']:<28} {mode:<9} crashed={got['crashed']} at step {got['end_step']} "
                  f"(live game: {'not observed' if want is None else 'crashed=' + str(want['crashed'])})")
