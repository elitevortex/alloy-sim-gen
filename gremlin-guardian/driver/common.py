"""Shared env config so training, the live game, and evaluation see the same world.

Each model saves the env overrides it was trained with to models/<name>.json; play and replay load them.
"""

import json
from pathlib import Path

import gymnasium as gym
import highway_env  # noqa: F401

HERE = Path(__file__).parent
TRAIN_SIM_HZ = 10
LIVE_SIM_HZ = 20  # finer physics for smooth streaming; same decision rate as training

BASE = {
    "lanes_count": 3,
    "vehicles_count": 20,
    "duration": 30,
    "policy_frequency": 2,
    "observation": {"type": "Kinematics", "vehicles_count": 7, "see_behind": True},
}

ACTIONS = ["LANE_LEFT", "IDLE", "LANE_RIGHT", "FASTER", "SLOWER"]


def env_config(model_path):
    """Env overrides a model was trained with (empty for models trained before this existed)."""
    path = HERE / f"{model_path}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def make_env(sim_hz=TRAIN_SIM_HZ, **extra):
    return gym.make("highway-fast-v0", config={**BASE, "simulation_frequency": sim_hz, **extra})


def load_model(model_path):
    """Load a trained policy (DQN or PPO) and the env config and decision period it was trained with."""
    from stable_baselines3 import DQN, PPO

    cls = PPO if Path(model_path).name.startswith("ppo") else DQN
    model = cls.load(HERE / model_path, device="cpu")
    cfg = env_config(model_path)
    decide_every = LIVE_SIM_HZ // cfg.get("policy_frequency", BASE["policy_frequency"])
    return model, cfg, decide_every
