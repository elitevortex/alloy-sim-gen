"""Train the base driving policy on clean highway traffic (no gremlins, no recovery data).

usage: python train_vec.py <steps> <out> <algo dqn|ppo> <gamma> '<env overrides json>'
"""

import json
import sys

from stable_baselines3 import DQN, PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from common import HERE, make_env

if __name__ == "__main__":
    steps, out, algo, gamma = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
    overrides = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
    (HERE / f"{out}.json").write_text(json.dumps(overrides))
    env = make_vec_env(make_env, n_envs=6, vec_env_cls=SubprocVecEnv, env_kwargs=overrides)
    if algo == "ppo":
        model = PPO("MlpPolicy", env, policy_kwargs={"net_arch": [256, 256]}, n_steps=256, batch_size=128,
                    n_epochs=10, learning_rate=5e-4, gamma=gamma, verbose=1, seed=2)
    else:
        model = DQN("MlpPolicy", env, policy_kwargs={"net_arch": [256, 256]}, learning_rate=5e-4, buffer_size=50000,
                    learning_starts=1000, batch_size=64, gamma=gamma, train_freq=1, gradient_steps=3,
                    target_update_interval=50, exploration_fraction=0.5, verbose=1, seed=1)
    model.learn(total_timesteps=steps, log_interval=200 if algo == "dqn" else 5)
    model.save(HERE / out)
    print(f"saved {out}.zip")
