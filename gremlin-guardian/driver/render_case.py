"""Render one saved break as a video: python render_case.py <case index> <out.mp4>"""

import subprocess
import sys

from common import LIVE_SIM_HZ, load_model
from gremlins import ATTACKS
from replay import load_cases

case = load_cases()[int(sys.argv[1])]
model, cfg, decide_every = load_model(case.get("model", "models/hf_dqn_2hz"))
import gymnasium as gym
import highway_env  # noqa: F401
from common import BASE

env = gym.make("highway-fast-v0", render_mode="rgb_array", config={**BASE, "simulation_frequency": LIVE_SIM_HZ, **cfg,
               "screen_width": 960, "screen_height": 240, "scaling": 6.5, "offscreen_rendering": True})
u = env.unwrapped
env.reset(seed=case["seed"])
marked, ff = set(), None
by_step = {}
for a in case["attacks"]:
    by_step.setdefault(a["step"], []).append(a)
end = case.get("step", 600) + LIVE_SIM_HZ
for t in range(end):
    for a in by_step.get(t, []):
        ATTACKS[a["type"]](u, a, marked)
    if t % decide_every == 0:
        action, _ = model.predict(u.observation_type.observe(), deterministic=True)
        u.action_type.act(int(action))
    u.road.act()
    u.road.step(1 / LIVE_SIM_HZ)
    u.steps += 1
    frame = u.render()
    if ff is None:
        h, w = frame.shape[:2]
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(LIVE_SIM_HZ),
                               "-i", "-", "-pix_fmt", "yuv420p", "-movflags", "+faststart", sys.argv[2]], stdin=subprocess.PIPE)
    ff.stdin.write(frame.tobytes())
    if u.vehicle.crashed or not u.vehicle.on_road:
        for _ in range(LIVE_SIM_HZ):
            ff.stdin.write(frame.tobytes())
        break
ff.stdin.close()
ff.wait()
