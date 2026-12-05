# Gremlin & Guardian

Robot policies trained on clean demos fail when the world changes. They have never seen a recovery. Gremlin & Guardian is a live game that turns people into a source of that missing data.

- **Gremlin:** break the robot mid-task. Each break is saved as a replayable test case.
- **Guardian:** take over and rescue it. Each rescue is saved as a recovery demonstration (HG-DAgger style).
- **Proof:** fine-tune the policy on the rescues and replay held-out breaks. Compare the success rate before and after.

## What is real

- **Policy:** `lerobot/act_aloha_sim_transfer_cube_human`, the pretrained ACT policy from LeRobot, unmodified. It runs live at 50 Hz on the robot's own camera image.
- **Physics:** MuJoCo, the gym-aloha `AlohaTransferCube-v0` task with two ViperX arms. The task: pick up the cube with the right arm and hand it to the left arm.
- **3D view:** Three.js draws the sim's own meshes at the sim's own poses every tick, 1:1. All physics and all data stay in the sim.
- **Data:** every episode the game plays (clean runs, breaks, rescues) is recorded with camera frames, joint state, action and a per-frame intervention flag. See [Data for training teams](#data-for-training-teams).
- **Fine-tune:** ACT trained on rescue frames mixed 50/50 with the original 50 human demos.

## What is mocked

- **Rescue controller:** a click starts a scripted expert, not a learned one. It sends the right arm home, grasps the cube along a measured grasp axis, carries it to the handover point, and the left arm takes it. The human decides when to intervene. Manual steering also exists (mouse, W/S, Space).
- **Grasp contact during a rescue:** a magnet assist. A closed gripper within about 4 cm of the cube holds it. The policy's own grasps and all evaluation runs use real contact physics, with no magnet.
- **Rescue reach:** the right arm can only rescue cubes in the right half of the table.

## Results

On 20 held-out breaks (seeds 5000+, policy alone, no magnet):

| Policy | Tasks finished |
|---|---|
| Pretrained ACT, open loop: replans every 100 actions (the model's default) | 4 / 20 |
| Same weights, replans every 25 actions (**used in the live game**) | 10 / 20 |
| Same weights, replans every 10 actions | 3 / 20 |
| Fine-tuned on 16 rescues (7,874 frames) + human demos, 300 steps | 0 / 20 |

Replanning every 25 actions makes the same policy survive half the attacks, with no training (`ACT_STEPS=25`, set in `app.py`). In the live game, early attacks usually fail and late attacks usually break it. A gremlin must find a real failure, and the page scores real breaks against attacks survived.

The fine-tune made the policy worse. Training loss fell from 1.37 to 0.58, so the policy did learn to copy the rescues. But the rescue grasps depend on the magnet assist. The policy copied grasps that miss under real contact physics. The lesson: rescue data must be physically real. The next run trains only on rescue frames that do not depend on the magnet (approach and carry).

## Data for training teams

Open `http://localhost:8788/data` (also linked from the game). It shows every episode, the outcome counts, the stage where the policy fails, and a filterable table. **Download export (.zip)** builds:

- `lerobot/gremlin_guardian/`: a LeRobot dataset (50 fps) with every episode. Features: `observation.images.top` (video), `observation.state`, `action`, `intervention` (1.0 where a guardian was in control), and a task string that names the outcome.
- `catalog.jsonl`: one line per episode (outcome, seed, attacks, stage reached, first intervention frame).
- `tests.jsonl`: every break as a replayable test. Score a checkpoint with `finetune/eval_breaks.py <ckpt> tests.jsonl`.
- `README.md`: how to load and retrain (see `guardian/EXPORT_README.md`).

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/gremlin_guardian", root="lerobot/gremlin_guardian")
```

Raw episodes are written to `guardian/export/` (not committed).

## Run it

```bash
cd guardian
python -m venv .venv && .venv/bin/pip install "lerobot[aloha]" aiohttp
MUJOCO_GL=glfw .venv/bin/python app.py      # http://localhost:8788
```

Pages: `/` is the hub, `/play` is the arm game, `/car` goes to the driver game (port 8790, or `CAR_URL`), `/recordings` plays any run again with the attack and takeover marked, `/data` shows the export format and the download. The arm game also plays on a phone: one finger drags the cube, two fingers move the camera.

Play: left-drag the red cube to break the run. Press `T` to take over, then click to rescue. Right-drag orbits the camera.

Fine-tune and evaluate:

```bash
cd guardian/finetune
MUJOCO_GL=glfw ../.venv/bin/python gen_rescues.py 24       # break + scripted rescue, seeds 1000+
../.venv/bin/python train.py 300 ckpt                      # rescue + human demos, 50/50
MUJOCO_GL=glfw ../.venv/bin/python eval_breaks.py base 20  # held-out breaks, seeds 5000+
MUJOCO_GL=glfw ../.venv/bin/python eval_breaks.py ckpt 20
```

## The same data inside Isaac Sim (Antioch)

`guardian/antioch_replay/` replays one recorded break and one recorded rescue in Isaac Sim on Antioch cloud GPUs. Cube positions, attack timing, takeover timing and the outcome are mapped from the game data. The robot is an SO-101 with a scripted controller, not the ALOHA policy. See [the replay README](guardian/antioch_replay/README.md).

![Break replayed in Isaac Sim](guardian/antioch_replay/break.gif)

## Driver: the same game on a self-driving car

`driver/` runs the method on a second domain. A pretrained DQN driving policy (`manuelFabiano/highway-fast-v0` on Hugging Face) drives live in highway-env. Gremlins drop cones, brake-check or cut in. Guardians take the wheel. Play produced 10 breaks and 1 rescue, and all 10 breaks crash again when replayed with no human. See `driver/README.md`.

## Antioch

`antioch-arena/sim/gremlin.py` runs the same game loop in Isaac Sim on Antioch cloud GPUs. It has an SO-101 arm, live attacks over a TCP tunnel, and episode results streamed to the page in `antioch-arena/web/`. To run it, copy the scenario into the project's `sim/`, declare a client-to-service port `teleop` (56321) on the `sim` service in `antioch.yaml`, run it with `--stream`, forward the port with `antioch service ports sim --bind sim.teleop=127.0.0.1:56321 --serve`, and start `web/server.py` (port 8787). That version proves the protocol works there. The learned policy and the fine-tune run in MuJoCo, because the pretrained ACT policy targets the ALOHA sim.

## AI tools used

- Claude Code (Claude Opus) wrote the code, ran the experiments and drove the browser checks.
- LeRobot pretrained ACT policy and the ALOHA human demo dataset from Hugging Face.
