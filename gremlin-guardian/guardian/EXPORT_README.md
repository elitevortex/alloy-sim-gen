# Gremlin & Guardian data export

Everything players produced against the policy `lerobot/act_aloha_sim_transfer_cube_human` in the gym-aloha `AlohaTransferCube-v0` sim.

## Contents

- `lerobot/gremlin_guardian/`: a LeRobot dataset (v3, 50 fps). It holds every episode: clean runs, breaks, recoveries and rescues.
  - `observation.images.top`: the top camera (480 by 640), the same input the policy uses.
  - `observation.state`: 14 joint positions.
  - `action`: the 14 joint targets that were actually executed.
  - `intervention`: 1.0 where a guardian (human or scripted expert) was in control, 0.0 where the policy was.
  - `task`: names the episode kind, for example "transfer the cube (attacked, rescued by a guardian)".
- `catalog.jsonl`: one line per episode, with its kind, success, seed, attacks (step and position), the stage reached, the frame count, and the frame where intervention started.
- `tests.jsonl`: one replayable test per break. Fields: seed, step, hold, x, y. Reset the env with the seed, run the policy, and at `step` hold the cube at (x, y, 0.05) for `hold` steps. Pass means the transfer completes with the cube in the air.

## Retrain

Load the dataset like any LeRobot dataset:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("local/gremlin_guardian", root="lerobot/gremlin_guardian")
```

Then fine-tune your policy on it with `lerobot-train`, or with your own loop. For HG-DAgger-style training, mix these episodes with your original demos. You can weight the `intervention == 1` frames or train on them only.

Score a checkpoint on the test suite with `finetune/eval_breaks.py <checkpoint> tests.jsonl` from the Gremlin & Guardian repo.

## Caveats

- Rescues are executed by a scripted expert that a player starts. Its grasp uses a magnet assist (mocked contact), so the gripper-closing frames of rescues do not reflect real contact physics. Our first fine-tune on all rescue frames regressed from 4/20 to 0/20 for this reason. Filter or down-weight the grasp phase.
- Test cases replay a break as "hold the cube at the drop point from the grab step", not the exact drag path.
