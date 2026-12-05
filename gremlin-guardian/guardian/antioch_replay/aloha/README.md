# The same ALOHA robot, replayed in Isaac Sim

This folder shows two recorded game episodes in Isaac Sim on Antioch cloud GPUs, with the **same robot** as the game: the two-arm ALOHA from gym-aloha. The frames are real Isaac Sim renders from Antioch run `34c57b8d845048f897b4adc6e52af1a4`. The labels were added after the run.

This is playback. Isaac Sim draws the recorded motion. It does not compute the physics again, and it does not run the policy.

## The break (game episode 3)

![Break replay](break.gif)

1. The ACT policy starts the task.
2. At 2.60 s the gremlin grabs the cube and holds it at a new point until 3.58 s.
3. The policy does not react. It finishes its motion with empty hands.
4. The cube stays on the table. The run fails.

| The attack | Empty hands |
|---|---|
| ![Attack](break_attack.jpg) | ![Empty hands](break_empty_hands.jpg) |

## The rescue (game episode 5)

![Rescue replay](rescue.gif)

1. At 1.24 s the gremlin grabs the cube and holds it until 2.20 s.
2. At 2.60 s the guardian takes control of the right arm.
3. The right arm grasps the cube and carries it to the handover point. The left arm takes it.
4. The cube ends in the left gripper, 0.30 m above the table. The run succeeds.

| The attack | The guardian grasps the cube | The handover |
|---|---|---|
| ![Attack](rescue_attack.jpg) | ![Guardian grasp](rescue_guardian_grasp.jpg) | ![Handover](rescue_handover.jpg) |

`break.mp4` and `rescue.mp4` are the same clips at 25 frames per second.

## How it works

1. `build_data.py` reads a recorded episode from the game export. Each frame has 14 joint values.
2. It puts those joint values into the MuJoCo model of the game and asks MuJoCo for the world pose of every robot part. This is forward kinematics only.
3. It exports the MuJoCo meshes of the robot, the table and the cube.
4. `aloha_replay.py` builds those meshes in Isaac Sim. On each frame it sets each part to its pose and renders.

No robot file is imported and no joint is simulated in Isaac Sim. Each part is a mesh with a pose. This makes the geometry and the motion exact.

## What is 1:1 and what is not

| Item | Source | 1:1 |
|---|---|---|
| Robot geometry | The mesh data of the gym-aloha MuJoCo model (12 meshes, 22 robot parts) | Yes |
| Arm joint angles | `observation.state` of the recorded episode, all 12 arm joints | Yes. Error 0, they are the recorded values. |
| Gripper opening | The recorded gripper value, converted back to the two finger positions | Yes |
| Part poses | MuJoCo forward kinematics on the recorded joint values | Yes |
| Timing | Every second recorded frame (25 of 50 frames per second) | Yes, at half the frame rate |
| Table and cube size | The MuJoCo model | Yes |
| Cube path, break | A new MuJoCo run with the same seed, the recorded actions and the recorded attack | Yes. The new run agrees with the recording: joint error 0 and camera image error 0 on all checked frames. |
| Cube path, rescue | The same method | Close, not exact. See below. |
| Physics | Not computed in Isaac Sim | No. Playback only. |
| Policy | Not run in Isaac Sim | No. The motion is the recorded motion. |
| Colours, light, camera | Chosen for the render. The camera is near the game camera. | No |

### The cube path in the rescue

The game does not record the cube pose. `build_data.py` gets it from a new MuJoCo run of the episode.

- For the break, the new run is identical to the recording.
- For the rescue, the new run is identical until frame 293. Then the grasp contact makes it drift. The largest joint difference is 0.38 (gripper value) and 0.13 rad (arm joint).
- The arms in the replay do not use the new run. They use the recorded joint values, so the drift does not touch them.
- The cube uses the new run. While a gripper holds the cube, the replay keeps the cube at the same offset from the recorded gripper.
- The check: the top camera image of the new run differs from the recorded image by 0.17 of 255 on average, and by 1.14 of 255 at most, on 15 checked frames.

In the game, the rescue grasp is a magnet assist (mocked contact). The replay shows the result of that assist. It does not add or remove it.

## Files

- `build_data.py`: builds `aloha_replay.npz` from the game export.
- `aloha_replay.npz`: the meshes, the part poses for each frame and the episode facts (728 KB).
- `aloha_replay.py`: the Antioch scenario.
- `make_media.py`: adds the labels and builds the GIF, MP4 and still images.
- `break.gif`, `break.mp4`, `rescue.gif`, `rescue.mp4`, and the still images.

## Run it again

Build the data. Run this from `guardian/`. It needs the game's Python environment and the recorded episodes in `export/`:

```bash
MUJOCO_GL=glfw .venv/bin/python antioch_replay/aloha/build_data.py 3 5
```

The two numbers are the episode ids of a break and a rescue from `export/catalog.jsonl`.

Copy the scenario and the data into the Antioch project. Run this from the project root (`alloy-hackathon`):

```bash
cp guardian/antioch_replay/aloha/aloha_replay.py guardian/antioch_replay/aloha/aloha_replay.npz sim/
```

```bash
uv run antioch scenario run aloha_replay --timeout 8m
```

The run prints a run id. Download the frames:

```bash
uv run antioch scenario download <run id> -o /tmp/aloha
```

```bash
cd /tmp/aloha && tar xf frames.tar
```

Build the media (needs Pillow, NumPy and ffmpeg):

```bash
python guardian/antioch_replay/aloha/make_media.py /tmp/aloha
```
