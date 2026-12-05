# Antioch replay: game data inside Isaac Sim

This folder shows two recorded game episodes replayed in Isaac Sim on Antioch cloud GPUs. The frames are real Isaac Sim renders from Antioch run `b1ff1041168c4055adf5fe958e01aa13`. The labels were added after the run.

The game runs in MuJoCo with the ALOHA robot. Antioch runs Isaac Sim with an SO-101 arm. The replay moves the **scene events** across: where the cube starts, when the gremlin attacks, where the cube goes, when the guardian takes over, and how the episode ends.

## The break (game episode 3)

![Break replay](break.gif)

1. The policy moves the arm to the cube.
2. At 2.60 s the gremlin moves the cube to the recorded drop point (orange square).
3. The policy does not see the change. It closes on empty space and carries nothing to the goal (green square).
4. Result: failed. This agrees with the recorded episode.

| The attack | The policy finishes with empty hands |
|---|---|
| ![Attack](break_attack.jpg) | ![Empty hands](break_empty_hands.jpg) |

## The rescue (game episode 5)

![Rescue replay](rescue.gif)

1. At 1.24 s the gremlin moves the cube.
2. At 2.60 s the guardian takes control. The guardian controller follows the real cube position.
3. The guardian grasps the cube and puts it on the goal.
4. Result: success. This agrees with the recorded episode.

| The guardian grasps the cube | The cube is on the goal |
|---|---|
| ![Guardian grasp](rescue_guardian_grasp.jpg) | ![Placed](rescue_placed.jpg) |

`break.mp4` and `rescue.mp4` are the same clips at 20 frames per second.

## What is mapped and what is not

| Item | Source in the game data | In Isaac Sim | Mapped 1:1 |
|---|---|---|---|
| Cube start position | Env reset with the episode `seed` | Same point, scaled into the arena | Yes (scaled) |
| Attack time | `attacks[0].step` at 50 Hz | Same time in seconds | Yes |
| Attack hold time | `drop_step - step` | Same duration | Yes |
| Cube drop point | `attacks[0].drop` | Same point, scaled into the arena | Yes (scaled) |
| Guardian takeover time | `first_intervention` at 50 Hz | Same time in seconds | Yes |
| Outcome | `success` | The run checks that the outcome agrees | Yes |
| Robot joints and actions | 14 ALOHA joint values per frame | Not used. The SO-101 has 6 joints and a different shape. | No |
| Task | Hand the cube from the right arm to the left arm | Put the cube on the green goal | No (stand-in) |
| Grasp | Real contact (policy), magnet assist (rescue) | Magnet assist within 3 cm (mocked contact) | No |
| Episode length | 500 and 680 frames | The replay stops 1 s after the arm finishes | No |

The position map is one scale and one offset:

```
arena_xy = (aloha_xy - [0.10, 0.50]) * 0.4 + [0.21, 0.085]
```

The ALOHA cube area is 0.2 m wide. The SO-101 reach area is 0.08 m wide. The scale of 0.4 fits one into the other.

| Episode | Cube start (ALOHA) | Cube start (arena) | Drop point (ALOHA) | Drop point (arena) |
|---|---|---|---|---|
| 3 (break) | 0.077, 0.553 | 0.201, 0.106 | 0.200, 0.320 | 0.250, 0.013 |
| 5 (rescue) | 0.070, 0.588 | 0.198, 0.120 | 0.070, 0.450 | 0.198, 0.065 |

In the replay, the "policy" is a scripted controller that stops tracking the cube when the attack starts. This copies the failure of the real policy, which runs a 100-step action chunk and does not react. The "guardian" is the same controller with live cube tracking.

## Files

- `gg_replay.py`: the Antioch scenario. Copy it to `sim/` in the Antioch project.
- `gg_cases.json`: the two episodes as data, and the mapping. Copy it to `sim/`.
- `make_media.py`: adds the labels and builds the GIF, MP4 and still images.
- `break.gif`, `break.mp4`, `rescue.gif`, `rescue.mp4`, and four still images.

## Run it again

From the Antioch project root (`alloy-hackathon`):

```bash
cp guardian/antioch_replay/gg_replay.py guardian/antioch_replay/gg_cases.json sim/
```

```bash
uv run antioch scenario run gg_replay --timeout 6m
```

The run takes about 40 seconds. It prints a run id. Download the frames:

```bash
uv run antioch scenario download <run id> -o /tmp/gg
```

```bash
cd /tmp/gg && tar xf frames.tar
```

Build the media (needs Pillow and ffmpeg):

```bash
python guardian/antioch_replay/make_media.py /tmp/gg
```

To replay a different episode, add a case to `gg_cases.json`. Take `seed`, `attacks`, `first_intervention`, `frames` and `success` from `export/catalog.jsonl`. Get `cube_start` from an env reset with that seed.
