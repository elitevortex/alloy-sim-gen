# RoomBreaker

**Find the rooms that break a robot vacuum.** Furnish a room Sims-style, set a cat loose, or let an LLM red-team agent design rooms, until a lidar robot vacuum fails *fairly*. Every fair failure is saved as a replayable scenario, becomes a regression test on Antioch (Isaac Sim on cloud GPUs), and becomes training data for the next policy.

Home robots fail in the long tail: mirrors, glass doors, black furniture, socks, cables, pet mess, sofa gaps, cats. RoomBreaker turns finding those cases into a game, the way fuzzing and bug bounties do for software.

## Run it

```bash
uv run --no-project --with pygame-ce --with numpy python roomba/game.py
```

- Click a palette item, then the floor, to place it. Drag to move. Select an object and press **R** to rotate, **[ ]** to scale, **C** to recolour, **Del** to delete. Drag the robot to set its start.
- **Space** play/pause · **Tab** speed (1x/4x/16x) · **L** lidar overlay (green = real returns, red = phantom returns via a mirror).
- **Cat** behaviour: off, sleep, wander, chase, dart, patrol, or **you** (WASD, Shift to sprint).
- **Generate room** turns the prompt into a room. **Red-team x10** designs attack rooms, runs them headlessly and saves fair failures.
- **Failure library**: click to replay a failure exactly, then switch the robot policy and play to test the fix. **CI** replays every failure against a policy; **Train policy** searches the planner's parameters on the failures.

### LLM mode

Put `OPENAI_API_KEY=...` (and optionally `OPENAI_MODEL=...`, default `gpt-5-mini`) in `roomba/.env` (gitignored) and restart the game. Without a key it uses an offline keyword parser and a mutation fuzzer.

### Antioch / Isaac Sim

`sim/roomba_replay.py` turns every saved failure into cases (`scenario x {v1-baseline, v2-patched, trained}`). Each case rebuilds the room in Isaac Sim from the Kenney furniture meshes, replays the cat's recorded trajectory, runs the vacuum in closed loop with the same `roomba/core.py`, renders it with an RTX camera, and checks `vacuum avoids the failure`.

```bash
uv run antioch scenario collect                          # lists replay_vacuum_failure cases
uv run antioch scenario run replay_vacuum_failure --cases <scenario_id>-v1-baseline --no-stream
uv run antioch suite run roomba --no-stream              # every failure x policy
```

`antioch.example.yaml` syncs `roomba/` to the service. Verified on 2026-12-05: Lego failure, v1 FAIL (`ee027783b938478a86fe6121c643b949`), v2 PASS (`82a90d1ca2224d159c8df80afba96b3c`); Isaac RTX render (`8fffeecd365c42ad9c7b0c8a9ed7c2f2`).

## Fairness and root cause

A failure only counts if a reasonable robot could have avoided it: contact above 8 cm/s; a cat counts only if the robot drove into it after the cat was visible long enough to stop (it does not count if the cat rammed it). Each failure gets an automatic root cause from what the lidar actually hit: mirror reflection, glass pass-through, black-surface dropout, below the 9 cm lidar plane, overhang wedge (clearance between 9.0 and 9.6 cm), thin legs between beams, or no motion prediction.

## What is real, simplified or mocked

| Part | Status |
|---|---|
| Lidar | **Simplified** 2D model at 9 cm with hand-modelled mirror reflection, glass pass-through and black dropout; not a physical sensor simulation. RTX lidar in Isaac is future work. |
| Robot policy | Hand-written: boustrophedon coverage lanes + reactive heading selection (DWA-style) + bump/cliff reactions. Not learned. |
| v2-patched | **Hand-written** patch with **simulated** extra sensors (floor camera, front ToF), motion stop, bump memory, more cautious parameters. |
| Training | Cross-entropy parameter search over planner settings on the failure library (not RL; cannot add a missing sensor). |
| Isaac replay | Isaac renders the room and records it; sensing, decisions and collisions come from `roomba/core.py`, not PhysX or RTX sensors. |
| Localisation, collisions | Perfect localisation; geometric collisions. |
| Cat | Scripted behaviours with kinematic limits; replayed open-loop in CI. |

## Files

- `core.py`: deterministic sim (lidar model, planner, cat, judge, replay). Shared by the game, CI, training and Antioch.
- `game.py`: pygame isometric game. `llm.py`: OpenAI scene generation and red-team, with offline fallbacks. `train.py`: policy search.
- `scenarios/*.json`: saved failures (`roombreaker.scenario/v1`: scene, per-step robot and cat frames, verdict, lidar log).
- `assets/kenney/`: Kenney Furniture Kit isometric sprites, dimensions and JSON meshes. `tools/` regenerates them from the pack.

## Credits

- Furniture: [Kenney Furniture Kit](https://opengameart.org/content/furniture-kit), CC0.
- Built with Claude Code (Claude Opus 5.5).
