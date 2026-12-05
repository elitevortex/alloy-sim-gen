# Gremlin & Guardian: Driver

The driving version of Gremlin & Guardian. It shows that the method also works outside robot arms.

A learned driving policy drives live in a highway sim. Gremlins break it. Each break saves as a test case that replays exactly. Guardians take the wheel and rescue it. Each rescue saves as a recovery demo in the policy's own observation and action space. The output is a dataset: failure cases to test against, and human recovery demos to train on.

## Run it

```bash
cd driver
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python highway-env stable-baselines3 aiohttp torch
.venv/bin/python app.py   # http://localhost:8790, driver models/hf_dqn_2hz
```

## Play

- **Gremlin.** Click the road ahead to drop a cone (a ghost cone shows where it lands). Press **B** to brake-check the car ahead. Press **C** to make a car cut in. Keys **1** to **9** fire every attack: cone, brake check, cut-in, roadworks (three cones close the lane), stalled car, loose tyre (it rolls across the road), wrong-way driver, surprise (the server picks one), T-rex (it walks across the road), and, on key **0**, Triple T (a wooden log figure that runs across the road, 55 energy). Attacks cost energy: cone 30, brake check 45, cut-in 60, roadworks 50, stalled car 40, loose tyre 45, wrong-way driver 70, T-rex 80, surprise 30. Press **V** to swap the views: the Isaac Sim picture fills the screen and the game goes small. Energy starts at 60, fills at 9 per second and stops at 100.
- **Guardian.** Press **T** (or any steering key) to take the wheel. **A / D** or the arrow keys change lane. **W / S** speed up or slow down. **H** hands the wheel back. Survive to the end of the 30 s run to save the rescue.
- **Score.** Each attack gets a verdict. WASTED: the car crashed. If the policy drove, the gremlin scores and the break saves. DODGED: the policy still drives 5 s later (or passed the cone), the driver scores. SAVED: the same, with a guardian at the wheel, the guardian scores.
- **What the policy sees.** The panel at the bottom right shows the policy's real input at each decision: its own car and the 4 nearest objects, as positions and speeds. Solid shapes are in the observation. Outlines exist in the sim but the policy cannot see them. The bars show the policy's Q-value for each of its 5 actions, scaled between the lowest and the highest. While a guardian drives, the panel shows what the policy would choose.
- **R** restarts the run at once and saves nothing. **M** turns sound off.

## What is real

| Part | Status |
|---|---|
| Driving policy | Real and learned. Pretrained SB3 DQN from Hugging Face, `manuelFabiano/highway-fast-v0` (MLP 256x256, gamma 0.9, 460k steps on clean `highway-fast-v0` traffic). No gremlins and no recovery data in its training. We load only its raw weights (`torch.load(weights_only=True)`) into a fresh DQN, so none of its pickled data runs. The upload has no model card, so we infer its config (5x5 kinematics observation, 1 decision per second) from its saved spaces. The demo runs the same weights at 2 decisions per second (`hf_dqn_2hz`), which makes the driver harder to break (see Numbers). |
| Sim | Real. highway-env 3-lane highway, kinematic bicycle model, IDM traffic. The server is the single source of truth. |
| Browser view | Real poses. Three.js draws every car and cone from the sim's own (x, y, heading), streamed at 20 Hz and interpolated. The car model, trees, rails, lamps, hills, smoke and sound are decoration. |
| Breaks | Real. `data/breaks.jsonl` stores seed, attacks with sim step, break step and reason. `replay.py` replays them with no human and reproduces the crash. |
| Rescues | Real. `data/rescue_*.npz` stores the kinematics observation the policy sees (5x5 for the demo policy) and the guardian's action for every decision while the guardian drives. |

## What is simplified or mocked

- **Meta-actions, not raw steering.** The policy and the guardian both choose from 5 meta-actions (lane left, lane right, faster, slower, hold). The policy decides twice a second. A guardian key press acts at once. highway-env's low-level controller turns them into steering and throttle. We chose this so rescue data lands in the exact action space the policy uses.
- **Traffic cars do not collide with each other.** This is highway-env's `highway-fast` default. Only the ego car checks collisions.
- **Gremlin attacks are scripted effects** triggered by the player: a cone obstacle, a lead car that drops 10 m/s and holds 0 target speed, and an IDM car spawned 9 m ahead in the next lane that steers into the ego lane.
- **A takeover saves the attack as a candidate test case** (reason `takeover`). The game never saw what the policy would have done, so the replay decides. In one case so far the policy survives on its own.
- **Every car uses one downloaded model.** `assets/ferrari.glb` is the three.js example asset (Ferrari 458 Italia by vicent091036, CC BY), with a different paint per car. highway-env has no vehicle meshes. Collisions use highway-env's 5 m by 2 m boxes, not the model.
- **The curves and hills are only in the picture.** The sim road is straight. The page shifts every vertex sideways and up in the shaders, by a function of its position along the road. Sim coordinates, the saved data, the policy panel and the Isaac view all stay straight. We chose this because the policy trained on a straight highway, and a curved sim road would change what it sees.
- **The new obstacles are real sim objects.** Roadworks are highway-env obstacles. The stalled car, the loose tyre, the wrong-way driver and the T-rex are plain kinematic vehicles with no driver. The policy sees them and can crash into them. The tyre's collision box is 1.4 m square. The T-rex is scripted: it walks in a straight line at 3 m/s with a 5 m by 2.2 m collision box. Its model and walk animation are `assets/trex.glb` (T-Rex by Quaternius, CC0, from poly.pizza). In the Isaac Sim mirror it shows as a gremlin-coloured box. Triple T is scripted the same way: a straight run at 6 m/s with a 1.6 m square collision box. Its model is `assets/triplet.glb` ("Tung Tung Tung Sahur" by CalinnHotCake, CC BY 3.0, from poly.pizza). The hop is scripted in `index.html`. Open the game with `?replay=<n>` to replay saved case n (line n of `data/breaks.jsonl`) in the 3D view with no controls.
- **Game feel is presentation only.** A crash turns the picture grey and shows WASTED. The slow motion after a crash (the server steps the sim at one third speed for 0.8 s), the crash camera, the shake, the smoke and the synthesized sounds do not change the physics or the saved data.
- **Energy and verdicts are game rules, not sim facts.** A DODGED verdict means the car still drove 5 s after the attack. It is not proof that the policy is safe.

## Files

- `app.py`: aiohttp server, sim loop, WebSocket, gremlin and guardian handling, saving.
- `index.html`: Three.js view, HUD, sound and controls.
- `assets/ferrari.glb`: the downloaded car model.
- `assets/trex.glb`: the downloaded T-rex model.
- `assets/wasted.png`: the crash word, a picture set in Pricedown Black by Typodermic Fonts (free desktop licence). The font file is not in the repo.
- `gremlins.py`: the three attacks, shared by the server and the replay.
- `common.py`: one env config for training, play and replay.
- `train_vec.py`: our own DQN / PPO training. Our 30 to 40 minute runs drove worse than the downloaded model, so the demo does not use them.
- `export_antioch.py`, `antioch_core.py`, `antioch_scenario.py`, `antioch_cases/`: the Antioch mapping (see below).
- `antioch_live.py`: the live Isaac Sim mirror of the game.
- `replay.py`: crash rate of any model on all saved breaks, or in clean traffic with `--clean N`.

## Antioch: the same episodes, 1:1, as scenario cases

The Three.js page is the game. The data it produces is meant for simulation labs, so every saved break and rescue also exists as an Antioch scenario case. A lab reruns it in Isaac Sim with one command.

- `export_antioch.py` turns `data/` into `antioch_cases/cases.json` (seed, attacks with sim steps, the full action log, what the live game observed) and `antioch_cases/policy_*.npz` (the DQN weights as plain numpy).
- `antioch_core.py` reruns an episode exactly: the same highway-env physics, seed, attacks, and policy weights. It needs no Isaac and no stable-baselines3, so it runs on a laptop and inside the Antioch image.
- `antioch_scenario.py` is the Antioch scenario `driver_replay`. It declares one case per break or rescue with typed parameters (`case`, `mode`). Each step it poses every car and cone as a USD prim in Isaac Sim, and logs vehicle boxes, ego speed and lane to Rerun telemetry. Each run saves a video, `states.jsonl.gz` (every vehicle pose per 0.05 s step), results, and two checks.

### Live mirror

`antioch_live.py` shows the game live in Isaac Sim. It runs in the Antioch session, reads the game's own 20 Hz WebSocket, and poses one prim per car and cone. Watch it in Antioch Mission Control next to the game page. The game server stays the only physics. The cloud reaches the game through a public tunnel:

```bash
cloudflared tunnel --url http://localhost:8790          # prints https://<name>.trycloudflare.com
uv run antioch service exec --stream -- python driver/antioch_live.py wss://<name>.trycloudflare.com/ws
```

The mirror also sends its Isaac Sim viewport back to the game server about 10 times a second, as JPEG pictures on the same WebSocket. The game page shows them at the bottom right, above the policy panel, so one page shows the game and the Isaac view side by side. The panel hides itself when no mirror runs. The mirror is a view only: it saves no data.

Two modes per case:

- `policy`: the policy drives alone under the recorded attacks. This is the test case. A break fails the check "ego survives the run" until a better policy passes it.
- `recorded`: the recorded action log drives, guardian decisions included. This replays what happened live, for example a rescue.

The check "replay matches the live game" proves the mapping is 1:1. It compares the replay's outcome with what the live game observed.

**What is exact:** physics, seed, traffic, attack timing, policy weights, every decision, every pose.

**What is not:** Isaac Sim does not simulate the car dynamics. highway-env is the physics, and Isaac holds the poses (kinematic). The cars are boxes. A takeover hides what the policy would have done, so those cases have no live outcome to compare with; the replay decides.

**Verified so far (locally, `python antioch_core.py`):** 31 of 31 outcomes the live game observed match the replay (30 crashes, 1 rescue). The numpy policy picks the same action as stable-baselines3 on 200 of 200 random observations. `antioch scenario collect --paths driver --all-cases` finds 34 runs.

**Run on Antioch (cloud Isaac Sim).** `break-01-cone` in mode `policy`: the check "replay matches the live game" passes (crashed at 1.95 s, as the live game recorded) and "ego survives the run" fails, which is the point of a break. The run saved `replay.mp4` (the Isaac Sim viewport), `states.jsonl.gz` and Rerun telemetry: https://console.antioch.com/scenarios/241ac90e31c7479294b57cd9b11e211a

Five more cases ran the same way. In every run the outcome equals the local replay.

| Case | Mode | Result on Antioch | Run |
|---|---|---|---|
| `break-05-cutin` | policy | crashed at 1.35 s | `2b2b183ea7d64496a26bed5fa1e1e16b` |
| `break-09-brake` | policy | crashed at 2.55 s | `29732129c65e435a849550a0d9542bfe` |
| `break-04-brake+cutin` | policy | crashed at 20.90 s | `798837901dca4ddabbde0e368da7df5d` |
| `rescue-5-brake` | recorded | survived, guardian decisions replayed | `2574aa3964594146870a495f99470a38` |
| `rescue-5-brake` | policy | survived without the guardian | `fef8198c183048e89ccadcc5f6a3a593` |

The other 28 cases then ran in one batch (31 minutes, one session). All 34 runs are now on Antioch. The check "replay matches the live game" failed in none of them. In 31 runs the policy crashes. In 3 runs the car survives: the rescue in both modes, and 1 of the 2 takeover cases, where the policy survives on its own. Every one of these outcomes equals the local replay. The Isaac view is plain: grey road, box cars, no scenery. The cases are for the 1 Hz driver (`hf_dqn_1hz`), which most saved breaks were found against. Run `python export_antioch.py models/hf_dqn_2hz` to export the 2 Hz breaks instead.

Running needs one manifest change outside this folder, in the repo's `antioch.yaml` (done in this checkout; the file is gitignored):

```yaml
scenario_paths: [sim, driver]
# under services.sim.sync:
      - source: driver
        target: /workspace/project/driver
        exclude: ["models/**", "data/**", "index.html"]
```

Then:

```bash
uv run antioch scenario run driver_replay --all-cases
```

The stock image has no highway-env. The scenario installs `highway-env==1.12.2` and `imageio-ffmpeg` beside the run on first use. A `RUN uv pip install --system highway-env==1.12.2` line in the Dockerfile is the cleaner fix.

One rescue in the snapshot (`rescue-5-brake`) was played by Claude through the game's WebSocket with a scripted guardian, to have one rescue with the full action log. Rescues that people play from now on export the same way.

## Numbers

How hard is the driver to break? `python replay.py <models>` reruns every saved break with no human. The same weights survive more attacks when they decide more often:

| Driver | Survives saved breaks |
|---|---|
| `hf_dqn_1hz` (1 decision per second) | 0 of 27 (0%) |
| `hf_dqn_2hz` (2 per second, the demo driver) | 11 of 27 (41%) |
| `hf_dqn_4hz` (4 per second) | 12 of 28 (43%) |

The breaks were found against the 1 Hz driver, so this set is harder than fresh play. The model was trained at 1 Hz; running it at 2 Hz is outside its training setup, but it still drives clean traffic.

Clean traffic, no gremlins, 30 s runs, seeds 0 to 29, from `python replay.py --clean 30 <model>`:

| Policy | Crashes |
|---|---|
| Downloaded DQN (`hf_dqn_1hz`, used in the demo) | 4 / 30 (13%) |
| Our DQN, 30k steps (`dqn_base`) | 15 / 20 (75%) |
| Our DQN, 200k steps, gamma 0.9 (`dqn_g90`) | 20 / 30 (67%) |

Dataset from play on the demo policy (snapshot in `data/`):

- 10 breaks: 4 cone attacks, 4 cut-ins, 1 brake check, 1 brake check plus cut-in. 9 are crashes and 1 is a takeover.
- `python replay.py models/hf_dqn_1hz` crashes on 10 of 10 breaks with no human. Every break is a real, reproducible failure. This includes that takeover case.
- 1 rescue: 42 guardian decisions after a cut-in (6 lane left, 19 hold, 6 lane right, 7 faster, 4 slower).

## Data format

`data/breaks.jsonl`: one test case per line.

```json
{"seed": 93187, "sim_hz": 20, "attacks": [{"type": "cutin", "step": 17, "side": -1}],
 "step": 52, "reason": "crash", "episode": 6, "model": "models/hf_dqn_1hz"}
```

- `seed`: highway-env reset seed. It fixes the traffic.
- `attacks`: each gremlin action, with the sim step (20 steps per second) it happened at and its parameters.
- `step`, `reason`: when the run ended, and why (`crash`, or `takeover` when a guardian took the wheel and survived).

`data/rescue_<time>_<run>.npz`: one recovery demo.

- `obs`: float32 array (N, 5, 5). The exact kinematics observation the policy sees at each guardian decision. Rows are the ego car and the 4 nearest cars. Columns are presence, x, y, vx, vy.
- `action`: int array (N,). The guardian's meta-action: 0 lane left, 1 hold, 2 lane right, 3 faster, 4 slower. A decision with no key press records as hold.
- `step`: the sim step of each guardian decision.
- `seed`, `attacks`, `log`, `end_step`: the run that this rescue came from. `log` is every decision in the run as [step, actor, action]; it replays the run exactly. Breaks carry the same `log`.

These pairs are in the policy's own observation and action space. A DAgger-style fine-tune can use them as they are.

Earlier tests on our own weaker policy are kept out of this snapshot.

## AI tools used

- Claude Code (Claude Opus 5.5 and Claude Fable 5.2) wrote the code, trained and compared policies, found the pretrained model and drove the browser to test it.
- OpenAI Codex CLI (GPT-6 Astra) rewrote the scenery of the Three.js view: sky, clouds, terrain, trees, road surface, rails and gantries. Claude checked the result in the browser.
