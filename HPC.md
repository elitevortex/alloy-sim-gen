# Compute: Antioch cloud GPUs

Antioch runs Isaac Sim 6.0.1 and Isaac Lab 3.0 on cloud RTX Pro GPUs; no local GPU, Docker or Isaac install is needed. Sources: hackathon Discord (#antioch, #announcements) and the starter repo, as of 2026-12-05.

## Links

- Console (accept the Luma email invite first): https://console.antioch.com/?org_id=org_HnzN6KJUhcYpReO2
- Starter repo, which this repo's Antioch setup is ported from: https://github.com/antioch-robotics/alloy-hackathon
- Docs: https://console.antioch.com/docs/quickstart/welcome-to-antioch · LLM index: https://console.antioch.com/llms.txt

## Allocation and deadline

- 32 GPUs reserved, one per team, reallocated by organisers based on usage. Our team most likely shares one GPU slot: coordinate runs and release sessions when done. Ask in #antioch if we need more.
- Servers are in US Central and UK, so expect high latency from Sydney. Prefer async runs (below).
- Access is 4–6 Dec only; we keep our IP. **Export runs and push code to Git by Sun 6 Dec night.**

## One-time setup (each person)

Every collaborator needs their own console invite and login; credentials and `antioch.yaml` stay on each machine, never in this repo. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from this repo's root:

```bash
uv sync --locked
uv run python scripts/setup_project.py
uv run antioch auth login
uv run antioch auth switch --org org_HnzN6KJUhcYpReO2
uv run antioch auth whoami      # must show "Alloy Robotics Hackathon"
uv run antioch setup
uv run antioch scenario collect                        # should list falling_cube
uv run antioch scenario run falling_cube --no-stream   # smoke test on GPU
```

- `setup_project.py` writes a unique project ID to `antioch.yaml` per checkout, so each person's runs are a separate console project. It is gitignored; do not commit it.
- `antioch setup` installs agent skills and MCP config (Isaac 6 docs, URDF→USD conversion) for Claude Code / Codex into gitignored `.claude/`, `.agents/`, `.codex/` and `.mcp.json`. Rerun it after dependency changes. Run it after `setup_project.py`; without `antioch.yaml` it may also write a `hello.py`.
- It also adds a `[[tool.uv.index]]` block named `antioch` (`https://packages.antioch.com/simple/`, Antioch's private package index) to the tracked `pyproject.toml`, once it has stored your index token. Do not commit that change: the SDK's own source notes that an index uv cannot sign in to fails installs with a 401, so it would break anyone who has not yet run setup. `uv.lock` is not touched on the prod deployment, and `uv sync --locked` still works with the block present. It does not touch `CLAUDE.md` or `AGENTS.md`. (Checked with `--dry-run` on SDK 0.6.21 and by reading its source.)
- If uv fails with `invalid peer certificate: UnknownIssuer`, add `--native-tls` (or set `UV_NATIVE_TLS=1`).

## Running

```bash
uv run antioch scenario run <name> --no-stream   # async run; preferred over live sessions
uv run antioch session release SESSION_ID        # free an idle GPU
uv run antioch scenario download RUN_ID          # export results
```

- `--detach` is the other async option; `--session SESSION_ID` reuses an existing session. Flags are from Discord and not yet tested by us; check `uv run antioch <cmd> --help`.
- Inspect a run in the console under **Scenarios** by its run ID. The first build and startup take a few minutes.
- Verified 2026-12-05 (`falling_cube` passed in 21.8 s after about 2 min waiting for a session): `whoami` reports **max parallel sessions 1**. After a `--no-stream` run, the session stays idle and is retired automatically about 5 min later (`antioch session list` shows when). Release it sooner if a teammate is waiting.
- Scenarios live in `sim/` (`scenario_paths` and the sync list in `antioch.example.yaml`). Only `sim/` is synced to the GPU; code elsewhere must be added to the sync list. Keep simulator imports inside scenario functions, or local discovery breaks.

## Repo layout and versions

- Ported from starter commit `6bf6362`: `pyproject.toml`, `uv.lock`, `.python-version`, `Dockerfile`, `.dockerignore`, `.gitignore`, `antioch.example.yaml`, `scripts/setup_project.py`, `sim/smoke.py`. `pyproject.toml` and `uv.lock` are unmodified (project name stays `alloy-hackathon`), so starter pin updates can be copied over directly.
- Dropped: SO-101 code (`so101/`, `examples/`, teleop port), tests, CI and starter docs. Recover from the starter if we use SO-101 hardware.
- SDK `antioch-sim[isaac-sim]==0.6.21`, Python 3.12; engine image `antioch-engine/isaac-sim-6.0.1:0.5.748` (`Dockerfile`). The Discord claim that the SDK pin is 0.5.748 is wrong; that is the engine image.
- `.gitignore` excludes USD/URDF/mesh files, model weights, `data/` and `outputs/`. Generated scenes or assets will not be committed unless we add an explicit exception.
- Isaac Lab 3.0 requires a separate project set up with the console's Isaac Lab engine guide; this setup is Isaac Sim only.

## Assets

- Alloy catalog (22 assets): Console → Assets → Organization, browsed from the root rather than only `hackathon/`. 6 scenes (warehouse, factory, woodland, kitchen, hospital, Pondicherry), SO-101 and a 6-wheel delivery robot, warehouse kits, vials/cubes, and 6 articulated mechanisms.
- NVIDIA stock library: Isaac Sim 6.0.1 robots, scenes and props via native Isaac/USD URLs (not copied into the catalog).
- Own robot: an open-source URDF plus meshes. After `antioch setup`, ask a fresh agent session to convert it to USD and check scale, joints, collisions and physics.

## Prize: Best Use of Antioch

Judged asynchronously after the event. Criteria: a full sense–think–act loop in sim, plus training or evaluating policies in Antioch; sim-to-real on hardware is a bonus. Prize: 100 GPU hours (2 concurrent GPUs), a 30-min session with the Antioch CTO, a certificate and a social spotlight.

## Help

Ask in #antioch (Alex Langshur, David van Vliet, Maisam Pyarali). Include the run/session ID, SDK version, command, asset and error. Never post tokens.
