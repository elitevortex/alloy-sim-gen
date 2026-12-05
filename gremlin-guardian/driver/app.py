"""Gremlin & Guardian, driving edition.

A learned DQN driving policy runs live in highway-env. Gremlins break it (cones, brake checks, cut-ins).
Guardians take the wheel to rescue it. Breaks are saved as replayable test cases (seed + attacks + step).
Rescues are saved as recovery demos (obs, action) in the policy's own observation and action space.
"""

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from aiohttp import WSMsgType, web
from common import ACTIONS, LIVE_SIM_HZ, load_model, make_env
from gremlins import ATTACKS

HERE = Path(__file__).parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/hf_dqn_2hz"
DT = 1 / LIVE_SIM_HZ
RUN_SECONDS = 30
COST = {"cone": 30, "brake": 45, "cutin": 60, "works": 50, "stall": 40, "tyre": 45, "wrongway": 70, "trex": 80, "triplet": 55, "surprise": 30}
KIND_ROLE = {"stall": 3, "tyre": 4, "wrongway": 5, "trex": 6, "triplet": 7}  # how the page draws gremlin vehicles; 2 is a plain gremlin car  # gremlin energy per attack, so spam does not win
ENERGY_MAX, ENERGY_START, ENERGY_PER_S = 100, 60, 9
DODGE_SECONDS = 5  # an attack counts as dodged when the car is still driving this long after it
SLOWMO_STEPS, SLOWMO = 16, 3.0  # the first 0.8 s after a crash plays at one third speed

model, ENV_CFG, DECIDE_EVERY = load_model(MODEL)
env = make_env(sim_hz=LIVE_SIM_HZ, **ENV_CFG)
u = env.unwrapped

clients: set[web.WebSocketResponse] = set()
inbox: asyncio.Queue = asyncio.Queue()
game = {"episode": 0, "seed": 0, "step": 0, "mode": "POLICY", "attacks": [], "rescued_by": None, "rescue": [], "log": [],
        "max": RUN_SECONDS * LIVE_SIM_HZ, "crash_at": None, "action": 1, "decide_in": 0, "marked": set(),
        "energy": ENERGY_START, "open": [], "restart": False,
        "score": {"gremlin": 0, "driver": 0, "guardian": 0},
        "stats": {"runs": 0, "clean": 0, "recovered": 0, "breaks_saved": 0, "rescues": 0}}
ids: dict[int, int] = {}


def ego():
    return u.vehicle


def new_episode():
    game["episode"] += 1
    game["seed"] = int(np.random.randint(0, 100000))
    env.reset(seed=game["seed"])
    ids.clear()
    game.update(step=0, mode="POLICY", attacks=[], rescued_by=None, rescue=[], log=[], max=RUN_SECONDS * LIVE_SIM_HZ,
                crash_at=None, action=1, decide_in=0, marked=set(), energy=ENERGY_START, open=[], restart=False)


# ---- gremlin attacks live in gremlins.py so replay.py runs the exact same code ----


def apply_attack(kind, params, step):
    done = ATTACKS[kind](u, params, game["marked"])
    if done is not None:
        game["attacks"].append({"type": kind, "step": step, **done})
    return done


def save_break(reason):
    record = {"seed": game["seed"], "sim_hz": LIVE_SIM_HZ, "attacks": game["attacks"], "step": game["step"],
              "reason": reason, "episode": game["episode"], "model": MODEL, "log": game["log"]}
    with (DATA / "breaks.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    game["stats"]["breaks_saved"] += 1


def save_rescue():
    frames = game["rescue"]
    if len(frames) < 4:
        return 0
    path = DATA / f"rescue_{int(time.time())}_{game['episode']}.npz"
    np.savez_compressed(path, obs=np.stack([f[0] for f in frames]), action=np.array([f[1] for f in frames]),
                        step=np.array([f[2] for f in frames]), seed=game["seed"], attacks=json.dumps(game["attacks"]),
                        log=json.dumps(game["log"]), end_step=game["step"], model=MODEL)
    return len(frames)


def look():
    """What the policy sees right now: its observation in metres, and its Q-value for each action."""
    obs = u.observation_type.observe()
    with torch.no_grad():
        q = model.q_net(model.policy.obs_to_tensor(obs)[0])[0].tolist()
    fr = u.observation_type.features_range
    ego_y = float(u.vehicle.position[1])
    seen = [[0.0, round(ego_y, 2), 0.0]]
    for row in obs[1:]:
        if row[0] > 0.5:  # other rows are relative to the ego car and normalized
            seen.append([round(float(row[1]) * fr["x"][1], 1), round(ego_y + float(row[2]) * fr["y"][1], 2), round(float(row[3]) * fr["vx"][1], 1)])
    game["see"] = {"seen": seen, "slots": len(obs) - 1, "q": [round(v, 2) for v in q], "pick": int(np.argmax(q))}
    return obs


def drive(action, record):
    """Apply one meta-action to the ego car. Guardian decisions are logged in the policy's own obs/action space."""
    if record:
        game["rescue"].append((u.observation_type.observe().astype(np.float32), int(action), game["step"]))
    game["log"].append([game["step"], game["mode"], int(action)])  # full action log: replays the episode exactly
    u.action_type.act(int(action))
    game["action"] = int(action)
    game["decide_in"] = DECIDE_EVERY


def handle(msg):
    kind, player = msg.get("type"), str(msg.get("player", "player"))[:20]
    if kind == "restart":
        game["restart"] = True
        return
    if game["crash_at"] is not None:
        return
    if kind == "attack" and msg.get("attack") in COST:
        attack = paid = msg["attack"]
        if game["energy"] < COST[paid]:
            pending.append({"type": "denied", "attack": attack})
            return
        if attack == "surprise":  # the server picks; the break records the real attack, so it still replays exactly
            attack = str(np.random.choice(["cone", "cutin", "works", "stall", "tyre", "wrongway", "trex", "triplet"]))
            msg = {"x": float(ego().position[0] + np.random.uniform(35, 80)), "y": float(np.random.randint(0, 3) * 4)} if attack == "cone" else {}
        else:
            msg = {k: msg[k] for k in ("x", "y") if k in msg} if attack == "cone" else {}
        done = apply_attack(attack, msg, game["step"])
        label = {"brake": "brake-checked the car ahead", "cutin": "sent a car cutting in", "cone": "dropped a cone",
                 "works": "set up roadworks", "stall": "left a broken-down car in the lane", "tyre": "rolled a loose tyre across the road",
                 "wrongway": "sent a wrong-way driver", "trex": "let a T-rex loose", "triplet": "sent Triple T across the road"}
        if done is None:
            pending.append({"type": "denied", "attack": attack, "why": "no target"})
        else:
            game["energy"] -= COST[paid]
            game["open"].append({"attack": attack, "step": game["step"], "x": done.get("x"), "player": player})
            pending.append({"type": "event", "text": f"{player} {label[attack]}", "cls": "fail"})
            pending.append({"type": "attack", "attack": attack})
    elif kind == "takeover" and game["mode"] == "POLICY":
        game["mode"] = "GUARDIAN"
        game["rescued_by"] = player
        game["max"] = max(game["max"], game["step"] + 12 * LIVE_SIM_HZ)
        pending.append({"type": "event", "text": f"{player} took the wheel", "cls": "rescue"})
    elif kind == "handback" and game["mode"] == "GUARDIAN":
        game["mode"] = "POLICY"
        pending.append({"type": "event", "text": f"{player} handed the wheel back to the policy"})
    elif kind == "steer" and game["mode"] == "GUARDIAN" and msg.get("action") in ACTIONS:
        drive(ACTIONS.index(msg["action"]), record=True)


pending: list[dict] = []


async def broadcast(message: str):
    for ws in list(clients):
        try:
            await ws.send_str(message)
        except ConnectionError:
            clients.discard(ws)


def snapshot():
    car = ego()
    cars = []
    for v in u.road.vehicles:
        if abs(v.position[0] - car.position[0]) > 220:
            continue
        key = ids.setdefault(id(v), len(ids))
        role = 0 if v is car else KIND_ROLE.get(getattr(v, "gg_kind", None), 2) if id(v) in game["marked"] else 1
        cars.append([key, round(float(v.position[0]), 2), round(float(v.position[1]), 3),
                     round(float(v.heading), 4), role, int(v.crashed), round(float(v.speed), 1)])
    cones = [[round(float(o.position[0]), 2), round(float(o.position[1]), 2)] for o in u.road.objects]
    return {"type": "frame", "cars": cars, "cones": cones, "episode": game["episode"], "step": game["step"],
            "max": game["max"], "mode": game["mode"], "speed": round(float(car.speed) * 3.6),
            "action": ACTIONS[game["action"]], "stats": game["stats"], "hz": LIVE_SIM_HZ,
            "energy": round(game["energy"]), "score": game["score"], "threats": len(game["open"]),
            "slow": game["crash_at"] is not None, "see": game.get("see")}


def settle_attacks():
    """Score each open attack: BROKEN on a crash, DODGED once the car has outlived it, SAVED if a guardian drove."""
    car = ego()
    if game["crash_at"] is not None:
        if game["open"]:
            who = "gremlin" if game["mode"] == "POLICY" else None
            if who:
                game["score"]["gremlin"] += 1
            pending.append({"type": "verdict", "result": "broken" if who else "wrecked", "attack": game["open"][-1]["attack"]})
        game["open"] = []
        return
    for a in list(game["open"]):
        passed = a["x"] is not None and car.position[0] > a["x"] + 12
        if passed or game["step"] - a["step"] >= DODGE_SECONDS * LIVE_SIM_HZ:
            game["open"].remove(a)
            who = "driver" if game["mode"] == "POLICY" and not game["rescued_by"] else "guardian"
            game["score"][who] += 1
            pending.append({"type": "verdict", "result": "dodged" if who == "driver" else "saved", "attack": a["attack"]})


def finish(outcome):
    stats = game["stats"]
    if outcome == "survived":  # the run ended with the car still driving: every open attack was outlived
        for a in game["open"]:
            a["step"] = -10**6
        settle_attacks()
    stats["runs"] += 1
    attacked = bool(game["attacks"])
    if outcome == "crash":
        if game["mode"] == "POLICY":
            save_break("crash")
            text = "BROKEN: saved as a test case" if attacked else "POLICY CRASHED on its own: saved as a test case"
        else:
            text = "RESCUE FAILED"
        return text, "fail"
    if game["rescued_by"]:
        if attacked:
            save_break("takeover")  # a human judged this attack would break the policy
        stats["rescues"] += 1
        n = save_rescue()
        return f"RESCUED by {game['rescued_by']}: {n} decisions saved as a recovery demo", "rescue"
    stats["recovered" if attacked else "clean"] += 1
    return ("POLICY RECOVERED" if attacked else "CLEAN RUN"), "win"


async def sim_loop():
    new_episode()
    while True:
        tick = time.monotonic()
        while not inbox.empty():
            handle(inbox.get_nowait())
        car = ego()
        if game["crash_at"] is None:
            game["decide_in"] -= 1
            if game["decide_in"] <= 0:
                obs = look()
                if game["mode"] == "POLICY":
                    action, _ = model.predict(obs, deterministic=True)
                    drive(int(action), record=False)
                else:
                    drive(1, record=True)  # no key pressed this beat: the guardian chose to hold course
        u.road.act()
        u.road.step(DT)
        u.steps += 1
        game["step"] += 1

        outcome = None
        if game["crash_at"] is None and (car.crashed or not car.on_road):
            game["crash_at"] = game["step"]
            pending.append({"type": "crash", "x": round(float(car.position[0]), 2), "y": round(float(car.position[1]), 2)})
        game["energy"] = min(ENERGY_MAX, game["energy"] + ENERGY_PER_S * DT)
        settle_attacks()
        if game["crash_at"] is not None and game["step"] - game["crash_at"] > LIVE_SIM_HZ * 1.2:
            outcome = "crash"
        elif game["crash_at"] is None and game["step"] >= game["max"]:
            outcome = "survived"
        if game["restart"]:  # instant restart: the run is dropped, nothing is saved
            await broadcast(json.dumps({"type": "result", "text": "", "cls": "skip", "episode": game["episode"]}))
            new_episode()
        elif outcome:
            text, cls = finish(outcome)
            await broadcast(json.dumps({"type": "result", "text": text, "cls": cls, "episode": game["episode"]}))
            new_episode()

        await broadcast(json.dumps(snapshot()))
        while pending:
            await broadcast(json.dumps(pending.pop(0)))
        slow = game["crash_at"] is not None and game["step"] - game["crash_at"] < SLOWMO_STEPS
        await asyncio.sleep(max(0.0, DT * (SLOWMO if slow else 1) - (time.monotonic() - tick)))


_replay_models: dict[str, tuple] = {}


async def replay_socket(ws, n: int):
    """Play saved case n to this one socket on its own env. The shared live game is not touched."""
    lines = [x for x in (DATA / "breaks.jsonl").read_text().splitlines() if x.strip()]
    if not 0 <= n < len(lines):
        await ws.send_str(json.dumps({"type": "replay_end", "error": "no such case"}))
        return
    case = json.loads(lines[n])
    path = case.get("model") or MODEL
    if path not in _replay_models:
        _replay_models[path] = (model, ENV_CFG, DECIDE_EVERY) if path == MODEL else load_model(path)
    r_model, cfg, decide_every = _replay_models[path]
    r_env = make_env(sim_hz=LIVE_SIM_HZ, **cfg)
    ru = r_env.unwrapped
    r_env.reset(seed=case["seed"])
    marked, r_ids, see, action, mode = set(), {}, None, 1, "POLICY"
    by_step: dict[int, list] = {}
    for a in case["attacks"]:
        by_step.setdefault(a["step"], []).append(a)
    log = {step: (who, act) for step, who, act in case.get("log") or []}  # the saved action log replays the run exactly
    takeover = case.get("reason") == "takeover"
    end_step = int(case["step"]) if takeover or case.get("log") else RUN_SECONDS * LIVE_SIM_HZ
    crash_at, t, last_attack = None, 0, None
    while True:
        tick = time.monotonic()
        car = ru.vehicle
        if crash_at is None:
            for a in by_step.get(t, []):
                ATTACKS[a["type"]](ru, a, marked)
                last_attack = a["type"]
                await ws.send_str(json.dumps({"type": "attack", "attack": a["type"]}))
            decide = (t in log) if log else (t % decide_every == 0)
            if decide:
                obs = ru.observation_type.observe()
                if hasattr(r_model, "q_net"):
                    with torch.no_grad():
                        q = r_model.q_net(r_model.policy.obs_to_tensor(obs)[0])[0].tolist()
                    fr, ego_y = ru.observation_type.features_range, float(car.position[1])
                    seen = [[0.0, round(ego_y, 2), 0.0]] + [
                        [round(float(row[1]) * fr["x"][1], 1), round(ego_y + float(row[2]) * fr["y"][1], 2), round(float(row[3]) * fr["vx"][1], 1)]
                        for row in obs[1:] if row[0] > 0.5]
                    see = {"seen": seen, "slots": len(obs) - 1, "q": [round(v, 2) for v in q], "pick": int(np.argmax(q))}
                if log:
                    mode, action = log[t][0], int(log[t][1])
                else:
                    action = int(r_model.predict(obs, deterministic=True)[0])
                ru.action_type.act(action)
        ru.road.act()
        ru.road.step(DT)
        ru.steps += 1
        t += 1
        if crash_at is None and (car.crashed or not car.on_road):
            crash_at = t
            await ws.send_str(json.dumps({"type": "crash", "x": round(float(car.position[0]), 2), "y": round(float(car.position[1]), 2)}))
            if last_attack:
                await ws.send_str(json.dumps({"type": "verdict", "result": "broken" if mode == "POLICY" else "wrecked", "attack": last_attack}))
        cars = []
        for v in ru.road.vehicles:
            if abs(v.position[0] - car.position[0]) > 220:
                continue
            role = 0 if v is car else KIND_ROLE.get(getattr(v, "gg_kind", None), 2) if id(v) in marked else 1
            cars.append([r_ids.setdefault(id(v), len(r_ids)), round(float(v.position[0]), 2), round(float(v.position[1]), 3),
                         round(float(v.heading), 4), role, int(v.crashed), round(float(v.speed), 1)])
        ended = (crash_at is not None and t - crash_at >= 2 * LIVE_SIM_HZ) or (crash_at is None and t >= end_step)
        await ws.send_str(json.dumps({
            "type": "frame", "cars": cars, "cones": [[round(float(o.position[0]), 2), round(float(o.position[1]), 2)] for o in ru.road.objects],
            "episode": 1, "step": t, "max": max(end_step, t), "mode": mode, "speed": round(float(car.speed) * 3.6),
            "action": ACTIONS[action], "stats": game["stats"], "hz": LIVE_SIM_HZ, "energy": 0, "score": {"gremlin": 0, "driver": 0, "guardian": 0},
            "threats": 0, "slow": crash_at is not None, "see": see, "replay": n, "end_step": end_step}))
        if ended:
            await ws.send_str(json.dumps({"type": "replay_end", "step": t, "end_step": end_step, "crashed": crash_at is not None}))
            return
        slow = crash_at is not None and t - crash_at < SLOWMO_STEPS
        await asyncio.sleep(max(0.0, DT * (SLOWMO if slow else 1) - (time.monotonic() - tick)))


async def socket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    if "replay" in request.query:
        try:
            await replay_socket(ws, int(request.query["replay"]))
        except (ConnectionError, ValueError):
            pass
        await ws.close()
        return ws
    clients.add(ws)
    async for message in ws:
        if message.type == WSMsgType.TEXT:
            await inbox.put(json.loads(message.data))
        elif message.type == WSMsgType.BINARY:  # a JPEG of the Isaac Sim viewport from antioch_live.py
            clients.discard(ws)  # the picture socket never reads, so game frames sent to it would back up and stall the loop
            isaac.update(jpg=message.data, t=time.monotonic())
    clients.discard(ws)
    return ws


isaac = {"jpg": None, "t": 0.0}


async def isaac_view(_):
    """The newest Isaac Sim picture from the live mirror on Antioch, if one arrived in the last 3 s."""
    if isaac["jpg"] is None or time.monotonic() - isaac["t"] > 3:
        return web.Response(status=204)
    return web.Response(body=isaac["jpg"], content_type="image/jpeg", headers={"Cache-Control": "no-store"})


async def index(_):
    return web.FileResponse(HERE / "index.html")


async def info(_):
    return web.json_response({"model": MODEL, "lanes": 3, "actions": ACTIONS, "decisions_per_s": LIVE_SIM_HZ // DECIDE_EVERY,
                              "cost": COST, "energy_max": ENERGY_MAX})


async def on_start(app):
    app["sim"] = asyncio.create_task(sim_loop())


app = web.Application()
app.router.add_get("/", index)
app.router.add_get("/ws", socket_handler)
app.router.add_get("/info", info)
app.router.add_get("/isaac.jpg", isaac_view)
app.router.add_static("/assets", HERE / "assets")
app.on_startup.append(on_start)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=8790)
