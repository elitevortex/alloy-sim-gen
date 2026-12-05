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
from aiohttp import WSMsgType, web
from common import ACTIONS, LIVE_SIM_HZ, load_model, make_env
from gremlins import ATTACKS

HERE = Path(__file__).parent
DATA = HERE / "data"
DATA.mkdir(exist_ok=True)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "models/dqn_base"
DT = 1 / LIVE_SIM_HZ
RUN_SECONDS = 30

model, ENV_CFG, DECIDE_EVERY = load_model(MODEL)
env = make_env(sim_hz=LIVE_SIM_HZ, **ENV_CFG)
u = env.unwrapped

clients: set[web.WebSocketResponse] = set()
inbox: asyncio.Queue = asyncio.Queue()
game = {"episode": 0, "seed": 0, "step": 0, "mode": "POLICY", "attacks": [], "rescued_by": None, "rescue": [],
        "max": RUN_SECONDS * LIVE_SIM_HZ, "crash_at": None, "action": 1, "decide_in": 0, "marked": set(),
        "stats": {"runs": 0, "clean": 0, "recovered": 0, "breaks_saved": 0, "rescues": 0}}
ids: dict[int, int] = {}


def ego():
    return u.vehicle


def new_episode():
    game["episode"] += 1
    game["seed"] = int(np.random.randint(0, 100000))
    env.reset(seed=game["seed"])
    ids.clear()
    game.update(step=0, mode="POLICY", attacks=[], rescued_by=None, rescue=[], max=RUN_SECONDS * LIVE_SIM_HZ,
                crash_at=None, action=1, decide_in=0, marked=set())


# ---- gremlin attacks live in gremlins.py so replay.py runs the exact same code ----


def apply_attack(kind, params, step):
    done = ATTACKS[kind](u, params, game["marked"])
    if done is not None:
        game["attacks"].append({"type": kind, "step": step, **done})
    return done


def save_break(reason):
    record = {"seed": game["seed"], "sim_hz": LIVE_SIM_HZ, "attacks": game["attacks"], "step": game["step"],
              "reason": reason, "episode": game["episode"], "model": MODEL}
    with (DATA / "breaks.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    game["stats"]["breaks_saved"] += 1


def save_rescue():
    frames = game["rescue"]
    if len(frames) < 4:
        return 0
    path = DATA / f"rescue_{int(time.time())}_{game['episode']}.npz"
    np.savez_compressed(path, obs=np.stack([f[0] for f in frames]), action=np.array([f[1] for f in frames]),
                        seed=game["seed"], attacks=json.dumps(game["attacks"]))
    return len(frames)


def drive(action, record):
    """Apply one meta-action to the ego car. Guardian decisions are logged in the policy's own obs/action space."""
    if record:
        game["rescue"].append((u.observation_type.observe().astype(np.float32), int(action)))
    u.action_type.act(int(action))
    game["action"] = int(action)
    game["decide_in"] = DECIDE_EVERY


def handle(msg):
    kind, player = msg.get("type"), str(msg.get("player", "player"))[:20]
    if game["crash_at"] is not None:
        return
    if kind == "attack" and msg.get("attack") in ATTACKS:
        done = apply_attack(msg["attack"], msg, game["step"])
        label = {"brake": "brake-checked the car ahead", "cutin": "sent a car cutting in", "cone": "dropped a cone"}
        if done is not None:
            pending.append({"type": "event", "text": f"{player} {label[msg['attack']]}", "cls": "fail"})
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
        role = 0 if v is car else 2 if id(v) in game["marked"] else 1
        cars.append([key, round(float(v.position[0]), 2), round(float(v.position[1]), 3),
                     round(float(v.heading), 4), role, int(v.crashed)])
    cones = [[round(float(o.position[0]), 2), round(float(o.position[1]), 2)] for o in u.road.objects]
    return {"type": "frame", "cars": cars, "cones": cones, "episode": game["episode"], "step": game["step"],
            "max": game["max"], "mode": game["mode"], "speed": round(float(car.speed) * 3.6),
            "action": ACTIONS[game["action"]], "stats": game["stats"], "hz": LIVE_SIM_HZ}


def finish(outcome):
    stats = game["stats"]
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
                if game["mode"] == "POLICY":
                    action, _ = model.predict(u.observation_type.observe(), deterministic=True)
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
            pending.append({"type": "crash"})
        if game["crash_at"] is not None and game["step"] - game["crash_at"] > LIVE_SIM_HZ * 1.2:
            outcome = "crash"
        elif game["crash_at"] is None and game["step"] >= game["max"]:
            outcome = "survived"
        if outcome:
            text, cls = finish(outcome)
            await broadcast(json.dumps({"type": "result", "text": text, "cls": cls, "episode": game["episode"]}))
            new_episode()

        await broadcast(json.dumps(snapshot()))
        while pending:
            await broadcast(json.dumps(pending.pop(0)))
        await asyncio.sleep(max(0.0, DT - (time.monotonic() - tick)))


async def socket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    clients.add(ws)
    async for message in ws:
        if message.type == WSMsgType.TEXT:
            await inbox.put(json.loads(message.data))
    clients.discard(ws)
    return ws


async def index(_):
    return web.FileResponse(HERE / "index.html")


async def info(_):
    return web.json_response({"model": MODEL, "lanes": 3, "actions": ACTIONS, "decisions_per_s": LIVE_SIM_HZ // DECIDE_EVERY})


async def on_start(app):
    app["sim"] = asyncio.create_task(sim_loop())


app = web.Application()
app.router.add_get("/", index)
app.router.add_get("/ws", socket_handler)
app.router.add_get("/info", info)
app.on_startup.append(on_start)

if __name__ == "__main__":
    web.run_app(app, host="0.0.0.0", port=8790)
