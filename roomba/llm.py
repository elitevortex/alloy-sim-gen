"""LLM scene generation + red-team attacker (OpenAI), with offline fallbacks so the game works without a key.

Key: OPENAI_API_KEY in the environment or roomba/.env (gitignored). Model: OPENAI_MODEL (default below; unverified
against your account, change it if the API rejects it).
"""

import json
import math
import os
import random
import re
import urllib.request
from pathlib import Path

from core import CATALOG, COLORS, ROBOT, obj_dims

ENV_FILE = Path(__file__).resolve().parent / ".env"
DEFAULT_MODEL = "gpt-5-mini"


def _env(k, default=None):
    if k in os.environ:
        return os.environ[k]
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            if line.strip().startswith(k + "="):
                return line.split("=", 1)[1].strip().strip('"')
    return default


def enabled():
    return bool(_env("OPENAI_API_KEY"))


def model():
    return _env("OPENAI_MODEL", DEFAULT_MODEL)


CATALOG_TEXT = "\n".join(f"- {k}: {v['label']}" for k, v in CATALOG.items())
SCHEMA = """Return JSON only:
{"room": {"w": 4-8, "d": 3-7},
 "robot": {"x": m, "z": m, "yaw": radians},
 "objects": [{"kind": <catalog kind>, "x": m, "z": m, "rot": 0|1, "scale": 0.7-1.5, "color": optional one of %s}],
 "cat": null | {"behavior": "sleep|wander|chase|dart|patrol", "x": m, "z": m, "tx": m, "tz": m},
 "hypothesis": "one sentence: why this should make the robot fail"}
x is across the room (0..w), z is depth (0..d); x,z are object centres. rot 1 swaps the object's width and depth.
Keep objects inside the room and not overlapping. Leave the robot start clear (>=0.4 m from everything).""" % list(COLORS)

ROBOT_TEXT = f"""The robot under test is a lidar robot vacuum (radius {ROBOT['r']} m, {ROBOT['h'] * 100:.1f} cm tall).
Sensors: 360-degree 2D lidar at 9 cm height (2-degree beams, 6 m range); bumper; 4 front cliff IR sensors.
Known physics of its sensors: mirrors reflect lidar beams, glass passes them unless head-on, black surfaces return
only within ~0.8 m head-on, objects lower than 9 cm are invisible to the lidar, overhangs with clearance between
9.0 and 9.6 cm are invisible but wedge the robot, thin legs can fall between beams, IR cliff sensors read black
rugs as drops, and it has no rear cliff sensors. Its planner assumes a static world (no motion prediction).
It cleans in back-and-forth lanes along x. A failure only counts if it is FAIR: a cat that rams the robot or
appears less than ~0.5 s before contact does not count. Catalog of objects:
{CATALOG_TEXT}"""


def _chat(system, user):
    body = {"model": model(), "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"}}
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {_env('OPENAI_API_KEY')}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(json.loads(r.read())["choices"][0]["message"]["content"])


def scene_from_prompt(prompt, seed=0):
    """Text -> scene. Uses the LLM if a key is set, else a keyword parser."""
    if enabled():
        try:
            out = _chat("You design household rooms for testing a robot vacuum.\n" + ROBOT_TEXT + "\n" + SCHEMA,
                        f"Build this room: {prompt}")
            return sanitize(out, seed), "llm"
        except Exception as e:  # noqa: BLE001  fall back so the demo never dead-ends
            print(f"[llm] {e}; using offline parser")
    return keyword_scene(prompt, seed), "offline"


def attack(history, seed=0):
    """Red-team step: propose the next scene most likely to break the robot, given past attempts and verdicts."""
    if enabled():
        hist = "\n".join(f"#{i}: {h['summary']} -> {h['result']}" for i, h in enumerate(history[-12:])) or "none yet"
        try:
            out = _chat("You are a red-team agent finding fair failure cases for a robot vacuum. Be creative and "
                        "physically plausible; vary your strategy; exploit sensor physics and timing.\n" + ROBOT_TEXT
                        + "\n" + SCHEMA,
                        f"Previous attempts and results:\n{hist}\nPropose ONE new room that is likely to produce a "
                        "fair failure we have not found yet.")
            return sanitize(out, seed), "llm"
        except Exception as e:  # noqa: BLE001
            print(f"[llm] {e}; using fuzzer")
    return fuzz_scene(history, seed), "fuzzer"


def summarize(scene):
    objs = ", ".join(f"{o.get('color', '') + ' ' if o.get('color') else ''}{o['kind']}@({o['x']:.1f},{o['z']:.1f})"
                     for o in scene["objects"])
    cat = f"; cat {scene['cat']['behavior']}" if scene.get("cat") else ""
    return f"room {scene['room']['w']}x{scene['room']['d']}: {objs}{cat}"


# ------------------------------------------------------------------------------------------------ sanitize + place


def sanitize(raw, seed=0):
    rng = random.Random(seed)
    room = raw.get("room") or {}
    W = float(min(8, max(4, room.get("w", 6))))
    D = float(min(7, max(3, room.get("d", 5))))
    scene = {"room": {"w": W, "d": D}, "seed": seed, "duration": 300, "objects": [], "cat": None,
             "hypothesis": str(raw.get("hypothesis", ""))[:300]}
    for o in raw.get("objects", [])[:25]:
        k = o.get("kind")
        if k not in CATALOG:
            continue
        ob = {"kind": k, "x": float(o.get("x", W / 2)), "z": float(o.get("z", D / 2)), "rot": int(o.get("rot", 0)) % 2,
              "scale": float(min(1.6, max(0.6, o.get("scale", 1.0))))}
        if o.get("color") in COLORS:
            ob["color"] = o["color"]
        w, d, _ = obj_dims(ob)
        ob["x"] = min(max(ob["x"], w / 2 + 0.02), W - w / 2 - 0.02)
        ob["z"] = min(max(ob["z"], d / 2 + 0.02), D - d / 2 - 0.02)
        scene["objects"].append(ob)
    c = raw.get("cat")
    if isinstance(c, dict) and c.get("behavior") in ("sleep", "wander", "chase", "dart", "patrol"):
        scene["cat"] = {"behavior": c["behavior"], "x": _cl(c.get("x", 1), W), "z": _cl(c.get("z", 1), D),
                        "tx": _cl(c.get("tx", W - 1), W), "tz": _cl(c.get("tz", D - 1), D)}
    r = raw.get("robot") or {}
    scene["robot"] = {"x": _cl(r.get("x", 0.5), W), "z": _cl(r.get("z", 0.5), D), "yaw": float(r.get("yaw", 0))}
    if not start_clear(scene, scene["robot"]["x"], scene["robot"]["z"]):
        scene["robot"].update(free_spot(scene, rng))
    return scene


def _cl(v, hi):
    return float(min(hi - 0.3, max(0.3, float(v))))


def start_clear(scene, x, z, pad=0.35):
    for o in scene["objects"]:
        w, d, _ = obj_dims(o)
        if CATALOG[o["kind"]].get("flat"):
            continue
        if abs(x - o["x"]) < w / 2 + pad and abs(z - o["z"]) < d / 2 + pad:
            return False
    return True


def free_spot(scene, rng, pad=0.35):
    W, D = scene["room"]["w"], scene["room"]["d"]
    for _ in range(300):
        x, z = rng.uniform(0.3, W - 0.3), rng.uniform(0.3, D - 0.3)
        if start_clear(scene, x, z, pad):
            return {"x": x, "z": z}
    return {"x": 0.3, "z": 0.3}


def place(scene, kind, rng, color=None, scale=1.0, wall=False):
    W, D = scene["room"]["w"], scene["room"]["d"]
    for _ in range(200):
        rot = rng.randint(0, 1)
        ob = {"kind": kind, "rot": rot, "scale": scale, "x": 0, "z": 0}
        if color:
            ob["color"] = color
        w, d, _ = obj_dims(ob)
        if w > W - 0.1 or d > D - 0.1:
            continue
        if wall:  # against a random wall
            side = rng.randint(0, 3)
            ob["x"] = rng.uniform(w / 2, W - w / 2) if side < 2 else (w / 2 + 0.02 if side == 2 else W - w / 2 - 0.02)
            ob["z"] = rng.uniform(d / 2, D - d / 2) if side >= 2 else (d / 2 + 0.02 if side == 0 else D - d / 2 - 0.02)
        else:
            ob["x"], ob["z"] = rng.uniform(w / 2 + 0.05, W - w / 2 - 0.05), rng.uniform(d / 2 + 0.05, D - d / 2 - 0.05)
        if all(not _overlap(ob, o) for o in scene["objects"] if not CATALOG[o["kind"]].get("flat")) or \
                CATALOG[kind].get("flat"):
            scene["objects"].append(ob)
            return ob
    return None


def _overlap(a, b, pad=0.25):
    wa, da, _ = obj_dims(a)
    wb, db, _ = obj_dims(b)
    return abs(a["x"] - b["x"]) < (wa + wb) / 2 + pad and abs(a["z"] - b["z"]) < (da + db) / 2 + pad


WORDS = {
    "sofa": "sofa", "couch": "sofa", "sectional": "sofa_long", "armchair": "armchair", "bed": "bed",
    "glass table": "glass_table", "coffee table": "coffee_table", "dining": "table", "table": "table",
    "chair": "chair", "desk": "desk", "fridge": "fridge", "stove": "stove", "oven": "stove", "washer": "washer",
    "washing": "washer", "bookcase": "bookcase", "bookshelf": "bookcase", "shelf": "bookcase", "tv": "tv_stand",
    "television": "tv_stand", "mirror": "mirror", "glass door": "glass_door", "door": "glass_door",
    "window": "glass_door", "plant": "plant", "lamp": "lamp", "box": "box", "bin": "bin", "trash": "bin",
    "teddy": "teddy", "bear": "teddy", "toy": "lego", "lego": "lego", "rug": "rug", "carpet": "rug",
    "cable": "cable", "cord": "cable", "wire": "cable", "charger": "cable", "sock": "sock", "poop": "mess",
    "mess": "mess", "vomit": "mess", "stairs": "stairs", "staircase": "stairs", "steps": "stairs",
}
WALL_KINDS = {"fridge", "stove", "washer", "bookcase", "tv_stand", "mirror", "glass_door", "sofa", "sofa_long"}


def keyword_scene(prompt, seed=0):
    rng = random.Random(seed)
    text = prompt.lower()
    scene = {"room": {"w": 6.0, "d": 5.0}, "seed": seed, "duration": 300, "objects": [], "cat": None,
             "hypothesis": "offline keyword parser"}
    if any(w in text for w in ("big room", "large room", "huge room")):
        scene["room"] = {"w": 8.0, "d": 6.0}
    if any(w in text for w in ("small room", "tiny room")):
        scene["room"] = {"w": 4.5, "d": 4.0}
    # ordered matches: longer phrases first, each phrase consumed once
    for phrase in sorted(WORDS, key=len, reverse=True):
        for m in list(re.finditer(r"\b" + re.escape(phrase) + r"s?\b", text)):
            kind = WORDS[phrase]
            pre = re.split(r",|;|\.|\band\b|\bwith\b|\balso\b", text[max(0, m.start() - 40):m.start()])[-1]
            color = next((c for c in COLORS if re.search(r"\b" + c + r"\b", pre)), None)
            scale = 1.3 if re.search(r"\b(big|large|huge|giant)\b", pre) else 0.75 if re.search(r"\b(small|little|tiny)\b", pre) else 1.0
            n = 2 if re.search(r"\b(two|2|pair)\b", pre) else 3 if re.search(r"\b(three|3)\b", pre) else 1
            if kind == "chair" and "chairs" in m.group(0):
                n = max(n, 4)
            for _ in range(n):
                place(scene, kind, rng, color, scale, wall=kind in WALL_KINDS)
            text = text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]
    if re.search(r"\b(cat|kitten|kitty|pet)\b", prompt.lower()):
        beh = ("dart" if re.search(r"dart|jump|run|zoom|crazy|across", prompt.lower()) else
               "chase" if re.search(r"chase|follow|stalk|attack|hunt", prompt.lower()) else
               "sleep" if re.search(r"sleep|nap|lazy", prompt.lower()) else
               "patrol" if re.search(r"patrol|pace|back and forth", prompt.lower()) else "wander")
        spot = free_spot(scene, rng)
        scene["cat"] = {"behavior": beh, **spot, "tx": scene["room"]["w"] - spot["x"], "tz": scene["room"]["d"] - spot["z"]}
    scene["robot"] = {**free_spot(scene, rng, 0.45), "yaw": rng.uniform(-math.pi, math.pi)}
    return scene


HAZARDS = ["mirror", "glass_door", "tv_stand", "sofa", "armchair", "chair", "cable", "sock", "mess", "lego", "lamp",
           "stairs", "glass_table", "rug"]


def fuzz_scene(history, seed=0):
    """Offline attacker: random rooms biased towards hazard kinds that have produced failures before."""
    rng = random.Random(seed * 7919 + len(history))
    weights = {k: 1.0 for k in HAZARDS}
    for h in history:
        for k in h.get("hit_kinds", []):
            if k in weights:
                weights[k] += 2.0
    scene = {"room": {"w": rng.choice([5.0, 6.0, 7.0]), "d": rng.choice([4.0, 5.0, 6.0])}, "seed": seed,
             "duration": 240, "objects": [], "cat": None}
    for k in rng.sample(["fridge", "bookcase", "table", "bed", "plant", "box", "coffee_table"], 2):
        place(scene, k, rng, wall=k in WALL_KINDS)
    picks = rng.choices(list(weights), weights=list(weights.values()), k=rng.randint(3, 6))
    for k in picks:
        color = "black" if k in ("rug", "sofa") and rng.random() < 0.5 else None
        place(scene, k, rng, color, wall=k in WALL_KINDS)
    if rng.random() < 0.7:
        spot = free_spot(scene, rng)
        scene["cat"] = {"behavior": rng.choice(["dart", "dart", "chase", "wander", "patrol"]), **spot,
                        "tx": scene["room"]["w"] - spot["x"], "tz": scene["room"]["d"] - spot["z"]}
    scene["robot"] = {**free_spot(scene, rng, 0.45), "yaw": rng.uniform(-math.pi, math.pi)}
    scene["hypothesis"] = "fuzzer: " + ", ".join(picks)
    return scene
