"""Writes every episode (clean, broken, rescued) to disk off the sim thread, plus a one-line-per-episode catalog."""

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

EXPORT = Path(__file__).parent / "export"
EPISODES = EXPORT / "episodes"
CATALOG = EXPORT / "catalog.jsonl"
STAGES = ["none", "touched", "lifted", "handover started", "transferred"]  # gym-aloha reward 0..4
EPISODES.mkdir(parents=True, exist_ok=True)

_jobs: queue.Queue = queue.Queue()


def catalog() -> list[dict]:
    if not CATALOG.exists():
        return []
    return [json.loads(line) for line in CATALOG.read_text().splitlines() if line.strip()]


def _next_id() -> int:
    return len(catalog())


_PACK = ("import sys, os, numpy as np; raw, out = sys.argv[1:3]; d = np.load(raw); "
         "np.savez_compressed(out, **{k: d[k] for k in d.files}); os.remove(raw)")


def _writer():
    """Compression runs in a low-priority child process, so it never steals time from the 50 Hz sim loop."""
    next_id = _next_id()
    while True:
        frames, meta = _jobs.get()
        name = f"ep_{next_id:05d}.npz"
        raw = EPISODES / f".raw_{next_id:05d}.npz"
        np.savez(raw, top=np.stack([f[0] for f in frames]), state=np.stack([f[1] for f in frames]),
                 action=np.stack([f[2] for f in frames]), intervention=np.array([f[3] for f in frames]))
        subprocess.run(["nice", "-n", "19", sys.executable, "-c", _PACK, str(raw), str(EPISODES / name)], check=False)
        with CATALOG.open("a") as fh:
            fh.write(json.dumps({"id": next_id, "file": f"episodes/{name}", **meta}) + "\n")
        next_id += 1


threading.Thread(target=_writer, daemon=True).start()


def kind_of(success: bool, attacked: bool, rescued: bool) -> str:
    if rescued:
        return "rescue" if success else "rescue_failed"
    if attacked:
        return "recovered" if success else "break"
    return "clean" if success else "policy_failed"


def record(frames, *, success, seed, attacks, rescued_by, stage, reason):
    """Queue one finished episode. frames: list of (top_hwc_uint8, state14, action14, intervention_bool)."""
    if not frames:
        return
    flags = [f[3] for f in frames]
    meta = {"kind": "rejected" if reason == "rejected" else kind_of(success, bool(attacks), bool(rescued_by)), "success": success, "end": reason,
            "seed": seed, "attacks": attacks, "rescued_by": rescued_by, "frames": len(frames),
            "stage_reached": STAGES[int(stage)], "intervention_frames": int(sum(flags)),
            "first_intervention": flags.index(True) if any(flags) else None,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _jobs.put((frames, meta))
