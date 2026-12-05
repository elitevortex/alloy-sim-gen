"""Build the client export from recorded episodes: a LeRobot dataset, the test suite, and a zip.

Usage: build_export.py            -> export/gremlin_guardian_export.zip
"""

import json
import shutil
import zipfile

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import recorder

EXPORT = recorder.EXPORT
OUT = EXPORT / "build"
ZIP = EXPORT / "gremlin_guardian_export.zip"
TASKS = {  # task string per episode kind, so a trainer can filter episodes by task
    "clean": "transfer the cube (clean run, policy only)",
    "recovered": "transfer the cube (attacked, policy recovered alone)",
    "break": "transfer the cube (attacked, policy failed)",
    "rescue": "transfer the cube (attacked, rescued by a guardian)",
    "rescue_failed": "transfer the cube (attacked, rescue attempt failed)",
    "policy_failed": "transfer the cube (policy failed without attack)",
}
FEATURES = {
    "observation.images.top": {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]},
    "observation.state": {"dtype": "float32", "shape": (14,), "names": None},
    "action": {"dtype": "float32", "shape": (14,), "names": None},
    "intervention": {"dtype": "float32", "shape": (1,), "names": None},
}


def test_cases(rows):
    """Every attacked episode the policy failed becomes a replayable test: seed + where and when the cube went."""
    for r in rows:
        if r["kind"] in ("break", "rescue", "rescue_failed"):
            for a in r["attacks"]:
                drop = a.get("drop") or [a["x"], a["y"]]
                yield {"episode": r["id"], "seed": r["seed"], "step": a["step"],
                       "hold": max(1, a.get("drop_step", a["step"] + 1) - a["step"]), "x": drop[0], "y": drop[1],
                       "policy_failed_alone": True}
                break  # first attack defines the case


def build():
    rows = recorder.catalog()
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    ds = LeRobotDataset.create(repo_id="local/gremlin_guardian", fps=50, features=FEATURES,
                               root=OUT / "lerobot" / "gremlin_guardian", robot_type="aloha")
    for r in rows:
        ep = np.load(EXPORT / r["file"])
        for top, state, action, flag in zip(ep["top"], ep["state"], ep["action"], ep["intervention"]):
            ds.add_frame({"observation.images.top": top, "observation.state": state.astype(np.float32),
                          "action": action.astype(np.float32), "intervention": np.array([flag], np.float32),
                          "task": TASKS[r["kind"]]})
        ds.save_episode()
    ds.finalize()
    shutil.copy(recorder.CATALOG, OUT / "catalog.jsonl")
    (OUT / "tests.jsonl").write_text("".join(json.dumps(t) + "\n" for t in test_cases(rows)))
    shutil.copy(EXPORT.parent / "EXPORT_README.md", OUT / "README.md")
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:
        for f in OUT.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(OUT))
    return ZIP


if __name__ == "__main__":
    print(build())
