"""Convert the Kenney Furniture Kit OBJ/MTL models (CC0) to small JSON meshes for the Isaac Sim replay.

Why JSON: *.obj / *.usd are gitignored, and Antioch's source sync skips gitignored files.
Output per sprite: {"parts": [{"mat", "color": [r,g,b], "points": [[x, z, h], ...], "faces": [[i, j, k], ...]}]}
in metres, game axes (x, z on the floor, h up), centred on the footprint, for rot 0 (the game's SW sprite).

Usage: uv run --no-project python roomba/tools/kenney_meshes.py <unzipped kenney_furniturePack dir>
"""

import json
import sys
from pathlib import Path

UNIT = 0.2


def mtl_colors(path):
    cols, cur = {}, None
    for line in path.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "newmtl":
            cur = p[1]
        elif p[0] == "Kd" and cur:
            cols[cur] = [round(float(v), 3) for v in p[1:4]]
    return cols


def convert(obj, mtl):
    cols = mtl_colors(mtl) if mtl.exists() else {}
    verts, parts, cur = [], {}, "default"
    for line in obj.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            verts.append([float(v) for v in p[1:4]])
        elif p[0] == "usemtl":
            cur = p[1]
        elif p[0] == "f":
            idx = [int(t.split("/")[0]) - 1 for t in p[1:]]
            for k in range(1, len(idx) - 1):  # fan-triangulate
                parts.setdefault(cur, []).append([idx[0], idx[k], idx[k + 1]])
    xs, ys, zs = zip(*verts)
    cx, cz, y0 = (min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2, min(ys)
    out = []
    for mat, faces in parts.items():
        used = sorted({i for f in faces for i in f})
        remap = {o: n for n, o in enumerate(used)}
        pts = [[round((verts[i][0] - cx) * UNIT, 4), round((verts[i][2] - cz) * UNIT, 4),
                round((verts[i][1] - y0) * UNIT, 4)] for i in used]
        out.append({"mat": mat, "color": cols.get(mat, [0.7, 0.7, 0.7]), "points": pts,
                    "faces": [[remap[i] for i in f] for f in faces]})
    return {"parts": out}


def main(src):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from core import CATALOG

    out = Path(__file__).resolve().parents[1] / "assets" / "kenney" / "meshes"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for c in CATALOG.values():
        if c["sprite"]:
            m = convert(src / "Models" / f"{c['sprite']}.obj", src / "Models" / f"{c['sprite']}.mtl")
            (out / f"{c['sprite']}.json").write_text(json.dumps(m, separators=(",", ":")))
            n += 1
    print(f"converted {n} meshes -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
