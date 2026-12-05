"""Import the Kenney Furniture Kit (CC0) isometric sprites + true dimensions for RoomBreaker.

Usage: uv run --no-project python roomba/tools/import_kenney.py <unzipped kenney_furniturePack dir>
Source: https://opengameart.org/content/furniture-kit (kenney_furniturePack.zip, CC0).
Dimensions come from each OBJ's bounding box; Kenney units are 0.2 m (sofa 1.96 m wide, fridge 1.84 m tall).
"""

import json
import shutil
import sys
from pathlib import Path

UNIT = 0.2
SPRITES = [
    "loungeSofa", "loungeSofaLong", "loungeChair", "bedDouble", "bedSingle", "tableCoffeeGlass", "tableCoffee",
    "table", "chair", "kitchenFridge", "kitchenStove", "bookcaseClosedWide", "cabinetTelevision", "televisionModern",
    "bathroomMirror", "pottedPlant", "plantSmall1", "lampRoundFloor", "cardboardBoxClosed", "washer", "rugRectangle",
    "rugRound", "bear", "trashcan", "speaker", "desk", "chairDesk",
]


def bbox(obj: Path):
    lo, hi = [1e9] * 3, [-1e9] * 3
    for line in obj.read_text().splitlines():
        if line.startswith("v "):
            v = [float(a) for a in line.split()[1:4]]
            lo = [min(a, b) for a, b in zip(lo, v)]
            hi = [max(a, b) for a, b in zip(hi, v)]
    return lo, hi


def main(src: Path):
    out = Path(__file__).resolve().parents[1] / "assets" / "kenney"
    out.mkdir(parents=True, exist_ok=True)
    dims = {}
    for n in SPRITES:
        lo, hi = bbox(src / "Models" / f"{n}.obj")
        # model x -> world width along x (in SW/NW views), model z -> depth along z, model y -> height
        dims[n] = {"w": round((hi[0] - lo[0]) * UNIT, 3), "d": round((hi[2] - lo[2]) * UNIT, 3),
                   "h": round((hi[1] - lo[1]) * UNIT, 3)}
        for k in ("NE", "SE", "SW", "NW"):
            shutil.copy(src / "Isometric" / f"{n}_{k}.png", out / f"{n}_{k}.png")
    (out / "dims.json").write_text(json.dumps(dims, indent=1))
    shutil.copy(src / "License.txt", out / "License.txt")
    print(f"imported {len(SPRITES)} sprites -> {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
