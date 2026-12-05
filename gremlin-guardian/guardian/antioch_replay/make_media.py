"""Label the Isaac Sim frames and build the GIF, MP4 and still images.

Usage: make_media.py <dir with gg_replay/{break,rescue}/f_*.jpg + state.jsonl>
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

SRC, OUT = Path(sys.argv[1]) / "gg_replay", Path(__file__).parent
FONT = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 26)
SMALL = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 19)
TITLE = {"break": "Break: game episode 3 replayed in Isaac Sim", "rescue": "Rescue: game episode 5 replayed in Isaac Sim"}
STILLS = {"break": {56: "attack", 140: "empty_hands"}, "rescue": {66: "guardian_grasp", 112: "placed"}}


def caption(row, done):
    if row["attacking"]:
        return "GREMLIN moves the cube to the recorded drop point", (255, 106, 61)
    if row["mode"] == "GUARDIAN":
        return ("RESCUED: the guardian placed the cube" if done else "GUARDIAN in control: closed loop on the cube"), (90, 174, 255)
    if row["phase"] == "DONE":
        return "FAILED: the policy finished with empty hands", (255, 106, 61)
    return "POLICY in control", (241, 236, 226)


for case in ("break", "rescue"):
    rows = [json.loads(line) for line in (SRC / case / "state.jsonl").read_text().splitlines()]
    with tempfile.TemporaryDirectory() as tmp:
        for row in rows:
            im = Image.open(SRC / case / f"f_{row['frame']:04d}.jpg").convert("RGB")
            draw = ImageDraw.Draw(im)
            text, colour = caption(row, row["phase"] == "DONE")
            draw.rectangle([0, 0, 1280, 52], fill=(18, 17, 14))
            draw.text((20, 11), TITLE[case], font=FONT, fill=(241, 236, 226))
            draw.rectangle([0, 640, 1280, 720], fill=(18, 17, 14))
            draw.text((20, 650), text, font=FONT, fill=colour)
            draw.text((20, 686), f"t = {row['t']:5.2f} s   arm phase: {row['phase'].lower()}   "
                                 "red = cube, orange = drop point, green = goal", font=SMALL, fill=(141, 134, 122))
            im.save(Path(tmp) / f"f_{row['frame']:04d}.png")
            if row["frame"] in STILLS[case]:
                im.resize((960, 540)).save(OUT / f"{case}_{STILLS[case][row['frame']]}.jpg", quality=85)
        ff = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", "20", "-i", f"{tmp}/f_%04d.png"]
        subprocess.run([*ff, "-vf", "scale=960:-2", "-pix_fmt", "yuv420p", "-crf", "30", str(OUT / f"{case}.mp4")], check=True)
        subprocess.run([*ff, "-vf", "fps=10,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer",
                        str(OUT / f"{case}.gif")], check=True)
