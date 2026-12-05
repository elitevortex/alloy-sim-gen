"""Label the Isaac Sim frames of the ALOHA playback and build the GIF, MP4 and still images.

Usage: make_media.py <dir with aloha_replay/{break,rescue}/f_*.jpg>
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC, OUT = Path(sys.argv[1]) / "aloha_replay", Path(__file__).parent
FONT = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 26)
SMALL = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 19)
meta = json.loads(str(np.load(OUT / "aloha_replay.npz")["meta"]))
INK, HOT, BLUE, DIM, BG = (241, 236, 226), (255, 106, 61), (90, 174, 255), (141, 134, 122), (18, 17, 14)
STILL_AT = {"break": {"attack": lambda c: c["attack_step"] + 20, "empty_hands": lambda c: c["frames"] - 150},
            "rescue": {"attack": lambda c: c["attack_step"] + 20, "guardian_grasp": lambda c: c["first_intervention"] + 190,
                       "handover": lambda c: c["frames"] - 6}}


def caption(case, step):
    if case["attack_step"] <= step < case["drop_step"]:
        return "GREMLIN holds the cube at the recorded point", HOT
    if case["first_intervention"] is not None and step >= case["first_intervention"]:
        return "GUARDIAN in control of the right arm", BLUE
    if step >= case["drop_step"]:
        return "POLICY in control: it does not see that the cube moved", INK
    return "POLICY in control", INK


for case in meta["cases"]:
    name, every = case["name"], case["every"]
    files = sorted((SRC / name).glob("f_*.jpg"))
    stills = {int(fn(case)) // every: label for label, fn in STILL_AT[name].items()}
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(files):
            step = i * every
            im = Image.open(f).convert("RGB").resize((1280, 720))
            draw = ImageDraw.Draw(im)
            text, colour = caption(case, step)
            draw.rectangle([0, 0, 1280, 52], fill=BG)
            draw.text((20, 11), f"{name.capitalize()}: game episode {case['episode']}, same ALOHA robot, in Isaac Sim", font=FONT, fill=INK)
            draw.rectangle([0, 640, 1280, 720], fill=BG)
            draw.text((20, 650), text, font=FONT, fill=colour)
            draw.text((20, 686), f"t = {step / 50:5.2f} s   frame {step} of {case['frames']}   recorded joint values, playback only",
                      font=SMALL, fill=DIM)
            im.save(Path(tmp) / f"f_{i:04d}.png")
            if i in stills:
                im.resize((960, 540)).save(OUT / f"{name}_{stills[i]}.jpg", quality=85)
        ff = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(50 / every), "-i", f"{tmp}/f_%04d.png"]
        subprocess.run([*ff, "-vf", "scale=960:-2", "-pix_fmt", "yuv420p", "-crf", "30", str(OUT / f"{name}.mp4")], check=True)
        subprocess.run([*ff, "-vf", "fps=6,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=40[p];[b][p]paletteuse=dither=bayer",
                        str(OUT / f"{name}.gif")], check=True)
    print(name, len(files), "frames")
