"""Make Google Slides versions of the demo GIFs.

Google Slides refuses images over 25 megapixels, and an animated GIF counts all
its frames. This writes demo_L8_seed<k>_gslides.gif, scaled so that
width x height x frames stays under 20 megapixels (same frames and timing).

Run from the repository root:
    python results/final/demo/shrink_for_google_slides.py 9000087 9000099
"""
import math
import sys
from pathlib import Path

from PIL import Image, ImageSequence

DEMO = Path("results/final/demo")
LIMIT = 20e6
for seed in sys.argv[1:]:
    src = Image.open(DEMO / f"demo_L8_seed{seed}.gif")
    w, h, n = src.width, src.height, src.n_frames
    scale = min(1.0, math.sqrt(LIMIT / (w * h * n)))
    size = (int(w * scale), int(h * scale))
    frames, durations = [], []
    for frame in ImageSequence.Iterator(src):
        durations.append(frame.info.get("duration", 220))
        rgb = frame.convert("RGB").resize(size, Image.LANCZOS)
        frames.append(rgb.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    out = DEMO / f"demo_L8_seed{seed}_gslides.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    mp = size[0] * size[1] * n / 1e6
    print(f"{out}: {size[0]}x{size[1]}, {n} frames, {mp:.1f} MP, {out.stat().st_size / 1e6:.1f} MB")
