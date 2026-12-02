"""Side-by-side GIF of the grouped and PER agents on the same held-out L8 episode.

Run from the repository root:
    python results/final/demo/make_demo_gif.py 9000087 9000072 9000016
Writes results/final/demo/demo_L8_seed<k>.gif. No game window is opened: the
frames are read from ViZDoom's screen buffer, one per decision (4 game tics),
at the native 320x240 resolution, enlarged 2x. The episodes are the ones of the
held-out evaluation (same checkpoints, same greedy policy, same seed); each
result is checked against results/final/heldout/eval_heldout.csv.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path.cwd()))
from env import PredictPositionEnv, make_outage  # noqa: E402

CKPT = Path("results/final/checkpoints")
OUT = Path("results/final/demo")
AGENTS = (("grouped", "Grouped replay"), ("per", "PER"))
REGIME, TRAIN_SEED, CONDITION = "burst25_L4", 0, "burst25_L8"
SCALE, MS_PER_STEP, HOLD_MS = 2, 220, 2500
ACTION = {0: "no-op", 1: "turn left", 2: "turn right", 3: "FIRE"}


def load(path):
    import torch
    from networks import DEVICE, as_tensor, mlp
    from env.doom_env import N_ACTIONS, OBS_SIZE
    q = mlp(OBS_SIZE, N_ACTIONS)
    q.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    q.eval()

    @torch.no_grad()
    def act(obs):
        return int(q(as_tensor(obs).unsqueeze(0)).argmax(dim=1).item())
    return act


def play(sampler, seed):
    """Frames (image, delivered flag of the observation the agent acts on, action) and the result."""
    act = load(CKPT / f"ddqn_{sampler}_{REGIME}_seed{TRAIN_SEED}.pt")
    env = PredictPositionEnv(outage=make_outage(CONDITION))
    obs = env.reset(seed=seed)
    frames, done, total = [], False, 0.0
    while not done:
        image = np.transpose(env.game.get_state().screen_buffer, (1, 2, 0))
        delivered, a = env.delivered, act(obs)
        frames.append((image, delivered, a))
        obs, reward, done, info = env.step(a)
        total += reward
    env.close()
    outcome = "hit" if info["hit"] else ("timeout" if info["timeout"] else "miss")
    return frames, {"outcome": outcome, "return": round(total, 6), "length": info["t"],
                    "missing_fraction": round(info["missing_fraction"], 6)}


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE, F_TEXT, F_BIG = font(20), font(15), font(26)
W, H = 320 * SCALE, 240 * SCALE
HEADER, FOOTER, GAP = 44, 64, 16
INK, MUTED, BG = (25, 25, 25), (110, 110, 110), (255, 255, 255)
LOST, HIT, MISS = (200, 40, 40), (0, 130, 60), (170, 60, 60)


def panel(label, step, image, delivered, action, result=None):
    canvas = Image.new("RGB", (W, HEADER + H + FOOTER), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 10), label, font=F_TITLE, fill=INK)
    canvas.paste(Image.fromarray(image).resize((W, H), Image.NEAREST), (0, HEADER))
    if not delivered:
        draw.rectangle([0, HEADER, W, HEADER + 34], fill=LOST)
        draw.text((10, HEADER + 7), "FRAME LOST: the agent sees no target", font=F_TEXT, fill=BG)
    if result is None:
        draw.text((8, HEADER + H + 10), f"step {step}", font=F_TEXT, fill=MUTED)
        draw.text((8, HEADER + H + 32), f"action: {ACTION[action]}", font=F_TEXT,
                  fill=LOST if action == 3 else INK)
    else:
        colour = HIT if result["outcome"] == "hit" else MISS
        draw.text((8, HEADER + H + 14), f"{result['outcome'].upper()} after {result['length']} steps",
                  font=F_BIG, fill=colour)
    return canvas


def make(seed, reference):
    runs = {s: play(s, seed) for s, _ in AGENTS}
    for s, _ in AGENTS:
        expected = reference[(s, str(seed))]
        got = runs[s][1]
        assert (got["outcome"], got["length"]) == (expected["outcome"], int(expected["length"])), (s, seed, got)
        assert abs(got["return"] - float(expected["return"])) < 1e-9, (s, seed, got)
        assert abs(got["missing_fraction"] - float(expected["missing_fraction"])) < 1e-6, (s, seed, got)
    n = max(len(f) for f, _ in runs.values())
    title_h = 56
    frames, durations = [], []
    for i in range(n + 1):
        sheet = Image.new("RGB", (2 * W + GAP, title_h + HEADER + H + FOOTER), BG)
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 8), f"Same held-out episode (seed {seed}), test condition: 25% frames lost in bursts (L8)",
                  font=F_TEXT, fill=INK)
        draw.text((8, 30), "Both agents trained with L4 bursts, training seed 0, greedy actions",
                  font=F_TEXT, fill=MUTED)
        for j, (s, label) in enumerate(AGENTS):
            f, result = runs[s]
            end = i >= len(f)
            image, delivered, action = f[min(i, len(f) - 1)]
            p = panel(label, min(i, len(f) - 1) + 1, image, delivered, action, result if end else None)
            sheet.paste(p, (j * (W + GAP), title_h))
        frames.append(sheet)
        durations.append(HOLD_MS if i == n else MS_PER_STEP)
    path = OUT / f"demo_L8_seed{seed}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{path}: grouped {runs['grouped'][1]}, PER {runs['per'][1]}")


with open("results/final/heldout/eval_heldout.csv", newline="", encoding="utf-8") as f:
    ref = {(r["method"], r["eval_seed"]): r for r in csv.DictReader(f)
           if r["train_regime"] == REGIME and r["train_seed"] == str(TRAIN_SEED) and r["condition"] == CONDITION}
for seed in map(int, sys.argv[1:]):
    make(seed, ref)
