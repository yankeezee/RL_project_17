"""Side-by-side GIF of the grouped and PER agents on the same held-out L8 episode.

Run from the repository root:
    python results/final/demo/make_demo_gif.py 9000087 9000099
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
    """Per decision: screen image, whether the agent's observation was delivered, action.
    Also the step at which FIRE is first pressed and the step during which the
    single rocket actually leaves (the launcher fires a few tics after the press)."""
    import vizdoom as vzd
    act = load(CKPT / f"ddqn_{sampler}_{REGIME}_seed{TRAIN_SEED}.pt")
    env = PredictPositionEnv(outage=make_outage(CONDITION))
    obs = env.reset(seed=seed)
    frames, done, total, ammo = [], False, 0.0, []
    while not done:
        image = np.transpose(env.game.get_state().screen_buffer, (1, 2, 0))
        ammo.append(env.game.get_game_variable(vzd.GameVariable.SELECTED_WEAPON_AMMO))
        delivered, a = env.delivered, act(obs)
        frames.append((image, delivered, a))
        obs, reward, done, info = env.step(a)
        total += reward
    env.close()
    press = next((i + 1 for i, (_, _, a) in enumerate(frames) if a == 3), None)
    launch = next((i for i in range(1, len(ammo)) if ammo[i - 1] > 0 and ammo[i] == 0), None)
    outcome = "hit" if info["hit"] else ("timeout" if info["timeout"] else "miss")
    return frames, {"outcome": outcome, "return": round(total, 6), "length": info["t"],
                    "missing_fraction": round(info["missing_fraction"], 6),
                    "fire_pressed_step": press, "rocket_left_during_step": launch}


def font(size):
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


F_TITLE, F_TEXT, F_BIG, F_SMALL = font(20), font(15), font(24), font(12)
W, H = 320 * SCALE, 240 * SCALE
HEADER, FOOTER, GAP = 44, 118, 16
INK, MUTED, BG = (25, 25, 25), (110, 110, 110), (255, 255, 255)
LOST, SEEN, HIT, MISS = (200, 40, 40), (205, 205, 205), (0, 130, 60), (170, 60, 60)
CELL, CELL_H = 30, 18


def fire_mark(draw, x, y):        # triangle = FIRE pressed
    draw.polygon([(x - 6, y + 10), (x + 6, y + 10), (x, y)], fill=INK)


def rocket_mark(draw, x, y):      # dot = rocket leaves
    draw.ellipse([x - 5, y, x + 5, y + 10], fill=(230, 120, 0))


def timeline(draw, x0, y0, frames, result, current):
    """One cell per decision: grey = observation delivered, red = lost."""
    cell = min(CELL, (W - 2 * x0) // len(frames))
    for i, (_, delivered, _) in enumerate(frames):
        x = x0 + i * cell
        draw.rectangle([x, y0, x + cell - 3, y0 + CELL_H], fill=SEEN if delivered else LOST)
        if current is not None and i == current:
            draw.rectangle([x - 2, y0 - 2, x + cell - 1, y0 + CELL_H + 2], outline=INK, width=3)
    for step, mark in ((result["fire_pressed_step"], fire_mark), (result["rocket_left_during_step"], rocket_mark)):
        if step is not None and (current is None or step - 1 <= current):
            mark(draw, x0 + (step - 1) * cell + (cell - 3) // 2, y0 + CELL_H + 5)


def panel(label, frames, result, i):
    end = i >= len(frames)
    k = min(i, len(frames) - 1)
    image, delivered, action = frames[k]
    canvas = Image.new("RGB", (W, HEADER + H + FOOTER), BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 10), label, font=F_TITLE, fill=INK)
    canvas.paste(Image.fromarray(image).resize((W, H), Image.NEAREST), (0, HEADER))
    if not delivered and not end:
        draw.rectangle([0, HEADER, W, HEADER + 34], fill=LOST)
        draw.text((10, HEADER + 8), "IMAGE LOST: no new target position for the agent", font=F_TEXT, fill=BG)
    y = HEADER + H + 8
    if end:
        colour = HIT if result["outcome"] == "hit" else MISS
        draw.text((8, y), f"{result['outcome'].upper()} after {result['length']} steps", font=F_BIG, fill=colour)
    else:
        draw.text((8, y + 4), f"step {k + 1}", font=F_TEXT, fill=MUTED)
        pressed = action == 3
        draw.text((90, y + 4), "action: " + ("FIRE pressed" if pressed else ACTION[action]),
                  font=F_TEXT, fill=LOST if pressed else INK)
    timeline(draw, 8, y + 42, frames, result, None if end else k)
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
    title_h, legend_h = 56, 30
    frames, durations = [], []
    for i in range(n + 1):
        sheet = Image.new("RGB", (2 * W + GAP, title_h + HEADER + H + FOOTER + legend_h), BG)
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 8), f"Same held-out episode (seed {seed}), test condition: 25% of images lost in bursts (L8)",
                  font=F_TEXT, fill=INK)
        draw.text((8, 30), "Both agents trained with L4 bursts, training seed 0, greedy actions. "
                  "One rocket; it leaves the launcher about 2 steps after FIRE is pressed.",
                  font=F_TEXT, fill=MUTED)
        for j, (s, label) in enumerate(AGENTS):
            f, result = runs[s]
            sheet.paste(panel(label, f, result, i), (j * (W + GAP), title_h))
        ly = title_h + HEADER + H + FOOTER + 6
        draw.rectangle([8, ly + 2, 24, ly + 16], fill=SEEN)
        draw.text((30, ly), "image seen", font=F_TEXT, fill=MUTED)
        draw.rectangle([140, ly + 2, 156, ly + 16], fill=LOST)
        draw.text((162, ly), "image lost", font=F_TEXT, fill=MUTED)
        fire_mark(draw, 275, ly + 3)
        draw.text((288, ly), "FIRE pressed", font=F_TEXT, fill=MUTED)
        rocket_mark(draw, 415, ly + 3)
        draw.text((428, ly), "rocket leaves", font=F_TEXT, fill=MUTED)
        frames.append(sheet)
        durations.append(HOLD_MS if i == n else MS_PER_STEP)
    path = OUT / f"demo_L8_seed{seed}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"{path}:\n  grouped {runs['grouped'][1]}\n  PER     {runs['per'][1]}")


with open("results/final/heldout/eval_heldout.csv", newline="", encoding="utf-8") as f:
    ref = {(r["method"], r["eval_seed"]): r for r in csv.DictReader(f)
           if r["train_regime"] == REGIME and r["train_seed"] == str(TRAIN_SEED) and r["condition"] == CONDITION}
for seed in map(int, sys.argv[1:]):
    make(seed, ref)
