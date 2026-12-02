"""Replay shared L8 scenarios with the archived learned policies."""

import argparse
from contextlib import closing
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "videos"
sys.path.insert(0, str(REPO))
from tools.vizdoom_runtime import engine_runtime

KAGGLE = REPO / "results/final"
LOCAL = REPO / "validation/study_l4_20261202"
SERIES = {
    "leon": ("Leon's trained policies", 0, KAGGLE / "heldout/eval_heldout.csv", KAGGLE / "checkpoints", "8106cec"),
    "local": ("Anastasiia's trained policies", 3, LOCAL / "heldout_all_conditions.csv", LOCAL / "policies", "c3fa63c"),
}
TEST_IDS = (9_000_000, 9_000_001, 9_000_002, 9_000_005)


def font(size):
    face = "segoeuib" if size >= 26 else "segoeui"
    windows_font = Path(f"C:/Windows/Fonts/{face}.ttf")
    if windows_font.is_file():
        return ImageFont.truetype(str(windows_font), size)
    return ImageFont.load_default(size=size)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(data):
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")))


def video(series, seed, vendor):
    import imageio.v2 as imageio
    series_label, train_seed, data, checkpoint_dir, revision = SERIES[series]
    manifest = json.loads(data.with_suffix(".csv.manifest.json").read_text(encoding="utf-8"))
    data_bytes = data.read_bytes()
    assert sha(data_bytes) == manifest["csv_sha256"]
    output = OUT / f"{series}_L8_{seed}"
    expected = {(r["method"]): r for r in rows(data_bytes)
                if (r["train_regime"], r["train_seed"], r["condition"], int(r["eval_seed"])) ==
                ("burst25_L4", str(train_seed), "burst25_L8", seed) and r["method"] in ("grouped", "per")}
    fonts = {s: font(s) for s in (16, 20, 26, 34)}
    trace = {}
    shots = {}
    with engine_runtime(vendor) as vzd:
        from provenance import asset_fingerprints
        cfg = Path(vzd.scenarios_path) / "predict_position.cfg"
        expected_assets = manifest["provenance"]["assets_sha256"]
        if os.name == "nt" and sha(cfg.read_bytes()) != expected_assets[cfg.name]:
            # On Windows the runtime owns this temporary copy. Preserve the hash
            # recorded on the original platform, including its line endings.
            raw = cfg.read_bytes().replace(b"\r\n", b"\n")
            for candidate in (raw, raw.replace(b"\n", b"\r\n")):
                if sha(candidate) == expected_assets[cfg.name]:
                    cfg.write_bytes(candidate)
                    break
        assets = asset_fingerprints()
        assert assets == expected_assets, (assets, expected_assets)
        from env import PredictPositionEnv, make_outage
        from evaluate import build_policy
        for method in ("grouped", "per"):
            checkpoint = checkpoint_dir / f"ddqn_{method}_burst25_L4_seed{train_seed}.pt"
            identity = json.dumps([method, "burst25_L4", train_seed], separators=(",", ":"))
            assert sha(checkpoint.read_bytes()) == manifest["policies"][identity]["checkpoint_sha256"]
            act = build_policy({"kind": "checkpoint", "path": checkpoint, "checkpoint_sha256": sha(checkpoint.read_bytes())})
            records, images, total, fires = [], [], 0.0, 0
            with closing(PredictPositionEnv(outage=make_outage("burst25_L8"))) as env:
                obs, done = env.reset(seed=seed), False
                while not done:
                    state = env.game.get_state()
                    frame = np.array(state.screen_buffer, copy=True)
                    if frame.shape[0] == 3:
                        frame = np.moveaxis(frame, 0, -1)
                    assert frame.ndim == 3 and frame.shape[-1] == 3, frame.shape
                    images.append(Image.fromarray(frame).resize((488, 366), Image.Resampling.NEAREST))
                    action = act(obs)
                    entry = env.history[-1]
                    records.append({"step": env.t, "delivered": bool(env.delivered), "detected": bool(entry[7]),
                                    "position_age": int(env.age) if env.initialized else None, "action": action})
                    obs, reward, done, info = env.step(action)
                    total += reward
                    fires += action == 3
            result = {"return": round(total, 6), "hit": int(info["hit"]), "outcome": "hit" if info["hit"] else "timeout" if info["timeout"] else "miss",
                      "length": info["t"], "missing_fraction": round(info["missing_fraction"], 6), "fire_actions": fires}
            assert all(result[k] == type(result[k])(expected[method][k]) for k in result), (method, result, expected[method])
            trace[method] = {"result": result, "steps": records, "checkpoint_sha256": sha(checkpoint.read_bytes())}
            shots[method] = images

    paired = [r["steps"] for r in trace.values()]
    assert all(a["delivered"] == b["delivered"] for a, b in zip(*paired))
    duration = max(map(len, shots.values()))
    action_names = ("wait", "turn left", "turn right", "fire")
    def draw_frame(i):
        canvas = Image.new("RGB", (1104, 704), "#0e1c2b")
        d = ImageDraw.Draw(canvas)
        d.text((32, 19), f"ViZDoom | {series_label}", font=fonts[34], fill="#eef5fb")
        d.text((33, 69), f"L4 training → L8 test  •  training seed {train_seed}  •  test ID {seed}  •  observer view", font=fonts[20], fill="#a9c2d7")
        for method, x, label in (("grouped", 32, "Grouped PER"), ("per", 584, "Standard PER")):
            d.text((x, 118), label, font=fonts[26], fill="#eef5fb")
            frames, records = shots[method], trace[method]["steps"]
            done = i >= len(frames)
            k = min(i, len(frames) - 1)
            rec = records[k]
            canvas.paste(frames[k], (x, 161))
            status, ink = ("EPISODE ENDED", "#a9c2d7") if done else ("OBSERVATION DELIVERED", "#64e1b5") if rec["delivered"] else ("OUTAGE · no new target observation", "#ffae91")
            if done:
                outcome = trace[method]["result"]["outcome"]
                badge = "#237e64" if outcome == "hit" else "#a94e37"
                d.rounded_rectangle((x + 14, 176, x + 172, 221), radius=8, fill=badge)
                d.text((x + 29, 182), outcome.upper(), font=fonts[26], fill="white")
            d.text((x, 547), status, font=fonts[20], fill=ink)
            age = "none" if rec["position_age"] is None else str(rec["position_age"])
            detail = f"Outcome: {trace[method]['result']['outcome']}  |  last frame held" if done else f"Step {k:02d}  |  Action: {action_names[rec['action']]}  |  Stored position age: {age}"
            d.text((x, 578), detail, font=fonts[16], fill="#dbe9f5")
            for j, r in enumerate(records):
                a = x + j * 6
                d.rectangle((a, 609, a + 4, 620), fill="#cf785d" if not r["delivered"] else "#386b70")
                if j == k and not done:
                    d.rectangle((a - 1, 606, a + 5, 624), outline="#eef5fb")
        d.text((32, 658), "The policies receive a feature vector, not these pixels. One episode illustrates behavior.", font=fonts[16], fill="#a9c2d7")
        return canvas

    with imageio.get_writer(str(output.with_suffix(".mp4")), fps=6, codec="libx264", quality=7,
                            macro_block_size=16, ffmpeg_log_level="error", pixelformat="yuv420p") as writer:
        for i in range(duration + 12):
            frame = draw_frame(i)
            writer.append_data(np.asarray(frame))
    output.with_suffix(".json").write_text(json.dumps({"checkpoint_source_commit": revision, "series": series, "eval_seed": seed, "train_seed": train_seed,
        "train_regime": "burst25_L4", "test_condition": "burst25_L8", "assets_sha256": assets,
        "matched_archived_episode_metrics": True, "shared_delivery_prefix": True, "policies": trace}, indent=2), encoding="utf-8")



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, help="directory with the local ViZDoom and imageio packages")
    parser.add_argument("--series", choices=SERIES)
    parser.add_argument("--seed", type=int, choices=TEST_IDS)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    vendor = args.vendor.resolve() if args.vendor else None
    if vendor:
        sys.path.insert(1, str(vendor))
    if args.series and args.seed is not None:
        video(args.series, args.seed, vendor)
        return
    if args.series or args.seed is not None:
        parser.error("--series and --seed must be supplied together")
    # Each fresh process initializes the native engine exactly once.
    vendor_args = ["--vendor", str(vendor)] if vendor else []
    for series in SERIES:
        for seed in TEST_IDS:
            subprocess.run([sys.executable, __file__, "--series", series,
                            "--seed", str(seed), *vendor_args], check=True)


if __name__ == "__main__":
    main()
