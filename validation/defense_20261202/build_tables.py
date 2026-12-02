"""Verify the published grids and rebuild the report tables from episode data."""
from collections import defaultdict
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from evaluation_data import episode_key, read_episode_csv
from paired_stats import compare

METHODS = {"grouped": "Grouped PER", "per": "PER", "uniform": "Uniform", "mixture": "Mixture"}
TESTS = {"clean": "Clean", "indep25": "Independent 25\\%", "burst25_L4": "Burst L4", "burst25_L8": "Burst L8"}
KAGGLE = REPO / "results/final"
LOCAL = REPO / "validation/study_l4_20261202"
CASE_IDS = range(9_000_000, 9_000_100)
SERIES = (
    ("Kaggle", KAGGLE / "heldout/eval_heldout.csv", ("clean", "burst25_L4"), (0, 1, 2), 2.5e-4, 250, KAGGLE / "runs", KAGGLE / "checkpoints"),
    ("Laptop", LOCAL / "heldout_all_conditions.csv", ("burst25_L4",), (3, 4, 5), 1e-4, 1000, LOCAL / "policies", LOCAL / "policies"),
)
NL = "\n"
ROW = r" \\"


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verified_series():
    output = {}
    for series, path, regimes, seeds, lr, sync, configs, checkpoints in SERIES:
        manifest = json.loads(path.with_suffix(".csv.manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "complete" and manifest["seed_scope"] == "held-out"
        assert manifest["csv_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        rows = read_episode_csv(path)
        keys = set(product(METHODS, regimes, seeds, TESTS, CASE_IDS))
        if series == "Kaggle":
            keys |= set(product(("random",), ("-",), (-1,), TESTS, CASE_IDS))
        assert set(map(episode_key, rows)) == keys
        assert len(rows) == len(keys) == manifest["rows"]
        for method, regime, seed in product(METHODS, regimes, seeds):
            stem = f"ddqn_{method}_{regime}_seed{seed}"
            config = json.loads((configs / f"{stem}_config.json").read_text(encoding="utf-8"))
            assert (config["status"], config["experiment_kind"], config["training_steps"], config["optimizer_steps"]) == ("complete", "training", 300_000, 73_751)
            assert (config["sampler"], config["condition"], config["seed"]) == (method, regime, seed)
            assert (config["learning_rate"], config["target_sync_every"]) == (lr, sync)
            key = json.dumps([method, regime, seed], separators=(",", ":"))
            assert manifest["policies"][key]["verified_training_manifest"]
            assert config["checkpoint_sha256"] == manifest["policies"][key]["checkpoint_sha256"]
            assert config["checkpoint_sha256"] == hashlib.sha256((checkpoints / f"{stem}.pt").read_bytes()).hexdigest()
        output[series] = (regimes, rows)
    return output


def emit(name, lines):
    (HERE / name).write_text(NL.join(lines) + NL, encoding="utf-8")


def tex_table(headers, align, entries):
    return [r"\begin{tabular}{" + align + "}", r"\toprule", " & ".join(headers) + ROW,
            r"\midrule", *(" & ".join(row) + ROW for row in entries),
            r"\bottomrule", r"\end{tabular}"]


def comparison_table(series):
    output = []
    pairs = (("grouped", "per"), ("grouped", "mixture"), ("grouped", "uniform"), ("mixture", "per"))
    for name, (_, rows) in series.items():
        for a, b in pairs:
            s = compare(rows, a, b, "burst25_L4", "burst25_L8")
            output.append((name, f"{METHODS[a]} minus {METHODS[b]}", f"{100*s['diff']:+.2f}",
                           f"$[{100*s['ci_low']:+.2f},\\ {100*s['ci_high']:+.2f}]$",
                           " / ".join(f"{100*d:+.0f}" for d in s["seed_diffs"])))
    emit("comparisons.tex", tex_table(("Series", "L8 contrast", "Effect (pp)", "95\\% interval (pp)", "By seed (pp)"), "llrrr", output))


def outcomes_tables(series):
    for name, (regimes, rows) in series.items():
        grid = defaultdict(list)
        for row in rows:
            grid[row["train_regime"], row["method"], row["condition"]].append(row)
        for regime in regimes:
            table = []
            for method, test in product(METHODS, TESTS):
                cell = grid[regime, method, test]
                hits = sum(r["hit"] for r in cell)
                misses = sum(r["outcome"] == "miss" for r in cell)
                timeouts = sum(r["outcome"] == "timeout" for r in cell)
                assert len(cell) == 300 and hits + misses + timeouts == 300
                label = METHODS[method] if test == "clean" else ""
                table.append((label, TESTS[test], f"{hits}/300", f"{hits/3:.2f}", f"{mean(r['return'] for r in cell):+.3f}",
                              f"{misses/3:.2f}", f"{timeouts/3:.2f}"))
            suffix = "clean" if regime == "clean" else "L4"
            emit(f"{name.lower()}_{suffix}.tex", tex_table(
                ("Sampler", "Test", "Hits", "Hit (\\%)", "Mean return", "Miss (\\%)", "Timeout (\\%)"), "llrrrrr", table))


def allocation_table():
    out = []
    dat = (
        ("Kaggle", KAGGLE / "replay_allocation.csv", "buffer_outage_share_time_matched", "replay_outage_share"),
        ("Laptop", LOCAL / "replay_allocation.csv", "buffer_outage_fraction", "sample_outage_fraction"),
    )
    for series, path, buffer_key, replay_key in dat:
        rows = csv_rows(path)
        for method in METHODS:
            selected = [r for r in rows if r["sampler"] == method and r.get("train_regime", "burst25_L4") == "burst25_L4"]
            assert len(selected) == 3
            buf, draw = ([float(r[key]) for r in selected] for key in (buffer_key, replay_key))
            out.append((series, METHODS[method], f"{100*mean(buf):.2f}", f"{100*mean(draw):.2f}",
                        f"{100*(mean(draw)-mean(buf)):+.2f}"))
    emit("allocation.tex", tex_table(("Series", "Sampler", "Buffer (\\%)", "Replay (\\%)", "Difference (pp)"), "llrrr", out))


if __name__ == "__main__":
    data = verified_series()
    comparison_table(data)
    outcomes_tables(data)
    allocation_table()
    print("Verified 36 checkpoints and 14,800 evaluation rows. Wrote the LaTeX tables.")
