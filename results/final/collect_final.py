"""Collect the small outputs of the main grid and the held-out evaluation into results/final/.

Run from the repository root, after the downloads and the replay analysis:
    python -I results/final/collect_final.py
Inputs (not tracked by git, too large):
    results/main/<regime>-seed<k>/study/   six main-grid notebook outputs
    results/main/analysis/                 scripts/plot_diagnostics.py outputs
    results/heldout/heldout/               held-out evaluation notebook output
"""
import csv
import gzip
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

MAIN, HELDOUT, ANALYSIS = Path("results/main"), Path("results/heldout/heldout"), Path("results/main/analysis")
DEST = Path("results/final")
SAMPLERS = ("uniform", "per", "mixture", "grouped")
REGIMES, SEEDS = ("clean", "burst25_L4"), (0, 1, 2)
CONDITIONS = ("clean", "indep25", "burst25_L4", "burst25_L8")
THIRDS = ((0, 100_000), (100_000, 200_000), (200_000, 300_000))

for sub in ("runs", "heldout", "figures", "checkpoints"):
    shutil.rmtree(DEST / sub, ignore_errors=True)
    (DEST / sub).mkdir(parents=True)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else ""


# 1. Per-run files (same layout as results/areg_pilot/) and the notebook manifests.
runs = []
for regime in REGIMES:
    for seed in SEEDS:
        study = MAIN / f"{regime}-seed{seed}" / "study"
        shutil.copy2(study / f"main_{regime}_seed{seed}_manifest.json", DEST / "runs")
        shutil.copy2(study / "diagnostics" / "replay_logs_sha256.json",
                     DEST / "runs" / f"replay_logs_sha256_{regime}_seed{seed}.json")
        for sampler in SAMPLERS:
            run = f"ddqn_{sampler}_{regime}_seed{seed}"
            for suffix in ("_config.json", "_logs.csv", "_summary.csv"):
                shutil.copy2(study / f"{run}{suffix}", DEST / "runs")
            config = json.loads((study / f"{run}_config.json").read_text())
            assert hashlib.sha256((study / f"{run}.pt").read_bytes()).hexdigest() == config["checkpoint_sha256"], run
            shutil.copy2(study / f"{run}.pt", DEST / "checkpoints")
            (DEST / "runs" / f"{run}_frozen").mkdir()
            shutil.copy2(study / f"{run}_frozen" / "analysis" / "summary.json",
                         DEST / "runs" / f"{run}_frozen" / "summary.json")
            runs.append((regime, seed, sampler, run, study))

# 2. Held-out evaluation: raw episodes, manifests, reports.
for f in HELDOUT.iterdir():
    shutil.copy2(f, DEST / "heldout")
episodes = list(csv.DictReader(open(HELDOUT / "eval_heldout.csv", newline="", encoding="utf-8")))
by_policy = defaultdict(list)
for r in episodes:
    by_policy[(r["method"], r["train_regime"], r["train_seed"], r["condition"])].append(r)
heldout_rows = []
for (method, regime, seed, condition), rs in sorted(by_policy.items()):
    heldout_rows.append({
        "method": method, "train_regime": regime, "train_seed": seed, "test_condition": condition,
        "episodes": len(rs), "hit_rate": mean(float(r["hit"]) for r in rs),
        "mean_return": mean(float(r["return"]) for r in rs),
        "miss_rate": mean(r["outcome"] == "miss" for r in rs),
        "timeout_rate": mean(r["outcome"] == "timeout" for r in rs),
        "mean_length": mean(float(r["length"]) for r in rs),
        "mean_missing_fraction": mean(float(r["missing_fraction"]) for r in rs)})
write_csv(DEST / "heldout_by_policy.csv", heldout_rows)

# 3. Replay allocation: official whole-run ratio (plot_diagnostics), the same total
# recomputed from the log, by thirds of training, and the frozen-buffer analysis.
alloc_rows = []
for regime, seed, sampler, run, study in runs:
    official = json.loads((ANALYSIS / "replay" / f"{run}.allocation.json").read_text())
    frozen = json.loads((study / f"{run}_frozen" / "analysis" / "summary.json").read_text())
    tot = defaultdict(float)
    with gzip.open(study / "diagnostics" / f"{run}.batches.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            g1 = r["groups"]["1"]
            for i, (lo, hi) in enumerate(THIRDS):
                if lo < r["decisions"] <= hi:
                    tot[f"draws{i}"] += r["batch_size"]
                    tot[f"obs{i}"] += g1["sample_count"]
                    tot[f"exp{i}"] += g1["expected_count_from_buffer_share"]
            tot["draws"] += r["batch_size"]
            tot["obs"] += g1["sample_count"]
            tot["exp"] += g1["expected_count_from_buffer_share"]
    assert tot["draws"] == official["draws"] and tot["obs"] == official["outage_draws"], run
    assert abs(tot["exp"] - official["expected_outage_draws_from_time_matched_occupancy"]) < 1e-6 * tot["draws"], run
    row = {"run": run, "sampler": sampler, "train_regime": regime, "train_seed": seed,
           "draws": int(tot["draws"]), "outage_draws": int(tot["obs"]),
           "expected_outage_draws_time_matched": round(tot["exp"], 3),
           "replay_outage_share": tot["obs"] / tot["draws"],
           "buffer_outage_share_time_matched": tot["exp"] / tot["draws"],
           "allocation_ratio": official["allocation_ratio"] if tot["exp"] else "",
           "allocation_difference": official["allocation_difference"]}
    for i, (lo, hi) in enumerate(THIRDS):
        row[f"allocation_ratio_{lo // 1000}k_{hi // 1000}k"] = tot[f"obs{i}"] / tot[f"exp{i}"] if tot[f"exp{i}"] else ""
    row["frozen_buffer_outage_fraction"] = frozen["buffer_outage_fraction"]
    for m in SAMPLERS:
        row[f"frozen_allocation_ratio_{m}"] = frozen["methods"][m]["allocation_ratio"] if frozen["buffer_outage_fraction"] else ""
    alloc_rows.append(row)
write_csv(DEST / "replay_allocation.csv", alloc_rows)

# 4. One row per run: training facts, curve, held-out score in its own regime and on L8.
score = {(r["method"], r["train_regime"], r["train_seed"], r["test_condition"]): r for r in heldout_rows}
alloc = {r["run"]: r for r in alloc_rows}
all_rows = []
for regime, seed, sampler, run, study in runs:
    cfg = json.loads((study / f"{run}_config.json").read_text())
    logs = list(csv.DictReader(open(study / f"{run}_logs.csv", newline="", encoding="utf-8")))
    row = {"run": run, "sampler": sampler, "train_regime": regime, "train_seed": seed,
           "decisions": cfg["training_steps"], "optimizer_steps": cfg["optimizer_steps"],
           "learning_rate": cfg["learning_rate"], "target_sync_every": cfg["target_sync_every"],
           "experiment_kind": cfg["experiment_kind"], "git_commit": cfg["git_commit"][:7],
           "training_minutes": round(cfg["training_seconds"] / 60, 1),
           "train_hit_rate_last_25k": mean(float(r["train_hit_rate"]) for r in logs
                                           if int(r["step"]) > cfg["training_steps"] - 25_000),
           "allocation_ratio": alloc[run]["allocation_ratio"]}
    for c in CONDITIONS:
        row[f"heldout_hit_{c}"] = score[(sampler, regime, str(seed), c)]["hit_rate"]
    all_rows.append(row)
write_csv(DEST / "all_runs.csv", all_rows)

# 5. Replay diagnostic figures (one per run) from plot_diagnostics.
for png in sorted((ANALYSIS / "replay").glob("*.png")):
    shutil.copy2(png, DEST / "figures" / png.name)
for d in sorted((ANALYSIS / "frozen").iterdir()):
    shutil.copy2(d / "frozen_probabilities.png", DEST / "figures" / f"{d.name}_frozen.png")
print("done")
