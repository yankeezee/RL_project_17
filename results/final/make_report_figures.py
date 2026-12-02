"""Report figures and tables from the tracked files in results/final/.

Run from the repository root:
    python results/final/make_report_figures.py
Writes results/final/report/. Inputs: results/final/runs/, results/final/heldout/,
results/final/replay_allocation.csv. Comparisons use paired_stats.compare (the
same function and bootstrap seed as the stats_*.txt reports).
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from paired_stats import PLANNED_PAIRS, compare, read_results  # noqa: E402

FINAL = Path("results/final")
OUT = FINAL / "report"
OUT.mkdir(exist_ok=True)
SAMPLERS = ("uniform", "per", "mixture", "grouped")
LABEL = {"uniform": "Uniform", "per": "PER", "mixture": "Mixture", "grouped": "Grouped"}
REGIMES, SEEDS = ("clean", "burst25_L4"), (0, 1, 2)
CONDITIONS = ("clean", "indep25", "burst25_L4", "burst25_L8")
METRICS = ("hit", "return", "miss", "timeout")
# Validated categorical palette (light surface), fixed order; markers and line
# styles give a second, non-color encoding.
COLOR = {"uniform": "#257de0", "per": "#f47230", "mixture": "#00b894", "grouped": "#f2a600"}
MARKER = {"uniform": "o", "per": "s", "mixture": "^", "grouped": "D"}
STYLE = {"uniform": "-", "per": "--", "mixture": "-.", "grouped": ":"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "legend.frameon": False, "figure.facecolor": "white"})


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{path}: {len(rows)} rows")


def run_name(sampler, regime, seed):
    return f"ddqn_{sampler}_{regime}_seed{seed}"


logs = {(s, r, k): read_csv(FINAL / "runs" / f"{run_name(s, r, k)}_logs.csv")
        for s in SAMPLERS for r in REGIMES for k in SEEDS}
configs = {(s, r, k): json.loads((FINAL / "runs" / f"{run_name(s, r, k)}_config.json").read_text())
           for s in SAMPLERS for r in REGIMES for k in SEEDS}
alloc = {(row["sampler"], row["train_regime"], int(row["train_seed"])): row
         for row in read_csv(FINAL / "replay_allocation.csv")}
episodes = read_results(FINAL / "heldout" / "eval_heldout.csv")


def heldout_hit(sampler, regime, seed, condition):
    v = [r["hit"] for r in episodes if r["method"] == sampler and r["train_regime"] == regime
         and r["train_seed"] == seed and r["condition"] == condition]
    assert len(v) == 100
    return float(np.mean(v))


random_hit = {c: float(np.mean([r["hit"] for r in episodes if r["method"] == "random" and r["condition"] == c]))
              for c in CONDITIONS}

# ---------------------------------------------------------------- 1. comparisons
comparisons = []
for a, b in PLANNED_PAIRS:
    for regime in REGIMES:
        for condition in CONDITIONS:
            for metric in METRICS:
                c = compare(episodes, a, b, regime, condition, metric)
                row = {"a": a, "b": b, "train_regime": regime, "test_condition": condition,
                       "metric": metric, "mean_a": c["mean_a"], "mean_b": c["mean_b"],
                       "diff": c["diff"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
                       "ci_excludes_0": c["resolved"],
                       "primary": (a, b, regime, condition, metric) == ("grouped", "per", "burst25_L4", "burst25_L8", "hit")}
                for k, d in zip(c["train_seeds"], c["seed_diffs"]):
                    row[f"diff_seed{k}"] = float(d)
                comparisons.append(row)
write_csv(OUT / "comparisons.csv", comparisons)

# ---------------------------------------------------------------- 2. held-out table
table = []
for regime in REGIMES:
    for condition in CONDITIONS:
        for s in SAMPLERS:
            rows = [r for r in episodes if r["method"] == s and r["train_regime"] == regime
                    and r["condition"] == condition]
            per_seed = [heldout_hit(s, regime, k, condition) for k in SEEDS]
            table.append({"train_regime": regime, "test_condition": condition, "method": s,
                          "hit_rate": float(np.mean([r["hit"] for r in rows])),
                          **{f"hit_seed{k}": h for k, h in zip(SEEDS, per_seed)},
                          "mean_return": float(np.mean([r["return"] for r in rows])),
                          "miss_rate": float(np.mean([r["outcome"] == "miss" for r in rows])),
                          "timeout_rate": float(np.mean([r["outcome"] == "timeout" for r in rows])),
                          "random_hit_rate": random_hit[condition]})
write_csv(OUT / "heldout_table.csv", table)

# ---------------------------------------------------------------- 3. wall-clock cost
wall = []
for regime in REGIMES:
    for s in SAMPLERS:
        minutes = [configs[(s, regime, k)]["training_seconds"] / 60 for k in SEEDS]
        def col(name):
            v = [float(r[name]) for k in SEEDS for r in logs[(s, regime, k)]
                 if int(r["optimizer_steps"]) > 0 and r[name] not in ("", "nan")]
            return 1000 * float(np.mean(v))
        wall.append({"train_regime": regime, "method": s,
                     "training_minutes_mean": float(np.mean(minutes)),
                     "training_minutes_min": min(minutes), "training_minutes_max": max(minutes),
                     "sampler_ms_per_batch": col("sampler_seconds"),
                     "priority_update_ms_per_batch": col("priority_update_seconds")})
write_csv(OUT / "wallclock.csv", wall)

# ---------------------------------------------------------------- 4. sample efficiency
def curve(s, r, k):
    rows = logs[(s, r, k)]
    return (np.array([int(x["step"]) for x in rows]), np.array([float(x["train_hit_rate"]) for x in rows]))


eff = []
for regime in REGIMES:
    for s in SAMPLERS:
        for k in SEEDS:
            x, y = curve(s, regime, k)
            eff.append({"train_regime": regime, "method": s, "train_seed": k,
                        "mean_train_hit_rate_0_300k": float(np.mean(y)),
                        "train_hit_rate_last_25k": float(np.mean(y[x > 275_000])),
                        "allocation_ratio": alloc[(s, regime, k)]["allocation_ratio"],
                        "heldout_hit_own_regime": heldout_hit(s, regime, k, regime),
                        "heldout_hit_burst25_L8": heldout_hit(s, regime, k, "burst25_L8")})
write_csv(OUT / "sample_efficiency.csv", eff)

# ---------------------------------------------------------------- figure 1: learning curves
SMOOTH = 10
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
for ax, regime in zip(axes, REGIMES):
    for s in SAMPLERS:
        xs, ys = zip(*(curve(s, regime, k) for k in SEEDS))
        x, Y = xs[0], np.vstack(ys)
        assert all((xi == x).all() for xi in xs)
        # display only: centred 10-row (10k-decision) moving average; tables use raw rows
        kernel = np.ones(SMOOTH) / SMOOTH
        Y = np.vstack([np.convolve(y, kernel, mode="valid") for y in Y])
        x = x[SMOOTH // 2: SMOOTH // 2 + Y.shape[1]]
        ax.fill_between(x, Y.min(0), Y.max(0), color=COLOR[s], alpha=0.12, linewidth=0)
        ax.plot(x, Y.mean(0), color=COLOR[s], linestyle=STYLE[s], linewidth=2, label=LABEL[s])
    ax.set(title=f"Trained on {regime}", xlabel="Decisions collected", xlim=(0, 300_000))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    if regime == "clean":
        ax.text(0.02, 0.96, "Grouped = PER here (no outage transitions):\nthe two curves are identical",
                transform=ax.transAxes, va="top", fontsize=8.5, color=MUTED)
axes[0].set_ylabel("Training hit rate\n(last 100 episodes, ε-greedy)")
fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=4)
fig.suptitle("Learning curves: mean of 3 training seeds (band = min to max), 10k-decision moving average", color=INK, fontweight="bold")
fig.savefig(OUT / "learning_curves.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- figure 2: joint view (burst training)
regime = "burst25_L4"
panels = [("Outage allocation ratio\n(replayed / buffer share)", lambda s, k: float(alloc[(s, regime, k)]["allocation_ratio"]), 1.0, "fair share = 1"),
          ("Sample efficiency\n(mean training hit rate, 0-300k)", lambda s, k: next(e["mean_train_hit_rate_0_300k"] for e in eff if e["method"] == s and e["train_regime"] == regime and e["train_seed"] == k), None, None),
          ("Held-out hit rate\n(tested on burst25_L8)", lambda s, k: heldout_hit(s, regime, k, "burst25_L8"), random_hit["burst25_L8"], "random agent")]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), layout="constrained")
xpos = np.arange(len(SAMPLERS))
for ax, (title, get, ref, ref_label) in zip(axes, panels):
    if ref is not None:
        ax.axhline(ref, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
        ax.annotate(ref_label, (-0.45, ref), xytext=(0, 3), textcoords="offset points",
                    ha="left", va="bottom", fontsize=8.5, color=MUTED)
    for i, s in enumerate(SAMPLERS):
        vals = [get(s, k) for k in SEEDS]
        ax.scatter(i + np.array([-0.12, 0, 0.12]), vals, s=46, marker=MARKER[s], color=COLOR[s],
                   edgecolors="white", linewidths=1.5, zorder=3)
        ax.hlines(np.mean(vals), i - 0.28, i + 0.28, color=INK, linewidth=2, zorder=4)
    ax.set_xticks(xpos, [LABEL[s] for s in SAMPLERS])
    ax.set_xlim(-0.5, len(SAMPLERS) - 0.5)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", visible=False)
axes[2].set_ylim(bottom=0)
fig.suptitle("Trained on burst25_L4: replay allocation, sample efficiency and held-out hit rate\n"
             "dots = 3 training seeds (0, 1, 2 from left), black bar = mean",
             color=INK, fontweight="bold", fontsize=10.5)
fig.savefig(OUT / "joint_allocation_efficiency_hit.png", dpi=170)
plt.close(fig)

# ---------------------------------------------------------------- figure 3: held-out hit by condition
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, layout="constrained")
width = 0.19
for ax, regime in zip(axes, REGIMES):
    for i, s in enumerate(SAMPLERS):
        means = [next(t["hit_rate"] for t in table if t["train_regime"] == regime and t["test_condition"] == c and t["method"] == s) for c in CONDITIONS]
        xs = np.arange(len(CONDITIONS)) + (i - 1.5) * (width + 0.01)
        ax.bar(xs, means, width, color=COLOR[s], label=LABEL[s], edgecolor="white", linewidth=2)
        for c_i, c in enumerate(CONDITIONS):
            seeds = [heldout_hit(s, regime, k, c) for k in SEEDS]
            ax.scatter([xs[c_i]] * 3, seeds, s=9, color=INK, zorder=3)
    for c_i, c in enumerate(CONDITIONS):
        ax.hlines(random_hit[c], c_i - 0.45, c_i + 0.45, color=MUTED, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_xticks(np.arange(len(CONDITIONS)), CONDITIONS)
    ax.set(title=f"Trained on {regime}", xlabel="Test condition")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Held-out hit rate (100 seeds)")
axes[1].legend(loc="upper right", ncols=2)
fig.suptitle("Held-out hit rate by method, training regime and test condition\n"
             "bars = mean of 3 training seeds, dots = each seed, dashed = random agent",
             color=INK, fontweight="bold", fontsize=10.5)
fig.savefig(OUT / "heldout_hit_by_condition.png", dpi=170)
plt.close(fig)
print("figures written to", OUT)

# ---------------------------------------------------------------- 5. main results table
COND_SHORT = {"clean": "clean", "indep25": "indep25", "burst25_L4": "L4 bursts", "burst25_L8": "L8 bursts"}
main_rows, md = [], []
for regime in REGIMES:
    md += [f"**Trained on {regime}.** Held-out hit rate, mean of 3 training seeds × 100 "
           "test seeds (seed min-max in brackets).", "",
           "| method | " + " | ".join(COND_SHORT[c] for c in CONDITIONS) + " |",
           "|---|" + "---|" * len(CONDITIONS)]
    for s in SAMPLERS:
        cells, row = [], {"train_regime": regime, "method": s}
        for c in CONDITIONS:
            t = next(t for t in table if t["train_regime"] == regime and t["test_condition"] == c and t["method"] == s)
            seeds = [t[f"hit_seed{k}"] for k in SEEDS]
            row.update({f"hit_{c}": t["hit_rate"], f"hit_{c}_seed_min": min(seeds), f"hit_{c}_seed_max": max(seeds)})
            cells.append(f"{t['hit_rate']:.3f} ({min(seeds):.2f}-{max(seeds):.2f})")
        main_rows.append(row)
        md.append(f"| {LABEL[s]} | " + " | ".join(cells) + " |")
    md.append("| Random agent | " + " | ".join(f"{random_hit[c]:.3f}" for c in CONDITIONS) + " |")
    md.append("")
md.append("Grouped and PER are identical when trained on clean (no outage transitions, one group).")
write_csv(OUT / "main_results_table.csv", main_rows)
(OUT / "main_results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")

# ---------------------------------------------------------------- figure 4: paired differences with CIs
PAIR_LABEL = {("grouped", "per"): "Grouped − PER", ("grouped", "mixture"): "Grouped − Mixture",
              ("grouped", "uniform"): "Grouped − Uniform", ("mixture", "per"): "Mixture − PER"}
hit = [c for c in comparisons if c["metric"] == "hit"]
fig, axes = plt.subplots(1, 2, figsize=(12, 8.2), sharey=True, sharex=True, layout="constrained")
labels = []
for ax, regime in zip(axes, ("burst25_L4", "clean")):   # primary regime first
    y = 0
    ticks = []
    for a, b in PLANNED_PAIRS:
        for c in CONDITIONS:
            r = next(x for x in hit if (x["a"], x["b"], x["train_regime"], x["test_condition"]) == (a, b, regime, c))
            ink = INK if r["ci_excludes_0"] else MUTED
            ax.hlines(y, r["ci_low"], r["ci_high"], color=ink, linewidth=2.2 if r["primary"] else 1.6)
            ax.scatter([r[f"diff_seed{k}"] for k in SEEDS], [y] * 3, s=14, color=COLOR[a], alpha=0.75,
                       edgecolors="none", zorder=3)
            ax.scatter(r["diff"], y, s=70 if r["primary"] else 44, marker="D" if r["primary"] else "o",
                       color=INK, edgecolors="white", linewidths=1.5, zorder=4)
            ticks.append((y, f"{PAIR_LABEL[(a, b)]} | {COND_SHORT[c]}" + ("  (primary)" if r["primary"] else "")))
            y += 1
        y += 0.8
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_title(f"Trained on {regime}")
    ax.grid(axis="y", visible=False)
    labels = labels or ticks   # row labels of the first (burst-trained) panel, which holds the primary
axes[0].set_yticks([t for t, _ in labels], [l for _, l in labels], fontsize=8.5)
axes[0].invert_yaxis()
for ax in axes:
    ax.set_xlabel("Difference in held-out hit rate (a − b)")
axes[1].text(0.98, 0.995, "Clean training: grouped = PER (one group),\nso grouped − PER is 0 by construction",
             transform=axes[1].transAxes, ha="right", va="top", fontsize=8.5, color=MUTED)
fig.suptitle("Paired differences in held-out hit rate, 95% nested paired bootstrap CI\n"
             "black dot = mean over 3 training seeds × 100 test seeds; coloured dots = each training seed; "
             "black interval = CI excludes 0, grey = contains 0",
             color=INK, fontweight="bold", fontsize=10)
fig.savefig(OUT / "paired_differences_ci.png", dpi=170)
plt.close(fig)
print("main table and paired differences written")
