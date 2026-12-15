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
# One row per method, three measures side by side. Big dot = mean of the 3
# training seeds, small dots = each seed, thin bar = seed range.
regime = "burst25_L4"
ROWS = ("uniform", "per", "mixture", "grouped")


def eff_of(s, k):
    return next(e["mean_train_hit_rate_0_300k"] for e in eff
                if e["method"] == s and e["train_regime"] == regime and e["train_seed"] == k)


panels = [
    ("Outage replay vs. fair share", "outage transitions replayed ÷ their buffer share",
     lambda s, k: float(alloc[(s, regime, k)]["allocation_ratio"]), (0.97, 1.16), 1.0, "fair share", "{:.2f}"),
    ("Learning during training", "mean training hit rate over 0-300k decisions",
     eff_of, (0.09, 0.175), None, None, "{:.3f}"),
    ("Held-out hit rate", "tested on L8 bursts, 100 shared seeds",
     lambda s, k: heldout_hit(s, regime, k, "burst25_L8"), (0.0, 0.30), random_hit["burst25_L8"],
     "random agent", "{:.3f}"),
]
fig, axes = plt.subplots(1, 3, figsize=(16, 4.9), sharey=True)
fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.17, wspace=0.12)
for ax, (title, subtitle, get, xlim, ref, ref_label, fmt) in zip(axes, panels):
    if ref is not None:
        ax.axvline(ref, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)), zorder=1)
        ax.text(ref, -0.75, ref_label, ha="center", va="bottom", fontsize=10, color=MUTED)
    for y, s in enumerate(ROWS):
        vals = [get(s, k) for k in SEEDS]
        m = float(np.mean(vals))
        ax.plot([min(vals), max(vals)], [y, y], color=COLOR[s], alpha=0.35, linewidth=7,
                solid_capstyle="round", zorder=2)
        ax.scatter(vals, [y] * 3, s=38, color=COLOR[s], edgecolors="white", linewidths=1.2, zorder=3)
        ax.scatter(m, y, s=230, color=COLOR[s], edgecolors="white", linewidths=2.5, zorder=4)
        ax.text(max(vals) + (xlim[1] - xlim[0]) * 0.035, y, fmt.format(m), va="center", ha="left",
                fontsize=13, fontweight="bold", color=INK)
    ax.set_xlim(*xlim)
    ax.set_ylim(len(ROWS) - 0.4, -0.9)
    if ref == 1.0:
        ax.set_xticks([1.00, 1.05, 1.10, 1.15])
    ax.set_yticks(range(len(ROWS)), [LABEL[s] for s in ROWS], fontsize=14, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", labelsize=11)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.text(0, 1.20, title, transform=ax.transAxes, fontsize=16, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.07, subtitle, transform=ax.transAxes, fontsize=11.5, color=MUTED, va="bottom")
fig.text(0.085, 0.025, "Trained with L4 bursts. Big dot = mean of 3 training seeds, small dots = each seed, "
         "bar = range across seeds.", fontsize=11, color=MUTED)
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
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

PAIR_LABEL = {("grouped", "per"): "Grouped − PER", ("grouped", "mixture"): "Grouped − Mixture",
              ("grouped", "uniform"): "Grouped − Uniform", ("mixture", "per"): "Mixture − PER"}
ACCENT, SEED_INK, BAND = "#257de0", "#8c8c8c", "#fdf3dc"
hit = [c for c in comparisons if c["metric"] == "hit"]


def forest(regime, path, title, note=None):
    fig, ax = plt.subplots(figsize=(9.8, 7.4))
    fig.subplots_adjust(left=0.22, right=0.70, top=0.86, bottom=0.12)
    text_at = blended_transform_factory(ax.transAxes, ax.transData)
    y, header_rows = 0.0, []
    for a, b in PLANNED_PAIRS:
        header_rows.append((y, PAIR_LABEL[(a, b)]))
        y += 0.9
        for c in CONDITIONS:
            r = next(x for x in hit if (x["a"], x["b"], x["train_regime"], x["test_condition"]) == (a, b, regime, c))
            if r["primary"]:
                ax.axhspan(y - 0.45, y + 0.45, color=BAND, zorder=0, linewidth=0)
            ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=ACCENT, linewidth=3.2,
                    solid_capstyle="round", zorder=2)
            ax.scatter([r[f"diff_seed{k}"] for k in SEEDS], [y] * 3, marker="|", s=90,
                       color=SEED_INK, linewidths=1.6, zorder=3)
            ax.scatter(r["diff"], y, s=62, facecolor="white", edgecolor=ACCENT, linewidths=2.2, zorder=4)
            ax.text(-0.015, y, COND_SHORT[c], transform=text_at, ha="right", va="center",
                    fontsize=9.5, color=INK)
            weight = "bold" if r["primary"] else "normal"
            ax.text(1.03, y, f"{r['diff']:+.3f}", transform=text_at, ha="left", va="center",
                    fontsize=9.5, color=INK, fontweight=weight, family="DejaVu Sans Mono")
            ax.text(1.20, y, f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]", transform=text_at,
                    ha="left", va="center", fontsize=9.5, color=MUTED, fontweight=weight,
                    family="DejaVu Sans Mono")
            if r["primary"]:
                ax.text(1.03, y + 0.42, "primary comparison", transform=text_at, ha="left",
                        va="top", fontsize=8, color="#9a6a00")
            y += 1
        y += 0.6
    for hy, label in header_rows:
        ax.text(-0.015, hy, label, transform=text_at, ha="right", va="center", fontsize=10,
                fontweight="bold", color=INK)
    ax.text(1.03, -0.9, "mean", transform=text_at, ha="left", va="center", fontsize=8.5, color=MUTED)
    ax.text(1.20, -0.9, "95% CI", transform=text_at, ha="left", va="center", fontsize=8.5, color=MUTED)
    ax.axvline(0, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.set_ylim(y - 0.4, -1.4)
    ax.set_xlim(-0.25, 0.25)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference in held-out hit rate (a − b)")
    fig.text(0.02, 0.965, title, fontsize=12.5, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.925, "95% nested paired bootstrap CI · 3 training seeds × 100 shared held-out seeds",
             fontsize=9.5, color=MUTED, va="top")
    handles = [Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=ACCENT,
                      markeredgewidth=2.2, markersize=8, label="mean difference"),
               Line2D([], [], color=ACCENT, linewidth=3.2, solid_capstyle="round", label="95% CI"),
               Line2D([], [], marker="|", linestyle="none", color=SEED_INK, markersize=10,
                      markeredgewidth=1.6, label="each training seed")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncols=3, fontsize=9)
    if note:
        fig.text(0.98, 0.012, note, ha="right", va="bottom", fontsize=8.5, color=MUTED)
    fig.savefig(path, dpi=170)
    plt.close(fig)


forest("burst25_L4", OUT / "paired_differences_ci.png",
       "Held-out hit-rate differences — trained with L4 bursts")
forest("clean", OUT / "paired_differences_ci_clean.png",
       "Held-out hit-rate differences — trained on clean observations",
       note="Grouped − PER is 0 by construction: with no outage transitions, grouped = PER.")
print("main table and paired differences written")
