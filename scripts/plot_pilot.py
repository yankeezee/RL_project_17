"""Plot the committed, exploratory four-sampler pilot without smoothing or CIs.

Run from the repository root:
    python -m scripts.plot_pilot --output validation/pilot_telemetry.png
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


METHODS = ("uniform", "per", "mixture", "grouped")
STYLES = {
    "uniform": {"color": "#64748b", "linestyle": "--", "linewidth": 3.0},
    "per": {"color": "#d95743", "linestyle": "-", "linewidth": 1.6},
    "mixture": {"color": "#8760be", "linestyle": "-", "linewidth": 1.6},
    "grouped": {"color": "#148b83", "linestyle": "-", "linewidth": 1.5},
}


def read_pilot(directory):
    expected = {f"ddqn_{method}_burst25_L4_seed0_logs.csv" for method in METHODS}
    actual = {path.name for path in directory.glob("*_logs.csv")}
    if actual != expected:
        raise ValueError(f"Expected exactly the four seed-0 L4 pilot logs; "
                         f"missing={sorted(expected-actual)}, extra={sorted(actual-expected)}")
    result, common_steps = {}, None
    for method in METHODS:
        with (directory/f"ddqn_{method}_burst25_L4_seed0_logs.csv").open(
                encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        if not rows:
            raise ValueError(f"Empty pilot log: {method}")
        steps = [int(row["step"]) for row in rows]
        if steps[-1] != 100000 or steps[0] <= 0 or any(b <= a for a, b in zip(steps, steps[1:])):
            raise ValueError(f"Invalid or non-100k step grid: {method}")
        if common_steps is not None and steps != common_steps:
            raise ValueError("The four pilot logs must have the same reporting steps")
        common_steps = steps
        plotted = []
        for row, step in zip(rows, steps):
            if row["sampler"] != method or int(row["seed"]) != 0 or row["condition"] != "burst25_L4":
                raise ValueError(f"Mixed run identities in {method}")
            hit, epsilon, beta = (float(row[key]) for key in ("train_hit_rate", "epsilon", "beta"))
            if not all(math.isfinite(x) and 0 <= x <= 1 for x in (hit, epsilon, beta)):
                raise ValueError(f"Invalid hit rate or schedule value in {method} at {step}")
            ratio = float(row["expected_oversampling_ratio"])
            if int(row["optimizer_steps"]) == 0:
                # No replay allocation exists during warm-up: omit from both panels.
                continue
            if not math.isfinite(ratio) or ratio <= 0:
                raise ValueError(f"Invalid post-warm-up expected allocation in {method} at {step}")
            plotted.append((step, hit, ratio))
        if not plotted or float(rows[-1]["beta"]) != 1.0:
            raise ValueError(f"Incomplete replay/schedule data: {method}")
        result[method] = plotted
    if any([r[0] for r in result[m]] != [r[0] for r in result[METHODS[0]]] for m in METHODS[1:]):
        raise ValueError("Post-warm-up reporting grids differ")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/areg_pilot"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = read_pilot(args.input)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    fig.subplots_adjust(left=.075, right=.98, bottom=.23, top=.72, wspace=.28)
    for method in METHODS:
        points = data[method]
        x = [p[0] for p in points]
        axes[0].plot(x, [p[1] for p in points], label=method, **STYLES[method])
        axes[1].plot(x, [p[2] for p in points], label=method, **STYLES[method])
    axes[0].set_title("Training rolling hit rate\nε-greedy episodes; not greedy evaluation", fontsize=11, pad=12)
    axes[0].set_ylabel("Hit fraction over the last ≤100 training episodes")
    axes[0].set_ylim(bottom=0)
    axes[1].set_title("Expected replay allocation relative to buffer share\nReported windows of up to 250 optimizer updates", fontsize=11, pad=12)
    axes[1].set_ylabel("Expected outage-tag share / buffer outage-tag share")
    axes[1].axhline(1, color="#111827", linestyle=":", linewidth=1, zorder=0)
    for ax in axes:
        ax.set_xlabel("Collected decisions (including warm-up)")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value/1000:g}k"))
        ax.set_xlim(0, 100000)
        ax.grid(alpha=.18)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("EXPLORATORY PILOT — one training seed (0)\n"
                 "L4 burst training, 100k decisions • not held-out L8 evaluation",
                 fontsize=15, fontweight="bold", y=.96)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(.5, .105), frameon=False)
    fig.text(.5, .065,
             "Raw reported points joined without additional smoothing; warm-up replay NaNs omitted. No CI or error bars.",
             ha="center", fontsize=9, color="#475569")
    fig.text(.5, .025,
             "Pilot β reaches 1 at 100k; ε falls from 1 to 0.05. Uniform and grouped expected-allocation curves coincide at 1.",
             ha="center", fontsize=9, color="#475569")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Saved {args.output}; plotted " + ", ".join(f"{m}: {len(data[m])} points" for m in METHODS))


if __name__ == "__main__":
    main()
