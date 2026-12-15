# Report figures and tables (2 December 2026)

Built by `python results/final/make_report_figures.py` (run from the repository
root). The script reads only the tracked files in `results/final/`. The
comparisons call `paired_stats.compare`, the same function and bootstrap seed
(0, 10,000 resamples) used for `../heldout/stats_*.txt`, so the numbers are the
same as in those reports.

## Files

| file | content |
|---|---|
| `learning_curves.png` | training hit rate against decisions, per training regime and method; mean of 3 seeds with a min-max band; 10k-decision moving average (display only) |
| `joint_allocation_efficiency_hit.png` | burst-trained runs: outage allocation ratio, sample efficiency and held-out hit rate on burst25_L8, side by side, one dot per seed |
| `heldout_hit_by_condition.png` | held-out hit rate for every method × training regime × test condition, with the seeds and the random agent |
| `main_results_table.md` / `.csv` | **main results table**: held-out hit rate per method × test condition, for both training regimes, mean of 3 seeds with the seed min-max, plus the random agent (the `.md` is ready to paste) |
| `paired_differences_ci.png` | **paired differences with 95 % CIs, trained with L4 bursts**: the 4 planned pairs × 4 test conditions. Each row shows the mean difference (circle), the CI (line), each training seed's difference (ticks) and the values; the primary comparison is highlighted |
| `paired_differences_ci_clean.png` | the same for clean-trained runs (grouped − PER is 0 by construction) |
| `comparisons.csv` | all 128 planned comparisons: 4 pairs × 2 regimes × 4 test conditions × 4 metrics. Columns: difference, 95 % CI, seed-level differences, and a `primary` flag |
| `heldout_table.csv` | held-out means per method × regime × test condition: hit (overall and per seed), return, miss, timeout, random-agent hit |
| `sample_efficiency.csv` | per run: mean training hit rate over 0-300k, last 25k, allocation ratio, held-out hit in its own regime and on burst25_L8 |
| `wallclock.csv` | training minutes, sampler time per batch and priority-update time per batch, per method and regime |

## Definitions

- **Training hit rate** is the hit rate of the last 100 training episodes,
  logged every 1,000 decisions. The episodes use ε-greedy actions, so this is
  not the greedy policy.
- **Sample efficiency** is the mean training hit rate over the whole run, which
  is the normalized area under the learning curve. It is descriptive and was not
  pre-registered.
- **Allocation ratio** is the number of outage transitions replayed divided by
  the number expected from their time-matched share of the buffer, as computed by
  `scripts/plot_diagnostics.py`.
- **Wall-clock**: each Kaggle session ran the 4 samplers in parallel, one CPU
  thread each. Training minutes therefore compare fairly inside a session. The
  per-batch sampler times are means of the logged per-update times.

## Tables for the report

The main results table is in `main_results_table.md`. The tables below add the
primary comparison, allocation, sample efficiency and cost.

**Primary comparison (pre-registered).** Hit rate, trained on burst25_L4 and
tested on burst25_L8:

| | grouped | PER | difference | seed 0 / 1 / 2 | 95 % CI |
|---|---|---|---|---|---|
| hit rate | 0.217 | 0.170 | +0.047 | +0.05 / −0.03 / +0.12 | [−0.043, +0.140] — unresolved |

**Burst-trained runs.** The figures are the mean of 3 seeds:

| method | allocation ratio | sample efficiency | training hit, last 25k | held-out hit, L8 test |
|---|---|---|---|---|
| uniform | 0.999 | 0.118 | 0.171 | 0.177 |
| PER | 1.114 | 0.131 | 0.170 | 0.170 |
| mixture | 1.055 | 0.135 | 0.192 | 0.167 |
| grouped | 1.000 | 0.144 | 0.209 | 0.217 |

**Clean-trained runs.** There are no outage transitions, so the allocation
ratio is undefined. Grouped and PER are identical:

| method | sample efficiency | training hit, last 25k | held-out hit, clean test |
|---|---|---|---|
| uniform | 0.179 | 0.290 | 0.320 |
| PER | 0.166 | 0.282 | 0.300 |
| mixture | 0.186 | 0.267 | 0.213 |
| grouped | 0.166 | 0.282 | 0.300 |

**Wall-clock cost.** Mean over 3 seeds, Kaggle CPU:

| method | train min (clean / burst) | sampler ms per batch (clean / burst) | priority update ms per batch |
|---|---|---|---|
| uniform | 26.8 / 26.2 | 0.33 / 0.59 | 1.8-1.9 |
| PER | 27.4 / 26.9 | 0.94 / 1.27 | 1.8-1.9 |
| mixture | 27.6 / 27.0 | 1.03 / 1.29 | 1.8-1.9 |
| grouped | 27.5 / 27.0 | 0.97 / 1.25 | 1.8-1.9 |

Reading of the cost table: grouping adds no measurable cost over PER. The
sampler times of grouped and PER are within about 0.03 ms per batch of each
other, and the training times are within 0.1 minute. The sampler is a small part
of a run: about 1 ms per batch × 73,751 batches ≈ 1.5 minutes out of about 27.
