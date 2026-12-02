# Final results: main grid and held-out evaluation (2 December 2026)

This folder has the small files of the 24 final runs, including their
checkpoints, and of their held-out evaluation. The large files (gzip replay logs
and frozen buffers, about 0.6 GB) are not in git; they are kept in `results/main/`
on Leon's machine and in the Kaggle notebook outputs. How the runs were chosen and launched: `docs/BUDGET_DECISION.md`.
Day-by-day record: `RESEARCH_LOG.md`.

## Setup

- 24 runs = 4 samplers (uniform, PER, mixture, grouped) × 2 training regimes
  (clean, burst25_L4) × 3 training seeds (0, 1, 2).
- 300,000 decisions per run (73,751 updates). Learner: proposal settings except
  learning rate 2.5e-4 and a target copy every 250 updates. Code `680a144`.
  Label `training`. Kaggle notebooks: `kaggle/main/`.
- Held-out evaluation: the same 100 held-out seeds (9,000,000 to 9,000,099) for
  every policy, in 4 test conditions (clean, indep25, burst25_L4, burst25_L8),
  plus a random agent. 10,000 episodes. Run once. Notebook: `kaggle/evaluate/`.

## Files

| file | content |
|---|---|
| `all_runs.csv` | one row per run: settings, training time, training hit rate over the last 25k decisions, replay allocation ratio, held-out hit rate in each test condition |
| `heldout_by_policy.csv` | one row per policy × test condition (100 episodes): hit, return, miss, timeout, episode length, missing-frame share |
| `replay_allocation.csv` | one row per run: how often outage transitions were replayed compared with their share of the buffer (see below) |
| `heldout/eval_heldout.csv` | the 10,000 raw episodes, with its provenance manifest |
| `heldout/stats_primary_hit.txt` | the pre-registered primary comparison (`paired_stats.py`) |
| `heldout/stats_all_{hit,return,miss,timeout}.txt` | all planned pairs, both training regimes, all test conditions |
| `heldout/stats_summary.txt` | mean per method × training regime × test condition |
| `heldout/heldout_eval_run.json` | the notebook record (input manifest hashes, CSV hash, report hashes) |
| `checkpoints/` | the 24 final policy checkpoints (`ddqn_<sampler>_<regime>_seed<k>.pt`, 34 KB each). Each SHA-256 equals `checkpoint_sha256` in `runs/<run>_config.json`. Evaluate with `evaluate.py --checkpoints <dir>` on Linux only, after copying each `.pt` next to its `_config.json` (the scenario-asset hash check fails on Windows) |
| `runs/` | per run: `_config.json`, `_logs.csv` (one row per 1,000 decisions), `_summary.csv`, `_frozen/summary.json`; the six notebook manifests; the replay-log SHA-256 records |
| `figures/` | `scripts/plot_diagnostics.py` figures: one replay figure per run and one frozen-buffer figure per run |
| `collect_final.py` | the script that built this folder |

In `runs/*_summary.csv`, `greedy_hit_rate` comes from the 100 curve-reference
seeds (7,000,000 + k). It is **not** the held-out result. Use `heldout_by_policy.csv`.

## Replay allocation columns

- `replay_outage_share`: share of replayed samples that were outage transitions.
- `buffer_outage_share_time_matched`: the share of outage transitions in the
  buffer at the moment of each draw, averaged over all draws.
- `allocation_ratio` = outage draws / expected outage draws from that
  time-matched share (from `scripts/plot_diagnostics.py`, whole run).
  1 means "as often as their share"; above 1 means oversampled. Empty for the clean
  runs, which have no outage transitions.
- `allocation_ratio_0k_100k`, `_100k_200k`, `_200k_300k`: the same ratio for each
  third of training (descriptive; computed by `collect_final.py` from the logs;
  the whole-run totals are checked against `plot_diagnostics.py`).
- `frozen_allocation_ratio_<sampler>`: the four samplers applied to the run's
  final buffer with its final priorities (`*_frozen/summary.json`). The
  priorities can be stale, so this is an analysis of one frozen buffer and not
  the training history.

## Main results (short)

- Primary (pre-registered): grouped − PER hit rate, trained burst25_L4, tested
  burst25_L8 = 0.217 − 0.170 = **+0.047**. Seed-level differences: +0.05 / −0.03 /
  +0.12. 95 % nested paired bootstrap CI: **[−0.043, +0.140]**. The CI contains 0,
  so the result is **unresolved**.
- Under burst training, PER replays outage transitions **1.11-1.12 times** their
  time-matched buffer share (3/3 seeds, stable over training). Mixture: 1.05-1.06.
  Grouped and uniform: 1.00. So PER's excess outage allocation is present but
  modest: about 30 % of replayed samples instead of about 27 %.
- Clean-trained grouped and PER are the **same policy** (identical weights and
  identical episodes). Without outage transitions, grouped replay has one group
  and reduces exactly to PER. These comparisons are 0 by construction.
- Random agent: hit rate 0.07 in every condition.
