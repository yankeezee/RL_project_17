# Pilot and tuning runs (Leon, 1-2 December 2026)

Small outputs of every Kaggle check, laid out like `results/areg_pilot/`.
None of these runs is a final model (labels `pilot`). Rules and decisions:
`docs/BUDGET_DECISION.md`.

One folder per check. For each run:
`<run>_config.json`, `<run>_logs.csv` (one row every 1,000 decisions),
`<run>_summary.csv` and `<run>_frozen/summary.json` (frozen-buffer analysis).
The checks that used `evaluate.py` also have `eval_pilot_*.csv` (one row per test
episode), and every check has its notebook `*_result.json`.

`all_runs.csv`: one row per run (66 runs).

| column | meaning |
|---|---|
| check | which check the run belongs to |
| learning_rate, target_sync_every | learner settings of the run |
| score_source | where `greedy_hit_rate` comes from: `evaluate.py` on the pilot seeds (confirm and sweep checks) or `train.py` on the curve-reference seeds (budget, diagnostic, learner checks) |
| score_episodes | number of test episodes behind the score (100 for every run) |
| greedy_hit_rate, greedy_return | the real score of the run |
| train_hit_rate_last_25k | training hit rate over the last 25,000 decisions |
| buffer_outage_fraction_mean, sample_outage_fraction_mean | mean share of outage transitions in the buffer and in the sampled batches (from `_logs.csv`) |

Warning: in the confirm and sweep checks, `greedy_hit_rate` inside
`<run>_summary.csv` uses only 1 episode and must not be used. `all_runs.csv`
already takes the score from `eval_pilot_*.csv` for those runs.

Full outputs (checkpoints, gzip replay logs) are in the other folders of
`results/lz/`. Decompress the logs with `gunzip` before `scripts/plot_diagnostics.py`.
