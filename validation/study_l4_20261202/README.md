# L4 sensitivity series with the proposal learner

This Windows ViZDoom series uses the original proposal learner at commit
`680a144`, with learning rate `1e-4` and target network copies every 1,000
optimizer updates. It covers the four samplers, training seeds 3, 4 and 5,
300,000 decisions and 73,751 optimizer updates per run. All 12 policies were
trained with L4 bursts. They were evaluated on the same 100 held-out IDs
`9000000` through `9000099` in clean, independent 25% loss, L4 and L8, for
4,800 unique episodes.

The independent [Kaggle series](../../results/final/README.md) uses learning
rate `2.5e-4`, target copies every 250 updates and training seeds 0, 1 and 2.
It covers both training regimes. The two series use different learners,
training seeds and platforms and share the held-out test IDs. Keep their
estimates separate.

## Held-out L8 results

| Sampler | Seed 3 | Seed 4 | Seed 5 | Overall hit rate |
| --- | ---: | ---: | ---: | ---: |
| Grouped | 26% | 3% | 14% | 14.33% |
| PER | 12% | 11% | 19% | 14.00% |
| Mixture | 13% | 8% | 8% | 9.67% |
| Uniform | 16% | 15% | 15% | 15.33% |

Grouped minus PER was **+0.33 percentage points**, with seed-level differences
+14, -8 and -5 pp and a planned 95% nested paired bootstrap interval from
-9.7 to +13.0 pp. The improvement remains unresolved. The interval uses
three training seeds and resamples shared evaluation cases independently
within each training row.

Grouped minus mixture was +4.67 pp, interval -5.0 to +13.7 pp. Grouped minus
uniform was -1.0 pp, interval -12.3 to +10.3 pp.

## Replay allocation

| Sampler | Mean buffer share of outage transitions | Mean realized draw share | Mean expected draw share |
| --- | ---: | ---: | ---: |
| Grouped | 27.385% | 27.379% | 27.385% |
| PER | 27.425% | 30.207% | 30.222% |
| Mixture | 27.471% | 28.730% | 28.726% |
| Uniform | 27.525% | 27.503% | 27.525% |

For each run, the values in [replay_allocation.csv](replay_allocation.csv) are
weighted by the number of optimizer updates in each complete training-log
window. The table averages the three run-level values per sampler. Each draw
has the same weight because every batch has 64 draws. PER realized more
outage draws than the corresponding buffer share in all three seeds. Grouped
preserves the buffer share in expectation, with small finite-sample
fluctuations. The per-run CSV also records the outage share of weighted Huber
loss and the expected PER excess on each final frozen buffer.

Each frozen analysis applies all four sampling laws to the same priorities
within that snapshot. The collectors produce distinct snapshots. The data
describe replay allocation, while the paired episode results estimate policy
performance.

## Artifacts and reproduction

- [Held-out CSV](heldout_all_conditions.csv) and [manifest](heldout_all_conditions.csv.manifest.json).
- [Summary](summary.txt) and [paired comparisons](paired_contrasts.txt).
- `policies/` contains the 12 checkpoints, configs, training CSVs and curve-reference summaries.
- `frozen/` contains each final frozen source compressed as `frozen.csv.gz`,
  its metadata and the four-sampler probability summary. Decompress to
  `frozen.csv` beside `frozen.metadata.json` before using the analysis CLI.
- The full per-update batch JSONL remains in the local run directories.

From the repository root, recompute the primary result and secondary contrasts:

```bash
python paired_stats.py validation/study_l4_20261202/heldout_all_conditions.csv
python paired_stats.py validation/study_l4_20261202/heldout_all_conditions.csv --all
```

With a matching ViZDoom 1.3.3 installation and asset bytes from the manifests,
use `evaluate.py` with `--checkpoints validation/study_l4_20261202/policies`,
a new output path and 100 held-out IDs per condition. For Windows with a
Unicode checkout path, invoke evaluation through `python -m tools.run_native`.
