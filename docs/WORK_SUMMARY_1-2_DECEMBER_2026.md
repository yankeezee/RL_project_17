# Work summary, 1-2 December 2026 (Leon)

This file lists everything Leon did (with Claude Code) from 1 December to the
evening of 2 December 2026, in order, with the results. It is written in simple
English for the team. The details are in these files:

- [`BUDGET_DECISION.md`](BUDGET_DECISION.md): the decision rules, written before
  each check, and the full results of each check.
- [`../RESEARCH_LOG.md`](../RESEARCH_LOG.md): a short dated entry for each step.
- [`TEAM_UPDATE_LEARNER_AND_BUDGET.md`](TEAM_UPDATE_LEARNER_AND_BUDGET.md): the
  simple-English note on the learner choice. It was written before the main runs,
  so its "next steps" part is now done (see below).
- [`../results/final/README.md`](../results/final/README.md): the final results.

## In short

1. The proposal learner learned too slowly. After several checks, decided by
   rules written in advance, we kept **300,000 decisions** per run and changed two
   learner settings for **all** methods: **learning rate 2.5e-4** (was 1e-4) and
   a **target copy every 250 updates** (was 1,000).
2. The **24 final runs** were trained on Kaggle and checked.
3. The **held-out evaluation** was run once on Kaggle: 10,000 episodes.
4. **Primary result:** grouped − PER hit rate (trained with L4 bursts, tested
   with L8 bursts) = **+0.047**, 95 % CI **[−0.043, +0.140]**. The CI contains 0,
   so the result is **unresolved**.
5. **Mechanism:** under burst training, PER replays outage transitions **about
   11 % more** than their share of the buffer (3/3 seeds). Grouped replays them
   exactly at their share, as designed.

---

## Part 1: learner and budget (1-2 December)

All checks below ran on Kaggle (free CPU sessions, 4 CPUs). All runs are labelled
`pilot`, and none of them used the held-out seeds. For each check, the decision
rule was written in `BUDGET_DECISION.md` **before** the run. A small local smoke
test of each notebook was run first; smoke tests check the code, not the results.

| # | check | runs | result | decision |
|---|---|---|---|---|
| 1 | Budget: 200k vs 300k decisions (uniform, bursts, seed 0) | 2 | hit 0.09 at 200k, 0.10 at 300k; threshold 0.15, random 0.062 | no learning; budget not decided |
| 2 | Learning diagnostic: was seed 0 unlucky? | 4 | uniform bursts seeds 1/2: 0.11 / 0.10; uniform clean: 0.23; PER bursts: 0.17 | learning is slow and still rising at 300k, so 200k is too short |
| 3 | First learner try (5e-4, copy 250), seed 0 | 4 | 0.21 / 0.26 / 0.19 / 0.26 | better, but it used a main-run seed, so it could not decide |
| 4 | Project review | none | found 3 issues (below) | written in `BUDGET_DECISION.md` |
| 5 | Confirmation on a separate seed (seed 10, pilot seeds) | 8 | new learner better in 4/4 runs (+0.11) but only 2/4 above 0.17 | rule not met; not adopted |
| 6 | Sensitivity grid: 4 learning rates × 3 copy intervals, uniform + PER, seeds 20-21 | 48 | best: 2.5e-4 / 250 = 0.233 (4/4 runs ≥ 0.17), +0.148 over the proposal | **adopted** for all methods |

The three issues found in step 4:

- The common pilot and checks 1-3 trained on the main-run seeds (0-2). Steps 5
  and 6 fixed this: they used separate training seeds (10, 20, 21) and the pilot
  evaluation seeds.
- `evaluate.py` checks the scenario file hashes, and `predict_position.cfg` has
  different line endings on Windows. So the evaluation of Kaggle-trained
  checkpoints must run on Linux (Kaggle).
- The main runs must keep their replay logs. The proposal publishes them, and
  the pilot notebooks had deleted them.

Limits to state in the report: the grid is noisy (about ±0.04 per run), and the
best of 12 settings looks a bit better than it really is. The chosen setting was
not retested on other seeds before the main runs.

## Part 2: storage and pilot results (2 December)

- **Replay logs are large.** There is one line per update, about 125 MB per
  300k run. Keeping one line every 10,000 decisions was **rejected**, because the
  allocation measurement adds up the draws of every update. We **gzip** the logs
  instead. This loses nothing and makes them about 6× smaller. All downloaded
  pilot logs were compressed the same way.
- The duplicate zip files were deleted after checking their contents.
  `results/lz/` went from 9.2 GB to 1.9 GB.
- **Pilot CSVs in git:** `results/lz/csv/` (commit `642cff3`) has the 66 pilot
  runs in the same layout as `results/areg_pilot/`, plus `all_runs.csv` with the
  real score of each run.

## Part 3: the 24 final runs (2 December)

- **Notebooks:** `kaggle/main/` holds six notebooks, one per (training regime,
  training seed), each running the four samplers in parallel.
  - `kaggle/main/build_main.py` builds them.
  - Each notebook verifies its runs, gzips the replay logs and writes a manifest.
  - A local smoke test covered training, the checks, the compression and a rerun.
- **Launch:** 14:18. The team's confirmation of the learner was **not yet
  recorded** at launch; this is written in `BUDGET_DECISION.md`.
- **End:** about 15:20. Each run took 25-29 minutes.
- **Checks (all 24 runs pass):**
  - status complete, label `training`, 300,000 decisions and 73,751 updates;
  - learner 2.5e-4 / 250; commit `680a144` with a clean worktree;
  - checkpoint hashes match the configs and manifests;
  - each gzip log decompresses to its recorded SHA-256, with one line per update.
- Two downloads were cut off the first time and were downloaded again.

## Part 4: held-out evaluation (2 December)

- **Notebook:** `kaggle/evaluate/`, built by `kaggle/evaluate/build_eval.py`.
  - It reads the six main-grid outputs directly from Kaggle.
  - It checks every checkpoint against its manifest, then runs `evaluate.py` and
    `paired_stats.py`.
  - It was tested locally on smoke checkpoints with **pilot seeds only**. The
    held-out seeds were not touched before the real run.
- **Run:** once, from 15:37 to 15:45.
  - 24 policies + random agent × 4 test conditions × 100 held-out seeds =
    10,000 episodes.
  - The CSV hash, the manifest and the report hashes were checked locally.

**Results (hit rate; trained with L4 bursts):**

| comparison | test condition | difference | 95 % CI | per seed |
|---|---|---|---|---|
| **grouped − PER (primary)** | **burst25_L8** | **+0.047** | **[−0.043, +0.140]** | +0.05 / −0.03 / +0.12 |
| grouped − PER | burst25_L4 | +0.053 | [−0.010, +0.117] | +0.05 / +0.04 / +0.07 |
| grouped − PER | clean | +0.057 | [−0.053, +0.157] | +0.10 / −0.05 / +0.12 |
| grouped − PER | indep25 | +0.080 | [+0.017, +0.147] | +0.08 / +0.05 / +0.11 |
| grouped − mixture | burst25_L8 | +0.050 | [−0.010, +0.110] | +0.06 / +0.05 / +0.04 |
| grouped − uniform | burst25_L8 | +0.040 | [−0.040, +0.117] | +0.06 / −0.02 / +0.08 |
| mixture − PER | burst25_L8 | −0.003 | [−0.093, +0.087] | −0.01 / −0.08 / +0.08 |

How to read it:

- Grouped is ahead of the other methods in most cells. But the primary interval
  contains 0, so we **cannot claim** an improvement.
- Indep25 is the only one of the 32 planned hit-rate comparisons whose interval
  excludes 0. There is no multiplicity correction, so it is a secondary
  observation.
- Mixture ≈ PER: simply reducing prioritization does not explain grouped's lead.
- **Clean-trained grouped and PER are the same agent** (identical weights,
  identical episodes). Without outage transitions, grouped replay has one group
  and is exactly PER. Those comparisons are 0 by construction.
- Random agent: 0.07 in every condition. All methods clearly learn (0.14-0.32).

## Part 5: replay allocation (2 December)

`scripts/plot_diagnostics.py` was run on the 24 replay logs, each one checked
against its SHA-256 first, and on the 24 final frozen buffers.

Allocation ratio = outage transitions replayed / outage transitions expected from
the buffer share at each draw (1 = fair share). Burst-trained runs:

| sampler | seed 0 | seed 1 | seed 2 | own final frozen buffer (3 seeds) |
|---|---|---|---|---|
| PER | 1.115 | 1.107 | 1.120 | 1.13-1.18 |
| mixture | 1.047 | 1.058 | 1.061 | 1.05-1.08 |
| grouped | 1.001 | 1.000 | 0.999 | 1.00 |
| uniform | 0.998 | 0.998 | 1.000 | 1.00 |

- PER oversamples outage transitions in all 3 seeds. It replays about 30 % outage
  transitions while the buffer holds about 27 %. The ratio stays stable across
  the three thirds of training.
- So the mechanism in the hypothesis is present, but small, and the performance
  contrast is unresolved. The proposal needs both for support.

## Part 6: report figures and tables (2 December)

`results/final/make_report_figures.py` builds `results/final/report/`. Its
README has tables ready to paste into the report.

- **Learning curves.** The two training regimes, mean of 3 seeds with a
  min-max band. Under bursts, grouped is highest over the last 50k decisions, and
  uniform is lowest.
- **Joint view (burst training).**
  - The allocation ratio is PER 1.11, mixture 1.06, grouped 1.00 and uniform 1.00.
  - Sample efficiency (the mean training hit rate over the run; descriptive, not
    pre-registered) is grouped 0.144, mixture 0.135, PER 0.131 and uniform 0.118.
  - The held-out hit rate on L8 is grouped 0.217 and the others 0.167-0.177.
- **Held-out hit rate** for every method, training regime and test condition.
- **All 128 planned comparisons** are in one CSV, computed with the same function
  as the official reports.
- **Cost.** Grouping adds no measurable cost over PER: about 1.25 ms per batch
  for the sampler, and 27 minutes per run for both.

## Part 7: files added

- `results/final/`: the final results, and `results/final/report/` (figures and tables).
  - `all_runs.csv`, `heldout_by_policy.csv` and `replay_allocation.csv`;
  - the held-out CSV with its manifest and the `paired_stats.py` reports;
  - the per-run files and the manifests;
  - the figures;
  - `collect_final.py`, the script that builds the folder.
- `kaggle/main/` and `kaggle/evaluate/`: the notebooks, their builders and READMEs.
- `docs/BUDGET_DECISION.md`, `docs/TEAM_UPDATE_LEARNER_AND_BUDGET.md`, this
  file, and the entries in `RESEARCH_LOG.md`.
- Not in git (too large): `results/main/` (about 0.4 GB; checkpoints and gzip
  replay logs), `results/heldout/` (copied in `results/final/heldout/`), and the
  rest of `results/lz/`.

## Still to do

- **Team:** confirm the learner change and record it in `BUDGET_DECISION.md`.
  The runs were launched before this confirmation.
- **Report:**
  - write up the primary result as unresolved, with the seed-level differences;
  - present the allocation evidence;
  - state the limits:
    - learner selection noise;
    - only 3 training seeds;
    - grouped = PER when trained on clean data;
    - no multiplicity correction for the secondary comparisons.
- **Docs:**
  - update the learner/budget lines in `README.md`;
  - update `docs/RESEARCH_DRAFT.md` §2.2;
  - translate the Russian parts of the docs.
- **Git:** push the branch and merge it into `main` when the team agrees.
