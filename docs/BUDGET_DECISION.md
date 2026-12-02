# Decision: training budget of the 24 main runs

**Status (2 December 2026): 300,000 decisions per run, with one common learner
change selected by the pre-registered learner sensitivity analysis: learning rate
2.5e-4, target copy every 250 updates (proposal default: 1e-4 and 1,000). The
analysis used training seeds disjoint from the main runs and selected on the
pilot seeds. The 24 main runs were launched with it on 2 December 2026, before the
team's confirmation was recorded (see "Main-grid notebooks").** Each check below
had its protocol and decision rule fixed before it was run. Code revision: `680a144`.

## Why a decision is needed

The proposal caps each run at 300,000 decisions (4 samplers x 2 regimes x
3 seeds x 300k = 7.2M) and asks to "time a pilot before fixing any common
reduction". The common pilot (commit `3b09a20`) ran 100k decisions per sampler.
It gives the timing (215-340 s per 100k decisions on the pilot machine), but not
the budget: at 100k the greedy curve-reference hit rate was 0.05-0.09 for the
four samplers, while a random agent reaches 0.062 on the same 100 curve-reference
seeds (burst25_L4, mean of 5 repetitions, range 0.03-0.11). The pilot therefore
shows no learning above random yet. Exploration reaches its floor (0.05) exactly
at 100k decisions, so the pilot stops when the policy starts to be exploited.

## Check

One sampler, two budgets, run in parallel on Kaggle (CPU) with
`kaggle/budget_check.ipynb`:

| run | sampler | training regime | train seed | decisions | label |
|---|---|---|---|---|---|
| short | uniform | burst25_L4 | 0 | 200,000 | `pilot` |
| long | uniform | burst25_L4 | 0 | 300,000 | `pilot` |

- For the uniform sampler, the 200k run is exactly the first 200k decisions of
  the 300k run: the exploration schedule decays over the first 100k decisions
  regardless of the budget, and uniform importance weights are always 1 (the
  beta schedule, which depends on the budget, has no effect). The notebook
  verifies this prefix identity from the training logs. The two final greedy
  evaluations therefore measure the same agent after 200k and after 300k
  decisions, without changing `train.py` (and its provenance fingerprints).
- Both runs are labelled `pilot`: they are not among the 24 final models and use
  only training and curve-reference seeds, never the held-out seeds.
- Threads are limited to one per run (`OMP_NUM_THREADS=1`). The main runs should
  use the same setting so that timing and numerics are comparable.

Measured: greedy hit rate and return on the 100 curve-reference seeds
(7,000,000 + k, burst25_L4), rolling training hit rate over the last 10 % of each
run, and wall-clock time per run.

## Decision rule (fixed before the check)

Let `G200` and `G300` be the greedy curve-reference hit rates after 200k and 300k
decisions.

1. **No learning:** if `G300 < 0.15`, the grid is not launched. Under the random
   agent's rate (0.062), 15 or more hits out of 100 has probability 0.001, and
   none of the 5 random repetitions exceeded 0.11. The team must then agree a
   common change for all samplers, record it here before any main run, and
   repeat this check.
2. **200k:** if `G300 >= 0.15`, `G200 >= 0.15` and `G300 - G200 <= 0.03`, all
   24 runs use 200,000 decisions.
3. **300k:** otherwise, all 24 runs use 300,000 decisions (the proposal default).

The same budget applies to every sampler, regime and seed.

## Limitations

- One sampler and one training seed: the check establishes that the shared
  learner can learn within the budget, not how each sampler learns. PER, mixture
  and grouped are assumed to need a similar budget.
- For PER, mixture and grouped, beta is annealed over the whole run, so a 200k
  run of those samplers is not a prefix of a 300k run; the uniform check does
  not cover that difference.
- With 100 evaluation episodes, a hit rate has a standard error of about 0.03 to
  0.04; the 3-point tolerance is a pragmatic cost/benefit threshold, not a
  statistical test of equivalence. It favours the full budget when in doubt.

## Result (Kaggle, 1 December 2026)

Kaggle CPU session (4 CPUs, Python 3.13.18), code `680a144`, clean worktree,
both runs in parallel with one thread each; the whole notebook took 27 min.

| | G200 | G300 | training hit, last 10 % (200k / 300k) | time per run (200k / 300k) | prefix identical |
|---|---|---|---|---|---|
| uniform, burst25_L4, seed 0 | 0.09 | 0.10 | 0.108 / 0.147 | 13.9 / 20.7 min | yes |

Greedy return: +0.008 (200k), +0.026 (300k). Random agent on the same seeds: 0.062.

Training curve of the 300k run (means over 25k-decision windows, exploration at
0.05 after 100k):

| decisions | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|
| training hit rate | 0.075 | 0.089 | 0.107 | 0.116 | 0.145 |
| training return | -0.017 | +0.006 | +0.026 | +0.040 | +0.064 |

**Decision: rule 1, no learning above the threshold.** `G300 = 0.10 < 0.15`.
The 24-run grid is not launched. The training curve rises slowly after 100k and
is still rising at 300k, but the greedy policy remains close to random (0.10
versus 0.062, a difference of about one standard error at 100 episodes).

Next step for the team: agree one common change for all samplers, record it in
this file before any main run, and repeat this check. Measured cost for planning:
about 4.1 ms per decision on a Kaggle CPU session, i.e. about 21 min per 300k run.

## Learning diagnostic (fixed on 2 December 2026, before the runs)

One run cannot separate an unlucky seed from a general problem. Four 300k runs
are trained in parallel on one Kaggle CPU session (`kaggle/diagnostic/learning_diagnostic.ipynb`,
code `680a144`, all labelled `pilot`, curve-reference seeds only):

| run | sampler | regime | train seed | question |
|---|---|---|---|---|
| 1 | uniform | burst25_L4 | 1 | was seed 0 unlucky? |
| 2 | uniform | burst25_L4 | 2 | was seed 0 unlucky? |
| 3 | uniform | clean | 0 | are outages the obstacle? |
| 4 | per | burst25_L4 | 0 | does the sampler matter? |

Each run is evaluated greedily on 100 curve-reference seeds of its own training
condition. The notebook first measures a random agent on the same seeds
(5 repetitions per condition) and sets the learning threshold per condition as
the smallest hit count k out of 100 with P(X >= k | random rate) < 0.0015, the
rule that gives 0.15 for burst25_L4 (random 0.062).

Reading, fixed before the runs:

- Runs 1-2 above threshold: the setup can learn and seed variance is large;
  three seeds per method then give little power, to be discussed before the grid.
- Run 3 above threshold, runs 1, 2 and 4 below: the burst task is too hard for
  the current learner and budget.
- No run above threshold: the shared learner must change (one common change for
  all samplers, recorded here) before the grid.
- Run 4 differing clearly from runs 1-2 is descriptive only (one seed); it is not
  a sampler comparison.

The diagnostic does not select seeds: the 24 main runs use train seeds 0, 1, 2
whatever the outcome.

### Diagnostic result (Kaggle, 2 December 2026)

One Kaggle CPU session (4 CPUs), 4 runs in parallel, 33 min in total (25-26 min
per run). The random agent ignores observations, so its hit rate is the same in
both conditions (0.062, threshold 0.15).

| run | greedy hit | greedy return | training hit 100k / 200k / 300k |
|---|---|---|---|
| uniform, burst25_L4, seed 0 (budget check) | 0.10 | +0.026 | 0.075 / 0.107 / 0.145 |
| uniform, burst25_L4, seed 1 | 0.11 | +0.025 | 0.074 / 0.086 / 0.074 |
| uniform, burst25_L4, seed 2 | 0.10 | +0.018 | 0.065 / 0.095 / 0.112 |
| uniform, clean, seed 0 | **0.23** | +0.160 | 0.095 / 0.132 / 0.194 |
| per, burst25_L4, seed 0 | **0.17** | +0.087 | 0.063 / 0.080 / 0.170 |

Reading against the rules fixed beforehand:

- Seed 0 was not unlucky: the three uniform burst25_L4 seeds all end at
  0.10-0.11, below the threshold.
- The shared learner can learn: the clean run (0.23) is above the threshold, so
  the "no run above threshold" case does not apply.
- The outcome matches none of the pre-written cases exactly: run 3 is above the
  threshold as in case 2, but run 4 (PER under bursts) is also above it (0.17).
  As fixed beforehand, this single PER seed is descriptive only and is not a
  sampler comparison.
- Every curve that clears the threshold is still rising at 300k and was below it
  at 200k (training hit rates 0.13 and 0.08), so a 200k budget is not supported.

**Status: open, team decision required.** Rule 1 of the budget check (no common
learner change, no grid) was based on the uniform run only. The diagnostic shows
learning above random under the current learner at 300k, slowly and not for
uniform replay under bursts. The team must choose, and record here before any
main run, between (a) launching the grid with the current learner at 300k, with
the weak uniform baseline reported as such, and (b) one common learner change
for all samplers, followed by a repeated check.

## Learner check (fixed on 2 December 2026, before the runs)

Option (b) is tested before the team decides. One common change for all samplers,
chosen from the diagnostic and not tuned:

| setting | proposal | tested | reason |
|---|---|---|---|
| learning rate | 1e-4 | 5e-4 | sparse reward (+1 per kill): with about 74k updates in 300k decisions, value propagation is slow and every successful curve is still rising at 300k |
| target network copy | every 1,000 updates (4,000 decisions) | every 250 updates (1,000 decisions) | each copy propagates value by about one bootstrap step; 75 copies in 300k decisions is few for the timing of the single shot |

Everything else is unchanged (architecture, gamma, Huber loss, buffer, batch,
warm-up, update frequency, exploration, 300k budget). Neither change adds
computation. The settings are passed to `train.train()` as arguments: no source
file changes, so provenance fingerprints stay valid; each run config records them.

Four runs, train seed 0, 300k decisions, `pilot` label, one Kaggle CPU session
(`kaggle/learner_check/learner_check.ipynb`, code `680a144`): uniform burst25_L4
(0.10 with the proposal learner), PER burst25_L4 (0.17), grouped burst25_L4 (not
run at 300k) and uniform clean (0.23). Threshold 0.15, random 0.062.

Adoption rule, fixed before the runs: the tested learner replaces the proposal
learner for all 24 main runs if both
1. the mean greedy hit rate of the three runs also trained with the proposal
   learner increases by at least 0.05, and
2. at least 3 of the 4 runs reach the threshold of 0.15.

Otherwise the proposal learner is kept. The rule averages over samplers and
regimes, so it does not favour any method. These runs use training and
curve-reference seeds only; tuning on train seed 0 is noted as a limitation, and
the held-out seeds are never used for this choice.

### Learner check result (Kaggle, 2 December 2026)

One Kaggle CPU session, 4 runs in parallel, 31 min in total (25-26 min per run).

| run (seed 0) | greedy hit, proposal learner | greedy hit, tested learner | greedy return | training hit 100k / 200k / 300k |
|---|---|---|---|---|
| uniform, burst25_L4 | 0.10 | **0.21** | +0.135 | 0.096 / 0.183 / 0.210 |
| per, burst25_L4 | 0.17 | **0.26** | +0.187 | 0.098 / 0.216 / 0.236 |
| grouped, burst25_L4 | not run | **0.19** | +0.114 | 0.106 / 0.138 / 0.192 |
| uniform, clean | 0.23 | **0.26** | +0.123 | 0.125 / 0.245 / 0.306 |

Adoption rule: mean change on the three paired runs **+0.077** (>= 0.05) and
**4 of 4** runs at or above 0.15. **Both conditions hold: the tested learner is
adopted** for all 24 main runs (learning rate 5e-4, target copy every 250
updates, everything else as in the proposal).

Budget: training curves are still rising between 200k and 300k for every run,
so the 24 main runs keep the proposal's 300,000 decisions.

Limitations: one training seed per configuration; the change was chosen after
inspecting pilot runs on train seed 0, which is also a main-run seed (training
and curve-reference seeds only, never held-out seeds). Per-sampler differences
in this table are single runs and are not a sampler comparison.

**Decision summary for the main runs:** 4 samplers x 2 regimes x 3 seeds,
300,000 decisions each, proposal learner except learning rate 5e-4 and target
copy every 250 updates, passed to `train.train()` as arguments and recorded in
each run config. To be confirmed by the team before the grid is launched.

## Consistency with the proposal and open issues (review of 2 December 2026)

| proposal / project rule | status of the checks above |
|---|---|
| "Changes prompted by the pilot apply to all methods and are recorded before the main runs" | Satisfied if the team confirms: the learner change applies to every sampler and regime and is recorded here before any main run. The proposal's learner section (learning rate 1e-4, target copy every 1,000 optimizer steps) must then be reported as modified, with this file as justification. |
| "Time a pilot before fixing any common reduction" | Satisfied: no reduction; the budget stays at 300,000 decisions. |
| "Keep training, pilot and evaluation seeds disjoint" | **Not satisfied.** The common pilot (3b09a20) and all checks above trained with `train_episode_seed(k, ...)` for k = 0, 1, 2, the episode seeds of the main runs, instead of the pilot range (5,000,000 + k) of `env/seeds.py`, and selected the learner on curve-reference seeds (7,000,000 + k), which the main runs also use for learning curves. Held-out seeds (9,000,000 + k) were never used. |
| Same platform for training and evaluation | **Blocking for evaluation on Windows.** `evaluate.py` checks scenario asset hashes; the Kaggle (Linux) `predict_position.cfg` hash differs from the Windows one (line endings). Checkpoints trained on Kaggle must be evaluated on Linux (Kaggle). |
| "Publish ... configs, learning curves and replay logs" | The diagnostic and learner-check notebooks deleted the per-update replay logs to keep downloads small (acceptable for pilots). The main-run notebooks must keep them. Decision of 2 December 2026: the main runs keep the full per-update log (`diagnostics/<prefix>.batches.jsonl`, about 125 MB per 300k run) and the notebook compresses it with gzip after training (about 22 MB, lossless, measured 129 MB -> 21.6 MB). Thinning the log (for example one update every 10,000 decisions) was rejected: the allocation ratio sums the draws of every update, and keeping about 30 of about 75,000 updates would make the outage-oversampling estimate too noisy. Run `gunzip` before `scripts/plot_diagnostics.py`. No source change. |

Proposed remedy for the seed issue, before the main runs: repeat the learner
check on seeds disjoint from the main runs (training seeds outside 0-2, final
greedy evaluation on pilot seeds with `evaluate.py --seed-scope pilot
--allow-smoke`), proposal learner and tested learner side by side, with the same
adoption rule. If the rule still holds, the learner choice no longer depends on
main-run seeds. Until then the choice is provisional.

## Confirmatory learner check (fixed on 2 December 2026, before the runs)

Remedy for the seed issue above. This check, not the seed-0 learner check,
decides the learner of the main runs.

- **Seeds disjoint from the main runs.** Training uses train seed 10, whose
  episode seeds (2,000,000 + episode) do not overlap the main runs (train seeds
  0-2: 1,000,000-1,299,999), the pilot range (5,000,000 + k), the curve range
  (7,000,000 + k) or the held-out range (9,000,000 + k). The selection metric is
  the greedy hit rate from `evaluate.py --seed-scope pilot --allow-smoke` on the
  100 pilot seeds (5,000,000 + k), the range `env/seeds.py` reserves for
  pilot/tuning, in each run's own training condition. The built-in
  curve-reference evaluation of `train.py` is reduced to one episode and unused.
- **Both learners side by side**, 8 runs of 300k decisions in two parallel Kaggle
  CPU sessions (`kaggle/confirm_proposal/`, `kaggle/confirm_tested/`, code
  `680a144`, label `pilot`): uniform, PER and grouped under burst25_L4 and
  uniform clean, each with the proposal learner (1e-4, copy every 1,000 updates)
  and the tested learner (5e-4, copy every 250 updates).
- **Threshold**: random agent on the same 100 pilot seeds (5 repetitions), then
  the smallest hit count k out of 100 with P(X >= k | random rate) < 0.0015, as before.
- Replay diagnostics are kept.

Adoption rule, fixed before the runs (same thresholds as the seed-0 check; the
mean now covers all four configurations because each has both learners):
1. the mean greedy hit rate over the four configurations increases by at least
   0.05 with the tested learner, and
2. at least 3 of the 4 tested-learner runs reach the threshold.

If both hold, the tested learner is used for all 24 main runs; otherwise the
proposal learner is kept. In either case the budget stays at 300,000 decisions.

## Learner sensitivity analysis (fixed on 2 December 2026, before the sweep and before the confirmatory results were seen)

Requested by Leon to select the learner settings systematically rather than from
two candidates. It supersedes the confirmatory learner check for the decision;
that check (seed 10) was launched earlier the same day, its outcome was not seen
when this section was written, and it is reported as independent evidence.

**Grid** (common to all methods; everything else is the proposal learner):
learning rate {1e-4, 2.5e-4, 5e-4, 1e-3} x target copy every {1000, 250, 100}
optimizer steps = 12 combinations, including the proposal default (1e-4, 1000).
The update ratio (one optimizer step per four decisions), architecture, gamma,
loss, buffer, batch, warm-up, exploration and the 300k budget are not tuned: the
update budget is part of the research question.

**Runs**: for each combination, uniform and PER under burst25_L4, train seeds 20
and 21 (episode seeds 3,000,000-3,199,999, disjoint from the main runs, from the
confirmatory check and from the pilot, curve and held-out ranges): 48 runs of
300k decisions, one Kaggle CPU session per combination (`kaggle/sweep/`, code
`680a144`, label `pilot`, replay diagnostics kept). Grouped and mixture are not
used for tuning, so the choice cannot favour the method under test.

**Metric**: greedy hit rate from `evaluate.py --seed-scope pilot --allow-smoke`
on the 100 pilot seeds (5,000,000 + k), burst25_L4. Score of a combination =
mean over its 4 runs.

**Selection rule**:
1. The best combination is the one with the highest score; scores within 0.01
   are tied and broken by the higher mean greedy return.
2. The main runs use the best combination if its score exceeds the score of the
   proposal default (1e-4, 1000) by at least 0.05; otherwise they use the
   proposal default.

**Reported for the paper**: the 4 x 3 table of scores (sensitivity), per-run
results and learning curves. Limitations: two samplers, one training regime,
two seeds per combination; the selected setting is then fixed for every method,
regime and seed of the main grid.

### Confirmatory learner check result (Kaggle, 2 December 2026)

Two parallel Kaggle CPU sessions, 32 min. Random agent on the 100 pilot seeds:
0.074 (5 repetitions), hence a threshold of 0.17 by the pre-registered rule
(higher than the 0.15 of the curve-reference seeds). Greedy hit rate on the
pilot seeds, train seed 10:

| run | proposal learner | tested learner | training hit at 300k (proposal / tested) |
|---|---|---|---|
| uniform, burst25_L4 | 0.12 | 0.15 | 0.106 / 0.190 |
| per, burst25_L4 | 0.08 | **0.28** | 0.141 / 0.176 |
| grouped, burst25_L4 | 0.10 | 0.12 | 0.158 / 0.170 |
| uniform, clean | 0.04 | **0.23** | 0.074 / 0.192 |

Mean change **+0.110** (condition 1 holds), but only **2 of 4** tested-learner
runs reach 0.17 (condition 2 fails). **By the pre-registered rule the tested
learner would not be adopted.** As fixed beforehand, this check no longer
decides: the sensitivity analysis does. It is reported as independent evidence
that the tested learner improves every configuration on seeds disjoint from the
main runs, while absolute hit rates remain low.

### Learner sensitivity analysis result (Kaggle, 2 December 2026)

12 Kaggle CPU sessions (at most 5 at a time), 48 runs of 300k decisions, all
`complete`, clean worktree at `680a144`, learner settings recorded in each run
config as intended. Random agent on the 100 pilot seeds: 0.074, threshold 0.17.
Score = mean greedy hit rate on the pilot seeds over 4 runs (uniform and PER,
burst25_L4, train seeds 20 and 21):

| learning rate (rows) / target copy every (columns) | 1000 | 250 | 100 |
|---|---|---|---|
| 1e-4 (proposal) | 0.085 | 0.155 | 0.133 |
| 2.5e-4 | 0.175 | **0.233** | 0.160 |
| 5e-4 | 0.168 | 0.165 | 0.172 |
| 1e-3 | 0.118 | 0.105 | 0.167 |

Per-run greedy hit rates (uniform s20 / PER s20 / uniform s21 / PER s21) and
mean greedy return:

| combination | runs | runs >= 0.17 | mean return |
|---|---|---|---|
| 1e-4, 1000 | 0.04 / 0.09 / 0.07 / 0.14 | 0/4 | +0.003 |
| 1e-4, 250 | 0.10 / 0.16 / 0.16 / 0.20 | 1/4 | +0.084 |
| 1e-4, 100 | 0.12 / 0.19 / 0.12 / 0.10 | 1/4 | +0.050 |
| 2.5e-4, 1000 | 0.22 / 0.17 / 0.20 / 0.11 | 3/4 | +0.094 |
| **2.5e-4, 250** | **0.17 / 0.31 / 0.18 / 0.27** | **4/4** | **+0.159** |
| 2.5e-4, 100 | 0.11 / 0.22 / 0.17 / 0.14 | 2/4 | +0.084 |
| 5e-4, 1000 | 0.18 / 0.16 / 0.17 / 0.16 | 2/4 | +0.074 |
| 5e-4, 250 | 0.16 / 0.24 / 0.12 / 0.14 | 1/4 | +0.085 |
| 5e-4, 100 | 0.17 / 0.24 / 0.15 / 0.13 | 2/4 | +0.075 |
| 1e-3, 1000 | 0.13 / 0.11 / 0.14 / 0.09 | 0/4 | +0.019 |
| 1e-3, 250 | 0.12 / 0.08 / 0.08 / 0.14 | 0/4 | -0.046 |
| 1e-3, 100 | 0.11 / 0.21 / 0.11 / 0.24 | 2/4 | +0.061 |

**Decision by the pre-registered rule**: the best combination is (2.5e-4, 250)
with 0.233; the next is (2.5e-4, 1000) with 0.175, so there is no tie. It exceeds
the proposal default (0.085) by 0.148 >= 0.05. **The main runs use learning rate
2.5e-4 and a target copy every 250 optimizer steps, for every method, regime and
seed.** The 300k budget is unchanged. This replaces the provisional (5e-4, 250)
choice of the learner check, which scored 0.165 here.

**Reading.** The proposal default is the worst cell, and 11 of the 12 cells
beat it, so the proposal learner was clearly under-tuned for this task. The
surface is noisy, though: with 100 pilot seeds the binomial standard error of
one run is about 0.04, and with 4 runs and 12 cells the winner's score is
probably optimistic (selection on the maximum). The middle learning rates
(2.5e-4 to 5e-4) score about 0.16-0.23 for every target-copy interval. The
selected setting has no independent replication: the confirmatory check (seed 10)
tested (5e-4, 250). The main grid, evaluated on the held-out seeds, is therefore
the first independent test of the selected learner. Only uniform and PER under
burst25_L4 were used, as fixed beforehand. Outputs: `results/lz/sweep_*/`
(local, gitignored) and `kaggle/sweep/`.

## Main-grid notebooks (prepared and launched on 2 December 2026)

`kaggle/main/` holds six Kaggle notebooks generated by `kaggle/main/build_main.py`,
one per (training regime, train seed) for clean and burst25_L4 and seeds 0-2.
Each trains uniform, PER, mixture and grouped in parallel (one thread each), so
the six notebooks cover the 24 main runs. Settings: code `680a144`, 300,000
decisions, label `training`, learning rate 2.5e-4 and target copy every 250
optimizer steps passed to `train.train()`, all other settings as in the proposal,
`train.py`'s default 100-episode curve-reference evaluation. After training, each
notebook checks every run (status, label, seed, budget, learner settings,
checkpoint hash, clean code at `680a144`, one replay-log line per optimizer
step), gzips the replay logs with a SHA-256 check and writes a manifest.
Held-out evaluation is a separate, later notebook on Kaggle. Launch instructions:
`kaggle/main/README.md`.

**Launch record.** Leon launched the six notebooks on Kaggle on 2 December 2026
at 14:18 (local time), with the learner selected above. The team's confirmation
of the learner change was not yet recorded at launch; it is to be added here.
The learner, budget and analysis rules were all written in this file before the
launch.

**Completion.** All six notebooks finished at about 15:20. The 24 downloaded
runs were checked: status complete, label `training`, 300,000 decisions and
73,751 updates each, learner 2.5e-4 / 250, commit `680a144` with a clean
worktree, matching checkpoint hashes, and lossless gzipped replay logs (one line
per update). Each run took 25-29 minutes on 4 Kaggle CPUs. The held-out evaluation
notebook (`kaggle/evaluate/`) is prepared but not yet launched.

**Held-out evaluation.** Run once on Kaggle on 2 December 2026 (15:37-15:45):
24 policies + random agent × 4 test conditions × 100 held-out seeds. Primary
grouped − PER hit rate (train burst25_L4, test burst25_L8): +0.047, 95 % CI
[−0.043, +0.140], unresolved. Results and replay allocation: `results/final/`;
summary: `docs/WORK_SUMMARY_1-2_DECEMBER_2026.md`.

