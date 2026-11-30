# Decision: retain the nested paired bootstrap with a limited scope

**Decision recorded: 30 November 2026.** Inspected repository baseline:
`3b09a2032ef5b59bca9745138e1aecce7d1e16e8`. The team retains the existing nested
paired bootstrap in `paired_stats.py`; this document clarifies its interpretation
and limitations. It does not introduce a different estimator, alter the primary
contrast, or report a new confidence interval.

## Chronology and basis

The original [proposal](../Research_Proposal_RL2026.md) specifies a hierarchical
bootstrap, three training seeds and shared held-out scenario/channel seeds. It
does not specify the exact nesting or treatment of shared evaluation cases
across training runs. Commit `9056806` introduced the current nested procedure.
The integration retained that procedure while strengthening data/provenance
checks. Pilot summaries for all four samplers were published in commit `3b09a20`
on **29 November 2026**, before this clarification.

Consequently, this decision must not be described as a newly preregistered choice
made before all results were visible. The pilot was already available and was
inspected for this note. No held-out episode outcomes were inspected by this
documentation review. The team instruction is to retain the planned procedure
with transparent limitations, not to choose between procedures using the size,
sign or apparent significance of their confidence intervals. No alternative CI
was selected as the preferred result here.

## Exact resampling rule

For methods A and B, construct aligned matrices `H_A[k,e]` and `H_B[k,e]`, with
training seed `k` and evaluation seed `e`. Compare only matching, complete seed
grids with verified study provenance. The reported point contrast is the mean
of `D = H_A - H_B`, with training-seed differences also reported individually.

For each bootstrap replicate, the current code:

1. Samples `K` training-row indices with replacement from the `K` observed runs.
2. For **each selected row occurrence independently**, samples `E` evaluation
   indices with replacement from its `E` observed evaluation cases. The same
   selected training row appearing twice can receive different evaluation draws.
3. Uses the same selected indices for both methods, preserving A/B pairing.
4. Averages the sampled differences and forms a percentile interval across
   replicates (normally 10,000 replicates and a 95% interval).

The implementation's evaluation-index array has shape `(replicates, K, E)`.
It does **not** draw one common evaluation-index vector and reuse it across all
selected training rows. This distinction remains unchanged by the decision.

## Meaning and limits of the interval

This procedure resamples both training runs and within-row evaluation outcomes.
Its interval therefore is **not a training-only interval conditional on a fixed
test set**. Although the point estimate averages the observed test cases, the
bootstrap treats their within-row composition as variable.

Evaluation IDs are shared across actual training rows. If a scenario produces
method-specific effects that are correlated across training runs, independently
resampling those IDs within rows does not preserve their joint shared-case
structure. The retained nested procedure must not be claimed to capture every
source of uncertainty associated with new common scenarios. Its coverage for
such a broader population is not established by the code or this decision.

Report the interval as a **nested paired bootstrap summary for the tested
configuration and seed design**, together with the individual training-seed
contrasts. Do not generalize beyond the tested task, observation encoder,
outage conditions, learner and budget, or describe the interval as universally
calibrated for new tasks, new failure processes or a new shared-case population.

With only **three training seeds**, the outer level has very limited empirical
support. Ten thousand bootstrap replicates are Monte Carlo draws from that
limited empirical distribution, not ten thousand independent trained agents or
additional experimental observations. Increasing that count reduces numerical
sampling noise; it does not cure limited replication, shared-case dependence,
missing provenance or an incomplete experiment.

An interval crossing zero leaves improvement unresolved. An interval excluding
zero may be reported with its numerical endpoints and the limited scope above;
it does not, by itself, establish a general advantage or validate the proposed
mechanism. Supporting the grouping explanation still requires both the primary
policy contrast and real evidence of excess outage sampling by PER, interpreted
alongside weighted loss and the mixture control.

## What the published pilot actually contains

Inspected sources are the sixteen tracked files in
[`results/areg_pilot`](../results/areg_pilot): one config, training log and summary
per sampler, plus one collector-specific frozen summary per sampler. Each config
marks `experiment_kind="pilot"`, `status="complete"`, training seed 0 and
`burst25_L4` training. It records 100,000 decisions, 23,751 optimizer steps,
100 final curve-reference episodes in the **same** observation condition, and
curve seed base 7,000,000. The reported source commit is `29bbe9a`, with a clean
worktree and source/asset/software/checkpoint hashes in the configs.

| Sampler | Reported curve hit rate | Reported mean return |
|---|---:|---:|
| Uniform | 0.05 | -0.07499 |
| PER | 0.09 | 0.01842 |
| Mixture | 0.05 | -0.02381 |
| Grouped | 0.07 | -0.01195 |

These are descriptive **single-training-seed, shortened-budget pilot** summaries,
not the planned three-seed 300,000-decision experiment or held-out L8 evaluation.
For example, 0.07 minus 0.09 is a same-condition curve-reference difference,
not the primary grouped-minus-PER effect. No primary CI or significance claim is
inferred from this table. The pilot's beta schedule reaches 1 at its configured
100,000-decision endpoint; its budget should not be silently equated with the
300,000-decision training schedule.

Each frozen summary recomputes all four sampler laws on that collector's buffer,
which is useful as a within-buffer counterfactual. The **four collectors' source
hashes differ**: they are not four policies evaluated on one shared buffer.
On the grouped collector's frozen buffer, for example, the tag share is 0.26856,
and expected outage mass is 0.29845084 under PER versus 0.26856 under grouped.
This describes allocation on that source, not a learned-policy benefit.

The tracked pilot directory contains summaries and recorded hashes, but not the
referenced checkpoint binaries, episode-level curve evaluation rows, full frozen
source CSVs or per-item probability exports. Thus this documentation inspection
does not independently verify checkpoint bytes, reconstruct paired episode
differences, reproduce a bootstrap interval, or regenerate the frozen analysis.
Do not imply that those missing artifacts were checked merely because a config
records their hashes. Training-log rows are correlated telemetry, not substitutes
for independent training seeds or episode-level paired evaluation data.

## Required reporting for subsequent study results

- Keep this dated clarification with the final study report and state that it
  follows the published pilot. Preserve the pilot/main/smoke/legacy labels.
- Publish the complete three-training-seed and 100-held-out-ID grids, individual
  seed contrasts, actual checkpoint/config/asset provenance and exact analysis
  invocation before making the primary comparison.
- State the independent-within-row evaluation resampling rule, the shared-case
  dependence caveat and the three-training-seed limitation next to reported CIs.
- Retain all planned method comparisons and negative or unresolved results.
  Do not choose a method or an uncertainty procedure because its observed CI is
  more favorable. Any future alternative analysis must be explicitly labelled
  and justified, not substituted silently for this procedure.
- Limit conclusions to the tested setup. Distinguish policy evidence from
  sampler allocation, weighted-loss diagnostics and implementation validation.

## Implementation of the clarification

README, INTEGRATION and the research draft record this decision. Comparison
reports identify the nested paired method, number of replicates, RNG seed and
confidence level, and print the shared-case and training-only caveats alongside
the interval. The numerical resampling procedure is retained. The pilot remains
separate from the older legacy PER logs and 64-decision pipeline smoke runs.
