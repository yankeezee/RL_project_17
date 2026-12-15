> Historical project notes. See the [current study and materials](../README.md) for the completed experiments.

# Does prioritized replay oversample observation outages in ViZDoom?

**Working research draft, updated 30 November 2026.** Sections 3–5 describe the
initial audit at main9056806; Section 6 records integration and Section 7 records
the subsequently published common pilot and the bootstrap clarification.
Initial code audit target: `origin/main`
`90568060e8572afcdfd275bd1817f89dc6545dab`. This document separates the planned
controlled experiment from legacy telemetry already committed to the repository.
It is not a completed experimental paper. No primary grouped-versus-PER policy
result or confidence interval is currently established.

## Abstract

We investigate whether proportional prioritized experience replay allocates an
excessive share of updates to transitions involving injected observation outages.
We propose grouped proportional replay: select outage-tagged and other transitions
according to their current buffer occupancy, while retaining TD-error
prioritization within each group. The planned comparison uses a shared Double DQN
learner in ViZDoom's `predict_position` scenario, with uniform replay and a
uniform–PER mixture as controls. A common exploratory pilot now provides
100,000-decision training logs for each method using one training seed and L4
bursts. Its final 100-episode curve-reference hit rates range from 0.05 to 0.09;
these summaries are evaluated in L4 and do not constitute the primary held-out
L8 comparison. The shared implementation passes short native-engine checks,
while published pilot artifacts lack checkpoint binaries and raw replay sources
needed for independent reconstruction. Earlier legacy PER telemetry predates
environment corrections and is retained separately as motivation. Neither the
pilot nor legacy data establish improved grouped-policy performance. We describe
the implementation, descriptive allocation evidence and validation still needed
before the planned primary comparison can be reported.

## 1. Introduction

Experience replay reuses transitions collected by an agent. Uniform replay
allocates updates according to stored frequency; proportional PER uses TD-error
priorities to emphasize some transitions [1]. Large residuals may indicate useful
learning opportunities, but they can also arise when the observation does not
resolve the underlying state. Intermittent delivery failures offer a controlled
way to study this distinction without defining uncertainty from the TD residual
itself.

Our question is whether PER allocates too many updates to transitions involving
missing observations, and whether preserving their buffer frequency improves
performance under unseen outage patterns. This is a falsifiable hypothesis:
outage experience may contain valuable rewards, recovery events, or useful
information and may deserve additional replay. Grouping should not be presumed
beneficial solely because it enforces an allocation constraint.

The project isolates replay allocation while keeping the task, observation
representation, learner and update budget common. A 50/50 uniform–PER mixture
tests whether any improvement is explained by weaker prioritization generally,
rather than by the outage-specific grouping rule.

## 2. Methods: planned controlled experiment

### 2.1 Task, observations and outages

The task is the built-in ViZDoom `predict_position` scenario [3], with default
rewards and episode limit. The stationary player turns and fires one rocket at a
moving target. Actions are no-op, turn left, turn right and fire, held for four
game tics per decision.

Every policy receives the same four-entry history. Each entry contains player
heading, previous-action encoding, injected delivery and target-detection flags,
the last measured target world-plane position, its age, and an initialization
flag; remaining task time is appended. Positions are read from labels of visible
targets on delivered frames. Missing measurements are forward-filled; before the
first detection, coordinates are zero and marked uninitialized. A delivered
frame without a visible target is distinct from an injected outage. Hidden
target positions and engine target velocities are excluded from policy inputs.

Training conditions are clean delivery and burst loss with stationary missing
fraction \(p=0.25\) and mean burst length \(L=4\) decisions. The two-state channel
uses recovery probability \(1/L\) and onset probability
\(p/[L(1-p)]\), starts available at every episode reset, and evolves independently
of policy actions. Evaluation conditions are clean delivery, independent 25%
loss, and 25% burst loss with mean lengths four and eight decisions.

### 2.2 Common learner and budget

The planned learner is Double DQN [2], using two 64-unit ReLU hidden layers,
discount 0.99, Adam at learning rate \(10^{-4}\), unit-threshold Huber loss,
capacity 50,000 FIFO replay and batch size 64. Warm-up interactions count toward
the 300,000-decision budget. Updates start at decision 5,000 and occur once every
four decisions; the target network is copied every 1,000 optimizer steps.
Exploration decreases linearly from 1 to 0.05 over the first 100,000 decisions.
The final checkpoint is used, rather than selecting the best held-out checkpoint.

The regression target is

\[
y_i=r_i+\gamma(1-z_i)Q_{\bar\theta}
\big(s'_i,\arg\max_a Q_\theta(s'_i,a)\big),
\qquad \delta_i=y_i-Q_\theta(s_i,a_i).
\]

Here \(z_i\) marks finite task termination, including the scenario timeout.
There is no next-state bootstrap at task end.

### 2.3 Replay allocation and importance weights

Transition tag \(c_i=1\) means that an injected outage affects the current
observation, or the next observation of a nonterminal transition. Only the current
delivery flag contributes at task end. For current occupancy \(N\), groups
\(G_c\), and mass \(u_i=(|\delta_i|+10^{-6})^{0.6}\), the planned probabilities are

\[
P_U(i)=1/N,\qquad P_P(i)=u_i/\sum_j u_j,
\]
\[
P_M(i)=0.5/N+0.5P_P(i),\qquad
P_G(i)=\frac{|G_{c_i}|}{N}\frac{u_i}{\sum_{j\in G_{c_i}}u_j}.
\]

Grouped replay chooses a group by its current occupancy share and prioritizes
within it. Empty groups are not selected. Shares are preserved in expectation,
not as fixed quotas within each batch. With one group it reduces to PER; with
equal priorities it reduces to uniform replay.

Draws are with replacement. Importance weights use the sampler's full marginal
probability, including both mixture branches:

\[
w_i^{raw}=(NP(i))^{-\beta},\qquad
w_i=w_i^{raw}/\max_{j\in\mathrm{buffer}}w_j^{raw}.
\]

Beta increases from 0.4 to 1 along the total interaction schedule. The objective
is the minibatch mean of \(w_i\operatorname{Huber}(\delta_i)\), without further
normalization by the minibatch maximum weight or by the sum of weights.
New priorities use the current buffer maximum; refresh occurs after the
optimizer step using detached residuals from that loss.

### 2.4 Diagnostics and controlled sampler analysis

For each sampling event, replay allocation must be compared with the outage-tag
share at that same event. Across updates, the baseline is
\(\sum_t B_t|G_{1,t}|/N_t\), not the final buffer share multiplied by all past draws.
Diagnostics include sampled and expected allocation, TD error, lifetime replay
counts, weighted-Huber group numerators, group-draw and batch-draw denominators,
and sampler/update/logging cost.

A group's mean weighted loss within that group is distinct from its contribution
to the total batch loss. Frequency alone is not learning influence, and weighted
loss is itself not a measurement of the gradient's direction or norm.

The injected frame-outage rate is also distinct from the transition-tag rate.
For a stationary nonterminal burst chain, the current-or-next tag has probability
\(p+(1-p)p_{onset}=0.3125\) when \(p=.25,L=4\). Available episode resets, terminal
exceptions and collected trajectories change finite-buffer shares. Consequently,
oversampling is assessed against measured tag occupancy, not directly against 25%.

All four probability vectors will also be recomputed on one common frozen buffer
with identical transitions, tags and priorities. This separates a sampler's
allocation rule from differences in experience collected by independent policies.

### 2.5 Planned paired evaluation

The planned grid is four samplers × two training regimes × three training seeds,
with 100 shared held-out scenario/channel seeds per test condition. The primary
contrast is grouped PER minus PER hit rate after burst training, tested on
mean-length-eight bursts. Seed-level differences and a paired hierarchical
bootstrap interval will be reported, with return, missed shots, timeouts and cost
as supporting outcomes.

The current bootstrap code pairs method outcomes at both seed indices, but draws
evaluation IDs independently within each resampled training row. Since evaluation
IDs are also shared across training rows, this procedure does not preserve
cross-row shared-case dependence. On 30 November, after publication of the pilot,
the team retained the existing procedure and limited conclusions to the tested
setup. The interval is not training-only uncertainty conditional on the fixed
test set. No crossed/common-index alternative was introduced or selected using
interval results. Three training seeds sharply limit uncertainty precision.
The chronology and interpretation are recorded in BOOTSTRAP_DECISION.md.

Support for the proposed mechanism requires both a positive primary policy
contrast and excess PER outage allocation on real logs. An interval spanning zero
leaves improvement unresolved. A similar mixture benefit weakens a grouping-
specific interpretation.

## 3. Implementation status at the audited commit

`main` now contains Double DQN, a training loop, uniform and proportional PER,
environment corrections, evaluation scripts and paired statistics. The learner
computes global-minimum-probability IS normalization and importance-weighted
unreduced Huber loss. Its current replay sampler supports **uniform and PER only**;
grouped and mixture cannot yet be selected in the training CLI.

Grouped replay, richer diagnostics and frozen-buffer tooling exist separately in
`grouped_replay_implementation` (`fb51054`) and the standalone replay package. Their
earlier 100-test validation and untrained engine demo are implementation evidence,
not results of a trained grouped-policy comparison. They are not yet wired into
the audited main learner.

Before the controlled experiment, integration must reconcile payload contracts,
raw-priority conventions, duplicate updates, scalar probability reporting and
replay-count/loss-numerator logging. Current main uses direct indexed assignment
for duplicate priority refreshes rather than an explicit order-independent
reduction. The current learner logs group contributions to batch loss but does
not preserve all per-group denominators and per-transition replay exposure needed
for the richer planned diagnostics. Finite-value rejection and checkpoint
provenance/resume validation also require verification by the testing audit.

Environment corrections in `fdcdd6e` remember a kill reward that may precede
terminal by a decision, avoid drawing/counting nonexistent terminal observations,
use the engine timeout predicate, and revise initialization and position scaling.
These changes affect comparability with earlier telemetry. The accompanying
testing audit executed the evaluation checks with the native engine and confirmed
a 75-decision no-op timeout. A prior suspicion that the start delay necessarily
shortened this limit is therefore not supported by the observed engine behavior.

The initial targeted audit ran ten additional checks, with five passing and five
failing: duplicate priority refresh depends on input order; non-finite priority
updates are accepted; duplicate evaluation rows can falsely mark a cell complete;
conflicting duplicate outcome cells can be silently overwritten; and evaluating
non-finite terminal next-state values can contaminate a nominally masked target.
These are implementation/audit findings, not additional trained-policy results.
The terminal numerical case is an edge case rather than evidence that the finite
observations in the committed logs suffered that failure. Full executed commands
and current test coverage belong in the accompanying test report.

## 4. Preliminary evidence: legacy PER telemetry only

### 4.1 Available artifacts and provenance

The repository contains two PER logs and two summaries, each for training seed 0:
`ddqn_per_clean_seed0_*` and `ddqn_per_burst25_L4_seed0_*`. Each log has 300 rows
at 1,000-decision intervals, ends at 300,000 decisions, and records 73,751 optimizer
steps. The step count is consistent with inclusive updates at 5,000 through
300,000 every four decisions.

Git history places these artifacts in `fc5cfc9`, **before** environment corrections
in `fdcdd6e`. They must therefore be treated as legacy exploratory telemetry, not
as reruns of the current environment. Checkpoints, exact run invocation, asset
hashes, executable environment and a complete code-to-run manifest are absent
from the tracked evidence. No new protocol-scale training run was performed for
this draft. A separate 64-decision native-engine training smoke test verified the
pipeline only, as described in Section 4.4; it is not included in these legacy results.

### 4.2 Replay allocation in the final logged burst window

The following values are taken directly from the final CSV row. The logger
averages the last 250 optimizer updates, so these are **window statistics**, not
one immutable final-buffer snapshot or independent replicates.

| Quantity | PER burst, training seed 0 |
|---|---:|
| Buffer outage-tag share | 0.26764632 |
| Observed replay outage-tag share | 0.30406250 |
| Expected PER outage-tag share | 0.30780646 |
| Observed allocation ratio | 1.13606083 |
| Expected allocation ratio | 1.15004928 |
| Mean absolute TD error, outage draws | 0.10882612 |
| Mean absolute TD error, other draws | 0.09289030 |
| Outage contribution to weighted batch loss | 0.000003192882 |
| Other contribution to weighted batch loss | 0.000006063855 |

In that window, expected PER allocation exceeds the time-matched buffer baseline
by approximately **4.02 percentage points**. This is a descriptive indication of
excess replay allocation in one legacy run. It does not show that the excess is
harmful, that it generalizes across training seeds, or that grouping improves
performance. No confidence interval is inferred from the 300 correlated log rows.

The two loss contributions sum to total weighted loss up to numerical precision.
A direct audit over the 296 finite-loss rows found maximum absolute decomposition
errors below \(10^{-9}\) for burst and \(10^{-11}\) for clean. This verifies the
stored arithmetic, not the scientific validity of the old collection protocol.

![Legacy single-seed PER replay telemetry](legacy_per_telemetry.png)

**Figure 1. Legacy exploratory telemetry, not a policy comparison.** Each point
is a reported window of up to 250 optimizer updates from one PER training seed.
Buffer occupancy and replay allocation are matched in time. Log windows and
successive transitions must not be treated as independent experiment replicates.
The figure and arithmetic checks were prepared in `LEGACY_DATA_CHECK.json` and
`legacy_per_telemetry.png` by the coordinating audit.

### 4.3 Why the policy summaries are not the primary result

The legacy summaries report greedy hit rates 0.13 (clean-trained PER) and 0.06
(burst-trained PER), with returns 0.15306 and 0.03278 respectively. The current
training source evaluates on learning-curve seeds in the **same observation
condition as training**, rather than the primary held-out L=8 comparison.
The exact older runtime cannot be reconstructed solely from those summaries.

Moreover, the clean summary's mean return exceeds its reported hit rate. With
one +1 kill reward and a nonpositive living penalty, valid kill accounting should
give mean return no greater than mean kill indicator. The discrepancy is
consistent with the previously documented hit-detection issue, but cannot be
resolved conclusively without the original checkpoint/episode-level records or
a controlled rerun. These summaries should not be used as validated policy scores.

Neither grouped, mixture nor uniform policy results, three-seed replication,
held-out episode rows nor the primary paired contrast are available in this
tracked evidence. Computing a grouped-minus-PER effect or bootstrap interval
from it would be unsupported.

### 4.4 Executed validation during this review

The review ran the existing evaluation/statistics checks with native ViZDoom;
they passed, including determinism for a fixed seed. A separate no-op episode
confirmed task timeout at 75 decisions, engine time 316 after initial time 16,
with the wrapper's remaining-time feature equal to zero at termination. Thus
the start delay does not shorten the configured 300-tic action budget in this
observed engine configuration.

An isolated PER smoke test used the native environment for 64 decisions, a warm-up
of eight, batch size eight and capacity 128, with two final learning-curve-reference
episodes. It completed 15 optimizer steps and all model parameters were finite.
The shortened schedule deliberately exercises code paths; it is not the shared
300,000-decision experiment or a held-out performance measurement. Its files are
kept under `tests/native_training_smoke/`, separate from the committed legacy runs.

The existing environment suite also completed successfully (exit code 0). It
covered 80 random-policy episodes across the four observation conditions and
150 further kill-accounting episodes, in which all 12 observed kills were counted
as hits. The observed normalized coordinate range was approximately [-1.00, 0.95].
Checks of action-independent paired masks and disjoint seed sets passed, and a
long channel trace had missing fraction 0.251. These are environment-validation
measurements, not learned-policy evaluation results.

Both existing test scripts passed. Ten additional targeted checks nevertheless
produced five passes and the five failures listed in Section 3. Passing the
existing suites must not be presented as complete numerical/integration
correctness. Commands, detailed traces and limitations are recorded in
`tests/TEST_REPORT.md`; no targeted failures were silently converted into passes.

## 5. Limitations and required evidence

The immediate scientific task is integration and provenance, followed by a
common pilot and controlled runs—not selection of the most favorable legacy
curve. All samplers must use the same corrected observation encoder and learner.
Recorded runs need code/config/asset hashes, seed partitions, final checkpoint
identity and episode-level outcome accounting. Evaluation resume must validate
unique seed IDs and a complete intended grid, rather than assuming row counts
imply completeness; duplicate seed rows must not silently replace observations.

The study remains narrow: one scenario, idealized labels, a short history and
three training seeds. Group tags are observable proxies for missing information,
not labels of irreducible error. The earlier synthetic sampler examples and
untrained ViZDoom videos establish neither a trained-policy advantage nor the
proposed causal mechanism. Negative or unresolved results remain informative.

**Current conclusion:** implementation and exploratory telemetry justify testing
the question; the central claim about whether grouped replay improves policy
performance under outages remains open.

## Data and references

- Code/protocol: `RL_project_17` at `9056806`, especially
  `Research_Proposal_RL2026.md`, `train.py`, `replay.py`, `networks.py`,
  `env/doom_env.py`, `evaluate.py`, `paired_stats.py`.
- Legacy CSV: `ddqn_per_burst25_L4_seed0_logs.csv`, SHA-256
  `a53fd1a9c998f578ee0ceeb3bfb566ec26decba6a2c11288fb70982d30cc156a`;
  `ddqn_per_clean_seed0_logs.csv`, SHA-256
  `248b1296741fa26a0bf117f2f55524686bcfc6a291764f34f7ab86d1f807b6d0`.
  These hashes identify the local checkout bytes inspected for this draft;
  cross-platform newline conversion may change a byte-level hash.
- Earlier implementation: branch `grouped_replay_implementation`, `fb51054`.
- [1] Schaul, Quan, Antonoglou and Silver. *Prioritized Experience Replay*.
  ICLR 2016. [Primary paper record](https://arxiv.org/abs/1511.05952).
- [2] van Hasselt, Guez and Silver. *Deep Reinforcement Learning with Double
  Q-learning*. AAAI 2016. [Primary paper record](https://arxiv.org/abs/1509.06461).
- [3] Farama Foundation. *ViZDoom default scenarios: Predict Position*.
  [Official documentation](https://vizdoom.farama.org/environments/default/#predict-position).

The external records above were checked on 29 November 2026. The broader research
audit and executed test report should accompany this draft before submission.


## 6. Integration update after the audit

The reviewed gaps are now addressed in the integration branch: the common learner
accepts uniform, PER, mixture and grouped replay through the same array adapter.
The network, observation encoder, rewards, default schedule and nested bootstrap
are preserved. Duplicate priority updates reduce max absolute TD; nonfinite
updates are rejected atomically, terminal next states are excluded from the Q
forward pass, and the optimizer aborts on nonfinite loss/gradients.

Evaluation now requires unique episode keys and matching checkpoint/config/
environment provenance. Resumption adds only missing IDs. Conflicting or identical
duplicates are rejected consistently in summaries and comparisons. Study analyses
are gated by the full intended seed grid and verified study-policy metadata;
labelled diagnostic analysis remains possible. Source hashes use canonical LF,
while data and checkpoint hashes preserve exact bytes.

The integrated test suite passed155 checks with no failures or skips. All four
samplers completed real-engine pipeline smoke runs of64 decisions and15 updates
each, with finite parameters. Eight pilot-seed evaluation episodes verified
resume1-to-2 and a repeated completed resume without duplicate rows. These runs
used explicit smoke-only overrides and did not use final held-out IDs. Repeating
the smoke after the provenance-only correction produced identical checkpoint
bytes for all four methods in the same runtime. This is execution/reproducibility
evidence, not policy-efficacy evidence.

The earlier five targeted failures describe the base commit, not unresolved
failures of this implementation. Fresh full-budget comparative training, the
three-training-seed policy grid and the primary held-out effect/CI remain absent.
The legacy telemetry and its limitations in Section4 are retained unchanged.
The team's subsequent clarification retains the bootstrap with explicit
limitations; see Section 7 and BOOTSTRAP_DECISION.md.

Acceptance evidence: ../validation/integration_20261129/acceptance.json,
pytest.xml, native_smoke.json and pilot_eval.csv. The research protocol has not
been selected using these smoke outcomes.

## 7. Common pilot and interpretation update — 30 November 2026

Commit 3b09a20 publishes a common pilot at 100,000 decisions per sampler, all
using burst25_L4 and training seed 0, with 23,751 optimizer updates each. Configs
record source commit 29bbe9a and identical common settings. Final summaries
use 100 curve-reference episodes (seed base 7,000,000) in L4, not held-out L8.

| Sampler | Curve-reference hit rate | Mean return |
|---|---:|---:|
| Uniform | 0.05 | -0.07499 |
| PER | 0.09 | 0.01842 |
| Mixture | 0.05 | -0.02381 |
| Grouped | 0.07 | -0.01195 |

This table is descriptive, single-training-seed pilot evidence. Its differences
cannot answer the primary L4-training/L8-testing question, support a three-seed
CI, or select a preferred implementation. The pilot beta schedule reaches 1
at 100,000 decisions; the unchanged 300,000-decision study schedule would be at
0.6 at that point. Thus it is not simply the first third of a study training run.

The upload contains four configs, four training CSVs, four final summaries and
four frozen summaries. The source/config consistency and telemetry can be
audited. Referenced checkpoint files, raw batch/per-draw diagnostics, episode
outcomes and frozen source CSVs are not published. Their recorded hashes cannot
be independently verified or used to regenerate evaluations without those files.

Each collector-specific frozen summary computes all four sampler laws on its
own source, but the four source hashes differ. These are within-buffer sampler
counterfactuals, not matched policy outcomes or a single common collector buffer.
Retain the distinction between allocation and learning effects.

After this pilot was published, the team agreed to retain the planned nested
paired bootstrap and restrict conclusions to the tested setup. This is a dated
interpretation clarification, not a claim that the exact procedure was newly
preregistered before all results. Test IDs are resampled independently within
selected training rows; the shared-case limitation and three-seed limitation
must accompany intervals. No primary held-out interval is computed from this pilot.
