# Does prioritized replay oversample observation outages in ViZDoom?

A controlled replay-allocation study in ViZDoom predict_position.
The protocol is [Research_Proposal_RL2026.md](Research_Proposal_RL2026.md).
This integration starts from main 9056806 and connects the previously validated
grouped replay contribution to the existing Double DQN learner.

## Current status

All four samplers now run through the **same learner**: uniform, proportional PER,
50/50 uniform–PER mixture and grouped PER. The network, task rewards, observation
encoder, actions, default budgets and nested paired bootstrap are preserved.

Implemented and checked in short runs:

- Correct current/nonterminal-next injected outage tags; task-ending timeouts.
- FIFO capacity 50,000, batch 64, current-max insertion, max-absolute-TD duplicate
  refresh, stale-generation protection and finite-value rejection.
- Full marginal probabilities and IS weights normalized over the current buffer.
- Importance-weighted unreduced Huber loss followed by a batch mean.
- Per-update replay diagnostics, optional per-draw logs, lifetime counts and
  explicit group-loss numerators/denominators.
- Common frozen-buffer analysis with four probability/weight vectors.
- Unique episode keys, missing-only evaluation resume, checkpoint/environment
  provenance and duplicate rejection in statistics.
- Protection against terminal NaN next-Q and nonfinite optimizer updates.

Full comparative training, a 24-policy checkpoint grid and the primary
grouped-minus-PER performance result are **not completed**. Smoke runs verify the
pipeline; they do not establish improved policy performance.

**30 November update:** Areg published a common 100,000-decision pilot for all
four samplers in [results/areg_pilot](results/areg_pilot), using training seed 0
and L4 bursts. Its 100-episode summaries use curve-reference seeds in L4, not the
primary held-out L8 test. Checkpoints and raw replay/frozen-source files are not
included in that upload. This pilot does not replace the planned study grid.
The follow-up suite passed **178 tests**. Native Windows evaluation with one
and two workers matched on all 16 episode records per invocation; these checks
use the archived small smoke models, not the unavailable pilot checkpoints.

## Layout

| Path | Purpose |
|---|---|
| env/ | Existing corrected ViZDoom wrapper, outages and disjoint seed ranges |
| networks.py | Shared 64/64 ReLU network and Double DQN target |
| replay.py | Compatible array adapter for all four samplers |
| outage_replay/ | Validated priority trees, tagging, diagnostics and frozen analysis |
| train.py | Common collection/update loop and final checkpoint/config outputs |
| evaluate.py, evaluation_data.py | Frozen-policy evaluation, episode validation and safe resume |
| paired_stats.py | Paired summaries and unchanged nested bootstrap |
| provenance.py | Source, asset and checkpoint fingerprints |
| scripts/ | Diagnostics plots, frozen analysis, benchmarks and real-engine smoke |
| tools/ | ASCII-path runtime bootstrap for Windows |
| tests/ | Core and integration regression checks |
| validation/integration_20261129/ | Recorded acceptance evidence and reproduction commands |
| docs/ | Methods, research draft and limitations |

[Integration contract](INTEGRATION.md) · [Research log](RESEARCH_LOG.md) ·
[Remaining team tasks](NEXT_STEPS.md) · [Methods](docs/METHODS.md) ·
[Research draft](docs/RESEARCH_DRAFT.md) · [Bootstrap decision](docs/BOOTSTRAP_DECISION.md)

## Setup and tests

Use a Python environment containing the project dependencies. The original
requirements.txt pins are preserved. The actual CPU validation environment is
recorded separately in requirements-tested.txt: Python 3.13.11, NumPy 2.4.2,
PyTorch 2.10.0+cpu, ViZDoom 1.3.3, pytest 9.0.3 and Matplotlib 3.10.8.
Other exact version combinations and GPU behavior have not been validated here.

    python -m pip install -r requirements.txt
    python -m pip install -e ".[analysis,test]"
    python -m pytest -q

Pytest is scoped to tests/. The original engine scripts remain explicit:

    python test_env.py
    python test_evaluation.py

On Windows with Unicode paths, use the actual-engine bootstrap:

    python -m tools.run_native test_evaluation.py
    python -m tools.run_native train.py --sampler grouped --condition burst25_L4 --seed 0 --output-dir runs/study

If ViZDoom is in a local vendor directory rather than the environment, add
--vendor path/to/vendor before the script name. The bootstrap copies unchanged
engine/scenario files into an ASCII temporary directory. Outputs and checkpoint
inputs are resolved against the original directory, so they are not discarded
with the temporary runtime. No substitute environment is used.

## Short real-engine verification

    python -m scripts.native_integration_smoke --output runs/new_pipeline_smoke

This runs four separate **pipeline_smoke** jobs: 64 decisions, warm-up 8, batch 8,
capacity 128, target copy every 2 updates and two curve-reference episodes.
Each method performs 15 actual optimizer steps. It then verifies evaluation
resume from one to two **pilot** seed IDs and a no-op completed resume.

These overrides apply only to the explicit smoke helper. The main learner
defaults remain 300,000 decisions, warm-up 5,000, batch 64, capacity 50,000 and
target copy every 1,000 optimizer steps. Final held-out IDs are not used in this
smoke. Existing output prefixes are rejected: choose a new directory.

Smoke/pilot checkpoints require --allow-smoke in evaluate.py and cannot enter a
formal comparison unnoticed. Small synthetic tests, prior untrained Doom videos
and these tiny learned checkpoints are not primary experimental evidence.

## Training and outputs

    python train.py --sampler grouped --condition burst25_L4 --seed 0 --output-dir runs/study
    python train.py --sampler mixture --condition burst25_L4 --seed 0 --output-dir runs/study

Use all four samplers, clean/burst25_L4 training and three training seeds for the
study after the common pilot. A run writes:

- Final network state_dict, compatible with evaluation.
- Configuration, exact schedule, software, source/asset hashes, base Git revision,
  dirty flag, completion status and final checkpoint hash.
- Aggregate CSV and curve-reference summary.
- Full batch replay JSONL; optional per-draw JSONL via --sample-details.
- One final frozen source and an analysis of all four samplers on that source.

Default output is runs/, ignored by Git. Checkpoints store network weights;
full training resume is not implemented. The final greedy summary uses
learning-curve seeds in the same observation condition, not the held-out test.

The sampler keeps the caller Generator contract. Core raw priority is
abs(TD)+1e-6; the adapter starts at raw 1+1e-6 to match the existing initial
abs-priority 1. Do not add epsilon or alpha a second time. See INTEGRATION.md.

## Paired evaluation and safe resume

    python evaluate.py --checkpoints runs/study --out results/eval.csv --workers 6
    python paired_stats.py results/eval.csv
    python paired_stats.py results/eval.csv --all
    python paired_stats.py results/eval.csv --summary

The full study uses 100 shared held-out IDs per condition. Every episode key
(method, training regime, training seed, condition, evaluation seed) must be
unique. The CSV sidecar records policy/config/environment/asset provenance.
Resume adds only missing IDs; expanding 20 to 100 does not duplicate the first20.

Changing a checkpoint, config or environment, shrinking the seed set, modifying
a completed CSV, or attempting to resume nonempty legacy CSV without provenance
requires a new output file. Stats reject duplicate rows, including identical
ones, instead of silently weighting summary and comparison differently.

Formal CLI comparisons require three training seeds, all100 held-out IDs and
verified study checkpoint provenance. Explicit --allow-partial is diagnostic
analysis only. Unverified legacy weights require an explicit diagnostic flag;
smoke checkpoints cannot be presented as study checkpoints.

The team agreed on 30 November to keep the planned nested paired bootstrap and
limit conclusions to the tested setup. Evaluation IDs are resampled independently
within selected training rows, so shared-case dependence across rows is not
preserved. Its interval must not be described as training-only uncertainty
conditional on the fixed test set. Three training seeds limit precision.
No crossed-bootstrap alternative was introduced or selected using the results;
see [the recorded decision](docs/BOOTSTRAP_DECISION.md).

## Replay diagnostics and frozen analysis

    python -m scripts.plot_diagnostics --logs runs/study/diagnostics --output results/plots
    python -m scripts.plot_diagnostics --frozen-analysis runs/study/ddqn_grouped_burst25_L4_seed0_frozen/analysis --output results/plots
    python -m scripts.synthetic_demo --output results/new_synthetic
    python -m scripts.benchmark_refresh --output results/refresh_benchmark.json

Audit and plot the team's published pilot without evaluating the held-out set:

    python -m scripts.audit_pilot
    python -m scripts.plot_pilot --output results/pilot_telemetry.png

Allocation compares observed draws with the group's occupancy at each sampling
event. It never compares all past counts with only final occupancy. Loss logs
distinguish within-group means from group contributions to the batch loss.
Frozen priorities can be stale relative to the final network; a snapshot is an
analysis artifact, not a full resumable checkpoint or fresh all-buffer TD pass.

The nominal25% frame loss is not the transition-tag share: tags include current
or nonterminal-next outage. In a stationary nonterminal L4 chain the theoretical
tag probability is .3125; finite episodes and resets alter actual occupancy.
Always compare replay allocation with measured, time-matched tags.

## Evidence and remaining work

The final acceptance counts and actual commands are in
[validation/integration_20261129/README.md](validation/integration_20261129/README.md).
The [30 November follow-up](validation/team_followup_20261130/README.md) records
the pilot audit, bootstrap reporting checks and matching native serial/parallel
episode results (16 per invocation, pilot IDs only, original smoke models).
Earlier main test scripts passed on the actual engine; the new tests also cover
the previously failing duplicate/NaN/resume/terminal cases.

The two root PER CSV runs are retained unchanged as **legacy exploratory data**
from before environment corrections. Their clean summary has mean return .15306
above reported hit rate .13, inconsistent with correct kill accounting. They are
not validated scores of the corrected pipeline and cannot supply a primary CI.

The implementation contributions and the common pilot are now available. Next:
share the pilot checkpoint/raw diagnostic artifacts, record the common main-run
budget, then execute the full training grid and paired evaluation. Keep the
agreed bootstrap with its explicit limitations. Target-host validation remains
necessary; a Windows check does not establish Linux/WSL or GPU behavior.

Primary comparison remains **grouped minus PER hit rate after L4 burst training,
tested on L8 bursts**. Support needs both a positive performance contrast and
evidence of PER's excess outage allocation. A confidence interval crossing zero
leaves improvement unresolved; a similar mixture benefit weakens an outage-
specific explanation. Replay frequency alone is not learning influence.

## Existing environment and demonstration

Conditions: clean, indep25, burst25_L4, burst25_L8. Default predict_position rewards
and timeout remain unchanged. Actual no-op timeout is75 decisions: engine time
16→316 for300 tics after the start offset. The old71-step suspicion was wrong.

    python watch.py --agent random --condition burst25_L4 --episodes 5
    python play.py --episodes 5

The earlier genuine ViZDoom untrained-agent
[demo](https://github.com/yankeezee/RL_project_17/tree/grouped_replay_implementation/demo)
remains separate from trained-policy evidence.
