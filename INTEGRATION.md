# Shared learner integration contract

The common collector, network, rewards, observation encoder and default training
schedule come from main `9056806`. The environment fixes from `fdcdd6e` are kept.
The validated replay core is now available as `outage_replay`; root `replay.py`
adapts its payload API to the existing array-based learner. All four methods use
the same learner. No main-study policy performance result is claimed.

## Arrays and sampling

```python
from replay import ReplayBuffer
buffer = ReplayBuffer(50_000, obs_dim, sampler="grouped")
current_delivered = env.delivered
next_obs, reward, done, info = env.step(action)
tag = bool(not current_delivered or (not done and not info["delivered"]))
buffer.push(obs, action, reward, next_obs, done, outage=tag)
sample = buffer.sample(64, rng, beta)
# sample: obs/actions/rewards/next_obs/dones/outages/indices/weights
# plus probabilities/transition_ids/replay_counts/replay_batch/sampler_seconds
```

Capture the current flag **before** step. A terminal transition has no next flag:
`info['delivered']` is None and the short-circuit excludes it. An outage tag is
not a target-detection mask. Timeout is a finite task end, so dones=1.

`push` copies observation values into owned float32 arrays and ignores terminal
next observations, storing a zero placeholder that is never bootstrapped. The
core stores the already-computed tag via `add_tagged`, without inventing flags.
Use `outage_replay.outage_tag` if flags are available directly elsewhere.

The adapter preserves the caller-owned NumPy Generator: sampler draws advance
the same stream passed by the existing learner. Do not change RNG ownership for
only one sampler. A future split into exploration/replay streams must be applied
consistently and recorded before study runs.

## Priorities and weights

The main adapter retains the old priority convention externally: `priorities`
reports abs(TD). The core stores raw=abs(TD)+1e-6 and applies alpha=.6 once.
To match the old initial abs-priority 1, the adapter's first raw priority is
**1+1e-6**. Core-only examples retain their documented default raw priority 1.
All four integrated methods use the same adapter convention.

```python
loss = (weights * unreduced_unit_threshold_huber).mean()
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
buffer.update_priorities(sample["indices"], detached_td,
                         transition_ids=sample["transition_ids"])
```

Weights use the full marginal distribution and maximum raw IS weight across the
whole current buffer. Do not normalize by batch max or sum(weights), and do not
apply alpha/epsilon in the learner. Duplicate refreshes reduce max(abs TD), with
whole-request validation before mutation. Stale IDs after overwrite are rejected.
Omitting IDs remains compatible with old synchronous callers; the shared learner
always supplies them. The buffer is not thread-safe.

Priority/last-TD bookkeeping is refreshed for uniform too, to support comparable
frozen diagnostics; its draw law remains exactly 1/N. Raw observation arrays and
the core's tree metadata are included in reported ndarray bytes; Python overhead
and process RSS are excluded.

## Diagnostic outputs

Each flat run prefix is `ddqn_<sampler>_<condition>_seed<k>` under `--output-dir`
(default `runs/`). Existing prefixes are rejected, not overwritten.

- `<prefix>.pt`: final network state_dict, compatible with the evaluator.
- `<prefix>_config.json`: actual schedule/sizes, seed, source/asset hashes,
  software, experiment kind, status, checkpoint hash and optimizer count.
- `<prefix>_logs.csv`, `<prefix>_summary.csv`: compatible aggregate telemetry.
  The final greedy score uses curve-reference seeds, not held-out evaluation.
- `diagnostics/<prefix>.batches.jsonl`: every sampled update, sample-time N/group
  shares, expected group mass, draw counts, TD moments, lifetime replay counts,
  weighted-loss numerators and both denominators.
- `diagnostics/<prefix>.samples.jsonl`: optional via `--sample-details`; defaults
  off to limit disk cost. Choose common diagnostic windows before the study.
- `<prefix>_frozen/frozen.csv` plus metadata and `analysis/`: one fixed source,
  four recomputed probability/weight vectors, SHA-256 and concentration summaries.

Within-group mean divides a group numerator by group draws. Contribution to
total batch loss divides it by batch draws. The learner passes its actual
weighted per-item Huber values into the logger. Floating reduction order can
differ slightly from the scalar torch mean. Counts retain repeated draws.

Frozen export contains tags, priorities, last measured TD, IDs and replay counts,
not observations or fresh all-buffer TD from the final network. New/unrefreshed
priorities have blank measured TD. Choose/document a common snapshot or recompute
TD with one frozen network if fresh shared priorities are required.

Core state_dict restores core RNG/payload state; the array adapter and training
checkpoint do **not** claim complete training resume. Full resume still needs
payload arrays, online/target/Adam, exploration/replay state, clocks and episode.

## Evaluation integrity

```bash
python evaluate.py --checkpoints runs/ --out results/eval.csv --workers 6
python paired_stats.py results/eval.csv
```

Training configs are checked against checkpoint bytes, filename identity,
environment/network source and scenario assets. Pilot/smoke checkpoints are
rejected by default. Legacy weights lacking configs require the explicitly
diagnostic `--allow-unverified-checkpoints`; they must not be reported as study
results. Evaluation sidecar `<out>.manifest.json` records provenance and seed IDs.

Resume adds only missing unique episode keys. Changing checkpoint/config or
environment, shrinking the seed set, tampering with a completed CSV, or using
nonempty legacy CSV without provenance requires a new output file. Expansion
from 20 to 100 seeds reuses the first 20 and adds only missing 80 per requested
cell. Dataset status refers to completed evaluation writes; formal comparison
separately checks the actual paired cell grid.

Stats reject identical as well as conflicting duplicate keys, so summary and
comparison cannot silently use different row weights. Formal CLI comparisons
require three training seeds, all 100 held-out IDs, matching provenance and
verified study policies. `--allow-partial` is labelled diagnostic analysis only.
The paired nested bootstrap algorithm is unchanged. On 30 November the team
agreed to retain it and limit conclusions to the tested setup. Within-row
evaluation resampling does not preserve common-case dependence across training
rows; its interval is not training-only uncertainty conditional on a fixed test
set. Reports now identify the method, resample count, RNG seed and actual
confidence level. See docs/BOOTSTRAP_DECISION.md for the decision chronology.

Code fingerprints normalize UTF-8 source to LF, avoiding false differences from
Git autocrlf. Checkpoints, config artifacts, CSV and assets retain exact byte hashes.
Data bytes are preserved by .gitattributes. Source fingerprints remain authoritative
when a validation run was made on an uncommitted working tree; its base commit and
dirty flag are recorded rather than inventing a clean revision.

## Correct timeout semantics

Actual engine measurement confirmed 75 no-op decisions: game time 16 → 316 for
configured timeout 300. Timeout counts after the start offset. The current
max_steps=75 and remaining-time input are correct in the validated engine; the
older suggestion of 71 decisions was wrong. No environment settings are changed.
