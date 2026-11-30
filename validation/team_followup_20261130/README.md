# Team follow-up validation — 30 November 2026

Baseline: 3b09a20, including the team's Linux/WSL helper and four-sampler common
pilot. This folder contains audit/verification evidence, not a new study result.
The original 29 November acceptance folder is retained unchanged.

Final combined suite: **178 passed in 16.02 seconds**, zero failures/errors/skips.
See pytest.txt/xml and acceptance.json. Baseline at 3b09a20 passed 155 tests;
the follow-up adds 7 bootstrap/runtime checks and 16 pilot-integrity checks.
The latter reject changed settings/source/seed clocks, invalid finite values,
loss/group-mass inconsistencies, misleading summary scope and substituted source
artifacts. These are synthetic mutations of copied pilot data, not edits to the
published results. The independent test review is retained alongside the suite.

```bash
python -m pytest -q -p no:cacheprovider
```

The actual Windows suite used PYTHONPATH=../demo/vendor and a separate temporary
directory. A first targeted run encountered temporary-directory ACL restrictions
before test execution; the permitted rerun and final suite completed as reported.

## Bootstrap reporting

The team retains the existing nested paired bootstrap and limits conclusions to
the tested setup; see ../../docs/BOOTSTRAP_DECISION.md. Reporting now exposes the
method, RNG seed, resample count, actual interval level and scope limitations.
The numerical resampling algorithm is unchanged. Nonconstant synthetic 3×100
arrays test exact equality to the prior algorithm, including the 1,000-replicate
chunk boundary, both contrast directions and nondefault 90% interval labels.
Synthetic fixtures are not experimental policy outcomes.

## Native multiprocessing

The four original Windows pipeline-smoke models from integration_20261129 were
evaluated on clean and burst25_L8, using only pilot IDs 5000000/5000001. Each
invocation uses 4 policies × 2 conditions × 2 IDs = 16 episodes. One worker and
two spawned workers are compared by complete episode keys, independently of CSV
row order. A subsequent completed resume must leave parallel CSV bytes unchanged.
The final held-out set and missing 100k-pilot models are not used.

Reproduce in new output files from the checkout root:

```bash
python -m tools.run_native --vendor ../demo/vendor evaluate.py --checkpoints validation/integration_20261129/smoke_checkpoints --conditions clean burst25_L8 --n_seeds 2 --allow-smoke --seed-scope pilot --workers 1 --out results/new_parallel_check/serial.csv
python -m tools.run_native --vendor ../demo/vendor evaluate.py --checkpoints validation/integration_20261129/smoke_checkpoints --conditions clean burst25_L8 --n_seeds 2 --allow-smoke --seed-scope pilot --workers 2 --out results/new_parallel_check/parallel.csv
```

Omit --vendor for an installed package. Repeat the second invocation to verify
completed resume. These checks verify Windows native execution; the local host
has no registered WSL distribution. Non-Windows import selection is unit-tested,
while Linux execution of the uploaded pilot is reported by its configs and was
not independently repeated here. No cross-platform equivalence is claimed.

## Published pilot

The machine-readable audit checks the 16 tracked pilot files, common settings,
recorded/current source identities, decision/update clocks and aggregated
telemetry. It identifies missing artifacts explicitly. Sampler allocation on
each method's own buffer is descriptive; it is not a paired learning comparison.
The 100k pilot beta schedule is not the first 100k steps of the 300k study schedule.
No final held-out performance or confidence interval is inferred here.

```bash
python -m scripts.audit_pilot --output validation/team_followup_20261130/pilot_audit.json
python -m scripts.plot_pilot --output validation/team_followup_20261130/pilot_telemetry.png
```

All 16 published artifacts passed the audit. Eleven declared source files match
both the current checkout and the recorded training revision 29bbe9a. Comparing
text to Git uses canonical LF, with exact working-byte and LF hashes both stored;
this does not substitute text hashes for checkpoint or binary asset verification.
The Windows scenario cfg reference differs from the recorded Linux cfg hash only
in CRLF/LF line endings; the raw asset checks in evaluation remain unchanged.

| Sampler | Update-weighted buffer tag share | Observed draw share | Expected draw share |
|---|---:|---:|---:|
| Uniform | 0.269032 | 0.268924 | 0.269032 |
| PER | 0.270293 | 0.288184 | 0.288311 |
| Mixture | 0.270556 | 0.278955 | 0.278527 |
| Grouped | 0.270230 | 0.270166 | 0.270230 |

These are reconstructed from the 100 reported rows per method, weighting the
96 post-warm-up windows by their optimizer-update increments (23,751 updates
total). Common batch size makes this also draw-weighted. Each method collected
its own buffer; this is not a matched comparison on identical experience.
The audit checks aggregate consistency, not unavailable raw batch records.

![Actual single-seed pilot telemetry](pilot_telemetry.png)

The left panel is the already-reported rolling training hit rate under epsilon-
greedy exploration, not the final greedy-policy evaluation. No additional
smoothing, error bars or policy confidence intervals were introduced.
