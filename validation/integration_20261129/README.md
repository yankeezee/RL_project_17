# Executed integration acceptance — 29 November 2026

These artifacts document pipeline correctness, not comparative policy quality.
The base revision was main 90568060e8572afcdfd275bd1817f89dc6545dab.
Runs were performed on the integration working tree: configs truthfully retain
that base revision, dirty=true and fingerprints of the actual executed sources.
UTF-8 source hashes use canonical LF; checkpoint, config and data hashes use bytes.

| Executed check | Recorded outcome |
|---|---|
| tests/ suite | 155 passed, 0 failures/errors/skips, 19.173 seconds |
| Native uniform, PER, mixture, grouped | Each: 64 decisions, 15 optimizer updates, finite weights |
| Per-update diagnostics | 15 batches per method; actual weighted Huber and group contributions checked |
| Frozen replay | All four distributions checked on each common source |
| Native evaluation | 4 policies × 2 pilot IDs = 8 unique episodes |
| Resume | 1→2 adds missing rows; repeated 2→2 leaves CSV bytes unchanged |
| Checkpoint scope | Smoke checkpoints rejected by default formal evaluator |
| Original test_evaluation.py | PASS on actual engine, including deterministic seed and 75-decision timeout |
| Provenance-only revision | Repeated fixed-seed runs produced identical checkpoint bytes for all four methods |

See acceptance.json, pytest.txt/xml, native_smoke.json, native_smoke_stdout.txt
and existing_evaluation.txt. The earlier audit also ran the unchanged full
environment script (80+150 episodes); that is not claimed as another integration
rerun. The integration does not modify env/, scenario settings or legacy CSVs.

## What is retained

- smoke_checkpoints/: four final state_dict files and their original configs.
  All are marked pipeline_smoke; they are not trained study policies.
- diagnostics/: original batch/per-draw logs and metadata for each method.
- pilot_eval.csv and its original manifest: actual pilot IDs 5000000/5000001,
  evaluated on burst25_L8. Final held-out IDs were not used.
- frozen_grouped/: the grouped run's exported source, metadata and all four
  distributions computed on that same source. Other native runs' frozen checks
  are recorded in native_smoke.json, but their source files are not published here.
- figures/: four diagnostic figures and a common frozen-distribution figure.
  These have explicit PIPELINE SMOKE labels. Fifteen updates are not enough to
  infer learning effects or compare policy performance.
- adapter_benchmark.json: synthetic operation costs, independently of the engine.

## Reproduce from the repository root

Use a compatible Python environment; requirements-tested.txt records actual
package versions (CPU, Python 3.13.11). No GPU validation was performed.

```bash
python -m pytest -q
python -m tools.run_native test_evaluation.py
python -m scripts.native_integration_smoke --output runs/new_pipeline_smoke
python -m scripts.plot_diagnostics --logs validation/integration_20261129/diagnostics --frozen-analysis validation/integration_20261129/frozen_grouped/analysis --window 1 --output results/smoke_figures
python -m scripts.benchmark_team_replay --output results/adapter_benchmark.json
```

For a local ViZDoom install, add `--vendor path/to/vendor` before the script
argument to tools.run_native, or before `--output` in native_integration_smoke.
Each new smoke run requires a new output directory. The actual local commands
used `--vendor ../demo/vendor`, and pytest disabled the cache provider with a
separate temporary directory. Tests using fake metadata are unit fixtures;
they are separate from the native checks above.

The smoke overrides warm-up=8, batch=8, capacity=128, target-sync=2 and
curve-reference episodes=2, consistently across methods. Main defaults remain
unchanged. The saved evaluation manifest is historical evidence, not permission
to append unrelated runs. Reproduction must use a new output CSV.

## Operation-cost measurement and limits

At capacity 50,000, observation dimension 49 and batch 64, after 20 warm-up
batches and over 100 measured batches, grouped sampling median was 0.717 ms
and priority refresh median 1.191 ms on this CPU. The buffer's NumPy arrays
used 27,292,896 bytes, excluding Python overhead, temporary batches and RSS.
Identical shared update traces gave identical final priorities across methods.
This is a synthetic adapter microbenchmark, not a training speed or efficacy claim.

No full 24-policy grid, final held-out comparison or primary confidence interval
is supplied. Multiprocessing evaluation and GPU execution need target-host
validation. The team must resolve the shared-case uncertainty estimand before
confirmatory runs; the existing nested bootstrap algorithm was not changed.
