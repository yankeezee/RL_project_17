"""Build the Kaggle notebook that evaluates the 24 main-grid policies on the held-out seeds.

Usage: python build_eval.py <out_dir>
Writes <out_dir>/heldout_eval.ipynb and <out_dir>/kernel-metadata.json. The six
main-grid notebooks are attached as kernel sources, so their outputs (checkpoints,
configs, manifests) are mounted read-only under /kaggle/input.
"""
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
REGIMES, SEEDS = ("clean", "burst25_L4"), (0, 1, 2)
SOURCES = [f"lonzhu/rl17-main-{r.lower().replace('_', '-')}-seed{k}" for r in REGIMES for k in SEEDS]
slug = "rl17-heldout-eval"

INTRO = """# Held-out evaluation of the 24 main-grid policies

**Run this notebook once.** The held-out seeds (9,000,000 + k) are the final
test set. Do not change the learner, the runs or the analysis after seeing these
results, and do not rerun with different settings to get a different answer.

- Policies: the 24 final checkpoints (uniform, PER, mixture, grouped × trained on
  clean / burst25_L4 × train seeds 0, 1, 2), read from the six main-grid
  notebooks (`kaggle/main/`). Each checkpoint hash is checked against its
  training config and its notebook manifest before evaluation.
- Test conditions (proposal): clean, indep25, burst25_L4, burst25_L8.
- 100 shared held-out seeds per condition (9,000,000 ... 9,000,099), the same
  seeds for every policy, so methods are paired by training seed and test seed.
- Reference: the random agent on the same seeds (a floor; not part of any comparison).
- Total: 25 policies × 4 conditions × 100 seeds = 10,000 episodes, greedy actions.
- Primary comparison (pre-registered): grouped minus PER hit rate, trained on
  burst25_L4, tested on burst25_L8, with the three seed-level differences and the
  hierarchical paired bootstrap interval (`paired_stats.py`). Also all planned
  pairs (grouped vs PER / mixture / uniform, mixture vs PER) for hit rate,
  return, misses and timeouts. All results are reported, including null ones.
- Must run on Linux (Kaggle): `evaluate.py` checks the scenario asset hashes,
  which match the training platform only.

Code revision `680a144` (the one used for training). Output:
`/kaggle/working/heldout/`."""

CONFIG = f"""import os, sys, time, json, csv, hashlib, shutil, subprocess
from pathlib import Path

REPO = "https://github.com/yankeezee/RL_project_17.git"
BRANCH = "grouped_replay_integration_implementation"
COMMIT = "680a144"
WORK = Path("/kaggle/working")
SRC = WORK / "RL_project_17"
INPUT = Path("/kaggle/input")       # the six main-grid notebook outputs
OUT = WORK / "heldout"
REGIMES = {REGIMES!r}
TRAIN_SEEDS = {SEEDS!r}
SAMPLERS = ("uniform", "per", "mixture", "grouped")
CONDITIONS = ("clean", "indep25", "burst25_L4", "burst25_L8")
REFERENCE_AGENTS = ("random",)
N_SEEDS = 100
WORKERS = 4
LEARNER = {{"lr": 2.5e-4, "target_sync_every": 250}}
STEPS = 300_000
SMOKE = False                       # local pipeline test only: pilot seeds, smoke checkpoints"""

SETUP = """if not SRC.exists():
    subprocess.run(["git", "clone", "--branch", BRANCH, REPO, str(SRC)], check=True)
subprocess.run(["git", "-C", str(SRC), "checkout", "--detach", COMMIT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vizdoom==1.3.3"], check=True)
check = (
    "from env import PredictPositionEnv, make_outage, eval_seeds\\n"
    "assert eval_seeds(2) == [9_000_000, 9_000_001], eval_seeds(2)\\n"
    "env = PredictPositionEnv(outage=make_outage('burst25_L8'))\\n"
    "env.reset(seed=5_000_000); done = False\\n"   # a pilot seed: the held-out set is not touched here
    "while not done: _, _, done, info = env.step(0)\\n"
    "assert info['t'] == 75 and info['timeout'], info\\n"
    "print('engine OK', info)\\n"
)
subprocess.run([sys.executable, "-c", check], cwd=SRC, check=True)
print("CPUs:", os.cpu_count())"""

INPUTS = """def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


manifests = sorted(INPUT.rglob("main_*_manifest.json"))
study_dirs, seen, inputs = [], set(), {}
for path in manifests:
    m = json.loads(path.read_text())
    key = (m["regime"], m["train_seed"])
    assert key not in seen, f"two manifests for {key}"
    seen.add(key)
    assert m["learner"] == LEARNER and m["steps"] == STEPS, path
    assert len(m["runs"]) == len(SAMPLERS), path
    for label, run in m["runs"].items():
        assert label == f"ddqn_{run['sampler']}_{m['regime']}_seed{m['train_seed']}", label
        assert run["status"] == "complete" and run["training_steps"] == STEPS, label
        assert run["learning_rate"] == LEARNER["lr"], label
        assert run["target_sync_every"] == LEARNER["target_sync_every"], label
        if not SMOKE:
            assert run["experiment_kind"] == "training", label
            assert run["git_commit"].startswith(COMMIT) and run["git_worktree_dirty"] is False, label
        ckpt = path.parent / f"{label}.pt"
        assert sha256(ckpt) == run["checkpoint_sha256"], f"checkpoint differs from manifest: {ckpt}"
    study_dirs.append(str(path.parent))
    inputs[path.name] = {"path": str(path), "sha256": sha256(path)}
    print(f"{m['regime']:11} seed {m['train_seed']}: 4 checkpoints verified ({path.parent})")
expected = {(r, k) for r in REGIMES for k in TRAIN_SEEDS}
if not SMOKE:
    assert seen == expected, f"missing main-grid outputs: {sorted(expected - seen)}"
print(len(study_dirs) * len(SAMPLERS), "policies ready")"""

EVALUATE = """OUT.mkdir(parents=True, exist_ok=True)
scope = "pilot" if SMOKE else "held-out"
results = OUT / f"eval_{scope.replace('-', '')}.csv"
cmd = [sys.executable, "evaluate.py", "--checkpoints", *study_dirs, "--agents", *REFERENCE_AGENTS,
       "--conditions", *CONDITIONS, "--n_seeds", str(N_SEEDS), "--workers", str(WORKERS),
       "--seed-scope", scope, "--out", str(results)]
if SMOKE:
    cmd.append("--allow-smoke")
print(" ".join(cmd[1:]))
start = time.time()
with open(OUT / "evaluate_log.txt", "w") as log:
    proc = subprocess.run(cmd, cwd=SRC, stdout=log, stderr=subprocess.STDOUT)
text = (OUT / "evaluate_log.txt").read_text()
print(text[-2000:])
proc.check_returncode()
eval_minutes = (time.time() - start) / 60
print(f"evaluation finished in {eval_minutes:.1f} min")"""

VERIFY = """sys.path.insert(0, str(SRC))
from evaluation_data import read_episode_csv, validate_rows
from env import eval_seeds, pilot_seeds

rows = validate_rows(read_episode_csv(results))
manifest = json.loads(Path(str(results) + ".manifest.json").read_text())
assert manifest["status"] == "complete" and manifest["csv_sha256"] == sha256(results)
assert manifest["seed_scope"] == scope
seeds = set(eval_seeds(N_SEEDS) if not SMOKE else pilot_seeds(N_SEEDS))
policies = {(r["method"], r["train_regime"], int(r["train_seed"])) for r in rows}
assert len(policies) == len(study_dirs) * len(SAMPLERS) + len(REFERENCE_AGENTS), policies
for p in policies:
    for c in CONDITIONS:
        got = {int(r["eval_seed"]) for r in rows
               if (r["method"], r["train_regime"], int(r["train_seed"])) == p and r["condition"] == c}
        assert got == seeds, (p, c, len(got))
assert len(rows) == len(policies) * len(CONDITIONS) * N_SEEDS
print(f"{len(rows)} episodes: {len(policies)} policies x {len(CONDITIONS)} conditions x {N_SEEDS} seeds, all unique")"""

STATS = """# Pre-registered analysis (paired_stats.py, bootstrap seed fixed in the code).
partial = ["--allow-partial"] if SMOKE else []
reports = {
    "primary_hit": [],
    "summary": ["--summary"],
    **{f"all_{m}": ["--all", "--metric", m] for m in ("hit", "return", "miss", "timeout")},
}
for name, extra in reports.items():
    proc = subprocess.run([sys.executable, "paired_stats.py", str(results), *extra, *partial],
                          cwd=SRC, capture_output=True, text=True)
    (OUT / f"stats_{name}.txt").write_text(proc.stdout + proc.stderr)
    proc.check_returncode()
    if name in ("primary_hit", "summary"):
        print(f"===== {name} =====")
        print(proc.stdout)
print("all reports written to", OUT)"""

MANIFEST = """run = {
    "seed_scope": scope, "n_seeds": N_SEEDS, "conditions": CONDITIONS,
    "reference_agents": REFERENCE_AGENTS, "commit": COMMIT, "learner": LEARNER, "steps": STEPS,
    "main_grid_manifests": inputs, "results_csv": results.name, "results_sha256": sha256(results),
    "episodes": len(rows), "evaluation_minutes": eval_minutes, "kaggle_cpus": os.cpu_count(),
    "python": sys.version.split()[0], "smoke": SMOKE,
    "stats_reports": {p.name: sha256(p) for p in sorted(OUT.glob("stats_*.txt"))},
}
(OUT / "heldout_eval_run.json").write_text(json.dumps(run, indent=2))
print("wrote", OUT / "heldout_eval_run.json")"""

CLEANUP = """shutil.rmtree(SRC, ignore_errors=True)   # the code is public at COMMIT
total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
print(f"output: {OUT} ({total / 1e6:.1f} MB); download with `kaggle kernels output`")"""


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {"cells": [cell("markdown", INTRO)] + [cell("code", s) for s in
                (CONFIG, SETUP, INPUTS, EVALUATE, VERIFY, STATS, MANIFEST, CLEANUP)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "heldout_eval.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": f"lonzhu/{slug}", "title": slug, "code_file": "heldout_eval.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [], "competition_sources": [],
        "kernel_sources": SOURCES}
(out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("wrote", out_dir, slug)
