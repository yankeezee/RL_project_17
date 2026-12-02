"""Build one Kaggle notebook of the 24-run main grid: one (regime, train seed), four samplers.

Usage: python build_main.py <out_dir> <regime> <seed>
Writes <out_dir>/main.ipynb and <out_dir>/kernel-metadata.json.
"""
import json
import sys
from pathlib import Path

out_dir, regime, seed = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
assert regime in ("clean", "burst25_L4") and seed in (0, 1, 2)
LEARNER = {"lr": 2.5e-4, "target_sync_every": 250}
slug = f"rl17-main-{regime.lower().replace('_', '-')}-seed{seed}"

INTRO = f"""# Main grid: {regime}, train seed {seed} (4 of the 24 final runs)

**Do not run before the team has confirmed the learner** (`docs/BUDGET_DECISION.md`).

- Runs: uniform, PER, mixture and grouped, trained under `{regime}` with train
  seed {seed} (episode seeds {1_000_000 + 100_000 * seed:,} + episode), 300,000
  decisions each, in parallel, one thread each. Label `training`.
- Learner: the proposal learner except learning rate 2.5e-4 and a target copy
  every 250 optimizer steps, selected by the pre-registered learner sensitivity
  analysis (`docs/BUDGET_DECISION.md`). The settings are passed to
  `train.train()` as arguments and recorded in each run config; no source change.
- `train.py` also writes its learning curve and a final greedy score on the 100
  curve-reference seeds. That score is **not** the held-out result.
- Held-out evaluation (`evaluate.py`, 9,000,000 + k) is a separate, later
  notebook on Kaggle (Linux), because the scenario asset hash differs on Windows.
- The full per-update replay log is kept and compressed with gzip after
  training (lossless). Decompress with `gunzip` before `scripts/plot_diagnostics.py`.

Code revision `680a144`. Output: `/kaggle/working/study/` and a manifest JSON."""

CONFIG = f"""import os, sys, time, json, csv, gzip, hashlib, shutil, subprocess
from pathlib import Path

REPO = "https://github.com/yankeezee/RL_project_17.git"
BRANCH = "grouped_replay_integration_implementation"
COMMIT = "680a144"
WORK = Path("/kaggle/working")
SRC = WORK / "RL_project_17"
OUT = WORK / "study"
REGIME = {regime!r}
SEED = {seed}
SAMPLERS = ("uniform", "per", "mixture", "grouped")
STEPS = 300_000
EVAL_EPISODES = 100            # train.py default: curve-reference seeds, not held-out
KIND = "training"
LEARNER = {LEARNER!r}
SMOKE = False                  # local pipeline test only"""

SETUP = """if not SRC.exists():
    subprocess.run(["git", "clone", "--branch", BRANCH, REPO, str(SRC)], check=True)
subprocess.run(["git", "-C", str(SRC), "checkout", "--detach", COMMIT], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vizdoom==1.3.3"], check=True)
check = (
    "from env import PredictPositionEnv, make_outage, pilot_seeds, train_episode_seed\\n"
    f"assert train_episode_seed({SEED}, 0) == {1_000_000 + 100_000 * SEED}\\n"
    f"env = PredictPositionEnv(outage=make_outage({REGIME!r}))\\n"
    "env.reset(seed=pilot_seeds(1)[0]); done = False\\n"
    "while not done: _, _, done, info = env.step(0)\\n"
    "assert info['t'] == 75 and info['timeout'], info\\n"
    "print('engine OK', info)\\n"
)
subprocess.run([sys.executable, "-c", check], cwd=SRC, check=True)
print("CPUs:", os.cpu_count())
assert os.cpu_count() >= len(SAMPLERS), "expected one CPU per run\""""

RUN = """def name(sampler):
    return f"ddqn_{sampler}_{REGIME}_seed{SEED}"


def launch(sampler):
    label = name(sampler)
    if (OUT / f"{label}_summary.csv").exists():
        print(label, "already complete, skipped")
        return None
    if (OUT / f"{label}_config.json").exists():
        raise FileExistsError(f"{label} is incomplete in {OUT}; move its files away to restart it")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    kwargs = ", ".join(f"{k}={v!r}" for k, v in LEARNER.items())
    call = (f"from train import train; train(seed={SEED}, sampler={sampler!r}, "
            f"condition={REGIME!r}, total_steps={STEPS}, eval_episodes={EVAL_EPISODES}, "
            f"experiment_kind={KIND!r}, output_dir={str(OUT)!r}, {kwargs})")
    log = open(OUT / f"stdout_{label}.txt", "w")
    return subprocess.Popen([sys.executable, "-c", call], cwd=SRC, env=env,
                            stdout=log, stderr=subprocess.STDOUT)


OUT.mkdir(parents=True, exist_ok=True)
start = time.time()
procs = {name(s): launch(s) for s in SAMPLERS}
procs = {k: p for k, p in procs.items() if p is not None}
while any(p.poll() is None for p in procs.values()):
    time.sleep(300)
    for label in procs:
        lines = (OUT / f"stdout_{label}.txt").read_text().strip().splitlines()
        print(f"[{(time.time() - start) / 60:5.1f} min] {label}: {lines[-1] if lines else '(starting)'}",
              flush=True)
for label, p in procs.items():
    if p.returncode != 0:
        print((OUT / f"stdout_{label}.txt").read_text()[-3000:])
        raise RuntimeError(f"run {label} failed with code {p.returncode}")
print(f"training finished in {(time.time() - start) / 60:.1f} min")"""

VERIFY = """def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


configs = {}
for sampler in SAMPLERS:
    label = name(sampler)
    cfg = json.loads((OUT / f"{label}_config.json").read_text())
    assert cfg["status"] == "complete", (label, cfg["status"])
    assert cfg["experiment_kind"] == KIND and cfg["sampler"] == sampler, label
    assert cfg["condition"] == REGIME and cfg["seed"] == SEED and cfg["training_steps"] == STEPS, label
    assert cfg["learning_rate"] == LEARNER["lr"], label
    assert cfg["target_sync_every"] == LEARNER["target_sync_every"], label
    assert cfg["checkpoint_sha256"] == sha256(OUT / f"{label}.pt"), label
    if not SMOKE:
        assert cfg["git_commit"].startswith(COMMIT) and cfg["git_worktree_dirty"] is False, label
    log = OUT / "diagnostics" / f"{label}.batches.jsonl"
    if log.exists():   # not yet compressed: every optimizer step must have one line
        with open(log, "rb") as f:
            lines = sum(1 for _ in f)
        assert lines == cfg["optimizer_steps"], (label, lines, cfg["optimizer_steps"])
    configs[label] = cfg
print("all", len(configs), "runs complete and consistent")"""

COMPRESS = """# Lossless gzip of the per-update replay logs; the original is deleted only
# after the decompressed bytes are checked against its SHA-256.
record = OUT / "diagnostics" / "replay_logs_sha256.json"   # survives a rerun of this cell
replay_logs = json.loads(record.read_text()) if record.exists() else {}
for log in sorted((OUT / "diagnostics").glob("*.jsonl")):
    gz = log.with_name(log.name + ".gz")
    raw_hash, raw_size = sha256(log), log.stat().st_size
    with open(log, "rb") as src, gzip.open(gz, "wb", compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    h = hashlib.sha256()
    with gzip.open(gz, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    assert h.hexdigest() == raw_hash, log
    log.unlink()
    replay_logs[gz.name] = {"uncompressed_sha256": raw_hash, "uncompressed_bytes": raw_size,
                            "gzip_sha256": sha256(gz), "gzip_bytes": gz.stat().st_size}
    record.write_text(json.dumps(replay_logs, indent=2))
    print(f"{gz.name}: {raw_size / 1e6:.0f} MB -> {gz.stat().st_size / 1e6:.0f} MB")
for gz in sorted((OUT / "diagnostics").glob("*.jsonl.gz")):
    assert gz.name in replay_logs and replay_logs[gz.name]["gzip_sha256"] == sha256(gz), gz"""

MANIFEST = """runs = {}
for sampler in SAMPLERS:
    label = name(sampler)
    cfg = configs[label]
    with open(OUT / f"{label}_summary.csv", newline="") as f:
        summary = next(csv.DictReader(f))
    runs[label] = {
        "sampler": sampler, "regime": REGIME, "train_seed": SEED, "status": cfg["status"],
        "experiment_kind": cfg["experiment_kind"], "training_steps": cfg["training_steps"],
        "optimizer_steps": cfg["optimizer_steps"], "learning_rate": cfg["learning_rate"],
        "target_sync_every": cfg["target_sync_every"], "training_seconds": cfg["training_seconds"],
        "checkpoint_sha256": cfg["checkpoint_sha256"], "git_commit": cfg["git_commit"],
        "git_worktree_dirty": cfg["git_worktree_dirty"],
        "curve_reference_greedy_hit_rate_not_held_out": float(summary["greedy_hit_rate"]),
        "curve_reference_greedy_return_not_held_out": float(summary["greedy_return"]),
        "replay_log": replay_logs.get(f"{label}.batches.jsonl.gz"),
    }
    print(f"{label:34} {cfg['training_seconds'] / 60:5.1f} min | curve-reference greedy hit "
          f"{float(summary['greedy_hit_rate']):.2f} (not held-out)")

manifest = OUT / f"main_{REGIME}_seed{SEED}_manifest.json"
manifest.write_text(json.dumps(
    {"regime": REGIME, "train_seed": SEED, "learner": LEARNER, "steps": STEPS, "commit": COMMIT,
     "kaggle_cpus": os.cpu_count(), "python": sys.version.split()[0], "runs": runs}, indent=2))
print("wrote", manifest)"""

CLEANUP = """shutil.rmtree(SRC, ignore_errors=True)   # the code is public at COMMIT
total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
print(f"output: {OUT} ({total / 1e6:.0f} MB); download with `kaggle kernels output`")"""


def cell(kind, src):
    c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


nb = {"cells": [cell("markdown", INTRO)] + [cell("code", s) for s in
                (CONFIG, SETUP, RUN, VERIFY, COMPRESS, MANIFEST, CLEANUP)],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "main.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
meta = {"id": f"lonzhu/{slug}", "title": slug, "code_file": "main.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": []}
(out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
print("wrote", out_dir, slug)
