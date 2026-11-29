"""Paired frozen-policy evaluation with unique episode keys and verified resume.

No metrics or bootstrap rules are changed. Resumption appends only missing
requested seed IDs and requires matching checkpoint/environment provenance.
"""
import argparse
from contextlib import nullcontext
import csv
import json
from multiprocessing import get_context
from pathlib import Path
import re
import time

import numpy as np

from env import PredictPositionEnv, eval_seeds, make_outage, pilot_seeds
from evaluation_data import FIELDS, cell_key, episode_key, read_episode_csv, validate_rows
from provenance import asset_fingerprints, environment_fingerprints, file_sha256, source_sha256

TEST_CONDITIONS = ["clean", "indep25", "burst25_L4", "burst25_L8"]
CHECKPOINT_RE = re.compile(r"^ddqn_(?P<sampler>[a-z]+)_(?P<regime>.+)_seed(?P<seed>\d+)\.pt$")


def parse_checkpoint(path):
    match = CHECKPOINT_RE.match(Path(path).name)
    if match is None:
        raise ValueError(f"unexpected checkpoint name: {Path(path).name}")
    return match["sampler"], match["regime"], int(match["seed"])


def policy_key(spec):
    return json.dumps([spec["method"], spec["train_regime"], int(spec["train_seed"])],
                      separators=(",", ":"))


def find_checkpoints(paths, *, allow_smoke=False, allow_unverified=False):
    found, identities = [], set()
    for path in map(Path, paths):
        files = sorted(path.glob("ddqn_*_seed*.pt")) if path.is_dir() else [path]
        if not files:
            raise ValueError(f"No checkpoints found: {path}")
        for file in files:
            if not file.is_file():
                raise ValueError(f"Checkpoint does not exist: {file}")
            sampler, regime, seed = parse_checkpoint(file)
            if sampler not in ("uniform", "per", "mixture", "grouped"):
                raise ValueError(f"Unknown checkpoint sampler: {sampler}")
            config_file = file.with_name(file.stem + "_config.json")
            digest = file_sha256(file)
            verified, kind, config_digest = False, "unverified_legacy", None
            if config_file.exists():
                config = json.loads(config_file.read_text(encoding="utf-8"))
                if config.get("checkpoint_sha256") != digest:
                    raise ValueError(f"Checkpoint hash disagrees with training config: {file.name}")
                if config.get("status") != "complete":
                    raise ValueError(f"Training did not complete: {file.name}")
                if (config.get("sampler"), config.get("condition"), config.get("seed")) != (sampler, regime, seed):
                    raise ValueError(f"Checkpoint filename/config identity mismatch: {file.name}")
                kind = config.get("experiment_kind")
                if kind not in ("training", "pilot", "pipeline_smoke"):
                    raise ValueError(f"Unknown training provenance: {file.name}")
                if kind != "training" and not allow_smoke:
                    raise ValueError("Pilot/smoke checkpoints require explicit --allow-smoke")
                expected = environment_fingerprints()
                code = config.get("source_sha256", {})
                if any(code.get(name) != digest for name, digest in expected.items()):
                    raise ValueError(f"Training environment/network differs from evaluation: {file.name}")
                if config.get("assets_sha256") != asset_fingerprints():
                    raise ValueError(f"Training assets differ from evaluation: {file.name}")
                verified, config_digest = True, file_sha256(config_file)
            elif not allow_unverified:
                raise ValueError(f"Missing training config for {file.name}; "
                                 "use --allow-unverified-checkpoints only for labelled legacy diagnostics")
            spec = {"kind": "checkpoint", "path": str(file.resolve()), "method": sampler,
                    "train_regime": regime, "train_seed": seed,
                    "checkpoint_sha256": digest, "config_sha256": config_digest,
                    "verified_training_manifest": verified, "experiment_kind": kind}
            identity = policy_key(spec)
            if identity in identities:
                raise ValueError(f"Duplicate policy identity: {identity}")
            identities.add(identity)
            found.append(spec)
    return found


def build_policy(spec):
    if spec["kind"] == "agent":
        from agents import make_agent
        return make_agent(spec["method"]).act
    import torch
    from networks import DEVICE, mlp, as_tensor
    from env.doom_env import N_ACTIONS, OBS_SIZE
    if file_sha256(spec["path"]) != spec["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed after evaluation was planned")
    torch.set_num_threads(1)
    q_net = mlp(OBS_SIZE, N_ACTIONS)
    q_net.load_state_dict(torch.load(spec["path"], map_location=DEVICE, weights_only=True))
    q_net.eval()

    @torch.no_grad()
    def act(obs):
        return int(q_net(as_tensor(obs).unsqueeze(0)).argmax(dim=1).item())
    return act


def run_episode(env, act, seed):
    obs = env.reset(seed=seed)
    done, total, fire_actions = False, 0.0, 0
    while not done:
        action = act(obs)
        fire_actions += action == 3
        obs, reward, done, info = env.step(action)
        total += reward
    outcome = "hit" if info["hit"] else ("timeout" if info["timeout"] else "miss")
    return {"return": round(total, 6), "hit": int(info["hit"]), "outcome": outcome,
            "length": info["t"], "missing_fraction": round(info["missing_fraction"], 6),
            "fire_actions": fire_actions}


def evaluate_cell(job):
    spec, condition, seeds = job
    act = build_policy(spec)
    env = PredictPositionEnv(outage=make_outage(condition))
    rows = []
    try:
        for seed in seeds:
            # Reference agents must also reproduce across partial resumes.
            # Environment/channel streams are independent of this policy RNG.
            if spec["kind"] == "agent":
                np.random.seed(seed)
            row = {"method": spec["method"], "train_regime": spec["train_regime"],
                   "train_seed": spec["train_seed"], "condition": condition, "eval_seed": seed}
            row.update(run_episode(env, act, seed))
            rows.append(row)
    finally:
        env.close()
    return rows


def requested_ids(seeds):
    if isinstance(seeds, (bool, np.bool_)):
        raise ValueError("Requested seed count must not be a boolean")
    ids = eval_seeds(seeds) if isinstance(seeds, int) else list(seeds)
    if not ids or len(ids) != len(set(ids)) or any(isinstance(s, (bool, np.bool_)) or
                                                not isinstance(s, (int, np.integer)) for s in ids):
        raise ValueError("Requested seed IDs must be a nonempty unique integer set")
    return [int(s) for s in ids]


def completed_cells(path, n_seeds):
    seeds = set(requested_ids(n_seeds))
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return set()
    cells = {}
    for row in read_episode_csv(path):
        if row["eval_seed"] not in seeds:
            raise ValueError("Existing CSV contains seed IDs outside the requested set")
        cells.setdefault(cell_key(row), set()).add(row["eval_seed"])
    return {key for key, observed in cells.items() if observed == seeds}


def evaluation_fingerprint():
    code = environment_fingerprints()
    root = Path(__file__).resolve().parent
    code.update({name: source_sha256(root / name) for name in ("evaluate.py", "evaluation_data.py", "provenance.py")})
    import vizdoom as vzd
    return {"code_sha256": code, "source_fingerprint_kind": "sha256-utf8-lf",
            "assets_sha256": asset_fingerprints(),
            "vizdoom": vzd.__version__, "reference_action_rng": "reseed global NumPy per episode ID"}


def manifest_path(path):
    return Path(str(path) + ".manifest.json")


def write_manifest(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def prepare_resume(path, specs, conditions, seeds):
    """Validate before I/O mutations; extend only compatible known datasets."""
    path, seeds = Path(path), requested_ids(seeds)
    if not conditions or len(conditions) != len(set(conditions)) or any(c not in TEST_CONDITIONS for c in conditions):
        raise ValueError("Evaluation conditions must be unique known names")
    existing = read_episode_csv(path) if path.exists() and path.stat().st_size else []
    provenance = evaluation_fingerprint()
    metadata_path = manifest_path(path)
    current_policies = {}
    for spec in specs:
        key = policy_key(spec)
        if key in current_policies:
            raise ValueError("Duplicate policy identity")
        current_policies[key] = {k: v for k, v in spec.items() if k != "path"}
    if not current_policies:
        raise ValueError("No policies requested")
    old = None
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old.get("schema_version") != 1 or old.get("provenance") != provenance:
            raise ValueError("Evaluation code/environment/assets changed; use a new output file")
        if not set(old["requested_seed_ids"]).issubset(seeds):
            raise ValueError("Shrinking a resumed seed grid requires a new output file")
        for key, policy in current_policies.items():
            if key in old["policies"] and old["policies"][key] != policy:
                raise ValueError("Checkpoint/config provenance changed; use a new output file")
        for row in existing:
            key = json.dumps(list(cell_key(row)[:3]), separators=(",", ":"))
            if key not in old["policies"] or row["condition"] not in old["conditions"] or row["eval_seed"] not in old["requested_seed_ids"]:
                raise ValueError("CSV contains observations outside its provenance manifest")
        if old.get("status") == "complete" and old.get("csv_sha256") != file_sha256(path):
            raise ValueError("Completed evaluation CSV changed after validation")
    elif existing:
        raise ValueError("Nonempty legacy CSV has no provenance manifest; use a new output file")

    seen = {episode_key(row) for row in existing}
    jobs = []
    for spec in specs:
        for condition in conditions:
            missing = [seed for seed in seeds if
                       (spec["method"], spec["train_regime"], int(spec["train_seed"]), condition, seed) not in seen]
            if missing:
                jobs.append((spec, condition, missing))
    manifest = {
        "schema_version": 1, "status": "running", "provenance": provenance,
        "requested_seed_ids": seeds,
        "conditions": sorted(set(conditions) | set(old["conditions"] if old else [])),
        "policies": {**(old["policies"] if old else {}), **current_policies},
        "csv_schema": FIELDS,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    write_manifest(metadata_path, manifest)
    return existing, jobs, manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--agents", nargs="*", default=[])
    parser.add_argument("--conditions", nargs="+", default=TEST_CONDITIONS, choices=TEST_CONDITIONS)
    parser.add_argument("--n_seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, default=Path("results/eval.csv"))
    parser.add_argument("--allow-smoke", action="store_true", help="Explicit pipeline verification with nonstudy checkpoints")
    parser.add_argument("--allow-unverified-checkpoints", action="store_true", help="Explicit legacy diagnostics only")
    parser.add_argument("--seed-scope", choices=["held-out", "pilot"], default="held-out",
                        help="Use pilot IDs for plumbing verification, preserving the final held-out set")
    args = parser.parse_args()
    if not 1 <= args.n_seeds <= 100 or args.workers < 1:
        parser.error("Require 1..100 held-out IDs and positive workers")
    if args.allow_smoke or args.allow_unverified_checkpoints:
        print("DIAGNOSTIC EVALUATION: nonstudy/legacy policies explicitly allowed; not the primary comparison", flush=True)
    if args.seed_scope == "pilot" and not args.allow_smoke:
        parser.error("Pilot evaluation requires explicit --allow-smoke")
    specs = find_checkpoints(args.checkpoints, allow_smoke=args.allow_smoke,
                             allow_unverified=args.allow_unverified_checkpoints)
    root = Path(__file__).resolve().parent
    specs += [{"kind": "agent", "method": name, "train_regime": "-", "train_seed": -1,
               "experiment_kind": "reference", "agent_source_sha256": file_sha256(root / "agents.py")}
              for name in args.agents]
    if not specs:
        parser.error("Give --checkpoints and/or --agents")
    seeds = eval_seeds(args.n_seeds) if args.seed_scope == "held-out" else pilot_seeds(args.n_seeds)
    existing, jobs, manifest = prepare_resume(args.out, specs, args.conditions, seeds)
    manifest["seed_scope"] = args.seed_scope
    print(f"{len(specs)} policies; {len(jobs)} cells with missing episode IDs", flush=True)
    started = time.perf_counter()
    new_file = not args.out.exists() or args.out.stat().st_size == 0
    pool_context = get_context("spawn").Pool(args.workers) if args.workers > 1 else nullcontext(None)
    with args.out.open("a", encoding="utf-8", newline="") as stream, pool_context as pool:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        results = pool.imap_unordered(evaluate_cell, jobs) if pool is not None else map(evaluate_cell, jobs)
        for index, new_rows in enumerate(results, 1):
            checked = validate_rows(existing + new_rows)
            writer.writerows(new_rows)
            stream.flush()
            existing = checked
            row = new_rows[0]
            print(f"[{index}/{len(jobs)}] {row['method']} {row['condition']} "
                  f"+{len(new_rows)} unique episodes | {time.perf_counter()-started:.1f}s", flush=True)
    # A later invocation may extend the grid, but cannot reuse changed policies.
    manifest.update(status="complete", csv_sha256=file_sha256(args.out), rows=len(existing))
    write_manifest(manifest_path(args.out), manifest)
    print(f"Results: {args.out}", flush=True)


if __name__ == "__main__":
    main()
