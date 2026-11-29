"""Shared Double DQN learner: uniform/PER/mixture/grouped; fixed study protocol."""
import argparse
from collections import deque
from contextlib import ExitStack
import csv
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from env import PredictPositionEnv, make_outage, train_episode_seed, CURVE_SEED_BASE
from networks import mlp, as_tensor, dqn_target
from outage_replay import beta_schedule
from outage_replay.buffer import METHODS
from outage_replay.diagnostics import ReplayLogger
from outage_replay.frozen import analyze_frozen
from provenance import asset_fingerprints, file_sha256, git_revision, git_worktree_dirty, source_fingerprints
from replay import ReplayBuffer


@torch.no_grad()
def evaluate_greedy(q_net, condition="clean", n_episodes=100, seed=CURVE_SEED_BASE):
    """Curve-reference seeds only; held-out evaluation is a separate program."""
    if n_episodes <= 0:
        raise ValueError("n_episodes must be positive")
    returns, hits = [], []
    previous_mode = q_net.training
    q_net.eval()
    try:
        with ExitStack() as resources:
            env = PredictPositionEnv(outage=make_outage(condition))
            resources.callback(env.close)
            for episode in range(n_episodes):
                obs = env.reset(seed=seed + episode)
                done, total = False, 0.0
                while not done:
                    action = int(q_net(as_tensor(obs).unsqueeze(0)).argmax(dim=1).item())
                    obs, reward, done, info = env.step(action)
                    total += reward
                returns.append(total)
                hits.append(info["hit"])
    finally:
        q_net.train(previous_mode)
    return float(np.mean(returns)), float(np.mean(hits))


def safe_mean(values):
    values = list(values)
    return float(np.mean(values)) if values else float("nan")


def train(seed=0, sampler="uniform", condition="clean", total_steps=300_000,
          gamma=0.99, lr=1e-4, batch_size=64, buffer_capacity=50_000,
          learning_starts=5_000, train_every=4, target_sync_every=1_000,
          log_every=1_000, output_dir="runs", eval_episodes=100,
          replay_sample_details=False, experiment_kind="training"):
    """Same learner and update schedule for all samplers; writes a unique run.

    Reduced parameters must be labelled pipeline_smoke or pilot when reporting
    results. Checkpoints store network weights; full training resume is not claimed.
    """
    if sampler not in METHODS:
        raise ValueError(f"Unknown sampler: {sampler}")
    if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in
           (total_steps, batch_size, buffer_capacity, learning_starts, train_every,
            target_sync_every, log_every, eval_episodes)):
        raise ValueError("schedule, size and evaluation counts must be positive integers")
    if not 0 <= gamma <= 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("invalid gamma or learning rate")
    if experiment_kind not in ("training", "pilot", "pipeline_smoke"):
        raise ValueError("unknown experiment_kind")
    train_episode_seed(seed, 0)  # Validate the reserved seed range before I/O or engine init.
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    run_name = f"ddqn_{sampler}_{condition}_seed{seed}"
    config_path = out / f"{run_name}_config.json"
    checkpoint = out / f"{run_name}.pt"
    log_path = out / f"{run_name}_logs.csv"
    summary_path = out / f"{run_name}_summary.csv"
    frozen_dir = out / f"{run_name}_frozen"
    for existing in (config_path, checkpoint, log_path, summary_path, frozen_dir):
        if existing.exists():
            raise FileExistsError(f"Run already exists; use a new output directory: {existing.name}")
    import vizdoom as vzd
    config = {
        "schema_version": 1, "experiment_kind": experiment_kind, "status": "running",
        "run_name": run_name, "seed": seed, "sampler": sampler, "condition": condition,
        "training_steps": total_steps, "gamma": gamma, "learning_rate": lr,
        "batch_size": batch_size, "buffer_capacity": buffer_capacity,
        "learning_starts": learning_starts, "train_every": train_every,
        "target_sync_every": target_sync_every, "log_every": log_every,
        "eval_episodes": eval_episodes, "curve_seed_base": CURVE_SEED_BASE,
        "evaluation_scope": "curve reference, same condition; not held-out",
        "architecture": [64, 64], "alpha": .6, "epsilon": 1e-6,
        "initial_raw_priority": 1.0 + 1e-6,
        "sampling": "with replacement", "duplicate_reduction": "max absolute TD",
        "weight_normalization": "whole current buffer", "loss_reduction": "batch mean",
        "rng_ownership": "caller Generator shared with exploration, as in existing learner",
        "git_commit": git_revision(), "git_worktree_dirty": git_worktree_dirty(),
        "source_fingerprint_kind": "sha256-utf8-lf", "source_sha256": source_fingerprints(),
        "assets_sha256": asset_fingerprints(),
        "software": {"python": sys.version, "numpy": np.__version__,
                     "torch": torch.__version__, "vizdoom": vzd.__version__,
                     "platform": platform.platform()},
    }
    with config_path.open("x", encoding="utf-8") as file:
        json.dump(config, file, indent=2, allow_nan=False)

    started = time.perf_counter()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    records = []
    episode_returns, episode_hits, episode_timeouts = (deque(maxlen=100) for _ in range(3))
    updates = deque(maxlen=250)
    optimizer_steps = 0
    try:
        with ExitStack() as resources:
            env = PredictPositionEnv(outage=make_outage(condition))
            resources.callback(env.close)
            q_net, target_net = mlp(env.obs_size, env.n_actions), mlp(env.obs_size, env.n_actions)
            target_net.load_state_dict(q_net.state_dict())
            target_net.eval()
            optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
            buffer = ReplayBuffer(buffer_capacity, env.obs_size, sampler=sampler)
            logger = resources.enter_context(ReplayLogger(
                out / "diagnostics", run_id=run_name, seed=seed, regime=condition,
                synthetic=False, sample_details=replay_sample_details,
                metadata={"experiment_kind": experiment_kind,
                          "config_file": config_path.name,
                          "source_sha256": config["source_sha256"],
                          "assets_sha256": config["assets_sha256"],
                          "ndarray_bytes_including_observations": buffer.metadata_bytes}))
            episode_index, episode_return = 0, 0.0
            obs = env.reset(seed=train_episode_seed(seed, episode_index))
            for step in range(1, total_steps + 1):
                epsilon = 1.0 - .95 * min(step / 100_000, 1.0)
                beta = beta_schedule(step, total_steps)
                if rng.random() < epsilon:
                    action = int(rng.integers(env.n_actions))
                else:
                    with torch.no_grad():
                        action = int(q_net(as_tensor(obs).unsqueeze(0)).argmax(dim=1).item())
                current_delivered = env.delivered
                next_obs, reward, done, info = env.step(action)
                outage = bool(not current_delivered or (not done and not info["delivered"]))
                buffer.push(obs, action, reward, next_obs, done, outage)
                episode_return += reward
                if done:
                    episode_returns.append(episode_return)
                    episode_hits.append(info["hit"])
                    episode_timeouts.append(info["timeout"])
                    episode_return = 0.0
                    episode_index += 1
                    obs = env.reset(seed=train_episode_seed(seed, episode_index))
                else:
                    obs = next_obs

                if step >= learning_starts and step % train_every == 0 and len(buffer) >= batch_size:
                    samples = buffer.sample(batch_size, rng, beta)
                    expected_share = buffer.group_probabilities()[1]
                    batch = {k: as_tensor(samples[k], torch.long if k == "actions" else torch.float32)
                             for k in ("obs", "actions", "rewards", "next_obs", "dones")}
                    weights = as_tensor(samples["weights"])
                    target = dqn_target(batch, q_net, target_net, gamma)
                    prediction = q_net(batch["obs"]).gather(1, batch["actions"][:, None]).squeeze(1)
                    td = target - prediction
                    per_item = F.smooth_l1_loss(prediction, target, reduction="none")
                    weighted = weights * per_item
                    loss = weighted.mean()
                    td_np = td.detach().cpu().numpy().copy()
                    per_item_np = per_item.detach().cpu().numpy().copy()
                    if not (np.all(np.isfinite(td_np)) and np.all(np.isfinite(per_item_np))
                            and bool(torch.isfinite(loss))):
                        raise ValueError("TD errors and loss must be finite before optimizer.step")
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if any(p.grad is not None and not bool(torch.isfinite(p.grad).all())
                           for p in q_net.parameters()):
                        optimizer.zero_grad(set_to_none=True)
                        raise ValueError("Gradients must be finite before optimizer.step")
                    optimizer.step()
                    optimizer_steps += 1
                    update_start = time.perf_counter()
                    # Keep diagnostic priorities/last measured TD for uniform too;
                    # its draw probabilities remain exactly 1/N.
                    buffer.update_priorities(samples["indices"], td_np,
                                             transition_ids=samples["transition_ids"])
                    update_seconds = time.perf_counter() - update_start
                    row = logger.log(samples["replay_batch"], td_errors=td_np,
                                     unreduced_huber=per_item_np,
                                     decisions=step, optimizer_step=optimizer_steps,
                                     weighted_huber=weighted.detach().cpu().numpy())
                    row.update(expected_outage_fraction=expected_share,
                               learner_loss=float(loss.item()), mean_q=float(prediction.detach().mean().item()),
                               mean_abs_td_error=float(np.abs(td_np).mean()),
                               priority_update_seconds=update_seconds)
                    updates.append(row)
                    if optimizer_steps % target_sync_every == 0:
                        target_net.load_state_dict(q_net.state_dict())

                if step % log_every == 0:
                    bf = safe_mean(r["buffer_outage_fraction"] for r in updates)
                    sf = safe_mean(r["sample_outage_fraction"] for r in updates)
                    ef = safe_mean(r["expected_outage_fraction"] for r in updates)
                    record = {
                        "step": step, "optimizer_steps": optimizer_steps, "seed": seed,
                        "sampler": sampler, "condition": condition, "epsilon": epsilon, "beta": beta,
                        "train_return": safe_mean(episode_returns),
                        "train_hit_rate": safe_mean(episode_hits), "timeout_rate": safe_mean(episode_timeouts),
                        "buffer_size": len(buffer), "buffer_outage_fraction": bf,
                        "sample_outage_fraction": sf, "expected_outage_fraction": ef,
                        "oversampling_ratio": sf/bf if bf > 0 else float("nan"),
                        "expected_oversampling_ratio": ef/bf if bf > 0 else float("nan"),
                        "loss": safe_mean(r["learner_loss"] for r in updates),
                        "mean_abs_td_error": safe_mean(r["mean_abs_td_error"] for r in updates),
                        "mean_q": safe_mean(r["mean_q"] for r in updates),
                        "outage_td_error": safe_mean(r["groups"]["1"]["td_abs_mean"] for r in updates
                                                     if r["groups"]["1"]["td_abs_mean"] is not None),
                        "clean_td_error": safe_mean(r["groups"]["0"]["td_abs_mean"] for r in updates
                                                    if r["groups"]["0"]["td_abs_mean"] is not None),
                        "outage_weighted_loss": safe_mean(r["groups"]["1"]["contribution_to_batch_mean"] for r in updates),
                        "clean_weighted_loss": safe_mean(r["groups"]["0"]["contribution_to_batch_mean"] for r in updates),
                        "sampler_seconds": safe_mean(r["sampler_seconds"] for r in updates),
                        "priority_update_seconds": safe_mean(r["priority_update_seconds"] for r in updates),
                        "elapsed_seconds": time.perf_counter()-started,
                    }
                    records.append(record)
                    print(f"Step {step:7d} | {sampler} | hit {record['train_hit_rate']:.3f} | "
                          f"loss {record['loss']:.6g} | buffer/sample/expected {bf:.3f}/{sf:.3f}/{ef:.3f}", flush=True)
            # Freeze one final common source; all four sampler vectors are
            # recomputed on these exact priorities, independent of policy runs.
            source = buffer.save_frozen(frozen_dir, synthetic=False,
                metadata={"experiment_kind": experiment_kind, "collector_method": sampler,
                          "decisions": total_steps, "training_seed": seed,
                          "source_sha256": config["source_sha256"]})
            analyze_frozen(source, frozen_dir / "analysis", beta=beta_schedule(total_steps, total_steps))
            config["ndarray_bytes_including_observations"] = buffer.metadata_bytes

        training_time = time.perf_counter()-started
        temporary = checkpoint.with_suffix(".pt.tmp")
        torch.save(q_net.state_dict(), temporary)
        temporary.replace(checkpoint)
        if records:
            with log_path.open("x", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        greedy_return, greedy_hit = evaluate_greedy(q_net, condition, eval_episodes, CURVE_SEED_BASE)
        summary = {"sampler": sampler, "condition": condition, "seed": seed,
                   "training_steps": total_steps, "optimizer_steps": optimizer_steps,
                   "greedy_return": greedy_return, "greedy_hit_rate": greedy_hit,
                   "training_seconds": training_time, "experiment_kind": experiment_kind,
                   "evaluation_episodes": eval_episodes, "evaluation_scope": "curve reference; not held-out"}
        with summary_path.open("x", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow(summary)
        config.update(status="complete", optimizer_steps=optimizer_steps,
                      checkpoint_sha256=file_sha256(checkpoint), training_seconds=training_time)
        print(json.dumps(summary), flush=True)
        return q_net
    except BaseException as error:
        config.update(status="failed", optimizer_steps=optimizer_steps, failure_type=type(error).__name__)
        raise
    finally:
        config_path.write_text(json.dumps(config, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sampler", choices=METHODS, default="uniform")
    parser.add_argument("--condition", choices=["clean", "indep25", "burst25_L4", "burst25_L8"], default="clean")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--eval-episodes", type=int, default=100)
    parser.add_argument("--experiment-kind", choices=["training", "pilot", "pipeline_smoke"], default="training")
    parser.add_argument("--sample-details", action="store_true", help="Write optional per-draw diagnostic JSONL")
    args = parser.parse_args()
    train(seed=args.seed, sampler=args.sampler, condition=args.condition, total_steps=args.steps,
          output_dir=args.output_dir, eval_episodes=args.eval_episodes,
          experiment_kind=args.experiment_kind, replay_sample_details=args.sample_details)
