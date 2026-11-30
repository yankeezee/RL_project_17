"""Read-only audit of the published common 100k pilot; no held-out evaluation.

This checks provenance and internal consistency of supplied pilot artifacts.
Missing checkpoints/raw diagnostics/frozen inputs remain explicit limitations.
It does not infer efficacy, compute a confidence interval, or rank methods.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess


METHODS = ("uniform", "per", "mixture", "grouped")
SOURCE_NAMES = ("train.py", "replay.py", "networks.py", "env/doom_env.py",
                "env/outage.py", "env/seeds.py", "provenance.py",
                "outage_replay/__init__.py", "outage_replay/buffer.py",
                "outage_replay/diagnostics.py", "outage_replay/frozen.py")
COMMON = {
    "schema_version": 1, "experiment_kind": "pilot", "status": "complete",
    "seed": 0, "condition": "burst25_L4", "training_steps": 100000,
    "gamma": .99, "learning_rate": .0001, "batch_size": 64,
    "buffer_capacity": 50000, "learning_starts": 5000, "train_every": 4,
    "target_sync_every": 1000, "log_every": 1000, "eval_episodes": 100,
    "curve_seed_base": 7000000,
    "evaluation_scope": "curve reference, same condition; not held-out",
    "architecture": [64, 64], "alpha": .6, "epsilon": 1e-6,
    "sampling": "with replacement", "duplicate_reduction": "max absolute TD",
    "weight_normalization": "whole current buffer", "loss_reduction": "batch mean",
    "source_fingerprint_kind": "sha256-utf8-lf",
}
DIAGNOSTICS = ("buffer_outage_fraction", "sample_outage_fraction", "expected_outage_fraction",
               "oversampling_ratio", "expected_oversampling_ratio", "loss",
               "mean_abs_td_error", "mean_q", "outage_td_error", "clean_td_error",
               "outage_weighted_loss", "clean_weighted_loss", "sampler_seconds",
               "priority_update_seconds")
VARIABLE_CONFIG = {"sampler", "run_name", "checkpoint_sha256", "training_seconds"}


class AuditError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise AuditError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def lf_bytes(data):
    return data.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def strict_json(path):
    def invalid(value):
        raise AuditError(f"Nonfinite JSON value {value}: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid)


def rows_from(path):
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None, f"Missing CSV header: {path.name}")
        require(len(reader.fieldnames) == len(set(reader.fieldnames)), f"Duplicate CSV columns: {path.name}")
        rows = list(reader)
    require(all(None not in row and all(v is not None for v in row.values()) for row in rows),
            f"Malformed CSV row: {path.name}")
    return rows


def number(row, key, context, *, allow_nan=False):
    try:
        value = float(row[key])
    except (KeyError, TypeError, ValueError) as error:
        raise AuditError(f"Invalid {key} in {context}") from error
    require(math.isfinite(value) or (allow_nan and math.isnan(value)),
            f"Nonfinite {key} in {context}")
    return value


def close(a, b, context, *, rel=1e-10, absolute=1e-12):
    require(math.isclose(a, b, rel_tol=rel, abs_tol=absolute),
            f"Inconsistent {context}: {a} versus {b}")


def git_bytes(repo, revision, name):
    process = subprocess.run(["git", "show", f"{revision}:{name}"], cwd=repo,
                             capture_output=True, check=False)
    require(process.returncode == 0, f"Cannot read Git object {revision}:{name}")
    return process.stdout


def updates_at(step, config):
    first = math.ceil(config["learning_starts"] / config["train_every"])
    return max(0, step // config["train_every"] - first + 1)


def inspect_frozen(path):
    data = strict_json(path)
    require(data["schema_version"] == 1 and data["synthetic"] is False,
            f"Expected real frozen summary: {path}")
    require(data["buffer_size"] == 50000 and data["beta"] == 1,
            f"Unexpected frozen buffer size/beta: {path}")
    fraction = data["buffer_outage_fraction"]
    require(math.isfinite(fraction) and 0 <= fraction <= 1, "Invalid frozen buffer share")
    close(fraction*50000, round(fraction*50000), "frozen group size")
    methods = data["methods"]
    require(set(methods) == set(METHODS), "Frozen summary must contain all four samplers")
    for method, values in methods.items():
        pmin, pmax = values["probability_min"], values["probability_max"]
        require(0 < pmin <= pmax <= 1, f"Invalid frozen probability bounds: {method}")
        quantiles = values["probability_quantiles"]
        require(len(quantiles) == 5 and quantiles == sorted(quantiles), "Invalid probability quantiles")
        close(quantiles[0], pmin, "minimum quantile")
        close(quantiles[-1], pmax, "maximum quantile")
        mass = values["expected_outage_mass"]
        require(math.isfinite(mass) and 0 <= mass <= 1, "Invalid frozen group mass")
        close(values["allocation_difference"], mass-fraction, "frozen allocation difference")
        if fraction:
            close(values["allocation_ratio"], mass/fraction, "frozen allocation ratio")
    close(methods["uniform"]["expected_outage_mass"], fraction, "uniform frozen share")
    close(methods["grouped"]["expected_outage_mass"], fraction, "grouped frozen share")
    close(methods["mixture"]["expected_outage_mass"],
          .5*fraction+.5*methods["per"]["expected_outage_mass"], "mixture frozen identity")
    return data


def audit_pilot(repo, pilot=None, *, verify_git=True, reference_config_git=None):
    """Validate supplied data. verify_git=False is reserved for synthetic unit fixtures."""
    repo = Path(repo).resolve()
    pilot = Path(pilot).resolve() if pilot is not None else repo/"results/areg_pilot"
    configs = {method: strict_json(pilot/f"ddqn_{method}_burst25_L4_seed0_config.json") for method in METHODS}
    require(len(list(pilot.glob("*_config.json"))) == 4, "Pilot must contain exactly four run configs")
    baseline = {k: v for k, v in configs["uniform"].items() if k not in VARIABLE_CONFIG}
    for method, config in configs.items():
        for key, expected in COMMON.items():
            require(config.get(key) == expected, f"Unexpected pilot setting {method}.{key}")
        require(config["sampler"] == method, "Sampler/config filename mismatch")
        require(config["run_name"] == f"ddqn_{method}_burst25_L4_seed0", "Run-name mismatch")
        require({k: v for k, v in config.items() if k not in VARIABLE_CONFIG} == baseline,
                "The four pilot configs do not share the same settings/provenance")
        require(set(config["source_sha256"]) == set(SOURCE_NAMES), "Incomplete declared source fingerprint set")
    first = configs["uniform"]
    source_checks = {}
    for name, expected in first["source_sha256"].items():
        actual = sha256(lf_bytes((repo/name).read_bytes()))
        require(actual == expected, f"Source fingerprint mismatch in checkout: {name}")
        if verify_git:
            require(sha256(lf_bytes(git_bytes(repo, first["git_commit"], name))) == expected,
                    f"Source fingerprint mismatch in recorded Git revision: {name}")
        source_checks[name] = actual
    tracked_artifacts = []
    artifact_hashes = {}
    report = {
        "schema_version": 1, "scope": "common100k_pilot_descriptive_audit", "efficacy_inference": False,
        "final_held_out_used": False, "common_settings": baseline,
        "source_checks": {"checkout_matches": True, "recorded_git_sources_checked": verify_git,
                          "normalized_source_sha256": source_checks},
        "runs": {}, "limitations": [
            "One training seed and burst25_L4 training regime only; not the full planned study.",
            "Summary outcomes use curve-reference seeds 7000000..7000099 in L4, not held-out L8.",
            "The 100k pilot anneals beta to 1 by 100k; it is not a 100k prefix of the planned 300k beta clock.",
            "No efficacy CI, method ranking or bootstrap alteration is performed.",
            "Internal checks and Git provenance do not recreate unshared checkpoints or raw experience."]}
    for method, config in configs.items():
        stem = config["run_name"]
        log_path = pilot/f"{stem}_logs.csv"
        summary_path = pilot/f"{stem}_summary.csv"
        rows, summaries = rows_from(log_path), rows_from(summary_path)
        require(len(summaries) == 1, "Expected exactly one summary row")
        summary = summaries[0]
        require(summary["sampler"] == method and summary["condition"] == "burst25_L4", "Summary identity mismatch")
        require(summary["experiment_kind"] == "pilot" and summary["evaluation_scope"] == "curve reference; not held-out",
                "Summary is not marked curve-reference pilot")
        for key in ("seed", "training_steps", "optimizer_steps"):
            require(number(summary, key, stem) == config[key], f"Config/summary mismatch: {key}")
        require(number(summary, "evaluation_episodes", stem) == 100, "Wrong curve evaluation episode count")
        close(number(summary, "training_seconds", stem), config["training_seconds"], "config/summary training time")
        hit, value = number(summary, "greedy_hit_rate", stem), number(summary, "greedy_return", stem)
        require(0 <= hit <= 1 and hit-.3-1e-10 <= value <= hit+1e-10, "Return/hit inconsistent with scenario rewards")
        close(hit*100, round(hit*100), "100-episode hit count")
        require(len(rows) == 100, "Expected 100 1000-decision log rows")
        previous_elapsed = previous_updates = 0
        weighted = {key: 0. for key in ("buffer_outage_fraction", "sample_outage_fraction",
                                       "expected_outage_fraction", "outage_weighted_loss", "clean_weighted_loss")}
        post_count = 0
        max_identity_error = 0.
        for index, row in enumerate(rows, 1):
            step = index*1000
            require(number(row, "step", stem) == step, "Duplicate, missing or reordered log clock")
            require(row["sampler"] == method and row["condition"] == "burst25_L4" and number(row, "seed", stem) == 0,
                    "Log run identity mismatch")
            updates = updates_at(step, config)
            require(number(row, "optimizer_steps", stem) == updates, "Optimizer budget mismatch")
            require(number(row, "buffer_size", stem) == min(step, 50000), "Buffer size clock mismatch")
            close(number(row, "epsilon", stem), 1-.95*min(step/100000, 1), "exploration clock")
            close(number(row, "beta", stem), .4+.6*step/100000, "pilot beta clock")
            elapsed = number(row, "elapsed_seconds", stem)
            require(elapsed >= previous_elapsed, "Elapsed time moved backwards")
            previous_elapsed = elapsed
            train_hit, train_return = number(row, "train_hit_rate", stem), number(row, "train_return", stem)
            require(0 <= train_hit <= 1 and train_hit-.3-1e-10 <= train_return <= train_hit+1e-10,
                    "Training window return/hit inconsistent")
            require(0 <= number(row, "timeout_rate", stem) <= 1, "Invalid timeout rate")
            if not updates:
                for key in DIAGNOSTICS:
                    require(math.isnan(number(row, key, stem, allow_nan=True)), "Pre-warmup diagnostic must be explicitly NaN")
                continue
            values = {key: number(row, key, stem) for key in DIAGNOSTICS}
            for key in ("buffer_outage_fraction", "sample_outage_fraction", "expected_outage_fraction"):
                require(0 <= values[key] <= 1, "Invalid replay allocation fraction")
            require(values["buffer_outage_fraction"] > 0, "Burst pilot unexpectedly has zero window outage share")
            close(values["oversampling_ratio"], values["sample_outage_fraction"]/values["buffer_outage_fraction"], "observed ratio")
            close(values["expected_oversampling_ratio"], values["expected_outage_fraction"]/values["buffer_outage_fraction"], "expected ratio")
            for key in ("loss", "outage_weighted_loss", "clean_weighted_loss", "sampler_seconds", "priority_update_seconds"):
                require(values[key] >= 0, "Negative loss or operation time")
            close(values["loss"], values["outage_weighted_loss"]+values["clean_weighted_loss"],
                  "group contributions sum to total loss", rel=5e-6, absolute=1e-10)
            identity_error = abs(values["expected_outage_fraction"]-values["buffer_outage_fraction"])
            max_identity_error = max(max_identity_error, identity_error)
            if method in ("uniform", "grouped"):
                close(identity_error, 0, "size-preserving expected group share")
            delta = updates-previous_updates
            require(delta > 0, "Non-increasing optimizer clock")
            for key in weighted:
                weighted[key] += delta*values[key]
            previous_updates, post_count = updates, post_count+1
        require(previous_updates == config["optimizer_steps"] == 23751, "Wrong final update budget")
        weighted = {key: value/previous_updates for key, value in weighted.items()}
        frozen_dir = pilot/f"{stem}_frozen"
        candidates = [path for path in [frozen_dir/"summary.json", frozen_dir/"analysis/summary.json"] if path.is_file()]
        require(len(candidates) == 1, "Exactly one frozen summary is required")
        frozen = inspect_frozen(candidates[0])
        checkpoint = pilot/f"{stem}.pt"
        checkpoint_verified = None
        if checkpoint.is_file():
            checkpoint_verified = sha256(checkpoint.read_bytes()) == config["checkpoint_sha256"]
            require(checkpoint_verified, "Checkpoint hash mismatch")
        source = frozen_dir/"frozen.csv"
        source_verified = None
        if source.is_file():
            source_verified = sha256(source.read_bytes()) == frozen["source_sha256"]
            require(source_verified, "Frozen source hash mismatch")
        tracked_artifacts += [pilot/f"{stem}_config.json", log_path, summary_path, candidates[0]]
        report["runs"][method] = {
            "curve_reference_hit_rate": hit, "curve_reference_return": value,
            "curve_reference_episodes": 100, "training_seconds": config["training_seconds"],
            "log_rows": len(rows), "post_warmup_windows": post_count, "optimizer_steps": previous_updates,
            "optimizer_weighted_allocation_and_loss": weighted,
            "last_logged_window": {key: number(rows[-1], key, stem) for key in DIAGNOSTICS},
            "max_expected_share_minus_buffer_share_abs": max_identity_error,
            "frozen_summary": {"source_sha256": frozen["source_sha256"],
                "buffer_outage_fraction": frozen["buffer_outage_fraction"],
                "expected_masses_same_reported_source": {m: frozen["methods"][m]["expected_outage_mass"] for m in METHODS}},
            "artifact_inventory": {"checkpoint_present": checkpoint.is_file(), "checkpoint_hash_verified": checkpoint_verified,
                "frozen_source_present": source.is_file(), "frozen_source_hash_verified": source_verified,
                "frozen_metadata_present": (frozen_dir/"frozen.metadata.json").is_file(),
                "probabilities_csv_present": any((frozen_dir/name).is_file() for name in ["probabilities.csv", "analysis/probabilities.csv"]),
                "per_update_diagnostics_present": (pilot/"diagnostics"/f"{stem}.batches.jsonl").is_file(),
                "per_draw_diagnostics_present": (pilot/"diagnostics"/f"{stem}.samples.jsonl").is_file()}}
    for path in tracked_artifacts:
        name = path.relative_to(repo).as_posix()
        data = path.read_bytes()
        artifact_hashes[name] = {"working_bytes_sha256": sha256(data),
                                 "utf8_lf_sha256": sha256(lf_bytes(data))}
        if verify_git:
            require(lf_bytes(data) == lf_bytes(git_bytes(repo, "HEAD", name)),
                    f"Pilot artifact text differs from committed HEAD: {name}")
    report["artifact_checks"] = {"files_audited": len(tracked_artifacts), "git_head_text_checked": verify_git,
                                  "comparison_normalization": "utf8-lf (Git may convert CSV/JSON newlines)",
                                  "sha256": artifact_hashes}
    report["beta_schedule_note"] = {"pilot_beta_at_100k": 1., "planned_300k_beta_at_100k": .6,
                                    "identical_across_four_pilot_runs": True}
    report["cfg_line_endings_check"] = {"status": "reference_not_requested"}
    if reference_config_git:
        try:
            revision, name = reference_config_git.split(":", 1)
            data = git_bytes(repo, revision, name)
            raw, normalized = sha256(data), sha256(lf_bytes(data))
            report["cfg_line_endings_check"] = {"status": "reference_checked", "reference_git_object": reference_config_git,
                "reference_raw_sha256": raw, "reference_lf_sha256": normalized,
                "pilot_cfg_sha256": first["assets_sha256"]["predict_position.cfg"],
                "byte_count": len(data), "crlf_count": data.count(b"\r\n"),
                "line_endings_explain_difference": raw != normalized and normalized == first["assets_sha256"]["predict_position.cfg"]}
        except (AuditError, ValueError) as error:
            report["cfg_line_endings_check"] = {"status": "reference_unavailable", "detail": str(error)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--output", type=Path, default=Path("validation/team_followup_20261130/pilot_audit.json"))
    parser.add_argument("--reference-config-git", default="fb51054:demo/output/run1/predict_position.cfg")
    args = parser.parse_args()
    try:
        report = audit_pilot(args.repo, args.pilot, reference_config_git=args.reference_config_git)
    except (AuditError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix+".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
