"""Integrity checks use copied pilot artifacts; they never modify published data."""
import csv
import json
from pathlib import Path
import shutil

import pytest

from scripts import audit_pilot as audit


@pytest.fixture
def fixture_repo(tmp_path):
    original = Path(__file__).resolve().parent.parent
    for name in audit.SOURCE_NAMES:
        destination = tmp_path/name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original/name, destination)
    shutil.copytree(original/"results/areg_pilot", tmp_path/"results/areg_pilot")
    return tmp_path


def run(repo, **kwargs):
    return audit.audit_pilot(repo, verify_git=False, **kwargs)


def path(repo, method, suffix):
    return repo/"results/areg_pilot"/f"ddqn_{method}_burst25_L4_seed0{suffix}"


def write_json(target, value):
    target.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def change_json(target, mutate):
    value = audit.strict_json(target)
    mutate(value)
    write_json(target, value)


def change_csv(target, mutate):
    rows = audit.rows_from(target)
    mutate(rows)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_supplied_pilot_consistency_and_missing_artifacts_are_explicit(fixture_repo):
    report = run(fixture_repo)
    assert report["efficacy_inference"] is False and report["final_held_out_used"] is False
    assert report["artifact_checks"]["files_audited"] == 16
    assert report["artifact_checks"]["git_head_text_checked"] is False
    for method in audit.METHODS:
        run_report = report["runs"][method]
        assert run_report["optimizer_steps"] == 23751
        assert run_report["log_rows"] == 100 and run_report["post_warmup_windows"] == 96
        inventory = run_report["artifact_inventory"]
        assert inventory["checkpoint_present"] is False
        assert inventory["checkpoint_hash_verified"] is None
        assert inventory["frozen_source_present"] is False
        assert inventory["per_update_diagnostics_present"] is False
    for method in ("uniform", "grouped"):
        assert report["runs"][method]["max_expected_share_minus_buffer_share_abs"] == 0
    assert report["beta_schedule_note"]["pilot_beta_at_100k"] == 1
    assert report["beta_schedule_note"]["planned_300k_beta_at_100k"] == .6


@pytest.mark.parametrize("case", ["settings", "source", "duplicate_clock", "beta", "nan_after_warmup",
                                  "non_nan_before_warmup", "loss_conservation", "grouped_mass",
                                  "summary_scope", "summary_reward", "frozen_mixture"])
def test_invalid_data_are_rejected(fixture_repo, case):
    log = path(fixture_repo, "grouped", "_logs.csv")
    if case == "settings":
        change_json(path(fixture_repo, "grouped", "_config.json"), lambda c: c.update(training_steps=200000))
    elif case == "source":
        (fixture_repo/"train.py").write_text("changed source\n", encoding="utf-8")
    elif case == "duplicate_clock":
        change_csv(log, lambda rows: rows[1].update(step=rows[0]["step"]))
    elif case == "beta":
        change_csv(log, lambda rows: rows[-1].update(beta=.6))
    elif case == "nan_after_warmup":
        change_csv(log, lambda rows: rows[4].update(loss="nan"))
    elif case == "non_nan_before_warmup":
        change_csv(log, lambda rows: rows[0].update(loss=0))
    elif case == "loss_conservation":
        change_csv(log, lambda rows: rows[-1].update(clean_weighted_loss=.1))
    elif case == "grouped_mass":
        def change_mass(rows):
            row = rows[-1]
            row["expected_outage_fraction"] = .4
            row["expected_oversampling_ratio"] = .4/float(row["buffer_outage_fraction"])
        change_csv(log, change_mass)
    elif case == "summary_scope":
        change_csv(path(fixture_repo, "grouped", "_summary.csv"),
                   lambda rows: rows[0].update(evaluation_scope="held-out"))
    elif case == "summary_reward":
        change_csv(path(fixture_repo, "grouped", "_summary.csv"),
                   lambda rows: rows[0].update(greedy_return=.5))
    else:
        frozen = path(fixture_repo, "grouped", "_frozen/summary.json")
        def mutate(value):
            group = value["methods"]["mixture"]
            group["expected_outage_mass"] = .4
            group["allocation_difference"] = .4-value["buffer_outage_fraction"]
            group["allocation_ratio"] = .4/value["buffer_outage_fraction"]
        change_json(frozen, mutate)
    with pytest.raises(audit.AuditError):
        run(fixture_repo)


@pytest.mark.parametrize("artifact", ["checkpoint", "frozen_source"])
def test_supplied_artifact_must_match_declared_hash(fixture_repo, artifact):
    target = path(fixture_repo, "uniform", ".pt" if artifact == "checkpoint" else "_frozen/frozen.csv")
    target.write_bytes(b"not the declared artifact")
    with pytest.raises(audit.AuditError, match="hash mismatch"):
        run(fixture_repo)


def test_committed_artifact_check_rejects_plausible_metric_edit(fixture_repo, monkeypatch):
    # A synthetic Git-object reader keeps this test independent of checkout refs.
    # The production command always compares against actual Git objects.
    truth = {}
    config = audit.strict_json(path(fixture_repo, "uniform", "_config.json"))
    for name in audit.SOURCE_NAMES:
        truth[config["git_commit"], name] = (fixture_repo/name).read_bytes()
    for target in (fixture_repo/"results/areg_pilot").rglob("*"):
        if target.is_file():
            truth["HEAD", target.relative_to(fixture_repo).as_posix()] = target.read_bytes()
    monkeypatch.setattr(audit, "git_bytes", lambda repo, revision, name: truth[revision, name])
    audit.audit_pilot(fixture_repo)
    change_csv(path(fixture_repo, "uniform", "_summary.csv"),
               lambda rows: rows[0].update(greedy_hit_rate=.06))
    # .06 remains a valid binary average and passes the reward bounds; provenance
    # must still reject this edit rather than accepting a plausible new result.
    with pytest.raises(audit.AuditError, match="differs from committed HEAD"):
        audit.audit_pilot(fixture_repo)


def test_reference_cfg_normalizes_crlf_without_claiming_binary_identity(fixture_repo, monkeypatch):
    original = b"living_reward = -0.001\r\nepisode_timeout = 300\r\n"
    digest = audit.sha256(audit.lf_bytes(original))
    for method in audit.METHODS:
        change_json(path(fixture_repo, method, "_config.json"),
                    lambda c: c["assets_sha256"].update({"predict_position.cfg": digest}))
    monkeypatch.setattr(audit, "git_bytes", lambda repo, revision, name: original)
    report = run(fixture_repo, reference_config_git="fixture:predict_position.cfg")
    check = report["cfg_line_endings_check"]
    assert check["reference_raw_sha256"] != check["reference_lf_sha256"]
    assert check["line_endings_explain_difference"] is True
    assert check["crlf_count"] == 2
