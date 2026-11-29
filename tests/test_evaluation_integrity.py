import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

import evaluate
from evaluation_data import FIELDS, read_episode_csv, validate_rows
from paired_stats import outcome_matrix, summary, compare, hierarchical_bootstrap
from provenance import file_sha256


def row(seed=9_000_000, method="per", hit=0):
    return {"method": method, "train_regime": "burst25_L4", "train_seed": 0,
            "condition": "burst25_L8", "eval_seed": seed, "return": float(hit),
            "hit": hit, "outcome": "hit" if hit else "miss", "length": 2,
            "missing_fraction": .25, "fire_actions": 1}


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def spec(digest="one"):
    return {"kind": "checkpoint", "method": "per", "train_regime": "burst25_L4",
            "train_seed": 0, "path": "unused.pt", "checkpoint_sha256": digest,
            "verified_training_manifest": True, "experiment_kind": "training"}


@pytest.fixture
def fixed_environment(monkeypatch):
    monkeypatch.setattr(evaluate, "evaluation_fingerprint", lambda: {"environment": "fixed"})


def test_completed_cells_require_exact_unique_requested_ids(tmp_path):
    path = tmp_path/"eval.csv"
    write(path, [row()]*100)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate.completed_cells(path, 100)
    write(path, [row(9_000_000), row(9_000_001)])
    assert evaluate.completed_cells(path, [9_000_000, 9_000_001]) == {("per", "burst25_L4", 0, "burst25_L8")}
    assert evaluate.completed_cells(path, 100) == set()
    with pytest.raises(ValueError, match="outside"):
        evaluate.completed_cells(path, [9_000_000])


@pytest.mark.parametrize("conflict", [False, True])
def test_duplicate_outcomes_rejected_consistently_in_matrix_and_summary(conflict):
    rows = [row(), row(hit=int(conflict))]
    for action in [lambda: outcome_matrix(rows, "per", "burst25_L4", "burst25_L8"),
                   lambda: summary(rows)]:
        with pytest.raises(ValueError, match="Duplicate"):
            action()


def test_resume_adds_only_missing_ids_and_extends_grid(tmp_path, fixed_environment):
    path = tmp_path/"eval.csv"
    existing, jobs, metadata = evaluate.prepare_resume(path, [spec()], ["burst25_L8"], [9_000_000])
    assert existing == [] and jobs[0][2] == [9_000_000]
    write(path, [row()])
    metadata.update(status="complete", csv_sha256=file_sha256(path))
    evaluate.write_manifest(evaluate.manifest_path(path), metadata)
    existing, jobs, metadata = evaluate.prepare_resume(path, [spec()], ["burst25_L8"], [9_000_000, 9_000_001])
    assert len(existing) == 1 and jobs[0][2] == [9_000_001]
    write(path, [row(), row(9_000_001)])
    metadata.update(status="complete", csv_sha256=file_sha256(path))
    evaluate.write_manifest(evaluate.manifest_path(path), metadata)
    assert evaluate.prepare_resume(path, [spec()], ["burst25_L8"], [9_000_000, 9_000_001])[1] == []
    assert len(read_episode_csv(path)) == 2


@pytest.mark.parametrize("change", ["checkpoint", "environment", "shrink", "csv_tamper"])
def test_resume_rejects_incompatible_evidence_before_manifest_mutation(tmp_path, fixed_environment, monkeypatch, change):
    path = tmp_path/"eval.csv"
    _, _, metadata = evaluate.prepare_resume(path, [spec()], ["burst25_L8"], [9_000_000, 9_000_001])
    write(path, [row(), row(9_000_001)])
    metadata.update(status="complete", csv_sha256=file_sha256(path))
    sidecar = evaluate.manifest_path(path)
    evaluate.write_manifest(sidecar, metadata)
    before = sidecar.read_bytes()
    policy, ids = spec(), [9_000_000, 9_000_001]
    if change == "checkpoint":
        policy = spec("changed")
    elif change == "environment":
        monkeypatch.setattr(evaluate, "evaluation_fingerprint", lambda: {"environment": "changed"})
    elif change == "shrink":
        ids = [9_000_000]
    else:
        write(path, [row(hit=1), row(9_000_001)])
    with pytest.raises(ValueError):
        evaluate.prepare_resume(path, [policy], ["burst25_L8"], ids)
    assert sidecar.read_bytes() == before


def test_nonempty_csv_without_provenance_cannot_be_resumed(tmp_path, fixed_environment):
    path = tmp_path/"eval.csv"
    write(path, [row()])
    with pytest.raises(ValueError, match="manifest"):
        evaluate.prepare_resume(path, [spec()], ["burst25_L8"], [9_000_000])
    assert not evaluate.manifest_path(path).exists()
    # Explicit read-only analysis still checks and accepts valid legacy episode rows.
    assert summary(read_episode_csv(path))[0]["episodes"] == 1


@pytest.mark.parametrize("field,value", [("hit",2), ("return",np.nan), ("missing_fraction",1.1),
                                       ("eval_seed",1.5), ("outcome","unknown")])
def test_invalid_episode_values_are_rejected(field, value):
    bad = row()
    bad[field] = value
    with pytest.raises(ValueError):
        validate_rows([bad])


@pytest.mark.parametrize("ids", [[], [1,1], [True], [1.5], True, 0])
def test_invalid_requested_seed_sets(ids):
    with pytest.raises(ValueError):
        evaluate.requested_ids(ids)


def test_checkpoint_config_hash_and_smoke_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "environment_fingerprints", lambda: {"env": "fixed"})
    monkeypatch.setattr(evaluate, "asset_fingerprints", lambda: {"asset": "fixed"})
    checkpoint = tmp_path/"ddqn_grouped_clean_seed2.pt"
    checkpoint.write_bytes(b"unit fixture, not an executable checkpoint")
    config = {"checkpoint_sha256": file_sha256(checkpoint), "status":"complete",
              "sampler":"grouped", "condition":"clean", "seed":2,
              "source_sha256":{"env":"fixed"}, "assets_sha256":{"asset":"fixed"},
              "experiment_kind":"pipeline_smoke"}
    target = checkpoint.with_name(checkpoint.stem+"_config.json")
    target.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="smoke"):
        evaluate.find_checkpoints([checkpoint])
    assert evaluate.find_checkpoints([checkpoint], allow_smoke=True)[0]["experiment_kind"] == "pipeline_smoke"
    checkpoint.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        evaluate.find_checkpoints([checkpoint], allow_smoke=True)


def test_missing_training_provenance_requires_explicit_legacy_flag(tmp_path):
    checkpoint = tmp_path/"ddqn_per_clean_seed0.pt"
    checkpoint.write_bytes(b"fixture")
    with pytest.raises(ValueError, match="config"):
        evaluate.find_checkpoints([checkpoint])
    assert not evaluate.find_checkpoints([checkpoint], allow_unverified=True)[0]["verified_training_manifest"]


def test_paired_algorithm_unchanged_and_partial_cli_explicit(tmp_path, monkeypatch, capsys):
    np.testing.assert_array_equal(hierarchical_bootstrap(np.ones((3,100)), np.zeros((3,100)), 200), np.ones(200))
    path = tmp_path/"eval.csv"
    write(path, [row(method="grouped", hit=1), row(method="per")])
    monkeypatch.setattr(sys, "argv", ["paired_stats.py", str(path)])
    import paired_stats
    with pytest.raises(SystemExit):
        paired_stats.main()
    monkeypatch.setattr(sys, "argv", ["paired_stats.py", str(path), "--allow-partial", "--n_boot", "200"])
    paired_stats.main()
    assert "DIAGNOSTIC" in capsys.readouterr().out
    assert compare(read_episode_csv(path), "grouped", "per", "burst25_L4", "burst25_L8", n_boot=200)["diff"] == 1
