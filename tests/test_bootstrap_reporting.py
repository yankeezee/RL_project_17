"""Reporting changes must retain the pre-reporting nested paired draws."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from paired_stats import compare, format_comparison, hierarchical_bootstrap
from tools import vizdoom_runtime


def old_nested_reference(a, b, n_boot, seed):
    # Literal numerical algorithm from 3b09a20, before reporting-only changes.
    rng = np.random.default_rng(seed)
    n_k, n_e = a.shape
    d = a - b
    reps = np.empty(n_boot)
    for start in range(0, n_boot, 1000):
        m = min(1000, n_boot - start)
        ks = rng.integers(0, n_k, size=(m, n_k))
        es = rng.integers(0, n_e, size=(m, n_k, n_e))
        reps[start:start + m] = d[ks[:, :, None], es].mean(axis=(1, 2))
    return reps


@pytest.mark.parametrize("n_boot", [29, 1001])
@pytest.mark.parametrize("direction", [-1, 1])
def test_nonconstant_replicates_match_old_algorithm_exactly(n_boot, direction):
    rng = np.random.default_rng(773)
    a = rng.normal(size=(3, 100)) + np.array([-.3, .2, .7])[:, None]
    b = rng.normal(size=(3, 100))
    actual = hierarchical_bootstrap(direction * a, direction * b, n_boot=n_boot, seed=41)
    expected = old_nested_reference(direction * a, direction * b, n_boot, 41)
    assert np.std(expected) > 0
    np.testing.assert_array_equal(actual, expected)


def episode_rows(method, outcomes):
    return [dict(method=method, train_regime="burst25_L4", train_seed=k,
                 condition="burst25_L8", eval_seed=9_000_000 + e,
                 hit=int(hit), outcome="hit" if hit else "miss",
                 missing_fraction=.25, **{"return": float(hit) - .1})
            for k, row in enumerate(outcomes) for e, hit in enumerate(row)]


@pytest.mark.parametrize("direction", [-1, 1])
def test_compare_metadata_quantiles_and_nondefault_interval_label(direction):
    rng = np.random.default_rng(324)
    a, b = rng.random((3, 100)) < .7, rng.random((3, 100)) < .3
    if direction == -1:
        a, b = b, a
    rows = episode_rows("grouped", a) + episode_rows("per", b)
    comparison = compare(rows, "grouped", "per", "burst25_L4", "burst25_L8",
                         n_boot=1001, level=.9)
    assert comparison["bootstrap_method"] == "nested_paired"
    assert comparison["n_boot"] == 1001
    assert comparison["bootstrap_seed"] == 0
    assert comparison["confidence_level"] == .9
    expected = old_nested_reference(a.astype(float), b.astype(float), 1001, 0)
    lo, hi = np.quantile(expected, [.05, .95])
    np.testing.assert_allclose([comparison["ci_low"], comparison["ci_high"]], [lo, hi], atol=1e-15)
    assert comparison["diff"] == pytest.approx((a.astype(float) - b).mean())
    text = format_comparison(comparison)
    assert "90% nested paired bootstrap CI" in text
    assert "95%" not in text
    assert "1001 resamples, seed 0" in text
    assert "shared-case dependence across training rows is not preserved" in text
    assert "not training-only uncertainty" in text


def test_nonwindows_installed_runtime_selects_import_without_copy_or_chdir(monkeypatch):
    # Branch-selection unit test only; this does not claim a real Linux engine run.
    monkeypatch.delitem(sys.modules, "vizdoom", raising=False)
    monkeypatch.setattr(vizdoom_runtime, "os", SimpleNamespace(name="posix"))
    imported, names = object(), []

    def import_module(name):
        names.append(name)
        return imported

    def unexpected_copy(*args, **kwargs):
        raise AssertionError("Installed non-Windows branch must not copy runtime files")

    monkeypatch.setattr(vizdoom_runtime, "importlib", SimpleNamespace(import_module=import_module))
    monkeypatch.setattr(vizdoom_runtime, "shutil", SimpleNamespace(copy2=unexpected_copy))
    previous_directory, previous_path = Path.cwd(), list(sys.path)
    with vizdoom_runtime.engine_runtime() as module:
        assert module is imported
        assert Path.cwd() == previous_directory
        assert sys.path == previous_path
    assert names == ["vizdoom"]
    assert Path.cwd() == previous_directory
    assert sys.path == previous_path
