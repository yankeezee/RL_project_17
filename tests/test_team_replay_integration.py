import numpy as np
import pytest

from replay import ReplayBuffer
from outage_replay.buffer import METHODS, EPSILON
from outage_replay.frozen import probability_vectors, analyze_frozen


def populated(method="grouped", capacity=20):
    replay = ReplayBuffer(capacity, 2, method)
    for k in range(5):
        replay.push([k, 1], 0, .1, [k+1, 1], False, k >= 3)
    replay.update_priorities(np.arange(5), [.05, 1, 2, 10, 30], transition_ids=np.arange(5))
    return replay


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("beta", [0, .4, 1])
def test_team_adapter_matches_formulas_global_weights_and_payloads(method, beta):
    replay = populated(method)
    raw = np.array([.05, 1, 2, 10, 30]) + EPSILON
    p = probability_vectors(raw, [0, 0, 0, 1, 1])[method]
    np.testing.assert_allclose(replay.probabilities(), p, rtol=1e-13)
    sample = replay.sample(64, np.random.default_rng(99), beta)
    index = sample["indices"]
    np.testing.assert_allclose(sample["probabilities"], p[index], rtol=1e-13)
    np.testing.assert_allclose(sample["weights"], (p.min()/p[index])**beta, rtol=1e-6)
    np.testing.assert_array_equal(sample["obs"][:, 0], index)
    np.testing.assert_array_equal(sample["next_obs"][:, 0], index+1)
    assert replay.group_sizes == (3, 2)
    np.testing.assert_allclose(replay.group_probabilities(), [p[:3].sum(), p[3:].sum()])
    assert replay.metadata_bytes > 0 and sample["sampler_seconds"] > 0


def test_adapter_preserves_current_max_fifo_and_stale_generation_safety():
    replay = populated(capacity=5)
    sample = replay.sample(200, np.random.default_rng(9))
    replay.push([99, 1], 0, 0, None, True, False)
    assert replay.size == 5 and replay.position == 1
    assert replay.priorities[0] == pytest.approx(30)
    before = replay.snapshot()
    with pytest.raises(ValueError, match="stale"):
        replay.update_priorities(sample["indices"], np.ones(200), transition_ids=sample["transition_ids"])
    np.testing.assert_array_equal(before["raw_priority"], replay.snapshot()["raw_priority"])
    assert np.all(replay.next_obs[0] == 0)


def test_adapter_duplicates_and_invalid_input_are_atomic():
    a, b = populated(), populated()
    a.update_priorities([1, 1], [-7, 2])
    b.update_priorities([1, 1], [2, -7])
    np.testing.assert_array_equal(a.priorities, b.priorities)
    assert a.priorities[1] == pytest.approx(7)
    before = a.snapshot()["raw_priority"]
    with pytest.raises(ValueError, match="finite"):
        a.update_priorities([0, 1], [100, np.nan])
    np.testing.assert_array_equal(before, a.snapshot()["raw_priority"])
    count, position = len(a), a.position
    with pytest.raises(ValueError, match="finite"):
        a.push([np.nan, 1], 0, 0, [1, 1], False)
    assert len(a) == count and a.position == position


def test_adapter_observation_ownership_and_rng_reproducibility():
    a, b = ReplayBuffer(3, 2, "per"), ReplayBuffer(3, 2, "per")
    obs = np.array([1., 2.])
    for replay in (a, b):
        replay.push(obs, 0, .1, obs+1, False)
    obs[:] = 999
    for replay in (a, b):
        np.testing.assert_array_equal(replay.obs[0], [1, 2])
    ra, rb = np.random.default_rng(9), np.random.default_rng(9)
    for _ in range(5):
        np.testing.assert_array_equal(a.sample(9, ra)["indices"], b.sample(9, rb)["indices"])
    assert ra.bit_generator.state == rb.bit_generator.state


def test_adapter_frozen_common_source_covers_all_four_methods(tmp_path):
    replay = populated()
    source = replay.save_frozen(tmp_path/"source", metadata={"experiment_kind": "unit_fixture"})
    result = analyze_frozen(source, tmp_path/"analysis")
    assert set(result["methods"]) == set(METHODS)
    assert result["methods"]["grouped"]["expected_outage_mass"] == pytest.approx(.4)


@pytest.mark.parametrize("method", METHODS)
def test_adapter_single_group_equivalence_and_minimum_absent_from_batch(method):
    replay = ReplayBuffer(20, 1, method)
    for k in range(4):
        replay.push([k], 0, 0, [k+1], False, False)
    replay.update_priorities(np.arange(4), [.001, 1, 10, 100])
    assert replay.group_sizes == (4, 0)
    sample = replay.sample(200, np.random.default_rng(81), 1)
    assert not sample["outages"].any()
    p = replay.probabilities()
    np.testing.assert_allclose(sample["weights"], p.min()/p[sample["indices"]], rtol=1e-6)
    if method != "uniform":
        mask = sample["indices"] != p.argmin()
        assert np.all(sample["weights"][mask] < 1)
