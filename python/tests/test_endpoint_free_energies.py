"""The published production estimator: endpoint_free_energies on synthetic lambda traces.

Numpy only -- no OpenMM, no plugin, no MD. Each test builds lambda traces whose endpoint populations are
known, so the free energies the estimator must return are kT ln of the population ratio, and checks the
behaviour the estimator promises around unsampled states, the reference, run lengths and the bootstrap.
"""
import numpy as np
import pytest

from openmm_ld import alf_published
from openmm_ld.alf_published import Biases, combination_blocks, endpoint_free_energies, pool_runs

T = 300.0
kT = alf_published.KB_KCAL * T


def trace(counts, nblocks, noise=0.0, seed=0):
    """A lambda trace in which block j sits at its endpoint for counts[j] frames, elsewhere at 0.5."""
    rows = []
    for j, n in enumerate(counts):
        for _ in range(int(n)):
            row = np.zeros(nblocks)
            row[j] = 1.0
            rows.append(row)
    rows += [np.full(nblocks, 0.5)] * int(noise)
    rng = np.random.default_rng(seed)
    out = np.array(rows)
    rng.shuffle(out)
    return out


def zero_biases(nblocks):
    return Biases(nblocks)


def test_combination_blocks_one_block_per_site():
    assert combination_blocks([2]) == [(0,), (1,)]
    assert combination_blocks([2, 3]) == [(0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4)]


def test_known_populations_recover_kT_log_ratio():
    """Zero bias, one site: dG between two states is kT ln(P_ref / P)."""
    counts = [400, 100]
    res = endpoint_free_energies([trace(counts, 2)], zero_biases(2), [2], T, reference=0)
    assert res["status"] == ["ok", "ok"]
    assert res["dG_kcal"][0] == pytest.approx(0.0)
    assert res["dG_kcal"][1] == pytest.approx(kT * np.log(counts[0] / counts[1]), rel=1e-12)
    assert res["total_counts"] == counts


def test_bias_enters_the_free_energy():
    """G = b - kT ln P: shifting one block's linear bias shifts its free energy by the same amount."""
    b = np.array([0.0, 1.3])
    res = endpoint_free_energies([trace([200, 200], 2)], Biases(2, b=b), [2], T, reference=0)
    # Biases.energy is ALF's E = -b.l, so the endpoint energy of block 1 is -1.3 and G = -e_end = +1.3
    assert res["dG_kcal"][1] == pytest.approx(b[1], rel=1e-12)


def test_unsampled_first_state_does_not_destroy_the_others():
    """The bug: quoting against an unsampled state made every state NaN. Nine good states stay good."""
    counts = [0] + [100 * (k + 1) for k in range(9)]
    res = endpoint_free_energies([trace(counts, 10)], zero_biases(10), [10], T)
    assert res["status"][0] == "unsampled"
    assert res["dG_kcal"][0] is None
    assert all(v is not None for v in res["dG_kcal"][1:])
    assert not any(np.isnan(v) for v in res["dG_kcal"][1:])
    ref = res["reference"]
    assert ref == int(np.argmax(counts))                       # the best-sampled state, chosen from the data
    assert res["dG_kcal"][ref] == pytest.approx(0.0)
    for j in range(1, 10):
        assert res["dG_kcal"][j] == pytest.approx(kT * np.log(counts[ref] / counts[j]), rel=1e-12)


def test_every_state_unsampled_is_reported_not_raised():
    lam = np.full((50, 3), 0.3)                                 # nothing ever reaches an endpoint
    res = endpoint_free_energies([lam], zero_biases(3), [3], T)
    assert res["status"] == ["unsampled"] * 3
    assert res["dG_kcal"] == [None, None, None]
    assert res["err_kcal"] == [None, None, None]
    assert res["abs_kcal"] == [None, None, None]


def test_explicit_reference_is_used_and_validated():
    counts = [400, 100, 200]
    res = endpoint_free_energies([trace(counts, 3)], zero_biases(3), [3], T, reference=2)
    assert res["reference"] == 2
    assert res["dG_kcal"][2] == pytest.approx(0.0)
    assert res["dG_kcal"][0] == pytest.approx(kT * np.log(counts[2] / counts[0]), rel=1e-12)

    with pytest.raises(ValueError, match="out of range"):
        endpoint_free_energies([trace(counts, 3)], zero_biases(3), [3], T, reference=7)
    with pytest.raises(ValueError, match="no endpoint frames"):
        endpoint_free_energies([trace([400, 0, 200], 3)], zero_biases(3), [3], T, reference=1)


def test_runs_of_different_length_match_equal_length_runs():
    """A replica 2.5x longer collected 2.5x the frames; dividing by its own sample count removes that."""
    short = trace([200, 100], 2)                                # 300 frames
    long = trace([500, 250], 2)                                 # 750 frames, same populations
    mixed = endpoint_free_energies([short, long], zero_biases(2), [2], T, reference=0)
    equal = endpoint_free_energies([short, trace([200, 100], 2, seed=1)], zero_biases(2), [2], T, reference=0)
    assert mixed["dG_kcal"][1] == pytest.approx(equal["dG_kcal"][1], rel=1e-12)
    # and the same as the single-run answer: the populations agree, so pooling adds nothing
    one = endpoint_free_energies([short], zero_biases(2), [2], T, reference=0)
    assert mixed["dG_kcal"][1] == pytest.approx(one["dG_kcal"][1], rel=1e-12)


def test_equal_length_runs_reproduce_the_raw_count_arithmetic():
    """Within one run the 1/N factor is the same for every state, so equal-length runs are unchanged."""
    runs = [trace([300, 120], 2, seed=0), trace([280, 140], 2, seed=1)]
    res = endpoint_free_energies(runs, zero_biases(2), [2], T, reference=0)
    G = np.array([[-kT * np.log(c) for c in (300, 120)], [-kT * np.log(c) for c in (280, 140)]])
    expected = pool_runs(G, kT)
    assert res["dG_kcal"][1] == pytest.approx(expected[1] - expected[0], rel=1e-12)


def test_no_error_bar_for_a_state_only_one_run_reached():
    """Coverage 1: every bootstrap draw behind it is the same trajectory, so the spread is not an error."""
    runs = [trace([300, 100, 50], 3, seed=0),
            trace([300, 100, 0], 3, seed=1),
            trace([300, 100, 0], 3, seed=2)]
    res = endpoint_free_energies(runs, zero_biases(3), [3], T, reference=0)
    assert res["coverage"] == [3, 3, 1]
    assert res["err_kcal"][1] is not None and res["err_kcal"][1] > 0
    assert res["err_kcal"][2] is None                           # reached in one replica only
    assert res["dG_kcal"][2] is not None                        # but the value is still reported


def test_chunks_of_one_trajectory_count_as_one_run():
    """run_index says which independent run an entry came from; chunks of one trajectory share it."""
    chunks = [trace([100, 40], 2, seed=k) for k in range(3)]
    as_chunks = endpoint_free_energies(chunks, zero_biases(2), [2], T, reference=0, run_index=[0, 0, 0])
    as_runs = endpoint_free_energies(chunks, zero_biases(2), [2], T, reference=0)
    assert as_chunks["n_runs"] == 1 and as_runs["n_runs"] == 3
    assert as_chunks["coverage"] == [1, 1]
    assert as_chunks["err_kcal"] == [None, None]                # one run: nothing to bootstrap over
    assert as_runs["err_kcal"][1] is not None
    # the value does not depend on the grouping, only the error bar does
    assert as_chunks["dG_kcal"][1] == pytest.approx(as_runs["dG_kcal"][1], rel=1e-12)
    with pytest.raises(ValueError, match="run_index"):
        endpoint_free_energies(chunks, zero_biases(2), [2], T, run_index=[0, 1])


def test_bootstrap_survives_a_state_missing_from_some_resamples():
    """A draw that misses the replicas holding a state leaves that state out, it does not void the bar."""
    runs = [trace([300, 100, 60], 3, seed=0),
            trace([300, 100, 40], 3, seed=1),
            trace([300, 100, 0], 3, seed=2),
            trace([300, 100, 0], 3, seed=3)]
    res = endpoint_free_energies(runs, zero_biases(3), [3], T, reference=0, n_boot=500)
    assert res["coverage"] == [4, 4, 2]
    for j in range(3):
        assert res["err_kcal"][j] is not None
        assert not np.isnan(res["err_kcal"][j])
    assert res["err_kcal"][2] > 0


def test_unsampled_reference_in_a_resample_is_skipped():
    """A resample that never visits the reference defines no dG and is dropped, not counted as zero.

    Only run 0 reaches state 0, the reference, so 8 of every 27 draws miss it entirely. Those draws say
    nothing and are skipped; the remaining ones still give the well-sampled state a finite spread, and a
    skipped draw must not enter it as a zero or a NaN."""
    runs = [trace([40, 300], 2, seed=0), trace([0, 300], 2, seed=1), trace([0, 300], 2, seed=2)]
    res = endpoint_free_energies(runs, zero_biases(2), [2], T, reference=0, n_boot=500)
    assert res["coverage"] == [1, 3]
    assert res["dG_kcal"][0] == pytest.approx(0.0)
    assert res["err_kcal"][0] is None                 # the reference itself was reached by one run
    assert res["err_kcal"][1] is not None and np.isfinite(res["err_kcal"][1])
    assert res["err_kcal"][1] > 0


def test_two_sites_are_enumerated_and_referenced_together():
    counts = {(0, 2): 400, (0, 3): 100, (1, 2): 200, (1, 3): 0}
    rows = []
    for combo, n in counts.items():
        for _ in range(n):
            row = np.zeros(4)
            row[list(combo)] = 1.0
            rows.append(row)
    lam = np.array(rows)
    res = endpoint_free_energies([lam], zero_biases(4), [2, 2], T)
    assert res["combos"] == [[0, 2], [0, 3], [1, 2], [1, 3]]
    assert res["reference"] == 0
    assert res["status"] == ["ok", "ok", "ok", "unsampled"]
    assert res["dG_kcal"][1] == pytest.approx(kT * np.log(400 / 100), rel=1e-12)
    assert res["dG_kcal"][2] == pytest.approx(kT * np.log(400 / 200), rel=1e-12)
    assert res["dG_kcal"][3] is None


def test_pool_runs_keeps_states_independent():
    G = np.array([[0.0, np.inf], [1.0, np.inf]])
    out = pool_runs(G, kT)
    # pooling two runs of which one reached the state halves its population, so the pooled value sits
    # between the better run's value and that value plus kT ln 2; the unsampled state stays infinite.
    assert 0.0 <= out[0] <= kT * np.log(2) + 1e-12
    assert np.isinf(out[1])
