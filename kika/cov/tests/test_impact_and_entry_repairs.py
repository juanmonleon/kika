import numpy as np
import pytest

from kika.cov.entry_repairs import (bounded_log, restore_sum_rule, row_ranges, rows_of,
                                    zero_regions, zero_rows)
from kika.cov.impact import Impact, measure_impact


def _random(n, seed=0):
    a = np.random.default_rng(seed).normal(size=(n, n))
    return a @ a.T / n


def test_ranges_and_rows_are_inverse():
    rows = [7, 2, 3, 4, 9, 8]
    assert row_ranges(rows) == [[2, 5], [7, 10]]
    assert rows_of(row_ranges(rows)).tolist() == sorted(rows)
    assert row_ranges([]) == [] and rows_of([]).size == 0


def test_the_entry_repairs_do_not_touch_their_input():
    c = _random(4)
    before = c.copy()
    out, info = zero_regions(c, [{"rows": [[0, 1]], "cols": [[2, 4]]}])
    assert info["n_zeroed"] == 4 and not out[0, 2:].any() and not out[2:, 0].any()
    assert out[0, 1] == c[0, 1]
    out, _ = zero_rows(c, [[1, 2]])
    assert not out[1].any() and not out[:, 1].any() and out[0, 0] == c[0, 0]
    assert np.array_equal(c, before)


def test_the_bounded_log_keeps_the_diagonal_and_limits_the_rest():
    with np.errstate(invalid="ignore"):
        logged = np.log1p(np.array([[2.0, -1.5], [-1.5, 2.0]]))
    out, info = bounded_log(logged)
    assert info == {"n_undefined": 2, "n_limited": 0}
    assert out == pytest.approx(np.log(3.0) * np.array([[1.0, -1.0], [-1.0, 1.0]]))
    with pytest.raises(ValueError, match="variance"):
        bounded_log(np.array([[np.nan]]))


def test_restoring_a_sum_rule_that_holds_changes_nothing():
    p = np.array([0.2, 0.3, 0.5])
    once, _ = restore_sum_rule(_random(3), p)
    twice, _ = restore_sum_rule(once, p)
    assert np.allclose(once, twice, atol=1e-15)
    with pytest.raises(ValueError, match="probabilities"):
        restore_sum_rule(_random(3), p[:2])


def test_the_impact_matches_a_direct_count_across_chunks(monkeypatch):
    import kika.cov.impact as module

    stated = _random(9)
    corrected = stated + 0.2 * np.diag(np.arange(9.0))
    corrected[0, 5] = corrected[5, 0] = 0.0
    monkeypatch.setattr(module, "_CHUNK", 4)
    got = measure_impact(stated, corrected)
    sd, sd2 = np.sqrt(np.diag(stated)), np.sqrt(np.diag(corrected))
    change = np.abs(np.diag(corrected) / np.diag(stated) - 1)
    rho = np.abs(corrected / np.outer(sd2, sd2) - stated / np.outer(sd, sd))
    rho[0, 5] = rho[5, 0] = 0.0
    assert got.variance_change_max == pytest.approx(change.max())
    assert got.variance_change_median == pytest.approx(np.median(change))
    assert got.correlation_change_max == pytest.approx(rho.max())
    assert got.n_removed == 1
    assert got.removed_correlation_at == ("row 0", "row 5")
    assert Impact.from_dict(got.to_dict()) == got


def test_the_window_reported_is_the_one_whose_sum_moves_most():
    stated, corrected = _random(7, 1), _random(7, 1)
    corrected[3, 4] = corrected[4, 3] = stated[3, 4] + 0.3
    w = np.arange(1.0, 8.0)

    def sd(c, a, b):
        v = w[a:b]
        return np.sqrt(max(v @ c[a:b, a:b] @ v, 0.0)) / v.sum()

    best = max(((abs(sd(corrected, a, b) - sd(stated, a, b)), a, b)
                for a in range(7) for b in range(a + 1, 8)))
    _whole, window = measure_impact(stated, corrected, weights=w).sums
    assert abs(window.corrected_sd - window.stated_sd) == pytest.approx(best[0])
    assert window.where == f"row {best[1]} .. row {best[2] - 1}"


def test_a_negligible_variance_is_judged_apart_and_within_its_component():
    stated = np.diag([1.0, 1e-13, 1e-20, 2e-20])
    corrected = np.diag([1.0, 2e-13, 1e-20, 2.5e-20])
    got = measure_impact(stated, corrected,
                         components={"a": slice(0, 2), "b": slice(2, 4)})
    assert (got.n_stated, got.n_negligible) == (4, 1)
    assert got.negligible_variance_change_max == pytest.approx(1.0)
    assert got.variance_change_max == pytest.approx(0.25)
    assert got.variance_change_at == "row 3"


def test_a_removed_row_is_counted_apart_and_out_of_the_unweighted_sums():
    stated = np.diag([1.0, 100.0, 1.0])
    got = measure_impact(stated, np.diag([1.0, 0.0, 1.0]))
    assert (got.n_rows_removed, got.variance_change_max) == (1, 0.0)
    assert [(s.stated_sd, s.corrected_sd) for s in got.sums] == [
        pytest.approx((np.sqrt(0.5), np.sqrt(0.5)))]
    weighted = measure_impact(stated, np.diag([1.0, 0.0, 1.0]), weights=[1, 1, 1])
    assert weighted.sums[0].corrected_sd < weighted.sums[0].stated_sd


def test_an_impact_needs_two_finite_matrices_of_one_shape():
    with pytest.raises(ValueError, match="shape"):
        measure_impact(np.eye(2), np.eye(3))
    with pytest.raises(ValueError, match="finite"):
        measure_impact(np.eye(2), np.array([[1.0, np.nan], [np.nan, 1.0]]))
    with pytest.raises(ValueError, match="weights"):
        measure_impact(np.eye(2), np.eye(2), weights=[1.0])


def test_a_projection_from_a_decomposition_in_hand_is_the_same():
    from kika.cov.decomposition import _robust_eigh, clip_and_rescale

    c = _random(6) - 0.3 * np.eye(6)
    c[np.diag_indices(6)] = np.abs(np.diag(c))
    values, vectors = _robust_eigh(c, label="t", verbose=False, logger=None)
    assert np.array_equal(clip_and_rescale(c)[0],
                          clip_and_rescale(c, eigvals=values, eigvecs=vectors)[0])
