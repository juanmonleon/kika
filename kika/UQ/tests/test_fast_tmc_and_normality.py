"""fastTMC, the normality tests and the sandwich module's logging.

Defects found while documenting kika.UQ (11-oct-2026): a summary table that
failed when a tally had mean 0, relative uncertainties with the sign of the
mean, an Anderson-Darling "p-value" that was a critical value, and a
``logging.basicConfig`` run at import.
"""
import logging
import subprocess
import sys

import numpy as np
import pytest

from kika.UQ.convergence import convergence_analysis
from kika.UQ.fastTMC import create_summary_table, fastTMC, fastTMC_batch
from kika.UQ.normality import anderson_darling_normal_p_value, normality_tests


def _samples(mean, n=200, seed=0):
    rng = np.random.default_rng(seed)
    return mean + 0.05 * abs(mean) * rng.standard_normal(n), np.full(n, 0.01)


def test_a_negative_response_has_a_positive_relative_uncertainty():
    y, sig = _samples(-2.0)
    result = fastTMC(y_val=y, y_sigma=sig, n_bootstrap=50, random_seed=1, verbose=False)
    assert result["percent_unc_observed"] > 0 and result["percent_unc_nuclear_data"] > 0
    assert result["is_reliable"]
    lo, hi = result["ci"]["percent_unc_observed"]
    assert 0 < lo < hi
    positive = fastTMC(y_val=-y, y_sigma=sig, n_bootstrap=50, random_seed=1, verbose=False)
    assert result["percent_unc_observed"] == pytest.approx(positive["percent_unc_observed"])


def test_without_sigmas_nothing_is_called_nuclear_data():
    """No per-sample sigma, no decomposition: NaN, not a zero that reads as "none"."""
    y, _ = _samples(1.0)
    result = fastTMC(y_val=y, n_bootstrap=50, random_seed=1, verbose=False)
    assert result["percent_unc_observed"] > 0
    assert np.isnan(result["percent_unc_nuclear_data"])
    assert np.isnan(result["percent_unc_statistical"])
    assert all(np.isnan(result["ci"]["percent_unc_nuclear_data"]))


def test_zero_sigmas_give_the_whole_spread_to_nuclear_data():
    y, _ = _samples(1.0)
    result = fastTMC(y_val=y, y_sigma=np.zeros_like(y), n_bootstrap=50, random_seed=1,
                     verbose=False)
    assert result["percent_unc_statistical"] == 0.0
    assert result["percent_unc_nuclear_data"] == pytest.approx(result["percent_unc_observed"])


def test_the_summary_table_skips_a_zero_mean_without_failing():
    good = fastTMC(*_samples(1.0), n_bootstrap=20, random_seed=1, verbose=False)
    zero = dict(good, mean_tally=0.0)
    table = create_summary_table({"keff": good, "empty": zero})
    assert list(table.index) == ["keff"]


@pytest.mark.parametrize("critical,level", [(0.631, 0.10), (0.752, 0.05), (1.035, 0.01)])
def test_the_anderson_darling_p_value_meets_the_tabulated_critical_values(critical, level):
    assert anderson_darling_normal_p_value(critical, 10 ** 6) == pytest.approx(level, abs=2e-3)


def test_the_anderson_darling_decision_follows_alpha():
    rng = np.random.default_rng(3)
    y = rng.standard_normal(400)
    ad = {a: next(r for r in normality_tests(y, alpha=a) if r["test_name"] == "Anderson-Darling")
          for a in (0.01, 0.99)}
    p = ad[0.01]["p_value"]
    assert 0.0 <= p <= 1.0 and p == ad[0.99]["p_value"]
    assert ad[0.01]["is_normal"] == (p > 0.01) and ad[0.99]["is_normal"] == (p > 0.99)


def test_importing_the_sandwich_leaves_the_root_logger_alone():
    code = ("import logging; import kika.UQ.sandwich; "
            "r = logging.getLogger(); print(len(r.handlers), r.level)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out == ["0", str(logging.WARNING)]


def _replicates_one_by_one(y, sig, n_bootstrap, rng):
    """The bootstrap as its definition reads: resample, then recompute each quantity."""
    rows = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(y), size=len(y))
        mean, var = y[idx].mean(), y[idx].var(ddof=1)
        nuclear = max(var - np.mean((sig[idx] * y[idx]) ** 2), 0.0)
        rows.append([mean, 100 * np.sqrt(var) / abs(mean), 100 * np.sqrt(nuclear) / abs(mean)])
    return np.array(rows).T


QUANTITIES = ("mean_tally", "percent_unc_observed", "percent_unc_nuclear_data")


@pytest.mark.parametrize("mean", [3e-9, -2.0])
def test_the_bootstrap_is_the_one_of_its_definition(mean, monkeypatch):
    y, sig = _samples(mean, n=60)
    expected = _replicates_one_by_one(y, sig, 200, np.random.default_rng(4))
    monkeypatch.setattr("kika.UQ._bootstrap._BLOCK_ELEMENTS", 60 * 37)  # several blocks
    result = fastTMC(y_val=y, y_sigma=sig, n_bootstrap=200, random_seed=4, verbose=False)
    for name, values in zip(QUANTITIES, expected):
        np.testing.assert_allclose(result["bootstrap"][name], values, rtol=1e-11)


def test_a_batch_gives_what_each_response_gives_alone(monkeypatch):
    responses = [_samples(m, n=n, seed=i) for i, (m, n) in
                 enumerate([(1.0, 50), (-3.0, 50), (2e-8, 50), (5.0, 31), (1e4, 50), (7.0, 50)])]
    responses[2] = (responses[2][0], None)
    responses.append((np.full(50, 0.3), np.full(50, 0.01)))
    monkeypatch.setattr(sys.modules["kika.UQ.fastTMC"], "_BATCH_REPLICATES", 4 * 100)  # two chunks
    batch = fastTMC_batch(responses, n_bootstrap=100, random_seed=2)
    for (y, sig), together in zip(responses, batch, strict=True):
        alone = fastTMC(y_val=y, y_sigma=sig, n_bootstrap=100, random_seed=2, verbose=False)
        assert set(alone) - set(together) == {"bootstrap"}
        for name in set(together) - {"ci"}:
            assert together[name] == alone[name] or np.isnan(together[name]) and np.isnan(alone[name])
        for name in QUANTITIES:
            np.testing.assert_allclose(together["ci"][name], alone["ci"][name], rtol=1e-11)


def test_the_convergence_curve_resamples_each_prefix_in_turn():
    y, sig = _samples(-2.0, n=25)
    rng = np.random.default_rng(6)
    for point in convergence_analysis(y, sig, n_bootstrap=80, random_seed=6):
        n = point["n"]
        mean, observed, nuclear = _replicates_one_by_one(y[:n], sig[:n], 80, rng)
        for prefix, values in (("mean", mean), ("unc", observed), ("nd_unc", nuclear)):
            np.testing.assert_allclose(
                [point[f"{prefix}_ci_lower"], point[f"{prefix}_ci_upper"]],
                np.percentile(values, [2.5, 97.5]), rtol=1e-9, atol=1e-9)
