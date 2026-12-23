"""Thinning rows on one grid keeps every dropped point within the tolerance."""
import numpy as np
import pytest

from kika.algebra import thin_common_grid
import kika.algebra.thin as thin


def test_every_row_is_reproduced_at_every_dropped_point():
    x = np.geomspace(1e-5, 2e7, 20001)
    ys = np.vstack([1 / np.sqrt(x) + 1, np.where(x > 1e6, (x - 1e6) / 1e6, 0.0), 3 + np.sin(np.log(x))])
    kept = thin_common_grid(x, ys, rtol=1e-3, atol=1e-12)
    assert kept[0] == 0 and kept[-1] == len(x) - 1
    assert len(kept) < len(x) // 10
    for y in ys:
        back = np.interp(x, x[kept], y[kept])
        assert np.all(np.abs(back - y) <= 1e-3 * np.abs(y) + 1e-12)


def test_mandatory_points_stay_and_values_are_untouched():
    x = np.linspace(0, 1, 101)
    ys = np.vstack([x])
    kept = thin_common_grid(x, ys, keep=[37, 50])
    assert set([0, 37, 50, 100]) <= set(kept)
    assert list(kept) == [0, 37, 50, 100]


def test_a_kink_is_kept():
    x = np.linspace(-1, 1, 201)
    kept = thin_common_grid(x, np.abs(x)[None, :], rtol=1e-6)
    assert 100 in kept


def test_a_per_point_tolerance_is_the_tolerance_of_the_chord_that_starts_there():
    x = np.geomspace(1e-3, 10.0, 20001)
    y = 1 / np.sqrt(x)
    rtol = np.where(x < 1.0, 2e-4, 1e-3)
    kept = thin_common_grid(x, y[None, :], rtol=rtol)
    back = np.interp(x, x[kept], y[kept])
    left = kept[np.searchsorted(kept, np.arange(len(x)), side="right") - 1]
    error = np.abs(back - y) / y
    assert np.all(error <= rtol[left])
    # the loose chords use more than the tight tolerance, so the tight one is what holds
    assert error[x[left] >= 1.0].max() > 2e-4


def test_rows_that_start_late_thin_as_if_every_row_were_tested():
    """Rows at zero are left out of the test of a chord; the points kept are those of the rows with a floor under them."""
    x = np.linspace(0.0, 10.0, 4001)
    rows = np.array([np.sin(x) + 2, *(np.where(x > s, (x - s) ** 2, 0.0) for s in (1.0, 4.0, 4.0005, 9.9)), 0 * x])
    kept = thin_common_grid(x, rows, rtol=1e-3, atol=1e-6)
    for i, j in zip(kept[:-1], kept[1:]):
        t = (x[i:j + 1] - x[i]) / (x[j] - x[i])
        chord = rows[:, i:i + 1] + (rows[:, j:j + 1] - rows[:, i:i + 1]) * t
        assert np.all(np.abs(chord - rows[:, i:j + 1]) <= 1e-3 * np.abs(rows[:, i:j + 1]) + 1e-6)
    order = [5, 3, 0, 4, 2, 1]
    assert np.array_equal(kept, thin_common_grid(x, rows[order], rtol=1e-3, atol=1e-6))


@pytest.mark.skipif(thin._native is None, reason="compiled thinning kernel not built")
def test_the_compiled_sweep_keeps_the_points_the_python_one_keeps(monkeypatch):
    rng = np.random.default_rng(1)
    for trial in range(600):
        n, rows = int(rng.integers(3, 300)), int(rng.integers(1, 6))
        x = np.sort(rng.uniform(0, 10, n))
        if trial % 3 == 0:
            x[rng.integers(1, n - 1, 3)] = x[rng.integers(1, n - 1, 3)]
            x.sort()
        ys = np.cumsum(rng.normal(0, 1, (rows, n)), axis=1) + rng.uniform(-1, 5, (rows, 1))
        if trial % 4 == 0:
            ys[:, :rng.integers(0, n)] = 0.0
        if trial % 7 == 0:
            ys[0, rng.integers(0, n)] = np.nan
        rtol = rng.uniform(1e-4, 1e-1, n) if trial % 2 else 1e-2
        atol = rng.uniform(0, 1e-2, rows) if trial % 5 else 0.0
        keep = rng.integers(0, n, 2).tolist() if trial % 3 else None
        compiled = thin_common_grid(x, ys, rtol=rtol, atol=atol, keep=keep)
        with monkeypatch.context() as m:
            m.setattr(thin, "_native", None)
            python = thin_common_grid(x, ys, rtol=rtol, atol=atol, keep=keep)
        assert compiled.dtype == python.dtype and np.array_equal(compiled, python)
