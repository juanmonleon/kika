"""The closed-form chord deviation of each law, against dense sampling and against its leading order."""
from __future__ import annotations

import numpy as np
import pytest

from kika.algebra import chord_error

RNG = np.random.default_rng(20261203)
T = np.linspace(0.0, 1.0, 200001)[1:-1]


def sampled_loglog(rho, b):
    d = (rho - 1.0) * T
    C = np.expm1(b * np.log(rho)) / (rho - 1.0)
    return np.abs(np.expm1(np.log1p(C * d) - b * np.log1p(d))).max()


def sampled_loglin(w):
    return np.abs((1.0 + np.expm1(w) * T) * np.exp(-w * T) - 1.0).max()


def sampled_linlog(rho, y1, y2):
    s = 1.0 + (rho - 1.0) * T
    law = y1 + (y2 - y1) * np.log1p((rho - 1.0) * T) / np.log(rho)
    chord = y1 + (y2 - y1) * T
    return (np.abs(chord - law) / np.abs(law)).max(), s


@pytest.mark.parametrize("trial", range(200))
def test_log_log_matches_dense_sampling(trial):
    rho = 1.0 + 10 ** RNG.uniform(-3, 1)
    b = RNG.uniform(-6, 6)
    y1 = 10 ** RNG.uniform(-3, 3)
    exact = chord_error(1.0, y1, rho, y1 * rho ** b, 5)
    assert exact == pytest.approx(sampled_loglog(rho, b), rel=1e-6)


@pytest.mark.parametrize("trial", range(200))
def test_log_lin_matches_dense_sampling(trial):
    w = RNG.uniform(-8, 8)
    y1 = 10 ** RNG.uniform(-3, 3)
    exact = chord_error(2.0, y1, 2.0 + RNG.uniform(0.1, 10), y1 * np.exp(w), 4)
    assert exact == pytest.approx(sampled_loglin(w), rel=1e-6)


@pytest.mark.parametrize("rho", [1.001, 1.5, 10.0, 1e4])
@pytest.mark.parametrize("ends", [(0.0, 4.0), (4.0, 0.0), (0.0, -2.0), (-3.0, 0.0)])
def test_lin_log_with_an_end_at_zero_is_exact(rho, ends):
    sampled, _ = sampled_linlog(rho, *ends)
    exact = chord_error(1.0, ends[0], rho, ends[1], 3)
    # The supremum is the limit at the zero, which the samples approach from inside.
    assert sampled <= exact <= sampled * (1 + 1e-4)


@pytest.mark.parametrize("trial", range(100))
def test_lin_log_bound_holds_and_is_tight_when_y_changes_little(trial):
    rho = 1.0 + 10 ** RNG.uniform(-3, 1)
    y1 = RNG.choice([-1.0, 1.0]) * 10 ** RNG.uniform(-2, 2)
    y2 = y1 * (1.0 + RNG.uniform(-0.9, 5.0))
    sampled, _ = sampled_linlog(rho, y1, y2)
    bound = chord_error(1.0, y1, rho, y2, 3)
    assert bound >= sampled * (1 - 1e-9)
    assert bound <= sampled * max(abs(y1), abs(y2)) / min(abs(y1), abs(y2)) * (1 + 1e-9)


@pytest.mark.parametrize("L", [1e-2, 1e-4, 1e-6])
@pytest.mark.parametrize("b", [-0.5, 0.3, 0.999, 1.001, 3.0, -2.0])
def test_small_panels_follow_the_leading_order(L, b):
    lead = abs(b * (b - 1)) * L ** 2 / 8
    assert chord_error(1.0, 1.0, np.exp(L), np.exp(b * L), 5) == pytest.approx(lead, rel=5 * L * (1 + abs(b)))
    assert chord_error(0.0, 1.0, 1.0, np.exp(L), 4) == pytest.approx(L ** 2 / 8, rel=5 * L)
    assert chord_error(1.0, 1.0, np.exp(L), 1.0 + L, 3) == pytest.approx(L ** 2 / 8, rel=5 * L)


def test_exponents_zero_and_one_and_lin_lin_have_no_deviation():
    assert chord_error([1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [7.0, 7.0, 7.0], [2.0, 14.0, 9.0], [5, 5, 2]).tolist() == [0, 0, 0]
    assert chord_error(1.0, 3.0, 5.0, 3.0, 4) == 0.0


def test_what_no_chord_can_follow_is_infinite():
    out = chord_error([1.0, 1.0, 1.0, 1.0], [1.0, 0.0, -1.0, 0.0], [2.0, 2.0, 2.0, 2.0], [0.0, 5.0, 2.0, 0.0], [5, 4, 3, 5])
    assert out.tolist() == [np.inf, np.inf, np.inf, 0.0]


@pytest.mark.parametrize("w", [-800.0, -60.0, 60.0, 800.0])
def test_a_huge_panel_overflows_to_infinity_not_nan(w):
    out = chord_error([0.0, 1.0], [1.0, 1.0], [1.0, 2.0], [np.exp(w / 2)] * 2, [4, 5])
    assert not np.isnan(out).any() and (out > 1).all()


def test_a_histogram_deviates_by_its_jump():
    assert chord_error(1.0, 2.0, 3.0, 5.0, 1) == 1.5


def test_law_6_has_no_closed_form_here():
    with pytest.raises(ValueError, match="1-5"):
        chord_error(1.0, 1.0, 2.0, 2.0, 6)
