"""The local polynomials a broadened table is built from."""
from dataclasses import replace

import numpy as np
import pytest

from kika.processing.doppler import (DopplerContext, DopplerOptions, SupportPolicy, broaden_curve,
                                     evaluate_broadened, prepare_curve)
from kika.processing.doppler import _panels as P
from kika.processing.doppler.core import DopplerConvergenceError, KB

OPTIONS = DopplerOptions(rtol=5e-5, atol=1e-12)
TEMPERATURE = 293.6
AWR = 56.0
H = float(np.sqrt(KB * TEMPERATURE / AWR))


def _curve():
    """1/v plus Lorentzians from far below to far above the Doppler width, with a kink and a plateau."""
    x = np.unique(np.r_[np.geomspace(1e-3, 400, 6000), *(e + g * np.sinh(np.linspace(-9, 9, 801)) / 50
                        for e, g in ((7.8, 1e-4), (60.0, 2e-2), (150.0, 1e-3), (151.0, 1.5)))])
    x = x[(x >= 1e-3) & (x <= 400)]
    y = 1 / np.sqrt(x) + sum(a / (1 + ((x - e) / g) ** 2) for e, g, a in
                             ((7.8, 1e-4, 4e4), (60.0, 2e-2, 300.0), (150.0, 1e-3, 3e3), (151.0, 1.5, 20.0)))
    y += np.clip(x - 250, 0, 50) * 0.02
    return prepare_curve(((x, y),), context=DopplerContext(AWR), source_temperature=0.0,
                         support=SupportPolicy("two_point", "constant"))


def _kernel(curve):
    def evaluate(q):
        r = evaluate_broadened(curve, q, temperature=TEMPERATURE, options=OPTIONS)
        return r.values[None], (r.kernel_error_estimates + r.tail_bounds)[None]
    return evaluate


def _samples(evaluate, low=1e-3, high=400.0, options=OPTIONS, keys=1):
    return P.PanelSamples(evaluate, low, high, H, options, keys)


def test_the_declared_error_covers_the_true_one_everywhere():
    evaluate = _kernel(_curve())
    samples = _samples(evaluate)
    samples.prepare(np.linspace(np.sqrt(1e-3), 20, 60000) ** 2)
    q = np.random.default_rng(1).uniform(np.sqrt(1e-3), 20, 30000) ** 2
    values, declared = samples(q)
    assert samples.panel_points > 0.99 * len(q)
    true, eta = evaluate(q)
    assert np.all(np.abs(values - true) <= declared + eta)
    budget = OPTIONS.table_share * (OPTIONS.atol + OPTIONS.rtol * np.abs(true))
    assert np.max(np.abs(values - true) / budget) < P.SHARE


def test_a_panel_declares_its_whole_share_however_well_it_fits():
    samples = _samples(lambda q: ((1 / np.sqrt(q))[None], np.zeros((1, len(q)))), 4.0, 16.0)
    q = np.linspace(2, 4, 40000) ** 2
    samples.prepare(q)
    values, declared = samples(q)
    budget = OPTIONS.table_share * (OPTIONS.atol + OPTIONS.rtol * values)
    assert np.max(np.abs(values * np.sqrt(q) - 1)) < 1e-13
    assert np.all(declared > 0.95 * P.SHARE * budget)


def test_a_panel_over_a_zero_crossing_fits_the_budget_at_the_zero():
    def evaluate(q):
        return (1e-3 * (np.sqrt(q) - 3.0))[None], np.zeros((1, len(q)))
    samples = _samples(evaluate, 4.0, 16.0)
    q = np.sort(np.r_[np.linspace(2.5, 3.5, 40000) ** 2, 9.0])
    samples.prepare(q)
    values, declared = samples(q)
    true = evaluate(q)[0]
    assert samples.panel_points > 0
    assert np.all(declared <= OPTIONS.table_share * (OPTIONS.atol + OPTIONS.rtol * np.abs(true)))


def test_a_few_energies_are_left_to_the_kernel():
    evaluate = _kernel(_curve())
    samples = _samples(evaluate)
    q = np.geomspace(2e-3, 300, 200)
    samples.prepare(q)
    assert len(samples.lefts) == 0
    assert np.array_equal(samples(q)[0], evaluate(q)[0])


def test_a_jump_gets_no_panel_over_it():
    def step(q):
        return np.where(q < 9.0, 1.0, 2.0)[None], np.zeros((1, len(q)))
    samples = _samples(step, 4.0, 16.0)
    q = np.linspace(2, 4, 40000) ** 2
    samples.prepare(q)
    assert len(samples.lefts) and not np.any((samples.lefts < 3) & (samples.rights > 3))
    assert np.allclose(samples(q)[0], step(q)[0], rtol=1e-12, atol=0)


def test_several_reactions_share_the_cells_and_each_must_pass():
    evaluate = _kernel(_curve())

    def both(q):
        v, e = evaluate(q)
        return np.vstack([v, 1 + np.sin(40 * np.sqrt(q) / H)[None] / 2]), np.vstack([e, np.zeros_like(e)])
    samples = _samples(both, 4.0, 5.0, keys=2)
    q = np.linspace(2, np.sqrt(5), 20000) ** 2
    samples.prepare(q)
    values, declared = samples(q)
    assert np.all(np.abs(values - both(q)[0]) <= declared + both(q)[1])


def test_a_table_of_a_positive_source_is_not_negative_below_its_edge():
    x = np.r_[1e-5, 256.0, np.linspace(256.5, 400, 300)]
    curve = prepare_curve(((x, np.clip(x - 256.0, 0, None) * 4e-8),), context=DopplerContext(114.0),
                          source_temperature=0.0, support=SupportPolicy("two_point", "constant"))
    result = broaden_curve(curve, temperature=TEMPERATURE, options=replace(OPTIONS, atol=1.7e-14))
    assert result.report["regions"][0]["polynomial_panels"] > 0
    assert np.min(result.form.ys) >= 0
    assert result.verify_table() <= 1


def test_a_negative_value_beyond_the_declared_error_is_refused():
    samples = _samples(lambda q: (np.exp(-3e4*(np.sqrt(q)-2.0)**2)[None], np.zeros((1, len(q)))), 4.0, 16.0)
    q = np.linspace(2, 4, 40000) ** 2
    samples.prepare(q)
    assert np.min(samples(q)[0]) >= 0
    samples.declared[:] = 0
    with pytest.raises(DopplerConvergenceError, match="more than it declares"):
        samples(q)


def test_a_curve_that_is_negative_keeps_its_polynomials():
    calls = []

    def evaluate(q):
        calls.append(len(q))
        return (np.sqrt(q) - 3.0)[None], np.zeros((1, len(q)))
    samples = _samples(evaluate, 4.0, 16.0)
    q = np.linspace(2, 4, 40000) ** 2
    samples.prepare(q)
    calls.clear()
    values, _ = samples(q)
    assert not calls and np.min(values) < -0.9


@pytest.mark.parametrize("options, evaluate", [
    (replace(OPTIONS, max_work_bytes=1000), None),
    (OPTIONS, DopplerConvergenceError("accuracy", "refused")),
])
def test_without_room_or_with_a_refusing_kernel_there_are_no_panels(options, evaluate):
    def refuse(q):
        raise evaluate
    samples = _samples(refuse if evaluate else _kernel(_curve()), options=options)
    samples.prepare(np.linspace(2, 4, 40000) ** 2)
    assert len(samples.lefts) == 0


def test_the_table_meets_its_tolerance_against_the_kernel_at_a_fraction_of_its_evaluations():
    result = broaden_curve(_curve(), temperature=TEMPERATURE, options=OPTIONS)
    region, = result.report["regions"]
    assert region["polynomial_panels"] > 0
    assert region["kernel_evaluations"] < region["evaluations"] / 3
    assert result.verify_table() <= 1


def _broadened_lines(held_out, monkeypatch):
    """Largest difference of the panels from 150 curves of broadened zero-width lines, over the declared error and over the budget."""
    monkeypatch.setattr(P, "HELD_OUT", np.array(held_out))
    options = DopplerOptions(rtol=5e-5, atol=1e-12)
    rng = np.random.default_rng(20261220)
    worst = np.zeros(2)
    for _ in range(150):
        h = 10**rng.uniform(-3, -1.5)
        first = max(10**rng.uniform(-1, 3), 20*h)
        centres = first + rng.uniform(-3, 63, rng.integers(1, 60))*h
        strengths = 10**rng.uniform(-9, 3, len(centres))

        def curve(q):
            u = np.sqrt(q)[:, None]
            values = 1 + (strengths*(centres/u)**2*np.exp(-((u - centres)/h)**2)).sum(axis=1)
            return values[None], 1e-14*values[None]

        q = rng.uniform(first, first + 60*h, 4000)**2
        panels = P.PanelSamples(curve, first**2, (first + 60*h)**2, h, options, 1)
        panels.prepare(q)
        values, declared = panels(q)
        assert panels.panel_points > 2000
        missed = np.abs(values - curve(q)[0])
        budget = options.table_share*(options.atol + options.rtol*curve(q)[0])
        worst = np.maximum(worst, [np.max(missed/declared), np.max(missed/budget)])
    return worst


def test_the_held_out_positions_catch_a_panel_that_misses_a_line(monkeypatch):
    declared, budget = _broadened_lines([-0.97, -0.62, 0.09, 0.71, 0.95], monkeypatch)
    assert declared < 1 and budget < 0.05
    assert _broadened_lines([0.09], monkeypatch)[1] > 1
