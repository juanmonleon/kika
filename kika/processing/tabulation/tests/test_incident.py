"""What a code that reads between incident energies by unit base finds in the tables, against the evaluation's law."""
from __future__ import annotations

import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing.tabulation import TabulationContext, TabulationOptions, tabulateAngular, tabulateDistribution

FLAT, LINLIN, LINLOG = m.Interpolation.flat, m.Interpolation.linlin, m.Interpolation.linlog
UNIT = m.InterpolationQualifier.unitBase


def _spectra(tables, law, qualifier=None, inner=LINLIN):
    return m.XYs2d(function1ds=[m.XYs1d(xs=x, ys=y, interpolation=inner, outerDomainValue=e) for e, x, y in tables],
                   interpolation=law, interpolationQualifier=qualifier)


def _cumulative(table, x):
    xs, p = table.xs, table.pdf
    i = np.clip(np.searchsorted(xs, x, "right") - 1, 0, len(xs) - 2)
    d = np.clip(x - xs[i], 0.0, xs[i + 1] - xs[i])
    width = np.where(xs[i + 1] > xs[i], xs[i + 1] - xs[i], 1.0)
    slope = 0.0 if table.interpolation == FLAT else (p[i + 1] - p[i]) / width
    return np.where(x < xs[0], 0.0, table.cdf[i] + p[i] * d + slope * d * d / 2)


def _read(form, E, x):
    """The cumulative at E: one of the two tables, linearly in E, its energies scaled between the ends of both."""
    e = form.outerDomainValues
    i = int(np.clip(np.searchsorted(e, E, "right") - 1, 0, len(e) - 2))
    a, b = form.function1ds[i], form.function1ds[i + 1]
    r = (E - e[i]) / (e[i + 1] - e[i])
    lo, hi = (u + r * (v - u) for u, v in ((a.xs[0], b.xs[0]), (a.xs[-1], b.xs[-1])))
    return sum(w * _cumulative(t, t.xs[0] + (x - lo) * (t.xs[-1] - t.xs[0]) / (hi - lo)) for t, w in ((a, 1 - r), (b, r)))


def _tabulated(energy, pid="photon", **context):
    form = m.Uncorrelated(angular=m.Isotropic2d(), energy=energy, productFrame=m.Frame.lab)
    return tabulateDistribution(form, TabulationContext(awr=55.0, zaTarget=26056, mt=91, pid=pid, **context)).energy


def test_a_constant_law_repeats_the_table_just_below_the_next_energy():
    form = _tabulated(_spectra([(1e6, [0, 1e6], [1, 1]), (2e6, [0, 4e6], [1, 0]), (3e6, [0, 1e6], [0, 1])], FLAT))
    assert list(form.outerDomainValues) == [1e6, np.nextafter(2e6, 0), 2e6, np.nextafter(3e6, 0), 3e6]
    assert form.interpolation == LINLIN
    x = np.linspace(0, 4e6, 41)
    np.testing.assert_allclose(_read(form, 1.9e6, x), np.minimum(x / 1e6, 1.0), atol=1e-12)


@pytest.mark.parametrize("span", [1.5, 1e3, 1e9])
def test_a_law_in_the_logarithm_of_the_energy_is_kept_between_the_energies(span):
    series = [[1.0, 0.0, 0.0], [1.0, 0.6, 0.2]]
    form = m.XYs2d(function1ds=[m.Legendre(coefficients=c, outerDomainValue=e) for c, e in zip(series, (1.0, span))],
                   interpolation=LINLOG)
    tables, _ = tabulateAngular(form)
    mu = np.linspace(-1, 1, 201)
    for E in np.geomspace(1.0, span, 50)[1:-1]:
        t = np.log(E) / np.log(span)
        ends = [tables.function1ds[0], tables.function1ds[-1]]
        stated = (1 - t) * _cumulative(ends[0], mu) + t * _cumulative(ends[1], mu)
        assert np.max(np.abs(_read(tables, E, mu) - stated)) < 5e-4
    assert len(tables.function1ds) < 60


@pytest.mark.parametrize("pid, fileSix, shared", [("n", False, True), ("n", True, False), ("photon", True, True),
                                                  ("H1", True, False)])
def test_a_particle_of_file_6_with_int_2_is_read_by_unit_base(pid, fileSix, shared):
    form = _tabulated(_spectra([(1e6, [0, 1e6], [1, 1]), (3e6, [0, 6e6], [1, 1])], LINLIN), pid, fileSix=fileSix)
    assert form.function1ds[0].xs[-1] == (6e6 if shared else 1e6)


@pytest.mark.parametrize("inner", [FLAT, LINLIN])
def test_a_fixed_outgoing_energy_is_what_a_reader_by_unit_base_finds(inner):
    first, second = (1e6, [1e5, 5e5, 1e6], [1, 3, 1]), (3e6, [0, 2e6, 6e6], [2, 1, 1])
    form = _tabulated(_spectra([first, second], LINLIN, inner=inner))
    alone = [_tabulated(_spectra([t, (t[0] + 1, *t[1:])], LINLIN, UNIT, inner)).function1ds[0] for t in (first, second)]
    x = np.linspace(0, 6e6, 601)
    for r in (0.0, 0.3, 0.9):
        stated = (1 - r) * np.where(x > 1e6, 1.0, _cumulative(alone[0], np.minimum(x, 1e6))) + r * _cumulative(alone[1], x)
        np.testing.assert_allclose(_read(form, 1e6 + r * 2e6, x), stated, atol=1e-12)


def test_a_charged_particle_keeps_its_range():
    tables = [(1e6, [0, 1e6], [1, 1]), (3e6, [0, 6e6], [1, 1])]
    form = _tabulated(_spectra(tables, LINLIN), pid="H1")
    assert [t.xs[-1] for t in form.function1ds] == [1e6, 6e6]


def test_a_madland_nix_spectrum_is_kept_at_and_between_its_energies():
    ev = lambda value: m.PhysicalQuantity(value=value, unit="eV")  # noqa: E731
    law = m.MadlandNix(EFL=ev(1.0e6), EFH=ev(5.5e5),
                       T_M=m.XYs1d(xs=[1e-5, 5e6, 2e7], ys=[9.6e5, 1.1e6, 1.5e6], interpolation=LINLIN))
    form = _tabulated(law, pid="n")
    assert 3 < len(form.function1ds) < 60
    for E in (1e-5, 1e6, 3.3e6, 1.1e7, 2e7):
        x = np.linspace(0, 4e7, 80001)
        p = law.evaluate(E, x)
        stated = np.concatenate([[0.0], np.cumsum(np.diff(x) * (p[1:] + p[:-1]) / 2)])
        read = np.minimum(_read(form, E, np.minimum(x, form.function1ds[0].xs[-1])), 1.0)
        assert np.max(np.abs(read - stated)) < 6e-4
    table = form.function1ds[0]
    middle = np.sqrt(table.xs[1:-1] * table.xs[2:])
    exact = law.evaluate(1e-5, middle)
    on = exact > 5e-9 * exact.max()
    assert np.max(np.abs(np.interp(middle, table.xs, table.pdf)[on] / exact[on] - 1)) < 1e-3


def test_a_law_without_tables_is_refused():
    tables = [(1e6, [0, 1e6], [1, 1]), (2e6, [0, 4e6], [1, 0])]
    points = m.InterpolationQualifier.correspondingPoints
    with pytest.raises(ValueError, match="INT=14"):
        _tabulated(_spectra(tables, m.Interpolation.loglin, points))
