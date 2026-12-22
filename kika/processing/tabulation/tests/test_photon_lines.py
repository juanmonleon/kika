"""Photon spectra with discrete lines, as one table with all of them and as one law for each."""
from __future__ import annotations

import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing.tabulation import PhotonLines, TabulationOptions, lineLaws, tabulateEnergy

RATIO, AWR = 0.9, 9.0
#: a line at 5 eV and one at 3 eV that the second energy leaves out, a primary of 4 eV, and a continuum from the second on
FORM = m.XYs2d(function1ds=[
    m.XYs1d(xs=[5.0, 3.0, -4.9], ys=[0.5, 0.2, 0.3], outerDomainValue=1.0),
    m.XYs1d(xs=[5.0, -5.8, 0.0, 1.0, 2.0], ys=[0.3, 0.1, 0.0, 0.6, 0.0], outerDomainValue=2.0),
    m.XYs1d(xs=[5.0, 3.0, -7.6, 0.0, 1.0, 4.0], ys=[0.04, 0.03, 0.03, 14.4 / 26, 7.2 / 26, 1.2 / 26],
            outerDomainValue=4.0)])
LINES = PhotonLines(nodes=[["a", "b", "p"], ["a", "p"], ["a", "b", "p"]], primary={"p": 4.0}, ratio=RATIO)


def _tabulated(cartesian=True):
    energy, _ = tabulateEnergy(FORM, lines=LINES, cartesian=cartesian)
    return m.Uncorrelated(angular=m.Isotropic2d(), energy=energy, label="MonteCarlo", productFrame=m.Frame.lab)


def _constants():
    return [(flag, energy) for _, flag, energy in LINES.ordered(FORM)]


def _read(tables, energy, at):
    """The cumulative of a law 4 without lines at ``at``, read by unit base between its tables."""
    outer = np.array([t.outerDomainValue for t in tables])
    i = int(np.clip(np.searchsorted(outer, energy, side="right") - 1, 0, len(outer) - 2))
    r = np.clip((energy - outer[i]) / (outer[i + 1] - outer[i]), 0.0, 1.0)
    low, high = tables[i], tables[i + 1]
    ends = [(1 - r) * low.xs[k] + r * high.xs[k] for k in (0, -1)]
    out = 0.0
    for t, w in ((low, 1 - r), (high, r)):
        x = t.xs[0] + (at - ends[0]) * (t.xs[-1] - t.xs[0]) / (ends[1] - ends[0])
        fine = np.linspace(t.xs[0], t.xs[-1], 20001)
        F = np.concatenate([[0.0], np.cumsum(np.diff(fine) * np.convolve(np.interp(fine, t.xs, t.pdf), [0.5, 0.5], "valid"))])
        out = out + w * np.interp(x, fine, F)
    return out


def test_every_table_lists_the_same_lines():
    assert [(flag, energy) for flag, energy in _constants()] == [(0, 5.0), (2, 4.0), (0, 3.0)]
    tables = _tabulated().energy.function1ds
    assert [t.numberOfDiscrete for t in tables] == [3, 3, 3]
    np.testing.assert_allclose([t.xs[:3] for t in tables], [[5, 4.9, 3], [5, 5.8, 3], [5, 7.6, 3]], rtol=1e-14)
    np.testing.assert_allclose([t.pdf[:3] for t in tables], [[.5, .3, .2], [.3, .1, 0.0], [.04, .03, .03]], atol=1e-12)
    assert all(str(t.interpolation) == "lin-lin" for t in tables[1:])
    assert all(t.xs[3] == 0.0 and t.xs[-1] == 4.0 for t in tables) and not tables[0].pdf[3:].any()


def test_lines_alone_are_a_histogram():
    energy, _ = tabulateEnergy(m.XYs2d(function1ds=[m.XYs1d(xs=[10., 5.], ys=[.25, .75], outerDomainValue=e)
                                                    for e in (1.0, 2.0)]),
                               lines=PhotonLines(nodes=[["a", "b"]] * 2, primary={}, ratio=RATIO))
    table = energy.function1ds[0]
    assert str(table.interpolation) == "flat" and table.numberOfDiscrete == 2
    np.testing.assert_allclose(table.cdf, [.25, 1.], rtol=0., atol=1e-14)


@pytest.mark.parametrize("cartesian", [True, False])
def test_one_law_for_each_line_gives_the_same_spectrum(cartesian):
    form = _tabulated(cartesian)
    laws = lineLaws(form, _constants(), AWR).weighted
    continuum = laws[0]
    assert len(continuum.functional.energy.function1ds) > 3
    assert sorted((w.functional.energy.primaryFlag, w.functional.energy.energy) for w in laws[1:]) == [(0, 3.0), (0, 5.0), (2, 4.0)]
    tables = form.energy.function1ds
    at = np.linspace(0.0, 4.0, 401)
    for energy in np.linspace(1.0, 4.0, 61):
        assert sum(w.weight.evaluate(energy) for w in laws) == pytest.approx(1.0, abs=1e-14)
        stated = _read([m.Xs_pdf_cdf1d(xs=t.xs[3:], pdf=t.pdf[3:], cdf=t.cdf[3:], outerDomainValue=t.outerDomainValue)
                        for t in tables], energy, at)
        read = continuum.weight.evaluate(energy) * _read(list(continuum.functional.energy.function1ds), energy, at)
        assert np.max(np.abs(read - stated)) < 5e-4 + 1e-6
        for law in laws[1:]:
            k = [c for _, c in _constants()].index(law.functional.energy.energy)
            assert law.weight.evaluate(energy) == pytest.approx(
                np.interp(energy, [1.0, 2.0, 4.0], [t.pdf[k] for t in tables]), abs=1e-14)


def test_a_continuum_that_vanishes_at_one_energy_keeps_the_shape_of_each_side():
    def table(x, w, e):
        return m.XYs1d(xs=[5.0, *x], ys=[1.0 - w, w / (x[1] - x[0])] + [w / (x[1] - x[0])], outerDomainValue=e)

    form = m.XYs2d(function1ds=[table([0.0, 1.0], 0.5, 1.0), m.XYs1d(xs=[5.0], ys=[1.0], outerDomainValue=2.0),
                                table([0.0, 3.0], 0.5, 3.0)])
    lines = PhotonLines(nodes=[["a"]] * 3, primary={}, ratio=RATIO)
    energy, _ = tabulateEnergy(form, lines=lines)
    laws = lineLaws(m.Uncorrelated(angular=m.Isotropic2d(), energy=energy, productFrame=m.Frame.lab), [(0, 5.0)], AWR)
    tables = laws.weighted[0].functional.energy.function1ds
    assert [t.outerDomainValue for t in tables] == [1.0, np.nextafter(2.0, 0.0), 2.0, 3.0]
    np.testing.assert_array_equal(tables[0].pdf, tables[1].pdf)
    np.testing.assert_array_equal(tables[2].pdf, tables[3].pdf)


def test_a_line_without_a_name_is_refused():
    with pytest.raises(ValueError, match="incident energies"):
        tabulateEnergy(FORM, TabulationOptions(), lines=PhotonLines(nodes=[["a"]], primary={}, ratio=RATIO))
