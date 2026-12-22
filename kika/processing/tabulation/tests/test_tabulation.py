"""The ACER-like tabulation: normalised, monotone, accurate tables."""
from __future__ import annotations

import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing.tabulation import (TabulationContext, TabulationOptions, kalbachSlope,
                                        legendreDensity, muTable, pdfTable, refine,
                                        tabulateAngular, tabulateDistribution, tabulateEnergy)


def _assertTable(table):
    assert isinstance(table, m.Xs_pdf_cdf1d)
    assert table.cdf[0] == pytest.approx(0.0, abs=1e-15) or table.numberOfDiscrete
    assert table.cdf[-1] == 1.0
    assert np.all(np.diff(table.cdf) >= -1e-15)
    assert np.all(table.pdf >= 0)


def test_refine_reaches_the_tolerance():
    options = TabulationOptions(rtol=1e-4, atol=0.0)
    x, y = refine(np.exp, [0.0, 5.0], options)
    q = np.linspace(0, 5, 10001)
    assert np.max(np.abs(np.interp(q, x, y) - np.exp(q)) / np.exp(q)) < 2e-4


def test_a_legendre_series_of_order_one_is_two_points():
    for coefficients in ([1.0], [1.0, 0.2], [1.0, 0.2, 0.0]):
        table, negative = muTable(m.Legendre(coefficients=np.array(coefficients)), TabulationOptions())
        _assertTable(table)
        assert negative == 0
        np.testing.assert_allclose(table.pdf, legendreDensity(coefficients)([-1.0, 1.0]), rtol=1e-15)


def _assertWithin(table, coefficients, tolerance):
    q = np.linspace(-1, 1, 20001)
    exact = np.maximum(legendreDensity(coefficients)(q), 0)
    exact /= np.trapezoid(exact, q)
    assert np.all(np.abs(np.interp(q, table.xs, table.pdf) - exact) <= tolerance * np.maximum(exact, 1e-6))


@pytest.mark.parametrize("coefficients", [
    [1.0, 0.5, 0.2, 0.05],
    0.7 ** np.arange(41),
    # its midpoint sits on the chord of [-1, 0]: Fe-56 elastic at 1.438 MeV, ENDF/B-VIII.1
    [1.0, -0.07297533, 0.2537618, 0.06656012, 0.005421167, 0.01914622, -0.01104767],
    [1.0, .0455164863, .00692508399, .000996352270, -.00285652874, .00111578676, .00174842263]])
def test_a_legendre_table_is_within_the_tolerance_of_its_series(coefficients):
    table, negative = muTable(m.Legendre(coefficients=np.asarray(coefficients)), TabulationOptions())
    _assertTable(table)
    assert negative == 0
    _assertWithin(table, coefficients, 1e-3)


@pytest.mark.parametrize("coefficients", [[1.0, 0.9, 0.0, -0.9], [1.0, 0.0, 0.48]])
def test_a_negative_legendre_series_gives_its_positive_part_between_its_zeros(coefficients):
    form = m.Legendre(coefficients=np.array(coefficients))
    table, negative = muTable(form, TabulationOptions())
    _assertTable(table)
    _assertWithin(table, coefficients, 1e-3)
    q = np.linspace(-1, 1, 200001)
    law = legendreDensity(coefficients)(q)
    assert negative == pytest.approx(-np.trapezoid(np.minimum(law, 0), q), rel=1e-6)
    inside = np.interp(q, table.xs, table.pdf)
    assert np.all(inside[law < 0] <= 1e-9)
    with pytest.raises(ValueError, match="negative"):
        muTable(form, TabulationOptions(negative="raise"))


def test_the_report_says_how_negative_an_angular_distribution_is():
    from types import SimpleNamespace

    said = []
    angular = m.XYs2d(function1ds=[m.Legendre(coefficients=c, outerDomainValue=e) for c, e in
                                   (([1.0, 0.0, 0.48], 1e6), ([1.0, 0.1], 2e6), ([1.0, 0.0, 0.4001], 3e6))])
    context = TabulationContext(awr=55.0, zaTarget=26056, mt=2, report=SimpleNamespace(approximated=said.append))
    tabulateDistribution(m.AngularTwoBody(angular=angular), context)
    assert len(said) == 1
    assert "at 2 incident energies, at 1 by more than 0.001" in said[0] and "at 1e+06 eV" in said[0]


def test_histogram_cdf_and_discrete_lines():
    table, _ = pdfTable([0.5, 1.0, 2.0, 3.0], [0.2, 0.3, 0.5, 0.5], histogram=True, discrete=2)
    _assertTable(table)
    assert table.numberOfDiscrete == 2
    total = 0.2 + 0.3 + 0.5 * 1.0
    assert table.pdf[0] == pytest.approx(0.2 / total)
    assert table.cdf[1] == pytest.approx(0.5 / total)


def test_angular_regions_retain_both_sides_of_a_boundary():
    low = m.XYs2d(function1ds=[m.Legendre(coefficients=np.array([1.0]), outerDomainValue=1.0),
                               m.Legendre(coefficients=np.array([1.0, 0.1]), outerDomainValue=2.0)])
    high = m.XYs2d(function1ds=[m.XYs1d(xs=[-1, 1], ys=[0.4, 0.6], outerDomainValue=2.0),
                                m.XYs1d(xs=[-1, 1], ys=[0.3, 0.7], outerDomainValue=3.0)])
    form, _ = tabulateAngular(m.Regions2d(function2ds=[low, high]))
    assert [t.outerDomainValue for t in form.function1ds] == [1.0, np.nextafter(2., -np.inf), 2.0, 3.0]
    assert form.function1ds[2].pdf[-1] == pytest.approx(0.6)
    from kika.processing.heating import _meanMu
    from kika.hdf5.distributions import encodeAngle, decodeAngle
    E = np.array([1.5, np.nextafter(2., -np.inf), 2., 2.5])
    expected = [0.05, 0.1, 1./15., 0.1]
    np.testing.assert_allclose(_meanMu(form, E), expected, rtol=0., atol=1e-6)
    decoded = decodeAngle(encodeAngle(form))
    np.testing.assert_array_equal([t.outerDomainValue for t in decoded.function1ds], [1., np.nextafter(2., -np.inf), 2., 3.])
    np.testing.assert_allclose(_meanMu(decoded, E), expected, rtol=0., atol=1e-6)


def test_evaporation_table_from_a_law():
    law = m.GeneralEvaporation(U=m.PhysicalQuantity(1e5, "eV"),
                               theta=m.XYs1d(xs=[1e5, 2e7], ys=[1e6, 1e6]),
                               g=m.XYs1d(xs=[0, 1, 5, 20], ys=[0, 1, 0.1, 0]))
    form, _ = tabulateEnergy(law)
    for table in form.function1ds:
        _assertTable(table)


@pytest.mark.parametrize("Q", [-846778.0, 48600.0])
def test_a_level_gives_the_neutron_its_centre_of_mass_energy(Q):
    form = m.AngularTwoBody(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
    out = tabulateDistribution(form, TabulationContext(awr=55.45, zaTarget=26056, mt=51, Q=Q))
    assert isinstance(out.energy, m.LevelEnergy)
    A, E = 55.45, 2.0e6
    available = E * A / (A + 1) + Q
    assert out.energy.massRatio * (E - out.energy.threshold) == pytest.approx(A / (A + 1) * available)


@pytest.mark.parametrize("awp, mass", [(3.9682, 3.9682), (None, 3.96713)])
def test_a_level_shares_the_energy_with_the_stated_mass_of_the_particle(awp, mass):
    form = m.AngularTwoBody(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
    A, Q, E = 6.95, -1.0e6, 5.0e6
    out = tabulateDistribution(form, TabulationContext(awr=A, zaTarget=4007, mt=801, Q=Q, pid="He4", awp=awp))
    available = E * A / (A + 1) + Q
    assert out.energy.massRatio * (E - out.energy.threshold) == pytest.approx((A + 1 - mass) / (A + 1) * available)


def test_kalbach_slope_is_of_order_one_and_grows_with_the_emitted_energy():
    """Kalbach's systematics for n + Fe-56 at 14 MeV: finite, of order one, and
    steeper (more forward) the more energy the neutron takes out. Not a
    comparison with OpenMC's ``kalbach_slope``, which is not a dependency."""
    value = float(kalbachSlope(14e6, 5e6, 1, 26056))
    assert value == pytest.approx(0.0, abs=10)  # finite and of order unity
    assert np.all(np.diff(kalbachSlope(14e6, np.array([1e5, 1e6, 5e6]), 1, 26056)) > 0)


def test_kalbach_mann_gets_a_slope_on_f_grid():
    f = m.XYs2d(function1ds=[m.XYs1d(xs=[0, 1e6, 2e6], ys=[0, 1e-6, 0], outerDomainValue=1e7)])
    r = m.XYs2d(function1ds=[m.XYs1d(xs=[0, 1e6, 2e6], ys=[0.1, 0.2, 0.3], outerDomainValue=1e7)])
    out = tabulateDistribution(m.KalbachMann(f=f, r=r), TabulationContext(
        awr=55.45, zaTarget=26056, mt=91, zaEmitted=1))
    assert len(out.a.function1ds[0]) == len(out.f.function1ds[0]) == 3
    _assertTable(out.f.function1ds[0])


def test_energy_angular_legendre_becomes_mc():
    surface = m.XYs2d(function1ds=[
        m.Legendre(coefficients=np.array([0.0, 0.0]), outerDomainValue=0.0),
        m.Legendre(coefficients=np.array([2e-6, 1e-6]), outerDomainValue=1e6),
        m.Legendre(coefficients=np.array([0.0, 0.0]), outerDomainValue=2e6)], outerDomainValue=1e7)
    out = tabulateDistribution(m.EnergyAngular(xys3d=m.XYs3d(function2ds=[surface])),
                               TabulationContext(awr=55.45, zaTarget=26056, mt=91))
    assert isinstance(out, m.EnergyAngularMC)
    _assertTable(out.energy.function1ds[0])
    for t in out.energyAngular.function2ds[0].function1ds:
        _assertTable(t)


@pytest.mark.parametrize("inE, inMu", [("flat", "linlin"), ("linlin", "linlin"), ("flat", "flat")])
def test_angle_energy_keeps_the_laws_the_evaluation_states(inE, inMu):
    lawE, lawMu = m.Interpolation[inE], m.Interpolation[inMu]
    mu, x = [-1.0, 0.5, 1.0], [([0.0, 1.0, 4.0], [0.3, 0.1, 0.0]), ([0.0, 2.0, 5.0], [0.1, 0.4, 0.0]),
                               ([0.0, 1.0, 5.0], [0.6, 0.2, 0.0])]
    surface = m.XYs2d(function1ds=[m.XYs1d(xs=a, ys=b, interpolation=lawE, outerDomainValue=c)
                                   for c, (a, b) in zip(mu, x)], interpolation=lawMu, outerDomainValue=1e6)
    form = m.AngularEnergy(xys3d=m.XYs3d(function2ds=[surface]), productFrame=m.Frame.lab)
    out = tabulateDistribution(form, TabulationContext(awr=8.93, zaTarget=4009, mt=16))
    table = out.energy.function1ds[0]
    _assertTable(table)
    assert table.interpolation == lawE

    e = (np.arange(50000) + 0.5) * 1e-4
    joint = np.array([np.where(e < a[-1], np.asarray(b)[np.searchsorted(a, e, side="right") - 1], 0.0)
                      if inE == "flat" else np.interp(e, a, b, right=0.0) for a, b in x])
    c = -1.0 + (np.arange(2000) + 0.5) * 1e-3
    row = (np.searchsorted(mu, c, side="right") - 1)
    weights = np.zeros((2, 3))
    for k, factor in enumerate((np.ones_like(c), c)):
        part = np.zeros_like(c) if inMu == "flat" else (c - np.take(mu, row)) / (np.take(mu, row + 1) - np.take(mu, row))
        np.add.at(weights[k], row, factor * (1 - part))
        np.add.at(weights[k], row + 1, factor * part)
    spectrum = weights[0] @ joint
    grid, cdf = np.asarray(table.xs), np.asarray(table.cdf)
    expected = np.interp(grid, np.r_[0.0, e + 5e-5], np.r_[0.0, np.cumsum(spectrum)] / spectrum.sum())
    np.testing.assert_allclose(cdf, expected, atol=1e-6)
    if inE == "flat":
        cosine = [np.sum(0.5 * (t.xs[1:] + t.xs[:-1]) * np.diff(t.cdf)) if inMu == "flat" else
                  np.sum(np.diff(t.xs) * (t.pdf[:-1] * (2 * t.xs[:-1] + t.xs[1:]) + t.pdf[1:] * (t.xs[:-1] + 2 * t.xs[1:])) / 6)
                  for t in out.energyAngular.function2ds[0].function1ds]
        assert np.sum(np.diff(cdf) * cosine[:-1]) == pytest.approx(np.sum(weights[1] @ joint) / spectrum.sum(), abs=2e-6)


def _sampledJoint(spectrum, tables, energies, cosines):
    """The cumulative in energy and cosine of what a reader draws: the cosine table of the nearer node."""
    x, p, c = np.asarray(spectrum.xs), np.asarray(spectrum.pdf), np.asarray(spectrum.cdf)
    histogram = str(spectrum.interpolation) == "flat"
    given = np.array([_cumulativeAt(t, cosines) for t in tables])
    out = np.zeros((len(energies), len(cosines)))
    for i in range(len(x) - 1):
        u = np.clip(energies - x[i], 0.0, x[i + 1] - x[i])
        reached = p[i] * u if histogram else p[i] * u + (p[i + 1] - p[i]) * u ** 2 / 2 / (x[i + 1] - x[i])
        near = reached if histogram else np.minimum(reached, (c[i + 1] - c[i]) / 2)
        out += near[:, None] * given[i] + (reached - near)[:, None] * given[i + 1]
    return out


def _cumulativeAt(table, q):
    x, p, c = np.asarray(table.xs), np.asarray(table.pdf), np.asarray(table.cdf)
    i = np.clip(np.searchsorted(x, q, side="right") - 1, 0, len(x) - 2)
    slope = 0.0 if str(table.interpolation) == "flat" else (p[i + 1] - p[i]) / (x[i + 1] - x[i])
    return c[i] + p[i] * (q - x[i]) + slope * (q - x[i]) ** 2 / 2


ENERGIES = np.linspace(0.0, 1.0e6, 801)
COSINES = np.linspace(-1.0, 1.0, 41)


def _statedJoint(density):
    """The cumulative of ``density(energy, cosine)`` at ENERGIES and COSINES, by Gauss quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(3)
    e = (ENERGIES[:-1, None] + np.diff(ENERGIES)[:, None] * (1 + nodes) / 2)
    q = (COSINES[:-1, None] + np.diff(COSINES)[:, None] * (1 + nodes) / 2)
    cells = np.einsum("aibj,i,j->ab", density(e[:, :, None, None], q[None, None]), weights, weights)
    total = np.zeros((len(ENERGIES), len(COSINES)))
    total[1:, 1:] = np.cumsum(np.cumsum(cells, axis=0), axis=1)
    return total / total[-1, -1]


def test_a_series_in_the_outgoing_energy_keeps_the_joint_distribution():
    x = np.array([0.0, 2.0e5, 4.0e5, 1.0e6])
    c = np.array([[0.0, 0.0, 0.0], [2.0, 0.2, 0.1], [1.0, 0.5, 0.2], [0.0, 0.0, 0.0]])
    surface = m.XYs2d(function1ds=[m.Legendre(coefficients=row, outerDomainValue=e) for e, row in zip(x, c)],
                      outerDomainValue=2e6)
    form = m.EnergyAngular(xys3d=m.XYs3d(function2ds=[surface]), productFrame=m.Frame.centerOfMass)
    out = tabulateDistribution(form, TabulationContext(awr=55.0, zaTarget=26056, mt=91))
    spectrum, tables = out.energy.function1ds[0], out.energyAngular.function2ds[0].function1ds
    assert len(spectrum.xs) == len(tables) > len(x)
    at = lambda e, q: sum((2 * l + 1) / 2 * np.interp(e, x, c[:, l]) * np.polynomial.legendre.legval(q, np.eye(3)[l])  # noqa: E731
                          for l in range(3))
    np.testing.assert_allclose(_sampledJoint(spectrum, tables, ENERGIES, COSINES), _statedJoint(at), atol=6e-4)


def test_a_kalbach_histogram_keeps_the_joint_distribution():
    from kika.processing.tabulation import kalbachSlope

    x, f, r = [0.0, 3.0e5, 1.0e6], [1.0, 2.0, 0.0], [0.1, 0.8, 0.8]
    law = m.Interpolation.flat
    f2, r2 = (m.XYs2d(function1ds=[m.XYs1d(xs=x, ys=y, interpolation=law, outerDomainValue=1.4e7)]) for y in (f, r))
    out = tabulateDistribution(m.KalbachMann(f=f2, r=r2, a=None, productFrame=m.Frame.centerOfMass),
                               TabulationContext(awr=92.1, zaTarget=41093, mt=91))
    spectrum, a, r = out.f.function1ds[0], out.a.function1ds[0], out.r.function1ds[0]
    q = np.linspace(-1.0, 1.0, 2001)
    shape = lambda slope, part, mu: slope / 2 / np.sinh(slope) * (np.cosh(slope * mu) + part * np.sinh(slope * mu))  # noqa: E731
    tables = [m.Xs_pdf_cdf1d(xs=q, pdf=p, cdf=np.r_[0.0, np.cumsum((p[1:] + p[:-1]) / 2 * np.diff(q))])
              for p in (shape(s, k, q) for s, k in zip(a.ys, r.ys))]
    at = lambda e, mu: np.where(e < x[1], f[0], f[1]) * shape(kalbachSlope(1.4e7, e, 1, 41093), np.where(e < x[1], 0.1, 0.8), mu)  # noqa: E731
    np.testing.assert_allclose(_sampledJoint(spectrum, tables, ENERGIES, COSINES), _statedJoint(at), atol=6e-4)


def test_a_negative_correlated_density_is_reported():
    surface = m.XYs2d(function1ds=[m.Legendre(coefficients=[1.0, 0.6], outerDomainValue=e) for e in (0.0, 1.0e6)],
                      outerDomainValue=2e6)
    form = m.EnergyAngular(xys3d=m.XYs3d(function2ds=[surface]), productFrame=m.Frame.centerOfMass)
    report = m.ConversionReport()
    tabulateDistribution(form, TabulationContext(awr=55.0, zaTarget=26056, mt=91, report=report))
    assert "distribution in energy and cosine is negative somewhere at 1 incident energies" in str(report)


def test_angular_boundary_coordinates_match_openmc_lower_bound_without_source_edits():
    low = m.XYs2d(function1ds=[m.Legendre(coefficients=[1.], outerDomainValue=1.),
                              m.Legendre(coefficients=[1., .1], outerDomainValue=2.)])
    high = m.XYs2d(function1ds=[m.Legendre(coefficients=[1., .2], outerDomainValue=2.),
                               m.Legendre(coefficients=[1., .3], outerDomainValue=3.)])
    source = m.Regions2d(function2ds=[low, high])
    converted, _ = tabulateAngular(source)
    energies = np.array([t.outerDomainValue for t in converted.function1ds])
    assert np.all(np.diff(energies) > 0)
    assert low.function1ds[-1].outerDomainValue == 2.
    assert high.function1ds[0].outerDomainValue == 2.
    from kika.processing.heating import _meanMu
    means = _meanMu(converted, energies)
    probes = np.array([1.5, np.nextafter(2., -np.inf), 2., np.nextafter(2., np.inf), 2.5])
    # OpenMC 0.16 get_energy_index / lower_bound_index, including exact-node
    # selection; this arithmetic differs from np.interp on repeated energies.
    ids = np.maximum(np.searchsorted(energies, probes, side='left') - 1, 0)
    fraction = (probes - energies[ids]) / (energies[ids + 1] - energies[ids])
    sampled_mean = (1-fraction)*means[ids] + fraction*means[ids+1]
    np.testing.assert_allclose(sampled_mean, _meanMu(converted, probes), atol=1e-14, rtol=0.)
    np.testing.assert_allclose(sampled_mean, [.05, .1, .2, .2, .25], atol=1e-5, rtol=0.)


def test_mixed_histogram_retains_lines_mass_and_two_continuum_moments():
    source = m.XYs2d(function1ds=[m.XYs1d(xs=[10., 0., 2.], ys=[.2, 0., .8], outerDomainValue=15.)])
    converted, _ = tabulateEnergy(source, discrete=[1])
    table = converted.function1ds[0]
    assert str(table.interpolation) == "flat" and table.numberOfDiscrete == 1
    assert table.pdf[0] == pytest.approx(.2, abs=1e-14)
    from kika.processing.heating import _expect
    assert _expect(table, lambda x: x) == pytest.approx(2.+.8*4/3, abs=1e-12)
    assert _expect(table, lambda x: x*x) == pytest.approx(20.+.8*2., abs=1e-12)
    q = np.linspace(0., 2., 10001)
    assert np.max(abs(np.interp(q, table.xs[1:], table.cdf[1:]) - (.2+.2*q*q))) <= TabulationOptions().mixedCdfAtol
    assert len(table.xs) <= TabulationOptions().maxPoints


def test_mixed_histogram_is_a_projection_maxpoints_does_not_drop():
    # The projection's size is set by mixedCdfAtol; capping it at maxPoints
    # dropped whole products (Pu-242's MF6 capture photons, ENDF/B-VIII.1).
    source = m.XYs2d(function1ds=[m.XYs1d(xs=[10., 0., 2.], ys=[.2, 0., .8], outerDomainValue=15.)])
    options = TabulationOptions(maxPoints=100)
    converted, _ = tabulateEnergy(source, options, discrete=[1])
    table = converted.function1ds[0]
    assert len(table.xs) > options.maxPoints
    q = np.linspace(0., 2., 10001)
    assert np.max(abs(np.interp(q, table.xs[1:], table.cdf[1:]) - (.2+.2*q*q))) <= options.mixedCdfAtol
    reference, _ = tabulateEnergy(source, discrete=[1])
    np.testing.assert_array_equal(table.xs, reference.function1ds[0].xs)


def test_mixed_single_histogram_panel_gets_a_transport_safe_second_panel():
    source = m.XYs2d(function1ds=[m.XYs1d(xs=[10., 1., 3.], ys=[.2, .4, .4],
        interpolation=m.Interpolation.flat, outerDomainValue=15.)])
    converted, _ = tabulateEnergy(source, discrete=[1])
    table = converted.function1ds[0]
    np.testing.assert_array_equal(table.xs, [10., 1., 2., 3.])
    np.testing.assert_allclose(table.cdf, [.2, .2, .6, 1.], rtol=0., atol=1e-14)


def test_pure_lines_do_not_enter_the_continuum_interpolation_branch():
    source = m.XYs2d(function1ds=[m.XYs1d(xs=[10., 5.], ys=[.25, .75], outerDomainValue=15.)])
    converted, _ = tabulateEnergy(source, discrete=[2])
    table = converted.function1ds[0]
    assert str(table.interpolation) == "flat" and table.numberOfDiscrete == 2
    np.testing.assert_array_equal(table.xs, [10., 5.])
    np.testing.assert_allclose(table.cdf, [.25, 1.], rtol=0., atol=1e-14)


@pytest.mark.parametrize("value", [0., -1., float("nan"), float("inf")])
def test_mixed_cdf_tolerance_is_validated(value):
    with pytest.raises(ValueError, match="mixed CDF tolerance"):
        TabulationOptions(mixedCdfAtol=value)



def test_repeated_joint_angles_are_cached_with_independent_mutable_arrays(monkeypatch):
    from kika.processing.tabulation import correlated as C
    from kika.processing.tabulation.tables import TabulationOptions
    from kika.nuclear_data import model as m
    real=C.muTable;calls=[]
    def spy(*args,**kwargs):calls.append(1);return real(*args,**kwargs)
    monkeypatch.setattr(C,"muTable",spy)
    surfaces=[]
    for E in (10.,20.):
        surfaces.append(m.XYs2d(function1ds=[m.Legendre(coefficients=np.array([1.,.1]),outerDomainValue=x) for x in (0.,1.)],outerDomainValue=E))
    form=m.EnergyAngular(xys3d=m.XYs3d(function2ds=surfaces),productFrame=m.Frame.centerOfMass)
    result,_=C.tabulateEnergyAngular(form,TabulationOptions())
    tables=[t for surface in result.energyAngular.function2ds for t in surface.function1ds]
    assert len(calls)==1
    for t in tables[1:]:
        np.testing.assert_array_equal(t.pdf,tables[0].pdf)
        assert not np.shares_memory(t.pdf,tables[0].pdf)
    old=tables[1].pdf.copy();tables[0].pdf[0]+=1
    np.testing.assert_array_equal(tables[1].pdf,old)
