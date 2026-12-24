"""Products of an incident photon stated in the centre of mass, against a cloud of them sent to the laboratory."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad

from kika.nuclear_data import model as m
from kika.processing.kinematics import NEUTRON_REST_ENERGY
from kika.processing.tabulation import TabulationContext, TabulationOptions, tabulateDistribution
from kika.processing.tabulation import boosted
from kika.processing.tabulation.check import TableCheckError, TableChecks, checkBoosted, checkBoostedBetween
from kika.processing.tabulation.boosted import KalbachLaw, LegendreLaw, TwoBodyLaw, TwoBodyProduct, tabulateBoosted, twoBodyLaws
from kika.processing.tabulation.distribution import boostedLaw, tabulateBoostedLaw

AWR = 15.8575


def _spectra(energies, top):
    """An evaporation-like spectrum at each incident energy, ending at ``top(E)``."""
    out = []
    for E in energies:
        x = np.linspace(0.0, top(E), 60)
        y = x * np.exp(-x / 2.0e6) + 1.0e-9 * x
        y[-1] = 0.0
        out.append(m.XYs1d(xs=x, ys=y / np.trapezoid(y, x), outerDomainValue=E))
    return out


def _legendre(energies=(2e7, 3e7)):
    tables = [m.XYs2d(function1ds=[m.Legendre(coefficients=[y, 0.4 * y * x / f.xs[-1], 0.1 * y], outerDomainValue=x)
                                   for x, y in zip(f.xs, f.ys)], outerDomainValue=f.outerDomainValue)
              for f in _spectra(energies, lambda E: E - 1.2e7)]
    return m.EnergyAngular(xys3d=m.XYs3d(function2ds=tables, interpolationQualifier="unitBase"),
                           productFrame=m.Frame.centerOfMass)


def _kalbach(energies=(2e7, 3e7)):
    f = _spectra(energies, lambda E: E - 1.2e7)
    r = [m.XYs1d(xs=t.xs, ys=0.8 * np.asarray(t.xs) / t.xs[-1], outerDomainValue=t.outerDomainValue) for t in f]
    return m.KalbachMann(f=m.XYs2d(function1ds=f, interpolationQualifier="unitBase"),
                         r=m.XYs2d(function1ds=r, interpolationQualifier="unitBase"), productFrame=m.Frame.centerOfMass)


def _context(pid="n", **more):
    return TabulationContext(awr=AWR, zaTarget=8016, mt=5, pid=pid, projectile="photon", fileSix=True,
                             zaEmitted={"n": 1, "photon": 0}.get(pid) if pid in ("n", "photon") else m.zaFromPid(pid), **more)


def _cloud(law, k, mass):
    """Products of table ``k``: ``(energy, cosine, weight)`` in the laboratory, from four-momenta."""
    source, beta = law.laws[k], law.energies[k] / (law.energies[k] + AWR * NEUTRON_REST_ENERGY)
    e = (np.arange(1500) + 0.5) / 1500 * source.energies[-1]
    c = (np.arange(800) + 0.5) / 400 - 1.0
    e, c = (v.ravel() for v in np.meshgrid(e, c, indexing="ij"))
    weight = source.density(e, c)
    total, p = e + mass, np.sqrt(e * (e + 2.0 * mass))
    gamma = 1.0 / np.sqrt(1.0 - beta * beta)
    along, energy = gamma * (p * c + beta * total), gamma * (total + beta * p * c)
    return energy - mass, along / np.sqrt(along ** 2 + p * p * (1.0 - c * c)), weight / weight.sum()


def _emitted(form, k):
    """What a reader of law 61 samples from table ``k``: ``(energy, cosine table, probability)`` of its pieces."""
    t, cosines = form.energy.function1ds[k], form.energyAngular.function2ds[k].function1ds
    x = np.linspace(t.xs[0], t.xs[-1], 40001)
    x = np.unique(np.concatenate([x, t.xs]))
    p = np.interp(x, t.xs, t.pdf)
    F = np.concatenate([[0.0], np.cumsum(np.diff(x) * (p[1:] + p[:-1]) / 2.0)])
    middle, probability = (x[1:] + x[:-1]) / 2.0, np.diff(F)
    F = (F[1:] + F[:-1]) / 2.0
    i = np.clip(np.searchsorted(t.cdf, F, side="right") - 1, 0, len(t.xs) - 2)
    i += F - t.cdf[i] > t.cdf[i + 1] - F
    return middle, i, probability, cosines


def _below(table, mu):
    i = int(np.clip(np.searchsorted(table.xs, mu, side="right") - 1, 0, len(table.xs) - 2))
    d, slope = mu - table.xs[i], (table.pdf[i + 1] - table.pdf[i]) / (table.xs[i + 1] - table.xs[i])
    return table.cdf[i] + d * (table.pdf[i] + 0.5 * d * slope)


@pytest.mark.parametrize("form, pid, mass", [(_legendre, "n", 1.0), (_kalbach, "H1", 0.99862347), (_kalbach, "He4", 3.96713),
                                             (_legendre, "photon", 0.0)])
def test_the_tables_hold_the_products_sent_to_the_laboratory(form, pid, mass):
    mass *= NEUTRON_REST_ENERGY
    context = _context(pid)
    made, law = tabulateDistribution(form(), context), boostedLaw(form(), context)
    assert made.productFrame == m.Frame.lab
    for k, at in ((0, 0), (1, -1)):
        energy, cosine, weight = _cloud(law, k, mass)
        x, node, probability, cosines = _emitted(made, at)
        for mu in (-0.7, 0.0, 0.6, 1.0):
            below = np.array([_below(t, mu) for t in cosines])
            for T in np.quantile(energy, (0.1, 0.4, 0.8, 1.0)):
                true = weight[(energy <= T) & (cosine <= mu)].sum()
                assert np.sum((probability * below[node])[x <= T]) == pytest.approx(true, abs=1.0e-3)
        momentum = lambda T: np.sqrt(T * (T + 2.0 * mass))  # noqa: E731
        means = np.array([np.sum(np.diff(t.xs) * (t.pdf[1:] * (2 * t.xs[1:] + t.xs[:-1]) + t.pdf[:-1] * (2 * t.xs[:-1] + t.xs[1:])))
                          / 6.0 for t in cosines])
        assert np.sum(probability * x) == pytest.approx(np.sum(weight * energy), rel=1.0e-3)
        assert np.sum(probability * means[node] * momentum(x)) == pytest.approx(
            np.sum(weight * cosine * momentum(energy)), abs=1.0e-3 * np.sum(weight * momentum(energy)))


@pytest.mark.parametrize("form, pid, mass", [(_legendre, "n", 1.0), (_kalbach, "He4", 3.96713), (_legendre, "photon", 0.0)])
def test_the_mean_energy_is_that_of_the_products(form, pid, mass):
    law = boostedLaw(form(), _context(pid))
    for k, E in enumerate(law.energies):
        energy, _, weight = _cloud(law, k, mass * NEUTRON_REST_ENERGY)
        assert law.meanEnergy([E])[0] == pytest.approx(np.sum(weight * energy), rel=1.0e-4)


def test_the_joint_cumulative_does_not_depend_on_its_quadrature():
    emission = boostedLaw(_kalbach(), _context("H1")).at(2.3e7)
    T = np.linspace(0.0, emission.high, 200)
    mu = np.linspace(-0.95, 1.0, 14)
    joint = emission.joint(T, mu)
    np.testing.assert_allclose(joint, emission.joint(T, mu, order=24), rtol=0, atol=1.0e-8)
    assert joint[-1, -1] == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(joint, axis=0) >= -1e-12) and np.all(np.diff(joint, axis=1) >= -1e-12)


def test_what_a_zone_is_off_by_is_found_from_any_cosines(monkeypatch):
    emission = boostedLaw(_kalbach(), _context("He4")).at(2.3e7)
    ends, mu = np.linspace(emission.low, emission.high, 18), np.linspace(-1.0, 1.0, 801)
    low, high = ends[:-1], ends[1:]
    off = []
    for a, b in zip(low, high):
        joint = emission.joint(np.array([a, 0.75 * a + 0.25 * b, (a + b) / 2.0, 0.25 * a + 0.75 * b, b]), mu)
        part = joint - joint[0]
        off.append(np.max(np.abs(part - part[:, -1:] * part[-1] / part[-1, -1])))
    monkeypatch.setattr(boosted, "COSINES", np.array([-1.0, 1.0]))
    for limit in np.quantile(off, (0.1, 0.55, 0.9)):
        found = boosted._insideMiss(emission, low, (low + high) / 2.0, high, limit)
        np.testing.assert_array_equal(found > limit, np.array(off) > limit)


def test_a_table_of_zero_energies_takes_a_few_points():
    """What a tape states at a threshold: every product at rest, within 1e-5 eV, in a range that goes on."""
    nodes = [(0.0, 1.0e5), (1.0e-5, 0.0), (1.0e8, 0.0)]
    table = m.XYs2d(function1ds=[m.Legendre(coefficients=[y], outerDomainValue=x) for x, y in nodes],
                    interpolation=m.Interpolation.flat, outerDomainValue=8.0e6)
    form = m.EnergyAngular(xys3d=m.XYs3d(function2ds=[table]), productFrame=m.Frame.centerOfMass)
    made = tabulateDistribution(form, _context("photon"))
    assert len(made.energy.function1ds[0].xs) < 10


def test_the_last_step_of_a_cone_of_few_steps_has_its_probability():
    """Products of 1e-5 eV from a nucleus of mass 180 leave in a cone some 1600 steps of the cosine wide."""
    f = [m.XYs1d(xs=[0.0, top / 2.0, top], ys=[0.0, 2.0 / top, 0.0], outerDomainValue=E) for E, top in ((1.42e7, 1.0e-5), (1.6e7, 1.8e6))]
    r = [m.XYs1d(xs=t.xs, ys=np.zeros(3), outerDomainValue=t.outerDomainValue) for t in f]
    form = m.KalbachMann(f=m.XYs2d(function1ds=f, interpolationQualifier="unitBase"),
                         r=m.XYs2d(function1ds=r, interpolationQualifier="unitBase"), productFrame=m.Frame.centerOfMass)
    law = boosted.boostedProduct(form, A=179.4, mass=NEUTRON_REST_ENERGY, zaEmitted=1, zaTarget=73181)
    emission, options = law.at(1.42e7), TabulationOptions()
    _, _, ends = boosted._spectrum(emission, options)
    joint = emission.joint(ends, np.array([1.0 - boosted.GRAIN, 1.0]), order=24)
    short, whole = np.diff(joint, axis=0).T
    last = np.array([p[-1] + p[-2] for _, p in boosted._cosines(emission, ends, options)]) * boosted.GRAIN / 2.0
    assert np.max(1.0 - short / whole) > 1.0e-2
    np.testing.assert_allclose(last, 1.0 - short / whole, atol=2.0e-4)


def test_nothing_is_asked_where_nothing_is_made():
    """The production starts at 19.9 MeV, beyond the energies first tried: the tables hold from there on."""
    form, report = _legendre((1.25e7, 2e7, 3e7)), m.ConversionReport()
    everywhere = tabulateDistribution(form, _context())
    made = tabulateDistribution(form, _context(report=report, production=lambda E: max(E - 1.99e7, 0.0)))
    energies, asked = ([t.outerDomainValue for t in f.energy.function1ds] for f in (made, everywhere))
    assert [e for e in energies if e >= 2e7] == [e for e in asked if e >= 2e7]
    assert 1 < sum(1.8e7 < e <= 2e7 for e in energies) <= sum(1.8e7 < e <= 2e7 for e in asked)
    assert len(energies) < len(asked)
    assert f"{len(energies) - 3} incident energies added to the 3" in report.approximations[0]


def test_where_a_channel_has_just_opened_the_tables_get_as_near_as_a_width():
    product, report = _twoBody((1.2e7, 2.5e7)), m.ConversionReport()
    made = tabulateBoostedLaw(product, _context(report=report))
    E = np.array([t.outerDomainValue for t in made.energy.function1ds])
    width = np.sqrt(8.617333e-5 * 293.6 / (AWR * NEUTRON_REST_ENERGY))
    near = np.diff(E) < width * E[1:]
    assert near.any() and np.all(np.diff(E)[near] > 0.4 * width * E[1:][near])
    assert np.all([product.at(e).top < 1.0e3 * width * e for e in E[1:][near]])
    assert "its channel has just opened" in report.approximations[0]


def test_a_pair_that_near_elsewhere_is_refused():
    """An energy of the product with a step, far from the threshold: no pair of tables follows it."""
    product = _twoBody()
    energy = product._energy
    product._energy = lambda e: energy(e) * (1.0 if e < 1.9e7 else 0.8)
    with pytest.raises(TableCheckError, match="incident"):
        tabulateBoostedLaw(product, _context())


def _checked(product, options=TabulationOptions()):
    """The finished tables, all of them read again."""
    made, emissions = tabulateBoosted(product, options)
    checks = TableChecks()
    checkBoosted(emissions, made, checks, options)
    assert checkBoostedBetween(product, made, checks, options) == []
    return made, emissions


def test_a_photon_of_nearly_no_energy_keeps_its_spectrum():
    """The first table of many evaluations: 1e-5 eV, where the change of frame is less than the rounding."""
    first = LegendreLaw([0.0, 1.0e-5, 1.0e-5, 1.0e8], [[1.0e5], [0.0], [0.0], [0.0]], True)
    second = LegendreLaw([0.0, 1.0e6, 1.0e8], [[1.0e-6], [0.0], [0.0]], True)
    made, emissions = _checked(boosted.BoostedProduct([1.0e-5, 2.0e6], [first, second], 89.0, 0.0, cartesian=True))
    inside = np.linspace(1.0e-7, 0.99e-5, 50)
    np.testing.assert_allclose(emissions[0].spectrum(inside), 1.0e5, rtol=1.0e-6)
    assert len(made.energy.function1ds[0].xs) < 100


def test_a_long_tail_does_not_change_the_normalisation_of_the_check():
    """One interval of the table holds the small steps of the tail: a quadrature of the interval does not add them up."""
    x = np.concatenate([[0.0], np.arange(0.75e6, 1.85e7, 5.0e5), [1.3e8]])
    y = np.where(x < 8.7e6, np.exp(-x / 3.0e6), 1.0e-5)
    y[x > 1.7e7] = 1.0e-4
    y[-2:] = 0.0
    law = LegendreLaw(x, (y / np.sum(y[:-1] * np.diff(x)))[:, None], True)
    _, emissions = _checked(boosted.BoostedProduct([2.0e7, 2.01e7], [law, law], 25.8, 0.0, cartesian=True))
    assert emissions[0].whole == pytest.approx(1.0, abs=1.0e-9)


def test_a_cone_is_followed_from_before_it_is_checked():
    """A slow product between two incident energies on both sides of the narrowest cone the check looks into."""
    slow = KalbachLaw([0.0, 1.0e-5], [1.0e5, 0.0], [0.0, 0.0], True, None, (np.zeros(0), np.zeros(0)))
    slow.slope = lambda e: np.ones(np.shape(e))
    slow.slopeTable = np.array([0.0, 1.0]), np.array([1.0, 1.0])
    made, emissions = _checked(boosted.BoostedProduct([1.4390625e7, 1.44375e7], [slow, slow], 205.42, 1875616866.378015))
    widths = [1.0 - e.places(np.array([-1.0]), 0.0)[1] for e in emissions]
    assert widths[0] > boosted.CHECKED * boosted.GRAIN > widths[-1] > boosted.FOLLOWED * boosted.GRAIN


def _twoBody(energies=(1.3e7, 2.5e7), A=AWR):
    """A neutron of a (photon, n) reaction with Q = -12 MeV, more of them ahead as the energy grows."""
    from kika.ace.processing.photonuclear import photonTwoBodyEnergy

    M, Q = A * NEUTRON_REST_ENERGY, -1.2e7
    angular = m.XYs2d(function1ds=[m.XYs1d(xs=[-1.0, 0.2, 1.0], ys=y, outerDomainValue=E, interpolation=m.Interpolation.linlin)
                                   for E, y in zip(energies, ([0.5, 0.5, 0.5], [0.2, 0.5, 0.875]))])
    return TwoBodyProduct(*twoBodyLaws(angular), A, NEUTRON_REST_ENERGY,
                          lambda e: photonTwoBodyEnergy(e, targetMass=M, emittedMass=NEUTRON_REST_ENERGY, Q=Q),
                          -Q + Q * Q / (2.0 * M))


def _twoBodyCloud(emission, A=AWR):
    c = (np.arange(400000) + 0.5) / 200000 - 1.0
    weight = sum(w * law.density(c) for w, law, *_ in emission.parts)
    e, beta = emission.line, emission.outerDomainValue / (emission.outerDomainValue + A * NEUTRON_REST_ENERGY)
    total, p, gamma = e + NEUTRON_REST_ENERGY, np.sqrt(e * (e + 2.0 * NEUTRON_REST_ENERGY)), 1.0 / np.sqrt(1.0 - beta * beta)
    along, energy = gamma * (p * c + beta * total), gamma * (total + beta * p * c)
    return energy - NEUTRON_REST_ENERGY, along / np.sqrt(along ** 2 + p * p * (1.0 - c * c)), weight / weight.sum()


@pytest.mark.parametrize("energies, slow", [((1.3e7, 2.5e7), False), ((1.2004832e7, 2.5e7), True)])
def test_the_tables_hold_a_two_body_product(energies, slow):
    """The second case starts 22 eV above the threshold: slower than the centre of mass, the neutrons go ahead in a cone."""
    law, report = _twoBody(energies), m.ConversionReport()
    made = tabulateBoostedLaw(law, _context(report=report))
    emission = law.at(law.energies[0])
    energy, cosine, weight = _twoBodyCloud(emission)
    assert (emission._farthest() is not None) == slow and (cosine.min() > 0) == slow
    x, node, probability, cosines = _emitted(made, 0)
    for mu in np.quantile(cosine, (0.1, 0.55, 0.9)):
        below = np.array([_below(t, min(max(mu, t.xs[0]), t.xs[-1])) for t in cosines])
        for T in np.quantile(energy, (0.1, 0.4, 0.8, 1.0)):
            assert np.sum((probability * below[node])[x <= T]) == pytest.approx(weight[(energy <= T) & (cosine <= mu)].sum(), abs=1e-3)
    assert law.meanEnergy(law.energies[:1])[0] == pytest.approx(np.sum(weight * energy), rel=1e-6)
    assert np.sum(probability * x) == pytest.approx(np.sum(weight * energy), rel=1e-3)
    assert "incident energies added to the 2" in report.approximations[0]


@pytest.mark.parametrize("faster", [1.0e-4, -1.0e-4])
def test_a_product_with_nearly_the_speed_of_the_centre_of_mass(faster):
    """The few almost at rest in the laboratory go anywhere: their cosines hold where the density is small too."""
    from scipy.optimize import brentq

    law, options = _twoBody((1.2004832e7, 2.5e7)), TabulationOptions()
    energy = brentq(lambda e: law.at(e).line / law.at(e).rest - 1.0 - faster, 1.2005e7, 1.21e7)
    emission = law.at(energy)
    law.emissions = lambda *_: [emission]
    made, emissions = tabulateBoosted(law, options)
    checks = TableChecks()
    checkBoosted(emissions, made, checks, options)
    assert checks.found["cosine"][1] < options.rtol


def test_two_bodies_leave_what_the_reaction_gives():
    """The mean energies of the neutron and of the nucleus it leaves add up to E + Q."""
    from kika.ace.processing.photonuclear import photonTwoBodyEnergy

    M, Q = AWR * NEUTRON_REST_ENERGY, -1.2e7
    left = M - NEUTRON_REST_ENERGY - Q
    neutron = _twoBody()
    laws = [TwoBodyLaw(-law.cosines[::-1], law.table[::-1]) for law in neutron.laws]
    nucleus = TwoBodyProduct(neutron.stated, laws, AWR, left,
                             lambda e: photonTwoBodyEnergy(e, targetMass=M, emittedMass=left, Q=Q), -Q + Q * Q / (2.0 * M))
    E = np.array([1.3e7, 1.7e7, 2.5e7])
    np.testing.assert_allclose(neutron.meanEnergy(E) + nucleus.meanEnergy(E), E + Q, rtol=1e-8)


def test_lines_in_the_centre_of_mass_are_refused():
    with pytest.raises(NotImplementedError, match="lines"):
        tabulateDistribution(_legendre(), _context("photon", discrete=[1, 1]))


@pytest.mark.parametrize("r, a", [(0.3, 1.5), (0.9, 0.05), (0.5, 40.0), (1.0, 600.0)])
def test_photon_kalbach_shape_is_normalised_with_its_mean_cosine(r, a):
    """ENDF-6 Eq. 6.6: integral 1 over mu, <mu> = r (coth a - 1/a), and its cumulative."""
    law = KalbachLaw([0.0, 1.0], [1.0, 1.0], [r, r], False, lambda e: np.full(np.shape(e), a))
    one = lambda mu: law.density(np.array([0.5]), np.array([mu]))[0]  # noqa: E731
    _, shape = law.shapes(np.array([0.5]))
    assert quad(one, -1, 1, limit=500)[0] == pytest.approx(1.0, abs=1e-12)
    assert quad(lambda mu: mu * one(mu), -1, 1, limit=500)[0] == pytest.approx(r * (1.0 / np.tanh(a) - 1.0 / a), rel=1e-10)
    assert law.meanCosine(shape)[0] == pytest.approx(r * (1.0 / np.tanh(a) - 1.0 / a), rel=1e-10)
    assert law.cumulative(shape, np.array([[0.4]]))[0, 0] == pytest.approx(quad(one, -1, 0.4, limit=500)[0], abs=1e-12)


@pytest.mark.parametrize("form,pid", [(_legendre(), "photon"), (_kalbach(), "H1"), (_kalbach(), "He4")])
def test_the_compiled_integrals_are_the_numpy_ones(form, pid, monkeypatch):
    from kika.processing.tabulation import boosted

    if boosted._native is None:
        pytest.skip("the kernels are not compiled")
    emission = boostedLaw(form, _context(pid)).at(2.4e7)
    rng = np.random.default_rng(3)
    T = emission.low + np.linspace(0.0, 1.0, 21) * (emission.high - emission.low)
    ends, mu = np.sort(rng.random((2, 300)) ** 3, axis=0) * emission.high, rng.uniform(-1.0, 1.0, 300)
    compiled = emission.joint(T, boosted.COSINES), emission.zone(*ends, mu)
    monkeypatch.setattr(boosted, "_native", None)
    np.testing.assert_allclose(compiled[0], emission.joint(T, boosted.COSINES), atol=1e-13)
    np.testing.assert_allclose(compiled[1], emission.zone(*ends, mu), rtol=3e-6, atol=1e-30)
