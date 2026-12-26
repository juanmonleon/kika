"""The distributions of the model read for groups, against quadrature of the formulas of the ENDF-6 manual."""
import numpy as np
import pytest
from scipy.integrate import quad

from kika._constants import NEUTRON_MASS_AMU
from kika.nuclear_data import model as m
from kika.processing.groups import ReactionRate, Weight
from kika.processing.groups.angular import TwoBody, legendre_groups
from kika.processing.groups.laws import Emitted, cosines, energy_laws
from kika.processing.groups.spectra import Emission, spectrum_groups
from kika.processing.tabulation.photon_lines import PhotonLines

EDGES = np.array([2.0e6, 3.0e6, 5.0e6])
BANDS = np.array([1.0e4, 3.0e5, 1.0e6, 2.5e6])
LAB = m.Frame.lab


def table(x, y, outer=None, flat=False):
    return m.XYs1d(xs=np.array(x, dtype=float), ys=np.array(y, dtype=float), outerDomainValue=outer,
                   interpolation=m.Interpolation.flat if flat else m.Interpolation.linlin)


def group(form, by_unit_base=False, **more):
    rate = ReactionRate([1.0e6, 6.0e6], [1.0, 1.0], EDGES, Weight.constant())
    emitted = Emitted("MT5 n", TwoBody(1.0, 10.0, 1.0, 0.5e6), by_unit_base, **more)
    return spectrum_groups(rate, [Emission(f, law) for f, law in energy_laws(form, emitted)], BANDS)


def check(got, density, top, kinks=()):
    """Against ``density(E')`` at 24 incident energies per group, with the bands by adaptive quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(12)
    for g, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        total, cuts = np.zeros(BANDS.size + 1), np.unique(np.r_[lo, 0.5 * (lo + hi), hi, [k for k in kinks if lo < k < hi]])
        for a, b in zip(cuts[:-1], cuts[1:]):
            for x, w in zip(nodes, weights):
                e = 0.5 * (a + b) + 0.5 * (b - a) * x
                bounds = np.clip(np.r_[0.0, BANDS, top(e)], 0.0, top(e))
                part = np.array([quad(density(e), p, q, epsrel=1e-10, limit=200)[0] if q > p else 0.0
                                 for p, q in zip(bounds[:-1], bounds[1:])])
                total += 0.5 * (b - a) * w * part / part.sum()
        np.testing.assert_allclose(got.integral[g], total, rtol=1e-7, atol=1e-9 * (hi - lo))


THETA = table([1.0e6, 6.0e6], [4.0e5, 9.0e5])


def theta(e):
    return np.interp(e, THETA.xs, THETA.ys)


@pytest.mark.parametrize("U", [-2.0e7, 5.0e5])
@pytest.mark.parametrize("kind, power", [(m.SimpleMaxwellianFission, 0.5), (m.Evaporation, 1.0)])
def test_maxwellian_and_evaporation(kind, power, U):
    law = kind(U=m.PhysicalQuantity(U, "eV"), theta=THETA)
    got = group(m.Uncorrelated(angular=m.Isotropic2d(), energy=law, productFrame=LAB))
    check(got, lambda e: lambda x: x ** power * np.exp(-x / theta(e)), lambda e: min(e - U, 4e7), kinks=U + BANDS)


def test_watt():
    a, b = table([1.0e6, 6.0e6], [9.0e5, 1.1e6]), table([1.0e6, 6.0e6], [2.0e-6, 2.5e-6])
    got = group(m.Uncorrelated(angular=m.Isotropic2d(), energy=m.Watt(U=m.PhysicalQuantity(-3.0e7, "eV"), a=a, b=b),
                               productFrame=LAB))
    check(got, lambda e: lambda x: np.exp(-x / np.interp(e, a.xs, a.ys)) * np.sinh(np.sqrt(np.interp(e, b.xs, b.ys) * x)),
          lambda e: 3.5e7)


def test_madland_nix():
    from kika.nuclear_data.spectrum_laws import madland_nix

    T = table([1.0e6, 6.0e6], [9.0e5, 1.2e6])
    law = m.MadlandNix(EFL=m.PhysicalQuantity(1.0e6, "eV"), EFH=m.PhysicalQuantity(5.0e5, "eV"), T_M=T)
    got = group(m.Uncorrelated(angular=m.Isotropic2d(), energy=law, productFrame=LAB))
    check(got, lambda e: lambda x: float(madland_nix(x, 1.0e6, 5.0e5, np.interp(e, T.xs, T.ys))), lambda e: 4.5e7)


def test_phase_space():
    mass = 4.0
    law = m.NBodyPhaseSpace(numberOfProducts=4, mass=m.PhysicalQuantity(mass * NEUTRON_MASS_AMU, "amu"))
    got = group(m.Uncorrelated(angular=m.Isotropic2d(), energy=law, productFrame=m.Frame.centerOfMass))

    def top(e):
        return (mass - 1.0) / mass * (10.0 / 11.0 * e + 0.5e6)

    kinks = (BANDS * mass / (mass - 1.0) - 0.5e6) * 1.1
    check(got, lambda e: lambda x: np.sqrt(x) * max(top(e) - x, 0.0) ** 2, top, kinks)


def test_weighted_laws_are_divided_by_the_sum_of_their_probabilities():
    first, second = table([1e6, 6e6], [0.9, 0.2]), table([1e6, 4e6, 6e6], [0.2, 0.3, 0.9])
    law = m.WeightedFunctionals(weighted=[
        m.Weighted(weight=first, functional=m.Evaporation(U=m.PhysicalQuantity(-2e7, "eV"), theta=THETA)),
        m.Weighted(weight=second, functional=m.SimpleMaxwellianFission(U=m.PhysicalQuantity(-2e7, "eV"), theta=THETA))])
    got = group(m.Uncorrelated(angular=m.Isotropic2d(), energy=law, productFrame=LAB))

    def density(e):
        t, (p, q) = theta(e), (np.interp(e, w.xs, w.ys) for w in (first, second))
        return lambda x: (p * x / t ** 2 + q * np.sqrt(x) * 2 / np.sqrt(np.pi) / t ** 1.5) * np.exp(-x / t)

    check(got, density, lambda e: 4e7, kinks=[4e6])
    np.testing.assert_allclose(got.divisor, np.diff(EDGES), rtol=1e-10)


def test_a_joint_table_gives_the_integral_over_the_cosine():
    def surface(e, top):
        return m.XYs2d(outerDomainValue=e, function1ds=[
            m.Legendre(coefficients=np.array([a, 0.3]), outerDomainValue=x) for x, a in ((0.0, 1.0), (0.4 * top, 2.0), (top, 0.0))])

    form = m.EnergyAngular(xys3d=m.XYs3d(function2ds=[surface(1e6, 1e6), surface(6e6, 4e6)]), productFrame=LAB)
    alone = m.XYs2d(function1ds=[table([0, 0.4 * top, top], [1, 2, 0], outer=e) for e, top in ((1e6, 1e6), (6e6, 4e6))])
    plain = m.Uncorrelated(angular=m.Isotropic2d(), energy=alone, productFrame=LAB)
    for by_unit_base in (False, True):
        np.testing.assert_allclose(group(form, by_unit_base).integral, group(plain, by_unit_base).integral, rtol=1e-13)


@pytest.mark.parametrize("cosines_above", [(-1.0, 1.0), (-1.0, 0.25, 1.0)])
def test_each_cosine_has_its_unit_base(cosines_above):
    def ends(e, mu):
        return (2e5 + 1e5 * mu) * (e / 1e6), (1.0e6 + 6e5 * mu) * (e / 1e6)

    def curve(e, mu):
        lo, hi = ends(e, mu)
        return table([lo, hi], [(2.0 + mu) / (hi - lo)] * 2, outer=mu)

    nodes = {1.0e6: (-1.0, 1.0), 6.0e6: cosines_above}
    form = m.AngularEnergy(xys3d=m.XYs3d(function2ds=[
        m.XYs2d(outerDomainValue=e, function1ds=[curve(e, mu) for mu in mus]) for e, mus in nodes.items()]), productFrame=LAB)
    got = group(form, by_unit_base=True)
    # A cosine the lower energy does not have is read there between its neighbours, at a fixed outgoing energy.
    if len(cosines_above) == 2:
        def density(e):
            t = (e - 1e6) / 5e6
            out = []
            for mu in (-1.0, 1.0):
                lo, hi = ((1 - t) * p + t * q for p, q in zip(ends(1e6, mu), ends(6e6, mu)))
                out.append((lo, hi, (2.0 + mu) / (hi - lo)))
            return lambda x: sum(y for lo, hi, y in out if lo <= x <= hi)

        for g, (a, b) in enumerate(zip(EDGES[:-1], EDGES[1:])):
            nodes_, w = np.polynomial.legendre.leggauss(400)
            total = np.zeros(BANDS.size + 1)
            for x, k in zip(0.5 * (a + b) + 0.5 * (b - a) * nodes_, 0.5 * (b - a) * w):
                t = (x - 1e6) / 5e6
                for mu in (-1.0, 1.0):
                    lo, hi = ((1 - t) * p + t * q for p, q in zip(ends(1e6, mu), ends(6e6, mu)))
                    cut = np.clip(np.r_[0.0, BANDS, 1e8], lo, hi)
                    total += k * (2.0 + mu) / 4.0 * np.diff(cut) / (hi - lo)
            np.testing.assert_allclose(got.integral[g], total, atol=3e-5 * (b - a))
    np.testing.assert_allclose(got.integral.sum(axis=1), np.diff(EDGES), rtol=1e-10)


def test_lines_and_continuum_of_one_table():
    lines = PhotonLines(nodes=[["a", "p"], ["p"]], primary={"p": 2.0e6}, ratio=0.9)
    form = m.Uncorrelated(angular=m.Isotropic2d(), productFrame=LAB, energy=m.XYs2d(function1ds=[
        table([5e5, 2.9e6, 0.0, 1e6], [0.3, 0.2, 5e-7, 5e-7], outer=1e6),
        table([7.4e6, 0.0, 1e6], [0.6, 4e-7, 4e-7], outer=6e6)]))
    got = group(form, lines=lines)
    t = (0.5 * (EDGES[:-1] + EDGES[1:]) - 1e6) / 5e6
    width = np.diff(EDGES)
    np.testing.assert_allclose(got.integral[:, 2], width * (0.3 * (1 - t) + 0.7 * (0.5 * (1 - t) + 0.4 * t)), rtol=1e-10)
    np.testing.assert_allclose(got.integral[:, 4], width * (0.2 * (1 - t) + 0.6 * t), rtol=1e-10)


def test_what_has_no_reading_is_refused():
    levels = m.AngularTwoBody(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
    with pytest.raises(ValueError, match="MT5 n: of two bodies"):
        group(levels)
    law = m.GeneralEvaporation(U=m.PhysicalQuantity(-1e7, "eV"), theta=THETA, g=table([0, 1, 9], [0, 1, 0]))
    with pytest.raises(ValueError, match="scaled by a parameter"):
        group(m.Uncorrelated(angular=m.Isotropic2d(), energy=law, productFrame=LAB))
    joint = m.EnergyAngular(productFrame=LAB, xys3d=m.XYs3d(function2ds=[m.XYs2d(outerDomainValue=e, function1ds=[
        m.Legendre(coefficients=np.ones(1), outerDomainValue=x) for x in (0.0, 1e6)]) for e in (1e6, 6e6)]))
    with pytest.raises(ValueError, match="cosine apart"):
        cosines(joint, "MT5 n")


def test_isotropic_coefficients():
    rate = ReactionRate([1.0e6, 6.0e6], [1.0, 1.0], EDGES, Weight.constant())
    got = legendre_groups(rate, cosines(m.AngularTwoBody(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass), "MT51 n"),
                          np.arange(3))
    np.testing.assert_allclose(got.average, [[1.0, 0.0, 0.0]] * 2, atol=1e-15)
