"""Reactions whose residual breaks up: the Q of what they emit, and the heat of the particles they state."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing import heating as H
from kika.processing.breakup_q import breakupQ
from kika.processing.heating_cosines import CosineCheck

MN = H.NEUTRON_REST_ENERGY


@pytest.mark.parametrize("mt, lr, QM, QI, za, yields, photons, expected", [
    (91, 23, 0.0, -7.275e6, 6012, {}, 0.0, -7.27475e6),          # C-12: three alphas
    (55, 1, 0.0, -7.5e6, 6013, {1: 1.5}, 0.0, -2.47315e6),       # C-13: half the decays emit a neutron
    (806, 1, -3.83608e6, -1.15e7, 6013, {2004: 1.0, 1: 0.5}, 0.0, -7.24222e6),
    (56, 22, 0.0, -9.63e6, 8016, {}, 0.0, -7.16192e6),
    (68, 22, 0.0, -1.0e7, 8016, {}, 9.0e6, -0.716192e6),         # nine tenths decay by photons
])
def test_the_q_is_that_of_what_is_emitted(mt, lr, QM, QI, za, yields, photons, expected):
    assert breakupQ(mt, lr, QM, QI, za, yields, photons) == pytest.approx(expected, abs=2e3)


@pytest.mark.parametrize("mt, lr, QM, QI, za, yields, photons", [
    (52, 23, -7.27475e6, -7.654e6, 6012, {}, 0.0),               # QM has the breakup already
    (55, 22, 0.0, -8.872e6, 8016, {}, 8.872e6),                  # it decays by photons
    (51, 0, 0.0, -4.44e6, 6012, {}, 0.0),
    (91, 23, 0.0, -7.275e6, 6000, {}, 0.0),                      # an element has no one mass
    (51, 1, 0.0, -3.09e6, 6013, {1: 1.0}, 0.0),
])
def test_qm_stands(mt, lr, QM, QI, za, yields, photons):
    assert breakupQ(mt, lr, QM, QI, za, yields, photons) is None


def _number(value):
    return m.Multiplicity(form=m.Constant1d(constant=value, domainMin_=0., domainMax_=2e7))


def _product(pid, number, form):
    return NS(pid=pid, distribution=NS(forms={"MonteCarlo": form, "eval": form}), multiplicity=_number(number))


def test_the_particles_of_a_breakup_are_stated_one_by_one():
    """C-13 (n,n') whose level emits another neutron half of the times: no balance, and the masses close it."""
    A, QI, spectrum = 12.892, -7.5e6, 1.0e6
    level = m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass,
                           energy=m.LevelEnergy(threshold=-QI * (A + 1) / A, massRatio=(A / (A + 1)) ** 2))
    rows = [m.XYs1d(xs=[0., 2 * spectrum], ys=[.5 / spectrum] * 2, outerDomainValue=e) for e in (8e6, 2e7)]
    second = m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass, energy=m.XYs2d(function1ds=rows))
    channel = NS(Q=NS(value=QI), products=[_product("n", 1., level), _product("n", .5, second)])
    reaction = NS(ENDF_MT=55, label="55", outputChannel=channel,
                  provenance=m.EndfProvenance(mat=628, awr=A, za=6013, qm=0., lr=1))
    evaluation = NS(reactions=(reaction,), findReactionByENDF_MT=lambda mt: reaction, PoPs=None)
    E = np.array([1.2e7, 1.4e7, 1.8e7])
    r = H.heatingOf(NS(reactions=[reaction]), E, {55: np.ones(3)}, awr=A, Z=6, qm={55: 0.}, zaTarget=6013,
                    evaluation=evaluation)
    assert r.ways[55] == "momentum"
    assert np.all((r.kerma > 0) & (r.kerma < .3 * E))
    boost = H.Boost(E, A)
    first = boost.toLab(boost.twoBody(QI, MN)[0], 0., MN)
    left = E - 2.47315e6 - first - .5 * boost.toLab(spectrum, 0., MN) - r.kerma
    np.testing.assert_allclose(r.defect[55], left, atol=2e3)
    assert any("MT55 0 -> -2.473" in note for note in r.notes)


def test_a_negative_angular_series_is_told_apart_from_an_error_of_the_table():
    series = [m.Legendre(coefficients=c, outerDomainValue=e) for c, e in (([1., .1], 1e6), ([1., .5], 2e6), ([1., .1], 3e6))]
    table = [m.XYs1d(xs=x, ys=y, outerDomainValue=e) for x, y, e in (
        ([-1., 1.], [.35, .65], 1e6), ([-1., -1 / 1.5, 1.], [0., 0., 1.25], 2e6), ([-1., 1.], [.35, .65], 3e6))]
    grid = np.array([1e6, 1.5e6, 2e6, 3e6])
    stated, ours = m.XYs2d(function1ds=series), m.XYs2d(function1ds=table)
    check = CosineCheck(grid)
    check.add(2, np.ones(4), np.full(4, 1e4), stated, ours)
    np.testing.assert_allclose(check.apart, 0., atol=1e-6)
    np.testing.assert_allclose(check.clipped, 1e4 * (4 / 9 - .5) * np.array([0., .5, 1., 0.]), atol=1e-6)
    assert "MT2 at 1 energies from 2e+06" in check.notes(np.full(4, 1e4), 1e-3)[0]
    table[0] = m.XYs1d(xs=[-1., 1.], ys=[.5, .5], outerDomainValue=1e6)
    check = CosineCheck(grid)
    check.add(2, np.ones(4), np.full(4, 1e4), stated, m.XYs2d(function1ds=table))
    assert "move the heat" in check.notes(np.full(4, 1e4), 1e-3)[0]


def test_the_cosine_check_reads_regions_inside_regions():
    grid = np.array([1e5, 5e5, 1.5e6, 4e6])
    law = lambda e, a: m.Legendre(coefficients=np.array([1.0, a]), outerDomainValue=e)                        # noqa: E731
    pointwise = [m.XYs2d(function1ds=[law(1e5, 0.0), law(1e6, 0.1)]), m.XYs2d(function1ds=[law(1e6, 0.1), law(2e6, 0.2)])]
    last = m.XYs2d(function1ds=[law(2e6, 0.2), law(2e7, 0.2)])
    nested = m.Regions2d(function2ds=[m.Regions2d(function2ds=pointwise), last])
    checks = [CosineCheck(grid), CosineCheck(grid)]
    for check, stated in zip(checks, (nested, m.Regions2d(function2ds=[*pointwise, last]))):
        check.add(51, np.ones(4), np.ones(4), stated, m.Isotropic2d())
    np.testing.assert_allclose(checks[0].apart, -np.interp(grid, [1e5, 1e6, 2e6, 2e7], [0.0, 0.1, 0.2, 0.2]))
    np.testing.assert_array_equal(checks[0].apart, checks[1].apart)
