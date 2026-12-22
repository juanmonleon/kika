"""Primary capture photons and light residuals: two-body kinematics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kika._constants import NEUTRON_MASS_MEV
from kika.nuclear_data import model as m
from kika.processing.tabulation import TabulationContext, TabulationOptions, tabulateDistribution
from kika.processing.tabulation.two_body import (captureResidual, captureResidualError, lessRecoil,
                                                 mirrored, primaryPhotonError)

MN = NEUTRON_MASS_MEV * 1.0e6
DATA = Path(__file__).parents[3] / "endf" / "tests" / "data"
H1 = dict(photon=2.2233e6, awr=0.9991673)


def _mean(f):
    x, y = np.asarray(f.xs), np.asarray(f.ys)
    fine = np.linspace(-1, 1, 200001)
    fine = 0.5 * (fine[1:] + fine[:-1])
    p = y[np.searchsorted(x, fine, side="right") - 1] if f.interpolation == m.Interpolation.flat \
        else np.interp(fine, x, y)
    return np.sum(p * fine) / np.sum(p)


def test_a_primary_photon_and_the_residual_share_the_energy_at_rest():
    binding, awr = 2.224566e6, 0.9991673
    photon = lessRecoil(binding, awr)
    residual = float(captureResidual(photon, awr, 1e-5, 2e7).function1ds[0].xs.mean())
    assert photon + residual == pytest.approx(binding, abs=2.0)


@pytest.mark.parametrize("E", [1.0e3, 1.0e6, 2.0e7])
def test_the_residual_of_a_capture_conserves_four_momentum(E):
    awr, photon = H1["awr"], H1["photon"]
    form = captureResidual(photon, awr, 1e-5, 2e7)
    T = np.interp(E, form.outerDomainValues, [f.xs.mean() for f in form.function1ds])
    W = (awr + 1) * MN
    Mr = np.sqrt((W - photon) ** 2 - photon ** 2)
    k = np.sqrt(T * (T + 2 * Mr))
    s = (awr * MN + MN + E) ** 2 - E * (E + 2 * MN)
    assert k == pytest.approx(np.sqrt(s) - T - Mr, rel=6e-4)
    assert 5 < len(form.function1ds) < 60


def test_the_errors_reported_grow_with_the_energy():
    assert primaryPhotonError(2.05214e7, 2.989032, [1e-5])[0] < 1e-9
    assert primaryPhotonError(2.05214e7, 2.989032, [1e-5, 2e7])[0] == pytest.approx(2.6e-3, rel=0.05)
    assert captureResidualError(**H1, awp=1.99626, E=1e3) < captureResidualError(**H1, awp=1.99626, E=2e7)


def test_a_mirrored_distribution_has_the_opposite_mean_cosine():
    lin = m.XYs1d(xs=[-1.0, 0.2, 1.0], ys=[0.1, 0.4, 1.2], outerDomainValue=1.0)
    flat = m.XYs1d(xs=[-1.0, 0.2, 1.0], ys=[0.2, 0.95, 0.95], interpolation=m.Interpolation.flat,
                   outerDomainValue=2.0)
    out = mirrored(m.XYs2d(function1ds=[lin, flat])).function1ds
    for before, after in zip((lin, flat), out):
        assert _mean(after) == pytest.approx(-_mean(before), abs=1e-4)
        assert after.outerDomainValue == before.outerDomainValue
    series = mirrored(m.XYs2d(function1ds=[m.Legendre(coefficients=[1.0, 0.3, 0.2], outerDomainValue=1.0)]))
    assert list(series.function1ds[0].coefficients) == [1.0, -0.3, 0.2]


def test_the_two_bodies_of_a_level_share_the_available_energy():
    angular = m.XYs2d(function1ds=[m.Legendre(coefficients=[1.0, 0.3], outerDomainValue=e) for e in (1e-5, 2e7)])
    first = m.AngularTwoBody(angular=angular, productFrame=m.Frame.centerOfMass)
    recoil = m.AngularTwoBody(recoilHref="../x", productFrame=m.Frame.centerOfMass)
    A, Q, E = 5.9634, 4.7838e6, 1.0e6
    common = dict(awr=A, zaTarget=3006, mt=105, Q=Q)
    triton = tabulateDistribution(first, TabulationContext(pid="H3", awp=2.9896, **common))
    alpha = tabulateDistribution(recoil, TabulationContext(pid="He4", awp=A + 1 - 2.9896,
                                                           partner=("H3", first), **common))
    energies = [p.energy.massRatio * (E - p.energy.threshold) for p in (triton, alpha)]
    assert sum(energies) == pytest.approx(E * A / (A + 1) + Q)
    means = [np.sum(0.5 * (t.xs[1:] + t.xs[:-1]) * np.diff(t.cdf)) for p in (triton, alpha)
             for t in p.angular.function1ds[:1]]
    assert means[0] == pytest.approx(-means[1])
    assert tabulateDistribution(recoil, TabulationContext(pid="He4", **common)) is None


def test_only_a_stated_binding_energy_loses_the_recoil():
    form = m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.lab,
                          energy=m.PrimaryGamma(value=8.58e6, domainMin=1e-5, domainMax=2e7))
    context = dict(awr=34.6684, zaTarget=17035, mt=102, pid="photon")
    kept = tabulateDistribution(form, TabulationContext(**context))
    less = tabulateDistribution(form, TabulationContext(bindingEnergy=True, **context))
    assert kept.energy.energy == 8.58e6
    assert kept.energy.energy - less.energy.energy == pytest.approx(8.58e6 ** 2 / (2 * 35.6684 * MN))


def test_the_proton_of_a_two_body_n_p_reaction_is_written():
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf
    from kika.hdf5.processing import _productContext

    suite, _ = decodeReactionSuite(read_endf(str(DATA / "micro_li6_mf6.endf")))
    reaction = suite.findReactionByENDF_MT(103)
    proton = next(p for p in reaction.outputChannel.products if p.pid == "H1")
    context = _productContext(proton, reaction, 103, 5.9634, 3006, TabulationOptions(), None,
                              pops=suite.PoPs)
    form = tabulateDistribution(proton.distribution.forms["eval"], context)
    assert form.energy.threshold == pytest.approx(2725944.0 * 6.9634 / 5.9634)
