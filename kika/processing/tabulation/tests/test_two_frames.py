"""An energy in the laboratory with a cosine isotropic in the centre of mass, against a sampled emission."""
from __future__ import annotations

import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing.tabulation import TabulationContext, TabulationOptions, tabulateDistribution
from kika.processing.tabulation.two_frames import PhaseSpace, tabulateJoint

AWR = 17.8445


def _law():
    return m.Evaporation(U=m.PhysicalQuantity(value=5.6e6, unit="eV"),
                         theta=m.XYs1d(xs=[6e6, 2e7], ys=[4.5e5, 5e5], interpolation=m.Interpolation.linlin))


def _tabulated(angular=None, laboratory=True, report=None):
    form = m.Uncorrelated(angular=angular or m.Isotropic2d(), energy=_law(), productFrame=m.Frame.centerOfMass)
    return tabulateDistribution(form, TabulationContext(awr=AWR, zaTarget=8018, mt=91, report=report,
                                                        laboratoryEnergy=laboratory))


def test_the_energy_is_the_stated_one_and_the_cosine_that_of_the_centre_of_mass():
    report = m.ConversionReport()
    form = _tabulated(report=report)
    assert form.productFrame == m.Frame.lab and "cannot occur" in report.approximations[0]
    spectrum, cosines = form.energy.function1ds[-1], form.energyAngular.function2ds[-1].function1ds
    E = spectrum.outerDomainValue
    eOut = np.linspace(0, E - 5.6e6, 20001)
    stated = _law().evaluate(E, eOut)
    read = np.interp(eOut, spectrum.xs, spectrum.pdf)
    assert np.trapezoid(eOut * read, eOut) == pytest.approx(np.trapezoid(eOut * stated, eOut), rel=5e-4)

    k = int(np.argmin(np.abs(spectrum.xs - 1e6)))
    s, V = np.sqrt(spectrum.xs[k]), np.sqrt(E) / (AWR + 1)
    mu = np.linspace(-1, 1, 41)
    centre = (s * mu - V) / np.sqrt(s * s + V * V - 2 * V * s * mu)
    table = cosines[k]
    fine = np.linspace(-1, 1, 40001)
    p = np.interp(fine, table.xs, table.pdf)
    F = np.concatenate([[0], np.cumsum(np.diff(fine) * (p[1:] + p[:-1]) / 2)])
    np.testing.assert_allclose(np.interp(mu, fine, F), (centre + 1) / 2, atol=5e-4)


def test_one_frame_for_both_keeps_the_law():
    assert isinstance(_tabulated(laboratory=False).energy, m.Evaporation)


def test_a_cosine_that_is_not_isotropic_is_refused():
    angular = m.XYs2d(function1ds=[m.Legendre(coefficients=[1.0, 0.1], outerDomainValue=e) for e in (6e6, 2e7)])
    with pytest.raises(ValueError, match="isotropic cosine"):
        _tabulated(angular)


def test_the_phase_space_in_the_laboratory_keeps_its_energy_and_its_momentum():
    law = PhaseSpace(3, 2.99562, 1.0, 1.9968, -2.2247e6, 2e7, 2e8)
    made, _ = tabulateJoint(law, TabulationOptions())
    for spectrum, cosines in zip(made.energy.function1ds, made.energyAngular.function2ds):
        E = spectrum.outerDomainValue
        star, top = E / 2.9968 ** 2, 1.99562 / 2.99562 * (1.9968 / 2.9968 * E - 2.2247e6)
        # between two nodes a reader takes the cosines of the nearer one in cumulative probability
        x = np.linspace(0.0, spectrum.xs[-1], 40001)
        p, F = np.interp(x, spectrum.xs, spectrum.pdf), np.interp(x, spectrum.xs, spectrum.cdf)
        means = np.array([np.trapezoid(t.xs * t.pdf, t.xs) for t in cosines.function1ds])
        k = np.clip(np.searchsorted(spectrum.cdf, F, side="right") - 1, 0, len(means) - 2)
        k += F - spectrum.cdf[k] > spectrum.cdf[k + 1] - F
        assert np.trapezoid(x * p, x) == pytest.approx(star + top / 2, rel=1e-3)
        assert np.trapezoid(np.sqrt(x) * means[k] * p, x) == pytest.approx(np.sqrt(star), rel=1e-3)


def test_no_phase_space_below_the_threshold():
    with pytest.raises(ValueError, match="below the threshold"):
        tabulateJoint(PhaseSpace(3, 2.99562, 1.0, 1.9968, -2.2247e6, 3e6, 2e7), TabulationOptions())
