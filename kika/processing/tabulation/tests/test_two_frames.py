"""An energy in the laboratory with a cosine isotropic in the centre of mass, against a sampled emission."""
from __future__ import annotations

import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing.tabulation import TabulationContext, tabulateDistribution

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
