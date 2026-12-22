"""An evaluation stated at a temperature (IRDFF-II, 293.6 K) is broadened from there."""

import numpy as np
import pytest

from kika import algebra
from kika.hdf5 import processing as P
from kika.nuclear_data import model as m
from kika.processing.doppler import DopplerOptions, UnsupportedDopplerError

OPTIONS = DopplerOptions(rtol=1e-5, atol=1e-12)


def _suite(tables, kelvin, parameters=False):
    from pathlib import Path

    import kika

    suite = kika.read(Path(__file__).resolve().parents[2] / "endf/tests/data/micro_fe56_structural.endf",
                      covariances=False)
    suite.styles.add(m.CrossSectionReconstructed(label="recon", derivedFrom="eval"))
    suite.styles["eval"].temperature = m.PhysicalQuantity(kelvin, "K")
    if not parameters:
        suite.resonances = None
    for reaction in suite.reactions:
        if reaction.ENDF_MT in tables:
            x, y = tables[reaction.ENDF_MT]
            reaction.crossSection["recon"] = m.XYs1d(xs=x, ys=y, label="recon")
    return suite


def _tables():
    x = np.unique(np.r_[np.geomspace(1e-5, 1e4, 400), 100.0 + np.linspace(-3.0, 3.0, 1201)])
    return {2: (x, 5.0 + 40.0 / (1.0 + ((x - 100.0) / 0.2) ** 2)), 102: (x, 1.0 / np.sqrt(x))}


def _label(suite, mt):
    return next(r.label for r in suite.reactions if r.ENDF_MT == mt)


def test_from_its_own_temperature_and_from_zero_kelvin_are_the_same():
    cold = _suite(_tables(), 0.0)
    direct = P._broadened(cold, 900.0, np.inf, OPTIONS)[0]
    warm = P._broadened(cold, 293.6, np.inf, OPTIONS)[0]
    stated = _suite({mt: P._flatten(warm[_label(cold, mt)]) for mt in (2, 102)}, 293.6)
    twice = P._broadened(stated, 900.0, np.inf, OPTIONS)[0]
    q = np.unique(np.r_[np.geomspace(1.1e-5, 9e3, 300), np.linspace(95.0, 105.0, 400)])
    for mt in (2, 102):
        a, b = (algebra.evaluate(*P._flatten(f[_label(cold, mt)]), 2, q) for f in (direct, twice))
        np.testing.assert_allclose(b, a, rtol=1e-4)


def test_at_its_own_temperature_nothing_is_broadened():
    tables = _tables()
    suite = _suite(tables, 293.6)
    same = P._broadened(suite, 293.6, np.inf, OPTIONS)[0]
    for mt, (x, y) in tables.items():
        got = P._flatten(same[_label(suite, mt)])
        np.testing.assert_array_equal(got[0], x)
        np.testing.assert_array_equal(got[1], y)


def test_below_its_own_temperature_is_refused():
    with pytest.raises(UnsupportedDopplerError, match="at 293.6 K: they cannot be taken to 200 K"):
        P._broadened(_suite(_tables(), 293.6), 200.0, np.inf, OPTIONS)


def test_a_heated_background_with_resonance_parameters_is_refused():
    with pytest.raises(UnsupportedDopplerError) as error:
        P._broadened(_suite(_tables(), 293.6, parameters=True), 900.0, np.inf, OPTIONS)
    assert error.value.category == "mixed-source-temperature"
