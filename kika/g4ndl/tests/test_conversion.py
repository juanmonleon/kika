"""ENDF and GNDS suites written for Geant4: what its samplers need of a table."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import kika
from kika.g4ndl._linear import STEP_WIDTH, histogramSteps
from kika.g4ndl._spectra import TABLE_TOLERANCE, geant4SamplesIt, tabulated
from kika.g4ndl.encode import suiteProcesses
from kika.g4ndl.inelastic_encode import _energy
from kika.g4ndl.tests.test_from_endf import FE56
from kika.nuclear_data.model import (ConversionReport, Evaporation, MadlandNix, PhysicalQuantity,
                                     SimpleMaxwellianFission, XYs1d)

DATA = Path(kika.__file__).parent / "endf" / "tests" / "data"


def _spectrum(name, mt):
    suite = kika.read(DATA / name, covariances=False)
    product = suite.findReactionByENDF_MT(mt).outputChannel.products[0]
    return product.distribution["eval"].energy


def _evaporation(u=2.08382e6, theta=(0.4e6, 1.1e6)):
    return Evaporation(U=PhysicalQuantity(value=u, unit="eV"),
                       theta=XYs1d(xs=np.array([2.1e6, 2.0e7]), ys=np.array(theta)))


# ------------------------------------------------------------------ histograms

def test_histogram_steps_keep_the_function_and_its_integral():
    x, y = np.array([0.0, 1.0, 3.0, 4.0]), np.array([2.0, 5.0, 1.0, 0.0])
    xs, ys, pairs = histogramSteps(x, y, [(4, 1)])
    assert [c for _, c in pairs] == [2] and pairs[-1][0] == xs.size
    assert np.array_equal(np.interp([0.5, 2.0, 3.5], xs, ys), [2.0, 5.0, 1.0])
    assert np.trapezoid(ys, xs) == pytest.approx(2.0 + 10.0 + 1.0, rel=10 * STEP_WIDTH)
    assert np.all(np.diff(xs) > 1e-6 * xs[1:])           # Geant4 takes closer nodes as one


def test_only_the_histogram_region_is_stepped():
    x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.0, 2.0, 4.0, 8.0])
    xs, ys, pairs = histogramSteps(x, y, [(2, 5), (3, 1), (4, 2)])
    assert [c for _, c in pairs] == [5, 2]
    assert ys.tolist() == [1.0, 2.0, 2.0, 4.0, 8.0]


# ------------------------------------------------------------- parametric laws

def _sampledCumulative(x, y):
    """What ``G4ParticleHPVector::Sample`` gives each bin: it redraws the bin on a rejection."""
    mean, top = 0.5 * (y[1:] + y[:-1]), np.maximum(y[1:], y[:-1])
    q = mean * np.diff(x) * mean / top
    return np.concatenate([[0.0], np.cumsum(q)]) / q.sum()


def test_an_evaporation_stops_at_e_minus_u_and_is_sampled_within_the_tolerance():
    law = _evaporation()
    assert geant4SamplesIt(law) is None
    for table in tabulated(law).function1ds:
        energy, x = table.outerDomainValue, np.asarray(table.xs)
        assert x[-1] == pytest.approx(law.upperBound(energy), rel=1e-12)
        fine = np.linspace(0.0, x[-1], 20001)
        density = law.evaluate(energy, fine)
        exact = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]))])
        exact /= exact[-1]
        sampled = np.interp(x, fine, exact)
        assert np.abs(_sampledCumulative(x, np.asarray(table.ys)) - sampled).max() \
            < 2 * TABLE_TOLERANCE


def test_the_tables_are_dense_enough_between_incident_energies():
    law = _evaporation()
    tables = tabulated(law).function1ds
    for a, b in zip(tables[:-1], tables[1:]):
        energy = 0.5 * (a.outerDomainValue + b.outerDomainValue)
        share = np.linspace(0.0, 1.0, 501)
        top = law.upperBound(energy)

        def cumulative(f, end):
            x = share * end
            c = np.concatenate([[0.0], np.cumsum(0.5 * (f(x)[1:] + f(x)[:-1]))])
            return c / c[-1]

        # Geant4 scales E' by the two tables' ends and mixes them.
        mixed = 0.5 * sum(cumulative(lambda x, t=t: np.interp(x, t.xs, t.ys), t.xs[-1])
                          for t in (a, b))
        exact = cumulative(lambda x: law.evaluate(energy, x), top)
        assert np.abs(mixed - exact).max() < 2 * TABLE_TOLERANCE


def test_a_law_geant4_samples_as_evaluated_stays_a_law():
    fission = SimpleMaxwellianFission(U=PhysicalQuantity(value=-3.0e7, unit="eV"),
                                      theta=XYs1d(xs=np.array([1e-5, 2e7]),
                                                  ys=np.array([1.3e6, 1.5e6])))
    assert geant4SamplesIt(fission) <= TABLE_TOLERANCE
    report = ConversionReport()
    body = _energy(fission, {}, "MT18", report)
    assert [p.law for p in body.partials] == [7]


def _delayedFamilies(fractions):
    """Families with a general evaporation and ``fractions[k]`` of a flat delayed nu-bar at each end."""
    from types import SimpleNamespace as NS
    from kika.nuclear_data.model import GeneralEvaporation

    energies = np.array([1e-5, 2e7])
    law = GeneralEvaporation(U=PhysicalQuantity(value=-3.0e7, unit="eV"),
                             theta=XYs1d(xs=energies, ys=np.ones(2)),
                             g=XYs1d(xs=np.array([0.0, 1e5, 5e5, 1e6]),
                                     ys=np.array([1e-6, 2e-6, 1e-6, 0.0])))
    return [NS(label=str(k), product=NS(
        distribution={"eval": NS(energy=law)},
        multiplicity=NS(form=XYs1d(xs=energies, ys=0.016 * np.array(f)))))
        for k, f in enumerate(fractions)], NS(multiplicity=NS(form=XYs1d(
            xs=energies, ys=np.full(2, 0.016))))


@pytest.mark.parametrize("fractions, law", [(((0.3, 0.3), (0.7, 0.7)), 5),
                                            (((0.3, 0.4), (0.7, 0.6)), 1)])
def test_delayed_spectra_are_tables_when_the_family_fractions_vary(fractions, law):
    from kika.g4ndl.fission_model import _delayedBody

    families, nubar = _delayedFamilies(fractions)
    body = _delayedBody(families, nubar, {}, "MF5/455", ConversionReport())
    assert [p.law for p in body.partials] == [law, law]
    assert [list(p.probability.y) for p in body.partials] == [pytest.approx(f) for f in fractions]


@pytest.mark.parametrize("name, mt, kind", [("micro_o17_mf5_weighted.endf", 16, None),
                                            ("micro_am241_mf5_lf12.endf", 18, MadlandNix)])
def test_the_tapes_laws_geant4_misreads_are_written_as_tables(name, mt, kind):
    form = _spectrum(name, mt)
    assert kind is None or isinstance(form, kind)
    report = ConversionReport()
    body = _energy(form, {}, f"MT{mt}", report)
    assert {p.law for p in body.partials} == {1}
    assert any("written as tables" in a for a in report.approximations)


# ----------------------------------------------------------------- what is there

def test_a_radionuclide_production_is_not_a_process():
    suite = kika.read(DATA / "micro_os191_mf10_fission.endf", covariances=False)
    assert suite.findReactionByENDF_MT(18) is not None
    assert suiteProcesses(suite) == ["elastic"]


# ----------------------------------------------------------------------- GNDS

def test_gnds_and_endf_write_the_same_files(tmp_path):
    from kika.processing.resonances import attach_reconstruction, reconstruct_suite

    tape = kika.read(FE56, covariances=False)
    attach_reconstruction(tape, reconstruct_suite(tape))
    kika.write(tape, tmp_path / "fe56.xml", format="gnds")
    for suite, name in ((tape, "endf"), (kika.read(tmp_path / "fe56.xml"), "gnds")):
        before = suite.provenance
        kika.write(suite, tmp_path / name, format="g4ndl")
        assert suite.provenance is before
    files = [sorted(f.relative_to(tmp_path / n) for f in (tmp_path / n).rglob("*") if f.is_file())
             for n in ("endf", "gnds")]
    assert files[0] == files[1] and files[0]
    for f in files[0]:
        endf, gnds = ((tmp_path / n / f).read_bytes() for n in ("endf", "gnds"))
        if f.parts[0] == "Elastic" and "FS" in f.parts:
            # The tape states the 3.905 MeV distribution twice, identical; GNDS holds it once.
            changed = [set(a.split(b"\n")) - set(b.split(b"\n"))
                       for a, b in ((endf, gnds), (gnds, endf))]
            assert all(len(lines) <= 2 for lines in changed)
        else:
            assert endf == gnds, f
