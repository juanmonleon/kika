"""Which photons the transport tables refuse, and what the report says of the delayed ones."""
from __future__ import annotations

from pathlib import Path

import pytest

from kika.endf.model_adapter import decodeReactionSuite
from kika.endf.read_endf import read_endf
from kika.nuclear_data.model import ConversionReport, Frame, cascadeEnergyLeft, cascadeLines
from kika.nuclear_data.model.endf_conversion import PHOTONS_VERBATIM_KEY
from kika.processing.photon_production import noteDelayedPhotons, notePhotons, requirePhotons

TAPES = Path(__file__).parents[2] / "endf/tests/data"


def _suite(name):
    return decodeReactionSuite(read_endf(str(TAPES / name)))[0]


def _modes(suite):
    return [mode for particle in suite.PoPs.particles.values()
            for mode in getattr(getattr(particle, "decayData", None), "decayModes", None) or ()
            if mode.photonEmissionProbabilities is not None]


@pytest.mark.parametrize("name", ["micro_hf182_photons.endf", "micro_i132m1_isomer_cascades.endf",
                                  "micro_n14_photons.endf", "micro_u235_photons.endf"])
def test_photons_the_model_holds_are_accepted(name):
    requirePhotons(_suite(name))


@pytest.mark.parametrize("value, refused", [(0.0, False), (1.00005, False), (1.01, True), (-0.1, True), (5.2e6, True)])
def test_an_emission_probability_is_between_0_and_1(value, refused):
    suite = _suite("micro_i132m1_isomer_cascades.endf")
    next(s for s in _modes(suite)[0].photonEmissionProbabilities.shells if s.label == "total").value = value
    if refused:
        with pytest.raises(ValueError, match=r"outside 0 to 1.*I132_e\d+ to I132"):
            requirePhotons(suite)
    else:
        requirePhotons(suite)


def test_photons_kept_as_text_are_refused():
    suite = _suite("micro_n14_photons.endf")
    suite.provenance.headerFields[PHOTONS_VERBATIM_KEY] = {"13/4": [], "14/4": [], "12/102": []}
    with pytest.raises(ValueError, match=r"MT4 \(MF13/14\), MT102 \(MF12\)"):
        requirePhotons(suite)


def test_the_report_says_what_the_delayed_photons_would_add():
    suite, report = _suite("micro_u235_fission_energy.endf"), ConversionReport()
    fission = next(r for r in suite.reactions if r.ENDF_MT == 18)
    noteDelayedPhotons(fission.outputChannel.fissionFragmentData, 18, report)
    release = fission.outputChannel.fissionFragmentData.fissionEnergyReleases[0]
    assert release.promptGammaEnergy is not None and len(report.approximations) == 1
    assert "7.28 MeV of prompt photons and 6.33 MeV of delayed" in report.approximations[0]
    assert "by 1.869" in report.approximations[0]


def test_the_report_says_when_a_total_is_not_the_sum_of_its_photons():
    suite, report = _suite("micro_n14_photons.endf"), ConversionReport()
    notePhotons(suite, 13.88, report)
    assert not any("total photon yield" in line for line in report.approximations)
    total = next(t for t in suite.sums.multiplicitySums if t.ENDF_MT == 28)
    total.multiplicity.form.ys = 1.5 * total.multiplicity.form.ys
    notePhotons(suite, 13.88, report)
    (line,) = [line for line in report.approximations if "total photon yield" in line]
    assert line.startswith("MT28") and "1.5 against 1 " in line


def test_the_report_says_how_far_centre_of_mass_photons_are():
    suite, report = _suite("micro_n14_photons.endf"), ConversionReport()
    photon = next(p for r in suite.reactions if r.ENDF_MT == 102 for p in r.outputChannel.products if p.pid == "photon")
    photon.distribution.forms["eval"].productFrame = Frame.centerOfMass
    top = float(photon.multiplicity.form.xs[-1])
    notePhotons(suite, 13.88, report)
    (line,) = [line for line in report.approximations if "centre-of-mass" in line]
    beta = (top * (top + 2 * 939.56542e6)) ** 0.5 / (top + 939.56542e6 * 14.88)
    assert line.startswith("1 photon") and f"up to {beta:.1e} " in line


def test_the_energy_a_cascade_leaves_is_what_its_photons_do_not_take():
    suite = _suite("micro_i132m1_isomer_cascades.endf")
    pops = suite.PoPs
    levels = [pid for pid, particle in pops.particles.items() if getattr(particle, "decayData", None) is not None]
    assert levels and all(cascadeEnergyLeft(pops, pid) == pytest.approx(0.0, abs=1e-3 * _energy(pops, pid)) for pid in levels)
    top = max(levels, key=lambda pid: _energy(pops, pid))
    lower = next(line.final for line in cascadeLines(pops, top) if line.initial == top and _energy(pops, line.final) > 0)
    reached = sum(mode.probability for mode in pops.particles[top].decayData.decayModes if mode.finalState() == lower)
    pops.particles[lower].decayData = None
    assert cascadeEnergyLeft(pops, top) >= 0.999 * reached * _energy(pops, lower)
    report = ConversionReport()
    notePhotons(suite, 130.8, report)
    assert any("end above the ground state" in line for line in report.approximations)


def _energy(pops, pid):
    energy = pops.particles[pid].energy
    return float(energy.convertedTo("eV").value) if energy is not None else 0.0
