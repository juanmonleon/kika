"""Which photons the transport tables refuse, and what the report says of the delayed ones."""
from __future__ import annotations

from pathlib import Path

import pytest

from kika.endf.model_adapter import decodeReactionSuite
from kika.endf.model_adapter.photons import PHOTONS_VERBATIM_KEY
from kika.endf.read_endf import read_endf
from kika.nuclear_data.model import ConversionReport
from kika.processing.photon_production import noteDelayedPhotons, requirePhotons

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
