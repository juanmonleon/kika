"""What a tape states reaches GNDS and comes back, where a conversion used to drop it."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import kika
from kika._nuclear_data import nuclear_data
from kika.endf import read_endf
from kika.endf.model_adapter.angular import _mixedParts, toEndfTab2
from kika.endf.model_adapter.derive.products import angularHeader
from kika._read import _noteUnreadSections
from kika.nuclear_data.model import (AngularTwoBody, ConversionReport, Legendre, Regions2d, XYs1d,
                                     XYs2d)



def _tape(library, name):
    path = (nuclear_data("endf") or Path("missing")) / library / name
    if not path.is_file():
        pytest.skip(f"needs {path}")
    return path


def _nndc(name):
    path = (nuclear_data("endf") or Path("missing")).parent / "gnds" / "endfb81" / name
    if not path.is_file():
        pytest.skip(f"needs {path}")
    return path


def _viaGnds(source, tmp_path, covariances=False):
    gnds, out = tmp_path / "out.gnds.xml", tmp_path / "out.endf"
    kika.write(kika.read(str(source), covariances=covariances), str(gnds), format="gnds")
    suite = kika.read(str(gnds), covariances=covariances)
    return suite, out, kika.write(suite, str(out), format="endf")


def _sections(path, mf, mt):
    key = f"{mf:2d}{mt:3d}"
    with open(path, encoding="latin-1") as handle:
        return [line[:66] for line in handle if line[70:75] == key]


def _floats(lines):
    from kika._records import parse_number

    return np.array([parse_number(line[k:k + 11]) or 0.0
                     for line in lines for k in range(0, 66, 11)])


def test_the_breakup_of_a_continuum_residual_survives(tmp_path):
    """C-12 (n,n'3a): MT91 with LR=23."""
    source = _tape("endfb81", "n-006_C_012.endf")
    assert read_endf(str(source)).mf[3].mt[91]._lr == 23
    _, out, _ = _viaGnds(source, tmp_path)
    assert read_endf(str(out)).mf[3].mt[91]._lr == 23


def _legendre(*energies):
    return XYs2d(function1ds=[Legendre(coefficients=[1.0, 0.1], outerDomainValue=e)
                              for e in energies])


def _tabulated(*energies):
    return XYs2d(function1ds=[XYs1d(xs=[-1.0, 1.0], ys=[0.5, 0.5], outerDomainValue=e)
                              for e in energies])


def test_ltt3_with_a_repeated_energy_is_still_two_records():
    """Cr-50 and Cr-53: the repeated energy splits the Legendre half in two regions."""
    angular = Regions2d(function2ds=[_legendre(1.0, 2.0), _legendre(2.0, 3.0), _tabulated(3.0, 4.0)])
    assert angularHeader(AngularTwoBody(angular=angular), 2)["ltt"] == 3
    legendre, tabulated = _mixedParts(angular, 2)
    functions, _ = toEndfTab2(legendre)
    assert [f.outerDomainValue for f in functions] == [1.0, 2.0, 2.0, 3.0]
    assert [f.outerDomainValue for f in tabulated.function1ds] == [3.0, 4.0]


def test_ltt3_refuses_legendre_after_tabulated():
    angular = Regions2d(function2ds=[_legendre(1.0, 2.0), _tabulated(2.0, 3.0), _legendre(3.0, 4.0)])
    with pytest.raises(ValueError, match="LTT=3"):
        _mixedParts(angular, 2)


def test_a_sign_that_picks_no_channel_spin_gives_the_possible_one(tmp_path):
    """JEFF-4.0 Na-23 states AJ=-3 for L=1 and I=3/2, where only channel spin 2 gives J=3."""
    suite, out, report = _viaGnds(_tape("jeff40", "n_11-Na-023g.jeff"), tmp_path)
    for group in suite.resonances.resolved[0].formalism.spinGroups:
        for channel in group.channels:
            if channel.channelSpin and channel.L is not None and channel.resonanceReaction:
                if channel.label and "elastic" in str(channel.resonanceReaction):
                    assert abs(channel.L - channel.channelSpin) <= group.spin
                    assert group.spin <= channel.L + channel.channelSpin
    assert _sections(out, 2, 151) and not any("MF2" in loss for loss in report.losses)


def test_the_photon_of_an_lrf7_capture_needs_no_entry_in_pops(tmp_path):
    source = _tape("endfb81", "n-038_Sr_088.endf")
    _, out, report = _viaGnds(source, tmp_path)
    assert _sections(out, 2, 151) and not any("MF2" in loss for loss in report.losses)


def test_each_range_keeps_its_own_target_spin(tmp_path):
    """Sm-153 in ENDF/B-VIII.1: SPI is 5/2 in the resolved range, 3/2 in the unresolved one."""
    out = tmp_path / "out.endf"
    kika.write(kika.read(str(_nndc("n-062_Sm_153.endf.gnds.xml")), covariances=False),
               str(out), format="endf")
    (isotope,) = read_endf(str(out), mf_numbers=[2]).mf[2].mt[151].isotopes
    assert [r.parameters.spi for r in isotope.energy_ranges] == [2.5, 1.5]


def test_a_photon_yield_that_steps_with_its_shares_goes_back_to_law1(tmp_path):
    """JEFF-4.0 Hf-180 capture: the yield and the lines' shares jump at 1 keV."""
    source = _tape("jeff40", "n_72-Hf-180g.jeff")
    _, out, _ = _viaGnds(source, tmp_path)
    before, after = (kika.read(str(p), covariances=False).findReactionByENDF_MT(102)
                     for p in (source, out))

    def emitted(reaction, energy):
        return sorted(float(p.multiplicity.form.evaluate(energy))
                      for p in reaction.outputChannel.products if p.pid == "photon")

    for energy in (1.0, 999.0, 1001.0, 5.0e4):
        np.testing.assert_allclose(emitted(after, energy), emitted(before, energy),
                                   rtol=1e-5, atol=1e-12)


def test_delayed_families_without_spectra_lose_nothing(tmp_path):
    """MF1/455 without MF5/455 has no delayed spectrum to write, so none is reported lost."""
    source = _tape("endfb81", "n-096_Cm_240.endf")
    assert _sections(source, 1, 455) and not _sections(source, 5, 455)
    _, out, report = _viaGnds(source, tmp_path)
    assert _sections(out, 1, 455)
    assert not any("MT455" in loss or "Delayed" in loss for loss in report.losses)


def test_delayed_rates_alone_are_written_as_unspecified_families(tmp_path):
    """Es-255 (JEFF-4.0) gives six rates and nothing else: GNDS says the rest is unspecified."""
    suite = kika.read(_tape("jeff40", "n_99-Es-255g.jeff"), covariances=False)
    path = tmp_path / "es255.xml"
    report = kika.write(suite, path, format="gnds")
    assert any("written unspecified" in note for note in report.warnings)
    families = ET.parse(path).getroot().findall(".//delayedNeutrons/delayedNeutron")
    assert len(families) == 6
    for family in families:
        assert [child.tag for child in family.find("product/multiplicity")] == ["unspecified"]
        assert [child.tag for child in family.find("product/distribution")] == ["unspecified"]


def test_a_two_body_photon_gets_its_energy_from_q(tmp_path):
    """H-1 capture from NNDC's GNDS, which states no energy for it: AWP is Q less the recoil."""
    out = tmp_path / "out.endf"
    report = kika.write(kika.read(str(_nndc("n-001_H_001.endf.gnds.xml")), covariances=False),
                        str(out), format="endf")
    tape = _floats(_sections(_tape("endfb81", "n-001_H_001.endf"), 6, 102))
    written = _floats(_sections(out, 6, 102))
    np.testing.assert_allclose(written, tape, rtol=2e-5)
    assert any("two-body photon" in note for note in report.approximations)


@pytest.mark.parametrize("name", ["n_75-Re-185g.jeff", "n_53-I-129g.jeff"])
def test_mf32_with_rounded_parameters_crosses_gnds(name, tmp_path):
    """JEFF-4.0 repeats File 2's parameters in MF32 to fewer figures; the uncertainties are kept."""
    source = _tape("jeff40", name)
    _, out, report = _viaGnds(source, tmp_path, covariances=True)
    before, after = (_floats(_sections(p, 32, 151)) for p in (source, out))
    assert before.size == after.size
    np.testing.assert_allclose(after, before, rtol=1e-2)
    assert not any("MF32" in loss for loss in report.losses)


@pytest.mark.parametrize("library, name", [
    ("jeff40", "n_71-Lu-175g.jeff"), ("jeff40", "n_45-Rh-103g.jeff"), ("jeff40", "n_29-Cu-063g.jeff"),
    ("endfb81", "n-090_Th_229.endf"), ("endfb81", "n-078_Pt_192.endf"),
    ("jendl5", "n_095-Am-241.dat")])
def test_an_mf32_head_is_its_own_where_it_is_not_mf2s(library, name, tmp_path):
    """LFW, LAD, AP, EL, EH and AWRI: MF32 states other values than MF2 on these tapes."""
    source = _tape(library, name)
    _, out, _ = _viaGnds(source, tmp_path, covariances=True)

    def heads(path):
        isotope = read_endf(str(path), mf_numbers=[32]).mf[32].mt[151].isotopes[0]
        ranges = []
        for r in isotope.energy_ranges:
            own = (getattr(r.body, "counts", None) or getattr(r.body, "parameters", None)
                   or next(iter(getattr(r.body, "l_blocks", None) or ()), None))
            control = r.body.control
            ranges.append((r.el, r.eh, r.lrf, control.c2, control.l1, getattr(own, "c1", None)))
        return isotope.lfw, ranges

    assert heads(out) == heads(source)


def test_a_section_the_parser_refuses_is_in_the_report():
    """JEFF-4.0 Ni-59 MF33/MT42 is an LB=5 of one energy: it was only logged."""
    source = Path(__file__).resolve().parents[2] / "tests" / "data" / "micro_nb93_b81_mf40.endf"
    lines = source.read_text().splitlines(True)
    endf, report = read_endf(str(source)), ConversionReport()
    _noteUnreadSections(lines, endf, report)
    assert not report.losses
    del endf.mf[40].mt[4]
    endf.mf[40].parse_errors[4] = "ValueError: why"
    _noteUnreadSections(lines, endf, report)
    assert [loss[:65] for loss in report.losses] == [
        "MF40/MT4 is on the tape and could not be read (ValueError: why); "]
    assert report.isCleanFor("cross-sections"), "a lost covariance does not stop a 0 K reconstruction"
    del endf.mf[3].mt[4]
    _noteUnreadSections(lines, endf, report)
    assert len(report.losses) == 2 and not report.isCleanFor("cross-sections")


@pytest.mark.parametrize("library, name, orphans", [
    ("jeff40", "n_17-Cl-035g.jeff", {11, 17, 24, 33, 34, 41, 42, 45, 106, 115, 116, 117}),
    ("jeff40", "n_17-Cl-037g.jeff", {11, 24, 25, 33, 34, 41, 42, 45, 106, 112, 115, 116, 117}),
    ("jeff40", "n_24-Cr-050g.jeff", {22}),
    ("jeff40", "n_94-Pu-238g.jeff", {103, 107}),
    ("endfb81", "n-026_Fe_056.endf", set())])
def test_a_covariance_of_a_reaction_the_tape_lacks_is_said(library, name, orphans):
    """MF33 about MTs with no MF3: as sections (Cl-35, Cl-37), a production only (Cr-50 MT22),
    or only as the other reaction of a block (Pu-238); Fe-56's MT103 is a sum kika builds."""
    report = kika.read(_tape(library, name)).report
    said = {int(m.split(":")[0][7:]) for m in report.warnings + report.losses
            if m.startswith("MF33/MT") and ("reaction it does not state" in m or "no MF3 for it" in m)}
    assert said == orphans
