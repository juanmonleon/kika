"""An isomeric target: ENDF/B-VIII.1 Am-242m1 (LIS=2, LISO=1) cut to MF3/MF4 MT51-53.

The target is its level, Am242_e2, named by the alias Am242_m1; MT51 onwards count the
target's other levels, so MT51-52 leave the ground state and level 1, MT53 level 3.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import kika
from kika.endf.model_adapter import decodeReactionSuite
from kika.endf.read_endf import read_endf
from kika.endf.writers.assemble import writeEndfTape

TAPE = Path(__file__).resolve().parents[2] / "tests" / "data" / "micro_am242m1_isomer_levels.endf"


def _record(path, mf, mt, index=0):
    lines = [line for line in Path(path).read_text().splitlines()
             if len(line) >= 75 and line[70:72].strip() == str(mf) and line[72:75].strip() == str(mt)]
    return lines[index][:66]


def test_the_target_is_its_level_by_its_alias():
    suite, _ = decodeReactionSuite(read_endf(str(TAPE)))
    assert suite.target == "Am242_m1"
    assert suite.PoPs.aliases["Am242_m1"].pid == "Am242_e2"
    assert suite.PoPs["Am242_m1"].nuclearLevel == 2


def test_levels_skip_the_target(tmp_path):
    suite, _ = decodeReactionSuite(read_endf(str(TAPE)))
    out = tmp_path / "am.gnds.xml"
    kika.write(suite, out, format="gnds")
    root = ET.parse(out).getroot()
    assert root.get("target") == "Am242_m1"
    residuals = {r.get("ENDF_MT"): {p.get("pid") for p in r.findall("outputChannel/products/product")}
                 - {"n", "photon"}
                 for r in root.iter("reaction")}
    assert residuals["51"] == {"Am242"}
    assert residuals["52"] == {"Am242_e1"}
    assert residuals["53"] == {"Am242_e3"}


def test_the_header_comes_back_through_gnds(tmp_path):
    suite, _ = decodeReactionSuite(read_endf(str(TAPE)))
    direct = tmp_path / "direct.endf"
    writeEndfTape(suite, direct)
    gnds = tmp_path / "am.gnds.xml"
    kika.write(suite, gnds, format="gnds")
    back = tmp_path / "back.endf"
    kika.write(kika.read(str(gnds)), back, format="endf")
    for written in (direct, back):
        # ELIS, STA, LIS, LISO
        assert _record(written, 1, 451, 1)[:44] == _record(TAPE, 1, 451, 1)[:44]
        assert Path(written).read_text().splitlines()[1][66:70] == "9547"
    for mt in (51, 52, 53):
        assert _record(direct, 3, mt, 1) == _record(TAPE, 3, mt, 1)


CD115M = TAPE.with_name("micro_cd115m1_isomer_cascade.endf")


def test_levels_cascade_through_the_isomer():
    # ENDF/B-VIII.1 Cd-115m1 (MF3/MF12 MT51, 52, 55): MF12 MT51 states the target's own
    # 181 keV decay; MT55's level decays into the target's, then on to the ground state.
    from kika.nuclear_data.model import cascadeLines

    suite, _ = decodeReactionSuite(read_endf(str(CD115M)))
    lines = {pid: [(line.energy, line.photons) for line in cascadeLines(suite.PoPs, pid)]
             for pid in ("Cd115_e1", "Cd115_e2", "Cd115_e5")}
    assert lines == {"Cd115_e1": [(181000.0, 1.0)], "Cd115_e2": [(229100.0, 1.0)],
                     "Cd115_e5": [(212900.0, 1.0), (181000.0, 1.0)]}


def test_mt51_of_an_isomer_has_no_photon():
    # The tape contradicts itself: MF3 QI = +ELIS takes MT51 to the ground state, MF12 MT51
    # puts it on the target's level. kika follows MF3, so a line on MT51 would count the
    # isomer's energy twice; NJOY reads MF12 as stated and emits it.
    suite, _ = decodeReactionSuite(read_endf(str(CD115M)))
    mt51 = suite.findReactionByENDF_MT(51)
    assert all(p.pid != "photon" for p in mt51.outputChannel.products)
    assert suite.PoPs.get("Cd115") is None or suite.PoPs.get("Cd115").decayData is None


def test_the_isomer_cascades_come_back_as_read(tmp_path):
    suite, _ = decodeReactionSuite(read_endf(str(CD115M)))
    direct = tmp_path / "direct.endf"
    writeEndfTape(suite, direct)
    gnds = tmp_path / "cd.gnds.xml"
    kika.write(suite, gnds, format="gnds")
    back = tmp_path / "back.endf"
    kika.write(kika.read(str(gnds)), back, format="endf")
    assert back.read_text().splitlines()[1][66:70] == "4853"
    for mt in (51, 52, 55):
        for index in range(3):
            assert _record(direct, 12, mt, index) == _record(CD115M, 12, mt, index)
        # through GNDS, NS is rebuilt from the level (the tape's counts one more)
        for index in (1, 2):
            assert _record(back, 12, mt, index) == _record(CD115M, 12, mt, index)


def test_the_neutron_target_has_a_mat():
    from types import SimpleNamespace

    from kika.endf.model_adapter.derive.suite import matFromTable

    assert matFromTable(SimpleNamespace(target="n", PoPs=None)) == 25
