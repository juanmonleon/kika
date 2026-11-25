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
    for mt in (51, 52, 53):
        assert _record(direct, 3, mt, 1) == _record(TAPE, 3, mt, 1)
