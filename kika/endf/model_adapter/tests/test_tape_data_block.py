"""kika's GNDS carries what the tape states and GNDS cannot, and its ENDF states it again."""
from __future__ import annotations

from pathlib import Path

import pytest

import kika
from kika.nuclear_data.model.endf_conversion import EndfTapeData

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"
PREFIX = "not in the GNDS file, kept only in the suite's ENDF provenance"


def _sections(path, mf):
    """MF's sections as their records' numbers: a blank field and a 0 state the same."""
    from kika._records import parse_number

    def record(line):
        return [parse_number(line[k:k + 11]) or 0 for k in range(0, 66, 11)]

    out = {}
    for line in open(path, encoding="latin-1"):
        if line[70:72].strip() == str(mf) and int(line[72:75] or 0):
            out.setdefault(int(line[72:75]), []).append(record(line))
    return out


def _roundTrip(tape, tmp_path, covariances=False):
    suite = kika.read(str(tape), covariances=covariances)
    report = kika.write(suite, tmp_path / "out.xml", format="gnds")
    back = kika.read(tmp_path / "out.xml", covariances=covariances)
    kika.write(back, tmp_path / "back.endf", format="endf", mat=suite.provenance.mat)
    return report, back, tmp_path / "back.endf"


def _stripped(gnds, tmp_path):
    import re

    text = re.sub(r'\n\s*<institution label="KIKA::[^"]*">.*?</institution>', "",
                  Path(gnds).read_text(encoding="utf-8"), flags=re.S)
    (tmp_path / "stripped.xml").write_text(text, encoding="utf-8")
    return tmp_path / "stripped.xml"


@pytest.mark.tape
def test_a_level_qm_off_its_pops_energy_comes_back(zr90_b81_tape, tmp_path):
    """B-VIII.1 Zr-90 MT651: QM -6128816 eV, where QI plus Y89_e1's PoPs energy gives -6128786."""
    report, back, endf = _roundTrip(zr90_b81_tape, tmp_path)
    assert not [m for m in report.losses if m.startswith(PREFIX) and "MF3/" in m]
    assert EndfTapeData.of(back).nodes["suite.reactions[MT651]"]["qm"] == -6128816.0
    assert _sections(endf, 3)[651] == _sections(zr90_b81_tape, 3)[651]

    bare = kika.read(_stripped(tmp_path / "out.xml", tmp_path), covariances=False)
    assert EndfTapeData.of(bare) is None
    kika.write(bare, tmp_path / "bare.endf", format="endf", mat=4025)
    assert _sections(tmp_path / "bare.endf", 3)[651][1][0] == -6128786.0


@pytest.mark.tape
def test_a_mat_the_table_does_not_give_comes_back(sr85_b81_tape, tmp_path):
    """B-VIII.1 numbers Sr-85 3828 (ENDF-6's 3825 + 3 per mass unit), the MAT table Sr-86."""
    suite = kika.read(str(sr85_b81_tape), covariances=False)
    kika.write(suite, tmp_path / "out.xml", format="gnds")
    back = kika.read(tmp_path / "out.xml", covariances=False)
    assert EndfTapeData.of(back).nodes["suite"]["mat"] == 3828
    kika.write(back, tmp_path / "back.endf", format="endf")
    assert {line[66:70] for line in open(tmp_path / "back.endf") if line[70:72].strip() not in ("", "0")} \
        == {"3828"}


def test_the_block_reads_back_what_it_wrote():
    import xml.etree.ElementTree as ET

    import numpy as np

    from kika.gnds import tape_data

    data = EndfTapeData(nodes={"suite": {"headerFields": {16: [" 4.0+4", (1, 2.5)], "x": None}}},
                        mf32={"awri": {0: 102.021, 1: 0.1 + 0.2}},
                        background={"MT1": np.array([1e-5, 862047.8])})
    institution = ET.Element("institution")
    tape_data.write(institution, data)
    back = tape_data.read(ET.fromstring(ET.tostring(institution))[0])
    assert back.nodes == data.nodes and back.mf32 == data.mf32
    assert back.background["MT1"].tolist() == [1e-5, 862047.8]


@pytest.mark.parametrize("tape, sections", [
    ("micro_u235_fission_energy.endf", [(1, 458)]),
    ("micro_u235_mf6.endf", [(6, 18)]),
    ("micro_am241_activation.endf", [(8, 102)]),
    ("micro_fe56_photons.endf", [(12, 52), (12, 55), (14, 52), (14, 55)]),
    ("micro_tsl_sch4.endf", [(7, 2), (7, 4)]),
])
def test_the_sections_the_reader_kept_for_the_tape_come_back(tape, sections, tmp_path):
    report, back, endf = _roundTrip(DATA / tape, tmp_path)
    assert not [m for m in report.losses if m.startswith(PREFIX)]
    for mf, mt in sections:
        assert _sections(endf, mf).get(mt) == _sections(DATA / tape, mf)[mt], (mf, mt)


@pytest.mark.tape
@pytest.mark.parametrize("name", ["cl37_b81_tape", "co59_b81_tape", "dy162_b81_tape", "u233_b81_tape"])
def test_mf2_values_gnds_cannot_hold_come_back(name, request, tmp_path):
    """Cl-37's LFW, Co-59's unsigned AJ, Dy-162's HEAD AWR and AWRI per l, U-233's rows of one energy."""
    tape = request.getfixturevalue(name)
    report, back, endf = _roundTrip(tape, tmp_path)
    assert not [m for m in report.losses if m.startswith(PREFIX) and "MF2/" in m]
    assert _sections(endf, 2)[151] == _sections(tape, 2)[151]


@pytest.mark.tape
def test_a_per_l_awri_the_block_holds_is_not_declared_lost(dy162_b81_tape, tmp_path):
    from kika.gnds.encode import writeReactionSuite
    from kika.nuclear_data.model.endf_conversion import EndfTapeData

    suite = kika.read(str(dy162_b81_tape), covariances=False)
    awri = "per-group atomicWeightRatio"
    assert not [m for m in kika.write(suite, tmp_path / "out.xml", format="gnds").losses if awri in m]
    _, bare = writeReactionSuite(suite, tapeData=EndfTapeData())
    assert [m for m in bare.losses if awri in m]
