"""A G4NDL isotope processed into ACE, OpenMC HDF5 and PENDF, against the evaluation it came from."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

import kika
from kika._process import ProcessingRouteError
from kika.g4ndl import G4NDLUnsupportedError, IsotopeNotFoundError
from kika.g4ndl.endf_tape import writeEndfTape

DATA = Path(__file__).parent / "data"
CHECKS = Path(kika.__file__).parent / "endf" / "tests" / "data" / "data_checks"
H1 = CHECKS / "micro_h1_b81_clean.endf"


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    root = tmp_path_factory.mktemp("g4ndl")
    kika.convert(H1, root, format="g4ndl")
    return root


def test_it_gives_what_the_evaluation_gives(library, tmp_path):
    direct = kika.process(H1, temperatures=[600.0], workers=1)
    run = kika.process(library / "H1", temperatures=[600.0], workers=1)
    wanted, found = direct.cross_sections(600.0), run.cross_sections(600.0)
    assert set(found) == set(wanted)
    for mt, (x, y) in wanted.items():
        assert np.allclose(np.interp(x, *found[mt]), y, rtol=2e-3)
    for fmt in ("ace", "hdf5", "pendf"):
        assert all(Path(p).is_file() for p in run.write(tmp_path / fmt, fmt))
    ours = kika.read(next(p for p in (tmp_path / "ace").iterdir() if p.name != "xsdir"))
    assert {r.ENDF_MT for r in ours.reactions} == {2, 102}


def test_the_report_names_the_library_and_what_it_lacks(library):
    run = kika.process(library / "H1", workers=1)
    data = run.report_document().to_dict()
    assert data["header"]["file"] == "H1" and data["header"]["library"] == "G4NDL"
    assert "no probability tables" in data["choices"][0]["why"]


def test_the_tape_carries_the_reactions_and_their_products(library, tmp_path):
    suite = kika.read(library, format="g4ndl", target="H1")
    writeEndfTape(suite, tmp_path / "h1.endf")
    again = kika.read(tmp_path / "h1.endf")
    source = kika.read(H1)
    for mt in (2, 102):
        theirs = source.findReactionByENDF_MT(mt).outputChannel
        ours = again.findReactionByENDF_MT(mt).outputChannel
        assert ours.Q.value == theirs.Q.value
        assert {p.pid for p in ours.products} == {p.pid for p in theirs.products}


@pytest.mark.parametrize("name,file,parts,sections", [
    ("N14", "7_14_Nitrogen", ("capture", "inelastic"), {(12, 102), (14, 102), (15, 102), (13, 104), (3, 650)}),
    ("Pu244", "94_244_Plutonium", ("fission", "inelastic"),
     {(1, 452), (1, 458), (3, 18), (4, 19), (5, 18), (5, 20), (3, 51), (5, 91)}),
])
def test_the_sections_of_geant4_s_own_library(tmp_path, name, file, parts, sections):
    """Its capture, fission and inelastic files, beside an elastic lent by another nuclide of the test data."""
    for part in parts:
        shutil.copytree(DATA / part / "G4NDL-4.7.1", tmp_path / "lib", dirs_exist_ok=True)
    for kind in ("CrossSection", "FS"):
        (tmp_path / "lib" / "Elastic" / kind).mkdir(parents=True)
        shutil.copy(DATA / "JEFF-4.0" / "Elastic" / kind / "7_14_Nitrogen.z",
                    tmp_path / "lib" / "Elastic" / kind / f"{file}.z")
    writeEndfTape(kika.read(tmp_path / "lib", format="g4ndl", target=name), tmp_path / "tape.endf")
    lines = (tmp_path / "tape.endf").read_text().splitlines()
    assert sections <= {(int(line[70:72]), int(line[72:75])) for line in lines}
    again = kika.read(tmp_path / "tape.endf")
    assert {mt for mf, mt in sections if mf == 3} <= {r.ENDF_MT for r in list(again.reactions) + list(again.sums)}


def test_what_cannot_be_processed_says_why(library):
    with pytest.raises(IsotopeNotFoundError):
        kika.process(library / "Fe56")
    with pytest.raises(ProcessingRouteError):
        kika.process(library / "H1", kind="thermal")
    with pytest.raises(G4NDLUnsupportedError, match="natural"):
        kika.process(DATA / "G4NDL-4.7.1" / "Cnat")
