"""MF34's frame and Legendre order counts, ENDF -> GNDS -> ENDF."""
import re
from pathlib import Path

import pytest

import kika
from kika.endf import read_endf

DATA = Path(__file__).resolve().parents[2] / "endf" / "tests" / "data"


def _sections(path):
    mf34 = read_endf(str(path), mf_numbers=[34]).mf[34]
    return {mt: [(s.nl, s.nl1, [(b.l, b.l1, b.lct) for b in s.sub_subsections])
                 for s in section._subsections]
            for mt, section in mf34.mt.items()}


@pytest.mark.parametrize("name, frame", [
    ("micro_ne20_covcheck.endf", "centerOfMass"),   # LCT=0, MF4 in the CM
    ("micro_u238_mf34_l0.endf", "lab"),             # LCT=1, with order 0 (LTT=3)
    ("micro_w186_covcheck.endf", "lab"),            # LCT=1 over an MF4 in the CM
])
def test_lct_and_the_order_counts_come_back(tmp_path, name, frame):
    suite = kika.read(DATA / name)
    kika.write(suite, tmp_path / "o.xml", format="gnds")
    covariances, = (tmp_path / "Covariances").glob("*.xml")
    assert set(re.findall(r'productFrame="(\w+)"', covariances.read_text())) == {frame}

    kika.write(kika.read(tmp_path / "o.xml"), tmp_path / "back.endf", format="endf")
    kika.write(suite, tmp_path / "direct.endf", format="endf")
    assert _sections(tmp_path / "back.endf") == _sections(DATA / name)
    assert _sections(tmp_path / "direct.endf") == _sections(DATA / name)


def test_writing_gnds_leaves_the_suite_as_it_was(tmp_path):
    suite = kika.read(DATA / "micro_ne20_covcheck.endf")
    frames = [s.form.productFrame for s in suite.covarianceSuite.covarianceSections
              if s.rowData.ENDF_MF == 34]
    kika.write(suite, tmp_path / "a.xml", format="gnds")
    kika.write(suite, tmp_path / "b.xml", format="gnds")
    assert [s.form.productFrame for s in suite.covarianceSuite.covarianceSections
            if s.rowData.ENDF_MF == 34] == frames
    assert (tmp_path / "a.xml").read_text().count("LCT=0") == len(frames)
    assert (tmp_path / "b.xml").read_text().count("LCT=0") == len(frames)
