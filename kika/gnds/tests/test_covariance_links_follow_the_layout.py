"""Covariance links name GNDS's layout: MT18 a reaction with fission components, gas productions incomplete.

The micro tapes are cut from ENDF/B-VIII.1: Cm-250's MF3 MT18-21/38 with MF33 MT18, and
Li-7's MF3 MT203 with MF33 MT203.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest

import kika

DATA = Path(__file__).resolve().parents[2] / "endf" / "tests" / "data"


def _hrefs(covariances):
    return [s.rowData.href for s in covariances.covarianceSections]


@pytest.mark.parametrize("tape, written", [
    ("micro_cm250_chances_mf33.endf", "/reactions/reaction[@label='MT18']/crossSection"),
    ("micro_li7_gas_mf33.endf", "/incompleteReactions/reaction[@label='MT203']/crossSection"),
])
def test_every_covariance_link_resolves_and_reads_back(tape, written, tmp_path):
    suite = kika.read(str(DATA / tape), covariances=True)
    before = _hrefs(suite.covarianceSuite)
    out = tmp_path / "x.gnds.xml"
    kika.write(suite, out, format="gnds")
    assert _hrefs(suite.covarianceSuite) == before

    evaluation = ET.parse(out).getroot()
    links = [el.get("href") for el in ET.parse(tmp_path / "Covariances" / "x.gnds-covar.xml").iter()
             if (el.get("href") or "").startswith("$reactions#")]
    assert any(link.endswith(written) for link in links)
    for link in links:
        assert evaluation.find(link[len("$reactions#/reactionSuite/"):]) is not None, link

    back = kika.read(str(out), covariances=True)
    assert [h.replace("$reactions#", "") for h in _hrefs(back.covarianceSuite)] == before
