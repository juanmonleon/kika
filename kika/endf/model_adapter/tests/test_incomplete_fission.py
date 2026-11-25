"""MF10/MT18 with one state IZAP=-1: ENDF/B-VIII.1 Os-191 cut to MF8/MF10/MF40 MT18.

The state is fission as a whole, with no product: a production with no product in kika's
model, so processing sees what MF8-10 state, and GNDS's incompleteReactions fission in a
GNDS file, as FUDGE writes it. MF40/MT18 is its covariance.
"""
from pathlib import Path

import pytest

import kika

TAPE = Path(__file__).resolve().parents[2] / "tests" / "data" / "micro_os191_mf10_fission.endf"


def _records(path, mf, mt):
    rows = []
    for line in Path(path).read_text().splitlines():
        if len(line) >= 75 and line[70:72].strip() == str(mf) and line[72:75].strip() == str(mt):
            rows.append([_number(line[i:i + 11]) for i in range(0, 66, 11)])
    return rows


def _number(field):
    field = field.strip()
    if not field:
        return None
    for i in range(len(field) - 1, 0, -1):
        if field[i] in "+-" and field[i - 1] not in "eE":
            return float(field[:i] + "e" + field[i:])
    return float(field)


def test_the_state_is_a_production_with_no_product():
    suite = kika.read(str(TAPE), covariances=True)
    assert len(suite.incompleteReactions) == 0
    (fission,) = [r for r in suite.productions if r.ENDF_MT == 18]
    assert (fission.id.fissionGenre, fission.outputChannel.genre) == ("total", "production")
    assert fission.outputChannel.Q.value == 2e8 and not fission.outputChannel.products
    (section,) = suite.covarianceSuite.covarianceSections
    assert section.rowData.href == "/reactionSuite/productions/production[@label='MT18']/crossSection"


def test_gnds_states_it_as_an_incomplete_fission(tmp_path):
    suite = kika.read(str(TAPE), covariances=True)
    kika.write(suite, tmp_path / "os.gnds.xml", format="gnds")
    text = (tmp_path / "os.gnds.xml").read_text(encoding="utf-8")
    incomplete = text[text.index("<incompleteReactions>"):]
    assert incomplete[:incomplete.index("</incompleteReactions>")].count('<reaction label="MT18" ENDF_MT="18"') == 1
    covariances = "".join(p.read_text(encoding="utf-8") for p in tmp_path.rglob("*covar*.xml"))
    assert "/incompleteReactions/reaction[@label='MT18']/crossSection" in covariances
    assert [r.ENDF_MT for r in suite.productions if r.ENDF_MT == 18] == [18]
    back = kika.read(str(tmp_path / "os.gnds.xml"), covariances=True)
    assert len(back.incompleteReactions) == 0 and [r.label for r in back.productions if r.ENDF_MT == 18] == ["MT18"]
    (section,) = back.covarianceSuite.covarianceSections
    assert section.rowData.href.endswith("/productions/production[@label='MT18']/crossSection")


@pytest.mark.parametrize("through", ["endf", "gnds"])
def test_mf8_mf10_and_mf40_come_back_record_for_record(tmp_path, through):
    suite = kika.read(str(TAPE), covariances=True)
    if through == "gnds":
        kika.write(suite, tmp_path / "os.gnds.xml", format="gnds")
        suite = kika.read(str(tmp_path / "os.gnds.xml"), covariances=True)
    kika.write(suite, tmp_path / "back.endf", format="endf")
    for mf in (8, 10, 40):
        assert _records(tmp_path / "back.endf", mf, 18) == _records(TAPE, mf, 18), f"MF{mf}"
