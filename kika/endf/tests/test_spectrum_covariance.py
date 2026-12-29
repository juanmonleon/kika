"""The covariances of the spectra as a run delivers them: File 35 as it is read, on its mesh and in groups."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import kika
from kika.endf import read_endf
from kika.endf.spectrum_covariance import _checked, spectrum_covariance
from kika.processing.groups import Weight

DATA = Path(__file__).parent / "data"
BANDS = np.array([1e-5, 1e4, 1e5, 5e5, 1e6, 2e6, 4e6, 8e6, 2e7])


def of_file(path, sections, format="endf"):
    suite = kika.read(str(path), covariances=False)
    return spectrum_covariance(SimpleNamespace(source_format=format, cross_sections=lambda T: sections, _shared_suite=lambda category: (suite, {}),
                                               reconstruction=SimpleNamespace(path=path)), 0.0)


@pytest.fixture(scope="module")
def californium():
    path = DATA / "micro_cf252_pfns.endf"
    tape = read_endf(str(path))
    sections = {int(mt): (np.asarray(s.energies), np.asarray(s.cross_sections)) for mt, s in tape.mf[3].mt.items()}
    return of_file(path, sections), tape.mf[35].mt[18].subsections, sections


def test_what_file_35_says_comes_back(californium):
    found, stated, _ = californium
    assert found.quantities == (18,) and not found.notes
    assert [(r.low, r.high) for r in found.ranges()] == [(s.e1, s.e2) for s in stated]
    for got, wanted in zip(found.ranges(), stated):
        np.testing.assert_array_equal(got.covariance, wanted.matrix())
        assert got.recommended and got.average.sum() + got.outside == pytest.approx(1, rel=1e-9)


def test_groups_are_those_of_the_range_they_are_in(californium):
    found, stated, _ = californium
    limits = [stated[0].e1, stated[0].e2, stated[1].e2]
    got = found.groups(BANDS, Weight.constant(), [limits[0], 0.5 * limits[1], limits[1], limits[2]])
    np.testing.assert_array_equal(got.covariance(18, 0), got.covariance(18, 1))
    assert np.isfinite(got.deviation()[:, 1:-1]).all() and np.isnan(got.covariance(18, 0, 2)).all()
    assert max(got.checks.values()) < 1 and got.recommended().all()
    # The groups that the mesh of the evaluation covers whole take nothing from outside it.
    np.testing.assert_allclose(found.groups(stated[0].boundaries[1:], Weight.constant(), limits[:2]).covariance(),
                               stated[0].matrix()[1:, 1:], rtol=1e-12, atol=1e-30)


def test_a_range_written_from_zero(californium, tmp_path):
    found, stated, sections = californium
    text = (DATA / "micro_cf252_pfns.endf").read_text().splitlines(keepends=True)
    at = next(i for i, line in enumerate(text) if line[70:75] == "35 18") + 1
    assert float(text[at][:9]) == 1.0
    text[at] = " 0.000000+0" + text[at][11:]
    (tmp_path / "zero.endf").write_text("".join(text))
    again = of_file(tmp_path / "zero.endf", sections)
    first = again.ranges()[0]
    assert first.low == 0 and any("starts at 0 eV" in n for n in first.notes) and first.recommended
    np.testing.assert_array_equal(first.covariance, found.ranges()[0].covariance)
    np.testing.assert_allclose(first.average, found.ranges()[0].average, rtol=1e-12)
    incident = [1e-5, 0.5 * stated[0].e2, stated[0].e2]
    np.testing.assert_array_equal(again.groups(BANDS, Weight.constant(), incident).covariance(), found.groups(BANDS, Weight.constant(), incident).covariance())
    with pytest.raises(ValueError, match="range of incident energies"):
        _checked([(-1.0, 1.0, np.array([0.0, 1.0]), np.eye(1))])


def test_a_file_without_its_spectrum_is_said():
    found = of_file(DATA / "micro_u239_covcheck.endf", {})
    assert found.quantities == () and any("MF35/MT18 is not given" in n for n in found.notes)
    with pytest.raises(KeyError, match="no covariance of the spectrum"):
        found.ranges()


def test_the_same_from_gnds(californium, tmp_path):
    found, _, sections = californium
    path = tmp_path / "cf252.gnds.xml"
    kika.write(kika.read(str(DATA / "micro_cf252_pfns.endf")), str(path))
    again = of_file(path, sections, "gnds")
    assert again.quantities == (18,) and len(again.ranges()) == len(found.ranges())
    for a, b in zip(found.ranges(), again.ranges()):
        np.testing.assert_allclose(a.covariance, b.covariance, rtol=1e-12)
        np.testing.assert_allclose(a.average, b.average, rtol=1e-9)
