"""The tapes of Files 34, 35 and 40 that a run writes, and what they say is not in them."""
from pathlib import Path

import numpy as np
import pytest

from kika.cov.parse_covmat import read_covfil
from kika.endf import ProcessingOutputError, ProcessingPlan, multigroup_tapes, process_endf
from kika.endf.multigroup_tapes import _added, _orders
from kika.processing.covariances.angular import LAB
from kika.processing.groups import Weight

pytestmark = pytest.mark.filterwarnings("ignore")
DATA = Path(__file__).parent / "data"
EDGES, FAST, FLUX = [1e-5, 1e3, 1e5, 1e6, 5e6, 1.4e7, 2e7], [1.2e7, 1.5e7, 2e7], Weight.slowing_down()
PLAN = ProcessingPlan(temperatures=(), urr=False, heating=False, workers=1)


def without_resonances(name, folder):
    """A run of a small tape that says it has File 2 and does not."""
    lines = (DATA / name).read_bytes().split(b"\n")
    at = next(i for i, line in enumerate(lines) if line[70:75] == b" 1451")
    lines[at] = lines[at][:22] + b"         -1" + lines[at][33:]
    (folder / name).write_bytes(b"\n".join(lines))
    return process_endf(folder / name, PLAN)


@pytest.fixture(scope="module")
def iron():
    return process_endf(DATA / "micro_fe56_xs_and_angular.endf", PLAN)


def test_the_average_cosine_goes_to_its_own_tape(iron, tmp_path):
    paths = iron.write_multigroup(tmp_path, FAST, FLUX, formats="covfil")
    tape = next(p for p in paths if p.name == "Fe56_0K_mf34.gendf")
    found = iron.angular_covariance().groups(FAST, FLUX)
    found.frame = LAB
    back, average = read_covfil(str(tape)), found.average((2, 1))
    assert (back.reaction_rows, back.l_rows) == ([251], [1])
    np.testing.assert_allclose(back.legendre_coefficients[(26056, 251, 1)], average, rtol=1e-6)
    wanted = np.nan_to_num(found.covariance((2, 1), part="own") / np.outer(average, average))
    np.testing.assert_allclose(back.matrices[0], wanted, rtol=2e-6, atol=1e-12)
    details = iron.stages[-1].details
    assert details["tapes"] == [tape.name]
    assert any("5 other Legendre coefficients (File 34: MT2, orders 2 to 6), and the 15 between" in line for line in details["omitted"])
    page = paths[-1].read_text(encoding="utf-8")
    assert tape.name in page and "the elastic cross section, which weighs the average, is not in it" in page.replace("The uncertainty of ", "")


def test_without_covfil_the_page_says_where_they_are(iron, tmp_path):
    paths = iron.write_multigroup(tmp_path, "ECCO33", FLUX, formats="coverx")
    assert not any("_mf" in p.name for p in paths) and iron.stages[-1].details["tapes"] == []
    assert "<code>covfil</code> writes those as tapes of their own" in paths[-1].read_text(encoding="utf-8")


def test_each_range_of_a_spectrum_goes_to_its_own_tape(tmp_path):
    run = without_resonances("micro_cf252_pfns.endf", tmp_path)
    paths = run.write_multigroup(tmp_path / "out", EDGES, FLUX, formats="covfil")
    source = run.spectrum_covariance()
    tapes = [p for p in paths if "_mf35_" in p.name]
    assert [p.name[-7:] for p in tapes] == [f"{k}.gendf" for k in range(1, len(source.ranges()) + 1)]
    for tape, stated in zip(tapes, source.ranges()):
        found = source.groups(EDGES, FLUX, incident=[stated.low, stated.high])
        back, average = read_covfil(str(tape)), found.average()[0]
        assert back.metadata["incident_energy"] == pytest.approx(0.5 * (stated.low + stated.high), rel=1e-6)
        np.testing.assert_allclose(back.cross_sections[(98252, 18)], average, rtol=1e-6)
        wanted = np.nan_to_num(found.covariance(18, 0) / np.outer(average, average))
        np.testing.assert_allclose(back.matrices[0], wanted, rtol=2e-6, atol=1e-12)
    assert "no number of neutrons per fission" in paths[-1].read_text(encoding="utf-8")


def test_a_production_goes_to_its_own_tape(tmp_path):
    run = without_resonances("micro_mn54_b81_mf40.endf", tmp_path)
    edges = [2.2e7, 2.4e7, 2.6e7, 2.8e7]
    found = run.interval_covariance().groups(edges, FLUX)
    paths = run.write_multigroup(tmp_path / "out", edges, FLUX, formats="covfil")
    assert [p.name for p in paths if "_mf40" in p.name] == ["Mn54_0K_mf40.gendf", "Mn54_0K_mf40_2.gendf"]
    for path, label, product in zip(paths[1:], ("MT17 Mn52", "MT17 Mn52_e1"), ((25052, 0), (25052, 1))):
        back, average = read_covfil(str(path)), found.average(label)
        assert back.metadata["products"] == {17: product}
        np.testing.assert_allclose(back.cross_sections[(25054, 17)], average, rtol=1e-6)
        np.testing.assert_allclose(back.matrices[0], np.nan_to_num(found.relative_covariance(label)), rtol=2e-6, atol=1e-12)


def test_a_tape_that_does_not_read_back_stops_the_writing(tmp_path, monkeypatch):
    run = without_resonances("micro_cf252_pfns.endf", tmp_path)
    real = multigroup_tapes.read_covfil

    def other(path):
        out = real(path)
        out.matrices[0] = 2 * out.matrices[0]
        return out
    monkeypatch.setattr(multigroup_tapes, "read_covfil", other)
    with pytest.raises(ProcessingOutputError, match="did not read back"):
        run.write_multigroup(tmp_path / "out", EDGES, FLUX, formats="covfil")
    assert not list((tmp_path / "out").glob("*"))


def test_how_much_the_weight_adds():
    said = _added(np.array([1., 2., 0., 1.]), np.array([1.5, 2., .1, np.nan]), "the rate")
    assert "up to 1.5 times as large" in said and "1 group has a zero here and a deviation that is not" in said and "does not give what it adds in 1 group" in said
    assert "less than 0.5 %" in _added(np.ones(2), np.ones(2), "the rate")
    assert "less than" not in _added(np.ones(2), np.full(2, np.nan), "the rate")
    assert _orders([(2, 2), (2, 3), (2, 4), (51, 1)]) == "MT2, orders 2 to 4; MT51, order 1"
