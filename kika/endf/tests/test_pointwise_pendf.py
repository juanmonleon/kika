"""A PENDF from an ACE table or an OpenMC file: the cross sections it holds, at its temperatures."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import kika
from kika.endf.read_endf import read_endf
from kika.endf.writers.pointwise import _summed, fieldTable, seriesQM

H2 = Path(kika.__file__).parent / "hdf5" / "tests" / "data" / "H2.h5"
H1 = Path(kika.__file__).parent / "endf" / "tests" / "data" / "data_checks" / "micro_h1_b81_clean.endf"


def _tables(path):
    mf3 = read_endf(str(path), mf_numbers=[3]).mf[3].mt
    return {mt: (np.asarray(s.energies), np.asarray(s.cross_sections)) for mt, s in mf3.items()}


@pytest.mark.parametrize("fmt", ["hdf5", "ace"])
def test_the_pendf_holds_the_cross_sections_of_the_source(tmp_path, fmt):
    source, kelvin = H2, kika.conversion_plan([H2], "ace")[0]["temperatures"][0]
    if fmt == "ace":
        source = tmp_path / "h2.ace"
        kika.convert(H2, source, format="ace", temperatures=kelvin)
    suite = kika.read(source)
    report = kika.write(suite, tmp_path / "h2.pendf", format="pendf", temperatures=kelvin)
    assert any("cross sections only" in entry for entry in report.losses)
    found = _tables(tmp_path / "h2.pendf")
    style = next(s.label for s in suite.styles if s.label.startswith("heated"))
    for mt in (2, 102):
        form = suite.findReactionByENDF_MT(mt).crossSection[style]
        x, y = found[mt]
        assert np.allclose(np.interp(x, form.xs, form.ys), y, rtol=1e-5)
    x, y = found[1]
    assert np.allclose(sum(np.interp(x, *found[mt], left=0.0) for mt in found if mt in (2, 16, 102)), y, rtol=1e-5)


def test_the_header_is_one_njoy_reads(tmp_path):
    """LRP = 2 and a library number that is not negative, which would mark a group tape."""
    kika.convert(H2, tmp_path / "h2.pendf", format="pendf")
    head = (tmp_path / "h2.pendf").read_text().splitlines()[1]
    assert int(head[22:33]) == 2 and int(head[44:55]) >= 0
    assert kika.conversion_plan([tmp_path / "h2.pendf"], "ace")[0]["format"] == "pendf"


def test_a_temperature_the_file_does_not_hold_and_an_evaluation_are_refused(tmp_path):
    with pytest.raises(ValueError, match="no cross sections at 1234 K"):
        kika.write(kika.read(H2), tmp_path / "x.pendf", format="pendf", temperatures=1234.0)
    with pytest.raises(ValueError, match="kika.process"):
        kika.write(kika.read(H1), tmp_path / "x.pendf", format="pendf")
    assert not list(tmp_path.iterdir())


def test_a_step_stays_a_step():
    x, y = fieldTable([1.0, 2.0, np.nextafter(2.0, 3.0), 3.0], [1.0, 1.0, 5.0, 5.0])
    assert x.tolist() == [1.0, 2.0, 2.0, 3.0] and y.tolist() == [1.0, 1.0, 5.0, 5.0]
    x, y = _summed({1: (x, y), 2: (np.array([1.0, 3.0]), np.array([1.0, 1.0]))}, {1, 2})
    assert x.tolist() == [1.0, 2.0, 2.0, 3.0] and y.tolist() == [2.0, 2.0, 6.0, 6.0]


def test_the_mass_difference_q_is_that_of_the_ground_level():
    assert seriesQM(51, -1.0e6, {}) == 0.0
    assert seriesQM(601, -3.0e6, {600: -2.0e6, 601: -3.0e6}) == -2.0e6
    assert seriesQM(102, 2.2e6, {}) == 2.2e6
