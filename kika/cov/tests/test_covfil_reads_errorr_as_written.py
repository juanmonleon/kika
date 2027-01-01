"""read_covfil reads ERRORR's output by ERRORR's own conventions (NJOY2016 ``errorr.f90``).

The files are two ERRORR outputs of the NJOY2016 test suite (``data/njoy2016``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kika.cov import CrossSectionCovariance, LegendreCovariance, read_covfil, write_covfil

NJOY = Path(__file__).parent / "data" / "njoy2016"
MF33 = NJOY / "test04_errorr_mf33.gendf"
MF34 = NJOY / "test15_errorr_mf34.gendf"


def test_a_mat_kika_does_not_know_takes_the_isotope_from_the_za_of_the_file():
    # MAT 1395 is U-235 of ENDF/B-V; the HEAD of MF1 gives ZA = 92235.
    cov = read_covfil(MF33)
    assert cov.isotopes == [92235]
    assert set(cov.cross_sections) == {(92235, 18), (92235, 102)}


def test_errorr_mf34_reads_its_pair_and_takes_the_unit_from_irelco(tmp_path):
    cov = read_covfil(MF34)
    assert (cov.num_matrices, cov.is_relative, cov.l_rows, cov.l_cols) == (1, [True], [1], [1])

    absolute = tmp_path / "irelco0.gendf"
    lines = MF34.read_text().split("\n")
    assert lines[19][33:44] == "          1"
    lines[19] = lines[19][:33] + "          0" + lines[19][44:]
    absolute.write_text("\n".join(lines))
    cov0 = read_covfil(absolute)
    assert cov0.is_relative == [False]
    np.testing.assert_array_equal(cov0.matrices[0], cov.matrices[0])


def test_an_mf34_section_of_another_reaction_still_reads_nmt1_from_the_head(tmp_path):
    grid = [1.0e-5, 1.0e3, 1.0e6, 2.0e7]
    cov = LegendreCovariance()
    cov.metadata.update(awr=55.45443, temperature=293.6)
    for l1, matrix in ((1, np.diag([0.01, 0.02, 0.03])), (2, np.full((3, 3), 0.001))):
        cov.add_matrix(isotope_row=26056, reaction_row=2, l_row=1, isotope_col=26056,
                       reaction_col=2, l_col=l1, matrix=matrix, energy_grid=grid,
                       is_relative=True, frame="unknown")
    path = tmp_path / "mt2.gendf"
    write_covfil(cov, path)
    again = read_covfil(path)
    assert (again.reaction_rows, again.l_cols, again.is_relative) == ([2, 2], [1, 2], [True, True])
    np.testing.assert_array_equal(again.matrices[1], cov.matrices[1])


def _records(path, mf):
    return [line[:66] for line in path.read_text().split("\n") if line[70:72].strip() == str(mf)]


def test_what_errorr_wrote_of_mf34_is_written_again_as_it_was(tmp_path):
    write_covfil(read_covfil(MF34), tmp_path / "again.gendf")
    for mf in (3, 34):
        assert _records(tmp_path / "again.gendf", mf) == _records(MF34, mf)


@pytest.mark.parametrize("metadata, mts, averages, mf, flag", [({"incident_energy": 2.5e5}, (18,), 5, 35, -12),
                                                               ({"products": {4: (41093, 1), 16: (41092, 0)}}, (4, 16), 3, 40, -14)])
def test_spectra_and_productions_come_back(tmp_path, metadata, mts, averages, mf, flag):
    grid = [1.0e-5, 1.0e3, 1.0e6, 2.0e7]
    cov = CrossSectionCovariance(num_groups=3, energy_grid=grid, energy_unit="eV", metadata={"awr": 92.1, "temperature": 0.0, **metadata})
    for i, mt in enumerate(mts):
        cov.add_matrix(41093, mt, 41093, mt, np.diag([0.01, 0.02, 0.03]) * (i + 1), is_relative=True)
        cov.cross_sections[(41093, mt)] = np.array([0.1, 0.3, 0.6])
    path = tmp_path / "tape.gendf"
    write_covfil(cov, path)
    lines = path.read_text().split("\n")
    assert {int(line[70:72]) for line in lines if line[72:75].strip() not in ("", "0")} == {1, averages, mf}
    assert int(lines[1][55:66]) == flag or int(lines[1][44:55]) == flag
    again = read_covfil(path)
    assert again.reaction_rows == list(mts) and {k: again.metadata[k] for k in metadata} == metadata
    np.testing.assert_array_equal(again.matrices, cov.matrices)
    np.testing.assert_array_equal(again.cross_sections[(41093, mts[0])], cov.cross_sections[(41093, mts[0])])
