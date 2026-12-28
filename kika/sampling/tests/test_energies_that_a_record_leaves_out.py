"""The energies that the File 33 record of a reaction leaves out are ``nan`` where it has a cross section, and not zero."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.cov.group_arithmetic import MixedKindsNeedCrossSections
from kika.endf.classes.mf33.mf33 import MF33MT, MF33NeedsCrossSections, NISubSubsectionRecord, Subsection
from kika.endf.model_adapter.covariances import decodeMF33MT
from kika.nuclear_data.model import CovarianceMatrix, Mixed
from kika.processing import mf33_needs_pendf
from kika.sampling.mf33_sampling import build_mf33_covariance, build_mf33_covariance_from_suite, hold_not_given, suite_needs_cross_sections

#: MT2 has two records with energies between them, MT51 starts at 1 and ends at 4, and MT102 covers all.
RECORDS = {2: [([1.0, 2.0], [0.01]), ([3.0, 5.0], [0.04])], 51: [([1.0, 2.0, 4.0], [0.09, 0.16])], 102: [([0.5, 5.0], [0.25])]}
GRID = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
WITH_51 = 0.02


def _record(grid, values):
    return NISubSubsectionRecord(lb=1, lt=0, e_table_k=list(grid), f_table_k=[*values, 0.0])


def _file():
    sections = {}
    for mt, records in RECORDS.items():
        subs = [Subsection(mat1=0, mt1=mt, nc=0, ni=len(records), ni_records=[_record(*r) for r in records])]
        if mt == 2:
            subs.append(Subsection(mat1=0, mt1=51, nc=0, ni=1, ni_records=[_record([0.5, 5.0], [WITH_51])]))
        sections[mt] = MF33MT(number=mt, _za=26056.0, _awr=55.4, _mat=2631, _subsections=subs)
    return SimpleNamespace(sections=sections)


def _sigma():
    flat = SimpleNamespace(energies=np.array([0.5, 5.0]), values=np.ones(2))
    return {2: flat, 102: flat, 51: SimpleNamespace(energies=np.array([1.0, 5.0]), values=np.ones(2))}


def _from_tape(sigma):
    return build_mf33_covariance(_file(), list(RECORDS), sigma)[0]


def _suite():
    return SimpleNamespace(covarianceSections=[s for section in _file().sections.values() for s in decodeMF33MT(section)[0]])


def _from_model(sigma):
    return build_mf33_covariance_from_suite(_suite(), None, sigma)[0]


def _variances(cov):
    return {int(r): np.diag(m) for r, c, m in zip(cov.reaction_rows, cov.reaction_cols, cov.matrices) if r == c}


@pytest.mark.parametrize("build", [_from_tape, _from_model])
def test_the_energies_left_out_are_nan_where_there_is_a_cross_section(build):
    cov = build(_sigma())
    assert list(cov.energy_grid) == GRID
    found = _variances(cov)
    np.testing.assert_allclose(found[2], [np.nan, 0.01, np.nan, 0.04, 0.04])
    np.testing.assert_allclose(found[51], [0.0, 0.09, 0.16, 0.16, np.nan])
    np.testing.assert_allclose(found[102], 0.25)


@pytest.mark.parametrize("build", [_from_tape, _from_model])
def test_the_covariance_with_another_reaction_is_nan_there_too(build):
    cov = build(_sigma())
    cross = next(m for r, c, m in zip(cov.reaction_rows, cov.reaction_cols, cov.matrices) if (r, c) == (2, 51))
    lost = np.zeros((5, 5), dtype=bool)
    lost[[0, 2]], lost[:, 4] = True, True
    np.testing.assert_array_equal(np.isnan(cross), lost)
    np.testing.assert_allclose(np.diag(cross)[[1, 3]], WITH_51)


def test_the_sampler_leaves_those_energies_unperturbed():
    held, record = hold_not_given(_from_tape(_sigma()), _sigma())
    found = _variances(held)
    np.testing.assert_allclose(found[2], [0.0, 0.01, 0.0, 0.04, 0.04])
    np.testing.assert_allclose(found[51], [0.0, 0.09, 0.16, 0.16, 0.0])
    assert {r["mt"]: r["energies"] for r in record} == {2: [(0.5, 1.0), (2.0, 3.0)], 51: [(4.0, 5.0)]}


def test_above_the_last_energy_of_the_cross_section_they_are_nan():
    sigma = _sigma() | {51: SimpleNamespace(energies=np.array([1.0, 4.0]), values=np.ones(2))}
    np.testing.assert_allclose(_variances(_from_tape(sigma))[51], [0.0, 0.09, 0.16, 0.16, np.nan])


@pytest.mark.parametrize("sigma", [None, {}, {2: _sigma()[2], 102: _sigma()[102]}])
@pytest.mark.parametrize("build", [_from_tape, _from_model])
def test_without_its_cross_section_the_matrix_is_refused(build, sigma):
    with pytest.raises(MF33NeedsCrossSections, match="MT51" if sigma else "pointwise_cross_sections"):
        build(sigma)


@pytest.mark.parametrize("mts, needs", [([2], True), ([51], False), ([102], False), ([51, 102], True), ([2, 51, 102], True), ([999], False)])
def test_what_needs_the_cross_section_depends_on_the_reactions_of_the_matrix(mts, needs):
    assert mf33_needs_pendf(_file(), mts) is needs
    assert suite_needs_cross_sections(_suite(), mts) is needs
    if len(mts) == 1:
        assert mf33_needs_pendf(_file(), mts[0]) is needs
    if needs:
        with pytest.raises(MF33NeedsCrossSections):
            build_mf33_covariance(_file(), mts, None)
    elif mts != [999]:
        assert not any(np.isnan(m).any() for m in build_mf33_covariance(_file(), mts, None)[0].matrices)


def _lumped_file():
    record = {851: ([1.0, 4.0], [0.04]), 102: ([0.5, 5.0], [0.25])}
    sections = {mt: MF33MT(number=mt, _za=26056.0, _awr=55.4, _mat=2631, _subsections=[
        Subsection(mat1=0, mt1=mt, nc=0, ni=1, ni_records=[_record(*r)])]) for mt, r in record.items()}
    for mt in (51, 52):
        sections[mt] = MF33MT(number=mt, _za=26056.0, _awr=55.4, _mat=2631, _mtl=851, _subsections=[])
    return SimpleNamespace(sections=sections)


def test_a_lumped_reaction_takes_the_sum_of_its_members():
    sigma = _sigma() | {52: SimpleNamespace(energies=np.array([2.0, 4.0]), values=np.ones(2))}
    found = _variances(build_mf33_covariance(_lumped_file(), [102, 851], sigma)[0])
    np.testing.assert_allclose(found[851], [0.0, 0.04, np.nan])
    with pytest.raises(MF33NeedsCrossSections, match="MT851"):
        build_mf33_covariance(_lumped_file(), [102, 851], {m: s for m, s in sigma.items() if m != 52})


def test_one_section_with_energies_between_its_records_is_not_given_as_one_matrix():
    itself, with_another = decodeMF33MT(_file().sections[2])[0]
    with pytest.raises(MixedKindsNeedCrossSections, match="energies between two of its parts"):
        CrossSectionCovariance.from_covariance_section(itself, nuclide=26056, mt=2)
    assert not np.isnan(CrossSectionCovariance.from_covariance_section(with_another, nuclide=26056, mt=2).matrices[0]).any()


def test_a_model_keeps_apart_two_records_with_energies_between_them():
    forms = [s.form for s in decodeMF33MT(_file().sections[2])[0]]
    assert isinstance(forms[0], Mixed)
    assert [list(c.rowGrid) for c in forms[0].components] == [[1.0, 2.0], [3.0, 5.0]]
    touching = _file().sections[2]
    touching.subsections[0].ni_records[1].e_table_k[0] = 2.0
    assert isinstance(decodeMF33MT(touching)[0][0].form, CovarianceMatrix)
