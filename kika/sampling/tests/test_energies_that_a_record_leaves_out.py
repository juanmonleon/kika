"""The energies that the File 33 record of a reaction leaves out are ``nan`` where it has a cross section, and not zero."""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest

from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.cov.group_arithmetic import MixedKindsNeedCrossSections, not_known_to_be_zero
from kika.endf.classes.mf1.mf1mt452 import MF1MT452
from kika.endf.classes.mf1.mf1mt455 import MF1MT455
from kika.endf.classes.mf1.mf1mt456 import MF1MT456
from kika.endf.classes.mf33.mf33 import MF33MT, MF33NeedsCrossSections, NCSubSubsection, NISubSubsectionRecord, Subsection
from kika.endf.model_adapter.covariances import decodeMF33MT
from kika.nuclear_data.model import CovarianceMatrix, Mixed
from kika.processing import mf33_needs_pendf
from kika.sampling.mf31_sampling import build_mf31_covariance
from kika.sampling.mf33_sampling import NO_CROSS_SECTION, build_mf33_covariance, build_mf33_covariance_from_suite, hold_not_given, suite_needs_cross_sections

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


@pytest.mark.parametrize("start, below", [(1.0e-5, True), (2.0e-5, False)])
def test_below_the_first_energy_of_the_cross_section_they_are_nan_unless_it_is_a_threshold(start, below):
    sigma = SimpleNamespace(energies=np.array([start, 5.0]), values=np.ones(2))
    np.testing.assert_array_equal(not_known_to_be_zero(sigma, [5.0e-6, start, 5.0]), [below, True])


@pytest.mark.parametrize("sigma", [None, {}])
@pytest.mark.parametrize("build", [_from_tape, _from_model])
def test_without_its_cross_section_the_matrix_is_refused(build, sigma):
    with pytest.raises(MF33NeedsCrossSections, match="pointwise_cross_sections"):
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
    defects = {}
    build_mf33_covariance(_lumped_file(), [102, 851], {m: s for m, s in sigma.items() if m != 52}, defects=defects)
    assert list(defects) == [851]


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


def _with_absolute_51():
    """The file of ``_file`` with an absolute part in the covariance of MT51."""
    file = _file()
    file.sections[51]._subsections[0].ni_records.append(NISubSubsectionRecord(lb=0, lt=0, e_table_k=[1.0, 4.0], f_table_k=[1e-4, 0.0]))
    return file


def _as_model(file):
    return SimpleNamespace(covarianceSections=[s for section in file.sections.values() for s in decodeMF33MT(section)[0]])


@pytest.mark.parametrize("file", [_file, _with_absolute_51])
def test_a_reaction_with_no_cross_section_in_the_evaluation_does_not_stop_the_others(file, caplog):
    sigma = {mt: table for mt, table in _sigma().items() if mt != 51}
    defects = {}
    cov, _, present = build_mf33_covariance(file(), list(RECORDS), sigma, defects=defects)
    alone, _, _ = build_mf33_covariance(file(), [2, 102], sigma)
    assert present == [2, 102] and list(defects) == [51]
    said = "MT51: the evaluation gives the covariance and no cross section. This is a defect of the evaluation: it is left out"
    assert said in caplog.text
    assert [m.tolist() for m in map(np.nan_to_num, cov.matrices)] == [m.tolist() for m in map(np.nan_to_num, alone.matrices)]

    caplog.clear()
    model, _, present, blocks = build_mf33_covariance_from_suite(_as_model(file()), None, sigma)
    assert present == [2, 102] and blocks.declined[51].code == NO_CROSS_SECTION and said in caplog.text
    assert _variances(model)[2] == pytest.approx(_variances(cov)[2], nan_ok=True)


def test_a_request_of_only_reactions_with_no_cross_section_says_that_it_is_a_defect_of_the_evaluation():
    sigma = {mt: table for mt, table in _sigma().items() if mt != 51}
    with pytest.raises(MF33NeedsCrossSections, match="MT51: the evaluation gives the covariance and no cross section. This is a defect"):
        build_mf33_covariance(_with_absolute_51(), [51], sigma)


def test_a_sum_with_a_term_that_has_no_cross_section_is_left_out_with_its_reason():
    from kika.endf.classes.mf33.mf33 import NCSubSubsection

    file, defects = _file(), {}
    total = NCSubSubsection(lty=0, e1=0.5, e2=5.0, nci=2, ci=[1.0, 1.0], xmti=[2.0, 51.0])
    file.sections[4] = MF33MT(number=4, _za=26056.0, _awr=55.4, _mat=2631,
                              _subsections=[Subsection(mat1=0, mt1=4, nc=1, ni=0, nc_records=[total])])
    sigma = {**{mt: table for mt, table in _sigma().items() if mt != 51}, 4: _sigma()[2]}
    assert build_mf33_covariance(file, [2, 4, 102], sigma, defects=defects)[2] == [2, 102]
    assert "no cross section of MT51" in defects[4]


@pytest.mark.parametrize("model", [False, True])
def test_a_sum_is_given_at_the_energies_where_the_covariance_of_the_term_without_a_cross_section_is_zero(model, caplog):
    from kika.endf.classes.mf33.mf33 import NCSubSubsection

    def section(mt, **records):
        return MF33MT(number=mt, _za=26056.0, _awr=55.4, _mat=2631, _subsections=[Subsection(mat1=0, mt1=mt, **records)])

    total = NCSubSubsection(lty=0, e1=0.5, e2=5.0, nci=2, ci=[1.0, 1.0], xmti=[2.0, 51.0])
    file = SimpleNamespace(sections={2: section(2, nc=0, ni=1, ni_records=[_record([0.5, 5.0], [0.04])]), 4: section(4, nc=1, ni=0, nc_records=[total]),
                                     51: section(51, nc=0, ni=1, ni_records=[_record([0.5, 2.0, 5.0], [0.0, 0.09])])})
    sigma = {2: _sigma()[2], 4: _sigma()[2]}
    if model:
        cov, _, present, _ = build_mf33_covariance_from_suite(_as_model(file), None, sigma, logger=logging.getLogger("kika"))
    else:
        cov, _, present = build_mf33_covariance(file, [2, 4, 51], sigma)
    assert present == [2, 4, 51]
    assert _variances(cov)[4] == pytest.approx([0.04, np.nan], nan_ok=True)
    assert "It is a sum with MT51, with a covariance and no cross section, which is a defect of the evaluation" in caplog.text


def test_the_perturbation_from_the_model_says_why_it_leaves_the_reaction_out(monkeypatch):
    from kika.sampling import model_perturbation as engine
    from kika.sampling.joint_blocks import Selection
    monkeypatch.setattr(engine, "_centralValuesForConversion", lambda *a: {33: {**_sigma(), 51: None}})
    kept, left_out = engine._collapseComponentForms(_as_model(_with_absolute_51()), object(), None, None, SimpleNamespace(warning=lambda *a, **k: None))
    assert list(left_out) == [33] and list(left_out[33]) == [51]
    say = lambda mt, **k: engine._leftOutSentences(left_out, [Selection(33, mt=mt)], **k)
    assert say([2, 51]) == say(None) == ["MT51: the evaluation gives the covariance and no cross section, which is a defect of the evaluation"]
    assert say([2]) == say(None, named=True) == []


def _nubar_tape():
    """The total is the sum of its parts up to 2 and all the tables reach 5; the covariance of the delayed part is zero above 2."""
    def section(mt, nc=(), ni=()):
        return MF33MT(number=mt, _za=92238.0, _awr=236.0, _mat=9237, _subsections=[
            Subsection(mat1=0, mt1=mt, nc=len(nc), ni=len(ni), nc_records=list(nc), ni_records=list(ni))])
    total = NCSubSubsection(lty=0, e1=0.5, e2=2.0, ci=[1.0, 1.0], xmti=[455.0, 456.0])
    covariances = {452: section(452, nc=[total]), 455: section(455, ni=[_record([0.5, 2.0, 5.0], [0.04, 0.0])]),
                   456: section(456, ni=[_record([0.5, 5.0], [0.01])])}

    def table(kind, value):
        return kind(_za=92238.0, _awr=236.0, _mat=9237, _lnu=2, _energies=[0.5, 5.0], _nubar=[value] * 2, _interpolation=[(2, 2)], _nr=1, _np=2)
    files = {31: SimpleNamespace(sections=covariances),
             1: SimpleNamespace(sections={452: table(MF1MT452, 4.0), 455: table(MF1MT455, 1.0), 456: table(MF1MT456, 3.0)})}
    return SimpleNamespace(get_file=files.get)


def test_the_total_neutrons_per_fission_is_nan_where_its_sum_ends_and_a_stated_zero_stays():
    cov = build_mf31_covariance(_nubar_tape())[0]
    assert list(cov.energy_grid) == [0.5, 2.0, 5.0]
    found = _variances(cov)
    np.testing.assert_allclose(found[452], [(0.04 + 9 * 0.01) / 16, np.nan])
    np.testing.assert_allclose(found[455], [0.04, 0.0])
    np.testing.assert_allclose(found[456], 0.01)


def test_a_reaction_that_follows_others_is_held_and_not_listed():
    cov = build_mf31_covariance(_nubar_tape())[0]
    assert [r["mt"] for r in hold_not_given(cov)[1]] == [452]
    held, record = hold_not_given(cov, derived=(452,))
    assert record == [] and _variances(held)[452][1] == 0.0
