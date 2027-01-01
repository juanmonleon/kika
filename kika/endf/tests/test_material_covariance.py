"""The covariance between two nuclides: by hand, whichever evaluation states it, and through the propagation."""
from copy import copy
from dataclasses import replace

import numpy as np
import pytest

from kika.endf.material_covariance import Evaluated
from kika.endf.tests.test_cross_section_covariance import EDGES, FLUX, matrix, parts  # noqa: F401 - fixture
from kika.endf.tests.test_nuclide_covariance import BANDS, FISSIONS, FLAT, MESH, moved_by, nuclide, sensitive_to, spectra  # noqa: F401 - fixtures
from kika.endf.tests.test_resonance_covariance import run, tapes  # noqa: F401 - fixtures
from kika.processing.covariances import Component, PairState, Stated
from kika.sensitivities.profile import SensitivityProfile
from kika.UQ.sandwich import sandwich_uncertainty_propagation

pytestmark = pytest.mark.filterwarnings("ignore:MF")
CURIUM, URANIUM = Evaluated(96244, "Cm244", 9637, "X"), Evaluated(92238, "U238", 9237, "X")
COLUMNS = np.array([1., 100., 1e3])
NUMBERS = np.array([[1e-4, -2e-4], [3e-4, 5e-5], [0, 2e-4]])
STATED = Component(NUMBERS, MESH, COLUMNS, True)


def called(source, name, **beyond):
    """A nuclide with a name, whose evaluation states something with others: ``{material: {(MT, MT): [Component] or reason}}``."""
    out = copy(source)
    found = {}
    for material, pairs in beyond.get("beyond", {}).items():
        found[material] = Stated({(p, (material, q)): c for (p, q), c in pairs.items() if isinstance(c, list)},
                                 rejected={(p, (material, q)): [c] for (p, q), c in pairs.items() if isinstance(c, str)})
    out._evaluated, out.zaid, out.name, out.stated = name, name.zaid, name.name, replace(source.stated, beyond=found)
    return out


@pytest.fixture(scope="module")
def two(spectra, nuclide):  # noqa: F811
    return spectra[0](), nuclide._source


def test_every_kind_of_quantity_against_its_cells(two, spectra):  # noqa: F811
    one, other = called(two[0], CURIUM, beyond={9237: {(18, 102): [STATED]}}), called(two[1], URANIUM)
    found = one.with_material(other).groups(FISSIONS, FLAT, bounds=BANDS)
    assert found.names == ("Cm244", "U238") and found.zaids == (96244, 92238)
    cells = np.unique(np.r_[FISSIONS, MESH[1:-1]])
    row, column = (np.searchsorted(mesh, e[:-1], side="right") - 1 for mesh, e in ((MESH, cells), (COLUMNS, FISSIONS)))
    capture, each = found.sides[1].average(102), NUMBERS[np.ix_(row, column)]
    moved = moved_by(spectra[1], cells, FISSIONS)
    for g in (1, 3):
        wanted = moved[g] @ each * capture
        assert abs(wanted).max() > 1e-11
        np.testing.assert_allclose(found.covariance((18, "spectrum", g), 102), wanted, rtol=0, atol=2e-4 * abs(wanted).max())
    # Where nothing stated changes inside the incident group, its spectrum does not move.
    assert abs(found.covariance((18, "spectrum", 0), 102)).max() < 1e-20
    fine = one.groups(cells, FLAT)
    rate, holds = fine.average(18) * np.diff(cells), np.searchsorted(FISSIONS, cells[:-1], side="right") - 1
    gathers = (holds == np.arange(FISSIONS.size - 1)[:, None]) / np.diff(FISSIONS)[:, None]
    np.testing.assert_allclose(found.covariance(18, 102), (gathers * rate) @ each * capture, rtol=1e-9)
    weight = (holds == np.arange(FISSIONS.size - 1)[:, None]) * rate
    weight = weight / weight.sum(axis=1)[:, None]
    number = (fine.average(456) - (weight @ fine.average(456))[:, None]) * weight
    np.testing.assert_allclose(found.covariance(456, 102), number @ each * capture, rtol=0, atol=1e-9 * abs(number @ each * capture).max())
    assert not found.relates(102, 102) and not found.covariance(102, 102).any() and (found.pair_state(102, 102) == PairState.GIVEN).all()


def test_the_matrix_and_the_order_of_the_two(two):
    one, other = called(two[0], CURIUM, beyond={9237: {(18, 102): [STATED]}}), called(two[1], URANIUM)
    found, turned = one.with_material(other).groups(FISSIONS, FLAT), other.with_material(one).groups(FISSIONS, FLAT)
    whole, state = found.matrix((18, 456), (2, 102, (2, 1)))
    assert whole.shape == (12, 18) and (state == PairState.GIVEN).all()
    np.testing.assert_array_equal(whole[:6, 6:12], found.covariance(18, 102))
    np.testing.assert_allclose(turned.matrix((2, 102, (2, 1)), (18, 456))[0].T, whole, rtol=1e-12)
    relative = found.matrix((18,), (102,), relative=True)[0]
    np.testing.assert_allclose(relative, found.covariance(18, 102) / np.outer(found.sides[0].average(18), found.sides[1].average(102)))
    assert found.notes == () and turned.notes == ()


def test_two_evaluations_that_state_the_same_pair(two):
    def pair(factor):
        return (called(two[0], CURIUM, beyond={9237: {(18, 102): [STATED]}}),
                called(two[1], URANIUM, beyond={9637: {(102, 18): [Component(factor * NUMBERS.T, COLUMNS, MESH, True)]}}))

    one, other = pair(1 + 1e-7)
    assert one.with_material(other).notes == ()
    one, other = pair(.5)
    first, second = one.with_material(other), other.with_material(one)
    assert first.pairs == {(18, 102): "Cm244"} and second.pairs == {(102, 18): "U238"}
    assert "do not agree. That of Cm244 is used; that of U238 is 0.5 times it" in first.notes[0]
    a, b = first.groups(FISSIONS, FLAT).covariance(18, 102), second.groups(FISSIONS, FLAT).covariance(102, 18)
    np.testing.assert_allclose(b.T, .5 * a, rtol=1e-12)


def test_what_is_not_stated_and_what_is_not_read(two):
    one, other = called(two[0], CURIUM), called(two[1], URANIUM)
    found = one.with_material(other)
    assert found.pairs == {} and "taken as independent" in found.notes[0] and not found.groups(FISSIONS, FLAT).covariance(18, 102).any()
    unread = called(two[0], CURIUM, beyond={9237: {(18, 102): "the law LB=9 is not supported"}}).with_material(other)
    given = unread.groups(FISSIONS, FLAT)
    assert "LB=9" in unread.notes[0] and (given.pair_state(456, 102) == PairState.NOT_GIVEN).all() and np.isnan(given.covariance(18, 102)).all()
    assert (given.pair_state(18, 2) == PairState.GIVEN).all()
    with pytest.raises(ValueError, match="needs two nuclides"):
        one.with_material(one)
    with pytest.raises(KeyError):
        given.covariance(18, 999)


def test_a_covariance_larger_than_the_variances_is_given_and_said(two):
    large = Component(50 * NUMBERS, MESH, COLUMNS, True)
    found = called(two[0], CURIUM, beyond={9237: {(18, 102): [large]}}).with_material(called(two[1], URANIUM)).groups(FISSIONS, FLAT)
    assert np.isfinite(found.covariance(18, 102)).all() and "larger than the variances allow" in found.notes[0]


def test_the_propagation_of_two_nuclides(two):
    one, other = called(two[0], CURIUM, beyond={9237: {(18, 102): [STATED]}}), called(two[1], URANIUM)
    a, b = sensitive_to(FISSIONS, 18, zaid=96244), sensitive_to(FISSIONS, 2, 102, zaid=92238)
    profile = SensitivityProfile(FISSIONS, (*a.reactions, *b.reactions), energy_unit="eV", response=1.0)
    alone = [x.groups(FISSIONS, FLAT) for x in (one, other)]
    between = one.with_material(other).groups(FISSIONS, FLAT)
    assert all(mine is given for mine, given in zip(between.sides, alone)) and one.groups(FISSIONS, FLAT, bounds=BANDS) is not alone[0]
    apart, whole = (sandwich_uncertainty_propagation(profile, given, bootstrap=False) for given in (alone, [between, *alone]))
    wanted = 2 * a.reactions[0].sensitivity @ between.relative_covariance(18, 102) @ b.reactions[1].sensitivity
    np.testing.assert_allclose(whole.total_variance - apart.total_variance, wanted, rtol=1e-9)
    assert any("with_material gives it" in text for text in apart.alignment_report.assumptions)
    assert not any("with_material" in text for text in whole.alignment_report.assumptions)
    assert "The 2 nuclides are taken as independent." in repr(apart)
    assert "taken as independent, except for what is given between U-238 and Cm-244." in repr(whole)
    assert [(p.zaid, p.mt, q.zaid, q.mt) for p, q in whole.alignment_report.between_nuclides] == [(92238, 102, 96244, 18)]
    large = called(two[0], CURIUM, beyond={9237: {(18, 102): [Component(50 * NUMBERS, MESH, COLUMNS, True)]}}).with_material(other).groups(FISSIONS, FLAT)
    said = sandwich_uncertainty_propagation(profile, [*alone, large], bootstrap=False).alignment_report.assumptions
    assert any("larger than the variances allow" in text for text in said)


def test_it_is_read_from_a_tape_and_from_the_model():
    from kika.endf.classes.mf33.mf33 import NISubSubsectionRecord, Subsection
    from kika.endf.interval_statements import statements_of_covariances, statements_of_sections
    from kika.endf.model_adapter.covariances import decodeMF33MT
    from kika.endf.model_adapter.tests.test_mf33_structure import section

    record = NISubSubsectionRecord(lb=6, ls=0, ne=3, nt=3 + 2 + 2, row_energies=[1., 2., 4.], col_energies=[1., 3.], rect_matrix=[.01, -.02])
    given = section(18, ni=[NISubSubsectionRecord(lb=5, ls=1, ne=2, nt=3, energies=[1., 4.], matrix=[.04])])
    given._subsections.append(Subsection(xmf1=0., xlfs1=0., mat1=9237, mt1=102, nc=0, ni=1, ni_records=[record]))
    for stated, material in ((statements_of_sections({18: given}), 9237), (statements_of_covariances(decodeMF33MT(given)[0]), "U238")):
        assert stated.other_materials == [(18, material, 102)] and URANIUM.is_called(material) and not CURIUM.is_called(material)
        component, = stated.beyond[material].blocks[18, (material, 102)]
        np.testing.assert_array_equal(component.matrix, [[.01], [-.02]])
        np.testing.assert_array_equal(component.rows, [1, 2, 4])
        np.testing.assert_array_equal(component.columns, [1, 3])
        assert component.relative and stated.quantities == (18,)
