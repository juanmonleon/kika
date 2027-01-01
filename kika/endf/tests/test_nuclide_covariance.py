"""The matrix of a nuclide: every block is that of its own view, and the whole says what is not in it."""
import warnings
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import kika
from kika.algebra import LINLIN
from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.endf import ProcessingPlan, process_endf
from kika.endf.angular_covariance import AngularCovariance
from kika.endf.cross_section_covariance import CombinedCovariance
from kika.endf.group_averages import GroupAverages
from kika.endf.nuclide_covariance import NuclideCovariance
from kika.endf.spectrum_averages import Emitted
from kika.endf.tests.test_cross_section_covariance import EDGES, FLUX, both, matrix, parts, parts_of  # noqa: F401 - fixture
from kika.endf.tests.test_resonance_covariance import run, run_of, tapes  # noqa: F401 - fixtures
from kika.processing.covariances import Component, IntervalCovariance, IntervalState, PairState, SpectrumCovariance, Stated
from kika.processing.covariances.angular import CENTER, AngularDistribution, AngularTables
from kika.processing.groups import Weight
from kika.processing.groups.angular import Cosines, TwoBody
from kika.sensitivities.profile import SensitivityProfile, SensitivityReaction
from kika.UQ.alignment import MissingCovarianceError
from kika.UQ.sandwich import sandwich_uncertainty_propagation

pytestmark = pytest.mark.filterwarnings("ignore:MF")
DATA = Path(__file__).parent / "data"
GROUPS = np.array([1e-5, 1e3, 1e5, 1e6, 5e6, 1.4e7, 2e7])


def same_as(source, edges, *views):
    whole = source.groups(edges, FLUX)
    assert whole.quantities == tuple(q for _, names in views for q in names)
    for view, names in views:
        own = view.groups(edges, FLUX)
        for p in names:
            np.testing.assert_array_equal(whole.state(p), own.state(p))
            for q in names:
                wanted = own.covariance(p, q)
                np.testing.assert_allclose(whole.covariance(p, q), wanted, rtol=1e-12, atol=1e-13 * np.nanmax(np.abs(wanted), initial=0))


def test_every_block_is_that_of_its_view(nuclide):
    source = nuclide._source
    given = source.stated, source._given, 0.0
    same_as(source, EDGES, (CombinedCovariance(*given, source.resonances), source.cross_sections), (IntervalCovariance(*given), source.productions),
            (AngularCovariance(*given, source.resonances, source.angular), source.coefficients))


def test_every_block_of_a_run_is_that_of_its_view():
    result = process_endf(DATA / "micro_fe56_xs_and_angular.endf", ProcessingPlan(temperatures=(), urr=False, heating=False, workers=2))
    source = result.nuclide_covariance()
    assert source.cross_sections == (2,) and len(source.coefficients) == 6
    same_as(source, GROUPS, (result.cross_section_covariance(), (2,)), (result.angular_covariance(), source.coefficients))


def nudged(edges, first, last):
    return np.r_[edges[0] * (1 + first), edges[1:-1], edges[-1] * (1 + last)]


def test_a_bound_that_misses_an_end_of_the_evaluation_by_rounding_is_that_end(nuclide):
    edges = np.r_[1e-5, EDGES[1:-1], 2e7]
    wanted = nuclide._source.groups(edges, FLUX)
    source = copy(nuclide._source)
    source.stated = replace(source.stated, ends=(edges[0], edges[-1]))
    for off in ((-5.7e-8, 0), (0, 1e-7), (-5.7e-8, 1e-7)):
        found = source.groups(nudged(edges, *off), FLUX)
        np.testing.assert_array_equal(found.edges, edges)
        assert found.rounded == tuple((asked, end) for asked, end in zip(nudged(edges, *off)[[0, -1]], edges[[0, -1]]) if asked != end)
        for q in source.quantities:
            np.testing.assert_array_equal(found.covariance(q), wanted.covariance(q))
            np.testing.assert_array_equal(found.state(q), wanted.state(q))
    apart = source.groups(nudged(edges, -1e-5, 1e-5), FLUX)
    assert apart.rounded == () and wanted.rounded == ()
    for q in (1, 2, 102):
        assert np.all(wanted.state(q)[[0, -1]] == IntervalState.GIVEN) and np.all(apart.state(q)[[0, -1]] == IntervalState.NOT_GIVEN)


def test_every_output_says_which_bound_was_taken_as_the_end(tmp_path):
    result = process_endf(DATA / "micro_fe56_xs_and_angular.endf", ProcessingPlan(temperatures=(), urr=False, heating=False, workers=2))
    edges = np.array([1e-5, 1e6, 3e6, 1.5e8])
    off, said = nudged(edges, -5.7e-8, 1e-7), "taken as the end of the evaluation"
    for view in (result.nuclide_covariance(), result.cross_section_covariance(), result.angular_covariance(), result.interval_covariance()):
        found = view.groups(off, FLUX)
        np.testing.assert_array_equal(found.edges, edges)
        assert len(found.rounded) == 2
    averages = result.group_averages(off, FLUX)
    assert len(averages.rounded) == 2
    np.testing.assert_array_equal(averages.cross_section(2).average, result.group_averages(edges, FLUX).cross_section(2).average)
    assert said in result.nuclide_covariance().groups(off, FLUX).report_document()._repr_html_()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result.write_multigroup(tmp_path, off, FLUX)
    assert any(said in note for note in result.stages[-1].details["notes"])
    assert said in next(tmp_path.glob("*.html")).read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def nuclide(parts):  # noqa: F811
    resonances, tables = parts
    nodes = [np.array([1, .1, .02]), np.array([1, .4, .1])]
    distribution = AngularDistribution(Cosines([(LINLIN, np.array([1e-5, 2e7]), nodes)], CENTER), TwoBody(1.0, 22.8, 1.0), CENTER, (1, 2))
    stated = Stated({(q, q): [matrix(.01, .02)] for q in (1, 2, 102, "MT102 X1_e1")} | {(2, 102): [matrix(.005, .005)]}
                    | {((2, l, CENTER),) * 2: [matrix(.1, .1)] for l in (1, 2)})
    tables = {**tables, "MT102 X1_e1": (tables[102][0], .1 * tables[102][1], LINLIN)}
    return NuclideCovariance(stated, tables.__getitem__, 0.0, resonances, AngularTables({2: distribution})).groups(EDGES, FLUX)


def test_what_is_known_between_quantities_of_different_kinds(nuclide):
    made = "MT102 X1_e1"
    assert nuclide.quantities == (1, 2, 18, 102, made, (2, 1), (2, 2))
    # The scattering that weighs the coefficient is related with the capture, and the coefficient is not.
    assert nuclide.not_given_between((2, 1), 102) == (((2, 1), 102),)
    assert (nuclide.pair_state((2, 1), 102) == PairState.PARTIAL).all() and np.isfinite(nuclide.covariance((2, 1), 102)).all()
    np.testing.assert_allclose(nuclide.covariance((2, 1), 102), nuclide.covariance(102, (2, 1)).T, rtol=1e-12)
    assert nuclide.not_given_between((2, 1), (2, 2))[0] == ((2, 1), (2, 2)) and (nuclide.pair_state((2, 1), (2, 2)) == PairState.PARTIAL).all()
    assert (nuclide.pair_state(made, 102) == PairState.NOT_GIVEN).all() and np.isnan(nuclide.covariance(made, 102)).all()


def test_the_whole_matrix_and_its_state(nuclide):
    names, size = (2, 102, (2, 1)), EDGES.size - 1
    whole, state = nuclide.matrix(names)
    np.testing.assert_array_equal(whole, whole.T)
    np.testing.assert_array_equal(np.isnan(whole), state == PairState.NOT_GIVEN)
    np.testing.assert_array_equal(whole[size:2 * size, 2 * size:], nuclide.covariance(102, (2, 1)))
    low, high = nuclide.joint_eigenvalues(names)
    deviation = np.sqrt(np.diag(whole))
    np.testing.assert_allclose([low, high], np.linalg.eigvalsh(whole / np.outer(deviation, deviation))[[0, -1]], atol=1e-12)
    assert nuclide.matrix()[0].shape == (7 * size,) * 2 and high > 1


BANDS = np.array([1e-5, 1e5, 5e5, 1e6, 2e6, 4e6, 8e6, 2e7])
MESH = np.array([1e-5, 30., 200., 1e3])
FISSIONS = np.array([1., 10., 50., 100., 300., 600., 1e3])
FLAT = Weight.constant()
#: The spectrum of the tape is taken at this many times the energy, to have it change where Cm-244 has File 32.
STRETCH = 2e4
RELATIVE = {(18, 18): np.array([[4e-4, 1e-4, 0], [1e-4, 9e-4, 2e-4], [0, 2e-4, 1e-4]]), (456, 456): np.array([[1e-4, 2e-5, 0], [2e-5, 4e-4, 0], [0, 0, 9e-4]]),
            (18, 102): np.array([[1e-4, 0, 3e-5], [2e-5, 1e-4, 0], [0, 0, 1e-4]])}


@pytest.fixture(scope="module")
def spectra(tapes):  # noqa: F811
    """Cm-244 with a spectrum like that of Cf-252, without the covariance of some quantities."""
    resonances, tables = parts_of(run_of(tapes, "cm244"))
    suite = kika.read(str(DATA / "micro_cf252_pfns.endf"), covariances=False)
    number = np.array([1e-5, 1., 60., 400., 2e7]), np.array([2.4, 2.9, 3.4, 3.9, 4.4])
    fine = np.unique(np.r_[tables[18][0], np.geomspace(1e-5, 1e3, 4000)])
    # The evaluation of the spectrum has no number of neutrons: the rate carries it.
    fine = fine[fine <= 1e3]
    rate = {18: (STRETCH * fine, np.interp(fine, *tables[18][:2]) * np.interp(fine, *number))}
    probabilities = GroupAverages(suite, {}, [1.0, 2.0], FLAT).probabilities
    shape = np.array([.1, -.3, .2, .1, -.1])

    def spectrum(mt, edges, weight, bounds):
        return GroupAverages(suite, rate, STRETCH * np.asarray(edges), weight).spectrum(mt, "n", bounds)

    def made(*without):
        given = {pair: [Component(values, MESH, MESH, True)] for pair, values in RELATIVE.items() if not set(pair) & set(without)}
        stated = Stated({**given, (102, 102): [matrix(.02, .02)]})
        own = SpectrumCovariance({18: [(1e-5, 1e3, np.array([1e-5, 1e5, 1e6, 3e6, 8e6, 2e7]), 1e-4 * np.outer(shape, shape))]}, spectrum, 0.0)
        return NuclideCovariance(stated, {**tables, 456: (*number, LINLIN)}.__getitem__, 0.0, resonances, AngularTables({}), spectra=own,
                                 emitted={18: Emitted(456, lambda e, bounds: probabilities(18, STRETCH * e, bounds), resonances.regions[-1].high)})
    return made, spectrum, resonances


def moved_by(spectrum, cells, incident):
    """What a relative deviation of the fissions, or of their neutrons, in each cell puts in every probability of each incident group."""
    found = spectrum(18, cells, FLAT, BANDS)
    holds = np.searchsorted(incident, cells[:-1], side="right") - 1
    out = []
    for g in range(incident.size - 1):
        here = holds == g
        whole = found.integral[here].sum(axis=0) / found.divisor[here].sum()
        out.append(((found.integral - np.outer(found.divisor, whole)) * here[:, None] / found.divisor[here].sum())[:, 1:-1].T)
    return np.array(out)


def test_the_weight_of_a_spectrum_against_its_cells(spectra):
    made, spectrum, _ = spectra
    source = made()
    incident = FISSIONS[[0, 2, 4, 6]]
    found = source.groups(FISSIONS, FLAT, bounds=BANDS, incident=incident)
    assert found.quantities[-3:] == tuple((18, "spectrum", g) for g in range(3)) and found.size(found.quantities[-1]) == BANDS.size - 1
    cells = np.unique(np.r_[FISSIONS, MESH[1:]])
    moved = moved_by(spectrum, cells, incident)
    interval = np.eye(3)[np.searchsorted(MESH, cells[:-1], side="right") - 1]
    factors = moved @ interval
    # File 32 is not in this comparison: it has its own.
    for part, pair in (("fission", (18, 18)), ("neutrons", (456, 456))):
        wanted = np.einsum("ghi,ij,qkj->ghqk", factors, RELATIVE[pair], factors)
        got = np.array([[found.covariance(p, q, part) - without_file_33(found, p, q, part) for q in found.quantities[-3:]] for p in found.quantities[-3:]])
        np.testing.assert_allclose(got.transpose(0, 2, 1, 3), wanted, rtol=0, atol=2e-5 * abs(wanted).max())
    share = found._averages._factor(102, found._averages._parts(102, None)[0], 102, MESH, True)[0].toarray()
    # In the last incident group the relative covariance is one number, and moves nothing.
    for shape in found._averages.names(18):
        for basis, piece in zip((18, 456), found._averages._parts(shape, None)):
            assert not found._averages._factor(shape, piece, basis, MESH, True)[0].toarray()[found._averages.holds == 2].any()
    for g, name in enumerate(found.quantities[-3:-1]):
        wanted = factors[g] @ RELATIVE[18, 102] @ share.T
        np.testing.assert_allclose(found.covariance(name, 102) - without_file_33(found, name, 102, None), wanted, rtol=0, atol=2e-4 * abs(wanted).max())
        np.testing.assert_allclose(found.covariance(102, name), found.covariance(name, 102).T, rtol=1e-12)


def without_file_33(found, one, other, part):
    """The part of File 32 in a covariance of a spectrum."""
    parts = [{id(r): t[q] for r, t, _ in found._moved(q) if q in t} for q in (one, other)]
    if part == "neutrons":
        return 0.0
    return sum(r.covariance.covariance(parts[0][id(r)], parts[1][id(r)]) for r, _, _ in found._moved(one) if id(r) in parts[1])


def test_the_resonances_move_a_spectrum_as_the_fissions_of_narrow_groups_do(spectra):
    made, spectrum, resonances = spectra
    edges = np.array([1., 50., 1e3])
    found = made().groups(edges, FLAT, bounds=BANDS)
    names = found.quantities[-2:]
    cells = np.unique(np.r_[edges, np.geomspace(1., 1e3, 1500)])
    narrow = resonances.groups(cells, FLAT, 0)
    average = made().groups(cells, FLAT, bounds=BANDS)
    relative = np.nan_to_num(narrow.covariance(18)) / np.outer(*[average.average(18)] * 2)
    moved = moved_by(spectrum, cells, edges)
    for g, p in enumerate(names):
        for k, q in enumerate(names):
            wanted = moved[g] @ relative @ moved[k].T
            np.testing.assert_allclose(without_file_33(found, p, q, "fission"), wanted, rtol=0, atol=2e-3 * abs(wanted).max())
    index = found.index(names[1])
    assert np.isfinite(index).all() and 0 < index.max() <= 1


def test_a_spectrum_is_the_sum_of_its_three_parts_and_adds_up_to_nothing(spectra):
    found = spectra[0]().groups(FISSIONS, FLAT, bounds=BANDS)
    for one, other in ((found.quantities[-5],) * 2, (found.quantities[-5], found.quantities[-3])):
        parts = [found.covariance(one, other, p) for p in ("own", "fission", "neutrons")]
        whole = found.covariance(one, other)
        np.testing.assert_allclose(whole, sum(parts), rtol=1e-12, atol=1e-14 * abs(whole).max())
        np.testing.assert_allclose(found.covariance(one, other, "weight"), parts[1] + parts[2], rtol=1e-12, atol=1e-14 * abs(whole).max())
        assert (found.pair_state(one, other) == PairState.GIVEN).all()
        for part in (*parts, whole):
            # What is not zero leaves above the last band.
            assert abs(part.sum(axis=0)).max() < 1e-4 * abs(part).max()
    np.testing.assert_allclose(found.average(found.quantities[-1]).sum(), 1, atol=2e-6)


def test_what_moves_a_spectrum_and_is_not_given(spectra):
    whole, without = (spectra[0](*names).groups(FISSIONS, FLAT, bounds=BANDS) for names in ((), (456,)))
    name = without.quantities[-1]
    assert 456 not in without.quantities
    for part, state in ((None, IntervalState.NOT_GIVEN), ("weight", IntervalState.NOT_GIVEN), ("neutrons", IntervalState.NOT_GIVEN),
                        ("own", IntervalState.GIVEN), ("fission", IntervalState.GIVEN)):
        assert (without.state(name, part) == state).all() and (whole.state(name, part) == IntervalState.GIVEN).all()
        assert np.isnan(without.covariance(name, part=part)).all() == (state != IntervalState.GIVEN)
    np.testing.assert_allclose(without.covariance(name, 102, "fission"), whole.covariance(name, 102, "fission"), rtol=1e-10)
    assert np.isnan(without.covariance(name, 102)).all() and any("MT456, which weighs" in n for n in without.notes(name))
    # The probabilities of File 35 are not related with the capture, and the fissions are.
    assert whole.not_given_between(name, 102) == ((name, 102), (456, 102))
    assert (whole.pair_state(name, 102) == PairState.PARTIAL).all() and np.isfinite(whole.covariance(name, 102)).all()


def test_the_page_says_where_it_comes_from_and_what_is_missing(spectra, tmp_path):
    source = spectra[0](456)
    source.reactions, source.name = (1, 2, 3, 4, 18, 51, 52, 102), "Xx1"
    source.other_materials = ((18, 9437, 18),)
    found = source.groups(FISSIONS, FLAT, bounds=BANDS)
    page = found.report_document().save(tmp_path / "page.html").read_text(encoding="utf-8")
    assert "<h1>Xx1</h1>" in page and found.report_document()._repr_html_() in page
    assert "File 32 + File 33" in page and "0 of 6 incident groups; 6 more with what weighs it held fixed" in page
    assert "no covariance of MT3" in page and "9437" in page and "are not independent" in page
    # MT3 is the sum of those with a covariance and of the levels, and the evaluation does not state it as one.
    assert "<tr><td class=\"nw\">MT3 (n,nonelastic)</td><td>MT18, MT102</td><td>MT51-52</td>" in page.replace("'", '"')


def test_the_matrix_with_the_spectra(spectra):
    found = spectra[0]().groups(FISSIONS[[0, 3, 6]], FLAT, bounds=BANDS)
    whole, state = found.matrix()
    assert whole.shape == state.shape == (2 * 5 + 2 * (BANDS.size - 1),) * 2
    np.testing.assert_array_equal(whole, whole.T)
    np.testing.assert_array_equal(np.isnan(whole), state == PairState.NOT_GIVEN)
    assert found.files(18) == (32, 33) and found.files(456) == (31, 32, 33) and found.files(456, 102) == (32, 33)
    assert found.files(found.quantities[-1]) == (31, 32, 33, 35) and found.files(found.quantities[-1], 102) == (32, 33)
    with pytest.raises(ValueError, match="incident groups"):
        spectra[0]().groups(FISSIONS, FLAT, bounds=BANDS, incident=[10., 30.])


def sensitive_to(edges, *mts, zaid=0):
    values = np.random.default_rng(3)
    return SensitivityProfile(edges, [SensitivityReaction(zaid, mt, values.normal(size=edges.size - 1), np.zeros(edges.size - 1)) for mt in mts],
                              energy_unit="eV", response=1.0)


def propagated(given, names, profile, **options):
    """The propagation of the matrix, and the same from its numbers and its marks."""
    found = sandwich_uncertainty_propagation(profile, given, bootstrap=False, **options)
    matrix, state = given.matrix(names, relative=True)
    s = np.concatenate([r.sensitivity for r in profile.reactions])
    np.testing.assert_allclose(found.total_variance, s @ np.nan_to_num(matrix) @ s, rtol=1e-12)
    assert found.complete == (state == PairState.GIVEN).all()
    return found


def test_the_propagation_takes_the_matrix_and_its_marks(nuclide):
    lab = nuclide._source.groups(EDGES, FLUX, "lab")
    found = propagated(lab, (2, 102, (2, 1)), sensitive_to(EDGES, 2, 102, 251))
    assert found.interval[0] < found.total_uncertainty < found.interval[1]
    marked = {tuple(k.mt for k in pair) for pair in found.alignment_report.not_given}
    assert marked == {(2, 251), (102, 251)}
    propagated(nuclide, (2, 102, (2, 1), (2, 2)), sensitive_to(EDGES, 2, 102, 4001, 4002))
    with pytest.raises(MissingCovarianceError, match='frame="lab"'):
        sandwich_uncertainty_propagation(sensitive_to(EDGES, 2, 251), nuclide, bootstrap=False)


def test_the_propagation_takes_a_nuclide_beside_the_covariance_of_another(nuclide):
    other = CrossSectionCovariance(num_groups=EDGES.size - 1, energy_grid=list(EDGES), energy_unit="eV")
    other.add_matrix(26056, 102, 26056, 102, .01 * np.eye(EDGES.size - 1), is_relative=True)
    one, two = sensitive_to(EDGES, 2, 102), sensitive_to(EDGES, 102, zaid=26056)
    alone = [sandwich_uncertainty_propagation(p, c, bootstrap=False).total_variance for p, c in ((one, nuclide), (two, other))]
    both_of_them = SensitivityProfile(EDGES, (*one.reactions, *two.reactions), energy_unit="eV", response=1.0)
    np.testing.assert_allclose(sandwich_uncertainty_propagation(both_of_them, [nuclide, other], bootstrap=False).total_variance, sum(alone), rtol=1e-12)


def test_a_sensitivity_to_the_spectrum_needs_one_incident_group_and_says_what_it_holds(spectra):
    source, profile, name = spectra[0](), sensitive_to(FISSIONS, 1018), (18, "spectrum", 0)

    def groups(incident):
        return source.groups(FISSIONS, FLAT, incident=incident)

    with pytest.raises(MissingCovarianceError, match="incident="):
        sandwich_uncertainty_propagation(profile, groups(None), bootstrap=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        propagated(groups(FISSIONS[[0, -1]]), (name,), profile)
    part = groups(FISSIONS[[0, 3]])
    rate = part.average(18) * np.diff(FISSIONS)
    share = part.incident_shares()
    np.testing.assert_allclose(share, rate[:3].sum() / rate.sum(), rtol=1e-12)
    with pytest.warns(UserWarning, match=f"between 1 and 100 eV, which are {100 * share[0]:.3g} %"):
        found = propagated(part, (name,), profile)
    assert any("incident energies" in text for text in found.alignment_report.assumptions)
