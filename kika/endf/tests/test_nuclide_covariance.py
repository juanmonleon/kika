"""The matrix of a nuclide: every block is that of its own view, and the whole says what is not in it."""
from pathlib import Path

import numpy as np
import pytest

from kika.algebra import LINLIN
from kika.endf import ProcessingPlan, process_endf
from kika.endf.angular_covariance import AngularCovariance
from kika.endf.cross_section_covariance import CombinedCovariance
from kika.endf.nuclide_covariance import NuclideCovariance
from kika.endf.tests.test_cross_section_covariance import EDGES, FLUX, both, matrix, parts, parts_of  # noqa: F401 - fixture
from kika.endf.tests.test_resonance_covariance import run, tapes  # noqa: F401 - fixtures
from kika.processing.covariances import IntervalCovariance, PairState, Stated
from kika.processing.covariances.angular import CENTER, AngularDistribution, AngularTables
from kika.processing.groups.angular import Cosines, TwoBody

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
