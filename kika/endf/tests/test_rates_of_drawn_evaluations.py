"""The deviation of a reaction rate from the matrix of a nuclide, against evaluations moved and processed again."""
import numpy as np
import pytest

from kika.algebra import evaluate
from kika.endf.nuclide_covariance import NuclideCovariance
from kika.endf.tests.test_cross_section_covariance import FLUX, matrix, parts_of
from kika.endf.tests.test_resonance_covariance import run_of, tapes  # noqa: F401 - fixture
from kika.processing.covariances import Stated
from kika.processing.covariances.angular import AngularTables
from kika.processing.groups import ReactionRate
from kika.processing.resonances import prepare_resonances
from kika.processing.resonances.derivative_checks import _moved, evaluate_region

#: The deviations that File 33 would add, below and above 500 keV.
STATED = {2: (.01, .02), 102: (.03, .04)}
EDGES = np.array([100., 2e3, 1e4, 6e4, 4e5, 1e6])
#: The scattering, the capture, and one part of each: what every group of the scattering and of the capture puts in them.
RESPONSES = np.array([[1, 1, 1, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, -500, -500, 0, 0, 0.]])


@pytest.fixture(scope="module")
def evaluation(tapes):  # noqa: F811
    """Na-23 with its File 32 and a File 33 beside it, and the averages of a draw of both, from the formulas to the groups."""
    run = run_of(tapes, "na23")
    resonances, tables = parts_of(run)
    suite, context, _ = tapes("na23_mf32")
    region = resonances.regions[0]
    parameters = region.derivatives.parameters
    fine = np.unique(np.concatenate([tables[mt][0] for mt in STATED]))
    fine = np.r_[region.low, fine[(fine > region.low) & (fine < region.high)], region.high]

    def resolved(steps):
        moved = _moved(suite.resonances, 0, {p: s for p, s in zip(parameters, steps) if s})
        return evaluate_region(fine, prepare_resonances(moved, context).regions[0], context, native=True)

    nominal = resolved(np.zeros(len(parameters)))
    around = np.r_[EDGES[0], region.low, fine, region.high, EDGES[-1]]

    def averaged(x, y):
        return ReactionRate(x, y, EDGES, FLUX).cross_section().average

    halves = {}
    for mt in STATED:
        x = np.unique(np.r_[tables[mt][0], EDGES, 5e5])
        x = np.repeat(x[(x >= EDGES[0]) & (x <= EDGES[-1])], 2)[1:-1]
        below = np.repeat(x[1::2] <= 5e5, 2)
        halves[mt] = [averaged(x, np.where(half, evaluate(*tables[mt], x), 0.)) for half in (below, ~below)]

    def averages(steps, deviations):
        out, now = [], resolved(steps) if np.any(steps) else nominal
        for mt, two in zip(STATED, np.reshape(deviations, (2, 2))):
            out.append(averaged(around, np.pad(now[mt] - nominal[mt], 2)) + (1 + two) @ halves[mt])
        return np.concatenate(out)

    stated = Stated({(mt, mt): [matrix(*two, mesh=(1e-5, 5e5, 2e7))] for mt, two in STATED.items()})
    groups = NuclideCovariance(stated, tables.__getitem__, 0.0, resonances, AngularTables({})).groups(EDGES, FLUX)
    return groups, averages, region.covariance, np.ravel(list(STATED.values()))


@pytest.fixture(scope="module")
def from_the_matrix(evaluation):
    groups = evaluation[0]
    return RESPONSES @ groups.matrix((2, 102))[0] @ RESPONSES.T


@pytest.fixture(scope="module")
def independent(evaluation):
    """Directions that are independent and of unit variance: of the parameters, and of each deviation of File 33."""
    _, _, covariance, deviations = evaluation
    values, vectors = np.linalg.eigh(covariance.covariance(np.eye(len(covariance.relative))))
    assert values.min() > -1e-12 * values.max()
    return vectors * np.sqrt(np.maximum(values, 0)), np.diag(deviations)


def test_the_covariance_of_the_rates_is_that_of_the_evaluations_moved(evaluation, independent, from_the_matrix):
    averages, moves = evaluation[1], independent
    still, step, slopes = [np.zeros(len(m)) for m in moves], 2. ** -7, []
    for which, directions in enumerate(moves):
        for direction in directions.T[abs(directions).max(axis=0) > 0]:
            up, down = ([step * sign * direction if k == which else zero for k, zero in enumerate(still)] for sign in (1, -1))
            slopes.append(RESPONSES @ (averages(*up) - averages(*down)) / (2 * step))
    slopes, scale = np.transpose(slopes), np.sqrt(np.diag(from_the_matrix))
    np.testing.assert_allclose(slopes @ slopes.T / np.outer(scale, scale), from_the_matrix / np.outer(scale, scale), atol=1e-3)


def test_evaluations_drawn_have_the_deviation_of_the_matrix(evaluation, independent, from_the_matrix):
    averages, moves = evaluation[1], independent
    rng, count = np.random.default_rng(1), 200
    drawn = np.array([RESPONSES @ averages(*(m @ rng.standard_normal(m.shape[1]) for m in moves)) for _ in range(count)])
    ratio = drawn.var(axis=0, ddof=1) / np.diag(from_the_matrix)
    assert (abs(ratio - 1) < 3 * np.sqrt(2 / count)).all(), ratio
