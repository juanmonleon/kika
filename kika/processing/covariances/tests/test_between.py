"""The covariance between the averages of two evaluations, by hand and against the two taken as one."""
import numpy as np
import pytest

from kika.processing.covariances import Stated, SumRule
from kika.processing.covariances.between import AveragesBetween
from kika.processing.groups import Weight

from .test_intervals import averages, component

LAMBDA = Weight.slowing_down()
EDGES = [1, 3, 8, 20]
MATRIX = [[0.01, -0.02, 0.03], [0.004, 0.05, -0.01]]


def one(**more):
    return averages(Stated(cuts={"p": [np.array([1.0, 6.0, 20.0])]}, **more), {"p": ([1, 4, 20], [2, 5]), "n": ([1, 2, 9, 20], [1, 3, 2]), "r": ([1, 20], [4]), "sum": ([1, 4, 20], [6, 9])},
                    EDGES, LAMBDA, {"n": "p"}.get)


def other():
    return averages(Stated(cuts={"q": [np.array([1.0, 2.0, 10.0, 20.0])]}), {"q": ([1, 5, 20], [3, 1]), "m": ([1, 7, 20], [2, 3])}, EDGES, LAMBDA, {"m": "q"}.get)


def test_by_hand():
    first = averages(Stated(cuts={"p": [np.array([0.0, 1, 2])]}), {"p": ([0, 2], [1])}, [0.5, 2])
    second = averages(Stated(cuts={"q": [np.array([0.0, 1, 3])]}), {"q": ([0, 1, 3], [1, 2])}, [0, 2, 3])
    blocks = {("p", "q"): [component([[0.01, 0.02], [0.03, 0.04]], [0, 1, 2], [0, 1, 3])]}
    found = AveragesBetween(blocks, first, second)
    rows, columns = np.array([1 / 3, 2 / 3]), np.array([[0.5, 1], [0, 2]])
    np.testing.assert_allclose(found.covariance("p", "q")[0], [rows @ np.array([[0.01, 0.02], [0.03, 0.04]]) @ columns.T], rtol=1e-13)
    assert found.relates("p", "q") and not found.relates("p", "p")


@pytest.mark.parametrize("relative", [True, False])
@pytest.mark.parametrize("a, b", [("p", "q"), ("n", "q"), ("p", "m"), ("n", "m"), ("sum", "q"), ("sum", "m")])
def test_it_is_the_covariance_of_the_two_evaluations_taken_as_one(a, b, relative):
    rule = {"sum": [SumRule(0.0, np.inf, ((1.0, "p"), (1.0, "r")))]}
    block = component(MATRIX, [1, 6, 20], [1, 2, 10, 20], relative)
    found = AveragesBetween({("p", "q"): [block]}, one(sums=rule), other())
    first, second = one(), other()
    both = {**{q: first._table for q in ("p", "n", "r", "sum")}, **{q: second._table for q in ("q", "m")}}
    joint = averages(Stated({("p", "q"): [block]}, sums=rule), {}, EDGES, LAMBDA, {"n": "p", "m": "q"}.get)
    joint._table = lambda q: both[q](q)
    for parts in ((None, None), ("own", None), ("weight", "weight")):
        wanted, size = joint.covariance(a, b, parts)
        np.testing.assert_allclose(found.covariance(a, b, parts)[0], wanted, rtol=0, atol=1e-13 * max(size.max(), 1e-300))
    assert max(found.checks.values()) <= 1


def test_a_wrong_number_is_found():
    block = component(MATRIX, [1, 6, 20], [1, 2, 10, 20])
    found = AveragesBetween({("p", "q"): [block]}, one(), other())
    found.covariance("p", "q")
    found._factors = {k: (v[0] * 1.001, v[1]) for k, v in found._factors.items()}
    with pytest.raises(ArithmeticError, match="two evaluations"):
        found.covariance("p", "q")


def test_cuts_move_no_number():
    block = component(np.diag([0.01, 0.04]), [1, 6, 20])
    plain, cut = (averages(Stated({("p", "p"): [block]}, cuts=cuts), {"p": ([1, 4, 20], [2, 5])}, EDGES, LAMBDA) for cuts in ({}, {"p": [np.array([2.0, 7.0])]}))
    np.testing.assert_allclose(cut.covariance("p")[0], plain.covariance("p")[0], rtol=1e-13)
