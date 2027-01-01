"""Covariances of averages against cases solved by hand and against exact integrals."""
from decimal import Decimal, localcontext

import numpy as np
import pytest

from kika.algebra import HISTOGRAM, LINLIN
from kika.processing.covariances import AverageCovariance, Component, IntervalState, ShortRange, Stated, SumRule
from kika.processing.groups import Weight

FLAT = Weight.constant()
TWO = [0, 1, 2]


def steps(edges, values):
    values = np.array(values, dtype=float)
    return np.array(edges, dtype=float), np.append(values, values[-1]), HISTOGRAM


def component(matrix, rows, columns=None, relative=True):
    return Component(np.array(matrix, dtype=float), np.array(rows, dtype=float),
                     np.array(rows if columns is None else columns, dtype=float), relative)


def averages(stated, tables, edges, weight=FLAT, rate=lambda quantity: None, **options):
    return AverageCovariance(stated, {k: steps(*v) for k, v in tables.items()}.__getitem__, edges, weight, rate, **options)


def value(found, *quantities, **options):
    return found.covariance(*quantities, **options)[0]


def test_independent_intervals():
    found = averages(Stated({("a", "a"): [component(np.diag([0.04, 0.09]), TWO)]}), {"a": (TWO, [1, 1])}, [0.5, 2])
    assert value(found, "a") == pytest.approx(np.array([[(0.04 + 4 * 0.09) / 9]]), rel=1e-13)


def test_fully_correlated_intervals():
    f = np.array([0.2, 0.3])
    found = averages(Stated({("a", "a"): [component(np.outer(f, f), TWO)]}), {"a": (TWO, [1, 1])}, [0.5, 2])
    assert value(found, "a") == pytest.approx(np.array([[(0.8 / 3) ** 2]]), rel=1e-13)


def test_absolute_and_relative_parts_add():
    blocks = [component(np.diag([0.01, 0.01]), TWO), component([[0.04]], [0, 2], relative=False)]
    found = averages(Stated({("a", "a"): blocks}), {"a": (TWO, [2, 4])}, [0, 2])
    assert value(found, "a") == pytest.approx(np.array([[0.09]]), rel=1e-13)


@pytest.mark.parametrize("edges, weight, wanted", [([2, 4], FLAT, 5.0), ([0, 10], Weight.table([0, 10], [0, 10], 2), 4 / 3)])
def test_short_range_variance_goes_with_the_inverse_of_the_width(edges, weight, wanted):
    stated = Stated(short={"a": [ShortRange(np.array([0.0, 10.0]), np.array([1.0]))]})
    assert value(averages(stated, {"a": ([0, 10], [1])}, edges, weight), "a") == pytest.approx(np.array([[wanted]]), rel=1e-12)


def test_short_range_variance_over_two_intervals_and_over_half_of_one():
    stated = Stated(short={"a": [ShortRange(np.array([0.0, 1.0, 2.0]), np.array([0.04, 0.04]))]})
    found = [value(averages(stated, {"a": ([0, 2], [1])}, edges), "a").item() for edges in ([0, 2], [0, 0.5])]
    assert found == pytest.approx([0.02, 0.08], rel=1e-12)


def test_short_range_variance_does_not_correlate_groups():
    stated = Stated(short={"a": [ShortRange(np.array([0.0, 10.0]), np.array([1.0]))]})
    found = value(averages(stated, {"a": ([0, 10], [1])}, [0, 2, 4, 10]), "a")
    assert found == pytest.approx(np.diag([5.0, 5.0, 10 / 6]), rel=1e-12)


def difference(high=2.0):
    """P = A - B up to an energy."""
    blocks = {("A", "A"): [component([[0.01]], [0, 2])], ("B", "B"): [component([[0.04]], [0, 2])]}
    return Stated(blocks, sums={"P": [SumRule(0, high, ((1.0, "A"), (-1.0, "B")))]})


def test_a_sum_and_its_covariance_with_its_terms():
    found = averages(difference(), {"P": ([0, 2], [2]), "A": ([0, 2], [3]), "B": ([0, 2], [1])}, [0, 2])
    assert [value(found, *pair).item() for pair in ("P", "PA", "PB", "BP")] == pytest.approx([0.13, 0.09, -0.04, -0.04], rel=1e-13)


def test_a_sum_applies_only_between_its_energies():
    tables = {"P": ([0, 4], [2]), "A": ([0, 4], [3]), "B": ([0, 4], [1])}
    assert value(averages(difference(), tables, [0, 4]), "P") == pytest.approx(np.array([[0.13 / 4]]), rel=1e-13)
    found = averages(difference(), tables, [0, 1, 3, 4])
    assert found.coverage("P") == pytest.approx([1, 0.5, 0])
    assert list(found.state("P")) == [IntervalState.GIVEN, IntervalState.PARTIAL, IntervalState.NOT_GIVEN]


def test_a_term_that_starts_inside_a_group_is_averaged_over_the_whole_group():
    stated = Stated({("b", "b"): [component([[0.01]], [0, 2])], ("c", "c"): [component([[0.04]], [0, 2])]},
                    sums={"a": [SumRule(0, 2, ((1.0, "b"), (1.0, "c")))]})
    found = averages(stated, {"a": (TWO, [1, 4]), "b": (TWO, [1, 1]), "c": (TWO, [0, 3])}, [0, 2])
    assert value(found, "a") == pytest.approx(np.array([[0.1]]), rel=1e-13)


def test_two_sums_of_one_quantity_each_on_its_own_energies():
    blocks = {(q, q): [component([[v]], [0, 4])] for q, v in (("A", 0.01), ("B", 0.04))}
    stated = Stated(blocks, sums={"P": [SumRule(0, 2, ((1.0, "A"),)), SumRule(2, 4, ((1.0, "B"),))]})
    found = averages(stated, {q: ([0, 4], [1]) for q in "PAB"}, [0, 2, 4])
    assert value(found, "P") == pytest.approx(np.diag([0.01, 0.04]), rel=1e-13)


def test_a_sum_of_sums_shares_its_terms():
    stated = difference()
    stated.sums["Q"] = [SumRule(0, 2, ((1.0, "P"), (1.0, "B")))]
    found = averages(stated, {"Q": ([0, 2], [3]), "P": ([0, 2], [2]), "A": ([0, 2], [3]), "B": ([0, 2], [1])}, [0, 2])
    assert value(found, "Q") == pytest.approx(np.array([[0.09]]), rel=1e-13)


def test_sums_in_a_circle_are_not_given():
    stated = Stated(sums={"P": [SumRule(0, 2, ((1.0, "Q"),))], "Q": [SumRule(0, 2, ((1.0, "P"),))]})
    assert list(averages(stated, {q: ([0, 2], [1]) for q in "PQ"}, [0, 2]).state("P")) == [IntervalState.NOT_GIVEN]


def test_a_term_without_a_covariance_leaves_the_sum_not_given_where_it_is_not_zero():
    stated = Stated({("A", "A"): [component([[0.01]], [0, 4])]}, sums={"P": [SumRule(0, 4, ((1.0, "A"), (1.0, "B")))]})
    found = averages(stated, {"P": ([0, 2, 4], [1, 2]), "A": ([0, 4], [1]), "B": ([0, 2, 4], [0, 1])}, [0, 2, 4])
    assert list(found.state("P")) == [IntervalState.GIVEN, IntervalState.NOT_GIVEN]


def test_a_negligible_term_without_a_covariance_leaves_the_sum_given_and_is_counted():
    """B has no covariance: it is 1e-9 of the terms of P in the first interval and 1e-3 in the second."""
    stated = Stated({("A", "A"): [component([[0.01]], [0, 4])]}, sums={"P": [SumRule(0, 4, ((1.0, "A"), (-1.0, "B")))]})
    tables = {"P": ([0, 4], [1]), "A": ([0, 4], [1]), "B": ([0, 2, 4], [1e-9, 1e-3])}
    assert list(averages(stated, tables, [0, 2, 4]).state("P")) == [IntervalState.NOT_GIVEN] * 2
    found = averages(stated, tables, [0, 2, 4], negligible=1e-8)
    assert list(found.state("P")) == [IntervalState.GIVEN, IntervalState.NOT_GIVEN]
    assert found.overlooked("P") == pytest.approx([1e-9, 0], rel=1e-6)


def test_only_the_terms_of_a_sum_can_be_negligible():
    stated = Stated({("A", "A"): [component([[0.01]], [1, 2])]})
    found = averages(stated, {"A": ([0, 1, 2], [1e-12, 1])}, [0, 2], negligible=1e-8)
    assert list(found.state("A")) == [IntervalState.PARTIAL]


def test_two_sums_that_name_each_other_on_different_energies():
    """P = Q + B below 2 and Q = P - B above it, with B without a covariance."""
    blocks = {("Q", "Q"): [component([[0.01]], [0, 2])], ("P", "P"): [component([[0.04]], [2, 4])]}
    stated = Stated(blocks, sums={"P": [SumRule(0, 2, ((1.0, "Q"), (1.0, "B")))], "Q": [SumRule(2, 4, ((1.0, "P"), (-1.0, "B")))]})
    found = averages(stated, {"P": ([0, 4], [1]), "Q": ([0, 4], [1]), "B": ([0, 4], [1e-10])}, [0, 2, 4], negligible=1e-8)
    assert [list(found.state(q)) for q in "PQ"] == [[IntervalState.GIVEN] * 2] * 2
    assert np.diag(value(found, "P")) == pytest.approx([0.01, 0.04]) == np.diag(value(found, "Q"))


def test_a_term_that_the_evaluation_does_not_have_adds_nothing():
    stated = Stated({("A", "A"): [component([[0.01]], [0, 4])]}, sums={"P": [SumRule(0, 4, ((1.0, "A"), (1.0, "B")))]})
    found = averages(stated, {"P": ([0, 4], [1]), "A": ([0, 4], [1])}, [0, 4])
    assert list(found.state("P")) == [IntervalState.GIVEN]
    assert value(found, "P") == pytest.approx(np.array([[0.01]]), rel=1e-13)


def test_a_pair_with_a_mesh_for_each_quantity_either_way_round():
    m = np.arange(1.0, 7.0).reshape(2, 3)
    found = averages(Stated({("a", "b"): [component(m, [0, 1, 3], [0, 2, 3, 4])]}), {q: ([0, 4], [1]) for q in "ab"}, [0, 2, 4])
    wanted = np.array([[0.5, 0.5], [0, 0.5]]) @ m @ np.array([[1, 0, 0], [0, 0.5, 0.5]]).T
    assert value(found, "a", "b") == pytest.approx(wanted, rel=1e-13)
    assert np.array_equal(value(found, "b", "a"), value(found, "a", "b").T)


def test_a_pair_on_one_mesh_keeps_which_quantity_is_the_row():
    stated = Stated({("a", "b"): [component([[0.01, 0.02], [0.03, 0.04]], TWO)]})
    found = averages(stated, {"a": (TWO, [1, 1]), "b": (TWO, [1, 1])}, TWO)
    assert value(found, "a", "b") == pytest.approx(np.array([[0.01, 0.02], [0.03, 0.04]]), rel=1e-13)
    assert value(found, "b", "a") == pytest.approx(np.array([[0.01, 0.03], [0.02, 0.04]]), rel=1e-13)


def test_neutrons_per_fission_take_part_of_the_uncertainty_of_the_fission_rate():
    stated = Stated({("f", "f"): [component(np.diag([0.01, 0.04]), TWO)], ("nu", "nu"): [component([[0.0]], [0, 2])]})
    found = averages(stated, {"f": (TWO, [1, 1]), "nu": (TWO, [2, 3])}, [0, 2], rate=lambda q: "f" if q == "nu" else None)
    assert value(found, "nu").item() == pytest.approx(0.003125, rel=1e-12)
    assert value(found, "nu", "f").item() == pytest.approx(0.00375, rel=1e-12)
    assert value(found, "nu", parts=("own", None)).item() == 0.0
    of_the_product = 2.5 ** 2 * value(found, "f") + 2 * 2.5 * value(found, "nu", "f") + value(found, "nu")
    assert of_the_product.item() == pytest.approx(0.1, rel=1e-12)


def exact(x, y, low, high, slowing_down):
    """The integral of straight segments, times 1/E or not, to forty digits."""
    with localcontext() as context:
        context.prec = 40
        x, y = [Decimal(float(v)) for v in x], [Decimal(float(v)) for v in y]
        low, high, total = Decimal(float(low)), Decimal(float(high)), Decimal(0)
        for x0, x1, y0, y1 in zip(x, x[1:], y, y[1:]):
            a, b = max(x0, low), min(x1, high)
            if a < b:
                slope = (y1 - y0) / (x1 - x0)
                at0 = y0 - slope * x0
                total += (at0 * (b / a).ln() + slope * (b - a) if slowing_down
                          else at0 * (b - a) + slope * (b * b - a * a) / 2)
        return total


@pytest.mark.parametrize("slowing_down", [False, True])
def test_a_resonance_inside_an_interval_and_across_a_group(slowing_down):
    x = np.unique(np.concatenate([np.linspace(1, 40, 200), 10.3 + 0.1 * np.sinh(np.linspace(-5, 5, 401))]))
    x = x[(x >= 1) & (x <= 40)]
    y = 0.01 + 1.0e3 / (1 + ((x - 10.3) / 0.1) ** 2)
    mesh, edges = np.array([1.0, 10.0, 20.0, 40.0]), np.array([1.0, 9.0, 10.35, 15.0, 40.0])
    matrix = np.array([[4e-4, 1e-4, 0], [1e-4, 9e-4, -2e-4], [0, -2e-4, 1e-2]])
    one = np.ones_like(x)
    with localcontext() as context:
        context.prec = 40
        share = [[exact(x, y, max(a, c), min(b, d), slowing_down) / exact(x, one, a, b, slowing_down) if max(a, c) < min(b, d)
                  else Decimal(0) for c, d in zip(mesh, mesh[1:])] for a, b in zip(edges, edges[1:])]
        wanted = [[float(sum(p * Decimal(float(matrix[i, j])) * q for i, p in enumerate(row) for j, q in enumerate(column)))
                   for column in share] for row in share]
    found = AverageCovariance(Stated({("a", "a"): [component(matrix, mesh)]}), lambda q: (x, y, LINLIN), edges,
                              Weight.slowing_down() if slowing_down else FLAT)
    got, size = found.covariance("a")
    assert np.all(abs(got - wanted) <= 1e-8 * size)
    assert got == pytest.approx(np.array(wanted), rel=1e-9)
    assert max(found.checks.values()) < 1


def test_an_edge_one_rounding_away_from_an_energy_of_the_file():
    below = np.nextafter(1.0, 0.0)
    found = averages(Stated({("a", "a"): [component(np.diag([0.04, 0.09]), TWO)]}), {"a": (TWO, [1, 1])}, [0, below, 2])
    assert value(found, "a") == pytest.approx(np.diag([0.04, 0.09]), rel=1e-13, abs=1e-15)


def test_a_wrong_aggregation_is_refused(monkeypatch):
    found = averages(Stated({("a", "a"): [component(np.diag([0.04, 0.09]), TWO)]}), {"a": (TWO, [1, 1])}, [0.5, 2])
    factor = AverageCovariance._factor
    monkeypatch.setattr(AverageCovariance, "_factor", lambda *args: tuple(1.001 * f for f in factor(*args)))
    with pytest.raises(ArithmeticError, match="covariance of a and a"):
        found.covariance("a")


@pytest.mark.parametrize("name, message", [("_density", "covariance of a and a"), ("_integral", "cells of a")])
def test_a_wrong_short_range_variance_is_refused(monkeypatch, name, message):
    stated = Stated(short={"a": [ShortRange(np.array([0.0, 5.0, 10.0]), np.array([1.0, 2.0]))]})
    found = averages(stated, {"a": ([0, 10], [1])}, [0, 2, 10])
    right = getattr(AverageCovariance, name)

    def wrong(self, first, *rest):
        out = right(self, first, *rest)
        if name == "_density":
            return 1.001 * out
        return (1.001 * out[0], out[1]) if rest[1:] == (2,) and len(first) == 4 else out
    monkeypatch.setattr(AverageCovariance, name, wrong)
    with pytest.raises(ArithmeticError, match=message):
        found.covariance("a")


def test_a_pair_that_is_not_its_transpose_is_refused(monkeypatch):
    stated = Stated({("a", "b"): [component([[0.01, 0.02], [0.03, 0.04]], TWO)]})
    found = averages(stated, {"a": (TWO, [1, 1]), "b": (TWO, [1, 2])}, TWO)
    found.covariance("a", "b")
    between = Stated.between
    monkeypatch.setattr(Stated, "between", lambda self, a, b: [c if (a, b) in self.blocks else Component(c.matrix.T, c.rows, c.columns, c.relative)
                                                               for c in between(self, a, b)])
    with pytest.raises(ArithmeticError, match="covariance of a and b against that of b and a"):
        found.covariance("a", "b")


def test_an_asymmetric_matrix_of_one_quantity_is_given_as_it_is_stated():
    found = averages(Stated({("a", "a"): [component([[0.01, 0.02], [0.03, 0.04]], TWO)]}), {"a": (TWO, [1, 1])}, TWO)
    assert value(found, "a") == pytest.approx(np.array([[0.01, 0.02], [0.03, 0.04]]))


def test_the_numbers_of_the_file_are_checked_once_for_all_the_groups(monkeypatch):
    stated = Stated({("a", "a"): [component(np.diag([0.04, 0.09]), TWO), component([[0.5]], [0, 2], relative=False)]})
    checked, table = {}, {"a": steps(TWO, [1, 3])}.__getitem__
    first = AverageCovariance(stated, table, [0, 2], FLAT, checked=checked)
    first.covariance("a")
    assert ("a", "a") in checked and first.checks["numbers stated of a and a"] < 1
    kept = checked["a", "a"]
    AverageCovariance(stated, table, TWO, FLAT, checked=checked).covariance("a")
    assert checked["a", "a"] is kept
    # A number read from the wrong interval, seen by nothing that depends on the groups asked for.
    cells = AverageCovariance._by_cell
    monkeypatch.setattr(AverageCovariance, "_by_cell", lambda self, average, part, basis, relative: cells(self, average, part, basis, True))
    with pytest.raises(ArithmeticError, match="numbers stated of a and a"):
        AverageCovariance(stated, table, [0, 2], FLAT).covariance("a")


def test_a_table_not_the_one_averaged_is_refused():
    found = averages(Stated({("a", "a"): [component(np.diag([0.04, 0.09]), TWO)]}), {"a": (TWO, [1, 1])}, [0.5, 2])
    found.average("a")
    found._kept[("table", "a")] = steps(TWO, [1, 1.001])
    with pytest.raises(ArithmeticError, match="cells of a"):
        found.covariance("a")


@pytest.mark.parametrize("number, mesh, moves", [
    ([0.1, 0.1, 0.1], [1.0, 1.7, 3.1, 7.3], False),
    ([0.1, 0.1, 0.3], [0.5, 9.0], False),
    ([0.1, 0.1, 0.3], [1.0, 3.3, 7.3], True)])
def test_what_an_average_cannot_take_from_its_weight_is_exactly_zero(number, mesh, moves):
    x, matrix = np.array([0.5, 2.9, 9.0]), np.diag(np.full(len(mesh) - 1, 0.04))
    stated = Stated({("f", "f"): [component(matrix, mesh)], ("n", "n"): [component(np.zeros((1, 1)), [0.5, 9.0])]})
    tables = {"f": (x, np.array([0.3, 1.9, 0.7]), LINLIN), "n": (x, np.array(number), LINLIN)}
    found = AverageCovariance(stated, tables.__getitem__, [1.0, 7.3], Weight.slowing_down(), {"n": "f"}.get)
    assert (found.covariance("n")[0][0, 0] != 0) == (found.covariance("n", "f")[0][0, 0] != 0) == moves
