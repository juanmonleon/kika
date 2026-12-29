"""Covariances of the group probabilities of a spectrum, against cases solved by hand and against spectra that move."""
import numpy as np
import pytest

from kika.algebra import LINLIN, overlap_fractions
from kika.processing.covariances import IntervalState, SpectrumCovariance, SpectrumRange
from kika.processing.groups import GroupState, ReactionRate, Weight
from kika.processing.groups.spectra import Emission, SpectrumIntegrals, Table, Tables, spectrum_groups

MESH = np.array([0.0, 1e5, 1e6, 2e6, 4e6, 2e7])
RANGES = [(1e-5, 1e6), (1e6, 5e6)]
INCIDENT = np.array([1e-5, 5e5, 1e6, 3e6, 5e6, 2e7])
OUT = np.array([0.0, 5e4, 1e5, 7e5, 1e6, 1.5e6, 2e6, 3e6, 4e6, 8e6, 2e7])
RATE = np.array([1e-5, 1e6, 2e7]), np.array([500.0, 1.0, 2.0])


def densities(shift, low, high):
    """Triangles that go to higher energies with the incident one, plus *shift* spread over each interval of the mesh between two energies."""
    tables = []
    for e in np.unique(np.r_[INCIDENT, low, high]):
        peak = 1e6 + 0.1 * e
        x = np.unique(np.r_[MESH, peak])
        # Half of it is even: nowhere does the shift leave a negative density.
        y = 0.5 * np.where(x < peak, x / peak, (2e7 - x) / (2e7 - peak)) / 1e7 + 0.5 / 2e7
        # Every point twice: the density has a step at each of the mesh.
        added = (np.asarray(shift) / np.diff(MESH))[np.searchsorted(MESH, 0.5 * (x[1:] + x[:-1])) - 1] * (low <= e <= high)
        tables.append(Table(e, [(np.repeat(x, 2)[1:-1], np.repeat(y, 2)[1:-1] + np.repeat(added, 2), LINLIN)]))
    return Tables([(LINLIN, tables)])


def test_the_parts_of_a_mesh():
    found = overlap_fractions([0, 1, 3, 4], [-1, 0.5, 2, 3.5])
    np.testing.assert_allclose(found, [[.5, 0, 0], [.5, .5, 0], [0, .5, .5]], rtol=1e-15)
    np.testing.assert_allclose(overlap_fractions(MESH, OUT).sum(axis=0), 1)
    with pytest.raises(ValueError, match="increasing"):
        overlap_fractions([0, 0, 1], [0, 1])


def made(stated, average=None):
    """The covariances of a spectrum that does not depend on the incident energy, given by the probability of any interval."""
    average = average or (lambda bounds: np.diff(np.clip(bounds, 0, 2e7)) / 2e7)

    def spectrum(mt, edges, weight, bounds):
        size = np.diff(edges)
        inside = average(np.r_[0.0, bounds, 2e7] if bounds[0] > 0 else np.r_[bounds[0], bounds, 2e7])
        value = size[:, None] * inside
        return SpectrumIntegrals(np.asarray(edges), value, value, 0 * value, size, np.ones(size.size), np.full(size.size, GroupState.OK), bounds=np.asarray(bounds, dtype=float))
    return SpectrumCovariance({18: stated}, spectrum, 0.0)


def balanced(seed, size=MESH.size - 1, scale=1e-3):
    a = np.random.default_rng(seed).normal(size=(size, size)) * scale
    a -= a.mean(axis=0)
    return a @ a.T


def test_groups_are_sums_and_even_parts_of_the_intervals():
    first, second = balanced(1), balanced(2)
    source = made([(*RANGES[0], MESH, first), (*RANGES[1], MESH, second)])
    found = source.groups(OUT, Weight.constant(), INCIDENT)
    part = overlap_fractions(MESH, OUT)
    np.testing.assert_allclose(found.covariance(18, 0), part @ first @ part.T, rtol=1e-12)
    np.testing.assert_allclose(found.covariance(18, 0, 1), part @ first @ part.T, rtol=1e-12)
    np.testing.assert_allclose(found.covariance(18, 2), part @ second @ part.T, rtol=1e-12)
    assert np.isnan(found.covariance(18, 1, 2)).all()
    np.testing.assert_allclose(found.covariance(18, 0).sum(), 0, atol=1e-18)
    # The last incident group has no range; one over two of them has only the two extremes.
    assert np.isnan(found.covariance(18, 4)).all() and found.state()[4, 0] == IntervalState.NOT_GIVEN
    wide = source.groups(MESH, Weight.constant(), [5e5, 2e6])
    assert np.isnan(wide.deviation()).all() and np.all(wide.state() == IntervalState.PARTIAL)
    a, b = np.sqrt(np.diag(first)), np.sqrt(np.diag(second))
    apart, together = wide.deviation_between()
    np.testing.assert_allclose(apart[0], np.hypot(a / 3, 2 * b / 3), rtol=1e-12)
    np.testing.assert_allclose(together[0], a / 3 + 2 * b / 3, rtol=1e-12)
    np.testing.assert_array_equal(found.cuts()[0], [True, True, True, True, True, True, True, True, True, True])
    assert not wide.cuts().any() and any("more than one range" in n for n in wide.notes())
    assert max(found.checks.values()) <= 1


def test_a_group_over_the_end_of_the_mesh():
    mesh = MESH[1:]
    source = made([(*RANGES[0], mesh, balanced(1, 4))])
    found = source.groups([0.0, 5e4, 5e5, 1e6], Weight.constant(), [1.0, 1e5])
    np.testing.assert_array_equal(found.state()[0], [IntervalState.NOT_GIVEN, IntervalState.PARTIAL, IntervalState.GIVEN])
    assert np.isnan(found.deviation()[0, :2]).all() and np.isfinite(found.covariance()[2, 2])
    assert source.ranges()[0].outside == pytest.approx(1e5 / 2e7)

    # Nothing is left out where the spectrum is zero.
    empty = made([(*RANGES[0], mesh, balanced(1, 4))], lambda bounds: np.diff(np.clip(bounds, 1e5, 2e7)) / 1.99e7)
    assert empty.groups([0.0, 5e4, 5e5, 1e6], Weight.constant(), [1.0, 1e5]).state()[0, 1] == IntervalState.GIVEN


def test_the_covariance_is_that_of_a_spectrum_that_moves():
    """A density added in every interval, the same at all the incident energies of a range, moves the averages as the matrix says."""
    shift, edges = np.array([1.0, -2.0, 3.0, 1.0, -3.0]) * 1e-4, np.array([1e6, 3e6, 5e6])

    def average(shift):
        return spectrum_groups(ReactionRate(*RATE, edges, Weight.slowing_down()), [Emission((), densities(shift, 1e6, 5e6))], OUT).average[:, 1:-1]
    change = average(shift) - average(0 * shift)
    np.testing.assert_allclose(change, np.tile(overlap_fractions(MESH, OUT) @ shift, (2, 1)), rtol=0, atol=1e-8 * abs(shift).max())


@pytest.mark.parametrize("covariance, word", [
    (np.zeros((5, 5)), "null"), (balanced(1) + 1e-6 * np.eye(5), "add up"), (1e6 * balanced(1), "larger than a probability"),
    (balanced(1) - np.diag([1e-3, 0, 0, 0, 0]), "negative"),
    (1e-6 * np.array([[1, 2, -3, 0, 0], [2, 1, -3, 0, 0], [-3, -3, 6, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]), "than their variances allow")])
def test_what_makes_a_matrix_not_recommended(covariance, word):
    one = made([(*RANGES[0], MESH, covariance)]).ranges()[0]
    assert not one.recommended and any(word in n and "not recommended" in n for n in one.notes)


def test_a_matrix_written_with_few_digits_adds_up_to_them():
    exact = balanced(4)
    power = 10.0 ** (np.floor(np.log10(np.abs(exact))) - 3)
    average = np.full(5, 1e-5)
    rounded = np.triu(np.round(exact / power) * power)
    rounded += np.triu(rounded, 1).T
    one = SpectrumRange(1.0, 2.0, MESH, rounded, average)
    assert one.unbalance > 1e-5 and one.normalised
    assert not SpectrumRange(1.0, 2.0, MESH, rounded + 1e-8 * np.eye(5), average).normalised
