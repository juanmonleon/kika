"""Averages of a matrix over joined, split and partly covered bins, against their values by hand."""
import numpy as np
import pytest

from kika.processing.multigroup import (WeightingFunction, absolute_to_relative, collapse_covariance, compute_rebin_operator,
                                        relative_to_absolute)

C = np.array([[0.04, 0.01], [0.01, 0.09]])


@pytest.mark.parametrize("mesh, weight", [
    ([0.0, 1.0, 3.0], ()),
    (np.exp([0.0, 1.0, 3.0]), (WeightingFunction.lethargy, WeightingFunction.lethargy_antiderivative)),
])
def test_joined_bins_take_the_share_of_the_weight_in_each(mesh, weight):
    operator = compute_rebin_operator(np.array(mesh), np.array(mesh)[[0, 2]], *weight)
    np.testing.assert_allclose(operator, [[1 / 3, 2 / 3]], rtol=1e-14)
    np.testing.assert_allclose(collapse_covariance(C, operator), [[(0.04 + 4 * 0.01 + 4 * 0.09) / 9]], rtol=1e-14)


def test_a_split_bin_is_copied_and_the_part_outside_the_mesh_counts_as_zero():
    operator = compute_rebin_operator(np.array([0.0, 1.0, 3.0]), np.array([0.0, 1.0, 2.0, 4.0, 5.0]))
    np.testing.assert_allclose(operator, [[1, 0], [0, 1], [0, 0.5], [0, 0]])
    np.testing.assert_allclose(np.diag(collapse_covariance(C, operator)), [0.04, 0.09, 0.09 / 4, 0.0])


def test_a_bin_where_the_weight_has_no_integral_is_refused():
    weight = WeightingFunction.maxwellian, WeightingFunction.maxwellian_antiderivative
    mesh = np.array([1e-5, 0.1, 1.0, 10.0, 1e3])
    with pytest.raises(ValueError, match="2 of the 4 bins asked for, the first from 1 to 10"):
        compute_rebin_operator(mesh, mesh, *weight)
    np.testing.assert_allclose(compute_rebin_operator(mesh, mesh[:3], *weight), np.eye(4)[:2])


def test_relative_and_absolute_are_inverse_and_a_zero_value_has_no_relative():
    rows, columns = np.array([2.0, 5.0]), np.array([3.0, 0.0])
    absolute = relative_to_absolute(C, rows, columns)
    np.testing.assert_allclose(absolute, [[0.24, 0.0], [0.15, 0.0]])
    np.testing.assert_allclose(absolute_to_relative(absolute, rows, columns), [[0.04, np.nan], [0.01, np.nan]])
