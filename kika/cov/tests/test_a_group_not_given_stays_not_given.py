"""``nan`` in a covariance is a group the evaluation gives no covariance of: no output turns it into a number."""
from __future__ import annotations

import numpy as np
import pytest

from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.cov.legendre_covariance import LegendreCovariance
from kika.cov.parse_covmat import write_boxer, write_covfil

GRID = [1.0, 2.0, 3.0, 4.0]


def _matrix():
    matrix = np.diag([0.01, 0.0, 0.0])
    matrix[1, :] = matrix[:, 1] = np.nan
    return matrix


def _cross_sections(is_relative=True):
    cov = CrossSectionCovariance(num_groups=3, energy_grid=GRID, energy_unit="eV")
    cov.add_matrix(26056, 2, 26056, 2, _matrix(), energy_grid=GRID, is_relative=is_relative)
    cov.cross_sections[(26056, 2)] = np.array([1.0, 1.0, 0.0])
    return cov


def _legendre():
    cov = LegendreCovariance()
    cov.add_matrix(26056, 2, 1, 26056, 2, 1, _matrix(), GRID, True, "lab")
    return cov


@pytest.mark.parametrize("is_relative", [True, False])
def test_a_curve_has_a_gap_and_keeps_its_zeros(is_relative):
    _, curve = _cross_sections(is_relative).to_plot_data(nuclide=26056, mt=2)
    np.testing.assert_allclose(curve.y, [10.0, np.nan, 0.0, 0.0])


@pytest.mark.parametrize("cov", [_cross_sections(), _legendre()])
def test_a_correlation_is_one_on_the_diagonal_only_where_the_variance_is_given(cov):
    for correlation in (cov.correlation_matrix, cov.clipped_correlation_matrix):
        np.testing.assert_array_equal(np.diag(correlation), [1.0, np.nan, 1.0])


def test_a_legendre_heatmap_keeps_the_gap_in_its_uncertainties():
    data = _legendre().to_heatmap_data(nuclide=26056, mt=2, legendre_coeffs=1)
    np.testing.assert_allclose(data.uncertainty_data[1], [10.0, np.nan, 0.0])


@pytest.mark.parametrize("write, cov", [
    (write_boxer, _cross_sections()), (write_covfil, _cross_sections()), (write_covfil, _legendre())])
def test_a_format_that_cannot_hold_it_is_refused_before_the_file_is_opened(write, cov, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="not given.*Fe56 MT2"):
        write(cov, str(out))
    assert not out.exists()
