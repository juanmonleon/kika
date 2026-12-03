import numpy as np
import pytest

from kika.endf.classes.mf4.mixed import MF4MTMixed
from kika.endf.classes.mf4.polynomial import MF4MTLegendre

ENERGIES = [1.0e5, 1.0e6, 1.0e7]
ROWS = [[0.1], [0.4, 0.2], [0.7, 0.3, 0.05]]


def _sections(laws):
    return [MF4MTLegendre(number=2, _interpolation=laws, _energies=ENERGIES, _legendre_coeffs=ROWS).get_coefficients_at_energy,
            MF4MTMixed(number=2, _interpolation=laws, _energies=ENERGIES, _legendre_coeffs=ROWS).get_legendre_coefficients]


@pytest.mark.parametrize("which", [0, 1], ids=["legendre", "mixed"])
def test_a_grid_energy_returns_its_own_row(which):
    assert _sections([(3, 2)])[which](1.0e6) == [0.4, 0.2]


@pytest.mark.parametrize("which", [0, 1], ids=["legendre", "mixed"])
def test_between_grid_energies_the_rows_are_interpolated_with_the_section_laws(which):
    lin = _sections([(3, 2)])[which](5.5e5)
    assert lin == pytest.approx([0.25, 0.1])
    loglin = _sections([(3, 3)])[which](np.sqrt(1.0e6 * 1.0e7))
    assert loglin == pytest.approx([0.55, 0.25, 0.025])


@pytest.mark.parametrize("which", [0, 1], ids=["legendre", "mixed"])
def test_outside_the_grid_there_is_nothing(which):
    get = _sections([(3, 2)])[which]
    assert get(1.0e4) == [] and get(2.0e7) == []
