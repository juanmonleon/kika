"""The group structures against what their authors published."""
import numpy as np
import pytest

from kika.energy_grids import grids

STRUCTURES = {k: v for k, v in vars(grids).items() if k.isupper()}


@pytest.mark.parametrize("name", STRUCTURES)
def test_boundaries_increase(name):
    assert np.all(np.diff(STRUCTURES[name]) > 0)


@pytest.mark.parametrize("name", ["SHEMCEA281", "SHEMEPM295", "SHEMCEAEPM361", "SHEMEPM315"])
def test_shem_has_the_boundaries_of_its_paper(name):
    """Hebert and Santamarina, PHYSOR 2008, appendix A, between 3.4 and 9.2 keV."""
    edges = np.array(STRUCTURES[name])
    for energy in (4.0973e-3, 5.0045e-3, 6.1125e-3, 7.4658e-3, 9.1188e-3):
        assert np.abs(edges / energy - 1).min() < 2e-5


def test_a_lethargy_structure_has_all_its_digits():
    lethargy = np.log(10.0 / np.array(grids.EURLIB100))
    np.testing.assert_allclose(lethargy, np.round(lethargy, 3), atol=5e-7)
