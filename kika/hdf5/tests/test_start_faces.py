"""A reaction that starts with a step is in the total from its first energy, not from the node before it."""
import numpy as np

from kika.hdf5.processing import PHOTON_TOTAL_TOLERANCE, _withStartFaces

GRID = np.array([1.0, 10.0, 20.0, 30.0])
ELASTIC = np.array([5.0, 4.0, 3.0, 2.0])


def test_the_step_has_both_faces():
    grid, values = _withStartFaces(GRID, {2: (ELASTIC, 0), 5: (np.array([0.0, 0.0, 1.0, 1.5]), 2)})
    assert grid.tolist() == [1.0, 10.0, 20.0 * (1.0 - 1.0e-12), 20.0, 30.0]
    late, start = values[5]
    assert late.tolist() == [0.0, 0.0, 0.0, 1.0, 1.5] and grid[start] == 20.0
    total = values[2][0] + late
    assert np.interp(15.0, grid, total) == np.interp(15.0, GRID, ELASTIC)


def test_a_reaction_that_starts_small_needs_no_node():
    small = 0.9 * PHOTON_TOTAL_TOLERANCE * ELASTIC[2]
    grid, _ = _withStartFaces(GRID, {2: (ELASTIC, 0), 51: (np.array([0.0, 0.0, small, 1.0]), 2)})
    assert grid is GRID
