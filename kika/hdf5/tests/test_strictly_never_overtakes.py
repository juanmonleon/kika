"""A step's nudged right face never reaches the next node of its form.

JEFF-4.0 Pd-105 and Cs-134 MT102 end in a step at 30 MeV with the next node one
ULP above; nudged by 1e-12 past it and sorted, the face drew a ramp to 200 MeV.
"""
import numpy as np
import pytest

from kika.hdf5.processing import _shortSteps, _strictly

E = 3.0e7
ULP = np.nextafter(E, np.inf) - E


def test_a_step_one_ulp_below_the_next_node_drops_its_right_face():
    x = [1e7, E, E, E + ULP, 2e8]
    y = [1.0, 3.7e-4, 3.7e-4, 0.0, 0.0]
    xs, ys = _strictly(x, y)
    assert xs.tolist() == [1e7, E, E + ULP, 2e8]
    assert ys.tolist() == [1.0, 3.7e-4, 0.0, 0.0]
    assert np.interp(1.88e8, xs, ys) == 0.0
    assert _shortSteps(x) == [E]


def test_a_node_inside_the_nudge_gets_the_face_halfway_to_it():
    x = [1e7, E, E, E + 4000 * ULP, 2e8]
    xs, ys = _strictly(x, [1.0, 2.0, 3.0, 3.1, 1.0])
    assert xs[1] == E and E < xs[2] < E + 4000 * ULP
    assert xs[2] == pytest.approx(E + 2000 * ULP, abs=ULP)
    assert ys.tolist() == [1.0, 2.0, 3.0, 3.1, 1.0]
    assert _shortSteps(x) == [E]


@pytest.mark.parametrize("x", [[1e7, E, E, 2e8], [1e7, E, E]])
def test_with_room_the_face_goes_up_one_part_in_1e12(x):
    xs, _ = _strictly(x, np.arange(len(x), dtype=float))
    assert xs[2] == E * (1.0 + 1.0e-12)
    assert np.all(np.diff(xs) > 0)
    assert _shortSteps(x) == []
