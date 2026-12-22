"""The mean value of a cross section or a Legendre coefficient in each bin of a covariance."""
from types import SimpleNamespace

import numpy as np
import pytest

from kika.sampling.joint_blocks import ComponentKey
from kika.sampling.mean_values import mean_values

EDGES = np.array([1.0, 10.0, 20.0, 40.0])


def _index(*components):
    return {"block": {"components": list(components),
                      "grids": {c: EDGES for c in components}}}


def _evaluation(files, mf2=None, lrp=0):
    contents = {mf: SimpleNamespace(mt=sections) for mf, sections in files.items()}
    contents[1] = SimpleNamespace(mt={451: SimpleNamespace(_lrp=lrp)})
    if mf2 is not None:
        contents[2] = SimpleNamespace(mt={151: SimpleNamespace(_isotopes=[
            SimpleNamespace(energy_ranges=mf2)])})
    return SimpleNamespace(files=contents, mf=contents)


def _section(x, y, **fields):
    return SimpleNamespace(zaid=26056.0, energies=x, cross_sections=y, **fields)


def test_the_largest_value_can_be_inside_a_bin():
    key = ComponentKey(26056, 33, 16)
    endf = _evaluation({3: {16: _section([5.0, 15.0, 30.0], [0.0, 6.0, 0.0])}})
    got = mean_values(endf, _index(key))[key]
    assert got.lower == pytest.approx([0.0, 3.0, 4.0])
    assert got.largest == pytest.approx([3.0, 6.0, 4.0])


def test_the_background_of_a_resonance_range_is_not_a_mean_value():
    capture, inelastic = ComponentKey(26056, 33, 102), ComponentKey(26056, 33, 51)
    flat = _section([1.0, 40.0], [2.0, 2.0])
    endf = _evaluation({3: {102: flat, 51: flat}}, lrp=1, mf2=[
        SimpleNamespace(lru=1, el=1e-5, eh=15.0)])
    got = mean_values(endf, _index(capture, inelastic))
    assert np.isnan(got[capture].largest).tolist() == [True, True, False]
    assert got[inelastic].largest == pytest.approx([2.0, 2.0, 2.0])
    given = mean_values(endf, _index(capture), {102: flat})
    assert given[capture].largest == pytest.approx([2.0, 2.0, 2.0])


def test_a_legendre_coefficient_is_read_from_inside_the_bin_and_in_absolute_value():
    key = ComponentKey(26056, 34, 2, 1)
    angular = SimpleNamespace(zaid=26056.0, legendre_table=lambda order: (
        [1.0, 10.0, 10.0, 40.0], [[1, 0.1], [1, 0.1], [1, -0.4], [1, 0.2]], [2, 2, 2], True))
    got = mean_values(_evaluation({4: {2: angular}}), _index(key))[key]
    assert got.lower == pytest.approx([0.1, 0.4, 0.2])
    assert got.largest == pytest.approx([0.1, 0.4, 0.2])


def test_what_the_evaluation_does_not_have_is_left_out():
    missing, other = ComponentKey(26056, 33, 102), ComponentKey(92238, 33, 16)
    endf = _evaluation({3: {16: _section([1.0, 40.0], [1.0, 1.0])}})
    assert mean_values(endf, _index(missing, other)) == {}
