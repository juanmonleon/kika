import numpy as np

from kika.processing.resonances.grid import _endf_field, field_steps


def test_wide_panels_are_skipped_without_changing_the_answer():
    rng=np.random.default_rng(5)
    energies=10**rng.uniform(-9,9.9,40000)
    x=np.unique(np.r_[energies,energies*(1+10**rng.uniform(-12,-3,len(energies)))])
    middle=_endf_field(x[:-1]+np.diff(x)/2)
    expected=np.flatnonzero(~((x[:-1]<middle)&(middle<x[1:])))
    assert len(expected)>1000
    np.testing.assert_array_equal(field_steps(x),expected)
