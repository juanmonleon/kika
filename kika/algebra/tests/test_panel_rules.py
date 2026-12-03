import numpy as np
import pytest
from kika.algebra import GAUSS3_FRACTIONS, GAUSS3_WEIGHTS, chord, validate
from kika.algebra.evaluate import panel_value


def test_chord_reads_the_ends_and_the_middle():
    y1=np.array([1.,-2.]);y2=np.array([3.,4.])
    np.testing.assert_array_equal(chord(y1,y2,0.),y1)
    np.testing.assert_array_equal(chord(y1,y2,.5),[2.,1.])
    np.testing.assert_array_equal(chord(y1[:,None],y2[:,None],np.array([0.,1.])),[[1.,3.],[-2.,4.]])


def test_gauss3_integrates_degree_five_exactly_on_the_unit_panel():
    assert abs(GAUSS3_WEIGHTS.sum()-1.)<1e-15
    np.testing.assert_allclose(GAUSS3_FRACTIONS,[.5-np.sqrt(15)/10,.5,.5+np.sqrt(15)/10],rtol=0,atol=2e-16)
    for k in range(6):
        assert abs(GAUSS3_WEIGHTS@GAUSS3_FRACTIONS**k-1/(k+1))<1e-15
    assert not GAUSS3_FRACTIONS.flags.writeable and not GAUSS3_WEIGHTS.flags.writeable


@pytest.mark.parametrize("T", [0.0, 2.5e6])
def test_law_6_is_the_coulomb_form_through_both_ends(T):
    A, B = 3.0e6, 4.0e3
    law = lambda x: A / x * np.exp(-B / np.sqrt(x - T))
    x1, x2 = T + 1.0e5, T + 4.0e6
    q = np.geomspace(x1, x2, 101)[1:-1]
    np.testing.assert_allclose(panel_value(x1, law(x1), x2, law(x2), 6, q, threshold=T), law(q), rtol=1e-12)


def test_law_6_next_to_an_end_at_zero_is_zero():
    q = np.array([1.0 + 1e-9, 1.5, 2.0 - 1e-9])
    np.testing.assert_array_equal(panel_value(1.0, 0.0, 2.0, 3.0, 6, q), 0.0)
    np.testing.assert_array_equal(panel_value(1.0, 3.0, 2.0, 0.0, 6, q), 0.0)


def test_a_table_does_not_take_law_6_without_its_threshold():
    with pytest.raises(ValueError, match="1-5"):
        validate([1.0, 2.0], [1.0, 2.0], 6)
