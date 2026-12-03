import numpy as np
from kika.algebra import GAUSS3_FRACTIONS, GAUSS3_WEIGHTS, chord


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
