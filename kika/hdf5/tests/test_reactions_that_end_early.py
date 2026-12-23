"""A reaction the evaluation stops giving below its last energy is named in the report."""
import kika.nuclear_data.model as m
from kika.hdf5.names import EVAL_LABEL, RECON_LABEL
from kika.hdf5.processing import _endsEarly


def curve(xs, ys):
    return m.XYs1d(xs=xs, ys=ys, axes=m.crossSectionAxes())


def test_only_a_reaction_that_stops_with_a_value_is_named():
    stated = {2: curve([1.0, 2.0e8], [5.0, 3.0]), 51: curve([1.0e6, 3.0e7], [0.0, 0.0]),
              102: curve([1.0, 3.0e7], [1.0, 3.0e-4])}
    closed = {**stated, 102: curve([1.0, 3.0e7, 3.0e7, 2.0e8], [1.0, 3.0e-4, 0.0, 0.0])}
    assert _endsEarly({mt: {EVAL_LABEL: stated[mt], RECON_LABEL: closed[mt]} for mt in stated}) == [(102, 3.0e7, 3.0e-4)]
