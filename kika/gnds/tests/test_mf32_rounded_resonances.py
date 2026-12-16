"""MF32's resonances named as File 2 names them (``parameter_layout._asFile2``)."""
import pytest

from kika.gnds.parameter_layout import _asFile2
from kika.nuclear_data.model import ConversionReport

FILE2 = [(61.56, 2.485715e-4, 5.789286e-2), (62.0, 1.0e-3, 5.8e-2), (62.004, 1.0e-3, 5.8e-2)]


def test_exact_parameters_are_left_alone():
    report = ConversionReport()
    assert _asFile2(FILE2, list(FILE2[:2]), report) == FILE2[:2]
    assert report.isClean


def test_a_rounded_width_names_file_2s_resonance_and_says_so():
    report = ConversionReport()
    assert _asFile2(FILE2, [(61.56, 2.49e-4, 5.789286e-2)], report) == [FILE2[0]]
    assert any("rounded" in note for note in report.approximations)


def test_a_width_that_is_no_rounding_is_refused():
    with pytest.raises(ValueError, match="not File 2's"):
        _asFile2(FILE2, [(61.56, 2.51e-4, 5.789286e-2)], ConversionReport())


def test_two_resonances_never_share_one():
    found = _asFile2(FILE2, [(62.0, 1.0e-3, 5.8e-2), (62.0, 1.0e-3, 5.8e-2)], ConversionReport())
    assert len(found) == 2
