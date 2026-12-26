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


def test_file_32_signs_aj_as_file_2_does():
    """Gd-155 (I=3/2): J=1 at L=0 takes one channel spin only, and its tape leaves AJ unsigned."""
    from kika.endf.model_adapter.resonances import tapeAJ

    assert tapeAJ(0, 1.0, 1.0, 1.5, unsigned=True) == 1.0
    assert tapeAJ(0, 1.0, 1.0, 1.5, unsigned=False) == -1.0
    # L=1, J=1 is reached by both channel spins, so the sign is data and stays.
    assert tapeAJ(1, 1.0, 1.0, 1.5, unsigned=True) == -1.0


@pytest.mark.tape
def test_gd155_comes_back_with_the_tapes_spins_in_both_files(tmp_path):
    import kika
    from kika._nuclear_data import nuclear_data

    tape = nuclear_data("endf", "endfb81", "n-064_Gd_155.endf")
    nndc = nuclear_data("gnds", "endfb81", "n-064_Gd_155.endf.gnds.xml")
    if tape is None or nndc is None:
        pytest.skip("Gd-155 of ENDF/B-VIII.1 is not on this machine")
    kika.write(kika.read(tape), tmp_path / "o.xml", format="gnds")

    def spins(path):
        rows = [(line[70:75], line[:22]) for line in path.read_text().splitlines()]
        return [row for row in rows if row[0] in (" 2151", "32151")
                and row[1] in (" 2.008000+0 1.000000+0", " 2.008000+0-1.000000+0")]
    for gnds in (tmp_path / "o.xml", nndc):
        kika.write(kika.read(gnds), tmp_path / "o.endf", format="endf")
        assert spins(tmp_path / "o.endf") == spins(tape)
