"""What a section replacement leaves alone stays byte for byte as it was.

The writer rebuilds the MF1/MT451 directory in memory; these tests hold that to
writing the file and running :func:`update_mf1_directory` on it, on CRLF and LF
tapes, 80 and 75 columns wide.
"""
from pathlib import Path

import pytest

from kika.endf import open_endf
from kika.endf.read_endf import read_endf
from kika.endf.writers.endf_writer import ENDFWriter
from kika.endf.writers.update_directory import update_mf1_directory

DATA = Path(__file__).resolve().parent / "data"
TAPES = ["micro_fe56_xs_and_angular.endf", "micro_c12_mf6.endf", "micro_cf252_pfns.endf"]


def _crlf(path):
    return path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")


def _variant(tmp_path, name, newline):
    raw = (DATA / name).read_bytes().replace(b"\r\n", b"\n")
    path = tmp_path / f"{newline == b'\n' and 'lf' or 'crlf'}_{name}"
    path.write_bytes(raw.replace(b"\n", newline))
    return path


@pytest.mark.parametrize("newline", [b"\r\n", b"\n"], ids=["crlf", "lf"])
@pytest.mark.parametrize("name", TAPES)
def test_the_directory_rebuilt_in_memory_is_the_one_rebuilt_on_disk(tmp_path, name, newline):
    path = _variant(tmp_path, name, newline)
    tape = read_endf(str(path))
    mf3 = tape.files[3]
    # One MT fewer, so the directory has something to change.
    mf3.sections.pop(next(reversed(mf3.sections)))
    in_memory, on_disk = tmp_path / "memory.endf", tmp_path / "disk.endf"

    assert ENDFWriter(str(path)).replace_mf_section(mf3, str(in_memory))
    assert ENDFWriter(str(path)).replace_mf_section(mf3, str(on_disk), update_directory=False)
    assert update_mf1_directory(str(on_disk))

    assert in_memory.read_bytes() == on_disk.read_bytes()
    assert in_memory.read_bytes() != path.read_bytes()


def test_an_unchanged_record_keeps_what_follows_its_last_column(tmp_path):
    plain = tmp_path / "plain.endf"
    plain.write_bytes(_crlf(DATA / "micro_c12_mf6.endf"))
    lines = plain.read_bytes().split(b"\r\n")
    text = next(i for i, line in enumerate(lines) if line[70:75] == b" 1451" and i > 5)
    lines[text] = lines[text] + b" "  # ENDF/B-VIII.1 Fe-56 has a blank in column 76 here
    blank = tmp_path / "tape.endf"
    blank.write_bytes(b"\r\n".join(lines))

    for mf in (1, 3):
        written = []
        for source in (plain, blank):
            out = tmp_path / f"mf{mf}_out_{source.name}"
            assert ENDFWriter(str(source)).replace_mf_section(read_endf(str(source)).files[mf], str(out))
            written.append(out.read_bytes().split(b"\r\n"))
        from_plain, from_blank = written
        assert from_blank[text] == from_plain[text] + b" "
        assert from_blank[:text] + from_blank[text + 1:] == from_plain[:text] + from_plain[text + 1:]


def test_a_byte_cp1252_leaves_undefined_reads_and_comes_back(tmp_path):
    lines = _crlf(DATA / "micro_fe56_xs_and_angular.endf").split(b"\r\n")
    text = next(i for i, line in enumerate(lines) if line[70:75] == b" 1451" and i > 5)
    lines[text] = lines[text][:10] + b"\x81" + lines[text][11:]
    path = tmp_path / "tape.endf"
    path.write_bytes(b"\r\n".join(lines))

    tape = read_endf(str(path))
    assert open_endf(str(path)).files[1].sections[451].description == tape.files[1].sections[451].description
    out = tmp_path / "out.endf"
    assert ENDFWriter(str(path)).replace_mf_section(tape.files[3], str(out))
    assert out.read_bytes() == path.read_bytes()
