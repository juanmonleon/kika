"""Cutting sections out of a tape has to leave a tape.

:func:`~kika.endf.writers.section_ops.remove_sections` and
:func:`~kika.endf.writers.mf34_writer.remove_mf34_from_file` both delete data
lines, and both used to leave the *bookkeeping* records of what they deleted
behind: the SEND that closes a removed MT, and the FEND that closes an MF with
nothing left in it. The result parses far enough to look fine — kika's own
reader skips what it does not recognise — and is not valid ENDF: two FENDs in a
row say the previous file ended twice.

The invariant these tests pin is structural, not textual: **one SEND per
surviving MT section, one FEND per surviving MF block**, with the TPID, MEND and
TEND records — which wear MF=0/MT=0 in the same columns as a FEND — untouched.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence, Tuple

import pytest

from kika.endf.utils import (
    format_endf_data_line,
    format_endf_fend_record,
    format_endf_mend_record,
    format_endf_send_record,
    format_endf_tend_record,
    parse_endf_id,
)
from kika.endf.parsers.parse_mf1 import parse_mt451
from kika.endf.parsers.parse_mf3 import parse_mf3_mt
from kika.endf.writers import (
    combine_sections,
    remove_mf34_from_file,
    remove_sections,
    tape_sections,
)
from kika.endf.writers.section_ops import _cut

DATA = Path(__file__).resolve().parent / "data"
STRUCTURAL = DATA / "micro_fe56_structural.endf"

MAT = 2631


# --------------------------------------------------------------------------
# A tape small enough to read by eye
# --------------------------------------------------------------------------

def _data_line(mf: int, mt: int, seq: int) -> str:
    return format_endf_data_line([0.0, 0.0, 0, 0, 0, 0], MAT, mf, mt, seq) + "\n"


def _tape(sections: Sequence[Tuple[int, Sequence[int]]], n_lines: int = 2) -> str:
    """A whole tape: TPID, the given (MF, [MT…]) blocks, MEND, TEND."""
    out = [format_endf_data_line([0.0, 0.0, 0, 0, 0, 0], 1, 0, 0, 0) + "\n"]
    for mf, mts in sections:
        for mt in mts:
            out += [_data_line(mf, mt, i + 1) for i in range(n_lines)]
            out.append(format_endf_send_record(MAT, mf) + "\n")
        out.append(format_endf_fend_record(MAT) + "\n")
    out.append(format_endf_mend_record() + "\n")
    out.append(format_endf_tend_record() + "\n")
    return "".join(out)


#: MF1/451 first because :func:`remove_sections` rebuilds it, and it must be
#: long enough for the directory parser to find its four CONT records.
FULL = _tape(
    [(1, [451]), (3, [1, 2, 102]), (4, [2]), (33, [1, 2]), (34, [2])],
    n_lines=8,
)


def _ids(content: str) -> List[Tuple[int, int, int]]:
    return [parse_endf_id(line) for line in content.splitlines()]


def _structure(content: str) -> List[Tuple[int, int, int]]:
    """The record sequence with runs of identical data lines collapsed."""
    out: List[Tuple[int, int, int]] = []
    for ident in _ids(content):
        if not out or out[-1] != ident:
            out.append(ident)
    return out


def assert_valid_tape(content: str) -> None:
    """One SEND per MT section, one FEND per MF block, terminators intact."""
    ids = _ids(content)
    assert ids[0][1:] == (0, 0), "a tape opens with its TPID"
    assert ids[-2] == (0, 0, 0), "MEND is the penultimate record"
    assert ids[-1] == (-1, 0, 0), "TEND closes the tape"

    open_mt = None          # the (mf, mt) whose data lines are running
    mfs_in_block: set = set()
    seen_mfs: List[int] = []
    for i, (mat, mf, mt) in enumerate(ids[1:-2], start=1):
        if mf > 0 and mt > 0:
            if open_mt is not None and open_mt != (mf, mt):
                raise AssertionError(
                    f"line {i}: MF{mf}/MT{mt} starts before MF{open_mt[0]}"
                    f"/MT{open_mt[1]} was closed by a SEND")
            open_mt = (mf, mt)
            mfs_in_block.add(mf)
        elif mf > 0 and mt == 0:
            assert open_mt is not None, f"line {i}: SEND closing nothing"
            assert open_mt[0] == mf, (
                f"line {i}: MF{mf} SEND closing an MF{open_mt[0]} section")
            open_mt = None
        else:
            assert open_mt is None, f"line {i}: FEND before the SEND of {open_mt}"
            assert mfs_in_block, f"line {i}: FEND closing an empty MF block"
            assert len(mfs_in_block) == 1, (
                f"line {i}: one FEND for several MFs {sorted(mfs_in_block)}")
            seen_mfs += sorted(mfs_in_block)
            mfs_in_block = set()
    assert not mfs_in_block, f"MF{sorted(mfs_in_block)} never got its FEND"
    assert seen_mfs == sorted(set(seen_mfs)), (
        f"MF blocks out of order or split: {seen_mfs}")


def mfs_mts(content: str) -> List[Tuple[int, int]]:
    return sorted({(mf, mt) for _, mf, mt in _ids(content) if mf > 0 and mt > 0})


# --------------------------------------------------------------------------
# The fixture itself has to be valid, or nothing below means anything
# --------------------------------------------------------------------------

def test_the_synthetic_tape_is_valid_to_begin_with():
    assert_valid_tape(FULL)
    assert mfs_mts(FULL) == [
        (1, 451), (3, 1), (3, 2), (3, 102), (4, 2), (33, 1), (33, 2), (34, 2)]


# --------------------------------------------------------------------------
# FEND: a whole MF removed takes the record that closed it
# --------------------------------------------------------------------------

def test_removing_a_whole_mf_takes_its_fend():
    out, n = remove_sections(FULL, [(34, None)])
    assert n == 1
    assert_valid_tape(out)
    assert (34, 2) not in mfs_mts(out)
    assert _ids(out).count((MAT, 0, 0)) == _ids(FULL).count((MAT, 0, 0)) - 1


def test_removing_the_last_two_mfs_takes_both_fends():
    out, n = remove_sections(FULL, [(33, None), (34, None)])
    assert n == 3  # (33,1), (33,2), (34,2)
    assert_valid_tape(out)
    assert mfs_mts(out) == [(1, 451), (3, 1), (3, 2), (3, 102), (4, 2)]


def test_removing_a_middle_mf_takes_its_fend():
    out, _ = remove_sections(FULL, [(4, None)])
    assert_valid_tape(out)
    assert mfs_mts(out) == [
        (1, 451), (3, 1), (3, 2), (3, 102), (33, 1), (33, 2), (34, 2)]


# --------------------------------------------------------------------------
# SEND: a removed MT takes the record that closed it, wherever it sat
# --------------------------------------------------------------------------

def test_removing_the_first_mt_of_an_mf_takes_its_send():
    out, n = remove_sections(FULL, [(3, 1)])
    assert n == 1
    assert_valid_tape(out)
    assert mfs_mts(out) == [
        (1, 451), (3, 2), (3, 102), (4, 2), (33, 1), (33, 2), (34, 2)]


def test_removing_a_middle_mt_takes_its_send():
    """The case the first-survivor rule got wrong: MT2 sits after MT1."""
    out, n = remove_sections(FULL, [(3, 2)])
    assert n == 1
    assert_valid_tape(out)
    assert mfs_mts(out) == [
        (1, 451), (3, 1), (3, 102), (4, 2), (33, 1), (33, 2), (34, 2)]


def test_removing_the_last_mt_of_an_mf_takes_its_send():
    out, n = remove_sections(FULL, [(3, 102)])
    assert n == 1
    assert_valid_tape(out)
    assert mfs_mts(out) == [
        (1, 451), (3, 1), (3, 2), (4, 2), (33, 1), (33, 2), (34, 2)]


def test_emptying_an_mf_one_mt_at_a_time_takes_the_fend_too():
    out, n = remove_sections(FULL, [(3, 1), (3, 2), (3, 102)])
    assert n == 3
    assert_valid_tape(out)
    assert mfs_mts(out) == [(1, 451), (4, 2), (33, 1), (33, 2), (34, 2)]


# --------------------------------------------------------------------------
# What must never go
# --------------------------------------------------------------------------

def test_tpid_mend_and_tend_are_never_cut():
    """All three wear MF=0/MT=0, and only one of them is a FEND."""
    out, _ = remove_sections(FULL, [(3, None), (4, None), (33, None), (34, None)])
    ids = _ids(out)
    assert ids[0][1:] == (0, 0) and ids[0][0] > 0   # TPID, MAT > 0 like a FEND
    assert ids[-2] == (0, 0, 0) and ids[-1] == (-1, 0, 0)
    assert_valid_tape(out)
    assert mfs_mts(out) == [(1, 451)]


def test_mf1_451_survives_a_whole_mf1_removal_with_its_send_and_fend():
    out, _ = remove_sections(FULL, [(1, None), (34, None)])
    assert_valid_tape(out)
    assert (1, 451) in mfs_mts(out)


def test_removing_nothing_changes_nothing():
    out, n = remove_sections(FULL, [(5, None), (35, 18)])
    assert n == 0
    assert out == FULL


# --------------------------------------------------------------------------
# The two removal routes are one behaviour
# --------------------------------------------------------------------------

def test_remove_mf34_from_file_agrees_with_remove_sections(tmp_path):
    """The line-slice route exists so an 800 MB tape need not be one string."""
    path = tmp_path / "tape.endf"
    path.write_text(FULL)
    assert remove_mf34_from_file(str(path), update_directory=False) is True
    sliced = path.read_text()

    filtered, _ = remove_sections(FULL, [(34, None)])
    assert_valid_tape(sliced)
    assert _structure(sliced) == _structure(filtered)


def test_remove_mf34_from_file_is_a_no_op_without_mf34(tmp_path):
    before, _ = remove_sections(FULL, [(34, None)])
    path = tmp_path / "tape.endf"
    path.write_text(before)
    assert remove_mf34_from_file(str(path), update_directory=False) is False
    assert path.read_text() == before


# --------------------------------------------------------------------------
# On a real JEFF-4.0 cut, not a tape we wrote
# --------------------------------------------------------------------------

@pytest.mark.skipif(not STRUCTURAL.exists(), reason="micro-tape not committed")
def test_real_tape_loses_exactly_the_fend_of_the_mf_it_loses():
    """The committed micro-tapes predate this fix and carry stranded records
    of their own; what is asserted here is the *delta*, which is exact."""
    content = STRUCTURAL.read_text()
    out, n = remove_sections(content, [(34, None)])
    assert n >= 1
    assert not [1 for _, mf, _ in _ids(out) if mf == 34]
    assert (_ids(content).count((MAT, 0, 0))
            - _ids(out).count((MAT, 0, 0))) == 1


# --------------------------------------------------------------------------
# A tape with sections of two evaluations
# --------------------------------------------------------------------------

def _read(path: Path) -> str:
    return path.read_bytes().decode("cp1252", "surrogateescape")


def _keys(content: str):
    return {(s.mf, s.mt) for s in tape_sections(content)[1]}


def _edited(content: str, mf: int, mt: int) -> str:
    """*content* with the first record of a section changed."""
    lines = content.splitlines(keepends=True)
    at = next(i for i, line in enumerate(lines) if parse_endf_id(line)[1:] == (mf, mt))
    lines[at] = " 9.990000+2" + lines[at][11:]
    return "".join(lines)


def _mf1(content: str):
    return parse_mt451([line for line in content.splitlines()
                        if len(line) >= 70 and parse_endf_id(line)[1:] == (1, 451)])


@pytest.mark.parametrize("path", sorted(DATA.glob("*.endf")), ids=lambda p: p.stem)
def test_cutting_a_tape_loses_nothing(path):
    content = _read(path).replace("\r\n", "\n")
    try:
        tape = _cut(content)
    except ValueError as error:
        assert "several materials" in str(error)
        return
    lines = list(tape.head)
    previous = None
    for (mf, _), section in tape.sections.items():
        if previous not in (None, mf) and previous in tape.fends:
            lines.append(tape.fends[previous])
        lines += section.lines + ([section.send] if section.send else [])
        previous = mf
    lines += ([tape.fends[previous]] if previous in tape.fends else []) + tape.tail
    # These cut-down tapes have SEND and FEND records that close nothing.
    kept, previous = [], (0, 0, 0)
    for line in content.splitlines(keepends=True):
        ident = parse_endf_id(line) if len(line) > 75 else (None, None, None)
        closes_nothing = ident[2] == 0 and previous[2] == 0
        stray = closes_nothing and (bool(ident[1]) or (ident[0] == tape.mat and previous[1] == 0))
        if not stray:
            kept.append(line)
        previous = ident
    assert "".join(lines) == "".join(kept)


@pytest.mark.parametrize("mf", [3, 4, 33, 34])
def test_a_whole_mf_taken_back_gives_the_tape_it_was_cut_from(mf):
    """The last MF has nothing after it but MEND, and the others a higher MF."""
    base, _ = remove_sections(FULL, [(mf, None)])
    take = [key for key in _keys(FULL) if key[0] == mf]
    out = combine_sections(base, FULL, take)
    assert_valid_tape(out.content)
    assert _keys(out.content) == _keys(FULL)
    assert out.added == sorted(take) and not out.replaced


def test_sections_are_replaced_added_and_left_out_at_once():
    base, _ = remove_sections(FULL, [(4, None)])
    donor = _edited(FULL, 33, 2)
    out = combine_sections(base, donor, take=[(4, 2), (33, 2)], leave_out=[(34, 2)])
    assert (out.added, out.replaced, out.removed) == ([(4, 2)], [(33, 2)], [(34, 2)])
    assert_valid_tape(out.content)
    assert {(int(mf), int(mt)) for mf, mt, *_ in _mf1(out.content)._directory} <= _keys(out.content)
    assert (4, 2) in {(int(mf), int(mt)) for mf, mt, *_ in _mf1(out.content)._directory}


def test_taking_what_is_already_there_changes_nothing():
    assert combine_sections(FULL, FULL, take=[(3, 2), (4, 2)]).content == FULL


def test_line_ends_and_record_width_are_those_of_the_base():
    narrow = "".join(line[:75] + "\n" for line in FULL.splitlines())
    windows = combine_sections(FULL.replace("\n", "\r\n"), _edited(FULL, 4, 2), [(4, 2)]).content
    assert windows.count("\n") == windows.count("\r\n")
    assert {len(line) for line in combine_sections(
        narrow, _edited(FULL, 4, 2), [(4, 2)]).content.splitlines()} == {75}
    assert max(len(line) for line in combine_sections(
        FULL, _edited(narrow, 4, 2), [(4, 2)]).content.splitlines()) == 80


def test_the_resonance_flag_follows_mf2():
    base = _read(DATA / "micro_fe56_structural.endf").replace("\r\n", "\n")
    donor = _edited(base, 2, 151).split("\n")
    at = next(i for i, line in enumerate(donor) if parse_endf_id(line)[1:] == (1, 451))
    donor[at] = donor[at][:22] + f"{2:11d}" + donor[at][33:]
    out = combine_sections(base, "\n".join(donor), [(2, 151)])
    first = next(line for line in out.content.split("\n") if parse_endf_id(line)[1:] == (1, 451))
    assert int(first[22:33]) == 2


def test_it_refuses_what_it_cannot_combine():
    other = "\n".join(line[:66] + line[66:70].replace("2631", "2625") + line[70:]
                      for line in FULL.split("\n"))
    with pytest.raises(ValueError, match="different materials"):
        combine_sections(FULL, other, [(4, 2)])
    with pytest.raises(ValueError, match="MF5/MT18"):
        combine_sections(FULL, FULL, [(5, 18)])


def _kinds(out):
    return [note.kind for note in out.notes]


def test_it_says_what_the_sections_no_longer_agree_on():
    # MF34/MT2 was about the MF4/MT2 that goes, and so was the elastic.
    assert _kinds(combine_sections(FULL, leave_out=[(4, 2)])) == ["missing", "distribution"]
    # the total still counts the capture, and MF33 does not describe it
    assert _kinds(combine_sections(FULL, leave_out=[(3, 102)])) == ["sum"]
    assert _kinds(combine_sections(FULL, leave_out=[(33, 1)])) == []
    photons = _tape([(1, [451]), (3, [51]), (12, [51]), (14, [51])], n_lines=8)
    assert _kinds(combine_sections(photons, leave_out=[(14, 51)])) == ["distribution"]
    assert _kinds(combine_sections(photons, leave_out=[(12, 51)])) == ["missing"]
    # what the base already lacked is not news
    lacking, _ = remove_sections(FULL, [(4, 2)])
    assert _kinds(combine_sections(lacking, leave_out=[(33, 1)])) == []


def test_resonances_and_their_background_from_different_files_are_told():
    base = _read(DATA / "micro_fe56_structural.endf")
    donor = _edited(_edited(base, 2, 151), 3, 2)
    assert "resonances" in _kinds(combine_sections(base, donor, [(3, 2)]))
    assert "resonances" in _kinds(combine_sections(base, donor, [(2, 151)]))
    assert "resonances" not in _kinds(combine_sections(base, donor, [(2, 151), (3, 2)]))


def _elastic_lines(content: str):
    return [line for line in content.splitlines()
            if len(line.rstrip()) >= 70 and parse_endf_id(line)[1:] == (3, 2)]


def _source_with_doubled_elastic() -> str:
    """The structural tape with its MF3/MT2 values doubled.

    Built rather than committed because the other micro-tape's MF3/MT2 is a
    one-line stub, and a transfer needs a real section on the source side to say
    anything about the total.
    """
    content = _read(STRUCTURAL).replace("\r\n", "\n")
    lines = content.split("\n")
    positions = [
        i for i, line in enumerate(lines)
        if len(line.rstrip()) >= 70 and parse_endf_id(line)[1:] == (3, 2)
    ]
    section = parse_mf3_mt([lines[i] for i in positions], 2)
    section._cross_sections = [value * 2 for value in section.cross_sections]
    rebuilt = str(section).split("\n")[:-1]  # HEAD + TAB1; the SEND stays put
    return "\n".join(lines[:positions[0]] + rebuilt + lines[positions[-1] + 1:])


def test_moving_an_mf3_partial_reports_on_the_summation_cross_sections():
    """MT1 is the sum of MT2 and the non-elastic partials, so moving MT2 is a
    statement about MT1 whether or not the user thought of it that way."""
    dest = _read(STRUCTURAL)
    out = combine_sections(dest, _source_with_doubled_elastic(), [(3, 2)])

    assert [u.mt for u in out.redundant] == [1]
    # the transfer itself landed, whatever was decided about the total
    assert _elastic_lines(out.content) != _elastic_lines(dest)


def test_a_cut_down_tape_has_its_total_reported_not_rebuilt():
    """This tape keeps MT1, MT2 and MT102 out of a full Fe-56.

    Summing what survived would put a fragment of the total in place of the
    total, so the baseline gate has to refuse and say so.
    """
    dest = _read(STRUCTURAL)
    out = combine_sections(dest, _source_with_doubled_elastic(), [(3, 2)])
    total = next(u for u in out.redundant if u.mt == 1)

    assert total.status == "skipped"
    assert total.baseline_deviation > 0.5
    assert "before the edit" in total.reason
    # and MT1 is byte-identical to what it was
    def mt1(text):
        return [line for line in text.replace("\r\n", "\n").split("\n")
                if len(line.rstrip()) >= 70 and parse_endf_id(line)[1:] == (3, 1)]
    assert mt1(out.content) == mt1(dest)


def test_a_tape_whose_total_did_add_up_has_it_rebuilt():
    """The other half of the gate: same tape, same edit, opposite verdict.

    The destination is first made sum-consistent, which is what
    recompute_redundant_mf3 does when given no baseline to compare against.
    Using it to build the fixture is not circular -- what is asserted here is
    that the *transfer path* rebuilds and reports, which is what combine_sections wires.
    """
    from kika.endf.writers import recompute_redundant_mf3

    dest, _ = recompute_redundant_mf3(_read(STRUCTURAL), changed_mts=None)
    out = combine_sections(dest, _source_with_doubled_elastic(), [(3, 2)])
    total = next(u for u in out.redundant if u.mt == 1)

    assert total.status == "updated"
    assert total.components == (2, 102)
    assert total.baseline_deviation < 0.001
    # doubling the elastic moves the total by a lot, and it did move
    assert total.max_rel_change > 0.1
    assert out.content != dest


def test_a_transfer_that_touches_no_mf3_reports_nothing():
    source, dest = _read(DATA / "micro_fe56_cov.endf"), _read(STRUCTURAL)
    assert combine_sections(dest, source, [(34, 2)]).redundant == []
