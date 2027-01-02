"""
ENDF section operations: list the sections of a tape, remove some, or make a
tape with sections of two.
"""
import hashlib
import io
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

from ..utils import (
    format_endf_send_record,
    parse_endf_id,
    record_width,
)
from .redundant import RedundantUpdate, recompute_redundant_mf3, resolve_sum_components
from .update_directory import rebuild_mf1_directory_lines
from ...utils import get_endf_logger

logger = get_endf_logger(__name__)


def remove_sections(
    content: str,
    sections: List[Tuple[int, Optional[int]]],
) -> Tuple[str, int]:
    """Remove MF/MT sections from ENDF content, bookkeeping included.

    The SEND record of a removed MT and the FEND record of an MF left with
    nothing go with it, and MF1/451's directory is rebuilt from what actually
    survived, so the result is a tape a parser can read rather than a tape with
    the right data in it.

    Parameters
    ----------
    content : str
        Raw ENDF file content.
    sections : list of (MF, MT) tuples
        Sections to remove. MT=None means remove entire MF.

    Returns
    -------
    (modified_content, sections_removed_count)
    """
    # Normalize line endings
    content = content.replace('\r\n', '\n').replace('\r', '\n')

    # Build set of specific (mf, mt) pairs to remove
    remove_specific: set = set()  # (mf, mt) pairs
    remove_whole_mf: set = set()  # mf values where MT=None

    for mf, mt in sections:
        if mt is None:
            remove_whole_mf.add(mf)
        else:
            remove_specific.add((mf, mt))

    # Protect MF1/MT451
    remove_specific.discard((1, 451))

    lines = content.splitlines(keepends=True)

    kept_lines = []
    sections_removed = set()

    # A SEND record closes the MT section immediately before it and a FEND the
    # MF block immediately before it, so both are decided **locally**: they go
    # when nothing was kept out of what they close. Deciding a SEND against the
    # first survivor anywhere in its MF instead left one behind for every MT
    # removed after the first survivor, and FEND records were never considered
    # at all, so a fully removed MF left its FEND stranded next to the previous
    # one. Neither tape is valid ENDF.
    kept_since_send = False   # a data line survived since the last SEND/FEND
    kept_since_fend = False   # ... since the last FEND
    saw_data_since_fend = False  # ... and whether there was any to survive

    for line in lines:
        if len(line.rstrip('\n')) < 75:
            kept_lines.append(line)
            continue

        mat, mf, mt = parse_endf_id(line)
        if mf is None or mt is None:
            kept_lines.append(line)
            continue

        if mf > 0 and mt > 0:
            # Data line. MF1/451 is protected: the directory is rebuilt below,
            # never cut, even when the whole of MF1 was named for removal.
            saw_data_since_fend = True
            if (mf, mt) != (1, 451) and (
                mf in remove_whole_mf or (mf, mt) in remove_specific
            ):
                sections_removed.add((mf, mt))
                continue
            kept_since_send = True
            kept_since_fend = True
            kept_lines.append(line)
            continue

        if mf > 0 and mt == 0:
            # SEND
            if kept_since_send:
                kept_lines.append(line)
            kept_since_send = False
            continue

        if mf == 0 and mt == 0:
            # FEND (MAT > 0) closes an MF block. MEND (MAT 0) and TEND (MAT -1)
            # close the material and the tape, and the TPID that opens a tape
            # wears the same id columns with no block behind it at all — which
            # is what ``saw_data_since_fend`` tells apart from an empty block.
            drop = (
                mat is not None and mat > 0
                and saw_data_since_fend and not kept_since_fend
            )
            if not drop:
                kept_lines.append(line)
            kept_since_send = False
            kept_since_fend = False
            saw_data_since_fend = False
            continue

        kept_lines.append(line)

    if not sections_removed:
        return content, 0

    modified_content = "".join(kept_lines)

    try:
        rebuilt = rebuild_mf1_directory_lines(io.StringIO(modified_content, newline="").readlines())
        if rebuilt is not None:
            modified_content = "".join(rebuilt)
    except Exception as e:
        logger.warning(f"Directory update after removal failed (non-fatal): {e}")

    return modified_content, len(sections_removed)


# ---------------------------------------------------------------------------
# A tape with sections of two evaluations
# ---------------------------------------------------------------------------

SectionId = Tuple[int, int]

_HEADER: SectionId = (1, 451)

#: What each MF is given about: the same MT has to be in one of these.
_NEEDS: Dict[int, Tuple[int, ...]] = {
    4: (3,), 5: (3,), 6: (3,), 12: (3,), 14: (12, 13), 15: (12, 13),
    31: (1,), 32: (2,), 33: (3,), 34: (4, 6), 35: (5, 6),
}

#: The cross sections that MF2 adds to where there are resolved resonances.
_RESONANT_MTS = (1, 2, 18, 102)


@dataclass
class TapeSection:
    """One MF/MT section of a tape."""

    mf: int
    mt: int
    line_count: int
    #: Of columns 1-66, so neither the MAT nor the sequence numbers count.
    digest: str


@dataclass
class SectionNote:
    """Something the sections of a combined tape no longer agree on."""

    #: ``'missing'``, ``'distribution'``, ``'resonances'``, ``'nubar'``,
    #: ``'sum'`` or ``'mf2'``.
    kind: str
    sections: Tuple[SectionId, ...]
    text: str


@dataclass
class CombinedTape:
    """What :func:`combine_sections` made."""

    content: str
    added: List[SectionId] = field(default_factory=list)
    replaced: List[SectionId] = field(default_factory=list)
    removed: List[SectionId] = field(default_factory=list)
    #: The summation cross sections of MF3 that the change reached.
    redundant: List[RedundantUpdate] = field(default_factory=list)
    notes: List[SectionNote] = field(default_factory=list)


@dataclass
class _Section:
    lines: List[str]
    send: Optional[str] = None
    _digest: Optional[str] = None

    @property
    def digest(self) -> str:
        if self._digest is None:
            text = "\n".join(line.rstrip("\n")[:66].rstrip() for line in self.lines)
            self._digest = hashlib.sha1(text.encode("utf-8", "surrogateescape")).hexdigest()
        return self._digest


@dataclass
class _Tape:
    """A tape of one material, cut where its SEND and FEND records are."""

    mat: Optional[int]
    head: List[str]
    sections: Dict[SectionId, _Section]
    fends: Dict[int, str]
    tail: List[str]


def _normalized(content: str) -> str:
    return content.replace("\r\n", "\n").replace("\r", "\n")


def _cut(content: str) -> _Tape:
    """*content* (LF line ends) in sections.

    Joining them gives it back, but for the SEND and FEND records that close
    nothing, which a tape cut by hand may have and ENDF-6 does not allow.
    """
    tape = _Tape(None, [], {}, {}, [])
    block = 0  # the MF whose FEND has not come yet
    current: Optional[_Section] = None
    for line in content.splitlines(keepends=True):
        mat, mf, mt = (None, None, None) if len(line.rstrip("\n")) < 75 else parse_endf_id(line)
        if mf and mt and mat is not None and mat > 0:
            if tape.mat is None:
                tape.mat = mat
            elif mat != tape.mat:
                raise ValueError(f"the tape holds several materials (MAT {tape.mat} and {mat})")
            if (mf, mt) not in tape.sections:
                tape.sections[(mf, mt)] = _Section([])
            current = tape.sections[(mf, mt)]
            current.lines.append(line)
            block = mf
        elif tape.mat is None:
            tape.head.append(line)
        elif current is not None and mf == block and mt == 0 and current.send is None:
            current.send = line
        elif block and mf == 0 and mt == 0 and mat == tape.mat:
            tape.fends[block] = line
            block, current = 0, None
        elif (mf and mt == 0) or (mf == 0 and mt == 0 and mat == tape.mat):
            continue
        elif current is not None and current.send is None and mf is None and line.strip():
            current.lines.append(line)
        else:
            tape.tail.append(line)
    return tape


def tape_sections(content: str) -> Tuple[Optional[int], List[TapeSection]]:
    """The MAT of a tape and its sections, read from the lines themselves.

    Two sections with the same ``digest`` hold the same records, so two
    evaluations of a material can be compared without parsing either.
    """
    tape = _cut(_normalized(content))
    return tape.mat, [
        TapeSection(mf, mt, len(section.lines), section.digest)
        for (mf, mt), section in sorted(tape.sections.items())
    ]


def _conformed(section: _Section, mf: int, mat: int, width: int, ends: bool) -> _Section:
    """A section of another tape, with the record width and the SEND of this one."""
    same_width = record_width(section.lines) == width
    lines = []
    for number, line in enumerate(section.lines, 1):
        text = line.rstrip("\n")
        if not same_width and len(text) >= 75:
            text = text[:75] + (f"{number % 100000:5d}" if width == 80 else "")
        lines.append(text + "\n")
    send = None
    if ends:
        send = section.send if section.send and same_width else (
            format_endf_send_record(mat, mf)[:width] + "\n")
    return _Section(lines, send, section.digest)


def _lrp(section: Optional[_Section]) -> str:
    """Columns 23-33 of the header: whether MF2 holds resonance parameters."""
    return section.lines[0][22:33] if section and section.lines else ""


def _ordered(sections: Iterable[SectionId]) -> Tuple[SectionId, ...]:
    return tuple(sorted(sections))


def _orphans(keys: Set[SectionId]) -> Set[SectionId]:
    """Sections about a reaction that the tape does not have."""
    out = set()
    for mf, mt in keys:
        if mf not in _NEEDS or 850 < mt < 871 or 450 < mt < 461:
            continue
        if not any((other, mt) in keys for other in _NEEDS[mf]):
            out.add((mf, mt))
    return out


def _mts(sections: Iterable[SectionId]) -> str:
    mts = sorted({mt for _, mt in sections})
    shown = ", ".join(f"MT{mt}" for mt in mts[:4])
    return f"{shown} and {len(mts) - 4} more" if len(mts) > 4 else shown


def _notes(base: _Tape, donor: Optional[_Tape], result: Dict[SectionId, _Section],
           taken: Set[SectionId], removed: Set[SectionId]) -> List[SectionNote]:
    """What the change left at odds, and neither evaluation had that way."""
    notes: List[SectionNote] = []
    keys = set(result)
    donor_keys = set(donor.sections) if donor else set()

    def moved(key: SectionId) -> bool:
        """Taken from the donor, where the base said something else."""
        return key in taken and (
            key not in base.sections or base.sections[key].digest != result[key].digest)

    if (2, 151) in removed:
        notes.append(SectionNote(
            "mf2", ((2, 151),), "MF2 is left out, and every neutron evaluation needs it."))

    known = _orphans(set(base.sections)) | (_orphans(donor_keys) if donor else set())
    by_mf: Dict[int, List[SectionId]] = {}
    for key in _orphans(keys) - known:
        by_mf.setdefault(key[0], []).append(key)
    for mf, orphans in sorted(by_mf.items()):
        needs = " or ".join(f"MF{other}" for other in _NEEDS[mf])
        notes.append(SectionNote(
            "missing", _ordered(orphans),
            f"MF{mf} describes {_mts(orphans)}, which {'has' if len(orphans) == 1 else 'have'} no {needs}."))

    def distributed(key_set: Set[SectionId], mt: int) -> bool:
        return (4, mt) in key_set or (6, mt) in key_set

    bare = [
        (3, mt) for mf, mt in keys if mf == 3 and not distributed(keys, mt)
        and distributed(donor_keys if (3, mt) in taken else set(base.sections), mt)
    ]
    if bare:
        notes.append(SectionNote(
            "distribution", _ordered(bare),
            f"{_mts(bare)} {'has' if len(bare) == 1 else 'have'} a cross section and no "
            "angular or energy distribution (MF4 or MF6)."))

    flat = [
        (mf, mt) for mf, mt in keys if mf in (12, 13) and (14, mt) not in keys
        and (14, mt) in (donor_keys if (mf, mt) in taken else base.sections)
    ]
    if flat:
        notes.append(SectionNote(
            "distribution", _ordered(flat),
            f"The photons of {_mts(flat)} have no angular distribution (MF14)."))

    if donor and (2, 151) in keys and any(
            _lrp(tape.sections.get(_HEADER)).strip() not in ("", "0") for tape in (base, donor)):
        backgrounds = [(3, mt) for mt in _RESONANT_MTS if (3, mt) in keys]
        changed = [key for key in backgrounds if moved(key)]
        differ = [key for key in backgrounds if key in donor_keys and key in base.sections
                  and donor.sections[key].digest != base.sections[key].digest]
        split = [key for key in differ if key not in taken] if moved((2, 151)) else (
            changed if (2, 151) not in taken and (2, 151) in donor_keys
            and (2, 151) in base.sections
            and donor.sections[(2, 151)].digest != base.sections[(2, 151)].digest else [])
        if split:
            notes.append(SectionNote(
                "resonances", ((2, 151), *_ordered(split)),
                f"The resonances (MF2) and {_mts(split)} of MF3 come from different files. "
                "In the resonance range the cross section is the sum of both."))

    nubar = [(1, mt) for mt in (452, 455, 456) if (1, mt) in keys]
    if nubar and any(moved(key) for key in nubar) and any(
            key not in taken and (key not in donor_keys
                                  or donor.sections[key].digest != result[key].digest)
            for key in nubar):
        notes.append(SectionNote(
            "nubar", _ordered(nubar),
            "The total nu-bar (MT452) and its prompt and delayed parts come from different files."))

    for total in (1, 3, 4, 103, 104, 105, 106, 107, 18):
        if (3, total) not in keys or (3, total) not in base.sections or (3, total) in taken:
            continue
        gone = {(3, mt) for mt in resolve_sum_components(
            total, [mt for mf, mt in base.sections if mf == 3])} & removed
        if gone:
            notes.append(SectionNote(
                "sum", ((3, total), *_ordered(gone)),
                f"MT{total} still counts {_mts(gone)}, now left out of MF3."))
    return notes


def combine_sections(
    base: str,
    donor: Optional[str] = None,
    take: Iterable[SectionId] = (),
    leave_out: Iterable[SectionId] = (),
) -> CombinedTape:
    """A tape with the sections of *base*, some of them taken from *donor*.

    The sections named in *take* replace those of *base*, or are added where it
    has none, and those in *leave_out* are removed. SEND and FEND records follow
    the sections, the directory of MF1/451 is rebuilt, and its LRP flag goes
    with MF2. The summation cross sections of MF3 are summed again where a
    partial was taken (:func:`~kika.endf.writers.redundant.recompute_redundant_mf3`).

    The rest of MF1/451 is always that of *base*.

    Parameters
    ----------
    base, donor : str
        The tapes, of one material and the same MAT.
    take, leave_out : iterable of (MF, MT)
        Sections of *donor* to use, and of *base* to drop.

    Returns
    -------
    CombinedTape
        With the line ends of *base*. Where nothing changes, *base* itself.

    Raises
    ------
    ValueError
        If the materials differ, a tape holds several, or *donor* lacks a
        section of *take*.
    """
    terminator = "\r\n" if "\r\n" in base[:400] else "\n"
    original = _normalized(base)
    tape = _cut(original)
    other = _cut(_normalized(donor)) if donor is not None else None
    taken = {key for key in take if key != _HEADER}
    dropped = {key for key in leave_out if key != _HEADER and key in tape.sections} - taken

    if other and tape.mat != other.mat:
        raise ValueError(f"different materials (MAT {tape.mat} and MAT {other.mat})")
    absent = taken - set(other.sections if other else ())
    if absent:
        raise ValueError("not in the file to take from: " + ", ".join(
            f"MF{mf}/MT{mt}" for mf, mt in sorted(absent)))

    # A section that is the same in both is not a change.
    taken = {key for key in taken if key not in tape.sections
             or other.sections[key].digest != tape.sections[key].digest}
    if not taken and not dropped:
        return CombinedTape(base)

    width = record_width([line for s in tape.sections.values() for line in s.lines])
    ends = any(section.send for section in tape.sections.values())
    fend = next(iter(tape.fends.values()), None)

    result = {key: section for key, section in tape.sections.items() if key not in dropped}
    for key in taken:
        result[key] = _conformed(other.sections[key], key[0], tape.mat, width, ends)

    if (2, 151) in taken and _HEADER in result and _HEADER in other.sections:
        flag = _lrp(other.sections[_HEADER])
        first, *rest = result[_HEADER].lines
        if flag.strip() and flag != first[22:33]:
            result[_HEADER] = _Section([first[:22] + flag + first[33:], *rest],
                                       result[_HEADER].send)

    lines = list(tape.head)
    keys = sorted(result)
    for position, key in enumerate(keys):
        lines += result[key].lines
        if result[key].send:
            lines.append(result[key].send)
        mf = key[0]
        if position + 1 == len(keys) or keys[position + 1][0] != mf:
            if mf in tape.fends:
                lines.append(tape.fends[mf])
            elif fend is not None:
                lines.append(fend)
    lines += tape.tail
    content = "".join(lines)

    out = CombinedTape(
        content,
        added=sorted(key for key in taken if key not in tape.sections),
        replaced=sorted(key for key in taken if key in tape.sections),
        removed=sorted(dropped),
    )
    moved_mf3 = sorted(mt for mf, mt in taken if mf == 3)
    if moved_mf3:
        out.content, out.redundant = recompute_redundant_mf3(
            out.content, changed_mts=moved_mf3, protected_mts=moved_mf3,
            baseline_content=original)
    rebuilt = rebuild_mf1_directory_lines(
        out.content.splitlines(keepends=True), added_sections=set(out.added) or None)
    if rebuilt is not None:
        out.content = "".join(rebuilt)
    out.notes = _notes(tape, other, result, taken, dropped)
    if terminator != "\n":
        out.content = out.content.replace("\n", terminator)
    return out
