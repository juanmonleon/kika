"""The group averages of a processing run and their covariance, as files: a table of averages and a COVERX, COVFIL or BOXER matrix."""
from __future__ import annotations

import csv
import tempfile
import time
import warnings
from pathlib import Path
from typing import List, NamedTuple, Optional

import numpy as np

from ..cov.cross_section_covariance import CrossSectionCovariance
from ..processing.covariances import NU, IntervalState
from ..processing.groups import checked_structure
from ..processing.groups.integrals import checked_weight
from .resonance_covariance import RELIABLE

__all__ = ["matrix_of_contribution", "write_multigroup"]

#: Largest size of the matrices of one temperature, in bytes.
LARGEST = 4.0e9
#: Each format of the matrix: the ending of its file and what it keeps of a number. COVERX has single
#: precision, BOXER eight digits, and COVFIL six or seven, for an ENDF field of eleven characters.
FORMATS = {"coverx": (".coverx", 1.0e-6), "covfil": (".gendf", 1.0e-5), "boxer": (".boxer", 1.0e-7)}


class Gap(NamedTuple):
    """One row of the file that goes with the matrices: what is not given in them, or not to be used."""

    reaction: str = ""
    other: str = ""
    low: object = ""
    high: object = ""
    in_the_file: str = ""
    state: str = ""
    reason: str = ""


_NU_NAME = {452: "nu total", 455: "nu delayed", 456: "nu prompt"}


def matrix_of_contribution(found, zaid: int):
    """The covariances of a set of groups as one :class:`~kika.cov.CrossSectionCovariance`, and what it could not take.

    A matrix file has no way to say that a covariance is not known. Where the evaluation gives none it
    has a zero here, and the second value says where; a reaction with none at all is left out.

    Parameters
    ----------
    found : ~kika.processing.covariances.IntervalContribution
        The covariances on some groups, those of Files 32 and 33 added or not.
    zaid : int
        The nuclide the blocks are filed under.

    Returns
    -------
    tuple of (CrossSectionCovariance, list of str)
        Relative covariances, with the group averages as cross sections; and what is not in them.

    Raises
    ------
    ValueError
        If the matrices would take more than 4 GB.
    """
    return _matrix_and_gaps(found, zaid)[:2]


def _matrix_and_gaps(found, zaid: int):
    """What :func:`matrix_of_contribution` gives, and a :class:`Gap` for each part of it that is not given."""
    edges, size = np.asarray(found.edges, dtype=float), len(found.edges) - 1
    out = CrossSectionCovariance(num_groups=size, energy_grid=[float(e) for e in edges], energy_unit="eV",
                                 metadata={"temperature": found.temperature})
    given, missing, absent, gaps = {}, {}, [], []
    for q in found.quantities:
        if not isinstance(q, int):
            continue
        average = found.average(q)
        has = (found.state(q) == IntervalState.GIVEN) & np.isfinite(average)
        if not np.any(has & (average != 0)):
            absent.append(q)
            gaps.append(Gap(f"MT{q}", "", edges[0], edges[-1], "left out", "not given", "no covariance in any group"))
            continue
        given[q] = has, np.where(np.isfinite(average), average, 0.0)
        where = _ranges(edges, ~has & (average != 0))
        if where:
            missing.setdefault(where, []).append(q)
            gaps += _group_gaps(found, q, ~has & (average != 0))
    apart, joined, taken = 0, False, 0.0
    names = list(given)
    for i, p in enumerate(names):
        out.cross_sections[(zaid, p)] = given[p][1]
        for q in names[i:]:
            block, unknown = _relative(found, p, q, given)
            apart += unknown
            joined |= unknown and bool(block.any())
            if unknown:
                gaps.append(Gap(f"MT{p}", f"MT{q}", edges[0], edges[-1], "the part of File 32" if block.any() else "zero",
                                "not given", "File 33 does not state the covariance between the two"))
            if p != q and not block.any():
                continue
            taken += block.nbytes
            if taken > LARGEST:
                raise ValueError(f"the covariances of {len(names)} reactions in {size} groups take more than "
                                 f"{LARGEST / 1e9:g} GB: ask for a structure with fewer groups")
            out.add_matrix(zaid, p, zaid, q, block, is_relative=True)
    left = []
    if absent:
        left.append(f"{_mts(absent)}: no covariance in any group")
    left += [f"the covariance of {_mts(mts)} {where}: not given by the evaluation, zero in the file" for where, mts in missing.items()]
    if apart:
        left.append(f"the covariance between {apart} pair{'s' if apart > 1 else ''} of reactions, not stated by File 33: "
                    + ("in the file it is what the resonance parameters give" if joined else "zero in the file"))
    return out, left, gaps


def _group_gaps(found, q, where):
    """The energies of one reaction that are zero in the file because the evaluation does not give the covariance."""
    average, state = found.average(q), found.state(q)
    for reason, groups in (("the evaluation does not have the reaction over all of each group", np.isnan(average)),
                           ("the evaluation gives it for only a part of each group", state == IntervalState.PARTIAL),
                           ("the evaluation gives no covariance", np.ones(where.size, dtype=bool))):
        yield from (Gap(f"MT{q}", "", low, high, "zero", "not given", reason) for low, high in _runs(found.edges, where & groups))
        where = where & ~groups


def _relative(found, p, q, given):
    """The relative covariance of a pair with zeros where there is none, and whether some of it is unknown between known variances.

    Where File 33 states nothing between the two, what the resonance parameters give stays: leaving it out would
    give the two variances of File 32 without the covariance that goes with them.
    """
    (has_p, by_p), (has_q, by_q) = given[p], given[q]
    absolute = found.covariance(p, None if p == q else q)
    scale = np.outer(by_p, by_q)
    known = np.outer(has_p, has_q) & (scale != 0)
    unknown = p != q and bool(np.any(known & ~np.isfinite(absolute)))
    if unknown and hasattr(found, "resonance_part"):
        absolute = np.where(np.isfinite(absolute), absolute, found.resonance_part(p, q))
    out = np.divide(absolute, scale, out=np.zeros_like(absolute), where=known & np.isfinite(absolute))
    return out, unknown


def _runs(edges, where) -> list:
    """The bounds of each run of neighbouring groups."""
    ends = np.flatnonzero(np.diff(np.r_[False, where, False].astype(int)))
    return [(edges[a], edges[b]) for a, b in zip(ends[::2], ends[1::2])]


def _ranges(edges, where) -> str:
    """The energies of some groups, neighbours joined: ``"from 1 to 10 and from 100 to 1000 eV"``."""
    pairs = _runs(edges, where)
    if len(pairs) > 4:
        return f"in {int(np.sum(where))} of its groups, between {pairs[0][0]:g} and {pairs[-1][1]:g} eV"
    return " and ".join(f"from {a:g} to {b:g}" for a, b in pairs) + " eV" if pairs else ""


def _mts(mts) -> str:
    return ", ".join(f"MT{mt}" for mt in mts)


def checked_formats(formats) -> tuple:
    """The formats asked for, one or several, each once."""
    asked = (formats,) if isinstance(formats, str) else tuple(dict.fromkeys(formats))
    unknown = [f for f in asked if f not in FORMATS]
    if unknown or not asked:
        raise ValueError(f"the formats of a covariance matrix are {', '.join(FORMATS)}, not {unknown or 'none'}")
    return asked


def write_multigroup(run, directory, structure, weight, *, temperatures=None, name: Optional[str] = None,
                     formats=("coverx",), progress=None) -> List[Path]:
    """What :meth:`~kika.endf.EndfProcessing.write_multigroup` does."""
    from ..hdf5.processing import metastableIndex
    from .process import ProcessingOutputError

    t0, directory = time.perf_counter(), Path(directory)
    edges, label = checked_structure(structure), structure if isinstance(structure, str) else "own structure"
    checked_weight(weight)
    formats = checked_formats(formats)
    temps = list(run.temperatures) or [0.0] if temperatures is None else [run._temperature(T) for T in temperatures]
    for T in temps:
        run.cross_sections(T)
    suite = run.reconstruction.suite
    target = suite.PoPs[suite.target]
    zaid = 1 if suite.target == "n" else 1_000_000 * metastableIndex(suite) + 1000 * int(target.Z) + int(target.A)
    name = name or str(suite.target)
    evaluation = run.reconstruction.evaluation or {}
    paths, omitted, notes, reactions = [], [], [], {}
    if progress:
        progress("write", None)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="kika-multigroup-", dir=directory) as scratch:
            made = []
            for i, T in enumerate(temps):
                found = run.cross_section_covariance(T).groups(edges, weight)
                stem = f"{name}_{T:g}K"
                table = Path(scratch) / f"{stem}_averages.csv"
                _write_averages(table, run, found, T, label, weight)
                made.append(table)
                matrix, left, gaps = _matrix_and_gaps(found, zaid)
                if matrix.num_matrices:
                    if evaluation.get("mat"):
                        matrix.metadata["mat"] = {zaid: int(evaluation["mat"])}
                    matrix.metadata["awr"] = float(evaluation.get("awr") or 0.0)
                    for kind in formats:
                        made.append(_write_checked(matrix, Path(scratch) / f"{stem}{FORMATS[kind][0]}", kind, f"{name} {T:g}K kika"))
                    gaps += _without_covariance(run, found, T) + _faults(found, sorted({*matrix.reaction_rows}))
                    beside = Path(scratch) / f"{stem}_covariance_gaps.csv"
                    _write_gaps(beside, gaps, f"{suite.target}, {T:g} K, {label}, weight {weight.name}")
                    made.append(beside)
                else:
                    left.append(f"a covariance file at {T:g} K: the evaluation gives no covariance of a cross section")
                reactions[T] = sorted({*matrix.reaction_rows, *matrix.reaction_cols})
                omitted += [line for line in left if line not in omitted]
                notes += [line for line in _warnings(found, reactions[T]) if line not in notes]
                if progress:
                    progress("write", (i + 1) / len(temps))
            for path in made:
                paths.append(path.replace(directory / path.name))
    except Exception as error:
        failure = error if isinstance(error, ProcessingOutputError) else ProcessingOutputError(
            "multigroup-failed", f"{type(error).__name__}: {error}")
        run._written("multigroup", t0, directory, failure, temperatures=temps)
        raise failure from error
    count = len(reactions[temps[0]])
    run._written("multigroup", t0, directory, summary=f"group averages in {edges.size - 1} groups ({label}, {weight.name})"
                 + (f" and the covariance of {count} reaction{'s' if count > 1 else ''}" if count else ", no covariance to write"),
                 temperatures=temps, groups=int(edges.size - 1), structure=label, weight=weight.name, matrix_formats=list(formats),
                 reactions={f"{T:g}": mts for T, mts in reactions.items()}, omitted=omitted, notes=notes)
    return paths


def _warnings(found, mts) -> list:
    """What a user has to know of the matrices that are given."""
    out = [f"MT{mt}: {note}" for mt in mts for note in found.notes(mt)
           if "not recommended" in note or "not to be trusted" in note or "not positive semidefinite" in note]
    return out + list(getattr(found._source, "notes", ()))


def _without_covariance(run, found, T) -> list:
    """The quantities of the table of averages of which the evaluation gives no covariance at all."""
    has = [mt for mt in sorted(run.cross_sections(T)) if np.any(found.average(mt) > 0)] + [q for q in NU if np.isfinite(found.average(q)).any()]
    return [Gap(f"MT{q}", "", found.edges[0], found.edges[-1], "left out", "not given", "the evaluation gives no covariance")
            for q in has if q not in found.quantities]


def _faults(found, mts) -> list:
    """What is in the file and is not to be used, or has something a user must know."""
    out = []
    for mt in mts:
        for note in found.notes(mt):
            state = "not recommended" if "not recommended" in note else "as it is" if "not positive semidefinite" in note else None
            if state:
                out.append(Gap(f"MT{mt}", "", found.edges[0], found.edges[-1], "the value", state, note))
        if hasattr(found, "index"):
            with np.errstate(invalid="ignore"):
                poor = found.index(mt) > RELIABLE
            out += [Gap(f"MT{mt}", "", low, high, "the value", "not reliable", f"first order does not hold (an index above {RELIABLE:g})")
                    for low, high in _runs(found.edges, poor)]
    return out + [Gap(state="note", reason=line) for line in getattr(found._source, "notes", ())]


def _write_gaps(path, gaps, what) -> None:
    with open(path, "w", encoding="utf-8", newline="") as file:
        file.write(f"# {what}; what the covariance files do not give, and what is not to be used\n")
        file.write("# a row with one reaction holds for every covariance of it" + ("" if gaps else "; nothing is missing") + "\n")
        out = csv.writer(file)
        out.writerow(["reaction", "with", "from (eV)", "to (eV)", "in the file", "state", "reason"])
        for gap in gaps:
            out.writerow([repr(float(v)) if isinstance(v, float) else v for v in gap])


def _write_checked(matrix, path, kind, title) -> Path:
    """A matrix file, read back and compared with what it was made from."""
    from ..cov import parse_covmat as files

    precision = FORMATS[kind][1]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="COVERX binary uses float32")
        if kind == "coverx":
            files.write_coverx(matrix, str(path), title=title[:18])
            back = files.read_coverx(str(path))
        elif kind == "covfil":
            files.write_covfil(matrix, str(path), tape_label=title)
            back = files.read_covfil(str(path))
        else:
            files.write_boxer(matrix, str(path), hlibid="kik", hdescr=title, nvf=14)
            back = files.read_boxer(str(path))
    blocks = {(p, q): b for p, q, b in zip(back.reaction_rows, back.reaction_cols, back.matrices)}
    # read_covfil leaves out the matrices that are zero
    zero = {(p, q) for p, q, b in zip(matrix.reaction_rows, matrix.reaction_cols, matrix.matrices) if not np.any(b)}
    same = back.num_groups == matrix.num_groups and np.allclose(back.energy_grid, matrix.energy_grid, rtol=precision, atol=0) \
        and np.all(np.diff(back.energy_grid) > 0) and set(blocks) | zero == {*zip(matrix.reaction_rows, matrix.reaction_cols)}
    for p, q, b in zip(matrix.reaction_rows, matrix.reaction_cols, matrix.matrices):
        same = same and np.allclose(blocks.get((p, q), 0.0), b, rtol=precision, atol=1e-29)
    if not same:
        raise ValueError(f"{path.name} did not read back as it was written")
    return path


def _write_averages(path, run, found, T, label, weight) -> None:
    """One row per group and one column per quantity; empty where the evaluation does not reach the whole group."""
    columns = {f"MT{mt} (b)": found.average(mt) for mt in sorted(run.cross_sections(T))}
    nu = {f"MT{q} ({_NU_NAME[q]})": found.average(q) for q in NU}
    columns.update({k: v for k, v in nu.items() if np.isfinite(v).any()})
    with open(path, "w", encoding="utf-8", newline="") as file:
        file.write(f"# {run.reconstruction.suite.target}, {T:g} K, {label}, weight {weight.name}; group averages\n")
        out = csv.writer(file)
        out.writerow(["group", "from (eV)", "to (eV)", *columns])
        for g in range(found.edges.size - 1):
            out.writerow([g + 1, *(repr(float(e)) for e in found.edges[g:g + 2]),
                          *("" if np.isnan(v[g]) else f"{v[g]:.9e}" for v in columns.values())])
