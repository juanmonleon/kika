"""The group averages of a processing run and their covariance, as files: a table of averages and a COVERX, COVFIL or BOXER matrix."""
from __future__ import annotations

import csv
import tempfile
import time
import warnings
from itertools import combinations
from pathlib import Path
from typing import List, Optional

import numpy as np

from ..cov.cross_section_covariance import CrossSectionCovariance
from ..processing.covariances import NU, IntervalState, PairState
from ..processing.covariances.contribution import NULL
from ..processing.groups.integrals import checked_weight, on_the_ends, rounding_note
from .group_averages import ends_of
from .material_covariance import MaterialCovariance, evaluated_as
from .multigroup_report import (
    CLOSED, DOUBTFUL, GIVEN, MISSING, PARTLY, ZERO, Contents, Finding, Other, covariance_page, groups_of, in_short,
)
from .multigroup_tapes import tapes_of, write_tape
from .reconstruction_report import _library
from .resonance_covariance import RELIABLE

__all__ = ["matrix_of_contribution", "write_multigroup"]

#: Largest size of the matrices of one temperature, in bytes.
LARGEST = 4.0e9
#: Each format of the matrix: the ending of its file and what it keeps of a number. COVERX has single
#: precision, BOXER eight digits, and COVFIL six or seven, for an ENDF field of eleven characters.
FORMATS = {"coverx": (".coverx", 1.0e-6), "covfil": (".gendf", 1.0e-5), "boxer": (".boxer", 1.0e-7)}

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
    return _matrix_and_contents(found, zaid)[:2]


def _matrix_and_contents(found, zaid: int, names: Optional[dict] = None):
    """What :func:`matrix_of_contribution` gives, and the :class:`~kika.endf.multigroup_report.Contents` of the matrices.

    *names* has the quantities to take and the MT of each; without it, those that are an MT.
    """
    if names is None:
        names = {q: q for q in found.quantities if isinstance(q, int)}
    edges, size = np.asarray(found.edges, dtype=float), len(found.edges) - 1
    out = CrossSectionCovariance(num_groups=size, energy_grid=[float(e) for e in edges], energy_unit="eV",
                                 metadata={"temperature": found.temperature})
    given, missing, absent = {}, {}, []
    contents = Contents(float(found.temperature), edges, absent=absent)
    for q in names:
        average = found.average(q)
        has = (found.state(q) == IntervalState.GIVEN) & np.isfinite(average)
        if not np.any(has & (average != 0)):
            absent.append(q)
            continue
        given[q] = has, np.where(np.isfinite(average), average, 0.0)
        contents.groups[q] = _states(found, q, has, average)
        where = _ranges(edges, ~has & (average != 0))
        if where:
            missing.setdefault(where, []).append(q)
    taken = 0.0
    there = list(given)
    for i, p in enumerate(there):
        out.cross_sections[(zaid, names[p])] = given[p][1]
        for q in there[i:]:
            block, contents.pairs[p, q] = _relative(found, p, q, given)
            if p != q and not block.any():
                continue
            taken += block.nbytes
            if taken > LARGEST:
                raise ValueError(f"the covariances of {len(there)} reactions in {size} groups take more than "
                                 f"{LARGEST / 1e9:g} GB: ask for a structure with fewer groups")
            out.add_matrix(zaid, names[p], zaid, names[q], block, is_relative=True)
    left = []
    if absent:
        left.append(f"{_mts(absent)}: no covariance in any group")
    left += [f"the covariance of {_mts(mts)} {where}: not given by the evaluation, zero in the file" for where, mts in missing.items()]
    for state, words in ((MISSING, "not given by the evaluation, zero in the file"),
                         (PARTLY, "given in part by the evaluation, and the file has that part")):
        count = sum(s == state for s in contents.pairs.values())
        if count:
            left.append(f"the covariance between {count} pair{'s' if count > 1 else ''} of reactions: {words}")
    return out, left, contents


def _states(found, q, has, average) -> list:
    """What the files have in each group of one reaction."""
    poor = np.zeros(has.size, dtype=bool)
    if hasattr(found, "index"):
        with np.errstate(invalid="ignore"):
            poor = found.index(q) > RELIABLE
    return [CLOSED if a == 0 else MISSING if not h else DOUBTFUL if p else GIVEN for a, h, p in zip(average, has, poor)]


def _relative(found, p, q, given):
    """The relative covariance of a pair with zeros where there is none, and what the evaluation gives of it between known variances.

    The part that is known stays: leaving it out would give two variances without the covariance that goes with them.
    """
    (has_p, by_p), (has_q, by_q) = given[p], given[q]
    absolute = found.covariance(p, None if p == q else q)
    scale = np.outer(by_p, by_q)
    known = np.outer(has_p, has_q) & (scale != 0)
    state = np.where(known, found.pair_state(p, q), PairState.GIVEN)
    out = np.divide(absolute, scale, out=np.zeros_like(absolute), where=known & np.isfinite(absolute))
    if np.any(state == PairState.PARTIAL):
        return out, PARTLY
    return out, MISSING if np.any(state == PairState.NOT_GIVEN) else GIVEN if out.any() else ZERO


def _ranges(edges, where) -> str:
    """The energies of some groups, neighbours joined: ``"from 1 to 10 and from 100 to 1000 eV"``."""
    pairs = groups_of(edges, where, True)
    if len(pairs) > 4:
        return f"in {int(np.sum(where))} of its groups, between {pairs[0][0]:g} and {pairs[-1][1]:g} eV"
    return " and ".join(f"from {a:g} to {b:g}" for a, b in pairs) + " eV" if pairs else ""


def _mts(mts) -> str:
    return ", ".join(f"MT{mt}" if isinstance(mt, int) else str(mt) for mt in mts)


class _Nuclide:
    """One of the nuclides of a file, at one temperature."""

    def __init__(self, run, temperature, edges, weight):
        self.zaid, self.mat, self.evaluated = _file_zaid(run), _mat(run), evaluated_as(run)
        self.name, self.source = self.evaluated.name, run.cross_section_covariance(temperature)
        self.found = self.source.groups(edges, weight)
        self.matrix, self.left, self.contents = _matrix_and_contents(self.found, self.zaid)
        self.contents.stated_with = [(mt, _material_name(material), other) for mt, material, other in self.source.stated.other_materials]


class _Between:
    """The matrices between two nuclides of a file."""

    def __init__(self, one: _Nuclide, other: _Nuclide, edges, weight):
        found = MaterialCovariance(one.source, other.source, one.evaluated, other.evaluated).groups(edges, weight)
        self.sides, tape = (one, other), found._stated_by_the_first()
        self.blocks = self._relative(found)
        #: Those that the tape of the first one can have.
        self.of_the_first = self.blocks if tape is found else self._relative(tape)
        self.said = Other((one.name, other.name), [(p, q, name) for (p, q), name in found._source.pairs.items()], list(found.notes))

    def _relative(self, found) -> dict:
        out = {}
        for p in self.sides[0].contents.groups:
            for q in self.sides[1].contents.groups:
                block = found.relative_covariance(p, q) if found.relates(p, q) else np.zeros(1)
                block[~np.isfinite(block)] = 0.0
                if block.any():
                    out[p, q] = block
        return out


def _joined(nuclides, between, alone: bool) -> CrossSectionCovariance:
    """The matrices of a file with several nuclides; *alone*, those of a tape of the first one."""
    first = nuclides[0].matrix
    if len(nuclides) == 1:
        return first
    out = CrossSectionCovariance(num_groups=first.num_groups, energy_grid=list(first.energy_grid), energy_unit=first.energy_unit,
                                 metadata={**first.metadata, "mat": {n.zaid: n.mat for n in nuclides if n.mat}})
    for one in nuclides[:1] if alone else nuclides:
        out.cross_sections.update(one.matrix.cross_sections)
        for (row, p, column, q), block in _by_name(one.matrix):
            out.add_matrix(row, p, column, q, block, is_relative=True)
    for pair in between:
        if alone and pair.sides[0] is not nuclides[0]:
            continue
        for (p, q), block in (pair.of_the_first if alone else pair.blocks).items():
            out.add_matrix(pair.sides[0].zaid, p, pair.sides[1].zaid, q, block, is_relative=True)
    if sum(block.nbytes for block in out.matrices) > LARGEST:
        raise ValueError(f"the covariances of {len(nuclides)} nuclides in {first.num_groups} groups take more than {LARGEST / 1e9:g} GB: "
                         "ask for a structure with fewer groups")
    return out


def _file_zaid(run) -> int:
    """How a nuclide is called in a matrix file."""
    from ..hdf5.processing import metastableIndex

    suite = run.reconstruction.suite
    target = suite.PoPs[suite.target]
    return 1 if suite.target == "n" else 1_000_000 * metastableIndex(suite) + 1000 * int(target.Z) + int(target.A)


def _mat(run) -> Optional[int]:
    found = (run.reconstruction.evaluation or {}).get("mat")
    return int(found) if found else None


def checked_formats(formats) -> tuple:
    """The formats asked for, one or several, each once."""
    asked = (formats,) if isinstance(formats, str) else tuple(dict.fromkeys(formats))
    unknown = [f for f in asked if f not in FORMATS]
    if unknown or not asked:
        raise ValueError(f"the formats of a covariance matrix are {', '.join(FORMATS)}, not {unknown or 'none'}")
    return asked


def write_multigroup(run, directory, structure, weight, *, temperatures=None, name: Optional[str] = None,
                     formats=("coverx",), with_materials=(), progress=None) -> List[Path]:
    """What :meth:`~kika.endf.EndfProcessing.write_multigroup` does."""
    from .process import ProcessingOutputError

    t0, directory = time.perf_counter(), Path(directory)
    label = structure if isinstance(structure, str) else "own structure"
    checked_weight(weight)
    formats = checked_formats(formats)
    temps = list(run.temperatures) or [0.0] if temperatures is None else [run._temperature(T) for T in temperatures]
    for T in temps:
        run.cross_sections(T)
    edges, rounded = on_the_ends(structure, ends_of(run.cross_sections(temps[0])))
    zaid, with_materials = _file_zaid(run), tuple(with_materials)
    if len({zaid, *map(_file_zaid, with_materials)}) <= len(with_materials):
        raise ValueError("the runs of with_materials are of other nuclides, each once")
    for other in with_materials:
        for T in temps:
            other.cross_sections(T)
    name = name or str(run.reconstruction.suite.target)
    evaluation = run.reconstruction.evaluation or {}
    paths, omitted, notes, reactions, contents, matrices = [], [], [rounding_note(rounded)] * bool(rounded), {}, [], []
    theirs, shared = {}, []
    if progress:
        progress("write", None)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="kika-multigroup-", dir=directory) as scratch:
            made = []
            for i, T in enumerate(temps):
                own = _Nuclide(run, T, edges, weight)
                found, matrix, left, has = own.found, own.matrix, own.left, own.contents
                stem = f"{name}_{T:g}K"
                table = Path(scratch) / f"{stem}_averages.csv"
                _write_averages(table, run, found, T, label, weight)
                made.append(table)
                if matrix.num_matrices:
                    if _mat(run):
                        matrix.metadata["mat"] = {zaid: _mat(run)}
                    nuclides = [own, *(_Nuclide(other, T, edges, weight) for other in with_materials)]
                    between = [_Between(*pair, edges, weight) for pair in combinations(nuclides, 2)]
                    has.others = [pair.said for pair in between]
                    matrix.metadata["awr"] = float(evaluation.get("awr") or 0.0)
                    for kind in formats:
                        made.append(_write_checked(_joined(nuclides, between, kind == "covfil"), Path(scratch) / f"{stem}{FORMATS[kind][0]}", kind,
                                                   f"{name} {T:g}K kika"))
                        matrices.append((made[-1].name, T))
                        shared += [matrices[-1]] * (kind != "covfil")
                    _add_findings(has, run, found)
                    for one, other in zip(nuclides[1:], with_materials) if shared else ():
                        _add_findings(one.contents, other, one.found)
                        one.contents.others = [pair.said for pair in between if one in pair.sides]
                        theirs.setdefault(one.name, []).append(one.contents)
                        left += [f"{one.name}, {line}" for line in one.left]
                else:
                    left.append(f"a covariance file at {T:g} K: the evaluation gives no covariance of a cross section")
                if "covfil" in formats:
                    # what the weight adds does not depend on the temperature to the digits that are said
                    has.tapes, has.untaped = tapes_of(run, T, edges, weight, zaid, with_weight=i == 0)
                    left += has.untaped
                    for tape in has.tapes:
                        made.append(write_tape(tape, Path(scratch) / f"{stem}{tape.ending}{FORMATS['covfil'][0]}", f"{name} {T:g}K kika"))
                        tape.name = made[-1].name
                        matrices.append((tape.name, T))
                has.notes += [rounding_note(rounded)] * bool(rounded)
                if matrix.num_matrices or has.tapes:
                    contents.append(has)
                reactions[T] = sorted({*matrix.reaction_rows, *matrix.reaction_cols})
                omitted += [line for line in left if line not in omitted]
                notes += [line for line in _warnings(found, reactions[T]) if line not in notes]
                if progress:
                    progress("write", (i + 1) / len(temps))
            about = f"{label}, {edges.size - 1} groups", f"weight {weight.name}"
            for other, (called, those) in zip(with_materials, theirs.items()):
                made.append(Path(scratch) / f"{name}_with_{called}_covariance.html")
                made[-1].write_text(covariance_page(those, name=called, files=shared, subtitle=" · ".join(
                    filter(None, (_library(other.reconstruction.evaluation or {}).strip("-"), *about)))), encoding="utf-8")
            if contents:
                made.append(Path(scratch) / f"{name}_covariance.html")
                made[-1].write_text(covariance_page(contents, name=name, files=matrices, subtitle=" · ".join(
                    filter(None, (_library(evaluation).strip("-"), *about)))), encoding="utf-8")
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
                 reactions={f"{T:g}": mts for T, mts in reactions.items()}, tapes=[tape.name for one in contents for tape in one.tapes],
                 omitted=omitted, notes=notes, materials=[str(other.reconstruction.suite.target) for other in with_materials])
    serious = "; ".join(filter(None, [in_short(contents), *(f"{other}, {said}" for other, those in theirs.items() if (said := in_short(those)))]))
    if serious:
        warnings.warn(f"{name}, covariance files: {serious}. Read {paths[-1]} before you use them", stacklevel=3)
    return paths


def _material_name(material) -> str:
    from .model_adapter.covariances import otherEvaluationPid

    return otherEvaluationPid(material) if isinstance(material, int) else str(material)


def _notes(found) -> list:
    """What is said of a whole evaluation; the page has a place of its own for the other materials."""
    return [note for note in getattr(found._source, "notes", ()) if "with other materials are not given" not in note]


def _warnings(found, mts) -> list:
    """What a user has to know of the matrices that are given."""
    out = [f"MT{mt}: {note}" for mt in mts for note in found.notes(mt)
           if "not recommended" in note or "not to be trusted" in note or "not positive semidefinite" in note]
    return out + _notes(found)


def _add_findings(contents, run, found) -> None:
    """What the evaluation has and the matrices do not, what is wrong in them, and what a user should know."""
    T, edges = found.temperature, found.edges
    has = [mt for mt in sorted(run.cross_sections(T)) if np.any(found.average(mt) > 0)] + [q for q in NU if np.isfinite(found.average(q)).any()]
    contents.absent[:] = [q for q in has if q not in contents.groups]
    for mt, states in contents.groups.items():
        _add_missing(contents, found, mt)
        for low, high in groups_of(edges, states, DOUBTFUL):
            contents.findings.append(Finding(mt, low, high, "Uncertainty not to be trusted", "The resonance parameters are so uncertain here "
                                             f"that the linear propagation does not hold (an index above {RELIABLE:g})"))
        for note in found.notes(mt):
            if "not recommended" in note:
                contents.findings.append(Finding(mt, float(edges[0]), float(edges[-1]), "Wrong in the evaluation, not recommended", note))
            elif "not positive semidefinite" in note or NULL in note:
                contents.notes.append(f"MT{mt}: {note}")
    contents.notes += _notes(found)


def _add_missing(contents, found, mt) -> None:
    """A finding for each range of energies where the variance of a reaction is zero because it is not given."""
    average, state = found.average(mt), found.state(mt)
    why = ["" if s != MISSING else "The evaluation does not have the reaction over the whole of each group" if np.isnan(a)
           else "The evaluation gives the covariance of only a part of each group" if k == IntervalState.PARTIAL
           else "The evaluation gives no covariance" for s, a, k in zip(contents.groups[mt], average, state)]
    for reason in dict.fromkeys(filter(None, why)):
        for low, high in groups_of(found.edges, why, reason):
            contents.findings.append(Finding(mt, low, high, "No covariance, zero in the file", reason))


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
    called = {zaid: _as_read(files, matrix, kind, zaid) for zaid in {*matrix.isotope_rows, *matrix.isotope_cols}}
    blocks = dict(_by_name(back))
    wanted = {(called[z], p, called[y], q): b for (z, p, y, q), b in _by_name(matrix)}
    # read_covfil leaves out the matrices that are zero
    zero = {at for at, b in wanted.items() if not np.any(b)}
    same = back.num_groups == matrix.num_groups and np.allclose(back.energy_grid, matrix.energy_grid, rtol=precision, atol=0) \
        and np.all(np.diff(back.energy_grid) > 0) and set(blocks) | zero == set(wanted)
    for at, b in wanted.items():
        same = same and np.allclose(blocks.get(at, 0.0), b, rtol=precision, atol=1e-29)
    for (zaid, name), average in matrix.cross_sections.items():
        same = same and np.allclose(back.cross_sections.get((called[zaid], name), 0.0), average, rtol=precision, atol=1e-29)
    if not same:
        raise ValueError(f"{path.name} did not read back as it was written")
    return path


def _by_name(matrix):
    return zip(zip(matrix.isotope_rows, matrix.reaction_rows, matrix.isotope_cols, matrix.reaction_cols), matrix.matrices)


def _as_read(files, matrix, kind, zaid) -> int:
    """What a reader calls a nuclide of a file: two of the formats have its MAT."""
    if kind == "coverx":
        return zaid
    mat = files._own_mat(matrix, zaid)
    return files._covfil_zaid(mat, zaid) if kind == "covfil" and zaid == matrix.isotope_rows[0] else int(files._map_mat(str(mat)))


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
