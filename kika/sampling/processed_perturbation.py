"""Perturb the cross sections of a processed file (ACE or OpenMC HDF5) with a group covariance.

:func:`perturbProcessed` is to a processed file what
:func:`~kika.sampling.model_perturbation.perturbFromModel` is to an evaluation. A
processed file states no covariance, so the covariance comes from a second file: a
group matrix as NJOY or SCALE write it (COVFIL, COVERX or BOXER). The run draws one
factor per reaction and energy group, multiplies the cross sections the file holds,
moves the sums by what their partials moved, and writes files of the same format.

It records the same events, writes the same run directory and returns the same
:class:`~kika.sampling.model_perturbation.RunResult`, so a run of either kind is
read, watched and stopped in the same way.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from kika._constants import MF3_SUM_ORDER, MF3_SUM_RULES, mf3SumComponents
from kika.sampling.cross_section_sums import reactionLevels, resolveSumPartials
from kika.sampling.joint_blocks import (ComponentKey, assembleRequest,
                                        describeRequest)
from kika.sampling.model_perturbation import (RunResult, _blockLabel, _boundedEntries,
                                              _boundedText,
                                              _checkRealisation, _condition,
                                              _drawEverything, _kikaVersion,
                                              _pinRemovedRows, _recordsItsEnd,
                                              _refuseNonPositiveFactors,
                                              _refuseOutOfLog, _writeRunMetadata,
                                              nuclideStream)
from kika.sampling.perturbation_set import PerturbationSet, writeFactorsTable

__all__ = ["perturbProcessed", "readGroupCovariance", "inspectProcessed",
           "groupCovarianceSuite", "GROUP_FORMATS"]

#: The group covariance formats, by ``kika.identify``'s name for each.
GROUP_FORMATS = {"covfil": "COVFIL", "coverx": "COVERX", "boxer": "BOXER"}

#: An energy this close to a group boundary, in relative terms, is on it. ACE gives
#: energies in MeV with twelve digits and a binary COVERX its boundaries with seven.
_EDGE_TOLERANCE = 1.0e-7


# ----------------------------------------------------------------------
# The covariance
# ----------------------------------------------------------------------

def readGroupCovariance(path):
    """The group covariance a COVFIL, COVERX or BOXER file holds, all of it relative.

    Parameters
    ----------
    path
        The file. Which of the three it is, is told from its content.

    Returns
    -------
    (CrossSectionCovariance, str)
        The covariance, in eV with ascending boundaries, and the name of its format.

    Raises
    ------
    FileNotFoundError
        If *path* is not a file.
    ValueError
        If the file is none of the three, holds no matrix, or holds absolute matrices
        without the cross sections that would make them relative.
    """
    from kika import identify
    from kika._read import UnknownFormatError
    from kika.cov.cross_section_covariance import CrossSectionCovariance
    from kika.cov.parse_covmat import _as_relative

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"covariance file not found: {path}")
    try:
        kind = identify(path)
    except UnknownFormatError:
        kind = None
    if kind not in GROUP_FORMATS:
        raise ValueError(f"{path.name} is not a group covariance: a processed file is perturbed "
                         f"with a COVFIL, COVERX or BOXER matrix"
                         + (f", and this is {kind}" if kind else ""))
    covariance = getattr(CrossSectionCovariance, f"from_{kind}")(path)
    if not covariance.matrices:
        raise ValueError(f"{path.name} holds no covariance matrix")
    try:
        covariance = _as_relative(covariance)
    except ValueError as failure:
        raise ValueError(f"{path.name} holds absolute covariances and a factor needs relative "
                         f"ones: {failure}") from failure
    return covariance, GROUP_FORMATS[kind]


def _boundariesEV(covariance) -> np.ndarray:
    edges = np.asarray(covariance.energy_grid, dtype=float)
    if covariance.energy_unit == "MeV":
        edges = edges * 1.0e6
    if edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("the group boundaries of the covariance are not ascending")
    return edges


def _nuclideIn(covariance, za: int) -> Optional[int]:
    """The matrix's name for nuclide *za*; an isomer may be stored under its ground state."""
    stated = set(covariance.isotopes)
    if za in stated:
        return za
    # An isomer's ACE has A + 300 + 100 m for A: 95642 is Am-242m1.
    ground = [za - 300 - 100 * m for m in range(1, 5)] if za % 1000 > 300 else []
    return next((g for g in ground if g in stated), None)


def _statedBlocks(covariance, za: int) -> Dict[Tuple[int, int], np.ndarray]:
    """``{(MT, MT): relative matrix}`` of one nuclide, each pair once."""
    out: Dict[Tuple[int, int], np.ndarray] = {}
    for zr, mr, zc, mc, matrix in zip(covariance.isotope_rows, covariance.reaction_rows,
                                      covariance.isotope_cols, covariance.reaction_cols,
                                      covariance.matrices):
        if int(zr) != za or int(zc) != za:
            continue
        pair, block = (int(mr), int(mc)), np.asarray(matrix, dtype=float)
        if pair not in out and pair[::-1] not in out:
            out[pair] = np.where(np.isfinite(block), block, 0.0)
    return out


# ----------------------------------------------------------------------
# Which reaction a stated covariance moves
# ----------------------------------------------------------------------

def _under(mt: int) -> Set[int]:
    """Every MT that MT *mt* sums by the ENDF-6 rules, at any depth."""
    out: Set[int] = set()
    for part in MF3_SUM_RULES.get(mt, ((),))[0]:
        part = int(part[1:]) if isinstance(part, str) else int(part)
        out |= {part} | _under(part)
    return out


def _leaves(mt: int, present: Set[int]) -> List[int]:
    """The reactions of the file that are not sums and add up to *mt*: itself for a partial."""
    parts = [p for p in mf3SumComponents(mt, present) if p != mt]
    if not parts:
        return [mt] if mt in present else []
    return sorted({leaf for part in parts for leaf in _leaves(part, present)})


class _Choice(NamedTuple):
    """What a request became: the MTs drawn, where each acts, and what was left out."""

    targets: Dict[int, List[int]]
    notes: List[str]
    missing: List[int]


def _choose(stated: Mapping[int, bool], present: Set[int],
            reactions: Optional[Sequence[int]],
            partials: Optional[Mapping[int, Sequence[int]]] = None) -> _Choice:
    """Which of the *stated* covariances are drawn.

    *stated* maps each MT of the matrix to whether its variance is above zero anywhere.
    The covariance of a sum moves all its partials by one factor, and only where no
    reaction under it has a covariance of its own: the rule of ``perturbFromModel``.
    A sum in *partials* moves the ones named there, whatever covariance they have.
    """
    partials = dict(partials or {})
    given = {mt for mts in partials.values() for mt in mts}
    reach = {mt: list(partials[mt]) if mt in partials
             else [leaf for leaf in _leaves(mt, present) if leaf not in given] for mt in stated}
    usable = {mt for mt, leaves in reach.items() if leaves and stated[mt]}
    decomposed = {mt: [] if mt in partials else sorted(_under(mt) & usable) for mt in usable}
    governing = {mt for mt in usable if not decomposed[mt]}
    notes: List[str] = []
    if reactions is None:
        chosen, missing = set(governing), []
        dropped = sorted(usable - governing)
    else:
        asked = sorted(({int(mt) for mt in reactions} | set(partials)) - given)
        missing = [mt for mt in asked if mt not in usable]
        chosen, dropped = set(), []
        for mt in asked:
            if mt in governing:
                chosen.add(mt)
            elif mt in usable:
                chosen |= set(decomposed[mt]) & governing
                dropped.append(mt)
    for mt in dropped:
        parts = ", ".join(f"MT{p}" for p in decomposed[mt] if p in governing)
        notes.append(f"MT{mt} is a sum and the matrix also states {parts}, so it moves with "
                     f"them and its own covariance is not used")
    for mt, mts in partials.items():
        own = [p for p in mts if stated.get(p)]
        note = (f"the covariance of MT{mt} moves MT{', MT'.join(map(str, mts))} by one common "
                f"factor, as asked")
        if own:
            note += f", in place of the covariances MT{', MT'.join(map(str, own))} have"
        if own or len(mts) < len(_leaves(mt, present)):
            note += (f". This is an assumption: the file does not say how the uncertainty of "
                     f"MT{mt} is shared")
        notes.append(note)
    return _Choice({mt: reach[mt] for mt in sorted(chosen)}, notes, missing)


# ----------------------------------------------------------------------
# The files
# ----------------------------------------------------------------------

class _Grid:
    """One energy grid (eV) of the file and the cross sections stated on it, unperturbed."""

    def __init__(self, label: str, energies, sigma: Mapping[int, Tuple[int, np.ndarray]]):
        self.label = label
        self.energies = np.asarray(energies, dtype=float)
        self.sigma = {mt: (int(start), np.array(values, dtype=float))
                      for mt, (start, values) in sigma.items()}

    def perturbed(self, factorsOf: Mapping[int, np.ndarray], edges: np.ndarray
                  ) -> Dict[int, np.ndarray]:
        """``{MT: new values}`` of every reaction that moves, the sums included.

        *factorsOf* gives the group factors of each partial. A sum moves by what its
        partials moved, so what it holds beyond them stays.
        """
        group = _groupOf(self.energies, edges)
        moved: Dict[int, Tuple[int, np.ndarray, np.ndarray]] = {}
        for mt, factors in factorsOf.items():
            if mt not in self.sigma:
                continue
            start, values = self.sigma[mt]
            at = group[start:start + len(values)]
            scale = np.where(at >= 0, np.asarray(factors, dtype=float)[at], 1.0)
            moved[mt] = (start, values * scale, values * (scale - 1.0))
        out = {mt: new for mt, (_s, new, _d) in moved.items()}
        present = set(self.sigma)
        for total in MF3_SUM_ORDER:
            if total not in present or total in moved:
                continue
            parts = [mt for mt in _leaves(total, present) if mt in moved]
            if not parts:
                continue
            start, values = self.sigma[total]
            change = np.zeros(len(self.energies))
            for mt in parts:
                first, _new, delta = moved[mt]
                change[first:first + len(delta)] += delta
            out[total] = values + change[start:start + len(values)]
        return out


def _groupOf(energies: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """The group of each energy, -1 outside. A boundary belongs to the group above it, the last one to the last group."""
    energies = np.asarray(energies, dtype=float)
    at = np.searchsorted(edges, energies * (1.0 + _EDGE_TOLERANCE), side="right") - 1
    last = len(edges) - 1
    at[(at == last) & (energies <= edges[-1] * (1.0 + _EDGE_TOLERANCE))] = last - 1
    at[at >= last] = -1
    return at


def _perturbedTable(table: Mapping[str, np.ndarray], energies, factorsOf, edges) -> Dict[str, np.ndarray]:
    """Probability tables that hold cross sections, with each partial moved and the total by their sum."""
    group = _groupOf(np.asarray(energies, dtype=float), edges)
    out, change = {}, np.zeros_like(table["total"])
    for name, mt in (("elastic", 2), ("fission", 18), ("capture", 102)):
        factors = factorsOf.get(mt)
        if factors is None:
            continue
        scale = np.where(group >= 0, np.asarray(factors, dtype=float)[group], 1.0)[:, None]
        out[name] = table[name] * scale
        change = change + table[name] * (scale - 1.0)
    if out:
        out["total"] = table["total"] + change
    return out


_NOT_REDONE = {
    "ace": "the heating, photon production and gas production of the file are those of the "
           "unperturbed cross sections",
    "hdf5": "the heating, damage and gas production of the file (MT301, MT444, MT901 and "
            "MT203 to MT207) are those of the unperturbed cross sections",
}


class _AceSource:
    format = "ace"

    def __init__(self, path: Path):
        from kika.ace import read_ace

        self.path = path
        self.ace = read_ace(str(path))
        header = self.ace.header
        reactions = getattr(getattr(self.ace, "cross_section", None), "reaction", None)
        if not reactions or self.ace.zaid is None:
            raise ValueError(f"{path.name} is not a neutron table: only the cross sections of "
                             f"incident neutrons can be perturbed")
        self.za = int(self.ace.zaid)
        self.name = f"{self.za}{header.extension}"
        self.temperatures = [float(header.temperature) / 8.617333262e-11]
        self._views = {int(mt): r._xs_entries for mt, r in reactions.items()
                       if len(r._xs_entries) and np.any(r._xs_entries)}
        energies = np.asarray(self.ace.esz_block.energies, dtype=float) * 1.0e6
        self.grids = [_Grid("", energies, {mt: (int(reactions[mt].energy_idx), values)
                                           for mt, values in self._views.items()})]
        self._writer = None
        self._folder: Optional[str] = None

    @property
    def _urr(self):
        urr = getattr(self.ace, "unresolved_resonance", None)
        return urr if getattr(urr, "has_data", False) else None

    @property
    def tablesHoldCrossSections(self) -> bool:
        return self._urr is not None and not int(self._urr.factors_flag)

    def write(self, folder: Path, factorsOf, edges) -> Dict[str, Any]:
        from kika.ace.writers.patch_writer import AcePatchWriter
        from kika.ace.xsdir import write_xsdir_line, xsdir_line_for

        if self._writer is None:
            self._folder = tempfile.mkdtemp(prefix="kika-ace-")
            self._writer = AcePatchWriter(self.ace, os.path.join(self._folder, "template"))
        new = self.grids[0].perturbed(factorsOf, edges)
        if self.tablesHoldCrossSections:
            urr = self._urr
            columns = {name: np.array([getattr(t, f"{name}_xs") for t in urr.tables], dtype=float)
                       for name in ("total", "elastic", "fission", "capture")}
            tables = _perturbedTable(columns, np.asarray(urr.energies) * 1.0e6, factorsOf, edges)
        else:
            tables = {}
        folder = folder / "ace"
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / self.path.name
        try:
            for mt, values in new.items():
                self._views[mt][:] = values
            for name, values in tables.items():
                for table, row in zip(self._urr.tables, values):
                    getattr(table, f"{name}_xs")[:] = row
            self._writer.write(self.ace, str(out))
        finally:
            self._writer.restore(self.ace)
        write_xsdir_line(str(folder / f"{self.path.name}.xsdir"),
                         xsdir_line_for(self.ace, out.name))
        return {"path": out, "bytes": out.stat().st_size}

    def index(self, baseline: Path, target: Path, written: Path) -> None:
        """*baseline* with this table's entry pointing at *written*, as *target*."""
        from kika.ace.xsdir import add_xsdir_entry, xsdir_line_for

        target.parent.mkdir(parents=True, exist_ok=True)
        if target != baseline:
            shutil.copyfile(baseline, target)
        reference = Path(os.path.relpath(written, target.parent)).as_posix()
        add_xsdir_entry(str(target), xsdir_line_for(self.ace, reference), replace=True)

    def close(self) -> None:
        if self._folder is not None:
            shutil.rmtree(self._folder, ignore_errors=True)
            self._folder = self._writer = None


class _Hdf5Source:
    format = "hdf5"

    def __init__(self, path: Path):
        import h5py

        from kika.hdf5.api import filetype

        self.path = path
        if filetype(path) != "data_neutron":
            raise ValueError(f"{path.name} is not incident-neutron data: only the cross sections "
                             f"of incident neutrons can be perturbed")
        with h5py.File(path, "r") as handle:
            (self.name,) = [k for k in handle if isinstance(handle[k], h5py.Group)]
            root = handle[self.name]
            self.za = int(root.attrs["Z"]) * 1000 + int(root.attrs["A"])
            self.metastable = int(root.attrs.get("metastable", 0))
            self.temperatures = sorted(float(v[()]) / 8.617333262e-5 for v in root["kTs"].values())
            self._where: Dict[Tuple[str, int], str] = {}
            self.grids = []
            for label, grid in root["energy"].items():
                sigma = {}
                for name, reaction in root["reactions"].items():
                    if label not in reaction:
                        continue
                    mt, xs = int(reaction.attrs["mt"]), reaction[label]["xs"]
                    sigma[mt] = (int(xs.attrs["threshold_idx"]), xs[()])
                    self._where[label, mt] = xs.name
                self.grids.append(_Grid(label, grid[()], sigma))
            self.tablesHoldCrossSections = any(
                not int(t.attrs["multiply_smooth"]) for t in root["urr"].values()) if "urr" in root else False

    def write(self, folder: Path, factorsOf, edges) -> Dict[str, Any]:
        import h5py

        folder = folder / "hdf5"
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / self.path.name
        shutil.copyfile(self.path, out)
        out.chmod(0o644)
        with h5py.File(out, "r+") as handle:
            for grid in self.grids:
                for mt, values in grid.perturbed(factorsOf, edges).items():
                    handle[self._where[grid.label, mt]][...] = values
            if self.tablesHoldCrossSections:
                for node in handle[self.name]["urr"].values():
                    if int(node.attrs["multiply_smooth"]):
                        continue
                    table = node["table"][()]
                    columns = {"total": 1, "elastic": 2, "fission": 3, "capture": 4}
                    new = _perturbedTable({k: table[:, i] for k, i in columns.items()},
                                          node["energy"][()], factorsOf, edges)
                    for name, values in new.items():
                        table[:, columns[name]] = values
                    node["table"][...] = table
        return {"path": out, "bytes": out.stat().st_size}

    def index(self, baseline: Path, target: Path, written: Path) -> None:
        """*baseline* with this nuclide's entry pointing at *written*, as *target*."""
        from kika.hdf5.library import overlay

        target.parent.mkdir(parents=True, exist_ok=True)
        overlay(baseline, {self.name: written}, target)

    def close(self) -> None:
        pass


def _openSource(path):
    from kika import sniff_format
    from kika._read import UnknownFormatError

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    try:
        kind = sniff_format(path)
    except UnknownFormatError:
        kind = None
    if kind == "ace":
        return _AceSource(path)
    if kind == "hdf5":
        return _Hdf5Source(path)
    raise ValueError(f"{path.name} is not an ACE or OpenMC HDF5 file"
                     + (f" but {kind}: perturb an evaluation with perturbFromModel"
                        if kind in ("endf", "gnds") else ""))


def _matched(source, covariance, covarianceName: str) -> Tuple[int, Dict[int, bool], Dict, Optional[str]]:
    """The nuclide's blocks in the matrix: ``(za there, {MT: has variance}, blocks, warning)``."""
    za = _nuclideIn(covariance, source.za)
    if za is None:
        stated = ", ".join(str(z) for z in sorted(covariance.isotopes))
        raise ValueError(f"{covarianceName} states no covariance for {source.path.name} "
                         f"(ZA {source.za}): it is for {stated}")
    blocks = _statedBlocks(covariance, za)
    stated = {mt: False for pair in blocks for mt in pair}
    for (row, col), block in blocks.items():
        if row == col:
            stated[row] = bool(np.any(np.diag(block) > 0.0))
    warning = None
    if za != source.za or getattr(source, "metastable", 0):
        warning = (f"{source.path.name} is an isomer and {covarianceName} names ZA {za}, which "
                   f"does not say which state it is for")
    return za, stated, blocks, warning


def inspectProcessed(source, covariance=None) -> Dict[str, Any]:
    """What a processed file and a group covariance can be perturbed in, before a run.

    Parameters
    ----------
    source
        The ACE or OpenMC HDF5 file.
    covariance
        The COVFIL, COVERX or BOXER file; without one only the file is described.

    Returns
    -------
    dict
        ``format`` (``"ace"`` or ``"hdf5"``), ``name``, ``za``, ``temperatures`` (K) and
        ``mts``, the reactions of the file. With a covariance also ``covarianceFormat``,
        ``groups``, ``energyRange`` (eV), ``warning`` (a text or ``None``) and ``reactions``: one dict per
        reaction that can be asked for, with ``mt``, ``partials`` (the reactions of the file that its covariance
        moves, when it is a sum) and ``movesWith`` (the reactions whose covariances are
        used in place of its own), and ``levels``, as
        :func:`~kika.sampling.cross_section_sums.reactionLevels` gives them.

    Raises
    ------
    ValueError, FileNotFoundError
        As :func:`perturbProcessed` does for the same two files.
    """
    table = _openSource(source)
    present = {mt for grid in table.grids for mt in grid.sigma}
    out: Dict[str, Any] = {"format": table.format, "name": table.name, "za": table.za,
                           "temperatures": table.temperatures, "mts": sorted(present)}
    if covariance is None:
        return out
    matrix, kind = readGroupCovariance(covariance)
    _za, stated, _blocks, warning = _matched(table, matrix, Path(covariance).name)
    edges = _boundariesEV(matrix)
    every = _choose(stated, present, None)
    rows = []
    for mt in sorted(stated):
        leaves = _leaves(mt, present)
        if not leaves or not stated[mt]:
            continue
        row = {"mt": mt, "partials": [p for p in leaves if p != mt], "movesWith": []}
        if mt not in every.targets:
            row["movesWith"] = sorted(_choose(stated, present, [mt]).targets)
        rows.append(row)
    out.update(covarianceFormat=kind, groups=len(edges) - 1,
               energyRange=(float(edges[0]), float(edges[-1])), reactions=rows, warning=warning,
               levels=reactionLevels(present, [row["mt"] for row in rows]))
    return out


# ----------------------------------------------------------------------
# The same matrix for an evaluation
# ----------------------------------------------------------------------

def groupCovarianceSuite(path, za: int, present, own=None, isomer: int = 0):
    """An evaluation's covariances with those of its cross sections taken from a group matrix.

    What ``perturbFromModel`` perturbs when its *covarianceSource* is a COVFIL, COVERX or
    BOXER file: one factor per group of the matrix for each of its reactions. The angular,
    spectrum and multiplicity covariances stay the evaluation's own.

    Parameters
    ----------
    path
        The group matrix.
    za
        1000 Z + A of the evaluation.
    present
        The MTs the evaluation has a cross section for.
    own
        The evaluation's covariance suite, or ``None`` if it has none.
    isomer
        The number of the isomer, 0 for the ground state.

    Returns
    -------
    (CovarianceSuite, dict)
        The suite, and what was read: ``format``, ``groups``, ``energyRange`` (eV),
        ``reactions`` (the MTs taken), ``leftOut`` (the MTs of the matrix the evaluation
        does not have) and ``warning`` (a text or ``None``).

    Raises
    ------
    FileNotFoundError, ValueError
        As :func:`readGroupCovariance`; and ``ValueError`` if the matrix is not for this
        nuclide or for none of its reactions.
    """
    import dataclasses

    from kika.endf.model_adapter.covariances import _matrixForm, reactionHref
    from kika.nuclear_data.model.covariances import (CovarianceSection, CovarianceSuite,
                                                     DataLink)
    from kika.nuclear_data.model.provenance import EndfProvenance
    from kika.sampling.cross_section_sums import unstatedClaims
    from kika.sampling.model_blocks import _is_endf_mf

    covariance, kind = readGroupCovariance(path)
    name, za = Path(path).name, int(za)
    edges = _boundariesEV(covariance)
    there = (_nuclideIn(covariance, za + 300 + 100 * int(isomer)) if isomer
             else _nuclideIn(covariance, za))
    if there is None:
        stated = ", ".join(str(z) for z in sorted(covariance.isotopes))
        raise ValueError(f"{name} states no covariance for the evaluation being perturbed "
                         f"(ZA {za}): it is for {stated}")
    warning = None
    if isomer and there == za:
        warning = (f"the evaluation is of an isomer and {name} names ZA {za}, which does not "
                   f"say which state it is for")
    blocks = _statedBlocks(covariance, there)
    # MT451 to 459 are neutrons per fission; 251 and 1018 are a mean cosine and a spectrum.
    claimed = {mt for pair in blocks for mt in pair}
    crossSections = {mt for mt in claimed if mt <= 891 and mt != 251 and not 451 <= mt <= 459}
    absent = set(unstatedClaims(crossSections, present)) | (claimed - crossSections)
    taken = sorted(mt for mt in claimed - absent
                   if (mt, mt) in blocks and np.any(np.diag(blocks[mt, mt]) > 0.0))
    if not taken:
        raise ValueError(f"{name} states no covariance for a cross section of the evaluation")

    def link(mt):
        return DataLink(href=reactionHref(mt), ENDF_MFMT=f"33/{mt}")

    sections = [s for s in (getattr(own, "covarianceSections", None) or [])
                if not any(side is not None and _is_endf_mf(side, 33)
                           for side in (s.rowData, s.columnData))]
    for (row, col), block in blocks.items():
        if row in taken and col in taken:
            sections.append(CovarianceSection(
                label=f"group-MF33-MT{row}" + ("" if row == col else f"-MT{col}"),
                rowData=link(row), columnData=None if row == col else link(col),
                form=_matrixForm(block, edges, True), crossTerm=row != col,
                provenance=EndfProvenance(za=za)))
    suite = (dataclasses.replace(own, covarianceSections=sections) if own is not None
             else CovarianceSuite(covarianceSections=sections))
    return suite, {"format": kind, "groups": len(edges) - 1,
                   "energyRange": (float(edges[0]), float(edges[-1])),
                   "reactions": taken, "leftOut": sorted(absent), "warning": warning}


# ----------------------------------------------------------------------
# The run
# ----------------------------------------------------------------------

def _thresholds(source, targets: Mapping[int, Sequence[int]]) -> Dict[int, float]:
    """The energy (eV) where each drawn reaction opens, for those closed at the first energy."""
    grid = next((g for g in source.grids if g.label != "0K"), source.grids[0])
    out = {}
    for mt, leaves in targets.items():
        opens = []
        for leaf in leaves:
            start, values = grid.sigma.get(leaf, (0, np.empty(0)))
            positive = np.flatnonzero(values > 0.0)
            if positive.size:
                opens.append(start + int(positive[0]))
        if opens and min(opens) > 0:
            out[mt] = float(grid.energies[min(opens)])
    return out


def _repair(blocks, index, conditioningPlan, thresholds, maxRelativeStd, log, labels, outputDir):
    """Condition the block: the repairs of a group matrix first, then the pre-flight's.

    The plan written holds the steps of both.
    """
    from kika.cov.conditioning import ConditioningPlan

    (key, sigma), = blocks
    if conditioningPlan is not None:
        return _condition([(key, _log1p(sigma))], index, conditioningPlan, log, labels,
                          stated={key: sigma}, outputDir=outputDir)
    repaired, records, steps = _groupRepairs(key, sigma, index, thresholds, maxRelativeStd,
                                             log, labels)
    out, plan, report, applied, mode, attribution = _condition(
        [(key, repaired)], index, None, log, labels, stated={key: np.expm1(repaired)},
        outputDir=outputDir)
    plan = ConditioningPlan(steps=tuple(steps) + tuple(plan.steps), notes=tuple(plan.notes))
    return out, plan, report, tuple(records) + tuple(applied), mode, attribution


def _groupRepairs(key, sigma, index, thresholds, maxRelativeStd, log, labels):
    """``(log1p of the repaired matrix, records, steps)``: what averaging over groups needs.

    It leaves variances that the evaluation does not state, above all
    in the group a threshold falls in. :func:`~kika.sampling.multigroup_draw.shipped_repair_plan`
    finds them.
    """
    from kika.cov.conditioning import (CORRELATION_ROUNDOFF, ConditioningPlan, PlanStep,
                                       _bound_log_domain, _worst_correlation, apply_plan,
                                       block_key_text)
    from kika.sampling.multigroup_draw import shipped_repair_plan

    drawn = [(key, _log1p(sigma))]
    meta = index[key]
    component = meta["components"][0]
    repaired, records, steps = drawn, [], []

    def repair(step):
        nonlocal repaired
        after, (record,) = apply_plan(repaired, ConditioningPlan(steps=(step,)))
        if np.array_equal(after[0][1], repaired[0][1]):
            return
        repaired = after
        steps.append(step)
        records.append(record)
        log.event("conditioned", record["remedy"], subject=labels[record["block"]],
                  block=record["block"], remedy=record["remedy"], changed=True,
                  reason=record["reason"], n_rows_removed=record["n_rows_removed"],
                  stated_diagonal_max_relative_change=record.get(
                      "stated_diagonal_max_relative_change"),
                  frobenius_relative_change=record.get("frobenius_relative_change"))

    _filled, below = _bound_log_domain(drawn[0][1], sigma)
    # `bounded_log` limits every correlation, so it must not hide one the file states above 1.
    if below is not None and _worst_correlation(sigma) - 1.0 <= CORRELATION_ROUNDOFF:
        text = block_key_text(key)
        log.event("inspected", f"log_domain: {_boundedText(below, meta, sigma)}",
                  subject=labels[text], block=text, level="warning", check="log_domain",
                  severity=below.severity, n_below=below.evidence["n_below"],
                  entries=_boundedEntries(below, meta, sigma))
        repair(PlanStep(key, "bounded_log", reason=below.summary))
    else:
        _refuseOutOfLog(drawn, index, {key: sigma}, labels, log)
    first = shipped_repair_plan(
        repaired[0][1], key=key, pairs=[(c.za, c.mt) for c in meta["components"]],
        stride=meta["stride"], bins=meta["grids"][component], space="log",
        max_relative_std=maxRelativeStd, mt_thresholds=thresholds)
    for step in first.steps:
        repair(step)
    return repaired[0][1], records, steps


def _log1p(sigma):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.log1p(np.asarray(sigma, dtype=float))


@_recordsItsEnd
def perturbProcessed(source, covariance, reactions: Optional[Sequence[int]] = None,
                     nSamples: int = 1, *, seed: int = 0,
                     independentNuclides: bool = False, outputDir=None,
                     energyRanges: Optional[Sequence[Tuple[float, float]]] = None,
                     labelPrefix: str = "realization",
                     decompositionMethod: str = "svd", samplingMethod: str = "sobol",
                     conditioningPlan=None, maxRelativeStd: Optional[float] = 3.0,
                     nullTol: Optional[float] = None, onMissing: str = "raise",
                     dryRun: bool = False, writeFactors: bool = True,
                     writeSets: bool = False, baseIndex=None, indexDir=None,
                     continueIndex: bool = False,
                     sumPartials: Optional[Mapping[int, Optional[Sequence[int]]]] = None,
                     runLog=None, logger=None) -> RunResult:
    """Draw *nSamples* realisations of a processed file's cross sections and write each one out.

    *source* is an ACE table or an OpenMC HDF5 file of incident neutrons and
    *covariance* a group matrix. The run draws one factor per reaction and group, from
    a log-normal law of mean 1 that has the relative covariance of the matrix, and
    multiplies every cross-section value by the factor of the group its energy is in.
    Energies outside the groups keep their value. A reaction that the file states as
    the sum of others (MT1, MT4, MT101, MT103 and the rest) moves by what its partials
    moved. Every temperature of an HDF5 file takes the same factors, and so does its
    0 K elastic.

    The covariance of a sum is used where no reaction under it has a covariance of its
    own: it moves all the partials of the sum that the file holds by one factor. Where
    one has, the sum moves with them and its own covariance is not used.

    Only cross sections are perturbed. Angular and energy distributions, multiplicities,
    heating, photon and gas production stay as the file states them. Probability tables of the unresolved
    range that are factors on the cross sections follow them; tables that hold cross
    sections have their elastic, fission and capture multiplied, and their total moved
    by the same amount.

    A run with an *outputDir* writes the layout of
    :func:`~kika.sampling.model_perturbation.perturbFromModel` (``NNNN`` is the sample
    number from 0)::

        <outputDir>/NNNN/ace/<source name>         and <source name>.xsdir beside it
        <outputDir>/NNNN/hdf5/<source name>
        <outputDir>/NNNN/perturbation.json         with writeSets
        <outputDir>/factors.parquet                with writeFactors
        <outputDir>/conditioning_plan.json         unless conditioningPlan=False
        <outputDir>/run.log.jsonl, report.html, run_metadata.json
        <indexDir>/<stem>_NNNN<suffix>             with baseIndex

    Parameters
    ----------
    source
        The file to perturb.
    covariance
        A COVFIL, COVERX or BOXER file that states the nuclide of *source*. It may
        state others, which are not used.
    reactions
        The MTs to perturb. ``None`` (the default) is every cross section the matrix
        states and the file holds. A sum that the matrix decomposes stands for the
        reactions that decompose it.
    nSamples, seed
        The number of realisations and the base seed. The draw is seeded with *seed*
        plus the ZA. A nuclide takes the same factors at every temperature it is stored
        at, whatever the format, when the same reactions are drawn and repaired alike.
    independentNuclides
        As in :func:`~kika.sampling.model_perturbation.perturbFromModel`: ``True`` when
        the samples of several nuclides are to be used together. The ZA in the seed is
        not enough for that with ``samplingMethod="sobol"``.
    outputDir
        The run directory, created when missing. ``None`` writes nothing.
    energyRanges
        ``(lowest, highest)`` windows in eV. The groups that overlap none keep factor 1;
        one that overlaps is perturbed whole. ``None`` perturbs every group.
    labelPrefix
        The prefix of the sample labels.
    decompositionMethod, samplingMethod, nullTol
        As in ``perturbFromModel``.
    conditioningPlan
        ``None`` (default): the variances that group averaging inflates are brought back (the group
        a threshold falls in, and any group 1000 times above the median of its
        reaction), the standard deviations are capped at *maxRelativeStd*, and then the
        pre-flight repairs what stops the matrix from being drawn. ``False`` draws the
        matrix as stated. A plan, a dict of one or the path of its JSON is applied as given.
    maxRelativeStd
        The largest relative standard deviation drawn (3.0 is 300 %), when
        *conditioningPlan* is ``None``. ``None`` sets no limit.
    onMissing
        ``"raise"`` (default) refuses an MT of *reactions* that the matrix does not
        state or the file does not hold; ``"skip"`` records it and perturbs the rest.
    dryRun
        Everything but the files of the samples.
    writeFactors, writeSets
        As in ``perturbFromModel``.
    baseIndex
        A library index to write a copy of for every sample, with the entry of this table pointing at the
        perturbed file: an ``xsdir`` for ACE, a ``cross_sections.xml`` (or
        the folder that holds it) for HDF5.
    indexDir
        Where those copies go; *outputDir* by default. Runs of several nuclides give the
        same folder and *continueIndex* to get one index per sample with all of them.
    continueIndex
        Start from the index already in *indexDir* when there is one, and not from *baseIndex*.
    sumPartials
        Which partials the covariance of a sum moves: ``{4: None}`` for all those of MT4, in
        place of the covariances they have, and ``{4: [51, 52]}`` for those two. As in
        ``perturbFromModel``.
    runLog, logger
        As in ``perturbFromModel``.

    Returns
    -------
    RunResult
        As ``perturbFromModel`` returns it. ``samples[i]["files"]`` has the key
        ``"ace"`` (a list of one path) or ``"hdf5"`` (a dict with ``"h5"`` and, with a
        *baseIndex*, ``"cross_sections"``), and ``"xsdir"`` with a *baseIndex* of ACE.

    Raises
    ------
    FileNotFoundError
        If *source*, *covariance* or *baseIndex* does not exist.
    ValueError
        If a file is not of the formats above, the matrix does not state the nuclide,
        nothing that is asked for can be perturbed, a reaction is missing under
        ``onMissing="raise"``, a relative covariance is -1 or below, or an option is not
        one of those listed.
    """
    from kika.cov.conditioning import block_key_text
    from kika.sampling.run_log import RunLog

    if onMissing not in ("raise", "skip"):
        raise ValueError(f"onMissing must be 'raise' or 'skip', got {onMissing!r}")
    if int(nSamples) < 1:
        raise ValueError(f"nSamples must be at least 1, got {nSamples}")
    if reactions is not None and not list(reactions):
        raise ValueError("reactions names none: pass None for every one the matrix states")
    source, covariance = Path(source), Path(covariance)
    outputDir = Path(outputDir) if outputDir is not None else None
    if baseIndex is not None and not Path(baseIndex).exists():
        raise FileNotFoundError(f"library index not found: {baseIndex}")
    log = runLog if runLog is not None else RunLog(logger=logger, label=labelPrefix)
    log.event("started", f"perturbProcessed: {nSamples} sample(s), seed {seed}",
              nSamples=nSamples, seed=seed, independentNuclides=bool(independentNuclides),
              space="log", processed=True,
              decompositionMethod=decompositionMethod, samplingMethod=samplingMethod,
              dryRun=dryRun, formats=[], source=str(source), covarianceSource=str(covariance),
              outputDir=str(outputDir) if outputDir is not None else None,
              sumPartials=({str(total): None if mts is None else [int(mt) for mt in mts]
                            for total, mts in sumPartials.items()} if sumPartials else None),
              kikaVersion=_kikaVersion())

    with log.timed("read", "processed file and group covariance", subject=source.name) as info:
        table = _openSource(source)
        matrix, kind = readGroupCovariance(covariance)
        log.events[0].payload["formats"] = [table.format]
        edges = _boundariesEV(matrix)
        za, stated, statedBlocks, isomer = _matched(table, matrix, covariance.name)
        info.update(format=table.format, covarianceFormat=kind, groups=len(edges) - 1,
                    evaluation={"file": source.name, "path": str(source), "za": table.za,
                                "nuclide": table.name})
    try:
        return _run(table, za, stated, statedBlocks, edges, isomer, reactions, sumPartials, nSamples, seed,
                    independentNuclides, outputDir, energyRanges, labelPrefix, decompositionMethod, samplingMethod,
                    conditioningPlan, maxRelativeStd, nullTol, onMissing, dryRun, writeFactors,
                    writeSets, baseIndex, indexDir, continueIndex, log, covariance, kind,
                    block_key_text)
    finally:
        table.close()


def _run(table, za, stated, statedBlocks, edges, isomer, reactions, sumPartials, nSamples, seed,
         independentNuclides, outputDir, energyRanges, labelPrefix, decompositionMethod, samplingMethod, conditioningPlan,
         maxRelativeStd, nullTol, onMissing, dryRun, writeFactors, writeSets, baseIndex,
         indexDir, continueIndex, log, covariance, kind, keyText) -> RunResult:
    log.stage = "request"
    notes: List[str] = []

    def warn(text, code):
        notes.append(text)
        log.warning(text, subject="covariance", code=code)

    def note(text, code):
        notes.append(text)
        log.note(text, code=code)

    if isomer:
        warn(isomer, "isomer_covariance")
    present = {mt for grid in table.grids for mt in grid.sigma}
    partials, problems = resolveSumPartials(sumPartials, [mt for mt in stated if stated[mt]], present)
    if problems and onMissing == "raise":
        raise ValueError("; ".join(problems) + ". Drop them from sumPartials, or pass "
                         "onMissing='skip'")
    for text in problems:
        warn(f"{text}; not done", "sum_partials")
    choice = _choose(stated, present, reactions, partials)
    if choice.missing:
        text = (f"MT{', MT'.join(str(mt) for mt in choice.missing)}: asked for, and "
                f"{covariance.name} states no cross-section covariance that reaches "
                f"{'it' if len(choice.missing) == 1 else 'them'} in {table.path.name}")
        if onMissing == "raise":
            raise ValueError(f"{text}. Drop them from the request, or pass onMissing='skip'")
        warn(f"{text}. Not perturbed", "not_in_evaluation")
    if not choice.targets:
        raise ValueError(f"nothing to perturb: no cross-section covariance of {covariance.name} "
                         f"is for a reaction of {table.path.name}")
    for text in choice.notes:
        note(text, "sum_block")
    for mt, leaves in choice.targets.items():
        if leaves != [mt] and mt not in partials:
            note(f"MT{mt} is a sum: its covariance moves its {len(leaves)} partial(s) by the "
                 f"same factor", "sum_block")
    highest = max(grid.energies[-1] for grid in table.grids)
    if highest > edges[-1] * (1.0 + _EDGE_TOLERANCE):
        note(f"the groups of the matrix end at {edges[-1] / 1e6:.4g} MeV and the file at "
             f"{highest / 1e6:.4g} MeV: above the groups nothing is perturbed", "group_range")
    note(_NOT_REDONE[table.format], "not_redone")
    log.event("request", "cross sections of MT" + ", MT".join(str(mt) for mt in choice.targets),
              request={"33": sorted(choice.targets)}, onMissing=onMissing)

    with log.timed("assembled", "assembled the covariance block") as info:
        drawn = set(choice.targets)
        entries = [(ComponentKey(table.za, 33, row), ComponentKey(table.za, 33, col), block,
                    edges, edges) for (row, col), block in statedBlocks.items()
                   if row in drawn and col in drawn]
        blocks, index = assembleRequest(entries)
        description = describeRequest(entries)
        info["groups"] = len(blocks)
    (key, sigma), = blocks
    meta = index[key]
    labels = {keyText(key): _blockLabel(key, meta)}
    log.event("assembled", f"{meta['dimension']}x{meta['dimension']}, "
              f"{len(meta['components'])} component(s)", subject=labels[keyText(key)],
              block=keyText(key), dimension=meta["dimension"], stride=meta["stride"],
              union=meta["union"], quantities=list(meta["quantities"]),
              components=[c.describe() for c in meta["components"]])

    repaired, plan, report, applied, mode, attribution = _repair(
        blocks, index, conditioningPlan, _thresholds(table, choice.targets), maxRelativeStd,
        log, labels, outputDir)

    with log.timed("drawn", f"drew {nSamples} sample(s)"):
        samples, diagnostics = _drawEverything(
            repaired, index, nSamples,
            seed=int(seed) if independentNuclides else int(seed) + table.za,
            stream=_streamOf(table) if independentNuclides else None, space="log",
            decompositionMethod=decompositionMethod, samplingMethod=samplingMethod,
            psdMethod="none", nullTol=nullTol, logger=None, inDrawSpace=True,
            # One matrix comes in several formats, rounded differently in each.
            stable=True)
        _pinRemovedRows(samples, index, plan)
        # A group with no variance comes out of the decomposition with rounding in it.
        samples[key][:, np.diag(repaired[0][1]) == 0.0] = 1.0
        if energyRanges is not None:
            inside = [any(low < hi and high > lo for lo, hi in energyRanges)
                      for low, high in zip(edges[:-1], edges[1:])]
            samples[key][:, ~np.tile(inside, len(meta["components"]))] = 1.0
        _refuseNonPositiveFactors(samples, index)
    diagnostic = diagnostics[key]
    log.event("drawn", f"rank {diagnostic['rank']} of {diagnostic['n']}",
              subject=labels[keyText(key)], block=keyText(key),
              **{k: v for k, v in diagnostic.items() if isinstance(v, (int, float, str, bool))})

    if outputDir is not None:
        outputDir.mkdir(parents=True, exist_ok=True)
    result = RunResult(label=labelPrefix, outputDir=outputDir, index=index, grouping="mf",
                       description=description, diagnostics=diagnostics, notes=notes,
                       conditioningPlan=plan, conditioning=tuple(applied), conditioningMode=mode,
                       report=report, log=log, dryRun=dryRun, attribution=attribution,
                       request={33: sorted(choice.targets)}, sourceFormat=table.format)

    for number in range(nSamples):
        label = f"{labelPrefix}-{number:04d}"
        pset = PerturbationSet.fromDraw(
            {key: samples[key][number]}, index, label=label,
            provenance={"seed": int(seed), "sample": number, "space": "log",
                        "source": str(table.path), "sourceFormat": table.format,
                        "covariance": str(covariance)})
        factorsOf = {leaf: np.asarray(pset.factors[component], dtype=float)
                     for component in pset.components()
                     for leaf in choice.targets[component.mt]}
        moved: Set[int] = set()
        with log.timed("applied", label, sample=number) as info:
            if dryRun or outputDir is None:
                for grid in table.grids:
                    for mt, values in grid.perturbed(factorsOf, edges).items():
                        moved.add(mt)
                        if not np.all(np.isfinite(values)):
                            raise ValueError(f"MT{mt} is not finite in {label}")
            else:
                moved = set(factorsOf) | {mt for mt in MF3_SUM_ORDER if mt in present
                                          and set(_leaves(mt, present)) & set(factorsOf)}
            components = [ComponentKey(table.za, 33, mt) for mt in sorted(moved)]
            info["components"] = [c.describe() for c in components]
        _checkRealisation(pset, log, number)
        files: Dict[str, Any] = {}
        if outputDir is not None and not dryRun:
            folder = outputDir / f"{number:04d}"
            with log.timed("emitted", table.format, subject=table.format, sample=number) as info:
                written = table.write(folder, factorsOf, edges)
                info.update(path=str(written["path"]), bytes=written["bytes"])
            files[table.format] = ([written["path"]] if table.format == "ace"
                                   else {"h5": written["path"]})
            if baseIndex is not None:
                target = _indexPath(Path(baseIndex), Path(indexDir or outputDir), number)
                start = target if continueIndex and target.is_file() else Path(baseIndex)
                table.index(start, target, written["path"])
                if table.format == "ace":
                    files["xsdir"] = target
                else:
                    files["hdf5"]["cross_sections"] = target
            if writeSets:
                files["perturbation-set"] = pset.write(folder / "perturbation.json")
        result.samples.append({"label": label, "set": pset, "files": files,
                               "applied": {c: {} for c in components}, "ace": []})

    if outputDir is not None:
        if writeFactors:
            with log.timed("written", "factors table", subject="factors.parquet") as info:
                path, _same = writeFactorsTable([s["set"] for s in result.samples], outputDir)
                result.files["factors"] = path
                info["bytes"] = path.stat().st_size
        if plan is not None:
            path = plan.write(outputDir / "conditioning_plan.json")
            result.files["conditioning-plan"] = path
            log.event("written", "conditioning plan", subject=path.name, mode=mode)
    log.event("finished", f"{'dry run' if dryRun else 'run'} complete: {nSamples} sample(s)",
              seconds=log.elapsed, dryRun=dryRun, nProblems=len(log.problems()))
    if outputDir is not None:
        result.files.update(log=outputDir / "run.log.jsonl", report=outputDir / "report.html",
                            metadata=outputDir / "run_metadata.json")
        _writeRunMetadata(result, outputDir, None, None, table.path,
                          {33: sorted(reactions) if reactions is not None else None}, seed, "log",
                          independentNuclides=independentNuclides,
                          sumBlocks={"partials": {str(mt): list(mts) for mt, mts in partials.items()}}
                          if partials else None)
        log.write(outputDir)
    return result


def _streamOf(table) -> int:
    """The stream of a file's nuclide; ACE writes isomer *m* as A + 300 + 100 m."""
    za, isomer = table.za, int(getattr(table, "metastable", 0))
    if za % 1000 > 300:
        # The m that leaves the mass number nearest to the nuclides of that Z.
        z, a = divmod(za, 1000)
        usual = z * (2.0 + 0.006 * z)
        isomer = min(range(1, 5), key=lambda m: abs(a - 300 - 100 * m - usual))
        za -= 300 + 100 * isomer
    return nuclideStream(za, isomer)


def _indexPath(baseline: Path, folder: Path, number: int) -> Path:
    if baseline.is_dir():
        baseline = baseline / "cross_sections.xml"
    return folder / f"{baseline.stem}_{number:04d}{baseline.suffix}"
