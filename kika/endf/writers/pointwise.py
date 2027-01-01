"""A material whose cross sections are already pointwise, as ENDF-6 records.

Two users: the PENDF of a suite read from an ACE table or an OpenMC file
(:func:`writeProcessedPendf`), and the tape :mod:`kika.g4ndl.endf_tape` makes of
a G4NDL isotope. Both state LRP=2 (the resonances are in MF3) and an MF2/151
with one LRU=0 range, as RECONR does; the files they come from hold no
scattering radius, so AP is 0.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from kika._records import (ENDF_FORMAT_FLOAT, ENDF_FORMAT_INT, format_endf_data_line, format_endf_data_lines,
                           round_to_precise_endf_field)
from kika.endf.utils import (format_endf_fend_record, format_endf_mend_record, format_endf_send_record,
                             format_endf_tend_record, format_tab1, format_tab2)

__all__ = ["SectionText", "materialHead", "joinSections", "fieldTable", "seriesQM", "writeProcessedPendf"]

LINLIN = 2
_CONT = [ENDF_FORMAT_FLOAT] * 2 + [ENDF_FORMAT_INT] * 4

#: The ground-state MT of each discrete series, by the range its levels and continuum take.
_SERIES = {600: range(600, 650), 650: range(650, 700), 700: range(700, 750), 750: range(750, 800),
           800: range(800, 850), 875: range(875, 892)}

#: Sums a PENDF does not carry: RECONR rebuilds them or leaves them out. 901 is OpenMC's own.
_NOT_ON_A_PENDF = (3, 27, 101, 901)

#: Two neighbours of a processed grid closer than this (relative) are the two sides of a step.
STEP = 1.0e-10


class SectionText:
    """One MF/MT section written record by record."""

    def __init__(self, mat: int, mf: int, mt: int):
        self.mat, self.mf, self.mt = mat, mf, mt
        self.lines: List[str] = []

    def cont(self, c1=0.0, c2=0.0, l1=0, l2=0, n1=0, n2=0) -> None:
        self.lines.append(format_endf_data_line([float(c1), float(c2), int(l1), int(l2), int(n1), int(n2)],
                                                self.mat, self.mf, self.mt, len(self.lines) + 1, formats=list(_CONT)))

    def text(self, words: str) -> None:
        self.lines.append(f"{words[:66]:<66}{self.mat:4d}{self.mf:2d}{self.mt:3d}{len(self.lines) + 1:5d}")

    def listed(self, c1, c2, l1, l2, n2, values) -> None:
        values = [float(v) for v in values]
        self.cont(c1, c2, l1, l2, len(values), n2)
        if values:
            self.lines += format_endf_data_lines(values, self.mat, self.mf, self.mt, len(self.lines) + 1)

    def tab1(self, x, y, pairs=None, c1=0.0, c2=0.0, l1=0, l2=0) -> None:
        pairs = pairs or [(len(x), LINLIN)]
        lines, _ = format_tab1(float(c1), float(c2), int(l1), int(l2), pairs, [float(v) for v in x],
                               [float(v) for v in y], self.mat, self.mf, self.mt, len(self.lines) + 1)
        self.lines += lines

    def tab2(self, pairs, nz, c1=0.0, c2=0.0, l1=0, l2=0) -> None:
        lines, _ = format_tab2(float(c1), float(c2), int(l1), int(l2), pairs, int(nz), self.mat, self.mf, self.mt,
                               len(self.lines) + 1)
        self.lines += lines

    @property
    def key(self) -> Tuple[int, int]:
        return self.mf, self.mt

    def closed(self) -> List[str]:
        return self.lines + [format_endf_send_record(self.mat, self.mf)]


#: NLIB of a library ENDF-102 does not number. Not -1: a negative N1 there is how NJOY marks a group tape.
NLIB_UNKNOWN = 99


def materialHead(mat, za, awr, *, temperature, emax, fissile, library, liso=0, words=(), elow=1.0e-5,
                 lrp=2) -> List[SectionText]:
    """MF1/451 (its directory still empty) and MF2/151 of a pointwise material."""
    from kika.endf.model_adapter.mf1_header import nlibFromLibrary
    from kika.nuclear_data.model import pidFromZA

    nlib = nlibFromLibrary(library)
    head = SectionText(mat, 1, 451)
    head.cont(za, awr, lrp, int(fissile), NLIB_UNKNOWN if nlib is None or nlib < 0 else nlib, 0)
    head.cont(0.0, 0.0, liso, liso, 0, 6)
    head.cont(1.0, emax, 0, 0, 10, 0)
    symbol = "".join(c for c in pidFromZA(int(za)).split("_")[0] if c.isalpha())
    words = [f"{int(za) // 1000:3d}-{symbol:<2}-{int(za) % 1000:3d}", *words]
    head.cont(temperature, 0.0, 0, 0, len(words), 0)
    for line in words:
        head.text(line)
    radius = SectionText(mat, 2, 151)
    radius.cont(za, awr, 0, 0, 1, 0)
    radius.cont(za, 1.0, 0, 0, 1, 0)
    radius.cont(elow, emax, 0, 0, 0, 0)
    radius.cont(0.0, 0.0, 0, 0, 0, 0)
    return [head, radius]


def joinSections(sections, mat: int) -> List[str]:
    """The lines of one material, SEND, FEND and MEND included."""
    lines, previous = [], None
    for section in sorted(sections, key=lambda s: s.key):
        if previous is not None and section.mf != previous:
            lines.append(format_endf_fend_record(mat))
        lines += section.closed()
        previous = section.mf
    return lines + [format_endf_fend_record(mat), format_endf_mend_record()]


def fieldTable(x, y) -> Tuple[np.ndarray, np.ndarray]:
    """A lin-lin table at energies an ENDF field holds. The two sides of a step, which a
    processed grid states as neighbouring numbers, become one energy given twice."""
    from .assemble import _merge_rounded_knots

    x, y = np.array(x, dtype=float), np.array(y, dtype=float)
    near = np.diff(x) <= STEP * x[1:]
    alone = near & ~np.r_[False, near[:-1]] & ~np.r_[near[1:], False]
    sides = np.flatnonzero(alone)
    x[sides] = x[sides + 1]
    rounded = np.asarray(round_to_precise_endf_field(x), dtype=float)
    return _merge_rounded_knots(x, y, rounded)


def seriesQM(mt: int, qi: float, qs: Dict[int, float]) -> float:
    """QM of a reaction whose source states QI alone: the Q to the residual's ground state."""
    if mt == 4 or 50 <= mt <= 91:
        return 0.0
    for ground, levels in _SERIES.items():
        if mt in levels:
            return qs.get(ground, qi)
    return qi


def _tables(suite, label: str, report, sums: Sequence[int] = ()) -> Dict[int, Tuple[np.ndarray, np.ndarray, float]]:
    """``{MT: (x, y, QI)}`` of the *label* cross sections, MT1 summed when the file has none."""
    from kika._constants import mf3SumComponents
    from kika.nuclear_data.model import Regions1d, XYs1d

    out, left = {}, set()
    for reaction in [*suite.reactions, *suite.fissionComponents, *suite.sums, *suite.productions]:
        mt = reaction.ENDF_MT
        form = reaction.crossSection.get(label) if reaction.crossSection is not None else None
        if form is None or not isinstance(form, (XYs1d, Regions1d)):
            continue
        if mt is None or mt in _NOT_ON_A_PENDF or mt >= 900:
            left.add(mt)
            continue
        if mt in out:
            continue
        x, y, pairs = form.toEndfRegions()
        if {int(code) for _, code in pairs} != {LINLIN}:
            raise ValueError(f"MT{mt} is not lin-lin, which a PENDF is")
        q = getattr(getattr(reaction.outputChannel, "Q", None), "value", None)
        out[int(mt)] = np.asarray(x, dtype=float), np.asarray(y, dtype=float), 0.0 if q is None else float(q)
    present = set(out)
    if 4 not in out and present & set(range(50, 92)):
        out[4] = *_summed(out, present & set(range(50, 92))), 0.0
        report.approximated("MT4 is the sum of its levels, which is all the file states", routine=True)
    if 1 not in out:
        # OpenMC's file leaves the total to its reader.
        parts = {mt for mt in out if mt < 200 or 600 <= mt < 900}
        out[1] = *_summed(out, {mt for mt in parts if not set(mf3SumComponents(mt, parts))}), 0.0
        report.approximated("MT1 is the sum of the reactions: an OpenMC file does not state the total")
    for mt in sorted(set(sums) - set(out), reverse=True):  # the inner sums first: MT27 before MT3
        if parts := mf3SumComponents(mt, set(out)):
            out[mt] = *_summed(out, parts), 0.0
            report.approximated(f"MT{mt} is the sum of its parts", routine=True)
    for total, levels in {4: range(50, 92), 103: _SERIES[600], 104: _SERIES[650], 105: _SERIES[700],
                          106: _SERIES[750], 107: _SERIES[800], 16: _SERIES[875]}.items():
        # A sum's Q is that of its lowest level, where the source states none for the sum.
        lowest = min((mt for mt in levels if mt in out), default=None)
        if total in out and lowest is not None and out[total][2] == 0.0:
            out[total] = *out[total][:2], out[lowest][2]
    if left - {None, 101}:
        report.warn(f"MT{sorted(left - {None, 101})} not written: a PENDF has no section for them", routine=True)
    return out


def _summed(tables, mts) -> Tuple[np.ndarray, np.ndarray]:
    """Lin-lin tables added on the energies of them all. An energy given twice in one, a step, stays twice."""
    grid = np.unique(np.concatenate([tables[mt][0] for mt in mts]))
    below, above = np.zeros(len(grid)), np.zeros(len(grid))
    for mt in mts:
        x, y = tables[mt][0], tables[mt][1]
        within = (grid >= x[0]) & (grid <= x[-1])
        value = np.interp(grid, x, y)
        first, last = np.searchsorted(x, grid, "left"), np.searchsorted(x, grid, "right") - 1
        knot = within & (last > first)
        below += np.where(within, np.where(knot, y[np.minimum(first, len(y) - 1)], value), 0.0)
        above += np.where(within, np.where(knot, y[last], value), 0.0)
    step = below != above
    order = np.argsort(np.r_[np.arange(len(grid)), np.flatnonzero(step) + 0.5], kind="stable")
    return np.r_[grid, grid[step]][order], np.r_[below, above[step]][order]


def _kelvin(style) -> float:
    """The style's temperature. A table's kT has five figures, so the tenth of a kelvin it was made from is taken."""
    from kika.hdf5.names import K_BOLTZMANN

    if style.temperature is None:
        return 0.0
    stated = style.temperature
    kT = float(stated.value) if stated.unit == "eV/k" else float(stated.convertedTo("K").value) * K_BOLTZMANN
    kelvin = kT / K_BOLTZMANN
    near = round(kelvin, 1)
    return near if abs(near * K_BOLTZMANN - kT) <= 0.6e-4 * kT else float(f"{kelvin:.6g}")


def writeProcessedPendf(suite, path, temperatures: Optional[Sequence[float]] = None, *, mat: Optional[int] = None,
                        report=None, sums: Sequence[int] = ()):
    """The cross sections of a processed suite (read from ACE or OpenMC HDF5) as a PENDF.

    One material per temperature, in increasing order: MF1/451 (LRP=2), MF2/151
    with no scattering radius (these files do not state it), MF2/153 when the
    suite has unresolved-resonance tables, and MF3 lin-lin with the reactions
    the file has, heating (MT301), damage (MT444) and gas production included.
    Energies are rounded to the ENDF field. The file is read back and compared
    before it replaces *path*.

    Parameters
    ----------
    suite
        A neutron suite with ``heated_<T>`` cross sections, or 0 K ones (``recon``).
    path
        The PENDF.
    temperatures
        Which of the suite's temperatures, in kelvin (one number or several);
        all by default.
    mat
        The ENDF material number; ENDF-6's table gives it by default.
    sums
        MT numbers of sums (MT3, MT27) to write as the sum of their parts where the suite does not hold them.

    Returns
    -------
    ConversionReport
        What the PENDF does not hold.
    """
    from kika.nuclear_data.model import ConversionReport, CrossSectionReconstructed, Heated
    from kika.nuclear_data.model.endf_conversion import matFromRule, matFromTable
    from kika.nuclear_data.model.pops import zaFromPid
    from .update_directory import rebuild_mf1_directory_lines

    report = report if report is not None else ConversionReport()
    if getattr(suite, "interaction", None) == "thermalNeutronScatteringLaw" or suite.projectile != "n":
        raise ValueError("a PENDF of incident-neutron data only")
    styles = {}
    for style in suite.styles:
        if isinstance(style, (Heated, CrossSectionReconstructed)):
            kelvin = _kelvin(style) if isinstance(style, Heated) else 0.0
            # OpenMC's 0 K group is the elastic alone, for the resonance upscattering of its free gas.
            if sum(style.label in r.crossSection for r in suite.reactions if r.crossSection is not None) > 1:
                styles[kelvin] = style.label
            else:
                report.warn(f"{kelvin:g} K: the file states the elastic alone at it, so it is not written", routine=True)
    wanted = sorted(styles) if temperatures is None else _chosen(np.atleast_1d(temperatures), styles)
    if not wanted:
        raise ValueError("the suite has no processed cross sections to write as a PENDF; process the evaluation "
                         "with kika.process")
    mat = mat or matFromTable(suite) or matFromRule(suite)
    if not mat:
        raise ValueError(f"no ENDF MAT for the target {suite.target!r}: pass mat=")
    za = zaFromPid(suite.target)
    awr, liso = _massRatio(suite), _isomer(suite)
    library = next((s.library for s in suite.styles if getattr(s, "library", None)), None)

    materials, meant, unresolved = [], [], False
    for kelvin in wanted:
        tables = _tables(suite, styles[kelvin], report, sums)
        qs = {mt: q for mt, (_, _, q) in tables.items()}
        written = {mt: fieldTable(x, y) for mt, (x, y, _) in tables.items()}
        sections = materialHead(mat, za, awr, temperature=kelvin, emax=max(x[-1] for x, _ in written.values()),
                                fissile=18 in tables, library=library, liso=liso, elow=written[1][0][0],
                                words=[f"Pointwise data at {kelvin:g} K written by KIKA", *([library] if library else [])])
        urr = _probabilityTables(suite, styles[kelvin])
        if urr is not None:
            sections.append(_mt153(urr, kelvin, mat, za, awr))
            unresolved = True
        for mt, (x, y) in written.items():
            section = SectionText(mat, 3, mt)
            section.cont(za, awr)
            section.tab1(x, y, c1=seriesQM(mt, qs[mt], qs), c2=qs[mt])
            sections.append(section)
        lines = rebuild_mf1_directory_lines([line + "\n" for line in joinSections(sections, mat)],
                                            {s.key for s in sections})
        if lines is None:
            raise ValueError("the MF1/451 directory could not be written")
        materials += [line.rstrip("\n") for line in lines]
        meant.append(written)

    from .assemble import DEFAULT_TAPE_ID, _tapeIdRecord
    path = Path(os.fspath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    name = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        name.write_text("\n".join([_tapeIdRecord(DEFAULT_TAPE_ID), *materials, format_endf_tend_record()]) + "\n",
                              newline="\n", encoding="ascii", errors="replace")
        _compare(name, meant)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)
    report.lost("a PENDF holds cross sections only: the angular and energy distributions, the yields and the "
                "photons are not in it", unaffectedScopes=("cross-sections",))
    report.approximated("MF2/151 states no scattering radius (AP = 0): the source file does not hold it")
    if unresolved:
        report.warn("the unresolved-resonance probability tables are in MF2/153, as PURR writes them", routine=True)
    return report


def _chosen(asked, styles) -> List[float]:
    out = []
    for value in asked:
        if isinstance(value, str):
            value = float(value.rstrip("K"))
        near = min(styles, key=lambda kelvin: abs(kelvin - float(value)), default=None)
        if near is None or abs(near - float(value)) > 0.51:
            raise ValueError(f"no cross sections at {float(value):g} K; the file has "
                             f"{', '.join(f'{kelvin:g} K' for kelvin in sorted(styles))}")
        out.append(near)
    return sorted(set(out))


def _massRatio(suite) -> float:
    from kika.g4ndl._linear import targetMassOf

    ratio = getattr(suite.provenance, "awr", None) or (getattr(suite.provenance, "attributes", None) or {}).get(
        "atomic_weight_ratio") or targetMassOf(suite)
    if ratio is None:
        raise ValueError(f"the mass of the target {suite.target!r} is not stated")
    return float(ratio)


def _isomer(suite) -> int:
    from kika.hdf5.processing import metastableIndex

    return metastableIndex(suite)


def _probabilityTables(suite, heated: str):
    from kika.hdf5.names import urrLabel

    label = urrLabel(heated.split("_", 1)[1]) if "_" in heated else None
    for reaction in [*suite.reactions, *suite.sums, *suite.fissionComponents]:
        form = reaction.crossSection.get(label) if label and reaction.crossSection is not None else None
        if form is not None:
            return form.table
    return None


def _mt153(table, kelvin, mat, za, awr) -> SectionText:
    from kika.endf.process import _mt153_values

    body = _mt153_values(table, kelvin)
    section = SectionText(mat, 2, 153)
    section.cont(za, awr, table.inelastic, table.absorption, table.interpolation, table.bands)
    section.listed(kelvin, 0.0, 1 if table.multiplySmooth else 0, 0, len(table.energies), body)
    return section


def _compare(path, meant) -> None:
    """Read MF3 back, material by material, and compare it with what was written: the
    energies exactly, the cross sections to the digits of a field with a two-digit exponent."""
    from kika._records import parse_record_values

    found, table = [], None
    with open(path, encoding="ascii") as handle:
        for line in handle:
            mf, mt = line[70:72].strip(), line[72:75].strip()
            if mf == "1" and mt == "451" and line[75:80].strip() == "1":
                found.append({})
            if mf != "3" or mt == "0":
                table = None
                continue
            if table is None:
                table = found[-1].setdefault(int(mt), [])
            table.append(line)
    for tables, written in zip(found, meant, strict=True):
        if set(tables) != set(written):
            raise ValueError(f"the PENDF reads back with other reactions: MT{sorted(set(tables) ^ set(written))}")
        for mt, lines in tables.items():
            values = [v for line in lines[3:] for v in parse_record_values(line)][:2 * len(written[mt][0])]
            back = np.array(values, dtype=float).reshape(-1, 2)
            x, y = written[mt]
            if len(back) != len(x) or not np.array_equal(back[:, 0], x) or not np.allclose(back[:, 1], y, rtol=6e-6, atol=0):
                raise ValueError(f"MT{mt} does not read back as it was written")
