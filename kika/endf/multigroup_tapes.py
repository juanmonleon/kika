"""The covariance tapes of Files 34, 35 and 40 that go with the group averages of a run, laid out as ERRORR does."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np

from ..cov.cross_section_covariance import CrossSectionCovariance
from ..cov.legendre_covariance import LegendreCovariance
from ..cov.parse_covmat import read_covfil, write_covfil
from ..nuclear_data.model.pops import zaFromPid
from ..processing.covariances import IntervalState, PairState
from ..processing.covariances.angular import LAB
from ..processing.covariances.contribution import ROUNDING
from ..processing.covariances.spectra import NEGLIGIBLE
from .multigroup_report import groups_of

__all__ = ["Tape", "tapes_of", "write_tape"]

#: What an ENDF field of eleven characters keeps of a number.
PRECISION = 1.0e-5
#: The lowest energy of an evaluation, in eV.
LOWEST = 1.0e-5
COSINE = (2, 1)


@dataclass
class Tape:
    """One tape, and what it leaves out.

    Attributes
    ----------
    file : int
        The File of the evaluation: 34, 35 or 40.
    ending : str
        What the name of the tape ends in.
    matrix : LegendreCovariance or CrossSectionCovariance
        What is written.
    title : str
        What it has.
    zero : list of (float, float)
        The energies where the evaluation gives no variance and the tape has a zero.
    serious : bool
        Whether the groups with that zero count.
    wrong : bool
        Whether the evaluation states a covariance that cannot be.
    notes : list of str
        What is not in it, and what to know before it is used.
    name : str
        The name of the file, once it is written.
    """

    file: int
    ending: str
    matrix: object
    title: str
    zero: List[Tuple[float, float]] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    serious: bool = False
    wrong: bool = False
    name: str = ""


def tapes_of(run, temperature, edges, weight, zaid, *, with_weight=True) -> Tuple[List[Tape], List[str]]:
    """The tapes of Files 34, 35 and 40 at one temperature, and what the evaluation has of them and no tape does.

    Each has the covariance of its File alone. What the cross section or the neutrons that weigh an average add to its
    deviation has a correlation with theirs that no tape can hold; *with_weight* says how much it is, which takes most of the time.
    """
    tapes, left = [], []
    for made in (_cosine, _spectra, _productions):
        made(run, temperature, edges, weight, zaid, with_weight, tapes, left)
    return tapes, left


def write_tape(tape: Tape, path: Path, title: str) -> Path:
    """Write a tape, read it back and compare; ValueError if it is not the same."""
    write_covfil(tape.matrix, str(path), tape_label=title)
    back, given = read_covfil(str(path)), tape.matrix
    same = type(back) is type(given) and all(back.metadata.get(k) == v for k, v in given.metadata.items() if k == "products")
    (grid, averages, blocks), (read_grid, read_averages, read_blocks) = _numbers(given), _numbers(back)
    same = same and np.allclose(read_grid, grid, rtol=PRECISION, atol=0) and set(averages) == set(read_averages) and set(read_blocks) == set(blocks)
    for one, other in ((averages, read_averages), (blocks, read_blocks)):
        same = same and all(np.allclose(other[k], v, rtol=PRECISION, atol=1e-29) for k, v in one.items())
    if not same:
        raise ValueError(f"{path.name} did not read back as it was written")
    return path


def _numbers(matrix) -> tuple:
    """The energies, the averages and the blocks that are not zero, by what they are of."""
    if isinstance(matrix, LegendreCovariance):
        names = zip(matrix.reaction_rows, matrix.l_rows, matrix.reaction_cols, matrix.l_cols)
        grid, averages = matrix.energy_grids[0], matrix.legendre_coefficients
    else:
        names, grid, averages = zip(matrix.reaction_rows, matrix.reaction_cols), matrix.energy_grid, matrix.cross_sections
    return np.asarray(grid), averages, {name: block for name, block in zip(names, matrix.matrices) if np.any(block)}


def _relative(absolute, average, state) -> Tuple[np.ndarray, np.ndarray]:
    """A relative covariance with zeros where it is not given, and the groups where that is the variance of something that is not zero."""
    average = np.where(np.isfinite(average), average, 0.0)
    has = (state == IntervalState.GIVEN) & (average != 0)
    by, known = np.outer(average, average), np.outer(has, has) & np.isfinite(absolute)
    return np.divide(absolute, by, out=np.zeros_like(absolute), where=known), (average != 0) & ~has


def _metadata(run, temperature, zaid, **more) -> dict:
    evaluation = run.reconstruction.evaluation or {}
    out = {"temperature": float(temperature), "awr": float(evaluation.get("awr") or 0.0), **more}
    return {**out, "mat": {zaid: int(evaluation["mat"])}} if evaluation.get("mat") else out


def _added(own, whole, by) -> str:
    """What the weight adds to a deviation that the tape does not have."""
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(own > 0, whole / own, np.nan)
    only, unknown = int(np.sum((own == 0) & (whole > 0))), int(np.sum(np.isfinite(own) & np.isnan(whole)))
    said, most = [], np.nanmax(ratio) if np.isfinite(ratio).any() else None
    if most is not None:
        said.append(f"with that the standard deviation is up to {most:.3g} times as large" if most >= 1.005 else "it adds less than 0.5 % to the standard deviation")
    if only:
        said.append(f"{only} group{'s have' if only != 1 else ' has'} a zero here and a deviation that is not")
    if unknown:
        said.append(f"the evaluation does not give what it adds in {unknown} group{'s' if unknown != 1 else ''}")
    return f"the uncertainty of {by}, which weighs the average, is not in it" + (": " + "; ".join(said) if said else "")


def _indefinite(block) -> list:
    values = np.linalg.eigvalsh(0.5 * (block + block.T))
    return [f"the matrix is not positive semidefinite (eigenvalues from {values[0]:.3g} to {values[-1]:.3g}): given as it is"
            ] if values[0] < -ROUNDING * abs(values[-1]) else []


def _cosine(run, temperature, edges, weight, zaid, with_weight, tapes, left) -> None:
    source = run.angular_covariance(temperature)
    left += source.notes
    if not source.quantities:
        return
    found = source.groups(edges, weight)
    found.frame = LAB
    others = [q for q in source.quantities if q != COSINE]
    if COSINE in source.quantities:
        average = found.average(COSINE)
        block, zero = _relative(found.covariance(COSINE, part="own"), average, found.state(COSINE, "own"))
        if block.any():
            matrix = LegendreCovariance(energy_unit="eV", metadata=_metadata(run, temperature, zaid))
            matrix.add_matrix(zaid, 251, 1, zaid, 251, 1, block, [float(e) for e in edges], True, "LAB")
            matrix.legendre_coefficients[(zaid, 251, 1)] = np.where(np.isfinite(average), average, 0.0)
            (largest, over), (wrong, by) = source.largest_correlation(COSINE), source.impossible_variances(COSINE)
            notes = []
            if over:
                notes.append(f"{over} correlations that the evaluation states with this or the other orders are larger than one "
                             f"({f'up to {largest:.3g}' if np.isfinite(largest) else 'some with a variance of zero'}): not recommended")
            if wrong:
                notes.append(f"{wrong} variances that the evaluation states are negative or larger than any distribution allows (up to {by:.3g} times): not recommended")
            notes += _indefinite(block)
            partly = int(np.sum(np.triu(found.pair_state(COSINE, part="own") == PairState.PARTIAL) & (block != 0)))
            if partly:
                notes.append(f"{partly} pairs of groups have only the part that the evaluation gives")
            if with_weight:
                share = found.missing(COSINE)[~zero].max(initial=0.0)
                if share > NEGLIGIBLE:
                    notes.append(f"up to {100 * share:.2g} % of the average comes from orders of the center of mass without a covariance, which are left out")
                notes.append(_added(found.deviation(COSINE, "own"), found.deviation(COSINE), "the elastic cross section"))
            tapes.append(Tape(34, "_mf34", matrix, "the average cosine of the elastic scattering in the laboratory (MT251)",
                              groups_of(edges, zero, True), notes, bool(zero.any()), bool(over or wrong)))
        else:
            left.append("the covariance of the average cosine of the elastic scattering (File 34): zero or not given in every group")
    if others:
        pairs = sum(found.stated_between(p, q) for i, p in enumerate(source.quantities) for q in source.quantities[i + 1:])
        left.append(f"the covariance of {len(others)} other Legendre coefficient{'s' if len(others) > 1 else ''} (File 34: {_orders(others)})"
                    + (f", and the {pairs} between two coefficients" if pairs > 1 else ", and the one between two coefficients" if pairs else ""))


def _orders(quantities) -> str:
    by = {}
    for mt, order in quantities:
        by.setdefault(mt, []).append(order)
    return "; ".join(f"MT{mt}, order{'s' if len(l) > 1 else ''} " + (f"{l[0]} to {l[-1]}" if len(l) > 2 and l == [*range(l[0], l[-1] + 1)]
                                                                       else " and ".join(map(str, l))) for mt, l in by.items())


def _spectra(run, temperature, edges, weight, zaid, with_weight, tapes, left) -> None:
    source = run.spectrum_covariance(temperature)
    left += source.notes
    for mt in source.quantities:
        ranges = [r for r in source.ranges(mt) if r.high > max(r.low, LOWEST)]
        for r in source.ranges(mt):
            if r.high <= max(r.low, LOWEST):
                left.append(f"the covariance of the spectrum of MT{mt} at the one incident energy {r.low:g} eV (File 35)")
        if not ranges:
            continue
        ends = np.unique([e for r in ranges for e in (max(r.low, LOWEST), r.high)])
        found, weighed = source.groups(edges, weight, incident=ends), None
        if with_weight and mt == 18:
            weighed = run.nuclide_covariance(temperature).groups(ends, weight, bounds=edges, incident=ends)
        for k, r in enumerate(ranges, 1):
            low, high = max(r.low, LOWEST), r.high
            g, answer = int(np.searchsorted(ends, low)), found
            if ends[g + 1] != high:
                g, answer = 0, source.groups(edges, weight, incident=[low, high])
            average = answer.average(mt)[g]
            block, zero = _relative(answer.covariance(mt, g), average, answer.state(mt)[g])
            what = f"the spectrum of MT{mt} for incident energies from {low:g} to {high:g} eV"
            if not block.any():
                left.append(f"the covariance of {what} (File 35): zero or not given in every group")
                continue
            matrix = CrossSectionCovariance(num_groups=len(edges) - 1, energy_grid=[float(e) for e in edges], energy_unit="eV",
                                            metadata=_metadata(run, temperature, zaid, incident_energy=0.5 * (low + high)))
            matrix.add_matrix(zaid, mt, zaid, mt, block, is_relative=True)
            matrix.cross_sections[(zaid, mt)] = np.where(np.isfinite(average), average, 0.0)
            notes = [note.split(" eV: ", 1)[-1] for note in r.notes]
            if weighed is not None and answer is found:
                name, own = (mt, "spectrum", g), np.sqrt(np.maximum(np.diag(answer.covariance(mt, g)), 0.0))
                try:
                    notes += [_added(own, np.hypot(own, weighed.deviation(name, part)), by) for part, by in (
                        ("fission", "the fission cross section"), ("neutrons", "the number of neutrons per fission"))]
                except KeyError:
                    notes.append("what the fission rate that weighs it adds to its standard deviation is not known: "
                                 "the evaluation has no number of neutrons per fission")
            tapes.append(Tape(35, f"_mf35_{k}" if mt == 18 else f"_mf35_mt{mt}_{k}", matrix, what, groups_of(edges, zero, True), notes,
                              bool(np.sum(average[zero]) > NEGLIGIBLE), not r.recommended))


def _productions(run, temperature, edges, weight, zaid, with_weight, tapes, left) -> None:
    from .multigroup_output import _matrix_and_contents

    source, by_reaction = run.interval_covariance(temperature), {}
    for label in source.quantities:
        match = re.fullmatch(r"MT(\d+) (\S+?)(?:_e(\d+))?", label) if isinstance(label, str) else None
        if match:
            by_reaction.setdefault(int(match[1]), []).append((label, (zaFromPid(match[2]), int(match[3] or 0))))
    if not by_reaction:
        return
    found, most = source.groups(edges, weight), max(map(len, by_reaction.values()))
    for k in range(most):
        names = {products[k][0]: mt for mt, products in sorted(by_reaction.items()) if len(products) > k}
        matrix, lacks, contents = _matrix_and_contents(found, zaid, names)
        if not any(map(np.any, matrix.matrices)):
            left += [f"{line} (File 40)" for line in lacks]
            continue
        labels = list(contents.groups)
        matrix.metadata.update(_metadata(run, temperature, zaid, products={names[q]: dict(by_reaction[names[q]])[q] for q in labels}))
        zero = sorted({r for q in labels for r in groups_of(edges, contents.groups[q], "missing")})
        tapes.append(Tape(40, "_mf40" if k == 0 else f"_mf40_{k + 1}", matrix, "the production of " + ", ".join(labels), zero,
                          lacks + [f"{q}: {note}" for q in labels for note in found.notes(q)], bool(zero), not all(map(found.recommended, labels))))
    every = [label for products in by_reaction.values() for label, _ in products]
    place = {label: k for products in by_reaction.values() for k, (label, _) in enumerate(products)}
    apart = sum(place[p] != place[q] and found.stated_between(p, q) for i, p in enumerate(every) for q in every[i + 1:])
    if apart:
        left.append(f"the covariance between {apart} pair{'s' if apart > 1 else ''} of productions that are in different tapes (File 40): "
                    "a tape has one product of each reaction")
