"""The covariance of a reaction that an evaluation states as a sum of others, as one relative matrix."""
from __future__ import annotations

from typing import List, Mapping, Optional, Tuple

import numpy as np

from ..algebra import LINLIN
from ..cov.group_arithmetic import LOWEST_ENERGY, tabulated
from ..processing.covariances import NEGLIGIBLE, NU, AverageCovariance, IntervalCovariance, IntervalState, Stated
from ..processing.groups import Weight
from ..processing.resonances.grid import field_neighbours
from .classes.mf33.mf33 import MF33NeedsCrossSections, cross_section_or_sum
from .interval_statements import statements_of_sections

__all__ = ["derived_block", "statements_for", "written_table"]


def from_threshold(x, y, laws) -> tuple:
    """A cross section that is zero below its first energy, also where its first value is not."""
    if y[0] != 0 and x[0] > LOWEST_ENERGY:
        return np.r_[x[0], x], np.r_[0.0, y], laws if np.ndim(laws) == 0 else np.r_[LINLIN, laws]
    return x, y, laws


def written_table(section) -> tuple:
    """:func:`~kika.cov.group_arithmetic.tabulated` of a cross section, with the step at a threshold at one energy.

    A PENDF states that step as a rise from the number before the threshold in the 11 columns of its field, and
    a File 3 may start at the threshold with a value that is not zero.
    """
    x, y, laws = from_threshold(*tabulated(section))
    first = int(np.argmax(y != 0)) if np.any(y) else 0
    if first and x[first - 1] == field_neighbours(np.nextafter(x[first], -np.inf))[0]:
        x = x.copy()
        x[first - 1] = x[first]
    return x, y, laws


def statements_for(sections: Mapping[int, object], mts) -> Stated:
    """What the sections ``{MT: MF33MT}`` state of some reactions and of those their sums name, at any depth."""
    needed, todo = set(), {int(mt) for mt in mts}
    while todo:
        mt = todo.pop()
        needed.add(mt)
        section = sections.get(mt)
        for sub in section.subsections if section is not None else ():
            todo |= {int(x) for nc in sub.nc_records if nc.lty == 0 for x in nc.xmti} - needed
    return statements_of_sections({mt: s for mt, s in sections.items() if mt in needed or int(s._mtl or 0) in needed})


def derived_block(stated: Stated, cross_sections: Optional[Mapping[int, object]], mt: int, mt1: int,
                  logger=None, checked: Optional[dict] = None) -> Optional[Tuple[np.ndarray, List[float], bool]]:
    """``(matrix, energies, True)`` of a pair on the energies where something is stated of it, or None.

    An entry is zero where the cross section is, and ``nan`` where the evaluation does not give the covariance or
    has that of a term and not its cross section, which is logged. *cross_sections* maps MT to a table (:func:`kika.cov.group_arithmetic.tabulated`).
    *checked* keeps the checks of the file between the blocks of one evaluation with the same cross sections.
    """
    if not cross_sections:
        raise MF33NeedsCrossSections(
            f"MT{mt} is stated as a sum of other reactions, and its relative covariance needs the cross "
            f"sections of all of them. Pass them as `mf3_sections` (the first value of "
            f"`kika.processing.pointwise_cross_sections(endf)`).")

    def table(quantity):
        found = cross_section_or_sum(cross_sections, quantity)
        if found is None:
            raise KeyError(quantity)
        return tabulated(found) if quantity in NU else written_table(found)

    source = IntervalCovariance(stated, table)
    try:
        given = source.intervals(mt, mt1)
    except KeyError:
        return None
    averages = AverageCovariance(stated, source.table, given.edges, Weight.constant(), negligible=NEGLIGIBLE, checked=checked)
    without = {q: averages.lacking(q) for q in (mt, mt1)}

    def refused(names):
        return MF33NeedsCrossSections(f"MT{mt} is stated as a sum of other reactions, and there is no cross section of "
                                      f"{', '.join(f'MT{q}' for q in names)} to resolve it with")

    if averages.table(mt) is None or averages.table(mt1) is None:
        raise refused(dict.fromkeys(q for found in without.values() for q in found) or (mt, mt1))
    matrix, empty = averages.covariance(mt, mt1)[0], []
    for axis, quantity in enumerate((mt, mt1)):
        mean = averages.average(quantity).average
        lost = (averages.state(quantity) != IntervalState.GIVEN) & (mean != 0)
        if without[quantity] and np.all(lost | (mean == 0)):
            raise refused(without[quantity])
        with np.errstate(invalid="ignore", divide="ignore"):
            matrix = matrix / (mean[:, None] if axis == 0 else mean)
        matrix[(slice(None),) * axis + (lost,)] = np.nan
        empty.append(mean == 0)
        if logger is None or (axis == 1 and mt == mt1):
            continue
        overlooked = averages.overlooked(quantity)
        if overlooked.any():
            logger.info(f"MT{quantity}: in {np.sum(overlooked > 0)} intervals a term of the sum has no covariance "
                        f"and is left out (at most {overlooked.max():.2g} of the sum of the terms)")
        if lost.any():
            logger.warning(f"MT{quantity}: the evaluation does not give the covariance in {lost.sum()} "
                           f"intervals between {given.edges[:-1][lost][0]:.4g} and {given.edges[1:][lost][-1]:.4g} eV"
                           + (f". It is a sum with {', '.join(f'MT{q}' for q in without[quantity])}, with a covariance and no "
                              "cross section, which is a defect of the evaluation" if without[quantity] else ""))
    matrix[empty[0]], matrix[:, empty[1]] = 0.0, 0.0
    return matrix, [float(e) for e in given.edges], True


def _terms(stated: Stated, quantities) -> list:
    """The reactions whose own covariances make up those of *quantities*."""
    return list(dict.fromkeys(q for quantity in quantities for _, _, found in stated.segments(quantity) for q in found or ()))
