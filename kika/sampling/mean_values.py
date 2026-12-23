"""The mean value behind each bin of a covariance: σ(E) for MF33, a_L(E) for MF34.

A relative covariance says nothing about how large the quantity is. A bin where it is
almost zero can state any relative uncertainty and still move no result.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np

__all__ = ["MeanValues", "mean_values"]


@dataclass(frozen=True)
class MeanValues:
    """The size of a quantity in each bin of one component of a covariance block.

    Attributes
    ----------
    lower : np.ndarray
        ``|y|`` at the lower edge of the bin, seen from inside it. In barns for a cross
        section; a Legendre coefficient has no unit. Zero outside the energies the
        evaluation gives, NaN where the value is not known.
    largest : np.ndarray
        The largest ``|y|`` in the bin, exact under the interpolation laws of the file.
    """

    lower: np.ndarray
    largest: np.ndarray


def _in_cells(x, y, laws, edges, outside: str) -> MeanValues:
    from kika.algebra import left_limit, right_limit

    q = np.union1d(edges, x[(x > edges[0]) & (x < edges[-1])])
    above = np.abs(right_limit(x, y, laws, q, outside=outside))
    below = np.abs(left_limit(x, y, laws, q, outside=outside))
    # Every law is monotone on a panel, so the extremes are at its two ends.
    panel = np.maximum(above[:-1], below[1:])
    at = np.searchsorted(q, edges[:-1])
    return MeanValues(above[at], np.maximum.reduceat(panel, at))


def _cross_section(section, edges) -> MeanValues:
    from kika.algebra import interval_laws

    x = np.asarray(section.energies, dtype=float)
    values = getattr(section, "values", None)
    y = np.asarray(section.cross_sections if values is None else values, dtype=float)
    pairs = list(getattr(section, "energy_interpolation", None) or ())
    return _in_cells(x, y, interval_laws(x.size, pairs) if pairs else 2, edges, "zero")


def _legendre(section, order: int, edges) -> Optional[MeanValues]:
    try:
        x, table, laws, hold = section.legendre_table(order)
    except NotImplementedError:
        return None
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return MeanValues(np.zeros(edges.size - 1), np.zeros(edges.size - 1))
    y = np.asarray(table, dtype=float).reshape(x.size, order + 1)[:, order]
    return _in_cells(x, y, laws, edges, "hold" if hold else "zero")


def mean_values(endf, index, cross_sections: Optional[Mapping[int, Any]] = None
                ) -> Dict[Any, MeanValues]:
    """The mean values of the cross sections and Legendre coefficients of a block index.

    Parameters
    ----------
    endf : ENDF
        The evaluation, with MF3 read for MF33 and MF4 for MF34. MF2 tells where MF3 is
        only a background.
    index : mapping
        The block index of ``assembleRequest``.
    cross_sections : mapping of int to section, optional
        Reconstructed cross sections by MT, each with ``energies`` (eV) and
        ``cross_sections`` or ``values`` (barns). Default: MF3, with NaN in the bins that
        overlap a resonance range for the reactions whose resonances are in MF2.

    Returns
    -------
    dict
        One :class:`MeanValues` per component. A component without a mean value in the
        evaluation is left out.
    """
    from kika.endf.checks.data.context import Tape
    from kika.endf.classes.mf33.mf33 import cross_section_or_sum
    from kika.sampling.resonance_region import needsReconstruction, resonanceRanges

    mf3, mf4 = endf.files.get(3), endf.files.get(4)
    sections, background, ranges = cross_sections, frozenset(), []
    if sections is None:
        sections = dict(mf3.mt) if mf3 is not None else {}
        if needsReconstruction(endf):
            background = Tape(endf).resonance_mts()
            ranges = [(low, high) for _lru, low, high in resonanceRanges(endf)]
    material = int(round(next(iter((mf3 or mf4).mt.values())).zaid)) if mf3 or mf4 else None
    out: Dict[Any, MeanValues] = {}
    for meta in index.values():
        for component in meta["components"]:
            edges = np.asarray(meta["grids"][component], dtype=float)
            found = None
            if component.mf == 33 and component.za == material:
                section = cross_section_or_sum(sections, component.mt)
                found = None if section is None else _cross_section(section, edges)
                if found is not None and component.mt in background:
                    for low, high in ranges:
                        inside = (edges[:-1] < high) & (edges[1:] > low)
                        found.lower[inside] = found.largest[inside] = np.nan
            elif (component.mf == 34 and component.za == material and mf4 is not None
                  and component.mt in mf4.mt):
                found = _legendre(mf4.mt[component.mt], int(component.index), edges)
            if found is not None:
                out[component] = found
    return out
