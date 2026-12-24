"""Building blocks of the ACER-like tabulation: refine, clip, normalise, integrate.

A Monte Carlo table is a density on a lin-lin (or histogram) grid fine enough
that interpolation between its nodes reproduces the function, with the
cumulative at the nodes (``xs_pdf_cdf1d``). These helpers turn a function
evaluable at any point into such a table, and a stated table into a normalised
one with its cumulative.
"""
from __future__ import annotations

from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import numpy as np

__all__ = ["TabulationOptions", "refine", "pdfTable", "normalisedTable", "NEGATIVE_POLICIES"]

#: What to do with a density that dips below zero (a truncated Legendre series
#: does): ``"clip"`` sets the negative nodes to 0 and renormalises -- the rule
#: ACER applies when it tabulates Legendre data; ``"raise"`` refuses.
NEGATIVE_POLICIES = ("clip", "raise")


@dataclass(frozen=True)
class TabulationOptions:
    """Tolerances of the tabulation.

    ``rtol``/``atol`` bound the lin-lin interpolation error of a refined table
    against the function it tabulates, ``|f - lin| <= rtol*|f| + atol*max|f|``
    at a quarter, the half and three quarters of every interval.
    0.1 % is the tolerance the official libraries are processed to (RECONR,
    BROADR, ACER). ``maxPoints`` caps one table; reaching it is an error, not a
    silent truncation.

    Attributes
    ----------
    rtol : float
        Relative tolerance of the interpolation, a fraction. Default 1e-3.
    atol : float
        Absolute tolerance as a fraction of the table's largest value. Default
        1e-3.
    maxPoints : int
        Most points of one refined table. Default 10000. Reaching it raises
        ``ValueError``.
    negative : {"clip", "raise"}
        What to do with a density that goes negative: ``"clip"`` (default) sets
        it to zero and renormalises, ``"raise"`` refuses.
    angularSeeds : int
        Initial points of the angular table of a photon's Kalbach law. Default 3.
    energySeeds : int
        Initial points of an outgoing-energy table refined from a law. Default 64.

    Raises
    ------
    ValueError
        On construction, if ``negative`` is not one of the two above.
    """

    rtol: float = 1.0e-3
    #: Relative to the table's largest value. 1e-3 puts Fe-56's 3 979 elastic
    #: tables (ENDF/B-VIII.1) at 120 809 points where ACER puts 153 265 and
    #: 1e-6 would put 271 771 (measured 2026-10-11): the error stays bounded at
    #: every point, 0.1 % of the value or of the table's peak.
    atol: float = 1.0e-3
    maxPoints: int = 10_000
    negative: str = "clip"
    angularSeeds: int = 3
    #: Initial points of an outgoing-energy table refined from a law.
    energySeeds: int = 64

    def __post_init__(self):
        if self.negative not in NEGATIVE_POLICIES:
            raise ValueError(f"negative must be one of {NEGATIVE_POLICIES}")


def refine(function: Callable[[np.ndarray], np.ndarray], grid: Sequence[float],
           options: TabulationOptions) -> Tuple[np.ndarray, np.ndarray]:
    """``(x, f(x))`` on ``grid`` with the nodes that lin-lin needs to reproduce ``function``.

    :func:`kika.algebra.refine` with the tolerances of a table: every interval is tested
    at a quarter, the half and three quarters of its width, and one that fails gains the
    worst of the three.

    Parameters
    ----------
    function
        Vectorised: takes an array of abscissae and returns an array of values.
    grid
        Starting abscissae (sorted and made unique here).
    options : TabulationOptions
        ``rtol``, ``atol`` and ``maxPoints`` are used. The error allowed at a probe
        is ``rtol * |f| + atol * max|f|``, the maximum over the values seen so far.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y)``: the abscissae, increasing, and the function's values there.
        An interval too narrow to split in floating point is left as it is.

    Raises
    ------
    ValueError
        If the table would need more than ``options.maxPoints`` points.
    """
    from kika.algebra import RefinementError
    from kika.algebra import refine as refined

    x = np.unique(np.asarray(grid, dtype=float))
    y = np.asarray(function(x), dtype=float)
    peak = [max(float(np.max(np.abs(y), initial=0.0)), 1e-300)]

    def values(q, _):
        got = np.asarray(function(q), dtype=float)
        peak[0] = max(peak[0], float(np.max(np.abs(got), initial=0.0)))
        return got

    def exceeds(actual, chord):
        return np.abs(actual - chord) / (options.rtol * np.abs(actual) + options.atol * peak[0])

    try:
        found = refined(x, y, values, exceeds, max_points=options.maxPoints, max_passes=100, min_width_ulps=4.0,
                        unresolvable="accept")
    except RefinementError as error:
        raise ValueError(f"tabulation needs more than {options.maxPoints} points to reach "
                         f"rtol={options.rtol}") from error
    return found.x, found.y


def normalisedTable(x, p, *, histogram: bool = False, options: Optional[TabulationOptions] = None,
                    discrete: int = 0, what: str = "table"):
    """``(x, pdf, cdf, clipped)``: the density normalised to 1, with its cumulative.

    The first ``discrete`` points are lines (weights in ``p``), followed by the
    continuum; the cumulative runs through the lines and then the continuum,
    as ACE law 4 and OpenMC's ``Mixture`` lay them out. ``clipped`` says whether
    negative densities were set to zero.

    Parameters
    ----------
    x, p
        Abscissae and density (weights for the first *discrete* points), of one
        length. The continuum is integrated lin-lin, or as a histogram.
    histogram
        If True the density is constant from each point to the next.
    options : TabulationOptions, optional
        Only ``negative`` is used. None is ``TabulationOptions()``.
    discrete
        Number of leading points that are lines.
    what
        Name of the table, used in error messages.

    Returns
    -------
    tuple
        ``(x, pdf, cdf, clipped)``: *x* as given, the density divided by the total
        (lines plus continuum), the cumulative at each point (ending at exactly 1;
        a line's own weight is included at its point) and a bool.

    Raises
    ------
    ValueError
        If a density is negative and ``options.negative`` is ``"raise"``, or the
        density integrates to zero.
    """
    from kika.algebra import cumulative_integral
    from kika.algebra.laws import HISTOGRAM, LINLIN

    options = options or TabulationOptions()
    x = np.asarray(x, dtype=float)
    p = np.asarray(p, dtype=float).copy()
    clipped = bool(np.any(p < 0))
    if clipped:
        if options.negative == "raise":
            raise ValueError(f"{what}: negative density {p.min():.3e}")
        p[p < 0] = 0.0
    lines = p[:discrete]
    cx, cp = x[discrete:], p[discrete:]
    continuum = cumulative_integral(cx, cp, HISTOGRAM if histogram else LINLIN) if cx.size > 1 else np.zeros(cx.size)
    total = float(lines.sum()) + (float(continuum[-1]) if continuum.size else 0.0)
    if not total > 0:
        raise ValueError(f"{what}: the density integrates to zero")
    cdf = np.concatenate([np.cumsum(lines), lines.sum() + continuum]) / total
    if discrete:
        # A line's cumulative includes its own weight; the continuum starts there.
        cdf[discrete:] = (lines.sum() + continuum) / total
    p = p / total
    cdf[-1] = 1.0
    return x, p, cdf, clipped


class PdfTables(SequenceABC):
    """Many lin-lin ``Xs_pdf_cdf1d``, each made when it is asked for: kept as objects they take ten times their numbers."""

    __slots__ = ("x", "p", "c", "starts", "outers")

    def __init__(self, x, p, c, starts, outers):
        self.x, self.p, self.c, self.starts, self.outers = x, p, c, starts, outers

    def __len__(self) -> int:
        return len(self.outers)

    def __getitem__(self, k):
        from kika.nuclear_data.model import Xs_pdf_cdf1d

        if isinstance(k, slice):
            return [self[i] for i in range(*k.indices(len(self)))]
        k = range(len(self))[k]
        a, b = self.starts[k], self.starts[k + 1]
        return Xs_pdf_cdf1d(xs=self.x[a:b], pdf=self.p[a:b], cdf=self.c[a:b], outerDomainValue=float(self.outers[k]))


def flatTables(tables):
    """``(x, pdf, cdf, starts)`` of many tables, one after another; table k goes from ``starts[k]`` to ``starts[k + 1]``."""
    if isinstance(tables, PdfTables):
        return tables.x, tables.p, tables.c, tables.starts
    starts = np.concatenate([[0], np.cumsum([t.xs.size for t in tables])])
    return (*(np.concatenate([getattr(t, name) for t in tables]) for name in ("xs", "pdf", "cdf")), starts)


def pdfTables(tables, outers, *, options=None, what="table") -> PdfTables:
    """:func:`pdfTable` of many lin-lin densities without lines, ``(x, p)`` each, at the outer coordinates ``outers``."""
    from kika.algebra import cumulative_integrals
    from kika.algebra.laws import LINLIN

    options = options or TabulationOptions()
    sizes = np.array([len(x) for x, _ in tables])
    x, p = (np.concatenate([t[k] for t in tables]) for k in (0, 1))
    if np.any(p < 0):
        if options.negative == "raise":
            raise ValueError(f"{what}: negative density {p.min():.3e}")
        p[p < 0] = 0.0
    c = cumulative_integrals(x, p, LINLIN, sizes)
    ends = np.cumsum(sizes)
    whole = c[ends - 1]
    if not np.all(whole > 0):
        raise ValueError(f"{what}: the density integrates to zero")
    p, c = p / np.repeat(whole, sizes), c / np.repeat(whole, sizes)
    c[ends - 1] = 1.0
    return PdfTables(x, p, c, np.concatenate([[0], ends]), np.asarray(outers, dtype=float))


def pdfTable(xs, pdf, *, histogram=False, options=None, discrete=0, outer=None, what="table"):
    """An ``Xs_pdf_cdf1d`` from a density, normalised, with its cumulative.

    Parameters
    ----------
    xs, pdf, histogram, options, discrete, what
        As in :func:`normalisedTable`.
    outer
        The outer coordinate of the table (the incident energy in eV, say), or
        None.

    Returns
    -------
    tuple
        ``(table, clipped)``: the model table, linear-linear or flat (histogram)
        and with ``numberOfDiscrete`` set to *discrete*; and whether negative
        densities were set to zero.

    Raises
    ------
    ValueError
        As :func:`normalisedTable`.
    """
    from kika.nuclear_data.model import Interpolation, Xs_pdf_cdf1d

    x, p, c, clipped = normalisedTable(xs, pdf, histogram=histogram, options=options,
                                       discrete=discrete, what=what)
    table = Xs_pdf_cdf1d(xs=x, pdf=p, cdf=c,
                         interpolation=Interpolation.flat if histogram else Interpolation.linlin,
                         numberOfDiscrete=discrete,
                         outerDomainValue=None if outer is None else float(outer))
    return table, clipped
