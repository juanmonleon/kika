"""Angular distributions P(mu|E) → tables in mu with their cumulative.

A Legendre series is refined in mu until lin-lin interpolation reproduces its
density to the tolerance, relative to the density itself, minima included; one
that turns negative is cut at its zeros. A tabulated distribution keeps its own
points (re-expressed lin-lin first if stated under another law). A
``regions2d`` (ENDF LTT=3) is flattened with both sides of each boundary
retained, since their densities may differ. Negative densities follow
:attr:`TabulationOptions.negative`.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from kika._native import load as _load_native
from kika.algebra import RefinementError, legendre_lobes, legendre_values, refine

from .tables import TabulationOptions, pdfTable

_load_native("kika.algebra._polynomial_native", 1)

__all__ = ["tabulateAngular", "legendreDensity", "muTable"]


def _m():
    from kika.nuclear_data import model

    return model


def legendreDensity(coefficients):
    """``p(mu) = sum_l (2l+1)/2 a_l P_l(mu)`` as a vectorised function.

    Parameters
    ----------
    coefficients
        The Legendre coefficients ``a_l`` from ``l = 0``. They are not normalised
        here.

    Returns
    -------
    callable
        ``density(mu)``: takes a scalar or an array of cosines and returns the
        density, a float for a scalar and an array of the same shape otherwise.
    """
    c = np.asarray(coefficients, dtype=float)
    scaled = c * (2.0 * np.arange(c.size) + 1.0) / 2.0
    return lambda mu: legendre_values(scaled, mu)


def _linlinXY(function, tol=1e-4):
    """A tabulated function's nodes, refined to lin-lin if it is stated otherwise."""
    m = _m()
    if isinstance(function, m.XYs1d):
        x, y, law = function.xs, function.ys, function.interpolation
        if law in (m.Interpolation.linlin, m.Interpolation.flat):
            return x, y, law == m.Interpolation.flat
        regions = m.Regions1d(function1ds=[function])
    elif isinstance(function, m.Regions1d):
        regions = function
        laws = {r.interpolation for r in regions.function1ds}
        if laws == {m.Interpolation.linlin}:
            x, y, _ = regions.toEndfRegions()
            return x, y, False
        if laws == {m.Interpolation.flat}:
            x, y, _ = regions.toEndfRegions()
            return x, y, True
    else:
        raise TypeError(f"a {type(function).__name__} is not a tabulated function")
    from kika.algebra import interval_laws, to_linlin

    x, y, pairs = regions.toEndfRegions()
    lx, ly = to_linlin(x, y, interval_laws(len(x), pairs), tol=tol)
    return lx, ly, False


#: The chord's error, as a part of ``rtol``, at the probes of a Legendre series: between them it is at
#: most 1.44 times larger over 71 624 series of three libraries.
SERIES_SHARE = 0.6
#: Below this part of its integral a density is held to an absolute error.
SERIES_FLOOR = 5.0e-9
#: Where a panel is probed when the series has zeros: beside one, the relative error is largest at the zero.
ZERO_FRACTIONS = np.array([1 / 64, 0.25, 0.5, 0.75, 63 / 64])


def _seriesTable(function, options, outer, what):
    """A Legendre series as ``(table, negative part)``, its positive part between its zeros."""
    c = np.trim_zeros(np.asarray(function.coefficients, dtype=float), "b")
    c = c * (2.0 * np.arange(c.size) + 1.0) / 2.0
    if not c.size or not np.all(np.isfinite(c)):
        raise ValueError(f"{what}: the Legendre series is zero or not finite")
    edges, (lobes,) = legendre_lobes(c)
    positive, negative = lobes[lobes > 0].sum(), -lobes[lobes < 0].sum()
    if not positive > 0:
        raise ValueError(f"{what}: the Legendre series has no positive part")
    if negative and options.negative == "raise":
        raise ValueError(f"{what}: the Legendre series is negative over {negative / positive:.1e} of its positive part")

    def density(mu, _=None):
        return np.maximum(legendre_values(c, mu), 0.0)

    zeros = edges[1:-1]
    # a series of order 1 is its own chord
    seeds = edges if c.size <= 2 else np.union1d(-np.cos(np.linspace(0.0, np.pi, 2 * c.size + 3)), edges)
    values = density(seeds)
    values[np.isin(seeds, zeros)] = 0.0
    limit, floor = SERIES_SHARE * options.rtol, SERIES_FLOOR * positive
    try:
        found = refine(seeds, values, density,
                       lambda actual, chord: np.abs(actual - chord) / (limit * np.maximum(actual, floor)),
                       max_points=options.maxPoints, **({"fractions": ZERO_FRACTIONS} if len(zeros) else {}))
    except RefinementError as error:
        raise ValueError(f"{what}: {error}") from error
    table, _ = pdfTable(found.x, found.y, options=options, outer=outer, what=what)
    return table, _share(negative, positive - negative)


def _share(negative, whole):
    if not negative:
        return 0.0
    return float(negative / abs(whole)) if whole else float("inf")


def _negativePart(x, y, histogram, lines=0):
    """The integral of a table's negative values over the table's own, its first points being *lines*."""
    from kika.algebra import integral

    if not np.any(np.asarray(y) < 0):
        return 0.0
    law = 1 if histogram else 2
    stated, positive = (float(np.sum(v[:lines])) + (integral(x[lines:], v[lines:], law) if len(x) > lines else 0.0)
                        for v in (y, np.maximum(y, 0.0)))
    return _share(positive - stated, stated)


def muTable(function, options: TabulationOptions, outer=None, what="angular"):
    """One P(mu) (Legendre or tabulated) → ``(Xs_pdf_cdf1d, negative part)``.

    A Legendre series is refined until lin-lin interpolation is within
    ``options.rtol`` of its density at every cosine (absolutely, below 5e-9 of
    its integral). Where the series is negative the table is zero, from one
    zero of the series to the next. A tabulated function keeps its own points,
    converted to lin-lin within ``options.rtol`` if stated under a law other than
    lin-lin or histogram.

    Parameters
    ----------
    function
        A model ``Legendre``, ``XYs1d`` or ``Regions1d`` giving the density in mu.
    options : TabulationOptions
        Tolerances and the negative-density policy.
    outer
        Incident energy in eV the table is for, stored as its outer coordinate.
    what
        Name of the table, used in error messages.

    Returns
    -------
    tuple
        ``(table, negative)``: the normalised table with its cumulative, and the
        integral of the negative part that was set to zero over the integral of
        the whole law (0 for a law that is never negative).

    Raises
    ------
    ValueError
        If a Legendre law has no positive finite integral, goes negative under the
        ``"raise"`` policy, or its refinement exceeds ``maxPoints``; or the
        density integrates to zero.
    TypeError
        If *function* is neither a Legendre law nor a tabulated function.
    """
    m = _m()
    if isinstance(function, m.Legendre):
        return _seriesTable(function, options, outer, what)
    x, y, histogram = _linlinXY(function, options.rtol)
    table, _ = pdfTable(x, y, histogram=histogram, options=options, outer=outer, what=what)
    return table, _negativePart(x, y, histogram)


def _functions(form) -> List:
    """Per-energy functions in source order, including both sides of a jump."""
    m = _m()
    if isinstance(form, m.XYs2d):
        return list(form.function1ds)
    out: List = []
    for region in form.function2ds:
        for f in _functions(region):
            out.append(f)
    return out


def tabulateAngular(form, options: TabulationOptions = TabulationOptions()) -> Tuple[object, list]:
    """P(mu|E) → ``(XYs2d of Xs_pdf_cdf1d, negative parts)``.

    ``Isotropic2d`` and ``None`` come back as ``Isotropic2d``: the writer
    leaves the angle out and OpenMC samples mu uniformly.

    Parameters
    ----------
    form
        A model ``XYs2d`` or ``Regions2d`` of Legendre or tabulated functions in
        mu, one per incident energy (eV); an ``Isotropic2d``; or None.
    options : TabulationOptions
        Default ``TabulationOptions()``: ``rtol=1e-3``, ``atol=1e-3``,
        ``maxPoints=2000``, ``negative="clip"``.

    Returns
    -------
    tuple
        ``(tables, negative)``: an ``XYs2d`` labelled ``"MonteCarlo"`` with one
        ``Xs_pdf_cdf1d`` per incident energy, and one ``(negative part, incident
        energy)`` for every law that is negative somewhere (:func:`muTable`); or
        ``(Isotropic2d(), [])``. Where an incident energy repeats (a jump), the
        left table is moved to the previous representable energy.

    Raises
    ------
    TypeError
        If *form* is of another type.
    ValueError
        If the incident energies decrease, or a table cannot be made (see
        :func:`muTable`).
    """
    m = _m()
    if form is None or isinstance(form, m.Isotropic2d):
        return m.Isotropic2d(), []
    if not isinstance(form, (m.XYs2d, m.Regions2d)):
        raise TypeError(f"an angular distribution as a {type(form).__name__}")
    tables, negative = [], []
    for function in _functions(form):
        energy = function.outerDomainValue
        table, part = muTable(function, options, outer=energy, what=f"P(mu|E={energy:g} eV)")
        tables.append(table)
        if part:
            negative.append((part, float(energy)))
    # OpenMC searches with lower_bound: a repeated coordinate selects the
    # left law at the exact boundary, while NumPy/model interpolation selects
    # the right one. Store the left limits on adjacent representable energies
    # so both consumers retain each side and choose the right law at the jump.
    # Only the processed table coordinates move; source functions are untouched.
    if any(a.outerDomainValue > b.outerDomainValue for a, b in zip(tables, tables[1:])):
        raise ValueError("angular incident energies must be nondecreasing")
    for i in range(len(tables) - 2, -1, -1):
        if tables[i].outerDomainValue >= tables[i + 1].outerDomainValue:
            tables[i].outerDomainValue = float(np.nextafter(
                tables[i + 1].outerDomainValue, -np.inf))
    return m.XYs2d(function1ds=tables, label="MonteCarlo"), negative
