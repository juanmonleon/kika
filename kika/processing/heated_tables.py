"""Lin-lin cross-section tables on their way to a temperature: cut for the broadening, thinned, checked.

The reactions of a suite and the radionuclide productions go through the same steps
(:mod:`kika.hdf5.processing`, :mod:`kika.processing.productions`).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from kika import algebra
from kika._constants import RECON_LABEL

from .tolerances import heatedShares, thermalFactor

__all__ = ["HEATED_FLOOR", "THINNING_CHECK_FLOOR", "dopplerOptions", "dopplerSource", "heatedTolerances", "pointwise"]

#: b: the absolute floor of a heated table, sums included, and of its thinning: far below any reaction transport uses.
HEATED_FLOOR = 1.0e-12
#: b: below it the after-thinning check measures the error against 1e-8 b, not the value.
THINNING_CHECK_FLOOR = 1.0e-8


def pointwise(form) -> Tuple[np.ndarray, np.ndarray]:
    """``(E, sigma)`` of a cross section stated point by point; ``TypeError`` for any other form."""
    from kika.nuclear_data import model as m

    if isinstance(form, m.XYs1d):
        return form.xs, form.ys
    if isinstance(form, m.Regions1d):
        x, y, _ = form.toEndfRegions()
        return np.asarray(x, float), np.asarray(y, float)
    raise TypeError(f"a pointwise cross section is needed, got {type(form).__name__}")


def _rightFaces(x: np.ndarray):
    """Each step's right face: up 1e-12 as ACER moves it, never onto the next node."""
    for i in np.flatnonzero(np.diff(x) <= 0):
        nudged = max(x[i] * (1.0 + 1.0e-12), np.nextafter(x[i], np.inf))
        following = x[i + 2] if i + 2 < len(x) else np.inf
        if nudged < following:
            yield i + 1, nudged, False
            continue
        # Short of the next node: halfway to it, or dropped when it is one ULP up.
        half = x[i] + 0.5 * (following - x[i])
        yield i + 1, (half if x[i] < half < following else None), True


def _strictly(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """A repeated abscissa (a step) moved up, since OpenMC's grid must be strictly increasing."""
    x0 = np.asarray(x, dtype=float)
    x, y = x0.copy(), np.asarray(y, dtype=float)
    keep = np.ones(len(x), bool)
    for i, face, _ in _rightFaces(x0):
        if face is None:
            keep[i] = False
        else:
            x[i] = face
    x, y = x[keep], y[keep]
    order = np.argsort(x, kind="stable")
    return x[order], y[order]


def _shortSteps(x: np.ndarray) -> List[float]:
    """The steps whose right face ``_strictly`` moves short of 1e-12 or drops."""
    x = np.asarray(x, dtype=float)
    return [float(x[i - 1]) for i, _, short in _rightFaces(x) if short]


def _pieces(x, y):
    """A lin-lin table as one XYs1d, or a regions1d cut at each step (a repeated abscissa)."""
    from kika.nuclear_data import model as m

    pieces = algebra.split_at_discontinuities(np.asarray(x, float), np.asarray(y, float),
                                              np.full(max(len(x) - 1, 0), algebra.LINLIN))
    forms = [m.XYs1d(xs=px, ys=py) for px, py, _ in pieces]
    if len(forms) == 1:
        forms[0].label, forms[0].axes = RECON_LABEL, m.crossSectionAxes()
        return forms[0]
    return m.Regions1d(function1ds=forms, axes=m.crossSectionAxes(), label=RECON_LABEL)


def dopplerSource(x, y, lo, top):
    """A lin-lin table on exactly ``[lo, top]``, zero-padded below its start, cut at steps.

    ``broaden_suite`` asks every leaf to cover one common domain; only the
    region below the broadening ceiling matters, so each leaf is cut at the
    shortest leaf's end (above the ceiling) and, if it starts late, padded with
    zeros from ``lo`` -- what it is there.
    """
    whole = x, y
    keep = x <= top
    x, y = x[keep], y[keep]
    if x[-1] < top:
        x, y = np.append(x, top), np.append(y, algebra.evaluate(*whole, algebra.LINLIN, top, outside="hold"))
    if x[0] > lo:
        if y[0] != 0.0:
            x, y = np.concatenate([[lo, x[0]], x]), np.concatenate([[0.0, 0.0], y])
        else:
            x, y = np.concatenate([[lo], x]), np.concatenate([[0.0], y])
    return _pieces(x, y)


#: A reaction that opens with more than this share of the total, within a Doppler width, opens with a step.
OPENING_STEP_SHARE = 1.0e-3
#: Doppler widths on each side of such an opening that stay at 0 K: beyond six the step leaves erfc(6)/2 = 1e-17.
OPENING_REACH = 6.0


def _dopplerSpan(energy, h, widths):
    """The energies (eV) ``widths`` Doppler widths under and over ``energy``; ``h`` is sqrt(kT/A), sqrt(eV)."""
    root = np.sqrt(energy)
    return max(root - widths * h, 0.0) ** 2, (root + widths * h) ** 2


def openingSteps(tables, limits, h, above=0.0):
    """The energies (eV) where the evaluation changes the way it states the reactions, over ``above``.

    Evaluations that go past 20 or 30 MeV replace their partial reactions there by MT5: at one energy
    (or over a few eV) they fall to zero and MT5 opens with a good part of the total. That is how the file
    is laid out, not a feature of the cross section, which goes on through it. ``tables`` are the 0 K
    ``{reaction: (E, sigma)}`` that add up to the total and ``limits`` the energy (eV) under which the
    kinematics close each (:func:`kinematicLimit`): a threshold is not such an opening, nor is a reaction
    that opens without the others losing at least half as much."""
    above = max(above, min((float(x[0]) for x, _ in tables.values()), default=0.0))
    found = set()
    for key, (x, y) in tables.items():
        nonzero = np.flatnonzero(y)
        if not nonzero.size:
            continue
        at = float(x[max(int(nonzero[0]) - 1, 0)])
        if at <= above:
            continue
        low, high = _dopplerSpan(at, h, 1.0)
        if low < limits[key] or high > x[-1]:
            continue
        opened = np.interp(high, x, y)
        before, after = sum(np.interp([low, high], *table, left=0.0, right=0.0) for table in tables.values())
        if opened > OPENING_STEP_SHARE * after + HEATED_FLOOR and before - (after - opened) >= 0.5 * opened:
            found.add(at)
    return sorted(found)


def keptAtZeroKelvin(hot, cold, steps, h, top):
    """The heated table ``hot`` with the 0 K one, ``cold``, around each of ``steps``, up to ``top`` (eV).

    Heated, the reactions that end at the step and the one that opens there would overlap over a Doppler
    width. A reaction cannot be sampled below its first energy, so the tables cut the one that opens and the
    total lost up to half of it (Al-27 of ENDF/B-VIII.1: 1.38 b for 1.80 b just below 20 MeV). At 0 K
    all of them change at the same energy and the total has no gap; the heating of what is smooth
    there is negligible."""
    x, y = hot
    for at in steps:
        low, high = _dopplerSpan(at, h, OPENING_REACH)
        low, high = max(low, x[0]), min(high, x[-1], top)
        if not low < at < high:
            continue
        inside = (cold[0] > low) & (cold[0] < high)
        ends = np.interp([low, high], *cold, left=0.0, right=0.0)
        before, after = x < low, x > high
        x, y = (np.concatenate([x[before], [low], cold[0][inside], [high], x[after]]),
                np.concatenate([y[before], ends[:1], cold[1][inside], ends[1:], y[after]]))
    return x, y


def kinematicLimit(reaction, suite, awr):
    """The energy (eV) under which the kinematics close ``reaction``: 0 when they never do, infinite when
    it states no Q."""
    from kika.nuclear_data.model.endf_conversion import reactionQI
    q = reactionQI(reaction, suite)
    return float("inf") if q is None else max(-q, 0.0) * (awr + 1.0) / awr


def heatedTolerances(thinning):
    """``(broadening, thinning)`` relative tolerances of a heated table whose stated
    tolerance is ``thinning`` (1e-3, BROADR's errthn): what the 0 K source leaves,
    shared so that the stages do not add up beyond it
    (:mod:`kika.processing.tolerances`). Without thinning (``None``) the
    broadening takes the whole of what the source leaves of 1e-3."""
    if thinning is None:
        return sum(heatedShares(1.0e-3)), None
    return heatedShares(float(thinning))


def dopplerOptions(thinning):
    """The Doppler table's options for a heated table stated to ``thinning``."""
    from .doppler import DopplerOptions

    return DopplerOptions(rtol=heatedTolerances(thinning)[0], atol=HEATED_FLOOR, max_points=400_000_000,
                          max_work_bytes=4_000_000_000)


def _thin(grid, values, rtol):
    """The grid and every leaf on it, thinned jointly (``kika.algebra.thin_common_grid``)
    to ``rtol``, five times tighter below 0.4999 eV (:mod:`kika.processing.tolerances`)."""
    mts = list(values)
    rows = np.vstack([values[mt][0] for mt in mts])
    floors = np.full(len(mts), HEATED_FLOOR)
    keep = sorted({values[mt][1] for mt in mts})
    kept = algebra.thin_common_grid(grid, rows, rtol=float(rtol) / thermalFactor(grid), atol=floors, keep=keep)
    thinned = {mt: (values[mt][0][kept], int(np.searchsorted(kept, values[mt][1]))) for mt in mts}
    return grid[kept], thinned


def _thinningCheck(sources, tables, hi, thinning, temperature, clip=False):
    """``{MT: worst ratio}`` of each delivered table ``tables[MT] = (E, sigma)`` against its broadened
    form ``sources[MT]``, at every node of the form from the table's first energy to ``hi``: the
    difference over ``thinning`` (tightened below 0.4999 eV) times max(|broadened|, 1e-8 b), plus the
    thinning's own absolute floor, ``HEATED_FLOOR``. Raises
    above 1, so a thinned table that drifted is never delivered; ``clip`` compares with the form
    clipped at 0, as the tables are."""
    from .doppler import DopplerConvergenceError

    worst = {}
    for mt, form in sources.items():
        if mt not in tables:
            continue
        x, y = _strictly(*pointwise(form))  # a step survives only at the source's own temperature
        hx, hy = (np.asarray(a, dtype=float) for a in tables[mt])
        selected = (x >= hx[0]) & (x <= min(hi, hx[-1]))
        if not selected.any():
            continue
        e, reference = x[selected], y[selected]
        if clip:
            reference = np.maximum(reference, 0.0)
        delivered = algebra.evaluate(hx, hy, algebra.LINLIN, e, outside="hold")
        tolerance = (thinning / thermalFactor(e) * np.maximum(np.abs(reference), THINNING_CHECK_FLOOR)
                     + HEATED_FLOOR)
        ratio = np.abs(delivered - reference) / tolerance
        worst[str(mt)] = float(ratio.max())
        if worst[str(mt)] > 1:
            i = int(np.argmax(ratio))
            raise DopplerConvergenceError("thinning-check", f"MT{mt} at {temperature:g} K is {ratio[i]:.3g} "
                                          f"times its tolerance at {e[i]:.6g} eV after thinning",
                                          energy=float(e[i]))
    return worst
