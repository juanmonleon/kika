"""The energies the heat is given at: those of the cross sections, and what lin-lin needs between them.

A heat is cross sections, lin-lin by construction, times energies per reaction, which are not.
"""
from __future__ import annotations

import dataclasses
from typing import Dict, List, Tuple

import numpy as np

from kika.algebra import LINLIN, evaluate

from . import heating
from .heating import CAPTURE_DAMAGE_ERROR, FISSION_MTS, HeatingResult, _damageScale, _elasticCutoff, _recoilThreshold, _yieldNodes, displacementEnergy

__all__ = ["HEATING_TOLERANCE", "heatingOnGrid"]

#: Relative error of MT301, MT901 and MT444 read lin-lin between two energies.
HEATING_TOLERANCE = 1.0e-3

#: A step of the evaluation is given by two energies this close, as in the cross sections.
_FACE = 1.0e-12

#: An interval this narrow holds a step, which no energy added inside it removes.
_NARROW = 1.0e-9

_PROBES = np.array([0.25, 0.5, 0.75])


def heatingOnGrid(suite, grid, sigma: Dict[int, np.ndarray], *, awr: float, Z: int, tolerance: float = HEATING_TOLERANCE,
                  kept=None, **options) -> Tuple[np.ndarray, Dict[int, np.ndarray], HeatingResult, List[tuple]]:
    """:func:`~kika.processing.heating.heatingOf` on ``grid`` with the energies it takes for lin-lin to hold.

    ``sigma`` is lin-lin on ``grid``, so an energy added leaves every cross section as it was. Returns
    the grid, the cross sections on it, the result, and ``(energy, error)`` of each interval left with a step inside.
    """
    grid = np.asarray(grid, dtype=float)
    kept = {} if kept is None else kept
    ed = displacementEnergy(Z) if options.get("ed") is None else options["ed"]
    if ed:
        # The damage has a corner where the hardest elastic recoil reaches the threshold.
        onset = float(_elasticCutoff(_recoilThreshold(ed, Z, awr, Z, awr), awr))
        if grid[0] < onset < grid[-1] and np.min(np.abs(grid / onset - 1.0)) > _NARROW:
            sigma = {mt: _read(onset, grid, values) for mt, values in sigma.items()}
            grid = np.insert(grid, np.searchsorted(grid, onset), onset)
    known = CAPTURE_DAMAGE_ERROR * _damageScale(ed or 0.0)
    capture = sigma.get(102, np.zeros(len(grid)))
    parts: List[HeatingResult] = []
    anchors = _anchors(grid, sigma, options.get("evaluation"))

    def compute(points):
        at = {mt: evaluate(grid, v, LINLIN, points, outside="hold") for mt, v in sigma.items()}
        parts.append(heating.heatingOf(suite, points, at, awr=awr, Z=Z, kept=kept, **options))

    compute(np.union1d(grid, anchors))
    given = _givenEnergies(suite, options.get("evaluation"))
    result = parts[0] if len(parts[0].grid) == len(grid) else _joined(parts, grid)
    low, high = _doubtful(grid, sigma, result, given, tolerance, known * capture)
    paired = np.diff(grid) <= 3.0 * _FACE * grid[1:]
    lefts, rights = grid[:-1][paired], grid[1:][paired]
    nodes, steps, moved = [grid], [], {}
    while len(low):
        probes = low[:, None] + (high - low)[:, None] * _PROBES
        compute(np.unique(np.concatenate([anchors, low, high, *_faces(low, high, grid[-1]), probes.ravel()])))
        energies, index = np.unique(np.concatenate([p.grid for p in parts]), return_index=True)
        table = np.concatenate([_promised(p) for p in parts], axis=1)[:, index]

        def value(points):
            return table[:, np.searchsorted(energies, points)]

        def apart(points, delivered):
            exact = value(points)
            floor = np.repeat(1.0e-12 * points[None], len(exact), axis=0)
            floor[0] += known * evaluate(grid, capture, LINLIN, points, outside="hold")
            return np.max(np.abs(exact - delivered) / (np.abs(exact) + floor / tolerance), axis=0)

        def error(low, high, probes):
            a, b = value(low)[..., None], value(high)[..., None]
            return np.max(apart(probes, a + (b - a) * _PROBES), axis=1)

        wrong = error(low, high, probes) > tolerance
        low, high, probes = low[wrong], high[wrong], probes[wrong]
        right, left = _faces(low, high, grid[-1])
        after, before = apart(right, value(low)) > tolerance, apart(left, value(high)) > tolerance
        for changes, face, end, step in ((after, right, low, rights), (before, left, high, lefts)):
            # Where the cross sections have the step too, its two energies are there and take the values of each side.
            there = changes & np.isin(end, step)
            moved.update(zip(end[there], face[there]))
            nodes.append(face[changes & ~there])
        low, high = np.where(after, right, low), np.where(before, left, high)
        size = error(low, high, probes)
        narrow = high - low <= _NARROW * high
        steps += [(float(e), float(s)) for e, s in zip(high[narrow], size[narrow]) if s > tolerance]
        wrong = (size > tolerance) & ~narrow
        cuts = [_cut(*one, given, tolerance) for one in zip(low[wrong], high[wrong], size[wrong])]
        nodes += [c[1:-1] for c in cuts]
        low, high = (np.concatenate([np.zeros(0)] + [c[side] for c in cuts]) for side in (slice(None, -1), slice(1, None)))
        faces = high - low <= 3.0 * _FACE * high
        low, high = low[~faces], high[~faces]
    final = np.unique(np.concatenate(nodes))
    if len(final) > len(grid) or moved:
        sigma = {mt: evaluate(grid, v, LINLIN, final, outside="hold") for mt, v in sigma.items()}
        capture = evaluate(grid, capture, LINLIN, final, outside="hold")
        grid, result = final, _joined(parts, final, moved)
    return grid, sigma, dataclasses.replace(result, notes=result.notes + _faintCapture(result, capture, known, tolerance)), steps


def _faintCapture(result, capture, known, tolerance) -> List[str]:
    """What the report says where the absolute error of a capture, once computed and once read, is the larger."""
    faint = result.grid[2.0 * known * capture > tolerance * np.abs(result.damage)]
    if not len(faint):
        return []
    return [f"damage: from {faint[0]:.4g} to {faint[-1]:.4g} eV ({len(faint)} of the {len(result.grid)} energies) MT444 is so small that "
            f"its error is {2.0 * known:g} eV per capture, more than {tolerance:g} of it"]


def _faces(low, high, end):
    """The energies next to the ends of each interval, inside it; the last of the grid has its own one ULP below."""
    return low * (1.0 + _FACE), np.where(high == end, np.nextafter(high, 0.0), high * (1.0 - _FACE))


def _cut(low, high, size, given, tolerance) -> np.ndarray:
    """The ends of an interval and where to divide it: at energies of the evaluation, where a law can break, or evenly."""
    cuts = np.linspace(low, high, int(np.clip(np.ceil(np.sqrt(1.2 * size / tolerance)), 2, 8)) + 1)
    inside = given[(given > low * (1.0 + _NARROW)) & (given < high * (1.0 - _NARROW))]
    if len(inside):
        nearest = np.argmin(np.abs(inside[:, None] - cuts[1:-1]), axis=0)
        return np.concatenate([[low], inside[np.unique(nearest)], [high]])
    return cuts


def _givenEnergies(*suites) -> np.ndarray:
    """The incident energies the distributions and multiplicities of the suites are given at."""
    found = [np.zeros(0)]

    def visit(form):
        for region in getattr(form, "function2ds", None) or [form]:
            found.append([float(t.outerDomainValue) for t in getattr(region, "function1ds", None) or ()
                          if getattr(t, "outerDomainValue", None) is not None])
        for part in [getattr(form, name, None) for name in ("energy", "angular", "f")]:
            if part is not None:
                visit(part)
        for term in getattr(form, "weighted", None) or ():
            visit(term.functional)

    for suite in suites:
        for reaction in [r for name in ("reactions", "sums", "orphanProducts") for r in getattr(suite, name, None) or ()]:
            for product in getattr(getattr(reaction, "outputChannel", None), "products", None) or ():
                found.append(_yieldNodes(product))
                for form in product.distribution.forms.values() if product.distribution is not None else ():
                    visit(form)
    return np.unique(np.concatenate(found))


def _read(energy, grid, values):
    return np.insert(values, np.searchsorted(grid, energy), evaluate(grid, values, LINLIN, energy, outside="hold"))


def _promised(result) -> np.ndarray:
    """MT444 and, where they can be given, MT301 and MT901."""
    rows = [result.damage]
    if result.complete:
        rows += [heat if fission is None else heat + fission for heat, fission in
                 ((result.kerma, result.fissionKerma), (result.kermaLocal, result.fissionKermaLocal))]
    return np.stack(rows)


def _terms(result, sigma):
    """For each row of :func:`_promised`, the ``(energy per reaction, cross section)`` it is the sum of."""
    reactions = [(energies, sigma[mt]) for mt, energies in result.perReaction.items() if mt in sigma]
    rows = [[(energies[column], cross) for energies, cross in reactions] for column in ((2, 0, 1) if result.complete else (2,))]
    if result.complete:
        rows[2] += [(result.photonEnergy[mt], cross) for mt, cross in result.photonCross.items()]
        if result.fissionKerma is not None:
            cross = np.sum([sigma[mt] for mt in result.perReaction if mt in FISSION_MTS and mt in sigma], axis=0)
            for row, heat in zip(rows[1:], (result.fissionKerma, result.fissionKermaLocal)):
                row.append((np.divide(heat, cross, out=np.zeros(len(heat)), where=cross > 0), cross))
    return rows


def _anchors(grid, sigma, evaluation) -> np.ndarray:
    """The energies every computation has, so that what it takes from the ends of its grid is always the same: those
    of the grid, and where each reaction and each product of ``evaluation`` opens."""
    found = [grid[[0, -1]]]
    for values in sigma.values():
        live = np.flatnonzero(np.asarray(values) > 0)[:1]
        found += [grid[np.maximum(live - 1, 0)], grid[live]]
    for reaction in getattr(evaluation, "reactions", None) or ():
        for product in reaction.outputChannel.products:
            nodes = np.unique(_yieldNodes(product))
            if len(nodes):
                first = np.flatnonzero(product.multiplicity.form.evaluate(nodes))[:1]
                found += [nodes[first], nodes[np.maximum(first - 1, 0)], nodes[np.maximum(first - 1, 0)] * (1.0 + _FACE)]
    found = np.unique(np.concatenate(found))
    return found[(found >= grid[0]) & (found <= grid[-1])]


def _doubtful(grid, sigma, result, given, tolerance, known):
    """The intervals where lin-lin could miss: wider than 1 %, with an energy of the evaluation inside, or whose
    ends do not bound the error below ``tolerance``.

    For energies per reaction that go one way across the interval, the error is at most
    ``Σ |Δk| σ / 2 + |Σ Δk Δσ| / 4``.
    """
    width = np.diff(grid)
    doubt = width > 0.01 * grid[1:]
    inside = given[(given > grid[0]) & (given < grid[-1]) & ~np.isin(given, grid)]
    doubt[np.searchsorted(grid, inside) - 1] = True
    totals = np.abs(_promised(result))
    totals[0] += known / tolerance
    for total, terms in zip(totals, _terms(result, sigma)):
        straight, crossed = np.zeros(len(width)), np.zeros(len(width))
        for energies, cross in terms:
            change = np.diff(energies)
            straight += np.abs(change) * (cross[1:] + cross[:-1]) / 4.0
            crossed += change * np.diff(cross) / 4.0
        doubt |= straight + np.abs(crossed) > tolerance * (total[1:] + total[:-1]) / 2.0
    doubt &= width > _NARROW * grid[1:]
    return grid[:-1][doubt], grid[1:][doubt]


def _joined(parts, grid, moved=None) -> HeatingResult:
    """The results of ``parts`` read at the energies ``grid``, or at the one ``moved`` gives for some; ``parts`` have them all."""
    energies, index = np.unique(np.concatenate([p.grid for p in parts]), return_index=True)
    index = index[np.searchsorted(energies, [(moved or {}).get(e, e) for e in grid.tolist()])]

    def pick(values):
        if isinstance(values[0], np.ndarray):
            return np.concatenate(values)[index]
        if isinstance(values[0], dict):
            return {key: pick([v[key] for v in values]) for key in values[0]}
        if isinstance(values[0], tuple) and any(isinstance(v, np.ndarray) for v in values[0]):
            return tuple(pick(column) for column in zip(*values))
        return values[0]

    fields = {f.name: pick([getattr(p, f.name) for p in parts]) for f in dataclasses.fields(HeatingResult)}
    return dataclasses.replace(parts[0], **{**fields, "grid": grid})
