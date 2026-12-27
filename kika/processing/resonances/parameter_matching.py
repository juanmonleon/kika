"""Pairing of the resonances of a parameter covariance with those of the evaluation.

ENDF-6 identifies a resonance by its energy and spin, and requires every resonance with
a covariance to be one of File 2 (sections 32.2 and 32.3).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

__all__ = ["ListedResonance", "UnmatchedResonanceError", "listed_resonances", "match_resonances"]

#: An ENDF-6 number holds six or seven figures: two copies of an energy agree to this.
ENERGY_RTOL = 1e-5


@dataclass(frozen=True)
class ListedResonance:
    """A resonance as listed: its spin J (or the index of its spin group), energy in eV and widths by name."""
    state: float
    energy: float
    widths: dict = field(default_factory=dict)


class UnmatchedResonanceError(ValueError):
    """Resonances with a covariance that the evaluation does not have.

    ``rows`` holds their indices and ``found`` the level of each resonance, -1 for those.
    """

    def __init__(self, message, found=()):
        super().__init__(message, found)
        self.found = found
        self.rows = tuple(i for i, level in enumerate(found) if level == -1)

    def __str__(self):
        return self.args[0]


def listed_resonances(form):
    """The resonances of a parameter covariance matrix, one per link of its rows."""
    out = []
    for link in form.parameters:
        values = form.parameterValues[link.matrixStartIndex:link.matrixStartIndex + link.nParameters]
        widths = dict(zip(link.parameterNames, map(float, values)))
        out.append(ListedResonance(link.state, widths.pop("ER"), widths))
    return out


def _apart(a, b):
    """Largest relative difference between the widths both list."""
    pairs = [(abs(a.widths[n] - b.widths[n]), abs(a.widths[n]), abs(b.widths[n])) for n in a.widths.keys() & b.widths.keys()]
    return max((d / max(x, y) for d, x, y in pairs if d), default=0.)


def match_resonances(resonances, levels):
    """Index in ``levels`` of each of ``resonances``, never the same one twice.

    The energies agree to 1e-5 and |J| is the same; the widths decide between several.

    Raises
    ------
    UnmatchedResonanceError
        If a resonance has no level of its own.
    """
    energy = np.array([lv.energy for lv in levels], dtype=float)
    state = np.array([abs(lv.state) for lv in levels], dtype=float)
    order = np.argsort(energy, kind="stable")
    ordered = energy[order]
    found = np.full(len(resonances), -1)
    near, wanted = [], np.zeros(len(levels), dtype=int)
    for r in resonances:
        reach = ENERGY_RTOL * abs(r.energy)
        lo = np.searchsorted(ordered, r.energy - reach, side="left")
        hi = np.searchsorted(ordered, r.energy + reach, side="right")
        candidates = [k for k in order[lo:hi] if abs(state[k] - abs(r.state)) < 1e-3]
        wanted[candidates] += 1
        near.append(candidates)
    shared = []
    for i, candidates in enumerate(near):
        if len(candidates) == 1 and wanted[candidates[0]] == 1:
            found[i] = candidates[0]
        elif candidates:
            shared.append(i)
    if shared:
        columns = sorted({k for i in shared for k in near[i]})
        none = 1e6
        cost = np.full((len(shared), len(columns)), none)
        for a, i in enumerate(shared):
            for k in near[i]:
                cost[a, columns.index(k)] = _apart(resonances[i], levels[k])
        for a, b in zip(*linear_sum_assignment(cost)):
            if cost[a, b] < none:
                found[shared[a]] = columns[b]
    if (found < 0).any():
        lost = [r for r, level in zip(resonances, found) if level < 0]
        raise UnmatchedResonanceError(f"{len(lost)} of {len(resonances)} resonances with a covariance are not in the evaluation "
                                      f"(first: {lost[0].energy:.6g} eV, state {lost[0].state:g})", found)
    return found
