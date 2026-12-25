"""The Q of a reaction whose residual breaks up, where the evaluation's QM leaves the breakup out."""
from __future__ import annotations

from typing import Dict, Optional

__all__ = ["breakupQ"]

#: QM is the first step's, and the breakup is worth telling apart from it, within this (eV).
_SAME = 5.0e4
#: Flags of a residual that does not break up: none, photons, conversion electrons and pairs.
_WHOLE = (0, 31, 39, 40)


def breakupQ(mt: int, lr: int, QM: float, QI: float, zaTarget: int, yields: Dict[int, float],
             photons: float) -> Optional[float]:
    """The Q (eV) of what the reaction emits, from the masses of AME2020; ``None`` where ``QM`` stands.

    ``yields`` are those of the light particles its products state (``LR=1``), by ZA, and
    ``photons`` the energy (eV) of those of a level, which the part that does not break up takes.
    """
    from kika.endf.checks.data.context import AMU_EV
    from kika.endf.checks.data.reactions import emitted, mass_u, q_from_masses, residual_za
    from kika.endf.model_adapter.derive.reactions import LR_PRODUCTS
    from kika.hdf5.processing import _PID_ZA

    first = emitted(mt) if 51 <= mt <= 91 or 600 <= mt <= 849 else None
    step = q_from_masses(zaTarget, 1, mt) if first and lr not in _WHOLE else None
    if step is None or abs(QM - step) > _SAME:
        return None
    left = residual_za(zaTarget, 1, mt)
    if lr == 1:
        more = {za: y - first.get(za, 0) for za, y in yields.items()}
        parts = [(y, [left - za, za]) for za, y in more.items() if y > 0.005]
    else:
        fragments = {_PID_ZA[pid]: n for pid, n in LR_PRODUCTS.get(lr, {}).items()}
        heavy = left - sum(za * n for za, n in fragments.items())
        stays = min(1.0, photons / (step - QI)) if mt != 91 and step > QI else 0.0
        parts = [(1.0 - stays, [heavy] * (heavy > 0) + [za for za, n in fragments.items() for _ in range(n)])]
    Q = step
    for share, pieces in parts:
        masses = [mass_u(za) for za in [left, *pieces]]
        if any(mass is None for mass in masses):
            return None
        Q += share * (masses[0] - sum(masses[1:])) * AMU_EV
    return Q if abs(Q - step) > _SAME else None
