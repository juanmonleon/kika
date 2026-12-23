"""Tables as the G4NDL writers need them, and the target mass they share."""
from __future__ import annotations

from contextlib import contextmanager
from typing import List, Optional, Sequence, Tuple

import numpy as np

from kika.g4ndl.exceptions import G4NDLUnsupportedError
from kika.nuclear_data.model import Regions1d, XYs1d

__all__ = ["STEP_WIDTH", "linearTable", "linearCrossSections", "histogramSteps", "targetMassOf"]

#: To what a cross section under another ENDF law is made lin-lin, as the HDF5 writer does.
SIGMA_TOLERANCE = 1.0e-4

#: Relative width of a written step. Geant4 takes two nodes within 1e-6 as one,
#: and its photon spectra (``G4ParticleHPPartial``) misread an exact repeat.
STEP_WIDTH = 1.0e-5


def linearTable(form, what: str) -> Tuple[np.ndarray, np.ndarray]:
    """``(x, y)`` of a lin-lin table, its regions joined with a repeated x at a jump."""
    if not isinstance(form, (XYs1d, Regions1d)):
        raise G4NDLUnsupportedError(f"{what} is a {type(form).__name__}; G4NDL holds one "
                                    f"pointwise table here")
    x, y, pairs = form.toEndfRegions()
    codes = sorted({int(c) for _, c in pairs})
    if codes != [2]:
        raise G4NDLUnsupportedError(f"{what} has interpolation codes {codes}; Geant4 reads "
                                    f"it lin-lin. Linearise it first")
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


@contextmanager
def linearCrossSections(suite, label: str, report):
    """*suite* with its *label* cross sections lin-lin and not negative while the block runs: a
    reconstruction keeps MF3's own laws outside the resonances (U-235's MT800) and the values
    a formalism takes below zero. A suite read from G4NDL keeps its own."""
    from kika.algebra import interval_laws, to_linlin

    kept, linearised = [], []
    fromG4NDL = getattr(getattr(suite, "provenance", None), "sourceFormat", None) == "g4ndl"
    try:
        for reaction in [*suite.sums, *suite.reactions]:
            forms = getattr(reaction.crossSection, "forms", None) or {}
            form = forms.get(label)
            if not isinstance(form, (XYs1d, Regions1d)):
                continue
            x, y, pairs = form.toEndfRegions()
            x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
            linear = {int(c) for _, c in pairs} <= {2}
            negative = not fromG4NDL and bool(np.any(y < 0))
            if linear and not negative:
                continue
            if not linear:
                x, y = to_linlin(x, y, interval_laws(len(x), pairs), tol=SIGMA_TOLERANCE)
                linearised.append(reaction.ENDF_MT)
            if negative:
                lowest = int(np.argmin(y))
                report.approximated(f"MT{reaction.ENDF_MT}: {int(np.sum(y < 0))} negative cross-section "
                                    f"value(s), down to {y[lowest]:.3e} b at {x[lowest]:g} eV, set to 0")
                y = np.maximum(y, 0.0)
            axes = form.axes
            if axes is None and isinstance(form, Regions1d) and form.function1ds:
                axes = form.function1ds[0].axes
            kept.append((reaction, form))
            forms[label] = XYs1d(xs=x, ys=y, axes=axes, label=form.label)
        if linearised:
            report.approximated(f"cross sections of MT{linearised} made lin-lin "
                                f"to {SIGMA_TOLERANCE:g}: Geant4 reads every one lin-lin")
        yield suite
    finally:
        for reaction, form in kept:
            reaction.crossSection.forms[label] = form


def histogramSteps(x: Sequence[float], y: Sequence[float], pairs: Sequence[Tuple[int, int]],
                   ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """``(x, y, pairs)`` of the same function, each code-1 region as lin-lin steps.

    Geant4 integrates a code 1 as a histogram and interpolates and samples it
    lin-lin, so the step has to be in the points (:data:`STEP_WIDTH`).
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    law = np.empty(max(x.size - 1, 0), dtype=int)
    start = 0
    for nbt, code in pairs:
        law[start:int(nbt) - 1] = int(code)
        start = int(nbt) - 1
    xs, ys, codes = [x[0]], [y[0]], []
    for i, code in enumerate(law.tolist()):
        if code != 1:
            codes.append(code)
            xs.append(x[i + 1])
            ys.append(y[i + 1])
            continue
        codes.append(2)
        xs.append(x[i + 1])
        ys.append(y[i])
        if i + 2 < x.size and y[i + 1] != y[i]:
            room = x[i + 2] - x[i + 1]
            if room > 0:
                codes.append(2)
                xs.append(x[i + 1] + min(STEP_WIDTH * (abs(x[i + 1]) or room), 0.5 * room))
                ys.append(y[i + 1])
    out: List[Tuple[int, int]] = []
    for i, code in enumerate(codes):
        if out and out[-1][1] == code:
            out[-1] = (i + 2, code)
        else:
            out.append((i + 2, code))
    return np.array(xs), np.array(ys), out or [(x.size, 2)]


def targetMassOf(suite, *provenances) -> Optional[float]:
    """The target's mass in neutron masses: a provenance's AWR, else the suite's PoPs."""
    for p in (*provenances, getattr(suite, "provenance", None)):
        for name in ("targetMass", "awr"):
            value = getattr(p, name, None)
            if value is not None:
                return float(value)
    from kika._constants import NEUTRON_MASS_AMU
    from kika.endf.model_adapter.mf1_header import _massAmu

    pops = getattr(suite, "PoPs", None)
    if pops is None:
        return None
    target = _massAmu(pops.get(suite.target))
    return None if target is None else target / (_massAmu(pops.get("n")) or NEUTRON_MASS_AMU)
