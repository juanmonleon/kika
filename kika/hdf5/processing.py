"""An evaluation → the processed suite the OpenMC encoder writes.

:func:`processSuite` takes a suite decoded from ENDF or GNDS (``eval`` forms)
and builds a **new** suite in the shape ``kika.hdf5.neutron_encode``
serialises, without editing the one it was given:

1. **0 K** (``recon``): the suite's ``recon`` forms, or kika's resonance
   reconstruction (:func:`kika.processing.resonances.reconstruct_suite`).
2. **Each temperature** (``heated_<T>``): kika's free-gas broadening
   (:func:`kika.processing.doppler.broaden_suite`) over the whole range of
   the evaluation, or up to ``thnmax`` when one is given, with the 0 K cross
   sections above it. Every reaction is then on one grid per temperature, each
   from its threshold index.
3. **Reactions**: every exclusive
   partial; the redundant sums 16, 103-107 -- rebuilt from their levels when
   the evaluation does not give them, as ``from_ace`` does for depletion -- and
   18 when the fission chances are given; gas production 203-207 as
   Σ multiplicity × σ over the reactions that emit p, d, t, ³He, α (what
   GASPR computes); KERMA 301/901 and damage 444 from the products left behind and the Lindhard
   partition (:mod:`kika.processing.heating`) and the URR probability tables by
   ladder sampling (:mod:`kika.processing.resonances.probability_tables`). NJOY
   is not run: kika computes every piece of a neutron file. MT4 is written only when the
   URR tables name it (summed from the levels) or for photons stated on it.
4. **Distributions and yields** tabulated with their CDF
   (:mod:`kika.processing.tabulation`); neutrons and photons only, the
   products OpenMC's files carry.
5. **Fission**: the prompt neutron, the delayed families (yield ν_d·p_g),
   the total ν̄, and ``fission_energy_release`` after OpenMC's Sher-Beck step.

The temperatures are named and valued as ACE headers carry them (kT in MeV to
five significant figures), which is what the official libraries' ``kTs`` hold.
"""
from __future__ import annotations

import contextvars
import copy
import math
import os
import re
from dataclasses import dataclass, field, replace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from kika import algebra
from kika.nuclear_data.model.endf_conversion import reactionQI
from kika.processing.gas_production import (_LIGHT_ZA, _PID_ZA, EMITTED_BY_MT, GAS_SERIES,  # noqa: F401
                                            gasMultiplicities, gasState, requireProducts)
from kika.processing.photon_production import (SIGMA_GAMMA, noteDelayedPhotons, notePhotons, productionOf,
                                               productions, requirePhotons)

from .exceptions import HDF5FormatError
from .names import (EVAL_LABEL, FISSION_MTS, K_BOLTZMANN, MONTE_CARLO_LABEL, PHOTON_LINES, RECON_LABEL,
                    heatedLabel, temperatureName, urrLabel)

__all__ = ["processSuite", "aceKT", "GAS_MTS", "gasMultiplicities", "DEFAULT_THNMAX"]

#: ``None``: broaden the whole range of the evaluation.
DEFAULT_THNMAX = None

#: Gas production MT → the light particle it counts (GASPR).
GAS_MTS = {203: "H1", 204: "H2", 205: "H3", 206: "He3", 207: "He4"}

#: Sum MTs rebuilt from their levels when absent (``neutron.py:618-632``).
LEVEL_SUMS = {16: range(875, 892), 103: range(600, 650), 104: range(650, 700),
              105: range(700, 750), 106: range(750, 800), 107: range(800, 850),
              4: range(51, 92)}

#: Never written: the C++ rebuilds them (or reads reaction_001 as elastic).
NEVER = (1, 3, 27, 101)


def _m():
    from kika.nuclear_data import model

    return model


def aceKT(temperature: float) -> float:
    """kT in eV: ``temperature * k_B`` rounded to six significant figures.

    ``k_B = 8.617333262e-05 eV/K``. The official libraries hold the five figures of
    an ACE header: at 293.6 K, 0.0253 where this gives 0.0253005.

    Parameters
    ----------
    temperature
        Temperature in K.

    Returns
    -------
    float
        kT in eV.
    """
    return float(f"{temperature * K_BOLTZMANN * 1e-6:.5E}") * 1.0e6


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------

def metastableIndex(suite) -> int:
    """The target's isomer number, 0 for a ground state: ``Am242_m1`` is 1.

    MF1/451's LISO when the suite was read from ENDF, the ``metastable``
    attribute of an OpenMC file, else the ``metaStable`` alias PoPs gives the
    target (GNDS). The level index is not it: Am-242m1 is level 2.
    """
    fields = getattr(suite.provenance, "headerFields", None) or {}
    if fields.get("liso"):
        return int(fields["liso"])
    attributes = getattr(suite.provenance, "attributes", None) or {}
    if attributes.get("metastable"):
        return int(attributes["metastable"])
    aliases = getattr(suite.PoPs, "aliases", None) or {}
    return next((int(a.metaStableIndex) for a in aliases.values() if a.pid == suite.target), 0)


def _flatten(form) -> Tuple[np.ndarray, np.ndarray]:
    m = _m()
    if isinstance(form, m.XYs1d):
        return form.xs, form.ys
    if isinstance(form, m.Regions1d):
        x, y, _ = form.toEndfRegions()
        return np.asarray(x, float), np.asarray(y, float)
    raise HDF5FormatError(f"a pointwise cross section is needed, got {type(form).__name__}")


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


def _onGrid(form, grid) -> np.ndarray:
    x, y = _flatten(form)
    x, y = _strictly(x, y)
    return algebra.evaluate(x, y, algebra.LINLIN, grid, outside="zero")


def _threshold(values: np.ndarray, firstEnergy: float, grid: np.ndarray) -> int:
    """The threshold index: the grid point where the reaction's own data start."""
    index = int(np.searchsorted(grid, firstEnergy, side="left"))
    return max(0, min(index, len(grid) - 1))


@dataclass
class _Leaf:
    reaction: object
    container: str
    mt: int


# ----------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------

def _pointwise(form) -> bool:
    m = _m()
    return isinstance(form, (m.XYs1d, m.Regions1d))


def _fromLabel(suite, label):
    """A copy whose evaluated forms are the ``label`` ones where they exist.

    What a perturbation run's realisation looks like to this module: the
    sample's forms sit beside the evaluation under a ``realization`` label
    (:mod:`kika.sampling.model_perturbation`), and processing the sample is
    processing those forms -- cross sections, multiplicities, distributions --
    and the evaluation everywhere the sample left alone.
    """
    work = copy.deepcopy(suite)
    for container in ("reactions", "sums", "fissionComponents", "productions", "orphanProducts",
                      "incompleteReactions"):
        for reaction in getattr(work, container):
            _promote(reaction.crossSection, label)
            channel = reaction.outputChannel
            products = list(channel.products)
            if channel.fissionFragmentData is not None:
                products += [d.product for d in channel.fissionFragmentData.delayedNeutrons
                             if d.product is not None]
            for product in products:
                if product.multiplicity is not None:
                    _promote(product.multiplicity, label)
                if product.distribution is not None:
                    _promote(product.distribution, label)
    for total in work.sums.multiplicitySums:
        if total.multiplicity is not None:
            _promote(total.multiplicity, label)
    return work


def _promote(component, label):
    if label in component.forms:
        form = component.forms.pop(label)
        component.forms[EVAL_LABEL] = form


def _mf3HoldsTheResonances(suite) -> bool:
    """The evaluated cross sections already include the resonance contribution.

    True for ENDF LRP=2 (parameters given for information, MF3 complete) and
    LRP<=0 (no parameters to add), or when the suite has no resonance regions.
    LRP=1 -- the common case -- puts only the background in MF3, pointwise as
    every MF3 is, so the shape of the forms says nothing.
    """
    resonances = suite.resonances
    if resonances is None or (not resonances.resolved and resonances.unresolved is None):
        return True
    fields = getattr(suite.provenance, "headerFields", None) or {}
    lrp = fields.get("lrp")
    return lrp is not None and int(lrp) != 1


def _reconstructed(suite, context, report, workers=None):
    """The suite with a ``recon`` style, reconstructed if it has none.

    A suite whose cross sections are already pointwise everywhere -- read from
    a tape whose MF3 holds the 0 K reconstruction (LRP=2), as a perturbation
    run's base tape does -- takes them as its ``recon`` forms unchanged.
    """
    if RECON_LABEL in suite.styles.labels:
        return suite
    m = _m()
    from kika.processing.resonances.suite import _entries

    entries = _entries(suite)
    if _mf3HoldsTheResonances(suite) and all(_pointwise(r.crossSection.forms.get(EVAL_LABEL))
                                             for r in entries.values()):
        working = copy.deepcopy(suite)
        for reaction in _entries(working).values():
            reaction.crossSection[RECON_LABEL] = reaction.crossSection[EVAL_LABEL]
        from datetime import date
        working.styles.add(m.CrossSectionReconstructed(label=RECON_LABEL, derivedFrom=EVAL_LABEL,
                                                       date=date.today().isoformat()))
        report.warn("the evaluated cross sections are pointwise (the 0 K reconstruction is in the "
                    "file) and were taken as the 0 K forms")
        return working
    from kika.endf.reconstruction import DEFAULT_MAX_POINTS
    from kika.processing.resonances import (ReconstructionOptions, attach_reconstruction,
                                            reconstruct_suite)

    working = copy.deepcopy(suite)
    # Orphan products (MF13 photons on a sum, MT4/103-107) carry production
    # cross sections with no resonance contribution, under the sum's MT; the
    # reconstructor takes the shared MT as ambiguous. They sit out.
    orphans = working.orphanProducts
    working.orphanProducts = type(orphans)()
    # The point budget kika.endf.reconstruct_endf reconstructs with (U-238
    # needs more than the engine's default).
    result = reconstruct_suite(working, context,
                               options=ReconstructionOptions(max_points=DEFAULT_MAX_POINTS),
                               workers=workers)
    attach_reconstruction(working, result, workers=workers)
    working.orphanProducts = orphans
    report.warn("the 0 K cross sections were reconstructed by kika from the resonance "
                "parameters (kika.processing.resonances)")
    return working


#: The tolerance a 0 K form under another law is re-expressed lin-lin to:
#: ten times inside the thinning tolerance, so the two errors do not add up
#: to more than the official files' 0.1 %.
LINEARISATION_TOLERANCE = 1.0e-4


def _linearised(suite, report):
    """Every ``recon`` form re-expressed lin-lin (OpenMC interpolates lin-lin only).

    Outside the resonance region a reconstruction keeps MF3 as the evaluation
    states it, and MF3 may use any of ENDF's laws; RECONR linearises them to its
    tolerance, and so does this, with :func:`kika.algebra.to_linlin`.
    """
    m = _m()
    from kika.algebra import interval_laws, to_linlin
    from kika.processing.resonances.suite import _entries

    changed = []
    for reaction in _entries(suite).values():
        form = reaction.crossSection.forms.get(RECON_LABEL)
        if form is None:
            continue
        regions = form.function1ds if isinstance(form, m.Regions1d) else [form]
        if all(r.interpolation == m.Interpolation.linlin for r in regions):
            continue
        whole = form if isinstance(form, m.Regions1d) else m.Regions1d(function1ds=[form])
        x, y, pairs = whole.toEndfRegions()
        lx, ly = to_linlin(x, y, interval_laws(len(x), pairs), tol=LINEARISATION_TOLERANCE)
        reaction.crossSection[RECON_LABEL] = _pieces(lx, ly)
        changed.append(reaction.ENDF_MT)
    if changed:
        report.approximated(f"0 K cross sections of MT{changed} re-expressed lin-lin to "
                            f"{LINEARISATION_TOLERANCE:g} (RECONR does the same to its tolerance)")


def _pieces(x, y):
    """A lin-lin table as one XYs1d, or a regions1d cut at each step (a repeated abscissa)."""
    m = _m()
    from kika.algebra import LINLIN, split_at_discontinuities

    pieces = split_at_discontinuities(np.asarray(x, float), np.asarray(y, float),
                                      np.full(max(len(x) - 1, 0), LINLIN))
    forms = [m.XYs1d(xs=px, ys=py) for px, py, _ in pieces]
    if len(forms) == 1:
        forms[0].label, forms[0].axes = RECON_LABEL, m.crossSectionAxes()
        return forms[0]
    return m.Regions1d(function1ds=forms, axes=m.crossSectionAxes(), label=RECON_LABEL)


def _dopplerSource(form, lo, top, flat=None):
    """``form`` on exactly ``[lo, top]``, zero-padded below its start, cut at steps.

    ``broaden_suite`` asks every leaf to cover one common domain; only the
    region below the broadening ceiling matters, so each leaf is cut at the
    shortest leaf's end (above the ceiling) and, if it starts late, padded with
    zeros from ``lo`` -- what it is there. ``flat`` is ``_flatten(form)``, when known.
    """
    flat = _flatten(form) if flat is None else flat
    x, y = flat
    keep = x <= top
    x, y = x[keep], y[keep]
    if x[-1] < top:
        x, y = np.append(x, top), np.append(y, algebra.evaluate(*flat, algebra.LINLIN, top, outside="hold"))
    if x[0] > lo:
        if y[0] != 0.0:
            x, y = np.concatenate([[lo, x[0]], x]), np.concatenate([[0.0, 0.0], y])
        else:
            x, y = np.concatenate([[lo], x]), np.concatenate([[0.0], y])
    return _pieces(x, y)


HEATED_CONTAINERS = ("reactions", "fissionComponents")
"""Where the leaves that are broadened live; the cross section an orphan product carries stays at 0 K."""

CHUNK_KNOTS = 4000
"""Source knots per energy chunk of a reaction (see ``_broadenPlan``)."""


def _broadenPlan(suite, thnmax, options=None):
    """What ``_broadened`` broadens, independent of the temperature.

    ``(entries, leaves, lo, hi, tasks)``; each task is ``(keys, domain)``, one
    leaf broadened on the output domain ``domain``.
    """
    from kika.processing.resonances.suite import _entries, _graph

    # Orphan photon products (MF13 on a sum) carry no 0 K form: nothing to broaden.
    entries = {k: r for k, r in _entries(suite).items() if RECON_LABEL in r.crossSection.forms}
    graph, _ = _graph(entries, RECON_LABEL)
    leaves = [k for k in entries if k not in graph]
    lows = [_flatten(entries[k].crossSection[RECON_LABEL])[0][0] for k in leaves]
    lo = float(min(lows))
    domainHi = float(max(_flatten(entries[k].crossSection[RECON_LABEL])[0][-1] for k in leaves))
    hi = min(float(thnmax), domainHi)
    from kika.processing.doppler import core as dopplerCore, _blocks
    native = (dopplerCore._native is not None
              and hasattr(dopplerCore._native, "prepare_blocks")
              and (options is None or (options.backend != "python"
                   and options.max_series_terms == 80 and options.max_radius >= 6
                   and options.max_work_bytes >= 64*1024*1024)))
    # Every leaf is broadened, and no redundant sum: the writer rebuilds the ones
    # it writes from the partials. broaden_suite puts the curves it is given on one
    # grid, so each leaf goes alone: together, every one would be evaluated, probes
    # and all, at every node any of them needs.
    tasks = []
    for key in leaves:
        if key.container not in HEATED_CONTAINERS:
            continue
        x, y = _flatten(entries[key].crossSection[RECON_LABEL])
        knots = np.unique(x[(x > lo) & (x < hi)])
        # The moment-block kernel needs the dense source whole; a chunk falls below its threshold.
        whole = native and np.count_nonzero(x < hi) >= _blocks._DENSE_SOURCE and np.all(y >= 0)
        pieces = 1 if whole else max(1, len(knots) // CHUNK_KNOTS)
        # Each chunk sees the source its thermal neighbourhood reaches, and the shared
        # boundary is one exact evaluation of the same point in both chunks. The cuts
        # depend on the data alone, never on the number of workers.
        cuts = [lo]
        for i in range(1, pieces):
            j = i * len(knots) // pieces
            # Between two distinct knots, never on a discontinuity.
            cuts.append(float(np.sqrt(knots[j - 1] * knots[j])))
        cuts.append(hi)
        tasks += [([key], (a, b)) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    return entries, leaves, lo, hi, tasks


def _joined(parts):
    """One heated form from chunk forms in increasing energy that share their ends."""
    xs, ys = [], []
    for form in parts:
        x, y = _flatten(form)
        if xs and x[0] == xs[-1][-1]:
            x, y = x[1:], y[1:]
        xs.append(x)
        ys.append(y)
    return _pieces(np.concatenate(xs), np.concatenate(ys))


class HeatedForms(dict):
    """``{reaction label: heated form}``, and the broadening's own check of them:
    ``verification``, ``{reaction label: worst error / tolerance}`` on the probes
    the Doppler table reserved (:func:`kika.processing.doppler.broaden_suite`'s
    ``verification_ratios``; 1 is the tolerance). A dict, so every reader of the
    forms is unchanged; it pickles with its attribute across the worker pool."""

    def __init__(self, forms=(), verification=None):
        super().__init__(forms)
        self.verification = dict(verification or {})


def _assembled(hi, tasks, results):
    """``({label: heated form}, hi)`` from the results of ``_broadenPlan``'s tasks."""
    byLabel, verification = {}, {}
    for (_, domain), result in zip(tasks, results):
        for label, form in result.items():
            byLabel.setdefault(label, []).append((domain[0], form))
        for label, ratio in getattr(result, "verification", {}).items():
            verification[label] = max(verification.get(label, 0.0), float(ratio))
    return HeatedForms({label: parts[0][1] if len(parts) == 1
                        else _joined([form for _, form in sorted(parts, key=lambda p: p[0])])
                        for label, parts in byLabel.items()}, verification), hi


def _broadened(suite, temperature, thnmax, options):
    """``{reaction label: heated form below thnmax}`` from kika's free-gas broadening, in-process."""
    return _broadenAll(suite, [temperature], thnmax, options, 1)[temperature]


THERMAL_REACH = 27.0
"""Doppler widths of 0 K source a chunk keeps on each side of its output domain."""


def _window(x, y, evaluator, a, b):
    """The table ``x``, ``y`` restricted to ``a``..``b`` (end values read lin-lin by ``evaluator``)."""
    keep = slice(np.searchsorted(x, a, "right"), np.searchsorted(x, b, "left"))
    return _pieces(np.concatenate([[a], x[keep], [b]]),
                   np.concatenate([[evaluator(a, outside="hold")], y[keep], [evaluator(b, outside="hold")]]))


def _flattenedOnce(cache, form):
    """``_flatten(form)``, kept in ``cache`` with the form, so that its id stays its own."""
    key = ("flat", id(form))
    if key not in cache:
        cache[key] = (form, _flatten(form))
    return cache[key][1]


def _reducedSuite(suite, entries, keys, lo, window=None, sources=None):
    """The suite broaden_suite is given for the leaves ``keys``: those leaves alone,
    their 0 K forms cut and padded by ``_dopplerSource``, no sums.

    ``window`` (eV pair) restricts the 0 K forms further, for one energy chunk:
    the kernel never integrates beyond 26 Doppler widths (``max_radius``) and
    the Gaussian is exactly 0 in double beyond 27 (e^-729), so a source cut
    THERMAL_REACH widths around the chunk gives the chunk's points the same
    integrals, and spares broaden_suite the preparation and fingerprint of
    the whole tape for every chunk (U-235: 127 chunks of a 500 000-point source).
    The tail envelope is then the window's max |sigma|, a bound of everything
    the kernel weighs. ``sources``, a dict the caller keeps while it builds the
    jobs of one plan, lets the chunks of a leaf cut its source once.
    """
    cache = {} if sources is None else sources
    top = min(float(_flattenedOnce(cache, entries[k].crossSection[RECON_LABEL])[0][-1]) for k in keys)
    def sourced(reaction):
        clone = copy.copy(reaction)
        clone.crossSection = copy.copy(reaction.crossSection)
        zero = reaction.crossSection[RECON_LABEL]
        if window is None:
            form = _dopplerSource(zero, lo, top, _flattenedOnce(cache, zero))
        else:
            key = ("source", id(zero), lo, top)
            if key not in cache:
                x, y = _flatten(_dopplerSource(zero, lo, top, _flattenedOnce(cache, zero)))
                cache[key] = (x, y, algebra.prepare_evaluator(x, y, algebra.LINLIN))
            form = _window(*cache[key], *window)
        clone.crossSection.forms = {RECON_LABEL: form}
        return clone
    reduced = copy.copy(suite)
    reduced.reactions = type(suite.reactions)(
        [sourced(entries[k]) for k in keys if k.container == "reactions"])
    reduced.fissionComponents = type(suite.fissionComponents)(
        [sourced(entries[k]) for k in keys if k.container == "fissionComponents"])
    # The evaluated domain declared to the broadening is the one it is given.
    reduced.styles = copy.deepcopy(suite.styles)
    evaluated = reduced.styles.evaluatedFor(RECON_LABEL)
    if evaluated.projectileEnergyDomain is not None:
        evaluated.projectileEnergyDomain = _m().RangeQuantity(*(window or (lo, top)), "eV")
    if suite.resonances is not None:
        # broaden_suite reads the resonances only to ask whether there is an
        # unresolved range (whose 0 K forms must be declared dilute means);
        # the resolved parameters are not sent with every chunk.
        reduced.resonances = copy.copy(suite.resonances)
        reduced.resonances.resolved = []
        reduced.resonances.provenance = None
    # broaden_suite fingerprints what it is given, twice for every leaf: of the
    # particles it reads two masses, of the report whether it is clean.
    reduced.PoPs = copy.copy(suite.PoPs)
    reduced.PoPs.particles = {p.id: p for p in map(suite.PoPs.get, (suite.target, "n")) if p is not None}
    reduced.provenance = None
    if suite.report is not None and suite.report.isCleanFor("cross-sections"):
        reduced.report = None
    for name in ("sums", "productions", "orphanProducts", "incompleteReactions"):
        setattr(reduced, name, type(getattr(suite, name))())
    reduced.sums.multiplicitySums = suite.sums.multiplicitySums
    return reduced


def heatedTolerances(thinning):
    """``(broadening, thinning)`` relative tolerances of a heated table whose stated
    tolerance is ``thinning`` (1e-3, BROADR's errthn): what the 0 K source leaves,
    shared so that the stages do not add up beyond it
    (:mod:`kika.processing.tolerances`). Without thinning (``None``) the
    broadening takes the whole of what the source leaves of 1e-3."""
    from kika.processing.tolerances import heatedShares

    if thinning is None:
        return sum(heatedShares(1.0e-3)), None
    return heatedShares(float(thinning))


#: b: the absolute floor of a heated table, sums included, and of its thinning: far below any reaction transport uses.
HEATED_FLOOR = 1.0e-12
#: Relative tolerance of the total photon production read lin-lin between the nodes of a grid.
PHOTON_TOTAL_TOLERANCE = 1.0e-3


def dopplerOptions(thinning):
    """The Doppler table's options for a heated table stated to ``thinning``."""
    from kika.processing.doppler import DopplerOptions

    return DopplerOptions(rtol=heatedTolerances(thinning)[0], atol=HEATED_FLOOR, max_points=400_000_000,
                          max_work_bytes=4_000_000_000)


def _broadenReduced(reduced, lo, hi, temperature, options, domain=None):
    """``{label: heated form}`` of every leaf of ``reduced`` (from ``_reducedSuite``).

    The 0 K source spans ``lo``..``hi``; the heated table covers ``domain``
    (default all of it).
    """
    from kika.processing.doppler import DopplerOptions, SupportPolicy, broaden_suite
    from kika.processing.resonances.suite import _entries

    support = {k: SupportPolicy("two_point", "constant") for k in _entries(reduced)}
    opts = options or dopplerOptions(None)
    extra = {}
    if reduced.resonances is not None and reduced.resonances.unresolved is not None:
        # The 0 K forms in the unresolved range are the infinitely dilute
        # average reconstruction (kika's or RECONR's), which is the statement
        # broaden_suite asks to be made explicitly before it accepts a URR.
        from kika.processing.doppler import DopplerInputAccuracy

        extra = dict(urr_policy="dilute_mean",
                     input_accuracy=DopplerInputAccuracy(infinite_dilution=True))
    result = broaden_suite(reduced, None, source_style=RECON_LABEL, label=heatedLabel("tmp"),
                           temperature=float(temperature), support=support,
                           source_temperature=0.0, options=opts, output_domain=domain or (lo, hi),
                           negative_policy="preserve_signed", **extra)
    # The report names reactions "container/label"; the forms go by label.
    ratios = {name.split("/", 1)[-1]: float(v)
              for name, v in (result.report.get("verification_ratios") or {}).items() if v is not None}
    return HeatedForms({key.label: form for key, form in result.forms.items()}, ratios)


def _broadenTask(args):
    """One (temperature, leaf, chunk) of ``_broadenAll``, in a worker process."""
    return _broadenReduced(*args)


def _poolWorkers(workers, jobs):
    """Processes for ``jobs`` independent jobs (:mod:`kika.processing.workers`):
    one where this process may not start any."""
    from kika.processing.workers import can_spawn, pool_default, resolve
    return max(1, min(jobs, resolve(workers, pool_default()))) if can_spawn() else 1


def _broadenAll(suite, temperatures, thnmax, options, workers, progress=None):
    """``{T: (heated forms, ceiling)}``; every temperature and energy chunk in parallel processes.

    ``progress(index, fraction)`` is called as the chunks of ``temperatures[index]``
    finish (``kika.endf.process_endf`` reports it); the result does not depend on it.
    """
    from kika.processing.doppler.suite import _mass

    entries, leaves, lo, hi, tasks = _broadenPlan(suite, thnmax, options)
    # A sum of partials under the absolute floor adds up their errors, so the floor is shared among the leaves.
    options = options or dopplerOptions(None)
    options = replace(options, atol=options.atol / max(1, len({key for (key,), _ in tasks})))
    awr = _mass(suite, None).atomic_weight_ratio
    sources = {}
    top = {id(keys): min(float(_flattenedOnce(sources, entries[k].crossSection[RECON_LABEL])[0][-1])
                         for k in keys)
           for keys, _ in tasks}
    jobs = []
    for t in temperatures:
        h = math.sqrt(K_BOLTZMANN * t / awr)
        for keys, domain in tasks:
            window = None
            if domain != (lo, hi):
                a, b = domain
                window = (max(lo, (max(0.0, math.sqrt(a) - THERMAL_REACH * h)) ** 2),
                          min(top[id(keys)], (math.sqrt(b) + THERMAL_REACH * h) ** 2))
                if window == (lo, top[id(keys)]):
                    window = None
            jobs.append((_reducedSuite(suite, entries, keys, lo, window, sources), lo, hi, t, options, domain))
    workers = _poolWorkers(workers, len(jobs))
    n = len(tasks)
    done = [0] * len(temperatures)

    def finished(i):
        if progress is not None:
            done[i // n] += 1
            progress(i // n, done[i // n] / n)

    results = [None] * len(jobs)
    if workers == 1 or len(jobs) <= 1:
        for i, job in enumerate(jobs):
            results[i] = _broadenTask(job)
            finished(i)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_broadenTask, job): i for i, job in enumerate(jobs)}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                finished(futures[future])
    return {t: _assembled(hi, tasks, results[i * n:(i + 1) * n])
            for i, t in enumerate(temperatures)}


def processSuite(*args, **kwargs):
    # The body is _processSuite; this opens the pool its pure-Python tabulations start
    # on (kika.processing.heating._PREFETCH) and closes it whatever happens.
    from kika.processing.heating import _PREFETCH

    token, taken = _PREFETCH.set(None), _KEPT_TABULATIONS.set((kwargs.get("kept"), set()))
    try:
        return _processSuite(*args, **kwargs)
    finally:
        pool = _PREFETCH.get()
        _PREFETCH.reset(token)
        _KEPT_TABULATIONS.reset(taken)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


def _processSuite(suite, temperatures=None, *, report=None, thnmax=DEFAULT_THNMAX,
                 endf=None, omit: Sequence[str] = (), awr: Optional[float] = None,
                 context=None, doppler=None, tabulation=None, ed: Optional[float] = None,
                 heatingPartials: Sequence[int] = (), qa=None, qbar=None,
                 thinning: Optional[float] = 1.0e-3,
                 workers: Optional[int] = None, label: Optional[str] = None,
                 urrTables: Optional[Dict[float, object]] = None,
                 broadened: Optional[Dict[float, tuple]] = None,
                 particles: Sequence[str] = ("n", "photon"),
                 kept: Optional[dict] = None):
    """The processed suite of an evaluation, ready for the OpenMC encoder.

    The input is not modified and nothing is written to disk; the stages are those
    of the module docstring, except that MT4 is written only when the URR tables
    name it or for photons stated on it. Cross sections are in barn and energies in eV.
    Each temperature is named and valued as an ACE header states it (:func:`aceKT`).
    The 0 K elastic is thinned within what the reconstruction leaves of the
    tolerance below. KERMA, damage and the URR probability tables are kika's.
    Fission partials use the processed MF1/458 release, including Sher-Beck.
    MT443 uses HEATR's diagnostic convention.

    Parameters
    ----------
    suite
        An evaluation decoded from ENDF or GNDS, with its target in ``PoPs``.
    temperatures
        Temperatures in K; ``None`` is ``[293.6]`` (group name ``294K``).
    report
        A ``ConversionReport`` to fill; ``None`` makes a new one. It is set as the
        result's ``report``.
    thnmax
        Upper energy of the Doppler broadening in eV, above which the 0 K cross
        sections are used; ``None`` (the default) broadens the whole range of the
        evaluation.
    endf
        Path of the ENDF tape the suite was read from. When ``context`` is ``None``
        and the suite has no ``recon`` style, it supplies the target's mass ratio
        and spin as MF1/MF2 state them for the reconstruction. Otherwise unused.
    omit
        Pieces to leave out: any of ``"urr"``, ``"kerma"``, ``"damage"``. Each is
        recorded in the report as lost.
    awr
        Atomic weight ratio of the table; default the provenance's (MF1/451, as
        ACER takes it), else the target's mass over the neutron's.
    context
        The ``NeutronContext`` (mass ratio and spin) for the reconstruction and
        the URR tables; ``None`` builds it from ``endf`` or from the model.
    doppler
        The ``DopplerOptions`` of the broadening; default from ``thinning``
        (``heatedTolerances``).
    tabulation
        The ``TabulationOptions`` of the distributions and yields; default
        ``TabulationOptions()``.
    ed
        Threshold displacement energy of the damage (MT444) in eV; default the element's
        (:func:`kika.processing.heating.displacementEnergy`), 0 for none.
    heatingPartials
        Distinct integer response identifiers of HEATR to add, stored as redundant
        production reactions at every temperature.
    qa, qbar
        Passed to :func:`kika.processing.heating.heatingOf`.
    thinning
        Relative tolerance every temperature's cross sections are stated to, five
        times tighter below 0.4999 eV as in NJOY. The default is 1e-3. It is shared so
        the stages do not add up beyond it: half is the 0 K source's, a twentieth
        the Doppler table's and the rest the thinning's, which drops points while
        every reaction, read lin-lin, reproduces every dropped point to it. ``None``
        keeps the full union grid and the broadening takes what the source leaves
        of 1e-3.
    workers
        Number of workers. For the broadening (at most one process per job of
        temperature and energy chunk), the URR energies and the prefetch pool the
        default is the ``KIKA_WORKERS`` environment variable, else the number of
        cores, at most eight. The resonance reconstruction also receives it, as
        threads; there the default is ``KIKA_WORKERS``, else half the cores, at
        most four. ``1`` stays in-process. Processes are spawned on Windows, so the calling script
        needs the usual ``if __name__ == "__main__":`` guard. The result does not
        depend on it.
    label
        Process the forms of that style (a perturbation run's ``realization``)
        wherever the suite has them, and the evaluated forms elsewhere: the sample
        is multiplied at 0 K and broadened, never the reverse.
    urrTables
        ``{kelvin: ProbabilityTables}`` already computed (``urrTablesOf``), as a
        perturbation run shares the unperturbed evaluation's between its samples.
        Must have every temperature requested.
    broadened
        The broadening already done on this suite's 0 K forms, ``{kelvin: (heated
        forms, ceiling)}`` as ``kika.endf.process_endf`` keeps it; each
        temperature's ceiling is its own. Must have every temperature requested.
    particles
        Products tabulated for Monte Carlo; default neutrons and photons, as an
        OpenMC file holds them. ``ACE_PARTICLES`` lists the seven an ACE table
        carries (adding the light charged particles).
    kept
        A dict given to every call on the same ``suite`` object, empty at first: the
        distributions one call tabulates, and what its heating integrates, are taken by
        the next. The results are the same without it.

    Returns
    -------
    ReactionSuite
        A new suite with ``heated_<T>`` styles on one grid per temperature,
        the reactions, sums, gas production, fission, URR tables and heating, and
        the ``report``.

    Raises
    ------
    HDF5FormatError
        If the target is not in ``PoPs`` or its Z is ``None``, or the URR tables
        name a reaction of which the evaluation has none of the levels.
    TypeError
        If the target's A is ``None``.
    ValueError
        If ``omit`` names anything other than the three pieces; ``heatingPartials``
        is not distinct integers, or is given with both ``"kerma"`` and
        ``"damage"`` omitted; ``thnmax`` is neither ``None`` nor a positive
        number; or ``broadened`` or ``urrTables`` lacks a requested temperature.
    UnsupportedDopplerError
        If the target is not a single free nuclide.
    DopplerConvergenceError
        If a thinned table fails the check against its broadened form
        (category ``thinning-check``).

    Notes
    -----
    An unresolved explicit MF6 recoil path in the heating is an error from the
    heating code, never a silent omission.
    """
    m = _m()
    from kika.processing.tabulation import TabulationContext, TabulationOptions, tabulateDistribution

    report = report if report is not None else m.ConversionReport()
    temperatures = [293.6] if temperatures is None else [float(t) for t in temperatures]
    omit = tuple(omit)
    unknown = set(omit) - {"urr", "kerma", "damage"}
    if unknown:
        raise ValueError(f"omit names {sorted(unknown)}; the pieces that can be left out are "
                         f"urr, kerma and damage")
    heatingPartials = tuple(heatingPartials)
    if any(isinstance(mt, (bool, np.bool_)) or not isinstance(mt, (int, np.integer))
           for mt in heatingPartials) or len(set(heatingPartials)) != len(heatingPartials):
        raise ValueError("heatingPartials must contain distinct integer response identifiers")
    if heatingPartials and "kerma" in omit and "damage" in omit:
        raise ValueError("heatingPartials cannot be requested while all heating is omitted")
    tabOptions = tabulation or TabulationOptions()
    requireProducts(suite)
    requirePhotons(suite)

    target = suite.PoPs[suite.target] if suite.target in suite.PoPs else None
    if suite.target == "n":
        Z, A = 0, 1
    elif target is None or getattr(target, "Z", None) is None:
        raise HDF5FormatError(f"the target {suite.target!r} has no Z/A in PoPs")
    else:
        Z, A = int(target.Z), int(target.A)
    metastable = metastableIndex(suite)
    if awr is None:
        awr = getattr(suite.provenance, "awr", None)
    if awr is None:
        from kika._constants import NEUTRON_MASS_AMU
        awr = float(target.mass.value) / NEUTRON_MASS_AMU
    awr = float(awr)

    if context is None and endf is not None and RECON_LABEL not in suite.styles.labels:
        # The target's mass ratio and spin as the evaluation declares them,
        # which is what kika.endf.reconstruct_endf reconstructs with.
        from kika.endf.read_endf import read_endf
        from kika.endf.reconstruction import context_from_endf

        context, _ = context_from_endf(read_endf(str(endf), mf_numbers=[1, 2]), suite)
    realised = None
    if label is not None and label != EVAL_LABEL:
        if urrTables is not None and _hasURR(suite):
            realised = _realisedURR(suite, label)
        suite = _fromLabel(suite, label)
        report.warn(f"processed the {label!r} forms where they exist, the evaluation elsewhere")
    work = _reconstructed(suite, context, report, workers)
    _linearised(work, report)
    photonFlags = _photonFlags(work)

    # --- which reactions --------------------------------------------------
    leaves: List[_Leaf] = []
    # An evaluation's own gas production (MF3 MT203-207) is a total over its
    # reactions, not one of them: summed with them it counted twice (F-19,
    # Al-27 and Mo-94 came out at exactly twice their MT203-207), and as a
    # reaction it collided with the sum in the HDF5 file. The sum replaces it,
    # as GASPR replaces it (_replacedGas).
    statedGas = {}
    for container in ("reactions", "fissionComponents"):
        for reaction in getattr(work, container):
            mt = reaction.ENDF_MT
            if mt is None or mt in NEVER:
                continue
            if mt in GAS_MTS:
                statedGas[mt] = reaction
                continue
            leaves.append(_Leaf(reaction, container, mt))
    present = {leaf.mt for leaf in leaves}
    chances = present & {19, 20, 21, 38}
    # GNDS states MT18 as a reaction beside its chances (``fissionComponents``),
    # where an ENDF tape makes it their sum: the broadening takes it for the sum
    # (kika.processing.resonances.suite._fission_chances), and it is written as
    # the summed fission below, the same as from the tape.
    statedFission = next((leaf for leaf in leaves if leaf.mt == 18 and leaf.container == "reactions"),
                         None) if chances else None
    if statedFission is not None:
        leaves.remove(statedFission)
        present.discard(18)
    # The pure-Python tabulations start now, beside the broadening.
    _startPrefetch(work, leaves, awr, 1000 * Z + A, tabOptions, particles, workers, omit)

    # --- per temperature cross sections ------------------------------------
    styleKT = {}
    heated: Dict[str, Dict[int, Tuple[np.ndarray, int]]] = {}
    grids: Dict[str, np.ndarray] = {}
    thnmax = _ceiling(work, thnmax)
    if broadened is None:
        broadened = _broadenAll(work, temperatures, float(thnmax), doppler or dopplerOptions(thinning),
                                workers)
    else:
        missing = [t for t in temperatures if t not in broadened]
        if missing:
            raise ValueError(f"broadened has no forms at {missing} K")
    zaTarget = 1000 * Z + A
    yields = _gasYields(leaves, zaTarget, report)
    for mt, energy, value in _endsEarly({leaf.mt: leaf.reaction.crossSection.forms for leaf in leaves}):
        report.warn(f"MT{mt} ends at {energy:g} eV with {value:.3g} b, below the end of the evaluation; "
                    f"it is written as 0 above")
    stated = {}
    if "photon" in particles:
        spans = [_flatten(leaf.reaction.crossSection[RECON_LABEL])[0] for leaf in leaves]
        lo, hi = min(x[0] for x in spans), max(x[-1] for x in spans)
        stated = {key: _strictly(*_closed(x, y, lo, hi)) for key, (x, y) in productions(work, photonFlags).items()}
    for temperature in temperatures:
        kT = aceKT(temperature)
        T = temperatureName(kT)
        styleKT[T] = kT
        below, hi = broadened[temperature]
        reconForms = {leaf.reaction.label: leaf.reaction.crossSection[RECON_LABEL] for leaf in leaves}
        for leaf in leaves:
            for where, form in (("broadened", below[leaf.reaction.label]),
                                ("0 K", reconForms[leaf.reaction.label])):
                short = _shortSteps(_flatten(form)[0])
                if short:
                    report.approximated(f"{T} MT{leaf.mt} ({where}): the right face of the step at "
                                        f"{', '.join(f'{e:.12g}' for e in short)} eV put halfway to "
                                        f"the next point, or dropped one ULP below it, since that "
                                        f"point lies within the 1e-12 nudge")
        # Each form's abscissae with a step's repeated energy nudged up first, as
        # ACER does: a bare np.unique collapses the two faces of a step
        # into one knot, and the jump becomes a ramp to the next point -- Au-197
        # B-VIII.1's elastic at the top of the URR, 100 keV, ramped over 250 eV.
        hotGrid = np.unique(np.concatenate([_strictly(*_flatten(below[label]))[0]
                                            for label in reconForms]))
        coldGrid = np.unique(np.concatenate([_strictly(*_flatten(f))[0]
                                             for f in reconForms.values()]))
        grid = np.unique(np.concatenate([hotGrid, coldGrid[coldGrid > hi]]))
        grid, _ = _strictly(grid, grid)
        grids[T] = grid
        values = {}
        clipped = {}
        for leaf in leaves:
            label = leaf.reaction.label
            hot = _onGrid(below[label], grid)
            cold = _onGrid(reconForms[label], grid)
            y = np.where(grid <= hi, hot, cold)
            if np.any(y < 0):
                # OpenMC clips a negative cross section to zero when it reads
                # one (reaction.py:1102-1106); the file carries it clipped.
                clipped[leaf.mt] = float(y.min())
                y = np.maximum(y, 0.0)
            first = _flatten(reconForms[label])[0]
            nonzero = np.flatnonzero(np.asarray(_flatten(reconForms[label])[1]) != 0)
            start = first[max(int(nonzero[0]) - 1, 0)] if nonzero.size else first[0]
            index = _threshold(y, start, grid)
            y[:index] = 0.0
            values[leaf.mt] = (y, index)
        if clipped:
            worst = min(clipped, key=clipped.get)
            report.approximated(f"{T}: negative cross sections of {len(clipped)} reaction(s) set to 0, "
                                f"down to {clipped[worst]:.3e} b (MT{worst})")
        grid, values, products = _withGasNodes(grid, values, yields, heatedTolerances(thinning)[0])
        grids[T] = grid
        if thinning:
            source = {mt: m.XYs1d(xs=grid, ys=y) for mt, (y, _) in products.items()}
            grid, thinned = _thin(grid, {**values, **products}, heatedTolerances(thinning)[1])
            values, products = ({mt: thinned[mt] for mt in rows} for rows in (values, products))
            grids[T] = grid
            _thinningCheck(source, {mt: (grid, y) for mt, (y, _) in products.items()}, math.inf, thinning,
                           temperature)
            _thinningCheck({leaf.mt: below[leaf.reaction.label] for leaf in leaves},
                           {mt: (grid[i:], y[i:]) for mt, (y, i) in values.items()}, hi, thinning,
                           temperature, clip=True)
        grid, values = _withStartFaces(grid, values)
        grids[T] = grid
        if stated:
            grid, values = _withNodes(grid, [x for x, _ in stated.values()], values)
            grids[T] = grid
        heated[T] = values
        if thnmax is not None and math.isfinite(float(thnmax)):
            report.warn(f"{T}: broadened below thnmax = {hi:g} eV only; the 0 K cross sections stand above it")

    # --- the processed suite -----------------------------------------------
    out = m.ReactionSuite(evaluation=suite.evaluation or "", projectile="n", target=suite.target)
    out.PoPs = copy.deepcopy(work.PoPs)
    out.provenance = m.Hdf5Provenance(attributes={"Z": Z, "A": A, "metastable": metastable,
                                                  "atomic_weight_ratio": awr})
    mat = getattr(suite.provenance, "mat", None)
    if mat:
        # the tape's MAT, which an ACE header names the table by (mat2631)
        out.provenance.attributes["mat"] = int(mat)
    out.styles.add(m.Evaluated(label=EVAL_LABEL))
    for T, kT in styleKT.items():
        out.styles.add(m.Heated(label=heatedLabel(T), derivedFrom=EVAL_LABEL,
                                temperature=m.PhysicalQuantity(value=kT, unit="eV/k")))
    out.styles.add(m.CrossSectionReconstructed(label=RECON_LABEL, derivedFrom=EVAL_LABEL))
    out.styles.add(m.MonteCarlo_cdf(label=MONTE_CARLO_LABEL, derivedFrom=EVAL_LABEL))

    def heatedForms(mt):
        cs = m.CrossSection()
        for T, values in heated.items():
            y, start = values[mt]
            cs[heatedLabel(T)] = m.XYs1d(xs=grids[T][start:], ys=y[start:],
                                         axes=m.crossSectionAxes(), label=heatedLabel(T))
        return cs

    def summedForms(components):
        cs = m.CrossSection()
        for T, values in heated.items():
            parts = [values[c] for c in components if c in values]
            y = np.sum([p[0] for p in parts], axis=0)
            start = min(p[1] for p in parts)
            cs[heatedLabel(T)] = m.XYs1d(xs=grids[T][start:], ys=y[start:],
                                         axes=m.crossSectionAxes(), label=heatedLabel(T))
        return cs

    def channelOf(reaction):
        # A processed library's Q is the QI (OpenMC's Q_value, ACER's LQR), also
        # where the evaluation's GNDS Q is a continuum's QM.
        channel = m.OutputChannel(Q=m.Q(value=reactionQI(reaction, work), unit="eV"),
                                  genre=reaction.outputChannel.genre)
        return channel

    # Fission given as chances under a summed MT18: when MF3 gives the chances
    # (19, 20, 21, 38) and MT18 only as their sum, the fission products (nu,
    # prompt and delayed neutrons, MF13 photons) are stated on MT18. The
    # official exporter writes MT18 as the fission reaction, not redundant,
    # with σ the sum of the chances and those products, and leaves the chances
    # out (Pu-240); written as chances, the file had no fission neutrons.
    summedFission = next((r for r in work.sums if r.ENDF_MT == 18), None) \
        if chances and 18 not in present else None
    if statedFission is not None:
        summedFission = statedFission.reaction
    for leaf in leaves:
        reaction = leaf.reaction
        mt = leaf.mt
        if summedFission is not None and mt in chances:
            continue
        cs = heatedForms(mt)
        if mt == 2:
            x, y = _strictly(*_flatten(reaction.crossSection[RECON_LABEL]))
            if thinning:
                # The 0 K elastic (resonance scattering's source) thinned within the
                # tolerance RECONR is run at for the official files (err 0.001):
                # what the reconstruction leaves of it, five times tighter below
                # 0.4999 eV (kika.processing.tolerances), so the two do not add up.
                from kika.algebra import thin_common_grid
                from kika.processing.tolerances import SOURCE_SHARE, thermalFactor

                left = thin_common_grid(x, y[None, :],
                                        rtol=(1.0 - SOURCE_SHARE) * float(thinning) / thermalFactor(x),
                                        atol=1.0e-10 * float(np.max(np.abs(y))))
                x, y = x[left], y[left]
            cs[RECON_LABEL] = m.XYs1d(xs=x, ys=y, axes=m.crossSectionAxes(), label=RECON_LABEL)
        channel = channelOf(reaction)
        _products(reaction, channel, mt, awr, zaTarget, tabOptions, report, work.PoPs, flags=photonFlags,
                  particles=particles, qi=channel.Q.value, totals=work.sums.multiplicitySums,
                  targetLevel=_isomerLevel(work))
        redundant = 1 if (mt == 18 and chances) else 0
        rid = m.ReactionId(label=reaction.label, ENDF_MT=mt, fissionGenre=reaction.id.fissionGenre)
        new = (m.CrossSectionSum if redundant else m.Reaction)(
            id=rid, crossSection=cs, outputChannel=channel,
            provenance=m.Hdf5Provenance(attributes={"redundant": redundant}))
        (out.sums if redundant else (out.fissionComponents if mt in chances else out.reactions)).append(new)
    if summedFission is not None:
        channel = channelOf(summedFission)
        _products(summedFission, channel, 18, awr, zaTarget, tabOptions, report, work.PoPs,
                  flags=photonFlags, particles=particles)
        out.reactions.append(m.Reaction(
            id=m.ReactionId(label=summedFission.label, ENDF_MT=18),
            crossSection=summedForms(sorted(chances)), outputChannel=channel,
            provenance=m.Hdf5Provenance(attributes={"redundant": 0})))
        report.warn(f"fission written as MT18, the sum of the chances {sorted(chances)} that "
                    f"carries the fission products, as the official exporter writes it; the "
                    f"chances themselves are not written")

    # --- level sums 4, 16, 103-107 ----------------------------------------
    for mt, levels in LEVEL_SUMS.items():
        if mt == 4:
            # Written only when the URR tables name it (below); the official
            # exporter keeps MT4 for that and for photons it carries.
            continue
        components = [c for c in levels if c in present]
        if not components or mt in present:
            if mt in present and components:
                # The evaluation gives both the sum and its levels: the levels
                # are the partials, the sum is written redundant.
                _demote(out, mt)
            continue
        reaction = m.CrossSectionSum(id=m.ReactionId(label=f"MT{mt}", ENDF_MT=mt),
                                     crossSection=summedForms(components),
                                     outputChannel=m.OutputChannel(Q=m.Q(value=0.0)),
                                     provenance=m.Hdf5Provenance(attributes={"redundant": 1}))
        out.sums.append(reaction)

    # --- photons stated on a sum (MF13 on MT4, 103-107: orphan products) -----
    # The official exporter writes them as the products of that sum, written
    # redundant (O-16: reaction_004 with 15 photons, reaction_103 with 4).
    for orphan in work.orphanProducts:
        mt = orphan.ENDF_MT
        own = _ownSigma(orphan)
        target = out.findReactionByENDF_MT(mt)
        if target is None:
            # MT3, the nonelastic, is every partial but the elastic (Pu-240 and
            # Pu-241 state photons on it; the official file writes it redundant).
            levels = ([c for c in sorted(present) if c != 2] if mt == 3 else
                      [c for c in LEVEL_SUMS.get(mt, ()) if c in present])
            if not levels and own is not None:
                # MF13 on an MT with no MF3 and no partials (N-14 MT28, MT32):
                # kept as an orphan with σ_γ on each grid, so the ACE carries
                # its photons as NJOY's does (MFTYPE 13) and the OpenMC file on MT202.
                out.orphanProducts.append(_keptOrphan(orphan, own, mt, heated, grids, awr, zaTarget,
                                                      tabOptions, report, photonFlags, particles))
                continue
            if not levels:
                report.lost(f"MT{mt}: {len(orphan.outputChannel.products)} photons stated on a "
                            f"sum the evaluation gives no partials of; not written")
                continue
            target = m.CrossSectionSum(id=m.ReactionId(label=f"MT{mt}", ENDF_MT=mt),
                                       crossSection=summedForms(levels),
                                       outputChannel=m.OutputChannel(Q=m.Q(value=0.0)),
                                       provenance=m.Hdf5Provenance(attributes=_sumAttributes(mt, _hasURR(work))))
            out.sums.append(target)
        # The photons' range is the sum's, as the evaluation states it.
        source = work.findReactionByENDF_MT(mt)
        proxy = copy.copy(orphan)
        if source is not None:
            proxy.crossSection = source.crossSection
        elif own is not None:
            # MF13 on an MT with no MF3 (Pu-241 MT3): the multiplicities are
            # shares of the section's own σ_γ, and the yield is per reaction
            # of the sum the photons now hang on.
            coldest = min(heated, key=lambda T: float(str(T).rstrip("K")))
            proxy = _sharesOf(orphan, own, target, heatedLabel(coldest), report)
        _products(proxy, target.outputChannel, mt, awr, zaTarget, tabOptions, report, flags=photonFlags,
                  particles=particles)

    _sayIncidentLaws(work, particles, photonFlags, report)
    for host in (*out.reactions, *out.fissionComponents, *out.sums, *out.orphanProducts):
        for product in host.outputChannel.products:
            if product.pid == "photon" and product.provenance.attributes.get("MFTYPE") == 13:
                product.provenance.attributes[SIGMA_GAMMA] = stated[int(host.ENDF_MT), product.label]
    if "photon" in particles:
        notePhotons(work, awr, report)
    _photonYields(out, report)
    _withPhotonNodes(out, grids, heated)

    # --- gas production -----------------------------------------------------
    gas = _gas(yields, heated, grids)
    # Kept beside the report, as numbers: the processing report of
    # kika.endf.process_endf turns them into its gas check.
    out.gasReplaced = _replacedGas(statedGas, gas, report)
    for gasMT, cs in sorted(gas.items()):
        out.productions.append(m.Reaction(id=m.ReactionId(label=f"MT{gasMT}", ENDF_MT=gasMT),
                                          crossSection=cs,
                                          outputChannel=m.OutputChannel(Q=m.Q(value=0.0)),
                                          provenance=m.Hdf5Provenance(attributes={
                                              "redundant": 1, "center_of_mass": 0})))

    # --- fission ------------------------------------------------------------
    _fission(work, out, report)

    # --- unresolved-resonance probability tables (ladder sampling) ----------
    if "urr" in omit or not _hasURR(work):
        urrTables = {}
    elif urrTables is not None:
        missing = [t for t in temperatures if float(t) not in urrTables]
        if missing:
            raise ValueError(f"urrTables has no tables at {missing} K")
        urrTables = {T: urrTables[float(t)] for t, T in zip(temperatures, styleKT)}
        if realised is not None and not all(t.multiplySmooth for t in urrTables.values()):
            # LSSF=0 tables are cross sections, which OpenMC does not multiply
            # by the smooth ones: the realisation's perturbation reaches them here.
            urrTables = {T: _perturbedTable(t, realised) for T, t in urrTables.items()}
            report.warn("URR probability tables passed in, computed on another suite (a "
                        "perturbation run's unperturbed evaluation); their band cross "
                        "sections carry this realisation's elastic, fission and capture")
        else:
            report.warn("URR probability tables passed in, computed on another suite (a "
                        "perturbation run's unperturbed evaluation); they are factors on "
                        "this realisation's smooth cross sections")
    else:
        byKelvin = urrTablesOf(work, temperatures, context=context, workers=workers,
                              report=report, transportXS=urrTransportXS(work, broadened, temperatures))
        urrTables = {T: byKelvin[float(t)] for t, T in zip(temperatures, styleKT)}
    if urrTables:
        _attachURR(out, urrTables)

    # The URR tables name the reaction whose smooth cross section stands for
    # the inelastic competition, and the C++ requires it to exist
    # (nuclide.cpp:308-320): MT4 is written for that, as the official exporter
    # writes it, redundant and summed from the levels.
    inelastic = int(next(iter(urrTables.values())).inelastic) if urrTables else 0
    if inelastic > 0 and out.findReactionByENDF_MT(inelastic) is None:
        levels = [c for c in LEVEL_SUMS.get(inelastic, ()) if c in present]
        if not levels:
            raise HDF5FormatError(f"the URR tables name MT{inelastic} and the "
                                  f"evaluation has none of its levels")
        out.sums.append(m.CrossSectionSum(
            id=m.ReactionId(label=f"MT{inelastic}", ENDF_MT=inelastic),
            crossSection=summedForms(levels),
            outputChannel=m.OutputChannel(Q=m.Q(value=0.0)),
            provenance=m.Hdf5Provenance(attributes=_sumAttributes(inelastic, True))))
        report.warn(f"MT{inelastic} written as the redundant sum of {len(levels)} levels, "
                    f"because the URR tables name it")
    # --- KERMA and damage -----------------------------------------------------
    wanted = [p for p in ("kerma", "damage") if p not in omit]
    if wanted:
        _attachHeating(out, work, temperatures, styleKT, grids, wanted, awr, Z, A, ed, report,
                       heatingPartials=heatingPartials, qa=qa, qbar=qbar, workers=workers, thnmax=thnmax, kept=kept)
    for piece in omit:
        report.lost(f"{piece} was not written: omitted on request")
    out.report = report
    return out


def _sumAttributes(mt, urr=False):
    """A redundant sum's attributes as the official exporter writes them.

    A sum OpenMC builds itself takes ``Reaction``'s default frame, the centre of
    mass: MT3 (Pu-240) and MT4 carrying photons (O-16). An MT4 that comes from
    the ACE table -- ACER writes it for a nuclide with URR tables, which name it
    as the inelastic competition -- has TYR = 0 there, so the lab (U-235,
    U-238, Pu-240). The frame of a redundant reaction is never sampled.
    """
    return {"redundant": 1, "center_of_mass": 1 if mt == 3 or (mt == 4 and not urr) else 0}


def _thin(grid, values, rtol):
    """The grid and every leaf on it, thinned jointly (``kika.algebra.thin_common_grid``)
    to ``rtol``, five times tighter below 0.4999 eV (:mod:`kika.processing.tolerances`)."""
    from kika.algebra import thin_common_grid
    from kika.processing.tolerances import thermalFactor

    mts = list(values)
    rows = np.vstack([values[mt][0] for mt in mts])
    floors = np.full(len(mts), HEATED_FLOOR)
    keep = sorted({values[mt][1] for mt in mts})
    kept = thin_common_grid(grid, rows, rtol=float(rtol) / thermalFactor(grid), atol=floors, keep=keep)
    thinned = {mt: (values[mt][0][kept], int(np.searchsorted(kept, values[mt][1]))) for mt in mts}
    return grid[kept], thinned


def _demote(out, mt):
    """Move a reaction the levels already partition into ``sums``, as redundant."""
    m = _m()
    for container in (out.reactions,):
        for reaction in list(container):
            if reaction.ENDF_MT == mt:
                container.reactions.remove(reaction)
                summed = m.CrossSectionSum(id=reaction.id, crossSection=reaction.crossSection,
                                           outputChannel=reaction.outputChannel,
                                           provenance=m.Hdf5Provenance(attributes={"redundant": 1}))
                out.sums.append(summed)


def _urrContext(suite, context):
    """The NeutronContext of the URR: the given one, or the model's mass and spin."""
    if context is not None:
        return context
    from kika.processing.resonances.context import NeutronContext

    target, neutron = suite.PoPs[suite.target], suite.PoPs[suite.projectile]
    return NeutronContext(target.mass.convertedTo("amu").value / neutron.mass.convertedTo("amu").value,
                          target.spin.convertedTo("hbar").value)


def urrTablesOf(suite, temperatures, *, context=None, workers=None, report=None, options=None, transportXS=None):
    """``{kelvin: ProbabilityTables}`` from the URR parameters by ladder sampling.

    The tables :func:`processSuite` writes. ``context`` is the target's
    NeutronContext (default: the model's mass and spin); ``options`` a
    ``ProbabilityTableOptions`` (default: PURR's 20 bands, at least 16 ladders and
    more where the error exceeds 5e-3).
    """
    from kika.processing.resonances.probability_tables import (ProbabilityTableOptions,
                                                               competitionThreshold,
                                                               probabilityTables, unresolvedGrid,
                                                               probabilityTableInputs)

    temperatures = [float(t) for t in temperatures]
    region = suite.resonances.unresolved
    energies = unresolvedGrid(region)
    background, competing = probabilityTableInputs(suite, energies, form=_evaluated)
    threshold = competitionThreshold(suite, form=_evaluated)
    if not region.tabulatedWidths.selfShieldingOnly and _mf3HoldsTheResonances(suite):
        # LSSF=0 adds MF3 to the ladders as a background. An MF3 that holds the
        # 0 K reconstruction (LRP=2, a perturbation run's base tape) already
        # carries the URR mean, which would count twice (Rh-103: x2.00).
        from kika.processing.resonances.probability_tables import _prepared
        from kika.processing.resonances.unresolved import evaluate_unresolved

        at = energies.copy()
        at[0] *= 1.0 + 1e-6
        at[-1] *= 1.0 - 1e-6
        mean = evaluate_unresolved(at, _prepared(region, _urrContext(suite, context), threshold))
        for mt in (1, 2, 18, 102):
            background[mt] = background[mt] - mean[mt]
        if report is not None:
            report.warn("URR LSSF=0 with an MF3 that holds the resonances (LRP=2): the "
                        "background is MF3 less the URR mean of the parameters")
    options = options or ProbabilityTableOptions()
    tables = probabilityTables(region, _urrContext(suite, context), energies, temperatures,
                               background=background, competing=competing, options=options,
                               workers=_poolWorkers(workers, len(energies)), transportXS=transportXS,
                               competitiveThreshold=threshold)
    if report is not None:
        ladders = (f"{options.ladders}" if options.errorTarget is None else
                   f"{options.minimumLadders} to {options.ladders} (error target {options.errorTarget:g})")
        report.warn(f"URR probability tables computed by kika (ladder sampling: {ladders} "
                    f"ladders of {options.samples} samples, {options.bins} bands, on "
                    f"{len(energies)} energies); they are not NJOY PURR's")
        for T, table in tables.items():
            report.warn(_urrErrorLine(T, table.statistics))
    return tables


def _urrErrorLine(T, statistics) -> str:
    """One line on a temperature's statistical error: per reaction with an
    average, the worst relative error of f(σ0) at the smallest σ0 and the
    worst band share ``p · factor``, over the energies."""
    worst = statistics.worst()
    s0 = float(statistics.sigma0[0])
    parts = [f"{row} f({s0:g} b) {100 * w['shielding'][s0]:.2f} %, band {100 * w['contribution']:.2f} %"
             for row, w in worst.items() if w["contribution"] > 0]
    ladders = statistics.ladders
    drawn = (f"{int(ladders.min())}" if ladders.min() == ladders.max()
             else f"{int(ladders.min())}-{int(ladders.max())}")
    target = ""
    if statistics.errorTarget is not None:
        missed = int((~statistics.converged).sum())
        target = (f"; target {100 * statistics.errorTarget:g} % "
                  + ("reached at every energy" if not missed else f"NOT reached at {missed} energies"))
    return (f"URR {T:g} K statistical error (1 sigma, jackknife over {drawn} ladders, {statistics.shieldingBasis}, worst energy): "
            + "; ".join(parts) + target)


def _realisedURR(suite, label):
    """``(holds, {mt: (realised, evaluated)})`` of MT2/18/102 for :func:`_perturbedTable`.

    ``holds``: the evaluated MF3 holds the resonances (a perturbation run's
    LRP=2 base), so the realisation scales the whole cross section; otherwise
    it moved only MF3's background.
    """
    from kika.processing.resonances.suite import _entries

    pairs = {}
    for reaction in _entries(suite).values():
        mt = reaction.ENDF_MT
        forms = reaction.crossSection.forms
        if mt in (2, 18, 102) and mt not in pairs and label in forms and EVAL_LABEL in forms:
            pairs[mt] = (forms[label], _evaluated(reaction.crossSection))
    return _mf3HoldsTheResonances(suite), pairs


def _perturbedTable(table, realised):
    """An LSSF=0 (cross-section) table carrying a realisation's MT2/18/102.

    Scaled band by band by realised/evaluated where MF3 holds the resonances
    -- what OpenMC does to an LSSF=1 table through the smooth cross section --
    and shifted by realised - evaluated where MF3 is the background PURR
    added. Unit factors give the table back unchanged.
    """
    holds, pairs = realised
    if not pairs:
        return table
    out = copy.deepcopy(table)
    E = np.asarray(table.energies, dtype=float)
    total = out.table[:, 1, :]
    for mt, row in ((2, 2), (18, 3), (102, 4)):
        if mt not in pairs:
            continue
        new, old = (np.asarray(f.evaluate(E), dtype=float) for f in pairs[mt])
        values = out.table[:, row, :]
        if holds:
            ratio = np.where(old > 0, new / np.where(old > 0, old, 1.0), 1.0)
            moved = values * ratio[:, None]
        else:
            moved = values + (new - old)[:, None]
        total += moved - values
        out.table[:, row, :] = moved
    return out


def _attachURR(out, tables):
    m = _m()
    for T, table in tables.items():
        ulabel = urrLabel(T)
        if ulabel not in out.styles.labels:
            out.styles.add(m.URR_probabilityTables(label=ulabel, derivedFrom=heatedLabel(T)))
        for mt in (2, 18, 102):
            reaction = out.findReactionByENDF_MT(mt)
            if reaction is not None:
                reaction.crossSection[ulabel] = m.URR_probabilityTables1d(label=ulabel, table=table)


def _hasURR(suite) -> bool:
    return suite.resonances is not None and suite.resonances.unresolved is not None


# ----------------------------------------------------------------------
# Products
# ----------------------------------------------------------------------

def _mf6Record(reaction, product):
    derived = getattr(product, "_lineRecord", None)
    if derived is not None:
        return derived
    provenance = getattr(reaction, "provenance", None)
    fields = getattr(provenance, "headerFields", None) or {}
    block = fields.get("mf6")
    records = block.get("products", []) if isinstance(block, dict) else (block or [])
    for record in records if isinstance(records, list) else []:
        if isinstance(record, dict) and record.get("label") == product.label:
            return record
    return None


def _inFileSix(reaction, product, flags):
    """Whether MF6 states the product's distribution (LAW=0 leaves it to MF4 and MF5): its record, or FUDGE's flags."""
    record = _mf6Record(reaction, product)
    if record is not None:
        return record.get("law") != 0
    return bool(flags) and _fromMF6(reaction, flags)(product.label)


def _zaOf(pid: str) -> int:
    from kika.nuclear_data.model import zaFromPid

    return zaFromPid(pid)


def _evaluated(component):
    """The evaluated function of a component. A GNDS ``resonancesWithBackground``
    is an instruction plus a background; its function is the background, its
    three regions joined in one ``regions1d`` (what an ENDF tape's MF3 states)."""
    if component is None or not component.forms:
        return None
    form = component.forms.get(EVAL_LABEL) or next(iter(component.forms.values()))
    m = _m()
    if isinstance(form, m.ResonancesWithBackground) and form.background is not None:
        background = form.background
        pieces = [v for v in (background.resolvedRegion, background.unresolvedRegion,
                              background.fastRegion) if v is not None]
        children = [c for piece in pieces
                    for c in (piece.function1ds if isinstance(piece, m.Regions1d) else [piece])]
        if children:
            children.sort(key=lambda c: c.domainMin)
            return m.Regions1d(function1ds=children, axes=children[0].axes)
    return form


def _photonFlags(suite) -> Dict[Tuple[str, str], str]:
    """``{(reaction label, product label): first flag}`` of FUDGE's ``ENDFconversionFlags``
    (``MF13``, ``MF6``, ``ESk=``): which ENDF file a photon of a GNDS evaluation was in."""
    import re

    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags

    flags = EndfConversionFlags.of(suite)
    out = {}
    pattern = re.compile(r"\[@label='([^']*)'\]/outputChannel/products/product\[@label='([^']*)'\]$")
    for path, value in (flags.conversions if flags is not None else []):
        match = pattern.search(path)
        if match:
            out[(match.group(1), match.group(2))] = value.split(",")[0].strip()
    return out


#: The products an ACE table carries: neutrons, photons and the light charged
#: particles MCNP transports (PTYPE 9, 31, 32, 33, 34).
ACE_PARTICLES = ("n", "photon", "H1", "H2", "H3", "He3", "He4")


def _ownSigma(orphan):
    """An orphan's own σ -- MF13 on an MT with no MF3 -- or ``None`` when it refers to a sum."""
    m = _m()
    form = orphan.crossSection.forms.get(EVAL_LABEL)
    return form if isinstance(form, (m.XYs1d, m.Regions1d)) else None


def _linlinOf(form) -> Tuple[np.ndarray, np.ndarray]:
    from kika.algebra.laws import interval_laws
    from kika.algebra.refine import to_linlin

    x, y, pairs = form.toEndfRegions()
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return to_linlin(x, y, interval_laws(x.size, [tuple(p) for p in pairs]))


def _sharesOf(orphan, own, target, label, report):
    """``orphan`` with each photon's multiplicity σ_γk / σ_target instead of σ_γk / σ_own.

    On σ_γk's grid ∪ σ_target's points inside it, lin-lin, 0 where σ_target = 0
    (the ENDF adapter's MF13 division), with σ_target at ``label``: the
    coldest temperature, a yield being one table for every temperature.
    """
    from kika.algebra.evaluate import sample_on_union
    from kika.algebra.grid import discontinuities, union
    from kika.algebra.laws import LINLIN

    m = _m()
    sx, sy = _linlinOf(own)
    sigma = target.crossSection.forms[label]
    tx, ty = np.asarray(sigma.xs, dtype=float), np.asarray(sigma.ys, dtype=float)
    proxy = copy.copy(orphan)
    proxy.outputChannel = m.OutputChannel(Q=orphan.outputChannel.Q, genre=orphan.outputChannel.genre)
    zeros = 0
    for product in orphan.outputChannel.products:
        share = copy.copy(product)
        if product.multiplicity is not None:
            fx, fy = _linlinOf(product.multiplicity.form)
            gamma = fy * sample_on_union(sx, sy, LINLIN, fx)
            inside = (tx > fx[0]) & (tx < fx[-1])
            steps = [float(v) for v in discontinuities(fx)]
            steps += [float(v) for v in discontinuities(tx) if fx[0] < v < fx[-1]]
            u = union([fx, tx[inside]], steps=steps)
            numerator = sample_on_union(fx, gamma, LINLIN, u)
            denominator = sample_on_union(tx, ty, LINLIN, u)
            zero = denominator == 0.0
            zeros += int(zero.sum())
            y = np.where(zero, 0.0, numerator / np.where(zero, 1.0, denominator))
            share.multiplicity = m.Multiplicity(form=m.XYs1d(
                xs=u, ys=y, axes=m.multiplicityAxes(), label=EVAL_LABEL))
        proxy.outputChannel.products.products.append(share)
    report.approximated(
        f"MT{orphan.ENDF_MT}: MF13 with no MF3 of its own, so each photon's yield is σ_γ "
        f"over the sum it hangs on ({label}), lin-lin on σ_γ's grid and the sum's"
        + (f"; 0 at {zeros} point(s) where the sum is 0" if zeros else ""))
    return proxy


def _keptOrphan(orphan, own, mt, heated, grids, awr, zaTarget, options, report, flags, particles):
    """An orphan with no reaction to hang on, kept with σ_γ on each temperature's grid."""
    from kika.algebra.evaluate import sample_on_union
    from kika.algebra.laws import LINLIN

    m = _m()
    sx, sy = _linlinOf(own)
    cs = m.CrossSection()
    for T in heated:
        grid = grids[T]
        on = grid[int(np.searchsorted(grid, sx[0], side="left")):]
        cs[heatedLabel(T)] = m.XYs1d(xs=on, ys=sample_on_union(sx, sy, LINLIN, on),
                                     axes=m.crossSectionAxes(), label=heatedLabel(T))
    kept = m.Reaction(id=m.ReactionId(label=orphan.label, ENDF_MT=int(mt)), crossSection=cs,
                      outputChannel=m.OutputChannel(Q=m.Q(value=0.0), genre=orphan.outputChannel.genre),
                      provenance=m.Hdf5Provenance(attributes={"redundant": 1}))
    _products(orphan, kept.outputChannel, mt, awr, zaTarget, options, report, flags=flags,
              particles=particles)
    report.warn(f"MT{mt}: photons stated (MF13) on an MT with no cross section and no partials, "
                f"kept as an orphan product with σ_γ as its σ")
    return kept


def _products(reaction, channel, mt, awr, zaTarget, options, report, pops=None, flags=None,
              particles=("n", "photon"), qi=None, totals=None, targetLevel=0):
    """The ``particles`` products with Monte Carlo distributions, onto ``channel``."""
    m = _m()
    from kika.processing.tabulation import TabulationContext, tabulateDistribution

    from kika.endf.model_adapter.photon_lines import mergedLineSpectra

    # An MF6 photon whose lines the decoder split into products goes back
    # to one product with the lines first in its tables, as ACER writes it;
    # from GNDS, under the file's total photon multiplicity (``totals``).
    merged, hidden = mergedLineSpectra(reaction, totals, _fromMF6(reaction, flags), awr)
    explicitPhotons = False
    from kika.endf.model_adapter.photon_lines import mf6Products

    for product in mf6Products(reaction):
        if product.pid not in particles or product.label in hidden:
            continue
        product = merged.get(product.label, product)
        new = _tabulatedProduct(product, reaction, mt, awr, zaTarget, options, report, flags=flags,
                                qi=qi, pops=pops)
        if new is not None:
            channel.products.products.append(new)
            explicitPhotons |= product.pid == "photon"
    if not explicitPhotons and "photon" in particles:
        for product in _decayPhotons(reaction):
            # A Branching3d points at the level's cascade in PoPs, which
            # _cascadePhotons writes; an Unspecified states nothing. Neither
            # is a photon lost (Fe-56 MT51, O-17 MT51).
            if isinstance(_evaluated(product.distribution), (m.Branching3d, m.Unspecified)):
                continue
            new = _tabulatedProduct(product, reaction, mt, awr, zaTarget, options, report, flags=flags,
                                    qi=qi)
            if new is not None:
                channel.products.products.append(new)
                explicitPhotons = True
    if "n" in particles:
        _oneListOfProducts(reaction, channel, mt, awr, zaTarget, options, report, pops, flags, qi)
    _joinNeutrons(channel, mt, report)
    _primaryPhotonBound(channel, mt, awr, report)
    if not explicitPhotons:
        for photon in _cascadePhotons(pops, reaction, awr, targetLevel):
            channel.products.products.append(photon)
    data = reaction.outputChannel.fissionFragmentData
    if data is not None and len(data.delayedNeutrons):
        channel.fissionFragmentData = m.FissionFragmentData()
        for family in data.delayedNeutrons:
            product = family.product
            new = _tabulatedProduct(product, reaction, mt, awr, zaTarget, options, report,
                                    delayed=True) if product is not None else None
            if new is None:
                report.lost(f"MT{mt}: delayed family {family.label} has no spectrum or "
                            f"multiplicity and was not written")
                continue
            channel.fissionFragmentData.delayedNeutrons.append(
                m.DelayedNeutron(label=family.label, rate=family.rate, product=new))
        channel.fissionFragmentData.fissionEnergyReleases = list(data.fissionEnergyReleases)


def _oneListOfProducts(reaction, channel, mt, awr, zaTarget, options, report, pops, flags, qi):
    from .restated import oneList

    done = {}

    def tabulated(product):
        if product.label not in done:
            done[product.label] = next((p for p in channel.products.products if p.label == product.label), None) or \
                _tabulatedProduct(product, reaction, mt, awr, zaTarget, options, _m().ConversionReport(), flags=flags,
                                  qi=qi, pops=pops)
        return done[product.label]

    Q = qi if qi is not None else getattr(getattr(reaction.outputChannel, "Q", None), "value", None)
    oneList(list(reaction.outputChannel.products), channel, mt, awr, zaTarget % 1000, Q, options, report, tabulated)


def _joinNeutrons(channel, mt, report):
    """The neutrons of several products as one, the only one a transport code draws from."""
    m = _m()
    products = channel.products.products
    neutrons = [p for p in products if p.pid == "n"]
    if len(neutrons) < 2:
        return
    tables = [_flatten(p.multiplicity.form) if isinstance(p.multiplicity.form, (m.XYs1d, m.Regions1d)) else None
              for p in neutrons]
    ranges = {(float(t[0][0]), float(t[0][-1])) for t in tables if t is not None}
    if None in tables or len(ranges) > 1 or any(np.ptp(t[1]) != 0.0 for t in tables):
        raise HDF5FormatError(f"MT{mt}: {len(neutrons)} neutron products whose multiplicities change with energy "
                              f"cannot be written as one")
    (lo, hi), = ranges
    count = [float(t[1][0]) for t in tables]
    laws = []
    for product, n in zip(neutrons, count):
        weight = m.XYs1d(xs=np.array([lo, hi]), ys=np.full(2, n / sum(count)))
        form = product.distribution[MONTE_CARLO_LABEL]
        if isinstance(form, m.DistributionMixture):
            raise HDF5FormatError(f"MT{mt} {product.label}: several laws in one of {len(neutrons)} neutron products")
        laws.append(m.Weighted(weight=weight, functional=form))
    if len({law.functional.productFrame for law in laws}) > 1:
        raise HDF5FormatError(f"MT{mt}: neutron products in both frames of reference cannot be written as one")
    first = neutrons[0]
    first.distribution[MONTE_CARLO_LABEL] = m.DistributionMixture(weighted=laws, label=MONTE_CARLO_LABEL)
    first.multiplicity = m.Multiplicity(form=m.XYs1d(xs=np.array([lo, hi]), ys=np.full(2, sum(count))))
    products[:] = [p for p in products if p.pid != "n" or p is first]
    report.approximated(f"MT{mt}: {len(neutrons)} neutron distributions written as one product of {sum(count):g} "
                        f"neutrons; each neutron is drawn from one of them, independently of the others")


def _isotropicPhotonAngle(lo, hi):
    """The explicit isotropic table OpenMC's files carry for a photon: histogram, two energies."""
    m = _m()
    table = lambda e: m.Xs_pdf_cdf1d(xs=[-1.0, 1.0], pdf=[0.5, 0.5], cdf=[0.0, 1.0],  # noqa: E731
                                     interpolation=m.Interpolation.flat, outerDomainValue=e)
    return m.XYs2d(function1ds=[table(float(lo)), table(float(hi))], label=MONTE_CARLO_LABEL)


def _reactionRange(reaction):
    """``(threshold, top)`` as the evaluation states them: MF3's first and last
    energy, which ACER takes for the reaction's range. The 0 K forms may run
    lower, with zeros, when the reconstruction put them on its union grid."""
    m = _m()
    form = reaction.crossSection.forms.get(EVAL_LABEL)
    if not isinstance(form, (m.XYs1d, m.Regions1d)):
        form = reaction.crossSection[RECON_LABEL]
    x = _flatten(form)[0]
    return float(x[0]), float(x[-1])


def _explicitPhotonAngle(form, reaction):
    """A photon's isotropic angle written as OpenMC's files write it, not left out."""
    m = _m()
    targets = form.weighted if isinstance(form, m.DistributionMixture) else [m.Weighted(functional=form)]
    for term in targets:
        f = term.functional
        if isinstance(f, m.Uncorrelated) and isinstance(f.angular, m.Isotropic2d):
            lo, hi = _reactionRange(reaction)
            f.angular = _isotropicPhotonAngle(lo, hi)


def _decayPhotons(reaction):
    """The photons a residual's own decay states, at any depth.

    FUDGE writes a level's de-excitation under the residual it leaves, not
    beside it: NNDC's Cl-35 MT51 is ``n + (Cl35_e1 -> Cl35 + photon)``, the
    photon in ``Cl35_e1``'s outputChannel. The tape states the same photon on
    the reaction (MF12/MF14 MT51), and ACER writes it on the reaction.
    """
    out = []
    pending = [p for p in reaction.outputChannel.products if p.pid not in ("n", "photon")]
    while pending:
        channel = getattr(pending.pop(0), "outputChannel", None)
        for product in (channel.products if channel is not None else ()):
            if product.pid == "photon":
                out.append(product)
            else:
                pending.append(product)
    return out


def _isomerLevel(suite) -> int:
    from kika.nuclear_data.model.endf_conversion import isomerLevel
    return isomerLevel(suite)


def _cascadePhotons(pops, reaction, awr, targetLevel=0):
    """The gamma lines of the residual level a reaction leaves, as photon products.

    An evaluation such as ENDF/B-VIII.1 Fe-56 states a level's de-excitation
    once, on the level (MF12 LO=2, in PoPs ``decayData``), not on every
    reaction that populates it; ACER turns the cascade into one discrete line
    per transition with a constant yield over the reaction's range, which is
    what the official files carry (Fe-56 MT52: 1 238 327 eV x 0.999862 and
    846 778 eV x 0.9997041).
    """
    m = _m()
    if pops is None:
        return []
    residuals = [p.pid for p in reaction.outputChannel.products if p.pid not in ("n", "photon")]
    # A discrete-level reaction whose residual came as the ground state (U-234
    # MT52: the recoil the two-body MF4 adapter made, to which the level's
    # decay was then attached) de-excites the level its MT names.
    from kika.endf.model_adapter.residuals import levelSeries

    series = levelSeries(int(reaction.ENDF_MT), targetLevel) if reaction.ENDF_MT is not None else None
    if series is not None and series[2] > 0:
        for i, pid in enumerate(residuals):
            try:
                za = m.zaFromPid(pid)
            except ValueError:
                continue
            level = m.pidFromZA(za, series[2])
            if level != pid and level in pops and m.pidFromZA(za, 0) == pid:
                residuals[i] = level
    out = []
    lo, hi = _reactionRange(reaction)
    for pid in residuals:
        if pid not in pops:
            continue
        for line in m.cascadeLines(pops, pid):
            if not line.photons > 0:
                # A transition with no photons (all conversion electrons, or a
                # zero branching) is not written, as ACER does not write it.
                continue
            product = m.Product(pid="photon", label="photon")
            product.multiplicity = m.Multiplicity(form=m.XYs1d(xs=[lo, hi], ys=[line.photons] * 2))
            product.distribution = m.Distribution()
            product.distribution[MONTE_CARLO_LABEL] = m.Uncorrelated(
                angular=_isotropicPhotonAngle(lo, hi),
                energy=m.DiscretePhotonEnergy(primaryFlag=0, energy=float(line.energy),
                                              atomicWeightRatio=awr),
                label=MONTE_CARLO_LABEL, productFrame=m.Frame.lab)
            product.provenance = m.Hdf5Provenance(attributes={"emission_mode": "prompt", "MFTYPE": 12})
            out.append(product)
    return out


def _primaryPhotonBound(channel, mt, awr, report):
    """Say how far the primary lines of ``channel`` are from relativistic kinematics."""
    from kika.processing.tabulation.two_body import primaryPhotonError

    worst = None
    for product in channel.products.products:
        form = product.distribution.forms.get(MONTE_CARLO_LABEL)
        energy = getattr(form, "energy", None)
        lines = getattr(product.provenance, "attributes", {}).get(PHOTON_LINES) or [
            [getattr(energy, "primaryFlag", 0), getattr(energy, "energy", 0.0)]]
        for constant in [value for flag, value in lines if flag == 2]:
            incident = form.angular.outerDomainValues
            found = primaryPhotonError(constant, awr, np.linspace(incident[0], incident[-1], 65))
            worst = found if worst is None else max(worst, found)
    if worst is not None:
        error, E, doppler = worst
        report.approximated(f"MT{mt}: primary photons are written as lines that move by A/(A+1) of the incident "
                            f"energy; their mean laboratory energy is off by up to {error:.1e} at {E:.3g} eV, "
                            f"and the lines leave out a Doppler half width of {doppler:.1%} there")


def _statedMassRatio(product, record, pops):
    """The product's mass in neutron masses: its MF6 subsection's AWP, else the particle's in PoPs."""
    from kika.endf.model_adapter.light_masses import ratioFromAtomic

    if record is not None and record.get("awp"):
        return float(record["awp"])
    mass = getattr(pops[product.pid], "mass", None) if pops is not None and product.pid in pops else None
    return ratioFromAtomic(_zaOf(product.pid), mass.convertedTo("amu").value) if mass is not None else None


def _twoBodyPartner(product, reaction):
    """``(pid, evaluated form)`` of the product a recoil's distribution points at, or ``None``."""
    form = _evaluated(product.distribution)
    if not getattr(form, "isRecoil", False):
        return None
    found = re.search(r"product\[@label='([^']+)'\]", form.recoilHref)
    for other in reaction.outputChannel.products:
        if found and other.label == found.group(1):
            return other.pid, _evaluated(other.distribution)
    return None


def _photonLines(record):
    """The lines of a merged MF6 photon spectrum, by the names of the products it was split into."""
    from kika.endf.model_adapter.photon_lines import LINES_KEY, primaryEnergies
    from kika.processing.tabulation import PhotonLines

    fields = (record or {}).get("law_fields") or {}
    meta = fields.get(LINES_KEY)
    if meta is None:
        if any(fields.get("nd") or ()) and not any(fields.get("na") or ()):
            raise HDF5FormatError("the discrete lines of this photon spectrum do not keep their energies between "
                                  "incident energies")
        return None
    return PhotonLines(nodes=meta["nodes"], primary=primaryEnergies(meta), ratio=meta["ratio"])


def _productContext(product, reaction, mt, awr, zaTarget, options, report, qi=None, pops=None,
                    flags=None):
    """The TabulationContext :func:`_tabulatedProduct` tabulates a product with."""
    from kika.processing.tabulation import TabulationContext

    record = _mf6Record(reaction, product)
    discrete = None
    if record is not None:
        discrete = (record.get("law_fields") or {}).get("nd")
    return TabulationContext(lines=_photonLines(record) if product.pid == "photon" else None,
                             awr=awr, zaTarget=zaTarget, mt=mt,
                             Q=qi if qi is not None else reaction.outputChannel.Q.value,
                             pid=product.pid,
                             zaEmitted=_zaOf(product.pid) if product.pid != "photon" else 0,
                             discrete=discrete, options=options, report=report,
                             awp=_statedMassRatio(product, record, pops)
                             if product.pid not in ("n", "photon") else None,
                             partner=_twoBodyPartner(product, reaction),
                             fileSix=_inFileSix(reaction, product, flags),
                             laboratoryEnergy="mf5" in (getattr(product.provenance, "headerFields", None) or {}),
                             bindingEnergy=product.pid == "photon"
                             and _photonFile(reaction, record, product, flags) in (12, 13))


#: The products' tabulations started on the processing's pool: key -> (form, future).
_PRODUCT_TABULATIONS = contextvars.ContextVar("kika_product_tabulations", default=None)

#: The ``kept`` of the call in hand and the keys it has taken from it.
_KEPT_TABULATIONS = contextvars.ContextVar("kika_kept_tabulations", default=(None, frozenset()))


def _tabulationKey(form, context):
    discrete = context.discrete
    if isinstance(discrete, list):
        discrete = tuple(discrete)
    return (id(form), context.awr, context.zaTarget, context.mt, context.Q, context.pid,
            context.zaEmitted, discrete, context.options, context.awp, context.fileSix)


def _tabulationJob(job):
    """``(tabulated, report, error)`` of one product's tabulation, in a worker process:
    what the report says is replayed where the table is taken."""
    import dataclasses

    from kika.processing.tabulation import tabulateDistribution

    form, context = job
    report = _m().ConversionReport()
    context = dataclasses.replace(context, report=report)
    try:
        return tabulateDistribution(form, context), report, None
    except (TypeError, ValueError) as exc:
        return None, report, exc


def _tabulate(form, context):
    """``tabulateDistribution(form, context)``, or the same table started on the pool,
    its messages said to ``context.report`` here, in the order the sequential call says
    them. A table is taken once; a second request tabulates again, as it did."""
    from kika.processing.tabulation import tabulateDistribution

    store = _PRODUCT_TABULATIONS.get()
    kept, taken = _KEPT_TABULATIONS.get()
    key = _tabulationKey(form, context)
    entry = store.pop(key, None) if store is not None else None
    result = entry[1].result() if entry is not None and entry[0] is form else None
    if kept is not None and key not in taken:
        taken.add(key)
        if ("tabulated", key) not in kept:
            kept["tabulated", key] = result or _tabulationJob((form, context)), form  # the form too: the key has its id
        result = kept["tabulated", key][0]
    if result is None:
        return tabulateDistribution(form, context)
    tabulated, said, error = result
    if context.report is not None:
        context.report.extend(said)
    if error is not None:
        raise error
    return tabulated


def _startPrefetch(work, leaves, awr, zaTarget, options, particles, workers, omit):
    """Open the processing's pool and start on it the tabulations that are pure Python:
    each leaf's products (as :func:`_products` will ask for them) and, for the heating, the
    charged particles. Only with more than one worker; a table not started here is made
    where it is asked for, the same table."""
    from concurrent.futures import ProcessPoolExecutor

    from kika.endf.model_adapter.photon_lines import mergedLineSpectra
    from kika.processing import heating as H
    from kika.processing.workers import pool_default, resolve

    count = resolve(workers, pool_default())
    if count < 2 or H._PREFETCH.get() is not None:
        return
    m = _m()
    jobs = []
    flags = _photonFlags(work)
    for leaf in leaves:
        reaction = leaf.reaction
        merged, hidden = mergedLineSpectra(reaction, work.sums.multiplicitySums,
                                           _fromMF6(reaction, flags), awr)
        for product in reaction.outputChannel.products:
            if product.pid not in particles or product.label in hidden or product.label in merged:
                continue
            form = _evaluated(product.distribution)
            if form is None or isinstance(form, m.Isotropic2d):
                continue
            context = _productContext(product, reaction, leaf.mt, awr, zaTarget, options, None,
                                      qi=reactionQI(reaction, work), pops=work.PoPs, flags=flags)
            jobs.append((form, context))
    heavy = [] if "kerma" in omit and "damage" in omit else \
        H._heavyJobs(work, work, {leaf.mt for leaf in leaves}, awr, zaTarget)
    if len(jobs) + len(heavy) < 4:
        return
    pool = ProcessPoolExecutor(max_workers=count)
    H._PREFETCH.set(pool)
    store, kept = {}, _KEPT_TABULATIONS.get()[0] or {}
    for form, context in jobs:
        if ("tabulated", _tabulationKey(form, context)) in kept:
            continue
        store.setdefault(_tabulationKey(form, context), (form, pool.submit(_tabulationJob, (form, context))))
    _PRODUCT_TABULATIONS.set(store)
    H._prefetchHeavy(heavy, count)


def _tabulatedProduct(product, reaction, mt, awr, zaTarget, options, report, delayed=False,
                      flags=None, qi=None, pops=None):
    m = _m()
    from kika.processing.tabulation import TabulationContext, tabulateDistribution

    form = _evaluated(product.distribution)
    record = _mf6Record(reaction, product)
    context = _productContext(product, reaction, mt, awr, zaTarget, options, report, qi=qi, pops=pops,
                              flags=flags)
    from kika.processing.tabulation.distribution import LIGHT_PARTICLE_AWP, isLevelMT

    light = product.pid in LIGHT_PARTICLE_AWP and isLevelMT(mt)
    if form is None or isinstance(form, m.Isotropic2d):
        if mt == 2 or (product.pid == "n" and 51 <= mt <= 90) or light:
            # Isotropic in the centre of mass where the evaluation gives no MF4.
            kept = _KEPT_TABULATIONS.get()[0]
            form = m.AngularTwoBody(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
            if kept is not None:
                form = kept.setdefault("isotropic", form)
        else:
            report.lost(f"MT{mt} {product.label}: no distribution; product not written")
            return None
    try:
        tabulated = _tabulate(form, context)
    except (TypeError, ValueError) as error:
        raise HDF5FormatError(f"MT{mt} {product.label}: {type(form).__name__} not tabulated ({error})") from error
    if tabulated is None:
        report.lost(f"MT{mt} {product.label}: a {type(form).__name__} has no Monte Carlo form; "
                    f"product not written")
        return None
    if product.pid == "photon":
        _explicitPhotonAngle(tabulated, reaction)
    new = m.Product(pid=product.pid, label=product.label)
    new.distribution = m.Distribution()
    new.distribution[MONTE_CARLO_LABEL] = tabulated
    multiplicity = product.multiplicity.form if product.multiplicity is not None else None
    if multiplicity is None or not isinstance(multiplicity, m.Function1d):
        if (product.pid == "n" and not delayed) or light:
            # The MT fixes the count an MF4/MF5 section leaves unstated: two for
            # (n,2n). With 1 for all, Nb-93 of ENDF/B-VIII.1 (MF4/MF5) wrote MT16's
            # yield as 1 where OpenMC's file has 2, and MT17's as 1 for 3.
            count = m.impliedMultiplicity(mt, product.pid) or 1
            multiplicity = m.Polynomial1d(coefficients=np.array([float(count)]), domainMin_=0.0,
                                          domainMax_=float("inf"))
        else:
            report.lost(f"MT{mt} {product.label}: multiplicity "
                        f"{type(multiplicity).__name__} is not a number; product not written")
            return None
    new.multiplicity = m.Multiplicity(form=multiplicity)
    new.provenance = m.Hdf5Provenance(attributes={"emission_mode": "delayed" if delayed else "prompt"})
    if product.pid == "photon":
        new.provenance.attributes["MFTYPE"] = _photonFile(reaction, record, product, flags)
        if context.lines is not None:
            new.provenance.attributes[PHOTON_LINES] = [[flag, energy] for _, flag, energy
                                                       in context.lines.ordered(form.energy)]
    return new


def _sayIncidentLaws(suite, particles, flags, report):
    """How many products are not read between incident energies by the law their evaluation states."""
    from kika.processing.tabulation.incident import incidentLaws

    m = _m()
    corresponding, photons, others = 0, 0, 0
    for reaction in [*suite.reactions, *suite.fissionComponents, *suite.sums, *suite.orphanProducts]:
        for product in reaction.outputChannel.products if reaction.outputChannel is not None else ():
            form = _evaluated(product.distribution) if product.pid in particles else None
            table = form.energy if isinstance(form, m.Uncorrelated) else form.f if isinstance(form, m.KalbachMann) \
                else form.xys3d if isinstance(form, m.EnergyAngular) else None
            if not isinstance(table, (m.XYs2d, m.Regions2d, m.XYs3d)):
                continue
            laws = incidentLaws(table)
            corresponding += 12 in laws
            if 2 in laws and (not isinstance(form, m.Uncorrelated) or _inFileSix(reaction, product, flags)):
                photons += product.pid == "photon"
                others += product.pid != "photon"
    if corresponding:
        report.approximated(f"{corresponding} product(s) interpolated between incident energies by corresponding "
                            f"points (INT=12): a transport code reads their tables by unit base")
    if photons or others:
        ways = [f"{count} {what}" for count, what in ((photons, "photon(s) at a fixed outgoing energy"),
                                                      (others, "other particle(s) by unit base")) if count]
        report.approximated(f"MF6 LAW=1 with INT=2 between incident energies, which ENDF-6 does not admit there: "
                            f"{' and '.join(ways)}")


def _fromMF6(reaction, flags):
    """``label -> bool``: FUDGE's flags put the reaction's photon in MF6 (GNDS only)."""
    if not flags:
        return None
    return lambda label: flags.get((reaction.label, label), "") == "MF6"


def _photonFile(reaction, record, product=None, flags=None) -> int:
    """The ACE MFTYPE of a photon: 16 from MF6, 13 from MF13, 12 from MF12.

    What the evaluation states, which an ACE table keeps: MF13 as a production
    cross section, MF12 and MF6 as yields on the reaction. OpenMC's file does
    not tell them apart. From ENDF, the reaction's MF6 record or its MF12/MF13
    header fields say it; from GNDS, FUDGE's conversion flags (``MF13``,
    ``MF6``; a photon with neither is MF12's). A GNDS file with no flags at all
    does not say, and its photons are yields (16).
    """
    if record is not None:
        return 16
    fields = getattr(getattr(reaction, "provenance", None), "headerFields", None) or {}
    if "mf13" in fields or "mf12" in fields:
        return 13 if "mf13" in fields else 12
    if flags and product is not None:
        flag = flags.get((reaction.label, product.label), "")
        return 13 if flag == "MF13" else 16 if flag == "MF6" else 12
    return 16


# ----------------------------------------------------------------------
# Gas, fission, NJOY
# ----------------------------------------------------------------------

def _targetZA(suite) -> Optional[int]:
    target = suite.PoPs[suite.target] if suite.PoPs is not None and suite.target in suite.PoPs else None
    return None if getattr(target, "Z", None) is None else 1000 * int(target.Z) + int(target.A)


def _gasYields(leaves, zaTarget, report=None):
    """``{mt: {gas MT: multiplicity}}`` of the leaves that emit gas, each a number or a table ``(E, y)``
    with its steps moved up as the grid's are."""
    m = _m()
    out = {}
    notes = {"exceeds": [], "overfull": [], "open": []}
    for leaf in leaves:
        if leaf.mt == 2:
            # Elastic emits no gas, as GASPR counts it. A GNDS file lists the
            # target's recoil among elastic's products (H1 on H-1, He4 on He-4),
            # which made H-1's MT203 equal its elastic cross section.
            continue
        counts, status, (low, high) = gasState(leaf.reaction, zaTarget)
        if status == "open":
            notes[status].append(f"MT{leaf.mt}")
        elif status:
            notes[status].append(f"MT{leaf.mt} ({low:.6g} to {high:.6g} eV)")
        out[leaf.mt] = {gasMT: form.constant if isinstance(form, m.Constant1d) else _strictly(*_flatten(form))
                        for gasMT, form in counts.items()}
    if report is None:
        return out
    if notes["exceeds"]:
        report.warn(f"{', '.join(notes['exceeds'])}: the products listed carry more charge or nucleons "
                    f"than there are; the gas production counts what the MT names there")
    if notes["overfull"]:
        report.warn(f"{', '.join(notes['overfull'])}: the light particles listed, with those the unbound nuclei "
                    f"listed break up into, carry more charge or nucleons than there are; the gas production "
                    f"counts them as listed")
    if notes["open"]:
        report.warn(f"{', '.join(notes['open'])}: the products listed do not leave one nucleus (a mixture "
                    f"of final states); the gas production counts them and nothing for what they leave")
    return out


def _gasSums(yields, values, grid, only=None):
    """``{gas MT: (production in b, first index)}`` on ``grid``: the sum of cross section times multiplicity."""
    out = {}
    for mt, counts in yields.items():
        sigma, start = values[mt]
        for gasMT, count in counts.items():
            if only is not None and gasMT not in only:
                continue
            k = count if np.isscalar(count) else algebra.evaluate(*count, algebra.LINLIN, grid, outside="hold")
            total, first = out.get(gasMT, (np.zeros_like(grid), start))
            out[gasMT] = total + k * sigma, min(first, start)
    return out


def _closed(x, y, lo, hi):
    """A table that starts or ends above zero inside ``(lo, hi)``, with the zero outside it as a step."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x[0] > lo and y[0] != 0.0:
        x, y = np.concatenate([x[:1], x]), np.concatenate([[0.0], y])
    if x[-1] < hi and y[-1] != 0.0:
        x, y = np.concatenate([x, x[-1:]]), np.concatenate([y, [0.0]])
    return x, y


def _withNodes(grid, nodes, values):
    """The grid with ``nodes`` (those inside it) and ``{mt: (values, first index)}`` read lin-lin on it."""
    nodes = np.concatenate(nodes)
    finer = np.unique(np.concatenate([grid, nodes[(nodes > grid[0]) & (nodes < grid[-1])]]))
    if finer.size > grid.size:
        values = {mt: (algebra.evaluate(grid, y, algebra.LINLIN, finer), int(np.searchsorted(finer, grid[start])))
                  for mt, (y, start) in values.items()}
    return finer, values


def _endsEarly(formsOf):
    """``[(mt, energy, value)]`` of the reactions the evaluation ends with a value before the last energy of the table."""
    def end(form):
        return tuple(float(v[-1]) for v in _flatten(form))

    top = max((end(forms[RECON_LABEL])[0] for forms in formsOf.values()), default=0.0)
    ends = {mt: end(forms.get(EVAL_LABEL, forms[RECON_LABEL])) for mt, forms in formsOf.items()}
    return [(mt, e, y) for mt, (e, y) in sorted(ends.items()) if y > 0 and e < top * (1.0 - 1.0e-9)]


def _withStartFaces(grid, values):
    """The grid with a node just below each energy where the reactions that start are over ``PHOTON_TOTAL_TOLERANCE`` of the total.

    Without it the total, linear from the node before, holds part of a reaction that is not there yet.
    """
    total = np.sum([y for y, _ in values.values()], axis=0)
    opening = np.zeros_like(total)
    for y, start in values.values():
        opening[start] += y[start]
    opening[0] = 0.0
    starts = np.flatnonzero(opening > PHOTON_TOTAL_TOLERANCE * total + HEATED_FLOOR)
    below = grid[starts] * (1.0 - 1.0e-12)
    below = below[np.nextafter(below, 0.0) > grid[starts - 1]]
    if not below.size:
        return grid, values
    first = {mt: grid[start] for mt, (_, start) in values.items()}
    grid, values = _withNodes(grid, [below], values)
    for mt, (y, _) in values.items():
        y[grid < first[mt]] = 0.0
    return grid, values


def _withGasNodes(grid, values, yields, rtol):
    """The grid with the points that a multiplicity depending on the energy needs for the gas production to be
    lin-lin on it to ``rtol``, the leaves there, and those gas productions."""
    varying = [(mt, gasMT, count) for mt, counts in yields.items() for gasMT, count in counts.items()
               if not np.isscalar(count)]
    if not varying:
        return grid, values, {}
    nodes = [algebra.multiply((grid, values[mt][0], algebra.LINLIN), (*count, algebra.LINLIN), tol=rtol,
                              floor=HEATED_FLOOR)[0] for mt, _, count in varying]
    finer, values = _withNodes(grid, nodes, values)
    return finer, values, _gasSums(yields, values, finer, {gasMT for _, gasMT, _ in varying})


def _photonYields(out, report):
    """The photon yields of ``out`` as the transport codes must read them: a table that does not cover the
    reaction is zero beyond its ends, and a step is two energies."""
    m = _m()
    for host in (*out.reactions, *out.fissionComponents, *out.sums):
        sigmas = [form for label, form in host.crossSection.forms.items() if label != RECON_LABEL]
        cut = {}
        for product in host.outputChannel.products:
            form = product.multiplicity.form
            if product.pid != "photon" or productionOf(product) is not None or not isinstance(form, (m.XYs1d, m.Regions1d)):
                continue
            x, y = _linlinOf(form)
            below = max(float(np.max(s.ys[s.xs < x[0]], initial=0.0)) for s in sigmas)
            above = max(float(np.max(s.ys[s.xs > x[-1]], initial=0.0)) for s in sigmas)
            fuller = _closed(x, y, 0.0 if below > 0 else x[0], math.inf if above > 0 else x[-1])
            if fuller[0].size > x.size:
                for side, end, held in (("below", x[0], y[0] if below > 0 else 0), ("above", x[-1], y[-1] if above > 0 else 0)):
                    if held:
                        cut[side, float(end)] = cut.get((side, float(end)), 0) + 1
            elif not np.any(np.diff(x) == 0):
                continue
            product.multiplicity = m.Multiplicity(form=m.XYs1d(*_strictly(*fuller), axes=m.multiplicityAxes()))
        for (side, end), count in sorted(cut.items()):
            report.approximated(f"MT{host.ENDF_MT}: the yield of {count} photon(s) is not given {side} {end:.6g} eV, where the "
                                f"cross section is not zero; it is zero there", unaffectedScopes=("cross-sections",))


def _withPhotonNodes(out, grids, heated):
    """Add to every grid the energies of the photon yields and those that keep the total photon production,
    which a transport code interpolates between nodes, within ``PHOTON_TOTAL_TOLERANCE``."""
    m = _m()
    hosts = [*out.reactions, *out.fissionComponents, *out.sums, *out.orphanProducts]
    yields = []
    for host in hosts:
        forms = [product.multiplicity.form for product in host.outputChannel.products
                 if product.pid == "photon" and productionOf(product) is None]
        if forms:
            sigmas = [form.xs for label, form in host.crossSection.forms.items() if label != RECON_LABEL]
            span = np.array([min(x[0] for x in sigmas), max(x[-1] for x in sigmas)])
            tables = [_linlinOf(form) if isinstance(form, (m.XYs1d, m.Regions1d)) else
                      (span, np.polynomial.polynomial.polyval(span, form.coefficients
                                                              if isinstance(form, m.Polynomial1d) else [form.constant]))
                      for form in forms]
            yields.append((host, (*algebra.add([(x, y, algebra.LINLIN) for x, y in tables]), algebra.LINLIN)))
    for T, grid in grids.items() if yields else ():
        label = heatedLabel(T)
        pairs = []
        for host, total in yields:
            form = host.crossSection.forms[label]
            pairs.append(((form.xs, form.ys, algebra.LINLIN), total))
        x, y = algebra.add_products(pairs, tol=PHOTON_TOTAL_TOLERANCE, floor=HEATED_FLOOR)
        # a reaction whose table starts above zero: its first value is on that node, so the zero goes just below
        starts = np.flatnonzero((np.diff(x) == 0) & (np.abs(np.diff(y)) > PHOTON_TOTAL_TOLERANCE * np.abs(y[:-1]) + HEATED_FLOOR))
        finer, heated[T] = _withNodes(grid, [x, x[starts] * (1.0 - 1.0e-12)], heated[T])
        if finer.size == grid.size:
            continue
        grids[T] = finer
        for host in hosts:
            form = host.crossSection.forms[label]
            on = finer[int(np.searchsorted(finer, form.xs[0])):]
            host.crossSection[label] = m.XYs1d(xs=on, ys=algebra.evaluate(form.xs, form.ys, algebra.LINLIN, on),
                                               axes=m.crossSectionAxes(), label=label)


def _gas(yields, heated, grids):
    """``{gas MT: cross section}`` with one form per temperature, on the common grids."""
    m = _m()
    out = {}
    for T, values in heated.items():
        for gasMT, (y, start) in sorted(_gasSums(yields, values, grids[T]).items()):
            out.setdefault(gasMT, m.CrossSection())[heatedLabel(T)] = m.XYs1d(
                xs=grids[T][start:], ys=y[start:], axes=m.crossSectionAxes(), label=heatedLabel(T))
    return dict(sorted(out.items()))


def gasDifference(stated, summed):
    """``(b, eV, b)``: the largest difference of a stated gas production from the sum over the reactions,
    where it is, and the stated peak. ``stated`` is ``(E, sigma)``; ``summed`` the same or ``None`` (no gas)."""
    x, y = (np.asarray(v, dtype=float) for v in stated)
    if summed is not None:
        xs, ys = (np.asarray(v, dtype=float) for v in summed)
        on = algebra.evaluate(xs, ys, algebra.LINLIN, x, outside="zero")
        steps = np.concatenate([x[1:][np.diff(x) == 0], xs[1:][np.diff(xs) == 0]])
    else:
        on, steps = np.zeros_like(y), np.zeros(0)
    # Not at a step (an energy given twice): there the two sides of the
    # jump, Li-7's MT104 threshold at 9.98 MeV, are not the same point.
    diff = np.where(np.isin(x, steps), 0.0, np.abs(on - y))
    k = int(np.argmax(diff))
    return float(diff[k]), float(x[k]), float(y.max())


def _replacedGas(stated, summed, report):
    """How far the evaluation's own MT203-207 is from the sum over its reactions that replaces it.

    Neither is always the better: Li-7's stated MT207 holds the two alphas of
    each capture (Li-8 decays to Be-8, two alphas), 4.6 b at 1e-5 eV, that no
    reaction emits; JENDL-5 F-19's stated MT203-207 stop at 20 MeV, where its
    MT5 emits up to 0.44 b of protons to 200 MeV. The sum is what GASPR writes,
    and it is consistent with the reactions the file transports.

    Returns one row per replaced MT: ``mt``, ``difference_b`` (the largest
    absolute difference), ``at_eV`` (where), ``peak_b`` (of the stated total)
    and ``fraction`` (the difference over the peak).
    """
    rows = []
    for mt, reaction in sorted(stated.items()):
        worst, at, peak = gasDifference(_flatten(reaction.crossSection[RECON_LABEL]),
                                        _flatten(summed[mt][next(iter(summed[mt]))]) if mt in summed else None)
        fraction = worst / peak if peak > 0 else 0.0
        report.warn(f"MT{mt}: the gas production the evaluation states is replaced by the sum over "
                    f"its reactions, as GASPR replaces it; they differ by at most {worst:.2g} b at "
                    f"{at:.3g} eV ({fraction:.1e} of the stated peak)")
        rows.append(dict(mt=mt, difference_b=worst, at_eV=at, peak_b=peak, fraction=fraction))
    return rows


def _fission(work, out, report):
    m = _m()
    from .fission_energy import openmcTerms
    from .neutron_decode import TOTAL_NUBAR_LABEL

    fission = next((r for r in out.reactions if r.ENDF_MT in FISSION_MTS), None) \
        or next((r for r in out.sums if r.ENDF_MT == 18), None)
    if fission is None:
        return
    total = work.sums.multiplicitySums.byENDF_MT(452)
    if total is not None and total.multiplicity is not None and \
            any(p.pid == "n" for p in fission.outputChannel.products):
        summed = m.MultiplicitySum(label=TOTAL_NUBAR_LABEL, multiplicity=total.multiplicity,
                                   ENDF_MT=452)
        prompt = next(p for p in fission.outputChannel.products if p.pid == "n")
        if work.sums.multiplicitySums.byENDF_MT(455) is not None or \
                (fission.outputChannel.fissionFragmentData is not None
                 and len(fission.outputChannel.fissionFragmentData.delayedNeutrons)):
            out.sums.multiplicitySums.append(summed)
            delayed = work.sums.multiplicitySums.byENDF_MT(455)
            if delayed is not None and delayed.multiplicity is not None:
                # MF1/455 as the evaluation states it: an ACE table's DNU (the
                # OpenMC file states only each group's yield)
                out.sums.multiplicitySums.append(m.MultiplicitySum(
                    label="delayed fission neutron multiplicity", multiplicity=delayed.multiplicity,
                    ENDF_MT=455))
        else:
            prompt.provenance.attributes["emission_mode"] = "total"
    data = fission.outputChannel.fissionFragmentData
    if data is not None and data.fissionEnergyReleases:
        neutron = next((p for p in fission.outputChannel.products if p.pid == "n"), None)
        nu = neutron.multiplicity.form if neutron is not None else None
        release = openmcTerms(data.fissionEnergyReleases[0], nu, report)
        data.fissionEnergyReleases = [release]
    elif data is None:
        evaluated = next((r for r in work.reactions if r.ENDF_MT == fission.ENDF_MT), None)
        source = evaluated.outputChannel.fissionFragmentData if evaluated is not None else None
        if source is not None and source.fissionEnergyReleases:
            neutron = next((p for p in fission.outputChannel.products if p.pid == "n"), None)
            nu = neutron.multiplicity.form if neutron is not None else None
            fission.outputChannel.fissionFragmentData = m.FissionFragmentData(
                fissionEnergyReleases=[openmcTerms(source.fissionEnergyReleases[0], nu, report)])
    if any(p.pid == "photon" for p in fission.outputChannel.products):
        noteDelayedPhotons(fission.outputChannel.fissionFragmentData, fission.ENDF_MT, report)



def _leafReactions(work) -> list:
    """``[(container, reaction)]`` processSuite tabulates: no sums, no stated gas production,
    and MT18 left out where its chances are given."""
    leaves = [(container, reaction) for container in ("reactions", "fissionComponents")
              for reaction in getattr(work, container)
              if reaction.ENDF_MT is not None and reaction.ENDF_MT not in NEVER
              and reaction.ENDF_MT not in GAS_MTS]
    if {r.ENDF_MT for _, r in leaves} & {19, 20, 21, 38}:
        leaves = [(c, r) for c, r in leaves if not (r.ENDF_MT == 18 and c == "reactions")]
    return leaves


#: b: below it the after-thinning check measures the error against 1e-8 b, not the value.
THINNING_CHECK_FLOOR = 1.0e-8


def _thinningCheck(sources, tables, hi, thinning, temperature, clip=False):
    """``{MT: worst ratio}`` of each delivered table ``tables[MT] = (E, sigma)`` against its broadened
    form ``sources[MT]``, at every node of the form from the table's first energy to ``hi``: the
    difference over ``thinning`` (tightened below 0.4999 eV) times max(|broadened|, 1e-8 b), plus the
    thinning's own absolute floor, ``HEATED_FLOOR``. Raises
    above 1, so a thinned table that drifted is never delivered; ``clip`` compares with the form
    clipped at 0, as the tables are."""
    from kika.processing.doppler import DopplerConvergenceError
    from kika.processing.tolerances import thermalFactor
    worst = {}
    for mt, form in sources.items():
        if mt not in tables:
            continue
        x, y = _strictly(*_flatten(form))  # a step survives only at the source's own temperature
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


def _ceiling(work, thnmax):
    """The broadening's ceiling in eV: *thnmax*, or infinity (the whole range) for ``None``."""
    if thnmax is None:
        return math.inf
    if isinstance(thnmax, str) or not float(thnmax) > 0:
        raise ValueError(f"thnmax is an energy in eV > 0, or None for the whole range; got {thnmax!r}")
    return float(thnmax)


def urrTablesFor(suite, temperatures, *, context=None, thnmax=DEFAULT_THNMAX,
                 thinning: Optional[float] = 1.0e-3, workers=None, report=None):
    """``{kelvin: ProbabilityTables}`` of an evaluation as :func:`processSuite` makes them.

    Reconstructed, broadened with the same ceiling and thinning, then :func:`urrTablesOf`
    on :func:`urrTransportXS`: the tables a perturbation run computes once and hands to
    every sample's processing.
    """
    report = report if report is not None else _m().ConversionReport()
    temperatures = [float(t) for t in temperatures]
    work = _reconstructed(suite, context, report, workers)
    _linearised(work, report)
    broadened = _broadenAll(work, temperatures, float(_ceiling(work, thnmax)),
                            dopplerOptions(thinning), workers)
    return urrTablesOf(work, temperatures, context=context, workers=workers, report=report,
                       transportXS=urrTransportXS(work, broadened, temperatures))


def urrTransportXS(work, broadened, temperatures) -> Dict[float, np.ndarray]:
    """``{kelvin: (nE, 4)}``: the smooth cross sections OpenMC multiplies a URR table by.

    Elastic, fission, all non-fission disappearance and the competing reaction, on
    PURR's grid, from the leaves of *work* (a suite with its 0 K forms): broadened
    below the ceiling of ``broadened = {kelvin: (forms, ceiling)}``, 0 K above it or
    where ``broadened`` is ``None``, negatives clipped as OpenMC clips them. The
    statistical stopping rule of :func:`urrTablesOf` is measured on them; processSuite,
    ``process_endf`` and :func:`urrTablesFor` all take them from here, so their tables
    are the same.
    """
    from kika.processing.resonances.probability_tables import competitionFlags, unresolvedGrid, probabilityTableInputs

    energies = unresolvedGrid(work.resonances.unresolved)
    _, competing = probabilityTableInputs(work, energies, form=_evaluated)
    inelastic, _ = competitionFlags(competing)
    leaves = _leafReactions(work)
    out = {}
    for temperature in temperatures:
        forms, hi = broadened[temperature] if broadened is not None else ({}, -np.inf)
        values = {}
        for _, reaction in leaves:
            cold = _onGrid(reaction.crossSection[RECON_LABEL], energies)
            hot = _onGrid(forms[reaction.label], energies) if reaction.label in forms else cold
            values[reaction.ENDF_MT] = np.maximum(np.where(energies <= hi, hot, cold), 0.0)
        out[float(temperature)] = _transportColumns(values, len(energies), inelastic)
    return out


def _transportColumns(values, n, inelastic) -> np.ndarray:
    """``(n, 4)`` from ``{MT: sigma}`` of leaves: elastic, fission, all non-fission
    disappearance (OpenMC's "capture"), and the competing MT (4: the sum of 51-91)."""
    result = np.zeros((n, 4))
    for mt, x in values.items():
        if mt == 2:
            result[:, 0] += x
        elif mt in FISSION_MTS:
            result[:, 1] += x
        elif 102 <= mt <= 117 or 600 <= mt <= 849 or mt in (118, 119, 120, 121, 122, 124):
            result[:, 2] += x
    if inelastic > 0:
        if inelastic in values:
            result[:, 3] = values[inelastic]
        elif inelastic == 4:
            result[:, 3] = sum((x for mt, x in values.items() if 51 <= mt <= 91), np.zeros(n))
        else:
            raise ValueError(f"URR competing MT{inelastic} has no smooth cross section")
    return result


#: What ``fission_heating`` of MT301 says in a file of kika: the fragments' kinetic energy alone.
FISSION_HEATING = "EFR"


def elasticAtRest(work) -> Tuple[np.ndarray, np.ndarray]:
    """The 0 K elastic (eV, barns) of a working suite, which its broadening starts from."""
    elastic = next(r for r in work.reactions if r.ENDF_MT == 2)
    return _strictly(*_flatten(elastic.crossSection[RECON_LABEL]))


def _moveTo(grid, label, out):
    """Reads every cross section of the temperature ``label`` on ``grid``, which has all the energies of its own."""
    for reaction in [*out.reactions, *out.fissionComponents, *out.sums, *out.productions]:
        form = reaction.crossSection.forms.get(label)
        if form is not None:
            xs = grid[np.searchsorted(grid, form.xs[0]):]
            reaction.crossSection[label] = _m().XYs1d(
                xs=xs, ys=algebra.evaluate(form.xs, form.ys, algebra.LINLIN, xs, outside="hold"), axes=form.axes, label=label)


def _attachHeating(out, work, temperatures, styleKT, grids, wanted, awr, Z, A, ed, report,
                   heatingPartials=(), qa=None, qbar=None, workers=None, thnmax=None, kept=None):
    """MT301, MT901 and MT444 by :func:`kika.processing.heating.heatingOf`, plus fission.

    The fission part is the kinetic energy of the fragments (EFR of MF1/458) in 301 and
    that plus the prompt photons (EGP) in 901. OpenMC's own tools count the delayed betas
    (EB) in both: the ``fission_heating`` attribute of 301 tells the two apart.
    """
    m = _m()
    from kika.processing.heating import fissionRelease
    from kika.processing.heating_grid import heatingOnGrid
    from .fission_energy import evaluate

    # QM from the model when there is no MF3 header (a GNDS evaluation).
    from kika.endf.model_adapter.derive.reactions import reactionQValues
    qm = {mt: q for mt, (_, q) in reactionQValues(work).items() if q is not None}

    release = fissionRelease(out)
    responses = {mt: m.CrossSection() for mt in dict.fromkeys((301, 901, 444, *heatingPartials))}
    notes, kept = None, {} if kept is None else kept
    for temperature, (T, kT) in zip(temperatures, styleKT.items()):
        grid = grids[T]
        label = heatedLabel(T)
        sigma = {}
        for reaction in list(out.reactions) + list(out.fissionComponents):
            form = reaction.crossSection.forms.get(label)
            if form is not None and reaction.ENDF_MT is not None:
                values = np.zeros_like(grid)
                values[len(grid) - len(form):] = form.ys
                sigma[reaction.ENDF_MT] = values
        for reaction in out.sums:
            form = reaction.crossSection.forms.get(label)
            if form is not None and reaction.ENDF_MT is not None and reaction.ENDF_MT not in sigma:
                values = np.zeros_like(grid)
                values[len(grid) - len(form):] = form.ys
                sigma[reaction.ENDF_MT] = values
        grid, sigma, result, steps = heatingOnGrid(
            out, grid, sigma, awr=awr, Z=Z, qm=qm, ed=ed, evaluation=work, zaTarget=1000 * Z + A, qa=qa, qbar=qbar,
            kinematic=443 in heatingPartials, workers=workers, elastic=elasticAtRest(work), temperature=temperature,
            thnmax=thnmax, kept=kept)
        if len(grid) > len(grids[T]):
            _moveTo(grid, label, out)
            grids[T] = grid
        for energy, error in steps:
            report.approximated(f"{T}: the heating or the damage has a step at {energy:.9g} eV, between two energies")
        notes = result.notes
        if "kerma" in wanted and not result.complete:
            report.lost("a fission without MF1/458, which says the heat of its fragments: no KERMA (MT301, MT901)")
        elif "kerma" in wanted:
            nonlocal_, local = result.kerma, result.kermaLocal
            if result.fissionKerma is not None:
                nonlocal_, local = nonlocal_ + result.fissionKerma, local + result.fissionKermaLocal
            responses[301][label] = m.XYs1d(xs=grid, ys=nonlocal_, label=label)
            responses[901][label] = m.XYs1d(xs=grid, ys=local, label=label)
        if "damage" in wanted:
            responses[444][label] = m.XYs1d(xs=grid, ys=result.damage, label=label)
        if heatingPartials:
            fissionKerma, fissionPhotons, fissionKinematic = {}, {}, {}
            if release is not None:
                fragments, prompt = evaluate(release.promptProductKE, grid), evaluate(release.promptGammaEnergy, grid)
                for mt in result.perReaction:
                    if mt in FISSION_MTS:
                        fissionKerma[mt], fissionPhotons[mt] = fragments, prompt
                        fissionKinematic[mt] = fragments + prompt
            partials = result.partialsOf(sigma, heatingPartials, fissionKerma=fissionKerma,
                                         fissionPhotonEnergy=fissionPhotons, fissionKinematicEnergy=fissionKinematic)
            if 901 in partials:
                partials[901] = result.kermaLocal + (0.0 if result.fissionKermaLocal is None else result.fissionKermaLocal)
            for mt, values in partials.items():
                responses[mt][label] = m.XYs1d(xs=grid, ys=values, label=label)
    names = {301: "heating", 901: "heating-local", 444: "damage-energy"}
    for mt, cs in responses.items():
        if len(cs.forms):
            out.productions.append(m.Reaction(
                id=m.ReactionId(label=names.get(mt, f"heating-response-{mt}"), ENDF_MT=mt), crossSection=cs,
                outputChannel=m.OutputChannel(Q=m.Q(value=0.0)),
                provenance=m.Hdf5Provenance(attributes={
                    "redundant": 1, "center_of_mass": 0 if 444 <= mt <= 447 else 1,
                    **({"fission_heating": FISSION_HEATING} if mt == 301 else {})})))
    for note in notes or ():
        report.warn(note)


# processSuite is the documented entry point; its body and signature are _processSuite's.
processSuite.__doc__ = _processSuite.__doc__
processSuite.__wrapped__ = _processSuite
