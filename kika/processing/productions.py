"""The forms a radionuclide production (ENDF MF8-10) takes at a processed label.

A production shares its MT with the reaction that makes it -- MT102's isomer is
MT102 -- so it is not a cross section of the material, and the resonance
reconstruction and Doppler broadening, which project reactions by MT, leave it
out (:func:`kika.processing.resonances.suite._entries`). This module gives it
the new label instead, after the reactions have theirs:

* a ``reference`` (MF9, and MF8 ``LMF=3``) becomes a reference to its
  reaction's form at the new label. The reaction is what was reconstructed or
  broadened, and the production follows it: that is what the reference is for,
  and it is how the resonance contribution reaches an isomer made by capture.
* a table (MF10) is its own curve, to which MF2 adds nothing. RECONR processes
  MF10 by linearising it (``reconr.f90``: "process mf3, mf10, mf12, mf13 and
  mf23 only") and BROADR leaves it as it is, so the reconstruction re-expresses
  it lin-lin as it tabulates File 3 (half its relative tolerance, five times
  tighter below 0.4999 eV) and Doppler broadening copies it.

:func:`heated_productions` gives the cross section of each production at a
temperature, which is what a table of them needs.
"""
from __future__ import annotations

from copy import deepcopy
from typing import List, Mapping, Optional, Tuple

import numpy as np

__all__ = ["heated_productions", "heated_table", "largest_change", "production_forms", "publish_production_forms"]

#: eV: where an incident-neutron table starts; below its own first energy a production is zero down to here.
LOWEST_ENERGY = 1.0e-5


def _linlin(form, label: str, tolerance: float):
    """*form* read lin-lin to half *tolerance* with the thermal rule: copied when it already is, refined when not."""
    from kika.algebra import LINLIN, interval_laws, split_at_discontinuities, to_linlin
    from kika.nuclear_data.model import Interpolation, Regions1d, XYs1d, crossSectionAxes

    from .tolerances import thermalFactor

    regions = form.function1ds if isinstance(form, Regions1d) else [form]
    if all(r.interpolation == Interpolation.linlin for r in regions):
        out = deepcopy(form)
    else:
        whole = form if isinstance(form, Regions1d) else Regions1d(function1ds=[form])
        x, y, pairs = whole.toEndfRegions()
        lx, ly = to_linlin(x, y, interval_laws(len(x), pairs), tol=0.5 * tolerance, scale=thermalFactor)
        pieces = split_at_discontinuities(np.asarray(lx, float), np.asarray(ly, float),
                                          np.full(max(len(lx) - 1, 0), LINLIN))
        curves = [XYs1d(xs=px, ys=py) for px, py, _ in pieces]
        if len(curves) == 1:
            out = curves[0]
            out.axes = crossSectionAxes()
        else:
            out = Regions1d(function1ds=curves, axes=crossSectionAxes())
    out.label = label
    return out


def production_forms(suite, source_label: str, label: str, new_forms: Mapping,
                     *, linearise_to: Optional[float] = None) -> List[Tuple[object, object]]:
    """``[(production, form at label)]`` for every radionuclide production of *suite*.

    *new_forms* maps the reconstruction's or broadening's ``ReactionKey`` to the
    form it made, which is what a reference now points at. *linearise_to* is the
    processing's relative tolerance; a non-lin-lin MF10 table is re-expressed
    lin-lin to half of it, five times tighter below 0.4999 eV, as the
    reconstruction tabulates File 3. ``None`` copies it. Raises, naming the production, before anything is published.
    """
    from kika.nuclear_data.model import isRadionuclideProduction
    from kika.nuclear_data.model.cross_section_forms import Reference, crossSectionFormTag

    from .resonances.suite import _entries, _path, _target

    entries = _entries(suite)
    out = []
    for production in suite.productions:
        if not isRadionuclideProduction(production):
            continue
        if label in production.crossSection:
            raise ValueError(f"{production.label} already has a {label!r} form")
        source = production.crossSection.get(source_label)
        if source is None:
            raise ValueError(f"{production.label} has no {source_label!r} form to process")
        if isinstance(source, Reference):
            base = f"/reactionSuite/productions/production[@label='{production.label}']/crossSection"
            host, _ = _target(source.href, base + f"/reference[@label='{source_label}']",
                              entries, source_label)
            made = new_forms.get(host)
            if made is None:
                raise ValueError(f"{production.label} refers to {host.label}, which has no "
                                 f"{label!r} form")
            form = Reference(href=f"{_path(host)}/{crossSectionFormTag(made)}[@label='{label}']",
                             label=label)
        elif linearise_to is not None:
            form = _linlin(source, label, linearise_to)
        else:
            form = deepcopy(source)
            form.label = label
        out.append((production, form))
    return out


def publish_production_forms(pending) -> None:
    """Set each ``(production, form)`` of :func:`production_forms`. Cannot fail."""
    for production, form in pending:
        production.crossSection[form.label] = form


def heated_productions(suite, temperature: float, cross_sections: Mapping, *, thnmax: Optional[float] = None,
                       thinning: Optional[float] = 1.0e-3) -> List[object]:
    """The cross section of every production of *suite* at *temperature*, in the order of ``suite.productions``.

    A production is broadened as the cross section it is: a yield times the
    cross section of its reaction is multiplied at 0 K, and the product is broadened. ``y(E) sigma(E, T)`` is not the rate
    where both change within a Doppler width.

    Parameters
    ----------
    suite : ReactionSuite
        The evaluation, its reactions with their ``recon`` forms.
    temperature : float
        Kelvin; at 0 nothing is broadened.
    cross_sections : mapping of int to tuple of numpy.ndarray
        ``{MT: (E, sigma)}`` of the reactions at *temperature*, eV and b.
    thnmax : float, optional
        Energy in eV above which nothing is broadened. ``None`` is no limit.
    thinning : float, optional
        Relative tolerance of each table, five times tighter below 0.4999 eV and
        shared among the stages as for a reaction (:mod:`kika.processing.tolerances`).
        ``None`` keeps every point.

    Returns
    -------
    list
        For each production ``(E, sigma)``, or a string that says why it has none.

    Raises
    ------
    DopplerInputError, UnsupportedDopplerError, DopplerConvergenceError
        As :func:`kika.processing.doppler.broaden_curve`, and
        ``DopplerConvergenceError`` when a thinned table drifts from its broadened form.
    """
    from kika._constants import RECON_LABEL
    from kika.algebra import to_linlin

    from .doppler.suite import _mass
    from .tolerances import DOPPLER_SHARE, SOURCE_SHARE, THERMAL_FACTOR, thermalFactor

    tolerance = 1.0e-3 if thinning is None else float(thinning)
    ceiling = np.inf if thnmax is None else float(thnmax)
    context = _mass(suite, None)
    out = []
    for production in suite.productions:
        stated = production_yield(suite, production)
        if isinstance(stated, str):
            out.append(stated)
            continue
        if stated is None:
            table = to_linlin(*tabulated(next(iter(production.crossSection.forms.values()))),
                              SOURCE_SHARE * tolerance, scale=thermalFactor)
        else:
            mt, hot = production.ENDF_MT, cross_sections.get(production.ENDF_MT)
            cold = next((r.crossSection[RECON_LABEL] for name in ("reactions", "sums", "fissionComponents")
                         for r in getattr(suite, name) if r.ENDF_MT == mt and RECON_LABEL in r.crossSection), None)
            if hot is None or cold is None:
                out.append(f"MT {mt} has no processed cross section")
                continue
            sigma = tabulated(cold)
            if constant_over(stated, sigma[0]):
                out.append((np.asarray(hot[0], float), stated[1][0] * np.asarray(hot[1], float)))
                continue
            table = times_yield(sigma, stated, DOPPLER_SHARE * tolerance / THERMAL_FACTOR)
        out.append(_broadened(*table, context, 0.0, float(temperature), ceiling, thinning, production.label)
                   if temperature else tuple(table))
    return out


def heated_table(table, *, awr: float, source: float, temperature: float, name: str = "table",
                 tolerance: float = 1.0e-3):
    """One cross section stated at a temperature, broadened to a higher one on its own.

    Free-gas broadening composes: from *source* to *temperature* it is the kernel of
    their difference.

    Parameters
    ----------
    table : tuple of numpy.ndarray
        ``(x, y, laws)``: energies in eV, cross section in b, one interpolation law
        per interval.
    awr : float
        Mass of the target in neutron masses.
    source, temperature : float
        Kelvin: what the table is stated at, and a higher one.
    name : str
        Names the table in an error.
    tolerance : float
        Relative tolerance of the result, five times tighter below 0.4999 eV and
        shared among the stages (:mod:`kika.processing.tolerances`).

    Returns
    -------
    tuple of numpy.ndarray
        ``(E, sigma)``, lin-lin, from the first energy of the table to its last.

    Raises
    ------
    DopplerInputError, DopplerConvergenceError
        As :func:`kika.processing.doppler.broaden_curve`, and
        ``DopplerConvergenceError`` when the thinned table drifts from its broadened form.
    """
    from kika.algebra import to_linlin

    from .doppler.core import DopplerContext
    from .tolerances import SOURCE_SHARE, thermalFactor

    x, y = to_linlin(*table, SOURCE_SHARE * tolerance, scale=thermalFactor)
    return _broadened(x, y, DopplerContext(awr), source, temperature, np.inf, tolerance, name)


def largest_change(table, other) -> float:
    """The largest relative difference of *other* from *table*, ``(E, sigma)`` lin-lin in eV and b,
    taking cross sections under 1e-8 b as that."""
    from kika.algebra import read_pair

    _, (own, its) = read_pair(table, other)
    return float(np.max(np.abs(its - own) / np.maximum(np.abs(own), 1.0e-8)))


def tabulated(form):
    """``(x, y, laws)`` of a tabulated form or a constant, one law per interval; of an energy given
    more than twice (IRDFF-II's seven digits at 60 MeV), its first and last values."""
    from kika.algebra import interval_laws, one_sided_limits
    from kika.nuclear_data.model.functions.simple import Constant1d

    if isinstance(form, Constant1d):
        return (np.array([form.domainMin, form.domainMax], float), np.full(2, float(form.constant)), np.array([2]))
    x, y, regions = form.toEndfRegions()
    return one_sided_limits(x, y, interval_laws(len(x), regions))


def production_yield(suite, production):
    """The yield table of a production (MF9, or the MF6 product that MF8 LMF=6 names), ``None`` when
    its cross section is stated (MF10), or a string that says why it has neither."""
    from kika.nuclear_data.model.cross_section_forms import Reference

    products = [p for p in production.outputChannel.products if p.pid != "photon"]
    if len(products) != 1:
        return "no single product"
    form = next(iter(production.crossSection.forms.values()), None)
    if form is None:
        return "no cross section"
    if not isinstance(form, Reference):
        return None
    if products[0].multiplicity is None:
        return "no yield"
    multiplicity = products[0].multiplicity.form
    if isinstance(multiplicity, Reference):
        multiplicity = suite._referredMultiplicity(multiplicity).form
    try:
        return tabulated(multiplicity)
    except AttributeError:
        return f"its yield is a {type(multiplicity).__name__}, not a table"


def constant_over(table, energies) -> bool:
    """Whether a yield has one value over the whole range of *energies*."""
    x, y, _ = table
    return bool(x[0] <= energies[0] and x[-1] >= energies[-1] and np.all(y == y[0]))


def times_yield(sigma, table, tolerance: float):
    """The product over the whole range of the cross section, lin-lin; a yield is zero outside its own table."""
    from kika.algebra import LINLIN, multiply

    from .heated_tables import HEATED_FLOOR

    x, y, laws = table
    lo, hi = float(sigma[0][0]), float(sigma[0][-1])
    if x[0] > lo:
        x, y, laws = np.r_[lo, x[0], x], np.r_[0.0, 0.0, y], np.r_[LINLIN, LINLIN, laws]
    if x[-1] < hi:
        x, y, laws = np.r_[x, x[-1], hi], np.r_[y, 0.0, 0.0], np.r_[laws, LINLIN, LINLIN]
    return multiply(sigma, (x, y, laws), tol=tolerance, floor=HEATED_FLOOR)


def _broadened(x, y, context, source, temperature, ceiling, thinning, name):
    """One lin-lin table broadened up to *ceiling*, as given above it, and thinned and checked as a reaction's."""
    from .doppler import SupportPolicy, broaden_curve, prepare_curve
    from .heated_tables import (_strictly, _thin, _thinningCheck, dopplerOptions, dopplerSource, heatedTolerances,
                                pointwise)
    from .tolerances import DOPPLER_SHARE

    hi = min(ceiling, float(x[-1]))
    if hi <= x[0] or not np.any(y):
        return _strictly(x, y)
    curve = prepare_curve(dopplerSource(x, y, min(LOWEST_ENERGY, float(x[0])), float(x[-1])),
                          context=context, source_temperature=source,
                          support=SupportPolicy("two_point", "constant"), negative_policy="preserve_signed")
    form = broaden_curve(curve, temperature=temperature, options=dopplerOptions(thinning),
                         output_domain=(float(x[0]), hi)).form
    e, sigma = _strictly(*pointwise(form))
    if hi < x[-1]:
        above, cold = _strictly(x, y)
        e, sigma = np.r_[e, above[above > hi]], np.r_[sigma, cold[above > hi]]
    if thinning is None:
        return e, sigma
    # The product took a share of its own.
    e, rows = _thin(e, {0: (sigma, 0)}, heatedTolerances(thinning)[1] - DOPPLER_SHARE * thinning)
    _thinningCheck({name: form}, {name: (e, rows[0][0])}, hi, thinning, temperature)
    return e, rows[0][0]
