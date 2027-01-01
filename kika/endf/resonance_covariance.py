"""The part of the covariance of the cross sections that comes from the resonance parameters (File 32)."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Mapping, Optional, Tuple

import numpy as np

from .._constants import BOLTZMANN_CONSTANT
from ..algebra import evaluate
from ..nuclear_data.model.covariances import (
    CovarianceMatrix, CovarianceSection, DataLink, Mixed, ShortRangeSelfScalingVariance, Sum)
from ..processing.groups import cross_section_groups
from ..processing.groups.integrals import checked_weight, on_the_ends, rounding_note
from .group_averages import ends_of
from ..processing import workers as pool
from ..processing.resonances.derivative_checks import DerivativeCheckError
from ..processing.resonances.parameter_covariance import (
    PanelCheckError, group_derivatives, link_average_covariance, link_covariance, point_derivatives)

__all__ = ["CovarianceState", "CovarianceRegion", "ResonanceCovariance", "ResonanceContribution"]

#: Index above which first order is not to be trusted.
RELIABLE = 0.3
#: Checks of File 32 that say what it is about is not known, and those that say its values are wrong.
_UNKNOWN = {"correlation_index_out_of_range", "decode_error", "not_decoded"}
_WRONG = {"negative_variance", "covariance_without_variance", "asymmetric_self_block", "correlation_out_of_bounds",
          "not_positive_semidefinite"}
_RANGE = re.compile(r"^MF32-iso\d+-range(\d+)")


class CovarianceState(IntEnum):
    """What the resonance parameters say of a cross section in a group or at an energy."""

    #: There is a covariance.
    GIVEN = 0
    #: There should be one, and the evaluation does not let it be known or kika cannot compute it: never a zero.
    NOT_GIVEN = 1
    #: The covariance is all in File 33, which the resonance parameters do not add to.
    FILE_33 = 2
    #: No covariance of resonance parameters covers it.
    OUTSIDE = 3


@dataclass(frozen=True)
class CovarianceRegion:
    """One energy range with a covariance of resonance parameters, a member of ``ResonanceCovariance.regions``.

    Attributes
    ----------
    low, high : float
        Limits of the covariance, in eV.
    resolved : bool
        Whether the range is resolved.
    states : dict
        ``{MT: CovarianceState}``.
    reasons : tuple of str
        Why something is not given, or not recommended.
    notes : tuple of str
        What else a user should know.
    file33 : dict
        What File 33 states of each MT in the range: ``"nonzero"``, ``"zero"``, ``"short-range"``
        (zero but for a variance that depends on the width of the group, LB=8 or 9), ``"none"``
        or ``"unread"`` (it has a section that cannot be read).
    recommended : bool
        False if the covariance is given although the evaluation's own matrix is wrong: it is used as it is.
    derivatives : ResolvedDerivatives or UnresolvedDerivatives or None
        The derivatives with respect to the parameters, at any energy of the range; None if they are not used.
    covariance : LinkedCovariance or None
        The covariance of those parameters, on the columns of the derivatives.
    """
    low: float
    high: float
    resolved: bool
    states: Mapping[int, CovarianceState]
    reasons: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()
    file33: Mapping[int, str] = field(default_factory=dict)
    recommended: bool = True
    derivatives: Optional[object] = None
    covariance: Optional[object] = None
    _digits: Optional[int] = None


class ResonanceContribution:
    """The covariance that the resonance parameters give to cross sections, by group or by energy.

    Returned by :meth:`ResonanceCovariance.groups` and :meth:`ResonanceCovariance.at`. It is not
    the whole covariance of the cross sections: that of File 33 is to be added.

    Parameters
    ----------
    parts, states, sections, notes, temperature, edges, energies
        Set by :class:`ResonanceCovariance`; not meant to be given by hand.

    Attributes
    ----------
    edges : numpy.ndarray or None
        The groups, in eV.
    energies : numpy.ndarray or None
        The energies, in eV; one of the two is None.
    temperature : float
        In K.
    notes : tuple of str
        What a user should know of these values, besides the notes of the regions.
    """

    def __init__(self, parts, states, sections, notes, *, temperature, edges=None, energies=None):
        self._parts, self._states, self._sections, self.notes = parts, states, sections, tuple(notes)
        self.edges, self.energies, self.temperature = edges, energies, temperature

    @property
    def mts(self) -> tuple:
        """The MT numbers it knows about."""
        return tuple(sorted(self._states))

    def state(self, mt: int) -> np.ndarray:
        """What the resonance parameters say of one reaction.

        Parameters
        ----------
        mt : int
            The reaction.

        Returns
        -------
        numpy.ndarray
            A :class:`CovarianceState` per group or energy.

        Raises
        ------
        KeyError
            If the resonance parameters give no such MT.
        """
        return self._states[mt].copy()

    def covariance(self, mt: int, other: Optional[int] = None) -> np.ndarray:
        """The covariance of one reaction, or between two, in b².

        Parameters
        ----------
        mt : int
            The reaction of the rows.
        other : int, optional
            That of the columns; *mt* without it.

        Returns
        -------
        numpy.ndarray
            ``nan`` in the rows and columns whose state is not ``GIVEN``.

        Raises
        ------
        KeyError
            If the resonance parameters give no such MT.
        """
        other = mt if other is None else other
        rows, columns = self._given(mt), self._given(other)
        out = np.zeros((len(rows), len(columns)))
        for region, tables, _ in self._parts:
            if mt in tables and other in tables:
                out += region.covariance.covariance(tables[mt], None if mt == other else tables[other])
        out[~rows], out[:, ~columns] = np.nan, np.nan
        return out

    def deviation(self, mt: int) -> np.ndarray:
        """The standard deviation of one reaction.

        Parameters
        ----------
        mt : int
            The reaction.

        Returns
        -------
        numpy.ndarray
            In b, per group or energy; ``nan`` where the state is not ``GIVEN`` or the variance is negative.

        Raises
        ------
        KeyError
            If the resonance parameters give no such MT.
        """
        given, variance = self._given(mt), self._sum(mt, lambda c, a: c.variance(a))
        return np.sqrt(np.where(given & (variance >= 0), variance, np.nan))

    def relative_deviation(self, mt: int) -> np.ndarray:
        """:meth:`deviation` over the cross section of the run.

        Parameters
        ----------
        mt : int
            The reaction.

        Returns
        -------
        numpy.ndarray
            Dimensionless, per group or energy; ``nan`` also where the cross section is zero.

        Raises
        ------
        KeyError
            If the resonance parameters give no such MT.
        """
        section = abs(self.cross_section(mt))
        return self.deviation(mt) / np.where(section > 0, section, np.nan)

    def cross_section(self, mt: int) -> np.ndarray:
        """The cross section of the run, averaged over the groups or at the energies.

        Parameters
        ----------
        mt : int
            The reaction.

        Returns
        -------
        numpy.ndarray
            In b.

        Raises
        ------
        KeyError
            If the run has no such MT.
        """
        return self._sections(mt)

    def index(self, mt: int) -> np.ndarray:
        """How far each value is from first order: near zero, the covariance can be trusted.

        It weighs the uncertainty of every parameter against what it is compared with (its
        value for a width or a radius; for the energy of a resonance, its broadened width at
        an energy and its distance to the limits in a group).

        Parameters
        ----------
        mt : int
            The reaction.

        Returns
        -------
        numpy.ndarray
            Per group or energy, zero or more; ``nan`` where the state is not ``GIVEN``.

        Raises
        ------
        KeyError
            If the resonance parameters give no such MT.
        """
        given = self._given(mt)
        return np.where(given, combined_index(self._parts, mt, len(given)), np.nan)

    def reliable(self, mt: int) -> np.ndarray:
        """Whether :meth:`index` is at most 0.3, where first order is a fair approximation. It is no guarantee.

        Parameters
        ----------
        mt : int
            The reaction.

        Returns
        -------
        numpy.ndarray
            Of bool, per group or energy; False where the state is not ``GIVEN``.

        Raises
        ------
        KeyError
            If the resonance parameters give no such MT.
        """
        return np.nan_to_num(self.index(mt), nan=np.inf) <= RELIABLE

    def _given(self, mt):
        return self._states[mt] == CovarianceState.GIVEN

    def _sum(self, mt, value):
        out = np.zeros(len(self._states[mt]))
        for region, tables, _ in self._parts:
            if mt in tables:
                out += value(region.covariance, tables[mt])
        return out


def combined_index(parts, mt, size):
    """The index of a reaction over several ranges ``(region, tables, index)``, each by its share of the variance."""
    square, total = np.zeros((2, size))
    for region, tables, index in parts:
        if mt in tables:
            share = region.covariance.shares(tables[mt])
            square, total = square + share * index(region.covariance, tables[mt]) ** 2, total + share
    return np.sqrt(np.divide(square, total, out=np.zeros(size), where=total > 0))


class ResonanceCovariance:
    """What the covariance of the resonance parameters of an evaluation (File 32) gives to its cross sections.

    Returned by :meth:`~kika.endf.EndfProcessing.resonance_covariance`. In the resolved range
    the whole covariance of a cross section is this plus File 33, and here File 33 is only
    looked at, not added: nothing here is a total.

    Parameters
    ----------
    run, regions, context, record, workers
        Set by :meth:`~kika.endf.EndfProcessing.resonance_covariance`; not meant to be given by hand.

    Attributes
    ----------
    regions : tuple of CovarianceRegion
        The ranges with a covariance of resonance parameters, those not given included.
    """

    def __init__(self, run, regions, context, record, workers):
        self.regions = tuple(regions)
        self._run, self._record = run, record
        self._workers = pool.resolve(workers, pool.pool_default())
        self._awr = context.atomic_weight_ratio if context is not None else None

    @property
    def complete(self) -> bool:
        """Whether every range and reaction that should have a covariance has one."""
        return not any(s == CovarianceState.NOT_GIVEN for r in self.regions for s in r.states.values())

    @property
    def mts(self) -> tuple:
        """The MT numbers it knows about."""
        return tuple(sorted({mt for r in self.regions for mt in r.states}))

    def groups(self, structure, weight, temperature: float = None) -> ResonanceContribution:
        """The covariance of the averages over a group structure.

        Parameters
        ----------
        structure : str or array_like
            As in :meth:`~kika.endf.EndfProcessing.group_averages`.
        weight : ~kika.processing.groups.Weight
            The flux.
        temperature : float, optional
            In K, as in :meth:`~kika.endf.EndfProcessing.group_averages`.

        Returns
        -------
        ResonanceContribution
            In a group that the range of File 32 cuts, the covariance that the part inside gives
            to the average over the whole group.

        Raises
        ------
        KeyError
            If *temperature* was not broadened in the run.
        ValueError
            If the structure is unknown or does not increase, or the run has several
            temperatures and none is given.
        TypeError
            If *weight* is not a Weight.
        ProcessingOutputError
            If the derivatives do not pass their checks (``covariance-failed``).
        """
        return self._over_groups(structure, weight, temperature)[0]

    def _over_groups(self, structure, weight, temperature, beside=()):
        """:meth:`groups`, and by region the derivatives with the flux times each table of *beside*."""
        checked_weight(weight)
        temperature = self._run._temperature(temperature)
        sections = self._run.cross_sections(temperature)
        edges, rounded = on_the_ends(structure, ends_of(sections))

        def average(mt):
            return cross_section_groups(*sections[mt], edges, weight).average

        others = {}

        def tables(region, common):
            found = group_derivatives(region.derivatives, region.covariance, edges=edges, weight=weight, beside=beside, **common)
            others[id(region)] = found.beside
            return found.averages
        cut = sum(bool(np.any((edges[:-1] < e) & (edges[1:] > e))) for r in self.regions if r.resolved for e in (r.low, r.high))
        notes = [f"{cut} group{'s are' if cut > 1 else ' is'} cut by the limits of File 32: only the part inside counts"] if cut else []
        notes += filter(None, [rounding_note(rounded)])
        return self._found(tables, lambda c, a: c.index_over(a, edges), average, notes, f"{len(edges) - 1} groups",
                           low=edges[:-1], high=edges[1:], temperature=temperature, edges=edges), others

    def at(self, energies, temperature: float = None) -> ResonanceContribution:
        """The covariance of the cross sections at some energies.

        Parameters
        ----------
        energies : array_like
            In eV, positive.
        temperature : float, optional
            In K, as in :meth:`groups`.

        Returns
        -------
        ResonanceContribution

        Raises
        ------
        KeyError
            If *temperature* was not broadened in the run.
        ValueError
            If an energy is not positive, or the run has several temperatures and none is given.
        ProcessingOutputError
            If the derivatives do not pass their checks (``covariance-failed``).
        """
        energies = np.atleast_1d(np.asarray(energies, dtype=float))
        if energies.ndim != 1 or not np.all(np.isfinite(energies) & (energies > 0)):
            raise ValueError("the energies are a one-dimensional array of positive numbers, in eV")
        temperature = self._run._temperature(temperature)
        sections = self._run.cross_sections(temperature)
        thermal = 1e6 * BOLTZMANN_CONSTANT * temperature / self._awr if self._awr else 0.

        def tables(region, common):
            return point_derivatives(region.derivatives, region.covariance, energies=energies, **common)[0]
        return self._found(tables, lambda c, a: c.index_at(a, energies, thermal), lambda mt: evaluate(*sections[mt], 2, energies),
                           [], f"{len(energies)} energies", low=energies, high=energies, temperature=temperature, energies=energies)

    def _found(self, tables, index, sections, notes, asked, *, low, high, temperature, **where):
        start, parts, asked = time.perf_counter(), [], f"{asked} at {temperature:g} K"
        cold = self._run.cross_sections(0)
        for number, region in enumerate(self.regions):
            given = [mt for mt, state in region.states.items() if state == CovarianceState.GIVEN]
            if not given:
                continue
            grid = np.unique(np.concatenate([cold[mt][0] for mt in given]))
            common = dict(grid=grid, temperature=temperature, atomic_weight_ratio=self._awr,
                          window=(region.low, region.high), workers=self._workers)
            try:
                found = tables(region, common)
            except (DerivativeCheckError, PanelCheckError, FloatingPointError) as error:
                from .process import ProcessingOutputError
                self._record.status, self._record.category = "rejected", "covariance-failed"
                self._record.summary = str(error)
                raise ProcessingOutputError("covariance-failed", str(error)) from error
            self._record.details["regions"][number]["check"] = _check_details(region.derivatives.check)
            found = {mt: found[mt] for mt in given}
            parts.append((region, found, index))
            notes = [*notes, *_measured(region, found, asked)]
        out = ResonanceContribution(parts, self._states(low, high), sections, [*notes, *map(_other_part, self._beside())],
                                     temperature=temperature, **where)
        self._record.seconds += time.perf_counter() - start
        self._record.details["requests"].append(_request(out, asked, notes))
        return out

    def _beside(self):
        """The ranges where what is given is not the whole covariance, with the MT numbers."""
        for r in self.regions:
            mts = [mt for mt, s in r.states.items() if s == CovarianceState.GIVEN and r.file33.get(mt) in ("nonzero", "short-range")]
            if mts:
                yield r, mts

    def _states(self, low, high):
        """By MT, the state of every interval (or energy, where both arrays are the same)."""
        out = {mt: np.full(len(low), CovarianceState.OUTSIDE, dtype=np.int8) for mt in self.mts}
        # What is not given hides the rest, and what is given hides what is elsewhere.
        for wanted in (CovarianceState.FILE_33, CovarianceState.GIVEN, CovarianceState.NOT_GIVEN):
            for region in self.regions:
                inside = np.where(low < high, (low < region.high) & (high > region.low), (low >= region.low) & (low < region.high))
                for mt, state in region.states.items():
                    if state == wanted:
                        out[mt][inside] = state
        return out


def _other_part(found):
    region, mts = found
    return (f"{region.low:.6g} to {region.high:.6g} eV: File 33 has a covariance of {', '.join(f'MT{mt}' for mt in mts)} too; "
            f"it is not in these values")


def _measured(region, tables, asked):
    """The notes on a region that need the derivatives: the radii taken as independent and the digits of the correlations."""
    linked, where, notes = region.covariance, f"{region.low:.6g} to {region.high:.6g} eV", []
    if linked.radii:
        ratio = 0.
        for a in tables.values():
            alone, together = linked.variance(a), linked.variance_together(a)
            good = (alone > 0) & (together > 0)
            ratio = max(ratio, float(np.max(abs(np.sqrt(together[good] / alone[good]) - 1), initial=0)))
        notes.append(f"{where}, {asked}: with the scattering radii of every orbital momentum moving together, a standard deviation "
                     f"would change by up to {100 * ratio:.2g} %")
    if region._digits:
        estimate, bound = 0., 0.
        for a in tables.values():
            first, second = linked.rounding(a, region._digits)
            estimate = max(estimate, float(np.max(first, where=np.isfinite(first), initial=0)))
            bound = max(bound, float(np.max(second, where=np.isfinite(second), initial=0)))
        notes.append(f"{where}, {asked}: the correlations are stored with {region._digits} digits, which hides up to "
                     f"{100 * estimate:.2g} % of a variance if their errors are independent (an assumption), and at most {100 * bound:.2g} %")
    return notes


def _request(found, asked, notes):
    """What the report of the run says of one request."""
    rows = {}
    for mt in found.mts:
        state, index = found.state(mt), found.index(mt)
        given = state == CovarianceState.GIVEN
        rows[mt] = dict(given=int(given.sum()), not_given=int(np.sum(state == CovarianceState.NOT_GIVEN)),
                        file_33=int(np.sum(state == CovarianceState.FILE_33)),
                        not_reliable=int(np.sum(index[given] > RELIABLE)),
                        negative=int(np.sum(np.isnan(found.deviation(mt)[given]))))
    return dict(asked=asked, reactions=rows, notes=list(notes))


def _check_details(check):
    """What the report of the run says of the checks of the derivatives of one range."""
    return dict(energies=check.energies, largest=max(check.probes.values(), default=None), repeated=dict(check.repeated),
                unseen=check.unseen, unseen_effect=check.unseen_effect, unprobed=list(check.unprobed))


def stage_details(regions):
    """The regions as the ``covariance`` stage of the run states them: plain types."""
    return [dict(low_eV=r.low, high_eV=r.high, resolved=r.resolved, states={mt: s.name for mt, s in r.states.items()},
                 reasons=list(r.reasons), notes=list(r.notes), file33=dict(r.file33), recommended=r.recommended) for r in regions]


def build_regions(resonances, context, ranges, sections, mts):
    """The :class:`CovarianceRegion` of every range, from what the evaluation states.

    ``ranges`` and ``sections`` come from :func:`ranges_of_tape`; ``sections`` are the
    covariance sections of the model and ``mts`` the MT numbers of the run.
    """
    return [_region(resonances, context, r, sections, mts) for r in ranges]


def _region(resonances, context, entry, sections, mts):
    low, high, resolved = entry["low"], entry["high"], entry["resolved"]
    common = dict(low=low, high=high, resolved=resolved)
    unknown = tuple(text for check, _, text in entry["findings"] if check in _UNKNOWN)
    wrong = tuple(text for check, level, text in entry["findings"] if check in _WRONG and level == "defect")
    notes = tuple(text for check, level, text in entry["findings"]
                  if check not in _UNKNOWN and text not in wrong and level != "note")
    file33 = {mt: _stated(sections, mt, low, high) for mt in (1, 2, 18, 102) if mt in mts}
    if resolved:
        if unknown or not entry["covariances"]:
            return CovarianceRegion(states=dict.fromkeys(file33, CovarianceState.NOT_GIVEN), file33=file33, notes=(*wrong, *notes),
                                    reasons=unknown or ("File 32 has nothing that can be read",), **common)
        return _resolved(resonances, context, entry, common, file33, wrong, notes, sections, mts)
    parameters = resonances.unresolved.tabulatedWidths if resonances.unresolved is not None else None
    states = {mt: CovarianceState.FILE_33 if stated == "nonzero" else CovarianceState.NOT_GIVEN for mt, stated in file33.items()}
    missing = [mt for mt, state in states.items() if state == CovarianceState.NOT_GIVEN]
    if missing and "unread" not in file33.values() and entry["covariances"] and not unknown and parameters is not None \
            and not parameters.selfShieldingOnly:
        return _unresolved(resonances, context, entry, common, file33, states, wrong, notes)
    if entry["covariances"] and not unknown and any(file33[mt] not in ("none", "unread") for mt in missing):
        # Where the average parameters have no uncertainty for it either, the zero of File 33 is what the evaluation says.
        silent = _without_uncertainty(resonances, context, entry)
        states.update({mt: CovarianceState.FILE_33 for mt in missing if file33[mt] not in ("none", "unread") and mt in silent})
        missing = [mt for mt in missing if states[mt] == CovarianceState.NOT_GIVEN]
    said = {"zero": "states a covariance of zero", "short-range": "states nothing but a short-range variance",
            "none": "has no covariance of it", "unread": "has a section of it that cannot be read"}
    source = "File 3" if parameters is None or parameters.selfShieldingOnly else "the average parameters"
    reasons = [f"MT{mt}: the cross section is that of {source} and File 33 {said[file33[mt]]}" for mt in missing]
    return CovarianceRegion(states=states, file33=file33, reasons=tuple(reasons), notes=(*unknown, *wrong, *notes), **common)


def _resolved(resonances, context, entry, common, file33, wrong, notes, sections, mts):
    from ..processing.resonances import UnsupportedResonanceError, prepare_resolved_derivatives
    from ..processing.resonances.parameter_matching import UnmatchedResonanceError
    middle = .5 * (common["low"] + common["high"])
    number = next((i for i, r in enumerate(resonances.resolved) if r.domainMin <= middle <= r.domainMax), None)
    lost = lambda text: CovarianceRegion(states=dict.fromkeys(file33, CovarianceState.NOT_GIVEN), file33=file33, reasons=(text,),
                                         notes=(*wrong, *notes), **common)
    if number is None:
        return lost("File 2 has no resolved range where File 32 has one")
    try:
        derivatives = prepare_resolved_derivatives(resonances, context, region=number)
        linked = link_covariance(derivatives, entry["covariances"])
    except (UnsupportedResonanceError, UnmatchedResonanceError) as error:
        return lost(str(error))
    states = dict.fromkeys((mt for mt in derivatives.reactions if mt in mts), CovarianceState.GIVEN)
    notes, reasons = list(notes), list(wrong)
    if not linked.radii_known:
        states[1] = states[2] = CovarianceState.NOT_GIVEN
        reasons.append("MT1 and MT2: File 32 does not settle the uncertainty of the scattering radius of every orbital momentum")
    elif linked.radii:
        notes.append("the scattering radius has an uncertainty by orbital momentum and File 32 gives no correlations: "
                     "they are taken as independent")
    for energy, parameter, deviation in linked.left_out:
        notes.append(f"{parameter.name} of the resonance at {energy:.6g} eV is zero, where no derivative exists: its variance "
                     f"({deviation ** 2:.3g} eV^2) is left out{_effect(resonances, context, number, energy, parameter, deviation)}")
    file33 = {mt: file33[mt] if mt in file33 else _stated(sections, mt, common["low"], common["high"]) for mt in states}
    return CovarianceRegion(states=states, file33=file33, reasons=tuple(reasons), notes=tuple(notes), recommended=not wrong,
                            derivatives=derivatives, covariance=linked, _digits=entry["digits"], **common)


def _effect(resonances, context, number, energy, parameter, step):
    """How far a width moved from zero by *step* takes the cross section that sees it at its resonance, in words."""
    from ..processing.resonances import prepare_resonances
    from ..processing.resonances.derivative_checks import _moved, evaluate_region
    region = resonances.resolved[number]
    if not step or not region.domainMin < energy < region.domainMax:
        return ""
    values = []
    for stated in (resonances, _moved(resonances, number, {parameter: step})):
        prepared = next(r for r in prepare_resonances(stated, context).regions
                        if r.low == region.domainMin and r.approximation != "Unresolved")
        values.append({mt: v[0] for mt, v in evaluate_region(np.array([energy]), prepared, context, native=True).items()})
    before, after = values
    mt = max(before, key=lambda m: abs(after[m] - before[m]) if m != 1 else -1.)
    return f"; moving it by one deviation ({step:.3g} eV) takes MT{mt} there from {before[mt]:.4g} to {after[mt]:.4g} b"


def _without_uncertainty(resonances, context, entry):
    """The MT numbers to which the average parameters, or their covariance, give nothing."""
    from ..processing.resonances import UnsupportedResonanceError, prepare_unresolved_derivatives
    try:
        derivatives = prepare_unresolved_derivatives(resonances, context)
    except UnsupportedResonanceError:
        return set()
    low, high = max(entry["low"], derivatives.low), min(entry["high"], derivatives.high)
    tables = derivatives.evaluate(np.geomspace(low, high, 9)[1:-1])
    try:
        variance = link_average_covariance(derivatives, entry["covariances"][0]).variance
    except ValueError:
        # Not placed on the parameters: only a reaction that none of them moves is known to have nothing.
        variance = np.abs
    return {mt for mt, a in tables.items() if not variance(a).any()}


def _unresolved(resonances, context, entry, common, file33, states, wrong, notes):
    from ..processing.resonances import prepare_unresolved_derivatives
    derivatives = prepare_unresolved_derivatives(resonances, context)
    try:
        linked = link_average_covariance(derivatives, entry["covariances"][0])
    except ValueError as error:
        return CovarianceRegion(states=states, file33=file33, reasons=(str(error),), notes=(*wrong, *notes), **common)
    states = {mt: CovarianceState.GIVEN if s == CovarianceState.NOT_GIVEN else s for mt, s in states.items()}
    notes = (*notes, "File 33 gives no covariance here and the cross sections are those of the average parameters: "
                     "their covariance is used")
    return CovarianceRegion(states=states, file33=file33, reasons=wrong, notes=notes, recommended=not wrong,
                            derivatives=derivatives, covariance=linked, **common)


def _stated(sections, mt, low, high):
    """What File 33 states of the variance of a cross section between two energies."""
    forms = {}
    for section in sections:
        if not section.isCrossTerm and section.rowData is not None:
            forms.setdefault(str(section.rowData.ENDF_MFMT).replace(",", "/"), []).append(section.form)
    if f"33/{mt}" not in forms:
        return "none"
    found = set().union(*(_kinds(form, low, high, forms) for form in forms[f"33/{mt}"]))
    return next((kind for kind in ("unread", "nonzero", "short-range") if kind in found), "zero")


def _kinds(form, low, high, forms):
    """Which kinds of variance a form of a section states between two energies."""
    if low >= high:
        return set()
    if form is None:
        return {"unread"}
    if isinstance(form, Mixed):
        return set().union(*(_kinds(part, low, high, forms) for part in form.components))
    if isinstance(form, Sum):
        low = max(low, form.domainMin) if form.domainMin is not None else low
        high = min(high, form.domainMax) if form.domainMax is not None else high
        return set().union(*(_kinds(part, low, high, forms) for s in form for part in forms.get(str(s.ENDF_MFMT).replace(",", "/"), ())))
    if isinstance(form, ShortRangeSelfScalingVariance):
        return {"short-range"} if _kinds(form.matrix, low, high, forms) else set()
    if not isinstance(form, CovarianceMatrix) or form.rowGrid is None:
        return {"nonzero"}
    inside = (form.rowGrid[:-1] < high) & (form.rowGrid[1:] > low)
    return {"nonzero"} if np.any(np.diag(form.matrix)[inside]) else set()


def ranges_of_tape(tape):
    """``(ranges, covariance sections)`` of a parsed tape with MF1, 2, 32 and 33: every range of File 32, read or not."""
    from .checks.covariances import check_covariances
    from .model_adapter.covariances import decodeCovarianceSuite
    unread = {f"MF{mf}/MT{mt}": why for mf in (2, 32) if mf in tape.mf for mt, why in tape.mf[mf].parse_errors.items()}
    if unread:
        raise ValueError("; ".join(f"{section} cannot be read ({why})" for section, why in unread.items()))
    if 32 not in tape.mf or 151 not in tape.mf[32].mt:
        return [], []
    isotopes = tape.mf[32].mt[151].isotopes
    if len(isotopes) != 1 or len(isotopes[0].energy_ranges) != isotopes[0].control.n1:
        raise ValueError("File 32 has several isotopes, or fewer ranges than it says")
    suite = decodeCovarianceSuite(tape, checks=False, target="")[0]
    findings = check_covariances(tape, mf=(32,)).findings
    ranges = []
    for k, r in enumerate(isotopes[0].energy_ranges):
        correlations = getattr(r.body, "correlations", None)
        ranges.append(dict(
            low=float(r.el), high=float(r.eh), resolved=int(r.lru) == 1,
            digits=int(correlations.ndigit or 2) if correlations is not None else None,
            covariances=[c for c in suite.parameterCovariances if int(_RANGE.match(c.label).group(1)) == k],
            findings=[(f.check, f.level, f.summary) for f in findings if f.location.range_index in (None, k)]))
    # Without a form: a section that cannot be read is not an absent one.
    lost = [CovarianceSection(f"MT{mt}", rowData=DataLink(href="", ENDF_MFMT=f"33/{mt}")) for mt in tape.mf[33].parse_errors] if 33 in tape.mf else []
    return ranges, [*suite.covarianceSections, *lost]


def tape_of_suite(suite):
    """Files 2, 32 and 33 of an evaluation of the model, as its ENDF-6 tape states them: one reader for both formats."""
    from .classes.endf import ENDF
    from .classes.mf import MF
    from .writers.assemble import encodeTapeSections
    stated = suite.covarianceSuite
    if stated is None or not stated.parameterCovariances:
        return ENDF()
    sections, report, mat = encodeTapeSections(suite, files=((1, 451), 2, 32, 33))
    if not any(mf == 32 for mf, _, _ in sections):
        raise ValueError("; ".join(m for m in report.losses if "MF32" in m) or "its parameter covariances cannot be written as File 32")
    tape = ENDF(mat=mat)
    for mf, _, section in sections:
        tape.files.setdefault(mf, MF(number=mf)).add_section(section)
    return tape
