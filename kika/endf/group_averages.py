"""The group averages of a processed evaluation: which products every reaction has, and what each one states."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..algebra import LINLIN, RefinementError, sample_on_union, to_linlin
from ..hdf5 import processing as _stated
from ..hdf5.restated import listByEnergy
from ..nuclear_data import model as m
from ..nuclear_data.model.endf_conversion import reactionQI
from ..nuclear_data.model.functions.integration import tabulateFunction1d
from ..processing.groups import GroupIntegrals, ReactionRate, Weight, checked_structure, factor_groups
from ..processing.groups.integrals import checked_weight
from ..processing.groups.angular import LegendreIntegrals, TwoBody, legendre_groups
from ..processing.groups.spectra import Emission, SpectrumIntegrals, spectrum_groups
from ..processing.tabulation import TabulationOptions
from ..processing.tabulation.distribution import LIGHT_PARTICLE_AWP, isLevelMT
from .group_laws import Emitted, cosines, energy_laws
from .model_adapter.photon_lines import mergedLineSpectra, mf6Products

__all__ = ["GroupAverages"]

_NU = {"total": 452, "delayed": 455, "prompt": 456}
#: Width of the group that stands for one energy, over the energy.
SLIVER = 1.0e-9


def ends_of(sections):
    """The first and the last energy of some cross sections, ``{MT: (energies, values)}``; None without any."""
    grids = [t[0] for t in sections.values() if len(t[0])]
    return (float(min(x[0] for x in grids)), float(max(x[-1] for x in grids))) if grids else None


class GroupAverages:
    """The averages over a group structure of what one evaluation states, at one temperature.

    Every quantity is integrated and checked when it is asked for, and none is kept.

    Parameters
    ----------
    evaluation : ReactionSuite
        The evaluation, with its distributions.
    cross_sections : mapping
        ``{MT: (energies, values)}``, in eV and b, linear between points: those of the
        temperature, and any other quantity to average as one (MT301, MT444).
    edges : array_like
        The group structure, in eV, increasing.
    weight : Weight
        The flux.

    Attributes
    ----------
    checks : dict
        The largest discrepancy found by every check so far, over what it allows, and the
        quantity that had it. A check above 1 is an ``ArithmeticError`` that names both.
    edges : ndarray
        The groups, in eV.
    rounded : tuple of (float, float)
        The bounds that missed an end of the evaluation by rounding, and the end that each is taken as.
    """

    def __init__(self, evaluation, cross_sections: Mapping[int, Tuple], edges, weight: Weight):
        self.evaluation = evaluation
        self.edges, self.rounded = checked_structure(edges), ()
        self.weight = checked_weight(weight)
        self._sections = cross_sections
        self.checks: Dict[str, Tuple[float, str]] = {}
        self._rates: Dict[int, ReactionRate] = {}
        self._lists: Dict[int, object] = {}
        self._flags = _stated._photonFlags(evaluation)
        target = evaluation.PoPs[evaluation.target]
        awr = getattr(evaluation.provenance, "awr", None)
        self._awr = float(awr) if awr else _massRatio(evaluation.PoPs, evaluation.target)
        self._za = 1 if evaluation.target == "n" else 1000 * int(target.Z) + int(target.A)
        self._projectile = _massRatio(evaluation.PoPs, evaluation.projectile)
        orphans = [r for r in evaluation.orphanProducts if r.ENDF_MT is not None]
        # Where the evaluation gives the chances of fission, MT18 is their sum and has the neutrons.
        sums = [s for s in evaluation.sums if s.ENDF_MT == 18 and s.outputChannel is not None and s.outputChannel.products]
        self._reactions = {r.ENDF_MT: r for r in [*orphans, *sums, *evaluation.fissionComponents, *evaluation.reactions]
                           if r.ENDF_MT is not None and r.ENDF_MT not in _stated.GAS_MTS}
        self._orphans = {r.ENDF_MT: r for r in orphans}

    @property
    def mts(self) -> tuple:
        """The MT numbers with a cross section."""
        return tuple(sorted(self._sections))

    def cross_section(self, mt: int) -> GroupIntegrals:
        """The average of a cross section, or of MT301 or MT444, over the flux.

        Raises
        ------
        KeyError
            If there is none with that MT.
        """
        return self._checked(f"MT{mt}", lambda: self._rate(mt).cross_section())

    def nu(self, kind: str = "total") -> GroupIntegrals:
        """The neutrons per fission, averaged over the fission rate.

        Parameters
        ----------
        kind : {"total", "prompt", "delayed"}

        Raises
        ------
        KeyError
            If the evaluation does not state it.
        """
        form = nu_form(self.evaluation, kind)
        return self._checked(f"{kind} nu", lambda: factor_groups(self._rate(18), _factor(form, self.edges)))

    def particles(self, mt: int) -> tuple:
        """The particles of a reaction that have a distribution, as ``"n"``, ``"photon"``, ``"H1"``..."""
        stated = {id(r): r for r in (self._reactions.get(mt), self._orphans.get(mt)) if r is not None}.values()
        return tuple(dict.fromkeys(p.pid for r in stated for p, _ in self._products(r)))

    def families(self, mt: int = 18) -> tuple:
        """The labels of the families of delayed neutrons of a reaction."""
        data = getattr(self._reaction(mt).outputChannel, "fissionFragmentData", None)
        return () if data is None else tuple(f.label for f in data.delayedNeutrons)

    def spectrum(self, mt: int, particle: str = "n", bounds=None, family: Optional[str] = None) -> SpectrumIntegrals:
        """The production of a particle per incident group and band of outgoing energy.

        Parameters
        ----------
        mt : int
            The reaction.
        particle : str
            One of :meth:`particles`.
        bounds : array_like, optional
            Bounds of the outgoing bands, in eV. The group structure if there are none.
        family : str, optional
            One of :meth:`families`, or ``"delayed"`` for all of them together. Without
            it, what leaves at once.

        Returns
        -------
        SpectrumIntegrals
            In the frame in which the evaluation states the energies.

        Raises
        ------
        KeyError
            If the reaction does not have that particle.
        ValueError
            If the energy follows from the cosine (two bodies), or a law is not supported.
        """
        bounds = self.edges if bounds is None else checked_structure(bounds)
        reaction, found = self._emitted(mt, particle)
        if family is not None:
            found = [(p, y) for p, y in self._delayed(reaction, family) if p.pid == particle]
        if not found:
            raise KeyError(f"MT{mt} has no {particle} with a distribution")
        return self._checked(f"MT{mt} {particle} spectrum", lambda: self._spectrum(reaction, found, bounds))

    def probabilities(self, mt: int, energies, bounds, particle: str = "n") -> np.ndarray:
        """The probability of every band of outgoing energy at some incident energies.

        Parameters
        ----------
        mt : int
            The reaction.
        energies : array_like
            In eV.
        bounds : array_like
            Bounds of the bands, in eV.
        particle : str
            One of :meth:`particles`.

        Returns
        -------
        ndarray
            A row per energy. The first column is below the first bound and the last one above the last.

        Raises
        ------
        KeyError
            If the reaction does not have that particle.
        ValueError
            If there is no probability at one of the energies.
        """
        energies, back = np.unique(np.asarray(energies, dtype=float), return_inverse=True)
        slivers = np.unique(np.r_[energies * (1 - SLIVER), energies, energies * (1 + SLIVER)])
        ones = {mt: (slivers[[0, -1]], np.ones(2))}
        found = GroupAverages(self.evaluation, ones, slivers, Weight.constant()).spectrum(mt, particle, bounds).integral
        at = np.searchsorted(slivers, energies)
        # There is nothing above the last energy of an evaluation.
        found = np.where(found[at].sum(axis=1)[:, None] > 0, found[at], found[at - 1])
        whole = found.sum(axis=1)
        if not np.all(whole > 0):
            raise ValueError(f"MT{mt} has no spectrum at {energies[whole <= 0][0]:g} eV")
        return (found / whole[:, None])[back]

    def legendre(self, mt: int, orders: Union[int, Sequence[int]], particle: str = "n",
                 frame: Optional[str] = None) -> LegendreIntegrals:
        """The average of the Legendre coefficients of a particle's cosine.

        Parameters
        ----------
        mt : int
            The reaction.
        orders : int or sequence of int
            The orders, or the highest of them.
        particle : str
            The particle.
        frame : {"lab", "centerOfMass"}, optional
            Where the cosine is measured. Without it, the frame of the evaluation.

        Raises
        ------
        KeyError
            If the reaction does not have that particle.
        ValueError
            If the evaluation does not state the cosine apart from the energy, or it cannot
            be taken to that frame.
        """
        orders = np.arange(orders + 1) if np.ndim(orders) == 0 else np.asarray(orders, dtype=int)
        reaction, found = self._emitted(mt, particle)
        found, what = [p for p, _ in found], f"MT{mt} {particle}"
        if not found:
            raise KeyError(f"{what}: no product with a distribution")
        if len(found) > 1:
            raise ValueError(f"{what}: {len(found)} products, each with its own angular distribution")
        form = self._form(reaction, found[0])
        stated = cosines(form, what)
        to_lab = None
        if frame is not None and m.Frame(frame).value != stated.frame:
            if m.Frame(frame) != m.Frame.lab or not isinstance(form, m.AngularTwoBody):
                raise ValueError(f"{what}: its cosine is stated in the {stated.frame} frame, and only a reaction with two "
                                 "products can be taken from the centre of mass to the laboratory")
            to_lab = self._two_body(reaction, found[0])
        return self._checked(f"{what} Legendre", lambda: legendre_groups(self._rate(mt), stated, orders, to_lab))

    def _checked(self, what, integrate):
        try:
            out = integrate()
        except (ArithmeticError, RefinementError) as error:
            raise ArithmeticError(f"{what}: {error}") from error
        for name, ratio in out.checks.items():
            self.checks[name] = max(self.checks.get(name, (0.0, what)), (ratio, what))
        return out

    # What the evaluation states ---------------------------------------

    def _reaction(self, mt):
        if mt not in self._reactions:
            raise KeyError(f"the evaluation has no products for MT{mt}")
        return self._reactions[mt]

    def _emitted(self, mt, particle):
        """What states a particle of a reaction (its photons may be apart), and its products of that kind."""
        for reaction in (self._reaction(mt), self._orphans.get(mt)):
            found = [] if reaction is None else [(p, y) for p, y in self._products(reaction) if p.pid == particle]
            if found:
                return reaction, found
        return self._reaction(mt), []

    def _table(self, mt):
        if mt in self._sections:
            return self._sections[mt][:2]
        orphan = self._orphans.get(mt)
        form = None if orphan is None else _stated._evaluated(orphan.crossSection)
        if form is None or isinstance(form, m.Reference):
            raise KeyError(f"there is no cross section for MT{mt}")
        return to_linlin(*tabulateFunction1d(form))

    def _rate(self, mt):
        if mt not in self._rates:
            # Each holds its cross section panel by panel, 10 MB for 100 000 points.
            for old in list(self._rates)[:-2]:
                del self._rates[old]
            self._rates[mt] = ReactionRate(*self._table(mt), self.edges, self.weight)
        return self._rates[mt]

    def _form(self, reaction, product):
        form = _stated._evaluated(product.distribution)
        mt = reaction.ENDF_MT
        if isinstance(getattr(form, "angular", None), m.XYs2d) and product.label == "photon" and \
                isinstance(getattr(form, "energy", None), m.DiscretePhotonEnergy):
            return m.Uncorrelated(angular=m.Isotropic2d(), energy=form.energy, productFrame=form.productFrame)
        level = mt == 2 or isLevelMT(mt) and (product.pid == "n") == (51 <= mt <= 90)
        if level and product.pid in ("n", *LIGHT_PARTICLE_AWP) and (form is None or isinstance(form, m.Isotropic2d)):
            return m.AngularTwoBody(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass)
        return None if isinstance(form, (m.Unspecified, m.Branching3d, m.Reference)) else form

    def _products(self, reaction) -> List[Tuple[object, object]]:
        """The products with a distribution and a number, each with its number."""
        def usable(products):
            out = []
            for product in products:
                if product.label in hidden:
                    continue
                product = merged.get(product.label, product)
                y = getattr(product.multiplicity, "form", None)
                if not isinstance(y, m.Function1d):
                    implied = m.impliedMultiplicity(reaction.ENDF_MT, product.pid)
                    y = float(implied or 1) if product.pid == "n" or implied else None
                if y is not None and self._form(reaction, product) is not None:
                    out.append((product, y))
            return out

        # A photon spectrum of MF6 is one product again, with its lines at the head of the tables.
        merged, hidden = mergedLineSpectra(reaction, self.evaluation.sums.multiplicitySums,
                                           _stated._fromMF6(reaction, self._flags), self._awr)
        found = usable(mf6Products(reaction))
        merged, hidden = {}, ()
        if not any(p.pid == "photon" for p, _ in found):
            found += usable(_stated._decayPhotons(reaction))
        if not any(p.pid == "photon" for p, _ in found) and reaction.ENDF_MT not in self._orphans:
            level = _stated._isomerLevel(self.evaluation)
            found += usable(_stated._cascadePhotons(self.evaluation.PoPs, reaction, self._awr, level))
        return found

    def _delayed(self, reaction, family):
        data = getattr(reaction.outputChannel, "fissionFragmentData", None)
        found = [f.product for f in (data.delayedNeutrons if data is not None else ()) if family in ("delayed", f.label)]
        return [(p, p.multiplicity.form) for p in found if p is not None and p.multiplicity is not None]

    def _two_body(self, reaction, product):
        mt, pid = reaction.ENDF_MT, product.pid
        mass = 0.0 if pid == "photon" else 1.0 if pid == "n" else _stated._statedMassRatio(
            product, _stated._mf6Record(reaction, product), self.evaluation.PoPs) or LIGHT_PARTICLE_AWP[pid]
        q = 0.0 if mt == 2 else reactionQI(reaction, self.evaluation) or 0.0
        return TwoBody(self._projectile, self._awr, mass, q)

    def _spectrum(self, reaction, found, bounds):
        mt = reaction.ENDF_MT
        photons = found[0][0].pid == "photon"
        produced = "mf13" in (getattr(reaction.provenance, "headerFields", None) or {}) and photons
        frames, emissions = set(), []
        for product, y in found:
            record = _stated._mf6Record(reaction, product)
            six = _stated._inFileSix(reaction, product, self._flags)
            fields = getattr(product.provenance, "headerFields", None) or {}
            form = self._form(reaction, product)
            frames.add("lab" if "mf5" in fields else m.Frame(form.productFrame).value)
            emitted = Emitted(
                f"MT{mt} {product.pid}", self._two_body(reaction, product), by_unit_base=six and not photons,
                lines=_stated._photonLines(record) if photons else None, binding=photons and _stated._photonFile(reaction, record, product, self._flags) in (12, 13))
            laws = energy_laws(form, emitted)
            number = self._production(reaction, y) if produced else _factor(y, self.edges)
            emissions += [Emission((number, *factors, *part), law) for factors, law in laws
                          for part in self._where_listed(reaction, product)]
        if len(frames) > 1:
            raise ValueError(f"MT{mt} {found[0][0].pid}: products in both frames of reference have no common spectrum")
        # A production cross section has the flux alone in front.
        rate = ReactionRate(self.edges[[0, -1]], np.ones(2), self.edges, self.weight) if produced else self._rate(mt)
        return replace(spectrum_groups(rate, emissions, bounds), frame=frames.pop())

    def _where_listed(self, reaction, product):
        """Factors that keep a product where the evaluation lists it once, when it repeats the products of a reaction."""
        key = reaction.ENDF_MT
        if key not in self._lists:
            Q = reactionQI(reaction, self.evaluation)

            def tabulated(p):
                return _stated._tabulatedProduct(p, reaction, reaction.ENDF_MT, self._awr, self._za, TabulationOptions(),
                                                 m.ConversionReport(), flags=self._flags, qi=Q, pops=self.evaluation.PoPs)

            self._lists[key] = listByEnergy(list(reaction.outputChannel.products), reaction.ENDF_MT, self._awr, self._za % 1000,
                                           Q, tabulated)
        if self._lists[key] is None:
            return [()]
        lists, chosen, _ = self._lists[key]
        own = next((k for k, one in enumerate(lists) if any(p is product for p in one)), None)
        if own is None:
            return [()]
        return [((np.array([low, high]), np.ones(2), LINLIN),) for low, high, k in chosen if k == own]

    def _production(self, reaction, y):
        """The production cross section of a photon of MF13, which the model divides by that of its reaction."""
        form = _stated._evaluated(reaction.crossSection)
        if isinstance(form, m.Reference):
            host = next(r for r in [*self.evaluation.reactions, *self.evaluation.sums] if r.ENDF_MT == reaction.ENDF_MT)
            form = _stated._evaluated(host.crossSection)
        sx, sy = to_linlin(*tabulateFunction1d(form))
        x, number = to_linlin(*tabulateFunction1d(y))
        return x, number * sample_on_union(sx, sy, LINLIN, x), LINLIN


def nu_form(evaluation, kind: str):
    """The function of the model with the ``"total"``, ``"prompt"`` or ``"delayed"`` neutrons per fission; ``KeyError`` without one."""
    sums = evaluation.sums.multiplicitySums
    form = next((s.multiplicity.form for s in sums if s.ENDF_MT == _NU[kind]), None)
    if form is None and (kind == "total" or kind == "prompt" and any(s.ENDF_MT == _NU["total"] for s in sums)):
        channel = getattr(evaluation.findReactionByENDF_MT(18), "outputChannel", None)  # a sum where MT19-21 and 38 are given
        form = next((p.multiplicity.form for p in getattr(channel, "products", ())
                     if p.pid == "n" and p.multiplicity is not None), None)
    if form is None:
        raise KeyError(f"the evaluation states no {kind} number of neutrons per fission")
    return form


def _massRatio(pops, pid):
    if pid in ("n", "photon"):
        return 1.0 if pid == "n" else 0.0
    from .model_adapter.light_masses import ratioFromAtomic

    return ratioFromAtomic(m.zaFromPid(pid), pops[pid].mass.convertedTo("amu").value)


def _factor(number, edges):
    if isinstance(number, (m.XYs1d, m.Regions1d)):
        return tabulateFunction1d(number)
    if isinstance(number, float) or isinstance(number, m.Constant1d):
        value = number if isinstance(number, float) else float(number.constant)
        return edges[[0, -1]], np.full(2, value), LINLIN
    if isinstance(number, m.Polynomial1d):
        c = np.asarray(number.coefficients, dtype=float)
        if c.size > 2:
            raise ValueError("a number of particles given by a polynomial of degree two or more is not supported")
        ends = np.array([max(number.domainMin, edges[0]), min(number.domainMax, edges[-1])])
        return ends, np.polynomial.polynomial.polyval(ends, c), LINLIN
    raise ValueError(f"a {type(number).__name__} does not say how many particles there are")
