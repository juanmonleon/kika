"""Every covariance that an evaluation gives of a nuclide, as one matrix."""
from __future__ import annotations

from typing import Hashable, Optional, Sequence, Tuple

import numpy as np

from ..processing.covariances import NU, IntervalState, PairState, SpectrumCovariance
from ..processing.covariances.angular import AngularTables
from ..processing.covariances.shapes import CHORD
from ..processing.groups import Weight
from ..processing.groups.integrals import on_the_ends
from .angular_covariance import AngularContribution, AngularCovariance, _read, _zaid
from .group_averages import GroupAverages, nu_form
from .interval_covariance import stated_and_tables
from .material_covariance import Evaluated, MaterialCovariance, evaluated_as
from .resonance_covariance import combined_index
from .spectrum_averages import FISSION, NEUTRONS, SPECTRUM, Emitted, NuclideAverages, Shape, is_spectrum
from .spectrum_covariance import spectrum_covariance

__all__ = ["NuclideContribution", "NuclideCovariance"]


def nuclide_covariance(run, temperature: float) -> "NuclideCovariance":
    """What :meth:`~kika.endf.EndfProcessing.nuclide_covariance` gives."""
    stated, table, _ = stated_and_tables(run, temperature, productions=True)
    distributions, unread = _read(run, stated)
    resonances, spectra = run.resonance_covariance(), spectrum_covariance(run, temperature)
    emitted = {}
    if 18 in spectra.quantities:
        suite = run._shared_suite(category="covariance-failed")[0]
        try:
            nu_form(suite, "prompt")
            number = 456
        except KeyError:
            number = 452
        averages = GroupAverages(suite, {}, [1.0, 2.0], Weight.constant())
        emitted[18] = Emitted(number, lambda energies, bounds: averages.probabilities(18, energies, bounds),
                              max((r.high for r in resonances.regions), default=0.0))
    return NuclideCovariance(stated, table, temperature, resonances, AngularTables(distributions), [*unread, *spectra.notes],
                             _zaid(run.reconstruction.suite), spectra, emitted, tuple(sorted(run.cross_sections(temperature))), str(run.reconstruction.suite.target),
                             evaluated_as(run))


class NuclideCovariance(AngularCovariance):
    """The covariances of every quantity of an evaluation, at one temperature.

    Returned by :meth:`~kika.endf.EndfProcessing.nuclide_covariance`.

    Parameters
    ----------
    stated, table, temperature, resonances, angular, notes, zaid, spectra, emitted, reactions, name, evaluated
        Set by :meth:`~kika.endf.EndfProcessing.nuclide_covariance`; not meant to be given by hand.

    Attributes
    ----------
    quantities : tuple
        What has a covariance: the MT number of a cross section or of the neutrons per fission (452, 455, 456),
        the label of a production (``"MT102 Ag110_e1"``), or the ``(MT, order)`` of a Legendre coefficient.
    cross_sections, productions, coefficients : tuple
        The quantities of each kind.
    spectra : tuple of int
        The MT numbers of the spectra with a covariance. Each has a quantity ``(MT, "spectrum", g)`` for every
        incident group *g* that :meth:`groups` is asked for.
    reactions : tuple of int
        Those with a cross section, with a covariance or without it.
    other_materials : tuple
        ``(MT, material, MT)`` of what the evaluation gives with another material, which is not here: :meth:`with_material` gives it.
    """

    def __init__(self, stated, table, temperature, resonances, angular: AngularTables, notes=(), zaid: int = 0,
                 spectra: Optional[SpectrumCovariance] = None, emitted: Optional[dict] = None, reactions: Sequence[int] = (), name: str = "",
                 evaluated: Optional[Evaluated] = None):
        super().__init__(stated, table, temperature, resonances, angular, notes, zaid)
        self.productions = tuple(q for q in stated.quantities if isinstance(q, str))
        self.quantities = (*self.cross_sections, *self.productions, *self.coefficients)
        self.spectrum_covariance, self._emitted = spectra, emitted or {}
        self.spectra = tuple(self._emitted)
        self.reactions, self.name, self.other_materials = tuple(reactions), name, tuple(stated.other_materials)
        self._evaluated = evaluated or Evaluated(zaid, name)

    def with_material(self, other: "NuclideCovariance") -> MaterialCovariance:
        """The covariances between the quantities of this nuclide and those of another.

        Parameters
        ----------
        other : NuclideCovariance
            That of another material, from its own run.

        Returns
        -------
        ~kika.endf.material_covariance.MaterialCovariance
            What either evaluation states with the other. Where both state the same covariance and do not agree, that of this one, with a note.

        Raises
        ------
        ValueError
            If *other* is the same nuclide.

        Examples
        --------
        ::

            u235, u238 = run_u235.nuclide_covariance(), run_u238.nuclide_covariance()
            parts = [x.groups(edges, weight) for x in (u235, u238, u235.with_material(u238))]
            sandwich_uncertainty_propagation(profile, parts)
        """
        return MaterialCovariance(self, other, self._evaluated, other._evaluated)

    def groups(self, edges, weight, frame: Optional[str] = None, *, bounds=None, incident=None) -> "NuclideContribution":
        """The covariances of the averages over groups.

        Parameters
        ----------
        edges, weight, frame
            As in :meth:`~kika.endf.angular_covariance.AngularCovariance.groups`.
        bounds : str or array_like, optional
            The outgoing groups of the spectra, in eV; those of *edges* without it.
        incident : array_like, optional
            The incident groups of the spectra, in eV, each of them one or several of *edges* together; those of *edges* without it.

        Returns
        -------
        NuclideContribution

        Raises
        ------
        ValueError
            If a reaction cannot be given in *frame*, or *incident* has an energy that is not in *edges*.
        """
        own, other, over = (None if given is None else on_the_ends(given, self.stated.ends)[0] for given in (edges, bounds, incident))
        self._asked = own if other is None else other, own if over is None else over
        try:
            return super().groups(edges, weight, frame)
        finally:
            self._asked = None

    _asked = None

    def _also_asked(self) -> tuple:
        return tuple(grid.tobytes() for grid in self._asked)

    def _averages(self, edges, weight, rate=lambda quantity: None, negligible=0.0, by_rate=False):
        if self._asked is None or not self.spectra:
            return super()._averages(edges, weight, rate, negligible, by_rate)
        bounds, incident = self._asked
        return NuclideAverages(self.stated, self.table, edges, weight, self.angular, by_rate, negligible, self._beside, self._checked,
                               lambda q: q.mt if isinstance(q, Shape) else rate(q), emitted=self._emitted, bounds=bounds, incident=incident)

    def _answer(self, averages) -> "NuclideContribution":
        return NuclideContribution(self, averages)


class NuclideContribution(AngularContribution):
    """The covariances of the averages of every quantity of a nuclide.

    Returned by :meth:`NuclideCovariance.groups` and :meth:`NuclideCovariance.intervals`. Its methods take any of
    ``quantities``. All have a value for every group, but a spectrum ``(18, "spectrum", g)``, that of the neutrons that
    the fissions of the incident group *g* make at once: it has one for every outgoing group.

    The deviation of a spectrum has three parts: ``"own"``, that of its probabilities (File 35), and those of the two
    factors of the rate that weighs the average, ``"fission"`` (Files 33 and 32) and ``"neutrons"``, how many there are for each
    fission (File 31). ``"weight"`` is these two together.

    Attributes
    ----------
    quantities : tuple
        Those of :class:`NuclideCovariance`, and the spectra.
    bounds, incident : ndarray or None
        The outgoing and the incident groups of the spectra, in eV.
    zaid : int
        1000 Z + A of the nuclide.
    """

    def __init__(self, source, averages):
        super().__init__(source, averages)
        self.zaid = source.zaid
        self.bounds = self.incident = None
        self._together = {}
        if isinstance(averages, NuclideAverages):
            self.bounds, self.incident = averages.bounds, averages.incident
            self._spectra = source.spectrum_covariance.groups(self.bounds, averages.weight, self.incident)
            self.quantities += tuple((mt, SPECTRUM, g) for mt in source.spectra for g in range(self.incident.size - 1))

    def _known(self, quantity):
        if quantity in self._source.productions or isinstance(quantity, Shape):
            return quantity
        if is_spectrum(quantity) and quantity in self.quantities:
            return quantity
        return super()._known(quantity)

    def size(self, quantity: Hashable) -> int:
        """How many values a quantity has.

        Parameters
        ----------
        quantity : hashable
            One of ``quantities``.

        Returns
        -------
        int
        """
        return (self.bounds if is_spectrum(quantity) else self.edges).size - 1

    # What moves a spectrum with its weight is worked out for the functions that its probabilities are made of.

    def _weighed(self):
        averages = self._averages
        if not isinstance(averages, NuclideAverages):
            return super()._weighed()
        names = [[*averages.names(mt, moved_by_resonances=True), averages.whole(mt)] for mt in self._source.spectra if self._fissions(mt)]
        return super()._weighed() + [(found, averages.together(found)) for found in names]

    def _fissions(self, mt):
        return any(self._source._gives(region, shares, mt) for region, shares in zip(self._source.resonances.regions, self._source._parts))

    def _with_the_rate(self, quantity, sums, sections):
        if not isinstance(quantity, Shape):
            return super()._with_the_rate(quantity, sums, sections)
        averages = self._averages
        number, one = averages.average(quantity), averages.whole(quantity.mt)
        scale = np.divide(averages.flux(), number.divisor, out=np.zeros(number.divisor.size),
                          where=(number.divisor != 0) & averages.moves_with_rate(quantity))
        return scale[:, None] * (sums[quantity] - np.nan_to_num(number.average)[:, None] * sums[one])

    def _moves(self, quantity, part):
        return part in (None, "weight", FISSION) if isinstance(quantity, Shape) else super()._moves(quantity, None if part == FISSION else part)

    def _by_group(self, shape, quantity, part) -> np.ndarray:
        """The covariance of a :class:`Shape` with a quantity: a row per incident group."""
        found = self._averages.covariance(shape, quantity, (part, part if isinstance(quantity, Shape) else None))[0]
        # The resonance parameters move the fission rate alone.
        if self._moves(shape, part):
            found = found + self.resonance_part(shape, quantity, part if isinstance(quantity, Shape) else None)
        return np.add.reduceat(found, self._averages.starts[:-1], axis=0) if self._averages.starts[-1] == found.shape[0] else np.array(
            [found[a:b].sum(axis=0) for a, b in zip(self._averages.starts, self._averages.starts[1:])])

    def _by_weight(self, mt, quantity, part) -> np.ndarray:
        """What the weight of a spectrum gives to its covariance: ``[incident group, outgoing group, value of the quantity]``,
        or ``[incident group, outgoing group, incident group, outgoing group]`` with another spectrum, *quantity* its MT number in a list."""
        key = mt, str(quantity), part
        if key not in self._together:
            averages = self._averages
            shapes, rows = averages.names(mt), averages.shapes(mt).shapes[:, 1:-1]
            if isinstance(quantity, list):
                starts, others = averages.starts, averages.names(quantity[0])
                middle = np.empty((len(shapes), len(others), starts.size - 1, starts.size - 1))
                for i, one in enumerate(shapes):
                    for j, other in enumerate(others):
                        if mt == quantity[0] and j < i:
                            middle[i, j] = middle[j, i].T
                            continue
                        found = self._by_group(one, other, part)
                        middle[i, j] = np.array([found[:, a:b].sum(axis=1) for a, b in zip(starts, starts[1:])]).T
                out = np.einsum("ijgk,ih,jl->ghkl", middle, rows, averages.shapes(quantity[0]).shapes[:, 1:-1], optimize=True)
            else:
                out = np.einsum("igk,ih->ghk", np.array([self._by_group(one, quantity, part) for one in shapes]), rows, optimize=True)
            self._together[key] = out
        return self._together[key]

    def average(self, quantity):
        """The averages of a quantity.

        Parameters
        ----------
        quantity : hashable
            One of ``quantities``.

        Returns
        -------
        ndarray
            b, neutrons per fission, or numbers without unit; ``nan`` where the evaluation does not have the quantity.
        """
        return self._spectra.average(quantity[0])[quantity[2]] if is_spectrum(self._known(quantity)) else super().average(quantity)

    def _weight_state(self, quantity, part):
        """The worst state of the factors of the rate that weighs a spectrum, over its incident group."""
        averages, (mt, _, g) = self._averages, quantity
        inside = (averages.holds == g) & (averages.average(averages.whole(mt)).size > 0)
        moved = {FISSION: mt, NEUTRONS: averages.emitted[mt].number}
        found = [averages.state(q)[inside] for name, q in moved.items() if part in (None, "weight", name)]
        return max((int(s.max()) for s in found if s.size), default=int(IntervalState.GIVEN))

    def state(self, quantity, part=None):
        """As :meth:`~kika.processing.covariances.IntervalContribution.state`.

        Parameters
        ----------
        quantity : hashable
            One of ``quantities``.
        part : str, optional
            As in :meth:`covariance`.

        Returns
        -------
        ndarray of int8
        """
        if not is_spectrum(self._known(quantity)):
            return super().state(quantity, part)
        out = self._spectra.state(quantity[0])[quantity[2]].astype(np.int8) if part in (None, "own") else np.zeros(self.size(quantity), dtype=np.int8)
        return out if part == "own" else np.maximum(out, np.int8(self._weight_state(quantity, part)))

    def coverage(self, quantity):
        """As :meth:`~kika.processing.covariances.IntervalContribution.coverage`; of a spectrum, what leaves in the ranges of File 35.

        Parameters
        ----------
        quantity : hashable
            One of ``quantities``.

        Returns
        -------
        ndarray
        """
        if not is_spectrum(self._known(quantity)):
            return super().coverage(quantity)
        return np.full(self.size(quantity), np.nan_to_num(self._spectra.shares(quantity[0])[quantity[2]].sum()))

    def covariance(self, quantity, other=None, part=None):
        """The covariance of the averages of one quantity, or of two.

        Parameters
        ----------
        quantity, other : hashable
            Two of ``quantities``.
        part : str, optional
            Of the averages over a reaction rate, as in :meth:`~kika.processing.covariances.IntervalContribution.covariance`. Of a
            spectrum also ``"fission"`` and ``"neutrons"``; between a spectrum and another quantity it is a part of the spectrum, with the whole
            of the other.

        Returns
        -------
        ndarray
            A row per value of *quantity* and a column per value of *other*, absolute. ``nan`` where nothing is given;
            where only a part is known it is that part, and :meth:`pair_state` marks it.
        """
        quantity = self._known(quantity)
        other = quantity if other is None else self._known(other)
        if not is_spectrum(quantity):
            return self.covariance(other, quantity, part).T if is_spectrum(other) else super().covariance(quantity, other, part)
        out = np.zeros((self.size(quantity), self.size(other)))
        if part != "own":
            if is_spectrum(other):
                out += self._by_weight(quantity[0], [other[0]], part)[quantity[2], :, other[2]]
            else:
                out += self._by_weight(quantity[0], other, part)[quantity[2]]
        if part in (None, "own") and is_spectrum(other) and quantity[0] == other[0]:
            out += np.nan_to_num(self._spectra.covariance(quantity[0], quantity[2], other[2]))
        out[self.pair_state(quantity, other, part) == PairState.NOT_GIVEN] = np.nan
        return out

    def relative_covariance(self, quantity, other=None, part=None):
        """:meth:`covariance` over the product of the averages.

        Parameters
        ----------
        quantity, other, part
            As in :meth:`covariance`.

        Returns
        -------
        ndarray
            Not finite where an average is zero.
        """
        quantity = self._known(quantity)
        other = quantity if other is None else self._known(other)
        if not (is_spectrum(quantity) or is_spectrum(other)):
            return super().relative_covariance(quantity, other, part)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.covariance(quantity, other, part) / self.average(quantity)[:, None] / self.average(other)

    def relative_deviation(self, quantity, part=None):
        """The standard deviation of each average, over its absolute value.

        Parameters
        ----------
        quantity, part
            As in :meth:`covariance`.

        Returns
        -------
        ndarray
            Not finite where the average is zero.
        """
        if not is_spectrum(self._known(quantity)):
            return super().relative_deviation(quantity, part)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.deviation(quantity, part) / self.average(quantity)

    def _outside(self, quantity):
        return quantity if is_spectrum(quantity) else super()._outside(quantity)

    def _sources(self, quantity, part=None):
        if not is_spectrum(quantity):
            return super()._sources(quantity, None if part in (FISSION, NEUTRONS) else part)
        found = {quantity: "own", quantity[0]: FISSION, self._averages.emitted[quantity[0]].number: NEUTRONS}
        return {q: p for q, p in found.items() if part in (None, p) or part == "weight" and p != "own"}

    def _states(self, one, other):
        if is_spectrum(one) or is_spectrum(other):
            if not (is_spectrum(one) and is_spectrum(other)) or one[0] != other[0]:
                return False
            ranges = [int(np.argmax(np.nan_to_num(self._spectra.shares(q[0])[q[2]]))) for q in (one, other)]
            return ranges[0] == ranges[1]
        return super()._states(one, other)

    def pair_state(self, quantity, other=None, part=None):
        """As :meth:`~kika.processing.covariances.IntervalContribution.pair_state`.

        Parameters
        ----------
        quantity, other, part
            As in :meth:`covariance`.

        Returns
        -------
        ndarray of int8
            A :class:`~kika.processing.covariances.PairState` per entry.
        """
        quantity = self._known(quantity)
        other = quantity if other is None else self._known(other)
        if not (is_spectrum(quantity) or is_spectrum(other)):
            return super().pair_state(quantity, other, part)
        out = np.full((self.size(quantity), self.size(other)), PairState.GIVEN, dtype=np.int8)
        parts = [part if is_spectrum(q) else None for q in (quantity, other)]
        lacking = self._lacking_of(quantity, other, *parts)
        if lacking:
            missing = np.any([np.outer(self._live_part(quantity, p), self._live_part(other, q)) for p, q in lacking], axis=0)
            out[missing] = PairState.PARTIAL
            if len(lacking) == len(self._sources(quantity, parts[0])) * len(self._sources(other, parts[1])):
                out[missing & ~self._known_from_another(quantity, other, *parts)] = PairState.NOT_GIVEN
        out[self.state(quantity, parts[0]) != IntervalState.GIVEN] = PairState.NOT_GIVEN
        out[:, self.state(other, parts[1]) != IntervalState.GIVEN] = PairState.NOT_GIVEN
        return out

    def not_given_between(self, quantity, other, part=None):
        """As :meth:`~kika.processing.covariances.IntervalContribution.not_given_between`.

        Parameters
        ----------
        quantity, other, part
            As in :meth:`covariance`.

        Returns
        -------
        tuple
        """
        one, two = self._known(quantity), self._known(other)
        if not (is_spectrum(one) or is_spectrum(two)):
            return super().not_given_between(quantity, other, part)
        parts = [part if is_spectrum(q) else None for q in (one, two)]
        return tuple(tuple(map(self._outside, pair)) for pair in self._lacking_of(one, two, *parts))

    def _lacking_of(self, quantity, other, part, part_of_other):
        lacking = [(p, q) for p in self._sources(quantity, part) for q in self._sources(other, part_of_other) if not self._states(p, q)]
        if is_spectrum(quantity) and is_spectrum(other) and quantity[0] == other[0]:
            # As in the variance of each one, the three things that move it are independent unless it is stated.
            return [(p, q) for p, q in lacking if is_spectrum(p) and is_spectrum(q)]
        return lacking

    def _live_part(self, quantity, source):
        if not is_spectrum(quantity):
            return super()._live(quantity, source, None)
        if not is_spectrum(source):
            return np.ones(self.size(quantity), dtype=bool)
        return np.nan_to_num(np.diag(self._spectra.covariance(quantity[0], quantity[2]))) != 0

    def _known_from_another(self, quantity, other, part, part_of_other):
        if is_spectrum(other):
            return (self._known_from_another(other, quantity, part_of_other, part).T if not is_spectrum(quantity)
                    else np.zeros((self.size(quantity), self.size(other)), dtype=bool))
        rows = super()._from_another(quantity[0], other, None) if part in (None, "weight", FISSION) else np.zeros((self.edges.size - 1,) * 2, dtype=bool)
        return np.repeat(rows[self._averages.holds == quantity[2]].any(axis=0)[None], self.size(quantity), axis=0)

    def _moved(self, quantity):
        if not is_spectrum(quantity):
            return super()._moved(quantity)
        mt, _, g = quantity
        averages, found = self._averages, self._averages.shapes(mt)
        here, limits, out = averages.holds == g, self.incident[g:g + 2], []
        for region, tables, _ in super()._moved(mt):
            names = [(q, found.shapes[q.index, 1:-1]) for q in averages.names(mt, moved_by_resonances=True) if q in tables]
            if names:
                out.append((region, {quantity: sum(np.outer(row, tables[q][here].sum(axis=0)) for q, row in names)}, lambda c, a: c.index_over(a, limits)))
        return out

    def index(self, quantity):
        """How far the part of the resonance parameters is from first order, as :meth:`~kika.endf.resonance_covariance.ResonanceContribution.index`.

        Parameters
        ----------
        quantity : hashable
            One of ``quantities``.

        Returns
        -------
        ndarray
        """
        if not is_spectrum(self._known(quantity)):
            return super().index(quantity)
        value = combined_index(self._moved(quantity), quantity, self.size(quantity))
        return np.where(self.state(quantity) == IntervalState.GIVEN, value, np.nan)

    def recommended(self, quantity):
        """Whether the covariance of a quantity can be used as it is given.

        Parameters
        ----------
        quantity : hashable
            One of ``quantities``.

        Returns
        -------
        bool
        """
        return bool(self._spectra.recommended(quantity[0])[quantity[2]]) if is_spectrum(self._known(quantity)) else super().recommended(quantity)

    def notes(self, quantity):
        """What a user should know of the covariance of one quantity.

        Parameters
        ----------
        quantity : hashable
            One of ``quantities``.

        Returns
        -------
        tuple of str
        """
        if not is_spectrum(self._known(quantity)):
            return super().notes(quantity)
        out = list(self._spectra.notes(quantity[0]))
        for name, q in ((FISSION, quantity[0]), (NEUTRONS, self._averages.emitted[quantity[0]].number)):
            if self._weight_state(quantity, name) != IntervalState.GIVEN:
                out.append(f"the evaluation does not give the whole covariance of MT{q}, which weighs the average: the whole is not given, "
                           f"and the other parts are, with it fixed")
        return tuple(out)

    def files(self, quantity, other=None) -> tuple:
        """The Files of the evaluation that a covariance comes from.

        Parameters
        ----------
        quantity, other : hashable
            As in :meth:`covariance`.

        Returns
        -------
        tuple of int
            Empty where the evaluation relates nothing that moves the two.
        """
        quantity = self._known(quantity)
        other = quantity if other is None else self._known(other)
        if any(self._averages.table(q) is None for q in (quantity, other) if not is_spectrum(q)):
            return ()
        one, two = (self._averages.whole(q[0]) if is_spectrum(q) else q for q in (quantity, other))
        out = {_file(p, q) for p, q in self._averages._stated_pairs(one, two, (None, None))}
        sources = [{p for piece in self._averages._parts(q, None) for p in self._averages.basis(piece[0])} for q in (one, two)]
        out |= {_file(p, p) for p in sources[0] & sources[1] & set(self._averages.stated.short)}
        there = [{id(region) for region, tables, _ in self._moved(q) if q in tables} for q in (quantity, other)]
        if there[0] & there[1]:
            out.add(32)
        if is_spectrum(quantity) and is_spectrum(other) and self._states(quantity, other):
            out.add(35)
        return tuple(sorted(out))

    def report_document(self):
        """What is in the matrix, which File each part comes from, and what the evaluation does not give.

        Returns
        -------
        ~kika.endf.nuclide_report.NuclideReport
            It offers ``to_html()`` and ``save(path)``, and is shown by a notebook.
        """
        from .nuclide_report import NuclideReport
        return NuclideReport(self)

    def matrix(self, quantities: Optional[Sequence[Hashable]] = None, relative: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """The covariance of several quantities, one after another.

        Parameters
        ----------
        quantities : sequence, optional
            Some of ``quantities``; all of them without it.
        relative : bool
            Over the product of the averages.

        Returns
        -------
        tuple of (ndarray, ndarray of int8)
            The matrix, with as many rows and columns for each quantity as :meth:`size` says, and the
            :class:`~kika.processing.covariances.PairState` of every entry. ``nan`` where nothing is given.
        """
        names = tuple(self.quantities if quantities is None else quantities)
        ends = np.cumsum([0, *map(self.size, names)])
        out, state = np.empty((ends[-1],) * 2), np.empty((ends[-1],) * 2, dtype=np.int8)
        for i, one in enumerate(names):
            for j, other in enumerate(names[i:], i):
                at = slice(*ends[i:i + 2]), slice(*ends[j:j + 2])
                block = (self.relative_covariance if relative else self.covariance)(one, None if i == j else other)
                block, known = 0.5 * (block + block.T) if i == j else block, self.pair_state(one, other)
                out[at], out[at[::-1]], state[at], state[at[::-1]] = block, block.T, known, known.T
        return out, state

    def joint_eigenvalues(self, quantities: Optional[Sequence[Hashable]] = None) -> Tuple[float, float]:
        """The smallest and the largest eigenvalue of the correlations of several quantities together.

        What is not given between two averages counts as zero. A smallest value below zero is
        what the evaluation gives, or what it leaves out: nothing is corrected.

        Parameters
        ----------
        quantities : sequence, optional
            As in :meth:`matrix`.

        Returns
        -------
        tuple of (float, float)
            Over the averages with a variance above zero; both ``nan`` if there is none.
        """
        matrix, state = self.matrix(quantities)
        variance = np.nan_to_num(np.diag(matrix))
        good = np.flatnonzero(variance > 0)
        if not good.size:
            return np.nan, np.nan
        at, deviation = np.ix_(good, good), np.sqrt(variance[good])
        found = np.linalg.eigvalsh(np.where(state[at] == PairState.NOT_GIVEN, 0.0, matrix[at]) / deviation[:, None] / deviation)
        return float(found[0]), float(found[-1])


def _file(one, other) -> int:
    """The File that states the covariance of two quantities."""
    if any(isinstance(q, str) for q in (one, other)):
        return 40
    if any(isinstance(q, tuple) for q in (one, other)):
        return 34
    return 31 if one in NU and other in NU else 33
