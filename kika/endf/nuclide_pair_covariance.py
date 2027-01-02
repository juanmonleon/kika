"""The covariances that evaluations give between the quantities of two nuclides."""
from __future__ import annotations

from copy import copy
from dataclasses import replace
from typing import Hashable, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ..processing.covariances import IntervalState, PairState
from ..processing.covariances.between import AveragesBetween
from ..processing.covariances.contribution import CORRELATION
from .spectrum_averages import is_spectrum

__all__ = ["NuclidePairContribution", "NuclidePairCovariance"]

#: Relative difference between two numbers of a tape, with six or seven digits, that says they are not the same.
SAME = 1.0e-5


class Evaluated(NamedTuple):
    """What another evaluation can call this one, and the library it says it is of."""

    zaid: int
    name: str
    mat: Optional[int] = None
    library: str = ""

    def is_called(self, material) -> bool:
        """Whether *material*, a MAT number or the name of a nuclide, is this one."""
        from .model_adapter.covariances import otherEvaluationPid

        if isinstance(material, int):
            return material == self.mat if self.mat else otherEvaluationPid(material) == self.name
        return str(material) == self.name


def evaluated_as(run) -> Evaluated:
    """The :class:`Evaluated` of a processing run."""
    from .angular_covariance import _zaid

    suite, evaluation = run.reconstruction.suite, run.reconstruction.evaluation or {}
    return Evaluated(_zaid(suite), str(suite.target), int(evaluation["mat"]) if evaluation.get("mat") else None, str(evaluation.get("library") or ""))


class NuclidePairCovariance:
    """What the evaluations of two nuclides give of the covariance between them.

    Returned by :meth:`~kika.endf.nuclide_covariance.NuclideCovariance.with_nuclide`. What no evaluation states
    is taken as independent: two evaluations made apart share only the data that one of them can state.

    Parameters
    ----------
    one, other, of_one, of_other
        Set by :meth:`~kika.endf.nuclide_covariance.NuclideCovariance.with_nuclide`; not meant to be given by hand.

    Attributes
    ----------
    names, zaids : tuple
        Of the two nuclides.
    pairs : dict
        ``{(MT, MT): name}``, the pairs of reactions, one of each nuclide, whose covariance is stated, and the nuclide whose evaluation it is taken from.
    notes : tuple of str
        What a user should know of it.
    """

    def __init__(self, one, other, of_one: Evaluated, of_other: Evaluated):
        if of_one.zaid == of_other.zaid:
            raise ValueError(f"both are {of_one.name}: a covariance with another material needs two nuclides")
        self._sides, self.names, self.zaids = (one, other), (of_one.name, of_other.name), (of_one.zaid, of_other.zaid)
        first = _stated(one.stated, of_other)
        second = {(q, p): [c.transposed for c in found] if isinstance(found, list) else found for (p, q), found in _stated(other.stated, of_one).items()}
        self._blocks, self.pairs, self._rejected, notes = {}, {}, {}, []
        for pair in sorted({*first, *second}):
            found = [(name, by[pair]) for name, by in zip(self.names, (first, second)) if pair in by]
            read = [(name, components) for name, components in found if isinstance(components, list)]
            what = f"MT{pair[0]} of {self.names[0]} with MT{pair[1]} of {self.names[1]}"
            notes += [f"{what}: {reason}" for _, reason in found if isinstance(reason, str)]
            if not read:
                self._rejected[pair] = "; ".join(reason for _, reason in found)
                continue
            self.pairs[pair], self._blocks[pair] = read[0]
            apart = _difference(read[0][1], read[1][1]) if len(read) == 2 else ""
            if apart:
                notes.append(f"{what}: both evaluations state it and they do not agree. That of {read[0][0]} is used; that of {read[1][0]} {apart}")
            notes += [f"{what}: MT{q} of {name} has no covariance of its own, so this one is not given"
                      for q, name, side in zip(pair, self.names, self._sides) if q not in side.quantities]
        if not (first or second):
            notes.append(f"neither evaluation states a covariance between {' and '.join(self.names)}: they are taken as independent")
        elif of_one.library != of_other.library:
            notes.append(f"the evaluations say that they are of different libraries ({of_one.library or 'unknown'} and {of_other.library or 'unknown'}): "
                         "a covariance is stated with an evaluation of the same library")
        self.notes = tuple(notes)

    def groups(self, edges, weight, frame: Optional[str] = None, *, bounds=None, incident=None) -> "NuclidePairContribution":
        """The covariances of the averages over groups.

        Parameters
        ----------
        edges, weight, frame, bounds, incident
            As in :meth:`~kika.endf.nuclide_covariance.NuclideCovariance.groups`, the same for the two nuclides.

        Returns
        -------
        NuclidePairContribution
        """
        asked = {k: v for k, v in dict(frame=frame, bounds=bounds, incident=incident).items() if v is not None}
        sides, cut = [source.groups(edges, weight, **asked) for source in self._sides], []
        for at, source in enumerate(self._sides):
            cuts = {}
            for pair, components in self._blocks.items():
                cuts.setdefault(pair[at], []).extend((c.rows, c.columns)[at] for c in components)
            # Its own caches: with these cuts a number can change in its last digits.
            mine = copy(source)
            mine._by_mesh, mine._largest, mine.stated = {}, {}, replace(source.stated, cuts=cuts)
            cut.append(mine.groups(edges, weight, **asked)._averages)
        return NuclidePairContribution(self, sides, cut)


class NuclidePairContribution:
    """The covariances between the averages of two nuclides.

    Returned by :meth:`NuclidePairCovariance.groups`. Its methods take a quantity of the first nuclide and one of
    the second, as those of :class:`~kika.endf.nuclide_covariance.NuclideContribution` do. What is stated of two reactions
    reaches the sums they are in and the averages that they weigh.

    Parameters
    ----------
    source, sides, averages
        Set by :meth:`NuclidePairCovariance.groups`; not meant to be given by hand.

    Attributes
    ----------
    names, zaids : tuple
        Of the two nuclides.
    quantities : tuple of (tuple, tuple)
        Those of each nuclide.
    edges : ndarray
        The groups, in eV.
    rounded : tuple of (float, float)
        As in :class:`~kika.processing.covariances.IntervalContribution`.
    """

    def __init__(self, source: NuclidePairCovariance, sides, averages):
        one, other = sides
        # The averages of *averages* have the energies of what is stated between the two; the sides are those of each nuclide alone.
        self._source, self.sides, self._cut = source, (one, other), tuple(averages)
        self.names, self.zaids, self.edges, self.rounded = source.names, source.zaids, one.edges, tuple(dict.fromkeys((*one.rounded, *other.rounded)))
        self.quantities = one.quantities, other.quantities
        self._between = AveragesBetween(source._blocks, *self._cut)
        self._found, self._notes = {}, None

    @property
    def checks(self) -> dict:
        """As :attr:`~kika.processing.covariances.IntervalContribution.checks`."""
        return dict(self._between.checks)

    @property
    def notes(self) -> tuple:
        """What a user should know: what :class:`NuclidePairCovariance` says, and the covariances that are larger than the variances allow."""
        if self._notes is None:
            out = list(self._source.notes)
            for p, q in self._source.pairs:
                if p not in self.quantities[0] or q not in self.quantities[1]:
                    continue
                count, largest = larger(self.covariance(p, q), *(np.diag(side.covariance(name)) for side, name in zip(self.sides, (p, q))))
                if count:
                    out.append(f"MT{p} of {self.names[0]} with MT{q} of {self.names[1]}: {count} entries are larger than the variances allow "
                               f"(a correlation of up to {largest:.3g}): given as they are, not recommended")
            self._notes = tuple(out)
        return self._notes

    def _stated_by_the_first(self) -> "NuclidePairContribution":
        """What the evaluation of the first nuclide states, which is what a tape of its own can have."""
        mine = {pair: found for pair, found in self._source._blocks.items() if self._source.pairs[pair] == self.names[0]}
        if len(mine) == len(self._source._blocks):
            return self
        out = copy(self)
        out._between, out._found = AveragesBetween(mine, *self._cut), {}
        return out

    def _terms(self, at, quantity) -> list:
        """An average as a sum of those that the calculation knows: ``[(name, matrix or None)]``."""
        side = self.sides[at]
        known = side._known(quantity)
        if not is_spectrum(known):
            return [(known, None)]
        mt, _, g = known
        averages = self._cut[at]
        return [(shape, np.outer(row, averages.holds == g)) for shape, row in zip(averages.names(mt), averages.shapes(mt).shapes[:, 1:-1])]

    def relates(self, quantity: Hashable, other: Hashable) -> bool:
        """Whether anything that moves one of the averages is stated with something that moves the other.

        Parameters
        ----------
        quantity, other : hashable
            One of the quantities of each nuclide.

        Returns
        -------
        bool
            If False, they are taken as independent.
        """
        return self._has(quantity, other) and any(self._between.relates(a, b) for a, _ in self._terms(0, quantity) for b, _ in self._terms(1, other))

    def _has(self, *quantities) -> bool:
        """Whether each evaluation has what its covariance is of."""
        return all(is_spectrum(q) or side._averages.table(side._known(q)) is not None for side, q in zip(self.sides, quantities))

    def covariance(self, quantity: Hashable, other: Hashable) -> np.ndarray:
        """The covariance of the averages of a quantity of each nuclide.

        Parameters
        ----------
        quantity, other : hashable
            One of the quantities of each nuclide.

        Returns
        -------
        ndarray
            A row per value of *quantity* and a column per value of *other*, absolute. Zero where nothing relates them, and ``nan``
            where the evaluation of one of them does not give its variance or what is stated is not read.
        """
        out = np.zeros([side.average(q).size for side, q in zip(self.sides, (quantity, other))])
        if self.relates(quantity, other):
            for a, left in self._terms(0, quantity):
                for b, right in self._terms(1, other):
                    if (a, b) not in self._found:
                        self._found[a, b] = self._between.covariance(a, b)[0]
                    value = self._found[a, b]
                    value = value if left is None else left @ value
                    out += value if right is None else value @ right.T
        out[self.pair_state(quantity, other) == PairState.NOT_GIVEN] = np.nan
        return out

    def relative_covariance(self, quantity: Hashable, other: Hashable) -> np.ndarray:
        """:meth:`covariance` over the product of the averages.

        Parameters
        ----------
        quantity, other : hashable
            As in :meth:`covariance`.

        Returns
        -------
        ndarray
            Not finite where an average is zero.
        """
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.covariance(quantity, other) / self.sides[0].average(quantity)[:, None] / self.sides[1].average(other)

    def pair_state(self, quantity: Hashable, other: Hashable) -> np.ndarray:
        """Whether the covariance between each two averages is given.

        Parameters
        ----------
        quantity, other : hashable
            As in :meth:`covariance`.

        Returns
        -------
        ndarray of int8
            A :class:`~kika.processing.covariances.PairState` per entry. What no evaluation states is ``GIVEN``, and zero.
        """
        states = [side.state(q) != IntervalState.GIVEN for side, q in zip(self.sides, (quantity, other))]
        out = np.full((states[0].size, states[1].size), PairState.GIVEN, dtype=np.int8)
        if self._source._rejected and self._has(quantity, other):
            bases = [{p for name, _ in self._terms(at, q) for piece in side._averages._parts(name, None) for p in side._averages.basis(piece[0])}
                     for at, (side, q) in enumerate(zip(self.sides, (quantity, other)))]
            if any(p in bases[0] and q in bases[1] for p, q in self._source._rejected):
                out[:] = PairState.NOT_GIVEN
        out[states[0]] = PairState.NOT_GIVEN
        out[:, states[1]] = PairState.NOT_GIVEN
        return out

    def matrix(self, quantities: Optional[Sequence[Hashable]] = None, others: Optional[Sequence[Hashable]] = None, relative: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """The covariance of several quantities of each nuclide, one after another.

        Parameters
        ----------
        quantities, others : sequence, optional
            Some of the quantities of the first nuclide and of the second; all of them without it.
        relative : bool
            Over the product of the averages.

        Returns
        -------
        tuple of (ndarray, ndarray of int8)
            The matrix, its rows and columns in the order of :meth:`~kika.endf.nuclide_covariance.NuclideContribution.matrix` of each
            nuclide, and the :class:`~kika.processing.covariances.PairState` of every entry.
        """
        names = [tuple(own if asked is None else asked) for own, asked in zip(self.quantities, (quantities, others))]
        rows, columns = ([side.size(q) for q in asked] for side, asked in zip(self.sides, names))
        starts = np.cumsum([0, *rows]), np.cumsum([0, *columns])
        out, state = np.empty((starts[0][-1], starts[1][-1])), np.empty((starts[0][-1], starts[1][-1]), dtype=np.int8)
        for i, one in enumerate(names[0]):
            for j, other in enumerate(names[1]):
                at = slice(*starts[0][i:i + 2]), slice(*starts[1][j:j + 2])
                out[at], state[at] = (self.relative_covariance if relative else self.covariance)(one, other), self.pair_state(one, other)
        return out, state


def larger(between, one, other) -> Tuple[int, float]:
    """How many entries of a covariance are larger than two variances allow, and the largest correlation."""
    with np.errstate(invalid="ignore", divide="ignore"):
        bound = np.sqrt(np.outer(np.maximum(one, 0.0), np.maximum(other, 0.0)))
        found = np.where((np.nan_to_num(between) != 0) & np.isfinite(bound), abs(between) / bound, 0.0)
    return int(np.sum(found > 1 + CORRELATION)), float(found.max(initial=0.0))


def _stated(stated, other: Evaluated) -> dict:
    """``{(MT, MT of the other): [Component, ...]}`` of what an evaluation states with another, or why it is not read."""
    out = {}
    for material, found in stated.beyond.items():
        if other.is_called(material):
            out.update({(p, q): components for (p, (_, q)), components in found.blocks.items()})
            out.update({(p, q): "; ".join(reasons) for (p, (_, q)), reasons in found.rejected.items()})
    return out


def _difference(one, other) -> str:
    """How the numbers of two statements of the same covariance differ; empty if they do not."""
    if {c.relative for c in one} != {c.relative for c in other} or len({c.relative for c in one}) != 1:
        return "has it in another form, relative or absolute, and is not compared"
    grid = np.unique(np.concatenate([mesh for c in (*one, *other) for mesh in (c.rows, c.columns)]))
    first, second = (sum(c.between(grid)[0] for c in found) for found in (one, other))
    if np.all(abs(first - second) <= SAME * np.maximum(abs(first), abs(second))):
        return ""
    both = (first != 0) & (second != 0)
    count = int(np.sum((first != 0) ^ (second != 0)))
    alone = f"{count} of {np.sum((first != 0) | (second != 0))} numbers are zero in one of them"
    if not both.any():
        return f"has nothing in common with it: {alone}"
    low, middle, high = np.percentile(second[both] / first[both], [5, 50, 95])
    return f"is {middle:.2g} times it at the median, and from {low:.2g} to {high:.2g} in nine tenths of the numbers" + (f" ({alone})" if count else "")
