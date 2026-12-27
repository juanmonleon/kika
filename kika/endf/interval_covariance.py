"""The part of the covariances of an evaluation that it states on intervals of energy (Files 31, 33 and 40)."""
from __future__ import annotations

import warnings
from typing import Callable, Hashable, List, Optional, Tuple

import numpy as np

from ..algebra import LINLIN, add
from ..processing.covariances import AverageCovariance, IntervalState, Stated
from ..processing.groups import Weight
from ..processing.productions import heated_productions
from .group_averages import _factor as function_table, nu_form

__all__ = ["IntervalCovariance", "IntervalContribution"]

#: The neutrons per fission: total, delayed and prompt.
NU = (452, 455, 456)
_KINDS = {452: "total", 455: "delayed", 456: "prompt"}
#: Smallest eigenvalue, over the largest, that is taken as rounding of the numbers of the file.
ROUNDING = 5.0e-7
#: Relative difference between a cross section and the sum it is stated as that is worth telling.
CLOSURE = 1.0e-2
#: A correlation this far above one is not the rounding of the numbers of a file.
CORRELATION = 1.0e-2


class IntervalCovariance:
    """The covariances that an evaluation states on intervals of energy, at one temperature.

    Parameters
    ----------
    stated : Stated
        What the evaluation says.
    table : callable
        The ``(energies, values, laws)`` of a quantity at the temperature; a ``KeyError`` without one.
    temperature : float
        In K.
    notes : sequence of str
        What a user should know of all of it.

    Attributes
    ----------
    quantities : tuple
        What has a covariance of its own: the MT number of a cross section or of the neutrons per
        fission (452, 455, 456), or the label of a production (``"MT102 Ag110_m1"``).
    """

    def __init__(self, stated: Stated, table: Callable, temperature: float = 0.0, notes=()):
        self.stated, self.temperature = stated, float(temperature)
        self._given, self._tables, self._largest = table, {}, {}
        self.quantities = stated.quantities
        self.notes = tuple(notes) + tuple(_notes(stated, self._has))

    def _has(self, quantity) -> bool:
        try:
            self.table(quantity)
        except KeyError:
            return False
        return True

    def table(self, quantity: Hashable) -> tuple:
        """The ``(energies, values, laws)`` of a quantity, that of a lumped reaction being the sum of its members."""
        if quantity not in self._tables:
            members = self.stated.members.get(quantity)
            if members:
                x, y = add([self.table(m) for m in members])
                self._tables[quantity] = x, y, LINLIN
            else:
                self._tables[quantity] = self._given(quantity)
        return self._tables[quantity]

    def groups(self, edges, weight: Weight) -> "IntervalContribution":
        """The covariances of the averages over groups.

        Parameters
        ----------
        edges : array_like
            The structure, in eV, increasing.
        weight : Weight
            The flux. The neutrons per fission are averaged over the fission rate.
        """
        return IntervalContribution(self, AverageCovariance(
            self.stated, self.table, edges, weight, lambda q: 18 if q in NU and self._has(18) else None))

    def intervals(self, quantity: Hashable, other: Optional[Hashable] = None) -> "IntervalContribution":
        """The covariances of one quantity, or of two, on the energies where the evaluation states them.

        The averages take a constant flux, so that the numbers of the file come back.
        """
        other = quantity if other is None else other
        meshes = [m for pair in dict.fromkeys(((quantity, quantity), (other, other), (quantity, other))) for m in self._meshes(*pair)]
        if not meshes:
            raise KeyError(f"the evaluation states no covariance of {quantity}")
        return IntervalContribution(self, AverageCovariance(self.stated, self.table, np.unique(np.concatenate(meshes)), Weight.constant()))

    def largest_correlation(self, quantity: Hashable) -> Tuple[float, int]:
        """The largest correlation of the covariance as it is stated, without its sign, and how many entries are above one."""
        if quantity not in self._largest:
            matrix = self.intervals(quantity).covariance(quantity)
            deviation = np.sqrt(np.abs(np.diag(matrix)))
            with np.errstate(invalid="ignore", divide="ignore"):
                found = np.nan_to_num(np.abs(matrix) / deviation[:, None] / deviation, nan=0.0)
            np.fill_diagonal(found, 0.0)
            self._largest[quantity] = float(found.max()), int(np.sum(found > 1 + CORRELATION))
        return self._largest[quantity]

    def closure_notes(self, quantity: Hashable, given: "IntervalContribution") -> List[str]:
        """What the derivation of a quantity from the sums it is stated as took for granted."""
        out, average = [], given._averages.average
        for rule in self.stated.sums.get(quantity, []):
            where = f"from {rule.low:g} to {rule.high:g} eV it is a sum of others"
            absent = [t for _, t in rule.terms if not self._has(t)]
            if absent:
                out.append(f"{where}, and the evaluation does not have {', '.join(map(str, absent))}")
            total = sum((c * average(t).integral for c, t in rule.terms if t not in absent), np.zeros(given.edges.size - 1))
            inside = (given.edges[:-1] >= rule.low) & (given.edges[1:] <= rule.high) & (given.state(quantity, "own") == IntervalState.GIVEN)
            own = average(quantity).integral
            scale = sum((abs(c) * average(t).size for c, t in rule.terms if t not in absent), np.abs(own))
            apart = inside & (np.abs(own - total) > ROUNDING * scale)
            if np.any(apart & (own == 0)):
                out.append(f"{where}, which is not zero in {np.sum(apart & (own == 0))} groups where it is")
            off = np.abs(own - total)[apart & (own != 0)] / np.abs(own[apart & (own != 0)])
            if off.size and off.max() > CLOSURE:
                out.append(f"{where}, which is up to {100 * off.max():.2g} % away from it in a group")
            basis = [q for low, high, found in self.stated.segments(quantity) if found and low >= rule.low and high <= rule.high for q in found]
            basis = [q for q in dict.fromkeys(basis) if self.stated.blocks.get((q, q)) or self.stated.short.get(q)]
            alone = sum(not self.stated.between(p, q) for i, p in enumerate(basis) for q in basis[i + 1:])
            if alone:
                out.append(f"{where}: {alone} pairs of them have no covariance stated and count as uncorrelated")
        return out

    def _meshes(self, quantity, other) -> List[np.ndarray]:
        """The energies on which something of the covariance of a pair is stated, each where its sums apply."""
        stated, out = self.stated, []
        for low, high, terms in stated.segments(quantity):
            for floor, top, others in stated.segments(other):
                for p, q in ((p, q) for p in terms or () for q in others or ()):
                    found = [(m, *ends) for c in stated.between(p, q) for m, ends in ((c.rows, (low, high)), (c.columns, (floor, top)))]
                    found += [(s.mesh, max(low, floor), min(high, top)) for s in stated.short.get(p, ()) if p == q]
                    out += [np.append(m[(m >= a) & (m <= b)], [e for e in (a, b) if m[0] < e < m[-1]]) for m, a, b in found]
        return out


class IntervalContribution:
    """The covariances of averages that Files 31, 33 and 40 give.

    Where the evaluation has a covariance of its resonance parameters (File 32), it is to be
    added to that of the cross sections. A value is ``nan`` where the evaluation does not give it.
    """

    def __init__(self, source: IntervalCovariance, averages: AverageCovariance):
        self._source, self._averages = source, averages
        self.edges, self.temperature, self.quantities = averages.edges, source.temperature, source.quantities

    @property
    def checks(self) -> dict:
        """The largest discrepancy found by every check so far, over what it allows."""
        return dict(self._averages.checks)

    def _known(self, quantity):
        if quantity not in self.quantities:
            raise KeyError(f"the evaluation states no covariance of {quantity}")
        return quantity

    def average(self, quantity: Hashable) -> np.ndarray:
        """The averages of a quantity: b, or neutrons per fission."""
        if self._averages.table(quantity) is None:
            return np.full(self.edges.size - 1, np.nan)
        return self._averages.average(quantity).average

    def state(self, quantity: Hashable, part: Optional[str] = None) -> np.ndarray:
        """An :class:`~kika.processing.covariances.IntervalState` per group."""
        averages, rate = self._averages, self._averages._rate(self._known(quantity))
        if averages.table(quantity) is None:
            return np.full(self.edges.size - 1, IntervalState.NOT_GIVEN, dtype=np.int8)
        out = averages.state(quantity)
        if rate is None or part == "own":
            return out
        weight = averages.state(rate)
        return weight if part == "weight" else np.maximum(out, weight)

    def coverage(self, quantity: Hashable) -> np.ndarray:
        """The part of what each group averages where the evaluation gives a covariance."""
        if self._averages.table(self._known(quantity)) is None:
            return np.zeros(self.edges.size - 1)
        return self._averages.coverage(quantity).copy()

    def covariance(self, quantity: Hashable, other: Optional[Hashable] = None, part: Optional[str] = None) -> np.ndarray:
        """The covariance of the averages of one quantity, or of two.

        Parameters
        ----------
        quantity, other : int or str
            Two of :attr:`quantities`.
        part : {None, "own", "weight"}
            Of the neutrons per fission: ``"own"``, with the fission rate that weighs them held fixed;
            ``"weight"``, what the uncertainty of that rate adds; both without it.
        """
        self._known(quantity)
        other = quantity if other is None else self._known(other)
        if any(self._averages.table(q) is None for q in (quantity, other)):
            return np.full((self.edges.size - 1,) * 2, np.nan)
        out = self._averages.covariance(quantity, other, (part, part))[0]
        if quantity != other and not self.stated_between(quantity, other):
            out[:] = np.nan
        out[self.state(quantity, part) != IntervalState.GIVEN] = np.nan
        out[:, self.state(other, part) != IntervalState.GIVEN] = np.nan
        return out

    def relative_covariance(self, quantity: Hashable, other: Optional[Hashable] = None, part: Optional[str] = None) -> np.ndarray:
        """:meth:`covariance` over the product of the averages."""
        by = self.average(quantity), self.average(quantity if other is None else other)
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.covariance(quantity, other, part) / by[0][:, None] / by[1]

    def deviation(self, quantity: Hashable, part: Optional[str] = None) -> np.ndarray:
        """The standard deviation; ``nan`` also where the evaluation gives a negative variance."""
        with np.errstate(invalid="ignore"):
            return np.sqrt(np.diag(self.covariance(quantity, part=part)))

    def relative_deviation(self, quantity: Hashable, part: Optional[str] = None) -> np.ndarray:
        """:meth:`deviation` over the average."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return self.deviation(quantity, part) / abs(self.average(quantity))

    def stated_between(self, quantity: Hashable, other: Hashable) -> bool:
        """Whether the evaluation states a covariance between two quantities, or it follows from the sums it states."""
        averages, stated = self._averages, self._source.stated
        sides = [[q for p in ([q0] if averages._rate(q0) is None else [q0, averages._rate(q0)]) for q in averages.basis(p)]
                 for q0 in (quantity, other)]
        pairs = [(p, q) for p in sides[0] for q in sides[1]]
        if any(stated.reasons(p, q) for p, q in pairs):
            return False
        return any(stated.between(p, q) or p == q for p, q in pairs)

    def eigenvalues(self, quantity: Hashable) -> Tuple[float, float]:
        """The smallest and the largest eigenvalue of the relative covariance, where it is given."""
        matrix = self.relative_covariance(quantity)
        good = np.isfinite(np.diag(matrix))
        if not good.any():
            return np.nan, np.nan
        matrix = matrix[np.ix_(good, good)]
        found = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
        return float(found[0]), float(found[-1])

    def recommended(self, quantity: Hashable) -> bool:
        """False where the evaluation states a covariance larger than the two variances allow."""
        return self._averages.table(self._known(quantity)) is None or not self._source.largest_correlation(quantity)[1]

    def notes(self, quantity: Hashable) -> tuple:
        """What a user should know of the covariance of one quantity."""
        source, out = self._source, list(self._source.stated.reasons(quantity, quantity))
        if self._averages.table(self._known(quantity)) is None:
            return (*out, "the evaluation has a covariance of it and does not have the quantity: there is no average to give")
        covered = self.coverage(quantity)
        partial = np.flatnonzero((covered > 0) & (covered < 1))
        if partial.size:
            out.append(f"{partial.size} groups have a covariance of only a part of their range (the smallest, "
                       f"{100 * covered[partial].min():.3g} %): not given")
        if not self.recommended(quantity):
            largest, count = source.largest_correlation(quantity)
            out.append(f"{count} entries of the covariance that the evaluation states are larger than its variances allow "
                       f"(a correlation of up to {largest:.3g}): not recommended")
        low, high = self.eigenvalues(quantity)
        if low < -ROUNDING * abs(high):
            out.append(f"the matrix is not positive semidefinite (eigenvalues from {low:.3g} to {high:.3g}): given as it is")
        out += source.closure_notes(quantity, self) if source.stated.sums.get(quantity) else []
        return tuple(out)


def _notes(stated: Stated, has: Callable):
    """What there is to know before any average is taken."""
    for total, members in stated.members.items():
        yield f"{', '.join(f'MT{m}' for m in members)}: no covariance of their own, only that of their sum, MT{total}"
    if stated.other_materials:
        yield f"{len(stated.other_materials)} covariances with other materials are not given"
    for quantity in stated.quantities:
        if not has(quantity):
            yield f"{quantity}: the evaluation states its covariance and does not have the quantity itself"
    for (a, b), reasons in stated.rejected.items():
        yield from reasons


def interval_covariance(run, temperature: float) -> IntervalCovariance:
    """The :class:`IntervalCovariance` of a :class:`~kika.endf.process.EndfProcessing` at one of its temperatures."""
    from .interval_statements import statements_of_suite, statements_of_tape

    path = str(run.reconstruction.path)
    if run.source_format == "gnds":
        import kika
        evaluation = kika.read(path, format="gnds")
        stated, resonances = statements_of_suite(evaluation), getattr(evaluation.covarianceSuite, "parameterCovariances", ())
    else:
        from .read_endf import read_endf
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"MF\d+ not found")
            tape = read_endf(path, mf_numbers=[1, 31, 33, 40])
        stated, evaluation = statements_of_tape(tape), run.reconstruction.suite
        resonances = bool((tape.mf[1].mt[451].directory["MF"] == 32).any())
    sections, made = run.cross_sections(temperature), {}

    def table(quantity):
        if quantity in NU:
            return function_table(nu_form(evaluation, _KINDS[quantity]), evaluation_range)
        if not isinstance(quantity, str):
            return (*sections[quantity][:2], LINLIN)
        if not made:
            work = run._shared_suite(category="covariance-failed")[0]
            made.update({p.label: t for p, t in zip(work.productions, heated_productions(
                work, temperature, sections, thnmax=run.plan.thnmax, thinning=run.plan.thinning))})
        if isinstance(made.get(quantity, ""), str):
            raise KeyError(quantity)
        return (*made[quantity][:2], LINLIN)

    evaluation_range = np.array([1.0e-5, max(x[-1] for x, _ in (t[:2] for t in sections.values()))])
    notes = ["the evaluation has a covariance of its resonance parameters (File 32) too, which is not in these values"] if resonances else []
    return IntervalCovariance(stated, table, temperature, notes)
