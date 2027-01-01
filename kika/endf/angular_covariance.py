"""The covariances of the Legendre coefficients of a processing run (File 34)."""
from __future__ import annotations

import re
import warnings
from typing import Dict, Hashable, List, Optional, Tuple

import numpy as np

import kika
from kika.nuclear_data.model import Mixed

from ..cov.multigroup import MultigroupLegendreCovariance
from ..processing.covariances.angular import CENTER, LAB, AngularAverages, AngularDistribution, AngularTables
from ..processing.covariances.contribution import CORRELATION, ROUNDING, IntervalContribution
from ..processing.covariances.intervals import IntervalState
from ..processing.groups import Weight
from ..processing.groups.integrals import on_the_ends
from .cross_section_covariance import CombinedContribution, CombinedCovariance
from .group_averages import GroupAverages
from .group_laws import cosines
from .interval_covariance import stated_and_tables
from .interval_statements import _form

__all__ = ["AngularContribution", "AngularCovariance"]

_FRAMES = {1: LAB, 2: CENTER}
_SHORT = {LAB: "LAB", CENTER: "CM"}


def angular_covariance(run, temperature: float) -> "AngularCovariance":
    """What :meth:`~kika.endf.EndfProcessing.angular_covariance` gives."""
    stated, table, _ = stated_and_tables(run, temperature)
    distributions, reasons = _read(run, stated)
    return AngularCovariance(stated, table, temperature, run.resonance_covariance(), AngularTables(distributions), reasons, _zaid(run.reconstruction.suite))


def _zaid(suite) -> int:
    from ..hdf5.processing import metastableIndex

    target, state = suite.PoPs[suite.target], metastableIndex(suite)
    return 1000 * int(target.Z) + int(target.A) + (300 + 100 * state if state else 0)


def _of_tape(run):
    """Every block of File 34 of a tape, ``(MT, order, other MT, order, frame, name, form, record, other material)``, and what is not read."""
    from .model_adapter.covariances import _recordForm
    from .read_endf import read_endf

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"MF\d+ not found")
        file = read_endf(str(run.reconstruction.path), mf_numbers=[1, 34]).mf.get(34)
    blocks = []
    for mt, section in sorted(getattr(file, "mt", {}).items()):
        for sub in section._subsections:
            other = int(sub.mat1 or 0) if int(sub.mat1 or 0) not in (0, int(section._mat or 0)) else None
            for block in sub.sub_subsections:
                for record in block.records:
                    blocks.append((int(mt), int(block.l), int(sub.mt1), int(block.l1), _FRAMES.get(int(block.lct)),
                                   f"MF34/MT{int(mt)}", lambda record=record: _recordForm(record), record, other))
    return blocks, [f"MF34/MT{mt} cannot be read: {why}" for mt, why in (getattr(file, "parse_errors", None) or {}).items()]


def _of_suite(run):
    """The same of an evaluation in GNDS."""
    covariances, blocks = kika.read(str(run.reconstruction.path), format="gnds").covarianceSuite, []
    for section in covariances.covarianceSections if covariances is not None else ():
        row, column = section.rowData, section.columnData or section.rowData
        (mf, mt), (_, other_mt) = (map(int, re.split("[/,]", str(link.ENDF_MFMT or "0,0"))) for link in (row, column))
        if mf == 34:
            parts = section.form.components if isinstance(section.form, Mixed) else [section.form]
            blocks += [(mt, int(row.legendreOrder), other_mt, int(column.legendreOrder), form.productFrame if form.productFrame in (LAB, CENTER) else None,
                        section.label, lambda form=form: form, None, column.otherEvaluation) for form in parts]
    return blocks, []


def _read(run, stated) -> Tuple[Dict[int, AngularDistribution], List[str]]:
    """Add File 34 to what is *stated*; the distributions it is about, and what is not read."""
    found, unread = (_of_suite if run.source_format == "gnds" else _of_tape)(run)
    averages = GroupAverages(run._shared_suite(category="covariance-failed")[0], {}, [1.0, 2.0], Weight.constant()) if found else None
    out = {}
    for mt in dict.fromkeys(block[0] for block in found):
        blocks = [block for block in found if block[0] == mt]
        try:
            reaction, ((product, _),) = averages._emitted(mt, "n")
            given = cosines(averages._form(reaction, product), f"MT{mt}")
        except (KeyError, ValueError) as error:
            unread.append(f"MF34/MT{mt}: its distribution is not one that has coefficients here ({error})")
            continue
        frames = {block[4] or given.frame for block in blocks}
        if len(frames) != 1 or (given.frame == LAB and frames != {LAB}):
            unread.append(f"MF34/MT{mt}: the frame of its covariances is not one")
            continue
        frame, = frames
        orders = set()
        for _, l, other_mt, other_l, _, name, form, record, other in blocks:
            if other is not None:
                stated.other_materials.append((mt, other, other_mt))
                continue
            row, column = ((q, order, frame) if order else q for q, order in ((mt, l), (other_mt, other_l)))
            if not l and not other_l:
                continue
            name += f" of order {l}" + ("" if row == column else f" with MT{other_mt} of order {other_l}")
            try:
                form = form()
                if not (l and other_l) and not form.isRelative:
                    raise ValueError("an absolute covariance with the cross section is not supported")
                _form(stated, row, column, form, name, record)
            except ValueError as error:
                stated.reject(row, column, f"{name}: {error}")
            if row == column:
                orders.add(l)
        out[mt] = AngularDistribution(given, averages._two_body(reaction, product), frame, tuple(sorted(orders)))
    return out, unread


def _name(quantity) -> str:
    return f"the coefficient {quantity[1]} of MT{quantity[0]}"


class AngularCovariance(CombinedCovariance):
    """The covariances of the Legendre coefficients of an evaluation, at one temperature.

    Returned by :meth:`~kika.endf.EndfProcessing.angular_covariance`.

    Parameters
    ----------
    stated, table, temperature, resonances, angular, notes, zaid
        Set by :meth:`~kika.endf.EndfProcessing.angular_covariance`; not meant to be given by hand.

    Attributes
    ----------
    quantities : tuple of (int, int)
        The ``(MT, order)`` with a covariance.
    frames : dict
        ``{MT: frame}`` in which the evaluation states them, ``"lab"`` or ``"centerOfMass"``.
    notes : tuple of str
        What is not read of File 34.
    zaid : int
        Of the target, ``1000 Z + A``, plus 300 and 100 per level if it is metastable.
    """

    def __init__(self, stated, table, temperature, resonances, angular: AngularTables, notes=(), zaid: int = 0):
        super().__init__(stated, lambda q: angular.table(q) if isinstance(q, tuple) else table(q), temperature, resonances)
        self.cross_sections = self.quantities
        self.angular, self.notes, self.zaid, self._joint = angular, tuple(notes), zaid, {}
        self.quantities = self.coefficients = tuple((mt, l) for mt, d in angular.distributions.items() for l in d.orders)
        self.frames = {mt: d.stated for mt, d in angular.distributions.items()}

    def _inside(self, quantity, frame=None):
        """``(MT, order)`` with its frame, that of the evaluation without one."""
        if not isinstance(quantity, tuple) or len(quantity) != 2:
            return quantity
        distribution = self.angular.distributions.get(quantity[0])
        if distribution is None:
            raise KeyError(f"the evaluation states no covariance of {_name(quantity)}")
        return (*quantity, frame if frame in distribution.frames else distribution.stated)

    def groups(self, edges, weight: Weight, frame: Optional[str] = None) -> "AngularContribution":
        """The covariances of the coefficients averaged over groups.

        Parameters
        ----------
        edges : str or array_like
            A structure of ``kika.energy_grids.grids`` by its name (``"VITAMINJ175"``), or its bounds in eV, increasing.
        weight : Weight
            The flux. A coefficient is averaged over the reaction rate.
        frame : {None, "lab", "centerOfMass"}
            Where the cosine is measured; None leaves each reaction in the frame of its covariances. A coefficient of
            the other frame takes the covariances of the orders that the evaluation gives (see
            :meth:`AngularContribution.missing`), and is not given if the evaluation has none of its own order.

        Returns
        -------
        AngularContribution

        Raises
        ------
        ValueError
            If a reaction cannot be given in *frame*.
        """
        if frame is not None:
            for mt, distribution in self.angular.distributions.items():
                if frame not in distribution.frames:
                    raise ValueError(f"the coefficients of MT{mt} cannot be given in the frame {frame!r}: only in {distribution.frames}")
        edges, rounded = on_the_ends(edges, self.stated.ends)
        out = self._while_held(weight, (edges.tobytes(), rounded, frame, self._also_asked()), lambda: self._answer(self._averages(edges, weight, self._weighing, by_rate=True)))
        out.frame, out.rounded = frame, rounded
        return out

    def _also_asked(self) -> tuple:
        return ()

    def _averages(self, edges, weight, rate=lambda quantity: None, negligible=0.0, by_rate=False):
        return AngularAverages(self.stated, self.table, edges, weight, self.angular, by_rate, negligible, self._beside, self._checked, rate)

    def _answer(self, averages) -> "AngularContribution":
        return AngularContribution(self, averages)

    def intervals(self, quantity: Hashable, other: Optional[Hashable] = None) -> "AngularContribution":
        """The covariances of one coefficient, or of two, on the energies where the evaluation states them.

        The averages take a constant flux and no cross section, so that the numbers of the file come back.

        Parameters
        ----------
        quantity, other : tuple of (int, int)
            Two of ``quantities``, or one.

        Returns
        -------
        AngularContribution
            In the frame of the evaluation.

        Raises
        ------
        KeyError
            The evaluation states nothing of the two that is read.
        """
        return super().intervals(self._inside(quantity), None if other is None else self._inside(other))

    def joint(self, mt: int) -> Tuple["AngularContribution", np.ndarray]:
        """The covariance of all the orders of a reaction, one after another, on every energy where one is stated.

        Parameters
        ----------
        mt : int

        Returns
        -------
        tuple of (AngularContribution, ndarray)
            The matrix has ``len(orders)`` blocks of groups on each side.
        """
        if mt not in self._joint:
            distribution = self.angular.distributions[mt]
            names = [(mt, l, distribution.stated) for l in distribution.orders]
            edges = np.unique(np.concatenate([m for q in names for m in self.stated.meshes(q)]))
            given = self._answer(self._averages(edges, Weight.constant()))
            size = edges.size - 1
            out = np.empty((len(names) * size,) * 2)
            for i, p in enumerate(names):
                for j, q in enumerate(names[i:], i):
                    block = given.covariance(p, q)
                    out[i * size:(i + 1) * size, j * size:(j + 1) * size] = block
                    out[j * size:(j + 1) * size, i * size:(i + 1) * size] = block.T
            self._joint[mt] = given, out
        return self._joint[mt]

    def largest_correlation(self, quantity: Hashable) -> Tuple[float, int]:
        """The largest correlation, without its sign, that the evaluation states of a coefficient, and how many are above one.

        Parameters
        ----------
        quantity : tuple of (int, int)
            One of ``quantities``.

        Returns
        -------
        tuple of (float, int)
            With itself and with the other orders of the reaction; infinite for a covariance where a variance is zero.
        """
        if not isinstance(quantity, tuple):
            return super().largest_correlation(quantity)
        mt, order = quantity[:2]
        if quantity[:2] not in self._largest:
            given, matrix = self.joint(mt)
            size, variance = given.edges.size - 1, np.diag(matrix)
            at = self.angular.distributions[mt].orders.index(order) * size
            rows, by = matrix[at:at + size].copy(), np.sqrt(np.outer(abs(variance[at:at + size]), abs(variance)))
            rows[np.arange(size), at + np.arange(size)] = 0.0
            with np.errstate(invalid="ignore", divide="ignore"):
                found = np.where(np.nan_to_num(rows) != 0, abs(rows) / by, 0.0)
            self._largest[quantity[:2]] = float(found.max(initial=0.0)), int(np.sum(found > 1 + CORRELATION))
        return self._largest[quantity[:2]]

    def impossible_variances(self, quantity: Tuple[int, int]) -> Tuple[int, float]:
        """How many variances of a coefficient, as the evaluation states them, are negative or larger than its bounds allow.

        A coefficient is the mean of a Legendre polynomial, which goes from its smallest value *m* to 1, so its variance
        cannot pass ``(1 - a)(a - m)``.

        Parameters
        ----------
        quantity : tuple of (int, int)
            One of ``quantities``.

        Returns
        -------
        tuple of (int, float)
            The number, and the largest variance over its limit.
        """
        mt, order = quantity[:2]
        given, matrix = self.joint(mt)
        size = given.edges.size - 1
        at = self.angular.distributions[mt].orders.index(order) * size
        variance, a = np.diag(matrix)[at:at + size], given.average((mt, order))
        lowest = np.polynomial.legendre.legval(np.linspace(-1, 1, 200 * order + 1), np.eye(order + 1)[order]).min()
        limit = (1 - a) * (a - lowest)
        there = np.isfinite(variance) & np.isfinite(limit) & (limit > 0)
        over = np.divide(variance, limit, out=np.zeros(size), where=there)
        return int(np.sum((over > 1 + CORRELATION) | (there & (variance < 0)))), float(over.max(initial=0.0))


class AngularContribution(CombinedContribution):
    """The covariances of averaged Legendre coefficients.

    Returned by :meth:`AngularCovariance.groups` and :meth:`AngularCovariance.intervals`. Its methods take
    ``(MT, order)``; the second quantity of a covariance can be the MT number of a cross section too.

    The deviation of a coefficient averaged over the reaction rate has two parts: ``"own"``, that of the
    coefficient, and ``"weight"``, that of the cross section that weighs it (Files 33 and 32).

    Attributes
    ----------
    frame : str or None
        As in :meth:`AngularCovariance.groups`.
    """

    frame = None

    def _inside(self, quantity):
        return self._source._inside(quantity, self.frame)

    def _known(self, quantity):
        if isinstance(quantity, tuple):
            if quantity[:2] not in self.quantities:
                raise KeyError(f"the evaluation states no covariance of {_name(quantity)}")
            return self._inside(quantity)
        if quantity not in self._source.cross_sections:
            raise KeyError(f"the evaluation states no covariance of {quantity}")
        return quantity

    def _weighed(self):
        averages = self._averages
        if not averages._by_rate:
            return []
        by_reaction = {}
        for q in map(self._inside, self._source.coefficients):
            if averages.table(q[0]) is not None:
                by_reaction.setdefault(q[0], []).append(q)
        return super()._weighed() + [(names, averages.angular.together(names)) for names in by_reaction.values()]

    @property
    def _sections(self):
        return self._source.cross_sections

    def _moves(self, quantity, part):
        if isinstance(quantity, tuple) and not self._averages._by_rate:
            return False
        return super()._moves(quantity, part)

    def missing(self, quantity: Tuple[int, int]) -> np.ndarray:
        """The part of each averaged coefficient that comes from orders without a covariance.

        Parameters
        ----------
        quantity : tuple of (int, int)
            One of ``quantities``.

        Returns
        -------
        ndarray
            From 0 to 1, per group, of the sum over orders without signs; zero in the frame of the evaluation. It is
            not a bound of what the covariance lacks.
        """
        return self._averages.missing(self._known(quantity))

    def _outside(self, quantity):
        return quantity[:2] if isinstance(quantity, tuple) else quantity

    def _states(self, one, other):
        # What is stated of a coefficient is in the frame of the evaluation.
        return super()._states(*((*q[:2], self._source.frames[q[0]]) if isinstance(q, tuple) else q for q in (one, other)))

    def stated_between(self, quantity: Hashable, other: Hashable) -> bool:
        pair = [self._inside(q) for q in (quantity, other)]
        own = [(*q[:2], self._source.frames[q[0]]) for q in pair if isinstance(q, tuple)]
        if len(own) == 2 and own[0] != own[1] and (self._source.stated.reasons(*own) or not self._source.stated.between(*own)):
            return False
        return super().stated_between(*pair)

    def recommended(self, quantity: Hashable) -> bool:
        """Whether the covariance of a coefficient can be used as it is given.

        Parameters
        ----------
        quantity : tuple of (int, int)
            One of ``quantities``.

        Returns
        -------
        bool
            False if the evaluation states a variance that no distribution has, or a covariance larger than the two
            variances allow, on its own energies; or if a matrix of the resonance parameters is wrong in itself.
        """
        quantity = self._known(quantity)
        return super().recommended(quantity) and not (isinstance(quantity, tuple) and self._source.impossible_variances(quantity)[0])

    def to_multigroup(self) -> MultigroupLegendreCovariance:
        """The covariances of every coefficient as one object, for the plots and :mod:`kika.UQ`.

        Returns
        -------
        ~kika.cov.multigroup.MultigroupLegendreCovariance
            A block per pair of coefficients whose covariance the evaluation states, with both parts of the deviation.
            Values not given are ``nan``. Covariances with a cross section have no place in it.
        """
        out = MultigroupLegendreCovariance(energy_grid=self.edges.copy(), weighting_function=f"{self._averages.weight.name} (sigma-weighted)")
        coefficients = self._source.coefficients
        frames = {q: _SHORT[self._inside(q)[2]] for q in coefficients}
        for i, one in enumerate(coefficients):
            for other in coefficients[i:]:
                if self.stated_between(one, other):
                    out.add_matrix(self._source.zaid, *one, self._source.zaid, *other, self.relative_covariance(one, other),
                                   self.covariance(one, other), self.average(one), self.average(other), frames[one])
        return out

    def _matrix_notes(self, quantity):
        out = super()._matrix_notes(quantity)
        if not isinstance(quantity, tuple):
            return out
        count, largest = self._source.impossible_variances(quantity)
        if count:
            out.append(f"{count} variances that the evaluation states are negative or larger than any distribution allows "
                       f"(up to {largest:.3g} times): not recommended")
        matrix = self._source.joint(quantity[0])[1]
        good = np.isfinite(np.diag(matrix))
        found = np.linalg.eigvalsh(matrix[np.ix_(good, good)]) if good.any() else np.zeros(1)
        if found[0] < -ROUNDING * abs(found[-1]):
            out.append(f"the matrix of all the orders of MT{quantity[0]} together is not positive semidefinite "
                       f"(eigenvalues from {found[0]:.3g} to {found[-1]:.3g}): given as it is")
        if self._averages._elsewhere(quantity):
            share = self.missing(quantity)[self.state(quantity, "own") == IntervalState.GIVEN]
            if share.size and share.max() > 0:
                out.append(f"up to {100 * share.max():.2g} % of it comes from orders without a covariance, which are left out")
        return out
