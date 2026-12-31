"""Every covariance that an evaluation gives of a nuclide, as one matrix."""
from __future__ import annotations

from typing import Hashable, Optional, Sequence, Tuple

import numpy as np

from ..processing.covariances import PairState
from ..processing.covariances.angular import AngularTables
from .angular_covariance import AngularContribution, AngularCovariance, _read, _zaid
from .interval_covariance import stated_and_tables

__all__ = ["NuclideContribution", "NuclideCovariance"]


def nuclide_covariance(run, temperature: float) -> "NuclideCovariance":
    """What :meth:`~kika.endf.EndfProcessing.nuclide_covariance` gives."""
    stated, table, _ = stated_and_tables(run, temperature, productions=True)
    distributions, unread = _read(run, stated)
    return NuclideCovariance(stated, table, temperature, run.resonance_covariance(), AngularTables(distributions), unread, _zaid(run.reconstruction.suite))


class NuclideCovariance(AngularCovariance):
    """The covariances of every quantity of an evaluation, at one temperature.

    Returned by :meth:`~kika.endf.EndfProcessing.nuclide_covariance`.

    Parameters
    ----------
    stated, table, temperature, resonances, angular, notes, zaid
        Set by :meth:`~kika.endf.EndfProcessing.nuclide_covariance`; not meant to be given by hand.

    Attributes
    ----------
    quantities : tuple
        What has a covariance: the MT number of a cross section or of the neutrons per fission (452, 455, 456),
        the label of a production (``"MT102 Ag110_e1"``), or the ``(MT, order)`` of a Legendre coefficient.
    cross_sections, productions, coefficients : tuple
        The quantities of each kind.
    """

    def __init__(self, stated, table, temperature, resonances, angular: AngularTables, notes=(), zaid: int = 0):
        super().__init__(stated, table, temperature, resonances, angular, notes, zaid)
        self.productions = tuple(q for q in stated.quantities if isinstance(q, str))
        self.quantities = (*self.cross_sections, *self.productions, *self.coefficients)

    def _answer(self, averages) -> "NuclideContribution":
        return NuclideContribution(self, averages)


class NuclideContribution(AngularContribution):
    """The covariances of the averages of every quantity of a nuclide.

    Returned by :meth:`NuclideCovariance.groups` and :meth:`NuclideCovariance.intervals`. Its methods take any of
    the ``quantities`` of :class:`NuclideCovariance`.
    """

    def _known(self, quantity):
        if quantity in self._source.productions:
            return quantity
        return super()._known(quantity)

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
            The matrix, with a block of groups for each quantity on each side, and the
            :class:`~kika.processing.covariances.PairState` of every entry. ``nan`` where nothing is given.
        """
        names, size = tuple(self.quantities if quantities is None else quantities), self.edges.size - 1
        out, state = np.empty((len(names) * size,) * 2), np.empty((len(names) * size,) * 2, dtype=np.int8)
        for i, one in enumerate(names):
            for j, other in enumerate(names[i:], i):
                at = slice(i * size, (i + 1) * size), slice(j * size, (j + 1) * size)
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
