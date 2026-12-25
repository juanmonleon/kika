"""How far the heat of a two-body reaction is from the angular distribution its evaluation states."""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from kika.algebra import LINLIN, integral

from .heating import _readHeld
from .heating_ledger import _cosineOnGrid, _isFlat, _meanCosine, _regions

__all__ = ["CosineCheck"]


def _stated(table):
    """``(mean cosine, that with the negative part removed, negative part over the whole)`` of one distribution."""
    from numpy.polynomial import Legendre

    from kika.nuclear_data.model import Interpolation

    from .tabulation.angular import _legendreMoments

    c = getattr(table, "coefficients", None)
    if c is None:
        if not _isFlat(table) and getattr(table, "interpolation", Interpolation.linlin) != Interpolation.linlin:
            return None
        mean = _meanCosine(table)
        return mean, mean, 0.0
    c = np.asarray(c, dtype=float)
    mean = c[1] / c[0] if len(c) > 1 else 0.0
    positive = float(_legendreMoments(c, "clip")[0])
    if abs(positive - mean) < 1e-12:
        return mean, positive, 0.0
    law = Legendre(c / c[0] * (2 * np.arange(len(c)) + 1) / 2)
    x = np.linspace(-1.0, 1.0, 4001)
    return mean, positive, float(-integral(x, np.minimum(law(x), 0.0), LINLIN))


class CosineCheck:
    """Adds up, over the two-body reactions, what their tables move MT301 from the stated distributions."""

    def __init__(self, grid, kept: Optional[dict] = None):
        self.grid, self.kept = grid, {} if kept is None else kept
        self.apart, self.clipped = np.zeros(len(grid)), np.zeros(len(grid))
        self.negative: List[str] = []

    def add(self, mt, cross, slope, stated, table) -> None:
        """``slope`` is the recoil (eV) lost per unit of mean cosine; the forms are the evaluation's and the table's."""
        if stated is None or type(stated).__name__ == "Isotropic2d":
            return
        key = ("stated cosines", id(stated))
        if key not in self.kept:
            regions = [(np.array([float(t.outerDomainValue) for t in tables]), [_stated(t) for t in tables], flat)
                       for tables, flat, _ in _regions(stated)]
            self.kept[key] = regions, stated  # the object too: the key has its id
        regions = self.kept[key][0]
        if any(value is None for _, values, _ in regions for value in values):
            return
        ours = _cosineOnGrid(table, self.grid)
        for number, (energies, values, flat) in enumerate(regions):
            mean, positive, lost = np.array(values).T
            on = ((self.grid >= energies[0]) | (number == 0)) & ((self.grid < energies[-1]) | (number == len(regions) - 1))
            left = np.clip(np.searchsorted(energies, self.grid[on], side="right") - 1, 0, len(energies) - 1)
            right = left if flat else np.minimum(left + 1, len(energies) - 1)

            def read(column):
                return _readHeld(energies, column, self.grid[on], flat)

            weight = np.where(cross[on] > 0, cross[on] * slope[on], 0.0)
            self.apart[on] += weight * (ours[on] - read(positive))
            self.clipped[on] += weight * np.where((lost[left] > 0) | (lost[right] > 0), read(positive) - read(mean), 0.0)
            if np.any(lost > 0):
                where = energies[lost > 0]
                self.negative.append(f"MT{mt} at {len(where)} energies from {where[0]:g} to {where[-1]:g} eV "
                                     f"(up to {lost.max():.1e} of the distribution)")

    def notes(self, kerma, tolerance) -> List[str]:
        """``kerma`` is MT301 in eV·b with every target at rest."""
        def largest(values):
            error = np.divide(np.abs(values), np.abs(kerma), out=np.zeros(len(kerma)), where=kerma != 0)
            i = int(np.argmax(error))
            return error[i], f"{error[i]:.1e} of MT301 at {self.grid[i]:g} eV"

        out = []
        size, text = largest(self.apart)
        if size > tolerance:
            out.append(f"the tables of angular distributions move the heat of the two-body reactions by up to {text}")
        if self.negative:
            out.append("the evaluation's angular distribution is negative: " + "; ".join(self.negative)
                       + f"; the heat is that of its positive part, as sampled in transport, up to {largest(self.clipped)[1]} "
                         "from the one of its first Legendre coefficient")
        return out
