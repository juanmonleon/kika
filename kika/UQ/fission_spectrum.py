"""A sensitivity to the spectrum of fission, shared out between the incident ranges whose covariance an evaluation gives."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

__all__ = ["SpectrumParts", "SpectrumRanges", "ranges_of"]

#: Part of the fissions that may have no covariance without a mark.
NEGLIGIBLE = 1.0e-8
CONVERGED, LARGEST_COUNT = 1.0e-12, 500


@dataclass(frozen=True)
class SpectrumParts:
    """What each range has of a sensitivity to the spectrum.

    Attributes
    ----------
    born : ndarray
        The part of the fission neutrons of the system that each range makes.
    fractions : ndarray
        A row per range: the part of the sensitivity of every outgoing group that is to the spectrum of the range.
    outside : float
        The part of the importance of the fission neutrons born where the evaluation gives no covariance.
    """

    born: np.ndarray
    fractions: np.ndarray
    outside: float


@dataclass(frozen=True)
class SpectrumRanges:
    """The spectra of fission that have a covariance, one per range of incident energy, in the groups of a sensitivity.

    Attributes
    ----------
    limits : tuple of (float, float)
        The ranges, in eV.
    probabilities : ndarray
        A row per range, a column per outgoing group.
    relative : tuple of ndarray
        The relative covariance of each row, ``nan`` where it is not given.
    shares : ndarray
        The part of the fission neutrons of every incident group that each range has, a row per group.
    edges : ndarray
        The groups, in eV.
    """

    limits: Tuple[Tuple[float, float], ...]
    probabilities: np.ndarray
    relative: Tuple[np.ndarray, ...]
    shares: np.ndarray
    edges: np.ndarray

    @property
    def cut(self) -> np.ndarray:
        """The groups that are in more than one range."""
        return np.flatnonzero((self.shares > NEGLIGIBLE).sum(axis=1) > 1)

    def parts(self, sensitivity: np.ndarray, neutrons: Optional[np.ndarray], shares: Optional[np.ndarray] = None) -> SpectrumParts:
        """Share out a sensitivity.

        Parameters
        ----------
        sensitivity : ndarray
            To the spectrum of the system, by outgoing group.
        neutrons : ndarray or None
            To the neutrons per fission, by incident group. It says how much each group counts, and is not needed if
            there is only one range and it has every group.
        shares : ndarray, optional
            In the place of ``shares``.

        Returns
        -------
        SpectrumParts

        Raises
        ------
        ValueError
            If *neutrons* is needed and is None or does not say how much each range counts, or the parts are not found.
        """
        shares, count = self.shares if shares is None else shares, len(self.limits)
        if count == 1 and np.all(shares > 1 - NEGLIGIBLE):
            return SpectrumParts(np.ones(1), np.ones((1, len(sensitivity))), 0.0)
        if neutrons is None:
            raise ValueError("the evaluation gives the covariance by range of incident energy, and the profile has no sensitivity to the "
                             "neutrons per fission (MT 452 or 456), which says how much each range counts")
        whole = float(np.sum(neutrons))
        weighed = neutrons @ shares / whole if whole else np.full(count, np.nan)
        if not np.all(weighed >= 0) or not weighed.sum() > 0:
            raise ValueError("the sensitivity to the neutrons per fission does not say how much each range of incident energy counts")
        # S(E') = sum over r of born_r chi_r(E') importance(E'), but for a constant times the spectrum when S is constrained.
        constant, born = whole - float(np.sum(sensitivity)), weighed / weighed.sum()
        for _ in range(LARGEST_COUNT):
            spectrum = born @ self.probabilities
            importance = constant + np.divide(sensitivity, spectrum, out=np.zeros_like(spectrum), where=spectrum > 0)
            value = self.probabilities @ importance / whole
            if not np.all(value[weighed > 0] > 0):
                break
            new = np.divide(weighed, value, out=np.zeros(count), where=weighed > 0)
            new /= new.sum()
            done, born = np.max(np.abs(new - born)) < CONVERGED, new
            if done:
                spectrum = born @ self.probabilities
                fractions = np.divide(born[:, None] * self.probabilities, spectrum, out=np.repeat(born[:, None], len(spectrum), axis=1), where=spectrum > 0)
                return SpectrumParts(born, fractions, max(0.0, 1 - float(weighed.sum())))
        raise ValueError("the importance of the neutrons born in each range of incident energy is not found from the sensitivities to the spectrum and to "
                         "the neutrons per fission")

    def deviations(self, sensitivity: np.ndarray, parts: SpectrumParts) -> np.ndarray:
        """The standard deviation that each range alone gives to the response, leaving out what is not given."""
        each = parts.fractions * sensitivity
        return np.sqrt([max(float(s @ np.nan_to_num(c) @ s), 0.0) for s, c in zip(each, self.relative)])

    def note(self, sensitivity: np.ndarray, neutrons: Optional[np.ndarray], parts: SpectrumParts) -> str:
        """How much each range counts, and what the groups that are in more than one leave open."""
        out = "shared out between the ranges of incident energy of its covariance: " + ", ".join(
            f"{100 * p:.3g} % from {low:g} to {high:g} eV" for p, (low, high) in zip(parts.born, self.limits) if p >= 5e-4)
        if parts.outside > NEGLIGIBLE:
            out += f"; {100 * parts.outside:.2g} % is to fissions whose spectrum has no covariance"
        if not self.cut.size:
            return out
        found = []
        for side in (0, 1):
            shares = self.shares.copy()
            for g in self.cut:
                inside = np.flatnonzero(shares[g] > NEGLIGIBLE)[[0, -1]]
                total, shares[g] = shares[g].sum(), 0.0
                shares[g, inside[side]] = total
            found.append(self.deviations(sensitivity, self.parts(sensitivity, neutrons, shares)))
        alone, together = ([f(x) for x in found] for f in (np.linalg.norm, np.sum))
        groups = ", ".join(f"{self.edges[g]:.4g} to {self.edges[g + 1]:.4g}" for g in self.cut)
        return out + (f"; the flux of the groups shares those from {groups} eV, which are in more than one range: with all of them in the lower one or in the upper one, "
                      f"the spectrum alone gives {min(alone):.4g} to {max(alone):.4g} if the ranges are not correlated, and {min(together):.4g} to {max(together):.4g} if they move together")


def ranges_of(given) -> SpectrumRanges:
    """Those of the matrix of a nuclide, a :class:`~kika.endf.nuclide_covariance.NuclideContribution`, in its own groups."""
    source, edges, weight = given._source.spectrum_covariance, given.edges, given._averages.weight
    limits = [(max(low, edges[0]), min(high, edges[-1])) for low, high, *_ in source._known(18)]
    kept = [r for r, (low, high) in enumerate(limits) if low < high]
    shares = source.groups(edges, weight).shares(18)[:, kept]
    shares = np.where(np.isfinite(shares), shares, 0.0)
    probabilities, relative = [], []
    for r in kept:
        one = source.groups(edges, weight, np.array(limits[r]))
        average, absolute = one.average(18)[0], one.covariance(18)
        scale = np.outer(average, average)
        probabilities.append(np.nan_to_num(average))
        relative.append(np.divide(absolute, scale, out=np.where(absolute == 0.0, 0.0, np.nan), where=scale != 0.0))
    return SpectrumRanges(tuple(limits[r] for r in kept), np.array(probabilities), tuple(relative), shares, edges)
