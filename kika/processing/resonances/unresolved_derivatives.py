"""Relative derivatives of the infinitely dilute unresolved cross sections.

With independent chi-squared widths of means m and degrees of freedom nu,

    <Gn Gc / G> = m_n m_c (1 + 2 delta_nc / nu_n) int_0^inf exp(-s F) prod_j (1 + 2 s m_j / nu_j)^-a_j ds,

F being the sum of the fixed widths (nu = 0) and a_j = nu_j / 2 + delta_jn + delta_jc. The
derivative with respect to ln m_j is an integral of the same kind. In t = ln s the integrand is
analytic for |Im t| < pi / 2 and decays at both ends, so the trapezoidal rule converges
geometrically and one set of nodes gives the averages and all their derivatives.
"""
from copy import copy
from dataclasses import dataclass

import numpy as np

from .channel_functions import neutral_channel_functions
from .derivative_checks import check_averages, check_unresolved
from .unresolved import prepare_unresolved, with_competition_opened

__all__ = ["AverageParameter", "UnresolvedDerivatives", "prepare_unresolved_derivatives"]

_NAMES = ("D", "GN0", "GG", "GF", "GX")
_STEP = 0.2


@dataclass(frozen=True)
class AverageParameter:
    """One average parameter of an unresolved region, a member of ``UnresolvedDerivatives.parameters``.

    Attributes
    ----------
    l : int
        Orbital momentum of its sequence of levels.
    j : float
        Total spin of the sequence.
    name : str
        ``D`` (mean level spacing) or ``GN0``, ``GG``, ``GF``, ``GX`` (mean neutron, capture,
        fission and competitive width; the neutron one as listed, reduced in ENDF).
    """
    l: int
    j: float
    name: str


def width_product_derivatives(means, degrees):
    """The averages <Gn Gc / G> and their derivatives with respect to the logarithm of each mean width.

    Parameters
    ----------
    means
        ``[energy, channel]`` mean widths, the entrance channel first; a channel of mean zero is closed.
    degrees
        Degrees of freedom of each channel; zero is a fixed width.

    Returns
    -------
    products : numpy.ndarray
        ``[energy, c]``, in the unit of *means*.
    derivatives : numpy.ndarray
        ``[energy, c, j]``.
    """
    means, degrees = np.asarray(means, dtype=float), np.asarray(degrees, dtype=float)
    count = means.shape[1]
    products, derivatives = np.zeros_like(means), np.zeros((len(means), count, count))
    rows = np.flatnonzero(means[:, 0] > 0)
    if not len(rows):
        return products, derivatives
    scale = means[rows].max(axis=1)
    m = means[rows] / scale[:, None]
    fluctuating = degrees > 0
    theta = np.where(fluctuating, 2 * m / np.where(fluctuating, degrees, 1.), 0.)
    # exp(-40) is below the rounding of the sum at both ends: the integrand goes as exp(t) at the
    # lower one and falls faster than exp(-t) once every open channel has saturated.
    top = 40 + max(0., -np.log(np.min(theta[theta > 0], initial=1.)))
    t = np.arange(-42., top + _STEP, _STEP)
    s = np.exp(t)
    fixed = np.where(fluctuating, 0., m).sum(axis=1)
    grown = theta[:, :, None] * s
    logs = np.log1p(grown)
    share = np.where(fluctuating[None, :, None], grown / (1 + grown), m[:, :, None] * s)
    base = t - np.minimum(fixed[:, None] * s, 700.) - np.einsum("j,ejt->et", degrees / 2, logs) - logs[:, 0]
    for c in range(count):
        opened = m[:, c] > 0
        weight = np.exp(base - logs[:, c])
        integral = weight.sum(axis=1)
        rise = 1 + 2 / degrees[0] if c == 0 and fluctuating[0] else 1.
        value = np.where(opened, m[:, 0] * m[:, c] * rise * integral * _STEP * scale, 0.)
        products[rows, c] = value
        for j in range(count):
            power = np.where(fluctuating[j], degrees[j] / 2 + (j == 0) + (j == c), 1.)
            moved = (j == 0) + (j == c) - power * np.einsum("et,et->e", weight, share[:, j]) / integral
            derivatives[rows, c, j] = value * moved
    return products, derivatives


class UnresolvedDerivatives:
    """Relative derivatives of the infinitely dilute cross sections of an unresolved region.

    Returned by :func:`prepare_unresolved_derivatives`. The derivatives are checked against the
    averages themselves (:attr:`check`) before the first are given; a check that fails raises
    :class:`DerivativeCheckError`.

    Parameters
    ----------
    region
        Set by :func:`prepare_unresolved_derivatives`; not meant to be given by hand.

    Attributes
    ----------
    parameters : tuple of AverageParameter
        The columns of every table, in order.
    low, high : float
        Limits of the region, in eV.
    """
    #: The MT numbers of every table.
    reactions = (1, 2, 18, 102)

    def __init__(self, region):
        self._region, self._check = region, None
        self.low, self.high = region.low, region.high
        self.parameters = tuple(
            AverageParameter(int(g.l), float(g.spin), name) for g in region.groups for name, mean in
            zip(_NAMES, (g.spacing, *g.averages)) if mean.constant or mean.curves and any(any(y) for _, y, _ in mean.curves))

    @property
    def check(self):
        """What the checks of the region found, a :class:`DerivativeCheck`."""
        if self._check is None:
            self._check = check_unresolved(self)
        return self._check

    def evaluate(self, energies, *, workers=1):
        """The table of the derivatives.

        Parameters
        ----------
        energies : array_like
            In eV, inside the region.
        workers : int
            Not used: the calculation is short.

        Returns
        -------
        dict
            ``{mt: array[energy, parameter]}``: barn per unit relative change of each parameter
            at that energy.

        Raises
        ------
        ValueError
            If an energy is outside the region.
        """
        if self._check is None:
            self._check = check_unresolved(self)
        values, out = self._evaluate(energies)
        check_averages(values, energies, self._region)
        return out

    def weighted(self, energies, weights, *, workers=1):
        """Weighted sums over the energies, ``weights @ evaluate(energies)``.

        Parameters
        ----------
        energies : array_like
            In eV, inside the region.
        weights : array_like or scipy.sparse matrix
            ``[row, energy]``.
        workers : int
            Not used: the calculation is short.

        Returns
        -------
        dict
            ``{mt: array[row, parameter]}``, in barn times the unit of the weights.
        """
        return {mt: np.asarray(weights @ table) for mt, table in self.evaluate(energies).items()}

    def _evaluate(self, energies):
        e = np.asarray(energies, dtype=float)
        if e.ndim != 1 or np.any(~np.isfinite(e)) or np.any(e < self.low) or np.any(e > self.high):
            raise ValueError(f"energies must be a one-dimensional array in the region, {self.low:g} to {self.high:g} eV")
        column = {p: i for i, p in enumerate(self.parameters)}
        out = {mt: np.zeros((len(e), len(self.parameters))) for mt in self.reactions}
        values, potential = {mt: np.zeros(len(e)) for mt in self.reactions}, set()
        for group in self._region.groups:
            context = group.context
            k2 = context.k_squared_per_ev * e
            rho = np.sqrt(k2) * group.channel_radius.evaluate(e)
            p = neutral_channel_functions(group.l, rho)[0]
            phi = neutral_channel_functions(group.l, np.sqrt(k2) * group.phase_radius.evaluate(e))[2]
            means = np.stack([mean.evaluate(e) for mean in group.averages], axis=1)
            if group.reduced_neutron:
                means[:, 0] *= np.sqrt(e) * group.degrees[0] * p / rho
            products, moved = width_product_derivatives(means, group.degrees)
            factor = (2 * np.pi**2 * 0.01 / k2 * (2 * group.spin + 1) / (2 * (2 * context.target_spin + 1))
                      / group.spacing.evaluate(e))
            hard = 2 * means[:, 0] * np.sin(phi)**2
            products[:, 0] -= hard
            moved[:, 0, 0] -= hard
            for c, mt in enumerate((2, 102, 18)):
                values[mt] += factor * products[:, c]
                for name, change in (("D", -products[:, c]), *((n, moved[:, c, j]) for j, n in enumerate(_NAMES[1:]))):
                    at = column.get(AverageParameter(int(group.l), float(group.spin), name))
                    if at is not None:
                        out[mt][:, at] += factor * change
            if group.l not in potential:
                values[2] += 4 * np.pi * 0.01 / k2 * (2 * group.l + 1) * np.sin(phi)**2
                potential.add(group.l)
        values[1] = values[2] + values[18] + values[102]
        out[1] = out[2] + out[18] + out[102]
        if not np.isfinite(out[1].sum()):
            raise FloatingPointError("an unresolved derivative is outside the floating-point range")
        return values, out


def prepare_unresolved_derivatives(resonances, context, *, competitiveThreshold=np.inf):
    """Prepare the derivatives of the infinitely dilute averages of an unresolved region.

    The averages are those of the listed parameters, also where the evaluation gives the
    dilute cross sections in the smooth background and the parameters for self-shielding only.

    Parameters
    ----------
    resonances, context
        As for :func:`~kika.processing.resonances.prepare_resonances`.
    competitiveThreshold
        Threshold in eV of the competitive reaction. In the panel where a competitive width
        opens, if the threshold is inside it, the width is zero up to there; without it, the
        width is interpolated from its zero node.

    Returns
    -------
    UnresolvedDerivatives
    """
    source = copy(resonances.unresolved)
    source.tabulatedWidths = copy(source.tabulatedWidths)
    source.tabulatedWidths.selfShieldingOnly = False
    region = prepare_unresolved(source, context, [], check_grid=False)
    return UnresolvedDerivatives(with_competition_opened(region, competitiveThreshold))
