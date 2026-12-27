"""Covariance of group cross sections from the covariance of the resonance parameters, to first order.

With ``a`` the derivatives of the group averages with respect to the parameters and ``M``
the covariance the evaluation gives, the result is ``a M a'``. The derivatives are those
of the broadened cross section: the temperature is in the weight of each group.
"""
from dataclasses import dataclass

import numpy as np

from kika.algebra import parabola_weights
from ..doppler.group_weight import group_weights
from .parameter_matching import listed_resonances, match_resonances

__all__ = ["LinkedCovariance", "GroupDerivatives", "PanelCheckError", "link_covariance", "group_derivatives"]

#: One panel in this many is compared with the derivative itself.
CHECKED_PANELS = 64
#: Largest error of a parabola over a panel, as a share of the standard deviation there.
PANEL_TOLERANCE = 1e-3


class PanelCheckError(RuntimeError):
    """The derivatives between the energies of the grid are not the parabolas they were integrated as."""


@dataclass(frozen=True)
class LinkedCovariance:
    """The covariance of the parameters of a region, on the columns of its derivatives.

    ``blocks`` are ``(columns, matrix)``, uncorrelated with each other. ``left_out`` are
    ``(ListedResonance, name, deviation)`` of the widths listed as zero, which have no
    derivative. ``radii`` are uncertainties of the scattering radius by orbital momentum
    (after the default), whose correlations the evaluation does not state: no block has them.
    ``nonlinearity`` is, by parameter, how far its resonance is from moving the cross
    section linearly: the largest of its uncertainties over what it is compared with.
    """
    parameters: tuple
    blocks: tuple
    left_out: tuple
    radii: tuple
    nonlinearity: np.ndarray

    def covariance(self, a, b=None):
        """``a M b'`` for two arrays ``[functional, parameter]`` (*b* is *a* without it)."""
        out = np.zeros((len(a), len(a if b is None else b)))
        for columns, matrix in self.blocks:
            left = a[:, columns] @ matrix
            out += left @ (a if b is None else b)[:, columns].T
        return .5 * (out + out.T) if b is None else out

    def variance(self, a):
        """The diagonal of :meth:`covariance`."""
        return sum((np.einsum("ij,ij->i", a[:, c] @ m, a[:, c]) for c, m in self.blocks), np.zeros(len(a)))

    def index(self, a):
        """The share-weighted nonlinearity of each functional: first order is good well below one."""
        deviation = np.zeros(len(self.parameters))
        for columns, matrix in self.blocks:
            deviation[columns] = np.sqrt(np.maximum(np.diag(matrix), 0))
        share = (a * deviation) ** 2
        total = share.sum(axis=1)
        return np.sqrt(np.divide(share @ self.nonlinearity ** 2, total, out=np.zeros(len(a)), where=total > 0))


def link_covariance(derivatives, covariances):
    """Put the covariances of one resolved range on the columns of its derivatives.

    Parameters
    ----------
    derivatives : ResolvedDerivatives
    covariances : list of ParameterCovariance
        All those of the range.

    Returns
    -------
    LinkedCovariance

    Raises
    ------
    UnmatchedResonanceError
        If a resonance with a covariance is not one of the evaluation: it is not known
        what the matrix is about.
    """
    keys, levels = zip(*derivatives.levels.items())
    column = {(p.group, p.resonance, p.name): i for i, p in enumerate(derivatives.parameters)}
    resonances = [listed_resonances(c.form) for c in covariances]
    found = iter(match_resonances([r for part in resonances for r in part], levels))
    blocks, left_out = [], []
    nonlinearity = np.zeros(len(derivatives.parameters))
    for covariance in covariances:
        form, rows, columns = covariance.form, [], []
        diagonal = np.diag(form.matrix)
        for link in form.parameters:
            k = next(found)
            level, own = levels[k], {}
            for j, name in enumerate(link.parameterNames, link.matrixStartIndex):
                if diagonal[j] == 0 and not form.matrix[j].any():
                    continue
                i = column.get((*keys[k], name))
                if i is None:
                    # The energy and capture width of a level with no particle width move nothing.
                    if name in level.widths and not level.widths[name]:
                        left_out.append((level, name, float(np.sqrt(abs(diagonal[j])))))
                    elif (*keys[k], "ER") in column:
                        raise ValueError(f"no derivative with respect to {name} of the level at {level.energy:.6g} eV")
                    continue
                rows.append(j)
                columns.append(i)
                own[name] = i, np.sqrt(max(diagonal[j], 0.))
            total = sum(map(abs, level.widths.values()))
            relative = [s / abs(level.widths[name]) if name != "ER" else s / total if total else np.inf
                        for name, (_, s) in own.items()]
            nonlinearity[[i for i, _ in own.values()]] = max(relative, default=0.)
        if rows:
            blocks.append((np.array(columns), form.matrix[np.ix_(rows, rows)]))
    radii = next((c.radiusUncertainty for c in covariances if c.radiusUncertainty), ())
    own = [i for i, p in enumerate(derivatives.parameters) if p.group is None]
    values = {derivatives.parameters[i].value for i in own}
    if any(radii) and len(radii) == 1 and len(values) == 1:
        blocks.append((np.array(own), np.full((len(own), len(own)), radii[0] ** 2)))
        nonlinearity[own] = radii[0] / values.pop()
        radii = ()
    return LinkedCovariance(derivatives.parameters, tuple(blocks), tuple(left_out), radii if any(radii) else (), nonlinearity)


@dataclass(frozen=True)
class GroupDerivatives:
    """Derivatives of the group averages of the broadened cross sections.

    ``averages[mt]`` is ``[group, parameter]`` and ``panel_error[mt]`` the error found of the
    integration between the energies of the grid, as a share of the standard deviation.
    """
    edges: np.ndarray
    averages: dict
    panel_error: dict


def group_derivatives(derivatives, linked, grid, edges, flux, *, temperature, atomic_weight_ratio, window=None,
                      marks=(), workers=1):
    """The derivatives of group averages, integrated on *grid* and checked.

    Parameters
    ----------
    derivatives : ResolvedDerivatives
    linked : LinkedCovariance
        Its matrix weighs the error of the integration.
    grid : array_like
        Energies of the 0 K table of the cross sections, in eV.
    edges, flux, temperature, atomic_weight_ratio, marks
        As for :func:`~kika.processing.doppler.group_weight.group_weights`.
    window : tuple of float, optional
        The range of the covariance, in eV; the whole region without it.
    workers : int
        Threads.

    Returns
    -------
    GroupDerivatives

    Raises
    ------
    PanelCheckError
        If the derivatives do not go between the energies of the grid as assumed.
    """
    low, high = window or (derivatives.low, derivatives.high)
    low, high = max(low, derivatives.low), min(high, derivatives.high)
    grid = np.asarray(grid, dtype=float)
    grid = np.unique(np.r_[low, grid[(grid > low) & (grid < high)], high])
    energies, weights, integrals = group_weights(grid, edges, flux, temperature=temperature,
                                                 atomic_weight_ratio=atomic_weight_ratio, marks=marks, workers=workers)
    used = np.flatnonzero(weights.getnnz(axis=0))
    sums = derivatives.weighted(energies[used], weights[:, used], workers=workers)
    averages = {mt: s / integrals[:, None] for mt, s in sums.items()}
    error = _panel_error(derivatives, linked, grid, weights, workers)
    worst = max(error, key=error.get)
    if error[worst] > PANEL_TOLERANCE:
        raise PanelCheckError(f"MT{worst}: the derivatives between the energies of the grid differ from their parabolas "
                              f"by {error[worst]:.2g} of the standard deviation")
    return GroupDerivatives(np.asarray(edges, dtype=float), averages, error)


def _panel_error(derivatives, linked, grid, weights, workers):
    """Mean error of the parabolas over the mean deviation, at one point of one panel in 64 of those the groups use."""
    panels = np.flatnonzero(weights.getnnz(axis=0)[1::2])
    if not len(panels):
        return dict.fromkeys(derivatives.reactions, 0.)
    draw = np.random.default_rng(len(grid))
    count = max(len(panels) // CHECKED_PANELS, min(256, len(panels)))
    chosen = np.sort(draw.choice(panels, count, replace=False))
    points = grid[chosen] + draw.uniform(.05, .95, count) * np.diff(grid)[chosen]
    nodes, parabola = parabola_weights(grid, chosen, points, np.ones(count), np.arange(count), count)
    importance = abs(weights[:, 1::2]).sum(axis=0)
    importance = np.asarray(importance).ravel()[chosen]
    off, size = dict.fromkeys(derivatives.reactions, 0.), dict.fromkeys(derivatives.reactions, 0.)
    for start in range(0, count, 256):
        part = slice(start, start + 256)
        rows = parabola[part]
        at = np.unique(rows.indices)
        read = derivatives.weighted(nodes[at], rows[:, at], workers=workers)
        exact = derivatives.evaluate(points[part], workers=workers)
        for mt in exact:
            deviation = lambda y: np.sqrt(np.maximum(linked.variance(y), 0.))
            off[mt] += importance[part] @ deviation(read[mt] - exact[mt])
            size[mt] += importance[part] @ deviation(exact[mt])
    return {mt: off[mt] / size[mt] if size[mt] else 0. for mt in off}
