"""Covariance of group cross sections from the covariance of the resonance parameters, to first order.

With ``a`` the derivatives of the group averages with respect to the parameters and ``M``
the covariance the evaluation gives, the result is ``a M a'``. The derivatives are those
of the broadened cross section: the temperature is in the weight of each group.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse import vstack

from kika.algebra import evaluate, parabola_weights
from ..doppler.group_weight import group_weights, point_weights
from ..groups.integrals import checked_structure, checked_weight, flux_groups
from .parameter_derivatives import ResonanceParameter
from .parameter_matching import listed_resonances, match_resonances

__all__ = ["LinkedCovariance", "GroupDerivatives", "PanelCheckError", "link_covariance", "link_average_covariance",
           "group_derivatives", "point_derivatives"]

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
    ``(energy, ResonanceParameter, deviation)`` of the widths listed as zero, which have no
    derivative. ``radii`` are ``(columns, deviations)`` of the scattering radii that the evaluation
    gives one by one, taken as independent, and ``radii_known`` is false where it does not settle
    what their deviations are: then nothing that scatters should be given.
    By parameter, ``relative`` is its deviation over its value (zero for an energy), and
    ``resonance`` its row in ``energies``, which has the energy, its deviation and the total
    width of each resonance with a covariance (-1 for a radius).
    """
    parameters: tuple
    blocks: tuple
    left_out: tuple
    radii: tuple
    radii_known: bool
    relative: np.ndarray
    resonance: np.ndarray
    energies: np.ndarray

    @cached_property
    def _diagonals(self):
        """The diagonal of each block that has no correlations, None for the others."""
        return tuple(None if np.count_nonzero(m) > np.count_nonzero(np.diag(m)) else np.diag(m) for _, m in self.blocks)

    def _products(self, a):
        """For each block, its columns, those of *a* and their product with the matrix."""
        for (columns, matrix), diagonal in zip(self.blocks, self._diagonals):
            own = a[:, columns]
            yield columns, own, own @ matrix if diagonal is None else own * diagonal

    def covariance(self, a, b=None):
        """``a M b'`` for two arrays ``[functional, parameter]`` (*b* is *a* without it)."""
        out = np.zeros((len(a), len(a if b is None else b)))
        for columns, own, left in self._products(a):
            out += left @ (own if b is None else b[:, columns]).T
        return .5 * (out + out.T) if b is None else out

    def variance(self, a):
        """The diagonal of :meth:`covariance`."""
        return sum((np.einsum("ij,ij->i", left, own) for _, own, left in self._products(a)), np.zeros(len(a)))

    def variance_together(self, a):
        """The variance if the radii given one by one moved together."""
        if not self.radii:
            return self.variance(a)
        moved = a[:, self.radii[0]] * self.radii[1]
        return self.variance(a) - (moved ** 2).sum(axis=1) + moved.sum(axis=1) ** 2

    def rounding(self, a, digits):
        """What storing the correlations with *digits* decimals can hide of each variance, over the variance.

        A stored one is off by up to half a unit and one left out by up to a unit. The first
        array takes those errors as independent and uniform, the second adds them all up.
        """
        spread, worst = np.zeros(len(a)), np.zeros(len(a))
        for columns, matrix in self.blocks:
            if self.parameters[columns[0]].group is None:
                continue
            v = abs(a[:, columns]) * np.sqrt(np.maximum(np.diag(matrix), 0))
            stored = (matrix != 0).astype(np.float32)
            np.fill_diagonal(stored, 0)
            for out, x, lost in ((worst, v, .5), (spread, v * v, .75)):
                out += (x * (x.sum(axis=1, keepdims=True) - x - lost * (x @ stored))).sum(axis=1)
        unit, size = 10. ** -digits, abs(self.variance(a))
        with np.errstate(divide="ignore", invalid="ignore"):
            return unit * np.sqrt(2 * spread / 3) / size, unit * worst / size

    def shares(self, a):
        """The variance of each functional without correlations."""
        return ((self.deviation * a) ** 2).sum(axis=1)

    def index_at(self, a, energies, thermal=0.):
        """How far each value at an energy is from first order, which is good well below one.

        The root mean square, by share of the variance, of the largest uncertainty of each resonance:
        a width over itself, the energy over the width of the resonance broadened by *thermal*
        (``kT/A``, in eV).
        """
        _, shift, total = self.energies.T
        wide = np.sqrt(total ** 2 + 16 * np.log(2) * thermal * np.asarray(energies, dtype=float)[:, None])
        widths = np.zeros(len(total))
        own = self.resonance >= 0
        np.maximum.at(widths, self.resonance[own], self.relative[own])
        with np.errstate(divide="ignore", invalid="ignore"):
            level = np.maximum(np.where(shift > 0, shift / wide, 0.), widths)
        return self._mean(a, np.where(own, self._spread(level), self.relative))

    def index_over(self, a, edges):
        """As :meth:`index_at` for group averages, by parameter: an energy over its distance to the nearest limit, a width over itself."""
        at, shift, _ = self.energies.T
        distance = np.minimum(abs(at - edges[:-1, None]), abs(at - edges[1:, None]))
        with np.errstate(divide="ignore", invalid="ignore"):
            level = np.where(shift > 0, np.minimum(1., shift / distance), 0.)
        is_energy = np.array([p.name == "ER" for p in self.parameters])
        return self._mean(a, np.where(is_energy & (self.resonance >= 0), self._spread(level), self.relative))

    def _spread(self, level):
        return level[:, self.resonance] if level.shape[1] else np.zeros((len(level), len(self.parameters)))

    def _mean(self, a, nonlinearity):
        share = self.deviation * a
        share *= share
        total = share.sum(axis=1)
        square = np.multiply(share, nonlinearity ** 2, out=np.zeros(share.shape), where=share > 0).sum(axis=1)
        return np.sqrt(np.divide(square, total, out=np.zeros(len(a)), where=total > 0))

    @property
    def deviation(self):
        """The standard deviation of every parameter; zero without a covariance."""
        out = np.zeros(len(self.parameters))
        for columns, matrix in self.blocks:
            out[columns] = np.sqrt(np.maximum(np.diag(matrix), 0))
        return out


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
    relative, resonance = np.zeros(len(derivatives.parameters)), np.full(len(derivatives.parameters), -1)
    energies = []
    for covariance in covariances:
        form, rows, columns = covariance.form, [], []
        diagonal = np.diag(form.matrix)
        for link in form.parameters:
            k = next(found)
            level, shift, found_any = levels[k], 0., False
            for j, name in enumerate(link.parameterNames, link.matrixStartIndex):
                if diagonal[j] == 0 and not form.matrix[j].any():
                    continue
                i = column.get((*keys[k], name))
                if i is None:
                    # The energy and capture width of a level with no particle width move nothing.
                    if name in level.widths and not level.widths[name]:
                        left_out.append((level.energy, ResonanceParameter(*keys[k], name, 0.), float(np.sqrt(abs(diagonal[j])))))
                    elif (*keys[k], "ER") in column:
                        raise ValueError(f"no derivative with respect to {name} of the level at {level.energy:.6g} eV")
                    continue
                rows.append(j)
                columns.append(i)
                deviation, found_any = np.sqrt(max(diagonal[j], 0.)), True
                resonance[i] = len(energies)
                if name == "ER":
                    shift = deviation
                else:
                    relative[i] = deviation / abs(level.widths[name]) if level.widths[name] else np.inf
            if found_any:
                energies.append((level.energy, shift, sum(map(abs, level.widths.values()))))
        if rows:
            blocks.append((np.array(columns), form.matrix[np.ix_(rows, rows)]))
    stated = next((c.radiusUncertainty for c in covariances if c.radiusUncertainty), ())
    own = np.array([i for i, p in enumerate(derivatives.parameters) if p.group is None], dtype=int)
    radii, known = (), True
    if any(stated) and len(own):
        value = np.array([derivatives.parameters[i].value for i in own])
        deviation = _by_momentum(stated, [int(derivatives.parameters[i].name[2:]) for i in own])
        relative[own] = deviation / value
        if len(stated) == 1 and np.ptp(value) == 0:
            blocks.append((own, np.outer(deviation, deviation)))
        else:
            # A zero after a default may be a value or one left undefined.
            known = len(stated) > 1 and not (stated[0] and np.any(deviation == 0))
            blocks.append((own, np.diag(deviation ** 2)))
            radii = own, deviation
    return LinkedCovariance(derivatives.parameters, tuple(blocks), tuple(left_out), radii, known,
                            relative, resonance, np.array(energies, dtype=float).reshape(-1, 3))


def _by_momentum(stated, momenta):
    """The uncertainty of the radius of each orbital momentum: its own, after the default, or the default."""
    return np.array([stated[l + 1] if l + 1 < len(stated) else stated[0] for l in momenta], dtype=float)


def link_average_covariance(derivatives, covariance):
    """Put the relative covariance of an unresolved range on the columns of its derivatives.

    Parameters
    ----------
    derivatives : UnresolvedDerivatives
    covariance : ParameterCovariance

    Returns
    -------
    LinkedCovariance

    Raises
    ------
    ValueError
        If its sequences of levels are not those of the evaluation.
    """
    form = covariance.form
    column = {(p.l, p.j, "GNO" if p.name == "GN0" else p.name): i for i, p in enumerate(derivatives.parameters)}
    sequences = {(int(link.label.split("/")[0][1:]), abs(link.state)) for link in form.parameters}
    if len(sequences) != len(form.parameters) or sequences != {(p.l, p.j) for p in derivatives.parameters}:
        raise ValueError("the sequences of levels of the average covariance are not those of the evaluation")
    rows, columns = [], []
    for link in form.parameters:
        key = int(link.label.split("/")[0][1:]), abs(link.state)
        for j, name in enumerate(link.parameterNames, link.matrixStartIndex):
            if (*key, name) in column:
                rows.append(j)
                columns.append(column[(*key, name)])
    matrix = form.matrix[np.ix_(rows, rows)]
    relative = np.zeros(len(derivatives.parameters))
    relative[columns] = np.sqrt(np.maximum(np.diag(matrix), 0))
    return LinkedCovariance(derivatives.parameters, ((np.array(columns), matrix),), (), (), True, relative,
                            np.full(len(relative), -1), np.zeros((0, 3)))


@dataclass(frozen=True)
class GroupDerivatives:
    """Derivatives of the group averages of the broadened cross sections.

    ``averages[mt]`` is ``[group, parameter]`` and ``panel_error[mt]`` the error found of the
    integration between the energies of the grid, as a share of the standard deviation.
    ``beside`` has one such dictionary per table, or column of a function, given to :func:`group_derivatives`.
    """
    edges: np.ndarray
    averages: dict
    panel_error: dict
    beside: tuple = ()


def group_derivatives(derivatives, linked, grid, edges, weight, *, temperature, atomic_weight_ratio, window=None, workers=1,
                      beside=()):
    """The derivatives of group averages, integrated on *grid* and checked.

    Parameters
    ----------
    derivatives : ResolvedDerivatives or UnresolvedDerivatives
    linked : LinkedCovariance
        Its matrix weighs the error of the integration.
    grid : array_like
        Energies of the 0 K table of the cross sections, in eV.
    edges : array_like
        The groups, in eV, increasing.
    weight : ~kika.processing.groups.Weight
        The flux.
    temperature : float
        In K.
    atomic_weight_ratio : float
        Mass of the target over that of the neutron.
    window : tuple of float, optional
        The range of the covariance, in eV; the whole region without it.
    workers : int
        Threads.
    beside : sequence of tuple
        Tables ``(x, y, laws)``, or functions ``(function, marks)`` of the energy with one column each for several numbers,
        smooth between the marks. The derivatives of the averages of each number times the cross sections are given too.

    Returns
    -------
    GroupDerivatives

    Raises
    ------
    PanelCheckError
        If the derivatives do not go between the energies of the grid as assumed.
    """
    edges = checked_structure(edges)
    grid, continued = _within(derivatives, grid, window)
    tables, functions, marks = checked_weight(weight).factors(edges[0], edges[-1])

    def weights_of(tables, beside=None):
        def flux(energies):
            out = np.ones(np.shape(energies))
            for table in tables:
                out = out * evaluate(*table, np.ravel(energies)).reshape(out.shape)
            for function in functions:
                out = out * function(energies)
            return out if beside is None else out[..., None] * beside[0](energies)
        return group_weights(grid, edges, flux, temperature=temperature, atomic_weight_ratio=atomic_weight_ratio,
                             marks=np.concatenate([marks, *(t[0] for t in tables), *(() if beside is None else beside[1:])]), continued=continued, workers=workers)
    energies, weights = weights_of(tables)
    sums, error = _integrated(derivatives, linked, grid, energies, weights, workers,
                              [(weights_of(tables, one) if callable(one[0]) else weights_of([*tables, one]))[1] for one in beside])
    integrals, groups = flux_groups(edges, weight), len(edges) - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        first, *others = ({mt: s[k:k + groups] / integrals[:, None] for mt, s in sums.items()}
                          for k in range(0, len(next(iter(sums.values()))), groups))
    return GroupDerivatives(edges, first, error, tuple(others))


def point_derivatives(derivatives, linked, grid, energies, *, temperature, atomic_weight_ratio, window=None, workers=1):
    """The derivatives of the broadened cross sections at some energies: ``({mt: [energy, parameter]}, panel_error)``.

    The arguments are those of :func:`group_derivatives`; outside the range of the covariance
    an energy has what the kernel brings from inside.
    """
    grid, continued = _within(derivatives, grid, window)
    energies = np.asarray(energies, dtype=float)
    if not temperature:
        inside = (energies >= grid[0]) & (energies <= grid[-1])
        found = derivatives.evaluate(energies[inside], workers=workers)
        out = {mt: np.zeros((len(energies), len(derivatives.parameters))) for mt in derivatives.reactions}
        for mt, values in found.items():
            out[mt][inside] = values
        return out, dict.fromkeys(derivatives.reactions, 0.)
    nodes, weights = point_weights(grid, energies, temperature=temperature, atomic_weight_ratio=atomic_weight_ratio,
                                   continued=continued, workers=workers)
    return _integrated(derivatives, linked, grid, nodes, weights, workers)


def _within(derivatives, grid, window):
    """The grid inside the range, and whether the range starts where the cross sections do."""
    low, high = window or (derivatives.low, derivatives.high)
    low, high = max(low, derivatives.low), min(high, derivatives.high)
    grid = np.asarray(grid, dtype=float)
    return np.unique(np.r_[low, grid[(grid > low) & (grid < high)], high]), bool(np.min(grid) >= low)


def _integrated(derivatives, linked, grid, energies, weights, workers, more=()):
    used = np.flatnonzero(weights.getnnz(axis=0))
    rows = vstack([weights, *more], format="csr") if more else weights
    sums = derivatives.weighted(energies[used], rows[:, used], workers=workers)
    error = _panel_error(derivatives, linked, grid, weights, workers)
    worst = max(error, key=error.get)
    if error[worst] > PANEL_TOLERANCE:
        raise PanelCheckError(f"MT{worst}: the derivatives between the energies of the grid differ from their parabolas "
                              f"by {error[worst]:.2g} of the standard deviation")
    return sums, error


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
