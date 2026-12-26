"""The weights of a group average: closed shapes, joins of them, and tables.

A weight is a flux per unit energy, in any unit: it is never normalised, since
every average divides by its integral. Only shapes whose narrow features are
known are taken, so that the integrals can mark them and state their error;
any other shape is given as a table.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence, Tuple

import numpy as np

from ...algebra import validate

__all__ = ["Weight"]

#: An exponential shape is zero where it falls below exp(-690) of its largest value.
CUT = 690.0


@dataclass(frozen=True)
class _Shape:
    """``value(E)`` between *lo* and *hi*, zero outside; *marks* are energies on the scale of its features."""

    name: str
    value: Callable[[np.ndarray], np.ndarray]
    marks: Tuple[float, ...] = ()
    lo: float = 0.0
    hi: float = np.inf
    needs_positive: bool = False


@dataclass(frozen=True)
class Weight:
    """The weighting flux of a group average, from one of its constructors.

    Examples
    --------
    >>> flux = Weight.joined([Weight.maxwellian(293.6), Weight.slowing_down(), Weight.fission(1.29e6)],
    ...                      [0.1, 8.2e5])
    """

    name: str
    _pieces: Tuple[Tuple[float, float, float, _Shape], ...] = ()
    _table: Tuple = ()

    @classmethod
    def _of(cls, shape: _Shape) -> "Weight":
        return cls(shape.name, ((0.0, np.inf, 1.0, shape),))

    @classmethod
    def constant(cls) -> "Weight":
        """The same flux at every energy."""
        return cls._of(_Shape("constant", np.ones_like))

    @classmethod
    def slowing_down(cls) -> "Weight":
        """``1/E``, constant per unit lethargy."""
        return cls._of(_Shape("1/E", lambda e: 1.0 / e, needs_positive=True))

    @classmethod
    def maxwellian(cls, temperature: float) -> "Weight":
        """The flux ``E exp(-E/kT)`` of a gas of neutrons at a temperature.

        Parameters
        ----------
        temperature : float
            In K.
        """
        from ...nuclear_data.forward import BOLTZMANN_EV_PER_K

        kt = _positive(temperature, "the temperature") * BOLTZMANN_EV_PER_K
        return cls._of(_Shape(f"Maxwellian at {temperature:g} K", lambda e: e * np.exp(-e / kt),
                              (0.1 * kt, kt, 10 * kt), hi=CUT * kt))

    @classmethod
    def fission(cls, theta: float) -> "Weight":
        """The fission spectrum ``sqrt(E) exp(-E/theta)``.

        Parameters
        ----------
        theta : float
            In eV; the mean energy is ``1.5 theta``.
        """
        theta = _positive(theta, "theta")
        return cls._of(_Shape(f"fission, theta = {theta:g} eV", lambda e: np.sqrt(e) * np.exp(-e / theta),
                              (0.1 * theta, theta, 10 * theta), hi=CUT * theta, needs_positive=True))

    @classmethod
    def watt(cls, a: float, b: float) -> "Weight":
        """The fission spectrum ``exp(-E/a) sinh(sqrt(b E))``.

        Parameters
        ----------
        a, b : float
            In eV and 1/eV.
        """
        a, b = _positive(a, "a"), _positive(b, "b")

        def value(e):
            s = np.sqrt(b * e)
            return -0.5 * np.exp(s - e / a) * np.expm1(-2.0 * s)

        shift = 0.5 * np.sqrt(a * b)
        return cls._of(_Shape(f"Watt, a = {a:g} eV, b = {b:g} /eV", value,
                              tuple(a * (np.sqrt(k) + shift) ** 2 for k in (0.1, 1, 10)) + (0.1 / b,),
                              hi=a * (np.sqrt(CUT) + shift) ** 2, needs_positive=True))

    @classmethod
    def fusion_peak(cls, energy: float, width: float) -> "Weight":
        """The Gaussian peak of a thermal plasma, ``exp(-(E - energy)^2 / (2 width^2))``.

        Parameters
        ----------
        energy : float
            The centre, in eV: 14.1e6 for deuterium and tritium.
        width : float
            The standard deviation, in eV.
        """
        energy, width = _positive(energy, "the energy"), _positive(width, "the width")
        reach = np.sqrt(2 * CUT) * width
        return cls._of(_Shape(f"fusion peak at {energy:g} eV, width {width:g} eV",
                              lambda e: np.exp(-0.5 * ((e - energy) / width) ** 2),
                              tuple(energy + k * width for k in (-10, -3, -1, 0, 1, 3, 10)),
                              lo=max(energy - reach, 0.0), hi=energy + reach))

    @classmethod
    def joined(cls, weights: Sequence["Weight"], bounds: Sequence[float], amplitudes: Sequence[float] = None) -> "Weight":
        """Several closed shapes, each on its own range of energy.

        Parameters
        ----------
        weights : sequence of Weight
            In increasing order of energy; none of them a table.
        bounds : sequence of float
            Where each gives way to the next, in eV: one fewer than the weights.
        amplitudes : sequence of float, optional
            A factor for each. Without them, those that make the flux continuous.

        Raises
        ------
        ValueError
            If the ranges do not increase, or the flux cannot be made continuous
            because a shape is zero at a bound.
        """
        weights, bounds = list(weights), [float(b) for b in bounds]
        if any(w._table for w in weights):
            raise ValueError("a table cannot be joined: extend the table itself")
        if len(bounds) != len(weights) - 1 or not all(0 < p < q for p, q in zip(bounds, bounds[1:] + [np.inf])):
            raise ValueError("joining n weights takes n - 1 increasing positive energies")
        if amplitudes is None:
            amplitudes = [1.0]
            for at, left, right in zip(bounds, weights, weights[1:]):
                before, after = (float(w(np.array([at]))[0]) for w in (left, right))
                if not (before > 0 and after > 0):
                    raise ValueError(f"no amplitude makes the flux continuous at {at:g} eV: a shape is zero there")
                amplitudes.append(amplitudes[-1] * before / after)
        ends = [0.0] + bounds + [np.inf]
        pieces = []
        for lo, hi, factor, weight in zip(ends, ends[1:], amplitudes, weights):
            for a, b, inner, shape in weight._pieces:
                if max(a, lo) < min(b, hi):
                    pieces.append((max(a, lo), min(b, hi), _positive(factor, "an amplitude") * inner, shape))
        return cls(" + ".join(w.name for w in weights), tuple(pieces))

    @classmethod
    def table(cls, energies, values, laws=2, per_lethargy: bool = False) -> "Weight":
        """A tabulated flux.

        Parameters
        ----------
        energies, values : array_like
            In eV and per unit energy; an energy given twice is a step.
        laws
            One ENDF-6 interpolation code (1 to 5) for all, or one per interval.
        per_lethargy : bool
            Whether the values are per unit lethargy: they are divided by the energy.

        Raises
        ------
        ValueError
            If the table is not valid, or a value is negative.
        """
        x, y, laws = validate(energies, values, laws)
        if x.size < 2 or np.any(y < 0) or not np.any(y > 0):
            raise ValueError("a tabulated weight needs two points or more, none negative and not all zero")
        if per_lethargy and x[0] <= 0:
            raise ValueError("a weight per unit lethargy needs positive energies")
        return cls("table per unit lethargy" if per_lethargy else "table", _table=(x, y, laws, bool(per_lethargy)))

    def __call__(self, energies) -> np.ndarray:
        """The flux at some energies inside the pieces (a closed shape only)."""
        e = np.asarray(energies, dtype=float)
        out = np.zeros(e.shape)
        for lo, hi, factor, shape in self._pieces:
            m = (e >= max(lo, shape.lo)) & (e <= min(hi, shape.hi))
            out[m] = factor * shape.value(e[m])
        return out

    def factors(self, lo: float, hi: float):
        """The weight as factors of a :class:`~kika.algebra.Measure` over ``[lo, hi]``.

        Parameters
        ----------
        lo, hi : float
            The range of the structure, in eV.

        Returns
        -------
        tables, functions, cuts : list
            As the arguments of :class:`~kika.algebra.Measure`.

        Raises
        ------
        ValueError
            If the weight does not cover the range.
        """
        if self._table:
            x, y, laws, per_lethargy = self._table
            if x[0] > lo or x[-1] < hi:
                raise ValueError(f"the weight is tabulated from {x[0]:g} to {x[-1]:g} eV and the structure goes "
                                 f"from {lo:g} to {hi:g} eV")
            return [(x, y, laws)], [lambda e: 1.0 / e] if per_lethargy else [], []
        cuts = []
        for a, b, _, shape in self._pieces:
            if shape.needs_positive and a <= lo <= 0:
                raise ValueError(f"the weight {shape.name} needs a structure that starts above zero")
            cuts += [a, b] + [m for m in (shape.lo, shape.hi) + shape.marks if a < m < b]
        return [], [self], [c for c in cuts if lo < c < hi]


def _positive(value: float, what: str) -> float:
    value = float(value)
    if not (np.isfinite(value) and value > 0):
        raise ValueError(f"{what} has to be positive, not {value:g}")
    return value
