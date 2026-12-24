"""Products stated in the centre of mass, as joint tables in the laboratory.

The change of frame is the exact one. Where a product has an energy distribution, its
density in the laboratory is the one in the centre of mass times the ratio of momenta; of
a two-body product the energy fixes the cosine, and only the cumulative is a number. Both
give the same table: outgoing energies and, at each one, the cosines averaged over the
energies a reader gives that node.
"""
from __future__ import annotations

from dataclasses import replace
from functools import cached_property, lru_cache

import numpy as np

from kika._constants import BOLTZMANN_CONSTANT
from kika._native import load as load_native

from .incident import INCIDENT_SHARE, betweenEnergies
from .kalbach import kalbachSlope, photonSlopeParameters
from .tables import TabulationOptions, pdfTable, pdfTables, refine

__all__ = ["BoostedProduct", "boostedProduct", "KalbachLaw", "LegendreLaw", "TwoBodyLaw", "TwoBodyProduct", "tabulateBoosted",
           "twoBodyLaws"]

#: The parts of ``rtol`` of the joint cumulative: of the energies a node serves, and of two tables read between.
JOINT_SHARE, INCIDENT_PART = 0.41, 0.25
#: The parts of ``rtol`` of the joint cumulative that thinning the energies, and the cosines of a node, may add.
MARGINAL_SHARE, COSINE_SHARE = 0.3, 0.08
#: The parts of ``rtol`` a density is refined to, and then thinned to.
FINE_SHARE, THIN_SHARE = 0.1, 0.85
#: The part of ``rtol`` of the joint cumulative the nodes of a two-body table may take: its other errors are far smaller.
LINE_SHARE = 0.47
#: How far above its threshold, relative, the first table of a two-body product is.
OPEN = 1.0e-6
#: The motion of the nuclei at this temperature (K) spreads the energy a photon has for them by sqrt(kT/Mc²): where a
#: channel has just opened no interval is halved below it. It has while its product is slower than the centre of mass,
#: or has less than ``JUST_OPEN`` of these widths there.
ROOM, JUST_OPEN = 293.6, 1000.0
#: Below this part of its integral a density of the cosine is held to an absolute error.
COSINE_FLOOR = 5.0e-9
#: Cosines are whole numbers of this. Where a product is slower than the centre of mass its density has an edge
#: that goes with a square root, and at its energy at rest a logarithm at 1: no table follows them to the end.
GRAIN = 2.0 ** -30
#: Where joint cumulatives are compared: parts of the laboratory range, and cosines.
PARTS = np.linspace(0.0, 1.0, 49) ** 1.5
COSINES = np.unique(np.concatenate([np.linspace(-1.0, 1.0, 25), [0.95, 0.98, 0.99]]))
#: And where what holds there is looked at again: an edge or a peak of the evaluation moves between two of the others.
FINE_PARTS = np.unique(np.concatenate([PARTS, np.linspace(0.0, 1.0, 129)]))
FINE_COSINES = np.linspace(-1.0, 1.0, 129)
#: The part of a cosine table above which its last step is given the probability it has: below, the difference of two
#: cumulatives does not tell it, and it does not count.
LAST_STEP = 1.0e-5
#: Steps of ``GRAIN`` in the narrowest cone whose cosines a table follows, and in the narrowest it is checked in.
FOLLOWED, CHECKED = 512.0, 1024.0
#: The least change of frame: of a photon, a smaller one is lost in the rounding of its energy.
STILL = 1.0e-9
#: How many times the interval of two cosines is halved, at most, to know the largest distance inside.
HALVINGS = 12


@lru_cache(maxsize=None)
def _gauss(order):
    x, w = np.polynomial.legendre.leggauss(order)
    return (x + 1.0) / 2.0, w / 2.0


_G4, _G12 = _gauss(4), _gauss(12)
#: Where the density nearly diverges at an energy: parts of it that end the panels around.
_AROUND = np.concatenate([1.0 - 4.0 ** -np.arange(1.0, 17.0), [1.0], 1.0 + 4.0 ** -np.arange(16.0, -1.0, -1.0)])
#: Parts of the slowest momentum at a cosine where the panels of a cumulative end: it goes there with a square root.
_CONE = np.concatenate([[1.0], 1.0 + 4.0 ** -np.arange(9.0, -1.0, -1.0)])
#: Parts of the energy a product at rest in the laboratory has: its cosine has a largest value below it.
_SLOW = np.concatenate([np.linspace(0.0, 1.0, 9) ** 2, np.linspace(1.0, 4.0, 7)])


def _m():
    from kika.nuclear_data import model

    return model


_native = load_native("kika.processing.tabulation._boosted_native", 2)


class _Spectrum:
    """A law with a density of the energy, stated at ``energies`` and lin-lin or constant between them."""

    def _between(self, e):
        i = np.clip(np.searchsorted(self.energies, e, side="right") - 1, 0, self.energies.size - 2)
        if self.histogram:
            return i, None
        h = self.energies[i + 1] - self.energies[i]
        return i, np.divide(e - self.energies[i], h, out=np.zeros(np.shape(e)), where=h > 0)

    def _read(self, values, i, r):
        if r is None:
            return values[i]
        r = r.reshape(r.shape + (1,) * (values.ndim - 1))
        return (1.0 - r) * values[i] + r * values[i + 1]


def _widened(energies, values, low, high):
    """A table with its range brought to [low, high], zero where it had none."""
    nothing = np.zeros((2,) + values.shape[1:])
    if energies[0] > low:
        energies, values = np.concatenate([[low, energies[0]], energies]), np.concatenate([nothing, values])
    if energies[-1] < high:
        energies, values = np.concatenate([energies, [energies[-1], high]]), np.concatenate([values, nothing])
    return energies, values


class LegendreLaw(_Spectrum):
    """Legendre coefficients (columns, the density ``sum (2l+1)/2 a_l P_l``) at every energy (rows)."""

    def __init__(self, energies, coefficients, histogram: bool):
        self.energies, self.histogram = np.asarray(energies, dtype=float), histogram
        c = np.atleast_2d(np.asarray(coefficients, dtype=float))
        self._scaled = c * (2.0 * np.arange(c.shape[1]) + 1.0) / 2.0

    def widened(self, low, high):
        energies, c = _widened(self.energies, self._scaled, low, high)
        return LegendreLaw(energies, 2.0 * c / (2.0 * np.arange(c.shape[1]) + 1.0), self.histogram)

    def density(self, e, mu):
        from kika.algebra import legendre_rows

        return np.maximum(legendre_rows(self._read(self._scaled, *self._between(e)), mu), 0.0)

    def tables(self):
        """The values at :attr:`energies`, and the two arrays of a slope: what the compiled kernel reads."""
        return self._scaled, (np.zeros(0), np.zeros(0))

    def shapes(self, e):
        """``(f, shape)``: the spectrum, and what :meth:`cumulative` needs of the cosine there."""
        c = self._read(self._scaled, *self._between(e))
        f = 2.0 * c[:, 0]
        return f, np.divide(c, f[:, None], out=np.zeros_like(c), where=f[:, None] > 0)

    @staticmethod
    def meanCosine(shape):
        return 2.0 * shape[:, 1] / 3.0 if shape.shape[1] > 1 else np.zeros(len(shape))

    @staticmethod
    def cumulative(shape, mu):
        """The cumulative of each shape (rows) at its cosines (columns)."""
        from kika.algebra import legendre_cumulative

        return legendre_cumulative(shape[:, None, :], mu)


class KalbachLaw(_Spectrum):
    """Kalbach's law of an incident photon (ENDF-6 eq. 6.6): spectrum ``f``, fraction ``r`` and ``slope(e)``."""

    def __init__(self, energies, f, r, histogram: bool, slope, slopeTable=None):
        self.slopeTable = slopeTable                # what the compiled kernel reads: photonSlopeParameters, or a table
        self.energies, self.histogram, self.slope = np.asarray(energies, dtype=float), histogram, slope
        self._values = np.stack([np.asarray(f, dtype=float), np.asarray(r, dtype=float)], axis=1)

    def density(self, e, mu):
        f, shape = self.shapes(e)
        r, a = shape[:, 0], np.maximum(shape[:, 1], 1.0e-9)
        return f * ((1.0 - r) / 2.0 + r * a * np.exp(a * (mu - 1.0)) / -np.expm1(-2.0 * a))

    def tables(self):
        return self._values, self.slopeTable

    def shapes(self, e):
        v = self._read(self._values, *self._between(e))
        return v[:, 0], np.stack([v[:, 1], self.slope(e)], axis=1)

    @staticmethod
    def meanCosine(shape):
        from .kalbach import meanCosine

        return shape[:, 0] * meanCosine(shape[:, 1])

    @staticmethod
    def cumulative(shape, mu):
        r, a = shape[:, :1], np.maximum(shape[:, 1:], 1.0e-9)
        return (1.0 - r) * (1.0 + mu) / 2.0 + r * np.exp(a * (mu - 1.0)) * np.expm1(-a * (1.0 + mu)) / np.expm1(-2.0 * a)


class TwoBodyLaw:
    """The cosine of a two-body product: a lin-lin table (cosines, density), normalised here."""

    def __init__(self, cosines, density):
        from kika.algebra import cumulative_integral
        from kika.algebra.laws import LINLIN

        whole = cumulative_integral(cosines, density, LINLIN)
        self.cosines, self.table, self._cumulative = cosines, density / whole[-1], whole / whole[-1]

    def density(self, mu):
        from kika.algebra import LINLIN, evaluate

        return evaluate(self.cosines, self.table, LINLIN, mu, "hold")

    @cached_property
    def meanCosine(self):
        from kika.algebra import LINLIN, legendre_moments

        return float(legendre_moments(self.cosines, self.table, LINLIN, 1)[1])

    def cumulative(self, shape, mu):
        x, p = self.cosines, self.table
        i = np.clip(np.searchsorted(x, mu, side="right") - 1, 0, x.size - 2)
        d = np.clip(mu, x[0], x[-1]) - x[i]
        return self._cumulative[i] + d * (p[i] + 0.5 * d * (p[i + 1] - p[i]) / (x[i + 1] - x[i]))


class _Emission:
    """A product at one incident energy: its laws in the centre of mass, their weights and ranges, and the change of frame."""

    def __init__(self, energy, parts, boost, mass, line=None):
        self.outerDomainValue, self.parts, self.mass, self.line = float(energy), parts, mass, line
        self.sinh, self.less = float(boost.sinh), float(boost.coshLess1)
        if not mass and self.sinh < STILL:
            self.sinh, self.less = STILL, STILL ** 2 / 2.0
        self.cosh, self.rest = 1.0 + self.less, mass * self.less
        low = min(p[2] for p in parts)
        high = max(p[3] for p in parts)
        ends = self._ahead(np.array([low, high]), np.array([[-1.0], [1.0]]))
        self.top, self._shares = float(high), {}
        self.low, self.high = (0.0 if low <= self.rest <= high else float(ends[0].min())), float(ends[1, 1])

    def _momentum(self, T):
        return np.sqrt(T * (T + 2.0 * self.mass))

    def _ahead(self, T, way):
        """Laboratory energy of a product sent forwards (way = 1) or backwards (-1) with T in the centre of mass."""
        return np.maximum(T + self.less * (T + self.mass) + way * self.sinh * self._momentum(T), 0.0)

    def _window(self, T):
        """The energies of the centre of mass a laboratory energy can come from."""
        return self._ahead(T, -1.0), self._ahead(T, 1.0)

    @staticmethod
    def _cuts(nodes, low, high, extra=None):
        """Rows ``low, the nodes between, high``, padded with ``high``: the ends of the panels of many integrals."""
        first, last = np.searchsorted(nodes, low, side="right"), np.searchsorted(nodes, high, side="left")
        count = np.maximum(last - first, 0)
        column = np.arange(int(count.max(initial=0)))
        inner = np.where(column < count[:, None], nodes[np.minimum(first[:, None] + column, nodes.size - 1)], high[:, None])
        cuts = np.concatenate([low[:, None], inner, high[:, None]], axis=1)
        if extra is not None:
            cuts = np.sort(np.concatenate([cuts, np.clip(extra, low[:, None], high[:, None])], axis=1), axis=1)
        return cuts

    def _inBatches(self, function, count, *arrays, width: int = 400_000):
        """``function`` over rows, the ones with as many panels together."""
        order = np.argsort(count, kind="stable")
        out, start = np.empty(count.size), 0
        while start < count.size:
            stop = start + 1
            size = max(1, width // max(int(count[order[start]]) + 2, 1))
            stop = min(start + size, count.size)
            while stop > start + 1 and (stop - start) * (count[order[stop - 1]] + 2) > 2 * width:
                stop = start + (stop - start) // 2
            rows = order[start:stop]
            out[rows] = function(*(a[rows] for a in arrays))
            start = stop
        return out

    def spectrum(self, T):
        """The density of the laboratory energy."""
        T = np.maximum(np.asarray(T, dtype=float), 1.0e-18 * self.high)
        if self.line is not None:
            p = float(self._momentum(self.line))
            mc = (T - self.line - self.less * (self.line + self.mass)) / (self.sinh * p)
            inside = np.abs(mc) <= 1.0 + 1.0e-9
            density = sum(w * law.density(mc) for w, law, *_ in self.parts)
            return np.where(inside, density, 0.0) / (self.sinh * p)
        out = np.zeros(T.size)
        s, w = _G12
        for weight, law, low, high in self.parts:
            scale = (high - low) / (law.energies[-1] - law.energies[0])
            nodes = low + (law.energies - law.energies[0]) * scale
            a, b = self._window(T)
            a, b = np.clip(a, low, high), np.clip(b, low, high)
            some = np.flatnonzero(b > a)

            def integral(T, a, b):
                cuts = self._cuts(nodes, a, b)
                h = np.diff(cuts)
                row, panel = np.nonzero(h)
                h = h[row, panel][:, None]
                tc = cuts[row, panel][:, None] + h * s * s          # 1/p is integrable at zero
                p = np.maximum(self._momentum(tc), 1e-300)
                mc = np.clip((T[row][:, None] - tc - self.less * (tc + self.mass)) / (self.sinh * p), -1.0, 1.0)
                e = np.clip(law.energies[0] + (tc - low) / scale, law.energies[0], law.energies[-1])
                f = law.density(e.ravel(), mc.ravel()).reshape(tc.shape) / p
                return np.bincount(row, (f * s) @ w * h[:, 0], minlength=T.size) * 2.0 / (self.sinh * scale)

            panels = np.searchsorted(nodes, b[some]) - np.searchsorted(nodes, a[some])
            out[some] += weight * self._inBatches(integral, panels, T[some], a[some], b[some], width=40_000)
        return out

    def kinks(self):
        """Laboratory energies where the spectrum may bend."""
        nodes = [np.array([self.low, self.high])]
        for _, law, low, high in self.parts:
            e = (np.array([low]) if self.line is not None
                 else low + (law.energies - law.energies[0]) * (high - low) / (law.energies[-1] - law.energies[0]))
            nodes += [self._ahead(e, 1.0), self._ahead(e, -1.0)]
        x = np.unique(np.concatenate(nodes))
        return x[(x >= self.low) & (x <= self.high)]

    def crossings(self, T):
        """The cosines at which a product of laboratory energy T has a stated energy in the centre of mass."""
        T = max(float(T), 1.0e-18 * self.high)
        if self.line is not None:
            mu = self._sent(self._atEnergy(self.line, T))[None]
            return mu[(mu > -1.0) & (mu < 1.0)]
        nodes = np.concatenate([low + (law.energies - law.energies[0]) * (high - low) / (law.energies[-1] - law.energies[0])
                                for _, law, low, high in self.parts])
        mu = (T + self.less * (T + self.mass) - nodes) / (self.sinh * self._momentum(T))
        return mu[(mu > -1.0) & (mu < 1.0)]

    def _turn(self, mu):
        """The laboratory energy at which a product sent at a cosine is slowest in the centre of mass."""
        root = np.sqrt(1.0 + self.sinh ** 2 * (1.0 - mu) * (1.0 + mu))
        return self.mass * (self.sinh * mu) ** 2 / (root * (self.cosh + root))

    def _sent(self, c):
        """The laboratory cosine of a two-body product sent at a cosine in the centre of mass."""
        e, m, p = self.line, self.mass, self._momentum(self.line)
        along, across = self.cosh * p * c + self.sinh * (e + m), p * np.sqrt((1.0 - c) * (1.0 + c))
        return along / np.maximum(np.hypot(along, across), 1.0e-300)

    def _back(self, c):
        """The probability per laboratory cosine of a two-body product at a cosine in the centre of mass."""
        e, m, p = self.line, self.mass, self._momentum(self.line)
        total = self.cosh * (e + m) + self.sinh * p * c
        along = self.cosh * p * c + self.sinh * (e + m)
        square = along ** 2 + p * p * (1.0 - c) * (1.0 + c)
        slope = p * (self.cosh * square - along * total * self.sinh) / square ** 1.5
        density = sum(w * law.density(c) for w, law, *_ in self.parts)
        return density / np.maximum(np.abs(slope), 1.0e-300)

    def _farthest(self):
        """The cosine in the centre of mass at which a two-body product slower than it is sent the farthest from the beam."""
        ratio = self._momentum(self.line) * self.cosh / ((self.line + self.mass) * self.sinh)
        return -float(ratio) if ratio < 1.0 else None

    def places(self, cosines=FINE_COSINES, narrowest=FOLLOWED):
        """``cosines``, and as many among the ones the product has where they are fewer: two bodies, or a cone."""
        if self.line is not None:
            return np.unique(np.concatenate([cosines, self._sent(cosines)]))
        if self.top >= self.rest:
            return cosines
        square = 1.0 - self.top * (self.top + 2.0 * self.mass) / (self.mass * self.sinh) ** 2
        edge = float(np.sqrt(max(square, 0.0)))
        if 1.0 - edge < narrowest * GRAIN:                          # a step of the cosine is more than the tolerance
            return cosines
        return np.unique(np.concatenate([cosines, edge + (1.0 - edge) * (1.0 + cosines) / 2.0]))

    def shares(self, parts, cosines):
        """The joint cumulative at parts of the laboratory range: what unit base keeps of a table."""
        key = parts.tobytes(), cosines.tobytes()
        if key not in self._shares:
            self._shares[key] = self.joint(self.low + parts * (self.high - self.low), cosines)
        return self._shares[key]

    def edges(self, a, b):
        """The largest angles, as cosines, of the stated energies slower than the centre of mass that end between a and b."""
        nodes = np.concatenate([low + (law.energies - law.energies[0]) * (high - low) / (law.energies[-1] - law.energies[0])
                                for _, law, low, high in self.parts])
        nodes = nodes[(nodes < self.rest)]
        if not nodes.size:
            return nodes
        square = 1.0 - nodes * (nodes + 2.0 * self.mass) / (self.mass * self.sinh) ** 2
        mu = np.sqrt(np.maximum(square, 0.0))
        at = self._turn(mu)
        return mu[(at > a) & (at < b)]

    def zone(self, a, b, mu, orders=(4, 12)):
        """The density integrated over the laboratory energies from a to b, at the cosines mu (arrays of one length).

        ``orders`` are those of the Gauss rules, the second one where the change of frame gives most of the energy.
        """
        if self.line is not None:
            low, high = self._atEnergy(self.line, a), self._atEnergy(self.line, b)
            upper, lower = self._atCosine(self.line, mu)
            out = np.where((upper > low) & (upper <= high), self._back(upper), 0.0)
            return out + np.where((lower > low) & (lower < high) & (lower > -1.0) & (lower < upper), self._back(lower), 0.0)
        slow, mu = a < 10.0 * self.rest, np.minimum(mu, 1.0 - GRAIN)
        out = np.empty(mu.size)
        near = slow & (a < 2.0 * self.rest) & (b > 0.5 * self.rest)
        for some, order, around in ((~slow, orders[0], None), (slow & ~near, orders[1], None), (near, orders[1], _AROUND)):
            if some.any():
                out[some] = self._zone(a[some], b[some], mu[some], _gauss(order), around)
        return out

    def _frame(self, weight, law, low, high):
        """The numbers the compiled kernel reads with a law."""
        return np.array([self.sinh, self.less, self.mass, low, high, weight, law.histogram, isinstance(law, KalbachLaw)],
                        dtype=float)

    def _zone(self, a, b, mu, rule, around=None):
        out = np.zeros(mu.size)
        s, w = rule
        m, across = self.mass, self.sinh ** 2 * (1.0 - mu) * (1.0 + mu)
        for weight, law, low, high in self.parts:
            values, slope = law.tables()
            if _native is not None and slope is not None:
                _native.zone(*map(np.ascontiguousarray, (
                    a, b, mu, law.energies, values, *slope, s, w, np.zeros(0) if around is None else around,
                    self._frame(weight, law, low, high))), out)
                continue
            scale = (high - low) / (law.energies[-1] - law.energies[0])
            nodes = low + (law.energies - law.energies[0]) * scale
            back = lambda T, mu: T + self.less * (T + m) - self.sinh * self._momentum(T) * mu  # noqa: E731
            ends = np.stack([back(a, mu), back(b, mu)])
            least, turn = m * across / (1.0 + np.sqrt(1.0 + across)), self._turn(mu)
            under = np.where((mu > 0) & (turn > a) & (turn < b), least, ends.min(axis=0))
            over = ends.max(axis=0)
            first, last = np.searchsorted(nodes, under, side="right"), np.searchsorted(nodes, over, side="left")
            some = np.flatnonzero((b > a) & (over > low) & (under < high))

            def integral(a, b, mu, across, turn, first, last):
                column = np.arange(int(np.maximum(last - first, 0).max(initial=0)) + 2)
                j = first[:, None] - 1 + column
                # the laboratory energies of each stated one at this cosine, without the rest energies cancelling
                ec, aside = nodes[np.clip(j, 0, nodes.size - 1)], across[:, None]
                root = np.sqrt(np.maximum(ec * (ec + 2.0 * m) - m * m * aside, 0.0)) * self.sinh * mu[:, None]
                middle = self.cosh * ec + m * (self.less - aside)
                at = np.concatenate([middle + root, middle - root], axis=1) / (1.0 + aside)
                # the slowest it can be there in the centre of mass, where the density nearly diverges
                at = np.concatenate([at, turn[:, None] * (1.0 if around is None else around)], axis=1)
                cuts = np.sort(np.concatenate([a[:, None], np.clip(at, a[:, None], b[:, None]), b[:, None]], axis=1), axis=1)
                cuts = np.sqrt(cuts)                                # where little is emitted it goes with the velocity
                h = np.diff(cuts)
                row, panel = np.nonzero(h)
                h = h[row, panel][:, None]
                v = cuts[row, panel][:, None] + h * s
                T, h, cosine = v * v, 2.0 * v * h, mu[row][:, None]
                p = self._momentum(T)
                along = self.cosh * p * cosine - self.sinh * (T + m)
                pc = np.sqrt(along ** 2 + p * p * ((1.0 - cosine) * (1.0 + cosine)))
                pc = np.maximum(pc, 1.0e-15 * p + 1.0e-150)
                tc = pc * pc / (np.sqrt(pc * pc + m * m) + m)
                mc = np.clip(along / pc, -1.0, 1.0)
                f = np.zeros(T.size)
                inside = np.flatnonzero(((tc >= low) & (tc <= high)).ravel())
                e = np.clip(law.energies[0] + (tc.ravel()[inside] - low) / scale, law.energies[0], law.energies[-1])
                f[inside] = law.density(e, mc.ravel()[inside]) * (p.ravel() / pc.ravel())[inside]
                return np.bincount(row, (f.reshape(T.shape) * h) @ w, minlength=mu.size) / scale

            out[some] += weight * self._inBatches(integral, np.maximum(last - first, 0)[some], a[some], b[some], mu[some],
                                                  across[some], turn[some], first[some], last[some], width=60_000)
        return out

    def moments(self):
        """``(<T>, <T^2>, <p mu>)`` in the centre of mass, eV: with them any mean energy in the laboratory is exact."""
        whole, energy, square, along = self._sums
        return energy / whole, square / whole, along / whole

    @property
    def whole(self) -> float:
        """The integral of :meth:`spectrum`."""
        return self._sums[0] if self.line is None else sum(w * float(law.cumulative(None, np.ones(1))[0]) for w, law, *_ in self.parts)

    @cached_property
    def _sums(self):
        s, w = _G4
        whole = energy = square = along = 0.0
        for weight, law, low, high in self.parts:
            scale = (high - low) / (law.energies[-1] - law.energies[0])
            v = np.sqrt(low + (law.energies - law.energies[0]) * scale)
            h = np.diff(v)[:, None]
            v = v[:-1, None] + h * s
            T, h = (v * v).ravel(), (2.0 * v * h * w).ravel()
            f, shape = law.shapes(np.clip(law.energies[0] + (T - low) / scale, law.energies[0], law.energies[-1]))
            mass = weight * f * h / scale
            whole += mass.sum()
            energy += mass @ T
            square += mass @ (T * T)
            along += mass @ (self._momentum(T) * law.meanCosine(shape))
        return whole, energy, square, along

    def _centre(self, T, mu):
        """``(momentum, energy, cosine)`` in the centre of mass of a product with energy T and cosine mu in the laboratory."""
        m, p = self.mass, self._momentum(T)
        along = self.cosh * p * mu - self.sinh * (T + m)
        pc = np.sqrt(along ** 2 + p * p * ((1.0 - mu) * (1.0 + mu)))
        pc = np.maximum(pc, 1.0e-15 * p + 1.0e-150)
        return pc, pc * pc / (np.sqrt(pc * pc + m * m) + m), np.clip(along / pc, -1.0, 1.0)

    def _atEnergy(self, tc, T):
        """The cosine in the centre of mass below which a product with energy tc there has less than T in the laboratory."""
        tc = np.maximum(tc, 1.0e-150)
        return np.clip((T - tc - self.less * (tc + self.mass)) / (self.sinh * self._momentum(tc)), -1.0, 1.0)

    def _atCosine(self, tc, mu):
        """The two cosines in the centre of mass between which that product has less than mu in the laboratory."""
        tc = np.maximum(tc, 1.0e-150)
        g = np.minimum(self.sinh / self.cosh * (tc + self.mass) / self._momentum(tc), 1.0e8)
        s = self.cosh ** 2 * (1.0 - mu * mu)
        square = mu * mu + s * (1.0 - g * g)
        root = np.abs(mu) * np.sqrt(np.maximum(square, 0.0))
        upper = np.clip((np.where(mu >= 0, root, -root) - s * g) / (mu * mu + s), -1.0, 1.0)
        lower = np.clip((-root - s * g) / (mu * mu + s), -1.0, 1.0)
        slow = g > 1.0                                              # every cosine is reached at two, or at none
        never = slow & ((square < 0) | (mu <= 0))
        return np.where(never, -1.0, upper), np.where(slow & ~never, lower, -1.0)

    def joint(self, T, mu, order=4):
        """The probability below every pair of a laboratory energy (rows) and a cosine (columns)."""
        T = np.maximum(np.asarray(T, dtype=float), 0.0)
        out, whole = np.zeros((T.size, mu.size)), 0.0
        s, w = _gauss(order)
        for weight, law, low, high in self.parts:
            if self.line is not None:
                upper, lower = self._atCosine(self.line, mu)
                energy = law.cumulative(None, self._atEnergy(self.line, T))[:, None]
                out += weight * (np.minimum(energy, law.cumulative(None, upper)) - np.minimum(energy, law.cumulative(None, lower)))
                whole += weight
                continue
            values, slope = law.tables()
            if _native is not None and slope is not None:
                ends = np.sqrt([low, high])
                even = np.concatenate([np.linspace(*ends, 65), np.sqrt(self.rest * _SLOW) if self.mass > 0 else []])
                whole += weight * _native.joint(*map(np.ascontiguousarray, (
                    T, even, mu, law.energies, values, *slope, s, w, _CONE, self._frame(weight, law, low, high))), out)
                continue
            scale = (high - low) / (law.energies[-1] - law.energies[0])

            def points(start, stop):
                v = start[:, None] + (stop - start)[:, None] * s
                tc = (v * v).ravel()
                f, shape = law.shapes(np.clip(law.energies[0] + (tc - low) / scale, law.energies[0], law.energies[-1]))
                return tc, f * (2.0 * v * (stop - start)[:, None] * w).ravel() / scale, shape

            def summed(values):
                return np.concatenate([[0.0], np.cumsum(values.reshape(-1, order).sum(axis=1))])

            # an energy T leaves out all the products slower than a, none faster than b; between them, what is below T
            # and mu changes from one bound to the other at the only energy with that T and mu
            first, last = (np.sqrt(np.clip(e, low, high)) for e in self._window(T))
            change = np.sqrt(np.clip(self._centre(T[:, None], mu)[1], low, high))
            change = np.clip(change, first[:, None], last[:, None])
            # and none slower than the centre of mass is sent beyond an angle
            p = self.mass * self.sinh * np.sqrt((1.0 - mu) * (1.0 + mu)) if self.mass > 0 else np.zeros(mu.size)
            cone = np.sqrt(np.where(mu > 0, p * p / (np.sqrt(p * p + self.mass ** 2) + self.mass + 1.0e-300), self.rest))
            start = np.clip(cone, first[:, None], change)
            nodes = np.sqrt(low + (law.energies - law.energies[0]) * scale)
            cuts = self._cuts(nodes, first, last, np.concatenate([start, change], axis=1))
            row, panel = np.nonzero(np.diff(cuts))
            tc, mass, shape = points(cuts[row, panel], cuts[row, panel + 1])
            part = mass * law.cumulative(shape, self._atEnergy(tc, np.repeat(T[row], order))[:, None])[:, 0]
            below = np.zeros(cuts.shape)
            below[row, panel + 1] = part.reshape(-1, order).sum(axis=1)
            below = np.cumsum(below, axis=1)
            row = np.arange(T.size)[:, None]
            energyStart, energyChange = (below[row, (cuts[:, None, :] < at[:, :, None]).sum(axis=2)] for at in (start, change))
            energyWhole = below[:, -1:]

            even = np.concatenate([nodes, np.linspace(nodes[0], nodes[-1], 65)])
            if self.mass > 0:
                even = np.concatenate([even, np.sqrt(self.rest * _SLOW)])
            for j, cosine in enumerate(mu):
                bends = even
                if self.mass > 0:
                    bends = np.concatenate([bends, cone[j] * _CONE])
                bends = bends[(bends >= nodes[0]) & (bends <= nodes[-1])]
                cut = np.unique(np.concatenate([bends, first, last, start[:, j], change[:, j]]))
                tc, mass, shape = points(cut[:-1], cut[1:])
                upper, lower = (mass * law.cumulative(shape, c[:, None])[:, 0] for c in self._atCosine(tc, cosine))
                lower, between = summed(lower), summed(upper - lower)
                found = np.where(T >= self.rest, between[np.searchsorted(cut, first)], 0.0)
                for begin, end, energy in ((start[:, j], change[:, j], energyChange[:, j] - energyStart[:, j]),
                                           (change[:, j], last, energyWhole[:, 0] - energyChange[:, j])):
                    inside, i, k = ((begin + end) / 2.0) ** 2, np.searchsorted(cut, begin), np.searchsorted(cut, end)
                    limit = self._atEnergy(inside, T)
                    top, bottom = self._atCosine(inside, cosine)
                    found += np.where(limit >= top, between[k] - between[i],
                                      np.where(limit <= bottom, 0.0, energy - (lower[k] - lower[i])))
                out[:, j] += weight * found
            whole += weight * mass.sum()
        return out / whole


def onThreads(function, items, compiled=True) -> list:
    """``[function(item) for item in items]``, on the threads of the processing where most of the work is ``compiled``."""
    from kika.processing.workers import pool_default, resolve

    items, count = list(items), resolve(None, pool_default()) if compiled and _native is not None else 1
    if count < 2 or len(items) < 2:
        return [function(item) for item in items]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(count, len(items))) as pool:
        return list(pool.map(function, items))


def nothingMade(production, *energies) -> bool:
    """Whether nothing is made at any of the incident energies."""
    return production is not None and not any(production(e) > 0 for e in energies)


def justOpen(low, high, middle, width) -> bool:
    """Whether two incident energies are as near as they get where the channel of a product has just opened."""
    return high - low <= width * high and middle.top <= max(middle.rest, JUST_OPEN * width * middle.outerDomainValue)


class _Stated:
    """What is common to the products stated in the centre of mass: ``energies``, and ``at(energy, k)``."""

    projectile = 0.0

    def meanEnergy(self, energies):
        """The mean laboratory energy (eV) at incident energies; the first and last law hold outside their range."""
        from ..kinematics import Boost

        energy, _, along = self.moments(energies)
        boost = Boost(np.clip(energies, self.energies[0], self.energies[-1]), self.A, self.projectile)
        return boost.toLab(energy, along, self.mass)

    def moments(self, energies):
        """The rows ``<T>``, ``<T^2>`` and ``<p mu>`` of the centre of mass at incident energies; it remembers them."""
        known, energies = self.__dict__.setdefault("_known", {}), np.clip(energies, self.energies[0], self.energies[-1]).tolist()
        for e in energies:
            if e not in known:
                known[e] = self.at(e).moments()
        return np.array([known[e] for e in energies]).T

    @property
    def width(self) -> float:
        """The spread of the photon energy by the motion of the target nuclei, relative."""
        from ..kinematics import NEUTRON_REST_ENERGY

        return float(np.sqrt(1.0e6 * BOLTZMANN_CONSTANT * ROOM / (self.A * NEUTRON_REST_ENERGY)))

    def emissions(self, options: TabulationOptions, production=None):
        """The emissions at the incident energies a table needs, in order."""
        def misses(a, b, middle):
            low, high = a.outerDomainValue, b.outerDomainValue
            if nothingMade(production, low, middle.outerDomainValue, high) or justOpen(low, high, middle, self.width):
                return 0.0
            miss = _unitBaseMiss(a, b, middle)
            if miss <= INCIDENT_PART * options.rtol and abs(2.0 * middle.outerDomainValue - low - high) <= 1.0e-3 * (high - low):
                miss = _unitBaseMiss(a, b, middle, FINE_PARTS, FINE_COSINES)
            return miss * INCIDENT_SHARE / INCIDENT_PART

        def above(k):
            """The emissions after the one stated in place ``k`` and up to the next one."""
            ends = [self.at(self.energies[i], i) for i in (k, k + 1)]
            found = ends if self.energies[k + 1] <= self.energies[k] else betweenEnergies(self.at, ends, options, misses=misses)
            for emission in found:
                emission._shares.clear()
            return found[1:]

        out = [self.at(self.energies[0], 0)]
        for found in onThreads(above, range(self.energies.size - 1), out[0].line is None):
            out += found
        for here, above in zip(out[-2::-1], out[:0:-1]):
            if here.outerDomainValue >= above.outerDomainValue:
                here.outerDomainValue = float(np.nextafter(above.outerDomainValue, -np.inf))
        return out


class BoostedProduct(_Stated):
    """A product stated in the centre of mass at some incident energies.

    ``laws`` holds one law per incident energy (eV), ``A`` is the target's mass in neutron
    masses, ``mass`` the product's rest energy and ``projectile`` the projectile's, in eV.
    With ``cartesian`` the law between two incident energies is read at a fixed outgoing
    energy, otherwise by unit base.
    """

    def __init__(self, energies, laws, A: float, mass: float, projectile: float = 0.0, *, cartesian: bool = False):
        self.energies = np.asarray(energies, dtype=float)
        self.A, self.mass, self.projectile = float(A), float(mass), float(projectile)
        spans = [(law.energies[0], law.energies[-1]) for law in laws]
        if cartesian:
            ends = min(low for low, _ in spans), max(high for _, high in spans)
            laws = [law.widened(*ends) for law in laws]
            spans = [ends] * len(laws)
        self.laws, self.spans = laws, spans

    def at(self, energy: float, k: int = None):
        """The emission at an incident energy, or at the one stated in place ``k``."""
        from ..kinematics import Boost

        boost = Boost(energy, self.A, self.projectile)
        if k is not None:
            return _Emission(energy, [(1.0, self.laws[k], *self.spans[k])], boost, self.mass)
        if self.energies.size == 1:
            return self.at(energy, 0)
        i = int(np.clip(np.searchsorted(self.energies, energy, side="right") - 1, 0, self.energies.size - 2))
        r = (energy - self.energies[i]) / (self.energies[i + 1] - self.energies[i])
        low, high = ((1.0 - r) * self.spans[i][j] + r * self.spans[i + 1][j] for j in (0, 1))
        return _Emission(energy, [(w, self.laws[j], low, high) for w, j in ((1.0 - r, i), (r, i + 1)) if w > 0],
                         boost, self.mass)


class TwoBodyProduct(_Stated):
    """A two-body product: its cosines in the centre of mass at some incident energies, and the energy of its kinematics.

    ``laws`` holds a :class:`TwoBodyLaw` per incident energy, read at a fixed cosine between them. ``A`` is the
    target's mass in neutron masses, ``mass`` the product's rest energy and ``energy(E)`` its energy in the centre
    of mass, eV, zero up to ``threshold``. The tables start just above it: there every product has one velocity.
    """

    def __init__(self, energies, laws, A: float, mass: float, energy, threshold: float = 0.0):
        self.stated, self.laws = np.asarray(energies, dtype=float), laws
        if np.any(np.diff(self.stated) <= 0):
            raise NotImplementedError("a two-body product with a step in the incident energy")
        self.A, self.mass, self._energy = float(A), float(mass), energy
        first = max(self.stated[0], threshold * (1.0 + OPEN))
        self.energies = np.concatenate([[first], self.stated[self.stated > first * (1.0 + OPEN)]])

    def at(self, energy: float, k: int = None):
        from ..kinematics import Boost

        i = int(np.clip(np.searchsorted(self.stated, energy, side="right") - 1, 0, max(self.stated.size - 2, 0)))
        j = min(i + 1, self.stated.size - 1)
        r = 0.0 if j == i else float(np.clip((energy - self.stated[i]) / (self.stated[j] - self.stated[i]), 0.0, 1.0))
        line = float(self._energy(energy))
        return _Emission(energy, [(w, self.laws[n], line, line) for w, n in ((1.0 - r, i), (r, j)) if w > 0],
                         Boost(energy, self.A, 0.0), self.mass, line=line)

    def moments(self, energies):
        energies = np.clip(energies, self.energies[0], self.energies[-1])
        i = np.clip(np.searchsorted(self.stated, energies, side="right") - 1, 0, max(self.stated.size - 2, 0))
        j = np.minimum(i + 1, self.stated.size - 1)
        r = np.divide(energies - self.stated[i], self.stated[j] - self.stated[i], out=np.zeros(energies.size), where=j > i)
        r, cosine = np.clip(r, 0.0, 1.0), np.array([law.meanCosine for law in self.laws])
        T = self._energy(energies)
        return np.array([T, T * T, np.sqrt(T * (T + 2.0 * self.mass)) * (((1.0 - r) * cosine[i] + r * cosine[j]) / ((1.0 - r) + r))])


def boostedProduct(form, *, A: float, mass: float, zaEmitted: int, zaTarget: int, projectile: float = 0.0):
    """The :class:`BoostedProduct` of a model form stated in the centre of mass (photon projectile).

    Parameters
    ----------
    form
        A ``KalbachMann``, an ``EnergyAngular`` of Legendre series or an ``Uncorrelated``
        with an isotropic cosine and a tabulated energy.
    A : float
        Mass of the target in neutron masses.
    mass, projectile : float
        Rest energies of the product and of the projectile, eV.
    zaEmitted, zaTarget : int
        ZA of the product and of the target, for Kalbach's slope.

    Returns
    -------
    BoostedProduct
        Its laws. A photon's INT=2 is read at a fixed outgoing energy, everything else by unit base.

    Raises
    ------
    NotImplementedError
        For another form or interpolation.
    """
    from kika.algebra import LINLIN, evaluate

    from .correlated import _flat, _linlinXY
    from .incident import checkedLaws

    m = _m()
    if isinstance(form, m.KalbachMann):
        surface, laws = form.f, []
        slopes = _flat(form.a) if form.a is not None else None
        for k, (f, r) in enumerate(zip(_flat(form.f), _flat(form.r))):
            x, y, histogram = _linlinXY(f)
            xr, yr, _ = _linlinXY(r)
            if not np.array_equal(x, xr):
                raise NotImplementedError("a Kalbach-Mann fraction with energies of its own")
            if slopes is None:
                E = float(f.outerDomainValue)
                slope = lambda e, E=E: kalbachSlope(E, e, zaEmitted, zaTarget, 0)  # noqa: E731
                kept = (photonSlopeParameters(E, zaEmitted, zaTarget), np.zeros(0))
            else:
                xa, ya, _ = _linlinXY(slopes[k])
                slope = lambda e, xa=xa, ya=ya: evaluate(xa, ya, LINLIN, e, "hold")  # noqa: E731
                kept = (np.array(xa, dtype=float), np.array(ya, dtype=float))
            laws.append(KalbachLaw(x, y, yr, histogram, slope, kept))
        energies = [float(f.outerDomainValue) for f in _flat(form.f)]
    elif isinstance(form, m.EnergyAngular):
        surface, laws, energies = form.xys3d, [], []
        for table in form.xys3d.function2ds:
            nodes = list(table.function1ds)
            if not all(isinstance(n, m.Legendre) for n in nodes):
                raise NotImplementedError("a tabulated cosine in the centre of mass")
            c = np.zeros((len(nodes), max(1, max(len(n.coefficients) for n in nodes))))
            for row, n in zip(c, nodes):
                row[:len(n.coefficients)] = n.coefficients
            laws.append(LegendreLaw([n.outerDomainValue for n in nodes], c, table.interpolation == m.Interpolation.flat))
            energies.append(float(table.outerDomainValue))
    elif isinstance(form, m.Uncorrelated) and isinstance(form.angular, m.Isotropic2d) \
            and isinstance(form.energy, (m.XYs2d, m.Regions2d)):
        surface, tables = form.energy, _flat(form.energy)
        laws = [LegendreLaw(x, y[:, None], histogram) for x, y, histogram in map(_linlinXY, tables)]
        energies = [float(t.outerDomainValue) for t in tables]
    else:
        raise NotImplementedError(f"a {type(form).__name__} in the centre of mass has no table in the laboratory here")
    read = set(checkedLaws(surface, (2, 12, 22), "a product in the centre of mass"))
    if not mass and len(read) > 1:
        raise NotImplementedError("a photon with two interpolations between incident energies")
    return BoostedProduct(energies, laws, A, mass, projectile, cartesian=not mass and read == {2})


def twoBodyLaws(angular, options: TabulationOptions = TabulationOptions()):
    """``(energies, laws)`` of a :class:`TwoBodyProduct`, from the model's ``P(mu|E)`` in the centre of mass.

    A tabulated cosine is used as it is; a Legendre series, or one with another law between incident
    energies than lin-lin, goes through a table a tenth of the tolerance away.
    """
    from .angular import tabulateAngular
    from .correlated import _flat, _linlinXY

    m = _m()
    if angular is None or isinstance(angular, m.Isotropic2d):
        return [0.0], [TwoBodyLaw(np.array([-1.0, 1.0]), np.array([0.5, 0.5]))]
    direct = isinstance(angular, m.XYs2d) and angular.interpolation == m.Interpolation.linlin and all(
        isinstance(t, m.XYs1d) and t.interpolation == m.Interpolation.linlin and min(t.ys) >= 0 for t in angular.function1ds)
    if direct:
        tables = [_linlinXY(t)[:2] for t in _flat(angular)]
    else:
        angular, _ = tabulateAngular(angular, replace(options, rtol=FINE_SHARE * options.rtol, atol=FINE_SHARE * options.atol))
        tables = [(t.xs, t.pdf) for t in angular.function1ds]
    return [float(t.outerDomainValue) for t in angular.function1ds], [TwoBodyLaw(*map(np.asarray, t)) for t in tables]


def _unitBaseMiss(a, b, middle, parts=PARTS, cosines=COSINES) -> float:
    """The largest distance between the joint cumulative of ``middle`` and the one read at its energy from ``a`` and ``b``."""
    r = (middle.outerDomainValue - a.outerDomainValue) / (b.outerDomainValue - a.outerDomainValue)
    low, high = (1.0 - r) * a.low + r * b.low, (1.0 - r) * a.high + r * b.high
    if middle.line is None:
        cosines = middle.places(cosines)
        read = (1.0 - r) * a.shares(parts, cosines) + r * b.shares(parts, cosines)
        return float(np.max(np.abs(read - middle.joint(low + parts * (high - low), cosines))))
    T, cosines = middle.low + parts * (middle.high - middle.low), middle.places(cosines)
    u = np.clip((T - low) / max(high - low, 1e-300), 0.0, 1.0)
    read = sum(w * at.joint(at.low + u * (at.high - at.low), cosines) for w, at in ((1.0 - r, a), (r, b)))
    read[T < low] = 0.0
    return float(np.max(np.abs(read - middle.joint(T, cosines))))


def _served(x, p):
    """The ends of what each node of a lin-lin density serves, in energy, and the probability of it."""
    from kika.algebra import cumulative_integral
    from kika.algebra.laws import LINLIN

    from .joint import _halves

    c = cumulative_integral(x, p, LINLIN)
    ends = np.concatenate([x[:1], _halves(x, p)[0], x[-1:]])
    c = c / c[-1]
    return ends, np.diff(np.concatenate([[0.0], (c[1:] + c[:-1]) / 2.0, [1.0]]))


def _spectrum(emission, options):
    """``(x, p, ends)``: the outgoing energies and the density there, and the ends of what each node serves."""
    from kika.algebra import cumulative_integral
    from kika.algebra.laws import LINLIN

    kinks = emission.kinks()
    # after a very low one the first panel is so wide that the rounding of the density counts: it is closed at once
    kinks = np.concatenate([kinks, kinks[kinks < 1.0e-6 * emission.high] * (1.0 + 1.0e-9)])
    seeds = np.concatenate([kinks, np.linspace(emission.low, emission.high, 65), emission.rest * _DRAG])
    seeds = seeds[(seeds >= emission.low) & (seeds <= emission.high)]
    x, p = refine(emission.spectrum, seeds,
                  replace(options, rtol=FINE_SHARE * options.rtol, atol=FINE_SHARE * options.atol))
    kept, _ = _thinned(x, p, options, options.atol / options.rtol, MARGINAL_SHARE)
    x, p, known = x[kept], p[kept], {}
    while True:
        ends, mass = _served(x, p)
        c = cumulative_integral(x, p, LINLIN)
        marginal = np.max(np.abs(c / c[-1] - emission.joint(x, np.ones(1))[:, 0]))
        limit = JOINT_SHARE * options.rtol - marginal
        # what is below an energy inside a zone is off by at most a quarter of the zone
        wide = np.flatnonzero(mass > 4.0 * limit)
        zones = list(zip(ends[wide].tolist(), x[wide].tolist(), ends[wide + 1].tolist()))
        new = [z for z in zones if z not in known]
        known.update(zip(new, _insideMiss(emission, *np.array(new).reshape(-1, 3).T, limit)))
        bad = wide[np.array([known[z] for z in zones]) > limit]
        if not bad.size:
            return x, p, ends
        cut = np.unique(np.concatenate([bad - 1, bad]))
        cut = cut[(cut >= 0) & (cut < x.size - 1)]
        if x.size + cut.size > options.maxPoints:
            raise ValueError(f"the cosine tables of {options.maxPoints} outgoing energies do not keep the joint "
                             f"distribution within {JOINT_SHARE * options.rtol:.1e}")
        new = (x[cut] + x[cut + 1]) / 2.0
        x, p = np.insert(x, cut + 1, new), np.insert(p, cut + 1, emission.spectrum(new))


def _insideMiss(emission, low, middle, high, limit):
    """How far one cosine table for the energies from low to high takes the joint cumulative inside.

    Between two cosines both cumulatives grow, which bounds the distance there: an interval is halved while
    its bound is over ``limit`` and nothing found in its zone is.
    """
    worst, todo = np.zeros(low.size), np.arange(low.size)
    cosines = emission.places(COSINES)
    joined, last = np.ones(cosines.size - 1, dtype=bool), None
    for _ in range(HALVINGS):
        if not todo.size:
            break
        a, b = low[todo], high[todo]
        inside = [(a + middle[todo]) / 2.0, middle[todo], (middle[todo] + b) / 2.0]
        at = np.unique(np.concatenate([a, b, *inside]))
        if last is None:
            joint = emission.joint(at, cosines)
        else:
            known = np.isin(cosines, last[1])
            joint = np.empty((at.size, cosines.size))
            joint[:, known] = last[2][np.ix_(np.searchsorted(last[0], at), np.searchsorted(last[1], cosines[known]))]
            joint[:, ~known] = emission.joint(at, cosines[~known])
        below, above = (joint[np.searchsorted(at, v)] for v in (a, b))
        shape = (above - below) / np.maximum(above - below, 1e-300)[:, -1:]
        bound = np.zeros((todo.size, joined.size))
        for v in inside:
            part = joint[np.searchsorted(at, v)] - below
            whole = part[:, -1:] * shape
            worst[todo] = np.maximum(worst[todo], np.max(np.abs(part - whole), axis=1))
            bound = np.maximum(bound, np.maximum(part[:, 1:] - whole[:, :-1], whole[:, 1:] - part[:, :-1]))
        doubt = (bound > limit) & joined & (worst[todo] <= limit)[:, None]
        todo, cut = todo[doubt.any(axis=1)], np.flatnonzero(doubt.any(axis=0))
        ends = np.column_stack([cosines[cut], (cosines[cut] + cosines[cut + 1]) / 2.0, cosines[cut + 1]])
        last = at, cosines, joint
        # the last cosine is always 1: the cumulative there is all that is below the energy
        cosines = np.unique(np.append(ends, 1.0))
        joined = np.isin(cosines[:-1], ends[:, :2])
    return worst


#: Energies added to a spectrum, in units of that of a product at rest in the centre of mass.
_DRAG = np.concatenate([np.geomspace(1e-3, 30.0, 20), 1.0 + np.outer([-1.0, 1.0], np.geomspace(1e-4, 0.3, 8)).ravel()])
#: Cosine tables are built as one problem, the ones of each node at its own place of the axis.
_APART = 4.0


def _cumulativeAt(x, y, at):
    """The integral of a lin-lin table from its first point to each of ``at``."""
    from kika.algebra import cumulative_integral, evaluate
    from kika.algebra.laws import LINLIN

    i = np.clip(np.searchsorted(x, at, side="right") - 1, 0, x.size - 2)
    return cumulative_integral(x, y, LINLIN)[i] + (at - x[i]) * (y[i] + evaluate(x, y, LINLIN, at)) / 2.0


def _thinned(x, p, options, floor, share):
    """``(kept, density)``: the points of a fine table that keep it, once both are normalised, and the density there.

    ``floor`` is the part of the largest density below which the error is absolute, or that density itself if
    negative; ``share`` the part of ``rtol`` the cumulative may move.
    """
    from kika.algebra import cumulative_integral, evaluate, thin_common_grid
    from kika.algebra.laws import LINLIN

    p = p / cumulative_integral(x, p, LINLIN)[-1]
    below = cumulative_integral(x, p, LINLIN)
    allowed = p + floor * p.max() if floor > 0 else np.maximum(p, -floor)
    # a step no wider than the table can say stays between its two points
    step = (np.diff(x) <= 2.5 * GRAIN) & (np.abs(np.diff(p)) > 0.5 * options.rtol * np.minimum(allowed[1:], allowed[:-1]))
    step = np.flatnonzero(step) if floor < 0 else np.zeros(0, dtype=int)
    for part in THIN_SHARE * options.rtol * 0.8 ** np.arange(12):
        kept = thin_common_grid(x, p[None, :], rtol=part, atol=part * abs(floor) * (p.max() if floor > 0 else 1.0))
        kept = np.unique(np.concatenate([np.arange(x.size)[np.asarray(kept)], step, step + 1]))
        y = p[kept] / cumulative_integral(x[kept], p[kept], LINLIN)[-1]
        off = np.abs(evaluate(x[kept], y, LINLIN, x) - p) / allowed
        shift = np.abs(_cumulativeAt(x[kept], y, x) - below)
        if off.max() <= (1.0 - 2.0 * FINE_SHARE) * options.rtol and shift.max() <= share * options.rtol:
            return kept, y
    return np.arange(x.size), p


def _cosines(emission, ends, options):
    """The cosine table ``(cosines, density)`` of every zone of outgoing energies."""
    from kika.algebra import refine as refined

    low, high = ends[:-1], ends[1:]
    seeds = np.append(np.linspace(-1.0, 1.0, 17), 1.0 - GRAIN)
    grids = [np.unique(np.concatenate([seeds, emission.crossings(a), emission.crossings(b), emission.edges(a, b)]))
             for a, b in zip(low, high)]
    owner = np.repeat(np.arange(low.size), [g.size for g in grids])
    x = np.concatenate(grids)

    def density(mu, zone):
        return emission.zone(low[zone], high[zone], mu)

    y = density(x, owner)
    # the probability of a zone, not the one the table of the energy gives it: they differ where little is emitted
    short, whole = np.diff(emission.joint(ends, np.array([1.0 - GRAIN, 1.0])), axis=0).T
    rough = np.bincount(owner[:-1], (np.diff(owner) == 0) * np.diff(x) * (y[1:] + y[:-1]) / 2.0, minlength=low.size)
    whole = np.where(whole > 1.0e-12, whole, rough)
    scale = 1.0 / np.maximum(whole, 1e-300)
    active = np.diff(owner) == 0
    zones = owner
    place = x + _APART * owner

    def values(q, at):
        zone = zones[at]
        return density(np.clip(q - _APART * zone, -1.0, 1.0), zone) * scale[zone]

    found = refined(place, y * scale[owner], values,
                    lambda actual, chord: np.abs(actual - chord) / (FINE_SHARE * options.rtol * np.maximum(actual, COSINE_FLOOR)),
                    active=active & (whole[owner[:-1]] > 0), max_passes=60, unresolvable="accept",
                    snap=lambda q: np.round(q / GRAIN) * GRAIN)
    zone = np.floor((found.x + 1.5) / _APART).astype(int)
    tables = []
    for k in range(low.size):
        at = zone == k
        mu, p = np.clip(found.x[at] - _APART * k, -1.0, 1.0), found.y[at]
        mu[[0, -1]] = -1.0, 1.0
        if not whole[k] > 0:
            tables.append((np.array([-1.0, 1.0]), np.array([0.5, 0.5])))
            continue
        if not p.any():                                             # a cone narrower than a cosine can say
            tables.append((np.array([-1.0, 1.0 - GRAIN, 1.0]), np.array([0.0, 0.0, 2.0 / GRAIN])))
            continue
        last = (whole[k] - short[k]) / whole[k]
        if last > LAST_STEP and mu[-1] - mu[-2] < 1.5 * GRAIN:
            p[-1] = max(2.0 * last / GRAIN - p[-2], p[-2])
        kept, p = _thinned(mu, p, options, -COSINE_FLOOR, COSINE_SHARE)
        tables.append((mu[kept], p))
    return tables


def _lineTables(emission, options):
    """``(x, p, tables)`` of a two-body product: the outgoing energies, the density there and the cosines of each node's zone.

    The energy fixes the cosine, so what a zone loses is a quarter of its probability, whatever its width.
    """
    from kika.algebra import cumulative_integral, evaluate
    from kika.algebra.laws import LINLIN

    kinks = emission.kinks()
    c = np.linspace(-1.0, 1.0, 4097)
    below = sum(w * law.cumulative(None, c) for w, law, *_ in emission.parts)
    count = int(np.ceil(1.0 / (4.0 * LINE_SHARE * options.rtol)))
    # the energy is linear in the cosine of the centre of mass
    place = lambda c: emission.low + (emission.high - emission.low) * (1.0 + c) / 2.0  # noqa: E731
    x = np.unique(place(evaluate(below, c, LINLIN, np.linspace(0.0, below[-1], count + 1), "hold")))
    x[[0, -1]] = emission.low, emission.high
    exact = emission.spectrum(kinks)
    while True:
        p = emission.spectrum(x)
        off = np.abs(evaluate(x, p, LINLIN, kinks, "hold") - exact) > 0.5 * (options.rtol * exact + options.atol * p.max())
        c = cumulative_integral(x, p, LINLIN)
        marginal = np.max(np.abs(c / c[-1] - emission.joint(x, np.ones(1))[:, 0]))
        ends, mass = _served(x, p)
        wide = np.flatnonzero(mass > 4.0 * (LINE_SHARE * options.rtol - marginal) * (1.0 + 1.0e-6))
        cut = np.unique(np.concatenate([wide - 1, wide]))
        cut = cut[(cut >= 0) & (cut < x.size - 1)]
        if not off.any() and not cut.size:
            break
        if x.size + cut.size > options.maxPoints:
            raise ValueError(f"{options.maxPoints} outgoing energies do not keep the joint distribution of a two-body "
                             f"product within {LINE_SHARE * options.rtol:.1e}")
        x = np.unique(np.concatenate([x, kinks[off], (x[cut] + x[cut + 1]) / 2.0]))
    cuts = emission._atEnergy(emission.line, ends)
    cuts[[0, -1]] = -1.0, 1.0
    return x, p, _lineCosines(emission, cuts, options)


def _lineCosines(emission, cuts, options):
    """The cosine table of each zone of a two-body product, between two cosines of the centre of mass."""
    turn = emission._farthest()
    bends = np.unique(np.concatenate([law.cosines for _, law, *_ in emission.parts]))
    low, high = cuts[:-1], cuts[1:]
    floors = COSINE_FLOOR * np.diff(sum(w * law.cumulative(None, cuts) for w, law, *_ in emission.parts))
    # most of them are straight between their ends
    inner = low + np.outer([0.25, 0.5, 0.75], high - low)
    ends, density = np.stack([emission._sent(low), emission._sent(high)]), np.stack([emission._back(low), emission._back(high)])
    at, exact = emission._sent(inner), emission._back(inner)
    part = np.divide(at - ends[0], ends[1] - ends[0], out=np.zeros_like(at), where=ends[1] != ends[0])
    chord = density[0] + part * (density[1] - density[0])
    straight = np.all(np.abs(chord - exact) <= 0.5 * options.rtol * exact, axis=0) & (np.min(density, axis=0) > 0)
    if turn is not None:
        straight &= ~((low < turn) & (turn < high))
    order = np.where(ends[0] < ends[1], [[0], [1]], [[1], [0]])
    tables = list(zip(*(np.take_along_axis(v, order, axis=0).T for v in (ends, density))))
    for k in np.flatnonzero(~straight):
        if turn is not None and low[k] < turn < high[k]:
            tables[k] = _aroundTurn(emission, low[k], high[k], bends, options, floors[k])
        else:
            tables[k] = _halved(emission, np.unique(np.concatenate(
                [[low[k], high[k]], bends[(bends > low[k]) & (bends < high[k])]])), options, floors[k])
    return tables


def _halved(emission, c, options, floor):
    """A cosine table on one side of the farthest cosine, its points halved until the density is straight between them."""
    for _ in range(40):
        mu, p = emission._sent(c), emission._back(c)
        middle = (c[1:] + c[:-1]) / 2.0
        at, exact = emission._sent(middle), emission._back(middle)
        chord = p[:-1] + (at - mu[:-1]) * np.diff(p) / np.diff(mu)
        bad = np.abs(chord - exact) > 0.5 * options.rtol * np.maximum(exact, floor)
        if not bad.any():
            break
        c = np.sort(np.concatenate([c, middle[bad]]))
    order = np.argsort(mu)
    return mu[order], p[order]


def _aroundTurn(emission, low, high, bends, options, floor):
    """The cosine table of a zone with the farthest cosine: two energies at each one, and a density that diverges there."""
    turn = emission._farthest()
    first = float(emission._sent(turn))
    ends = np.sort(emission._sent(np.array([low, high])))
    if ends[1] - first < 2.0 * GRAIN:
        first = min(first, 1.0 - GRAIN)
        return np.array([first, first + GRAIN]), np.full(2, 1.0 / GRAIN)
    bends = emission._sent(bends[(bends > low) & (bends < high)])
    # steps of a grain, and of 6 % once that is more
    far = 1.06 ** np.arange(np.ceil(np.log(max((ends[1] - first) / (17.0 * GRAIN), 1.0)) / np.log(1.06)))
    mu = np.concatenate([[first], first + GRAIN * np.concatenate([np.arange(2.0, 17.0), 17.0 * far]), bends, ends,
                         [ends[0] + GRAIN]])
    mu = np.unique(mu[(mu >= first) & (mu <= ends[1])])
    mu = mu[np.concatenate([[True], np.diff(mu) >= 0.5 * GRAIN])]
    ahead = emission._sent(np.array(high)) > emission._sent(np.array(low))

    def density(mu):
        upper, lower = emission._atCosine(emission.line, np.maximum(mu, first + GRAIN))
        far, near = (upper, lower) if ahead else (lower, upper)
        return emission._back(far) + np.where(mu <= ends[0], emission._back(near), 0.0)

    p = density(mu)
    for _ in range(40):
        a, h = mu[:-1, None], np.diff(mu)[:, None]
        inside = a + h * PARTS[None]
        exact = density(inside)
        off = np.abs(p[:-1, None] + np.diff(p)[:, None] * PARTS - exact) > 0.5 * options.rtol * np.maximum(exact, floor)
        bad = off.any(axis=1) & (h[:, 0] > 2.0 * GRAIN)
        if not bad.any():
            break
        mu = np.sort(np.concatenate([mu, (mu[:-1] + mu[1:])[bad] / 2.0]))
        p = density(mu)
    p[0] = 3.0 * p[1]                                       # the integral of an inverse square root from its edge
    return mu, p


def tabulateBoosted(product, options: TabulationOptions, *, production=None):
    """The tables in the laboratory of a product stated in the centre of mass, and the exact emissions they are of.

    Parameters
    ----------
    product : BoostedProduct or TwoBodyProduct
        The law of the product at its incident energies.
    options : TabulationOptions
        ``rtol`` and ``atol`` bound the density of the energy, ``rtol`` that of each cosine
        table, and half of ``rtol`` the joint cumulative, a quarter more between two incident energies.
    production : callable, optional
        ``production(E)``: how much of the product is made at an incident energy, in any unit.
        Nothing is asked between two energies where nothing is made.

    Returns
    -------
    tuple
        ``(EnergyAngularMC, emissions)``, the emission at the incident energy of each table.
    """
    m = _m()
    emissions = product.emissions(options, production)

    def tables(emission):
        energy = emission.outerDomainValue
        if emission.line is not None:
            x, p, cosines = _lineTables(emission, options)
        else:
            x, p, ends = _spectrum(emission, options)
            cosines = _cosines(emission, ends, options)
        return (pdfTable(x, p, options=options, outer=energy)[0],
                m.XYs2d(function1ds=pdfTables(cosines, x, options=options), outerDomainValue=energy))

    spectra, angular = zip(*onThreads(tables, emissions, emissions[0].line is None))
    return m.EnergyAngularMC(energy=m.XYs2d(function1ds=list(spectra)), energyAngular=m.XYs3d(function2ds=list(angular)),
                             label="MonteCarlo", productFrame=m.Frame.lab), emissions
