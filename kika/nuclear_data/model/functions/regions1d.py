"""GNDS-2.1 §6.4.1 ``regions1d``: one function per interpolation region.

**This is the fix for the "dominant scheme" problem.** The flat
``CrossSection`` keeps a single ``interpolation`` string chosen by
``_dominant_interpolation`` and hides the real ``(NBT, INT)`` regions in
``metadata["interpolation_regions"]``. Anything that reads the attribute rather
than the metadata silently interpolates part of the table under the wrong law.
``regions1d`` has no dominant scheme: every region is its own function with its
own rule, which is what the data actually is.

**Bit-exactness for continuous adjacent regions.** ``evaluate`` rebuilds
the ENDF ``(NBT, INT)`` pairs and
makes a single call to ``kika.processing.interpolation.interpolate_1d`` over the
concatenated grid — the same call, on the same arrays, that the flat path makes.
Discontinuous or separated supports are evaluated region by region with the
same interpolator. Shared boundaries belong to the right region. A gap cannot
be flattened into a TAB1 curve without inventing data and raises explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike

from ..axes import Axes
from ..enums import ENDF_INT_TO_INTERPOLATION, INTERPOLATION_TO_ENDF_INT, Interpolation
from .base import Function1d, OutOfRange, _interpolate_1d
from .xys1d import XYs1d

__all__ = ["Regions1d", "curvesOnDomains"]


@dataclass
class Regions1d(Function1d):
    """A piecewise function: a list of ``XYs1d``, one per region.

    Each region has its own interpolation rule, so no rule dominates the others. In
    the ENDF layout (``fromEndfRegions`` and ``toEndfRegions``) the regions are the
    ``(NBT, INT)`` pairs of a TAB1 record, ``NBT`` being cumulative. Consecutive
    regions share their boundary abscissa; at a shared boundary the right region
    owns the value. ``evaluate(x, outOfRange)`` takes ``"zero"`` (the default),
    ``"hold"`` or ``"raise"`` for points outside the domain. Regions that are not
    adjacent, or that jump at a shared boundary, are evaluated region by region,
    and a gap cannot be flattened by ``toEndfRegions``, which raises ``ValueError``.

    Attributes
    ----------
    function1ds
        The regions (``XYs1d``) in ascending order.
    axes
        The axes object carrying the units of the abscissa and the ordinate, or
        None.
    label : str, optional
        The style (form) this function belongs to inside a multi-form container.
    outerDomainValue : float, optional
        The coordinate of the next dimension up when the function sits inside a
        two-dimensional one.
    index : int, optional
        The position of the function when it sits inside another ``regions1d``.
    """

    function1ds: List[XYs1d] = field(default_factory=list)
    axes: Optional[Axes] = None
    label: Optional[str] = None
    outerDomainValue: Optional[float] = None
    index: Optional[int] = None

    def __len__(self) -> int:
        return len(self.function1ds)

    @property
    def domainMin(self) -> float:
        if not self.function1ds:
            return float("nan")
        return self.function1ds[0].domainMin

    @property
    def domainMax(self) -> float:
        if not self.function1ds:
            return float("nan")
        return self.function1ds[-1].domainMax

    # ------------------------------------------------------------------
    # The ENDF shape, in and out
    # ------------------------------------------------------------------

    @classmethod
    def fromEndfRegions(
        cls,
        xs: ArrayLike,
        ys: ArrayLike,
        nbtIntPairs: Sequence[Tuple[int, int]],
        axes: Optional[Axes] = None,
        label: Optional[str] = None,
    ) -> "Regions1d":
        """Build from ENDF's one-grid-plus-``(NBT, INT)``-pairs layout.

        ``NBT`` is **cumulative** — region *i* ends at point ``NBT[i]``, counting
        from the start of the whole table, one-based. Reading it as a per-region
        count is the bug that made ``_dominant_interpolation`` always pick the
        last region instead of the widest; it is written out here so the next
        reader does not have to rediscover it.

        Regions share their boundary point: ENDF region *i* spans points
        ``[NBT[i-1] - 1, NBT[i] - 1]`` inclusive, so consecutive regions overlap
        in one abscissa. That overlap is preserved rather than trimmed, because
        it is what makes each region's own interpolation well defined at its
        lower edge.
        """
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        regions: List[XYs1d] = []
        previous = 0
        for order, (nbt, intCode) in enumerate(nbtIntPairs):
            stop = int(nbt)
            if stop <= previous:
                continue
            start = max(previous - 1, 0) if previous else 0
            regions.append(
                XYs1d(
                    xs=xs[start:stop],
                    ys=ys[start:stop],
                    interpolation=ENDF_INT_TO_INTERPOLATION[int(intCode)],
                    axes=axes,
                    index=order,
                )
            )
            previous = stop
        return cls(function1ds=regions, axes=axes, label=label)

    def toEndfRegions(self) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
        """The inverse of :meth:`fromEndfRegions`: one grid and ``(NBT, INT)`` pairs."""
        if not self.function1ds:
            return np.asarray([]), np.asarray([]), []
        xs = [self.function1ds[0].xs]
        ys = [self.function1ds[0].ys]
        pairs = [(len(self.function1ds[0]), self.function1ds[0].endfInterpolationCode)]
        for region in self.function1ds[1:]:
            if region.domainMin != xs[-1][-1]:
                raise ValueError("nonadjacent regions cannot be flattened without inventing data across a gap")
            # A jump needs both one-sided values at the shared abscissa.
            shared = region.ys[0] == ys[-1][-1]
            offset = 1 if shared else 0
            xs.append(region.xs[offset:])
            ys.append(region.ys[offset:])
            pairs.append((pairs[-1][0] + len(region) - offset, region.endfInterpolationCode))
        return np.concatenate(xs), np.concatenate(ys), pairs

    # ------------------------------------------------------------------

    def evaluate(
        self, x: Union[float, ArrayLike], outOfRange: OutOfRange = "zero"
    ) -> Union[float, np.ndarray]:
        """One call to the shared interpolator over the concatenated grid.

        Deliberately *not* "find the region, then evaluate it": that would be a
        second implementation of region look-up, and the acceptance test is that
        this reproduces the flat path exactly.
        """
        separated = any(a.domainMax != b.domainMin or a.ys[-1] != b.ys[0]
                        for a,b in zip(self.function1ds[:-1],self.function1ds[1:]))
        if not separated:
            xs, ys, pairs = self.toEndfRegions()
            return _interpolate_1d()(xs, ys, pairs, x, outOfRange)
        # Preserve independent supports and jumps. Right region owns a shared
        # boundary; ordinary continuous tables retain the legacy bit-exact path.
        energy = np.asarray(x,dtype=float)
        flat = energy.reshape(-1)
        values = np.zeros(len(flat))
        covered = np.zeros(len(flat),dtype=bool)
        previous = None
        for curve in self.function1ds:
            if previous is not None and curve.domainMin < previous:
                raise ValueError("overlapping regions")
            select = (flat >= curve.domainMin) & (flat <= curve.domainMax)
            values[select] = curve.evaluate(flat[select],outOfRange)
            covered |= select
            previous = curve.domainMax
        if outOfRange == "raise" and np.any(~covered):
            raise ValueError("energy outside region supports, including gaps")
        if outOfRange == "hold":
            values[flat < self.domainMin] = self.function1ds[0].ys[0]
            values[flat > self.domainMax] = self.function1ds[-1].ys[-1]
        elif outOfRange not in ("zero","raise"):
            raise ValueError("outOfRange must be zero, hold or raise")
        shaped = values.reshape(energy.shape)
        return float(shaped) if energy.ndim == 0 else shaped

    def __repr__(self) -> str:
        rules = ", ".join(f.interpolation.value for f in self.function1ds)
        return f"Regions1d(n_regions={len(self)}, [{rules}])"


def curvesOnDomains(form, domains: Sequence[Tuple[float, float]]) -> Optional[List[XYs1d]]:
    """*form*'s curves, cut at the edges of *domains* -- or ``None`` if they cannot be.

    For a table written with fewer regions than it was computed on: an ENDF
    TAB1 states a jump as the same energy twice, inside one region or at a
    region boundary alike, and NJOY reads at most 20 regions, so a writer may
    join a computed table's regions into one per law. A check that compares
    region by region gets them back here. Each ``(low, high)`` is cut out of
    the curve that spans it, from the **last** point at ``low`` to the
    **first** at ``high``: at a jump the region below keeps the left value and
    the one above the right; a point shared without a jump goes to both. A
    ``high`` at the table's end that starts no other domain keeps every point at it.
    Values are never touched; ``None`` when a domain edge is not a point of the
    table, so the caller's own check rejects it.
    """
    have = form.function1ds if isinstance(form, Regions1d) else [form]
    if len(have) == len(domains):
        return list(have)
    cut = []
    lows = {low for low, _ in domains}
    for low, high in domains:
        host = next((c for c in have if c.domainMin <= low and high <= c.domainMax), None)
        if host is None:
            return None
        xs, ys = np.asarray(host.xs), np.asarray(host.ys)
        start = int(np.searchsorted(xs, low, side="right")) - 1
        # At the table's own end, with no region above, a jump there is the closed end's value.
        last = high == xs[-1] and high not in lows
        stop = int(np.searchsorted(xs, high, side="right" if last else "left")) - last
        if start < 0 or stop >= xs.size or stop <= start or xs[start] != low or xs[stop] != high:
            return None
        cut.append(XYs1d(xs=xs[start:stop + 1].copy(), ys=ys[start:stop + 1].copy(),
                         interpolation=host.interpolation, axes=host.axes, index=len(cut)))
    return cut
