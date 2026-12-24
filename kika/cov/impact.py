"""What replacing a covariance by a corrected one does to the uncertainties it states."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = ["Impact", "SumChange", "measure_impact"]

#: Rows of the correlation comparison held in memory at once.
_CHUNK = 512
#: A relative variance change below this is arithmetic, not a change.
_SAME = 1e-9
#: A variance below this share of the largest of its component is negligible.
_NEGLIGIBLE = 1e-12
#: The text of an impact gives a change in the sd of a sum above this.
_SUM_SHOWN = 1e-4


@dataclass(frozen=True)
class SumChange:
    """The standard deviation of one weighted sum of bins, before and after.

    Attributes
    ----------
    name : str
        What is summed.
    where : str
        The bins summed: ``"all"``, or the first and last bin of a window.
    stated_sd, corrected_sd : float
        ``sqrt(wᵀ C w) / Σw``: for a relative covariance, the relative standard
        deviation of the sum. A negative ``wᵀ C w``, which only a matrix that is not
        positive semi-definite gives, counts as 0.
    """

    name: str
    where: str
    stated_sd: float
    corrected_sd: float


@dataclass(frozen=True)
class Impact:
    """How far a corrected covariance is from the stated one.

    Attributes
    ----------
    n_stated : int
        Rows with a positive stated variance.
    n_negligible : int
        Those among them below 1e-12 of the largest variance of their component. The
        variance and correlation figures leave them out, because the rounding of the file
        alone can move them by several per cent.
    negligible_variance_change_max : float
        Largest ``|C'_ii / C_ii - 1|`` of the negligible rows.
    n_rows_removed : int
        Rows whose variance the correction sets to zero on purpose. The variance figures
        leave them out, and so do the sums when no weights are given.
    variance_change_max, variance_change_median : float
        Largest and median ``|C'_ii / C_ii - 1|``.
    variance_change_at : str
        The bin of the largest change.
    n_variance_over_1pct : int
        Rows whose variance changes by more than 1 %.
    correlation_change_max : float
        Largest ``|ρ' - ρ|`` over the entries the correction does not remove.
    correlation_change_at : tuple of str
        Its two bins.
    correlation_stated, correlation_corrected : float
        ρ and ρ' of that entry. A stated ρ can exceed 1.
    n_removed : int
        Pairs of bins with a stated covariance that the correction sets to zero.
    removed_correlation_max : float
        Largest stated ``|ρ|`` among them.
    removed_correlation_at : tuple of str
        Its two bins.
    sums : tuple of SumChange
        Per component, the sum over all its bins and the window of consecutive bins
        whose standard deviation moves most, then the sums asked for.
    weighted : bool
        Whether the sums used weights given by the caller. If False, every bin counts
        the same.
    sum_rule_before, sum_rule_after : float
        ``max|Σ_j C_ij| / max|C|``, zero for the covariance of a normalised quantity.
    """

    n_stated: int
    n_negligible: int
    negligible_variance_change_max: float
    n_rows_removed: int
    variance_change_max: float
    variance_change_median: float
    variance_change_at: str
    n_variance_over_1pct: int
    correlation_change_max: float
    correlation_change_at: Tuple[str, ...]
    correlation_stated: float
    correlation_corrected: float
    n_removed: int
    removed_correlation_max: float
    removed_correlation_at: Tuple[str, ...]
    sums: Tuple[SumChange, ...]
    weighted: bool
    sum_rule_before: float
    sum_rule_after: float

    def __str__(self) -> str:
        parts = [f"variances up to {self.variance_change_max:.2%}"
                 + (f" ({self.variance_change_at})" if self.variance_change_at else "")]
        if self.correlation_change_max > 0:
            parts.append(f"correlation {self.correlation_stated:+.2f} to "
                         f"{self.correlation_corrected:+.2f} at most "
                         f"({' x '.join(self.correlation_change_at)})")
        if self.n_rows_removed:
            parts.append(f"{self.n_rows_removed} row(s) removed")
        if self.n_removed:
            parts.append(f"{self.n_removed} covariances removed (|rho| up to "
                         f"{self.removed_correlation_max:.3g})")
        worst = max(self.sums, key=lambda s: abs(s.corrected_sd - s.stated_sd), default=None)
        if worst is not None and abs(worst.corrected_sd - worst.stated_sd) > _SUM_SHOWN:
            parts.append(f"sd of the sum of {worst.name}, {worst.where}: "
                         f"{worst.stated_sd:.3g} to {worst.corrected_sd:.3g}")
        if self.sum_rule_before > 0 and self.sum_rule_after < 1e-3 * self.sum_rule_before:
            parts.append(f"row sums {self.sum_rule_before:.2g} to {self.sum_rule_after:.2g} "
                         "of the largest entry")
        return "; ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        """The impact as a JSON-ready dict."""
        out = asdict(self)
        for name in ("correlation_change_at", "removed_correlation_at", "sums"):
            out[name] = list(out[name])
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Impact":
        """The impact of a dict made by :meth:`to_dict`.

        Parameters
        ----------
        data : mapping
            The dict.

        Returns
        -------
        Impact
            The impact, equal to the one written.
        """
        values = {f.name: data[f.name] for f in fields(cls)}
        values["correlation_change_at"] = tuple(values["correlation_change_at"])
        values["removed_correlation_at"] = tuple(values["removed_correlation_at"])
        values["sums"] = tuple(SumChange(**s) for s in values["sums"])
        return cls(**values)


def _residual(matrix: np.ndarray) -> float:
    scale = float(np.max(np.abs(matrix))) if matrix.size else 0.0
    return float(np.max(np.abs(matrix.sum(axis=1)))) / scale if scale > 0 else 0.0


def _sum_sd(matrix: np.ndarray, weights: np.ndarray) -> float:
    total = float(np.sum(weights))
    if total == 0.0:
        return 0.0
    return float(np.sqrt(max(float(weights @ matrix @ weights), 0.0)) / abs(total))


def _window_sds(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """sd of the sum over bins ``a..b-1`` at ``[a, b]``, for every ``a < b``."""
    n = matrix.shape[0]
    acc = np.zeros((n + 1, n + 1))
    acc[1:, 1:] = np.cumsum(np.cumsum(matrix * np.outer(weights, weights), axis=0), axis=1)
    edge = np.diag(acc)
    variance = edge[None, :] + edge[:, None] - acc - acc.T
    width = np.concatenate([[0.0], np.cumsum(weights)])
    width = np.abs(width[None, :] - width[:, None])
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(width > 0, np.sqrt(np.clip(variance, 0.0, None)) / width, 0.0)
    return np.triu(out, 1)


def _component_sums(name, stated, corrected, weights, place):
    out = [SumChange(name, "all", _sum_sd(stated, weights), _sum_sd(corrected, weights))]
    if np.array_equal(stated, corrected):
        return out
    moved = np.abs(_window_sds(corrected, weights) - _window_sds(stated, weights))
    a, b = np.unravel_index(int(np.argmax(moved)), moved.shape)
    if moved[a, b] > 0:
        window = np.zeros_like(weights)
        window[a:b] = weights[a:b]
        where = place(a) if b == a + 1 else f"{place(a)} .. {place(b - 1)}"
        out.append(SumChange(name, where, _sum_sd(stated, window), _sum_sd(corrected, window)))
    return out


def measure_impact(
    stated: np.ndarray,
    corrected: np.ndarray,
    *,
    components: Optional[Mapping[str, slice]] = None,
    weights: Optional[Sequence[float]] = None,
    sums: Optional[Mapping[str, Sequence[float]]] = None,
    removed: Optional[np.ndarray] = None,
    place: Callable[[int], str] = lambda row: f"row {row}",
) -> Impact:
    """Compare a corrected covariance with the one the file states.

    Nothing is decomposed, so it works at any order. Both matrices are in the space the
    file states them in; a matrix corrected in log space goes back with ``expm1`` first.

    Parameters
    ----------
    stated, corrected : np.ndarray
        Square symmetric matrices of the same shape, with finite entries.
    components : mapping of str to slice, optional
        The rows of each reaction or Legendre order, by name. Default: all rows as one.
    weights : sequence of float, optional
        Weight of each row in the sums, for example the cross section times the bin
        width. Default: 1 for every row.
    sums : mapping of str to sequence of float, optional
        Further sums, each with one weight per row (0 leaves a row out).
    removed : np.ndarray of bool, optional
        Entries set to zero on purpose, compared apart from the rest even if a later
        projection gave them a small value. Default: the entries that end as zero.
    place : callable
        The text that identifies a row.

    Returns
    -------
    Impact
        The changes in variances, correlations and sums.

    Raises
    ------
    ValueError
        If the shapes differ, an entry is not finite, or a weight vector has the wrong
        length.
    """
    stated, corrected = np.asarray(stated, dtype=float), np.asarray(corrected, dtype=float)
    if stated.ndim != 2 or stated.shape[0] != stated.shape[1] or stated.shape != corrected.shape:
        raise ValueError(f"expected two square matrices of one shape, got {stated.shape} "
                         f"and {corrected.shape}")
    n = stated.shape[0]
    if not (np.isfinite(stated).all() and np.isfinite(corrected).all()):
        raise ValueError("both matrices need finite entries")
    vectors = {"weights": np.ones(n) if weights is None else np.asarray(weights, dtype=float)}
    vectors.update({name: np.asarray(v, dtype=float) for name, v in (sums or {}).items()})
    for name, vector in vectors.items():
        if vector.shape != (n,):
            raise ValueError(f"{name}: {vector.size} weights for {n} rows")

    before, after = np.diag(stated), np.diag(corrected)
    parts = components or {"all rows": slice(0, n)}
    live = np.flatnonzero(before > 0)
    small = np.zeros(n, dtype=bool)
    for rows in parts.values():
        small[rows] = before[rows] < _NEGLIGIBLE * np.max(before[rows], initial=0.0)
    small = small[live]
    dropped = (after == 0 if removed is None else np.diag(removed))[live]
    changes = np.abs(after[live] / before[live] - 1.0)
    judged = ~small & ~dropped
    change, judged = changes[judged], live[judged]
    worst = int(np.argmax(change)) if judged.size else 0

    sd = np.sqrt(np.clip(before, 0.0, None))
    sd_after = np.sqrt(np.clip(after, 0.0, None))
    kept = (0.0, None, 0.0, 0.0)
    n_removed, removed_worst = 0, (0.0, None)
    for start in range(0, live.size, _CHUNK):
        rows = live[start:start + _CHUNK]
        block, block_after = stated[np.ix_(rows, live)], corrected[np.ix_(rows, live)]
        rho = block / np.outer(sd[rows], sd[live])
        scale = np.outer(sd_after[rows], sd_after[live])
        rho_after = np.divide(block_after, scale, out=np.zeros_like(scale), where=scale > 0)
        upper = live[None, :] > rows[:, None]
        cut = block_after == 0 if removed is None else removed[np.ix_(rows, live)]
        gone = upper & (block != 0) & cut
        if gone.any():
            n_removed += int(gone.sum())
            size = np.where(gone, np.abs(rho), -1.0)
            i, j = np.unravel_index(int(np.argmax(size)), size.shape)
            if size[i, j] > removed_worst[0]:
                removed_worst = (float(size[i, j]), (int(rows[i]), int(live[j])))
        judged_pair = ~(small[start:start + _CHUNK, None] | small[None, :])
        moved = np.where(upper & ~gone & judged_pair, np.abs(rho_after - rho), 0.0)
        i, j = np.unravel_index(int(np.argmax(moved)), moved.shape)
        if moved[i, j] > kept[0]:
            kept = (float(moved[i, j]), (int(rows[i]), int(live[j])),
                    float(rho[i, j]), float(rho_after[i, j]))

    flat = vectors.pop("weights")
    if weights is None:
        flat[live[dropped]] = 0.0
    found = []
    for name, rows in parts.items():
        first = range(n)[rows].start
        found += _component_sums(name, stated[rows, rows], corrected[rows, rows], flat[rows],
                                 lambda k, first=first: place(first + k))
    found += [SumChange(name, "all", _sum_sd(stated, v), _sum_sd(corrected, v))
              for name, v in vectors.items()]
    return Impact(
        n_stated=int(live.size), n_negligible=int(small.sum()),
        negligible_variance_change_max=float(np.max(changes[small & ~dropped], initial=0.0)),
        n_rows_removed=int(dropped.sum()),
        variance_change_max=float(change[worst]) if judged.size else 0.0,
        variance_change_median=float(np.median(change)) if judged.size else 0.0,
        variance_change_at=place(int(judged[worst])) if judged.size and change[worst] > _SAME else "",
        n_variance_over_1pct=int(np.sum(change > 0.01)),
        correlation_change_max=kept[0],
        correlation_change_at=tuple(place(r) for r in kept[1]) if kept[1] else (),
        correlation_stated=kept[2], correlation_corrected=kept[3],
        n_removed=n_removed,
        removed_correlation_max=removed_worst[0],
        removed_correlation_at=(tuple(place(r) for r in removed_worst[1])
                                if removed_worst[1] else ()),
        sums=tuple(found), weighted=weights is not None,
        sum_rule_before=_residual(stated), sum_rule_after=_residual(corrected))
