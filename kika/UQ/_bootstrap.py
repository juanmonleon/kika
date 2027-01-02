"""Bootstrap resampling shared by ``fastTMC`` and ``convergence_analysis``.

Every replicate needs three numbers of its resample: the mean, the variance and the mean of the
squared statistical errors. They follow from the sums over the resample of ``d``, ``d**2`` and
``(sigma*y)**2``, where ``d`` is the sample minus a fixed centre. For many responses those sums are
one matrix product: the number of times each replicate takes each sample, times the terms.
"""

from typing import Iterator, Optional, Sequence, Tuple

import numpy as np

# Cap on the (replicate x sample) elements held in memory at once: ~32 MB per array.
_BLOCK_ELEMENTS = 4_000_000

# Up to this many columns, picking the resampled terms is quicker than counting them.
_TAKE_MAX_COLUMNS = 6


def resample_blocks(n_bootstrap: int, n: int, rng: np.random.Generator) -> Iterator[Tuple[slice, np.ndarray]]:
    """Resampling indices (block, n) that together make ``n_bootstrap`` replicates.

    Drawing them by blocks consumes the stream of ``rng`` as one draw of all of them would, so
    the block size does not change the result of a seed.
    """
    per_block = max(1, _BLOCK_ELEMENTS // max(n, 1))
    for start in range(0, n_bootstrap, per_block):
        stop = min(start + per_block, n_bootstrap)
        yield slice(start, stop), rng.integers(0, n, size=(stop - start, n))


def response_moments(
    responses: Sequence[Tuple[np.ndarray, Optional[np.ndarray]]]
) -> Tuple[np.ndarray, np.ndarray]:
    """``(center, moments)`` of responses with the same number of samples.

    ``moments`` has shape (samples, 3, responses): d, d**2 and (sigma*y)**2 (zero without sigma).
    The centre is the sample nearest the mean, so a constant response has d exactly 0.
    """
    y = np.stack([values for values, _ in responses], axis=1)
    center = y[np.argmin(np.abs(y - y.mean(axis=0)), axis=0), np.arange(y.shape[1])]
    moments = np.zeros((y.shape[0], 3, y.shape[1]))
    moments[:, 0] = y - center
    moments[:, 1] = moments[:, 0] ** 2
    for k, (values, sigma) in enumerate(responses):
        if sigma is not None:
            moments[:, 2, k] = (sigma * values) ** 2
    return center, moments


def resampled_moments(
    center: np.ndarray, moments: np.ndarray, n_bootstrap: int, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean, variance (ddof=1) and mean squared statistical error of each replicate.

    Each has shape (responses, n_bootstrap).
    """
    n, _, n_responses = moments.shape
    terms = moments.reshape(n, -1)
    sums = np.empty((terms.shape[1], n_bootstrap))
    for block, idx in resample_blocks(n_bootstrap, n, rng):
        if terms.shape[1] <= _TAKE_MAX_COLUMNS:
            for k, column in enumerate(terms.T):
                sums[k, block] = np.ascontiguousarray(column)[idx].sum(axis=1)
        else:
            rows = len(idx)
            idx += np.arange(rows)[:, None] * n
            counts = np.bincount(idx.ravel(), minlength=rows * n).reshape(rows, n).astype(float)
            sums[:, block] = (counts @ terms).T

    first, second, within = sums.reshape(3, n_responses, n_bootstrap)
    spread = second - first ** 2 / n
    # A replicate that repeats one sample has no spread; what is left there is rounding.
    spread[spread <= 8 * np.finfo(float).eps * second] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = spread / (n - 1)
    return center[:, None] + first / n, variance, within / n
