"""Collapse LegendreCovariance to MultigroupLegendreCovariance.

Uses generic functions from kika.processing.multigroup for the math,
adds Legendre-specific logic (MF4 nominal coefficients, union grids, frame handling).
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Union, Optional, Callable, Any
import warnings

from ..legendre_covariance import LegendreCovariance
from .mg_legendre_covariance import MultigroupLegendreCovariance
from ...energy_grids import grids
from ..._legendre_frames import TWO_BODY_NEUTRON_MTS
from ...algebra import LINLIN
from ...processing.groups import ReactionRate, Weight
from ...processing.groups.angular import Cosines, TwoBody, legendre_groups
from ...processing.multigroup import collapse_covariance, relative_to_absolute, absolute_to_relative

#: kT of the Maxwellian weight and theta of the fission weight, in eV.
_THERMAL, _FISSION = 0.0253, 1.29e6


def _weight(name: str) -> Tuple[Weight, str]:
    """The flux of a ``weighting_function`` name, and how the result calls it."""
    from ...nuclear_data.forward import BOLTZMANN_EV_PER_K

    known = {"constant": (Weight.constant, "constant"), "lethargy": (Weight.slowing_down, "lethargy"),
             "maxwellian": (lambda: Weight.maxwellian(_THERMAL / BOLTZMANN_EV_PER_K), "maxwellian"),
             "fission": (lambda: Weight.fission(_FISSION), "fission spectrum")}
    if name not in known:
        raise ValueError(f"Unknown weighting function: {name}")
    make, label = known[name]
    return make(), label


def _pendf_grid(section: Any) -> Tuple[np.ndarray, np.ndarray]:
    """``(energies, sigma)`` from a ``pendf`` section of either shape.

    ``ENDF.pendf`` takes ``{MT: section}``, and its two producers disagree on
    what a section looks like: an ``MF3MT`` (the tape's own MF3, or the
    legacy reconstructor removed 2026-10-08) has ``_energies`` /
    ``_cross_sections``, while
    ``kika.processing.njoy_reconstruct`` yields ``CrossSection``, whose arrays
    are ``energies`` / ``values``.

    This function exists because the code below used to read the ``MF3MT``
    private names directly, so :func:`MF34_to_MG` raised ``AttributeError`` on
    the very recipe its own docstring gives (``endf.pendf =
    kika.processing.njoy_reconstruct(...)``). The golden test never caught it
    because it feeds ``MF3MT``.
    """
    if hasattr(section, "_energies") and hasattr(section, "_cross_sections"):
        energies, sigma = section._energies, section._cross_sections
    elif hasattr(section, "energies") and hasattr(section, "values"):
        energies, sigma = section.energies, section.values
    elif hasattr(section, "energies") and hasattr(section, "cross_sections"):
        energies, sigma = section.energies, section.cross_sections
    else:
        raise TypeError(
            f"pendf section of type {type(section).__name__} exposes neither "
            f"(energies, values) nor (energies, cross_sections); "
            f"MF34_to_MG cannot weight with it"
        )
    return np.asarray(energies, dtype=float), np.asarray(sigma, dtype=float)


@dataclass
class LegendreSource:
    """The nominal angular distribution, as data rather than as a file.

    Everything the multigroup collapse needs in order to weight and average an
    MF34 covariance: a_l on its own energy mesh, the frame those coefficients
    are expressed in, and the mass ratio that converts them to the lab. No
    format type appears here, and no object is asked to evaluate anything —
    the sampling has already happened by the time one of these exists.

    That is the whole point of the container. The collapse used to take an
    ``MF4MT`` section and call ``extract_legendre_coefficients`` on it, which
    made a piece of mathematics depend on ENDF's class hierarchy for a set of
    numbers. Two producers fill this in instead:
    :func:`legendre_source_from_endf`, and — since it carries no ENDF spelling —
    a GNDS ``AngularTwoBody``.

    Attributes
    ----------
    native_energies : np.ndarray
        The mesh ``coefficients`` is tabulated on, ascending.
    coefficients : Dict[int, np.ndarray]
        ``{l: a_l(native_energies)}``, every order the producer extracted.
        Filtered down to what a caller asked for, never up.
    frame : str
        ``"CM"``, ``"LAB"`` or ``"unknown"`` — the frame of ``coefficients``.
    awr : Optional[float]
        Atomic weight ratio.
    to_lab : Optional[TwoBody]
        The kinematics with which the means are taken to the laboratory. The
        coefficients then have to hold every order of the evaluation.
    """

    native_energies: np.ndarray
    coefficients: Dict[int, np.ndarray]
    frame: str = "unknown"
    awr: Optional[float] = None
    to_lab: Optional[TwoBody] = None

    @property
    def max_order(self) -> int:
        """Highest order this source actually carries."""
        return max(self.coefficients) if self.coefficients else -1

    def upTo(self, max_order: int) -> Dict[int, np.ndarray]:
        """``coefficients`` restricted to ``l <= max_order``."""
        return {l: v for l, v in self.coefficients.items() if l <= max_order}


def legendre_source_from_endf(mf4_mt_data,
                              fallback_grid: np.ndarray,
                              max_order: int,
                              cm_to_lab: Optional[Tuple[float, float]] = None) -> LegendreSource:
    """Sample an ENDF MF4 section into a :class:`LegendreSource`.

    This is the ENDF half of the seam, and it is the only place in the collapse
    that knows how an MF4 section spells itself. ``extract_legendre_coefficients``
    is asked once, at the section's own breakpoints, and the answer becomes
    numbers.

    ``cm_to_lab`` is ``(awr, q)``, the target's mass ratio and the reaction's QI
    in eV, for a source whose means are wanted in the laboratory. The change of
    frame couples every order, so all of them are extracted.
    """
    # The section's own breakpoints, since integrating a_l(E) between them is
    # what the means are for. For LTT=3 the two representations meet, so both
    # meshes are needed to cover the range -- np.unique both sorts and drops
    # the boundary energy the two halves share.
    if hasattr(mf4_mt_data, 'legendre_energies'):
        native_E = np.array(mf4_mt_data.legendre_energies, dtype=float)
        if hasattr(mf4_mt_data, 'tabulated_energies') and mf4_mt_data.tabulated_energies:
            tab_E = np.array(mf4_mt_data.tabulated_energies, dtype=float)
            native_E = np.unique(np.concatenate([native_E, tab_E]))
    else:
        # Fallback: derive from first requested order using evaluation at base grid edges
        native_E = np.unique(fallback_grid)

    # When CM-to-lab is requested, extract ALL available Legendre orders
    # because the nonlinear transformation couples all orders together
    if cm_to_lab is not None:
        extract_order = 64  # large enough; capped by file max inside extract
    else:
        extract_order = max_order

    # Evaluate coefficients at native energies directly using MF4-provided method
    # For mixed (LTT=3) data, disable auto-trim to avoid unnecessary overhead
    extract_kwargs = dict(out_of_range="zero")
    if hasattr(mf4_mt_data, 'tabulated_energies'):
        extract_kwargs['trim'] = False
    coeffs_native = mf4_mt_data.extract_legendre_coefficients(native_E, extract_order, **extract_kwargs)

    return LegendreSource(
        native_energies=native_E,
        coefficients=coeffs_native,
        frame=mf4_mt_data.frame if hasattr(mf4_mt_data, 'frame') else "unknown",
        awr=getattr(mf4_mt_data, '_awr', None),
        to_lab=None if cm_to_lab is None else TwoBody(1.0, cm_to_lab[0], 1.0, cm_to_lab[1]),
    )


def legendre_source_from_model(angular, max_order: int,
                               awr: Optional[float] = None,
                               on_tabulated: str = "raise") -> LegendreSource:
    """Sample a GNDS ``angularTwoBody`` into a :class:`LegendreSource`.

    The model half of the seam, and the reason :class:`LegendreSource` exists at
    all: the collapse can be fed by a ``reactionSuite`` without an ENDF tape in
    the room. ``angular`` is a
    :class:`~kika.nuclear_data.model.distributions.AngularTwoBody`.

    **It reads coefficients, it does not interpolate between energies**, and that
    distinction is what makes it legal. ``XYs2d.evaluate`` deliberately raises —
    interpolating between two 1-d functions depends on an
    ``interpolationQualifier`` and, for Legendre children of different order, on
    a padding convention, and neither is decided. Nothing here needs it: the
    energies asked for *are* the outer domain values, so every coefficient is
    read off its own node. Interpolating between the nodes is
    :func:`compute_base_cell_means`' job and it does it the same way for both
    producers.

    ``Regions2d`` is walked recursively through ``function1ds``, in file order
    and **with duplicate energies kept** — a repeated incident energy is a
    discontinuity the evaluator wrote down, and the LTT=3 boundary genuinely
    belongs to two representations.

    Parameters
    ----------
    on_tabulated : {"raise", "skip"}
        What to do with a child that is a tabulated ``P(mu)`` rather than a
        ``Legendre`` — which is what an LTT=2 section is made of, and what the
        second region of an LTT=3 section is made of.

        ``"raise"``, the default, because the alternative is a source whose mesh
        silently stops short of the file's range, and a collapse weighted over
        a truncated range is a wrong answer that looks like a right one.

        ``"skip"`` builds the source from the Legendre region alone and says so
        through :attr:`LegendreSource.native_energies`, which then covers only
        that region. It exists because that is a real and checkable claim —
        *where the file states Legendre coefficients, these are they* — not
        because a partial source is generally safe.

    Raises
    ------
    NotImplementedError
        Under ``on_tabulated="raise"``, if any child is tabulated. Projecting
        ``P(mu)`` onto Legendre orders is a Gauss quadrature with ENDF's angular
        interpolation laws in it: a second implementation of
        ``MF4MTTabulated.extract_legendre_coefficients``, validated against the
        first, which is a trade deliberately not made. If the
        model path ever needs it, the quadrature moves down out of
        ``kika.endf.utils`` and both callers share one copy.
    """
    from ...nuclear_data.model.distributions import Isotropic2d
    from ...nuclear_data.model.enums import Frame
    from ...nuclear_data.model.functions.simple import Legendre

    if isinstance(angular, Isotropic2d):
        raise NotImplementedError(
            "an isotropic distribution states no Legendre mesh of its own, so "
            "the collapse has no breakpoints to integrate on; the ENDF path "
            "falls back to the base energy grid for this case"
        )

    if on_tabulated not in ("raise", "skip"):
        raise ValueError(
            f"on_tabulated must be 'raise' or 'skip', got {on_tabulated!r}"
        )

    frame = "CM" if angular.productFrame == Frame.centerOfMass else "LAB"
    functions = angular.function1ds

    unsupported = {type(f).__name__ for f in functions if not isinstance(f, Legendre)}
    if unsupported and on_tabulated == "raise":
        raise NotImplementedError(
            f"angularTwoBody carries {'/'.join(sorted(unsupported))} children, "
            f"not Legendre; projecting a tabulated P(mu) onto Legendre orders "
            f"is a quadrature with ENDF's angular interpolation in it and is "
            f"not implemented on the model path. Pass on_tabulated='skip' to "
            f"build a source from the Legendre region alone, knowing that its "
            f"energy range then stops where that region does"
        )
    functions = [f for f in functions if isinstance(f, Legendre)]

    native_E = np.array([f.outerDomainValue for f in functions], dtype=float)

    # ENDF's convention, and the ENDF producer's too: an order the file does not
    # carry at this energy is zero, not absent. a_0 the model stores explicitly.
    coefficients: Dict[int, np.ndarray] = {
        l: np.zeros(len(functions), dtype=float) for l in range(max_order + 1)
    }
    for i, function in enumerate(functions):
        row = np.asarray(function.coefficients, dtype=float)
        for l in range(min(max_order + 1, row.size)):
            coefficients[l][i] = row[l]

    return LegendreSource(
        native_energies=native_E,
        coefficients=coefficients,
        frame=frame,
        awr=awr,
    )


def resolve_legendre_source(mf4_mt_data,
                            fallback_grid: np.ndarray,
                            max_order: int,
                            cm_to_lab: Optional[Tuple[float, float]] = None,
                            cache: Optional[Dict] = None) -> LegendreSource:
    """:func:`legendre_source_from_endf`, memoised across one collapse.

    ⚠ **The cache key does not encode the order, and it must not be read as
    though it did.** A first call for a low order populates it with
    ``extract_order == max_order`` on the non-lab path, so a later call for a
    higher order would read an under-populated source and get zeros for every
    missing order — which zeroed ``A_{l,i}`` and killed every Legendre order
    above the first. Hence the ``max_order`` check on the hit, not just the key.
    Pinned by ``kika/cov/tests/test_collapse_coeff_cache.py``.
    """
    key = (id(mf4_mt_data), cm_to_lab)
    cached = cache.get(key) if cache is not None else None
    if cached is not None and cached.coefficients and cached.max_order >= max_order:
        return cached

    source = legendre_source_from_endf(
        mf4_mt_data, fallback_grid, max_order, cm_to_lab
    )
    if cache is not None:
        cache[key] = source
    return source


def validate_frame_consistency(mf4_frame: str, mf34_frame: str) -> None:
    """
    Validate that MF4 and MF34 data are in consistent reference frames.

    Parameters
    ----------
    mf4_frame : str
        Reference frame from MF4 data ("LAB", "CM", or "same-as-MF4")
    mf34_frame : str
        Reference frame from MF34 data ("LAB", "CM", or "same-as-MF4")

    Raises
    ------
    ValueError
        If frames are inconsistent
    """
    # Handle "same-as-MF4" case
    if mf34_frame == "same-as-MF4":
        return  # Always consistent

    if mf4_frame != mf34_frame:
        raise ValueError(
            f"Frame mismatch between MF4 ({mf4_frame}) and MF34 ({mf34_frame}). "
            f"Angular distribution covariance processing requires consistent reference frames. "
            f"Please transform one dataset to match the other before proceeding."
        )


def _build_overlap_from_flux(union_grid: np.ndarray, mg_grid: np.ndarray,
                             flux_integrals: np.ndarray) -> np.ndarray:
    """Build overlap-weight matrix from per-cell flux integrals.

    Each union cell inside the group structure lies entirely within one MG
    group (by construction of the union grid), so its row has exactly one
    nonzero entry, equal to its flux integral. A cell outside the structure --
    the union grid spans the MF34 grid too, which can start below the first
    group or end above the last -- belongs to no group and its row is zero. It
    used to be clipped into the first or last group, which then averaged over
    energies it does not contain.

    Parameters
    ----------
    union_grid : np.ndarray
        Union energy grid edges, shape (N_union+1,)
    mg_grid : np.ndarray
        Multigroup energy grid edges, shape (N_mg+1,)
    flux_integrals : np.ndarray
        Per-cell flux integrals, shape (N_union,)

    Returns
    -------
    np.ndarray
        Overlap-weight matrix, shape (N_union, N_mg)
    """
    N_union = len(union_grid) - 1
    N_mg = len(mg_grid) - 1
    midpoints = 0.5 * (union_grid[:-1] + union_grid[1:])
    group_idx = np.searchsorted(mg_grid, midpoints, side='right') - 1
    inside = (group_idx >= 0) & (group_idx < N_mg)
    weights = np.zeros((N_union, N_mg))
    rows = np.arange(N_union)[inside]
    weights[rows, group_idx[inside]] = np.asarray(flux_integrals)[inside]
    return weights


def _group_fractions(union_grid: np.ndarray, bins: np.ndarray, overlap: np.ndarray) -> np.ndarray:
    """The fraction of the weight of every group (row) that lies in each bin (column)."""
    total = overlap.sum(axis=0)
    fraction = np.divide(overlap, total, out=np.zeros_like(overlap), where=total > 0)
    return np.array([fraction[(union_grid[:-1] >= lo) & (union_grid[1:] <= hi)].sum(axis=0)
                     for lo, hi in zip(bins[:-1], bins[1:])]).T


def reaction_rate(grid: np.ndarray, weight: Weight, section: Optional[Tuple] = None) -> ReactionRate:
    """``sigma phi`` over the cells of a grid, sigma taken as zero where it is negative.

    Parameters
    ----------
    grid : np.ndarray
        Edges of the cells, increasing.
    weight : Weight
        ``phi``.
    section : tuple, optional
        ``(energies, sigma)``. Without it the rate is ``phi`` alone.
    """
    grid = np.asarray(grid, dtype=float)
    x, y = (grid[[0, -1]], np.ones(2)) if section is None else section
    return ReactionRate(x, np.maximum(y, 0.0), grid, weight)


def compute_base_cell_means(rate: ReactionRate, source: LegendreSource,
                            legendre_orders: List[int]) -> Tuple[Dict[int, np.ndarray], np.ndarray]:
    """The mean of each coefficient in every cell, ``int sigma phi a_l dE / int sigma phi dE``.

    Parameters
    ----------
    rate : ReactionRate
        ``sigma phi`` over the cells, from :func:`reaction_rate`.
    source : LegendreSource
        ``a_l`` on its own mesh, linear in between. Outside of it ``a_0`` is 1 and the others 0.
    legendre_orders : List[int]
        The orders to average.

    Returns
    -------
    means : Dict[int, np.ndarray]
        ``{l: means}``, in the laboratory if the source has the kinematics for it. Zero in a
        cell where ``sigma phi`` is zero.
    flux : np.ndarray
        ``int sigma phi dE`` of every cell.
    """
    orders = np.asarray(legendre_orders, dtype=int)
    every = source.upTo(source.max_order if source.to_lab is not None else int(orders.max()))
    nodes = np.zeros((len(source.native_energies), max(every, default=0) + 1))
    for l, values in every.items():
        nodes[:, l] = values
    nodes[:, 0] = 1.0
    stated = Cosines([(LINLIN, source.native_energies, list(nodes))], "lab" if source.to_lab is None else "centerOfMass")
    got = legendre_groups(rate, stated, orders, source.to_lab)
    some = got.divisor > 0
    means = {l: np.divide(got.integral[:, k], got.divisor, out=np.zeros(some.size), where=some)
             for k, l in enumerate(legendre_orders)}
    if 0 in means:
        means[0] = some.astype(float)
    return means, got.divisor


def compute_mg_means(base_means: Dict[int, np.ndarray],
                    overlap_weights: np.ndarray) -> Dict[int, np.ndarray]:
    """
    Compute multigroup means bar{a}_{l,g} from base-cell means and overlap weights.

    bar{a}_{l,g} = sum_i(w_{i,g} * A_{l,i}) / W_g
    where W_g = sum_i(w_{i,g})

    Parameters
    ----------
    base_means : Dict[int, np.ndarray]
        Base-cell means for each Legendre order
    overlap_weights : np.ndarray
        Overlap weights matrix (N_base, N_mg)

    Returns
    -------
    Dict[int, np.ndarray]
        Dictionary mapping Legendre orders to MG means arrays
    """
    N_mg = overlap_weights.shape[1]
    mg_means = {}

    # Compute group totals W_g
    W_g = np.sum(overlap_weights, axis=0)

    for l, A_l_i in base_means.items():
        weighted = overlap_weights.T @ A_l_i       # (N_mg,)
        mg_means[l] = np.where(W_g > 1e-15, weighted / W_g, 0.0)

    return mg_means


def collapse_relative_covariance(relative_base_matrix: np.ndarray,
                                base_means_row: np.ndarray,
                                base_means_col: np.ndarray,
                                overlap_weights: np.ndarray,
                                mg_means_row: np.ndarray,
                                mg_means_col: np.ndarray) -> np.ndarray:
    """
    Collapse MF34 relative covariance to multigroup relative covariance.

    R^MG_{gg'} = sum_{ij}(w_{ig} * A_{l,i} * R_{ij} * A_{l',j} * w_{jg'}) /
                 (W_g * W_g' * bar{a}_{l,g} * bar{a}_{l',g'})

    Parameters
    ----------
    relative_base_matrix : np.ndarray
        Base-grid relative covariance matrix R_{ij}
    base_means_row : np.ndarray
        Base-cell means for row Legendre order A_{l,i}
    base_means_col : np.ndarray
        Base-cell means for column Legendre order A_{l',j}
    overlap_weights : np.ndarray
        Overlap weights matrix w_{i,g}
    mg_means_row : np.ndarray
        MG means for row Legendre order bar{a}_{l,g}
    mg_means_col : np.ndarray
        MG means for column Legendre order bar{a}_{l',g'}

    Returns
    -------
    np.ndarray
        Multigroup relative covariance matrix
    """
    # Compute group totals W_g
    W_g = np.sum(overlap_weights, axis=0)

    # Vectorized: pre-multiply base matrix by means, then matrix product
    # weighted_base[i,j] = A_row[i] * R[i,j] * A_col[j]
    weighted_base = (base_means_row[:, None] * relative_base_matrix * base_means_col[None, :])
    numerator = overlap_weights.T @ weighted_base @ overlap_weights
    denom = np.outer(W_g * mg_means_row, W_g * mg_means_col)

    with np.errstate(divide='ignore', invalid='ignore'):
        mg_relative = np.where(np.abs(denom) > 1e-15, numerator / denom, np.nan)

    return mg_relative


def collapse_absolute_covariance(absolute_base_matrix: np.ndarray,
                                overlap_weights: np.ndarray) -> np.ndarray:
    """
    Collapse MF34 absolute covariance to multigroup absolute covariance.

    C^MG_{gg'} = sum_{ij}(w_{ig} * C^abs_{ij} * w_{jg'}) / (W_g * W_g')

    Parameters
    ----------
    absolute_base_matrix : np.ndarray
        Base-grid absolute covariance matrix C^abs_{ij}
    overlap_weights : np.ndarray
        Overlap weights matrix w_{i,g}

    Returns
    -------
    np.ndarray
        Multigroup absolute covariance matrix
    """
    # Compute group totals W_g
    W_g = np.sum(overlap_weights, axis=0)

    # Vectorized: numerator[g,g'] = sum_{ij} w[i,g] * C[i,j] * w[j,g']
    numerator = overlap_weights.T @ absolute_base_matrix @ overlap_weights
    denom = np.outer(W_g, W_g)

    with np.errstate(divide='ignore', invalid='ignore'):
        mg_absolute = np.where(np.abs(denom) > 1e-15, numerator / denom, 0.0)

    return mg_absolute


def enforce_matrix_quality(matrix: np.ndarray,
                          matrix_type: str = "relative",
                          clip_small_negatives: bool = False,
                          symmetrize: bool = True,
                          project_to_psd: bool = False,
                          psd_floor: float = 0.0,
                          psd_method: str = "auto") -> np.ndarray:
    """
    Apply quality checks and corrections to covariance matrices.

    Parameters
    ----------
    matrix : np.ndarray
        Input covariance matrix
    matrix_type : str, optional
        Type of matrix ("relative" or "absolute")
    clip_small_negatives : bool, optional
        Whether to clip small negative diagonal elements to zero
    symmetrize : bool, optional
        Whether to enforce symmetry
    project_to_psd : bool, optional
        Whether to project matrix to nearest positive semi-definite matrix
    psd_floor : float, optional
        Minimum eigenvalue for PSD projection (default 0.0)
    psd_method : str, optional
        PSD projection method: "auto" (default; clip when negatives are tiny,
        else Higham), "higham" (diagonal-preserving), "clip" (eigenvalue
        clipping), or "none" (no projection — falls through to clip).

    Returns
    -------
    np.ndarray
        Quality-corrected matrix
    """
    from kika.cov.decomposition import _validate_psd_method, _resolve_psd_auto, nearest_psd_higham

    result = matrix.copy()

    # Enforce symmetry
    if symmetrize:
        result = (result + result.T) / 2.0

    # Clip small negative variances on diagonal
    if clip_small_negatives:
        diagonal = np.diag(result)
        small_negatives = (diagonal < 0) & (abs(diagonal) < 1e-10)
        if np.any(small_negatives):
            warnings.warn(f"Clipped {np.sum(small_negatives)} small negative diagonal elements to zero")
            np.fill_diagonal(result, np.where(small_negatives, 0.0, diagonal))

    # Optional PSD projection
    if project_to_psd:
        _validate_psd_method(psd_method)

        eigvals_auto = eigvecs_auto = None
        if psd_method == "auto":
            psd_method, eigvals_auto, eigvecs_auto = _resolve_psd_auto(
                result, verbose=False, logger=None,
            )

        if psd_method == "higham":
            result, _info = nearest_psd_higham(
                result, preserve_diagonal=True, eigval_floor=psd_floor,
                verbose=False,
            )
        else:
            # "clip" or "none" — both fall through to eigenvalue floor projection
            if eigvals_auto is None:
                w, v = np.linalg.eigh(result)
            else:
                w, v = eigvals_auto, eigvecs_auto
            w_clipped = np.maximum(w, psd_floor)
            result = (v @ np.diag(w_clipped) @ v.T)
            result = (result + result.T) / 2.0

    return result


def build_union_grid(mf34_grid: np.ndarray, mg_grid: np.ndarray) -> np.ndarray:
    """
    Build a union energy grid from MF34 and multigroup boundaries.

    The union grid ensures that each resulting cell falls entirely within
    exactly one MF34 cell AND one MG group, enabling accurate sub-cell
    averaging during covariance collapse.

    Parameters
    ----------
    mf34_grid : np.ndarray
        MF34 covariance energy grid edges
    mg_grid : np.ndarray
        Multigroup energy grid edges

    Returns
    -------
    np.ndarray
        Sorted unique union of both grids
    """
    return np.unique(np.concatenate([mf34_grid, mg_grid]))


def expand_matrix_to_union_grid(mf34_matrix: np.ndarray,
                                mf34_grid: np.ndarray,
                                union_grid: np.ndarray) -> np.ndarray:
    """
    Expand an MF34 covariance matrix from the MF34 grid to the union grid.

    Each union cell is mapped to its parent MF34 cell. If union cell k belongs
    to MF34 cell i and union cell l belongs to MF34 cell j, then
    R_union[k,l] = R_mf34[i,j]. A union cell outside the MF34 grid (the group
    structure reaches further) has no parent: MF34 states no covariance there,
    so its row and column are zero rather than a copy of the nearest bin.

    Parameters
    ----------
    mf34_matrix : np.ndarray
        Covariance matrix on MF34 grid, shape (N_mf34, N_mf34)
    mf34_grid : np.ndarray
        MF34 energy grid edges
    union_grid : np.ndarray
        Union energy grid edges (superset of mf34_grid)

    Returns
    -------
    np.ndarray
        Expanded covariance matrix on union grid, shape (N_union, N_union)
    """
    N_mf34 = len(mf34_grid) - 1
    N_union = len(union_grid) - 1

    # Map each union cell to its parent MF34 cell index
    # Use midpoints of union cells to determine which MF34 cell they belong to
    union_midpoints = 0.5 * (union_grid[:-1] + union_grid[1:])
    parent_idx = np.searchsorted(mf34_grid, union_midpoints, side='right') - 1
    inside = (parent_idx >= 0) & (parent_idx < N_mf34)

    # Build expanded matrix using vectorized fancy indexing
    safe = np.where(inside, parent_idx, 0)
    expanded = mf34_matrix[np.ix_(safe, safe)].astype(float, copy=True)
    expanded[~inside, :] = 0.0
    expanded[:, ~inside] = 0.0

    return expanded


def MF34_to_MG(endf_object,
               energy_grid: Union[str, List[float], np.ndarray],
               weighting_function: Union[str, Callable] = "constant",
               relative_normalization: str = "mf34_cell",
               isotope: Optional[int] = None,
               mt: Optional[int] = None,
               output_frame: str = "same",
               project_to_psd: bool = True) -> MultigroupLegendreCovariance:
    """
    Convert MF34 angular distribution covariance data to multigroup format.

    Each block of the MF34 covariance is collapsed onto the groups with the weight
    ``sigma(E) * phi(E)`` of its row reaction, as NJOY ERRORR does. A relative
    block is collapsed as
    ``R_MG[g, g'] = sum_ij w_ig A_li R_ij A_l'j w_jg' / (W_g a_lg W_g' a_l'g')``
    on the union of the MF34 and group grids, where ``w_ig`` is the integral of
    ``sigma * phi`` over the part of union cell ``i`` inside group ``g``, ``W_g``
    is its sum over ``i``, ``A_li`` is the mean of the coefficient ``a_l`` in cell
    ``i`` and ``a_lg`` its weighted mean in group ``g``. An absolute block is
    collapsed as ``C' = M C Mᵀ`` with ``M[g, h]`` the ``sigma * phi`` fraction of
    group ``g`` lying in MF34 cell ``h``. The other form is derived from the
    collapsed one with the group means of ``a_l``.

    ``endf_object.pendf`` must hold the sigma(E) to weight by, for example::

        endf.pendf = kika.processing.njoy_reconstruct(path, njoy_executable=...)

    A ``ValueError`` is raised if it is not set. An MT with no entry in it is
    weighted by ``phi`` alone, with a warning, and ``weighting_function`` of the
    result says so.

    Parameters
    ----------
    endf_object : ENDF object
        ENDF object containing both MF4 and MF34 data
    energy_grid : str, list, or np.ndarray
        Group boundaries, strictly increasing, in the unit of the MF34 grid (the
        grid is not converted; ENDF holds eV). At least two values.

        - str: Name of predefined grid (e.g., "VITAMINJ174")
        - list/array: Custom energy group boundaries
    weighting_function : str or Callable, optional
        Base weighting spectrum phi(E) for multigroup collapse. The effective
        weight is always sigma(E)*phi(E):

        - "constant": phi(E) = 1 (default)
        - "lethargy": phi(E) = 1/E
        - "maxwellian": Maxwellian flux, E exp(-E/kT) at 0.0253 eV
        - "fission": Fission spectrum

        A callable is refused (``NotImplementedError``): the collapse needs the
        antiderivative of phi as well, and there is no argument to pass it in.
    relative_normalization : str, optional
        Normalization scheme for relative covariances:

        - "mf34_cell": Use MF34-derived MG means (ENDF-preserving, default)
          Reproduces evaluator's percent uncertainties within MF34 bins
        - "mg_cell": Use MG-grid means from MF4 (physics-preserving)
          Exposes within-cell energy variation of coefficients
    isotope : int, optional
        Specific isotope to process (if None, process all)
    mt : int, optional
        Specific MT reaction to process (if None, process all)
    output_frame : str, optional
        Reference frame for output Legendre coefficients:

        - "same" (default): preserve the MF4 native frame
        - "lab": apply CM→lab kinematic transformation if MF4 is in CM frame
          (no-op if already in lab frame). Matches NJOY GROUPR convention.
          The kinematics are two-body, so this is done for MT2 and MT51-90
          only (the level's QI read from MF3) and refused for any other
          reaction given in CM.
    project_to_psd : bool, optional
        Whether to project output matrices to positive semi-definite (default True).
        Only a self block (same isotope, MT and L on both axes) is symmetrised and
        projected, in the form the file states it (relative or absolute): an
        eigenvalue clip at 0 if the most negative eigenvalue is below 1 % of the
        largest in magnitude, else :func:`~kika.cov.nearest_psd_higham` with the
        diagonal preserved. The other form is derived from it. A cross block is
        stored as collapsed. Set to False to skip the projection (the self block
        is still symmetrised).

    Returns
    -------
    ~kika.cov.multigroup.MultigroupLegendreCovariance
        One block for each MF34 block kept (blocks without MF4 data for the row or
        column reaction are skipped with a warning), with the relative and the
        absolute matrix, the group means of ``a_l`` and the frame (``"LAB"`` for
        a block converted by ``output_frame="lab"``). ``energy_grid`` is
        *energy_grid* as an array.

    Raises
    ------
    ValueError
        If *output_frame* is not 'same' or 'lab', *relative_normalization* is not
        one of the two above, the object lacks MF4 or MF34, the grid name is
        unknown or the grid has fewer than 2 points or is not strictly
        increasing, *weighting_function* is an unknown name, ``endf_object.pendf``
        is not set, or the frame of an MF34 block differs from that of its MF4
        data (an MF34 frame of ``"same-as-MF4"`` always agrees).
    NotImplementedError
        If *weighting_function* is a callable.
    """
    # Validate output_frame
    output_frame = output_frame.lower()
    if output_frame not in ("same", "lab"):
        raise ValueError(f"output_frame must be 'same' or 'lab', got '{output_frame}'")
    if str(relative_normalization).lower() not in ("mf34_cell", "mg_cell"):
        raise ValueError(
            f"relative_normalization must be 'mf34_cell' or 'mg_cell', got "
            f"{relative_normalization!r}"
        )

    # Validate inputs and extract data
    if not hasattr(endf_object, 'mf') or 4 not in endf_object.mf or 34 not in endf_object.mf:
        raise ValueError("ENDF object must contain both MF4 and MF34 data")

    # Get MF34 covariance data (pass MF4 to populate Legendre coefficients)
    mf4_data = endf_object.mf[4]
    mf34_covmat = endf_object.mf[34].to_ang_covmat(mf4_data=mf4_data)

    # Process energy grid
    if isinstance(energy_grid, str):
        if hasattr(grids, energy_grid):
            mg_energy_edges = np.array(getattr(grids, energy_grid))
        else:
            raise ValueError(f"Unknown predefined energy grid: {energy_grid}")
    else:
        mg_energy_edges = np.array(energy_grid)

    # Validate energy grid
    if len(mg_energy_edges) < 2:
        raise ValueError("Energy grid must have at least 2 points (1 group)")
    if not np.all(np.diff(mg_energy_edges) > 0):
        raise ValueError("Energy grid must be strictly increasing")

    if not isinstance(weighting_function, str):
        raise NotImplementedError(
            "a callable weighting function is not supported: the error of the averages "
            "is known only for 'constant', 'lethargy', 'maxwellian' and 'fission'"
        )
    phi, weight_desc = _weight(weighting_function)

    # Sigma-weighting is always applied, so a sigma(E) is mandatory. This used
    # to call endf_object.reconstruct_xs() — no try/except, no test — which
    # meant every collapsed matrix was weighted by a reconstructor documented
    # as producing incorrect cross sections, with nothing to say so. Refusing
    # is the point: a wrong weight is invisible, a raise is not.
    if not hasattr(endf_object, 'pendf') or endf_object.pendf is None:
        raise ValueError(
            "sigma-weighted MF34 collapse needs reconstructed cross sections, "
            "and endf_object.pendf is not set. Populate it with the sigma(E) "
            "you want the groups weighted by, e.g.\n"
            "    endf.pendf = kika.processing.njoy_reconstruct(\n"
            "        path, njoy_executable=...)\n"
            "This used to happen implicitly, via an in-Python reconstructor "
            "whose own docstring called it not working correctly."
        )
    # MTs that had no sigma(E) in the PENDF and fell back to phi alone; the
    # label says so instead of calling every matrix sigma-weighted.
    _flux_only_mts: List[int] = []

    # Create result object
    result = MultigroupLegendreCovariance()
    result.energy_grid = mg_energy_edges
    result.relative_normalization = relative_normalization
    result.energy_unit = mf34_covmat.energy_unit  # Propagate energy unit from source data

    # Cache for MG-grid base-cell means: keyed by (id(mf4_mt_data), l_order, output_frame)
    # These are constant across iterations since the MG grid never changes.
    _mg_means_cache: Dict[Tuple, Dict[int, np.ndarray]] = {}
    # Cache for union-grid base-cell means + flux integrals (keyed by mf4 id, l, frame, reaction, mf34 grid)
    _union_means_cache: Dict[Tuple, Tuple[Dict[int, np.ndarray], np.ndarray]] = {}
    # Cache for sampled+transformed Legendre sources (avoids re-extracting per l_order)
    _coeffs_cache: Dict[Tuple, LegendreSource] = {}
    # The rates of the last reaction only: each holds its cross section panel by panel.
    _rates: Dict[Tuple[int, bytes], ReactionRate] = {}

    def _rate(grid):
        key = _mt_for_sigma, grid.tobytes()
        if key not in _rates:
            for old in [k for k in _rates if k[0] != _mt_for_sigma]:
                del _rates[old]
            _rates[key] = reaction_rate(grid, phi, _section)
        return _rates[key]

    # Process each matrix in the MF34 covariance data
    for i in range(mf34_covmat.num_matrices):
        # Get matrix information
        isotope_row = mf34_covmat.isotope_rows[i]
        reaction_row = mf34_covmat.reaction_rows[i]
        l_row = mf34_covmat.l_rows[i]
        isotope_col = mf34_covmat.isotope_cols[i]
        reaction_col = mf34_covmat.reaction_cols[i]
        l_col = mf34_covmat.l_cols[i]

        # Filter by isotope/MT if specified
        if isotope is not None and isotope_row != isotope:
            continue
        if mt is not None and reaction_row != mt:
            continue

        # Get matrix and metadata
        base_matrix = mf34_covmat.matrices[i]
        is_relative = mf34_covmat.is_relative[i]
        frame = mf34_covmat.frame[i]

        # Get corresponding MF4 data for row and column channels
        if reaction_row not in mf4_data.mt:
            warnings.warn(f"No MF4 data found for MT{reaction_row} (row), skipping")
            continue
        if reaction_col not in mf4_data.mt:
            warnings.warn(f"No MF4 data found for MT{reaction_col} (col), skipping")
            continue

        mf4_mt_data_row = mf4_data.mt[reaction_row]
        mf4_mt_data_col = mf4_data.mt[reaction_col]

        # A section with no Legendre mesh of its own -- an isotropic MF4, LTT=0 --
        # cannot say where its coefficients change, so the covariance's own grid
        # is what the means get integrated on. Only the warning survives here:
        # the grid itself is rebuilt inside the source, from the same fallback.
        if not hasattr(mf4_mt_data_row, 'legendre_energies'):
            warnings.warn(f"Using MF34 energy grid as fallback for MT{reaction_row} (row)")
        if not hasattr(mf4_mt_data_col, 'legendre_energies') and reaction_col != reaction_row:
            warnings.warn(f"Using MF34 energy grid as fallback for MT{reaction_col} (col)")
        mf34_energy_grid = np.array(mf34_covmat.energy_grids[i])

        # Build effective weighting functions: sigma(E)*phi(E) for this matrix
        _mt_for_sigma = reaction_row
        if _mt_for_sigma in endf_object.pendf:
            _section = _pendf_grid(endf_object.pendf[_mt_for_sigma])
        else:
            warnings.warn(
                f"No PENDF data for MT{_mt_for_sigma}, "
                f"falling back to flux-only weighting for this matrix"
            )
            _section = None
            if _mt_for_sigma not in _flux_only_mts:
                _flux_only_mts.append(_mt_for_sigma)

        # Validate frame consistency for both row and column
        mf4_frame_row = mf4_mt_data_row.frame if hasattr(mf4_mt_data_row, 'frame') else "unknown"
        mf4_frame_col = mf4_mt_data_col.frame if hasattr(mf4_mt_data_col, 'frame') else "unknown"
        validate_frame_consistency(mf4_frame_row, frame)
        validate_frame_consistency(mf4_frame_col, frame)

        # Two-body CM→lab kinematics for this matrix pair (if output_frame='lab')
        _alpha_row = None
        _alpha_col = None
        _effective_frame = frame
        if output_frame == "lab":
            if mf4_frame_row == "CM" and hasattr(mf4_mt_data_row, '_awr') and mf4_mt_data_row._awr:
                _alpha_row = _two_body_kinematics(endf_object, reaction_row, mf4_mt_data_row)
                _effective_frame = "LAB"
            if mf4_frame_col == "CM" and hasattr(mf4_mt_data_col, '_awr') and mf4_mt_data_col._awr:
                _alpha_col = _two_body_kinematics(endf_object, reaction_col, mf4_mt_data_col)
                _effective_frame = "LAB"

        # Compute MG means directly on the MG grid (cached across iterations)
        legendre_orders_row = [l_row]
        legendre_orders_col = [l_col] if (l_col != l_row or reaction_col != reaction_row) else []

        cache_key_row = (id(mf4_mt_data_row), l_row, output_frame)
        if cache_key_row not in _mg_means_cache:
            _mg_means_cache[cache_key_row] = compute_base_cell_means(
                _rate(mg_energy_edges),
                resolve_legendre_source(mf4_mt_data_row, mg_energy_edges,
                                        max(legendre_orders_row), _alpha_row,
                                        _coeffs_cache),
                legendre_orders_row
            )[0]
        mg_base_means_row = _mg_means_cache[cache_key_row]

        if legendre_orders_col:
            cache_key_col = (id(mf4_mt_data_col), l_col, output_frame)
            if cache_key_col not in _mg_means_cache:
                _mg_means_cache[cache_key_col] = compute_base_cell_means(
                    _rate(mg_energy_edges),
                    resolve_legendre_source(mf4_mt_data_col, mg_energy_edges,
                                            max(legendre_orders_col), _alpha_col,
                                            _coeffs_cache),
                    legendre_orders_col
                )[0]
            mg_base_means_col = _mg_means_cache[cache_key_col]
        else:
            mg_base_means_col = mg_base_means_row

        mg_means_row_vals = mg_base_means_row[l_row]
        mg_means_col_vals = mg_base_means_col[l_col] if mg_base_means_col is not mg_base_means_row else mg_means_row_vals

        # Process covariance matrix
        base_matrix = mf34_covmat.matrices[i]

        if is_relative:
            # Direct collapse of relative covariance, matching NJOY ERRORR.
            #
            # The MF34 relative covariance R(i,j) is piecewise constant on its
            # coarse energy grid. NJOY collapses it on the union grid with
            # weights w_i^g (the sigma*phi integral of union cell i in group g)
            # and the cell means A_{l,i} of the coefficients:
            #
            #   R_MG(g,g') = Σ_{i,j} w_i^g A_{l,i} R(i,j) A_{l',j} w_j^{g'}
            #                / (W_g ā_{l,g} · W_{g'} ā_{l',g'})
            #
            # with W_g = Σ_i w_i^g and ā_{l,g} = Σ_i w_i^g A_{l,i} / W_g -- the
            # absolute covariance collapsed and divided by the group means
            # (collapse_relative_covariance). The absolute covariance is then
            # derived from R_MG and the group-mean Legendre coefficients.

            # 1) Build union grid (MF34 + MG boundaries)
            union_grid = build_union_grid(mf34_energy_grid, mg_energy_edges)

            # 2) Compute cell-averaged Legendre coefficients and flux integrals (cached)
            _ucache_key_row = (id(mf4_mt_data_row), l_row, output_frame, reaction_row,
                               mf34_energy_grid.tobytes())
            if _ucache_key_row in _union_means_cache:
                union_base_means_row, union_flux = _union_means_cache[_ucache_key_row]
            else:
                union_base_means_row, union_flux = compute_base_cell_means(
                    _rate(union_grid),
                    resolve_legendre_source(mf4_mt_data_row, union_grid,
                                            max(legendre_orders_row), _alpha_row,
                                            _coeffs_cache),
                    legendre_orders_row
                )
                _union_means_cache[_ucache_key_row] = (union_base_means_row, union_flux)
            if legendre_orders_col:
                _ucache_key_col = (id(mf4_mt_data_col), l_col, output_frame, reaction_col,
                                   mf34_energy_grid.tobytes())
                if _ucache_key_col in _union_means_cache:
                    union_base_means_col, _ = _union_means_cache[_ucache_key_col]
                else:
                    union_base_means_col, _col_flux = compute_base_cell_means(
                        _rate(union_grid),
                        resolve_legendre_source(mf4_mt_data_col, union_grid,
                                                max(legendre_orders_col), _alpha_col,
                                                _coeffs_cache),
                        legendre_orders_col
                    )
                    _union_means_cache[_ucache_key_col] = (union_base_means_col, _col_flux)
            else:
                union_base_means_col = union_base_means_row

            # 3) Expand relative MF34 matrix to union grid
            R_union = expand_matrix_to_union_grid(base_matrix, mf34_energy_grid, union_grid)

            # 4) Build the sigma*phi overlap weights w_{i,g}
            union_overlap_weights = _build_overlap_from_flux(
                union_grid, mg_energy_edges, union_flux
            )

            # 5) Compute MG means (group-mean coefficient a_bar_{l,g}); these
            #    serve both the a_l-weighted collapse and the relative<->absolute
            #    conversion below.
            mf34_mg_means_row = compute_mg_means(union_base_means_row, union_overlap_weights)[l_row]
            if union_base_means_col is union_base_means_row:
                mf34_mg_means_col = mf34_mg_means_row
            else:
                mf34_mg_means_col = compute_mg_means(union_base_means_col, union_overlap_weights)[l_col]

            # 6) Collapse R with NJOY's a_l-weighting (see comment above).
            relative_fine = collapse_relative_covariance(
                R_union,
                union_base_means_row[l_row],
                union_base_means_col[l_col],
                union_overlap_weights,
                mf34_mg_means_row,
                mf34_mg_means_col,
            )
            # NJOY drops elements whose group-mean product is non-positive
            # (it sets the relative covariance to zero); mirror that here so a
            # near-zero a_bar does not produce NaN/inf.
            relative_fine = np.nan_to_num(
                relative_fine, nan=0.0, posinf=0.0, neginf=0.0
            )

            col_vals_symmetric = mg_means_col_vals if mg_base_means_col is not mg_base_means_row else mg_means_row_vals
            if relative_normalization.lower() == "mg_cell":
                _abs_means = (mg_means_row_vals, col_vals_symmetric)
            else:  # "mf34_cell" (default, ENDF-preserving)
                _abs_means = (mf34_mg_means_row, mf34_mg_means_col)
            absolute_fine = relative_to_absolute(relative_fine, *_abs_means)
            mg_means_row_vals_to_store = mg_means_row_vals
            mg_means_col_vals_to_store = col_vals_symmetric
        else:
            # For absolute input: map to MG grid then derive relative using physics-grid means
            union_grid = build_union_grid(mf34_energy_grid, mg_energy_edges)
            overlap = _build_overlap_from_flux(union_grid, mg_energy_edges, _rate(union_grid).groups)
            rebin_operator = _group_fractions(union_grid, mf34_energy_grid, overlap)
            absolute_fine = collapse_covariance(base_matrix, rebin_operator)
            relative_fine = absolute_to_relative(
                absolute_fine, mg_means_row_vals, mg_means_col_vals
            )
            mg_means_row_vals_to_store = mg_means_row_vals
            mg_means_col_vals_to_store = mg_means_col_vals

        # Apply quality checks and add to result. Only a self block -- the same
        # (isotope, MT, L) on both sides -- is a covariance matrix with a
        # symmetry and a sign: a cross block (L != L1, or two reactions) is an
        # off-diagonal partition, and symmetrising or projecting it on its own
        # changes it into something MF34 does not state. A self block is
        # projected once, in the form the file states it, and the other form
        # derived from it with the same means, so the two stay one covariance
        # (a congruence keeps the result PSD).
        is_self = (isotope_row == isotope_col and reaction_row == reaction_col
                   and l_row == l_col)
        if not is_self:
            mg_relative, mg_absolute = relative_fine, absolute_fine
        elif is_relative:
            mg_relative = enforce_matrix_quality(relative_fine, "relative",
                                                 project_to_psd=project_to_psd)
            mg_absolute = relative_to_absolute(mg_relative, *_abs_means)
        else:
            mg_absolute = enforce_matrix_quality(absolute_fine, "absolute",
                                                 project_to_psd=project_to_psd)
            mg_relative = absolute_to_relative(mg_absolute, mg_means_row_vals,
                                               mg_means_col_vals)
        result.add_matrix(
            isotope_row, reaction_row, l_row,
            isotope_col, reaction_col, l_col,
            mg_relative, mg_absolute,
            mg_means_row_vals_to_store, mg_means_col_vals_to_store,
            _effective_frame
        )

    result.weighting_function = (
        weight_desc + " (sigma-weighted)" if not _flux_only_mts else
        weight_desc + " (sigma-weighted; flux-only for "
        + ", ".join(f"MT{m}" for m in _flux_only_mts) + ", which had no PENDF)"
    )
    return result


def _two_body_kinematics(endf_object, mt: int, mf4_mt_data) -> Tuple[float, float]:
    """``(awr, q)`` for the CM→lab change of a two-body neutron reaction.

    Elastic is ``γ = 1/AWR``; a discrete level needs its QI, which MF3 holds.
    Any other reaction is not two-body, and converting it with these
    kinematics would give a lab distribution of a different reaction.
    """
    mt = int(mt)
    if mt not in TWO_BODY_NEUTRON_MTS:
        raise ValueError(
            f"MT{mt}: output_frame='lab' converts CM coefficients with two-body "
            f"kinematics, which hold only for elastic (MT2) and discrete "
            f"inelastic levels (MT51-90); use output_frame='same' for this tape"
        )
    q = 0.0
    if mt != 2:
        mf3 = endf_object.mf[3] if 3 in endf_object.mf else None
        section = mf3.mt[mt] if mf3 is not None and mt in mf3.mt else None
        if section is None:
            raise ValueError(
                f"MT{mt}: the CM→lab change of a discrete level needs its QI, "
                f"which lives in MF3, and this tape has no MF3/MT{mt}"
            )
        q = float(section.q_reaction)
    return float(mf4_mt_data._awr), q


collapse_to_multigroup = MF34_to_MG
