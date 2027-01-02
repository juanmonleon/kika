"""Strict, format-neutral alignment of sensitivities and covariance blocks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, Iterable, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.cov.multigroup.mg_legendre_covariance import MultigroupLegendreCovariance
from kika.sensitivities.profile import SensitivityProfile
from kika.sensitivities.sdf import SDFData
from kika.UQ.fission_spectrum import NEGLIGIBLE, SpectrumParts, SpectrumRanges, ranges_of

if TYPE_CHECKING:
    from kika.endf.nuclide_pair_covariance import NuclidePairContribution
    from kika.endf.nuclide_covariance import NuclideContribution


AliasPolicy = Literal["exact", "tsurfer"]
MissingPolicy = Literal["error", "drop"]
NotGivenPolicy = Literal["error", "mark"]


@dataclass(frozen=True, order=True)
class ParameterKey:
    """A nuclear-data parameter independent of its source file format.

    Built by hand or taken from ``AlignmentResult.parameter_keys``. Instances are
    frozen and ordered by ``(kind, zaid, mt, order)``, which is the order of the aligned
    vectors (``"legendre"`` sorts before ``"spectrum"`` and this before ``"xs"``).

    Attributes
    ----------
    kind
        ``"xs"`` for a multigroup cross section, ``"legendre"`` for a Legendre moment of
        the angular distribution, ``"spectrum"`` for the spectrum of the fissions in one
        range of incident energy.
    zaid
        Nuclide identifier, ``1000 * Z + A``.
    mt
        ENDF reaction number.
    order
        Legendre order, or number of the range from 1 for ``"spectrum"``. None for ``"xs"``.
    """

    kind: Literal["xs", "legendre", "spectrum"]
    zaid: int
    mt: int
    order: Optional[int] = None

    @classmethod
    def from_sensitivity(cls, zaid: int, mt: int) -> "ParameterKey":
        """Key of a sensitivity reaction.

        Parameters
        ----------
        zaid
            Nuclide identifier, ``1000 * Z + A``.
        mt
            Reaction number of the sensitivity. 4000 or more means Legendre order
            ``mt - 4000`` of MT 2.

        Returns
        -------
        ParameterKey
            A ``"legendre"`` key for ``mt >= 4000``, an ``"xs"`` key otherwise.
        """
        if mt >= 4000:
            return cls("legendre", int(zaid), 2, int(mt) - 4000)
        return cls("xs", int(zaid), int(mt), None)

    @property
    def label(self) -> str:
        """Text such as ``"ZAID=26056 MT=2"``, with `` P<order>`` or `` range <order>`` appended for a key with an order."""
        suffix = {"legendre": f" P{self.order}", "spectrum": f" range {self.order}"}.get(self.kind, "")
        return f"ZAID={self.zaid} MT={self.mt}{suffix}"


@dataclass(frozen=True)
class ParameterIndex:
    """Meaning of one element of an aligned flat vector.

    Attributes
    ----------
    key
        The parameter the element belongs to.
    group
        Zero-based group number within the parameter, counted in ascending energy.
    energy_low, energy_high
        Lower and upper boundary of the group, in the unit of *energy_unit*.
    energy_unit
        Always ``"MeV"``: the aligned grid is converted to MeV.
    """

    key: ParameterKey
    group: int
    energy_low: float
    energy_high: float
    energy_unit: str = "MeV"


@dataclass(frozen=True)
class AliasMapping:
    """A sensitivity parameter matched to a covariance parameter under another key.

    Attributes
    ----------
    profile
        Zero-based position of the sensitivity profile in the input.
    source
        The key found in the sensitivity profile.
    target
        The key of the covariance block it was matched to.
    reason
        Free text naming the rule that applied (bound or natural ZAID, MT 101/102
        equivalence, MCNP MT -2 to capture, or a combination).
    """

    profile: int
    source: ParameterKey
    target: ParameterKey
    reason: str


@dataclass
class AlignmentReport:
    """Complete record of non-exact decisions made while aligning data.

    It is found on ``AlignmentResult.report``, on ``MissingCovarianceError.report`` and,
    for the propagation functions, on the ``alignment_report`` of their result.

    An exact alignment has empty ``aliases``, ``zeros_inserted``,
    ``zero_covariance_blocks``, ``missing_covariance``, ``dropped`` and
    ``policy_exclusions``, and coverages of 1.0. ``assumptions`` can still hold
    entries (an energy grid in eV, a covariance without ``is_relative`` flags).

    Attributes
    ----------
    aliases
        Parameters matched under another key (``alias_policy="tsurfer"`` only).
    zeros_inserted
        Per profile (zero-based position), the aligned keys the profile does not have
        and for which a zero sensitivity was used.
    zero_covariance_blocks
        Pairs ``(row, col)`` of aligned keys with no covariance block, taken as zero.
        Each pair is listed once, with ``row`` at or before ``col`` in the aligned
        order.
    not_given
        Pairs ``(row, col)`` of aligned keys, listed in the same way, whose covariance is
        not given, or only in part, in groups where the sensitivities are not zero.
    null_variance
        Aligned keys with a variance of zero in a group where a sensitivity is not zero:
        that group adds nothing, and a file of covariances cannot say whether the
        variance is zero or was not evaluated.
    missing_covariance
        Sensitivity keys with no diagonal covariance block.
    dropped
        The keys of *missing_covariance* that were removed (``missing="drop"``).
    between_nuclides
        Pairs ``(row, col)`` of aligned keys of two nuclides that have a covariance block.
        Any other two parameters of different nuclides are taken as independent.
    policy_exclusions
        Per profile, keys removed by a filter of the calling function (or by an alias
        collision resolved in favour of the closer key).
    assumptions
        One sentence per assumption made: unit conversions of an energy grid,
        covariance blocks treated as relative or converted from absolute,
        symmetrisation of single-precision blocks, and the filters of the calling
        function.
    parameter_coverage
        One value per profile: the fraction of the profile's reactions, as passed to
        the alignment, that were kept (1.0 for an empty profile). Only covariance and
        alias losses lower it; removals made beforehand by a calling function (filters
        of :func:`~kika.UQ.sandwich.sandwich_uncertainty_propagation` or
        :func:`~kika.UQ.similarity.similarity_ck`) are not counted.
    sensitivity_coverage
        One value per profile: the fraction of the sum of ``|S|`` over all its groups
        and reactions, as passed to the alignment, that was kept (1.0 when that sum
        is zero). The same removals are not counted.
    """

    aliases: List[AliasMapping] = field(default_factory=list)
    zeros_inserted: Dict[int, List[ParameterKey]] = field(default_factory=dict)
    zero_covariance_blocks: List[Tuple[ParameterKey, ParameterKey]] = field(default_factory=list)
    not_given: List[Tuple[ParameterKey, ParameterKey]] = field(default_factory=list)
    null_variance: List[ParameterKey] = field(default_factory=list)
    missing_covariance: List[ParameterKey] = field(default_factory=list)
    dropped: List[ParameterKey] = field(default_factory=list)
    between_nuclides: List[Tuple[ParameterKey, ParameterKey]] = field(default_factory=list)
    policy_exclusions: Dict[int, List[ParameterKey]] = field(default_factory=dict)
    assumptions: List[str] = field(default_factory=list)
    parameter_coverage: List[float] = field(default_factory=list)
    sensitivity_coverage: List[float] = field(default_factory=list)


class AlignmentError(ValueError):
    """Base error for a sensitivity/covariance alignment failure."""

    def __init__(self, message: str, report: Optional[AlignmentReport] = None):
        super().__init__(message)
        self.report = report


class MissingCovarianceError(AlignmentError):
    """Raised when sensitivity parameters lack covariance data."""


@dataclass
class AlignmentResult:
    """Aligned sensitivity vectors, absolute sigmas, relative covariance and index.

    Returned by :func:`align_sensitivity_covariance`. All arrays share one flat
    parameter axis of ``n_parameters = len(parameter_keys) * n_groups`` elements: the
    parameters in ``parameter_keys`` order, each with its ``n_groups`` groups in
    ascending energy.

    Attributes
    ----------
    sensitivity_vectors : numpy.ndarray
        Shape ``(n_profiles, n_parameters)``. Relative sensitivity coefficients
        (dimensionless), zero where a profile has no reaction for the parameter.
    sensitivity_uncertainties : numpy.ndarray
        Same shape. Absolute one-sigma uncertainty of each sensitivity coefficient (in
        the unit of the sensitivity); NaN where the profile's reaction has no
        uncertainty, zero where a zero sensitivity was inserted.
    covariance : numpy.ndarray
        Shape ``(n_parameters, n_parameters)``, symmetric. Relative covariance of the
        cross-section and Legendre-moment parameters, zero for pairs with no block
        (see *covariance* in :func:`prepare_covariance` for how blocks are read as
        relative).
    index : tuple of ParameterIndex
        One entry per element of the flat axis.
    parameter_keys : tuple of ParameterKey
        The aligned parameters, in sorted order: the union of the profiles' keys after
        aliasing and dropping.
    reaction_spans : dict
        Maps the position of a parameter in *parameter_keys* (not its MT) to
        ``(start, n_groups)`` on the flat axis.
    profiles : tuple of SensitivityProfile
        The input profiles as format-neutral objects, before any alias or drop.
    report : AlignmentReport
        What was aliased, inserted, dropped or assumed.
    not_given : numpy.ndarray of bool
        Shape of *covariance*: where the covariance is not given, and *covariance* is
        zero, or where only a part of it is, and *covariance* is that part.
    spectrum_parts : dict
        For the position of a profile and the key of its sensitivity to a spectrum, how it is shared out
        between the ``"spectrum"`` parameters.
    """

    sensitivity_vectors: np.ndarray
    sensitivity_uncertainties: np.ndarray
    covariance: np.ndarray
    index: Tuple[ParameterIndex, ...]
    parameter_keys: Tuple[ParameterKey, ...]
    reaction_spans: Dict[int, Tuple[int, int]]
    profiles: Tuple[SensitivityProfile, ...]
    report: AlignmentReport
    not_given: Optional[np.ndarray] = None
    spectrum_parts: Dict[Tuple[int, ParameterKey], SpectrumParts] = field(default_factory=dict)


@dataclass
class PreparedCovariance:
    """Normalized covariance blocks reusable for profiles on one exact grid.

    Returned by :func:`prepare_covariance` and accepted as *prepared_covariance* by
    :func:`align_sensitivity_covariance` and
    :func:`~kika.UQ.similarity.similarity_ck`, to avoid normalising the same
    covariance again for each call.

    Attributes
    ----------
    energy_grid_mev : numpy.ndarray
        Group boundaries in MeV, strictly increasing: the grid of the profile it was
        prepared from.
    blocks : dict
        Maps ``(row, col)`` pairs of :class:`ParameterKey` to relative covariance
        matrices of shape ``(n_groups, n_groups)``. Both ``(row, col)`` and
        ``(col, row)`` are stored.
    assumptions : tuple of str
        The assumptions made while normalising, copied into the report of each
        alignment that uses the object.
    partial : dict
        For the pairs of *blocks* where it happens, a matrix of bool: the entries that are
        only a part of the covariance.
    remarks : dict
        For a :class:`ParameterKey` that is not in *blocks*, why.
    spectra : dict
        For the :class:`ParameterKey` of a sensitivity to the spectrum of fission, the
        ranges of incident energy whose spectrum has a covariance. *blocks* has each.
    """

    energy_grid_mev: np.ndarray
    blocks: Dict[Tuple[ParameterKey, ParameterKey], np.ndarray]
    assumptions: Tuple[str, ...] = ()
    partial: Dict[Tuple[ParameterKey, ParameterKey], np.ndarray] = field(default_factory=dict)
    remarks: Dict[ParameterKey, str] = field(default_factory=dict)
    spectra: Dict[ParameterKey, SpectrumRanges] = field(default_factory=dict)


CovarianceInput = Union[
    CrossSectionCovariance, "NuclideContribution", Sequence[Union[CrossSectionCovariance, "NuclideContribution", "NuclidePairContribution"]]
]
LegendreCovarianceInput = Union[
    MultigroupLegendreCovariance, Sequence[MultigroupLegendreCovariance]
]


def _as_list(value):
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _as_profile(value: Union[SensitivityProfile, SDFData]) -> SensitivityProfile:
    if isinstance(value, SensitivityProfile):
        return value
    if isinstance(value, SDFData):
        return value.to_sensitivity_profile()
    raise TypeError("profiles must contain SensitivityProfile or SDFData objects")


def _grid_to_mev(grid: Iterable[float], unit: str) -> np.ndarray:
    values = np.asarray(grid, dtype=float)
    if unit == "MeV":
        return values
    if unit == "eV":
        return values * 1.0e-6
    raise AlignmentError(f"unsupported energy unit {unit!r}; expected 'eV' or 'MeV'")


def _require_grid_match(
    expected: np.ndarray,
    actual: Iterable[float],
    unit: str,
    *,
    rtol: float,
    source: str,
) -> None:
    candidate = _grid_to_mev(actual, unit)
    if candidate.ndim != 1 or np.any(np.diff(candidate) <= 0.0):
        raise AlignmentError(f"{source} energy grid must be one-dimensional and strictly increasing")
    if candidate.shape != expected.shape or not np.allclose(
        candidate, expected, rtol=rtol, atol=0.0
    ):
        raise AlignmentError(
            f"{source} energy grid does not exactly match the sensitivity grid after unit "
            "conversion. Partial alignment is not performed; explicitly condense the "
            "sensitivity profile or covariance grid first."
        )


def _store_block(
    blocks: Dict[Tuple[ParameterKey, ParameterKey], np.ndarray],
    row: ParameterKey,
    col: ParameterKey,
    matrix: np.ndarray,
    source: str,
) -> bool:
    """Store one block and return whether float32 symmetry noise was removed."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise AlignmentError(f"non-square covariance block {row.label} x {col.label} in {source}")
    if np.isinf(matrix).any():
        raise AlignmentError(f"infinite value in covariance block {row.label} x {col.label} in {source}")

    symmetrized = False
    if row == col and not np.array_equal(matrix, matrix.T, equal_nan=True):
        # Binary COVERX stores single-precision values.  Some real SCALE
        # libraries contain independently rounded upper/lower triangles; the
        # observed differences are below 6e-8 in absolute covariance and are
        # sometimes larger than a few ULPs for coefficients close to zero.
        # Accept only that representational noise; materially asymmetric
        # covariance still fails loudly.
        if not np.allclose(matrix, matrix.T, rtol=5.0e-7, atol=2.0e-8, equal_nan=True):
            raise AlignmentError(
                f"incompatible asymmetric diagonal covariance block {row.label} in {source}"
            )
        matrix = 0.5 * (matrix + matrix.T)
        symmetrized = True

    for key, value in (((row, col), matrix), ((col, row), matrix.T)):
        previous = blocks.get(key)
        if previous is not None and not np.allclose(
            previous, value, rtol=1e-12, atol=1e-15, equal_nan=True
        ):
            raise AlignmentError(
                f"incompatible duplicate covariance block {key[0].label} x {key[1].label}"
            )
        blocks[key] = value.copy()
    return symmetrized


def _settle_not_given(matrix, partial, vectors, uncertainties, keys, n_groups, refuse, report) -> np.ndarray:
    """Zero, in place, the ``nan`` entries, and say where the covariance is not complete; AlignmentError if that is refused and a sensitivity needs it."""
    absent = np.isnan(matrix)
    used = ((vectors != 0.0) | (np.nan_to_num(uncertainties) != 0.0)).any(axis=0)
    report.null_variance = [keys[i] for i in np.unique(np.flatnonzero(used & (np.diagonal(matrix) == 0.0) & ~np.diagonal(partial)) // n_groups)]

    def reactions(entries):
        return ", ".join(keys[i].label for i in np.unique(np.flatnonzero(entries.any(axis=1)) // n_groups))

    needed = (absent | partial) & np.outer(used, used)
    if needed.any() and refuse:
        raise AlignmentError(
            "the covariance is not given (nan) in groups where the sensitivity is not zero: "
            + reactions(needed), report)
    matrix[absent] = 0.0
    if (absent & ~needed).any():
        report.assumptions.append(
            "covariance not given (nan) in groups where every sensitivity is zero, entered as zero: "
            + reactions(absent & ~needed))
    pairs = np.unique(np.argwhere(np.triu(needed)) // n_groups, axis=0)
    report.not_given = [(keys[i], keys[j]) for i, j in pairs]
    return needed


def _relative_xs_blocks(
    covariance: Sequence[CrossSectionCovariance],
    expected_grid: np.ndarray,
    report: AlignmentReport,
    energy_rtol: float,
) -> Dict[Tuple[ParameterKey, ParameterKey], np.ndarray]:
    blocks: Dict[Tuple[ParameterKey, ParameterKey], np.ndarray] = {}
    for source_index, cov in enumerate(covariance):
        source = f"cross-section covariance[{source_index}]"
        for field_name, what in (("incident_energy", "the spectrum of the neutrons of a reaction (MF35)"),
                                 ("products", "the production of nuclides (MF40)")):
            if cov.metadata.get(field_name) is not None:
                raise AlignmentError(f"{source} is the covariance of {what}, not that of a cross section: no sensitivity here is to that")
        if cov.energy_unit != "MeV":
            report.assumptions.append(
                f"{source} energy grid converted from {cov.energy_unit} to MeV"
            )
        if cov.energy_grid is None:
            raise AlignmentError(f"{source} has no shared multigroup energy grid")
        _require_grid_match(
            expected_grid, cov.energy_grid, cov.energy_unit, rtol=energy_rtol, source=source
        )
        if cov.is_relative and len(cov.is_relative) != len(cov.matrices):
            raise AlignmentError(f"{source} has an incomplete is_relative block index")
        unmarked = not cov.is_relative
        if unmarked:
            note = f"{source} has no is_relative flags; blocks were treated as relative"
            if note not in report.assumptions:
                report.assumptions.append(note)

        for block_index, (zaid_r, mt_r, zaid_c, mt_c, raw) in enumerate(
            zip(
                cov.isotope_rows,
                cov.reaction_rows,
                cov.isotope_cols,
                cov.reaction_cols,
                cov.matrices,
            )
        ):
            row = ParameterKey("xs", int(zaid_r), int(mt_r))
            col = ParameterKey("xs", int(zaid_c), int(mt_c))
            matrix = np.asarray(raw, dtype=float)
            if matrix.shape != (len(expected_grid) - 1, len(expected_grid) - 1):
                raise AlignmentError(
                    f"{source} block {block_index} shape {matrix.shape} does not match the energy grid"
                )
            is_relative = True if unmarked else bool(cov.is_relative[block_index])
            if not is_relative:
                xs_row = cov.cross_sections.get((row.zaid, row.mt))
                xs_col = cov.cross_sections.get((col.zaid, col.mt))
                if xs_row is None or xs_col is None:
                    raise AlignmentError(
                        f"absolute covariance block {row.label} x {col.label} requires "
                        "row and column cross sections for conversion to relative covariance"
                    )
                xs_row = np.asarray(xs_row, dtype=float)
                xs_col = np.asarray(xs_col, dtype=float)
                if xs_row.shape != (len(expected_grid) - 1,) or xs_col.shape != xs_row.shape:
                    raise AlignmentError("cross-section vectors do not match the covariance grid")
                scale = np.outer(xs_row, xs_col)
                if np.any(scale == 0.0):
                    raise AlignmentError(
                        f"absolute covariance block {row.label} x {col.label} cannot be "
                        "converted because a required cross section is zero"
                    )
                matrix = matrix / scale
                report.assumptions.append(
                    f"{source} block {row.label} x {col.label} converted from absolute "
                    "to relative covariance using its row and column cross sections"
                )
            if _store_block(blocks, row, col, matrix, source):
                note = (
                    f"{source} diagonal covariance blocks were symmetrized within "
                    "float32 rounding tolerance"
                )
                if note not in report.assumptions:
                    report.assumptions.append(note)
    return blocks


def _relative_legendre_blocks(
    covariance: Sequence[MultigroupLegendreCovariance],
    expected_grid: np.ndarray,
    report: AlignmentReport,
    energy_rtol: float,
) -> Dict[Tuple[ParameterKey, ParameterKey], np.ndarray]:
    blocks: Dict[Tuple[ParameterKey, ParameterKey], np.ndarray] = {}
    for source_index, cov in enumerate(covariance):
        source = f"Legendre covariance[{source_index}]"
        if cov.energy_unit != "MeV":
            report.assumptions.append(
                f"{source} energy grid converted from {cov.energy_unit} to MeV"
            )
        _require_grid_match(
            expected_grid, cov.energy_grid, cov.energy_unit, rtol=energy_rtol, source=source
        )
        lengths = {
            len(cov.isotope_rows), len(cov.reaction_rows), len(cov.l_rows),
            len(cov.isotope_cols), len(cov.reaction_cols), len(cov.l_cols),
            len(cov.relative_matrices),
        }
        if len(lengths) != 1:
            raise AlignmentError(f"{source} has inconsistent block metadata lengths")
        for values in zip(
            cov.isotope_rows, cov.reaction_rows, cov.l_rows,
            cov.isotope_cols, cov.reaction_cols, cov.l_cols,
            cov.relative_matrices,
        ):
            zaid_r, mt_r, order_r, zaid_c, mt_c, order_c, matrix = values
            row = ParameterKey("legendre", int(zaid_r), int(mt_r), int(order_r))
            col = ParameterKey("legendre", int(zaid_c), int(mt_c), int(order_c))
            if np.asarray(matrix).shape != (len(expected_grid) - 1, len(expected_grid) - 1):
                raise AlignmentError(f"{source} block shape does not match the energy grid")
            if _store_block(blocks, row, col, matrix, source):
                note = (
                    f"{source} diagonal covariance blocks were symmetrized within "
                    "float32 rounding tolerance"
                )
                if note not in report.assumptions:
                    report.assumptions.append(note)
    return blocks


#: The sensitivities to the average cosine in the laboratory and to the spectrum of fission.
_COSINE, _FISSION_SPECTRUM = 251, 1018


def _spectrum_keys(key: ParameterKey, ranges: SpectrumRanges) -> List[ParameterKey]:
    return [ParameterKey("spectrum", key.zaid, key.mt, r) for r in range(1, len(ranges.limits) + 1)]


def _neutrons(profile: SensitivityProfile, zaid: int) -> Optional[np.ndarray]:
    """The sensitivity to the neutrons per fission of a nuclide, also where a filter has left it out of the profile."""
    found = {r.mt: r.sensitivity for r in profile.reactions if r.zaid == zaid and r.mt in (452, 456)}
    found = {**profile.metadata.get("neutrons_per_fission", {}).get(zaid, {}), **found}
    return np.asarray(found.get(452, found.get(456)), dtype=float) if found else None


def _names_of_nuclide(given: "NuclideContribution") -> Tuple[Dict[ParameterKey, object], Dict[ParameterKey, str]]:
    """The quantity of a nuclide's matrix that each sensitivity is to, and why some have none."""
    zaid, names, remarks = given.zaid, {}, {}
    cosine = ParameterKey("xs", zaid, _COSINE)
    for q in given.quantities:
        if isinstance(q, int):
            names[ParameterKey("xs", zaid, q)] = q
        elif isinstance(q, tuple) and len(q) == 2 and q[0] == 2:
            names[ParameterKey("legendre", zaid, 2, q[1])] = q
            if q[1] == 1 and given._inside(q)[2] == "lab":
                names[cosine] = q
            elif q[1] == 1:
                remarks[cosine] = f'{cosine.label} is the average cosine in the laboratory: ask for the groups with frame="lab"'
    return names, remarks


def _nuclide_blocks(given: "NuclideContribution", source: str, expected_grid, energy_rtol, wanted, prepared: PreparedCovariance) -> None:
    """Add to *prepared* the blocks of a nuclide between the parameters in *wanted*, or between all."""
    from kika.processing.covariances import PairState

    _require_grid_match(expected_grid, given.edges, "eV", rtol=energy_rtol, source=source)
    names, remarks = _names_of_nuclide(given)
    prepared.remarks.update(remarks)
    keys = sorted(k for k in names if wanted is None or k in wanted)
    for i, row in enumerate(keys):
        for col in keys[i:]:
            one, other = names[row], names[col]
            state = given.pair_state(one, other)
            block = _relative_block(given.covariance(one, other), given.average(one), given.average(other), state == PairState.NOT_GIVEN)
            if row == col:
                block = 0.5 * (block + block.T)
            _store_block(prepared.blocks, row, col, block, source)
            partial = state == PairState.PARTIAL
            if partial.any():
                prepared.partial[row, col], prepared.partial[col, row] = partial, partial.T
    spectrum = ParameterKey("xs", given.zaid, _FISSION_SPECTRUM)
    if 18 in given._source.spectra and (wanted is None or spectrum in wanted):
        if (spectrum, spectrum) in prepared.blocks or spectrum in prepared.spectra:
            raise AlignmentError(f"two covariances of {spectrum.label} are given")
        prepared.spectra[spectrum] = found = ranges_of(given)
        # The format has no place for the covariance of a spectrum with anything else, other ranges included.
        unknown, own = np.full((len(expected_grid) - 1,) * 2, np.nan), _spectrum_keys(spectrum, found)
        for i, (row, relative) in enumerate(zip(own, found.relative)):
            _store_block(prepared.blocks, row, row, 0.5 * (relative + relative.T), source)
            for col in [*own[i + 1:], *keys]:
                _store_block(prepared.blocks, row, col, unknown, source)


def _relative_block(absolute, one, other, unknown) -> np.ndarray:
    scale = np.outer(one, other)
    # A cross section that is zero in a group has no relative covariance there, and adds nothing.
    block = np.divide(absolute, scale, out=np.where(absolute == 0.0, 0.0, np.nan), where=scale != 0.0)
    block[unknown] = np.nan
    return block


def _pair_blocks(given: "NuclidePairContribution", source: str, expected_grid, energy_rtol, wanted, prepared: PreparedCovariance) -> List[str]:
    """Add to *prepared* the blocks between two nuclides, and what to say of them."""
    from kika.endf.nuclide_pair_covariance import larger
    from kika.processing.covariances import PairState

    _require_grid_match(expected_grid, given.edges, "eV", rtol=energy_rtol, source=source)
    notes = [f"{source}: {text}" for text in given._source.notes]
    rows, columns = ({k: q for k, q in _names_of_nuclide(side)[0].items() if wanted is None or k in wanted} for side in given.sides)
    for row, one in rows.items():
        for col, other in columns.items():
            state = given.pair_state(one, other)
            unknown = state == PairState.NOT_GIVEN
            if not given.relates(one, other) and not (given._source._rejected and unknown.all()):
                continue
            block = _relative_block(given.covariance(one, other), given.sides[0].average(one), given.sides[1].average(other), unknown)
            _store_block(prepared.blocks, row, col, block, source)
            variances = [np.diag(prepared.blocks[key, key]) for key in (row, col) if (key, key) in prepared.blocks]
            count, largest = larger(block, *variances) if len(variances) == 2 else (0, 0.0)
            if count:
                notes.append(f"{source}: {count} entries between {row.label} and {col.label} are larger than the variances allow "
                             f"(a correlation of up to {largest:.3g}), and are used as they are")
    return notes


def _left_between(nuclides, materials) -> List[str]:
    """The nuclides whose evaluations state a covariance between them that was not passed."""
    passed = {frozenset(m.zaids) for m in materials}
    out = []
    for i, one in enumerate(nuclides):
        for other in nuclides[i + 1:]:
            pair = [n._source for n in (one, other)]
            stated = any(b._evaluated.is_called(material) for a, b in (pair, pair[::-1]) for material in a.stated.beyond)
            if stated and frozenset((one.zaid, other.zaid)) not in passed:
                out.append(f"the evaluations state a covariance between {pair[0].name} and {pair[1].name} that was not passed (with_nuclide gives it): they are taken as independent")
    return out


_ZAID_ALIASES = {4309: 4009, 4509: 4009, 1801: 1001, 1901: 1001, 6312: 6000}


def _alias_candidates(key: ParameterKey) -> List[Tuple[ParameterKey, str]]:
    candidates: List[Tuple[ParameterKey, str]] = []
    mapped_zaid = _ZAID_ALIASES.get(key.zaid)
    if mapped_zaid is not None:
        candidates.append((ParameterKey(key.kind, mapped_zaid, key.mt, key.order), "bound/natural ZAID"))
    if key.kind == "xs" and key.mt in (101, 102):
        other = 102 if key.mt == 101 else 101
        candidates.append((ParameterKey("xs", key.zaid, other), "MT 101/102 equivalence"))
        if mapped_zaid is not None:
            candidates.append((ParameterKey("xs", mapped_zaid, other), "ZAID and MT 101/102 equivalence"))
    if key.kind == "xs" and key.mt == -2:
        candidates.append((ParameterKey("xs", key.zaid, 101), "MCNP MT -2 to capture"))
        if mapped_zaid is not None:
            candidates.append((ParameterKey("xs", mapped_zaid, 101), "MCNP MT -2 and ZAID alias"))
    return candidates


def _resolve_key(
    source: ParameterKey,
    available: set,
    alias_policy: AliasPolicy,
) -> Tuple[Optional[ParameterKey], Optional[str]]:
    if source in available:
        return source, None
    if source.mt < 0 and source.mt != -2:
        raise AlignmentError(f"unsupported negative reaction identifier: {source.label}")
    if alias_policy == "tsurfer":
        matches = [(candidate, reason) for candidate, reason in _alias_candidates(source) if candidate in available]
        unique = {candidate for candidate, _ in matches}
        if len(unique) > 1:
            raise AlignmentError(
                f"ambiguous TSURFER alias for {source.label}: "
                + ", ".join(candidate.label for candidate in sorted(unique))
            )
        if matches:
            return matches[0]
    return None, None


def prepare_covariance(
    profile: Union[SensitivityProfile, SDFData],
    covariance: Optional[CovarianceInput] = None,
    legendre_covariance: Optional[LegendreCovarianceInput] = None,
    *,
    energy_rtol: float = 1.0e-8,
) -> PreparedCovariance:
    """Normalise covariance blocks once for repeated calculations on one grid.

    Both orientations of each block are stored, and a slightly asymmetric diagonal
    block (single-precision rounding) is symmetrised.

    Parameters
    ----------
    profile
        Gives the energy grid the covariance must match (converted to MeV).
    covariance
        One cross-section covariance or a sequence of them. The result is read as a
        relative covariance in the unit the covariance object stores; nothing checks
        or converts percent versus fraction. Each block follows the ``is_relative``
        flags of the object: a block flagged absolute is divided by the outer product
        of the cross sections of its row and column parameters (per group); a block
        flagged relative is used as it is; a covariance with no flags is taken as
        relative, which is recorded in the report's ``assumptions``. A flag list that
        is non-empty and has a different length from the list of blocks raises
        ``AlignmentError``, as does a cross section that is missing, of the wrong
        shape or zero.

        It can also be the matrix of a nuclide in the same groups,
        ``run.nuclide_covariance().groups(edges, weight)``
        (:class:`~kika.endf.nuclide_covariance.NuclideContribution`), alone or in the
        sequence. It keeps the covariances between cross sections, neutrons per fission and
        Legendre coefficients, and what is known only in part is marked. A sensitivity to
        MT 251 is to the first order of MT 2, which needs ``frame="lab"`` in *groups*. One to
        MT 1018 is to the spectrum of fission. It is shared out between the ranges of incident
        energy whose spectrum has a covariance, by the sensitivity of the same profile to the
        neutrons per fission (MT 452, or 456); the covariance between two ranges, or with
        anything else, is not given. No sensitivity is to a production.

        Two nuclides are taken as independent, unless the sequence has what is given between them in the same groups,
        ``one.with_nuclide(other).groups(edges, weight)``
        (:class:`~kika.endf.nuclide_pair_covariance.NuclidePairContribution`), beside the matrix of each.
    legendre_covariance
        One multigroup Legendre covariance or a sequence of them. Its blocks are read
        from ``relative_matrices`` and are relative by construction.
    energy_rtol
        Relative tolerance of the element-wise comparison between the covariance
        grids and the grid of *profile*. The grids must have the same number of
        boundaries; no condensation or partial alignment is done.

    Returns
    -------
    PreparedCovariance
        The relative blocks, keyed by pairs of :class:`ParameterKey`, with ``nan``
        where the covariance is not given.

    Raises
    ------
    AlignmentError
        If a covariance has no shared energy grid, its grid (after conversion to MeV)
        is not strictly increasing or does not match that of *profile*, an energy
        unit is not eV or MeV, the metadata of a Legendre covariance has inconsistent
        lengths, a block is non-square, has an infinite value, is of the wrong shape, materially
        asymmetric on the diagonal or inconsistent with a duplicate of itself, the
        ``is_relative`` flags are of the wrong length, an absolute block lacks a
        cross section, has one of the wrong shape or a zero one, a covariance is that of a
        spectrum (MF35) or of productions (MF40), or no block is given at all.
    TypeError
        If *profile* is neither a
        :class:`~kika.sensitivities.profile.SensitivityProfile` nor an
        :class:`~kika.sensitivities.sdf.SDFData`.
    """
    return _prepared(_as_profile(profile).grid_in("MeV"), covariance, legendre_covariance, energy_rtol)


def _prepared(expected_grid, covariance, legendre_covariance, energy_rtol, wanted=None) -> PreparedCovariance:
    """:func:`prepare_covariance`, with the blocks of a nuclide only between the parameters in *wanted*."""
    from kika.endf.nuclide_pair_covariance import NuclidePairContribution
    from kika.endf.nuclide_covariance import NuclideContribution
    from kika.processing.groups.integrals import rounding_note

    report, given = AlignmentReport(), _as_list(covariance)
    nuclides = [c for c in given if isinstance(c, NuclideContribution)]
    materials = [c for c in given if isinstance(c, NuclidePairContribution)]
    blocks = _relative_xs_blocks([c for c in given if not isinstance(c, (NuclideContribution, NuclidePairContribution))], expected_grid, report, energy_rtol)
    legendre_blocks = _relative_legendre_blocks(
        _as_list(legendre_covariance), expected_grid, report, energy_rtol
    )
    for key, matrix in legendre_blocks.items():
        if key in blocks:
            raise AlignmentError(f"duplicate covariance block across covariance types: {key}")
        blocks[key] = matrix
    out = PreparedCovariance(expected_grid.copy(), blocks, tuple(report.assumptions))
    for index, nuclide in enumerate(nuclides):
        _nuclide_blocks(nuclide, f"nuclide covariance[{index}]", expected_grid, energy_rtol, wanted, out)
        if nuclide.rounded:
            out.assumptions += (f"nuclide covariance[{index}]: {rounding_note(nuclide.rounded)}",)
    for material in materials:
        out.assumptions += tuple(_pair_blocks(material, f"covariance between {' and '.join(material.names)}", expected_grid, energy_rtol, wanted, out))
    out.assumptions += tuple(_left_between(nuclides, materials))
    if not blocks and not nuclides:
        raise AlignmentError("at least one covariance block is required")
    return out


def align_sensitivity_covariance(
    profiles: Sequence[Union[SensitivityProfile, SDFData]],
    covariance: Optional[CovarianceInput] = None,
    legendre_covariance: Optional[LegendreCovarianceInput] = None,
    *,
    alias_policy: AliasPolicy = "exact",
    missing: MissingPolicy = "error",
    energy_rtol: float = 1.0e-8,
    prepared_covariance: Optional[PreparedCovariance] = None,
    not_given: NotGivenPolicy = "error",
) -> AlignmentResult:
    """Align one or more sensitivity profiles with relative covariance blocks.

    Profile keys are combined by union. A missing key in one profile is an
    explicit zero sensitivity; a key missing from covariance is an error unless
    ``missing="drop"`` is requested.

    The result puts every profile and the covariance on one flat axis: the selected
    parameters (a :class:`ParameterKey` each: nuclide, MT, and Legendre order where
    it applies) in sorted order, each with its energy groups in ascending energy. The
    sandwich rule ``S @ C @ S`` can then be applied directly to the rows of
    ``sensitivity_vectors``. A covariance that is not given (``nan``) is entered as
    zero, with a note in the report, if no sensitivity multiplies it; *not_given* says
    what to do if one does. The covariance of a pair of parameters with no block is
    zero and is listed in the report. A covariance block for a parameter that no
    profile has is ignored, without a report entry. All profiles must share the grid
    of the first one, and the covariance must match it; nothing is condensed.

    Parameters
    ----------
    profiles
        One or more sensitivity profiles on the same energy grid, whose sensitivities
        are relative coefficients and whose uncertainties are absolute. A profile
        reaction with MT 4000 or more is Legendre order ``MT - 4000`` of MT 2.
    covariance
        One cross-section covariance, one matrix of a nuclide, or a sequence of them. How
        they are read is described under *covariance* in :func:`prepare_covariance`.
    legendre_covariance
        One multigroup Legendre covariance or a sequence of them (relative; see
        :func:`prepare_covariance`).
    alias_policy : {"exact", "tsurfer"}
        ``"exact"`` matches a sensitivity key only to the identical covariance key.
        ``"tsurfer"`` also accepts, for a key with no block: the natural or bound ZAID
        for ZAIDs 4309 and 4509 (to 4009), 1801 and 1901 (to 1001) and 6312 (to 6000);
        MT 101 for MT 102 and the reverse; MT 101 for MCNP MT -2. Each use is
        recorded in ``report.aliases``. When two sensitivity keys of one profile map
        to the same key, the one needing fewer substitutions is kept (the other goes
        to ``report.policy_exclusions``).
    missing : {"error", "drop"}
        What to do with a sensitivity key that has no diagonal covariance block (after
        aliasing). ``"error"`` raises; ``"drop"`` removes it from every profile and
        lists it in ``report.missing_covariance`` and ``report.dropped``.
    energy_rtol
        Relative tolerance of the element-wise grid comparisons (profiles with each
        other and with the covariance). Energies in eV are converted to MeV first.
    prepared_covariance
        Normalised covariance from :func:`prepare_covariance`, used in place of
        *covariance* and *legendre_covariance*. Its grid must match that of the
        profiles.
    not_given : {"error", "mark"}
        What to do with a covariance that is not given (``nan``), or only in part, in a
        group whose sensitivity, or its uncertainty, is not zero. ``"error"`` raises;
        ``"mark"`` keeps what is given and marks it in the ``not_given`` of the result
        and of its report.

    Returns
    -------
    AlignmentResult
        The aligned vectors, covariance, index and report.

    Raises
    ------
    ValueError
        If *alias_policy*, *missing* or *not_given* is not one of the strings above, *profiles* is
        empty, or *prepared_covariance* is given together with *covariance* or
        *legendre_covariance*.
    MissingCovarianceError
        If a sensitivity key has no covariance and ``missing="error"``. Its ``report``
        carries the keys.
    AlignmentError
        If a grid does not match, an energy unit is not eV or MeV, a covariance block
        is invalid (see :func:`prepare_covariance`), a sensitivity MT is negative and
        not -2 (and not itself in the covariance), an alias is ambiguous or collides
        with an equally close key, no parameter remains after dropping, the
        assembled covariance is not symmetric, or it is not given where it is needed
        and ``not_given="error"``.
    TypeError
        If an element of *profiles* is neither a
        :class:`~kika.sensitivities.profile.SensitivityProfile` nor an
        :class:`~kika.sensitivities.sdf.SDFData`.
    """
    if alias_policy not in ("exact", "tsurfer"):
        raise ValueError("alias_policy must be 'exact' or 'tsurfer'")
    if missing not in ("error", "drop"):
        raise ValueError("missing must be 'error' or 'drop'")
    if not_given not in ("error", "mark"):
        raise ValueError("not_given must be 'error' or 'mark'")
    if not profiles:
        raise ValueError("at least one sensitivity profile is required")

    neutral = tuple(_as_profile(profile) for profile in profiles)
    expected_grid = neutral[0].grid_in("MeV")
    profile_energy_conversions = [
        f"sensitivity profile[{index}] energy grid converted from {profile.energy_unit} to MeV"
        for index, profile in enumerate(neutral)
        if profile.energy_unit != "MeV"
    ]
    for index, profile in enumerate(neutral[1:], 1):
        _require_grid_match(
            expected_grid,
            profile.energy_grid,
            profile.energy_unit,
            rtol=energy_rtol,
            source=f"sensitivity profile[{index}]",
        )

    report = AlignmentReport()
    report.assumptions.extend(profile_energy_conversions)
    if prepared_covariance is not None:
        if covariance is not None or legendre_covariance is not None:
            raise ValueError("pass covariance inputs or prepared_covariance, not both")
        _require_grid_match(
            expected_grid,
            prepared_covariance.energy_grid_mev,
            "MeV",
            rtol=energy_rtol,
            source="prepared covariance",
        )
        blocks = prepared_covariance.blocks
        report.assumptions.extend(prepared_covariance.assumptions)
    else:
        asked = {ParameterKey.from_sensitivity(r.zaid, r.mt) for profile in neutral for r in profile.reactions}
        asked |= {other for key in asked for other, _ in _alias_candidates(key)}
        prepared_covariance = _prepared(expected_grid, covariance, legendre_covariance, energy_rtol, asked)
        blocks = prepared_covariance.blocks
        report.assumptions.extend(prepared_covariance.assumptions)

    available = {row for row, col in blocks if row == col}
    resolved_maps: List[Dict[ParameterKey, ParameterKey]] = []
    missing_keys = set()
    source_maps: List[Dict[ParameterKey, object]] = []
    parts: Dict[Tuple[int, ParameterKey], SpectrumParts] = {}
    not_shared: Dict[ParameterKey, str] = {}
    for profile_index, profile in enumerate(neutral):
        reaction_map = {
            ParameterKey.from_sensitivity(reaction.zaid, reaction.mt): reaction
            for reaction in profile.reactions
        }
        source_maps.append(reaction_map)
        here = set()
        for key in prepared_covariance.spectra.keys() & reaction_map.keys():
            sensitivity, ranges = np.asarray(reaction_map[key].sensitivity, dtype=float), prepared_covariance.spectra[key]
            try:
                parts[profile_index, key] = found = ranges.parts(sensitivity, _neutrons(profile, key.zaid))
            except ValueError as error:
                not_shared[key] = f"{key.label}: {error}"
                continue
            here.add(key)
            report.assumptions.append(f"sensitivity profile[{profile_index}] {key.label} {ranges.note(sensitivity, _neutrons(profile, key.zaid), found)}")
        resolved: Dict[ParameterKey, ParameterKey] = {}
        target_owners: Dict[ParameterKey, Tuple[ParameterKey, Optional[str]]] = {}
        for source in sorted(reaction_map):
            target, reason = _resolve_key(source, available | here, alias_policy)
            if target is None:
                missing_keys.add(source)
                continue
            previous = target_owners.get(target)
            if previous is not None:
                previous_source = previous[0]
                # Prefer the source requiring the fewest semantic changes:
                # exact key, then same reaction with a ZAID alias, then an MT
                # alias.  This resolves the common DICE MT 101/102 duplicate
                # without summing it twice, including for bound ZAIDs.  Equal-
                # specificity collisions remain ambiguous and fail loudly.
                score = (source != target, source.mt != target.mt, source.zaid != target.zaid)
                previous_score = (
                    previous_source != target,
                    previous_source.mt != target.mt,
                    previous_source.zaid != target.zaid,
                )
                if score != previous_score:
                    if score < previous_score:
                        resolved.pop(previous_source)
                        excluded = previous_source
                        target_owners[target] = (source, reason)
                        resolved[source] = target
                    else:
                        excluded = source
                    report.policy_exclusions.setdefault(profile_index, []).append(excluded)
                    note = (
                        f"sensitivity profile[{profile_index}] closest source parameter "
                        "was preferred over a competing TSURFER alias"
                    )
                    if note not in report.assumptions:
                        report.assumptions.append(note)
                    continue
                raise AlignmentError(
                    f"alias collision in sensitivity profile[{profile_index}]: multiple "
                    f"source parameters map to {target.label}"
                )
            target_owners[target] = (source, reason)
            resolved[source] = target
        for source, target in resolved.items():
            reason = target_owners[target][1]
            if reason is not None:
                report.aliases.append(AliasMapping(profile_index, source, target, reason))
        resolved_maps.append(resolved)

    report.missing_covariance = sorted(missing_keys)
    remarks = {**prepared_covariance.remarks, **not_shared}
    lacking = [remarks[key] for key in sorted(missing_keys) if key in remarks]
    if missing_keys and missing == "error":
        labels = ", ".join(key.label for key in sorted(missing_keys))
        raise MissingCovarianceError(
            "No covariance data are available for: " + labels + ". "
            + "".join(f"{text}. " for text in lacking) +
            "To continue explicitly with the covered subset, repeat the call with "
            'missing="drop". The returned AlignmentReport will record the loss.',
            report,
        )
    report.dropped = sorted(missing_keys)
    report.assumptions.extend(lacking)

    spectra = {key: _spectrum_keys(key, ranges) for key, ranges in prepared_covariance.spectra.items()}
    selected_keys = sorted({key for resolved in resolved_maps for target in resolved.values() for key in spectra.get(target, [target])})
    if not selected_keys:
        raise AlignmentError("no sensitivity parameters remain after covariance alignment", report)

    n_profiles = len(neutral)
    n_groups = len(expected_grid) - 1
    n_parameters = len(selected_keys) * n_groups
    vectors = np.zeros((n_profiles, n_parameters))
    uncertainties = np.zeros_like(vectors)
    spans: Dict[int, Tuple[int, int]] = {}

    for key_index, key in enumerate(selected_keys):
        spans[key_index] = (key_index * n_groups, n_groups)
    for profile_index, (profile, reaction_map, resolved) in enumerate(
        zip(neutral, source_maps, resolved_maps)
    ):
        reverse = {target: source for source, target in resolved.items()}
        zeros = []
        for key_index, key in enumerate(selected_keys):
            start = key_index * n_groups
            source, share = reverse.get(key), 1.0
            if key.kind == "spectrum":
                source = reverse.get(ParameterKey("xs", key.zaid, key.mt))
                share = parts[profile_index, source].fractions[key.order - 1] if source else share
            if source is None:
                zeros.append(key)
                continue
            reaction = reaction_map[source]
            vectors[profile_index, start:start + n_groups] = share * np.asarray(reaction.sensitivity)
            if reaction.uncertainty is None:
                uncertainties[profile_index, start:start + n_groups] = np.nan
            else:
                uncertainties[profile_index, start:start + n_groups] = share * np.asarray(reaction.uncertainty)
        if zeros:
            report.zeros_inserted[profile_index] = zeros

        original_count = len(reaction_map)
        kept_sources = len(resolved)
        report.parameter_coverage.append(
            kept_sources / original_count if original_count else 1.0
        )
        total_abs = sum(float(np.sum(np.abs(r.sensitivity))) for r in reaction_map.values())
        kept_abs = sum(
            float(np.sum(np.abs(reaction_map[source].sensitivity))) for source in resolved
        )
        report.sensitivity_coverage.append(kept_abs / total_abs if total_abs else 1.0)

    full_covariance = np.zeros((n_parameters, n_parameters))
    partial = np.zeros(full_covariance.shape, dtype=bool)
    for row_index, row in enumerate(selected_keys):
        for col_index, col in enumerate(selected_keys):
            block = blocks.get((row, col))
            if block is None:
                if row_index <= col_index:
                    report.zero_covariance_blocks.append((row, col))
                continue
            if row_index < col_index and row.zaid != col.zaid:
                report.between_nuclides.append((row, col))
            r0 = row_index * n_groups
            c0 = col_index * n_groups
            full_covariance[r0:r0 + n_groups, c0:c0 + n_groups] = block
            partial[r0:r0 + n_groups, c0:c0 + n_groups] = prepared_covariance.partial.get((row, col), False)
            if row == col and row.kind == "spectrum":
                whole = ParameterKey("xs", row.zaid, row.mt)
                partial[r0:r0 + n_groups, c0:c0 + n_groups] |= any(p.outside > NEGLIGIBLE for (_, key), p in parts.items() if key == whole)
    incomplete = _settle_not_given(full_covariance, partial, vectors, uncertainties, selected_keys, n_groups, not_given == "error", report)
    if not np.allclose(full_covariance, full_covariance.T, rtol=1e-12, atol=1e-15):
        raise AlignmentError("assembled covariance matrix is not symmetric", report)
    full_covariance = 0.5 * (full_covariance + full_covariance.T)

    flat_index = tuple(
        ParameterIndex(
            key=key,
            group=group,
            energy_low=float(expected_grid[group]),
            energy_high=float(expected_grid[group + 1]),
        )
        for key in selected_keys
        for group in range(n_groups)
    )
    return AlignmentResult(
        sensitivity_vectors=vectors,
        sensitivity_uncertainties=uncertainties,
        covariance=full_covariance,
        index=flat_index,
        parameter_keys=tuple(selected_keys),
        reaction_spans=spans,
        profiles=neutral,
        report=report,
        not_given=incomplete,
        spectrum_parts=parts,
    )
