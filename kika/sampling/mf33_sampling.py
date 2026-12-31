"""
MF33-native-grid covariance assembly and per-PENDF MF3 factor application.

Sister module to ``kika.sampling.{ace_perturbation, endf_perturbation}``:
bundles the helpers ``pendf_perturbation.py`` orchestrates. Kept separate so
the ENDF-parsing / NC-LTY=0 resolution / MF3-rewrite logic is unit-testable
without dragging in NJOY or multiprocessing.

Public API
----------
- ``load_mf33_covariance``     — assemble unified covariance on an MF33-derived
                                 union grid (relative form), plus the PENDF MF3
                                 sections and the union grid itself.
- ``apply_factors_to_pendf_mf3`` — write a perturbed PENDF using piecewise-
                                   constant factor application.
- ``extract_mt_param_blocks``    — MT → slice into the flat factors vector.
"""
from __future__ import annotations

import dataclasses
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from kika._constants import MT_GROUPS
from kika._covariance_forms import local_sections
from kika.endf import read_endf
from kika.endf.parsers.parse_endf import parse_endf_file
from kika.endf.classes.mf import MF
from kika.endf.classes.mf3.mf3mt import MF3MT
from kika.endf.writers.endf_writer import ENDFWriter
from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.processing.multigroup import compute_rebin_operator, collapse_covariance
from kika.endf.classes.mf33.mf33 import MF33NeedsCrossSections, bin_average_xs as _bin_average_xs, cross_section_or_sum, lump_members, own_cross_section
from kika.algebra import interval_laws
from kika.cov.group_arithmetic import merged_ranges, not_known_to_be_zero, table_bin_average
from kika.processing.njoy_pendf_cache import (
    mf33_needs_pendf,
    pointwise_cross_sections,
    read_pendf_mf3_sections,
)


# Composite MT → set of partial MTs (per ENDF-6 Appendix B).
# Sourced from kika._constants.MT_GROUPS so the table stays in one place.
_COMPOSITE_PARTIALS: Dict[int, frozenset[int]] = {
    int(c): frozenset(int(p) for p in rng) for c, rng in MT_GROUPS
}


# ---------------------------------------------------------------------------
# Covariance assembly
# ---------------------------------------------------------------------------

def load_mf33_covariance(
    endf_path: str,
    pendf_path: Optional[str],
    mt_list: Sequence[int],
    *,
    energy_unit: str = "eV",
    logger=None,
    endf_obj=None,
    defects: Optional[Dict[int, str]] = None,
) -> Tuple[CrossSectionCovariance, Dict[int, MF3MT], List[float], List[int]]:
    """Build a CrossSectionCovariance on the MF33 native union grid.

    Steps:
      1. Parse MF33 from the ENDF tape.
      2. Read σ(E) from the PENDF. Without one, and if the covariance needs
         it (:func:`~kika.processing.mf33_needs_pendf`), it is
         ``kika.processing.pointwise_cross_sections`` of the tape.
      3. Call ``MF33MT.to_xs_covmat`` for each requested MT — yields per-block
         matrices on individual native grids, with each block flagged
         ``is_relative``.
      4. Build a union grid across all blocks for the requested MTs.
      5. Project every block to the union grid; convert any absolute block
         to relative using bin-averaged σ(E) from PENDF MF3.
      6. Pack into a fresh ``CrossSectionCovariance`` in shared-grid mode
         (``num_groups = len(union)-1``, ``energy_grid = union``).

    Returns
    -------
    cov : CrossSectionCovariance
        Unified covariance, all blocks relative, on the shared union grid;
        ``nan`` where the evaluation does not give the covariance of a reaction
        that has a cross section (:func:`hold_not_given`).
    mf3_sections : Dict[int, MF3MT]
        Pointwise σ(E) per MT; empty if there is no PENDF and none was needed.
    union_grid : List[float]
        The MF33 native union grid in ``energy_unit``.
    mts_present : List[int]
        Subset of ``mt_list`` that the matrix has (sorted).

    Notes
    -----
    ``defects`` is a dict to fill with the reactions that are left out because
    the evaluation lacks a cross section, and the reason (see
    :func:`build_mf33_covariance`).

    ``endf_obj`` is an already-parsed tape to read MF33 out of instead of
    parsing ``endf_path`` again. It changes nothing about the result and
    defaults to ``None``, i.e. today's behaviour. It exists because the joint
    MF33xMF34 builder needs both files off ONE parse: the Fe-56 deliverable is
    570 MB and costs ~6 minutes to read, and parsing it twice would also give
    the two halves of one covariance two independent chances to disagree about
    what file they came from.
    """
    if endf_obj is None:
        endf_obj = parse_endf_file(str(endf_path))
    mf33_file = endf_obj.get_file(33)
    if mf33_file is None or not getattr(mf33_file, "sections", None):
        raise RuntimeError(f"ENDF {endf_path} has no MF33 sections")

    mf3_sections: Dict[int, MF3MT] = {}
    if pendf_path is not None:
        mf3_sections = read_pendf_mf3_sections(pendf_path)
    elif mf33_needs_pendf(mf33_file, mt_list):
        endf_obj.source_path = getattr(endf_obj, "source_path", None) or str(endf_path)
        mf3_sections, source = pointwise_cross_sections(endf_obj, why=f"the MF33 covariance of {Path(endf_path).name}")
        if logger is not None:
            logger.info(f"[MF33] σ(E) from {source}")

    unified, union_grid, mts_present = build_mf33_covariance(
        mf33_file, mt_list, mf3_sections, energy_unit=energy_unit, logger=logger, defects=defects,
    )
    return unified, mf3_sections, union_grid, mts_present


def build_mf33_covariance(
    mf33_file,
    mt_list: Sequence[int],
    mf3_sections: Optional[Dict[int, MF3MT]] = None,
    *,
    energy_unit: str = "eV",
    logger=None,
    defects: Optional[Dict[int, str]] = None,
) -> Tuple[CrossSectionCovariance, List[float], List[int]]:
    """Steps 3-6 of :func:`load_mf33_covariance`, with the σ(E) of *mf3_sections*.

    An absolute block with no σ(E) is dropped. The other covariances that need one
    (:func:`~kika.processing.mf33_needs_pendf`) raise
    :class:`~kika.endf.classes.mf33.MF33NeedsCrossSections` without *mf3_sections*, which
    has to hold all the cross sections of the evaluation. A reaction that needs one and is not
    there is a defect of the evaluation: it is left out, with a warning and its reason in
    *defects*, and the others are given. The error is raised only if none is left.
    """
    mf3_sections = mf3_sections or {}
    sibling_sections = dict(mf33_file.sections)

    requested_mts = sorted({int(mt) for mt in mt_list})
    mts_present = [mt for mt in requested_mts if mt in mf33_file.sections]
    missing = sorted(set(requested_mts) - set(mts_present))
    if missing and logger is not None:
        logger.warning(
            f"[MF33] MTs {missing}: not in MF33; no perturbation applied for these."
        )
    if not mts_present:
        raise RuntimeError(f"None of MTs {requested_mts} are present in MF33")

    lumped = {mt: lump_members(sibling_sections, mt) for mt in mts_present}

    per_mt_covs: Dict[int, CrossSectionCovariance] = {}
    reasons: Dict[int, Exception] = {}
    for mt in mts_present:
        try:
            per_mt_covs[mt] = mf33_file.sections[mt].to_xs_covmat(
                energy_unit=energy_unit,
                sibling_sections=sibling_sections,
                mf3_sections=mf3_sections if mf3_sections else None,
            )
        except MF33NeedsCrossSections as why:
            if not mf3_sections:
                raise
            reasons[mt] = why
    reasons.update(_without_a_cross_section(per_mt_covs, mf3_sections, lumped))
    reasons = {mt: _defect(mt, why, mf3_sections, lumped.get(mt, ())) for mt, why in reasons.items()}
    mts_present = [mt for mt in mts_present if mt not in reasons]
    _say_defects(reasons, bool(mts_present), "MF33", logger)
    if defects is not None:
        defects.update(reasons)
    per_mt_covs = {mt: per_mt_covs[mt] for mt in mts_present}
    unified, union_grid = combine_mf33_covariances(
        per_mt_covs, mts_present, mf3_sections, energy_unit=energy_unit, logger=logger, lumped=lumped,
    )
    return unified, union_grid, mts_present


def _without_a_cross_section(per_mt_covs: Dict[int, CrossSectionCovariance], cross_sections, lumped) -> Dict[int, Exception]:
    """The reactions whose covariance is absolute, or ends before the matrix does, and that have no σ(E) among those given, and why."""
    if not cross_sections:
        return {}
    grid, out = _build_union_grid(per_mt_covs, list(per_mt_covs)), {}
    for mt, cov in per_mt_covs.items():
        for za_row, za_col, mt_col, own, relative in zip(cov.isotope_rows, cov.isotope_cols, cov.reaction_cols,
                                                         cov.energy_grids, cov.is_relative):
            if (za_row, mt) == (za_col, int(mt_col)) and own and (not relative or own[0] > grid[0] or own[-1] < grid[-1]):
                try:
                    own_cross_section(cross_sections, mt, lumped.get(mt, ()))
                except MF33NeedsCrossSections as why:
                    out[mt] = why
    return out


def _defect(mt: int, why: Exception, cross_sections, members) -> str:
    """What the evaluation lacks to give the covariance of *mt*."""
    if cross_section_or_sum(cross_sections, mt, members) is None:
        return "the evaluation gives the covariance and no cross section"
    return str(why).removeprefix(f"MT{mt}").lstrip(": ").removeprefix("is ")


def left_out_by_a_defect(defects: Dict[int, str]) -> List[str]:
    """The *defects* of :func:`build_mf33_covariance` as sentences for a user, one per reason."""
    return [f"{text}: {'they are' if ',' in text.split(':')[0] else 'it is'} left out, and the other reactions are not affected."
            for text in _defects_by_reason(defects)]


def _defects_by_reason(defects: Dict[int, str]) -> List[str]:
    by_reason: Dict[str, List[int]] = {}
    for mt in sorted(defects):
        by_reason.setdefault(defects[mt], []).append(mt)
    return [f"{', '.join(f'MT{mt}' for mt in mts)}: {why}. This is a defect of the evaluation" for why, mts in by_reason.items()]


def _say_defects(defects: Dict[int, str], others: bool, where: str, logger) -> None:
    """Warn of the reactions left out, or raise if there are no *others*."""
    if defects and not others:
        raise MF33NeedsCrossSections(". ".join(_defects_by_reason(defects)) + ".")
    for text in left_out_by_a_defect(defects):
        (logger or logging.getLogger(__name__)).warning(f"[{where}] {text}")


def combine_mf33_covariances(
    per_mt_covs: Dict[int, CrossSectionCovariance],
    mts_present: Sequence[int],
    mf3_sections: Optional[Dict[int, object]] = None,
    *,
    energy_unit: str = "eV",
    logger=None,
    lumped: Optional[Dict[int, Sequence[int]]] = None,
) -> Tuple[CrossSectionCovariance, List[float]]:
    """Steps 4-6 of :func:`load_mf33_covariance`: per-MT blocks → one relative covariance on their union grid.

    *per_mt_covs* maps each row MT to its blocks on their own grids, from a tape
    (``MF33MT.to_xs_covmat``) or from a covariance suite
    (:func:`per_mt_covariances_from_suite`). An absolute block whose row or column
    σ(E) is not in *mf3_sections* is dropped with a warning.

    At the energies of the union grid that the covariance of a reaction with
    itself does not reach, its row and column are zero where its cross section
    is zero and ``nan`` where it is not, or where the evaluation does not give it. That of a lumped reaction (MT 851-870) is
    the sum of its members, *lumped*. Without a σ(E) in *mf3_sections* to tell, it raises
    :class:`~kika.endf.classes.mf33.MF33NeedsCrossSections`.
    """
    mf3_sections = mf3_sections or {}
    union_grid = _build_union_grid(per_mt_covs, mts_present)
    if len(union_grid) < 2:
        raise RuntimeError(
            f"MF33 union grid has fewer than 2 boundaries; cannot build covariance"
        )

    # Bin-averaged σ(E) per MT on the union grid (for absolute→relative).
    bin_xs: Dict[int, np.ndarray] = {}
    if mf3_sections:
        for mt in mts_present:
            if mt in mf3_sections:
                bin_xs[mt] = table_bin_average(mf3_sections[mt], union_grid)

    unified = CrossSectionCovariance(
        num_groups=len(union_grid) - 1,
        energy_grid=list(union_grid),
        energy_unit=energy_unit,
    )
    missing = {}

    for mt_row in mts_present:
        cov_src = per_mt_covs[mt_row]
        for i in range(len(cov_src.matrices)):
            mt_col = int(cov_src.reaction_cols[i])
            if mt_col not in mts_present:
                continue
            iso_row = int(cov_src.isotope_rows[i])
            iso_col = int(cov_src.isotope_cols[i])
            native_grid = (
                cov_src.energy_grids[i]
                if i < len(cov_src.energy_grids) and cov_src.energy_grids[i]
                else None
            )
            if native_grid is None or len(native_grid) < 2:
                continue
            mat = np.asarray(cov_src.matrices[i], dtype=float)
            is_rel = (
                bool(cov_src.is_relative[i])
                if i < len(cov_src.is_relative)
                else False
            )

            mat_proj = _project_matrix(mat, list(native_grid), union_grid)
            if not is_rel:
                if mt_row not in bin_xs or mt_col not in bin_xs:
                    if logger is not None:
                        logger.warning(
                            f"[MF33] Cannot convert absolute block "
                            f"({mt_row}↔{mt_col}) to relative — PENDF MF3 missing; "
                            f"skipping block."
                        )
                    continue
                mat_proj = _absolute_to_relative(
                    mat_proj, bin_xs[mt_row], bin_xs[mt_col]
                )
            if (iso_row, mt_row) == (iso_col, mt_col):
                beyond = _beyond_its_record(mt_row, native_grid, union_grid, mf3_sections, logger, (lumped or {}).get(mt_row, ()))
                missing[iso_row, mt_row] = beyond | np.isnan(np.diag(mat_proj))

            unified.add_matrix(
                iso_row, mt_row, iso_col, mt_col,
                mat_proj,
                energy_grid=list(union_grid),
                is_relative=True,
            )

    for i, matrix in enumerate(unified.matrices):
        matrix[missing.get((unified.isotope_rows[i], unified.reaction_rows[i]), slice(0))] = np.nan
        matrix[:, missing.get((unified.isotope_cols[i], unified.reaction_cols[i]), slice(0))] = np.nan
    return unified, list(union_grid)


#: Why a row MT was left out: its blocks need σ(E) and none was given.
NEEDS_CROSS_SECTIONS = "needs_cross_sections"
#: Why a row MT was left out: the evaluation lacks a cross section that its blocks need, a defect of the evaluation.
NO_CROSS_SECTION = "no_cross_section"
#: Why a row MT was left out: none of its blocks resolves to a matrix.
NO_MATRIX = "no_matrix"


@dataclasses.dataclass
class Declined:
    """One row MT :func:`per_mt_covariances_from_suite` left out: a code and the sentence behind it."""

    code: str
    message: str


@dataclasses.dataclass
class SuiteBlocks:
    """What :func:`per_mt_covariances_from_suite` built, and what it could not."""

    per_mt: Dict[int, CrossSectionCovariance]
    declined: Dict[int, Declined]
    #: Blocks with another material, not part of one evaluation's covariance.
    other_material: List[str]


def per_mt_covariances_from_suite(
    suite,
    mf: int = 33,
    cross_sections: Optional[Dict[int, object]] = None,
    *,
    energy_unit: str = "eV",
    logger=None,
) -> SuiteBlocks:
    """A covariance suite's MF33 (or MF31) sections → per-row-MT blocks, as ``MF33MT.to_xs_covmat`` gives them.

    Works on the model, so a suite read from ENDF and one read from GNDS give the
    same blocks: each section's form is collapsed by
    :func:`kika.cov.group_arithmetic.collapse_form` (a ``mixed`` of matrices and
    short-range variances summed on its union grid). *cross_sections* maps MT to
    σ(E), anything :func:`~kika.cov.group_arithmetic.table_bin_average` reads; it
    is read only for a block that mixes absolute and relative components, and a
    summation MT it lacks is summed from its partials as on the tape path. A row
    MT whose blocks need σ(E) (:func:`suite_needs_cross_sections`) when none is
    given or the evaluation lacks one of them, or that resolve to no matrix, is
    left out whole and named in ``declined``. *suite* is a covariance suite or the whole ``ReactionSuite``,
    the only one of the two that says which reactions a lumped one (MT 851-870)
    holds: a sum that names a lumped one with no σ(E) of its own needs it.
    """
    from kika.cov.group_arithmetic import MixedKindsNeedCrossSections
    from kika.sampling.model_blocks import _endf_mfmt, covariance_za

    members = _lump_members(suite)
    suite = getattr(suite, "covarianceSuite", suite)
    rows: Dict[int, Dict[int, object]] = {}
    other_material: List[str] = []
    for section in getattr(suite, "covarianceSections", suite):
        mfmt = _endf_mfmt(section.rowData)
        if mfmt is None or mfmt[0] != mf:
            continue
        if getattr(section.columnData, "otherEvaluation", None) is not None:
            other_material.append(str(getattr(section, "label", "?")))
            continue
        col = _endf_mfmt(section.columnData) if section.columnData is not None else None
        mt1 = col[1] if col is not None else mfmt[1]
        if mt1 in rows.setdefault(mfmt[1], {}):
            raise ValueError(f"MF{mf}: two covariance sections for the block MT{mfmt[1]}→MT{mt1}")
        rows[mfmt[1]][mt1] = section

    resolver = _SuiteBlocks(rows, cross_sections, logger, members)
    per_mt: Dict[int, CrossSectionCovariance] = {}
    declined: Dict[int, str] = {}
    for mt in sorted(rows):
        if not cross_sections and _blocks_need_cross_sections(rows[mt].values()):
            declined[mt] = Declined(NEEDS_CROSS_SECTIONS,
                                    f"MF{mf} MT{mt} states a sum or an absolute component, "
                                    f"which needs σ(E) of its reactions")
            continue
        cov = CrossSectionCovariance(energy_unit=energy_unit)
        try:
            for mt1, section in rows[mt].items():
                try:
                    block = resolver.block(mt, mt1)
                except MixedKindsNeedCrossSections as why:
                    if not cross_sections or mt1 == mt:
                        raise
                    (logger or logging.getLogger(__name__)).warning(f"[MF{mf}] MT{mt}: its covariance with MT{mt1} is left out. {why}")
                    continue
                if block is None:
                    continue
                matrix, grid, is_relative = block
                za = covariance_za(suite, section)
                cov.add_matrix(za, mt, za, mt1, matrix, energy_grid=grid,
                               is_relative=bool(is_relative))
        except MixedKindsNeedCrossSections as why:
            declined[mt] = (Declined(NO_CROSS_SECTION, _defect(mt, why, cross_sections, members.get(mt, ()))) if cross_sections
                            else Declined(NEEDS_CROSS_SECTIONS, str(why)))
            continue
        if cov.matrices:
            per_mt[mt] = cov
        else:
            declined[mt] = Declined(NO_MATRIX, f"MF{mf} MT{mt}: no block resolves to a matrix")
    return SuiteBlocks(per_mt=per_mt, declined=declined, other_material=other_material)


def _component_needs_cross_sections(component) -> bool:
    if getattr(component, "summands", None) is not None:
        return True
    if hasattr(component, "dependenceOnProcessedGroupWidth"):
        return True
    return getattr(component, "isRelative", True) is False


def _blocks_need_cross_sections(sections) -> bool:
    for section in sections:
        form = section.form
        components = getattr(form, "components", None)
        if any(_component_needs_cross_sections(c)
               for c in (components if components is not None else [form])):
            return True
    return False


def suite_needs_cross_sections(suite, mt_list: Optional[Sequence[int]] = None, mf: int = 33) -> bool:
    """Whether the MF33 (or MF31) blocks of *mt_list* (default: all) need σ(E) to be assembled.

    The model's form of :func:`~kika.processing.mf33_needs_pendf`: a stated sum (ENDF NC LTY=0), an
    absolute matrix (LB=0), a short-range variance (LB=8/9), or a reaction whose
    own covariance does not reach all the energies of the matrix.
    """
    from kika.sampling.model_blocks import _endf_mfmt

    suite = getattr(suite, "covarianceSuite", suite)
    wanted = None if mt_list is None else {int(mt) for mt in mt_list}
    sections = [s for s in getattr(suite, "covarianceSections", suite)
                if (m := _endf_mfmt(s.rowData)) is not None and m[0] == mf
                and (wanted is None or m[1] in wanted)
                and getattr(s.columnData, "otherEvaluation", None) is None]
    if _blocks_need_cross_sections(sections):
        return True
    reactions = {_endf_mfmt(s.rowData)[1] for s in sections}
    own, every = [], []
    for section in sections:
        row = _endf_mfmt(section.rowData)[1]
        column = _endf_mfmt(section.columnData)[1] if section.columnData is not None else row
        if column not in reactions:
            continue
        parts = getattr(section.form, "components", None)
        parts = [section.form] if parts is None else parts
        rows = [(p.rowGrid[0], p.rowGrid[-1]) for p in parts]
        every += rows + [(p.columnGrid[0], p.columnGrid[-1]) for p in parts if p.columnGrid is not None]
        if column == row:
            own.append(merged_ranges(rows))
    if not every:
        return False
    whole = float(min(low for low, _ in every)), float(max(high for _, high in every))
    return any(ranges != [whole] for ranges in own)


class _SuiteBlocks:
    """The blocks of a suite's rows the way ``MF33MT.to_xs_covmat`` builds them from a tape."""

    def __init__(self, rows, cross_sections, logger, members):
        self.rows, self.xs, self.logger, self.members = rows, cross_sections, logger, members
        self._stated, self._checked = None, {}

    def _explicit(self, mt, mt1, components):
        from types import SimpleNamespace

        from kika.cov.group_arithmetic import collapse_form

        return collapse_form(
            SimpleNamespace(components=components),
            xs_row=cross_section_or_sum(self.xs, mt, self.members.get(mt, ())),
            xs_col=cross_section_or_sum(self.xs, mt1, self.members.get(mt1, ())),
            label=f"MT{mt}→MT{mt1}", logger=self.logger,
            own_xs=(lambda: own_cross_section(self.xs, mt, self.members.get(mt, ()))) if mt == mt1 else None,
        )

    def _derived(self, mt, mt1):
        from kika.endf.derived_blocks import derived_block
        from kika.endf.interval_statements import statements_of_covariances

        if self._stated is None:
            self._stated = statements_of_covariances([s for row in self.rows.values() for s in row.values()])
            self._stated.members.update(self.members)
        return derived_block(self._stated, self.xs, mt, mt1, self.logger, self._checked)

    def block(self, mt, mt1):
        """One ``(matrix, grid, is_relative)`` block, or ``None`` when it resolves to nothing."""
        form = self.rows[mt][mt1].form
        components = getattr(form, "components", None)
        components = [form] if components is None else list(components)
        if any(getattr(c, "summands", None) is not None for c in components):
            return self._derived(mt, mt1)
        return self._explicit(mt, mt1, components)


def _lump_members(suite) -> Dict[int, List[int]]:
    if not hasattr(suite, "covarianceSuite"):
        return {}
    from kika.endf.interval_statements import statements_of_suite

    return dict(statements_of_suite(suite).members)


def build_mf33_covariance_from_suite(
    suite,
    mt_list: Optional[Sequence[int]] = None,
    cross_sections: Optional[Dict[int, object]] = None,
    *,
    mf: int = 33,
    energy_unit: str = "eV",
    logger=None,
) -> Tuple[CrossSectionCovariance, List[float], List[int], SuiteBlocks]:
    """:func:`build_mf33_covariance` from a covariance suite in the model, whatever format filled it.

    Returns the unified relative covariance, its union grid, the MTs in it and
    the :class:`SuiteBlocks` it was built from (``declined`` says which requested
    MTs were left out and why). *mt_list* None takes every MT that has blocks.
    """
    blocks = per_mt_covariances_from_suite(suite, mf, cross_sections,
                                           energy_unit=energy_unit, logger=logger)
    requested = (sorted({*blocks.per_mt, *blocks.declined}) if mt_list is None
                 else sorted({int(mt) for mt in mt_list}))
    present = [mt for mt in requested if mt in blocks.per_mt]
    lumped = _lump_members(suite)
    for mt, why in _without_a_cross_section({mt: blocks.per_mt[mt] for mt in present}, cross_sections, lumped).items():
        blocks.declined[mt] = Declined(NO_CROSS_SECTION, _defect(mt, why, cross_sections, lumped.get(mt, ())))
        present.remove(mt)
    _say_defects({mt: blocks.declined[mt].message for mt in requested
                  if mt in blocks.declined and blocks.declined[mt].code == NO_CROSS_SECTION}, bool(present), f"MF{mf}", logger)
    if not present:
        raise RuntimeError(f"None of MTs {requested} have MF{mf} blocks in the suite")
    unified, grid = combine_mf33_covariances(
        {mt: blocks.per_mt[mt] for mt in present}, present, cross_sections,
        energy_unit=energy_unit, logger=logger, lumped=lumped,
    )
    return unified, grid, present, blocks


# ---------------------------------------------------------------------------
# The model-side source
# ---------------------------------------------------------------------------

def relativiseAbsoluteSections(suite, binCentral, unionGrid, *, mf: int = 33,
                               logger=None):
    """Restate every absolute MF33/MF31 section of *suite* as a relative one.

    **Why this is not part of the assembly.** ``cross_section_covariance_blocks``
    lifts each section onto the union grid and puts it in its place; what it
    does not do — and should not — is divide by a central value, because the
    central value is not in the covariance file. MF3 lives on the PENDF and the
    nu-bar on MF1, so the conversion needs an input the covariance suite does
    not have and can only be done here, by the caller that read both.

    **The order matters and is the carrier's.** ``load_mf33_covariance``
    projects the block onto the union grid *first* and divides *afterwards*, by
    a σ̄ binned on that same union. Dividing on the native grid and projecting
    the result is a different matrix — projection is a sum over sub-bins and
    division is not linear in the divisor — so this function lifts first too,
    through ``model_blocks._lift_matrix``, which is bit-identical to
    ``_project_matrix`` on the grids these files use (asserted in
    ``test_the_model_source_reproduces_the_carrier.py``).

    ``binCentral`` maps MT → the bin-averaged central values on *unionGrid*, as
    :func:`_bin_average_xs` produces them. A section whose row or column MT has
    no central value **is dropped, with a warning**, which is what
    ``load_mf33_covariance`` does with the same case: a relative covariance is
    undefined where there is no cross section to be relative to.

    Returns a new list of sections; *suite* is not modified.
    """
    from kika.sampling.model_blocks import (_endf_mt, _is_endf_mf, _lift_matrix,
                                            _stated_matrix)

    union = np.asarray(unionGrid, dtype=float)
    kept = []
    for section in local_sections(suite):
        rowData = section.rowData
        if not _is_endf_mf(rowData, mf):
            kept.append(section)
            continue
        colData = section.columnData if section.columnData is not None else rowData
        form = _stated_matrix(
            getattr(section, "form", None),
            f"MF{mf} covariance section {getattr(section, 'label', '?')!r}",
        )
        if form is None or form.isRelative:
            kept.append(section)
            continue

        mtRow, mtCol = _endf_mt(rowData), _endf_mt(colData)
        if mtRow not in binCentral or mtCol not in binCentral:
            if logger is not None:
                logger.warning(
                    f"[MF{mf}] Cannot convert absolute block ({mtRow}<->{mtCol}) "
                    f"to relative -- no central values; skipping block."
                )
            continue

        kept.append(_relativisedSection(section, form, union, union,
                                        binCentral[mtRow], binCentral[mtCol]))
    return kept


def _relativisedSection(section, form, rowUnion, colUnion, rowCentral, colCentral):
    """*section*, stated absolute, restated relative on ``rowUnion x colUnion``.

    The block is lifted onto the grids it will be assembled on first, and only
    then divided by the central values binned on those same grids:
    ``C_rel[i, j] = C_abs[i, j] / (σ̄_row[i] σ̄_col[j])``, a row or column whose
    σ̄ is below the inert floor of :func:`_absolute_to_relative` set to zero.
    """
    from kika.sampling.model_blocks import _lift_matrix

    rowUnion = np.asarray(rowUnion, dtype=float)
    colUnion = np.asarray(colUnion, dtype=float)
    rowGrid = np.asarray(form.rowGrid, dtype=float)
    colGrid = (rowGrid if form.columnGrid is None
               else np.asarray(form.columnGrid, dtype=float))
    lifted = (_lift_matrix(rowGrid, rowUnion)
              @ np.asarray(form.matrix, dtype=float)
              @ _lift_matrix(colGrid, colUnion).T)
    relative = _absolute_to_relative(lifted, rowCentral, colCentral)
    return dataclasses.replace(
        section,
        form=dataclasses.replace(form, matrix=relative, isRelative=True,
                                 rowGrid=rowUnion.copy(), columnGrid=colUnion.copy()),
    )


def binAveragedCentral(section, grid) -> np.ndarray:
    """The central value of *section* averaged over each bin of *grid*.

    The same average the carrier divides by (:func:`_bin_average_xs`), exact
    under the table's own interpolation laws. *section* is an
    MF3-like table (``energies`` and ``cross_sections`` or ``values``, and
    ``energy_interpolation`` when it states laws, read lin-lin otherwise).
    """
    energies = np.asarray(section.energies, dtype=float)
    values = getattr(section, "cross_sections", None)
    if values is None:
        values = section.values
    return _bin_average_xs(
        energies, np.asarray(values, dtype=float), list(grid),
        interval_laws(energies.size, list(getattr(section, "energy_interpolation", ()))),
    )


def relativiseOnAssemblyGrids(suite, central, gridOf, *, mfs=(31, 33), mts=None):
    """Restate every absolute MF31/MF33 section of *suite* as relative.

    The model route's form of :func:`relativiseAbsoluteSections`, for a request
    whose blocks may be laid out per component: each side of a section is
    lifted onto the grid its own component is assembled on, ``gridOf(za, mf,
    mt)``, and divided by its own central value binned there. Under the
    ``global`` layout both grids are the one union and the matrix is the one
    :func:`relativiseAbsoluteSections` gives.

    *central* maps ``mf -> {mt: section}`` (:func:`binAveragedCentral` reads
    them). *mts* maps ``mf`` to the MTs the request covers (``None`` for all of
    that file); a section with a side outside it is left as it is, because the
    request does not draw it.

    Returns ``(sections, converted, unresolved, inertBins)``: the new section
    list (*suite* is not modified); ``"MF33 MT2 x MT2"`` labels of the sections
    converted; the labels of absolute sections whose MT has no central value,
    left out of the list; and, per converted label, the number of bins where
    the block states variance and σ̄ is below the inert floor, so the relative
    covariance there is zero.
    """
    from kika._covariance_forms import require_single_matrix
    from kika.sampling.model_blocks import _endf_mt, _is_endf_mf, _stated_matrix, covariance_za

    out, converted, unresolved, inertBins = [], [], [], {}
    for section in local_sections(suite):
        mf = next((m for m in mfs if _is_endf_mf(section.rowData, m)), None)
        if mf is None:
            out.append(section)
            continue
        colData = section.columnData if section.columnData is not None else section.rowData
        mtRow, mtCol = _endf_mt(section.rowData), _endf_mt(colData)
        wanted = None if mts is None else mts.get(mf)
        if wanted is not None and not (mtRow in wanted and mtCol in wanted):
            out.append(section)
            continue
        form = _stated_matrix(
            getattr(section, "form", None),
            f"MF{mf} covariance section {getattr(section, 'label', '?')!r}",
        )
        if form is None or form.isRelative:
            out.append(section)
            continue
        label = f"MF{mf} MT{mtRow} x MT{mtCol}"
        table = central.get(mf, {})
        if table.get(mtRow) is None or table.get(mtCol) is None:
            unresolved.append(label)
            continue
        za = covariance_za(suite, section)
        rowUnion, colUnion = gridOf(za, mf, mtRow), gridOf(za, mf, mtCol)
        rowCentral = binAveragedCentral(table[mtRow], rowUnion)
        colCentral = binAveragedCentral(table[mtCol], colUnion)
        result = _relativisedSection(section, form, rowUnion, colUnion,
                                     rowCentral, colCentral)
        converted.append(label)
        lifted = np.asarray(require_single_matrix(result.form, "").matrix)
        stated = (_lift_matrix_diag(form, rowUnion) if mtRow == mtCol else None)
        if stated is not None:
            dead = (stated != 0.0) & (np.diag(lifted) == 0.0)
            if dead.any():
                inertBins[label] = int(dead.sum())
        out.append(result)
    return out, converted, unresolved, inertBins


def _lift_matrix_diag(form, union) -> np.ndarray:
    """The diagonal of an absolute self block lifted onto *union*."""
    from kika.sampling.model_blocks import _lift_matrix

    grid = np.asarray(form.rowGrid, dtype=float)
    lift = _lift_matrix(grid, np.asarray(union, dtype=float))
    return np.einsum("ij,jk,ik->i", lift, np.asarray(form.matrix, dtype=float), lift)


def needsCollapse(form) -> bool:
    """Whether a section's form states more than one matrix (a ``mixed``, or a short-range variance)."""
    if hasattr(form, "dependenceOnProcessedGroupWidth"):
        return True
    components = getattr(form, "components", None)
    if components is None:
        return False
    explicit = [c for c in components if getattr(c, "summands", None) is None]
    return len(explicit) > 1 or any(hasattr(c, "dependenceOnProcessedGroupWidth") for c in explicit)


def collapseComponentForms(suite, central=None, *, mfs=(31, 33)):
    """*suite*'s MF31/MF33 sections with each multi-component form summed into one matrix on its own grid.

    The samplers take one matrix per section. A block the model keeps as its
    components (an LB=8/9 term, or absolute beside relative) is summed here the
    way ``MF33MT.to_xs_covmat`` sums its records, on the block's own grid, so
    the draw is the one the tape path gives; a ``sum`` beside them is kept.
    *central* maps ``mf -> {mt: σ(E)}`` and is read only where absolute and
    relative parts meet. Returns ``(sections, unresolved)``: the new section
    list and the labels of sections that needed σ(E) and had none (left out).
    """
    import dataclasses
    from types import SimpleNamespace

    from kika._covariance_forms import local_sections
    from kika.cov.group_arithmetic import MixedKindsNeedCrossSections, collapse_form
    from kika.endf.classes.mf33.mf33 import cross_section_or_sum
    from kika.nuclear_data.model import CovarianceMatrix, Mixed
    from kika.sampling.model_blocks import _endf_mt, _is_endf_mf

    out, unresolved = [], []
    for section in getattr(suite, "covarianceSections", suite):
        form = getattr(section, "form", None)
        mf = next((m for m in mfs if _is_endf_mf(section.rowData, m)), None)
        if mf is None or form is None or not needsCollapse(form):
            out.append(section)
            continue
        components = getattr(form, "components", None)
        components = list(components) if components is not None else [form]
        explicit = [c for c in components if getattr(c, "summands", None) is None]
        sums = [c for c in components if getattr(c, "summands", None) is not None]
        colData = section.columnData if section.columnData is not None else section.rowData
        xs = (central or {}).get(mf) or None
        try:
            matrix, grid, relative = collapse_form(
                SimpleNamespace(components=explicit),
                xs_row=cross_section_or_sum(xs, _endf_mt(section.rowData)) if xs else None,
                xs_col=cross_section_or_sum(xs, _endf_mt(colData)) if xs else None,
                label=str(getattr(section, "label", "?")))
        except MixedKindsNeedCrossSections:
            unresolved.append(str(getattr(section, "label", "?")))
            continue
        grid = np.asarray(grid, dtype=float)
        collapsed = CovarianceMatrix(matrix=np.asarray(matrix, dtype=float), rowGrid=grid,
                                     columnGrid=grid, isRelative=bool(relative))
        out.append(dataclasses.replace(
            section, form=collapsed if not sums else Mixed(components=[collapsed] + sums, label="eval")))
    return out, unresolved


def loadCrossSectionBlocks(endfObj, mtList, centralSections, *, mf: int = 33,
                           isotope=None, union: str = "global", logger=None):
    """The MF33 (or MF31) joint covariance, assembled **from the model**.

    The model-side replacement for :func:`load_mf33_covariance` and
    :func:`kika.sampling.mf31_sampling.build_mf31_covariance` as a *source*: it
    returns the same joint matrix in the same layout, as the ``(key, matrix)``
    blocks and the index that :func:`kika.sampling.multigroup_draw.draw_relative_factors`
    takes, without a :class:`~kika.cov.cross_section_covariance.CrossSectionCovariance`
    ever being built.

    ``union="global"`` is the shipped layout and the default, so this moves no
    number — it was measured
    bit-identical on the full Fe-56 tape, 5110 x 5110. ``"per-component"`` is
    the improvement and keeps its own before/after.

    ``centralSections`` maps MT → a section carrying ``energies`` and
    ``cross_sections``: PENDF MF3 for MF33, MF1 nu-bar for MF31. It is used for
    two things and only two — the absolute→relative conversion above, and
    nothing else — so passing ``{}`` is legitimate for a file whose sections are
    all relative, and produces a warning for one whose sections are not.

    Returns ``(blocks, index, unionGrid, mtsPresent)``.
    """
    from kika.endf.model_adapter import decodeCovarianceSuite
    from kika.sampling.model_blocks import (_cross_section_entries,
                                            _union_grids,
                                            cross_section_covariance_blocks,
                                            cross_section_covariance_index,
                                            expand_declared_sums)

    mfFile = endfObj.get_file(mf)
    if mfFile is None or not getattr(mfFile, "sections", None):
        raise RuntimeError(f"this ENDF object has no MF{mf} sections")

    if mtList is None:
        requested = sorted(int(mt) for mt in mfFile.sections)
    else:
        requested = sorted({int(mt) for mt in mtList})
    mtsPresent = [mt for mt in requested if mt in mfFile.sections]
    missing = sorted(set(requested) - set(mtsPresent))
    if missing and logger is not None:
        logger.warning(
            f"[MF{mf}] MTs {missing}: not in MF{mf}; no perturbation applied "
            f"for these."
        )
    if not mtsPresent:
        raise RuntimeError(f"None of MTs {requested} are present in MF{mf}")

    if mf == 33 and centralSections and getattr(endfObj, "pendf", None) is None:
        # `centralSections` is the PENDF MF3 here, so it is also the σ(E) a
        # mixed absolute+relative block divides by: hand it over instead of
        # letting the decode run RECONR a second time.
        endfObj.pendf = centralSections
    suite, report = decodeCovarianceSuite(endfObj)
    if logger is not None and not report.isClean:
        logger.info(f"[MF{mf}] covariance decode: {report.summary()}")
    suite, unresolvedForms = collapseComponentForms(
        suite, {mf: dict(centralSections or {})}, mfs=(mf,))
    if unresolvedForms and logger is not None:
        logger.warning(f"[MF{mf}] {unresolvedForms}: absolute beside relative and no "
                       f"central values to divide by; left out.")

    # The union grid, before any conversion: the conversion has to divide by a
    # central value binned on the grid the blocks will end up on, so the grid
    # is settled first. Taken from the entries rather than rebuilt, so it is
    # `assemble_joint`'s own and not a second implementation of it.
    wanted, sums = expand_declared_sums(suite, mf, mtsPresent)
    if sums and logger is not None:
        logger.info(f"[MF{mf}] {sums}: the file states these only as sums; their summands "
                    f"are drawn and the sums re-derived from them.")
    entries = _cross_section_entries(suite, mf=mf, mt=wanted)
    if not entries:
        raise RuntimeError(
            f"MF{mf} decoded to no covariance entries for MTs {mtsPresent}; the "
            f"sections are present on the tape but did not reach the model"
        )
    unions = _union_grids(entries, union=union)

    absolute = _absoluteSections(suite, mf)
    if absolute and union != "global":
        # Under `per-component` each key has its own bins, so there is no single
        # grid to state a converted block on -- and stating it on one key's grid
        # while the assembly expects another is wrong everywhere and visible
        # nowhere. The improvement has to decide what a converted absolute block
        # means before it can be taken, so this refuses rather than guesses.
        raise NotImplementedError(
            f"MF{mf} has {len(absolute)} absolute block(s) {absolute} and "
            f"union={union!r}: the absolute-to-relative conversion divides by a "
            f"central value binned on the grid the block ends up on, and "
            f"per-component gives each component a different one. Use "
            f"union='global' (the shipped layout), or decide what a converted "
            f"block means per component first"
        )

    # One grid in `global` mode by construction -- every key gets the same
    # union -- which is what makes a single `binCentral` well defined.
    unionGrid = [float(e) for e in unions[sorted(unions)[0]]]

    binCentral = {}
    for mt in wanted:
        section = (centralSections or {}).get(mt)
        if section is not None:
            energies = np.asarray(section.energies, dtype=float)
            binCentral[mt] = _bin_average_xs(
                energies, np.asarray(section.cross_sections, dtype=float), unionGrid,
                interval_laws(energies.size, list(getattr(section, 'energy_interpolation', ()))),
            )

    sections = relativiseAbsoluteSections(
        suite, binCentral, unionGrid, mf=mf, logger=logger)

    # Both derived from the same converted sections, and through the shipped
    # entry points rather than a second implementation of them: an index built
    # on one bin structure describing a block built on another is wrong
    # everywhere without being wrong anywhere visible.
    blocks = cross_section_covariance_blocks(
        sections, isotope=isotope, mt=wanted, union=union, mf=mf)
    if not blocks:
        raise RuntimeError(
            f"MF{mf}: every block was dropped by the absolute-to-relative "
            f"conversion, so there is nothing to sample"
        )
    index = cross_section_covariance_index(
        sections, isotope=isotope, mt=wanted, union=union, mf=mf)
    return blocks, index, unionGrid, sorted(set(mtsPresent) | set(wanted))


def _absoluteSections(suite, mf: int):
    """The ``(row MT, column MT)`` of every MF33/MF31 section stated absolute."""
    from kika.sampling.model_blocks import _endf_mt, _is_endf_mf, _stated_matrix

    found = []
    for section in local_sections(suite):
        if not _is_endf_mf(section.rowData, mf):
            continue
        try:
            form = _stated_matrix(getattr(section, "form", None), "")
        except Exception:
            continue
        if form is not None and not form.isRelative:
            col = (section.columnData if section.columnData is not None
                   else section.rowData)
            found.append((_endf_mt(section.rowData), _endf_mt(col)))
    return found


def load_mf33_blocks(
    endf_path: str,
    pendf_path: Optional[str],
    mt_list: Sequence[int],
    *,
    energy_unit: str = "eV",
    isotope=None,
    union: str = "global",
    logger=None,
):
    """:func:`load_mf33_covariance`'s signature, the model as its source.

    Reads the tape once, reads the PENDF for its MF3 -- which the caller needs
    anyway to apply the factors, and which is also what the absolute-to-relative
    conversion divides by -- and returns
    ``(blocks, index, mf3_sections, unionGrid, mtsPresent)``.

    ``energy_unit`` is accepted and must be ``'eV'``: the model states its grids
    in eV and does not carry a second unit to convert from, where
    ``MF33MT.to_xs_covmat`` does. Anything else is refused rather than ignored.
    """
    if energy_unit != "eV":
        raise ValueError(
            f"the model source states energy in eV; energy_unit={energy_unit!r} "
            f"would have to be converted and nothing here knows to"
        )

    endf_obj = parse_endf_file(str(endf_path))
    # What `decodeCovarianceSuite` reaches for when a block mixes absolute and
    # relative components: the PENDF already in hand, else the tape to run
    # NJOY on. Without these a mixed block would start a second RECONR.
    endf_obj.source_path = str(endf_path)
    mf3_sections: Dict[int, MF3MT] = {}
    if pendf_path is not None:
        mf3_sections = read_pendf_mf3_sections(pendf_path)
        endf_obj.pendf = mf3_sections

    blocks, index, unionGrid, mtsPresent = loadCrossSectionBlocks(
        endf_obj, mt_list, mf3_sections, mf=33, isotope=isotope,
        union=union, logger=logger,
    )
    return blocks, index, mf3_sections, unionGrid, mtsPresent


def extractParamBlocks(index) -> Dict[int, slice]:
    """MT → slice into the flat factors vector, from a model-side index.

    The model-side twin of :func:`extract_mt_param_blocks`, which reads the same
    thing off the carrier. Both exist for as long as both sources do.
    """
    (meta,) = index.values()
    stride = int(meta["stride"])
    return {int(mt): slice(i * stride, (i + 1) * stride)
            for i, (_za, mt) in enumerate(meta["pairs"])}


def extract_mt_param_blocks(
    cov: CrossSectionCovariance,
) -> Dict[int, slice]:
    """Return MT → slice into the flat (n_mts × num_groups) factors vector.

    Order matches ``cov._get_param_pairs()`` which is the same order
    ``generate_samples`` uses internally.
    """
    param_pairs = cov._get_param_pairs()
    g = cov.num_groups
    return {int(mt): slice(i * g, (i + 1) * g) for i, (_zaid, mt) in enumerate(param_pairs)}


# ---------------------------------------------------------------------------
# PENDF MF3 rewrite
# ---------------------------------------------------------------------------

def apply_factors_to_pendf_mf3(
    pendf_path: str,
    out_pendf_path: str,
    mf3_sections: Dict[int, MF3MT],
    factors_one_sample: np.ndarray,
    mt_to_param_block: Dict[int, slice],
    bins_native: Sequence[float],
    *,
    logger=None,
) -> Dict[int, Dict[str, float]]:
    """Apply piecewise-constant per-MF33-bin factors to PENDF MF3 σ(E).

    For each MT in ``mt_to_param_block``:

        block = factors_one_sample[mt_to_param_block[mt]]    # (n_groups,)
        For each pointwise PENDF energy E_k:
            g = searchsorted(bins_native, E_k, side='right') - 1
            f = block[g]   if 0 <= g < n_groups   else 1.0
            σ_new[k] = σ_orig[k] * f

    Composite-MT expansion: when a perturbed MT is a composite key in
    :data:`kika._constants.MT_GROUPS` (e.g. MT4 = total inelastic, MT103 =
    (n,p)) and the PENDF lacks that MT, the same factor block is applied to
    every partial in the composite's range that PENDF carries. Partials that
    are *also* perturbed individually are excluded from the expansion to
    avoid double-counting.

    Then writes the modified PENDF to ``out_pendf_path`` by sequential
    ``ENDFWriter.replace_mt_section`` calls (one per target MT). The PENDF
    MF1/MT451 directory is left alone (NJOY MODER reads tapes via tape units).

    Per-target-MT step handling: before applying factors, the pointwise table
    for each target MT is augmented with duplicate-energy points at every
    interior MF33 bin edge that falls inside the PENDF range and isn't
    already a duplicate. Factors are then applied with ENDF-6 step semantics
    so the FIRST of each duplicate pair gets the lower-bin factor and the
    SECOND gets the upper-bin factor — mirroring the boundary-discontinuity
    construction used for MF4 Legendre coefficients in
    ``kika.sampling.endf_perturbation``.

    Returns a per-target-MT diagnostic dict ({mt: {'min_factor', 'max_factor',
    'frac_out_of_coverage', 'n_inserted', 'source_mt'}}) for caller logging.
    ``source_mt`` is the MT whose factor block was applied (== mt for direct,
    == composite for expanded partials).
    """
    bins = np.asarray(bins_native, dtype=float)
    n_groups = bins.size - 1
    diagnostics: Dict[int, Dict[str, float]] = {}

    shutil.copyfile(pendf_path, out_pendf_path)

    perturbed_keys = set(int(k) for k in mt_to_param_block.keys())

    for mt, sl in mt_to_param_block.items():
        block = np.asarray(factors_one_sample[sl], dtype=float)
        if block.size != n_groups:
            raise ValueError(
                f"factor block for MT={mt} has size {block.size}, "
                f"expected n_groups={n_groups}"
            )

        if mt in mf3_sections:
            targets = [(int(mt), mf3_sections[mt])]
            source_label = int(mt)
        elif mt in _COMPOSITE_PARTIALS:
            partials_in_pendf = sorted(
                p for p in _COMPOSITE_PARTIALS[mt]
                if p in mf3_sections and p not in perturbed_keys
            )
            if not partials_in_pendf:
                if logger is not None:
                    logger.warning(
                        f"[PENDF] MT={mt} (composite): no partials available in "
                        f"PENDF MF3 (or all are individually perturbed); skipping."
                    )
                continue
            if logger is not None:
                logger.info(
                    f"[PENDF] MT={mt} (composite): applying factor to PENDF "
                    f"partials {partials_in_pendf}"
                )
            targets = [(p, mf3_sections[p]) for p in partials_in_pendf]
            source_label = int(mt)
        else:
            if logger is not None:
                logger.warning(
                    f"[PENDF] MT={mt}: not in PENDF MF3 and not a known "
                    f"composite (MT_GROUPS keys = {sorted(_COMPOSITE_PARTIALS)}); "
                    f"skipping."
                )
            continue

        for tgt_mt, orig in targets:
            energies_orig = np.asarray(orig.energies, dtype=float)
            xs_orig = np.asarray(orig.cross_sections, dtype=float)
            interp_orig = list(orig.energy_interpolation or [])

            energies_aug, xs_aug, interp_aug = _augment_with_step_duplicates(
                energies_orig, xs_orig, interp_orig, bins,
            )
            n_inserted = int(energies_aug.size - energies_orig.size)

            xs_new, factors, frac_out = perturb_pointwise_xs(
                energies_aug, xs_aug, block, bins,
            )

            diagnostics[tgt_mt] = {
                "min_factor": float(factors.min()),
                "max_factor": float(factors.max()),
                "frac_out_of_coverage": frac_out,
                "n_inserted": n_inserted,
                "source_mt": source_label,
            }

            new_mf3mt = dataclasses.replace(
                orig,
                _energies=list(energies_aug),
                _cross_sections=list(xs_new),
                _interpolation=interp_aug,
                _np=len(energies_aug),
                _nr=len(interp_aug),
            )

            writer = ENDFWriter(out_pendf_path)
            ok = writer.replace_mt_section(
                new_mf3mt,
                mf_number=3,
                output_filepath=out_pendf_path,
                update_directory=False,
            )
            if not ok:
                raise RuntimeError(
                    f"Failed to replace MF3/MT{tgt_mt} in {out_pendf_path}"
                )

    return diagnostics


# ---------------------------------------------------------------------------
# Pure factor-application math (testable without ENDFWriter)
# ---------------------------------------------------------------------------

def perturb_pointwise_xs(
    energies: np.ndarray,
    xs_orig: np.ndarray,
    block: np.ndarray,
    bins_native: np.ndarray,
    *,
    atol: float = 1e-10,
    clamp_top_edge: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Apply a piecewise-constant per-bin factor block to pointwise σ(E),
    respecting ENDF-6 duplicate-energy step semantics.

    Default rule (non-duplicate points and the SECOND of a duplicate pair):
        g = searchsorted(bins_native, E_k, side='right') - 1   # bin starting at E_k
        f = block[g]   if 0 <= g < n_groups   else 1.0

    Step rule (FIRST of a consecutive duplicate-energy pair, i.e. when
    ``energies[k] == energies[k+1]``):
        g = searchsorted(bins_native, E_k, side='left') - 1    # bin ending at E_k
        f = block[g]   if 0 <= g < n_groups   else 1.0

    Same as the legacy ``side='right'`` rule for arrays without duplicates,
    so the bin assignment for non-duplicate energies is unchanged.

    ``clamp_top_edge`` (opt-in, default off) assigns the LAST bin's factor to a
    point sitting exactly on ``bins_native[-1]`` instead of leaving it outside
    coverage at factor 1.0. Under the default ``side='right'`` rule that point
    lands in the (non-existent) bin starting at the top edge, so it is never
    perturbed — harmless for a PENDF table with thousands of points, but for an
    MF1 nu-bar table whose last point *is* the top of the MF31 grid it turns the
    last bin into a ramp back to the unperturbed value (measured: realised σ
    0.50× the MF31 σ in the last bin of JEFF-4.0 Pu-241 MT456). Kept opt-in so
    the MF33 → PENDF path is bit-for-bit unchanged.

    Returns ``(xs_new, factors_per_point, frac_out_of_coverage)``.
    """
    energies = np.asarray(energies, dtype=float)
    xs_orig = np.asarray(xs_orig, dtype=float)
    block = np.asarray(block, dtype=float)
    bins_native = np.asarray(bins_native, dtype=float)
    n_groups = bins_native.size - 1
    if block.size != n_groups:
        raise ValueError(
            f"block has size {block.size} but bins_native implies {n_groups} groups"
        )

    idx_right = np.searchsorted(bins_native, energies, side="right") - 1
    idx_left = np.searchsorted(bins_native, energies, side="left") - 1

    is_first_dup = np.zeros(energies.size, dtype=bool)
    if energies.size >= 2:
        is_first_dup[:-1] = np.isclose(
            energies[:-1], energies[1:], rtol=0.0, atol=atol,
        )

    idx = np.where(is_first_dup, idx_left, idx_right)
    if clamp_top_edge and n_groups > 0 and energies.size:
        at_top = np.isclose(energies, bins_native[-1], rtol=1e-12, atol=0.0)
        idx = np.where(at_top, n_groups - 1, idx)
    in_cov = (idx >= 0) & (idx < n_groups)
    factors = np.ones_like(energies)
    factors[in_cov] = block[idx[in_cov]]
    xs_new = xs_orig * factors
    frac_out = float(1.0 - in_cov.mean()) if energies.size else 0.0
    return xs_new, factors, frac_out


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_union_grid(
    per_mt_covs: Dict[int, CrossSectionCovariance],
    mts_present: Sequence[int],
) -> List[float]:
    """Union of all native energy grids across blocks involving requested MTs."""
    pts: set[float] = set()
    requested = set(mts_present)
    for mt_row, cov in per_mt_covs.items():
        for i in range(len(cov.matrices)):
            mt_col = int(cov.reaction_cols[i])
            if mt_col not in requested:
                continue
            grid = (
                cov.energy_grids[i]
                if i < len(cov.energy_grids) and cov.energy_grids[i]
                else None
            )
            if grid is None:
                continue
            pts.update(float(e) for e in grid)
    return sorted(pts)


def _beyond_its_record(mt: int, native_grid: Sequence[float], union_grid: Sequence[float], mf3_sections, logger=None,
                       members: Sequence[int] = ()) -> np.ndarray:
    """The intervals of the union grid that the covariance of *mt* with itself does not reach and where its cross section is not zero, or not given."""
    low, high = np.asarray(union_grid[:-1], dtype=float), np.asarray(union_grid[1:], dtype=float)
    out = (low < native_grid[0]) | (high > native_grid[-1])
    if not out.any():
        return out
    out &= not_known_to_be_zero(own_cross_section(mf3_sections, mt, members), union_grid)
    if out.any() and logger is not None:
        logger.warning(f"MT{mt}: the evaluation does not give the covariance in {out.sum()} intervals between "
                       f"{low[out][0]:.4g} and {high[out][-1]:.4g}")
    return out


def _project_matrix(
    matrix: np.ndarray,
    native_grid: Sequence[float],
    union_grid: Sequence[float],
) -> np.ndarray:
    """Piecewise-constant projection of an interval matrix to the union grid."""
    rebin = compute_rebin_operator(
        np.asarray(native_grid, dtype=float),
        np.asarray(union_grid, dtype=float),
    )
    missing = np.isnan(matrix)
    if not missing.any():
        return collapse_covariance(matrix, rebin)
    projected = collapse_covariance(np.where(missing, 0.0, matrix), rebin)
    projected[collapse_covariance(missing.astype(float), rebin) > 0] = np.nan
    return projected


def hold_not_given(cov: CrossSectionCovariance, mf3_sections: Optional[Dict[int, object]] = None,
                   logger=None, *, derived: Sequence[int] = ()) -> Tuple[CrossSectionCovariance, List[dict]]:
    """A copy of *cov* to draw from, that leaves unperturbed what the evaluation gives no covariance of.

    Every group whose variance is ``nan`` gets a row and a column of zeros in all
    the blocks of its reaction. The second value lists them by reaction: ``mt``,
    ``groups`` (how many), ``energies`` (the ranges, in the unit of *cov*) and
    ``share``, the part of the integral of σ(E) in them (None without σ(E)).
    The reactions in *derived*, which follow others and not their own draw, are not listed.
    """
    edges = np.asarray(cov.energy_grid, dtype=float)
    missing = {}
    for i, matrix in enumerate(cov.matrices):
        row, column = ((int(z[i]), int(r[i])) for z, r in ((cov.isotope_rows, cov.reaction_rows), (cov.isotope_cols, cov.reaction_cols)))
        if row == column and np.isnan(np.diag(matrix)).any():
            missing[row] = np.isnan(np.diag(matrix))
    if not any(np.isnan(matrix).any() for matrix in cov.matrices):
        return cov, []
    held, record = cov.copy(), []
    for i, matrix in enumerate(held.matrices):
        matrix = np.array(matrix)
        matrix[missing.get((int(held.isotope_rows[i]), int(held.reaction_rows[i])), slice(0))] = 0.0
        matrix[:, missing.get((int(held.isotope_cols[i]), int(held.reaction_cols[i])), slice(0))] = 0.0
        if np.isnan(matrix).any():
            raise ValueError(f"MT{held.reaction_rows[i]} x MT{held.reaction_cols[i]}: the evaluation does not give "
                             "this covariance at energies where it gives the variances of both")
        held.matrices[i] = matrix
    for (_, mt), lost in missing.items():
        if mt in derived:
            continue
        ends = np.flatnonzero(np.diff(np.concatenate([[False], lost, [False]]).astype(int)))
        share = None
        if (mf3_sections or {}).get(mt) is not None:
            rate = table_bin_average(mf3_sections[mt], edges * _TO_EV[cov.energy_unit]) * np.diff(edges)
            share = float(rate[lost].sum() / rate.sum()) if rate.sum() > 0 else 0.0
        record.append({"mt": mt, "groups": int(lost.sum()), "share": share,
                       "energies": [(float(edges[a]), float(edges[b])) for a, b in ends.reshape(-1, 2)]})
        if logger is not None:
            logger.warning(f"MT{mt} is not perturbed in {lost.sum()} groups of which the evaluation gives no covariance: "
                           + ", ".join(f"{a:.4g}-{b:.4g}" for a, b in record[-1]["energies"]) + f" {cov.energy_unit}"
                           + ("" if share is None else f" ({100 * share:.2g} % of the integral of σ(E))"))
    return held, record


_TO_EV = {"eV": 1.0, "MeV": 1.0e6}

# Inert-bin floor for absolute→relative conversion. Bins whose bin-averaged
# σ̄ falls below ``max(SIGMA_FLOOR_REL × σ̄_max, SIGMA_FLOOR_ABS)`` are
# treated as having zero perturbation (factor = 1, variance = 0). This
# prevents 1/σ̄ → ∞ blow-ups in:
#   - threshold-spanning bins where MF33 covers a region σ has not yet
#     ramped up (e.g. O-16 MT=4 at 6.27–6.45 MeV)
#   - placeholder/filler bins evaluators write at the high-E end of a
#     lumped MT whose σ̄ collapses (e.g. JEFF-4.0 Mn-55 MT=856 above
#     ~22 MeV)
# Physical interpretation: when there is no cross section in a bin, the
# relative covariance is undefined and any multiplicative perturbation is
# meaningless — the correct answer is "do not perturb".
SIGMA_FLOOR_REL = 1.0e-3
SIGMA_FLOOR_ABS = 1.0e-9  # barns


def _absolute_to_relative(
    mat_abs: np.ndarray,
    sigma_row: np.ndarray,
    sigma_col: np.ndarray,
) -> np.ndarray:
    """C_rel[i,j] = C_abs[i,j] / (σ_row[i] * σ_col[j]); inert rows/cols set to 0.

    A row/col is considered inert when its σ̄ falls below the per-MT floor
    ``max(SIGMA_FLOOR_REL × σ̄_max, SIGMA_FLOOR_ABS)``.
    """
    sr_max = float(np.max(sigma_row)) if sigma_row.size else 0.0
    sc_max = float(np.max(sigma_col)) if sigma_col.size else 0.0
    floor_r = max(SIGMA_FLOOR_REL * sr_max, SIGMA_FLOOR_ABS)
    floor_c = max(SIGMA_FLOOR_REL * sc_max, SIGMA_FLOOR_ABS)
    sr = np.where(sigma_row > floor_r, sigma_row, 0.0)
    sc = np.where(sigma_col > floor_c, sigma_col, 0.0)
    inv_sr = np.divide(1.0, sr, out=np.zeros_like(sr, dtype=float), where=sr > 0)
    inv_sc = np.divide(1.0, sc, out=np.zeros_like(sc, dtype=float), where=sc > 0)
    return (mat_abs * inv_sr[:, None]) * inv_sc[None, :]


def _augment_with_step_duplicates(
    energies: np.ndarray,
    xs: np.ndarray,
    interpolation: List[Tuple[int, int]],
    bins_native: np.ndarray,
    atol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray, List[Tuple[int, int]]]:
    """Insert duplicate-energy points at every interior MF33 bin edge that
    falls strictly inside ``(energies[0], energies[-1])``.

    Per interior MF33 bin edge ``E_b``:

      * 0 existing matches → interpolate ``σ_b`` from the (assumed lin-lin)
        original table and insert two consecutive points ``(E_b, σ_b)``.
        After the duplicate-aware factor pass this becomes a real step
        whenever ``f_lower != f_upper``.
      * 1 existing match    → insert a second duplicate at ``E_b`` carrying
        the same ``σ`` value as the existing point. Same effect on the
        perturbed σ as the 0-match case.
      * ≥2 existing matches → leave alone (PENDF already encodes a step
        there, e.g. a reaction threshold; preserve it).

    NBT values in ``interpolation`` are bumped to account for inserted
    points (INT codes are unchanged). PENDF from RECONR is the typical
    input — almost always a single ``[(NP, 2)]`` region.

    Returns ``(new_energies, new_xs, new_interpolation)``.
    """
    e_orig = np.asarray(energies, dtype=float)
    s_orig = np.asarray(xs, dtype=float)
    bins = np.asarray(bins_native, dtype=float)
    if e_orig.size < 2 or bins.size < 2:
        return e_orig, s_orig, list(interpolation)

    e_min = float(e_orig[0])
    e_max = float(e_orig[-1])
    interior_edges = sorted({
        float(b) for b in bins
        if (b > e_min + atol) and (b < e_max - atol)
    })
    if not interior_edges:
        return e_orig, s_orig, list(interpolation)

    # Plan insertions in *original-array* coordinates so NBT updates and
    # position-shifting stay tractable.
    plan: List[Tuple[int, int, float, float]] = []  # (insert_before_idx, n, sigma_b, E_b)
    for E_b in interior_edges:
        match_count = 0
        first_match: Optional[int] = None
        for i, ev in enumerate(e_orig):
            if abs(ev - E_b) < atol:
                match_count += 1
                if first_match is None:
                    first_match = i
                if match_count >= 2:
                    break
        if match_count >= 2:
            continue
        if match_count == 1:
            assert first_match is not None
            plan.append((first_match + 1, 1, float(s_orig[first_match]), E_b))
        else:
            insert_before = int(np.searchsorted(e_orig, E_b, side="right"))
            sigma_b = float(np.interp(E_b, e_orig, s_orig))
            plan.append((insert_before, 2, sigma_b, E_b))

    if not plan:
        return e_orig, s_orig, list(interpolation)

    e_aug = list(map(float, e_orig))
    s_aug = list(map(float, s_orig))
    # Apply in descending insert position so earlier positions remain valid,
    # and -- within one position -- in descending *energy*.
    #
    # The energy half of that key was missing until 2026-09-06, and its absence
    # produced a non-monotonic table. Two bin edges that fall in the same
    # original interval both get `insert_before` = that interval's index; the
    # sort was stable on position alone, so the lower edge was inserted first
    # and the higher one then landed in front of it. The section that came out
    # was not merely different, it was an invalid TAB1: ENDF-6 requires
    # ascending abscissae, and every consumer downstream -- NJOY's `lunion`
    # first -- reads the result wrong or refuses it.
    #
    # Measured on the Fe-56 evaluation the thesis uses, its own MF33 grid (125
    # edges) against its MF3 grids: 2 disordered insertions in MT1, 2 in MT102
    # and 28 in MT2. Whether it fires in the live pipeline depends on the input:
    # this applier is given a *PENDF*, whose grid is far denser in the resolved
    # range, so two MF33 edges sharing an interval is rarer there than on the
    # ENDF grid measured above. The measurement on a real PENDF is still
    # owed.
    for pos, n, sigma_b, E_b in sorted(plan, key=lambda p: (p[0], p[3]),
                                       reverse=True):
        if n == 1:
            e_aug.insert(pos, E_b)
            s_aug.insert(pos, sigma_b)
        else:
            e_aug.insert(pos, E_b)
            s_aug.insert(pos, sigma_b)
            e_aug.insert(pos + 1, E_b)
            s_aug.insert(pos + 1, sigma_b)

    # NBT_i is the cumulative 1-based count of the last point of region i.
    # Insertions with insert_before_idx <= NBT_i - 1 (= strictly < NBT_i)
    # shift the original last point of region i to the right by n, so:
    #    new_NBT_i = NBT_i + sum(n for plan_pos < NBT_i)
    new_interp: List[Tuple[int, int]] = []
    for nbt, intc in interpolation:
        added = sum(n for pos, n, _, _ in plan if pos < int(nbt))
        new_interp.append((int(nbt) + int(added), int(intc)))

    return np.asarray(e_aug, dtype=float), np.asarray(s_aug, dtype=float), new_interp
