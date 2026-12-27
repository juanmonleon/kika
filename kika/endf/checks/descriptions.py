"""What each layer-1 finding means: one entry per ``check`` name.

Written in ASCII like the summaries; :meth:`CheckDescription.to_dict` and the
pages give them with Greek letters (:mod:`.symbols`).

The reports' legend and the desktop app's detail panel both read this table, so
there is one text for each check. Thresholds are taken from the constants the
checks use. ``test_every_check_is_described`` keeps the table and the checks in
step: a new ``check`` name without an entry here fails it.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Mapping, Tuple

from .findings import DEFECT, NOTE, WARN
from .symbols import to_symbols

__all__ = ["CheckDescription", "CHECKS", "GROUPS", "describe"]


@dataclass(frozen=True)
class CheckDescription:
    """What one check means and when it gives each level.

    The entries are in ``kika.endf.checks.CHECKS``, keyed by the check name that
    ``Finding.check`` carries. The texts are ASCII; ``to_dict`` gives them with
    Greek letters and math signs.

    Attributes
    ----------
    title : str
        A short name for the check.
    mf : tuple of int
        The files the check runs on.
    levels : Mapping[str, str]
        For each level the check can give (``note``, ``warn``, ``defect``), when
        it gives it, with the thresholds the check uses.
    description : str
        What the check looks at and what a finding means for a user of the file.
    group : str
        For a covariance check, the group it belongs to (a key of
        ``kika.endf.checks.descriptions.GROUPS``):
        ``"structure"``, ``"values"``, ``"completeness"``, ``"mf32_vs_mf2"`` or
        ``"mf35_vs_mf5"``. For a data check, its family (a key of
        ``kika.endf.checks.data.descriptions.DATA_FAMILIES``).
    """

    title: str
    mf: Tuple[int, ...]
    levels: Mapping[str, str]
    description: str
    group: str = ""

    def to_dict(self) -> Dict[str, object]:
        """Plain data, with Greek letters and math signs (the texts here are ASCII)."""
        return {"title": to_symbols(self.title), "mf": list(self.mf),
                "levels": {lv: to_symbols(self.levels[lv])
                           for lv in (DEFECT, WARN, NOTE) if lv in self.levels},
                "description": to_symbols(self.description)}


def _pct(x: float) -> str:
    return f"{x * 100:g} %"


def _build() -> Dict[str, CheckDescription]:
    from . import covariances as c
    from .mf35 import SUM_RULE_DEFECT

    ALL = (31, 32, 33, 34, 35, 40)
    XS = (31, 33, 34, 40)  # the NI/NC-record files
    D = CheckDescription
    structure = {
        "parse_error": D(
            "Section dropped by the parser", ALL,
            {DEFECT: "always"},
            "kika's ENDF parser could not read this section and left it out, so nothing "
            "downstream sees it. Usually a record that breaks the format (a count that does "
            "not match what follows); the evidence carries the parser's message."),
        "count_mismatch": D(
            "A count does not match the content", XS + (32, 35),
            {DEFECT: "always"},
            "A declared count (NL, NMT1, NI, NC, NCI, NK, the number of (L, L1) blocks "
            "NL/NL1 imply, or the NX of an MF32 LRF=7 LCOMP=2 resonance list, which must be "
            "N1/12) differs from what the section holds. A processor that trusts the count "
            "reads a different set of blocks than the evaluator wrote; NJOY 2016.78 ERRORR "
            "reads NX as the number of resonances."),
        "nt_mismatch": D(
            "NT inconsistent with NE and LS", XS + (35,),
            {DEFECT: "always"},
            "The number of values NT is not what the other counts of the record imply "
            "(NE and LS for LB=5, the two grids for LB=6, NP for LB 0-4, 8 and 9). The "
            "record cannot be decoded unambiguously."),
        "lb_invalid": D(
            "LB not allowed in this file", XS,
            {DEFECT: "always"},
            "The covariance form LB is not one ENDF-6 defines for this file (MF34 allows "
            "only LB = 0, 1, 2, 5, 6). The sub-subsection cannot be interpreted."),
        "lty_invalid": D(
            "LTY not defined", (31, 33, 40),
            {DEFECT: "always"},
            "An NC sub-subsection declares an LTY other than 0-3, so the derivation it "
            "describes is unknown."),
        "lct_invalid": D(
            "LCT not 0, 1 or 2", (34,),
            {WARN: "always"},
            "The frame flag of an MF34 block is not one ENDF-6 defines; which frame the "
            "Legendre coefficients refer to is left open."),
        "l_out_of_range": D(
            "Legendre order out of range", (34,),
            {DEFECT: "always"},
            "A block (L, L1) has an order outside 1..NL (or NL1), beyond the LTT of the "
            "section, or L > L1 within one MT, where only the upper triangle may be stored."),
        "duplicate_block": D(
            "The same block written twice", XS,
            {DEFECT: "always"},
            "The same (MT, MT1) or (L, L1) appears twice in one section. kika keeps one of "
            "them; which one the evaluator meant is not knowable from the file."),
        "grid_not_increasing": D(
            "Energy grid not increasing", XS + (35,),
            {DEFECT: "always"},
            "The energies of a block decrease somewhere. Bins with negative width have no "
            "meaning, and the projection onto a union grid is undefined."),
        "grid_repeated_point": D(
            "Repeated grid point", XS + (35,),
            {WARN: "always"},
            "Two consecutive energies are equal, giving a bin of zero width. Harmless if "
            "its values are ignored, but the covariance of that bin has no energy range."),
        "grid_too_short": D(
            "Grid with fewer than two points", XS + (35,),
            {DEFECT: "always"},
            "A block whose grid cannot hold a single bin: there is no covariance in it."),
        "decode_error": D(
            "Record that cannot be decoded", XS + (32,),
            {DEFECT: "always"},
            "kika could not turn the record into a matrix (in MF32, the resonance-parameter "
            "decoder skipped the range, e.g. an NNN that does not add up)."),
        "trailing_value_not_zero": D(
            "Last F of a table not zero", XS,
            {WARN: "LB 0-4", NOTE: "LB=8/9, where the major libraries write it non-zero as a habit"},
            "NE energies bound NE-1 intervals, so the last F of an (E, F) table (LB 0-4, 8, 9) "
            "belongs to none, and ENDF-6 33.2.2.2 says it must be zero. Nothing reads it, but "
            "a non-zero value often means the table is shifted by one place."),
        "short_range_in_cross_block": D(
            "LB=8/9 in a cross block", (31, 33),
            {DEFECT: "always"},
            "A short-range self-scaling variance (LB=8 or 9) between two reactions. ENDF-6 "
            "33.3.3 (13) does not allow these formats for cross-reaction covariances: they "
            "state a variance, which has no meaning off the diagonal."),
        "magnitude_covariance_in_mf34": D(
            "Non-null L=L1=0 block in MF34", (34,),
            {WARN: "the block differs from MF33's self block of the reaction",
             NOTE: "the block repeats MF33's self block"},
            "ENDF-6 34.3 keeps the covariance of the integrated cross section in MF33 and asks "
            "for null (L=0, L1=0) components in MF34. A non-null one counts that covariance "
            "a second time when the two files are combined."),
        "lt_not_decoded": D(
            "LB 0-2 with LT > 0 not decoded", (34,),
            {NOTE: "always"},
            "An MF34 LB 0-2 record with a second table (LT > 0) is kept verbatim but not "
            "checked."),
        "not_decoded": D(
            "Kept but not checked", (32,),
            {NOTE: "always"},
            "Part of an MF32 range whose form kika keeps verbatim but cannot assemble, so "
            "no value check ran on it."),
        "ls1_in_cross_block": D(
            "Symmetric storage (LS=1) in a cross block", XS,
            {DEFECT: "the stored triangle is not all zeros",
             NOTE: "the stored triangle is all zeros, so mirroring it changes nothing"},
            "LS=1 says the stored triangle is to be mirrored, which is only right for a "
            "symmetric matrix. A cross block (L != L1, or MT != MT1) is not symmetric: the "
            "stored triangle may be valid, but the matrix kika and other processors build "
            "by mirroring it is not what the evaluator meant, and it often gives |rho| > 1 "
            "(Ne-20 of JEFF-4.0: 0.877 stored, 4.63 mirrored). Where this defect is "
            "present, the |rho| > 1, covariance-without-variance and not-PSD findings on "
            "the same block are usually its consequences, not separate problems: fix this "
            "one first."),
    }
    values = {
        "correlation_out_of_bounds": D(
            "|rho| > 1", ALL,
            {DEFECT: f"|rho| > 1 + {c.RHO_DEFECT:g}",
             NOTE: f"1 + {c.RHO_ROUNDING:g} < |rho| <= 1 + {c.RHO_DEFECT:g} (rounding)"},
            "A correlation beyond +-1 means the block is not a covariance matrix: no "
            "random variables have it. In a cross block the variances come from the two "
            "self blocks on a common grid. When the block is LS=1, the evidence says "
            "whether the stored triangle alone already exceeds 1 or the mirror creates it."),
        "negative_variance": D(
            "Negative variance", ALL,
            {DEFECT: "always"},
            "A diagonal element below zero. No variance can be negative; kika's MF34 "
            "assembly sets these to zero without saying so, which hides the fault."),
        "inert_rows": D(
            "Rows with no uncertainty", ALL,
            {NOTE: "always"},
            "Rows that are exactly zero (max == min == 0): those energies or parameters are "
            "given no uncertainty. Legal, and common at the edges of a grid; a sampler "
            "leaves them at their central value."),
        "covariance_without_variance": D(
            "Covariance on a row without variance", ALL,
            {DEFECT: "always"},
            "A row with zero variance but non-zero covariances. Its correlations are "
            "infinite, and the block cannot be positive semi-definite."),
        "asymmetric_self_block": D(
            "Self block not symmetric", ALL,
            {DEFECT: f"relative asymmetry > {c.ASYM_DEFECT:g}",
             NOTE: f"relative asymmetry > {c.ASYM_NOTE:g} (rounding)"},
            "A self block stored in full (LS=0, or MF32) differs from its transpose. A "
            "covariance matrix is symmetric; which triangle is meant is not knowable."),
        "not_positive_semidefinite": D(
            "Not positive semi-definite", ALL,
            {DEFECT: f"|lambda_min| / lambda_max > {c.PSD_DEFECT:g}, or a warning whose "
                     f"clipping changes some sigma by {_pct(c.PSD_IMPACT_DEFECT)} or more",
             WARN: f"{c.PSD_NOTE:g} <= |lambda_min| / lambda_max <= {c.PSD_DEFECT:g}, "
                   f"not explained by rounding, and clipping changes sigma by "
                   f"{_pct(c.PSD_IMPACT_NOTE)} to {_pct(c.PSD_IMPACT_DEFECT)}",
             NOTE: f"|lambda_min| / lambda_max < {c.PSD_NOTE:g}, or explained by the rounding "
                   f"of the file, or clipping changes no sigma by {_pct(c.PSD_IMPACT_NOTE)} or more"},
            "The block has negative eigenvalues: some combination of the quantities has a "
            "negative variance. Samplers have to repair it (clip the eigenvalues), and the "
            "repair changes the uncertainties. The level says how far from PSD the block is "
            "and how much the repair would change sigma; the evidence names the record "
            "already indefinite on its own. MF32 is judged on its correlation matrix."),
        "psd_not_evaluated": D(
            "PSD not evaluated (too large)", (32,),
            {NOTE: "always"},
            "An MF32 block with more rows than its eigenvalue "
            "limit; its positive semi-definiteness was not computed."),
        "joint_not_positive_semidefinite": D(
            "Joint matrix not positive semi-definite", (31, 33, 34, 40),
            {DEFECT: f"the cross blocks push lambda_min of the joint more than {c.PSD_DEFECT:g} "
                     f"x lambda_max below the smallest of its self blocks, or a warning whose "
                     f"clipping changes some sigma by {_pct(c.PSD_IMPACT_DEFECT)} or more",
             WARN: f"between {c.PSD_NOTE:g} and {c.PSD_DEFECT:g}, not explained by rounding",
             NOTE: "explained by the rounding of quantised correlations, or clipping changes "
                   f"no sigma by {_pct(c.PSD_IMPACT_NOTE)} or more"},
            "Every self block PSD and every |rho| <= 1 do not make the matrix of all reactions "
            "(MF31/33), of all states (MF40) or of all Legendre orders (MF34) PSD: the cross "
            "blocks can make combinations of quantities with negative variance. Only what the "
            "cross blocks add is graded: how far lambda_min of the joint falls below the "
            "smallest eigenvalue of its self blocks. In MF31/33/40 the short-range variances "
            "(LB=8/9) are not included: they are diagonal, their size depends on the processing "
            "group, and on a fine grid they hide cross blocks that disagree with their self "
            "blocks (a threshold placed at different energies in LB=5 and LB=6). The evidence "
            "names the cross blocks that do it on their own."),
        "joint_node_left_out": D(
            "Reaction left out of the joint check", (31, 33, 34, 40),
            {NOTE: "always"},
            "A cross block is relative while its self blocks are absolute, or the reverse. "
            "One matrix cannot hold both, and leaving out only the cross block could make "
            "the joint look indefinite, so the second node of the pair is left out of the "
            "joint check with all its blocks. The joint result says nothing about it."),
        "relative_uncertainty_above_one": D(
            "Relative uncertainty above 100 %", (31, 32, 33),
            {NOTE: "always"},
            "sigma_rel > 1. Not a fault: a cross section has no upper bound. But a normal "
            "draw gives negative values with the probability in the evidence; a lognormal "
            "sampler avoids it."),
        "implausible_relative_uncertainty": D(
            "Implausible relative uncertainty", (31, 33),
            {WARN: f"sigma_rel > {c.RELATIVE_IMPLAUSIBLE:g} where the central value is at "
                   f"least {_pct(c.RELATIVE_THRESHOLD_ZONE)} of the reaction's maximum"},
            "An uncertainty larger than any of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 shows "
            "outside threshold regions. The kind of value a unit or format error produces "
            "(an absolute LB=8 summed as relative gave 53 such bins in one tape)."),
        "variance_exceeds_physical_bound": D(
            "Variance above a physical bound", (34, 35),
            {DEFECT: "always"},
            "MF34: |a_l| <= 1 for l >= 1, so sigma(a_l) > 1 is impossible whatever the "
            "distribution (Popoviciu); the relative sigma is scaled by the smallest |a_l| "
            "in the bin. MF35: a probability P has var(P) <= P(1 - P), with P from MF5."),
        "variance_where_central_value_is_zero": D(
            "Variance where the central value is zero", (31, 33, 34),
            {WARN: "the variance is absolute: a normal draw there is negative half the time",
             NOTE: "the variance is relative, so it has no effect on a sample"},
            "Bins with an uncertainty where the cross section, nu-bar or a_l of MF4 is zero "
            "over the whole bin: below a threshold, or a Legendre order MF4 does not give. The "
            "mirror of 'Covariance grid shorter than MF3'."),
        "central_values_unavailable": D(
            "Central values not available", (31, 33, 34, 35, 40),
            {NOTE: "always"},
            "The magnitude checks need the central values (MF1, MF3/PENDF, MF4, MF5) and "
            "they were not read or are not in the tape; MF40's are in MF10, and they are "
            "not compared with it. Those checks did not run."),
        "mixed_needs_cross_sections": D(
            "Mixed absolute/relative block checked in part", (31, 33, 40),
            {NOTE: "always"},
            "The block sums absolute (LB=8/9) and relative components. Adding them needs "
            "the cross sections; without a PENDF only the relative part was checked."),
        "mixed_absolute_relative": D(
            "MF34 block mixes absolute and relative", (34,),
            {WARN: "always"},
            "An LB=0 (absolute) record summed with relative ones. kika sums them all as "
            "relative, so the assembled block is wrong by the absolute part; only the "
            "relative part was checked."),
    }
    completeness = {
        "missing_self_block": D(
            "Cross covariances without the self block", XS,
            {DEFECT: "always"},
            "The section has covariances with other reactions (or orders, or final states) "
            "but none with itself. Correlations cannot be formed, and the cross blocks "
            "cannot be checked."),
        "missing_central_values": D(
            "Covariance without its central values", (31, 33, 34, 40),
            {DEFECT: "the tape has no MF3 (MF33), MF1 (MF31) or MF4 (MF34) section for the MT, "
                     "or no MF10 final state for an (MT, LFS) of MF40",
             NOTE: "MF34: the angular distribution is in MF6 instead"},
            "A covariance of a quantity the file does not give, so no processor can apply it. "
            "Judged only when the file of central values was read (MF10 also from the tape's "
            "MF/MT columns); a summation MT counts as present if its partials are, and MT452 if "
            "MT455 and MT456 are."),
        "missing_partner": D(
            "The other side of a cross block is missing", XS,
            {DEFECT: "the partner MT, order or final state has no section or no self block",
             NOTE: "the cross block is all zeros"},
            "A cross block names an MT1 (or order L1) that has no section or no variance, "
            "or that is a component of a lumped reaction. The block cannot be placed in a "
            "joint matrix."),
        "order_without_variance": D(
            "Order declared without a self block", (34,),
            {NOTE: "always"},
            "NL counts a Legendre order that has no (L, L) block. Legal: that order is "
            "given no uncertainty."),
        "frame_differs_from_mf4": D(
            "MF34 frame differs from MF4", (34,),
            {NOTE: "MT2 and MT51-90, which kika's samplers convert",
             WARN: "any other reaction, which they refuse to sample"},
            "The block is of LAB coefficients and MF4 gives CM ones, or the reverse. ENDF-6 "
            "34.1 allows it (transport uses LAB moments). For two-body neutron scattering kika's "
            "MF4 samplers apply the factors in the covariance's frame and convert the change "
            "back, so the tape keeps its frame."),
        "short_range_near_threshold": D(
            "LB=8/9 near a threshold", (31, 33),
            {NOTE: "always"},
            "A non-zero LB=8/9 variance less than 1 MeV above an effective threshold above "
            "0.1 MeV. ENDF-6 33.3.3 (13) says not to: the variance is absolute, and near a "
            "threshold it is large against the cross section."),
        "cross_block_below_diagonal": D(
            "Cross block stored under the diagonal", (31, 33, 34),
            {NOTE: "always"},
            "A cross block written in the section of the larger MT (or L). ENDF-6 asks for "
            "the upper triangle; kika places it transposed, so nothing is lost."),
        "symmetric_block_repeated": D(
            "Cross block written both ways", (31, 33, 34),
            {NOTE: "always"},
            "The same cross block appears as (X, Y) and as (Y, X), and both agree."),
        "symmetric_block_conflict": D(
            "Cross block written both ways, differently", (31, 33, 34),
            {DEFECT: "always"},
            "(X, Y) and (Y, X) are both given and disagree on the union grid. kika keeps "
            "whichever it places last, without saying so."),
        "mat1_is_own_mat": D(
            "MAT1 set to the material itself", (31, 33),
            {NOTE: "always"},
            "MAT1 equals the tape's MAT where ENDF-6 asks for 0. Read as the same material."),
        "external_material": D(
            "Covariance with another material", (31, 33, 40),
            {NOTE: "always"},
            "Blocks with MAT1 != 0 relate this material to another one; a single file "
            "cannot check them."),
        "unresolved_reference": D(
            "Reference that does not resolve", (31, 33),
            {DEFECT: "always"},
            "An NC (LTY=0) derivation names an MT without a section, without a variance, "
            "itself, or a component of a lumped reaction; or a lumped MT outside 851-870; "
            "or an LTY=1 standard that is missing. The derived covariance kika assembles is "
            "smaller than the one the file declares."),
        "nc_misplaced": D(
            "NC sub-subsection in a cross block", (31, 33),
            {DEFECT: "always"},
            "LTY 0 or 1 may only appear in a self block; in a cross block its meaning is "
            "undefined."),
        "nc_ranges_overlap": D(
            "Overlapping derivation ranges", (31, 33),
            {DEFECT: "always"},
            "Two LTY=0 derivations of the same MT cover overlapping energy ranges, so the "
            "covariance there is defined twice."),
        "nc_chained": D(
            "Derivation from a derived reaction", (31, 33),
            {DEFECT: "a constituent is itself derived over an overlapping range",
             NOTE: "the chain passes through another range"},
            "An MT is derived from one that is itself derived. kika's resolver ignores the "
            "energy ranges of the derivations, so a chain can resolve differently from "
            "what the file describes."),
        "nc_only_first_resolved": D(
            "Only the first derivation resolved", (31, 33),
            {NOTE: "always"},
            "Several different LTY=0 rules for one MT; the legacy resolve_nc_lty0 "
            "resolver uses only the first. The numerical checks use all declared ranges."),
        "nc_invalid_values": D(
            "Invalid NC derivation values", (31, 33),
            {DEFECT: "invalid range, nonfinite values or inconsistent coefficient/target lists"},
            "NC LTY=0 must have a finite increasing energy range and matching lists of "
            "finite coefficients and integral positive MT numbers. It cannot be propagated safely."),
        "nc_matrix_not_evaluated": D(
            "Derived covariance matrix not evaluated", (31, 33),
            {NOTE: "missing or invalid inputs prevent a complete NC numerical check"},
            "NC LTY=0 propagation could not be completed. The evidence names the missing "
            "input, invalid dependency or unsupported standard. "
            "Explicit NI components are checked separately; this is not a passing NC check."),
        "nc_matrix_evaluated": D(
            "Derived covariance matrix evaluated", (31, 33),
            {NOTE: "the LTY=0 self and implied cross blocks were numerically checked"},
            "NC LTY=0 and NI components were assembled in absolute units with their "
            "energy ranges, coefficients and cross-reaction covariances. Ordinary variance, "
            "symmetry, correlation and PSD checks ran without clipping or repair. "
            "This records coverage, not absence of defects: read the other findings."),
        "ratio_to_standard": D(
            "Covariance relative to a standard", (31, 33),
            {NOTE: "always"},
            "LTY 1-3 (ratio to a standard cross section) is not resolved by kika."),
        "lumped_without_components": D(
            "Lumped reaction without components", (33,),
            {WARN: "always"},
            "A lumped covariance MT (851-870) that no section names as its MTL, so the "
            "cross section its relative covariance refers to cannot be summed."),
        "grid_coverage": D(
            "Covariance grid shorter than MF3", (31, 33),
            {NOTE: "always"},
            "The covariance does not reach the whole range where the cross section is "
            "non-zero. Outside it the reaction is given no uncertainty."),
    }
    mf32_vs_mf2 = {
        "correlation_index_out_of_range": D(
            "Correlation index outside the matrix", (32,),
            {DEFECT: "always"},
            "A compact (INTG) correlation points to a parameter beyond NNN, so it belongs "
            "to no parameter of the range."),
        "formalism_mismatch": D(
            "Formalism differs from MF2", (32,),
            {DEFECT: "always"},
            "The range's LRU/LRF differ from those of the same range in MF2: the "
            "parameters the covariance is about are not the ones File 2 uses."),
        "range_not_in_mf2": D(
            "Range not in MF2", (32,),
            {WARN: "always"},
            "MF32 has a resonance range that MF2 does not have."),
        "range_limits_differ_from_mf2": D(
            "Range limits differ from MF2", (32,),
            {NOTE: "always"},
            "The range exists in MF2 with the same formalism, but its energy limits differ."),
        "widths_differ_from_mf2": D(
            "Widths differ from MF2", (32,),
            {WARN: "some width differs by 0.1 of its own sigma or more",
             NOTE: "every difference is under 0.1 sigma: a copy with fewer digits"},
            "MF32 repeats the File 2 parameters next to their covariances. Resonances whose "
            "energy matches MF2 but whose widths do not (to 1e-5) make the covariance one of a "
            "parameter set the cross sections are not built from. R-Matrix Limited (LRF=7) is "
            "compared channel by channel, within the spin group the covariance names."),
        "spin_uncertainty": D(
            "Uncertainty on the spin J", (32,),
            {WARN: "always"},
            "J is a quantum number and carries no uncertainty: the J terms of LCOMP=0 are null "
            "by definition and LCOMP=2 gives 0.0 instead of DAJ. A non-zero one is dropped by "
            "kika (ENDF-6 32.3 says to treat it as null), so what the evaluator meant is lost."),
        "parameters_not_in_mf2": D(
            "Resonances not in MF2", (32,),
            {DEFECT: "always"},
            "Resonance energies in MF32 that MF2 does not list to a relative 1e-5: the covariance "
            "is about parameters the cross section is not built from."),
        "resonances_repeated": D(
            "Resonances repeated in MF32", (32,),
            {DEFECT: "always"},
            "MF32 lists more resonances with one energy and spin than MF2 has there, so one of "
            "them pairs with no resonance of File 2."),
        "spins_not_in_mf2": D(
            "Resonance spin not in MF2", (32,),
            {DEFECT: "always"},
            "A resonance of MF32 whose energy MF2 has, but with a spin J (in R-Matrix Limited, a "
            "spin group) that MF2 does not give at that energy. ENDF-6 32.3 identifies a resonance "
            "by its energy and J, so its covariance pairs with no resonance of File 2. |J| is "
            "compared."),
        "unresolved_states_differ_from_mf2": D(
            "Unresolved (L, J) states differ from MF2", (32,),
            {DEFECT: "MF32 gives a state that MF2 does not have",
             WARN: "MF2 has states that MF32 gives no covariance for"},
            "The unresolved covariance repeats the average parameters of each (L, J) state of "
            "File 2. A state MF2 does not have cannot be placed on the parameters the cross "
            "sections use; the evidence lists both sets."),
    }
    mf35_vs_mf5 = {
        "missing_distribution": D(
            "Spectrum covariance without the spectrum", (35,),
            {DEFECT: "always"},
            "MF35/MT has no MF5/MT: a covariance of a spectrum the file does not give."),
        "sum_rule_violated": D(
            "Sum rule violated", (35,),
            {DEFECT: f"max_i |sum_j C_ij| / max |C| > {SUM_RULE_DEFECT:g}"},
            "The covariance of a normalised spectrum must have zero row sums: the "
            "probabilities add to one in every sample. A matrix that breaks it does not "
            "describe a normalised spectrum."),
        "variance_where_distribution_is_zero": D(
            "Variance where the spectrum is zero", (35,),
            {WARN: "always"},
            "Bins with an uncertainty where MF5 gives P = 0 over the whole band."),
        "band_empty": D(
            "Empty or reversed band", (35,),
            {DEFECT: "the band's upper energy is below the lower", WARN: "E1 == E2"},
            "An incident-energy band of zero or negative width."),
        "band_gap": D(
            "Gap between bands", (35,),
            {WARN: "always"},
            "Consecutive incident-energy bands leave a gap: no covariance there."),
        "band_overlap": D(
            "Overlapping bands", (35,),
            {DEFECT: "always"},
            "Consecutive incident-energy bands overlap, so two covariances apply there."),
        "band_coverage": D(
            "Bands do not cover MF5", (35,),
            {NOTE: "always"},
            "The bands do not reach every incident energy of MF5."),
    }
    groups = {"structure": structure, "values": values, "completeness": completeness,
              "mf32_vs_mf2": mf32_vs_mf2, "mf35_vs_mf5": mf35_vs_mf5}
    return {name: replace(d, group=group)
            for group, entries in groups.items() for name, d in entries.items()}


CHECKS: Dict[str, CheckDescription] = _build()

#: The covariance checks by group, each in the order of ``CHECKS``.
GROUPS: Dict[str, Tuple[str, ...]] = {
    group: tuple(name for name, d in CHECKS.items() if d.group == group)
    for group in dict.fromkeys(d.group for d in CHECKS.values())
}


def describe(checks: Iterable[str]) -> List[Tuple[str, CheckDescription]]:
    """The entries of *checks* in first-seen order; unknown names are skipped."""
    out, seen = [], set()
    for name in checks:
        if name in CHECKS and name not in seen:
            seen.add(name)
            out.append((name, CHECKS[name]))
    return out
