"""Toy blocks with one known defect each, and the real tapes the rules were written for."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from kika.cov.conditioning import PlanStep
from kika.endf.checks.findings import CovarianceFinding, CovarianceLocation
from kika.sampling.mean_values import MeanValues, mean_values
from kika.sampling.diagnosis import (Correction, DiagnosisReport, apply_steps,
                                     band_probabilities, block_findings, diagnose)
from kika.sampling.joint_blocks import (ComponentKey, assembleRequest, collectEntries,
                                        componentDomains)

GRID = np.array([1.0, 10.0, 100.0, 1000.0, 1.0e4])


def _block(matrix, components, grid=GRID):
    stride = len(grid) - 1
    assert np.shape(matrix)[0] == stride * len(components)
    meta = {"components": components, "stride": stride,
            "widths": {c: stride for c in components},
            "grids": {c: grid for c in components},
            "domains": {}, "dimension": stride * len(components)}
    return [("block", np.asarray(matrix, dtype=float))], {"block": meta}


def _sections(*mts):
    return [ComponentKey(1001, 33, mt) for mt in mts]


def _families(report):
    return [d.family for d in report.diagnoses]


def _drawn_eigenvalue(matrix, steps):
    with np.errstate(invalid="ignore", divide="ignore"):
        drawn = apply_steps(np.log1p(matrix), steps)
    values = np.linalg.eigvalsh(drawn)
    return values[0] / values[-1]


def test_a_sound_block_has_no_diagnosis():
    blocks, index = _block(0.01 * np.eye(8), _sections(2, 102))
    report = diagnose(blocks, index, resolved_upper=5.0)
    assert report.diagnoses == ()
    assert "no defect found" in str(report)


def test_a_mirrored_triangle_is_removed_only_when_the_file_check_names_it():
    orders = [ComponentKey(1001, 34, 2, 1), ComponentKey(1001, 34, 2, 2)]
    cov = np.diag([1e-4, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-2, 1e-4])
    cov[0, 7] = cov[7, 0] = 9e-3
    blocks, index = _block(cov, orders)
    named = CovarianceFinding("ls1_in_cross_block", "defect", "", CovarianceLocation(
        mf=34, mt=2, mt1=2, l=1, l1=2, lb=5, ls=1))
    found = diagnose(blocks, index, [named])
    assert _families(found) == ["triangle_in_cross_block"]
    step, = found.diagnoses[0].correction.steps
    assert step.parameters == {"regions": [{"rows": [[0, 4]], "cols": [[4, 8]]}]}
    impact = found.diagnoses[0].correction.impact
    assert impact.variance_change_max == 0.0
    assert (impact.n_removed, impact.correlation_change_max) == (1, 0.0)
    assert impact.removed_correlation_max == pytest.approx(90.0)

    unnamed = diagnose(blocks, index, None)
    assert _families(unnamed) == ["unexplained"]
    assert any("the file was not checked" in text for text in unnamed.not_checked)


def test_a_triangle_between_reactions_is_not_taken_for_one_between_orders():
    cov = np.diag([1e-4] + [1e-2] * 6 + [1e-4])
    cov[0, 7] = cov[7, 0] = 9e-3
    blocks, index = _block(cov, _sections(2, 102))
    named = CovarianceFinding("ls1_in_cross_block", "defect", "", CovarianceLocation(
        mf=33, mt=2, mt1=102, lb=5, ls=1))
    diagnosis, = diagnose(blocks, index, [named]).diagnoses
    assert diagnosis.family == "unexplained"
    assert "ls1_in_cross_block" in diagnosis.evidence["file_findings"][0]


def test_rows_with_covariances_and_no_variance_are_set_to_zero():
    cov = 0.01 * np.eye(8)
    cov[1, 1] = 0.0
    cov[1, 2] = cov[2, 1] = 0.002
    blocks, index = _block(cov, _sections(2, 102))
    diagnosis, = diagnose(blocks, index).diagnoses
    assert diagnosis.family == "covariance_without_variance"
    assert diagnosis.correction.steps[0].parameters == {"rows": [[1, 2]]}
    assert diagnosis.evidence["rows_per_component"] == {"MF33/MT2 (ZA 1001)": 1}
    assert diagnosis.evidence["components_without_variance"] == []


@pytest.mark.parametrize("bin_, expected", [
    (0, "cross_terms_in_resolved_range"),
    (1, "cross_terms_in_resolved_range"),  # the bin that starts at the top of the range
    (2, "unexplained"),
])
def test_the_resolved_range_reaches_the_next_point_of_the_grid(bin_, expected):
    cov = 0.01 * np.eye(8)
    cov[bin_, 4 + bin_] = cov[4 + bin_, bin_] = 0.03
    blocks, index = _block(cov, _sections(2, 102))
    assert _families(diagnose(blocks, index, resolved_upper=10.0)) == [expected]


def test_cross_terms_in_the_resolved_range_go_and_the_others_stay():
    cov = 0.01 * np.eye(8)
    cov[0, 7] = cov[7, 0] = 0.03
    cov[3, 6] = cov[6, 3] = 0.004
    blocks, index = _block(cov, _sections(2, 102))
    diagnosis, = diagnose(blocks, index, resolved_upper=5.0).diagnoses
    fixed = apply_steps(cov, diagnosis.correction.steps)
    assert fixed[0, 7] == 0.0 and fixed[3, 6] == 0.004
    assert diagnosis.confidence == "confirmed"
    every = apply_steps(cov, diagnosis.alternatives[0].steps)
    assert np.array_equal(every, 0.01 * np.eye(8))


def test_a_correlation_above_one_within_a_reaction_leaves_the_cause_open():
    cov = 0.01 * np.eye(8)
    cov[0, 7] = cov[7, 0] = 0.03
    cov[2, 3] = cov[3, 2] = 0.02
    blocks, index = _block(cov, _sections(2, 102))
    cross, rest = diagnose(blocks, index, resolved_upper=5.0).diagnoses
    assert (cross.family, cross.confidence) == ("cross_terms_in_resolved_range", "consistent")
    assert (rest.family, rest.confidence) == ("unexplained", "no cause")
    assert rest.correction is None


def test_the_sums_over_a_corrected_reaction_are_named_and_measured_with_weights():
    cov = 0.01 * np.eye(8)
    cov[0, 4] = cov[4, 0] = 0.03
    components = _sections(2, 102)
    blocks, index = _block(cov, components)
    named, = diagnose(blocks, index, resolved_upper=5.0, reactions=[1, 2, 102]).diagnoses
    assert named.evidence["derived_reactions"] == {"1": [2, 102]}
    assert not named.correction.impact.weighted
    weights = {components[0]: [1, 1, 1, 1], components[1]: [3, 0, 0, 0]}
    measured, = diagnose(blocks, index, resolved_upper=5.0, reactions=[1, 2, 102],
                         weights=weights).diagnoses
    total = next(s for s in measured.correction.impact.sums if s.name.startswith("MT1 "))
    assert total.stated_sd == pytest.approx(np.sqrt(0.04 + 0.09 + 6 * 0.03) / 7)
    assert total.corrected_sd == pytest.approx(np.sqrt(0.04 + 0.09) / 7)


def test_a_spectrum_whose_rows_do_not_sum_to_zero_is_renormalised():
    band = ComponentKey(94239, 35, 18, 0)
    p = np.array([0.1, 0.2, 0.3, 0.4])
    blocks, index = _block(np.diag([1e-4, 2e-4, 3e-4, 4e-4]), [band])
    bare, = diagnose(blocks, index).diagnoses
    assert (bare.family, bare.correction) == ("broken_sum_rule", None)
    diagnosis = diagnose(blocks, index, probabilities={band: 2 * p}).of("block")[0]
    fixed = apply_steps(blocks[0][1], diagnosis.correction.steps)
    j = np.eye(4) - np.outer(p, np.ones(4))
    assert np.allclose(fixed, j @ blocks[0][1] @ j.T, atol=1e-18)
    assert np.abs(fixed.sum(axis=1)).max() < 1e-18
    assert diagnosis.correction.impact.sum_rule_after < 1e-12


def test_a_relative_covariance_below_minus_one_keeps_its_variances():
    cov = 0.01 * np.eye(4)
    cov[:2, :2] = [[2.0, -1.5], [-1.5, 2.0]]
    blocks, index = _block(cov, _sections(102))
    diagnosis, = diagnose(blocks, index).diagnoses
    assert diagnosis.family == "below_log_domain"
    steps = diagnosis.correction.steps
    assert [s.remedy for s in steps][0] == "bounded_log"
    assert _drawn_eigenvalue(cov, steps) > -1e-12
    assert diagnosis.correction.impact.variance_change_max < 1e-12
    assert diagnosis.correction.impact.correlation_corrected == pytest.approx(
        np.expm1(-np.log(3.0)) / 2.0)
    assert "MT102" in diagnosis.alternatives[0].label


def test_a_valid_covariance_that_the_logarithm_breaks():
    # Fully correlated bins with different uncertainties: rank one as stated.
    sd = np.array([0.1, 0.5, 1.0, 2.0])
    cov = np.outer(sd, sd)
    blocks, index = _block(cov, _sections(102))
    diagnosis, = diagnose(blocks, index).diagnoses
    assert diagnosis.family == "log_transform"
    assert diagnosis.evidence["largest_sd"] == pytest.approx(2.0)
    assert _drawn_eigenvalue(cov, diagnosis.correction.steps) > -1e-12
    assert diagnosis.correction.impact.variance_change_max < 1e-12


def _means(component, lower, largest=None):
    lower = np.asarray(lower, dtype=float)
    return {component: MeanValues(lower, lower if largest is None else np.asarray(largest))}


def _indefinite():
    cov = 0.01 * np.eye(4)
    cov[1, :] = cov[:, 1] = 0.009
    cov[1, 1] = 0.01
    return cov


def test_a_legendre_bin_near_zero_that_breaks_the_block_is_masked():
    order = ComponentKey(92238, 34, 2, 6)
    blocks, index = _block(_indefinite(), [order])
    diagnosis, = diagnose(blocks, index, space="linear",
                          means=_means(order, [0.1, 1e-7, 0.1, 0.1], [0.1, 1e-4, 0.1, 0.1])
                          ).diagnoses
    assert (diagnosis.family, diagnosis.confidence) == ("negligible_mean_value", "confirmed")
    fixed = apply_steps(blocks[0][1], diagnosis.correction.steps)
    assert np.array_equal(fixed, np.diag([0.01, 0.0, 0.01, 0.01]))
    assert diagnosis.evidence["largest_sd_given_up"] == pytest.approx(1e-5)
    impact = diagnosis.correction.impact
    assert (impact.n_rows_removed, impact.variance_change_max) == (1, 0.0)


def test_a_bin_that_is_large_beyond_its_edge_is_not_masked_by_default():
    order = ComponentKey(92238, 34, 2, 6)
    blocks, index = _block(_indefinite(), [order])
    near, rest = diagnose(blocks, index, space="linear",
                          means=_means(order, [0.1, 1e-7, 0.1, 0.1], [0.1, 0.05, 0.1, 0.1])
                          ).diagnoses
    assert (near.confidence, near.correction) == ("consistent", None)
    assert near.alternatives[0].steps[0].remedy == "zero_rows"
    assert rest.family == "unexplained"


def test_a_negligible_bin_of_a_usable_block_is_left_alone():
    order = ComponentKey(92238, 34, 2, 6)
    blocks, index = _block(0.01 * np.eye(4), [order])
    report = diagnose(blocks, index, space="linear", means=_means(order, [0.1, 1e-7, 0.1, 0.1]))
    assert report.diagnoses == ()
    assert not any("almost zero" in text for text in report.not_checked)


def test_a_negligible_cross_section_is_consistent_and_never_proof():
    component, = _sections(16)
    blocks, index = _block(_indefinite(), [component])
    diagnosis, = diagnose(blocks, index, means=_means(component, [1.0, 1e-10, 1.0, 1.0])
                          ).diagnoses
    assert (diagnosis.family, diagnosis.confidence) == ("negligible_mean_value", "consistent")
    unknown = diagnose(blocks, index, means=_means(component, [1.0, np.nan, 1.0, 1.0]))
    assert _families(unknown) == ["unexplained"]
    assert any("not every mean value" in text for text in unknown.not_checked)


def _spectrum_free_correlation(n, rank):
    factors = np.random.default_rng(3).normal(size=(n, rank))
    cov = factors @ factors.T
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def test_correlations_rounded_to_a_lattice_are_rounding():
    n = 40
    rho = np.round(_spectrum_free_correlation(n, 3), 3)
    assert np.linalg.eigvalsh(rho)[0] < -1e-3
    blocks, index = _block(1e-4 * rho, _sections(102), np.arange(1.0, n + 2.0))
    diagnosis, = diagnose(blocks, index).diagnoses
    assert diagnosis.family == "rounding"
    assert diagnosis.evidence["rho_quantum"] == 1e-3
    assert [s.remedy for s in diagnosis.correction.steps] == ["clip"]


def test_a_large_variance_elsewhere_does_not_pass_a_defect_as_rounding():
    cov = 1e-4 * np.array([[1.0, 0.9, -0.9, 0.0], [0.9, 1.0, 0.9, 0.0],
                           [-0.9, 0.9, 1.0, 0.0], [0.0, 0.0, 0.0, 1e9]])
    blocks, index = _block(cov, _sections(102))
    diagnosis = diagnose(blocks, index).diagnoses[0]
    assert diagnosis.family == "unexplained"


def test_what_is_not_finite_or_negative_has_no_correction():
    cov = 0.01 * np.eye(4)
    cov[1, 1] = -0.01
    negative, = diagnose(*_block(cov, _sections(102))).diagnoses
    assert (negative.family, negative.evidence["n_negative_variances"]) == ("unexplained", 1)
    assert [a.steps for a in negative.alternatives] == [()]
    cov[1, 1] = np.nan
    broken, = diagnose(*_block(cov, _sections(102))).diagnoses
    assert broken.evidence["n_not_finite"] == 1


def test_a_block_over_the_limit_is_reported_as_not_checked():
    report = diagnose(*_block(0.01 * np.eye(8), _sections(2, 102)), max_order=7)
    assert report.diagnoses == ()
    assert any(text.startswith("block: 8 rows") for text in report.not_checked)


def test_a_report_survives_its_json(tmp_path):
    cov = 0.01 * np.eye(8)
    cov[0, 4] = cov[4, 0] = 0.03
    cov[2, 3] = cov[3, 2] = 0.02
    report = diagnose(*_block(cov, _sections(2, 102)), resolved_upper=5.0)
    assert len(report.diagnoses) == 2
    assert DiagnosisReport.read(report.write(tmp_path / "diagnosis.json")) == report
    with pytest.raises(ValueError, match="version"):
        DiagnosisReport.from_dict({"version": 2, "diagnoses": []})


def test_a_correction_says_whether_a_plan_can_run_it():
    assert Correction("", (PlanStep("b", "clip"),)).appliable
    assert not Correction("", (PlanStep("b", "zero_rows", {"rows": [[0, 1]]}),)).appliable
    assert not Correction("leave MT102 out").appliable


def _diagnose_tape(path, request, checks=True, **options):
    from kika.endf import read_endf
    from kika.endf.model_adapter.covariances import decodeCovarianceSuite

    endf = read_endf(str(path))
    suite, _ = decodeCovarianceSuite(endf, checks=checks)
    blocks, index = assembleRequest(collectEntries(suite, request),
                                    domains=componentDomains(suite, request))
    return diagnose(blocks, index, block_findings(suite, index),
                    means=mean_values(endf, index),
                    probabilities=band_probabilities(endf, index), **options)


def test_neon_20_stores_its_cross_order_blocks_as_triangles():
    tape = Path(__file__).resolve().parents[2] / "endf/tests/data/micro_ne20_covcheck.endf"
    report = _diagnose_tape(tape, {34: [2]})
    assert _families(report) == ["triangle_in_cross_block", "log_transform"]
    assert report.diagnoses[0].evidence["rho_max"] == pytest.approx(4.63, abs=0.01)
    assert report.diagnoses[0].evidence["rho_max_after"] <= 1.0


def test_a_file_that_was_not_checked_says_so():
    tape = Path(__file__).resolve().parents[2] / "endf/tests/data/micro_ne20_covcheck.endf"
    unchecked = _diagnose_tape(tape, {34: [2]}, checks=False)
    assert "triangle_in_cross_block" not in _families(unchecked)
    assert any("the file was not checked" in text for text in unchecked.not_checked)
    checked = _diagnose_tape(tape, {34: [2]})
    assert not any("the file was not checked" in text for text in checked.not_checked)


@pytest.mark.tape
def test_iron_56_capture_has_two_bins_no_pair_of_positive_factors_gives(fe56_b81_tape):
    rounding, below = _diagnose_tape(fe56_b81_tape, {33: [102]}).diagnoses
    assert (rounding.family, rounding.correction) == ("rounding", None)
    assert (below.family, below.evidence["n"]) == ("below_log_domain", 1)
    impact = below.correction.impact
    assert impact.variance_change_max < 1e-9
    assert impact.correlation_stated == pytest.approx(-0.96, abs=0.01)
    assert impact.correlation_corrected == pytest.approx(-0.31, abs=0.01)
    whole, pair = impact.sums
    assert (whole.stated_sd, whole.corrected_sd) == pytest.approx((0.071, 0.071), abs=1e-3)
    assert (pair.stated_sd, pair.corrected_sd) == pytest.approx((0.30, 0.88), abs=0.01)


@pytest.mark.tape
def test_uranium_238_has_stored_triangles_and_one_bin_near_zero(u238_tape):
    report = _diagnose_tape(u238_tape, {34: [2]}, space="linear")
    assert _families(report) == ["triangle_in_cross_block", "covariance_without_variance",
                                 "negligible_mean_value"]
    triangles, _no_variance, near_zero = report.diagnoses
    assert triangles.evidence["rho_max"] == pytest.approx(4.81, abs=0.01)
    assert triangles.evidence["rho_max_after"] == pytest.approx(1.478, abs=1e-3)
    assert (near_zero.confidence, near_zero.evidence["n_rows"]) == ("confirmed", 1)
    assert near_zero.evidence["largest_sd_given_up"] == pytest.approx(5e-5, rel=0.05)


@pytest.mark.tape
def test_plutonium_239_spectra_are_rounding_except_the_first_band(pu239_b81_tape):
    first, *others = _diagnose_tape(pu239_b81_tape, {35: [18]}).diagnoses
    assert first.family == "broken_sum_rule"
    assert first.correction.impact.sum_rule_after < 1e-12
    assert len(others) == 6 and {d.family for d in others} == {"rounding"}
    # The largest changes, up to 5 %, are in groups with 1e-13 of the largest variance.
    assert max(d.correction.impact.variance_change_max for d in others) < 0.002
    assert max(d.correction.impact.negligible_variance_change_max for d in others) > 0.01
