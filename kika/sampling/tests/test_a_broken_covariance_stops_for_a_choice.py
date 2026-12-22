"""A defect that changes the draw stops the run, and the choice about it is kept in the plan."""
from __future__ import annotations

import dataclasses
import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from kika.cov.conditioning import ConditioningPlan, PlanStep
from kika.sampling import _corrections, model_perturbation
from kika.sampling.diagnosis import Correction, Diagnosis, DiagnosisReport
from kika.sampling.errors import BrokenCovarianceError, LogDomainError
from kika.sampling.model_perturbation import perturbFromModel
from kika.sampling.run_report import PerturbationReport

perturbFromModel = partial(perturbFromModel, resonanceRegion="evaluated", seed=20261222)

DATA = Path(__file__).resolve().parents[2] / "endf" / "tests" / "data"
TAPE = str(DATA / "micro_fe56_xs_and_angular.endf")
#: Its MF34 joint has negative eigenvalues that nothing explains; its MF33 is clean.
REQUEST = {33: None, 34: {"mt": [2], "index": [1, 2, 3]}}
NE20 = str(DATA / "micro_ne20_covcheck.endf")
ANGULAR = {34: [2]}


def _factors(run):
    first = run.samples[0]["set"]
    return {c: np.array([s["set"].factors[c] for s in run.samples]) for c in first.components()}


def _assert_same(one, other):
    one, other = _factors(one), _factors(other)
    for component in one:
        np.testing.assert_array_equal(one[component], other[component])


@pytest.fixture
def changed_block(monkeypatch):
    """A function that edits the first MF33 block of every run made afterwards."""
    assemble = model_perturbation.assembleRequest

    def install(edit):
        def edited(*args, **kwargs):
            blocks, index = assemble(*args, **kwargs)
            out = []
            for key, matrix in blocks:
                if index[key]["components"][0].mf == 33:
                    matrix = np.array(matrix, dtype=float)
                    edit(matrix)
                out.append((key, matrix))
            return out, index
        monkeypatch.setattr(model_perturbation, "assembleRequest", edited)
    return install


def test_the_run_stops_and_leaves_the_diagnosis_and_a_plan_that_draws(tmp_path):
    with pytest.raises(BrokenCovarianceError) as stopped:
        perturbFromModel(TAPE, REQUEST, 2, outputDir=tmp_path / "stop")
    folder = tmp_path / "stop"
    assert sorted(p.name for p in folder.iterdir()) == [
        "conditioning_plan.json", "covariance_diagnosis.json", "report.html", "run.log.jsonl"]
    assert "corrections=" in str(stopped.value) and "unexplained" in str(stopped.value)
    assert DiagnosisReport.read(folder / "covariance_diagnosis.json") == stopped.value.diagnosis
    assert ConditioningPlan.read(folder / "conditioning_plan.json").to_dict() == \
        stopped.value.plan.to_dict()

    proposal = perturbFromModel(TAPE, REQUEST, 2,
                                conditioningPlan=folder / "conditioning_plan.json")
    _assert_same(proposal, perturbFromModel(TAPE, REQUEST, 2, corrections="proposed"))


def test_a_stop_without_a_folder_carries_the_plan(tmp_path):
    with pytest.raises(BrokenCovarianceError) as stopped:
        perturbFromModel(TAPE, REQUEST, 2, dryRun=True)
    assert "conditioning_plan.json" not in str(stopped.value)
    perturbFromModel(TAPE, REQUEST, 2, dryRun=True, conditioningPlan=stopped.value.plan)


def test_the_report_of_a_stop_says_how_to_go_on(tmp_path):
    with pytest.raises(BrokenCovarianceError):
        perturbFromModel(TAPE, REQUEST, 2, outputDir=tmp_path)
    report = PerturbationReport.read(tmp_path)
    failure = report.to_dict()["failure"]
    assert failure["stage"] == "inspected"
    text = " ".join(b["message"] for b in failure["blocking"])
    assert "unexplained" in text and "proposed: clip_rescale" in text
    titles = [f["title"] for f in failure["fixes"]]
    assert titles[0] == "Take the correction proposed" and "Draw without correcting" in titles
    assert "corrections=&#x27;proposed&#x27;" in report.to_html()


@pytest.mark.parametrize("choice, remedy", [("proposed", "clip_rescale"), ("stated", "clip")])
def test_one_choice_can_be_made_for_all_a_cause_or_a_block(tmp_path, choice, remedy):
    everything = perturbFromModel(TAPE, REQUEST, 2, corrections=choice, outputDir=tmp_path)
    broken = next(k for k in everything.index if k[1] == "MF34")
    assert [(s.remedy, s.family, s.chosen_by) for s in everything.conditioningPlan.steps] == [
        ("none", "", "default"), (remedy, "unexplained", "user")]
    _assert_same(everything, perturbFromModel(TAPE, REQUEST, 2,
                                              corrections={"unexplained": choice}))
    _assert_same(everything, perturbFromModel(TAPE, REQUEST, 2, corrections={broken: choice}))

    again = perturbFromModel(TAPE, REQUEST, 2,
                             conditioningPlan=str(tmp_path / "conditioning_plan.json"))
    _assert_same(everything, again)
    assert everything.conditioningMode == "chosen" and again.conditioningMode == "explicit"
    assert again.conditioningPlan.steps[1].chosen_by == "user"


def test_a_block_goes_before_a_cause():
    run = perturbFromModel(TAPE, REQUEST, 1, corrections={"unexplained": "stated"})
    broken = next(k for k in run.index if k[1] == "MF34")
    run = perturbFromModel(TAPE, REQUEST, 1,
                           corrections={"unexplained": "stated", broken: "proposed"})
    assert run.conditioningPlan.steps_for(broken)[0].remedy == "clip_rescale"


def test_the_report_tells_what_was_chosen_from_what_was_not(tmp_path):
    perturbFromModel(NE20, ANGULAR, 2, outputDir=tmp_path, dryRun=True, corrections={
        "triangle_in_cross_block": "proposed", "covariance_without_variance": "proposed",
        "negligible_mean_value": "proposed", "unexplained": "proposed"})
    data = PerturbationReport.read(tmp_path).to_dict()
    assert any("as chosen for this run" in line and "triangle_in_cross_block" in line
               for line in data["drawing"])
    items = next(f for f in data["findings"] if f["code"] == "covariance_repaired")["items"]
    assert items[0].startswith("Chosen by the user. ")
    assert any(", in all: " in item for item in items)
    metadata = json.loads((tmp_path / "run_metadata.json").read_text("utf-8"))
    assert "triangle_in_cross_block" in {
        d["family"] for d in metadata["conditioning"]["defects"]}


def test_a_defect_left_without_a_choice_still_stops():
    with pytest.raises(BrokenCovarianceError) as stopped:
        perturbFromModel(NE20, ANGULAR, 1, corrections={"unexplained": "proposed"})
    assert "triangle_in_cross_block" in str(stopped.value)


def test_a_clean_covariance_does_not_stop():
    run = perturbFromModel(TAPE, {33: None}, 1)
    assert run.conditioningMode == "auto"
    _assert_same(run, perturbFromModel(TAPE, {33: None}, 1, corrections="proposed"))


def test_drawing_as_stated_does_not_exist_below_minus_one(changed_block):
    def edit(matrix):
        matrix[0, 1] = matrix[1, 0] = -2.0
    changed_block(edit)
    with pytest.raises(BrokenCovarianceError, match="below_log_domain"):
        perturbFromModel(TAPE, {33: None}, 1, corrections="stated")
    run = perturbFromModel(TAPE, {33: None}, 1, corrections="proposed")
    first = run.conditioningPlan.steps[0]
    assert (first.remedy, first.family) == ("bounded_log", "below_log_domain")
    assert all((f > 0).all() for f in _factors(run).values())


def test_the_logarithm_of_a_sound_covariance_keeps_its_variances_and_warns(changed_block):
    sd = np.array([0.2, 1.0, 2.0])

    def edit(matrix):
        matrix[:] = np.outer(sd, sd)
    changed_block(edit)
    run = perturbFromModel(TAPE, {33: None}, 1)
    (step,) = run.conditioningPlan.steps
    assert (step.remedy, step.family, step.chosen_by) == ("clip_rescale", "log_transform",
                                                          "default")
    (warned,) = [e for e in run.log.problems() if e.payload.get("code") == "log_transform"]
    assert "variances up to 0.00%" in warned.message
    stated = perturbFromModel(TAPE, {33: None}, 1, corrections="stated")
    assert stated.conditioningPlan.steps[0].remedy == "clip"


@pytest.mark.parametrize("value", [-0.01, np.nan])
def test_nothing_draws_a_negative_or_missing_variance(changed_block, tmp_path, value):
    def edit(matrix):
        matrix[0, 0] = value
    changed_block(edit)
    for choice in (None, *_corrections.CHOICES):
        with pytest.raises(BrokenCovarianceError, match="no correction for MF33"):
            perturbFromModel(TAPE, {33: None}, 1, corrections=choice, outputDir=tmp_path)
    with pytest.raises(ValueError, match="has no correction for"):
        perturbFromModel(TAPE, {33: None}, 1,
                         conditioningPlan=tmp_path / "conditioning_plan.json")


def test_a_plan_of_another_covariance_or_space_is_refused(changed_block, tmp_path):
    written = perturbFromModel(TAPE, REQUEST, 1, corrections="proposed").conditioningPlan
    with pytest.raises(ValueError, match="drawn in log space, and this run draws it in linear"):
        perturbFromModel(TAPE, REQUEST, 1, space={34: "linear"}, conditioningPlan=written)

    def edit(matrix):
        matrix *= 1.1
    changed_block(edit)
    with pytest.raises(ValueError, match="made for another covariance"):
        perturbFromModel(TAPE, REQUEST, 1, conditioningPlan=written)


def test_a_plan_without_fingerprints_is_applied_and_the_log_says_so():
    written = perturbFromModel(TAPE, REQUEST, 1, corrections="stated")
    old = {**written.conditioningPlan.to_dict(), "version": 1}
    del old["blocks"]
    run = perturbFromModel(TAPE, REQUEST, 1, conditioningPlan=old)
    _assert_same(written, run)
    assert any(e.payload.get("code") == "plan_not_verified" for e in run.log.of("inspected"))


def test_a_choice_that_means_nothing_is_refused():
    for bad, error in (("fix", ValueError), ({"nothing": "stated"}, ValueError), (3, TypeError),
                       ({"unexplained": "alternative-ish"}, ValueError)):
        with pytest.raises(error):
            perturbFromModel(TAPE, REQUEST, 1, corrections=bad)
    with pytest.raises(ValueError, match="pass one of them"):
        perturbFromModel(TAPE, REQUEST, 1, corrections="stated", conditioningPlan=False)


def _impact(**changes):
    from kika.cov.impact import measure_impact

    return dataclasses.replace(measure_impact(np.eye(2), np.eye(2)), **changes)


@pytest.mark.parametrize("family, changes, expected", [
    ("unexplained", {}, False),
    ("unexplained", {"variance_change_max": 0.0099, "correlation_change_max": 0.0099}, False),
    ("unexplained", {"variance_change_max": 0.0101}, True),
    ("unexplained", {"correlation_change_max": 0.0101}, True),
    ("negligible_mean_value", {"n_rows_removed": 1}, True),
    ("cross_terms_in_resolved_range", {"removed_correlation_max": 0.02}, True),
    ("covariance_without_variance", {}, True),
    ("log_transform", {"correlation_change_max": 0.6}, False),
    ("rounding", {"variance_change_max": 0.02}, False),
])
def test_what_stops_is_what_changes_the_draw(family, changes, expected):
    correction = Correction("x", (PlanStep("b", "clip"),), _impact(**changes))
    assert _corrections.stops(Diagnosis("b", family, "confirmed", "", {}, correction)) is expected


def test_a_correlation_above_one_stops_whatever_its_cause():
    for rho, expected in ((1.0 + 5e-5, False), (1.0 + 2e-4, True)):
        assert _corrections.stops(Diagnosis("b", "rounding", "confirmed", "",
                                            {"rho_max": rho})) is expected


def test_the_sums_above_the_resolved_range_decide_the_recommendation():
    """Removing cross terms is recommended while the sum of the reactions barely moves."""
    from kika.sampling.joint_blocks import ComponentKey

    first, second = ComponentKey(1, 33, 51), ComponentKey(1, 33, 52)
    grid = np.array([1.0, 10.0, 100.0])
    meta = {"stride": 2, "components": [first, second], "widths": {first: 2, second: 2},
            "grids": {first: grid, second: grid}}
    stated = np.eye(4) * 0.04
    weights = {first: np.ones(2), second: np.ones(2)}
    for rho, small in ((0.05, True), (0.5, False)):
        coupled = stated.copy()
        coupled[1, 3] = coupled[3, 1] = 0.04 * rho
        changes = _corrections._sum_changes(coupled, stated, meta, weights, 10.0)
        assert changes and (max(changes) < 0.10) is small
        assert changes[0] == pytest.approx(1 - 1 / np.sqrt(1 + rho))


def test_the_refusals_are_skipped_by_a_run_over_several_nuclides():
    from kika.sampling.errors import CovarianceFixError

    assert issubclass(BrokenCovarianceError, (CovarianceFixError,))
    assert issubclass(BrokenCovarianceError, ValueError) and issubclass(LogDomainError, ValueError)
