"""The corrections a diagnosis proposes run as the steps of a plan."""
from __future__ import annotations

from functools import partial
from pathlib import Path

import json

import numpy as np
import pytest

from kika.cov.conditioning import ConditioningPlan, PlanStep
from kika.endf import read_endf
from kika.sampling import model_perturbation
from kika.sampling.core import LogDomainError
from kika.sampling.diagnosis import apply_steps, band_probabilities, diagnose
from kika.sampling.model_perturbation import perturbFromModel
from kika.sampling.multigroup_draw import draw_relative_factors
from kika.sampling.run_report import PerturbationReport

perturbFromModel = partial(perturbFromModel, resonanceRegion="evaluated", seed=20261222)

DATA = Path(__file__).resolve().parents[2] / "endf" / "tests" / "data"
TAPE = str(DATA / "micro_fe56_xs_and_angular.endf")
XS, ANGULAR = {33: None}, {34: {"mt": [2], "index": [1, 2, 3]}}


class _Captured(Exception):
    pass


def _blocks(tape, request, **options):
    """The blocks as the file states them, in the space they are drawn in, and their index."""
    box = {}

    def capture(blocks, index, *_args, stated=None, **_kwargs):
        box.update(drawn=blocks, index=index,
                   stated=[(k, (stated or {}).get(k, m)) for k, m in blocks])
        raise _Captured

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_perturbation, "_condition", capture)
        with pytest.raises(_Captured):
            perturbFromModel(tape, request, 1, **options)
    return box["stated"], box["drawn"], box["index"]


def _drawn(tape, request, n, plan, **options):
    """The run and the blocks it drew from."""
    conditioned = {}
    original = model_perturbation._condition

    def record(*args, **kwargs):
        out = original(*args, **kwargs)
        conditioned.update(out[0])
        return out

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(model_perturbation, "_condition", record)
        run = perturbFromModel(tape, request, n, conditioningPlan=plan, **options)
    return run, conditioned


def _factors(run):
    first = run.samples[0]["set"]
    return {c: np.array([s["set"].factors[c] for s in run.samples]) for c in first.components()}


def _plan_of(report):
    return ConditioningPlan(steps=tuple(
        step for d in report.diagnoses if d.correction for step in d.correction.steps))


@pytest.fixture
def below_minus_one(monkeypatch):
    """Rows 0 and 1 of the first MF33 block get a relative covariance of -2."""
    assemble = model_perturbation.assembleRequest

    def with_a_negative_entry(*args, **kwargs):
        blocks, index = assemble(*args, **kwargs)
        key, matrix = blocks[0]
        matrix = np.array(matrix, dtype=float)
        matrix[0, 1] = matrix[1, 0] = -2.0
        return [(key, matrix), *blocks[1:]], index

    monkeypatch.setattr(model_perturbation, "assembleRequest", with_a_negative_entry)


def test_a_bounded_entry_is_drawn_and_the_report_says_so(below_minus_one, tmp_path):
    _stated, _matrices, index = _blocks(TAPE, XS)
    key = next(iter(index))
    plan = ConditioningPlan(steps=(PlanStep(key, "bounded_log"), PlanStep(key, "clip_rescale")))
    run, conditioned = _drawn(TAPE, XS, 2, plan, outputDir=tmp_path)
    assert np.isfinite(conditioned[key]).all()
    assert all((f > 0).all() for f in _factors(run).values())
    finding = next(f for f in PerturbationReport.read(tmp_path).to_dict()["findings"]
                   if f["title"] == "The covariance was repaired before the draw")
    assert "plan passed to the run" in str(finding)
    assert "too negative for a positive quantity" in str(finding)


def test_a_projection_ahead_of_the_bound_is_refused(below_minus_one):
    _stated, _matrices, index = _blocks(TAPE, XS)
    key = next(iter(index))
    plan = ConditioningPlan(steps=(PlanStep(key, "clip"), PlanStep(key, "bounded_log")))
    with pytest.raises(ValueError, match="relative covariance -2"):
        perturbFromModel(TAPE, XS, 1, conditioningPlan=plan)


def test_the_logarithm_is_bounded_only_where_there_is_one():
    _stated, _matrices, index = _blocks(TAPE, ANGULAR, space="linear")
    plan = ConditioningPlan(steps=(PlanStep(next(iter(index)), "bounded_log"),))
    with pytest.raises(ValueError, match="not drawn in log space"):
        perturbFromModel(TAPE, ANGULAR, 1, space="linear", conditioningPlan=plan)


def test_a_removed_row_is_not_perturbed_at_all(tmp_path):
    _stated, _matrices, index = _blocks(TAPE, ANGULAR)
    (key, meta), = index.items()
    row = meta["stride"] + 1
    plan = ConditioningPlan(steps=(PlanStep(key, "zero_rows", {"rows": [[row, row + 1]]}),))
    run, _conditioned = _drawn(TAPE, ANGULAR, 4, plan, outputDir=tmp_path)
    factors = _factors(run)[meta["components"][1]]
    assert (factors[:, 1] == 1.0).all()
    assert not (factors[:, 0] == 1.0).all()
    assert run.conditioning[0]["n_rows_removed"] == 1
    assert "1 bin no longer perturbed" in str(PerturbationReport.read(tmp_path).to_dict())


def test_only_a_spectrum_has_a_sum_rule_to_restore():
    _stated, matrices, index = _blocks(TAPE, ANGULAR)
    (key, matrix), = matrices
    plan = ConditioningPlan(steps=(PlanStep(
        key, "restore_sum_rule", {"probabilities": [1.0] * len(matrix)}),))
    with pytest.raises(ValueError, match="not a fission-spectrum"):
        perturbFromModel(TAPE, ANGULAR, 1, conditioningPlan=plan)


def test_a_multigroup_draw_takes_the_same_bound():
    matrix = np.array([[2.0, -1.5, 0.0], [-1.5, 2.0, 0.0], [0.0, 0.0, 0.1]])
    options = dict(key="k", pairs=[(26056, 102)], stride=3, bins=[1.0, 2.0, 3.0, 4.0], seed=1,
                   max_relative_std=None, verbose=False)
    with pytest.raises(LogDomainError):
        draw_relative_factors(matrix, 8, **options)
    plan = ConditioningPlan(steps=(PlanStep("k", "bounded_log"),))
    factors, _info = draw_relative_factors(matrix, 8, plan=plan, **options)
    assert (factors > 0).all()


@pytest.mark.tape
def test_iron_56_capture_is_drawn_with_the_correction_of_its_diagnosis(fe56_b81_tape):
    request = {33: [102]}
    stated, matrices, index = _blocks(fe56_b81_tape, request)
    plan = _plan_of(diagnose(stated, index))
    run, conditioned = _drawn(fe56_b81_tape, request, 8, plan)
    for key, matrix in matrices:
        np.testing.assert_array_equal(conditioned[key], apply_steps(matrix, plan.steps_for(key)))
    again, _ = _drawn(fe56_b81_tape, request, 8, json.loads(json.dumps(plan.to_dict())))
    for component, factors in _factors(run).items():
        assert (factors > 0).all()
        np.testing.assert_array_equal(factors, _factors(again)[component])


@pytest.mark.tape
def test_plutonium_239_spectrum_is_judged_with_its_sum_rule_restored(pu239_b81_tape):
    request = {35: [18]}
    stated, _matrices, index = _blocks(pu239_b81_tape, request)
    probabilities = band_probabilities(read_endf(pu239_b81_tape), index)
    plan = _plan_of(diagnose(stated, index, probabilities=probabilities))
    restored = [s for s in plan.steps if s.remedy == "restore_sum_rule"]
    assert len(restored) == 1
    run, _conditioned = _drawn(pu239_b81_tape, request, 8, plan)
    first = next(d for key, d in run.diagnostics.items() if plan.steps_for(key) == tuple(restored))
    assert first["row_sum_residual"] < 1e-12 and first["passes_spectral_gate"]

    masked = PlanStep(restored[0].key, "zero_rows", {"rows": [[0, 1]]})
    with pytest.raises(ValueError, match="sum rule"):
        perturbFromModel(pu239_b81_tape, request, 1,
                         conditioningPlan=ConditioningPlan(steps=(restored[0], masked)))
    with pytest.raises(ValueError, match="ahead of the projection"):
        perturbFromModel(pu239_b81_tape, request, 1, conditioningPlan=ConditioningPlan(
            steps=(PlanStep(restored[0].key, "clip"), restored[0])))
    perturbFromModel(pu239_b81_tape, request, 1,
                     conditioningPlan=ConditioningPlan(steps=(masked, restored[0])))
