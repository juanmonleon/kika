"""``perturbFromModel(covarianceSource=)`` with a COVFIL, COVERX or BOXER matrix.

The factors are on the groups of the matrix, so that the samples can be compared with a
sandwich-formula calculation made with that matrix and its sensitivities.
"""
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import kika
from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.nuclear_data.model import EVAL_LABEL
from kika.sampling.model_perturbation import _crossSectionStarts, perturbFromModel
from kika.sampling.processed_perturbation import groupCovarianceSuite

# The micro-tapes are cut section by section: see test_covariance_can_come_from_another_file.
perturbFromModel = partial(perturbFromModel, resonanceRegion="evaluated")

DATA = Path(__file__).resolve().parents[2] / "endf" / "tests" / "data"
FE56 = DATA / "micro_fe56_xs_and_angular.endf"
EDGES = [1.0e-5, 1.0, 1.0e5, 1.0e6, 5.0e6, 2.0e7]
NEAR = np.exp(-np.abs(np.subtract.outer(range(5), range(5))))


def matrix(deviation, za=26056):
    out = CrossSectionCovariance(num_groups=5, energy_grid=list(EDGES))
    for mt, sd in deviation.items():
        out.add_matrix(za, mt, za, mt, sd * sd * NEAR, is_relative=True)
    return out


@pytest.fixture(scope="module")
def evaluations(tmp_path_factory):
    path = tmp_path_factory.mktemp("gnds") / "fe56.gnds.xml"
    kika.write(kika.read(str(FE56)), str(path), format="gnds")
    return {"endf": FE56, "gnds": path}


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("matrices")
    for kind in ("covfil", "coverx", "boxer"):
        getattr(matrix({2: 0.05}), f"to_{kind}")(folder / f"fe56.{kind}")
    matrix({2: 0.05}, za=92235).to_covfil(folder / "u235.covfil")
    matrix({2: 0.05, 16: 0.1}).to_covfil(folder / "with16.covfil")
    return folder


def factors(run, sample=0, mf=33):
    return {c.mt if mf == 33 else (c.mt, c.index): np.asarray(v)
            for c, v in run.samples[sample]["set"].factors.items() if c.mf == mf}


@pytest.mark.parametrize("fmt", ["endf", "gnds"])
def test_every_format_gives_one_factor_per_group(evaluations, files, fmt):
    runs = [perturbFromModel(evaluations[fmt], {33: None}, 3, seed=4, dryRun=True,
                             covarianceSource=files / f"fe56.{kind}")
            for kind in ("covfil", "coverx", "boxer")]
    for run in runs:
        component, = run.samples[0]["set"].factors
        np.testing.assert_allclose(run.samples[0]["set"].binEdges[component], EDGES, rtol=1e-6)
        for number in range(3):
            np.testing.assert_allclose(factors(run, number)[2], factors(runs[0], number)[2],
                                       rtol=1e-4)


def test_the_samples_have_the_covariance_of_the_matrix(files):
    run = perturbFromModel(FE56, {33: None}, 256, seed=4, dryRun=True,
                           covarianceSource=files / "fe56.covfil")
    drawn = np.array([factors(run, i)[2] for i in range(256)])
    np.testing.assert_allclose(np.cov(drawn.T), 0.05 ** 2 * NEAR, atol=4e-4)


@pytest.mark.parametrize("fmt", ["endf", "gnds"])
def test_each_group_of_the_cross_section_moves_by_its_factor(evaluations, files, tmp_path, fmt):
    run = perturbFromModel(evaluations[fmt], {33: None}, 1, seed=4, outputDir=tmp_path,
                           formats=("gnds",), covarianceSource=files / "fe56.coverx")
    before, after = (kika.read(str(p)).reactionByENDF_MT(2).crossSection
                     for p in (evaluations[fmt], run.paths("gnds")[0]))
    def above1MeV(section):
        form = list(section.forms.values())[-1]
        form = form.background.fastRegion if hasattr(form, "background") else form
        return np.array([form.evaluate(e) for e in (1.5e6, 1.0e7)])

    np.testing.assert_allclose(above1MeV(after), above1MeV(before) * factors(run)[2][3:], rtol=1e-5)
    assert "5 groups" in (tmp_path / "report.html").read_text()


def test_the_angular_covariance_is_still_the_evaluations(files):
    request = {33: None, 34: {"mt": [2], "index": [1, 2]}}
    own = perturbFromModel(FE56, {34: request[34]}, 1, seed=4, dryRun=True)
    run = perturbFromModel(FE56, request, 1, seed=4, dryRun=True,
                           covarianceSource=files / "fe56.covfil")
    assert factors(run)[2].size == 5
    assert ({k: v.size for k, v in factors(run, mf=34).items()}
            == {k: v.size for k, v in factors(own, mf=34).items()})


def test_the_run_says_where_the_covariance_comes_from(files):
    run = perturbFromModel(FE56, {33: None}, 1, seed=4, dryRun=True,
                           covarianceSource=files / "fe56.boxer")
    said = [e.message for e in run.log.problems() if "cross sections is taken from" in e.message]
    assert said and "BOXER, 5 groups" in said[0]


def test_a_reaction_the_evaluation_lacks_is_left_out_with_a_note(files):
    run = perturbFromModel(FE56, {33: None}, 1, seed=4, dryRun=True,
                           covarianceSource=files / "with16.covfil")
    assert list(factors(run)) == [2]
    assert any("MT16 of with16.covfil is not perturbed" in e.message for e in run.log.events)
    with pytest.raises(ValueError, match=r"no section matching mt=\[16\]"):
        perturbFromModel(FE56, {33: [16]}, 1, seed=4, dryRun=True,
                         covarianceSource=files / "with16.covfil")


@pytest.mark.parametrize("fmt", ["endf", "gnds"])
def test_another_nuclides_matrix_is_refused(evaluations, files, fmt):
    with pytest.raises(ValueError, match="it is for 92235"):
        perturbFromModel(evaluations[fmt], {33: None}, 1, seed=4, dryRun=True,
                         covarianceSource=files / "u235.covfil")


def test_neutrons_per_fission_are_not_a_cross_section(tmp_path):
    path = tmp_path / "u235.covfil"
    matrix({18: 0.02, 452: 0.01}, za=92235).to_covfil(path)
    suite, found = groupCovarianceSuite(path, 92235, {1, 2, 18, 102})
    assert found["reactions"] == [18] and found["leftOut"] == [452]
    assert len(suite) == 1


def test_a_matrix_of_the_ground_state_warns_for_an_isomer(tmp_path):
    path = tmp_path / "am242.covfil"
    matrix({18: 0.02}, za=95242).to_covfil(path)
    _suite, found = groupCovarianceSuite(path, 95242, {18}, isomer=1)
    assert "isomer" in found["warning"]


def test_an_inflated_group_is_brought_back_and_an_untouched_draw_is_possible(tmp_path):
    wide = matrix({2: 0.05})
    wide.matrices[0] = np.array(wide.matrices[0])
    wide.matrices[0][4, :] *= 80.0
    wide.matrices[0][:, 4] *= 80.0
    path = tmp_path / "wide.covfil"
    wide.to_covfil(path)
    run = perturbFromModel(FE56, {33: None}, 1, seed=4, outputDir=tmp_path / "out", dryRun=True,
                           covarianceSource=path)
    assert run.conditioningPlan.steps[0].remedy.startswith(("rescale", "cap"))
    asStated = perturbFromModel(FE56, {33: None}, 1, seed=4, dryRun=True, covarianceSource=path,
                                conditioningPlan=False)
    assert asStated.conditioningPlan is None


def test_where_a_reaction_opens():
    suite = kika.read(str(DATA / "micro_be9_mf6.endf"))
    starts = _crossSectionStarts(suite, [2, 16], background=False)
    form = suite.reactionByENDF_MT(16).crossSection[EVAL_LABEL]
    assert starts == {16: pytest.approx(form.domainMin)}
