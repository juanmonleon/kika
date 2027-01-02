"""``sumPartials``: the caller says which partials the covariance of a sum moves."""
import json

import numpy as np
import pytest

from kika.sampling.cross_section_sums import (claimsReplacedBy, planCrossSectionSums,
                                              reactionLevels, resolveSumPartials)
from kika.sampling.processed_perturbation import inspectProcessed, perturbProcessed
from kika.sampling.tests.test_a_processed_file_is_perturbed_with_a_group_matrix import (
    H5, NEAR, factors, matrix)
from kika.sampling.tests.test_the_cross_section_sums_hold_on_a_realisation import (  # noqa: F401
    FE56_XS, _key, _sectionValues, fe56OnlyTotalCovariance, fe56WithTotalCovariance,
    perturbFromModel)

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

MF3 = {1, 2, 4, 51, 52, 53, 102}
SUMS = {1, 4}


def plan(claims, partials, **kwargs):
    return planCrossSectionSums({mt: _key(mt) for mt in claims}, MF3, SUMS,
                                partials=partials, **kwargs)


def controls(out):
    return {leaf: component.mt for leaf, component in out.leafControl.items()}


def test_all_the_levels_together_or_some_of_them():
    # MT51 has its own covariance; given to MT4 it moves with the others.
    assert controls(plan([4, 51], {})) == {51: 51}
    assert controls(plan([4], {4: (51, 52, 53)})) == {51: 4, 52: 4, 53: 4}
    assert controls(plan([4], {4: (52,)})) == {52: 4}
    some = plan([4, 51, 2], {4: (52,)})
    assert controls(some) == {2: 2, 51: 51, 52: 4}
    assert set(some.rederive) == {1, 4}
    # Not even "fill" moves a level that was left out, nor does a total above.
    assert controls(plan([1, 4], {4: (52,)}, mode="fill")) == {2: 1, 52: 4, 102: 1}


def test_a_lump_can_move_some_of_its_members():
    lumped = {851: (52, 53)}
    assert controls(plan([851], {}, lumped=lumped)) == {52: 851, 53: 851}
    assert controls(plan([851], {851: (53,)}, lumped=lumped)) == {53: 851}


def test_what_a_request_becomes():
    assert resolveSumPartials({4: None}, {4, 51}, MF3) == ({4: (51, 52, 53)}, [])
    partials, problems = resolveSumPartials({4: [51, 60], 103: None}, {4, 51}, MF3)
    assert partials == {4: (51,)}
    assert "MT60: not under MT4" in problems[0] and "MT103 states no covariance" in problems[1]
    with pytest.raises(ValueError, match="gives MT51 to both MT4 and MT1"):
        resolveSumPartials({4: [51], 1: [51]}, {1, 4}, MF3)
    assert claimsReplacedBy({4: (51, 52, 53)}, {2, 4, 51, 851}, MF3, SUMS, {851: (52, 53)}) == {51: 4, 851: 4}
    assert claimsReplacedBy({4: (51, 52)}, {4, 51, 851}, MF3, SUMS, {851: (52, 53)}) == {51: 4}


def test_what_moves_each_level():
    (inelastic,) = reactionLevels(MF3, {4, 51})
    assert inelastic == {"mt": 4, "stated": True, "levels": [
        {"mt": 51, "by": 51}, {"mt": 52, "by": 4}, {"mt": 53, "by": 4}]}
    (inelastic,) = reactionLevels(MF3, {851}, {851: (52, 53)})
    assert not inelastic["stated"] and [lv["by"] for lv in inelastic["levels"]] == [None, 851, 851]


def test_an_evaluation_moves_all_its_partials_by_the_sum(fe56WithTotalCovariance, tmp_path):  # noqa: F811
    """MF33 states MT1 and MT2; asked together, MT2 takes MT1's factor and not its own."""
    tape = fe56WithTotalCovariance
    run = perturbFromModel(str(tape), {33: None}, 1, seed=3, sumPartials={1: None},
                           outputDir=tmp_path, formats=("endf-delta",))
    assert {c.mt for c in run.samples[0]["set"].components()} == {1}
    energies = np.geomspace(1.0e6, 1.9e7, 400)
    old, new = ({mt: _sectionValues(path, mt, energies) for mt in (1, 2, 102)}
                for path in (tape, run.paths("endf-delta")[0]))
    np.testing.assert_allclose(new[2] / old[2], new[102] / old[102], rtol=3e-5)
    assert np.abs(new[2] / old[2] - 1).max() > 1e-4
    np.testing.assert_allclose(new[1] - old[1], new[2] + new[102] - old[2] - old[102],
                               atol=1e-5 * old[1].max())
    assert any("in place of the covariances MT2 have" in n and "assumption" in n for n in run.notes)
    meta = json.loads((tmp_path / "run_metadata.json").read_text(encoding="utf-8"))
    assert meta["sumBlocks"]["partials"] == {"1": [2, 102]}
    assert "moves all its parts" in (tmp_path / "report.html").read_text(encoding="utf-8")


@pytest.mark.parametrize("request_", [{33: [1]}, {33: [102]}, {33: [1, 102]}])
def test_an_evaluation_moves_one_partial_by_the_sum(fe56OnlyTotalCovariance, request_):  # noqa: F811
    run = perturbFromModel(str(fe56OnlyTotalCovariance), request_, 1, seed=3, dryRun=True,
                           sumPartials={1: [102]})
    moved = {c.mt: info for c, info in run.samples[0]["applied"].items()}
    assert set(moved) == {1, 102} and moved[102]["factor_from"] == 1


def test_a_partial_of_its_own_beside_one_of_the_sum(fe56WithTotalCovariance):  # noqa: F811
    run = perturbFromModel(str(fe56WithTotalCovariance), {33: [2]}, 1, seed=3, dryRun=True,
                           sumPartials={1: [102]})
    assert {c.mt for c in run.samples[0]["set"].components()} == {1, 2}
    moved = {c.mt: info.get("factor_from") for c, info in run.samples[0]["applied"].items()}
    assert moved == {1: None, 2: None, 102: 1}


def test_what_cannot_be_done_is_refused_or_noted():
    with pytest.raises(ValueError, match="MT1 states no covariance"):
        perturbFromModel(str(FE56_XS), {33: [2]}, 1, dryRun=True, sumPartials={1: None})
    run = perturbFromModel(str(FE56_XS), {33: [2]}, 1, dryRun=True, sumPartials={1: None},
                           onMissing="skip")
    assert any("MT1 states no covariance" in n for n in run.notes)
    for other in ({"sumBlocks": "never"}, {"crossSectionSums": False}):
        with pytest.raises(ValueError, match="rules out"):
            perturbFromModel(str(FE56_XS), {33: [2]}, 1, dryRun=True, sumPartials={1: None}, **other)


@pytest.fixture
def covfil(tmp_path):
    path = tmp_path / "fe56.covfil"
    matrix({4: 0.08, 51: 0.1, 102: 0.2}).to_covfil(path)
    return path


def test_a_processed_file_does_the_same(covfil):
    levels = next(f for f in inspectProcessed(H5, covfil)["levels"] if f["mt"] == 4)["levels"]
    by = {level["mt"]: level["by"] for level in levels}
    assert by.pop(51) == 51 and by and set(by.values()) == {4}

    def moved(run):
        return {c.mt for c in run.samples[0]["applied"]}

    together = perturbProcessed(H5, covfil, [4], 2, sumPartials={4: None})
    assert list(factors(together)) == [4] and {51, 91} <= moved(together)
    assert any("in place of the covariances MT51 have" in n for n in together.notes)
    one = perturbProcessed(H5, covfil, [4], 2, sumPartials={4: [91]})
    assert list(factors(one)) == [4] and moved(one) & {51, 52, 91} == {91}
    both = perturbProcessed(H5, covfil, [51, 102], 2, sumPartials={4: [91]})
    assert list(factors(both)) == [4, 51, 102]
    with pytest.raises(ValueError, match="MT103 states no covariance"):
        perturbProcessed(H5, covfil, None, 1, sumPartials={103: None})


def test_the_factor_of_the_sum_has_its_uncertainty(covfil):
    run = perturbProcessed(H5, covfil, [4], 512, sumPartials={4: [91]})
    drawn = np.array([factors(run, i)[4] for i in range(512)])
    np.testing.assert_allclose(drawn.std(axis=0), 0.08 * np.sqrt(NEAR[0, 0] * 1.04), rtol=0.06)
