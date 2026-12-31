"""The files of group averages and covariances that a run writes, and what they say is not in them."""
import csv
from pathlib import Path

import numpy as np
import pytest

from kika.cov.parse_covmat import read_boxer, read_covfil, read_coverx
from kika.endf import ProcessingOutputError, ProcessingPlan, process_endf
from kika.endf import multigroup_output
from kika.endf.multigroup_output import matrix_of_contribution
from kika.endf.tests.test_cross_section_covariance import EDGES, both, matrix, parts  # noqa: F401 - fixture
from kika.endf.tests.test_resonance_covariance import run, tapes  # noqa: F401 - fixtures
from kika.processing.groups import Weight

pytestmark = pytest.mark.filterwarnings("ignore:MF")
DATA = Path(__file__).parent / "data"
FLUX = Weight.slowing_down()


@pytest.fixture(scope="module")
def fluorine():
    return process_endf(DATA / "micro_f19_mixed_mf33.endf", ProcessingPlan(temperatures=(293.6, 600.), urr=False, heating=False, workers=1))


def rows(path):
    with open(path, encoding="utf-8", newline="") as file:
        first = file.readline()
        return first, list(csv.DictReader(file))


def gaps(path):
    with open(path, encoding="utf-8", newline="") as file:
        lines = file.readlines()
    return "".join(lines[:2]), list(csv.DictReader(lines[2:]))


def test_a_pair_of_files_per_temperature(fluorine, tmp_path):
    seen = []
    paths = fluorine.write_multigroup(tmp_path / "out", "ECCO33", FLUX, progress=lambda *a: seen.append(a))
    assert [p.name for p in paths] == ["F19_293.6K_averages.csv", "F19_293.6K.coverx", "F19_293.6K_covariance_gaps.csv",
                                       "F19_600K_averages.csv", "F19_600K.coverx", "F19_600K_covariance_gaps.csv"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(p.name for p in paths)
    assert seen == [("write", None), ("write", .5), ("write", 1.)]
    found = fluorine.cross_section_covariance(600.).groups("ECCO33", FLUX)
    back = read_coverx(str(paths[4]))
    assert back.reactions_by_isotope() == {9019: [28]}
    np.testing.assert_allclose(back.energy_grid, found.edges, rtol=1e-6)
    np.testing.assert_allclose(back.matrices[0], np.nan_to_num(found.relative_covariance(28)), rtol=1e-6)
    np.testing.assert_allclose(back.cross_sections[(9019, 28)], found.average(28), rtol=1e-6)
    first, table = rows(paths[3])
    assert "600 K" in first and "ECCO33" in first and "1/E" in first
    np.testing.assert_allclose([float(r["MT28 (b)"]) for r in table], found.average(28), rtol=1e-9)
    stage = fluorine.stages[-1]
    assert (stage.stage, stage.status, stage.details["format"]) == ("write", "done", "multigroup")
    assert stage.details["reactions"] == {"293.6": [28], "600": [28]} and stage.details["omitted"] == []


def test_the_groups_without_a_covariance_are_zero_and_named(tmp_path):
    result = process_endf(DATA / "micro_fe56_xs_and_angular.endf", ProcessingPlan(temperatures=(), urr=False, heating=False, workers=2))
    paths = result.write_multigroup(tmp_path, "ECCO33", FLUX, name="iron")
    found = result.cross_section_covariance().groups("ECCO33", FLUX)
    lost = np.isnan(found.deviation(2))
    assert lost.any() and not lost.all()
    assert [p.name for p in paths] == ["iron_0K_averages.csv", "iron_0K.coverx", "iron_0K_covariance_gaps.csv"]
    omitted = result.stages[-1].details["omitted"]
    assert any(line.startswith("the covariance of MT2 ") and "zero in the file" in line for line in omitted)
    back = read_coverx(str(paths[1])).matrices[0]
    assert not back[lost].any() and not back[:, lost].any() and np.diag(back)[~lost].all()
    said = np.zeros(lost.size, dtype=bool)
    for gap in gaps(paths[2])[1]:
        if (gap["reaction"], gap["with"], gap["in the file"]) == ("MT2", "", "zero"):
            assert gap["state"] == "not given" and gap["reason"]
            said |= (found.edges[:-1] >= float(gap["from (eV)"])) & (found.edges[1:] <= float(gap["to (eV)"]))
    np.testing.assert_array_equal(said, lost & (found.average(2) != 0))


def test_unknown_pairs_are_named_and_known_ones_kept(parts):  # noqa: F811
    _, whole, _, _ = both(parts, {(1, 1): matrix(.01, .01), (2, 2): matrix(.01, .01), (102, 102): matrix(.02, .01), (2, 102): matrix(.01, .01)})
    made, left = matrix_of_contribution(whole, 11023)
    blocks = {(p, q): (b, r) for p, q, b, r in zip(made.reaction_rows, made.reaction_cols, made.matrices, made.is_relative)}
    for pair in ((2, 2), (102, 102), (2, 102)):
        np.testing.assert_allclose(blocks[pair][0], whole.relative_covariance(*pair), rtol=1e-12)
        assert blocks[pair][1]
    assert all(np.isfinite(b).all() for b in made.matrices)
    assert any("between 2 pairs of reactions" in line for line in left)
    np.testing.assert_array_equal(made.energy_grid, EDGES)


def test_between_reactions_file_33_does_not_join_what_file_32_gives_stays(parts):  # noqa: F811
    _, whole, _, file32 = both(parts, {(q, q): matrix(.01, .01) for q in (2, 18, 102)})
    assert np.isnan(whole.covariance(2, 102)).any()
    made, left = matrix_of_contribution(whole, 11023)
    blocks = {(p, q): b for p, q, b in zip(made.reaction_rows, made.reaction_cols, made.matrices)}
    wanted = np.nan_to_num(file32.covariance(2, 102)) / np.outer(whole.average(2), whole.average(102))
    np.testing.assert_allclose(blocks[2, 102], wanted, rtol=1e-12)
    assert wanted.any() and any("in the file it is what the resonance parameters give" in line for line in left)
    # File 33 without the pair and File 32 whole are each a covariance, and so is their sum.
    names = (2, 18, 102)
    joint = np.block([[blocks.get((p, q), blocks.get((q, p), np.zeros((len(EDGES) - 1,) * 2).T).T if p > q else np.zeros((len(EDGES) - 1,) * 2))
                       for q in names] for p in names])
    lowest = np.linalg.eigvalsh((joint + joint.T) / 2)
    assert lowest[0] > -1e-9 * lowest[-1]


def test_each_pair_that_is_not_given_is_told_from_one_that_is_zero(parts):  # noqa: F811
    _, whole, _, _ = both(parts, {**{(q, q): matrix(.01, .01) for q in (1, 2, 18, 102)}, (1, 2): matrix(0., 0.)})
    made, _, found = multigroup_output._matrix_and_gaps(whole, 11023)
    pairs = {(g.reaction, g.other): g for g in found if g.other}
    assert ("MT1", "MT2") not in pairs and all(g.state == "not given" for g in pairs.values())
    blocks = {(f"MT{p}", f"MT{q}"): b for p, q, b in zip(made.reaction_rows, made.reaction_cols, made.matrices)}
    assert pairs["MT2", "MT102"].in_the_file == "the part of File 32"
    for pair, gap in pairs.items():
        assert (gap.in_the_file == "zero") == (pair not in blocks)


def test_what_is_not_to_be_used_is_in_the_file(parts, tmp_path):  # noqa: F811
    wrong = matrix(.01, .01)
    wrong.matrix[0, 1] = wrong.matrix[1, 0] = 4e-4
    _, whole, _, _ = both(parts, {(2, 2): wrong, (102, 102): matrix(.02, .01)})
    multigroup_output._write_gaps(tmp_path / "gaps.csv", multigroup_output._faults(whole, [2, 102]), "sodium")
    first, table = gaps(tmp_path / "gaps.csv")
    assert first.startswith("# sodium") and "nothing is missing" not in first
    noted = [n for mt in (2, 102) for n in whole.notes(mt) if "not recommended" in n or "not positive semidefinite" in n]
    assert [g["reason"] for g in table if g["state"] in ("not recommended", "as it is")] == noted
    assert any(g["state"] == "not recommended" and g["reaction"] == "MT2" for g in table)
    for mt in (2, 102):
        poor = np.zeros(len(EDGES) - 1, dtype=bool)
        for gap in table:
            if gap["state"] == "not reliable" and gap["reaction"] == f"MT{mt}":
                poor |= (EDGES[:-1] >= float(gap["from (eV)"])) & (EDGES[1:] <= float(gap["to (eV)"]))
        assert poor.any()
        np.testing.assert_array_equal(poor, ~whole.reliable(mt) & np.isfinite(whole.index(mt)))


def test_when_nothing_is_missing_the_file_says_so(tmp_path):
    multigroup_output._write_gaps(tmp_path / "gaps.csv", [], "F19")
    first, table = gaps(tmp_path / "gaps.csv")
    assert "nothing is missing" in first and table == []


def test_a_reaction_without_any_covariance_is_left_out(parts):  # noqa: F811
    _, whole, _, _ = both(parts, {(2, 2): matrix(.01, .01), (1, 1): matrix(.01, .01)})
    made, left = matrix_of_contribution(whole, 11023)
    assert set(made.reactions) == {1, 2} and "MT18, MT102: no covariance in any group" in left


def test_the_ranges_of_groups():
    edges = np.array([1., 2., 3., 4., 5.])
    assert multigroup_output._ranges(edges, np.array([True, True, False, True])) == "from 1 to 3 and from 4 to 5 eV"
    assert multigroup_output._ranges(edges, np.zeros(4, bool)) == ""


def test_nothing_is_written_when_it_does_not_fit_or_does_not_read_back(fluorine, tmp_path, monkeypatch):
    monkeypatch.setattr(multigroup_output, "LARGEST", 100.)
    with pytest.raises(ProcessingOutputError, match="fewer groups") as caught:
        fluorine.write_multigroup(tmp_path, "ECCO33", FLUX)
    assert caught.value.category == "multigroup-failed" and not list(tmp_path.iterdir())
    assert fluorine.stages[-1].status == "rejected"


def test_what_is_asked_for_is_checked_first(fluorine, tmp_path):
    with pytest.raises(ValueError, match="not a group structure"):
        fluorine.write_multigroup(tmp_path, "NOPE", FLUX)
    with pytest.raises(TypeError):
        fluorine.write_multigroup(tmp_path, "ECCO33", "1/E")
    with pytest.raises(KeyError):
        fluorine.write_multigroup(tmp_path, "ECCO33", FLUX, temperatures=[500.])


def test_the_file_goes_into_the_uncertainty_of_a_response(fluorine, tmp_path):
    from kika.sensitivities.sdf import SDFData, SDFReactionData
    from kika.UQ.sandwich import sandwich_uncertainty_propagation
    cov = read_coverx(str(fluorine.write_multigroup(tmp_path, "ECCO33", FLUX, temperatures=[293.6])[1]))
    slope = np.linspace(-.5, 1., 33)
    sdf = SDFData(title="r", energy="", pert_energies=[e * 1e-6 for e in cov.energy_grid], r0=1., e0=0.,
                  data=[SDFReactionData(zaid=9019, mt=28, sensitivity=slope.tolist(), error=[0.] * 33)])
    own = cov.matrices[0]
    assert sandwich_uncertainty_propagation(sdf, cov).total_variance == pytest.approx(slope @ own @ slope, rel=1e-6)


def test_every_format_has_the_same_matrix(fluorine, tmp_path):
    paths = fluorine.write_multigroup(tmp_path, "ECCO33", FLUX, temperatures=[293.6], formats=("coverx", "covfil", "boxer"))
    assert [p.suffix for p in paths] == [".csv", ".coverx", ".gendf", ".boxer", ".csv"]
    one, two, three = read_coverx(str(paths[1])), read_covfil(str(paths[2])), read_boxer(str(paths[3]))
    for other in (two, three):
        assert (other.reaction_rows, other.reaction_cols, other.isotope_rows) == (one.reaction_rows, one.reaction_cols, one.isotope_rows)
        np.testing.assert_allclose(other.matrices[0], one.matrices[0], rtol=1e-5)
        np.testing.assert_allclose(other.cross_sections[(9019, 28)], one.cross_sections[(9019, 28)], rtol=1e-5)
    assert two.metadata["temperature"] == 293.6 and two.metadata["awr"] == pytest.approx(18.835, abs=1e-3)
    assert fluorine.stages[-1].details["matrix_formats"] == ["coverx", "covfil", "boxer"]


@pytest.mark.parametrize("kind", ["coverx", "covfil", "boxer"])
def test_a_reaction_with_a_covariance_of_zero_does_not_stop_the_file(parts, tmp_path, kind):  # noqa: F811
    resonances, tables = parts
    _, whole, _, _ = both((resonances, {**tables, 4: tables[2]}), {(2, 2): matrix(.01, .02), (4, 4): matrix(0., 0.)})
    made, _ = matrix_of_contribution(whole, 94241)
    assert not made.matrices[made.reaction_rows.index(4)].any()
    assert multigroup_output._write_checked(made, tmp_path / "file", kind, "zero").exists()


@pytest.mark.parametrize("formats", ["gendf", (), ("coverx", "scale")])
def test_a_format_that_is_not_one_is_refused(fluorine, tmp_path, formats):
    with pytest.raises(ValueError, match="coverx, covfil, boxer"):
        fluorine.write_multigroup(tmp_path, "ECCO33", FLUX, formats=formats)
