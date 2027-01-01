"""The files of group averages and covariances that a run writes, and what they say is not in them."""
import csv
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kika.cov.parse_covmat import read_boxer, read_covfil, read_coverx
from kika.endf import ProcessingOutputError, ProcessingPlan, process_endf
from kika.endf import multigroup_output
from kika.endf.multigroup_output import matrix_of_contribution
from kika.endf.multigroup_report import DOUBTFUL, GIVEN, MISSING, PARTLY, ZERO, Contents, covariance_page, in_short
from kika.endf.tests.test_cross_section_covariance import EDGES, both, matrix, parts  # noqa: F401 - fixture
from kika.endf.tests.test_resonance_covariance import run, tapes  # noqa: F401 - fixtures
from kika.processing.covariances import IntervalState, PairState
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


def test_a_pair_of_files_per_temperature(fluorine, tmp_path):
    seen = []
    paths = fluorine.write_multigroup(tmp_path / "out", "ECCO33", FLUX, progress=lambda *a: seen.append(a))
    assert [p.name for p in paths] == ["F19_293.6K_averages.csv", "F19_293.6K.coverx", "F19_600K_averages.csv", "F19_600K.coverx",
                                       "F19_covariance.html"]
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == sorted(p.name for p in paths)
    assert seen == [("write", None), ("write", .5), ("write", 1.)]
    found = fluorine.cross_section_covariance(600.).groups("ECCO33", FLUX)
    back = read_coverx(str(paths[3]))
    assert back.reactions_by_isotope() == {9019: [28]}
    np.testing.assert_allclose(back.energy_grid, found.edges, rtol=1e-6)
    np.testing.assert_allclose(back.matrices[0], np.nan_to_num(found.relative_covariance(28)), rtol=1e-6)
    np.testing.assert_allclose(back.cross_sections[(9019, 28)], found.average(28), rtol=1e-6)
    first, table = rows(paths[2])
    assert "600 K" in first and "ECCO33" in first and "1/E" in first
    np.testing.assert_allclose([float(r["MT28 (b)"]) for r in table], found.average(28), rtol=1e-9)
    stage = fluorine.stages[-1]
    assert (stage.stage, stage.status, stage.details["format"]) == ("write", "done", "multigroup")
    assert stage.details["reactions"] == {"293.6": [28], "600": [28]} and stage.details["omitted"] == []


def test_the_groups_without_a_covariance_are_zero_and_named(tmp_path):
    result = process_endf(DATA / "micro_fe56_xs_and_angular.endf", ProcessingPlan(temperatures=(), urr=False, heating=False, workers=2))
    with pytest.warns(UserWarning, match=r"no covariance, zero in the file: MT2.*iron_covariance\.html"):
        paths = result.write_multigroup(tmp_path, "ECCO33", FLUX, name="iron")
    found = result.cross_section_covariance().groups("ECCO33", FLUX)
    lost = np.isnan(found.deviation(2))
    assert lost.any() and not lost.all()
    assert [p.name for p in paths] == ["iron_0K_averages.csv", "iron_0K.coverx", "iron_covariance.html"]
    omitted = result.stages[-1].details["omitted"]
    assert any(line.startswith("the covariance of MT2 ") and "zero in the file" in line for line in omitted)
    back = read_coverx(str(paths[1])).matrices[0]
    assert not back[lost].any() and not back[:, lost].any() and np.diag(back)[~lost].all()
    said = np.zeros(lost.size, dtype=bool)
    _, _, contents = multigroup_output._matrix_and_contents(found, 26056)
    multigroup_output._add_findings(contents, result, found)
    for gap in contents.findings:
        if gap.reaction == 2 and gap.title == "No covariance, zero in the file":
            said |= (found.edges[:-1] >= gap.low) & (found.edges[1:] <= gap.high)
    np.testing.assert_array_equal(said, lost & (found.average(2) != 0))


def test_unknown_pairs_are_named_and_known_ones_kept(parts):  # noqa: F811
    _, whole, _, _ = both(parts, {(1, 1): matrix(.01, .01), (2, 2): matrix(.01, .01), (102, 102): matrix(.02, .01), (2, 102): matrix(.01, .01)})
    made, left = matrix_of_contribution(whole, 11023)
    blocks = {(p, q): (b, r) for p, q, b, r in zip(made.reaction_rows, made.reaction_cols, made.matrices, made.is_relative)}
    for pair in ((2, 2), (102, 102), (2, 102)):
        np.testing.assert_allclose(blocks[pair][0], whole.relative_covariance(*pair), rtol=1e-12)
        assert blocks[pair][1]
    assert all(np.isfinite(b).all() for b in made.matrices)
    assert any("between 2 pairs of reactions: given in part" in line for line in left)
    np.testing.assert_array_equal(made.energy_grid, EDGES)


def test_between_reactions_file_33_does_not_join_what_file_32_gives_stays(parts):  # noqa: F811
    _, whole, _, file32 = both(parts, {(q, q): matrix(.01, .01) for q in (2, 18, 102)})
    assert np.isnan(whole.covariance(2, 102)).any() and (whole.pair_state(2, 102) == PairState.PARTIAL).any()
    made, left = matrix_of_contribution(whole, 11023)
    blocks = {(p, q): b for p, q, b in zip(made.reaction_rows, made.reaction_cols, made.matrices)}
    wanted = np.nan_to_num(file32.covariance(2, 102)) / np.outer(whole.average(2), whole.average(102))
    np.testing.assert_allclose(blocks[2, 102], wanted, rtol=1e-12)
    assert wanted.any() and any("given in part by the evaluation, and the file has that part" in line for line in left)
    # File 33 without the pair and File 32 whole are each a covariance, and so is their sum.
    names = (2, 18, 102)
    joint = np.block([[blocks.get((p, q), blocks.get((q, p), np.zeros((len(EDGES) - 1,) * 2).T).T if p > q else np.zeros((len(EDGES) - 1,) * 2))
                       for q in names] for p in names])
    lowest = np.linalg.eigvalsh((joint + joint.T) / 2)
    assert lowest[0] > -1e-9 * lowest[-1]


def test_each_pair_that_is_not_given_is_told_from_one_that_is_zero(parts):  # noqa: F811
    resonances, tables = parts
    _, whole, _, _ = both((resonances, {**tables, 4: tables[2]}), {**{(q, q): matrix(.01, .01) for q in (1, 2, 4, 102)}, (1, 2): matrix(0., 0.),
                                                                  (1, 4): matrix(0., 0.)})
    made, _, found = multigroup_output._matrix_and_contents(whole, 11023)
    assert (found.pairs[1, 2], found.pairs[1, 4]) == (GIVEN, ZERO) and set(found.pairs) == {(p, q) for p in found.groups for q in found.groups if p <= q}
    blocks = {*zip(made.reaction_rows, made.reaction_cols)}
    assert (found.pairs[2, 102], found.pairs[2, 4]) == (PARTLY, MISSING)
    for pair, state in found.pairs.items():
        assert (state in (GIVEN, PARTLY)) == (pair in blocks)


def test_what_is_not_to_be_used_is_said_first(parts):  # noqa: F811
    wrong = matrix(.01, .01)
    wrong.matrix[0, 1] = wrong.matrix[1, 0] = 4e-4
    result, whole, _, _ = both(parts, {(2, 2): wrong, (102, 102): matrix(.02, .01)})
    _, _, found = multigroup_output._matrix_and_contents(whole, 11023)
    for mt, states in found.groups.items():
        poor = np.array([s == DOUBTFUL for s in states])
        np.testing.assert_array_equal(poor, ~whole.reliable(mt) & np.isfinite(whole.index(mt)) & (whole.state(mt) == IntervalState.GIVEN))
    multigroup_output._add_findings(found, SimpleNamespace(cross_sections=lambda T: {1: None, 2: None, 102: None}), whole)
    assert [f.reaction for f in found.findings if "not recommended" in f.title] == [2]
    assert {f.reaction for f in found.findings if f.title == "Uncertainty not to be trusted"} == {mt for mt, s in found.groups.items() if DOUBTFUL in s}
    assert "not recommended: MT2" in in_short([found])
    page = covariance_page([found], name="Na23", subtitle="", files=[("Na23_0K.coverx", 0.)])
    assert page.index("Read this before you use the matrices") < page.index("not recommended: MT2") < page.index("What to look at")


def test_only_what_is_serious_is_said_on_the_screen(fluorine, tmp_path):
    edges = np.array([1., 10., 100.])
    fine = Contents(0., edges, groups={2: [GIVEN, GIVEN]}, pairs={(2, 2): GIVEN})
    assert in_short([fine]) is None
    assert "gives every covariance" in covariance_page([fine], name="X", subtitle="", files=[])
    lacking = Contents(0., edges, groups={2: [GIVEN] * 2, 102: [GIVEN] * 2}, pairs={(2, 2): GIVEN, (2, 102): MISSING, (102, 102): GIVEN})
    assert in_short([lacking]) is None
    page = covariance_page([lacking], name="X", subtitle="", files=[])
    assert "does not give every covariance" in page and "1 pairs" not in page
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fluorine.write_multigroup(tmp_path, [1.4e7, 2e7], FLUX, temperatures=(600.,))


def test_equal_temperatures_are_drawn_once():
    edges = np.array([1., 10., 100.])
    cold, warm, hot = (Contents(T, edges, groups={2: [GIVEN, state]}, pairs={(2, 2): GIVEN}) for T, state in ((0., GIVEN), (300., GIVEN), (600., DOUBTFUL)))
    page = covariance_page([cold, warm, hot], name="X", subtitle="", files=[])
    assert page.count("What each reaction has over the energy") == 2 and "<h3>0, 300 K</h3>" in page


def test_a_reaction_without_any_covariance_is_left_out(parts):  # noqa: F811
    _, whole, _, _ = both(parts, {(2, 2): matrix(.01, .01), (1, 1): matrix(.01, .01)})
    made, left = matrix_of_contribution(whole, 11023)
    assert set(made.reactions) == {1, 2} and "MT18, MT102: no covariance in any group" in left


def test_the_ranges_of_groups():
    edges = np.array([1., 2., 3., 4., 5.])
    assert multigroup_output._ranges(edges, np.array([True, True, False, True])) == "from 1 to 3 and from 4 to 5 eV"
    assert multigroup_output._ranges(edges, np.zeros(4, bool)) == ""


def test_nothing_is_written_when_it_does_not_fit(fluorine, tmp_path, monkeypatch):
    monkeypatch.setattr(multigroup_output, "LARGEST", 100.)
    with pytest.raises(ProcessingOutputError, match="fewer groups") as caught:
        fluorine.write_multigroup(tmp_path, "ECCO33", FLUX)
    assert caught.value.category == "multigroup-failed" and not list(tmp_path.iterdir())
    assert fluorine.stages[-1].status == "rejected"


@pytest.mark.parametrize("kind", ("coverx", "covfil", "boxer"))
@pytest.mark.parametrize("spoilt", ("matrix", "average"))
def test_nothing_is_written_when_it_does_not_read_back(fluorine, tmp_path, monkeypatch, kind, spoilt):
    from kika.cov import parse_covmat
    read = getattr(parse_covmat, f"read_{kind}")

    def wrong(path):
        back = read(path)
        numbers = back.matrices[0] if spoilt == "matrix" else next(iter(back.cross_sections.values()))
        numbers.flat[np.argmax(np.abs(numbers))] *= 1.001
        return back

    monkeypatch.setattr(parse_covmat, f"read_{kind}", wrong)
    with pytest.raises(ProcessingOutputError, match="did not read back"):
        fluorine.write_multigroup(tmp_path, "ECCO33", FLUX, temperatures=[293.6], formats=(kind,))
    assert not list(tmp_path.iterdir())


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
    assert [p.suffix for p in paths] == [".csv", ".coverx", ".gendf", ".boxer", ".html"]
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


def with_a_block(source, path, mt, mat1, mt1, rows_at, columns_at, numbers, also=None):
    """A copy of a tape with the covariance (LB=6) of a reaction with one of another material; *also*, a reaction to have that of the first with itself."""
    from kika.endf.classes.mf33.mf33 import NISubSubsectionRecord, Subsection, emit_subsection

    lines = (DATA / source).read_text(encoding="latin-1").splitlines()
    ends = f"33{mt:3d}"
    at = [i for i, line in enumerate(lines) if line[70:75] == ends]
    head = lines[at[0]]
    if also:
        copied = [line[:70] + f"33{also:3d}" + line[75:] for line in lines[at[0]:at[-1] + 1]]
        copied[1] = f"{copied[1][:33]}{also:11d}{copied[1][44:]}"
        lines[at[-1] + 2:at[-1] + 2] = [*copied, lines[at[-1] + 1]]
    lines[at[0]] = f"{head[:55]}{int(head[55:66]) + 1:11d}{head[66:]}"
    record = NISubSubsectionRecord(lb=6, ls=0, ne=len(rows_at), nt=1 + len(rows_at) * len(columns_at), row_energies=rows_at, col_energies=columns_at,
                                   rect_matrix=[float(v) for v in np.ravel(numbers)])
    block = emit_subsection(Subsection(xmf1=0., xlfs1=0., mat1=mat1, mt1=mt1, nc=0, ni=1, ni_records=[record]), int(head[66:70]), 33, mt)
    lines[at[-1] + 1:at[-1] + 1] = block
    path.write_text("\n".join(lines) + "\n", encoding="latin-1", newline="\n")
    return process_endf(path, ProcessingPlan(temperatures=(293.6,), urr=False, heating=False, workers=1))


@pytest.fixture(scope="module")
def two_materials(tmp_path_factory):
    folder = tmp_path_factory.mktemp("two")
    one = with_a_block("micro_f19_mixed_mf33.endf", folder / "f19.endf", 28, 2631, 102, [1e-5, 1.2e7, 1.6e7, 2e7], [1e-5, 1e6, 2e7],
                       [[0, 1e-3], [0, -2e-3], [0, 4e-3]])
    other = with_a_block("micro_fe56_xs_and_angular.endf", folder / "fe56.endf", 2, 925, 28, [1e-5, 2e6, 2e7], [1e-5, 1.3e7, 2e7], [[0, 3e-3], [0, 1e-3]], also=102)
    return one, other


def test_the_files_of_two_materials(two_materials, tmp_path):
    one, other = two_materials
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        paths = one.write_multigroup(tmp_path, "ECCO33", FLUX, formats=("coverx", "boxer", "covfil"), with_materials=[other])
    assert [p.name for p in paths] == ["F19_293.6K_averages.csv", "F19_293.6K.coverx", "F19_293.6K.boxer", "F19_293.6K.gendf",
                                       "F19_with_Fe56_covariance.html", "F19_covariance.html"]
    between = one.nuclide_covariance().with_material(other.nuclide_covariance()).groups("ECCO33", FLUX)
    assert between._source.pairs == {(28, 2): "Fe56", (28, 102): "F19"}
    alone = other.cross_section_covariance().groups("ECCO33", FLUX)
    for read, path, digits in ((read_coverx, paths[1], 1e-6), (read_boxer, paths[2], 1e-7), (read_covfil, paths[3], 1e-5)):
        back = read(str(path))
        blocks = {(a, p, b, q): m for a, p, b, q, m in zip(back.isotope_rows, back.reaction_rows, back.isotope_cols, back.reaction_cols, back.matrices)}
        tape = read is read_covfil
        assert {k for k in blocks if k[0] != k[2]} == {(9019, 28, 26056, 102)} | (set() if tape else {(9019, 28, 26056, 2)})
        assert ((26056, 2, 26056, 2) in blocks) is not tape
        wanted = np.nan_to_num(between.relative_covariance(28, 102))
        assert abs(wanted).max() > 1e-3
        np.testing.assert_allclose(blocks[9019, 28, 26056, 102], wanted, rtol=digits, atol=1e-29)
        if not tape:
            np.testing.assert_allclose(blocks[26056, 102, 26056, 102], np.nan_to_num(alone.relative_covariance(102)), rtol=digits, atol=1e-29)
            np.testing.assert_allclose(back.cross_sections[26056, 2], alone.average(2), rtol=digits)
    page = paths[-1].read_text(encoding="utf-8")
    assert 'id="kc-others"' in page and "From the evaluation of" in page and "with_materials" not in page
    second = paths[-2].read_text(encoding="utf-8")
    assert "Fe56: covariance of the group averages" in second and 'id="kc-others"' in second and "with_materials" not in second
    assert one.stages[-1].details["materials"] == ["Fe56"]


def test_the_page_says_what_needs_another_material(two_materials, tmp_path):
    one, other = two_materials
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        paths = one.write_multigroup(tmp_path, "ECCO33", FLUX)
    page = paths[-1].read_text(encoding="utf-8")
    assert "<code>with_materials</code>" in page and "Fe56" in page and "other materials are not given" not in page
    assert read_coverx(str(paths[1])).reactions_by_isotope() == {9019: [28]}
    for wrong in ([one], [other, other]):
        with pytest.raises(ValueError, match="each once"):
            one.write_multigroup(tmp_path, "ECCO33", FLUX, with_materials=wrong)
