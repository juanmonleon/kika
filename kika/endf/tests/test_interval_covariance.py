"""The covariances that Files 31, 33 and 40 state on intervals, from the tape to the averages."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import kika
from kika._nuclear_data import nuclear_data
from kika.algebra import LINLIN
from kika.endf import ProcessingPlan, process_endf, read_endf
from kika.endf.interval_covariance import interval_covariance, stated_and_tables
from kika.endf.interval_statements import statements_of_covariances, statements_of_sections, statements_of_suite, statements_of_tape
from kika.processing.covariances import Component, IntervalCovariance, IntervalState, PairState, ShortRange, Stated, SumRule
from kika.processing.groups import Weight

pytestmark = pytest.mark.filterwarnings("ignore:MF")
DATA = Path(__file__).parent / "data"
TAPES = ["micro_fe56_jendl_covcheck", "micro_fe57_covcheck", "micro_si28_covcheck", "micro_f19_mixed_mf33", "micro_hf176_covcheck",
         "micro_u235_nubar", "micro_mn54_b81_mf40", "micro_nb93_b81_mf40", "micro_os191_mf10_fission", "micro_cm250_chances_mf33"]


def total(components, relative, mesh=None):
    """The sum of the relative or of the absolute components of a pair, read at the middle of every cell of a mesh."""
    if mesh is None:
        mesh = np.unique(np.concatenate([m for c in components for m in (c.rows, c.columns)]))
    middle = 0.5 * (mesh[:-1] + mesh[1:])
    out = np.zeros((middle.size, middle.size))
    for c in components:
        if c.relative == relative:
            rows, columns = (((middle[:, None] > m[:-1]) & (middle[:, None] < m[1:])).astype(float) for m in (c.rows, c.columns))
            out += rows @ c.matrix @ columns.T
    return mesh, out


def same(a: Stated, b: Stated):
    """The two state the same numbers, pair by pair."""
    assert set(a.blocks) == set(b.blocks) and set(a.short) == set(b.short)
    for pair, components in a.blocks.items():
        for relative in (True, False):
            (mesh, p), (other, q) = total(components, relative), total(b.blocks[pair], relative)
            assert np.array_equal(mesh, other)
            assert np.allclose(p, q, rtol=1e-14, atol=0)
    for quantity, parts in a.short.items():
        for p, q in zip(parts, b.short[quantity], strict=True):
            assert np.array_equal(p.mesh, q.mesh) and np.array_equal(p.values, q.values)
    assert {q: read for q, rules in a.sums.items() if (read := [r for r in rules if not r.unread])} == b.sums
    assert {k: sorted(v) for k, v in a.members.items()} == {k: sorted(v) for k, v in b.members.items()}


@pytest.mark.parametrize("name", TAPES)
def test_the_tape_and_its_model_state_the_same(name):
    path = DATA / f"{name}.endf"
    stated = statements_of_tape(read_endf(str(path), mf_numbers=[1, 31, 33, 40]))
    assert stated.quantities
    same(stated, statements_of_suite(kika.read(str(path))))


def test_gnds_states_the_same_as_the_tape(tmp_path):
    path = DATA / "micro_fe57_covcheck.endf"
    suite = kika.read(str(path))
    kika.write(suite, str(tmp_path / "fe57.xml"))
    same(statements_of_tape(read_endf(str(path), mf_numbers=[1, 31, 33, 40])),
         statements_of_suite(kika.read(str(tmp_path / "fe57.xml"), format="gnds")))


@pytest.mark.parametrize("same_rule", [True, False])
def test_a_sum_between_two_reactions_is_read_only_if_it_is_the_one_of_its_row(same_rule):
    from kika.endf.model_adapter.covariances import _faithfulSection
    from kika.nuclear_data.model import CovarianceMatrix, CovarianceSection, DataLink, Sum, Summand
    from kika.nuclear_data.model.conversion import ConversionReport

    def link(mt):
        return DataLink(href=f"MT{mt}", ENDF_MFMT=f"33,{mt}")

    def rule(high):
        return Sum(summands=[Summand(href="", coefficient=1.0, ENDF_MFMT=f"33,{mt}") for mt in (2, 102)],
                   label="eval", domainMin=1.0, domainMax=high, domainUnit="eV")

    grid = np.array([1.0, 10.0, 100.0])
    rows = {1: [CovarianceSection(label="1", rowData=link(1), form=rule(100.0)),
                CovarianceSection(label="1-2", rowData=link(1), columnData=link(2), form=rule(100.0 if same_rule else 10.0))],
            **{mt: [CovarianceSection(label=str(mt), rowData=link(mt), form=CovarianceMatrix(
                matrix=np.diag([0.01, 0.04]), rowGrid=grid, columnGrid=grid, isRelative=True))] for mt in (2, 102)}}
    tape = {mt: _faithfulSection(sections, 33, mt, 1001.0, 1.0, 125, ConversionReport()) for mt, sections in rows.items()}
    for stated in (statements_of_covariances([s for sections in rows.values() for s in sections]), statements_of_sections(tape)):
        given = IntervalCovariance(stated, lambda q: (grid, np.full(3, 2.0 if q == 1 else 1.0), LINLIN)).groups(grid, Weight.constant())
        assert given.deviation(1) == pytest.approx(np.sqrt([0.02, 0.08])) and (given.pair_state(1) == PairState.GIVEN).all()
        if same_rule:
            assert not stated.rejected and np.allclose(given.covariance(1, 2), np.diag([0.01, 0.04]))
        else:
            assert "not the one of MT1" in stated.reasons(1, 2)[0] and np.isnan(given.covariance(1, 2)).all()


def wavy(tape_quantities):
    """A cross section with some structure for every quantity."""
    x = np.concatenate([np.geomspace(1e-5, 1e3, 40), np.linspace(1.1e3, 2.0e8, 400)])
    return {q: (x, 1.0 + 0.5 * np.sin(np.arange(x.size) * (1 + n % 7) / 3.0), LINLIN) for n, q in enumerate(tape_quantities)}


@pytest.mark.parametrize("name", ["micro_fe56_jendl_covcheck", "micro_u235_nubar", "micro_nb93_b81_mf40"])
def test_on_the_energies_of_the_evaluation_the_numbers_of_the_file_come_back(name):
    stated = statements_of_tape(read_endf(str(DATA / f"{name}.endf"), mf_numbers=[1, 31, 33, 40]))
    found, tried = IntervalCovariance(stated, wavy(stated.quantities).__getitem__), 0
    for (a, b), components in stated.blocks.items():
        if a in stated.sums or b in stated.sums or a == b in stated.short or not all(c.relative for c in components):
            continue
        given = found.intervals(a, b)
        wanted = total(components, True, given.edges)[1]
        assert given.relative_covariance(a, b) == pytest.approx(wanted, rel=1e-12, abs=1e-15 * abs(wanted).max()), (a, b)
        tried += 1
    assert tried


def test_a_quantity_the_evaluation_does_not_have_gives_no_average():
    stated = Stated({(5, 5): [Component(np.array([[0.01]]), np.array([1.0, 2.0]), np.array([1.0, 2.0]), True)]})
    found = IntervalCovariance(stated, {}.__getitem__)
    assert "does not have the quantity" in found.notes[0]
    given = found.groups([1, 2], Weight.constant())
    assert np.isnan(given.covariance(5)).all() and np.isnan(given.average(5)).all()
    assert list(given.state(5)) == [IntervalState.NOT_GIVEN] and "no average" in given.notes(5)[0]


def test_a_relative_matrix_without_a_cross_section_is_given_as_it_is_stated():
    mesh, other = np.array([1.0, 2.0, 5.0]), np.array([2.0, 5.0, 7.0])
    stated = Stated({(5, 5): [Component(np.array([[0.04, 0.01], [0.01, 0.09]]), mesh, mesh, True)],
                     (2, 2): [Component(np.diag([0.01, 0.02]), other, other, True)],
                     (2, 5): [Component(np.array([[0.001, 0.002], [0.003, 0.004]]), other, mesh, True)],
                     (6, 6): [Component(np.eye(2), mesh, mesh, False)],
                     (7, 7): [Component(np.eye(2), mesh, mesh, False), Component(np.diag([0.04, 0.09]), mesh, mesh, True)]},
                    short={7: [ShortRange(mesh, np.array([1e-20, 1e-15]))]})
    found = IntervalCovariance(stated, {2: (np.array([1.0, 7.0]), np.ones(2), LINLIN)}.__getitem__)
    given = found.intervals(5)
    assert np.array_equal(given.relative_covariance(5), [[0.04, 0.01], [0.01, 0.09]])
    assert given.relative_deviation(5) == pytest.approx([0.2, 0.3])
    assert np.isnan(given.covariance(5)).all() and np.isnan(given.deviation(5)).all()
    assert not given.recommended(5) and "not recommended" in given.notes(5)[1]
    crossed = found.intervals(2, 5)
    assert list(crossed.edges) == [1, 2, 5, 7]
    assert np.array_equal(crossed.relative_covariance(2, 5), [[np.nan] * 3, [0.001, 0.002, np.nan], [0.003, 0.004, np.nan]], equal_nan=True)
    assert np.array_equal(crossed.relative_covariance(5, 2), crossed.relative_covariance(2, 5).T, equal_nan=True)
    groups = found.groups(mesh, Weight.constant())
    assert np.isnan(groups.relative_covariance(5)).all() and not groups.recommended(5)
    assert np.isnan(found.intervals(6).relative_covariance(6)).all() and len(found.intervals(6).notes(6)) == 1
    assert np.array_equal(found.intervals(7).relative_covariance(7), np.diag([0.04, 0.09]))
    assert not any("absolute" in note for note in given.notes(5)) and "an absolute part too" in found.intervals(7).notes(7)[2]


def test_a_relative_matrix_without_a_cross_section_says_what_is_wrong_with_it():
    low, high = np.array([1.0, 2.0, 3.0]), np.array([3.0, 5.0])
    stated = Stated({(5, 5): [Component(np.array([[0.01, 0.02], [0.02, 0.01]]), low, low, True), Component(np.array([[0.04]]), high, high, True)]})

    def table(quantity):
        raise KeyError(quantity)
    given = IntervalCovariance(stated, table).intervals(5)
    assert np.array_equal(given.relative_covariance(5), [[0.01, 0.02, 0.0], [0.02, 0.01, 0.0], [0.0, 0.0, 0.04]])
    assert given.eigenvalues(5) == pytest.approx((-0.01, 0.04))
    assert "a correlation of up to 2" in given.notes(5)[2] and "not positive semidefinite" in given.notes(5)[3]


RECORDS = {
    "_decode_lb012_matrix": dict(lb=1, e_table_k=[1.0, 2.0, 3.0, 4.0], f_table_k=[0.1, 0.2, 0.3, 0.0]),
    "_decode_lb5_matrix": dict(lb=5, ls=1, ne=4, energies=[1.0, 2.0, 3.0, 4.0], matrix=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    "_decode_lb6_matrix": dict(lb=6, row_energies=[1.0, 2.0, 3.0], col_energies=[1.0, 2.0, 3.0, 4.0], rect_matrix=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
}


@pytest.mark.parametrize("name", RECORDS)
def test_a_record_expanded_wrong_is_refused(monkeypatch, name):
    from kika.endf.classes.mf33.mf33 import MF33MT, NISubSubsectionRecord, Subsection

    section = MF33MT(number=1)
    section._subsections = [Subsection(xmf1=0.0, xlfs1=0.0, mat1=0, mt1=2 if "lb6" in name else 1, nc=0, ni=1, ni_records=[NISubSubsectionRecord(**RECORDS[name])])]
    assert statements_of_sections({1: section}).checks == {"laws": 0.0}
    right = getattr(MF33MT, name)
    monkeypatch.setattr(MF33MT, name, staticmethod(lambda record: (np.asarray(right(record)[0])[::-1], *right(record)[1:])))
    with pytest.raises(ArithmeticError, match="MF33/MT1.* against the file"):
        statements_of_sections({1: section})


def test_a_record_between_two_reactions_read_the_other_way_round_is_refused(monkeypatch):
    between = Stated.between
    monkeypatch.setattr(Stated, "between", lambda self, a, b: [Component(c.matrix.T, c.rows, c.columns, c.relative)
                        if a != b and c.matrix.shape[0] == c.matrix.shape[1] else c for c in between(self, a, b)])
    grid = np.array([1.0, 2.0, 3.0])
    from kika.nuclear_data.model import CovarianceMatrix, CovarianceSection, DataLink
    section = CovarianceSection(label="1-2", rowData=DataLink(href="", ENDF_MFMT="33,1"), columnData=DataLink(href="", ENDF_MFMT="33,2"),
                                form=CovarianceMatrix(matrix=np.array([[1.0, 2.0], [3.0, 4.0]]), rowGrid=grid, columnGrid=grid, isRelative=True))
    with pytest.raises(ArithmeticError, match="1-2, against the file"):
        statements_of_covariances([section])


def test_a_group_without_a_covariance_says_why():
    mesh = np.array([1.0, 2.0, 5.0])
    stated = Stated({(2, 2): [Component(np.diag([0.04, 0.01]), mesh, mesh, True)]})
    given = IntervalCovariance(stated, lambda q: (np.array([0.5, 4.0]), np.ones(2), LINLIN))
    notes = given.groups([0.5, 1, 2, 3, 5], Weight.constant()).notes(2)
    assert list(given.groups([0.5, 1, 2, 3, 5], Weight.constant()).state(2)) == [IntervalState.NOT_GIVEN, 0, 0, IntervalState.NOT_GIVEN]
    assert "1 groups between 3 and 5 eV" in notes[0] and "does not have the quantity" in notes[0]
    assert "1 groups between 0.5 and 1 eV" in notes[1] and "no covariance" in notes[1]


def test_a_lumped_reaction_is_the_sum_of_its_members():
    mesh, x = np.array([1.0, 2.0]), np.array([1.0, 2.0])
    stated = Stated({(851, 851): [Component(np.array([[0.04]]), mesh, mesh, True)]}, members={851: [51, 52]})
    tables = {51: (x, np.array([1.0, 1.0]), LINLIN), 52: (x, np.array([0.0, 2.0]), LINLIN)}
    given = IntervalCovariance(stated, tables.__getitem__).groups([1, 2], Weight.constant())
    assert given.average(851) == pytest.approx([2.0]) and given.deviation(851) == pytest.approx([0.4])


def test_a_pair_that_the_evaluation_does_not_relate_is_not_given():
    mesh, x = np.array([1.0, 2.0]), np.array([1.0, 2.0])
    stated = Stated({(q, q): [Component(np.array([[0.04]]), mesh, mesh, True)] for q in (2, 102)})
    given = IntervalCovariance(stated, lambda q: (x, np.ones(2), LINLIN)).groups([1, 2], Weight.constant())
    assert not given.stated_between(2, 102) and np.isnan(given.covariance(2, 102)).all()


def test_the_covariance_with_an_average_of_null_variance_is_zero_though_it_is_not_stated():
    mesh, x = np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0])
    stated = Stated({(2, 2): [Component(np.diag([0.0, 0.04]), mesh, mesh, True)], (102, 102): [Component(np.diag([0.04, 0.04]), mesh, mesh, True)]})
    given = IntervalCovariance(stated, lambda q: (x, np.ones(2), LINLIN)).groups(mesh, Weight.constant())
    np.testing.assert_array_equal(given.covariance(2, 102), [[0, 0], [np.nan, np.nan]])
    np.testing.assert_array_equal(given.pair_state(102, 2), [[PairState.GIVEN, PairState.NOT_GIVEN]] * 2)
    assert "1 groups between 1 and 2 eV have a variance of zero" in given.notes(2)[0] and not given.notes(102)


def test_a_correlation_above_one_is_not_recommended():
    mesh, x = np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0])

    def given(off):
        stated = Stated({(2, 2): [Component(np.array([[0.01, off], [off, 0.01]]), mesh, mesh, True)]})
        return IntervalCovariance(stated, lambda q: (x, np.ones(2), LINLIN)).groups([1, 2, 3], Weight.constant())

    assert given(0.01).recommended(2) and not given(0.01).notes(2)
    bad = given(0.05)
    assert not bad.recommended(2) and "not recommended" in bad.notes(2)[0]
    assert bad.covariance(2)[0, 1] == pytest.approx(0.05)


def test_a_quantity_of_which_nothing_is_read_says_why():
    stated = Stated({(1, 1): [Component(np.eye(1), np.array([1.0, 2.0]), np.array([1.0, 2.0]), True)]}, rejected={(2, 2): ["a law that is not read"]})
    given = IntervalCovariance(stated, lambda q: (np.array([1.0, 2.0]), np.ones(2), LINLIN)).groups([1.0, 2.0], Weight.constant())
    assert "a law that is not read" in given.notes(2) and np.isnan(given.covariance(2)).all()


def test_a_sum_that_is_not_its_terms_is_told():
    mesh, x = np.array([1.0, 2.0]), np.array([1.0, 2.0])
    stated = Stated({(2, 2): [Component(np.array([[0.04]]), mesh, mesh, True)]}, sums={1: [SumRule(1, 2, ((1.0, 2),))]})
    tables = {1: (x, np.full(2, 1.5), LINLIN), 2: (x, np.ones(2), LINLIN)}
    given = IntervalCovariance(stated, tables.__getitem__).groups([1, 2], Weight.constant())
    assert any("33 % away" in note for note in given.notes(1))
    assert given.deviation(1) == pytest.approx([0.2])


@pytest.mark.parametrize("covariance", [True, False])
def test_a_sum_with_a_term_without_a_cross_section_is_not_given_if_the_evaluation_has_the_covariance_of_that_term(covariance):
    mesh, x = np.array([1.0, 2.0, 5.0]), np.array([1.0, 5.0])
    own = [Component(np.diag([0.04, 0.01]), mesh, mesh, True)]
    stated = Stated({(q, q): own for q in (2, 4, *([22] if covariance else []))},
                    sums={4: [SumRule(2, 5, ((1.0, 2), (1.0, 22)))], 3: [SumRule(1, 5, ((1.0, 4),))]})
    stated.blocks[4, 4] = [Component(np.array([[0.04]]), mesh[:2], mesh[:2], True)]
    found = IntervalCovariance(stated, {q: (x, np.ones(2), LINLIN) for q in (2, 3, 4)}.__getitem__)
    for given in (found.groups(mesh, Weight.constant()), found.intervals(3)):
        for q in (4, 3):
            assert given.deviation(q) == pytest.approx([0.2, np.nan if covariance else 0.1], nan_ok=True)
            assert np.isfinite(given.covariance(q, 2)[1]).any() == (not covariance)
            assert any("a defect of the evaluation: not given from 2 to 5 eV" in note for note in given.notes(q)) == covariance
            assert not any("gives no covariance" in note for note in given.notes(q))
        assert given.deviation(2) == pytest.approx([0.2, 0.1])


@pytest.mark.parametrize("beside", [False, True])
def test_a_sum_is_given_where_the_covariance_of_the_term_without_a_cross_section_is_stated_as_zero(beside):
    mesh, x = np.array([1.0, 2.0, 5.0]), np.array([1.0, 5.0])
    blocks = {(2, 2): [Component(np.diag([0.04, 0.01]), mesh, mesh, True)], (22, 22): [Component(np.diag([0.0, 0.01]), mesh, mesh, True)]}
    short = {22: [ShortRange(mesh, np.array([0.0, 0.01]))]}
    if beside:
        blocks[2, 22] = [Component(np.array([[0.001]]), mesh[:2], mesh[:2], True)]
    stated = Stated(blocks, short, sums={4: [SumRule(1, 5, ((1.0, 2), (1.0, 22)))], 3: [SumRule(1, 5, ((1.0, 4),))]})
    found = IntervalCovariance(stated, {q: (x, np.ones(2), LINLIN) for q in (2, 3, 4)}.__getitem__)
    for given in (found.groups(mesh, Weight.constant()), found.intervals(3)):
        for q in (4, 3):
            assert given.deviation(q) == pytest.approx([np.nan if beside else 0.2, np.nan], nan_ok=True)
            notes = " ".join(given.notes(q))
            assert f"not given from {1 if beside else 2} to 5 eV" in notes
            assert "does not have 22" not in notes and "gives no covariance" not in notes and "uncorrelated" not in notes
    straddling = found.groups([1.0, 3.0, 5.0], Weight.constant())
    assert np.isnan(straddling.deviation(4)).all()


@pytest.mark.parametrize("own", [0.0, 0.01])
def test_a_covariance_stated_inside_a_sum_is_not_added_to_that_of_the_sum(own):
    mesh, x = np.array([1.0, 2.0, 3.0]), np.array([1.0, 3.0])
    stated = Stated({(1, 1): [Component(0.04 * np.eye(2), mesh, mesh, True)], (1, 2): [Component(0.03 * np.eye(2), mesh, mesh, True)],
                     (2, 2): [Component(np.diag([0.02, own]), mesh, mesh, True)]}, sums={2: [SumRule(2.0, 3.0, ((1.0, 1),))]})
    given = IntervalCovariance(stated, lambda q: (x, np.ones(2), LINLIN)).groups(mesh, Weight.constant())
    told = any("covariance with 1 is stated there too" in note for note in given.notes(2))
    if own:
        assert not told and np.diag(given.covariance(1, 2)) == pytest.approx([0.03, 0.07])
    else:
        assert told and np.diag(given.covariance(1, 2)) == pytest.approx([0.03, 0.04])
        assert np.diag(given.covariance(2)) == pytest.approx([0.02, 0.04])


def test_a_heated_production_is_zero_below_its_threshold(monkeypatch):
    import sys
    path = DATA / "micro_mn54_b81_mf40.endf"
    suite = kika.read(str(path))
    stated = statements_of_tape(read_endf(str(path), mf_numbers=[1, 31, 33, 40]))
    label = next(q for q in stated.quantities if isinstance(q, str))
    low, high = next(m for m in stated.meshes(label))[1:3]
    heated = np.array([0.5 * (low + high), high, 2 * high]), np.array([7.8e-14, 1.0, 1.0])
    monkeypatch.setattr(sys.modules["kika.endf.interval_covariance"], "heated_productions", lambda *a, **k: [heated] * len(suite.productions))
    run = SimpleNamespace(source_format="endf", reconstruction=SimpleNamespace(path=path, suite=suite), _shared_suite=lambda category: (suite,),
                          cross_sections=lambda t: {102: (np.array([1.0e-5, 2 * high]), np.ones(2))}, plan=SimpleNamespace(thnmax=None, thinning=None))
    given = interval_covariance(run, 293.6).groups([low, high], Weight.constant())
    assert given.average(label) == pytest.approx([0.25], rel=1e-9)


def test_the_productions_are_not_read_where_they_are_not_asked_for():
    path = DATA / "micro_mn54_b81_mf40.endf"
    run = SimpleNamespace(source_format="endf", reconstruction=SimpleNamespace(path=path, suite=kika.read(str(path))),
                          cross_sections=lambda t: {102: (np.array([1.0e-5, 2.0e7]), np.ones(2))})
    every, without = (stated_and_tables(run, 0.0, productions=p)[0] for p in (True, False))
    assert any(isinstance(q, str) for q in every.quantities)
    assert without.quantities == tuple(q for q in every.quantities if not isinstance(q, str))
    assert not any(isinstance(q, str) for pair in without.blocks for q in pair)


def test_prompt_neutrons_of_a_fission_given_as_a_sum(tmp_path):
    from kika.endf.group_averages import nu_form

    lines = (DATA / "micro_u235_nubar.endf").read_bytes().split(b"\n")
    end = max(i for i, line in enumerate(lines) if line[70:75] == b" 3 18") + 2
    first = [line[:72] + b" 19" + line[75:] for line in lines if line[70:75] == b" 3 18"]
    tape = tmp_path / "chances.endf"
    tape.write_bytes(b"\n".join(lines[:end] + first + [lines[end - 1]] + lines[end:]))
    suite, whole = kika.read(str(tape)), kika.read(str(DATA / "micro_u235_nubar.endf"))
    assert not any(r.ENDF_MT == 18 for r in suite.reactions)
    for kind in ("total", "prompt", "delayed"):
        assert np.array_equal(nu_form(suite, kind).toEndfRegions()[1], nu_form(whole, kind).toEndfRegions()[1])


def test_a_fission_production_without_products_has_its_own_table():
    from kika.ace.model_adapter.dosimetry import dosimetryReactions
    from kika.processing.productions import heated_productions

    suite = kika.read(str(DATA / "micro_os191_mf10_fission.endf"))
    (x, y), = heated_productions(suite, 0.0, {})
    form = next(iter(suite.productions[18].crossSection.forms.values()))
    assert y[-1] == form.toEndfRegions()[1][-1] > 0
    assert "no product to number it by" in dosimetryReactions(suite, {2: (x, np.ones_like(x))}, [(x, y)])[1][0]


def test_the_covariances_of_a_run():
    path = next(iter((nuclear_data("endf", "endfb81") or Path("missing")).rglob("n-025_Mn_055.endf")), None)
    if path is None:
        pytest.skip("needs ENDF/B-VIII.1")
    run, edges = process_endf(path, ProcessingPlan(broaden=False, urr=False, workers=2)), [1e-5, 1.0, 1e3, 1e5, 1e6, 2e7]
    found = run.interval_covariance()
    assert any("run.cross_section_covariance()" in note for note in found.notes)
    given = found.groups(edges, Weight.slowing_down())
    assert (given.state(102) == IntervalState.GIVEN).all()
    assert np.array_equal(given.average(102), run.group_averages(edges, Weight.slowing_down(), 0).cross_section(102).average)
    assert np.isfinite(given.deviation(1)).all() and max(given.checks.values()) < 1
    assert "laws" in given.checks and "numbers stated of 102 and 102" in given.checks
    with pytest.raises(KeyError):
        run.interval_covariance(600.0)
