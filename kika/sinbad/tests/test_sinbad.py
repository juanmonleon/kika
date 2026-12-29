"""Tests for reading a SINBAD benchmark in the v0.4 XML format.

The fixture is ``data/mini/``: a benchmark and one calculations file, small
enough to read in one screen and complete enough to exercise every structure
the format has -- both table bodies, a blank cell, a correction applied and one
declared and not applied, a correction whose size is not reported, the three
correlation scopes, a linked grid across files, materials, geometry and a
factor chain. Its header says which numbers were chosen to make an assertion
exact.

What is asserted here is mostly **not** that the reader returns something, but
that it returns the thing the specification says. The two places worth naming:

* the covariance is the sum of the shared components, so every off-diagonal
  entry is a number this file can state in closed form, and does;
* a comparison's C/E divides by the denominator *in the declared convention*,
  which for the fixture means times 0.98. A reader that forgets it is out by
  2 %, and ``test_comparison_recompute_matches_published`` is what notices.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import kika.sinbad as sinbad
from kika.sinbad.exceptions import (
    AmbiguousLabelError,
    BenchmarkMismatchError,
    ContentTypeError,
    CorrelationNotStatedError,
    IncompleteBudgetError,
    LabelNotFoundError,
    SinbadError,
    SinbadFormatError,
)

DATA = Path(__file__).parent / "data" / "mini"
BENCHMARK = DATA / "mini.xml"


@pytest.fixture
def b():
    return sinbad.read(BENCHMARK)


# -- opening ---------------------------------------------------------------


def test_read_a_file_and_a_directory_are_the_same(b):
    from_directory = sinbad.read(DATA)
    assert from_directory.id == b.id
    assert from_directory.data.labels == b.data.labels


def test_a_calculations_file_is_not_a_benchmark():
    with pytest.raises(SinbadFormatError, match="calculations file"):
        sinbad.read(DATA / "calculations" / "lab-code-1.0.xml")


def test_not_a_sinbad_file(tmp_path):
    path = tmp_path / "other.xml"
    path.write_text("<something/>")
    with pytest.raises(SinbadFormatError, match="root <something>"):
        sinbad.read(path)


def test_calculations_are_opened_with_the_benchmark(b):
    assert b.calculations.labels == ["lab-code-1.0"]
    assert sinbad.read(BENCHMARK, calculations=False).calculations.labels == []


# -- the entry blocks ------------------------------------------------------


def test_identity(b):
    assert b.short_code == "mini"
    assert b.id == "TST-ATN-BLK-STR-SUR-001-R"
    assert b.title == "Mini fixture benchmark"
    assert b.format_version == "0.3"
    assert b.identification.domain == "TST"
    assert b.identification.related[0].short_code == "mini2"


def test_documentation(b):
    assert [a.name for a in b.documentation.authors] == ["A. Tester"]
    assert b.documentation.authors[0].affiliations == ("Nowhere",)
    assert b.documentation.contributors[0].contributor_type == "Other"
    assert b.year == 1990
    assert b.documentation.bibitem("1").text.startswith("A. Tester")


def test_status_issues_and_absences(b):
    assert b.status.availability == "unrestricted"
    assert b.status.quality.rating == "fixture"
    assert b.status.quality.reservations == ("everything",)
    assert [i.label for i in b.issues] == ["F1"]
    assert b.issues[0].about == ("reactionRate-Al27",)
    assert len(b.absences) == 2
    assert b.absences[0].kind == "not stated"


def test_detectors_and_positions(b):
    assert b.detectors.labels == ["det-Al27", "det-Au197"]
    gold = b.detectors["det-Au197"]
    assert gold.target == "Au197"
    assert gold.dimensions["diameter"].value == 12.7
    assert gold.dimensions["mass"].min == 0.12  # a range, not a double
    assert gold.cover.material == "Cd"
    assert gold.cover.dimensions["thickness"].unit == "inch"
    assert b.positions["A3"].shield_thickness == 10.0
    assert b.positions["A3"].layer == "gap-A3"


def test_definitions_resolve_from_a_data_object(b):
    obj = b["reactionRate-Al27"]
    assert obj.normalisation.label == "power30kW"
    assert obj.normalisation.value.value == 30
    assert obj.normalisation.value.unit == "kW"
    assert obj.convention.basis == "includes the background"
    assert [d.label for d in obj.detectors] == ["det-Al27"]


# -- tables ----------------------------------------------------------------


def test_table_with_td_rows_and_a_blank_cell(b):
    table = b["reactionRate-Al27"].table
    assert table.nrows == 4
    assert table.names == [
        "position", "shieldThickness", "reactionRate", "countingStatistics", "totalSd",
    ]
    assert list(table["position"]) == ["A1", "A2", "A3", "A4"]
    assert table["reactionRate"][0] == pytest.approx(1.0e-20)
    assert np.isnan(table["reactionRate"][3])  # the blank cell, not a zero
    assert np.isnan(table["totalSd"][3])


def test_table_with_a_whitespace_body(b):
    table = b.calculations["lab-code-1.0"]["selfShieldingFactors"].table
    assert table.nrows == 3
    assert table["shieldThickness"][2] == 10.0
    assert table["factor"][2] == pytest.approx(0.980)


def test_column_roles(b):
    table = b["reactionRate-Al27"].table
    assert [c.name for c in table.independent] == ["position", "shieldThickness"]
    assert [c.name for c in table.value_columns] == ["reactionRate"]
    assert table.column("totalSd").kind == "total"
    assert table.column("position").is_text
    assert table.units()["reactionRate"] == "1/s"


def test_a_table_with_several_value_columns_refuses_to_guess(b):
    calculated = b.calculations["lab-code-1.0"]["calculated-Al27"].table
    with pytest.raises(ContentTypeError, match="2 value columns"):
        _ = calculated.values


def test_asking_a_geometry_for_its_table(b):
    with pytest.raises(ContentTypeError, match="not a table"):
        _ = b["assemblyGeometry"].table


# -- corrections and conventions -------------------------------------------


def test_correction_declared_and_not_applied(b):
    obj = b["reactionRate-Al27"]
    correction = obj.corrections[0]
    assert correction.kind == "background"
    assert correction.applied is False
    assert correction.relative == pytest.approx(0.02)
    assert correction.factor() == pytest.approx(0.98)
    assert obj.corrected("backgroundSubtracted")[0] == pytest.approx(0.98e-20)
    assert obj.values[0] == pytest.approx(1.0e-20)  # the stored values are untouched


def test_corrected_to_its_own_convention_is_the_stored_values(b):
    obj = b["reactionRate-Au197"]
    assert obj.convention_label == "backgroundSubtracted"
    assert obj.corrected("backgroundSubtracted")[0] == pytest.approx(5.0e-15)


def test_a_correction_without_a_magnitude_cannot_be_applied(b):
    with pytest.raises(SinbadError, match="not reported"):
        b["reactionRate-Au197"].corrected("selfShielded")


def test_a_convention_the_object_cannot_reach(b):
    with pytest.raises(SinbadError, match="declares no correction"):
        b["reactionRate-Al27"].corrected("selfShielded")


# -- uncertainty -----------------------------------------------------------


def test_budget_components_and_their_scopes(b):
    budget = b["reactionRate-Al27"].uncertainty_budget
    assert budget.names == ["countingStatistics", "calibration", "platePower"]
    assert budget["countingStatistics"].is_per_point
    assert budget["platePower"].coverage_factor == 2.0
    # 8 % at 2 s.d. is 4 % at 1 s.d.
    assert budget["platePower"].relative()[0] == pytest.approx(0.04)
    assert budget["calibration"].relative()[0] == pytest.approx(0.03)


def test_budget_total_reproduces_the_published_column(b):
    obj = b["reactionRate-Al27"]
    total = obj.uncertainty_budget.total(obj.table)
    # 1 % / 2 % / 4 % counting, 3 % calibration, 4 % plate power, in quadrature
    assert total[:3] == pytest.approx([0.05099, 0.05385, 0.06403], abs=5e-5)
    assert obj.uncertainty[:3] == pytest.approx([0.051, 0.054, 0.064])


def test_covariance_is_the_sum_of_the_shared_components(b):
    matrix, index = b.covariance(relative=True)
    # four measured points: Al27 A1-A3 (A4 is blank) and Au197 A1-A2
    assert [label for label, _ in index] == (
        ["reactionRate-Al27"] * 3 + ["reactionRate-Au197"] * 2
    )
    assert [position for _, position in index] == ["A1", "A2", "A3", "A1", "A2"]
    assert matrix.shape == (5, 5)
    assert np.allclose(matrix, matrix.T)
    # diagonal: the total, squared
    assert matrix[0, 0] == pytest.approx(0.01**2 + 0.03**2 + 0.04**2)
    # same detector: calibration and plate power, no counting statistics
    assert matrix[0, 1] == pytest.approx(0.03**2 + 0.04**2)
    # different detectors: only what is within-entry
    assert matrix[0, 3] == pytest.approx(0.04**2)


def test_absolute_covariance_scales_by_the_values(b):
    relative, _ = b.covariance(relative=True)
    absolute, index = b.covariance()
    values = np.array([1.0e-20, 2.0e-21, 3.0e-22, 5.0e-15, 4.0e-15])
    assert np.allclose(absolute, relative * np.outer(values, values))


def test_correlation_has_a_unit_diagonal(b):
    matrix, _ = b.correlation()
    assert np.allclose(np.diag(matrix), 1.0)
    assert matrix[0, 3] == pytest.approx(
        0.04**2 / np.sqrt((0.01**2 + 0.03**2 + 0.04**2) * (0.01**2 + 0.02**2 + 0.04**2))
    )


def test_a_blank_point_carries_no_uncertainty(b):
    _, index = b["reactionRate-Al27"].covariance()
    assert [position for _, position in index] == ["A1", "A2", "A3"]


# -- other containers ------------------------------------------------------


def test_materials(b):
    materials = b["materials"].content
    assert materials.names == ["mildSteel1", "fuel2"]
    assert materials["mildSteel1"].density == 7.850
    assert materials["mildSteel1"].total == pytest.approx(1.0)
    assert materials["fuel2"].nuclides[1].name == "U235"
    frame = materials.to_dataframe()
    assert len(frame) == 4
    assert set(frame["units"]) == {"weight fraction"}


def test_geometry(b):
    geometry = b["assemblyGeometry"].content
    assert len(geometry.layers) == 8
    assert geometry.layer("slab-01").thickness == pytest.approx(4.5)
    assert geometry.layer("slab-01").material == "mildSteel1"
    assert geometry.shapes[0].lengths["length_z"].value == 16.5
    assert len(geometry.to_dataframe()) == 8


def test_factor_chain_recomputes_its_published_result(b):
    chain = b["sourceStrength"].content
    assert len(chain) == 3
    assert chain["platePower"].value.uncertainty.standard == pytest.approx(2.0e-5)
    assert chain.recompute() == pytest.approx(chain.result.value)


def test_gridded2d_shape_and_grids(b):
    gridded = b["sourceDistribution-xy"].content
    assert gridded.shape == (3, 2)
    assert gridded.values[2, 1] == 6.0        # highest grid index first
    assert gridded.grid("y").size == 3
    assert gridded.grid("x").centers == pytest.approx([-1.0, 1.0])
    assert gridded.unit == "1/(cm**3*s)"
    assert len(gridded.to_dataframe()) == 6


def test_a_grid_is_a_group_structure(b):
    content = b.calculations["lab-code-1.0"]["groupStructure-MINI3"].content
    assert content.size == 3                  # four boundaries, three groups
    assert content.grid.unit == "eV"
    assert len(content.to_dataframe()) == 3


# -- the join between the files --------------------------------------------


def test_a_linked_grid_resolves_across_files(b):
    response = b.calculations["lab-code-1.0"]["response-Al27"].content
    assert response.values.shape == (3,)
    assert response.grid("energy").values[0] == 1.0e7
    assert response.unit == "b"


def test_a_calculations_file_borrows_the_benchmarks_labels(b):
    calculations = b.calculations["lab-code-1.0"]
    assert calculations["reactionRate-Al27"] is b["reactionRate-Al27"]
    assert calculations["power30kW"].basis == "reactor power"


def test_a_benchmark_reaches_into_its_calculations(b):
    assert b["calculated-Al27"].nature == "calculated"
    assert b["CE-Al27"].operator == "ratio"


def test_an_unknown_label(b):
    with pytest.raises(LabelNotFoundError):
        b["no-such-thing"]
    assert "no-such-thing" not in b


def test_comparison_recompute_matches_published(b):
    comparison = b.calculations["lab-code-1.0"].comparisons["CE-Al27"]
    assert comparison.denominator_label == "reactionRate-Al27"
    frame = comparison.recompute()
    assert len(frame) == 6                    # three positions, two libraries
    assert frame["ratio"].tolist() == pytest.approx([1.0] * 6)
    published = comparison.to_dataframe()
    assert list(published["CE-LIBA"]) == [1.0, 0.9, 0.8]


def test_ce_collects_every_comparison(b):
    frame = b.ce()
    assert set(frame["series"]) == {"CE-LIBA", "CE-LIBB"}
    assert set(frame["reaction"]) == {"Al27(n,a)Na24"}
    assert len(frame) == 6
    wide = b.ce(wide=True)
    assert wide.shape == (3, 2)
    assert set(frame["against"]) == {"measured"}
    assert set(frame["calculation"]) == {"calc-libA", "calc-libB"}


def test_a_changed_benchmark_is_reported(b, tmp_path):
    calculations = b.calculations["lab-code-1.0"]
    assert calculations.matches_benchmark is False  # the fixture cites a wrong sha1
    assert not b.check()["ok"].all()

    copy = tmp_path / "mini"
    shutil.copytree(DATA, copy)
    real = b.document.checksum()
    path = copy / "calculations" / "lab-code-1.0.xml"
    text = path.read_text().replace("0" * 40, real)
    assert real in text
    path.write_text(text)
    fixed = sinbad.read(copy / "mini.xml")
    assert fixed.calculations["lab-code-1.0"].matches_benchmark is True
    assert fixed.check()["ok"].all()


# -- external files --------------------------------------------------------


def test_external_files_are_verified_against_the_entry(b):
    frame = b.verify_files(DATA).set_index("label")
    assert frame.loc["file-source", "ok"] is True
    assert frame.loc["file-stale", "ok"] is False
    assert "archive" in frame.loc["file-inside", "note"]


def test_resolving_a_file_inside_an_archive(b):
    with pytest.raises(SinbadError, match="archive"):
        b.files["file-inside"].resolve(DATA)
    assert b.files["file-source"].resolve(DATA).exists()


# -- frames ----------------------------------------------------------------


def test_to_dataframe_stacks_the_measured_tables(b):
    frame = b.to_dataframe()
    assert set(frame["object"]) == {"reactionRate-Al27", "reactionRate-Au197"}
    assert len(frame) == 6                    # 4 + 2 rows, blanks included

    corrected = b.to_dataframe(convention="backgroundSubtracted")
    al27 = corrected[corrected["object"] == "reactionRate-Al27"]
    assert al27["reactionRate"].iloc[0] == pytest.approx(0.98e-20)
    assert set(corrected["convention"]) == {"backgroundSubtracted"}


def test_filtering_the_data_objects(b):
    assert len(b.data(quantity="reaction rate")) == 2
    # the materials and the geometry are measured too -- nature is not "is a table"
    assert len(b.data(nature="measured")) == 4
    assert b.data(detector="Al27").labels == ["reactionRate-Al27"]
    assert b.data(kind="geometry").labels == ["assemblyGeometry"]
    assert b.data.quantities[0] == "material composition"


def test_summary_mentions_what_the_entry_holds(b):
    text = b.summary()
    assert "Mini fixture benchmark" in text
    assert "det-Al27" in text
    assert "measured points 5" in text
    assert "lab-code-1.0" in text
    assert "[benchmark has changed]" in text


# -- interop ---------------------------------------------------------------


def test_gridded_to_gnds_axes(b):
    from kika.nuclear_data.model import Axes as ModelAxes

    axes, values = b.calculations["lab-code-1.0"]["response-Al27"].content.to_gnds()
    assert isinstance(axes, ModelAxes)
    assert axes.dependent.label == "crossSection"
    assert axes.dependent.unit == "b"
    assert values.shape == (3,)


def test_a_unit_gnds_cannot_spell_is_dropped_not_raised(b):
    # 1/(cm**3*s) does not parse today; building the axes must still work.
    axes, _ = b["sourceDistribution-xy"].content.to_gnds()
    assert axes.dependent.label == "sourceDensity"
    assert axes.dependent.unit == ""


def test_check_units_reports_what_would_be_refused(b):
    from kika.sinbad.gnds import check_units

    frame = check_units(b).set_index("unit")
    assert frame.loc["1/s", "parses"] is np.True_ or frame.loc["1/s", "parses"] is True
    assert not frame.loc["%", "parses"]
    assert not frame.loc["1/(cm**3*s)", "parses"]


def test_materials_to_kika(b):
    collection = b["materials"].content.to_kika_materials()
    assert len(collection) == 2
    steel = collection.by_id[1]
    assert steel.name == "mildSteel1"
    assert steel.fraction_type == "wo"
    assert steel.density == 7.850
    assert "26000" in steel.to_mcnp()          # Fe0 became natural iron


# -- import cost -----------------------------------------------------------


def test_reading_an_entry_does_not_wake_the_gnds_model():
    """Opening a benchmark must not import :mod:`kika.nuclear_data.model`.

    The model is thirty modules describing an evaluated nuclear-data file, and
    ``kika/nuclear_data/model/tests/test_dormancy.py`` keeps it unreachable from
    a plain ``import kika``. A shielding entry has no business waking it: the
    translation lives in :mod:`kika.sinbad.gnds` and happens when it is asked
    for. It is also what lets this reader stand on numpy alone.

    Run in a subprocess, because by the time this module is collected pytest
    has imported everything. pandas and matplotlib are not asserted on here:
    ``kika/__init__.py`` imports them itself, so this test could say nothing
    about ``kika.sinbad``'s own cost.
    """
    code = textwrap.dedent(
        """
        import sys
        import kika.sinbad as sinbad
        b = sinbad.read(sys.argv[1])
        assert b.short_code == "mini"
        assert b["reactionRate-Al27"].values[0] > 0
        assert b["reactionRate-Al27"].covariance()[0].shape == (3, 3)
        print(",".join(sorted(m for m in sys.modules
                              if m.startswith("kika.nuclear_data.model"))))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(BENCHMARK)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", f"model woken by reading: {result.stdout.strip()}"


# -- what a wrong answer would look like -----------------------------------


def test_an_ambiguous_fragment_says_so_rather_than_no_such_thing(b):
    """A fragment matching several objects is ambiguous, not missing.

    Look-up accepts a fragment as a convenience, and the failure that costs
    time is the one that answers "no detector 'Al'" when the entry holds two
    of them.
    """
    with pytest.raises(AmbiguousLabelError, match="matches 2"):
        _ = b.data["reactionRate-A"]
    with pytest.raises(LabelNotFoundError, match="no data object"):
        _ = b.data["reactionRate-Xx"]
    assert isinstance(AmbiguousLabelError("x"), KeyError)


def test_a_multi_column_table_is_not_stamped_with_a_convention_it_is_not_in(b):
    """The trap: a frame labelled ``backgroundSubtracted`` that never was.

    ``corrected()`` needs one value column to know what to correct, so a
    calculated table of several libraries cannot be brought to another
    convention as one frame. Writing the column anyway would hand back numbers
    in one convention under the name of another.
    """
    calculations = b.calculations["lab-code-1.0"]
    stored = calculations["calculated-Al27"].table["reactionRate-LIBA"].copy()

    # its own convention is a no-op, and is allowed
    same = calculations.data(kind="table").to_dataframe(convention="backgroundSubtracted")
    assert (same[same["object"] == "calculated-Al27"]["reactionRate-LIBA"].to_numpy()
            == pytest.approx(stored))

    with pytest.raises(SinbadError, match="value columns"):
        calculations.data(kind="table").to_dataframe(convention="asMeasured")


def test_a_per_point_component_falls_back_to_its_own_confidence_level():
    """§2.3 puts the level on the column; a file that puts it on the component
    must not be read at 1 s.d. when it says 2."""
    import xml.etree.ElementTree as ET

    from kika.sinbad.content import Table
    from kika.sinbad.uncertainty import UncertaintyComponent

    table = Table(ET.fromstring(
        '<table rows="1" columns="2">'
        '  <columnHeaders>'
        '    <column index="0" name="rate" unit="1/s" role="value"/>'
        '    <column index="1" name="stat" unit="%" role="uncertainty" kind="component"/>'
        '  </columnHeaders>'
        '  <data sep="tr"><tr sep="td"><td>1.0</td><td>8.0</td></tr></data>'
        '</table>'
    ))
    component = UncertaintyComponent(name="stat", column="stat", confidence_level="2 s.d.")
    assert component.relative(table)[0] == pytest.approx(0.04)


def test_the_subpackage_is_reachable_from_a_plain_import_kika():
    """``import kika`` must find it without importing it -- the reason anyone
    who does not already know the subpackage exists will ever find it."""
    code = textwrap.dedent(
        """
        import sys
        import kika
        assert "kika.sinbad" not in sys.modules, "imported eagerly"
        assert "sinbad" in dir(kika)
        assert kika.sinbad.read is not None
        assert "kika.sinbad" in sys.modules
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


def test_a_typed_column_that_is_not_text_is_still_read_as_numbers():
    """§5.4.3 ``types`` names a type; only the text ones are text.

    Reading every typed column as text turns ``types="Integer32"`` into a
    column of strings, and every arithmetic on it into a TypeError far from
    here.
    """
    import xml.etree.ElementTree as ET

    from kika.sinbad.content import Table

    table = Table(ET.fromstring(
        '<table rows="1" columns="3">'
        '  <columnHeaders>'
        '    <column index="0" name="position" role="independent" types="UTF8Text"/>'
        '    <column index="1" name="group" role="independent" types="Integer32"/>'
        '    <column index="2" name="rate" unit="1/s" role="value"/>'
        '  </columnHeaders>'
        '  <data sep="tr"><tr sep="td"><td>A2</td><td>7</td><td>1.5</td></tr></data>'
        '</table>'
    ))
    assert table.column("position").is_text is True
    assert table["position"][0] == "A2"
    assert table.column("group").is_text is False
    assert table["group"][0] == pytest.approx(7.0)
    assert table.column("rate").types is None


def test_the_covariance_is_built_by_component_not_cell_by_cell(b):
    """The rule is a sum of masked outer products, and it must stay symmetric.

    The cell-by-cell form read the correlation scope off the left-hand point
    only, so a file that gave one component two scopes produced a matrix that
    disagreed with its own transpose.
    """
    matrix, index = b.covariance()
    assert np.array_equal(matrix, matrix.T)
    relative, _ = b.covariance(relative=True)
    assert np.array_equal(relative, relative.T)
    assert len(index) == matrix.shape[0]


def test_check_reports_the_calculations_not_the_file_against_itself(b):
    """``check()`` holds statements that can fail.

    The benchmark's own sha1 compared with itself was a row that read ``ok``
    whatever was wrong with the entry; it is :attr:`checksum` now.
    """
    frame = b.check()
    assert list(frame["what"].unique()) == ["calculations -> benchmark sha1"]
    assert len(frame) == len(b.calculations)
    assert b.checksum == b.document.checksum()

    alone = sinbad.read(BENCHMARK, calculations=False)
    assert alone.check().empty
    assert list(alone.check().columns) == ["what", "name", "expected", "found", "ok"]


def test_a_calculations_file_of_another_entry_is_refused(b, tmp_path):
    """A changed sha1 is a warning; a different entry is not.

    The labels a calculations file borrows would resolve against a benchmark
    it was never written for. One identifier disagreeing is a name that has
    moved on and is tolerated; every one of them disagreeing is a different
    entry, and is refused.
    """
    copy = tmp_path / "mini"
    shutil.copytree(DATA, copy)
    path = copy / "calculations" / "lab-code-1.0.xml"

    # one identifier out of step is a stale name, and still opens
    path.write_text(path.read_text().replace('shortCode="mini"', 'shortCode="other"'))
    assert sinbad.read(copy / "mini.xml").calculations["lab-code-1.0"] is not None

    # both out of step is another entry, and does not
    path.write_text(path.read_text().replace(b.id, "TST-OTHER-001-R"))
    with pytest.raises(BenchmarkMismatchError, match="not of"):
        sinbad.read(copy / "mini.xml")


# -- v0.4: an object at one position, partial budgets, calculation ratios --


def calc(b):
    return b.calculations["lab-code-1.0"]


def test_an_object_at_one_position(b):
    spectrum = calc(b)["spectrum-LIBA-A2"]
    assert spectrum.position_label == "A2"
    assert spectrum.position.shield_thickness == pytest.approx(5.0)
    assert spectrum.calculated_by.label == "calc-libA"
    assert calc(b).data(position="A2").labels == ["spectrum-LIBA-A2"]
    assert calc(b).data(calculated_by="calc-libA").labels == ["spectrum-LIBA-A2"]
    assert "at position     A2" in spectrum.summary()
    # not the position column of a table
    assert b["reactionRate-Al27"].position is None


def test_a_component_given_at_some_positions(b):
    budget = calc(b)["mc-Al27-libA"].uncertainty_budget
    nuclear = budget["nuclearData"]
    assert nuclear.is_partial and nuclear.is_quantified
    assert nuclear.at == {"A1": 0.0, "A3": 24.0}
    unnamed = budget["modelApproximations"]
    assert not unnamed.is_quantified and unnamed.status == "not quantified"
    assert budget.unquantified == [unnamed]
    assert budget.partial == [nuclear]
    table = calc(b)["mc-Al27-libA"].table
    assert budget.missing(table) == {"nuclearData": ["A2"]}
    assert budget.complete_at(table) == ["A1", "A3"]
    frame = budget.to_dataframe(table).set_index("component")
    assert frame.loc["nuclearData", "as_published"] == "at A1, A3"
    assert frame.loc["modelApproximations", "as_published"] == "not quantified"


def test_a_partial_budget_recombines_to_its_published_total(b):
    obj = calc(b)["mc-Al27-libA"]
    # 3-4-5 at A1, 3-4-12-13 at A3; nothing is known at A2
    uncertainty = obj.uncertainty
    assert uncertainty[[0, 2]] == pytest.approx([0.05, 0.13])
    assert np.isnan(uncertainty[1])
    at = obj.uncertainty_budget.by_position(obj.table)
    assert list(at.index) == ["A1", "A3"]
    assert at["total"].tolist() == pytest.approx([0.05, 0.13])
    assert at["published_total"].tolist() == pytest.approx([0.05, 0.13])


def test_no_covariance_from_a_partial_budget(b):
    obj = calc(b)["mc-Al27-libA"]
    with pytest.raises(IncompleteBudgetError) as caught:
        obj.covariance()
    error = caught.value
    assert error.label == "mc-Al27-libA"
    assert error.missing == {"nuclearData": ["A2"]}
    assert error.complete_at == ["A1", "A3"]
    message = str(error)
    assert "nuclearData: given only at A1, A3 (invented TAB. 8)" in message
    assert "modelApproximations: named by the entry, not quantified" in message
    assert "complete at: A1, A3" in message
    assert "by_position" in message


def test_an_unquantified_component_is_left_out_with_a_warning(b):
    obj = calc(b)["mc-Al27-libB"]
    with pytest.warns(UserWarning, match="modelApproximations"):
        matrix, _ = obj.covariance(relative=True)
    assert np.diag(matrix) == pytest.approx([0.02 ** 2] * 3)
    assert obj.uncertainty == pytest.approx([0.02] * 3)


def test_a_ratio_of_two_calculations_is_not_a_ce(b):
    ratio = calc(b).comparisons["ratio-B-A"]
    assert ratio.against == "calculated"
    assert calc(b).comparisons["CE-Al27"].against == "measured"
    assert "ratio-B-A" not in set(b.ce()["comparison"])
    both = b.ce(between_calculations=True)
    only = both[both["comparison"] == "ratio-B-A"]
    assert set(only["against"]) == {"calculated"}
    assert set(only["calculation"]) == {"ratio-B-A"}
    assert ratio.recompute()["ratio"].tolist() == pytest.approx([1.0] * 3)


def test_plot_ce_draws_one_line_per_run(b):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    ax = sinbad.plot_ce(b)
    labels = [line.get_label() for line in ax.get_lines() if not line.get_label().startswith("_")]
    assert labels == ["lab-code-1.0 calc-libA", "lab-code-1.0 calc-libB"]


# -- v0.5: correlations not stated, numbers in an external file -------------


@pytest.fixture
def without_scopes(tmp_path):
    """The fixture as v0.5 writes an entry that does not state its correlations."""
    copy = tmp_path / "mini"
    shutil.copytree(DATA, copy)
    path = copy / "mini.xml"
    text = path.read_text(encoding="utf-8")
    text = re.sub(r'\s+correlationScope="[^"]*"', "", text)
    path.write_text(text.replace('covariance="from components"', 'covariance="not available"'),
                    encoding="utf-8")
    return path


def test_a_correlation_the_entry_does_not_state_is_not_read_as_none(without_scopes):
    b = sinbad.read(without_scopes)
    rate = b["reactionRate-Al27"]
    assert [c.correlation_scope for c in rate.uncertainty_budget] == [None, None, None]
    with pytest.raises(CorrelationNotStatedError) as caught:
        b.covariance()
    assert caught.value.label == "reactionRate-Al27"
    assert caught.value.components == ["countingStatistics", "calibration", "platePower"]
    # What each point is known to is not affected.
    assert rate.uncertainty[:3] == pytest.approx([0.051, 0.054, 0.064])


def test_a_budget_that_declares_no_covariance_gives_none(tmp_path):
    copy = tmp_path / "mini"
    shutil.copytree(DATA, copy)
    path = copy / "mini.xml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        'covariance="from components"', 'covariance="not available"'), encoding="utf-8")
    with pytest.raises(CorrelationNotStatedError, match="not available"):
        sinbad.read(path)["reactionRate-Al27"].covariance()


def test_numbers_in_an_external_file(tmp_path):
    copy = tmp_path / "mini"
    shutil.copytree(DATA, copy)
    path = copy / "mini.xml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "    </dataObjects>",
        '<dataObject label="map" quantity="source distribution" nature="evaluated">'
        '<externalFile path="maps/source.h5" format="hdf5"/></dataObject></dataObjects>'),
        encoding="utf-8")
    content = sinbad.read(path)["map"].content
    assert content.file.path == "maps/source.h5"
    assert content.to_dict() == {"kind": "externalFile", "view": "file", "ref": None,
                                 "path": "maps/source.h5", "format": "hdf5", "archive": None}


# -- one plain form for every object, and the entries of a folder -----------


def test_every_object_has_a_plain_form(b):
    objects = list(b.data) + [o for c in b.calculations for o in c.data]
    views = set()
    for obj in objects:
        plain = obj.to_dict()
        json.dumps(plain, allow_nan=False)
        assert plain["label"] == obj.label
        views.add(plain["content"]["view"])
        assert "content" not in obj.to_dict(content=False)
    assert views == {"table", "grid", "gridded", "materials", "geometry", "factors"}


def test_the_plain_form_of_a_table(b):
    plain = b["reactionRate-Al27"].to_dict()
    columns = {c["name"]: c for c in plain["content"]["columns"]}
    assert columns["position"]["values"] == ["A1", "A2", "A3", "A4"]
    assert columns["reactionRate"]["unit"] == "1/s"
    assert columns["reactionRate"]["values"] == [1.0e-20, 2.0e-21, 3.0e-22, None]
    assert plain["uncertainty"] == pytest.approx([0.051, 0.054, 0.064, None])
    power = plain["uncertainty_budget"]["components"][2]
    assert (power["relative"], power["as_published"]) == (0.04, "8%")
    assert plain["corrections"][0]["magnitude"]["value"] == 2


def test_a_container_this_version_does_not_model_keeps_its_xml(tmp_path):
    copy = tmp_path / "mini"
    shutil.copytree(DATA, copy)
    path = copy / "mini.xml"
    path.write_text(path.read_text(encoding="utf-8").replace(
        "    </dataObjects>",
        '<dataObject label="later" quantity="event list" nature="measured">'
        '<eventList n="2">1 2</eventList></dataObject></dataObjects>'), encoding="utf-8")
    content = sinbad.read(path)["later"].to_dict()["content"]
    assert content == {"kind": "eventList", "view": "raw", "xml": '<eventList n="2">1 2</eventList>'}


def test_find_entries(tmp_path):
    shutil.copytree(DATA, tmp_path / "Benchmarks" / "mini")
    (tmp_path / "Benchmarks" / "other.xml").write_text("<something/>")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "bad.xml").write_text("<sinbad><open></sinbad>")
    bad, mini = sinbad.find_entries(tmp_path)
    assert (mini.short_code, mini.title, mini.calculations) == ("mini", "Mini fixture benchmark", 1)
    assert (mini.identification.domain, mini.year, mini.error) == ("TST", 1990, None)
    assert sinbad.read(mini.path).id == mini.id
    assert bad.short_code == "bad" and "mismatched" in bad.error
    with pytest.raises(NotADirectoryError):
        sinbad.find_entries(tmp_path / "nowhere")


def test_the_convention_of_the_comparisons(b):
    assert b.comparison_convention == "backgroundSubtracted"
    assert sinbad.read(BENCHMARK, calculations=False).comparison_convention is None
