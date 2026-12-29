"""The MCP server, called as a client calls it, on the repository's micro-tapes."""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import anyio
import numpy as np
import pytest

mcp = pytest.importorskip("mcp")

from kika.mcp import Workspace, build_server
from kika.mcp import tools
from kika.mcp.tools import Curve
from kika.mcp.workspace import PathNotAllowed

TAPES = Path(__file__).resolve().parents[2] / "endf" / "tests" / "data"
FE56 = "micro_fe56_xs_and_angular.endf"
MN55 = "micro_mn55_mf2.endf"
NE22 = "micro_ne22_mf8_lmf6.endf"
TOOLS = {"list_evaluations", "describe_file", "get_values", "plot", "search_exfor", "get_exfor",
         "check_evaluation"}


@pytest.fixture(scope="module")
def ws():
    return Workspace([TAPES])


def _points(energies_ev, values):
    return json.dumps({"c5data": {
        "y": {"cvar": "y", "fam": "Data", "units": "B", "y": values, "dy": [0.1] * len(values)},
        "x1": {"cvar": "x1", "fam": "EN", "units": "EV", "x1": energies_ev}}, "x4data": []})


@pytest.fixture
def exfor_db(tmp_path):
    path = tmp_path / "x4.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE x4pro_ds (DatasetID TEXT, year1 INT, author1 TEXT, Targ1 TEXT, Proj TEXT, "
                 "MF INT, MT INT, ndat INT, quant1 TEXT, reacode TEXT)")
    conn.execute("CREATE TABLE x4pro_x5z (DatasetID TEXT, Subent TEXT, updated TEXT, jx5z TEXT)")
    for row in [("23365006", 2019, "Pirovano", "Fe-56", "n", 3, 2, 2, "CS", "26-FE-56(N,EL)26-FE-56,,SIG"),
                ("23662002", 2024, "Gkatis", "Fe-56", "n", 0, 0, 2, "CS", "26-FE-56(N,TOT),,TRN"),
                ("10000003", 1980, "Ratio", "Fe-56", "n", 3, 2, 2, "CS",
                 "(26-FE-56(N,EL)26-FE-56,,SIG)/(6-C-0(N,EL)6-C-0,,SIG)")]:
        conn.execute("INSERT INTO x4pro_ds VALUES (?,?,?,?,?,?,?,?,?,?)", row)
        conn.execute("INSERT INTO x4pro_x5z VALUES (?,?,?,?)",
                     (row[0], row[0][:5], "", _points([1.9948e6, 2.0163e6], [2.8, 2.7])))
    conn.commit()
    conn.close()
    return path


# ------------------------------------------------------------------ the protocol

def _calls(server, *calls):
    async def run():
        async with mcp.Client(server) as client:
            listed = await client.list_tools()
            return listed.tools, [await client.call_tool(name, arguments) for name, arguments in calls]
    return anyio.run(run)


def test_a_client_sees_read_only_tools_with_described_arguments():
    listed, _ = _calls(build_server([TAPES]))
    assert {t.name for t in listed} == TOOLS
    for tool in listed:
        assert tool.description and tool.annotations.read_only_hint
        for name, schema in tool.input_schema["properties"].items():
            assert "description" in json.dumps(schema), f"{tool.name}.{name} has no description"


def test_a_plot_reaches_the_client_as_an_image():
    _, (result,) = _calls(build_server([TAPES]),
                          ("plot", {"curves": [{"file": MN55, "mt": 102}], "x_range": [100, 5000]}))
    assert not result.is_error
    image, text = result.content
    assert image.type == "image" and image.mime_type == "image/png"
    assert json.loads(text.text)["curves"][0]["state"] == "reconstructed"


def test_an_error_tells_the_client_what_to_correct():
    _, (outside, missing) = _calls(
        build_server([TAPES]),
        ("describe_file", {"file": "/etc/hostname"}),
        ("get_values", {"curves": [{"file": FE56, "mt": 16}], "points": [1e6], "reconstruct": False}))
    assert outside.is_error and "outside the folders" in outside.content[0].text
    assert missing.is_error and "MT16" in missing.content[0].text


def test_the_command_serves_over_stdio_with_a_clean_stdout():
    """Through the real command: a stray print on stdout would break the protocol."""
    async def run():
        parameters = mcp.StdioServerParameters(command=sys.executable, args=["-m", "kika", "mcp", str(TAPES)])
        async with mcp.Client(mcp.stdio_client(parameters)) as client:
            return await client.call_tool("get_values", {"curves": [{"file": NE22, "mt": 102}], "points": [0.0253]})
    result = anyio.run(run)
    assert not result.is_error
    assert json.loads(result.content[0].text)["curves"][0]["values"][0] > 0


def test_the_command_refuses_a_missing_folder(tmp_path):
    done = subprocess.run([sys.executable, "-m", "kika", "mcp", str(tmp_path / "nowhere")],
                          capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert done.returncode == 2 and "not a folder" in done.stderr and done.stdout == ""


# ------------------------------------------------------------------ what may be read

def test_a_link_or_a_dotted_path_cannot_leave_the_folders(tmp_path):
    served, private = tmp_path / "served", tmp_path / "private"
    served.mkdir()
    private.mkdir()
    (private / "secret.endf").write_bytes((TAPES / FE56).read_bytes())
    ws = Workspace([served])
    with pytest.raises(PathNotAllowed):
        ws.resolve("../private/secret.endf")
    try:
        (served / "link.endf").symlink_to(private / "secret.endf")
    except OSError:
        pytest.skip("this system does not let a test create links")
    with pytest.raises(PathNotAllowed):
        ws.resolve("link.endf")
    assert tools.list_evaluations(ws)["files"] == []


def test_a_file_is_read_again_when_it_changes(tmp_path):
    path = tmp_path / "a.endf"
    path.write_bytes((TAPES / FE56).read_bytes())
    ws = Workspace([tmp_path])
    first = ws.parsed("a.endf")
    assert ws.parsed("a.endf") is first
    path.write_bytes((TAPES / MN55).read_bytes())
    assert ws.parsed("a.endf").isotope == "Mn55"


# ------------------------------------------------------------------ files

def test_the_same_nuclide_of_two_libraries_is_listed_twice(tmp_path):
    for library in ("jeff", "endfb"):
        (tmp_path / library).mkdir()
        (tmp_path / library / "fe56.endf").write_bytes((TAPES / FE56).read_bytes())
    ws = Workspace([tmp_path])
    for name in ("Fe56", "fe-56", "26056"):
        assert tools.list_evaluations(ws, nuclide=name)["total"] == 2
    assert tools.list_evaluations(ws, nuclide="Fe57")["total"] == 0


def test_describe_lists_the_reactions_of_each_file(ws):
    out = tools.describe_file(ws, FE56)
    assert out["format"] == "endf" and out["resonances"]
    assert {"mt": 102, "reaction": "(n,γ)"} in out["files"]["MF3"]


# ------------------------------------------------------------------ values

def test_values_are_the_reconstruction_and_not_the_background(ws):
    from kika.endf.read_endf import read_endf
    from kika.processing import pointwise_cross_sections

    sections, _ = pointwise_cross_sections(read_endf(str(TAPES / MN55)))
    energies = [0.0253, 337.0, 1.0e4]
    expected = np.interp(energies, sections[102].energies, sections[102].cross_sections)
    out = tools.get_values(ws, [Curve(MN55, 102)], points=energies)
    assert out["unit"] == "b" and out["curves"][0]["state"] == "reconstructed"
    assert out["curves"][0]["values"] == pytest.approx(expected, rel=1e-5)

    background = tools.get_values(ws, [Curve(MN55, 102)], points=energies, reconstruct=False)
    assert background["curves"][0]["state"] == "background"
    assert any("MF3 alone" in note for note in background["notes"])
    assert background["curves"][0]["values"][1] != pytest.approx(expected[1], rel=0.1)


def test_a_comparison_gives_percent_differences_from_the_first(ws):
    out = tools.get_values(ws, [Curve(MN55, 102), Curve(FE56, 102)], points=[0.0253, 1e30])
    first, second = out["curves"]
    assert "percent_difference_from_first" not in first
    ratio = second["values"][0] / first["values"][0]
    assert second["percent_difference_from_first"][0] == pytest.approx(100 * (ratio - 1), rel=1e-4)
    assert first["values"][1] is None and any(n.startswith("null") for n in out["notes"])


def test_group_averages_are_kikas(ws):
    from kika.algebra import LINLIN, group_averages

    edges = [1.0, 100.0, 1000.0, 1.0e4]
    section = ws.parsed(MN55).pendf[102]
    expected = group_averages(section.energies, section.cross_sections, LINLIN, edges)
    out = tools.get_values(ws, [Curve(MN55, 102)], group_edges=edges)
    assert out["curves"][0]["values"] == pytest.approx(expected, rel=1e-5)


def test_below_a_threshold_the_cross_section_is_zero():
    from kika.plotting import PlotData, PlotItem

    item = PlotItem(PlotData(x=np.array([2.0, 4.0]), y=np.array([0.0, 2.0])))
    assert tools._at(item, None, np.array([1.0, 3.0]), "cross_section").tolist() == [0.0, 1.0]
    assert np.isnan(tools._at(item, None, np.array([5.0]), "cross_section")[0])
    assert tools._averages(item, None, np.array([1.0, 3.0])).tolist() == [0.25]


def test_an_uncertainty_comes_on_the_groups_of_the_file(ws):
    tape = "micro_fe56_mf33.endf"
    out = tools.get_values(ws, [Curve(tape, 4)], "relative_uncertainty")
    curve = out["curves"][0]
    assert out["unit"] == "%" and len(curve["group_edges_eV"]) == len(curve["values"]) + 1
    last = len(curve["values"]) - 1
    middle = float(np.sqrt(curve["group_edges_eV"][last] * curve["group_edges_eV"][last + 1]))
    at = tools.get_values(ws, [Curve(tape, 4)], "relative_uncertainty", points=[middle])
    assert at["curves"][0]["values"][0] == curve["values"][last] > 0


def test_an_angular_distribution_integrates_to_one(ws):
    mu = np.linspace(-1, 1, 201)
    out = tools.get_values(ws, [Curve(FE56, 2)], "angular_distribution", points=mu.tolist(), energy=2e6)
    values = np.array(out["curves"][0]["values"])
    assert np.trapezoid(values, mu) == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize("arguments, message", [
    (dict(), "give points"),
    (dict(points=[1.0], group_edges=[1.0, 2.0]), "not both"),
    (dict(group_edges=[2.0, 1.0]), "increasing"),
    (dict(group_edges=[2.0]), "at least two"),
    (dict(quantity="angular_distribution", points=[0.0]), "incident energy"),
    (dict(quantity="angular_distribution", points=[2.0], energy=1e6), "cosines"),
    (dict(points=[float("nan")]), "finite"),
])
def test_an_impossible_request_says_why(ws, arguments, message):
    with pytest.raises(ValueError, match=message):
        tools.get_values(ws, [Curve(FE56, 2)], **arguments)


def test_curves_at_different_temperatures_are_noted():
    from kika.plotting import PlotData, PlotItem, Provenance

    items = [PlotItem(PlotData(x=[1], y=[1], provenance=Provenance(state=s, temperature=t)))
             for s, t in (("reconstructed", None), ("heated", 293.6), ("heated", 600.0))]
    notes = tools._notes(items)
    assert any("0 K" in n for n in notes) and any("[294, 600]" in n for n in notes)


def test_a_gnds_file_gives_the_values_of_its_tape(ws, tmp_path):
    import kika

    kika.write(kika.read(TAPES / MN55), tmp_path / "mn55.xml", format="gnds")
    both = Workspace([TAPES, tmp_path])
    out = tools.get_values(both, [Curve(MN55, 102), Curve("mn55.xml", 102)], points=[0.0253, 1.0e4])
    assert [c["state"] for c in out["curves"]] == ["reconstructed"] * 2
    assert out["curves"][1]["percent_difference_from_first"] == pytest.approx([0, 0], abs=0.3)


# ------------------------------------------------------------------ plots and EXFOR

def test_a_plot_closes_its_figure_and_leaves_the_others(ws):
    from matplotlib import pyplot as plt

    mine = plt.figure()
    before = plt.get_fignums()              # other tests may have left theirs open
    png, summary = tools.plot(ws, [Curve(MN55, 102), Curve(FE56, 102)], difference=True)
    assert png.startswith(b"\x89PNG") and len(summary["curves"]) == 2
    assert plt.get_fignums() == before
    plt.close(mine)


def test_exfor_is_searched_by_its_own_quantity_in_ev(exfor_db):
    ws = Workspace([TAPES], exfor_db)
    found = tools.search_exfor(ws, "Fe56", quantity="SIG")
    assert [d["dataset"] for d in found["datasets"]] == ["10000003", "23365006"]
    assert found["datasets"][1]["energy_min_eV"] == pytest.approx(1.9948e6)
    data = tools.get_exfor(ws, "23365006", max_rows=1)
    assert data["units"]["energy"] == "eV" and data["columns"]["energy"] == [pytest.approx(1.9948e6)]
    assert data["truncated"] and data["total_points"] == 2


def test_only_a_measured_cross_section_is_drawn_as_one(exfor_db):
    ws = Workspace([TAPES], exfor_db)
    png, summary = tools.plot(ws, [Curve(FE56, 2), Curve(exfor="23365006")])
    assert summary["curves"][1]["state"] == "measured"
    for transmission_or_ratio in ("23662002", "10000003"):
        with pytest.raises(ValueError, match="not a cross section"):
            tools.plot(ws, [Curve(exfor=transmission_or_ratio)])


def test_without_a_database_the_exfor_tools_say_how_to_give_one(monkeypatch):
    monkeypatch.delenv("KIKA_X4PRO_DB_PATH", raising=False)
    with pytest.raises(FileNotFoundError, match="--exfor"):
        tools.search_exfor(Workspace([TAPES]), "Fe-56")


# ------------------------------------------------------------------ checks

def test_a_check_counts_every_level_and_lists_the_worst_first(ws):
    out = tools.check_evaluation(ws, "micro_fe56_jendl_covcheck.endf", level="note")
    ranks = ["defect", "warn", "note"]
    listed = [ranks.index(f["level"]) for f in out["findings"]]
    assert listed == sorted(listed) and sum(out["counts"].values()) >= len(listed) > 0


def test_import_kika_does_not_load_the_server():
    code = "import sys, kika; sys.exit(any(m == 'mcp' or m.startswith(('mcp.', 'kika.mcp')) for m in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
