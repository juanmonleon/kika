"""The table the app draws says what kika does: the direct pairs are run, the others refused."""
from __future__ import annotations

from pathlib import Path

import pytest

import kika

DATA = Path(kika.__file__).parent
H1 = DATA / "endf" / "tests" / "data" / "data_checks" / "micro_h1_b81_clean.endf"
CH4 = DATA / "endf" / "tests" / "data" / "micro_tsl_sch4.endf"
H2, GRAPHITE = (DATA / "hdf5" / "tests" / "data" / name for name in ("H2.h5", "c_Graphite.h5"))
PLANNED = ("endf", "gnds", "ace", "hdf5", "g4ndl", "pendf")


def _files(kind, tmp_path):
    """A small file of each source format that takes no processing to make."""
    if kind == "thermal":
        kika.convert(GRAPHITE, tmp_path / "graphite.ace", format="ace")
        kika.convert(GRAPHITE, tmp_path / "g4", format="g4ndl")
        kika.convert(CH4, tmp_path / "ch4.gnds.xml")
        return {"hdf5": GRAPHITE, "ace": tmp_path / "graphite.ace", "endf": CH4, "gnds": tmp_path / "ch4.gnds.xml",
                "g4ndl": tmp_path / "g4" / "ThermalScattering" / "graphite"}
    kika.convert(H1, tmp_path / "h1.gnds.xml")
    kika.convert(H2, tmp_path / "h2.ace", format="ace")
    kika.convert(H1, tmp_path / "g4", format="g4ndl")
    return {"endf": H1, "gnds": tmp_path / "h1.gnds.xml", "hdf5": H2, "ace": tmp_path / "h2.ace",
            "g4ndl": tmp_path / "g4" / "H1"}


@pytest.mark.parametrize("kind", ["neutron", "thermal"])
def test_every_pair_does_what_the_table_says(tmp_path, kind):
    files = _files(kind, tmp_path)
    ran = set()
    for pair in kika.conversion_table(kind):
        source, target = pair["source"], pair["target"]
        if source not in files or target not in PLANNED:
            continue
        plan, = kika.conversion_plan([files[source]], target)
        assert plan["format"] == source
        by_convert = pair["how"] == "direct" or (
            kind == "neutron" and pair["how"] == "processed" and target == "g4ndl")
        assert (plan["refused"] is None) == by_convert, (pair, plan)
        if by_convert:
            entry, = kika.convert([files[source]], tmp_path / f"{source}-{target}", format=target).files
            assert entry["error"] is None and Path(entry["target"]["output"]).name.split(".")[0] == plan["output"].split(".")[0]
            ran.add((source, target))
    assert ran >= ({("hdf5", "ace"), ("ace", "gnds"), ("ace", "hdf5"), ("ace", "g4ndl"), ("g4ndl", "hdf5"), ("g4ndl", "ace"),
                    ("hdf5", "g4ndl")} if kind == "thermal" else
                   {("ace", "hdf5"), ("hdf5", "ace"), ("g4ndl", "gnds"), ("gnds", "g4ndl"), ("ace", "pendf"),
                    ("hdf5", "pendf")})


@pytest.mark.parametrize("kind", ["neutron", "thermal"])
def test_rows_and_columns_have_one_order_and_nothing_goes_unexplained(kind):
    table = kika.conversion_table(kind)
    formats = list(dict.fromkeys(p["source"] for p in table))
    assert [(p["source"], p["target"]) for p in table] == [(a, b) for a in formats for b in formats if a != b]
    assert all(p["note"] for p in table if p["how"] == "unavailable")
    assert all("temperature" in p["asks"] for p in table if p["how"] == "processed" and p["target"] != "g4ndl")
    with pytest.raises(ValueError):
        kika.conversion_table("photon")


def test_covariances_and_multigroup_libraries_are_told_apart():
    how = {(p["source"], p["target"]): p["how"] for p in kika.conversion_table()}
    assert [how["endf", t] for t in ("covariance", "multigroup")] == ["processed", "planned"]
    assert [how["ace", t] for t in ("covariance", "multigroup")] == ["unavailable", "planned"]


def test_a_library_of_g4ndl_is_converted_by_isotope(tmp_path):
    kika.convert(H1, tmp_path / "g4", format="g4ndl")
    entry, = kika.convert([tmp_path / "g4" / "H1"], tmp_path / "out", format="gnds").files
    assert entry["error"] is None and (tmp_path / "out" / "H1.gnds.xml").is_file()


def test_the_plan_gives_the_temperatures_of_an_hdf5_file_and_the_table_is_written_at_one(tmp_path):
    plan, = kika.conversion_plan([H2], "ace")
    assert plan["temperatures"] and plan["output"] == "H2.ace"
    entry, = kika.convert([H2], tmp_path, format="ace", temperatures=plan["temperatures"][0]).files
    assert entry["error"] is None


def test_a_constant_photon_yield_of_an_hdf5_file_goes_to_ace(tmp_path):
    """OpenMC holds it as a polynomial with no range (kika's H-2 from FUDGE's GNDS)."""
    from kika.nuclear_data.model import Polynomial1d
    suite = kika.read(H2)
    photon, = (p for r in suite.reactions if r.ENDF_MT == 102 for p in r.outputChannel.products if p.pid == "photon")
    label, = photon.multiplicity.forms
    photon.multiplicity.forms[label] = Polynomial1d(coefficients=[1.0], domainMin_=0.0, domainMax_=float("inf"))
    kika.write(suite, tmp_path / "h2.ace", format="ace", temperatures=kika.conversion_plan([H2], "ace")[0]["temperatures"][0])
    again = kika.read(tmp_path / "h2.ace")
    assert any(p.pid == "photon" for r in again.reactions if r.ENDF_MT == 102 for p in r.outputChannel.products)
