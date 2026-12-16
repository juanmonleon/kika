"""What a GNDS reader needs of the file kika writes from a tape: links, particles, products, schema."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import pytest

import kika
from kika.gnds.tests.test_encode import ENDF_SCHEMA_GAPS, _schemaErrors
from kika.nuclear_data.model.endf_conversion import matFromRule, matFromTable

DATA = Path(kika.__file__).parent / "endf" / "tests" / "data"

#: Cut tapes that state too little for a valid file: no complete reaction, no prompt spectrum.
INCOMPLETE = ("micro_li7_gas_mf33", "micro_u235_delayed")

TAPES = ["micro_ac227_fission_energy", "micro_am241_activation", "micro_am242m1_isomer_levels",
         "micro_c12_mf6", "micro_cd115m1_isomer_cascade", "micro_cm243_photons",
         "micro_cm250_chances_mf33", "micro_fe55_mf8_lmf6_isomer", "micro_fe56_photons",
         "micro_fe56_xs_and_angular", "micro_li6_mf6", "micro_li7_gas_mf33", "micro_n14_photons",
         "micro_os191_mf10_fission", "micro_pt190_photons", "micro_s36_photons",
         "micro_u235_delayed", "micro_u235_mf6", "micro_u235_photons"]


def _write(name, tmp_path):
    path = tmp_path / f"{name}.xml"
    kika.write(kika.read(DATA / f"{name}.endf", covariances=False), path, format="gnds")
    return path


def _paths(root):
    out = set()

    def walk(element, path):
        out.add(path)
        for child in element:
            # NNDC links a delayed family's neutron as ``.../product/multiplicity`` too.
            label = child.get("label")
            named = label and element.tag != "delayedNeutron"
            walk(child, f"{path}/{child.tag}" + (f"[@label='{label}']" if named else ""))

    walk(root, f"/{root.tag}")
    return out


def _products(root, mt):
    reaction = next(r for r in root.iterfind("reactions/reaction") if r.get("ENDF_MT") == str(mt))
    return Counter(p.get("pid") for p in reaction.iterfind("outputChannel/products/product"))


@pytest.mark.parametrize("name", TAPES)
def test_every_link_resolves_and_every_particle_is_in_pops(name, tmp_path):
    root = ET.parse(_write(name, tmp_path)).getroot()
    paths = _paths(root)
    links = {e.get("href") for e in root.iter() if (e.get("href") or "").startswith("/reactionSuite")}
    assert not {href for href in links if href not in paths}
    known = {e.get("id") for e in root.find("PoPs").iter() if e.get("id")}
    assert not {p.get("pid") for p in root.iter("product")} - known


@pytest.mark.parametrize("name", TAPES)
def test_every_level_has_an_energy(name, tmp_path):
    root = ET.parse(_write(name, tmp_path)).getroot()
    nuclides = list(root.find("PoPs").iter("nuclide"))
    assert nuclides
    for nuclide in nuclides:
        energy = nuclide.find("nucleus/energy/double")
        assert energy is not None, nuclide.get("id")
        if "_e" not in nuclide.get("id"):
            assert float(energy.get("value")) == 0.0


@pytest.mark.parametrize("name", [t for t in TAPES if t not in INCOMPLETE])
def test_the_file_follows_the_schema(name, tmp_path):
    errors = [e for e in _schemaErrors(_write(name, tmp_path))
              if not any(gap in e for gap in (*ENDF_SCHEMA_GAPS, "attribute 'date'"))]
    assert not errors


def test_products_the_tape_leaves_to_the_mt_are_named(tmp_path):
    root = ET.parse(_write("micro_fe56_xs_and_angular", tmp_path)).getroot()
    for mt, expected in ((2, {"n", "Fe56"}), (51, {"n", "Fe56_e1"}), (102, {"Fe57"})):
        mts = {r.get("ENDF_MT") for r in root.iterfind("reactions/reaction")}
        if str(mt) in mts:
            assert expected <= set(_products(root, mt)), mt


def test_a_mat_outside_the_table_crosses_gnds(tmp_path):
    source = (DATA / "micro_fe56_xs_and_angular.endf").read_text()
    tape = tmp_path / "moved.endf"
    tape.write_text("\n".join(re.sub(r"^(.{66})2631", r"\g<1>2634", line)
                              for line in source.split("\n")))
    suite = kika.read(tape, covariances=False)
    kika.write(suite, tmp_path / "moved.xml", format="gnds")
    back = kika.read(tmp_path / "moved.xml")
    kika.write(back, tmp_path / "back.endf", format="endf")
    mats = {line[66:70] for line in (tmp_path / "back.endf").read_text().split("\n")
            if line[70:72].strip() not in ("", "0", "-1")}
    assert mats == {"2634"}


@pytest.mark.parametrize("lr", [1, 40])
def test_a_breakup_gnds_has_no_node_for_keeps_its_lr_and_qm(lr, tmp_path):
    """JENDL-5's C-11 (LR=1, products in MF6) and O-16 (LR=40, an electron pair)."""
    lines = (DATA / "micro_s36_photons.endf").read_text().split("\n")
    head = next(i for i, line in enumerate(lines) if line[70:75] == " 3 51")
    lines[head + 1] = f" 0.000000+0{lines[head + 1][11:33]}{lr:11d}{lines[head + 1][44:]}"
    tape = tmp_path / "lr.endf"
    tape.write_text("\n".join(lines))
    kika.write(kika.read(tape, covariances=False), tmp_path / "lr.xml", format="gnds")
    kika.write(kika.read(tmp_path / "lr.xml"), tmp_path / "back.endf", format="endf")
    stated = kika.read(tape, covariances=False).findReactionByENDF_MT(51).provenance
    back = kika.read(tmp_path / "back.endf", covariances=False).findReactionByENDF_MT(51).provenance
    assert (stated.lr, stated.qm) == (lr, 0.0)
    assert (back.lr, back.qm) == (lr, 0.0)


@pytest.mark.parametrize("target, mat", [("Ge77", 3246), ("I123", 5313), ("C11", 622)])
def test_endf6_numbering_of_an_isotope_the_table_lacks(target, mat):
    class Suite:
        PoPs = None
    Suite.target = target
    assert matFromTable(Suite) is None
    assert matFromRule(Suite) == mat


def test_the_rule_says_nothing_where_the_numbering_is_irregular():
    class Suite:
        PoPs, target = None, "Es250"
    assert matFromRule(Suite) is None


def test_the_notes_on_a_moved_reaction_follow_it(tmp_path):
    """FUDGE's flags name the reaction where the file has it; the model has it elsewhere."""
    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags, reactionHref

    suite = kika.read(DATA / "micro_cm250_chances_mf33.endf", covariances=False)
    chance = suite.findReactionByENDF_MT(19)
    stated = [(f"{reactionHref(chance)}/outputChannel/Q", "QI=1.0")]
    flags = EndfConversionFlags(list(stated))
    suite.applicationData.entries.append(flags)
    kika.write(suite, tmp_path / "cm.xml", format="gnds")
    assert flags.conversions == stated
    assert (f"/fissionComponents/fissionComponent[@label='{chance.label}']/outputChannel/Q"
            in (tmp_path / "cm.xml").read_text(encoding="utf-8"))
    back = kika.read(tmp_path / "cm.xml")
    assert EndfConversionFlags.of(back).qiFor(reactionHref(back.findReactionByENDF_MT(19))) == 1.0


def test_a_level_qm_that_is_not_its_grounds_crosses_gnds(tmp_path):
    """JEFF-4.0 Cl-35 states MT601's QM 301 eV off MT600's."""
    lines = (DATA / "micro_s36_photons.endf").read_text().split("\n")
    head = next(i for i, line in enumerate(lines) if line[70:75] == " 3 51")
    lines[head + 1] = " 3.010000+2" + lines[head + 1][11:]
    tape = tmp_path / "qm.endf"
    tape.write_text("\n".join(lines))
    kika.write(kika.read(tape, covariances=False), tmp_path / "qm.xml", format="gnds")
    kika.write(kika.read(tmp_path / "qm.xml"), tmp_path / "back.endf", format="endf")
    back = kika.read(tmp_path / "back.endf", covariances=False)
    assert back.findReactionByENDF_MT(51).provenance.qm == 301.0


def test_points_kept_by_position_count_the_nodes_as_written():
    """JENDL-5 Pa-233 states one incident energy twice alike, and GNDS once: what is
    kept of a later node must not land on the one before."""
    import numpy as np

    from kika.gnds.tape_data import functionTables
    from kika.nuclear_data.model import XYs1d, XYs2d

    def named(*energies):
        table = XYs2d(function1ds=[
            XYs1d(xs=np.array([0.0, e]), ys=np.array([1.0, 0.0]), outerDomainValue=e)
            for e in energies])
        return [(path, form.outerDomainValue) for path, form in functionTables(table, nodes=[])]

    assert named(1.0, 2.0, 2.0, 3.0) == named(1.0, 2.0, 3.0)
    assert len(named(1.0, 2.0, 3.0)) == 3
