"""The photons of MF13 reach the ACE and the OpenMC file as the production the evaluation states.

N-14 of ENDF/B-VIII.1: MF13 on MT4, 28, 32, 103, 104, 105 and 107, the second and third with no MF3.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

import kika.algebra as A
from kika.ace.model_adapter.encode import encodeAce
from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite
from kika.endf.model_adapter.photons import statedProductions
from kika.hdf5.neutron_decode import decodeNeutron
from kika.hdf5.neutron_encode import encodeNeutron
from kika.hdf5.processing import _closed, _photonFlags, processSuite
from kika.processing.photon_production import productions

TAPE = Path(__file__).resolve().parents[2] / "endf/tests/data/micro_n14_photons.endf"
T = "294K"


@pytest.fixture(scope="module")
def suite():
    """The tape with an elastic of its own, which it lacks and an ACE table needs."""
    out = decodeReactionSuite(read_endf(str(TAPE)))[0]
    other = decodeReactionSuite(read_endf(str(TAPE.with_name("micro_ne20_covcheck.endf"))))[0]
    out.reactions.append(next(r for r in other.reactions if r.ENDF_MT == 2))
    return out


@pytest.fixture(scope="module")
def tape():
    """``{(MT, index from 1): (E, σ_γ)}`` of the tape."""
    sections = read_endf(str(TAPE)).mf[13].mt
    return {(mt, k + 1): (np.array(p.x), np.array(p.y)) for mt, s in sections.items() for k, p in enumerate(s.photons)}


@pytest.fixture(scope="module")
def processed(suite):
    return processSuite(suite, [293.6], endf=TAPE, omit=("urr", "kerma", "damage"), workers=1, thnmax=1.0e6)


@pytest.fixture(scope="module")
def tree(processed):
    return encodeNeutron(processed)


def _inside(x):
    """Points inside every interval, off the steps."""
    x = x[np.concatenate([[True], np.diff(x) > 1e-9 * x[1:]])]
    return (x[:-1, None] + np.diff(x)[:, None] * np.array([0.1, 0.5, 0.8])).ravel()


def test_the_ace_has_the_production_and_its_energies(processed, tape):
    ace = encodeAce(processed, T)[0]
    grid = np.asarray(ace.esz_block.energies) * 1e6
    entries = {k: e for k, e in ace.photon_production_xs.cross_sections.items() if e.mftype == 13}
    assert sorted(entries) == sorted(1000 * mt + k for mt, k in tape)
    for (mt, k), (x, y) in tape.items():
        entry = entries[1000 * mt + k]
        inner = x[(x > grid[0]) & (x < grid[-1])]
        assert np.min(np.abs(grid - inner[:, None]), axis=1).max() <= 1e-9 * inner.max()
        got = np.zeros(grid.size)
        got[entry.energy_grid_index - 1:][:len(entry.cross_sections)] = entry.cross_sections
        q = _inside(np.unique(np.concatenate([grid, inner])))
        assert np.allclose(np.interp(q, grid, got), A.evaluate(x, y, 2, q, outside="zero"), rtol=1e-9, atol=1e-12)


def test_the_openmc_file_has_them_on_one_redundant_reaction(tree, processed, tape):
    nuclide = tree["N14"]
    grid = nuclide["energy"][T].data
    carrier = nuclide["reactions"]["reaction_202"]
    assert carrier.attrs["redundant"].value == 1
    xs = carrier[T]["xs"]
    sigma = np.zeros(grid.size)
    sigma[int(xs.attrs["threshold_idx"].value):] = xs.data
    rows = [carrier[f"product_{i}"]["yield"].data for i in range(len(tape))]
    assert f"product_{len(tape)}" not in carrier.children
    q = _inside(np.unique(np.concatenate([grid, rows[0][0]])))
    total = np.interp(q, grid, sigma)
    assert np.allclose(total, sum(A.evaluate(*t, 2, q, outside="zero") for t in tape.values()), rtol=1e-9, atol=1e-12)
    # products follow the reactions of the suite: each is matched to the tape by its values
    left = dict(tape)
    for x, y in rows:
        got = np.interp(q, x, y) * total
        key = min(left, key=lambda k: np.abs(got - A.evaluate(*left[k], 2, q, outside="zero")).max())
        true = A.evaluate(*left.pop(key), 2, q, outside="zero")
        assert np.all(np.abs(got - true) <= 1.001e-3 * true + 1e-12), key


def test_the_photons_of_mf12_stay_on_their_reaction(tree):
    with_photons = {k for k, r in tree["N14"]["reactions"].children.items() for n, p in r.children.items()
                    if n.startswith("product_") and p.attrs["particle"].value in ("photon", b"photon")}
    assert with_photons == {"reaction_102", "reaction_202"}


def test_the_report_says_where_they_are(processed):
    from kika.nuclear_data.model import ConversionReport

    report = ConversionReport()
    encodeNeutron(processed, report=report)
    assert any("MT202" in m and "MT28 (6)" in m for m in report.approximations)
    assert not any("orphan" in m for m in report.losses)


def test_the_file_is_read_back_and_written_again_the_same(tree):
    decoded = decodeNeutron(tree)
    decoded = decoded[0] if isinstance(decoded, tuple) else decoded
    carrier = next(r for r in decoded.productions if r.ENDF_MT == 202)
    assert len(carrier.outputChannel.products) == sum(k.startswith("product_") for k in
                                                      tree["N14"]["reactions"]["reaction_202"].children)
    again = encodeNeutron(decoded)["N14"]["reactions"]["reaction_202"]
    first = tree["N14"]["reactions"]["reaction_202"]
    assert np.array_equal(again[T]["xs"].data, first[T]["xs"].data)
    assert all(np.array_equal(again[k]["yield"].data, first[k]["yield"].data)
               for k in first.children if k.startswith("product_"))


def test_a_changed_cross_section_scales_the_production(suite):
    changed = copy.deepcopy(suite)
    node = next(r for r in changed.reactions if "mf13" in r.provenance.headerFields)
    before = statedProductions(changed, node)
    form = node.crossSection.forms["eval"]
    for part in getattr(form, "function1ds", None) or [form]:
        part.ys = np.asarray(part.ys) * 1.25
    after = statedProductions(changed, node)
    label = next(iter(before))
    x, y = before[label]
    lit = np.interp(x, *after[label]) > 0
    assert lit.any() and np.allclose(np.interp(x, *after[label])[lit], 1.25 * y[lit], rtol=1e-9)


def test_from_gnds_it_is_the_multiplicity_times_the_cross_section(suite, tmp_path):
    from kika.nuclear_data.model import EndfProvenance

    direct = productions(suite, {})
    flags = _photonFlags(suite)
    bare = copy.deepcopy(suite)
    for container in (bare.reactions, bare.sums, bare.orphanProducts):
        for node in container:
            if isinstance(node.provenance, EndfProvenance):
                node.provenance.headerFields.pop("mf13", None)
    divided = productions(bare, flags)
    assert sorted(divided) == sorted(direct)
    for key, (x, y) in direct.items():
        got = np.interp(x, *divided[key])
        assert np.allclose(got[got > 0], y[got > 0], rtol=1e-9)


def test_a_table_that_starts_or_ends_above_zero_is_closed_with_a_step():
    x, y = _closed([1.0, 2.0], [3.0, 4.0], 0.5, 9.0)
    assert x.tolist() == [1.0, 1.0, 2.0, 2.0] and y.tolist() == [0.0, 3.0, 4.0, 0.0]
    x, y = _closed([1.0, 2.0], [3.0, 4.0], 1.0, 2.0)
    assert x.tolist() == [1.0, 2.0] and y.tolist() == [3.0, 4.0]
