"""Dosimetry ACE tables (``.NNy``) from kika's own processing and from a pointwise tape.

* ``EndfProcessing.write_dosimetry_ace``: every processed cross section comes
  out as processed (same nodes, same values), a level sum the tape leaves out
  is added, gas production is written, and an unprocessed temperature is
  refused.
* ``dosimetry_ace``: a tape without resonance parameters is written as it is
  stated (MF 10 with its own laws), an MF 9 production is the multiplicity
  times the cross section to the processing tolerance, and a tape with
  resonance parameters is refused. A tape stated at a temperature is taken to a
  higher one, each table broadened on its own.
* With IRDFF-II beside the library tapes (``dosimetry/irdff2`` next to
  ``$KIKA_NUCLEAR_DATA``, as ``gnds/`` is for the GNDS oracle): Mg, Al-27
  and Ti come out as the IAEA's ACE library writes them, MT 5 products numbered
  by their product and the tape's blank-exponent numbers read.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pytest

from kika._nuclear_data import nuclear_data

from kika import algebra
from kika._text import read_text
from kika.ace import read_ace
from kika.ace.classes.dosimetry import DosimetryAce, production_mt, split_production_mt
from kika.endf import ProcessingOutputError, ProcessingPlan, dosimetry_ace, process_endf
from kika.nuclear_data.model.pops import zaFromPid

DATA = Path(__file__).resolve().parent / "data"
STRUCTURAL = DATA / "micro_fe56_structural.endf"
ACTIVATION = DATA / "micro_co59_activation.endf"


@pytest.fixture(scope="module")
def run():
    return process_endf(STRUCTURAL, ProcessingPlan(temperatures=(293.6,), workers=2))


@pytest.fixture(scope="module")
def table(run, tmp_path_factory):
    out = tmp_path_factory.mktemp("dosimetry")
    paths = run.write_dosimetry_ace(out)
    return out, paths


def test_one_table_per_temperature_with_its_suffix(table):
    out, paths = table
    assert [p.name for p in paths] == ["26056.02y"]
    assert "26056.02y" in (out / "xsdir").read_text()
    t = read_ace(str(paths[0]))
    assert isinstance(t, DosimetryAce) and t.repeated_numbers == []
    assert abs(t.header.temperature - 2.53e-8) < 1e-11


def test_processed_cross_sections_come_out_as_processed(run, table):
    t = read_ace(str(table[1][0]))
    for mt, (e, sigma) in run.cross_sections(293.6).items():
        if not np.any(sigma != 0.0):
            continue
        r = t.reaction(mt)
        assert not r.interpolation
        np.testing.assert_allclose(r.energies, e, rtol=1e-11)
        np.testing.assert_allclose(r.cross_section, sigma, rtol=1e-11)


def test_a_level_sum_the_tape_leaves_out_is_added(run, table):
    from kika.hdf5.processing import LEVEL_SUMS

    xs = run.cross_sections(293.6)
    t = read_ace(str(table[1][0]))
    added = [mt for mt, levels in LEVEL_SUMS.items() if mt not in xs and any(c in xs for c in levels)]
    for mt in added:
        r = t.reaction(mt)
        grid = r.energies
        want = sum(np.interp(grid, *xs[c], left=0.0, right=0.0) for c in LEVEL_SUMS[mt] if c in xs)
        np.testing.assert_allclose(r.cross_section, want, rtol=1e-11, atol=1e-30)


def test_a_stated_gas_production_is_replaced_by_the_sum_and_the_difference_is_said(run, monkeypatch):
    from kika.ace.model_adapter import dosimetry

    x = np.array([1.0e6, 1.0e7, 2.0e7])
    monkeypatch.setattr(dosimetry, "_gas", lambda suite, tables: {207: (x, np.array([0.0, 0.1, 0.2]))})
    xs = {**run.cross_sections(293.6), 207: (x, np.array([0.0, 0.1, 0.27]))}
    reactions, notes = dosimetry.dosimetryReactions(run._full_suite(), xs, [])
    got = [r for r in reactions if r.mt == 207]
    assert len(got) == 1
    np.testing.assert_array_equal(got[0].cross_section, [0.0, 0.1, 0.2])
    assert any(n.startswith("MT207: the gas production the evaluation states") and "0.07 b at 2e+07 eV" in n for n in notes)


def test_a_cross_section_zero_everywhere_is_left_out_and_named(run):
    from kika.ace.model_adapter.dosimetry import dosimetryReactions

    xs = {mt: t for mt, t in run.cross_sections(293.6).items()}
    xs[102] = (xs[102][0], np.zeros_like(xs[102][1]))
    reactions, notes = dosimetryReactions(run._full_suite(), xs, [])
    assert 102 not in [r.mt for r in reactions]
    assert any("zero everywhere" in n and "102" in n for n in notes)


def test_an_unprocessed_temperature_is_refused(run, tmp_path):
    with pytest.raises(ProcessingOutputError) as error:
        run.write_dosimetry_ace(tmp_path, temperatures=600.0)
    assert error.value.category == "ace-temperature-not-processed"


def test_a_pointwise_tape_is_written_as_stated(tmp_path):
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf
    from kika.nuclear_data.model.cross_section_forms import Reference

    path = dosimetry_ace(ACTIVATION, tmp_path, extension=".00y")
    t = read_ace(str(path))
    suite, _ = decodeReactionSuite(read_endf(str(ACTIVATION)))
    mf10 = mf9 = 0
    for r in t.reactions:
        split = split_production_mt(r.mt)
        if split is None:
            reaction = suite.reactionByENDF_MT(r.mt) if hasattr(suite, "reactionByENDF_MT") else None
            continue
        mt, lfs = split
        production = next(p for p in suite.productions if p.ENDF_MT == mt
                          and _lfs(suite, p) == lfs)
        form = next(iter(production.crossSection.forms.values()))
        if isinstance(form, Reference):
            mf9 += 1
            mid = 0.5 * (r.energies[:-1] + r.energies[1:])
            mult = production.outputChannel.products[0].multiplicity.form
            host = suite.reactionByENDF_MT(mt).crossSection
            sigma = next(iter(host.forms.values()))
            want = np.asarray(mult.evaluate(mid, outOfRange="zero")) * np.asarray(sigma.evaluate(mid, outOfRange="zero"))
            got = 0.5 * (r.cross_section[:-1] + r.cross_section[1:])
            wide = r.energies[1:] > r.energies[:-1] * (1.0 + 1e-10)  # a step has no inside
            assert np.all((np.abs(got - want) <= 1e-3 * np.abs(want) + 1e-30)[wide])
        else:
            mf10 += 1
            x, y, regions = form.toEndfRegions()
            np.testing.assert_allclose(r.energies, x, rtol=1e-11)
            np.testing.assert_allclose(r.cross_section, y, rtol=1e-11)
            assert (r.breakpoints, r.interpolation) in (([], []), ([n for n, _ in regions], [i for _, i in regions]))
    assert mf10 > 0 and mf9 > 0


def _lfs(suite, production):
    from kika.endf.model_adapter.productions import _levelOf

    product = next(p for p in production.outputChannel.products if p.pid != "photon")
    return _levelOf(suite, product.pid)[0]


@pytest.fixture(scope="module")
def stated(tmp_path_factory):
    """The activation tape without resonances, its tables stated at 293.6 K."""
    lines = ACTIVATION.read_bytes().split(b"\n")
    lines[1] = lines[1][:22] + b"%11d" % 0 + lines[1][33:]
    lines[4] = b" 2.936000+2" + lines[4][11:]
    path = tmp_path_factory.mktemp("stated") / "co59.endf"
    path.write_bytes(b"\n".join(lines))
    return path


def test_at_the_tapes_own_temperature_the_table_is_as_stated(stated, tmp_path):
    default = dosimetry_ace(stated, tmp_path / "default")
    asked = dosimetry_ace(stated, tmp_path / "asked", temperature=293.6)
    assert default.name == asked.name == "27059.02y"
    assert default.read_bytes()[100:] == asked.read_bytes()[100:]


def test_a_run_of_a_tape_stated_at_a_temperature_is_refused(stated):
    run = process_endf(stated, ProcessingPlan(temperatures=(600.0,), heating=False, urr=False, workers=1))
    assert run.stage("broaden").status == "rejected"
    assert "states its tables at 293.6 K" in run.stage("broaden").summary
    assert "dosimetry_ace(path, directory, temperature=...)" in run.stage("broaden").summary


def _freeGas(energy, sigma, breaks, awr, kelvin):
    """The free-gas integral of ``sigma(E)`` at one energy, by Gauss-Legendre between ``breaks`` (eV)."""
    a = awr / (8.617333262e-5 * kelvin)
    u, nodes = np.sqrt(a * energy), np.polynomial.legendre.leggauss(8)
    lo, hi = max(u - 7.0, 0.0), u + 7.0
    cuts = np.unique(np.r_[np.linspace(lo, hi, 60), np.sqrt(a * breaks[(a * breaks > lo**2) & (a * breaks < hi**2)])])
    half, mid = np.diff(cuts) / 2, (cuts[1:] + cuts[:-1]) / 2
    w = mid[:, None] + half[:, None] * nodes[0]
    kernel = np.exp(-((w - u) ** 2)) - np.exp(-((w + u) ** 2))
    return np.sum(half[:, None] * nodes[1] * kernel * w * w * sigma(w * w / a)) / (np.sqrt(np.pi) * u * u)


def test_above_the_tapes_temperature_each_table_is_broadened_on_its_own(stated, tmp_path):
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf
    from kika.processing.productions import production_yield, tabulated

    written = dosimetry_ace(stated, tmp_path, temperature=600.0)
    table = read_ace(str(written))
    assert written.suffix == ".06y" and table.header.temperature == pytest.approx(600.0 * 8.617333262e-11, rel=1e-4)
    suite, _ = decodeReactionSuite(read_endf(str(stated)))
    host = {r.ENDF_MT: tabulated(next(iter(r.crossSection.forms.values())))
            for name in ("reactions", "sums") for r in getattr(suite, name) if r.crossSection.forms}

    def compare(r, cold, breaks):
        q = 0.5 * (r.energies[1:] + r.energies[:-1])[:: max(1, len(r.energies) // 25)]
        q = q[(q > 1.001 * r.energies[0]) & (q < 0.99 * r.energies[-1])]
        want = np.array([_freeGas(e, cold, breaks, suite.provenance.awr, 600.0 - 293.6) for e in q])
        np.testing.assert_allclose(np.interp(q, r.energies, r.cross_section), want, rtol=1e-3, atol=1e-11)
        return len(q)

    assert set(host) <= set(table.mt_numbers)
    seen = {"MF3": sum(compare(table.reaction(mt), partial(algebra.evaluate, *own), own[0])
                       for mt, own in host.items()), "MF9": 0, "MF10": 0}
    for production in suite.productions:
        mt, own = production.ENDF_MT, production_yield(suite, production)
        if own is None:
            own = tabulated(next(iter(production.crossSection.forms.values())))
            cold, breaks = partial(algebra.evaluate, *own), own[0]
        else:
            cold = lambda e, s=host[mt], y=own: algebra.evaluate(*s, e) * algebra.evaluate(*y, e)  # noqa: E731
            breaks = np.union1d(host[mt][0], own[0])
        r = table.reaction(production_mt(mt, _lfs(suite, production), zaFromPid(production.outputChannel.products[0].pid)))
        seen["MF10" if own[0] is breaks else "MF9"] += compare(r, cold, breaks)
    assert min(seen.values()) > 20


def test_a_processed_yield_is_broadened_with_its_cross_section(tmp_path):
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.read_endf import read_endf
    from kika.processing.productions import production_yield

    lines = ACTIVATION.read_bytes().split(b"\n")
    lines[1] = lines[1][:22] + b"%11d" % 0 + lines[1][33:]
    tape = tmp_path / "co59.endf"
    tape.write_bytes(b"\n".join(lines))
    run = process_endf(tape, ProcessingPlan(temperatures=(600.0,), heating=False, urr=False, workers=1))
    table = read_ace(str(run.write_dosimetry_ace(tmp_path)[0]))
    suite, compared = decodeReactionSuite(read_endf(str(tape)))[0], 0
    for production in suite.productions:
        own = production_yield(suite, production)
        if own is None or np.ptp(own[1]) == 0.0:
            continue
        mt = production.ENDF_MT
        e, sigma = run.cross_sections(0.0)[mt]
        cold = lambda x: np.interp(x, e, sigma, left=0.0, right=0.0) * algebra.evaluate(*own, x)  # noqa: E731
        r = table.reaction(production_mt(mt, _lfs(suite, production), zaFromPid(production.outputChannel.products[0].pid)))
        q = np.sqrt(r.energies[1:] * r.energies[:-1])[:: max(1, len(r.energies) // 40)]
        steps = own[0][1:][np.diff(own[0]) <= 0]
        q = np.r_[q[(q > 1.001 * r.energies[0]) & (q < 0.9 * r.energies[-1])],
                  np.outer(steps, 1.0 + np.array([-1e-5, -4e-6, 4e-6, 1e-5])).ravel()]
        want = np.array([_freeGas(x, cold, np.union1d(e, own[0]), suite.provenance.awr, 600.0) for x in q])
        np.testing.assert_allclose(np.interp(q, r.energies, r.cross_section), want, rtol=1e-3, atol=1e-11)
        after = np.interp(q, *run.cross_sections(600.0)[mt]) * algebra.evaluate(*own, q)
        assert np.max(np.abs(after - want) / want) > 0.1
        compared += len(q)
    assert compared > 20


def test_a_natural_element_says_what_its_mean_mass_is_worth(stated, tmp_path):
    lines = stated.read_bytes().split(b"\n")
    natural = tmp_path / "cd.endf"
    natural.write_bytes(b"\n".join(b" 4.800000+4 1.114600+2" + line[22:] if line[:11] == lines[1][:11] else line
                                   for line in lines))
    with pytest.warns(UserWarning, match=r"natural element.*MT102 \d\.\de.\d\d.*not a bound"):
        path = dosimetry_ace(natural, tmp_path, temperature=600.0)
    assert "natural element; mass of one isotope: up to" in read_ace(str(path)).header.comment


def test_the_front_door_writes_one_table_per_temperature(stated, tmp_path):
    import kika

    run = kika.process(stated, kind="dosimetry", temperatures=[293.6, 600.0])
    assert run.kind == "dosimetry"
    assert [p.name for p in run.write(tmp_path)] == ["27059.02y", "27059.06y"]


def test_a_temperature_the_stated_tables_cannot_be_taken_to_is_refused(stated, tmp_path):
    with pytest.raises(ProcessingOutputError, match="at 293.6 K: they cannot be taken to 200 K"):
        dosimetry_ace(stated, tmp_path, temperature=200.0)
    with pytest.raises(ProcessingOutputError, match="at 0 K; its dosimetry table at 600 K: process_endf"):
        dosimetry_ace(ACTIVATION, tmp_path, temperature=600.0)


def test_a_pointwise_tape_takes_its_temperature_suffix(tmp_path):
    # 0 K is the suffix of 0.1 K, as for every table kika names (kika._constants.K_TO_SUFFIX)
    assert dosimetry_ace(ACTIVATION, tmp_path).name == "27059.01y"


def test_a_tape_with_resonance_parameters_is_refused(tmp_path):
    with pytest.raises(ProcessingOutputError, match="resonance parameters"):
        dosimetry_ace(STRUCTURAL, tmp_path, extension=".02y")


def _irdff2() -> Path | None:
    return nuclear_data("dosimetry", "irdff2")


IRDFF2 = _irdff2()


def _irdffMaterial(mat, out):
    lines = read_text(IRDFF2 / "endf" / "IRDFF-II.endf").splitlines(keepends=True)
    body = [l for l in lines[1:] if l[66:70].strip() == str(mat)]
    path = out / f"irdff2-{mat}.endf"
    end = " " * 66 + "   0 0  0    0\n" + " " * 66 + "  -1 0  0    0\n"
    path.write_text(lines[0] + "".join(body) + end, encoding="utf-8")
    return path


@pytest.mark.parametrize("mat", [1200, 1325, 2200])
def test_irdff2_agrees_with_the_iaea_ace_library(mat, tmp_path):
    if IRDFF2 is None or not (IRDFF2 / "endf" / "IRDFF-II.endf").exists():
        pytest.skip("no IRDFF-II in dosimetry/irdff2 under KIKA_NUCLEAR_DATA")
    mine = read_ace(str(dosimetry_ace(_irdffMaterial(mat, tmp_path), tmp_path, xsdir=False)))
    ref = read_ace(str(IRDFF2 / "ace" / "IRDFF-II" / f"dos-irdff2-{mat}.acef"))
    assert set(ref.mt_numbers) <= set(mine.mt_numbers) and set(mine.mt_numbers) - set(ref.mt_numbers) <= {1}
    for r in ref.reactions:
        m = mine.reaction(r.mt)
        assert (m.breakpoints, m.interpolation) == (r.breakpoints, r.interpolation)
        np.testing.assert_allclose(m.energies, r.energies, rtol=1e-6)
        np.testing.assert_allclose(m.cross_section, r.cross_section, rtol=6e-7, atol=0)
