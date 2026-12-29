"""The group averages of an evaluation, against the tables kika writes for transport codes and by hand."""
from pathlib import Path

import numpy as np
import pytest

from kika.algebra import RefinementError
from kika.endf import read_endf
from kika.endf.group_averages import GroupAverages
from kika.endf.model_adapter import decodeReactionSuite
from kika.hdf5 import processing as hp
from kika.hdf5.names import MONTE_CARLO_LABEL, PHOTON_LINES
from kika.nuclear_data import model as m
from kika.nuclear_data.model.endf_conversion import reactionQI
from kika.processing.groups import ReactionRate, Weight
from kika.processing.tabulation import TabulationOptions

DATA = Path(__file__).parent / "data"
BANDS = np.r_[1.0, np.geomspace(1e2, 1.9e8, 80)]


def suite(name):
    return decodeReactionSuite(read_endf(str(DATA / f"micro_{name}.endf")))[0]


def averages(evaluation, edges, sigma=None):
    reactions = [*evaluation.reactions, *evaluation.fissionComponents]
    sigma = sigma or {r.ENDF_MT: (np.array([1e-5, 2e8]), np.ones(2)) for r in reactions}
    return GroupAverages(evaluation, sigma, edges, Weight.constant())


def cumulative(table, lines, x):
    """The cumulative of a transport table, whose first points are lines in any order."""
    out = ((table.xs[:lines] < x[:, None]) * table.pdf[:lines]).sum(axis=1)
    xs, pdf = table.xs[lines:], table.pdf[lines:]
    if len(xs) < 2:
        return out
    flat = table.interpolation == m.Interpolation.flat
    grid = np.unique(np.r_[xs, x])
    k = np.clip(np.searchsorted(xs, grid[:-1], side="right") - 1, 0, len(xs) - 2)
    inside = (grid[:-1] >= xs[0]) & (grid[:-1] < xs[-1])
    middle = pdf[k] if flat else np.interp(0.5 * (grid[:-1] + grid[1:]), xs, pdf)
    total = np.r_[0.0, np.cumsum(np.where(inside, middle, 0.0) * np.diff(grid))]
    return out + total[np.searchsorted(grid, x)]


@pytest.mark.parametrize("name", ["be9_mf6", "c12_mf6", "tl205_mf6", "n14_photons", "hf182_photons", "pt190_photons"])
def test_spectra_agree_with_the_transport_tables(name):
    evaluation = suite(name)
    g = averages(evaluation, [1.0, 2.0])
    compared = 0
    for mt, reaction in g._reactions.items():
        if mt in g._orphans:
            continue
        for product, _ in g._products(reaction):
            form = g._form(reaction, product)
            if isinstance(form, m.AngularTwoBody) or isinstance(getattr(form, "energy", None), m.DiscretePhotonEnergy):
                continue
            made = hp._tabulatedProduct(product, reaction, mt, g._awr, g._za, TabulationOptions(), m.ConversionReport(),
                                        flags=g._flags, qi=reactionQI(reaction, evaluation), pops=evaluation.PoPs)
            tables = getattr(getattr(made.distribution[MONTE_CARLO_LABEL], "energy", None), "function1ds", None)
            if not tables:
                continue
            at = [t.outerDomainValue for t in tables]
            for k in np.unique(np.linspace(1, len(at) - 2, 4).astype(int)) if len(at) > 2 else ():
                lines = len(made.provenance.attributes.get(PHOTON_LINES) or ())
                expected = cumulative(tables[k], lines, BANDS)
                # A particle at rest is a table 1e-5 eV wide, which unit base opens within the group.
                if at.count(at[k]) > 1 or expected[0] == 1.0:
                    continue
                g.edges = at[k] * np.array([1 - 1e-9, 1 + 1e-9])
                g._rates.clear()
                r = g._spectrum(reaction, [(product, 1.0)], BANDS)
                if r.frame != m.Frame(made.distribution[MONTE_CARLO_LABEL].productFrame).value:
                    continue
                np.testing.assert_allclose(np.cumsum(r.average[0])[:-1], expected, atol=2e-3,
                                           err_msg=f"MT{mt} {product.label} at {at[k]:g} eV")
                compared += 1
    assert compared


def test_what_a_reaction_emits():
    g = averages(suite("u235_delayed"), [1e-5, 1e5, 2e7])
    assert len(g.families()) == 6
    parts = [g.spectrum(18, family=name) for name in g.families()]
    whole = g.spectrum(18, family="delayed")
    np.testing.assert_allclose(sum(p.integral for p in parts), whole.integral, rtol=1e-12)
    np.testing.assert_allclose(whole.average.sum(axis=1), 1.0, rtol=1e-12)
    with pytest.raises(KeyError, match="no delayed"):
        averages(suite("be9_mf6"), [1.0, 2.0]).nu("delayed")


def test_nu():
    g = averages(suite("u235_nubar"), [1e-5, 1.0, 2e7])
    total, prompt, delayed = (g.nu(kind).average for kind in ("total", "prompt", "delayed"))
    np.testing.assert_allclose(total, prompt + delayed, rtol=1e-3)
    assert 2.4 < total[0] < 2.45


def test_a_cascade_gives_the_lines_of_the_level():
    g = averages(suite("s36_b81_photons"), [1.9e7, 2e7])
    reaction = g._reactions[52]
    lines = {round(g._form(reaction, p).energy.energy): y.ys[0] for p, y in g._products(reaction)}
    energies = sorted(lines)
    got = g.spectrum(52, "photon", bounds=np.r_[1.0, np.array(energies) + 1.0])
    np.testing.assert_allclose(got.integral[0, 1:-1], [1e6 * lines[e] for e in energies], rtol=1e-12)


def test_products_of_mf13_are_a_production():
    evaluation = suite("n14_photons")
    g = averages(evaluation, [1e-5, 2e7])
    found = [mt for mt, r in g._reactions.items() if "mf13" in (getattr(r.provenance, "headerFields", None) or {})]
    assert {4, 28} <= set(found)
    for mt in found:
        r = g._reactions[mt]
        got = g.spectrum(mt, "photon")
        expected = 0.0
        for product, y in g._products(r):
            x, production, _ = g._production(r, y)
            expected += np.trapezoid(production, x)
        assert got.production[0] == pytest.approx(expected, rel=1e-3)


def test_a_failed_check_names_the_quantity(monkeypatch):
    g = averages(suite("be9_mf6"), [1.8e6, 5e6, 2e7])
    g.spectrum(16)
    assert g.checks and all(ratio <= 1 for ratio, _ in g.checks.values())
    section = ReactionRate.cross_section

    def broken(rate):
        rate._section = (rate._section[0], 0.5 * rate._section[1], 2)
        return section(rate)

    monkeypatch.setattr(ReactionRate, "cross_section", broken)
    with pytest.raises(ArithmeticError, match="MT16: average between bounds: the group from"):
        g.cross_section(16)


def test_an_integral_that_does_not_converge_names_the_quantity(monkeypatch):
    def broken(rate):
        raise RefinementError("a function is not smooth near x = 2", "points")

    monkeypatch.setattr(ReactionRate, "cross_section", broken)
    with pytest.raises(ArithmeticError, match="MT16: a function is not smooth"):
        averages(suite("be9_mf6"), [1.8e6, 5e6, 2e7]).cross_section(16)


def test_what_there_is_not_is_named():
    g = averages(suite("be9_mf6"), [1e-5, 2e7])
    with pytest.raises(KeyError, match="no He3"):
        g.spectrum(16, "He3")
    with pytest.raises(KeyError, match="MT18"):
        g.spectrum(18)
    with pytest.raises(KeyError, match="no cross section for MT999"):
        g.cross_section(999)


def test_fission_given_as_the_sum_of_its_chances_keeps_its_neutrons():
    edges, sigma = [1.0, 1e6, 1e7], {18: (np.array([1e-5, 2e8]), np.ones(2))}
    whole = averages(suite("cf252_pfns"), edges, sigma).spectrum(18, "n", BANDS)
    evaluation = suite("cf252_pfns")
    fission = evaluation.findReactionByENDF_MT(18)
    evaluation.reactions.remove(fission)
    evaluation.sums.append(m.CrossSectionSum(id=fission.id, crossSection=fission.crossSection, outputChannel=fission.outputChannel))
    g = averages(evaluation, edges, sigma)
    assert "n" in g.particles(18)
    assert np.array_equal(g.spectrum(18, "n", BANDS).integral, whole.integral)
