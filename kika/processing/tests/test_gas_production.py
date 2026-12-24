"""The counts of MT203-207: the products listed, the MT, and the balance of charge and nucleons."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import kika
from kika.nuclear_data.model import Constant1d, Polynomial1d, XYs1d
from kika.processing.gas_production import _LIGHT_ZA, UNBOUND, gasMultiplicities, gasState, requireProducts

GAS = {"p": 203, "d": 204, "t": 205, "h": 206, "a": 207}


def _product(pid, y=None, products=None):
    form = None if y is None else Constant1d(constant=y, domainMin_=0.0, domainMax_=2e7) if np.isscalar(y) \
        else XYs1d(xs=np.array(y[0], float), ys=np.array(y[1], float))
    channel = None if products is None else SimpleNamespace(products=products)
    return SimpleNamespace(pid=pid, multiplicity=SimpleNamespace(form=form), outputChannel=channel)


def _reaction(mt, *products, lr=0):
    return SimpleNamespace(ENDF_MT=mt, provenance=SimpleNamespace(lr=lr),
                           outputChannel=SimpleNamespace(products=list(products)))


def _constants(reaction, target):
    return {mt: form.constant for mt, form in gasMultiplicities(reaction, target).items()}


@pytest.fixture(scope="module")
def mass():
    table = np.load(Path(kika.__file__).parent / "ace/processing/photonuclear/data/ame2020_masses.npz")
    return dict(zip(table["za"].astype(int).tolist(), table["mass_u"].tolist()))


def test_the_unbound_nuclei_are_those_of_ame2020(mass):
    def light(letters):
        return sum(mass[_LIGHT_ZA[c]] for c in letters)

    def unbound(za):
        ways = [(c, za - sum(_LIGHT_ZA[k] for k in c)) for c in ("n", "p", "a", "nn", "pp")]
        return any(mass[za] > light(c) + mass[left] for c, left in ways if left in mass)

    known = {za for za in mass if 1 <= za // 1000 <= 12 and 1 < za % 1000 <= 28}
    assert {za for za in known if unbound(za)} == set(UNBOUND) - {2002}  # He-2 has no mass there
    for za, (letters, left) in UNBOUND.items():
        assert sum(_LIGHT_ZA[c] for c in letters) + left == za and left not in UNBOUND
        if za in mass:
            assert mass[za] > light(letters) + mass.get(left, 0.0)


@pytest.mark.parametrize("target, mt, lr, expected", [
    (3006, 105, 0, {"t": 1, "a": 1}), (5010, 700, 22, {"t": 1, "a": 2}), (5010, 700, 0, {"t": 1, "a": 2}),
    (4009, 16, 0, {"a": 2}), (6012, 52, 23, {"a": 3}), (3006, 16, 0, {"p": 1, "a": 1}),
    (5010, 16, 0, {"p": 1, "a": 2}), (6012, 108, 0, {"a": 3}), (1001, 102, 0, {"d": 1}),
    (2003, 104, 0, {"d": 2}), (4009, 875, 0, {"a": 2}), (26056, 103, 0, {"p": 1}), (26000, 107, 0, {"a": 1}),
])
def test_the_mt_and_its_residual(target, mt, lr, expected):
    assert _constants(_reaction(mt, lr=lr), target) == {GAS[k]: v for k, v in expected.items()}


def test_a_product_the_file_leaves_out_is_counted_from_the_mt():
    # JENDL-5 lists only the neutron of many (n,n alpha).
    assert _constants(_reaction(22, _product("n", 1.0)), 26056) == {207: 1.0}


def test_a_listed_nucleus_that_does_not_hold_together_is_broken_up():
    # JEFF-4.0 C-14 MT30 lists the Be-8 it leaves; MT5 has no list of its own.
    assert _constants(_reaction(5, _product("n", 1.0), _product("Be8", 0.5)), 6014) == {207: 1.0}
    assert _constants(_reaction(700, _product("H3", 1.0), _product("Be8", 1.0, [_product("He4", 1.0)] * 2)), 5010) \
        == {205: 1.0, 207: 2.0}


def test_products_beyond_the_compound_give_way_to_the_mt():
    counts, status, _ = gasState(_reaction(16, _product("n", 4.0), _product("H1", 2.0)), 1002)
    assert status == "exceeds" and {k: v.constant for k, v in counts.items()} == {203: 1.0}


def test_a_mixture_of_final_states_is_counted_as_listed():
    # JENDL-5 C-11 MT610: 0.907 alphas, the rest is Li-7 and B-11 in no stated proportion.
    counts, status, _ = gasState(_reaction(610, _product("H1", 1.0), _product("He4", 0.907), lr=1), 6011)
    assert status == "open" and {k: v.constant for k, v in counts.items()} == {203: 1.0, 207: 0.907}


def test_a_yield_that_crosses_the_mt_keeps_its_corner_and_its_steps():
    yields = ([1e6, 3e6, 3e6, 5e6], [0.0, 2.0, 3.0, 3.0])
    form = gasMultiplicities(_reaction(107, _product("He4", yields)), None)[207]
    assert np.allclose(form.xs, [1e6, 2e6, 3e6, 3e6, 5e6]) and np.allclose(form.ys, [1.0, 1.0, 2.0, 3.0, 3.0])


@pytest.mark.parametrize("coefficients", [[1.5275], [1.5275, 5.8e-8], [1.5, 1e-8, 4e-15]])
def test_a_polynomial_yield_is_read_on_its_domain(coefficients):
    alpha = _product("He4", 1.0)
    alpha.multiplicity.form = Polynomial1d(coefficients=np.array(coefficients), domainMin_=1e-5, domainMax_=2e7)
    form = gasMultiplicities(_reaction(18, alpha), 88223)[207]
    at = np.linspace(1e-5, 2e7, 301)
    assert np.allclose(form.evaluate(at), alpha.multiplicity.form.evaluate(at), rtol=1.1e-4)


def test_a_level_beside_what_it_breaks_up_into_counts_once():
    level = _product("Be8_e1", 1.0, [_product("Be8", 1.0)])
    assert gasState(_reaction(876, _product("n", 2.0), _product("He4", 2.0), level), 4009)[1] == ""
    # JENDL-5 C-11: the MT alone would miss the proton.
    counts, status, _ = gasState(_reaction(806, _product("H1", 1.0), _product("He4", 1.0), level, lr=1), 6011)
    assert status == "" and {k: v.constant for k, v in counts.items()} == {203: 1.0, 207: 1.0}


def test_a_list_with_no_mt_behind_it_counts_as_listed_and_says_so():
    # B-11 + n holds two alphas at most.
    counts, status, _ = gasState(_reaction(5, _product("Be8", 1.0), _product("Li8", 0.2)), 5011)
    assert status == "" and counts[207].constant == 2.0
    many = [1.0e6, 2.0e7, 3.0e7, 6.0e7], [1.0, 1.0, 3.0, 1.0]
    counts, status, where = gasState(_reaction(5, _product("Be8", many)), 5011)
    assert status == "overfull" and where == (2.0e7, 6.0e7)
    assert np.interp(3.0e7, counts[207].xs, counts[207].ys) == 6.0


def _suite(reactions, sums=()):
    return SimpleNamespace(reactions=reactions, sums=list(sums), fissionComponents=[])


def test_a_reaction_that_leaves_its_products_to_a_missing_file_6_is_refused():
    from kika.processing.resonances import UnsupportedResonanceError

    level, whole = _reaction(610, _product("H1"), lr=1), _reaction(107, lr=1)
    with pytest.raises(UnsupportedResonanceError, match="MT610.*LR = 1") as refused:
        requireProducts(_suite([level]))
    assert refused.value.category == "incomplete-reactions"
    level.provenance.headerFields = {"mf6": {}}
    requireProducts(_suite([level, _reaction(103), _reaction(52, lr=22)], sums=[whole]))
    requireProducts(_suite([_reaction(610, lr=1)]), listed={610})
