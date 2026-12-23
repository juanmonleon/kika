"""The photons a transport code reads between the nodes of the grid and beyond a yield's own table."""
from __future__ import annotations

import numpy as np
import pytest

import kika.algebra as A
from kika.hdf5.processing import PHOTON_TOTAL_TOLERANCE, _photonYields, _withPhotonNodes
from kika.nuclear_data import model as m

T, LABEL = "294K", "heated_294K"


def _suite(*reactions):
    """``(MT, grid, first index, σ, [yield form])`` per reaction, on one grid."""
    out = m.ReactionSuite(evaluation="made up", projectile="n", target="Fe56")
    for mt, grid, start, sigma, yields in reactions:
        cs = m.CrossSection()
        cs[LABEL] = m.XYs1d(xs=grid[start:], ys=sigma[start:], axes=m.crossSectionAxes(), label=LABEL)
        channel = m.OutputChannel(Q=m.Q(value=0.0))
        for k, form in enumerate(yields):
            product = m.Product(pid="photon", label=f"photon_{k}")
            product.multiplicity = m.Multiplicity(form=form)
            product.provenance = m.Hdf5Provenance(attributes={"MFTYPE": 12})
            channel.products.products.append(product)
        out.reactions.append(m.Reaction(id=m.ReactionId(label=f"MT{mt}", ENDF_MT=mt), crossSection=cs, outputChannel=channel))
    return out


def _table(x, y):
    return m.XYs1d(xs=np.array(x, float), ys=np.array(y, float), axes=m.multiplicityAxes())


def _refined(out, grid, values):
    grids, heated = {T: grid}, {T: values}
    _photonYields(out, m.ConversionReport())
    _withPhotonNodes(out, grids, heated)
    return grids[T], heated[T]


def test_the_total_is_within_its_tolerance_between_the_nodes():
    grid = np.array([1.0, 10.0, 100.0])
    capture, inelastic = np.array([5.0, 2.0, 1.0]), np.array([0.0, 0.0, 3.0])
    y = [_table([1.0, 4.0, 100.0], [2.0, 3.0, 9.0]), _table([10.0, 50.0, 100.0], [1.0, 1.0, 4.0])]
    out = _suite((102, grid, 0, capture, y[:1]), (51, grid, 1, inelastic, y[1:]))
    finer, heated = _refined(out, grid, {102: (capture, 0), 51: (inelastic, 1)})
    assert np.isin([1.0, 4.0, 10.0, 50.0, 100.0], finer).all()

    def total(e):
        return sum(np.interp(e, grid, s, left=0.0) * np.interp(e, f.xs, f.ys, left=0.0) for s, f in zip((capture, inelastic), y))

    q = (finer[:-1, None] + np.diff(finer)[:, None] * np.linspace(0.05, 0.95, 19)).ravel()
    assert np.all(np.abs(np.interp(q, finer, total(finer)) - total(q)) <= 1.001 * PHOTON_TOTAL_TOLERANCE * total(q))
    # the cross sections are the same functions, on the new nodes
    for reaction, sigma in zip(out.reactions, (capture, inelastic)):
        form = reaction.crossSection[LABEL]
        assert np.allclose(form.ys, np.interp(form.xs, grid, sigma), rtol=1e-14)
        values, start = heated[reaction.ENDF_MT]
        assert np.array_equal(form.xs, finer[start:]) and np.array_equal(form.ys, values[start:])


def test_constant_yields_leave_the_grid_alone():
    grid = np.array([1.0, 10.0, 100.0])
    sigma = np.array([5.0, 2.0, 1.0])
    out = _suite((102, grid, 0, sigma, [m.Constant1d(constant=2.0, domainMin_=1.0, domainMax_=100.0)]))
    assert _refined(out, grid, {102: (sigma, 0)})[0] is grid


def test_a_reaction_that_starts_above_zero_has_a_node_just_below():
    grid = np.array([1.0, 10.0, 100.0])
    capture, late = np.array([5.0, 2.0, 1.0]), np.array([0.0, 7.0, 7.0])
    one = [m.Constant1d(constant=1.0, domainMin_=1.0, domainMax_=100.0)]
    out = _suite((102, grid, 0, capture, one), (5, grid, 1, late, one))
    finer, _ = _refined(out, grid, {102: (capture, 0), 5: (late, 1)})
    assert finer.tolist() == [1.0, 10.0 * (1.0 - 1.0e-12), 10.0, 100.0]


@pytest.mark.parametrize("table, side", [((5.0, 100.0), "below 5 eV"), ((1.0, 50.0), "above 50 eV")])
def test_a_yield_is_zero_beyond_its_table_and_the_report_says_so(table, side):
    grid = np.array([1.0, 10.0, 100.0])
    sigma = np.array([5.0, 2.0, 1.0])
    out = _suite((102, grid, 0, sigma, [_table(table, [3.0, 3.0])]))
    report = m.ConversionReport()
    _photonYields(out, report)
    form = list(out.reactions)[0].outputChannel.products[0].multiplicity.form
    x, y = np.asarray(form.xs), np.asarray(form.ys)
    assert np.all(np.diff(x) > 0) and np.count_nonzero(y == 0.0) == 1 and np.count_nonzero(y == 3.0) == 2
    assert y[0 if "below" in side else -1] == 0.0
    assert any(side in line and "MT102" in line for line in report.approximations)


def test_a_yield_that_covers_its_reaction_is_left_as_it_is():
    grid = np.array([1.0, 10.0, 100.0])
    form = _table([10.0, 100.0], [3.0, 3.0])
    out = _suite((51, grid, 1, np.array([0.0, 0.0, 4.0]), [form]))
    report = m.ConversionReport()
    _photonYields(out, report)
    assert list(out.reactions)[0].outputChannel.products[0].multiplicity.form is form and not report.approximations


def test_a_step_of_a_yield_is_two_energies():
    grid = np.array([1.0, 10.0, 100.0])
    out = _suite((102, grid, 0, np.array([5.0, 2.0, 1.0]), [_table([1.0, 20.0, 20.0, 100.0], [1.0, 1.0, 4.0, 4.0])]))
    finer, _ = _refined(out, grid, {102: (np.array([5.0, 2.0, 1.0]), 0)})
    form = list(out.reactions)[0].outputChannel.products[0].multiplicity.form
    assert form.xs.tolist() == [1.0, 20.0, 20.0 * (1.0 + 1.0e-12), 100.0]
    assert np.isin(form.xs, finer).all()
