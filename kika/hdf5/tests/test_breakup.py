"""OpenMC absorbs MT 600-849: the neutrons of those levels are written where it finds them."""
import numpy as np
import pytest

import kika.nuclear_data.model as m
from kika.hdf5.breakup import withoutAbsorbedNeutrons
from kika.hdf5.exceptions import HDF5UnsupportedError
from kika.hdf5.names import heatedLabel
from kika.nuclear_data.model import ConversionReport
from kika.processing.tabulation import pdfTable

TEMPS = {"294K": 0.0253}
LABEL = heatedLabel("294K")
GRID = np.array([1.0e6, 5.0e6, 1.0e7, 1.5e7, 2.0e7])
HOST = np.array([0.0, 0.1, 0.4])
LEVELS = {804: (0.25, np.array([0.0, 0.8, 0.4, 0.2])), 805: (1.0, np.array([0.0, 0.3, 0.6]))}
PHOTON_YIELD = 2.0


def spectrum(top):
    tables = [pdfTable([0.0, top * e], [1.0, 1.0], outer=e)[0] for e in (GRID[0], GRID[-1])]
    return m.Uncorrelated(angular=m.Isotropic2d(), energy=m.XYs2d(function1ds=tables), productFrame=m.Frame.centerOfMass,
                          label="MonteCarlo")


def product(pid, yields, form=None):
    out = m.Product(pid=pid, label=pid)
    out.distribution = m.Distribution()
    if form is not None:
        out.distribution["MonteCarlo"] = form
    out.multiplicity = m.Multiplicity(form=m.XYs1d(xs=GRID[[0, -1]], ys=np.array(yields)))
    return out


def reaction(kind, mt, ys, *products):
    out = kind(id=m.ReactionId(label=f"MT{mt}", ENDF_MT=mt), crossSection=m.CrossSection(),
               outputChannel=m.OutputChannel(Q=m.Q(value=-1.0e6)))
    out.crossSection[LABEL] = m.XYs1d(xs=GRID[-len(ys):], ys=ys, axes=m.crossSectionAxes(), label=LABEL)
    out.outputChannel.products.products.extend(products)
    return out


def suite(host=True, yields=None, emits="n"):
    out = m.ReactionSuite(projectile="n", target="Ne20", evaluation="made")
    if host:
        out.reactions.append(reaction(m.Reaction, 22, HOST, product(emits, (1.0, 1.0), spectrum(0.1))))
    for i, (mt, (fraction, ys)) in enumerate(LEVELS.items()):
        out.reactions.append(reaction(m.Reaction, mt, ys, product("n", yields or (fraction, fraction), spectrum(0.2 + 0.1 * i)),
                                      product("photon", (PHOTON_YIELD, PHOTON_YIELD))))
    out.sums.append(reaction(m.CrossSectionSum, 107, LEVELS[804][1] + np.pad(LEVELS[805][1], (1, 0))))
    return out


def row(node):
    ys = node.crossSection.forms[LABEL].ys
    return np.pad(ys, (GRID.size - ys.size, 0))


def test_every_event_is_counted_once_where_openmc_reads_it():
    report = ConversionReport()
    out = withoutAbsorbedNeutrons(suite(), TEMPS, report)
    first, second = (np.pad(LEVELS[mt][1], (GRID.size - LEVELS[mt][1].size, 0)) for mt in (804, 805))
    assert row(out[22]) == pytest.approx(np.pad(HOST, (2, 0)) + 0.25 * first + second)
    assert row(out[804]) == pytest.approx(0.75 * first)
    assert out[805] is None
    assert row(out[107]) == pytest.approx(0.75 * first)
    assert [p.pid for p in out[804].outputChannel.products] == ["photon"]
    assert any("MT804 (0.25), MT805 (1)" in line for line in report.approximations)


def test_the_neutrons_and_the_photons_are_those_of_the_evaluation():
    whole = suite()
    out = withoutAbsorbedNeutrons(whole, TEMPS, ConversionReport())
    neutron, *photons = out[22].outputChannel.products.products
    assert neutron.pid == "n" and neutron.multiplicity is whole.reactions[22].outputChannel.products.products[0].multiplicity
    at = np.linspace(5.5e6, GRID[-1], 40)
    joined = np.interp(at, GRID, row(out[22]))
    emitted = [np.interp(at, GRID, np.pad(HOST, (2, 0)))] + [
        fraction * np.interp(at, GRID, np.pad(ys, (GRID.size - ys.size, 0))) for fraction, ys in LEVELS.values()]
    for law, expected in zip(neutron.distribution["MonteCarlo"].weighted, emitted):
        assert np.interp(at, law.weight.xs, law.weight.ys) * joined == pytest.approx(expected, rel=1.0e-4)
    for photon, expected in zip(photons, emitted[1:]):
        made = np.interp(at, photon.multiplicity.form.xs, photon.multiplicity.form.ys) * joined
        assert made == pytest.approx(PHOTON_YIELD * expected, rel=1.0e-4)


@pytest.mark.parametrize("case, words", [(dict(host=False), "no MT22"), (dict(yields=(0.2, 0.4)), "changes with energy"),
                                         (dict(yields=(2.0, 2.0)), "2 neutrons per event"),
                                         (dict(emits="He4"), "MT22 does not emit one neutron")])
def test_what_has_no_place_is_refused(case, words):
    with pytest.raises(HDF5UnsupportedError, match=words):
        withoutAbsorbedNeutrons(suite(**case), TEMPS, ConversionReport())
