"""A reaction whose products the evaluation lists twice: one list at each energy, the one whose energies add up."""
import numpy as np
import pytest

import kika.nuclear_data.model as m
from kika._constants import NEUTRON_MASS_AMU
from kika.hdf5.exceptions import HDF5FormatError
from kika.hdf5.restated import oneList
from kika.nuclear_data.model import ConversionReport
from kika.processing.tabulation import TabulationOptions, pdfTable
from kika.processing.tabulation.correlated import isotropicEnergyAngular

AWR, Q, LOW, STEP, TOP = 1.9968, -2.2247e6, 3.4e6, 2e7, 2e8


def product(pid, label, form, xs, ys):
    out = m.Product(pid=pid, label=label)
    out.distribution = m.Distribution()
    out.distribution["MonteCarlo"] = form
    out.multiplicity = m.Multiplicity(form=m.XYs1d(xs=np.array(xs), ys=np.array(ys)))
    return out


def tables():
    """Spectra that stop growing at 20 MeV, as the tables of an evaluation extended upwards by copy."""
    made = [pdfTable([0.0, 2 / 3 * (min(e, STEP) + Q)], [1.0, 1.0], outer=e)[0] for e in (LOW, STEP, TOP)]
    return isotropicEnergyAngular(m.Uncorrelated(angular=m.Isotropic2d(), energy=m.XYs2d(function1ds=made),
                                                 productFrame=m.Frame.lab, label="MonteCarlo"))


def phaseSpace():
    return m.Uncorrelated(angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass, label="MonteCarlo",
                          energy=m.NBodyPhaseSpace(3, m.PhysicalQuantity(2.99562 * NEUTRON_MASS_AMU, "amu")))


def deuteron(second=2.0, form=None):
    whole, above = (LOW, STEP, TOP), (LOW, STEP, STEP, TOP)
    return [product("n", "n", tables(), whole, (2.0, 2.0, 2.0)),
            product("H1", "H1", tables(), whole, (1.0, 1.0, 1.0)),
            product("n", "n__1", form or phaseSpace(), above, (0.0, 0.0, second, second)),
            product("H1", "H1__1", form or phaseSpace(), above, (0.0, 0.0, 1.0, 1.0))]


def written(products):
    channel, report = m.OutputChannel(), ConversionReport()
    channel.products.products.extend(products)
    oneList(products, channel, 16, AWR, 2, Q, TabulationOptions(), report, lambda p: p)
    return channel.products.products, report


def test_the_list_whose_energies_add_up_is_written_at_each_energy():
    products, report = written(deuteron())
    assert [(p.pid, p.multiplicity.form.ys.tolist()) for p in products] == [("n", [2.0, 2.0]), ("H1", [1.0, 1.0])]
    form = products[0].distribution["MonteCarlo"]
    spectra = form.energy.function1ds
    incident = [t.outerDomainValue for t in spectra]
    assert incident[:3] == [LOW, np.nextafter(STEP, 0.0), STEP] and incident[-1] == TOP
    assert [c.outerDomainValue for c in form.energyAngular.function2ds] == incident
    assert 3 * np.trapezoid(spectra[-1].xs * spectra[-1].pdf, spectra[-1].xs) == pytest.approx(TOP + Q, rel=1e-3)
    assert "lists the products 2 times" in report.approximations[0] and report.tableChecks["joint"][0] > 2


def test_a_reaction_with_one_whole_list_is_left_alone():
    halves = [product("n", label, tables(), (LOW, TOP), (1.0, 1.0)) for label in ("n", "n__1")]
    proton = product("H1", "H1", tables(), (LOW, TOP), (1.0, 1.0))
    products, report = written(halves + [proton])
    assert products == halves + [proton] and report.isClean


def test_a_list_with_more_nucleons_than_there_are_is_not_chosen():
    products, _ = written(deuteron(second=3.0))
    assert len(products) == 4


def test_a_law_with_no_tables_in_the_laboratory_is_refused():
    other = m.Uncorrelated(
        angular=m.Isotropic2d(), productFrame=m.Frame.centerOfMass, label="MonteCarlo",
        energy=m.XYs2d(function1ds=[pdfTable([0.0, 1.2 * e / 3], [1.0, 1.0], outer=e)[0] for e in (STEP, TOP)]))
    with pytest.raises(HDF5FormatError, match="listed twice"):
        written(deuteron(form=other))
