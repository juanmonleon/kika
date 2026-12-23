"""A reaction whose neutrons the evaluation gives in several products reaches a transport code as one product."""
import numpy as np
import pytest

import kika.nuclear_data.model as m
from kika.ace.model_adapter.encode import _oneAngleLayout
from kika.hdf5.exceptions import HDF5FormatError
from kika.hdf5.processing import _joinNeutrons
from kika.nuclear_data.model import ConversionReport
from kika.processing.tabulation import pdfTable
from kika.processing.tabulation.correlated import isotropicEnergyAngular

LO, HI = 1.1e7, 2.0e7


def spectrum(top):
    tables = [pdfTable([0.0, top * e], [1.0, 1.0], outer=e)[0] for e in (LO, HI)]
    return m.Uncorrelated(angular=m.Isotropic2d(), energy=m.XYs2d(function1ds=tables), productFrame=m.Frame.lab,
                          label="MonteCarlo")


def neutron(label, form, xs=(LO, HI), ys=(1.0, 1.0)):
    product = m.Product(pid="n", label=label)
    product.distribution = m.Distribution()
    product.distribution["MonteCarlo"] = form
    product.multiplicity = m.Multiplicity(form=m.XYs1d(xs=np.array(xs), ys=np.array(ys)))
    return product


def channel(*products):
    out = m.OutputChannel()
    out.products.products.extend(products)
    return out


def test_the_yields_add_and_each_law_keeps_its_share():
    proton = m.Product(pid="H1", label="H1")
    first, second = spectrum(0.1), spectrum(0.3)
    out = channel(neutron("n", first), proton, neutron("n__1", second, ys=(3.0, 3.0)))
    report = ConversionReport()
    _joinNeutrons(out, 16, report)
    joined, other = out.products.products
    assert other is proton
    assert joined.multiplicity.form.ys.tolist() == [4.0, 4.0]
    laws = joined.distribution["MonteCarlo"].weighted
    assert [w.functional for w in laws] == [first, second]
    assert [w.weight.ys.tolist() for w in laws] == [[0.25, 0.25], [0.75, 0.75]]
    assert any("MT16: 2 neutron distributions" in line for line in report.approximations)


@pytest.mark.parametrize("second", [dict(ys=(1.0, 2.0)), dict(xs=(1.5e7, HI))])
def test_shares_that_change_with_energy_are_refused(second):
    with pytest.raises(HDF5FormatError, match="change with energy"):
        _joinNeutrons(channel(neutron("n", spectrum(0.1)), neutron("n__1", spectrum(0.3), **second)), 16,
                      ConversionReport())


def test_two_frames_are_refused():
    other = spectrum(0.3)
    other.productFrame = m.Frame.centerOfMass
    with pytest.raises(HDF5FormatError, match="both frames"):
        _joinNeutrons(channel(neutron("n", spectrum(0.1)), neutron("n__1", other)), 16, ConversionReport())


def test_an_isotropic_law_beside_a_correlated_one_keeps_its_spectrum():
    plain, correlated = spectrum(0.3), isotropicEnergyAngular(spectrum(0.1))
    weights = m.XYs1d(xs=np.array([LO, HI]), ys=np.array([0.5, 0.5]))
    chain = _oneAngleLayout(m.DistributionMixture(weighted=[m.Weighted(weight=weights, functional=correlated),
                                                            m.Weighted(weight=weights, functional=plain)]))
    assert chain.weighted[0].functional is correlated
    made = chain.weighted[1].functional
    assert isinstance(made, m.EnergyAngularMC) and made.energy is plain.energy
    for table, cosines in zip(made.energy.function1ds, made.energyAngular.function2ds):
        assert len(cosines.function1ds) == len(table.xs)
        assert all(c.pdf.tolist() == [0.5, 0.5] for c in cosines.function1ds)
