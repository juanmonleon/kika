"""The second look at finished tables: sound ones pass, and a node, a point or a table changed after the construction does not."""
import copy

import numpy as np
import pytest

from kika.nuclear_data import model as m
from kika.processing.tabulation import TabulationContext, TabulationOptions, tabulateDistribution
from kika.processing.tabulation.angular import muTable
from kika.processing.tabulation.check import TableCheckError, TableChecks, checkJoint, checkTables, seriesDistance
from kika.processing.tabulation.two_frames import TwoFrames, tabulateJoint

OPTIONS = TabulationOptions()


def series(*coefficients, at):
    return m.Legendre(coefficients=np.array(coefficients, dtype=float), outerDomainValue=at)


def elastic(law=m.Interpolation.linlin, second=0.1):
    return m.XYs2d(function1ds=[series(1, 0.1, 0.05, at=1e5), series(1, 0.7, 0.4, second, at=2e6)], interpolation=law)


def joint(second=0.3):
    surfaces = [m.XYs2d(function1ds=[series(0, at=0.0), series(1e-6, 1e-7, at=4e5), series(8e-7, 3e-7, 8e-7 * second, at=1e6),
                                     series(0, at=1.5e6)], outerDomainValue=E) for E in (5e6, 6e6)]
    return m.EnergyAngular(xys3d=m.XYs3d(function2ds=surfaces), productFrame=m.Frame.lab)


def tabulated(form, **words):
    report = m.ConversionReport()
    context = TabulationContext(awr=50.0, zaTarget=23051, mt=words.pop("mt", 2), report=report, **words)
    return tabulateDistribution(form, context), report.tableChecks


def again(form, made, **words):
    checks = TableChecks()
    checkTables(form, made, checks, OPTIONS, **words)
    return checks.found


def test_the_tables_of_a_series_are_counted_and_pass():
    _, checks = tabulated(m.AngularTwoBody(angular=elastic(), productFrame=m.Frame.centerOfMass))
    count, largest = checks["cosine"]
    assert count == 2 and 0 < largest < 1e-3


def test_a_series_that_rises_from_a_zero_passes():
    # protons of Fe-56(n,2p) at 130 MeV, E' = 112.31 MeV, ENDF/B-VIII.0: between two nodes beside a zero the density
    # grows nine times over, and the chord was off by 1.07e-3 at an eighth of the panel
    coefficients = np.array([
        1.0, 0.87103713, 0.66299348, 0.44353698, 0.26264117, 0.13872039, 0.065867645, 0.028316384, 0.011085774,
        0.0039832655, 0.0013289073, 0.00040731322, 0.00011275329, 3.2004402e-05, 1.2552497e-05, 2.5687143e-06,
        2.2376782e-06, -5.8191311e-07, -2.3477099e-06, 1.0570766e-06, 1.2941258e-06, 2.0247959e-07, 3.1213394e-07,
        2.1981309e-06, -1.703846e-07, -1.9549741e-07, -3.3534519e-07, -9.4355459e-07, 3.7711734e-08, -3.4865244e-06,
        -1.3993925e-06, 3.4418568e-06, 1.0191529e-06, -2.262566e-06, -6.954799e-07, 1.0803587e-06, 1.964314e-06,
        1.8444525e-06, -1.3776096e-06, -1.3014614e-06, -8.4739631e-07, 4.169194e-07, -2.5801444e-07, -4.6350701e-07,
        -1.9174852e-07, 5.3749758e-07, 3.9890429e-07, -9.9748777e-07, 6.9192857e-08, 7.6986495e-07, 6.2483577e-07,
        5.6724052e-08, 7.3424663e-07, 1.0908539e-07, 1.4101993e-07, -3.7122871e-07, -1.3479119e-06, -1.12952e-06,
        7.4225304e-07, 1.0845192e-06, -1.9978796e-07,
    ])
    table, _ = muTable(m.Legendre(coefficients=coefficients), OPTIONS)
    assert seriesDistance(coefficients, table) < 0.9 * OPTIONS.rtol


@pytest.mark.parametrize("second", [0.1, 0.6])
def test_a_cosine_table_without_three_points_fails(second):
    form = elastic(second=second)
    made, _ = tabulated(m.AngularTwoBody(angular=form, productFrame=m.Frame.centerOfMass))
    assert again(form, made.angular)
    table = made.angular.function1ds[1]
    keep = np.abs(np.arange(len(table.xs)) - len(table.xs) // 2) > 1
    table.xs, table.pdf, table.cdf = table.xs[keep], table.pdf[keep], table.cdf[keep]
    with pytest.raises(TableCheckError, match="MT2 n at 2e[+]06 eV"):
        again(form, made.angular, what="MT2 n")


def test_two_tables_exchanged_fail():
    form = elastic()
    made, _ = tabulated(m.AngularTwoBody(angular=form, productFrame=m.Frame.centerOfMass))
    a, b = made.angular.function1ds
    a.xs, a.pdf, a.cdf, b.xs, b.pdf, b.cdf = b.xs, b.pdf, b.cdf, a.xs, a.pdf, a.cdf
    with pytest.raises(TableCheckError):
        again(form, made.angular)


def test_a_table_that_is_not_a_number_fails():
    with pytest.raises(TableCheckError):
        TableChecks().add("cosine", float("nan"), 1e-3, "a table")


def test_an_energy_inserted_for_int3_is_needed():
    form = elastic(m.Interpolation.linlog)
    if form.endfInterpolationCode != 3:
        form = elastic(m.Interpolation.loglin)
    assert form.endfInterpolationCode == 3
    made, checks = tabulated(m.AngularTwoBody(angular=form, productFrame=m.Frame.centerOfMass))
    count, largest = checks["incident"]
    assert count == 1 and 0 < largest < 5e-4
    tables = made.angular.function1ds
    made.angular.function1ds = tables[:1] + tables[2:]
    with pytest.raises(TableCheckError, match="incident"):
        again(form, made.angular)


@pytest.mark.parametrize("second", [0.3, 0.9])
def test_the_cosines_of_another_node_fail(second):
    form = joint(second)
    made, checks = tabulated(form, mt=91)
    assert checks["joint"][0] == 2 and checks["joint"][1] < 5e-4
    nodes = made.energyAngular.function2ds[1].function1ds
    k = len(nodes) // 2
    nodes[k] = copy.copy(nodes[k - 3])
    with pytest.raises(TableCheckError):
        again(form, made, negative=[(0.1, 6e6)])


def test_a_spectrum_that_is_not_the_stated_one_fails():
    form = joint()
    made, _ = tabulated(form, mt=91)
    table = made.energy.function1ds[0]
    table.pdf = table.pdf * np.linspace(1.01, 0.99, len(table.pdf))
    with pytest.raises(TableCheckError, match="joint"):
        again(form, made)


def test_a_kalbach_slope_off_by_half_fails():
    def flat(ys, E):
        return m.XYs1d(xs=np.array([0.0, 1e6, 4e6, 9e6]), ys=np.array(ys), interpolation=m.Interpolation.flat, outerDomainValue=E)

    form = m.KalbachMann(f=m.XYs2d(function1ds=[flat([2e-7, 1.5e-7, 7e-8, 0.0], E) for E in (1e7, 1.4e7)]),
                         r=m.XYs2d(function1ds=[flat([0.1, 0.4, 0.8, 0.8], E) for E in (1e7, 1.4e7)]), productFrame=m.Frame.centerOfMass)
    made, checks = tabulated(form, mt=91)
    assert checks["joint"][0] == 2 and checks["joint"][1] < 5e-4
    made.a.function1ds[1].ys = made.a.function1ds[1].ys * 1.5
    with pytest.raises(TableCheckError):
        again(form, made, zaTarget=23051)


def test_the_processing_report_says_what_was_read_again():
    from kika.endf.processing_report import _tables_check

    report = m.ConversionReport()
    tabulateDistribution(joint(), TabulationContext(awr=50.0, zaTarget=23051, mt=91, report=report))
    whole = m.ConversionReport()
    whole.extend(report)
    whole.extend(report)
    distance = report.tableChecks["joint"][1]
    assert distance > 0 and whole.tableChecks["joint"] == (4, distance) and whole.isClean
    write = dict(stage="write", status="done", details=dict(format="hdf5", tables=whole.tableChecks))
    found = _tables_check([write])
    assert found["status"] == "passed" and "4 joint tables of energy and cosine" in found["result"]
    assert _tables_check([dict(write, details={})]) is None


def test_two_frames_read_again():
    law = m.Evaporation(U=m.PhysicalQuantity(1e6, "eV"), theta=m.XYs1d(xs=np.array([1.2e7, 1.4e7]), ys=np.array([1e6, 1.2e6])))
    law = TwoFrames(law, 17.8)
    made, _ = tabulateJoint(law, OPTIONS)
    checks = TableChecks()
    checkJoint(law, made, checks, OPTIONS, what="MT16 n")
    assert checks.found["joint"][1] < 5e-4
    nodes = made.energyAngular.function2ds[0].function1ds
    k = len(nodes) // 2
    nodes[k - 5:k + 5] = [copy.copy(nodes[k - 60]) for _ in range(10)]
    with pytest.raises(TableCheckError):
        checkJoint(law, made, checks, OPTIONS, what="MT16 n")
