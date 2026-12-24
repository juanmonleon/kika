"""kika's own thermal inelastic tables: the kernel's pieces.

The free gas, whose kernel has a closed form, is also checked as a whole table.
"""
import dataclasses

import numpy as np
import pytest

native = pytest.importorskip("kika.processing._thermal_native")

from kika.processing.thermal import SABFLG, ZERO_BOUND, _aceTables, _logS  # noqa: E402


# -- the Python loop the native tpend + ACER kernel reproduces bit for bit ----------------
def _reference_tpend(x, y, xsi):
    """What THERMR's ``tpend`` leaves on the tape ACER reads: ``(E', y)``.

    The density is σ(E→E')/σ(E), to 7 figures (6 below 1e-9) -- so ACER's 1e-6
    merge threshold is on a unit area, not in barns -- and the density and the cosines
    then go through NJOY's 11-column ENDF writer (``endf.f90`` ``a11``): 7
    significant figures in exponent form, 9 in the fixed form it uses for
    positive values in (0.1, 1e7). The outgoing energies are not rounded, unlike ``tpend``'s.
    """
    out = y.copy()
    rx = 1.0 / xsi
    out[:, 0] = [native.sigfig(v * rx, 7, 0) if v * rx >= 1e-9 else native.sigfig(v * rx, 6, 0)
                 for v in y[:, 0]]
    x = np.ascontiguousarray(x, dtype=float).copy()
    out = np.ascontiguousarray(out, dtype=float)
    native.endf11(out.reshape(-1))
    return x, out


def _reference_acer(x, y, nang):
    """ACER's ``acesix`` (``iwt = 2``, translated; see ``NOTICE``) on one incident energy: ``(E', pdf, cdf, cosines)``.

    ``y`` is what THERMR's ``tpend`` leaves on the tape (:func:`_reference_tpend`). Where the points it skips are a
    step of the density, the last of them stays; ``acesix`` drops it.
    """
    nep = len(x)
    cos = y[:, 1:1 + nang].copy()
    if nep >= 3:
        cos[0] = cos[1]
        cos[-1] = cos[-2]
    sig = y[:, 0]
    eps = 1e-5
    out_x, out_y, out_f, out_c = [], [], [], []
    xl, yl = px, py = x[0], sig[0]
    total = 0.0
    fract = 1.0
    i = 0
    while i < nep:
        xi, yi = x[i], sig[i]
        i += 1
        while True:
            add = (yi + yl) * (xi - xl) / 2
            if xi == xl:
                break
            if i == nep:
                xn = xi
                fract = total + add
            else:
                if total + add > eps / 10:
                    fract = total + add
                if not total + add >= fract - fract / 10000:
                    total += add
                    break
                if total + add < fract + fract / 10000:
                    xn = xi
                elif abs(yi - yl) > (yi + yl) / 100000:
                    f = (yi - yl) / (xi - xl)
                    disc = abs((yl / f) ** 2 + 2 * (fract - total) / f)
                    xn = xl - yl / f + np.sign(f) * np.sqrt(disc)
                else:
                    xn = min(xl + (fract - total) / yl, xi)
            step = xl > px and abs((yi + py) * (xi - px) / 2 - (total + add)) > eps / 10
            if step:
                xn, fract = xl, total
            yn = yl if step else yl + (yi - yl) * (xn - xl) / (xi - xl)
            # The cosines at xn, found as ACER finds them: the first THERMR
            # point at or above xn (aceth.f90:432-443), then that point's own
            # cosines when xn is within eps of it (iwt=2: it always is).
            k = 1
            while k < nep - 1 and x[k] < xn:
                k += 1
            lo, hi = x[k - 1], x[k]
            if abs(xn - hi) < eps:
                c = cos[k]
            elif abs(xn - lo) < eps:
                c = cos[k - 1]
            else:
                c = cos[k - 1] + (cos[k] - cos[k - 1]) * (xn - lo) / (hi - lo)
            out_x.append(xn)
            out_y.append(yn)
            out_f.append(fract)
            out_c.append(np.clip(c, -1.0, 1.0))
            xl, yl = px, py = xn, yn
            fract = 1.0
            total = 0.0
            if xl < xi:
                continue
            break
        xl, yl = xi, yi
    area = np.cumsum(out_f)
    total = area[-1] if len(area) else 0.0
    return (np.asarray(out_x), np.asarray(out_y) / total, area / total, np.asarray(out_c))



def test_endf11_reads_back_as_njoy_writes():
    a = np.array([4.9011135e-10, 0.321876663, 8.6793154e-6, -0.94172753, 1234.56789012, 0.0])
    native.endf11(a)
    assert a.tolist() == [4.90111e-10, 0.32187666, 8.679315e-06, -0.9417275, 1234.56789, 0.0]


def test_sigfig_is_njoys():
    assert native.sigfig(2250.0, 7, 1) == pytest.approx(2250.001, rel=1e-12)
    assert native.sigfig(0.0253, 8, 0) == pytest.approx(0.0253, rel=1e-12)


def test_sig_at_a_table_node_is_the_tabulated_s():
    alpha = np.array([0.1, 0.2, 0.4, 0.8, 1.6])
    beta = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    S = np.exp(-alpha[None, :] - beta[:, None])          # [ib, ia]
    sab = np.log(S).ravel()
    tev, az, sb = 0.0253, 1.0, 20.0
    e = 0.05
    b, a = 1.0, 0.4                                       # nodes beta[2], alpha[2]
    ep = e + b * tev
    u = (e + ep - a * az * tev) / (2 * np.sqrt(e * ep))
    got = native.sig(e, ep, u, tev, tev, az, sb, 0.0, 0.0, tev, tev, 0.0, 0, 0, 5, 5,
                     alpha, beta, sab)
    expect = sb / (2 * tev) * np.sqrt(ep / e) * np.exp(np.log(S[2, 2]) - b / 2)
    assert got == pytest.approx(expect, rel=1e-12)


def test_acer_merges_intervals_below_one_millionth_of_the_area():
    x = np.array([0.0, 1e-9, 2e-9, 1.0, 2.0])
    y = np.zeros((5, 3))
    y[:, 0] = [0.0, 1e-9, 2e-9, 1.0, 0.0]                # the first intervals carry < 1e-6
    y[:, 1:] = [[0.1, 0.2]] * 5
    ex, pdf, cdf, cos = _aceTables(x, y, 1.0, 2)
    assert ex.tolist() == [1.0, 2.0]                     # 1e-9, 2e-9 merged into 1.0
    assert cdf[-1] == pytest.approx(1.0)


def test_both_sides_of_a_step_of_the_density_are_kept():
    x = np.array([0.0, 1.0, 1.0 + 1e-9, 2.0, 3.0])
    y = np.zeros((5, 3))
    y[:, 0] = [1.0, 1.0, 0.1, 0.1, 0.0]                  # the step has no area; the chord from 1 to 2 would have 0.55
    y[:, 1:] = [[0.1, 0.2], [0.1, 0.2], [0.5, 0.6], [0.5, 0.6], [0.5, 0.6]]
    ex, pdf, cdf, cos = _aceTables(x, y, 1.0, 2)
    assert ex.tolist() == [1.0, 1.0 + 1e-9, 2.0, 3.0]
    assert pdf == pytest.approx(np.array([1.0, 0.1, 0.1, 0.0]) / 1.15)
    assert np.diff(cdf)[1] == pytest.approx(0.1 / 1.15)
    assert cos[1].tolist() == [0.5, 0.6]


@pytest.mark.parametrize("seed", range(6))
def test_the_native_ace_tables_are_the_python_loop_bit_for_bit(seed):
    rng = np.random.default_rng(seed)
    n, nang = 400, 8
    x = np.sort(rng.uniform(0, 2, n)) * 10.0 ** rng.integers(-3, 1)
    x[0] = 0.0
    y = np.empty((n, nang + 1))
    y[:, 0] = rng.lognormal(0, 3, n) * (rng.random(n) > 0.05)    # some zeros, a wide range
    y[:, 1:] = np.sort(rng.uniform(-1.05, 1.05, (n, nang)), axis=1)
    xsi = float(rng.uniform(0.5, 50))
    expect = _reference_acer(*_reference_tpend(x, y, xsi), nang)
    got = _aceTables(x, y, xsi, nang)
    for a, b in zip(expect, got):
        assert a.shape == b.shape and np.array_equal(a, b)


# -- free gas (THERMR iinc=1) ------------------------------------------------
from math import erf, exp, pi, sqrt  # noqa: E402

from kika.processing import thermal as th  # noqa: E402


def _free_gas_total(A, kT, E):
    """sigma(E)/sigma_f of a free gas (target-at-rest sigma_f constant), closed form."""
    y = sqrt(A * E / kT)
    return (1 + 1 / (2 * y * y)) * erf(y) + exp(-y * y) / (y * sqrt(pi))


def test_sig_free_gas_is_the_closed_form_kernel():
    A, T = 15.858, 293.6
    inputs = th.freeGasInputs(A, T, 10.0)
    tev = inputs.tev
    e, ep, u = 0.0253, 0.031, 0.3
    got = native.sig(e, ep, u, tev, th.KT0, inputs.az, inputs.sb, 0.0, 0.0, tev, 0.0, 0.0, 0, 0,
                     len(inputs.alpha), len(inputs.beta), inputs.alpha, inputs.beta, inputs.sab, 1)
    a = (e + ep - 2 * u * sqrt(e * ep)) / (A * tev)
    b = (ep - e) / tev
    S = exp(-(a + b) ** 2 / (4 * a)) / sqrt(4 * pi * a)
    expect = ((A + 1) / A) ** 2 / (2 * tev) * sqrt(ep / e) * S
    assert got == pytest.approx(expect, rel=1e-13)


@pytest.mark.parametrize("A", [0.99917, 15.858, pytest.param(236.006, id="236.006")])
@pytest.mark.parametrize("E", [1e-5, 0.0253, 1.55])
def test_calcem_free_gas_integral_within_the_declared_budget(A, E):
    # calcem's integral (sigma_f = 1) within 2e-3 of the closed form.
    options = th.ThermalInelasticOptions(iinc=1)
    inputs = th.freeGasInputs(A, 293.6, 10.0)
    _, _, xsi = th._calcem(inputs, native.sigfig(E, 8, 0), options, 64)
    assert xsi == pytest.approx(_free_gas_total(A, inputs.tev, E), rel=2e-3)


def test_free_gas_tables_carry_the_elastic_and_normalised_spectra():
    E = np.array([1e-6, 1.0, 20.0])
    sigma = np.array([30.0, 20.0, 20.0])
    xs, form, emax = th.freeGasTables(15.858, 293.6, (E, sigma), emax=0.05,
                                      options=th.ThermalInelasticOptions(iinc=1, workers=1))
    assert emax < 0.05
    assert np.allclose(xs.ys, np.interp(xs.xs, E, sigma), rtol=1e-9)
    for spectrum in form.energy.function1ds:
        assert spectrum.cdf[-1] == pytest.approx(1.0, abs=1e-12)


def test_the_tables_do_not_depend_on_the_workers():
    def flat(result):
        xs, form, _ = result
        out = [xs.xs, xs.ys]
        for spectrum, angular in zip(form.energy.function1ds, form.energyAngular.function2ds):
            out += [spectrum.xs, spectrum.pdf, spectrum.cdf] + [t.xs for t in angular.function1ds]
        return out
    elastic = ([1e-6, 1.0], [20.0, 20.0])
    one, many = (flat(th.freeGasTables(15.858, 293.6, elastic, emax=0.05,
                                       options=th.ThermalInelasticOptions(iinc=1, workers=w)))
                 for w in (1, 4))
    assert len(one) == len(many)
    assert all(np.array_equal(a, b) for a, b in zip(one, many))


def test_process_thermal_takes_the_workers_as_process_suite_does(monkeypatch):
    from kika.hdf5 import thermal_processing

    seen = {}
    monkeypatch.setattr(thermal_processing, "_processFreeGas",
                        lambda path, **kwargs: seen.update(kwargs["options"].__dict__))
    thermal_processing.processThermal("n-001_H_001.endf", name="c_H_free", temperatures=[293.6],
                                      options=th.ThermalInelasticOptions(iinc=1), workers=3)
    assert seen["workers"] == 3 and seen["iinc"] == 1


def test_free_gas_options_are_checked():
    elastic = ([1e-5, 10.0], [20.0, 20.0])
    with pytest.raises(ValueError, match="iinc"):
        th.freeGasTables(1.0, 293.6, elastic, options=th.ThermalInelasticOptions())
    with pytest.raises(ValueError, match="iinc"):
        th.inelasticTables(None, 293.6, options=th.ThermalInelasticOptions(iinc=1))
    with pytest.raises(ValueError, match="3000"):
        th.freeGasInputs(1.0, 3500.0, 10.0)
    with pytest.raises(ValueError, match="does not reach"):
        th.freeGasTables(1.0, 293.6, ([1e-3, 10.0], [20.0, 20.0]), emax=0.1)


def test_corrected_free_gas_pdf_and_cdf_describe_the_same_tail_mass():
    # ACER can join a nonzero tail PDF to a distant zero after dropping tiny
    # CDF increments. Normalising CDF[-1] alone does not catch that defect.
    _, form, _ = th.freeGasTables(236.006,293.6,([1e-6,1.],[1.,1.]),emax=3e-5,
                                  options=th.ThermalInelasticOptions(iinc=1,workers=2))
    for spectrum in form.energy.function1ds:
        x=np.asarray(spectrum.xs);p=np.asarray(spectrum.pdf);c=np.asarray(spectrum.cdf)
        areas=np.diff(x)*(p[:-1]+p[1:])/2
        np.testing.assert_allclose(np.diff(c),areas,rtol=1e-9,atol=2e-15)
        assert areas.sum()==pytest.approx(1.,abs=1e-12)
        assert np.all(p>=0)


def _table(e, sigma=1.0, spread=1e-7, mu=0.1):
    """A box of half width *spread* (eV) about the incident energy, with one mean cosine."""
    ex, cdf = np.array([e - spread, e + spread]), np.array([0.0, 1.0])
    running = cdf[:, None] * [mu, -0.5, 0.0]
    return dict(enow=e, sigma=sigma, ex=ex, pdf=np.full(2, 0.5 / spread), cdf=cdf, running=running, stored=running, missed=0.0)


@pytest.mark.parametrize("law", [lambda e: _table(e, sigma=1 / np.sqrt(e)), lambda e: _table(e, spread=0.1 * e),
                                 lambda e: _table(e, mu=np.log(e) / 20)], ids=["sigma", "spectrum", "angle"])
def test_the_incident_grid_keeps_thermrs_nodes_and_adds_what_reading_needs(law):
    compute = lambda points: [law(e) for e in points]  # noqa: E731
    grid = [native.sigfig(float(e), 8, 0) for e in th.EGRID[:20]]
    entries, stuck = th._refine(compute(grid), compute)
    refined = [x["enow"] for x in entries]
    assert set(grid) < set(refined) and refined == sorted(refined) and not stuck
    assert not any(th._misses(law(a), law(b), law((a + b) / 2)) for a, b in zip(refined, refined[1:]))
    steady = lambda points: [_table(e, sigma=3 * e) for e in points]  # noqa: E731
    assert [x["enow"] for x in th._refine(steady(grid), steady)[0]] == grid


def test_the_grid_reads_the_cosines_the_table_stores():
    left, right, middle = (dict(_table(e)) for e in (1.0, 1.2, 1.1))
    assert not th._misses(left, right, middle)
    right["stored"] = right["running"] + [[0.0, 0.0, 0.0], [0.0, 5e-3, 0.0]]
    assert th._misses(left, right, middle)


def test_an_interval_the_least_step_does_not_solve_stops_the_run():
    compute = lambda points, cosines: [dict(_table(e, sigma=1.0 + (e > 1.05)), cos=np.zeros((2, cosines)),  # noqa: E731
                                            legendre=np.zeros((2, 3)), running=np.zeros((2, 3))) for e in points]
    with pytest.raises(ValueError, match="between them still misses"):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(th, "COSINE_TOL", 1.0)
            th._incident([1.0, 1.2], compute, 293.6)


def test_thermrs_grid_misses_a_one_over_v_cross_section_by_three_percent():
    grid = np.asarray(th.EGRID, dtype=float)
    middle = (grid[:-1] + grid[1:]) / 2
    error = np.interp(middle, grid, 1 / np.sqrt(grid)) * np.sqrt(middle) - 1
    assert len(grid) == 118
    assert 0.030 < error.max() < 0.032 and middle[error.argmax()] < grid[1]
    compute = lambda points: [_table(e, sigma=1 / np.sqrt(e)) for e in points]  # noqa: E731
    assert (error > th.SIGMA_TOL).sum() == 45
    assert len(th._refine(compute(list(grid)), compute)[0]) == 189


def test_a_zero_is_a_value_only_where_it_cannot_matter():
    beta = np.array([0.0, 40.0, 150.0, 300.0])
    S = np.array([[1.0, 1.0], [1e-30, 0.0], [0.0, 1e-60], [0.0, 1e-200]])
    lnS, zeros = _logS(S, beta, emax=200.0, lasym=0)
    star = 2 * (np.log(ZERO_BOUND / 200.0) - np.log(1e-60))
    assert 150.0 < star < 300.0
    assert lnS[1, 1] == lnS[2, 0] == lnS[2, 1] == pytest.approx(np.log(1e-60))
    assert lnS[3].tolist() == [SABFLG, SABFLG]
    assert (zeros.values, zeros.shortTime, zeros.cut) == (2, 2, 1)
    signed, _ = _logS(S, beta, emax=200.0, lasym=1)
    assert signed[3, 0] == pytest.approx(np.log(1e-60)), "a gain of energy is never underflow"


def test_a_cell_with_an_underflowed_corner_takes_the_short_collision_time_law():
    alpha, beta, tev, az, sb = np.array([0.1, 0.4, 0.8]), np.array([0.0, 0.5, 1.0]), 0.0253, 1.0, 20.0
    whole, corner, empty = np.full(9, -1.0), np.full(9, -1.0), np.full(9, SABFLG)
    corner[1] = SABFLG
    e = 0.05
    ep = e + 0.2 * tev
    u = (e + ep - 0.2 * az * tev) / (2 * np.sqrt(e * ep))
    read = lambda sab: native.sig(e, ep, u, tev, tev, az, sb, 0.0, 0.0, tev, tev, 0.0, 0, 0, 3, 3,  # noqa: E731
                                  alpha, beta, sab)
    assert read(corner) == read(empty) > 0
    assert read(corner) != read(whole)


def test_the_table_ends_at_the_upper_energy_of_the_law(monkeypatch):
    from types import SimpleNamespace as NS
    from kika.processing import thermal as T

    def entry(kernel, enow, inputs, nmix, elastic):
        edges = np.array([0.0, 1.0])
        return dict(enow=enow, ex=edges, pdf=np.ones(2), cdf=edges, cos=np.zeros((2, 64)), sigma=1.0,
                    legendre=np.array([[0.0, -0.5, 0.0]] * 2), running=np.array([[0.0, 0.0, 0.0], [0.0, -0.5, 0.0]]))

    monkeypatch.setattr(T, "_calcem", lambda *args: None)
    monkeypatch.setattr(T, "_entry", entry)
    for emax, before in ((5.0, 4.9), (10.0, 9.85), (63.25, 10.0)):
        xs, _, top = T._tables(NS(emax=emax, iinc=2), 293.6, 1, T.ThermalInelasticOptions(workers=1), None, None)
        energies = np.asarray(xs.xs)
        assert top == energies[-1] == pytest.approx(emax, rel=1e-12)
        assert before in energies.round(12)
        assert not np.isin(T.EGRID, energies[:-1][energies[:-1] > before + 1e-9].round(12)).any()


def _law(temperatures, S):
    from kika.nuclear_data import model as m

    axes = m.Axes([m.Grid(index, label, unit, style=m.GridStyle.points, values=np.array(values)) for index, label, unit, values in
                   ((3, "temperature", "K", temperatures), (2, "beta", "", [0.0, 1.0]), (1, "alpha", "", [0.5, 1.0]))]
                  + [m.Axis(0, "S_alpha_beta", "")])
    table = m.Gridded3d(values=np.asarray(S), axes=axes)
    quantity = m.PhysicalQuantity

    def atom(pid, count, bound, kernel, **more):
        return m.ScatteringAtom(pid=pid, numberPerMolecule=count, mass=quantity(16.0, "amu"), e_max=quantity(5.0, "eV"),
                                boundAtomCrossSection=quantity(bound, "b"),
                                selfScatteringKernel=m.SelfScatteringKernel(kernel, symmetric=True), **more)

    return m.IncoherentInelastic(primaryScatterer="a", scatteringAtoms=[
        atom("a", 3, 80.0, table, primaryScatterer=True), atom("b", 6, 4.0, m.SCTApproximation())])


def test_a_secondary_atom_counts_every_one_of_its_atoms():
    law = _law([293.6], np.full((1, 2, 2), 0.5))
    assert th.thermalInputs(law, 293.6).sb2 == pytest.approx(4.0 * 6 / 3)


@pytest.mark.parametrize("temperature, S", [(600.0, 0.25), (601.0, 0.5), (600.9, 0.5)])
def test_the_law_is_read_at_the_nearest_tabulated_temperature(temperature, S):
    law = _law([600.0, 601.0], np.repeat([0.25, 0.5], 4).reshape(2, 2, 2))
    assert np.exp(np.asarray(th.thermalInputs(law, temperature).sab)) == pytest.approx(S)


@pytest.mark.parametrize("lat, lasym", [(0, 0), (1, 0), (0, 1)])
def test_below_the_first_alpha_a_crystal_keeps_its_sum_rule(lat, lasym):
    alpha, beta = np.array([0.5, 1.0, 2.0]), np.array([0.0, 0.5, 1.0])
    sab = np.array([-1.2, -1.5, -2.0, -1.3, -1.5, -1.9, -1.6, -1.7, -1.8])
    tev, az, e, lam = 0.04, 10.0, 0.05, 3.0
    ep = e + 0.3 * tev
    unit = az * (th.KT0 if lat else tev)
    read = lambda a, *crystal: native.sig(e, ep, (e + ep - a * unit) / (2 * np.sqrt(e * ep)), tev, th.KT0, az, 20.0, 0.0, 0.0,  # noqa: E731
                                          tev, tev, 0.0, lat, lasym, 3, 3, alpha, beta, sab, 2, *crystal)
    for a in (0.01, 0.1, 0.45, 0.5 * (1 - 1e-12)):
        assert read(a, lam) / read(0.5) == pytest.approx(np.expm1(-lam * a) / np.expm1(-lam * 0.5), rel=1e-9)
    assert read(0.7, lam) == read(0.7), "the table itself is not touched"


def test_the_debye_waller_factor_turns_the_rule_for_liquids_off():
    law = _law([293.6], [[[0.5, 0.4], [0.3, 0.3]]])
    liquid, crystal = th.thermalInputs(law, 293.6), th.thermalInputs(law, 293.6, debyeWaller=10.0)
    assert liquid.cliq > 0 and liquid.lam == 0
    assert crystal.cliq == 0 and crystal.lam == pytest.approx(crystal.az * crystal.tev * 10.0)
    law.calculatedAtThermal = True
    thermal = th.thermalInputs(law, 293.6, debyeWaller=10.0)
    assert thermal.lat == 1 and thermal.lam == pytest.approx(thermal.az * th.KT0 * 10.0)
    with pytest.raises(ValueError, match="positive"):
        th.thermalInputs(law, 293.6, debyeWaller=0.0)


def _gaussian_crystal(alpha, beta, lam):
    """S of a crystal whose n-phonon terms are Gaussians in beta: detailed balance, recoil and the sum rule hold exactly."""
    from scipy.special import gammaln

    n = np.arange(1, 200)
    a, b = (np.asarray(v, float)[..., None] for v in np.broadcast_arrays(alpha, beta))
    w = n / lam
    return np.exp(-lam * a + n * np.log(lam * a) - gammaln(n + 1) - (b * b + w * w) / (4 * w) - 0.5 * np.log(4 * np.pi * w)).sum(-1)


def _gaussian_crystal_sigma(e, az, tev, lam):
    beta = np.linspace(-e / tev, 25, 1501)
    x, weight = np.polynomial.legendre.leggauss(48)
    low, high = (np.abs(np.sqrt(e) + s * np.sqrt(e + beta * tev)) / np.sqrt(az * tev) for s in (-1, 1))
    root = (low + high)[:, None] / 2 + (high - low)[:, None] / 2 * x
    inner = (_gaussian_crystal(root**2, beta[:, None], lam) * 2 * root * weight).sum(1) * (high - low) / 2
    return az * tev / (4 * e) * np.trapezoid(inner * np.exp(-beta / 2), beta)


@pytest.mark.parametrize("lam, first, low, high", [(4.57, 0.02, 0.997, 1.001), (4.57, 0.5, 0.85, 1.27), (18.3, 0.247, 0.86, 1.79)])
def test_a_crystal_whose_alpha_grid_starts_high_keeps_its_cross_section(lam, first, low, high):
    alpha, beta = np.geomspace(first, 60, 60), np.concatenate([np.linspace(0, 4, 41), np.linspace(4.25, 20, 64)])
    lnS = np.log(np.maximum(_gaussian_crystal(alpha, beta[:, None], lam), 1e-97))
    crystal = dataclasses.replace(th.freeGasInputs(39.7, 296.0, 1.0), alpha=alpha, beta=beta, sab=lnS.ravel(), iinc=2, sb=1.0, lam=lam)
    options = th.ThermalInelasticOptions(workers=1)
    sigma = lambda inputs, e: th._entry(th._calcem(inputs, e, options, 8), e, inputs, 1, None)["sigma"]  # noqa: E731
    for e in (1e-4, 1e-3, 5e-3, 0.0253, 0.06):
        assert low < sigma(crystal, e) / _gaussian_crystal_sigma(e, crystal.az, crystal.tev, lam) < high
    if first > 0.1:
        liquid = dataclasses.replace(crystal, lam=0.0, cliq=(lnS[0, 0] - lnS[1, 0]) * alpha[0] / beta[1] ** 2)
        assert lnS[0, 0] > lnS[0, 1], "THERMR takes this crystal for a liquid"
        assert sigma(liquid, 1e-3) > 8 * _gaussian_crystal_sigma(1e-3, crystal.az, crystal.tev, lam)


@pytest.mark.parametrize("first, warned", [(0.5, True), (0.005, False)])
def test_an_alpha_grid_that_starts_out_of_reach_is_reported(first, warned):
    from types import SimpleNamespace

    q = SimpleNamespace(alpha=[first], az=40.0, lat=0, tev=0.0253)
    energy, flux = th._belowTheAlphaGrid(q)
    speed = np.linspace(0.0, energy / q.tev, 20001)
    assert energy == pytest.approx(first * 40.0 * 0.0253 / 4)
    assert flux == pytest.approx(np.trapezoid(speed * np.exp(-speed), speed), rel=1e-6)
    assert (flux > 0.01) == warned


def _spectrum(e, law, alpha, beta, sab, tol=1e-3):
    x, y = np.zeros(50000), np.zeros(50000 * 11)
    n, sigma = native.calcem(e, *law, 9, tol, len(alpha), len(beta), 50000, alpha, beta, sab, x, y, 2)
    return x[:n], y[:n * 11].reshape(n, 11)[:, 0], sigma


def _density(e, outgoing, law, alpha, beta, sab):
    mu, w = np.polynomial.legendre.leggauss(40)
    return np.dot(w, [native.sig(e, outgoing, u, *law, len(alpha), len(beta), alpha, beta, sab, 2) for u in mu])


def test_a_step_of_the_density_inside_the_first_panel_is_not_lost():
    kT, e = 0.0253, 0.0060
    alpha, beta = np.array([0.5, 1.0, 1.5, 2.0]), np.array([0.0, 0.08, 0.16, 0.24, 0.4, 1.0])
    sab = (np.array([[-1.0], [-1.1], [-1.3], [-1.6], [-2.2], [-4.0]]) + np.log(alpha / alpha[0])).ravel()
    law = (kT, kT, 40.0, 20.0, 0.0, 0.0, kT, 0.0, 30.0, 1, 0)   # cliq = 30: |beta| > 0.2 is another rule
    x, y, _ = _spectrum(e, law, alpha, beta, sab)
    at = 0.9 * (e - 0.2 * kT)
    assert np.interp(at, x, y) == pytest.approx(_density(e, at, law, alpha, beta, sab), rel=2e-3)


def test_a_diffusion_peak_narrower_than_eight_digits_keeps_its_area():
    kT, e, bound = 0.0253, 2.0, 20.0
    alpha, beta = np.geomspace(1e-9, 400.0, 120), np.concatenate([[0.0], np.geomspace(1e-9, 90.0, 150)])
    width = 1e-6 * alpha
    sab = (np.log(width / (np.pi * (beta[:, None] ** 2 + width ** 2))) - beta[:, None] / 2).ravel()
    law = (kT, kT, 1.0, bound, 0.0, 0.0, kT, 0.0, 0.0, 0, 0)
    assert _spectrum(e, law, alpha, beta, sab)[2] == pytest.approx(bound, rel=2e-3)


def test_the_spectrum_does_not_depend_on_the_size_of_the_cross_section():
    alpha, beta = np.geomspace(0.01, 50.0, 40), np.linspace(0.0, 40.0, 60)
    sab = (-alpha - beta[:, None] ** 2 / (4 * alpha)).ravel()
    cumulative = []
    for bound in (1.0, 1e-5):
        x, y, sigma = _spectrum(0.03, (0.0253, 0.0253, 12.0, bound, 0.0, 0.0, 0.0253, 0.0, 0.0, 0, 0), alpha, beta, sab)
        cumulative.append(np.interp(np.linspace(0.0, 0.2, 50), x, np.r_[0.0, np.cumsum(np.diff(x) * (y[1:] + y[:-1]) / 2)] / sigma))
    assert np.abs(cumulative[0] - cumulative[1]).max() < 1e-4


def test_the_integral_over_mu_does_not_step_over_peaks_of_the_alpha_table():
    kT, A, e = 0.0253, 9.0, 0.05
    alpha, beta = np.arange(0.01, 1.8, 0.01), np.array([0.0, 0.3, 0.6])
    from_peak = (alpha + 0.155) % 0.31 - 0.155
    sab = np.tile(np.log(1e-3 + np.exp(-(from_peak / 0.012) ** 2)), 3)
    law = (kT, kT, A, 20.0, 0.0, 0.0, kT, 0.0, 0.0, 0, 0)
    capacity = 50000
    x, y = np.zeros(capacity), np.zeros(capacity * 7)
    n, _ = native.calcem(e, *law, 5, 1e-2, len(alpha), 3, capacity, alpha, beta, sab, x, y, 2)
    i = np.abs(x[:n] - e - 0.5 * kT).argmin()
    u = np.linspace(-1, 1, 8001)
    row = np.array([native.sig(e, x[i], v, *law, len(alpha), 3, alpha, beta, sab, 2) for v in u])
    area = lambda f: np.sum(f[1:] + f[:-1]) * (u[1] - u[0]) / 2  # noqa: E731
    assert y[7 * i] == pytest.approx(area(row), rel=1e-2)
    assert y[7 * i + 5] == pytest.approx(area(row * (1.5 * u * u - 0.5)) / area(row), abs=2e-3)
    assert y[7 * i + 6] == pytest.approx(area(row * (2.5 * u * u - 1.5) * u) / area(row), abs=2e-3)


def test_the_free_gas_moments_are_those_of_the_kernel():
    inputs = th.freeGasInputs(0.99917, 293.6, 10.0)
    x, y, _ = th._calcem(inputs, 0.1, th.ThermalInelasticOptions(iinc=1), 64)
    nodes, weights = np.polynomial.legendre.leggauss(400)
    for i in np.abs(x[:, None] - [0.02, 0.08, 0.13]).argmin(0):
        top = np.sqrt(2.0)                                       # mu = 1 - v^2 removes the peak at mu = 1
        v, w = (nodes + 1) / 2 * top, weights * top / 2
        mu = 1 - v * v
        alpha = (0.1 + x[i] - 2 * mu * np.sqrt(0.1 * x[i])) / (inputs.az * inputs.tev)
        beta = (x[i] - 0.1) / inputs.tev
        row = 2 * v * w * np.exp(-(alpha + beta) ** 2 / (4 * alpha)) / np.sqrt(alpha)
        exact = [(row * f).sum() / row.sum() for f in (mu, 1.5 * mu * mu - 0.5, (2.5 * mu * mu - 1.5) * mu)]
        got = [y[i, 1:65].mean(), y[i, -2], y[i, -1]]
        assert got == pytest.approx(exact, abs=1e-6)


@pytest.mark.parametrize("A, T", [(0.99917, 20.0), (15.858, 293.6)])
def test_the_outgoing_grid_holds_the_second_and_third_moments(A, T):
    def moments(tol):
        options = th.ThermalInelasticOptions(iinc=1, tol=tol, capacity=400_000)
        x, y, _ = th._calcem(th.freeGasInputs(A, T, 10.0), 9.0, options, 64)
        areas = (y[1:, 0, None] * y[1:, -2:] + y[:-1, 0, None] * y[:-1, -2:]) / 2 * np.diff(x)[:, None]
        return x, np.vstack([[0, 0], np.cumsum(areas, axis=0)]) / np.trapezoid(y[:, 0], x)

    x, got = moments(1e-3)
    fine, exact = moments(1e-5)
    for l in (0, 1):
        assert got[:, l] == pytest.approx(np.interp(x, fine, exact[:, l]), abs=6e-4)


def test_a_table_stores_the_fewest_cosines_that_are_enough(monkeypatch):
    def cosines(A):
        form = th.freeGasTables(A, 293.6, ([1e-6, 1.0], [20.0, 20.0]), emax=0.2, options=th.ThermalInelasticOptions(iinc=1))[1]
        return {len(t.xs) for angular in form.energyAngular.function2ds for t in angular.function1ds}

    assert cosines(236.006) == {32}
    assert cosines(0.99917) == {64}
    monkeypatch.setattr(th, "COSINE_TOL", 9e-4)
    assert cosines(0.99917) == {128}
    monkeypatch.setattr(th, "COSINE_TOL", 1e-5)
    with pytest.raises(ValueError, match="256 equiprobable cosines leave"):
        cosines(0.99917)


def test_the_energies_where_a_resonance_spoils_the_free_gas_are_named():
    from kika.nuclear_data.model import ConversionReport
    E = np.unique(np.r_[np.geomspace(1e-6, 30.0, 3000), 6.67 + np.linspace(-0.5, 0.5, 2001)])
    level = 10.0 + 5000.0 / (1 + ((E - 6.67) / 0.012) ** 2)
    assert th._resonanceError(236.0, 293.6, (E, np.full(len(E), 10.0)), [1e-5, 0.0253, 6.67]) == pytest.approx(0.0, abs=1e-12)
    (low, high, error), = th._resonantRanges(236.0, 293.6, (E, level), 10.0)
    assert 5.5 < low < 6.6 and 6.75 < high < 8.0 and 0.3 < error < 1.0

    def told(**cold):
        report = ConversionReport()
        th.freeGasTables(236.0, 293.6, ([1e-6, 1.0], [10.0, 10.0]), emax=3e-5, report=report,
                         options=th.ThermalInelasticOptions(iinc=1, workers=1), **cold)
        return " ".join(report.warnings)
    assert "not looked for" in told()
    assert "resonance" not in told(elastic0K=(E, level))


def test_a_free_gas_spectrum_read_between_two_energies_holds_the_promise():
    A, T = 0.99917, 293.6
    form = th.freeGasTables(A, T, ([1e-6, 1.0], [20.0, 20.0]), emax=0.2, options=th.ThermalInelasticOptions(iinc=1))[1]
    akt = A * 8.617333262e-5 * T
    nodes, weights = np.polynomial.legendre.leggauss(60)

    def exact(e, x):
        """The kernel over u = sqrt(alpha), accumulated in E' with P0 to P3."""
        low, high = np.abs(np.sqrt(x) - np.sqrt(e)) / np.sqrt(akt), (np.sqrt(x) + np.sqrt(e)) / np.sqrt(akt)
        u = low[:, None] + (nodes + 1) / 2 * (high - low)[:, None]
        mu = 1 - (u * u - low[:, None] ** 2) * akt / (2 * np.sqrt(e * x))[:, None]
        row = weights * np.exp(-((u + ((x - e) * A / akt)[:, None] / u) / 2) ** 2) * (high - low)[:, None]
        rows = np.column_stack([(row * p).sum(1) for p in (1 + 0 * mu, mu, 1.5 * mu * mu - 0.5, (2.5 * mu * mu - 1.5) * mu)])
        total = np.vstack([np.zeros(4), np.cumsum((rows[1:] + rows[:-1]) / 2 * np.diff(x)[:, None], axis=0)])
        return total / total[-1, 0]

    tables = [(s.outerDomainValue, np.asarray(s.xs), np.asarray(s.pdf), np.asarray(s.cdf), np.array([t.xs for t in a.function1ds]))
              for s, a in zip(form.energy.function1ds, form.energyAngular.function2ds)]
    for (low, *_), (high, *_) in list(zip(tables, tables[1:]))[::4]:
        for part in (0.25, 0.49, 0.75):
            e = low + part * (high - low)
            en, ex, pdf, cdf, mu = tables[[t[0] for t in tables].index(low if part < 0.5 else high)]
            x = np.geomspace(1e-9, e + 16 * akt, 4000)
            q = np.where(x < e - en / 2, x / (2 * e / en - 1), x + en - e)
            c = th._cdfAt(dict(ex=ex, pdf=pdf, cdf=cdf), q)
            p = np.stack([mu, 1.5 * mu * mu - 0.5, (2.5 * mu * mu - 1.5) * mu]).mean(axis=2)
            running = np.column_stack([np.zeros(3), np.cumsum(np.diff(cdf) * (p[:, 1:] + p[:, :-1]) / 2, axis=1)])
            reference = exact(e, x)
            assert np.abs(c - reference[:, 0]).max() < 1e-2
            for l in range(3):
                assert np.abs(np.interp(c, cdf, running[l]) - reference[:, l + 1]).max() < 5e-3
