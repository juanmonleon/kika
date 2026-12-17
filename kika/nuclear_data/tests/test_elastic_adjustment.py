"""The Bayesian adjustment of the elastic channel: exact sensitivities and closure.

The evaluation is the Fe-56 micro-tape; the truth is the same tape with a known
correction inside the prior; the pseudo-data are the truth read through the forward
operator, with noise.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

import kika
from kika.endf.dcs import TofResolution
from kika.endf.writers import elastic_adjustment as eat
from kika.nuclear_data import elastic_adjustment as ea
from kika.nuclear_data.forward import ElasticView, ForwardSetup, forward_dcs

FE56 = Path(kika.__file__).parent / "endf" / "tests" / "data" / "micro_fe56_xs_and_angular.endf"
E = np.linspace(2.0e6, 3.0e6, 41)
BINS = [(x - 4e3, x + 4e3) for x in E]
MU = np.polynomial.legendre.leggauss(8)[0]
SETUP = ForwardSetup(tof=TofResolution(flight_path_m=27.037, delta_t_ns=3.5,
                                       delta_t_is_fwhm=True, min_sigma_e_kev=0.0),
                     temperature_k=293.6, angular_half_width_deg=5.22)
SIGMA_NODES = np.linspace(2.0e6, 3.0e6, 21)
LEG_NODES = np.linspace(2.5e6, 3.0e6, 11)
MAX_ORDER = 4


@pytest.fixture(scope="module")
def suite():
    from kika.endf.model_adapter.pendf import attachReconstruction

    s = kika.read(str(FE56), format="endf")
    attachReconstruction(s, FE56)
    return s


def _model(suite, grid_tolerance=1e-4):
    label = "recon"
    return ea._Model(suite, label, E, MU, BINS, SETUP, SIGMA_NODES, LEG_NODES, MAX_ORDER,
                     1e-8, grid_tolerance, 201)


def _prior():
    """5 % on σ in two groups, 0.02 absolute-equivalent on the coefficients."""
    edges = np.array([1.0e6, 2.5e6, 4.0e6])
    rel = np.array([[0.05 ** 2, 0.5 * 0.05 ** 2], [0.5 * 0.05 ** 2, 0.05 ** 2]])
    return ea.ElasticPrior(sigma_edges=edges, sigma_relative=rel)


def test_hats_are_a_partition_inside_and_zero_past_the_ends():
    h = ea._hats(SIGMA_NODES, np.linspace(1.9e6, 3.1e6, 301))
    q = np.linspace(2.0e6, 3.0e6, 101)
    assert np.allclose(ea._hats(SIGMA_NODES, q).sum(1), 1.0)
    assert np.all(h >= 0)
    assert np.all(ea._hats(SIGMA_NODES, np.array([1.9e6, 3.1e6])) == 0)


def test_no_correction_is_the_evaluation(suite):
    m = _model(suite)
    n = SIGMA_NODES.size + MAX_ORDER * LEG_NODES.size
    out, _ = m.apply(np.zeros(n))
    v0, v1 = ElasticView.from_suite(suite), ElasticView.from_suite(out)
    assert np.array_equal(v0.xs_values, v1.xs_values)
    dcs = m.read(out, np.zeros(n))[0]
    assert np.allclose(dcs, forward_dcs(v0, E, MU, SETUP, BINS)["dcs"], rtol=1e-12)


@pytest.mark.parametrize("at_zero", [True, False])
def test_the_sensitivities_are_the_derivatives_of_the_reading(suite, at_zero):
    m = _model(suite, grid_tolerance=1e-8)
    n = SIGMA_NODES.size + MAX_ORDER * LEG_NODES.size
    rng = np.random.default_rng(1)
    x = np.zeros(n) if at_zero else 0.01 * rng.standard_normal(n)
    if not at_zero:
        x[SIGMA_NODES.size:] *= 0.3
    here, _ = m.apply(x)
    _, g = m.read(here, x)
    k = SIGMA_NODES.size
    for col in (3, 10, k + 2, k + LEG_NODES.size + 5, k + 3 * LEG_NODES.size + 7):
        h = 1e-3
        up, dn = x.copy(), x.copy()
        up[col] += h
        dn[col] -= h
        fd = (m.read(m.apply(up)[0], up)[0] - m.read(m.apply(dn)[0], dn)[0]).ravel() / (2 * h)
        scale = np.max(np.abs(fd)) + 1e-30
        assert np.max(np.abs(g[:, col] - fd)) / scale < 2e-4, col


def test_a_linear_problem_gives_the_linear_update(suite):
    """σ only, small corrections, every row angle by angle: one linear update of the prior."""
    from kika.algebra import linear_update

    m = _model(suite)
    k = SIGMA_NODES.size
    n = k + MAX_ORDER * LEG_NODES.size
    dcs0, g0 = m.read(suite, np.zeros(n))
    rng = np.random.default_rng(2)
    err = 0.02 * dcs0
    data = dcs0 * (1.0 + 0.02 * rng.standard_normal(dcs0.shape))
    defect = ea.ModelDefect(0.03, 0.05, 1e-6, 1e6, legendre_floor=0.0)
    _, rep = ea.adjust_elastic(suite, E, MU, data, err, SETUP, prior=_prior(), bins_ev=BINS,
                               sigma_nodes_ev=SIGMA_NODES, legendre_nodes_ev=LEG_NODES,
                               max_order=MAX_ORDER, model_defect=defect, fit_model_defect=False,
                               max_iterations=1, shape_emin_ev=0.0)
    lu = linear_update(np.zeros(n), rep.prior_covariance, g0, (data - dcs0).ravel(),
                       np.diag(err.ravel() ** 2), check=False)
    assert np.allclose(rep.mean[:k], lu.mean[:k], rtol=1e-6, atol=1e-9)


def _truth(suite, x_true):
    m = _model(suite)
    return m.apply(x_true)[0]


def _x_true():
    k = SIGMA_NODES.size
    x = np.zeros(k + MAX_ORDER * LEG_NODES.size)
    x[:k] = 0.04 * np.sin((SIGMA_NODES - 2.0e6) / 3.0e5)
    x[k:k + LEG_NODES.size] = 0.02
    x[k + 2 * LEG_NODES.size:k + 3 * LEG_NODES.size] = -0.01
    return x


def test_the_adjustment_closes_on_a_truth_inside_the_prior(suite):
    truth = _truth(suite, _x_true())
    dcs_t = forward_dcs(ElasticView.from_suite(truth), E, MU, SETUP, BINS)["dcs"]
    err = 0.02 * dcs_t
    data = dcs_t + err * np.random.default_rng(3).standard_normal(dcs_t.shape)
    new, rep = ea.adjust_elastic(suite, E, MU, data, err, SETUP, prior=_prior(), bins_ev=BINS,
                                 sigma_nodes_ev=SIGMA_NODES, legendre_nodes_ev=LEG_NODES,
                                 max_order=MAX_ORDER,
                                 model_defect=ea.ModelDefect(0.03, 0.1, 0.2, 3e5, 0.15))
    assert rep.converged
    assert rep.chi2_posterior < rep.chi2_prior
    assert rep.chi2_posterior / rep.n_data == pytest.approx(1.0, abs=0.2)
    q = np.linspace(2.1e6, 2.9e6, 9)
    z = (rep.ratio(q) - (1 + ea._hats(SIGMA_NODES, q) @ _x_true()[:SIGMA_NODES.size])
         ) / np.sqrt(np.diag(rep.ratio_covariance(q)))
    assert np.max(np.abs(z)) < 3.5
    # the input is never modified
    assert np.array_equal(ElasticView.from_suite(suite).xs_values,
                          ElasticView.from_suite(copy.deepcopy(suite)).xs_values)


@pytest.mark.slow
def test_the_posterior_covers_the_truth(suite):
    """Many noisy copies: the standardised error of the posterior mean is N(0, 1)."""
    x_true = _x_true()
    truth = _truth(suite, x_true)
    dcs_t = forward_dcs(ElasticView.from_suite(truth), E, MU, SETUP, BINS)["dcs"]
    err = 0.02 * dcs_t
    defect = ea.ModelDefect(0.03, 0.1, 0.2, 3e5, 0.15)
    q = np.array([2.2e6, 2.5e6, 2.8e6])
    qa = np.array([2.6e6, 2.9e6])
    zr, za = [], []
    rng = np.random.default_rng(4)
    for _ in range(25):
        data = dcs_t + err * rng.standard_normal(dcs_t.shape)
        _, rep = ea.adjust_elastic(suite, E, MU, data, err, SETUP, prior=_prior(), bins_ev=BINS,
                                   sigma_nodes_ev=SIGMA_NODES, legendre_nodes_ev=LEG_NODES,
                                   max_order=MAX_ORDER, model_defect=defect,
                                   fit_model_defect=False)
        r_true = 1 + ea._hats(SIGMA_NODES, q) @ x_true[:SIGMA_NODES.size]
        zr.append((rep.ratio(q) - r_true) / np.sqrt(np.diag(rep.ratio_covariance(q))))
        k = SIGMA_NODES.size
        y_true = x_true[k:].reshape(MAX_ORDER, LEG_NODES.size)
        d_true = ea._hats(LEG_NODES, qa) @ y_true.T
        sd = np.sqrt(np.einsum("ilil->il", rep.legendre_covariance(qa)))
        za.append(((rep.legendre_delta(qa) - d_true) / sd).ravel())
    for z in (np.array(zr).ravel(), np.array(za).ravel()):
        assert abs(z.mean()) < 0.3
        assert z.std() == pytest.approx(1.0, abs=0.25)


def test_rows_below_the_shape_threshold_are_integrated_over_angle():
    e = np.array([1.0e6, 2.0e6, 3.0e6])
    mask2 = np.ones((3, MU.size), bool)
    mask2[0, 2] = False
    t = ea._shape_free_rows(e, MU, mask2, 2.5e6)
    _, w = np.polynomial.legendre.leggauss(MU.size)
    assert t.shape == (1 + MU.size, mask2.sum())
    # the incomplete row below is left out, the complete one is 2π Σ w_i dσ/dΩ_i
    assert np.allclose(t[0, MU.size - 1:2 * MU.size - 1], 2 * np.pi * w)
    assert np.allclose(t[1:, 2 * MU.size - 1:], np.eye(MU.size))


def _small_adjustment(suite):
    truth = _truth(suite, _x_true())
    dcs_t = forward_dcs(ElasticView.from_suite(truth), E, MU, SETUP, BINS)["dcs"]
    err = 0.02 * dcs_t
    data = dcs_t + err * np.random.default_rng(5).standard_normal(dcs_t.shape)
    return ea.adjust_elastic(suite, E, MU, data, err, SETUP, prior=_prior(), bins_ev=BINS,
                             sigma_nodes_ev=SIGMA_NODES, legendre_nodes_ev=LEG_NODES,
                             max_order=MAX_ORDER, model_defect=ea.ModelDefect(0.03, 0.1, 0.2, 3e5, 0.15),
                             fit_model_defect=False)


def test_a_data_covariance_enters_like_the_systematic_it_equals(suite):
    truth = _truth(suite, _x_true())
    dcs_t = forward_dcs(ElasticView.from_suite(truth), E, MU, SETUP, BINS)["dcs"]
    err = 0.02 * dcs_t
    data = dcs_t + err * np.random.default_rng(5).standard_normal(dcs_t.shape)
    u = 0.03 * dcs_t * (MU[None, :] > 0)
    kw = dict(prior=_prior(), bins_ev=BINS, sigma_nodes_ev=SIGMA_NODES, legendre_nodes_ev=LEG_NODES,
              max_order=MAX_ORDER, model_defect=ea.ModelDefect(0.03, 0.1, 0.2, 3e5, 0.15),
              fit_model_defect=False)
    _, a = ea.adjust_elastic(suite, E, MU, data, err, SETUP, systematics=[u], **kw)
    _, b = ea.adjust_elastic(suite, E, MU, data, err, SETUP,
                             data_covariance=np.outer(u.ravel(), u.ravel()), **kw)
    assert np.array_equal(a.mean, b.mean)
    assert np.array_equal(a.covariance, b.covariance)
    with pytest.raises(ValueError, match="data_covariance"):
        ea.adjust_elastic(suite, E, MU, data, err, SETUP, data_covariance=np.eye(3), **kw)


SIGMA_BINS = np.array([[2.1e6, 2.35e6], [2.35e6, 2.6e6], [2.6e6, 2.9e6]])


def test_a_bin_average_reads_like_forward_sigma_and_its_sensitivities_are_derivatives(suite):
    from kika.nuclear_data.forward import forward_sigma

    m = _model(suite, grid_tolerance=1e-8)
    data = ea.SigmaData(SIGMA_BINS, np.zeros(3), np.eye(3))
    s0, g = m.read_sigma(suite, data)
    ref = forward_sigma(ElasticView.from_suite(suite), SIGMA_BINS.mean(1), ForwardSetup(),
                        [tuple(b) for b in SIGMA_BINS])
    assert np.allclose(s0, ref, rtol=1e-12)
    k = SIGMA_NODES.size
    assert not np.any(g[:, k:])
    x = 0.01 * np.random.default_rng(6).standard_normal(k + MAX_ORDER * LEG_NODES.size)
    for col in (2, 6, 13):
        up, dn = x.copy(), x.copy()
        up[col] += 1e-3
        dn[col] -= 1e-3
        fd = (m.read_sigma(m.apply(up)[0], data)[0] - m.read_sigma(m.apply(dn)[0], data)[0]) / 2e-3
        assert np.max(np.abs(g[:, col] - fd)) / (np.max(np.abs(fd)) + 1e-30) < 2e-4, col


def test_bin_averages_alone_give_the_linear_update(suite):
    from kika.algebra import linear_update

    m = _model(suite)
    s0, g = m.read_sigma(suite, ea.SigmaData(SIGMA_BINS, np.zeros(3), np.eye(3)))
    cov = np.diag((0.01 * s0) ** 2)
    data = ea.SigmaData(SIGMA_BINS, s0 * np.array([1.03, 0.98, 1.01]), cov)
    nothing = np.full((E.size, MU.size), np.nan)
    _, rep = ea.adjust_elastic(suite, E, MU, nothing, nothing, SETUP, prior=_prior(), bins_ev=BINS,
                               sigma_data=data, sigma_nodes_ev=SIGMA_NODES,
                               legendre_nodes_ev=LEG_NODES, max_order=MAX_ORDER,
                               model_defect=ea.ModelDefect(0.03, 0.05, 1e-6, 1e6, legendre_floor=0.0),
                               fit_model_defect=False, max_iterations=1)
    lu = linear_update(np.zeros(g.shape[1]), rep.prior_covariance, g, data.values - s0, cov,
                       check=False)
    assert rep.n_data == 3
    assert np.allclose(rep.mean, lu.mean, rtol=1e-6, atol=1e-9)
    with pytest.raises(ValueError, match="sigma_data"):
        ea.adjust_elastic(suite, E, MU, nothing, nothing, SETUP, prior=_prior(), bins_ev=BINS,
                          sigma_data=ea.SigmaData(SIGMA_BINS, s0, np.eye(2)))


def test_apply_reproduces_the_corrected_suite_and_any_draw(suite):
    new, rep = _small_adjustment(suite)
    again = rep.apply(suite)
    assert np.array_equal(ElasticView.from_suite(new).xs_values,
                          ElasticView.from_suite(again).xs_values)
    draws = rep.draws(4000, seed=3)
    assert np.allclose(draws.mean(0), rep.mean, atol=4 * np.sqrt(np.diag(rep.covariance) / 4000) + 1e-12)
    one = rep.apply(suite, draws[0])
    q = np.linspace(2.1e6, 2.9e6, 5)
    expect = 1 + ea._hats(SIGMA_NODES, q) @ draws[0][:SIGMA_NODES.size]
    v0, v1 = ElasticView.from_suite(suite), ElasticView.from_suite(one)
    assert np.allclose(v1.sigma(q) / v0.sigma(q), expect, rtol=2e-4)


def test_narrow_groups_give_the_pointwise_posterior(suite):
    _, rep = _small_adjustment(suite)
    centres = np.array([2.3e6, 2.7e6])
    sig_edges = np.sort(np.concatenate([centres - 50.0, centres + 50.0]))
    leg_edges = np.array([2.7e6 - 50.0, 2.7e6 + 50.0])
    gc = rep.group_covariances(suite, sig_edges, leg_edges)
    rel = gc["sigma_relative"][::2, ::2]
    r = rep.ratio(centres)
    assert np.allclose(gc["sigma_ratio"][::2], r, rtol=1e-6)
    # relative to the corrected group cross section, as an ENDF file pairs them
    assert np.allclose(rel, rep.ratio_covariance(centres) / np.outer(r, r), rtol=1e-3)
    k = SIGMA_NODES.size

    def coefficients(x):
        leaves = ea._rc._leaves(ea._rc._angular_form(rep.apply(suite, x)).angular)
        leaf, = [f for f in leaves if f.function1ds[0].outerDomainValue <= 2.7e6
                 < f.function1ds[-1].outerDomainValue]
        return ea._rc._record_at(leaf, 2.7e6).coefficients[1:MAX_ORDER + 1]

    jac = np.zeros((MAX_ORDER, rep.mean.size - k))
    for col in range(jac.shape[1]):
        step = np.zeros(rep.mean.size)
        step[k + col] = 1e-3
        jac[:, col] = (coefficients(rep.mean + step) - coefficients(rep.mean - step)) / 2e-3
    point = jac @ rep.covariance[k:, k:] @ jac.T
    assert np.allclose(gc["legendre_absolute"], point, rtol=1e-3, atol=1e-14)


# -- the angular correction ------------------------------------------------------

def _shape(records, nodes, max_order=4):
    """The correction on a suite-like stand-in: Legendre records and a flat cross section."""
    from types import SimpleNamespace as NS

    from kika.nuclear_data.model.distributions import AngularTwoBody
    from kika.nuclear_data.model.functions import Legendre, XYs2d

    leaf = XYs2d([Legendre(np.r_[1.0, a], outerDomainValue=e) for e, a in records])
    dist = AngularTwoBody(leaf)
    product = NS(distribution={"eval": dist})
    reaction = NS(outputChannel=NS(products=NS(byPid=lambda pid: [product])))
    view = NS(xs_energies=np.linspace(0.5e6, 4e6, 50), sigma=lambda e: np.ones(np.size(e)))
    return ea.AngularShape(NS(reactions={2: reaction}), view, nodes, ea._extended(nodes),
                           lambda q: ea._hats(nodes, q), max_order), leaf


def _fluctuating(n=60):
    """f ∝ 1 + P_1 cos φ(E): it touches zero at one end of the cosine again and again."""
    e = np.linspace(0.8e6, 2.2e6, n)
    return [(x, np.array([0.333 * np.cos(i), 0.0, 0.0, 0.0])) for i, x in enumerate(e)]


NODES = np.linspace(1.0e6, 2.0e6, 6)


def test_an_evaluation_constant_in_energy_gets_the_plain_sum():
    a0 = np.array([0.2, 0.1, 0.05, 0.0])
    shape, _ = _shape([(e, a0) for e in np.linspace(0.8e6, 2.2e6, 15)], NODES)
    y = 0.01 * np.random.default_rng(0).standard_normal((4, NODES.size))
    records, problems, _ = shape.corrected(y, 1e-6, 501)
    assert not problems
    delta = ea._hats(NODES, shape.energies) @ y.T
    for rec, d in zip(records, delta):
        c = np.pad(rec.coefficients, (0, max(0, 5 - rec.coefficients.size)))
        assert np.allclose(c[1:5], a0 + d, atol=1e-12)
        assert np.allclose(c[5:], 0.0, atol=1e-12)


def test_a_correction_no_sum_could_take_stays_positive_and_normalised():
    shape, _ = _shape(_fluctuating(), NODES)
    y = np.zeros((4, NODES.size))
    y[0], y[1] = 0.15, -0.1
    records, problems, _ = shape.corrected(y, 1e-6, 2001)
    assert not problems
    mu, w = np.polynomial.legendre.leggauss(64)
    plain = []
    for rec, old, h in zip(records, shape.records, shape.hats):
        assert rec.evaluate(np.linspace(-1, 1, 2001)).min() >= 0
        assert rec.evaluate(mu) @ w == pytest.approx(1.0, abs=1e-12)
        delta = np.polynomial.legendre.legval(mu, np.r_[0.0, (y @ h) * (2 * np.arange(1, 5) + 1) / 2])
        plain.append((old.evaluate(mu) + delta).min())
    assert min(plain) < -0.02


def test_a_series_that_dips_below_zero_switches_to_tables_from_there_up():
    from types import SimpleNamespace as NS

    from kika.nuclear_data.model.distributions import AngularTwoBody
    from kika.nuclear_data.model.functions import Legendre, Regions2d, XYs1d

    shape, leaf = _shape(_fluctuating(), NODES, max_order=12)
    y = np.zeros((12, NODES.size))
    y[0], y[11] = -0.53, 0.01
    records, problems, _ = shape.corrected(y, 1e-4, 2001)
    assert not problems and shape.switch is not None
    start, tables = shape.switch
    assert sorted(tables) == list(range(start, len(records)))
    check = np.linspace(-1, 1, 2001)
    assert all(records[r].evaluate(check).min() >= 0 for r in range(start))
    mu, w = np.polynomial.legendre.leggauss(200)
    f0, phi, _, _ = shape._factor(y, mu)
    exact = f0 * phi / ((f0 * phi) @ w)[:, None]
    for k, r in enumerate(shape.active):
        if r >= start:
            t = tables[int(r)]
            assert t.ys.min() > 0
            assert abs(np.trapezoid(t.ys, t.xs) - 1.0) < 1e-12
            assert np.abs(t.evaluate(mu) - exact[k]).max() < 1e-3 * exact[k].max()
    form = AngularTwoBody(leaf)
    product = NS(distribution={"eval": form}, provenance=None)
    suite = NS(reactions={2: NS(outputChannel=NS(products=NS(byPid=lambda pid: [product])))})
    shape.write(suite, records)
    low, high = form.angular.function2ds
    assert isinstance(form.angular, Regions2d)
    assert all(isinstance(f, Legendre) for f in low.function1ds)
    assert all(isinstance(f, XYs1d) for f in high.function1ds)
    assert low.function1ds[-1].outerDomainValue == high.function1ds[0].outerDomainValue


def test_the_derivative_holds_on_the_exponential_side_too():
    shape, _ = _shape(_fluctuating(), NODES)
    y = np.zeros((4, NODES.size))
    y[0], y[1] = -0.45, -0.15
    mu = np.linspace(-0.95, 0.95, 9)
    gl, w = np.polynomial.legendre.leggauss(200)

    def f(y):
        num, den = shape._factor(y, mu), shape._factor(y, gl)
        return num[0] * num[1] / ((den[0] * den[1]) @ w)[:, None]

    _, slope = shape._factor(y, mu)[1:3]
    assert slope.min() < 0.9
    d = shape.derivative(y, mu)[shape.active]
    for l, j in ((0, 2), (1, 3), (3, 0)):
        step = np.zeros_like(y)
        step[l, j] = 1e-5
        fd = (f(y + step) - f(y - step)) / 2e-5
        assert np.allclose(d[:, :, l] * shape.hats[shape.active, j, None], fd, atol=1e-6)


def test_the_reference_is_the_average_over_each_hat():
    shape, _ = _shape([(e, np.array([1e-7 * (e - 1.5e6)])) for e in np.linspace(0.8e6, 2.2e6, 29)],
                      NODES, max_order=1)
    assert np.allclose(shape.weights.sum(axis=1), 1.0)
    assert np.allclose(shape.reference_coefficients(1)[:, 0], 1e-7 * (NODES - 1.5e6), atol=1e-5)


@pytest.mark.tape
@pytest.mark.njoy
@pytest.mark.parametrize("tape, lo, hi", [("jeff40/n_82-Pb-208g.jeff", 0.007, 0.02),
                                          ("endfb81/n-082_Pb_208.endf", 0.02, 0.035)])
def test_pb208_prior_resolves_the_elastic_sum(tape, lo, hi, tmp_path):
    """MF33 states Pb-208's elastic between 1.5 and 7 MeV only as MT1 minus the partials."""
    import os

    from kika.endf import read_endf
    from kika.endf.model_adapter import decodeCovarianceSuite
    from kika.endf.model_adapter.pendf import readReconstructed

    root = Path(os.environ.get("KIKA_NUCLEAR_DATA", "")) / "endf"
    path = root / tape
    if not path.is_file() or not os.environ.get("NJOY_EXECUTABLE"):
        pytest.skip(f"{path} or NJOY_EXECUTABLE not found")
    s, _ = readReconstructed(path, njoy=os.environ["NJOY_EXECUTABLE"], tolerance=1e-4,
                             cache_dir=tmp_path)
    p = ea.elastic_prior(decodeCovarianceSuite(read_endf(str(path)))[0], s)
    assert any("sum" in n for n in p.notes)
    g = np.searchsorted(p.sigma_edges, 2.05e6) - 1
    assert lo < np.sqrt(p.sigma_relative[g, g]) < hi
    if tape.startswith("jeff40"):
        # the 7 MeV edge of JEFF-4.0's sum: the stated MT2-MTi blocks correlate across it
        a, b = (np.searchsorted(p.sigma_edges, e) - 1 for e in (6.5e6, 7.2e6))
        rel = p.sigma_relative
        assert rel[a, b] / np.sqrt(rel[a, a] * rel[b, b]) == pytest.approx(0.594, abs=0.01)


def test_the_adjusted_tape_carries_the_posterior(suite, tmp_path):
    from kika.endf import read_endf
    from kika.endf.model_adapter import decodeCovarianceSuite, decodeReactionSuite
    from kika.sampling import model_blocks as mb

    new, rep = _small_adjustment(suite)
    sig_edges = np.linspace(2.0e6, 3.0e6, 6)
    leg_edges = np.linspace(2.5e6, 3.0e6, 3)
    out = eat.write_adjusted_tape(rep, suite, FE56, FE56, tmp_path / "post.endf", prior=_prior(),
                                 sigma_edges=sig_edges, legendre_edges=leg_edges)
    s, _ = decodeReactionSuite(read_endf(str(out)))
    x, y, _ = s.reactions[2].crossSection["eval"].toEndfRegions()
    q = np.linspace(2.05e6, 2.95e6, 19)
    assert np.allclose(np.interp(q, x, y), ElasticView.from_suite(new).sigma(q), rtol=1e-6)
    cov, _ = decodeCovarianceSuite(read_endf(str(out)))
    idx = mb.cross_section_covariance_index(cov, mt=[2], relative=True)
    (key, m), = mb.cross_section_covariance_blocks(cov, mt=[2], relative=True)
    edges = np.asarray(next(iter(idx[key]["grids"].values())))
    lo, hi = SIGMA_NODES[[0, -1]]
    inside = (edges[:-1] >= lo) & (edges[1:] <= hi)
    gc = rep.group_covariances(suite, edges[np.flatnonzero(inside)[0]:np.flatnonzero(inside)[-1] + 2],
                               leg_edges)
    assert np.allclose(m[np.ix_(inside, inside)], gc["sigma_relative"], rtol=1e-5, atol=1e-12)
    # outside, the one-spacing tails included: the evaluation's own; nothing between
    out_g = np.flatnonzero(~inside & (edges[:-1] >= 1.0e6) & (edges[1:] <= 4.0e6))
    assert out_g.size and np.allclose(np.diag(m)[out_g], 0.05 ** 2, rtol=1e-5)
    assert not np.any(m[np.ix_(inside, ~inside)])
    # MT1 moves with MT2, and MF4 is the posterior angular distribution
    t0, _ = decodeReactionSuite(read_endf(str(FE56)))
    tot0 = next(r for r in t0.sums if r.ENDF_MT == 1).crossSection["eval"].toEndfRegions()
    tot1 = next(r for r in s.sums if r.ENDF_MT == 1).crossSection["eval"].toEndfRegions()
    v0, v1 = ElasticView.from_suite(suite), ElasticView.from_suite(new)
    shift = np.interp(q, tot1[0], tot1[1]) - np.interp(q, tot0[0], tot0[1])
    assert np.allclose(shift, v1.sigma(q) - v0.sigma(q), rtol=1e-5, atol=1e-6)
    assert s.resonances is not None and s.provenance.headerFields["lrp"] == 2
    vt = ElasticView.from_suite(s, cross_section_label="eval")
    assert np.allclose(ea.legendre_coefficients(vt, q, MAX_ORDER),
                       ea.legendre_coefficients(v1, q, MAX_ORDER), atol=1e-5)




def test_the_adjusted_tape_mf34_keeps_the_orders_it_did_not_correct(suite, tmp_path):
    from kika.endf import read_endf
    from kika.endf.model_adapter import decodeCovarianceSuite
    from kika.sampling import model_blocks as mb

    _, rep = _small_adjustment(suite)
    p = _prior()
    p.legendre_orders = list(range(1, 7))
    p.legendre_edges = np.array([1.0e6, 2.75e6, 4.0e6])
    # every order and group correlated (0.5), so a lost cross term shows
    p.legendre_relative = 0.1 ** 2 * (0.5 + 0.5 * np.eye(12))
    leg_edges = np.linspace(2.5e6, 3.0e6, 3)
    out = eat.write_adjusted_tape(rep, suite, FE56, FE56, tmp_path / "post.endf", prior=p,
                                 sigma_edges=np.linspace(2.0e6, 3.0e6, 6),
                                 legendre_edges=leg_edges)
    cov, _ = decodeCovarianceSuite(read_endf(str(out)))
    info = mb.legendre_covariance_index(cov, mt=[2], orders=range(1, 7), relative=True)
    (key, m), = mb.legendre_covariance_blocks(cov, mt=[2], orders=range(1, 7), relative=True)
    edges = np.asarray(next(iter(info[key]["grids"].values())))
    ng = edges.size - 1
    d = np.diag(m).reshape(6, ng)                      # order-major
    lo, hi = LEG_NODES[[0, -1]]
    inside = (edges[:-1] >= lo) & (edges[1:] <= hi)
    covered = (edges[:-1] >= 1.0e6) & (edges[1:] <= 4.0e6)
    outside = ~inside & covered
    assert np.allclose(d[:, outside], 0.01, rtol=1e-5)            # the evaluation's, every order
    # the evaluation's lifted onto the merged groups
    g = np.searchsorted(p.legendre_edges, 0.5 * (edges[:-1] + edges[1:])) - 1
    lifted = p.legendre_relative.reshape(6, 2, 6, 2)[:, g][:, :, :, g]
    m4 = m.reshape(6, ng, 6, ng)
    kept = np.zeros((6, ng), bool)
    kept[:, outside] = True
    kept[MAX_ORDER:, covered] = True                              # orders not corrected
    assert np.allclose(m4[kept][:, kept], lifted[kept][:, kept], rtol=1e-5)
    fixed = np.zeros((6, ng), bool)
    fixed[:MAX_ORDER, inside] = True
    assert not np.any(m4[fixed][:, ~fixed])                       # nothing between the two
    gc = rep.group_covariances(suite, np.linspace(2.0e6, 3.0e6, 6),
                               edges[np.flatnonzero(inside)[0]:np.flatnonzero(inside)[-1] + 2])
    post = np.diag(gc["legendre_relative"]).reshape(int(inside.sum()), MAX_ORDER).T
    assert np.allclose(d[:MAX_ORDER, inside], post, rtol=1e-4, atol=1e-12)


def test_the_extended_low_node_stays_positive():
    ext = ea._extended(np.array([0.5e6, 1.2e6, 2.0e6]))
    assert ext[0] == pytest.approx(0.25e6)
    assert np.allclose(ea._hats(np.array([0.5e6, 1.2e6, 2.0e6]), np.array([0.25e6, 0.2e6])), 0)
    with pytest.raises(ValueError):
        ea._extended(np.array([0.0, 1.0e5]))


def test_the_merged_grid_has_no_edges_endf_would_write_as_one():
    e = eat._merged_edges([1.0e6, 2.6e6, 4.0e6], [2.2e6, 2.6e6 * (1 + 1e-10), 2.0e6 * (1 + 1e-7),
                                                  2.8e6], 2.0e6, 3.0e6)
    assert np.array_equal(e, [1.0e6, 2.0e6, 2.2e6, 2.6e6, 2.8e6, 3.0e6, 4.0e6])


def test_the_angular_defect_keeps_f_normalised_and_is_its_projection():
    """Draws of the defect in f integrate to zero and project to the stated covariance."""
    a0 = np.array([[0.3, 0.1, 0.02], [0.35, 0.12, 0.03]])
    nodes = np.array([2.0e6, 2.5e6])
    d = ea.ModelDefect(legendre_amplitude=0.3, legendre_length=4e5, legendre_mu_length=0.2)
    c = ea._legendre_defect(a0, nodes, d)
    mu, w = np.polynomial.legendre.leggauss(64)
    lv = np.polynomial.legendre.legvander(mu, 3)
    f0 = 0.5 + (a0 * (2 * np.arange(1, 4) + 1) / 2.0) @ lv[:, 1:].T
    k = np.kron(ea._sq_exp(nodes, d.legendre_length), ea._sq_exp(mu, d.legendre_mu_length))
    eps = np.random.default_rng(9).multivariate_normal(np.zeros(k.shape[0]), 0.09 * k, 20000,
                                                       method="eigh").reshape(-1, 2, mu.size)
    df = f0[None] * (eps - np.einsum("m,jm,njm->nj", w, f0, eps)[:, :, None])
    assert np.max(np.abs(np.einsum("m,njm->nj", w, df))) < 1e-12
    da = np.einsum("m,njm,ml->nlj", w, df, lv[:, 1:]).reshape(-1, 6)
    assert np.allclose(np.cov(da.T), c, rtol=0.05, atol=0.03 * np.max(np.abs(c)))


def test_the_floor_defect_is_scaled_to_the_minimum_of_f_on_the_low_orders_only():
    a0 = np.array([[0.3, 0.1, 0.02, 0.01, 0.005], [0.35, 0.12, 0.03, 0.01, 0.004],
                   [0.6, 0.5, 0.45, 0.4, 0.38]])
    nodes = np.array([2.0e6, 2.5e6, 3.0e6])
    d = ea.ModelDefect(legendre_floor=0.3, legendre_length=4e5)
    c = ea._floor_defect(a0, nodes, d)
    j, lmax = a0.shape
    mu = np.linspace(-1, 1, 801)
    f0 = 0.5 + (a0 * (2 * np.arange(1, lmax + 1) + 1) / 2.0) @ np.polynomial.legendre.legvander(mu, lmax)[:, 1:].T
    s = 0.3 * np.clip(f0.min(1), 0, None) / np.sqrt(1.5 + 2.5 + 3.5 + 4.5)
    assert f0.min(1)[2] < 0 and s[2] == 0
    block = ea._sq_exp(nodes, 4e5) * np.outer(s, s)
    for l in range(lmax):
        for m in range(lmax):
            want = block if l == m < 4 else 0.0
            assert np.allclose(c[l * j:(l + 1) * j, m * j:(m + 1) * j], want, rtol=1e-12, atol=0)
    assert not ea._floor_defect(a0, nodes, ea.ModelDefect(legendre_floor=0.0)).any()
    with pytest.raises(ValueError):
        ea._floor_defect(a0, nodes, ea.ModelDefect(legendre_floor=-0.1))


@pytest.mark.parametrize("lmax", [5, 2])
def test_the_floor_defect_integrates_to_kappa_times_the_minimum_of_f(lmax):
    """∫ Var δf dμ = Σ_l (2l+1)/2 · Var a_l, against a minimum found by a fine search."""
    from scipy.optimize import minimize_scalar

    a0 = np.array([[0.3, 0.1, 0.02, 0.01, 0.005], [0.35, 0.12, 0.03, 0.01, 0.004]])[:, :lmax]
    c = ea._floor_defect(a0, np.array([2.0e6, 2.5e6]), ea.ModelDefect(legendre_floor=0.4))
    for jj, row in enumerate(a0):
        f = np.polynomial.legendre.Legendre(np.r_[0.5, row * (2 * np.arange(1, lmax + 1) + 1) / 2])
        m = min(minimize_scalar(f, bounds=b, method="bounded", options={"xatol": 1e-10}).fun
                for b in [(-1, 0), (0, 1)])
        m = min(m, f(-1.0), f(1.0))
        var = sum((2 * l + 1) / 2 * c[(l - 1) * 2 + jj, (l - 1) * 2 + jj] for l in range(1, lmax + 1))
        assert np.isclose(var, (0.4 * m) ** 2, rtol=1e-4)


def test_refitting_the_defect_keeps_the_stated_angular_parameters():
    d = ea.ModelDefect(0.01, 0.03, 0.2, 4e5, 0.1, legendre_floor=0.7)
    e = d.with_log(d.as_log() + np.array([0.5, -0.5, 0, 0, 0]))
    assert e.legendre_floor == 0.7 and np.isclose(e.sigma_amplitude, 0.01 * np.exp(0.5))
    rng = np.random.default_rng(3)
    gsig = rng.standard_normal((6, 3))
    bounds = np.log(np.array([[1e-5, 0.5], [1e-3, 2.0], [1e-4, 5.0], [1.0, 2e7], [1e-3, 10.0]]))
    fitted, _, _ = ea._fit_defect(rng.standard_normal(6), np.eye(6), gsig, np.array([1e6, 2e6, 3e6]),
                                  d, bounds)
    assert fitted.legendre_floor == 0.7 and np.isclose(fitted.legendre_mu_length, d.legendre_mu_length)
