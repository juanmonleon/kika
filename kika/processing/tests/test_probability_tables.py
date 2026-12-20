"""kika's own URR probability tables: the C kernel against the
exact NumPy reference, and PURR's conventions."""
import numpy as np
import pytest

from kika.processing.resonances.probability_tables import (NAVOID, NERMAX, REACH_WIDTHS, RING_LEVELS,
                                                           _accumulate, _coefficients, _eigenvalues, _farField,
                                                           _goeMatrix, _goeSpacings,
                                                           _interference, _ladderSpan, _nativeKernel, _nearLorentzians,
                                                           _periodicImages, _psiChi, _rings, _widths,
                                                           bandBounds, competitionFlags)


def test_competition_flags_follow_purr():
    assert competitionFlags([]) == (-1, -1)
    assert competitionFlags([51]) == (51, -1)
    assert competitionFlags([51, 52]) == (4, -1)
    assert competitionFlags([51, 16, 17]) == (51, 0)
    assert competitionFlags([2, 4, 18, 102]) == (-1, -1)


def test_a_reaction_tabulated_with_leading_zeros_starts_at_its_threshold():
    # ENDF/B-VIII.1 Pu-240 MT20: zeros from 1e-5 eV to 4 MeV. PURR reads the
    # PENDF, which starts it one point before its first nonzero value, so it
    # does not compete in a URR that ends at 40 keV (NJOY: IOA = -1).
    from kika.nuclear_data.model import XYs1d
    from kika.processing.resonances.probability_tables import _threshold

    assert _threshold(XYs1d(xs=[1e-5, 4e6, 5e6, 2e7], ys=[0.0, 0.0, 0.1, 0.2])) == 4e6
    assert _threshold(XYs1d(xs=[4.3e4, 4.4e4], ys=[0.0, 0.017])) == 4.3e4
    assert _threshold(XYs1d(xs=[1e-5, 2e7], ys=[0.0, 0.0])) == np.inf


def test_band_bounds_are_increasing_and_open_at_the_top():
    rng = np.random.default_rng(3)
    bounds = bandBounds(rng.lognormal(size=10000), 20)
    assert len(bounds) == 20 and bounds[-1] == np.inf
    assert np.all(np.diff(bounds[:-1]) > 0)


def test_widths_carry_the_whole_porter_thomas_spread():
    # PURR's 20 slice means keep <x> but lose 5.6 % of <x^2> for one degree of
    # freedom (2.83 for 3); the exact chi-square has <x^2> = 1 + 2/nu, and
    # its tail beyond PURR's largest value, 5.58, is not empty.
    rng = np.random.default_rng(11)
    for nu in (1, 2, 3, 4, 1.7):
        seq = dict(D=1.0, means=np.array([2.0, 0.0, 0.0, 0.0]), degrees=np.array([nu, 0, 0, 0]))
        x = _widths(rng, seq, 800000)[0] / 2.0
        assert x.mean() == pytest.approx(1.0, rel=0.01)
        assert np.mean(x * x) == pytest.approx(1.0 + 2.0 / nu, rel=0.02)
    assert np.mean(x > 5.58) > 0


def test_spacings_have_the_goe_statistics():
    # GOE: variance 0.286 and neighbour correlation -0.27; Wigner's surmise, 0.273 and 0.
    rng = np.random.default_rng(5)
    s = _goeSpacings([_goeMatrix(rng) for _ in range(1600)], _nativeKernel()).ravel()
    assert s.mean() == pytest.approx(1.0, abs=1e-12)
    assert s.var() == pytest.approx(0.2856, abs=0.003)
    assert np.corrcoef(s[:-1], s[1:])[0, 1] == pytest.approx(-0.27, abs=0.01)


def test_native_eigenvalues_match_lapack_and_do_not_depend_on_the_batch():
    native = _nativeKernel()
    if native is None or not hasattr(native, "urr_eigenvalues"):
        pytest.skip("native URR eigenvalues not built")
    rng = np.random.default_rng(8)
    diagonals, squared = (np.array(v) for v in zip(*(_goeMatrix(rng) for _ in range(15))))
    values = _eigenvalues(diagonals, squared, native)
    assert np.abs(values - _eigenvalues(diagonals, squared)).max() < 1e-12
    alone = [_eigenvalues(diagonals[i:i + 1], squared[i:i + 1], native)[0] for i in range(15)]
    assert values.tobytes() == np.array(alone).tobytes()


def test_native_eigenvalues_of_matrices_that_split_repeat_or_vanish():
    native = _nativeKernel()
    if native is None or not hasattr(native, "urr_eigenvalues"):
        pytest.skip("native URR eigenvalues not built")
    hostile = [([3.0], []), ([1.0, 1.0], [0.0]), ([0.0] * 5, [1.0] * 4), ([1.0, 1, 1, 2, 2, 2], [0.0, 1e-40, 1, 0, 1e-300]),
               ([1e-8, 1e-4, 1.0, 1e4, 1e8, 1e12], [1e-12, 1e-4, 1e4, 1e12, 1e20])]
    for diagonal, squared in hostile:
        d, e = np.array(diagonal), np.array(squared)
        exact = np.linalg.eigvalsh(np.diag(d) + np.diag(np.sqrt(e), 1) + np.diag(np.sqrt(e), -1))
        for rows in (1, 4, 8):
            got = _eigenvalues(np.tile(d, (rows, 1)), np.tile(e, (rows, 1)), native)
            assert np.abs(got - exact).max() <= 1e-13 * max(1.0, np.abs(exact).max())


@pytest.mark.parametrize("width", [0.1, 1.0])
def test_the_goe_block_does_not_move_the_self_shielding(monkeypatch, width):
    # One s-wave sequence at 0 K, spacing 1: f at 3 b of rings of four blocks against rings of one block.
    from kika.processing.resonances import probability_tables as pt

    seq = dict(D=1.0, means=np.array([width, 0.1, 0.0, 0.0]), degrees=np.array([1.0, 0, 0, 0]),
               k2=0.01 * np.pi, g=1.0, phi=0.6)
    potential, native, rings = 4 * np.sin(0.6) ** 2, _nativeKernel(), 250

    def ringSums(block, k):
        monkeypatch.setattr(pt, "GOE_BLOCK", block)
        rng = np.random.default_rng([1, k])
        (start, period, er, (gn, gg, gf, _)), = _rings(np.random.default_rng([1, k, block]), rng, seq, 0.0, RING_LEVELS)
        gt = gn + gg
        es = np.sort(rng.uniform(start, start + period, 4096))
        *c, constant = _coefficients(seq, er, gn, gg, gf, gt, period, native)
        el, ca, _ = _farField(es, er, gt, c, period, native)
        total = potential + constant + el + ca
        w = 1.0 / (total + 3.0)
        return np.array([total.sum(), (total * w).sum(), w.sum()]) / len(es)

    def f(sums):
        t, tw, w = sums.T
        return tw / w / t

    sums = {block: np.array([ringSums(block, k) for k in range(rings)]) for block in (128, RING_LEVELS)}
    whole = {block: s.sum(0) for block, s in sums.items()}
    ratio = f(whole[128]) / f(whole[RING_LEVELS]) - 1
    left = f(whole[128] - sums[128]) / f(whole[RING_LEVELS] - sums[RING_LEVELS]) - 1
    sigma = np.sqrt((rings - 1) / rings * ((left - left.mean()) ** 2).sum())
    assert sigma < 2e-3
    assert abs(ratio) < 1e-3 + 3 * sigma


def test_a_sequence_is_drawn_as_whole_rings_over_the_span():
    seq = dict(D=2.0, means=np.array([0.01, 0.03, 0.0, 0.0]), degrees=np.array([1.0, 0, 0, 0]))
    rings = _rings(np.random.default_rng(1), np.random.default_rng(2), seq, 10.0, 2010.0)
    period = RING_LEVELS * 2.0
    assert [r[0] for r in rings] == pytest.approx(10.0 + period * np.arange(np.ceil(2000.0 / period)))
    for start, p, er, widths in rings:
        assert p == period and len(er) == RING_LEVELS and all(len(w) == RING_LEVELS for w in widths)
        assert start <= er[0] and er[-1] < start + period and np.all(np.diff(er) > 0)


def test_the_span_is_purrs_ladder_less_its_margins():
    # Six sequences of D = 1 eV: PURR's margin is 300/6 = 50 eV at each end.
    seqs = [dict(D=1.0, means=np.array([0.001, 0.04, 0.3, 0.0]))] * 6
    assert _ladderSpan(seqs) == (10.0, 10.0 + 0.9 * NERMAX - 2 * NAVOID / 6)


def test_a_ring_adds_every_image_of_its_levels_within_reach():
    rng = np.random.default_rng(4)
    period, width = 50.0, 0.2
    reach = 2 * REACH_WIDTHS * width
    er = np.sort(rng.uniform(0.0, period, 40))
    gt = np.full(40, width)
    cel, sel, ccap, cfis = rng.normal(size=(4, 40))
    es = np.sort(rng.uniform(0.0, period, 300))
    got = np.zeros((3, len(es)))
    _accumulate(None, es, *_periodicImages(period, reach, er, gt, cel, sel, ccap, cfis), 0.0, *got)
    x = 2.0 * (es[:, None, None] - er[None, :, None] - period * np.arange(-4, 5)[None, None, :]) / width
    near = np.abs(x) * width / 2 <= reach
    psi, chi = np.where(near, 1 / (1 + x * x), 0), np.where(near, x / (1 + x * x), 0)
    assert got[0] == pytest.approx((cel[:, None] * psi + sel[:, None] * chi).sum((1, 2)), rel=1e-12)
    assert got[1] == pytest.approx((ccap[:, None] * psi).sum((1, 2)), rel=1e-12)


def test_the_ring_interference_is_the_cot_sum_also_for_close_levels():
    rng = np.random.default_rng(6)
    period = 40.0
    er = np.sort(rng.uniform(0.0, period, 30))
    er[7] = er[6] + 1e-7
    gn, gt = rng.uniform(0.001, 0.3, 30), rng.uniform(0.3, 0.6, 30)
    z = er[None, :] - er[:, None] + 0.5j * (gt[:, None] + gt[None, :])
    terms = gn[None, :] * (np.pi / period) * np.cos(np.pi * z / period) / np.sin(np.pi * z / period)
    np.fill_diagonal(terms, 0.0)
    assert _interference(er, gn, gt, period) == pytest.approx(terms.sum(1), rel=1e-12, abs=1e-12)
    native = _nativeKernel()
    if native is None or not hasattr(native, "urr_interference"):
        pytest.skip("native URR interference not built")
    assert _interference(er, gn, gt, period, native) == pytest.approx(terms.sum(1), rel=1e-12, abs=1e-12)
    ring = np.sort(rng.uniform(0.0, 512.0, 512))
    widths = rng.chisquare(1, 512)
    assert _interference(ring, widths, widths + 0.05, 512.0, native) == pytest.approx(
        _interference(ring, widths, widths + 0.05, 512.0), rel=1e-12, abs=1e-12)


def test_the_multilevel_elastic_of_a_ring_is_its_periodic_amplitude_squared():
    # At 0 K the psi/chi form summed over every image (the cot) is exactly
    # C g |1 - exp(-2i phi) (1 + A)|^2 with A the ring's periodic amplitude.
    rng = np.random.default_rng(8)
    period, n = 64.0, 64
    seq = dict(k2=0.02, g=0.75, phi=0.6)
    er = np.sort(rng.uniform(0.0, period, n))
    gn = 0.6 * rng.chisquare(1, n)
    gg = np.full(n, 0.3)
    gt = gn + gg
    cel, sel, ccap, cfis, constant = _coefficients(seq, er, gn, gg, np.zeros(n), gt, period)
    cg = np.pi * 0.01 / seq["k2"] * seq["g"]
    es = rng.uniform(0.0, period, 2000)
    shape = 0.5j * gt[None, :] * (np.pi / period) / np.tan(np.pi * (es[:, None] - er[None, :] + 0.5j * gt[None, :]) / period)
    elastic = 4 * cg * np.sin(seq["phi"]) ** 2 + constant + (shape.real @ cel + shape.imag @ sel)
    amplitude = (1j * gn[None, :] * (np.pi / period)
                 / np.tan(np.pi * (er[None, :] - es[:, None] - 0.5j * gt[None, :]) / period)).sum(1)
    exact = cg * np.abs(1 - np.exp(-2j * seq["phi"]) * (1 + amplitude)) ** 2
    assert elastic == pytest.approx(exact, rel=1e-11, abs=1e-11 * exact.max())
    assert shape.real @ ccap == pytest.approx(4 * cg * (shape.real * (gn * gg / gt ** 2)[None, :]).sum(1), rel=1e-12)



@pytest.mark.parametrize("uniform", [10, 200, 1400])
def test_the_far_field_is_the_cot_sum_of_every_level_and_image(uniform):
    rng = np.random.default_rng(9)
    period, n = 512.0, 512
    er = np.sort(rng.uniform(1000.0, 1000.0 + period, n))
    gt = rng.uniform(0.002, 0.2, n)
    coefficients = [rng.normal(size=n) for _ in range(4)]
    near = er[::8] + gt[::8] * rng.normal(scale=0.3, size=n // 8)
    es = np.sort(np.concatenate([near, rng.uniform(1000.0, 1000.0 + period, uniform)]))
    shape = 0.5j * gt[None, :] * (np.pi / period) / np.tan(np.pi * (es[:, None] - er[None, :] + 0.5j * gt[None, :]) / period)
    cel, sel, ccap, cfis = coefficients
    exact = np.array([shape.real @ cel + shape.imag @ sel, shape.real @ ccap, shape.real @ cfis])
    scale = np.abs(exact).max(axis=1, keepdims=True)
    assert np.abs(_farField(es, er, gt, coefficients, period) - exact).max() < 1e-12 * scale.min()
    native = _nativeKernel()
    if native is None or not hasattr(native, "urr_far_field"):
        pytest.skip("native URR far field not built")
    assert np.abs(_farField(es, er, gt, coefficients, period, native) - exact).max() < 1e-12 * scale.min()
    images = _periodicImages(period, 40.0, er, gt, *coefficients)
    for delta in (0.0, 0.05):
        sums = [[np.zeros(len(es)) for _ in range(3)] for _ in range(2)]
        _nearLorentzians(None, es, *images, delta, *sums[0])
        _nearLorentzians(native, es, *images, delta, *sums[1])
        assert np.allclose(sums[0], sums[1], rtol=1e-13, atol=1e-13 * np.abs(sums[0]).max())


def test_a_sample_between_interfering_levels_is_recomputed_with_heated_tails():
    """Between levels the elastic nearly vanishes: with some levels heated and the rest cold it comes out
    below zero (JENDL-5 Ce-144 at 100 eV); recomputed, it is the heated square of the ring's amplitude."""
    from scipy.optimize import minimize_scalar
    from kika.processing.resonances.probability_tables import _sampleAgain

    rng = np.random.default_rng(13)
    period, n, delta = 450.0 * 128, 128, 0.2663
    seq = dict(k2=4.76e-6, g=1.0, phi=0.0087)
    er = np.sort(rng.uniform(0.0, period, n))
    gn = 0.5 * rng.chisquare(1, n)
    gg = np.full(n, 0.02)
    gt = gn + gg
    *coefficients, constant = _coefficients(seq, er, gn, gg, np.zeros(n), gt, period)
    images = _periodicImages(period, 2 * REACH_WIDTHS * gt.max(), er, gt, *coefficients)
    cg = np.pi * 0.01 / seq["k2"] * seq["g"]
    potential = 4 * cg * np.sin(seq["phi"]) ** 2
    nodes, weights = np.polynomial.hermite.hermgauss(40)

    def cold(e):
        z = np.pi * (er[None, :] - np.atleast_1d(e)[:, None] - 0.5j * gt[None, :]) / period
        amplitude = (1j * gn[None, :] * (np.pi / period) / np.tan(z)).sum(1)
        return cg * np.abs(1 - np.exp(-2j * seq["phi"]) * (1 + amplitude)) ** 2

    wide = np.flatnonzero(np.diff(er) > 250 * delta)
    es = np.array([minimize_scalar(lambda e: cold(e)[0], bounds=(er[i] + 80 * delta, er[i + 1] - 80 * delta),
                                   method="bounded", options=dict(xatol=1e-6)).x for i in wide])
    mixed = np.zeros((3, len(es)))
    _accumulate(None, es, *images, delta, *mixed)
    _nearLorentzians(None, es, *images, delta, *mixed)
    mixed[0] += potential + constant + _farField(es, er, gt, coefficients, period)[0]
    low = np.argsort(mixed[0])[:20]
    exact = np.array([weights @ cold(es[j] + delta * nodes) / np.sqrt(np.pi) for j in low])
    ring = (er, gt, coefficients, period, constant, images)
    values, errors = zip(*(_sampleAgain(es[j], [ring], delta) for j in low))
    again, bound = potential + np.array(values)[:, 0], np.array(errors)[:, 0]
    assert np.any(mixed[0, low] < 0) and np.all(exact > 0)
    assert np.abs(again - exact).max() < 1e-4 * np.abs(mixed[0, low] - exact).max()
    assert np.all(again > 0)
    assert np.all(np.abs(mixed[0, low] - exact) < bound)
    assert np.any(np.abs(mixed[0, low] - exact) > 0.1 * bound)


def test_the_competition_opens_at_the_lowest_competing_threshold():
    from types import SimpleNamespace as NS
    from kika.nuclear_data.model import XYs1d
    from kika.processing.resonances.probability_tables import competitionThreshold

    def reaction(mt, x, y):
        return NS(ENDF_MT=mt, crossSection=NS(forms={"eval": XYs1d(xs=x, ys=y)}))
    suite = NS(reactions=[reaction(2, [1e-5, 2e7], [10.0, 10.0]), reaction(102, [1e-5, 2e7], [1.0, 1.0]),
                          reaction(51, [1e-5, 22746.2, 3e4], [0.0, 0.0, 0.5]),
                          reaction(52, [48109.2, 6e4], [0.0, 0.2])],
               sums=[reaction(4, [22746.2, 3e4], [0.0, 0.5])], fissionComponents=[])
    assert competitionThreshold(suite) == 22746.2
    assert competitionThreshold(NS(reactions=suite.reactions[:2], sums=[], fissionComponents=[])) == np.inf
    background = NS(resolvedRegion=XYs1d(xs=[1e-5, 1e4], ys=[0.0, 0.0]), fastRegion=None,
                    unresolvedRegion=XYs1d(xs=[1e4, 22746.2, 3e4], ys=[0.0, 0.0, 0.5]))
    withBackground = NS(ENDF_MT=51, crossSection=NS(forms={"eval": NS(background=background)}))
    assert competitionThreshold(NS(reactions=[withBackground], sums=[], fissionComponents=[])) == 22746.2


def test_native_ladder_matches_the_exact_reference():
    native = _nativeKernel()
    if native is None:
        pytest.skip("native kernels not built")
    rng = np.random.default_rng(7)
    es = np.sort(rng.uniform(0, 200, 4000))
    er = np.sort(rng.uniform(0, 200, 300))
    gt = rng.uniform(0.02, 0.2, 300)
    gn, gg, gf = gt * 0.2, gt * 0.5, gt * 0.3
    s0 = rng.uniform(100, 1000, 300)
    for delta in (0.0, 0.05, 1.0):
        out = [np.zeros_like(es) for _ in range(3)]
        coefficients = (s0 * (0.9 - (1 - gn / gt)), s0 * 0.1, s0 * gg / gt, s0 * gf / gt)
        native.urr_ladder(len(es), len(er), delta, 1e9, 1e9, es, er, gt, *coefficients, *out)
        x = 2 * (es[:, None] - er[None, :]) / gt[None, :]
        if delta:
            psi, chi = _psiChi(x, np.broadcast_to((gt / delta)[None, :], x.shape))
        else:
            psi, chi = 1 / (1 + x * x), x / (1 + x * x)
        ratio = gn / gt
        el = np.sum(s0 * ((0.9 - (1 - ratio)) * psi + 0.1 * chi), axis=1)
        ca = np.sum(s0 * gg / gt * psi, axis=1)
        assert np.max(np.abs(out[1] - ca) / np.max(np.abs(ca))) < 2e-4
        assert np.max(np.abs(out[0] - el) / np.max(np.abs(el))) < 2e-4


def test_sigfig_is_njoys():
    from kika.processing.resonances.probability_tables import sigfig

    assert sigfig(2250.0, 7, +1) == pytest.approx(2250.001, rel=1e-12)
    assert sigfig(25000.0, 7, -1) == pytest.approx(24999.99, rel=1e-12)
    assert sigfig(1.0, 7, 0) == pytest.approx(1.0, rel=1e-12)


def test_unresolved_grid_shades_the_ends_and_fills_wide_gaps():
    from types import SimpleNamespace

    from kika.processing.resonances.probability_tables import unresolvedGrid

    group = SimpleNamespace(levelSpacingEnergies=np.array([2250.0, 3000.0, 10000.0, 25000.0]))
    region = SimpleNamespace(domainMin=2250.0, domainMax=25000.0,
                             tabulatedWidths=SimpleNamespace(spinGroups=[group], energyGrid=None))
    grid = unresolvedGrid(region)
    assert grid[0] == pytest.approx(2250.001) and grid[-1] == pytest.approx(24999.99)
    # 3000 -> 10000 is wider than x1.26: the standard grid fills it.
    assert {3500.0, 4000.0, 5000.0, 6000.0, 7200.0, 8500.0} <= set(grid)
    # 2250.001 -> 3000 is too: 2500 goes in.
    assert 2500.0 in grid
    assert np.all(np.diff(grid) > 0)


def test_ladder_special_functions():
    """The URR kernel's own exp/sin/cos (to the ulp) and Humlicek's W4 (to its 1e-4)."""
    import math
    from scipy.special import wofz
    native = pytest.importorskip("kika.processing.resonances._rm_native")
    for a in np.r_[np.linspace(-60., 60., 2401), [1e-10, 1e-3, 0.785398, 1e3]]:
        e, s, c, _, _ = native.special(float(a), 1.0)
        assert abs(s - math.sin(a)) <= 2.3e-16 and abs(c - math.cos(a)) <= 2.3e-16
        ref = math.exp(-abs(a))
        assert (e == 0.0) if ref == 0.0 else abs(e / ref - 1) <= 4.5e-16
    for x in np.linspace(-20., 20., 161):
        for y in np.r_[np.geomspace(1e-6, 1., 13), [3., 10., 20.]]:
            *_, wr, wi = native.special(float(x), float(y))
            ref = wofz(x + 1j * y)
            assert abs(complex(wr, wi) - ref) <= 1e-4 * abs(ref)


# ----------------------------------------------------------------------
# Statistical error: the ladder is the unit, jackknife over ladders
# ----------------------------------------------------------------------

def _fakePrepared():
    """One s-wave spin group of a U-238-like nucleus at constant average parameters."""
    from types import SimpleNamespace

    class Const:
        def __init__(self, v):
            self.v = v

        def evaluate(self, e):
            return np.full(len(e), self.v)

    from kika.processing.resonances.context import NeutronContext

    group = SimpleNamespace(context=NeutronContext(236.0, 0.0), l=0, spin=0.5,
                            channel_radius=Const(9.4), phase_radius=Const(9.4), reduced_neutron=False,
                            averages=[Const(0.05), Const(0.023), Const(0.0), Const(0.0)],
                            degrees=[1.0, 0.0, 0.0, 0.0], spacing=Const(20.0))
    return SimpleNamespace(groups=[group])


def _job(**opts):
    from kika.processing.resonances.probability_tables import ProbabilityTableOptions

    options = ProbabilityTableOptions(samples=2000, **opts)
    return (_fakePrepared(), 236.0, 20000.0, 0, [293.6], {2: 0.0, 18: 0.0, 102: 0.0}, 0.0, options)


def _withCaptureBackground(capture, **opts):
    job = list(_job(**opts))
    job[5] = {2: 0.0, 18: 0.0, 102: capture}
    return tuple(job)


def test_a_negative_background_is_added_with_its_sign_and_counted():
    from kika.processing.resonances.probability_tables import _tablesAt

    _, plain, sums = _tablesAt(_job(ladders=8, errorTarget=None), keepLadders=True)
    _, stats, shifted = _tablesAt(_withCaptureBackground(-0.02, ladders=8, errorTarget=None), keepLadders=True)
    n = sums["counts"].sum()
    # No floor: the capture of every sample moves by the background, below zero too.
    assert shifted["totals"][..., 3].sum() == pytest.approx(sums["totals"][..., 3].sum() - 0.02 * n, rel=1e-6)
    negative = stats[0]["negativeSamples"]
    assert negative[3] > 0 and negative[0] == negative[1] == negative[2] == 0
    assert plain[0]["negativeSamples"].sum() == 0


def test_a_background_that_makes_a_band_negative_refuses_the_table():
    from kika.processing.resonances.probability_tables import NegativeBackgroundError, _tablesAt

    with pytest.raises(NegativeBackgroundError, match="capture band .* MF3 MT102 background"):
        _tablesAt(_withCaptureBackground(-0.05, ladders=8, errorTarget=None))


def test_a_negative_resonance_part_is_a_fault_of_kika(monkeypatch):
    from kika.processing.resonances import probability_tables as pt

    def below(es, er, gt, coefficients, period, native):
        return np.vstack([np.full(len(es), -1.0e3), np.zeros(len(es)), np.zeros(len(es))])

    monkeypatch.setattr(pt, "_farField", below)
    with pytest.raises(pt.NegativeResonanceError, match="numerical fault of kika"):
        pt._tablesAt(_job(ladders=2, errorTarget=None))


def test_a_sample_further_below_zero_than_cold_tails_explain_is_refused_not_recomputed(monkeypatch):
    from kika.processing.resonances import probability_tables as pt

    sound = pt._farField

    def wrong(es, er, gt, coefficients, period, native=None):
        # Wrong only where the ladder is summed: computed again, the sample would come out positive.
        return sound(es, er, gt, coefficients, period, native) - (1.0e3 if len(es) > 1 else 0.0)

    monkeypatch.setattr(pt, "_farField", wrong)
    with pytest.raises(pt.NegativeResonanceError, match="numerical fault of kika"):
        pt._tablesAt(_job(ladders=2, errorTarget=None))


def test_jackknife_of_a_mean_is_the_clt_error():
    from kika.processing.resonances.probability_tables import _ladderStatistics

    rng = np.random.default_rng(5)
    L, M = 40, 3
    lc = np.full((L, M), 100.0)
    ls = np.zeros((L, 4, M))
    ls[:, 0] = rng.normal(10.0, 1.0, (L, M)) * 100
    ls[:, 1] = ls[:, 0]
    lt = ls.sum(-1)
    st = _ladderStatistics(lc, ls, lt, (1.0,))
    # Equal counts: each band's share p·factor is linear in the ladder sums up
    # to the common normalisation, and the probabilities have no error at all.
    assert np.all(st["probabilitySigma"] < 1e-12)
    assert st["ladders"] == L
    assert np.all(np.isfinite(st["contributionSigma"]))


def test_statistics_match_the_spread_of_independent_replicas():
    """Out of sample: the jackknife σ of each replica against the other replicas."""
    from kika.processing.resonances.probability_tables import _tablesAt, replace

    est, sig = [], []
    for seed in range(12):
        job = list(_job(ladders=16))
        job[-1] = replace(job[-1], seed=100 + seed)
        _, stats = _tablesAt(tuple(job))
        est.append(stats[0]["shielding"][1:2, 0])        # elastic f(1 b)
        sig.append(stats[0]["shieldingSigma"][1:2, 0])
    est, sig = np.array(est)[:, 0], np.array(sig)[:, 0]
    ratio = est.std(ddof=1) / np.sqrt((sig ** 2).mean())
    assert 0.5 < ratio < 1.6


def test_the_default_stops_at_5e3_after_16_ladders_capped_at_4096():
    from kika.processing.resonances.probability_tables import ProbabilityTableOptions

    o = ProbabilityTableOptions()
    assert (o.errorTarget, o.minimumLadders, o.ladders) == (5.0e-3, 16, 4096)


def test_without_a_target_every_ladder_is_drawn():
    from kika.processing.resonances.probability_tables import _tablesAt

    tables, stats = _tablesAt(_job(ladders=12, errorTarget=None))
    assert tables.shape == (1, 6, 20)
    assert stats[0]["ladders"] == 12 and stats[0]["converged"] is None
    assert stats[0]["shielding"].shape == (4, 5) and stats[0]["contributionSigma"].shape == (4, 20)


def test_an_error_target_stops_early_with_the_same_table_as_that_many_ladders():
    from kika.processing.resonances.probability_tables import _tablesAt

    tables, stats = _tablesAt(_job(ladders=40, errorTarget=0.5, checkEvery=4, minimumLadders=4))
    assert stats[0]["ladders"] == 4 and stats[0]["converged"] is True
    # The stream is the same: stopping after n ladders is drawing n ladders.
    fixed, _ = _tablesAt(_job(ladders=4))
    assert np.array_equal(tables, fixed)
    # An unreachable target runs to the cap and says so.
    _, capped = _tablesAt(_job(ladders=8, errorTarget=1e-9, checkEvery=4, minimumLadders=4))
    assert capped[0]["ladders"] == 8 and capped[0]["converged"] is False
    # By default the target is first checked at 16 ladders, never before.
    _, floor = _tablesAt(_job(ladders=100, errorTarget=0.5, checkEvery=4))
    assert floor[0]["ladders"] == 16 and floor[0]["converged"] is True


def test_error_target_must_be_positive():
    from kika.processing.resonances.probability_tables import ProbabilityTableOptions

    with pytest.raises(ValueError):
        ProbabilityTableOptions(errorTarget=0.0)
    with pytest.raises(ValueError):
        ProbabilityTableOptions(checkEvery=1)
    with pytest.raises(ValueError):
        ProbabilityTableOptions(minimumLadders=1)


def test_report_line_names_only_reactions_with_an_average():
    from kika.hdf5.processing import _urrErrorLine
    from kika.nuclear_data.model import ProbabilityTableStatistics
    from kika.processing.resonances.probability_tables import _tablesAt

    _, stats = _tablesAt(_job(ladders=8))
    st = stats[0]
    statistics = ProbabilityTableStatistics(
        ladders=np.array([8]), sigma0=np.array([1.0, 10.0, 100.0, 1000.0, 10000.0]),
        **{k: st[k][None] for k in ("probabilitySigma", "factorSigma", "contributionSigma",
                                    "shielding", "shieldingSigma")})
    worst = statistics.worst()
    assert worst["fission"]["contribution"] == 0.0 and worst["capture"]["contribution"] > 0
    line = _urrErrorLine(293.6, statistics)
    assert "capture f(1 b)" in line and "fission" not in line and "8 ladders" in line


def test_transport_shielding_uses_partial_factors_and_ignores_the_total_row():
    from kika.processing.resonances.probability_tables import _estimates

    counts = np.array([25., 75.])
    means = np.array([[100., 200.], [2., 6.], [0., 0.], [8., 2.]])
    sums = counts * means
    totals = sums.sum(-1)
    smooth = (10., 0., 3., 4.)
    result = _estimates(counts, sums, totals, (1.,), smooth)
    # Partial factors restore [4, 12] b elastic and [48/7, 12/7] b
    # non-fission absorption; add the constant 4 b inelastic competition.
    p = counts / 100.
    elastic = np.array([4., 12.])
    capture = np.array([48./7., 12./7.])
    weight = p / (elastic + capture + 4. + 1.)
    expected = (weight * elastic).sum() / weight.sum() / 10.
    assert result['shielding'][1, 0] == pytest.approx(expected)
    # A corrupt/otherwise-normalised unused total cannot alter transport f.
    sums[0] *= np.array([.01, 100.])
    totals[0] = sums[0].sum()
    changed = _estimates(counts, sums, totals, (1.,), smooth)
    np.testing.assert_array_equal(changed['shielding'], result['shielding'])


def test_transport_diagnostics_do_not_change_fixed_count_tables():
    from kika.processing.resonances.probability_tables import _tablesAt

    job = _job(ladders=8)
    old, old_stats = _tablesAt(job)
    new, new_stats = _tablesAt(job + ([(4., 0., 2., 1.)],))
    np.testing.assert_array_equal(old, new)
    assert not np.array_equal(old_stats[0]['shielding'], new_stats[0]['shielding'])
    assert np.isfinite(new_stats[0]['shieldingSigma']).all()


def test_transport_columns_take_leaves_and_build_the_competing_sum():
    from kika.hdf5.processing import _transportColumns

    one = np.ones(2)
    values = {2: 10. * one, 102: 2. * one, 600: 3. * one, 51: 4. * one, 52: 5. * one, 19: 6. * one}
    np.testing.assert_array_equal(_transportColumns(values, 2, 4), [[10., 6., 5., 9.]] * 2)
    np.testing.assert_array_equal(_transportColumns(values, 2, 0)[:, 3], [0., 0.])
    with pytest.raises(ValueError, match="MT16"):
        _transportColumns(values, 2, 16)
