"""kika.algebra against independent oracles: scipy quadrature and hand values."""
import ast
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from kika import algebra as A
from kika.algebra.laws import interval_laws, pairs_from_laws, validate


# ---------------------------------------------------------------------------
# Laws
# ---------------------------------------------------------------------------

def test_interval_laws_follow_cumulative_nbt():
    # Region 1 = points 1-3 (intervals 0, 1), region 2 = points 3-5.
    assert interval_laws(5, [(3, 5), (5, 2)]).tolist() == [5, 5, 2, 2]
    assert interval_laws(4, []).tolist() == [2, 2, 2]
    assert interval_laws(5, [(3, 4)]).tolist() == [4, 4, 4, 4]  # short NBT holds


def test_pairs_round_trip():
    laws = np.array([5, 5, 2, 2, 1])
    assert interval_laws(6, pairs_from_laws(laws)).tolist() == laws.tolist()


@pytest.mark.parametrize("code", [0, 6, 22])
def test_codes_outside_one_to_five_are_refused(code):
    with pytest.raises(ValueError, match="not 1-5"):
        interval_laws(3, [(3, code)])


@pytest.mark.parametrize("law,y", [(5, [1.0, -1.0]), (4, [-1.0, 2.0]), (5, [0.0, -1.0])])
def test_log_law_on_negative_values_is_refused(law, y):
    with pytest.raises(ValueError, match="ln y"):
        A.evaluate([1.0, 2.0], y, law, 1.5)


def test_log_x_law_on_non_positive_abscissa_is_refused():
    with pytest.raises(ValueError, match="ln x"):
        A.evaluate([0.0, 2.0], [1.0, 2.0], 3, 1.0)


def test_zero_width_interval_has_no_law_to_check():
    # A log-log table that steps down to zero at its last abscissa.
    validate([1.0, 2.0, 3.0, 3.0], [1.0, 2.0, 2.0, 0.0], 5 * np.ones(3, int))


# ---------------------------------------------------------------------------
# Evaluation and limits
# ---------------------------------------------------------------------------

def test_values_and_limits_at_a_step_and_at_the_edges():
    x, y = [1.0, 2.0, 2.0, 4.0], [1.0, 2.0, 5.0, 6.0]
    assert A.evaluate(x, y, 2, [0.5, 1, 1.5, 2, 3, 4, 5]).tolist() == [0, 1, 1.5, 5, 5.5, 6, 0]
    assert A.left_limit(x, y, 2, [1, 2, 4]).tolist() == [0, 2, 6]
    assert A.right_limit(x, y, 2, [1, 2, 4]).tolist() == [1, 5, 0]
    assert A.left_limit(x, y, 2, 1.0, outside="hold") == 1.0
    with pytest.raises(ValueError):
        A.evaluate(x, y, 2, 5.0, outside="raise")


def test_histogram_left_limit_is_the_panel_value():
    x, y = [1.0, 2.0, 3.0], [4.0, 7.0, 9.0]
    assert A.left_limit(x, y, 1, 2.0) == 4.0
    assert A.evaluate(x, y, 1, [1.5, 2.0, 3.0]).tolist() == [4.0, 7.0, 9.0]


@pytest.mark.parametrize("law", [1, 2, 3, 4, 5])
def test_tabulated_points_read_back_bit_for_bit(law):
    x = np.geomspace(1.0, 1e6, 40)
    y = np.abs(np.sin(x)) + 0.1
    assert np.array_equal(A.evaluate(x, y, law, x), y)


@pytest.mark.parametrize("law,f", [
    (3, lambda t: 2.0 + 0.7 * np.log(t)),
    (4, lambda t: 3.0 * np.exp(-0.4 * t)),
    (5, lambda t: 5.0 * t ** -2.5),
])
def test_each_law_reproduces_its_own_function(law, f):
    x = np.array([1.5, 9.0])
    t = np.linspace(1.6, 8.9, 50)
    assert np.allclose(A.evaluate(x, f(x), law, t), f(t), rtol=1e-13, atol=0)


def test_evaluate_matches_the_legacy_linlin_bits():
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 10, 500))
    y = rng.normal(size=500)
    q = rng.uniform(x[0], x[-1], 2000)
    assert np.array_equal(A.evaluate(x, y, 2, q), np.interp(q, x, y))


def test_sample_on_union_takes_both_limits_at_a_repeat():
    x, y = [2.0, 3.0], [1.0, 1.0]
    out = A.sample_on_union(x, y, 2, [1.0, 2.0, 2.0, 2.5, 3.0, 3.0, 4.0])
    assert out.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0]


# ---------------------------------------------------------------------------
# Integrals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("b", [-3.0, -2.0, -1.0, -0.999999, 0.0, 0.5, 2.0])
def test_loglog_integral_including_steep_decrease(b):
    # FUDGE's series branch is wrong for every b < -1 (+6 % at b = -2 on [1, 2]).
    for lo, hi in ((1.0, 2.0), (1.0, 10.0), (1.0, 1.0 + 1e-9)):
        x = np.array([lo, hi])
        exact = quad(lambda t: t ** b, lo, hi, epsabs=0, epsrel=1e-13)[0]
        assert A.integral(x, x ** b, 5) == pytest.approx(exact, rel=1e-12)
        exact_w = quad(lambda t: t ** (b - 1), lo, hi, epsabs=0, epsrel=1e-13)[0]
        assert A.integral(x, x ** b, 5, weight="1/x") == pytest.approx(exact_w, rel=1e-12)


@pytest.mark.parametrize("law", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("x", [[2.0, 7.0], [1.0, 1.0 + 1e-7]])
def test_every_law_integrates_in_closed_form(law, x):
    x, y = np.array(x), np.array([3.0, 0.5])
    f = lambda t: A.evaluate(x, y, law, t)
    exact = quad(f, x[0], x[1], epsabs=0, epsrel=1e-13)[0]
    assert A.integral(x, y, law) == pytest.approx(exact, rel=1e-11)
    if law != 4:
        exact_w = quad(lambda t: f(t) / t, x[0], x[1], epsabs=0, epsrel=1e-13)[0]
        assert A.integral(x, y, law, weight="1/x") == pytest.approx(exact_w, rel=1e-11)


def test_loglin_with_a_1_over_x_weight_raises_rather_than_approximates():
    with pytest.raises(ValueError, match="to_linlin"):
        A.integral([1.0, 2.0], [1.0, 3.0], 4, weight="1/x")


def test_one_over_x_on_a_coarse_table_is_exact():
    # The trapezoid in ln E that resonance_group_average used is -7 % here.
    x, y = np.array([1e5, 1e6, 2e7]), np.array([1.0, 10.0, 1.0])
    exact = sum(quad(lambda t: np.interp(t, x, y) / t, a, b, epsrel=1e-13)[0]
                for a, b in zip(x[:-1], x[1:]))
    assert A.integral(x, y, 2, weight="1/x") == pytest.approx(exact, rel=1e-13)


def test_group_integrals_cut_panels_and_ignore_the_outside():
    x = np.linspace(1.0, 10.0, 7)
    y = x ** -2.0
    edges = [0.0, 1.5, 3.3, 3.3, 9.0, 20.0]
    g = A.group_integrals(x, y, 5, edges)
    assert g[0] == pytest.approx(1 - 1 / 1.5, rel=1e-14)
    assert g[2] == 0.0
    assert g.sum() == pytest.approx(A.integral(x, y, 5), rel=1e-14)


def test_a_small_group_beside_a_large_one_keeps_its_digits():
    x, y = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1e12, 1e12, 1e-9, 3e-9])
    small = A.group_integrals(x, y, 2, [1.0, 3.0, 3.5, 4.0])[1:]
    np.testing.assert_allclose(small, [0.75e-9, 1.25e-9], rtol=1e-14)


def test_group_edges_on_a_step_and_repeated():
    x, y = [0.0, 1.0, 1.0, 2.0], [1.0, 1.0, 5.0, 7.0]
    assert A.group_integrals(x, y, 2, [0.5, 1.0, 1.0, 1.5]).tolist() == [0.5, 0.0, 2.75]


def test_group_integrals_across_a_step():
    x, y = [0.0, 1.0, 1.0, 2.0], [1.0, 1.0, 3.0, 3.0]
    assert A.group_integrals(x, y, 2, [0.0, 1.0, 2.0]).tolist() == [1.0, 3.0]


# ---------------------------------------------------------------------------
# Refinement and to_linlin
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("law", [3, 4, 5])
def test_to_linlin_meets_its_tolerance_and_keeps_every_point(law):
    x, y = np.array([1e5, 1e6, 2e7]), np.array([1.0, 10.0, 0.1])
    lx, ly = A.to_linlin(x, y, law, 1e-4)
    assert set(x) <= set(lx)
    assert np.array_equal(ly[np.isin(lx, x)], y)
    t = np.linspace(lx[0], lx[-1], 20001)
    assert np.max(np.abs(np.interp(t, lx, ly) / A.evaluate(x, y, law, t) - 1)) < 1e-4


def test_to_linlin_writes_a_histogram_as_steps():
    lx, ly = A.to_linlin([1.0, 2.0, 3.0], [1.0, 2.0, 3.0], 1)
    assert lx.tolist() == [1, 2, 2, 3, 3] and ly.tolist() == [1, 1, 2, 2, 3]


def test_to_linlin_values_snapped_points_at_their_snapped_abscissa():
    snap = lambda q: np.round(q, 0)
    x, y = np.array([10.0, 1000.0]), np.array([1.0, 100.0])
    lx, ly = A.to_linlin(x, y, 5, 1e-4, snap=snap)
    assert np.array_equal(lx, np.round(lx, 0))
    assert np.allclose(ly, lx / 10.0, rtol=1e-12)  # y = x/10 exactly on this law


def test_refine_probes_only_new_panels():
    calls = []

    def f(q, owner):
        calls.append(q.size)
        return np.sin(q)

    x = np.linspace(0, 3, 4)
    res = A.refine(x, np.sin(x), f, lambda a, c: np.abs(a - c) / 1e-3, insert="worst")
    # A pass probes 3 fractions on each panel created by the previous pass.
    assert calls[0] == 3 * 3
    assert sum(calls) == res.evaluations
    # Each split replaces one panel by two, and only those two are probed next:
    # starting panels plus two per added point, three probes each.
    assert res.evaluations == 3 * ((x.size - 1) + 2 * (res.x.size - x.size))


def test_refine_budget_exhaustion_raises():
    with pytest.raises(A.RefinementError):
        A.refine(np.array([0.0, 1.0]), np.zeros(2), lambda q, o: np.sin(50 * q),
                 lambda a, c: np.abs(a - c) / 1e-12, max_points=50)


# ---------------------------------------------------------------------------
# Sums
# ---------------------------------------------------------------------------

def test_sum_steps_at_a_partial_edge():
    u, s = A.add([([1.0, 3.0], [1.0, 1.0], 2), ([2.0, 4.0], [2.0, 2.0], 2)])
    assert u.tolist() == [1, 2, 2, 3, 3, 4]
    assert s.tolist() == [1, 1, 3, 3, 2, 2]


def test_sum_of_loglog_partials_is_right_between_nodes():
    x = np.array([1e5, 1e6, 2e7])
    a, b = (x, 1e6 / x, 5), (x, (x / 1e5) ** 0.5, 5)
    u, s = A.add([a, b], tol=1e-5)
    t = np.geomspace(1e5, 2e7, 5001)
    exact = A.evaluate(*a, t) + A.evaluate(*b, t)
    assert np.max(np.abs(np.interp(t, u, s) / exact - 1)) < 1e-5


# ---------------------------------------------------------------------------
# Layering: the package imports nothing from kika
# ---------------------------------------------------------------------------

def test_algebra_imports_nothing_from_kika():
    root = Path(A.__file__).parent
    offenders = []
    for path in root.rglob("*.py"):
        if "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if node.level > 1 or mod.split(".")[0] == "kika":
                    offenders.append(f"{path.name}:{node.lineno} {mod}")
            elif isinstance(node, ast.Import):
                offenders += [f"{path.name}:{node.lineno} {a.name}" for a in node.names
                              if a.name.split(".")[0] == "kika"]
    assert not offenders, offenders


#: The package's submodules. The package is mathematics only (its docstring
#: says why and what that excludes), so a new module is added here on purpose,
#: after asking whether it is mathematics. ``spectra`` (the ENDF-6 fission
#: spectrum laws) failed that question and moved to
#: ``kika.nuclear_data.spectrum_laws`` in October 2026. ``compare`` (differences
#: of two tables, and of a table against its own averages) came in from
#: ``kika.plotting.comparison`` the same month: reading a table on another's grid
#: and subtracting is arithmetic, whoever draws the result. ``gaussian_update``
#: (the Gaussian posterior of linear data) came in November 2026: matrices and
#: a residual, no physics, and shared by spectrum adjustment and any other
#: generalized least-squares fit, so it widened the package from tabulated
#: functions to mathematics.
MATHEMATICS_ONLY = {"__init__", "arithmetic", "chebyshev", "compare", "evaluate", "family", "fold", "grid",
                    "integrate", "gaussian_update", "laws", "legendre", "measure", "prepared",
                    "refine", "thin", "unit_base"}


def test_algebra_holds_only_its_mathematical_submodules():
    root = Path(A.__file__).parent
    found = {p.stem for p in root.glob("*.py")}
    found |= {p.name for p in root.iterdir()
              if p.is_dir() and p.name not in ("tests", "__pycache__")}
    assert found == MATHEMATICS_ONLY, sorted(found ^ MATHEMATICS_ONLY)


# ---------------------------------------------------------------------------
# Legendre moments
# ---------------------------------------------------------------------------

def test_integration_weights_give_the_integral_of_every_table_on_the_grid():
    x, laws = np.array([-1.0, -0.2, 0.3, 0.3, 1.0]), np.array([2, 1, 2, 1])
    tables = np.random.default_rng(3).uniform(0.0, 2.0, (4, 5))
    got = tables @ A.integration_weights(x, laws)
    np.testing.assert_allclose(got, [A.integral(x, y, laws) for y in tables], rtol=1e-14)
    with pytest.raises(ValueError, match="laws 1 and 2"):
        A.integration_weights(x, 4)


def test_legendre_moments_are_exact_on_a_linlin_table_with_a_step():
    from scipy.special import eval_legendre

    x = np.array([-1.0, -0.3, -0.3, 0.2, 0.9, 1.0])
    y = np.array([0.1, 0.4, 0.6, 0.2, 1.5, 3.0])
    got = A.legendre_moments(x, y, 2, 12)
    for l in range(13):
        want = sum(quad(lambda t: np.interp(t, x[i:i + 2], y[i:i + 2]) * eval_legendre(l, t),
                        x[i], x[i + 1])[0] for i in range(x.size - 1) if x[i + 1] > x[i])
        assert got[l] == pytest.approx(want, abs=1e-15)


def test_legendre_coefficients_hold_a_short_table_to_both_ends_and_normalise():
    # Constant 2 on [-0.5, 0.5], held: f = 2 on [-1, 1], isotropic.
    got = A.legendre_coefficients([-0.5, 0.5], [2.0, 2.0], 2, 4)
    assert got == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.0], abs=1e-15)


# ---------------------------------------------------------------------------
# A log-y panel with an end at 0 is the limit of its law (JEFF-4.0 MT102)
# ---------------------------------------------------------------------------

# Mo-100 of JEFF-4.0, MF3/MT102: a null background under log-log across the
# resolved range, then the cross section above it.
ZERO_X = [1e-5, 26081.0, 26081.0, 1e5]
ZERO_Y = [0.0, 0.0, 1e-3, 2e-3]


@pytest.mark.parametrize("law", [4, 5])
def test_a_log_y_panel_from_zero_to_zero_is_the_zero_function(law):
    laws = [law, 2, law]
    assert np.all(A.evaluate(ZERO_X, ZERO_Y, laws, [1e-5, 1.0, 1e4]) == 0.0)
    assert A.left_limit(ZERO_X, ZERO_Y, laws, 26081.0) == 0.0
    assert A.right_limit(ZERO_X, ZERO_Y, laws, 26081.0) == 1e-3
    # The rest of the table reads as it always did.
    assert A.evaluate(ZERO_X, ZERO_Y, laws, 1e5) == 2e-3
    q = 5e4
    assert A.evaluate(ZERO_X, ZERO_Y, laws, q) == pytest.approx(
        A.evaluate([26081.0, 1e5], [1e-3, 2e-3], law, q), rel=0, abs=0)


@pytest.mark.parametrize("law", [4, 5])
def test_a_zero_panel_integrates_to_zero_and_averages_with_the_rest(law):
    laws = [law, 2, law]
    tail = A.integral([26081.0, 1e5], [1e-3, 2e-3], law)
    assert A.integral(ZERO_X, ZERO_Y, laws) == pytest.approx(tail, rel=1e-15)
    edges = [1e-5, 1e3, 26081.0, 1e5]
    avg = A.group_averages(ZERO_X, ZERO_Y, laws, edges)
    assert avg[0] == 0.0 and avg[1] == 0.0
    assert avg[2] == pytest.approx(tail / (1e5 - 26081.0), rel=1e-14)
    # The 1/x weight too, which MF33 uses for its bin averages.
    if law == 5:
        assert A.group_averages(ZERO_X, ZERO_Y, laws, edges, "1/x")[:2].tolist() == [0.0, 0.0]


def test_a_zero_log_lin_panel_with_a_1_over_x_weight_is_zero_not_refused():
    assert A.integral([1.0, 2.0], [0.0, 0.0], 4, weight="1/x") == 0.0
    # A log-lin panel that is not zero still has no closed form under 1/x.
    with pytest.raises(ValueError, match="exponential integral"):
        A.integral([1.0, 2.0], [1.0, 2.0], 4, weight="1/x")


@pytest.mark.parametrize("law", [4, 5])
def test_to_linlin_keeps_a_zero_panel_as_it_is(law):
    x, y = A.to_linlin(ZERO_X, ZERO_Y, [law, 2, law])
    assert x[:3].tolist() == ZERO_X[:3] and y[:3].tolist() == ZERO_Y[:3]
    assert np.all(y[(x > 1e-5) & (x < 26081.0)] == 0.0)


def test_interpolate_between_reads_an_element_with_an_end_at_zero_as_its_limit():
    out = A.interpolate_between(1.0, np.array([0.0, 1.0, 2.0]), 2.0,
                                np.array([0.0, 4.0, 0.0]), 5, 1.5)
    assert out[0] == 0.0 and out[1] == pytest.approx(1.5 ** 2) and out[2] == 0.0
    with pytest.raises(ValueError, match="ln y"):
        A.interpolate_between(1.0, np.array([-1.0, 1.0]), 2.0, np.array([1.0, 4.0]), 5, 1.5)


# Pd-105 of JEFF-4.0, MF3/MT102 above 30 MeV: log-log from 3.7296e-4 b to 0.
FALL_X = [1e7, 3e7, 2e8]
FALL_Y = [1e-3, 3.7296e-4, 0.0]


@pytest.mark.parametrize("law", [4, 5])
def test_a_log_y_panel_falling_to_zero_drops_right_after_its_start(law):
    laws = [2, law]
    # Node values are the tabulated ones; inside the panel the law's limit is 0.
    assert A.evaluate(FALL_X, FALL_Y, laws, [3e7, 5e7, 2e8]).tolist() == [3.7296e-4, 0.0, 0.0]
    # The jump is at 30 MeV: the left limit is the value, the right limit 0.
    assert A.left_limit(FALL_X, FALL_Y, laws, 3e7) == 3.7296e-4
    assert A.right_limit(FALL_X, FALL_Y, laws, 3e7) == 0.0
    assert A.integral(FALL_X, FALL_Y, laws, lo=3e7) == 0.0
    assert A.group_averages(FALL_X, FALL_Y, laws, [1e7, 3e7, 2e8])[1] == 0.0


@pytest.mark.parametrize("law", [4, 5])
def test_a_log_y_panel_rising_from_zero_jumps_at_its_end(law):
    x, y = [1.0, 2.0, 3.0], [0.0, 5.0, 6.0]
    laws = [law, 2]
    assert A.evaluate(x, y, laws, [1.5, 2.0]).tolist() == [0.0, 5.0]
    assert A.left_limit(x, y, laws, 2.0) == 0.0
    assert A.right_limit(x, y, laws, 2.0) == 5.0
    assert A.integral(x, y, laws, hi=2.0) == 0.0


@pytest.mark.parametrize("law", [4, 5])
def test_to_linlin_writes_a_vanishing_panel_as_its_step(law):
    x, y = A.to_linlin(FALL_X, FALL_Y, [2, law])
    assert x.tolist() == [1e7, 3e7, 3e7, 2e8] and y.tolist() == [1e-3, 3.7296e-4, 0.0, 0.0]
    x, y = A.to_linlin([1.0, 2.0, 3.0], [0.0, 5.0, 6.0], [law, 2])
    assert x.tolist() == [1.0, 2.0, 2.0, 3.0] and y.tolist() == [0.0, 0.0, 5.0, 6.0]
    # The lin-lin form reads the same off the jump, and the same limits at it.
    lx, ly = A.to_linlin(FALL_X, FALL_Y, [2, law])
    q = [1e7, 2e7, 1e8, 2e8]
    assert np.array_equal(A.evaluate(lx, ly, 2, q), A.evaluate(FALL_X, FALL_Y, [2, law], q))
    for side in (A.left_limit, A.right_limit):
        assert side(lx, ly, 2, 3e7) == side(FALL_X, FALL_Y, [2, law], 3e7)


def test_the_cumulative_integrals_of_many_tables_are_those_of_each():
    from kika.algebra import cumulative_integral, cumulative_integrals

    random = np.random.default_rng(3)
    sizes = np.array([2, 5, 1, 2, 7, 5])
    tables = [(np.sort(random.normal(size=n)), random.random(n)) for n in sizes]
    x, y = (np.concatenate(v) for v in zip(*tables))
    for law in (1, 2):
        each = [cumulative_integral(*t, law) if len(t[0]) > 1 else np.zeros(1) for t in tables]
        assert np.array_equal(cumulative_integrals(x, y, law, sizes), np.concatenate(each))


@pytest.mark.parametrize("x, law, sizes, said", [
    ([0.0, 1.0, 0.5, 2.0], 2, [3, 1], "non-decreasing"), ([0.0, 1.0, 0.5, 2.0], 5, [2, 2], "law"),
    ([0.0, 1.0, 0.5, 2.0], 2, [2, 1], "3 points"), ([0.0, np.inf, 0.5, 2.0], 2, [2, 2], "finite")])
def test_the_cumulative_integrals_refuse_tables_that_are_not(x, law, sizes, said):
    from kika.algebra import cumulative_integrals

    with pytest.raises(ValueError, match=said):
        cumulative_integrals(x, np.ones(4), law, sizes)
