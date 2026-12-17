"""Tests for :mod:`kika.endf.dcs`.

Three jobs:

1. Pin the physics against closed-form results (normalization, isotropy,
   known Jacobian limits) rather than against whatever the code happens to do.
2. Pin the new recurrence-based reconstruction against the pre-existing
   :func:`kika.utils.energy_folding.endf_angular_distribution`, so the two
   definitions of the same formula can never drift.
3. Pin the FWHM convention, which is the divergence this module exists to end.
"""

import numpy as np
import pytest

from kika._constants import FWHM_TO_SIGMA
from kika.endf import dcs
from kika.utils.energy_folding import endf_angular_distribution


MU = np.linspace(-1.0, 1.0, 401)

# Gauss-Legendre is exact for polynomials up to degree 2n-1, and every quantity
# here is a Legendre expansion. Integrating on a linear grid would leave a ~1e-6
# trapezoid error and force tolerances loose enough to hide a real mistake.
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def integrate_over_mu(y_of_mu) -> float:
    r"""Exact :math:`\int_{-1}^{1} y(\mu)\,d\mu` for an expansion of order < 64."""
    return float(np.asarray(y_of_mu(_GL_NODES)) @ _GL_WEIGHTS)


# ─── Angular reconstruction ─────────────────────────────────────────────────

class TestAngularPdf:
    def test_isotropic_when_no_coefficients(self):
        assert np.allclose(dcs.angular_pdf(MU, []), 0.5)

    @pytest.mark.parametrize("coeffs", [
        [0.1],
        [0.3, 0.1],
        [0.5, 0.25, 0.1, 0.05],
        [0.2, -0.1, 0.05, -0.02, 0.01, 0.004],
    ])
    def test_integrates_to_one(self, coeffs):
        # a_0 = 1 is the MF4 normalization, so ∫f dμ = 1 whatever the a_l are.
        got = integrate_over_mu(lambda mu: dcs.angular_pdf(mu, coeffs))
        assert got == pytest.approx(1.0, rel=1e-12)

    @pytest.mark.parametrize("coeffs", [[], [0.1], [0.5, 0.25, 0.1], [0.2, -0.1, 0.05, -0.02]])
    def test_matches_the_scipy_definition(self, coeffs):
        # The one that already existed. If these ever disagree, one of the two
        # is wrong and this suite says so before the app does.
        assert np.allclose(
            dcs.angular_pdf(MU, coeffs),
            endf_angular_distribution(MU, np.asarray(coeffs)),
            rtol=1e-12, atol=1e-12,
        )

    def test_first_moment_recovers_a1(self):
        # ⟨μ⟩ = a_1 by orthogonality — an independent check on the (2l+1)/2.
        a1 = 0.37
        mean_mu = integrate_over_mu(lambda mu: mu * dcs.angular_pdf(mu, [a1]))
        assert mean_mu == pytest.approx(a1, rel=1e-12)

    def test_legendre_basis_matches_numpy(self):
        basis = dcs.legendre_basis(MU, 8)
        for l in range(9):
            expected = np.polynomial.legendre.Legendre.basis(l)(MU)
            assert np.allclose(basis[l], expected, atol=1e-12)


class TestAngularPdfUncertainty:
    def test_zero_sigmas_give_zero_band(self):
        assert np.allclose(dcs.angular_pdf_uncertainty(MU, [0.3, 0.1], [0.0, 0.0]), 0.0)

    def test_single_order_is_the_analytic_expression(self):
        sigma_a1 = 0.05
        got = dcs.angular_pdf_uncertainty(MU, [0.3], [sigma_a1])
        assert np.allclose(got, np.abs(1.5 * MU) * sigma_a1)

    def test_orders_add_in_quadrature(self):
        one = dcs.angular_pdf_uncertainty(MU, [0.3, 0.1], [0.05, 0.0])
        two = dcs.angular_pdf_uncertainty(MU, [0.3, 0.1], [0.0, 0.02])
        both = dcs.angular_pdf_uncertainty(MU, [0.3, 0.1], [0.05, 0.02])
        assert np.allclose(both, np.hypot(one, two))

    def test_length_mismatch_is_an_error(self):
        with pytest.raises(ValueError, match="equal length"):
            dcs.angular_pdf_uncertainty(MU, [0.3, 0.1], [0.05])


# ─── Frame transform ────────────────────────────────────────────────────────

class TestFrame:
    def test_alpha_prefers_awr(self):
        assert dcs.frame_alpha(awr=55.36, mass_number=56) == pytest.approx(1 / 55.36)

    def test_alpha_falls_back_to_mass_number(self):
        assert dcs.frame_alpha(mass_number=56) == pytest.approx(1.00866491595 / 56)

    def test_alpha_is_zero_when_nothing_is_known(self):
        assert dcs.frame_alpha() == 0.0

    @pytest.mark.parametrize("alpha", [1 / 55.36, 1 / 238.05, 0.5])
    def test_cosine_maps_are_inverses(self, alpha):
        mu_cm = np.linspace(-0.999, 0.999, 101)
        round_trip = dcs.cos_cm_from_cos_lab(dcs.cos_lab_from_cos_cm(mu_cm, alpha), alpha)
        assert np.allclose(round_trip, mu_cm, atol=1e-10)

    def test_heavy_target_is_almost_a_no_op(self):
        # α → 0: LAB and CM coincide, J → 1.
        alpha = 1 / 238.05
        assert np.allclose(dcs.cos_lab_from_cos_cm(MU, alpha), MU, atol=2 * alpha)
        assert np.allclose(dcs.jacobian_cm_to_lab(MU, alpha), 1.0, atol=4 * alpha)

    def test_zero_alpha_is_a_passthrough(self):
        y = dcs.angular_pdf(MU, [0.3])
        mu_out, y_out = dcs.transform_angular_curve(MU, y, 0.0, "cm2lab")
        assert np.allclose(mu_out, MU) and np.allclose(y_out, y)

    @pytest.mark.parametrize("alpha", [1 / 55.36, 1 / 12.0])
    def test_transform_conserves_the_integrated_cross_section(self, alpha):
        # ∮ dσ/dΩ dΩ is frame-invariant: the Jacobian is exactly what makes
        # ∫y dμ survive the change of variable.
        y_cm = dcs.angular_pdf(MU, [0.4, 0.2, 0.05])
        mu_lab, y_lab = dcs.transform_angular_curve(MU, y_cm, alpha, "cm2lab")
        assert np.trapezoid(y_lab, mu_lab) == pytest.approx(np.trapezoid(y_cm, MU), rel=1e-4)

    @pytest.mark.parametrize("alpha", [1 / 55.36, 1 / 12.0])
    def test_transform_round_trips(self, alpha):
        y_cm = dcs.angular_pdf(MU, [0.4, 0.2])
        mu_lab, y_lab = dcs.transform_angular_curve(MU, y_cm, alpha, "cm2lab")
        mu_back, y_back = dcs.transform_angular_curve(mu_lab, y_lab, alpha, "lab2cm")
        assert np.allclose(mu_back, MU, atol=1e-10)
        assert np.allclose(y_back, y_cm, rtol=1e-10)

    def test_bad_direction_is_an_error(self):
        with pytest.raises(ValueError, match="cm2lab"):
            dcs.transform_angular_curve(MU, MU, 0.5, "sideways")


# ─── sigma(E) ───────────────────────────────────────────────────────────────

class TestInterpolateLogLog:
    grid = np.array([1.0, 10.0, 100.0, 1000.0])
    xs = np.array([2.0, 20.0, 200.0, 2000.0])  # exactly σ = 2E, a power law

    def test_exact_on_a_power_law(self):
        got = dcs.interpolate_log_log(self.grid, self.xs, [3.0, 55.0, 700.0])
        assert np.allclose(got, [6.0, 110.0, 1400.0], rtol=1e-12)

    def test_hits_the_nodes(self):
        assert np.allclose(dcs.interpolate_log_log(self.grid, self.xs, self.grid), self.xs)

    def test_clamps_outside_the_range(self):
        assert dcs.interpolate_log_log(self.grid, self.xs, 0.01) == pytest.approx(2.0)
        assert dcs.interpolate_log_log(self.grid, self.xs, 1e6) == pytest.approx(2000.0)

    def test_falls_back_to_linear_across_a_zero(self):
        grid = np.array([1.0, 2.0])
        got = dcs.interpolate_log_log(grid, np.array([0.0, 4.0]), 1.5)
        assert got == pytest.approx(2.0)


class TestSigmaUnderTheTablesLaw:
    """A PENDF or ACE table is lin-lin; sigma used to be read log-log regardless."""


    def test_nominal_is_lin_lin_by_default(self):
        grid, xs = np.array([1.0, 3.0]), np.array([10.0, 1.0])
        assert dcs.sigma_nominal(grid, xs, 2.0) == pytest.approx(5.5)
        assert dcs.interpolate_log_log(grid, xs, 2.0) != pytest.approx(5.5, rel=0.05)

    def test_the_tables_own_law_is_honoured(self):
        grid, xs = np.array([1.0, 3.0]), np.array([10.0, 1.0])
        loglog = dcs.sigma_nominal(grid, xs, 2.0, xs_interpolation=[(2, 5)])
        assert loglog == pytest.approx(dcs.interpolate_log_log(grid, xs, 2.0), rel=1e-12)

    def test_bin_average_is_exact_for_the_lin_lin_table(self):
        # Constant weight over [1, 3] of the line 10 -> 1: the midpoint value.
        grid, xs = np.array([1.0, 3.0]), np.array([10.0, 1.0])
        assert dcs.sigma_bin_averaged(grid, xs, 1.0, 3.0, "constant") == pytest.approx(5.5)
        # Lethargy weight: int y/E dE / ln 3 for y = 14.5 - 4.5 E, in closed form.
        expected = (14.5 * np.log(3.0) - 4.5 * 2.0) / np.log(3.0)
        assert dcs.sigma_bin_averaged(grid, xs, 1.0, 3.0) == pytest.approx(expected, rel=1e-12)


class TestBinEdges:
    def test_interior_point_uses_midpoints(self):
        assert dcs.bin_edges_for_energy([1.0, 2.0, 4.0], 1) == (1.5, 3.0)

    def test_first_and_last_mirror_their_half_bin(self):
        assert dcs.bin_edges_for_energy([1.0, 2.0, 4.0], 0) == (0.5, 1.5)
        assert dcs.bin_edges_for_energy([1.0, 2.0, 4.0], 2) == (3.0, 5.0)

    def test_edges_never_go_negative(self):
        lo, _ = dcs.bin_edges_for_energy([1.0, 100.0], 0)
        assert lo >= 0.0

    def test_single_point_grid_is_degenerate(self):
        assert dcs.bin_edges_for_energy([7.0], 0) == (7.0, 7.0)


class TestSigmaBinAveraged:
    def test_constant_cross_section_averages_to_itself(self):
        grid = np.geomspace(1.0, 1e6, 200)
        xs = np.full_like(grid, 3.5)
        assert dcs.sigma_bin_averaged(grid, xs, 100.0, 1000.0) == pytest.approx(3.5, rel=1e-9)

    def test_degenerate_bin_falls_back_to_the_point_value(self):
        grid = np.array([1.0, 10.0, 100.0])
        xs = np.array([1.0, 2.0, 3.0])
        assert dcs.sigma_bin_averaged(grid, xs, 10.0, 10.0) == pytest.approx(2.0)

    def test_a_bin_reaching_zero_is_finite_under_lethargy_weighting(self):
        # The lowest MF4 bin mirrors its half-width below the first point and
        # clamps at 0, where 1/E diverges. The result must still be a number.
        grid = np.geomspace(1e-5, 1e7, 400)
        xs = np.full_like(grid, 2.5)
        got = dcs.sigma_bin_averaged(grid, xs, 0.0, 1.5e-5, "lethargy")
        assert np.isfinite(got)
        assert got == pytest.approx(2.5, rel=1e-9)

    def test_a_bin_entirely_below_the_grid_still_returns_a_value(self):
        grid = np.geomspace(1.0, 1e7, 100)
        xs = np.full_like(grid, 2.5)
        assert dcs.sigma_bin_averaged(grid, xs, 0.0, 1e-3, "lethargy") == pytest.approx(2.5)

    def test_constant_weighting_tolerates_a_zero_edge(self):
        grid = np.geomspace(1e-5, 1e7, 400)
        xs = np.full_like(grid, 2.5)
        assert np.isfinite(dcs.sigma_bin_averaged(grid, xs, 0.0, 1.5e-5, "constant"))

    def test_lethargy_and_constant_weighting_differ_on_a_sloped_xs(self):
        grid = np.geomspace(1.0, 1e4, 500)
        xs = grid / 1e4  # rises with E, so 1/E weighting pulls the mean down
        lethargy = dcs.sigma_bin_averaged(grid, xs, 100.0, 1000.0, "lethargy")
        constant = dcs.sigma_bin_averaged(grid, xs, 100.0, 1000.0, "constant")
        assert lethargy < constant


class TestTofResolution:
    def test_fwhm_convention_is_the_documented_one(self):
        # This is the number the app's TypeScript got wrong: it returned the
        # FWHM width itself, 2.3548x too wide.
        tof = dcs.TofResolution(flight_path_m=27.037, delta_t_ns=10.0, delta_t_is_fwhm=True)
        assert tof.sigma_e_mev(1.0) == pytest.approx(0.0043450, rel=1e-4)

    def test_sigma_convention_is_fwhm_times_the_factor(self):
        as_fwhm = dcs.TofResolution(delta_t_is_fwhm=True).sigma_e_mev(1.0)
        as_sigma = dcs.TofResolution(delta_t_is_fwhm=False).sigma_e_mev(1.0)
        assert as_sigma / as_fwhm == pytest.approx(FWHM_TO_SIGMA, rel=1e-9)

    def test_scales_as_e_to_the_three_halves(self):
        tof = dcs.TofResolution()
        assert tof.sigma_e_mev(4.0) / tof.sigma_e_mev(1.0) == pytest.approx(4 ** 1.5, rel=1e-3)

    def test_floor_applies_at_low_energy(self):
        tof = dcs.TofResolution(min_sigma_e_kev=1.0)
        assert tof.sigma_e_mev(1e-9) == pytest.approx(0.001)

    def test_there_is_no_floor_by_default(self):
        # ELISA (27.037 m, 3.5 ns FWHM) at 0.6 MeV is narrower than the old 1 keV floor.
        tof = dcs.TofResolution(flight_path_m=27.037, delta_t_ns=3.5)
        assert tof.sigma_e_mev(0.6) == pytest.approx(7.07e-4, rel=1e-3)

    def test_vectorizes(self):
        tof = dcs.TofResolution()
        got = tof.sigma_e_mev(np.array([1.0, 4.0]))
        assert got.shape == (2,)


class TestSigmaFolded:
    grid = np.linspace(0.0, 1e7, 1001)  # 0..10 MeV in eV
    xs = 2.0 + 3.0 * (grid / 1e6)       # linear in E

    def test_folding_a_linear_xs_returns_the_centroid_value(self):
        tof = dcs.TofResolution(flight_path_m=27.037, delta_t_ns=10.0)
        got = dcs.sigma_folded(self.grid, self.xs, 5e6, tof)
        assert float(got) == pytest.approx(2.0 + 3.0 * 5.0, rel=1e-6)

    def test_folding_broadens_a_peak(self):
        grid = np.linspace(0.0, 2e6, 2001)
        peak = np.exp(-0.5 * ((grid - 1e6) / 5e3) ** 2)
        tof = dcs.TofResolution(flight_path_m=27.037, delta_t_ns=10.0)
        assert float(dcs.sigma_folded(grid, peak, 1e6, tof)) < 1.0


class TestResolveSigma:
    grid = np.geomspace(1.0, 1e7, 500)
    xs = np.full_like(grid, 4.0)

    def test_dispatches_to_each_mode(self):
        assert dcs.resolve_sigma(self.grid, self.xs, 1e5) == pytest.approx(4.0)
        assert dcs.resolve_sigma(
            self.grid, self.xs, 1e5, mode="binavg", bin_edges=(9e4, 1.1e5)
        ) == pytest.approx(4.0)
        assert float(dcs.resolve_sigma(
            self.grid, self.xs, 1e5, mode="folded", tof=dcs.TofResolution()
        )) == pytest.approx(4.0, rel=1e-6)

    def test_missing_inputs_fall_back_to_nominal_instead_of_raising(self):
        # A UI toggle must never be able to punch a hole in the curve.
        assert dcs.resolve_sigma(self.grid, self.xs, 1e5, mode="binavg") == pytest.approx(4.0)
        assert dcs.resolve_sigma(self.grid, self.xs, 1e5, mode="folded") == pytest.approx(4.0)


# ─── Coefficients in energy ─────────────────────────────────────────────────

class TestCoefficientsAtEnergies:
    energies = [1e3, 1e4, 1e5, 1e6]
    wire = {"1": [0.1, 0.2, 0.3, 0.4], "2": [0.01, 0.02, 0.03, 0.04]}

    def test_reproduces_the_grid_points(self):
        got = dcs.coefficients_at_energies(self.energies, self.wire, self.energies)
        assert np.allclose(got[0], self.wire["1"])
        assert np.allclose(got[1], self.wire["2"])

    def test_order_zero_is_dropped(self):
        # MF4 normalizes a_0 = 1; carrying it as data would double-count it.
        wire = {"0": [1.0] * 4, **self.wire}
        got = dcs.coefficients_at_energies(self.energies, wire, self.energies)
        assert got.shape[0] == 2
        assert np.allclose(got[0], self.wire["1"])

    def test_a_missing_order_becomes_a_zero_row(self):
        got = dcs.coefficients_at_energies(self.energies, {"1": [0.1] * 4, "3": [0.3] * 4}, [1e4])
        assert got.shape[0] == 3
        assert got[1, 0] == 0.0 and got[2, 0] == pytest.approx(0.3)

    def test_lin_lin_is_the_default_law(self):
        got = dcs.coefficients_at_energies(self.energies, self.wire, [5.5e3])
        assert got[0, 0] == pytest.approx(0.15)  # halfway between 0.1 and 0.2

    def test_honours_a_log_log_region(self):
        # INT=5 over the whole grid: the a_1 values are a power law in E.
        energies = [1.0, 10.0]
        got = dcs.coefficients_at_energies(
            energies, {"1": [1.0, 100.0]}, [np.sqrt(10.0)], nbt_int_pairs=[(2, 5)]
        )
        assert got[0, 0] == pytest.approx(10.0, rel=1e-9)

    def test_holds_the_edge_outside_the_range(self):
        got = dcs.coefficients_at_energies(self.energies, self.wire, [1e-3, 1e9])
        assert got[0, 0] == pytest.approx(0.1)
        assert got[0, 1] == pytest.approx(0.4)

    def test_rejects_a_ragged_wire_shape(self):
        with pytest.raises(ValueError, match="energy grid"):
            dcs.coefficients_at_energies(self.energies, {"1": [0.1, 0.2]}, [1e4])

    def test_accepts_a_matrix(self):
        got = dcs.coefficients_at_energies(self.energies, np.array([[0.1, 0.2, 0.3, 0.4]]), [1e4])
        assert got[0, 0] == pytest.approx(0.2)


# ─── Plot products ──────────────────────────────────────────────────────────

class TestDifferentialXsVsAngle:
    def test_pdf_when_no_cross_section_is_given(self):
        got = integrate_over_mu(lambda mu: dcs.differential_xs_vs_angle(mu, [0.3])[1])
        assert got == pytest.approx(1.0, rel=1e-12)

    def test_per_steradian_integrates_to_sigma_over_the_sphere(self):
        sigma = 4.2
        got = integrate_over_mu(
            lambda mu: dcs.differential_xs_vs_angle(mu, [0.3, 0.1], sigma, per_steradian=True)[1]
        )
        assert 2 * np.pi * got == pytest.approx(sigma, rel=1e-12)

    def test_per_mu_integrates_to_sigma(self):
        sigma = 4.2
        got = integrate_over_mu(
            lambda mu: dcs.differential_xs_vs_angle(mu, [0.3, 0.1], sigma, per_steradian=False)[1]
        )
        assert got == pytest.approx(sigma, rel=1e-12)

    def test_frame_change_is_applied_when_asked(self):
        alpha = 1 / 55.36
        mu_out, _ = dcs.differential_xs_vs_angle(
            MU, [0.3], 1.0, alpha=alpha, native_frame="cm", output_frame="lab"
        )
        assert not np.allclose(mu_out, MU)

    def test_same_frame_is_left_alone(self):
        mu_out, _ = dcs.differential_xs_vs_angle(
            MU, [0.3], 1.0, alpha=0.5, native_frame="cm", output_frame="cm"
        )
        assert np.allclose(mu_out, MU)


class TestDifferentialXsVsEnergy:
    energies = list(np.geomspace(1e3, 1e7, 60))
    wire = {"1": list(np.linspace(0.0, 0.6, 60)), "2": list(np.linspace(0.0, 0.2, 60))}
    xs_grid = list(np.geomspace(1.0, 1e8, 400))
    xs_vals = [3.0] * 400

    def test_defaults_to_the_mf4_grid(self):
        out = dcs.differential_xs_vs_energy(
            energies_ev=self.energies, coefficients=self.wire, mu=0.5,
            mu_frame="cm", native_frame="cm",
        )
        assert np.allclose(out["energies"], self.energies)
        assert out["values"].shape == (60,)

    def test_agrees_with_the_vs_angle_product_at_every_energy(self):
        # The two products must be the same surface sliced two ways. This is
        # the property that keeps the new curve honest against the old one.
        mu = 0.37
        out = dcs.differential_xs_vs_energy(
            energies_ev=self.energies, coefficients=self.wire, mu=mu,
            xs_energies_ev=self.xs_grid, xs_values=self.xs_vals,
            mu_frame="cm", native_frame="cm",
        )
        for i in (0, 17, 42, 59):
            a_l = [self.wire["1"][i], self.wire["2"][i]]
            _, y = dcs.differential_xs_vs_angle(np.array([mu]), a_l, 3.0, per_steradian=True)
            assert out["values"][i] == pytest.approx(float(y[0]), rel=1e-10)

    def test_pdf_only_when_no_cross_section_is_supplied(self):
        out = dcs.differential_xs_vs_energy(
            energies_ev=self.energies, coefficients=self.wire, mu=0.5,
            mu_frame="cm", native_frame="cm",
        )
        assert out["sigma"] is None
        assert out["y_unit"] == "Probability Density"

    def test_isotropic_slice_is_flat_at_one_half(self):
        flat = {"1": [0.0] * 60}
        out = dcs.differential_xs_vs_energy(
            energies_ev=self.energies, coefficients=flat, mu=-0.8,
            mu_frame="cm", native_frame="cm",
        )
        assert np.allclose(out["values"], 0.5)

    def test_lab_request_on_cm_data_maps_the_angle_and_applies_the_jacobian(self):
        alpha = 1 / 55.36
        mu_lab = 0.5
        out = dcs.differential_xs_vs_energy(
            energies_ev=self.energies, coefficients=self.wire, mu=mu_lab,
            mu_frame="lab", native_frame="cm", alpha=alpha,
        )
        assert out["mu_native"] == pytest.approx(dcs.cos_cm_from_cos_lab(mu_lab, alpha))
        assert out["jacobian"] == pytest.approx(dcs.jacobian_cm_to_lab(out["mu_native"], alpha))
        # And it agrees with transforming the full vs-angle curve then reading
        # off the requested lab angle.
        i = 30
        a_l = [self.wire["1"][i], self.wire["2"][i]]
        mu_lab_grid, y_lab = dcs.differential_xs_vs_angle(
            MU, a_l, alpha=alpha, native_frame="cm", output_frame="lab"
        )
        assert out["values"][i] == pytest.approx(
            float(np.interp(mu_lab, mu_lab_grid, y_lab)), rel=2e-4
        )

    def test_cm_request_on_lab_data_is_the_inverse_transform(self):
        alpha = 1 / 12.0
        mu_cm = 0.4
        out = dcs.differential_xs_vs_energy(
            energies_ev=self.energies, coefficients=self.wire, mu=mu_cm,
            mu_frame="cm", native_frame="lab", alpha=alpha,
        )
        assert out["mu_native"] == pytest.approx(dcs.cos_lab_from_cos_cm(mu_cm, alpha))
        assert out["jacobian"] == pytest.approx(1.0 / dcs.jacobian_cm_to_lab(mu_cm, alpha))

    def test_no_frame_change_leaves_the_jacobian_at_one(self):
        out = dcs.differential_xs_vs_energy(
            energies_ev=self.energies, coefficients=self.wire, mu=0.5,
            mu_frame="cm", native_frame="cm", alpha=1 / 55.36,
        )
        assert out["jacobian"] == 1.0
        assert out["mu_native"] == pytest.approx(0.5)

    def test_query_grid_is_clipped_to_the_mf4_range(self):
        out = dcs.differential_xs_vs_energy(
            energies_ev=self.energies, coefficients=self.wire, mu=0.5,
            query_energies_ev=[1.0, 1e5, 1e12], mu_frame="cm", native_frame="cm",
        )
        assert np.allclose(out["energies"], [1e5])

    def test_denser_query_grid_interpolates_the_coefficients(self):
        out = dcs.differential_xs_vs_energy(
            energies_ev=[1e3, 1e5], coefficients={"1": [0.0, 0.6]}, mu=1.0,
            query_energies_ev=[1e3, 5.05e4, 1e5], mu_frame="cm", native_frame="cm",
        )
        # f(μ=1) = 1/2 + 3/2·a_1, and a_1 is halfway → 0.3 lin-lin.
        assert out["values"][1] == pytest.approx(0.5 + 1.5 * 0.3, rel=1e-9)

    def test_xs_modes_all_produce_a_full_curve(self):
        for mode, kwargs in [
            ("nominal", {}),
            ("binavg", {}),
            ("folded", {"tof": dcs.TofResolution()}),
        ]:
            out = dcs.differential_xs_vs_energy(
                energies_ev=self.energies, coefficients=self.wire, mu=0.5,
                xs_energies_ev=self.xs_grid, xs_values=self.xs_vals,
                mu_frame="cm", native_frame="cm", xs_mode=mode, **kwargs,
            )
            assert out["values"].shape == (60,)
            assert np.all(np.isfinite(out["values"])), mode
            # A constant σ has nothing for any mode to change.
            assert np.allclose(out["sigma"], 3.0, rtol=1e-6), mode

    def test_per_mu_is_two_pi_times_per_steradian(self):
        common = dict(
            energies_ev=self.energies, coefficients=self.wire, mu=0.5,
            xs_energies_ev=self.xs_grid, xs_values=self.xs_vals,
            mu_frame="cm", native_frame="cm",
        )
        sr = dcs.differential_xs_vs_energy(per_steradian=True, **common)
        per_mu = dcs.differential_xs_vs_energy(per_steradian=False, **common)
        assert np.allclose(per_mu["values"], 2 * np.pi * sr["values"])

    def test_empty_energy_grid_is_an_error(self):
        with pytest.raises(ValueError, match="empty"):
            dcs.differential_xs_vs_energy(energies_ev=[], coefficients={}, mu=0.0)


class TestMaxLegendreOrder:
    """MF4 stores a_1..a_NL — a_0 = 1 is the convention and is never written —
    so the row length is the order itself, not the order plus one."""

    class _Section:
        def __init__(self, rows=None, count=None):
            if rows is not None:
                self.legendre_coefficients = rows
            if count is not None:
                self.num_legendre_coefficients = count

    def test_row_length_is_the_order(self):
        assert dcs.max_legendre_order(self._Section(rows=[[0.1, 0.2, 0.3]])) == 3

    def test_takes_the_maximum_across_the_energy_grid(self):
        # NL grows with incident energy; the low-energy rows must not cap it.
        rows = [[0.1] * 3, [0.1] * 32, [0.1] * 4]
        assert dcs.max_legendre_order(self._Section(rows=rows)) == 32

    def test_ignores_empty_rows(self):
        assert dcs.max_legendre_order(self._Section(rows=[[], [0.1, 0.2], []])) == 2

    def test_isotropic_section_is_order_zero(self):
        assert dcs.max_legendre_order(self._Section(rows=[])) == 0
        assert dcs.max_legendre_order(object()) == 0

    def test_falls_back_to_a_declared_count(self):
        assert dcs.max_legendre_order(self._Section(count=8)) == 8

    def test_a_bad_count_is_not_an_error(self):
        assert dcs.max_legendre_order(self._Section(count="oops")) == 0

    def test_agrees_with_what_the_reconstruction_consumes(self):
        # The order reported must be enough to reconstruct every coefficient:
        # feeding it back as max_order must not drop a row.
        rows = [[0.1] * 3, [0.2] * 7]
        order = dcs.max_legendre_order(self._Section(rows=rows))
        wire = {str(l): [0.1, 0.2] for l in range(1, 8)}
        assert dcs.coefficients_at_energies([1.0, 2.0], wire, [1.0], max_order=order).shape[0] == 7


class TestLegendreProvenance:
    """What a section can *show* is not what the file stores.

    ENDF lets an evaluation tabulate f(mu) instead of expanding it, and a
    viewer that reads only the stored order shows such a section as isotropic
    — which is what the app did to JEFF-4.0 U-235 elastic, a distribution with
    real angular content out to l ~ 7.
    """

    class _Section:
        def __init__(self, ltt, rows=None, legendre_energies=None):
            self.ltt = ltt
            if rows is not None:
                self.legendre_coefficients = rows
            if legendre_energies is not None:
                self.legendre_energies = legendre_energies

    def test_stored_legendre_reports_what_it_stores(self):
        p = dcs.legendre_provenance(self._Section(ltt=1, rows=[[0.1] * 38]))
        assert (p.kind, p.stored_max_order, p.max_order) == ("legendre", 38, 38)
        assert p.projected == "none" and not p.is_projected

    def test_tabulated_stores_nothing_and_is_still_showable(self):
        p = dcs.legendre_provenance(self._Section(ltt=2, rows=[]))
        assert p.kind == "tabulated"
        assert p.stored_max_order == 0
        assert p.max_order == dcs.DEFAULT_PROJECTION_ORDER
        assert p.projected == "all" and p.is_projected

    def test_the_projection_order_is_the_caller_s_choice(self):
        p = dcs.legendre_provenance(self._Section(ltt=2), projection_order=20)
        assert p.max_order == 20

    def test_mixed_carries_the_energy_where_it_switches(self):
        p = dcs.legendre_provenance(
            self._Section(ltt=3, rows=[[0.1] * 6], legendre_energies=[1e-5, 1e6])
        )
        assert p.kind == "mixed"
        assert p.stored_max_order == 6
        # Stored below the boundary, projected above it, so the orders on offer
        # are whichever side reaches further.
        assert p.max_order == max(6, dcs.DEFAULT_PROJECTION_ORDER)
        assert p.projected == "above_boundary"
        assert p.boundary_energy == 1e6

    def test_isotropic_needs_no_projection(self):
        p = dcs.legendre_provenance(self._Section(ltt=0))
        assert (p.kind, p.max_order, p.projected) == ("isotropic", 0, "none")
        assert not p.is_projected

    def test_a_section_without_an_ltt_is_read_as_far_as_it_goes(self):
        assert dcs.legendre_provenance(object()).max_order == 0


# --- explicit-width bins ----------------------------------------------------


def test_bin_edges_for_width_relative_is_centred():
    lo, hi = dcs.bin_edges_for_width(1e6, mode="relative", relative_width=0.02)
    assert lo == pytest.approx(0.99e6)
    assert hi == pytest.approx(1.01e6)
    assert 0.5 * (lo + hi) == pytest.approx(1e6)


def test_bin_edges_for_width_tof_matches_the_resolution():
    """The TOF window is the folding width, so the two modes are comparable."""
    tof = dcs.TofResolution()
    sigma_ev = tof.sigma_e_mev(1.0) * 1e6
    lo, hi = dcs.bin_edges_for_width(1e6, mode="tof", tof=tof, n_sigma=1.0)
    assert hi - 1e6 == pytest.approx(sigma_ev)
    assert 1e6 - lo == pytest.approx(sigma_ev)


def test_bin_edges_for_width_scales_with_n_sigma():
    one = dcs.bin_edges_for_width(1e6, mode="tof", n_sigma=1.0)
    three = dcs.bin_edges_for_width(1e6, mode="tof", n_sigma=3.0)
    assert (three[1] - three[0]) == pytest.approx(3.0 * (one[1] - one[0]))


def test_bin_edges_for_width_refuses_the_grid_mode():
    """Silently substituting a different window would be worse than failing."""
    with pytest.raises(ValueError, match="bin_edges_for_energy"):
        dcs.bin_edges_for_width(1e6, mode="mf4grid")


def test_bin_edges_for_width_clamps_below_zero():
    lo, hi = dcs.bin_edges_for_width(1.0, mode="relative", relative_width=10.0)
    assert lo == 0.0
    assert hi > 1.0


# --- readings of a_l(E) -----------------------------------------------------


def _smooth_coefficients(n=600):
    """A two-order set of coefficients that varies smoothly with energy."""
    energies = np.logspace(0.0, 7.0, n)
    a1 = 0.30 + 0.05 * np.log10(energies)
    a2 = 0.10 - 0.01 * np.log10(energies)
    return energies, np.vstack([a1, a2])


def test_coefficients_folded_is_exact_on_a_linear_coefficient():
    """Folding a linear function returns its value at the kernel centroid.

    To 1e-6 and not to machine precision: the fold is a trapezoid rule on the
    table's own points (Gauss-Hermite, exact here, until September 2026), and
    unevenly spaced nodes leave the Gaussian's curvature inside an interval,
    ~1e-7 of the value. That is the price of a rule that does not miss the
    structure of a real cross section by tens of percent.
    """
    energies = np.linspace(1e5, 1e7, 400)
    coefficients = np.vstack([2.0 + 3e-7 * energies])
    got = dcs.coefficients_folded(
        energies, coefficients, np.array([5e6]), dcs.TofResolution()
    )
    assert got[0, 0] == pytest.approx(2.0 + 3e-7 * 5e6, rel=1e-6)


def test_coefficients_folded_returns_a_constant_unchanged():
    energies = np.logspace(0.0, 7.0, 300)
    coefficients = np.vstack([np.full_like(energies, 0.42)])
    got = dcs.coefficients_folded(
        energies, coefficients, np.array([1e4, 1e6]), dcs.TofResolution()
    )
    assert got == pytest.approx(0.42)


def test_coefficients_bin_averaged_matches_sigma_bin_averaged_row_by_row():
    """The angular average is the same quadrature, applied per order."""
    energies, coefficients = _smooth_coefficients()
    edges = [(9.0e5, 1.1e6), (4.0e6, 6.0e6)]
    got = dcs.coefficients_bin_averaged(energies, coefficients, edges)
    for i, row in enumerate(coefficients):
        for j, (lo, hi) in enumerate(edges):
            assert got[i, j] == pytest.approx(
                dcs.sigma_bin_averaged(energies, row, lo, hi)
            )


def test_resolve_coefficients_dispatches_like_resolve_sigma():
    energies, coefficients = _smooth_coefficients()
    query = np.array([1e6])
    tof = dcs.TofResolution()
    edges = [(9.0e5, 1.1e6)]

    nominal = dcs.resolve_coefficients(energies, coefficients, query)
    assert nominal == pytest.approx(
        dcs.coefficients_at_energies(energies, coefficients, query)
    )
    assert dcs.resolve_coefficients(
        energies, coefficients, query, mode="folded", tof=tof
    ) == pytest.approx(dcs.coefficients_folded(energies, coefficients, query, tof))
    assert dcs.resolve_coefficients(
        energies, coefficients, query, mode="binavg", bin_edges=edges
    ) == pytest.approx(dcs.coefficients_bin_averaged(energies, coefficients, edges))


def test_resolve_coefficients_falls_back_rather_than_raising():
    """A mode with its inputs missing must not put a hole in the curve."""
    energies, coefficients = _smooth_coefficients()
    query = np.array([1e6])
    nominal = dcs.resolve_coefficients(energies, coefficients, query)
    assert dcs.resolve_coefficients(
        energies, coefficients, query, mode="folded", tof=None
    ) == pytest.approx(nominal)
    assert dcs.resolve_coefficients(
        energies, coefficients, query, mode="binavg", bin_edges=None
    ) == pytest.approx(nominal)


def test_the_four_readings_are_independent():
    """sigma and a_l are chosen separately, giving the four documented cases."""
    energies, coefficients = _smooth_coefficients()
    xs = 3.0 + 2e-7 * energies
    query = np.array([2e6])
    tof = dcs.TofResolution()

    sig_nom = float(np.atleast_1d(dcs.resolve_sigma(energies, xs, query))[0])
    sig_fold = float(np.atleast_1d(
        dcs.resolve_sigma(energies, xs, query, mode="folded", tof=tof))[0])
    a_nom = dcs.resolve_coefficients(energies, coefficients, query)[:, 0]
    a_fold = dcs.resolve_coefficients(
        energies, coefficients, query, mode="folded", tof=tof)[:, 0]

    mu = np.array([-0.5, 0.0, 0.5])
    cases = {
        "nominal": dcs.angular_pdf(mu, a_nom) * sig_nom,
        "sigma_only": dcs.angular_pdf(mu, a_nom) * sig_fold,
        "shape_only": dcs.angular_pdf(mu, a_fold) * sig_nom,
        "both": dcs.angular_pdf(mu, a_fold) * sig_fold,
    }
    # The factor average is the product of the two folds, by construction —
    # this is the property that makes the modes composable.
    assert cases["both"] == pytest.approx(
        cases["sigma_only"] * cases["shape_only"] / cases["nominal"]
    )


# ─── The sigma-weighted fold ────────────────────────────────────────────────

class TestSigmaWeightedFold:
    """:func:`dcs.coefficients_sigma_weighted_folded` against closed forms."""

    TOF = dcs.TofResolution(flight_path_m=27.037, delta_t_ns=5.0)
    E0 = 1.3e6

    def _grid(self):
        return np.linspace(1.2e6, 1.4e6, 401)

    def test_weights_are_a_normalised_gaussian(self):
        """Exact for the lin-lin interpolant on the nodes, not for a smooth
        function: (E - E0)^2 tabulated every h = 500 eV is a polygon whose
        Gaussian average is s^2 + h^2/6, and that is what the weights give."""
        s, h = 3.0e3, 500.0
        nodes, w = dcs.resolution_fold_nodes(self.E0, s, [self._grid()])
        assert w.sum() == pytest.approx(1.0)
        assert nodes @ w == pytest.approx(self.E0, rel=1e-9)
        assert ((nodes - self.E0) ** 2) @ w == pytest.approx(s * s + h * h / 6, rel=1e-6)

    def test_every_data_point_in_the_window_is_a_node(self):
        grid = self._grid()
        s = 3.0e3
        nodes, _ = dcs.resolution_fold_nodes(self.E0, s, [grid])
        inside = grid[np.abs(grid - self.E0) < 5 * s]
        assert np.isin(inside, nodes).all()

    def test_delta_kernel_is_one_node(self):
        nodes, w = dcs.resolution_fold_nodes(self.E0, 0.0, [self._grid()])
        assert nodes.tolist() == [self.E0] and w.tolist() == [1.0]

    def test_flat_sigma_reduces_to_the_unweighted_fold(self):
        grid = self._grid()
        a1 = 0.1 + 0.3 * np.sin((grid - grid[0]) / 5e3)
        a_eff, s_avg = dcs.coefficients_sigma_weighted_folded(
            grid, {1: a1}, grid, np.full_like(grid, 2.5), self.E0, self.TOF,
        )
        nodes, w = dcs.resolution_fold_nodes(
            self.E0, self.TOF.sigma_e_mev(self.E0 / 1e6) * 1e6, [grid, grid],
        )
        assert s_avg == pytest.approx(2.5)
        assert a_eff[0] == pytest.approx(np.interp(nodes, grid, a1) @ w, rel=1e-12)

    def test_the_shape_follows_the_counts(self):
        # sigma is a narrow spike where a_1 = +0.8, flat and small elsewhere
        # where a_1 = -0.8: almost every count comes from the spike, so the
        # measured shape is the spike's.
        grid = self._grid()
        near = np.abs(grid - self.E0) < 1.0e3
        sigma = np.where(near, 100.0, 0.01)
        a1 = np.where(near, 0.8, -0.8)
        a_eff, _ = dcs.coefficients_sigma_weighted_folded(
            grid, {1: a1}, grid, sigma, self.E0, self.TOF,
        )
        unweighted = dcs.coefficients_folded(grid, a1[None, :], [self.E0], self.TOF)[0, 0]
        # The spike's edges are linear ramps in the table, so a little of the
        # a_1 = -0.8 side is mixed in; the unweighted fold is dominated by it.
        assert a_eff[0] > 0.6
        assert unweighted < 0.0

    def test_sigma_average_matches_a_dense_integral(self):
        rng = np.random.default_rng(7)
        grid = np.sort(rng.uniform(1.25e6, 1.35e6, 3000))
        sigma = 1.0 + 4.0 * rng.random(grid.size)  # structure finer than the kernel
        _, s_avg = dcs.coefficients_sigma_weighted_folded(
            grid, {1: np.zeros_like(grid)}, grid, sigma, self.E0, self.TOF,
        )
        s = self.TOF.sigma_e_mev(self.E0 / 1e6) * 1e6
        x = np.linspace(self.E0 - 6 * s, self.E0 + 6 * s, 400001)
        g = np.exp(-0.5 * ((x - self.E0) / s) ** 2)
        assert s_avg == pytest.approx((np.interp(x, grid, sigma) @ g) / g.sum(), rel=2e-3)


class TestDsigmaVsEnergyProductFold:
    """``differential_xs_vs_energy`` averages the product, and its grid."""

    TOF = dcs.TofResolution(flight_path_m=27.037, delta_t_ns=5.0)

    def _evaluation(self):
        rng = np.random.default_rng(11)
        mf4 = np.linspace(1.0e6, 1.6e6, 61)
        a1 = 0.2 + 0.4 * np.sin((mf4 - mf4[0]) / 4e4)
        a2 = 0.05 * np.cos((mf4 - mf4[0]) / 7e4)
        xs_grid = np.sort(rng.uniform(0.9e6, 1.7e6, 4000))
        xs = 2.0 + 3.0 * rng.random(xs_grid.size)
        return mf4, {1: a1, 2: a2}, xs_grid, xs

    def test_each_point_is_the_fixed_energy_product_fold_at_that_cosine(self):
        mf4, coeffs, xs_grid, xs = self._evaluation()
        query = np.array([1.1e6, 1.27e6, 1.45e6])
        out = dcs.differential_xs_vs_energy(
            energies_ev=mf4, coefficients=coeffs, mu=0.3, native_frame="cm", mu_frame="cm",
            xs_energies_ev=xs_grid, xs_values=xs, xs_mode="folded", tof=self.TOF,
            query_energies_ev=query,
        )
        for i, e0 in enumerate(query):
            a_eff, s_avg = dcs.coefficients_sigma_weighted_folded(
                mf4, coeffs, xs_grid, xs, e0, self.TOF,
            )
            expected = dcs.angular_pdf(np.array([0.3]), a_eff)[0] * s_avg / (2 * np.pi)
            assert out["values"][i] == pytest.approx(expected, rel=1e-12)
            assert out["sigma"][i] == pytest.approx(s_avg, rel=1e-12)

    def test_constant_shape_and_flat_sigma_fold_to_themselves(self):
        mf4 = np.linspace(1.0e6, 1.6e6, 61)
        coeffs = {1: np.full(mf4.size, 0.25)}
        xs_grid = np.linspace(0.9e6, 1.7e6, 801)
        xs = np.full(xs_grid.size, 3.0)
        kwargs = dict(energies_ev=mf4, coefficients=coeffs, mu=-0.4, xs_energies_ev=xs_grid,
                      xs_values=xs, xs_mode="folded", tof=self.TOF, mu_frame="cm")
        out = dcs.differential_xs_vs_energy(**kwargs)
        expected = dcs.angular_pdf(np.array([-0.4]), [0.25])[0] * 3.0 / (2 * np.pi)
        np.testing.assert_allclose(out["values"], expected, rtol=1e-12)

    def test_the_jacobian_applies_to_the_product_too(self):
        mf4, coeffs, xs_grid, xs = self._evaluation()
        common = dict(energies_ev=mf4, coefficients=coeffs, xs_energies_ev=xs_grid,
                      xs_values=xs, xs_mode="folded", tof=self.TOF,
                      query_energies_ev=[1.3e6], native_frame="cm")
        alpha = dcs.frame_alpha(mass_number=56)
        lab = dcs.differential_xs_vs_energy(mu=0.5, mu_frame="lab", alpha=alpha, **common)
        cm = dcs.differential_xs_vs_energy(mu=lab["mu_native"], mu_frame="cm", **common)
        assert lab["values"][0] == pytest.approx(cm["values"][0] * lab["jacobian"], rel=1e-12)

    def test_nominal_grid_is_the_union_inside_the_mf4_range(self):
        mf4 = np.array([1.0, 10.0, 100.0])
        xs_grid = np.array([0.5, 2.0, 10.0, 50.0, 200.0])
        grid = dcs.dsigma_vs_energy_grid(xs_grid, mf4)
        assert grid.tolist() == [1.0, 2.0, 10.0, 50.0, 100.0]

    def test_folded_grid_keeps_a_quarter_kernel_between_points(self):
        mf4 = np.linspace(1.0e6, 2.0e6, 11)
        xs_grid = np.linspace(1.0e6, 2.0e6, 200001)
        grid = dcs.dsigma_vs_energy_grid(xs_grid, mf4, tof=self.TOF)
        assert grid[0] == 1.0e6 and grid[-1] == 2.0e6
        gaps = np.diff(grid[:-1])
        quarter = self.TOF.sigma_e_mev(grid[:-2] / 1e6) * 1e6 / 4
        assert (gaps >= quarter).all()
        # and never much more than that where the table is dense
        assert (gaps <= quarter + 2 * (xs_grid[1] - xs_grid[0])).all()


class TestProductReadings:
    """``coefficients_sigma_weighted`` for every reading, against closed forms."""

    def test_bin_average_of_a_flat_product_is_itself(self):
        grid = np.linspace(1e6, 2e6, 101)
        a, s = dcs.coefficients_sigma_weighted(
            grid, {1: np.full(grid.size, 0.3)}, grid, np.full(grid.size, 4.0), 1.5e6,
            mode="binavg", bin_edges=(1.4e6, 1.6e6),
        )
        assert s == pytest.approx(4.0) and a[0] == pytest.approx(0.3)

    def test_bin_average_weights_by_lethargy_and_by_sigma(self):
        grid = np.linspace(1e6, 2e6, 2001)
        sigma = np.where(grid < 1.5e6, 1.0, 9.0)
        a1 = np.where(grid < 1.5e6, -0.5, 0.5)
        a, s = dcs.coefficients_sigma_weighted(
            grid, {1: a1}, grid, sigma, 1.5e6, mode="binavg", bin_edges=(1.2e6, 1.8e6),
        )
        x = np.linspace(1.2e6, 1.8e6, 600001)
        w = 1 / x
        sx = np.where(x < 1.5e6, 1.0, 9.0)
        ax = np.where(x < 1.5e6, -0.5, 0.5)
        assert s == pytest.approx((sx * w).sum() / w.sum(), rel=2e-3)
        assert a[0] == pytest.approx((sx * ax * w).sum() / (sx * w).sum(), rel=5e-3)

    def test_nominal_is_the_file_at_the_energy(self):
        grid = np.linspace(1e6, 2e6, 11)
        a1 = np.linspace(0.0, 1.0, 11)
        a, s = dcs.coefficients_sigma_weighted(
            grid, {1: a1}, grid, np.linspace(1.0, 2.0, 11), 1.5e6, mode="nominal",
        )
        assert a[0] == pytest.approx(0.5) and s == pytest.approx(1.5)

    def test_the_folded_wrapper_is_the_folded_reading(self):
        grid = np.linspace(1.2e6, 1.4e6, 401)
        a1 = 0.1 + 0.3 * np.sin((grid - grid[0]) / 5e3)
        sigma = 1.0 + np.cos((grid - grid[0]) / 3e3) ** 2
        tof = dcs.TofResolution(27.037, 5.0)
        old = dcs.coefficients_sigma_weighted_folded(grid, {1: a1}, grid, sigma, 1.3e6, tof)
        new = dcs.coefficients_sigma_weighted(grid, {1: a1}, grid, sigma, 1.3e6, mode="folded", tof=tof)
        np.testing.assert_allclose(old[0], new[0], rtol=1e-14)
        assert old[1] == pytest.approx(new[1], rel=1e-14)

    def test_resolve_coefficients_warns_off_nominal(self):
        grid = np.linspace(1e6, 2e6, 11)
        with pytest.warns(DeprecationWarning):
            dcs.resolve_coefficients(grid, np.zeros((1, 11)), [1.5e6], mode="folded",
                                     tof=dcs.TofResolution())


class TestRoundDetector:
    """The average over a round detector face, given by its full angle."""

    ENERGIES = np.array([1.0e6, 1.4e6, 2.0e6, 3.0e6])
    COEFFS = {1: [0.2, 0.35, 0.3, 0.5], 2: [0.1, 0.05, 0.2, 0.3], 3: [0.0, -0.04, 0.05, 0.1],
              4: [0.0, 0.01, 0.02, 0.06]}
    XS_E = np.linspace(0.9e6, 3.1e6, 400)
    XS = 2.0 + np.sin(XS_E / 2.3e4)
    ALPHA = 1.0 / 55.454

    def _sweep(self, mu, **kw):
        args = dict(energies_ev=self.ENERGIES, coefficients=self.COEFFS, mu=mu,
                    xs_energies_ev=self.XS_E, xs_values=self.XS, alpha=self.ALPHA)
        return dcs.differential_xs_vs_energy(**{**args, **kw})

    @pytest.mark.parametrize("full", [1.0, 10.44, 36.0])
    @pytest.mark.parametrize("theta", [0.0, 3.0, 62.0, 178.0])
    def test_a_legendre_polynomial_is_damped_by_its_average_over_the_cap(self, full, theta):
        # Funk-Hecke: the average of P_l over a cap is P_l at its centre times the
        # average of P_l over the same cap at the pole, which is closed-form.
        mu, edge = np.cos(np.radians(theta)), np.cos(np.radians(full / 2))
        cosines, weights = dcs.detector_cosines(mu, full)
        assert weights.sum() == pytest.approx(1.0, rel=1e-14)
        centre, at_edge = dcs.legendre_basis([mu], 13)[:, 0], dcs.legendre_basis([edge], 13)[:, 0]
        cancellation = max(1e-12, 1e-14 / (1 - edge))
        got = dcs.legendre_basis(cosines, 12) @ weights
        for order in range(1, 12):
            damping = (at_edge[order - 1] - at_edge[order + 1]) / ((2 * order + 1) * (1 - edge))
            assert got[order] == pytest.approx(centre[order] * damping, abs=cancellation)

    @pytest.mark.parametrize("theta", [16.2, 62.0, 135.0])
    def test_it_is_the_circular_detector_of_the_forward_operator(self, theta):
        from kika.nuclear_data.forward import CircularDetector

        mu, full = np.cos(np.radians(theta)), 10.44
        face = CircularDetector(np.tan(np.radians(full / 2)), 1.0)
        mine, theirs = dcs.detector_cosines(mu, full), face.cosines(mu)
        coeffs = [0.6, 0.4, 0.3, 0.2, 0.1, 0.05]
        assert (mine[1] @ dcs.angular_pdf(mine[0], coeffs)
                == pytest.approx(theirs[1] @ dcs.angular_pdf(theirs[0], coeffs), rel=1e-5))

    @pytest.mark.parametrize("none", [None, 0, 0.0])
    @pytest.mark.parametrize("mode", ["nominal", "binavg", "folded"])
    def test_without_an_angle_nothing_moves_by_a_bit(self, none, mode):
        kw = dict(xs_mode=mode, tof=dcs.TofResolution(27.037, 10.0))
        before, after = self._sweep(0.3, **kw), self._sweep(0.3, detector_full_angle_deg=none, **kw)
        assert np.array_equal(before["values"], after["values"])
        curve = dcs.angular_pdf(MU, [0.3, 0.1])
        assert np.array_equal(dcs.detector_average(MU, curve, none), curve)

    @pytest.mark.parametrize("mode", ["nominal", "folded"])
    def test_the_sweep_is_the_average_of_the_sweeps_at_each_angle(self, mode):
        kw = dict(xs_mode=mode, tof=dcs.TofResolution(27.037, 10.0))
        cosines, weights = dcs.detector_cosines(0.3, 12.0)
        want = sum(w * self._sweep(c, **kw)["values"] for c, w in zip(cosines, weights))
        got = self._sweep(0.3, detector_full_angle_deg=12.0, **kw)
        assert got["values"] == pytest.approx(want, rel=1e-12)
        assert np.max(np.abs(got["values"] / self._sweep(0.3, **kw)["values"] - 1)) > 1e-3

    def test_the_detector_is_in_the_laboratory_whatever_the_frame_drawn(self):
        mu_cm = 0.3
        mu_lab = float(dcs.cos_lab_from_cos_cm(mu_cm, self.ALPHA))
        jacobian = float(dcs.jacobian_cm_to_lab(mu_cm, self.ALPHA))
        lab = self._sweep(mu_lab, detector_full_angle_deg=12.0)["values"]
        cm = self._sweep(mu_cm, mu_frame="cm", detector_full_angle_deg=12.0)["values"]
        assert cm == pytest.approx(lab / jacobian, rel=1e-12)

    def test_a_stored_distribution_is_averaged_like_its_expansion(self):
        table = np.array([self.COEFFS[k] for k in (1, 2, 3, 4)])

        def pdf_at(mu, energies):
            return [dcs.angular_pdf([mu], [np.interp(e, self.ENERGIES, row) for row in table])[0]
                    for e in energies]

        kw = dict(detector_full_angle_deg=12.0)
        assert (self._sweep(0.3, pdf_at_energies=pdf_at, **kw)["values"]
                == pytest.approx(self._sweep(0.3, **kw)["values"], rel=1e-12))

    def test_the_curve_against_angle_agrees_with_the_sweep(self):
        fine = np.linspace(-1.0, 1.0, 8001)
        pdf = dcs.angular_pdf(fine, [self.COEFFS[k][1] for k in (1, 2, 3, 4)])
        mu_lab, lab = dcs.transform_angular_curve(fine, pdf, self.ALPHA, "cm2lab")
        averaged = np.interp(0.3, mu_lab, dcs.detector_average(mu_lab, lab, 12.0))
        sweep = self._sweep(0.3, xs_energies_ev=None, xs_values=None, detector_full_angle_deg=12.0)
        assert averaged == pytest.approx(sweep["values"][1], rel=1e-6)

        cm = dcs.detector_average(fine, pdf, 12.0, frame="cm", alpha=self.ALPHA)
        mu_cm = float(dcs.cos_cm_from_cos_lab(0.3, self.ALPHA))
        assert (np.interp(mu_cm, fine, cm) * float(dcs.jacobian_cm_to_lab(mu_cm, self.ALPHA))
                == pytest.approx(averaged, rel=1e-6))

    def test_an_isotropic_curve_stays_flat_to_the_ends(self):
        assert dcs.detector_average(MU, np.full(MU.shape, 0.5), 20.0) == pytest.approx(0.5, rel=1e-14)

    def test_refusals(self):
        for full in (-1.0, 200.0):
            with pytest.raises(ValueError, match="full angle"):
                dcs.detector_cosines(0.3, full)
        with pytest.raises(ValueError, match="alpha"):
            self._sweep(0.3, alpha=0.0, detector_full_angle_deg=10.0)
        with pytest.raises(ValueError, match="alpha"):
            dcs.detector_average(MU, np.ones(MU.shape), 10.0, frame="cm")
        with pytest.raises(ValueError, match="alpha"):
            dcs.detector_average(MU, np.ones(MU.shape), 10.0, frame="cm", alpha=1.0009)
