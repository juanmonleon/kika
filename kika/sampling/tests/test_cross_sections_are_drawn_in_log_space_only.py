"""No sampler draws a cross section or nu-bar linearly, nor a covariance log space cannot give."""
from __future__ import annotations

import numpy as np
import pytest

from kika.sampling import joint_perturbation
from kika.sampling.ace_perturbation import perturb_ACE_files
from kika.sampling.ace_perturbation_separate import perturb_seprate_ACE_files
from kika.sampling.combined_perturbation import perturb_ENDF_PENDF_combined
from kika.sampling.core import draw_samples
from kika.sampling.errors import CovarianceFixError
from kika.sampling.multigroup_draw import draw_relative_factors
from kika.sampling.nubar_perturbation import perturb_nubar_files
from kika.sampling.pendf_perturbation import perturb_PENDF_files

IMPOSSIBLE = np.array([[2.0, -1.5, 0.0], [-1.5, 2.0, 0.0], [0.0, 0.0, 0.01]])
LAYOUT = dict(pairs=[(26056, 102)], stride=3, bins=[1.0, 2.0, 3.0, 4.0], verbose=False)


@pytest.mark.parametrize("call", [
    lambda out: perturb_ACE_files("a.ace", "c.cov", [], 1, space="linear", output_dir=out),
    lambda out: perturb_seprate_ACE_files(out, [300.0], [26056], "c.cov", [], 1,
                                          space="linear"),
    lambda out: perturb_PENDF_files("a.endf", [], 1, space="linear", output_dir=out),
    lambda out: perturb_nubar_files("a.endf", 1, space="linear", output_dir=out),
    lambda out: perturb_ENDF_PENDF_combined("a.endf", [], [], [1], 1, space_mf33="linear",
                                            generate_ace=False, output_dir=out),
], ids=["ace", "ace_separate", "pendf", "nubar", "combined"])
def test_a_sampler_refuses_linear_before_it_starts(call, tmp_path):
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="only be drawn in log space"):
        call(str(out))
    assert not out.exists()


def test_a_multigroup_draw_refuses_linear():
    with pytest.raises(ValueError, match="only be drawn in log space"):
        draw_relative_factors(np.eye(3) * 0.01, 4, space="linear", **LAYOUT)


def test_a_covariance_at_or_below_minus_one_is_refused_and_named():
    for draw in (
            lambda: draw_samples([("MT102", IMPOSSIBLE)], 4, space="log", returns="factors"),
            lambda: draw_relative_factors(IMPOSSIBLE, 4, key="MT102", **LAYOUT)):
        with pytest.raises(ValueError, match=r"MT102.*-1\.5 at row 0, column 1") as refused:
            draw()
        # What lets a run over several nuclides skip this one and go on.
        assert isinstance(refused.value, CovarianceFixError)


def test_a_row_the_multigroup_draw_drops_does_not_stop_it():
    matrix = np.diag([0.0, 0.01, 0.01])
    matrix[0, 1] = matrix[1, 0] = -2.0
    factors, info = draw_relative_factors(matrix, 4, seed=1, **LAYOUT)
    assert info["n_inert_dropped"] == 1 and np.all(factors[:, 0] == 1.0)


def test_the_joint_sampler_stops_at_a_cross_section_factor_below_zero(monkeypatch, tmp_path):
    index = {"n_sigma": 2, "n_a": 0, "cross_orders": [], "sigma_grid_ev": [1.0, 2.0, 3.0]}
    block = [("joint", np.diag([4.0, 4.0]))]
    monkeypatch.setattr(joint_perturbation, "load_or_build_joint", lambda *a, **k: (block, dict(index)))
    monkeypatch.setattr(joint_perturbation, "restrict_joint", lambda *a: (block, dict(index)))
    monkeypatch.setattr(joint_perturbation, "joint_report", lambda *a, **k: {})
    with pytest.raises(ValueError, match="not positive"):
        joint_perturbation.perturb_joint_mf33_mf34(
            "cov.endf", "base.endf", 32, which="mf33", generate_ace=False,
            output_dir=str(tmp_path), verbose_diagnostics=0)
