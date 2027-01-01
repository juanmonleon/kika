import numpy as np
import pytest

from kika.UQ.alignment import (
    AlignmentError,
    MissingCovarianceError,
    ParameterKey,
    align_sensitivity_covariance,
)
from kika.UQ.sandwich import _interval, sandwich_uncertainty_propagation
from kika.UQ.similarity import similarity_ck
from kika.cov.cross_section_covariance import CrossSectionCovariance
from kika.sensitivities.profile import SensitivityProfile, SensitivityReaction
from kika.sensitivities.sdf import SDFData, SDFReactionData


GRID_MEV = np.array([1.0e-6, 1.0e-3, 1.0])


def profile(*reactions, unit="MeV", grid=GRID_MEV, label="case"):
    return SensitivityProfile(
        energy_grid=np.asarray(grid),
        energy_unit=unit,
        reactions=tuple(
            SensitivityReaction(z, mt, np.asarray(s), np.asarray(e))
            for z, mt, s, e in reactions
        ),
        response=1.0,
        response_uncertainty=1.0e-4,
        label=label,
    )


def covariance(*blocks, relative=True, unit="MeV", grid=GRID_MEV):
    cov = CrossSectionCovariance(
        num_groups=len(grid) - 1,
        energy_grid=list(grid),
        energy_unit=unit,
    )
    for row, col, matrix in blocks:
        cov.add_matrix(*row, *col, np.asarray(matrix), is_relative=relative)
    return cov


def test_neutral_profile_validation_and_sdf_adapter():
    with pytest.raises(ValueError, match="duplicate"):
        SensitivityProfile(
            energy_grid=GRID_MEV,
            reactions=(
                SensitivityReaction(26056, 2, [1.0, 2.0], [0.1, 0.2]),
                SensitivityReaction(26056, 2, [3.0, 4.0], [0.3, 0.4]),
            ),
        )

    sdf = SDFData(
        title="descending", energy="test", pert_energies=[2.0, 1.0, 0.0],
        r0=1.0, e0=0.01,
        data=[
            SDFReactionData(26056, 2, [10.0, 20.0], [1.0, 2.0]),
            SDFReactionData(92235, 18, [30.0, 40.0], [3.0, 4.0], unit=1),
        ],
    )
    neutral = sdf.to_sensitivity_profile()
    np.testing.assert_allclose(neutral.energy_grid, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(neutral.reactions[0].sensitivity, [20.0, 10.0])
    np.testing.assert_allclose(neutral.reactions[0].uncertainty, [2.0, 1.0])
    assert len(neutral.reactions) == 1


def test_union_alignment_is_deterministic_and_records_inserted_zeros():
    a = profile((92235, 18, [1.0, 2.0], [0.1, 0.2]), label="a")
    b = profile(
        (26056, 2, [3.0, 4.0], [0.3, 0.4]),
        (92235, 18, [5.0, 6.0], [0.5, 0.6]),
        label="b",
    )
    cov = covariance(
        ((26056, 2), (26056, 2), np.eye(2)),
        ((92235, 18), (92235, 18), 2.0 * np.eye(2)),
    )

    result = align_sensitivity_covariance([a, b], cov)

    assert result.parameter_keys == (
        ParameterKey("xs", 26056, 2),
        ParameterKey("xs", 92235, 18),
    )
    np.testing.assert_allclose(result.sensitivity_vectors[0], [0.0, 0.0, 1.0, 2.0])
    assert result.report.zeros_inserted[0] == [ParameterKey("xs", 26056, 2)]
    assert result.report.zero_covariance_blocks == [
        (ParameterKey("xs", 26056, 2), ParameterKey("xs", 92235, 18))
    ]
    assert [(entry.key, entry.group) for entry in result.index] == [
        (ParameterKey("xs", 26056, 2), 0),
        (ParameterKey("xs", 26056, 2), 1),
        (ParameterKey("xs", 92235, 18), 0),
        (ParameterKey("xs", 92235, 18), 1),
    ]


def test_energy_units_are_explicit_and_partial_grid_fails():
    p = profile((92235, 18, [1.0, 2.0], [0.0, 0.0]))
    cov = covariance(
        ((92235, 18), (92235, 18), np.eye(2)),
        unit="eV",
        grid=GRID_MEV * 1.0e6,
    )
    result = align_sensitivity_covariance([p], cov)
    assert result.covariance.shape == (2, 2)
    assert any("energy grid converted from eV to MeV" in note for note in result.report.assumptions)

    cov.energy_grid[-1] *= 0.9
    with pytest.raises(AlignmentError, match="explicitly condense"):
        align_sensitivity_covariance([p], cov)


def test_absolute_covariance_is_converted_with_cross_sections():
    p = profile((92235, 18, [1.0, 2.0], [0.0, 0.0]))
    cov = covariance(
        ((92235, 18), (92235, 18), np.diag([4.0, 36.0])),
        relative=False,
    )
    cov.cross_sections[(92235, 18)] = np.array([2.0, 3.0])

    result = align_sensitivity_covariance([p], cov)
    np.testing.assert_allclose(result.covariance, np.diag([1.0, 4.0]))
    assert any("converted from absolute" in note for note in result.report.assumptions)

    cov.cross_sections.clear()
    with pytest.raises(AlignmentError, match="requires row and column cross sections"):
        align_sensitivity_covariance([p], cov)


def test_unmarked_covariance_is_relative_and_reported():
    p = profile((92235, 18, [1.0, 2.0], [0.0, 0.0]))
    cov = CrossSectionCovariance(num_groups=2, energy_grid=list(GRID_MEV), energy_unit="MeV")
    cov.isotope_rows.append(92235)
    cov.reaction_rows.append(18)
    cov.isotope_cols.append(92235)
    cov.reaction_cols.append(18)
    cov.matrices.append(np.eye(2))

    result = align_sensitivity_covariance([p], cov)
    assert "treated as relative" in result.report.assumptions[0]


@pytest.mark.parametrize(
    "source,target",
    [((4309, 2), (4009, 2)), ((1901, 2), (1001, 2)), ((6312, 2), (6000, 2)),
     ((92235, 101), (92235, 102)), ((92235, -2), (92235, 101))],
)
def test_tsurfer_aliases_are_explicit(source, target):
    p = profile((source[0], source[1], [1.0, 2.0], [0.0, 0.0]))
    cov = covariance((target, target, np.eye(2)))

    with pytest.raises(MissingCovarianceError):
        align_sensitivity_covariance([p], cov)
    result = align_sensitivity_covariance([p], cov, alias_policy="tsurfer")
    assert result.parameter_keys == (ParameterKey("xs", *target),)
    assert result.report.aliases[0].source == ParameterKey("xs", *source)


def test_missing_is_strict_and_drop_reports_coverage():
    p = profile(
        (26056, 2, [3.0, 0.0], [0.0, 0.0]),
        (92235, 18, [1.0, 0.0], [0.0, 0.0]),
    )
    cov = covariance(((92235, 18), (92235, 18), np.eye(2)))

    with pytest.raises(MissingCovarianceError, match='missing="drop"') as error:
        align_sensitivity_covariance([p], cov)
    assert error.value.report.missing_covariance == [ParameterKey("xs", 26056, 2)]

    result = align_sensitivity_covariance([p], cov, missing="drop")
    assert result.report.parameter_coverage == [0.5]
    assert result.report.sensitivity_coverage == [0.25]


def test_alias_collision_fails_loudly():
    p = profile(
        (4309, 2, [1.0, 0.0], [0.0, 0.0]),
        (4509, 2, [2.0, 0.0], [0.0, 0.0]),
    )
    cov = covariance(((4009, 2), (4009, 2), np.eye(2)))
    with pytest.raises(AlignmentError, match="alias collision"):
        align_sensitivity_covariance([p], cov, alias_policy="tsurfer")


def test_other_negative_mt_is_rejected():
    p = profile((92235, -3, [1.0, 0.0], [0.0, 0.0]))
    cov = covariance(((92235, 18), (92235, 18), np.eye(2)))
    with pytest.raises(AlignmentError, match="unsupported negative"):
        align_sensitivity_covariance([p], cov, alias_policy="tsurfer")


def test_exact_key_has_priority_over_tsurfer_fallback():
    p = profile((92235, 101, [1.0, 2.0], [0.0, 0.0]))
    cov = covariance(
        ((92235, 101), (92235, 101), np.eye(2)),
        ((92235, 102), (92235, 102), 2.0 * np.eye(2)),
    )
    result = align_sensitivity_covariance([p], cov, alias_policy="tsurfer")
    assert result.parameter_keys == (ParameterKey("xs", 92235, 101),)
    assert result.report.aliases == []


def test_exact_sensitivity_wins_over_competing_mt_alias():
    p = profile(
        (92235, 101, [10.0, 20.0], [1.0, 2.0]),
        (92235, 102, [1.0, 2.0], [0.1, 0.2]),
    )
    cov = covariance(((92235, 102), (92235, 102), np.eye(2)))

    result = align_sensitivity_covariance([p], cov, alias_policy="tsurfer")

    np.testing.assert_allclose(result.sensitivity_vectors[0], [1.0, 2.0])
    assert result.report.aliases == []
    assert result.report.policy_exclusions[0] == [ParameterKey("xs", 92235, 101)]
    assert any("preferred over" in note for note in result.report.assumptions)


def test_same_mt_bound_alias_wins_over_bound_mt_alias():
    p = profile(
        (1801, 101, [10.0, 20.0], [1.0, 2.0]),
        (1801, 102, [1.0, 2.0], [0.1, 0.2]),
    )
    cov = covariance(((1001, 102), (1001, 102), np.eye(2)))

    result = align_sensitivity_covariance([p], cov, alias_policy="tsurfer")

    np.testing.assert_allclose(result.sensitivity_vectors[0], [1.0, 2.0])
    assert result.report.aliases[0].source == ParameterKey("xs", 1801, 102)
    assert result.report.policy_exclusions[0] == [ParameterKey("xs", 1801, 101)]


def test_incompatible_duplicate_covariance_block_fails():
    p = profile((92235, 18, [1.0, 2.0], [0.0, 0.0]))
    first = covariance(((92235, 18), (92235, 18), np.eye(2)))
    second = covariance(((92235, 18), (92235, 18), 2.0 * np.eye(2)))
    with pytest.raises(AlignmentError, match="incompatible duplicate"):
        align_sensitivity_covariance([p], [first, second])


def test_float32_symmetry_noise_is_removed_and_reported():
    p = profile((92235, 18, [1.0, 2.0], [0.0, 0.0]))
    matrix = np.array([[1.0, 3.1388999e-4], [3.1390000e-4, 2.0]])
    cov = covariance(((92235, 18), (92235, 18), matrix))

    result = align_sensitivity_covariance([p], cov)

    np.testing.assert_array_equal(result.covariance, result.covariance.T)
    np.testing.assert_allclose(result.covariance[0, 1], 3.13894995e-4)
    assert any("float32 rounding tolerance" in note for note in result.report.assumptions)


def test_materially_asymmetric_diagonal_covariance_fails():
    p = profile((92235, 18, [1.0, 2.0], [0.0, 0.0]))
    cov = covariance(
        ((92235, 18), (92235, 18), np.array([[1.0, 0.25], [0.30, 2.0]]))
    )

    with pytest.raises(AlignmentError, match="asymmetric diagonal"):
        align_sensitivity_covariance([p], cov)


NOT_GIVEN_BELOW_1_KEV = ((26056, 2), (26056, 2), [[np.nan, np.nan], [np.nan, 0.04]])


def test_a_group_not_given_enters_as_zero_where_every_sensitivity_is_zero():
    aligned = align_sensitivity_covariance(
        [profile((26056, 2, [0.0, 0.5], [0.0, 0.1]))], covariance(NOT_GIVEN_BELOW_1_KEV))
    np.testing.assert_array_equal(aligned.covariance, [[0.0, 0.0], [0.0, 0.04]])
    assert any("not given" in note and "ZAID=26056 MT=2" in note for note in aligned.report.assumptions)


@pytest.mark.parametrize("sensitivity, uncertainty", [([1.0e-9, 0.5], [0.0, 0.1]), ([0.0, 0.5], [0.1, 0.1])])
def test_a_group_not_given_is_refused_where_it_would_count(sensitivity, uncertainty):
    with pytest.raises(AlignmentError, match="not given.*ZAID=26056 MT=2"):
        align_sensitivity_covariance(
            [profile((26056, 2, sensitivity, uncertainty))], covariance(NOT_GIVEN_BELOW_1_KEV))


NOT_GIVEN = np.full((2, 2), np.nan)
ELASTIC_AND_CAPTURE = profile((26056, 2, [1.0, 1.0], [0.0, 0.0]), (26056, 102, [0.0, -1.0], [0.0, 0.0]))


def test_a_pair_not_given_leaves_an_interval_for_the_uncertainty():
    given = covariance(((26056, 2), (26056, 2), np.full((2, 2), 0.01)), ((26056, 102), (26056, 102), 0.09 * np.eye(2)), ((26056, 2), (26056, 102), NOT_GIVEN))
    found = sandwich_uncertainty_propagation(ELASTIC_AND_CAPTURE, given, bootstrap=False)
    # Deviations of 0.2 and 0.3, with any correlation.
    assert found.relative_uncertainty == pytest.approx(np.sqrt(0.13)) and found.interval == pytest.approx((0.1, 0.5))
    assert not found.complete and "between 10.000% and 50.000%" in repr(found) and "ZAID=26056 MT=2 with ZAID=26056 MT=102" in repr(found)
    with pytest.raises(AlignmentError, match="not given"):
        similarity_ck(ELASTIC_AND_CAPTURE, ELASTIC_AND_CAPTURE, given)


def test_a_variance_not_given_leaves_no_upper_bound():
    found = sandwich_uncertainty_propagation(profile((26056, 2, [1.0, 1.0], [0.0, 0.0])), covariance(NOT_GIVEN_BELOW_1_KEV), bootstrap=False)
    assert found.relative_uncertainty == pytest.approx(0.2) and found.interval == (0.0, np.inf) and "no upper bound" in repr(found)


def test_all_given_is_an_interval_of_one_value_and_a_null_variance_is_told():
    found = sandwich_uncertainty_propagation(profile((26056, 2, [1.0, 1.0], [0.0, 0.0])), covariance(((26056, 2), (26056, 2), np.diag([0.0, 0.04]))), bootstrap=False)
    assert found.complete and found.interval == (found.relative_uncertainty,) * 2
    assert found.alignment_report.null_variance == [ParameterKey("xs", 26056, 2)]


@pytest.mark.parametrize("seed", range(20))
def test_the_interval_holds_every_covariance_that_completes_what_is_given(seed):
    random = np.random.default_rng(seed)
    root, sensitivity = random.normal(size=(9, random.integers(1, 10))), random.normal(size=9) * (random.random(9) > 0.2)
    true = root @ root.T
    lost = np.triu(random.random((9, 9)) < 0.3, 1)
    lost[3:6, 6:] = True
    lost |= lost.T
    given = np.where(lost, 0.4 * true, true)
    low, high = _interval(sensitivity, given, lost, 3)
    assert low * (1 - 1e-9) <= np.sqrt(sensitivity @ true @ sensitivity) <= high * (1 + 1e-9) < np.inf


def test_an_infinite_covariance_is_refused_whatever_the_sensitivity():
    with pytest.raises(AlignmentError, match="infinite"):
        align_sensitivity_covariance(
            [profile((26056, 2, [0.0, 0.5], [0.0, 0.1]))],
            covariance(((26056, 2), (26056, 2), [[np.inf, 0.0], [0.0, 0.04]])))


@pytest.mark.parametrize("metadata", [{"incident_energy": 1.0e6}, {"products": {18: (92236, 1)}}])
def test_a_spectrum_or_a_production_is_not_taken_for_the_cross_section(metadata):
    cov = covariance(((92235, 18), (92235, 18), np.eye(2)))
    cov.metadata.update(metadata)
    with pytest.raises(AlignmentError, match="not that of a cross section"):
        align_sensitivity_covariance([profile((92235, 18, [1.0, 1.0], [0.0, 0.0]))], cov)
