"""The sensitivity to the spectrum of fission of a system whose importance is known, shared out between the ranges of its covariance."""
import numpy as np
import pytest

from kika.UQ.alignment import AlignmentError, MissingCovarianceError, ParameterKey, PreparedCovariance, _spectrum_keys, align_sensitivity_covariance
from kika.UQ.fission_spectrum import SpectrumRanges
from kika.UQ.sandwich import _interval, _with_whole_spectra
from kika.sensitivities.profile import SensitivityProfile, SensitivityReaction

GROUPS = 12
EDGES = np.geomspace(1e-5, 2e7, GROUPS + 1)
WHOLE = ParameterKey("xs", 92235, 1018)


class System:
    """Fissions in every group, three spectra, and an importance that changes by a factor of three."""

    def __init__(self, seed=1, constrained=True, cut=None):
        draw = np.random.default_rng(seed)
        self.chi = draw.dirichlet(np.linspace(.3, 4, GROUPS), size=3)
        self.importance = np.linspace(1, 3, GROUPS) * draw.uniform(.8, 1.2, GROUPS)
        self.made = draw.uniform(size=GROUPS)
        self.made /= self.made.sum()
        self.shares = np.eye(3)[np.repeat([0, 1, 2], [5, 4, 3])].astype(float)
        if cut is not None:
            self.shares[5] = [cut, 1 - cut, 0]
        self.born = self.made @ self.shares
        self.worth = self.chi @ self.importance
        whole = self.born @ self.worth
        self.neutrons = self.made * (self.shares @ self.worth) / whole
        self.spectrum = self.born @ self.chi
        self.sensitivity = self.spectrum * (self.importance / whole - constrained)
        self.absolute = []
        for chi in self.chi:
            root = .05 * chi * draw.normal(size=(4, GROUPS))
            root -= np.outer(root.sum(axis=1), chi)
            self.absolute.append(root.T @ root)
        self.relative = tuple(a / np.outer(c, c) for a, c in zip(self.absolute, self.chi))
        self.deviations = np.array([p * np.sqrt(self.importance @ a @ self.importance) / whole for p, a in zip(self.born, self.absolute)])

    def ranges(self, **changed):
        given = dict(limits=((1e-5, 1e3), (1e3, 1e5), (1e5, 2e7)), probabilities=self.chi, relative=self.relative, shares=self.shares, edges=EDGES)
        return SpectrumRanges(**{**given, **changed})

    def profile(self, *without):
        values = {452: self.neutrons, 1018: self.sensitivity}
        return SensitivityProfile(EDGES, [SensitivityReaction(92235, mt, v, .1 * abs(v)) for mt, v in values.items() if mt not in without],
                                  energy_unit="eV", response=1.0)


def prepared(ranges):
    own, unknown = _spectrum_keys(WHOLE, ranges), np.full((GROUPS,) * 2, np.nan)
    blocks = {(a, b): ranges.relative[i] if a == b else unknown for i, a in enumerate(own) for b in own}
    number = ParameterKey("xs", 92235, 452)
    blocks[number, number] = 1e-4 * np.eye(GROUPS)
    return PreparedCovariance(EDGES * 1e-6, blocks, spectra={WHOLE: ranges})


@pytest.mark.parametrize("constrained", [True, False])
@pytest.mark.parametrize("seed", range(5))
def test_the_neutrons_of_each_range_and_its_deviation_are_those_of_the_system(seed, constrained):
    system = System(seed, constrained)
    ranges = system.ranges()
    parts = ranges.parts(system.sensitivity, system.neutrons)
    np.testing.assert_allclose(parts.born, system.born, rtol=1e-9)
    np.testing.assert_allclose(parts.fractions.sum(axis=0), 1, rtol=1e-12)
    assert parts.outside == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(ranges.deviations(system.sensitivity, parts), system.deviations, rtol=1e-8)


def test_the_interval_goes_up_to_ranges_that_move_together():
    system = System()
    aligned = align_sensitivity_covariance([system.profile()], prepared_covariance=prepared(system.ranges()), not_given="mark", energy_rtol=1e-6)
    assert [k.label for k in aligned.parameter_keys] == [f"ZAID=92235 MT=1018 range {r}" for r in (1, 2, 3)] + ["ZAID=92235 MT=452"]
    of_number = 1e-4 * system.neutrons @ system.neutrons
    low, high = _interval(aligned.sensitivity_vectors[0], aligned.covariance, aligned.not_given, GROUPS)
    np.testing.assert_allclose(high ** 2, system.deviations.sum() ** 2 + of_number, rtol=1e-8)
    assert low == 0 or low < np.sqrt(np.sum(system.deviations ** 2) + of_number)
    whole = _with_whole_spectra(aligned)
    assert [k.mt for k in whole.parameter_keys] == [452, 1018]
    np.testing.assert_allclose(whole.sensitivity_vectors[0], np.r_[system.neutrons, system.sensitivity], rtol=1e-12)
    np.testing.assert_allclose(whole.sensitivity_uncertainties, .1 * abs(whole.sensitivity_vectors), rtol=1e-12)
    s = whole.sensitivity_vectors[0]
    np.testing.assert_allclose(s @ whole.covariance @ s, np.sum(system.deviations ** 2) + of_number, rtol=1e-8)


def test_a_group_in_two_ranges_says_what_it_leaves_open():
    system = System(cut=.3)
    ranges = system.ranges()
    parts = ranges.parts(system.sensitivity, system.neutrons)
    np.testing.assert_array_equal(ranges.cut, [5])
    # The sensitivity of a cut group is shared as its neutrons, not by what those of each range are worth.
    np.testing.assert_allclose(parts.born, system.born, rtol=.02)
    assert "are in more than one range" in ranges.note(system.sensitivity, system.neutrons, parts)
    assert "more than one range" not in System().ranges().note(System().sensitivity, System().neutrons, System().ranges().parts(System().sensitivity, System().neutrons))


def test_what_cannot_be_shared_is_said():
    system = System()
    given = prepared(system.ranges())
    with pytest.raises(MissingCovarianceError, match="no sensitivity to the neutrons per fission"):
        align_sensitivity_covariance([system.profile(452)], prepared_covariance=given, not_given="mark", energy_rtol=1e-6)
    for neutrons in (system.neutrons * np.r_[np.full(5, -1.0), np.ones(7)], 0 * system.neutrons):
        with pytest.raises(ValueError, match="how much each range"):
            system.ranges().parts(system.sensitivity, neutrons)
    with pytest.raises(ValueError, match="is not found"):
        system.ranges().parts(-50 * system.sensitivity, system.neutrons)
    with pytest.raises(AlignmentError, match="not given"):
        align_sensitivity_covariance([system.profile()], prepared_covariance=given, energy_rtol=1e-6)


def test_fissions_without_a_covariance_leave_no_upper_end():
    system = System()
    ranges = system.ranges(limits=((1e-5, 1e3), (1e3, 1e5)), probabilities=system.chi[:2], relative=system.relative[:2], shares=system.shares[:, :2])
    aligned = align_sensitivity_covariance([system.profile()], prepared_covariance=prepared(ranges), not_given="mark", energy_rtol=1e-6)
    assert _interval(aligned.sensitivity_vectors[0], aligned.covariance, aligned.not_given, GROUPS) == (0.0, np.inf)
    assert any("has no covariance" in text for text in aligned.report.assumptions)


def test_one_range_needs_no_neutrons():
    system = System()
    ranges = system.ranges(limits=((1e-5, 2e7),), probabilities=system.chi[:1], relative=system.relative[:1], shares=np.ones((GROUPS, 1)))
    parts = ranges.parts(system.sensitivity, None)
    np.testing.assert_array_equal(parts.fractions, np.ones((1, GROUPS)))
