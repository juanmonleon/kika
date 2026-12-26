"""A covariance row finds its resonance by energy and spin; the widths decide between several."""
import pytest

from kika.processing.resonances.parameter_matching import ListedResonance, UnmatchedResonanceError, match_resonances


def listed(state, energy, gn=1., gg=1.):
    return ListedResonance(state, energy, {"GN": gn, "GG": gg})


LEVELS = [listed(3., 10.), listed(2., 10.), listed(3., -4.), listed(3., 50., gn=2.), listed(3., 50.0002, gn=7.)]


def test_energy_and_spin_name_the_resonance_in_any_order():
    rows = [listed(-3., -4.00002), listed(2., 10.), listed(3., 10.00005)]
    assert match_resonances(rows, LEVELS).tolist() == [2, 1, 0]


def test_the_widths_decide_between_two_levels_of_one_energy():
    assert match_resonances([listed(3., 50.0001, gn=7.), listed(3., 50.0001, gn=2.)], LEVELS).tolist() == [4, 3]


def test_a_level_is_never_given_twice():
    rows = [listed(3., 50.0001, gn=2.), listed(3., 50.0001, gn=2.)]
    assert sorted(match_resonances(rows, LEVELS)) == [3, 4]
    with pytest.raises(UnmatchedResonanceError):
        match_resonances([listed(3., 10.), listed(3., 10.)], LEVELS)


def test_only_the_widths_both_list_are_compared():
    row = ListedResonance(3., 50.0001, {"GN": 7., "GF": 3.})
    assert match_resonances([row], LEVELS).tolist() == [4]


@pytest.mark.parametrize("missing", (listed(3., 10.0002), listed(4., 10.)))
def test_a_resonance_the_evaluation_does_not_have_is_refused_by_its_row(missing):
    with pytest.raises(UnmatchedResonanceError, match="1 of 2 resonances") as error:
        match_resonances([listed(3., 10.), missing], LEVELS)
    assert error.value.rows == (1,)
