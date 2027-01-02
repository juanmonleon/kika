"""Fractions as whole numbers: a ratio written with a few decimals is the simple one it rounds."""
import pytest

from kika.materials import Material


def _integers(*fractions):
    mat = Material(id=1)
    for symbol, fraction in zip(("H1", "O16", "C12", "U238"), fractions):
        mat.add_nuclide(symbol, fraction, "ao")
    return [n.fraction for n in mat.to_integer_fractions().nuclide.values()]


@pytest.mark.parametrize("fractions, expected", [
    ((2 / 3, 1 / 3), [2, 1]),
    ((0.666667, 0.333333), [2, 1]),
    ((0.6667, 0.3333), [2, 1]),
    ((0.285714, 0.142857, 0.571429), [2, 1, 4]),
    ((2.0, 1.0), [2, 1]),
])
def test_a_rounded_ratio_is_the_simple_one(fractions, expected):
    assert _integers(*fractions) == expected


@pytest.mark.parametrize("fractions, expected", [
    ((0.0314, 0.9686, 2.0), [157, 4843, 10000]),
    ((1.0001, 1.0), [10001, 10000]),
])
def test_what_no_simple_ratio_gives_keeps_its_digits(fractions, expected):
    assert _integers(*fractions) == expected
