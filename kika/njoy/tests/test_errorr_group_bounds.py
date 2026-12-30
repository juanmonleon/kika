"""ERRORR reads group bounds with ign 1 and -1; 19 is NJOY's own ECCO 33-group structure since NJOY2012."""
import pytest

from kika.njoy.modules import errorr

BASE = {"nendf": -25, "npend": -22, "ngout": 0, "nout": 33, "matd": 1325, "iwt": 3, "tempin": 293.6}


@pytest.mark.parametrize("ign", [1, -1])
def test_the_bounds_are_written_where_njoy_reads_them(ign):
    lines = [str(line).strip() for line in errorr.generate({**BASE, "ign": ign, "egn": [1e-5, 1.0, 2e7]})]
    assert lines[-2] == "2 /"


def test_ecco33_takes_no_bounds():
    lines = [str(line) for line in errorr.generate({**BASE, "ign": 19})]
    assert len(lines) == len(errorr.generate({**BASE, "ign": 3})) and not any("NGN" in line for line in lines)
