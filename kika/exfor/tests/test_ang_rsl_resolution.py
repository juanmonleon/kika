"""The angular resolution EXFOR carries as ANG-RSL*, read as the full angle of the detector.

The fixtures are trimmed from real subentries, with the values the database holds.
"""

from __future__ import annotations

import pytest

from kika.exfor.database import _parse_x4data_json, _read_angular_resolution


def _angles(dat0, header="ANG", fam="ANG", cvar="x2"):
    return {"fam": fam, "cvar": cvar, "header": header, "units": "ADEG",
            "basicUnits": "ADEG", "ifComm": False, "dat0": dat0}


def _width(header, *, com1=None, dat1=None, units="ADEG", basic="ADEG", fam="ANG", cvar="dx2"):
    return {"fam": fam, "cvar": cvar, "header": header, "units": units, "basicUnits": basic,
            "ifComm": dat1 is None, "com1": com1, "dat1": dat1}


@pytest.mark.parametrize("header,fam,cvar", [
    ("ANG-RSL", "ANG", "dx2"), ("ANG-RSl", "ANG", "zzz"), ("ANG-ERR", "ANG", "dx3"),
    ("ANG-ERR-D", "ANG", "dx2"), ("COS-RSL", "COS", "dx2"), ("+ANG-RSL", "ANG", "dx3"),
])
def test_a_width_does_not_replace_the_angles(header, fam, cvar):
    parsed = _parse_x4data_json({"x4data": [
        _angles([20.0, 25.0]), _width(header, dat1=[3.0, 3.0], fam=fam, cvar=cvar),
    ]})
    assert parsed["angles"] == [20.0, 25.0]
    assert parsed["angle_type"] == "ANG"


def test_a_bare_heading_is_a_full_angle_and_says_it_was_assumed():
    """11321005 (Hill 1958, Fe at 5 MeV)."""
    rec = _read_angular_resolution(_width("ANG-RSL", com1=10))
    assert rec["full_angle_deg"] == 10
    assert rec["assumed_full_angle"] and rec["convention"] == "unspecified"
    assert rec["full_angle_range_deg"] is None and rec["declared"] == "10 deg"


def test_a_half_width_doubles():
    """40042016 (Korzh 1968, Fe at 1.5 MeV)."""
    rec = _read_angular_resolution(_width("ANG-RSL-HW", com1=4))
    assert rec["full_angle_deg"] == 8
    assert not rec["assumed_full_angle"] and rec["declared"] == "4 deg"


def test_minutes_of_arc_come_converted():
    rec = _read_angular_resolution(_width("ANG-RSL", com1=0.5, units="AMIN"))
    assert rec["full_angle_deg"] == 0.5


def test_a_column_gives_its_median_over_the_points_and_its_ends():
    """40088004 (Leshchenko 1972) declares a width per point."""
    rec = _read_angular_resolution(_width("ANG-RSL", dat1=[3.5, 6, 6, None, 6, 5]))
    assert rec["full_angle_deg"] == 6
    assert rec["full_angle_range_deg"] == [3.5, 6]


def test_a_constant_column_is_one_angle():
    rec = _read_angular_resolution(_width("ANG-RSL", dat1=[10, 10, 10]))
    assert rec["full_angle_deg"] == 10 and rec["full_angle_range_deg"] is None


def test_a_percentage_has_no_full_angle():
    """20341003 (Tsukada 1961) declares 7 % as a half width."""
    rec = _read_angular_resolution(_width("ANG-RSL-HW", com1=7, units="PER-CENT", basic="PER-CENT"))
    assert rec["full_angle_deg"] is None and rec["declared"] == "7 %"


@pytest.mark.parametrize("header", ["ANG-ERR", "ANG-ERR-D", "+ANG-RSL", "ANG-RSL-DN", "COS-RSL", "ANG"])
def test_other_columns_are_not_a_resolution(header):
    assert _read_angular_resolution(_width(header, com1=3)) is None


def test_the_parser_keeps_it_beside_the_angles():
    """11519016 (Cox 1966) declares it twice, as ANG-RSL and ANG-RSl."""
    parsed = _parse_x4data_json({"x4data": [
        _angles([20.0, 25.0]), _width("ANG-RSL", com1=19), _width("ANG-RSl", com1=19),
    ]})
    assert parsed["angles"] == [20.0, 25.0]
    assert parsed["angular_resolution"]["full_angle_deg"] == 19
