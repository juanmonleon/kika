"""The angular resolution EXFOR carries as ANG-RSL*, read as the full angle of the detector.

The fixtures are trimmed from real subentries, with the values the database holds.
"""

from __future__ import annotations

import pytest

from kika.exfor.database import _parse_x4data_json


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
