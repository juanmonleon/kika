"""An EN-RSL column with its own value on each row is paired with the energies."""
import pytest

from kika.exfor.database import _parse_x4data_json


def _parsed(energy, resolution):
    return _parse_x4data_json({"x4data": [
        {"fam": "EN", "cvar": "x1", "header": "EN", "units": "MEV", "basicUnits": "EV", "dat0": [], **energy},
        {"fam": "EN", "cvar": "dx1", "header": "EN-RSL-HW", "units": "MEV", "basicUnits": "EV", "ifComm": False,
         **resolution},
    ]})["energy_resolution"]


def test_each_energy_keeps_its_own_full_width():
    rec = _parsed({"dat1": [4e6, 3.5e6, 3.5e6]}, {"dat1": [2e5, 1.25e5, 1.25e5]})
    assert rec["fwhm_ev_by_energy"] == [[3.5e6, 2.5e5], [4e6, 4e5]]


def test_a_missing_width_drops_its_row_and_does_not_shift_the_others():
    rec = _parsed({"dat1": [2e6, 3e6, 4e6]}, {"dat1": [None, 1e5, 2e5]})
    assert rec["fwhm_ev_by_energy"] == [[3e6, 2e5], [4e6, 4e5]]


def test_a_relative_width_stays_a_fraction():
    rec = _parsed({"dat1": [2e6, 3e6]}, {"dat1": [1.0, 2.0], "units": "PER-CENT", "basicUnits": "PER-CENT"})
    assert [e for e, _ in rec["fwhm_fraction_by_energy"]] == [2e6, 3e6]
    assert [f for _, f in rec["fwhm_fraction_by_energy"]] == pytest.approx([0.02, 0.04])


def test_columns_compiled_in_base_units_have_no_converted_copy():
    rec = _parsed({"units": "EV", "dat0": [2e6, 3e6]}, {"units": "EV", "dat0": [1e5, 2e5]})
    assert rec["fwhm_ev_by_energy"] == [[2e6, 2e5], [3e6, 4e5]]


def test_a_common_width_or_unmatched_columns_give_no_table():
    assert "fwhm_ev_by_energy" not in _parsed({"dat1": [2e6]}, {"ifComm": True, "com1": 1e5})
    assert "fwhm_ev_by_energy" not in _parsed({"dat1": [2e6]}, {"dat1": [1e5, 2e5]})
