"""The processing hands the Debye-Waller factor of the elastic law to the inelastic tables."""
from __future__ import annotations

from pathlib import Path

import pytest

import kika
from kika.hdf5 import thermal_processing
from kika.nuclear_data import model as m

TAPE = Path(kika.__file__).parent / "endf" / "tests" / "data" / "micro_tsl_sch4.endf"


class _Stop(Exception):
    pass


@pytest.mark.parametrize("crystal", [True, False])
def test_the_debye_waller_factor_reaches_the_inelastic_tables(monkeypatch, crystal):
    seen, law = {}, thermal_processing._law

    def fake(form, temperature, **kwargs):
        seen.update(kwargs, temperature=temperature)
        raise _Stop

    monkeypatch.setattr("kika.processing.thermal.inelasticTables", fake)
    if not crystal:
        monkeypatch.setattr(thermal_processing, "_declaresElastic", lambda path: False)
        monkeypatch.setattr(thermal_processing, "_law", lambda suite, kind: None if kind is m.IncoherentElastic else law(suite, kind))
    with pytest.raises(_Stop):
        thermal_processing.processThermal(TAPE, name="x", nuclides=["H1"])
    elastic = law(kika.read(str(TAPE), covariances=False), m.IncoherentElastic)
    assert seen["debyeWaller"] == (elastic.debyeWaller(seen["temperature"]) if crystal else None)
