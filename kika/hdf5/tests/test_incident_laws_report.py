"""What the report says of the laws between incident energies that a transport code reads another way."""
from pathlib import Path

import pytest

from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite
from kika.hdf5.processing import _sayIncidentLaws
from kika.nuclear_data.model import ConversionReport

DATA = Path(__file__).resolve().parents[2] / "endf/tests/data"


@pytest.mark.parametrize("tape, said", [
    ("micro_c12_mf6", ["1 photon(s) at a fixed outgoing energy and 1 other particle(s) by unit base"]),
    ("micro_u235_photons", ["1 photon(s) at a fixed outgoing energy"]),
    ("micro_pt190_photons", [])])
def test_linear_law_in_mf6_is_reported_with_the_way_it_is_read(tape, said):
    suite, _ = decodeReactionSuite(read_endf(str(DATA / f"{tape}.endf")))
    report = ConversionReport()
    _sayIncidentLaws(suite, ("n", "photon"), None, report)
    assert [text.split("there: ")[1] for text in report.approximations] == said
