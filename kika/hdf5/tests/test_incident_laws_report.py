"""What the report says of the laws between incident energies that a transport code reads another way."""
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite
from kika.hdf5.processing import _sayIncidentLaws, _tabulatedProduct
from kika.nuclear_data import model as m
from kika.nuclear_data.model import ConversionReport
from kika.processing.tabulation import TabulationOptions

DATA = Path(__file__).resolve().parents[2] / "endf/tests/data"


@pytest.mark.parametrize("tape, said", [
    ("micro_c12_mf6", ["1 photon(s) at a fixed outgoing energy and 1 other particle(s) by unit base"]),
    ("micro_u235_photons", []),
    ("micro_pt190_photons", [])])
def test_linear_law_in_mf6_is_reported_with_the_way_it_is_read(tape, said):
    suite, _ = decodeReactionSuite(read_endf(str(DATA / f"{tape}.endf")))
    report = ConversionReport()
    _sayIncidentLaws(suite, ("n", "photon"), None, report)
    assert [text.split("there: ")[1] for text in report.approximations] == said


@pytest.mark.parametrize("law", [1, 0, None])
def test_only_a_distribution_stated_in_mf6_reaches_the_tables_by_unit_base(law):
    tables = [m.XYs1d(xs=[0.0, high], ys=[1 / high, 1 / high], outerDomainValue=E) for E, high in ((1e7, 1e6), (2e7, 6e6))]
    product = m.Product(pid="n", label="n")
    product.distribution = m.Distribution()
    product.distribution["eval"] = m.Uncorrelated(angular=m.Isotropic2d(), energy=m.XYs2d(function1ds=tables),
                                                  productFrame=m.Frame.lab)
    fields = {"mf6": {"products": [{"label": "n", "law": law}]}} if law is not None else {}
    reaction = NS(label="n + X", provenance=NS(headerFields=fields),
                  outputChannel=NS(Q=NS(value=-8e6), products=[product]))
    written = _tabulatedProduct(product, reaction, 16, 92.1, 41093, TabulationOptions(), ConversionReport(), qi=-8e6)
    energy = written.distribution["MonteCarlo"].energy
    assert energy.function1ds[0].xs[-1] == (1e6 if law == 1 else 6e6)
