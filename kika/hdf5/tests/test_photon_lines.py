"""The capture photons of Pt-190 (81 lines, 26 of them primary), as one table in the suite and one law per line in the file."""
from pathlib import Path

import numpy as np
import pytest

from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite
from kika.hdf5 import processing as P
from kika.hdf5.names import PHOTON_LINES
from kika.hdf5.neutron_encode import _encodeProduct
from kika.nuclear_data import model as m
from kika.processing.tabulation import TabulationOptions

TAPE = Path(__file__).resolve().parents[2] / "endf/tests/data/micro_pt190_photons.endf"


@pytest.fixture(scope="module")
def capture():
    tape = read_endf(str(TAPE))
    suite, _ = decodeReactionSuite(tape)
    reaction = next(r for r in suite.reactions if r.ENDF_MT == 102)
    channel = m.OutputChannel(Q=reaction.outputChannel.Q)
    awr = float(tape.mf[6].mt[102]._awr)
    P._products(reaction, channel, 102, awr, 78190, TabulationOptions(), m.ConversionReport())
    (photon,) = [p for p in channel.products.products if p.pid == "photon"]
    body = tape.mf[6].mt[102].products[0].law_data
    return photon, m.Reaction(id=reaction.id, outputChannel=channel), awr, body


def test_the_tables_list_the_lines_with_their_energies(capture):
    photon, _, awr, body = capture
    lines = photon.provenance.attributes[PHOTON_LINES]
    assert len(lines) == 81 and sum(flag == 2 for flag, _ in lines) == 26
    for k, table in enumerate(photon.distribution["MonteCarlo"].energy.function1ds):
        stated = np.asarray(body.block(k))[:int(body.nd[k])]
        stated = stated[np.argsort(-np.abs(stated[:, 0]), kind="stable")]
        assert table.numberOfDiscrete == 81
        order = np.argsort(-table.xs[:81], kind="stable")
        np.testing.assert_allclose(table.xs[:81][order], np.abs(stated[:, 0]), rtol=1e-6)
        assert table.pdf[:81].sum() == pytest.approx(stated[:, 1].sum(), rel=1e-5)


def test_the_file_has_a_law_for_each_line(capture):
    photon, reaction, awr, _ = capture
    group = _encodeProduct(photon, reaction, awr)
    laws = [node for name, node in group.children.items() if name.startswith("distribution_")]
    energies = [{name: a.value for name, a in law["energy"].attrs.items()} for law in laws]
    lines = [e for e in energies if e["type"] == b"discrete_photon"]
    assert len(lines) == 81 and [e["type"] for e in energies].count(b"continuous") == 1
    assert sum(int(e["primary_flag"]) == 2 for e in lines) == 26
