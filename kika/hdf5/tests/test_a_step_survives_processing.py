"""A step in a 0 K cross section keeps its two faces in the 0 K table, and is broadened in the heated one."""
from pathlib import Path

import numpy as np
import pytest

from kika.endf import read_endf
from kika.endf.model_adapter import decodeReactionSuite
from kika.hdf5.processing import _flatten, processSuite

TAPE = Path(__file__).resolve().parents[2] / "endf/tests/data/micro_fe56_structural.endf"


@pytest.fixture(scope="module")
def suites():
    suite, _ = decodeReactionSuite(read_endf(str(TAPE)))
    processed = processSuite(suite, [293.6], endf=TAPE, omit=("urr", "kerma", "damage"),
                             thinning=None, workers=1)
    return suite, processed


def _steps(suite):
    """``{MT: [(E, left, right)]}`` of every 0 K step with a real jump."""
    out = {}
    for reaction in suite.reactions:
        x, y = _flatten(reaction.crossSection["eval"])
        at = np.flatnonzero((np.diff(x) == 0) & (y[:-1] != y[1:]))
        if at.size:
            out[reaction.ENDF_MT] = [(x[i], y[i], y[i + 1]) for i in at]
    return out


@pytest.mark.slow
def test_a_step_has_both_faces_at_0_K_and_is_broadened_at_temperature(suites):
    suite, processed = suites
    steps = _steps(suite)
    assert set(steps) == {2, 102}, steps
    # The elastic is the one that keeps its 0 K table.
    forms = processed.reactionByENDF_MT(2).crossSection.forms
    x, y = np.asarray(forms["recon"].xs), np.asarray(forms["recon"].ys)
    heated = forms[next(label for label in forms if label.startswith("heated"))]
    ((energy, _, right),) = steps[2]
    # The left face is the reconstructed resonances, not MF3's background, which is the 0 K step's left value.
    at = int(np.searchsorted(x, energy))
    assert x[at] == energy and 0 < x[at + 1] / energy - 1 < 1e-11, x[at:at + 2]
    assert np.interp(energy * (1 + 1e-9), x, y) == pytest.approx(right, rel=1e-6)
    # The Doppler width there is 39 eV.
    before, after = np.interp([energy - 1.0, energy + 1.0], heated.xs, heated.ys)
    assert abs(after - before) < 0.1 * abs(y[at + 1] - y[at])
    assert min(y[at:at + 2]) < after < max(y[at:at + 2])
