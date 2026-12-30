"""Where an evaluation replaces its reactions by another (MT5 from 20 MeV), the heated total has no gap."""
import copy
from pathlib import Path

import numpy as np
import pytest

import kika
from kika.hdf5 import processing as P
from kika.nuclear_data import model as m
from kika.processing.heated_tables import OPENING_REACH, openingSteps

TAPE = Path(__file__).resolve().parents[2] / "endf/tests/data/micro_fe56_structural.endf"
STEP, TOP = 2.0e7, 3.0e7
H = np.sqrt(P.K_BOLTZMANN * 293.6 / 55.45)
#: Barns under and over the step: the capture stands for the partials that MT5 replaces.
CURVES = {2: ([1e-5, STEP, STEP, TOP], [1.0, 1.0, 1.1, 1.1]),
          102: ([1e-5, STEP, STEP, TOP], [0.8, 0.8, 0.0, 0.0]),
          5: ([1e-5, STEP, STEP + 10.0, TOP], [0.0, 0.0, 0.7, 0.7])}


def _suite(q=0.0):
    suite = kika.read(TAPE, covariances=False)
    suite.styles.add(m.CrossSectionReconstructed(label="recon", derivedFrom="eval"))
    late = copy.deepcopy(next(r for r in suite.reactions if r.ENDF_MT == 102))
    late.id = m.ReactionId(label="handed over", ENDF_MT=5)
    late.outputChannel.Q = m.Q(value=q, unit="eV")
    suite.reactions.append(late)
    for reaction in suite.reactions:
        if reaction.ENDF_MT in CURVES:
            x, y = CURVES[reaction.ENDF_MT]
            reaction.crossSection["recon"] = P._pieces(np.array(x), np.array(y))
    return suite


def test_the_heated_reactions_change_at_the_energy_of_the_evaluation():
    suite = _suite()
    heated, _ = P._broadened(suite, 293.6, np.inf, None)
    assert heated.openings == [STEP]
    width = 2.0 * np.sqrt(STEP) * H
    energies = STEP + width * np.array([-8.0, -3.0, -0.5, -0.01, 0.5, 3.0, 8.0])
    values = {r.ENDF_MT: np.interp(energies, *P._flatten(heated[r.label]))
              for r in suite.reactions if r.ENDF_MT in CURVES}
    np.testing.assert_allclose(values[5], [0, 0, 0, 0, .7, .7, .7], atol=1e-12)
    np.testing.assert_allclose(sum(values.values()), 1.8, rtol=1e-6)


def test_the_whole_heated_table_keeps_the_total():
    """The tables cut each reaction at its first energy, which is where the gap came from."""
    tables = P.processSuite(_suite(), [293.6], omit=("urr", "kerma", "damage"), workers=1)
    width = 2.0 * np.sqrt(STEP) * H
    energies = STEP + width * np.linspace(-4.0, 4.0, 82)
    energies = energies[(energies <= STEP) | (energies >= STEP + 10.0)]  # MT5 opens over 10 eV
    total = 0.0
    for mt in CURVES:
        forms = tables.reactionByENDF_MT(mt).crossSection.forms
        form = forms[next(label for label in forms if label.startswith("heated"))]
        total = total + np.interp(energies, form.xs, form.ys, left=0.0)
    np.testing.assert_allclose(total, 1.8, rtol=1e-6)


def test_a_threshold_is_broadened():
    # -Q (A+1)/A is within a Doppler width of the first energy: the kinematics close the reaction below it.
    heated, _ = P._broadened(_suite(q=-STEP * 55.45 / 56.45), 293.6, np.inf, None)
    assert heated.openings == []


def test_only_a_step_above_the_resonances_is_an_opening():
    tables = {key: tuple(map(np.array, curve)) for key, curve in CURVES.items()}
    free = dict.fromkeys(tables, 0.0)
    assert openingSteps(tables, free, H) == [STEP]
    assert openingSteps(tables, free, H, above=STEP) == []
    slow = {**tables, 5: (np.array([1e-5, STEP, TOP]), np.array([0.0, 0.0, 0.7]))}
    assert openingSteps(slow, free, H) == []
    # A capture given only above the resonances, which the file leaves out, replaces nothing.
    alone = {2: tables[2], 5: tables[5]}
    assert openingSteps(alone, free, H) == []
    # The elastic begins with the evaluation, not with a step.
    assert openingSteps({2: tables[2]}, {2: 0.0}, H) == []
    assert OPENING_REACH >= 5.0
