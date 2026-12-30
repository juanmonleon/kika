"""Each question of :mod:`kika.ace.physics` finds the fault it asks about, and nothing in a sound table.

On the synthetic table of ``_synthetic.py``, with one fault put in at a time.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kika.ace import read_ace
from kika.ace.contract import physics_issues
from kika.ace.physics import BROKEN, DOUBTFUL, _Tables, examine
from kika.ace.tests._synthetic import write_table


@pytest.fixture
def ace(tmp_path):
    return read_ace(str(write_table(tmp_path / "t.ace")))


def found(ace):
    return {a.id: a for a in examine(ace) if a.issues}


def test_a_sound_table_has_nothing_wrong(ace):
    answers = {a.id: a for a in examine(ace)}
    assert not found(ace) and physics_issues(ace) == []
    assert answers["probabilities"].checked > 3 and answers["thresholds"].checked == 1
    assert "nubar" not in answers and "unresolved" not in answers       # it has neither


def _set(array, k, value):
    array[k] = value


@pytest.mark.parametrize("question, level, spoil, says", [
    ("numbers", BROKEN, lambda a: _set(a.xss_data, 5, np.nan), "not finite"),
    ("grid", BROKEN, lambda a: _set(a.esz_block.energies, 1, 30.0), "not ascending"),
    ("cross_sections", DOUBTFUL, lambda a: _set(a.cross_section.reaction[102]._xs_entries, 2, -0.1), "negative cross section"),
    ("total", DOUBTFUL, lambda a: _set(a.esz_block.total_xs, 1, 9.0), "differs from the sum"),
    ("thresholds", DOUBTFUL, lambda a: _set(a.cross_section.reaction[51]._xs_entries, 0, 0.2), "below the"),
    ("probabilities", BROKEN, lambda a: _set(a.angular_distributions.elastic._pdf[0], 0, -0.2), "a probability of -0.2"),
    ("probabilities", BROKEN, lambda a: _set(a.angular_distributions.elastic._cdf[0], 1, 1.2), "goes down"),
    ("probabilities", BROKEN, lambda a: _set(a.angular_distributions.elastic._cdf[0], 1, 0.5), "integral of its density"),
    ("probabilities", BROKEN, lambda a: _set(a.angular_distributions.elastic._cdf[0], 2, 0.9), "away from 1"),
    ("probabilities", BROKEN, lambda a: _set(a.angular_distributions.elastic._cosine_grid[0], 2, 1.1), "beyond -1 or 1"),
    ("heating", DOUBTFUL, lambda a: _set(a.esz_block.heating_numbers, 1, -0.5), "per collision"),
])
def test_a_fault_is_found_by_its_question(ace, question, level, spoil, says):
    spoil(ace)
    answer = found(ace)[question]
    assert answer.level == level
    assert any(says in str(i) for i in answer.issues), [str(i) for i in answer.issues]


def test_a_small_negative_heating_is_rounding(ace):
    ace.esz_block.heating_numbers[1] = -0.5e-3
    assert "heating" not in found(ace)


def test_the_unresolved_tables_are_probabilities(ace):
    def tables(cumulative, capture):
        one = SimpleNamespace(energy=0.01, cumulative_probabilities=cumulative, total_xs=[1., 1.], elastic_xs=[1., 1.],
                              fission_xs=[0., 0.], capture_xs=capture)
        return SimpleNamespace(has_data=True, energies=[0.01], tables=[one])

    ace.unresolved_resonance = tables([0.4, 1.0], [1., 1.])
    assert "unresolved" not in found(ace)
    ace.unresolved_resonance = tables([0.4, 0.9], [1., -1.])
    assert len(found(ace)["unresolved"].issues) == 2


def test_the_lines_of_a_discrete_spectrum_are_not_a_continuum():
    """Two lines of weight 0.3 and 0.2 and a flat continuum: the cumulative starts at the first line's weight."""
    table = dict(e_out=[2.0, 1.0, 0.0, 4.0], pdf=[0.3, 0.2, 0.125, 0.125], cdf=[0.3, 0.5, 0.5, 1.0], intt=2, n_discrete=2)
    assert _Tables.of([table]).problems() == []
    assert _Tables.of([dict(table, n_discrete=0)]).problems()
