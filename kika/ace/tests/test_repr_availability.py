import numpy as np

from kika.ace.classes.ace import Ace
from kika.ace.classes.mt_reaction.mtr import ReactionMTData
from kika.ace.classes.unresolved_resonance import UnresolvedResonanceTables


def _row(text, name):
    return next(line for line in text.splitlines() if line.startswith(name))


def test_an_empty_urr_block_is_not_available():
    ace = Ace()
    ace.unresolved_resonance = UnresolvedResonanceTables()
    assert "Not available" in _row(repr(ace), "Unresolved Resonance Tables")
    ace.unresolved_resonance.has_data = True
    assert "Available: ace.unresolved_resonance" in _row(repr(ace), "Unresolved Resonance Tables")


def test_particle_production_rows_name_the_particle():
    mtr = ReactionMTData(particle_production=[np.array([103.0, 600.0]), np.array([107.0])],
                         particle_names=["proton", "alpha"])
    text = repr(mtr)
    assert "MT: 103, 600" in _row(text, "  proton") and "MT: 107" in _row(text, "  alpha")
    assert "Particle Type" not in text
