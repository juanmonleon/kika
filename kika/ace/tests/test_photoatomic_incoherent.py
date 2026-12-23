"""The energy an incoherent collision deposits off a bound electron, against sampled collisions."""
from types import SimpleNamespace

import numpy as np
import pytest

from kika.ace.processing.photoatomic.incoherent import FINE_STRUCTURE, _energyRatio, bindingShift

MC2 = 510998.95


def _shell(binding, electrons, scale):
    """A hydrogenic 1s profile of momentum ``scale``, normalised on p_z >= 0 as the tables are."""
    pz = np.concatenate(([0.0], np.geomspace(0.05, 100.0, 30)))
    pdf = 1.0 / (1.0 + (pz / scale) ** 2) ** 3
    steps = 0.5 * np.diff(pz) * (pdf[1:] + pdf[:-1])
    return SimpleNamespace(bindingEnergy=binding, electrons=electrons, pz=pz, pdf=pdf / steps.sum(),
                           cdf=np.concatenate(([0.0], np.cumsum(steps))) / steps.sum())


def test_the_scattered_energy_is_the_one_of_the_stated_momentum():
    k, turn, p = 0.3, np.linspace(0.01, 2.0, 9)[:, None], np.linspace(-90.0, 90.0, 19)
    after = k * _energyRatio(k, turn, p)
    transfer = np.sqrt(k ** 2 + after ** 2 - 2.0 * k * after * (1.0 - turn))
    np.testing.assert_allclose((after - k + k * after * turn) / transfer, np.broadcast_to(p, after.shape) * FINE_STRUCTURE,
                               atol=1e-12)


def test_an_unbound_electron_at_rest_changes_nothing():
    shift = bindingShift(np.geomspace(1e2, 1e10, 9), MC2, lambda e, turn: turn, [_shell(0.0, 1.0, 1e-3)], [0.0])
    assert np.abs(shift).max() < 1e-4


def test_no_electron_can_be_struck_below_the_binding_energy():
    assert np.isnan(bindingShift(np.array([10.0, 13.0]), MC2, lambda e, turn: turn, [_shell(13.6, 1.0, 1.0)], [0.0])).all()


@pytest.mark.parametrize("energy", [6e3, 1.5e4])
def test_the_mean_is_that_of_sampled_collisions(energy):
    shells, xray = [_shell(1500.0, 2.0, 11.0), _shell(60.0, 8.0, 3.0)], [40.0, 0.0]
    scattering = lambda e, turn: np.clip(turn - 0.2, 0.0, None)  # noqa: E731
    rng, k = np.random.default_rng(3), energy / MC2
    turn = 2.0 * rng.random(600_000)
    free = 1.0 / (1.0 + k * turn)
    keep = 2.0 * rng.random(turn.size) < free ** 2 * (free + 1.0 / free - turn * (2.0 - turn)) * scattering(energy, turn)
    turn, free = turn[keep], free[keep]
    tables = []
    for shell in shells:
        fine = np.linspace(0.0, 1.0, 20001) ** 3 * 100.0
        pdf = np.interp(fine, shell.pz, shell.pdf)
        tables.append((fine, np.concatenate(([0.0], np.cumsum(0.5 * np.diff(fine) * (pdf[1:] + pdf[:-1]))))))
    deposit, todo = np.zeros(turn.size), np.arange(turn.size)
    while todo.size:
        inner = rng.random(todo.size) < 0.2
        p = np.zeros(todo.size)
        for chosen, (fine, cdf) in ((inner, tables[0]), (~inner, tables[1])):
            p[chosen] = np.interp(rng.random(chosen.sum()), cdf / cdf[-1], fine)
        p *= rng.choice((-1.0, 1.0), p.size)
        ratio = _energyRatio(k, turn[todo], p)
        loss = energy * (1.0 - ratio)
        good = (loss >= np.where(inner, 1500.0, 60.0)) & (1.5 * rng.random(todo.size) < ratio)
        deposit[todo[good]] = (loss - np.where(inner, 40.0, 0.0))[good]
        todo = todo[~good]
    sample = deposit / energy - (1.0 - free)
    shift = bindingShift(np.array([energy]), MC2, scattering, shells, xray)[0]
    error = sample.std() / np.sqrt(sample.size)
    assert abs(sample.mean() - shift) < 4.0 * error
    assert abs(shift) > 10.0 * error
