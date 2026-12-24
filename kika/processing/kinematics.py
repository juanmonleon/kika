"""Relativistic kinematics of a reaction on a target at rest (ENDF-102, appendix E), in eV with c = 1."""
from __future__ import annotations

import numpy as np

__all__ = ["Boost", "NEUTRON_REST_ENERGY", "kineticOf", "threshold"]

#: m_n c² in eV, from NJOY's constants (``phys.f90``: amassn·amu·c²/ev).
NEUTRON_REST_ENERGY = 1.00866491595 * 931.49410242e6


class Boost:
    """The centre of mass of a particle of energy ``E`` (eV) on a target of ``A`` neutron masses at rest.

    ``projectile`` is its rest energy in eV: a neutron's, or 0 for a photon.
    """

    def __init__(self, E, A, projectile=NEUTRON_REST_ENERGY):
        m, M = projectile, A * NEUTRON_REST_ENERGY
        self.E = np.asarray(E, dtype=float)
        self.P = np.sqrt(self.E * (self.E + 2.0 * m))
        #: Kinetic energy available in the centre of mass, before Q.
        excess = 2.0 * M * self.E
        self.rootS = np.sqrt((m + M) * (m + M) + excess)
        self.available = excess / (self.rootS + m + M)
        self.sinh = self.P / self.rootS
        self.coshLess1 = self.P * self.P / (self.rootS * (self.rootS + self.E + m + M))
        self.masses = m + M

    def toLab(self, T, forward, mass):
        """⟨T_lab⟩ of a product of rest energy ``mass`` with ⟨T⟩ and ⟨p_z⟩ in the centre of mass."""
        return T + self.coshLess1 * (T + mass) + self.sinh * forward

    def toCM(self, T, forward, mass):
        """``(⟨T⟩, ⟨p_z⟩)`` in the centre of mass of a product given in the lab."""
        return (T + self.coshLess1 * (T + mass) - self.sinh * forward,
                (1.0 + self.coshLess1) * forward - self.sinh * (T + mass))

    def twoBody(self, Q, mass):
        """``(T*, p*)`` of a product of rest energy ``mass`` whose partner closes the reaction (0 below threshold)."""
        kinetic = np.clip(self.available + Q, 0.0, None)
        partner = self.masses - Q - mass
        T = kinetic * (kinetic + 2.0 * partner) / (2.0 * (kinetic + mass + partner))
        return T, np.sqrt(T * (T + 2.0 * mass))

    def partner(self, Q, mass):
        """``(T, d)``: the body left by a product of rest energy ``mass`` has ``T - d*mu`` in the lab, mu the product's."""
        light, p = self.twoBody(Q, mass)
        rest = self.masses - Q - mass
        own = np.clip(self.available + Q, 0.0, None) - light
        return own + self.coshLess1 * (own + rest), self.sinh * p

    def elastic(self, A):
        """Half the largest recoil of an elastic collision: the recoil is this times ``1 - mu``."""
        return A * NEUTRON_REST_ENERGY * self.P * self.P / (self.rootS * self.rootS)


def threshold(Q, A):
    """Incident energy (eV) at which a reaction of ``Q`` opens (0 when it is always open)."""
    M = A * NEUTRON_REST_ENERGY
    lost = max(-Q, 0.0)
    return lost * (2.0 * (NEUTRON_REST_ENERGY + M) + lost) / (2.0 * M)


def kineticOf(square, mass):
    """Kinetic energy (eV) of a body of rest energy ``mass`` and squared momentum ``square`` (eV²/c²)."""
    return square / (np.sqrt(mass * mass + square) + mass)
