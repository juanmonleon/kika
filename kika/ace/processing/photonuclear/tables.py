r"""The model of a photonuclear evaluation → the contents of a ``.u`` ACE table.

The contents and the order of the blocks are those NJOY2016's ACER writes (``acephn``,
``phnout``), the only specification of the class; how each number is computed is below, and
nothing is an option.

**Cross sections.** Each reaction's MF3 is made lin-lin to
:data:`~kika.algebra.refine.LINEARIZATION_TOLERANCE` (only a law other than
lin-lin adds points). The grid is the union of the reactions' grids and of the
energies that keep the production of every particle, a sum of yields times cross
sections, lin-lin to :data:`PRODUCTION_TOLERANCE`, and of those that keep the heat of each
particle, and of what stays, to :data:`HEATING_TOLERANCE`. Each
reaction is stated from its first MF3 energy (IE), as ACER states it. The
particle-production sums MT 201-207 are not reactions and stay out of MTR and of
the total, which is the sum of the reactions written: ACER adds them in, and
Zr-90's total comes out twice MT 5 at the giant resonance. So do the sums ENDF
defines (MT 1, 3, MT 4 beside its levels, 103-107 beside theirs): H-2 states
MT 3 beside MT 50, its only partial.

**Particles.** Neutrons, photons, protons, deuterons, tritons, helium-3 and
alphas (IPT 1, 2, 9, 31, 32, 33, 34), each with the reactions that emit it,
MF4/MF5 reactions first and then MF6 ones ascending, as ACER orders them. A
product's yield is its multiplicity (MFTYPE 6, or 12 for an MF4/MF5 neutron),
made lin-lin. The production cross section (PXS) starts one grid point below
the first energy where the particle is produced, as ACER does.

**Distributions** are tabulated by :mod:`kika.processing.tabulation` with the
photon as projectile:

- whatever is stated in the centre of mass is taken to the laboratory exactly
  (:mod:`kika.processing.tabulation.boosted`) and written as law 61: a transport code
  takes the frame of a photon's reaction for that of a neutron's;
- a two-body particle (MF6 LAW 2), and the light recoil that comes with it (LAW 4:
  H-2's proton, its angle the partner's with mu -> -mu), has the exact relativistic
  energy of a massless photon on a target at rest, :func:`photonTwoBodyEnergy`. The
  rest energies are the nuclear masses of the 2020 Atomic Mass Evaluation
  (``data/ame2020_masses.npz``: atomic less Z electrons), and Q is the reaction's,
  except in MT 5, which lumps channels and states Q = 0: there it is the channel's,
  from those masses and the residual level's energy (He-3's p + d: -5.49 MeV);
- a photon line (a discrete energy) is a law-4 table of one discrete line, the
  form a ``.u`` reader takes (``phnout`` refuses law 2); and the products of one
  kind a reaction states separately (N-14's MF 12 lines) are one entry, their
  yields added and their laws a chain weighted by each one's share of the yield,
  so that no reaction is listed twice for a particle;
- the de-excitation photons a residual level states once (MF12/MF14 LO = 2,
  in PoPs) are written on every reaction that leaves that level, one line per
  transition with its yield, as the neutron tables do (ACER drops them);
- fission's delayed neutrons go with the prompt ones on MT 18: the yield is
  ν̄_p + ν̄_d and the energy law a chain, the prompt law with probability
  ν̄_p/ν̄ and each delayed family's spectrum with ν̄_i/ν̄ (ACER drops them).
  The neutrons of a family without a spectrum (Th-232, Pu-238 of ENDF/B-VIII.1)
  are counted with the prompt ones, and the report says so.

**Heating** (MeV per collision in the table, eV here). THN is
:math:`\sum_r \sigma_r h_r / \sigma_t`, with :math:`h_r` the sum over every
particle the reaction emits, neutrons and photons included, and the residual
nuclei of :math:`y \langle E'_{lab}\rangle`: a code subtracts the PHN of the
particles it transports. Where :math:`\sigma_t` is zero the number is that of the next
energy, from which a reader interpolates. The energies are
the centre-of-mass ones taken to the laboratory with the photon's own
kinematics (:class:`kika.processing.heating._Kinematics`). A residual whose
evaluation gives no distribution recoils against what was emitted, by the rule of a
neutron's reaction (:func:`kika.processing.heating_ledger.momentumRecoil`). In MT 5,
whose residuals have none in most of ENDF/B-VIII.1 (MF6 LAW 0), nothing says which
particles leave together: their energy stays out, as in a neutron table, and the report
says how much it would be. ACER adds E + Q for such a reaction instead, Q = 0 in MT 5, which keeps
every emitted nucleon's binding energy local: 5 MeV per collision in Bi-209 at
8 MeV, where the recoil has some keV. A reaction whose MT names a particle that the
evaluation gives no distribution for does leave E + Q, less what its other products carry:
the table does not emit that particle, and the report says so. Fission adds its fragments: (EFR + EGP)(E) from MF1/458
when the evaluation has it, else the E + Q its neutrons leave, which also keeps the delayed betas and gammas local, and the report says so.
PHN of a particle is :math:`\sum y \sigma \langle E'_{lab}\rangle / \sigma_t`.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import numpy as np

from kika._constants import NEUTRON_MASS_AMU
from kika.ace.classes.photonuclear import (ParticleProduction, PhotonuclearAce, PhotonuclearReaction,
                                           ProductReaction, ProductYield)

__all__ = ["photonuclearTable", "photonTwoBodyEnergy"]

#: The particles a photonuclear table carries, in ACER's order, with their IPT.
PARTICLES = (("n", 1), ("photon", 2), ("H1", 9), ("H2", 31), ("H3", 32), ("He3", 33), ("He4", 34))
#: Light particles' mass ratios to the neutron, as ENDF states them (AWP).
from kika.processing.tabulation.distribution import LIGHT_PARTICLE_AWP  # noqa: E402

#: The particle-production sums of MF3, which are not reactions.
PRODUCTION_SUMS = range(201, 208)
#: ENDF's sums (MT 1, 3 always; 4 and 103-107 when their components are there).
SUMS_OF = {1: None, 3: None, 4: range(50, 92), 103: range(600, 650), 104: range(650, 700),
           105: range(700, 750), 106: range(750, 800), 107: range(800, 850)}
#: A stated sum this far from its parts, relative, is reported, where it is more than the second part of its maximum.
SUM_DISAGREEMENT, SUM_FLOOR = 1.0e-3, 1.0e-6
ELASTIC = 2
#: The reaction that lumps channels and states no Q of its own.
LUMPED_MT = 5
#: Relative error of a production read lin-lin, and the part of its maximum below which it is not kept.
PRODUCTION_TOLERANCE, PRODUCTION_FLOOR = 1.0e-3, 1.0e-9
#: The same of the heat of each particle, and of what stays at the collision.
HEATING_TOLERANCE, HEATING_FLOOR = 1.0e-3, 1.0e-9
#: An interval this narrow, over its energy, is not halved: it is a step, or nearer than the digits of a table.
NARROWEST = 1.0e-9
_PROBES = np.array([0.25, 0.5, 0.75])
#: A stated Q this far (eV) from the mass difference is reported where the heating rests on it.
Q_DISAGREEMENT = 1.0e5
#: Electron mass (u) and the energy of 1 u (eV), CODATA 2018.
ELECTRON_MASS_U = 5.48579909065e-4
U_EV = 931.49410242e6


def _ame():
    global _AME
    if _AME is None:
        from pathlib import Path

        d = np.load(Path(__file__).with_name("data") / "ame2020_masses.npz")
        _AME = dict(zip(d["za"].tolist(), d["mass_u"].tolist()))
    return _AME


_AME = None


def nuclearRestEnergy(za: int) -> float:
    """The rest energy (eV) of the nucleus ``za`` (1000 Z + A; 1 the neutron), from AME2020."""
    za = int(za)
    if za not in _ame():
        raise KeyError(f"ZA {za} is not in the 2020 Atomic Mass Evaluation")
    return (_ame()[za] - (za // 1000) * ELECTRON_MASS_U) * U_EV


def _m():
    from kika.nuclear_data import model

    return model


# ----------------------------------------------------------------------
# Two-body kinematics of a photon
# ----------------------------------------------------------------------

def photonTwoBodyEnergy(E, *, targetMass: float, emittedMass: float, Q: float) -> np.ndarray:
    """The emitted particle's kinetic energy in the centre of mass, eV, for a photon of ``E`` (eV).

    Exact and relativistic: a massless photon of momentum ``E/c`` on a target of
    rest energy ``targetMass`` (eV), leaving the particle (``emittedMass``) and a
    residual of rest energy ``targetMass - emittedMass - Q``. Zero below the
    threshold.
    """
    E = np.asarray(E, dtype=float)
    M_A, m_b = float(targetMass), float(emittedMass)
    M_B = M_A - m_b - float(Q)
    s = M_A * M_A + 2.0 * E * M_A
    # s less the square of m_b + M_B = M_A - Q, without the cancellation next to the threshold
    above = 2.0 * M_A * (E + Q) - float(Q) ** 2
    p2 = np.maximum(above * (s - (m_b - M_B) ** 2), 0.0) / (4.0 * s)
    # T = sqrt(p² + m²) − m, written without the cancellation of a small p
    return p2 / (np.sqrt(p2 + m_b * m_b) + m_b) if m_b > 0 else np.sqrt(p2)


def _twoBodyThreshold(targetMass, emittedMass, Q) -> float:
    return max(-Q + Q * Q / (2.0 * targetMass), 0.0)


def _twoBodyProduct(angular, masses, options):
    """The :class:`TwoBodyProduct` of a photon's two-body reaction, its cosines in the centre of mass as ``angular`` gives them."""
    from kika.processing.kinematics import NEUTRON_REST_ENERGY
    from kika.processing.tabulation.boosted import TwoBodyProduct, twoBodyLaws

    return TwoBodyProduct(*twoBodyLaws(angular, options), masses["targetMass"] / NEUTRON_REST_ENERGY,
                          masses["emittedMass"], lambda e: photonTwoBodyEnergy(e, **masses), _twoBodyThreshold(**masses))


def _otherBody(masses):
    """The masses of :meth:`_Builder.twoBodyMasses` seen from the residual."""
    return {**masses, "emittedMass": masses["targetMass"] - masses["emittedMass"] - masses["Q"]}


# ----------------------------------------------------------------------
# The table
# ----------------------------------------------------------------------

def _linlin(form) -> Tuple[np.ndarray, np.ndarray]:
    """A 1-d function as lin-lin points (a step is a repeated abscissa)."""
    m = _m()
    from kika.algebra import interval_laws, to_linlin
    from kika.algebra.refine import LINEARIZATION_TOLERANCE

    whole = form if isinstance(form, m.Regions1d) else m.Regions1d(function1ds=[form])
    x, y, pairs = whole.toEndfRegions()
    return to_linlin(np.asarray(x, dtype=float), np.asarray(y, dtype=float), interval_laws(len(x), pairs),
                     tol=LINEARIZATION_TOLERANCE)


def _perCollision(heat, total):
    """``heat`` over ``total``. Where the total is zero, the number of the next energy: the reader interpolates from it."""
    given = np.flatnonzero(total > 0)
    if not given.size:
        return np.zeros(total.size)
    numbers = np.divide(heat, total, out=np.zeros(total.size), where=total > 0)
    after = given[np.minimum(np.searchsorted(given, np.arange(total.size)), given.size - 1)]
    return numbers[after]


def _at(grid, x, y, outside="zero") -> np.ndarray:
    from kika.algebra import LINLIN, evaluate

    return evaluate(x, y, LINLIN, grid, outside)


def _onGrid(x, y, grid, start):
    from kika.algebra.evaluate import sample_on_union
    from kika.algebra.laws import LINLIN

    out = np.zeros(grid.size)
    out[start:] = sample_on_union(x, y, LINLIN, grid[start:])
    return out


def _multiplicity(product, mt, lo, hi, report):
    """``(x, y)`` lin-lin of a product's multiplicity, or ``None``."""
    m = _m()
    from kika.hdf5.processing import _evaluated

    form = _evaluated(product.multiplicity) if product.multiplicity is not None else None
    if isinstance(form, (m.Constant1d, m.Polynomial1d)) and (
            isinstance(form, m.Constant1d) or len(form.coefficients) == 1):
        c = float(form.constant if isinstance(form, m.Constant1d) else form.coefficients[0])
        return np.array([lo, hi]), np.array([c, c])
    if isinstance(form, (m.XYs1d, m.Regions1d)):
        return _linlin(form)
    count = m.impliedMultiplicity(mt, product.pid)
    if count:
        return np.array([lo, hi]), np.array([float(count)] * 2)
    report.lost(f"MT{mt} {product.label}: multiplicity {type(form).__name__} is not a number; "
                f"product not written")
    return None


def _massRatio(pops, pid) -> float:
    return float(pops[pid].mass.convertedTo("amu").value) / NEUTRON_MASS_AMU


class _Kept:
    """A function of the incident energy, or several of them, that remembers the energies it has seen."""

    def __init__(self, function):
        self.function, self.known = function, {}

    def __call__(self, energies):
        new = [e for e in dict.fromkeys(energies.tolist()) if e not in self.known]
        if new:
            found = np.asarray(self.function(np.array(new)))
            self.known.update(zip(new, found.T))
        return np.array([self.known[e] for e in energies.tolist()]).T


class _Builder:
    def __init__(self, suite, report, options):
        m = _m()
        self.m, self.suite, self.report, self.options = m, suite, report, options
        target = suite.PoPs[suite.target]
        self.Z, self.A = int(target.Z), int(target.A)
        self.za = 1000 * self.Z + self.A
        awr = getattr(getattr(suite, "provenance", None), "awr", None)
        self.awr = float(awr) if awr else _massRatio(suite.PoPs, suite.target)

    # --- cross sections ----------------------------------------------------

    def reactions(self):
        s = self.suite
        chosen, skipped = [], []
        present = {int(r.ENDF_MT) for r in s.reactions}
        if ELASTIC in present:
            raise NotImplementedError("the elastic scattering of a photon by a nucleus (MT 2) is not written in a photonuclear table")
        for reaction in list(s.reactions):
            mt = int(reaction.ENDF_MT)
            parts = SUMS_OF.get(mt, ())
            summed = mt in SUMS_OF and (parts is None and len(present) > 1
                                        or parts is not None and bool(present & set(parts)))
            (skipped if mt in PRODUCTION_SUMS or summed else chosen).append(reaction)
        if not any(int(r.ENDF_MT) == 18 for r in chosen):
            chosen += list(getattr(s, "fissionComponents", ()))
        if skipped:
            self.report.warn(f"MT{sorted(int(r.ENDF_MT) for r in skipped)} are sums (of particle productions "
                             f"or of partials the table has): not in MTR nor in the total")
        return sorted(chosen, key=lambda r: int(r.ENDF_MT))

    def crossSections(self, reactions):
        """``{MT: (energies, cross section)}``, lin-lin."""
        from kika.hdf5.processing import _evaluated

        tables = {}
        for r in reactions:
            form = _evaluated(r.crossSection)
            if form is None:
                raise ValueError(f"MT{r.ENDF_MT} has no cross section")
            tables[int(r.ENDF_MT)] = _linlin(form)
        return tables

    def reportSums(self):
        """Say which of ENDF's sums the evaluation states away from the sum of their parts, which is what is written."""
        from kika.hdf5.processing import _evaluated

        for r in sorted((*self.suite.reactions, *self.suite.sums), key=lambda r: int(r.ENDF_MT)):
            mt, parts = int(r.ENDF_MT), SUMS_OF.get(int(r.ENDF_MT), ())
            found = [t for k, t in self.tables.items() if parts is None or k in parts]
            form = _evaluated(r.crossSection)
            if mt in self.tables or not found or form is None:
                continue
            x, y = _linlin(form)
            off = np.abs(sum(_at(x, *t) for t in found) - y)
            worst = int(np.argmax(np.where(y > SUM_FLOOR * np.max(y), off / np.maximum(y, 1e-300), 0.0)))
            if off[worst] > SUM_DISAGREEMENT * y[worst]:
                self.report.warn(f"MT{mt}: the evaluation states a sum up to {off[worst] / y[worst]:.2g} of itself away from that of "
                                 f"its parts (at {x[worst] / 1e6:.4g} MeV); the table has the parts")

    # --- products ----------------------------------------------------------

    def tabulated(self, product, reaction, mt, Q, yields):
        """The entry of one light product: its Monte Carlo form and what its mean energy comes from, or ``None``."""
        m = self.m
        from kika.algebra import evaluate
        from kika.algebra.laws import LINLIN
        from kika.hdf5.processing import _evaluated, _mf6Record
        from kika.processing.tabulation import tabulateDistribution
        from kika.processing.tabulation.distribution import boostedLaw, tabulateBoostedLaw
        from kika.processing.tabulation.two_body import mirrored

        form = _evaluated(product.distribution)
        record = _mf6Record(reaction, product)
        mftype = 6 if record is not None or product.pid != "n" else 12
        sigma = self.tables[mt]
        made = lambda e: float(evaluate(*yields, LINLIN, e) * evaluate(*sigma, LINLIN, e))  # noqa: E731
        if isinstance(form, m.AngularTwoBody):
            partner = form
            if form.isRecoil:
                other = next((o for o in reaction.outputChannel.products if o is not product
                              and isinstance(_evaluated(o.distribution), m.AngularTwoBody)
                              and not _evaluated(o.distribution).isRecoil), None)
                if other is None:
                    self.report.lost(f"MT{mt} {product.label}: a recoil with no two-body partner")
                    return None
                partner, masses = _evaluated(other.distribution), self.twoBodyMasses(reaction, other, mt, Q)
                law = _twoBodyProduct(mirrored(partner.angular), _otherBody(masses), self.options)
            else:
                masses = self.twoBodyMasses(reaction, product, mt, Q)
                law = _twoBodyProduct(form.angular, masses, self.options)
            context = self.context(product, reaction, mt, Q, production=made)
            return dict(form=tabulateBoostedLaw(law, context), mftype=mftype, law=law, twoBody=(partner.angular, masses))
        if form is None or isinstance(form, (m.Unspecified, m.Branching3d)):
            self.report.lost(f"MT{mt} {product.label}: no distribution; product not written")
            return None
        discrete = (record.get("law_fields") or {}).get("nd") if record is not None else None
        context = self.context(product, reaction, mt, Q, discrete=discrete, production=made)
        tabulated = tabulateDistribution(form, context)
        if tabulated is None:
            self.report.lost(f"MT{mt} {product.label}: a {type(form).__name__} has no Monte Carlo form")
            return None
        if product.pid == "photon":
            from kika.hdf5.processing import _explicitPhotonAngle

            _explicitPhotonAngle(tabulated, reaction)
            tabulated = _linesAsTables(tabulated, *self.ranges[mt])
        return dict(form=tabulated, mftype=mftype, law=boostedLaw(form, context))

    def twoBodyMasses(self, reaction, product, mt, Q):
        """``targetMass``, ``emittedMass`` (eV) and the channel's ``Q`` of a two-body product."""
        m = self.m
        emitted = 1 if product.pid == "n" else m.zaFromPid(product.pid)
        M_A, m_b = nuclearRestEnergy(self.za), nuclearRestEnergy(emitted)
        if mt != LUMPED_MT:
            return dict(targetMass=M_A, emittedMass=m_b, Q=float(Q))
        residual = self.za - emitted
        level = 0.0
        for other in reaction.outputChannel.products:
            if other is product or other.pid in ("photon",):
                continue
            za = 1 if other.pid == "n" else m.zaFromPid(other.pid)
            if za == residual and other.pid in self.suite.PoPs:
                energy = getattr(self.suite.PoPs[other.pid], "energy", None)
                level = float(energy.value) if energy is not None else 0.0
                break
        return dict(targetMass=M_A, emittedMass=m_b, Q=M_A - m_b - nuclearRestEnergy(residual) - level)

    def context(self, product, reaction, mt, Q, **more):
        from kika.hdf5.processing import _inFileSix
        from kika.processing.tabulation import TabulationContext

        return TabulationContext(awr=self.awr, zaTarget=self.za, mt=mt, Q=Q, pid=product.pid,
                                 zaEmitted=0 if product.pid == "photon" else self.m.zaFromPid(product.pid),
                                 options=self.options, report=self.report, projectile="photon",
                                 fileSix=_inFileSix(reaction, product, None), **more)

    def products(self, r, entries):
        """Add the light products of a reaction to *entries*; the angle and masses of a two-body one, or ``None``."""
        m = self.m
        from kika.hdf5.processing import _cascadePhotons
        from kika.nuclear_data.model.endf_conversion import reactionQI

        mt = int(r.ENDF_MT)
        Q = float(reactionQI(r, self.suite) or 0.0)
        lo, hi = self.ranges[mt]
        explicitPhoton, twoBody = False, None
        for product in r.outputChannel.products:
            if product.pid not in entries:
                continue
            mult = _multiplicity(product, mt, lo, hi, self.report)
            if mult is None:
                continue
            made = self.tabulated(product, r, mt, Q, mult)
            if made is None:
                continue
            twoBody = made.pop("twoBody", twoBody)
            entries[product.pid].append(dict(mt=mt, yields=mult, Q=Q, reaction=r, **made))
            explicitPhoton |= product.pid == "photon"
        if explicitPhoton:
            return twoBody
        # every line of the level's cascade in one entry: the yield is their sum,
        # the energy law a table of discrete lines with probabilities y_i / sum y
        lines = [(float(p.distribution["MonteCarlo"].energy.energy), float(p.multiplicity.form.ys[0]))
                 for p in _cascadePhotons(self.suite.PoPs, _NoLightResiduals(r), self.awr)]
        if lines:
            form = m.Uncorrelated(angular=_isotropicLab(lo, hi), energy=_lineTable(lines, lo, hi),
                                  label="MonteCarlo", productFrame=m.Frame.lab)
            count = sum(y for _, y in lines)
            entries["photon"].append(dict(mt=mt, form=form, mftype=12, Q=Q, reaction=r,
                                          yields=(np.array([lo, hi]), np.array([count, count]))))
        return twoBody

    def grid(self, tables, entries):
        """The energies of the table: those of the cross sections, and those the production of each particle needs.

        A code reads the production lin-lin, and it is a sum of products of two lines.
        """
        from kika.ace.model_adapter.encode import _writable
        from kika.algebra import add_products, union
        from kika.algebra.laws import LINLIN

        base = union([x for x, _ in tables.values()])
        needed = [np.zeros(0)]
        for found in entries.values():
            pairs = [((*e["yields"], LINLIN), (*tables[e["mt"]], LINLIN)) for e in found]
            if pairs:
                peak = float(np.max(add_products(pairs, tol=1.0)[1], initial=0.0))
                needed.append(add_products(pairs, tol=PRODUCTION_TOLERANCE,
                                           floor=PRODUCTION_TOLERANCE * PRODUCTION_FLOOR * peak)[0])
        more = np.setdiff1d(np.concatenate(needed), base)
        more = _writable(more[(more > base[0]) & (more < base[-1])], base)
        if more.size:
            self.report.warn(f"{more.size} energies added to the {base.size} of the cross sections, so that the "
                             f"production of each particle is lin-lin to {PRODUCTION_TOLERANCE:g}")
        return union([base, more])

    def build(self) -> PhotonuclearAce:
        m, report = self.m, self.report
        from kika.nuclear_data.model.endf_conversion import reactionQI

        reactions = self.reactions()
        tables = self.tables = self.crossSections(reactions)
        self.reportSums()
        self.ranges = {mt: (x[0], x[-1]) for mt, (x, _) in tables.items()}
        entries: Dict[str, list] = {pid: [] for pid, _ in PARTICLES}
        twoBody = {int(r.ENDF_MT): self.products(r, entries) for r in reactions}
        entries["n"] = self.withDelayed(entries["n"])
        entries = {pid: self.merged(pid, found) for pid, found in entries.items()}

        sources = [self.source(r, entries, twoBody[int(r.ENDF_MT)]) for r in reactions]
        grid = self.heatedGrid(sources, entries, self.grid(tables, entries))
        heat = self.heat(sources, entries, grid)
        total = heat["total"]
        table = PhotonuclearAce(za=self.za, isomeric_state=int(getattr(self.suite.PoPs[self.suite.target],
                                                                       "index", 0) or 0))
        table.energies, table.total = grid, total
        for r in reactions:
            mt = int(r.ENDF_MT)
            start, v = heat["sigma"][mt]
            table.reactions.append(PhotonuclearReaction(mt=mt, q_value=float(reactionQI(r, self.suite) or 0.0),
                                                        first_index=start + 1, cross_section=v[start:]))

        lost_residuals = [s["mt"] for s in sources for _ in range(s["lost"])]
        balanced = [s["mt"] for s in sources if s["nuclei"] and not s["missing"] and s["mt"] != LUMPED_MT]
        silent, photonless, unstatedEnergy = {}, [], np.zeros(grid.size)
        for s in sources:
            sigma, short = heat["sigma"][s["mt"]][1], heat["short"].get(s["mt"])
            if s["missing"]:
                silent.setdefault(tuple(s["missing"]), []).append((s["mt"], sigma))
            if short is not None and np.any(short > 1e-3 * sigma * np.abs(grid + s["Q"])):
                photonless.append(s["mt"])
                unstatedEnergy += short

        if lost_residuals:
            report.warn(f"{len(lost_residuals)} residual nuclei with no distribution in MT "
                        f"{sorted(set(lost_residuals))}: their recoil adds nothing to the heating")
        for missing, group in silent.items():
            share = np.divide(np.sum([s for _, s in group], axis=0), total, out=np.zeros(grid.size), where=total > 0)
            at = int(np.argmax(share))
            report.lost(f"MT{[mt for mt, _ in group]}: the evaluation gives no distribution for "
                        f"{', '.join(missing)}, which the table does not emit; up to {100 * share[at]:.3g} % of the "
                        f"total cross section ({grid[at] / 1e6:.4g} MeV), whose energy E + Q stays at the collision")
        if photonless:
            energy = np.divide(unstatedEnergy, total, out=np.zeros(grid.size), where=total > 0)
            at = int(np.argmax(energy))
            report.warn(f"MT{photonless}: the evaluation states no photons and its particles leave part of E + Q, up to "
                        f"{energy[at] / 1e6:.3g} MeV per collision ({grid[at] / 1e6:.4g} MeV); the heating does not "
                        f"have it")
        if balanced:
            report.approximated(f"MT{sorted(set(balanced))}: residual nuclei given without a distribution, or not "
                                f"given, heat by the recoil that the momentum of the emitted particles leaves them")
        for s in sources:
            if s["nuclei"] and s["mt"] == LUMPED_MT:
                self.reportLumped(s, heat, grid)

        for pid, ipt in PARTICLES:
            if entries[pid]:
                table.particles.append(self.particle(pid, ipt, entries[pid], total, *heat["particles"][pid]))
        table.heating = _perCollision(heat["all"], total)
        return table

    # --- heating pieces ----------------------------------------------------

    def source(self, reaction, entries, twoBody):
        """What one reaction heats by, before any grid."""
        from kika.nuclear_data.model.endf_conversion import reactionQI

        mt, Q = int(reaction.ENDF_MT), float(reactionQI(reaction, self.suite) or 0.0)
        emitted = [(pid, e) for pid, found in entries.items() for e in found if e["mt"] == mt]
        unstated, stated, lost = [], [], 0
        for product in reaction.outputChannel.products:
            if product.pid in entries:
                continue
            found = self.residual(product, reaction, mt, Q, twoBody)
            if found is None:
                unstated.append(product)
            elif found == "lost":
                lost += 1
            elif found:
                stated.append(found)
        missing, rest = self.missing(reaction, {pid for pid, _ in emitted})
        nuclei = self.nuclei(unstated, mt)
        if rest:
            nuclei.append((None, nuclearRestEnergy(rest)))
        if missing and rest and mt != 18:
            self.checkQ(reaction, rest, Q)
        fission = self.fission(reaction, entries["n"], Q) if mt == 18 else None
        return dict(mt=mt, Q=Q, emitted=emitted, stated=stated, lost=lost, nuclei=nuclei, missing=missing, fission=fission)

    def heatedGrid(self, sources, entries, grid):
        """``grid`` with the energies that the heat needs to be read right in between.

        A code reads the heating number and the total lin-lin and multiplies them, after taking away the numbers
        of the particles it follows. So each particle and what stays at the collision must hold on its own.
        """
        from kika.ace.model_adapter.encode import _writable
        from kika.algebra import union

        def curves(energies):
            found = self.heat(sources, entries, energies)
            return found["total"], np.array([found["local"]] + [h for _, h in found["particles"].values()])

        peak = np.max(curves(grid)[1], axis=1, keepdims=True)
        low, high, added, steps = grid[:-1], grid[1:], [], []
        while low.size:
            points = low + (high - low) * _PROBES[:, None]
            energies = np.unique(np.concatenate([low, high, points.ravel()]))
            total, heats = curves(energies)
            i, j, k = (np.searchsorted(energies, e) for e in (low, high, points))
            a, b = (np.divide(heats[:, n], total[n], out=np.zeros((len(heats), n.size)), where=total[n] > 0) for n in (i, j))
            a = np.where(total[i] > 0, a, b)
            read = (a[:, None] + (b - a)[:, None] * _PROBES[:, None]) * total[k]
            wrong = np.any(np.abs(read - heats[:, k]) > HEATING_TOLERANCE * (heats[:, k] + HEATING_FLOOR * peak[:, None]), axis=(0, 1))
            narrow = high - low <= NARROWEST * high
            steps.extend(high[wrong & narrow])
            low, middle, high = (e[wrong & ~narrow] for e in (low, points[1], high))
            added.append(middle)
            low, high = np.concatenate([low, middle]), np.concatenate([middle, high])
        more = _writable(np.unique(np.concatenate(added + [np.zeros(0)])), grid)
        if more.size:
            self.report.warn(f"{more.size} energies added to {grid.size}, so that the heating numbers times the total give "
                             f"the heat of each particle and the rest to {HEATING_TOLERANCE:g}")
        if steps:
            self.report.warn(f"{len(steps)} intervals no wider than {NARROWEST:g} of their energy, the first at {min(steps) / 1e6:.6g} MeV, are not "
                             f"halved: between their ends the heat is off by more than {HEATING_TOLERANCE:g}")
        return union([grid, more])

    def heat(self, sources, entries, grid):
        """The cross sections, the productions and the energies left at the collision, times the cross section, on ``grid``."""
        sigma, short, local = {}, {}, np.zeros(grid.size)
        for mt, (x, y) in self.tables.items():
            start = int(np.searchsorted(grid, x[0], side="left"))
            sigma[mt] = (start, _onGrid(x, y, grid, start))
        for s in sources:
            mt, Q, on = s["mt"], s["Q"], sigma[s["mt"]][1]
            stated = np.zeros(grid.size)
            for yields, mean in s["stated"]:
                heat = mean(grid) if yields is None else _at(grid, *yields) * mean(grid)
                local += on * heat
                stated += heat
            if s["missing"] and mt != 18:
                local += on * np.clip(grid + Q - stated - self.carried(s["emitted"], grid), 0.0, None)
            elif s["nuclei"] and mt != LUMPED_MT:
                recoil = self.recoil(s, grid)
                local += on * recoil
                stated += recoil
            if mt == 18:
                local += on * s["fission"](grid)
            elif mt != LUMPED_MT and not s["missing"] and all(pid != "photon" for pid, _ in s["emitted"]):
                short[mt] = on * np.clip(grid + Q - stated - self.carried(s["emitted"], grid), 0.0, None)
        particles, whole = {}, local
        for pid, found in entries.items():
            production, heat = np.zeros(grid.size), np.zeros(grid.size)
            for e in sorted(found, key=lambda e: (e["mftype"] != 12 or pid != "n", e["mt"])):
                on = _at(grid, *e["yields"])
                production += on * sigma[e["mt"]][1]
                heat += on * sigma[e["mt"]][1] * self.meanOf(pid, e, grid)
            particles[pid] = production, heat
            whole = whole + heat
        return dict(sigma=sigma, short=short, total=np.sum([v for _, v in sigma.values()], axis=0),
                    local=local, particles=particles, all=whole)

    def residual(self, product, reaction, mt, Q, twoBody):
        """``(yields, mean energy on a grid)`` of a product that is not a light particle: ``None`` without a distribution,
        ``"lost"`` or empty when it cannot be had."""
        m = self.m
        from kika.hdf5.processing import _evaluated
        from kika.processing.heating import _Kinematics, _meanEnergyOf
        from kika.processing.tabulation import tabulateDistribution
        from kika.processing.tabulation.distribution import boostedLaw
        from kika.processing.tabulation.two_body import mirrored

        form = _evaluated(product.distribution)
        if isinstance(form, m.AngularTwoBody) and form.isRecoil:
            if twoBody is None:
                return "lost"
            angular, masses = twoBody
            return None, _twoBodyProduct(mirrored(angular), _otherBody(masses), self.options).meanEnergy
        if form is None or isinstance(form, (m.Unspecified, m.Branching3d)):
            return None
        mult = _multiplicity(product, mt, *self.ranges[mt], self.report)
        if mult is None:
            return ()
        awp = _massRatio(self.suite.PoPs, product.pid) if product.pid in self.suite.PoPs else float(
            m.zaFromPid(product.pid) % 1000)
        context = self.context(product, reaction, mt, Q, awp=awp)
        law = boostedLaw(form, context)
        if law is not None:
            return mult, law.meanEnergy
        tabulated = tabulateDistribution(form, context)
        if tabulated is None:
            return "lost"
        kinematics = _Kinematics(A=self.awr, Q=Q, awp=awp, photon=True)
        return mult, _Kept(lambda grid: _meanEnergyOf(tabulated, grid, kinematics))

    def meanOf(self, pid, e, grid):
        """A product entry's ⟨E'_lab⟩ on ``grid`` (eV): of the evaluation where it is stated in the
        centre of mass, of its tables otherwise."""
        if "parts" in e:
            each = [_at(grid, *part["yields"]) for part in e["parts"]]
            carried = sum(y * self.meanOf(pid, part, grid) for y, part in zip(each, e["parts"]))
            made = np.sum(each, axis=0)
            return np.divide(carried, made, out=np.zeros(grid.size), where=made > 0)
        if "mean" not in e:
            if e.get("law") is not None:
                e["mean"] = e["law"].meanEnergy
            else:
                from kika.processing.heating import _Kinematics, _meanEnergyOf

                awp = LIGHT_PARTICLE_AWP.get(pid, 1.0 if pid == "n" else 0.0)
                kinematics = _Kinematics(A=self.awr, Q=e["Q"], awp=awp, photon=True)
                e["mean"] = _Kept(lambda energies: _meanEnergyOf(e["form"], energies, kinematics))
        return e["mean"](grid)

    def missing(self, reaction, given):
        """``(pids, za)``: the particles the MT names and nothing distributes, and the nucleus the products leave out.

        Empty and 0 where the products listed add up to the target.
        """
        m = self.m
        from kika.hdf5.processing import _evaluated
        from kika.processing.gas_production import _PID_ZA, _named

        mt = int(reaction.ENDF_MT)
        if mt == 18:
            return ([] if "n" in given else ["n"]), 0
        named = _named(reaction)
        if named is None:
            return [], 0
        middle = 0.5 * sum(self.ranges[mt])
        rest = np.array([self.Z, self.A], dtype=float)
        counts = dict.fromkeys(_PID_ZA, 0.0)
        for product in reaction.outputChannel.products:
            if product.pid == "photon" or product.pid in counts and product.pid not in given:
                continue
            form = _evaluated(product.multiplicity) if product.multiplicity is not None else None
            y = float(form.evaluate(middle)) if form is not None else float(m.impliedMultiplicity(mt, product.pid) or 0)
            rest -= y * np.array(divmod(_PID_ZA.get(product.pid) or m.zaFromPid(product.pid), 1000))
            if product.pid in counts:
                counts[product.pid] += y
        pids = []
        if rest[1] > 0.5:
            for (pid, za), count in zip(_PID_ZA.items(), named):
                short = round(count - counts[pid])
                if short > 0:
                    pids.append(pid)
                    rest -= short * np.array(divmod(za, 1000))
        if mt == 102 and "photon" not in given:
            pids.append("photon")
        whole = np.round(rest)
        if np.any(np.abs(rest - whole) > 1e-3) or not 0 <= whole[0] <= whole[1]:
            self.report.warn(f"MT{mt}: its products do not add up to the target; what is left recoils unseen")
            return pids, 0
        return pids, int(1000 * whole[0] + whole[1])

    def checkQ(self, reaction, residual, Q):
        """Say so where the heat of a reaction rests on a stated Q that is not that of the masses."""
        from kika.processing.gas_production import _PID_ZA, _named

        masses = nuclearRestEnergy(self.za) - nuclearRestEnergy(residual) - sum(
            count * nuclearRestEnergy(za) for za, count in zip(_PID_ZA.values(), _named(reaction)))
        if abs(Q - masses) > Q_DISAGREEMENT:
            self.report.warn(f"MT{int(reaction.ENDF_MT)}: the evaluation states Q = {Q / 1e6:.4g} MeV and the masses give "
                             f"{masses / 1e6:.4g} MeV; the heat of the reaction rests on the first")

    def carried(self, emitted, grid):
        """The mean laboratory energy (eV per reaction) of the entries of one reaction."""
        return sum((_at(grid, *e["yields"]) * self.meanOf(pid, e, grid)
                    for pid, e in emitted), np.zeros(grid.size))

    def nuclei(self, residuals, mt):
        """``[(yields, rest energy)]`` of products listed without a distribution."""
        m = self.m
        lo, hi = self.ranges[mt]
        out = []
        for product in residuals:
            mult = _multiplicity(product, mt, lo, hi, self.report)
            if mult is None:
                continue
            za = m.zaFromPid(product.pid)
            try:
                M = nuclearRestEnergy(za)
            except KeyError:
                M = float(self.suite.PoPs[product.pid].mass.convertedTo("amu").value) * U_EV
            out.append((mult, M))
        return out

    def recoil(self, source, grid):
        """⟨E_R⟩ per reaction (eV) of the nuclei without a distribution, from the momentum of what is emitted.

        MT 5 does not say what leaves together: there the nuclei are as many and as heavy as the evaluation lists them.
        """
        from kika.processing.heating_ledger import Moments, momentsOf, momentumLeft, momentumRecoil, recoilEnergy
        from kika.processing.kinematics import NEUTRON_REST_ENERGY, Boost

        boost, found, Q = Boost(grid, self.awr, 0.0), [], source["Q"]
        for pid, e in ((pid, part) for pid, e in source["emitted"] for part in e.get("parts", [e])):
            mass = 0.0 if pid == "photon" else nuclearRestEnergy(1 if pid == "n" else self.m.zaFromPid(pid))
            law = e.get("law")
            if law is not None:
                moments = Moments(*law.moments(grid), True)
            else:
                moments = momentsOf(e["form"], boost, mass, Q)
            found.append((_at(grid, *e["yields"]), mass, moments))
        if source["mt"] != LUMPED_MT:
            return momentumRecoil(found, boost, Q)
        nuclei = [(_at(grid, *y), M) for y, M in source["nuclei"]]
        listed = np.sum([y for y, _ in nuclei], axis=0)
        left = np.clip(boost.masses - sum(y * mass for y, mass, _ in found), 0.0, None)
        mass = np.divide(np.sum([y * M for y, M in nuclei], axis=0), listed, out=left.copy(), where=listed > 0)
        # a tape that counts a residual per level lists several, and one whose yields do not add up, less than one
        number = np.minimum(np.maximum(listed, np.divide(left, mass, out=np.zeros(grid.size), where=mass > 0)), 1.0)
        return number * recoilEnergy(*momentumLeft(found, boost), np.maximum(mass, NEUTRON_REST_ENERGY), boost)

    def reportLumped(self, source, heat, grid):
        """Say what the nuclei of MT 5 without a distribution would heat by, which is not in the table."""
        apart, followed = heat["sigma"][source["mt"]][1] * self.recoil(source, grid), ("n", "photon")
        total, stays = heat["total"], heat["all"] - sum(heat["particles"][pid][1] for pid in followed)
        at, most = int(np.argmax(total)), int(np.argmax(np.divide(apart, total, out=np.zeros(grid.size), where=total > 0)))
        if not apart[most] > 0:
            return
        share = [100 * apart[at] / max(apart[at] + rest[at], 1e-300) for rest in (heat["all"], stays)]
        self.report.warn(
            f"MT{source['mt']}: the evaluation gives its residual nuclei no energy, and the heating does not have it. By the momentum of "
            f"what is emitted it would be {apart[at] / total[at] / 1e6:.3g} MeV per collision at {grid[at] / 1e6:.4g} MeV, where the cross "
            f"section is largest ({share[0]:.2g} % of the heat, {share[1]:.2g} % of what stays when neutrons and photons are followed), "
            f"and at most {apart[most] / total[most] / 1e6:.3g} MeV ({grid[most] / 1e6:.4g} MeV)")

    def fission(self, reaction, neutrons, Q):
        """The fragments' energy per fission (eV), a function of the grid."""
        data = reaction.outputChannel.fissionFragmentData
        releases = list(getattr(data, "fissionEnergyReleases", ()) or [])
        release = releases[0] if releases else None
        if release is not None and release.promptProductKE is not None and release.promptGammaEnergy is not None:
            return lambda grid: sum(np.array([float(part.evaluate(e)) for e in grid])
                                    for part in (release.promptProductKE, release.promptGammaEnergy))
        self.report.warn("MT18: no MF1/458; the fragments' share is the E + Q the neutrons leave, which "
                         "keeps the delayed betas and gammas local too")
        fissions = [("n", e) for e in neutrons if e["mt"] == 18]
        return lambda grid: np.clip(grid + Q - self.carried(fissions, grid), 0.0, None) if Q > 0 else np.zeros(grid.size)

    # --- one particle ------------------------------------------------------

    def particle(self, pid, ipt, entries, total, production, heat) -> ParticleProduction:
        m = self.m
        from kika.ace.model_adapter.encode import (_angularOf, _angularRecord, _chain, _correlatedRecord,
                                                   _frameOf, CORRELATED_LAWS)

        entries = sorted(entries, key=lambda e: (e["mftype"] != 12 or pid != "n", e["mt"]))
        reactions = []
        for e in entries:
            mt, form = e["mt"], e["form"]
            x, y = e["yields"]
            laws, numbers = _chain(form, {}, f"{pid} MT{mt}", self.ranges[mt])
            if any(n in CORRELATED_LAWS for n in numbers):
                angular, kind = _correlatedRecord(mt), -1
            else:
                angular = _angularRecord(_angularOf(form), mt, photon=pid == "photon")
                stated = getattr(angular, "_energies", None)
                kind = 0 if stated is None or len(stated) == 0 else 1
                angular = angular if kind == 1 else None
            frame = -1 if _frameOf(form) else 1
            yields = ProductYield(mftype=e["mftype"], mt_mult=mt, energies=np.asarray(x, dtype=float),
                                  values=np.asarray(y, dtype=float))
            reactions.append(ProductReaction(mt=mt, frame=frame, yield_=yields, angular_locator=kind,
                                             angular=angular, laws=laws))
        start = max(int(np.argmax(production > 0)) - 1, 0)
        heating = _perCollision(heat, total)
        return ParticleProduction(ipt=ipt, production_first_index=start + 1, production=production[start:],
                                  heating_first_index=start + 1, heating=heating[start:],
                                  reactions=reactions)

    def merged(self, pid, entries):
        """Entries of one reaction joined: yields added, laws a chain weighted by yield share."""
        m = self.m
        out, groups = [], {}
        for e in entries:
            groups.setdefault(e["mt"], []).append(e)
        for mt in sorted(groups, key=lambda k: entries.index(groups[k][0])):
            group = groups[mt]
            if len(group) == 1:
                out.append(group[0])
                continue
            from kika.ace.model_adapter.encode import _frameOf

            frames = {_frameOf(e["form"]) for e in group}
            if len(frames) > 1:
                raise NotImplementedError(f"MT{mt} {pid}: products in both frames cannot share one entry")
            xs = np.unique(np.concatenate([e["yields"][0] for e in group]))
            each = [_at(xs, *e["yields"]) for e in group]
            total = np.sum(each, axis=0)
            if any(isinstance(e["form"], m.DistributionMixture) for e in group):
                raise NotImplementedError(f"MT{mt} {pid}: a law chain inside a joined entry")
            terms = []
            for form, y in zip(_alike([e["form"] for e in group]), each):
                weight = m.XYs1d(xs=xs, ys=np.divide(y, total, out=np.zeros(xs.size), where=total > 0))
                terms.append(m.Weighted(weight=weight, functional=form))
            joined = {**{k: v for k, v in group[0].items() if k not in ("mean", "moments")}, "parts": group}
            joined["form"] = m.DistributionMixture(weighted=terms, label="MonteCarlo")
            joined["yields"] = (xs, total)
            out.append(joined)
            self.report.warn(f"MT{mt}: {len(group)} {pid} products joined in one entry (a chain of laws)")
        return out

    def withDelayed(self, entries):
        """MT18's prompt neutrons joined with the delayed families into one entry (law chain)."""
        m = self.m
        out = []
        for e in entries:
            if e["mt"] != 18:
                out.append(e)
                continue
            data = e["reaction"].outputChannel.fissionFragmentData
            families, unspectred = [], []
            for family in (getattr(data, "delayedNeutrons", ()) or []):
                product = family.product
                if product is None or product.distribution is None or not len(product.distribution):
                    unspectred.append(family.label)
                    continue
                mult = _multiplicity(product, 18, *self.ranges[18], self.report)
                made = None if mult is None else self.tabulated(product, e["reaction"], 18, e["Q"], mult)
                if made is None:
                    continue
                families.append((made["form"], mult))
            if unspectred:
                e = self.withTotalNu(e, families, unspectred)
            if not families:
                out.append(e)
                continue
            xs = np.unique(np.concatenate([e["yields"][0]] + [f[1][0] for f in families]))
            prompt = _at(xs, *e["yields"], outside="hold")
            each = [_at(xs, *f[1], outside="hold") for f in families]
            totalNu = prompt + np.sum(each, axis=0)
            forms = _alike([e["form"]] + [f[0] for f in families])
            terms = []
            for form, nu in zip(forms, [prompt] + each):
                weight = m.XYs1d(xs=xs, ys=np.divide(nu, totalNu, out=np.zeros(xs.size), where=totalNu > 0))
                functional = form
                if isinstance(form, m.DistributionMixture):
                    raise NotImplementedError("MT18: a prompt law chain with delayed families")
                terms.append(m.Weighted(weight=weight, functional=functional))
            joined = {**e, "parts": [e] + [dict(form=form, yields=y, Q=e["Q"]) for form, y in families]}
            joined["form"] = m.DistributionMixture(weighted=terms, label="MonteCarlo")
            joined["yields"] = (xs, totalNu)
            out.append(joined)
            self.report.warn(f"MT18: {len(families)} delayed families written with the prompt neutrons, "
                             f"yield nu_p + nu_d and one law each")
        return out


    def withTotalNu(self, e, families, labels):
        """The fission neutrons with the delayed ones that have no spectrum counted among the prompt ones."""
        from kika.hdf5.processing import _evaluated

        summed = self.suite.sums.multiplicitySums.byENDF_MT(455)
        form = _evaluated(summed.multiplicity) if summed is not None else None
        if form is None:
            self.report.lost(f"MT18: delayed families {', '.join(labels)} have neither a yield nor a spectrum; "
                             f"their neutrons are not written")
            return e
        delayed = _linlin(form)
        xs = np.unique(np.concatenate([e["yields"][0], delayed[0]] + [y[0] for _, y in families]))
        prompt = _at(xs, *e["yields"], outside="hold")
        rest = _at(xs, *delayed, outside="hold") - np.sum([_at(xs, *y, outside="hold") for _, y in families], axis=0)
        rest = np.clip(rest, 0.0, None)
        share = np.divide(rest, prompt + rest, out=np.zeros(xs.size), where=prompt + rest > 0)
        self.report.approximated(f"MT18: delayed families {', '.join(labels)} have no spectrum; their neutrons, up to "
                                 f"{100 * share.max():.2g} % of the total, are written with the prompt spectrum")
        out = {k: v for k, v in e.items() if k != "mean"}
        out["yields"] = (xs, prompt + rest)
        return out


class _NoLightResiduals:
    """A reaction seen without its light products, for :func:`_cascadePhotons`."""

    def __init__(self, reaction):
        self._r = reaction
        self.ENDF_MT = reaction.ENDF_MT
        self.crossSection = reaction.crossSection
        light = {pid for pid, _ in PARTICLES}
        channel = copy.copy(reaction.outputChannel)
        products = [p for p in reaction.outputChannel.products if p.pid not in light]
        self.outputChannel = _Channel(products)


class _Channel:
    def __init__(self, products):
        self.products = products


def _lineTable(lines, lo, hi):
    """Photon lines ``[(energy, yield)]`` as the outgoing-energy tables of law 4 at ``lo`` and ``hi``.

    Each line is discrete with probability ``yield / sum(yield)``; a line repeated
    in the cascade (the same energy from two paths) is one line with both yields.
    """
    m = _m()
    merged = {}
    for energy, y in lines:
        merged[energy] = merged.get(energy, 0.0) + y
    energies = np.array(sorted(merged))
    p = np.array([merged[e] for e in energies])
    p = p / p.sum()
    cdf = np.cumsum(p)
    cdf[-1] = 1.0
    tables = [m.Xs_pdf_cdf1d(xs=energies, pdf=p, cdf=cdf, interpolation=m.Interpolation.flat,
                             numberOfDiscrete=energies.size, outerDomainValue=float(e)) for e in (lo, hi)]
    return m.XYs2d(function1ds=tables)


def _isotropicLab(lo, hi):
    from kika.hdf5.processing import _isotropicPhotonAngle

    return _isotropicPhotonAngle(lo, hi)


def _linesAsTables(form, lo, hi):
    """Photon lines stated as discrete energies → law-4 tables of one discrete line each."""
    m = _m()
    if isinstance(form, m.DistributionMixture):
        for term in form.weighted:
            term.functional = _linesAsTables(term.functional, lo, hi)
        return form
    if isinstance(form, m.Uncorrelated) and isinstance(form.energy, (m.DiscretePhotonEnergy, m.DiscreteGamma)):
        energy = form.energy
        if isinstance(energy, m.DiscretePhotonEnergy) and int(energy.primaryFlag) != 0:
            raise NotImplementedError("a primary photon (its energy moves with the incident energy) in a .u table")
        value = float(energy.energy if isinstance(energy, m.DiscretePhotonEnergy) else energy.value)
        return m.Uncorrelated(angular=form.angular, energy=_lineTable([(value, 1.0)], lo, hi),
                              label=form.label, productFrame=form.productFrame)
    if isinstance(form, m.Uncorrelated) and isinstance(form.energy, m.PrimaryGamma):
        raise NotImplementedError("a primary photon (its energy moves with the incident energy) in a .u table")
    return form


def _correlated(form) -> bool:
    m = _m()
    return isinstance(form, (m.EnergyAngularMC, m.KalbachMann))


def _alike(forms):
    """The forms of one chain of laws: if one has its cosines in the energy law, all of them."""
    from kika.processing.tabulation.correlated import isotropicEnergyAngular

    if not any(map(_correlated, forms)):
        return forms
    return [form if _correlated(form) else isotropicEnergyAngular(form) for form in forms]


def photonuclearTable(suite, *, report=None, options=None) -> PhotonuclearAce:
    """The contents of the ``.u`` table of a photonuclear evaluation (``suite.projectile == 'photon'``).

    Returns a :class:`PhotonuclearAce` without header or XSS; the report says
    what was left out or approximated, and why.
    """
    m = _m()
    from kika.processing.tabulation import TabulationOptions

    if getattr(suite, "projectile", None) != "photon":
        raise ValueError(f"a photonuclear table needs a photon projectile, not {suite.projectile!r}")
    report = report if report is not None else m.ConversionReport()
    builder = _Builder(suite, report, options or TabulationOptions())
    table = builder.build()
    table.report = report
    table.awr = builder.awr
    return table
