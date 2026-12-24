"""One product's evaluated distribution → its Monte Carlo form (ACER's job).

:func:`tabulateDistribution` dispatches on the §18 form:

=====================================  =========================================
evaluated                              Monte Carlo (label ``MonteCarlo``)
=====================================  =========================================
angularTwoBody, elastic                angularTwoBody of mu tables
angularTwoBody, a level (MT 51-90,     uncorrelated: mu tables and
600-848, 875-890) or MT 103-107        :class:`LevelEnergy`
angularTwoBody, a light recoil         the same with the partner's mu mirrored;
                                       after a capture, tables in E'
uncorrelated                           uncorrelated of tables (or kept laws);
                                       a ``weightedFunctionals`` energy becomes
                                       a :class:`DistributionMixture`
KalbachMann                            KalbachMann of tables, slope added
energyAngular / angularEnergy          energyAngularMC
the last three in the centre of mass   energyAngularMC in the laboratory
of a photon and its target             (:mod:`.boosted`)
=====================================  =========================================

The level kinematics are two-body ones, ``threshold = -(A+1)/A Q`` with the sign
of ``Q`` and ``massRatio = (A/(A+1))**2`` for a neutron, ``A`` the target's
atomic weight ratio. A product kika does not tabulate (``unspecified``, a
heavy recoil, a branching) is reported and left without a Monte Carlo form.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from .angular import tabulateAngular
from .boosted import boostedProduct, tabulateBoosted
from .correlated import tabulateAngularEnergy, tabulateEnergyAngular, tabulateKalbachMann
from .check import TableChecks, checkBoosted, checkBoostedBetween, checkJoint, checkTables
from .energy import tabulateEnergy
from .photon_lines import PhotonLines
from .incident import checkedLaws
from .two_frames import TwoFrames, tabulateJoint
from .tables import TabulationOptions
from .two_body import captureResidual, captureResidualError, lessRecoil, mirrored

__all__ = ["TabulationContext", "boostedLaw", "tabulateBoostedLaw", "tabulateDistribution", "isLevelMT", "levelEnergy",
           "MONTE_CARLO_LABEL"]

MONTE_CARLO_LABEL = "MonteCarlo"

#: The report counts the angular distributions whose negative part is above this share of their integral.
NEGATIVE_NOTED = 1.0e-3


def _m():
    from kika.nuclear_data import model

    return model


def isLevelMT(mt: int) -> bool:
    """A discrete-level two-body reaction: the outgoing particle's energy follows from Q.

    Parameters
    ----------
    mt
        Reaction number.

    Returns
    -------
    bool
        True for MT 51 to 90, 600 to 648, 650 to 698, 700 to 748, 750 to 798, 800
        to 848 and 875 to 890.
    """
    return 51 <= mt <= 90 or 600 <= mt <= 648 or 650 <= mt <= 698 or 700 <= mt <= 748 \
        or 750 <= mt <= 798 or 800 <= mt <= 848 or 875 <= mt <= 890


#: The light charged particles' mass ratios to the neutron (AWP), where the evaluation gives none
LIGHT_PARTICLE_AWP = {"H1": 0.99862347, "H2": 1.99626, "H3": 2.98960, "He3": 2.98903, "He4": 3.96713}


def levelEnergy(Q: float, awr: float, awp: float = 1.0):
    """The centre-of-mass energy of the particle a level reaction emits, ``C2 (E - C1)``.

    ``C1 = -(A+1)/A Q``, negative where the reaction gives energy out (a level below
    an isomeric target's), and ``C2 = A (A+1-awp)/(A+1)²``, the residual taking the
    rest of the mass: ``(A/(A+1))²`` for a neutron. ACE laws 3 and 33, after
    ``openmc/data/reaction.py``, with the sign of Q.

    Parameters
    ----------
    Q
        Reaction Q in eV.
    awr
        Target mass ratio ``A``.
    awp
        Mass ratio of the emitted particle to the neutron. 1.0 (the default) means
        a neutron.

    Returns
    -------
    LevelEnergy
        The model law with ``threshold`` in eV (``C1``) and the dimensionless
        ``massRatio`` (``C2``): the outgoing centre-of-mass energy is
        ``massRatio * (E - threshold)`` for an incident energy ``E`` in eV.
    """
    A = float(awr)
    threshold = -(A + 1.0) / A * float(Q)
    if awp == 1.0:
        return _m().LevelEnergy(threshold=threshold, massRatio=(A / (A + 1.0)) ** 2)
    return _m().LevelEnergy(threshold=threshold,
                            massRatio=A * (A + 1.0 - float(awp)) / (A + 1.0) ** 2)


@dataclass
class TabulationContext:
    """What a tabulation needs beyond the form: the reaction and the nuclide.

    Attributes
    ----------
    awr : float
        Target mass ratio.
    zaTarget : int
        ZA (``1000 Z + A``) of the target.
    mt : int
        Reaction number.
    Q : float or None
        Reaction Q in eV. Without it a level reaction (see :func:`isLevelMT`) and
        a two-body photon get no Monte Carlo form.
    pid : str
        Identifier of the product: ``"n"`` (default), ``"photon"`` or a light
        particle (``"H1"``, ``"H2"``, ``"H3"``, ``"He3"``, ``"He4"``).
    zaEmitted : int
        ZA of the emitted particle, for Kalbach's systematics. Default 1.
    discrete : sequence of int or None
        Per incident energy, how many leading outgoing points of a joint distribution
        in energy and cosine are lines.
    lines : PhotonLines or None
        Which line each leading outgoing point of a spectrum is.
    options : TabulationOptions
        Default ``TabulationOptions()``.
    report
        A ``ConversionReport``: gets a line when negative densities were clipped, and
        the count of the finished tables read again; None records nothing.
    projectile : {"n", "photon"}
        With ``"photon"`` a product with an energy distribution stated in the centre of
        mass is tabulated in the laboratory.
    awp : float or None
        Mass ratio of the product to the neutron, as the evaluation states it.
        None takes kika's own for a light charged particle.
    partner : tuple or None
        ``(pid, evaluated form)`` of the other body, for a recoil. Without it a
        recoil gets no Monte Carlo form.
    bindingEnergy : bool
        A primary photon's stated value is the binding energy (MF12, LP=2), from
        which the recoil is still to be taken; otherwise it is the photon's energy.
    laboratoryEnergy : bool
        The outgoing energy of an uncorrelated product is in the laboratory whatever the
        frame of the form, which is then its cosine's (File 5 with File 4).
    fileSix : bool
        The product is stated in File 6, where a particle's INT=2 between incident energies
        is read by unit base; a photon's, and a File 5 neutron's, at a fixed outgoing energy.
    production : callable or None
        ``production(E)``: how much of the product is made at an incident energy (eV), in any
        unit. With a photon projectile a larger error is allowed between incident energies
        where little is made. None allows the same everywhere.
    """

    awr: float
    zaTarget: int
    mt: int
    Q: Optional[float] = None
    pid: str = "n"
    zaEmitted: int = 1
    discrete: Optional[Sequence[int]] = None
    lines: Optional[PhotonLines] = None
    options: TabulationOptions = field(default_factory=TabulationOptions)
    report: Optional[object] = None
    projectile: str = "n"
    awp: Optional[float] = None
    partner: Optional[tuple] = None
    bindingEnergy: bool = False
    laboratoryEnergy: bool = False
    fileSix: bool = False
    production: Optional[Callable[[float], float]] = None

    @property
    def massRatio(self) -> float:
        """The product's mass in neutron masses, for a neutron or a light charged particle."""
        return 1.0 if self.pid == "n" else self.awp or LIGHT_PARTICLE_AWP.get(self.pid, 1.0)


def _say(context, message):
    if context.report is not None:
        context.report.approximated(message)


def _sayNegative(context, negative, what="angular distribution"):
    if negative:
        part, energy = max(negative)
        many = sum(p > NEGATIVE_NOTED for p, _ in negative)
        _say(context, f"MT{context.mt} {context.pid}: the evaluation's {what} is negative somewhere at "
                      f"{len(negative)} incident energies, at {many} by more than {NEGATIVE_NOTED:g} of its integral "
                      f"(up to {part:.1e}, at {energy:.4g} eV); its positive part is written, normalised")


def _check(form, made, context, negative=()):
    checks = TableChecks()
    checkTables(form, made, checks, context.options, what=f"MT{context.mt} {context.pid}", negative=negative,
                discrete=context.discrete, zaEmitted=context.zaEmitted, zaTarget=context.zaTarget)
    _report(checks, context)


def _report(checks, context):
    if context.report is not None:
        for kind, (count, distance) in checks.found.items():
            context.report.tablesChecked(kind, count, distance)


def _checkJoint(law, made, context):
    checks = TableChecks()
    checkJoint(law, made, checks, context.options, what=f"MT{context.mt} {context.pid}")
    _report(checks, context)


def _uncorrelated(angular, energy, frame, context):
    m = _m()
    tabAngular, negative = tabulateAngular(angular, context.options)
    _check(angular, tabAngular, context)
    _sayNegative(context, negative)
    cartesian = context.pid == "photon" or context.pid == "n" and not context.fileSix
    tabEnergy, clippedE = tabulateEnergy(energy, context.options, awr=context.awr,
                                         lines=context.lines, cartesian=cartesian,
                                         what=f"MT{context.mt} {context.pid}")
    _check(energy, tabEnergy, context)
    if context.bindingEnergy and isinstance(energy, m.PrimaryGamma):
        tabEnergy.energy = lessRecoil(energy.value, context.awr)
    if clippedE:
        _say(context, f"MT{context.mt} {context.pid}: {clippedE} tables had negative "
                      f"densities set to zero before normalising")
    return m.Uncorrelated(angular=tabAngular, energy=tabEnergy, label=MONTE_CARLO_LABEL,
                          productFrame=frame)


def boostedLaw(form, context: TabulationContext):
    """The :class:`.boosted.BoostedProduct` of a form an incident photon's product has in the centre of mass.

    Parameters
    ----------
    form
        The product's evaluated distribution.
    context : TabulationContext
        The reaction and nuclide.

    Returns
    -------
    BoostedProduct or None
        None for another projectile, a form in the laboratory, or a two-body or empty one.
    """
    from ..kinematics import NEUTRON_REST_ENERGY

    m = _m()
    if context.projectile != "photon" or not isinstance(form, (m.KalbachMann, m.EnergyAngular, m.Uncorrelated)) \
            or form.productFrame != m.Frame.centerOfMass:
        return None
    if context.discrete is not None and any(context.discrete):
        raise NotImplementedError(f"MT{context.mt} {context.pid}: lines in the centre of mass of a photon and its target")
    mass = 0.0 if context.pid == "photon" else context.massRatio * NEUTRON_REST_ENERGY
    return boostedProduct(form, A=context.awr, mass=mass, zaEmitted=context.zaEmitted, zaTarget=context.zaTarget)


def tabulateBoostedLaw(law, context: TabulationContext):
    """The checked tables in the laboratory of a :class:`.boosted.BoostedProduct` or :class:`.boosted.TwoBodyProduct`."""
    what = f"MT{context.mt} {context.pid}"
    made, emissions = tabulateBoosted(law, context.options, production=context.production)
    checks = TableChecks()
    checkBoosted(emissions, made, checks, context.options, what=what)
    far = checkBoostedBetween(law, made, checks, context.options, production=context.production, what=what)
    _report(checks, context)
    added = len(emissions) - law.energies.size
    if added or far:
        less = ""
        if far:
            energy, distance = max(far, key=lambda f: f[1])
            less = (f"; where its channel has just opened, between {len(far)} pairs of them nearer than {law.width:.1e} of "
                    f"their energy up to {distance:.1e} of the emission is read out of place (at {energy:.7g} eV)")
        _say(context, f"{what}: {added} incident energies added to the {law.energies.size} of the evaluation, so that "
                      f"unit base between them gives its distribution in the laboratory{less}")
    return made


def _twoFrames(form, context):
    m = _m()
    if not isinstance(form.angular, m.Isotropic2d) or not hasattr(form.energy, "outgoingGrid"):
        raise ValueError("a cosine in the centre of mass with an energy in the laboratory is supported for an "
                         "isotropic cosine and a parametrised energy law")
    law = TwoFrames(form.energy, context.awr)
    tabulated, share = tabulateJoint(law, context.options)
    _checkJoint(law, tabulated, context)
    _say(context, f"MT{context.mt} {context.pid}: the evaluation gives the cosine in the centre of mass and the "
                  f"energy in the laboratory; written in the laboratory, without the cosines that cannot occur "
                  f"(at most {share:.1e} of the emission)")
    return tabulated


def _recoil(context):
    """The light residual of a two-body reaction, from the other body's distribution."""
    m = _m()
    pid, form = context.partner
    stated = mirrored(form.angular)
    angular, negative = tabulateAngular(stated, context.options)
    _check(stated, angular, context)
    _sayNegative(context, negative)
    if isinstance(angular, m.Isotropic2d):
        angular, _ = tabulateAngular(_isotropicXYs2d(), context.options)
    if pid == "photon":
        stated = getattr(getattr(form, "energy", None), "value", None)
        photon = lessRecoil(context.Q, context.awr) if stated is None else float(stated)
        incident = angular.outerDomainValues
        energy = captureResidual(photon, context.awr, incident[0], incident[-1])
        error = captureResidualError(photon, context.awr, context.massRatio, incident[-1])
        _say(context, f"MT{context.mt} {context.pid}: the residual of the capture is written as an energy in the "
                      f"centre of mass; its mean laboratory energy is off by up to {error:.1e} "
                      f"at {incident[-1]:.3g} eV")
    else:
        energy = levelEnergy(context.Q, context.awr, context.massRatio)
    return m.Uncorrelated(angular=angular, energy=energy, label=MONTE_CARLO_LABEL,
                          productFrame=m.Frame.centerOfMass)


def tabulateDistribution(form, context: TabulationContext):
    """One evaluated form → its Monte Carlo form, or ``None`` when there is none to give.

    Parameters
    ----------
    form
        The product's evaluated distribution (two-body angular, uncorrelated,
        Kalbach-Mann, energy-angular or angle-energy). Energies in eV.
    context : TabulationContext
        The reaction and nuclide.

    Returns
    -------
    object or None
        The form labelled ``"MonteCarlo"``. None for a heavy recoil, an unspecified or
        branching product, a two-body product that is neither elastic, a level or
        a MT 103-107 reaction, nor a photon with Q and awr known.

    Raises
    ------
    TypeError
        If *form* is of a type with no tabulation.
    TableCheckError
        If a finished table, read again, is farther from the evaluation than its
        tolerance (:mod:`.check`).
    """
    m = _m()
    options = context.options
    boosted = boostedLaw(form, context)
    if boosted is not None:
        return tabulateBoostedLaw(boosted, context)
    if isinstance(form, m.AngularTwoBody):
        if form.isRecoil:
            known = context.partner is not None and context.pid in LIGHT_PARTICLE_AWP and context.Q is not None
            return _recoil(context) if known else None
        tabAngular, negative = tabulateAngular(form.angular, options)
        _check(form.angular, tabAngular, context)
        _sayNegative(context, negative)
        if context.mt == 2:
            if isinstance(tabAngular, m.Isotropic2d):
                tabAngular, _ = tabulateAngular(_isotropicXYs2d(), options)
            return m.AngularTwoBody(angular=tabAngular, productFrame=form.productFrame,
                                    label=MONTE_CARLO_LABEL)
        if (isLevelMT(context.mt) or 103 <= context.mt <= 107) and context.Q is not None:
            awp = context.massRatio
            if isinstance(tabAngular, m.Isotropic2d) and awp != 1.0:
                tabAngular, _ = tabulateAngular(_isotropicXYs2d(), options)
            return m.Uncorrelated(angular=tabAngular, energy=levelEnergy(context.Q, context.awr, awp),
                                  label=MONTE_CARLO_LABEL, productFrame=form.productFrame)
        if context.pid == "photon" and context.Q is not None and context.awr is not None:
            # A two-body photon (H-1 capture, MF6 LAW=2): one line per incident
            # energy, E_gamma = Q - Q^2/(2(A+1) m_n c^2) + A/(A+1) E -- a primary
            # photon, which is what ACER's table holds (2 223 300 eV at thermal).
            if isinstance(tabAngular, m.Isotropic2d):
                tabAngular, _ = tabulateAngular(_isotropicXYs2d(), options)
            return m.Uncorrelated(angular=tabAngular,
                                  energy=m.DiscretePhotonEnergy(primaryFlag=2,
                                                                energy=lessRecoil(context.Q, context.awr),
                                                                atomicWeightRatio=float(context.awr)),
                                  label=MONTE_CARLO_LABEL, productFrame=m.Frame.lab)
        return None
    if isinstance(form, m.Uncorrelated):
        energy = form.energy
        if context.laboratoryEnergy and form.productFrame == m.Frame.centerOfMass:
            return _twoFrames(form, context)
        if (context.pid == "photon" and context.mt == 102
                and isinstance(energy, m.PrimaryGamma)):
            # Same massless-photon frame convention as the two-body branch
            # above, with the explicitly stated canonical binding retained.
            return _uncorrelated(form.angular, energy, m.Frame.lab, context)
        if isinstance(energy, m.WeightedFunctionals):
            terms = []
            for term in energy.weighted:
                piece = _uncorrelated(form.angular, term.functional, form.productFrame, context)
                terms.append(m.Weighted(weight=term.weight, functional=piece))
            return m.DistributionMixture(weighted=terms, label=MONTE_CARLO_LABEL)
        return _uncorrelated(form.angular, energy, form.productFrame, context)
    if isinstance(form, (m.KalbachMann, m.EnergyAngular, m.AngularEnergy)):
        checkedLaws(form.f if isinstance(form, m.KalbachMann) else form.xys3d, (2, 12, 22),
                    f"MT{context.mt} {context.pid}")
        if isinstance(form, m.KalbachMann):
            if context.projectile == "photon":
                raise NotImplementedError(f"MT{context.mt} {context.pid}: a photon's Kalbach-Mann in the laboratory")
            tabulated, negative = tabulateKalbachMann(form, options, zaEmitted=context.zaEmitted,
                                                      zaTarget=context.zaTarget, discrete=context.discrete)
        elif isinstance(form, m.EnergyAngular):
            tabulated, negative = tabulateEnergyAngular(form, options, discrete=context.discrete)
        else:
            tabulated, negative = tabulateAngularEnergy(form, options)
        _check(form, tabulated, context, negative)
        _sayNegative(context, negative, "distribution in energy and cosine")
        return tabulated
    if isinstance(form, (m.Unspecified, m.Branching3d)):
        return None
    raise TypeError(f"no tabulation for a {type(form).__name__}")


def _isotropicXYs2d():
    m = _m()
    return m.XYs2d(function1ds=[
        m.XYs1d(xs=[-1.0, 1.0], ys=[0.5, 0.5], outerDomainValue=1e-5),
        m.XYs1d(xs=[-1.0, 1.0], ys=[0.5, 0.5], outerDomainValue=2e7)])
