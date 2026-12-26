"""The products of a reaction that the evaluation lists twice.

H-2 of JENDL-5 gives the two neutrons and the proton of (n,2n) as LAW=7 tables and, above
20 MeV, again as a three-body phase space: four neutrons out of three nucleons. Each list is
whole by itself, so one is written at each energy, the one whose energies add up to E + Q.
"""
from __future__ import annotations

import numpy as np

from kika import algebra

from .exceptions import HDF5FormatError
from .names import MONTE_CARLO_LABEL

__all__ = ["listByEnergy", "oneList"]

_NUCLEONS = {"n": 1, "H1": 1, "H2": 2, "H3": 3, "He3": 3, "He4": 4}
#: Where the energies of a list are added, in parts of an interval between two yields' energies.
_INSIDE = (np.arange(5) + 0.5) / 5


def _lists(products):
    """The light products as lists of one of each particle, or ``None`` if no particle comes twice."""
    byParticle = {}
    for product in products:
        if product.pid in _NUCLEONS:
            byParticle.setdefault(product.pid, []).append(product)
    counts = {len(found) for found in byParticle.values()}
    if len(counts) != 1 or counts == {1}:
        return None
    return list(zip(*byParticle.values()))


def _yields(product, at):
    from kika.nuclear_data import model as m

    form = product.multiplicity.form
    if not isinstance(form, (m.XYs1d, m.Regions1d)):
        return None
    x, y, pairs = form.toEndfRegions()
    if any(code != algebra.LINLIN for _, code in pairs):
        return None
    return algebra.evaluate(np.asarray(x, dtype=float), np.asarray(y, dtype=float), algebra.LINLIN, at)


def _pieces(lists, available):
    """``[(low, high, the lists that are whole there)]``, or ``None`` where no energy has two of them."""
    if any(p.multiplicity is None or not hasattr(p.multiplicity.form, "toEndfRegions") for one in lists for p in one):
        return None
    edges = np.unique(np.concatenate([p.multiplicity.form.toEndfRegions()[0] for one in lists for p in one]))
    pieces = []
    for low, high in zip(edges[:-1], edges[1:]):
        at, whole = low + _INSIDE * (high - low), []
        for k, one in enumerate(lists):
            yields = [_yields(p, at) for p in one]
            if any(y is None or np.ptp(y) != 0.0 for y in yields):
                return None
            nucleons = sum(y[0] * _NUCLEONS[p.pid] for y, p in zip(yields, one))
            if nucleons == available:
                whole.append(k)
            elif nucleons != 0.0:
                return None
        if not whole:
            return None
        pieces.append((float(low), float(high), whole))
    return pieces if any(len(whole) > 1 for _, _, whole in pieces) else None


def _imbalance(one, tabulated, low, high, awr, Q):
    """How far the energies of a list are from ``E + Q``, over it, at the worst energy inside an interval."""
    from kika.processing.heating_ledger import meanLabEnergy
    from kika.processing.tabulation.distribution import LIGHT_PARTICLE_AWP

    at = low + _INSIDE * (high - low)
    emitted = sum(_yields(p, at) * meanLabEnergy(tabulated(p).distribution[MONTE_CARLO_LABEL], at, awr=awr,
                                                 awp=LIGHT_PARTICLE_AWP.get(p.pid, 1.0), Q=Q) for p in one)
    return float(np.max(np.abs(emitted / (at + Q) - 1.0)))


def _laboratory(form, low, high, awp, awr, Q, options, report, what):
    """The joint tables of ``form`` in the laboratory between two incident energies."""
    from kika._constants import NEUTRON_MASS_AMU
    from kika.nuclear_data import model as m
    from kika.processing.tabulation.check import TableChecks, checkJoint
    from kika.processing.tabulation.two_frames import PhaseSpace, tabulateJoint

    if isinstance(form, m.EnergyAngularMC) and form.productFrame == m.Frame.lab:
        inside = [i for i, t in enumerate(form.energy.function1ds) if low <= t.outerDomainValue <= high]
        spectra = [form.energy.function1ds[i] for i in inside]
        if inside and spectra[0].outerDomainValue == low and spectra[-1].outerDomainValue == high:
            return spectra, [form.energyAngular.function2ds[i] for i in inside]
    elif isinstance(form, m.Uncorrelated) and isinstance(form.energy, m.NBodyPhaseSpace):
        law = PhaseSpace(int(form.energy.numberOfProducts), float(form.energy.mass.value) / NEUTRON_MASS_AMU,
                         awp, awr, Q, low, high)
        made, _ = tabulateJoint(law, options)
        checks = TableChecks()
        checkJoint(law, made, checks, options, what=what)
        for kind, (count, distance) in checks.found.items():
            report.tablesChecked(kind, count, distance)
        return list(made.energy.function1ds), list(made.energyAngular.function2ds)
    raise HDF5FormatError(f"{what}: listed twice, and a {type(form).__name__} cannot follow the other list at "
                          f"{low:g} eV")


def listByEnergy(evaluated, mt, awr, target, Q, tabulated):
    """``(lists, chosen, said)``: the lists of light products, ``[(low, high, which one)]`` and why; or ``None`` if there is one.

    ``evaluated`` are the products as the evaluation gives them, ``target`` the target's
    nucleons, and ``tabulated(product)`` gives one with its Monte Carlo form. There is one
    unless each list has by itself every nucleon there is, or none, at every energy.
    """
    lists = _lists(evaluated)
    pieces = lists and _pieces(lists, target + 1)
    if not pieces:
        return None
    if Q is None:
        raise HDF5FormatError(f"MT{mt}: products listed twice in a reaction without a Q value")
    chosen, said = [], []
    for low, high, whole in pieces:
        off = {k: _imbalance(lists[k], tabulated, low, high, awr, Q) for k in whole} if len(whole) > 1 else {whole[0]: 0.0}
        best = min(off, key=off.get)
        if len(whole) > 1:
            said.append(f"between {low:.6g} and {high:.6g} eV the energies of list {best + 1} add up to E + Q within "
                        f"{off[best]:.1e}, those of the other within {max(off.values()):.1e}")
        if chosen and chosen[-1][2] == best:
            chosen[-1] = (chosen[-1][0], high, best)
        else:
            chosen.append((low, high, best))
    return lists, chosen, said


def oneList(evaluated, channel, mt, awr, target, Q, options, report, tabulated) -> None:
    """Leave in ``channel`` one list of the light products of a reaction that states two or more (:func:`listByEnergy`)."""
    from copy import copy

    from kika.nuclear_data import model as m
    from kika.processing.heating_ledger import LISTED_TWICE
    from kika.processing.tabulation.distribution import LIGHT_PARTICLE_AWP

    found = listByEnergy(evaluated, mt, awr, target, Q, tabulated)
    if found is None:
        return
    lists, chosen, said = found
    products, whole = channel.products.products, []
    for slot, pid in enumerate(p.pid for p in lists[0]):
        what = f"MT{mt} {pid}"
        yields = {float(_yields(lists[k][slot], np.array([(low + high) / 2]))[0]) for low, high, k in chosen}
        if len(yields) != 1:
            raise HDF5FormatError(f"{what}: listed twice with different yields")
        spectra, angular = [], []
        for low, high, k in chosen:
            made = tabulated(lists[k][slot])
            s, a = _laboratory(made.distribution[MONTE_CARLO_LABEL], low, high, LIGHT_PARTICLE_AWP.get(pid, 1.0), awr, Q,
                               options, report, what)
            if spectra:
                below = float(np.nextafter(low, 0.0))
                spectra[-1], angular[-1] = copy(spectra[-1]), copy(angular[-1])
                spectra[-1].outerDomainValue = angular[-1].outerDomainValue = below
            spectra, angular = spectra + s, angular + a
        kept = next((p for p in products if p.pid == pid), None) or tabulated(lists[0][slot])
        whole.append(kept)
        kept.distribution[MONTE_CARLO_LABEL] = m.EnergyAngularMC(
            energy=m.XYs2d(function1ds=spectra), energyAngular=m.XYs3d(function2ds=angular),
            label=MONTE_CARLO_LABEL, productFrame=m.Frame.lab)
        kept.multiplicity = m.Multiplicity(form=m.XYs1d(
            xs=np.array([chosen[0][0], chosen[-1][1]]), ys=np.full(2, yields.pop())))
        products[:] = [p for p in products if p.pid != pid or p is kept]
    whole[0].provenance.attributes[LISTED_TWICE] = whole
    report.approximated(f"MT{mt}: the evaluation lists the products {len(lists)} times, with more nucleons than there are; "
                        f"one list is written at each energy, the one whose energies add up ("
                        + "; ".join(said) + ")")
