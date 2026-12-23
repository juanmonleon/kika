"""Photon production of the reactions, as the transport tables need it."""
from __future__ import annotations

__all__ = ["requirePhotons", "noteDelayedPhotons", "notePhotons", "productions", "productionOf", "SIGMA_GAMMA"]

#: Provenance attribute of a processed photon of MF13: its production ``(E, σ_γ)`` in eV and barns, lin-lin.
SIGMA_GAMMA = "sigmaGamma"

#: Emission probabilities are written to seven digits; their sums, to a few less.
_ROUNDING = 1.0e-4

#: Below these, a stated total against its photons and the energy a cascade leaves are not worth a line.
_TOTAL_DIFFERENCE = 1.0e-2
_ENERGY_LEFT = 1.0e-3


def requirePhotons(suite) -> None:
    """Refuse an evaluation whose photons the tables could not carry as it states them.

    Raises ``ValueError`` when a photon section was kept as text because the model cannot
    hold it, and when a level's transition has a photon emission probability (GP of MF12
    LO=2) outside 0 to 1.
    """
    from kika.endf.model_adapter.photons import PHOTONS_VERBATIM_KEY

    header = getattr(getattr(suite, "provenance", None), "headerFields", None) or {}
    kept = header.get(PHOTONS_VERBATIM_KEY) or {}
    if kept:
        files = {}
        for key in kept:
            mf, mt = (int(v) for v in key.split("/"))
            files.setdefault(mt, []).append(mf)
        names = ", ".join(f"MT{mt} (MF{'/'.join(map(str, sorted(mfs)))})" for mt, mfs in sorted(files.items()))
        raise ValueError(f"the photons of {names} could not be read into the model, so the tables would lack "
                         f"them; the report of reading the evaluation says why")

    reactions = {}
    for reaction in suite.reactions:
        fields = (getattr(reaction.provenance, "headerFields", None) or {}).get("mf12") or {}
        if fields.get("level"):
            reactions[fields["level"]] = f"MT{reaction.ENDF_MT}, "
    wrong = []
    for pid, particle in suite.PoPs.particles.items():
        for mode in getattr(getattr(particle, "decayData", None), "decayModes", None) or ():
            shells = mode.photonEmissionProbabilities
            gp = shells.total() if shells is not None else None
            if gp is not None and not 0.0 <= float(gp) <= 1.0 + _ROUNDING:
                wrong.append(f"{reactions.get(pid, '')}{pid} to {mode.finalState()}: {gp:.4g}")
    if wrong:
        raise ValueError(f"photon emission probabilities outside 0 to 1, so the photons of these levels are "
                         f"not known ({'; '.join(wrong)})")


def productionOf(product):
    """``(E, σ_γ)`` of a photon of a processed suite that MF13 states, or ``None``."""
    return (getattr(getattr(product, "provenance", None), "attributes", None) or {}).get(SIGMA_GAMMA)


def productions(suite, flags) -> dict:
    """``{(MT, product label): (E, σ_γ)}`` of the photons an evaluation gives as MF13, lin-lin.

    From an ENDF tape it is the section itself. From GNDS, whose ``flags`` (reaction and
    product labels) say which photons were MF13's, it is the multiplicity times the cross
    section it was divided by, at the energies of the multiplicity.
    """
    from kika import algebra
    from kika.endf.model_adapter.photons import _sigmaOf, statedProductions

    out = {}
    for container in ("reactions", "fissionComponents", "sums", "orphanProducts"):
        for node in getattr(suite, container):
            for label, stated in statedProductions(suite, node).items():
                out[int(node.ENDF_MT), label] = stated
            divided = [label for reaction, label in flags if reaction == node.label and flags[reaction, label] == "MF13"]
            photons = [product for label, product in _photonsOf(node).items()
                       if label in divided and product.multiplicity is not None] if divided else []
            sigma = _sigmaOf(suite, node) if photons else None
            for product in photons:
                if sigma is not None and (int(node.ENDF_MT), product.label) not in out:
                    x, y = _linear(product.multiplicity.form)
                    out[int(node.ENDF_MT), product.label] = (
                        x, y * algebra.sample_on_union(*_linear(sigma), algebra.LINLIN, x))
    return out


def _linear(form):
    from kika import algebra

    x, y, pairs = form.toEndfRegions()
    return algebra.to_linlin(x, y, algebra.interval_laws(len(x), pairs))


def _photonsOf(node) -> dict:
    """``{label: product}`` of every photon under a reaction, those of its products' own channels too."""
    pending, found = [node.outputChannel], {}
    while pending:
        for product in getattr(pending.pop(), "products", None) or ():
            if product.pid == "photon":
                found[product.label] = product
            pending.append(product.outputChannel)
    return found


def notePhotons(suite, awr, report) -> None:
    """Say what the tables do not carry of the photons ``suite`` states: totals that differ from the sum of
    their photons, energies given in the centre of mass and cascades that stop above the ground state."""
    _noteTotals(suite, report)
    _noteCentreOfMass(suite, awr, report)
    _noteCascades(suite.PoPs, report)


def _noteTotals(suite, report):
    import numpy as np

    from kika import algebra

    # Only MF12 and MF13 state a total beside the photons; an MF6 one is the yield the lines were split from.
    hosts = {}
    for node in [*suite.reactions, *suite.fissionComponents, *suite.sums, *suite.orphanProducts]:
        header = getattr(node.provenance, "headerFields", None) or {}
        if any((header.get(key) or {}).get("total") for key in ("mf12", "mf13")):
            hosts.setdefault(node.ENDF_MT, []).append(_photonsOf(node))
    for total in suite.sums.multiplicitySums:
        labels = [str(add.href).split("@label='")[-1].split("'")[0] for add in total.summands]
        photons = next((found for found in hosts.get(total.ENDF_MT, ()) if labels and all(v in found for v in labels)), None)
        if photons is None or total.multiplicity is None:
            continue
        x, y = _linear(total.multiplicity.form)
        wide = np.diff(x) > 1.0e-6 * x[1:]  # inside the panels: at a step the two may only differ in the digits of the energy
        if not wide.any():
            continue
        x, stated = 0.5 * (x[:-1] + x[1:])[wide], 0.5 * (y[:-1] + y[1:])[wide]
        summed = sum(algebra.sample_on_union(*_linear(photons[v].multiplicity.form), algebra.LINLIN, x) for v in labels)
        larger = np.maximum(np.abs(stated), np.abs(summed))
        off = np.abs(stated - summed) / np.where(larger > 0, larger, 1.0)
        k = int(np.argmax(off))
        if off[k] > _TOTAL_DIFFERENCE:
            report.approximated(f"MT{total.ENDF_MT}: the evaluation's total photon yield differs from the sum of its "
                                f"photons, {stated[k]:.4g} against {summed[k]:.4g} at {x[k]:.4g} eV; the tables have the "
                                f"photons, which carry the energies", unaffectedScopes=("cross-sections",))


def _noteCentreOfMass(suite, awr, report):
    import math

    from kika._constants import NEUTRON_MASS_MEV
    from kika.nuclear_data import model as m

    count, top = 0, 0.0
    for node in [*suite.reactions, *suite.fissionComponents, *suite.sums, *suite.orphanProducts]:
        for product in _photonsOf(node).values():
            form = product.distribution.forms.get("eval") if product.distribution is not None else None
            if getattr(form, "productFrame", None) == m.Frame.centerOfMass and product.multiplicity is not None:
                count += 1
                x = getattr(product.multiplicity.form, "xs", None)
                top = max(top, float(x[-1]) if x is not None else 0.0)
    if count and top > 0.0:
        mass = 1.0e6 * NEUTRON_MASS_MEV
        beta = math.sqrt(top * (top + 2.0 * mass)) / (top + mass * (1.0 + awr))
        report.approximated(f"{count} photon product(s) given in the centre-of-mass system are written as they are, as "
                            f"laboratory ones: the energy of a photon is off by up to {beta:.1e} of itself at "
                            f"{top:.3g} eV", unaffectedScopes=("cross-sections",))


def _noteCascades(pops, report):
    from kika.nuclear_data.model import cascadeEnergyLeft

    left = {}
    for pid, particle in pops.particles.items():
        if getattr(particle, "decayData", None) is None or getattr(particle, "energy", None) is None:
            continue
        energy = float(particle.energy.convertedTo("eV").value) if particle.energy.unit else float(particle.energy.value)
        rest = cascadeEnergyLeft(pops, pid)
        if energy > 0.0 and rest > _ENERGY_LEFT * energy:
            left[pid] = rest
    if left:
        worst = max(left, key=left.get)
        report.approximated(f"the photon cascades of {len(left)} level(s) end above the ground state, at an isomer or at a "
                            f"level whose decay the evaluation does not give; the most energy left is "
                            f"{left[worst] / 1e6:.3g} MeV, from {worst}", unaffectedScopes=("cross-sections",))


def noteDelayedPhotons(data, mt, report) -> None:
    """Say what the fission photon yields leave out, when MF1/458 (``data``) gives its energy."""
    from kika.hdf5.fission_energy import evaluate

    thermal = 0.0253
    for release in getattr(data, "fissionEnergyReleases", None) or ():
        terms = [getattr(release, name, None) for name in ("promptGammaEnergy", "delayedGammaEnergy")]
        if any(term is None for term in terms):
            continue
        prompt, delayed = (float(evaluate(getattr(term, "form", term), [thermal])[0]) for term in terms)
        if prompt > 0.0 and delayed > 0.0:
            report.approximated(
                f"MT{mt}: the photon yields are those of prompt fission, as the evaluation states them. It "
                f"gives {prompt / 1e6:.2f} MeV of prompt photons and {delayed / 1e6:.2f} MeV of delayed ones "
                f"per thermal fission, with no spectrum for the delayed ones. OpenMC adds them by scaling the "
                f"yields by {1 + delayed / prompt:.3f}; an ACE table has the prompt ones only",
                unaffectedScopes=("cross-sections",))
            return
