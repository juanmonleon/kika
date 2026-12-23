"""Photon production of the reactions, as the transport tables need it."""
from __future__ import annotations

__all__ = ["requirePhotons", "noteDelayedPhotons", "productions", "productionOf", "SIGMA_GAMMA"]

#: Provenance attribute of a processed photon of MF13: its production ``(E, σ_γ)`` in eV and barns, lin-lin.
SIGMA_GAMMA = "sigmaGamma"

#: Emission probabilities are written to seven digits; their sums, to a few less.
_ROUNDING = 1.0e-4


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

    def table(form):
        x, y, pairs = form.toEndfRegions()
        return algebra.to_linlin(x, y, algebra.interval_laws(len(x), pairs))

    out = {}
    for container in ("reactions", "fissionComponents", "sums", "orphanProducts"):
        for node in getattr(suite, container):
            for label, stated in statedProductions(suite, node).items():
                out[int(node.ENDF_MT), label] = stated
            divided = [label for reaction, label in flags if reaction == node.label and flags[reaction, label] == "MF13"]
            pending, photons = [node.outputChannel] if divided else [], []
            while pending:
                for product in getattr(pending.pop(), "products", None) or ():
                    if product.pid == "photon" and product.label in divided and product.multiplicity is not None:
                        photons.append(product)
                    pending.append(product.outputChannel)
            sigma = _sigmaOf(suite, node) if photons else None
            for product in photons:
                if sigma is not None and (int(node.ENDF_MT), product.label) not in out:
                    x, y = table(product.multiplicity.form)
                    out[int(node.ENDF_MT), product.label] = (
                        x, y * algebra.sample_on_union(*table(sigma), algebra.LINLIN, x))
    return out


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
