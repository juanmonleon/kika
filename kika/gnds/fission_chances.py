"""Multi-chance fission: kika's model (MT18 a sum of the chance reactions) ↔ GNDS's layout.

GNDS, and FUDGE reading it, has MT18 as the ``reaction`` and the chances as
``fissionComponents``; :func:`lower`/:func:`restore` serve a write, :func:`raise_` a read.
"""
from __future__ import annotations

import copy
import dataclasses
import re
from typing import List, Optional, Tuple

import numpy as np

FISSION_MT = 18
CHANCE_MTS = (19, 20, 21, 38)


def _labelOf(href: str) -> Optional[str]:
    found = re.search(r"\[@label='([^']*)'\]", href or "")
    return found.group(1) if found else None


def _hrefHolders(root):
    """Every model object with a string ``href``, each once."""
    seen, stack, out = set(), [root], []
    while stack:
        node = stack.pop()
        if node is None or isinstance(node, (str, bytes, int, float, bool, np.ndarray, np.generic)):
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            stack.extend(node.values())
            continue
        if isinstance(node, (list, tuple, set)):
            stack.extend(node)
            continue
        if isinstance(getattr(node, "href", None), str):
            out.append(node)
        if dataclasses.is_dataclass(node):
            stack.extend(getattr(node, f.name, None) for f in dataclasses.fields(node))
        elif hasattr(node, "__dict__"):
            stack.extend(vars(node).values())
    return out


def _rewrite(suite, replacements: List[Tuple[str, str]], record=None, roots=None) -> None:
    """Each ``(old, new)`` replaces *old* where it is the whole href or followed by ``/``.

    FUDGE's conversion flags follow with the suite (no *roots*); *record* is for :func:`undo`.
    """
    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags

    patterns = [(re.compile(re.escape(old) + r"(?=/|$)"), new) for old, new in replacements]

    def moved(href: str) -> str:
        for pattern, replacement in patterns:
            href = pattern.sub(replacement, href)
        return href

    flags = EndfConversionFlags.of(suite) if roots is None else None
    if flags is not None:
        if record is not None:
            record.append((flags, "conversions", flags.conversions))
        flags.conversions = [(moved(href), text) for href, text in flags.conversions]
    if roots is None:
        roots = [suite.resonances, suite.reactions, suite.sums, suite.fissionComponents,
                 suite.orphanProducts, suite.productions, suite.incompleteReactions,
                 getattr(suite, "covarianceSuite", None)]
    for holder in _hrefHolders(roots):
        new = moved(holder.href)
        if new != holder.href:
            if record is not None:
                record.append((holder, "href", holder.href))
            holder.href = new


def undo(record) -> None:
    for holder, name, value in reversed(record):
        setattr(holder, name, value)


@dataclasses.dataclass
class Lowered:
    reactions: list
    sums: list
    components: list
    hrefs: list


def lower(suite) -> Optional[Lowered]:
    """MT18 as a reaction and its chances as fission components, in place; None if not that shape."""
    from kika.nuclear_data.model import Reaction

    totals = [s for s in suite.sums if s.ENDF_MT == FISSION_MT]
    if (len(totals) != 1 or len(suite.fissionComponents)
            or any(r.ENDF_MT == FISSION_MT for r in suite.reactions)):
        return None
    total = totals[0]
    labels = [_labelOf(add.href) for add in getattr(total, "summands", None) or []]
    chances = [r for r in suite.reactions if r.label in labels]
    if (not chances or len(chances) != len(labels)
            or any(c.ENDF_MT not in CHANCE_MTS for c in chances)):
        return None
    out = Lowered(list(suite.reactions.reactions), list(suite.sums.reactions),
                  list(suite.fissionComponents.reactions), [])
    reaction = Reaction(id=total.id, crossSection=total.crossSection,
                        outputChannel=total.outputChannel,
                        doubleDifferentialCrossSection=total.doubleDifferentialCrossSection,
                        availableEnergy=total.availableEnergy,
                        availableMomentum=total.availableMomentum, provenance=total.provenance)
    first = min(suite.reactions.reactions.index(c) for c in chances)
    kept = [r for r in suite.reactions.reactions if r not in chances]
    kept.insert(sum(1 for r in suite.reactions.reactions[:first] if r not in chances), reaction)
    suite.reactions.reactions = kept
    suite.sums.reactions = [s for s in suite.sums.reactions if s is not total]
    suite.fissionComponents.reactions = chances
    replacements = [(f"/reactions/reaction[@label='{c.label}']",
                     f"/fissionComponents/fissionComponent[@label='{c.label}']") for c in chances]
    replacements.append((f"/sums/crossSectionSums/crossSectionSum[@label='{total.label}']",
                         f"/reactions/reaction[@label='{total.label}']"))
    _rewrite(suite, replacements, out.hrefs)
    return out


def restore(lowered: Optional[Lowered], suite) -> None:
    if lowered is None:
        return
    undo(lowered.hrefs)
    suite.reactions.reactions = lowered.reactions
    suite.sums.reactions = lowered.sums
    suite.fissionComponents.reactions = lowered.components


def raiseCovarianceLinks(suite) -> None:
    """The covariance suite's links to a raised MT18 and its chances, once it is attached."""
    totals = [s for s in suite.sums if s.ENDF_MT == FISSION_MT]
    if len(totals) != 1 or getattr(suite, "covarianceSuite", None) is None:
        return
    total = totals[0]
    labels = [_labelOf(add.href) for add in getattr(total, "summands", None) or []]
    chances = [r for r in suite.reactions if r.label in labels and r.ENDF_MT in CHANCE_MTS]
    if not chances or any(r.label == total.label for r in suite.reactions):
        return
    replacements = [(f"/fissionComponents/fissionComponent[@label='{c.label}']",
                     f"/reactions/reaction[@label='{c.label}']") for c in chances]
    # As the ENDF decode links them: MT18's σ in the sum, its products' data under the reaction label.
    replacements.append((f"/reactions/reaction[@label='{total.label}']/crossSection",
                         f"/sums/crossSectionSums/crossSectionSum[@label='{total.label}']"
                         f"/crossSection"))
    _rewrite(suite, replacements, roots=[suite.covarianceSuite])


def raise_(suite) -> None:
    """A file with MT18 as a reaction and the chances as fission components, as kika's model."""
    from kika.nuclear_data.model import CrossSectionSum, OutputChannel, Reaction, ReactionId
    from kika.nuclear_data.model.cross_section_forms import Reference, crossSectionFormTag
    from kika.nuclear_data.model.sums import Add, Summands

    totals = [r for r in suite.reactions if r.ENDF_MT == FISSION_MT]
    chances = list(suite.fissionComponents)
    if (len(totals) != 1 or not chances or any(c.ENDF_MT not in CHANCE_MTS for c in chances)
            or any(s.ENDF_MT == FISSION_MT for s in suite.sums)):
        return
    reaction = totals[0]
    channel = reaction.outputChannel
    photons = [p for p in channel.products.products if p.pid == "photon"]
    channel.products.products = [p for p in channel.products.products if p.pid != "photon"]
    total = CrossSectionSum(
        id=reaction.id, crossSection=reaction.crossSection, outputChannel=channel,
        doubleDifferentialCrossSection=reaction.doubleDifferentialCrossSection,
        availableEnergy=reaction.availableEnergy, availableMomentum=reaction.availableMomentum,
        provenance=reaction.provenance,
        summands=Summands([Add(href=f"/reactionSuite/reactions/reaction[@label='{c.label}']"
                                    f"/crossSection") for c in chances]))
    position = suite.reactions.reactions.index(reaction)
    suite.reactions.reactions[position:position + 1] = chances
    suite.fissionComponents.reactions = []
    after = sum(1 for s in suite.sums.reactions if (s.ENDF_MT or 0) < FISSION_MT)
    suite.sums.reactions.insert(after, total)
    replacements = [(f"/fissionComponents/fissionComponent[@label='{c.label}']",
                     f"/reactions/reaction[@label='{c.label}']") for c in chances]
    replacements.append((f"/reactions/reaction[@label='{total.label}']/crossSection",
                         f"/sums/crossSectionSums/crossSectionSum[@label='{total.label}']"
                         f"/crossSection"))
    replacements.append((f"/reactions/reaction[@label='{total.label}']/outputChannel/Q",
                         f"/sums/crossSectionSums/crossSectionSum[@label='{total.label}']"
                         f"/outputChannel/Q"))
    _rewrite(suite, replacements)
    for link in _hrefHolders([suite.resonances]):
        if link.href == f"/reactionSuite/reactions/reaction[@label='{total.label}']":
            link.href = f"/reactionSuite/sums/crossSectionSums/crossSectionSum[@label='{total.label}']"
    if photons:
        # where the ENDF decode puts the photons of a summed MT
        form = total.crossSection.get("eval") if hasattr(total.crossSection, "get") else None
        Q = copy.deepcopy(channel.Q) if channel.Q is not None and channel.Q.isKnown else None
        orphan = Reaction(id=ReactionId(label=f"Orphan product {len(suite.orphanProducts) + 1}",
                                        ENDF_MT=FISSION_MT),
                          outputChannel=OutputChannel(genre="NBody", **({"Q": Q} if Q else {})))
        if form is not None:
            orphan.crossSection["eval"] = Reference(
                href=(f"/reactionSuite/sums/crossSectionSums/crossSectionSum[@label='{total.label}']"
                      f"/crossSection/{crossSectionFormTag(form)}[@label='eval']"), label="eval")
        orphan.outputChannel.products.products = photons
        suite.orphanProducts.append(orphan)
