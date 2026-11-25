"""MF10/MT18 ``IZAP=-1``: a production in kika's model, an ``incompleteReactions`` fission in GNDS.

FUDGE writes it so (NNDC's B-VIII.1 Os-191). :func:`lower`/:func:`restore` serve a write,
:func:`raise_` and :func:`raiseCovarianceLinks` a read.
"""
from __future__ import annotations

from typing import Optional

from .fission_chances import _rewrite

FISSION_MT = 18


def _href(container: str, label: str) -> str:
    tag = "production" if container == "productions" else "reaction"
    return f"/{container}/{tag}[@label='{label}']"


def _isFission(reaction, genre: Optional[str]) -> bool:
    channel = reaction.outputChannel
    return (reaction.ENDF_MT == FISSION_MT and genre in (None, getattr(channel, "genre", None))
            and not [p for p in channel.products if p.pid != "photon"])


def lower(suite) -> Optional[tuple]:
    moved = [p for p in suite.productions if _isFission(p, "production")]
    if not moved:
        return None
    before = (list(suite.productions.reactions), list(suite.incompleteReactions.reactions))
    suite.productions.reactions = [p for p in suite.productions.reactions if p not in moved]
    suite.incompleteReactions.reactions = before[1] + moved
    for reaction in moved:
        reaction.outputChannel.genre = "NBody"
    hrefs = []
    _rewrite(suite, [(_href("productions", r.label), _href("incompleteReactions", r.label))
                     for r in moved], hrefs)
    return before, moved, hrefs


def restore(lowered: Optional[tuple], suite) -> None:
    if lowered is None:
        return
    (productions, incomplete), moved, hrefs = lowered
    for holder, href in reversed(hrefs):
        holder.href = href
    for reaction in moved:
        reaction.outputChannel.genre = "production"
    suite.productions.reactions = productions
    suite.incompleteReactions.reactions = incomplete


def raise_(suite) -> None:
    moved = [r for r in suite.incompleteReactions
             if _isFission(r, None) and r.id.fissionGenre == "total"]
    if not moved:
        return
    suite.incompleteReactions.reactions = [r for r in suite.incompleteReactions.reactions
                                           if r not in moved]
    for reaction in moved:
        reaction.outputChannel.genre = "production"
        after = [k for k, p in enumerate(suite.productions.reactions)
                 if (p.ENDF_MT or 0) > FISSION_MT]
        position = after[0] if after else len(suite.productions.reactions)
        suite.productions.reactions.insert(position, reaction)
    _rewrite(suite, [(_href("incompleteReactions", r.label), _href("productions", r.label))
                     for r in moved])


def raiseCovarianceLinks(suite) -> None:
    """The covariance suite's links to a raised fission production, once it is attached."""
    if getattr(suite, "covarianceSuite", None) is None:
        return
    _rewrite(suite, [(_href("incompleteReactions", r.label), _href("productions", r.label))
                     for r in suite.productions if _isFission(r, "production")],
             roots=[suite.covarianceSuite])
