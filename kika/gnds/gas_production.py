"""Gas production (MT201-207): ``reactions`` in kika's model, ``incompleteReactions`` in GNDS as FUDGE writes it.

:func:`lower`/:func:`restore` serve a write, :func:`raise_` a read.
"""
from __future__ import annotations

from typing import Optional

from .fission_chances import _rewrite

GAS_MTS = range(201, 208)


def lower(suite) -> Optional[tuple]:
    moved = [r for r in suite.reactions if r.ENDF_MT in GAS_MTS]
    if not moved:
        return None
    before = (list(suite.reactions.reactions), list(suite.incompleteReactions.reactions))
    suite.reactions.reactions = [r for r in suite.reactions.reactions if r not in moved]
    suite.incompleteReactions.reactions = before[1] + moved
    hrefs = []
    _rewrite(suite, [(f"/reactions/reaction[@label='{r.label}']",
                      f"/incompleteReactions/reaction[@label='{r.label}']") for r in moved], hrefs)
    return before, hrefs


def restore(lowered: Optional[tuple], suite) -> None:
    if lowered is None:
        return
    (reactions, incomplete), hrefs = lowered
    for holder, href in reversed(hrefs):
        holder.href = href
    suite.reactions.reactions = reactions
    suite.incompleteReactions.reactions = incomplete


def raise_(suite) -> None:
    moved = [r for r in suite.incompleteReactions if r.ENDF_MT in GAS_MTS]
    if not moved:
        return
    suite.incompleteReactions.reactions = [r for r in suite.incompleteReactions.reactions
                                           if r not in moved]
    for reaction in moved:
        after = [k for k, r in enumerate(suite.reactions.reactions)
                 if (r.ENDF_MT or 0) > reaction.ENDF_MT]
        position = after[0] if after else len(suite.reactions.reactions)
        suite.reactions.reactions.insert(position, reaction)
    _rewrite(suite, [(f"/incompleteReactions/reaction[@label='{r.label}']",
                      f"/reactions/reaction[@label='{r.label}']") for r in moved])


def raiseCovarianceLinks(suite) -> None:
    """The covariance suite's links to raised gas productions, once it is attached."""
    if getattr(suite, "covarianceSuite", None) is None:
        return
    _rewrite(suite, [(f"/incompleteReactions/reaction[@label='{r.label}']",
                      f"/reactions/reaction[@label='{r.label}']")
                     for r in suite.reactions if r.ENDF_MT in GAS_MTS],
             roots=[suite.covarianceSuite])
