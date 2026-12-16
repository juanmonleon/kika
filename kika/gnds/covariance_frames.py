"""The frame of an MF34 covariance between ENDF's LCT and GNDS's ``productFrame``.

LCT=0 is "the frame of MF4". GNDS has no such value: FUDGE states a frame and flags
``LCT=0`` in the reactionSuite, and so does kika, with the distribution's own frame.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from kika._legendre_frames import CM, LAB, normaliseFrame

__all__ = ["SAME_AS_MF4", "gndsFrame", "lctOf", "state", "restore"]

SAME_AS_MF4 = "same-as-MF4"
_FLAG = "LCT=0"
_GNDS = {LAB: "lab", CM: "centerOfMass"}
_LCT = {None: 0, LAB: 1, CM: 2}


def gndsFrame(frame) -> Optional[str]:
    return _GNDS.get(normaliseFrame(frame))


def lctOf(frame) -> int:
    return _LCT[normaliseFrame(frame)]


def _components(section) -> list:
    from kika.nuclear_data.model import CovarianceMatrix, Mixed

    forms = section.form.components if isinstance(section.form, Mixed) else [section.form]
    return [f for f in forms if isinstance(f, CovarianceMatrix)]


def _href(section) -> Optional[str]:
    from kika.nuclear_data.model import CovarianceMatrix, EVAL_LABEL, Mixed

    tag = {CovarianceMatrix: "covarianceMatrix", Mixed: "mixed"}.get(type(section.form))
    return None if tag is None else (
        f"$covariances#/covarianceSuite/covarianceSections/covarianceSection"
        f"[@label='{section.label}']/{tag}[@label='{section.form.label or EVAL_LABEL}']")


def _distributionFrame(suite, mt: int) -> Optional[str]:
    from kika.nuclear_data.model import EVAL_LABEL

    reaction = suite.findReactionByENDF_MT(mt)
    for product in reaction.outputChannel.products if reaction is not None else ():
        distribution = product.distribution
        if product.pid == "n" and distribution is not None and EVAL_LABEL in distribution:
            return gndsFrame(getattr(distribution[EVAL_LABEL], "productFrame", None))
    return None


def _angular(suite) -> list:
    return [s for s in suite.covarianceSuite.covarianceSections
            if s.rowData is not None and s.rowData.ENDF_MF == 34]


def state(suite) -> Tuple[List[Tuple[str, str]], Callable[[], None]]:
    """``(flags, undo)``: each LCT=0 form given its distribution's frame, for one write."""
    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags

    existing = EndfConversionFlags.of(suite)
    flags, before = [], []
    for section in _angular(suite):
        forms = [f for f in _components(section) if normaliseFrame(f.productFrame) is None]
        frame = _distributionFrame(suite, section.rowData.ENDF_MT) if forms else None
        href = _href(section)
        if frame is None or href is None:
            continue
        for form in forms:
            before.append((form, form.productFrame))
            form.productFrame = frame
        if existing is None or _FLAG.partition("=")[0] not in existing.flagsFor(href):
            flags.append((href, _FLAG))

    def undo():
        for form, frame in before:
            form.productFrame = frame
    return flags, undo


def restore(suite) -> None:
    """A suite read from GNDS: the forms its flags say ``LCT=0`` of are MF4's frame again."""
    from kika.nuclear_data.model.endf_conversion import EndfConversionFlags

    flags = EndfConversionFlags.of(suite)
    if flags is None or suite.covarianceSuite is None:
        return
    for section in _angular(suite):
        href = _href(section)
        if href is not None and flags.flagsFor(href).get("LCT") == "0":
            for form in _components(section):
                form.productFrame = SAME_AS_MF4
