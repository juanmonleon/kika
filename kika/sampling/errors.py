"""The exceptions of the multigroup draw, in a module that imports nothing.

They live here rather than in the code that raises them because both
``generators`` (retiring) and ``multigroup_draw`` (replacing it) have to raise
the *same objects* while the two coexist — an ACE call site that catches one
module's ``SoftAutofixWarning`` must catch the other's, or a soft-autofix miss
stops being a skipped isotope and becomes a dead run.

Defining them in either module would close a cycle: ``multigroup_draw`` imports
``core``, ``core`` imports ``generators._uncorrelated``. A leaf with no imports
is the only place both can reach.
"""
from __future__ import annotations

__all__ = [
    "BrokenCovarianceError",
    "CovarianceFixError",
    "LogDomainError",
    "SoftAutofixWarning",
]


class CovarianceFixError(Exception):
    """Autofix could not bring the covariance above the eigenvalue threshold."""


class LogDomainError(CovarianceFixError, ValueError):
    """A relative covariance at -1 or below, which a log-normal draw cannot give.

    A ``CovarianceFixError`` so that a run over several nuclides skips this one.
    """


class BrokenCovarianceError(CovarianceFixError, ValueError):
    """A covariance that cannot be drawn as stated, and needs a choice from the user.

    Attributes
    ----------
    diagnosis : DiagnosisReport
        The defects, with their evidence and corrections.
    plan : ConditioningPlan
        The corrections proposed. A block without a possible correction has no step.
    """

    def __init__(self, message, diagnosis=None, plan=None):
        super().__init__(message)
        self.diagnosis, self.plan = diagnosis, plan


class SoftAutofixWarning(Exception):
    """Soft autofix missed the threshold; the decomposition is tried anyway."""
