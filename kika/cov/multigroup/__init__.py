"""Covariances of Legendre coefficients on energy groups.

:class:`MultigroupLegendreCovariance` holds each block as a relative and an absolute matrix, for the plots and
:mod:`kika.UQ`. It comes from :meth:`~kika.endf.EndfProcessing.angular_covariance`, with ``groups(...).to_multigroup()``.
"""
from .mg_legendre_covariance import MultigroupLegendreCovariance, MGMF34CovMat

__all__ = [
    'MultigroupLegendreCovariance',
    'MGMF34CovMat',
]
