"""The components of the energy release of fission (MF1/458) at given incident energies.

Translated from OpenMC (see ``NOTICE``).
"""
from __future__ import annotations

import numpy as np

from kika import algebra

__all__ = ["evaluate"]


def evaluate(function, x):
    """OpenMC's evaluation of one release component at incident energies ``x``.

    A tabulated function (``XYs1d``, or ``Regions1d`` through its ENDF regions) is
    interpolated lin-lin and held at its end values outside its table. A
    polynomial is evaluated as it is, with no clamping.

    Parameters
    ----------
    function
        A ``Polynomial1d``, ``XYs1d`` or ``Regions1d`` of the model.
    x
        Incident neutron energies in eV (the unit the Sher-Beck coefficients are
        written for; no conversion is made).

    Returns
    -------
    numpy.ndarray
        The function at ``x``, in the function's own unit (eV for the energy
        components), one value per ``x``.

    Raises
    ------
    TypeError
        If ``function`` is none of the three kinds.
    """
    from kika.nuclear_data import model as m

    x = np.asarray(x, dtype=float)
    if isinstance(function, m.Polynomial1d):
        return np.polynomial.polynomial.polyval(x, function.coefficients)
    if isinstance(function, m.XYs1d):
        return algebra.evaluate(function.xs, function.ys, algebra.LINLIN, x, "hold")
    if isinstance(function, m.Regions1d):
        xs, ys, _ = function.toEndfRegions()
        return algebra.evaluate(xs, ys, algebra.LINLIN, x, "hold")
    raise TypeError(f"cannot evaluate a {type(function).__name__}")
