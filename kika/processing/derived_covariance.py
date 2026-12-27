"""The covariance of a reaction whose evaluation states it as a sum of others (MF33, NC LTY=0)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

from .njoy_pendf_cache import pointwise_cross_sections


def resolve_derived_covariance(
    endf_or_path: Union[str, Path, object],
    mt: int,
    *,
    tolerance: float = 1e-3,
    energy_unit: str = 'eV',
):
    """The self-covariance of a reaction stated as a sum of others, on the energies of the evaluation.

    The cross sections that turn the relative covariances of the terms into
    absolute ones are those of
    :func:`~kika.processing.njoy_pendf_cache.pointwise_cross_sections`: ``endf.pendf``
    when it is set, the MF3 of a tape without resonance ranges, and kika's
    reconstruction otherwise.

    Parameters
    ----------
    endf_or_path : str, Path, or ENDF
        ENDF filesystem path or an already-parsed ENDF object.
    mt : int
        MT number of the derived reaction (e.g. 2 for elastic).
    tolerance : float
        Relative tolerance (a fraction) of the reconstruction.
    energy_unit : str
        Energy unit of the output grid, ``'eV'`` or ``'MeV'``.

    Returns
    -------
    ~kika.cov.CrossSectionCovariance
        Relative self-covariance of *mt* on the union of the energies of its
        terms, with ``nan`` in the intervals where a term has a cross section
        and no covariance.

    Raises
    ------
    KeyError
        If the ENDF has no MF33 or no section for the requested MT.
    ValueError
        If the requested MT has no NC LTY=0 record (i.e. is not derived), or the
        cross sections need a tape that a parsed object does not name.
    """
    if isinstance(endf_or_path, (str, Path)):
        # Deferred: kika.endf imports from kika.processing at module scope.
        from kika.endf.read_endf import read_endf
        endf = read_endf(os.fspath(endf_or_path))
    else:
        endf = endf_or_path

    mf33 = endf.files.get(33)
    if mf33 is None:
        raise KeyError("ENDF file has no MF33 (covariance) section")
    section = mf33.sections.get(mt)
    if section is None:
        raise KeyError(f"MF33 has no MT{mt} section")
    if not any(nc.lty == 0 for ss in section.subsections for nc in ss.nc_records):
        raise ValueError(
            f"MT{mt} MF33 has no NC LTY=0 record — reaction is not a derived "
            f"covariance. Call section.to_xs_covmat(...) directly instead."
        )

    cross_sections, _ = pointwise_cross_sections(
        endf, tolerance=tolerance, why=f"the covariance of MT{mt}, stated as a sum,")
    return section.to_xs_covmat(
        energy_unit=energy_unit,
        sibling_sections=mf33.sections,
        mf3_sections=cross_sections,
    )
