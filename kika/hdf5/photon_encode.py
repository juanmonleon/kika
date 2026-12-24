"""An element's photon data → OpenMC's ``<Symbol>.h5`` (``filetype="data_photon"``).

The photon and relaxation data are the ones the EPRDATA table is built from
(:class:`~kika.ace.processing.photoatomic.PhotoatomicData`). OpenMC does not
transport electrons: it makes their bremsstrahlung in the thick-target
approximation, from data that no evaluation carries. Those are packaged in
``data/electron_data.npz``, which ``data/make_electron_data.py`` regenerates
from OpenMC's own files.

OpenMC takes the momenta of the Compton profiles, the electron energies and the
reduced photon energies from the first element it loads and uses them for all,
so they have to be the same in every file, kika's and the official ones.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from kika._constants import ATOMIC_NUMBER_TO_SYMBOL
from kika.ace.processing.photoatomic.compton import bmmProfiles, linearProfile

from . import records as R
from .exceptions import HDF5FormatError
from .functions import encodeFunction, tabulated
from .names import HDF5_VERSION, SUBSHELLS

__all__ = ["encodePhoton", "writePhoton"]

_ELECTRON_DATA = Path(__file__).with_name("data") / "electron_data.npz"
_ELECTRON_ENERGIES = np.logspace(3, 9, 200)
_BARN_PER_UNIT = 1.0e-8


@lru_cache(maxsize=1)
def _electronData():
    with np.load(_ELECTRON_DATA) as data:
        return {key: data[key] for key in data.files}


def _bremsstrahlung(z: int) -> R.Group:
    """Adapted from ``IncidentPhoton._add_bremsstrahlung`` of OpenMC (see ``NOTICE``): a cubic spline in log energy."""
    from scipy.interpolate import CubicSpline

    data = _electronData()
    spline = CubicSpline(np.log(data["electron_energy"]), data["dcs_1e5"][z - 1] * _BARN_PER_UNIT)
    start, end = (0 if z == 1 else data["shell_end"][z - 2]), data["shell_end"][z - 1]
    group = R.Group()
    group.setAttr("I", float(data["mean_excitation_energy"][z - 1]))
    group["electron_energy"] = R.Dataset.of(_ELECTRON_ENERGIES)
    group["photon_energy"] = R.Dataset.of(data["photon_energy"])
    group["dcs"] = R.Dataset.of(spline(np.log(_ELECTRON_ENERGIES)))
    group["num_electrons"] = R.Dataset.of(data["shell_electrons"][start:end])
    group["ionization_energy"] = R.Dataset.of(data["shell_ionisation_energy"][start:end])
    return group


def _subshells(data) -> R.Group:
    group = R.Group()
    names = []
    for shell in data.subshells:
        xs = data.subshellPhotoelectric.get(shell.designator)
        if xs is None or not np.any(xs > 0.0):
            continue
        name = SUBSHELLS[shell.designator]
        names.append(name)
        first = int(np.argmax(xs > 0.0))
        # OpenMC takes a logarithm of 0 for "no cross section", which is what 1 b would give.
        written = np.where(xs[first:] == 1.0, np.nextafter(1.0, 2.0), xs[first:])
        sub = group.require(name)
        sub.setAttr("binding_energy", float(shell.binding))
        sub.setAttr("num_electrons", float(shell.electrons))
        sub["xs"] = R.Dataset.of(written)
        sub["xs"].attrs["threshold_idx"] = R.Attribute.of(first)
        if shell.transitions:
            sub["transitions"] = R.Dataset.of(np.array(
                [(t.subj, t.subk, t.energy, t.probability) for t in shell.transitions], dtype=float))
    group.setAttr("designators", np.array(names, dtype="S"))
    return group


def encodePhoton(data) -> R.Group:
    """The tree of the photon file of one element.

    Parameters
    ----------
    data : ~kika.ace.processing.photoatomic.PhotoatomicData
        The element's photon and relaxation data.

    Returns
    -------
    ~kika.hdf5.records.Group
        The root of the file, for :func:`~kika.hdf5.records.writeFile`.
    """
    root = R.Group()
    root.setAttr("filetype", "data_photon")
    root.setAttr("version", np.array(HDF5_VERSION, dtype=np.int64))
    element = root.require(ATOMIC_NUMBER_TO_SYMBOL[data.z])
    element.setAttr("Z", int(data.z))
    element["energy"] = R.Dataset.of(data.energies)
    for name, xs in (("coherent", data.coherent), ("incoherent", data.incoherent),
                     ("pair_production_electron", data.pairElectron),
                     ("pair_production_nuclear", data.pairNuclear),
                     ("photoelectric", data.photoelectric), ("heating", data.deposited)):
        element[f"{name}/xs"] = R.Dataset.of(xs)

    x, n = data.coherentX, len(data.coherentX)
    element["coherent/scattering_factor"] = tabulated(x, data.formFactor, [n], [2])
    element["coherent/integrated_scattering_factor"] = tabulated(x * x, data.integratedFormFactor, [n], [2])
    for name, factor in (("anomalous_real", data.realAnomalousFactor),
                         ("anomalous_imag", data.imaginaryAnomalousFactor)):
        if factor is not None:
            element[f"coherent/{name}"] = encodeFunction(factor)
    element["incoherent/scattering_factor"] = tabulated(
        data.incoherentX, data.scatteringFunction, [len(data.incoherentX)], [2])

    element["subshells"] = _subshells(data)
    shells = data.comptonShells
    element["compton_profiles/num_electrons"] = R.Dataset.of(np.array([s.electrons for s in shells], dtype=float))
    element["compton_profiles/binding_energy"] = R.Dataset.of(np.array([s.bindingEnergy for s in shells], dtype=float))
    pz = np.asarray(bmmProfiles(data.z)[0], dtype=float)
    element["compton_profiles/pz"] = R.Dataset.of(pz)
    element["compton_profiles/J"] = R.Dataset.of(np.array([linearProfile(pz, s.J) for s in shells], dtype=float))
    element["bremsstrahlung"] = _bremsstrahlung(data.z)
    return root


def writePhoton(data, directory, *, index: bool = True) -> Path:
    """Write ``<directory>/<Symbol>.h5`` and name it in ``cross_sections.xml``.

    The file is written under a temporary name, read back and compared, and checked
    against what OpenMC assumes (:func:`~kika.hdf5.contract.checkPhotonTree`)
    before it takes its place.

    Parameters
    ----------
    data : ~kika.ace.processing.photoatomic.PhotoatomicData
        The element's photon and relaxation data.
    directory
        Output folder, created if missing.
    index
        Add the file to ``directory/cross_sections.xml``, created if missing.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ~kika.hdf5.exceptions.HDF5FormatError
        If the file read back differs from what was meant, or breaks the contract.
    """
    from .contract import checkPhotonTree
    from .writer import indexFile

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tree = encodePhoton(data)
    symbol = next(iter(tree.children))
    target = directory / f"{symbol}.h5"
    temporary = target.with_name(f".{target.name}.tmp")
    R.writeFile(tree, temporary)
    try:
        written = R.readFile(temporary)
        problems = R.compareTrees(tree, written, limit=10) or checkPhotonTree(written)
        if problems:
            raise HDF5FormatError(f"the photon file does not hold what it should: {problems[:10]}", path=temporary)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    os.replace(temporary, target)
    if index:
        indexFile(directory, target, symbol, "photon")
    return target
