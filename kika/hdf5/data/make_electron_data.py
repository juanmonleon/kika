"""Regenerate ``electron_data.npz``: what OpenMC needs to make the bremsstrahlung of electrons it does not transport.

Both sources are files of OpenMC 0.16.0 (``openmc/data``, MIT licence):

- ``BREMX.DAT``: S. M. Seltzer, National Bureau of Standards, 5 September 1984,
  (β²/Z²) k dσ/dk in millibarns for Z = 1 to 100, 57 electron energies from 1 keV
  to 10 GeV and 30 reduced photon energies (Seltzer and Berger, Atomic Data and
  Nuclear Data Tables 35, 345, 1986). Stored as integers of 1e-5 mb, which is
  what the file prints.
- ``density_effect.h5``: the mean excitation energy of each element and the
  electrons and ionisation energies of its shells, for Sternheimer's density
  effect. Negative electron numbers are conduction electrons. The energies of
  Es and Fm are replaced (``MEAN_EXCITATION_ENERGY``).

Usage: ``python make_electron_data.py <path to openmc/data>``.
"""
import sys
from pathlib import Path

import numpy as np

#: eV. density_effect.h5 has 65.1 and 64.2 for these two; Particle Data Group, Atomic and Nuclear Properties of Materials (2020).
MEAN_EXCITATION_ENERGY = {99: 980.0, 100: 994.0}


def main(folder):
    import h5py

    words = (Path(folder) / "BREMX.DAT").read_text().split()
    at = next(i for i in range(len(words)) if words[i:i + 2] == ["57", "30"])
    values = np.array(words[at + 2:at + 2 + 57 + 30 + 100 * 57 * 30], dtype=float)
    arrays = {"electron_energy": values[:57] * 1.0e6, "photon_energy": values[57:87],
              "dcs_1e5": np.rint(values[87:].reshape(100, 57, 30) * 1.0e5).astype(np.int32)}
    if not np.array_equal(arrays["dcs_1e5"].ravel() / 1.0e5, values[87:]):
        raise ValueError("BREMX.DAT states more than five decimals")
    with h5py.File(Path(folder) / "density_effect.h5") as f:
        shells = [f[f"{z:03}"] for z in range(1, 101)]
        arrays["mean_excitation_energy"] = np.array([g.attrs["I"] for g in shells])
        for z, energy in MEAN_EXCITATION_ENERGY.items():
            arrays["mean_excitation_energy"][z - 1] = energy
        arrays["shell_end"] = np.cumsum([g["num_electrons"].size for g in shells])
        arrays["shell_electrons"] = np.concatenate([g["num_electrons"][()] for g in shells])
        arrays["shell_ionisation_energy"] = np.concatenate([g["ionization_energy"][()] for g in shells])
    out = Path(__file__).with_name("electron_data.npz")
    np.savez_compressed(out, **arrays)
    print(out, out.stat().st_size, {k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main(sys.argv[1])
