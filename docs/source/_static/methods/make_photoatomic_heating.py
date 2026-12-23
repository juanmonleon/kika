"""Draw ``photoatomic_heating.svg`` and ``.pdf``: the share of a photon's energy that a collision leaves in lead.

Data under ``KIKA_NUCLEAR_DATA``: ENDF/B-VIII.1 (``photoat``, ``atomic_relax`` and ``electrons``, ``endfb81``) and
LANL's table of the same evaluation, ``ace/eprdata25/eprdata25/82000.25p``. It writes both files next to itself.
"""
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kika.ace import read_ace  # noqa: E402
from kika.endf import process_photoatomic  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["KIKA_NUCLEAR_DATA"])
INK = "#1a202c"


def build():
    tapes = [next((ROOT / name / "endfb81").glob(f"{prefix}-082_*.endf"))
             for name, prefix in (("photoat", "photoat"), ("atomic_relax", "atom"), ("electrons", "e"))]
    kika = process_photoatomic(*(str(t) for t in tapes)).table
    lanl = read_ace(str(ROOT / "ace/eprdata25/eprdata25/82000.25p"))

    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.plot(kika.energies / 1e3, kika.heating / kika.energies, "-", color=INK, lw=1.2,
            label="kika: the cascade that the transport samples")
    ax.plot(lanl.energies / 1e3, lanl.heating / lanl.energies, "--", color="#c05621", lw=1.0,
            label="eprdata25: average fluorescence energy")
    ax.set_xscale("log")
    ax.set_xlim(1, 1e4)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("photon energy (keV)")
    ax.set_ylabel("heating number / photon energy")
    ax.tick_params(labelsize=8)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("Pb, ENDF/B-VIII.1", fontsize=9)
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"photoatomic_heating.{suffix}", bbox_inches="tight")
    for name, t in (("kika", kika), ("eprdata25", lanl)):
        print(name, *(f"{e:g} keV: {np.interp(e * 1e3, t.energies, t.heating) / 1e3:.4g} keV" for e in (10, 50, 87, 89, 100, 200, 1000)))


if __name__ == "__main__":
    build()
