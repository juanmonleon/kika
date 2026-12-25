"""Draw ``thermal_elastic.svg`` and ``.pdf``: the coherent and the incoherent elastic cross-sections.

Data of ENDF/B-VIII.1: beryllium metal, from the test tape ``kika/endf/tests/data/micro_tsl_bemetal_elastic.endf``,
and H in ZrH2, ``tsl/endfb81/tsl-HinZrH2.endf`` under ``KIKA_NUCLEAR_DATA``.
"""
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import kika  # noqa: E402
from kika.nuclear_data.model import CoherentElastic, IncoherentElastic  # noqa: E402

HERE = Path(__file__).resolve().parent
BERYLLIUM = HERE.parents[3] / "kika/endf/tests/data/micro_tsl_bemetal_elastic.endf"
HYDRIDE = Path(os.environ["KIKA_NUCLEAR_DATA"]) / "tsl/endfb81/tsl-HinZrH2.endf"
E = np.geomspace(1e-3, 1.0, 20000)


def law(tape, kind):
    suite = kika.read(tape, covariances=False)
    return next(f for r in suite.reactions for f in r.doubleDifferentialCrossSection.forms.values() if isinstance(f, kind))


def build():
    coherent, incoherent = law(BERYLLIUM, CoherentElastic), law(HYDRIDE, IncoherentElastic)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for T, ls, colour in ((77.0, "-", "#1a202c"), (1200.0, "--", "#c05621")):
        left.plot(E, coherent.crossSection(E, T), ls, color=colour, lw=0.8, label=f"{T:g} K")
        right.plot(E, incoherent.crossSection(E, T), ls, color=colour, lw=1.0, label=f"{T:g} K")
    left.set_title("coherent: beryllium metal", fontsize=9)
    right.set_title("incoherent: H in ZrH$_2$", fontsize=9)
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_xlim(E[0], E[-1])
        ax.set_ylim(0, None)
        ax.set_xlabel("incident neutron energy (eV)")
        ax.legend(frameon=False, fontsize=8)
        ax.tick_params(labelsize=8)
    left.set_ylabel("elastic cross-section (b)")
    fig.tight_layout()
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"thermal_elastic.{suffix}", bbox_inches="tight")


if __name__ == "__main__":
    build()
