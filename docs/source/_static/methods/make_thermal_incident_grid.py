"""Draw ``thermal_incident_grid.svg`` and ``.pdf``: what reading between two incident energies misses.

Data: H in H2O of ENDF/B-VIII.1 at 293.6 K, ``tsl/endfb81/tsl-HinH2O.endf`` under ``KIKA_NUCLEAR_DATA``.
It computes the table at every node and at the middle of every interval, a few minutes on one core.
"""
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import kika  # noqa: E402
from kika.nuclear_data.model import IncoherentInelastic  # noqa: E402
from kika.processing import thermal as th  # noqa: E402

HERE = Path(__file__).resolve().parent
TAPE = Path(os.environ["KIKA_NUCLEAR_DATA"]) / "tsl/endfb81/tsl-HinH2O.endf"
T = 293.6


def misread(low, high, middle):
    """The error of the lin-lin cross-section and the worst one of the cumulative, read from either neighbour."""
    e, at, worst = middle["enow"], middle["ex"], 0.0
    for near in (low, high):
        en = near["enow"]
        moved = np.where(at < e - en / 2, at / (2 * e / en - 1), at + en - e)
        worst = max(worst, np.abs(th._cdfAt(near, moved) - middle["cdf"]).max())
    return e, abs((low["sigma"] + high["sigma"]) / 2 / middle["sigma"] - 1), worst


def build():
    suite = kika.read(TAPE, covariances=False)
    law = next(f for r in suite.reactions for f in r.doubleDifferentialCrossSection.forms.values() if isinstance(f, IncoherentInelastic))
    inputs, options = th.thermalInputs(law, T), th.ThermalInelasticOptions(workers=1)

    def tables(energies, _=64):
        return [th._entry(th._calcem(inputs, float(e), options, 64), float(e), inputs, 1, None) for e in energies]

    fixed = [e for e in th.EGRID if e < inputs.emax - 1e-5] + [inputs.emax]
    grids = {"THERMR's": tables(fixed), "kika's": th._incident(fixed, tables, T)}
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.0), sharex=True, gridspec_kw=dict(hspace=0.08))
    for (name, nodes), marker, colour in zip(grids.items(), ("o", "."), ("#c05621", "#2b6cb0")):
        middles = tables([(a["enow"] + b["enow"]) / 2 for a, b in zip(nodes, nodes[1:])])
        e, sigma, spectrum = np.array([misread(*v) for v in zip(nodes, nodes[1:], middles)]).T
        for ax, error in zip(axes, (sigma, spectrum)):
            ax.plot(e, error, marker, ms=4, mfc="none" if marker == "o" else colour, mec=colour, mew=0.8, ls="none",
                    label=f"{name} grid, {len(nodes)} energies")
        print(name, len(nodes), "energies; largest", sigma.max(), spectrum.max(), "over", (sigma > 1e-3).sum(), (spectrum > 1e-2).sum())
    for ax, limit, label in zip(axes, (1e-3, 1e-2), ("cross-section (relative)", "cumulative")):
        ax.axhline(limit, color="#1a202c", lw=0.8, ls="--")
        ax.set_yscale("log")
        ax.set_ylim(limit / 100, limit * 30)
        ax.set_ylabel(f"error, {label}", fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("incident neutron energy (eV)")
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"thermal_incident_grid.{suffix}", bbox_inches="tight")


if __name__ == "__main__":
    build()
