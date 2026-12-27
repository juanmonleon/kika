"""Draw ``resonance_covariance.svg`` and ``.pdf``: the uncertainty of a cross-section around two resonances, to first order and drawn.

Data: Na-23 of ENDF/B-VIII.1, ``endf/endfb81/n-011_Na_023.endf`` under ``KIKA_NUCLEAR_DATA``. 400 sets of
parameters are drawn from the covariance of the evaluation and the cross-section is computed again with each.
Run from anywhere; it writes both files next to itself.
"""
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kika.endf import ProcessingPlan, process_endf  # noqa: E402
from kika.processing.resonances import prepare_resonances  # noqa: E402
from kika.processing.resonances.derivative_checks import _moved, evaluate_region  # noqa: E402

HERE = Path(__file__).resolve().parent
TAPE = Path(os.environ["KIKA_NUCLEAR_DATA"]) / "endf/endfb81/n-011_Na_023.endf"
WINDOWS = ((2300., 3500.), (7560., 7680.))
MT, DRAWS = 102, 400
#: Distances to the resonance of the drawn points, in widths of the resonance.
OFFSETS = np.array([0., .1, .25, .5, .75, 1., 1.5, 2., 3., 5., 8., 13., 20., 32., 50., 80.])


def drawn(region, energies):
    """The standard deviation of the cross-section over the sets of parameters, over its value without moving them."""
    derivatives, linked = region.derivatives, region.covariance
    resonances, context, number = derivatives._source
    rng = np.random.default_rng(1)
    steps = np.zeros((DRAWS, len(derivatives.parameters)))
    for columns, matrix in linked.blocks:
        values, vectors = np.linalg.eigh(matrix)
        steps[:, columns] = rng.standard_normal((DRAWS, len(columns))) * np.sqrt(np.clip(values, 0, None)) @ vectors.T
    listed = np.array([p.value for p in derivatives.parameters])
    width = np.array([p.name != "ER" for p in derivatives.parameters])
    # A width drawn beyond zero is reflected: the evaluation gives no sign to it.
    steps = np.where(width & ((listed + steps) * listed < 0), -steps - 2 * listed, steps)

    def section(step):
        moves = {p: s for p, s in zip(derivatives.parameters, step) if s}
        prepared = prepare_resonances(_moved(resonances, number, moves) if moves else resonances, context)
        side = next(r for r in prepared.regions if r.low == derivatives.low and r.approximation != "Unresolved")
        return evaluate_region(energies, side, context)[MT]
    return np.std([section(s) for s in steps], axis=0) / section(np.zeros(steps.shape[1]))


def build():
    run = process_endf(str(TAPE), ProcessingPlan(temperatures=(293.6,), urr=False, heating=False, workers=1))
    covariance = run.resonance_covariance()
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for ax, (low, high) in zip(axes, WINDOWS):
        region = covariance.regions[0]
        level = max((v for v in region.derivatives.levels.values() if low < v.energy < high), key=lambda v: v.widths["GN"])
        width = sum(map(abs, level.widths.values()))
        points = level.energy + width * np.concatenate([-OFFSETS[:0:-1], OFFSETS])
        points = points[(points > low) & (points < high)]
        energies = np.union1d(np.linspace(low, high, 241), level.energy + width * np.sinh(np.linspace(-8, 8, 801)) / 100)
        energies = np.union1d(energies[(energies > low) & (energies < high)], points)
        cold, hot = covariance.at(energies, 0), covariance.at(energies, 293.6)
        place = lambda e: (e - level.energy) / width
        ax.plot(place(energies), 100 * cold.relative_deviation(MT), color="#2b6cb0", lw=1.2, label="first order, 0 K")
        ax.plot(place(energies), 100 * hot.relative_deviation(MT), color="#c05621", ls="--", lw=1.2, label="first order, 293.6 K")
        spread = drawn(region, points)
        ax.plot(place(points), 100 * spread, "o", ms=3.2, mfc="none", color="#1a202c",
                label="drawn parameters, 0 K")
        index, ratio = cold.index(MT), cold.relative_deviation(MT)[np.isin(energies, points)] / spread
        print(f"{low:g} to {high:g} eV: index {index.min():.2g} to {index.max():.2g} at 0 K, "
              f"{hot.index(MT).min():.2g} to {hot.index(MT).max():.2g} at 293.6 K; "
              f"first order over drawn {ratio.min():.2g} to {ratio.max():.2g}")
        for x, r in zip(place(points), ratio):
            print(f"  {x:7.2f} widths: {r:.2g}")
        ax.set(xlim=place(np.array([low, high])), xlabel="distance to the resonance (widths)",
               ylabel="standard deviation of the capture (%)")
        ax.tick_params(labelsize=8)
        ax.legend(frameon=False, fontsize=8, loc="lower center")
    axes[0].set_ylim(0, 4)
    axes[1].set(yscale="log", ylim=(.3, 5e4))
    axes[1].set_xscale("symlog", linthresh=1, linscale=.8)
    axes[1].set(xlim=(-100, 100), xticks=[-100, -10, -1, 0, 1, 10, 100], xticklabels=["-100", "-10", "-1", "0", "1", "10", "100"])
    axes[0].set_title("resonance at 2.81 keV, width 376 eV", fontsize=9)
    axes[1].set_title("resonance at 7.62 keV, width 0.61 eV", fontsize=9)
    fig.tight_layout()
    for suffix in ("svg", "pdf"):
        fig.savefig(HERE / f"resonance_covariance.{suffix}", bbox_inches="tight")
    return fig


if __name__ == "__main__":
    import sys

    fig = build()
    if len(sys.argv) > 1:
        fig.savefig(sys.argv[1], dpi=110)
