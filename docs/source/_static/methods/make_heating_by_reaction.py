"""Draw ``heating_by_reaction.svg`` and ``.pdf``: MT301 and MT444 and the reactions that make them.

Data: Fe-56 of JEFF-4.0, from the test tape ``kika/endf/tests/data/micro_fe56_structural.endf``
(the elastic, the capture and the total; no photon data). Run from anywhere; it processes the
tape to 293.6 K, about half a minute on one core, and writes both files next to itself.
"""
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kika.endf import read_endf  # noqa: E402
from kika.endf.model_adapter import decodeReactionSuite  # noqa: E402
from kika.hdf5.processing import processSuite  # noqa: E402
from kika.processing.heating import displacementEnergy  # noqa: E402

HERE = Path(__file__).resolve().parent
TAPE = HERE.parents[3] / "kika/endf/tests/data/micro_fe56_structural.endf"
TEMPERATURE = 293.6
# Above 1e5 eV the resonances merge into a solid band at this width.
WINDOW = (1.0e-3, 1.0e5)
PARTS = {301: "all", 302: "elastic", 402: "capture", 444: "all", 445: "elastic", 447: "capture"}
STYLES = {"all": dict(color="#1a202c", lw=2.2, ls="-", alpha=0.35),
          "elastic": dict(color="#2b6cb0", lw=0.9, ls="-"),
          "capture": dict(color="#c05621", lw=1.1, ls="--")}


def responses():
    suite, _ = decodeReactionSuite(read_endf(str(TAPE)))
    processed = processSuite(suite, [TEMPERATURE], endf=TAPE, omit=("urr",), heatingPartials=(302, 402, 445, 447), workers=1)
    forms = {r.ENDF_MT: next(iter(r.crossSection.forms.values())) for r in processed.productions}
    return {mt: (np.asarray(forms[mt].xs), np.asarray(forms[mt].ys)) for mt in PARTS}


def drawn(energies, values, bins=1500):
    """The lowest and the highest point of each bin of the logarithmic axis: what a line of this width shows."""
    inside = (energies >= WINDOW[0]) & (energies <= WINDOW[1])
    energies, values = energies[inside], values[inside]
    group = (np.log(energies / WINDOW[0]) / np.log(WINDOW[1] / WINDOW[0]) * bins).astype(int)
    keep = [i[pick(values[i])] for i in np.split(np.arange(len(group)), np.flatnonzero(np.diff(group)) + 1)
            for pick in (np.argmin, np.argmax)]
    keep = np.unique([0, *keep, len(group) - 1])
    return energies[keep], values[keep]


def build(tables, folder=HERE, suffixes=("svg", "pdf")):
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True, gridspec_kw=dict(hspace=0.08))
    for ax, mts, name in zip(axes, ((301, 302, 402), (444, 445, 447)), ("heating, MT 301", "damage energy, MT 444")):
        for mt in mts:
            part = PARTS[mt]
            x, y = drawn(*tables[mt])
            ax.plot(x, np.where(y > 0, y, np.nan), label=f"MT {mt}" if part == "all" else part, **STYLES[part])
        ax.set_yscale("log")
        ax.set_ylim(0.5, 2.0e6)
        ax.set_ylabel(f"{name} (eV·b)")
        ax.tick_params(labelsize=8)
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    axes[1].set_xscale("log")
    axes[1].set_xlim(*WINDOW)
    axes[1].set_xlabel("incident neutron energy (eV)")
    fig.suptitle(f"Fe-56, JEFF-4.0, {TEMPERATURE} K; $E_d$ = {displacementEnergy(26):g} eV", fontsize=9, y=0.92)
    for suffix in suffixes:
        fig.savefig(Path(folder) / f"heating_by_reaction.{suffix}", bbox_inches="tight", dpi=130)


if __name__ == "__main__":
    build(responses())
