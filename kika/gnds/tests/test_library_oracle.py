"""Every ENDF/B-VIII.1 tape: kika's GNDS against NNDC's, and the 0 K cross section.

The library-wide counterpart of the three Fe-56 oracles beside this file. For
each tape of the library it

1. writes kika's GNDS of the tape and reads it back, reads NNDC's GNDS of the
   same evaluation (written by FUDGE), and compares the two models: the cross
   sections point by point, the resolved resonances as a set, the unresolved
   parameters, the covariances (gridded matrices on their union grid, the other
   components and the resonance-parameter covariances term by term) and every
   other field reaction by reaction;
2. reconstructs the 0 K cross section from the tape and from kika's GNDS and
   asks for the same points and the same values.

A difference is either zero or one of :data:`EXPECTED`, each with its reason and,
where it has a size, its bound. Anything else fails the test and is printed in
full. There is no tolerance outside that list.

Data: the tapes from ``$KIKA_NUCLEAR_DATA/endf/endfb81``, NNDC's GNDS from
``$KIKA_NUCLEAR_DATA/gnds/endfb81``. Without them
the tests skip. ``KIKA_LIBRARY=jeff40`` runs the library ``jeff40/`` instead;
with no NNDC GNDS for it, only the reconstruction test runs. ``KIKA_LIBRARY_TAPES``
restricts the run to a comma-separated list of tapes, by file stem
(``n-026_Fe_056``, ``Fe56_jeff4.0``) or by nuclide (``Fe-56``, ``Am-242m1``)::

    KIKA_LIBRARY_TAPES=H-1,Fe-56 pytest -m slow kika/gnds/tests/test_library_oracle.py

Marked ``slow`` and ``tape``: the whole library is hours of work.
"""
from __future__ import annotations

import collections
import dataclasses
import importlib.util
import itertools
import os
import re
from pathlib import Path
from typing import List, Optional

import numpy as np
import pytest

from kika._nuclear_data import nuclear_data

from kika.nuclear_data.model import (Interpolation, Reference, Regions1d,
                                     ResonancesWithBackground, XYs1d)
from kika.nuclear_data.model.compare import modelDifferences
from kika.nuclear_data.model.covariances import (CovarianceMatrix, Mixed,
                                                 ShortRangeSelfScalingVariance, Sum)

# by path: a bare `from conftest import` takes whichever conftest is first on sys.path
_spec = importlib.util.spec_from_file_location(
    "_kika_root_conftest", Path(__file__).resolve().parents[3] / "conftest.py")
_root = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_root)

pytestmark = [pytest.mark.slow, pytest.mark.tape, pytest.mark.gnds]

#: Bookkeeping the field comparison skips everywhere: none of it is physics, and
#: ``crossSection`` is compared number by number in its own test.
IGNORED_FIELDS = ("report", "provenance", "applicationData", "documentation", "crossSection")

LIBRARY = os.environ.get("KIKA_LIBRARY", "endfb81")
#: Each library's tape files, in every naming they come in.
TAPE_GLOBS = {"endfb81": ("n-*.endf",), "jeff40": ("*_jeff4.0.endf", "n_*.jeff")}
#: (symbol, mass, isomer) in a tape's stem: n-026_Fe_056, Fe56_jeff4.0, n_26-Fe-056g.
STEM_NUCLIDE = (r"n-\d+_([A-Za-z]+)_(\d+)(m\d*)?", r"([A-Za-z]+)(\d+)(m\d*)?_jeff4\.0",
                r"n_\d+-([A-Za-z]+)-(\d+)(?:g|(m\d*))?")


@dataclasses.dataclass(frozen=True)
class Expected:
    """A difference that is known and explained; *bound* caps its relative size."""

    check: str
    pattern: str
    reason: str
    bound: float = 0.0
    tapes: str = ".*"


@dataclasses.dataclass(frozen=True)
class Difference:
    check: str
    key: str
    size: Optional[float] = None

    def __str__(self):
        return self.key if self.size is None else f"{self.key} (rel {self.size:.2e})"


EXPECTED: List[Expected] = [
    Expected("xs", r"\w+ MT\d+: forms \['eval'\] != \['eval', 'recon'\]",
             "NNDC also carries FUDGE's reconstructed resonance cross section as a 'recon' form"),
    Expected("xs", r"Sums MT8(5[1-9]|6\d|7[01]): values( \(NNDC's nine digits\))?", bound=4e-9,
             reason="MF33 lumped sums: each code adds the summands on its own and rounds the result"),
    Expected("xs", r"Sums MT103: values \(NNDC's nine digits\)", tapes="n-026_Fe_056",
             reason="a summed MT only MF33 states: kika keeps the sum of the partials as doubles, "
                    "FUDGE writes it to nine significant digits"),
    Expected("field", r".*Q\.domainMin: kika's 1e-05 below NNDC's",
             "a constant Q: kika states it from the lowest incident energy, FUDGE from the threshold"),
    Expected("field", r".*multiplicity\.forms\['eval'\]: a constant XYs1d against Constant1d, same value",
             "a constant multiplicity: kika keeps ENDF's table, FUDGE writes constant1d"),
    Expected("field", r".*outputChannel\.process: None != '[^']*'",
             "outputChannel/@process is FUDGE's descriptive tag; kika does not write it"),
    Expected("field", r".*products\[[^\]]+\]: only in NNDC, distribution Unspecified",
             "FUDGE adds the residual ENDF does not tabulate, with an unspecified distribution"),
    Expected("field", r".*\.distribution\.forms\['eval'\]: unspecified on both sides, the frame "
                      r"<Frame\.lab: 'lab'> != <Frame\.centerOfMass: 'centerOfMass'>",
             "a residual with no MF4/MF6 (B-10 MT601): an unspecified form carries no data; kika "
             "gives it the model's default frame, FUDGE the centre of mass"),
    Expected("field", r"Reactions MT\d+ \| \w+: MF4 LCT=2 with MF5 on the tape, centre of mass in kika, "
                      r"lab in NNDC",
             "kika follows the tape: the angular distribution's frame is MF4's LCT (O-18 MT16); "
             "FUDGE puts the product in the lab, the frame of MF5's spectra"),
    Expected("field", r"Sums MT\d+ \| summands: MT \[.*\] != \[.*\]",
             "kika sums over partial sums (MT3, MT4…), FUDGE over the leaves; the xs test compares the values"),
    Expected("field", r"OrphanProducts MT\d+ \| outputChannel\.products\[photon#\d+\]\.multiplicity"
                      r"\.forms\['eval'\](\.function1ds\[i\])?\.(xs|ys): shape \(#,\) != \(#,\)",
             bound=7.9, tapes="n-005_B_011|n-011_Na_023",
             reason="MF13 sigma_g/sigma: kika divides on the union grid (m*sigma is the tape's sigma_g), "
                    "FUDGE on MF13's grid only"),
    Expected("field", r"OrphanProducts MT\d+ \| outputChannel\.products\[photon#\d+\]\.distribution"
                      r"\.forms\['eval'\]\.energy\.domainMin: # != #", bound=3.4, tapes="n-005_B_011",
             reason="a line's domain: kika starts it where its MF13 table does, FUDGE at the threshold"),
    Expected("field", r"OrphanProducts MT3 \| outputChannel\.products\[photon#0\]\.multiplicity\.forms"
                      r"\['eval'\]\.function1ds\[i\]\.interpolation: <Interpolation\.linlin: 'lin-lin'> != "
                      r"<Interpolation\.flat: 'flat'>", tapes="n-011_Na_023",
             reason="the tape's histogram region has sigma_g = 0; a zero multiplicity is the same in any law"),
    Expected("xs", r"\w+ MT\d+: values at a resonance-region edge \(NNDC's nine digits\)",
             "a point both codes add where the background splits at a region edge (Ru-104 MT2 at "
             "11120 eV), interpolated in the tape's table: kika keeps the double, FUDGE nine digits"),
    Expected("xs", r"OrphanProducts MT\d+: only in kika, on an MT with no cross section",
             "NNDC wrong: MF13 photons on an MT with no MF3 (N-14 MT28 and MT32); kika keeps them with "
             "the section's own sigma_g, as NJOY does, FUDGE drops them"),
    *(Expected(check, r"OrphanProducts MT\d+: MF13 with no MF3, the tape's sigma_g in kika, m times an "
                      r"MT\d+ sum in NNDC",
               "MF13 on an MT with no MF3 (Mo-92 MT3): kika's orphan states the tape's sigma_g with the "
               "lines' sigma_k/sigma_g, FUDGE builds the MT sum the tape does not state and divides by it; "
               "proven per line on the tape (mf13WithoutMf3)") for check in ("xs", "field")),
    Expected("xs", r"\w+ MT\d+: energies \(NNDC's nine digits\)",
             "NNDC wrong: the tape states energies to ten digits (Li-7 MT102: 0.1090507741 eV); kika "
             "keeps them, FUDGE writes nine"),
    Expected("field", r".*\.forms: none in kika, unspecified in NNDC",
             "a quantity the tape does not state (MF1/455 without MF5/455: the families' yields and "
             "spectra): kika writes no form, FUDGE an unspecified one"),
    Expected("field", r"Reactions MT(19|20|21|38) \| outputChannel\.products\[n#0\]\.multiplicity\.forms: "
                      r"none in kika, a link to MT18's nu-bar in NNDC",
             "a fission chance's neutrons: the tape gives nu-bar for MT18 only and kika states none per "
             "chance; FUDGE links each chance to MT18's"),
    Expected("field", r"OrphanProducts MT18 \| outputChannel\.Q\.value: MF3's QI in kika, MT18's Q in NNDC",
             "MT18's photons on an orphan: kika's keeps the tape's MF3 QI; NNDC's file has no QI for "
             "MT18, so the orphan made on reading it takes MT18's Q"),
    Expected("field", r".*\.href: the same reaction's, labelled by each code its own way",
             "a link into a reaction: kika labels it MT<n>, FUDGE by its process; both name one MT"),
    Expected("field", r".*: only the last value of a histogram, which no interval uses",
             "kika keeps the tape's trailing value of a flat table, FUDGE writes 0"),
    Expected("field", r".*: NNDC moved a step or end point by at most 0\.001 eV",
             "FUDGE moves a repeated or final outgoing energy by 1e-3 eV; kika keeps the tape's table"),
    Expected("field", r".*: a repeat or step edge GNDS cannot hold, put back by kika's tape data",
             "kika's GNDS states the table as FUDGE does; reading it back, the tape data restores the "
             "tape's repeated point or step edge (Fe-56 MT16's photon yield at its threshold)"),
    Expected("field", r".*: two regions in kika, one table with a step moved by at most 0\.001 eV in NNDC",
             "a step in outgoing energy: kika keeps it as two regions, FUDGE moves the point by 1e-6 eV"),
    Expected("field", r"Reactions MT\d+ \| outputChannel\.(products\[[^\]]+\]\.outputChannel\.)?"
                      r"products\[photon#\d+\]\.(multiplicity\.forms\['eval'\]\.ys|distribution\.forms"
                      r"\['eval'\]\.energy(\.function1ds\[i\])+\.ys): arrays differ", bound=5e-15,
             reason="photon yields and normalised spectra are computed doubles; FUDGE writes them at 15 "
                    "significant digits, at most 5e-15 off (Pb-207 MT16: kika's equal the tape's decode)"),
    Expected("field", r".*products\[photon#\d+\]\.multiplicity\.forms\['eval'\]: a photon line on its "
                      r"subsection's whole incident grid, 0 where the tape leaves it out; NNDC only "
                      r"from its first to its last listing", bound=5e-15,
             reason="a line LAW=1 leaves out at an incident energy has probability 0 there, so it ramps "
                    "from 0 as in NJOY's ACER; FUDGE starts it with a step at its first listing. Equal on "
                    "NNDC's points to FUDGE's 15 digits"),
    Expected("field", r".*products\[photon#\d+\]\.distribution\.forms\['eval'\]\.energy\.domain(Min|Max): "
                      r"a photon line's domain is its subsection's in kika, with multiplicity 0 beyond NNDC's",
             reason="the same lines: their domain is the subsection's incident grid"),
    Expected("field", r".*products\[photon#\d+\]: only in kika, a line the tape lists at one incident "
                      r"energy, which FUDGE drops", tapes="n-094_Pu_242",
             reason="Pu-242 MT37: 46 lines only at 20 MeV, 0.79 photons per reaction there; kika keeps "
                    "them, ramping from 0 at 19.5 MeV as ACER does"),
    Expected("field", r".*delayedNeutrons\[i\]\.label: '#' != '#'",
             "delayed-neutron families: FUDGE labels them from 0, kika from 1"),
    Expected("field", r".*delayedNeutrons\[i\]\.product\.distribution\.forms\['eval'\]\.energy\.g\.axes"
                      r"\.axes\[i\]\.label: 'energy_out / theta\(energy_in\)' != 'energy_out / theta\( energy_in \)'",
             "axis label text; FUDGE pads the parentheses"),
    Expected("field", r".*delayedNeutrons\[i\]\.product\.multiplicity\.forms\['eval'\]\.ys: arrays differ",
             bound=2e-16, reason="p_k(E) * nu_d(E) evaluated by each code"),
    Expected("field", r".*delayedNeutrons\[i\]\.product\.multiplicity\.forms\['eval'\]: kika's family "
                      r"carries on past NNDC's end, p_k held to the delayed nu-bar's",
             bound=2.3e-16, tapes="n-094_Pu_240",
             reason="the tape gives p_k to 20 MeV and nu_d to 30: kika holds p_k so the families sum to "
                    "nu_d, and the conversion report says so; FUDGE stops at 20 MeV"),
    Expected("field", r"Reactions MT\d+ \| outputChannel\.products\[[^\]]+\]\.outputChannel\.Q\.value: # != #",
             bound=2e-16, reason="a level energy QM - QI computed in binary; FUDGE keeps the decimal"),
    Expected("field", r"Reactions MT802 \| outputChannel\.products\[Cr53_e2#0\]\.outputChannel\.Q\.value: # != #",
             bound=1e-7, tapes="n-026_Fe_056",
             reason="NNDC wrong: the tape's QM - QI is 1006270.1 eV, FUDGE writes its PoPs level, 1006270.0"),
    Expected("field", r"Reactions MT6(0[2-9]|1[0-6]) \| outputChannel\.products\[Tl207_e\d+#0\]\.outputChannel"
                      r"\.Q\.value: # != #", bound=2.3e-7, tapes="n-082_Pb_207",
             reason="the tape disagrees with itself: MF3's QM - QI puts each level 0.3 eV below MF12's ES "
                    "(MT602: 1348179.7 against 1348180 eV); kika takes MF3's, as its PoPs does, FUDGE MF12's"),
    Expected("field", r"Reactions MT\d+ \| outputChannel\.products\[[^\]]+\]\.distribution\.forms\['eval'\]"
                      r"\.energy\.mass\.value: # != #", bound=2.1e-10,
             reason="phase-space mass APSX * m_n: kika's m_n is CODATA's 1.00866491595 u, FUDGE's differs"),
    Expected("field", r"Productions MT\d+ \| outputChannel\.(products\[[^\]]+\]\.multiplicity\.forms\['eval'\]"
                      r"\.domain(Min|Max)_|Q\.domain(Min|Max)): the production's own domain in kika, its reaction's or the "
                      r"projectile's in NNDC",
             "a constant yield and the Q: kika states them on the production's table (Mn-55 MT30: 29.4-60 MeV), FUDGE "
             "on the reaction's domain or the projectile's"),
    Expected("field", r"Reactions MT\d+ \| outputChannel\.products\[n#0\]\.distribution\.forms\['eval'\]"
                      r"\.energy\.weighted\[i\]\.weight\.label: None != 'weight'",
             "a form label FUDGE writes and kika omits"),
    Expected("field", r"Reactions MT\d+ \| outputChannel\.products\[photon#\d+\]\.distribution\.forms\['eval'\]: "
                      r"Uncorrelated != AngularTwoBody",
             "an MF6 LAW=2 photon with AWP: kika keeps the stated energy as primaryGamma, which "
             "angularTwoBody cannot hold; the Legendre table is the same"),
    Expected("field", r"Reactions MT\d+ \| outputChannel\.products\[[^\]]+\]\.distribution\.forms\['eval'\]"
                      r"\.recoilHref: \"\.\./\.\./\.\./\.\./product\[@label='photon'\]/distribution/uncorrelated"
                      r"\[@label='eval'\]\" != \"\.\./\.\./\.\./\.\./product\[@label='photon'\]/distribution/"
                      r"angularTwoBody\[@label='eval'\]\"",
             "the recoil points at the photon's form, uncorrelated in kika for the reason above"),
    Expected("field", r"Reactions MT18 \| outputChannel\.Q\.value: # != #", bound=5e-15,
             reason="MF1/458's EFR+ENP+EGP at 1e-5 eV: kika keeps the double, FUDGE writes 15 digits"),
    Expected("field", r".*\.energy\.function1ds\[i\]: all zero in kika, a unit box on \[0, 2e-05\] eV in NNDC",
             "NNDC wrong: the tape's continuum is zero there (Cl-35 MT32 at 16.01184 MeV, on [0, 3e5] eV); "
             "FUDGE replaces it by a box"),
    Expected("xs", r"Sums MT852: npts \d+ != \d+", bound=9.4e-4, tapes="n-092_U_23[58]",
             reason="NNDC wrong: kika's lumped sum is within 1e-4 of the sum of the tape's log-log "
                    "summands, the linearisation tolerance; FUDGE's is up to 9.4e-4 from kika's"),
    Expected("res", r"unresolved\.tabulatedWidths\.(scatteringRadius|radiusPolicy\.phaseRadius\.values): "
                    r"NNDC's is kika's double written in decimal",
             "AP * 10 to fm: kika keeps the double, FUDGE writes it in decimal"),
    Expected("res", r"unresolved\.tabulatedWidths\.PoPs\.particles\['[^']+'\]\.mass\.value: one AWRI "
                    r"times each code's neutron mass",
             "the URR target mass is the tape's AWRI times the neutron mass: kika's is CODATA 2018's "
             "1.00866491595 u, FUDGE's 1.00866491574 u, written to 12 digits"),
    Expected("res", r"unresolved\.tabulatedWidths\.PoPs\.particles\['[^']+'\]\.(charge|energy|halflife): None != .*",
             "kika's URR PoPs carries the target's mass and spin only"),
    Expected("res", r"unresolved\.spinGroups\[i\]\.levelSpacingFunction\.label: 'eval' != None",
             "a form label kika writes and FUDGE omits"),
    Expected("res", r"unresolved\.tabulatedWidths\.(scatteringRadius: # != None|radiusUnit: 'fm' != None)",
             tapes="n-079_Au_197",
             reason="URR NRO=1, NAPS=0: the tape states AP = 0 beside AP(E); kika keeps the constant, "
                    "which ENDF writes back, FUDGE only AP(E)"),
    Expected("res", r"unresolved\.tabulatedWidths\.radiusPolicy\.channelMode: 'phase' != 'mass'",
             tapes="n-075_Re_185",
             reason="NNDC wrong: the tape's URR is NAPS=1, which GNDS 2.0 cannot state on tabulatedWidths, "
                    "and FUDGE reads the absent flag as NAPS=0"),
    Expected("res", r"unresolved\.(tabulatedWidths\.energyGrid|spinGroups\[i\]\.(levelSpacing|"
                    r"channel\[MT\w+\]\.widths)): shape \(#,\) != \(#,\)", tapes="n-090_Th_229",
             reason="the tape states 10 eV twice with equal values; kika keeps the node, which ENDF "
                    "writes back, FUDGE drops it"),
    Expected("res", r"unresolved\.spinGroups\[i\]\.(levelSpacingFunction|channel\[MT\w+\]\.averageFunction"
                    r"(\.function1ds\[i\])?)\.(xs|ys): shape \(#,\) != \(#,\)", tapes="n-090_Th_229",
             reason="the same repeated node in the curves; bound 0: the same function"),
    Expected("res", r"resolved\[\d+\]: the same resonances, kika with more all-zero widths",
             "an R-matrix spin group's fission column that is zero throughout: kika keeps the tape's "
             "column, which LRF=3 writes back; FUDGE drops it (U-238 J=3/2 GFB)"),
    Expected("res", r"unresolved\.tabulatedWidths\.PoPs: PoPs != NoneType",
             "kika writes the URR's own PoPs (target spin and mass); FUDGE reads them from the suite's"),
    Expected("res", r"unresolved\.tabulatedWidths\.PoPs\.particles: keys \['(\w+)_e\d+'\] != "
                    r"\['\1', '\1_e\d+'\]",
             "an isomeric target (Cd-115m1): kika's URR PoPs holds the target's level, FUDGE's the "
             "level and its ground state, which the resonances do not involve"),
    Expected("field", r".*products\[[^\]]+\]\.label: '[^']*' != '[^']*'",
             "a product label is a name; the photons of a channel are matched by line, not by label"),
    Expected("cov", r"section .*: (relative|absolute) matrix, NNDC's is kika's to 15 digits",
             "a computed covariance (LB=2's f_k f_l): kika keeps the double, FUDGE writes 15 digits"),
    Expected("cov", r"section \(\(0, 34, 51, \(0\.0,\)\), \(0, 34, (2|51), \(1\.0,\)\)\): only in (NNDC|kika)",
             tapes="n-092_U_238",
             reason="NNDC wrong: its L0-L1 block of MT51 links MT51's distribution and labels the column "
                    "ENDF_MFMT 34,2"),
    Expected("cov", r"parameterCovariance\[\d+\]: matrix", bound=1e-15,
             reason="FUDGE writes the parameter covariance with 15 significant figures, kika every digit"),
    Expected("recon", r"MT8(5[1-9]|6\d|7[01]): values", bound=1e-15,
             reason="an MF33 lumped sum rebuilt from its summands; the order of the additions differs"),
    Expected("recon", r"MT\d+: npts \d+ != \d+", bound=1e-15,
             reason="a point collinear with its neighbours dropped where two regions merge, as FUDGE does"),
]


def _explained(tape, difference):
    for entry in EXPECTED:
        if (entry.check == difference.check and re.fullmatch(entry.tapes, tape)
                and re.fullmatch(entry.pattern, difference.key)
                and (difference.size is None or difference.size <= entry.bound)):
            return entry
    return None


def _assertExplained(tape, differences):
    unexplained = [d for d in differences if _explained(tape, d) is None]
    assert not unexplained, (
        f"{tape}: {len(unexplained)} unexplained difference(s):\n  "
        + "\n  ".join(str(d) for d in unexplained))


def _nndcDirectory() -> Optional[Path]:
    return nuclear_data("gnds", LIBRARY)


def _nuclide(symbol, mass, isomer):
    # JEFF writes the first isomer as plain m, ENDF/B as m1
    return symbol.capitalize(), int(mass), "m1" if isomer == "m" else isomer or ""


def _nuclideOfStem(stem):
    for pattern in STEM_NUCLIDE:
        match = re.fullmatch(pattern, stem)
        if match:
            return _nuclide(*match.groups())
    return None


def _wanted(token, stems):
    """The stems *token* names: a stem itself, or a nuclide (``Fe-56``, ``Am-242m1``)."""
    token = token.strip()
    if token in stems:
        return {token}
    match = re.fullmatch(r"([A-Za-z]+)-?(\d+)(m\d*)?", token)
    if match is None:
        raise ValueError(f"KIKA_LIBRARY_TAPES: {token!r} is neither a tape stem nor a nuclide")
    nuclide = _nuclide(*match.groups())
    return {s for s in stems if _nuclideOfStem(s) == nuclide}


def _tapeFiles(library):
    return {p.stem: p for pattern in TAPE_GLOBS[LIBRARY] for p in library.glob(pattern)}


def _tapes():
    if LIBRARY not in TAPE_GLOBS:
        raise ValueError(f"KIKA_LIBRARY: {LIBRARY!r} is not one of {sorted(TAPE_GLOBS)}")
    library = _root.resolve_library(LIBRARY)
    if library is None:
        return None, f"the {LIBRARY} tapes (set KIKA_NUCLEAR_DATA)"
    stems = sorted(_tapeFiles(library))
    wanted = os.environ.get("KIKA_LIBRARY_TAPES")
    if wanted:
        chosen = set().union(*(_wanted(t, stems) for t in wanted.split(",") if t.strip()))
        stems = [s for s in stems if s in chosen]
    return library, stems


def pytest_generate_tests(metafunc):
    if "tape" not in metafunc.fixturenames:
        return
    library, stems = _tapes()
    if library is None:
        metafunc.parametrize("tape", [pytest.param(None, marks=pytest.mark.skip(
            reason=f"{stems} not reachable"))], scope="module")
        return
    metafunc.parametrize("tape", stems, ids=stems, scope="module")


@pytest.fixture(scope="module")
def endf(tape):
    return _tapeFiles(_tapes()[0])[tape]


@pytest.fixture(scope="module")
def paths(tape, endf):
    nndc = _nndcDirectory()
    if nndc is None or not (nndc / f"{tape}.endf.gnds.xml").is_file():
        pytest.skip(f"NNDC's GNDS of {tape} not reachable (set KIKA_NUCLEAR_DATA)")
    return endf, nndc


def _writeKikaGnds(endf, directory, covariances):
    import kika

    directory.mkdir(parents=True, exist_ok=True)
    out = directory / f"{endf.stem}.endf.gnds.xml"
    kika.write(kika.read(str(endf), covariances=covariances), out, format="gnds")
    return out


def _readGnds(path, covariances=False):
    from kika.gnds.covariances import readCovarianceSuite
    from kika.gnds.decode import readReactionSuite
    from kika.gnds.xpath import Document

    document = Document.parse(path)
    suite, _ = readReactionSuite(document)
    if not covariances:
        return suite, None
    covarianceFile = path.parent / "Covariances" / path.name.replace(".gnds.xml", ".gnds-covar.xml")
    if not covarianceFile.is_file():
        return suite, None
    return suite, readCovarianceSuite(Document.parse(covarianceFile), {"reactions": document})[0]


@pytest.fixture(scope="module")
def kikaGnds(tape, endf, tmp_path_factory):
    return _writeKikaGnds(endf, tmp_path_factory.mktemp(tape), covariances=True)


@pytest.fixture(scope="module")
def suites(tape, paths, kikaGnds):
    return _readGnds(kikaGnds)[0], _readGnds(paths[1] / f"{tape}.endf.gnds.xml")[0]


def _byMT(suite):
    out = collections.defaultdict(list)
    for container in (suite.reactions, suite.sums, suite.productions, suite.fissionComponents,
                      suite.incompleteReactions, getattr(suite, "orphanProducts", [])):
        for reaction in container:
            if reaction.ENDF_MT is not None:
                out[(type(container).__name__, reaction.ENDF_MT)].append(reaction)
    return out


def _productPid(production):
    products = production.outputChannel.products.products if production.outputChannel else []
    return next((q.pid for q in products if q.pid != "photon"), None)


def _paired(key, mine, theirs):
    """``(pairs, kika's unpaired, NNDC's unpaired)``: productions by their product, the rest in order."""
    if key[0] != "Productions":
        n = min(len(mine), len(theirs))
        return list(zip(mine, theirs)), mine[n:], theirs[n:]
    byPid = {_productPid(t): t for t in theirs}
    pairs = [(m, byPid[_productPid(m)]) for m in mine if _productPid(m) in byPid]
    paired = {id(t) for _, t in pairs} | {id(m) for m, _ in pairs}
    return pairs, [m for m in mine if id(m) not in paired], [t for t in theirs if id(t) not in paired]


def _pointwise(form):
    if isinstance(form, ResonancesWithBackground):
        pieces = [_pointwise(region) for region in form.background.regions.values()
                  if region is not None]
        if not pieces or any(piece is None for piece in pieces):
            return None
        return (np.concatenate([p[0] for p in pieces]), np.concatenate([p[1] for p in pieces]))
    if isinstance(form, XYs1d):
        return np.asarray(form.xs, float), np.asarray(form.ys, float)
    if isinstance(form, Regions1d):
        xs, ys, _ = form.toEndfRegions()
        return np.asarray(xs, float), np.asarray(ys, float)
    return None


def _collapseRepeatedPoints(xs, ys):
    """Drop each point that repeats the previous one in both coordinates."""
    keep = np.ones(xs.size, dtype=bool)
    keep[1:] = ~((xs[1:] == xs[:-1]) & (ys[1:] == ys[:-1]))
    return xs[keep], ys[keep]


def _relative(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if b.size else 0.0


def _comparePointwise(check, name, mine, theirs):
    """Differences between two tabulated functions, after collapsing redundant repeats."""
    (mx, my), (tx, ty) = (_collapseRepeatedPoints(*mine), _collapseRepeatedPoints(*theirs))
    if mx.size != tx.size:
        grid = np.union1d(mx, tx)
        size = _relative(np.interp(grid, mx, my), np.interp(grid, tx, ty))
        return [Difference(check, f"{name}: npts {mx.size} != {tx.size}", size)]
    if np.array_equal(mx, tx) and np.array_equal(my, ty):
        return []
    if check == "xs" and np.array_equal(mx, tx) and np.array_equal(_nineDigits(my), ty):
        return [Difference(check, f"{name}: values (NNDC's nine digits)")]
    if (check == "xs" and np.array_equal(_nineDigits(mx), tx)
            and (np.array_equal(my, ty) or np.array_equal(_nineDigits(my), ty))):
        return [Difference(check, f"{name}: energies (NNDC's nine digits)")]
    return [Difference(check, f"{name}: values", max(_relative(mx, tx), _relative(my, ty)))]


def _nineDigits(values):
    """*values* as FUDGE writes a computed table: nine significant digits."""
    return np.array([float(f"{v:.8e}") for v in values])


def crossSectionDifferences(mine, theirs):
    out = []
    M, T = _byMT(mine), _byMT(theirs)
    for key in sorted(set(M) ^ set(T)):
        hostless = (key in M and key[0] == "OrphanProducts"
                    and not any(k[1] == key[1] for k in M if k != key)
                    and not any(isinstance(r.crossSection.forms.get("eval"), Reference) for r in M[key]))
        out.append(Difference("xs", f"{key[0]} MT{key[1]}: only in "
                                    f"{'kika' if key in M else 'NNDC'}"
                                    f"{', on an MT with no cross section' if hostless else ''}"))
    for key in sorted(set(M) & set(T)):
        name = f"{key[0]} MT{key[1]}"
        pairs, onlyM, onlyT = _paired(key, M[key], T[key])
        for extra, side in ((onlyM, "kika"), (onlyT, "NNDC")):
            for reaction in extra:
                out.append(Difference("xs", f"{name} {_productPid(reaction) or ''}: only in {side}"
                                      if key[0] == "Productions" else
                                      f"{name}: {len(M[key])} != {len(T[key])} reactions"))
        for mr, tr in pairs:
            mf = mr.crossSection.forms if mr.crossSection else {}
            tf = tr.crossSection.forms if tr.crossSection else {}
            if set(mf) != set(tf):
                out.append(Difference("xs", f"{name}: forms {sorted(mf)} != {sorted(tf)}"))
            a, b = mf.get("eval"), tf.get("eval")
            if a is None and b is None:
                continue
            if isinstance(a, Reference) or isinstance(b, Reference):
                if not (isinstance(a, Reference) and isinstance(b, Reference)):
                    out.append(Difference("xs", f"{name}: {type(a).__name__} != {type(b).__name__}"))
                continue
            pa, pb = _pointwise(a), _pointwise(b)
            if pa is None or pb is None:
                out.append(Difference("xs", f"{name}: not compared, {type(a).__name__} "
                                            f"against {type(b).__name__}"))
                continue
            out += [_atRegionEdges(d, a, pa, pb) for d in _comparePointwise("xs", name, pa, pb)]
    return out


def _atRegionEdges(difference, form, mine, theirs):
    """Nine-digit differences only where the background splits at a resonance-region edge.

    There both codes add a point the tape does not state, interpolated in the
    tape's table: kika keeps the double, FUDGE writes nine digits.
    """
    if not (difference.key.endswith("values (NNDC's nine digits)")
            and isinstance(form, ResonancesWithBackground)):
        return difference
    (mx, my), (_, ty) = (_collapseRepeatedPoints(*mine), _collapseRepeatedPoints(*theirs))
    edges = {float(e) for r in form.background.regions.values() if r is not None
             for e in (r.domainMin, r.domainMax)}
    if all(float(x) in edges for x in mx[my != ty]):
        return Difference("xs", difference.key.replace(
            "values", "values at a resonance-region edge"))
    return difference


def test_cross_sections_are_nndcs(tape, paths, suites):
    _assertExplained(tape, mf13WithoutMf3(paths[0], *suites, crossSectionDifferences(*suites)))


#: How closely NNDC's multiplicity times the MT3 sum FUDGE builds gives back the tape's sigma_g.
MF13_SUM_BOUND = 6e-3


def _photonEnergy(product):
    return float(getattr(product.distribution.forms["eval"].energy, "value", 0.0) or 0.0)


def _at(form, energies):
    x, y = _pointwise(form)
    return np.interp(energies, x, y)


def _formByHref(suite, href):
    label = re.search(r"\[@label='([^']*)'\]", href).group(1)
    return next((r.crossSection.forms.get("eval") for container in (suite.sums, suite.reactions)
                 for r in container if r.label == label), None)


def _mf13WithoutMf3Proven(endf, mine, theirs):
    """The MTs whose MF13 has no MF3 where both files give the tape's sigma_g back per line.

    kika's orphan has the tape's sigma_g as its cross section, so m*sigma is MF13's table
    exactly; NNDC's refers to a sum over the MT FUDGE builds, and m times that sum is MF13's
    table within MF13_SUM_BOUND. Lines are paired by energy; steps are not compared.
    """
    from kika.endf.read_endf import read_endf

    tape = read_endf(str(endf))
    if 13 not in tape.mf:
        return set()
    proven = set()
    for mt, section in tape.mf[13].mt.items():
        if 3 in tape.mf and mt in tape.mf[3].mt:
            continue
        a = [o for o in mine.orphanProducts if o.ENDF_MT == mt]
        b = [o for o in theirs.orphanProducts if o.ENDF_MT == mt]
        if len(a) != 1 or len(b) != 1:
            continue
        sigmaA, reference = a[0].crossSection.forms.get("eval"), b[0].crossSection.forms.get("eval")
        if isinstance(sigmaA, Reference) or not isinstance(reference, Reference):
            continue
        sigmaB = _formByHref(theirs, reference.href)
        lines = sorted(section.photons, key=lambda line: line.eg)
        sides = [sorted((p for p in o.outputChannel.products if p.pid == "photon"), key=_photonEnergy)
                 for o in (a[0], b[0])]
        if (sigmaB is None or _pointwise(sigmaA) is None or _pointwise(sigmaB) is None
                or any(len(side) != len(lines) for side in sides)):
            continue
        ok = True
        for k, line in enumerate(lines):
            e, y = np.asarray(line.x, float), np.asarray(line.y, float)
            single = np.r_[e[1:] != e[:-1], True] & np.r_[True, e[1:] != e[:-1]]
            for sigma, products, bound in ((sigmaA, sides[0], 1e-12), (sigmaB, sides[1], MF13_SUM_BOUND)):
                multiplicity = _pointwise(products[k].multiplicity.forms["eval"])
                if multiplicity is None or _photonEnergy(products[k]) != line.eg:
                    ok = False
                    break
                inside = single & (e >= multiplicity[0][0]) & (e <= multiplicity[0][-1])
                product = np.interp(e[inside], *multiplicity) * _at(sigma, e[inside])
                ok = ok and np.all(np.abs(product - y[inside]) <= bound * np.abs(y[inside]) + 1e-300)
            if not ok:
                break
        if ok:
            proven.add(mt)
    return proven


def mf13WithoutMf3(endf, mine, theirs, differences):
    """*differences* with those of a proven MF13-without-MF3 MT as one entry each; distributions are not proven."""
    proven = _mf13WithoutMf3Proven(endf, mine, theirs)
    out = []
    for difference in differences:
        mt = next((m for m in proven if re.match(rf"(OrphanProducts MT{m}( \||:)|Sums MT{m}: only in NNDC)",
                                                difference.key)
                   and ".distribution." not in difference.key), None)
        if mt is None:
            out.append(difference)
            continue
        replaced = Difference(difference.check, f"OrphanProducts MT{mt}: MF13 with no MF3, the tape's "
                                                f"sigma_g in kika, m times an MT{mt} sum in NNDC")
        if replaced not in out:
            out.append(replaced)
    return out


_MF4_FRAME = re.compile(r"Reactions MT(\d+) \| outputChannel\.products\[(\w+)#0\]\.distribution\.forms"
                        r"\['eval'\](\.angular)?\.productFrame: <Frame\.centerOfMass: 'centerOfMass'> != "
                        r"<Frame\.lab: 'lab'>")


def mf4FrameWithMf5(endf, differences):
    """*differences* with kika's CM against NNDC's lab as one entry per MT whose MF4 is LCT=2 beside an MF5."""
    from kika.endf.read_endf import read_endf

    matched = [(d, _MF4_FRAME.fullmatch(d.key)) for d in differences]
    if not any(m for _, m in matched):
        return differences
    tape = read_endf(str(endf), mf_numbers=[4, 5])
    mf4 = tape.mf[4].mt if 4 in tape.mf else {}
    mf5 = tape.mf[5].mt if 5 in tape.mf else {}
    out = []
    for difference, match in matched:
        mt = int(match.group(1)) if match else None
        if mt is None or mt not in mf4 or mt not in mf5 or int(mf4[mt]._lct) != 2:
            out.append(difference)
            continue
        replaced = Difference("field", f"Reactions MT{mt} | {match.group(2)}: MF4 LCT=2 with MF5 on "
                                       f"the tape, centre of mass in kika, lab in NNDC")
        if replaced not in out:
            out.append(replaced)
    return out


def _resonanceRows(form):
    rows = []
    for group in getattr(form, "spinGroups", None) or []:
        spins = group.spins if group.spins else [group.spin] * len(group.energies)
        for energy, widths, spin in zip(group.energies, group.widths, spins):
            rows.append((float(energy), abs(float(spin or 0)))
                        + tuple(sorted(float(w) for w in widths)))
    parameters = getattr(form, "resonanceParameters", None)
    for group in (parameters.spinGroups if parameters else []):
        for r in group.resonances:
            rows.append((float(r.energy), abs(float(r.spin)), float(group.L), r.totalWidth,
                         r.neutronWidth, r.captureWidth, r.fissionWidth))
    return sorted(rows)


def _nonzero(rows):
    """R-matrix rows without their zero widths: a channel of zero width adds nothing."""
    return sorted(row[:2] + tuple(w for w in row[2:] if w != 0) for row in rows)


def _zeros(rows):
    return sum(w == 0 for row in rows for w in row[2:])


def resonanceDifferences(mine, theirs):
    a, b = mine.resonances, theirs.resonances
    if a is None and b is None:
        return []
    if (a is None) != (b is None):
        return [Difference("res", f"resonances only in {'kika' if a is not None else 'NNDC'}")]
    out = []
    if len(a.resolved) != len(b.resolved):
        out.append(Difference("res", f"resolved regions {len(a.resolved)} != {len(b.resolved)}"))
    for k, (ra, rb) in enumerate(zip(a.resolved, b.resolved)):
        name = f"resolved[{k}]"
        if type(ra.formalism) is not type(rb.formalism):
            out.append(Difference("res", f"{name}: {type(ra.formalism).__name__} != "
                                         f"{type(rb.formalism).__name__}"))
            continue
        if (ra.domainMin, ra.domainMax) != (rb.domainMin, rb.domainMax):
            out.append(Difference("res", f"{name}: domain [{ra.domainMin}, {ra.domainMax}] != "
                                         f"[{rb.domainMin}, {rb.domainMax}]"))
        A, B = _resonanceRows(ra.formalism), _resonanceRows(rb.formalism)
        if not A and not B:
            out.append(Difference("res", f"{name}: no resonance rows on either side"))
        elif A != B and getattr(ra.formalism, "spinGroups", None) and _nonzero(A) == _nonzero(B):
            out.append(Difference("res", f"{name}: the same resonances, kika with more all-zero "
                                         f"widths" if _zeros(A) > _zeros(B) else
                                         f"{name}: the same resonances, NNDC with more all-zero widths"))
        elif A != B:
            out.append(Difference("res", f"{name}: resonances differ ({len(A)} != {len(B)} rows, "
                                         f"{sum(x != y for x, y in zip(A, B))} rows unequal)"))
    ua, ub = a.unresolved, b.unresolved
    if (ua is None) != (ub is None):
        out.append(Difference("res", f"unresolved only in {'kika' if ua is not None else 'NNDC'}"))
    elif ua is not None:
        out += _unresolvedDifferences(ua, ub, _labelsToMT(mine), _labelsToMT(theirs),
                                      (_neutronMass(mine), _neutronMass(theirs)))
    return out


def _channelRoles(resonanceReactions, channels, labels):
    """``{reaction MT: channel}`` for the channels whose widths are not all zero."""
    reactionOf = {r.label: labels.get(re.search(r"\[@label='([^']*)'\]", r.href).group(1), r.href)
                  for r in resonanceReactions}
    return {reactionOf.get(c.label, c.label): c for c in channels
            if c.constantWidth or (c.widths is not None and np.any(np.asarray(c.widths) != 0))}


def _neutronMass(suite):
    try:
        return suite.PoPs[suite.projectile].mass.convertedTo("amu").value
    except (KeyError, AttributeError):
        return None


def _sameAwri(mine, theirs, neutrons):
    """*theirs* is *mine*'s AWRI times the other neutron mass, at some count of digits."""
    if None in neutrons:
        return False
    other = mine / neutrons[0] * neutrons[1]
    return any(float(f"{other:.{digits}g}") == theirs for digits in range(9, 18))


def _isDecimalOf(mine, theirs):
    """*theirs* is *mine* rounded to some count of significant digits, value by value."""
    try:
        pairs = list(zip(np.atleast_1d(np.asarray(mine, float)), np.atleast_1d(np.asarray(theirs, float))))
    except (TypeError, ValueError):
        return False
    return bool(pairs) and np.size(mine) == np.size(theirs) and all(
        any(float(f"{x:.{digits}g}") == y for digits in range(7, 17)) for x, y in pairs)


def _unresolvedDifferences(ua, ub, labelsA, labelsB, neutrons=(None, None)):
    # resonanceReactions only name the channels' reactions; the channels are paired through them
    ignore = IGNORED_FIELDS + ("spinGroups", "resonanceReactions")
    out = []
    for d in modelDifferences(ua, ub, path="@", ignore=ignore):
        path = d.partition(": ")[0]
        if (re.fullmatch(r"@\.tabulatedWidths\.PoPs\.particles\['[^']+'\]\.mass\.value", path)
                and _sameAwri(_resolve(ua, path[1:]), _resolve(ub, path[1:]), neutrons)):
            out.append(Difference("res", f"unresolved.{_normalisedPath(path)}: one AWRI times "
                                         f"each code's neutron mass"))
        elif (re.fullmatch(r"@\.tabulatedWidths\.(scatteringRadius|radiusPolicy\.phaseRadius\.values)", path)
                and _isDecimalOf(_resolve(ua, path[1:]), _resolve(ub, path[1:]))):
            out.append(Difference("res", f"unresolved.{_normalisedPath(path)}: NNDC's is kika's "
                                         f"double written in decimal"))
        else:
            out.append(_sized("res", "unresolved.", d, ua, ub))
    ta, tb = ua.tabulatedWidths, ub.tabulatedWidths
    if ta is None or tb is None or len(ta.spinGroups) != len(tb.spinGroups):
        return out + [Difference("res", "unresolved: spin groups not paired")]
    for k, (ga, gb) in enumerate(zip(ta.spinGroups, tb.spinGroups)):
        name = f"unresolved.spinGroups[{k}]"
        out += [_sized("res", "unresolved.spinGroups[i].", d, ga, gb) for d in
                modelDifferences(ga, gb, path="@", ignore=IGNORED_FIELDS + ("channels",))]
        ca = _channelRoles(ta.resonanceReactions, ga.channels, labelsA)
        cb = _channelRoles(tb.resonanceReactions, gb.channels, labelsB)
        if set(ca) != set(cb):
            out.append(Difference("res", f"{name}: channels with widths for MT {sorted(ca, key=str)} "
                                         f"!= {sorted(cb, key=str)}"))
        for role in sorted(set(ca) & set(cb), key=str):
            out += [_sized("res", f"unresolved.spinGroups[i].channel[MT{role}].", d, ca[role], cb[role])
                    for d in modelDifferences(ca[role], cb[role], path="@",
                                              ignore=IGNORED_FIELDS + ("label",))]
    return out


def test_resonances_are_nndcs(tape, suites):
    _assertExplained(tape, resonanceDifferences(*suites))


def _normalisedPath(path):
    return re.sub(r"\[\d+\]", "[i]", re.sub(r"^@\.?", "", path))


def _normalised(message):
    path, _, rest = message.partition(": ")
    rest = re.sub(r"(?<![A-Za-z_\d.])[-+]?\d+(\.\d+)?([eE][-+]?\d+)?", "#", rest)
    return f"{_normalisedPath(path)}: {rest}"[:240]


def _resolve(root, path):
    node = root
    for attribute, index, key in re.findall(r"\.(\w+)|\[(\d+)\]|\['([^']*)'\]", path):
        node = (getattr(node, attribute) if attribute else
                node[int(index)] if index else node[key])
    return node


def _tabulated(node):
    if isinstance(node, XYs1d):
        return np.asarray(node.xs, float), np.asarray(node.ys, float)
    return None


#: How far FUDGE moves a repeated or final abscissa when it rewrites a table.
NUDGE = 1e-3


def _snapped(mine, theirs):
    """*theirs* with each value within NUDGE of one of *mine* replaced by it."""
    mine, theirs = np.asarray(mine, float), np.asarray(theirs, float)
    nearest = mine[np.abs(theirs[:, None] - mine[None, :]).argmin(axis=1)]
    return np.where(np.abs(nearest - theirs) <= NUDGE + 1e-12 * np.abs(theirs), nearest, theirs)


def _nudged(mine, theirs):
    """*theirs* is *mine* with steps moved by at most NUDGE eV, and maybe closed by a final zero."""
    (xa, ya), (xb, yb) = mine, theirs
    if np.array_equal(xa, xb):
        return False
    b = list(zip(_snapped(xa, xb), yb))
    a = list(zip(xa, ya))
    return b == a or (b[:-1] == a and b[-1] == (a[-1][0], 0.0))


def _asGndsHolds(table):
    """kika's table as its GNDS file states it, before the tape data puts back what GNDS cannot hold."""
    xs, ys = _collapseRepeatedPoints(np.asarray(table.xs, float), np.asarray(table.ys, float))
    if table.interpolation == Interpolation.flat:
        keep = np.append(xs[1:] != xs[:-1], True)
        return xs[keep], ys[keep]
    if xs.size > 2 and xs[0] == xs[1]:
        xs, ys = xs[1:], ys[1:]
    if xs.size > 2 and xs[-1] == xs[-2]:
        xs, ys = xs[:-1], ys[:-1]
    return xs, ys


def _restoredByTapeData(mine, theirs):
    if not (isinstance(mine, XYs1d) and isinstance(theirs, XYs1d)):
        return False
    held = _asGndsHolds(mine)
    return np.array_equal(held[0], theirs.xs) and np.array_equal(held[1], theirs.ys)


def _tapeDataExplains(where, path, mine, theirs):
    """The message for a table kika's tape data restored, where NNDC has FUDGE's rewrite of it."""
    if not (isinstance(mine, XYs1d) and isinstance(theirs, XYs1d)):
        return None
    table = _normalisedPath(path[:-3])
    if _restoredByTapeData(mine, theirs):
        return f"{where}{table}: a repeat or step edge GNDS cannot hold, put back by kika's tape data"
    pb = _tabulated(theirs)
    if _nudged(_tabulated(mine), pb) or _nudged(_asGndsHolds(mine), pb):
        return f"{where}{table}: NNDC moved a step or end point by at most {NUDGE} eV"
    return None


def _extendsPastNndc(mine, theirs):
    """The relative gap on NNDC's points when kika's table is NNDC's with more points after its end."""
    if not (isinstance(mine, XYs1d) and isinstance(theirs, XYs1d)):
        return None
    n = len(theirs.xs)
    if len(mine.xs) <= n or not np.array_equal(np.asarray(mine.xs[:n], float), theirs.xs):
        return None
    return _relative(np.asarray(mine.ys[:n], float), np.asarray(theirs.ys, float))


def _zeroOutsideNndc(mine, theirs):
    """The relative gap on NNDC's points when kika's table is NNDC's with zeros on either side."""
    if not (isinstance(mine, XYs1d) and isinstance(theirs, XYs1d)):
        return None
    xs, ys = np.asarray(mine.xs, float), np.asarray(mine.ys, float)
    n = len(theirs.xs)
    starts = np.flatnonzero(xs == theirs.xs[0])
    if len(xs) <= n or len(starts) != 1 or starts[0] + n > len(xs):
        return None
    i = int(starts[0])
    if not np.array_equal(xs[i:i + n], theirs.xs) or np.any(ys[:i]) or np.any(ys[i + n:]):
        return None
    return _relative(ys[i:i + n], np.asarray(theirs.ys, float))


def _lineMultiplicityBeyond(product, relative, edge):
    """kika's line multiplicity outside NNDC's domain *edge*, or None if it is not a tabulated line."""
    if type(_resolve(product, relative[:-len(".domainMin")])).__name__ != "DiscreteGamma":
        return None
    form = getattr(product.multiplicity, "form", None)
    if not isinstance(form, XYs1d):
        return None
    xs, ys = np.asarray(form.xs, float), np.asarray(form.ys, float)
    return ys[xs < edge] if relative.endswith("Min") else ys[xs > edge]


#: The width of the box FUDGE puts in place of an all-zero outgoing spectrum.
NUDGE_BOX = 2e-5


def _zeroAgainstBox(mine, theirs):
    if not (isinstance(mine, XYs1d) and isinstance(theirs, XYs1d)):
        return False
    return (not np.any(np.asarray(mine.ys, float)) and list(theirs.xs) == [0.0, NUDGE_BOX]
            and np.allclose(theirs.ys, [1.0 / NUDGE_BOX, 0.0], rtol=1e-12, atol=0))


def _regionsAreNudgedTable(regions, table):
    mine = [f for region in regions.function2ds for f in region.function1ds]
    theirs = list(table.function1ds)
    outerA = [f.outerDomainValue for f in mine]
    outerB = list(_snapped(outerA, [f.outerDomainValue for f in theirs]))
    if outerA != outerB:
        return False
    return all(not modelDifferences(f, g, ignore=IGNORED_FIELDS + ("outerDomainValue", "index"))
               for f, g in zip(mine, theirs))


#: ``(kika's, NNDC's)`` reaction label -> MT while :func:`fieldDifferences` runs.
_FIELD_LABELS = ({}, {})


#: ``[kika's reaction, NNDC's reaction, NNDC's suite]`` being compared by :func:`fieldDifferences`.
_FIELD_REACTIONS: list = [None, None, None]


def _productionDomain(path, x, y):
    """kika: the production's own table (MF10's sigma, else MF9's yield); NNDC: its reaction's, the projectile's or FUDGE's default."""
    mine, theirs, suite = _FIELD_REACTIONS
    end = "Min" if re.search(r"Min_?$", path) else "Max"
    table = mine.crossSection.get("eval")
    if isinstance(table, Reference):
        table = mine.outputChannel.products.products[0].multiplicity.form
    own = getattr(table, f"domain{end}", None)
    host = suite.reactionByENDF_MT(theirs.ENDF_MT) if theirs.ENDF_MT is not None else None
    stated = [getattr(host.crossSection.get("eval"), f"domain{end}", None)] if host else []
    domain = getattr(suite.styles.evaluatedFor("eval"), "projectileEnergyDomain", None)
    stated += [getattr(domain, end.lower(), None), {"Min": 1e-5, "Max": 2e7}[end]]
    return x == own and y in stated


def _hrefByMT(href, labels):
    return re.sub(r"(reaction|crossSectionSum|fissionComponent)\[@label='([^']*)'\]",
                  lambda m: f"{m.group(1)}[MT{labels.get(m.group(2), m.group(2))}]", href)


def _sized(check, where, message, a, b):
    """One ``modelDifferences`` message as a Difference, with its relative size where it has one."""
    path, _, rest = message.partition(": ")
    relative = path[1:]
    if check == "field" and relative.endswith(".productFrame"):
        form = path[:-len(".productFrame")]
        if all(type(_resolve(o, form[1:])).__name__.startswith("Unspecified") for o in (a, b)):
            return Difference(check, f"{where}{_normalisedPath(form)}: unspecified on both sides, "
                                     f"the frame {rest}")
    if (check == "field" and relative.endswith(".forms") and rest == "keys [] != ['eval']"
            and type(_resolve(b, relative).get("eval")).__name__.startswith("Unspecified")):
        return Difference(check, f"{where}{_normalisedPath(path)}: none in kika, unspecified in NNDC")
    if (check == "field" and relative.endswith("multiplicity.forms") and rest == "keys [] != ['eval']"
            and re.fullmatch(r"reactions/reaction\[MT18\]/outputChannel/products/product\[@label='n'\]/multiplicity",
                             _hrefByMT(getattr(_resolve(b, relative).get("eval"), "href", ""),
                                       _FIELD_LABELS[1]).rsplit("/reactionSuite/", 1)[-1])):
        return Difference(check, f"{where}{_normalisedPath(path)}: none in kika, a link to MT18's "
                                 f"nu-bar in NNDC")
    if check == "field" and relative.endswith(".href"):
        x, y = _resolve(a, relative), _resolve(b, relative)
        if _hrefByMT(x, _FIELD_LABELS[0]) == _hrefByMT(y, _FIELD_LABELS[1]):
            return Difference(check, f"{where}{_normalisedPath(path)}: the same reaction's, "
                                     f"labelled by each code its own way")
    if rest == "arrays differ":
        x, y = (np.asarray(_resolve(o, relative), float) for o in (a, b))
        if relative.endswith((".xs", ".ys")) and _zeroAgainstBox(_resolve(a, relative[:-3]),
                                                                _resolve(b, relative[:-3])):
            return Difference(check, f"{where}{_normalisedPath(path[:-3])}: all zero in kika, "
                                     f"a unit box on [0, {NUDGE_BOX:g}] eV in NNDC")
        table = _resolve(a, relative[:-3]) if relative.endswith(".ys") else None
        if (isinstance(table, XYs1d) and table.interpolation == Interpolation.flat
                and np.array_equal(x[:-1], y[:-1])):
            return Difference(check, f"{where}{_normalisedPath(path)}: only the last value of a "
                                     f"histogram, which no interval uses")
        if relative.endswith((".xs", ".ys")):
            tables = _resolve(a, relative[:-3]), _resolve(b, relative[:-3])
            explained = _tapeDataExplains(where, path, *tables)
            if explained is not None:
                return Difference(check, explained)
        return Difference(check, f"{where}{_normalised(message)}",
                          float(np.max(np.abs(x - y)) / (np.max(np.abs(y)) or 1.0)))
    if rest.startswith("shape") and relative.endswith((".xs", ".ys")):
        tables = _resolve(a, relative[:-3]), _resolve(b, relative[:-3])
        explained = _tapeDataExplains(where, path, *tables)
        if explained is not None:
            return Difference(check, explained)
        zeros = _zeroOutsideNndc(*tables)
        if zeros is not None and re.search(r"products\[photon#\d+\]\.@?\.?multiplicity", where + path):
            return Difference(check, f"{where}{_normalisedPath(path[:-3])}: a photon line on its "
                                     f"subsection's whole incident grid, 0 where the tape leaves it "
                                     f"out; NNDC only from its first to its last listing", zeros)
        longer = _extendsPastNndc(*tables)
        if longer is not None and "delayedNeutrons" in relative:
            return Difference(check, f"{where}{_normalisedPath(path[:-3])}: kika's family carries on "
                                     f"past NNDC's end, p_k held to the delayed nu-bar's", longer)
        pa, pb = (_tabulated(t) for t in tables)
        if pa is not None and pb is not None:
            grid = np.union1d(pa[0], pb[0])
            size = _relative(np.interp(grid, *pa), np.interp(grid, *pb))
            return Difference(check, f"{where}{_normalised(message)}", size)
    if re.search(r"distribution\.forms\['eval'\]\.energy\.domain(Min|Max)$", relative):
        x, y = _resolve(a, relative), _resolve(b, relative)
        ys = _lineMultiplicityBeyond(a, relative, y)
        if ys is not None and not np.any(ys) and (x < y if relative.endswith("Min") else x > y):
            return Difference(check, f"{where}{_normalisedPath(path)}: a photon line's domain is its "
                                     f"subsection's in kika, with multiplicity 0 beyond NNDC's")
    if relative.endswith("Q.domainMin"):
        x, y = _resolve(a, relative), _resolve(b, relative)
        if x == 1e-5 and y > x:
            return Difference(check, f"{where}{_normalisedPath(path)}: kika's 1e-05 below NNDC's")
    if rest == "Regions2d != XYs2d" and _regionsAreNudgedTable(_resolve(a, relative),
                                                               _resolve(b, relative)):
        return Difference(check, f"{where}{_normalisedPath(path)}: two regions in kika, one table "
                                 f"with a step moved by at most {NUDGE} eV in NNDC")
    if rest in ("XYs1d != Constant1d", "Constant1d != XYs1d"):
        x, y = _resolve(a, relative), _resolve(b, relative)
        table, constant = (x, y) if isinstance(x, XYs1d) else (y, x)
        if np.all(np.asarray(table.ys, float) == float(constant.constant)):
            return Difference(check, f"{where}{_normalisedPath(path)}: a constant XYs1d against "
                                     f"Constant1d, same value")
    if (check == "field" and where.startswith("Productions MT")
            and re.search(r"(multiplicity\.forms\['eval'\]\.domain(Min|Max)_|^\.Q\.domain(Min|Max))$",
                          relative)):
        x, y = _resolve(a, relative), _resolve(b, relative)
        if _productionDomain(relative, x, y):
            return Difference(check, f"{where}{_normalisedPath(path)}: the production's own domain in "
                                     f"kika, its reaction's or the projectile's in NNDC")
    numbers = re.fullmatch(r"(\S+) != (\S+)", rest)
    if numbers and all(re.fullmatch(r"[-+]?[\d.]+(e[-+]?\d+)?", v) for v in numbers.groups()):
        x, y = (float(v) for v in numbers.groups())
        return Difference(check, f"{where}{_normalised(message)}", abs(x - y) / (abs(y) or 1.0))
    return Difference(check, f"{where}{_normalised(message)}")


def _productOrder(product):
    """Photons of one channel in a code-independent order: by kind of line, then energy."""
    form = product.distribution.forms.get("eval") if product.distribution else None
    energy = getattr(form, "energy", None)
    return type(energy).__name__, float(getattr(energy, "value", 0.0) or 0.0)


_LINES = ("DiscreteGamma", "PrimaryGamma")


def _pairedProducts(mine, theirs):
    """Photon lines paired by energy, so a line one code drops does not shift the rest; others in order."""
    if len(mine) == len(theirs):
        return list(zip(mine, theirs))
    pairs = list(itertools.zip_longest([p for p in mine if _productOrder(p)[0] not in _LINES],
                                       [q for q in theirs if _productOrder(q)[0] not in _LINES]))
    byKey = collections.defaultdict(lambda: ([], []))
    for side, group in enumerate((mine, theirs)):
        for p in group:
            if _productOrder(p)[0] in _LINES:
                byKey[_productOrder(p)][side].append(p)
    for a, b in byKey.values():
        pairs += itertools.zip_longest(a, b)
    return sorted(pairs, key=lambda pair: _productOrder(pair[0] if pair[0] is not None else pair[1]))


def _oneSidedLine(name, side, product):
    form = product.distribution.forms.get("eval") if product.distribution else None
    if side != "kika" or type(getattr(form, "energy", None)).__name__ != "DiscreteGamma":
        return None
    ys = getattr(getattr(product.multiplicity, "form", None), "ys", None)
    if ys is not None and np.count_nonzero(np.asarray(ys, float)) == 1:
        return f"{name}: only in kika, a line the tape lists at one incident energy, which FUDGE drops"
    return None


def _channelDifferences(a, b, where):
    """*a* and *b*'s output channels, with the products matched by particle."""
    out = [_sized("field", where, d, a, b)
           for d in modelDifferences(a, b, path="@", ignore=IGNORED_FIELDS + ("products",))]
    pa = collections.defaultdict(list)
    pb = collections.defaultdict(list)
    for p in (a.products.products if a.products else []):
        pa[p.pid].append(p)
    for p in (b.products.products if b.products else []):
        pb[p.pid].append(p)
    for group in (*pa.values(), *pb.values()):
        group.sort(key=_productOrder)
    for pid in sorted(set(pa) | set(pb)):
        for k, (p, q) in enumerate(_pairedProducts(pa[pid], pb[pid])):
            name = f"{where}products[{pid}#{k}]"
            if p is None or q is None:
                extra = q if p is None else p
                form = extra.distribution.forms.get("eval") if extra.distribution else None
                side = "NNDC" if p is None else "kika"
                out.append(Difference("field", _oneSidedLine(name, side, extra)
                                      or f"{name}: only in {side}, distribution {type(form).__name__}"))
                continue
            out += [_sized("field", f"{name}.", d, p, q)
                    for d in modelDifferences(p, q, path="@",
                                              ignore=IGNORED_FIELDS + ("outputChannel",))]
            if (p.outputChannel is None) != (q.outputChannel is None):
                out.append(Difference("field", f"{name}.outputChannel: only in "
                                               f"{'kika' if q.outputChannel is None else 'NNDC'}"))
            elif p.outputChannel is not None:
                out += _channelDifferences(p.outputChannel, q.outputChannel,
                                           f"{name}.outputChannel.")
    return out


def _summandMTs(reaction, labels):
    summands = getattr(reaction, "summands", None)
    if summands is None:
        return None
    return sorted(labels.get(re.search(r"\[@label='([^']*)'\]", s.href).group(1), s.href)
                  for s in summands.summands)


def _labelsToMT(suite):
    return {r.label: r.ENDF_MT for rs in _byMT(suite).values() for r in rs}


def fieldDifferences(mine, theirs):
    """Every field of every reaction; ``id`` restates the label, summands are compared by MT."""
    out = []
    M, T = _byMT(mine), _byMT(theirs)
    labelsM, labelsT = _labelsToMT(mine), _labelsToMT(theirs)
    _FIELD_LABELS[0].clear(), _FIELD_LABELS[1].clear()
    _FIELD_LABELS[0].update(labelsM), _FIELD_LABELS[1].update(labelsT)
    for key in sorted(set(M) & set(T)):
        where = f"{key[0]} MT{key[1]} | "
        for mr, tr in _paired(key, M[key], T[key])[0]:
            _FIELD_REACTIONS[:] = [mr, tr, theirs]
            out += [_sized("field", where, d, mr, tr)
                    for d in modelDifferences(mr, tr, path="@", ignore=IGNORED_FIELDS
                                              + ("outputChannel", "id", "summands"))]
            sm, st = _summandMTs(mr, labelsM), _summandMTs(tr, labelsT)
            if sm != st:
                out.append(Difference("field", f"{where}summands: MT {sm} != {st}"))
            if (mr.outputChannel is None) != (tr.outputChannel is None):
                out.append(Difference("field", f"{where}outputChannel: only in "
                                               f"{'kika' if tr.outputChannel is None else 'NNDC'}"))
            elif mr.outputChannel is not None:
                out += _channelDifferences(mr.outputChannel, tr.outputChannel,
                                           f"{where}outputChannel.")
    return [_fissionOrphanQ(d, M, T) for d in out]


def _fissionOrphanQ(difference, M, T):
    """MT18's photon orphan: kika's has MF3's QI, NNDC's (made on read) MT18's Q, which kika's sum has too."""
    if not difference.key.startswith("OrphanProducts MT18 | outputChannel.Q.value"):
        return difference
    q = lambda r: getattr(r.outputChannel.Q, "value", None)  # noqa: E731
    sums = M.get(("Sums", 18)), T.get(("Sums", 18))
    orphans = M[("OrphanProducts", 18)], T[("OrphanProducts", 18)]
    if (all(sums) and len(orphans[1]) == 1 and q(orphans[1][0]) == q(sums[1][0]) == q(sums[0][0])
            and q(orphans[0][0]) != q(sums[0][0])):
        return Difference("field", "OrphanProducts MT18 | outputChannel.Q.value: MF3's QI in kika, "
                                   "MT18's Q in NNDC")
    return difference


def test_other_fields_are_nndcs(tape, paths, suites):
    _assertExplained(tape, mf4FrameWithMf5(paths[0], mf13WithoutMf3(paths[0], *suites,
                                                                     fieldDifferences(*suites))))


def _components(form):
    if isinstance(form, Mixed):
        return [c for component in form.components for c in _components(component)]
    return [form]


def _dense(matrices, grid):
    mids = 0.5 * (grid[:-1] + grid[1:])
    total = np.zeros((mids.size, mids.size))
    for c in matrices:
        rows = c.rowGrid
        columns = c.columnGrid if c.columnGrid is not None else rows
        i = np.searchsorted(rows, mids, side="right") - 1
        j = np.searchsorted(columns, mids, side="right") - 1
        oki = (i >= 0) & (i < c.matrix.shape[0])
        okj = (j >= 0) & (j < c.matrix.shape[1])
        block = np.zeros_like(total)
        block[np.ix_(oki, okj)] = c.matrix[np.ix_(i[oki], j[okj])]
        total += block
    return total


def _sectionKey(section):
    """(MAT1, MF, MT, slices) of row and column: kika labels reactions MT<n>, FUDGE by process."""
    from kika.endf.model_adapter.covariances import _otherMaterial

    def end(link):
        sl = getattr(link, "slices", None)
        L = tuple(x.domainValue for x in sl.slices) if sl is not None and sl.slices else ()
        return (_otherMaterial(link), link.ENDF_MF, link.ENDF_MT, L)

    row = end(section.rowData)
    return row, end(section.columnData) if section.columnData is not None else row


def _fifteenDigits(mine, theirs):
    """*theirs* is *mine* written with 15 significant digits."""
    if np.abs(mine - theirs).max() > 1e-14 * (np.abs(theirs).max() or 1.0):
        return False
    differ = mine != theirs
    return all(float(f"{x:.15g}") == y for x, y in zip(mine[differ], theirs[differ]))


def _formDifferences(name, a, b, targetsA, targetsB):
    out = []
    ca, cb = _components(a), _components(b)
    for relative in (True, False):
        ga = [c for c in ca if isinstance(c, CovarianceMatrix) and c.rowGrid is not None
              and c.isRelative == relative]
        gb = [c for c in cb if isinstance(c, CovarianceMatrix) and c.rowGrid is not None
              and c.isRelative == relative]
        if not ga and not gb:
            continue
        grids = [g for c in ga + gb for g in (c.rowGrid, c.columnGrid) if g is not None]
        grid = np.unique(np.concatenate([np.asarray(g, float) for g in grids]))
        da, db = _dense(ga, grid), _dense(gb, grid)
        if not np.array_equal(da, db) and _fifteenDigits(da, db):
            out.append(Difference("cov", f"{name}: {'relative' if relative else 'absolute'} "
                                         f"matrix, NNDC's is kika's to 15 digits"))
        elif not np.array_equal(da, db):
            scale = np.abs(db).max() or 1.0
            out.append(Difference("cov", f"{name}: {'relative' if relative else 'absolute'} "
                                         f"matrix", float(np.abs(da - db).max() / scale)))
    gridded = lambda c: isinstance(c, CovarianceMatrix) and c.rowGrid is not None  # noqa: E731
    for kind in (ShortRangeSelfScalingVariance, Sum):
        sa = [c for c in ca if isinstance(c, kind)]
        sb = [c for c in cb if isinstance(c, kind)]
        if len(sa) != len(sb):
            out.append(Difference("cov", f"{name}: {kind.__name__} {len(sa)} != {len(sb)}"))
            continue
        for x, y in zip(sa, sb):
            if kind is Sum:
                out += _sumDifferences(name, x, y, targetsA, targetsB)
                continue
            for d in modelDifferences(x, y, path=kind.__name__, ignore=("label",)):
                out.append(Difference("cov", f"{name}: {_normalised(d)}"))
    rest = [type(c).__name__ for c in ca + cb
            if not gridded(c) and not isinstance(c, (ShortRangeSelfScalingVariance, Sum))]
    if rest:
        out.append(Difference("cov", f"{name}: not compared, {sorted(set(rest))}"))
    return out


def _sumDifferences(name, a, b, targetsA, targetsB):
    """A ``sum`` by what it adds: the summed sections' (row, column) keys and coefficients."""
    def terms(form, targets):
        return sorted((str(targets.get(re.search(r"covarianceSection\[@label='([^']*)'\]",
                                                 s.href).group(1), s.href)), s.coefficient)
                      for s in form.summands)

    out = []
    if (a.domainMin, a.domainMax) != (b.domainMin, b.domainMax):
        out.append(Difference("cov", f"{name}: sum domain [{a.domainMin}, {a.domainMax}] != "
                                     f"[{b.domainMin}, {b.domainMax}]"))
    if terms(a, targetsA) != terms(b, targetsB):
        out.append(Difference("cov", f"{name}: sum terms {terms(a, targetsA)} != "
                                     f"{terms(b, targetsB)}"))
    return out


def _parameterDifferences(mine, theirs):
    out = []
    if len(mine) != len(theirs):
        return [Difference("cov", f"parameter covariances {len(mine)} != {len(theirs)}")]
    for k, (a, b) in enumerate(zip(mine, theirs)):
        fa, fb = a.form, b.form
        name = f"parameterCovariance[{k}]"
        ma, mb = getattr(fa, "matrix", None), getattr(fb, "matrix", None)
        if ma is None or mb is None:
            out.append(Difference("cov", f"{name}: not compared, {type(fa).__name__} "
                                         f"against {type(fb).__name__}"))
            continue
        ma, mb = np.asarray(ma, float), np.asarray(mb, float)
        if ma.shape != mb.shape:
            out.append(Difference("cov", f"{name}: shape {ma.shape} != {mb.shape}"))
        elif not np.array_equal(ma, mb):
            scale = np.abs(mb).max() or 1.0
            out.append(Difference("cov", f"{name}: matrix", float(np.abs(ma - mb).max() / scale)))
        if getattr(fa, "isRelative", None) != getattr(fb, "isRelative", None):
            out.append(Difference("cov", f"{name}: isRelative {fa.isRelative} != {fb.isRelative}"))
        na = sum(p.nParameters for p in getattr(fa, "parameters", []))
        nb = sum(p.nParameters for p in getattr(fb, "parameters", []))
        if na != nb:
            out.append(Difference("cov", f"{name}: {na} != {nb} parameters"))
    return out


def covarianceDifferences(mine, theirs):
    if mine is None and theirs is None:
        return []
    if (mine is None) != (theirs is None):
        return [Difference("cov", f"covariance file only in {'kika' if mine is not None else 'NNDC'}")]
    out = []
    M, T = collections.defaultdict(list), collections.defaultdict(list)
    for section in mine.covarianceSections:
        M[_sectionKey(section)].append(section)
    for section in theirs.covarianceSections:
        T[_sectionKey(section)].append(section)
    targetsA = {s.label: _sectionKey(s) for s in mine.covarianceSections}
    targetsB = {s.label: _sectionKey(s) for s in theirs.covarianceSections}
    for key in sorted(set(M) ^ set(T), key=str):
        out.append(Difference("cov", f"section {key}: only in {'kika' if key in M else 'NNDC'}"))
    for key in sorted(set(M) & set(T), key=str):
        if len(M[key]) != len(T[key]):
            out.append(Difference("cov", f"section {key}: {len(M[key])} != {len(T[key])} sections"))
            continue
        for a, b in zip(M[key], T[key]):
            out += _formDifferences(f"section {key}", a.form, b.form, targetsA, targetsB)
    out += _parameterDifferences(list(mine.parameterCovariances), list(theirs.parameterCovariances))
    return out


def test_covariances_are_nndcs(tape, paths, kikaGnds):
    theirs = paths[1] / f"{tape}.endf.gnds.xml"
    _assertExplained(tape, covarianceDifferences(_readGnds(kikaGnds, True)[1],
                                                 _readGnds(theirs, True)[1]))


def _reconstructed(path, covariances):
    """*covariances* for the tape: its MF33 lumped sums are reactions of the GNDS side too."""
    import kika
    from kika.processing.resonances.suite import reconstruct_suite

    result = reconstruct_suite(kika.read(str(path), covariances=covariances), workers=2)
    forms = result.forms_by_mt() if callable(result.forms_by_mt) else result.forms_by_mt
    return dict(forms)


def _flattened(form):
    if hasattr(form, "xs"):
        return np.asarray(form.xs, float), np.asarray(form.ys, float)
    return (np.concatenate([np.asarray(f.xs, float) for f in form.function1ds]),
            np.concatenate([np.asarray(f.ys, float) for f in form.function1ds]))


def reconstructionDifferences(fromTape, fromGnds):
    out = [Difference("recon", f"MT{mt}: only from the {'tape' if mt in fromTape else 'GNDS'}")
           for mt in sorted(set(fromTape) ^ set(fromGnds))]
    for mt in sorted(set(fromTape) & set(fromGnds)):
        out += _comparePointwise("recon", f"MT{mt}", _flattened(fromGnds[mt]), _flattened(fromTape[mt]))
    return out


def test_reconstruction_from_kikas_gnds_is_the_tapes(tape, endf, kikaGnds):
    from kika.processing.resonances.grid import ReconstructionConvergenceError
    from kika.processing.resonances.prepare import UnsupportedResonanceError

    try:
        fromTape = _reconstructed(endf, True)
    except (UnsupportedResonanceError, ReconstructionConvergenceError) as refusal:
        pytest.skip(f"the reconstruction refuses the tape itself: {refusal}")
    _assertExplained(tape, reconstructionDifferences(fromTape, _reconstructed(kikaGnds, False)))
