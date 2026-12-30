"""A G4NDL isotope as an ENDF-6 tape, for kika's processing to take it from there.

G4NDL's sections are ENDF files 3 to 6 and 12 to 15 with Geant4's own headers
(:mod:`kika.g4ndl.inelastic_records`), so every number goes to the record it came
from. The cross sections are pointwise at 0 K and complete, which MF1/451 says with
LRP=0: there are no resonance parameters to add. What Geant4 does not read, and ENDF needs, is not in
the files and is stated here:

- the scattering radius (AP = 0) and the resonances: no unresolved-resonance
  probability tables can be made;
- QM of a section that is not MF6: the Q of the series' ground-state level, or
  the masses' when LR names a breakup;
- U of the analytic spectra of MF5: 30 MeV below for fission, the reaction's -Q
  otherwise;
- the total multiplicity of MF12, which is redundant.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from kika.g4ndl.exceptions import G4NDLUnsupportedError
from kika.g4ndl.fission import (CHANCE_MT, INFO_DELAYED, INFO_ENERGY_RELEASE, INFO_NEUTRONS, INFO_NU_PROMPT,
                                INFO_NU_TOTAL)
from kika.g4ndl.inelastic_records import (AngularBody, ContinuumBody, DiscreteTwoBodyBody, EnergyAngleBody,
                                          LabAngleEnergyBody, NBodyBody, PhotonCascadeBody)

__all__ = ["process_g4ndl", "writeEndfTape"]

#: U of a fission spectrum whose tape is not known (ENDF/B writes -20 or -30 MeV).
FISSION_U = -3.0e7


def writeEndfTape(suite, path, *, mat: Optional[int] = None, report=None):
    """Write *suite*, read from a G4NDL library, as an ENDF-6 tape at 0 K.

    Parameters
    ----------
    suite
        What :func:`kika.read` gives for an isotope of a G4NDL library.
    path
        The tape.
    mat
        The ENDF material number; ENDF-6's table gives it by default.

    Returns
    -------
    ConversionReport
        What G4NDL does not hold and the tape therefore lacks or assumes.
    """
    from kika.endf.utils import format_endf_tend_record
    from kika.endf.writers.assemble import DEFAULT_TAPE_ID, _tapeIdRecord
    from kika.endf.writers.pointwise import joinSections, materialHead
    from kika.endf.writers.update_directory import rebuild_mf1_directory_lines
    from kika.g4ndl._linear import linearCrossSections, targetMassOf
    from kika.g4ndl.encode import targetKey
    from kika.nuclear_data.model import ConversionReport
    from kika.nuclear_data.model.endf_conversion import matFromRule, matFromTable

    report = report if report is not None else ConversionReport()
    key = targetKey(suite)
    if key.A is None:
        raise G4NDLUnsupportedError(f"{suite.target} is a natural element: its cross sections are those of several "
                                    f"isotopes and cannot be broadened as one nucleus")
    mat = mat or matFromTable(suite) or matFromRule(suite)
    if not mat:
        raise G4NDLUnsupportedError(f"no ENDF MAT for the target {suite.target!r}: pass mat=")
    tape = _Tape(mat, 1000 * key.Z + key.A, targetMassOf(suite), report)
    with linearCrossSections(suite, "recon", report):
        tape.elastic(suite)
        tape.inelastic(suite)
        tape.capture(suite)
        tape.fission(suite)
    tape.finish()
    emax = max(x[-1] for x, _ in tape.sigma.values())
    library = getattr(suite.provenance, "libraryName", None)
    sections = materialHead(mat, tape.za, tape.awr, temperature=0.0, emax=emax, fissile=18 in tape.sigma, lrp=0,
                            library=library, liso=key.M or 0, elow=min(x[0] for x, _ in tape.sigma.values()),
                            words=["Written by KIKA from the 0 K cross sections of G4NDL"])
    sections += list(tape.sections.values())
    lines = rebuild_mf1_directory_lines([line + "\n" for line in joinSections(sections, mat)], {s.key for s in sections})
    text = [_tapeIdRecord(DEFAULT_TAPE_ID), *(line.rstrip("\n") for line in lines), format_endf_tend_record()]
    path = Path(os.fspath(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(text) + "\n", newline="\n", encoding="ascii", errors="replace")
    report.lost("G4NDL holds no resonance parameters, so there are no probability tables for the unresolved range",
                unaffectedScopes=("cross-sections",))
    return report


def process_g4ndl(path, plan=None, progress=None):
    """Process an isotope of a G4NDL library; :func:`kika.g4ndl.process_g4ndl` documents it."""
    import tempfile

    import kika
    from kika.endf import process_endf

    path = Path(os.fspath(path))
    suite = kika.read(path.parent, format="g4ndl", target=path.name)
    folder = tempfile.TemporaryDirectory(prefix="kika-g4ndl-", ignore_cleanup_errors=True)
    tape = Path(folder.name) / f"{path.name}.endf"
    report = writeEndfTape(suite, tape)
    run = process_endf(tape, plan, progress)
    run.origin = dict(path=str(path), name=path.name, format="G4NDL", notes=[*report.losses, *report.approximations])
    run.originFolder = folder  # the outputs read the tape again: it goes with the run
    return run


class _Printed:
    """An ENDF section object that renders itself (MF12 to MF15)."""

    def __init__(self, mf, mt, section, mat):
        section._mat = mat
        self.mf, self.mt = mf, mt
        lines = str(section).rstrip("\n").split("\n")
        self._lines = lines[:-1] if lines[-1][72:75].strip() == "0" else lines

    @property
    def key(self):
        return self.mf, self.mt

    def closed(self) -> List[str]:
        from kika.endf.utils import format_endf_send_record
        return self._lines + [format_endf_send_record(int(self._lines[0][66:70]), self.mf)]


def _pairs(interpolation, n: int):
    pairs = [(int(b), int(c)) for b, c in zip(interpolation.nbt, interpolation.codes)] if interpolation else []
    return pairs or [(max(n, 1), 2)]


def _photonTotal(photons):
    """The sum ENDF puts before the partials: given on their energies, lin-lin."""
    from kika.endf.classes.mf12.base import PhotonTable
    from kika.endf.writers.pointwise import _summed
    from kika.g4ndl.photons import _tab1

    tables = {}
    for index, photon in enumerate(photons):
        table = _tab1(photon, steps=True)
        tables[index] = table.x, table.y, 0.0
    x, y = _summed(tables, set(tables))
    return PhotonTable(interp=[(len(x), 2)], x=x.tolist(), y=y.tolist())


class _Tape:
    def __init__(self, mat, za, awr, report):
        self.mat, self.za, self.awr, self.report = mat, za, float(awr), report
        self.sections: Dict[tuple, object] = {}
        self.sigma: Dict[int, tuple] = {}
        self.qi: Dict[int, float] = {}
        self.qm: Dict[int, float] = {}
        self.lr: Dict[int, int] = {}

    def _section(self, mf, mt):
        from kika.endf.writers.pointwise import SectionText
        section = SectionText(self.mat, mf, mt)
        self.sections[mf, mt] = section
        return section

    def _states(self, mt, x, y, qi=0.0, lr=0):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        # G4NDL may tabulate a threshold reaction from 1e-5 eV; ENDF does from the threshold, the last zero.
        opens = max(int(np.argmax(y != 0.0)) - 1, 0) if (qi or 0.0) < 0 else 0
        self.sigma[mt] = x[opens:], y[opens:]
        self.qi[mt], self.lr[mt] = float(qi or 0.0), int(lr or 0)

    # -------------------------------------------------------------- the four processes

    def elastic(self, suite):
        from kika.g4ndl.encode import encodeElastic
        cs, fs, _ = encodeElastic(suite)
        self._states(2, cs.energy, cs.sigma)
        self._mf4(2, fs.repFlag, fs.frameFlag2 if fs.frameFlag2 is not None else fs.frameFlag, fs.legendre, fs.tabulated)

    def inelastic(self, suite):
        from kika.g4ndl.encode import suiteProcesses
        from kika.g4ndl.inelastic_encode import encodeInelastic
        from kika.g4ndl.inelastic_records import CHANNEL_MT
        if "inelastic" not in suiteProcesses(suite):
            return
        _, files, _ = encodeInelastic(suite)
        for record in files.values() if isinstance(files, dict) else files:
            photons: Dict[int, dict] = {}
            for section in record.sections:
                mt = section.sfType if record.composite else CHANNEL_MT[record.channel]
                body, kind = section.body, section.dataType
                if kind == 3:
                    self._states(mt, body.points.x, body.points.y,
                                 body.QI if record.composite else record.Qvalue, body.LR)
                elif kind >= 12:
                    photons.setdefault(mt, {})[kind] = body
                else:
                    self._distribution(mt, kind, body)
            for mt, bodies in photons.items():
                self._photons(mt, bodies)

    def capture(self, suite):
        from kika.g4ndl.capture import CaptureMF6Record, encodeCapture
        reaction = suite.findReactionByENDF_MT(102)
        if reaction is None or "recon" not in reaction.crossSection:
            return
        cs, fs, _ = encodeCapture(suite)
        self._states(102, cs.energy, cs.sigma, reaction.outputChannel.Q.value if reaction.outputChannel.Q else 0.0)
        if isinstance(fs, CaptureMF6Record):
            self._mf6(102, fs.body)
        elif fs is not None:
            self._photons(102, {12: fs.mean, 14: fs.angular, 15: fs.energies})

    def fission(self, suite):
        from kika.g4ndl.fission_model import encodeFission
        reaction = suite.findReactionByENDF_MT(18)
        if reaction is None or "recon" not in reaction.crossSection:
            return
        cs, fs, chances, _, _ = encodeFission(suite)
        self._states(18, cs.energy, cs.sigma, reaction.outputChannel.Q.value if reaction.outputChannel.Q else 0.0)
        photons = {}
        for section in fs.sections if fs is not None else ():
            body, kind = section.body, section.dataType
            if section.infoType == INFO_NEUTRONS and kind >= 12:
                photons[kind] = body
            elif section.infoType == INFO_NEUTRONS:
                self._distribution(18, kind, body)
            elif section.infoType == INFO_NU_TOTAL:
                self._nu(452, body)
            elif section.infoType == INFO_NU_PROMPT:
                self._nu(456, body)
            elif section.infoType == INFO_DELAYED and kind == 5:
                self._mf5(455, body)
            elif section.infoType == INFO_DELAYED:
                self._nu(455, body)
            elif section.infoType == INFO_ENERGY_RELEASE:
                release = self._section(1, 458)
                release.cont(self.za, self.awr)
                release.listed(0.0, 0.0, 0, 0, 9, [v for term in body.values[1:10] for v in (term, 0.0)])
        if photons:
            self._photons(18, photons)
        for chance, record in chances.items():
            mt = CHANCE_MT[chance]
            self._states(mt, record.crossSection.energy, record.crossSection.sigma, record.crossSection.bookkeeping[0])
            if record.angular is not None:
                self._distribution(mt, 4, record.angular)
            if record.energy is not None:
                self._distribution(mt, 5, record.energy)

    # -------------------------------------------------------------- sections

    def _distribution(self, mt, kind, body):
        if isinstance(body, AngularBody):
            self._mf4(mt, body.repFlag, body.frameFlag, body.legendre, body.tabulated)
        elif isinstance(body, EnergyAngleBody):
            self._mf6(mt, body)
        elif kind == 5:
            self._mf5(mt, body)
        else:
            raise G4NDLUnsupportedError(f"MT{mt}: no ENDF file for a dataType={kind} section")

    def _nu(self, mt, body):
        section = self._section(1, mt)
        constant = body.table is None
        section.cont(self.za, self.awr, 0, 1 if constant else 2)
        if mt == 455:
            section.listed(0.0, 0.0, 0, 0, 0, body.decayConstants)
        if constant:
            values = getattr(body, "coefficients", None)
            section.listed(0.0, 0.0, 0, 0, 0, [body.value] if values is None else values)
        else:
            table = body.table
            section.tab1(table.x, table.y, _pairs(table.interpolation, len(table.x)))

    def _mf4(self, mt, repFlag, frame, legendre, tabulated):
        section = self._section(4, mt)
        section.cont(self.za, self.awr, 0, repFlag)
        most = max((len(r.coefficients) for r in legendre.records), default=0) if legendre is not None else 0
        section.cont(0.0, self.awr, 1 if repFlag == 0 else 0, frame, 0, most)
        if legendre is not None:
            section.tab2(_pairs(legendre.interpolation, len(legendre)), len(legendre))
            for r in legendre.records:
                section.listed(r.temperature, r.energy, r.tempdep, 0, 0, r.coefficients)
        if tabulated is not None:
            section.tab2(_pairs(tabulated.interpolation, len(tabulated)), len(tabulated))
            for r in tabulated.records:
                section.tab1(r.mu, r.probability, _pairs(r.interpolation, len(r.mu)), r.temperature, r.energy, r.tempdep)

    def _mf5(self, mt, body):
        section = self._section(5, mt)
        section.cont(self.za, self.awr, 0, 0, len(body.partials))
        for law in body.partials:
            u = 0.0
            if law.law != 1:
                u = FISSION_U if mt in (18, 19, 20, 21, 38, 455) else -self.qi.get(mt, 0.0)
                self.report.approximated(f"MF5/MT{mt}: U = {u:g} eV assumed for a spectrum of LF={law.law}; "
                                         f"G4NDL does not state it", unaffectedScopes=("cross-sections",))
            p = law.probability
            section.tab1(p.x, p.y, _pairs(p.interpolation, len(p.x)), u, 0.0, 0, law.law)
            if law.law == 1:
                section.tab2(_pairs(law.interpolation, len(law.spectra)), len(law.spectra))
                for energy, g in law.spectra:
                    section.tab1(g.x, g.y, _pairs(g.interpolation, len(g.x)), 0.0, energy)
            else:
                c1, c2 = law.scalars if law.law == 12 else (0.0, 0.0)
                for t in law.parameters:
                    section.tab1(t.x, t.y, _pairs(t.interpolation, len(t.x)), c1, c2)

    def _mf6(self, mt, body):
        section = self._section(6, mt)
        section.cont(self.za, self.awr, 0, body.frameFlag, len(body.products))
        for p in body.products:
            self.qm[mt] = p.groundStateQ
            y = p.yield_
            section.tab1(y.x, y.y, _pairs(y.interpolation, len(y.x)), p.massCode, p.mass, p.isomerFlag, p.distLaw)
            b = p.body
            if isinstance(b, ContinuumBody):
                section.tab2(_pairs(b.interpolation, len(b.energies)), len(b.energies), 0.0, 0.0, b.angularRep,
                             b.secondaryInterpolation)
                for e in b.energies:
                    section.listed(0.0, e.energy, e.nDiscrete, e.nAngularParameters - 1, e.rows.shape[0], e.rows.ravel())
            elif isinstance(b, DiscreteTwoBodyBody):
                section.tab2(_pairs(b.interpolation, len(b.energies)), len(b.energies))
                for e in b.energies:
                    section.listed(0.0, e.energy, e.representation, 0, e.nCoefficients, e.values)
            elif isinstance(b, NBodyBody):
                section.cont(b.totalMass, 0.0, 0, 0, 0, b.totalCount)
            elif isinstance(b, LabAngleEnergyBody):
                section.tab2(_pairs(b.interpolation, len(b.energies)), len(b.energies))
                for e in b.energies:
                    section.tab2(_pairs(e.interpolation, len(e.angles)), len(e.angles), 0.0, e.energy)
                    for a in e.angles:
                        t = a.spectrum
                        section.tab1(t.x, t.y, _pairs(t.interpolation, len(t.x)), 0.0, a.mu)
            elif b is not None:
                raise G4NDLUnsupportedError(f"MF6/MT{mt}: law {p.distLaw} is not written")

    def _photons(self, mt, bodies):
        from kika.g4ndl.photons import photonsToEndf
        mean = bodies.get(13, bodies.get(12))
        if mean is None:
            return
        printed, _ = photonsToEndf(mean, bodies.get(14), bodies.get(15), mt, self.za)
        if isinstance(mean, PhotonCascadeBody):
            self.qm[mt] = self.qi.get(mt, 0.0) + float(mean.baseEnergy)
        for mf, section in printed.items():
            if mf in (12, 13) and len(section.photons) > 1 and section.total is None:
                section.total = _photonTotal(section.photons)
            self.sections[mf, mt] = _Printed(mf, mt, section, self.mat)

    # -------------------------------------------------------------- MF3, once every Q is known

    def finish(self):
        from kika._constants import mf3SumComponents
        from kika.endf.writers.pointwise import _summed, fieldTable, seriesQM
        tables = {mt: (x, y, self.qi[mt]) for mt, (x, y) in self.sigma.items()}
        whole = set(tables)
        self.sigma[1] = _summed(tables, {mt for mt in whole if not set(mf3SumComponents(mt, whole))})
        self.qi[1], self.lr[1] = 0.0, 0
        for mt, (x, y) in self.sigma.items():
            qi, lr = self.qi[mt], self.lr[mt]
            qm = self.qm.get(mt)
            if qm is None:
                qm = self._breakupQ(mt, lr) if lr else None
            if qm is None:
                qm = seriesQM(mt, qi, self.qi)
            section = self._section(3, mt)
            section.cont(self.za, self.awr)
            x, y = fieldTable(x, y)
            self.sigma[mt] = x, y
            section.tab1(x, y, c1=qm, c2=qi, l2=lr)

    def _breakupQ(self, mt, lr) -> Optional[float]:
        """QM of a level whose residual breaks up: from kika's masses, which are the evaluation's to some keV."""
        from kika._constants import AMU_EV, ATOMIC_MASS, NEUTRON_MASS_AMU
        from kika.nuclear_data.model import zaFromPid
        from kika.nuclear_data.model.endf_conversion import LR_PRODUCTS

        first = {50: 1, 600: 1001, 650: 1002, 700: 1003, 750: 2003, 800: 2004}
        emitted = next((za for start, za in first.items() if start <= mt < (92 if start == 50 else start + 50)), None)
        if emitted is None or lr not in LR_PRODUCTS:
            return None
        parts = [emitted, *(zaFromPid(pid) for pid, n in LR_PRODUCTS[lr].items() for _ in range(n))]
        left = self.za + 1 - sum(parts)
        masses = [NEUTRON_MASS_AMU if za == 1 else ATOMIC_MASS.get(za) for za in [*parts, *([left] if left else [])]]
        target = ATOMIC_MASS.get(self.za)
        if target is None or None in masses:
            return None
        self.report.approximated(f"MF3/MT{mt}: QM of the breakup LR={lr} taken from the masses", routine=True)
        return (target + NEUTRON_MASS_AMU - sum(masses)) * AMU_EV
