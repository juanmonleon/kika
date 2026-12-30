"""Process from a PENDF: its cross sections, and everything else from its evaluation.

A PENDF (NJOY's RECONR, BROADR, HEATR... or :meth:`kika.endf.EndfProcessing.write_pendf`)
holds cross sections and nothing on what comes out of a reaction. An ACE table, an OpenMC
file and G4NDL need the angles, energies and photons too, and the unresolved resonance
parameters, so NJOY's ACER reads the evaluation beside the PENDF, and so does this:

    run = process_pendf("Al27.pendf", "n-013_Al_027.endf")   # the temperatures of the PENDF
    run.write_ace("ace")

What is taken from where:

- a temperature the PENDF states: its cross sections, no point dropped;
- a temperature it does not state: broadened by kika from its 0 K cross sections, if it has them;
- 0 K, which the heating of the elastic and OpenMC's resonance scattering use: the PENDF's, or
  kika's reconstruction of the evaluation when the PENDF has none;
- sums: rebuilt from their parts, as everywhere in kika;
- probability tables and heating: computed by kika from the evaluation. The PENDF's own
  (MF2/MT152-153, MT301-450) are not read.
"""
from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

__all__ = ["process_pendf"]

#: How far apart two temperatures can be and still be the same one: a PENDF states seven figures.
_SAME_TEMPERATURE = 1.0e-5
#: Above the resonances the PENDF should give the evaluation's cross sections: a difference of their
#: integrals over this is reported (another evaluation, or a perturbed PENDF).
_DIFFERENT = 1.0e-2


class PendfInputError(ValueError):
    """The PENDF and the evaluation cannot be processed together (said in the message)."""


@dataclass
class _Material:
    """One temperature of a PENDF: ``{MT: form}`` as the tape states it."""
    za: int
    isomer: int
    awr: float
    temperature: float
    forms: dict


@dataclass
class PendfSource:
    """What a run takes from a PENDF, for its stages and its report."""
    path: Path
    zeroKelvin: bool
    #: ``{K: HeatedForms}`` of the temperatures taken from it.
    heated: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def _materials(path) -> list:
    """The materials of a tape, one per temperature."""
    from kika.endf.model_adapter import decodeMF3MT
    from kika.endf.read_endf import read_endf
    with open(path, encoding="ascii", errors="replace") as handle:
        lines = handle.read().splitlines()
    blocks, block = [], []
    for line in lines[1:]:
        mat = line[66:70].strip()
        if mat == "-1":
            break
        if mat in ("0", ""):
            if block:
                blocks.append(block)
            block = []
        else:
            block.append(line)
    if block:
        blocks.append(block)
    out = []
    with tempfile.TemporaryDirectory(prefix="kika-pendf-") as scratch:
        for i, block in enumerate(blocks):
            one = Path(scratch) / f"{i}.pendf"
            one.write_text("\n".join([lines[0], *block, f"{'':<66}{0:>4}{0:>2}{0:>3}{0:>5}",
                                      f"{'':<66}{-1:>4}{0:>2}{0:>3}{0:>5}"]) + "\n", newline="\n")
            tape = read_endf(str(one), mf_numbers=[1, 3])
            head = tape.mf[1].mt[451] if 1 in tape.mf else None
            if head is None or 3 not in tape.mf:
                raise PendfInputError(f"{Path(path).name}: material {i + 1} has no MF1/451 or no cross sections (MF3)")
            if int(head._lrp or 0) == 1:
                raise PendfInputError(f"{Path(path).name} is not a PENDF: its cross sections leave out the "
                                      f"resonances (LRP=1). It is processed on its own: kika.process(path)")
            out.append(_Material(int(round(head._za)), int(head._liso or 0), float(head._awr), float(head._temp or 0.0),
                                 {int(mt): decodeMF3MT(section)[0].crossSection["eval"]
                                  for mt, section in tape.mf[3].mt.items()}))
    if not out:
        raise PendfInputError(f"{Path(path).name} holds no material")
    if len({(m.za, m.isomer) for m in out}) > 1:
        raise PendfInputError(f"{Path(path).name} holds several nuclides; one PENDF per nuclide is processed")
    return out


def pendf_temperatures(path) -> list:
    """The temperatures of a PENDF in K, in increasing order, from its MF1/451 headers alone."""
    from kika._records import parse_number
    out, header = set(), 0
    with open(path, encoding="ascii", errors="replace") as handle:
        for line in handle:
            if line[70:75] == " 1451":
                header += 1
                if header == 4:
                    out.add(float(parse_number(line[0:11])))
            else:
                header = 0
    return sorted(out)


class Evaluations:
    """The evaluations a run of PENDFs may use, by nuclide, from their headers: a file, several, or folders of them."""

    def __init__(self, given):
        paths = [Path(p) for p in ([given] if isinstance(given, (str, Path)) else given)]
        self.given = paths
        # A single file is the evaluation of whatever is processed with it: a wrong one is said to be so.
        self.single = paths[0] if len(paths) == 1 and not paths[0].is_dir() else None
        self._byNuclide = None

    def _index(self) -> dict:
        if self._byNuclide is None:
            from kika._convert import _header, _isotope
            self._byNuclide = {}
            for path in [f for p in self.given for f in (sorted(p.iterdir()) if p.is_dir() else [p])]:
                if not path.is_file():
                    continue
                try:
                    header = _header(path)
                    if (header.get("format") not in ("endf", "gnds") or header.get("projectile") != "n"
                            or header.get("thermalLaw") or header.get("pendf")):
                        continue
                    nuclide = _isotope(header.get("nuclide"))
                except (OSError, ValueError):
                    continue
                if nuclide is not None:
                    self._byNuclide.setdefault(nuclide, []).append(path)
        return self._byNuclide

    def of(self, pendf) -> Path:
        """The evaluation of the nuclide of *pendf*; raises when there is none, or more than one."""
        from kika._convert import _header, _isotope
        nuclide = _header(pendf).get("nuclide")
        if self.single is not None:
            other = _header(self.single)
            if other.get("format") not in ("endf", "gnds") or other.get("thermalLaw") or other.get("projectile") != "n":
                raise PendfInputError(f"{self.single.name} is not an incident-neutron evaluation in ENDF-6 or GNDS")
            if _isotope(other.get("nuclide")) != _isotope(nuclide):
                raise PendfInputError(f"{Path(pendf).name} is of {nuclide} and {self.single.name} of {other['nuclide']}")
            return self.single
        found = self._index().get(_isotope(nuclide), [])
        if len(found) != 1:
            raise PendfInputError(f"no evaluation of {nuclide} among those given" if not found else
                                  f"several evaluations of {nuclide} among those given: "
                                  + ", ".join(f.name for f in found))
        return found[0]


def _linlin(form):
    from kika.hdf5.processing import LINEARISATION_TOLERANCE
    from kika.algebra import interval_laws, to_linlin
    from kika.nuclear_data.model import Regions1d
    whole = form if isinstance(form, Regions1d) else Regions1d(function1ds=[form])
    x, y, pairs = whole.toEndfRegions()
    return to_linlin(x, y, interval_laws(len(x), pairs), tol=LINEARISATION_TOLERANCE)


def _asPieces(form, opens=0.0):
    x, y = _linlin(form)
    i = _start_of(x, y, opens)
    return _pieces_of(x[i:], y[i:])


def _start_of(x, y, opens) -> int:
    """Where a table starts once its zeros below *opens* are left out: a PENDF of kika states a threshold
    reaction from 1e-5 eV, NJOY's from the threshold. The last zero before the reaction opens is kept."""
    i = 0
    while i + 2 < len(x) and y[i] == 0 == y[i + 1] and x[i + 1] <= opens:
        i += 1
    return i


def _opening(reaction, suite, awr) -> float:
    """The energy (eV) at which *reaction* opens: where the evaluation's table starts or its kinematic threshold."""
    from kika.hdf5.processing import _evaluated
    from kika.nuclear_data.model import Regions1d
    from kika.nuclear_data.model.endf_conversion import reactionQI
    form = _evaluated(reaction.crossSection)
    whole = form if isinstance(form, Regions1d) else Regions1d(function1ds=[form])
    q = reactionQI(reaction, suite) if reaction.outputChannel is not None else None
    # Seven figures, as a tape states it, can round the threshold up.
    return max(float(whole.toEndfRegions()[0][0]), -(q or 0.0) * (awr + 1) / awr) * (1 + 1e-6)


def _pieces_of(x, y):
    from kika.hdf5.processing import _pieces
    from kika.nuclear_data.model import crossSectionAxes
    pieces = _pieces(x, y)
    pieces.axes = crossSectionAxes()
    for part in getattr(pieces, "function1ds", ()):
        part.axes = crossSectionAxes()
    return pieces


#: MTs of a PENDF that are sums or derived by NJOY: the evaluation need not have them.
def _derived(mt) -> bool:
    return mt in (1, 3, 4, 16, 18, 27, 101, 103, 104, 105, 106, 107) or 201 <= mt < 600


def _match(suite, material, path) -> tuple:
    """``({key: MT} of the reactions the material must give, the sums' keys)``; refuses a PENDF of something else."""
    from kika.hdf5.processing import GAS_MTS
    from kika.processing.resonances.suite import _entries, _graph
    entries = {k: r for k, r in _entries(suite).items()
               if k.container not in ("orphanProducts", "productions", "incompleteReactions") and r.ENDF_MT is not None}
    graph, _ = _graph(entries, "eval")
    leaves = {k: r.ENDF_MT for k, r in entries.items() if k not in graph}
    missing = sorted(mt for mt in leaves.values() if mt not in material.forms and mt not in GAS_MTS
                     and not 251 <= mt <= 253)
    if missing:
        raise PendfInputError(f"{Path(path).name} has no cross section of MT{', MT'.join(map(str, missing))}, which the "
                              f"evaluation has: it was not made from this evaluation")
    stated = {r.ENDF_MT for r in entries.values()}
    extra = sorted(mt for mt in material.forms if mt not in stated and not _derived(mt))
    if extra:
        raise PendfInputError(f"{Path(path).name} has MT{', MT'.join(map(str, extra))}, which the evaluation does not: "
                              f"it was not made from this evaluation")
    return leaves, graph


def _differences(leaves, entries, material, above) -> list:
    """The reactions whose integral over the energies above the resonances is not the evaluation's.

    Both are read at the evaluation's own energies, so its interpolation laws do not count. The panels at a
    step or a threshold are left out: codes read those in different ways, and NJOY moves a step's faces apart."""
    from kika.nuclear_data.model import Regions1d
    from kika.hdf5.processing import _evaluated
    out = []
    for key, mt in leaves.items():
        if mt not in material.forms:
            continue
        form = _evaluated(entries[key].crossSection)
        x, y, _ = (form if isinstance(form, Regions1d) else Regions1d(function1ds=[form])).toEndfRegions()
        x, y = np.asarray(x, float), np.asarray(y, float)
        given = np.interp(x, *_linlin(material.forms[mt]))
        # A step is one energy twice or, as in many tapes, two a last figure apart; broadening rounds both.
        jump = (np.diff(x) <= 1.0e-4 * x[1:]) & (np.abs(np.diff(y)) > _DIFFERENT * np.maximum(y[1:], y[:-1]))
        step = np.append(jump, False) | np.insert(jump, 0, False)
        usable = (x >= above) & (y > 0) & ~step
        panel = usable[1:] & usable[:-1]
        a, b = (float(np.sum((0.5 * (v[1:] + v[:-1]) * np.diff(x))[panel])) for v in (y, given))
        if a > 0 and abs(b - a) > _DIFFERENT * a:
            out.append((mt, (b - a) / a))
    return out


def _read_evaluation(path, report):
    """``(suite, evaluation summary, context, its source, containers set aside, timings, format)``."""
    import kika
    from kika._read import sniff_format
    from kika.endf.model_adapter import decodeReactionSuite
    from kika.endf.process import _context_from_model, _gnds_evaluation, _set_aside_processed
    from kika.endf.read_endf import read_endf
    from kika.endf.reconstruction import context_from_endf
    from kika.endf.reconstruction_report import evaluation_summary
    timings, t0 = {}, time.perf_counter()
    report("read", None)
    fmt = sniff_format(path)
    if fmt == "gnds":
        suite = kika.read(str(path), format="gnds", covariances=False)
        timings["read"] = time.perf_counter() - t0
        report("read", 1.0)
        t0 = time.perf_counter()
        _set_aside_processed(suite)
        # As process_gnds sets them aside: they share another reaction's MT and have no 0 K form.
        aside = {name: getattr(suite, name) for name in ("orphanProducts", "productions", "incompleteReactions")}
        for name, container in aside.items():
            setattr(suite, name, type(container)())
        context, source = _context_from_model(suite)
        evaluation = _gnds_evaluation(suite, path)
    elif fmt == "endf":
        tape = read_endf(str(path), mf_numbers=[1, 2, 3])
        evaluation = evaluation_summary(tape, path)
        timings["read"] = time.perf_counter() - t0
        report("read", 1.0)
        t0 = time.perf_counter()
        suite, conversion = decodeReactionSuite(tape)
        suite.report, aside = conversion, {}
        context, source = context_from_endf(tape, suite)
    else:
        raise PendfInputError(f"{Path(path).name} is {fmt!r}; the evaluation of a PENDF is an ENDF-6 or a GNDS file")
    timings["decode"] = time.perf_counter() - t0
    return suite, evaluation, context, source, aside, timings, fmt


def _summed(forms, parts):
    """The sum of *parts* (keys of *forms*) on the energies of all of them, both faces of a step kept."""
    from kika.hdf5.processing import _flatten, _strictly
    tables = [_strictly(*_flatten(forms[k])) for k in parts]
    grid = np.unique(np.concatenate([x for x, _ in tables]))
    return _pieces_of(grid, np.sum([np.interp(grid, x, y, left=0.0, right=0.0) for x, y in tables], axis=0))


def _zero_kelvin(path, evaluationPath, read, material, options, report, workers):
    """The 0 K cross sections of the PENDF in the place of kika's reconstruction."""
    import copy
    from kika.endf.reconstruction import DEFAULT_MAX_POINTS, EndfReconstruction
    from kika.processing.resonances import ENGINE_VERSION, ReconstructionOptions, native_available, reconstruct_suite
    from kika.hdf5.processing import _evaluated
    from kika.processing.resonances.suite import _entries, _sum_leaves
    suite, evaluation, context, source, _, timings, _ = read
    t0 = time.perf_counter()
    report("reconstruct", None)
    pointwise = copy.deepcopy(suite)
    pointwise.resonances = None
    fields = getattr(pointwise.provenance, "headerFields", None)
    if fields and "lrp" in fields:
        fields["lrp"] = 0  # nothing to add to these cross sections, whatever the evaluation says of its own
    entries = _entries(pointwise)
    graph = _match(suite, material, path)[1]
    # What the PENDF leaves out and is no reaction of its own (MT251-253) stays the evaluation's.
    forms = {key: _asPieces(material.forms.get(r.ENDF_MT) or _evaluated(r.crossSection),
                            _opening(r, pointwise, material.awr))
             for key, r in entries.items() if r.ENDF_MT in material.forms or key not in graph}
    for key in graph:
        if key not in forms:  # RECONR drops MT3 and the sums it does not use
            forms[key] = _summed(forms, _sum_leaves(key, graph))
    for key, reaction in entries.items():
        forms[key].label = "eval"
        reaction.crossSection.forms.clear()
        reaction.crossSection["eval"] = forms[key]
    options = ReconstructionOptions(max_points=DEFAULT_MAX_POINTS) if options is None else options
    result = reconstruct_suite(pointwise, context, options=options, workers=workers,
                               progress=lambda f: report("reconstruct", f))
    timings["reconstruct"] = time.perf_counter() - t0
    return EndfReconstruction(Path(evaluationPath), suite, result, context, source, timings, ENGINE_VERSION,
                              evaluation=evaluation, native_kernel=native_available(), workers=workers,
                              pendf=str(path))


def reconstruction_from_pendf(path, evaluation, *, options=None, report=lambda *_: None, workers=None):
    """``(EndfReconstruction, PendfSource)`` holding the PENDF's 0 K cross sections; refuses one without them."""
    materials = _materials(path)
    read = _read_evaluation(evaluation, report)
    cold = next((m for m in materials if m.temperature == 0), None)
    if cold is None:
        raise PendfInputError(f"{Path(path).name} is at {_listed(materials)}, with no cross sections at 0 K")
    source = PendfSource(Path(path), True)
    _checked(read, materials, path, source)
    return _zero_kelvin(path, evaluation, read, cold, options, report, workers), source


def _listed(materials) -> str:
    return ", ".join(f"{m.temperature:g} K" for m in materials)


def _checked(read, materials, path, source):
    """The leaves of the evaluation's suite, once the PENDF is known to be of the same nuclide and reactions."""
    from kika.hdf5.processing import metastableIndex
    from kika.processing.resonances.suite import _entries
    suite, evaluation = read[0], read[1]
    za, isomer = evaluation.get("za"), metastableIndex(suite)
    first = materials[0]
    if za is not None and int(za) != first.za or bool(isomer) != bool(first.isomer):
        raise PendfInputError(f"{Path(path).name} is of ZA {first.za}{'m' if first.isomer else ''} and the evaluation of "
                              f"ZA {za}{'m' if isomer else ''}")
    entries = _entries(suite)
    leaves = None
    top = max([r["eh_eV"] for r in evaluation.get("resonance_ranges") or [] if r.get("lru") in (1, 2)], default=0.0)
    for material in materials:
        leaves, _ = _match(suite, material, path)
        rows = _differences(leaves, entries, material, top)
        if rows:
            worst = sorted(rows, key=lambda r: -abs(r[1]))
            source.notes.append(
                f"above the resonances, the integral of {len(rows)} of its cross sections at {material.temperature:g} K is "
                f"not the evaluation's: " + ", ".join(f"MT{mt} {100 * d:+.2g} %" for mt, d in worst[:8])
                + ("..." if len(rows) > 8 else "") + ". The PENDF is perturbed, or was made from another evaluation")
    return leaves


def process_pendf(path, evaluation, plan=None, progress=None):
    """Process a neutron PENDF with the evaluation it was made from.

    The cross sections are the PENDF's and the rest (angles, energies, photons, the
    unresolved resonance parameters) the evaluation's: nothing is reconstructed again,
    but for the 0 K cross sections of a PENDF that has none. The stages, the
    result and its ``write_ace``, ``write_hdf5`` and ``write_gnds`` are those of
    :func:`kika.endf.process_endf`.

    Parameters
    ----------
    path
        The PENDF, with one material per temperature.
    evaluation
        The ENDF-6 or GNDS file it was made from.
    plan
        As in :func:`~kika.endf.process_endf`. ``None``: the temperatures of the PENDF, or
        293.6 K when it only has 0 K. A temperature of the plan that the PENDF does not state is
        broadened from its 0 K cross sections, and refused when it has none. ``plan.thinning`` is
        not applied to a run with temperatures of the PENDF.
    progress
        As in :func:`~kika.endf.process_endf`.

    Returns
    -------
    EndfProcessing

    Raises
    ------
    ValueError
        If the PENDF is of another nuclide or lacks reactions of the evaluation, or
        does not have a temperature asked for nor 0 K.
    """
    from kika.endf.process import ProcessingPlan, _finish, _reconstruct_gnds, _require_products, _start
    from kika.endf.reconstruction import reconstruct_endf
    from kika.hdf5.processing import HeatedForms
    from kika.processing.resonances.suite import _entries
    path = Path(path)
    materials = _materials(path)
    cold = next((m for m in materials if m.temperature == 0), None)
    hot = {m.temperature: m for m in materials if m.temperature > 0}
    if plan is None:
        plan = ProcessingPlan(temperatures=tuple(hot)) if hot else ProcessingPlan()
    plan, report = _start(plan, progress)

    taken, temperatures = {}, []
    for T in plan.temperatures:
        match = next((t for t in hot if abs(t - T) <= _SAME_TEMPERATURE * T), None)
        if match is None and cold is None:
            raise PendfInputError(f"{path.name} is at {_listed(materials)}: it has neither {T:g} K nor the 0 K cross "
                                  f"sections to broaden to it")
        if match is not None:
            taken[match] = hot[match]
        temperatures.append(T if match is None else match)
    plan = replace(plan, temperatures=tuple(temperatures), **(dict(thinning=None) if taken else {}))

    source = PendfSource(path, cold is not None)
    read = _read_evaluation(evaluation, report)
    aside, fmt = read[4], read[6]
    leaves = _checked(read, [m for m in materials if m is cold or m.temperature in taken], path, source)
    if cold is not None:
        rec = _zero_kelvin(path, evaluation, read, cold, plan.reconstruction, report, plan.workers)
    elif fmt == "gnds":
        rec, _, aside = _reconstruct_gnds(evaluation, options=plan.reconstruction, report=report, workers=plan.workers)
    else:
        rec = reconstruct_endf(evaluation, options=plan.reconstruction, progress=report, workers=plan.workers)
    if fmt == "endf":
        _require_products(rec)
    entries = _entries(read[0])
    for T, material in taken.items():
        source.heated[T] = HeatedForms({
            key.label: _asPieces(material.forms[mt], _opening(entries[key], read[0], material.awr)) if mt in material.forms else rec.result.forms[key]
            for key, mt in leaves.items()})
    return _finish(rec, plan, report, fmt, dict(source_format=fmt) if fmt == "gnds" else None, aside, pendf=source)
