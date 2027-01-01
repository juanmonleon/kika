# Processing an evaluation

## The short way

{py:func}`kika.process` processes any evaluation kika knows how to turn into transport
files, with nothing to choose. It reads the tape's header to tell what it is, takes that
kind's route and its tested settings, and verifies every stage:

```python
import kika

def main():
    run = kika.process("n-026_Fe_056.endf")       # 293.6 K unless temperatures=[...]
    run.write("out/", ["ace", "hdf5"])            # out/26056.02c + xsdir, out/Fe56.h5 + cross_sections.xml
    run.report_document().save("out/Fe56.html")   # did it go well, and what was done

if __name__ == "__main__":
    main()
```

| Evaluation | How kika tells | `write` formats |
|---|---|---|
| incident neutron (ENDF or GNDS) | MF 1/451 NSUB = 10, or a GNDS file | `ace`, `hdf5`, `pendf`, `gnds`, `dosimetry` |
| thermal scattering | NSUB = 12 | `ace` (`.t`, one per temperature), `hdf5` |
| photo-atomic | NSUB = 3; its relaxation and electron tapes are found beside it | `ace` (`.p`), `hdf5` |
| photonuclear | NSUB = 0 | `ace` (`.u`) |
| dosimetry (IRDFF-II and the like) | asked for: `kind="dosimetry"` | `ace` (`.y`) |

The options are few, and each is physical: `temperatures`, `heating` (neutron), `name`
and `neutron` (thermal: the OpenMC table name when the tape does not make it plain, and
the principal nuclide's neutron tape), `relaxation` and `electrons` (photo-atomic, when
they are elsewhere), `workers`. An option that does not apply to the evaluation is
refused, not ignored. A tape kika cannot route, or whose thermal table name it cannot
tell, is refused with what it found; kika does not guess.

The report opens with the answer to *did it go well?* and then says what was done: the
checks of every stage, the findings behind any note or warning, the files written and how
each was verified, and the choices kika made for you. Ask for it after writing, since each
file written is one of the stages it reports.

## From the command line

```
kika process n-026_Fe_056.endf --to ace hdf5 -o out/
kika process endfb81/neutrons/ --to ace -o lib/ --temperatures 293.6 600
kika process tsl-HinH2O.endf -o thermal/
```

Each evaluation (or every evaluation in a folder; anything else there is skipped) gets one
line saying how it went, and its report beside the files, `<name>.report.html`. The exit
status is 1 when any evaluation was incomplete. `python -m kika process ...` is the same.

## The staged API

{py:func}`kika.endf.process_endf` takes an ENDF-6 neutron tape through kika's own
processing chain (reconstruction, Doppler broadening, unresolved-resonance probability
tables, optionally heating) and returns a result from which a PENDF, an OpenMC HDF5 file,
ACE tables or a GNDS file with heated styles are written. {py:func}`kika.gnds.process_gnds` does the
same from a GNDS file. No NJOY is involved.

## Look before processing

{py:func}`kika.endf.inspect_endf_processing` reads MF 1 and MF 2 only and says, in
seconds, which stages apply and which the material is known to fail:

```python
from kika.endf import inspect_endf_processing

info = inspect_endf_processing("n-026_Fe_056.endf")
info["resolved"]          # {'formalisms': ['Reich-Moore'], 'resonances': 320, 'range_eV': [1e-05, 850000.0]}
info["stages"]["urr"]     # {'applicable': False, 'predicted_rejection': 'urr-absent', 'reason': ...}
```

The prediction covers the flags and formalisms kika refuses (LRP = 2, several isotopes in
MF 2, Adler-Adler); a run can still be rejected on its budgets or its verification.

## Process a tape

```python
from kika.endf import process_endf, ProcessingPlan

def main():
    run = process_endf("n-026_Fe_056.endf",
                       ProcessingPlan(temperatures=(293.6, 900.0)))
    for stage in run.stages:
        print(stage.stage, stage.status, stage.category, stage.summary)

    E, sigma = run.cross_sections(900.0)[102]   # eV, b: capture at 900 K
    E0, sigma0 = run.cross_sections()[102]       # the 0 K reconstruction

if __name__ == "__main__":
    main()
```

The broadening and the URR tables run in several processes (up to eight; set
`ProcessingPlan(workers=...)`). **On Windows and macOS, call `process_endf` from under an
`if __name__ == "__main__":` guard**, as above: those platforms start a worker by
importing the main script again, and without the guard the run stops with a
`RuntimeError` that names the missing guard.

What the plan controls:

- `temperatures`: kelvin, each > 0. 0 K is the reconstruction and is always there;
  `temperatures=()` stops after it.
- `thnmax`: the top of the broadening, in eV, to measure what a ceiling costs. Above it
  the 0 K values are used, and the broaden stage names the reactions that keep them.
  `None` (the default) broadens the whole range of the evaluation.
- `thinning`: the relative tolerance each temperature's cross-sections are stated to,
  $10^{-3}$ by default (five times tighter below 0.4999 eV, as in NJOY), shared between
  the 0 K source, the broadening and the thinning so that the result stays within it;
  `None` keeps every point of the union grid.
- `urr`, `urr_bins`: the probability tables (on by default, 20 bands; at least 16 ladders
  per energy and more, up to 4096, until the table's statistical error is
  $5\cdot10^{-3}$), computed at the same temperatures.
- `broaden=False`: no broadening; the temperatures then serve the URR tables only.
- `heating`: where KERMA (MT 301) and damage (MT 444) go. Not given, the ACE and HDF5
  files carry them, computed as they are written. `True` adds the heating stage: MT 301
  and MT 444 at every temperature, 0 K included, in the PENDF, and the displacement
  cross-sections; it tabulates the secondary distributions of the whole tape, and is the
  slow stage. `False` leaves them out everywhere: the ACE and HDF5 files are then much
  faster to write, an ACE table's heating numbers are 0 and a heating tally reads zero;
  the write stage's `omitted` says so.
- `displacement_energy`: the threshold displacement energy of the damage, in eV. Not given,
  the element's from Konobeyev et al. (2017); an element without one (oxygen, for instance)
  gets a damage energy that counts every recoil, and no NRT displacements.
- `reconstruction`: the {py:class}`~kika.processing.resonances.ReconstructionOptions` of the 0 K
  stage.

A stage after the reconstruction never raises: it is `rejected` with a `category` and a
sentence, and every earlier result is kept. Only the reconstruction raises
(`UnsupportedResonanceError`, `ReconstructionConvergenceError`), since nothing later has
a source without it. `progress=lambda stage, fraction: ...` receives `read`, `decode`,
`reconstruct`, `broaden:293.6`, … , `urr`, `heating` and `write`, with `None` when the
stage starts and then a fraction in (0, 1].

## What comes back

- `run.cross_sections(T)`: `{MT: (E, sigma)}`, float64, every reaction with an MT,
  sums included, each from its threshold. `T` omitted or 0 gives the reconstruction.
- `run.probability_tables`: `{T: tables}` when the URR stage ran, each with `energies`
  and the `cdf`, `total`, `elastic`, `fission`, `capture` and `heating` rows by band;
  `None` otherwise.
- `run.heating`: `{T: {301: (E, h), 444: (E, d)}}` in eV·b when the heating stage ran. A material
  with fission and no MF1/MT458 has no 301, in any file: the heat of its fission is not stated.
- `run.displacements`: `{T: {"nrt": (E, n), "arc-dpa": (E, n)}}`, the displacement
  cross-sections in b·displacements on MT 444's grid when the heating stage ran (arc-dpa
  only for Fe, Ni, Cu, Pd, Pt and W). No file format carries them.
- `run.temperatures`, `run.thnmax`, `run.stages`, `run.to_dict()` (plain types and
  arrays; the result is also picklable).

## Average over energy groups

```python
from kika.processing.groups import Weight

groups = run.group_averages("VITAMINJ175", Weight.slowing_down(), 293.6)
groups.cross_section(102).average          # b, one value per group
groups.nu().average                        # neutrons per fission, weighted by the fission rate (a fissionable target)
groups.spectrum(16, "n").average           # MT 16: one row per incident group, one column per outgoing band
groups.legendre(2, 5, frame="lab").average # elastic scattering, orders 0 to 5
```

- The structure is a name of `kika.energy_grids.grids` or a list of bounds in **eV**, increasing.
- The flux is a {py:class}`~kika.processing.groups.Weight`: `constant()`, `slowing_down()` ($1/E$), `maxwellian(T)`, `fission(theta)`,
  `watt(a, b)`, `fusion_peak(energy, width)`, several of them joined at given energies, or `table(energies, values)`. The averages are at infinite dilution.
- The temperature can be left out when the run has only one. 0 is the reconstruction.
- `run.heating` averages too, as MT 301 and MT 444, when the heating stage ran.

Another structure or flux costs its integrals only, since the run is not repeated. A group that the
data do not cover has `NaN` as its average, and `state` says why. Where a reaction is closed its cross section averages to 0, and its
neutrons per fission, spectra and Legendre coefficients to `NaN`. The first and last columns of a
spectrum are what falls below and above the bands. Every result is checked as it is made, and a failed check raises `ArithmeticError`.

## The covariance over energy groups

```python
paths = run.write_multigroup("multigroup/", "VITAMINJ175", Weight.slowing_down())
# multigroup/Fe56_293.6K_averages.csv and Fe56_293.6K.coverx for each temperature, and Fe56_covariance.html
run.write_multigroup("multigroup/", "VITAMINJ175", Weight.slowing_down(), formats=("covfil", "boxer"))
# multigroup/Fe56_293.6K.gendf (as NJOY's ERRORR) and multigroup/Fe56_293.6K.boxer (as its COVR)

groups = run.cross_section_covariance(293.6).groups("VITAMINJ175", Weight.slowing_down())
groups.relative_deviation(102)             # the same numbers as arrays, NaN where there is no covariance
groups.pair_state(2, 102)                  # per entry: GIVEN, PARTIAL (only a part is known) or NOT_GIVEN
```

The matrix file, in COVERX (the default), COVFIL or BOXER, has the relative covariance between every two reactions, that of the resonance parameters (MF 32) included,
and {py:func}`kika.cov.read_coverx`, `read_covfil` and `read_boxer` read it for {py:func}`kika.UQ.sandwich.sandwich_uncertainty_propagation`. The table has
the averages of every reaction. A matrix file cannot say that a covariance is unknown: where the evaluation gives none, or
gives it for only a part of a group, the file has a **zero**, which is not a small uncertainty. Open `Fe56_covariance.html` before you use a matrix:
it shows what each reaction has over the energy and which pairs of reactions are given, and starts with what is wrong, if anything is:
energies without a covariance, and matrices or groups that are not to be used. In that case kika also warns on the screen when it writes the files. Covariances of
angular distributions (MF 34) and of fission spectra (MF 35) are not in it. For a covariance with another material that the evaluation gives, pass the run
of that material: `run.write_multigroup(..., with_materials=[other_run])`. To use it in a propagation without files:

```python
one, other = run.nuclide_covariance(), other_run.nuclide_covariance()
edges, flux = sensitivity.grid_in("eV"), Weight.slowing_down()
given = [one.groups(edges, flux), other.groups(edges, flux), one.with_material(other).groups(edges, flux)]
sandwich_uncertainty_propagation(sensitivity, given)   # without the third, the two nuclides are independent
```

## Write the files

```python
run.write_pendf("fe56.pendf")      # one material per temperature, 0 K first
run.write_hdf5("Fe56.h5")          # OpenMC; index=True also updates cross_sections.xml
run.write_ace("ace/")              # one table per temperature: 26056.02c, 26056.09c
run.write_gnds("fe56.gnds.xml")    # eval, recon and one heated style per temperature
```

Each file is written to a temporary name, read back and checked, and only then moved into
place. Each call adds a `write` stage to `run.stages`; its `details["omitted"]` lists what
the format could not carry (the GNDS file has no URR tables and no covariances). The
HDF5 and the ACE tables need at least one broadened temperature.
`write_pendf(temperatures=[0, 900])` writes a subset; so does
`write_ace(directory, temperatures=[900])`. `write_ace` names each table by its ZAID and
the suffix of its temperature, adds its line to `directory/xsdir`, refuses a table the
`xsdir` already names unless `replace=True`, and takes `extension=".80c"` for a single
temperature.

## The report

```python
doc = run.report_document()
doc.save("fe56-report.html")  # the verdict first, then the checks stage by stage
```

The verdict is the worst outcome of what kika did: every stage and every file written. A
**failed** check is a result not to use, or a file not written. A **warning** is something
that can change a result and needs your judgement (a probability table that stopped short of
its statistical target, a value in the ACE file that is not physical). A
**note** is something of the evaluation that kika resolved in a fixed, documented way,
with no effect on the output. The numbers behind the checks are folded under *Details*.

What kika finds in the evaluation itself is apart, under *The evaluation*, and does not change the
verdict: totals that are not the sum of their parts, thresholds below the kinematic one, negative
heating, and the static data checks ({doc}`checking-evaluations`). The findings of the data checks
are listed by what kika does with them:

- *Corrected in the ACE and HDF5 files*: an angular or energy distribution that goes below zero (the
  tables are its positive part, normalised), one whose integral is not 1, and a total that is not
  the sum of its parts.
- *Left as the evaluation states it*: everything else. A result that uses those data inherits them.

In `to_dict()`, `summary["status"]` is the verdict, `summary["evaluation"]` that of the evaluation, and
each check's `about` says which of the two it belongs to, `"run"` or `"evaluation"`.

### The values in an ACE file

Every ACE table is read back and compared word for word before it replaces a file. That says that it was
written as meant. Its numbers are then examined on their own, and the check *Values in the ACE file* gives
the result: every value finite, energies that ascend, no negative cross section or yield, a total equal to
the sum of its reactions, no level excited below its threshold, a positive number of neutrons per fission, heating that
is not negative, and every table of cosines, outgoing energies and unresolved-range cross sections a
probability. {py:func}`kika.ace.physics.examine` asks the same of any neutron table, from NJOY or from kika:

```python
from kika.ace import read_ace
from kika.ace.physics import examine

for answer in examine(read_ace("26056.02c")):
    print(answer.id, answer.checked, [str(issue) for issue in answer.issues])
```

It compares the table with itself, not with the evaluation. An outgoing energy the reaction cannot give is
a finding of the data checks, and the table inherits it.

## From GNDS

```python
from kika.gnds import process_gnds

run = process_gnds("n-026_Fe_056.endf.gnds.xml", ProcessingPlan(temperatures=(293.6,)))
run.stage("decode").details.get("source_reconstruction")   # e.g. "recon in the file, ignored"
```

The stages, the result and the outputs are those of `process_endf`. A reconstruction or
heated style the file carries is set aside and kika reconstructs from the evaluated
resonance parameters, so that every table has kika's tolerance and verification.

## From a PENDF

A PENDF, from NJOY or from kika, holds cross sections and nothing on what a reaction emits. With the
evaluation it was made from, which gives the angles, energies, photons and unresolved parameters, it
goes to the same files:

```python
import kika

run = kika.process("Al27.pendf", evaluation="n-013_Al_027.endf")   # the temperatures of the PENDF
run.write("out/", ["ace", "hdf5"])
kika.convert("Al27_0K.pendf", "g4ndl/", format="g4ndl", evaluation="n-013_Al_027.endf")
```

- The cross sections at the temperatures of the PENDF are taken as they are, with every point.
- Another temperature is broadened from the 0 K of the PENDF, and refused when it has none.
- kika computes the probability tables and the heating. Those the PENDF may hold are not used.
- G4NDL needs a PENDF at 0 K.

`evaluation=` also takes a folder, and each PENDF gets the evaluation of its nuclide. The report warns when the
cross sections above the resonances are not those of the evaluation: the PENDF is perturbed, or
was made from another one.

## Dosimetry tables

A run writes a dosimetry table (`.NNy`) beside its continuous-energy one: every
cross-section it processed, the level sums the tape leaves out, KERMA, damage and gas
production, and the MF 9 and MF 10 production cross-sections, numbered
`MT + 1000 (10 + LFS)`.

```python
paths = run.write_dosimetry_ace("ace/")          # ace/26056.02y and its xsdir line
```

A tape with no resonance parameters (a dosimetry evaluation) is written as it is stated,
at its own temperature, without processing. One stated at a temperature, as IRDFF-II is at
293.6 K, can also be taken to a higher one, each table broadened on its own:

```python
from kika.endf import dosimetry_ace

dosimetry_ace("IRDFF-II/Nb093.endf", "ace/")                       # 293.6 K, as stated
dosimetry_ace("IRDFF-II/Nb093.endf", "ace/", temperature=600.0)
```

## Photo-atomic tables

An element's photo-atomic table (`.p`, the EPRDATA layout MCNP and OpenMC read), or OpenMC's
own photon file, needs its three atomic evaluations:

```python
from kika.endf import process_photoatomic

run = process_photoatomic("photoat-026_Fe_000.endf", "atom-026_Fe_000.endf", "e-026_Fe_000.endf")
run.write_ace("photon/")                          # photon/26000.00p and its xsdir line
run.write_hdf5("openmc/")                         # openmc/Fe.h5, named in cross_sections.xml
run.notes                                         # Compton profiles borrowed or unused, and the like
```

`write_ace` takes `extension=".25p"` for another suffix and `replace=True` to overwrite a
table the `xsdir` already names. `write_hdf5` leaves the electron evaluation out, since
OpenMC transports no electrons, and replaces an `Fe.h5` that is already in the folder.

## Photonuclear tables

A nuclide's photonuclear table (`.u`) is written from its evaluation of the `g`
sublibrary, which states its cross sections pointwise:

```python
from kika.endf import photonuclear_ace

photonuclear_ace("g-026_Fe_056.endf", "photonuclear/")   # photonuclear/26056.01u and its xsdir line
```

`extension=".24u"` gives another suffix and `replace=True` overwrites a table the `xsdir`
already names. What the table leaves out or approximates is the report of
`kika.ace.processing.photonuclear.photonuclearTable`.
