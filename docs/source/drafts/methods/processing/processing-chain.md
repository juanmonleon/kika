# Processing an evaluation for transport

```{admonition} At a glance
:class: note
**Computes:** from one neutron evaluation, its cross-sections at 0 K and at each requested
temperature, its unresolved-resonance probability tables, its heating and damage
cross-sections, and the files a transport code reads (PENDF, OpenMC HDF5, ACE, GNDS with
heated styles).

**Applies to:** incident-neutron evaluations read from ENDF-6 (one material, MF 1-3 for
the stages, the whole tape for the outputs that need distributions) or from a GNDS
`reactionSuite`.

**Entry points:** {py:func}`kika.endf.process_endf`, {py:func}`kika.gnds.process_gnds`,
{py:func}`kika.endf.inspect_endf_processing`, {py:class}`kika.endf.ProcessingPlan`,
{py:class}`kika.endf.EndfProcessing`.

**Status:** experimental — since 0.5.0.
```

```{versionchanged} unreleased
The whole range of the evaluation is broadened by default; the heated tables and the
thinning have an absolute floor of $10^{-12}$ b; every delivered table is checked after the
thinning; the heated PENDF puts the first energies, the left face of a jump in a sum and the
broadened nodes on the 11-column field (`CHANGELOG.md`, *Unreleased*).
```

## Background

An evaluation is not what a transport code reads. It states resonance parameters where a
Monte Carlo code needs pointwise cross-sections, it states them at 0 K where the calculation needs the temperature of the material,
and it leaves self-shielding in the unresolved range, heating and the sampling tables of
secondary particles to the processing. NJOY (MacFarlane et al. 2017) does this as a chain
of modules, each reading the tape the previous one wrote: RECONR reconstructs the
resonances and linearises every MF 3 section into a PENDF (pointwise ENDF), BROADR
Doppler-broadens it, HEATR adds the heating (MT 301) and damage (MT 444)
cross-sections, PURR adds probability tables for the unresolved range (MF 2/MT 153),
GASPR the gas production, THERMR the thermal scattering, and ACER writes the ACE file.
OpenMC builds its HDF5 library by running that chain and converting the ACE files.

kika has its own implementation of the physics of RECONR, BROADR, PURR, HEATR and GASPR,
and writes the ACE (A Compact ENDF) neutron table itself, as ACER does. This page is about
how these are chained: in what order, on which data, what each stage passes to the next,
how the tolerance is shared between them, and which files come out. Each stage has its own
methods page; thermal scattering is processed separately
({doc}`thermal-scattering-tables`), and the route through NJOY itself is {doc}`njoy`.

## What it computes

Input: an evaluation and a plan (temperatures $T_1 < \dots < T_n$ in K, the top of the
broadening $E_\text{max}$, the thinning tolerance, the URR and heating switches).
Output: a result holding, for each temperature, one table per reaction, and, when
requested, the probability tables and the heating tables, from which the files are
written on demand.

At a temperature $T$, every reaction $r$ whose cross-section the evaluation states as a
partial (a leaf of its sum graph) is

$$
\sigma_r(E, T) =
\begin{cases}
\sigma^{\mathrm{D}}_r(E, T), & E \le E_\text{max},\\
\sigma_r(E, 0), & E > E_\text{max},
\end{cases}
$$ (eq-processing-chain-heated)

with $\sigma_r(E, 0)$ the 0 K reconstruction ({doc}`resonance-reconstruction`) and
$\sigma^\mathrm{D}_r$ its free-gas Doppler broadening ({doc}`doppler-broadening`). Every
sum (MT 1, 4, 103-107 and the others the evaluation states as sums) is rebuilt from its
leaves on the same grid,

$$
\sigma_s(E, T) = \sum_{r \in s} \sigma_r(E, T),
$$ (eq-processing-chain-sums)

so a sum is exact at every grid point of every temperature. The probability tables and
the heating are computed at the same temperatures, and the heating also at 0 K.

Every broadened table is stated to the relative tolerance $\varepsilon$ of the plan
(`thinning`, $10^{-3}$ by default, BROADR's `errthn`), tightened in the thermal range as
NJOY tightens it:

$$
\varepsilon(E) = \frac{\varepsilon}{f(E)}, \qquad
f(E) =
\begin{cases}
5, & E < 0.4999\ \text{eV},\\
1, & \text{otherwise},
\end{cases}
$$ (eq-processing-chain-thermal)

where $E$ is the left node of the interval being tested. The table delivered (the 0 K
source, broadened, then thinned) stays within $\varepsilon(E)$ as a whole when the
reconstruction runs at a relative tolerance no larger than $\varepsilon$ (both are $10^{-3}$
by default): the three stages share it instead of each spending all of it
({eq}`eq-processing-chain-budget`).

## Method

The stages run in this order; each records a {py:class}`~kika.endf.process.StageReport`
under its name (`read`, `decode`, `reconstruct`, `broaden`, `urr`, `heating`, `write`),
which the progress callback also receives, as `broaden:<T>` for each temperature.

**1. `read` and `decode`.** From ENDF-6, MF 1 to MF 3 are read into the canonical model;
from GNDS, the whole `reactionSuite`, with every processed style it carries
(`crossSectionReconstructed`, `heated`, …) and their forms set aside, so that every later
table is kika's own, with kika's tolerance and verification. The target's mass ratio and
spin come from the R-matrix elastic pair when there is one, otherwise from MF 2 (AWRI) or
MF 1 (AWR) of an ENDF-6 tape, and from PoPs for GNDS.

**2. `reconstruct`** (the work of RECONR). The resonance contribution is reconstructed and
every section linearised at 0 K, as {doc}`resonance-reconstruction` describes, with its
relative tolerance of $10^{-3}$. This stage raises on failure: without the 0 K
cross-sections nothing later has a source.

**3. `broaden`** (the work of BROADR): every temperature, in parallel processes.
Each leaf is broadened from 0 K to $T$ below $E_\text{max}$ ({doc}`doppler-broadening`),
its adaptive table built to $\varepsilon_\text{D}(E) = \varepsilon(E)/20$, and assembled by
{eq}`eq-processing-chain-heated`. Each leaf is tabulated alone, on the nodes its own curve
needs: tabulating several on one grid would evaluate and verify every one of them at every
node any of them asks for. Its absolute floor is $10^{-12}\ \text{b}/N$, with $N$ the number of
leaves broadened: where every partial of a sum is so small that the floor decides, their
errors add up in the sum, and so shared they stay within $10^{-12}$ b in any sum. The common
grid comes afterwards:

- **The grid.** The temperature has one grid: the union of the broadened grids at or below
  $E_\text{max}$ and of the 0 K grids above it. A step (a repeated energy) is moved up by
  about $10^{-12}$ relative for the union, so both of its sides survive, and is written
  back as a repeated energy. A step at the domain's last energy (a histogram that jumps at
  its last node, ENDF/B-VIII.1 Cd-110 MT 28 at 20 MeV) is already one representable energy
  wide at 0 K ({doc}`resonance-reconstruction`) and is not joined: a GNDS region cannot
  close the domain with a single point, so the GNDS file keeps the one-ULP rise inside its
  last region, and the 11-column PENDF field prints the energy twice. The write report
  lists these tables (`domain_end_steps`).
- **Thresholds.** Each reaction starts at the first energy the evaluation gives its
  cross-section, and that
  energy is a node of the temperature's grid. The leaves are set to zero below that
  point before the sums are built. The broadened values left below it are recorded
  (`below_threshold_b`): the operator gives a threshold reaction a small tail under its
  first energy, which the table does not carry. No sum that holds the reaction carries it
  either, so just below the threshold such a sum is lower than the heated one by that tail.
  Where the gap is larger than the tolerance, the run lists the sum
  (`sums_below_threshold`).
- **Thinning.** The grid is then thinned once for all reactions together (BROADR's
  `errthn`): a point is dropped only if every reaction, read lin-lin between the points
  kept, still reproduces its value at that point,

  $$
  \lvert \tilde y_r(E_j) - y_r(E_j) \rvert \le \varepsilon_\text{T}(E_i) \lvert y_r(E_j) \rvert + a_r,
  \qquad a_r = 10^{-12}\ \text{b} ,
  $$ (eq-processing-chain-thin)

  with $E_i$ the left end of the chord that skips $E_j$ and
  $\varepsilon_\text{T}(E) = \tfrac{9}{20}\,\varepsilon(E)$ (`thinning=None` keeps every
  point). The values at the points kept are not changed, the first point of every
  reaction is kept, and the sweep is greedy from the low end
  ({py:func}`kika.algebra.thin_common_grid`, with a relative tolerance per point). The
  floor $a_r$ keeps a reaction that is zero over a stretch from forcing every point of it,
  and is the same absolute part as the Doppler table's ({doc}`doppler-broadening`).
- **The check after thinning.** The table delivered is compared with the broadened one
  before thinning at every node of the latter, from the table's first energy to
  $E_\text{max}$, for every broadened reaction:

  $$
  \frac{\lvert \tilde y_r(E_j) - y_r(E_j) \rvert}{\varepsilon(E_j)\,\max(\lvert y_r(E_j)\rvert, 10^{-8}\ \text{b}) + a_r} \le 1 ,
  $$ (eq-processing-chain-check)

  with $\tilde y_r$ read lin-lin on the delivered table and $a_r$ the thinning's absolute
  floor, so a table within what {eq}`eq-processing-chain-thin` allows passes at any
  tolerance; a table off by more than that, where the absolute floor decides, fails. A
  ratio above 1 rejects the
  stage (category `doppler-verification-failed`, engine category `thinning-check`), so
  no temperature is delivered. The check runs on both thinned tables of the chain: the
  one of this stage (PENDF and GNDS) and the one
  {py:func}`kika.hdf5.processing.processSuite` thins on its own grid for the HDF5 and ACE
  files, which are then not written; there the reference is the broadened value clipped at zero, as
  those tables are. It measures the thinning only: an error of the 0 K source, of the
  kernel or below the absolute floor of the table is not seen here.
- **Nodes for the photons.** MCNP and OpenMC interpolate the total photon production
  $\sum_r \sigma_r(E)\,Y_r(E)$ linearly between the nodes of the grid, with $Y_r$ the photons
  that reaction $r$ emits. Where both factors change it is a parabola. The grid of the HDF5 and
  ACE files therefore gets, after the thinning and its check, the energies of the photon yields
  and the points that keep that total within $10^{-3}$
  ({py:func}`kika.algebra.add_products`). A reaction whose table starts above zero gets a
  node $10^{-12}$ below its first energy where the total notices the jump. The energies of
  MF 13 enter too, so a photon stated as a cross-section is exact on the grid. The
  cross-sections are read lin-lin at the new nodes, so they are the same functions.
  A photon yield whose table does not cover its reaction is zero beyond it in both files, and
  the report says so: both codes would otherwise hold its last value.
- **The budget.** The 0 K source carries at most half of $\varepsilon$ (the
  reconstruction tabulates at half its relative tolerance, {doc}`resonance-reconstruction`,
  and that tolerance is no larger than $\varepsilon$; the two are separate options, both
  $10^{-3}$ by default),
  the broadened table a twentieth and the thinning the remaining nine twentieths,

  $$
  \tfrac{1}{2}\,\varepsilon + \tfrac{1}{20}\,\varepsilon + \tfrac{9}{20}\,\varepsilon = \varepsilon ,
  $$ (eq-processing-chain-budget)

  so the heated table delivered is within the tolerance it states
  ({py:func}`kika.processing.tolerances.heatedShares`). Without thinning the broadening
  takes the whole half the source leaves.
- **$E_\text{max}$.** By default (`thnmax=None`) it is the last energy of the evaluation:
  every reaction is broadened over its whole range. A number in eV (`thnmax`) stops the
  broadening there, to measure what a ceiling costs; above it the 0 K values stand, and
  the stage names the reactions that keep them (`zero_kelvin_above_thnmax`). Anything
  other than a positive number or `None` is refused.

**4. `urr`** (the work of PURR). When the evaluation has an unresolved range, its
probability tables are computed at each temperature of the plan, with 20 bands, and at
each energy at least 16 ladders, more (up to 4096) until the estimated error of the table
is $5\cdot10^{-3}$ ({doc}`probability-tables`). They are computed from the unresolved
parameters, not from the broadened MF 3, so `broaden=False` with temperatures still gives
them.

**5. `heating`** (the work of HEATR, only when `heating=True`). MT 301 (heating, eV·b)
and MT 444 (damage energy production, eV·b) at 0 K and at every broadened temperature, for a
calculation that transports the photons ({doc}`heating`), and the displacement cross-sections
(NRT and, for the materials it is parametrised for, arc-dpa). They are on that temperature's
MT 1 grid with energies added until the heat and the damage are linear to $10^{-3}$; the displacements are on the
grid of MT 444
({py:attr}`kika.endf.EndfProcessing.displacements`). The method needs the secondary
distributions, which are tabulated
for this stage from the whole evaluation ({doc}`tabulation`); that makes it the slowest
stage, and the reason it is off by default.

**6. Outputs**, each written on request and each adding its own `write` stage:

- **PENDF** ({py:meth}`kika.endf.EndfProcessing.write_pendf`): one material per
  temperature, in increasing temperature, 0 K first, as NJOY BROADR leaves a tape. Each
  material repeats the MAT, states its temperature in MF 1/MT 451 (TEMP) with LRP = 2,
  keeps MF 2 and carries the MF 3 of its temperature; where the URR stage produced
  tables at that temperature it carries them in MF 2/MT 153, and when the heating stage
  ran, MF 3/MT 301 and MT 444.
- **OpenMC HDF5** ({py:meth}`kika.endf.EndfProcessing.write_hdf5`): every broadened
  temperature, with the URR tables, the tabulated distributions, KERMA (MT 301, 901),
  damage (MT 444) and gas production (MT 203-207, {doc}`gas-production`), as
  {py:func}`kika.hdf5.processing.processSuite` builds them ({doc}`../formats/hdf5`). The
  broadening and the URR tables of the run are reused, not recomputed.
- **ACE** ({py:meth}`kika.endf.EndfProcessing.write_ace`): one table per broadened
  temperature, from the same processed suite as the HDF5 (light charged particles
  included), named `<ZAID><suffix>` with ACER's conventions (`8016.02c` at 293.6 K), each
  with its line in an `xsdir` file ({doc}`../formats/ace`).
- **GNDS** ({py:meth}`kika.endf.EndfProcessing.write_gnds`): the evaluation (`eval`), the
  0 K reconstruction (`recon`) and one `heated` style per temperature (`heated_000`,
  `heated_001`, … in increasing temperature), as FUDGE's processing writes a processed
  evaluation.

Every output is written to a temporary file, read back and checked, and only then moved
over the destination; an existing file is never left half-written.

## Conventions and choices

- **Stages after the reconstruction never raise.** A stage the material does not admit is
  `rejected`, one that does not apply is `skipped`, each with a category and a sentence,
  and every earlier result is kept. A failed heating stage does not cost the user the
  broadened cross-sections.
- **The whole domain is broadened.** The MF 3 of an evaluation is at 0 K over its whole
  range, so a table that keeps 0 K values above some energy states a temperature it does
  not have there. NJOY BROADR, when its `thnmax` is left at its default (OpenMC's library
  generation does not set it), stops at the top of the resolved resonance range, or at the
  start of the unresolved one, or at the first threshold, never above 6.5 MeV, and keeps
  the 0 K values above. The cross-sections there are not always smooth on the scale of
  the Doppler width: above the resolved range, evaluations of light and intermediate
  nuclides often carry resonance structure as pointwise MF 3, and a threshold reaction that starts above it keeps the
  0 K kink at its first point. FUDGE heats the whole domain, as kika does. The cost is
  more points and a longer broadening stage, mostly in nuclides with resonances or many
  thresholds in the fast range. A file kika writes with the default therefore differs
  from an official OpenMC library above that library's $E_\text{max}$; within the
  tolerance stated, kika's is the broadened one.
- **Thinning as BROADR's `thinb`.** The criterion {eq}`eq-processing-chain-thin` is
  tested at every dropped point of every reaction, as `thinb` does when BROADR thins
  without broadening, so the thinned table reproduces the unthinned one to
  $\varepsilon_\text{T}$ by construction. When BROADR broadens, it thins in `broadn`,
  which tests only the midpoint of each interval.
- **A tolerance that does not add up.** NJOY's BROADR broadens and thins in one pass,
  accepting a removed point up to `errmax` $=10$ `errthn` unless its integral test
  rejects it, on top of RECONR's own tolerance, so a table it states to $10^{-3}$ can be
  off by more. kika shares $\varepsilon$ by
  {eq}`eq-processing-chain-budget`. The thinning gets the largest share because its share
  decides how many points are written; the Doppler table's share only costs time. A
  tighter source would buy few points for a much longer reconstruction. That the three
  shares add up to no more than $\varepsilon(E)$ is checked on a processed table (see
  *Validation*).
- **NJOY's thermal rule, in every adaptive step.** NJOY divides the tolerances of RECONR
  and BROADR by five below 0.4999 eV, judged at the upper node of each interval. kika
  judges at the lower node ({eq}`eq-processing-chain-thermal`), which is stricter on the
  interval that straddles 0.4999 eV, and applies the same factor in the reconstruction,
  the Doppler table and the thinning: a $1/v$ cross-section is convex, so a lin-lin table
  of it lies above it everywhere between its points, and without the factor every thermal
  absorption rate would be biased high by up to the full tolerance.
- **Each reaction starts at its threshold.** A zero on the union grid below a reaction's
  first energy would put its first point under the kinematic threshold, which ACER flags.
  BROADR also starts each reaction at its threshold, but writes zero at its first node
  above it unless the threshold is a node ({doc}`doppler-broadening`). The first energy is a node of the grid, and
  in a PENDF a zero next to a nonzero value is written at the nearest energy the
  11-column field prints between its two neighbours: a value off the field is rounded on
  writing, and a zero rounded across its neighbour would put a nonzero value below the
  threshold of the table read back. A zero with no such energy between its neighbours
  is left where it is. Where a sum jumps at a reaction's first energy from a nonzero
  value (a level opening above a continuum that starts lower), the field energy just
  below the first energy is added as a node: without it the jump is a ramp over the last
  interval, and rounding that interval's left node on writing moves the value read back.
  The broadened nodes themselves are moved to their field energy before the leaves are
  read onto the union grid (the nudged faces of a step excepted), so a PENDF holds the
  energies its values were taken at: off the field, a node where a table crosses zero
  steeply reloads beyond the absolute floor of $10^{-12}$ b.
- **Sums from their leaves, never broadened on their own.** Broadening a sum and its
  partials separately does not keep the sum rule at a finite tolerance;
  {eq}`eq-processing-chain-sums` keeps it exactly.
- **The tail below a threshold is declared, not delivered.** At a finite temperature a reaction
  happens slightly below its threshold, because the target's motion brings the missing energy.
  ENDF-6 starts a threshold reaction's table at the threshold (section 3.3.1) and asks a sum
  to be consistent with its partials (section 0.4.3.11); it has no separate rule for heated
  files. The outgoing distributions also start at the threshold, so a partial that started
  lower would give a transport code a reaction with no outgoing energy to sample, and a tail
  only in the sum would leave part of the total with no reaction behind it. The sums
  therefore stay the sums of the partials delivered, and the report states where that costs
  more than the tolerance. BROADR also sets each reaction to zero below its threshold and
  adds the sums up from those values. FUDGE heats each sum on its own and, by default, each
  reaction from below its threshold, so its tables carry the tail.
- **URR tables from the parameters, at the plan's temperatures.** PURR also reads only
  the unresolved parameters and the smooth cross-sections; the tables of different
  temperatures share their ladders, so they are correlated as PURR's are
  ({doc}`probability-tables`).
- **MT 301 and MT 444 are the same in the PENDF, the ACE and the HDF5.** The three take the heat of
  a fission to be the kinetic energy of its fragments, as the format manual defines it. The HDF5
  adds MT 901, with the photons deposited where they are born ({doc}`heating`).
- **MT 153 is written as PURR writes it without HEATR**: band values as factors on the
  smooth cross-sections (LSSF = 1) and a zero heating row.
- **A GNDS file's own processed styles are ignored.** kika reconstructs from the evaluated
  resonance parameters, so a GNDS and an ENDF-6 copy of the same evaluation go through the
  same arithmetic. A file with no resonance parameters keeps its evaluated pointwise
  cross-sections.
- **The GNDS output leaves out the URR tables and the covariances.** GNDS 2.0, the
  version kika writes and validates, has no element for probability tables; the `write`
  stage lists both under `omitted`.
- **The number of worker processes changes nothing in the result.** Called from a daemon
  process, which may not start children, the run uses one worker.

What NJOY does in its chain and this one does not: multigroup cross-sections and
covariances (GROUPR, ERRORR), gas production in the PENDF (GASPR: it is in the HDF5 and
the ACE table only, {doc}`gas-production`), thermal scattering in the PENDF (THERMR: thermal tables are built
separately, {doc}`thermal-scattering-tables`), and UNRESR's self-shielded cross-sections.

## Limits and failure modes

Raised by the reconstruction, before any later stage (`UnsupportedResonanceError`,
`ReconstructionConvergenceError`, with a category of `kika.processing.REJECTION_CATEGORIES`):
an evaluation whose MF 3 already holds the resonance contribution (LRP = 2), an MF 2 with
more than one isotope, resolved parameters in Adler-Adler or LRF = 5, 6, and a
reconstruction that does not converge within its budget. {py:func}`kika.endf.inspect_endf_processing`
predicts the first three from MF 1 and MF 2 alone, in seconds; a run can still be rejected
on its budgets or verification.

Rejected or skipped stages (category, then what it means):

- `broaden`: `doppler-unsupported-target` (bound target or mixture),
  `doppler-incomplete-coverage` (sums not fully described by their partials),
  `doppler-domain-not-covered` (the 0 K tables do not span the evaluated range),
  `doppler-budget-exhausted`, `doppler-verification-failed`, `doppler-unsupported`,
  `doppler-failed`.
- `urr`: `urr-absent` (no unresolved range; skipped), `urr-no-temperature` (none
  requested; skipped), `urr-unsupported`, `urr-failed`.
- `heating`: `heating-unsupported` (a fission without MF 1/MT 458), `heating-distribution` (a
  distribution of the evaluation that cannot be tabulated, such as one that is zero at every
  cosine), `heating-failed`; and
  skipped when the broadening was rejected, since heating needs every requested
  temperature.

Outputs raise {py:class}`~kika.endf.process.ProcessingOutputError` with a category:
`hdf5-needs-temperature` (nothing was broadened), `hdf5-failed`,
`pendf-temperature-not-processed` (a temperature asked for in the PENDF was not
broadened), `pendf-failed` (including a material that does not read back),
`pendf-needs-endf-source` (a PENDF from a GNDS evaluation: the MF 2 of a GNDS
evaluation cannot be written back to ENDF-6 without bookkeeping GNDS does not carry),
`gnds-failed`, `ace-needs-temperature`, `ace-temperature-not-processed`,
`ace-table-exists` (the `xsdir` already names the table and `replace` was not given),
`ace-failed` (including a table that does not read back word for word).

Not done: multigroup data, and incident particles other than the neutron.

## Validation

The tests below run on a Fe-56 micro-tape (MF 1-3, 320 Reich-Moore resonances up to
850 keV; `kika/endf/tests/data/micro_fe56_structural.endf`) at 293.6 K and 900 K unless
marked, in `kika/endf/tests/test_process_endf.py`:

- every stage is reported in order (`::test_every_stage_is_reported_in_order`), with one
  progress name per temperature (`::test_progress_names_each_temperature`);
- every broadened table is strictly increasing in energy and MT 1 equals MT 2 + MT 102 to
  $10^{-12}$ relative at every point (`::test_heated_tables_keep_the_reactions_and_the_sum_rule`);
- by default every reaction is broadened up to the last energy of the tape and no
  reaction keeps 0 K values (`::test_every_stage_is_reported_in_order`); a ceiling that
  is not a positive number is refused (`::test_a_ceiling_is_a_number_or_none`); with
  `thnmax` $=850$ keV the reactions left at 0 K above it are named
  (`::test_a_set_ceiling_names_the_reactions_left_at_zero_kelvin`), above it the values
  are the 0 K ones to $2\cdot10^{-3}$ relative, and below it the resonance peaks come
  down (`::test_broadening_stops_at_thnmax`);
- the thinned tables pass the check {eq}`eq-processing-chain-check`
  (`::test_the_thinned_tables_pass_the_check_against_the_broadened_ones`), a table moved
  by 1 % after thinning is refused (`::test_a_thinned_table_that_drifts_is_refused`), and
  the check on any delivered table accepts an exact one and refuses one compared with the
  form not clipped at zero (`::test_the_check_runs_on_any_delivered_table`), and at
  $\varepsilon=10^{-4}$ it accepts a table $1.2\cdot10^{-12}$ b off a $5\cdot10^{-9}$ b
  source, what the thinning allows there, and refuses one $5\cdot10^{-12}$ b off
  (`::test_the_check_allows_the_thinnings_absolute_floor_and_no_more`);
- a sum of 40 partials of about $10^{-9}$ b stays within the broadened table's relative share
  plus $10^{-12}$ b, and goes out of it with the floor given whole to each partial
  (`kika/hdf5/tests/test_dense_doppler_plan.py::test_a_sum_of_many_tiny_partials_stays_within_the_absolute_floor`);
- the broadened values below each threshold are recorded
  (`kika/endf/tests/test_pendf_from_gnds.py::test_a_radius_only_gnds_evaluation_writes_its_own_range`),
  a threshold where they take a sum out of its tolerance is listed and one where they do not
  is left out (`::test_a_sum_out_of_tolerance_below_a_threshold_is_listed`), and the gap
  listed for JENDL-5 Li-7 at 900 K is that of a direct quadrature of the free-gas integral
  to $10^{-3}$ (`::test_the_listed_tail_is_the_free_gas_integral_at_the_threshold`; skipped
  without the file);
- a zero next to a rise is moved onto the 11-column field between its neighbours
  (`::test_a_zero_next_to_a_rise_is_written_on_the_field`), and a sum that jumps from
  a nonzero value gets the left face of the jump on the field
  (`::test_a_level_opening_above_a_continuum_gets_its_left_face_on_the_field`), and the
  broadened nodes sit on the field except a step's two faces
  (`::test_broadened_nodes_sit_on_the_field_except_the_faces_of_a_step`);
- a Doppler rejection keeps the 0 K result (`::test_a_doppler_rejection_keeps_the_0K_result`);
  0 K only (`::test_zero_kelvin_only`); a non-positive temperature is refused
  (`::test_plan_rejects_non_positive_temperatures`); the inspection reads MF 1 and MF 2 only
  (`::test_inspection_reads_mf1_mf2_only`); every category has its sentence
  (`::test_every_category_has_a_sentence`);
- URR tables on a whole tape, Cf-252 of ENDF/B-VIII.1 (`::test_urr_tables_on_a_whole_tape`),
  and without broadening (`::test_urr_tables_without_broadening`);
- the PENDF has one material per temperature (`::test_pendf_has_one_material_per_temperature`),
  refuses a temperature that was not processed
  (`::test_pendf_refuses_an_unprocessed_temperature`) and carries MT 153 at each
  temperature (`::test_pendf_carries_mt153_at_each_temperature`);
- the HDF5 written from a run equals, record for record, the one the HDF5 writer produces
  from the tape alone (`::test_hdf5_equals_the_hdf5_writer_from_scratch`), and needs a
  broadened temperature (`::test_hdf5_needs_a_broadened_temperature`);
- the GNDS output has one `heated` style per temperature
  (`::test_gnds_has_a_heated_style_per_temperature`); a GNDS evaluation runs every stage
  (`::test_process_gnds_runs_every_stage`), writes its outputs
  (`::test_process_gnds_outputs`) and kika reprocesses its own GNDS
  (`::test_process_gnds_reprocesses_kikas_own_gnds`);
- the heating stage gives MT 301 and MT 444 on each MT 1 grid, with energies added
  (`::test_the_heating_stage_gives_mt301_and_mt444_on_each_mt1_grid`), the displacements
  on MT 444's grid (`::test_the_heating_stage_gives_the_displacements_on_mt444s_grid`), and
  the PENDF carries them in every material
  (`::test_the_pendf_carries_the_heating_in_every_material`);
- through both doors, Au-197 of ENDF/B-VIII.1 read as ENDF-6 and as GNDS gives, at
  293.6 K, MT 1, 2 and 102 within $10^{-3}$ relative at the 99.9th percentile of the
  points (`::test_gnds_and_endf_routes_agree_once_broadened`; it needs both files on disk
  and is skipped otherwise).

The ACE output, on the same micro-tape, in `kika/ace/model_adapter/tests/test_ace_output.py`:
one table per temperature named by ZAID and suffix
(`::test_one_table_per_temperature_named_by_zaid_and_suffix`), each named once in the
`xsdir` (`::test_the_xsdir_names_each_table_once`), a temperature that was not broadened
refused (`::test_a_temperature_not_broadened_is_refused`), and a table read into the
model and written again equal to the first, line for line, the date in the header aside
(`::test_the_door_writes_a_read_table_back_as_it_was`).

The thinning is checked on its own: every row is reproduced at every dropped point, the
points named mandatory stay and no value is changed, and a kink is kept
(`kika/algebra/tests/test_thin.py`).

The thermal factor {eq}`eq-processing-chain-thermal` is checked in each engine that
applies it, on a $1/v$ cross-section from $10^{-5}$ to 20 eV at a relative tolerance of
$10^{-3}$, in `kika/processing/tests/test_thermal_tolerance.py`:
the reconstruction's refinement
(`::test_the_reconstruction_refinement_is_five_times_tighter_below_0_4999_eV`), the
Doppler table at 293.6 K (`::test_the_doppler_table_is_five_times_tighter_below_0_4999_eV`)
and the thinning (`::test_the_thinning_is_five_times_tighter_below_0_4999_eV`). In each,
every interval whose left node lies below 0.4999 eV is within a fifth of the engine's
tolerance, and some interval above it is not, so the factor is what keeps the thermal
ones inside it. The shares {eq}`eq-processing-chain-budget` are checked on the Fe-56
micro-tape at 293.6 K, broadened up to 10 eV: MT 1, 2 and 102 processed at the default
$\varepsilon = 10^{-3}$ are within $\varepsilon(E)$ (plus the reference's own tolerance)
of the same tape processed with the reconstruction and the thinning at $10^{-4}$
(`kika/endf/tests/test_process_endf.py::test_a_heated_table_is_within_the_tolerance_it_states`,
marked `slow`). The comparisons of each stage with NJOY and FUDGE
are on the stage's page.

Those that need a whole tape or a library on disk (Cf-252 and Au-197 of ENDF/B-VIII.1)
are skipped without it.

## Diagnostics

`run.stages` is the list of {py:class}`~kika.endf.process.StageReport`, one per stage and
one per output written: `stage`, `status` (`done`, `skipped`, `rejected`), `seconds`,
`category` (set when skipped or rejected for a reason; `None` when simply not requested),
`summary` (one line) and `details`:

- `read`: `mat`, `za`, `library`, `temperature_K`;
- `decode`: `n_reactions`, `context_source` (where mass and spin came from) and, for
  GNDS, `source_reconstruction` when the file's own processed styles were set aside;
- `reconstruct`: `n_points`, `n_resonances`, `formalisms`, `resolved_range_eV`,
  `unresolved_range_eV`, `native_kernel`;
- `broaden`: `temperatures`, `thnmax_eV` (the last energy of the evaluation by default),
  `n_points` per temperature, `zero_kelvin_above_thnmax` (the reactions that keep 0 K
  values above a ceiling set by hand; empty by default), `thinning_check` (per
  temperature and MT, the worst ratio of {eq}`eq-processing-chain-check`; below 1 by
  construction at any tolerance; at the default $10^{-3}$ about 0.45 on large values, up
  to 0.5 on values near $10^{-8}$ b and up to 0.63 there below 0.4999 eV, where the
  absolute floor weighs as much as the relative part), `verification` (per temperature and MT, the worst ratio of the
  Doppler table's own check on its reserved probes; 1 is its tolerance), `short_steps`
  (per temperature and reaction, the step right faces put short of the $10^{-12}$ nudge
  because the next point is closer),
  `below_threshold_b` (per temperature and MT, the largest broadened value in b left
  below the table's first energy), `sums_below_threshold` (per temperature and
  MT of a sum, only those out of tolerance just below a threshold of their partials above
  the sum's own first energy: `thresholds`, how many, and for the one with the largest gap
  `missing_b`, the gap at the threshold in b, `share`, its part of the heated sum there,
  `partial`, the MT with most of it, and `energy_eV`), and on a rejection `engine_category` (the Doppler
  engine's own category) and `error`;
- `urr`: `temperatures`, `n_energies`, `bins`, `ladders`, `range_eV`;
- `heating`: `temperatures`, `mts`, `local`, `n_points`, `notes`, and the energy balance, the negative
  regions, the added energies and the threshold $E_d$ ({doc}`heating`);
- `write`: `format`, `path`, `temperatures`, and `omitted` (what the format could not
  carry) or `mt153` and `heating` for a PENDF; `files` (the tables written) for ACE;
  `notes` for ACE and HDF5: what the tables approximate, move or leave out, one line each.

**A `rejected` broadening** means the temperatures are missing from every output; its
`engine_category` says why. **`omitted`** on a `write` stage lists data the file does not
carry. `report_document()` gives the reconstruction report with a "Processing stages"
section, as text, HTML or a dictionary.

## Implementation

- `kika.endf.process`: the plan, the stages, the result and its outputs;
  `process_gnds` and the GNDS reading in the same module.
- `kika.endf.reconstruction`: the reconstruction stage and its report.
- `kika.processing.doppler`: the broadening; `kika.hdf5.processing`: the parallel
  broadening of every reaction, the default $E_\text{max}$, the URR tables of a suite and
  the processing for the HDF5 and the heating stage.
- `kika.processing.heated_tables`: each table cut for the broadening, thinned and checked after it.
- `kika.processing.tolerances`: the thermal rule, adapted from RECONR and BROADR (listed
  in the licence page), and the shares of the heated budget.
- `kika.algebra.thin`: the thinning, which follows BROADR's `thinb`, read in its source,
  without its code.
- `kika.processing.resonances.probability_tables`, `kika.processing.heating`: the URR and
  heating stages.
- `kika.endf.writers` and `kika.endf.model_adapter.pendf`: the PENDF materials;
  `kika.hdf5.writer`: the HDF5; `kika.ace.model_adapter` (the encoder),
  `kika.ace.writers` and `kika.ace.xsdir`: the ACE tables; `kika.gnds`: the GNDS.

## References

- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: RECONR, BROADR, HEATR, PURR, GASPR, THERMR, ACER.
- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: MF 1/MT 451 (TEMP, LRP), MF 2/MT 153, MF 3.
