# Computing gas-production cross-sections

```{admonition} At a glance
:class: note
**Computes:** the production cross-sections of protons, deuterons, tritons, He-3 and
alphas (MT 203 to 207), in b, at each processed temperature, on the energy grid of that
temperature.

**Applies to:** an incident-neutron evaluation processed for Monte Carlo; written to the
OpenMC HDF5 file (redundant), to the ACE table and to the dosimetry ACE table. Not
written to the PENDF.

**Entry points:** {py:func}`kika.hdf5.processing.processSuite`, with
{py:func}`kika.hdf5.processing.gasMultiplicities` for the count of one reaction; through
{py:func}`kika.process` and {py:func}`kika.endf.process_endf`
({py:meth}`kika.endf.EndfProcessing.write_hdf5`, {py:meth}`kika.endf.EndfProcessing.write_ace`,
{py:meth}`kika.endf.EndfProcessing.write_dosimetry_ace`).

**Status:** experimental — not yet in a release (after 0.4.0).
```

## Background

ENDF-6 reserves MT 203 to 207 for the total production of a light particle: MT 203 for
protons, 204 for deuterons, 205 for tritons, 206 for He-3 and 207 for alphas (ENDF-6
Appendix B; Brown, 2023). Each is the number of those particles a collision produces, summed over every
reaction and weighted by its cross-section. It is a response, not a reaction: no particle
is transported through it, and a transport code uses it only to count, for instance the
helium and hydrogen made in the steel of a vessel or a first wall, or the tritium bred in
lithium.

An evaluation may state MT 203-207 in MF 3, and most do not. NJOY computes them from the
reactions, in its module GASPR, and writes them to the PENDF tape, from which ACER copies
them into the ACE table (MacFarlane et al., 2017). The official OpenMC libraries are made
from those ACE tables, so they carry GASPR's sums.

A reaction tells which particles it emits in two ways. Its products, with their
multiplicities, are stated in MF 4 or MF 6. Its MT also defines them: MT 22 is
(n,n$\alpha$), MT 103 is (n,p), and MT 600 to 649 are (n,p) to the levels of the residual
(ENDF-6 Appendix B). For an inelastic level (MT 51 to 91), the LR flag of its MF 3 says
what the residual level breaks up into, for instance LR = 33 for a triton (ENDF-6 §3).

## What it computes

For each light particle $g \in \{\mathrm{p}, \mathrm{d}, \mathrm{t}, {}^3\mathrm{He}, \alpha\}$
and each processed temperature,

$$
\sigma_g(E) = \sum_r y_{g,r}(E)\,\sigma_r(E)
$$ (eq-gas-production-sum)

where $r$ runs over the partial reactions of the evaluation, $\sigma_r(E)$ is the
cross-section of $r$ at that temperature (on the temperature's common grid), and
$y_{g,r}(E)$ is how many particles $g$ reaction $r$ produces per collision. The result is
written as MT 203 ($g = \mathrm{p}$), 204 (d), 205 (t), 206 (${}^3$He) and 207 ($\alpha$).
A particle that no reaction produces gives no MT.

## Method

1. **The reactions summed.** Every reaction of the processed evaluation and every fission
   chance. The redundant sums (MT 1, 3, 4, 27, 101, and MT 103-107 or MT 16 when their
   levels are given) are not partials and are left out, as is the evaluation's own MT
   203-207 (see *Conventions and choices*).

2. **What the products say.** Every product of the reaction (MF 4 or MF 6) is reduced to
   light particles and a bound nucleus, times its multiplicity. A nucleus that does not
   hold together is replaced by what it breaks up into, whether the reaction leaves it or
   MF 6 lists it: Be-8 is two alphas, Li-5 a proton and an alpha, He-5 a neutron and an
   alpha, B-9 a proton and two alphas. The table has the 51 nuclei up to magnesium whose
   ground state can emit a neutron, a proton, two of either or an alpha by the masses of
   AME2020 (Wang et al., 2021), and He-2. A two-body product that states no multiplicity
   counts as one.

3. **What the MT says, and the balance.** An MT defines the particles it emits:
   - MT 11, 16, 17, 22-25, 28-30, 32-37, 41, 42, 44, 45, 102-109, 111-117 and 152-200: the
     particles of their definition (ENDF-6 Appendix B); MT 102, radiative capture, emits
     none; MT 875 to 891 are (n,2n);
   - MT 4 and 51 to 91: one neutron; MT 600-649, 650-699, 700-749, 750-799 and 800-849:
     one proton, deuteron, triton, He-3 or alpha respectively;
   - to these, the particles the LR flag names, as in the LR table of ENDF-6 §3 (LR = 22:
     an alpha; 23: three alphas; 28: a proton; 29: two alphas; 32: a deuteron; 33: a
     triton; 34: a He-3; 35: a deuteron and two alphas; 36: a triton and two alphas; 24,
     25 and 30 add neutrons to an alpha or two).

   Of each particle $i$, with charge $z_i$ and $a_i$ nucleons, the larger of the two
   counts is taken, $n_i(E)$. What the target $(Z, A)$ and the neutron still hold is

   $$
   Z_\mathrm{R} = Z - Z_\mathrm{b} - \sum_i n_i z_i, \qquad
   A_\mathrm{R} = A + 1 - A_\mathrm{b} - \sum_i n_i a_i
   $$ (eq-gas-production-residual)

   where $Z_\mathrm{b}$ and $A_\mathrm{b}$ are the charge and nucleons of the bound nuclei
   listed. Between any two energies of the yields:
   - if nothing is left, the counts stand;
   - if exactly one nucleus is left (to $10^{-3}$), it is the residual: it counts if it is
     a proton, deuteron, triton, He-3 or alpha, and it is broken up if it is unbound;
   - if the products hold more than there is, the counts are those of the MT and its
     residual. A nucleus left in a level can be listed beside its own fragments (JEFF-4.0
     Be-9 MT 875-890), so it is first taken out, and only then compared again;
   - if what is left is not one nucleus, the counts stand and nothing is added for it.

   MT 5, fission and any other MT without a fixed list count their products alone, the
   unbound nuclei among them broken up. There is nothing to fall back on when such a list
   holds too much, so it counts as listed and the report says where.

4. **The sum.** Each count multiplies the reaction's cross-section at the temperature, on
   that temperature's common grid, and {eq}`eq-gas-production-sum` adds them. Each MT
   starts at the first grid point of the reactions that contribute to it.

   Where a multiplicity depends on the energy, the product of two lin-lin tables is a
   quadratic between their nodes. The grid then takes the nodes of the multiplicity, with
   the two sides of each step, and the points that keep every chord of the product within
   the Doppler table's share of the tolerance ($5\cdot10^{-5}$ of $10^{-3}$). The gas
   productions are thinned with the cross-sections, to the same tolerance, and checked
   after it, so a reader that interpolates MT 203-207 linearly finds the product. An
   evaluation whose multiplicities are all constant keeps the grid of its cross-sections.

## Conventions and choices

- **The larger of the products and the MT.** Neither is complete by itself. JENDL-5 lists
  only the neutron of (n,n$\alpha$), (n,np) or (n,nd) in 283 sections of 97 evaluations,
  and with LR = 1 only MF 6 says what a level breaks up into. Together they close: of
  the 125 121 sections with a named MT, MF 6 and LR other than 1 of ENDF/B-VIII.1,
  JEFF-4.0 and JENDL-5, all but one leave nothing or exactly one nucleus. GASPR and
  FRENDY count by the MT and read MF 6 only for MT 5.
- **Every unbound nucleus breaks up.** A residual that lives less than a femtosecond is
  gas like any emitted particle. GASPR and FRENDY do it for Be-8 left as the residual of a
  named MT. Doing it for all of them, and for those MF 6 lists, gives Li-6 of JENDL-5 its
  (n,2n) proton and alpha (0.94 b MeV of protons up to 20 MeV, where the MT and its
  products alone give 0.20) and Be-10 of JEFF-4.0 a third of its alphas over the whole
  range of the file.
- **Products left to an MF 6 that is not there.** A reaction with LR = 1 says its products
  are in MF 6. If the evaluation has no such section and the reaction is not a sum of
  others, what it emits is not known, and the evaluation is refused with a message. No
  evaluation of ENDF/B-VIII.1, JEFF-4.0 or JENDL-5 does this.
- **A mixture of final states is counted as listed.** 74 sections of JENDL-5 with LR = 1
  give the average yields of several final states (C-11 MT 610: one proton and 0.907
  alphas), and what they leave is no nucleus. The proportion of each final state is not
  stated. In all of them the yields can come from final states that leave no more gas.
- **The evaluation's own MT 203-207 is replaced by the sum.** It is a total over the
  reactions, not one of them: summed with them it would count each particle twice, and
  treated as a reaction it would add its particles to the heating. kika writes
  {eq}`eq-gas-production-sum` in its place, as GASPR does, because the sum is consistent
  with the reactions the table transports. Neither is the better one in every file.
  ENDF/B-VIII.1 Li-7 states, in its MT 207, the two alphas of each capture (Li-8 decays
  to Be-8, two alphas): 4.6 b at $10^{-5}$ eV, which no reaction of the file emits and
  the sum, kika's as NJOY's, leaves out. JENDL-5 F-19 states MT 203-207 only up to
  20 MeV, while its MT 5 goes on emitting protons up to 200 MeV (0.44 b at 190 MeV), which
  the sum keeps. The report says, for each replaced MT, how far the two are apart
  (*Diagnostics*).
- **The sum is taken after the broadening.** The partials are broadened first and the gas
  production is their weighted sum at each temperature, as GASPR runs after BROADR. No
  broadening is applied to the sum itself.
- **Not in the PENDF.** NJOY's GASPR writes MT 203-207 to the PENDF tape, in place of
  any the evaluation states. kika's PENDF carries the evaluation's sections reconstructed
  and broadened, with the heating ({doc}`processing-chain`): an MT 203-207 the
  evaluation states stays in it as stated, broadened like the others, and the sum goes
  to the HDF5 and ACE files, which are where a transport code reads it.
- **The exact product, not its values at the grid points.** GASPR multiplies on the
  grid the cross-sections already have. MF 6 often gives MT 5 its multiplicities at
  points the cross-section does not need, and the gas production is then wrong between them:
  by 3 % at 28 MeV for the alphas of Al-27, and by 88 % at 13.25 MeV for the
  deuterons of W-185 (ENDF/B-VIII.1).
- **A dosimetry tape keeps a stated MT 203-207.** A tape that carries a few reactions
  cannot be summed, so its dosimetry table has the gas production it states. The table of a
  complete evaluation has the sum, as the other outputs ({doc}`dosimetry-tables`).

## Limits and failure modes

A reaction whose particles cannot be counted contributes nothing, and an evaluation that
produces no light particle gives no MT 203-207. A product of a decay whose multiplicity
depends on energy, inside a product whose own does too, is refused (`ValueError`); no
evaluation has one.

- **The residual of an element is not known.** With a target given as an element (A = 0),
  or a product listed as one, there is no balance: the products and the MT count alone.

- **Particles from the decay of the residual are not counted.** A radioactive residual
  that later emits an alpha (Li-8, through Be-8) or a proton is not followed; only what
  the collision produces, and a residual that is itself light, count. GASPR does the
  same.
- **MT 5 without stated products counts nothing.** Its particles have no fixed list.
- **A stated MT 203-207 is not checked against its reactions as data.** The replacement
  measures the difference and reports it; whether the evaluation's total is right is for
  {doc}`../checks/data-checks`.

## Validation

- **The unbound nuclei**, `kika/processing/tests/test_gas_production.py`: every nucleus up to
  magnesium with at most 28 nucleons that AME2020 lets emit a neutron, a proton, two of
  either or an alpha is in the table, and each break-up conserves charge and nucleons and
  releases energy.
- **The count of one reaction**, the same file and `kika/hdf5/tests/test_gas_from_the_mt.py`: a level
  series emits its particle, an MT its definition, an LR level its break-up, a stated
  product as stated; a light residual counts (Li-7 levels with LR = 33, Li-7 MT 24 and 25,
  H-1 capture, H-2 and Be-9 (n,2n)), a heavy one does not, and the MTs beyond 117 emit
  their definition.
- **A stated MT 203-207 replaced**,
  `kika/hdf5/tests/test_gas_from_the_mt.py::test_a_stated_gas_production_is_replaced_by_the_sum`
  (with the tapes, `--deep`): on ENDF/B-VIII.1 Li-7 and JENDL-5 F-19 the evaluation's MT
  203-207 is no reaction of the output, the sum is written redundant, the report has one
  entry per replaced MT, and between 1 MeV and 20 MeV the sum differs from the stated
  total by less than $10^{-3}$ of its peak.
- **The report's check**,
  `kika/hdf5/tests/test_gas_from_the_mt.py::test_the_report_checks_a_replaced_gas_production`:
  no check without a stated MT 203-207, and passed, note or warning by the share of the
  stated peak.
- **Between the grid points**,
  `kika/hdf5/tests/test_gas_from_the_mt.py::test_a_varying_multiplicity_puts_its_nodes_on_the_grid`,
  on a multiplicity with a step. On whole evaluations, the gas production read lin-lin at three
  points of every interval against the sum of cross-section times multiplicity there, with the
  multiplicities counted by an independent reader (Al-27, Cr-52, W-185 and Pb-208 of
  ENDF/B-VIII.1, Be-10 of JEFF-4.0, Li-6, C-11 and Ca-40 of JENDL-5, 293.6 K, default
  tolerances): $7.8\cdot10^{-4}$ at most in the HDF5 and ACE tables and $1.3\cdot10^{-4}$ in the
  dosimetry table (measured 2026-12-22). The probes within ten Doppler widths below a
  threshold are left out: there the sum has the broadened tail that the reaction, written
  from its threshold, has not.
- **Against NJOY 2016.78 GASPR**, run as RECONR (tolerance 0.001), BROADR (293.6 K,
  0.001) and GASPR on ENDF/B-VIII.1 H-2, Li-6, Li-7, Be-9 and B-11, against kika's sum at
  293.6 K with its default tolerances: the largest relative difference over the NJOY
  points between 1 MeV and 20 MeV is $7.2\cdot10^{-4}$ (H-2 MT 205 at 1 MeV), and
  $4.4\cdot10^{-4}$ or less for every MT of the other four (measured 2026-10-23). The
  difference is the two codes' grids within their tolerances. ENDF/B-VIII.1 B-10 is not
  compared: NJOY's RECONR stops on it ("ill-behaved threshold").
- **Against NJOY's ACE tables** of 29 ENDF/B-VIII.1 evaluations (N-14, Fe-54, 57, 58,
  Cr-50 to 54, Mn-55, Ni-58 to 64, Ga-69, 71, Pu-238 to 242 among them): MT 203-207
  within $6\cdot10^{-7}$ relative between 2 MeV and 20 MeV (measured 2026-10-15). N-14
  states its MT 600-849 in MF 3 alone, so its MT 203, 204, 205 and 207 come from the MT
  definitions of step 3.

## Diagnostics

The report of the processed evaluation (`suite.report.warnings`) names, with the energies,
the MTs whose products hold more charge or nucleons than there are, and the MT 5 whose light
particles alone do; and it names those that leave a mixture of final states. Of the 1272 lists
of MT 5 of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5, four hold too much: B-10 (30 to 48 MeV) and
B-11 (21.5 to 31.5 MeV) of JEFF-4.0, whose alpha production is not to be trusted there, and
W-185 and Pt-190 of ENDF/B-VIII.1, where MT 5 is below $10^{-9}$ b (measured 2026-12-22).

The processing report of {py:func}`kika.process` (and of
{py:meth}`kika.endf.EndfProcessing.report_document`) has a check, *Gas production as the
evaluation states it*, under the files written, when the evaluation states MT 203-207 and
an HDF5 or ACE table was written. For each MT the evaluation states, it gives the largest
difference between the evaluation's total and the sum that replaces it, where it is, and
its share of the stated peak (a point where an energy is given twice, a step, is not
compared):

- **passed**: every share is $10^{-3}$ or less, the tolerance of the processing;
- **note**: the largest is between $10^{-3}$ and $10^{-2}$, the evaluation's rounding;
- **warning**: one is above $10^{-2}$. The evaluation's total holds particles its
  reactions do not emit, or misses some they do. Read where: below the thresholds of
  every reaction it is particles the file states only in the total (ENDF/B-VIII.1 Li-7's
  capture alphas, 4.6 b at $10^{-5}$ eV); above the range of the total, reactions the total
  does not cover (JENDL-5 F-19 above 20 MeV); in between, the total and its partials
  interpolated by different laws (Li-7's MT 204 against its MT 104, 1 mb near 9.4 MeV).
  The files carry the sum, as NJOY's do, and a gas-production tally made with them
  differs from the evaluation's total there.

An evaluation that does not state MT 203-207 has no such check. The same comparison is in
the {py:class}`kika.nuclear_data.model.conversion.ConversionReport` of
{py:func}`kika.hdf5.processing.processSuite` (`suite.report.warnings`, one entry per MT),
and as numbers in `suite.gasReplaced`.

## Implementation

- `kika.processing.gas_production`: `EMITTED_BY_MT` and `GAS_SERIES`, the particles of each
  MT; `UNBOUND`, the nuclei that break up; `gasMultiplicities`, the count of one reaction
  (also {py:func}`kika.hdf5.processing.gasMultiplicities`), and `gasState`, the same with
  how its balance closed.
- `kika.hdf5.processing`: `_withGasNodes`, the points a multiplicity adds to the grid
  ({py:func}`kika.algebra.multiply`); `_gas`, the sum at each temperature; `_replacedGas`, the
  comparison with a stated MT 203-207 (`suite.gasReplaced` and the report entry).
- `kika.endf.processing_report`: the *Gas production as the evaluation states it* check,
  from the comparison the HDF5 and ACE write stages carry.
- `kika.endf.model_adapter.derive.reactions.LR_PRODUCTS`: the break-up of each LR.
- `kika.ace.model_adapter.dosimetry`: the same count for the dosimetry ACE table.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §3 (MF 3 and its LR flag), Appendix B (the MT definitions,
  MT 203-207).
- M. Wang, W. J. Huang, F. G. Kondev, G. Audi and S. Naimi, "The AME 2020 atomic mass
  evaluation (II)", *Chinese Physics C* 45, 030003 (2021), doi:10.1088/1674-1137/abddaf.
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: GASPR.
