# Producing the photons of the neutron reactions

```{admonition} At a glance
:class: note
**Computes:** which photons each reaction of a neutron evaluation emits, how many, and with
which energies, for the ACE (A Compact ENDF) and OpenMC HDF5 (Hierarchical Data Format) tables.

**Applies to:** the photons of an incident-neutron evaluation, stated in MF 6 or in MF 12, 13,
14 and 15, or in the equivalent nodes of GNDS (Generalized Nuclear Database Structure).

**Entry points:** {py:func}`kika.hdf5.processing.processSuite`; through {py:func}`kika.process`
and {py:func}`kika.endf.process_endf` ({py:meth}`kika.endf.EndfProcessing.write_ace`,
{py:meth}`kika.endf.EndfProcessing.write_hdf5`).

**Status:** experimental — not yet in a release (after 0.6.0).
```

## Background

A neutron evaluation in ENDF-6 (Evaluated Nuclear Data File) states its photons in one of three
ways. In all of them a photon belongs to a reaction, or to a sum of reactions such as MT 3, 4 or
103.

- **As a yield.** MF 6, and MF 12 with LO=1, give the number of photons per reaction, $Y(E)$. The
  energies come from the same MF 6 section, or from MF 12 (lines) and MF 15 (continua), and the
  angles from MF 6 or MF 14 (ENDF-6 §6.2, §12.2, §14, §15).
- **As a cross-section.** MF 13 gives $\sigma_\gamma(E)$ in barns, with no
  reference to the cross-section of the reaction (ENDF-6 §13.1). The format prefers MF 12 where there are strong
  resonances, and keeps MF 13 for photons outside them (§12.3, §13.3).
- **As a level scheme.** MF 12 with LO=2 gives, for a level of the residual, the probability of
  a transition to each lower level (TP) and the probability that the transition is a photon and not a
  conversion electron (GP) (ENDF-6 §12.2.2). The photons are not listed: they follow from the
  scheme.

OpenMC multiplies a yield by the cross-section of its reaction. MCNP reads the total photon production and
then chooses a product. In both, the number of photons between two energies of the common grid follows from
straight lines between them: of the total production in the ACE table, and of each cross-section and each yield in the HDF5 file.

## What it computes

For each photon product $k$ of the evaluation, its production

$$
P_k(E) = \sigma_r(E)\,Y_k(E) \qquad\text{or}\qquad P_k(E) = \sigma_{\gamma k}(E)
$$ (eq-photon-production-product)

where $r$ is the reaction the evaluation gives the photon to, $\sigma_r$ its cross-section at the
temperature processed, $Y_k$ the photons per reaction (MF 6, MF 12) and $\sigma_{\gamma k}$ the
production given in MF 13. The spectrum and the angles of each product are tabulated as
{doc}`tabulation` describes. The total photon production, which is what fixes how many photons
a collision makes, is

$$
P(E) = \sum_k P_k(E).
$$ (eq-photon-production-total)

## Method

1. **Refuse what cannot be delivered.** A photon section that the model could not hold, or a photon
   emission probability outside 0 to 1, stops the processing before anything is computed
   (*Limits and failure modes*).

2. **Yields.** The table of the evaluation is written with its energies and its
   interpolation laws. It is not broadened: the number of photons per reaction is a
   property of the reaction, and the temperature enters through $\sigma_r$. Only the grid (step 6) and a yield closed with a
   zero (step 5) use a lin-lin version of it, within $10^{-4}$. The lines and the continuum of
   one MF 6 subsection are one product.

3. **Cascades.** The energy of a level is the one that MF 3 gives with its two $Q$ values, $Q_M - Q_I$. The final level of a
   transition is the one with exactly the energy stated, then the only one within $10^{-5}$ of it, then the only one within
   $10^{-4}$; a transition with none is refused. For a reaction that leaves the residual in level $i$, the
   probability $\pi_j$ of passing through each lower level $j$ is found from the top down,

   $$
   \pi_i = 1, \qquad \pi_j = \sum_{l > j} \pi_l\,T_{lj},
   $$ (eq-photon-production-cascade)

   with $T_{lj}$ the transition probability TP. Each transition is a line of energy
   $E_l - E_j$ with the constant yield

   $$
   Y_{lj} = \pi_l\,T_{lj}\,G_{lj},
   $$ (eq-photon-production-line)

   where $G_{lj}$ is GP (1 when the evaluation gives none). A conversion electron takes the nucleus down
   as well, so $G$ does not enter $\pi$. The yield runs from the first to the last energy of the reaction in MF 3, and a line with no
   photons is not written. The lines are isotropic. Their energy is the difference of the two levels, as ENDF-6 defines it
   (§12.2.2): the recoil of the nucleus is not subtracted.

4. **Photons given as cross-sections.** $\sigma_{\gamma k}$ is delivered itself, the same at every
   temperature. From a GNDS file, which has multiplicities, it is the multiplicity times the cross-section at 0 K, at the
   energies of the multiplicity. The ACE table has it as MFTYPE 13. The HDF5 file has one redundant reaction, MT 202, with

   $$
   \sigma_{202}(E) = \sum_k \sigma_{\gamma k}(E), \qquad
   Y_k(E) = \frac{\sigma_{\gamma k}(E)}{\sigma_{202}(E)},
   $$ (eq-photon-production-mt202)

   where $k$ runs over the photons of MF 13. The shares $Y_k$ are ratios of lin-lin tables, so
   they are tabulated by bisection until each $\sigma_{202}\,Y_k$ is within $10^{-3}$ of
   $\sigma_{\gamma k}$ ({py:func}`kika.algebra.shares`).

5. **Zero outside the tables.** A yield whose table does not cover its reaction is zero where the
   evaluation gives nothing. A zero is written next to its first or last energy (a relative $10^{-12}$ away), because OpenMC holds the last
   value of a table.

6. **The energies of the grid.** The common grid of each temperature, already thinned, receives the energies of
   $\sigma_{\gamma k}$ and those of the yields inside the range of their reaction, with the two sides of each step. A reaction that starts above
   zero also gets a node just below its first energy. Then come the points that keep
   {eq}`eq-photon-production-total` read linearly between nodes within $10^{-3}$ of itself plus $10^{-12}$ b
   ({py:func}`kika.algebra.add_products`). The product of two lin-lin tables is a parabola on each interval,
   so its distance to the chord is known exactly and no probe is needed. {doc}`processing-chain` gives
   the order of this step in the chain.

## Conventions and choices

- **A photon stays on the reaction the evaluation gives it to**, a sum included. The photons of MT 3 or
  MT 4 are not shared out among the partials, since the evaluation does not say how. The sum is then in the tables as a
  redundant reaction. NJOY, FUDGE and FRENDY do the same.
- **MF 13 is delivered as a cross-section.** The alternative is a yield $\sigma_\gamma/\sigma_r$ on the
  reaction. {numref}`fig-photon-production-section` shows what it does in N-15 of JEFF-4.0, where $\sigma_r$ rises from its
  threshold while $\sigma_\gamma$ is still almost zero: the product of the two tables peaks at 18 times the
  largest $\sigma_\gamma$ of the section, and its integral is 79 % too large. Tabulating the ratio finely enough would work
  at one temperature only, because OpenMC shares the yield between temperatures and $\sigma_r$ changes with
  them. The ratio also has no value where $\sigma_r$ is zero or missing: N-14 of
  ENDF/B-VIII.1 states MF 13 for MT 28 and 32 and no cross-section. NJOY and FRENDY write $\sigma_\gamma$ too in
  the ACE table; FUDGE and OpenMC's own reader of ENDF-6 divide, and leave out the photons of an MT with no cross-section.
- **MT 202 carries it in HDF5.** An OpenMC product can only be a yield on a reaction, so the
  reaction has to have $\sigma_\gamma$ as its cross-section. ENDF-6 defines MT 202 as the total photon
  production and reserves it for derived files (Appendix B). One reaction for all the photons of MF 13 keeps the number of
  photons exact at every energy; only the share between them carries a tolerance. What is lost is
  the reaction each photon comes from, and the report lists it.
- **$\sigma_\gamma$ is not broadened.** ENDF-6 asks for MF 12 for capture and fission when File 2 has their resonance
  parameters (§13.3), so MF 13 holds smooth cross-sections. The heating uses the same $\sigma_\gamma$ ({doc}`heating`). NJOY and FRENDY do not broaden it.
- **The energies of the yields are nodes.** Without them, a step of a yield becomes a ramp over the interval that
  holds it: in Na-23 of ENDF/B-VIII.1 the production was off by 0.19 photons per collision over
  8.2 keV at 1.99 MeV. The energies alone are not enough where both factors change (up to seven intervals per evaluation
  stay above $10^{-3}$), so the total is refined too. NJOY and FRENDY put on the grid the energies of the MF 12 yields and of MF 13 (the first table of
  each section; FRENDY also the partials of MF 13), not those of MF 6, and do not
  refine; FUDGE and OpenMC add none. Refining each product would make the grid of Be-10 of JENDL-5 grow
  by 5.5 %, against 2.3 % for the total. An evaluation whose yields are constant keeps its grid.
- **Outside its table a yield is zero.** The evaluation states no photons there. FRENDY also takes zero, and so does NJOY, except
  at the first energy of the grid at or past the end of the table. FUDGE and OpenMC hold the end value. It happens in seven evaluations of
  JEFF-4.0 (Cl-37, Hf-174, Hf-176, Th-227, 228, 229 and 233): MT 91 of Hf-174 has no yield below 1.66 MeV, and its first
  value there would be 3.9 photons per reaction that the evaluation does not give.
- **A cascade belongs to the level of its energy.** MF 12 numbers the levels by MT, and so does MF 3. In an isomeric
  target the two can disagree, because one of them skips the level of the target. kika takes the
  scheme of the section with the same MT if its level energy is that of MF 3 (within the larger of $10^{-4}$ and
  1 eV), and otherwise the scheme of the only free level with that energy. NJOY and FRENDY take the level that emits by its MT and the levels
  it goes to by their energy, and drop a transition that matches none. In 12
  isomers of ENDF/B-VIII.1 that gives the photons up to 228 keV more than the level holds (Al-26m1).
  FUDGE counts it as an error of the evaluation, and stops unless told to skip bad data. No ground-state evaluation is affected.
- **A conversion electron feeds the level below.** GP is the probability that a transition is a photon, *given* that it happens
  (ENDF-6 §12.2.2), so the level below is reached with TP alone. NJOY and FRENDY apply TP to the first step of a cascade and
  TP·GP to the following ones, which loses the photons emitted after an electron. The two agree where GP is 1. Of the 282 evaluations of
  ENDF/B-VIII.1 with level schemes, 84 have a level whose photons lose more than $10^{-3}$ of its energy that way, and five of JEFF-4.0. In the
  1.151 MeV level of U-238 of ENDF/B-VIII.1 the photons carry 870 keV with TP and 54 keV with TP·GP; the ACE table distributed with that
  library has the second (measured 2026-12-23).
- **The photons of fission are the prompt ones.** The yields of an evaluation are those of prompt
  fission, and MF 1/MT 458 gives the energy of the delayed photons without their spectrum. The tables
  have what the evaluation gives, as NJOY's do. OpenMC, by default (`delayed_photon_scaling`), scales the yields of fission at run time by
  $(E_\text{GP} + E_\text{GD})/E_\text{GP}$, the prompt and delayed photon energies that the HDF5 file carries. The factor is 1.9 in
  U-235. A calculation with the HDF5 file therefore has the delayed photons, with the prompt spectrum, and one with the ACE table
  does not. The report gives the factor at thermal energy.
- **The partial photons are used, not the stated total.** MF 12 and MF 13 give a total next to the photons it
  is the sum of. The photons carry the energies, so the total follows from them. When the two differ
  by more than 1 % the report says it.
- **Photons of MF 6 given in the centre of mass are written as they are.** The exact change of frame turns a
  line into a band, which neither format holds as a line. The mean energy moves by about $\beta^2/2$
  and one photon's by up to $\beta$, with $\beta$ the speed of the centre of mass over that of light ($3.7\cdot10^{-3}$ in
  Fe-56 and $1.6\cdot10^{-2}$ in C-12 at 20 MeV). NJOY, FRENDY and OpenMC do the same. The report gives $\beta$ at the top energy.

```{figure} ../../../_static/methods/photon_production_section.*
:name: fig-photon-production-section
:width: 100%

Photon production of MT 105 of N-15 (JEFF-4.0, 0 K). Look near 11 MeV: a yield $\sigma_\gamma/\sigma$ tabulated at
the energies of both tables and multiplied by the cross-section makes photons that the evaluation does not state.
```

## Limits and failure modes

Refused, for the ACE and HDF5 tables (`ValueError`):

- **a photon section that the model cannot hold**: several partial distributions in one MF 15 section, a
  continuum without its spectrum, MF 12 and MF 13 for the same MT, an anisotropic MF 14 on a cascade, a transition to an energy that is
  no level, a level that a reaction leaves and whose cascade no section gives while another section is out of place, among others. Reading the evaluation keeps such a section as text and says why; processing would lose its photons, so it
  stops. No evaluation of ENDF/B-VIII.1, JEFF-4.0 or JENDL-5 has one;
- **a photon emission probability outside 0 to 1**, with a margin of $10^{-4}$ for rounding. Two evaluations of ENDF/B-VIII.1
  have them, S-35 (five levels) and Ca-41 (two), with values up to $1.8\cdot10^7$.

Known limits:

- a level with no scheme, or whose transitions add up to less than 1, keeps its energy: no photon
  is invented for it, and the report says how much is left when it is more than $10^{-3}$ of the level;
- photons given as a yield on a sum (MT 3, 4, 103 to 107) whose partial reactions are all missing are not written, and the report lists them as lost;
- the photons of a sum (MT 3, MT 4) cannot be told apart by partial reaction;
- the energy of the delayed photons of fission is not in the ACE table;
- a cascade is isotropic, and the correlation between its photons is lost: they are independent products, as both formats have them;
- a primary photon above 20 MeV has the error of the non-relativistic law of the formats
  ({doc}`tabulation`).

## Validation

- **Cascades.** `kika/nuclear_data/model/tests/test_cascade_lines.py`: every path through a line, the converted ones included, and
  the energy of the level recovered when nothing is converted. `kika/endf/model_adapter/tests/test_isomeric_target.py`: the levels of an isomeric target, the
  scheme that goes with each energy, and the way back to the same file.
  `kika/processing/tests/test_transport_photons.py`: the energy a cascade leaves.
- **MF 13.** `kika/hdf5/tests/test_mf13_production.py`, on N-14:
  `::test_the_ace_has_the_production_and_its_energies` ($\sigma_\gamma$ at every energy of the evaluation),
  `::test_the_openmc_file_has_them_on_one_redundant_reaction` (MT 202) and
  `::test_from_gnds_it_is_the_multiplicity_times_the_cross_section`.
  `kika/hdf5/tests/test_mf13_without_mf3.py`: photons of a reaction with no cross-section.
- **Between the nodes and outside the tables.** `kika/hdf5/tests/test_photon_total_grid.py`: the total within its
  tolerance inside the intervals, constant yields that leave the grid alone, and zeros beyond a
  yield's table.
- **Refusals and report.** `kika/processing/tests/test_transport_photons.py`.
- **Against the evaluation.** The photons per reaction and the energies of the lines of 57 evaluations (ENDF/B-VIII.1, JEFF-4.0
  and JENDL-5, and Am-241 and Am-243 of ENDF/B-VII.1) were compared with those of a separate reader of the tape, written without kika. Outside MF 13 they agree to
  $10^{-6}$, except one level of U-238 of JEFF-4.0 ($4.7\cdot10^{-6}$), whose energy MF 3 and MF 12 give with different digits
  (measured 2026-12-23).
- **MF 13 of 44 evaluations** (99 sections, 293.6 K and 3000 K), read back from the files between the energies of the grid: at most
  $6.6\cdot10^{-8}$ of the largest production in the ACE tables and $1.0\cdot10^{-3}$ in the HDF5 ones. A
  yield $\sigma_\gamma/\sigma$ is off by more than $10^{-3}$ in 72 of the 99 (measured 2026-12-23).
- **The total between the nodes** of 24 evaluations at 293.6 K: no interval above $10^{-3}$. Without the
  added nodes there were some in 19. With them the grid is less than 1 % longer in 21 and up to 6.4 % longer in the other three.
  (Measured 2026-12-23.)

## Diagnostics

The report of the processing says, as approximations (the entry of MT 202 is in the report of writing the HDF5 file,
and the entry of GPD in that of the ACE table):

| Entry | Meaning | What to do |
|---|---|---|
| `the photons that MF13 states as cross sections are on one redundant reaction, MT202…` | the photons of MF 13 in the HDF5 file, and the reactions they come from | tally photons by reaction only outside MT 202 |
| `MT91: the yield of 1 photon(s) is not given below … eV…` (or `above`) | a yield that does not cover its reaction | the photons are missing in the evaluation; check it if the energy matters |
| `MT102: the evaluation's total photon yield differs from the sum of its photons…` | a stated total that is not the sum | the evaluation contradicts itself (Al-27 of ENDF/B-VIII.1, 2.2 against 0 at 10 keV): the photons may be incomplete |
| `MT28: photons stated (MF13) on an MT with no cross section and no partials…` (a warning) | the photons have $\sigma_\gamma$ as their cross-section | nothing: they are in both formats |
| `GPD is the sum of the photon productions…` | the evaluation gives no total, so the ACE one is the sum | nothing |
| `… photon product(s) given in the centre-of-mass system…` | the size of the change of frame that is not made | only above 20 MeV or in light nuclei does it reach 1 % |
| `the photon cascades of … level(s) end above the ground state…` | the energy that levels without a scheme keep | expected when they end in an isomer |
| `MT18: the photon yields are those of prompt fission…` | the prompt and delayed energies at thermal energy, and OpenMC's factor | add the delayed photons in MCNP by its own means |

## Implementation

- `kika.endf.model_adapter.photons`: MF 12 to 15 to and from the model; the levels of each cascade; the
  productions of MF 13.
- `kika.nuclear_data.model.decay`: {eq}`eq-photon-production-cascade` and
  {eq}`eq-photon-production-line`, and the energy a cascade leaves.
- `kika.processing.photon_production`: what is refused and the entries of the report.
- `kika.hdf5.processing`: the photons on their reactions, the zeros outside a table and the nodes of the grid.
- `kika.hdf5.neutron_encode`: MT 202. `kika.ace.model_adapter.encode`: MFTYPE 12, 13 and 16.
- `kika.algebra`: sums of products and shares of a sum.

None of these modules contains code from another program. One product per transition, with a
constant yield on the reaction that leaves the level, is also what ACER's `convr` writes. The
split of an MF 6 spectrum into lines in the model follows FUDGE's `readMF6`.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §6, §12 to §15 and Appendix B.
- J. A. Kulesza (ed.), *MCNP Code Version 6.3.2 Theory & User Manual*, LA-UR-26-23119,
  Los Alamos National Laboratory (2026): the photon blocks of an ACE table.
- What other codes do was read in the sources of NJOY 2016.78 (`acefc.f90`, `reconr.f90`, `endf.f90`), FUDGE (one commit after 6.14.0),
  FRENDY (2024-10-30) and OpenMC 0.16.0.
