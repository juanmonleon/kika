# Writing dosimetry tables

```{admonition} At a glance
:class: note
**Computes:** the reaction cross-sections of an evaluation as a dosimetry ACE (A Compact ENDF) table, for reaction-rate tallies.
**Applies to:** ENDF-6 (Evaluated Nuclear Data File) neutron evaluations: MF 3, MF 9 and MF 10, and the KERMA, damage and gas production kika derives.
**Entry points:** {py:meth}`kika.endf.EndfProcessing.write_dosimetry_ace`, {py:func}`kika.endf.dosimetry_ace`, {py:class}`kika.ace.classes.dosimetry.DosimetryAce`.
**Status:** experimental — not yet in a release (after 0.6.0).
```

## Background

A dosimetry table (class letter `y`, `26056.02y`) is the ACE format's container for
reaction cross-sections that a transport code folds with a flux and never transports:
activation foils, damage and gas production. It has no shared energy grid and no
secondary distributions. Each reaction carries its own energies and its own
interpolation table, so a cross-section can be written exactly as the evaluation
tabulates it.

The layout is the one NJOY2016's ACER writes with `iopt = 3` (`acedo.f90`):

- `NXS(1)` is the length of `XSS`, `NXS(2)` the target's ZA and `NXS(4)` the number of
  reactions.
- `JXS(1)` and `JXS(3)` point at the reaction numbers (MTR), `JXS(6)` at their locators
  (LSIG), `JXS(7)` at the data (SIGD) and `JXS(22)` at the end of the table.
- Each reaction's data is a TAB1 without its CONT record: NR, the breakpoints NBT(1..NR)
  and the laws INT(1..NR) as two arrays, NE, the energies in MeV and the cross-sections.
  A single lin-lin region is written as NR = 0.

A production cross-section of MF 9 or MF 10 (ENDF-6 §9, §10), to the final state LFS of
a product of charge and mass number $ZA = 1000Z + A$, is numbered as the IRDFF-II ACE
library numbers it:

$$
N = \begin{cases}
(50 + \mathrm{LFS})\cdot 10^6 + ZA & \text{MT} = 5,\\
\mathrm{MT} + 1000\,(10 + \mathrm{LFS}) & \text{otherwise.}
\end{cases}
$$ (eq-dosimetry-tables-number)

LFS counts the levels of the residual nucleus from the ground state, 0, and has no upper
limit here. MT 4 to the first excited state is 11004, as ACER and FRENDY number it too. MT 5 is the one
reaction with many products, so its products are told apart by what they are: Mg(n,x)Na-24
is 50011024.

## What it computes

From a processed evaluation at temperature $T$, one table with the reactions below. Those of
items 1 to 3 go together in ascending MT, and the productions follow in the order of the evaluation:

1. Every cross-section with an MT that the processing tabulated at $T$, sums included
   (MT 1, 3, 4, 103-107 and the others): reconstructed, Doppler-broadened and thinned,
   lin-lin, one region.
2. A level sum the evaluation does not state, added up from its levels:

   $$
   \sigma_{\Sigma}(E) = \sum_{l \in L(\Sigma)} \sigma_l(E),
   $$ (eq-dosimetry-tables-levels)

   with $L(103) = \{600,\dots,649\}$, $L(104) = \{650,\dots,699\}$ up to
   $L(107) = \{800,\dots,849\}$, $L(16) = \{875,\dots,891\}$ and $L(4) = \{51,\dots,91\}$,
   on the union of the levels' grids. Fe-56 (n,p), the dosimetry reaction MT 103, is one
   of these: ENDF/B-VIII.1 states only its levels.
3. MT 301 and MT 444 (KERMA and damage energy, in eV·b) when the heating stage ran, and
   the gas production MT 203-207, computed as for the continuous-energy table (see
   {doc}`heating` and {doc}`gas-production`), in place of any the tape states.
4. The production cross-sections, numbered by {eq}`eq-dosimetry-tables-number`:
   - MF 10, broadened to $T$ as any other cross-section;
   - MF 9, and the MF 6 yields that MF 8 names with LMF = 6: the yield times the cross-section
      of its reaction, $\sigma_{\mathrm{MT}\to\mathrm{LFS}}(E) =
     y(E)\,\sigma_{\mathrm{MT}}(E)$, multiplied before broadening and broadened to $T$.

From an evaluation stated pointwise (no resonance parameters to reconstruct), the table
holds every MF 3 cross-section and every MF 9 and MF 10 production as the evaluation
tabulates them, at the evaluation's own temperature, each with its own interpolation
table. Nothing is reconstructed, linearised or broadened. An evaluation stated at
$T_0 > 0$ (293.6 K for IRDFF-II) also gives a table at a higher $T$, with each of those
tables, the stated sums included, broadened on its own.

## Method

The table is assembled from the processed suite at one temperature.

1. **Cross-sections.** Each processed table is copied as it is.
2. **Level sums.** For each sum MT of {eq}`eq-dosimetry-tables-levels` that the suite
   lacks and whose levels it has, the levels are interpolated lin-lin onto the union of
   their grids, zero outside each level's own range, and added. The table starts one node
   below the first non-zero value.
3. **Heating and gas.** MT 301 and MT 444 are the heating stage's tables at $T$. The gas
   production is the sum of {doc}`gas-production`, $\sum_r y_{g,r}(E)\,\sigma_r(E)$ with $y_{g,r}$ the light particles $g$ that
   reaction $r$ emits, on the temperature's
   union grid and the points a varying $y_{g,r}$ needs.
4. **Productions.** The rate of a state is the thermal average of its own cross-section
   at rest,

   $$
   \sigma_{\mathrm{MT}\to\mathrm{LFS}}(E, T) =
   \mathcal{B}_{T - T_0}\big[\,y\,\sigma_{\mathrm{MT}}(\cdot, T_0)\,\big](E),
   $$ (eq-dosimetry-tables-product)

   where $\mathcal{B}$ is the free-gas broadening of {doc}`doppler-broadening` and $T_0$ the
   temperature the evaluation states its tables at (0 K in a processed evaluation). The
   yield $y$ is a function of the relative energy, as the cross-section is, so
   $y(E)\,\mathcal{B}[\sigma](E)$ differs from {eq}`eq-dosimetry-tables-product` wherever
   $y$ changes within a Doppler width.

   - The product at $T_0$ is made lin-lin with the bound of
     {eq}`eq-tabulated-functions-product` to a hundredth of the run's tolerance (10⁻⁵ by default), zero where the yield is not tabulated.
     A step of either factor stays a step.
   - MF 10 is linearised to half the run's tolerance (0.5·10⁻³ by default, five times tighter below 0.4999 eV), as the
     reconstruction does with MF 3.
   - Each table is broadened with the kernel, the tolerance and the energy ceiling of the
     reactions, cut at its own first energy, thinned to 0.4 of the run's tolerance (also five times tighter
     below 0.4999 eV) and compared with its broadened form, like a reaction.
   - A yield that is constant over the whole range multiplies the reaction's broadened
     table, which is the same function.
   - From a pointwise evaluation at $T_0$ nothing is broadened: MF 10 keeps its nodes and
     laws, and a yield is multiplied to 10⁻³.
5. **Numbers that collide.** A number of {eq}`eq-dosimetry-tables-number` that more than
   one product shares (two products of one MT other than 5 and one LFS, which no
   evaluation known states) is not written, and each such product is named in the omitted
   list.
6. **Zeros and steps.** A cross-section that is zero everywhere is not written. An energy
   given more than once, in the twelve digits the file has, keeps its first and its last
   value, and the first moves to the twelve-digit number below. If a node already holds that
   number, the first value is left out. The omitted list names the cross-sections of both
   kinds and counts the energies moved.
7. **Encoding.** The reactions are laid out in the order above. Counts, locators,
   reaction numbers and interpolation tables are integer words (I20), energies (in MeV)
   and cross-sections are reals (E20.11). The header follows {doc}`../formats/ace`: ZAID
   $1000Z + A$ (an isomer $+\,300 + 100m$), the suffix of the temperature with the letter
   `y` (`.02y` at 293.6 K, `.01y` at 0 K; {doc}`../formats/ace` lists the temperatures that have one), the temperature as $kT$ in MeV.
8. **Writing.** The table is written through a temporary file, read back in strict mode
   and compared word for word before it replaces an existing one. Its line is added to the
   `xsdir` of the directory.

## Conventions and choices

- **MT 1 is written.** ACER and FRENDY skip it. A total-collision tally is as legitimate
  as any other, and the table costs nothing more.
- **Level sums are written when the evaluation does not state them.** RECONR adds MT 4 and MT 103-107 to
  the PENDF that ACER copies, so NJOY's table has them; it does not add MT 16 from MT 875-891, which kika does. A table without MT 103 for Fe-56
  would leave out the dosimetry reaction itself.
- **Gas production is computed, not copied.** Some evaluations state MT 203-207, and what
  they state can differ from the sum over their own reactions. The table has the sum, as the
  continuous-energy and HDF5 tables do, and the omitted list gives the largest difference.
  A pointwise evaluation is written as stated: the reactions IRDFF-II gives do not add up to
  its gas production.
- **Every energy is written once.** How a reader treats a repeated energy in this table is
  not documented. A step one unit wide in the twelfth digit reads the same in all of them.
- **MF 9 productions are written.** ACER reads only MF 10. An MF 9 production is the
  same physical quantity under another ENDF spelling (a yield instead of a cross-section),
  and Al-27 of ENDF/B-VIII.1 states its activation products that way.
- **MF 10 is broadened.** It is a cross-section like those of MF 3, stated at 0 K. BROADR
  leaves it at 0 K and ACER copies it, so NJOY's table holds it unbroadened beside
  broadened reactions. At the temperature of the evaluation it is copied with its own laws,
  as ACER does. FRENDY refuses any law but lin-lin.
- **The yield is multiplied before broadening.** Multiplying the broadened cross-section by
  the yield at the laboratory energy is cheaper. FRENDY does it, at the energies of the cross-section, and so does a user of an NJOY table by
  hand. It is exact only for a yield that does not change within a Doppler width. In ENDF/B-VIII.1, for capture at 293.6 K, it moves the production of an isomeric
  state by up to 4.4 % in W-184 (LFS 1) and 79 % in Ta-181 (LFS 29, at 1 keV, where it is 5·10⁻⁵ b); the integrals over $dE/E$ change by less
  than 10⁻⁴ (measured 2026-12-22).
- **MT 5 products are numbered by their product.** NJOY2016 writes every MT 5 product of
  one LFS under one number (Cr-52 of ENDF/B-VIII.1 has 24 under 10005), and FRENDY
  declines to process the evaluation. A code that looks a number up finds one of them. The
  IRDFF-II ACE library numbers them by product instead, and kika follows it: Ti, Fe, Ni,
  Cu and Zn of IRDFF-II state nothing but MT 5 products.
- **Colliding numbers are not written.** Should two products still share a number, a
  table that carries both is ambiguous, and kika writes neither.
- **A pointwise evaluation is broadened from its own temperature, table by table.**
  IRDFF-II states its cross-sections at 293.6 K. At that temperature they are written as
  they stand. Above it each table is linearised, broadened from 293.6 K with the kernel,
  the tolerance and the check of a reaction, and thinned. Free-gas broadening composes, so
  this equals broadening the 0 K cross-section once. Below it kika refuses, since a cross-section
   cannot be unbroadened.
- **A stated sum is broadened as stated.** The processing of a transport evaluation
  rebuilds each sum from its parts. A dosimetry evaluation gives a few reactions, and its
  MT 1 is not their sum: rebuilt, it would be another quantity. {py:func}`~kika.endf.process_endf`
  therefore refuses an evaluation stated at $T_0 > 0$ and names this entry point.

- **A natural element is broadened with its mean mass, and the table says what that is
  worth.** IRDFF-II gives Li, B, Cd and Gd as elements, with one AWR and no isotopes. The
  broadening width goes as $1/\sqrt{\mathrm{AWR}}$, so each isotope broadens differently.
  kika broadens each table again with the mass of the lightest and of the heaviest natural
  isotope, and gives the largest change at any energy in a warning, and the largest of all
  tables in the header comment. It is a sensitivity to the mass, not a bound of the error.

## Limits and failure modes

- {py:meth}`~kika.endf.EndfProcessing.write_dosimetry_ace` raises
  {py:class}`~kika.endf.ProcessingOutputError` with the categories of the
  continuous-energy writer:
  - `ace-needs-temperature` when nothing was broadened;
  - `ace-temperature-not-processed` for a temperature the run did not broaden;
  - `ace-table-exists` when the `xsdir` already names the table, unless `replace=True`. The `xsdir` is left as it was, and the
    table file is by then the new one;
  - `ace-failed` when the table could not be written or did not read back as written, when one `extension` is given for several
    temperatures, or when the evaluation refers to products it does not give ({doc}`gas-production`).
- {py:func}`~kika.endf.dosimetry_ace` raises `ace-failed`:
  - for a tape with resolved or unresolved resonance parameters, which needs the
    processing first (a tape with LRP = 2, whose cross-sections already have the resonances, is accepted);
  - for a temperature that has no suffix, unless `extension` is given;
  - for a temperature below the tape's, or any but 0 K for a tape stated at 0 K, which
    {py:func}`~kika.endf.process_endf` broadens.
- The decoder ({py:func}`kika.ace.read_ace`) refuses (`ValueError`) a table whose locators do not place
  each reaction's data, whose interpolation table does not cover its points, or whose
  energies decrease. A table written by NJOY2016 with an MF 10 reaction of more than one
  region is refused: ACER writes those breakpoints and laws interleaved, and they cannot
  be told apart. In ENDF/B-VIII.1 this is Ta-180m1, MT 4, LFS 0.

## Validation

- Format: tables built from known reactions come back word for word through the writer
  and the reader, with NJOY's layout
  (`kika/ace/tests/test_dosimetry_ace.py::test_layout_is_dosout`,
  `::test_round_trip_through_the_file`); the interleaved spelling is refused
  (`::test_interleaved_nbt_int_is_refused`); tables written by NJOY2016 ACER come back
  byte for byte, read and written and re-encoded from their reactions
  (`::test_njoy_tables_are_written_back_byte_for_byte`, run when the tables are present).
- Content: every processed cross-section comes out as processed, and a missing level sum
  is the sum of its levels
  (`kika/endf/tests/test_dosimetry_tables.py::test_processed_cross_sections_come_out_as_processed`,
  `::test_a_level_sum_the_tape_leaves_out_is_added`); a pointwise tape is written as
  stated, and its MF 9 products are within 10⁻³ of the exact ones
  (`::test_a_pointwise_tape_is_written_as_stated`); from 293.6 K to 600 K, the MF 9 and
  MF 10 productions of Co-59 are within 10⁻³ of a free-gas quadrature written for the test
  (`::test_above_the_tapes_temperature_each_table_is_broadened_on_its_own`), and so are its MF 9 productions
  processed from 0 K, near a step of the yield too (`::test_a_processed_yield_is_broadened_with_its_cross_section`).
- Against NJOY2016.78 ACER `iopt = 3`, RECONR and BROADR with the official cards
  (`err` 0.001, `errmax` 0.01) at 293.6 K, on eleven ENDF/B-VIII.1 evaluations (Al-27,
  Si-29, Cr-52, Fe-56, Fe-58, Co-59, Ni-58, Nb-93, Rh-103, Au-197, U-235), each reaction of
  one table read on the other's grid (measured 2026-10-20):
  - The median relative difference per reaction is 3·10⁻⁷ to 5·10⁻⁶.
  - The largest differences are attributed to NJOY, in four places:
    - capture valleys at up to 1.4 %, where NJOY's `errmax` relaxes its tolerance tenfold;
    - capture resonances above 1 MeV (Cr-52, Si-29), where the official BROADR cards stop
      broadening at 1 MeV;
    - Al-27 elastic between 59 and 150 MeV, where NJOY's PENDF drops the evaluation's
      points;
    - a spurious zero in U-235 MT 4 at 662 eV.
- Reaction rates against a reference: NJOY2016.78 with RECONR and BROADR at 10⁻⁵ and no
  `errmax` relaxation, folded with a U-235 Watt spectrum ($a$ = 0.988 MeV,
  $b$ = 2.249 MeV⁻¹) and with 1/E over 10⁻⁵ eV to 20 MeV, on Nb-93, Co-59, Au-197 and
  Fe-56 (538 rates, measured 2026-10-20):
  - kika is within 1.0·10⁻⁴ of the reference everywhere;
  - NJOY at 0.001 is up to 5.8·10⁻⁴ off (Fe-56).
  - In one rate NJOY is closer than kika: Au-197 MT 16 with 1/E, where kika is 1.0·10⁻⁴
    off and NJOY matches.
- On NJOY's own PENDF (pointwise, LRP = 2), the pointwise entry point gives NJOY's table
  reaction for reaction, MT 1 added (Nb-93: 39 of 39; Rh-103: 89 of 89).
- OpenMC 0.16 reads the tables as `TableType.DOSIMETRY` with the stated number of
  reactions.
- Against the IAEA's ACE library of IRDFF-II (December 2020 update, 70 materials,
  pointwise ENDF-6 at 293.6 K, measured 2026-10-20): every table is written, and all 161
  reactions of the IAEA's tables come out with the same numbers and laws, the same energies to 10⁻⁶, and
  cross-sections within 5·10⁻⁷ (the IAEA prints seven digits). kika's tables
  add MT 1 where the tape states it. The test runs Mg, Al-27 and Ti when IRDFF-II is
  present
  (`kika/endf/tests/test_dosimetry_tables.py::test_irdff2_agrees_with_the_iaea_ace_library`).

## Diagnostics

The `write` stage of the run (the last of {py:attr}`kika.endf.EndfProcessing.stages`) lists:

- `files`: the tables written;
- `omitted`: each product not written, with the reason, prefixed by its temperature. A
  shared number means the table cannot tell those products apart; read the products from
  the evaluation instead.

{py:func}`~kika.endf.dosimetry_ace` returns only the path. It warns of the mass of a natural element, and does not say what it leaves out:
read the table's reaction numbers against the evaluation.

A table read back exposes {py:attr}`kika.ace.classes.dosimetry.DosimetryAce.repeated_numbers`.
It is not empty for an NJOY table that writes several products under one number, and
{py:meth}`~kika.ace.classes.dosimetry.DosimetryAce.reaction` refuses those numbers.

## Implementation

- {py:mod}`kika.ace.model_adapter.dosimetry`: which reactions, the level sums, gas
  production and the colliding numbers.
- {py:func}`kika.processing.productions.heated_productions`: the productions at a temperature.
- {py:mod}`kika.ace.encoders.dosimetry`: the layout.
- {py:mod}`kika.ace.parsers.parse_dosimetry` and {py:mod}`kika.ace.classes.dosimetry`:
  decoding and the decoded table.
- {py:mod}`kika.endf.process`: the two entry points, header and `xsdir`.

## References

- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: ACER, `iopt = 3`.
- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §3, §8, §9, §10.
- A. Trkov et al., *IRDFF-II: A New Neutron Metrology Library*, Nuclear Data Sheets 163,
  1-108 (2020). The numbering of the productions was taken from the ACE library distributed with it.
- What other codes do was read in the sources of NJOY 2016.78 (`acedo.f90`, `reconr.f90`) and FRENDY (2024-10-30).
