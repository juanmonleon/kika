# Computing thermal elastic scattering

```{admonition} At a glance
:class: note
**Computes:** the coherent (Bragg), incoherent and mixed elastic scattering of a neutron by
a solid at one temperature: the cross-section in b, and the angular law as a transport code
reads it (Bragg edges, or the Debye-Waller integral, or equiprobable cosines).

**Applies to:** the elastic part of a thermal scattering evaluation (ENDF-6 MF 7/MT 2,
LTHR = 1, 2 or 3, or the GNDS TNSL forms); written to the OpenMC HDF5 thermal file and to
the thermal ACE table.

**Entry points:** {py:meth}`kika.nuclear_data.model.thermal_scattering.CoherentElastic.crossSection`,
{py:meth}`kika.nuclear_data.model.thermal_scattering.IncoherentElastic.crossSection`,
{py:func}`kika.hdf5.thermal_processing.processThermal` (the whole thermal file),
{py:func}`kika.tsl.ace_writer.write_thermal_suite` (the ACE table).

**Status:** experimental — not yet in a release (after 0.4.0).
```

## Background

A neutron of thermal energy can scatter off a solid without exchanging energy with it: the
lattice as a whole takes the recoil. ENDF-6 §7.2 separates two kinds. In a crystal the
waves scattered by the atoms interfere, and the neutron leaves only at the angles Bragg's
law allows: this is *coherent elastic* scattering, the one that dominates in graphite,
beryllium and UO₂. In a solid with much hydrogen the scattering lengths of the nuclei vary
from site to site with their spin, the interference averages out, and what remains is a
smooth angular law, narrowed by the thermal motion of the atom: this is *incoherent
elastic* scattering, as in polyethylene and zirconium hydride. An evaluation gives one of
them (LTHR = 1 or 2) or both (LTHR = 3, *mixed*). Liquids have none.

The evaluation has already done the solid-state physics. For the coherent part it tabulates
the cumulative structure factor $S(E,T)$ at the energies of the Bragg edges; for the
incoherent part it gives a bound cross-section and the Debye-Waller integral $W'(T)$. What
remains to be done is to read those numbers as cross-sections and angular laws, and to
write them in the form each transport code samples. The inelastic part of the same
evaluation is the subject of {doc}`thermal-scattering-tables`.

## What it computes

**Coherent.** With $E_i$ the energy of Bragg edge $i$ (eV) and $s_i(T)$ its structure
factor (eV·b), the double-differential cross-section is a sum of cones, one per edge below
the incident energy $E$ (ENDF-6 §7.2.1):

$$
\frac{d\sigma_\text{coh}}{d\mu}(E, T) = \frac{1}{E}\sum_{E_i < E} s_i(T)\,\delta(\mu-\mu_i),
\qquad \mu_i = 1 - \frac{2E_i}{E},
$$ (eq-thermal-scattering-coherent)

where $\mu$ is the cosine of the scattering angle in the laboratory and the outgoing energy
is $E$. The file gives the running sum $S(E,T) = \sum_{E_i<E} s_i(T)$, so

$$
\sigma_\text{coh}(E,T) = \frac{S(E,T)}{E}.
$$ (eq-thermal-scattering-coherent-xs)

**Incoherent.** With $\sigma_b$ the characteristic bound cross-section (b) and $W'(T)$ the
Debye-Waller integral divided by the atomic mass (eV⁻¹) (ENDF-6 §7.2.2),

$$
\frac{d\sigma_\text{inc}}{d\mu}(E,T) = \frac{\sigma_b}{2}\,e^{-c(1-\mu)},
\qquad
\sigma_\text{inc}(E,T) = \frac{\sigma_b}{2}\,\frac{1-e^{-2c}}{c},
\qquad c = 2E\,W'(T).
$$ (eq-thermal-scattering-incoherent)

The cross-section tends to $\sigma_b$ as $E \to 0$.

**Mixed.** The sum of the two, each with its own angular law.

## Method

1. **The coherent cross-section.** $S(E,T)$ is a staircase: between two edges it keeps the
   value of the lower one, and it is zero below the first.
   {eq}`eq-thermal-scattering-coherent-xs` is evaluated at the energy asked for, with no
   grid in between, so the only error is that of the arithmetic. The temperature must be
   one the evaluation tabulates.

2. **The Bragg table of the thermal file.** At each processed temperature the table holds
   every edge of the evaluation where $S$ grows, up to the highest energy of the inelastic
   law, with the edge energy and the value of $S$ as the file states them, divided by the
   number of atoms the table stands for ($n_\text{mix}$ of {doc}`thermal-scattering-tables`).
   The rule is the same for a coherent and for a mixed evaluation. OpenMC and MCNP
   sample {eq}`eq-thermal-scattering-coherent` from this table: an edge is chosen with
   probability $s_i/S(E)$, and its cosine is $\mu_i$.

3. **The Debye-Waller integral.** $W'(T)$ is read with the interpolation law of its table.
   A temperature outside the table is refused.

4. **The incoherent law in the HDF5 file.** The file takes $\sigma_b$ and $W'(T)$
   themselves, and OpenMC evaluates and samples {eq}`eq-thermal-scattering-incoherent` in
   closed form.

5. **The incoherent law in the ACE table.** The format has no closed form: it holds
   $\sigma_\text{inc}$ on a grid of energies and, at each, $N$ equiprobable cosines, with $N = 64$. The limits of the $N$ bins follow from
   inverting the cumulative of {eq}`eq-thermal-scattering-incoherent`,

   $$
   u_{k} = 1 + \frac{1}{c}\ln\!\left[e^{-c(1-u_{k-1})} + \frac{1-e^{-2c}}{N}\right],
   \qquad u_0 = -1,
   $$ (eq-thermal-scattering-bins)

   and the cosine stored for a bin is its mean,

   $$
   \bar\mu_k = \frac{N}{1-e^{-2c}}\left[e^{-c(1-\mu)}\left(\mu-\frac{1}{c}\right)\right]_{u_{k-1}}^{u_k} .
   $$ (eq-thermal-scattering-bin-mean)

   The mean cosine of the table is then exact.

6. **The energies of the ACE table.** They start as the two ends of the inelastic table and are refined with
   {py:func}`kika.algebra.refine`. MCNP and OpenMC read the cross-section lin-lin between two energies
   $E_a$ and $E_b$, and interpolate each cosine, $\bar\mu_k = (1-f)\,\bar\mu_k(E_a) + f\,\bar\mu_k(E_b)$. An interval
   gains a node when, at a quarter, the middle or three quarters of it, that reading misses the cross-section by more than $10^{-3}$, or
   the mean of $P_1$, $P_2$ or $P_3$ over the cosines by more than $1.6\times10^{-3}$ of that of the cosines computed there.

## Conventions and choices

- **Every edge that adds to $S$ is written.** The format defines $\sigma = S/E$ with no
  threshold, and a table that drops the small steps drops cross-section. ACER leaves out the edges that add less than
  about $10^{-6}$ eV·b, which is why the official files have fewer edges. Over the 737 purely coherent tapes of
  ENDF/B-VIII.1 and JEFF-4.0 that rule keeps 371 896 of the 504 842 edges that add; what it
  loses reaches $2.5\times10^{-4}$ of $E\sigma$, and in five SiO₂ evaluations the first
  edge (measured 2026-12-22). An edge that adds nothing carries no information and is left out.
- **No temperature between two tabulated ones.** The coherent part is given only at the
  temperatures of the evaluation, the same as the inelastic part of the table, because an
  interpolated $S(E,T)$ is an approximation to a lattice the evaluation did not compute.
  THERMR accepts a tabulated temperature up to $T/1000 + 5$ K away; FUDGE interpolates.
- **A temperature with an incomplete list is left out, with a warning.** In 60 evaluations
  of zirconium and tin isotopes of Zircaloy in JEFF-4.0, the list of one temperature has
  another number of values than there are edges, so the format does not say which value
  belongs to which edge. The other temperatures are processed; asking for that one is an
  error. Aligning the list from its first value would differ from the evaluation's own
  Debye-Waller factor by up to $4.7\times10^{-4}$ in the tapes whose first two temperatures
  are 350 K and 351 K. The list itself is kept, and written back unchanged to ENDF-6.
- **64 cosines in the ACE incoherent law.** The error of $N$ equiprobable cosines depends only on
  $N$ and $c$, so its worst value over $c$ bounds every evaluation. For the second and
  third Legendre moments it is $1.0\times10^{-2}$ with 16 cosines (THERMR's usual number), $4.8\times10^{-3}$ with
  32 and $2.2\times10^{-3}$ with 64: 64 is the first of them within the $3\times10^{-3}$
  the inelastic tables also keep.
- **The incoherent law has its own energies in the ACE table.** The format allows them, and the law depends only on
  $c$. THERMR writes it at the energies of the inelastic part, and FRENDY at those and the ones of the
  principal nuclide's pointwise file; neither tests it. On THERMR's 118 energies the cross-section is misread by $2.2\times10^{-3}$ to
  $4.2\times10^{-3}$, depending on $W'$. On kika's refined inelastic grid it was up to $1.9\times10^{-3}$, in three of ten tables
  above $10^{-3}$. Its own grid needs 42 to 163 energies in those ten, against 211 to 648 (measured 2026-12-22).
- **TODO: the number of principal atoms $\sigma_b$ stands for.**

## Limits and failure modes

- **The ACE incoherent law is a table.** A code reads its cross-section within $10^{-3}$ and its first three Legendre
  moments within $4\times10^{-3}$. The HDF5 file has no such error.
- **The evaluation's physics is taken as given.** The edges and structure factors assume a
  powder of randomly oriented crystallites; texture, extinction and grain size are not
  in the file. They are what kika does not correct.
- **A law that is not a staircase is refused.** If the energy grid of $S(E,T)$ declares any
  interpolation but the histogram, {eq}`eq-thermal-scattering-coherent-xs` would be read
  wrongly and the cross-section raises an error. No evaluation of ENDF/B-VIII.1 or JEFF-4.0 does.
- **A declared elastic law that cannot be read stops the processing.** The run does not
  write a file with the inelastic part alone.

## Validation

- `test_the_model_gives_the_flat_cross_sections`, `test_and_still_does_after_a_gnds_round_trip`:
  {eq}`eq-thermal-scattering-coherent-xs` and {eq}`eq-thermal-scattering-incoherent` from
  the model equal those computed directly from the ENDF-6 records to $10^{-12}$, also after writing
  the evaluation to GNDS and reading it back.
- `test_the_bragg_table_is_the_evaluation_s_up_to_the_top_energy`: the table of the thermal
  file has every edge that adds, however little, no edge that does not, and none above the
  top energy, in a coherent and in a mixed evaluation.
- `test_a_bragg_list_of_another_length_leaves_out_its_temperature_only`: the incomplete
  list, its warning and its unchanged return to ENDF-6.
- `test_debye_waller_is_refused_outside_its_table`,
  `test_coherent_temperatures_are_exact_and_the_staircase_is_required`: the refusals.
- The tests of `incoherent_elastic_table` in `test_ace_conversions.py`: the cosines against
  the closed form, with the first three Legendre moments within $3\times10^{-3}$ for every $c$; and
  `test_the_incoherent_elastic_law_holds_between_its_energies`, the limits of step 6 at 16 places of every interval for
  four values of $W'$ from 0.05 to 3000 eV⁻¹.

**Every coherent evaluation.** For the 943 tapes of ENDF/B-VIII.1 and JEFF-4.0 with a coherent
part (737 coherent, 206 mixed), at their 3131 temperatures with a complete list, $E\sigma$ from
the written table equals the staircase of the evaluation, read by an independent parser, with
no difference (measured 2026-12-22).

**Against the official OpenMC files.** For graphite in ENDF/B-VIII.1 (files processed with NJOY 2016.78) at 296 K and
600 K, on the edges both keep, the two agree within $7\times10^{-12}$ (measured 2026-10-11).

## Diagnostics

{py:func}`kika.hdf5.thermal_processing.processThermal` reports each temperature left out for an
incomplete list, with the number of values and of edges. A coherent table whose energy law is
not the histogram is reported when the tape is read.

## Implementation

- `kika.nuclear_data.model.thermal_scattering`: `CoherentElastic` and `IncoherentElastic`, the
  two cross-sections and $W'(T)$. The names and units of the forms are FUDGE's.
- `kika.hdf5.thermal_processing`: the Bragg table at each temperature and the incoherent law, as
  processed forms (`CoherentElasticXS`, `IncoherentElasticXS`).
- `kika.tsl.ace_writer`: the ACE table. `incoherent_elastic_table`, which computes
  {eq}`eq-thermal-scattering-bins` and {eq}`eq-thermal-scattering-bin-mean`, is translated
  from NJOY2016's THERMR (the `iel` branch of `thermr.f90`); the licence page has the notice
  ({doc}`/license`).

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §7.2 (elastic scattering).
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: THERMR (`coh`, `iel`) and ACER (thermal tables).
