# Writing photo-atomic tables

```{admonition} At a glance
:class: note
**Computes:** the photo-atomic ACE (A Compact ENDF) table of an element in the EPRDATA layout (photon interactions, atomic relaxation, Compton profiles and electron interactions), and OpenMC's photon file, from its ENDF-6 (Evaluated Nuclear Data File) evaluations.
**Applies to:** the photo-atomic (MF 23, MF 27), atomic-relaxation (MF 28) and electro-atomic (MF 23, MF 26) sublibraries of one element.
**Entry points:** {py:func}`kika.endf.process_photoatomic`, {py:meth}`kika.endf.PhotoatomicProcessing.write_ace`, {py:meth}`kika.endf.PhotoatomicProcessing.write_hdf5`, {py:func}`kika.ace.processing.photoatomic.photoatomicTable`.
**Status:** experimental — since 0.5.0 (OpenMC's file, the momenta added to the Compton profiles and the heating off a bound electron: not
yet in a release).
```

## Background

A photon transport code samples five interactions with atoms:

- coherent (Rayleigh) scattering;
- incoherent (Compton) scattering;
- photo-electric absorption, by subshell;
- pair production in the nuclear field and in the electron field.

Each interaction has a cross-section $\sigma(E)$ in MF 23 (ENDF-6 §23). The angular
distributions of the two scatterings come from the form factor $F(x)$ and the incoherent
scattering function $S(x)$ of MF 27 (§27). Here $x = \sin(\theta/2)/\lambda$, in Å$^{-1}$. A
photo-ionisation leaves a vacancy, and the atom relaxes by emitting X-rays and Auger
electrons, with the probabilities of MF 28 (§28). The electron sublibrary gives the
electrons' cross-sections and their secondary distributions (MF 23, MF 26). Compton
scattering on a bound electron is broadened by the electron's momentum, its Compton
profile $J(p_z)$, which ENDF does not carry. Every library takes the profiles from Biggs,
Mendelsohn and Mann (1975).

The EPRDATA layout (Hughes 2013, Hughes 2016; NXS(6) = 3, the layout of LANL's eprdata14
and eprdata25) holds all of this in one table. MCNP reads every block. OpenMC reads the
photon, Compton and relaxation blocks.

## What it computes

From the three evaluations of one element, one table with these blocks:

- **ESZG:** the energy grid and $\ln\sigma$ of incoherent, coherent, photo-electric and pair
  production.
- **JINC, JCOH:** $S(x)$; and $F(x)$ with its integral
  $I(x) = \int_0^{x^2} F(\sqrt u)^2/Z^2\,du$, from which the coherent angle is sampled.
- **JFLO:** the K- and L-shell fluorescence data of the older MCPLIB treatment.
- **LHNM:** the heating number, the mean energy deposited per collision.
- **LNEPS, LBEPS, LPIPS, LSWD, SWD:** per Compton shell, its electron number, binding
  energy, cumulative probability and profile.
- **SUBSH, SPHEL, RELO, XPROB:** the subshells, their photo-ionisation cross-sections and
  their relaxation transitions.
- **ESZE to SELAS:** the electron cross-sections, excitation and bremsstrahlung energy
  losses, elastic angular tables, ionisation and bremsstrahlung spectra, and the
  transport-corrected elastic cross-section.

The heating number at photon energy $E$ is

$$
H(E) = \frac{\sigma_{\mathrm{inc}}\,(E - \bar E_{\mathrm{inc}} - X_C) + \sigma_{\mathrm{pair}}\,(E - 2m_ec^2)
+ \sum_s \sigma_s\,(E - X_s)}{\sigma_{\mathrm{coh}} + \sigma_{\mathrm{inc}} + \sigma_{\mathrm{pair}} + \sigma_{\mathrm{pe}}},
$$ (eq-photoatomic-tables-heating)

with $\bar E_{\mathrm{inc}}$ the mean energy of the photon scattered by a bound electron, $\sigma_s$ the
photo-ionisation cross-section of subshell $s$, $X_s$ the mean x-ray energy the relaxation
cascade radiates from a vacancy in $s$, and $X_C(E)$ its mean after an incoherent
collision (see *Method*). Here $m_ec^2 = 510\,998.950\,69$ eV.

## Method

### Energy grid and cross-sections

1. Each MF 23 table loses a step at either end: a repeated first or last energy keeps only
   its inner copy.
2. The grid is the multiset union of every table's energies. A value repeated in any table
   (an absorption edge) is repeated in the grid. A table that starts or stops on a non-zero
   value inside the grid gets that energy repeated, so the opening is a step.
3. Each cross-section is evaluated lin-lin on the grid, the law every MF 23 table of
   ENDF/B-VIII.1 states:
   - it is zero outside the table;
   - at a repeated energy, the first copy holds the value below and the second the value
     above.
4. The photo-electric column is the sum of the subshell cross-sections and the pair column
   MT 515 + MT 517, not the evaluated MT 522 and MT 516.
5. **Log-log refinement.** MCNP and OpenMC interpolate every column log-log, while the
   evaluation is lin-lin. Every interval where a column read log-log misses its value by more
   than $10^{-3}$, at a quarter, half or three quarters of $\ln E$, gains a node where it
   misses most, until none does ({py:func}`kika.algebra.refine`). The columns checked are
   incoherent, coherent, pair, photo-electric and each subshell, against the lin-lin law, and
   the heating per collision and per atom, against {eq}`eq-photoatomic-tables-heating` at
   those energies. To choose the nodes, the free-electron part of the heating is read from
   200 energies per decade; the heating written is computed at
   every node. An interval a column opens from zero (the pair
   threshold) first gets a node at

   $$
   E = a + \sqrt{10^{-3}}\,(b - a),
   $$ (eq-photoatomic-tables-opening)

   since log-log cannot read a zero, and the transport's infinitesimal loses at most
   $10^{-3}$ of the interval's lin-lin area. Every node of step 2 is kept.

### Form factors

$S(x)$ is written as the evaluation tabulates it. $F(x)$ keeps every node of the evaluation
and gains the ones its integral needs. With $F$ linear in $x$ between the evaluation's nodes,

$$
I(x) = \frac{1}{Z^2}\int_0^x 2t\,F(t)^2\,dt
$$ (eq-photoatomic-tables-coherent)

is integrated exactly in each interval. A transport code draws $x^2$ by inverting $I$ between
nodes. An interval is split at the midpoint of $x^2$ until three readings of it hold within
$10^{-3}$:

- $I$ read linearly in $x^2$, at a quarter, half and three quarters of the interval;
- $I$ read log-log in $x^2$, at the same points;
- the first moment $\int x^2\,dI$ of the interval when $I$ is read linearly,
  $\Delta I\,(x_1^2 + x_2^2)/2$. The mean of $1 - \cos\theta$ goes as this moment, and it
  weighs the tail, where $I$ hardly changes. An interval that misses it by less than
  $10^{-7}$ of the moment accumulated up to it is accepted, and the notes count it.

### Relaxation

- **Normalisation.** A subshell's transition probabilities are normalised to one.
- **Order.** The radiative transitions are listed first, ordered by the subshell the
  vacancy moves to. The non-radiative ones follow, ordered by their two subshells.
- **Energy.** A transition's energy is the difference of binding energies:

  $$
  E_{i\to j} = E_i - E_j \;\;\text{(radiative)},\qquad E_{i\to jk} = E_i - E_j - E_k \;\;\text{(Auger)}.
  $$ (eq-photoatomic-tables-transition)

- **Cumulative probability.** XPROB holds the running sum of the probabilities, the last
  set to one.
- **Subshell arrays.** SUBSH holds each subshell's designator, electrons, binding energy,
  the cumulative electron fraction and its number of transitions.

### Heating numbers

- **Free electron.** Off a free electron at rest the mean energy of the scattered photon is

  $$
  \bar E_{\mathrm{free}} = \frac{\int E'\,f\,dE'}{\int f\,dE'},\qquad
  f(E') = S(x)\left(1 + \mu^2 + k\,k'(1-\mu)^2\right),
  $$ (eq-photoatomic-tables-incoherent)

  over $E' \in [E/(1+2k), E]$, with $k = E/m_ec^2$, $k' = E'/m_ec^2$,
  $\mu = 1 + 1/k - 1/k'$ and $x = c\,E\sqrt{(1-\mu)/2}$, $c = 10^{-10}e/(hc)$ in Å$^{-1}$/eV.
  $f$ is the Klein-Nishina $d\sigma/dE'$ up to a constant. The integral is taken in $x$
  over every interval of the $S$ table, each also cut at a geometric ladder of ratio 1.2,
  with 16-point Gauss-Legendre: $S$ is linear on each piece and the other factors are
  smooth.
- **Bound electron.** The transport samples a collision with an electron that is bound and
  moves (impulse approximation). At each angle, the subshell $i$ and the momentum $p_z$ have
  the density

  $$
  g_i(p_z\mid\mu) \propto N_i\,J_i(p_z)\,\frac{E'}{E},\qquad E' \le E - B_i,
  $$ (eq-photoatomic-tables-bound)

  with $N_i$ and $B_i$ the electrons and binding energy of the subshell and $E'(p_z, \mu)$ the
  root of

  $$
  \frac{p_z}{m_ec} = \frac{k' - k + k\,k'(1-\mu)}{\sqrt{k^2 + k'^2 - 2kk'\mu}}.
  $$ (eq-photoatomic-tables-doppler)

  The deposit $E - \bar E_{\mathrm{inc}} - X_C$ is the mean of $E - E' - X_i$ over
  this density and over the angles of the free electron. The integral has 64 Gauss-Legendre
  points in $\ln[1 + k(1-\mu)]$ and two in each interval of the profile, which ends where
  $E' = E - B_i$. Only its difference from the same integral for the free electron is
  used: divided by $E$, it is computed at 40 energies per decade, read between them linearly
  in $\ln E$, and added to $E - \bar E_{\mathrm{free}}$. Where no electron can lose its binding energy (below
  30 eV in every element of ENDF/B-VIII.1) the collision counts as free. An angle at which
  no electron can lose its binding energy is left out of the mean. Those angles have over
  $10^{-3}$ of the probability only below 80 eV (eight elements, H to U), where counting them
  as free would change the heating number by less than $10^{-10}$ (measured 2026-12-23).
- **Cascade x-rays.** With $p_t$ and $E_t$ the probability and energy of each
  transition that fills a vacancy in $s$,

  $$
  X_s = \sum_{t\ \mathrm{radiative}} p_t\,(E_t + X_j) + \sum_{t\ \mathrm{non\text{-}radiative}} p_t\,(X_j + X_k),
  $$ (eq-photoatomic-tables-cascade)

  where $j$ (and $k$) are the subshells the transition leaves a vacancy in.
  - A subshell with no transitions is filled without radiation: $X_s = 0$.
  - A radiative line of non-positive energy carries nothing.
- **Fluorescence block.** JFLO follows the MCPLIB fluorescence model of NJOY2016's `alax`,
  as dryad (NJOY3) writes it:
  K-shell lines above the K edge and, for Z > 30, L-shell lines above the mean L edge,
  weighted by the edge jumps of the photo-electric cross-section, with NFLO = 0, 2, 4, 5
  or 6 by Z. It is what a code without the relaxation data samples; the heating number
  does not use it.

### Compton shells

The profiles are those of Biggs, Mendelsohn and Mann (BMM below), up to 100 atomic units of
momentum, normalised: $p = J/\int J\,dp_z$, and the cumulative trapezoid
with its last value set to one. Each subshell of the evaluation is one Compton shell,
with the electron number and binding energy of the evaluation. Its profile is

- BMM's for its $n$, $l$ and $j$;
- BMM's for its $n$ and $l$ where they do not split by $j$ (Z < 36): 2p1/2 and 2p3/2
  carry the same profile;
- BMM's for the other $j$ where they give only that one (28 subshells in 25 elements, such
  as Pb 6p3/2, which carries the 6p1/2 profile).

BMM's configuration of Bk has no 6d electron, and the evaluation has one, shared by 6d3/2 and 6d5/2. Both carry the
6d3/2 profile of Cm, the nearest element with one, and the notes name it. A
BMM profile with no subshell in the evaluation is not used (Ir 6s1/2, Ce 5d3/2).

BMM give $J$ at 31 momenta, and a transport code reads it linearly between them. $J$ is convex over
most of the range, so that reading is too high between two momenta. Between the published values
kika takes $\ln J$ as a monotone cubic (Fritsch and Butland 1984) in $\ln(1 + p_z)$, even in $p_z$. From it:

- **ACE**: the 31 published values and 126 between them, at steps of $\ln(1 + 10\,p_z)$ of 0.05 at most.
- **OpenMC's file**: the 31 momenta, with values $J_i$ fitted by least squares so that the linear reading has the
  cumulative of the cubic. Each step down is at least half the published one, so the
  profile keeps falling to its last momentum (OpenMC stops on a tail that does not).

### Electron blocks

- **Grid and cross-sections.** The electron cross-sections go on their own union grid, the
  same way as the photon grid (steps 1-4), and are cut below 10 eV. Elastic scattering
  starts there, and a total below it would be incomplete. The columns are the total
  (MT 525 + 527 + 528 + the ionisation of every subshell), elastic at large angles (MT 525), bremsstrahlung (MT 527),
  excitation (MT 528), the sum of the ionisations and each subshell's. No
  node is added: MCNP 6.3.2 reads these tables lin-lin by default, the law of the
  evaluation.
- **Distributions.** Each tabulated distribution is normalised, with its cumulative last
  value set to one.
- **Energy losses.** The excitation and bremsstrahlung losses are $E - \bar E$ of the
  outgoing electron, on their own grids.
- **Transport-corrected elastic.** SELAS is $\overline{1-\mu}\,\sigma_{\mathrm{el}}$,
  where $\overline{1-\mu}$ is the exact mean of each lin-lin angular table, interpolated
  log-log in energy. It is followed by the total elastic MT 526.

### OpenMC's photon file

`write_hdf5` writes the photon and relaxation data above as `<Symbol>.h5`, the file of
OpenMC's `IncidentPhoton`. The grid, the cross-sections, the nodes of the form factor, the
transitions and the Compton shells are those of the ACE table. These things are particular
to it:

- The two pair productions (MT 515 and MT 517) stay apart, and the heating is written as
  the deposited energy times the cross-section, in eV b.
- A subshell starts on the upper side of its edge, the first energy where its cross-section
  is not zero. A subshell with no cross-section is not written, and one of exactly 1 b is
  written as the next number above it, because OpenMC marks "no cross-section" with the
  logarithm of 1.
- The anomalous scattering factors are written when the evaluation has them.
- The electro-atomic evaluation is not in it, because OpenMC transports no electrons.
- It carries the data of OpenMC's thick-target bremsstrahlung, which no evaluation gives:
  the cross-sections of Seltzer and Berger (1986) at 57 electron energies (the file
  `BREMX.DAT` of OpenMC, National Bureau of Standards, 1984), taken by a cubic spline in $\ln E$ to 200 energies from 1 keV to 1 GeV, and the
  electrons, ionisation energies and mean excitation energy of each element for the density
  effect. Both come from OpenMC's own files, except the mean excitation energies of
  einsteinium and fermium. OpenMC 0.16.0 has 65.1 eV and 64.2 eV for them, next to 966 eV
  for californium. kika writes the 980 eV and 994 eV of the Particle Data Group (2020).

OpenMC keeps one grid of electron momenta, one of electron energies and one of reduced
photon energies for the whole problem, and reads them from the first element it loads. A
file on other grids would be misread beside an official one. kika therefore writes the
same 31 momenta (with the fitted profiles of *Compton shells*), 200 electron energies and 30 reduced photon energies as OpenMC.

The file is read back, compared with what was meant, and checked against what OpenMC
assumes without checking (`kika.hdf5.contract.checkPhotonTree`).

## Conventions and choices

- **EPRDATA, not MCPLIB.**
  - NJOY2016's `acepho` writes the older MCPLIB layout: fixed form-factor grids, no
    subshells, no Compton profiles.
  - OpenMC refuses a table without subshells, and MCNP needs EPRDATA for detailed
    relaxation and electrons.
  - kika writes the layout of LANL's eprdata25 (NJOY3). Where its method differs, the
    bullets below say so.
- **All three evaluations are required.** An EPRDATA table is photons, relaxation and
  electrons together. A table with the electron blocks missing is not produced: MCNP would
  read NXS(6) = 3 and expect them.
- **The grid reads log-log within the tolerance.** eprdata25 writes the evaluation's
  lin-lin nodes alone. Between them, the log-log reading of the transport codes misses the
  coherent cross-section by up to 51 % (Li between 1 and 2 eV) and by more than $10^{-3}$ in all 100 elements, and the
  photo-electric one in one interval below 10 eV of two elements (67 % in Ag). The other cross-sections read either way within
  $10^{-3}$ (measured 2026-12-24). The
  refinement costs 141 to 298 points per element (a median of 1.8 % of the grid, 13 % in
  hydrogen; measured 2026-12-23).
- **Transition energies from the binding energies.**
  - MF 28's ETR do not conserve energy with the binding energies of the same file (Fe
    K → L2: 6349.85 eV against 7117 − 726 = 6391 eV).
  - GNDS has no node for them.
  - eprdata25 recomputes them, and kika does the same.
  - Where the binding energies make a transition's energy zero or negative (117
    transitions in 41 elements of ENDF/B-VIII.1, three of them radiative), it is written as it comes out, and the
    run notes the count.
- **The heating counts the collision that is sampled.** The heating number is the
  track-length estimate of the energy the transport deposits collision by collision, so the
  two must agree.
  - OpenMC 0.16.0 accepts the scattered energy with probability $E'/E$ (`compton_doppler`).
    MCNP5 accepts it with $E'/(E - B_i)$ (Sood and White 2004). The two change the heating
    number of kika's tables by less than $5\cdot10^{-4}$. kika takes OpenMC's.
  - Both require the loss to exceed the binding energy. NJOY and FUDGE use the free electron
    in the heating number. That differs from the sampled deposit by up to $1.3\cdot10^{-2}$ in
    hydrogen (6 keV) and by 2 to $3\cdot10^{-3}$ in heavier elements.
- **The mean off a free electron is integrated exactly.** eprdata25 uses an adaptive Gauss-Lobatto
  quadrature at $10^{-8}$. Where the heating number is $E - \bar E$ of nearly equal terms,
  that leaves up to $2.4\cdot10^{-4}$ relative error in $H$, and one negative heating
  number (Ce, 5.7 eV). kika's piecewise Gauss-Legendre agrees with an adaptive reference
  to $10^{-9}$.
- **Compton shells are the evaluation's subshells.**
  - OpenMC finds the subshell that relaxes after a Compton collision by its binding energy
    (`src/photon.cpp`, 0.16.0). A shell with the mean binding energy of two subshells
    matches neither, and its vacancy is not relaxed: 12 of iron's 26 electrons.
  - BMM omits one $j$-component of an open shell in 25 elements (two in Pa, U and Np).
  - Bk's 6d electron borrows Cm's profile because the codes normalise the electron numbers
    of a table to their sum. Left out, its collisions would go to the other shells, whose
    profiles are much wider.
  - eprdata25 writes the shell arrays from the evaluation's subshells and the profiles
    from BMM's list, so in those elements LNEPS, LBEPS and LPIPS are out of step with the
    profiles and with NXS(5). For example, Pb reads LBEPS(1) = 1.33 MeV and its electrons
    sum to 80.67.
  - kika repeats a profile where two subshells share it, so the arrays and the profiles
    always correspond. LANL's tables have fewer Compton shells than subshells (7 against 10
    in iron); a table of kika with one per subshell has not been run in MCNP.
- **A Compton profile is written for the code that reads it.**
  - dryad, eprdata25 and OpenMC's own files carry the 31 published values. Read linearly, the
    cumulative of a hydrogenic 1s profile is off by up to $2.1\cdot10^{-2}$ and its mean momentum by 5.8 %.
  - With the momenta kika adds they are $6.1\cdot10^{-4}$ and $1.1\cdot10^{-3}$. MCNP5 takes $J$ as constant from each
    momentum on (Sood and White 2004), and its cumulative is then off by $7.8\cdot10^{-4}$.
    That routine is the one published; what MCNP 6.3 does has not been checked.
  - The added momenta cannot go in OpenMC's file. OpenMC reads the momenta of the first element for
    every other one, without checking them. The fitted values leave
    $2.5\cdot10^{-3}$ and $1.6\cdot10^{-3}$. They are not the published ones: they serve a linear reading only,
    and in the reading of MCNP5 they would be off by $3.3\cdot10^{-2}$.
- **The europium (Z = 63) profile is the paper's.** NJOY3's transcription of BMM reads the 2p1/2 value
  at $p_z = 30$ a.u. as `4.61-03`, which C++ evaluates as 1.61. The paper's value is
  $4.61\cdot10^{-3}$.
- **The heating number follows the relaxation cascade, not NJOY's fluorescence model.**
  - NJOY's model subtracts an average fluorescence energy from the whole photo-electric
    cross-section. Above the K edge, for Z > 30, NJOY 2016.78 subtracts the K and the L
    lines (`acepa.f90`, `alax`). eprdata25 subtracts the L lines only.
  - The transport samples the whole cascade from the subshell that was ionised, and
    follows the x-rays it emits. A heating number that also counts their energy as
    deposited counts it twice, wherever a collision tally uses it.
  - In lead at 100 keV (ENDF/B-VIII.1, 2026-12-23), eprdata25's number is 91 keV per
    collision against 36 keV with the cascade ({numref}`fig-photoatomic-heating`).
  - Vacancies the evaluation gives no transitions for are filled locally, with no
    radiation. A code may emit a photon there instead (OpenMC does), and that is the
    residual left in *Validation*.
- **The coherent integral is exact, on nodes that hold for both readers.**
  - OpenMC 0.16.0 inverts $I$ linearly in $x^2$ (`src/photon.cpp`). The MCNP 6.3.2 manual
    calls its default "logarithmic inversion or log-log" and gives no formula: kika takes it
    as $\ln I$ linear in $\ln x^2$.
  - Read linearly on the evaluation's nodes, as in eprdata25, the cumulative of the cosine is
    off by up to $1.7\cdot10^{-3}$ and the mean of $1 - \cos\theta$ by up to
    $1.6\cdot10^{-3}$ (ENDF/B-VIII.1, 100 elements, 1 keV to 10 MeV, 2026-12-23). With the
    added nodes (a median of 15 per element, 23 at most), they are $9.4\cdot10^{-4}$ and
    $8.6\cdot10^{-4}$.
  - A tighter test on $I$ alone does not bound the mean: at $5\cdot10^{-4}$ it leaves seven
    elements above $10^{-3}$.

```{figure} ../../../_static/methods/photoatomic_heating.*
:name: fig-photoatomic-heating
:width: 100%

Heating number of lead over the photon energy (ENDF/B-VIII.1), from kika and from LANL's eprdata25. Look just above
the K edge, at 88 keV: the K x-rays carry most of the energy away, and the transport follows them. Above 5 MeV the
two agree.
```

## Limits and failure modes

- An ACE table of kika converted with OpenMC's own Python keeps its 157 Compton momenta. In one problem with elements from another
  library, OpenMC reads every profile on the momenta of the first element, with no message or stopping at a tail it
  does not accept. The file kika writes for OpenMC does not have this problem.
- {py:func}`~kika.endf.process_photoatomic` raises `ValueError`:
  - when an evaluation is missing;
  - when one is not the sublibrary it should be (photo-atomic NSUB 3, relaxation NSUB 6,
    electro-atomic NSUB 113);
  - when the three are not of one element.
- The table builder refuses:
  - a photon or electron cross-section whose law is not lin-lin;
  - a negative density in a Compton profile or in an electron distribution;
  - a relaxation evaluation that does not carry exactly one element;
  - relaxation subshells that are not the photo-ionisation subshells;
  - a transition leaving a vacancy in a subshell with no binding energy;
  - an element, or a subshell whose $n$ and $l$, BMM do not tabulate, other than Bk 6d;
  - a grid that would need more nodes than the refinement allows
    ({py:class}`~kika.algebra.RefinementError`).
- {py:meth}`~kika.endf.PhotoatomicProcessing.write_ace` raises
  {py:class}`~kika.endf.ProcessingOutputError` with `ace-table-exists` when the `xsdir`
  already names the table (unless `replace=True`; the table file has then been written and
  only the `xsdir` is unchanged), and with `ace-failed` otherwise.
  {py:meth}`~kika.endf.PhotoatomicProcessing.write_hdf5` raises it with `hdf5-failed`.
- The electro-atomic evaluation has to be an ENDF tape. kika does not read the mean energy of
  the outgoing electron from GNDS (Generalized Nuclear Database Structure), and the electron
  blocks need it: a `ValueError` says so. The other two may come from either format.

## Validation

- **Union grid and steps.** A repeated edge, a table opening on a step, and lin-lin
  values between nodes
  (`kika/ace/tests/test_photoatomic_tables.py::test_union_repeats_edges_and_opens_tables_on_steps`).
- **Log-log refinement.** The refined grid reads log-log within $10^{-3}$ of the lin-lin
  data, keeping every node (`::test_the_grid_reads_log_log_within_the_tolerance`), and a
  computed column, as the heating is, within the same tolerance
  (`::test_a_computed_column_enters_the_grid_test`).
- **Free electron.** The incoherent mean equals an adaptive quadrature to $10^{-9}$
  relative in $E - \bar E$ (`::test_incoherent_mean_agrees_with_an_adaptive_quadrature`).
- **Bound electron.** The deposit equals the mean of some $6\times10^5$ sampled collisions within four
  standard errors
  (`kika/ace/tests/test_photoatomic_incoherent.py::test_the_mean_is_that_of_sampled_collisions`),
  and the scattered energy satisfies {eq}`eq-photoatomic-tables-doppler`
  (`::test_the_scattered_energy_is_the_one_of_the_stated_momentum`).
- **Coherent form factor.** The integral is exact at every node
  (`kika/ace/tests/test_photoatomic_coherent.py::test_the_integral_is_exact_and_every_node_is_kept`),
  and both readings and the mean of $1 - \cos\theta$ hold within $10^{-3}$
  (`::test_a_reader_gets_the_integral_within_the_tolerance`,
  `::test_the_mean_of_one_minus_the_cosine_is_kept`).
- **Cascade.** The x-ray energy of a cascade equals the one worked out by hand
  (`kika/ace/tests/test_photoatomic_tables.py::test_cascade_xray_energy_by_hand`).
- **Compton shells.** The matching rules
  (`kika/ace/tests/test_photoatomic_tables.py::test_compton_shells_are_the_subshells_and_share_a_profile_without_j`,
  `::test_a_subshell_without_its_own_profile_takes_the_other_j`,
  `::test_berkelium_takes_the_6d_profile_of_curium_and_says_so`,
  `::test_a_subshell_nobody_tabulates_is_refused`,
  `::test_compton_shells_drop_a_profile_the_evaluation_lacks`,
  `::test_europium_profile_has_the_paper_value`).
- **Compton profiles.** The figures of *Conventions and choices*, over seven hydrogenic profiles of scale 1 to 82
  atomic units (`kika/ace/tests/test_photoatomic_profiles.py::test_the_filled_profile_holds_in_both_readings`,
  `::test_the_fitted_values_hold_in_the_linear_reading`), and the published values
  kept (`::test_the_published_values_are_kept_and_no_profile_rises`).
- **OpenMC's photon file.** Its contents and its checks
  (`kika/hdf5/tests/test_photon_file.py::test_the_cross_sections_are_those_of_the_ace_table`,
  `::test_the_file_is_written_indexed_and_keeps_the_contract`).
- **Entry point.** On ENDF/B-VIII.1 hydrogen: the table is written with its `xsdir` line
  and reads back with every block, electrons included; a repeated name is refused; all
  three evaluations are required (`kika/processing/tests/test_process_photoatomic.py`).
- **Against LANL's eprdata25.** Same ENDF/B-VIII.1 input, all 100 elements, on
  eprdata25's nodes (measured 2026-12-23), largest relative difference:
  - energies, ESZG and SPHEL: $5\cdot10^{-12}$ (the 13 printed digits);
  - $S(x)$ and $F(x)$: equal. The integral $I$ differs, since eprdata25 takes it by the
    trapezoid in $x^2$;
  - JFLO, binding energies, transition energies and probabilities: $5\cdot10^{-13}$;
  - each Compton profile eprdata25 lists, over its value at rest, against the nearest of kika's at the published momenta: $10^{-12}$,
    except cerium, where it lists one that belongs to no subshell of the evaluation, and
    europium, where it carries the misprint above;
  - electron blocks: 2 736 460 words, none off by more than $10^{-12}$, except in Ni and Ag,
    whose tables have another length: a subshell opens there on a non-zero value inside the
    grid, kika keeps the step and eprdata25 ramps from the 10 eV cut;
  - heating numbers below the first subshell that radiates, with the free electron's mean in
    both: 70 911 of 71 022 points within $10^{-6}$. The largest differences are in cerium
    (3.4, at the negative number of eprdata25) and helium ($2.4\cdot10^{-4}$). Above that energy the
    two differ by the cascade, and everywhere by the binding of the electron (see
    *Conventions and choices*).

  The tests enforce this on hydrogen
  (`kika/processing/tests/test_process_photoatomic.py::test_hydrogen_agrees_with_eprdata25`),
  iron and lead (`test_photoatomic_tables.py::test_blocks_agree_with_eprdata25`), and the
  electron blocks of iron and lead
  (`kika/ace/tests/test_photoatomic_electrons.py`), when eprdata25 is present.
- **Heating against OpenMC's analogue heating.** OpenMC 0.16.0, LED electrons, a point source
  in a sphere of three mean free paths of water, iron or lead, at 5 keV (iron) and 20 keV,
  100 keV, 1 MeV and 10 MeV, $2\cdot10^5$ photons ($5\cdot10^4$ at 10 MeV); the track-length
  sum of $\phi\,\Sigma_t H$ against the analogue energy deposition (measured 2026-10-20):
  - kika's number: within 2.8 % in every case and within $2.5\sigma$ in 8 of 13; NJOY's
    model: +71 % (lead, 100 keV) and +5.9 % (lead, 1 MeV);
  - what is left (iron 5 keV +1.3 %, water 20-100 keV +0.4 %, lead 20 keV +2.8 % and
    100 keV +0.9 %) is
    OpenMC's photon at the binding energy for a vacancy with no transitions: a number that
    removes it too agrees within $2.1\sigma$ there;
  - at 10 MeV, with $2\cdot10^5$ (water) and $4\cdot10^5$ (iron, lead) photons and the
    heating split by reaction and by incident energy: water $-0.34$ %, iron $+0.13$ %, lead
    $+0.12$ %, every split within $1.8\sigma$, and the reaction rates of the first collisions
    equal to OpenMC's to $10^{-7}$ (measured 2026-10-20).
- **kika's tables against eprdata25 in OpenMC.** Same runs, leaving-photon spectrum:
  $\chi^2/\nu$ between 0.25 and 1.63 (p ≥ 0.19) in all 13 cases. With thick-target
  bremsstrahlung (TTB) electrons instead, the same 13 cases (measured 2026-10-20): water and iron
  give the same histories as eprdata25, bit for bit; lead gives $\chi^2/\nu$ between 0.14 and
  0.76 (p ≥ 0.97) and analogue heating within $0.3\sigma$, and its flux differs ($-8.1\sigma$ at
  1 MeV) because eprdata25's Compton arrays are out of step there (see *Conventions and
  choices*), as with LED. TODO: these runs used one Compton shell per BMM profile, the 31 published momenta and the
  heating number of a free electron; repeat them.
  Under TTB the sum of $\phi\,\Sigma_t H$ exceeds the analogue heating at 10 MeV (+1.7 %
  water, +7.5 % iron, +19 % lead) for every heating number, OpenMC's own included: TTB
  emits the bremsstrahlung as photons that can leave, where $H$ deposits it locally.
- **ENDF evaluations through the model.** The ENDF/B-VIII.1 photoat, atomic_relax and
  electrons tapes (100 each) are read into the model and written back byte for byte
  (`kika/endf/model_adapter/tests/test_photoatomic_model.py`,
  `test_electroatomic_model.py`).
- **Cost.** The 100 elements take 570 s of processor time, 1.3 to 8.9 s each, electrons included
  (measured 2026-12-24, Core i9-11900K).

## Diagnostics

{py:attr}`kika.endf.PhotoatomicProcessing.notes` lists:

- each subshell that carries the profile of the other $j$ ("subshell 6p3/2 has no BMM
  profile of its own; it carries that of 6p1/2");
- each BMM shell no subshell uses;
- the energy below which the heating counts a free electron;
- the intervals of the coherent form factor accepted by the floor of their moment;
- the number of relaxation transitions whose energy from the binding energies is not
  positive.

None of these changes the cross-sections. The Compton entries say which profile stands
for which electrons.

## Implementation

- {py:mod}`kika.ace.processing.photoatomic.tables`: grid, cross-sections, form factors,
  relaxation, fluorescence and heating numbers, Compton shells, and the header
  ({py:func}`~kika.ace.processing.photoatomic.photoatomicData`). The fluorescence data
  (`_fluorescence`, `_edgeRatio`, `_isClose`) are adapted from
  `createFluorescenceDataBlock.hpp` of dryad (NJOY3); the licence page has its notice.
- {py:mod}`kika.ace.processing.photoatomic.compton`: the BMM table, its matching to the
  subshells and the two ways of writing a profile. The data file is `data/bmm_compton_profiles.npz`, regenerated from NJOY3's
  transcription by `data/make_bmm_table.py`.
- `kika/ace/processing/photoatomic/coherent.py`: the integral of the form factor and
  its nodes.
- `kika/ace/processing/photoatomic/incoherent.py`: the deposit off a bound electron,
  whose sampled collision follows OpenMC's `compton_doppler`.
- {py:mod}`kika.ace.processing.photoatomic.electrons`: the electron blocks. What
  they hold and their order are adapted from the `write/electroatomic` headers of dryad.
- `kika/ace/processing/photoatomic/process.py`: the entry point and writing.
- `kika/ace/encoders/photoatomic.py`: the layout ({doc}`../formats/ace`).
- `kika/hdf5/photon_encode.py`: OpenMC's photon file. Its bremsstrahlung is adapted from
  OpenMC 0.16.0 (`IncidentPhoton._add_bremsstrahlung`), and `kika/hdf5/data/electron_data.npz`
  repackages OpenMC's `BREMX.DAT` and `density_effect.h5` (`make_electron_data.py`).
- `kika/endf/model_adapter/photoatomic.py` and `kika/gnds/photoatomic.py`: the three
  sublibraries in the model.

## References

- F. Biggs, L. B. Mendelsohn and J. B. Mann, "Hartree-Fock Compton profiles for the
  elements", *Atomic Data and Nuclear Data Tables* 16, 201-309 (1975).
- F. N. Fritsch and J. Butland, "A method for constructing local monotone piecewise cubic
  interpolants", *SIAM Journal on Scientific and Statistical Computing* 5, 300-304 (1984).
- H. G. Hughes, *An Electron/Photon/Relaxation Data Library for MCNP6*, LA-UR-13-27377,
  Los Alamos National Laboratory (2013).
- H. G. Hughes, *Improvements in Electron-Photon-Relaxation Data for MCNP6*, LA-UR-16-20840,
  Los Alamos National Laboratory (2016).
- A. Sood and M. C. White, *Doppler Energy Broadening for Incoherent Scattering in MCNP5,
  Part II*, LA-UR-04-0488, Los Alamos National Laboratory (2004).
- S. M. Seltzer and M. J. Berger, "Bremsstrahlung energy spectra from electrons with kinetic
  energy 1 keV-10 GeV incident on screened nuclei and orbital electrons of neutral atoms with
  Z = 1-100", *Atomic Data and Nuclear Data Tables* 35, 345-418 (1986).
- *MCNP Code Version 6.3.2 Theory & User Manual*, LA-UR-26-23119, Los Alamos National
  Laboratory (2026).
- OpenMC 0.16.0, `src/photon.cpp`: <https://github.com/openmc-dev/openmc>.
- W. Haeck and M. Lively, *Release of eprdata25: ENDF/B-VIII.1-Based ACE Data Files for
  Photo- and Electro-atomic Transport*, LA-UR-26-27338, Los Alamos National Laboratory (2026).
- Particle Data Group, *Atomic and Nuclear Properties of Materials* (2020):
  <https://pdg.web.cern.ch/pdg/2020/AtomicNuclearProperties/>.
- ENDF-6 Formats Manual, CSEWG Document ENDF-102, BNL-203218-2018-INRE (2018): §23, §26,
  §27, §28.
