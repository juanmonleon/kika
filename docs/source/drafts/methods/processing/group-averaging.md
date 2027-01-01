# Averaging an evaluation over energy groups

```{admonition} At a glance
:class: note
**Computes:** the flux-weighted averages of an evaluation over any group structure (cross-sections, heating
and damage, neutrons per fission, the spectrum of every emitted particle in bands of outgoing energy and the
Legendre coefficients of its emission cosine), and the averages with which two pointwise curves are compared.

**Applies to:** an evaluation in the canonical model (from an ENDF or a GNDS file) with its cross-sections at one
temperature: MF 1, 3, 4, 5, 6, 12, 13, 14 and 15, for incident neutrons, photons or charged particles; and any table with
interpolation laws 1 to 5.

**Entry points:** {py:meth}`kika.endf.EndfProcessing.group_averages`, {py:class}`kika.endf.group_averages.GroupAverages`, {py:class}`kika.processing.groups.Weight`,
{py:func}`kika.processing.groups.cross_section_groups`;
{py:func}`kika.processing.group_averaging.resonance_group_average` and
{py:func}`kika.processing.group_averaging.resonance_window_average` for comparing curves.

**Status:** experimental — not yet in a release (after 0.6.0). The averages for comparing curves are stable: per group since
0.2.0, in a window since 0.5.0.
```

## Background

A deterministic calculation, a sensitivity profile or a covariance matrix on groups works with
one value per interval of energy. The value that keeps a reaction rate is the average over
the group with the flux $\phi(E)$ as weight, and the flux of the problem is not known in advance: a shape
is assumed. Figure 1 shows, on the left, what an average keeps of a resonance and what it loses.

What is averaged here is one value per group and quantity, at infinite dilution: the flux is the one given,
the same for every reaction. Self-shielded averages, whose flux dips where the total cross-section peaks, and matrices of transfer between groups
are other calculations. The definitions follow the multigroup form of the transport equation, as in the GROUPR chapter of
the NJOY manual (MacFarlane et al. 2017).

```{figure} ../../../_static/methods/group_averages.*
:name: fig-group-averaging

Left: the elastic cross-section of Fe-56 around its 27.7 keV resonance and its averages. With 33
groups the resonance and the minimum next to it end in different groups, and each average is far from most
of the curve it stands for. Right: the neutrons of Be-9(n,2n) in bands of 0.2 MeV, for three incident groups. The
height is the probability of the band over its width, and the bands of one incident group add up to 1.
```

The right panel shows the other kind of average, a spectrum for each incident group.

## What it computes

Groups are bounded by $E_0 < E_1 < \dots < E_G$ (eV). For a cross-section, heating (MT 301) or damage (MT 444),

$$
\bar\sigma_g = \frac{\int_g \phi\,\sigma\,dE}{\int_g \phi\,dE}.
$$ (eq-group-averaging-section)

Everything that belongs to a reaction is averaged over its **reaction rate**, $\phi\,\sigma$, so that
the product of the group values is the rate of what is produced:

$$
\bar\nu_g = \frac{\int_g \phi\,\sigma_f\,\bar\nu\,dE}{\int_g \phi\,\sigma_f\,dE},
\qquad
\bar a_{\ell,g} = \frac{\int_g \phi\,\sigma\,a_\ell\,dE}{\int_g \phi\,\sigma\,dE},
$$ (eq-group-averaging-rate)

and for a particle with multiplicity $y(E)$ and spectrum $p(E'|E)$, its probability in a band $b$ of outgoing energy,

$$
\bar p_{g,b} = \frac{\int_g \phi\,\sigma\,y \int_b p(E'|E)\,dE'\,dE}{\int_g \phi\,\sigma\,y\,dE}.
$$ (eq-group-averaging-spectrum)

The bands are those between the bounds given (the group structure, if none are), one below the first
and one above the last. When several products or partial laws give the same particle, numerator
and denominator add over them. The result holds the integrals, their errors and the state of
each group. The averages are their quotient, and the integral over the first group plus that over the second is the
integral over both, so a result can be joined into wider groups without going back to the evaluation.

### The flux

| Name | $\phi(E)$ | Parameters |
|---|---|---|
| constant | $1$ | |
| slowing down | $1/E$ | |
| Maxwellian | $E\,e^{-E/kT}$ | $T$ (K) |
| fission | $\sqrt{E}\,e^{-E/\theta}$ | $\theta$ (eV) |
| Watt | $e^{-E/a}\sinh\sqrt{bE}$ | $a$ (eV), $b$ (1/eV) |
| fusion peak | $e^{-(E-E_c)^2/2w^2}$ | centre and standard deviation (eV) |
| joined | several of the above, each on its own range, with the amplitudes that make the flux continuous or those given | the energies that separate them |
| table | the values given, under any interpolation law, per unit energy or per unit lethargy | |

The shapes with an exponential are zero where it falls below $e^{-690}$: above $690\,kT$, above $690\,\theta$, above
$a\,(\sqrt{690} + \frac12\sqrt{ab})^2$ for Watt, and further than $\sqrt{1380}\,w$ from the centre of the peak. A group
beyond that (above 17 eV for a Maxwellian at 293.6 K) has no flux and no average.

### Averages for comparing curves

In the resonance region two evaluations can differ by large factors point by point while
their reaction rates barely differ, because narrow peaks sit at slightly different energies.
`resonance_group_average` gives {eq}`eq-group-averaging-section` with $\phi = 1/E$ or 1, over the part of each group that the
table covers. `resonance_window_average` gives the same ratio over
$[E_c e^{-w/2},\, E_c e^{w/2}]$ at each energy $E_c$, for a lethargy width $w$.

## Method

**1. The reaction rate.** $\phi\,\sigma$ is integrated panel by panel between the points of $\sigma$, the bounds of the groups and
the energies on the scale of each feature of $\phi$, and kept as a measure that later integrals use
({doc}`../algebra/integrals-against-a-measure`, steps 1 and 2). Nothing is linearised: $\sigma$ is read
between its points by its own law (lin-lin in a processed evaluation) and $\phi$ is evaluated.

**2. Multiplicities and $\nu$.** The table of $y$ or $\nu$, under its own interpolation law, is one more factor of
the measure. A polynomial (LNU=1) of degree 1 is a straight line. A product that the evaluation states once per range of
incident energy counts only in its range.

**3. Spectra that are tables.** Every table is integrated over the bands under its own interpolation law and divided by its total,
so the probabilities of each incident energy add up to 1. Discrete lines at the head of a
table go to the band that holds them. A line on a bound goes to the band above, except on the last bound, where it goes to the
band below. Between incident energies:

- with law 1, 2 or 3 **at a fixed outgoing energy**, the band probabilities are read between the incident energies
  as the law says, and the integral is a matrix product (step 4 of the algebra page);
- by **unit base**, each band is integrated along the incident energy with the bounds moving inside both tables
  (step 6 of the algebra page).

A primary photon has the energy $E_\gamma + E\,A/(A+1)$. MF 12 and MF 13 give the binding energy $B$, from which the recoil is
taken, $E_\gamma = B - B^2/\big(2(A+1)\,m_n c^2\big)$. The line crosses each bound at one incident energy, and the incident group is cut there.

**4. Spectra that are formulas.** The Maxwellian fission, evaporation, Watt and Madland-Nix laws (MF 5, LF 7, 9, 11 and
12) are integrated over each band by quadrature in $\sqrt{E'}$, on
intervals no longer than $0.6\sqrt{c}$, 10 points each, and divided by the integral up to
$E - U$. Here $c$ is the smallest $\theta$ or $T_M$ of the section, or the smaller of $a$ and $1/b$ for Watt. The quadrature stops where the
exponential falls below $e^{-690}$. The Madland-Nix spectrum has a logarithm at the energy per nucleon $E_F$ of each fragment, so the
speeds $\sqrt{E_F}$ and $\sqrt{E_F} \pm \sqrt{c}\,4^{-k}$, $k = 0 \dots 11$, also bound an interval. The result is a smooth function of $E$ between the points of the parameters and the energies at which
$E-U$ crosses a bound, and is integrated against the measure between them. $E-U$ is formed from the start of the interval
and the distance past it, for next to the threshold a difference of the rounded energies would have no digits left.

In the phase space of $n$ bodies (MF 6 LAW 6), $E'/E'_{\max}$ follows a beta distribution with parameters $3/2$ and $3n/2 - 3$, whose
band integrals are incomplete beta functions, with

$$
E'_{\max} = \frac{A_t - A_p}{A_t}\left(\frac{A}{A+1}\,E + Q\right)
$$ (eq-group-averaging-phase-space)

for a neutron projectile, $A_t$ the total mass of the $n$ bodies and $A_p$ that of the product. A general evaporation
spectrum (LF 5) with a constant $\theta$ is a table.

**5. Joint distributions of energy and cosine.** MF 6 LAW 1 states the spectrum over all cosines directly (its $f_0$). LAW 7
states a spectrum at each cosine, and these are integrated over the cosine under the law between cosines. By unit base with a different range of energy at each cosine (LAW 7), every cosine is a table of its own, and they are added after
each is integrated.

**6. Legendre coefficients in the frame of the file.** Each incident energy of the file has its coefficients, divided by $a_0$. For a
distribution tabulated in the cosine they are integrals over it, by Gauss-Legendre quadrature between its points; a table that stops short of
$\pm1$ keeps its end value. The coefficients are read between incident energies by the file's law and
integrated against the reaction rate, again a matrix product.

**7. Legendre coefficients in the laboratory.** For a reaction with two products given in the centre of mass,

$$
a^\mathrm{LAB}_\ell(E) = \int_{-1}^{1} f(\mu_C, E)\,P_\ell(\mu_L)\, d\mu_C,
\qquad
\mu_L = \frac{1 + s\mu_C}{\sqrt{(1 + s\mu_C)^2 + s^2 (1 - \mu_C^2)\,(1 - \beta^2)}},
$$ (eq-group-averaging-lab)

with $\beta$ the speed of the centre of mass over that of light and $s$ the speed of the product in the centre of mass over that of the
centre of mass. The kinematics is relativistic. With $m$, $M$ and $m_p$ the rest energies of the projectile (0 for a photon), the target and the product,
$P = \sqrt{E(E + 2m)}$ and $W = \sqrt{(m + M)^2 + 2ME}$,

$$
\beta = \frac{P}{E + m + M}, \qquad s = \frac{\sqrt{T(T + 2 m_p)}}{(T + m_p)\,\beta}, \qquad
T = \frac{K\,(K + 2 m_r)}{2W}, \qquad K = \frac{2M(E - E_t)}{W + m + M - Q},
$$ (eq-group-averaging-gamma)

where $K$ is the kinetic energy of the two products in the centre of mass, $T$ that of the product, $m_r = m + M - m_p - Q$ the rest energy
of the residual nucleus and $E_t = -Q\,(2m + 2M - Q)/2M$ the threshold. The conversion is done at every energy of the
integral, not at the energies of the file, because $s$ changes between them. The energies $E_t$ and that at which $s=1$, $E = -Q\,(2 (m + M - m_p) - Q)/2(M - m_p)$, are cuts. The integral over the cosine has
$\lfloor (n + \ell_{\max})/2 \rfloor + 10$ Gauss-Legendre points, $n$ the highest order of the file, on each interval between the points of a table and
between the cosines $-1 + 2\cdot4^{-k}$, $k = 0 \dots 16$, because the change of frame of equal masses is not smooth at $-1$. The tolerance of these integrals is $2\cdot10^{-10}$ of the
reaction rate, the same for all orders.

**8. What the evaluation states.** The products of a reaction are those that kika writes for a transport code
({doc}`tabulation`, {doc}`photon-production`): the products of MF 6, the photons of MF 12 to 15, the cascade of a level where the file gives none, the spectra of delayed neutrons by family. A photon production of MF 13
is averaged against $\phi$ alone, since it already holds the cross-section.

## Conventions and choices

- **Every factor is integrated as the file states it.** The alternative is to make them simpler first, and it costs digits. GROUPR takes
  the product $\sigma\phi$ as a straight line between points (MacFarlane et al. 2017); FUDGE takes the flux as a lin-lin table, linearised to a tolerance
  beforehand (Mattoon et al. 2023); FRENDY adds $\sigma\phi$ at the middle of the cells of an ultra-fine grid (its source). An exact integral has no tolerance for the
  user to choose, and it is also the cheapest here: linearising the band probabilities to $10^{-6}$ would take from 1000 to 14 000 incident energies per
  section (175 groups, sections of MF 6 of Cl-35, Fe-56, I-127 and Au-197, measured 2026-12-26). The difference shows in groups with few points, with a threshold or with a steep flux.
- **A group with a threshold is divided by the flux of the whole group.** Below a table that starts
  at zero the cross-section is zero. The average times the flux of the group is then the reaction rate. An average over the open part only would be larger, and right only with the flux of that part.
- **Where there are no data there is no average.** If a table ends inside a group, or starts there with a value that is not zero, the
  integral is given with the state `PARTIAL_DATA` and the average is `NaN`. A zero would look like a datum. A part without data
  of up to $10^{-9}$ of the flux of the group (a last energy one rounding short of the bound) does not count.
- **A bound within $10^{-6}$ of an end of the evaluation (relative) is that end.** A structure converted from MeV or read in single precision misses 20 MeV by about $10^{-7}$ of it, and
  its last group would have no average. `rounded` says which bounds were taken as an end.
- **The averages for comparing curves divide by the covered part**, because what they compare are two curves where both exist.
  They are not group constants.
- **A Maxwellian is a flux**, $E\,e^{-E/kT}$. The density of neutrons, $\sqrt E\,e^{-E/kT}$, is the
  weight of an average velocity, and makes the thermal average of a $1/v$ cross-section larger by 27 % ($4/\pi$) over the
  whole Maxwellian.
- **Spectra are in the frame in which the evaluation gives the energies.** Taking an energy from the centre of mass to
  the laboratory mixes it with the cosine, which is a transfer matrix. The frame is an attribute of
  the result, and products of one particle in different frames are refused.
- **Spectra are not renormalised.** What falls outside the bounds has its own two bands. FUDGE scales the rows
  of its matrices to match the cross-section.
- **The spectrum of a group is averaged over the group.** The matrices of GROUPR do the same. Its shortcut for the fission spectrum (MFD 5) and
  ERRORR take one spectrum for all incident groups, which is the same only where the spectrum does not depend on the incident energy.
- **Interpolation between incident energies.** Law 2 is linear at a fixed outgoing energy in MF 5, in MF 15 and for the photons of MF 6, as the format
  states it, and by unit base for the particles and residuals of MF 6, whose range follows
  the kinematics. Laws 12 and 22 are read by unit base, and 11 and 21 (corresponding points of histograms) as law 1. For cosines, whose range is the same at every energy, unit base is the linear law.
- **The change of frame is relativistic.** In eleven evaluations of the three libraries, Newtonian kinematics moves a coefficient of
  elastic scattering or of a level by up to $10^{-3}$ below 20 MeV and $6\cdot10^{-3}$ up to 200 MeV. NJOY's GROUPR takes the Newtonian formula, and
  FUDGE's Merced has both, with the Newtonian one by default.
- **The change of frame comes before the average.** Converting the average with the speed ratio of one
  energy is a different number: $a_2$ of MT 51 of Fe-56 (ENDF/B-VIII.1, flux $1/E$) in the group of its threshold is 0.139, and
  that shortcut is off by 0.037 (measured 2026-12-26).

## Limits and failure modes

**Refused because the average does not exist or is not supported** (`ValueError`, with the reaction and the particle):

- the spectrum of a reaction with two products, or of its residual, whose energy follows from the cosine;
- the Legendre coefficients of a particle whose cosine is not given apart from its energy, or of one that several products of the reaction emit;
- a change of frame other than from the centre of mass to the laboratory for a massive product of a reaction with two;
- products of one particle in different frames;
- laws between incident energies other than 1, 2, 3, 11, 12, 21 and 22, and in MF 6 other than 2, 12 and 22; between outgoing energies of MF 6 LAW 1, more than one law;
- in MF 6 LAW 7, a law between cosines other than 1 or 2, or spectra of different ranges in a table that does not use unit base;
- LF 5 with a $\theta$ that depends on the energy or cut by $E - U$; a parameter $\theta$, $a$, $b$ or $T_M$ that is not positive;
- an incident energy at which particles are produced and the tables have no probability;
- a multiplicity given by a polynomial of degree 2 or more.

**Refused in what is asked for** (`ValueError`): a structure with fewer than two energies, that does not increase or that has a negative one; $1/E$, fission, Watt
or a table per unit lethargy with a structure that starts at 0; a tabulated flux that does not cover the structure, has a negative value or is zero everywhere;
a parameter of a flux that is not positive; joined fluxes that are tables or that are zero where they meet; joining groups or bands at an
energy that is not one of their bounds. A flux that is not a `Weight` is a `TypeError`: any other shape goes in as a table. A
reaction, a particle or a $\bar\nu$ that the evaluation does not have is a `KeyError`.

Every result is checked as it is made, and a failed check is an `ArithmeticError` (see *Diagnostics*).
A negative probability in a table is taken as zero and counted (`clipped`). A negative multiplicity is kept.

The averages for comparing curves refuse (`ValueError`) arrays of different shape, fewer than two points, energies that decrease, bounds that do not increase, a
width or a centre that is not positive, a first energy that is not positive with the weight $1/E$, and any other weight. A group that the table does not reach is `NaN`.

## Validation

**Against quadrature that shares no code with it** (`kika/processing/groups/tests/`): every closed flux with a cross-section, to $10^{-10}$
(`test_integrals.py::test_closed_weights`), $\bar\nu$ and thresholds
(`::test_a_multiplicity_conserves_the_production`, `::test_a_threshold_divides_by_the_whole_group`); spectra under each law
between incident energies, by unit base, with lines, from formulas and from phase space, to $2\cdot10^{-9}$ or better
(`test_spectra.py::test_tables_at_a_fixed_outgoing_energy`, `::test_tables_by_unit_base`, `::test_a_formula_with_a_threshold`,
`::test_phase_space`), and in bands of a few eV above a threshold in the MeV, to $10^{-8}$ (`::test_bands_of_a_few_ev_above_a_threshold_in_the_mev`);
coefficients in the frame of the file, to $10^{-9}$ (`test_angular.py::test_in_the_frame_of_the_file`), and in the laboratory, to $2\cdot10^{-8}$, for
elastic scattering (hydrogen included), a level and an exothermic reaction with a product of mass 2, up to 150 MeV, with the cosine
from the momenta of the two products in 40 digits (`::test_in_the_laboratory`). With an incident photon the cosines agree with those momenta to $10^{-12}$ (`::test_a_photon_as_projectile`).

**Against the tables kika writes for transport**: the cumulative spectra at single incident energies of six small tapes, within
$2\cdot10^{-3}$, the tables themselves being made to $10^{-3}$ (`kika/endf/tests/test_group_averages.py::test_spectra_agree_with_the_transport_tables`).

**Against other codes** (measured 2026-12-26). Ten evaluations (H-1, Be-9, Cl-35, Fe-56, U-235 and U-238 of ENDF/B-VIII.1, Fe-56 and Pu-240 of JEFF-4.0, I-127 and Au-197 of JENDL-5), every
code with the same pointwise cross-sections of kika at 293.6 K, flux $1/E$. The reference is the closed-form
integral of every panel, added with exact summation, and the numbers are the largest relative differences of the integral over the flux of
the group, for groups above $10^{-9}$ b:

| Code | 175 groups (VITAMIN-J) | 1968 groups (ECCO) |
|---|---|---|
| kika | $5.3\cdot10^{-15}$ | $8.9\cdot10^{-16}$ |
| FUDGE (one commit after 6.14.0), flux linearised to $10^{-6}$ | $8.5\cdot10^{-7}$ | $1.2\cdot10^{-6}$ |
| GROUPR (one commit after NJOY 2016.78), a threshold in the group | $8.6\cdot10^{-3}$ | $2.5\cdot10^{-2}$ |
| the same, other groups | $2.2\cdot10^{-3}$ | $1.2\cdot10^{-2}$ |

The median of GROUPR, by evaluation, is from $2.5\cdot10^{-6}$ to $4.7\cdot10^{-5}$.

**The averages for comparing curves**: a constant averages to itself, $\sigma = E$ matches its analytic average under both weights, and the window at the centre of a group of equal
lethargy is the average of the group (`kika/processing/tests/test_group_averaging.py`).

## Diagnostics

`checks` of a result, and of `GroupAverages` for everything asked of it, gives for each check the largest discrepancy found over
the one allowed. Above 1 the call fails:

| Check | What is compared | Allowed |
|---|---|---|
| `estimated error` | the error of every integral | $10^{-9}$ of the integral of the absolute value, plus $10^{-13}$ of the production for a band |
| `flux along the cross section` | the integral of the flux on the panels of the cross-section and on its own | $10^{-10}$ |
| `average between bounds` | an average and the smallest and largest value of its table in the group | $2\cdot10^{-9}$ of the largest value, plus the same of the average |
| `sum of the bands against the production` | $\sum_b$ of the numerator of {eq}`eq-group-averaging-spectrum` and its denominator, where the law has data | $10^{-10}$ |
| `probabilities between 0 and 1` | each band, where neither the cross-section nor the multiplicity is negative | $2\cdot10^{-9}$ |
| `coefficients between -1 and 1` | each coefficient, where the cross-section is not negative | $2\cdot10^{-9}$ |
| `order zero against the reaction rate` | the integral of $a_0$ and the rate | $10^{-10}$ |
| `nothing where there are no data` | integrals of groups outside the data | 0 |

The laws of step 4 are also compared with the closed form of their normalisation, to $10^{-10}$, at one of every eight energies where $E-U$ is
above $c$ (closer to the threshold it is the closed form that loses digits).

`state` says why a group has no average: `PARTIAL_DATA`, `NO_DATA`, `NO_WEIGHT` (the flux is zero in the group) or
`ZERO_RATE` (the reaction is closed, or the group is below its threshold, so there is nothing to divide by). `ZERO_RATE` is expected for every threshold reaction.

## Implementation

- `kika/processing/groups/`: `weights.py` (the flux), `integrals.py` (the reaction rate, cross-sections, factors, states and checks), `spectra.py` (steps 3 and 4), `angular.py` (steps 6 and 7).
- `kika/endf/group_laws.py`: the distributions of the model as the tables, lines and formulas of those modules (step 5).
- `kika/endf/group_averages.py`: `GroupAverages` (step 8). `EndfProcessing.group_averages` (`kika/endf/process.py`) makes one from a processed evaluation:
  the cross-sections of one of its temperatures, and the distributions as the evaluation states them.
- `kika/algebra/`: every integral. `kika/energy_grids/`: standard structures.
- `kika/processing/group_averaging.py`: the averages for comparing curves, with the closed-form integrals of {doc}`../algebra/tabulated-functions`.

No part of it is translated or adapted from another code.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §0.5.2 (interpolation), chapters 4, 5, 6, 12, 13 and 15.
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY Nuclear Data Processing System, Version 2016*,
  LA-UR-17-20093, Los Alamos National Laboratory (2017): GROUPR and ERRORR chapters.
- C. Mattoon, B. Beck and G. Gert, "Managing and Processing Nuclear Data Libraries with
  FUDGE", *EPJ Web of Conferences* 284, 14010 (2023), doi:10.1051/epjconf/202328414010.
- What the codes do was read in the sources of NJOY (one commit after 2016.78: `groupr.f90`, `errorr.f90`), FUDGE (one commit after 6.14.0) and
  FRENDY (2024-10-30).
