# Averaging an evaluation over energy groups

```{admonition} At a glance
:class: note
**Computes:** the flux-weighted average, over any group structure, of the cross-sections, the heating
and damage numbers, the neutrons per fission, the spectra of every emitted particle in bands
of outgoing energy, and the Legendre coefficients of its cosine. Also the averages, per group or
in a sliding window, with which two pointwise curves are compared.

**Applies to:** an evaluation in the canonical model (from ENDF or GNDS) with its cross-sections at one
temperature: MF 1, 3, 4, 5, 6, 12, 13, 14 and 15, incident neutrons, photons or charged particles; and any lin-lin table.

**Entry points:** `kika.endf.group_averages.GroupAverages`, `kika.processing.groups.Weight`,
`kika.processing.groups.cross_section_groups`;
{py:func}`kika.processing.group_averaging.resonance_group_average` and
{py:func}`kika.processing.group_averaging.resonance_window_average` for comparing curves.

**Status:** experimental — since 0.6.0 (not yet in a release); the averages for comparing curves, stable — since 0.2.0.
```

## Background

A deterministic calculation, a sensitivity profile or a covariance matrix on groups works with
one value per interval of energy. The value that keeps a reaction rate is the average over
the group with the flux $\phi(E)$ as weight, and the flux of the problem is not known in advance: a shape
is assumed. Figure 1 shows, on the left, what an average keeps of a resonance and what it loses.

What is averaged here is one value per group and quantity, at infinite dilution: the flux is the one given,
the same for every reaction. Self-shielded averages, whose flux dips where the total cross-section peaks, and matrices of transfer between groups
are other calculations.

```{figure} ../../../_static/methods/group_averages.*
:name: fig-group-averaging

Left: the elastic cross-section of Fe-56 around its 27.7 keV resonance and its averages. With 33
groups the resonance and the minimum next to it end in different groups, and each average is far from most
of the curve it stands for. Right: the neutrons of Be-9(n,2n) in bands of 0.2 MeV, for three incident groups. Each curve is a
probability: the bands of one incident group add up to 1.
```

## What it computes

Groups are bounded by $E_0 < E_1 < \dots < E_G$ (eV). For a cross-section, heating (MT 301) or damage (MT 444),

$$
\bar\sigma_g = \frac{\int_g \phi\,\sigma\,dE}{\int_g \phi\,dE}.
$$ (eq-group-averaging-section)

Everything that belongs to a reaction is averaged over its **reaction rate**, $\phi\,\sigma$, so that
the product of the group values is the rate of what is produced:

$$
\bar\nu_g = \frac{\int_g \phi\,\sigma_f\,\nu\,dE}{\int_g \phi\,\sigma_f\,dE},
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
lin-lin between its points and $\phi$ is evaluated.

**2. Multiplicities and $\nu$.** The table of $y$ or $\nu$, under its own interpolation law, is one more factor of
the measure. A polynomial (LNU=1) of degree 1 is a straight line.

**3. Spectra that are tables.** Every table is integrated over the bands under its own interpolation law and divided by its total,
so the probabilities of each incident energy add up to 1. Discrete lines at the head of a
table go to the band that holds them, a line on a bound to the band above. Between incident energies:

- with law 1, 2 or 3 **at a fixed outgoing energy**, the band probabilities are read between the incident energies
  as the law says, and the integral is a matrix product (step 4 of the algebra page);
- by **unit base**, each band is integrated along the incident energy with the bounds moving inside both tables
  (step 6 of the algebra page).

A primary photon of energy $E_\gamma + E\,A/(A+1)$ crosses each bound at one incident energy, and
the incident group is cut there.

**4. Spectra that are formulas.** The Maxwellian fission, evaporation, Watt and Madland-Nix laws (MF 5, LF 7, 9, 11 and
12) are integrated over each band by quadrature in $\sqrt{E'}$, on
intervals no longer than 0.6 times the square root of the scale of the shape, 10 points each, and divided by the integral up to
$E - U$. The result is a smooth function of $E$ between the points of the parameters and the energies at which
$E-U$ crosses a bound, and is integrated against the measure between them. The phase space of $n$ bodies (MF 6 LAW 6) is a beta distribution of the fraction of the
largest energy, whose band integrals are incomplete beta functions. A general evaporation
spectrum (LF 5) with a constant $\theta$ is a table.

**5. Cosines apart from the energy.** Tables whose energy follows from integrating over the cosine first (MF 6 LAW 1 with Legendre
or tabulated cosines, LAW 7; the Kalbach-Mann form gives it directly) are integrated over the cosine under the law between
cosines. By unit base with a different range of energy at each cosine (LAW 7), every cosine is a table of its own, and they are added after
each is integrated.

**6. Legendre coefficients in the frame of the file.** The coefficients at the incident energies of the file, those of a
tabulated cosine by Gauss-Legendre quadrature between its points, are read between them by the file's law and
integrated against the reaction rate, again a matrix product.

**7. Legendre coefficients in the laboratory.** For a reaction with two products given in the centre of mass,

$$
a^\text{LAB}_\ell(E) = \int_{-1}^{1} f(\mu, E)\,P_\ell\!\left(\frac{1 + s\mu}{\sqrt{1 + 2 s\mu + s^2}}\right) d\mu,
\qquad
s(E) = \sqrt{\frac{A\,(A + 1 - m)}{m}\left(1 - \frac{E_t}{E}\right)},
$$ (eq-group-averaging-lab)

with $m$ and $A$ the masses of the product and of the target over that of a projectile of mass 1, $E_t = -Q(A+1)/A$ and $s$ the speed of the product in the centre
of mass over that of the centre of mass. The conversion is done at every energy of the
integral, not at the energies of the file, because $s$ changes between them. Next to $\mu=-1$ the interval is cut in steps of a factor of
4, for the change of frame of equal masses is not smooth there, and the energy at which $s=1$ is a cut. For elastic scattering $s$ is constant, and the coefficients are converted once at each energy of the file.

**8. What the evaluation states.** The products of a reaction are those that kika writes for a transport code
({doc}`tabulation`, {doc}`photon-production`): the products of MF 6, the photons of MF 12 to 15, the cascade of a level where the file gives none, the spectra of delayed neutrons by family. A photon production of MF 13
is averaged against $\phi$ alone, since it already holds the cross-section.

## Conventions and choices

- **Every factor is integrated as the file states it.** The alternative is to make them simpler first, and it costs digits. GROUPR takes
  the product $\sigma\phi$ as a straight line between points; FUDGE takes the flux as a lin-lin table, linearised to a tolerance
  beforehand; FRENDY adds $\sigma\phi$ at the middle of the cells of an ultra-fine grid. An exact integral has no tolerance for the
  user to choose, and it is also the cheapest here: linearising a spectrum to $10^{-6}$ takes from 1000 to 14 000 incident energies per
  section. The difference shows in groups with few points, with a threshold or with a steep flux.
- **A group with a threshold is divided by the flux of the whole group.** Below a table that starts
  at zero the cross-section is zero. The average times the flux of the group is then the reaction rate. An average over the open part only would be larger, and right only with the flux of that part.
- **Where there are no data there is no average.** If a table ends inside a group, or starts there with a value that is not zero, the
  integral is given with the state `PARTIAL_DATA` and the average is `NaN`. A zero would look like a datum.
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
- **The spectrum of a group is averaged over the group.** GROUPR takes the spectrum of MF 5 at one incident energy of each group, and ERRORR takes a
  single fission spectrum. The difference is nil where the spectrum does not depend on the incident energy.
- **Interpolation between incident energies.** Law 2 is linear at a fixed outgoing energy in MF 5, in MF 15 and for the photons of MF 6, as the format
  states it, and by unit base for the particles and residuals of MF 6, whose range follows
  the kinematics. Laws 12 and 22 are read by unit base. For cosines, whose range is the same at every energy, unit base is the linear law.
- **The change of frame comes before the average.** Converting the average with the speed ratio of one
  energy is a different number: up to 0.037 in a coefficient of a level near its threshold.

## Limits and failure modes

Refused, with a `ValueError` that names the reaction and the particle:

- the spectrum of a reaction with two products, or its residual: the energy follows from the cosine;
- the Legendre coefficients of a particle whose cosine is not given apart from its energy, or of one that several products of the reaction emit;
- a change of frame other than from the centre of mass to the laboratory for two products;
- laws between incident energies other than 1, 2, 3, 11, 12, 21 and 22, and in MF 6 other than 2, 12 and 22; between outgoing energies of MF 6 LAW 1, more than one law;
- LF 5 with a $\theta$ that depends on the energy or cut by $E - U$; a multiplicity given by a polynomial of degree 2 or more;
- an incident energy at which particles are produced and the tables have no probability;
- a structure that does not increase or has negative energies; a tabulated flux that does not cover it; a flux as a Python function, whose error could not be promised.

Every result is checked as it is made, and a failed check is an `ArithmeticError` (see *Diagnostics*).
A negative probability in a table is taken as zero and counted (`clipped`).

The averages for comparing curves refuse arrays of different shape, fewer than two points, energies that decrease, bounds that do not increase, and a
non-positive energy or width with the weight $1/E$. A group that the table does not reach is `NaN`.

## Validation

**Against quadrature that shares no code with it**: every closed flux with a cross-section
(`kika/processing/groups/tests/test_integrals.py::test_closed_weights`), $\nu$ and thresholds
(`::test_a_multiplicity_conserves_the_production`, `::test_a_threshold_divides_by_the_whole_group`); spectra under each law
between incident energies, by unit base, with lines, from formulas and from phase space (`test_spectra.py`);
coefficients in both frames, with elastic scattering on hydrogen, a level, and a charged product
(`test_angular.py::test_in_the_frame_of_the_file`, `::test_in_the_laboratory`).

**Against the tables kika writes for transport**: the cumulative spectra at single incident energies of six small tapes, within
$2\cdot10^{-3}$, the tables themselves being made to $10^{-3}$ (`kika/endf/tests/test_group_averages.py::test_spectra_agree_with_the_transport_tables`).

**Against other codes** (measured 2026-12-26). Ten evaluations (H-1, Be-9, Cl-35, Fe-56, U-235 and U-238 of ENDF/B-VIII.1, Fe-56 and Pu-240 of JEFF-4.0, I-127 and Au-197 of JENDL-5), every
code with the same pointwise cross-sections of kika at 293.6 K, flux $1/E$. The reference is the closed-form
integral of every panel, added with exact summation, and the numbers are largest relative differences over groups above $10^{-9}$ b:

| Code | 175 groups (VITAMIN-J) | 1968 groups (ECCO) |
|---|---|---|
| kika | $5.3\cdot10^{-15}$ | $8.9\cdot10^{-16}$ |
| FUDGE 6.14.0-1-g5e66a75, flux linearised to $10^{-6}$ | $8.5\cdot10^{-7}$ | $1.2\cdot10^{-6}$ |
| NJOY 2016.78-1-g3c9873d GROUPR, a threshold in the group | $8.6\cdot10^{-3}$ | $2.5\cdot10^{-2}$ |
| the same, other groups | $2.2\cdot10^{-3}$ | $1.2\cdot10^{-2}$ |

The median of GROUPR, by evaluation, is from $2\cdot10^{-6}$ to $5\cdot10^{-5}$.

**The averages for comparing curves**: a constant averages to itself, $\sigma = E$ matches its analytic average under both weights, and the window at the centre of a group of equal
lethargy is the average of the group (`kika/processing/tests/test_group_averaging.py`).

## Diagnostics

`checks` of a result, and of `GroupAverages` for everything asked of it, gives for each check the largest discrepancy found over
the one allowed, so 1 is a failure:

| Check | What is compared | Allowed |
|---|---|---|
| estimated error | the error of every integral | $10^{-9}$ of the integral of the absolute value, plus $10^{-13}$ of the production for a band |
| flux along the cross section | the integral of the flux on the panels of the cross-section and on its own | $10^{-10}$ |
| average between bounds | an average and the smallest and largest value of its table in the group | $2\cdot10^{-9}$ |
| sum of the bands against the production | $\sum_b$ of the numerator of {eq}`eq-group-averaging-spectrum` and its denominator, where the law has data | $10^{-10}$ |
| probabilities between 0 and 1; coefficients between −1 and 1 | each value, where the cross-section is not negative | $2\cdot10^{-9}$ |
| order zero against the reaction rate | the integral of $a_0$ and the rate | $10^{-10}$ |
| nothing where there are no data | integrals of groups outside the data | 0 |

The laws of step 4 are also compared with the closed form of their normalisation, to $10^{-10}$, away from the threshold, where the closed form loses digits.

`state` says why a group has no average: `PARTIAL_DATA`, `NO_DATA`, `NO_WEIGHT` (the flux is zero in the group) or
`ZERO_RATE` (the reaction is closed, or the group is below its threshold, so there is nothing to divide by). `ZERO_RATE` is expected for every threshold reaction.

## Implementation

- `kika/processing/groups/`: `weights.py` (the flux), `integrals.py` (the reaction rate, cross-sections, factors, states and checks), `spectra.py` (steps 3 and 4), `angular.py` (steps 6 and 7).
- `kika/endf/group_laws.py`: the distributions of the model as the tables, lines and formulas of those modules (step 5).
- `kika/endf/group_averages.py`: `GroupAverages` (step 8).
- `kika/algebra/`: every integral. `kika/energy_grids/`: standard structures.
- `kika/processing/group_averaging.py`: the averages for comparing curves, with the closed-form integrals of {doc}`../algebra/tabulated-functions`.

No part of it is translated or adapted from another code.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §0.5.2 (interpolation), chapters 4, 5, 6, 12, 13 and 15.
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY Nuclear Data Processing System, Version 2016*,
  LA-UR-17-20093, Los Alamos National Laboratory (2017): GROUPR and ERRORR chapters.
