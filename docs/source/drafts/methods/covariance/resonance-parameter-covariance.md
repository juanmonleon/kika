# Propagating the covariance of resonance parameters to cross-sections

```{admonition} At a glance
:class: note
**Computes:** the covariance that the uncertainties of the resonance parameters (MF 32) give
to the cross-sections of a run, for group averages or at chosen energies, at 0 K or at a
temperature of the run, with an index that says how far each value is from first order; and its
sum with the covariance of MF 33.

**Applies to:** incident-neutron evaluations, from ENDF-6 (Evaluated Nuclear Data File) or GNDS
(Generalized Nuclear Database Structure), with resolved parameters in the single-level or
multi-level Breit-Wigner (LRF=1, 2), Reich-Moore (LRF=3) or R-Matrix Limited (LRF=7) formalism, and
with average parameters in the unresolved range. The cross-sections are infinitely dilute.

**Entry points:** {py:meth}`kika.endf.EndfProcessing.cross_section_covariance` for the covariance of
the cross-sections, MF 33 included; {py:meth}`kika.endf.EndfProcessing.resonance_covariance` for the
part of the resonance parameters, then
{py:meth}`~kika.endf.resonance_covariance.ResonanceCovariance.groups` and
{py:meth}`~kika.endf.resonance_covariance.ResonanceCovariance.at`; the derivatives alone,
{py:func}`kika.processing.resonances.prepare_resolved_derivatives` and
{py:func}`kika.processing.resonances.prepare_unresolved_derivatives`. Signatures in
{doc}`/api_reference/processing` and {doc}`/api_reference/processing-resonances`.

**Status:** experimental — not yet in a release (after 0.6.0).
```

## Background

In its resonance range an ENDF evaluation gives parameters, and
the cross-section is what a formula makes of them ({doc}`../processing/resonance-reconstruction`).
The uncertainty is given in the same way. MF 32 holds the covariance of the listed parameters:
the resonance energies $E_\lambda$, the partial widths and, in some files, the scattering radius
(ENDF-6 Ch. 32). Turning it into the covariance of a cross-section needs the derivative of the
cross-section with respect to each of those numbers.

The result is one part of the covariance of the cross-section. In the resolved range the whole
is the sum of this part and MF 33 (ENDF-6 §32.3). MF 33 has a non-zero covariance of the capture
in 242 of the 682 resolved ranges with an MF 32 in ENDF/B-VIII.1, JEFF-4.0 and JENDL-5
(measured 2026-12-27). In the unresolved range MF 33 stands alone if it covers the reaction.
{doc}`covariance-assembly` describes the part of MF 33; the sum is at the end of *Method*.

## What it computes

Let $p_i$ be the parameters MF 2 lists and $M_{ij}$ their covariance in MF 32. For two
reactions $x$, $y$ and two energies or groups $a$, $b$,

$$
C^{xy}_{ab} = \sum_{ij} S^x_{ai}\, M_{ij}\, S^y_{bj},
\qquad
S^x_{ai} = \frac{\partial \bar\sigma_{x,a}}{\partial p_i},
$$ (eq-resonance-parameter-covariance-sandwich)

where $\bar\sigma_{x,a}$ is the cross-section (b) at the energy $a$, or its average over the
group $a$ under a flux $\phi$, broadened to the temperature $T$. The result is in b². The
relative standard deviation divides by the cross-section of the run (resonances and background) at the
same temperature, with the same flux.

Each value comes with a state:

| State | Meaning |
|---|---|
| `GIVEN` | there is a value |
| `NOT_GIVEN` | there should be one, and it is not known; never a zero |
| `FILE_33` | the covariance is all in MF 33 (unresolved range) |
| `OUTSIDE` | no resonance-parameter covariance covers this energy |

The value where the state is not `GIVEN` is NaN. A group that the range of MF 32 cuts has the
covariance that the part inside gives to the average over the whole group. Where a group crosses two
ranges, one that is `NOT_GIVEN` makes the group `NOT_GIVEN`, and otherwise one that is `GIVEN` prevails.

The reactions are MT 1, 2, 18 and 102, with the other channels of an R-Matrix Limited file in the
resolved range.

{numref}`fig-resonance-parameter-covariance` shows the result around two resonances of Na-23, and where it
stops being the spread of the cross-section.

```{figure} ../../../_static/methods/resonance_covariance.*
:name: fig-resonance-parameter-covariance

Relative standard deviation of the capture of Na-23 (ENDF/B-VIII.1) around two resonances: to first
order at 0 K and 293.6 K, and as the spread at 0 K over 400 sets of parameters drawn from the same
covariance. Left: the uncertainty of the energy (4.0 eV) is 1 % of the width of the resonance, and
both agree. Right: it is 19 widths (11 eV against 0.61 eV). To first order the deviation is too
large next to the resonance, by up to two orders of magnitude, and too small further than 5
widths away. The index is above 1 throughout.
```

## Method

### Derivatives with respect to the listed parameters

The derivatives of the resolved cross-sections are closed formulas. A derivative with respect
to one listed number holds all the other listed numbers fixed. The notation is that of
{doc}`../processing/resonance-reconstruction`: $k$ is the wave number, $a_c$ the channel radius,
$P_\ell$, $S_\ell$ and $\varphi_\ell$ the penetrability, the shift factor and the hard-sphere phase
(ENDF-6 Ch. 2 and App. D). For a neutral channel, with $\rho = k a_c$ (and with $k$ times the phase
radius for $\varphi_\ell$),

$$
\rho \frac{dP_\ell}{d\rho} = P_\ell\,(1 - 2 S_\ell),
\qquad
\rho \frac{dS_\ell}{d\rho} = (2\ell+1)(S_\ell+\ell) - (S_\ell+\ell)^2 - \rho^2 + P_\ell^2,
\qquad
\rho \frac{d\varphi_\ell}{d\rho} = P_\ell .
$$ (eq-resonance-parameter-covariance-channel)

These follow from the Riccati-Bessel equation and its Wronskian. For a charged channel the slope of
the penetrability is a central difference of order 8 in $\ln E$ with a step of 0.02.

**Breit-Wigner.** The parameters are $E_\lambda$, $\Gamma_n$, $\Gamma_\gamma$ and $\Gamma_f$. The
listed neutron width is the value at the resonance energy, so $E_\lambda$ also moves the width
$\Gamma_{\lambda n}(E)$ and the shifted energy $E'_\lambda$ of
{eq}`eq-resonance-reconstruction-widths`. With $P_\lambda$, $S_\lambda$ and
$\dot S_\lambda = (\rho\, dS_\ell/d\rho)_\lambda$ at $|E_\lambda|$,

$$
\frac{\partial \Gamma_{\lambda n}(E)}{\partial E_\lambda} =
-\Gamma_{\lambda n}(E)\, \frac{1 - 2S_\lambda}{2 E_\lambda},
\qquad
\frac{\partial E'_\lambda}{\partial E_\lambda} = 1 + \Gamma_{\lambda n}\,
\frac{\dot S_\lambda - (S_\lambda - S_\ell)(1 - 2S_\lambda)}{4 E_\lambda P_\lambda},
$$ (eq-resonance-parameter-covariance-reference)

and the chain rule on {eq}`eq-resonance-reconstruction-bw-reactions`,
{eq}`eq-resonance-reconstruction-slbw` and {eq}`eq-resonance-reconstruction-mlbw` gives the rest. The
total width is the sum of the partial ones, so it follows them. A competitive width, which MF 32
does not describe, keeps its listed value.

**R-matrix.** In the notation of {eq}`eq-resonance-reconstruction-rml-solve`, with
$Y = (\mathbb 1 - L R)^{-1}$ and $W = R Y$,

$$
dW = Y^{\mathsf T}\, dR\; Y,
\qquad
dR_{cc'} = \sum_\lambda d\left(\frac{\gamma_{\lambda c}\gamma_{\lambda c'}}{\tilde d_\lambda}\right),
\qquad
\tilde d_\lambda = E_\lambda - E - \tfrac{i}{2}\Gamma_{\lambda\gamma} ,
$$ (eq-resonance-parameter-covariance-rmatrix)

$$
\frac{\partial \gamma_{\lambda c}}{\partial \Gamma_{\lambda c}} = \frac{\gamma_{\lambda c}}{2\Gamma_{\lambda c}},
\qquad
\frac{\partial \gamma_{\lambda c}}{\partial E_\lambda} =
-\frac{\gamma_{\lambda c}}{2}\, \frac{d \ln P_c(|E_\lambda|)}{d E_\lambda} .
$$ (eq-resonance-parameter-covariance-amplitude)

One inversion per energy and spin group serves all the parameters. On top of a narrow level that
level dominates the sum $R$ and the inversion loses digits, so the level with the largest term is
taken out of the sum and returned through a rank-one correction. The capture is the sum over levels
of the absorbed flux, {eq}`eq-resonance-reconstruction-rml-capture`, which is positive, and not one
minus the other reactions.

**Scattering radius.** There is one column per orbital angular momentum $\ell$ (`AP0`, `AP1`...),
except in R-Matrix Limited, which has none. The radius moves the phase. It also moves the
penetrabilities and the shifts if the channel radius is the listed one, and not if it comes from
the mass (NAPS=0).

**Widths of zero.** In the R-matrix formalisms a particle width listed as zero has no column: the
cross-section goes as its square root, and there is no derivative.

### Average parameters

In the unresolved range the parameters are the level spacing $D$ and the average widths
$\bar\Gamma_y$ of each $(\ell, J)$. MF 32 gives one relative covariance for the whole range, so one
relative change of a parameter applies at every energy, and the derivatives are with respect to
logarithms. The dilute averages are those of {eq}`eq-unresolved-resonances-sigma`. Every term of a
$(\ell, J)$ goes as $1/D$. In the widths, with $w(t)$ the integrand of
{eq}`eq-unresolved-resonances-laplace` for $Q_{nc}$,

$$
\frac{\partial \ln Q_{nc}}{\partial \ln \bar\Gamma_y} = [y{=}n] + [y{=}c] -
\frac{\int_0^\infty w(t)\, h_y(t)\, dt}{\int_0^\infty w(t)\, dt},
$$ (eq-resonance-parameter-covariance-average)

$$
h_y(t) = \Big(\frac{\nu_y}{2} + [y{=}n] + [y{=}c]\Big) \frac{\theta_y t}{1 + \theta_y t}
\;\; (\nu_y > 0),
\qquad
h_y(t) = \bar\Gamma_y t \;\; (\nu_y = 0) .
$$ (eq-resonance-parameter-covariance-average-share)

Both integrals are summed by the trapezium rule with a step of 0.2 in $\ln t$.

### Resonances of MF 32 and of MF 2

MF 32 repeats the energies and widths of the resonances it describes. kika pairs each one with a
resonance of MF 2: the energies agree within a relative $10^{-5}$ (ENDF-6 §32.3) and the $|J|$ (or
the spin group) is the same. If several satisfy this, the widths decide, over the whole set at once,
and no resonance of MF 2 is taken twice.

### Temperature

Free-gas broadening is linear in the cross-section, so it commutes with the derivative. In
place of broadening one function per parameter, kika moves the broadening to the weight of
the group:

$$
\int_g \phi(E)\, \sigma_T(E)\, dE = \int K_g(E)\, \sigma_0(E)\, dE ,
$$ (eq-resonance-parameter-covariance-weight)

$$
K_g(v^2) = \frac{v\beta}{\sqrt\pi} \int_g \frac{\phi(u^2)}{u}
\Big[e^{-\beta^2 (v-u)^2} - e^{-\beta^2 (v+u)^2}\Big]\, du,
\qquad \beta^2 = \frac{A}{k_B T},
$$ (eq-resonance-parameter-covariance-kernel)

with $v = \sqrt E$, $u$ the same for the energies of the group, $A$ the target's mass ratio
and $\sigma_0$, $\sigma_T$ the cross-section at 0 K and at $T$. One weight per group serves
every parameter, reaction and formalism. The kernel is cut at 6 thermal speeds ($1/\beta$). A
value at one energy uses the kernel at that energy as the weight.

Where the range of MF 32 begins at the first energy of the evaluation, the derivative goes on below it as
$c_0 + c_1/v$ through its first two energies, the law of the cross-section itself in the broadening. Without
it the deviation of the capture between $10^{-5}$ and 0.1 eV would be 1.2 % too small in Am-241 (JENDL-5) and 0.8 % in
Hf-174 (JEFF-4.0) at 293.6 K. With it, it is within $2\cdot10^{-7}$ of what the resonance formulas give when taken down to
$10^{-9}$ eV (measured 2026-12-28).

### Integration and first order

The integral of {eq}`eq-resonance-parameter-covariance-weight` runs over the panels of the
0 K table of the run. That table is fine enough for the cross-section to be linear within the
tolerance, but a derivative changes sign on a resonance and a straight line has an
error of one sign, which survives when the positive and negative parts cancel over a group. In
each panel kika takes the parabola through the two ends and the midpoint, which costs one more
evaluation per panel.

The index of a value is the root mean square, weighted with each parameter's share of the
variance without correlations, of a measure of how non-linear that parameter is:

- a width, a radius or an average parameter: its relative standard deviation;
- a resonance energy, in a group: its standard deviation over the distance to the nearest
  limit of the group, at most 1. Moving a resonance within a group hardly changes the
  average, and what matters is whether it crosses a limit;
- at an energy $E$: for all the parameters of a resonance, the larger of its largest relative
  width uncertainty and the standard deviation of its energy over its width, broadened as
  $\sqrt{\Gamma^2 + 16 \ln 2\, (k_B T/A)\, E}$, with $\Gamma$ the sum of the moduli of its listed
  widths.

`reliable` is true where the index is at most 0.3.

### Adding the covariance of MF 33

With $D^{xy}_{ab}$ the covariance of the averages that MF 33 gives, the whole is

$$
V^{xy}_{ab} = C^{xy}_{ab} + D^{xy}_{ab},
$$ (eq-resonance-parameter-covariance-whole)

with $C$ zero where its state is `FILE_33` or `OUTSIDE`. Where it is `NOT_GIVEN` the whole is not
given either. The two are taken as uncorrelated, since no file gives a covariance between them.

**Sums of reactions.** MF 32 says nothing of a reaction that contains others, such as the
non-elastic (MT 3). Its derivatives are the sum of those of every reaction of MF 32 that it contains
(the capture, the fission and the other channels of the formalism), with the rules that make its cross-section.

**Neutrons per fission.** The average of $\bar\nu$ over a group has the fission rate as its weight, so it
moves with the parameters although $\bar\nu(E)$ does not:

$$
\frac{\partial \bar\nu_a}{\partial p_i} = \frac{1}{\int_a \phi\,\sigma_f\,dE}
\int_a \phi \left(\bar\nu(E) - \bar\nu_a\right) \frac{\partial \sigma_f}{\partial p_i}\,dE .
$$ (eq-resonance-parameter-covariance-nubar)

This part is added to what MF 31 and the fission of MF 33 give. The integral takes the energies at
which the derivatives were evaluated for the cross-sections.

## Conventions and choices

Four codes that read MF 32 were compared with kika in their sources: NJOY 2016.78 (`errorr.f90` and `samm.f90`), FUDGE 6.14.0,
FRENDY (2024-10-30) and OpenMC 0.16.0. Only ERRORR, the covariance module of NJOY, gives a covariance of the cross-sections from that of the parameters.
FUDGE stores the matrix and checks its size, uncertainties, correlations and eigenvalues. FRENDY reads and writes it. OpenMC
draws sets of Breit-Wigner and Reich-Moore parameters from it, and can reconstruct each set. No covariance of the cross-sections was found in these
three, so the comparison at each point is with ERRORR. With its default options it has two routes: a normal one, for Breit-Wigner and Reich-Moore,
and one for the R-Matrix Limited formalism that uses the routines of the fitting code SAMMY (Larson 2008). In the build of *Validation* four errors of the second are corrected: in
the derivatives, in the order of the groups between two reactions, in the count of resonances of the compact format and in the
Coulomb functions.

MF 32 has three formats: one matrix for each resonance (LCOMP=0), matrices for sets of resonances (LCOMP=1), and a compact one with
uncertainties and rounded correlations (LCOMP=2).

| Point | kika | ERRORR, normal route | ERRORR, SAMMY route |
|---|---|---|---|
| Propagation | first order | the same | the same |
| Derivatives | closed formulas | differences with a fixed step, $10^{-4}$ of the energy and 1 % of a width: to both sides, or to one with LCOMP=0 | closed formulas |
| Resonances in a derivative | all | all; with LCOMP=0, that resonance alone | all |
| R-matrix next to a narrow level | the level is taken out of the sum and returned | the channel matrix is inverted | the channel matrix is inverted |
| R-matrix capture | sum over levels of what is absorbed | the total minus the rest | the absorption minus the other channels |
| Scattering radius | a derivative for each $\ell$; in R-Matrix Limited, not given, with the reason | one step of the whole uncertainty, for every $\ell$ at once; with LCOMP=0, left out, with a message | left out, with a message |
| The uncertainty of a width of zero | in Breit-Wigner, used; in the R-matrix formalisms, left out, with a note of its size | left out, with no message | left out, with no message |
| Pairing with MF 2 | energy within $10^{-5}$, $J$ and widths; without a pair, the range is not given | energy within $10^{-6}$ and $J$; without a pair it stops. With LCOMP=0 there is no pairing | by position |
| Values of the parameters | MF 2 | MF 2, but the penetrability at the resonance energy takes NAPS from MF 32, and its radius if MF 2 gives none for that $\ell$; with LCOMP=0, all from MF 32 | MF 2 |
| Digits of a compact correlation | centre of the interval, with a note of what is lost | the same centre | the same centre |
| Temperature | in the weight of the group | derivatives at 0 K | derivatives at 0 K, scaled by the cross-section of the group over that of the resonance formulas |
| Integral over a group | parabolas, checked | fixed steps in energy | mesh refined on the cross-section |
| Total (MT 1) | sum of the derivatives of its parts | its own derivatives | only if MF 33 defines it as a sum |
| Non-elastic (MT 3) | sum of the derivatives of its parts | nothing added | only if MF 33 defines it as a sum |
| Unresolved range with MF 33 | MF 33 alone | MF 33 plus MF 32 | MF 33 alone |
| Derivatives of the unresolved averages | closed, at the values of MF 2 | a step of 1 %, at those of MF 32 | computed as in the normal route, and not added |
| Checks in each run | those of *Diagnostics* | none of the derivatives or of the integral | none of the derivatives or of the integral |
| Where first order holds | an index for each value | not said | not said |

The reasons, and the size of the differences that were measured, follow.

**First order.** MF 32 gives a mean and a covariance and no distribution, and ENDF-6 does not say how
to take them to the cross-section. kika takes the first-order term, as ERRORR
(MacFarlane et al. 2017) does. Around a narrow resonance it can be far from the spread of the
cross-section ({numref}`fig-resonance-parameter-covariance`). In ENDF/B-VIII.1, JEFF-4.0 and JENDL-5
the uncertainty of the energy exceeds the total width in 49 % of the resonances with a covariance (measured
2026-12-27). The covariance is always given, and the index says where it is not that spread.

**Closed formulas for the derivatives.** They have no step to choose, and one evaluation of the sums over levels at an energy serves every
parameter. The step of the normal route of ERRORR in the resonance energy is wider than a narrow resonance at a
high energy. In nine of eleven evaluations the derivatives with that step differ by 35 to 100 % from those of a calculation with 60 digits, next to
the resonance (median), and those with respect to the widths by $2\cdot10^{-4}$ at most (median; measured 2026-12-26). The SAMMY route has analytic
derivatives, the same idea as in kika.

**The digits next to a narrow level.** The inversion of the channel matrix with that level in it loses digits in proportion to its condition
number, and the capture as a difference loses those of the total. With two coupled channels and a condition number of $1.6\cdot10^{9}$, a trial of both
ways with invented parameters gives errors of $10^{-7}$ for the direct inversion and $2\cdot10^{-14}$ without the level (measured 2026-12-26).

**All the resonances in every derivative.** With LCOMP=0 ERRORR differentiates the cross-section of
one resonance at a time, without the interference between levels, also where MF 2 is multi-level. kika differentiates the
cross-section of the whole range. In the elastic of Cm-243 (JEFF-4.0), from 0.1 to 0.54 eV, the variance of ERRORR is 2.0 times that of kika
(measured 2026-12-28).

**The mesh of the integral.** A mesh made for the cross-section does not integrate a derivative that changes
sign on a resonance, so kika adds the midpoint of every panel and checks the parabola (*Integration and first
order*). ERRORR sums on a mesh of its own for each resonance, with fixed steps that go from $2\cdot10^{-5}$ of the
energy near it ($10^{-6}$ with LCOMP=0) to at most 5 %, below 0.1 eV. Its SAMMY route refines the mesh until the cross-section, and not the derivatives, is a
line within 1 %. In Cu-63 (JEFF-4.0), from 749 to 1234 eV, it gives a relative deviation of 0.0370 for the
capture. The derivatives of kika summed on that mesh give 0.0370 too, and integrated to convergence 0.0065 (measured 2026-12-28).

**Broadened derivatives.** ERRORR takes the derivatives at 0 K for a group covariance at any
temperature. That matters in a narrow group with a resonance near a limit, where broadening carries
part of the resonance across. In Na-23 (ENDF/B-VIII.1) at 293.6 K, with 100 groups per decade, the
relative standard deviation of the broadened capture is 1.0 to 6.0 times that of the capture at 0 K.
The median ratio is 1.0 (622 groups, measured 2026-12-27).

**The range of MF 32.** Outside it, MF 33 is the covariance of the whole cross-section (ENDF-6
§32.3), so only the part of a group inside the range counts. ERRORR does the same at the upper limit
of the range.

**The values of MF 2.** MF 32 repeats the parameters, the scattering radius and NAPS of MF 2, and the two do not
always agree. kika takes only the covariance from MF 32. The cross-section and its derivatives come from
MF 2, and in the unresolved range the relative covariance is applied to the averages of MF 2. ERRORR takes from MF 32
what the table says, and builds the unresolved cross-section with the average widths listed there. Of the 682
resolved ranges, NAPS differs in three and the radius in four (in one only by rounding). The ratio of the
reduced neutron width to the spacing is in MF 32 about a tenth (0.05 to 0.15) of that of MF 2, in every state, in 400 of the
436 unresolved ranges of JEFF-4.0 and in 42 of the 44 of ENDF/B-VIII.1 (measured 2026-12-28).

**One radius or several.** A single stated uncertainty, when every $\ell$ has the same radius, is
one number: all the columns move together. With one uncertainty per $\ell$ the file gives
no correlations between them, and kika takes them as independent. A note says by how much a
standard deviation would change at most if they moved together. ERRORR moves all of them together.

**The unresolved range.** If MF 33 covers a reaction there, kika gives nothing from MF 32
(state `FILE_33`), as ENDF-6 §32.3 says. The normal route of ERRORR adds the two. If MF 33 has no covariance for it,
or a covariance of zero, what counts is where the cross-section comes from:

- the average parameters give it (LSSF=0): their covariance is used, with a note;
- MF 3 gives it (LSSF=1): it does not depend on the parameters, so the state is `NOT_GIVEN`. If
  the average parameters have no uncertainty for that reaction, a covariance of zero in MF 33 is what the
  evaluation says, and the state is `FILE_33`.

**MF 33 with nothing for a reaction in the resolved range.** In 40 of the 682 ranges MF 33 has no
section of the total, and in 38 of them none of the elastic or the capture either; in another eight its
sections do not reach the whole range (measured 2026-12-27). Where MF 33 states nothing, the whole is
that of MF 32, with a note, since a missing section is not a statement of zero (ENDF-6 §33.3.2). If
MF 33 has a variance that is not zero for another of the reactions of MF 32 in the range, the missing one is not
given (no evaluation of the three libraries is in that case). ERRORR gives nothing for a reaction
without a section in MF 33 (the total of K-41) and stops on an evaluation without MF 33 (Cu-63), both of ENDF/B-VIII.1. In the comparison of *Validation* it was given an empty section.

**Two reactions without a covariance in MF 33.** Where MF 33 gives both a variance and no covariance
between them, the whole is not known: ENDF-6 §33.3.2 lets a covariance of zero be left out, and says as well
that what is missing is not a zero, so the file does not tell which of the two it is. Where the variance of
one is zero their covariance is zero too, and the whole is that of MF 32. The rule is applied entry by
entry. The part of MF 32 is known, and it can be large: in 65 evaluations of the three libraries it comes without that of MF 33,
with a correlation of up to 0.88 (elastic and fission of Pu-240 of JENDL-5, in 16 groups; measured 2026-12-31). So `covariance` gives that part, and `pair_state` marks it as
`PARTIAL`. Where MF 32 gives nothing either, the value is `nan` and the state `NOT_GIVEN`. `not_given_between` lists what is missing. The same holds between
$\bar\nu$ and a reaction, where the known part is the one that comes through the fission rate that weighs $\bar\nu$. The files of
`run.write_multigroup()` cannot mark a value: they carry the known part, and the HTML page beside them says that it is a part.
ERRORR takes the missing covariance as zero. In its normal route it does not add the part of MF 32 to the covariance of the total with another reaction either.

**Non-elastic covariance.** MF 33 has zero for MT 3 in 314 of the 494 resolved ranges where it states something of it. In Cr-52 of
ENDF/B-VIII.1 MF 33 alone gives less than half of the standard deviation in 119 of the 120 groups of VITAMIN-J
that the range of MF 32 reaches (0 K, a flux of a Maxwellian, 1/E and a fission spectrum; both measured
2026-12-27). kika gives the sum of the parts.

**Matrices of the evaluation.** The matrix is used as it is. If it is not a covariance (a negative
variance, a correlation beyond one, a matrix that is not positive semi-definite), the
region has `recommended` false and the reason. If a correlation points to a parameter
that does not exist, or a resonance of MF 32 is not in MF 2, it is not known what the matrix is
about, and nothing is given in that range.

**Correlations stored with few digits.** The compact format (LCOMP=2) rounds each correlation to
2 to 6 digits and drops the smallest. A note gives two figures for a region: the share of a
variance that independent rounding errors would hide, which is an assumption, and the largest
share possible if all the errors had the same sign.

**The cost of asking.** There are no settings of accuracy. The derivatives are computed for the
groups or energies of each call and are not kept, since a table of all of them would not fit in
memory for a heavy nuclide.

## Limits and failure modes

- **`run.resonance_covariance()` is MF 32 alone**; `run.cross_section_covariance()` gives the whole. `CovarianceRegion.file33` says, for each reaction, what
  MF 33 has in the range: `nonzero`, `short-range` (only the variances of LB=8 and 9), `zero`,
  `none` or `unread` (a section that cannot be read). With any of the first two, or the last, the
  value is not the uncertainty of the cross-section. In the unresolved range a variance that is only
  short-range counts as zero, and a section that cannot be read leaves without a covariance every
  reaction that MF 33 does not give.
- **Infinite dilution only.** There is no covariance of self-shielded cross-sections.
- **An index below 0.3 is not a guarantee.** It looks at each parameter by itself and at the size of
  its uncertainty. It does not see a cancellation between large terms.
  Nor does it see what a draw with a negative width does. A normal distribution gives one to a neutron width uncertain
  by 40 % in about 0.6 % of the draws. If the total width is then close to zero, the capture of that draw has no bound,
  even where the width weighs little to first order. Evaluations drawn from MF 32 can therefore spread more than the
  matrix says.
- **A width of zero with a variance** has no derivative in the R-matrix formalisms. Its variance is
  left out, and a note gives the change of the cross-section when the width moves by one standard
  deviation.
- **Not given, with the reason:** tabulated radii, a covariance of the radius of its own (NRO=1 in
  MF 32), listed reduced amplitudes, background R-matrices, tabulated phases, Brune parameters,
  relativistic kinematics, R-matrices with no eliminated capture width, a competitive reaction that
  is not in the background, the uncertainty of the radii of R-Matrix Limited, and the long-range
  blocks of LCOMP=1. In {py:func}`~kika.processing.resonances.prepare_resolved_derivatives` those
  that concern MF 2 raise `UnsupportedResonanceError`.
- **MT 1 and MT 2 not given:** a Reich-Moore file with a default radius uncertainty and a zero for
  some $\ell$, since the zero may be a value or a number left undefined, and a file with a single
  uncertainty for radii that differ by $\ell$, since it does not say whether they move together.
- **Negative variances.** A matrix that is not a covariance is used as it is and can give one. The
  standard deviation is then NaN although the state is `GIVEN`, and the request records how many
  there are.
- **The sum with MF 33** is for groups or for the energies where the evaluation states something, not
  for chosen energies. The productions of radionuclides (MF 40) are not in it.
- **At an energy outside the range of MF 32** the state is `OUTSIDE` at any temperature, although
  broadening carries there a part of what is inside.
- **Errors.** `ProcessingOutputError` with the category `covariance-failed` if MF 2 or MF 32 cannot
  be read whole (several isotopes and fewer ranges than declared included), if a GNDS evaluation
  cannot be written as MF 32, or if a check listed under *Diagnostics* fails. The rest of the run
  stands. A request that fails leaves the stage `rejected`, also if a later one succeeds. An
  evaluation without MF 32 gives an object with no regions, and the stage is `skipped`.

## Validation

**Derivatives.** On five test evaluations (multi-level Breit-Wigner, Reich-Moore and R-Matrix
Limited), the derivatives with respect to the parameters of three resonances are compared with the
change of the reconstructed cross-section when the listed number moves (a central difference of the
whole reconstruction). They agree within $10^{-6}$ of the largest derivative of the parameter
(`kika/processing/tests/test_resonance_derivatives.py::test_a_derivative_is_the_change_of_the_reconstruction_when_a_listed_number_moves`).
No test evaluation is single-level (LRF=1): there the checks of *Diagnostics* are the evidence.
Those of the unresolved range agree with the change of the dilute averages within $10^{-7}$
(`kika/processing/tests/test_resonance_derivatives.py::test_an_unresolved_derivative_is_the_change_of_the_dilute_averages`).

**Groups and temperature.** The derivatives of group averages at a temperature are compared with the
change of the averages of tables that were reconstructed and broadened again with a parameter moved:
$2\cdot10^{-5}$
(`kika/processing/tests/test_resonance_parameter_covariance.py::test_the_group_derivatives_are_the_change_of_the_averages_of_the_broadened_tables`).
The weights alone give the group integrals of a broadened table within $10^{-8}$
(`kika/processing/doppler/tests/test_group_weight.py::test_it_gives_the_group_integrals_of_the_table_the_doppler_module_broadens`).
Below the first energy, a constant and a $1/v$ function are broadened as their closed forms within $10^{-8}$
(`::test_below_the_grid_a_constant_and_an_inverse_speed_go_on`).

**The covariance.** The product by blocks equals the one with the whole matrix within $10^{-12}$
(`kika/processing/tests/test_resonance_parameter_covariance.py::test_the_covariance_is_that_of_the_whole_matrix`).
A GNDS evaluation gives the variances of its ENDF-6 tape within $10^{-8}$
(`kika/endf/tests/test_resonance_covariance.py::test_a_gnds_evaluation_gives_what_its_tape_gives`).

**The sum with MF 33.** The whole is the sum of the two parts asked for separately, within
$10^{-12}$, for reactions, pairs and MT 3, and the state follows from theirs
(`kika/endf/tests/test_cross_section_covariance.py::test_the_two_parts_are_added` and
`::test_a_reaction_that_contains_those_of_the_resonances_takes_their_part`). In the 683 evaluations
that have MF 32, on the 175 groups of VITAMIN-J at 0 K, the largest difference from the sum of the parts
is below $10^{-10}$ of the largest variance (measured 2026-12-27). The part of $\bar\nu$ agrees within $2\cdot10^{-5}$
with the change of its group average when the fission moves with a parameter
(`kika/endf/tests/test_cross_section_covariance.py::test_the_neutrons_per_fission_take_both_through_the_fission`).

**The sum against ERRORR.** Standard deviations, and covariances between reactions, of the 683 evaluations of
ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 that have MF 32, in ECCO-33 groups with a 1/E weight at 293.6 K. The reference
is NJOY 2016.79 with later corrections of ERRORR (its output says 2016.81), among them that of the derivatives of its SAMMY route (a
local build, not a release). It takes no tolerance as input. It reads the cross-sections of kika (thinned to $10^{-3}$) and MF 1, 2, 32 and 33 of each evaluation. A reaction of the resonances without a section in MF 33 was given an empty one, because ERRORR adds
MF 32 only to the reactions of MF 33 (measured 2026-12-29).

ERRORR gives a result for 677 of the 683 evaluations. It stops in six of JEFF-4.0. Of those, kika gives four
(Se-82, Xe-129, Xe-135 and Pt-192) and says why it does not give the other two, Ce-140 and Sm-151: MF 32 has resonances
that MF 2 does not have. In the groups inside the resolved ranges, the ratio of the deviations of ERRORR to those of kika is,
as delivered and with two choices of ERRORR put into kika (derivatives at 0 K, and the radius moved by its whole
uncertainty to one side):

| Reaction | Groups | Median | Within 2 % | Median, with both | Within 2 %, with both |
|---|---|---|---|---|---|
| capture | 9531 | 1.000 | 93 % | 1.000 | 97 % |
| fission | 869 | 1.000 | 93 % | 1.000 | 97 % |
| total | 9291 | 1.008 | 58 % | 1.000 | 98 % |
| elastic | 9504 | 1.010 | 53 % | 1.000 | 97 % |

To find where each difference comes from, the choices of ERRORR were put into kika, alone and in combinations. The difference between two
covariances is the largest of the pair of reactions, measured against the product of the deviations of the part of MF 32 plus the part of MF 33 without its signs. The
unresolved ranges apart, MF 32 takes part in 11395 pairs of reactions. Of them, 3116 agree within 2 % as delivered and 8038 more with
one combination, or with one for each element (18 pairs). These are the choices:

- some pairs have nothing of MF 32 in ERRORR (4860): the total with another reaction, in the normal route, and, in all but 15 of the rest, those of the
  non-elastic (MT 3), to which it does not add the parts of the reactions that it contains;
- the scattering radius moves by its whole uncertainty, to one side. In 26 evaluations, Hf-174 of JEFF-4.0 and Pu-239 of JENDL-5
  among them, its result is that of kika without the radius: from 0.1 to 0.54 eV their elastic deviations
  are 0.74 and 0.40 of those of kika, and 1.000 of those without the radius;
- the derivatives are those at 0 K. Up to 0.1 eV, in K-41 of ENDF/B-VIII.1, the elastic deviation is 0.42 of that of kika, and 1.000 with that choice;
- the integral uses the mesh of ERRORR (*Conventions and choices*). In Pb-206 of ENDF/B-VIII.1, from 9.1 to 15 keV, the ratio of the
  capture goes from 1.23 to 0.998;
- with LCOMP=0, each resonance is differentiated alone, on a mesh of its own and without the radius. In the 67 evaluations with that format, 293 of
  750 pairs differ by more than 2 %, and none by more than 0.7 % with those choices together;
- the group that starts at $10^{-5}$ eV loses its first energy. The deviation of a $1/v$ capture is 2 % low there (Ti-48 of ENDF/B-VIII.1);
- in the SAMMY route the derivatives are also scaled by the cross-section of the group over that of the resonances. In the first
  group of W-184 of ENDF/B-VIII.1 the variance of the total is 1.33 times that of kika, and 1.000 with that scaling and that mesh.

In another 97 pairs the mesh takes away at least four fifths of the difference. The 144 that remain are in 61 evaluations.
In Pt-192 of ENDF/B-VIII.1, Pu-242 of JEFF-4.0 and Pu-240 of JENDL-5 the main reason is the NAPS of MF 32: with that of MF 2 in its place, one pair of each stays over 2 %, of 8, 12 and 4.
In Ra-228 of JEFF-4.0 it is an LB=8 record of the fission.
In Ca-40 of ENDF/B-VIII.1 ERRORR takes the number of spin groups from another field. Many of the others are sensitive to the mesh, and the
reason in ERRORR was not followed in each of them.

An independent calculation says which result is right there. In 172 groups of 60 of those 61 evaluations the parameters move along two draws of the
matrix of MF 32, and the range is reconstructed and integrated again without the derivatives or the weights of kika. The changes agree with those of kika within
$5\cdot10^{-4}$ of the change (at 0 K for the groups above 1 keV, and at 293.6 K too where the temperature changes the derivatives by more than 0.5 %;
measured 2026-12-29). *Groups and temperature*, above, names the test that does this for the test evaluations.

Where only MF 33 counts, outside the ranges of MF 32, 6538 of 6808 pairs agree within 2 %. Of the others, 266 are LB=8 records: the
variance of a group goes with the square of the weight, and ERRORR takes the ratio of the widths, 0.979 of the exact value for
1/E and half a unit of lethargy. Inside the unresolved ranges that MF 33 covers, 4129 of 4370 pairs agree within 2 %. Of the others, 110 are of the reactions
to which ERRORR also adds a part of MF 32 (total, elastic, fission and capture), and 131 of other reactions, all but one with the 2 % of LB=8.

**Time against ERRORR.** Each code starts from the evaluation and from cross-sections of kika at 293.6 K (thinned to $10^{-3}$ for ERRORR), and leaves on disk the relative covariances between the
reactions of MF 32 and MF 33, in ECCO-33 with a $1/E$ flux. The work is the same but for the choices above: ERRORR differentiates at 0 K, leaves out the
radius with LCOMP=0, gives no total in Cu-63 of ENDF/B-VIII.1, and has nothing of MF 32 in some pairs. kika also writes the averages of every reaction and a page that says what is not given.
The sample is 24 evaluations at the quantiles of the time of ERRORR in the comparison above, without Zn-64 of JEFF-4.0, where kika does not give the part of MF 32
(18 records of correlations are outside the matrix), and five slow ones chosen by hand.

| Evaluations | ERRORR | kika | ERRORR over kika | kika takes less in |
|---|---|---|---|---|
| ERRORR takes less than 10 s (10) | 36 s | 61 s | 0.07 to 2.7 | 3 of 10 |
| ERRORR takes more than 10 s (13) | 460 s | 117 s | 1.2 to 10.5 | 13 of 13 |
| five slow ones | 1810 s | 320 s | 2.7 to 8.8 | 5 of 5 |

They are CPU seconds on one thread of an Intel i9-11900K (measured 2026-12-31). The machine was shared with other calculations: between 31 and 100 % of its
processors were busy. The two codes ran in turns, three times each, and the table has the median (one run where ERRORR takes over 150 s, as in the five slow ones). In the 23 the longest
run of an evaluation is 1.04 times the shortest for ERRORR and 1.11 for kika (medians), and 1.3 and 1.6 at most, and in none do the runs change
which code takes less. ERRORR is compiled here with gfortran, the faster of two builds of the version above, and its time includes the conversion of its tapes to binary. A run that misread
its tapes, an effect of the decimal comma of the system, is not counted (47 of 121). The time of
kika includes the reading of MF 2, MF 32 and MF 33, the checks of every run, the derivatives at 293.6 K and the file read back.

Making the cross-sections is not counted. kika takes 174 s for those of the 23, as much as for their covariances. Starting Python and importing kika are not counted either.

kika takes longer in seven light evaluations: Cf-251, Cf-252, Np-238 and Am-243 of JENDL-5, and Cs-135, Hg-200 and Ni-64 of JEFF-4.0. In a separate run of each, the covariances of
all the pairs take it about 1 to 4 s, even with four resonances (Cf-251), and the derivatives from 0.2 s to most of the time (Am-243). The largest difference is Am-243, 13 s against 0.9 s.
Its format is LCOMP=0, as in the two of Cf, where ERRORR differentiates each resonance alone and at 0 K. With LCOMP=1 and 2 its normal route
reconstructs the whole range twice for each parameter (read in its source; its time was not broken down).

**First order against drawn parameters.** Around the two resonances of
{numref}`fig-resonance-parameter-covariance`, at 0 K, a test compares the first order with the
spread of 300 drawn sets
(`kika/processing/tests/test_resonance_parameter_covariance.py::test_first_order_is_the_spread_of_drawn_parameters_only_where_the_index_is_small`).
Within half a width of the first, with an index below 0.03, they agree within 15 %. At the second,
with an index above 10, first order is more than 50 times the spread at half a width and less than a
tenth of it at 20 widths. With 400 sets, the script of the figure
(`docs/source/_static/methods/make_resonance_covariance.py`) gives ratios of 0.98 to 1.1 and of
0.0036 to 200 (measured 2026-12-27). The statistical uncertainty of a standard deviation from 400
sets is about 4 %.

## Diagnostics

The checks run on the evaluation being processed, and a failure gives no result. The first and the
last of the table run in every request (the last one for groups, and for energies at a temperature
above 0 K). The others run once per range, with the first request.

| Check | Limit |
|---|---|
| The cross-sections of the derivative formulas against the reconstruction, at every energy, as a share of the total | $10^{-10}$ |
| The derivatives against the change of the reconstruction with the listed numbers moved, all at once and one kind at a time, at up to four energies around each level | $5\cdot10^{-7}$ |
| R-matrix: the derivative of the total from its own formula against the sum over the reactions | $10^{-9}$ |
| R-matrix: condition number of the channel matrix without the level that dominates | $4.5\cdot10^{4}$ |
| The parabola of a panel against a direct evaluation, in one panel of every 64 and in 256 at least, as a share of the standard deviation | $10^{-3}$ |

In the unresolved range the first two checks are made on the dilute averages, the second at 32 energies.

The change of the second check is a fourth-order difference, which has an error of its own. Where the
check fails, it is made again with a third of the step: that error falls 81 times, and that of a wrong
derivative does not. The limit is the same. Of the 683 evaluations it happens in two (Be-10 and Ar-39 of
JEFF-4.0; measured 2026-12-27). In the unresolved range it is not repeated.

A parameter that weighs little next to the others moved with it could be wrong without the
second check showing it. Those are moved apart, up to three times, and
{py:class}`~kika.processing.resonances.DerivativeCheck` counts those that remain (`unseen`) with
the largest effect they have on a cross-section (`unseen_effect`). The report of the run says both, and
how many checks were repeated in each range, with the largest first difference (`repeated`).

The run records a `covariance` stage: the ranges with their states, reasons and notes, and each
request with the number of values given, not given and with an index above 0.3. The report
of the run shows it.

## Implementation

- `kika.processing.resonances.parameter_derivatives`: the resolved derivatives; their sums over
  levels are also compiled in C.
- `kika.processing.resonances.unresolved_derivatives`: the unresolved ones.
- `kika.processing.resonances.derivative_checks`: the checks of the derivatives.
- `kika.processing.resonances.parameter_matching`: the pairing of the resonances.
- `kika.processing.resonances.parameter_covariance`: the covariance on the columns of the
  derivatives, the group and energy integrals, the index and the rounding of the correlations.
- `kika.processing.doppler.group_weight`: the weight of a group at a temperature.
- `kika.endf.resonance_covariance`: the ranges, the states and the results of a run.
- `kika.endf.cross_section_covariance`: the sum with MF 31 and MF 33.

These modules are kika's own. A GNDS evaluation goes through its MF 2, 32 and 33 first. The
writer of that MF 32, `kika.endf.model_adapter.mf32_from_gnds`, is a translation of `toENDF6` and
`writeLCOMP2` of FUDGE's `brownies/legacy/toENDF6/covariances/modelParameters.py`; its unresolved
part is kika's own (see `NOTICE`).

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: Ch. 2, Ch. 32 (§32.3, how MF 32 and MF 33 combine), App. D.
- N. M. Larson, *Updated Users' Guide for SAMMY: Multilevel R-Matrix Fits to Neutron Data Using
  Bayes' Equations*, ORNL/TM-9179/R8, Oak Ridge National Laboratory (2008).
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: ERRORR.
