# Computing thermal inelastic scattering tables

```{admonition} At a glance
:class: note
**Computes:** at one temperature, the incoherent inelastic cross-section $\sigma_\text{in}(E)$
on THERMR's incident grid, refined where the tables need it, and, at each incident energy,
the outgoing-energy table (pdf and
cdf) with 32 to 256 equiprobable cosines at each outgoing energy: the "continuous" representation
of OpenMC's thermal files (ACER `iwt=2`). From a tabulated $S(\alpha,\beta)$, or from the
closed-form free gas of one nuclide.

**Applies to:** the incoherent inelastic law of a thermal scattering evaluation (ENDF-6
MF 7/MT 4, NSUB=12, or the thermal neutron scattering law of a GNDS file); for the free gas, the
elastic cross-section of an incident-neutron evaluation broadened to the temperature.

**Entry points:** {py:func}`kika.processing.thermal.inelasticTables`,
{py:func}`kika.processing.thermal.freeGasTables`,
{py:class}`kika.processing.thermal.ThermalInelasticOptions`,
{py:func}`kika.hdf5.thermal_processing.processThermal` (the whole OpenMC thermal file).

**Status:** experimental.
```

```{versionchanged} unreleased
The incident grid is refined until the spectrum and the angles hold between two energies, the number of
cosines is chosen in each table, the zeros of $S$ and the steps of the density are kept from smearing the spectrum, a crystal is
read below the first $\alpha$ with its Debye-Waller integral, and the table ends at $E_\text{max}$ (`CHANGELOG.md`, *Unreleased*).
```

## Background

Below a few eV a neutron scatters off a bound atom, and the energy and angle it leaves
with depend on the motion of the lattice or molecule. An evaluation states this through
the scattering law $S(\alpha,\beta,T)$ of the principal atom (ENDF-6 §7.4), a function of
the dimensionless momentum and energy transfers

$$
\alpha = \frac{E + E' - 2\mu\sqrt{E E'}}{A\,kT}, \qquad \beta = \frac{E' - E}{kT},
$$ (eq-thermal-scattering-tables-alpha-beta)

where $E$ and $E'$ are the incident and outgoing neutron energies (eV, laboratory frame),
$\mu$ the cosine of the scattering angle, $A$ the ratio of the principal atom's mass to
the neutron's, $T$ the material temperature and $k$ Boltzmann's constant. For a
symmetric law the double-differential cross-section per principal atom is

$$
\sigma(E \to E', \mu) = \frac{\sigma_b}{2kT}\sqrt{\frac{E'}{E}}\;
S(\alpha, |\beta|)\, e^{-\beta/2},
$$ (eq-thermal-scattering-tables-ddxs)

with $\sigma_b = \sigma_\text{free}\,((A+1)/A)^2$ the bound-atom cross-section. Where
$S$ is not tabulated, ENDF-6 §7.4 replaces it by the short-collision-time (SCT)
approximation, a Gaussian in $\alpha - |\beta|$ with an effective temperature $T_\text{eff}$.
The free gas is the same law for an unbound nucleus, in closed form:

$$
S_\text{fg}(\alpha,\beta) = \frac{1}{\sqrt{4\pi\alpha}}\,
\exp\!\left[-\frac{(\alpha+\beta)^2}{4\alpha}\right].
$$ (eq-thermal-scattering-tables-free-gas)

A Monte Carlo code does not evaluate {eq}`eq-thermal-scattering-tables-ddxs`: it samples
tables. NJOY's THERMR integrates the law into $\sigma(E\to E')$ and equiprobable cosines on
an adaptive grid, and ACER turns that into a normalised outgoing-energy table per incident
energy (MacFarlane et al. 2017, THERMR and ACER chapters). OpenMC's thermal files are
those tables. kika computes them itself, without NJOY. The elastic part of the same evaluation is the
subject of {doc}`thermal-scattering`.

## What it computes

**From $S(\alpha,\beta)$.** Input: the model's incoherent inelastic law and one temperature
the law tabulates. Output, at each incident energy $E_i$ of THERMR's grid below the law's
upper energy $E_\text{max}$, at $E_\text{max}$ itself, and at the energies added between them (see *Refining the
incident grid*):

- the cross-section $\sigma_\text{in}(E_i)/n_\text{mix}$, where
  $\sigma_\text{in}(E) = \int\!\!\int \sigma(E\to E',\mu)\,d\mu\,dE'$ is computed per
  principal atom and $n_\text{mix}$ is the number of atoms whose scattering the law holds per principal one;
- the outgoing-energy table $\{E'_j, p_j, c_j\}$, a density $p$ normalised to 1 and
  linear between nodes, with its cumulative $c$;
- at each $E'_j$, $N$ cosines $\bar\mu_k$ ($N$ is 32, 64, 128 or 256, the same in the whole table), each the mean
  of $\mu$ over one $N$-th of the angular distribution at $(E_i, E'_j)$:

$$
\bar\mu_k = \frac{N}{\sigma(E\to E')}\int_{\mu_{k-1}}^{\mu_k} \mu\,
\sigma(E \to E', \mu)\, d\mu,
\qquad \int_{\mu_{k-1}}^{\mu_k} \sigma(E\to E',\mu)\,d\mu = \frac{\sigma(E\to E')}{N},
$$ (eq-thermal-scattering-tables-cosines)

with $\mu_0 = -1$, $\mu_N = 1$ and $\sigma(E\to E') = \int_{-1}^{1}\sigma(E\to E',\mu)\,d\mu$.

**For the free gas.** Input: the nuclide's mass ratio $A$, its elastic cross-section at
the temperature, and an upper limit $E_\text{max}$ (10 eV by default). The incident energies are those of THERMR's
grid below it, so the table ends at the last of them (9.85 eV by default). The distributions are those of
{eq}`eq-thermal-scattering-tables-free-gas` for a free cross-section of 1 b
($\sigma_b = ((A+1)/A)^2$). The cross-section carried is not their integral: it is the
nuclide's elastic cross-section at the temperature, read lin-lin at each incident energy
and divided by $n_\text{mix}$, as THERMR writes it for the free gas.

The result is returned as model forms: the cross-section as an `XYs1d` on the incident
energies, the distribution as an `EnergyAngularMC` (outgoing-energy tables, and per
outgoing energy a set of equiprobable discrete cosines), and the highest incident energy.

## Method

The S(α,β) path reproduces THERMR (`calcem`, `sigl`, `sig`, `terpq`) and ACER
(`acesix` with `iwt=2`) step by step at each incident energy, with their roundings of the density and the cosines, and
adds incident energies where THERMR's fixed grid is too coarse; the reasons are under
*Conventions and choices*. The outgoing grid is also tested in $P_2$ and $P_3$. The outgoing energies are not rounded, and
the merge keeps both sides of a step of the density; no panel is left whole because its area is small, and the edges of the rule for
liquids are nodes. Below the first $\alpha$ of the table, a crystal is read with the Debye-Waller integral of its elastic part. There are two departures in the integral over $\mu$: a panel that holds
more than three nodes of the $\alpha$ table is always halved, and where THERMR's `sigl` stops with
"no legal solution" for a cosine bin, kika takes the end of the panel and goes on. The free-gas path
refines THERMR's incident grid by the same rule, keeps its outgoing panels and replaces the angular integration and
the final table by exact ones.

### Inputs from the scattering law

At the requested temperature $T$ the nearest $S$ table of the law is used, and it must lie within $T/500$; there is no
interpolation in temperature. The table is stored as $\ell = \ln S$, and $S \le e^{-225}$
counts as zero.

A zero inside the grid stands for some value no larger than the smallest $s$ of the table. At
an energy loss $|\beta| kT$ such a value adds at most about $(E_\text{max}/kT)\,e^{|\beta|/2}\,s$
of the cross-section, so with

$$
\beta^* = 2\left[\ln\!\left(10^{-4}\,\frac{kT}{E_\text{max}}\right) - \ln s\right]
$$ (eq-thermal-scattering-tables-zeros)

a zero at $|\beta| \le \beta^*$ cannot matter and is read as $s$. A zero beyond is stored as
$\ell = -225$ and its cells go to the short-collision-time law below. With `lasym=1` only
the side where the neutron loses energy counts. The report says how many zeros went each way,
and how many were positive values under $e^{-225}$.

The other inputs are taken from the principal atom: $A$ (by
default its mass over the neutron mass; {py:func}`kika.hdf5.thermal_processing.processThermal`
passes B(3) of MF 7/MT 4 exactly as the tape states it), $\sigma_b$,
$kT_\text{eff} = k\,T_\text{eff}(T)$ (or $kT$ when the law states none), $E_\text{max}$,
whether $S$ is symmetric (`lasym`) and whether it was computed at $T_0 = 0.0253/k$
(`lat`, the model's `calculatedAtThermal`). Here $k = 8.617333262\times10^{-5}$ eV/K.

A secondary atom enters only when it follows the SCT approximation: its mass ratio $A_2$,
its effective temperature, and the weight $\sigma_{b2} n_2/n_\text{p}$, its bound cross-section
times the $n_2$ atoms of its kind per molecule over the $n_\text{p}$ principal ones. A secondary
free-gas atom is not used.

Two constants say how $S$ is read below the first $\alpha$ of the table. When the evaluation has an incoherent elastic part (MF 7/MT 2 with
LTHR = 2 or 3), the scatterer is a crystal. That part is $d\sigma/d\mu = \tfrac{\sigma_b}{2}\,e^{-2EW'(T)(1-\mu)}$ (ENDF-6 §7.2), with $W'(T)$ the
Debye-Waller integral in 1/eV. At $E'=E$ the exponent is $-\lambda\alpha$, with

$$
\lambda = A\,W'(T)\,kT \qquad (kT_0 \text{ instead of } kT \text{ with } \texttt{lat=1}).
$$ (eq-thermal-scattering-tables-lambda)

{py:func}`kika.hdf5.thermal_processing.processThermal` passes the $W'(T)$ of the evaluation. {py:func}`kika.processing.thermal.inelasticTables`
takes it as `debyeWaller`, and called without it reads $S$ as THERMR does.

Without $W'$ (a liquid, or a crystal whose elastic part is only coherent), if $\ell(\alpha_1,\beta_1) > \ell(\alpha_2,\beta_1)$, that is, if $S$
falls with $\alpha$ at $\beta=0$, the diffusion constant is

$$
c_\text{liq} = \frac{\big[\ell(\alpha_1,\beta_1) - \ell(\alpha_1,\beta_2)\big]\,\alpha_1}{\beta_2^2},
$$ (eq-thermal-scattering-tables-cliq)

and $c_\text{liq} = 0$ otherwise.

### The double-differential cross-section

For given $(E, E', \mu)$, $\alpha$ and $\beta$ follow {eq}`eq-thermal-scattering-tables-alpha-beta`
with $kT$ the temperature of the table, and $\alpha$ is floored at $10^{-6}$. With `lat=1`,
the values used to look up the table are $\tilde\alpha = \alpha\,kT/kT_0$ and
$\tilde\beta = |\beta|\,kT/kT_0$; the factor $e^{-\beta/2}$ always takes the unscaled
$\beta$. With `lasym=1` the lookup uses the signed $\beta$.

- **SCT** when $\tilde\alpha > \alpha_\text{max}$, when $\tilde\beta$ is outside the
  $\beta$ grid, or when any corner of the cell holds $\ell = -225$ and the diffusion case below does not apply:

$$
\sigma = \frac{\sigma_b}{2kT}\sqrt{\frac{E'}{E}}\,
\frac{\exp\!\left[-\dfrac{(\alpha-|\beta|)^2\,kT}{4\alpha\,kT_\text{eff}} - \dfrac{|\beta|+\beta}{2}\right]}
{\sqrt{4\pi\alpha\,kT_\text{eff}/kT}},
$$ (eq-thermal-scattering-tables-sct)

  plus the same term with $\sigma_{b2} n_2/n_\text{p}$, $\alpha A/A_2$ and the secondary's
  $T_\text{eff}$ when there is an SCT secondary.
- **Diffusion** when $c_\text{liq}\ne 0$, $\tilde\alpha < \alpha_1$, `lasym=0` and
  $\tilde\beta \le 0.2$:
  $\ell = \ell(\alpha_1,\beta_1) + \tfrac12\ln(\alpha_1/\tilde\alpha) - c_\text{liq}\tilde\beta^2/\tilde\alpha$,
  floored at $-225$.
- **Crystal** when the evaluation gives $W'$ and $\tilde\alpha < \alpha_1$: the first row, scaled,

$$
S(\tilde\alpha,\beta) = S(\alpha_1,\beta)\,\frac{1-e^{-\lambda\tilde\alpha}}{1-e^{-\lambda\alpha_1}},
$$ (eq-thermal-scattering-tables-crystal)

  with $S(\alpha_1,\beta)$ interpolated in $\beta$ as in the next case.
- **Table** otherwise. With $i$, $j$ the cells holding $\tilde\alpha$ and $\tilde\beta$
  (moved one node down when they are the last cell), $\ell$ is interpolated by three-point
  quadratics: first in $\alpha$ through nodes $i, i+1, i+2$ on rows $j$, $j+1$, $j+2$,
  then in $\beta$ through the three results. Each quadratic falls back as THERMR's
  `terpq` does: below the first node, constant if the function decreases, else $\ell$
  linear in $\ln x$; above the last node, constant if the function increases, else
  linear; lin-lin by halves when two neighbouring values differ by more than 2; and the
  result is floored at $-225$.

Then $\sigma = \frac{\sigma_b}{2kT}\sqrt{E'/E}\,e^{\ell - \beta/2}$, zero when
$\ell - \beta/2 \le -225$, and any value below $10^{-10}$ is set to zero.

### Angular integration and cosines

At each $(E, E')$ the cosine axis is linearised twice, on a stack of at most 20 points
starting from $\{-1, \mu_0, +1\}$, where

$$
\mu_0 = \frac{E + E' - \big(\sqrt{1+b^2}-1\big)A\,kT}{2\sqrt{EE'}}, \qquad b = |\beta|
\ (\times kT/kT_0 \text{ with } \texttt{lat=1}),
$$ (eq-thermal-scattering-tables-mu0)

replaced by 0.99 when $|\mu_0| > 1 - 10^{-3}$ and by 0 when $E' = 0$. A midpoint (rounded
to 8 significant figures) is accepted when
$|\sigma(\mu_m) - \bar\sigma| \le \tau\,|\sigma(\mu_m)| + \tau\,\sigma_\text{max}/50$, the two
end values differ by at most $\bar\sigma + \sigma_\text{max}/100$ and the interval is
shorter than 0.5, or when the interval is shorter than $10^{-5}$. Here $\tau$ is half the
tolerance `tol`, $\bar\sigma$ the chord value and $\sigma_\text{max} \ge 10^{-3}$ the
largest of the three starting values. The first pass gives
$\sigma(E\to E')$ by trapezoids; below $10^{-32}$ everything at that $E'$ is zero. The
second pass splits the same piecewise-linear $\sigma(\mu)$ into 64 bins of equal area (256 when 64 are not enough),
each edge found by solving the panel's quadratic area equation (its linear form when the
relative slope is below $10^{-3}$), and stores the mean cosine of each bin
{eq}`eq-thermal-scattering-tables-cosines`, integrated exactly on the linear panels. The means of
$P_2(\mu)$ and $P_3(\mu)$ over the whole row are integrated on the same panels and kept next to the cosines.

### Outgoing-energy grid and cross-section

The incident energies are THERMR's fixed grid of 118 values from $10^{-5}$ to 10 eV
({py:data}`kika.processing.thermal.EGRID`), each rounded to 8 significant figures,
stopping at the first one above $E_\text{max}$ or within $10^{-5}$ eV of it. For a law
$S(\alpha,\beta)$, $E_\text{max}$ is the last one. At each $E$:

1. The first outgoing point is $E' = 0$, where $\sigma(E\to E') = 0$.
2. Panels end at $E' = E \mp \beta_j kT$ for every tabulated $\beta_j$ (with `lat=1`,
   $kT_0$ instead of $kT$; with `lasym=1`, only $E + \beta_j kT$), skipping nodes not above
   the previous one. The node at $E' = E$ is two nodes, at $E(1 \mp 10^{-10})$. Where the rule for
   liquids of {eq}`eq-thermal-scattering-tables-cliq` applies, its edges $\tilde\beta = 0.2$ are nodes too.
3. Each panel is bisected (stack of 20, down to a relative width of $10^{-10}$). A midpoint is accepted
   when $\sigma(E\to E')$ is within `tol` of the chord relatively, each cosine and the row's means of $P_2$ and $P_3$ within
   `tol` absolutely, and the sum of the cosines within
   $2\,\texttt{tol}\,|\sum_k\bar\mu_k| + 10^{-5}$. The panel between the two nodes at $E' = E$ is not subdivided.
   At a step of the density the stack can end first: at twelve incident energies of each table of ENDF/B-VIII.1 and JEFF-4.0,
   the panels it leaves hold at most $4\times10^{-7}$ of $\sigma_\text{in}$ (measured 2026-12-23).
4. $\sigma_\text{in}(E)$ is the trapezoid sum of $\sigma(E\to E')$ over the accepted
   points, rounded to 9 figures. Stored values carry THERMR's rounding (9 figures, 8
   below $10^{-9}$) and cosines are clipped to $[-1, 1]$. The last point, at
   $E + \beta_\text{max}kT$, is set to zero, and the table ends one point after the last
   non-zero $\sigma(E\to E')$.

The incident energies are finally stored as an ACE file states them (MeV to 12
significant figures, read back in eV).

### From THERMR's points to the Monte Carlo table

On the S(α,β) path the points then go through what THERMR leaves on its tape and what
ACER does with it, but for the outgoing energies and the steps:

1. **The tape.** The density is divided by $\sigma_\text{in}(E)$ and rounded to 7
   significant figures (6 below $10^{-9}$); the density and the cosines are then rounded as NJOY's
   11-column ENDF writer prints them (for positive values, 8 decimals between 0.1 and 1 and 9 figures from
   there to $10^7$; else 7, 6 or 5 figures by exponent width). The outgoing energies are not rounded.
2. **ACER `iwt=2`.** The cosines of the first and last points are copied from their
   neighbours (where $\sigma = 0$ they carry no information). Walking up in $E'$, the
   trapezoid area since the last written point is accumulated, and a point is written as
   soon as it exceeds $10^{-6}$ of the (unit) total; intervals below that are merged into
   the next. The merge must not smear a step of the density: when the chord from the last written point (or the first of the table) to the next one holds
   an area that differs from the accumulated one by more than $10^{-6}$, the last merged point is written first. Each written point carries $E'$, its density, its interval area and THERMR's
   cosines at that $E'$. Then $c_j = \sum_{l\le j} a_l / \sum_l a_l$ and
   $p_j = y_j/\sum_l a_l$. The point $E' = 0$ is never written, so $c_1 > 0$.
3. **OpenMC's form.** The cosines are sorted. When $c_1 > 0$, a point $E' = 0$ with
   $p = c = 0$ and isotropic cosines $-1 + (2k-1)/N$ is put in front, as OpenMC's
   `from_ace` does.

### How many cosines

Two readings of the cosines exist: MCNP takes them as they are, and OpenMC spreads each one toward its
neighbours. Both keep the mean of $\mu$ exact and lose part of $P_2$ and $P_3$, the first reading more. With
$P_l^{(N)}(E')$ the mean of $P_l$ over the $N$ cosines at $E'$ and $P_l(E')$ the row's own mean, the error at one
incident energy is

$$
\varepsilon_N = \max_{l=2,3}\;\max_{x}\;\left\lvert \int_0^{x} \big[P_l^{(N)}(E') - P_l(E')\big]\,p(E')\,dE' \right\rvert .
$$ (eq-thermal-scattering-tables-cosine-error)

The kernel computes 64 cosines, and 32 are their means two by two. The table stores 32 when
$\varepsilon_{32} \le 2\times10^{-3}$ at every incident energy, and 64 when only $\varepsilon_{64}$ is. If 64 are not
enough, the whole table is computed again with 256 cosines and stores 128 or 256 by the same test. If 256 are not enough,
the run stops and says at which energy.

### Refining the incident grid

The energies of THERMR's grid are kept, and nodes are added between them, in the same way for a law
$S(\alpha,\beta)$ and for the free gas. For each interval $[E_a, E_b]$ the trial is the arithmetic midpoint $E_m$,
rounded to 8 significant figures, and its table is computed as above. The trial becomes a node when reading its
neighbours there misses it. The cross-section is read lin-lin:

$$
\left\lvert \frac{\sigma_a + \sigma_b}{2\,\sigma_m} - 1 \right\rvert > 10^{-3} .
$$ (eq-thermal-scattering-tables-incident)

The spectrum is read as OpenMC reads it: from the table of the closer incident energy $E_n$ (at the midpoint either
neighbour can be the closer one, so both are tested), with the sampled energy $E'_n$ moved to

$$
E' = \begin{cases} E'_n\,(2E_m/E_n - 1) & E'_n < E_n/2 \\ E'_n + E_m - E_n & \text{otherwise.} \end{cases}
$$ (eq-thermal-scattering-tables-shift)

With $C(E')$ the cumulative of the moved spectrum, $C_m(E')$ that of the midpoint's own table, and
$M_l(E') = \int_0^{E'} P_l(\epsilon)\,p(\epsilon)\,d\epsilon$ the Legendre moment accumulated along each, the trial is
also kept when, at some outgoing energy of its table,

$$
\lvert C - C_m \rvert > 8\times10^{-3} \quad\text{or}\quad
\lvert M_l - M_{l,m} \rvert > 4\times10^{-3}, \quad l = 1, 2, 3 .
$$ (eq-thermal-scattering-tables-spectrum)

The moments of the neighbour are tested twice, with those of its own density in $\mu$ and with those of the cosines
the table stores. Both halves of an interval that got a node are tried again. An interval narrower than $10^{-4}$ of its energy is
not halved; if it still misses, the run stops and names its two energies.

### The free gas

The free-gas path differs from the above in four places.

- **Kernel.** $\sigma = \frac{\sigma_b}{2kT}\sqrt{E'/E}\,S_\text{fg}$ with
  {eq}`eq-thermal-scattering-tables-free-gas`, $\sigma_b = ((A+1)/A)^2$, no floor on
  $\alpha$, and the $\beta$ panels on THERMR's fixed free-gas grid of 45 values from 0 to
  3500 ({py:data}`kika.processing.thermal.FREE_GAS_BETA`).
- **Angular integration, in closed form.** With $u = \sqrt\alpha$, $d\alpha = 2u\,du$
  removes the $1/\sqrt\alpha$ singularity at $E' = E$, $\mu = 1$, and

$$
\sigma(E \to E') = \frac{\sigma_b A}{4E\sqrt\pi}\, M(u_-, u_+), \qquad
M(a,b) = \int_a^b e^{-p(u)^2}\,du, \quad p(u) = \frac{u + \beta/u}{2},
$$ (eq-thermal-scattering-tables-fg-sigma)

  over $u_\pm = (\sqrt{E'} \pm \sqrt{E})/\sqrt{AkT}$ (absolute value for $u_-$), with

$$
M(a,b) = \frac{\sqrt\pi}{2}\Big\{\operatorname{erf}p(b) - \operatorname{erf}p(a)
+ e^{-\beta}\big[\operatorname{erf}q(b) - \operatorname{erf}q(a)\big]\Big\}, \qquad
q(u) = \frac{u - \beta/u}{2}.
$$ (eq-thermal-scattering-tables-fg-mass)

  The differences are taken with `erfc` on tails of one sign, and for $\beta < 0$ the
  second term through the scaled complementary error function, which avoids overflow; an
  interval narrower than $10^{-5}\max(1,b)$, or one where the two terms cancel to below
  $10^{-8}$ of their size, uses an 8-point Gauss-Legendre rule instead. The cosine is
  $\mu(u) = 1 - (u^2 - u_-^2)\,AkT/(2\sqrt{EE'})$. The 64 bin edges are found by
  Newton's method on $M$, bisecting where a step leaves the bracket, and each bin's mean cosine by adaptive
  8-point Gauss-Legendre quadrature to $10^{-11}$ of the bin's mass. The row's means of $P_2$ and $P_3$ use
  the same quadrature to $10^{-7}$. At $E' = 0$ the cosines
  are the isotropic midpoints.
- **Outgoing grid.** With the scale
  $\sigma_\text{pk} = \frac{\sigma_b A}{4E}\operatorname{erf}\sqrt{E/(AkT)}$, the cosine
  tests are skipped where $\sigma(E\to E') < 10^{-12}\sigma_\text{pk}$ and
  $\texttt{tol}\cdot10^{-8}\sigma_\text{pk}$ is added to the cross-section test.
- **Table.** No tape rounding and no ACER merge: $p$ and $c$ are built from the same
  trapezoid areas on the accepted grid, $c_j = \sum_{l<j} a_l/\sum_l a_l$,
  $p_j = y_j/\sum_l a_l$ (with $a_l$ the area between points $l$ and $l+1$), so that the
  density and its cumulative describe the same mass. The cosines are clipped to
  $[-1, 1]$ and those of the end points are kept as computed. A negative density, or a
  zero total, raises.

The incident energies (THERMR's, then the trial nodes of each refinement pass) are each
computed independently, whole energies per thread (`workers`, by default up to 8), and the
tables do not depend on their number.

## Conventions and choices

- **The outgoing nodes and the bisection are THERMR's and the merge ACER's, with both sides of a step kept.** The kernel they integrate is the right
  one, and with the bisection, the rounding of the values and the $10^{-6}$ merge the tables stay within the promise
  (see *Validation*). *Panels of outgoing energy*, below, says where the panels differ. The 20-point stacks, which limit the resolution of long panels, come with them. The points themselves are not
  those of the official files, because 64 cosines are tested where NJOY's users ask for 16. Where the
  tabulated $S$ gives way to the short-collision-time law the density has a step, two points with almost no area between them. ACER's merge drops the
  second, and NJOY's tape rounding can make the two energies equal; the straight line left spreads the step over the next
  interval. That costs $10^{-3}$ of the first three Legendre moments in para-hydrogen at 14 K. Keeping both sides needs the two
  energies as computed, so the outgoing energies are not rounded.
- **$S$ is read by quadratics in $\ln S$, whatever law the tape states.** All 1046 tapes of
  ENDF/B-VIII.0, VIII.1 and JEFF-4.0 state $\ln S$ linear in $\alpha$ and in $\beta$
  (INT = 4), and FUDGE reads them so. $S$ is a smooth function put on a grid, and the straight
  lines recover it worst. In the columns where the sum rules can be tested, the median error of the
  zeroth moment in $\beta$ is $4.0\times10^{-3}$ with INT = 4 and $6.7\times10^{-4}$ with the
  quadratics in ENDF/B-VIII.1 ($4.6\times10^{-3}$ and $8.9\times10^{-4}$ in JEFF-4.0). With
  exact laws put on the grids of 13 tapes, the median error of the cross-section is
  $1.8\times10^{-3}$ and $4.4\times10^{-4}$ (measured 2026-12-22). A monotone cubic does as well as the
  quadratics. The quadratics are THERMR's (`terpq`), and so is their fall back to a straight
  line where $\ln S$ jumps by more than 2, which has no derivation. NJOY and FRENDY read $S$ the
  same way.
- **Below the first $\alpha$.** A slow neutron, or one that hardly changes its momentum, scatters below $\alpha_1$. In a liquid $S$ is there the peak of a free
  translation, which grows as $1/\sqrt\alpha$, and THERMR's rule for liquids (*Diffusion*, above) has that form. THERMR applies it whenever
  $S(\alpha,0)$ falls between the first two $\alpha$, and that also happens in a crystal whose grid starts too high. Where $S$ rises instead, THERMR extends
  it as a power of $\alpha$, with the slope between the first two nodes, which is too small once several phonons share the first row. In a harmonic crystal,
  without interference between atoms, the inelastic part vanishes with $\alpha$ and the elastic part takes the rest:
  $\int_{-\infty}^{\infty} e^{-\beta/2}S(\alpha,|\beta|)\,d\beta = 1 - e^{-\lambda\alpha}$, with the $\lambda$ of {eq}`eq-thermal-scattering-tables-lambda`.
  {eq}`eq-thermal-scattering-tables-crystal` gives the integral that dependence on $\alpha$, needs nothing that is not on the tape and is continuous at $\alpha_1$.
  FUDGE extends each row of $\beta$ as a power of $\alpha$, crystals and liquids alike.

  The elastic and the inelastic part of a tape agree on $\lambda$: at $\lambda\alpha \approx 1$ the integral is within 1 % of $1 - e^{-\lambda\alpha}$ in 240 of
  the 255 tables of ENDF/B-VIII.1 and JEFF-4.0 tested (first and last temperature of each tape). The worst are toluene and mesitylene at 20 K, 30 % and 26 % low, whose
  $S$ is zero above 0.23 eV, and H in ice, 8 % low, all of JEFF-4.0. Their grids start low enough for the reading not to matter. On 1347 tables of those libraries (every material and
  temperature, isotopes of one element counted once) the inelastic cross-section moves by less than $10^{-4}$ where $\lambda\alpha_1 < 0.01$, which is 1180 of them. It
  moves by more than 1 % in 26, all of Ca in CaH₂ and of Zr in ZrH₁.₅ and ZrH₂ of JEFF-4.0, whose $\lambda\alpha_1$ goes from 0.08 to 9. For Ca in
  CaH₂ at 296 K ($\lambda\alpha_1 = 2.3$), THERMR's rule gives 0.570 b of inelastic scattering per barn of bound cross-section at 0.0253 eV and
  kika 0.138 b. The evaluation of the same material in ENDF/B-VIII.1, whose grid starts lower, gives 0.152 b at 293.6 K (measured 2026-12-24).
- **The integral over $\mu$ visits the $\alpha$ table.** `sigl` starts from three cosines and accepts a
  panel when its midpoint lies close to the chord, so it can step over peaks of $S(\alpha)$. In
  beryllium metal with coherent one-phonon scattering (ENDF/B-VIII.1, 77 K) that rule loses 5.8 % of the area at one
  outgoing energy, and leaves the cross-section up to $3\times10^{-3}$ low between 4 and
  22 meV (measured 2026-12-22). With at most three $\alpha$ nodes per panel no peak of the table can be stepped over.
- **The outgoing grid is tested in $P_2$ and $P_3$.** Near $\mu = 1$ the slope of $P_3$ is 6, so cosines that are each
  within `tol` of their chord can leave the third moment off by several times that. THERMR tests only the density and
  the cosines. Where a light nuclide scatters nearly forward that is not enough: with its test alone, the accumulated $P_2$ of
  the free gas of hydrogen at 20 K and 9 eV is off by 0.019 and $P_3$ by 0.008 (measured 2026-12-22). The test in $P_2$ and $P_3$
  costs that table 23 % more outgoing points, para-hydrogen 0.8 % and most tables none.
- **The number of cosines is checked, not chosen.** The aim is $3\times10^{-3}$ in the first three Legendre
  moments accumulated over the spectrum, in the worse of the two readings, and OpenMC's 16 cosines
  miss it in all of 22 tables of 13 tapes (measured 2026-12-22). With 32 four of the 22 miss it, the worst
  ($7.5\times10^{-3}$) in para-hydrogen at 14 K; with 64 none does.
  {eq}`eq-thermal-scattering-tables-cosine-error` sees the cosines alone, and not the integral over $\mu$ nor
  the outgoing grid, which is why its limit is
  $2\times10^{-3}$. More cosines than a table needs only make it larger. Solid methane at 22 K (ENDF/B-VIII.1) needs 256.
  Its $S(\alpha,\beta)$ ends at $\alpha = 500$, where the short-collision-time law that ENDF-6 prescribes beyond
  it is up to $10^{8}$ times higher. Near 0.3 eV the angular distribution is then a forward peak and, across an empty gap, a
  backward tail with about 1 % of the probability, and the one cosine whose bin holds part of both lies in the gap. NJOY
  takes the number from the input, FRENDY uses 30 and FUDGE 20, and none of the three tests it.
- **The table of a law $S(\alpha,\beta)$ ends at $E_\text{max}$.** The law holds up to there, and above the last node a
  transport code goes back to the free atom. The free gas is that free atom, so its table needs no last node of its own. THERMR and ACER end at the last of the 118
  energies below it (9.85 eV for a law that holds up to 10 eV), FRENDY goes on to 10 eV
  whatever $E_\text{max}$ is, and FUDGE takes $E_\text{max}$ but no more than 5 eV.
- **The incident grid is refined until the reader's error is small.** A transport code reads the
  cross-section lin-lin between two incident energies and samples the spectrum of the closer one, so the
  spacing of the grid is part of the data. The promise is $10^{-3}$ in the cross-section, $10^{-2}$ in the cumulative
  of the spectrum and $5\times10^{-3}$ in its first three Legendre moments. The limits of the test are lower than that because
  the table at the midpoint, which stands for the exact one, has an error of its own. THERMR uses a fixed list, and FRENDY and FUDGE
  add energies where the cross-section needs them, without testing the spectrum. {numref}`fig-thermal-incident-grid` shows what the fixed list costs in light water. Read half way between THERMR's 118 energies, the free gas of hydrogen at 293.6 K misses the promise in 32 of 117
  intervals for the cross-section, 70 for the cumulative and 77 for the moments, and the elastic cross-section of
  U-238 reads as 4.5 b beside the 6.67 eV resonance where it is 0.58 b (ENDF/B-VIII.1, measured 2026-12-22).
  kika keeps every THERMR node, so that the tables still compare with NJOY's node by node. The cost, over the scattering laws of
  ENDF/B-VIII.1 and JEFF-4.0, is 1.6 to 8.7 times as many incident energies as THERMR, 2.0 in the median table and the most in para-hydrogen (measured 2026-12-23).

  ```{figure} /_static/methods/thermal_incident_grid.*
  :name: fig-thermal-incident-grid

  H in H₂O of ENDF/B-VIII.1 at 293.6 K, read half way between two incident energies. Top: relative error of the
  lin-lin cross-section. Bottom: largest error of the cumulative of the spectrum taken from either neighbour. The dashed
  lines are the promise. Look at how many circles (THERMR's fixed grid) lie above them, and at the dots (kika's refined grid), all below.
  ```

- **The cross-section is the integral at each incident energy.** THERMR writes
  $\sigma_\text{in}$ Lagrange-interpolated (order 5) onto the principal nuclide's PENDF
  grid, and ACER reads it back lin-lin at the incident energies. kika keeps the direct
  integral, so the thermal table does not depend on the neutron evaluation of the
  principal nuclide.
- **What $S = 0$ means.** ENDF-6 does not say what a zero inside the grid is. In cold tapes most
  are underflow at large energy losses, where the true $e^{-\beta/2}S$ is not small.
  NJOY, and FRENDY after it, read a zero as $e^{-225}$ when $A\tilde\alpha$ and $\tilde\beta$ are
  under 30 in the units of the file. With `lat=1` at 20 K that reaches
  $\beta = 440$, and the spectrum it writes can hold more area than its
  cross-section: 39 % more for potassium (`K_1160` of JEFF-4.0) at 4.9 eV (NJOY 2016.78, measured 2026-12-22). FUDGE takes the short-collision-time law for a whole row of zeros and
  $10^{-90}$ for the others. kika decides with the bound above. The cut at $-225$ is THERMR's.
- **Secondary atoms.** An SCT secondary counts all its atoms per molecule, as the B array of
  ENDF-6 states it ($M_n\sigma_{fn}$). THERMR divides by $M_n$. On the benzene
  and SiO₂ of ENDF/B-VIII.1 the two cross-sections differ by at most $5\times10^{-7}$, because
  the short-collision-time law hardly enters below $E_\text{max}$. A free-gas secondary is not in the table, as in THERMR.
- **Panels of outgoing energy.** THERMR rounds $E'$ to 8 figures and leaves a panel whole when the trapezoid between its
  end points holds less than $5\times10^{-7}$ b. The first is too coarse for the diffusion peak of a liquid at
  $E' = E$: for hydrogen in paraffinic oil (ENDF/B-VIII.1, 293.6 K) it adds 1.4 % to the cross-section at 4.9 eV,
  where kika is within 0.01 % of a direct integration of the kernel. The second misses the mass inside a panel whose
  density steps at one end, as it does where the short-collision-time law gives way to the table. In diamond at 20 K (JEFF-4.0) the cross-section is $3\times10^{-5}$ b at
  4.5 meV, so that one such panel can be 1.7 % of it, and THERMR's cumulative is off by up to $8\times10^{-3}$ below 10 meV.
  kika keeps $E'$ unrounded and has no area threshold (NJOY 2016.78, `tol` $= 10^{-3}$, measured 2026-12-23).
- **No temperature interpolation.** $S(\alpha,\beta)$ is used only at the temperatures it
  is tabulated at, as THERMR requires: interpolating a scattering law in temperature is a
  physics choice that the evaluation does not make, and OpenMC already interpolates
  between the temperatures of a library. kika takes the nearest one. THERMR takes the first within $T/500$, and with it its $kT$, so
  that from 500 K, on a tape with temperatures 1 K apart, it gives the table of the lower one (NJOY 2016.78, read in `calcem`).
- **The free gas does not reproduce THERMR.** THERMR integrates the free-gas kernel over
  $\mu$ with the same piecewise-linear panels and the $\alpha \ge 10^{-6}$ floor as for a
  tabulated law, which clips the integrable singularity at $E' = E$, $\mu = 1$; its
  $5\times10^{-7}$ area threshold leaves the low-$E'$ tails of the higher incident
  energies unrefined; and ACER's merge can join a non-zero density to a distant zero, so
  that the table's cdf no longer integrates its pdf. Against a direct quadrature of the kernel for U-238 at 1200 K,
  between $10^{-5}$ and $2\times10^{-4}$ eV, THERMR's cumulative in $E'$ is off by 2.8 to $4.4\times10^{-3}$ and kika's by
  at most $1.5\times10^{-4}$ (NJOY 2016.78, `tol` $= 10^{-3}$, measured 2026-12-22).
  kika integrates the angle in closed form, {eq}`eq-thermal-scattering-tables-fg-mass`,
  refines the tails against the peak scale, and builds pdf and cdf from the same areas.
  The free-gas law, the $\beta$ panels and the cross-section (the
  broadened elastic) are THERMR's.
- **The free-gas cross-section is the broadened elastic, not the kernel's integral.** This
  is what THERMR writes for `iinc=1`: the kernel gives the shape, the evaluation the
  magnitude. The integral is computed and used only as the normalisation of each table.
- **The free gas scatters with a constant cross-section, and kika says where that fails.** The exact law weights each target velocity
  with the 0 K elastic at the relative energy. Beside a resonance that changes the spectrum: at 6.52 eV, next to the 6.67 eV
  resonance of U-238, the cumulative of the constant law is off by 0.36 at 293.6 K and 0.52 at 1200 K, while at 5 and 8 eV it is within
  $3\times10^{-3}$ (one Breit-Wigner level with the ENDF/B-VIII.1 parameters, measured 2026-12-22). THERMR (NJOY 2016.78) and FRENDY (2024-10-30) tabulate the same
  law and report nothing. OpenMC treats its free gas during the transport, with the resonances if asked. With $w(v_r)$ the distribution of the relative speed in the collisions of a gas of constant
  cross-section, no cumulative can be off by more than

  $$
  \Delta(E) = \frac12 \int \left\lvert \frac{\sigma_0(E_r)}{\int \sigma_0\, w\, dv_r} - 1 \right\rvert w(v_r)\, dv_r ,
  $$ (eq-thermal-scattering-tables-resonance)

  with $\sigma_0$ the elastic at 0 K and $E_r$ the energy of $v_r$. The run names every range of energy where $\Delta$ passes $10^{-2}$, with its largest value.
  The mean is taken over 201 relative speeds within five thermal widths of the neutron's, at incident energies half a thermal width apart. H-1, O-16
  and Fe-56 have no such range below 10 eV at 293.6 K or 1200 K (ENDF/B-VIII.1, measured 2026-12-23).
- **Per atom of what the law holds.** THERMR's cross-section is per principal atom, and a table
  is applied to every nuclide it names, so it is divided by
  $n_\text{mix} = (M_0 + \sum_n M_n)/M_0$ over the secondaries treated in the short-collision-time
  approximation ($a_n = 0$), all from the B array: 3 for the SiO₂ law of ENDF/B-VIII, 2 for
  benzene, 1 for every other tape of ENDF/B-VIII.0, VIII.1 and JEFF-4.0. ACER divides by a number the
  user gives, which OpenMC keeps by table name; the two agree on every tape of those names.
- **The nuclides come from the name or from the user.** No section of the evaluation says which
  nuclides a table applies to. OpenMC's registry does for its names, and any other name needs
  `nuclides=`.

## Limits and failure modes

- `ValueError`: the principal atom's kernel is not a tabulated $S(\alpha,\beta,T)$; the
  temperature is not tabulated within $T/500$; more than one SCT secondary atom;
  {py:func}`kika.processing.thermal.inelasticTables` called with `iinc≠2` or with `emax`
  set (the S(α,β) path takes the evaluation's $E_\text{max}$);
  {py:func}`kika.processing.thermal.freeGasTables` called with `iinc≠1`, a mass ratio
  $\le 0$, `emax` $\le 0$, a temperature outside $(0, 3000]$ K (above 3000 K THERMR
  rescales its incident grid, which kika does not do), an elastic table that is not two
  equal-length 1-d arrays with ascending energies, or one that does not reach an incident
  energy; a free-gas density that is negative or integrates to zero; 256 cosines that do not hold
  {eq}`eq-thermal-scattering-tables-cosine-error`; an incident interval that still misses at the least step; an $S$ with no
  value above zero at the temperature; a table with fewer than three nodes in $\alpha$ or in $\beta$.
- `HDF5FormatError` when the atoms of the short-collision-time secondaries and the principal ones do not make a whole number
  per principal atom.
- `MemoryError` when one incident energy needs more outgoing points than
  `ThermalInelasticOptions.capacity` (50 000 by default).
- `ImportError` when the compiled kernel `kika.processing._thermal_native` is missing or of another version:
  there is no Python fallback, because a pure-Python THERMR takes hours per temperature.
- Beside a resonance the free-gas spectra are those of a constant cross-section, and their cumulative can be off by up to the $\Delta$ of
  {eq}`eq-thermal-scattering-tables-resonance`: 0.72 for U-238 between 5.95 and 7.3 eV at 293.6 K (ENDF/B-VIII.1, measured 2026-12-23).
  {py:func}`kika.processing.thermal.freeGasTables` needs the elastic at 0 K to find the ranges. The processing of a neutron tape passes it.
- `ValueError` when `debyeWaller` is not positive.
- Where $\lambda\alpha_1 > 1$ the first row of a crystal holds several phonons, and its shape in $\beta$ is not that of a smaller $\alpha$. On a crystal whose law is
  known, the inelastic cross-section below 0.06 eV is between 14 % low and 26 % high with $\lambda\alpha_1 = 2.3$, and between 13 % low and 78 % high with 4.5. THERMR's
  rule for liquids makes it up to 15 times the exact one (`test_a_crystal_whose_alpha_grid_starts_high_keeps_its_cross_section`). The inelastic spectrum is less
  accurate than the cross-section. The warning on the $\alpha$ grid (*Diagnostics*) names these tables.
- The free-gas checks are on sampled energies, temperatures and mass ratios (see
  *Validation*), not a bound over every $A$, $T$ and $E$.

## Validation

The kernel's pieces are tested in `kika/processing/tests/test_thermal.py`:

- `test_sig_at_a_table_node_is_the_tabulated_s`: at a node $(\alpha_i, \beta_j)$ of a
  synthetic table, the double-differential cross-section equals
  {eq}`eq-thermal-scattering-tables-ddxs` with the tabulated $S$, to $10^{-12}$.
- `test_sigfig_is_njoys`, `test_endf11_reads_back_as_njoy_writes`: NJOY's rounding to
  significant figures and the 11-column ENDF form, on fixed values.
- `test_acer_merges_intervals_below_one_millionth_of_the_area`: intervals carrying less
  than $10^{-6}$ of the area are merged into the next point, and the cdf ends at 1.
- `test_both_sides_of_a_step_of_the_density_are_kept`: two points $10^{-9}$ eV apart with densities 1 and 0.1 both stay, with
  the area and the cosines of their own side.
- `test_a_diffusion_peak_narrower_than_eight_digits_keeps_its_area`: a peak at most $5\times10^{-6}$ of the incident energy wide keeps the bound
  cross-section, to $2\times10^{-3}$.
- `test_a_step_of_the_density_inside_the_first_panel_is_not_lost`: the density just below $\tilde\beta = 0.2$ in a law with the rule for
  liquids, against an integration over $\mu$, to $2\times10^{-3}$.
- `test_the_spectrum_does_not_depend_on_the_size_of_the_cross_section`: a law of 1 b and the same law of $10^{-5}$ b give the same
  cumulative, to $10^{-4}$.
- `test_an_alpha_grid_that_starts_out_of_reach_is_reported`: the energy and the share of the flux of the warning on the $\alpha$ grid
  (*Diagnostics*).
- `test_below_the_first_alpha_a_crystal_keeps_its_sum_rule`: the ratio of {eq}`eq-thermal-scattering-tables-crystal` to $10^{-9}$ at four
  $\alpha$, with each `lat` and `lasym`, and the table unchanged above $\alpha_1$.
- `test_the_debye_waller_factor_turns_the_rule_for_liquids_off`: which of the two constants a law gets, and {eq}`eq-thermal-scattering-tables-lambda` with both
  values of `lat`.
- `test_a_crystal_whose_alpha_grid_starts_high_keeps_its_cross_section`: a crystal whose $n$-phonon terms are Gaussians in $\beta$, so that $S$ has a closed form
  with detailed balance, recoil and the sum rule. The cross-section at five energies from $10^{-4}$ to 0.06 eV is within $3\times10^{-3}$ of the exact one with
  $\lambda\alpha_1 = 0.09$, and within the bounds of *Limits and failure modes* with 2.3 and 4.5.
- `kika/hdf5/tests/test_thermal_debye_waller.py`: `processThermal` hands $W'(T)$ over when the evaluation has it.
- `test_the_energies_where_a_resonance_spoils_the_free_gas_are_named`: {eq}`eq-thermal-scattering-tables-resonance` is zero for a
  constant cross-section and marks one range around a narrow level.
- `test_sig_free_gas_is_the_closed_form_kernel`: the free-gas kernel equals
  {eq}`eq-thermal-scattering-tables-free-gas` to $10^{-13}$.
- `test_calcem_free_gas_integral_within_the_declared_budget`: the integral of the
  free-gas tables at $T = 293.6$ K, for $A = 0.99917$, 15.858 and 236.006 and
  $E = 10^{-5}$, 0.0253 and 1.55 eV, is within $2\times10^{-3}$ (relative) of the closed
  form $\sigma/\sigma_\text{free} = (1 + 1/(2y^2))\operatorname{erf}y + e^{-y^2}/(y\sqrt\pi)$,
  $y = \sqrt{AE/kT}$.
- `test_free_gas_tables_carry_the_elastic_and_normalised_spectra`: the free-gas
  cross-section is the elastic read lin-lin at the incident energies, and every cdf ends
  at 1 to $10^{-12}$.
- `test_corrected_free_gas_pdf_and_cdf_describe_the_same_tail_mass`: the cdf increments
  equal the trapezoid areas of the pdf to $10^{-9}$, the areas sum to 1 and the pdf is
  non-negative.
- `test_free_gas_options_are_checked`: the refusals of `iinc`, temperature and elastic
  range.
- `test_the_native_ace_tables_are_the_python_loop_bit_for_bit`: the native THERMR tape
  rounding and ACER thinning equal, bit for bit, a direct Python transcription of the two
  routines, with kika's rule for steps, kept in the test, on six random tables of 400 outgoing points.
- `test_the_tables_do_not_depend_on_the_workers`: one thread and four give identical
  tables.
- `test_the_incident_grid_keeps_thermrs_nodes_and_adds_what_reading_needs`: for a cross-section, a spectrum
  and an angular distribution that change with the energy, the refined grid keeps every THERMR node, adds nodes and
  passes the test at every midpoint; tables that only move with the energy add none.
- `test_the_grid_reads_the_cosines_the_table_stores` and
  `test_an_interval_the_least_step_does_not_solve_stops_the_run`: the moments of the stored cosines count, and an unsolved
  interval raises.
- `test_a_free_gas_spectrum_read_between_two_energies_holds_the_promise`: the free gas of hydrogen at 293.6 K up to
  0.2 eV, read as OpenMC reads it at three places of one interval in four, against an independent
  quadrature of the closed-form kernel: the cumulative within $10^{-2}$ and the three moments, with the stored cosines, within
  $5\times10^{-3}$.
- `test_thermrs_grid_misses_a_one_over_v_cross_section_by_three_percent`: what the fixed grid costs a $1/v$ cross-section.
- `test_a_zero_is_a_value_only_where_it_cannot_matter`,
  `test_a_cell_with_an_underflowed_corner_takes_the_short_collision_time_law`: the zeros of $S$.
- `test_the_table_ends_at_the_upper_energy_of_the_law`, `test_a_secondary_atom_counts_every_one_of_its_atoms`: the last node and
  the short-collision-time secondary.
- `test_the_integral_over_mu_does_not_step_over_peaks_of_the_alpha_table`: a table of narrow peaks in $\alpha$ keeps its area.
- `test_the_outgoing_grid_holds_the_second_and_third_moments`: the accumulated $P_2$ and $P_3$ of the free gas of hydrogen at
  20 K and of oxygen at 293.6 K, at 9 eV, against a table with a hundredth of the tolerance, to $6\times10^{-4}$.
- `test_the_free_gas_moments_are_those_of_the_kernel`, `test_a_table_stores_the_fewest_cosines_that_are_enough`:
  $P_1$ to $P_3$ of the free gas against a quadrature of the kernel, to $10^{-6}$; heavy gas stores 32 cosines, hydrogen 64,
  and a limit that 256 cannot hold raises.

### Comparison with NJOY

These comparisons are not tests of this repository: NJOY is neither a dependency of kika nor the truth.

THERMR of NJOY 2016.78 and kika, both with `tol` $= 10^{-3}$, were run on the 1012 scattering laws of ENDF/B-VIII.1 and
JEFF-4.0, each at its first and last temperature: 2003 tables. THERMR was given its own 118 energies below
$E_\text{max}$ and $E_\text{max}$ as the energies of the cross-section, so nothing is interpolated in it. The two are compared at THERMR's
energies below $E_\text{max}$, all of which kika has (measured 2026-12-23). kika was run without the Debye-Waller integral, so both read $S$ below the first
$\alpha$ with THERMR's rules. In 1395 tables they agree: the cross-section within $1.9\times10^{-4}$ and the
cumulative of the spectrum within $1.5\times10^{-4}$ in 99 % of them, and within $1.6\times10^{-3}$ in the worst. The other 608 differ where the methods do (*Conventions and choices*):

- 520 tables above 500 K, from evaluations of JEFF-4.0 with two temperatures 1 K apart. THERMR gives the table of the lower one.
  The cross-section differs by up to $3.2\times10^{-3}$, and the ratio of the two codes is that of the kernel at the two
  temperatures within $3\times10^{-4}$.
- 83 tables at 20 K: the zeros of $S$. In 52 of them the false tail of THERMR's spectrum, with up to 43 % more area than its
  cross-section, is the whole difference: without it the cross-sections agree within $8\times10^{-5}$ and the cumulatives within
  $3\times10^{-4}$. In the other 31, half of them hydrogen, its cross-section moves too, down to half of kika's in toluene. The kernel with
  THERMR's rule for the zeros gives THERMR's cross-section within $2\times10^{-3}$. One of the 31, diamond (JEFF-4.0), also differs below 10 meV, by up
  to $8\times10^{-3}$ in the cumulative: the area threshold of the panels.
- H in paraffinic oil, at 293.6 K and 400 K in both libraries: the rounded outgoing energies. THERMR's cross-section is up to
  $1.4\times10^{-2}$ high.
- Beryllium metal with coherent one-phonon scattering at 77 K, between 4 and 22 meV: the peaks of
  $S(\alpha)$ that the integral over $\mu$ steps over. THERMR's cross-section is up to $3\times10^{-3}$ low.

With the Debye-Waller integral, which is what {py:func}`kika.hdf5.thermal_processing.processThermal` uses, the inelastic cross-section of nine of the 1395 tables
moves by $10^{-3}$ or more: Ca in CaH₂ and Zr in ZrH₁.₅ and ZrH₂ of JEFF-4.0 at both temperatures, by up to 88 %, H in ZrH of ENDF/B-VIII.1 at
296 K, by $5\times10^{-3}$, and H in CaH₂ of JEFF-4.0 at 296 K and Zr in ZrH of ENDF/B-VIII.1 at 1200 K, by $1.1\times10^{-3}$ (at five energies up to
0.06 eV, measured 2026-12-24).

At the energies where the last 88 tables differ most, kika was also compared with a direct integration of the kernel, with the same rule for the
zeros: the cross-section is within $3.0\times10^{-4}$ and the cumulative within $1.2\times10^{-4}$.

FUDGE 6.14.0 makes tables of energy and angle from the same laws. Fourteen tables of eight laws (H in water, graphite, H and Zr in
zirconium hydride, para-hydrogen, silicon dioxide, U in uranium dioxide and Al in aluminium oxide) were compared at up to eight incident energies between
1 meV and 4.07 eV, each code against a separate integration of the kernel. That integration reads $S$ as kika does without the Debye-Waller integral, between the nodes and below the first $\alpha$,
so it tests the integration and the grids, not the reading of $S$. kika is within $5\times10^{-4}$ in the cross-section and
$3\times10^{-4}$ in the cumulative. FUDGE, with its tolerances of $10^{-2}$ in the outgoing energy and $10^{-3}$ in the cosine, is within
$2.1\times10^{-2}$ and $9\times10^{-3}$. Part of that is the reading: it takes $S$ by the law the tape declares (measured 2026-12-23).

The free gas of H-1, O-16 and U-238 at 293.6 K and 1200 K agrees with THERMR's within $1.1\times10^{-3}$ in the cumulative,
except U-238 below $1.3\times10^{-4}$ eV, where THERMR is off (*Conventions and choices*; measured 2026-12-22).

## Diagnostics

When a report is passed, {py:func}`kika.processing.thermal.inelasticTables` and
{py:func}`kika.processing.thermal.freeGasTables` add one warning per temperature naming
the method (THERMR `calcem` and ACER `iwt=2` on the refined incident grid, or the
free-gas integration), the number of cosines and the number of incident energies, refinement included: a count
well above THERMR's 118 says the law has features the fixed grid would not resolve. {py:func}`kika.hdf5.thermal_processing.processThermal` adds one
warning per file saying the inelastic part is kika's and where the elastic part came
from. These say what produced the tables and signal no problem.

When more than 1 % of a Maxwellian flux at the temperature lies below $\alpha_1 A kT/4$, a warning gives that energy and that
share ($kT_0$ with `lat=1`). A neutron of less energy that keeps it scatters with $\alpha < \alpha_1$ at every angle, so that its
cross-section comes from the extrapolation of the table: with {eq}`eq-thermal-scattering-tables-crystal` in a crystal, whose first row then stands
for every smaller $\alpha$. That keeps the area of $S$ and not its shape in $\beta$, so there the inelastic spectrum is worse known than the cross-section. In JEFF-4.0 that is the case of Ca in CaH₂ at 296 K (96 %) and of Zr in
ZrH₁.₅ and ZrH₂ at 293.6 K (21 % and 20 %; measured 2026-12-23).

For the free gas, another warning lists each range of energy where {eq}`eq-thermal-scattering-tables-resonance` passes $10^{-2}$,
with its largest value: there the spectra can be off by that much. Without the elastic at 0 K the warning says that the ranges
were not looked for.

For a scattering law, one more warning per temperature says how many
zeros of $S$ were read as its smallest value, how many went to the short-collision-time law, and how many were positive values
under $e^{-225}$: a large second count says the tape leaves out part of what the neutron can reach. The returned
`energy_max` is the highest incident energy, which is what OpenMC uses as the top of the
thermal treatment.

## Implementation

- Translated from NJOY2016: `kika.processing._thermal_native` (THERMR's `calcem`, `sigl`,
  `sig`, `terpq`, `sigfig` of `util.f90`, `terp1` and `a11` of `endf.f90`, and ACER's `acesix`), THERMR's incident and free-gas
  grids in `kika.processing.thermal`, and THERMR's incoherent elastic cosines in
  `kika.tsl.ace_writer`. The licence page lists them with their notices ({doc}`/license`).
- From OpenMC 0.16.0: the point at $E' = 0$ and the order of the cosines (`ThermalScattering.from_ace`) are adapted in
  `kika.processing.thermal`, the order of work of `ThermalScattering.from_njoy` in `kika.hdf5.thermal_processing`, and the
  registry of table names is copied in `kika.hdf5.thermal_names`.
- The reading of a crystal below the first $\alpha$ is kika's own, in `_thermal_native` with the constant from `kika.processing.thermal`.
- `kika.processing.thermal`: the inputs from the model law (`thermalInputs`,
  `freeGasInputs`), the incident grid and its refinement, the free-gas table, the threads
  over incident energies, and the model forms.
- `kika.processing._thermal_native` (C, strict IEEE double precision): THERMR's `sig`,
  `terpq`, `sigl` and `calcem` for one incident energy, the closed-form free-gas angular
  integration, `sigfig`, and THERMR's tape rounding followed by ACER's `iwt=2` merge
  (`tpend` and `acesix`, with the outgoing energies unrounded and both sides of a step kept) for one incident energy. Both run without holding Python's global
  interpreter lock, so threads over incident energies run in parallel. The equal-area
  step takes its square with the platform C runtime's `pow`, the function Python's `**`
  calls (on Windows the Universal C runtime's, looked up when the module is imported),
  because `pow(x, 2)` and `x*x` differ in the last bit for a few inputs, and the kernel
  stays bit for bit equal to the transcription its test compares it with.
- `kika.hdf5.thermal_processing`: the whole OpenMC thermal file. For a scattering law, the
  inelastic part from {py:func}`kika.processing.thermal.inelasticTables` at each
  temperature the law tabulates (or those asked for), the nuclides from OpenMC's registry
  of table names or from the user, $n_\text{mix}$ from the B array, and the elastic part from the evaluation: the
  incoherent one as $\sigma_b$ and the Debye-Waller integral $W'(T)$, the coherent one as
  the Bragg edges and cumulative structure factors at the temperature (every edge up to
  $E_\text{max}$ where the evaluation's $E\sigma$ grows, divided by $n_\text{mix}$), both
  for a mixed one. The file's
  atomic weight ratio is that of the principal nuclide's neutron tape when one is given,
  else B(3). With `ThermalInelasticOptions(iinc=1)` the input is instead a neutron tape:
  it is reconstructed and broadened to each temperature by kika
  ({doc}`processing-chain`), and {py:func}`kika.processing.thermal.freeGasTables` makes
  the table from its elastic; there is no elastic part, the temperatures must be given,
  and the table name is the caller's.

## References

- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: THERMR (`calcem`, `sigl`, `sig`, `terpq`) and ACER (`acesix`).
- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: §7.2 (elastic), §7.4 (incoherent inelastic, SCT approximation).
- P. K. Romano, N. E. Horelik, B. R. Herman, A. G. Nelson, B. Forget and K. Smith,
  "OpenMC: A state-of-the-art Monte Carlo code for research and development", *Annals of
  Nuclear Energy* 82, 90-97 (2015), doi:10.1016/j.anucene.2014.07.048: thermal data
  (`from_ace`, the `incoherent_inelastic` continuous distribution).
