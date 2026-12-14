# Reconstructing cross-sections from resolved resonance parameters

```{admonition} At a glance
:class: note
**Computes:** pointwise, linearly interpolable cross-sections at 0 K over the whole
evaluated energy domain of a neutron evaluation, from its resolved resonance parameters
(MF 2), its backgrounds (MF 3) and its sum graph, checked against the resonance physics
to a stated tolerance; optionally the PENDF (pointwise ENDF) tape, written, reloaded and
checked again.

**Applies to:** incident-neutron, laboratory-frame model suites (from ENDF-6 or GNDS, the Generalized Nuclear Database
Structure)
whose resolved ranges are SLBW (LRF=1), MLBW (LRF=2), Reich-Moore (LRF=3) or R-Matrix
Limited (LRF=7); the unresolved range is on its own page,
{doc}`unresolved-resonances`.

**Entry points:** {py:func}`kika.endf.reconstruction.reconstruct_endf`,
{py:meth}`kika.endf.reconstruction.EndfReconstruction.write_pendf`,
{py:meth}`kika.endf.reconstruction.EndfReconstruction.report_document`; on a model suite
{py:func}`kika.processing.resonances.reconstruct_suite`,
{py:func}`kika.processing.resonances.attach_reconstruction`; the low-level pieces
{py:func}`kika.processing.resonances.prepare_resonances` and
{py:func}`kika.processing.resonances.tabulate_resonances`. Signatures in
{doc}`/api_reference/processing-resonances`.

**Status:** experimental — not yet in a release (after 0.4.0).
```

## Background

An ENDF (Evaluated Nuclear Data File) evaluation states the cross-sections of its
resolved resonance range as parameters: for each resonance an energy $E_\lambda$, a
total angular momentum $J$ and partial widths $\Gamma_{\lambda c}$ per channel, grouped
by orbital angular momentum $\ell$ or by spin group, in MF 2 (ENDF-6 Ch. 2). The
formula that turns them into a cross-section is part of the evaluation: the LRF flag
names it, and the evaluator fitted the parameters with that formula. MF 3 then holds only
a background in the resonance range (LRP=1), which is added to the resonance
contribution. A processing code (NJOY RECONR, MacFarlane et al. 2017) evaluates the
formula on an energy grid fine enough that linear interpolation between the points
reproduces it, and writes the result as a PENDF: MF 3 holding the full cross-sections,
LRP=2.

The formalisms are approximations of R-matrix theory (ENDF-6 App. D). Each channel $c$
(an entrance or exit pair of particles with orbital angular momentum $\ell$ and channel
spin $s$) carries three functions of $\rho = k a$, with $k$ the channel wave number and
$a$ a radius: the penetrability $P_\ell(\rho)$, the shift factor $S_\ell(\rho)$ and the
hard-sphere phase $\varphi_\ell(\rho)$. In terms of the regular and irregular Coulomb
functions $F_\ell$, $G_\ell$ (spherical Riccati-Bessel functions for a neutral pair),
$P_\ell = \rho/(F_\ell^2 + G_\ell^2)$, $S_\ell = \rho(F_\ell F_\ell' +
G_\ell G_\ell')/(F_\ell^2+G_\ell^2)$ and $\varphi_\ell = \arctan(F_\ell/G_\ell)$.
SLBW and MLBW are level expansions of the collision matrix that neglect level-level
interference in the reaction channels; Reich-Moore keeps all interference and eliminates
the many capture channels into a level width; R-Matrix Limited is the general formalism
with explicit channels, which may be charged.

kika evaluates these formulas itself (it does not run NJOY for this; for the NJOY path see
{doc}`njoy`). The worked example of the calls is
{doc}`../../../user_guide/tutorials/native_resonance_reconstruction`.

## What it computes

Input: a model `ReactionSuite` with an evaluated style (by default `eval`), a target mass
ratio $A$ (target mass over neutron mass) and target spin $I$, and the tolerances
`rtol`, `atol` of `kika.processing.resonances.ReconstructionOptions`. Output: for every
reaction of the suite a new form, labelled `recon` by default and carried by a new
`CrossSectionReconstructed` style, which is a lin-lin table (one per energy segment) such
that, at every node and at the interior probes of every panel,

$$
r(E) = \frac{\lvert \sigma(E) - \sigma_\text{lin}(E) \rvert}
{\text{atol} + \text{rtol}\,\max\big(\lvert\sigma(E)\rvert, \lvert\sigma_\text{lin}(E)\rvert\big)}
\le 1 ,
$$ (eq-resonance-reconstruction-budget)

where $\sigma$ is the cross-section the formalism and the background define (in b, $E$
in eV) and $\sigma_\text{lin}$ the table. Tabulation targets $r \le 1/2$, leaving the
other half of the budget for writing the table to a file. In the thermal range the
budget is five times tighter: the condition is

$$
f(E)\, r(E) \le 1,
\qquad
f(E) = \begin{cases} 5, & E < 0.4999\ \text{eV} \\ 1, & \text{otherwise,} \end{cases}
$$ (eq-resonance-reconstruction-thermal)

with $E$ the left node of the panel during tabulation and the probe's own energy when a
finished table is verified. In each resonance region, for a reaction $x$ the formalism
produces,


$$
\sigma_x(E) = \sigma_x^\text{bg}(E) + \sigma_x^\text{res}(E),
\qquad
\sigma_S(E) = \sum_{x \in \text{leaves}(S)} \sigma_x(E),
$$ (eq-resonance-reconstruction-assembly)

with $\sigma_x^\text{bg}$ the evaluated MF 3 table and $\sigma_x^\text{res}$ the
resonance contribution of this page; every sum $S$ of the suite (MT 1, MT 3, MT 4, MT 18
with chance fission, ...) is rebuilt from its exclusive leaves, never taken from the file.
Outside the resonance regions the evaluated tables are kept.

## Method

### Common kinematics and channel functions

For a neutron incident with laboratory energy $E$ on a target of mass ratio $A$, the
entrance wave number and the factor that turns a squared amplitude into barns are

$$
k^2 = \frac{2 m_n c^2}{(\hbar c)^2}\left(\frac{A}{A+1}\right)^2 E,
\qquad
\beta(E) = \frac{\pi}{k^2}, \qquad
g_J = \frac{2J+1}{2(2I+1)},
$$ (eq-resonance-reconstruction-kinematics)

with $m_n c^2 = 939.56542052\,\text{MeV}$ and $\hbar c = 197.3269804\,\text{MeV fm}$ (the
values of `kika.processing.resonances.NeutronContext`; $k$ in fm$^{-1}$, $\beta$
converted from fm$^2$ to b by $10^{-2}$). When a radius is to be computed from the mass
(NAPS=0, *The radii and the radius flags*), kika uses the ENDF-6 formula

$$
a_\text{mass} = 1.23\, (A\, m_n/\text{u})^{1/3} + 0.8 \quad \text{fm}.
$$ (eq-resonance-reconstruction-mass-radius)

For a neutral channel, $P_\ell$ and $S_\ell$ come from the recurrence

$$
P_0 = \rho,\; S_0 = 0;\qquad
P_\ell = \frac{\rho^2 P_{\ell-1}}{(\ell - S_{\ell-1})^2 + P_{\ell-1}^2},\quad
S_\ell = \frac{\rho^2 (\ell - S_{\ell-1})}{(\ell - S_{\ell-1})^2 + P_{\ell-1}^2} - \ell ,
$$ (eq-resonance-reconstruction-recurrence)

for $\ell = 0, \dots, 64$ (so $P_1 = \rho^3/(1+\rho^2)$, $S_1 = -1/(1+\rho^2)$). The
phase is $\varphi_0 = \rho$, and for $\ell \ge 1$ $\varphi_\ell =
\arctan(F_\ell/G_\ell)$ from the Riccati-Bessel functions; for $\ell = 1, 2$ the
numerator is a power series below $\rho = 1$ ($\varphi_1 = \rho - \arctan\rho$ without
the cancellation), so that $\sin^2\varphi_\ell$ keeps its relative accuracy at low
energy. Where a formula needs $S_\ell(\rho_\lambda) - S_\ell(\rho)$ between two close
arguments, kika evaluates the difference directly (exact rational forms for $\ell=1,2$,
divided differences through {eq}`eq-resonance-reconstruction-recurrence`), and not by subtracting two values
near $-\ell$.

### The radii and the radius flags

Each $\ell$ uses two radii: the **channel radius** $a_c$, for $P_\ell$ and $S_\ell$, and
the **phase radius** $a_\varphi$, for $\varphi_\ell$. Model radii are in fm; the ENDF
fields AP, APL, APT, APE (in $10^{-12}$ cm) are multiplied by 10 when the file is read.
For an ENDF range with NAPS and NRO (ENDF-6 §2.2.1):

| Flags | $a_\varphi$ | $a_c$ |
|---|---|---|
| NAPS=0 | AP, or AP($E$) if NRO=1 | {eq}`eq-resonance-reconstruction-mass-radius` |
| NAPS=1 | AP, or AP($E$) if NRO=1 | equal to $a_\varphi$ |
| NAPS=2 (with NRO=1) | AP($E$) | the constant AP |

For Reich-Moore, a non-zero APL of an $\ell$-block replaces AP for that $\ell$ (as
$a_\varphi$, and as $a_c$ under NAPS=1); an energy-dependent AP($E$) replaces the
constant AP but never a declared APL. An APL field of 0 means "use AP". For R-Matrix
Limited, every channel declares its own APT (as $a_c$) and APE (as $a_\varphi$). A
tabulated radius AP($E$) is evaluated with its own interpolation law; a histogram
(INT=1) radius cuts the energy grid at its steps, so no table panel straddles a jump.

### Resonance widths at the evaluation energy

Neutron widths are stated at the resonance energy. For all formalisms with widths (not
reduced amplitudes), the neutron width at $E$ and the resonance energy shifted by the
shift factor are

$$
\Gamma_{\lambda n}(E) = \Gamma_{\lambda n}\,\frac{P_\ell(k a_c)}{P_\ell(k_\lambda a_c)},
\qquad
E'_\lambda = E_\lambda + \Gamma_{\lambda n}\,
\frac{S_\ell(k_\lambda a_c) - S_\ell(k a_c)}{2 P_\ell(k_\lambda a_c)},
$$ (eq-resonance-reconstruction-widths)

with $k_\lambda$ the wave number at $\lvert E_\lambda \rvert$: a bound level
($E_\lambda < 0$) takes its reference at the absolute energy. A tabulated $a_c$ is
evaluated at each of the two energies. Capture and fission widths are constant.

The difference $S_\ell(k_\lambda a_c) - S_\ell(k a_c)$ is formed as a divided difference
through the recurrence for $S_\ell$, never as the difference of the two closed forms: near
the resonance those two are nearly equal, and their difference in double precision can be
exactly zero where the true one is not. RECONR subtracts the two closed forms, which
moves $E'_\lambda$ by about $\varepsilon\,\Gamma_{\lambda n}\lvert S_\ell\rvert/(2P_\ell)$,
with $\varepsilon$ the machine precision.

### SLBW and MLBW (LRF=1, 2)

**What it computes.** For every $\ell$-block, the elastic, capture, fission and (when a
competitive channel is modelled) competitive cross-sections, and their sum. With
$d_\lambda = (E - E'_\lambda)^2 + \Gamma_\lambda^2/4$ and $\Gamma_\lambda = \Gamma_{\lambda
n}(E) + \Gamma_{\lambda\gamma} + \Gamma_{\lambda f} + \Gamma_{\lambda x}(E)$, the
reaction cross-sections of both approximations are

$$
\sigma_\gamma = \beta \sum_{\ell}\sum_{\lambda} g_{J_\lambda}
\frac{\Gamma_{\lambda n}\Gamma_{\lambda\gamma}}{d_\lambda},\qquad
\sigma_f = \beta \sum_{\ell}\sum_{\lambda} g_{J_\lambda}
\frac{\Gamma_{\lambda n}\Gamma_{\lambda f}}{d_\lambda},\qquad
\sigma_x = \beta \sum_{\ell}\sum_{\lambda} g_{J_\lambda}
\frac{\Gamma_{\lambda n}\Gamma_{\lambda x}}{d_\lambda}.
$$ (eq-resonance-reconstruction-bw-reactions)

**Method.** The elastic cross-section of SLBW sums single levels,

$$
\sigma_n^\text{SLBW} = \beta \sum_\ell \Big[ 4(2\ell+1)\sin^2\varphi_\ell
+ \sum_\lambda g_{J_\lambda} \frac{\Gamma_{\lambda n}\big(\Gamma_{\lambda n}
- 2\Gamma_\lambda \sin^2\varphi_\ell + 2(E - E'_\lambda)\sin 2\varphi_\ell\big)}
{d_\lambda}\Big],
$$ (eq-resonance-reconstruction-slbw)

and that of MLBW sums the amplitudes of all levels of one $J$ before squaring,

$$
\sigma_n^\text{MLBW} = \beta \sum_\ell \Big[ \sum_{J \in \ell} g_J
\Big( \big(2\sin^2\varphi_\ell - T_1^{\ell J}\big)^2
+ \big(\sin 2\varphi_\ell + T_2^{\ell J}\big)^2 \Big)
+ 4\Big(2\ell+1 - \sum_{J \in \ell} g_J\Big)\sin^2\varphi_\ell \Big],
$$ (eq-resonance-reconstruction-mlbw)

$$
T_1^{\ell J} = \sum_{\lambda \in (\ell, J)} \frac{\Gamma_{\lambda n}\Gamma_\lambda}{2 d_\lambda},
\qquad
T_2^{\ell J} = \sum_{\lambda \in (\ell, J)} \frac{\Gamma_{\lambda n}(E - E'_\lambda)}{d_\lambda}.
$$ (eq-resonance-reconstruction-mlbw-sums)

The first sum runs over the values of $J$ that have at least one level; the last term
adds hard-sphere scattering for the $(J, s)$ sectors of the $\ell$ that have none, so
that the potential weight of every $\ell$ is $2\ell+1$. The total is
$\sigma_t = \sigma_n + \sigma_\gamma + \sigma_f + \sigma_x$.

A competitive width (LRX=1) is the width of an inelastic exit with
orbital momentum $\ell_x$, Q-value $Q$, exit mass ratio $A_x$ and exit radius $a_x$
(default {eq}`eq-resonance-reconstruction-mass-radius` with $A_x$):

$$
\Gamma_{\lambda x}(E) = \Gamma_{\lambda x}\, \frac{P_{\ell_x}(k_x a_x)}{P_{\ell_x}(k_{x\lambda} a_x)},
\qquad
k_x^2 = \frac{2 m_n c^2}{(\hbar c)^2}\frac{A_x}{A_x+1}\Big(\frac{A}{A+1}E + Q\Big),
$$ (eq-resonance-reconstruction-competitive)

zero below threshold, with the reference $k_{x\lambda}$ taken at
$\lvert A E_\lambda/(A+1) + Q \rvert$. The stated width is
$\Gamma_{\lambda x} = \Gamma_{\lambda t} - \Gamma_{\lambda n} - \Gamma_{\lambda\gamma} -
\Gamma_{\lambda f}$ (GT minus the partial widths). The level shift
{eq}`eq-resonance-reconstruction-widths` is applied for $\ell \ge 1$ (it is identically
zero for $\ell = 0$).

**Conventions and choices.**

- **The SLBW interference term uses the total width.** $\Gamma_\lambda$ in
  {eq}`eq-resonance-reconstruction-slbw` includes the competitive width, as the
  single-level collision amplitude gives it. RECONR leaves $\Gamma_{\lambda x}$ out of the
  $-2\Gamma_\lambda\sin^2\varphi_\ell$ term while keeping it in $d_\lambda$, so the two differ
  on SLBW evaluations with a competitive width.
- **No rounding of the SLBW elastic.** RECONR (NJOY 2016.78) rounds the SLBW elastic and
  its potential part to eight significant figures (`sigfig(...,8,0)`), a relative change
  of up to $5\cdot10^{-9}$; kika keeps them in double precision.
- **$\lvert J \rvert$ is used, its sign ignored**: under LRF=1 and 2 the sign of AJ
  carries no channel-spin information, and $g_J$ depends only on $\lvert J\rvert$.
- **GT is checked, not trusted.** A zero GT means "not given". Without a competitive
  reaction (LRX=0) ENDF-6 makes GT equal to GN+GG+GF, so the line shape is taken from the
  partial widths, as RECONR and FUDGE (Mattoon et al. 2023) do; a GT that differs is the evaluation's own
  inconsistency, and the preparation notes give, per $\ell$, how many levels differ and
  by how much at most. With LRX=1, $\Gamma_x$ = GT − GN − GG − GF is the competitive
  width.
- **A competitive width within rounding is no width.** When an LRX=1 block has
  GT − GN − GG − GF within a relative $5\cdot10^{-6}$ of GT on every level, there is no
  competitive width to give a shape to, and the levels are those of LRX=0 (RECONR also
  zeroes widths below $10^{-5}$ GT); a note says so. QX alone, without LRX=1, carries no
  competitive width: ENDF-6 gives it a meaning only with LRX=1, and NJOY reads it only
  then.
- **The exit orbital momentum is the elastic one.** ENDF-6 does not state $\ell_x$, and
  ENDF-102 (D.3.1 and (D.123)) gives the competitive penetrability as the elastic one, so
  $\ell_x = \ell$ unless the model states it; a note says so. RECONR (NJOY 2016.78) and FRENDY (Tada et al. 2024; version 20241030) swap
  $\ell = 0$ and 2 instead, a parity rule for U-238 that the format does not give.
- **Competition already in MF 3 is not added twice.** ENDF puts the competitive
  cross-section of LRF=1, 2 in the MF 3 of its reaction (the ENDF reader assigns it to
  MT 51); the competitive width then enters $\Gamma_\lambda$ but its
  $\sigma_x^\text{res}$ is set to zero, and the MF 3 background is the cross-section.
  RECONR (NJOY 2016.78) and FRENDY (20241030) add the MLBW competitive term to the total without the
  factor $2\pi/k^2$ that their other partial cross-sections carry.

**Limits and failure modes.** Refused (`UnsupportedResonanceError`): $\ell > 64$; two
blocks with the same $\ell$; a negative capture or fission width; a level at exactly
$E_\lambda = 0$; in MLBW, a $J$ not reachable from $\ell$ and $I$ (it has no $J$ sector to
interfere in); a competitive reference exactly at threshold; an underflowing reference
penetrability. An LRX=1 level without GT raises `ValueError`. A negative neutron width, and GT − GN − GG − GF
negative beyond rounding, are evaluated as stated and counted in a note (within rounding a
negative GX is set to zero and noted). An SLBW level whose $J$ is not reachable is
evaluated with that $J$'s $g_J$ and counted in a note: in SLBW $J$ enters only through
$g_J$. Evaluations that write $J = I$ for an unknown $J$ (some of ENDF/B-VII.1) are read
this way; RECONR (NJOY 2016.78) also takes $g_J$ as stated in SLBW.

### Reich-Moore (LRF=3)

**What it computes.** Elastic, capture and fission cross-sections per spin sector
$(\ell, J, s)$, with all level-level interference in the neutron and fission channels and
the capture channels eliminated into $\Gamma_{\lambda\gamma}$ (Reich and Moore 1958).

**Method.** The amplitudes of a level, with $P_\ell$ at $\rho = k a_c$, are

$$
A_{\lambda n}(E) = \operatorname{sgn}(\Gamma_{\lambda n})
\sqrt{\frac{\lvert\Gamma_{\lambda n}\rvert}{2 P_\ell(k_\lambda a_c)}}\,\sqrt{P_\ell(k a_c)},
\qquad
A_{\lambda f} = \operatorname{sgn}(\Gamma_{\lambda f})\sqrt{\frac{\lvert\Gamma_{\lambda f}\rvert}{2}},
$$ (eq-resonance-reconstruction-rm-amplitudes)

for the neutron channel and the two fission channels (GFA, GFB) of the record; a fission
column that is zero for every level of a sector is dropped. With
$\tilde d_\lambda = E_\lambda - E - \tfrac{i}{2}\Gamma_{\lambda\gamma}$, the reduced
R-matrix of the sector and the solution for entrance $n$ are

$$
R_{cc'}(E) = \sum_\lambda \frac{A_{\lambda c} A_{\lambda c'}}{\tilde d_\lambda},
\qquad
(\mathbb{1} - i R)\, y = e_n,\qquad w = R\, y,
\qquad
X_\lambda = \frac{1}{\tilde d_\lambda}\sum_c A_{\lambda c}\, y_c ,
$$ (eq-resonance-reconstruction-rm-solve)

the collision matrix elements are $U_{nn} = e^{-2i\varphi_\ell}(1 + 2i w_n)$ and
$\lvert U_{nf}\rvert^2 = 4\lvert w_f\rvert^2$, and the cross-sections are

$$
\sigma_n = \beta g_J \big\lvert 1 - U_{nn} \big\rvert^2,\qquad
\sigma_f = \beta g_J \sum_f \lvert U_{nf}\rvert^2,\qquad
\sigma_\gamma = \beta g_J\, 2\sum_\lambda \Gamma_{\lambda\gamma}\lvert X_\lambda\rvert^2 ,
$$ (eq-resonance-reconstruction-rm-sigma)

summed over the sectors; $\sigma_t = \sigma_n + \sigma_\gamma + \sigma_f$. This is the
ENDF-6 Reich-Moore collision matrix $U = e^{-2i\varphi}\big[2(\mathbb{1}-K)^{-1} -
\mathbb{1}\big]$ with $K = iR$, since $2(\mathbb{1}-iR)^{-1} - \mathbb{1} = \mathbb{1} +
2iR(\mathbb{1}-iR)^{-1}$. $1 - U_{nn}$ is formed as $2i e^{-i\varphi}\sin\varphi -
2i e^{-2i\varphi} w_n$, which avoids cancelling the hard-sphere phase.

The spin sector of a level comes from the sign of its AJ: $s = I - \tfrac12$ for
AJ $< 0$ and $s = I + \tfrac12$ otherwise (and $s = I - \tfrac12$ when AJ $\ge 0$ is
reachable only from that channel spin; likewise $s = I + \tfrac12$ when AJ $< 0$ and only
the high channel spin can couple $\ell$ to $J$, with a note: RECONR uses the sign only to
split one $J$ into two incoherent groups). Sectors with the same $(\ell, J)$ and different
$s$ are incoherent. Every $(\ell, J, s)$ sector that the declared $\ell$ values allow and
that has no level adds its hard-sphere term $4\beta g_J \sin^2\varphi_\ell$; NLSC is not
used to invent further $\ell$ values.

The linear system is solved per energy. When a level is a "naked pole"
($\lvert\tilde d_\lambda\rvert \le 10^{-6}\sum_c A_{\lambda c}^2$, for instance a level
with $\Gamma_{\lambda\gamma} = 0$ at $E = E_\lambda$), the division by $\tilde
d_\lambda$ is replaced by an augmented channel-and-level system that keeps $X_\lambda$ as
unknowns. Just outside that window the channel solve still divides by a small
$\tilde d_\lambda$, and the collision matrix loses about $u/10^{-6} \approx 2\cdot10^{-10}$
relative there ($u$ the unit roundoff); the loss falls off with the distance from the
window, and inside it the error is $10^{-15}$. That is six orders below the tabulation
tolerance. Every solve must have a relative residual $\le 10^{-11}$, and the flux
balance, with $c$ the direct capture term,

$$
\Big\lvert 1 - \lvert U_{nn}\rvert^2 - \sum_f \lvert U_{nf}\rvert^2 - c \Big\rvert
\le \min\big(10^{-9},\ 10^{-4}\,c\big) + 10^{-13},
\qquad c = 2\sum_\lambda \Gamma_{\lambda\gamma}\lvert X_\lambda\rvert^2,
$$ (eq-resonance-reconstruction-flux)

must hold at every energy; otherwise the evaluation raises. The relative part catches a
small capture computed wrong, which an absolute bound alone lets through. It is not
tighter because the imbalance of a correct solve grows as the capture width becomes small
next to the neutron width of a broad level.

The flux balance and the residual do not see a wrong sum inside the channel matrix: a
wrong $R$ is still a symmetric matrix that the solve inverts correctly. So every
Reich-Moore range is also checked with a second algebra once its tables are made. At
one final node in 1024 (at most 128, drawn with a seed fixed by the range) and, in each
spin group, at the 32 nodes nearest a level whose strength over $\lvert d_\lambda\rvert$
is largest, the 64 levels nearest $E$ go into a level matrix and the rest into a
channel-space background $r_0 = \sum_{\lambda\,\text{far}} g_\lambda g_\lambda^T/d_\lambda$:

$$
A^{-1} = \operatorname{diag}(d_\lambda) - i\,g\,M g^T,\quad M = (1 - i r_0)^{-1},\quad
x = A\,g M e,\quad W = r_0 M(e + i g^T x) + g^T x,
$$ (eq-resonance-reconstruction-rm-level-matrix)

with $g$ the near rows of $\gamma_{\lambda c}\sqrt{P_c}$, $d_\lambda = E_\lambda - E -
i\Gamma_{\lambda\gamma}/2$ and $e$ the entrance channel. No near $d_\lambda$ divides.
$W$ (against its largest entry) and the capture of the two algebras must agree to
$10^{-9}$, the room the pole window leaves just outside it; otherwise the run fails.
The report lists, per range, the energies checked and the largest disagreements
(`level_matrix_checks`, *Diagnostics*).

**Conventions and choices.**

- **Capture is computed directly**, as the positive sum
  {eq}`eq-resonance-reconstruction-rm-sigma`, and not as $1 - \sum\lvert U\rvert^2$:
  the subtraction loses all accuracy where capture is small next to scattering.
  {eq}`eq-resonance-reconstruction-flux` is a check, never a source of the result.
  During tabulation (not during verification) kika may instead use the equivalent
  channel-space form $4\, y^\dagger\,\operatorname{Im}(R)\, y$, only where a rounding
  bound shows it within $\min(10^{-8}, 10^{-5}\,\text{rtol})$ relative (and $10^{-10}$
  absolute) of the direct sum.
- **No shift factor.** The ENDF-6 Reich-Moore convention sets the boundary condition
  equal to the shift ($L_c = iP_c$), and kika implements only that convention.
- **No energy displacement, no small artificial width and no clipping** at a pole; the
  augmented system gives the limit, and a degenerate pole is accepted only through a
  least-squares solution whose residual passes the same check.

**Limits and failure modes.** Refused: a negative capture width (`ValueError`); a zero-energy level with a neutron width; a boundary condition
other than the eliminated shift; relativistic kinematics; additional phases or external
R-matrices on a Reich-Moore range (they belong to LRF=7); two groups that state
different radii or masses for the same $\ell$; a duplicate $(\ell, J, s)$ sector; a $J$
that $\ell$ and the entrance channel spin cannot couple (`invalid-J`).

### R-Matrix Limited (LRF=7)

**What it computes.** Cross-sections for every channel of every spin group $(J, \pi)$:
the elastic entrance, inelastic and charged-particle exits (MT 51-91, 103-107,
600-849), and effective fission and capture channels; with KRM=3 the capture channel is
eliminated into $\Gamma_{\lambda\gamma}$, with KRM=4 every channel is explicit; the
formalism is the R-matrix theory of Lane and Thomas (1958).

**Method.** Each channel $c$ has its threshold, channel energy and wave number. With
$\mu_c$ the reduced mass of the pair (from the particle-pair masses, in units of $m_n$)
and $Q_c$ its Q-value,

$$
E_c = \frac{A}{A+1}E + Q_c,\qquad
k_c^2 = \frac{2\mu_c c^2}{(\hbar c)^2}E_c,\qquad
\eta_c = \frac{Z_a Z_b\,\alpha\,\mu_c c^2}{\hbar c\; k_c},
$$ (eq-resonance-reconstruction-rml-kinematics)

and, under KRL=1, $k_c$ from the invariant mass,
$(\hbar c\, k_c)^2 = t(t+2M)(t+2m_a)(t+2m_b)/\big(4(t+M)^2\big)$ with $t$ the kinetic
energy of the pair in its centre of mass and $M = m_a + m_b$ (the Sommerfeld parameter
keeps the rest reduced mass). The channel functions are those of a neutral or Coulomb
pair at $\rho_c = k_c a_c$; for a closed channel ($E_c < 0$) $P_c = 0$ and $S_c$ is the
logarithmic derivative of the decaying solution (for a neutral pair, the exponential
times a finite polynomial in $1/\kappa\rho$; for a charged pair, the Whittaker function
$W_{-\eta, \ell+1/2}(2\kappa\rho)$), with its exact threshold limit. Effective (fission,
capture) channels have $P_c = 1$, $S_c = 0$, $\varphi_c = 0$. A channel whose
penetrability flag is "unity" has $P_c = 1$. Then

$$
L_c = S_c - B_c + iP_c \;\;(\text{SHF}=1),\qquad L_c = -B_c + iP_c \;\;(\text{SHF}=0),
$$ (eq-resonance-reconstruction-rml-l)

$$
R_{cc'} = \sum_\lambda \frac{\gamma_{\lambda c}\gamma_{\lambda c'}}{\tilde d_\lambda}
+ \delta_{cc'} R^\text{ext}_c(E),
\quad
(\mathbb{1} - L R)\,y = e_n,\quad W = R y,\quad
X_\lambda = \frac{1}{\tilde d_\lambda}\sum_c \gamma_{\lambda c} y_c,
$$ (eq-resonance-reconstruction-rml-solve)

with $\tilde d_\lambda = E_\lambda - E - \tfrac{i}{2}\Gamma_{\lambda\gamma}$
($\Gamma_{\lambda\gamma} = 0$ under KRM=4) and the reduced amplitudes

$$
\gamma_{\lambda c} = \operatorname{sgn}(\Gamma_{\lambda c})
\sqrt{\frac{\lvert\Gamma_{\lambda c}\rvert}{2P_c(\lvert E_\lambda\rvert)}}
\quad (\text{IFG}=0),\qquad
\gamma_{\lambda c} \text{ as written} \quad (\text{IFG}=1),
$$ (eq-resonance-reconstruction-rml-amplitudes)

where $P_c(\lvert E_\lambda\rvert)$ is the penetrability at the channel energy of the
absolute laboratory resonance energy (1 for effective channels), and, under KRM=3,
$\Gamma_{\lambda\gamma} = \lvert\Gamma_{\lambda,\text{capture}}\rvert$ (IFG=0) or
$2\gamma_{\lambda,\text{capture}}^2$ (IFG=1). For an entrance channel $n$ (every elastic
channel of the group is an entrance in turn),

$$
U_{cn} = e^{-i(\varphi_c + \varphi_n)}\Big[\delta_{cn} + 2i\sqrt{P_c P_n}\,W_c\Big],
\qquad
\sigma_{n\to c} = \beta_n g_J \big\lvert \delta_{cn} - U_{cn} \big\rvert^2,
$$ (eq-resonance-reconstruction-rml-sigma)

with $\beta_n = \pi/k_n^2$, and the cross-section of a reaction MT is the sum over its
channels; a channel stated as MT 19 is counted as fission. Capture is the direct sum

$$
\sigma_\gamma = \beta_n g_J \Big[2P_n\sum_\lambda \Gamma_{\lambda\gamma}\lvert X_\lambda\rvert^2
+ 4P_n\sum_c \operatorname{Im}R^\text{ext}_c\,\lvert y_c\rvert^2\Big]
$$ (eq-resonance-reconstruction-rml-capture)

(plus the explicit capture channel under KRM=4), and $\sigma_t$ is the sum of all
partials. The flux balance {eq}`eq-resonance-reconstruction-flux`, written with all the
$U_{cn}$ of the group and the absorption of
{eq}`eq-resonance-reconstruction-rml-capture`, must hold to the same bound; the solve residual
to $10^{-11}$; naked poles use the augmented system as for Reich-Moore.

**Conventions and choices.** The options of the format that change the result:

- **Boundary conditions.** $B_c$ is the channel's BND, or the value of the formalism, or
  $-\ell$ under the GNDS "NegativeOrbitalMomentum" convention, or 0. Under the
  eliminated-shift convention $S_c - B_c = 0$.
- **External R-matrix (KBK, KRM=3 only).** The SAMMY form (Larson 2008),
  $R^\text{ext} = R_0 + R_1 E + R_2 E^2 - s_1(E_u - E_d) - (s_0 + s_1 E)\ln\frac{E_u -
  E}{E - E_d}$, the Fröhner form (ENDF-6 (D.78)), $R^\text{ext} = R_0 + 2 s_c \operatorname{artanh}u +
  i\,\bar\Gamma_\gamma\big/\big((E_u - E_d)(1-u^2)\big)$ with $u = (2E - E_u - E_d)/(E_u
  - E_d)$, or a tabulated complex function; the singularities $E_d < E_u$ must bracket
  the range. FUDGE 6.14.0 evaluates the Fröhner term with `arctan2(E - Ē, I/2)`, an
  arctangent, where (D.78) of ENDF-102 writes the inverse hyperbolic tangent.
- **Additional phase (KPS).** A tabulated complex phase replaces $\varphi_c$ of its
  channel. Its imaginary part must be $\le 0$ (passive); the flux it absorbs,
  $(1 - e^{2\operatorname{Im}\varphi_n}) + e^{2\operatorname{Im}\varphi_n}\sum_c (1 -
  e^{2\operatorname{Im}\varphi_c})\lvert\delta_{cn} + 2i\sqrt{P_cP_n}W_c\rvert^2$, times
  $\beta_n g_J$, is assigned to the reaction the model names for it, and capture is
  multiplied by $e^{2\operatorname{Im}\varphi_n}$.
- **Brune parameters.** With the Brune boundary convention (C. R. Brune, Phys. Rev. C 66,
  044611 (2002)) the parameters $(\tilde E_\lambda, \gamma_{\lambda c})$ are alternative
  ones, with $S_c$ computed and $B_c = 0$. With $S_{\lambda c} =
  S_c(\tilde E_\lambda)$ and $E_0 = \tilde E_1$, kika builds the level metric $M$ and
  matrix $N$,
  $M_{\lambda\mu} = \delta_{\lambda\mu} - (1-\delta_{\lambda\mu})\sum_c
  \gamma_{\lambda c}\gamma_{\mu c}\frac{S_{\lambda c} - S_{\mu c}}{\tilde E_\lambda -
  \tilde E_\mu}$,
  $N_{\lambda\lambda} = \tilde E_\lambda - E_0 + \sum_c \gamma_{\lambda c}^2 S_{\lambda
  c}$,
  $N_{\lambda\mu} = \tfrac12(\tilde E_\lambda + \tilde E_\mu - 2E_0) M_{\lambda\mu} +
  \tfrac12\sum_c \gamma_{\lambda c}\gamma_{\mu c}(S_{\lambda c} + S_{\mu c})$, and solves
  $x = \big(N - (E - E_0)M - \tfrac{i}{2}\operatorname{diag}\Gamma_\gamma - \gamma L
  \gamma^\top\big)^{-1}\gamma_{\cdot n}$, $W_c = \sum_\lambda \gamma_{\lambda c}x_\lambda$
  (plus $R^\text{ext}$), in place of {eq}`eq-resonance-reconstruction-rml-solve`. $M$ must
  be positive definite and the $\tilde E_\lambda$ distinct.
- **Signed channel spin.** ENDF-6 lets SCH be negative, the sign only telling apart two
  channels with the same $\lvert s\rvert$ (JEFF-4.0 O-16 writes its α channels with
  $s = -1/2$). The coupling of $\ell$, $s$ and $J$ is checked with $\lvert s\rvert$, and
  the sign stays in the channel's identity.
- **Split sectors.** ENDF may write one $(J, \pi)$ as several spin groups (one per
  channel spin); kika merges them into one sector over the union of their channels, so
  that shared channels interfere and hard-sphere scattering is counted once.
- **Undeclared sectors add nothing.** ENDF-102 (2.4.19) says that in R-Matrix Limited
  "all terms and only those terms specified by the evaluator" enter a calculation, so an
  $(\ell, J, s)$ allowed by an elastic $\ell$ but absent from the file contributes no
  hard-sphere scattering (Reich-Moore, which has no such statement, keeps them). A note
  lists them with the hard-sphere cross-section they would add at the top of the range.
  FUDGE also leaves them out; FRENDY completes $(\ell, s)$ within the $J^\pi$ the file
  lists. On ENDF/B-VIII.1 and JEFF-4.0 only Fe-57 has such sectors (four), and the
  note gives what they would add.

The Coulomb functions of an open channel ($\eta > 0$) are computed in double precision
from Steed's continued fraction for $\rho H_\ell^{+\prime}/H_\ell^+$ (DLMF §33.8,
modified Lentz algorithm), whose real part is $S_\ell$ and imaginary part $P_\ell$, and
from the continued fraction for $F_\ell'/F_\ell$, which gives the phase. The fraction
carries $P_\ell$ only to an absolute accuracy, so how $P_\ell$ is obtained depends on
where $\rho$ lies:

- **Outside or at the edge of the barrier** ($P_\ell \ge \lvert S_\ell\rvert/5$), $P_\ell$
  and $S_\ell$ are taken from the fraction at $\rho$.
- **Inside the barrier**, $S_\ell$ is still taken from the fraction, and $P_\ell$ from
  the Wronskian $F_\ell' G_\ell - F_\ell G_\ell' = 1$. With $F_\ell$ from its power
  series (DLMF §33.6, whose terms have one sign there), $f = F_\ell'/F_\ell$ and
  $p = \operatorname{Re}(H_\ell^{+\prime}/H_\ell^+)$, $G_\ell$ is the dominant root of

  $$
  (p - f)\,G_\ell^2 + G_\ell/F_\ell + (p - f)\,F_\ell^2 = 0 ,
  \qquad P_\ell = \frac{\rho}{F_\ell^2 + G_\ell^2},
  $$ (eq-resonance-reconstruction-coulomb-wronskian)

  a root without cancellation. This route is used when the series is well conditioned
  (the sum of the magnitudes of its terms at most 8 times its value) and the
  discriminant of the quadratic is at least $1/4$.
- **Where it is not**, the fraction is evaluated at $\max(\rho, \rho_\text{turn} + 8)$,
  with $\rho_\text{turn} = \eta + \sqrt{\eta^2 + \ell(\ell+1)}$, and the Riccati
  equations of $S$ and $\ln P$ are integrated inward to $\rho$ in $\ln\rho$ (an
  eighth-order Dormand-Prince scheme with the step control of SciPy's `solve_ivp` (Virtanen et al. 2020),
  relative tolerance $2\cdot10^{-12}$),

  $$
  \frac{dS}{d\ln\rho} = S - \rho^2 + 2\eta\rho + \ell(\ell+1) - S^2 + P^2,\qquad
  \frac{d\ln P}{d\ln\rho} = 1 - 2S .
  $$ (eq-resonance-reconstruction-coulomb-transport)

- **Below $\rho = 0.25$**, with $\eta\rho \le 2$ the Tricomi series (DLMF §13.2.9) gives
  the outgoing wave; with $\eta\rho > 2$ the fraction and the Wronskian are used while the
  fraction converges within 3 000 iterations (its rounding in $S$ grows with their
  number), and nearer the threshold Tricomi's Laplace integral for the outgoing wave,
  rotated to the positive imaginary axis.

For a closed charged channel, $S_c$ is the logarithmic derivative of the decaying
Whittaker function. The same fraction, at $\rho = i\kappa$ and $\eta = -i\eta_c$, is real
and gives it directly while it converges within 40 iterations; beyond them its rounding
passes $10^{-13}$, and a Laplace integral of the Tricomi function $U$ gives it instead.

Both Laplace integrals, open and closed, are evaluated in the compiled kernel by the
trapezoidal rule in the logarithm of the integration variable, with the step halved until
two levels agree (the integrands are analytic in a strip around the real axis, so the rule
converges geometrically); a row whose sum cancels by more than a factor $10^3$, or that
the kernel does not complete for any other reason, is computed by the Python reference,
which uses adaptive quadrature.

A penetrability below the smallest normal double is carried as $\ln P$, and the solve then
bounds the error that its omission makes in every observable (relative
$2\cdot10^{-12}$); an unbounded case raises. Channels of different spin groups that
differ only in their MT, spin, label or external R-matrix (the same pair, $\ell$ and
radii) share one evaluation of these functions per batch of energies, since the functions
depend on none of those.

**Limits and failure modes.** Refused: KRM=1, 2 (SLBW, MLBW written as LRF=7); a
formalism whose approximation is neither `ReichMoore` (KRM=3) nor `FullRMatrix` (KRM=4),
the GNDS-2.0 names (an ENDF LRF=7 range decodes to them from KRM, and the GNDS reader maps
the spellings `Reich_Moore` and `Full R-Matrix` that some published files carry to the
same two); an unknown boundary condition; a global radius policy on LRF=7 (the
channels carry their radii); an attractive charged exit; a charged pair on a neutron MT;
an inconsistent parity, spin or channel spin, a missing Q or an elastic pair that
disagrees with the incident target (these three raise `ValueError`); a capture channel not eliminated under KRM=3, or an external
R-matrix under KRM=4; an active KPS phase (imaginary part $> 0$, `ValueError`) or a KPS absorption
without an owning reaction; a degenerate Brune level set; an open, active channel whose
penetrability underflows without a representable logarithm.

Not checked in the run: an LRF=7 range is not compared with a second algebra while it is
reconstructed (its tests compare it with a level-space solve). Its guards in the run are
the residual of its own inversion and the flux balance, and a wrong sum inside the
channel matrix passes both.

### Adler-Adler and other formats

Adler-Adler (LRF=4) and LRF values other than 1, 2, 3, 7 are not read: the ENDF reader
records the range as unsupported, the conversion report is then not clean for
cross-sections, and reconstruction refuses the material (`conversion-not-clean`). GNDS has
no node for LRF=4, and no evaluation in ENDF/B-VIII.1, JEFF-4.0 or JENDL-5 uses it. RECONR
(NJOY 2016.78) and FRENDY (20241030) evaluate it, but multiply the total background by
$c/\sqrt{E}$ twice, and FRENDY writes the reduced energy of a level as `det - ene_val / dwt`
where RECONR has `(de-e)/dw`. A material with
several isotopes in MF 2 (NIS > 1) is refused for the same reason.

### Assembling the material

1. **Context.** $A$ and $I$ come from the model's particle data, or are given as a
   `NeutronContext`. `reconstruct_endf` takes them as the evaluation declares them: the
   elastic pair of an LRF=7 range; otherwise the AWRI of the first MF 2 block that states
   one (else MF 1 AWR) and the SPI of the first range. A block's own AWRI applies to that
   block.
2. **Ownership.** Each MF 2 partial (MT 2, 18, 102, a competitive or channel MT) is added
   to the model reaction with that MT. MT 18 is owned by MT 19 when the suite represents
   fission by its chances (MT 18 a sum of MT 19, 20, 21, 38), so that the resonance
   fission enters MT 18 once, through MT 19 (ENDF-6 §3.4.5). A partial with no exclusive
   reaction, or omitted from the total's graph while non-zero, is an error.
3. **Kinematic thresholds.** For every exclusive reaction with $Q < 0$, the threshold
   $E_\text{thr} = -Q\,(A+1)/A$ is rounded to seven significant figures and raised by
   one unit in the seventh, $E^{(7)}_\text{thr}$ (with $A$ from the model's particle
   data, else from the context). A table whose first energy lies below
   $E^{(7)}_\text{thr}$ has that energy replaced by it, and each following energy the
   move overtakes is raised one unit in its seventh figure above the one before it. The
   values are not changed, so the evaluator's first value (normally 0) now sits at
   $E^{(7)}_\text{thr}$; sums follow from their leaves.
4. **Segments.** The domain (the union of the evaluated tables, which must equal the
   projectile domain the evaluated style declares, when it declares one) is cut at every
   region boundary, every end and discontinuity of a table (a repeated energy, a histogram
   knot), and every step of a
   radius or parameter table. At a shared boundary the region on the right owns the point;
   the segment on the left is evaluated at the next representable energy below it, so the
   output keeps a repeated energy with both one-sided values. Before this, a table that
   runs past the declared upper end, and has that end as a node, is cut back to it,
   because the evaluation states nothing beyond its domain (`clipped_tails` in the report,
   with the largest value dropped; a tail that is not zero also raises a warning). A table
   that passes the end with no node there is refused as a domain that is not covered.
5. **Seeds.** In a resonance segment: energies equally spaced in $\ln E$, 65 across the
   segment but never more than 64 per decade (a narrow segment gets two or three), the ends,
   every knot of the backgrounds, radii and parameter tables, competitive thresholds,
   and for every level with $E_\lambda > 0$ its energy, its shifted peak (for SLBW/MLBW
   four fixed-point iterations of {eq}`eq-resonance-reconstruction-widths`; for R-Matrix
   Limited eight of $E_\lambda - \sum_c\gamma_{\lambda c}^2\operatorname{Re}L_c$), and
   $E_\lambda \pm m\,\Gamma_\lambda$ for 35 values of $m$ equally spaced in $\ln m$ from
   $1/64$ to $128$. Outside resonance regions, the knots of the evaluated tables. In
   both, 0.0253 eV when the segment holds it (as RECONR does), so the value quoted
   most is a node, not a point of a chord.
6. **Refinement.** All reactions of a segment are refined on one shared grid
   (`kika.algebra.refine`). Each panel is probed at the fractions 0.25, 0.5, 0.75; a
   panel that passes is also probed at 0.1127, 0.2764, 0.7236, 0.8873. Where a reaction
   changes sign across a panel (an SLBW elastic, a negative background), the panel is
   also probed, from the start, at the root of that reaction's chord: there the budget is
   atol alone and no fixed fraction lands on it. In such a panel the probes are rounded to
   energies the ENDF eleven-character field can hold, and the chord root becomes a node
   only if it is one, so that the nodes closing in on a root stay distinct once written. A
   failing panel between two adjacent field energies is accepted and counted (*Limits and
   failure modes*). A panel fails when
   any reaction has $f\,r > 1/2$ ({eq}`eq-resonance-reconstruction-budget`,
   {eq}`eq-resonance-reconstruction-thermal`) at any probe; it
   then gains its worst probe and the probe nearest its midpoint. Refinement stops when
   every panel passes, and raises when it exceeds `max_points` (default 200 000;
   4 000 000 in `reconstruct_endf`), `max_iterations` passes (default 40), or a failing
   panel can no longer be split in double precision.
7. **Untouched reactions.** A reaction with no resonance contribution in a segment keeps
   its evaluated lin-lin knots there instead of the shared grid; an exactly constant span
   is stored as its two ends. Sums are rebuilt from their leaves at every node. A
   radionuclide production given as its own table (File 10) gains nothing from MF 2: it
   is re-expressed lin-lin (`kika.algebra.to_linlin`) at half the relative tolerance,
   five times tighter below 0.4999 eV, and left as it is when it is already lin-lin. A
   production stated by its reaction follows that reaction.
8. **Verification.** `attach_reconstruction` re-evaluates the physics exactly (direct
   capture, no channel-space shortcut) at every node, at four other fractions of every
   panel (0.1732, 0.3820, 0.6180, 0.8268) and at the chord root of every panel where a
   stored table changes sign, checks {eq}`eq-resonance-reconstruction-budget`
   for every reaction at 0.6 of the budget, and checks that each stored sum equals the
   sum of its stored leaves to the full budget. The refinement accepts a panel at 0.5,
   and 0.6 leaves room for the probes the grid did not use. The other 0.4 is not given
   away: it belongs to the rounding of a written file, and a table still in memory has
   none. Only then is the new style attached (it
   carries the date it was made, as GNDS requires of every style); the evaluated forms
   are untouched.
9. **Publication.** `write_pendf` checks that the source has not changed since the
   reconstruction (a hash of the model), verifies again at 0.6, resamples each table at the
   energies the ENDF eleven-character fields can represent (the linear table evaluated at
   the rounded energies; knots that round to one energy become that energy and the field
   energies just outside them, each evaluated on the table, while a jump becomes that
   energy twice with its two one-sided values; a jump is a repeated energy, or a one-sided
   limit that kika keeps one float from the knot it belongs to), writes MF 1, 2 and
   3 with LRP=2 and LDRV=1 (ENDF-6 §1.1: MF 2 is kept but its contribution is already in
   MF 3), reloads the file, requires a clean conversion, and verifies the reloaded tables
   against the physics with the full budget, half of which is the rounding of the
   fields. In a panel with no field energy inside, the probes are held to the budget at
   the larger of the panel's two ends where it changes sign. From the panel that holds a
   channel's threshold (an R-Matrix Limited channel, or a Breit-Wigner competitive
   reaction), along the unbroken run of such panels above it, they are accepted where the
   cross-section stays within that budget of the range between the two end values; no
   other panel is excused, so a peak narrower than a field step is refused even where its
   flanks stay between the ends; a sum whose parts cancel near its
   root is held to the budget plus the rounding of their written values. At an energy the
   file repeats, a probe may match the left value instead of the right one: a log-log
   panel that falls to zero is zero just after its first knot, and the field can put that
   jump only at the knot itself. The panels, sums and probes so accepted are counted
   (*Diagnostics*). The destination is replaced only if all of
   this passes. Two rules of the writing keep the file readable by NJOY. In MF 3,
   neighbouring interpolation regions of the same law are written as one (NBT, INT)
   pair, with each jump as a repeated energy: the function is the same, and NJOY holds
   at most 20 regions per table, while a reconstructed table has one per discontinuity.
   The checks that read the file back cut it again at their own region edges, and fail
   if an edge is not a point of the table. In MF 1, the descriptive text keeps only the
   five-line identification block of ENDF-6 §1.1, as RECONR does; the evaluation's
   documentation stays in the evaluation.

{numref}`fig-resonance-reconstruction-grid` shows the result on the s-wave resonance of
Fe-56 at 27.9 keV in JEFF-4.0: the table takes nodes where the elastic falls three orders
of magnitude into its interference minimum near 24.5 keV and around the two narrow
resonances at 22.8 and 34.2 keV, and few on the smooth flanks. Between the nodes, at
20 000 probes none of the steps chose, $f\,r$ stays below the 0.5 at which a panel is
accepted (largest 0.49 in the elastic), half the budget the delivered table is held to.

```{figure} /_static/methods/resonance_reconstruction_grid.*
:name: fig-resonance-reconstruction-grid

Fe-56 of JEFF-4.0 reconstructed at 0 K with the default tolerances. Top: the exact
elastic cross-section (line) and the nodes of the linear table (circles); look at how
the nodes crowd into the interference minimum and onto the narrow resonances. Bottom:
the ratio $f\,r$ of {eq}`eq-resonance-reconstruction-budget` between the table and the
exact physics, for the elastic (solid) and the capture (dashed), at probes equally
spaced in $\ln E$; no probe passes the 0.5 of the refinement, well under the budget of 1.
```

## Conventions and choices

- **The tolerance is mixed, and split in two.** A relative tolerance alone fails at the
  zeros of interference minima; `atol` (default $10^{-12}$ b) bounds the work there. Below
  `atol`/`rtol` ($10^{-9}$ b with the defaults) the absolute part dominates, so a
  cross-section of $2\cdot10^{-11}$ b may be 5 % off and still pass. Where a table
  changes sign, the chord error at the root, $\lvert\sigma''\rvert w^2/8$ over a panel of
  width $w$, can pass $10^{-12}$ b even in the narrowest panel the ENDF energy field allows
  ($10^{-7}$ eV at a few hundred eV); such a panel is accepted and reported. The defaults
  are kika's fixed configuration; `rtol` and `atol` stay options so that a run can be compared
  with another code at its tolerance, and the report states the tolerance delivered. Half
  of the budget is spent on tabulation so that rounding the energies to ENDF fields
  cannot, by itself, push a correct table out of tolerance. NJOY RECONR tests the
  partials in turn against `err`, and accepts an interval up to `errmax` (by default
  $10\,$`err`) when its contribution to the resonance integral is below `errint` (by
  default `err`/20000 b), so its tolerance is not pointwise;
  FUDGE tests each node against the chord to its neighbours and inserts midpoints. Both
  spend the whole tolerance on the grid, so the ENDF rounding of the written file comes on
  top of it.
- **Five times tighter below 0.4999 eV, adapted from NJOY.** RECONR and BROADR divide their
  tolerance by five below 0.4999 eV (`trange`), judged by the upper node of each interval.
  kika judges by the lower node, which is stricter on the one interval that straddles
  0.4999 eV, and applies the rule ({eq}`eq-resonance-reconstruction-thermal`) in the reconstruction,
  the Doppler table ({doc}`doppler-broadening`) and the thinning of the processing chain.
  The reason is the reaction rates: the thermal cross-sections of a $1/v$ absorber are
  convex in energy, so a chord at the full tolerance lies above the curve over the whole
  thermal range, and that bias goes straight into thermal absorption rates. Without the
  rule, the processed H-1 capture of ENDF/B-VIII.1 at 293.6 K is up to $1.3\cdot10^{-3}$
  high, against $2.7\cdot10^{-4}$ for NJOY 2016.78 (both at $10^{-3}$, measured
  2026-10-19).
- **The check is empirical, and every reaction is checked at points the grid did not
  use.** The probes are a finite set of energies; the report says
  `empirical_verification=True` and `global_error_bound=False`. The verification probes
  differ from the refinement probes, so the grid was not built to pass them. FUDGE never
  re-examines a reaction it has marked converged and takes no interior probes, which is
  where its tables leave the tolerance in the comparison under Validation; NJOY does not
  re-check its grid either. The check is what kika's run costs most: on U-238 of
  ENDF/B-VIII.1 the verification took 912 s against 109 s for the reconstruction (one
  thread, measured 2026-10-10), a cost neither other code pays.
- **Seeds per level instead of a dense pattern.** FUDGE seeds hundreds of offsets around
  every resonance; kika seeds the level, its shifted peak and 35 offsets in units of its
  width, and lets the refinement do the rest.
- **Sums are derived, never kept.** An evaluated MT 1 that disagrees with the sum of its
  partials is reported (`source_sum_discrepancies`) and replaced, so the PENDF closes and
  a sum cannot double count a partial. A gap of more than 1 % and $10^{-3}$ b is warned
  about and never refused, since the evaluation has to be processed all the same. In a
  resonance range the gap is the backgrounds' (the same resonance part goes to both
  sides), and the 1 % is of the cross-section, not of the background: a background
  near zero beside a resonance of barns is not a material gap. MT 1 present without an explicit sum graph is
  refused instead of guessed. NJOY accumulates the partials into the sums as it goes;
  FUDGE may add a reconstructed contribution to the background of an evaluated sum. kika
  follows the model's sum graph, so which reactions a sum holds is stated by the data and
  not by a list of MT numbers.
- **Negative values are kept and reported**, never clipped (a background can be negative
  in the resonance range by construction); `minima` in the report gives the smallest
  value per reaction. NJOY clips negative partials and floors the elastic; FUDGE clips
  after assembly. Clipping makes the table depart from the evaluation without saying
  where; a transport code that needs non-negative values can clip on reading, with the
  report saying where it matters.
- **Values in double precision, rounding only on export.** NJOY rounds to seven figures
  while it assembles (SLBW before adding the potential term). kika keeps float64 until the
  file is written, then resamples the verified table at the energies the ENDF fields can
  represent and verifies the file again: on a steep flank, rounding the energies alone
  can take a correct table past its budget, which this catches
  (`kika/processing/tests/test_resonance_suite.py::test_endf_rounding_resamples_steep_flanks_without_mutating_source`).
- **A range boundary is an exact step.** At a boundary between two ranges, or at a
  discontinuity of a table, kika writes a repeated energy with both one-sided values.
  FUDGE replaces the step by a ramp $10^{-8}$ wide in relative energy, and NJOY by a ramp
  of about $5\cdot10^{-7}$; the PENDF of NJOY 2016.78 for Al-27 of ENDF/B-VIII.0 then
  differs from the physics by 62 % in capture just below 845 keV, at the one energy inside
  the ramp, at NJOY's `err` of both $10^{-5}$ and $10^{-6}$ (measured 2026-10-07).
- **Thresholds are raised to the kinematic one, as RECONR does.** Evaluations round
  $-Q(A+1)/A$ to seven figures, sometimes down, and so open a reaction a few parts per
  million below the energy at which it can occur, where its kinematics has no solution
  (ACER reports it as a threshold error). kika applies RECONR's rule (step 3 of the
  assembly): on Au-197 of ENDF/B-VIII.1 it raises 15 reactions, the first energies of
  MT 17 and 51-63 then equal those of the official ENDF/B-VIII.1 HDF5 library of OpenMC (Romano et al. 2015), processed
  with NJOY, at 294 K (measured 2026-10-13;
  `kika/processing/tests/test_kinematic_thresholds.py` checks the rule), and
  $\sigma_{51}(77\,800\ \text{eV})$ moves from 0.002660 b to NJOY's 0.002546 b. It is a
  correction of consistency with the energetics, not a more physical shape near the
  threshold: the linear ramp above it is still the evaluator's, and the move is of parts
  per million in energy.
- **APL with NAPS=1 enters the phase and the penetrability.** For a Reich-Moore range
  with NAPS=1, kika uses a non-zero APL of an $\ell$-block as $a_c$ and $a_\varphi$, as
  NJOY does, because NAPS=1 states that the two radii are the same. FUDGE's ENDF to GNDS
  translation puts APL into the phase only, and the published GNDS files of
  ENDF/B-VIII.1 carry that reading; on Fe-56 of ENDF/B-VIII.1 FUDGE 6.14.0 and kika
  differ in the resonance part of the elastic by up to 1.3 % (at 219.474 keV, in a deep
  interference minimum), with a median of $2.7\cdot10^{-8}$ over 2 303 energies (measured
  2026-10-18). Which one the evaluator
  meant is not settled by the format; kika states its choice here.
- **One radius policy throughout NAPS=2.** NJOY prepares the widths of a NAPS=2 range
  with the mass-formula radius and evaluates $P_\ell(E)$ with the constant AP; kika uses
  the radii of the table under *The radii and the radius flags* everywhere. On a NAPS=2
  test case with a tabulated AP($E$), NJOY 2016.78 differs from both kika and FUDGE's
  routines (run with the same radii and constants) by about 97 % relative, far above
  either tolerance, while those two agree to $1.3\cdot10^{-10}$ relative (measured
  2026-10-07).
- **Level normalisation at the channel energy of the level.** For a level of an
  R-Matrix Limited channel, kika takes the reference penetrability at the channel energy
  of $E_\lambda$, then its modulus, $\lvert E_\lambda - E_\text{channel}\rvert$, as NJOY
  (`betset`) and FUDGE do. Taking it at $\lvert E_\lambda\rvert$ instead refers the width
  of a bound level to the wrong channel energy.
- **Coulomb penetrabilities with their relative accuracy inside the barrier.** NJOY and
  FUDGE compute the charged-channel functions at each energy with COULFG-type continued
  fractions (Steed's method), which give $P_\ell$ only to an absolute accuracy: inside
  the barrier, where $P_\ell$ is a tiny imaginary part next to $S_\ell$, its relative
  error grows. kika takes $P_\ell$ from the Wronskian there
  ({eq}`eq-resonance-reconstruction-coulomb-wronskian`), which keeps it to
  $2\cdot10^{-14}$ in $\ln P$ against 40-digit references, and integrates the Riccati equations
  only where that route is not conditioned. For the closed channel, the fraction (where it
  converges within 40 iterations) and the trapezoidal Laplace integral hold the shift to
  $10^{-13}$ against 40-digit references. What this buys in time: JEFF-4.0 O-16, whose α
  exit (MT 800) is charged in all nine spin groups, reconstructs in 1.4 s on one
  thread, against 5.3 s for NJOY 2016.78 RECONR and 1.6 s for FUDGE 6.14.0 at
  `accuracy` $=10^{-3}$, with 7 740 points in MT 1 against 10 751 and 16 921
  (measured 2026-10-15); a direct integration of the Riccati equations at every energy
  took over 40 minutes. Several L of one pair and radius (Ca-40: α at L = 0, 1, 2) come
  from one continued fraction at the lowest L and the upward recurrence of the outgoing
  wave (DLMF 33.4.3-4); $F'/F$, for the phase, keeps its own fraction at each L.
- **Capture as a positive sum.** kika computes capture directly from the level
  amplitudes ({eq}`eq-resonance-reconstruction-rml-capture`) and uses the flux balance
  only as a check. FUDGE obtains capture from the flux deficit, which loses its relative
  accuracy when capture is small: on a synthetic Reich-Moore level with a tiny capture
  width near a pole, FUDGE's Reich-Moore routines (`getCrossSection`, `getR_S` and
  `invertMatrices`, run on their own through NumPy) return up to $1.9\cdot10^{29}$ b
  (measured 2026-10-07), while kika's capture stays within $10^{-13}$ of the closed
  form (`kika/processing/tests/test_reich_moore.py::test_capture_is_positive_and_accurate_even_below_flux_subtraction`).
- **No fallback.** There is no retry with looser tolerances, another formalism or NJOY;
  a material either reconstructs within its budget or raises (*Limits and failure
  modes*).
- **Physical constants are fixed and recorded** in the context, so a comparison with
  another processor can match them.
- **0 K only.** No Doppler broadening is applied; the PENDF is at 0 K. Heating the
  reconstructed tables is {doc}`doppler-broadening`.

## Limits and failure modes

A refusal raises one of four errors. Two carry a `category` listed in
`kika.processing.resonances.REJECTION_CATEGORIES`:
{py:class}`kika.processing.resonances.UnsupportedResonanceError` (the input is outside what
the engine implements) and
{py:class}`kika.processing.resonances.ReconstructionConvergenceError` (a numerical budget or
a check of the run failed). Two carry none: `ValueError`, when the data contradict
themselves or the format (an LRX=1 level without GT, a negative Reich-Moore capture width,
an inconsistent parity, spin or channel spin in R-Matrix Limited), and
`FloatingPointError`, when a numerical check inside one evaluation fails (the flux balance
or the solve residual of Reich-Moore, a penetrability that underflows, a Coulomb function
that does not converge, a non-finite value). The categories are:

- `already-reconstructed`: the tape is LRP=2;
- `conversion-not-clean`: the conversion to the model lost or approximated data that
  affects cross-sections (an unread LRF, several isotopes, ...);
- `context-missing`: no target mass or spin declared;
- `missing-resonance-regions`: LRP=1 or a resonance background without usable MF 2;
- `incomplete-reactions`, `domain-not-covered`, `internal-gap`: the material is not
  completely represented;
- `total-without-graph`, `sum-without-graph`, `incomplete-total-graph`: a sum cannot be
  certified;
- `missing-radius-policy`: an unresolved range without a radius policy;
- `unsupported-physics`: the refusals that each formalism's *Limits and failure modes*
  lists as `UnsupportedResonanceError`;
- `budget-exhausted`, `memory-budget-exhausted`: `max_points`, or a dense pole system
  larger than `max_work_bytes` (default 64 MiB);
- `verification-failed`, `publication-failed`: a check of step 8 of *Assembling the
  material* failed, or the file could not be written and reloaded cleanly;
- `invalid-J`: a resolved $J$ that no coupling of $\ell$ with a channel spin reaches
  (MLBW and Reich-Moore levels, R-Matrix Limited physical channels; an SLBW level is
  evaluated with its $g_J$ and noted). In the
  unresolved range such a $J$ is taken as stated, as NJOY and FUDGE take it, and noted
  ({doc}`unresolved-resonances`);
- `iterations-exhausted`: the refinement passes ran out before the table converged;
- `float64-separation`: two energies the refinement needs cannot be separated in double
  precision.

Limits of the method: a resonance narrower than the spacing of representable doubles at
its energy cannot be tabulated; a resonance narrow enough that rounding its energy to an
ENDF field moves the peak by more than the budget allows makes publication fail (the
tables are still available); the probes cannot detect a feature that falls between all
seeds and probes of a panel, which is what the per-level seeds are for. Next to a root of a
table, the ENDF energy field can be too coarse for the absolute floor: a panel between two
adjacent field energies may miss it, and a sum whose parts nearly cancel there closes only
to the rounding of their written values. Both are accepted, counted and reported; the error
stays within the budget taken at the larger end of the panel. A reaction that opens inside a
resonance range rises as $\sqrt{E - E_\text{th}}$ above its channel's threshold, steeper
than any chord between adjacent field energies can follow. In memory the table follows it
in float64; written, it holds zero at the field energy below the threshold, and the panels
between adjacent field energies just above it miss the budget whatever table is written.
They are accepted, counted and reported. Fe-57 of ENDF/B-VIII.1, JEFF-4.0 and JENDL-5 is
one case: its first inelastic channel opens at 14.67 keV in the resolved range.

## Validation

The tests cited below, and the three files cited whole, passed on 2026-12-04 with the
compiled kernel loaded (186 passed; the two that read the Fe-56 tape and its GNDS file run
with `--deep`). Every comparison is with an independent calculation written in the
test.

- **Unreachable $J$.** A level or channel whose $J$ no coupling of
  $\ell$ and the channel spin reaches is refused with the category `invalid-J`, in
  MLBW (`kika/processing/tests/test_resonance_foundations.py::test_a_resolved_j_no_coupling_reaches_is_invalid_j`),
  Reich-Moore (`kika/processing/tests/test_reich_moore.py::test_a_j_no_coupling_reaches_is_invalid_j`)
  and R-Matrix Limited
  (`kika/processing/tests/test_r_matrix.py::test_a_physical_channel_j_no_coupling_reaches_is_invalid_j`).
  In SLBW, with $I = 1/2$ and $\ell = 0$, a level at $J = 1/2$ gives exactly twice the
  capture and resonant elastic of $J = 0$, with its note, and the same level in MLBW is
  refused
  (`kika/processing/tests/test_resonance_foundations.py::test_slbw_j_that_does_not_couple_is_evaluated_with_its_statistical_factor`).
- **Channel functions.** $P_\ell$, $S_\ell$ and $\sin^2\varphi_\ell$ against the
  Riccati-Bessel definitions for $\ell = 0..3$, $\rho = 10^{-7}..100$, relative
  $2\cdot10^{-13}$ to $2\cdot10^{-12}$
  (`kika/processing/tests/test_resonance_foundations.py::test_ps_against_bessel_wronskian`);
  the shift difference against a 100-digit recurrence, $2\cdot10^{-14}$, for $\ell$ up to
  64 at two arguments one unit in the last place apart, where for $\ell = 3$ the difference
  of the closed forms is zero in double precision
  (`kika/processing/tests/test_resonance_stability.py::test_shift_difference_against_100_digit_recurrence`).
- **SLBW and MLBW.** An isolated s-wave level against the complex collision amplitude,
  relative $2\cdot10^{-12}$ (elastic) and $2\cdot10^{-14}$ (capture)
  (`kika/processing/tests/test_resonance_foundations.py::test_isolated_swave_partial_widths_and_complex_elastic`);
  two interfering levels (`::test_multilevel_interference_and_block_order_invariance`);
  a shifted p-wave level against an independent collision matrix, $2\cdot10^{-12}$
  (`kika/processing/tests/test_resonance_extended.py::test_shifted_pwave_against_independent_complex_collision_matrix`);
  competition, with the competitive width in the SLBW interference term, against
  $\lvert 1-U\rvert^2$, $2\cdot10^{-12}$ (`::test_competition_against_complex_swave`);
  a missing exit $\ell_x$ takes the elastic one, and the sign of AJ changes nothing
  (`::test_missing_exit_l_takes_the_elastic_l_and_signed_bw_is_invariant`); negative neutron and competitive widths are evaluated and noted
  (`::test_negative_neutron_and_competitive_widths_are_evaluated_with_a_note`); absent $J$ sectors
  (`kika/processing/tests/test_resonance_foundations.py::test_potential_only_includes_absent_spin_sectors`);
  a GT that disagrees without competition is reported and the partial widths used
  (`kika/processing/tests/test_resonance_tabulation.py::test_a_gt_without_competition_that_disagrees_is_reported_and_the_partials_used`);
  an LRX=1 block whose competitive width is within rounding gives the LRX=0 levels
  (`::test_lrx_without_exit_l_needs_a_width_beyond_rounding`).
- **Reich-Moore.** An isolated level against the closed form, $3\cdot10^{-14}$ (capture)
  and $3\cdot10^{-12}$ (elastic), $\ell = 0..3$
  (`kika/processing/tests/test_reich_moore.py::test_isolated_level_against_rm_closed_form_without_bw_shift`);
  capture from $0$ to $0.2$ eV widths to $10^{-13}$ with flux error $< 2\cdot10^{-14}$
  (`::test_capture_is_positive_and_accurate_even_below_flux_subtraction`); exact undamped
  poles (`::test_exact_undamped_pole_uses_limit_and_preserves_unitarity`); the collision
  matrix near a pole against a level-matrix solve written in the test, within
  $4\cdot10^{-10}$ just outside the pole window and $2\cdot10^{-15}$ inside, with and
  without the compiled kernel (`::test_w_near_a_pole_against_the_level_matrix`); a small capture computed wrong fails the flux balance
  (`::test_a_small_capture_computed_wrong_fails_the_flux_balance`);
  the level matrix, with three, two or none of four levels left out of it and in the
  channel background, agrees with the channel solve to $10^{-12}$ on three channels near
  and far from a pole
  (`::test_level_matrix_with_a_channel_background_is_the_channel_solve`), and a
  disagreement of $10^{-8}$ fails the reconstruction
  (`::test_reconstruction_checks_reich_moore_against_the_level_matrix`);
  an LRF=3 range
  and its LRF=7 equivalent give the same collision physics
  (`::test_lrf3_and_equivalent_lrf7_decode_to_identical_collision_physics`); a negative AJ
  whose low channel spin cannot couple takes the high one
  (`::test_a_negative_aj_whose_low_channel_spin_cannot_couple_takes_the_high_one`).
- **R-Matrix Limited.** Channel solve against a dense level-space solve, $8\cdot10^{-14}$
  (`kika/processing/tests/test_r_matrix.py::test_channel_solve_against_independent_dense_level_solve`);
  model cross-sections with closed channels against level space, $3\cdot10^{-12}$
  (`::test_model_cross_sections_against_level_space_including_closed_channels`);
  Coulomb $P$, $S$ against 60-digit references, $5\cdot10^{-10}$
  (`kika/processing/tests/test_r_matrix_advanced.py::test_coulomb_against_60_digit_reference`);
  $\ln P$, $S$ and the phase inside the barrier, at small $\rho$ and near the threshold,
  against 40-digit references, relative $2\cdot10^{-14}$ in $\ln P$ and $10^{-12}$ in
  $S$ and the phase
  (`kika/processing/tests/test_coulomb_native.py::test_barrier_functions_against_40_digit_reference`);
  the closed-channel shift against 40-digit references, $10^{-13}$ on both the compiled
  and the Python route (`::test_closed_shift_against_40_digit_reference`); the barrier route does not call the
  Riccati integration where it is conditioned
  (`::test_the_barrier_route_needs_no_transport_where_it_is_conditioned`); the compiled
  rows equal the Python reference, for open channels $10^{-12}$ in $P$ and $10^{-11}$ in
  $S$, for closed ones $10^{-13}$
  (`::test_native_open_rows_are_the_reference`, `::test_native_closed_rows_are_the_reference`);
  points of the proton and α exits of Ca-40 just above threshold, where the fraction
  does not converge, against 40-digit references, $2\cdot10^{-15}$ in $\ln P$ and
  $10^{-14}$ in $S$ (`::test_threshold_laplace_against_40_digit_reference`);
  a relativistic charged exit against a 60-digit level matrix
  (`kika/processing/tests/test_r_matrix_advanced.py::test_relativistic_charged_against_independent_60_digit_level_matrix`);
  the ladder of L by upward recurrence against a 40-digit reference, relative
  $2\cdot10^{-14}$ in $\ln P$ (absolute $10^{-13}$) and $10^{-13}$ in $S$ (`kika/processing/tests/test_coulomb_native.py::test_ladder_by_upward_recurrence_against_40_digit_reference`); Brune
  parameters against Brune's equation 33 and the formal transform, $3\cdot10^{-11}$
  (`kika/processing/tests/test_r_matrix_completion.py::test_brune_collision_against_independent_equation_33_and_formal_transform`);
  threshold Coulomb shifts against 70- and 90-digit Whittaker references
  (`::test_threshold_coulomb_against_independent_70_and_90_digit_whittaker`); an ENDF
  LRF=7 section with KRM=4 reconstructs under the approximation it decodes to
  (`kika/processing/tests/test_r_matrix_advanced.py::test_an_endf_krm4_section_reconstructs_without_overriding_the_approximation`).
- **Tabulation.** The table's integral against an independent adaptive quadrature of the
  physics, within the budget
  (`kika/processing/tests/test_resonance_tabulation.py::test_tabulated_integral_against_independent_adaptive_quadrature`);
  ENDF decimal write and parse stay within the budget
  (`::test_endf_actual_decimal_write_and_parse_are_within_budget`); a peak that rounding
  destroys is rejected (`::test_endf_rounding_can_destroy_a_narrow_peak_and_is_rejected`);
  steep flanks are resampled at the rounded energies
  (`kika/processing/tests/test_resonance_suite.py::test_endf_rounding_resamples_steep_flanks_without_mutating_source`);
  competition in MF 3 is not added twice
  (`::test_competition_already_in_background_is_not_added_twice`); an SLBW elastic that
  goes negative meets the absolute floor at the root of its chord
  (`::test_a_chord_that_crosses_zero_meets_the_floor_at_its_root`, and in the refinement
  engine `kika/algebra/tests/test_refinement_strategies.py::test_sign_roots_hold_the_absolute_floor_where_a_chord_crosses_zero`);
  at $10^{-12}$ b the nodes around such a root are energies an ENDF file can hold
  (`kika/processing/tests/test_resonance_suite.py::test_the_nodes_around_a_root_are_energies_an_endf_file_can_hold`); with a coarser
  field standing in for the ENDF one, a root it cannot resolve is accepted within the
  budget at its panel's ends and reported
  (`::test_a_root_the_field_cannot_resolve_is_accepted_within_its_panel_and_reported`,
  and in the engine `kika/algebra/tests/test_refinement_strategies.py::test_a_field_keeps_the_nodes_of_a_crossing_panel_on_it`, while a
  panel the field can still split is not excused,
  `::test_a_field_does_not_excuse_a_panel_that_keeps_its_sign`); a competitive channel that
  opens as a square root at an energy the field cannot hold is written with zero at the
  field energy below its threshold, verified, and its field-limited panels reported
  (`kika/processing/tests/test_resonance_suite.py::test_a_square_root_opening_at_an_energy_the_field_cannot_hold_is_written_and_reported`);
  a peak narrower than the field step, written, is refused
  (`::test_a_peak_narrower_than_the_field_step_is_refused_once_written`); the writer merges
  knots that round to one energy and keeps a jump
  (`::test_endf_resampling_merges_knots_that_round_to_one_energy`,
  `::test_endf_resampling_keeps_jumps_and_unrepresentable_boundaries`); above a threshold, a
  value between a panel's ends is accepted and a peak above them is not, and the run of
  accepted panels ends at the first one the field can split
  (`::test_field_steps_their_acceptance_and_the_field_energies_around`);
  a table 0.8 of the budget off passes the check of a written file and fails the one in
  memory (`::test_tables_in_memory_are_held_closer_than_a_written_file`); a stated total
  0.02 b off its parts' 0.5 b background is not a material gap beside a cross-section of
  2.6 b, and 0.5 b off is
  (`kika/processing/tests/test_resonance_material.py::test_a_stated_sum_in_a_resonance_range_is_measured_against_the_cross_section`); fission is owned by
  the first chance (`kika/processing/tests/test_resonance_material.py::test_mf2_fission_is_owned_by_first_chance_and_summed_once`).
- **Compiled kernel against NumPy.** The exact compiled path against the NumPy solver on
  the Fe-56 Reich-Moore range of the test tape, $10^{-11}$
  (`kika/processing/tests/test_rm_native.py::test_the_exact_native_witness_is_the_numpy_reference_on_a_real_region`);
  the compiled Breit-Wigner sums, $5\cdot10^{-13}$
  (`kika/processing/tests/test_resonance_workspace.py::test_native_bw_matches_reference_all_levels_and_missing_spin_sectors`).
- **End to end on a tape.** `reconstruct_endf` on
  `kika/endf/tests/data/micro_fe56_structural.endf`, its tables and its report
  (`kika/endf/tests/test_reconstruct_endf.py`); the PENDF written, reloaded and not
  reconstructed twice
  (`kika/endf/tests/test_reconstruct_endf.py::test_pendf_is_written_reloaded_and_not_reconstructed_twice`,
  deselected by default, run with `-k`, passed 2026-10-18); parallel verification equals
  the serial one (`::test_parallel_verification_is_the_serial_one`); the ENDF field
  rounding (`kika/endf/tests/test_reconstruction_precision.py`); each check of the
  report flags what it should (`kika/endf/tests/test_reconstruct_endf.py::test_each_check_flags_what_it_should`).
- **Kinematic thresholds.** A table that opens below the threshold is raised to
  $E^{(7)}_\text{thr}$, is zero below it and keeps its values
  (`kika/processing/tests/test_kinematic_thresholds.py::test_a_table_below_the_kinematic_threshold_is_raised_to_reconr_s_value`);
  overtaken points move up one place each
  (`::test_points_the_move_overtakes_are_pushed_up_one_place_each`); a table already at
  the threshold is left alone (`::test_a_table_already_at_reconr_s_threshold_is_left_alone`).
- **A PENDF NJOY can read.** Neighbouring regions of one law are written as one, state
  the same function, and are cut back at the original edges without inventing one
  (`kika/endf/model_adapter/tests/test_a_kika_pendf_is_readable_by_njoy.py`); the MF 1
  identification block is kept (`::test_a_pendf_keeps_the_identification_block_of_mf1`).
  `kika/endf/tests/test_reconstruct_endf.py` and
  `kika/processing/tests/test_resonance_publication.py` check the write, the reload and the
  report end to end, and are run whole.
- **Parameters read by two parsers.** The 312 Fe-56 resonances read from ENDF-6 by kika
  and from GNDS written by FUDGE agree to $10^{-12}$
  (`kika/gnds/tests/test_resonance_oracle.py::test_both_encodings_hold_the_same_312_resonances`);
  this checks the input, not the cross-sections; it needs the tape and GNDS data
  (`--deep`).

### Comparison with NJOY and FUDGE

These comparisons are not tests of this repository: NJOY and FUDGE are neither
dependencies of kika nor the truth, and a test pinned to them would fail the day kika
improves on them. NJOY 2016.78 (Linux build), FUDGE 6.14.0; the evaluations of ENDF/B-VIII.1. The three codes ran at
the same relative tolerance, $10^{-3}$: kika at its defaults, `rtol` $=10^{-3}$ and
`atol` $=10^{-12}$ b; NJOY RECONR with `err` $=$ `errmax` $=10^{-3}$ and `errint`
$=10^{-8}$; FUDGE with `accuracy` $=10^{-3}$ unless stated. With `errmax` equal to
`err`, RECONR's test is purely relative (`errint` acts only when `errmax` exceeds
`err`), and FUDGE has no absolute tolerance among its settings (its only absolute test
is internal: next to a cross section below $10^{-50}$ b it accepts steps under
$10^{-3}$ b), so neither code has a counterpart of kika's `atol`. The
metric is the ratio $r$ of {eq}`eq-resonance-reconstruction-budget` with kika's tolerance
(1 uses all of it), of each code's linear table against kika's exact evaluation of the
physics (direct per-level sums plus the background, not its table), at 16 384 points
equally spaced in $\ln E$ in each resolved range and the centre and flanks of every
level, to which two kinds of probes are added that seek out the worst points of the
tables, and so include some of their nodes: the 16 nodes where each pair of tables
differs most, per reaction, and the worst probes of an earlier probe set of the same
kind (2026-10-10); MT 2, 18 and 102 in the resolved range, with a margin of $10^{-6}$ relative
around range boundaries. Table {numref}`tab-resonance-reconstruction-accuracy` gives the
largest ratio of each code. The ratios were computed on 2026-12-04, with kika's tables
reconstructed that day and NJOY's and FUDGE's produced on 2026-10-10. Counting them with
`atol` $=10^{-8}$ b moves NJOY's and FUDGE's only in the third figure; kika's Fe-56
maximum becomes 0.49.

~~~{table} Largest $r$ of each code's table against kika's exact physics, ENDF/B-VIII.1, relative tolerance $10^{-3}$ and `atol` $=10^{-12}$ b (1 uses the whole budget).
:name: tab-resonance-reconstruction-accuracy

| Material | kika | FUDGE | NJOY |
|---|---|---|---|
| Au-197 | 0.50 | 0.24 | 1.2 |
| Fe-56 | 0.50 | 13 | 1.3 |
| Pu-239 | 0.50 | 6.0 | 2.0 |
| U-235 | 0.50 | 7.4 | 1.6 |
| U-238 | 0.50 | 0.61 | 1.8 |
| Zr-90 | 0.50 | 0.55 | 1.5 |
~~~

kika's maxima sit at 0.5 because it tabulates to half the budget at its own probes;
between them the ratio can pass it slightly (0.5002 on U-238). The reference is
kika's physics, so the table answers only if the codes agree on the physics, which was
checked by evaluating each code's own kernel at the worst probes:

- **FUDGE, U-235.** Its kernel agrees with kika's to $9\cdot10^{-9}$ relative in elastic
  and $8\cdot10^{-9}$ in fission and capture, so the excess is tabulation: FUDGE checks
  each node against the chord to its neighbours and never returns to a reaction it marked
  converged. At `accuracy` $=10^{-4}$ it passes a set of 25 891 probes of the same kind
  (maximum 0.95, against kika's 0.50 at $10^{-3}$; measured 2026-10-09, with `atol`
  $=10^{-8}$ b in the ratio) but not an adversarial set of 26 044 energies around the
  worst panels (fission 1.6, capture 1.7, 21 and 22 probes above 1).
- **FUDGE, Fe-56.** At `accuracy` $=10^{-4}$ the ratio stays 13. Here the kernels
  themselves differ, by 1.3 % in elastic at the worst probe, in the deep interference
  minima near 73 keV and 219 keV. The cause is the APL convention under *Conventions and choices*:
  FUDGE's reconstruction takes the penetrability from AP and only the phase from the
  L=1 APL. A 40-digit evaluation of the same Reich-Moore range under each reading
  matches kika to $2\cdot10^{-10}$ and FUDGE to $3\cdot10^{-7}$, and the two readings
  differ by the same 1.3 % at 219.474 keV; FUDGE with APL in the penetrability as well
  matches kika to $3\cdot10^{-7}$ (measured 2026-10-18).
- **NJOY.** Its excesses (up to twice the budget) come from its grid, not its kernel.
  NJOY's own node values agree with kika's exact kernel plus the background to the
  PENDF's seven digits ($\le 6\cdot10^{-4}$ of the budget, about 40 000 nodes per
  reaction in the six materials), and the exact kernel on NJOY's grid reproduces every
  worst-probe excess (Pu-239 capture 2.0, U-238 capture 1.8). RECONR accepts a panel
  on one test point, its midpoint rounded to seven figures, while the largest error of
  the panel lies elsewhere (Pu-239 capture: 0.054 of the budget at the test point, 2.0
  at 3406.9034 eV; measured 2026-10-18).

In time (seconds, the reconstruction alone; kika's `reconstruct_suite` with the tape's
context, at its default tolerance, wall time measured 2026-12-04 on one process with one
worker and, in brackets, with the default workers; FUDGE 6.14.0 at `accuracy`
$=10^{-3}$, wall time excluding its ENDF to GNDS translation; NJOY 2016.78, the CPU time
of RECONR as NJOY's own output reports it, without MODER or the program's launch; FUDGE
and NJOY measured 2026-10-10 on the same machine, one process each), Table
{numref}`tab-resonance-reconstruction-timing`:

```{table} Reconstruction time in seconds, ENDF/B-VIII.1; kika on one worker and, in brackets, on its default workers.
:name: tab-resonance-reconstruction-timing

| Material | kika | FUDGE | NJOY |
|---|---|---|---|
| Au-197 | 0.71 (0.66) | 0.19 | 0.30 |
| Fe-56 | 2.6 (2.6) | 0.66 | 1.0 |
| Pu-239 | 20 (14) | 19 | 13 |
| U-235 | 44 (33) | 42 | 35 |
| U-238 | 74 (50) | 92 | 86 |
| Zr-90 | 1.1 (1.0) | 0.20 | 0.20 |
```

On the light materials FUDGE and NJOY are about 2.5 to 5 times faster than kika. On Pu-239
and U-235 NJOY is the fastest, by a factor of 1.3 to 1.6 on one worker, and kika on its
default workers matches it. On U-238 kika is the fastest. Part of kika's cost is a
choice: it evaluates the physics at seven probes inside every final panel, where RECONR
tests one point and FUDGE checks each node against the chord of its neighbours, and it
keeps every table within half the budget, where NJOY's tables exceed the whole budget on
all six materials and FUDGE's on Pu-239 and U-235 (Table
{numref}`tab-resonance-reconstruction-accuracy`; FUDGE's Fe-56 excess is the kernel
difference above).

## Diagnostics

`EndfReconstruction.report` (the `report` of the `SuiteReconstructionResult`) holds:

- `regions`: one entry per segment, with `domain`, `points`, `iterations`, `evaluations`,
  `refinement_maxima` and `verification_maxima` per reaction (largest $r$ of
  {eq}`eq-resonance-reconstruction-budget` at the refinement and verification probes,
  multiplied by the thermal factor of {eq}`eq-resonance-reconstruction-thermal`;
  both should be $\le 0.5$, since the refinement accepts a panel only when every probe
  passes at half the budget, except on panels limited by the ENDF field),
  `verification_worst` (energy, exact
  and tabulated values) and `integrals` (estimates of $\int\sigma\,dE$ and
  $\int\sigma\,dE/E$ by three-point Gauss-Legendre on each panel, with the integral of
  $\lvert\sigma - \sigma_\text{lin}\rvert$);
- `source_sum_error_ratios`, `source_sum_discrepancies`: how far each evaluated sum is
  from the sum of its leaves, and where. **A ratio above 1** means the evaluation's own
  MT 1 (or other sum) is inconsistent, and the output differs from it;
- `material_sum_discrepancies`: the sums whose gap passes 1 % of the cross-section and
  $10^{-3}$ b, with where, the stated and summed backgrounds, the cross-section of the
  parts there and on how many probes;
- `minima`: the smallest value per reaction; **a negative minimum** is a negative
  cross-section kept as computed;
- `level_matrix_checks`: per Reich-Moore range, how many nodes were solved again with the
  level matrix ({eq}`eq-resonance-reconstruction-rm-level-matrix`), and the largest relative
  disagreement of $W$ and of the capture, with where; above $10^{-9}$ the run fails;
- `preparation_notes`: what preparation assumed or corrected (a rounded GT, a declared
  AWRI, a zeroed negative competitive width);
- `raised_thresholds`: for each reaction whose first energy was moved to its kinematic
  threshold (step 3 of the assembly), the evaluated and the new first energy. An entry
  says the evaluation opens the reaction a few parts per million below the energy at
  which it can occur; it is a correction of the abscissa, not of the values;
- `clipped_tails`: for each reaction whose table ran past the declared domain, the old
  and the new last energy and the largest value dropped (step 4 of the assembly);
- `source_conversion_report`: the conversion report of the source, whose losses would
  have blocked the reconstruction;
- `points`, `stored_points`, `domain`, `context`, `options`, `resonance_partial_owners`,
  `engine` (`kika-native-suite-9`; it names the reconstruction physics and changes
  whenever a change of kernel, grid or publication alters a reconstructed value, so a
  cache keyed on it is invalidated exactly then), `source_sha256`.

After `write_pendf`, `EndfReconstruction.publication` holds the reload's `maxima` and
`worst` per reaction and `field_limited`: per reaction, how many panels next to a root or a
threshold were
accepted at the field's limit, the largest ratio and absolute error there and its energy,
for a sum, how many probes closed only within its parts' written rounding, with the
largest gap, and how many probes at a repeated energy matched only its left value, with
the first such energy and the largest difference from the written right value. It is empty for most materials.

`report_document()` renders the same, with the tape's MF 1 and MF 2 flags, as a
dictionary, text or an HTML page (`to_dict`, `to_text`, `to_html`, `save`; the
dictionary's `schema` key names its version). It opens with a verdict that follows from
a list of checks, each `passed`, `note`, `warning`, `failed` or `not run`, and with the
meaning of each level printed under it:

| Check | What it compares | Should worry the user when |
|---|---|---|
| `tabulation` | the tables against the reference at four interior points per panel | `failed` (the run normally raises before); `note` lists the panels accepted at the ENDF field's limit |
| `pendf` | the reloaded PENDF against the reference, at every node and four interior points | `failed` (the file is then not kept); `not run` without `write_pendf`; `note` lists `field_limited` (panels, sum closures, jumps) |
| `source_sums` | each sum the evaluation stores against the sum of its parts | `warning`: the evaluation is inconsistent, and the reconstructed sum differs from the one it prints |
| `negatives` | the sign of every value | `warning`: negative values kept as computed |
| `grid` | ascending energies; a repeated energy only at a real jump | `note` for a jump of the evaluation's own MF 3 away from a range boundary; `failed` for decreasing energies |
| `integrals` | $\int\sigma\,dE$ of each table against an accurate estimate of the reference's | `note` when the absolute tolerance dominates a small reaction |
| `parameters` | the adjustments preparation made (a width negative by rounding, a block's own AWRI) | `note`, each adjustment listed |
| `tables` | the MF 3 tables as stated: `raised_thresholds` and `clipped_tails` | `note` for a threshold raised within rounding or a tail of zeros cut; `warning` for a threshold more than rounding below the kinematic one, or a nonzero tail cut past EMAX |
| `conversion` | what reading the file lost or approximated in MF 2 and MF 3 | `warning`: the result may not reflect the evaluation there |

It then lists the findings, what was done, the resonance ranges (LRU, LRF, NRO, NAPS and
AP, shown in fm), one row per MT (points, jumps, finest $\Delta E/E$, negatives, worst
verification ratio, integral difference), the sum graph, the conversion notes and the
timings, with the engine's segments and iterations folded under the run details. A
caller of {py:meth}`kika.processing.resonances.PreparedResonances.evaluate` can also pass a `diagnostics` dictionary, which
collects the largest solve residual and flux error of each formalism.

## Implementation

- Translated from NJOY2016: RECONR's threshold rule (`lunion`) in
  `kika.processing.resonances.suite`. Translated from SciPy 1.15.2: the initial step, step
  control and error norm of `solve_ivp`'s DOP853 method, in the transport of
  `kika.processing.resonances._coulomb_native`; the Butcher tableau is read from SciPy at
  run time. Adapted from NJOY2016: RECONR's and BROADR's thermal tightening (`trange`
  and the factor of five) in `kika.processing.tolerances`, tested on the lower node of each
  interval. Adapted from fdlibm: the sine and cosine that `_rm_native` uses in the
  unresolved-range integrand (the reduction by $\pi/2$ of `e_rem_pio2.c` and the
  polynomials of `__kernel_sin` and `__kernel_cos`), and the two-term split of $\ln 2$ in
  its exponential. The formalisms and the tabulation are
  kika's own code. The licence page lists these with their notices ({doc}`/license`).
- Followed, in kika's own code: RECONR's `csrmat` in the channel spin of a Reich-Moore
  level whose signed AJ names a spin that cannot couple (`prepare_reich_moore`); NJOY's
  `betset` and FUDGE in the channel energy at which an R-Matrix Limited width is referred
  to its level, and FUDGE in the mass of an excited residual (`prepare_r_matrix`).
- `kika.endf.reconstruction`: `reconstruct_endf` (read MF 1, 2, 3; decode; context;
  reconstruct), `EndfReconstruction` (`tables_by_mt`, `write_pendf`, `report_document`).
- `kika.endf.reconstruction_report`: the report document and its checks.
- `kika.endf.writers.assemble`: `writeReconstructedEndfTape` (verify, resample, write
  LRP=2, reload, verify again); `kika.endf.model_adapter.encode` merges the
  interpolation regions of one law, and `kika.endf.model_adapter.pendf` trims the MF 1
  text.
- `kika.processing.resonances.suite`: `reconstruct_suite`, `attach_reconstruction`,
  ownership, kinematic thresholds, sum graph, segments, verification.
- `kika.processing.resonances.prepare`, `prepare_reich_moore`, `prepare_r_matrix`: the
  checks and the normalisation of each formalism into immutable groups, radii and
  amplitudes; `radii`: radius functions.
- `kika.processing.resonances.breit_wigner`, `reich_moore`, `r_matrix`, `brune`: the
  formalisms; `reich_moore` also holds the level-matrix algebra that checks each
  Reich-Moore range; `channel_functions`, `coulomb`, `kinematics`: channel functions and
  kinematics.
- `kika.processing.resonances.assemble`, `tabulate`, `grid`: backgrounds, sums,
  refinement and the low-level `tabulate_resonances`.
- `kika.processing.tolerances`: the thermal range and factor of
  {eq}`eq-resonance-reconstruction-thermal`, shared with the Doppler table and the
  thinning.
- `kika.processing.resonances._rm_native` (C, built with the package) and
  `_rm_acceleration`: the compiled level sums for Reich-Moore, diagonal R-Matrix Limited
  and Breit-Wigner, and the unresolved integrand. They are used only for normal-range
  inputs (finite level energies, widths and amplitudes in the normal float64 range for
  Reich-Moore and R-Matrix Limited, with no minimum of levels and at most six channels
  per spin group; at
  least 8 levels, $\ell \le 2$, a constant radius and no competition for Breit-Wigner),
  their level sums on up to four native threads, bit-identical to one,
  during tabulation only when `rtol` $\ge 10^{-3}$, and during verification in their
  exact form; otherwise, or when the extension is not loaded
  (`kika.processing.resonances.native_available`), the NumPy solver gives the same
  quantities. Nothing is compiled at run time.
- `kika.processing.resonances._coulomb_native` (C, built with the package): the open and
  closed charged-channel functions per row, with the algorithm of
  `kika.processing.resonances.coulomb`, which computes any row the compiled kernel does
  not complete, or raises.
- `kika.processing.resonances.parallel`: the verification physics on at most
  $\min(4, \text{cores}/2)$ workers at low priority, for large materials (more than
  $10^9$ energy-level products): processes for R-Matrix Limited and for the largest
  materials, threads otherwise (the compiled Reich-Moore sums release the interpreter);
  results are bit-identical to the serial path.

## References

- D. A. Brown (ed.), *ENDF-6 Formats Manual*, Brookhaven National Laboratory (2023),
  doi:10.2172/2007538: Ch. 2 (MF 2, §2.2.1 NRO and NAPS), §1.1 (LRP), §3.4.5 (MT 19),
  App. D (the resonance formulas).
- R. E. MacFarlane, D. W. Muir, R. M. Boicourt, A. C. Kahler and J. L. Conlin, *The NJOY
  Nuclear Data Processing System, Version 2016*, Los Alamos National Laboratory (2017),
  doi:10.2172/1338791: RECONR.
- FUDGE: C. Mattoon, B. Beck and G. Gert, "Managing and processing nuclear data libraries
  with FUDGE", *EPJ Web of Conferences* 284, 14010 (2023), doi:10.1051/epjconf/202328414010.
- FRENDY: K. Tada, A. Yamamoto, S. Kunieda, C. Konno, R. Kondo, T. Endo, G. Chiba, M. Ono
  and M. Tojo, "Development of nuclear data processing code FRENDY version 2", *Journal of
  Nuclear Science and Technology* (2024), doi:10.1080/00223131.2023.2278600.
- N. M. Larson, *Updated User's Guide for SAMMY: Multilevel R-Matrix Fits to Neutron Data
  Using Bayes' Equations*, Oak Ridge National Laboratory (2008), doi:10.2172/941054.
- P. K. Romano, N. E. Horelik, B. R. Herman, A. G. Nelson, B. Forget and K. Smith,
  "OpenMC: a state-of-the-art Monte Carlo code for research and development", *Annals of
  Nuclear Energy* 82, 90-97 (2015), doi:10.1016/j.anucene.2014.07.048.
- P. Virtanen et al., "SciPy 1.0: fundamental algorithms for scientific computing in
  Python", *Nature Methods* 17, 261-272 (2020), doi:10.1038/s41592-019-0686-2.
- fdlibm, the freely distributable C mathematical library of Sun Microsystems,
  <https://www.netlib.org/fdlibm/>.
- C. R. Brune, "Alternative parametrization of R-matrix theory", Phys. Rev. C 66, 044611
  (2002).
- *NIST Digital Library of Mathematical Functions*, <https://dlmf.nist.gov/>: §13.2,
  §33.4, §33.6, §33.8.
- A. M. Lane and R. G. Thomas, "R-matrix theory of nuclear reactions", *Reviews of
  Modern Physics* 30, 257-353 (1958).
- C. W. Reich and M. S. Moore, "Multilevel formula for the fission process", *Physical
  Review* 111, 929-933 (1958).
