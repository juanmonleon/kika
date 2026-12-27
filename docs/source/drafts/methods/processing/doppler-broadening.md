# Broadening scalar cross-sections in a free gas

```{admonition} At a glance
:class: note
**Computes:** pointwise and linear-table neutron cross-sections at a higher target temperature.
**Applies to:** complete scalar neutron/laboratory-frame source tables for one nuclide.
**Entry points:** {py:func}`kika.processing.doppler.evaluate_broadened`, {py:func}`kika.processing.doppler.broaden_curve`, {py:func}`kika.processing.doppler.broaden_suite`.
**Status:** experimental — since 0.5.0.
```

```{versionchanged} unreleased
In the processing chain the table has an absolute floor of $10^{-12}$ b and the source below
its first energy is continued by the two-point law {eq}`eq-doppler-two-point`; a later
verification applies the thermal factor as the construction does; a free neutron target is
broadened (`CHANGELOG.md`, *Unreleased*).
```

## Background

A Maxwellian free-gas target changes the reaction rate through the relative
projectile/target velocity. The scalar operator follows Beck, *Correcting a cross
section for a thermal target*, sections Theory and Heating a heated cross section.
It uses a non-relativistic neutron laboratory-frame energy. Bound-atom thermal
scattering and secondary distributions require separate models.

## What it computes

Let $A=M/m_n$, $\Delta T=T_1-T_0$, $h=\sqrt{k_B\Delta T/A}$,
$x=\sqrt E$, and $z=x/h$. The constant is
$k_B=8.617333262145\times10^{-5}$ eV/K. For $\Delta T>0$ the complete supported
input table $\sigma_0$ determines the result:

$$
\sigma_{T_1}(E)=\frac{1}{x^2h\sqrt\pi}
\int_0^\infty y^2\sigma_0(y^2)
\left[e^{-(y-x)^2/h^2}-e^{-(y+x)^2/h^2}\right]dy.
$$ (eq-doppler-operator)

This includes the velocity weighting in the rate; it is not a Gaussian
convolution of $\sigma(E)$ in energy. Equal temperatures return the input
function. A hotter convolution-compatible source uses the temperature increment
(Beck, Heating a heated cross section). The operator makes no claim about unknown
source reconstruction error.

## Method

### Analytic panels

The input is linear in energy on every panel. Set $y=x+h s$ and split the supported
thermal range into local intervals $s=s_0+d u$, $0\le u\le1$, with $d\le1/4$.
The weighted cross-section on an interval is a polynomial
$P(u)=(1+s/z)^2\sigma_0(E(1+s/z)^2)$ of degree at most four.
The two Gaussian Taylor sequences start at
$g_0^+=e^{-s_0^2}$ and $g_0^-=e^{-(s_0+2z)^2}$ and satisfy

$$
n g_n^\pm=-2b_\pm d\,g_{n-1}^\pm-2d^2g_{n-2}^\pm,
\qquad b_+=s_0,\quad b_-=s_0+2z,
$$ (eq-doppler-recurrence)

with coefficients below index zero interpreted as zero. At $z<1/8$, evolve
$D_n=g_n^+-g_n^-$ and $H_n=g_n^++g_n^-$ jointly. Their initial values use
`expm1` for $D_0$; replace the first coefficient in the recurrence by
$-2(z+s_0)d$ and add $2zdH_{n-1}$ to the difference equation and
$2zdD_{n-1}$ to the sum equation. Both retain $-2d^2$ times the preceding
second coefficient. This avoids subtracting nearly equal Gaussian sequences.

For $P(u)=\sum_{j=0}^4p_j u^j$, the default $N=80$ terms give

$$
M_j=\sum_{n=0}^{N-1}\frac{D_n}{n+j+1},\qquad
\sigma_{panel}=\frac{d}{\sqrt\pi}\sum_{j=0}^4p_jM_j.
$$ (eq-doppler-moments)

The Python reference uses an immutable matrix $W_{jn}=1/(n+j+1)$ for the
default 80 terms and scalar compensated sums for other requested counts.
The compiled C kernel uses strict float64 arithmetic without fast-math. It
integrates each source panel by the first of three routes that applies.

Node-shared tails come first. With the default 80 terms, where the reflected
Gaussian underflows over the whole window ($2z+s_{\min}>27.3$, with $s_{\min}$ the
lower end of the window in $s$), a panel at least $10^{-3}$ thermal widths wide is
integrated in one piece from the upper tails of its two nodes,

$$
U_0(w)=\frac{\sqrt\pi}2\operatorname{erfc}w,\quad U_1(w)=\frac{e^{-w^2}}2,\quad
U_k(w)=\frac{k-1}2U_{k-2}(w)+\frac{w^{k-1}e^{-w^2}}2,\quad k\le4,
$$ (eq-doppler-node-tails)

for $w=|s|\ge0$, with $\int_a^bt^ke^{-t^2}dt$ formed from $U_k(|a|)$ and $U_k(|b|)$ by
reflection when a node is negative. Every term of the recurrence is positive, so each
$U_k$ holds to a few ulps, and a node shared by two panels is computed once. The
contraction with the panel polynomial is charged $64\epsilon$ of the coefficient
scale and $16\epsilon$ of each term, plus the float64 position of the two nodes times
the slope of the integrand there. Narrower panels keep the series.

Next, for the default term limit, a complete panel of thermal width $d$ with
$1\le d\le52$ is tried whole when $z\ge0.125$. Define the closed Gaussian moments

$$
G_j(a,d)=\int_0^1u^j e^{-(a+du)^2}du.
$$ (eq-doppler-closed-definition)

With $g_a=e^{-a^2}$ and $g_b=e^{-(a+d)^2}$, integration by parts gives

$$
\begin{aligned}
G_0&=\frac{\sqrt\pi}{2d}[\operatorname{erf}(a+d)-\operatorname{erf}(a)],\\
G_1&=\frac{g_a-g_b}{2d^2}-\frac{a}{d}G_0,\\
G_j&=\frac{j-1}{2d^2}G_{j-2}-\frac{a}{d}G_{j-1}-\frac{g_b}{2d^2},\quad j\ge2.
\end{aligned}
$$ (eq-doppler-closed-recurrence)

Same-sign tail differences use `erfc`; crossing intervals use `erf`.
The required moments are $G_j(s_0,d)-G_j(s_0+2z,d)$. Absolute roundoff
provisions propagate through each recurrence operation and the compensated
polynomial contraction. The closed result is accepted only if this provision
is at most $3\times10^{-13}$ times the absolute contracted integral. Otherwise
the panel is subdivided and evaluated with the local series above. Non-default
term limits retain the series path. A Gaussian starting beyond 40 is represented
by zero with a `DBL_MIN` absolute moment provision, which exceeds its neglected
value; that provision is included in the contraction.

The closed path uses the sum of the maxima of the two Gaussians as its
$\mathcal N$ for the geometry provision below. If the total native estimate
exceeds the point budget, the point is retried using local panels; acceptance
still requires the same budget. Resource preflight reserves the possible local
fallback subdivisions. `analytic_subpanels` records the panels actually
integrated, so native and Python counts can differ.

For the series path, the C kernel contracts the polynomial into the coefficient
weights before accumulating the panel integral.

For the default maximum of 80 terms, the compiled recurrence may stop early.
Suppose the absolute coefficients obey
$|c_k|\le A|c_{k-1}|/k+B|c_{k-2}|/k$. Summing this inequality beyond coefficient
$n$, for $n+1>A+B$, bounds the omitted coefficient norm by

$$
T_n\le\frac{(A+B)|c_n|+B|c_{n-1}|}{n+1-A-B}.
$$ (eq-doppler-coefficient-tail)

For each Gaussian sequence, $A=2|b_\pm|d$ and $B=2d^2$; add their bounds.
For the coupled low-$z$ recurrence, use $|D_n|+|H_n|$ and
$A=2(|z+s_0|+z)d$. The omitted moment is at most $T_n/(n+2)$.
The diagnostic pads the coefficient bound by $1+128\epsilon$ and permits
stopping after at least three coefficients when the moments are contracted with
a panel's polynomial, or nine when the moments themselves are returned, only
when that moment bound is
at most $4\epsilon$ times the accumulated difference norm. Other maximum
term counts retain the requested number of coefficients.

Let $\mathcal N$ be the accumulated absolute difference norm, including the
omitted coefficient bound. For an early stop, $R$ is the omitted moment bound;
for a full series, $R=4\sum_{n=N-4}^{N-1}|D_n|$. The moment diagnostic uses
$R+256\epsilon\mathcal N$, with another $83\epsilon\mathcal N$ for default
reciprocal-weight reductions. The panel diagnostic multiplies it by
$d\sum_j|p_j|/\sqrt\pi$; accumulated panel totals add
$8\epsilon\sum|\sigma_{panel}|$. The floating-point implementation and
full-series stopping diagnostics are not interval-arithmetic certificates.
Very narrow source panels use their normalised local coordinate to preserve
the input width. Identically zero source panels skip moment evaluation.

### Moments of dense source blocks

Dense, nonnegative linear-in-energy sources can reuse moments of contiguous
source panels at one thermal scale $h$. Each block has centre $c$ and half-width
$d$ in $y=\sqrt E$, with $d/h\le1/2$. For $t=(y-c)/d$, prepare

$$
\mu_j=\int_{c-d}^{c+d} y^2\sigma_0(y^2)t^j\,dy,
\qquad j=0,\ldots,16.
$$ (eq-doppler-source-block-moments)

On a linear source panel, the integrand is a polynomial of degree at most
$j+4$. An eleven-point Gauss-Legendre rule therefore evaluates these moments
exactly in exact arithmetic, without replacing or compressing the source.
Panel widths use rationalised square-root differences; interpolation uses the
normalised panel coordinate. Positive source mass gives $|\mu_j|\le\mu_0$.
For $s_\pm=(c\mp\sqrt E)/h$ and $\delta=d/h$, expand each Gaussian as

$$
e^{-(s+\delta t)^2}=e^{-s^2}\sum_{j=0}^{16}a_jt^j+\text{remainder},
\quad a_0=1,\quad
a_j=\frac{-2s\delta a_{j-1}-2\delta^2a_{j-2}}j,
$$ (eq-doppler-block-expansion)

where $a_{-1}=0$. Contract the coefficients with $\mu_j$ and divide the
Gaussian difference by $\sqrt\pi hE$. With $A=2|s|\delta$ and $B=2\delta^2$,
the coefficient-tail bound in {eq}`eq-doppler-coefficient-tail` bounds the
omitted integral by $e^{-s^2}\mu_0T_{16}/(\sqrt\pi hE)$; it has no additional
moment denominator because the source weight is arbitrary inside a block.

Moment preparation uses a float64 diagnostic

$$
\eta_\mu=\mu_0[1024+8n]\epsilon(1+|c|/d),
$$ (eq-doppler-block-roundoff)

where $n$ is the source-panel count in the block. It covers the tested coordinate,
quadrature, polynomial-power and summation sensitivity. With
$N_a=\sum_{j=0}^{16}|a_j|$, each Gaussian charges
$e^{-s^2}[(\mu_0+\eta_\mu)T_{16}+\eta_\mu N_a+
512\epsilon\mu_0N_a]/(\sqrt\pi hE)$ to the kernel estimate. This float provision
is empirical, not directed interval arithmetic. When the reflected
Gaussian has $s_--\delta>8$, it may be omitted with the bound
$(\mu_0+\eta_\mu)e^{-(s_--\delta)^2}(1+64\epsilon)/(\sqrt\pi hE)$.

Whole blocks intersecting the six-width thermal window cover that window and
may also include part of its tails. The support-tail envelope still
bounds what is omitted and is never reduced to claim this overlap. Sparse gaps
use the analytic panel evaluator. Poor conditioning, excessive error,
negative results, larger required radii or exhausted point resources return to
the point evaluator. Low scaled energies $\sqrt E/h<1$ use that
evaluator to retain its cancellation treatment. Signed sources use it throughout.

Preparation is a performance choice: the native path requires the default
80-term setting, radius allowance at least six, at least 64 MiB of work and
a sufficiently dense source/domain. Small direct requests do not initiate
preparation. The prepared curve retains at most one thermal-scale cache;
its native numeric storage is capped at one sixteenth of `max_work_bytes`.
Changing temperature/work allowance replaces the cache, while pickling and
deep copying discard it. A fresh verification reevaluates the kernel and its
diagnostics; it may reuse these immutable source moments.

### Geometry sensitivity

Rationalised source widths avoid subtracting neighbouring square roots, but
partially clipped narrow panels amplify location error by the reciprocal source
width. Let $d_s$ be the source width in the thermal coordinate, $s_l$ its left
location, and $b_l,b_r$ the clipping limits. A limit is treated as touching a
source edge when it crosses that edge or lies within
$32\epsilon(|s_l|+|b|+d_s)$ of it. For touching narrow panels, set

$$
\delta_s=32\epsilon(|s_l|+B+d_s),\qquad
\beta=64\epsilon(1+|s_0|+d)^2+\frac{\delta_s}{d},
$$ (eq-doppler-geometry-location)

where $B$ sums the absolute values of touching clipping limits. Otherwise
$\delta_s=0$ and the last term in $\beta$ is absent. For a linear panel,
$\Delta v=v_1-v_0$, the narrow-panel height provision is
$S_\sigma=64\epsilon(|v_0|+|\Delta v|)+|\Delta v|\delta_s/d_s$.
For a wider linear panel add
$64\epsilon|\Delta v|[|E-E_l|+|hs_0|(2\sqrt E+|hs_0|)]/(E_r-E_l)$
instead of the clipping term. A constant panel uses $64\epsilon|v_0|$;
the inverse-velocity form uses only the relative provision. The additional
panel estimate is

$$
\eta_{geometry}=\frac d{\sqrt\pi}\mathcal N
\left[\beta\sum_j|p_j|+
S_\sigma\left(\left|1+\frac{s_0}{z}\right|+\frac d z\right)^2\right].
$$ (eq-doppler-geometry-estimate)

This float64 sensitivity provision is tested against high-precision Gaussian
integrals; it remains a diagnostic, not a directed-rounding certificate.
It is charged to the kernel allocation, which is never enlarged.


### Support and tails

Below the first energy $E_0$ of the table the source is one of four declared
continuations: zero, the first value $\sigma_0(E_0)$, the $1/v$ law
$\sigma_0(E_0)\sqrt{E_0/E}$, or the two-point law through the first two points
$(E_0,s_0)$ and $(E_1,s_1)$,

$$
\sigma_0(E)=c_0+\frac{c_1}{\sqrt E},\qquad
c_1=\frac{s_0-s_1}{E_0^{-1/2}-E_1^{-1/2}},\qquad c_0=s_0-\frac{c_1}{\sqrt{E_0}} .
$$ (eq-doppler-two-point)

The two-point law becomes the constant $s_0$ when $c_1\le0$ or $s_0\le0$, and the
$1/v$ law when $c_0<0$, so it never goes negative or grows faster than $1/v$ as
$E\to0$. It is integrated as a constant panel plus a $1/v$ panel on $[0,E_0]$. Above
the last energy the source is zero or the last value.

Use the input envelope $|\sigma_0(y^2)|\le M+K/y$, with $K$ the coefficient of the
lower continuation ($\sigma_0(E_0)\sqrt{E_0}$ for $1/v$, $c_1$ for the two-point law,
0 otherwise). With $I_q(R)=\int_R^\infty s^q e^{-s^2}ds$,
$I_0=\sqrt\pi\operatorname{erfc}(R)/2$, $I_1=e^{-R^2}/2$, and
$I_2=Re^{-R^2}/2+I_0/2$, the tail diagnostic is

$$
\eta_{tail}=\frac{2}{\sqrt\pi}\left[
M\left(I_0+\frac{2I_1}{z}+\frac{I_2}{z^2}\right)
+\frac{K}{hz}\left(I_0+\frac{I_1}{z}\right)\right].
$$ (eq-doppler-tail)

It is rounded conservatively in float64. Start at six thermal widths, or the
configured maximum if smaller. An absolute tail bound below its allocation of
`atol` passes immediately. Otherwise evaluate the convolution and require the
tail to fit its allocation of $\mathrm{atol}+\mathrm{rtol}\max(|\sigma|-\eta_{tail},0)$;
increase the radius up to the configured maximum (26 by default) if it fails.
No output-energy by input-panel matrix is formed: sorted prepared edges select
relevant panels, and output evaluation proceeds in blocks.

### Local polynomials

A table asks for far more values than the heated curve has structure. The operator
{eq}`eq-doppler-operator` smooths on the scale $h$ in $x=\sqrt E$ whatever the source is, so
$x\,\sigma_{T_1}$ (constant for a $1/v$ cross-section) is a smooth function on an interval of a
few $h$, and a polynomial through a few kernel values gives the rest.

The $x$ axis is cut into cells of width $4h$, at multiples of that width. Before a refinement step
and before the reserved check, the energies about to be asked for are counted by cell. A cell with
at least 34 of them gets a panel: the kernel is evaluated at the 12 Chebyshev points of the cell,
$x_j$, and at five held-out positions $\hat x_m$, and

$$
\tilde\sigma(x)=\frac1x\sum_{j=1}^{12}\ell_j(x)\,x_j\sigma_{T_1}(x_j^2),
$$ (eq-doppler-panel)

with $\ell_j$ the Lagrange basis of the points. With
$B=a\,[\mathrm{atol}+\mathrm{rtol}\min|\sigma_{T_1}|]$ the table allocation at the smallest of the 17
values (at $\sigma=0$, $B=a\,\mathrm{atol}$, when they change sign: the curve crosses zero between them), $\delta=\max_m|\tilde\sigma(\hat x_m)-\sigma_{T_1}(\hat x_m^2)|$, and $\eta$ the kernel's own
error estimate, the panel is accepted if

$$
4\delta+\max_m\frac1{\hat x_m}\sum_j|\ell_j(\hat x_m)|\,x_j\eta_j\;\le\;0.05\,B+\min\eta .
$$ (eq-doppler-panel-acceptance)

Otherwise it is halved, up to seven times, and what is still refused then is left to the kernel.
An accepted panel declares the uncertainty

$$
\tilde\eta(x)=\max(4\delta,\,0.05\,B)+\frac1x\sum_j|\ell_j(x)|\,x_j\eta_j ,
$$ (eq-doppler-panel-error)

which takes the place of $\eta$ in {eq}`eq-doppler-budget`. Every panel is charged its whole share
of the allocation, however small its measured difference. A negative value of a panel whose 12
points are all zero or positive is replaced by that of the kernel, and the broadening fails if the
two differ by more than {eq}`eq-doppler-panel-error` allows. Such values appear below a threshold
and above a step to zero, where the curve falls by many decades within a cell and the error of the
polynomial, far below $\mathrm{atol}$, is larger than the curve. The starting nodes, the two ends
of every region, and every energy in a cell without a panel come from the kernel. With several
reactions on one mesh, a panel must be accepted for all of them.

### Tables and sums

Heated tables start from a coarse lethargy mesh and thermal flanks of every
source peak, valley, plateau transition and region boundary. Source extrema are
detected in bounded chunks with both neighbouring slopes, so an artificial
chunk edge cannot hide a feature. Cold knots are retained for an identity
temperature increment; a heated table does not inherit their full density.

Refinement predicts chord error from second differences of the node values.
For interval width $\Delta E$ and the larger neighbouring curvature estimate
$\kappa$, the prediction is

$$
e_{pred}=\frac{\Delta E^2}{8}\kappa.
$$ (eq-doppler-chord-prediction)

Below 0.4999 eV the table allocation is five times tighter, as in BROADR: the predicted
error of an interval whose left node lies below that energy is multiplied by $f_T=5$
before it is compared with the allocation, and so is the chord error at its reserved
fractions in {eq}`eq-doppler-budget`. The factor applies to the interpolation error
only, not to the kernel's own uncertainty $\eta$, which the tightened rule does not
concern. Intervals whose predicted error exceeds their table allocation receive
$\lceil1.1\sqrt{e_{pred}/b}\rceil$ equal subdivisions, capped at 64 per
iteration, where $b$ is the available table budget. This is an insertion
heuristic; it does not certify an interval. A separate family of four reserved
fractions must pass before acceptance, with the values and uncertainties of the
local polynomials where a cell has a panel and of the kernel elsewhere. A failing
reserved check inserts its worst probe and repeats refinement.

Accepted intervals retain numeric endpoint pairs in a bounded certificate
cache using one eighth of `max_work_bytes`, at 16 bytes per pair. A certificate
is reused only while both endpoints remain neighbours; insertion invalidates
the old chord. Off-grid values are not retained. Before returning, node
uncertainties must also fit the table allocation and published arrays must
match the checked nodes exactly. These checks reuse construction evidence;
they are not a second independent source evaluation. The cache is discarded
before returning. Subsequent `verify_table()` and attachment checks compute
fresh source values at all nodes and reserved fractions, with the same $f_T$ in
{eq}`eq-doppler-budget`, detecting mutable or reread output changes.

For candidate table value $c$, reference $r$ and
reference uncertainty estimate $\eta$, acceptance uses

$$
\frac{f_T\,|c-r|+\eta}{a\,[\mathrm{atol}+\mathrm{rtol}\max(|r|-\eta,0)]}\le1,
$$ (eq-doppler-budget)

where $a$ is the allocation of the check and $f_T$ is 5 for a table interval whose left
node lies below 0.4999 eV, when the table is built and when it is verified later, and 1
otherwise and for pointwise checks. Default
allocations are kernel 0.15, tails 0.10, tabulation 0.45 and serialisation 0.20,
leaving 0.10 unallocated. The table allocation includes evaluator uncertainty.
Suites heat exclusive leaves on a common mesh and derive all declared aggregates
from their graph. Each sum has its own acceptance scale; cancellation cannot
enlarge its relative allowance. The source sum balance is checked beforehand on source knots, midpoints and
left limits. Region-wise vector interpolation preserves right-owned boundaries;
aggregate addition retains compensated `math.fsum` scaling.

## Conventions and choices

- Internal arrays use eV and b, temperatures K; the mass ratio is target/neutron.
- Source support is explicit: zero, constant, $1/v$ or the two-point law
  {eq}`eq-doppler-two-point` below the table; zero or constant above it. Changing
  continuation changes the mathematical input.
- Contiguous input regions preserve jumps. A boundary belongs to the right;
  a preceding region stores its left limit independently.
- `zero_below` applies a declared output convention at a threshold and records
  the removed contribution. Published exact zeros have zero kernel
  and tail uncertainty; maximum uncertainties of the discarded convolution are
  retained separately in the point report. This convention is additional to
  ordinary convolution.
- Source signs are rejected by default; explicit signed processing never clips.
- Output windows restrict tabulation, while integration uses the full source
  support. Structural nodes are retained and the mesh is not thinned.
- Free-gas broadening composes: from $T_0$ to $T$ it is the same convolution with the
  temperature difference $T - T_0$. A processing run starts at 0 K and refuses an
  evaluation whose tables are stated at $T_0 > 0$. {doc}`dosimetry-tables` broadens the
  tables of such an evaluation one by one.
- A suite source temperature follows a validated style or declaration. PoPs
  masses and explicit masses must agree. Metadata never establish an unknown
  heating history as convolution-compatible merely by copying a style.
- **The kernel is the same integral as BROADR's and FUDGE's, with its error
  accounted.** NJOY BROADR integrates each linear panel with the SIGMA1 analytic
  moments of order 0 to 4 (Cullen and Weisbin), computing the Gaussian tails once per
  node for the two panels that share it and switching to a series where the
  differences lose precision; FUDGE uses closed moments with a centred expansion for
  narrow panels. kika uses closed moments where its error diagnostic accepts them,
  the node-shared tails of BROADR's arrangement wherever the image term
  $e^{-(y+x)^2/h^2}$ underflows to zero over the whole window (far enough above
  $E=0$), and a local series otherwise, and charges each error term to an
  explicit share of the budget ({eq}`eq-doppler-budget`). It computes the same
  operator {eq}`eq-doppler-operator`: no gain in accuracy of the kernel over BROADR's
  is claimed, only that its error is stated.
- **Five times tighter below 0.4999 eV.** BROADR divides `errthn` by five below
  0.4999 eV, judged by the upper node of each interval (`broadr.f90` l. 1408-1411).
  kika's table judges by the lower node, which is stricter on the interval that
  straddles 0.4999 eV; the reconstruction and the thinning of the processing
  chain apply the same rule ({doc}`resonance-reconstruction`). A chord of a convex
  $1/v$ cross-section lies above the curve, so the full tolerance there biases thermal
  reaction rates upward by up to that tolerance; the factor is kept off the kernel
  uncertainty $\eta$ because the rule is about interpolation.
- **Inside the processing chain the table takes a twentieth of the stated tolerance.**
  A heated table written by {doc}`processing-chain` is the 0 K reconstruction,
  broadened, then thinned, and the three errors add. Of the tolerance the chain states
  ($10^{-3}$ by default, BROADR's `errthn`), half is left to the 0 K source, one
  twentieth goes to this table (`rtol` $=5\cdot10^{-5}$) and nine twentieths to the
  thinning, so the delivered table stays within the stated tolerance. The absolute part
  of the tolerance is $10^{-12}$ b, in the table and in the thinning: a floor near the
  size of a small reaction (a threshold reaction of a few millibarns, a partial
  inelastic level) would let that reaction miss its relative tolerance unseen, and
  $10^{-12}$ b is far below any value a transport code uses. The table's is divided by the
  number of reactions broadened, so it also holds for a sum, where the errors of the partials
  add up. The share of this
  table costs only time, since the thinning decides the points that are written; a
  larger share would leave the thinning less room and write more points. NJOY's BROADR
  spends `errthn` once, in the midpoint test that thins while it broadens (next bullet),
  on top of RECONR's `err`.
- **The mesh is not thinned here.** BROADR thins the heated table to `errthn` (and
  `thnmax`), and FUDGE to half its accuracy, by removing nodes that the chord of
  their neighbours reproduces. BROADR tests one point, the midpoint of each
  interval, and by default accepts it up to `errmax` $= 10$ `errthn` unless its
  integral criterion (`errint` $=$ `errthn`$/20000$) rejects it (`broadr.f90`
  l. 208-209, 1408-1431). On Fe-56 of ENDF/B-VIII.1 at 293.6 K (MT 2 and 102, up to
  850 keV), sampling the BROADR table at 100 000 random energies against kika's
  pointwise kernel gives a maximum relative error of 1.0 % at the default
  `errthn` $=10^{-3}$, with 8.3 % of the MT 102 points above $10^{-3}$, and 0.11 %
  with `errmax` $=$ `errthn` and the integral criterion off. kika's table, built
  at `rtol` $=10^{-3}$ and checked at interior points, gives $5\cdot10^{-4}$
  there, with no point above $10^{-3}$ (NJOY 2016.78, measured 2026-10-18). Thinning is
  a separate step of {doc}`processing-chain`, with its own share of the tolerance (the
  previous bullet), every removed node is checked against the table it leaves, and
  the table delivered is compared with the broadened one at every node of the latter
  after the thinning ({doc}`processing-chain`).
- **The output window is the one asked for.** BROADR heats up to the smaller of a
  positive `thnmax` and the top of the resolved range, and up to $|$`thnmax`$|$ for a
  negative one (`broadr.f90` of NJOY 2016.78, l. 122-124, 357, 430, 564): on
  ENDF/B-VIII.1 Zr-90 a run with a higher positive limit heated only up to 200 keV,
  and H-1 up to 6.5 MeV, leaving the rest at the cold values (measured 2026-10-11). kika has no automatic cut-off;
  the window is an argument, and every node inside it is heated and checked.
- **The processing chain broadens the whole domain.** The MF 3 of an evaluation is a
  0 K cross-section over its whole range (TEMP $=0$ in MF 1), so a table that keeps its
  0 K values above some energy states a temperature it does not have there. BROADR's
  default stops at the top of the resolved resonance range (never above 6.5 MeV) and
  keeps the 0 K values above it; the resonances of the light and intermediate nuclides
  of the fast range, and the kink where a threshold reaction starts, are then not
  broadened. FUDGE heats the whole domain. kika's processing chain broadens every
  reaction from the first energy of the evaluation to its last ({doc}`processing-chain`),
  at the price of more points and more time. A ceiling in eV (`thnmax`) is accepted, to
  measure what a ceiling costs; above it the table is the 0 K one, and the stage report
  names the reactions that keep 0 K values there.
- **The source below its first energy is part of the input.** The integral
  {eq}`eq-doppler-operator` reaches below the first energy of the cold table, so
  kika asks for the continuation (zero, constant, $1/v$ or two-point) and integrates
  it. The processing chain uses the two-point law {eq}`eq-doppler-two-point` for every
  reaction: at the lowest energies the elastic cross-section is nearly constant
  (potential scattering) and capture and fission go as $1/v$, and the law through the
  first two points follows whichever the table shows; a single $1/v$ continuation
  bends the elastic upward below the table, a constant one flattens capture. In
  FUDGE, `lowerlimit='oneOverV'` shapes only the output below the first energy and
  does not add that contribution to the integral; to reproduce FUDGE, kika is run
  with `zero` support. Comparisons of the two codes that use $1/v$ in kika and
  `oneOverV` in FUDGE therefore differ by that term, and not by an error of
  either: 1.8 % in U-235 and 0.24 % in Fe-56 at the lowest energies, and FUDGE
  meets its tolerance against kika run with `zero` (measured 2026-10-18). BROADR
  continues the table as $1/v$ below its first point and as a constant above its
  last, and cuts the integral at four Doppler widths (`broadr.f90` l. 1536,
  1583-1590, 1619-1624). It puts a threshold reaction on the grid of the total with
  zeros below the threshold, and writes zero at an output point unless that point
  lies above the laboratory threshold and the previous one at or above it
  (l. 544-555, 1440-1446), so its first node above a threshold is zero unless the
  threshold itself is a node. Negative values are integrated with
  their sign, and any broadened value below $10^{-15}$ b, negative ones included,
  is set to zero (l. 1537, 1664-1667).

- **The kernel is evaluated where the curve needs it, and the table is read from
  polynomials.** A lin-lin table built to $5\cdot10^{-5}$ needs a node wherever the chord
  fails, and four checks per interval; a polynomial of degree 11 needs a few points per
  thermal width for the same curve. The tolerance and the placement of the nodes follow the
  same rules as with the kernel alone, and the number of nodes differs by a few. The
  kernel is evaluated less often the more nodes a thermal width holds. The four checks
  of an interval are not independent evaluations of the kernel where a cell has a
  panel: what compares the panel with the kernel is its five held-out positions, and
  `verify_table()` is the check that evaluates the kernel afresh. BROADR, FUDGE and FRENDY evaluate their
  kernel at every node and every test point of the lin-lin table they build.

## Limits and failure modes

The processor refuses cooling, unrepresentable thermal scales, inconsistent
temperatures/masses, unsupported interpolation/units, incomplete or overlapping
reaction coverage, source sum imbalance and exhausted accuracy/resources.
The target must be one free nuclide with a mass: natural elements and mixtures are
refused (`unsupported-target`), and so are bound targets, whose thermal motion is not a
free gas (`bound-target`). A free neutron (the n + n evaluation, mass ratio 1) is a free
target and is broadened like any other.
Non-neutron/non-laboratory projectiles, finite-dilution
unresolved-resonance processing and physical-input error claims with no source
envelope are unsupported. Unresolved resonances require a complete explicitly
declared infinite-dilution mean; it is not added a second time.

Mutable output/source conflicts fail before attachment. Histories with unknown
temperature model or prior threshold truncation cannot be reheated without a
valid model. Estimated scratch limits exclude retained arrays and total process
resident memory. Empirical probes do not prove a whole-domain bound. Secondary
distributions/covariances remain at their original treatment.

## Validation

`kika/processing/doppler/tests/test_core.py::test_constant_gaussian_pair_and_limits`
checks the analytic constant-source expression,
$\sigma_0[(1+1/(2z^2))\operatorname{erf}(z)+e^{-z^2}/(\sqrt\pi z)]$.
The same file tests inverse-velocity behaviour, identity, narrow increments,
sign/linearity and block invariance. The two-point continuation
{eq}`eq-doppler-two-point` is checked to broaden as the sum of its constant and $1/v$
parts, in both backends
(`::test_two_point_continuation_is_constant_plus_inverse_velocity`), and to fall back
to a constant or to $1/v$ where its coefficients say so (`::test_lower_law_falls_back`). Independent numerical quadrature checks
local moments in
`kika/processing/doppler/tests/test_moments.py::test_weighted_moments_against_independent_quadrature`.
`kika/processing/doppler/tests/test_native.py` checks compiled moments against
independent quadrature, compiled/Python pointwise agreement, narrow-peak tables,
resource failures, unavailable-backend behaviour and accuracy after interval reuse.
`test_geometry.py` exercises high-precision clipping anchors and imposed-zero
uncertainty; `test_hybrid.py` checks conditioned closed moments against
independent quadrature and verifies fallback/resource behaviour.
`test_prepared_samples.py` covers native storage ownership, serialisation,
bounded semantic sample evaluation and fresh verification after construction.
`test_construction_certificates.py` covers exact publication, node uncertainty,
certificate invalidation and extrema across chunk boundaries.
`test_source_moment_blocks.py` checks moment estimates against the panel path,
component closure, signed/low-temperature fallback, capsule ownership, cache
replacement, scaled-energy rejection and unaligned buffers.
A later verification holds a thermal interval to the factor $f_T$ of the construction: a
node moved by $10^{-4}$ relative below 0.4999 eV is refused, and the same move above it
passes (`test_construction_certificates.py::test_fresh_check_holds_thermal_intervals_to_the_construction_rule`).
Table/suite tests cover thresholds, graphs, freshness, temperature history,
rejection and atomic attachment in `test_table_suite.py`, where a free neutron target is
broadened and a natural element refused
(`::test_a_free_neutron_target_broadens_and_a_natural_element_does_not`).

`kika/processing/doppler/tests/test_component_runs.py` compares grouped
component diagnostics with the ordered contributions of individual panels,
including signed data, repeated and interleaved labels, Unicode labels and
subclass dictionary semantics. It also checks shared region-label ownership.
The native block controller is checked against the scalar controller, including
identical accepted values/errors/tails/components and the same rejected point
and budget, in `kika/processing/doppler/tests/test_blocks.py`. Additional checks
cover strided/reversed/unaligned queries, constrained scratch, failed buffer
exports, late failures without partial results, and ordered prepared edges.

`test_panels.py` checks the local polynomials on a source with lines from far below to far above
the thermal width: the declared uncertainty {eq}`eq-doppler-panel-error` covers the difference
from the kernel at 30 000 random energies, a discontinuous function gets no panel over its jump, and
a table built from panels passes `verify_table()`, which evaluates the kernel afresh. The table of
a source that is zero below an edge has no negative value, a negative value beyond the declared
uncertainty is refused, and a source that is negative keeps its panels.
`kika/algebra/tests/test_chebyshev.py` checks the basis.

The sharpest curves broadening can give, lines of zero width broadened, are tried at random places
with strengths over twelve decades: no value read from a panel differs from the curve by more than its
declared uncertainty, and with one held-out position in place of five some exceed the table
allocation.

### Comparison with FUDGE and NJOY

These comparisons are not tests of this repository: FUDGE and NJOY are neither
dependencies of kika nor the truth. FUDGE 6.14.0 and NJOY 2016.78 (Linux build),
on evaluations of ENDF/B-VIII.1.

- **FUDGE, on the same cold input.** Both codes heated the identical cold tables of
  Fe-56, Zr-90, Au-197, U-235, U-238 and Pu-239 (MT 102), with the same support
  convention (`zero` or `constant`), at 1, 293.6, 600 and 1200 K and relative
  tolerances $10^{-3}$, $10^{-4}$ and $10^{-5}$ ($10^{-8}$ b absolute). Over
  8 055 probes, the largest difference is 0.31 of the sum of the two codes'
  declared tolerances (measured 2026-10-12). The two codes compute the same
  heated cross-section.
- **NJOY, on its own cold table.** BROADR was compared with kika's kernel applied
  to NJOY's own RECONR table, so that only the broadening differs. At the probes,
  BROADR's residual is at most 0.93 of its budget, and kika's pointwise kernel
  agrees with an independent numerical quadrature on the same input to
  $1.1\cdot10^{-10}$ of the budget (Fe-56, Zr-90, Au-197, U-235, U-238 at
  293.6 K and above; measured 2026-10-11). Between the nodes of a thinned table the
  error is larger, as stated under *Conventions and choices*. Pu-239 was not
  compared with NJOY: the SAMMY routines of its RECONR take a wrong channel spin for the effective fission channel of
  this evaluation (PNT=-1, IA=IB=0), so the cold table differs before broadening.
- **BROADR's own node values.** Over every BROADR node of Fe-56 below 850 keV (default
  input, $10^{-3}$), 97-99 % agree with the exact kernel to the seven written figures.
  The worst MT 2 nodes are the seven-figure rounding of their energies. The worst MT 102
  nodes, up to $2.6\cdot10^{-3}$ at 121 020.4 eV, are a defect of BROADR. There `bsigma` is started from a panel above
  the node, which it can only move up, and its Taylor series `hnabb` mishandles the sign
  of the negative arguments that start produces. Either alone is harmless (measured
  2026-10-18).
- **Time.** On a thermal window (Fe-56 and Au-197 at 600 K, $10^{-7}$ to 20 eV,
  MT 2 and 102, `rtol` $=10^{-3}$, one core, median of three runs, measured
  2026-10-12) kika takes 0.31 s and 0.30 s, FUDGE 0.15 s and 0.19 s, NJOY 0.13 s:
  on small tables both are about twice as fast. On the whole domain of Fe-56 MT 102
  at 600 K ($10^{-5}$ eV to 150 MeV, identical cold input) kika takes 12 s and
  FUDGE 18 s (median of three alternated runs).

## Diagnostics

Pointwise reports distinguish kernel estimates and tail bounds. Pointwise, table
and suite reports identify the resolved `backend` and core engine version. Table reports
give points, regions, evaluations/iterations and acceptance ratios. In each region
`evaluations` counts the values asked for, `kernel_evaluations` those computed with the kernel,
and `polynomial_panels` the panels. Suite reports
add source hashes, mass/temperature origins, graph, source balance and unresolved
resonance semantics. `global_error_bound=False` always distinguishes these checks
from certification. Fractions of the full accuracy budget and the table-specific
ratio have different denominators and must not be conflated. The point report's
`moment_blocks` distinguishes computed/accepted blocks, legacy fallbacks,
query count and retained native cache bytes; cache preparation may have an
upfront cost. `analytic_subpanels` includes accepted moment blocks as numerical
integration units, so it is not the count of source panels.

## Implementation

Three pieces are adapted from another program, and all three are listed in the
licence page: the exponential `kexp` of `_doppler_native` takes the two-term split of
$\ln 2$ from fdlibm's `e_exp.c`; its `kerfc` adapts the four rational approximations of
erfc in fdlibm's `s_erf.c`; and the thermal factor of
{mod}`kika.processing.tolerances` is adapted from RECONR and BROADR, as
{doc}`resonance-reconstruction` states. One follows an NJOY routine, read in its source,
without its code: the node-shared tails {eq}`eq-doppler-node-tails` take the arrangement of
`funky` and `hunky` in NJOY 2016's BROADR (Cullen and Weisbin's SIGMA1), written anew
with a signed coordinate, reflection for the lower tail and its own switch to the
series.
Every lin-lin read of a source or heated table (the source between its nodes, the
values of a sum's leaves on the common mesh) is {py:func}`kika.algebra.evaluate` with
the end values held, through an evaluator prepared once per table.
The points and the basis of the local polynomials are {py:func}`kika.algebra.chebyshev_points` and
{py:func}`kika.algebra.chebyshev_basis` (the barycentric formula); the cells, the acceptance and the
declared uncertainty are in `kika.processing.doppler._panels`, kika's own.
`kika.processing.doppler.core` prepares immutable curves and dispatches analytic
panel integration to `_doppler_native` or the Python reference. The package build
compiles the C kernel without the NumPy C ABI. Immutable numeric panels own
their source tuples and labels and prepare roots, slopes and panel kinds once.
Each region shares one immutable owner label across its panels. Component
diagnostics accumulate consecutive panel contributions in a native scalar,
preserving the order of floating-point additions. A Python float is
materialised only when the label changes or integration ends. Revisited labels
resume the prior stored contribution; Unicode subclasses retain per-panel
dictionary updates. This avoids allocating an object per source panel.
Their byte count is reported separately from result arrays. Pickling and deep
copying rebuild the process-local native storage from the canonical source.
The native backend executes each bounded block in one call. It selects thermal
radii, locates prepared panels by binary search, evaluates each contribution,
checks the point budget, retries the local series when required, and preserves
the failing point's energy/category without returning a partial block. Python
then applies the publication threshold and accumulates diagnostics in point
order. Integer-radius tail terms are prepared once with the reference special
function and the same operation order; this preserves the scalar tail bounds.
The scratch estimate reserves `512 + 128*n_owners` bytes per block point
(`4096 + 256*n_owners` with the moment cache active) for buffer copies, tuples, scalars and component dictionaries. The effective block
size shrinks to fit the remaining allowance. Each block's rows are released
before the next block is allocated. The owner count follows from
the region/support metadata without building a set over all source panels.
The source fingerprint is cached on the immutable prepared curve and hashes
its contiguous buffers without temporary copies. Contiguous native float64 buffers
include unaligned inputs, read with `memcpy`; strided inputs are copied within
the bounded block. No NumPy C ABI is required. The scalar native controller and
Python reference remain available as controls and fallbacks.
`_blocks` prepares temperature-local source moments and applies the same point
budgets with the point evaluator as fallback. The native moment capsule owns
its source panels and labels. Cache arrays are copied and validated once;
subsequent queries cannot alter them. Preparation and working blocks are bounded
separately from retained source/result arrays.
`table` refines and verifies interpolated forms; `suite` prepares semantic input,
derives sums and attaches an independent Heated copy atomically. Temperature
styles do not automatically heat every other object in a reaction suite.
See {doc}`../../user_guide/doppler-broadening` for a worked API workflow and {doc}`/api_reference/processing-doppler`
for generated contracts.

## References

D. E. Cullen and C. R. Weisbin, *Exact Doppler broadening of tabulated cross
sections*, Nucl. Sci. Eng. 60 (1976) 199-229.

fdlibm, the freely distributable C mathematical library of Sun Microsystems,
<https://www.netlib.org/fdlibm/>.

Bret R. Beck, *Correcting a cross section for a thermal target*, Lawrence
Livermore National Laboratory, FUDGE documentation, Theory (`rrEq`,
`continuousEq`) and Heating a heated cross section (`continuousEq2`).
[Upstream source](https://github.com/LLNL/fudge/blob/master/crossSectionAdjustForHeatedTarget/Doc/crossSectionAdjustForHeatedTarget.tex).

