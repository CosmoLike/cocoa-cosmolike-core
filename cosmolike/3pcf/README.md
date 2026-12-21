# Three-point shear and aperture statistics

# Table of contents

1. [What can be calculated?](#scope)
2. [From matter and galaxy shapes to angular statistics](#physics)
3. [Angular multipoles and the four shear components](#transform)
4. [From galaxy shapes to aperture mass](#aperture)
5. [What the covariance components mean](#covariance)
6. [A joint two- and three-point Fisher calculation](#fisher)
7. [Files and the two C++ adapters](#files)
   1. [What the physical-model file does](#what-the-physical-model-file-does)
   2. [Python and native responsibilities](#python-and-native-responsibilities)
8. [Arrays, units and reuse](#arrays)
9. [Preparation, interpolation and parallel work](#preparation)
   1. [Upstream interpolation comparisons](#upstream-interpolation-comparisons)
   2. [Relation to the ordinary radial kernels](#relation-to-the-ordinary-radial-kernels)
10. [Changing a calculation without restarting Python](#state)
11. [Accuracy and independent checks](#checks)
12. [Accuracy controls](#accuracy-controls)
    1. [Global multipliers](#accuracy-global)
    2. [Individual stages](#accuracy-stages)
    3. [Shared smoothing controls](#shared-smoothing)
13. [Paired baryonic responses](#paired-feedback)
14. [A supplied matter bispectrum](#supplied-bispectrum)
    1. [Matter fraction and expansion history](#matter-fraction-and-expansion-history)
15. [Acknowledgements](#credits)

## What can be calculated? <a name="scope"></a>

Weak gravitational lensing slightly distorts the images of distant
galaxies. Two galaxies can have correlated distortions because light from
both passes through some of the same foreground matter. A two-point
statistic measures that correlation as a function of their separation.
A three-point statistic asks how three distortions correlate as a function
of the triangle formed by the galaxies.

Triangle shape matters: three nearly aligned positions and an
equilateral arrangement sample structure in different ways.

A Gaussian random field is completely specified by its mean and two-point
correlation; for a zero-mean Gaussian field the three-point correlation
vanishes. Gravitational evolution makes the matter field non-Gaussian:
dense structures grow and couple Fourier modes. The three-point function
measures part of that extra structure.

The parameter dependence of the three-point function can differ from that
of the two-point function, which can help separate cosmology from
uncertain galaxy-shape physics. The gain depends on their shared
covariance and on the model assumptions; more array entries alone
do not establish more independent information.

This directory predicts those means and their joint covariance under
stated estimator assumptions. It sits beside `covariances/` and leaves
the existing data-vector C files unchanged.

Its physical inputs are matter power spectra, distances, growth and the
redshift distribution of each source-galaxy sample, together with the
cosmological and intrinsic-shape parameters. An optional CAMB producer in
the companion project calculates the power and background tables. The C
functions read those tables; they do not run a Boltzmann solver.

Table 1 maps the calculation. The next sections define its
physical quantities before introducing their storage and interfaces.

**Table 1.** The implemented calculations with their inputs and results.

| Implemented calculation | Input | Result |
|---|---|---|
| Supplied matter and intrinsic-shape bispectra | Theory B, physical tables, triangle sides and IA coefficients | Matter-table reads and 19 active TATT/velocity-shear components |
| Radial projection and angular multipoles | Physical model and an ordered source-bin triplet | Projected E bispectrum and its Legendre coefficients |
| Natural-component transform | Legendre coefficients and fixed geometry | Four complex shear correlations, using two-dimensional FFTLog |
| Full-filter aperture mean | Projected bispectrum, three filters and fixed Fourier quadrature | Third moment for the unrestricted circular-filter estimator |
| Finite-triangle aperture weights | Two side grids, opening angles and three radii per output | Reusable complex integration weights |
| Aperture contraction | Weights and four complex natural components | One aperture moment per sample and radius triplet |
| Physical joint covariance | Matter model, Sheth–Tormen/Navarro–Frenk–White halo model, noise, rows and quadratures | Separate Gaussian, BB, PT, PB, connected and long-mode terms |
| Filtered pair correlations | Angular power, two Fourier filters and an explicit quadrature | Correlation of two filtered fields at each separation |
| Gaussian cubic-map covariance | Filtered pair functions and centre-separation weights | All fifteen Gaussian six-field contractions |
| Connected response contraction | Observable responses and nonnegative integration weights | A symmetric Gram matrix |

The physical covariance constructs its own halo profiles and responses.
It describes full-filter map estimators that average aperture centres
over a circular or square window.

Catalogue masks, distinct-galaxy exclusions and finite triangle selection
need different estimator calculations, and the halo model carries no
nonlinear intrinsic-alignment connected covariance. The
[physical covariance guide](COVARIANCE.md) explains these limits with
the equations.

The companion des_3pcf project owns builds, survey-file readers, model
preparation and Fisher calculations. It follows the `lsst_y1` separation
of core numerics, project registration and tests, and it keeps the full
two-point vector next to the three-point rows.

Predicted means and analytic covariances define a forecast; reproducing
a published posterior also needs that analysis's data, cuts, priors and
likelihood choices. No survey accuracy or measured speedup follows from
the component tests alone.

Readers interested in the observable can follow Sections 2–6 without
reading the C++ interfaces. To change the implementation, continue
through the ownership and numerical sections, then read the relevant
source header from Table 4 in Section 7 and its function comments.
[NUMERICS.md](NUMERICS.md) gives the table and integration rules.
[COVARIANCE.md](COVARIANCE.md) gives the full physical covariance
construction and its estimator restrictions.

## From matter and galaxy shapes to angular statistics <a name="physics"></a>

### The matter field and its bispectrum

Write the fractional matter-density fluctuation as
$`\delta=(\rho-\bar\rho)/\bar\rho`$. Its power spectrum $`P(k,z)`$
describes pairs of Fourier modes. Its bispectrum $`B_m`$ describes triples:

```math
\left\langle\delta(\boldsymbol k_1,z)
\delta(\boldsymbol k_2,z)\delta(\boldsymbol k_3,z)\right\rangle
=(2\pi)^3\delta_D(\boldsymbol k_1+\boldsymbol k_2+\boldsymbol k_3)
B_m(k_1,k_2,k_3;z).
```

The Dirac delta enforces translation invariance: the three wavevectors
must close into a triangle. Their lengths $`k_1,k_2,k_3`$ therefore obey
the triangle inequalities. A larger $`k`$ means a smaller spatial scale.

The theory provider always supplies the full matter bispectrum through
a [required table](#supplied-bispectrum). The shared
[`bihalofit` theory block](../../theory/bihalofit/README.md) implements
BiHalofit; the C projection library does not contain a second matter fit.

A separate tree-level result supplies the lowest-order gravitational
perturbation-theory reference. Both the fit and the tree-level result are
physical approximations, and increasing a numerical resolution does not
make either of them exact.

The model accepts $`k`$ in $`h/\mathrm{Mpc}`$, distances in
$`\mathrm{Mpc}/h`$, power in $`(\mathrm{Mpc}/h)^3`$ and bispectra in
$`(\mathrm{Mpc}/h)^6`$. Here $`h=H_0/(100\,\mathrm{km\,s^{-1}Mpc^{-1}})`$
specifies the present expansion rate.

Growth $`D(z)`$ describes the linear fluctuation amplitude, normalized
by $`D(0)=1`$. The ordinary core's growth table stores a quantity
proportional to $`D/a`$ instead, where $`a=1/(1+z)`$ is the scale
factor; the project bridge makes that conversion explicitly.

Source arrays are probability densities per unit redshift. The code
normalizes each curve on the grid the caller passes. A normalized source
curve describes where galaxies lie, not how many there are; the source
number density needed for shape noise is a separate survey input.

### Projecting along the line of sight

The model uses spatially flat lensing geometry. The provider must establish
flat geometry before supplying distances, power and bispectra. The project
CAMB producer explicitly requests it. A curved-cosmology distance table
cannot make this projector consistent with curvature: the lensing kernel
still uses the flat-space distance ratio. C reads the supplied background
arrays and does not infer density fractions or curvature from them.

Convergence $`\kappa`$ is the scalar lensing field obtained by weighting
matter fluctuations along the line of sight. Its angular variations also
produce shear. For gravitational lensing, the flat-sky Limber projection is

```math
B_\kappa^{ijk}(\ell_1,\ell_2,\ell_3)
=\int d\chi\,\frac{W_i(\chi)W_j(\chi)W_k(\chi)}{\chi^4}
B_m(\ell_1/\chi,\ell_2/\chi,\ell_3/\chi;z(\chi)).
```

Here $`\chi`$ is comoving radial distance and $`W_i`$ is the lensing
efficiency of source sample $`i`$, with units of inverse distance. A
source sample has a broad redshift distribution, so a single angular
triangle receives contributions from many foreground distances.
$`W_i`$ weights each distance by the amount of sample $`i`$ behind it
and by the lens–source geometry.

The three efficiencies appear because the same foreground fluctuation
lenses all three source samples. The source labels $`i,j,k`$ specify a
tomographic triplet: tomography means dividing the galaxies into samples
by their estimated redshift.

Limber assigns a transverse spatial wave number $`k=\ell/\chi`$ to an
angular multipole $`\ell`$; larger multipoles describe finer angular
structure, and the same angular mode probes smaller physical structures
at a smaller distance. A units check gives
$`d\chi\,W_iW_jW_k\chi^{-4}B_m`$ units
$`L\,L^{-3}L^{-4}L^6=1`$, as required for a correlation of
dimensionless lensing fields.

The implementation keeps the source convention with no $`\ell+1/2`$
substitution. Its internal radial tables store fastnc's rescaled
kernels, not the bare $`W_i`$; the covariance code converts those tables
before using the physical powers of distance.

### Intrinsic shapes and ordered source labels

The observed shape contains both the lensing distortion $`G`$ and an
intrinsic contribution $`I`$. The latter can correlate with the tidal
field where the galaxy formed. Expanding a three-shape product gives
$`GGG`$, three placements of $`GGI`$, three placements of $`GII`$ and
$`III`$. A lensing leg weights foreground matter through $`W_i`$; an
intrinsic leg instead selects the source population at the local
distance. Exchanging these legs changes their radial weights.

TATT means tidal alignment and tidal torquing. It includes a response
linear in the tidal field and responses quadratic in that field, with a
density-weighting term; the density weighting accounts for sampling
shapes at galaxy positions rather than uniformly through space. The
optional velocity-shear contribution is a further intrinsic-shape
response.

The low-level IA calculation returns nineteen components: seven contain
only density and intrinsic E fields; twelve contain one intrinsic B
field. Here E and B label the two shear patterns: E is the pattern a
scalar lensing potential produces, and B is the independent rotated
pattern. The projected mean contracts only the first seven, following
the E-only numerical calculation of Gomes et al. (2026),
[arXiv:2601.09133](https://arxiv.org/abs/2601.09133).

The single-B components remain available for separate diagnostics; their
natural-component transform is not part of this mean. Each amplitude and
redshift law belongs to its own Fourier leg and source label.

The nonlinear-alignment (NLA) baseline keeps a shape response linear in
the tidal field while using the nonlinear matter correlations. Its
linear response amplitude is $`C_1`$. This deterministic part replaces
each lensing efficiency by its lensing-plus-linear-alignment value, and
the residual TATT terms are then added without counting that baseline
again.

The upstream baseline and residual source kernels follow different
normalization and interpolation sequences, and they stay separate here:
combining their continuous formulas does not prove their finite
numerical grids are equivalent.

Two settings choose the IA power and the velocity-shear normalization:

- `power_mode: 0`: use linear $`P(k,0)D^2`$.
- `power_mode: 1`: use the upstream nonlinear $`P(k,0)D^2`$ prescription.
- `power_mode: 2`: use the evolving nonlinear table the caller passes.
- `ct_mode: 0`: define the physical velocity-shear coefficient as
  $`C_t=C_1\,ct`$.
- `ct_mode: 1`: take `ct` itself as that coefficient.

The mean's three-point IA model predicts E-mode correlations, which
suffices for ideal E-mode aperture moments. A finite aperture integral
over measured triangle bins can mix E and B contributions, and leakage
from the omitted single-B bispectra has not been quantified. Those
bispectra exist at the tree order kept here; bispectra with two B legs
first enter at higher order under the deterministic model's
Gaussian-initial-field assumptions.

The companion joint mean obtains two-point TATT E/B spectra from the
ordinary CFASTPT routines, which evaluate the perturbative convolution
integrals for that two-point model. The two statements concern different
orders of correlation and must not be interchanged. Likewise, the
BiHalofit baryon-response option changes a matter bispectrum; it does
not by itself define a two-point feedback spectrum or modify the halo
profiles used in the covariance.

### Separating operators and galaxy placements

A diagnostic can ask either which intrinsic galaxies contribute or which
physical shape response produces their correlation. Two selectors in an
IA dictionary answer these questions before integration:

- `operator_component: 0`: keep the complete calculation (default).
- `operator_component: 1`: keep the nonlinear-alignment baseline.
- `operator_component: 2`: keep density weighting.
- `operator_component: 3`: keep tidal torque.
- `operator_component: 4`: keep velocity shear.
- `intrinsic_legs: -1`: keep every galaxy placement.
- `intrinsic_legs: 0` to `7`: read bits 0, 1 and 2 as intrinsic shapes
  on the corresponding ordered source legs.

The baseline includes gravity until a placement is chosen. Table 2
maps the placements to `intrinsic_legs` values.

**Table 2.** The `intrinsic_legs` value of each galaxy placement.

| Placement | GGG | GGI | GIG | IGG | GII | IIG | IGI | III |
|---|---|---|---|---|---|---|---|---|
| `intrinsic_legs` | 0 | 4 | 2 | 1 | 6 | 3 | 5 | 7 |

For example, `operator_component=3, intrinsic_legs=4` selects tidal torque
with the intrinsic shape on leg 3. These selectors work through both C++
adapters, direct projection, prepared grids, multipoles and aperture
transforms. The leg selector applies to projection; the unprojected IA
method continues to return its nineteen explicitly ordered entries.

The tensor basis coefficient of the density-shaped vertex is
$`2C_{1\delta}-4C_2/3`$, where $`C_2`$ is the tidal-torque amplitude
normalization and $`C_{1\delta}=b_{\rm TA}C_1`$, with $`b_{\rm TA}`$ the
tidal-alignment bias.

A torque-only calculation must therefore keep both the quadratic
coefficient $`2C_2`$ and the density-shaped coefficient $`-4C_2/3`$. A
density-weighting calculation keeps only $`2C_{1\delta}`$. These are the
weights of the TATT expansion of Blazek et al. (2019),
[arXiv:1708.09247](https://arxiv.org/abs/1708.09247), that the two-point
code uses, so the amplitudes mean the same in both calculations.

Every residual keeps its factors of $`C_1`$ on the other intrinsic legs.
This gives a physical operator split without subtracting nearly equal
total predictions.

Prepared component grids require `signed_baseline: 1`. They interpolate
signed components divided by one common positive GGG scale; taking the
logarithm of an individual signed component is undefined and would also
break additive closure.

The code splines the baseline's G and I kernels separately on the same
original kernel grid, and the residual keeps its own source-grid weights.
Each projector owns its weights and coefficients, so a component call
cannot alter a previously constructed total grid.

`TransformPlan.aperture_components` returns `[5,8,nrow]` signed
moments: gravity, linear alignment, density weighting, torque and
velocity shear by the eight placements above. It also returns the
ordinary total and the sum of all terms minus that total.

The intrinsic-alignment component notebook of the des_3pcf project plots
these moments twice. The first plot groups physical operators; the second
groups higher-order TATT placements, excluding both linear alignment and
velocity shear. This follows the distinction drawn in Figures 5 and 6 of
Gomes et al. (2026), [arXiv:2601.09133](https://arxiv.org/abs/2601.09133).

The velocity-shear diagnostic uses the vertex weight
$`c_{2,1}=-4C_t/5`$ of Gomes et al. (2026),
[arXiv:2601.09133](https://arxiv.org/abs/2601.09133). In the
equilateral limit it gives $`B_{\delta\delta E}^{VS}=-3C_t P^2/7`$, the
value of that paper's Eq. 62,
and no single-B velocity-shear term.

Other printed forms of the paper's velocity-shear equations were not
compared with the code. The TATT equilateral identity
$`B_{\delta\delta E}^{res}/P^2=-C_2/3-C_{1\delta}`$ is tested separately
and agrees with the operator calculation.

## Angular multipoles and the four shear components <a name="transform"></a>

The angular bispectrum still depends on the size and shape of a Fourier
triangle. For fixed $`\ell_1,\ell_2`$, the source convention defines
$`\mu`$ by $`\ell_3^2=\ell_1^2+\ell_2^2-2\ell_1\ell_2\mu`$.
Legendre polynomials $`P_L`$ are an orthogonal basis on $`[-1,1]`$.
Expanding in that basis separates the shape dependence:

```math
B^{ijk}(\ell_1,\ell_2,\mu)
\simeq\sum_{L=0}^{L_{\max}}b_L^{ijk}(\ell_1,\ell_2)P_L(\mu),
\qquad
b_L^{ijk}=\frac{2L+1}{2}\int_{-1}^{1}d\mu\,B^{ijk}P_L(\mu).
```

$`L`$ is a basis order for triangle shape, whereas $`\ell_1,\ell_2`$
are Fourier side lengths. Truncating at $`L_{\max}`$ is a numerical
approximation to refine. The minus sign in the definition of $`\mu`$
also fixes the $`(-1)^L`$ factor in the angular coupling. It cannot be
changed independently of that coupling.

Shear has two components, written
$`\gamma=\gamma_1+i\gamma_2`$. Rotating the axes by an angle changes
its phase by twice that angle; this is the meaning of a spin-two field.
Let $`g_a`$ denote the shear at vertex $`a`$ after rotating it into a
chosen triangle direction. A natural component is the average of the
product of the three rotated shears, with none or one of them complex
conjugated, so there are four:

```math
\Gamma_0=\langle g_1g_2g_3\rangle,\qquad
\Gamma_1=\langle g_1^*g_2g_3\rangle,\qquad
\Gamma_2=\langle g_1g_2^*g_3\rangle,\qquad
\Gamma_3=\langle g_1g_2g_3^*\rangle.
```

They keep the orientation information needed to convert a shear
correlation into an aperture statistic. Both the complex phase and the
position of the conjugated leg matter. The same four arrays in another
rotation convention are different inputs to an aperture kernel.

The transform first couples the Legendre coefficients to angular Fourier
modes $`M`$. Two radial Bessel integrals then turn Fourier-side lengths
into angular separations. Finally, the transform sums the modes with
$`e^{iM\phi}`$ to recover the opening angle $`\phi`$ and rotates the
shears into the requested projection.

FFTLog evaluates the Bessel integrals using Fourier transforms on
logarithmic grids and analytic transforms of power laws. Its bias on each
axis is the power-law tilt that FFTLog divides out of the integrand
before the transform.

A transform plan, once constructed, holds geometry, transform factors
and worker storage. Its input $`b_L`$ changes when the physical model
changes.

Source labels and triangle sides must move together. With unequal source
bins, ordered TATT coefficients need not be symmetric under exchanging
the two Fourier sides. `ordered_legs=True` therefore evaluates both
signs of angular mode $`M`$ when the supplied coefficients are
asymmetric. When the two FFTLog tilts are equal and every Legendre plane
of $`b_L`$ is exactly symmetric under leg exchange (the plan tests the
input on every call), the ordered transform computes only the
nonnegative modes and rebuilds each negative mode from a transpose that
restores the two FFT Nyquist lines; the reused values match independent
negative-mode transforms in exact arithmetic, by a different
floating-point sequence. `ordered_legs=False` reproduces the fastnc
main-branch transpose shortcut for source comparisons.

Independent Cartesian Gaussian-moment tests check the general case as
well as the shear rotation toward the triangle centroid. The TATT
centroid phase passes that test; the conjugate phase of the fastnc main
branch stays available only as a comparison convention.

Logarithmic FFT grids have finite bounds and a periodic representation.
Padding (zero cells added at both ends of each axis) and tapering of the
highest Fourier coefficients control parts of the resulting numerical
error, and the plan offers both the tapered coefficient window
and the untapered upstream window as explicit choices for source
comparisons.

A radial-bin average uses the bin lower edges and the logarithmic width
the caller passes. An angular-bin average with positive `dphi` averages
the angular Fourier modes before applying the centroid phase at the bin
centre; it is not the exact bin average of that varying phase. These
choices must stay visible when comparing codes.

## From galaxy shapes to aperture mass <a name="aperture"></a>

Aperture mass averages projected matter fluctuations with a circular
filter whose integral is zero. A constant foreground sheet then gives
zero signal. For the Gaussian compensated filter used here, its Fourier
weight at angular multipole $`\ell`$ and radius $`R`$ is

```math
\widetilde U_R(\ell)=\frac{(\ell R)^2}{2}
\exp\left[-\frac{(\ell R)^2}{2}\right].
```

The observable returned is the E-mode third moment
$`\langle M_{\rm ap}(R_1)M_{\rm ap}(R_2)M_{\rm ap}(R_3)\rangle`$.
E modes have the shear pattern produced by a scalar lensing potential;
B modes describe the independent rotated pattern. The leading scalar
lensing model used here has no B-mode signal, although random shape noise
has both components. These statements do not remove the complex phases
of a three-point shear correlation.

### Full filters and measured triangle coverage

There are two routes to this moment. The full-filter route works directly
with the projected bispectrum:

```math
\langle M_1M_2M_3\rangle
=\int\frac{\ell_1d\ell_1\,\ell_2d\ell_2\,d\varphi}{(2\pi)^3}
B^{ijk}(\ell_1,\ell_2,|\boldsymbol\ell_1+\boldsymbol\ell_2|)
\widetilde U_{R_1}(\ell_1)\widetilde U_{R_2}(\ell_2)
\widetilde U_{R_3}(\ell_3).
```

Here $`M_a`$ is the aperture field of the source sample and radius on leg
$`a`$, and $`\varphi`$ is the angle between its two independent Fourier
vectors.

The third vector closes the triangle. This formula uses the usual vector
sum; its $`\mu`$ in the Legendre convention above is $`-\cos\varphi`$. The
C `aperture_full` route needs no intermediate $`b_L`$ or natural-component
arrays. Its finite Fourier bounds are numerical truncations of the
unrestricted filter integral and must be refined.

The finite-triangle route instead starts from shear correlations
available only in the measured side and opening-angle bins. It
integrates those natural components with four complex kernels. The
implementation uses the centroid convention of the published aperture
kernels: each shear is rotated relative to the direction between its
vertex and the triangle centroid. Components in another projection
change the answer even when every array dimension matches.

For example, a measurement that excludes all triangles with a side below
one arcminute cannot be turned into the unrestricted aperture moment by
increasing the density of its remaining bins. The missing region changes
the estimator. This is why the full-filter analytic covariance and a
finite-triangle mean need an estimator comparison before they are used
together. An aperture radius is a smoothing scale; it is not an angular
cut on each side of a galaxy triangle.

The estimator FAQ of the des_3pcf project README ("How do the included Y3
products relate to the published analysis?") describes the original
side-bin bank, the explicit cuts and the representative-side choices. The
optional `pixel_window` array holds scalar $`W(\ell)`$ values at
consecutive integer multipoles from zero.

Multipoles and aperture means include one window factor per Fourier leg.
Raw projected bispectra and the ordinary $`\xi_\pm`$ remain unsmoothed
building blocks. A physical model and each prepared grid own independent
copies, so a grid remains valid after its model is released.

The C reader interpolates linearly between those integer multipoles and
returns zero above the last sample. A survey measured on a HEALPix map
can fill the array from the HEALPix pixel-window table of its map
resolution. HEALPix is the equal-area pixelization of the sphere used by
survey maps, and its resolution parameter `nside` sets the pixel size.

The third-leg
window $`W_3`$ enters the angular integral; the windows $`W_1`$ and
$`W_2`$ apply after prepared-multipole interpolation, so support cannot
leak across their hard cutoff.

This scalar convention requires comparison with the actual shear
estimator. The analytic covariance does not apply these pixel factors and
stops the process on a pixel-smoothed model; a covariance from elsewhere
needs its own matching estimator definition. Refining the third-leg cutoff
inside the angular integral remains part of a survey-accuracy study.

The two paths share the physical bispectrum and separate at the
observable (Figure 1).

```mermaid
flowchart TD
  A["Matter and intrinsic-shape bispectra"] --> B["Radial projection with source weights"]
  B --> C["Projected angular bispectrum"]
  C --> D["Integrate three circular Fourier filters"]
  D --> E["Full-filter aperture third moment"]
  C --> F["Legendre coefficients b_L"]
  F --> G["Angular coupling, FFTLog and shear rotation"]
  G --> H["Four natural components on side–angle–side bins"]
  H --> I["Integrate only the measured triangles"]
  I --> J["Finite-triangle aperture statistic"]
```

**Figure 1.** The two routes from the physical bispectrum to an aperture
moment: the full-filter integral and the finite-triangle chain.

### The finite side–angle–side integral

The finite grid describes a triangle by two side lengths $`d_2,d_3`$ and
the angle $`\phi`$ between them. SAS means side–angle–side. In units of
$`R_1`$, write $`s=d_2/R_1`$ and $`t=(d_3/R_1)e^{i\phi}`$. For logarithmic
side bins of common width $`\Delta\ln d`$ and linear angle bins of width
$`\Delta\phi`$, the integration measure is

```math
\frac{s^2\lvert t\rvert^2}{2\pi}
(\Delta\ln d)^2\Delta\phi.
```

The powers of the side lengths arise because a radial area element is
$`s\,ds=s^2d\ln s`$. The grids the caller passes contain bin
representatives; this is a finite quadrature, not an exact bin average
of the correlation.
The two side grids can have different numbers of bins but use the same
logarithmic width. Angles must lie strictly between zero and $`\pi`$;
collinear centroid projections are excluded.

For each output radius triplet, the prepared weights include this measure,
the sum with radii two and three exchanged, and the final factor one
quarter. The radius exchange implements the mirrored-orientation
convention of the DES Y6 aperture calculation. If $`W`$ denotes
those complete weights, the C contraction is

```math
\langle M_1M_2M_3\rangle_{\rm grid}
=\mathrm{Re}\sum_{\alpha=0}^3\sum_b W_{\alpha b}\Gamma_{\alpha b}
=\sum_{\alpha,b}
\left[\mathrm{Re}W_{\alpha b}\mathrm{Re}\Gamma_{\alpha b}
-\mathrm{Im}W_{\alpha b}\mathrm{Im}\Gamma_{\alpha b}\right].
```

Here $`b`$ visits measured triangle bins and $`\alpha`$ selects the natural
component. There is no complex conjugation in this multiplication. Do not
apply another factor one quarter after calling the contraction.

The adapter expects components already in this centroid and
component-order convention. In the DES Y6 backend
([desy6-3pcf](https://github.com/rchgomes/desy6-3pcf)), the conversion
from the fastnc output arrays is `-[Gamma0, Gamma1, Gamma3, Gamma2]`.

The C routine does not perform that conversion or infer the convention
from the data. The higher-level `TransformPlan.aperture_from_multipoles`
method performs the conversion before calling that same C contraction;
do not apply it again.

Finite triangle coverage can differ from the unrestricted aperture
integral and can cause E/B leakage. The routine returns the real
combination displayed above, not the full set of eight E/B aperture
combinations. Agreement with the upstream finite weights verifies this
numerical operation; it does not remove those physical distinctions or
establish a matching measured covariance.

A single-B control must preserve oriented triangles and ordered source
legs, vanish for the unrestricted E-aperture response, and then apply
the exact finite weights. Its size should be measured with the full
joint covariance. No nonzero correction for these weights has been
established; parity alone does not certify its absence.

## What the covariance components mean <a name="covariance"></a>

A model mean predicts the average measurement over possible realizations
of the Universe. Its covariance measures the scatter around that mean:

```math
\mathcal C_{IJ}=\left\langle
(\hat d_I-\langle\hat d_I\rangle)
(\hat d_J-\langle\hat d_J\rangle)\right\rangle.
```

A hat marks a measurement. A row label $`I`$ includes the statistic, source
samples and angular bin or filter radii. A diagonal entry is a variance;
an off-diagonal entry records fluctuations shared by two measurements.
The same massive halo can affect several source samples and aperture
radii, and both a two-point and a three-point measurement. This physical
overlap is why their cross covariance is required.

### From products of fields to covariance families

The covariance of two quadratic measurements contains four fields; that
of a quadratic and a cubic measurement contains five; that of two cubic
measurements contains six. A connected correlation, or cumulant, is what
remains after subtracting every product of lower-order correlations.

The four-field expectation therefore contains Gaussian pair products and
a connected four-field correlation, called a trispectrum in Fourier
space. The six-field expectation also contains products of two bispectra
and products of a power spectrum with a trispectrum. This is a
bookkeeping of distinct physical correlations, not six alternative
estimates of the same matrix.

The physical engine returns each of the six families of Table 3
separately. Here $`P`$, $`B`$ and $`T`$ denote power, bispectrum and
connected trispectrum ingredients after their required projections.

**Table 3.** The six covariance families and the blocks each contributes to.

| Family | Physical content | Contributes to |
|---|---|---|
| Gaussian | Pair correlations of the signal and random shape noise | Two-point and three-point variances; the five-field cross block vanishes for zero-mean Gaussian fields |
| $`BB`$ | Products of two connected three-field correlations, after subtracting the product of the two means | Three-point covariance |
| $`PT_{1h}`$ | A pair correlation times the connected four-field correlation produced by one halo | Three-point covariance |
| $`PB`$ | A pair correlation times a connected three-field correlation | Two-/three-point cross covariance |
| Connected one-halo | Four, five or six fields produced by the same halo | Two-point, cross and three-point blocks |
| Long-mode response | A survey-scale density fluctuation changes the abundance of halos contributing to each observable | Two-point, cross and three-point blocks |

The matter model supplies the nonlinear projected power and the
BiHalofit bispectrum. The connected four-, five- and six-field parts use
one halo prescription: Sheth–Tormen abundance and bias, truncated
Navarro–Frenk–White density profiles, and an explicit concentration–mass
relation.

One-halo means that all fields in that connected contribution come from
one halo. It is an approximation to the full connected correlation: a
complete gravitational trispectrum, for instance, also contains
contributions involving several halos.

The long-mode family models the change in halo abundance. It is one
part of super-sample covariance, the modulation of measurements by
fluctuations larger than the observed patch; the abundance term does not
carry the growth, dilation, tidal and intrinsic-shape responses, so
calling it the complete super-sample covariance would overstate the
model.

Two projected bispectra in $`BB`$ keep independent radial integrals; their
source weights cannot be forced to the same redshift merely to reduce the
work.

The covariance models gravitational lensing with Gaussian shape noise.
A TATT model of the mean does not supply the intrinsic-shape four-,
five- and six-field correlations that the covariance is missing. Using
this covariance with a TATT mean is therefore a fixed, lensing-only
covariance approximation, and the code makes that choice explicitly.

The covariance code also returns a `mean`. That vector is
gravitational only, and it exists so the covariance model can be
inspected. It is not the joint TATT prediction; that comes from the
separate mean engine.

Two further restrictions apply. First, the project covariance
requires a fiducial multiplicative shear calibration of zero. The
calibration can still vary in the Fisher mean while that covariance is
held fixed.

Second, the halo model inside the covariance treats all matter as one
pressureless fluid. It does not use the ordinary core's
cold-plus-baryon halo-formation prescription for massive neutrinos.
The project therefore rejects a nonzero neutrino mass unless the
single-fluid effective-growth approximation is chosen explicitly.

[COVARIANCE.md](COVARIANCE.md) states these assumptions and the exact
normalization of each term.

### Survey windows and random shape noise

The supported estimator averages full filtered maps over aperture centres,
or shear pairs over their midpoints. A circle or square weights those
centres. This window is distinct from holes in a galaxy catalogue inside
an aperture, and from the cuts that remove data-vector rows. Changing its
area does not reproduce either kind of selection. The `large_area`
option uses the large-footprint limit for short-mode contractions; the
long-mode contribution still uses the finite survey window.

For disjoint source samples, the white-noise angular power is
$`N^{ii}=\sigma_{e,\mathrm{component}}^2/n_i`$, where $`n_i`$ is the
number of galaxies per steradian and the dispersion
$`\sigma_{e,\mathrm{component}}`$ describes one ellipticity component.
Noise enters the pair correlations once; the code does not insert it
into the physical matter bispectrum or the connected halo cumulants.

An ideal white-noise field has a delta-function correlation, so its
two-point variance needs the actual angular-bin area; a finite list of
bin centres is not enough. One setting chooses the rule:

- `noise_mode: 1`: for large-area, uniformly area-weighted $`\xi_\pm`$
  bins, calculate the pure noise–noise term from the overlap of the
  exact annular edges, and keep numerical quadrature for the signal and
  mixed signal–noise terms.
- `noise_mode: 0`: use the finite-band rule the caller passes.

The annular correction does not extend to custom pair weights or finite
centre windows. Both E and B shape-noise components enter the shear
correlation covariance even when the lensing signal is pure E.

### Pair functions and the one-halo response

The lower-level routines also accept arrays from a physical model built
elsewhere. They expose intermediate operations and tests; they do not
infer an estimator or construct a halo population from the array
dimensions.

A filtered field $`X_a`$ is labeled by its source sample and filter.
Its pair correlation at centre separation $`r`$ is

```math
K_{ab}(r)=\int_0^\infty\frac{\ell\,d\ell}{2\pi}
\widetilde U_a(\ell)\widetilde U_b(\ell)
C_{ab}(\ell)J_0(\ell r).
```

$`C_{ab}`$ is the angular cross-power, including whichever noise model is
intended, and $`J_0`$ is the order-zero Bessel function from the angular
Fourier integral. The caller supplies the sampled filters and a quadrature
weight for $`d\ell`$. The C function inserts $`\ell/(2\pi)`$ once. A
logarithmic integration rule must first convert its weights using
$`d\ell=\ell\,d\ln\ell`$.

For zero-mean Gaussian fields, the mean of a product of three fields is
zero. The covariance of two such products is their six-field moment.
Wick's theorem expresses that moment as fifteen pairings. Six pairings
join every field at one centre to a field at the other centre. Nine
pairings contain one connection between centres and one local pair at
each centre. The local pairs use $`K(0)`$, which the caller passes
separately even if the sampled radial grid does not contain zero.

For three copies of one field, this becomes

```math
C^{\rm G}_{333}=\int d\mu(r)
\left[6K(r)^3+9K(0)^2K(r)\right].
```

The weights $`d\mu`$ encode the averaging of aperture centres. In a
homogeneous large area $`A`$, use $`2\pi r\,dr/A`$; a finite centre
window changes those weights. The routine receives the complete weights
and does not divide by area again. Both pair-correlation inputs must be
symmetric in their field labels; the adapters allow only relative
roundoff differences up to 64 machine epsilons, with no absolute floor.

For compensated apertures in the ideal large-area limit, the complete
separation integral of a single $`K(r)`$ vanishes because
$`\widetilde U(0)=0`$, and the nine local-pair terms then cancel. A
finite centre window generally prevents that cancellation; the physical
`large_area` route and the finite-window route keep this distinction.

An internal galaxy mask or a distinct-object estimator requires its own
contractions. Do not remove the nine local-pair terms merely because
another estimator excludes self-pairs; establish the estimator's noise
rules first.

The connected response component has a different mathematical input. If
$`H_I(\lambda)`$ is observable $`I`$'s response to one halo or one
long-mode source, and $`w_\lambda`$ includes its nonnegative integration
measure and normalization, the returned matrix is

```math
C_{IJ}=\sum_\lambda w_\lambda H_I(\lambda)H_J(\lambda).
```

For a single-halo interpretation, both observables must refer to the same
halo properties at each node. This is a Gram matrix: every variance
$`v^TCv`$ is a sum of squares with nonnegative weights. Individual cross
entries can be negative and the matrix can be singular. Neither case is
repaired by clipping eigenvalues or adding artificial diagonal terms.
The routine does not determine the responses or prove that the sum is
the complete connected covariance.

For the physical one-halo calculation, $`\lambda`$ labels halo mass and
distance, and $`H_I`$ is the observable produced by that halo after
integrating over its angular position. The large-area result is

```math
\mathcal C^{1h}_{IJ}=\frac{1}{A}\int d\chi\,\chi^2
\int dM\,\frac{dn}{dM}(M,z)H_I(M,\chi)H_J(M,\chi).
```

$`A`$ is survey solid angle, and $`dn/dM`$ is the number of halos per
comoving volume per unit mass. The factor $`\chi^2d\chi`$ converts
volume into a count per solid angle. The physical engine calculates
these halo responses itself, including the displaced spin-two profiles
needed for a binned shear pair. This reduces the calculation to shared
profiles and their products under the stated one-halo model; it does not
omit a term from that model in exchange for a lower numerical cost.

## A joint two- and three-point Fisher calculation <a name="fisher"></a>

The companion project forms a vector from the chosen $`\xi_+`$,
$`\xi_-`$ and aperture third-moment rows. It keeps the two-point
measurements themselves; it does not replace them with aperture
variances or compress them implicitly. In block form,

```math
d=\begin{pmatrix}d_2\\d_3\end{pmatrix},\qquad
\mathcal C=\begin{pmatrix}
\mathcal C_{22}&\mathcal C_{23}\\
\mathcal C_{23}^{T}&\mathcal C_{33}
\end{pmatrix}.
```

Each covariance row must refer to exactly the same observable and order
as the corresponding mean entry. The off-diagonal block measures their
common fluctuations. Setting it to zero asserts independence and can
change the apparent improvement from adding three-point measurements.
Selecting a subset removes its rows and columns before inverting the
covariance. A sub-block of the inverse full matrix describes a different,
conditional problem.

Let $`m(p)`$ be the predicted mean and $`p_\alpha`$ a cosmological or
nuisance parameter. Near a fiducial model $`p_*`$, the fixed-covariance
Fisher calculation is

```math
D_{I\alpha}=\left.\frac{\partial m_I}{\partial p_\alpha}\right|_{p_*},
\qquad
F_{\alpha\beta}=D_{I\alpha}
(\mathcal C_*^{-1})_{IJ}D_{J\beta}+\Pi_{\alpha\beta}.
```

Repeated indices sum over the kept measurement rows. $`\Pi`$ is prior
precision: an independent Gaussian prior of width $`\sigma_\alpha`$
adds $`1/\sigma_\alpha^2`$ to its diagonal. A flat interval does not
become that Gaussian term. The approximation holds one fiducial
covariance $`\mathcal C_*`$ fixed while evaluating displaced means;
it does not include parameter derivatives of the covariance.

This division of work matters computationally. The covariance can be an
offline calculation performed once at the fiducial model. The
mean must be evaluated repeatedly for the finite-difference derivatives.

The project compares derivatives at steps $`h`$ and $`h/2`$, where
each parameter's step carries that parameter's units. A step that is
too large mixes curvature into a local derivative. A step that is too small can
amplify interpolation or floating-point errors. More precise covariance
arithmetic cannot repair an unresolved derivative.

If the Fisher matrix is identifiable, $`F^{-1}`$ is the local parameter
covariance. Its diagonal gives marginalized variances: other parameters
are allowed to adjust. A two-parameter figure of merit can be defined as
$`1/\sqrt{\det[(F^{-1})_{ab}]}`$, with the parameter pair stated.
This is different from fixing every nuisance parameter. An unconstrained
direction signals a missing independent constraint or a locally inactive
parameter; it should not be hidden by adding an arbitrary diagonal.

To test an IA or baryon claim, use the same survey rows, covariance,
parameter basis and priors in the compared forecasts. Vary the nuisance
model under test, refine the numerical derivatives, and report
which physical parts of the covariance were held approximate. An increase
in a conditional figure of merit is not a demonstration that the analysis
can distinguish an omitted physical effect. Each survey release requires
its own source curves, noise and measurement definitions.

Optional precision-matrix expansion belongs to the project layer. It
combines an analytic covariance model with a joint sample covariance
from simulations and a justified independent-realization count, or
independent sample groups. It does not create simulated information or
make correlated patches independent. Its statistical assumptions and
finite-sample tests are separate from the C covariance integral.

The project implements fixed-covariance Fisher calculations and
precision-matrix expansion using the full joint covariance. Their
physical interpretation still requires numerical refinement, a matched
estimator and explicit priors. A forecast configuration must identify
its source curves and noise inputs rather than borrow those of another
survey release.

The compression FAQ of the des_3pcf project README ("What does optional
compression change?") explains optional fixed linear statistics and the
normalized Percival finite-simulation likelihood. Conditional $`\xi`$
compression preserves the joint local Gaussian response information while
keeping each aperture third-moment measurement; $`\xi`$-only compression
can lose information from the cross-covariance.

Finite-simulation inference requires a raw sample covariance and stated
Gaussian-mock and independence assumptions. It is a separate statistical
choice from precision-matrix expansion.

## Files and the two C++ adapters <a name="files"></a>

**Table 4.** The source files and the responsibility of each.

| File | Responsibility |
|---|---|
| [physics_3pcf.c](physics_3pcf.c), [header](physics_3pcf.h) | Owned physical tables, the required supplied matter bispectrum, TATT/velocity shear, projection and full-filter aperture mean; also the not-a-knot coefficients and interval search for explicit upstream comparisons, while production uses the shared uniform-grid solver |
| [physics_grid_3pcf.c](physics_grid_3pcf.c), [header](physics_grid_3pcf.h) | Shared source-triplet preparation, uniform triangle/multipole tables and SIMD linear reads; also the baryonic response ratios (Section 13) and the supplied absolute bispectrum (Section 14), each in its own table, which reuse the same uniform preparation and reads |
| [transform_3pcf.c](transform_3pcf.c), [header](transform_3pcf.h) | Two-Bessel 2D-FFTLog transforms, angular coupling and natural-component reconstruction |
| [threepcf.c](threepcf.c), [header](threepcf.h) | Bridge between the ordinary core's global structs and the three-point physics model: reads the installed cosmology, sources and IA amplitudes, adapts units and layout, and assembles the model input; also the finite aperture geometry, contractions and the bin-averaged xi mean |
| [covariance_3pcf.c](covariance_3pcf.c), [header](covariance_3pcf.h) | Filtered pairs, Gaussian map contractions and response matrices; halo preparation and the physical joint covariance, including actual xi-bin spin weights |
| [threepcf_interface.cpp](threepcf_interface.cpp), [header](threepcf_interface.hpp) | Creates the `production` and `notebook` pybind submodules and registers the aperture and covariance contraction functions in both; the notebook entries copy inputs and delegate to the wrapper |
| [threepcf_wrapper.cpp](threepcf_wrapper.cpp), [header](threepcf_wrapper.hpp) | Notebook adapter with owned Armadillo arrays |
| [physics_interface.cpp](physics_interface.cpp), [header](physics_interface.hpp) | Registers the physical model and projection grids in both submodules; production entries borrow contiguous inputs |
| [physics_wrapper.cpp](physics_wrapper.cpp), [header](physics_wrapper.hpp) | Notebook copies into Armadillo for the physical model and grids |
| [transform_interface.cpp](transform_interface.cpp), [header](transform_interface.hpp) | Registers transform plans in both submodules |
| [transform_wrapper.cpp](transform_wrapper.cpp), [header](transform_wrapper.hpp) | Notebook copies into Armadillo for transform plans |
| [covariance_interface.cpp](covariance_interface.cpp), [header](covariance_interface.hpp) | Registers the covariance engines in both submodules |
| [covariance_wrapper.cpp](covariance_wrapper.cpp), [header](covariance_wrapper.hpp) | Notebook copies into Armadillo for the covariance engines |
| [CREDITS.md](CREDITS.md) | Scientific attribution, exact source revisions and license scope, with [LICENSE.fastnc-TreeCorr.txt](LICENSE.fastnc-TreeCorr.txt) holding the ported-code license notices |

Fixed quadrature, xi-bin weights, source-pair shear spectra and `xi_from_power`
compute the data-vector mean. They are registered in `threepcf_interface.cpp`
and remain available when `COSMOLIKE_NO_COVARIANCE` excludes covariance
generation. The xi kernel, `covariance_xi_from_power_3pcf`, lives in
`threepcf.c`; its Armadillo adapter lives in `threepcf_wrapper.cpp`.
Reading a supplied covariance for the joint likelihood is also
independent of compiling a covariance generator.

The project registers these adapters under `production` and `notebook`.
Both call the same C functions. The production path requires C-contiguous
NumPy `float64` arrays and `int32` index arrays with naturally aligned
addresses; it refuses implicit conversion and allocates NumPy-owned
outputs.

The production path serves repeated prediction and covariance work. The
notebook path copies values into Armadillo storage for inspection and
convenience, then calls the same C calculation. These roles follow the
[core interface guide](../README.md#interfaces).

Command-line production calculations use the borrowing interface, which
avoids the notebook adapter's input conversion and temporary Armadillo
arrays; the immutable physical model still copies the inputs it must
keep after a call.

Notebook inspection can return intermediate halo tables, angular spectra
or natural components, which need their own arrays. Request those
diagnostics when they answer a question about the model; the final
vector does not require them. Neither interface changes the underlying
scientific formulas.

The adapters refuse invalid input in two ways, and they use both. Some
argument checks raise `ValueError`, which a `try/except` can catch: an
unknown or invalid accuracy control, a model with no `baseline` table, and
invalid aperture-row or covariance-row options.

Many other argument checks of the four `*_interface.cpp` adapters, and
every check inside the C calculation, print a fatal message and call
`exit(1)`. Examples are a wrong array rank or shape, a nonfinite value, an
unaligned production buffer, an unknown key of an IA dictionary, a
missing or unknown key of a `physical_covariance` input dictionary, and
a malformed `baseline` or feedback dictionary.

> [!WARNING]
> A call that fails an `exit(1)` check ends the Python process or the
> Jupyter kernel without a Python exception, so `try/except` cannot catch
> it. Where this guide says a calculation "stops the process", it means
> this kind of refusal.

Table 5 gives reading paths through the sources for common tasks.

**Table 5.** Reading paths through the sources for common tasks.

| Reading task | Follow these stages |
|---|---|
| One aperture mean from matter | `physics_3pcf.h` model and projection contracts; `physics_grid_3pcf.c` preparation; direct full-filter contraction or the transform/aperture chain |
| Natural-component signs and source order | The angular-coupling, 2D-FFTLog and transform-plan sections of `transform_3pcf.c`; the independent phase tests in the project |
| One physical covariance block | The estimator and family definitions in `COVARIANCE.md`; `covariance_3pcf.h`; the corresponding assembly in its C file |
| A notebook input or returned output | The matching `*_wrapper.cpp` and `*_interface.cpp`; the C header's ownership contract; setting-sequence tests |

### What the physical-model file does <a name="what-the-physical-model-file-does"></a>

`physics_3pcf.c` reads a supplied matter bispectrum and combines it with
intrinsic galaxy shapes before integrating along the line of sight. It
contains neither the BiHalofit matter fit nor a local variance
calculation; it keeps only the optional BiHalofit baryon-response ratio,
which multiplies the supplied table. It uses the shared
natural-cubic solver, piecewise-uniform indexing, allocation and quadrature
from `basics.c`; scalar linear interpolation uses `LERP` from `basics.h`.

Its table structs retain the copied inputs and their boundary conventions.
For example, a power law continues beyond the last power-spectrum sample,
whereas a source kernel must vanish beyond the galaxy sample's support.

The remaining TATT tensors describe three Fourier modes forming a triangle.
The two-point IA routines do not calculate these tensors. Likewise, the
radial kernels represent the same continuum lensing equation as ordinary
CosmoLike, but their finite-grid normalization and endpoint rules differ.
Replacing them by `W_kappa` or `W_source` requires the comparisons of the
[radial reuse review](RADIAL_REUSE.md). Those functions cannot replace
the current kernels unchanged.

The shared Cobaya theory component is `bihalofit`, selected in the YAML
`theory:` block alongside CAMB. `des_3pcf.joint_shear` reads the provider's
`matter_bispectrum`, power, background and growth. It does not start either
theory calculation itself. An alternative theory block may supply the same
bispectrum arrays without depending on BiHalofit. The direct producer is
also available to explicit-table CLI/Fisher studies.

The des_3pcf project extension contains both ordinary shear spectra and
three-point operations. Its likelihood follows the LSST Y1 initialization
and evaluation methods. The native joint-data singleton owns the selected
data, covariance, optional compression, Cholesky factor and normalized
score. Inputs live in `data/`, generated products in ignored `chains/`,
and stored reference comparisons in `tests/`.

### Python and native responsibilities <a name="python-and-native-responsibilities"></a>

There is no separate `cosmolike_3pcf` Python package. Survey readers belong
in the project's `scripts/`; matter-response formulas belong in `theory/`;
shared Fisher and precision-matrix calculations belong in the existing
`cosmolike_notebook_utils/` modules. Numerical preparation uses the same C++
interfaces as the calculation it serves.

`TransformPlan.for_aperture` prepares the Fourier grid, finite-triangle
weights and source-triplet row map once. `aperture_vector` projects the
current physical model in bounded batches and evaluates the requested rows.
No cosmology-dependent projection survives that call. Its optional
`aperture_components` method separates gravity, linear alignment, density
weighting, tidal torque and velocity shear across the eight G/I placements.

It applies the selectors before projection, then reports the sum-minus-total
closure. Signed-baseline interpolation is required so all terms use the same
reference scale; subtracting complete predictions would obscure small terms.
This diagnostic is deliberately separate from a normal likelihood evaluation.

The covariance interface prepares fixed quadrature, shape noise, xi-bin
weights and physical covariance arrays. `shear_power_rows` uses the ordinary
core's existing TATT E/B spectra; `xi_from_power` integrates the supplied
spectra and applies optional shear calibration once per leg. None of these
functions selects CAMB or a matter-bispectrum fitting formula.

Its Python-facing fixed quadrature takes Gauss–Legendre nodes and
weights from GSL's fixed Legendre workspace, prepared once per requested
rule. A logarithmic rule integrates uniformly in $`t=\ln x`$ and
includes the Jacobian $`dx=x\,dt`$ in its returned weights.

## Arrays, units and reuse <a name="arrays"></a>

Every angle and aperture radius is in radians. Angular spectra use the
normalization in the displayed pair integral. The C code reads packed
row-major arrays: the last index changes fastest. Real and imaginary
parts are separate arrays, each with the same dimensions. Table 6 lists
the array shapes.

**Table 6.** Array shapes and the meaning of each index.

| Quantity | Shape | Meaning of indices |
|---|---|---|
| Matter power | `[nz, nk]` | Background redshift and wave number |
| Source coordinates | `[nsource]` | Optional independent source redshift axis |
| Source densities | `[nbin, nsource]` | Source sample and density per unit redshift |
| Radius triplets | `[nfilter, 3]` | Aperture output, then ordered radius |
| Aperture weights | `[nfilter, 4, ntriangle]` | Output, component, triangle |
| Natural components | `[nsample, 4, ntriangle]` | Model/source-triplet sample, component, triangle |
| Aperture output | `[nsample, nfilter]` | Input sample and aperture output |
| Fourier filters | `[nfield, nell]` | Field/filter label and multipole node |
| Angular power | `[nfield, nfield, nell]` | Ordered pair of fields and multipole |
| Pair correlation | `[nfield, nfield, nr]` | Ordered fields and centre separation |
| Cubic field labels | `[nrow, 3]` | Observable row and its three field indices |
| Responses | `[nrow, nnode]` | Observable row and shared integration node |
| Covariance mean | `[nrow]` | Observable row |
| Covariance terms | `[6, nrow, nrow]` | Covariance family in the order of Table 3, then two observable rows |
| Supplied $`\ln B`$ table | `[nz, nk, nu, nv]` | Redshift, $`\ln k`$, $`\ln u`$ and $`v`$ of the sorted triangle (Section 14) |
| Power response $`\ln R_P`$ | `[nz, nk]` | Redshift and $`\ln k`$ (Section 13) |
| Bispectrum response $`\ln R_B`$ | `[nz, nk, nu, nv]` | Redshift, $`\ln k`$, $`\ln u`$ and $`v`$ (Section 13) |
| Pixel window | `[nwindow]` | Integer multipole from zero |

The physical constructor accepts an optional `source_z` axis. If the
caller omits it, source densities use the background `z` axis and
`nsource = nz`; an explicit copy of that same axis reproduces the same
preparation arithmetic as the omitted case. A different axis resolves a
measured redshift distribution without asking CAMB for thousands of
transfer-redshift rows.

The model copies the axis and densities, evaluates distances and the
redshift-to-distance Jacobian at those nodes during construction, and
owns all of these arrays. Source nodes must lie inside the background
range. Only a source node at the actual observer requires a zero density
there.

Source sampling, prepared-window sampling (`kernel_nz`) and the
line-of-sight quadrature order are separate approximations. A dense
source curve does not by itself resolve its projected kernel or its
radial integral. The companion project's `source_boost`, `kernel_boost`
and `chi_boost` controls test those stages separately.

Reconstructing a curve between measured midpoint samples is an
input-model choice; increasing the number of samples of a fixed curve is
a numerical refinement. Keep measured source support distinct from the
background integration limit, particularly when a final histogram bin
has a nonzero value.

The triangle count is `len(d2)*len(d3)*len(phi)`. A triangle with side
indices $`i_2`$ and $`i_3`$ and angle index $`i_\phi`$ has the flat index

```math
b=(i_2\,n_3+i_3)\,n_\phi+i_\phi,
```

where $`n_3`$ is `len(d3)` and $`n_\phi`$ is `len(phi)`. The array is
row-major in `(d2, d3, phi)`: `phi` changes fastest and `d2` slowest.
Reshaping an array with another triangle order gives the wrong integral
without necessarily producing an error.

Prepare aperture weights once and keep the returned arrays while
changing the cosmology or source triplet. The C routines have no hidden
cosmology state: the caller owns the persistent weights and all outputs,
and physical models and transform plans own their prepared arrays
explicitly.

Changing the coordinates, radii, widths, triangle selection or component
convention requires new weights even when the array dimensions are
unchanged. Rebuilding the owning model or plan makes the invalidation
decision visible, instead of hiding it behind an incomplete
process-global cache key. A transform plan is not reentrant, and its
worker capacity is fixed at construction.

The lower-level contraction accepts weights from the caller. Their
geometry and convention cannot be recovered from their shape alone, so
the driver must keep those definitions with the weights. Workers read
inputs only; the caller must not mutate them during a calculation.

## Preparation, interpolation and parallel work <a name="preparation"></a>

A projected bispectrum requires a radial integral for each Fourier
triangle. Repeating that physical integral whenever a transform requests
a nearby triangle would repeat much of the same work.

The production reader instead uses three stages: evaluate the expensive
function on a coarse grid, prepare a natural cubic spline and sample it
densely, then read the dense uniform table with linear interpolation.
Natural cubic means that the spline's second derivative is zero at its
endpoints; its boundary rule is part of the numerical approximation.

Uniform refers to the stored coordinate, such as $`x=\ln\ell`$.
For a table with first coordinate $`x_0`$, spacing $`\Delta x`$ and
stored values $`f_j`$ at $`x_j=x_0+j\,\Delta x`$, the lower cell index
$`j`$, the linear fraction $`t`$ and the interpolated value are

```math
j=\left\lfloor\frac{x-x_0}{\Delta x}\right\rfloor,\qquad
t=\frac{x-x_0}{\Delta x}-j,\qquad
f(x)=(1-t)f_j+t f_{j+1}.
```

The read requires index arithmetic rather than a binary search. If many
outputs request the same coordinates, their indices and fractions are
prepared once and reused. This is the strategy used by the ordinary
$`\xi_\pm`$ readers in `cosmo2D.c`.

The Limber relation gives $`\ln k=\ln\ell-\ln\chi`$, so prepared multipole
and distance logarithms also remove repeated coordinate work. Changing
distance still changes the physical wave number: sharing a lookup map must
respect that dependence.

The coarse and dense controls address different errors. Increasing the
coarse node count can resolve structure missed by the physical samples.
Increasing the dense count better approximates the already chosen cubic
curve with short straight segments. The latter cannot recover missing
coarse-grid structure.

Signed IA residuals must remain signed across zero; logarithmic storage
applies only where the baseline admits it. Source-reference readers keep
the upstream interpolation choices for controlled comparisons.

Four options of a prepared projection grid choose its interpolation
representation. Here $`s`$ and $`s_\psi`$ stand for values the caller
picks:

- `signed_baseline: 1`: keep the NLA values signed (default `0`).
- `residual_scaling: 1`: scale the signed TATT residual by an
  equilateral gravity projection at the same perimeter (default `0`).
- `shape_stretch: s` with $`s>3`$: place more triangle-shape nodes near
  narrow shapes (default `3`).
- `psi_scale: s_psi` with $`s_\psi>0`$ in radians: move projection-angle
  nodes from very small angles toward equal-side triangles (default `0`,
  logarithmic spacing).

Each default keeps existing callers unchanged. A signed-residual survey
configuration sets all four away from their defaults, as the des_3pcf
likelihood does. [The numerical guide](NUMERICS.md#interpolation)
explains each setting and its own convergence question. An explicit
option set still needs resolution and derivative tests for the chosen
observable.

Integration is a separate operation. Fourier, angular, mass and radial
integrals use fixed nodes and weights. A Gauss–Legendre quadrature may
have nonuniform nodes while the function it reads lives on a uniform
table.

Refining the table does not refine that quadrature. The weights also carry
the coordinate Jacobian: if they already represent
$`d\ell=\ell\,d\ln\ell`$, the C integrand must not insert that factor a
second time. No adaptive subdivision occurs during a Fisher displacement.

OpenMP distributes work among CPU threads that share the input memory.
It assigns complete output entries to workers. SIMD, single instruction
multiple data, applies the same arithmetic to independent output entries
in vector lanes; a lane is one position in a small vector of numbers.

Each output keeps an ordered sum over its integration nodes. The code
comments identify lane meanings, tail entries and ownership beside the
loops. The workers call no cosmological setters and no FFTW planners.

The FFTW library prepares a plan for each required Fourier-transform
shape. Plan creation is serial preparation. During a transform, OpenMP
workers execute those plans on private aligned arrays using serial FFTs.
Starting a second FFT thread team within every worker would multiply the
number of active workers; it is not the parallel layout used here.

Scratch allocations precede the worker loops. SIMD tails, including an
odd last entry, preserve the scalar arithmetic of the plain loop. The
strict build avoids fast-math reassociation, and the code inserts local
rounding boundaries where a fused scalar operation would otherwise
disagree with its vector counterpart.

`PhysicsModel.projection_grids` shares matter and intrinsic-shape work
across a batch of ordered source triplets. The project limits the number
of dense tables held simultaneously. Pure NLA omits the identically zero
residual table. The symmetric RUV baseline needs one stored multipole
plane; TATT residual IA adds one plane for each ordered-leg chart,
for three planes in all. NLA angular-power arrays likewise prepare
source kernels once and read neighboring multipoles with SIMD using
the logarithmic wave-number shift.

Covariance preparation shares Bessel/filter/window geometry across
terms. Under its pure-lensing halo model, a filtered profile separates
into a source efficiency and a radius-dependent shape. Different source
samples with the same radius can share that shape, equal radius pairs
can share their transforms, and the source weights stay explicit.

These reuses are identities of the pure-lensing model; a
source-dependent halo prescription would require revisiting them. The
covariance releases all work arrays when the offline call returns, while
the mean keeps its immutable model and transform geometry for repeated
use.

The [numerical guide](NUMERICS.md) gives the individual grids and their
lifetime.

### Upstream interpolation comparisons <a name="upstream-interpolation-comparisons"></a>

The source-comparison splines of `physics_3pcf.c` (`reference_spline_coeffs_3pcf`
and `reference_interval_3pcf`) own the not-a-knot solver and binary interval
search used by `source_readers=True`. These functions retain the upstream boundary
condition and its interpolation in distance.

Production preparation uses `basics.c::spline_coeffs_uniform` on declared
uniform segments and arithmetic cell lookup. Refinement then supplies the
linear tables used by repeated physical queries. The comparison code is
compiled into the same library, but production does not select it. Neither
route uses mutable GSL accelerators.

### Relation to the ordinary radial kernels <a name="relation-to-the-ordinary-radial-kernels"></a>

The three-point and ordinary kernels share their continuum geometry, but use
different units, finite-grid normalizations, source-shift handling and sampling.
The [radial reuse review](RADIAL_REUSE.md) derives the conversions and lists the
checks required before replacing preparation. Immutable three-point models must
keep copied weights even if their preparation eventually uses shared routines.

## Changing a calculation without restarting Python <a name="state"></a>

Changing settings in a notebook must either create the requested new
calculation or stop with a clear instruction. It must not leave an array
from the previous model behind a new label. The physical model owns
immutable copies of its input arrays. Editing a caller's original power
table therefore does not partially alter a live model. Construct a new
model to use the new table, and keep the old model if an A/B comparison
still needs it. Table 7 lists each owner.

**Table 7.** Owners of prepared state and the operation that changes each.

| Owner | Owned definition | Operation that changes it |
|---|---|---|
| `PhysicsModel` | Physical arrays, cosmological scalars and preparation controls | Construct a new model |
| Projection grid | Model, ordered source triplet, IA/baryon coefficients and every grid setting | Prepare a new grid or source batch |
| `TransformPlan` | Fourier/angle coordinates, index choices, orders, padding, taper, biases, rotation and worker capacity | Construct a new plan |
| Finite aperture weights | Side/angle bins, widths and three ordered filter radii | Recalculate the weights |
| Project mean engine | Owned observable geometry and exact parameter keys | Construct an engine for new geometry; supply new parameters for new means |
| Physical covariance call | Current model, rows, quadratures, survey and halo settings | Make a new call; no hidden covariance model persists |

Array dimensions alone are insufficient for reuse: moving every
separation by one percent keeps its shape while changing its observable.
Keys must hold the actual values used, including numerical settings. The
Python mean caches use exact parameter values, so a small nonzero Fisher
displacement cannot be rounded into the fiducial cache entry.

Prepared project settings are immutable; create a new owner to change
them in the same Python kernel. Outputs returned earlier are owned
arrays and survive later calls. Borrowed production inputs must stay
unchanged while the native calculation runs.

### How the bridge builds an independent model

A two-point integration callback reads the [active model](../../README.md#model-state)
through shared structs. This lets successive MCMC steps reuse work arrays.
The three-point calculation often needs two predictions side by side,
for example with and without baryonic feedback. An opaque handle is a
pointer to a prepared object whose internal layout only the engine sees.
Separate handles keep the physical inputs of each calculation fixed as
it passes through projection and aperture integration.

The [bridge](threepcf.c) checks the shared input keys and the supplied
three-point tables before assembling a new model. The resulting physical
model owns its inputs. Reconfiguring the shared state in a notebook can
affect the next assembly, while the earlier model remains usable.

The des_3pcf likelihood (`des_3pcf.joint_shear`) therefore resets that
state with
`initial_setup` and reinstalls its complete shear configuration from the
YAML keys: numerical controls, source counts, TATT, nonlinear runmode,
photo-z conventions and the inactive internal baryon contamination.

At every evaluation it also sets the internal photo-z shifts and shear
calibrations to zero, because the project applies those effects in its
own source preparation and final mean.

The reset protects against partly configured raw notebook models as well
as complete ones.

This restoration reconstructs input splines; the compiled core
invalidates its ordinary numerical tables when a new cosmology is
installed. Calls that mutate the same ordinary module must stay
sequential. Each transform plan also owns mutable scratch arrays, so
finish one use of a plan before starting another.
Neither borrowed input arrays nor OpenMP inside C permits simultaneous
Python callers to modify those owners.

## Accuracy and independent checks <a name="checks"></a>

Three comparisons answer different questions. Agreement with a pinned
original implementation checks the translation of a stated source
convention. Agreement with an independent equation or quadrature checks
normalization and physical identities. Refinement checks whether finite
grids, bounds and angular orders resolve the intended observable. A
source implementation can share a numerical shortcut or bug, so agreement
with it cannot replace the other checks.

The component tests compare aperture kernels and physical bispectra
with saved values from pinned external Python calculations; angular
coupling with its
defining integral; two-Bessel transforms and shear phases with
independent references; NFW profiles with a direct radial integral; and
Gaussian, PB, BB and halo covariance factors with analytic or separately
assembled results.

They also check the two adapters and repeated calls with different worker
counts.

The tests guide of the des_3pcf project contains the commands and scope,
and its validation record reports the executed checks. Component agreement
does not establish survey-scale numerical convergence or a performance
gain.

Setting-sequence checks compare an object reused after many changes with
the same requested calculation in a clean process. They grow and shrink
arrays, change values without changing shapes, interleave old models,
change worker counts and mutate returned outputs.

A setting must first be shown to affect the intended calculation; invoking
a setter that never reaches a tested output proves little. Bitwise
equality is appropriate for these identical-operator state checks. It is
generally not the right requirement for independent quadratures or
different source conventions.

For survey predictions, inspect the full vector rather than a few plotted
points. With a matched covariance, a measure of a numerical change
is $`\Delta\chi^2=\Delta m^T\mathcal C^{-1}\Delta m`$. This
weights correlated errors by the measurement's precision.

Also compare the derivatives and marginalized Fisher errors: cancellation in a
derivative can reveal an error that was inconspicuous in its mean. Refine
coarse sampling, dense lookup, quadrature and physical integration bounds
separately, holding the estimator fixed. A positive covariance matrix is
not by itself evidence that those integrals have converged.

Comparisons with original code must record source revisions, hashes,
input arrays and conventions. The fastnc main-branch transpose shortcut,
the FFT taper, centroid phases, unequal-radius aperture selection and IA
parameter mapping are separate checks.

A comparison of a shared kernel is not an execution of the complete
original survey pipeline. The project validation record states what was
actually run; planned notebooks or unpublished survey inputs must not be
counted as completed evidence.

## Accuracy controls <a name="accuracy-controls"></a>

### Global multipliers <a name="accuracy-global"></a>

The C++ `init_3pcf_accuracy` controls have two global multipliers. Defaults are
both one. `accuracy_boost` increases prepared sampling grids, while
`integration_accuracy_boost` increases the node counts of fixed quadratures.

An integration boost does not select an adaptive routine or change a tolerance
inside an integrand. For a quadrature of baseline size $`N`$, the new size is
$`\lceil N b\rceil`$. For an interpolation grid with endpoints, it is
$`\lceil(N-1)b\rceil+1`$. Each individual stage multiplier multiplies its
applicable global factor. The halo-profile and shared-smoothing grids
instead round their factor up to a power of two (the list after Table 8
and Section 12.3).

The line-of-sight integral runs over comoving distance from `los_zmin` to the
last background redshift. As in the Limber integrals of `cosmo2D.c`, it uses a
fixed Gauss–Legendre rule in the scale factor $`a=1/(1+z)`$. A node with
weight $`w_a`$ carries the distance weight $`w_a/(a^2\,dz/d\chi)`$, because
$`dz/da=-1/a^2`$.

The order of the rule is $`\lceil N b\rceil`$, with $`N`$ the baseline
order and $`b`$ =
`accuracy_boost * integration_accuracy_boost * chi_boost`, the rule of
`malloc_gslint_glfixed_scaled` in `basics.c`. A refined rule places all of
its nodes anew, so its nodes do not include the baseline nodes.

The counts passed into the constructor remain the unboosted baseline. Applying
the same controls again to that baseline gives identical counts. It
never multiplies previously boosted values. Returning the controls to one
restores the baseline without restarting Python. As in the ordinary core's
accuracy controls, this rule prevents a notebook cell run twice from silently
doubling its resolution twice.

### Individual stages <a name="accuracy-stages"></a>

**Table 8.** The individual accuracy controls and the global multiplier
each one obeys.

| Control | Quantity refined | Global factor |
|---|---|---|
| `chi_boost` | Gauss–Legendre order of the LOS integral | Both |
| `kernel_boost` | Source-window redshift grid | Sampling |
| `source_boost` | Independent uniform source-density grid, when the configuration declares one | Sampling |
| `feedback_table_boost` | Paired response dense interpolation ratio | Sampling |
| `feedback_z_boost` | BACCO response redshift intervals | Sampling |
| `feedback_k_boost` | BACCO response log-wavenumber intervals | Sampling |
| `feedback_u_boost` | BACCO response log shortest/middle side-ratio intervals | Sampling |
| `feedback_v_boost` | BACCO response triangle-opening intervals | Sampling |
| `power_table_boost` | Physical model's dense interpolation ratio | Sampling |
| `triangle_boost` | Coarse projected triangle coordinates | Sampling |
| `multipole_boost` | Coarse projected multipole coordinates | Sampling |
| `fft_boost` | Minimum FFT length before exact angular alignment | Sampling |
| `angular_boost` | Bispectrum angular quadrature nodes | Integration |
| `aperture_ell_boost` | Full-filter mean Fourier quadrature | Integration |
| `aperture_phi_boost` | Full-filter mean opening-angle quadrature | Integration |
| `xi_ell_boost` | Xi Fourier quadrature | Integration |
| `xi_theta_boost` | Xi within-bin angular quadrature | Integration |
| `covariance_ell_boost` | Short-mode Fourier quadrature | Integration |
| `covariance_window_boost` | Separate survey-window mode quadrature | Integration |
| `covariance_phi_boost` | Relative-angle quadrature | Integration |
| `covariance_radius_boost` | Center and halo offset quadratures | Integration |
| `covariance_k_boost` | Halo variance wavenumber quadrature | Integration |
| `covariance_mass_boost` | Halo mass quadrature | Integration |
| `profile_boost` | Halo-profile input radius intervals, split by a power of two | Sampling |
| `profile_upsample_boost` | Halo-profile dense interpolation ratio | Sampling |
| `variance_mass_boost` | Shared-smoothing top-hat mass sampling ([Shared smoothing controls](#shared-smoothing)) | Sampling |
| `variance_a_boost` | Shared-smoothing scale-factor tables | Sampling |
| `variance_radius_boost` | Shared-smoothing Gaussian radii | Sampling |
| `variance_inverse_boost` | Shared-smoothing inverse Gaussian-variance table | Sampling |

`power_table_boost` changes dense physical-table reads. The supplied
matter bispectrum is a separate table. The `boost` entry of its `baseline`
dictionary sets its dense upsampling, and no control of Table 8 changes
that entry.

The redshift anchors of a matter fit belong to the theory producer that
fits it, such as the `fit_nz` key of the `bihalofit` block, and no C
calculation reads them. For a different theory producer, use that
producer's own controls.

Coarse covariance-profile samples and their dense interpolation ratio
also refine different approximations. Test them individually before
increasing all controls together:

- `profile_boost` splits each interval of the supplied `profile_radius`
  nodes into $`m`$ equal parts. Here $`m`$ is the smallest power of two
  at or above $`f`$ = `accuracy_boost * profile_boost`, so every
  original node stays a node. A product $`f>1024`$ raises `ValueError`.
- `profile_upsample_boost` multiplies `profile_upsample` by
  `accuracy_boost * profile_upsample_boost` and rounds up.

For the [supplied BiHalofit route](../../theory/bihalofit/README.md),
the coarse baseline axes are the theory block's `baseline_nz`,
`baseline_nk`, `baseline_nu` and `baseline_nv` counts, and its
`baseline_boost` key sets the `boost` entry of the baseline dictionary,
the C-side dense upsampling. Doubling the coarse counts
on all four axes multiplies the stored table size by roughly
sixteen.

The default
49-by-193-by-97-by-33 table stores 30,271,857 double values, about 231 MiB
for one table; Python ownership, C ownership and temporary preparation need
additional memory. Change an individual axis count when isolating that
axis's error. The theory block's `fit_nz` and `table_boost` keys refine
the Python fit's own readers and remain independent of the C-side
baseline interpolation.

The four BACCO input-axis controls apply to the dynamic producer. A loaded
fixed response file has no emulator from which to obtain new input values;
only its dense interpolation can be refined.

For dynamic BACCO, a global sampling boost increases all four input counts
and the dense multiplier, so its memory cost can grow rapidly. Refine one
axis at a time. The baryonic-feedback note of the des_3pcf project
distinguishes these sampling checks from changes to the physical
continuation beyond the trained domain.

Projection settings still expose the individual axis counts (`nr`, `nu`,
`nv`, `np`, `nshape`, `nell`, `npsi`, and the reference-coordinate counts).
These allow an even narrower test than a whole triangle-grid boost. The
direct reference route and the prepared production route remain explicit
choices; a boost does not switch between them.

### Shared smoothing controls <a name="shared-smoothing"></a>

`variance_source: shared`, a key of the `bihalofit` theory block, asks
the ordinary CosmoLike smoothing
engine for the fit's nonlinear radius, effective index and $`\sigma_8(z)`$.
The default `local` retains the reference calculation while the full joint
mean and Fisher acceptance checks are completed. This selector is separate
from the matter prescription: the Python theory producer consumes those
copied variance arrays and always supplies the complete B table to C.

The project prepares the `local` fit through the independent Python
`ReferenceVariance` calculation and passes its owned arrays to the theory
producer. Its finite log-k integration, radius solve and scalar
$`\sigma_8`$ normalization retain the reference convention.

The normalization multiplies only the three-point model's linear power;
the ordinary two-point calculation receives the original supplied
spectrum. The saved metadata records the multiplier and all inputs.
Neither mode can silently normalize the other's spectrum.

Native constructors require the complete B table and never fit
it from smoothing arrays. Original-library equation comparisons use the
Python BiHalofit implementation against stored reference C and fastnc
outputs. Projection comparisons use `reference_physics_model`, which
prepares an explicit, small Python B table; its coarse sampling is not a
survey accuracy result.

`variance_growth: factorized`, the second selector of that block,
installs $`P(k,0)D(z)^2`$ and retains the
existing three-point effective-growth approximation. `evolving` instead
requires the complete linear $`P(k,z)`$ table.

With massive neutrinos, factorized and evolving growth are different
physical choices. The shared
route trusts the supplied power amplitude; it does not rescale it to a
second scalar $`\sigma_8`$. The metadata records that choice and the
Boltzmann provider's exact neutrino density.

Four controls refine the shared tables: `variance_mass_boost` for top-hat
mass sampling, `variance_a_boost` for both scale-factor tables,
`variance_radius_boost` for Gaussian radii, and `variance_inverse_boost`
for the inverse Gaussian-variance table.

Each multiplies `accuracy_boost` and rounds upward to a power-of-two
subdivision of the original intervals, up to a factor of sixteen. Counts
always come from the saved unboosted baseline. Repeated calls therefore
cannot square a boost. The analytic FFTLog smoothing does not use
`integration_accuracy_boost`; input power sampling remains a separate
producer-grid choice.

The provider retains owned snapshots keyed by the supplied power, cosmology,
output coordinates and resolved counts. Another provider may replace the
shared core state without changing an earlier snapshot or immutable model.
Changing a source distribution does not change its matter smoothing inputs.
The component tests check those ownership rules and compare the C and Python
fits using the same shared arrays.

The des_3pcf project compares the shared and local routes in its full
NLA and TATT forecasts. Its shared-variance study guide gives the inputs,
the acceptance criteria and the measured differences, and its Fisher
accuracy study examines the derivative step. These comparisons hold at
their stated inputs; they are not a general forecast accuracy guarantee.
Defaults and native compatibility remain separate from that acceptance
record.

For analytic covariance, the shared route supplies halo variances and
logarithmic mass slopes at the exact requested mass and line-of-sight
nodes. The des_3pcf covariance driver accepts only
`variance_source: local`. The shared route keeps the M200m density convention, Sheth-Tormen
mass function and Duffy concentration parameters. Shared smoothing does
not replace these physical prescriptions.

The saved metadata includes
separate fit and halo variance records. A declared
`single_fluid_effective_growth` neutrino approximation requires factorized
growth; an evolving halo prescription needs its own physical validation.

Both selectors are keys of the optional Cobaya `bihalofit` theory block
(`theory: bihalofit: variance_source`, `variance_growth` in the project's
example YAMLs). Its `variance_accuracy` mapping supplies the
shared smoothing controls. The project setup must make the compiled 3PCF
interface importable when this route is selected. The local Python
reference does not require that compiled dependency.

## Paired baryonic responses <a name="paired-feedback"></a>

An optional immutable input supplies positive ratios of
hydrodynamical-simulation (hydro) to dark-matter-only (DMO) results, for
the total matter power and for the bispectrum separately. A common
amplitude $`A`$ interpolates each ratio $`R`$ through

```math
R(A)=\exp\left(A\ln R\right),
```

so the amplitude $`A=0`$ returns the dark-matter-only result and
$`A=1`$ selects the ratio pair as given. This interpolating family keeps
ratios fixed when cosmology changes; it does not infer a bispectrum
response from a power response.

The nonlinear-alignment baseline receives these ratios; quadratic IA
terms keep dark-matter-only inputs, and raw building-block queries stay
dark-matter-only. Native preparation copies uniform axes, upsamples the
logarithmic ratios with natural cubic splines, and leaves only
arithmetic-index linear reads inside projection loops. OpenMP workers
share the independent upsampling lines during that preparation, and the
prepared tables do not depend on the worker count.

The amplitude
participates in the mean and batch identities. The response owner
cannot be edited after construction, and boundary behavior is an
explicit choice: stop the process on out-of-range queries or hold each
boundary value.

The section "Baryonic feedback" of the des_3pcf project README
defines units, array order, metadata, the executed teaching notebook and
calibration limits. The covariance does not acquire a feedback response
from this mean calculation.

## A supplied matter bispectrum <a name="supplied-bispectrum"></a>

A theory provider must supply the absolute matter bispectrum $`B_m`$
itself, while the C code keeps the projection and aperture calculations.
The supplied table must describe the same matter field and the same
cosmology as the power and background arrays passed alongside it. It
plays a different role from the baryonic feedback ratio of Section 13.

The feedback table stores the dimensionless ratio
$`R_B=B_{\rm hydro}/B_{\rm DMO}`$, while the supplied table stores B
with its units.

A short numerical example separates the two: a baseline
value of $`10^6(\mathrm{Mpc}/h)^6`$ is a bispectrum, a response of
$`0.8`$ is a pure number, and applying that response to that baseline
multiplies them, giving $`8\times10^5(\mathrm{Mpc}/h)^6`$. Supplying B
therefore leaves the matter power P unchanged and does not calibrate any
response ratio from it.

Two constructors accept the table, `production.PhysicsModelWithBispectrum`
and `notebook.PhysicsModelWithBispectrum`. Each takes the ordinary
physical arrays together with `omega_m`, `sigma8`, a `baseline`
dictionary, and `omega_m_z`, the background matter fraction evaluated on
the background `z` axis. Neither takes `omega_de`, `w0`, `wa`, or `ns`.

The provider passes `omega_m_z` because the halo covariance needs the
background matter fraction and the C code cannot infer it from a B
table. `omega_m` keeps its usual role of setting the lensing and
intrinsic-alignment amplitudes. The scalar `sigma8` argument is
accepted but does not normalize the supplied power.

Every constructor requires a supplied `baseline` and `omega_m_z`.
The ordinary `PhysicsModel` spelling also accepts scalar and `variance`
keywords, but those fields cannot activate a local fit or
renormalize power. Prefer `PhysicsModelWithBispectrum`, which makes the
required physical inputs explicit. A missing `baseline` raises
`ValueError`.

The shared core still provides smoothing snapshots for the theory block
and halo covariance. Nonlinear radius, effective slope and rms amplitude
belong to that theory preparation. The Python BiHalofit producer consumes
them, evaluates the fit and sends the complete B table to C. This keeps
one owner for the matter prescription while retaining the shared variance
engine. Perturbative TATT still needs linear/nonlinear power and its F2
vertices; those calculations remain in C.

The `baseline` dictionary contains `z`, `logk`, `logu`, `v`,
`log_bispectrum`, `boost`, and `clamp`. The coordinates follow the
sorted-triangle convention: with the triangle sides sorted as
$`a\leq b\leq c`$, the table is indexed by $`k=b`$, $`u=a/b`$ and
$`v=(c-b)/a`$.

Each axis must be uniform and carry at least four nodes, and `logk` and
`logu` are natural logarithms. `log_bispectrum` holds the logarithm of the
positive numerical value of B in $`(\mathrm{Mpc}/h)^6`$, flattened from
the shape `[nz,nk,nu,nv]` with `v` varying fastest.

Because the table stores a logarithm, it can only
represent a strictly positive B. A model whose bispectrum reaches zero
or turns negative cannot be forced into the table by taking an absolute
value or clipping; the provider must choose a representation that
describes its physical model.

Preparation works as it does for the response tables of Section 13. The
code copies the input, upsamples it once with the same natural cubic
splines, and leaves only uniform arithmetic-index linear reads inside
the repeated integrals.

The `boost` entry sets how much denser that prepared table is than the
input; it refines the reading of the cubic curve and cannot recover a
feature the input sampling missed. The `clamp` entry chooses the boundary
behavior: with `clamp=0` the C read stops the process on any query outside
the table, while `clamp=1` holds each boundary value. Holding the boundary
is a continuation assumption about B outside the declared domain, so it
needs its own accuracy check.

The supplied B feeds the projected NLA baseline and the covariance terms
that contain B. The tree-level diagnostic components keep their own
rules. Component 1 is still calculated from the linear power spectrum.

Components 2 and 3 ask for the internal fit's separate one-halo and
three-halo pieces, which a general supplied full B does not determine,
so the C calculation stops the process on those two requests. The perturbative
IA residuals and the covariance's independent halo integrals keep their
existing prescriptions. One responsibility stays with the caller: a
supplied table that already contains a baryonic feedback effect must not
receive a feedback modifier on top of it.

On the core-bridge side, `core.set_baseline_bispectrum(baseline,
omega_m_z, sigma8)` installs owned copies of these inputs. The bridge
decides whether it can reuse a prepared model by checking every axis,
every table value, the background fraction, the sizes and the
preparation controls.

For the supplied baseline that comparison is byte-for-byte on the arrays,
so even a signed zero counts as a change; the other bridge setters compare
exact numerical values without a tolerance.

A repeated call with identical input reuses the model, a call
with changed input constructs another model, and an older Python owner
keeps its own arrays either way. Passing `None` clears only the supplied
baseline, while resetting the core also clears the stored override.

IA amplitudes, their query selectors and the feedback amplitude do not
define the model's power, background or four-dimensional tables, so
changing them reuses the same prepared model.

After changing them, the caller reads `core.ia_parameters_from_core()`
again and passes that dictionary into the next projection; a projection
grid prepared earlier keeps the parameters and values it was built with.
The model generation counter advances only when a new model is prepared,
never when a query parameter changes.

The bridge operations are not safe to enter concurrently. Calls to
`core.set_*`, `core.model_from_core()`, the native bridge refresh and
the core reset share mutable bridge input and a cached model owner.
Each call keeps Python's global interpreter lock (GIL), the lock that
serializes Python threads, but only while it runs.

Another Python thread could therefore change those shared inputs between
two calls, for example between a setter and the model preparation that
reads its input, so these calls must run sequentially within one
process. Retaining an older immutable owner does not make concurrent entry
safe, and neither does the fact that the internal OpenMP workers run in
parallel.

The [BiHalofit producer guide](../../theory/bihalofit/README.md)
explains the optional
BiHalofit producer. It separates three different questions: whether the
producer agrees with the equations, how interpolation refinement
behaves, and how much the final observable changes once the covariance
weights the difference.

### Matter fraction and expansion history <a name="matter-fraction-and-expansion-history"></a>

The theory block uses the redshift-dependent matter fraction in BiHalofit's
coefficient `d_n`. C uses the supplied fraction for the halo covariance's
collapse-threshold correction. These are separate from `omega_m` today,
which sets lensing and intrinsic-alignment prefactors.

For pressureless matter, mass conservation gives
$`\Omega_m(z)=\Omega_{m,0}(1+z)^3/E(z)^2`$, where $`E=H(z)/H_0`$.
A provider can reconstruct this from its own $`H(z)`$ table; in the
h units used here, $`E=2997.92458\times dz/d\chi`$, where
$`2997.92458\,\mathrm{Mpc}/h`$ is the Hubble distance $`c/H_0`$ in
these units and $`dz/d\chi`$ is the supplied redshift derivative in
$`h/\mathrm{Mpc}`$.

Massive neutrinos require their actual density evolution. CAMB supplies
the sum of its baryon, CDM and massive-neutrino fractions. C copies this
table without reconstructing a second background model.

Install B and its background together with
`core.set_baseline_bispectrum(baseline, omega_m_z, sigma8)`. Resupply after
changing cosmology or power. The bridge stops the process when B is
missing or out of date;
clearing it never selects a fallback fit. Identical resends at unchanged
state reuse the model. Older model owners retain their copied arrays.

The `PhysicsModel` constructors accept `omega_m_redshift` for an
independent fraction axis; `PhysicsModelWithBispectrum` does not take
that argument and reads the fraction on the background `z` axis, and the
bridge uses the installed background z grid.

## Acknowledgements <a name="credits"></a>

We thank Sunao Sugiyama and Rafael C. H. Gomes for their scientific
work and for making their three-point methods, implementations and
analysis pipelines available to the community. Their work is the
foundation of this CosmoLike port.

Special thanks go to:

- **Sunao Sugiyama**, for [fastnc](https://github.com/git-sunao/fastnc), its
  shear three-point multipole method, and the numerical organization used
  by the transforms in this directory. The
  [TATT branch](https://github.com/git-sunao/fastnc/tree/tatt) and main branch
  provide separately identified source comparisons.
- **Rafael C. H. Gomes**, for the intrinsic-alignment modeling and DES
  two-/three-point analysis, and for
  [3pcf_integrator](https://github.com/rchgomes/3pcf_integrator) and
  [desy6-3pcf](https://github.com/rchgomes/desy6-3pcf). Their aperture
  integration and survey workflows guide the port and its companion project.
- **Mike Jarvis**, for [TreeCorr](https://github.com/rmjarvis/TreeCorr),
  its aperture kernels and shear-projection conventions, and **Xiao Fang**
  for the two-dimensional FFTLog work credited by the original transforms.

Users of this implementation must give appropriate credit to the
original software and scientific papers. Cite the works of Table 9
alongside Cocoa/CosmoLike and the other methods used in the calculation.

**Table 9.** The original scientific works and the contribution each
provides here.

| Original scientific work | Contribution used here |
|---|---|
| Sunao Sugiyama, Rafael C. H. Gomes and Mike Jarvis (2024), *Fast modeling of the shear three-point correlation function*, [arXiv:2407.01798](https://arxiv.org/abs/2407.01798) | Bispectrum multipoles, natural shear components and the fastnc method |
| Rafael C. H. Gomes and collaborators (2025), *Cosmology with second and third-order shear statistics for the Dark Energy Survey: Methods and simulated analysis*, [arXiv:2503.03964](https://arxiv.org/abs/2503.03964) | Joint two-/three-point analysis, aperture statistics and DES Y3 reference inputs |
| Rafael C. H. Gomes, Kyle Miller, Sunao Sugiyama, Jonathan Blazek, Thomas Bakx and Bhuvnesh Jain (2026), *Tidal alignment and tidal torquing modeling for the cosmic shear three-point correlation function and mass aperture skewness*, [arXiv:2601.09133](https://arxiv.org/abs/2601.09133) | Three-point TATT and velocity-shear intrinsic-alignment modeling |

The aperture formulas are due to Jarvis et al. (2004),
[arXiv:astro-ph/0307393](https://arxiv.org/abs/astro-ph/0307393), and
Schneider et al. (2005),
[arXiv:astro-ph/0308328](https://arxiv.org/abs/astro-ph/0308328).

The analytic covariance draws on the work of Linke, Heydenreich, Burger,
Schneider, Wielders and Porth: Linke et al. (2023),
[arXiv:2212.04485](https://arxiv.org/abs/2212.04485), and Wielders et
al. (2025), [arXiv:2509.20443](https://arxiv.org/abs/2509.20443).

We also thank Tim Eifler, Elisabeth Krause and the CosmoLike contributors
for the numerical framework, and the Cocoa contributors for the project
and interface conventions. [CREDITS.md](CREDITS.md) gives the exact
source revisions and the license notices.

Every comparison with these works must keep their source conventions,
estimators and publication assumptions identifiable. Source attribution
does not replace the license notices.
