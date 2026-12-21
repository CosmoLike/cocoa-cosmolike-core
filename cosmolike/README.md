# Table of contents

1. [What this directory calculates](#overview)
2. [Following a prediction through the code](#prediction)
3. [C files: cosmology, galaxies and shear](#c_files)
4. [C++ production interfaces](#interfaces)
5. [C++ wrappers for Python notebooks](#wrappers)
6. [Cluster observables](#clusters)
7. [CMB-lensing observables](#cmb)
8. [Why data vectors and covariances manage work differently](#ownership)
9. [Running an example and its tests](#running)

### Common questions

10. [Appendices about units and cached calculations](#appendix)
    1. [FAQ: Which units and array axes matter?](#units)
    2. [FAQ: How are expensive calculations reused?](#numerics)
11. [Appendices about the covariance code](#appendix_covariance)
    1. [FAQ: Where do covariance calculations belong?](#covariances)
    2. [FAQ: Where are the Gaussian covariance spectra computed?](#gaussian_boundary)

# What this directory calculates <a name="overview"></a>

This directory holds CosmoLike's theory code. The C and C++ files at its
top level, described on this page, predict the two-point **mean data
vector** used by Cocoa's CosmoLike likelihoods.

Six subdirectories have their own guides:

- [nonlimber/](nonlimber/README.md): the non-Limber projections of galaxy
  clustering and galaxy–galaxy lensing at low multipoles.
- [cluster_data_vector/](cluster_data_vector/README.md): the counts,
  clustering and lensing of galaxy clusters and their joint data vector
  with the galaxy and shear correlations ([Cluster observables](#clusters)).
- [cmb_data_vector/](cmb_data_vector/README.md): the correlations of
  galaxies and shear with CMB lensing and the CMB-lensing auto spectrum
  ([CMB-lensing observables](#cmb)).
- [covariances/](covariances/README.md): the covariance of the two-point
  data vector, which describes how the measurements fluctuate around
  the mean prediction.
- [pk_1loop/](pk_1loop/README.md): the one-loop redshift-space galaxy
  power spectrum and its multipoles.
- [3pcf/](3pcf/README.md): three-point aperture statistics and their
  covariance.

The C and C++ files of pk_1loop/ and 3pcf/ live in those directories and
leave the data-vector calculations described below unchanged. The
subdirectory halo_model/ holds the halo model; this page describes it in
[Galaxy and halo physics](#halo_model).

A data vector collects measurements at several
angular scales and in several redshift bins. Splitting a galaxy sample
into redshift bins is called **tomography**: it lets the analysis follow
structure at different distances.

The ordinary galaxy and shear analysis combines three kinds of correlation,
usually called **3x2pt**; Table 1 lists them.

**Table 1.** The three 3x2pt correlations, their spectra and real-space forms.

| Measurement | Physical question | Spectrum | Real-space correlation |
| --- | --- | --- | --- |
| Galaxy clustering | How often do galaxy positions occur together? | $`C_\ell^{gg}`$ | $`w(\theta)`$ |
| Galaxy–galaxy lensing | How are background shapes distorted around foreground galaxies? | $`C_\ell^{g\gamma}`$ | $`\gamma_t(\theta)`$ |
| Cosmic shear | How are two background shapes distorted by shared foreground matter? | $`C_\ell^{\gamma\gamma}`$ | $`\xi_+(\theta),\xi_-(\theta)`$ |

Here $`\theta`$ is angular separation, and multipole $`\ell`$ labels angular
scale in a spherical-harmonic expansion. Larger multipoles describe finer
angular structure. The two shear correlations account for the orientation
of each galaxy's shape relative to the pair separation.

The directory also contains halo-occupation calculations, the
[CMB-lensing module](#cmb) and the [cluster extension](#clusters). A
project's interface and likelihood choose which of these calculations
enter its prediction.
[Krause & Eifler](https://arxiv.org/abs/1601.05779) describe the multiprobe
CosmoLike framework and its cosmological and nuisance parameters.

The [repository guide](../README.md) covers installation entry points and
shared Python tools.

# Following a prediction through the code <a name="prediction"></a>

The prediction combines three-dimensional structure with the survey's
selection of galaxies. Table 2 lists the stages; each answers a different
physical question.

**Table 2.** The stages of a prediction and their main source files.

| Stage | What it supplies | Main source |
| --- | --- | --- |
| Cosmological input | Matter power, growth and the relation between distance and redshift. | [cosmo3D.c](cosmo3D.c) |
| Galaxy selection | The redshift distribution of each lens or source bin. | [redshift_spline.c](redshift_spline.c) |
| Projection weights | How strongly each distance contributes to the observed field. | [radial_weights.c](radial_weights.c) |
| Angular prediction | Spectra and their averages over measured angular bins. | [cosmo2D.c](cosmo2D.c), [nonlimber/](nonlimber/README.md) |
| Likelihood assembly | The ordered prediction, calibration factors, retained entries and comparison with data. | [generic_interface.cpp](generic_interface.cpp) |

## From spatial fluctuations to angular spectra

A Boltzmann solver such as CAMB supplies power-spectrum and background
tables through Cocoa's Python layer. A power spectrum describes the
strength of fluctuations at spatial wavenumber $`k`$. The C readers in
`cosmo3D.c` interpolate these supplied tables; they do not run CAMB.

The galaxy distributions determine which distances the survey samples.
Galaxy clustering predicts correlations of the **overdensity**
$`\delta_g=(n-\bar n)/\bar n`$, the fractional fluctuation of the galaxy
count around its mean, not of the count itself.

In each tomographic bin the redshift distribution is normalized,
$`\int n_i(z)\,dz=1`$, and the radial selection weight is
$`W_i(\chi)=n_i(z)\,dz/d\chi`$ (`W_gal` in
[radial_weights.c](radial_weights.c)). Its shape decides which distances
contribute; galaxy bias enters the model factors separately. Enlarging
the catalog while keeping the same normalized selection therefore
changes the shot noise, not the mean overdensity spectrum.

For shear, the weight instead encodes the lensing geometry: matter can
distort only sources behind it.

The **Limber approximation** assumes that the radial weights change
slowly compared with the projected modes, so that each multipole receives
power from one wavenumber at each distance. For a projected matter
contribution, it has the form

```math
C_\ell^{AB}=\int d\chi\,
\frac{W_A(\chi)W_B(\chi)}{f_K^2(\chi)}
P\!\left(\frac{\ell+1/2}{f_K(\chi)},a(\chi)\right).
```

Here $`A,B`$ label the observed fields, $`\chi`$ is radial comoving distance,
$`f_K`$ is transverse comoving distance, and $`a=1/(1+z)`$ is scale factor.
The weights $`W_A,W_B`$ describe the selection and projection of those
fields. Additional galaxy-bias and intrinsic-alignment terms depend on
the selected model.

A units check makes the formula concrete for clustering: each density
weight $`W_i`$ carries inverse length, $`P`$ carries volume, and
$`d\chi/f_K^2`$ carries inverse length, so the angular spectrum
$`C_\ell`$ is dimensionless, as a correlation of dimensionless
overdensities must be.

Limber associates an angular mode with the transverse wavenumber
$`k=(\ell+1/2)/f_K`$. On large angular scales, the non-Limber galaxy and
galaxy–shear paths retain radial oscillations through spherical-Bessel
transforms. The files of [nonlimber/](nonlimber/README.md) compute these
with FFTLog, which uses Fourier transforms on a logarithmic grid. The
project chooses the relevant non-Limber settings.

In real space, a lens bin of $`w(\theta)`$ or a lens–source pair of
$`\gamma_t(\theta)`$ takes the Limber values for its remaining multipoles
once its non-Limber $`C_\ell`$ agrees with Limber within a tolerance
(`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`). The Fourier spectra
never take this early exit.

## From angular spectra to the likelihood vector

For a real-space prediction, `cosmo2D.c` combines many multipoles with
full-sky angular kernels. These kernels include the average over each
measured angular bin. The result is a bin average, rather than simply the
correlation evaluated at the bin's displayed center.

The C++ production interface places the predicted observables in the
project's required order and applies its calibration and selection rules.
A **likelihood mask** selects which data-vector entries survive the scale
cuts. It is distinct from a sky-footprint mask used to describe survey
geometry.

With a supplied covariance $`\mathcal{C}`$, the Gaussian comparison uses

```math
\chi^2=(d-t)^T\mathcal{C}^{-1}(d-t).
```

$`d`$ is the measured vector and $`t`$ the prediction, with matching order
and selection. Loading and inverting that covariance is part of likelihood
setup. Generating a new covariance belongs to `covariances/`.

# C files: cosmology, galaxies and shear <a name="c_files"></a>

Each `.c` file contains calculations; its matching `.h` file declares
the functions that other files can call. Start with the header to locate
a quantity, then read its function comment for assumptions and units.

## Inputs and radial projection

Table 3 lists the sources that read the cosmological inputs and build the
radial weights.

**Table 3.** Input and radial-projection sources.

| Source and header | Responsibility |
| --- | --- |
| [cosmo3D.c](cosmo3D.c), [header](cosmo3D.h) | Read linear/nonlinear power, cb power, distances and growth. Build the FFTLog mass-variance tables and their logarithmic mass slopes. |
| [redshift_spline.c](redshift_spline.c), [header](redshift_spline.h) | Interpolate lens/source redshift distributions, apply photo-z changes, integrate lensing efficiencies and map the retained redshift-bin pairs. |
| [radial_weights.c](radial_weights.c), [header](radial_weights.h) | Form the density, source, lensing, magnification and redshift-space-distortion weights used in angular projections. |
| [cosmo2D.c](cosmo2D.c), [header](cosmo2D.h) | Integrate the Limber angular spectra, choose between the Limber and non-Limber routes and transform spectra into real-space bin averages. It also contains the cross-bin galaxy pair spectra of the [thin-bin clustering extensions](#thin_bins). |
| [nonlimber/](nonlimber/README.md) | The non-Limber galaxy clustering and galaxy–galaxy-lensing spectra below a multipole cap: the shared FFTLog transforms, the FKEM split and the low-rank clustering engine. The [non-Limber guide](nonlimber/README.md) lists its four source and header pairs. |

Photometric-redshift, or **photo-z**, parameters change the inferred
redshift distribution of a sample. Magnification changes observed galaxy
counts because lensing changes apparent flux and area. Redshift-space
distortions describe the effect of peculiar velocities on inferred radial
positions. Their weights and inclusion depend on the observable and model.

### Reconstructing n(z) from histograms

**Akima interpolation** is a local cubic interpolation: the slope at each
node depends only on the neighboring intervals, which limits overshoot at
sharp steps. Each likelihood YAML can select the source/lens histogram
reconstruction with `photoz_histogram_akima`:

- **0 (default):** preserve the original curve through bin centers, using
  `photoz_interpolation_type` for its preparation.
- **1:** overlap-average the histogram onto a uniform grid, then fit Akima
  through its cell centers. `photoz_histogram_akima_factor` selects **3**
  (default), **5** or **7** cells per original uniform bin. All retain its
  center.
  This is a reconstruction choice and never scales with an accuracy boost.

The alternative's final table stores algebraically subdivided Akima cubics;
lookup uses a uniform-grid index and Horner evaluation, without a search or
a second spline fit. Source and lens caches are separate. A live selector
or preparation-factor change reloads their integration bounds and lens means as well as n(z), so
returning to mode 0 restores the original prediction.

Smoothing redistributes probability among original bins. All three odd-factor
constructions preserve total area for uniform inputs with its endpoint
padding, but this does not extend to arbitrary irregular grids or imply
physical superiority. No extra normalization or negative-value clipping is
introduced.

Each project's studies guide records its refined model-distance
comparison, compiled-reader plots and area audit. These studies use a
fixed covariance; selecting Akima also affects shared covariance kernels,
whose integration settings need their own checks.

**Comparing reconstruction choices.** The
[n(z) reconstruction study](../shared_test_units/README.md#nz_reconstruction)
measures how much each choice moves a prediction. It keeps the fiducial
point, histogram, mask and covariance fixed, raises `accuracyboost` and
`integration_accuracy` above the likelihood defaults, and computes the
distance between two predicted data vectors $`d_a`$ and $`d_b`$,

```math
\Delta\chi^2 = (d_b-d_a)^{\mathsf T} C^{-1} (d_b-d_a).
```

Here $`C`$ is the supplied survey covariance. This measures the change in
predictions; it is not the change in goodness of fit to observed data.

![Original cubic and three Akima preparation choices](figures/histogram_original_cubic_vs_three_five_seven_akima.png)

**Figure 1.** One uniform toy histogram prepared with the original cubic
and the three Akima factors, with matching axes across columns.

Table 4 lists the preparation points as fractions of each bin width,
measured from its left edge.

**Table 4.** Preparation-point positions inside each histogram bin.

| Preparation factor | Point positions within each bin |
|---|---|
| 3 | 1/6, 1/2, 5/6 |
| 5 | 1/10, 3/10, 1/2, 7/10, 9/10 |
| 7 | 1/14, 3/14, 5/14, 1/2, 9/14, 11/14, 13/14 |

All three factors retain the original bin center. More points narrow the
smoothed edge; all three Akima curves still redistribute probability between bins.

The study makes two comparisons:

1. the original reconstruction against each Akima factor, and the
   factors against each other, at the raised settings;
2. the original reconstruction at the likelihood defaults against the
   same reconstruction at the raised settings.

The first comparison measures the reconstruction choice, and the second
measures numerical refinement alone. Distances far below
$`\Delta\chi^2 = 0.2`$ show practical stability at the tested point.
They do not identify the true sub-bin density or guarantee accuracy at
other cosmologies.

Each project runs both comparisons for its own survey and records the
measured distances in its studies guide. The
[shared Running section](../shared_test_units/README.md#nz_reconstruction_running)
gives the commands. The routine tests check the n(z) readers on synthetic
histograms and keep the stored-reference likelihood checks; they do not
run this study.

Figure 1 is reproducible with
[`shared_test_units/plot_nz_akima_preparation.py`](../shared_test_units/plot_nz_akima_preparation.py)
([commands](../shared_test_units/README.md#nz_reconstruction_running));
it uses uniform toy bins and is separate from the actual survey-reader figures.
Uniform-grid preparation is mandatory in both reconstruction modes.

## Galaxy and halo physics <a name="halo_model"></a>

Table 5 lists the sources of the galaxy and halo models and of the
scale-cut diagnostics.

**Table 5.** Galaxy- and halo-physics sources.

| Source and header | Responsibility |
| --- | --- |
| [bias.c](bias.c), [header](bias.h) | Evaluate galaxy-bias coefficients and their redshift dependence, including the redshift-space counterterm $`\alpha_2`$ and the orientation-dependent selection $`A_{\rm sel}`$ of the [thin-bin extensions](#thin_bins). These specify how the galaxy field responds to the underlying matter field. |
| [IA.c](IA.c), [header](IA.h) | Evaluate intrinsic-alignment amplitudes and their bin or redshift dependence. The angular calculation combines these amplitudes with the required spectra. |
| [pt_cfastpt.c](pt_cfastpt.c), [header](pt_cfastpt.h) | Build perturbative galaxy-bias and intrinsic-alignment tables through the [C FAST-PT engine](../cfastpt/). Upsample its results for repeated interpolation. |
| [halo_model/halo.c](halo_model/halo.c), [header](halo_model/halo.h) | Calculate halo abundance, bias, concentration, density profiles, halo occupation and the corresponding galaxy–matter and galaxy–galaxy terms. |
| [halo_model/halo_ia.c](halo_model/halo_ia.c), [header](halo_model/halo_ia.h) | Halo-model intrinsic alignment of [Fortuna et al.](https://arxiv.org/abs/2003.02700): the fraction of red central galaxies, which scales the large-scale alignment, and the one-halo alignment spectra of satellite galaxies. |
| [halo_model/halo_profile.c](halo_model/halo_profile.c), [header](halo_model/halo_profile.h) | Tabulate the smooth functions that give the Fourier transform of the truncated Navarro-Frenk-White (NFW) halo density profile, on a grid in the dimensionless $`k r_s`$ ($`r_s`$: the profile's scale radius). The halo model, `cluster_data_vector/` and the three-point covariance read it. The header holds the table and its readers; the `.c` file defines nothing of its own. |
| [halo_model/halo_shared.h](halo_model/halo_shared.h) | The declarations that only `halo.c` and `halo_ia.c` share: the collapse threshold and halo overdensity, the mass-function shape, the NFW table builder, the warm-up of the halo tables and the wavenumber spline helpers. No other file includes it. |
| [baryons.c](baryons.c), [header](baryons.h) | Load and interpolate baryonic power-ratio tables used to modify the matter spectrum. |
| [cosmo2D_scuts.c](cosmo2D_scuts.c), [header](cosmo2D_scuts.h) | Physical-scale-cut diagnostics: measure how spatial wavenumbers contribute to the cosmic-shear observables (the response function; the CMB-lensing–shear responses are in the [CMB-lensing module](cmb_data_vector/README.md)), and split the Fourier $`C_\ell^{gg}`$, $`C_\ell^{g\gamma}`$ and $`C_\ell^{\gamma\gamma}`$ and the real-space $`w(\theta)`$ into large-scale (IR, infrared) and small-scale (UV, ultraviolet) parts at a redshift-dependent wavenumber cut (the IR/UV split). [Both criteria](#physical-scale-cuts) are explained below. |

**Intrinsic alignment** is a correlation of galaxy shapes with their local
environment, in addition to gravitational lensing. The nonlinear alignment
model (NLA) and tidal alignment and tidal torquing model (TATT) supply
different contributions. [Blazek et al.](https://arxiv.org/abs/1708.09247)
describe the alignment expansion underlying TATT.

The perturbative terms require integrals coupling different spatial
modes. FAST-PT evaluates these using Fourier transforms of logarithmically
sampled spectra. `pt_cfastpt.c` connects that engine to the tables consumed
by CosmoLike. [McEwen et al.](https://arxiv.org/abs/1603.04826) explain the
FAST-PT method.

**Halo occupation** specifies how many central and satellite galaxies
occupy a halo of a given mass. `halo_model/halo.c` integrates that
population with halo profiles to predict galaxy statistics. Halo
abundance and bias use the cold-dark-matter-plus-baryon field, called
**cb**, including its mass variance. Total-matter variance is also
available for diagnostics.
The [neutrino and halo guide](../README.md#neutrinos) explains the field
choices, profile-mass convention and concentration prescription.

The folder `halo_model/` holds the halo model: the four `halo_model/`
entries of Table 5 and two notebook wrappers (Table 8). Halo-model
alignment has its own file, `halo_ia.c`, which reads the halo tables
through `halo_shared.h`. The cluster module and the three-point
covariance include the headers of the folder.

### Smoothing variances and the FFTLog endpoint slopes

Smoothing the density on radius $`R`$ gives

```math
\sigma^2(R)=\int d\ln k\,\Delta^2(k)W^2(kR),
\qquad \Delta^2(k)=\frac{k^3P(k)}{2\pi^2}.
```

The window $`W`$ specifies the smoothing: a spherical top-hat supplies
halo mass variances, while a Gaussian supplies quantities such as the
nonlinear radius where $`\sigma_G^2(R)=1`$. The shared engines in
`cosmo3D.c` evaluate these integrals with FFTLog. This calculation also
serves callers outside the three-point module.

FFTLog represents $`k^{-b}\Delta^2(k)`$ as periodic in $`\ln k`$, with
fixed bias $`b=0.8`$. The power-law continuation at either input endpoint
has the form $`\Delta^2(k)=Ak^s`$, where

```math
s=3+\frac{d\ln P}{d\ln k}
 \simeq 3+\frac{\ln P_{\rm right}-\ln P_{\rm left}}
 {\ln k_{\rm right}-\ln k_{\rm left}}.
```

The first two supplied k samples determine the low-k slope; the last two
determine the high-k slope ("left" and "right" name the two adjacent
samples at that end). Both are evaluated separately at each redshift
used to build the tables. The amplitude is
$`A=\Delta^2(k_{\rm end})/k_{\rm end}^{s}`$. Thus $`s`$ is measured from
the supplied spectrum and can change with cosmology and redshift. It is
neither the fixed FFTLog bias nor the primordial spectral index.

For example, $`P\propto k^{-2}`$ gives $`s=1`$: the weighted spectrum
grows as $`k^{0.2}`$ toward high k. Periodically repeating a growing
tail can contaminate the computed variance. The engine subtracts that
power law before the transform and restores its analytic smoothing
integral afterward. This leaves the supplied power and its extrapolation
unchanged.

Low-k subtraction applies when $`s_{\rm low}<b-10^{-10}`$; high-k
subtraction applies when $`s_{\rm high}\geq b-10^{-10}`$, which includes
the constant weighted tail $`s_{\rm high}=b`$. The shared tolerance
$`10^{-10}`$ keeps roundoff in a matched spectrum from selecting
inconsistent treatments in different rows. The Gaussian analytic term
requires $`s>0`$; the top-hat term requires $`0<s<4`$. Spectra whose
weighted tails already decay retain the ordinary path.

## Physical scale cuts <a name="physical-scale-cuts"></a>

On small spatial scales (large wavenumber $`k`$), nonlinear clustering,
baryonic feedback and galaxy-bias modeling make the predicted spectra
uncertain. A physical scale cut asks of each data point: how much of its
signal comes from wavenumbers above a chosen cut $`k_{\rm max}`$?
`cosmo2D_scuts.c` implements two criteria that answer this question.

The **response function** of
[Doux et al.](https://arxiv.org/abs/2011.06469) (eq. 17) serves the
shear and CMB-lensing–shear observables. For an observable $`X`$ (one
multipole of $`C_\ell^{\gamma\gamma}`$ or $`C_\ell^{\kappa\gamma}`$, or
one angular bin of $`\xi_\pm`$ or $`w_{\kappa\gamma}`$), it measures the
fraction of the total logarithmic response contributed by modes below
the cut:

```math
\mathrm{RF}(k_{\rm max})=
\frac{\displaystyle\int^{\ln k_{\rm max}}
\left|\frac{d\ln X}{d\ln k}\right| d\ln k}
{\displaystyle\int
\left|\frac{d\ln X}{d\ln k}\right| d\ln k}.
```

The derivative symbol here means a contribution density, not a slope of
a plotted curve. At fixed $`\ell`$ or $`\theta`$ the observable is a
wavenumber integral, $`X=\int I_X(k)\,d\ln k`$, each logarithmic
interval contributing the piece $`I_X(k)`$ of the projected signal. The
code tabulates the response $`r(k)=I_X(k)/X`$, where $`X`$ is the
**full, uncut** observable, computed once before any division:
$`d\ln X/d\ln k`$ abbreviates this $`r(k)`$.

Writing $`S(K)=\int_{k<K}\lvert I_X(k)\rvert\,d\ln k`$, the implemented
fraction is $`\mathrm{RF}(k_{\rm max})=S(k_{\rm max})/S(k_{\rm hi})`$
over the finite tabulated range (the fixed denominator $`X`$ cancels in
the ratio; RF is 0 below that range and 1 above it for a row whose
response is not identically zero). The absolute value is applied to the
density **before** integrating, so contributions of opposite sign cannot
cancel out of the fraction.

Two similar-looking objects must not be confused: the rate at which the
cut observable builds up is $`dX({<}K)/d\ln K=I_X(K)`$, while
$`d\ln X({<}K)/d\ln K=I_X(K)/X({<}K)`$ carries the moving cumulative in
its denominator; the code never divides by the cumulative.

A data point is kept when $`\mathrm{RF}\geq\alpha`$ (0.95 in that
paper), so at most the fraction $`1-\alpha`$ of its response comes from
beyond the cut. The derivative is tabulated through the Limber relation
$`k=(\ell+1/2)/f_K`$, and this criterion applies one $`k_{\rm max}`$ at
every redshift.

The **UV-fraction scale cut** of
[arXiv:2603.13031](https://arxiv.org/abs/2603.13031) (following
DeRose et al. 2025) serves the Fourier $`C_\ell^{gg}`$ (autos and
cross-bin pairs), $`C_\ell^{g\gamma}`$ and $`C_\ell^{\gamma\gamma}`$, and in
real space only the clustering autos $`w(\theta)`$. Real-space
$`\gamma_t`$ has neither criterion. Each spectrum is split into a
large-scale (IR) part sourced by trusted modes and a small-scale (UV) rest,

```math
C_\ell = C_\ell^{\rm IR} + C_\ell^{\rm UV},
```

where $`C_\ell^{\rm IR}`$ is computed with the three-dimensional power
spectrum multiplied by a step that keeps $`k\leq k_{\rm max}/D(z)`$, and
$`C_\ell^{\rm UV}`$ is the remainder. Here $`D(z)`$ is the linear growth
factor, normalized to $`D(0)=1`$, and $`k_{\rm max}`$ is quoted at
$`z=0`$ in $`h/\mathrm{Mpc}`$.

The $`1/D(z)`$ loosening of the cut with redshift is the adopted
prescription of the criterion, motivated by the growth of fluctuations:
they were smaller at earlier times, so nonlinearity sets in at larger
$`k`$. A band power (the spectrum averaged over one multipole band) is
kept while its untrusted fraction stays below a threshold $`\alpha`$:

```math
\frac{\left|C_\ell^{\rm UV}\right|}
{\left|C_\ell^{\rm UV}\right|+\left|C_\ell^{\rm IR}\right|}<\alpha,
```

with $`\alpha=0.05`$ as the baseline choice. Unlike the response
criterion, the absolute values here are taken **after** each part has
been integrated: contributions of opposite sign can still cancel inside
$`C_\ell^{\rm IR}`$ or inside $`C_\ell^{\rm UV}`$, so the fraction
measures the net split, not a bound on every individual mode.

Because the split is a step on the power spectrum itself, rather than a
construction on the Limber mode label, every projection can apply it,
though with different thresholds:

- the Limber integrals apply each line-of-sight node's own threshold
  $`k_{\rm max}/D(z)`$;
- the non-Limber engines window their FFTLog wavenumbers after the
  radial transforms, with one threshold per lens bin at the bin's mean
  redshift; a clustering cross pair uses the midpoint of its two bins'
  mean redshifts, and a galaxy–galaxy-lensing pair its lens bin's mean
  redshift.

The non-Limber engines use a mean redshift because, by then, the
radial integral has run and the integrand no longer carries a redshift
label.

This matters for thin lens bins. Their clustering signal retains power
from radial modes along the line of sight (modes the Limber
approximation drops), and the split counts the small-scale part of those
modes toward $`C_\ell^{\rm UV}`$ too. Including those radial modes
changes the UV fraction without a fixed ordering between the Limber and
non-Limber cuts, so each project measures the comparison for its own bin
layout.

For a fixed spectrum, the kept bands form a contiguous prefix in
$`\ell`$: the UV fraction grows toward finer angular scales, and every
band up to the first failing one is kept, later dips notwithstanding.

Raising $`k_{\rm max}`$ keeps a superset of the bands, enforced
conservatively where sign changes make the raw fraction non-monotonic.
The same two rules select the kept angular bins of $`w(\theta)`$, where
the trusted scales are the largest angles, so the kept bins form a
suffix in $`\theta`$.

The window exists only inside this diagnostic: once the mask is chosen,
the likelihood evaluates the full, unwindowed theory prediction for the
selected rows with their matching covariance. Nothing filters the
observed catalog.

The `cosmo2D_scuts_wrapper.cpp` exports expose both criteria to
notebooks: response-function tables for the shear observables, and the
full/IR parts, UV fractions and kept-bin masks of the Fourier clustering,
galaxy–galaxy-lensing and cosmic-shear spectra and of $`w(\theta)`$.

### The constant term of the one-loop clustering model <a name="white_noise_split"></a>

One subtlety arises where the split meets the one-loop galaxy bias
model of the clustering spectra (its parameters $`b_2`$ and $`b_{s^2}`$
are defined in the next section). Several of the one-loop operator
spectra approach constants at small wavenumber, so the raw loop sum
contains a scale-independent, shot-noise-like plateau at low $`k`$.

CosmoLike renormalizes the model by subtracting those $`k\to 0`$ limits
([Saito et al.](https://arxiv.org/abs/1405.1447)), which amounts to
adding to the raw sum the constant power

```math
P_{\rm wn}=-\frac{\sigma_4}{2}\,c_i\,c_j\,D^2(z_i)\,D^2(z_j),
\qquad c_i\equiv b_{2,i}+\tfrac{2}{3}\,b_{s^2,i},
\qquad \sigma_4=\int\frac{d^3q}{(2\pi)^3}\,P_{\rm lin}^2(q),
```

for bins $`i`$ and $`j`$, with one factor $`D^2`$ per galaxy field at the
redshift of its modes and $`q`$ the integration wavevector: the plateau
and $`P_{\rm wn}`$ cancel exactly as $`k\to 0`$. The sign of
$`P_{\rm wn}`$ follows $`-c_i c_j`$: negative for an auto spectrum,
where $`c_ic_j=c_i^2>0`$, but either sign for a cross pair whose two
bins have $`c_i`$ and $`c_j`$ of opposite sign.

The low-rank non-Limber engine of the next
section must project the raw, positive sum (its factorization takes a
square root) and restores $`P_{\rm wn}`$ through a Limber term. That
is exact without the window, because a constant power projects
identically with and without the Limber approximation: by the closure
relation of the spherical Bessel functions $`j_\ell`$,

```math
\int_0^{\infty} dk\,k^2\,j_\ell(k\chi_1)\,j_\ell(k\chi_2)
=\frac{\pi}{2\chi_1^2}\,\delta_D(\chi_1-\chi_2),
```

with $`\delta_D`$ the Dirac delta, the beyond-Limber double
line-of-sight integral of a constant collapses to the same local
integral Limber gives.

The window cuts the $`k`$ integral at $`K=k_{\rm max}/D`$ and breaks
this equality: the raw plateau, windowed inside the non-Limber
transform, keeps only the finite-$`k`$ fraction of its projection,
while the constant, windowed in the Limber term, keeps everything a
kept band's modes pass. The two pieces would no longer cancel, leaving
a spurious offset proportional to $`c_i c_j`$ in both parts of the split.

The code therefore re-projects the constant's IR part through the same
finite-$`k`$ kernel as the raw sum, using the closed form

```math
\int_0^{K} dk\,k^2\,j_\ell(k\chi_1)\,j_\ell(k\chi_2)
=K^2\,\frac{\chi_2\,j_\ell(K\chi_1)\,j_{\ell-1}(K\chi_2)
-\chi_1\,j_{\ell-1}(K\chi_1)\,j_\ell(K\chi_2)}{\chi_1^2-\chi_2^2}
```

(and its $`\chi_1=\chi_2`$ limit) on a radial grid, so the IR/UV split
treats the plateau and its subtraction consistently
(`C_gg_kwindow_white_noise_ells` in `nonlimber/cosmo2D_nonlimber_svd.c`).

## Galaxy clustering with thin lens bins <a name="thin_bins"></a>

A spectroscopic lens sample can be split into many narrow redshift bins.
Two features of the angular calculation exist for that regime, and both
are off unless a project turns them on: with both off, the prediction is
bit for bit the ordinary clustering calculation.

**Cross-bin pair spectra.** A photometric 3x2pt data vector usually
keeps only the clustering auto spectra $`C_\ell^{g_ig_i}`$. That is a
configured data-vector choice, reasonable when broad bins far apart in
redshift share little structure. Even bins with disjoint redshift
supports are not exactly uncorrelated: radial modes near a shared
boundary and lensing magnification couple them.

Thin bins share structure strongly: adjacent bins overlap through their
redshift tails, and bins of two different tracer samples can sit at the
same redshift. The measured data vector then also contains cross-bin
spectra $`C_\ell^{g_ig_j}`$ with $`i\neq j`$. A project installs its
measured pair list through `init_gg_cross_pairs`, in the order of its
data files, and the pair spectra become one block of the prediction.

The pairs carry the same galaxy model as the autos: linear bias $`b_1`$,
the one-loop quadratic and tidal biases $`b_2`$ and $`b_{s^2}`$ (in the
normalization
$`\delta_g=b_1\delta+\tfrac{b_2}{2}\delta^2+\tfrac{b_{s^2}}{2}s^2`$ of
[Saito et al.](https://arxiv.org/abs/1405.1447), with $`s^2`$ the squared
tidal field), magnification, redshift-space distortions and the
counterterm and selection term below.

**The redshift-space counterterm** $`\alpha_2`$ absorbs small-scale
velocity physics that the linear redshift-space mapping misses, one
value per lens bin. In the convention of
[Maus et al.](https://arxiv.org/abs/2404.07312), the observed
overdensity gains a term quadratic in wavenumber,

```math
\delta_{g}=\left(b_1+f\mu^2\right)\delta
+\tfrac12\,f\,\mu^2\,\alpha_2\,k^2\,\delta ,
```

with $`\delta`$ the linear matter density contrast, $`f`$ the linear
growth rate and $`\mu`$ the cosine between the wavevector and the line
of sight, so the galaxy power spectrum adds
$`(b_1+f\mu^2)\,f\,\alpha_2\,\mu^2 k^2 P_{\rm lin}`$.

A project's likelihood passes $`\alpha_2`$ in $`(\mathrm{Mpc}/h)^2`$ to
the setter `set_nuisance_bias_alpha2`, which stores $`\alpha_2/(c/H_0)^2`$ in
the nuisance structure of [structs.h](structs.h); `galpha2` in `bias.c`
returns that value. The term enters the clustering spectra only
(Fourier $`C_\ell^{gg}`$, autos and cross pairs, and $`w(\theta)`$), the
only data-vector spectra with a redshift-space row.

A nonzero $`\alpha_2`$ stops the run with an error where that row is
missing (halo-occupation galaxies). The covariance code in
[covariances/](covariances/README.md) also stops when $`\alpha_2\neq0`$
and its redshift-space term is on, because its spectra omit the
counterterm.

**Orientation-dependent selection** $`A_{\rm sel}`$, one dimensionless
value per lens bin, describes a selection that depends on galaxy
orientation, such as an aperture flux cut. Galaxy shapes align with the
tidal field, so such a cut keeps more galaxies where the tidal field
stretches them along the line of sight
([Hirata](https://arxiv.org/abs/0903.4929)). At leading order the
selected density gains

```math
\delta_g \to \delta_g + A_{\rm sel}\left(\mu^2-\tfrac{1}{3}\right)\delta ,
```

which acts like $`b_1\to b_1-A_{\rm sel}/3`$ and $`f\to f+A_{\rm sel}`$
in the linear redshift-space density; `gsel` in `bias.c` returns the
value. The term enters both legs of every clustering spectrum, autos and
cross pairs, in every engine.

A nonzero $`A_{\rm sel}`$ stops the run with an error in the paths that
do not model it (the galaxy–galaxy-lensing, CMB-lensing–galaxy and
cluster–galaxy spectra and the covariance), with halo-occupation
galaxies, with the nonlinear Kaiser terms below and with a nonzero
$`\alpha_2`$.

**Non-Limber engines for thin bins.** The standard non-Limber split of
[Fang et al.](https://arxiv.org/abs/1911.11947) (FKEM, after its authors
Fang, Krause, Eifler and MacCrann) projects a
separable linear spectrum exactly and hands everything nonlinear to a
Limber term. The Limber error shrinks with the width of the radial
kernel, so for very thin bins that hand-off stays inaccurate well past
the default switching multipole of 150. Two provisions address this
([non-Limber guide](nonlimber/README.md)):

- The switching multipole is settable per likelihood (`lmax_nonlimber`),
  and the FKEM path computes the installed cross pairs in the same
  transform run as the autos.
- The **low-rank engine** (likelihood keys `nonlimber_lowrank_gg`,
  `nonlimber_lowrank_rank`, `nonlimber_lowrank_lmax`) projects a
  finite-rank positive density reference beyond Limber below its own
  multipole cap `nonlimber_lowrank_lmax`, retaining the Limber
  residual described below; above the cap, and for a bin
  whose spectrum has already converged to Limber, the calculation
  returns to the Limber prediction.

  A singular value decomposition writes the square root of the one-loop
  galaxy spectrum as a short sum of separable terms,

  ```math
  \sqrt{P_g(k,z)}\simeq\sum_{r=1}^{n_{\rm rank}}T_r(k)\,Z_r(z),
  ```

  with $`T_r(k)`$ a wavenumber shape and $`Z_r(z)`$ a redshift weight.
  One FFTLog transform can project each term (a finite-rank
  representation, truncated at `nonlimber_lowrank_rank`), and the
  spectrum at two different redshifts is approximated by the geometric
  mean $`P_g(k;z_1,z_2)\simeq\sqrt{P_g(k,z_1)\,P_g(k,z_2)}`$.

  The factorized spectrum is a positive reference, not the physical
  model itself: the square root requires a positive $`P_g`$, so the
  decomposition uses the one-loop sum without its renormalization
  subtractions (with a small positive floor), and the subtracted
  constant is restored through a Limber term that projects it exactly
  (the [constant-power discussion](#white_noise_split) above).

  Schematically, a projected density block is $`N[G]+L[B-G]`$: the
  non-Limber operation $`N`$ projects the factorized geometric-mean
  reference $`G`$, and a Limber operation $`L`$ adds back the residual
  of the bilinear one-loop model $`B`$.

  The geometric mean reproduces a bin's own spectrum exactly at equal
  times. For a cross pair of two samples with different one-loop biases
  it is an approximation even at the same redshift ($`\sqrt{P_iP_j}`$ is
  not the bilinear cross spectrum), and the Limber residual term
  restores that difference, which is second order in the two bins' bias
  differences.

  At unequal times the geometric mean assumes the two
  tracer fields are fully correlated: the method's physical
  approximation and the reason it is off by default.

  Redshift-space distortions and magnification keep the FKEM treatment:
  the velocity field does not grow like the one-loop density, and the
  broad magnification kernel is where Limber is accurate.

**Nonlinear Kaiser terms** (likelihood key `nonlinear_kaiser`, setter
`set_nonlinear_kaiser_GG`; default 0). Thin bins resolve radial modes,
so their redshift-space terms stay large at every multipole, and the
linear velocity spectra of the Kaiser rows become the leading
perturbative approximation worth questioning.

With the flag on, the redshift-space rows of every non-Limber gg engine
carry the one-loop velocity spectra of standard perturbation theory
instead of their linear limits.

Writing $`\Theta=-\nabla\cdot\mathbf{v}/(aH)`$ for the velocity divergence
(linear part $`f\,\delta_{\rm L}`$, with $`f`$ the linear growth rate),
the engines use the one-loop $`P_{\delta\Theta}`$ and
$`P_{\Theta\Theta}`$ at unequal times, with both time orderings of the
propagator terms. Galaxies keep linear bias in these rows and the
redshift-space mapping stays linear.

The loop terms are exactly separable: fixed $`k`$-shapes times powers of
the growth factor per redshift leg (second-order kernels:
[Bernardeau et al.](https://arxiv.org/abs/astro-ph/0112551); closed-form
propagator integrals:
[Carlson, White & Padmanabhan](https://arxiv.org/abs/0905.0479)).

They therefore ride a few extra FFTLog rows per bin, with no
decomposition, and the Limber term subtracts their Limber limit. The
loops then cancel at high multipole exactly as the linear Kaiser terms
do, and the Limber term with the nonlinear matter spectrum, which takes
over the redshift-space rows at high multipole, is unchanged.

With the default 0 the rows keep their linear spectra and the prediction
is unchanged bit for bit. The cost of the flag is the extra rows per
bin. Each project that turns the flag on validates it for its own bin
layout in its tests.

The linear Kaiser rows follow Kaiser (1987, MNRAS 227, 1). The
lssty1xdesi project's nonlinear Kaiser note derives the one-loop velocity
spectra step by step.

Both engines refuse halo-occupation galaxies: the thin-bin machinery
models perturbative galaxies only. The nonlinear Kaiser flag refuses
them too, for the same reason.

## Shared numerical support

Table 6 lists the shared numerical sources.

**Table 6.** Shared numerical sources.

| Source and header | Responsibility |
| --- | --- |
| [basics.c](basics.c), [header](basics.h) | Numerical integration, interpolation, splines, padded array allocation and other shared helpers. |
| [structs.c](structs.c), [header](structs.h) | Cosmology, survey, nuisance and numerical state, including defaults, resets and table settings. It also holds the switches, the gg cross-pair list and the wavenumber window that the Limber and non-Limber engines share, with their getters and resets. |

Use the interface setters to change cosmology and nuisance parameters.
Those setters update the state used to decide which cached calculations
must be rebuilt. Changing a structure directly can leave a previously
computed table associated with the wrong inputs.

The fixed per-bin arrays of these structures hold `MAX_SIZE_ARRAYS`
entries (20 by default, defined in [structs.h](structs.h)). A project
whose tomography needs more bins (for example a spectroscopic sample
split into many thin bins) raises the constant at compile time from
its own `MakefileCosmolike` (`COMMON_FLAGS += -DMAX_SIZE_ARRAYS=80`).
Each project compiles its own copy of these sources, so the setting
never affects another project.

# C++ production interfaces <a name="interfaces"></a>

The `_interface` layer serves the normal Python likelihood and command-line
workflow. It prepares the C state, assembles the requested prediction and
evaluates the comparison with the supplied data. It calls the C physics
functions directly, without going through the notebook `_wrapper` API.
Table 7 lists its sources.

The cluster interface, `generic_interface_cluster.cpp`, is described in
the [cluster guide](cluster_data_vector/README.md#contract), and the
CMB-lensing interface, `generic_interface_cmb.cpp`, in the
[CMB-lensing guide](cmb_data_vector/README.md#contract).

Each physics source is named after the C file whose state its setters
fill. For example, `bias_interface.cpp` writes the bias parameters that
`bias.c` reads. A setter that changes a value also draws a fresh cache key,
so the C tables that depend on it rebuild ([cache ownership](#ownership)).

**Table 7.** Production-interface sources.

| Source and header | Responsibility |
| --- | --- |
| [generic_interface.cpp](generic_interface.cpp), [header](generic_interface.hpp) | The model setup (`initial_setup`, `validate_accuracy_boost`, the angular binning, the probe choice and the survey), the shear-calibration setter, the point-mass term, and the measurement side: the data-vector layout, the 3x2pt blocks, the supplied mask, data and text or packed `.npy` covariance (`IP`), $`\chi^2`$ and the baryon principal components. Its header includes every physics interface below. |
| [basics_interface.cpp](basics_interface.cpp), [header](basics_interface.hpp) | Helpers shared by every interface source: the table reader `read_table`, the cache-key generator `RandomNumber`, the guard that runs linear algebra on one thread, floating-point comparison and the shared log messages. |
| [cosmo3D_interface.cpp](cosmo3D_interface.cpp), [header](cosmo3D_interface.hpp) | Cosmological parameters, distances, growth, the linear, cold-matter (cb) and nonlinear power spectra, and the linear run mode. |
| [cosmo2D_interface.cpp](cosmo2D_interface.cpp), [header](cosmo2D_interface.hpp) | The Limber or non-Limber choice of clustering and galaxy–galaxy lensing (`init_adopt_limber_gg`, `init_adopt_limber_gs`) and the multipole and projection grids. |
| [pt_cfastpt_interface.cpp](pt_cfastpt_interface.cpp), [header](pt_cfastpt_interface.hpp) | The C-FAST-PT grids and their refinement, and the Python FAST-PT tables (`set_IA_PS`, `set_bias_PS`). |
| [bias_interface.cpp](bias_interface.cpp), [header](bias_interface.hpp) | The galaxy-bias model (`init_bias`), the halo-occupation switch (`init_include_HOD_GX`) and the bias nuisance setters, including magnification, the counterterm $`\alpha_2`$ and the selection $`A_\mathrm{sel}`$. |
| [IA_interface.cpp](IA_interface.cpp), [header](IA_interface.hpp) | The intrinsic-alignment model and its FAST-PT route (`init_IA_fastpt`, Python name `init_IA`), the alignment amplitudes (`set_nuisance_IA`), and the halo-model alignment switch. |
| [halo_model/halo_interface.cpp](halo_model/halo_interface.cpp), [header](halo_model/halo_interface.hpp) | The stored coarse halo mass-grid setting, the alignment-profile multipole cap and the halo accuracy boost. |
| [baryons_interface.cpp](baryons_interface.cpp), [header](baryons_interface.hpp) | The baryonic-feedback scenarios (`BaryonScenario`, `init_baryons_contamination`) and their principal components. |
| [redshift_spline_interface.cpp](redshift_spline_interface.cpp), [header](redshift_spline_interface.hpp) | The lens and source n(z) samples and files, the photo-z conventions, the histogram reconstruction and the tomographic pair lists (`init_ntomo_powerspectra`, `init_ggl_exclude`, `init_gg_cross_pairs`). |
| [nonlimber/cosmo2D_nonlimber_interface.cpp](nonlimber/cosmo2D_nonlimber_interface.cpp), [header](nonlimber/cosmo2D_nonlimber_interface.hpp) | The non-Limber controls ([non-Limber guide](nonlimber/README.md#controls)). |

Each Cocoa project has its own `interface/interface.cpp`. It uses
**pybind11**, the library that exposes C++ functions to Python, to register
the functions available in that project's compiled module. Its
`interface/MakefileCosmolike` selects the sources to compile.

```text
Project likelihood and YAML
    -> project's Python bindings
    -> generic_interface and the physics interface functions
    -> shared C calculations
    -> ordered, selected prediction and likelihood
```

The C++ layer handles the connection to the analysis. The C files own the
power-spectrum projections, halo integrals and angular transforms. The
same physical calculation is therefore available to both production runs
and notebook inspection.

# C++ wrappers for Python notebooks <a name="wrappers"></a>

The notebook wrappers use **Armadillo**, a C++ library for vectors,
matrices and three-dimensional arrays called cubes. Spectra, halo
quantities and intermediate calculations are exposed as arrays with
physical axes, such as multipole and redshift bin.

C++ is a thin connecting layer here. **pybind11** exposes the functions
to Python, and **CARMA** converts between Armadillo and NumPy arrays.
The wrappers arrange inputs and outputs around calls to the shared C
calculations. Their purpose is to support notebook experimentation.

Table 8 lists the wrapper sources and what each exposes; the
[cluster guide](cluster_data_vector/README.md#files) and the
[CMB-lensing guide](cmb_data_vector/README.md#files) list the wrappers of
their modules.

**Table 8.** Notebook-wrapper sources and what they expose.

| Source and header | Quantities available to inspect |
| --- | --- |
| [cosmo2D_wrapper.cpp](cosmo2D_wrapper.cpp), [header](cosmo2D_wrapper.hpp) | Angular spectra, real-space correlations, bin centers and tomographic pair maps. |
| [cosmo3D_wrapper.cpp](cosmo3D_wrapper.cpp), [header](cosmo3D_wrapper.hpp) | The linear growth factor and the linear and nonlinear matter power. |
| [pt_cfastpt_wrapper.cpp](pt_cfastpt_wrapper.cpp), [header](pt_cfastpt_wrapper.hpp) | Native IA, galaxy bias and Kaiser spectra at redshift zero, the two radial P13 kernels, and IA templates at one scale factor. |
| [bias_wrapper.cpp](bias_wrapper.cpp), [header](bias_wrapper.hpp) | The one-loop galaxy-bias templates of C-FAST-PT at one scale factor. |
| [halo_model/halo_wrapper.cpp](halo_model/halo_wrapper.cpp), [header](halo_model/halo_wrapper.hpp) | Galaxy-matter and galaxy-galaxy halo spectra (`p_gm_cpp`, `p_gg_cpp`) and HOD setters (`set_HOD_cpp`, `set_nuisance_hod_cpp`). |
| [halo_model/halo_ia_wrapper.cpp](halo_model/halo_ia_wrapper.cpp), [header](halo_model/halo_ia_wrapper.hpp) | Halo-model intrinsic alignment: the red-central fraction, the two-halo window and the one-halo alignment spectra, with scalar and array queries. |
| [cosmo2D_scuts_wrapper.cpp](cosmo2D_scuts_wrapper.cpp), [header](cosmo2D_scuts_wrapper.hpp) | [Scale-cut diagnostics](#physical-scale-cuts): wavenumber-response tables of the cosmic-shear observables, and the IR/UV split of the Fourier clustering, galaxy–galaxy-lensing and cosmic-shear spectra and of $`w(\theta)`$, with its UV fractions and kept-bin masks. |

For example, `ci.p_gm(k, a, ni)` is registered by the project, enters
`p_gm_cpp` in `halo_model/halo_wrapper.cpp`, and calls `p_gm` in
`halo_model/halo.c`.
Here `k` is wavenumber, `a` scale factor and `ni` the lens-bin index.
The `_cpp` suffix identifies the C++ adapter, rather than a second
galaxy–matter power model.

Read the matching wrapper header before interpreting an array. The
ordinary angular wrappers expose selected tomographic pairs; unused
entries in a rectangular output can be zero because no pair was selected.
Such a zero is not a computed covariance cross spectrum.

### Comparing C-FAST-PT with Python FAST-PT

Starting from the activated `Cocoa/` directory, run the following command
to compare the intrinsic alignment and galaxy bias terms before projection.

```bash
python projects/lsst_y1/tests/data_vector/print_fastpt_kernels.py \
  --k-min 0.001 --k-max 1 --n-print 8 --csv --plots
```

Use another survey's project directory to change the fiducial cosmology.
The script reads `EXAMPLE_EVALUATE1.yaml`, calls CAMB once and supplies
Python FAST-PT with the same linear power and output wavenumbers as the
native table. The diagnostic defaults to a grid fraction of 1.0, with
one convolution node per output node. Request `--internal-boost 0.5`
to compare a half-size convolution and its interpolation against the
full grid. The `--refinement` option multiplies
the output node count. These options apply only to this diagnostic.
The tables, residuals and plots go to
`projects/<project>/chains/print_fastpt_kernels/` unless you set
`--output-dir`. Each project's `tests/COMPARE_CFASTPT_FASTPT.ipynb`
walks through the same [shared calculation](../shared_test_units/fastpt_kernels.py).

Read the signed difference as C minus Python. Near a sign change,
dividing by the local value can magnify a small absolute error.
The summary therefore divides by the largest absolute Python value in
each band as well. A dash in the pointwise ratio and an empty CSV field
mark a value within 0.1% of the band peak around zero. The quadratic
galaxy-bias spectra are shown both raw and with their low-wavenumber
constants removed. The C calculation uses a fixed table for `P_d1p3`.
Python computes that term for each cosmology, so the test reports it
separately from the five dynamically computed bias spectra.

The table getters return independent NumPy copies at redshift zero,
with k in h/Mpc and power in (Mpc/h)³. The two template readers take
k in H₀/c, return power in (c/H₀)³ and scale the spectra by D(a)⁴.
The notebook checks that interpolation at z = 0.5. For this controlled
comparison both input tables use the same excluded upper k endpoint.
A likelihood that passes the last sampled k as its upper bound instead
uses a slightly different spacing. The existing projected data-vector
tests continue to check the full likelihood. DESI and DES 3PCF use only
the native template reader and still compare the z = 0 spectra to Python.

Use a fresh notebook kernel or a separate process. The diagnostic resets
the project state. A native table request can replace Python-installed
rows, so a later calculation with `IA_code = 1` must reinstall them with
`set_IA_PS` and `set_bias_PS`.

# Cluster observables <a name="clusters"></a>

The subdirectory [cluster_data_vector/](cluster_data_vector/README.md)
predicts the counts of galaxy clusters selected by observed richness, a
proxy for halo mass, and their correlations with galaxy positions (cg),
with each other (cc) and with background galaxy shapes (cs). Its
interface joins them with the galaxy and shear correlations of this page
in one data vector and evaluates its likelihood.

The DES cluster and DES Y6 projects compile the module. The
[cluster guide](cluster_data_vector/README.md) explains its physics, its
call order from Python and its tests.

# CMB-lensing observables <a name="cmb"></a>

Gravitational lensing deflects the light of the cosmic microwave
background (CMB). The lensing convergence $`\kappa`$ maps the projected
matter between us and a single source plane at $`z=1090`$.

The subdirectory [cmb_data_vector/](cmb_data_vector/README.md) predicts
the correlations of $`\kappa`$ with galaxy positions (gk) and galaxy
shapes (ks), and its auto spectrum (kk). Its interface appends these
three blocks after the 3x2pt blocks of this page.

The DES Y1 x Planck project compiles the module. The
[CMB-lensing guide](cmb_data_vector/README.md) explains its physics, its
call order from Python and how a project adds it.

# Why data vectors and covariances manage work differently <a name="ownership"></a>

The two calculations answer different questions. The **mean data vector**
predicts the measurements for a proposed cosmology and nuisance parameters.
The **covariance** describes how those measurements fluctuate together
across possible realizations of the survey.

In this workflow, a covariance is generated before inference and supplied
to the likelihood. **Covariance generation never runs inside MCMC.**
MCMC, or Markov chain Monte Carlo, explores parameter values by repeatedly
calling the likelihood. Those calls change the mean prediction while
using the same supplied covariance. Table 9 compares how the two
calculations manage work.

**Table 9.** How the data-vector and covariance calculations manage work.

| Design question | Data-vector calculation | Covariance generation |
| --- | --- | --- |
| What repeats? | Likelihood evaluations at proposed parameter values. | Many matrix blocks at one chosen model and survey configuration. |
| What is reused? | Tables whose dependencies did not change, and tables queried many times within an evaluation. | Spectra, halo quantities and projection operators shared by different blocks. |
| Who retains the main tables? | Often the C function, through a persistent cache. | The calling calculation, through explicit arrays and workspaces. |
| When are results released? | A cache can persist until replacement or process termination. | A calculation can release its workspace when assembly finishes. |
| Where is parallel work? | Independent table entries or predicted observables. | Independent table entries and complete covariance blocks. |

The two-point prediction reads one process-wide model. Its tables use
64-bit keys to detect changed inputs, and the cache tests check that
restoring the inputs restores the prediction. Covariance stages read the
same model, but the caller owns the work arrays for one assembly. The
[three-point bridge](3pcf/threepcf.c) turns selected inputs into
[immutable physical models](3pcf/README.md#state) that can coexist for
comparisons.

## A data-vector table remembers its last inputs

Suppose many angular-spectrum queries need the same three-dimensional
power table. Integrating the underlying model for every query would repeat
work. The function can build the table once, then interpolate it for each
requested wavenumber and redshift.

A local C variable declared `static` retains its value after the function
returns. This lets a function retain a table pointer and information about
the inputs used to fill that table. On a later call, it can decide whether
the stored values still apply.

For a dynamically allocated table, `static` preserves the **pointer**;
the allocation itself remains valid until it is freed. Declaring the
pointer `static` does not automatically fill the table, track its physics
dependencies, or free its memory. Those are explicit responsibilities of
the function that owns it.

The usual sequence is:

1. Check whether the required workspace exists and has the right shape.
2. Check whether the table's cosmology, nuisance or numerical inputs changed.
3. Rebuild the affected values when necessary.
4. Interpolate the table for the requested quantity.

These checks matter because different parameter changes affect different
calculations. A distance table need not change when only a galaxy-bias
parameter changes. A galaxy spectrum that depends on that bias does need
updating. Interface setters update the state used by these checks.

This usually retains the most recently built table; it does not store
every cosmology visited by a chain. When the cosmology changes, a rebuild
may be necessary. The new table still saves work because many queries
within that likelihood evaluation read it.

## A covariance shares a prepared set of inputs across blocks

A covariance contains many related calculations at the same model point.
For example, the covariance between two galaxy–shear spectra depends on
galaxy clustering and shear correlations as well as galaxy–shear spectra.
Several blocks can therefore need exactly the same field-pair spectra.

The covariance driver prepares those spectra once and retains the arrays
while it assembles the matrix. Gaussian assembly reads those shared
spectra. Super-sample covariance (SSC) and connected non-Gaussian (cNG)
assembly similarly reuse their halo responses,
trispectra and integration operators. A block does not need to discover
whether another block has already calculated its inputs.

```text
Choose one model, survey and accuracy configuration
    -> prepare common spectra, halo tables and projection operators
    -> retain them while calculating all requested matrix blocks
    -> assemble and save Gaussian, SSC, cNG and total matrices
    -> release temporary workspaces

Later, start MCMC
    -> read the saved covariance during likelihood setup
    -> reuse it while repeatedly calculating the mean data vector
```

**Ownership** means responsibility for an array's lifetime: who creates
it, keeps it available and eventually releases it. An assembly function
can borrow an input array during a call without owning it. It must finish
using that array before its owner releases the storage.

Explicit inputs also help notebook work. A student can inspect a supplied
spectrum or operator and then examine the covariance it produces. The
notebook wrapper exposes these quantities as Python arrays; the production
interface supplies inputs directly to the same C calculations. Neither
C++ layer needs its own implementation of the physics.

The caller can reuse a retained operator in a separate calculation when
its bin edges, multipole range and numerical settings are unchanged.
Spectra require more: the cosmology, catalog selections and relevant
nuisance settings must also agree. Explicit ownership makes these
dependencies visible, but does not check them automatically.

## Why this helps OpenMP

OpenMP workers share a process's memory. A function-local `static` table
is normally shared by all those workers; each worker does not receive its
own private copy merely because the variable is declared inside a function.

Reading a completed shared table is straightforward. Building or replacing
that table while another worker reads it requires coordination. Two
workers entering a lazy first-call builder together can otherwise write
the same storage or observe an unfinished result.

The covariance workflow prepares shared inputs before the block loops.
Workers then read those inputs, use their own temporary buffers and write
separate output blocks. Keeping a complete sum on one worker also avoids
changing its addition order when the number of workers changes.

This is not a claim that covariance code is independent of all persistent
state. It reads initialized cosmology and survey state, and some shared
data-vector readers have their own caches. Those readers must be prepared
before parallel work that relies on them. The same care is needed when
making FFTW plans: plan construction is serial, and workers execute with
their own buffers.

## Choosing the lifetime that matches the calculation

Persistent caching pays when later calls reuse a result enough to justify
retaining its memory and maintaining its dependency checks. This is common
in repeated likelihood work. A separately generated covariance can instead
reuse its inputs throughout one assembly and release large arrays when
that calculation ends.

The tradeoff appears when separate covariance runs repeat the same setup.
An explicit workspace can be retained by the caller, or a measured need
may justify a small persistent cache. Neither approach is intrinsically
faster: speed comes from avoiding repeated work, organizing memory and
distributing independent calculations effectively.

The `static` keyword also appears on helper **functions**. There it limits
the function's visibility to its source file; it does not create a cache.
Likewise, OpenMP's `schedule(static)` assigns loop iterations to workers;
it says nothing about whether an array persists between function calls.

Keep these lifetime choices separate from numerical accuracy. The
data-vector and covariance calculations can use the same physical readers
while owning different grids, interpolation tables and integration rules.
A converged mean prediction does not establish a converged covariance.

# Running an example and its tests <a name="running"></a>

We assume Cocoa and LSST Y1 are installed, users have run
`conda activate cocoa`, and Bash is open in `cocoa/Cocoa`. These shared
sources are compiled through the project, not as a standalone program.

**Step :one:**: activate Cocoa's private Python environment.

    source start_cocoa.sh

**Step :two:**: select the number of OpenMP cores (below, we set it to 8).

- Linux

      export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
      export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
      export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
      export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
      export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :three:**: enable and compile the LSST Y1 data-vector interface.

    unset IGNORE_COSMOLIKE_LSST_Y1_CODE
    source ./projects/lsst_y1/scripts/compile_lsst_y1.sh

**Step :four:**: evaluate the cosmic-shear likelihood at the YAML cosmology.

    cobaya-run ./projects/lsst_y1/EXAMPLE_EVALUATE1.yaml

**Step :five:**: run the separate data-vector tests.

    python -m pytest ./projects/lsst_y1/tests/data_vector

The project's YAML and dataset choose the model, numerical settings,
binning, data, covariance and scale cuts. Other projects supply their own
examples and tests; see the Cocoa project guide (`Cocoa/projects/README.md` in Cocoa).
The [notebook instructions](../README.md#notebooks) show how to inspect
intermediate predictions interactively.

# Appendices about units and cached calculations <a name="appendix"></a>

## FAQ: Which units and array axes matter? <a name="units"></a>

The cosmology setter converts astronomical input units to the units used
by the C calculations. A direct halo or spectrum query can instead expect
those internal units. The wrapper header specifies which convention its
arguments use. Table 10 lists the conventions to check.

**Table 10.** Unit and axis conventions to check.

| Quantity | Convention to check |
| --- | --- |
| Redshift and time | $`z`$ is redshift; $`a=1/(1+z)`$ is scale factor. They are different arguments. |
| Comoving distance | Core distance functions return lengths in units of $`c/H_0`$; the supplied distance table is in $`\mathrm{Mpc}/h`$. |
| Wavenumber | Core power/halo calls use $`(c/H_0)^{-1}`$; scale-response notebook wrappers use $`h/\mathrm{Mpc}`$. |
| Power | Cosmology tables contain natural logarithms of power in $`(\mathrm{Mpc}/h)^3`$; core power readers return power in $`(c/H_0)^3`$. |
| Counterterm $`\alpha_2`$ | The setter takes $`(\mathrm{Mpc}/h)^2`$; the C code stores $`\alpha_2/(c/H_0)^2`$. |
| Mass | Halo queries use $`M_\odot/h`$; `lnM` means its natural logarithm. |
| Angle | Core integrations use radians; the real-space bin-center notebook helper returns arcminutes. |
| Bin index | C and Python indices start at zero. Tomographic pair indices use the project's pair maps. |

Here $`h=H_0/(100\,\mathrm{km}\,\mathrm{s}^{-1}\,\mathrm{Mpc}^{-1})`$,
and $`c/H_0=2997.92458\,\mathrm{Mpc}/h`$. Multiply a wavenumber in
$`h/\mathrm{Mpc}`$ by 2997.92458 before passing it to a core halo-power
query. The [input-table guide](../README.md#units) also explains flattening
order and the separate growth grid.

## FAQ: How are expensive calculations reused? <a name="numerics"></a>

Many calls read a cached table: an expensive calculation is performed
when its inputs change, then reused for many queries. For example,
`halo_model/halo.c` integrates over halo mass to build spectra on
scale-factor and wavenumber grids. Later calls interpolate those
spectra. A first call can include work that later calls reuse.

Several builders evaluate a coarse set of samples, use cubic splines to
fill a denser table, and use linear interpolation for repeated reads.
`pt_cfastpt.c` uses this separation to avoid performing a larger FFTLog
calculation solely to obtain more output samples. Increasing the dense
table alone cannot recover structure absent from the coarse samples.

**OpenMP** distributes independent work among CPU threads. **SIMD**
performs the same arithmetic on several values in one instruction;
**SIMDe** provides portable forms of those vector operations. They address
different levels of parallelism and are used together in the C code.
FFTW transform plans are prepared serially and reused with worker buffers.
Keep [one active two-point model per process](../README.md#model-state).
Use separate MPI ranks for independent chains and OpenMP within a rank.

The project YAML controls table resolution, integration accuracy and
non-Limber sampling. Keep its tested base settings when varying the global
accuracy boost; a larger interpolation table does not by itself establish
convergence of an angular transform or physical model. See the
[accuracy and parallelism guide](../README.md#numerics) for the supported
build modes and the division between OpenMP and Python process scheduling.

# Appendices about the covariance code <a name="appendix_covariance"></a>

## FAQ: Where do covariance calculations belong? <a name="covariances"></a>

The files described above optimize the mean prediction and its likelihood
evaluation. `covariances/` owns covariance-specific integrations, tables
and field-pair requirements. Its [README](covariances/README.md) explains
Gaussian, super-sample and connected non-Gaussian terms.

A likelihood can read and invert a supplied covariance even when covariance
generation is omitted from the build. Conversely, a covariance calculation
can require crossed redshift-bin spectra that are absent from the measured
data vector. Keep those additional calculations in `covariances/`, with
their own numerical settings.

## FAQ: Where are the Gaussian covariance spectra computed? <a name="gaussian_boundary"></a>

The covariance source directory owns its all-pairs non-Limber gg/gs
calculation, `nonlimber_spectra_cov` in
[spectra_cov.c](covariances/spectra_cov.c), which uses the
spherical-Bessel FFTLog engine of the same file. Its FFTW plans are
constructed serially and reused with workers' separate arrays, following
the new-array execution strategy explained above.

`tatt_spectra_cov`, also in [spectra_cov.c](covariances/spectra_cov.c),
supplies the higher-order TATT E/B terms.
It reads the same IA amplitudes and dense FAST-PT tables as the data-vector
sector, but integrates every field cross pair on covariance-owned radial
grids. The shared C Gaussian assembler handles the B-mode signs and noise.

Covariance needs add no cross-bin function to the data-vector C files;
the [gg cross-bin pair spectra](#thin_bins) of thin-bin analyses are
part of the measured data vector, with their own covariance
requirements, not a covariance-only calculation.

Both production interfaces and Armadillo notebook wrappers call these C
routines. Project YAMLs select Gaussian non-Limber and IA independently
of numerical boosts. SSC and cNG keep their existing Limber model, in which
shapes carry lensing only (zero intrinsic alignment) and galaxies carry
linear bias; the spectra entering
their survey-mean normalization response also stay Limber. See the
[covariance physics guide](covariances/README.md) for equations and scope.
