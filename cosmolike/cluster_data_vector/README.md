# Galaxy clusters: counts, clustering and lensing

## Table of contents

1. [What does this directory compute?](#overview)
2. [Which file computes each stage?](#files)
3. [From halos to clusters selected by richness](#selection)
4. [Abundance, bias and profile of a richness bin](#halo_tables)
5. [Cluster redshifts and the expected counts](#counts)
6. [The three cluster correlations](#correlations)
7. [Limber and non-Limber projections](#projection)
8. [The joint data vector](#data_vector)
9. [Localizing cluster lensing: the Y transform](#ytransform)
10. [How Python calls the module](#contract)
11. [How the module relates to the core](#core)
12. [Which projects compile the module?](#projects)
13. [The cluster covariance](#covariance)
14. [How is the module tested?](#tests)
15. [References](#references)

Paths beginning with `interface/`, `likelihood/` or `tests/` refer to the
DES cluster project (`Cocoa/projects/des_cluster/` of an installed Cocoa
checkout) unless the text names the DES Y6 project. Links to C and C++
files point inside this core repository.

## What does this directory compute? <a name="overview"></a>

A galaxy cluster is one of the most massive dark-matter halos, a bound
clump of dark matter that hosts many galaxies. Optical surveys find
clusters as concentrations of galaxies and count their member galaxies.
That count, the **richness** $`\lambda`$, grows with the halo mass $`M`$,
so it serves as an observed proxy for a mass that is not measured
directly.

This directory predicts the cluster measurements of a joint analysis
that combines clusters with galaxy clustering and weak lensing. The
analysis sorts clusters into bins of photometric redshift (a redshift
estimated from colors) and of observed richness. Table 1 lists the four
statistics computed for each bin.

**Table 1.** The cluster statistics, their physical question and the C
function that computes each.

| Statistic | Physical question | Symbol | C function |
| --- | --- | --- | --- |
| Cluster counts (N) | How many clusters fall in each redshift and richness bin? | $`N_{i\alpha}`$ | `N_cluster_tomo` |
| Cluster–galaxy clustering (cg) | How often do galaxies sit near clusters? | $`w_{cg}(\theta)`$ | `w_cg_tomo` |
| Cluster–cluster clustering (cc) | How often do clusters sit near other clusters? | $`w_{cc}(\theta)`$ | `w_cc_tomo` |
| Cluster lensing (cs) | How are background galaxy shapes distorted around clusters? | $`\gamma_t(\theta)`$ | `w_gammat_cluster_tomo` |

Here $`i`$ labels a cluster redshift bin, $`\alpha`$ an observed-richness
bin and $`\theta`$ the angular separation; the code calls the two bin
indices `ni` and `nl`. The letters follow the core's convention: c is a
cluster position, g a galaxy position and s a galaxy shape (shear).

Together with the cosmic shear (ss), galaxy–galaxy lensing (gs) and
galaxy clustering (gg) of the core, these statistics form the seven
blocks of the [joint data vector](#data_vector).

The model is that of the DES Y6 cluster methods paper
([arXiv:2503.13631](https://arxiv.org/abs/2503.13631)); model switches
recover the DES Y1 choices
([arXiv:2008.10757](https://arxiv.org/abs/2008.10757)). The equation
numbers in the source comments refer to the Y6 paper.

The module works in the core's units: comoving distance $`\chi`$ in
$`c/H_0`$, wavenumber $`k`$ in $`(c/H_0)^{-1}`$, number densities in
$`(c/H_0)^{-3}`$ and survey area in deg². Halo masses are in
$`M_\odot/h`$ and use the $`M_{200m}`$ definition: the mass inside the
radius where the mean density is 200 times the mean matter density.

## Which file computes each stage? <a name="files"></a>

Five C files compute the physics and three C++ files connect it to
Python. Each source has a header of the same name; Table 2 lists every
pair.

**Table 2.** The sources of this directory and what each computes.

| Source and header | What it computes |
| --- | --- |
| [structs_cluster.c](./structs_cluster.c), [header](./structs_cluster.h) | The global `cluster` struct that holds every piece of cluster state: model switches, probe flags, richness bins, the selection-kernel table, the optional area table, pair counts, nuisance parameters and cache keys. `reset_cluster_struct` restores the defaults. |
| [halo_cluster.c](./halo_cluster.c), [header](./halo_cluster.h) | The probability that a halo lands in a richness bin, and the tables of the number density $`n_\alpha`$, linear bias $`b_\alpha`$ and one-halo cluster–matter power $`P^{\mathrm{1h}}_\alpha`$ of each richness bin. `cluster_warmup` builds every lazily filled cluster table on the calling thread. |
| [redshift_spline_cluster.c](./redshift_spline_cluster.c), [header](./redshift_spline_cluster.h) | The selection kernel $`\langle\phi_i\vert z\rangle`$ on a fine redshift grid, the normalized cluster redshift distribution, its lensing efficiency, the integration limits and nominal bin midpoints, and the pair maps of the cs, cg and cc blocks. |
| [radial_weights_cluster.c](./radial_weights_cluster.c), [header](./radial_weights_cluster.h) | The cluster density kernel $`W_c`$ and the cluster magnification kernel $`W_{\mathrm{mag},c}`$ per unit comoving distance. |
| [cosmo2D_cluster.c](./cosmo2D_cluster.c), [header](./cosmo2D_cluster.h) | The Limber spectra $`C^{cs}_\ell`$, $`C^{cc}_\ell`$ and $`C^{cg}_\ell`$, the non-Limber $`w_{cc}`$ and $`w_{cg}`$ with redshift-space distortions, the real-space Legendre sums and the expected counts. |
| [generic_interface_cluster.cpp](./generic_interface_cluster.cpp), [header](./generic_interface_cluster.hpp) | The production interface: setters of the `cluster` struct, the probe combinations, the cluster blocks of the joint vector (`append_cluster_blocks`, `fill_cluster_blocks`, `calibrate_cluster_blocks`), the Y-transform matrix and the selection-bias factor. The core class `IP` holds the mask, data and covariance and returns $`\chi^2`$. |
| [cosmo2D_wrapper_cluster.cpp](./cosmo2D_wrapper_cluster.cpp), [header](./cosmo2D_wrapper_cluster.hpp) | Notebook arrays of the counts, spectra and correlations indexed by the bins, cluster lensing before (`w_gammat_cluster_tomo`) and after (`w_sigma_cluster_tomo`) the data-vector factors, and the pair lists. |
| [halo_wrapper_cluster.cpp](./halo_wrapper_cluster.cpp), [header](./halo_wrapper_cluster.hpp) | Notebook versions, one value or whole arrays, of the richness probability, number density, bias, one-halo power, selection kernel, redshift distribution, lensing efficiency and radial kernels. |

The notebook wrappers pass the core's units through unconverted. An
output with four physical axes, such as (angular bin, richness bin,
cluster bin, source bin), is a Fortran-ordered NumPy array, because an
Armadillo cube has only three axes. Each wrapper header lists the axes
of its arrays; read it before interpreting an array.

## From halos to clusters selected by richness <a name="selection"></a>

The model starts from the population of dark-matter halos and asks how
many of them, and which, end up in each observed richness bin. Three
ingredients enter: how many halos there are, how richness scatters at
fixed mass, and how halos trace the matter field.

**Halo abundance.** The halo mass function $`dn/d\ln M`$ is the comoving
number density of halos per unit $`\ln M`$. The code writes it through
the peak height $`\nu=\delta_c/\sigma(M,a)`$, where $`a`$ is the scale
factor, $`\sigma(M,a)`$ the rms linear density fluctuation smoothed on the
scale that encloses mass $`M`$, and $`\delta_c=1.686`$ the linear collapse
threshold:

```math
\frac{dn}{d\ln M}=\frac{\bar\rho}{M}\,\nu f(\nu)\,\frac{d\ln\nu}{d\ln M}.
```

The multiplicity $`f(\nu)`$ is the fit of
[Tinker et al. 2010](https://arxiv.org/abs/1001.3162). By default its
amplitude is 0.368 at every redshift, the convention of the DES cluster
analyses. `init_cluster_hmf_alpha_mode(1)` selects instead the amplitude
that satisfies $`\int b_h f\,d\nu=1`$ at each redshift, the convention of
`halo_model/halo.c` (here $`b_h`$ is the halo bias defined below).

With massive neutrinos, $`\sigma`$ and the density $`\bar\rho`$ above
refer to cold dark matter plus baryons, because neutrinos stream out of
halos. The $`M_{200m}`$ radius and the lensing window use the total
matter density $`\bar\rho_m`$. The mass integrals run from $`10^{12}`$ to
$`10^{16}\,M_\odot/h`$ (`cluster.m`).

**Mass–observable relation (MOR).** At fixed mass and redshift, $`\ln\lambda`$
is Gaussian (richness is lognormal) with mean and variance

```math
\mu\equiv\langle\ln\lambda\,|\,M,z\rangle=\ln\lambda_0+A_\lambda\ln\frac{M}{M_\mathrm{piv}}+B_\lambda\ln\frac{1+z}{1+z_\mathrm{piv}},
\qquad
\sigma^2_{\ln\lambda}=\sigma_\mathrm{int}^2+\frac{e^{\mu}-1}{e^{2\mu}}.
```

Here $`\ln\lambda_0`$ is the mean log richness at the pivots, $`A_\lambda`$
and $`B_\lambda`$ are its slopes in mass and redshift, and
$`\sigma_\mathrm{int}`$ is the intrinsic scatter. The second variance
term is the Poisson scatter of a count of member galaxies; the code adds
it only when $`\mu>0`$.

The pivots default to $`M_\mathrm{piv}=5\times10^{14}\,M_\odot/h`$ and
$`1+z_\mathrm{piv}=1.45`$. The pivot mass is not printed in the DES
papers: it is the value of the **lighthouse** code, the reference
implementation that the DES cluster analyses ran, which the comments of
this module name wherever a convention or default (such as the pivot or
the data-vector ordering) follows it or differs from it.
`set_nuisance_cluster_mor` takes the four
parameters in the order
$`\{\ln\lambda_0, A_\lambda, \sigma_\mathrm{int}, B_\lambda\}`$.

The probability that a halo lands in richness bin $`\alpha`$, the
interval $`[\lambda_\mathrm{min},\lambda_\mathrm{max})`$, is a difference
of error functions:

```math
P(\alpha\,|\,M,z)=\tfrac12\left[\mathrm{erf}(x_\mathrm{max})-\mathrm{erf}(x_\mathrm{min})\right],
\qquad
x=\frac{\ln\lambda_\mathrm{edge}-\mu}{\sqrt2\,\sigma_{\ln\lambda}}.
```

## Abundance, bias and profile of a richness bin <a name="halo_tables"></a>

Weighting the mass function with $`P(\alpha|M,z)`$ gives the three
tables of `halo_cluster.c`:

```math
n_\alpha(z)=\int d\ln M\,\frac{dn}{d\ln M}\,P(\alpha|M,z),
\qquad
b_\alpha(z)=\frac{1}{n_\alpha}\int d\ln M\,\frac{dn}{d\ln M}\,P(\alpha|M,z)\,b_h(M,z),
```

```math
P^{\mathrm{1h}}_\alpha(k,z)=\frac{1}{n_\alpha}\int d\ln M\,\frac{dn}{d\ln M}\,P(\alpha|M,z)\,\frac{M}{\bar\rho_m}\,u(k|M,z).
```

The halo bias $`b_h`$ is the large-scale ratio of halo to matter
fluctuations, from Tinker et al. 2010. The profile $`u(k|M,z)`$ is the
Fourier transform of the Navarro–Frenk–White (NFW) density profile
truncated at $`r_{200m}`$ and normalized to $`u\to1`$ at $`k\to0`$. Its
concentration comes from
[Bhattacharya et al. 2013](https://arxiv.org/abs/1112.5479).

The bias sets the two-halo terms below: matter and other halos correlated
with the cluster on large scales. The one-halo power
$`P^{\mathrm{1h}}_\alpha`$ is the matter profile of the cluster's own
halo; it enters cluster lensing only.

**Mass-dependent selection bias (Y1 model).** With `selection_model = 1`
the bias integrand gains the factor
$`S=b_{s0}\,(M/M_\mathrm{piv})^{b_{s1}}\,[(1+z)/(1+z_\mathrm{piv})]^{b_{s2}}`$.
The default Y6 model applies a scale-dependent factor to the data vector
instead ([The joint data vector](#data_vector)).

The notebook functions
`prob_richness_bin_given_m`, `ncl_richness`, `bcl_richness` and
`pcm_1h_richness` return $`P`$, $`n_\alpha`$, $`b_\alpha`$ and
$`P^{\mathrm{1h}}_\alpha`$.

## Cluster redshifts and the expected counts <a name="counts"></a>

A cluster's photometric redshift $`z_\lambda`$ scatters around its true
redshift $`z`$. The **selection kernel** $`\langle\phi_i|z\rangle`$ is the
probability that a cluster at true redshift $`z`$ has $`z_\lambda`$
inside bin $`i`$. A project supplies it as a table through
`set_cluster_zdist`: column 0 holds $`z`$ and column $`i+1`$ the kernel of
bin $`i`$. The same call supplies the nominal $`z_\lambda`$ edges of each
bin.

The code reads the table by linear interpolation. Its values are
probabilities, not histogram densities, so they need not integrate to
one. The argument `zmid_convention` says what the $`z`$ column means:
the sample points themselves (1, the default) or the left edges of
cells whose values belong at the cell centers (0).

**Redshift distribution.** The kernel times the comoving volume element
gives the true-redshift distribution of the clusters of bin $`i`$,
normalized to unit integral over $`z`$:

```math
n_i(z)\propto\frac{dV}{dz\,d\Omega}\,\langle\phi_i|z\rangle,
\qquad
\frac{dV}{dz\,d\Omega}=\frac{\chi^2}{H(z)/H_0},
```

with $`H`$ the Hubble rate and distances in $`c/H_0`$; the cluster
kernels and counts use this flat-space volume element. This volume
kernel is the default (`kernel_mode = 0`). The abundance kernel
(`kernel_mode = 1`) also multiplies by $`n_\alpha(z)`$, so each richness
bin gets its own distribution.

**Expected counts.** The number of clusters in redshift bin $`i`$ and
richness bin $`\alpha`$ integrates the selected density over the volume
the bin sees:

```math
N_{i\alpha}=\int dz\;\Omega_s(z)\,\frac{dV}{dz\,d\Omega}\,\langle\phi_i|z\rangle\,n_\alpha(z),
```

where $`\Omega_s`$ is the survey solid angle. By default it is the
constant survey area of `init_survey_parameters`. A volume-limited
cluster sample loses the shallow parts of the footprint at high redshift,
so `set_cluster_area` can supply a table of area against redshift; only
the counts read it. **Cardinal** names the simulation whose cluster
tables the DES comparison runs use (selection kernels on a 0.01 redshift
grid and the falling area); the code comments quote Cardinal numbers for
the area loss and for the non-Limber benchmark. The counts carry no
selection-bias or calibration factor.

**Radial weights.** The angular statistics project the clusters along
the line of sight with two kernels per unit comoving distance:

```math
W_c(\chi)=n_i(z)\,\frac{dz}{d\chi},
\qquad
W_{\mathrm{mag},c}(\chi)=\frac{3}{2}\,\Omega_m\,\frac{f_K(\chi)}{a}\,g_c(\chi).
```

Here $`f_K`$ is the comoving angular-diameter distance, $`\Omega_m`$ the
matter density parameter and $`g_c`$ the lensing efficiency of the
cluster distribution: the average over the clusters behind $`\chi`$, at
distance $`\chi'`$, of the flat-space ratio $`(\chi'-\chi)/\chi'`$. The
magnification kernel is nonzero over the whole foreground of the bin,
not only inside it.

The notebook functions `phi_cluster`, `nz_cluster`, `g_cluster`,
`W_cluster`, `W_mag_cluster` and `N_cluster_tomo` return these
quantities; `zmid_cluster`, `amin_cluster` and `amax_cluster` return the
nominal bin midpoint and the scale-factor limits of the kernel support.

## The three cluster correlations <a name="correlations"></a>

In the Limber approximation a three-dimensional power spectrum
$`P(k,z)`$ projects onto the angular power at multipole $`\ell`$ through
the single wavenumber $`k=(\ell+1/2)/f_K(\chi)`$:

```math
C^{XY}_\ell=\int d\chi\,\frac{W_X(\chi)\,W_Y(\chi)}{f_K^2(\chi)}\,P\!\left(\frac{\ell+1/2}{f_K(\chi)},\,z(\chi)\right).
```

Each field X or Y is a weighted sum of radial kernels. The cluster field
of redshift bin $`i`$ and richness bin $`\alpha`$ is its biased density
plus its magnification:

```math
W^{c}_{i\alpha}=b_\alpha\,W_c+C_c\,W_{\mathrm{mag},c}.
```

Magnification arises because foreground matter lenses the cluster sample
and changes how many clusters are seen behind it. The coefficient
$`C_c`$ is the `magnification` argument of `init_cluster_model`: $`-2`$
by default, the geometric dilution of a sample without a flux limit, and
0 switches the term off.

The three correlations differ in their second leg, and all three use
the nonlinear matter power $`P_\mathrm{NL}`$ of the core:

- **cg.** The galaxy leg is the lens-bin field of the core,
  $`b_1W_\mathrm{gal}+b_\mathrm{mag}W_\mathrm{mag}`$, with linear galaxy
  bias $`b_1`$ and galaxy magnification coefficient $`b_\mathrm{mag}`$.
  Each cluster bin pairs with at most one lens bin, chosen by
  `init_cluster_pairs`.
- **cc.** Both legs are clusters of the same redshift bin, for every
  richness pair $`\alpha\le\beta`$.
- **cs.** The shape leg is the lensing efficiency $`W_\kappa`$ of a
  source bin. Cluster lensing adds a one-halo term, the cluster's own
  halo profile, to the two-halo term:

```math
C^{cs}_\ell=\int d\chi\,\frac{1}{f_K^2}\Big\{\big[W_\kappa-A_1W_s\big]\,W^{c}_{i\alpha}\,P_\mathrm{NL}+W_\kappa\,W_c\,P^{\mathrm{1h}}_\alpha\Big\}.
```

The term $`A_1W_s`$ is the intrinsic alignment of the sources: galaxies
physically aligned with the tidal field around the cluster mimic part of
the shear. It is the nonlinear alignment (NLA) term, with amplitude
$`A_1`$ and source-bin kernel $`W_s`$ built as in the
galaxy–galaxy-lensing code of `cosmo2D.c`. The argument `include_ia` of
`init_cluster_model` selects it:

- 0: no alignment term.
- 1 (default): the A1 term, and the run stops if the galaxy model is a
  tidal-alignment-and-torquing (TATT) model with a nonzero $`A_2`$ or
  $`b_\mathrm{TA}`$, which this term cannot represent.
- 2: the A1 term even when the galaxy spectra use TATT.

The one-halo term carries no bias, magnification or alignment. As in
`cosmo2D.c`, magnification terms carry the curved-sky factor
$`\ell(\ell+1)/(\ell+1/2)^2`$ and cluster lensing the spin-2 factor
$`\sqrt{(\ell-1)\ell(\ell+1)(\ell+2)}/(\ell+1/2)^2`$
([Chisari et al. 2019](https://arxiv.org/abs/1812.05995)); both tend to
one at high $`\ell`$.

**Real space.** The angular correlations are full-sky Legendre sums over
$`\ell`$, averaged over each angular bin. They use the kernels and the
angular binning of the galaxy correlations `w_gg_tomo` and
`w_gammat_tomo`: Legendre polynomials for the spin-0 $`w_{cc}`$ and
$`w_{cg}`$, associated Legendre functions $`P_\ell^2`$ for the spin-2
cluster lensing.

## Limber and non-Limber projections <a name="projection"></a>

Limber's single wavenumber replaces the spherical Bessel functions
$`j_\ell(k\chi)`$ of the exact projection. It is accurate when the radial
kernels are broad compared with the transverse scale. Cluster redshift
bins are narrow and the angular bins reach large separations, so at low
multipoles $`w_{cc}`$ and $`w_{cg}`$ can need the exact projection.

`init_cluster_adopt_limber(adopt_limber_cc, adopt_limber_cg)` selects the
route of each statistic: 1 is Limber at every multipole (the default for
both), 0 is the non-Limber route below the switching multipole
`Ntable.LMAX_NOLIMBER`. The non-Limber route uses the split of
[Fang et al. 2020](https://arxiv.org/abs/1911.11947) (FKEM), the design
of the galaxy spectra in [nonlimber/](../nonlimber/README.md):

```math
C_\ell=C_\ell^{\mathrm{exact}}[P_\mathrm{lin}]+C_\ell^{\mathrm{Limber}}[P_\mathrm{NL}]-C_\ell^{\mathrm{Limber}}[P_\mathrm{lin}].
```

The first term projects a separable linear spectrum
$`P_\mathrm{lin}(k,z_\mathrm{piv})\,[D(z)/D(z_\mathrm{piv})]^2`$ exactly
with FFTLog, where $`D`$ is the linear growth factor and the pivot
$`z_\mathrm{piv}`$ is the mean redshift of the cluster kernel. The last
two terms use the same Limber code as the default route. At high
multipoles the exact and linear Limber terms cancel and the nonlinear
Limber spectrum remains.

**Redshift-space distortions (RSD).** Peculiar velocities shift observed
redshifts and change the density seen in a thin redshift bin. The exact
term adds the linear Kaiser term, proportional to the growth rate
$`f=d\ln D/d\ln a`$, to every density leg, cluster and galaxy. The Limber
spectra carry no RSD, so RSD enters only through the non-Limber route;
cluster lensing is always Limber.

Each output row leaves the exact projection early: at the last multipole
of each block of 16, once the non-Limber and Limber spectra agree within
a tolerance, the row keeps the Limber values from the next multipole on.
The tolerance is the galaxy-clustering setting `nonlimber_tolerance_gg`,
used as given, without the accuracy-boost scaling of the galaxy spectra;
0 computes every multipole below the switch.

The notebook functions `w_cc_tomo` and `w_cg_tomo` take the route as
their `limber` argument.

## The joint data vector <a name="data_vector"></a>

The joint vector stacks seven blocks in a fixed order, ss, gs, gg, cg,
N, cc, cs; Table 3 gives the layout of each. Every angular block is in
real space, on the $`N_\theta`$ angular bins of `init_binning`.

**Table 3.** The blocks of the joint data vector, in order. The layout
lists the indices from slowest to fastest; $`N_\lambda`$ is the number of
richness bins, $`N_c`$ of cluster redshift bins and $`N_s`$ of source
bins.

| Block | Statistic | Layout | Length |
| --- | --- | --- | --- |
| ss | $`\xi_+`$, then $`\xi_-`$ | shear pair, angle | $`2N_\theta N_{ss}`$ |
| gs | galaxy $`\gamma_t`$ plus point mass | lens–source pair, angle | $`N_\theta N_{gs}`$ |
| gg | $`w(\theta)`$ of each lens bin | lens bin, angle | $`N_\theta N_{gg}`$ |
| cg | $`w_{cg}`$ | cg pair, richness, angle | $`N_\theta N_\lambda N_{cg}`$ |
| N | counts | cluster bin, richness | $`N_cN_\lambda`$ |
| cc | $`w_{cc}`$ | cluster bin, richness pair $`\alpha\le\beta`$, angle | $`N_\theta N_cN_\lambda(N_\lambda+1)/2`$ |
| cs | cluster lensing, Y-transformed or $`\gamma_t`$ | cs pair, richness, angle | $`N_\theta N_\lambda N_cN_s`$ |

$`N_{ss}`$, $`N_{gs}`$ and $`N_{gg}`$ are the galaxy pair counts of the
core, and $`N_{cg}`$ is the number of cluster bins paired with a lens
bin. The cs block lists every (cluster bin, source bin) pair, cluster
bin first; the mask removes unwanted pairs from the likelihood.

Every block keeps its slots whether or not its probe is on; a block that
is off is masked to zero. The two DES combinations therefore read the
same data, mask and covariance files: 4x2pt+N (gg, cg, N, cc and cs) and
6x2pt+N (all seven). The galaxy blocks use the core's real-space
functions with their shear calibration and point mass, and the joint
vector has no CMB-lensing blocks.

**Selection bias.** Clusters selected by richness lie preferentially in
filaments along the line of sight, which boosts their lensing and
clustering signal on large scales
([Wu et al. 2022](https://arxiv.org/abs/2203.05416)). The default Y6
model (`selection_model = 2`) multiplies the angular blocks by

```math
B_i(\theta)=\big[b_{s1}+b_{s2}\,e^{-R/r_0}\big]\left(\frac{1+\bar z_i}{1.45}\right)^{s_3},
\qquad
R=\theta\,f_K(\chi(\bar z_i)),
```

with $`\theta`$ the area-weighted center of each angular bin, $`\bar z_i`$
the nominal midpoint of cluster bin $`i`$, and $`R`$ and $`r_0`$ in
comoving Mpc/$`h`$. The exponent $`s_3`$ is 0 in the paper. Cluster
lensing and $`w_{cg}`$ carry one factor $`B_i`$, $`w_{cc}`$ carries
$`B_i^2`$ (one per cluster leg) and the counts carry none.

`set_nuisance_cluster_selection` takes four entries: $`b_{s1}`$,
$`b_{s2}`$, $`r_0`$ and $`s_3`$ under the Y6 model, and $`b_{s0}`$,
$`b_{s1}`$, $`b_{s2}`$ and an unused entry under the Y1 model.
`selection_model = 0` switches selection bias off.

**Cluster-lensing rows.** The cs block is built in five steps:

1. Compute $`\gamma_t`$ of the row at every angular bin when the Y
   transform is on, and at the unmasked bins otherwise.
2. Apply the Y transform ([next section](#ytransform)), if on.
3. Multiply by the selection factor $`B_i(\theta)`$.
4. Multiply by the shear calibration $`1+m`$ of the source bin, where
   $`m`$ is the multiplicative shear bias.
5. Set the masked entries to zero.

## Localizing cluster lensing: the Y transform <a name="ytransform"></a>

Around a cluster, the tangential shear at projected radius $`R`$ is
$`\gamma_t=\Delta\Sigma/\Sigma_\mathrm{crit}`$. Here $`\Sigma`$ is the
projected surface density, $`\Delta\Sigma(R)`$ the mean surface density
inside $`R`$ minus $`\Sigma(R)`$, and $`\Sigma_\mathrm{crit}`$ the critical
surface density set by the lens and source distances. The shear at
$`R`$ therefore depends on all the mass inside $`R`$, including small
radii the model does not trust.

The localization of
[Park, Rozo & Krause](https://arxiv.org/abs/2004.07504) removes that
enclosed mass:

```math
Y(R)=\Sigma(R)-\Sigma(R_\mathrm{max})=\int_{\ln R}^{\ln R_\mathrm{max}}d\ln R'\,\Big[2\,\Delta\Sigma(R')+\frac{d\,\Delta\Sigma}{d\ln R'}\Big],
```

so $`Y`$ depends only on the profile between $`R`$ and the outermost
analysis radius $`R_\mathrm{max}`$. With $`R=f_K\theta`$ at the cluster
distance, the same map holds in $`\ln\theta`$. The `ytransform` argument of
`init_cluster_model` turns it on (1, the default) or keeps $`\gamma_t`$
(0, the Y1 choice).

On the angular bins, uniform in $`\ln\theta`$, the code builds the matrix
$`T=2S+SD`$. $`S`$ is the trapezoid rule from bin $`i`$ to the last bin
and $`D`$ the derivative $`d/d\ln\theta`$ by finite differences (central
stencils up to eighth order, one-sided five-point stencils at the two
ends). `get_cluster_ytransform_matrix` returns $`T`$.

$`T`$ acts on the predicted shear itself, so the result is dimensionless
like $`\gamma_t`$: the angular matrix does not remove
$`\Sigma_\mathrm{crit}`$, and nothing converts the output to a surface
density despite the symbol $`\Sigma`$ some outputs carry. In the
illustrative single-lens-plane limit, where one constant
$`\Sigma_\mathrm{crit}`$ serves a bin pair, the output equals
$`Y/\Sigma_\mathrm{crit}`$.

A broad source distribution alone keeps that limit. At a fixed lens
redshift $`z_l`$, normalized source weights $`w(z_s)`$ that do not depend
on radius give one effective factor,
$`\Sigma_\mathrm{eff}^{-1}=\int dz_s\,w(z_s)\,\Sigma_\mathrm{crit}^{-1}(z_l,z_s)`$,
and $`\gamma_t=\Delta\Sigma\,\Sigma_\mathrm{eff}^{-1}`$.

The actual prediction also integrates over the lens redshift, so the
geometric factor need not separate into one constant; $`T`$ then acts on
the predicted shear directly.

Three consequences matter when reading a transformed vector:

1. **The last angular bin is zero.** $`Y(R_\mathrm{max})=0`$ by
   construction, so the last row of $`T`$ vanishes. That zero is not a
   measured absence of lensing; the bin carries no information.
   With the transform on, the cluster layout therefore marks the last
   angular bin of every cs row as a forced zero, and the core class `IP`
   masks it.
2. **The transform needs every bin.** $`T`$ couples bin $`i`$ to the bins
   from $`i-4`$ to the last one, so the code computes $`\gamma_t`$ at
   every angular bin, masked or not: transform first, cut scales
   afterwards. The transform needs at least five angular bins.
3. **The covariance must be in the same space.** Since $`T`$ is linear,
   the covariance of the cs rows is $`C_\Sigma=TC_\gamma T^{\mathsf T}`$,
   with $`C_\gamma`$ the covariance of the $`\gamma_t`$ bins; relabeling
   the errors of the raw shear is not equivalent. The code reads the
   supplied covariance as it is.

Because the last bin has zero variance, the full covariance is singular
in Y space. `IP` accepts a zero variance only at those forced zeros and
inverts the covariance of the unmasked entries alone. The notebook
functions `w_gammat_cluster_tomo` and `w_sigma_cluster_tomo` return
cluster lensing before and after the transform, the selection factor and
the shear calibration.

## How Python calls the module <a name="contract"></a>

Each project registers the Python names of Table 4 in its
`interface/interface.cpp`; the DES cluster and DES Y6 projects register
the same names. The likelihood (`likelihood/_cosmolike_prototype_base.py`)
calls them in a fixed order, because the block sizes of the joint vector
depend on every setting before `init_data_cluster`.

**Setup, once per model:**

1. `initial_setup()` resets the core state; the project's binding then
   calls `reset_cluster()`. The DES cluster likelihood calls
   `reset_cluster()` explicitly as well.
2. `init_probes_cluster(possible_probes)` turns the blocks on by name:
   `4x2pt_N`, `6x2pt_N`, `3x2pt`, `N`, `N_cc`, `N_cs`, `cs`, `cc` or
   `cg`, in any letter case. `init_cluster_probes(N, cs, cc, cg)` sets the
   four cluster flags one by one.
3. The core setup of any project: angular binning, accuracy settings,
   galaxy redshift distributions and pairs (`init_ntomo_powerspectra`)
   and the survey area (`init_survey_parameters`).
4. `init_cluster_model`, `init_cluster_hmf_alpha_mode` and
   `init_cluster_adopt_limber` fix the model choices.
5. `init_cluster_richness_bins`, `set_cluster_zdist` and, optionally,
   `set_cluster_area` define the cluster sample.
6. `init_cluster_pairs(cg_lens_bin)` pairs each cluster bin with a lens
   bin for $`w_{cg}`$ (-1 for none) and builds the pair maps.
7. `init_data_cluster(COV, MASK, DATA)` checks the settings and loads the
   mask, the data vector and the covariance. The covariance is a text
   table with 3, 4 or 10 columns whose first two hold the row and column
   indices, or a NumPy `.npy` file holding the packed upper triangle.

**Each likelihood evaluation:**

1. Set the cosmology and galaxy nuisance parameters as in any project,
   then `set_nuisance_cluster_mor(MOR)` and
   `set_nuisance_cluster_selection(SEL)`.
2. `compute_data_vector_cluster_masked()` returns the theory vector in
   the full layout of Table 3, with zeros at masked entries.
3. `compute_chi2_cluster(datavector)` returns $`\chi^2`$ over the
   unmasked entries.

> **Note** A change of the probe flags, of the Y transform or of the
> angular binning after `init_data_cluster` stops the run with an error.
> Call `init_data_cluster` again after such a change.

**Table 4.** The Python names of the cluster module, by purpose.

| Purpose | Python names |
| --- | --- |
| Setup | `reset_cluster`, `init_probes_cluster`, `init_cluster_probes`, `init_cluster_model`, `init_cluster_hmf_alpha_mode`, `init_cluster_adopt_limber`, `init_cluster_richness_bins`, `set_cluster_zdist`, `set_cluster_area`, `init_cluster_pairs`, `init_data_cluster` |
| Nuisance parameters | `set_nuisance_cluster_mor`, `set_nuisance_cluster_selection` |
| Likelihood | `compute_data_vector_cluster_sizes`, `compute_data_vector_cluster_starts`, `compute_data_vector_cluster_masked`, `compute_chi2_cluster` |
| Measurement as loaded | `get_mask_cluster`, `get_dv_masked_cluster`, `get_cov_masked_cluster`, `get_inv_cov_masked_cluster` |
| Data-vector factors | `get_cluster_ytransform_matrix`, `get_cluster_selection_factor` |
| Notebooks: halo model and kernels | `cluster_warmup`, `prob_richness_bin_given_m`, `ncl_richness`, `bcl_richness`, `pcm_1h_richness`, `phi_cluster`, `nz_cluster`, `g_cluster`, `W_cluster`, `W_mag_cluster`, `zmid_cluster`, `amin_cluster`, `amax_cluster` |
| Notebooks: statistics | `N_cluster_tomo`, `w_gammat_cluster_tomo`, `w_sigma_cluster_tomo`, `w_cc_tomo`, `w_cg_tomo`, `C_cs_tomo_limber`, `C_cc_tomo_limber`, `C_cg_tomo_limber`, `get_cs_redshift_bins`, `get_cg_redshift_bins`, `get_cc_richness_bins` |

The sizes and starts follow the block order of Table 3. Several notebook
functions have two forms: one bin and one point, returning a number, or
arrays of the continuous arguments, returning every bin at once.

## How the module relates to the core <a name="core"></a>

The module is built on the core. Its C files include the core headers
and call the core for:

- distances, growth and the linear and nonlinear matter power
  (`cosmo3D.c`);
- the halo multiplicity, bias and concentration (`halo_model/halo.c`)
  and the NFW table (`halo_model/halo_profile.h`);
- the galaxy kernels and bias of the cg leg (`radial_weights.c`,
  `redshift_spline.c`, `bias.c`) and the alignment amplitudes (`IA.c`);
- the Legendre sums (`cosmo2D.c`), the FFTLog transforms
  (`nonlimber/cosmo2D_nonlimber.c`) and the numerical helpers
  (`basics.c`).

The C++ files use the cache-key generator of
`basics_interface.hpp`, and the data-vector layout and the measurement
class `IP` of `generic_interface.cpp`.

The core never calls the module. Each project that compiles it composes
the two in its `interface/interface.cpp`:

- its `initial_setup` calls the core `initial_setup` and then
  `reset_cluster`;
- its `init_accuracy_boost` validates the global controls, calls the
  core module setters and `apply_cluster_accuracy_boost` to store the
  four cluster integration factors (Table 5), then refreshes the
  shared cache key;
- its joint layout appends the cluster blocks (`append_cluster_blocks`)
  after the core's 3x2pt blocks, and its prediction fills and calibrates
  both.

`init_probes_cluster` writes the galaxy slots of `like.probe[]` for the
ss, gs and gg blocks. The rest of the cluster state lives in the global
`cluster` struct of `structs_cluster.h`. The core class `IP` holds the
mask, data and covariance of the joint vector.

**Cached tables.** A cache key is a random 64-bit number that a setter
draws when one of its values changes: `cluster.random_model`,
`random_zdist`, `random_mor`, `random_selection`, `random_pairs` and
`random_area`; `reset_cluster` and `init_cluster_pairs` always draw.
Each table stores the keys it was built with, cluster and core keys
alike, and refills when one differs.

A refill is not thread-safe, so `cluster_warmup` builds every lazily
filled table on the calling thread; the interface and the notebook
wrappers call it before any threaded loop. Every output is one serial
sum inside one thread, so no result depends on the number of OpenMP
threads.

**Table 5.** The numerical settings that act on the cluster code.

| Setting | What it controls |
| --- | --- |
| `integration_accuracy` | The global quadrature level; it sets the base number of Gauss–Legendre nodes of every cluster integral. |
| `integration_accuracy_cc`, `_cg`, `_cs` | Factors on the radial nodes of $`C^{cc}_\ell`$, $`C^{cg}_\ell`$ and $`C^{cs}_\ell`$, one statistic at a time. |
| `integration_accuracy_n` | Factor on the redshift nodes of the counts, whose base rule has at least 1024 nodes. |
| `nonlimber_tolerance_gg` | Early-exit tolerance of the non-Limber $`w_{cc}`$ and $`w_{cg}`$ (and of the galaxy $`w(\theta)`$). |
| `MAX_SIZE_ARRAYS` | Compile-time bound on the bins of every array, cluster redshift and richness bins included (see the [core guide](../README.md)). |

## Which projects compile the module? <a name="projects"></a>

Two Cocoa projects compile the module: DES cluster, whose likelihoods
`combo_4x2pt_N` and `combo_6x2pt_N` evaluate the joint vector, and DES
Y6, whose likelihood `combo_6x2ptN` does the same. Both list the eight
sources of Table 2 in `interface/MakefileCosmolike` and register the
names of Table 4 in `interface/interface.cpp`. No other project compiles
the module.

A project adds the module in five steps:

1. Append the five C sources to `CSOURCES`, and their objects to
   `OBJECTC`, of `interface/MakefileCosmolike`:

   ```make
   ${ROOTDIR}/external_modules/code/cosmolike/cluster_data_vector/structs_cluster.c \
   ${ROOTDIR}/external_modules/code/cosmolike/cluster_data_vector/redshift_spline_cluster.c \
   ${ROOTDIR}/external_modules/code/cosmolike/cluster_data_vector/radial_weights_cluster.c \
   ${ROOTDIR}/external_modules/code/cosmolike/cluster_data_vector/halo_cluster.c \
   ${ROOTDIR}/external_modules/code/cosmolike/cluster_data_vector/cosmo2D_cluster.c \
   ```

2. Append `generic_interface_cluster.cpp`, `cosmo2D_wrapper_cluster.cpp`
   and `halo_wrapper_cluster.cpp`, with the same folder, to `CPPSOURCES`
   and their objects to `OBJECTCPP`.
3. In `interface/interface.cpp`, include the headers, register the
   cluster functions and compose the core and cluster calls as in
   [How the module relates to the core](#core); the cluster section of
   the DES cluster project's `interface.cpp` is the template.
4. For cluster covariances, also compile `covariances/cluster_cov.c`,
   `covariances/cluster_interface_cov.cpp` and
   `covariances/cluster_wrapper_cov.cpp`, and call
   `bind_covariance_cluster(m)` after `bind_covariance(m)`.
5. In the likelihood, follow the call order of
   [How Python calls the module](#contract).

## The cluster covariance <a name="covariance"></a>

The covariance of the joint vector is computed before inference and
read by `init_data_cluster`; it never runs inside the likelihood. Its
cluster parts live in [covariances/](../covariances/README.md):
`cluster_cov.c` and `cluster_cov.h` (count shells, samples of the halo
and richness model, selected halo moments, cluster cross spectra and
their non-Limber correction), `cluster_interface_cov.cpp` (production
calls and `bind_covariance_cluster`) and `cluster_wrapper_cov.cpp`.

`cluster_wrapper_cov.cpp` holds the notebook calls. These files include
the headers of this directory and read its halo and redshift tables. The
[covariance guide](../covariances/README.md)
explains the [counts](../covariances/README.md#counts), the
[cluster cross spectra](../covariances/README.md#cluster_spectra) and the
[selected halo moments](../covariances/README.md#cluster_moments).

## How is the module tested? <a name="tests"></a>

The tests of the module run in the projects that compile it, partly
through shared modules of
[shared_test_units/](../../shared_test_units/README.md). Table 6 lists
the shared modules that reach the cluster code.

**Table 6.** Shared test modules that exercise the cluster code.

| Module | What it checks |
| --- | --- |
| [small_suites.py](../../shared_test_units/small_suites.py) | `build_cluster_input_tests`: the measurement side (mask, data, every covariance format and its inverse, refusal of malformed files) and the notebook functions with invalid inputs, each check in its own process. |
| [harness.py](../../shared_test_units/harness.py) | Setting sequences that read the joint vector and flip the Y transform, so a table that one evaluation leaves behind for the next is caught. |
| [accuracy_and_grid.py](../../shared_test_units/accuracy_and_grid.py), [native_integration.py](../../shared_test_units/native_integration.py), [suites.py](../../shared_test_units/suites.py), [redshift_checks.py](../../shared_test_units/redshift_checks.py) | Accuracy, quadrature, non-Limber and redshift-interpolation checks that score the joint vector with the cluster precision matrix when the likelihood has clusters. |
| [covariance_fom_and_checks.py](../../shared_test_units/covariance_fom_and_checks.py) | The order of the cluster rows of a computed covariance against the native layout of Table 3. |

The DES cluster project tests the module most directly. Its tests guide
(`tests/README.md`) gives the commands; the cluster checks are:

- the frozen 4x2pt+N and 6x2pt+N examples, their reference $`\chi^2`$
  and a repeated-evaluation check (`tests/data_vector/test_examples.py`);
- the joint likelihood against its data metrics, with the shared input
  checks (`tests/data_vector/test_native_likelihood.py`);
- the non-Limber $`w_{cc}`$ and $`w_{cg}`$ with RSD
  (`tests/data_vector/test_nonlimber_cluster.py`);
- the area table and the redshift convention of the selection kernels
  (`tests/data_vector/test_cluster_area.py`,
  `tests/data_vector/test_cluster_zdist_convention.py`);
- halos with massive neutrinos (`tests/data_vector/test_neutrino_cb.py`);
- cache invalidation and setting sequences
  (`tests/data_vector/test_cache_consistency.py`,
  `tests/data_vector/test_setting_sequences.py`);
- quadrature and accuracy settings
  (`tests/data_vector/test_projection_accuracy.py`,
  `tests/data_vector/test_accuracy_controls.py`,
  `tests/data_vector/test_native_integration_accuracy.py`);
- an independent pure-Python model of the same equations, with its
  own self-tests (`tests/reference/`), compared with the compiled code
  by `tests/validation/compare_reference.py`;
- the cluster covariance (`tests/covariance/test_survey_cluster.py`,
  `tests/covariance/test_joint_forecast.py`).

The DES Y6 project runs the shared input checks
(`tests/data_vector/test_native_likelihood.py`), the cluster early exit
of the non-Limber projections (`tests/data_vector/test_nonlimber.py`),
the cluster quadrature (`tests/data_vector/test_projection_quadrature.py`)
and the blocks its measured mask keeps
(`tests/test_survey_block_inputs.py`).

## References <a name="references"></a>

- C. To et al., Dark Energy Survey: modeling strategy for multiprobe
  cluster cosmology and validation for the full six-year dataset:
  [arXiv:2503.13631](https://arxiv.org/abs/2503.13631).
- C. To et al., combination of cluster number counts and two-point
  correlations, validated on mock DES catalogs:
  [arXiv:2008.10757](https://arxiv.org/abs/2008.10757).
- Y. Park, E. Rozo and E. Krause, localizing transformations of the
  galaxy–galaxy lensing observable:
  [arXiv:2004.07504](https://arxiv.org/abs/2004.07504).
- H. Wu et al., optical selection bias and projection effects in stacked
  galaxy cluster weak lensing:
  [arXiv:2203.05416](https://arxiv.org/abs/2203.05416).
- J. Tinker et al., the large-scale bias of dark-matter halos, with the
  multiplicity function used here:
  [arXiv:1001.3162](https://arxiv.org/abs/1001.3162).
- S. Bhattacharya et al., dark-matter halo profiles of massive clusters,
  the concentration used here:
  [arXiv:1112.5479](https://arxiv.org/abs/1112.5479).
- X. Fang, E. Krause, T. Eifler and N. MacCrann, the non-Limber split
  (FKEM): [arXiv:1911.11947](https://arxiv.org/abs/1911.11947).
- N. E. Chisari et al., the Core Cosmology Library, source of the
  curved-sky multipole factors:
  [arXiv:1812.05995](https://arxiv.org/abs/1812.05995).
