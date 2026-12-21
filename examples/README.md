# The synthetic survey examples

# Table of contents

1. [What the examples compute](#overview)
2. [Install the package and run one script](#install)
3. [The scripts and their helpers](#scripts)
4. [A complete walk-through](#walkthrough)
   1. [Plot a forecast or redraw it from disk](#plots)
5. [The synthetic ingredients shared by every script](#ingredients)
6. [Notes on each survey](#notes)
   1. [LSST Y1 real space](#lsst_y1)
   2. [Roman-like real space](#roman_real)
   3. [Roman-like Fourier space](#roman_fourier)
   4. [DES clusters, 4x2pt + N](#des_4x2pt)
   5. [DES clusters, 6x2pt + N](#des_6x2pt)
   6. [DES Y3-like optical and CMB lensing](#des_cmb)
   7. [DES-like third-order aperture mass](#des_3pcf)

# What the examples compute <a name="overview"></a>

Each example generates analytic redshift samples, predicts a data
vector and applies scale cuts. The mean uses the observable and
numerical settings of the corresponding project's MCMC likelihood.
The input catalogs are synthetic. The CMB example also constructs its
own windows. These choices make it possible to run the scripts without
downloading survey data.

Six scripts compute a covariance on the fly and check its retained
submatrix. A forecast covariance has its own integration settings and
can use a fixed fiducial model. The DES 3PCF script shows the data
vector alone. The finite triangle selection used by that likelihood
changes the covariance of the aperture moments.

A successful run checks the calculation at an illustrative parameter
point. It does not establish convergence throughout a posterior. The
[data-vector guide](../cosmolike/README.md) explains the calculations
behind the predictions.

The package also installs separate modules under
`python/cosmolike_core/examples/`. Those run with `python -m` and are
documented in [CosmoLike Core for Python](../STANDALONE.md). The scripts
on this page are files of the repository and run from the checkout root.

# Install the package and run one script <a name="install"></a>

Install the distribution as `cosmolike-core`. In Python, the examples use
`import cosmolike_core as cl`. The package supports CPython 3.10 through 3.12
([pyproject.toml](../pyproject.toml) states the exact bounds) and is not
published on PyPI. The install below resolves a binary wheel from
`wheelhouse/`, and a fresh clone of the repository contains no wheels.
When upgrading from an earlier local wheel, rebuild it to include the
new real-space and CMB bindings and install in a fresh environment.
If you build from source, follow the
[native build instructions](../STANDALONE.md#build-from-source) and
place the compatible, repaired wheel in `wheelhouse/` before Step :three:.
Open a shell at the root of the core checkout.

**Step :one:** Create a fresh Python environment.

```bash
python3.11 -m venv .venv
```

**Step :two:** Activate it in this terminal.

```bash
source .venv/bin/activate
```

**Step :three:** Install the local wheel with CAMB for the matter power spectrum and
distances, and the plotting libraries for the notebook figures.

```bash
python -m pip install --find-links ./wheelhouse 'cosmolike-core[camb,plot]==0.1.0'
```

**Step :four:** Check the installed dependencies.

```bash
python -m pip check
```

**Step :five:** Set the linear algebra libraries to one thread before
starting Python. CosmoLike uses OpenMP to divide a single forecast
among CPU cores. These settings keep matrix operations from requesting
another set of workers at the same time.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_DYNAMIC=FALSE
```

**Step :six:** Compute the Roman Fourier spectra and covariance,
then draw the figures. The wheel includes OpenMP. This command
requests four threads.

```bash
python examples/roman_fourier_3x2pt.py --threads 4 --output roman_fourier.npz --plots plots
```

All seven scripts default to four threads. For eight cores, replace
`--threads 4` with `--threads 8`. Setting `OMP_NUM_THREADS` alone
leaves the script's default at four. For the aperture example the same
option controls the native BiHalofit table and the projection. Some
steps run serially. A redraw with `--from-npz` skips the calculation.

Use `--output` for a new `.npz` file and `--plots` for a directory of
figures. Omit both for a numerical summary. See [OpenMP in Python](../STANDALONE.md#openmp-in-python)
to set the worker count from a notebook.

# The scripts and their helpers <a name="scripts"></a>

**Table 1.** The seven synthetic surveys.

| Script | Synthetic survey |
| --- | --- |
| `lsst_y1_3x2pt.py` | Five lens and five source bins, with LSST Y1 shear calibration, redshift shifts and angular cuts. |
| `roman_real_3x2pt.py` | Roman-like cosmic-shear correlations $`\xi_+`$ and $`\xi_-`$, tangential shear and galaxy clustering in real-space annuli, with a per-lens-bin physical scale cut. |
| `roman_fourier_3x2pt.py` | Roman-like shear–shear (EE), galaxy–shear (gE) and galaxy–galaxy (gg) spectra at band centers, with a multipole cut on the galaxy probes only. |
| `des_y3_4x2pt_n.py` | DES cluster counts (N), cluster lensing, and galaxy, cluster–galaxy and cluster–cluster clustering. |
| `des_y3_6x2pt_n.py` | Adds cosmic shear and galaxy–galaxy lensing to the 4x2pt + N vector in the same joint covariance. |
| `des_y3_6x2pt_cmb.py` | DES Y3-like galaxy and shear samples joined with CMB lensing convergence. |
| `des_3pcf.py` | DES third-order aperture moments from selected triangles, with all four aperture radii. |

Four helper modules hold what the scripts share. `_common.py` defines
the cosmology, the command line, the final checks and the archive
format. `_optical.py` and `_clusters.py` hold the survey inputs, the
native predictions and covariance calculation for the optical and
cluster analyses. [`_plots.py`](_plots.py) converts the flat data vectors to the
tomographic arrays used by [the notebook plotters](../cosmolike_notebook_utils/README.md).

# A complete walk-through <a name="walkthrough"></a>

This section follows `roman_fourier_3x2pt.py` from the shell to the
saved archive. The other scripts behave the same way.

**Step :one:** Generate the archive once. If the quick start already
created `roman_fourier.npz`, continue with Step :two:. Otherwise run the
following command from the checkout root.

```bash
python examples/roman_fourier_3x2pt.py --threads 4 --output roman_fourier.npz
```

**Step :two:** Read the printed summary. The script checks the retained
covariance by factoring it as $`C = L L^{\mathsf T}`$ with a
lower-triangular matrix $`L`$. For a symmetric covariance, a successful
Cholesky factorization confirms positive definiteness at the working
precision. The script then prints the number of rows before and after
cuts for each probe and the first retained prediction with its one-sigma
uncertainty, the square root of the matching diagonal entry. A last line
confirms the positive-definite check and the retained size.

The optical scripts print separate messages for the prediction and
covariance. Cluster scripts print cumulative times for each stage.

**Step :three:** Inspect the archive. The archive stores the uncut arrays,
so another selection needs no recomputation. `result.files` lists every
key. The following keeps the rows that the saved mask retains:

```python
import numpy as np

with np.load("roman_fourier.npz", allow_pickle=False) as result:
    keep = result["mask"]
    d = result["signal"][keep]
    C = result["covariance"][np.ix_(keep, keep)]
    print(result["probe"][keep][0], d[0], np.sqrt(C[0, 0]))
    np.linalg.cholesky(C)
```

`np.ix_(keep, keep)` selects every pair of retained rows, so the kept
rows keep their correlations; indexing `C[keep, keep]` instead would
return only the diagonal.

**Table 2.** Common archive keys and scale coordinates.

| Key | Content |
| --- | --- |
| `signal` | the full uncut prediction, one entry per measurement |
| `covariance` | the full covariance matrix over the same entries, omitted for DES 3PCF |
| `mask` | boolean; True marks the entries the survey's scale cuts keep |
| `probe` | the measurement name of each entry |
| `bins` | the bin indices or cluster field IDs for each measurement |
| `theta_arcmin` or `ell` | the angular separation or multipole for each measurement, as applicable |

Each archive records `cosmology_parameter` and `cosmology_value` along
with survey inputs such as redshift tables, densities and bin edges.
LSST Y1, Roman and the cluster scripts save `gaussian`, `ssc` and `cng`
separately. Their sum is the saved `covariance`.

The scale coordinate varies by script: the real-space scripts store
`theta_arcmin`, the Fourier Roman script stores `ell`, and the CMB
script stores both, with `NaN` marking the coordinate a row does not
use. Cluster count rows, which have no angular coordinate, carry 0.0 in
`theta_arcmin`. The aperture script stores three source bins per entry
in `bins`, one per leg of the third moment.

Cluster scripts store global field IDs in `bins`. The saved
`field_type`, `field_redshift_bin` and `field_richness_bin` arrays
decode them. A `bins` index of -1 marks a slot without a tomographic
bin: the CMB lensing field and the second index of each count row.

**Step :four:** Try a tighter selection. The saved mask is one analysis
choice, not part of the data. A useful first variation is a tighter
galaxy scale cut built from the stored coordinates:

```python
import numpy as np

with np.load("roman_fourier.npz", allow_pickle=False) as result:
    tighter = (result["probe"] == "EE") | (result["ell"] < 1000)
    for name in np.unique(result["probe"]):
        rows = result["probe"] == name
        print(name, np.count_nonzero(rows & tighter), "of", rows.sum())
    C = result["covariance"][np.ix_(tighter, tighter)]
    print("Retained covariance:", C.shape)
    np.linalg.cholesky(C)
```

Lowering the galaxy multipole limit from the script's 2000 to 1000
removes rows only from gE and gg. The covariance dimension shrinks with
the retained rows, and the factorization confirms the submatrix stays
positive definite. No observed survey data or estimated likelihood is
implied by this variation.

## Plot a forecast or redraw it from disk <a name="plots"></a>

Use the same script that generated the archive. After the quick start
you can make a PDF version of the five Roman Fourier figures.

```bash
python examples/roman_fourier_3x2pt.py --from-npz roman_fourier.npz --plots plots --plot-format pdf
```

`--from-npz` loads the stored prediction, covariance and cuts. It skips
CAMB and the survey calculation. Use it in place of `--output`.
Each file starts with the script name, so the seven surveys can share one
directory. Choose a fresh directory to repeat an existing set in the same
format. PNG is the default. Both formats work without a display.

The correlation matrix uses the retained measurements in their original
order. DES 3PCF draws only the aperture moments. LSST Y1, Roman and
the cluster scripts also show the Gaussian, SSC
and cNG terms divided by the same total standard deviations. The three
maps add to the correlation matrix, including its negative entries.

Each curve shows a single fiducial prediction. The notebook plotters draw the full
optical prediction, including the scales removed by the mask. A panel
marked `excluded` has no entry for that lens–source pair. On panels
sharing a logarithmic axis, divide by the printed $`\alpha`$ to
recover the quantity in the axis label. Absolute-value signs denote
magnitudes. The archive keeps the original signed values.

On the cluster plots, points mark retained measurements. Their
vertical bars show the square root of the corresponding covariance
diagonal, as do the bars on CMB bandpowers.
All these points are forecasts at the model mean.

# The synthetic ingredients shared by every script <a name="ingredients"></a>

The predictions use flat $`\Lambda`$CDM with a neutrino mass of
0.06 eV. `cosmology_parameter` and `cosmology_value` record the point.
The two-point models use CAMB with `AccuracyBoost=1.05`,
`lAccuracyBoost=1` and `k_per_logint=10`. The optical and cluster
halo covariances use a separate massless-neutrino calculation.
Read `covariance_cosmology_value` for its fiducial parameters.

The table shows what the native prediction computes before the mask.
The last column is the number of retained measurements for these
analytic catalogs. The original project catalogs can yield different
counts under the same physical scale cuts.

| Prediction | Upper multipole | Non-Limber cap | Integration level | Retained / full |
| --- | ---: | ---: | ---: | ---: |
| LSST Y1 | 65,000 | 225 | 0 | 959 / 1,560 |
| Roman Real | 100,000 | 225 | 0 | 1,950 / 2,115 |
| Roman Fourier | 4,000 band edge | 225 | 0 | 1,359 / 1,485 |
| DES 4x2pt + N | 75,000 | 150 | 1 | 898 / 1,872 |
| DES 6x2pt + N | 75,000 | 150 | 2 | 1,434 / 2,812 |
| DES × Planck | 75,000 optical | 150 | 0 | 738 / 1,809 |
| DES 3PCF | See the [triangle selection](#des_3pcf) | — | — | 80 / 80 |

**The Smail parent sample.** Galaxy samples start from the Smail parent
density $`n(z) \propto z^2 \exp[-(z/z_0)^\alpha]`$: the $`z^2`$ rise
reflects the growing volume nearby, the peak redshift scales with
$`z_0`$, and $`\alpha`$ controls the high-redshift tail.
`smail_tomographic_nz` in
[analytic_nz.py](../python/cosmolike_core/analytic_nz.py) implements it
and documents its arguments.

**Photometric scatter.** A galaxy at true redshift $`z`$ is observed at
a photometric redshift drawn from a Gaussian with mean $`z`$ and width
$`\sigma_{z0}(1+z)`$. Tomographic bins select on the photometric value,
so each bin's true-redshift distribution $`n_i(z)`$ gains smooth tails
that overlap its neighbors.

**Normalization and surface density.** Each galaxy $`n_i(z)`$ is
normalized to integrate to one: it carries only the shape of the bin
along the line of sight, which weights the signal kernels. How many
galaxies the bin holds is a separate input, the surface density
$`\bar n_i`$ in galaxies per square arcminute.

For fixed galaxy distributions, the densities set the white noise,
$`1/\bar n`$ for positions and $`\sigma_\epsilon^2/\bar n`$ for
shapes, where $`\sigma_\epsilon`$ is the dispersion of intrinsic
galaxy ellipticities per shear component. These formulas use densities
per steradian. The scripts convert from arcminutes through the
covariance helpers or an explicit area conversion. See
[galaxy counts, shape noise and the footprint](../cosmolike/covariances/README.md#noise).

**Footprint versus scale cut.** The footprint is the observed sky area.
At fixed galaxy density, a larger area usually reduces the variance
of a two-point correlation estimate because it supplies more modes
and galaxy pairs. For absolute cluster counts, the expected count and
its Poisson variance both grow with area. The fractional uncertainty
from Poisson noise falls as the inverse square root of the count.

A scale cut instead removes entries from the finished data vector, and
the scripts store it as the boolean `mask` without recomputing
anything. The footprint is a property of the synthetic survey; the
scale cut is a property of the analysis.

**The three covariance terms.** The Gaussian term pairs two-point
functions of the fields and their noise. The super-sample term (SSC)
comes from matter fluctuations larger than the footprint modulating
everything inside it. The connected non-Gaussian term (cNG) comes from
the connected four-point function of nonlinear matter. The
[covariance guide](../cosmolike/covariances/README.md) derives all
three; Table 3 records which terms each example computes and in which
approximation, as its script sets them.

**Table 3.** The covariance terms of each example.

| Script | Gaussian | SSC | cNG |
| --- | --- | --- | --- |
| `lsst_y1_3x2pt.py`, `roman_real_3x2pt.py`, `roman_fourier_3x2pt.py` | non-Limber galaxy spectra, zero intrinsic alignment | halo model, Limber, linear bias | halo model, Limber, linear bias |
| `des_y3_4x2pt_n.py`, `des_y3_6x2pt_n.py` | non-Limber galaxy and cluster spectra with redshift-space distortions, Poisson count variance, zero intrinsic alignment | included; the count–spectrum cross covariance uses SSC only | biased matter trispectrum, with limited cluster terms the archive records |
| `des_y3_6x2pt_cmb.py` | non-Limber galaxy clustering, NLA (nonlinear alignment) intrinsic alignments, common-footprint $`f_{\rm sky}`$ (observed sky fraction) approximation | omitted | omitted |
| `des_3pcf.py` | vector only | omitted | omitted |

# Notes on each survey <a name="notes"></a>

## LSST Y1 real space (`lsst_y1_3x2pt.py`) <a name="lsst_y1"></a>

The lens and source distributions have different Smail parameters and
photometric scatter. Five bins of each sample give 15 distinct source
pairs, 25 galaxy–shear pairs and five clustering auto-correlations.
Measuring both $`\xi_+`$ and $`\xi_-`$ therefore gives
$`(2\times15+25+5)\times26=1560`$ entries. The M1 mask retains 959.

Each shear leg of a prediction carries a factor $`1+m_i`$. A shear pair
gets two factors, a galaxy–shear pair gets one, and clustering gets none.
The example also applies the lens and source redshift shifts at the
project's evaluation point. The covariance uses the unshifted analytic
catalogs and zero intrinsic alignments.

```bash
python examples/lsst_y1_3x2pt.py --threads 8 --output lsst_y1.npz --plots plots
```

![LSST Y1 shear correlations for the fifteen source pairs.](figures/lsst_y1_3x2pt_xi_plus.png)

## Roman-like real space (`roman_real_3x2pt.py`) <a name="roman_real"></a>

The data vector holds the two cosmic-shear correlations $`\xi_+`$ and
$`\xi_-`$, the tangential shear $`\gamma_t`$ and the angular clustering
$`w`$ in 15 logarithmic annuli from 2.5 to 250 arcminutes, for eight
lens and eight source bins split from one Smail parent over 2415 square
degrees. The prediction uses the nonlinear alignment model with
amplitude 0.6 and redshift exponent −1.5. Both galaxy probes use FKEM
below the non-Limber cap, with the project’s early-exit tolerances.

The scale cut is physical. A fixed proper separation of 1.5 Mpc/h
subtends the angle $`\theta = 1.5\,{\rm Mpc}/h \,/\, D_A(\bar z)`$ at a
lens bin's mean redshift $`\bar z`$, where $`D_A`$ is the angular
diameter distance and $`h`$ is the dimensionless Hubble constant (see
[the units FAQ](../README.md#units)).

The angular diameter distance reaches a maximum and then decreases at
high redshift. The script therefore evaluates the cut separately for
each lens bin for $`\gamma_t`$ and $`w`$: the minimum angle shrinks
across the lower bins and rises slightly again in the two
highest-redshift bins. The script keeps every shear–shear angle.

Three (lens, source) pairs whose sources sit mostly in front of their
lenses are omitted from the measured $`\gamma_t`$ list; their spectra
still enter the covariance of the retained pairs.

![Roman real-space correlation matrix after cuts, with blocks for both shear correlations, tangential shear and galaxy clustering.](figures/roman_real_3x2pt_correlation.png)

The off-diagonal blocks show why the probes must be analyzed jointly.
The first block alone contains 36 source pairs times 15 angles.

## Roman-like Fourier space (`roman_fourier_3x2pt.py`) <a name="roman_fourier"></a>

The MCMC likelihood evaluates shear EE, galaxy–shear gE and
clustering gg at the centers of 15 logarithmic bands from 30 to 4000.
For zero-based bin $`i`$, the center is
$`\ell_i = 30\,(4000/30)^{(i+1/2)/15}`$. The archive stores these
values in `ell`. The covariance uses the associated integer bands
in `band_edges` and counts modes with weights $`2\ell+1`$.

The native boost is 2, the radial boost is 4 and the non-Limber grid
ends at redshift 5. CAMB supplies power through 20/Mpc. A power-table
redshift refinement of 2 with this native boost gives a grid of
1,750 wavenumbers by 837 redshifts.

The galaxy cut differs from the shear cut because high multipoles of
gE and gg probe small scales where the linear galaxy bias used here
stops being adequate, while the shear spectrum follows the
better-modeled matter power. The script keeps every EE band and
discards the gE and gg rows whose geometric band center reaches
multipole 2000. Nine (lens, source) pairs with little lensing signal
are omitted from gE.

![Eight Roman clustering spectra with one panel per lens redshift bin.](figures/roman_fourier_3x2pt_clustering.png)

Each panel shows a different lens bin. The last two bands have centers
above the galaxy cutoff. All eight lens bins retain the same 13 multipoles.

## DES clusters, 4x2pt + N (`des_y3_4x2pt_n.py`) <a name="des_4x2pt"></a>

Over 4143 square degrees, the retained probes are cluster counts N,
galaxy clustering $`w_{gg}`$ in the three lens bins matched to the
cluster redshifts, cluster–galaxy clustering $`w_{cg}`$,
cluster–cluster clustering $`w_{cc}`$, and cluster lensing, in three
cluster redshift bins and four richness bins, giving 12 count entries.

Richness $`\lambda`$ is the observed number of member galaxies, used as
the mass proxy: a lognormal relation with four parameters (amplitude,
mass slope, scatter, redshift slope) connects halo mass and redshift to
the distribution of observed richness. See
[the selection section of the cluster guide](../cosmolike/cluster_data_vector/README.md#selection).

Each count entry is the expected absolute number of clusters in one
richness–redshift bin over the footprint: a dimensionless number, not a
density, and its Gaussian variance is the predicted count itself, the
Poisson value. The script deliberately does not normalize the cluster
redshift selection; normalizing it like a galaxy distribution would
change the predicted abundance. The halo abundance times the volume per
unit redshift times the selection integrates to a count. See
[the counts section](../cosmolike/cluster_data_vector/README.md#counts).

The cluster and galaxy cuts use comoving distance. A row survives when its angle
times the comoving distance to the sample's mean redshift exceeds
8 Mpc/h for $`w_{gg}`$ and $`w_{cg}`$, 16 Mpc/h for $`w_{cc}`$, and 2 Mpc/h for cluster
lensing from sources behind the cluster bin.

Cluster lensing uses the Y transform, which suppresses the poorly
resolved inner halo profile. The Y value at the outermost radius is
identically zero by construction, so the mask excludes those 48 null
entries (one per cluster category and source bin), and any selection
you build yourself must keep them excluded before factorizing or
inverting. See
[the Y-transform section](../cosmolike/cluster_data_vector/README.md#ytransform).

`des_y3_4x2pt_n.py` selects the measured rows and both covariance axes
before saving the archive. The archive includes localized cluster
lensing and keeps the three lens bins matched to the cluster sample.
The filenames retain the historical `des_y3` prefix. Both scripts
follow the `des_cluster` project's Y6-like synthetic catalog model.

The predicted signals include volume-weighted cluster kernels,
magnification and scale-dependent cluster selection. The supported
halo covariance uses abundance weighting and omits magnification and
the selection correction. The archive records those approximations
in `omitted_covariance_terms`.

![Expected counts and forecast errors across four richness intervals and three redshift bins.](figures/des_y3_4x2pt_n_counts.png)

Each panel corresponds to one cluster redshift interval. Each step
spans a richness interval and gives the expected number of clusters
in that interval. The errors include Poisson noise and SSC.

## DES clusters, 6x2pt + N (`des_y3_6x2pt_n.py`) <a name="des_6x2pt"></a>

Both cluster scripts project the same joint covariance. The 6x2pt + N
archive adds cosmic shear $`\xi_\pm`$ and galaxy–galaxy lensing
$`\gamma_t`$. It also keeps $`w_{gg}`$ in all six lens bins. Changing
the scale mask in the 4x2pt + N archive cannot restore the missing
measurements.

The DES per-source-pair angular cuts apply to
$`\xi_\pm`$, and $`\gamma_t`$ keeps comoving separations above 6 Mpc/h.
The joint matrix includes cross-correlations between clusters and shear.
The MCMC mean uses level 2 quadrature with an additional factor of four
for shear and two for galaxy–shear. The four-probe case uses level 1.

![The ten distinct source pairs in the DES-like shear correlation.](figures/des_y3_6x2pt_n_xi_minus.png)

Read the pair labels starting at one. Each panel shows the full
$`\theta\,\xi_-`$ curve on its own vertical scale. To see which angles
enter the analysis, select `xi_minus` in the archive and apply `mask`.

## DES Y3-like optical and CMB lensing (`des_y3_6x2pt_cmb.py`) <a name="des_cmb"></a>

Six lens bins and four source bins are joined with the CMB lensing
convergence $`\kappa`$. The convergence is the isotropic part of the
lensing distortion: the magnification is $`\mu \approx 1 + 2\kappa`$ to
first order, and $`\kappa`$ is proportional to the lensing-weighted
projected matter density toward the last-scattering surface.

The three additional probes are galaxy–$`\kappa`$ and shear–$`\kappa`$
correlations in real space and the $`\kappa\kappa`$ auto power in nine
noise-debiased bands between multipoles 8 and 400. The two cross
probes read a filtered map: multipoles 8 through 2048 with a Gaussian
beam of 7 arcminutes full width at half maximum.

**Synthetic windows.** The pixel filter approximates a square HEALPix
pixel at NSIDE 1024 by a Gaussian of the same second moment. The nine
auto bands use the PR4 boundaries with normalized mode counts inside
each band. The measured response has contributions outside the nominal
bands and a primary-CMB correction. Here the offsets are zero. The
archive saves `cmb_pixel_window`, `cmb_cross_filter`, `cmb_band_operator`
and `cmb_band_offset` so you can inspect that choice.

The CMB reconstruction noise is a synthetic analytic curve with a broad
minimum at intermediate multipoles and rising noise at high multipoles.
In a Gaussian covariance, this noise enters only when two convergence
fields are paired, so only the blocks where both observables contain
$`\kappa`$ carry it. For example, the covariance of galaxy–$`\kappa`$
with galaxy clustering contains just one $`\kappa`$ field and has no
reconstruction-noise contribution. See
[the CMB-lensing guide](../cosmolike/cmb_data_vector/README.md).

The prediction uses FKEM for galaxy clustering, Limber for the other
probes, magnification and NLA intrinsic alignments. The covariance
is Gaussian with a common-footprint
$`f_{\rm sky}`$ approximation; SSC and cNG are omitted. The map filter
makes the smallest uncut real-space bins nearly redundant, so only the
scale-cut covariance is meant for inversion. As in the DES Y3 × Planck
baseline with MagLim lenses (the DES magnitude-limited lens sample),
the galaxy cuts grow toward low redshift and the two highest lens bins
are masked from all galaxy observables.

![DES-like galaxy and shear correlations with CMB convergence and nine convergence bandpowers.](figures/des_y3_6x2pt_cmb_cmb_lensing.png)

The first two panels multiply the signed correlations by the angle
in arcminutes. Colors distinguish redshift bins. The galaxy panel shows
all six model curves, including bins 5 and 6 that the mask removes.
The last panel shows the noise-debiased convergence power against multipole.

## DES-like third-order aperture mass (`des_3pcf.py`) <a name="des_3pcf"></a>

The aperture mass $`M_{\rm ap}(R)`$ integrates lensing convergence
against a compensated circular filter of scale $`R`$. The observable
is its third moment
$`\langle M_{\rm ap}^3 \rangle`$, which measures the non-Gaussianity of
the lensing field. Four source samples and four radii (7, 14, 25 and 40
arcminutes, equal on all three legs) give 80 entries over 4143 square
degrees.

The example uses the DES side-angle-side triangle selection.
Two sides are drawn from 20 logarithmic bins between 0.5 and 80 arcmin.
Each side must have a lower bin edge of at least 8 arcmin. This leaves
nine side bins and 63 opening angles. The aperture radii and the
triangle sides play different roles. In particular, the 7 arcmin
aperture remains in the vector.

CAMB supplies the matter power in place of the project's emulator.
The native BiHalofit and three-point projection use the DES numerical
grids with analytic source samples and zero intrinsic alignments. The
spin transform gives 20 distinct source triplets times four radii.
Read `signal` as a 20 by 4 array. This example reports the vector
alone because a full-aperture covariance integrates over triangles
excluded by the DES measurement.

```bash
python examples/des_3pcf.py --threads 8 --output aperture.npz --plots plots
```

![Third aperture moments for twenty source triplets at all four radii.](figures/des_3pcf_aperture.png)

Each panel has its own vertical range. Read the power of ten above
the panel before comparing amplitudes.
