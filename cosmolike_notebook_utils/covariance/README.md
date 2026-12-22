# Table of contents

1. [Covariance tools for notebooks](#covariance_tools_for_notebooks)
   1. [Running a covariance from the command line](#command_line)
2. [Files](#files)
3. [Array and unit conventions](#array_and_unit_conventions)
   1. [Fields and measured rows](#fields_and_rows)
   2. [Arrays at the compiled interface](#interface_arrays)
   3. [Units](#units)
4. [Gaussian projection](#gaussian_projection)
5. [Halo responses and SSC](#halo_responses_and_ssc)
6. [Real-space and Fourier assembly](#real_space_and_fourier_assembly)
   1. [Galaxy and shear forecasts](#galaxy_shear_assembly)
   2. [The connected term](#connected_assembly)
   3. [Cluster forecasts](#cluster_assembly)
   4. [Localized cluster lensing](#cluster_lensing)
7. [One accuracy boost](#one_accuracy_boost)
   1. [Quadrature levels](#quadrature_levels)
   2. [Checking convergence](#convergence_checks)
8. [Interpolation and numerical checks](#interpolation_and_numerical_checks)
9. [Gaussian physics in notebooks and YAML](#gaussian_physics)
   1. [Nonlinear galaxy clustering with SVD](#svd_clustering)
10. [Survey masks and cluster-count area](#survey_geometry)
    1. [A binary-mask spectrum](#mask_spectrum)
    2. [A pair-availability factor](#pair_factor)
    3. [The cluster-count area](#cluster_area)

### Common questions

11. [Appendices about the numerical tables](#appendix_numerics)
    1. [FAQ: Why do refined tables keep their old nodes?](#node_retention)
    2. [FAQ: How is the cNG multipole table built?](#ng_ell_table)
12. [Appendices about the package files](#appendix_files)
    1. [FAQ: What do the reference calculations compute?](#reference_modules)
    2. [FAQ: Which names do the selected cluster moments use?](#cluster_moments)
    3. [FAQ: What does precision.py compute?](#precision)

# Covariance tools for notebooks <a name="covariance_tools_for_notebooks"></a>

This package prepares inputs for Cocoa's covariance components and
assembles the matrix blocks a caller asks for. The caller passes its initialized
project interface, the compiled module of the project (for lsst_y1,
`cosmolike_lsst_y1_interface`), as the argument `interface`; the package
never imports that module itself.

Forecast assembly does not load likelihood data. The comparison reader,
`likelihood.py`, loads a supplied covariance only when the notebook asks
for it.

These projects compute covariances with this package: des_cluster,
des_y3, des_y6, desy1xplanck, lsst_y1, lssty1xdesi, roman_fourier,
roman_kl and roman_real. Each ships an `EXAMPLE_EVALUATE_COVARIANCE.ipynb`
notebook and a command-line runner, `covariance/compute_covariance.py`.
DES Y6 has no root `EXAMPLE_EVALUATE_COVARIANCE.yaml`; its runner
uses a covariance YAML under `covariance/`. The des_3pcf project has its own covariance adapter and runner.

The command-line interface (CLI) and the notebooks share this Python
assembly and the same numerical C code. `survey.py` batches halo moments
for eight radial shells at a time. For tree-level angle averages it picks
the fastest binding the backend exposes:
`covariance_tree_averages_ratio_batch` (one call per shell batch), then
the per-shell `covariance_tree_averages_ratio`, and the absolute-log
`covariance_tree_averages_logk` when a backend has neither ratio form.
CLI runs select `backend=interface.covariance`, the direct production bindings,
which expose all three. Notebook
calls default to the Armadillo wrappers, which expose intermediate steps
for exploration; they bind the `logk` and `ratio` forms but not
`ratio_batch`, so notebooks take the per-shell ratio path.

The compiled interface needs covariance generation, which the default
build includes. The C guide's
[Running the calculation](../../cosmolike/covariances/README.md#notebooks)
explains the `IGNORE_COSMOLIKE_<PROJECT>_COVARIANCE` key that omits it.

The imported module's `has_covariance` attribute reports the build mode;
`forecast.initialize_forecast` and `command_line.py` stop with a message
when it is false.

> [!NOTE]
> Restart the notebook kernel after recompiling. Changing the environment
> cannot change a module that is already compiled or imported.

A covariance describes the joint scatter of measured two-point functions.
The Gaussian part follows from pairs of power spectra. The connected
non-Gaussian covariance (cNG) describes the remaining connected four-point
function. The super-sample covariance (SSC) describes changes caused by
matter fluctuations larger than the survey.

See [Krause & Eifler](https://arxiv.org/abs/1601.05779),
[Takada & Hu](https://arxiv.org/abs/1302.6994), and the
[C implementation and physics guide](../../cosmolike/covariances/README.md).

Figure 1 traces the workflow from a project's inputs to a saved forecast.

```mermaid
flowchart TB
  A["Project adapter: survey numbers + covariance/default.yaml"] --> B["forecast.initialize_forecast: CAMB + setters"]
  B --> C["survey: all-pairs Gaussian spectra, with non-Limber, RSD and IA choices"]
  B --> E["Zero-IA, linear-bias Limber spectra: SSC/cNG inputs and the SSC normalization mean"]
  C --> D["Gaussian blocks with pair noise"]
  E --> F["Shared halo response and trispectrum tables"]
  F --> G["SSC: shell responses times mask variance"]
  F --> H["cNG: projected five-term trispectrum"]
  D --> I["Total matrix + diagnostics + save_forecast"]
  G --> I
  H --> I
  I --> J["Notebook figures: plot_covariances"]
  I --> K["CLI archive: compute_covariance.py"]
```

**Figure 1.** From adapter inputs through the Gaussian, SSC and cNG
branches to the saved forecast and its figures.

The two spectrum branches of Figure 1 stay separate. Non-Limber
projection, redshift-space distortions (RSD), intrinsic alignments (IA)
and one-loop galaxy bias extend the Gaussian spectra and the saved
Gaussian mean only.

SSC and cNG, including the survey-mean normalization of SSC, always use
zero-IA, linear-bias Limber spectra ([Gaussian physics](#gaussian_physics)).
An extended Gaussian model therefore adds no matching SSC or cNG physics.

## Running a covariance from the command line <a name="command_line"></a>

Each project's covariance guide (its `covariance/README.md`), section
"Running from the command line", gives the commands for that project.
Its runner, `covariance/compute_covariance.py`, calls `command_line.py`
of this folder.

The C guide's
[Running the calculation](../../cosmolike/covariances/README.md#notebooks)
describes the shared command, its `--output` and `--overwrite` options
and the entries of the saved archive.

Before it prepares any input, `command_line.py` checks that the yaml's
`output` key names a `.npz` archive below the project's `chains/` folder.

# Files <a name="files"></a>

**Table 1.** The package's modules and the calculation each one owns.

| File | Calculation and responsibility |
| --- | --- |
| `command_line.py` | Read a Cobaya-style evaluate YAML, select the production backend and save the G, SSC, cNG and total matrices. |
| `kernels.py`, accuracy controls | Refine interpolation grids and multipole cutoffs with `accuracy_boost`; choose quadrature rules independently with `integration_accuracy`. |
| `kernels.py`, geometry and noise | Convert number densities to noise powers, read raw survey-mask power and pair counts, construct a spherical-cap spectrum, and resolve nearly opposite wavevectors with a planar angular quadrature. |
| `kernels.py`, Gaussian spectra and blocks | Batched all-pairs Limber spectra, every Wick pairing, the extra source-leg factor of the core xi kernels, rectangular Gaussian projection, and real-space pair noise. `shear_gaussian` is the shared small single-source example. |
| `kernels.py`, halo terms | Arrange physical power and halo moments for the five trispectrum contributions and isotropic density response. The combined matter prescription requires massless neutrinos. |
| `kernels.py`, power tables | `refine_power_tables`: fill nested, dense linear/nonlinear/cb log-power tables with natural cubic interpolation before C linear lookups. |
| `kernels.py`, `DenseLogTable` | Coarse exact samples, then a cubic construction of a dense uniform log-k table, then linear lookup by arithmetic index. Signed quantities remain signed. |
| `forecast.py` | Initialize a project forecast, bind survey settings, compute either space and save arrays with resolved settings. |
| `survey.py` | Assemble real- or Fourier-space G, SSC and cNG matrices with every cross-bin block. Gaussian spectra take non-Limber and IA options, NLA (nonlinear alignment) or TATT (tidal alignment and tidal torquing); SSC and cNG use separate zero-IA Limber spectra. |
| `forecast_cluster.py`, cluster inputs | Prepare the joint cluster row layout, absolute count densities, normalized cluster windows and every internal cluster cross spectrum. |
| `forecast_cluster.py`, joint forecast | Assemble the joint angular forecast with count Poisson noise, common SSC, biased-tracer cNG and the optional Y transformation. Archive its omitted physics with the result. |
| `forecast_cluster.py`, count helpers | Integrate supplied selected abundances into count means, Poisson noise and SSC. Project the separate non-SSC count-matter-spectrum cross terms from selected halo moments. These helpers are not a full cluster forecast. |
| `forecast_cluster.py`, localization | Apply the cluster-lensing localization to both sides of a supplied joint covariance, including every count and two-point cross block. |
| `likelihood.py` | Read a dataset's total covariance and scale-cut mask; select identical entries from computed components and the supplied matrix, retaining original indices. |
| `precision.py`, precision expansion | Correct an analytic joint precision matrix using independent simulation vectors (the precision-matrix expansion). |
| `precision.py`, diagnostics | Check symmetry, diagonal variances, raw/correlation eigenvalues and generalized covariance ratios. No clipping or diagonal correction is applied. |
| [`../plot_covariances.py`](../plot_covariances.py) | Matplotlib correlation comparisons, component maps/histograms and scale-dependent standard deviations. |

Every project shares the calculations of Table 1. Each project's adapter
(for lsst_y1, `covariance/lsst_y1_covariance.py`) holds the survey numbers,
redshift files, cosmology, nuisance parameters, initialization and
numerical settings. Copy that small adapter when enabling another project,
and reuse these calculations and plotters. The component bindings require
a project interface built with the shared covariance C/C++ sources.

The package's `__init__.py` binds the main functions of `kernels.py`,
`precision.py` and `survey.py`, so a notebook that imports the package as
`cov` calls them as `cov.load_mask_cl(...)`. Import the other modules
explicitly, for example
`from cosmolike_notebook_utils.covariance import forecast_cluster`; the
cluster count helpers are reachable only this way.

# Array and unit conventions <a name="array_and_unit_conventions"></a>

## Fields and measured rows <a name="fields_and_rows"></a>

Fields are numbered from zero, with lenses before sources. Supplied
signal matrices use `[multipole, field, field]`; noise is a separate
`[field]` array. A covariance between measured AB and CD needs the spectra
AC, BD, AD and BC, including cross-bin spectra excluded from the data
vector.

Catalog shot noise is $`1/n`$ and source shape noise is
$`\sigma_\epsilon^2/n`$, with $`n`$ per steradian and the dispersion
$`\sigma_\epsilon`$ per shear component.

A measured observable is a row `(probe, A, B)` of the table built by
`survey.observable_rows`. Table 2 gives the probe IDs in the order of the
rows.

**Table 2.** Probe IDs of the measured rows `(probe, A, B)`.

| Probe ID | Measured statistic | Fields A and B |
| --- | --- | --- |
| 0 | $`\xi_+`$, cosmic shear | two source bins, $`A \le B`$ |
| 1 | $`\xi_-`$, cosmic shear | two source bins, $`A \le B`$ |
| 2 | $`\gamma_t`$, galaxy-galaxy lensing (galaxy-shear) | a lens bin and a source bin |
| 3 | $`w(\theta)`$, galaxy clustering | the same lens bin twice |

A small example fixes the index conventions. Take two lens bins and one
source bin: the fields $`g_0`$, $`g_1`$, $`s_0`$ have IDs 0, 1, 2. The row
(2, 0, 2) is then tangential shear around lens bin $`g_0`$, measured with
source $`s_0`$.

Each row holds its angular bins consecutively. If a row sits at position
$`r`$ and every row has $`n_{\rm bin}`$ angular bins, its entries occupy
the flattened indices $`i=r\,n_{\rm bin}+b`$ for bins
$`b=0,\ldots,n_{\rm bin}-1`$. The covariance is then an
$`[n_{\rm row}n_{\rm bin},\,n_{\rm row}n_{\rm bin}]`$ matrix.

Fourier forecasts measure E-mode band powers and drop the $`\xi_-`$ rows
(probe 1), so no shear measurement enters twice.

Compare row (2, 0, 2) with row (2, 1, 2). Their Gaussian covariance pairs
the four fields as (AC)(BD) and (AD)(BC), so it needs the internal
$`g_0g_1`$ spectrum, although no $`g_0g_1`$ clustering row is measured.
This is why the supplied signal cube carries every field pair.

## Arrays at the compiled interface <a name="interface_arrays"></a>

The component calls `interface.covariance_*` are Armadillo notebook
wrappers over the shared C kernels. The production submodule
`interface.covariance` binds the same kernels without Armadillo copies,
and CLI runs use it.

The C guide's
[production interface and notebook wrappers](../../cosmolike/covariances/README.md#files)
gives the array contract of each layer. Pass `float64` arrays, and
`int32` for field and band IDs; the production submodule accepts only
C-contiguous arrays of those types.

## Units <a name="units"></a>

Two unit conventions meet in this package. The CAMB initialization tables
store $`\log_{10}[k/(h/{\rm Mpc})]`$ and $`\ln[P/({\rm Mpc}/h)^3]`$.
`kernels.refine_power_tables` subdivides that sampling and changes neither
the units nor CAMB's physical wavenumber range.

The covariance component arrays use the core units of the C guide's
[units section](../../cosmolike/covariances/README.md#numerics): lengths in
$`c/H_0 = 2997.92458\ {\rm Mpc}/h`$. Before a direct core power or halo
call, multiply a wavenumber in $`h/{\rm Mpc}`$ by 2997.92458 and divide a
power in $`({\rm Mpc}/h)^3`$ by $`2997.92458^3`$.

Angles are radians and survey areas steradians; project adapters convert
from arcminutes and square degrees explicitly.

# Gaussian projection <a name="gaussian_projection"></a>

`gaussian_block` receives the spectra of every field pair, noise, four
field IDs and left/right operators. Each output is the sum of left
operator times harmonic covariance times right operator. Rectangular
inputs give subblocks chosen independently, which Python can assign to
MPI processes. C uses OpenMP within a process and never calls MPI. BLAS
stays at one thread.

`realspace_block` treats pure white noise separately. Its infinite
multipole sum becomes a pair-count expression in angular space; that
expression avoids losing noise power above a finite multipole cutoff.
Signal and mixed signal-noise keep the supplied finite multipole sum.
Both sides must use the same disjoint angular bins and footprint.

For a mask, the raw angular power has monopole
$`C_0^W=\Omega_s^2/(4\pi)`$, where $`\Omega_s`$ is the survey area in
steradians. `cap_mask` is an illustrative footprint, not an
approximation to every survey. `covariance_mask_pair_area` and
`covariance_ssc_mask_variance` both use this raw normalization.

# Halo responses and SSC <a name="halo_responses_and_ssc"></a>

`halo_trispectrum` keeps the 1-halo, 2-halo (1+3), 2-halo (2+2), 3-halo
and 4-halo terms separate. `halo_power_response` returns a dimensional
isotropic $`dP/d\delta_b`$, using the fractional halo response
transferred to the supplied nonlinear power. This halo approximation is
not a calibration of nonlinear tidal responses or a massive-neutrino
model.

The component interface accepts that response through
`covariance_ssc_shell_response`, along with common radial windows and the
projected catalog-mean response. `covariance_ssc_mask_variance` supplies
the long-mode Limber background strength, with units of length.
Multiplying it by the radial integration weight and contracting common
shell responses with `covariance_project` gives the SSC matrix.

Keep every cross-lens block. Removing selected cross correlations can make
a covariance indefinite.

# Real-space and Fourier assembly <a name="real_space_and_fourier_assembly"></a>

`survey.realspace_covariance` and `survey.fourier_covariance` assemble the
galaxy and shear covariances. `forecast_cluster.compute_forecast`
assembles the joint cluster forecast, whose cluster-lensing rows can be
localized ([Localized cluster lensing](#cluster_lensing)).

## Galaxy and shear forecasts <a name="galaxy_shear_assembly"></a>

Both survey functions receive an initialized project interface, resolved
integration settings, the observable row map and catalog noise. Each
returns separate Gaussian, SSC, cNG and total matrices, the projected mean
signals and elapsed times by calculation stage. CAMB setup, output writing
and eigenvalue diagnostics remain outside these functions.

The rows follow Table 2: $`\xi_+`$, $`\xi_-`$, galaxy-shear and galaxy
clustering, with the angular bins inside each row. Fourier rows measure
E-mode spectra. Real-space $`\xi_+`$ and $`\xi_-`$ use distinct angular
kernels and, for TATT, include B modes with opposite signs.

Integer band endpoints are inclusive, and each multipole receives a weight
proportional to its mode count, $`2\ell+1`$. Refinement holds those
endpoints fixed so it compares the same measurement.

Fourier means average the core angular spectra directly. Real-space means
keep Cocoa's extra source-leg factor when they use unit-normalized spin
kernels. The chosen convention applies to Gaussian, SSC and cNG signals
alike; white noise receives neither conversion. The low-level
supplied-spectrum wrappers let users state their own field conventions
explicitly; see their Python `help(...)` documentation.

The forecast model makes these choices:

- massless neutrinos, linear galaxy bias and zero magnification;
- a spherical-cap or supplied binary-mask footprint ([Survey masks](#survey_geometry));
- Gaussian spectra with the [non-Limber, RSD and IA choices](#gaussian_physics);
- SSC and cNG with zero RSD, zero IA and Limber projection.

Optional per-lens-bin `bias2` and `bias_s2` settings (quadratic and tidal
bias, default zero) add the Limber one-loop galaxy-bias terms of
C-FAST-PT, the core's C version of FAST-PT, to the Gaussian spectra and
the mean signal only; SSC and cNG keep linear bias. A nonzero `bias_s2`
while every `bias2` is zero raises a ValueError: set `bias2`, or set
`bias_s2` to zero.

SSC uses the isotropic fractional halo response transferred to the chosen
nonlinear matter power, with galaxy survey-mean subtraction. The five halo
cNG contributions are projected with every cross-lens block retained.
These approximations define a forecast; they do not reproduce all
physical choices of a supplied likelihood covariance.

## The connected term <a name="connected_assembly"></a>

The costly matter trispectrum depends on distance and two wavenumbers,
not on the observed catalog pair. The assembler computes it once per
radial shell and shares it across all catalog pairs.

Its multipole table is linearly interpolated in $`\ln(\ell+1/2)`$, which
preserves signed values ([FAQ](#ng_ell_table)). The angular kernels still
sum every integer multipole: the code first projects the interpolation
weights, then contracts the smaller trispectrum table. This is
algebraically the same angular projection of the interpolated table.
Refining the coarse table is still necessary to test its accuracy.

`survey.project_connected` then applies every catalog's radial window. Its
compiled `covariance_project_connected` wrapper accepts the transformed
matter table, the pair windows and a common radial measure. It returns
the connected matrix and shares each angular block's matter weights
across catalog pairs.

Every radial sum keeps its node order regardless of the OpenMP thread
count. The low-level call also accepts supplied matter tables; use
`help(interface.covariance_project_connected)` for its array shapes and
units.

The function documentation of this low-level assembly states its
numerical controls. The notebook's G+SSC+cNG accuracy boost is not a
certified inference setting: full matrices must pass positivity checks
and resolution and Fisher comparisons before use for inference.

## Cluster forecasts <a name="cluster_assembly"></a>

The cluster functions of this section live in `forecast_cluster.py`, which
the package's `__init__.py` does not bind: import it with
`from cosmolike_notebook_utils.covariance import forecast_cluster`.

`forecast_cluster.selected_windows` distinguishes counts from density
contrasts. A shell contains $`dN_i=\Omega_s f_K^2 n_i\,d\chi`$ objects,
where $`\chi`$ is the comoving distance, $`f_K`$ the comoving angular
distance and $`n_i`$ includes the observed redshift and richness
selections.

The normalized window is $`q_i=f_K^2 n_i/\bar n_i`$, with
$`\bar n_i=\int f_K^2 n_i\,d\chi`$ per steradian. A count thus keeps its
absolute abundance, while $`\int q_i\,d\chi=1`$ for clustering. The
fixed-selection response uses $`n_i b_i`$, where $`b_i`$ is the selected
halo bias. See [To et al., Sec. 4.1](https://arxiv.org/abs/2008.10757).

`forecast_cluster.all_pairs_spectra` combines the ordinary galaxy and shear
fields with all cluster categories. Cluster clustering and cluster-galaxy
spectra use biased nonlinear matter power; cluster lensing also includes
the selected halo's own mass profile. Noise remains separate. When the
production `covariance_cluster_all_pairs` binding is available, one call
fills every cluster block of the owned field-ordered spectrum. An interface
without that binding uses the individual pair projection.

The field order is galaxies, clusters, then sources; cluster categories
run through richness inside each observed redshift bin.
`forecast_cluster.observable_layout` supplies the measured rows and the
positions of counts in the joint vector.

Cross-bin spectra needed by Gaussian pairings remain available even when
the measured row list omits them. These helpers prepare inputs; they do
not compute a cluster covariance by themselves.

`forecast_cluster.compute_forecast` combines these inputs into the full
angular matrix. Its cNG approximation multiplies the matter trispectrum
by one linear bias per density leg; count cross terms contain SSC only.
Selected-cluster one-halo cNG corrections and non-SSC count-spectrum
terms remain outside this forecast, and every output records those
omissions.

The result includes count means and positions, all six two-point
families, separate components, and the optional Y transformation on every
cross block. `valid_indices` excludes only its defined last-bin null
modes. Numerical and Fisher convergence, physical scale cuts and the
omitted terms still need assessment before inference.

For an executable example and its physical choices, see the DES cluster
guide (`covariance/README.md` in the des_cluster project, section
"Cluster 6x2pt + counts").

For cluster counts, `forecast_cluster.count_statistics` integrates
supplied selected abundances and their long-mode responses. It returns
count means, Poisson noise, count SSC and optional count-two-point SSC
separately.

`forecast_cluster.count_matter_cross` adds the non-SSC cross correlation
with projected matter spectra, returning separate one- and two-halo
terms. It receives the selected moments from
`interface.covariance_cluster_moments` ([FAQ](#cluster_moments)), along
with the same radial selection, distances, matter windows and spin
conventions.

Its two-halo term contains the full-population moment $`I_{11}`$ (one
halo-bias factor and one profile leg, integrated over all halos), not
another selected cluster moment. See
[Schaan, Takada & Spergel, Eq. 35](https://arxiv.org/abs/1406.3330).

This cross-spectrum helper covers matter and shear fields and a constant
linear-bias galaxy approximation. It does not supply discrete cluster
legs or shared-object noise terms. A full cluster joint matrix also needs
cluster SSC and cNG, count-cluster-spectrum terms, consistent catalog
normalizations and the project's estimator transforms.

## Localized cluster lensing <a name="cluster_lensing"></a>

Cluster lensing can be localized. Two distinct objects carry that idea,
so this guide keeps separate symbols for them. The physical
surface-density statistic

```math
Y(R)=\Sigma(R)-\Sigma(R_{\max})
```

removes the dependence on mass interior to the measured radius. The
forecast transforms a different object, the represented angular statistic

```math
y_\gamma=A\,\gamma_t ,
```

where $`A`$ is the project's dimensionless angular operator acting on the
tangential-shear bin means.

In the illustrative single-lens-plane limit with one constant critical
surface density, $`\gamma_t=\Delta\Sigma/\Sigma_{\rm crit}`$, and
linearity gives $`y_\gamma=Y(R)/\Sigma_{\rm crit}`$. The
$`\Sigma_{\rm crit}`$ factor stays in the normalization, and
$`y_\gamma`$ is dimensionless because $`A`$ acts on shear without
converting it to a surface density.

For a broad lens and source stack, the geometric factor need not separate
into one common constant, and the supplied angular operator acts directly
on the predicted shear. A single lens plane with radius-independent
source weights can still use an effective inverse critical density
averaged over those weights. The operator, not either limit, defines the
statistic.

If a mean vector changes as $`y=A x`$, its covariance changes as

```math
C_y=A\,C_x\,A^{\mathsf T}.
```

Here $`A`$ acts on cluster-lensing angular rows and leaves the other
measurements unchanged. A count-lensing block thus receives one
transformation, and a lensing-lensing block receives two. See
[Park, Rozo & Krause, Eqs. 9-12](https://arxiv.org/abs/2004.07504) and
[the DES covariance model, Sec. II.4](https://arxiv.org/abs/2503.13631).

`forecast_cluster.localize_covariance` receives the same angular
operator that the project's mean calculation uses, and applies that
operator and nothing else. The surface-density identity above motivates
the localization; the project's operator sets what the transformed
statistic represents.

- The output keeps the representation and units of the supplied shear
  rows, the dimensionless angular bin means of the forecast.
- The transformation adds no critical-surface-density factor and no
  conversion from angle to physical radius.
- Supply every unmasked angular bin: the derivative stencil can read
  neighboring bins outside the final scale selection.
- Apply the likelihood's selection afterwards; no eigenvalue correction
  is part of the transformation.

The last output bin of $`y_\gamma`$ is exactly zero by construction. The
operator subtracts the outermost retained bin's estimate from itself, the
angular analogue of $`Y(R_{\max})=\Sigma(R_{\max})-\Sigma(R_{\max})=0`$.
It is a constructed zero, not a measured zero signal, and that known null
mode remains in the returned matrix.

# One accuracy boost <a name="one_accuracy_boost"></a>

Each project stores its integration baseline in `covariance/default.yaml`.
The notebook reads it through the project adapter's `configuration`
function (for lsst_y1, `lsst_y1_covariance.configuration`).
`accuracy_boost=1` means that project baseline; small grids used only to
test program wiring belong in tests. The project's covariance guide
records the numerical refinements used to assess its defaults.

The global boost multiplies every internal table refinement of Table 3.
For example, `non_gaussian_accuracyboost: 3` and `window_accuracyboost: 2`
give effective factors 6 and 4 when only `accuracy_boost` changes from 1
to 2. The global boost also raises the signal, mask and non-Limber
cutoffs and divides the response derivative step. Physical bins, their
Fourier-band endpoints, survey densities and CAMB inputs remain fixed.

**Table 3.** The base accuracy controls of `covariance/default.yaml` and
the quantity the global boost refines in each.

| Base control | Quantity refined by the global boost |
| --- | --- |
| `ell_max` | Signal harmonic cutoff |
| `mask_ell_max` | Footprint harmonic cutoff |
| `ng_ell_intervals` | Intervals of the shared matter-response and trispectrum table |
| `non_gaussian_accuracyboost` | Factor on `ng_ell_intervals` |
| `window_accuracyboost` | Factor on the 16,384 intervals of each lensing-efficiency table |
| `core_accuracyboost` | Resolution of the shared halo and profile reader tables |
| `power_accuracyboost` | Subdivisions of each original CAMB log-k interval; default 8 |
| `response_step` | Half-width of the centered derivative in ln(k); divided by the boost |
| `nonlimber_lmax` | Multipole cutoff of the non-Limber correction of galaxy clustering (gg) and galaxy-shear (gs) spectra |
| `nonlimber_accuracyboost` | Factor on the 4096 logarithmic radial intervals of the non-Limber correction |

The default power refinement turns 1,500 original CAMB wavenumbers into
11,993 samples for every covariance component. At global boost 2 it gives
23,985 samples and keeps every boost-1 node.

`kernels.refine_power_tables` interpolates ln(P) with a natural cubic
spline at each fixed redshift; the C readers keep their linear
interpolation. The refinement changes neither CAMB parameters nor CAMB's
physical wavenumber range.

> [!NOTE]
> Reinitialize the forecast after changing the power refinement. The
> example notebooks do this for each boost.

The returned settings keep both `accuracy_parameters` (the base controls)
and the effective node counts and grids. Internal controls can be varied
one at a time when diagnosing convergence, for example
`lsst_y1_covariance.configuration(accuracy_boost=1, non_gaussian_accuracyboost=3)`.
The global boost accepts 1, 2, 4 and 8; other values raise a ValueError.

Spectrum preparation processes independent multipoles in bounded batches.
Every batch uses the full radial quadrature and all field pairs, so it
keeps the individual sums and adds no interpolation. The batches bound
temporary memory when both the multipole cutoff and the radial resolution
grow at high boost.

## Quadrature levels <a name="quadrature_levels"></a>

Quadrature has its own control, `integration_accuracy`. Levels 0 through 7
select Gauss-Legendre rules of 96, 128, 256, 512, 1024, 2048, 4096 and
8192 nodes per panel. GSL stores the rules through 1024 nodes and
generates the nodes of the three larger ones, as the
[C guide](../../cosmolike/covariances/README.md#operators) describes.

Raising the global boost leaves the selected rule unchanged: integration
order and interpolation refinement are independent controls. By default
the same level controls radial, halo-mass and relative-angle integrals,
angular-bin averages, and selected-cluster profile responses. Wide angular
bins are split into panels to resolve their high-multipole oscillations.

For galaxy, shear and joint cluster covariance, two optional keys inherit
the global level when omitted. Both take an integer from 0 through 7.

- `integration_accuracy_limber` sets the [shared radial rule](../../cosmolike/covariances/README.md#shared_quadrature)
  of the Gaussian spectra, including the low-multipole recomputation.
- `integration_accuracy_halo` sets the SSC and cNG radial projection,
  halo mass, low-mass tail and tree-angle rules. The SSC normalization
  uses the halo grid, so Gaussian refinement cannot change it.

Neither key changes measured angular bins, angular-bin quadrature, the
FFTLog distance grid or shared core tables. Joint forecasts use the
Gaussian rule for cluster shot noise and mean counts. Count responses,
count cross-covariances and the selected halo response follow the halo
rule. When the orders differ, the calculation rebuilds the selected
windows and the SSC normalization on the halo grid.

Low-level tests may also use the stored 64-node rule. The low-mass halo
tail, below $`10^4\,M_\odot/h`$ and extrapolated with Wynn's epsilon
algorithm, has its own ladder of 32 to 4096 nodes. Sizes outside these
ladders are rejected.

## Checking convergence <a name="convergence_checks"></a>

Measure numerical convergence for the intended physical model; matching a
data-vector cutoff does not certify a covariance.

To isolate quadrature refinement, compare
`lsst_y1_covariance.configuration(accuracy_boost=1, integration_accuracy=1)`
with the level-zero baseline. Scan successive levels until the matrix
stabilizes before accepting a project default; the levels above 4 exist
for such checks. Hold the interpolation settings fixed during this scan,
then test their refinement separately.

Save the Gaussian, SSC and connected terms as well as the total matrix,
so cancellations between terms cannot conceal a numerical error.

Refined interpolation tables keep their old nodes
([FAQ](#node_retention)), but nested sampling does not guarantee
monotonic convergence of every covariance entry. Compare several boosts,
including the highest affordable pair, and isolate individual grids if
convergence stalls. CAMB inputs stay fixed in this covariance-only test;
their sampling needs a separate refinement check before inference.

# Interpolation and numerical checks <a name="interpolation_and_numerical_checks"></a>

Sample expensive quantities at **fixed physical wavenumber** before
constructing a `DenseLogTable` (`kernels.py`). Cubic interpolation only
builds its dense table. Repeated queries read adjacent entries linearly,
and queries outside the sampled range fail explicitly.

Increase both the coarse and the dense counts, and compare off-grid values
to direct calculations. Increasing dense sampling cannot restore a feature
missing from the coarse samples.

On a fixed interval, refine the number of intervals: use
`2*(ndense-1)+1` points when doubling resolution, and keep the coarse
sample nodes as well. Increasing both point counts without checking their
positions can change the interpolation error instead of steadily
resolving it ([FAQ](#node_retention)).

A positive diagonal or a few positive subblocks is insufficient. Check the
total matrix, any selected likelihood matrix, and every cross block. An
individual cNG contribution need not itself be positive definite.

Generalized eigenvalues bound variance changes across all directions.
Assess the final accuracy with parameter errors and marginalized Fisher
figures of merit (FoM) at representative cosmologies. The data-vector
$`|\Delta\chi^2|<0.2`$ rule is not a covariance convergence criterion.

`covariance_modes` (`precision.py`) tests positivity on the correlation
matrix: it divides each observable by its own standard deviation. This
invertible change of units preserves the signs of the covariance modes.

The rescaling helps when shear, clustering and counts have very different
variances, because rounding in a raw eigensolver can overwhelm the
smallest eigenvalues. The function also returns the raw eigenvalues for
inspection. Rescaling neither removes negative modes nor adds variance to
make a matrix pass.

The example notebooks compute full G+SSC+cNG forecasts in real and
Fourier space. A project's covariance tests (`tests/covariance/`) measure
how the numerical settings of a covariance change its Fisher forecast
([Covariance tests](../../shared_test_units/README.md#covariance)).

# Gaussian physics in notebooks and YAML <a name="gaussian_physics"></a>

The `gaussian` mapping chooses the physics of the Gaussian spectra. A
notebook passes it to the adapter's `configuration`:
`lsst_y1_covariance.configuration(gaussian={"nonlimber": True, "ia": "NLA", "A1": 0.6})`
selects non-Limber gg and gs spectra and a constant per-bin NLA amplitude.
The CLI reads the same mapping from the yaml key `covariance.gaussian`.
Table 4 lists its keys.

The non-Limber spectra use FKEM by default, the method of
[Fang, Krause, Eifler & MacCrann](https://arxiv.org/abs/1911.11947). FKEM
projects the linear density exactly, then adds the nonlinear Limber
spectrum minus the Limber projection of the same linear density.

**Table 4.** The keys of the `gaussian` mapping.

| Key | Values | Effect |
| --- | --- | --- |
| `nonlimber` | `true` or `false` | `true` selects non-Limber gg and gs spectra. |
| `rsd` | `true` or `false` | `true` adds the lens redshift-space-distortion window to every Gaussian spectrum with a lens field; the non-Limber correction then carries the matching exact distortion transfer. |
| `ia` | `none`, `NLA` or `TATT` | Intrinsic-alignment model; `none` omits IA. TATT ([Blazek et al.](https://arxiv.org/abs/1708.09247)) requires `rsd: false`. |
| `A1` | a scalar, or a list with one value per source bin | Alignment amplitude of NLA; tidal-alignment amplitude of TATT. |
| `A2` | a scalar, or a list with one value per source bin | Tidal-torquing amplitude; TATT only. |
| `B_TA` | a scalar, or a list with one value per source bin | Density weighting of the tidal-alignment term; TATT only. |
| `nonlimber_lowrank_rank` | an integer from 0 through 16 | Zero keeps FKEM for gg; 1 through 16 select the [SVD projection](#svd_clustering). |

A mapping that omits `rsd` resolves to `rsd: false` when the configuration
is built, and the saved settings record the resolved choice. The
galaxy/shear assembly refuses a stored Gaussian model without an `rsd`
entry: the error names the missing key, and the assembly never reads the
entry as false.

The C kernels own the model calculation. `forecast.py` validates and
installs the amplitudes; `survey.py` selects the Gaussian spectra and
passes the TATT B modes to the real-space assembler. E-only Fourier
measurements use the E spectra.

SSC and cNG keep their zero-IA Limber inputs without RSD, independently of
these Gaussian choices. The spectra entering the SSC survey-mean
normalization response also stay Limber.

Table 3 lists the two non-Limber resolution controls, `nonlimber_lmax` and
`nonlimber_accuracyboost`. The global boost refines the cutoff and the
radial grid together and keeps the old radial nodes;
`integration_accuracy` selects the GSL rules independently. The
low-level `covariance_spectra` exposes the same model for diagnostics.

The joint selected-cluster forecast requires FKEM for non-Limber gg. It
accepts the same mapping with `ia: none` only. Its `rsd: true` requires
`nonlimber: true`, because its Kaiser term enters only through the exact
projection; other requests raise a ValueError.

Without a `gaussian` mapping the joint forecast uses Limber spectra with
no IA or RSD; a `gaussian` mapping must list `nonlimber`, `rsd` and `ia`,
or a ValueError follows. Its SSC and cNG stay Limber as well.

## Nonlinear galaxy clustering with SVD <a name="svd_clustering"></a>

For linearly biased galaxies with zero magnification and no RSD, set the
following entries in the covariance yaml. They project galaxy clustering
(gg) with two singular modes per lens bin, found by a singular value
decomposition (SVD).

```yaml
covariance:
  gaussian:
    nonlimber: true
    rsd: false
    ia: none
    nonlimber_lowrank_rank: 2
```

Omit `nonlimber_lowrank_rank` or set it to zero to keep FKEM. Integers 1
through 16 select the
[nonlinear density projection](../../cosmolike/covariances/README.md#svd_gg).
The same keyword works on `covariance_spectra` in the notebook and
production bindings. Galaxy-shear stays FKEM, shear-shear stays Limber,
and both non-Gaussian terms keep their original inputs.

> [!NOTE]
> These are covariance settings. The likelihood has its own projection
> choices.

# Survey masks and cluster-count area <a name="survey_geometry"></a>

A survey area specifies how much sky was observed; it does not describe
holes, disconnected regions or the pairs lost near a boundary. Three
optional settings, `mask_cl`, `mask_pair_correlation` and
`cluster_area_table`, let `forecast.compute_forecast` and
`forecast_cluster.compute_forecast` use more of that information.

The C guide's
[footprint settings table](../../cosmolike/covariances/README.md#notebooks)
lists what each one holds and changes, and which forecasts accept it.

In a notebook, put these inputs into the `settings` mapping that the
adapter's `configuration` returns, then pass that mapping to the adapter's
`compute` (for lsst_y1, `lsst_y1_covariance.configuration` and
`lsst_y1_covariance.compute`). The command-line covariance YAML accepts
the same three arrays under `covariance:`.

The three inputs are physical, so the accuracy boost does not alter their
values. The saved forecast includes the supplied arrays and resolved area.
The subsections below give the conventions and checks of each input.

## A binary-mask spectrum <a name="mask_spectrum"></a>

Read the raw spectrum of a common binary survey mask with
`cov.load_mask_cl(filename=mask_file)`, where `cov` is
`cosmolike_notebook_utils.covariance`. The text file must contain two
columns: contiguous multipoles starting at zero, and their raw power. For
a binary mask with solid angle $`\Omega`$, the monopole obeys

```math
C_0^W=\frac{\Omega^2}{4\pi}.
```

Do not divide the spectrum by this monopole, by area, or by sky fraction.
The area derived from the monopole must agree with `area_deg2` within
0.1%; all covariance terms then use that monopole area.

General object weights do not satisfy this geometric interpretation. The
caller must establish that the mask is binary: the spectrum alone cannot
prove that. A spectrum shorter than `mask_ell_max + 1` is treated as band
limited and padded with zeros; a longer spectrum is rejected rather than
silently truncated.

## A pair-availability factor <a name="pair_factor"></a>

The pair factor $`w_W`$ is one finite, positive, bin-averaged number per
angular bin, normalized to the number of pairs expected without boundary
losses. For angular bin $`[\theta_-,\theta_+]`$, its
ordered-pair area is

```math
A_{\rm pair}=\Omega\,2\pi
(\cos\theta_- - \cos\theta_+)\,w_W.
```

Multiplication by the two catalog densities gives the ordered-pair count;
no additional factor of two belongs here. A measured factor must use this
normalization and these bin edges; a raw full-sky mask correlation has a
different normalization. The calculation uses the sine identity for the
cosine difference to keep precision in narrow bins.

See [Troxel et al., Eq. 6](https://arxiv.org/abs/1804.10663) for the role
of pair counts in shape-noise covariance. A single supplied factor
applies to every catalog pair. Catalog-dependent footprints and nonuniform
object weights need their own pair counts, which this input does not
provide.

A mask-only factor omits the source-clustering contribution in that
paper's Eq. 6. If a measured galaxy-pair factor already includes
clustering, do not multiply by that contribution again.

The signal-signal and mixed signal-noise Gaussian terms keep their area
approximation, and cNG keeps its inverse-area scaling. Supplying a mask
spectrum does not implement general Gaussian mask-mode coupling.
Supplying measured pairs does not provide an SSC mask: without `mask_cl`,
SSC still uses the cap. Measured pair areas are evaluated directly,
without the harmonic pair reconstruction.

## The cluster-count area <a name="cluster_area"></a>

A depth-limited cluster catalog can cover less sky at high redshift.
The table `cluster_area_table` has two columns: redshift, strictly
increasing, and count-survey area in square degrees. Linear interpolation
of the table (read it with `np.loadtxt`) supplies each shell's area in
both the expected count and its abundance response. The table must cover
every shell with selected clusters.

The count-count SSC uses a cap of that shell's area; if its area equals
the two-point area, it reuses the supplied two-point mask instead. A
zero-area shell contributes no counts.

The count/two-point SSC still approximates the cross-window long-mode
variance by the two-point variance: an area table cannot determine the
actual cross-spectrum of two footprints. With the two auto variances
$`V_N`$ (counts) and $`V_2`$ (two-point), this approximation gives the
window matrix

```math
\begin{pmatrix}V_N&V_2\\V_2&V_2\end{pmatrix}.
```

Its determinant is $`V_2(V_N-V_2)`$. If the count variance is smaller,
the assumed cross term violates the Cauchy-Schwarz bound and the forecast
raises an error. It does not clip the covariance or change an eigenvalue.

Passing this check establishes algebraic consistency, not the accuracy of
the distinct-footprint approximation. The forecast archive records this
omitted cross-spectrum whenever an area table is supplied.

# Appendices about the numerical tables <a name="appendix_numerics"></a>

## FAQ: Why do refined tables keep their old nodes? <a name="node_retention"></a>

The interpolation grids keep their old nodes when the boost doubles. For
example, a table with 16 points has 15 intervals; splitting each interval
gives 31 points. Using 32 points across the same range would move every
interior node. A linear interpolant then changes where its slope jumps,
which can make the error oscillate as resolution increases.

This node-retention rule applies to interpolation tables. Gauss-Legendre
quadrature nodes and weights change together when its order increases;
they are tested separately ([Quadrature levels](#quadrature_levels)).

## FAQ: How is the cNG multipole table built? <a name="ng_ell_table"></a>

The resolved `ng_ell` array contains the matter-response and trispectrum
samples. Its spacing is uniform in $`\ln(\ell+1/2)`$. When the signal
cutoff grows, the table extends on the same grid instead of stretching
existing intervals.

The last table node may lie beyond that cutoff to bracket the last signal
mode; it does not add modes to the observable. Fourier forecasts trim
unused upper samples without moving the remaining nodes. The saved
settings include the actual array, so the interpolation grid is
reproducible.

# Appendices about the package files <a name="appendix_files"></a>

## FAQ: What do the reference calculations compute? <a name="reference_modules"></a>

Each reference calculation is an oracle: a separate, usually slower
implementation of one covariance ingredient. The calculations use NumPy,
SciPy and mpmath with their own quadratures or algebra, so a comparison
does not repeat the C algorithm.

They are test code, kept in
[shared_test_units/covariance_suites/reference.py](../../shared_test_units/covariance_suites/reference.py)
with one section per ingredient. Production assembly never calls them.

**Table 5.** The sections of `reference.py`, what each computes and the C
file and functions of `cosmolike/covariances/` that compute the same
quantity.

| What the section computes | Matching C file |
| --- | --- |
| Gaussian (Wick) covariance, its projection and annulus kernels | `gaussian_cov.c` |
| Bin-averaged Legendre and spin-2 angular kernels | `gaussian_cov.c` (`realspace_operator_cov`) |
| Ordered pair area of a spherical-cap footprint | `gaussian_cov.c` (`mask_pair_area_cov`) |
| SSC cap mask spectrum, shell weight, shell response and projection | `nongaussian_cov.c` (`ssc_mask_variance_cov`, `ssc_shell_response_cov`) and `gaussian_cov.c` (`gaussian_project_cov`, the projection) |
| Limber field spectra and lensing efficiency | `spectra_cov.c` |
| Halo mass moment $`I_{11}`$ and the five pair moments | `nongaussian_cov.c` (`halo_moments_cov`) |
| Tree-level kernels, Wick-diagram sums and planar angle averages of the cNG term | `nongaussian_cov.c` (`tree_averages_cov`) |
| Halo partitions of the cNG trispectrum | `nongaussian_cov.c` (`halo_trispectrum_cov`) |

The covariance component tests
([Covariance tests](../../shared_test_units/README.md#covariance)) give
each section of Table 5 the same inputs as its C file and compare their
outputs.

## FAQ: Which names do the selected cluster moments use? <a name="cluster_moments"></a>

`interface.covariance_cluster_moments` returns the selected cluster mass
moments by physical name:

- `density` and `biased_density` have shape `[state,selection]`;
- `J01` and `J11` have shape `[state,selection,k]`;
- `J02`, `J03_KKQ` and `J03_KQQ` have shape `[state,selection,kpair]`.

The count-matter helper `forecast_cluster.count_matter_cross` reads `J11`
and `J02` directly.

## FAQ: What does precision.py compute? <a name="precision"></a>

The shared `precision.py` module implements sample-covariance corrections
and the precision-matrix expansion of
[Friedrich & Eifler](https://arxiv.org/abs/1703.07786). It consumes arrays
supplied by the project; it neither loads DES data nor calls a physical
model.

The des_3pcf project's `EXAMPLE_COVARIANCE_PME.ipynb` illustrates the
analytic-plus-simulation calculation with an explicitly synthetic
covariance ensemble. The same module holds the eigenvalue diagnostics
`covariance_modes` and `compare_covariances`
([Interpolation and numerical checks](#interpolation_and_numerical_checks)).
