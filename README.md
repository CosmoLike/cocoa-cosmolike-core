# Table of contents

1. [Overview](#overview)
2. [Quick start: the standalone Python package](#standalone)
3. [Running a likelihood example](#likelihood)
4. [Running the notebooks](#notebooks)
5. [Finding the code](#files)
6. [Covariance calculations](#covariance)
7. [Shared Python tools](#python)
8. [Running the tests](#tests)

### Common questions

9. [Appendices about the physics](#appendix)
   1. [FAQ: How is a data vector calculated?](#prediction)
   2. [FAQ: How do halos use massive neutrinos?](#neutrinos)
   3. [FAQ: What does the cluster code calculate?](#clusters)
10. [Appendices about units and accuracy settings](#appendix_numerics)
   1. [FAQ: Which units do the interfaces use?](#units)
   2. [FAQ: Which accuracy settings are available?](#accuracy_settings)
   3. [FAQ: How are accuracy and parallelism controlled?](#numerics)
   4. [Can one process run two models at once?](#model-state)
11. [Appendices about the covariance](#appendix_covariance)
    1. [FAQ: Why does the cNG read the power spectrum in log k?](#logk)
    2. [FAQ: What establishes a usable covariance?](#positivity)

# Overview <a name="overview"></a>

This repository contains the C calculations, C++ interfaces and shared
Python tools used by Cocoa's
CosmoLike projects. A project supplies its survey data, redshift bins,
likelihood configuration and compiled Python interface. This repository
supplies the calculations that those projects share.

The principal observables are galaxy clustering, galaxy–galaxy lensing
and cosmic shear, collectively called **3x2pt**. Galaxy clustering
measures correlations of galaxy positions. Galaxy–galaxy lensing measures
background-galaxy distortions around foreground galaxies. Cosmic shear
measures correlations between the distortions of background galaxies.

**Table 1.** The three 3x2pt measurements and their statistics.

| Measurement | Angular spectrum | Real-space statistic |
| --- | --- | --- |
| Galaxy clustering | $`C_\ell^{gg}`$ | $`w(\theta)`$ |
| Galaxy–galaxy lensing | $`C_\ell^{g\gamma}`$ | $`\gamma_t(\theta)`$ |
| Cosmic shear | $`C_\ell^{\gamma\gamma}`$ | $`\xi_+(\theta),\xi_-(\theta)`$ |

A **data vector** collects these measurements across angular scales and
redshift-bin pairs. Its theoretical prediction is their expected mean.
A **covariance matrix** describes how their fluctuations are related.
The likelihood uses a supplied covariance to compare the prediction with
the data; constructing that covariance is a separate calculation.

Two terms recur throughout this guide. A **fiducial point** is the
chosen set of parameter values at which a prediction or comparison is
made. A **nuisance parameter** models an uncertainty in the relation
between cosmology and the measured quantities (galaxy bias,
photometric-redshift shifts, shear calibration or intrinsic alignments)
and is varied alongside the cosmological parameters.

The core also contains halo-model and halo-occupation calculations and
two optional modules: one for cross correlations with CMB lensing
(gravitational lensing of the cosmic microwave background) and one for
galaxy clusters. Which observables and model options are available in an
analysis depends on the project's interface and likelihood.
[Krause & Eifler](https://arxiv.org/abs/1601.05779) describe the
CosmoLike multiprobe framework.

On a first visit, read in this order: the observables above; the
[data-vector FAQ](#prediction), which defines the Limber projection and
the intrinsic-alignment models NLA and TATT; the
[units FAQ](#units); then [one project example](#likelihood). After
that first pass, the [data-vector source guide](cosmolike/README.md)
explains the calculation behind the example, and the remaining sections
are reference material for particular calculations.

> [!NOTE]
> Each project provides a real/Fourier G+SSC+cNG notebook for its galaxy
> and shear fields ([Covariance calculations](#covariance) defines the
> three terms: Gaussian, super-sample and connected non-Gaussian).
>
> - Gaussian spectra support non-Limber gg/gs and NLA/TATT, retaining
>   every internal cross-bin spectrum.
> - SSC/cNG keep their zero-IA Limber model.
> - Forecasts use massless neutrinos and a spherical-cap footprint: an
>   idealized round survey patch, not a measured sky mask.
> - Numerical and Fisher convergence remain to be established before
>   inference.
>
> DES cluster also has a joint angular 6x2pt+N forecast with explicitly
> limited cluster cNG and count-cross approximations. The DES × Planck
> project forecast covers the optical probes. The standalone
> [synthetic CMB example](examples/README.md#des_cmb) also computes a
> Gaussian covariance for CMB lensing and its optical cross-correlations.

# Quick start: the standalone Python package <a name="standalone"></a>

The pip distribution is `cosmolike-core`. Import it in Python with
`import cosmolike_core as cl`. The package uses the same native kernels
as Cocoa. It lets a reader explore synthetic galaxy
samples, data-vector predictions and covariance calculations without
installing Cocoa. A released survey likelihood is not part of the
package: the [next section](#likelihood) evaluates one through its
Cocoa project.

The package supports CPython 3.10 through 3.12 and is not published on
PyPI. A fresh clone of this repository contains no binary wheels, so
the commands below expect a compatible, repaired wheel in `wheelhouse/`
for your Python and machine. If you build from source, follow the
[native build instructions](STANDALONE.md#build-from-source): the build
writes an unrepaired wheel to `dist/`, and the repair step bundles the
shared libraries into the wheel you place in `wheelhouse/`. Run the
commands from the root of this repository.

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

**Step :five:** Keep the linear algebra libraries on one thread so they do
not start a second set of workers inside a calculation.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_DYNAMIC=FALSE
```

**Step :six:** Compute the Roman Fourier spectra and covariance,
then draw the figures. The wheel includes OpenMP. Here `--threads 4`
requests four OpenMP threads.
Use `--threads 8` if you have eight cores available. For a Python
session, see [OpenMP in Python](STANDALONE.md#openmp-in-python).

```bash
python examples/roman_fourier_3x2pt.py --threads 4 --output roman_fourier.npz --plots plots
```

The last command saves the synthetic Roman Fourier prediction and
covariance in `roman_fourier.npz` and writes five figures to `plots/`.
Each panel shows one redshift bin at the same cosmology. The factor
$`\alpha`$ printed in the corner multiplies the plotted spectrum.
The MCMC model evaluates each curve at 15 logarithmic band centers.
The covariance counts the modes in each band. Thirteen bands per
galaxy bin survive the multipole cut.

![Roman Fourier galaxy clustering in eight redshift bins with the notebook's per-panel scale factors.](examples/figures/roman_fourier_3x2pt_clustering.png)

The [examples guide](examples/README.md#plots) shows how to redraw the
figures from a saved archive and explains the seven synthetic surveys.
For calculations alone, omit `--plots plots` and install only the
`camb` extra. [CosmoLike Core for Python](STANDALONE.md) is the
detailed reference: building wheels, dependency bounds, the CAMB
adapter, units and state rules, and the examples installed inside the
package.

# Running a likelihood example <a name="likelihood"></a>

We assume users have installed Cocoa and its LSST Y1 project using the
Cocoa installation guide (Cocoa's main README, section "Installation of core packages"),
activated the Conda environment with `conda activate cocoa`, and opened
Bash in `cocoa/Cocoa`. The core is compiled through each project; it is
not a standalone likelihood executable. A released survey likelihood
therefore always runs through its Cocoa project, as in this section.
The pip package of the [quick start](#standalone) is for exploring
synthetic samples and covariance calculations; it does not evaluate a
released survey likelihood.

**Step :one:**: activate Cocoa's private Python environment.

    source start_cocoa.sh

**Step :two:**: compile the LSST Y1 interface against this core.

```bash
unset IGNORE_COSMOLIKE_LSST_Y1_CODE
```

```bash
source ./projects/lsst_y1/scripts/compile_lsst_y1.sh
```

The `unset` is required: the compile script does nothing while the key
`IGNORE_COSMOLIKE_LSST_Y1_CODE` is set, which Cocoa's installation can
leave in place.

**Step :three:**: set the OpenMP threads (below, 8) and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 OMP_PROC_BIND=disabled OMP_PLACES=cores OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

**Step :four:**: evaluate the LSST Y1 cosmic-shear likelihood.

    cobaya-run ./projects/lsst_y1/EXAMPLE_EVALUATE1.yaml

The YAML file selects the cosmology, nuisance parameters, data, covariance
and numerical settings. Its `evaluate` sampler computes the likelihood
once, at the parameter point the YAML's override block specifies; it does
not fit parameters or draw a posterior chain.

The run prints the evaluated parameter values with the resulting
likelihood and posterior scores, and writes them under the prefix
`projects/lsst_y1/chains/EXAMPLE_EVALUATE1`. The two scores differ by the
priors: the likelihood compares prediction with data, the posterior also
includes the prior densities at that point.

A completed run with a finite score establishes that the configured
calculation ran; it does not establish that the evaluated model fits the
data well. Other surveys have their own examples
and compilation scripts; see the
Cocoa project guide (`Cocoa/projects/README.md` in Cocoa).

> [!TIP]
> For the other LSST Y1 observables and sampler examples, see the
> LSST Y1 project guide (the lsst_y1 project's README).

# Running the notebooks <a name="notebooks"></a>

We assume users have installed Cocoa and LSST Y1, run `conda activate cocoa`,
and are using Bash in `cocoa/Cocoa`.

**Step :one:**: activate Cocoa's private Python environment.

    source start_cocoa.sh

**Step :two:**: compile the interface for the chosen notebook.

For the data-vector notebooks:

```bash
unset IGNORE_COSMOLIKE_LSST_Y1_CODE
```

```bash
source ./projects/lsst_y1/scripts/compile_lsst_y1.sh
```

For `EXAMPLE_EVALUATE_COVARIANCE.ipynb`, enable covariance generation:

```bash
unset IGNORE_COSMOLIKE_LSST_Y1_CODE IGNORE_COSMOLIKE_LSST_Y1_COVARIANCE
```

```bash
source ./projects/lsst_y1/scripts/compile_lsst_y1.sh
```

**Step :three:**: start Jupyter.

    jupyter notebook --no-browser --port=8888

**Step :four:**: open the URL printed by Jupyter and choose a notebook.

**Table 2.** The LSST Y1 example notebooks.

| Notebook in `projects/lsst_y1/` | Purpose |
| --- | --- |
| `EXAMPLE_EVALUATE1.ipynb` | Calculate and inspect cosmic-shear predictions. |
| `EXAMPLE_EVALUATE2.ipynb` | Calculate and inspect the joint 3x2pt prediction. |
| `EXAMPLE_EVALUATE3.ipynb` | Compare baryonic-feedback models on the 3x2pt prediction. |
| `EXAMPLE_EVALUATE_COVARIANCE.ipynb` | Construct, refine and plot real/Fourier G, SSC, cNG and total covariances. |

**Step :five:**: select **Kernel → Restart Kernel and Run All Cells**.

The covariance notebook uses the project's five lens and five source
redshift distributions and retains all 3x2pt measured rows. Its survey
assumptions are explicit in
`projects/lsst_y1/covariance/lsst_y1_covariance.py`; instructions are in
that folder's `README.md`. It does not overwrite the likelihood covariance.

# Finding the code <a name="files"></a>

Within a Cocoa installation this repository is located at
`Cocoa/external_modules/code/cosmolike_core/`. Paths below are relative
to this repository. The C headers describe the available calls; function
comments define their inputs, units and equations. Table 3 lists where
each responsibility lives.

**Table 3.** Where each responsibility lives in the repository.

| Folder or file | Responsibility |
| --- | --- |
| [cosmolike/](cosmolike/README.md) | Source guide to data-vector physics, halo statistics, cluster extensions and C++ interfaces. |
| [cosmolike/covariances/](cosmolike/covariances/README.md) | Covariance components with their own numerical grids and integrations. |
| [cosmolike/3pcf/](cosmolike/3pcf/README.md) | Physical three-point predictions and the declared joint covariance model, with separate production and notebook adapters. |
| [cosmolike/pk_1loop/](cosmolike/pk_1loop/README.md) | The one-loop redshift-space galaxy power spectrum and its multipoles. |
| [cosmolike/nonlimber/](cosmolike/nonlimber/README.md) | The non-Limber projections of galaxy clustering and galaxy–galaxy lensing at low multipoles. |
| [cosmolike/cmb_data_vector/](cosmolike/cmb_data_vector/README.md) | The cross correlations of galaxies and shear with CMB lensing, and the CMB-lensing auto spectrum. |
| [cosmolike/cluster_data_vector/](cosmolike/cluster_data_vector/README.md) | Cluster counts, cluster clustering and cluster lensing, and their joint data vector with the 3x2pt blocks. |
| [cfastpt/](cfastpt/) | C implementation of FAST-PT mode-coupling integrals. |
| [theory/](theory/) | Cobaya theory modules: [bacco_bispectrum/](theory/bacco_bispectrum/README.md) and [bihalofit/](theory/bihalofit/README.md). |
| [cosmolike_notebook_utils/](cosmolike_notebook_utils/) | Shared cosmology preparation, plotting, Fisher and covariance tools. |
| [cocoa_hybrid_sampling.py](cocoa_hybrid_sampling.py) | Shared CPU/MPI hybrid minimization, profiles and Nautilus entry points, reading each project's evaluate YAML. |
| [shared_test_units/](shared_test_units/README.md) | Shared code of the project tests: loading the stored snapshot, worker processes and the measurement helpers. |
| [shared_test_units/suites.py](shared_test_units/suites.py) | Factories that build the shared test classes for one project; their docstrings are the test reports' documentation. |
| [shared_test_units/figures.py](shared_test_units/figures.py) | The shared diagnostic figures of the data-vector checks (photo-z conventions, N-random-models). |
| [shared_test_units/covariance_fom_and_checks.py](shared_test_units/covariance_fom_and_checks.py) | The shared per-project covariance forecast check. |
| [shared_test_units/covariance_suites/reference.py](shared_test_units/covariance_suites/reference.py) | Independent numerical implementations that the covariance component tests compare with the compiled covariance code. |
| [shared_test_units/redshift_checks.py](shared_test_units/redshift_checks.py), [shared_test_units/figures.py](shared_test_units/figures.py) | The n(z) reconstruction comparison, its opt-in study driver and figures, and the n(z) selection cache round-trip checks. |
| [log.c/](log.c/README.md) | C logging library. |

The testing modules divide the work in one direction: a project's
adapter, `tests/cocoa_test_utils.py`, supplies its survey configuration,
the shared factories in `shared_test_units/suites.py` construct the test
classes from it, and `shared_test_units/harness.py` runs each model
build in a worker process that owns the initialized compiled state.
Ordinary `pytest` runs only read the stored references and never modify
files under `tests/frozen/`.

## Data-vector C files

**Table 4.** The data-vector C sources and what each computes.

| Source | What to look for |
| --- | --- |
| [cosmo3D.c](cosmolike/cosmo3D.c) | Supplied power spectra, distances and growth; FFTLog mass variances and their mass derivatives. |
| [redshift_spline.c](cosmolike/redshift_spline.c) | Lens/source redshift distributions, photo-z changes and allowed tomographic pairs. |
| [radial_weights.c](cosmolike/radial_weights.c) | Galaxy-density and lensing weights along the line of sight. |
| [cosmo2D.c](cosmolike/cosmo2D.c) | Limber angular spectra, the choice between the Limber and non-Limber routes, full-sky real-space transforms and angular-bin averages. Includes the cross-bin galaxy pair spectra of the [thin-bin clustering extensions](cosmolike/README.md#thin_bins). |
| [nonlimber/](cosmolike/nonlimber/README.md) | The non-Limber galaxy clustering and galaxy–galaxy-lensing spectra: the shared FFTLog transforms, the FKEM split and the low-rank clustering engine of the thin-bin extensions. |
| [bias.c](cosmolike/bias.c) | Galaxy-bias parameters and redshift dependence, including the redshift-space counterterm $`\alpha_2`$ and the orientation-dependent selection $`A_{\rm sel}`$. |
| [IA.c](cosmolike/IA.c) | Intrinsic-alignment amplitudes and their redshift parameterizations. |
| [pt_cfastpt.c](cosmolike/pt_cfastpt.c) | Perturbation-theory and intrinsic-alignment tables built with the shared C FAST-PT engine. |
| [halo_model/halo.c](cosmolike/halo_model/halo.c) | Halo abundance, bias, concentration, profiles and galaxy occupation. |
| [halo_model/halo_ia.c](cosmolike/halo_model/halo_ia.c) | Halo-model intrinsic alignment: the red-central fraction and the one-halo alignment of satellite galaxies. |
| [halo_model/halo_profile.c](cosmolike/halo_model/halo_profile.c), [halo_model/halo_profile.h](cosmolike/halo_model/halo_profile.h) | The table of the Fourier-space truncated NFW halo profile read by the halo model, the cluster module and the three-point covariance. |
| [baryons.c](cosmolike/baryons.c) | Baryonic modifications of the matter power spectrum. |
| [cosmo2D_scuts.c](cosmolike/cosmo2D_scuts.c) | Responses to physical wavenumber and the IR/UV (large-scale/small-scale) split of the Fourier clustering, galaxy–galaxy-lensing and cosmic-shear spectra and of $`w(\theta)`$, used to diagnose which scales contribute to a data-vector point ([the two criteria](cosmolike/README.md#physical-scale-cuts)). |
| [basics.c](cosmolike/basics.c) | Integration, interpolation, allocation and numerical utilities. |
| [structs.c](cosmolike/structs.c), [structs.h](cosmolike/structs.h) | Shared cosmological, survey, nuisance and numerical state. |

The cluster files are described [separately below](#clusters), and the
CMB-lensing files in the [CMB-lensing guide](cosmolike/cmb_data_vector/README.md).
Covariance C implementations live inside `cosmolike/covariances/` and end
in `_cov.c`.
Additional covariance cross-bin calculations belong there, so their
requirements do not change data-vector pair selection or integration grids.

## C++ interfaces: production and notebooks

The notebook API uses **Armadillo**, a C++ library for vectors,
matrices and three-dimensional arrays called cubes: spectra, halo
quantities and covariance components appear as arrays with named
physical axes.

C++ is a thin connecting layer. **pybind11** exposes the notebook
functions to Python, and **CARMA** converts between Armadillo and NumPy
arrays. The numerical calculations remain in the shared C code.

The C files own the numerical calculations. Two C++ layers expose those
same calculations for different uses:

**Table 5.** The two C++ layers over the shared C code.

| Layer | Intended use | Array handling |
| --- | --- | --- |
| `_interface` | Command-line runs and production likelihoods. | Keep numerical work in C and avoid notebook conversions. The covariance production path borrows contiguous NumPy inputs directly. |
| `_wrapper` | Jupyter exploration and intermediate quantities. | Accept and return named Armadillo vectors, matrices and cubes. Copies are acceptable in this exploratory layer. |

**The wrappers are adapters, not a second numerical implementation.**
Integration, SIMD arithmetic, table building and matrix-assembly loops
belong in the shared C code. A fix to a physical calculation must therefore
reach both entry points without being implemented twice.

For example, both covariance paths call `gaussian_matrix_cov`:

```text
Command-line script -> production _interface -> shared covariance C
Jupyter notebook    -> Armadillo _wrapper    -> shared covariance C
```

> [!WARNING]
> **CLI for production; notebook wrappers for exploration.**
>
> Run production and HPC calculations from YAML through the optimized
> `_interface` bindings. Notebook `_wrapper` APIs expose intermediate
> quantities for exploration; copying and rearranging their arrays adds
> overhead. Both routes call the same C kernels.
>
> Use project CLI entry points as the production performance baseline.

### Production interface

The production interface has one source per physics area, named after
the C file whose state its setters fill: `cosmo3D_interface.cpp` installs
the cosmology, `bias_interface.cpp` the galaxy-bias model, and so on. The
[production-interface table](cosmolike/README.md#interfaces) of the source
guide lists them. `basics_interface.cpp` holds the helpers they share,
such as the table reader and the cache-key generator.

[generic_interface.cpp](cosmolike/generic_interface.cpp) sets up a whole
model (`initial_setup`, the validated global accuracy boost, the binning
and the probes), assembles data vectors and evaluates the likelihood.
Per-module `apply_*_accuracy_boost` calls complete the boost. Its header
includes every physics interface. The interface reads supplied text or
packed `.npy` likelihood covariances; it does not generate a new survey
covariance.

Covariance command-line scripts use the project's `ci.covariance`
submodule. This path bypasses the Armadillo notebook wrappers. Inputs use
contiguous NumPy storage; returned arrays own their values.

**Table 6.** The covariance production interfaces.

| Covariance production source | Boundary it exposes |
| --- | --- |
| [spectra_interface_cov.cpp](cosmolike/covariances/spectra_interface_cov.cpp) | Radial inputs and all-pairs angular spectra. |
| [gaussian_interface_cov.cpp](cosmolike/covariances/gaussian_interface_cov.cpp) | Integration rules, mask pair area, real-space and band-power transforms, pair noise and complete Gaussian matrices through the shared C assemblers. |
| [nongaussian_interface_cov.cpp](cosmolike/covariances/nongaussian_interface_cov.cpp) | Super-sample variance and shell responses, halo moments, matter power, tree-level averages, halo trispectra and responses, and connected projections. |
| [cluster_interface_cov.cpp](cosmolike/covariances/cluster_interface_cov.cpp) | Selected-cluster quantities and count components. |

The shared Python survey workflow prepares inputs, calls these interfaces
and combines G, SSC and cNG. Each project's
`covariance/compute_covariance.py` runs that workflow with its
`EXAMPLE_EVALUATE_COVARIANCE.yaml` and saves the components without Jupyter.
Cobaya reads the YAML's familiar `theory`, `params`, `sampler: evaluate`
and `output` blocks; the driver evaluates one specified cosmology.

### Notebook wrappers

Wrappers expose individual calculation steps for inspection: spectra,
halo moments, radial windows, integration operators and matrix components.
Their C++ signatures document the physical axes and units.

**Table 7.** The notebook wrappers.

| Notebook wrapper | Quantities to inspect |
| --- | --- |
| [cosmo2D_wrapper.cpp](cosmolike/cosmo2D_wrapper.cpp) | Angular spectra and real-space correlations. |
| [cosmo3D_wrapper.cpp](cosmolike/cosmo3D_wrapper.cpp) | Growth factor and linear and nonlinear matter power. |
| [bias_wrapper.cpp](cosmolike/bias_wrapper.cpp) | One-loop galaxy-bias templates of C-FAST-PT. |
| [halo_model/halo_wrapper.cpp](cosmolike/halo_model/halo_wrapper.cpp) | Galaxy-matter and galaxy-galaxy halo spectra (`p_gm_cpp`, `p_gg_cpp`) and HOD setters (`set_HOD_cpp`, `set_nuisance_hod_cpp`). |
| [halo_model/halo_ia_wrapper.cpp](cosmolike/halo_model/halo_ia_wrapper.cpp) | Halo-model intrinsic-alignment fractions, windows and spectra. |
| [cosmo2D_scuts_wrapper.cpp](cosmolike/cosmo2D_scuts_wrapper.cpp) | Scale-response diagnostics. |
| [spectra_wrapper_cov.cpp](cosmolike/covariances/spectra_wrapper_cov.cpp) | Covariance spectra and their radial windows. |
| [gaussian_wrapper_cov.cpp](cosmolike/covariances/gaussian_wrapper_cov.cpp) | Integration rules, masks, transforms, pair noise and Armadillo access to the shared Gaussian matrix assemblers. |
| [nongaussian_wrapper_cov.cpp](cosmolike/covariances/nongaussian_wrapper_cov.cpp) | Super-sample responses, halo moments, tree-level averages, trispectra and connected projections. |
| [cluster_wrapper_cov.cpp](cosmolike/covariances/cluster_wrapper_cov.cpp) | Count shells, cluster spectra and selected halo moments. |

The Python bindings convert notebook arrays to Armadillo without changing
the caller's arrays or views. Outputs remain valid after later calls.
This convenience costs copies; production covariance runs avoid them.

### Project bindings and optional compilation

Each project registers its entry points in `interface/interface.cpp` and
selects sources in `interface/MakefileCosmolike`. The project exposes both
covariance paths only when covariance generation is enabled.

The default build includes the covariance kernels and bindings: each
project's `IGNORE_COSMOLIKE_<PROJECT>_COVARIANCE` export ships commented
out in `Cocoa/set_installation_options.sh`. Exporting the key and
recompiling omits them; `ci.has_covariance` reports the compiled mode.

Ordinary likelihoods still read and invert supplied covariance matrices
in a build that omits covariance generation. See the
[covariance source guide](cosmolike/covariances/README.md) for the shared
C calculations and their physical assumptions.

# Covariance calculations <a name="covariance"></a>

The calculation separates three contributions:

```math
\mathcal C = \mathcal C^{\mathrm G}
           + \mathcal C^{\mathrm{SSC}}
           + \mathcal C^{\mathrm{cNG}}.
```

The Gaussian term describes fluctuations determined by two-point spectra,
including galaxy shot noise and intrinsic shape noise. SSC, or
**super-sample covariance**, describes how fluctuations larger than the
survey change the structures observed inside it. The connected
non-Gaussian term, cNG, describes the remaining connected four-point
correlations. [Takada & Hu](https://arxiv.org/abs/1302.6994) explain the
background-response description of SSC.

The [covariance physics guide](cosmolike/covariances/README.md) derives
the equations, conventions and approximations for each component.

**Table 8.** The covariance C sources.

| C source | Calculation |
| --- | --- |
| [spectra_cov.c](cosmolike/covariances/spectra_cov.c) | Common radial windows, all lens/source Limber cross spectra, shared-plan FFTLog and all-pairs Gaussian gg/gs non-Limber corrections, higher-order TATT E and B spectra from core IA amplitudes and FAST-PT kernels, and the shifted-log linear-power reader of the cNG angle grid ([why log k](#logk)). |
| [gaussian_cov.c](cosmolike/covariances/gaussian_cov.c) | Gaussian spectrum pairings, full-sky bin-averaged real-space transformations and multipole-band weights, angular pair area from the survey footprint, analytic pair noise, and the complete Gaussian matrices and connected projections shared by production and notebook calls. |
| [nongaussian_cov.c](cosmolike/covariances/nongaussian_cov.c) | Halo mass integrals, angular averages of gravitational mode-coupling terms, halo trispectrum contributions and matter-power responses, and the mask-dependent background variance with projected responses. |
| [cluster_cov.c](cosmolike/covariances/cluster_cov.c) | Cluster count shells, selected halo moments and cluster spectra with their non-Limber correction. |

A covariance between measured spectra AB and CD requires the crossed
spectra AC, BD, AD and BC. Some of those spectra may be excluded from the
data vector. Their absence from the list of measured observables does not
make their contribution to the covariance zero.

The LSST Y1 notebook combines these tools into real-space and Fourier
G+SSC+cNG forecasts with full-sky angular-bin averages and spherical-cap
pair noise. Gaussian gg/gs can use non-Limber spectra and NLA/TATT;
SSC/cNG retain their zero-IA Limber model. The forecast specifies number
densities and massless neutrinos explicitly. The cap is an example
footprint, not a measured survey mask.

Gaussian physics is selected separately from numerical accuracy:

```python
settings = survey.configuration(
    gaussian={"nonlimber": True, "ia": "NLA", "A1": 0.6},
)
```

The amplitude is an illustrative constant; a list supplies one value per
source bin. TATT also accepts `A2` and `B_TA`. Its B modes enter real-space
shear covariance with the appropriate xi+/xi- signs. The CLI uses the same
mapping under `covariance.gaussian` in its Cobaya-style YAML.

The joint selected-cluster forecast retains its separate Limber, zero-IA
restriction. Its galaxy/shear-only adapter supports these Gaussian options.

The notebook's configuration cell exposes one covariance accuracy setting:

```python
settings = survey.configuration(accuracy_boost=1)
```

Here `survey` is the LSST Y1 adapter imported by the notebook.

The supported boosts are 1, 2, 4 and 8. They refine multipole cutoffs and
interpolation tables from the baseline in each project's
`covariance/default.yaml`.

A separate `integration_accuracy` selects fixed quadrature rules: levels
0/1/2/3/4/5/6/7 use 96/128/256/512/1024/2048/4096/8192 nodes per panel.
GSL (the GNU Scientific Library) supplies one Gauss–Legendre rule over
each physical panel, generating the nodes and weights when a stored table
is unavailable.

The global boost leaves this rule unchanged. Wide angular bins use several
panels to resolve oscillations. Neither setting reruns CAMB or changes the
likelihood's YAML files.

With `boosts = [1, 2]`, the notebook refines fixed physical inputs and
plots changes in correlations, error bars and covariance entries. It also
compares variance ratios across all matrix directions. The highest tested
boost is a numerical comparison reference, not a guarantee of convergence.

The DES cluster notebook also uses
[`forecast_cluster.py`](cosmolike_notebook_utils/covariance/forecast_cluster.py)
to assemble every row of the angular cluster
$`6\times2\mathrm{pt}+N`$ layout (a full matrix layout under declared
approximations, not a complete physical model) with
absolute counts, all Gaussian and SSC cross blocks, and the same Y
localization used by its mean model.

Its cluster cNG treats clusters as
linearly biased matter tracers; count cross covariance contains SSC only.
Selected-cluster one-halo cNG and non-SSC count–spectrum terms are omitted
and recorded in each output. The DES cluster running guide (`covariance/README.md` in the des_cluster project, section "Cluster 6x2pt + counts")
explains those limits, the known Y null rows, and the saved row positions.

> [!NOTE]
> The example computes all three covariance components. The shared
> assembler retains separate Gaussian, SSC and cNG model choices.
> Gaussian non-Limber/IA support does not extend those effects into SSC/cNG.
> Survey cutoff, interpolation and Figure-of-Merit checks remain separate.
> The combined matter halo-response and
> trispectrum helpers currently require massless neutrinos; the cb-aware
> halo statistics alone do not supply a massive-neutrino covariance model.

# Shared Python tools <a name="python"></a>

The project `EXAMPLE_EMUL2_MINIMIZE`, `PROFILE` and `NAUTILUS` scripts
share [`cocoa_hybrid_sampling.py`](cocoa_hybrid_sampling.py). Each loads
the matching hybrid evaluate YAML; `--check` evaluates its fiducial
without sampling. The annealed Emcee minimization and profiles include
priors. Nautilus uses Cobaya's independent prior distributions and
includes external prior factors once. MPI ranks own their models locally
and exchange parameter arrays and scalar scores.

See the LSST Y1 hybrid examples (the lsst_y1 project's README, section
"Running Hybrid Cosmolike-ML emulators") for CPU setup, output formats,
convergence limits and multi-node launch steps. The
[sampler regression](shared_test_units/tests/test_emulator_and_native.py)
tests the shared launcher on temporary inputs. Each project's
`tests/README.md` guide runs `--check` on its own hybrid examples.
Neither check establishes full-chain convergence or multi-node scaling.

Two options change how Nautilus generates proposals while keeping the
model and priors fixed:

- `--split-threshold` decides when Nautilus splits the volume that
  encloses its live points. A smaller threshold asks it to try more splits.
- Under MPI, `--parallel-sampler` lets the likelihood workers also train
  the proposal networks and draw proposal points.

New runs use a threshold of `100` and reserve proposal work for the
coordinator. `--resume` inherits both settings from the run YAML. An
explicit `--split-threshold`, `--parallel-sampler` or
`--no-parallel-sampler` changes future proposal work. Already saved points
and bounds are restored from the checkpoint.


The notebooks keep their survey inputs and initialization in their
project. Reusable calculations live here. The shared package does not
import a particular project's compiled module: the caller supplies an
initialized interface or a data-vector function where needed. Table 9
lists the shared Python tools.

**Table 9.** The shared Python tools.

| File or package | Purpose |
| --- | --- |
| [camb_cosmology.py](cosmolike_notebook_utils/camb_cosmology.py) | Run CAMB and prepare linear/nonlinear matter power, cb power, growth and distance tables for the interface. |
| [plot_datavectors.py](cosmolike_notebook_utils/plot_datavectors.py) | Plot tomographic galaxy and shear predictions and baryonic changes. |
| [plot_datavectors_cluster.py](cosmolike_notebook_utils/plot_datavectors_cluster.py) | Plot the cluster observables. |
| [plot_diagnostics.py](cosmolike_notebook_utils/plot_diagnostics.py) | Show which physical wavenumbers contribute to a prediction, plot the scale cut of each tomographic bin against $`k_{\mathrm{max}}`$ at $`z = 0`$, and plot elapsed times and speedups from supplied OpenMP thread-scaling records. |
| [fisher.py](cosmolike_notebook_utils/fisher.py) | Calculate numerical derivatives, Fisher matrices, priors, marginalized Figures of Merit and forecast contours. |
| [caches.py](cosmolike_notebook_utils/caches.py) | Read a notebook result saved in the project's `chains/`, or compute and save it when the file is missing. Group tomographic bins into derivative batches and assign independent jobs to MPI ranks. |
| [plot_nz_reconstruction.py](cosmolike_notebook_utils/plot_nz_reconstruction.py) | Redraw the figure of the n(z) reconstruction study from its saved records. |
| [3pcf/](cosmolike_notebook_utils/3pcf/README.md) | Plot three-point shear, aperture-mass and covariance figures from supplied arrays. |
| [covariance/](cosmolike_notebook_utils/covariance/README.md) | Prepare geometry and noise, assemble Gaussian blocks and halo inputs, construct dense interpolation tables and check covariance modes. |
| [plot_covariances.py](cosmolike_notebook_utils/plot_covariances.py) | Plot split correlation matrices, component maps/histograms and angular standard deviations. |

The covariance plots preserve negative correlations and visibly mask
undefined ratios. They do not alter a matrix to make it appear positive.
The split-triangle comparisons follow
[Friedrich et al., Fig. 6](https://arxiv.org/abs/2012.08568); the component
maps and histograms adapt
[Barreira, Krause & Schmidt, Fig. 1](https://arxiv.org/abs/1807.04266).

# Running the tests <a name="tests"></a>

Data-vector tests check predictions against stored references and test
numerical refinement, parameter changes and repeatability. Covariance
tests check the separate numerical components and notebook tools.

## Data-vector tests

We assume users have run `conda activate cocoa`, use Bash in `cocoa/Cocoa`,
and have compiled the LSST Y1 interface.

**Step :one:**: activate Cocoa's private Python environment.

    source start_cocoa.sh

**Step :two:**: set the OpenMP threads (the race checks need at least
two) and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_PROC_BIND=disabled OMP_PLACES=cores OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

**Step :three:**: run the data-vector tests.

    python -m pytest projects/lsst_y1/tests/data_vector

The LSST Y1 data-vector guide,
`projects/lsst_y1/tests/data_vector/README.md`, explains them. The
stored inputs and reference vectors, the snapshot that the frozen checks
compare against, remain under `projects/lsst_y1/tests/frozen/`; the
guide's FAQ "What does this project's snapshot hold?" lists them.

## Covariance tests

We assume users have run `conda activate cocoa`, use Bash in `cocoa/Cocoa`,
and have compiled LSST Y1 with the covariance sources.

**Step :one:**: activate Cocoa's private Python environment.

    source start_cocoa.sh

**Step :two:**: enable and compile covariance generation.

```bash
unset IGNORE_COSMOLIKE_LSST_Y1_CODE IGNORE_COSMOLIKE_LSST_Y1_COVARIANCE
```

```bash
source ./projects/lsst_y1/scripts/compile_lsst_y1.sh
```

**Step :three:**: set the OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_PROC_BIND=disabled OMP_PLACES=cores OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

**Step :four:**: run the covariance tests.

    python -m pytest projects/lsst_y1/tests/covariance

The tests use the normal project extension and tracked independent Python
references. Their file guide is
`projects/lsst_y1/tests/covariance/README.md`. No developer-local library
or external study directory is required.

### The project forecast check <a name="cov_forecast_check"></a>

LSST Y1, Roman real space, Roman Fourier, Roman KL, DES Y3,
DES Y1×Planck and DES cluster each run one shared check,
[shared_test_units/covariance_fom_and_checks.py](shared_test_units/covariance_fom_and_checks.py),
against their own galaxy/shear forecast adapter and compiled bindings,
using the project's redshift files and catalog inputs with small
numerical grids and a few measured rows:

**Table 10.** What the shared per-project forecast check covers.

| Check | Purpose |
| --- | --- |
| Project layout | Verify the full angular and Fourier vector lengths from the measured row map. |
| Accuracy refinement | Keep measurement bins fixed while increasing quadrature resolution. |
| Real-space components | Check finite, symmetric G, SSC, cNG and total matrices for a measured subset. |
| Fourier components | Check the same properties for bandpowers. |
| Thread repeatability | Compare every component bitwise with one and eight OpenMP threads. |
| Positive total | Check variance positivity for every direction of the tested subset. |
| Output archive | Read arrays and resolved survey metadata without pickle. |

These projects also carry the component tests listed in the shared test
units README, section
[Which errors can the component tests catch?](shared_test_units/README.md#cov_checks),
so the independent algebra and projection references run against each
project's own compiled interface. Some projects differ from this set:

- Roman Fourier and Roman KL add a covariance SVD test.
- DES cluster adds its cluster tests.
- DES Y6 keeps only the shared Figure-of-Merit algebra checks and a
  survey-input check.
- DES 3PCF has its own covariance tests.

Use each project's covariance notebook for full matrices and numerical
refinement: subset positivity alone does not establish full-matrix
positivity or parameter-error convergence, and no stored covariance or
reference value is replaced by the check.

A deliberately disabled covariance build reports skips. A skip is not a
successful covariance check; the default build includes covariance.

Each project separates `tests/data_vector` from `tests/covariance`.
[shared_test_units/](shared_test_units/README.md) supplies the data-vector test machinery;
project `tests/cocoa_test_utils.py` files supply their configurations.

## The shared data-vector checks <a name="dv_checks"></a>

Galaxy-survey projects select the shared checks that exercise their probes,
intrinsic-alignment models and power-spectrum sources. The project guide
identifies the inputs, expected results and any project-specific checks.
[Shared testing package](shared_test_units/README.md)

Most families report one number built the same way. Suppose two retained
measurements have mean prediction $`d=(d_1,d_2)^T`$ and covariance
$`C`$: the diagonal of $`C`$ holds each measurement's variance, and an
off-diagonal entry says how their fluctuations occur together. A change
of model or setting gives $`\delta=d_{\rm alt}-d_{\rm base}`$, and

```math
\Delta\chi^2=\delta^T C^{-1}\delta
```

measures the squared size of that change in the survey metric. A value of zero
means the predictions agree on the directions retained by the precision.

Three more terms recur in Table 11. A **frozen reference** is a
saved set of inputs and outputs used to detect changes: the tests
recompute and compare. A **cache** is a saved intermediate result reused
until its inputs change; several checks exist to catch a cache that did
not follow a change. A **race** is an unintended dependence on
concurrent execution, for example two OpenMP workers writing one table.

### Finding a project check <a name="dv_naming"></a>

Start in the project's `tests/data_vector/` folder. A single file can
collect several classes, one per probe or physical comparison. The
following filenames are from LSST Y1.

**Table 11.** The LSST Y1 data-vector test files.

| LSST Y1 file | What it checks |
|---|---|
| `test_examples.py` | [Frozen scores and repeatability](#dv_frozen) for cosmic shear, 3×2pt and 2×2pt. |
| `test_accuracy.py` | [Fiducial numerical refinement](#dv_accuracy), [50-point prediction distances](#dv_nmodels) and native integration settings. |
| `test_fastpt.py` | [CFASTPT and FAST-PT](#dv_fastpt). |
| `test_matter_power.py` | [Nonlinear power](#dv_halofit_ee2), [EE2 implementation](#dv_ee2) and [baryonic feedback](#dv_baryons). |
| `test_nonlimber.py` | [Non-Limber projections](#dv_nonlimber), the [low-rank clustering calculation](#dv_thin_bins) and scale cuts. |
| `test_projection_quadrature.py` | The native radial integration settings for each probe. |
| `test_photoz_conventions.py` | [Photometric-redshift conventions](#dv_photoz). |
| `test_nz_cache_roundtrip.py` | Changes to the [selected redshift distribution](shared_test_units/redshift_checks.py) and recovery of the original prediction. |
| `test_cache_consistency.py` | [Cache updates](#dv_cache_ladder) and [sequences of settings](#dv_sequences) checked against a fresh process. |
| `test_emul2.py` | Frozen hybrid-emulator scores, repeatability, actual theory suppliers and the comparison with CAMB. |

Roman real space uses the same files. The other projects differ:

- DES Y3, Roman Fourier, Roman KL and DES Y1×Planck keep the FAST-PT
  checks inside `test_matter_power.py`.
- DES Y6 uses `test_fastpt.py`, `test_nonlinear.py` and
  `test_baryon_feedback.py`.
- DES Cluster uses `test_fastpt.py` and has no `test_matter_power.py`; its
  `test_examples.py` includes cluster probes and counts.
- The joint LSST Y1×DESI project uses `test_example1.py` for its frozen
  full-vector example.

Each project's data-vector guide gives its collected class names and
applicable masks.

### Frozen references and the race check <a name="dv_frozen"></a>

The shared example checks compare the score at a frozen fiducial and
test repeatability after nine intervening cosmologies. Projects that
run both NLA and TATT perform both checks for each model.

**Table 12.** The two frozen-example checks.

| Check | Pass limit | A failure means |
|-------|------------|-----------------|
| drift | the recomputed $`\chi^2`$ must stay within 0.2 of the value stored in `frozen/reference_chi2.json` | code or data changed the numbers |
| race condition | the fiducial evaluated on its own versus evaluated again after nine other cosmologies; the two must agree within 1e-4 | leftover state or an OpenMP race |

The repeatability worker also compares every entry of the two scored
vectors. Two distinct vectors can have the same survey score.

The frozen example checks read their expanded Cobaya configurations,
survey files and reference scores from `tests/frozen/`. This pins even
the likelihood options normally supplied by class YAMLs. The loaded
likelihood, compiled library and numerical dependencies come from the
current installation. Each frozen example check verifies the snapshot
against `tests/manifest_sha256.json` before evaluating the model.

In projects that run the [N-random-models check](#dv_nmodels), the
snapshot also holds its stored predictions. Other studies can use
current survey inputs or a dedicated benchmark. The project guide
identifies which configuration a check evaluates.

The TATT drift tests compare against synthetic data vectors stored
with the snapshot rather than the shipped survey vector. Against the
shipped vector the TATT $`\chi^2`$ sits away from its minimum, where it
responds linearly to tiny numerical changes.

At its own minimum the TATT $`\chi^2`$ responds quadratically, so tiny
numerical changes stay well inside the drift bound. Each frozen TATT
configuration therefore evaluates against its own generated vector, and
the reference $`\chi^2`$ is zero by construction.

### The zero-baseline mechanism <a name="dv_zero_baseline"></a>

Treat one prediction as synthetic data at the same cosmology and nuisance
point. It fits itself exactly. The second prediction then has a score
$`\delta^T C^{-1}\delta`$ due entirely to the model or setting being compared.

The fiducial [accuracy checks](#dv_accuracy) form this distance directly
from full-precision vectors and the masked survey precision. The
[N-model check](#dv_nmodels) reads its pushed vectors from the frozen
reference and evaluates the ordinary vectors at the same points.
The [baryonic-feedback check](#dv_baryons) writes the ordinary prediction
to a temporary dataset and scores the pushed model against it.

### The CFASTPT vs FAST-PT sweep <a name="dv_fastpt"></a>

Cosmolike computes the TATT perturbation-theory integrals with two
implementations: cfastpt, the C code built into the interface
(`IA_code: 0`, the reference), and the python FAST-PT package through
the fastpt theory block (`IA_code: 1`). The sweep evaluates both at 30
fixed points across the intrinsic-alignment prior (20 drawn across the
prior plus a one-parameter-at-a-time family), cosmology at the fiducial,
on each likelihood the project ships.

At every point the cfastpt data vector is the fiducial, so the reported
$`\Delta\chi^2`$ is zero for identical vectors and quadratic in their
difference; the pass limit is 0.2. A second FAST-PT evaluation at
doubled boosts repeats the measurement as an advisory, so the residual
grid response of the defaults shows next to the pass quantity.

The fastpt block computes on two grids: `accuracyboost` multiplies the
density of the output table cosmolike reads with linear interpolation,
and `internal_accuracyboost` the density of the internal grid the
FFTLog convolutions run on, with a cubic spline in log k upsampling
the terms from one grid onto the other. Both boosts are rebased so 1.0
is the converged configuration; each project records its own
convergence evidence.

Python and CFASTPT can fill the same table storage. A replacement table
can occupy the same memory address, so CFASTPT checks which backend
produced the table and rebuilds when it finds a Python table. To use
Python FAST-PT after a CFASTPT calculation replaces its tables, install
the Python tables again with `set_IA_PS` and `set_bias_PS`.

Two shared pytest options, registered by each project's conftest, steer
the sweep:

- `--high=1` applies the pushed camb/cosmolike settings of the accuracy
  checks to every sweep block.
- `--mask` reruns the sweep under another scale-cut mask. Each choice is a
  frozen TATT dataset variant differing only in its `mask_file` line, with
  `--mask=ones` keeping every data point (the strictest comparison) and
  the 0.2 pass rule unchanged.

Under a non-frozen mask the sweep regenerates its baseline: the cfastpt
fiducial vector under that mask becomes the data vector, keeping the zero
baseline.

### Nonlinear matter power from HMCode2020 and EuclidEmulator2 <a name="dv_halofit_ee2"></a>

The nonlinear matter-power check compares three prescriptions for the
nonlinear matter spectrum. CAMB supplies the common linear spectrum and
background. Each prescription produces an observable data vector at the
same ten cosmologies spanning matter fraction, spectral tilt and scalar
amplitude. Other sampled parameters stay at the survey's frozen fiducial.

**Table 13.** The three nonlinear matter-power prescriptions.

| Prescription | Nonlinear power |
|---|---|
| EuclidEmulator2 (EE2) | Gravity-only boost of the linear spectrum; the predicted survey vector is the reference at that point. |
| `mead2020` | Gravity-only HMCode2020 in CAMB. |
| `mead2020_feedback` | HMCode2020 with baryonic feedback at $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For each HMCode prediction, the check reports its squared distance from
the same EE2 vector using the chosen mask and survey precision. The
scores must be finite and nonnegative, and switching on feedback must
change a prediction. Their magnitude measures the effect of the
prescription on the survey. No maximum distance is imposed. The
project's `--mask` option selects its scale cuts.
[Worker implementation](shared_test_units/harness.py)

### The EE2 modification tests <a name="dv_ee2"></a>

Cocoa pins a modified EuclidEmulator2 (OpenMP threading, a
1,010-redshift capacity, the `get_boost2` API with a pre-built emulator,
memory-leak fixes, and a bilinear interpolation with a border fix; see
`external_modules/code/euclidemu2/README.md`).

The physics test compiles the pre-modification build (commit `ff59f66`)
at test time into a temporary prefix from the local clone (offline;
`.local` untouched) and evaluates both builds at the ten shared
cosmologies: the per-cosmology $`\Delta\chi^2`$ of the original against
the modified build must stay below 0.2. The original lacks `get_boost2`
and silently overflows beyond 101 redshifts, so its worker carries a
compatibility adapter that leaves its numerics untouched.

A second test is the race check with EE2 on, since EE2's compute is
OpenMP-threaded.

### Accuracy checks <a name="dv_accuracy"></a>

The fiducial accuracy check measures the sensitivity of a survey prediction
to numerical settings at one frozen cosmology and nuisance point. A0
changes one setting at a time. The all-settings checks, A1–A6 in LSST Y1,
use the project's pushed values together for each probe and
intrinsic-alignment model. An ordinary vector is reused only for the
same probe and model.

> [!Warning]
> The pushed and reference integration settings need far more memory
> than the MCMC settings. At integration level 7 each radial panel holds
> 8,192 Gauss–Legendre nodes, times the observable's multiplier
> (`integration_accuracy_ss`, `_gs`, `_gg`, ...), and a lens bin can use
> two panels.
>
> `C_gs_tomo_limber_work` in `cosmolike/cosmo2D.c` then allocates in
> every MPI process a galaxy–galaxy lensing table of 10 × (lens bins) ×
> (multipoles) × (nodes) double-precision numbers. With multiplier 4
> that is 5.2 MB per lens bin and multipole: five lens bins and a
> thousand multipoles need 26 GB per process for this table alone.
>
> Run these settings with few MPI processes per node and more OpenMP
> threads per process, and give the job the node's whole memory.

Each evaluation runs in a fresh process. The worker captures the
full-precision theory vector and verifies that it reproduces the
likelihood score at that point. It requires the same vector shape and
masked precision in both runs. The reported quantity is

```math
\delta=m_{\rm pushed}-m_{\rm ordinary},\qquad
\Delta\chi^2=\delta^T C^{-1}\delta .
```

A malformed vector, changed precision, nonfinite value or negative
distance fails the check. The magnitude is advisory: it measures the
difference at the tested settings. A further independent refinement is
needed to assess the remaining error in the pushed calculation.
[Shared accuracy checks](shared_test_units/suites.py)

**Table 14.** The varied accuracy settings.

| Setting | What it controls |
|---------|------------------|
| `accuracyboost` (cosmolike) | sizes of cosmolike's internal lookup tables, including the dyadic z grid of the power-spectrum tables: every coarser grid's nodes are a subset of every finer grid's, so a higher boost tightens the same interpolation instead of moving the nodes |
| `integration_accuracy` (cosmolike) | global quadrature level. Each integral family selects a base Gauss–Legendre rule from its ladder. [Projection rules](cosmolike/cosmo2D.c) |
| `internal_accuracyboost` (cosmolike) | density of the C-FAST-PT convolution grid relative to the output table the likelihood interpolates; a factor of 1 keeps the two grids equal (the exact single-grid path) |
| `lmax` (cosmolike) | highest multipole of the internal harmonic-space tables transformed into the real-space correlation functions; arcminute scales need very high multipoles |
| `kmax_boltzmann` (cosmolike) | the k cutoff of the power spectrum the likelihood requests from CAMB |
| `AccuracyBoost` (CAMB) | CAMB's overall accuracy multiplier: denser sampling in every internal CAMB grid, the most expensive setting |
| `k_per_logint` (CAMB) | k samples CAMB computes per logarithmic interval of the transfer functions |
| `kmax` (CAMB) | highest k of CAMB's matter power spectrum; one physical cutoff with `kmax_boltzmann`, seen from the CAMB side |

At levels 0–3, shear uses 96, 128, 256 and 512 nodes. Galaxy–shear uses
64, 128, 256 and 512. The galaxy clustering auto rule uses 128, 256, 512
and 1,024, and level 4 also uses 1,024. The cross-bin galaxy pair base
rule starts at 128 nodes per radial panel and adds 64 per unit of the
absolute level, up to 8,192.

The likelihood YAMLs expose radial integration factors for their active
probes. Each factor must be positive and finite and defaults to `1.0`.
The quadrature order rounds up after multiplying by the factor. For
example, level `0` selects 128 nodes for the galaxy clustering pair rule.
Setting `integration_accuracy_gg: 2.0` increases it to 256 nodes. Shared lensing
efficiency, halo and FFTLog grids keep their existing global controls.

**Table 15.** The per-probe radial integration factors.

| Likelihood setting | Radial integral |
| --- | --- |
| `integration_accuracy_ss` | Shear correlations |
| `integration_accuracy_gs` | Galaxy–shear correlations |
| `integration_accuracy_gg` | Galaxy clustering |
| `integration_accuracy_gk` | Galaxy–CMB lensing correlations |
| `integration_accuracy_ks` | CMB lensing–shear correlations |
| `integration_accuracy_kk` | CMB lensing autocorrelation |
| `integration_accuracy_cg` | Cluster–galaxy correlations |
| `integration_accuracy_cc` | Cluster clustering |
| `integration_accuracy_cs` | Cluster–shear correlations |
| `integration_accuracy_n` | Cluster counts |

The outer cluster-count redshift rule has a base resolution of at least
1,024 nodes before its factor is applied. At level `0`, a counts factor
of `1.0` uses 1,024 nodes and a factor of `2.0` uses 2,048.

The table densities and quadrature orders refine a fixed physical
model. The two $`k_{\max}`$ settings control the range of the input spectrum:
`kmax_boltzmann` requests coverage on the likelihood side, and CAMB
must supply it. The one-setting scan keeps these two settings together
when varying the cutoff. Individual distances share a reference and
covariance; their sum need not equal the all-settings distance.

### The N-random-models check <a name="dv_nmodels"></a>

This check repeats the accuracy measurement at reproducible points selected
by the survey project. Per point it compares the masked theory
vector at the default settings, $`v_{\rm def}`$, with a stored vector
at the pushed settings (every setting of the accuracy checks raised at
once), $`v_{\rm high}`$, through the covariance of the retained rows $`C`$:

```math
\Delta\chi^2 = (v_{\rm high} - v_{\rm def})^T C^{-1} (v_{\rm high} - v_{\rm def}),
```

the squared distance between the ordinary and pushed predictions at that
same physical point. The project adapter (`tests/cocoa_test_utils.py`)
names the configurations in `NMODELS_EXAMPLES` and sets
`NMODELS_LIMIT` when it requires a maximum distance.

The stored pushed vectors and the check use the same points. If the
project provides `NMODELS_POINT_TABLES`, the points are the saved
coordinates, read in file order. The table records the original
seed for each row, the seed that produced the accepted point, any
replacement and the group whose designated coordinates are held at their
fiducial values. The loader verifies the file hash, source-row and seed
records, current prior cuts, and the held values before evaluating a model.

Without a saved input table, the points come from reproducible random
streams for the selected configuration. The draw takes one of two forms:

- A current-prior draw samples the configured Cobaya priors and applies
  their joint cuts.
- A frozen-input draw uses the stored prior bounds and any
  project-specific `NMODELS_BOX` overrides. With `NMODELS_HOLD`, alternate
  frozen-input rows hold the designated coordinates at the fiducial.

An optional `NMODELS_AMPLITUDE_CUT` bounds the clustering-amplitude ratio
in every lens bin. [Point selection and validation](shared_test_units/suites.py)

The minimum, median and maximum describe the accepted points under those
selection rules. The distance elsewhere in the prior can exceed the
sample maximum.

The pushed-settings vectors are stored in
`tests/frozen/nmodels_<example>.npz`, which the manifest pins with the
rest of `frozen/`. Each file holds the points and their vectors. For
checks using frozen configurations, it also holds the draw settings and
a SHA-256 fingerprint of the pushed configuration. Because these
expensive vectors are stored, the check costs one model build at the
default settings and one evaluation per point.

Before evaluating, the check loads the input table or repeats the draws
and requires exact equality with the coordinates stored alongside the
pushed predictions. The frozen-configuration checks also require the
fingerprint to match. A mismatch fails the check with a message naming
what differs. Without a stored file, the check is skipped.

The fingerprint covers the resolved likelihood and theory blocks (path
entries left out). It does not hash code or the contents of the files
those blocks name, so the check does not detect a changed implementation
or a changed input file that keeps its name.

The report streams one block per model and ends with the min/median/max
$`\Delta\chi^2`$. The check also draws each point's $`\Delta\chi^2`$
against two explanatory coordinates (an association across the tested
points, not an established causal decomposition) and prints the file
path.

The first coordinate is the matter density $`\Omega_m`$: a higher
$`\Omega_m`$ raises the shear signal and pushes the matter power deeper
into the nonlinear regime, where the relative error itself grows.

The second, when the configuration samples linear galaxy biases, is the
largest clustering-amplitude ratio
$`A_s b_i^2/(A_s b_i^2)_{\mathrm{fid}}`$ over the lens bins: a numerical
error that is a fixed fraction of the signal grows by that ratio, and
its $`\Delta\chi^2`$ against the fiducial covariance by the ratio
squared.

The figure is a triangle: the diagonal panels show $`\Delta\chi^2`$
against each quantity, and the lower panel shows $`\Omega_m`$ against
the amplitude ratio, colored by $`\Delta\chi^2`$, which tells whether a
failing point at low amplitude sits at high $`\Omega_m`$. All x axes are
linear and the $`\Delta\chi^2`$ axes are logarithmic.

The figure goes into the folder `COCOA_ACCURACY_NMODELS_FIGURES` names,
or into the system temporary folder when the variable is unset, so an
ordinary run changes no project file. Its name carries the example and
seed base; a pinned input table records each accepted row's actual seed.
Current-prior checks save the plotted values alongside the PNG and
saturate the color scale at $`\Delta\chi^2 = 1`$.

### Halo-model checks (opt-in) <a name="dv_halo_slow"></a>

Every halo-model or HOD (halo-occupation distribution) check in the
fleet, in whichever sector it
lives (a project's halo data-vector tests, a covariance halo-moment
comparison), is gated behind one shared environment variable and
skips with its reason unless it is set.

**Step :one:**: enable the halo tier.

    export COCOA_HALO_SLOW=1

**Step :two:**: run the halo checks.

    python -m pytest <the halo test file>

The gate exists because each such check costs dozens of full halo
evaluations or mass integrations. The convention is fleet-wide: a new
project adding halo tests gates them behind the same flag (the
`pytest.mark.skipif` module mark for pytest-style files, or
`@unittest.skipUnless` on the class for unittest-style files), so
`COCOA_HALO_SLOW=1` always means "run the halo tier, everywhere".

### Baryonic feedback: accuracy and drift <a name="dv_baryons"></a>

Two complementary families cover every feedback method the `bfmt`
theory block implements: SP(k) through three baryon-fraction relations,
BCEmu, Flamingo, BACCOemu, and BCemu2025. Each method is tested at a
fixed, measurable parameter point.

The points live in the shared `BARYON_METHODS` table. For example, the
BACCOemu point keeps the baryon density inside that emulator's training
box, and the double-power-law point keeps the baryon fraction inside
SP(k)'s calibrated band over the full redshift grid.

The accuracy checks regenerate their vector on the fly per run (the
zero-baseline mechanism) and report the default-versus-pushed
$`\Delta\chi^2`$ with feedback on, a pure numerics response that can
never see drift; a first check also runs the one-setting-at-a-time scan
with one feedback method on, so a large delta names the setting causing
it.

The drift tests score against a vector stored under `tests/frozen/`, so
they measure drift and nothing else: a $`\Delta\chi^2`$ above the
tolerance means cosmolike or the `bfmt` block changed its prediction
since the vector was stored.

### Photo-z convention checks <a name="dv_photoz"></a>

The likelihood exposes runtime settings for how the n(z) table files
become the smooth distributions the Limber integrals consume. Both are
declared in the likelihood yamls and default to cubic-spline
interpolation with left bin edges:

- `photoz_interpolation_type`: 0 = cubic spline, 1 = linear, 2+ =
  Steffen monotone, which cannot overshoot below zero around a sharp
  feature.
- `photoz_zmid_convention`: 0 = the z column holds Z_LOW left bin edges,
  so the tabulated value belongs at the cell center z + dz/2; 1 = the
  column holds Z_MID sample points. The two readings differ by a rigid
  dz/2 shift of every distribution.

The test evaluates the frozen fiducial under the default, each
alternative, and the default again in one process, measuring every
alternative against the default with
$`\Delta\chi^2 = \delta^T C^{-1} \delta`$ under the masked inverse
covariance.

The assertions are a dead-flag floor on each alternative (an out-of-date
n(z) cache would give exactly zero), the frozen-reference check on the
default, and a bit-identical round trip back to the default.

The n(z) reconstruction switch has its own
[shared study](shared_test_units/README.md#nz_reconstruction) and a
routine cache round-trip test
([shared_test_units/redshift_checks.py](shared_test_units/redshift_checks.py)).

### Non-Limber checks <a name="dv_nonlimber"></a>

The likelihood yaml keys `adopt_limber_gs` and `adopt_limber_gg` choose
how the galaxy-galaxy lensing and galaxy clustering spectra are
computed: `0` takes the multipoles below the non-Limber cap (150 by
default; likelihoods that bind the key `lmax_nonlimber` can raise it)
from the FKEM split of Fang, Krause, Eifler & MacCrann
(arXiv:1911.11947), and `1` uses the Limber approximation at every
multipole.

In the FKEM split, a spherical-Bessel FFTLog integral projects the
separable linear power spectrum without the Limber approximation, and
what linear theory misses is added in Limber. The hybrid is not exact:
its Limber part carries the nonlinear remainder, which is why the
[low-rank thin-bin engine](cosmolike/README.md#thin_bins) exists as a
second clustering route. The [non-Limber guide](cosmolike/nonlimber/README.md)
describes both routes, their files and their controls.

Each test evaluates the frozen 3x2pt fiducial with the default, the
other setting, and the default again in one process and reports
$`\Delta\chi^2 = \delta^T C^{-1} \delta`$ of the non-Limber minus the
Limber vector, with per-bin (clustering) or per-pair (lensing)
contributions.

The assertions are a dead-flag floor, that only the expected sector's
entries change, a bit-identical round trip back to the default,
agreement with the project's recorded measurement to 5%, and the
frozen-reference check on the default evaluation. The lens distributions
are narrow, so Limber fails at low multipoles for the clustering auto
spectra; each project records its measured deltas.

### Thin-bin clustering checks <a name="dv_thin_bins"></a>

Projects that measure clustering in thin lens bins use the
[thin-bin extensions](cosmolike/README.md#thin_bins) of the angular
calculation and add two test families for them.

The engine checks inside `test_nonlimber.py` compare the two non-Limber
clustering engines, the FKEM split above (`nonlimber_lowrank_gg: 0`, the
code default) and the low-rank engine (`1`), by evaluating the frozen
fiducial with each in one process.

A project's likelihood may configure either engine as its own default.
The sweep starts and ends on the engine the frozen configuration selects,
with the other in between. The assertions follow the non-Limber family:

- a dead-flag floor on the engine $`\Delta\chi^2`$;
- only clustering entries change;
- a bit-identical round trip back to the configured engine;
- agreement with the project's recorded delta;
- the frozen-reference check on the configured default.

In projects with cross-bin clustering pairs, `test_pair_quadrature.py`
sweeps the likelihood key `integration_accuracy` over the quadrature
ladder of the cross-bin pair integrals. It compares the appended gg-cross
block with a converged reference:

- the rule must engage (level 0 differs from the reference);
- the level's sign is ignored bit for bit;
- the default level passes the MCMC rule and the Fisher level its tighter
  tolerances;
- the next level is no worse than the default.

A deep opt-in ladder (`COCOA_PAIR_QUADRATURE_DEEP=1`) extends this to
every level, checks the reference against a still finer rule and prints
the full table.

### The sector-ladder cache check <a name="dv_cache_ladder"></a>

cosmolike caches every expensive stage behind its own key. A
partial-invalidation bug (one sector's update path leaving behind an
out-of-date static another sector consumes) produces wrong data vectors
only in mixed update sequences, which the per-point checks never
exercise.

The test walks a deterministic ladder in one process (cosmology-only
steps, then IA-only, source-photo-z, lens-photo-z and shear-calibration
steps), evaluating after every step, then scrambles every sector at once
and returns to the ladder's final point: the pipeline must reproduce the
recorded data vector and $`\chi^2`$ bit for bit, and a second instance
walking the mirrored sector order must land on the same vector.

The shear-calibration steps must equal the analytic $`(1+m_i)(1+m_j)`$
block rescale to $`10^{-12}`$, a no-op update must change nothing, and
both intrinsic-alignment models run (the TATT ladder exercises the
FAST-PT rebuild machinery).

### Setting sequences <a name="dv_sequences"></a>

A notebook changes cosmolike settings between evaluations without
restarting the kernel. Examples are bin counts, pair lists, the
intrinsic-alignment or bias model, the run mode, a baryon scenario and
non-Limber multipole caps.

Each setting-sequence test applies one such sequence of changes in a
single process, evaluating after every step. It compares each result bit
for bit with a separate process that saw only the final settings: a
cached table that did not follow a change fails the comparison.

A change the loaded data layout cannot follow (the binning or the probe
selection after the data files are loaded) must instead stop with a
message naming the re-initialization to run, and the test asserts that
message.

The data, mask and covariance describe the same measured angular bins
or Fourier band centers. Changing an angular limit or a band center can
move a prediction to another bin even when the row count stays the same.
Reload the matching measurements with `init_data` or `init_data_cluster`
before scoring the new bins. Changing the number of integration nodes
refines the prediction for the same measured rows.

When building another likelihood in the same notebook session, follow
the project's initialization sequence. The core `initial_setup` clears
the previous data, mask and covariance, along with loaded baryon
principal components, the templates for changes caused by feedback.
Load the next model's measurements and any templates it uses.

Most projects bind the shared sequence tests inside
`test_cache_consistency.py` (Table 11). DES Y6 and DES cluster keep
them in a separate `test_setting_sequences.py`, and DES 3PCF has one
for its covariance sector.

Project-specific sequences cover CMB lensing, cluster probes, galaxy
cross-bin pairs or the non-Limber caps. The cache ownership and reset
behavior these tests exercise is described in [the data-vector source
guide](cosmolike/README.md#ownership).

# Appendices about the physics <a name="appendix"></a>

## FAQ: How is a data vector calculated? <a name="prediction"></a>

The input cosmology supplies three-dimensional power spectra and the
relation between redshift and distance. A power spectrum describes the
variance of density fluctuations at each spatial wavenumber $`k`$;
larger wavenumbers describe smaller structures.

Redshift distributions specify where the selected galaxies lie. Lensing
weights also account for all foreground matter that can distort a source.
Combining these weights with the power spectrum gives angular spectra,
where multipole $`\ell`$ labels angular scale.

For example, the Limber approximation has the form

```math
C_\ell^{AB} = \int d\chi\,
\frac{W_A(\chi)W_B(\chi)}{f_K(\chi)^2}
P\!\left(\frac{\ell+1/2}{f_K(\chi)},a(\chi)\right).
```

Here $`\chi`$ is radial comoving distance, $`f_K`$ is transverse comoving
distance, $`W_A,W_B`$ are projection weights, and $`a=1/(1+z)`$ is scale
factor. The weights and additional terms depend on the chosen observable,
galaxy-bias and intrinsic-alignment model.

The Limber approximation simplifies radial mode coupling. On large angular
scales, the non-Limber galaxy and galaxy–shear calculations retain radial
oscillations through spherical-Bessel transforms. Their FFTLog algorithm
uses fast Fourier transforms on a logarithmic radial grid. A non-Limber
data-vector implementation does not by itself provide all the crossed
spectra required by a covariance.

Angular spectra can be returned directly or transformed into angular-bin
averages of the real-space correlations. The project then assembles their
order, applies calibration and nuisance parameters, and selects the
measurements retained by its likelihood mask.

Intrinsic alignments describe coherent galaxy shapes generated by their
environment. NLA uses the nonlinear alignment prescription; TATT adds
tidal alignment and tidal torquing terms. The C FAST-PT implementation
computes the required mode-coupling integrals, following the algorithm of
[McEwen et al.](https://arxiv.org/abs/1603.04826). Model support and the
choice between C FAST-PT and Python FAST-PT belong to the project.

## FAQ: How do halos use massive neutrinos? <a name="neutrinos"></a>

The core distinguishes total matter, denoted $`m`$, from cold dark matter
plus baryons, denoted $`cb`$. Neutrino free streaming makes their power
spectra and growth different. Halo abundance and bias use the cold-field
prescription discussed by
[Castorina et al.](https://arxiv.org/abs/1311.1212).

For either field $`X`$, the linear mass variance is

```math
\sigma_X^2(M,a) = \int d\ln k\,
\frac{k^3 P_X^{\rm lin}(k,a)}{2\pi^2}
W^2(kR_X),
\qquad
R_X = \left(\frac{3M}{4\pi\bar\rho_{X,0}}\right)^{1/3}.
```

$`W(x)=3(\sin x-x\cos x)/x^3`$ is the Fourier transform of a spherical
top-hat: it averages the density inside a sphere. Thus $`\sigma_X^2`$
measures the strength of fluctuations after smoothing on the scale
containing mass $`M`$. The field choice affects both the power spectrum
and the present-day mean density $`\bar\rho_{X,0}`$ used to assign that
comoving smoothing radius.

[cosmo3D.c](cosmolike/cosmo3D.c) evaluates both fields with FFTLog from
the supplied evolving linear spectra and tabulates their mass slopes.
FFTLog expands the spectrum on a logarithmic wavenumber grid, allowing
the smoothings at many radii to be computed together.

The calculation retains the redshift dependence of the spectrum rather
than reconstructing every redshift from one present-day variance and a
single growth factor.

Halo peak heights, abundance, bias and halo-occupation mass integrals use
$`\sigma_{cb}`$ and $`\bar\rho_{cb,0}=\rho_{\rm crit,0}(\Omega_m-\Omega_\nu)`$.
The total-matter variance remains available for diagnostics. Halo
statistics always use cb; no YAML option selects the field.

In the notebook variance diagnostic, `field=0` selects total matter and
`field=1` selects cb. This diagnostic choice does not change the field
used internally by halo abundance or bias.

The existing $`M_{200m}`$ profile-radius definition still refers to the
total mean matter density. Total-matter lensing weights and supplied
nonlinear matter spectra also retain their meaning. Using cb for halo
statistics does not turn every matter spectrum in the likelihood into
$`P_{cb}`$.

Concentration is the ratio of a halo's outer radius to its profile scale
radius; it describes how centrally concentrated the halo is. The
prescription in [halo_model/halo.c](cosmolike/halo_model/halo.c) uses

```math
\nu = \frac{1.686}{\sigma_{cb}(M,a)},
\qquad
D_{cb}(M,a) = \frac{\sigma_{cb}(M,a)}{\sigma_{cb}(M,1)},
\qquad
c(M,a) = 9\,\nu^{-0.29}D_{cb}(M,a)^{1.15}.
```

The peak height $`\nu`$ compares the collapse threshold with the typical
fluctuation on that mass scale. The same cold variance sets the peak
height and its growth.

This is the code's adopted extension of the
[Bhattacharya et al. concentration fit](https://arxiv.org/abs/1112.5479),
whose calibration did not include massive neutrinos. It is not a new
simulation calibration of concentration in neutrino cosmologies.

The cosmology interface therefore accepts `omegan2`, meaning
$`\Omega_\nu h^2`$, and `lnP_linear_cb` on the same grid and in the same
layout as `lnP_linear`. Halo calculations require a supplied cb table;
an empty argument is not permission to substitute total-matter power.

The shared CAMB helper supplies the table using CAMB's `delta_nonu` field.
The EMUL2 likelihood path retains an approximate conversion from its
matter spectrum; it should not be confused with a CAMB cb spectrum.

## FAQ: What does the cluster code calculate? <a name="clusters"></a>

The `des_cluster` project combines cluster counts with cluster lensing,
cluster clustering, cluster–galaxy clustering and the galaxy/shear
observables. Richness is an observed proxy for halo mass; the model
integrates the mass–richness distribution over the selected bins.
[To et al.](https://arxiv.org/abs/2503.13631) describe the DES multiprobe
cluster modeling framework. Implementing these observables does not
transfer that paper's validation to an arbitrary survey configuration.

Table 16 lists the cluster C and C++ sources. They and their headers
live in [cosmolike/cluster_data_vector/](cosmolike/cluster_data_vector/).
The [cluster guide](cosmolike/cluster_data_vector/README.md) explains
their physics, call order and tests.

**Table 16.** The cluster C and C++ sources.

| Cluster source | Responsibility |
| --- | --- |
| [structs_cluster.c](cosmolike/cluster_data_vector/structs_cluster.c), [header](cosmolike/cluster_data_vector/structs_cluster.h) | Cluster state and defaults. |
| [redshift_spline_cluster.c](cosmolike/cluster_data_vector/redshift_spline_cluster.c) | Cluster selection, redshift distributions and pair maps. |
| [radial_weights_cluster.c](cosmolike/cluster_data_vector/radial_weights_cluster.c) | Cluster-density and magnification weights. |
| [halo_cluster.c](cosmolike/cluster_data_vector/halo_cluster.c) | Mass-observable relation, abundance, bias and richness-bin halo terms. |
| [cosmo2D_cluster.c](cosmolike/cluster_data_vector/cosmo2D_cluster.c) | Counts, angular spectra and real-space correlations. |
| [generic_interface_cluster.cpp](cosmolike/cluster_data_vector/generic_interface_cluster.cpp) | Cluster configuration and the cluster blocks of the joint data vector. |
| [cosmo2D_wrapper_cluster.cpp](cosmolike/cluster_data_vector/cosmo2D_wrapper_cluster.cpp) | Cluster counts, spectra and correlations as arrays for Python notebooks. |
| [halo_wrapper_cluster.cpp](cosmolike/cluster_data_vector/halo_wrapper_cluster.cpp) | Richness-selection probabilities, selected abundance and bias, and cluster radial weights as arrays for Python notebooks. |

Cluster-specific state and extensions live in the `_cluster` files.
They use shared cosmology and halo readers while keeping cluster sample
selection separate from the ordinary galaxy/source code.

# Appendices about units and accuracy settings <a name="appendix_numerics"></a>

## FAQ: Which units do the interfaces use? <a name="units"></a>

The cosmology setter accepts astronomical units and converts them to the
core's units. The covariance component calls expose the core units
directly. Mixing these two conventions changes the physical scale being
calculated even when the arrays have the correct shape.

Here $`h=H_0/(100\,\mathrm{km}\,\mathrm{s}^{-1}\,\mathrm{Mpc}^{-1})`$
is the dimensionless Hubble parameter, and $`c`$ is the speed of light.

**Table 17.** Units on the two sides of the interfaces.

| Quantity | Cosmology input tables | Core and covariance components |
| --- | --- | --- |
| Wavenumber | `log10k_2D` is $`\log_{10}k`$ with $`k`$ in $`h/\mathrm{Mpc}`$. | $`k`$ in $`(c/H_0)^{-1}`$. |
| Power spectrum | `lnP_linear`, `lnP_nonlinear`, `lnP_linear_cb` are natural logarithms of power in $`(\mathrm{Mpc}/h)^3`$. | Dimensional power in $`(c/H_0)^3`$, unless a call explicitly requests logarithms. |
| Comoving distance | `chi` in $`\mathrm{Mpc}/h`$. | Distance in $`c/H_0`$. |
| Halo mass | $`M_\odot/h`$ for halo queries. | $`M_\odot/h`$. |
| Angle and area | Project inputs may use arcminutes and square degrees. | Covariance angles in radians; areas in steradians. |
| Number density | Project inputs may use galaxies per square arcminute. | Angular noise uses galaxies per steradian. |

Since $`c/H_0=2997.92458\,\mathrm{Mpc}/h`$, multiply a wavenumber in
$`h/\mathrm{Mpc}`$ by 2997.92458 before a core covariance power call.
The Python covariance helpers document each conversion and array layout.

Power tables use the interface's flattened layout: a table indexed
`[redshift, wavenumber]` is flattened in Fortran order. Growth uses its
own redshift grid, `z_G`; it need not have the power table's redshift
sampling. Use [camb_cosmology.py](cosmolike_notebook_utils/camb_cosmology.py)
and the project notebook to keep those inputs paired correctly.

Covariance component bindings accept contiguous `float64` arrays;
field and band indices use `int32`. Returned arrays own their data.
[The Python covariance guide](cosmolike_notebook_utils/covariance/README.md)
defines field ordering, shapes, mask normalization and noise conventions.

## FAQ: Which accuracy settings are available? <a name="accuracy_settings"></a>

Each project's likelihood YAMLs (`likelihood/<name>.yaml`) hold the
data-vector accuracy settings, with a comment for each key. The
`likelihood` block of an example YAML can override any of them. Each
setting refines one numerical approximation of a fixed physical model.
None of them changes the physics.

The settings fall into four groups (Table 18):

- **Tables.** CosmoLike computes slowly varying functions once per
  cosmology and stores them in lookup tables, then interpolates. Examples
  are the matter power spectrum, the lensing efficiencies and the one-loop
  spectra. These settings set how densely the tables are sampled.
- **Quadrature.** A line-of-sight integral is a weighted sum of its
  integrand at fixed Gauss–Legendre nodes in comoving distance. These
  settings set the number of nodes.
- **Non-Limber projection.** At low multipoles, galaxy clustering and
  galaxy–galaxy lensing use the exact (non-Limber) projection. These
  settings set its multipole range, its distance grid and its early exit
  to Limber ([non-Limber guide](cosmolike/nonlimber/README.md#controls)).
- **Cutoffs.** The highest multipole of the real-space transforms and the
  highest wavenumber of the input power spectrum.

**Table 18.** The data-vector accuracy settings of the likelihood YAMLs.

| Setting | Group | What it refines |
| --- | --- | --- |
| `accuracyboost` | Tables | The density of every CosmoLike table: the redshift, wavenumber, scale-factor, multipole and non-Limber distance grids. It also multiplies `kmax_boltzmann`. Above 1, it divides both early-exit tolerances by 1 + 2 (`accuracyboost` − 1). It does not change the quadrature nodes. |
| `pk_z_refinement` | Tables | An integer multiplier of the redshift nodes of the P(k, z) table. The Boltzmann code's redshifts stay the same; CosmoLike samples the spline through them more densely. |
| `pk_k_refinement` | Tables | An integer multiplier of the wavenumber intervals of the P(k, z) table. |
| `lensing_efficiency_refinement` | Tables | An integer multiplier of the scale-factor grid of the lensing efficiencies. It also sizes the halo-model scale-factor tables. |
| `internal_accuracyboost` | Tables | The density of the C-FAST-PT convolution grid relative to its output table. C-FAST-PT computes the one-loop spectra of the TATT alignment model and of the nonlinear galaxy bias. |
| `fastpt_refinement` | Tables | An integer multiplier of the C-FAST-PT output wavenumber grid. |
| `integration_accuracy` | Quadrature | The quadrature level. Each integral family takes its base number of nodes from a ladder of levels; [Accuracy checks](#dv_accuracy) gives the ladders. |
| `integration_accuracy_ss`, `_gs`, `_gg`, … | Quadrature | A multiplier of the nodes of one probe's radial integral, rounded up. Table 15 lists the probes. |
| `lmax_nonlimber` | Non-Limber | The multipole below which galaxy clustering and galaxy–galaxy lensing use the non-Limber projection. Limber applies from it upward. |
| `nonlimber_tolerance_gg`, `nonlimber_tolerance_gs` | Non-Limber | The early exit. A lens bin (gg) or a lens–source pair (gs) switches to Limber below `lmax_nonlimber` once its non-Limber $`C_\ell`$ agrees with Limber within the tolerance. Zero turns the exit off. Fourier-space data vectors never take it. |
| `nonlimber_accuracyboost` | Non-Limber | The density of the comoving-distance grid on which the non-Limber $`C_\ell`$ sample the galaxy kernels before the FFTLog transform, times `accuracyboost`. Thin lens bins need a finer grid. |
| `nonlimber_zmax` | Non-Limber | The upper redshift of that grid. Every kernel must end below it, or its non-Limber $`C_\ell`$ is truncated. |
| `nonlimber_lowrank_rank` | Non-Limber | The number of terms that the low-rank clustering method keeps per lens bin. It applies only with `nonlimber_lowrank_gg: 1`. |
| `nonlimber_lowrank_lmax` | Non-Limber | The multipole below which the low-rank method is exact. Limber applies from it upward. |
| `lmax` | Cutoffs | The highest multipole of the Legendre sums that turn $`C_\ell`$ into real-space correlation functions. Smaller angles need a larger value. |
| `kmax_boltzmann` | Cutoffs | The highest wavenumber of the P(k, z) that the likelihood requests from the Boltzmann code or the emulator, times `accuracyboost`. CosmoLike extrapolates above it. |

The Boltzmann code has its own settings, in the theory block of the
example YAML. For CAMB, `AccuracyBoost`, `k_per_logint` and `kmax`
refine the Boltzmann solution itself (Table 14). Because the likelihood
requests the power spectrum up to `kmax_boltzmann` × `accuracyboost`,
Cobaya runs CAMB at least to that wavenumber.

Some keys look like accuracy settings but choose a model or an input
convention:

- `adopt_limber_gg` and `adopt_limber_gs` choose the projection;
- `nonlimber_lowrank_gg` chooses the non-Limber clustering method;
- `photoz_interpolation_type`, `photoz_histogram_akima` and
  `photoz_histogram_akima_factor` choose how CosmoLike reconstructs the
  n(z) from its histogram, and `photoz_zmid_convention` says what the
  redshift column of the n(z) file means;
- `growth_k` chooses the wavenumber at which the growth factor is read.

No accuracy boost changes these keys. A change of one of them changes the
prediction itself, so it needs a comparison of its own.

Projects with CMB lensing, cluster or three-point observables add
settings of their own, for example the cluster and CMB-lensing
multipliers of Table 15. The comments of their likelihood YAMLs explain
them. On the data-vector emulator route (`use_emulator: 1`), CosmoLike
computes only the terms the emulator does not, at fixed low settings
that replace `accuracyboost` and `integration_accuracy`.

The covariance has separate settings, in the `covariance` block of the
evaluate YAML. A data-vector setting does not refine the covariance, and
a covariance setting does not refine the data vector. Each project's
`covariance/README.md` lists them, and [Covariance
calculations](#covariance) explains the method.

To check a setting, change it alone at a fixed cosmology, nuisance point
and mask, and measure the change of the prediction with the $`\Delta\chi^2`$
of [Accuracy checks](#dv_accuracy). A larger setting does not prove
convergence: it shows how much the prediction moves between two settings.

Refine the quadrature separately from the tables: a larger `accuracyboost`
adds no quadrature nodes. High quadrature levels need much more memory
(the warning in [Accuracy checks](#dv_accuracy)).

Each project's `tests/data_vector/README.md` gives the settings its tests
select for sampling, postprocessing and Fisher derivatives.

## FAQ: How are accuracy and parallelism controlled? <a name="numerics"></a>

The project YAML files and notebooks expose data-vector accuracy settings.
Covariance has its own `accuracy_boost` for tables/cutoffs and
`integration_accuracy` for the native GSL quadrature rules. Its default
`power_accuracyboost=8` prepares 11,993 wavenumber samples from 1,500 CAMB
samples for all covariance components. A natural cubic spline fills those
tables once; the C readers continue to use linear interpolation.

The global boost multiplies this refinement and preserves existing nodes.
Reinitialize the forecast after changing it, as the project notebooks do.
The cosmology and CAMB settings stay fixed in these refinement comparisons.
Numerical convergence and the validity of a physical approximation are
separate questions.

The code reuses expensive work across many outputs. FFTW (the fast
Fourier transform library) plans are
created serially and reused; independent transforms use separate worker
buffers. Expensive functions can be sampled on a coarse grid, expanded
with a cubic spline during table construction, and read by linear
interpolation on the dense table. The dense lookup cannot recover a
physical feature missing from the coarse samples.

Power and growth readers use the supplied piecewise-uniform redshift
grids with arithmetic indexing; the setters validate their grid metadata.
SIMDe supplies portable vector operations, allowing one instruction to
perform the same arithmetic on several independent values. These paths
are enabled in the supported builds, including debug builds.

CosmoLike's explicit OpenMP loops distribute independent work within a
process. OpenBLAS (the linear-algebra library) stays at one thread, including normal and cluster
covariance inversions. This prevents a matrix operation from launching
another thread team inside the numerical calculation.

The covariance C code does not call MPI. Independent process scheduling
belongs to Python/Cobaya. A future covariance driver can assign matrix
blocks to separate processes, each using OpenMP, but an automatic MPI
covariance generator is not currently supplied.

> [!NOTE]
> The supported optimized build keeps strict floating-point arithmetic.
> Do not add `-ffast-math`,
> `-Ofast` or unsafe reassociation flags to the project Makefiles.
> `COSMOLIKE_DEBUG_MODE` remains available for diagnostics.

Size the OpenMP team for the cores assigned to each process. Timing
comparisons require a quiet machine and one calculation at a time.

## Can one process run two models at once? <a name="model-state"></a>

**Keep one active two-point model per process.** Run independent chains
in separate processes, such as MPI ranks. Within each rank, install the
inputs and prepare shared tables serially. OpenMP workers then share the
work of one evaluation. Two Python threads must never evaluate different
cosmologies or change settings while an evaluation is running.

The [shared C structs](cosmolike/structs.h) let GSL integration callbacks
read the same cosmology, survey and nuisance parameters throughout an
integral. A 64-bit cache key records when a group of inputs changes.
For example, a new power spectrum on the same grid can change
`cosmology.random` while leaving `Ntable.random` alone. The core can then
refill the affected values and reuse compatible FFTW plans, quadrature
nodes and worker arrays. Keys track changes. They provide no locking.

For a new model in a notebook, finish the previous evaluation, call the
project's `initial_setup()` and install its inputs again. For successive
steps of one chain, use the parameter setters. The core checks fixed
physical bounds at setup. Cache tests compare a sequence of changes with
a fresh calculation at the same point, including a return to the original
settings. See [how the tables are reused](cosmolike/README.md#ownership).

The [three-point engines](cosmolike/3pcf/README.md#state) can retain
multiple immutable physical models for comparison. Their interface to
the shared two-point state still requires sequential setup.

# Appendices about the covariance <a name="appendix_covariance"></a>

## FAQ: Why does the cNG read the power spectrum in log k? <a name="logk"></a>

The cNG angle integrals evaluate the linear power at the internal
momentum $`\lvert\mathbf{k}+\mathbf{q}\rvert`$ (the magnitude of the
sum of the two coupled wavevectors) for every wavenumber pair and
every angular node.

At the baseline grids, 8,256 wavenumber pairs times 1,920 angular nodes
gives 15,851,520 table reads per radial shell, the largest single cost of
a covariance run. The power table is sampled in $`\log_{10}k`$, so each
read needs one logarithm to locate its table cell.

Under the Limber projection the internal-momentum grid is the same at
every radial shell up to one factor. Write $`m`$ for that
shell-independent grid of momentum magnitudes, tabulated in multipole
units, and $`f_K`$ for the shell's transverse comoving distance; the
physical wavenumber at the shell is $`k = m/f_K`$. The logarithm is
therefore shift-invariant,

```math
\log_{10}(k) = \log_{10}(m) - \log_{10}(f_K),
```

so [survey.py](cosmolike_notebook_utils/covariance/survey.py) prepares
the logarithms once per run and passes each shell's scalar shift to
`covariance_tree_averages_logk`. That fused binding calls
`tree_averages_logk_cov` in
[nongaussian_cov.c](cosmolike/covariances/nongaussian_cov.c). It also
avoids a per-shell division of the whole grid by $`f_K`$.

This is a performance arrangement, not a model change: the shifted sum
can differ from the logarithm of the quotient in the last floating-point
bits, and only the cNG passes through this reader; the Gaussian and
SSC blocks do not. The measured construction-time ratios, with their
dates and machines, stay in the maintainers' performance records rather
than in this guide.

## FAQ: What establishes a usable covariance? <a name="positivity"></a>

For any coefficients $`v`$, the combination $`v^T\hat d`$ of measured data
has variance $`v^T\mathcal C v`$. A valid covariance cannot give that
combination a negative variance. Positive diagonal entries alone do not
establish this: correlations between different blocks also matter.

SSC is assembled from common response vectors with positive integration
weights. Keeping their complete outer products preserves positive
semidefiniteness. Deleting selected cross-lens entries while retaining
correlations with shear can destroy it. Cross-bin terms must therefore
be computed consistently, even when the corresponding spectra are not
part of the data vector.

Check the full Gaussian + SSC + cNG matrix and the submatrix selected for
the likelihood. An invertible total covariance must be positive definite;
eigenvalue and Cholesky checks assess this. An individual connected cNG
contribution need not itself be positive definite. Clipping eigenvalues
or adding a diagonal correction does not validate the physics.

Positivity is only one requirement. Refine the numerical settings and
compare marginalized parameter errors and Fisher Figures of Merit.

A Figure of Merit measures the inverse size of a chosen parameter
confidence region; a larger value means tighter constraints.
A Fisher calculation uses derivatives of the mean data vector at a chosen
cosmology and can make this comparison without running a chain. Generalized
covariance eigenvalues provide a complementary check of variance changes
in every data-space direction.

[Friedrich et al.](https://arxiv.org/abs/2012.08568) examine covariance
approximations through parameter estimation and goodness of fit. The
data-vector $`\lvert\Delta\chi^2\rvert<0.2`$ regression criterion is not
a covariance convergence criterion. A covariance generated with these
tools (the Roman generator's output included) still needs positivity
checks for each generated configuration and parameter-constraint
convergence tests before it replaces a supplied covariance.
