# CosmoLike Core for Python

CosmoLike Core computes spectra, real-space correlation functions, analytic
covariances and three-point statistics. The Python package uses the same
native kernels as Cocoa. Its examples generate analytic redshift distributions
and run without a survey checkout, data files, Cobaya or `start_cocoa.sh`.

## Install a local wheel

Install the distribution as `cosmolike-core` and import it in Python with
`import cosmolike_core as cl`.

Use a fresh CPython 3.10, 3.11 or 3.12 environment. The following example
takes an already repaired wheel in `wheelhouse/` for your Python and machine.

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

The base installation accepts user-supplied cosmology tables. The `camb`
extra adds CAMB 1.x from 1.5 onward. The `plot` extra adds Matplotlib and
GetDist. The `dev` extra includes CAMB, h5py and pytest for the example tests.
Python 3.13, NumPy 2 and CAMB 2 are outside the supported ranges. Review
[pyproject.toml](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/lowrank_fftlog/pyproject.toml)
for direct pip version bounds and the
[conda recipe](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/lowrank_fftlog/conda-recipe/recipe.yaml)
for native dependency bounds.

The Linux x86-64 wheel target requires x86-64-v3 instructions, including
AVX2 and FMA. The macOS wheel workflow targets Apple Silicon on macOS 14
or newer. These are local build instructions. No public index or conda
channel publication is assumed.

## OpenMP in Python

The repaired wheel includes the OpenMP runtime. A source build requires
OpenMP for both C and C++. There is no separate pip extra to enable it.

**Step :one:** Before starting Python or Jupyter, keep the linear
algebra libraries on one thread. CosmoLike distributes work across
cores inside its native calculations.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_DYNAMIC=FALSE
```

**Step :two:** Choose how many threads one calculation may use. For
example, run the installed LSST Y1 spectra calculation with eight
threads on a machine with eight available cores.

```bash
python -m cosmolike_core.examples.lsst_y1_fourier_cl_and_fisher --mode spectra --ia TATT --threads 8
```

The installed examples and the seven survey scripts default to four
threads. Their `--threads` argument sets the CosmoLike thread count
even when the shell has a different `OMP_NUM_THREADS` value.

**In a script or notebook**, start a new model with the desired thread
count before loading the survey and cosmology.

```python
import cosmolike_core as cl
cl.initialize(n_threads=8)
```

To change the thread count between calculations while keeping the
current model, use the setter. Calling `initialize` again resets the
model.

```python
cl.set_omp_threads(4)
```

If you use a setup helper such as `setup_lsst_y1_analytic` below,
pass `n_threads` to the helper because it initializes the model itself.
When running several processes at once, divide the available cores
among them. Some operations are serial even with multiple workers.

## Calculate a shear spectrum

```python
import numpy as np
import cosmolike_core as cl
from cosmolike_core.examples.lsst_y1_fourier_cl_and_fisher import (
    FIDUCIAL_COSMOLOGY, setup_lsst_y1_analytic,
)

lens, sources, tables = setup_lsst_y1_analytic(FIDUCIAL_COSMOLOGY, n_threads=4)
ell = np.geomspace(20, 3000, 40)
ee, bb = cl.raw.C_ss_tomo_limber(ell)
print(ell[0], ee[0, 4, 4])
```

The entries of `ee` and `bb` have indices `[multipole, source bin, source bin]`.
Bin indices start at zero. The example uses five bins per sample. Its Smail
catalogs, density and scale cuts define an illustrative Y1 forecast. They
do not reproduce a released survey likelihood.

### State and units

1. Use `cl.initialize(n_threads=4)` at the start of each independent setup.
   It resets the two-point, CMB, cluster, one-loop and three-point state.
   Supply grid and quadrature controls here before loading the samples.
2. Configure the survey and probes on `cl.raw`. Set each sample size before
   passing its matrix with redshift in column zero and one density per
   subsequent column. Then call `init_ntomo_powerspectra()`. The spectrum
   example shows the order for bias, intrinsic alignments and photo-z shifts.
3. `cl.get_camb_cosmology(**params)` returns a dictionary for
   `cl.raw.set_cosmology(omegam=om, omegab=ob, H0=H0, **tables)`. The
   calculation assumes a flat universe. Supply `H0` in km/s/Mpc, comoving
   distances in Mpc/h, uniform log10 k in h/Mpc and natural log power in
   (Mpc/h)³. Use arrays of shape `(nk, nz)` or flatten with redshift varying
   fastest. Specify the cold-matter plus baryon spectrum for halo calculations.
4. Native diagnostic readers such as `raw.p_lin(k, a)` use the dimensionless
   wavenumber k × (c/H₀) and return power in units of (c/H₀)³.
   `raw.chi(a)` returns distance in units of c/H₀. Use c/H₀ = 2997.92458 Mpc/h.
   The FAST-PT table readers label their own units.

One Python process has one active two-point configuration. Keep setters
and calculations sequential within a process. Use OpenMP inside a calculation
and separate processes for concurrent cosmologies. Returned notebook arrays
own their results. Construct a fresh 3PCF physics model after changing the
tables it represents. The package exposes notebook methods under
`raw.threepcf.notebook`. Survey likelihood assembly, masks, χ² scoring and
borrowed-array production interfaces stay in the Cocoa projects.

### Worked examples

The [seven synthetic survey scripts](https://github.com/CosmoLike/cocoa-cosmolike-core/tree/lowrank_fftlog/examples)
live in the source repository. They compute analytic redshift samples,
signals and scale cuts. Six calculate a covariance too. The DES 3PCF
example predicts the 80 aperture moments selected by the likelihood.
Install the `camb,plot` extras
to draw the figures. With the checkout as the working directory, try

```bash
python examples/roman_fourier_3x2pt.py --plots figures --output roman_fourier.npz
```

For the LSST Y1 real-space likelihood settings, the checkout also has
a five-bin example. It sets `raw.init_ntable_lmax(65000)` for the
prediction. This limit is independent of the non-Limber transition
at multipole 225 and the covariance calculation's upper limit of 100000.

```bash
python examples/lsst_y1_3x2pt.py --threads 8 --output lsst_y1.npz --plots figures
```

The following LSST demonstrations are installed directly with the package.
They illustrate Fourier spectra, Fisher forecasts and a three-point transform.
Use the real-space script above for the project's MCMC observable.

**Step :one:** Evaluate shear spectra with tidal alignment and tidal torquing (TATT).

```bash
python -m cosmolike_core.examples.lsst_y1_fourier_cl_and_fisher --mode spectra --ia TATT
```

**Step :two:** Compute a Fisher forecast using Gaussian covariance.

```bash
python -m cosmolike_core.examples.lsst_y1_fourier_cl_and_fisher --mode gaussian
```

**Step :three:** Repeat the forecast with all three covariance terms.

```bash
python -m cosmolike_core.examples.lsst_y1_fourier_cl_and_fisher --mode full
```

**Step :four:** Compute the three-point shear example.

```bash
python -m cosmolike_core.examples.lsst_y1_cfastpt_and_3pcf
```

The two forecasts use identical finite differences, measurement operators
and a fixed fiducial covariance. Full mode includes super-sample and connected
non-Gaussian terms. Its halo terms use matter with linear galaxy bias and
zero intrinsic alignment. The Gaussian signal includes intrinsic alignments.
The 3PCF example computes a native BiHalofit table and evaluates the four
natural shear components and a finite-bin aperture moment. Its single
triplet makes this a demonstration of the transform. Its `--threads`
argument applies to both the projection and the native BiHalofit table
builder. When constructing a `BiHalofitProducer` directly, set
`omp_threads` or let the producer read the first `OMP_NUM_THREADS` level
at construction. An unset variable selects one worker.

## Build from source

Use the native development libraries in the conda recipe or an independent
SDK. The build needs GNU C99, C++23, CMake, Ninja, OpenMP, FFTW3, GSL,
Armadillo, BLAS and LAPACK with OpenBLAS, ARPACK, serial HDF5, Boost,
spdlog 1.15.3 through 1.15.x, CARMA and SIMDe. On macOS use a Clang
toolchain with OpenMP. Set `CC` and `CXX` before configuring CMake.
The example assumes the SDK supplies headers under `include/` and libraries
under `lib/`. Run from the root of this repository in the fresh environment.

**Step :one:** Point CMake to the directory containing your native libraries.

```bash
export CMAKE_PREFIX_PATH=/path/to/native/sdk
```

**Step :two:** Build the wheel in `dist/`.

```bash
python -m pip wheel --no-deps . --wheel-dir dist
```

CMake discovers local headers by default. Setting
`CMAKE_ARGS=-DCOSMOLIKE_ALLOW_FETCHCONTENT=ON` explicitly allows downloads
of missing CARMA and SIMDe headers. For a build that will run on the build
machine, `COSMOLIKE_NATIVE=1` enables CPU-specific instructions and link-time
optimization. Keep it off for redistribution. For a different Linux CPU
baseline supply `-DCOSMOLIKE_ARCH_FLAGS=...` through `CMAKE_ARGS`.

An unrepaired wheel still needs its native SDK. On Apple Silicon,
the next two steps bundle the shared libraries, including the OpenMP
runtime, with the extension. Start with just the wheel from Step :two:
in `dist/`.

**Step :three:** Install the macOS wheel repair tool in the build environment.

```bash
python -m pip install 'delocate>=0.13,<0.14'
```

**Step :four:** Write the repaired wheel to the folder used by the
[installation instructions](#install-a-local-wheel).

```bash
delocate-wheel --require-archs arm64 -w wheelhouse dist/cosmolike_core-*.whl
```

For the complete macOS and Linux build procedures, see the
[wheel workflow](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/lowrank_fftlog/.github/workflows/wheels.yml)
which uses delocate on macOS and auditwheel on Linux. Verify third-party licenses
before redistribution. Conda builds use the solver's shared libraries.
The [Rattler recipe](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/lowrank_fftlog/conda-recipe/recipe.yaml)
builds a local checkout.

### Check a repaired wheel

**Step :one:** From the checkout root, install the repaired wheel with its test and plotting dependencies.

```bash
python -m pip install --find-links ./wheelhouse 'cosmolike-core[dev,plot]==0.1.0'
```

**Step :two:** Save the absolute path to the test suite.

```bash
suite="$PWD/tests"
```

**Step :three:** Move to an empty directory so imports come from the installed package.

```bash
cd "$(mktemp -d)"
```

**Step :four:** Run the suite with the Cocoa paths unset for this command.

```bash
env -u ROOTDIR -u PYTHONPATH python -I -m pytest --import-mode=importlib -q "$suite"
```

The suite checks both native import orders in separate interpreters, invalid
inputs, sample ownership, non-Limber clustering, TATT, halo and 3PCF
diagnostics, and positive-definite Gaussian and full Fisher forecasts. The
smaller multipole interval in the smoke tests is confined to this suite.
