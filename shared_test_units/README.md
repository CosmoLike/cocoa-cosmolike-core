# Contents

1. [Running a frozen data-vector check](#run)
2. [How a project uses the shared checks](#project)
3. [Reading a prediction comparison](#comparison)
4. [Testing a hybrid emulator](#emulator)
5. [Checking a Fisher figure of merit](#fisher)
6. [Finding the implementation](#files)
7. [Checking the shared code itself](#core_tests)
8. [Appendix](#appendix)
   1. [What does a frozen reference contain?](#snapshot)
   2. [When should a reference be refreshed?](#refresh)
   3. [How can a new project use these checks?](#new_project)
   4. [Where should users look when a check fails?](#debug)

# Running a frozen data-vector check <a name="run"></a>

A frozen check asks whether the currently installed likelihood reproduces a
saved result when given the same data, parameters and numerical settings.
The example below evaluates LSST Y1 cosmic shear, galaxy–galaxy lensing and
galaxy clustering together (3×2pt), at one saved cosmology.

Assume Cocoa and the LSST Y1 project interface have been compiled, the Cocoa
Conda environment is active, and the working directory is `cocoa/Cocoa`.

**Step :one:** Activate Cocoa's project and library paths.

```bash
source start_cocoa.sh
```

**Step :two:** Set the OpenMP thread count for each worker and give BLAS one thread.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

The shared harness reads `OMP_NUM_THREADS` when Python imports the
package. Four is the default. A project harness or a race check requires at
least two so that different threads can actually reach the native code.
Set it before starting Python. Standalone plotting utilities can
also be imported and used in a serial process.

**Step :three:** Run the 3×2pt frozen reference check.

```bash
python -m pytest -s \
    projects/lsst_y1/tests/data_vector/test_examples.py::TestExample2ThreeXTwo::test_5_chi2_matches_frozen_reference
```

The report gives the measured statistic, the stored value and their
difference. Choose the project before running other checks. Its
`tests/README.md` and `tests/data_vector/README.md` describe its observables,
reference files, accepted options and optional studies.
[Core guide to running the tests](../README.md#tests)

# How a project uses the shared checks <a name="project"></a>

A project describes **what to calculate** in `tests/cocoa_test_utils.py`. It supplies
the compiled interface, survey likelihood, input files, fiducial parameters
and numerical settings. The shared checks describe **what to compare**.
A project can use the same comparison for two alignment models by supplying
their own parameters and corresponding data.

| Open in the LSST Y1 project | What to look for |
| --- | --- |
| `tests/cocoa_test_utils.py` | The survey's inputs and the shared harness bound to them. |
| `tests/data_vector/test_examples.py` | Each named class selects a survey probe and exposes checks for its supported alignment models. |
| `tests/data_vector/test_cache_consistency.py` | The perturbations and settings sequences offered by this project. |
| `tests/data_vector/test_fastpt.py` | The two FAST-PT implementations, CFASTPT and the Python FAST-PT. |
| `tests/data_vector/test_matter_power.py` | Matter-power comparisons: nonlinear power, EuclidEmulator2 and baryonic feedback. |
| `tests/data_vector/test_emul2.py` | The hybrid emulator checks and the saved points they read. |

The shared factories build test classes from the project description. Assigning
a class to its public `Test…` name in a project test file makes its methods
discoverable by pytest. The worker receives that project's harness by file
path, so two surveys can both call their adapter `cocoa_test_utils.py`.

**Why start a child process?** Cobaya can reuse an existing calculation, and
the compiled interface retains tables, array dimensions and other state in
the process. A fresh worker gives a comparison arm an independent model.
A cache test deliberately updates the existing model. It can
then compare its final result with an independent calculation initialized
directly at that same final configuration.

One return-to-point test evaluates the fiducial, visits nine perturbed
cosmologies in the same model, then evaluates the fiducial again. A difference
can expose a stale cache or a parallel calculation that depends on execution
order. The worker compares the final data-vector entries as well as the
scalar statistic. Repeating a fiducial without the detour exercises fewer
state transitions. [Harness and worker checks](harness.py)

# Reading a prediction comparison <a name="comparison"></a>

Suppose two implementations predict vectors $`m_A`$ and $`m_B`$ at the same
cosmology. Entries must represent the same observable, angular or
wavenumber bin, and tomographic pair in the same order. Let $`P`$ be the
precision matrix for the retained survey data. Both predictions use the same
mask and precision. Their squared distance is

```math
\delta m=m_B-m_A,\qquad
\Delta\chi^2=\delta m^{\mathsf T}P\,\delta m.
```

This is zero for identical predictions. Precision accounts for correlations, so
an offset shared by several bins can be more or less significant than the
individual bin errors suggest. Cocoa's numerical accuracy criterion for
this distance is $`\Delta\chi^2<0.2`$. Check what the selected test actually
asserts before interpreting a green pytest result.

| Reported quantity | How to interpret it |
| --- | --- |
| Prediction distance | Measures the change of the predicted mean in the survey metric. |
| Frozen reference statistic | Compares today's raw $`\chi^2`$ against the stored statistic for the same input. The shared example check requires an absolute difference below 0.2. |
| Return-to-point statistic | Measures the difference between evaluations at the identical point after a deliberate detour. The shared example check requires an absolute difference below $`10^{-4}`$. |
| Advisory comparison | Reports the size of an effect. Its test can enforce finite outputs or input consistency while leaving the size for scientific interpretation. |

The first two quantities answer different questions. If $`d`$ is the observed
vector, the difference of the two raw survey statistics also contains a term
linear in the residual $`m_A-d`$. A small raw difference therefore need not
imply close predictions. Checks comparing two physics prescriptions, such
as two nonlinear matter-power models, can show real modeling differences.
[Data-vector comparisons in the core guide](../README.md#dv_checks)

Choose ordinary MCMC, evaluate, Nautilus, minimization and profile settings
using **25 focused and 25 broad-prior joint cosmology and nuisance draws**
for each configuration. Save seeds and coordinates, reuse the same points
across candidates, and keep known failures as separate checks. Compare each
candidate with a stable higher-accuracy prediction at exactly the same
parameters. The cheapest tested setting with $`\Delta\chi^2<0.2`$ at every
focused point is suitable for ordinary use. Use posterior draws when
available, or draw from the bounded Fisher approximation and retain the
entire row. A nuisance parameter can amplify a small numerical error even
when the cosmology lies near the center of a two-dimensional contour.

Try inexpensive probe-specific controls before a global increase. After
one warm-up, measure mean runtime over ten changing points for each
accuracy-qualified candidate. Use the same inputs, installation and actual
OpenMP thread count with one BLAS thread. Compare costs on that host and
apply any YAML change explicitly.

Also measure the error at broad-prior extremes. Report any misses, their
coordinates and the cost and accuracy of a higher setting for reevaluating
such points. A miss confined to the tails calls for checking the affected
region before using it for inference. Repeated-call and thread-count checks
address determinism separately.

In `accuracy_suite`, A0 varies one numerical setting at the frozen
fiducial. The all-settings checks use the same probe, nuisance point and
masked precision with the project's pushed settings. The worker checks
the captured vector against its own likelihood score, then reports the
finite squared distance between predictions. [Fiducial numerical checks](../README.md#dv_accuracy)

In `nonlinear_suite`, both gravity-only HMCode2020 and HMCode2020 with
feedback at $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$ are measured against
one EE2 reference at each cosmology. The distances quantify the impact
of changing the physical prescription. [Nonlinear power comparison](../README.md#dv_halofit_ee2)

For the LSST Y1 CFASTPT versus Python FAST-PT comparison, `--high=0`
selects the frozen numerical settings and `--high=1` selects the comparison's
higher settings. `--mask=frozen` uses the stored scale cuts. The allowed mask
names come from the project. LSST Y1 also offers `--mask=ones`. These switches
apply to the comparison checks that read them.

# Testing a hybrid emulator <a name="emulator"></a>

The EMUL2 accuracy question is whether substituting the **whole hybrid theory**
changes the survey prediction at a fixed physical point. The reference is a
separate CAMB-only evaluation. The hybrid route supplies its own background,
distances, growth and power through its configured providers. CAMB runs
only on the reference side. A run that combines the CAMB background with
emulated matter power can diagnose the matter contribution alone.

Use the project's MCMC numerical settings on both sides. Keep the data
selection, input cosmology, nuisance parameters and nonlinear prescription
matched. In particular, raising CAMB to Fisher settings on one side changes
two things at once. Assess emulator support using the project's training
domain requirements and prior cuts. The shared comparison uses
$`0.2<\Omega_m<0.475`$ and $`0.89\le n_s\le1.04`$. A narrower
project prior or training limit further restricts the allowed points.

LSST Y1 stores its joint inputs in `tests/fisher_reference/` for shear
and its `3x2pt/` subdirectory for the joint probe. The standard driver
reads `prior_25_joint.txt` and `focused_25_joint.txt`. Both routes see the
same complete coordinates. The bounded Fisher approximation supplies the
focused draws and plotted contours. E5 reads these inputs directly.
A comparison that varies cosmology while holding nuisances fixed measures
only that restricted part of the emulator response.
Its advisory report identifies large distances and invalid candidate
predictions. Missing emulator installations can skip the test. Failure to
produce a required CAMB prediction or any valid matched pair is an error.
Check the project's E5 report for the number of valid pairs and their
distances. [Emulator comparisons and reference handling](emulator.py)

# Checking a Fisher figure of merit <a name="fisher"></a>

A likelihood can predict nearly identical means at one point and still give
inaccurate derivatives nearby. The cheap FoM check asks whether numerical
jitter in those derivatives could change a parameter forecast. The project
driver is `tests/check_fom_convergence.py`. Its benchmark defines the
physical model, fiducial and parameter list.

**The full baseline.** Write $`J`$ for the matrix whose column $`i`$ is the
derivative of the predicted data vector with respect to parameter $`i`$.
The single-step screen obtains a full baseline Fisher matrix at the
specified finite-difference spacing for each numerical column. Use the
ordinary native and CAMB controls and keep the ordinary non-Limber cap.
Disable both non-Limber early exits at every derivative stage, including
the baseline. The short global High/Higher/Highest sequence refines only
selected columns. Reserve the local-multiplier cost search for ordinary
sampling. Each saved FoM ratio describes the baseline that produced it.

```math
F_0=J^{\mathsf T}P J+F_{\rm prior}.
```

The five-point stencil evaluates the mean at offsets $`-2h,-h,0,h,2h`$ from
the fiducial for that parameter. A known analytic derivative can supply a
column directly. $`F_{\rm prior}`$ includes supported prior curvature. The
box bounds enter the choice of valid parameter range. For a pair of
parameters, the figure of merit is the inverse square root of the
determinant of their marginalized covariance block. A smaller allowed
ellipse gives a larger FoM.

**What the stencil can measure.** The fourth difference $`q_i`$ removes the
constant, linear, quadratic and cubic variation across the five points.
For uncorrelated numerical jitter of equal size at the five evaluations,
its covariance-weighted norm estimates a noise variance $`s_i^2`$ and
an apparent addition $`a_i`$ to Fisher information on that parameter.

```math
q_i=m_{-2}-4m_{-1}+6m_0-4m_{+1}+m_{+2},\qquad
s_i^2=\frac{q_i^{\mathsf T}P q_i}{70},\qquad
a_i=\frac{130}{144}\frac{s_i^2}{h_i^2}.
```

Here $`m_j`$ is the predicted vector at offset $`j h_i`$. The denominator 70 is
the sum of the squared fourth-difference weights. The factor 130/144 comes
from the squared five-point derivative weights. The noise model treats this
apparent extra information as a diagonal addition to $`F_0`$. Physical
fourth-order variation can also contribute to $`q_i`$. A smooth derivative
error or correlated errors between columns need not follow this noise model.

**What the higher settings recompute.** Each requested FoM target ranks the
baseline columns by their estimated contribution. By default the screen takes
columns covering 95% of that contribution for each target and includes the
target coordinates themselves among the numerical columns. It uses the union
of these selections. The higher rungs recompute their stencils and retain
the full baseline matrix for marginalization.

```math
R(a)=\frac{\mathrm{FoM}(F_0+\mathrm{diag}\,a)}
              {\mathrm{FoM}(F_0)},\qquad
\text{estimated fractional shift}
=\frac{R(a_{\rm higher})}{R(a_{\rm default})}-1 .
```

Both evaluations of $`R`$ use the same selected parameter columns. An omitted
column's higher-setting change is unknown. The percentage used for selection
therefore provides no bound on the error of a full refined Fisher matrix.
In `fom_accuracy.tsv`, the verdict compares the last two ladder rungs for
each target using the configured relative tolerance. LSST Y1's
`--validate-fisher-steps` runs the separate full audit at spacings
$`h`$ and $`h/2`$ and higher numerical settings. The project's
`--ladder` option selects settings for the cheap screen.

**Projection settings for derivatives.** A small parameter change can make
an adaptive non-Limber projection stop at a different multipole. The resulting
jump can enter a finite difference and bias a Fisher column. Every derivative
stage therefore sets both early-exit tolerances to zero and uses the
configured non-Limber multipole cap. Ordinary E5 comparisons use the
benchmark's production tolerances. [Fisher calculation](emulator.py)

# Finding the implementation <a name="files"></a>

The project adapter uses `shared_test_units.CocoaTestHarness` and exposes the
shared test factories required by its survey. LSST Y1's example test
classes call `u.example_suite`, which its adapter obtains from
`shared_test_units.suites`. The following modules implement the checks
and handle their saved outputs. [Package entry point](__init__.py)

| Module | Open it to trace |
| --- | --- |
| [common.py](common.py) | Shared thread and tolerance settings, model evaluation and numerical reports. |
| [harness.py](harness.py) | Per-project configuration, frozen state, native workers and settings sequences. |
| [suites.py](suites.py) | Factories for example, race, accuracy, matter-power and cache checks. |
| [projection_suites.py](projection_suites.py) | Projection, photo-z, non-Limber and scale-cut comparisons. |
| [native_integration.py](native_integration.py) | Radial integration trials, reference predictions, MPI point assignments and selection on focused and broad draws. |
| [nonlimber_bias.py](nonlimber_bias.py) | Compare FKEM and SVD clustering with freely varying quadratic galaxy bias. |
| [redshift.py](redshift.py) | Histogram and Akima redshift reconstructions on matched survey inputs. |
| [redshift_cache.py](redshift_cache.py) | Changing redshift tables and checking a restored native state. |
| [redshift_study.py](redshift_study.py) | Producing and comparing saved redshift study results. |
| [redshift_figures.py](redshift_figures.py) | Plotting saved reconstructions and per-bin changes. |
| [covariance.py](covariance.py) | Checking a project's compiled covariance forecast and survey layout. |
| [fisher.py](fisher.py) | Derivatives, baseline Fisher information, noise estimates and bounded samples. |
| [emulator.py](emulator.py) | Matched theory predictions, reference archives and FoM stage selection. |
| [freeze.py](freeze.py) | Creating reference configurations, data, statistics and manifests. |
| [survey_accuracy.py](survey_accuracy.py) | Joint focused and broad comparisons. The two reference predictions are saved in `reference.npz` for each survey case. |
| [survey_refinement.py](survey_refinement.py) | Local grid tests and the native postprocessing comparison. Its separate pair uses `native_post_reference.npz`. |
| [w0wa_jobs.py](w0wa_jobs.py) | Assign focused and broad points together, keep the original point order and share CAMB within compatible integration trials. |
| [reference_store.py](reference_store.py) | Storing refined reference data vectors and reusing them when their key (likelihood, setting, points, physics) matches; an entry computed with other sources is reused after one recomputed row agrees with it. |
| [figures.py](figures.py) | Plots photo-z and accuracy comparisons. Computes shear responses to matter-power scales and redraws them from saved arrays. |

# Checking the shared code itself <a name="core_tests"></a>

Survey tests import the [shared factories and harness](#project) and call
them during project pytest runs. The standalone checks below have their
own entry points. Running a project’s tests does not launch these checks.
Use the activated Cocoa environment and CPU settings from [Step 2](#run).
For the following commands, start in `cocoa/Cocoa`.

**Step :one:** Enter the core source directory.

```bash
cd external_modules/code/cosmolike_core
```

**Step :two:** Run the Python tests of the shared code.

```bash
python -m pytest shared_test_units/tests/test_*.py
```

| Test module | What it exercises |
| --- | --- |
| [test_freeze.py](tests/test_freeze.py) | Preservation of declared physical settings when writing a reference configuration. |
| [test_hybrid_sampling.py](tests/test_hybrid_sampling.py) | Hybrid-theory selection, sampler outputs and checkpoint handling. |
| [test_matter_emulator_draws.py](tests/test_matter_emulator_draws.py) | Eligibility of sampled cosmologies and the accuracy settings used to evaluate them. |
| [test_previous_run.py](tests/test_previous_run.py) | Check earlier runs, changed settings, forced recomputation and damaged files. |
| [test_w0wa_jobs.py](tests/test_w0wa_jobs.py) | Check MPI assignment, common warm-ups and ordering with one, two and 18 ranks. |
| [test_reference_store.py](tests/test_reference_store.py) | When a stored reference is reused or computed again: each key part, the one-row check of other sources, Git LFS pointers, changed numbers and atomic writes. |
| [test_interpreter_guard.py](tests/test_interpreter_guard.py) | No test driver or script launches the Conda interpreter (`$CONDA_PREFIX/bin/python`) instead of the `.local` virtual environment's `python`. |
| [test_threads.py](tests/test_threads.py) | Thread settings in fresh Python processes and serial access to independent utilities. |

**Step :three:** To check native FFT lengths, run the standalone driver
with the Cocoa compiler, GSL and FFTW available.

```bash
python shared_test_units/tests/fft_parity_check/check_fft_parity.py
```

Some FFTLog and FAST-PT kernels split the transform at its midpoint and
require an even length. The driver builds two small C programs against the
current sources. The first compares the selected lengths with independently
enumerated admissible sizes. The second calls the FAST-PT `J_abl` kernel
and checks bitwise agreement across repeated calls and fresh processes at
one and four OpenMP threads. The requested length 242 illustrates the
problem. The next two admissible sizes are 243 and 245, while the smallest
suitable even size is 250. [FFT parity check](tests/fft_parity_check/check_fft_parity.py)

The remaining native checks take explicit builds, inputs or output paths.
Use the linked entry point or guide to select the relevant one. Running the
four Python modules above requires none of these specialist builds.

| Standalone entry point | Calculation and inputs |
| --- | --- |
| [Allocator driver](tests/allocator_zero_check/README.md) | `run_checks.py` builds a C driver and tests empty extents, alignment and ownership against a specified source revision. |
| [Bridge state driver](tests/bridge_state_check/check_bridge_state.py) | `check_bridge_state.py` builds current and reference interfaces, then compares state transitions in separate processes. |
| [Bridge cache capture](tests/bridge_cache_check/README.md) | `capture.py freeze` saves project inputs. `capture.py capture` evaluates a specified native interface on those inputs. |
| [Likelihood state driver](tests/likelihood_state_check/check_likelihood_state.py) | `check_likelihood_state.py` uses a specified LSST Y1 extension and fresh output directory. Its [input tests](tests/likelihood_state_check/test_inputs.py) exercise file-copy isolation independently. |
| [Supplied bispectrum capture](tests/supplied_baseline_check/capture_default.py) | `capture_default.py` reads the specified DES three-point extension and project test inputs, then saves arrays for reference comparisons. |
| [Retained FFT plan guide](tests/threepcf_fft_plan_check/RUN_RECORD.md) | `build_validation.py` prepares an instrumented extension and a separate pytest directory. Run the generated transform tests against that build. |
| [Three-point variance guide](tests/threepcf_variance_check/VALIDATION.md) | `test_snapshot.py` and `test_fit_input.py` exercise the chosen DES three-point extension, the project’s helpers and optional fit inputs. |

The [source maintenance and study records](../dev_scripts/README.md) explain
the historical measurements kept alongside these checks.


# Appendix <a name="appendix"></a>

## What does a frozen reference contain? <a name="snapshot"></a>

For projects using the shared freeze tool, `tests/frozen/` contains the
survey inputs needed for these checks. A copy of the source evaluate YAML
records where a setup came from. Its expanded configuration module records
the likelihood/theory settings and sampled-parameter point. Depending on
the project, a descriptor may select a generated vector for an alignment
model or name a different scale-cut mask. `frozen/reference_chi2.json`
holds the statistic to reproduce.

For a project that pins an independent random-model input table, the table
contains the parameter values, held groups and seeds. The pushed vectors
are stored separately. Their reference records the input digest, and the
test compares the exact coordinates before scoring the ordinary prediction.

`tests/manifest_sha256.json` records a digest for every included file, keyed
by its path. Verification detects a modified file, a missing one and an extra
one. Python bytecode and operating-system metadata are excluded. A matching
manifest establishes input identity. The live likelihood calculation then
tests whether the current implementation still reproduces the reference.

## When should a reference be refreshed? <a name="refresh"></a>

Refresh after an intentional change in the physical inputs or reference
definition. First review the changed inputs, settings and expected physical
effect. Preserve a known-good revision before replacing the snapshot.

| Project generator option | Files it regenerates |
| --- | --- |
| `--tatt-masks` | Mask descriptors in projects that provide TATT mask variants. |
| `--baryons` | Method-specific baryon vectors in projects that support them. |
| `--nmodels` | Stored high-accuracy vectors for the chosen random-model examples. |
| `--refreeze EXAMPLE` | One example's expanded configuration and its reference statistics; the data vectors and the other examples stay. It warns about generated vectors and N-models archives built from that example. |
| `--overwrite` | The full snapshot, source data, expanded configurations and reference statistics. |

Incremental modes verify the current manifest first, update the requested
products, then write a new manifest. Supported projects accept individual
example keys after `--nmodels`. A full `--overwrite` recreates the frozen
directory and writes its manifest last. It preserves existing
`nmodels_<example>.npz` files for the currently declared random-model examples.
The settings fingerprint cannot detect changed input-file contents under the
same filename. Recompute those vectors explicitly when their physical inputs
change. Preserve a separate copy of any other files kept in `tests/frozen/`.
For example, LSST Y1’s full refresh removes `frozen/emulator_precision/`.
Its E5 check reads the separate tables in `tests/fisher_reference/`. [Freeze workflow](freeze.py)

### Reusing numerical predictions in a new run

A run looks for matching predictions in the current run folder first.
The w0wa driver in LSST Y1, Roman real and DES Y3 also checks the
published reference store. Before computing a missing reference, the
drivers look for a successful step in another run under the same
project's `chains/data_vector_tests/` directory. Both the last status
in `summary.txt` and the completion marker in `progress.txt` must agree.

The inputs, point order, source identity and saved checksums must match.
The new calculation checks the data layout and precision against the
current model and writes its own copy. In the shared survey driver, an
older archive without the required checksums needs a fresh calculation.
Pass `--recompute-references` to calculate the references again.
The new run measures its own times.

## How can a new project use these checks? <a name="new_project"></a>

Start with LSST Y1's `tests/cocoa_test_utils.py`, `tests/conftest.py` and
`tests/data_vector/test_examples.py`. Keep the compiled interface, likelihood
names, sampled points, mask choices and numerical settings in the new
project's adapter. Configure its frozen inputs and a reference measurement
for a physical observable it actually implements.

Expose the relevant shared checks under named pytest classes in the project.
Use the project's configuration hooks for its accepted masks and comparison
options. Run collection first, then reproduce one reference point before
adding checks that compare two numerical settings. A project with different
observables can supply its own tests while using the shared comparison and
reporting code where the predictions have the same meaning.

## Where should users look when a check fails? <a name="debug"></a>

| First symptom | First comparison |
| --- | --- |
| A module or likelihood cannot be imported | Check the activated Cocoa environment and the project's compiled interface. |
| Frozen inputs changed | Read the missing, extra and changed paths in the manifest error. Compare against the last intentional reference revision. |
| A result changes after a detour | Compare the returning fiducial with the fresh-model arm using identical mask, parameters and thread settings. |
| A prediction distance is unexpectedly large | Compare the ordered means with the same scale cuts and precision, then identify the affected probe or bins. |
| E5 reports invalid points | Inspect the installed theory providers and the per-point CAMB and emulator status in the run directory. |
| The final FoM rung changes appreciably | Inspect `fom_accuracy.tsv`, the measured stencil names and the saved numerical settings for the two rungs. |
