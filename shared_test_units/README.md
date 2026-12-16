# Contents

1. [Running a frozen data-vector check](#run)
2. [How a project uses the shared checks](#project)
3. [Reading a prediction comparison](#comparison)
4. [Testing a hybrid emulator](#emulator)
5. [Checking a Fisher figure of merit](#fisher)
6. [Finding the implementation](#files)
7. [Checking the shared code itself](#core_tests)
8. [Appendix](#appendix)
   1. [FAQ: What does a frozen reference contain?](#snapshot)
   2. [FAQ: When should a reference be refreshed?](#refresh)
   3. [FAQ: How can a new project use these checks?](#new_project)
   4. [FAQ: Where should users look when a check fails?](#debug)
   5. [FAQ: How much RAM should I allow for a data-vector run?](#memory)

# Running a frozen data-vector check <a name="run"></a>

A frozen check measures whether the currently installed likelihood reproduces
a saved result when given the same data, parameters and numerical settings;
the saved inputs live in each project's `tests/frozen/` folder.
The example below evaluates LSST Y1 cosmic shear, galaxy–galaxy lensing and
galaxy clustering together (3×2pt), at one saved cosmology.

Assume Cocoa and the LSST Y1 project interface have been compiled, the Cocoa
Conda environment is active, and the working directory is `cocoa/Cocoa`.

**Step :one:**: Activate Cocoa's project and library paths.

```bash
source start_cocoa.sh
```

**Step :two:**: Set the OpenMP thread count for each worker and give BLAS one thread.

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

**Step :three:**: Run the 3×2pt frozen reference check.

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
A project can use the same comparison for two intrinsic-alignment models by
supplying their own parameters and corresponding data. The two models of how
galaxy shapes align with the large-scale tidal field are NLA (nonlinear linear
alignment) and TATT (tidal alignment and tidal torquing).

**Table 1.** Where a project binds the shared checks: each row names one LSST Y1 test file and what to look for in it.

| Open in the LSST Y1 project | What to look for |
| --- | --- |
| `tests/cocoa_test_utils.py` | The survey's inputs and the shared harness bound to them. |
| `tests/data_vector/test_examples.py` | Each named class selects a survey probe and exposes checks for its supported alignment models. |
| `tests/data_vector/test_cache_consistency.py` | The perturbations and settings sequences offered by this project. |
| `tests/data_vector/test_fastpt.py` | The two implementations of FAST-PT, the algorithm that evaluates perturbation-theory mode-coupling integrals with FFTs: the C port CFASTPT and the Python package FAST-PT. |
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
can expose an out-of-date cache or a parallel calculation that depends on execution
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

**Table 2.** The reported comparison quantities: each row names one quantity and how to read it.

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

Choose the MCMC baseline (the default settings of MCMC, evaluate, Nautilus,
minimization and profile runs) using **25 focused and 25 broad-prior joint
cosmology and nuisance draws** for each configuration. Save seeds and
coordinates, reuse the same points across candidates, and keep known failures
as separate checks. Compare each candidate with a stable higher-accuracy
prediction at exactly the same parameters. Use posterior draws when
available, or draw from the bounded Fisher approximation and retain the
entire row. A nuisance parameter can amplify a small numerical error even
when the cosmology lies near the center of a two-dimensional contour.

The selection script tests candidates in a fixed order written in it, with
inexpensive probe-specific controls before a global increase. The base is
the first candidate in that order with $`\Delta\chi^2<0.2`$ at every focused
point. The script then selects the last stricter passing candidate whose
median $`\Delta\chi^2`$ gain over the base is at least 0.1, over the focused
or over the broad points, and whose added cost stays, in CosmoLike time and
in CAMB time separately, under 10% of the base or under 0.01 s per
evaluation. The script's record commits each candidate's CosmoLike and CAMB
times with a hash of its settings: one warm-up, then the mean over ten
changing points, with one BLAS thread. Timing runs use five OpenMP
threads, or every usable core of a machine with fewer than five; the
drivers stop with that instruction when `OMP_NUM_THREADS` differs.
Re-timing is a separate explicit step outside the reproduction order;
timings taken during a run are reported and never select. Apply any YAML
change explicitly.

Also measure the error at broad-prior extremes. The script reports every
miss with its coordinates and chooses the postprocessing setting: among the
candidates at least as strict as the MCMC baseline, the first with
$`\Delta\chi^2<0.2`$ at every broad point or, when none passes, the one whose
largest per-configuration median $`\Delta\chi^2`$ is smallest, with a warning
listing the failing points. Broad-prior misses alone never force a slower
MCMC baseline; the user decides whether to request more precision or to
correct those points in postprocessing. Repeated-call and thread-count
checks address determinism separately.

In `accuracy_suite`, A0 varies one numerical setting at the stored
fiducial. The all-settings checks use the same probe, nuisance point and
masked precision with the project's pushed settings. The worker checks
the captured vector against its own likelihood score, then reports the
finite squared distance between predictions. [Fiducial numerical checks](../README.md#dv_accuracy)

In `nonlinear_suite`, both gravity-only HMCode2020 and HMCode2020 with
feedback at $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$ are measured against
one EuclidEmulator2 (EE2) reference at each cosmology. The distances quantify the impact
of changing the physical prescription. [Nonlinear power comparison](../README.md#dv_halofit_ee2)

For the LSST Y1 CFASTPT versus Python FAST-PT comparison, `--high=0`
selects the stored numerical settings and `--high=1` selects the comparison's
higher settings. `--mask=frozen` uses the stored scale cuts. The allowed mask
names come from the project. LSST Y1 also offers `--mask=ones`. These switches
apply to the comparison checks that read them.

# Testing a hybrid emulator <a name="emulator"></a>

EMUL2 names the `use_emulator: 2` likelihood route, in which trained emulators
supply every theory quantity and CAMB never runs. The EMUL2 accuracy question
is whether substituting the **whole hybrid theory**
changes the survey prediction at a fixed physical point. The reference is a
separate CAMB-only evaluation. The hybrid route supplies its own background,
distances, growth and power through its configured providers. CAMB runs
only on the reference side. A run that combines the CAMB background with
emulated matter power can diagnose the matter contribution alone.

Use the project's MCMC numerical settings on both sides. Keep the data
selection, input cosmology, nuisance parameters and nonlinear prescription
matched. In particular, raising CAMB to Fisher settings on one side changes
two things at once. Assess emulator support using the project's training
domain requirements and prior cuts. The shared comparison intersects the
example priors with the test box of [emulator.py](emulator.py):

    0.2 < Omega_m < 0.475
    0.89 <= n_s <= 1.04
    1 < 10^9 A_s <= 3.5
    H_0 < 85 km/s/Mpc
    w_0 > -2
    w_0 + w_a < -0.4
    Omega_b h^2 < 0.035

It also checks that the example priors carry the EMUL2 support caps
$`w_0\ge-1.35`$, $`w_0+w_a\le-0.7`$ and $`n_s\le1.0625`$. A narrower
project prior or training limit further restricts the allowed points.

LSST Y1 stores its joint inputs in `tests/fisher_reference/` for shear
and its `3x2pt/` subdirectory for the joint probe. The standard driver
reads `prior_25_joint.txt` and `focused_25_joint.txt`. Both routes see the
same complete coordinates. The bounded Fisher approximation supplies the
focused draws and plotted contours. E5, the emulator-accuracy check that scores the full hybrid route against a
separate CAMB-only evaluation, reads these inputs directly.
A comparison that varies cosmology while holding nuisances fixed measures
only that restricted part of the emulator response.
Its advisory report identifies large distances and invalid candidate
predictions. Missing emulator installations can skip the test. Failure to
produce a required CAMB prediction or any valid matched pair is an error.
Check the project's E5 report for the number of valid pairs and their
distances. [Emulator comparisons and reference handling](emulator.py)

# Checking a Fisher figure of merit <a name="fisher"></a>

A likelihood can predict nearly identical means at one point and still give
inaccurate derivatives nearby. The cheap figure-of-merit (FoM) check measures whether numerical
jitter in those derivatives could change a parameter forecast. The project
driver is `tests/check_fom_convergence.py`. Its benchmark defines the
physical model, fiducial and parameter list.

**The full baseline.** Write $`J`$ for the matrix whose column $`i`$ is the
derivative of the predicted data vector with respect to parameter $`i`$.
The single-step screen obtains a full baseline Fisher matrix at the
specified finite-difference spacing for each numerical column. Use the
MCMC-baseline native and CAMB controls and keep that baseline's non-Limber cap.
Disable both non-Limber early exits at every derivative stage, including
the baseline. The short global High/Higher/Highest sequence refines only
selected columns. Reserve the local-multiplier cost search for MCMC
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
configured non-Limber multipole cap. Outside derivative stages, E5
comparisons use the benchmark's production tolerances.
[Fisher calculation](fisher.py)

# Finding the implementation <a name="files"></a>

The project adapter uses `shared_test_units.CocoaTestHarness` and exposes the
shared test factories required by its survey. LSST Y1's example test
classes call `u.example_suite`, which its adapter obtains from
`shared_test_units.suites`. The following modules implement the checks
and handle their saved outputs. [Package entry point](__init__.py)

**Table 3.** The shared source files: each row names one file and the calculation to trace in it.

| Module | Open it to trace |
| --- | --- |
| [common.py](common.py) | Shared thread and tolerance settings, model evaluation and numerical reports. |
| [harness.py](harness.py) | Per-project configuration, frozen state, native workers and settings sequences. |
| [suites.py](suites.py) | Factories for example, race, accuracy, matter-power and cache checks. |
| [projection_suites.py](projection_suites.py) | Projection, photo-z, non-Limber and scale-cut comparisons. |
| [native_integration.py](native_integration.py) | Radial integration trials, reference predictions, MPI point assignments and selection on focused and broad draws. |
| [estimate_memory.py](estimate_memory.py) | [Compare per-node RAM estimates](#memory) for several MPI rank counts before launching a job. |
| [ladder_memory.py](ladder_memory.py) | Read the native integration and w0wa trials from the project's own test drivers. |
| [projection_memory.py](projection_memory.py) | Count retained and temporary arrays for real-space and Fourier projections. |
| [nonlimber_bias.py](nonlimber_bias.py) | Compare FKEM and SVD clustering with freely varying quadratic galaxy bias. |
| [nonlimber_joint.py](nonlimber_joint.py) | Compare the final N-models example with stricter non-Limber and integration controls. Each project declares its probes and boundary points in `tests/data_vector/nonlimber_joint_refinement.py`. |
| [run_joint_refinement.sh](run_joint_refinement.sh) | Run the diagnostic after the last Stage 2 selection. Resume checks the effective model, CAMB settings, point bank and saved outputs before reusing a result. A missing or stale record triggers this step again. Publication verifies the same record before copying files. |
| [redshift.py](redshift.py) | Histogram and Akima (a local cubic interpolation that limits overshoot) redshift reconstructions on matched survey inputs. |
| [redshift_cache.py](redshift_cache.py) | Changing redshift tables and checking a restored native state. |
| [redshift_study.py](redshift_study.py) | Producing and comparing saved redshift study results. |
| [redshift_figures.py](redshift_figures.py) | Plotting saved reconstructions and per-bin changes. |
| [covariance.py](covariance.py) | Checking a project's compiled covariance forecast and survey layout. |
| [covariance_checks.py](covariance_checks.py) | Row permutations, invalid covariance sums and false FoM plateaus. |
| [covariance_derivatives.py](covariance_derivatives.py) | Fixed CPL (the $`w(a)=w_0+w_a(1-a)`$ dark-energy parametrization) derivative inputs for the survey covariance checks. |
| [covariance_fom.py](covariance_fom.py) | Covariance sensitivity measured with one fixed set of data-vector derivatives. |
| [covariance_profiles.py](covariance_profiles.py) | Resolve matched forecast settings, verify CAMB and report advisory accuracy differences. |
| [covariance_diagnostics.py](covariance_diagnostics.py) | Score paired fixed-truth noise and swap individual covariance components. |
| [covariance_metrics.py](covariance_metrics.py) | How a covariance changes local parameter forecasts. |
| [covariance_check.sh](covariance_check.sh) | The sourced stage that runs a project's covariance unit checks and collects their logs. |
| [covariance_run.sh](covariance_run.sh) | The sourced stages that run a project's covariance forecast steps under MPI with resumable progress. |
| [fisher.py](fisher.py) | Derivatives, baseline Fisher information, noise estimates and bounded samples. |
| [emulator.py](emulator.py) | Matched theory predictions, reference archives and FoM stage selection. |
| [freeze.py](freeze.py) | Creating reference configurations, data, statistics and manifests. |
| [survey_test_settings.py](survey_test_settings.py) | Load the chosen project's `tests/survey_test_settings.py` by path. The project declares the example numbers, benchmark files, masks and forecast choices. |
| [interface_logging.py](interface_logging.py) | Check C diagnostic levels on a compiled interface supplied by a project test. |
| [survey_accuracy.py](survey_accuracy.py) | Joint focused and broad comparisons. The two reference predictions are saved in `reference.npz` for each survey case. |
| [survey_refinement.py](survey_refinement.py) | Local grid tests and the native postprocessing comparison. Its separate pair uses `native_post_reference.npz`. |
| [survey_benchmarks.py](survey_benchmarks.py) | Preparing run-local emulator and Fisher inputs at selected survey settings. |
| [survey_bias.py](survey_bias.py) | Galaxy clustering projections compared on the survey accuracy point banks. |
| [survey_blocks.py](survey_blocks.py) | Which observed data-vector block a local integration control changes. |
| [survey_cost.py](survey_cost.py) | Complete survey models measured at the broad point with the largest error. |
| [survey_fisher.py](survey_fisher.py) | Writing a survey accuracy case as a run-local Fisher benchmark. |
| [survey_nmodels.py](survey_nmodels.py) | The 75 joint survey points measured against a refined prediction. |
| [survey_plots.py](survey_plots.py) | Plotting one survey's saved accuracy scores and joint parameter points. |
| [survey_points.py](survey_points.py) | Drawing joint survey test points from a saved Fisher forecast. |
| [survey_projections.py](survey_projections.py) | Live projection settings compared on one loaded CAMB survey prediction. |
| [survey_settings.py](survey_settings.py) | Writing the settings a selection chose into a yaml, keeping its comments. |
| [survey_table.py](survey_table.py) | Paired broad-point accuracy and component costs summarized for a survey run. |
| [accuracy_diagnostic.py](accuracy_diagnostic.py) | Numerical-setting measurements at a fixed survey point against a common reference. |
| [refined_cost.py](refined_cost.py) | Rescoring a timed broad-tail diagnosis against finer native quadrature. |
| [baseline_yamls.py](baseline_yamls.py) | Writing, checking and comparing the baseline yamls of a project's tests. |
| [focused_tables.py](focused_tables.py) | Writing the E5 focused tables of a saved Fisher reference folder. |
| [ee2_benchmark.py](ee2_benchmark.py) | EE2 implementation comparisons on the survey's inputs, timing the boost alone. |
| [plot_fastpt_sweep.py](plot_fastpt_sweep.py) | Drawing the CFASTPT versus FAST-PT distances saved by the project tests. |
| [w0wa_jobs.py](w0wa_jobs.py) | Assign focused and broad points together, keep the original point order and share CAMB within compatible integration trials. |
| [reference_store.py](reference_store.py) | Storing refined reference data vectors and reusing them when their key (likelihood, setting, points, physics) matches; an entry computed with other sources is reused after one recomputed row agrees with it. |
| [figures.py](figures.py) | Plots photo-z and accuracy comparisons. Computes shear responses to matter-power scales and redraws them from saved arrays. |
| [mpi_pytest.py](mpi_pytest.py) | Scheduling the fiducial checks and logging each MPI rank's work. |
| [row_evaluations.py](row_evaluations.py) | Distributing independent data-vector rows among MPI evaluation workers. |
| [rank_entry.py](rank_entry.py) | Capturing the rank's CPU mask before a test script loads OpenMP. |
| [worker_preflight.py](worker_preflight.py) | Each MPI rank's cores and the OpenMP teams of a fresh numerical worker. |
| [worker_process.py](worker_process.py) | Keeping each numerical subprocess on the CPUs assigned to its MPI rank. |
| [worker_loop.c](worker_loop.c) | The Linux OpenMP placement probe that `worker_preflight.py` compiles and loads. |
| [terminal_output.py](terminal_output.py) | Short step reports printed after `tee` has saved the full command output. |

# Checking the shared code itself <a name="core_tests"></a>

Survey tests import the [shared factories and harness](#project) and call
them during project pytest runs. The standalone checks below have their
own entry points. Running a project’s tests does not launch these checks.
The commands assume the activated Cocoa environment and start in
`cocoa/Cocoa`.

**Step :one:**: Set the OpenMP thread count for each worker and give BLAS one thread.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Enter the core source directory.

```bash
cd external_modules/code/cosmolike_core
```

**Step :three:**: Run the Python tests of the shared code.

```bash
python -m pytest shared_test_units/tests/test_*.py
```

**Table 4.** The unit tests of the shared code: each row names one test module and what it exercises. The pytest command above collects every row.

| Test module | What it exercises |
| --- | --- |
| [test_freeze.py](tests/test_freeze.py) | Preservation of declared physical settings when writing a reference configuration. |
| [test_hybrid_sampling.py](tests/test_hybrid_sampling.py) | Hybrid-theory selection, sampler outputs and checkpoint handling. |
| [test_matter_emulator_draws.py](tests/test_matter_emulator_draws.py) | Eligibility of sampled cosmologies and the accuracy settings used to evaluate them. |
| [test_previous_run.py](tests/test_previous_run.py) | Check earlier runs, changed settings, forced recomputation and damaged files. |
| [test_w0wa_jobs.py](tests/test_w0wa_jobs.py) | Check MPI assignment, common warm-ups and ordering with one, two and 18 ranks. |
| [test_reference_store.py](tests/test_reference_store.py) | When a stored reference is reused or computed again: each key part, the one-row check of other sources, Git LFS (large-file storage) pointers, changed numbers and atomic writes. |
| [test_interpreter_guard.py](tests/test_interpreter_guard.py) | No test driver or script launches the Conda interpreter (`$CONDA_PREFIX/bin/python`) instead of the `.local` virtual environment's `python`. |
| [test_threads.py](tests/test_threads.py) | Thread settings in fresh Python processes and serial access to independent utilities. |
| [test_accuracy_diagnostic_mpi.py](tests/test_accuracy_diagnostic_mpi.py) | Complete timing records and collective root failures without model builds. |
| [test_baseline_output.py](tests/test_baseline_output.py) | The baseline YAML summary and file-level failures with temporary files. |
| [test_bias_mpi.py](tests/test_bias_mpi.py) | Bias-study MPI placement with small, deterministic model stand-ins. |
| [test_covariance_fom.py](tests/test_covariance_fom.py) | Covariance convergence records without evaluating a cosmological model. |
| [test_covariance_profiles.py](tests/test_covariance_profiles.py) | Profile selection, shared derivative inputs and saved forecast reports. |
| [test_covariance_camb.py](tests/test_covariance_camb.py) | Applied CAMB controls and transfer ranges. |
| [test_covariance_diagnostics.py](tests/test_covariance_diagnostics.py) | Paired noise and component substitutions with small covariances. |
| [test_covariance_metrics.py](tests/test_covariance_metrics.py) | Covariance forecasts with small analytic Gaussian models. |
| [test_ee2_threads.py](tests/test_ee2_threads.py) | Rank-sized EE2 timing labels and records without running the emulator. |
| [test_fastpt_distribution.py](tests/test_fastpt_distribution.py) | FAST-PT MPI assembly and record ownership with synthetic sweeps. |
| [test_fisher_mpi.py](tests/test_fisher_mpi.py) | Work distribution and numerical order of the MPI Fisher refinements. |
| [test_fisher_windows.py](tests/test_fisher_windows.py) | Fisher window handling under pytest and under `mpirun`. |
| [test_survey_test_settings.py](tests/test_survey_test_settings.py) | Independent project settings and missing declarations. |
| [test_mpi_pytest.py](tests/test_mpi_pytest.py) | MPI job boundaries without constructing cosmological models. |
| [test_native_mpi.py](tests/test_native_mpi.py) | Native integration trials assigned across MPI ranks. |
| [test_native_output.py](tests/test_native_output.py) | The focused native selection summary from selected score arrays. |
| [test_nonlimber_joint.py](tests/test_nonlimber_joint.py) | Joint settings, boundary points and split scores without a model. |
| [test_joint_inputs.py](tests/test_joint_inputs.py) | Reject incomplete or mismatched joint records before publication. |
| [test_joint_sequence.py](tests/test_joint_sequence.py) | Check that the final settings reach the joint step before Stage 4. |
| [test_point_distribution.py](tests/test_point_distribution.py) | Order, completeness and setup ownership in the MPI accuracy checks. |
| [test_projection_exports.py](tests/test_projection_exports.py) | The integration imports used by existing survey test scripts. |
| [test_estimate_memory.py](tests/test_estimate_memory.py) | Per-node budgets, lens parameters, band centers and simultaneous allocations. |
| [test_projection_memory.py](tests/test_projection_memory.py) | Allocation sizes for the Limber, FKEM and SVD paths. |
| [test_stage7_output.py](tests/test_stage7_output.py) | The terminal view that summarizes advisory EMUL2 versus CAMB comparisons. |
| [test_survey_accuracy.py](tests/test_survey_accuracy.py) | Survey accuracy decisions with fixed synthetic records and no model runs. |
| [test_survey_blocks.py](tests/test_survey_blocks.py) | Native block checks with small deterministic masked vectors. |
| [test_survey_cost.py](tests/test_survey_cost.py) | Diagnostic control coverage and fixed-point scoring without model runs. |
| [test_survey_plots.py](tests/test_survey_plots.py) | The saved survey accuracy figure rendered from synthetic point records. |
| [test_survey_points.py](tests/test_survey_points.py) | Joint Fisher and prior draws without a likelihood evaluation. |
| [test_survey_projections.py](tests/test_survey_projections.py) | Live projection trials with a deterministic in-memory survey. |
| [test_survey_refinement.py](tests/test_survey_refinement.py) | Independent grid decisions and fixed-CAMB native postprocessing trials. |
| [test_survey_table.py](tests/test_survey_table.py) | Paired survey table arithmetic and score reconciliation without models. |
| [test_terminal_output.py](tests/test_terminal_output.py) | Regression checks for human-readable test output and the full step log. |
| [test_worker_launches.py](tests/test_worker_launches.py) | Subprocess creation kept in one place so new tests inherit rank affinity. |
| [test_worker_preflight.py](tests/test_worker_preflight.py) | Wrong worker placement, separate probe files on resume and failed builds. |
| [test_worker_process.py](tests/test_worker_process.py) | Worker launches preserving rank affinity and subprocess behavior. |

**Step :four:**: To check native FFT lengths, run the standalone driver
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

A project run checks launch sites in the shared code and its own project.
The two launch checks in a standalone core run inspect all participating
projects. [Project selection](tests/cocoa_launch_scope.py)

The remaining native checks take explicit builds, inputs or output paths.
Use the linked entry point or guide to select the relevant one. The pytest
command above requires none of these specialist builds.

**Table 5.** The standalone native checks: each row names one entry point and its calculation and inputs.

| Standalone entry point | Calculation and inputs |
| --- | --- |
| [Allocator driver](tests/allocator_zero_check/README.md) | `run_checks.py` builds a C driver and tests empty extents, alignment and ownership against a specified source revision. |
| [Bridge state driver](tests/bridge_state_check/check_bridge_state.py) | Compare state transitions in fresh processes using `--interface` and `--module`. Add `--reference-interface` to compare compatible builds. |
| [Bridge cache capture](tests/bridge_cache_check/README.md) | Freeze controlled inputs and compare bridge states for two supplied bispectra. |
| [Likelihood input checks](tests/likelihood_state_check/test_inputs.py) | Check [copy and hash verification](tests/likelihood_state_check/check_likelihood_state.py) with temporary files. A survey owns the likelihood command and frozen cases. |
| [Supplied bispectrum capture](tests/supplied_baseline_check/VALIDATION.md) | Save predictions for a complete bispectrum table using the selected extension and project input functions. |
| [Retained FFT plan guide](tests/threepcf_fft_plan_check/RUN_RECORD.md) | Build a private extension with FFTW counters and run the copied transform checks. |
| [Three-point variance guide](tests/threepcf_variance_check/VALIDATION.md) | Check shared smoothing integrals, supplied inputs and covariance calculations with a selected 3PCF interface. |

Each project keeps its measured records, module names and example choices
under its own `tests/` folder. For a worked example, see
`projects/des_3pcf/tests/studies/native_3pcf_validation.md` in Cocoa.
Keep the inputs and build hashes together when comparing numerical runs.


# Appendix <a name="appendix"></a>

## FAQ: What does a frozen reference contain? <a name="snapshot"></a>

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
test compares the exact coordinates before scoring the MCMC-baseline prediction.

`tests/manifest_sha256.json` records a digest for every included file, keyed
by its path. Verification detects a modified file, a missing one and an extra
one. Python bytecode and operating-system metadata are excluded. A matching
manifest establishes input identity. The live likelihood calculation then
tests whether the current implementation still reproduces the reference.

## FAQ: When should a reference be refreshed? <a name="refresh"></a>

Refresh after an intentional change in the physical inputs or reference
definition. First review the changed inputs, settings and expected physical
effect. Preserve a known-good revision before replacing the snapshot.

**Table 6.** The reference generator options: each row names one option and the files it regenerates.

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
LSST Y1’s E5 check reads the separate tables in `tests/fisher_reference/`,
which a refresh of `tests/frozen/` does not touch. [Freeze workflow](freeze.py)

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

## FAQ: How can a new project use these checks? <a name="new_project"></a>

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

## FAQ: Where should users look when a check fails? <a name="debug"></a>

**Table 7.** First comparisons after a failure: each row pairs a symptom with the comparison to run first.

| First symptom | First comparison |
| --- | --- |
| A module or likelihood cannot be imported | Check the activated Cocoa environment and the project's compiled interface. |
| Frozen inputs changed | Read the missing, extra and changed paths in the manifest error. Compare against the last intentional reference revision. |
| A result changes after a detour | Compare the returning fiducial with the fresh-model arm using identical mask, parameters and thread settings. |
| A prediction distance is unexpectedly large | Compare the ordered means with the same scale cuts and precision, then identify the affected probe or bins. |
| E5 reports invalid points | Inspect the installed theory providers and the per-point CAMB and emulator status in the run directory. |
| The final FoM rung changes appreciably | Inspect `fom_accuracy.tsv`, the measured stencil names and the saved numerical settings for the two rungs. |

## FAQ: How much RAM should I allow for a data-vector run? <a name="memory"></a>

From the activated `Cocoa/` folder, compare the numbers of MPI ranks that
would run **at the same time on one machine**. Run the estimator once,
outside MPI. It reads the test settings and dataset without building a
model or starting a test.

```bash
tool=external_modules/code/cosmolike_core/shared_test_units/estimate_memory.py
python "$tool" projects/lsst_y1 --ranks 1 2
python "$tool" projects/desy1xplanck --ranks 1 4 10 --memory-gib 450
```

The first command uses available RAM on the laptop or the memory assigned
by Slurm. The second lets you plan for another machine. Use the rank count
of the heavy step, which can differ from the Slurm task count. Add
`--run RUN_FOLDER` to read working YAMLs and available survey selections.
Use `--details` to list the estimates for individual settings.

The estimate adds the retained projection tables to the largest temporary
allocation group in each trial. MPI ranks have separate copies. OpenMP
threads share them. A lens bin can need a second integration interval for
magnification. The largest bin sets the size of the whole table. The two
columns show the effect of this split where the lens parameters allow it.

An overrun means that the modeled allocations alone exceed the budget if
all ranks peak together. Try fewer ranks. If one rank still exceeds the
budget, plan for a larger machine. A positive balance must cover CAMB,
Python, FFTs, additional probes, other stages and the operating system.
Use `--extra-gib-per-rank` to include an allowance for those costs per
process. Reserved arrays can also occupy less physical memory when a
Fourier calculation touches only a subset of their rows.

The estimator covers two-point survey accuracy ladders, including the
Fourier cap test, and projects with the native integration and w0wa
drivers. It reports unsupported test families explicitly.
