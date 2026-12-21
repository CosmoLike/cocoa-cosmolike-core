# Contents

1. [Running a frozen data-vector check](#run)
2. [How a project uses the shared checks](#project)
3. [Reading a prediction comparison](#comparison)
4. [Running a project's data-vector tests](#dv_tests)
   1. [Running the end-to-end tests](#dv_end_to_end)
   2. [Running only the pytest checks](#dv_pytest)
5. [The survey accuracy checks](#survey)
   1. [Test points and the selection rule](#survey_points)
   2. [Native integration accuracy](#survey_native)
   3. [The non-Limber checks](#survey_nonlimber)
   4. [Grid checks](#survey_grids)
   5. [The N-random-models check](#survey_nmodels)
   6. [The w0waCDM checks](#survey_w0wa)
6. [Testing a hybrid emulator](#emulator)
   1. [Running the hybrid-emulator comparison](#emulator_running)
7. [Checking a Fisher figure of merit](#fisher)
   1. [Running the FoM checks](#fisher_running)
8. [Running the fiducial checks](#fiducial)
   1. [Frozen regression and likelihood checks](#fid_frozen)
   2. [The sector-ladder cache check](#fid_cache)
   3. [The per-observable multiplier check](#fid_multiplier)
   4. [Setting sequences](#fid_sequences)
   5. [The photo-z convention checks](#fid_photoz)
   6. [Baryonic feedback checks](#fid_baryons)
   7. [Frozen emulator checks](#fid_emulator)
   8. [Scale-cut diagnostics](#fid_scale_cuts)
   9. [HMCode2020 and EuclidEmulator2](#fid_halofit_ee2)
   10. [The CFASTPT vs FASTPT comparison](#fid_fastpt)
   11. [The EE2 modification tests](#fid_ee2)
9. [Covariance tests](#covariance)
   1. [Running the covariance tests](#cov_running)
   2. [Holding the data-vector derivatives fixed](#cov_derivatives)
   3. [The three profiles and the halo refinements](#cov_profiles)
   4. [Checking the covariance before solving](#cov_prechecks)
   5. [Reading the FoM comparison](#cov_fom)
   6. [The goodness-of-fit comparison](#cov_gof)
   7. [Which errors can the component tests catch?](#cov_checks)
   8. [Reading a run and resuming it](#cov_records)
10. [The n(z) reconstruction study](#nz_reconstruction)
    1. [Four reconstructions of the same histogram](#nz_reconstructions)
    2. [Model-vector distances](#nz_distances)
    3. [Area accounting](#nz_areas)
    4. [The survey figure](#nz_figure)
    5. [Running the n(z) reconstruction study](#nz_reconstruction_running)
11. [Finding the implementation](#files)
12. [Checking the shared code itself](#core_tests)

### Common questions

13. [Appendices about the data-vector checks](#appendix)
    1. [FAQ: What do the terms of the data-vector guides mean?](#dv_terms)
    2. [FAQ: What does a frozen reference contain?](#snapshot)
    3. [FAQ: What are the stored references and receipts?](#reference_store)
    4. [FAQ: How can a new project use these checks?](#new_project)
    5. [FAQ: Where should users look when a check fails?](#debug)
    6. [FAQ: What does each file of a data-vector folder do?](#dv_files)
14. [Appendices about the data-vector runs](#appendix_runs)
    1. [FAQ: What does the end-to-end run do?](#run_stages)
    2. [FAQ: How do I run the data-vector tests on a cluster?](#dv_cluster)
    3. [FAQ: How much RAM should I allow for a data-vector run?](#memory)
    4. [FAQ: How do I move a run to a laptop?](#dv_laptop)
    5. [FAQ: How do I resume a run or repeat a step?](#dv_resume)
15. [Appendices about the test points and their cost](#appendix_points)
    1. [FAQ: How do the priors shape the focused points?](#focused_covariance)
    2. [FAQ: Why do galaxy nodes cost more than shear nodes?](#node_cost)
16. [Appendices about the covariance tests](#appendix_covariance)
    1. [FAQ: How do I run the covariance tests on a cluster?](#cov_cluster)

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

The shared test code reads `OMP_NUM_THREADS` when Python imports it;
four is the default. A project's test adapter
(`tests/cocoa_test_utils.py`) or a race check requires at least two
threads, so that different threads can actually reach the native code.
Set it before starting Python. Standalone plotting utilities can also be
imported and used in a serial process.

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
galaxy shapes align with the large-scale tidal field are NLA (nonlinear
alignment) and TATT (tidal alignment and tidal torquing).

**Table 1.** Where a project binds the shared checks: each row names one LSST Y1 test file and what to look for in it.

| Open in the LSST Y1 project | What to look for |
| --- | --- |
| `tests/cocoa_test_utils.py` | The survey's inputs and the shared test code bound to them. |
| `tests/data_vector/test_examples.py` | Each named class selects a survey probe and exposes checks for its supported alignment models. |
| `tests/data_vector/test_cache_consistency.py` | The perturbations and settings sequences offered by this project. |
| `tests/data_vector/test_fastpt.py` | The two implementations of FAST-PT, the algorithm that evaluates perturbation-theory mode-coupling integrals with FFTs: the C port CFASTPT and the Python package FAST-PT. |
| `tests/data_vector/test_matter_power.py` | Matter-power comparisons: nonlinear power, EuclidEmulator2 and baryonic feedback. |
| `tests/data_vector/test_emul2.py` | The hybrid emulator checks and the saved points they read. |

Shared functions called factories build test classes from the project
description. Assigning a class to its public `Test…` name in a project
test file makes its methods discoverable by pytest. The worker receives
that project's adapter by file path, so two surveys can both call their
adapter `cocoa_test_utils.py`.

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
state transitions. [Project configuration and worker checks](harness.py)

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

**Why 0.2.** The limit follows the model-validation rules of the DES Y3
methods paper (Krause et al. 2021,
[arXiv:2105.13548](https://arxiv.org/abs/2105.13548), section "Model
Validation").

There, a change of the model that moves the data vector by
$`\Delta\chi^2 < 0.2`$, without refitting, is insignificant. A change
with $`\Delta\chi^2 < 1`$ is not negligible, but importance sampling of
the baseline chain can still correct its effect on the parameter
posteriors.

The tests relax that rule in two ways:

1. The MCMC settings keep $`\Delta\chi^2 < 0.2`$ at the fiducial point
   and inside the 95% region of a Fisher forecast, where the chain
   concentrates its samples.
2. The postprocessing settings, applied when a finished chain is
   importance-sampled, bring the points of the broad prior back below
   0.2.

Importance sampling only reweights the points that the chain already
holds, so it cannot correct a large shift of the posterior. The chain
rarely visits the far regions where the MCMC settings fail, so such a
shift is not expected. A user who is unsure can run the whole chain at
the postprocessing settings, at a much higher cost.

The limit is much harder to keep across the broad prior than near the
fiducial:

- A broad point can reach parameter values where the signal is larger,
  while the covariance stays at its fiducial value. A numerical error
  that is a fixed fraction of the signal then gives a $`\Delta\chi^2`$
  that grows with the square of the signal.
- At those values more of the signal comes from small scales and high
  multipoles, where the integration grids and the multipole range chosen
  near the fiducial are least accurate.
- Extreme parameters can make the calculation itself harder. An
  intrinsic-alignment amplitude that grows steeply with redshift, for
  example, can make the alignment terms much larger than the lensing
  signal in the highest-redshift source bins.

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

Choose the MCMC baseline (the default settings of MCMC, evaluate,
Nautilus, minimization and profile runs) using **25 focused and 25
broad-prior joint cosmology and nuisance draws** for each configuration.
Save seeds and coordinates, reuse the same points across candidates, and
keep known failures as separate checks.

Compare each candidate with a stable higher-accuracy prediction at
exactly the same parameters. Use posterior draws when available, or draw
from the bounded Fisher approximation and retain the entire row. A
nuisance parameter can amplify a small numerical error even when the
cosmology lies near the center of a two-dimensional contour.

The selection script tests candidates in a fixed order written in it,
with inexpensive probe-specific controls before a global increase.

**Base rule.** The base is the first candidate in that order with
$`\Delta\chi^2<0.2`$ at every focused point.

**Affordable upgrade.** The script then selects the last stricter
passing candidate whose median $`\Delta\chi^2`$ gain over the base is at
least 0.1, over the focused or over the broad points, and whose added
cost stays, in CosmoLike time and in CAMB time separately, under 10% of
the base or under 0.01 s per evaluation.

**Timing.** The script's record commits each candidate's CosmoLike and
CAMB times with a hash of its settings: one warm-up, then the mean over
ten changing points, with one BLAS thread. Shared timing drivers use
five OpenMP threads, or every usable core of a machine with fewer than
five, and stop with that instruction when `OMP_NUM_THREADS` differs. A
project-specific timing script states its own thread count in its guide.

Re-timing is a separate explicit step outside the reproduction order;
timings taken during a run are reported and never select. Apply any YAML
change explicitly.

Also measure the error at broad-prior extremes. The script reports every
miss with its coordinates and chooses the postprocessing setting: among
the candidates at least as strict as the MCMC baseline, the first with
$`\Delta\chi^2<0.2`$ at every broad point or, when none passes, the one
whose largest per-configuration median $`\Delta\chi^2`$ is smallest,
with a warning listing the failing points.

Broad-prior misses alone never force a slower MCMC baseline; the user
decides whether to request more precision or to correct those points in
postprocessing. Repeated-call and thread-count checks address
determinism separately.

In the fiducial accuracy checks, A0 varies one numerical setting at the
stored fiducial. The all-settings checks use the same probe, nuisance
point and masked precision with the project's pushed settings. The
worker checks the captured vector against its own likelihood score, then
reports the finite squared distance between predictions. [Fiducial
numerical checks](../README.md#dv_accuracy)

In the nonlinear matter-power comparison, both gravity-only HMCode2020
and HMCode2020 with feedback at $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$
are measured against one EuclidEmulator2 (EE2) reference at each
cosmology. The distances quantify the impact of changing the physical
prescription. [Nonlinear power comparison](../README.md#dv_halofit_ee2)

For the LSST Y1 CFASTPT versus Python FAST-PT comparison, `--high=0`
selects the stored numerical settings and `--high=1` selects the comparison's
higher settings. `--mask=frozen` uses the stored scale cuts. The allowed mask
names come from the project. LSST Y1 also offers `--mask=ones`. These switches
apply to the comparison checks that read them.

# Running a project's data-vector tests <a name="dv_tests"></a>

Each project keeps a data-vector guide, `tests/data_vector/README.md`,
with its survey facts, settings and results. The Cosmolike Core README,
[The shared data-vector checks](../README.md#dv_checks), says what each
shared check tests; this README explains the method of the accuracy
checks and the run of the tests.

The commands that differ across projects only by the project name are
written once in this README, with the project folder in the key
`COCOA_PROJECT`. A project guide names the section and the value of the
key, and writes out the commands that differ.

The tests of a guide fall into four categories:

1. **Numerical accuracy**: numerical settings accurate enough for
   computing the data vector, selected at the points of
   [Test points and the selection rule](#survey_points).
2. **Emulators**: the EMUL2 pipeline against CAMB
   ([Testing a hybrid emulator](#emulator)). The pipeline is hybrid
   because it emulates only the CAMB output while CosmoLike still
   computes the projections.
3. **General checks**, which must never fail, otherwise any production
   result is compromised: the likelihood reads its inputs correctly; a
   change of a parameter or a setting updates the prediction; CFASTPT
   agrees with the original Python FAST-PT code; and the prediction at a
   point stays the same after other cosmologies, which a race condition
   or leftover cache state would break
   ([Running the fiducial checks](#fiducial)).
4. **Sensitivity to physics choices**: how the likelihood changes
   between HMCode2020 and EuclidEmulator2 for the nonlinear matter power
   spectrum ([HMCode2020 and EuclidEmulator2](#fid_halofit_ee2)). These
   comparisons report the differences; they do not require agreement
   within the numerical tolerance.

`COCOA_PROJECT` is the project's folder under `projects/`; no script
reads it. The commands below write the project path as
`projects/${COCOA_PROJECT:?}/...`, so bash stops with
`COCOA_PROJECT: parameter null or not set` when the export was skipped.

Some projects take the OpenMP thread count of their tests from
`COCOA_TEST_OMP_THREADS` and write it into `OMP_NUM_THREADS` before
CosmoLike loads, so an `OMP_NUM_THREADS` exported alone is replaced by
the project's default count. Each thread step of the data-vector checks
below therefore sets both to the same value; a project that does not
read `COCOA_TEST_OMP_THREADS` ignores it.

The **joint probe** of a project is its combined data vector: 3×2pt
(cosmic shear, galaxy–galaxy lensing and galaxy clustering), 6×2pt where
the project adds CMB lensing, or 6×2pt+N where it adds galaxy clusters
and their number counts (N). This README writes "the joint probe" where
a project can use any of them; the project guide names its own.

The emulator and FoM sections also set `COCOA_PROBE`, the joint probe as
the `--probe` option spells it: `3x2pt` unless the project guide gives
another name. No script reads it either.

Every script of these tests writes below the project's `chains/` folder,
`projects/<project>/chains/`, which Git does not track. This README
starts output paths in prose at `chains/`; commands keep the full path,
because they run from `Cocoa/`.

The tests do not read the example yamls at the project root, which users
often change. They read baseline copies of those examples in the
project's `tests/baseline_yamls/`. The pytest option `--yamls FOLDER`
loads the examples from another folder with the same layout, for example
`--yamls projects/<project>` for the user's own files.

## Running the end-to-end tests <a name="dv_end_to_end"></a>

One script, `tests/data_vector/run_end_to_end.sh`, runs every check of
a project's data-vector guide in a fixed order and writes all its
results into one run folder. Each check also has its own "Running"
section below, for a user who repeats one part by hand.
[FAQ: What does the end-to-end run do?](#run_stages) describes the
stages of the run.

Assume Cocoa and the project interface have been compiled, the Cocoa
Conda environment is active and the working directory is `cocoa/Cocoa`.

**Step :one:**: Activate Cocoa's project and library paths.

```bash
source start_cocoa.sh
```

**Step :two:**: Choose the project, the MPI ranks, the OpenMP threads of
each rank and one BLAS thread. The example uses eight cores.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

`OMP_NUM_THREADS` is the number of threads of each MPI rank; the run
uses the ranks times `OMP_NUM_THREADS` cores. The race-condition checks
need at least two threads. The steps that measure times need five
OpenMP threads, or every core of a machine with fewer; their sections
say so. The driver reads `COCOA_RANKS` when it is set; otherwise it uses
`SLURM_NTASKS` in a Slurm allocation and two ranks outside Slurm.

**Step :three:**: Check the scripts and saved inputs before a long run.

```bash
source projects/${COCOA_PROJECT:?}/tests/data_vector/check_end_to_end.sh
```

The check parses every run script, starts every Python script of the
run, runs the steps that have a mode without a model and redraws the
plots from the committed records. It prints the number of failed checks.

**Step :four:**: Run every check.

```bash
source projects/${COCOA_PROJECT:?}/tests/data_vector/run_end_to_end.sh
```

- `--resume DIR`: continue the run folder `DIR`, running only its
  unfinished steps.
- `--with-fisher`: compute the Fisher summaries (stage 1) and the FoM
  screens (stage 8) again.
- `--recompute-references`: compute the stored reference vectors again
  ([FAQ: What are the stored references and receipts?](#reference_store)).
- `LAST_STAGE=N`, an environment variable: skip every stage numbered
  above `N`.

The run writes only into its run folder,
`chains/data_vector_tests/<run>/`. On a cluster `<run>` is the Slurm job
number; on a laptop it is the start time, `MMDD-HHMM`. Table 3 lists the
files of every run folder; the sections of the checks describe the
others. The scripts read the yaml copies and records of the run folder,
never those of the repository, so `git status` stays clean after the
run. Never start two runs of the same project at the same time.

**Table 3.** The bookkeeping files of a run folder: each row names one
file or folder and what it holds.

| File or folder | What it holds |
| --- | --- |
| `summary.txt` | The commits of each start, then one line per step: stage, name, status and seconds. |
| `progress.txt` | A line `<step> 0` when a step starts and `<step> 1` when it completes; the last line of a step is its state. |
| `logs/<step>.log` | The complete output of each step. |
| `yamls/` | The working copies of the baseline yamls. |
| `tests/` | The run's copy of the committed records. |
| `recommended_settings.tsv` | The settings in which the working copies end up differing from the baseline copies. |

A failed test is recorded in `summary.txt` and the run goes on. A failed
setup step, one whose output later steps read (such as the run's yaml
copies), stops the run.

The run changes no yaml of the repository: to adopt the selected
settings, copy them from `recommended_settings.tsv` into your own yamls,
or ask an AI assistant to do the transfer. The appendix sections [FAQ:
How do I run the data-vector tests on a cluster?](#dv_cluster) and [FAQ:
How do I resume a run or repeat a step?](#dv_resume) cover long runs.

## Running only the pytest checks <a name="dv_pytest"></a>

pytest collects the `test_*.py` files of the project's
`tests/data_vector/` folder, the long N-random-models check and the EMUL2
against CAMB comparison included. The scans that select settings are
scripts, not pytest tests, so this command selects no setting.

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. The race-condition checks need at least two threads.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run every pytest check of the project's data-vector
folder.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector
```

`-s` shows the diagnostics a check prints and `-v` prints the name and
status of each test. The broad native integration scan runs only with
`COCOA_TEST_NATIVE_SCAN=1`
([Running the native integration check](#survey_native_running)).

# The survey accuracy checks <a name="survey"></a>

The survey accuracy checks choose the numerical settings of a project's
likelihood. Each check compares predictions at candidate settings with a
much more accurate reference, at many points of parameter space, and
scores each difference with the prediction distance $`\Delta\chi^2`$ of
[Reading a prediction comparison](#comparison). The project's
data-vector guide gives the candidates, the selected settings and the
measured distances; this section explains the method once.

In ΛCDM the checks build on one another:

1. [Native integration accuracy](#survey_native) tests the radial
   integrals along the line of sight.
2. [The non-Limber checks](#survey_nonlimber) test the projection of
   galaxy clustering and galaxy–galaxy lensing at low multipoles.
3. [Grid checks](#survey_grids) refine one lookup table at a time.
4. [The N-random-models check](#survey_nmodels) raises several settings
   together, the global `accuracyboost` included.

[The w0waCDM checks](#survey_w0wa) repeat the first and the last with
$`w_0`$ and $`w_a`$ free. The word "native" refers to the CosmoLike C
library, as opposed to CAMB and the Python wrappers. The finest settings
of these checks allocate large tables in every MPI rank: check the
memory before a long run
([FAQ: How much RAM should I allow for a data-vector run?](#memory)).

## Test points and the selection rule <a name="survey_points"></a>

The checks evaluate predictions in three regions of parameter space.

- **Fiducial point**: the one parameter point of each example stored in
  the test snapshot (`tests/frozen/`), with which the synthetic data
  vector was made. The shear calibrations and photo-z shifts sit at the
  centers of their Gaussian priors. The single-point tests run there.
  No setting is chosen at the fiducial alone.
- **Focused points**: draws from a joint Fisher forecast, 13 inside the
  joint 68% region and 12 between the 68% and 95% regions. Joint means
  in all the sampled parameters together. A figure marginalizes the
  regions to its two plotted parameters, so a focused point can lie
  outside the two-dimensional 95% contour of a panel. The focused points
  select the MCMC settings.
- **Broad points**: draws that cover the priors of the parameters with
  uniform priors. The broad points select the postprocessing settings
  (post for short).

Some checks add **held draws**: broad draws that keep $`\Omega_m`$,
$`A_s`$ and the linear galaxy biases at their fiducial values and vary
the other parameters. With the clustering amplitude $`A_s b_1^2`$ at its
fiducial value, the held draws show what the other parameters do to the
accuracy. Here $`A_s`$ is the amplitude of the primordial power spectrum
and $`b_1`$ the linear galaxy bias of a lens bin.

In most projects, broad and held draws take the parameters with Gaussian
priors (the shear calibrations and the photo-z shifts) from those
priors; the project guide says when its draws hold them at their
fiducial values instead. Focused draws keep their correlations with the
other parameters.

A focused draw is kept only when it respects the analysis priors and the
emulator priors, the range in which the emulators were trained. Every
focused and broad point also passes the cuts of the project's examples:

- the baryon-density cap;
- a window in $`\sigma_8`$, where the project sets one;
- a bound on the clustering amplitude of each lens bin relative to its
  fiducial value.

The project guide states the bounds. [FAQ: How do the priors shape the
focused points?](#focused_covariance) explains how the Fisher region is
cut to the priors.

The points are drawn once, from fixed seeds that the tests save. Every
candidate is evaluated at the same points, so a difference between two
candidates comes from the setting alone.

**The selection rule.** A scan walks its candidates in a fixed order
written in its script. The order follows the expected cost, from cheap
to expensive; it is not a measured ranking. The scan then selects with
the rule of [Reading a prediction comparison](#comparison):

- the MCMC setting is the first candidate with $`\Delta\chi^2 < 0.2`$ at
  every focused point;
- the post setting is the first candidate, among those at least as
  strict as the MCMC setting key by key, with $`\Delta\chi^2 < 0.2`$ at
  every broad point of every likelihood, and at every held point when
  the check uses them.

When scoring every broad point is too expensive, a check decides the
post setting at the broad point with the largest MCMC $`\Delta\chi^2`$.
It assumes that a setting that fixes this point also fixes the milder
ones.

CosmoLike's global `accuracyboost` refines many grids and tables at
once, so raising it is expensive. The checks therefore test narrower
settings one family at a time, to keep `accuracyboost` low in the MCMC
and the post settings. A reference counts as converged only when a
finer reference stays far below $`\Delta\chi^2 = 0.2`$ from it; each
check reports that distance.

## Native integration accuracy <a name="survey_native"></a>

Every angular power spectrum $`C_\ell`$ is an integral along the line of
sight. CosmoLike computes it as a weighted sum at a finite number of
fixed Gauss–Legendre nodes in comoving distance. This check tests only
these integrals; the other settings stay at the MCMC values of the
baseline copies.

The key `integration_accuracy` sets the global integration level
$`L`$. Raising the level increases the number of nodes of every radial
integral, following a fixed ladder for each observable (the Cosmolike
Core README, [Accuracy checks](../README.md#dv_accuracy), lists the
ladders). On top of the level, one key per observable multiplies its
node count:

- `integration_accuracy_ss`: cosmic shear (ss, source–source);
- `integration_accuracy_gs`: galaxy–galaxy lensing (gs, lens
  galaxies–source);
- `integration_accuracy_gg`: galaxy clustering (gg).

A project with CMB lensing adds `integration_accuracy_gk`,
`integration_accuracy_ks` and `integration_accuracy_kk`; a project with
galaxy clusters adds `integration_accuracy_cg`,
`integration_accuracy_cc`, `integration_accuracy_cs` and
`integration_accuracy_n`. The Cosmolike Core README, [FAQ: Which
accuracy settings are available?](../README.md#accuracy_settings),
describes these multipliers.

An observable $`X`$ (ss, gs or gg) then integrates with

```math
N_X = \left\lceil N_L(X)\, f_X \right\rceil
```

nodes, where $`N_L(X)`$ is the ladder value of $`X`$ at level $`L`$,
$`f_X`$ the value of `integration_accuracy_X`, and $`\lceil\cdot\rceil`$
rounds up to an integer. For example, `integration_accuracy: 2` with
`integration_accuracy_gs: 4` gives galaxy–galaxy lensing
$`N_2(\mathrm{gs}) \times 4`$ nodes.

**The scan.** The scan orders its candidates by their number of
integration nodes. A galaxy node costs more than a shear node ([FAQ: Why
do galaxy nodes cost more than shear nodes?](#node_cost)), so the order
counts galaxy nodes first.

For each model and setting that needs a new calculation, one rank times
the first ten broad points in order after a warm-up. For the other
points each rank runs CAMB once per model and point, and CosmoLike
evaluates the different quadratures with that same power spectrum.
Changing the global level also recalculates the mean redshift of each
lens bin.

The scan stops at the first candidate that passes at the focused points,
so the post setting has no focused-point value. The broad-point scan
requires the reference to agree with the finer reference at every point.
[The N-random-models check](#survey_nmodels) then tests the selected
settings together with the other numerical settings.

> [!Warning]
> The reference and finer-reference integration settings need far more
> memory than the MCMC settings; the Cosmolike Core README, [Accuracy
> checks](../README.md#dv_accuracy), computes the size of the largest
> table.
>
> On a cluster node, run the steps that compute these references with
> fewer MPI ranks and more OpenMP threads per rank, and request the
> node's whole memory. A job that Slurm stops with `OUT_OF_MEMORY` needs
> fewer ranks per node and a longer time limit. On a laptop, run these
> steps with one or two ranks.

### Running the native integration check <a name="survey_native_running"></a>

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`. Steps :three: and :four: measure times,
so they use five OpenMP threads, or every core of a machine with fewer;
the cost search of Step :three: refuses another count. Steps :two: and
:five: accept any count.

**Step :one:**: Choose the project, the OpenMP threads and one BLAS
thread.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the MCMC settings at the focused points of each
probe and alignment model.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step :three:**: Compare the cost and accuracy of the MCMC and post
settings on the focused and broad points.

```bash
COCOA_NATIVE_COST_SEARCH=1 python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py -k test_native_cost_search
```

The search scores the candidates of each probe at its focused points
and at the broad points, against the reference of the native
integration check. The reports `cost_shear.txt` and `cost_3x2pt.txt`
record the native likelihood costs, in `chains/native_integration/`.

**Step :four:**: Measure the broad-point errors and native costs of
every candidate.

```bash
COCOA_TEST_NATIVE_SCAN=1 python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py -k native_integration
```

The check writes one table per likelihood, the selection table
`native_integration_selection.txt` and the figure
`native_integration_candidates.png` to `chains/native_integration/`.

**Step :five:**: (optional) Redraw the figure of Step :four: from a saved
selection table, without evaluating a model. The command writes
`native_integration_candidates.png` into the folder it reads. An
end-to-end run writes the table to
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures` (replace the
folder in the command below).

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py \
  --redraw-native projects/${COCOA_PROJECT:?}/chains/native_integration
```

## The non-Limber checks <a name="survey_nonlimber"></a>

CosmoLike projects the three-dimensional power spectrum onto the
angular power spectra $`C_\ell^{ij}`$ of two tomographic bins $`i`$
and $`j`$. Each bin enters through its radial kernel $`W^i(\chi)`$, a
function of the comoving distance $`\chi`$: the lens galaxy density of
a lens bin, or the lensing efficiency of a source bin. In clustering,
redshift-space distortions and magnification add kernels that are
projected the same way.

The exact projection of a spectrum that separates as
$`P(k,z)=D^2(z)\,P_{\rm lin}(k)`$, with $`D`$ the growth factor,
integrates over every wavenumber with spherical Bessel functions
$`j_\ell`$:

```math
C_\ell^{ij,\,\rm exact}\big[P_{\rm lin}\big] = \frac{2}{\pi}\int dk\,k^2\,P_{\rm lin}(k)\,
\Delta_\ell^i(k)\,\Delta_\ell^j(k),
\qquad
\Delta_\ell^i(k) = \int d\chi\,W^i(\chi)\,D(\chi)\,j_\ell(k\chi).
```

Here $`\ell`$ is the multipole, $`P_{\rm lin}(k)`$ the linear matter
power spectrum at $`z = 0`$, $`D(\chi)`$ the growth factor at the
redshift of distance $`\chi`$ (normalized to $`D = 1`$ at $`z = 0`$), and
$`\Delta_\ell^i(k)`$ the projection of bin $`i`$ at wavenumber $`k`$.
The $`k`$ integral runs over all wavenumbers and the $`\chi`$ integral
over the distances where $`W^i`$ is nonzero.

The Limber approximation keeps only the wavenumber
$`k=(\ell+1/2)/\chi`$ at each distance:

```math
C_\ell^{ij,\,\rm Limber}\big[P\big] = \int d\chi\,\frac{W^i(\chi)\,W^j(\chi)}{\chi^2}\,
P\!\left(\frac{\ell+1/2}{\chi},\,z(\chi)\right).
```

It replaces the double integral over $`k`$ and $`\chi`$ with one
integral over $`\chi`$, and it is accurate at high multipoles and for
broad kernels. At low multipoles CosmoLike can instead use a non-Limber
calculation, the FKEM method of Fang, Krause, Eifler and MacCrann
([arXiv:1911.11947](https://arxiv.org/abs/1911.11947)).

The exact projection needs a separable spectrum, and only the linear
part of the full spectrum $`P`$ is separable; FKEM projects that part
exactly and adds the rest in Limber:

```math
C_\ell^{ij,\,\rm FKEM} = C_\ell^{ij,\,\rm exact}\big[P_{\rm lin}\big]
+ C_\ell^{ij,\,\rm Limber}\big[P\big] - C_\ell^{ij,\,\rm Limber}\big[D^2 P_{\rm lin}\big].
```

At high multipoles the exact projection of the linear part tends to its
Limber projection, the first and last terms cancel, and FKEM tends to
Limber. Two criteria decide where each spectrum switches from FKEM to
Limber: `lmax_nonlimber` and the early exits
([The non-Limber to Limber transition](#survey_transition)).

Five tests check whether the non-Limber calculation is needed, where it
switches to Limber, and the calculation itself:

1. [Limber at every multipole](#survey_limber): the change of the fit
   when Limber replaces the non-Limber calculation at every multipole.
2. [The non-Limber to Limber transition](#survey_transition): chooses
   `lmax_nonlimber` and the early exits for MCMC and for
   postprocessing.
3. [Low-rank clustering](#survey_lowrank): compares FKEM with the
   low-rank SVD engine in clustering.
4. [The radial endpoint](#survey_endpoint): checks that the end of the
   non-Limber radial grid changes only its range.
5. [Radial grid density](#survey_density): chooses the density of the
   non-Limber radial grid for MCMC and for postprocessing.

Each check keeps the settings it does not vary at their MCMC values: the
integration keys, the CAMB settings, `kmax_boltzmann`, `lmax`,
`accuracyboost` and the other non-Limber keys. The quadratic-bias study
and the endpoint test set their own non-Limber settings: Tables 4 to 6
give those of the study and Tables 7 and 8 those of the endpoint test.

The Cosmolike Core README, [Non-Limber
checks](../README.md#dv_nonlimber), explains the fiducial pytest checks
of the same keys.

### Limber at every multipole <a name="survey_limber"></a>

This check decides whether MCMC and postprocessing need the non-Limber
calculation. It tests the two observables with a Limber switch:
galaxy–galaxy lensing (`adopt_limber_gs`) and galaxy clustering
(`adopt_limber_gg`). Cosmic shear always uses Limber.

The check uses the 3×2pt likelihood at the focused, broad and held
points of [the N-random-models check](#survey_nmodels). At each point
the reference is the MCMC prediction with the non-Limber calculation for
both observables.

The check then sets one switch to `1`: that observable uses Limber at
every multipole, the other settings stay at their MCMC values, and the
change of the prediction is scored as $`\Delta\chi^2`$.

CosmoLike runs CAMB once per point, and the Limber evaluations reuse
that cosmology. Each Limber prediction must differ from the reference,
and restoring both switches must give the reference back bit for bit.

**Decision rule.** The non-Limber calculation is on by default; the check
turns it off for an observable only when Limber passes at every point. A
single failing point keeps it on:

- MCMC needs the non-Limber calculation for an observable when
  $`\Delta\chi^2 \geq 0.2`$ at any focused point.
- Postprocessing needs it when $`\Delta\chi^2 \geq 0.2`$ at any broad or
  held point. It also needs it when MCMC needs it, because the post
  setting is at least as strict as the MCMC setting.

Galaxy clustering, with its narrow lens kernels, is expected to need the
non-Limber calculation. For galaxy–galaxy lensing the answer can change
across the prior; the broad and held points find such a case when the
focused points pass.

#### Running the Limber check <a name="survey_limber_running"></a>

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. This check measures no times, so the thread count does not
change its result.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Score the focused points. They give the MCMC decision.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_limber_scan.py --bank focused
```

**Step :three:**: Score the broad and held points. They give the post
decision. The run reads the MCMC decision from the focused record in
the same folder.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_limber_scan.py --bank broad
```

The records go to `chains/nonlimber_limber_scan/`. Each lists the
$`\Delta\chi^2`$ of each point and ends with the lines
`# selected MCMC setting:` and `# selected postprocessing setting:`,
which give each switch: `0` keeps the non-Limber calculation, `1` uses
Limber at every multipole. The option `--dry-run` scores the first
focused point and writes nothing.

### The non-Limber to Limber transition <a name="survey_transition"></a>

Each angular spectrum switches from FKEM to Limber at some multipole,
and two criteria decide where:

- **`lmax_nonlimber`**, written $`\ell_{\max,\rm NL}`$ in equations: the
  largest multipole at which the non-Limber calculation is ever used.
  Every multipole above it uses Limber.
- **The early exits**, `nonlimber_tolerance_gg` (clustering) and
  `nonlimber_tolerance_gs` (galaxy–galaxy lensing): below
  $`\ell_{\max,\rm NL}`$, the code computes the multipoles in blocks of
  16 and compares each block with Limber. Once a lens bin, or a
  lens–source pair, agrees with Limber within the tolerance, its
  remaining blocks use Limber. A tolerance of 0 turns the early exit
  off.

Raising `lmax_nonlimber` and lowering the tolerances increase accuracy
and runtime. Two details of the early exits matter:

- A parameter change can move the switch by one block, which puts a
  small step into the prediction; [Checking a Fisher figure of
  merit](#fisher) tests what that step does to a derivative.
- When `accuracyboost` is above one, the code divides each nonzero
  tolerance by $`1+2(\texttt{accuracyboost}-1)`$.

Fourier data vectors always compute their full multipole range.

Two checks measure the two criteria at the focused, broad and held
points of the N-random-models check, with the joint probe:

- **The settings scan** (`nonlimber_settings_scan.py`) chooses them. It
  scores each combination of `lmax_nonlimber` and tolerances against a
  reference with a high `lmax_nonlimber` and both early exits off, and
  scores a second high value against the reference to check its
  convergence.
- **The joint refinement** (`nonlimber_joint_refinement.py`) attributes
  the error of the MCMC setting. Its reference raises the integration
  level and `lmax_nonlimber` with both early exits off. Its rows refine
  the integration level and `lmax_nonlimber` one at a time, so each row
  gives one share of the error. It adds boundary points near the prior
  edge in $`\Omega_m`$, where the non-Limber projection is hardest; each
  project declares them in `tests/data_vector/nonlimber_joint_refinement.py`.

The settings scan walks its candidates in a fixed order: first by the
number of early exits turned off (fewest first), then by
`lmax_nonlimber` (lowest first), then by the tolerances (largest first).
"At least as strict" means `lmax_nonlimber` no lower and tolerances no
larger.

A change of the integration level changes every block of the data
vector, cosmic shear included, so the level-only rows of the joint
refinement also contain the cosmic-shear part of the native integration
error.

### Low-rank clustering <a name="survey_lowrank"></a>

The two clustering engines differ in which part of the galaxy power
spectrum $`P_g(k,z)`$ they project exactly. FKEM projects only its
linear part, $`b_1^2 D^2(z)\,P_{\rm lin}(k)`$ with linear bias $`b_1`$,
exactly; everything else, nonlinear growth included, enters only
through the Limber terms.

The low-rank engine instead factorizes the full spectrum of each lens
bin with a singular-value decomposition (SVD) truncated at rank $`R`$,

```math
\sqrt{P_g(k,z)} \approx \sum_{r=1}^{R} u_r(k)\,v_r(z),
```

where $`r`$ counts the $`R`$ terms and the functions $`u_r(k)`$ of
wavenumber and $`v_r(z)`$ of redshift come from the decomposition of
the tabulated spectrum. The engine projects each separable term
exactly, so no term needs the Limber hand-off below its maximum
multipole. With linear bias only, the two engines differ by FKEM's
Limber treatment of the nonlinear matter power.

A second-order bias $`b_2`$ adds terms such as
$`b_1 b_2 P_{\delta,\delta^2}(k,z)`$, where $`P_{\delta,\delta^2}`$ is
the one-loop cross spectrum of the matter density contrast $`\delta`$
and its square $`\delta^2`$. These terms grow as $`D^4`$ and do not
separate: FKEM computes them only in Limber, the low-rank engine with
the exact projection, up to its rank truncation.

**At the fiducial.** The engine switch computes the NLA fiducial of
3×2pt or of the joint probe twice: with FKEM, up to `lmax_nonlimber`,
and with the low-rank engine, up to its own limit
`nonlimber_lowrank_lmax`. The project guide gives both values; when they
are equal, the distance measures the engines alone.

The distance between the two engines must stay below 0.2, only the
clustering entries may differ, and switching back to FKEM must recover
the FKEM vector bit for bit. The distance must also agree within 10%
with the value the project stores, so a code change in either engine
shows up far below 0.2.

**The quadratic-bias study.** The study tests whether the $`b_2`$ terms,
which FKEM computes only in Limber, change the fit. It frees $`b_2`$
independently in every lens bin, keeps the linear-bias priors and
amplitude cuts, and compares FKEM with two SVD ranks at the MCMC
integration level of the working example.

Both early exits are off, so the distance measures the engines and not
where the early exits switch. Only clustering changes, and the distance
uses the full survey precision.

The study has its own broad and focused points in all sampled ΛCDM
cosmology and nuisance parameters, the $`b_2`$ included. Its focused
points come from its own Fisher matrix, around a fiducial with nonzero
quadratic bias in every lens bin: the fiducial $`b_2`$ of each bin
follows from its linear bias $`b_1`$ through the fit of
[Lazeyras et al. 2016](https://arxiv.org/abs/1511.01096) (Eq. 5.2):

```math
b_2 = 0.412 - 2.143\,b_1 + 0.929\,b_1^2 + 0.008\,b_1^3 .
```

The study passes when $`\Delta\chi^2<0.2`$ at every focused point; the
broad points are reported. It repeats the comparison at the other
`lmax_nonlimber` values of the non-Limber checks, and scores each engine
at each value against the same engine at its main value. Agreement
between the engines measures their consistency, not their absolute
accuracy.

**The settings of the study.** Each stage of the study sets some
settings of its own (Tables 4 to 6); every other setting is that of the
run's working copy of the joint probe's example (`yamls/`, Table 3). A
cell that names a value by its role stands for a value the project sets,
and the project guide gives each one under the same name:

- **study cap**: the `lmax_nonlimber` at which the study computes its
  Fisher matrix and first compares the engines;
- **example's cap** and **example's value**: the MCMC `lmax_nonlimber`
  and `nonlimber_accuracyboost` of the project's example of the joint
  probe;
- **reference cap** and **stability cap** of the settings scan
  ([The non-Limber to Limber transition](#survey_transition)): the high
  `lmax_nonlimber` of the scan's reference, and the second high value
  that the scan scores against the reference to check its convergence.

<!-- results: bias_study_fisher -->
**Table 4.** The Fisher stage of the quadratic-bias study, which
computes the derivative steps and the Fisher matrix of the point draw:
one column per setting. The project's CAMB settings, when it sets any,
replace those of the example.

| Engine | `lmax_nonlimber` | `nonlimber_lowrank_lmax` | `nonlimber_tolerance_gg` | `nonlimber_tolerance_gs` | `accuracyboost` | `integration_accuracy` | CAMB settings |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FKEM | study cap | study cap | `0` | `0` | `2` | project's value | project's values, if any |

<!-- results: bias_study_comparison -->
**Table 5.** The comparison stage of the quadratic-bias study: one row
per value of `lmax_nonlimber`, one column per clustering engine, and a
✓ for each run. Each run sets `nonlimber_lowrank_lmax` to the
`lmax_nonlimber` of its row and turns both early exits off. A value
equal to an earlier row runs once.

| `lmax_nonlimber` | FKEM | SVD rank 5 | SVD rank 16 |
| --- | :---: | :---: | :---: |
| study cap | ✓ | ✓ | ✓ |
| example's cap | ✓ | ✓ | ✓ |
| stability cap of the settings scan | ✓ | ✓ | ✓ |
| reference cap of the settings scan | ✓ | ✓ | ✓ |

<!-- results: bias_study_radial -->
**Table 6.** The radial stage of the quadratic-bias study: one row per
value of `nonlimber_accuracyboost`, one column per clustering engine,
and a ✓ for each run. Each run takes its other non-Limber settings from
the study-cap row of Table 5. It evaluates the broad point and the
focused point with the largest distance between FKEM and this table's
SVD engine in the comparison.

| `nonlimber_accuracyboost` | FKEM | SVD rank 16 |
| --- | :---: | :---: |
| example's value | ✓ | ✓ |
| 2 × example's value | ✓ | ✓ |

### The radial endpoint <a name="survey_endpoint"></a>

Both non-Limber engines integrate over comoving distance on a grid that
ends at a maximum redshift, `nonlimber_zmax`. The library default,
restored by a reset of the native state, is 4.0; a project's likelihood
yaml can set another value. The endpoint test checks that the endpoint
behaves as a setting of its own:

- it changes the prediction;
- the accuracy settings leave it unchanged;
- a running process gives the same prediction as a new process after
  any sequence of endpoints;
- invalid values stop the run: the endpoint must be finite, at least 4,
  and inside the distance grid (`1/(1+zmax) >= limits.a_min`).

The test does not measure how accurate the project's endpoint is. Its
sequence checks run FKEM and the low-rank engine with NLA and, in most
projects, with TATT; the project guide says which.

Both limits, `nonlimber_lowrank_lmax` for SVD and `lmax_nonlimber` for
FKEM, take the same value, so the two engines compute non-Limber over
the same multipoles; with the early exits off, the switch to Limber
cannot move between two evaluations. The project guide lists each check
of the test.

Tables 7 and 8 give the settings of the sequence checks; every other
setting is that of the project's frozen example of the joint probe.

<!-- results: endpoint_fixed -->
**Table 7.** The settings that every sequence of the endpoint test
fixes, one column per setting. A likelihood without galaxy–galaxy
lensing leaves out `adopt_limber_gs`; one with clusters also sets
`cluster_adopt_limber_cc` and `cluster_adopt_limber_cg` as
`adopt_limber_gg`.

| `lmax_nonlimber` | `nonlimber_lowrank_lmax` | `nonlimber_tolerance_gg` | `nonlimber_tolerance_gs` | `adopt_limber_gg` | `adopt_limber_gs` |
| --- | :---: | :---: | :---: | :---: | :---: |
| `200` | `200` | `0` | `0` | `0` | `0` |

<!-- results: endpoint_sequence -->
**Table 8.** The endpoint sequence: one row per step, in order, with
its `nonlimber_zmax`, one column per clustering engine, and a ✓ for
each evaluation. One running process evaluates the rows in turn; after
each numbered step, its prediction must equal, bit for bit, the
prediction of a new process started at the same endpoint.

| Step | `nonlimber_zmax` | FKEM | SVD rank 5 |
| --- | :---: | :---: | :---: |
| start | `4` | ✓ | ✓ |
| 1 | `5` | ✓ | ✓ |
| 2 | `4.5` | ✓ | ✓ |
| 3 | `4` | ✓ | ✓ |

### Radial grid density <a name="survey_density"></a>

The key `nonlimber_accuracyboost` sets the density of the radial grid of
both non-Limber engines: the grid has $`511\,m + 1`$ nodes, where $`m`$
is `accuracyboost` × `nonlimber_accuracyboost` rounded up to a power of
two (a product below one instead shrinks the grid in proportion). The
FFTLog padding grows with the grid. A denser grid is more accurate and
slower.

The scan measures how the density changes the fit at the N-random-models
points, with the 3×2pt example of that check, NLA or TATT depending on
the project. It scores boosts 1, 2 and 4 against the reference, boost 8,
and boost 16 checks that the reference has converged.

It selects in the order 1, 2, 4 with [the selection
rule](#survey_points), with the held points required for the post
setting. The early-exit tolerances stay at their MCMC values at every
boost, and the script stops if they differ.

Before scoring, the script evaluates boost 1, then 8, then 1 again at
the first point: the two boost-1 predictions must be identical, so no
table of one grid is reused on another.

### Running the non-Limber checks <a name="survey_nonlimber_running"></a>

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`. The radial grid density scan and the
transition checks measure times and set five threads in their own first
step.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. The projection, engine and endpoint checks measure no times, so
the thread count does not change their results.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the fiducial projection checks of galaxy clustering
and galaxy–galaxy lensing.

```bash
python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

Each report gives the non-Limber and the Limber $`\chi^2`$ and their
distance, the `delta^T C^-1 delta` line, next to the value the project
pins, then the distance of each lens bin (clustering) or lens–source
pair (galaxy–galaxy lensing) alone.

**Step :three:**: Run the engine switch
([Low-rank clustering](#survey_lowrank)).

```bash
python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
```

The `delta^T C^-1 delta` line gives the distance between the engines.

**Step :four:**: Run the endpoint check
([The radial endpoint](#survey_endpoint)).

```bash
python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

<details><summary>Reproduce the quadratic-bias study</summary>

These steps use the threads set at the start of this section and write
into `chains/nonlimber_bias_study/`.

**Step :one:**: Check the model and the priors.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study preflight --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

**Step :two:**: Check the quadratic-bias derivatives, one per lens bin.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study steps --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

**Step :three:**: Build the local Fisher matrix.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study fisher --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

**Step :four:**: Draw the broad and focused points.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study points --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

**Step :five:**: Draw the bounded, marginalized Fisher contours for the
plot.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study contours --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

**Step :six:**: Compare the engines at those points.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study compare --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

**Step :seven:**: (optional) Double the radial sampling at the two worst
points.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study radial --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

**Step :eight:**: Redraw the point comparison from the saved scores,
without model evaluations.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-comparison --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

</details>

**Run the radial grid density scan**
([Radial grid density](#survey_density)).

**Step :one:**: Choose the project, five OpenMP threads (or every core
of a machine with fewer) and one BLAS thread. The scan measures times;
any count gives the same $`\Delta\chi^2`$, and five keeps the times
comparable between runs.

<details><summary>Linux</summary>

```bash
export COCOA_PROJECT=lsst_y1
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (arm)</summary>

```bash
export COCOA_PROJECT=lsst_y1
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

**Step :two:**: Run the focused points. They give the MCMC setting.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_boost_scan.py --bank focused
```

**Step :three:**: Run the broad points. The broad run reads the MCMC
setting from the focused record in the same output folder.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_boost_scan.py --bank broad
```

The records go to `chains/nonlimber_boost_scan/`. Each ends with the
lines `# selected MCMC setting:` and `# selected postprocessing setting:`.

**Run the transition checks**
([The non-Limber to Limber transition](#survey_transition)).

**Step :one:**: Choose the project, five OpenMP threads per MPI process
(or every core of a machine with fewer) and one BLAS thread. The scans
measure times; any count gives the same $`\Delta\chi^2`$, and five keeps
the times comparable between runs.

<details><summary>Linux</summary>

```bash
export COCOA_PROJECT=lsst_y1
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (arm)</summary>

```bash
export COCOA_PROJECT=lsst_y1
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

**Step :two:**: Run the settings scan of `lmax_nonlimber` and the early
exits at the focused points. They give the MCMC setting.

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_settings_scan.py \
  --mpi --bank focused
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_settings_scan.py \
  --mpi --bank focused
```

</details>

**Step :three:**: Run the settings scan at the broad points. They give
the postprocessing setting, among the settings at least as strict as the
MCMC setting of the project's yamls.

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_settings_scan.py \
  --mpi --bank broad
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_settings_scan.py \
  --mpi --bank broad
```

</details>

The two scans write `nonlimber_settings_scan_focused.txt` and
`nonlimber_settings_scan.txt` to `chains/nonlimber_settings_scan/`.

**Step :four:**: Check the configuration of the joint refinement.
`--dry-run` runs in one process, times one evaluation of every setting
at the first point, prints the plan and the estimated cost, and writes
nothing.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_joint_refinement.py --dry-run
```

**Step :five:**: Reproduce the joint refinement. The script writes its
three records to `chains/nonlimber_joint_refinement/`.

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_joint_refinement.py --mpi
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/${COCOA_PROJECT:?}/tests/data_vector/nonlimber_joint_refinement.py --mpi
```

</details>

**Step :six:**: Test the native setters of the tolerances, their
bit-for-bit round trip and the restoration of the production values.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  -k 'TestNonLimberTolerance and not stencil and not handoff and not svd_noise'
```

## Grid checks <a name="survey_grids"></a>

CosmoLike fills several lookup tables before it integrates along the
line of sight. The global `accuracyboost` refines all of these tables
at once. The grid checks refine one table at a time; if each table
passes on its own, the MCMC and postprocessing settings can keep
`accuracyboost` at its MCMC value.

Each check changes one key, an integer that multiplies the number of
intervals of one grid. The grid keeps its endpoints, so a finer grid
contains the nodes of each coarser grid. The key multiplies the grid
that `accuracyboost` sets: raising `accuracyboost` still refines the
grid, and the key refines it further. The smallest value of the key
reproduces the grid of `accuracyboost` alone, bit for bit.

The checks use the likelihoods, points and selection rule of the native
integration check. The other settings stay at their MCMC values (the
native integration keys, the non-Limber keys and the CAMB settings), so
a difference between two candidates comes from the grid alone. A
reference is used only when it agrees with its finer reference.

**Redshift nodes of P(k, z)** (`pk_z_refinement`). CosmoLike receives
the linear and nonlinear matter power on a grid of redshifts and
wavenumbers, and it interpolates linearly in redshift between the
nodes. CAMB keeps its own redshifts: the finer nodes read the same CAMB
spline at more redshifts.

**Wavenumber nodes of P(k, z)** (`pk_k_refinement`). The same tables
are uniform in the logarithm of the wavenumber, and CosmoLike
interpolates linearly between their nodes. CAMB is unchanged: the finer
nodes read the same CAMB interpolator.

**Scale-factor grid of the lensing efficiencies**
(`lensing_efficiency_refinement`). CosmoLike tabulates the lensing
efficiency of each source bin on a grid in the scale factor and
interpolates linearly between its nodes. The same grid also sets the
scale-factor tables of the halo model.

**FAST-PT grids** (`fastpt_refinement` and `internal_accuracyboost`).
The C FAST-PT code computes the one-loop spectra of the TATT intrinsic
alignments and of the nonlinear galaxy bias on an output grid in the
wavenumber, which the projections read by linear interpolation.
`fastpt_refinement` multiplies the intervals of this output grid.

`internal_accuracyboost` sets the grid of the convolutions as a multiple
of the output grid: the convolution grid has about
`internal_accuracyboost` × (output nodes) nodes, so a higher value is
finer. At 1 the two grids are the same grid, and no spline moves the
terms from one grid onto the other.

The FAST-PT check varies both keys together, as pairs. Its references
hold `internal_accuracyboost` at 1: their output grids are already finer
than the convolution grid of every candidate, and the value 1 keeps the
single-grid calculation.

Only the TATT likelihoods read these tables, so the check runs on them.
A null check confirms that the NLA likelihood of each probe gives the
same data vector, bit for bit, at the first candidate and at the
reference; the record of each run states the result.

### Running the grid checks <a name="survey_grids_running"></a>

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`.

**Step :one:**: Choose the project, five OpenMP threads (or every core
of a machine with fewer) and one BLAS thread. The scans report times
only at this thread count; their accuracy does not depend on it.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Test the keys `pk_z_refinement`, `pk_k_refinement`,
`lensing_efficiency_refinement` and `fastpt_refinement`: the node counts
with `accuracyboost` alone and with each key on top, the refusal of
invalid values, and the return to the same data vector after a change.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_grid_refinements.py
```

**Step :three:**: Check one grid at the first point. The dry run checks
that a change of the key reaches CosmoLike and leaves no state behind,
times each setting once and writes nothing.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/accuracy_grid_scan.py \
  --effect pk_z --likelihood 3x2pt --bank focused --dry-run
```

The options `--effect` (`pk_z`, `pk_k`, `lensing_efficiency`,
`fastpt`) and `--likelihood` (`shear`, `3x2pt`) select the check.

**Step :four:**: Select the MCMC settings on the focused points. Each
run writes its record, `<effect>_<probe>_<bank>.txt`, to
`chains/accuracy_grid_scan/`.

<details><summary>Linux</summary>

```bash
for effect in pk_z pk_k lensing_efficiency fastpt; do
  for probe in shear 3x2pt; do
    "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
      --mca pml ob1 --mca btl vader,tcp,self \
      --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
      python -m mpi4py projects/${COCOA_PROJECT:?}/tests/data_vector/accuracy_grid_scan.py \
      --mpi --effect "$effect" --likelihood "$probe" --bank focused
  done
done
```

</details>

<details><summary>macOS (arm)</summary>

```bash
for effect in pk_z pk_k lensing_efficiency fastpt; do
  for probe in shear 3x2pt; do
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/${COCOA_PROJECT:?}/tests/data_vector/accuracy_grid_scan.py \
      --mpi --effect "$effect" --likelihood "$probe" --bank focused
  done
done
```

</details>

**Step :five:**: Select the postprocessing settings on the broad
points: repeat Step :four: with `--bank broad`. Each broad run reads the
MCMC setting from the focused record in the same folder.

**Step :six:**: Draw the figure of the grid checks from the records of
the run.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/plot_accuracy_grid_scans.py
```

## The N-random-models check <a name="survey_nmodels"></a>

The checks before this one each change one family of settings. This
check raises several CAMB and CosmoLike settings simultaneously, the
global `accuracyboost` included, and so tests any setting the narrower
checks did not cover.

It compares the MCMC prediction with the reference at the focused, broad
and held points of the project. The Cosmolike Core README, [The
N-random-models check](../README.md#dv_nmodels), explains its stored
reference vectors and the checks of its point tables.

The check reports every failing point with its distance. Every setting
changes at once, so the check cannot say which setting caused a
discrepancy. Its global `accuracyboost` also tightens the non-Limber
calculation, although the reference keeps the non-Limber keys at their
MCMC values: it divides both early-exit tolerances and makes the
non-Limber radial grid denser. The non-Limber checks study those keys
one at a time.

**The postprocessing search.** The native integration check already
chose the post integration setting. The search finds which of the other
settings must also be raised for postprocessing, and at what cost:

- CosmoLike `accuracyboost`, `internal_accuracyboost`, `lmax` and
  `kmax_boltzmann`;
- CAMB `AccuracyBoost`, `k_per_logint` and `kmax`.

Scoring every candidate at all broad points is too expensive, so the
search takes one point: the broad point with the largest MCMC distance
in the N-random-models record (`diagnose --cost-point largest`). The
end-to-end run first reruns the N-random-models check, so the search
always follows the current worst point. A configuration that passes
there is likely to pass at the milder broad points; confirming that
would mean scoring it at every broad point.

The search starts from the MCMC settings with the post integration
setting and evaluates, in order:

1. the MCMC settings, for comparison;
2. the post integration setting alone;
3. that setting with one of the settings above raised to its reference
   value, one at a time (`accuracyboost` also at intermediate values);
4. that setting with all of them raised together;
5. the reference.

Each timed configuration is evaluated twice, with five OpenMP threads
(or every core of a machine with fewer) and one BLAS thread. The first
evaluation gives its $`\Delta\chi^2`$ and pays the one-time costs: the
first CAMB call and the CosmoLike tables. The second, at a different
fixed point, is the timed one, so that no cache shortens it; no
$`\Delta\chi^2`$ is computed there.

One rank measures both the MCMC and the post integration settings, and
the other ranks take independent configurations. The times are reported
only. A second pass rescores every configuration against a reference
with higher integration multipliers, checked against a finer one.

### Running the N-random-models check <a name="survey_nmodels_running"></a>

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`. The postprocessing search at the end of
this section measures times and sets five threads in its own first step.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. The checks before the postprocessing search accept any thread
count.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Compare predictions at the MCMC settings with the saved
reference vectors.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py -k nmodels
```

`COCOA_ACCURACY_NMODELS_FIGURES` sets the folder this step draws its
figure into; unset, the figure goes to the system temporary folder.

**Run the quick fiducial checks.** These pytest checks compare the MCMC
and the raised settings at the fiducial, one at a time and all together.
They take minutes and catch a broken setting without the full point
run. These steps use the threads set at the start of this section.

**Step :one:**: Run the fiducial checks.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py \
    -k 'TestAccuracyAdvisory and not nmodels'
```

**Step :two:**: Test the accepted range of `integration_accuracy`,
without evaluating a cosmology.

```bash
python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
```

Every level in $`[-126,126]`$ must be accepted; $`\pm127`$ must stop
with `must be in [-126, 126]`. Each level runs in its own process, so a
crash for another reason fails the check.

**Run the postprocessing search.**

**Step :one:**: Choose the project, five OpenMP threads and one BLAS
thread. The diagnosis and its refinement measure times and refuse
another count. On a machine with fewer than five cores, set
`OMP_NUM_THREADS` to the number of cores.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Measure every configuration at the point of the rule,
against the reference of the N-random-models check, into a new folder.
To list the configurations first, use `--dry-run` without `--output`.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py diagnose \
  --cost-point largest \
  --native-selection projects/${COCOA_PROJECT:?}/tests/data_vector/figures/native_integration_selection.txt \
  --output projects/${COCOA_PROJECT:?}/chains/accuracy_cost_base
```

**Step :three:**: Rescore them against the reference of the search,
checked against its finer reference; only these two references are
evaluated.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py diagnose \
  --cost-point largest --refine-from projects/${COCOA_PROJECT:?}/chains/accuracy_cost_base \
  --native-selection projects/${COCOA_PROJECT:?}/tests/data_vector/figures/native_integration_selection.txt \
  --output projects/${COCOA_PROJECT:?}/chains/accuracy_cost_refined
```

`--seed N`, in place of `--cost-point largest` in Steps :two: and
:three:, takes the broad point drawn with seed `N`. A project whose
`diagnose` has no `--cost-point` option names its point with `--seed`;
its guide gives the seed.

For another model, run Steps :two: and :three: with `--config` (its
CAMB benchmark YAML), `--point` (every sampled parameter),
`--timing-points` (a header and one row) and `--native-selection`; start
with `--dry-run`. Check that its reference has converged: the ΛCDM
results do not carry over.

**Step :four:**: Print the table of the search from its record, without
evaluating a model.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/cost_diagnostic_table.py
```

## The w0waCDM checks <a name="survey_w0wa"></a>

The w0waCDM checks repeat two ΛCDM checks with the dark-energy
parameters $`w_0`$ and $`w_a`$ free, for cosmic shear and 3×2pt, with
the intrinsic-alignment model of the project's w0wa examples: NLA or
TATT, as the project guide states. The w0wa Fisher region extends
farther in $`\Omega_m`$ than the ΛCDM region, so settings that are
accurate in ΛCDM need not be accurate in w0waCDM.

Both checks use the points of the w0wa examples, drawn inside the exact
priors of the 3×2pt w0wa MCMC example: focused points of each probe from
that probe's w0wa Fisher matrix, and broad points drawn from the prior.

### Native integration accuracy in w0waCDM <a name="survey_w0wa_native"></a>

This scan finds the CosmoLike post settings at the broad w0wa points;
the focused points already pass at the MCMC settings. In w0waCDM the
integration settings alone may not bring every broad point below 0.2,
so the scan also raises the other CosmoLike settings: `accuracyboost`,
`internal_accuracyboost`, `lmax` and, for 3×2pt, `lmax_nonlimber`.

CAMB keeps the MCMC settings of the w0wa example in the candidates and
in the reference. The candidates also request the same k range from
CAMB: the product `kmax_boltzmann` × `accuracyboost` stays equal. A
difference between two candidates therefore comes from CosmoLike alone.

The scan walks its candidates in this fixed order:

1. the integration grid of the native integration check;
2. one CosmoLike setting raised at a time, in this order:
   1. `accuracyboost: 2`
   2. `accuracyboost: 3`
   3. `internal_accuracyboost: 2`
   4. `lmax: 200000`
3. `accuracyboost: 3`, `internal_accuracyboost: 2` and `lmax: 200000`
   together, first at the MCMC integration setting, then with each
   integration setting of the grid;
4. for 3×2pt, `lmax_nonlimber: 400`, `600` and `800`, each with both
   early exits off, at the MCMC settings otherwise;
5. for 3×2pt, each of these `lmax_nonlimber` values, with both early
   exits off, together with the three settings of candidate 3 and each
   integration setting of the grid.

The candidates that do not raise `lmax_nonlimber` keep its MCMC value
and the MCMC early exits. A candidate is eligible only when it is at
least as strict, key by key, as both the MCMC setting and the ΛCDM
postprocessing setting. The scan compares `kmax_boltzmann` as
`kmax_boltzmann` × `accuracyboost`, the k range a candidate requests
from CAMB.

For each probe the scan selects among the eligible candidates with the
post rule of [the selection rule](#survey_points). If no eligible
candidate passes, it keeps the eligible candidate with the lowest
maximum $`\Delta\chi^2`$ (ties: the smaller median, then the earlier
candidate) and prints a warning.

### The limited N-random-models check in w0waCDM <a name="survey_w0wa_nmodels"></a>

This check compares the MCMC prediction in w0waCDM with a reference that
raises several numerical settings simultaneously, `lmax_nonlimber` and
the early exits included. It keeps `nonlimber_accuracyboost` at its MCMC
value, although the global `accuracyboost` of its last candidate and of
the reference also refines the non-Limber radial grid; the radial grid
density check tests that grid alone in ΛCDM.

The check starts from the ΛCDM numerical setting: the numerical settings
of the baseline copy of the ΛCDM example, with $`w_0`$ and $`w_a`$ free.
A w0waCDM cosmology changes the expansion history and the growth of
structure, so the check raises these settings again. Each candidate of
its ladder adds one family of settings to the candidate before it:

1. non-Limber early exits off: galaxy clustering and galaxy–galaxy
   lensing use the exact projection up to `lmax_nonlimber`, with no
   early hand-over to the Limber approximation;
2. non-Limber $`\ell_{\max}`$: a higher `lmax_nonlimber`, so the exact
   projection covers more multipoles;
3. CAMB accuracy: a higher CAMB `AccuracyBoost`, more wavenumber
   samples (`k_per_logint`) and a larger maximum wavenumber (`kmax`);
4. all raised: CosmoLike also raises `accuracyboost` and
   `internal_accuracyboost`, the integration level, `lmax` (the largest
   multipole of the sums that turn angular power spectra into
   correlation functions) and `kmax_boltzmann` (the k range it asks of
   CAMB).

The order is fixed in the code and follows the expected cost; it is not
a measured ranking. Each candidate adds settings to the one before, so
a later candidate is at least as strict as an earlier one and usually
slower. The first candidate that passes is therefore the least strict
passing candidate of this ladder, not necessarily the cheapest setting
that would pass.

Every candidate is scored against the reference, which raises the
integration multipliers, `kmax_boltzmann` and the CAMB accuracy once
more. The distance of the last candidate from the reference at the
focused points must stay far below 0.2 for the reference to count as
converged.

The MCMC setting stays the ΛCDM setting when that setting passes at
every focused point, unless a stricter candidate qualifies as an
**affordable upgrade** under the rule of [Reading a prediction
comparison](#comparison): a median gain of at least 0.1 at the focused
or the broad points, for less than 10%, or less than 0.01 s, of added
CosmoLike and CAMB time per evaluation.

The paired times come from the `--retime` step: after a warm-up, the
same MPI rank measures CosmoLike and CAMB separately for the ΛCDM
setting and for the stricter candidates, at ten changing w0wa points and
at their ΛCDM counterparts. The timings cover CosmoLike and CAMB, not
the whole Cobaya step.

The check chooses its own post setting with the post rule of
[the selection rule](#survey_points): among the candidates at least as
strict as its MCMC setting, the first with $`\Delta\chi^2 < 0.2`$ at
every broad point. If none passes, it keeps the candidate with the
lowest maximum $`\Delta\chi^2`$ (ties: the smaller median, then the
earlier candidate) and prints a warning that lists the broad points
still at or above 0.2.

The w0waCDM post setting of the project guide's settings table joins
two checks: its integration and non-Limber keys come from
[Native integration accuracy in w0waCDM](#survey_w0wa_native); its CAMB
keys, `kmax_boltzmann` and the other CosmoLike keys come from the last
candidate of this check (all raised). Raising the other settings
together with the integration closes the broad tail that integration
alone leaves open.

### Running the w0waCDM checks <a name="survey_w0wa_running"></a>

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`.

**Step :one:**: Choose the project, five OpenMP threads and one BLAS
thread. The scans measure times: five threads, or every core of a
machine with fewer, keep their times comparable between runs. The
thread comparison of the preflight needs at least two threads. The
blocks also set `NUMEXPR_NUM_THREADS=1`, which these scripts require.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Run the native integration check in w0waCDM**
([Native integration accuracy in w0waCDM](#survey_w0wa_native)). These
steps use the threads set at the start of this section.

**Step :one:**: Score the integration candidates and the raised
CosmoLike settings at the broad points of cosmic shear. Then repeat the
command with `--probe 3x2pt`.

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/${COCOA_PROJECT:?}/tests/data_vector/test_w0wa_accuracy.py \
  --probe shear --cosmolike-postprocessing --mpi
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_w0wa_accuracy.py \
  --probe shear --cosmolike-postprocessing --mpi
```

</details>

In an end-to-end run, set `w0wa_cosmolike_post_shear` (or
`w0wa_cosmolike_post_3x2pt`) to 0 in `DIR/progress.txt`; then
`--resume DIR` makes `run_end_to_end.sh` run this scan again in the run
folder `DIR`.

**Step :two:**: (optional) Apply the selection rule again to the
distances of the stored records, without evaluating a model. Repeat with
`--probe 3x2pt`.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_w0wa_accuracy.py \
  --probe shear --cosmolike-postprocessing --reselect
```

The command rewrites the records of the scan with the new choice. It
refuses a record of another scan, for example other broad points, other
candidates or other references; that scan needs Step :one: again.

**Step :three:**: (optional) Draw one figure per probe from the saved
records, without evaluating a model: a $`\Delta\chi^2`$ panel and a time
panel for every row of the scan, with the selected row marked. The
figures go to `chains/plot_cosmolike_postprocessing/`.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/plot_cosmolike_postprocessing.py
```

**Run the limited N-random-models check in w0waCDM**
([The limited N-random-models check in w0waCDM](#survey_w0wa_nmodels)).
These steps use the threads set at the start of this section. The
Fisher points are committed inputs. Steps :two: to :five: run once
with `--probe shear` and once with `--probe 3x2pt`; the commands show
cosmic shear.

**Step :one:**: Redraw the figure of the ΛCDM and w0wa focused points
from the saved points, into `chains/plot_lcdm_w0wa_space/`.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/plot_lcdm_w0wa_space.py
```

**Step :two:**: Check the settings and the determinism of repeated
evaluations.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_w0wa_accuracy.py --probe shear --preflight
```

The thread check keeps the allocated OpenMP team for CAMB. CosmoLike
warms up at the first focused point, evaluates it twice, visits a second
point and returns to the first. CAMB reuses its predictions at repeated
points, while CosmoLike runs again on each visit. A separately
initialized model evaluates the first point with one CosmoLike thread.
The predictions must agree bit for bit.

**Step :three:**: Measure the paired times. After a warm-up, `--retime`
measures CosmoLike and CAMB separately at ten changing w0wa points and
at their ΛCDM counterparts. Each rank warms up each model before it
times its assigned points, and the timing runs CAMB and CosmoLike afresh
at each point.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_w0wa_accuracy.py --probe shear --retime
```

**Step :four:**: Score the candidates at the focused and broad points.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_w0wa_accuracy.py --probe shear --run
```

**Step :five:**: Score the ΛCDM setting at the same broad points. The
record goes to `chains/w0wa_accuracy/<probe>/`.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/score_w0wa_broad_baseline.py --probe shear
```

**Step :six:**: Draw the distances of the ΛCDM and w0wa predictions
from the saved records, into `chains/plot_lcdm_w0wa_accuracy/`.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/plot_lcdm_w0wa_accuracy.py
```

To plot a run in another folder, pass its `results.json` to
`--w0wa-record` and give `--output`. The baseline broad scorer accepts
the same `--output`.

**Where the paired times go.** The end-to-end run keeps
`w0wa_timings/<probe>/timing.json` in its run folder for scoring and
resume, and writes the temporary vectors to `w0wa_accuracy/<probe>/` in
the same folder. Standalone commands use
`chains/w0wa_accuracy/<probe>/timing.json` by default. If you set
`--work`, use the same folder for timing and scoring. These measurements
stay out of Git.

# Testing a hybrid emulator <a name="emulator"></a>

EMUL2 names the `use_emulator: 2` likelihood route, in which trained
emulators supply every theory quantity and CAMB never runs. The EMUL2
accuracy question is whether substituting the **whole hybrid theory**
changes the survey prediction at a fixed physical point.

The reference is a separate CAMB-only evaluation. The hybrid route
supplies its own background, distances, growth and power through its
configured providers. CAMB runs only on the reference side. A run that
combines the CAMB background with emulated matter power can diagnose the
matter contribution alone.

Use the project's MCMC numerical settings on both sides. Keep the data
selection, input cosmology, nuisance parameters and nonlinear
prescription matched. In particular, raising CAMB to Fisher settings on
one side changes two things at once.

Assess emulator support using the project's training domain requirements
and prior cuts. The shared comparison intersects the example priors with
the test box of [emulator.py](emulator.py) (Table 9).

**Table 9.** The test box of the hybrid-emulator comparison: each row
names one parameter and the range a point must lie in.

| Parameter | Allowed range |
| --- | --- |
| $`\Omega_m`$ | $`0.2 < \Omega_m < 0.475`$ |
| $`n_s`$ | $`0.89 \le n_s \le 1.04`$ |
| $`10^9 A_s`$ | $`1 < 10^9 A_s \le 3.5`$ |
| $`H_0`$ | $`H_0 < 85`$ km/s/Mpc |
| $`w_0`$ | $`w_0 > -2`$ |
| $`w_0 + w_a`$ | $`w_0 + w_a < -0.4`$ |
| $`\Omega_b h^2`$ | $`\Omega_b h^2 < 0.035`$ |

The comparison also checks that the example priors carry the EMUL2
support caps $`w_0\ge-1.35`$, $`w_0+w_a\le-0.7`$ and $`n_s\le1.0625`$.
The box of Table 9 cuts $`n_s`$ tighter, at 1.04, so the support
cap on $`n_s`$ removes no point of the box. A narrower project prior or
training limit further restricts the allowed points.

Each comparison keeps only points that satisfy the sampled priors, this
box and the emulator support cuts (the parameter range in which the
emulators were trained). Saved points and plots keep the ranges recorded
when they were made.

A benchmark can carry the EMUL2 support caps as priors of its `prior`
block; the test refuses a prior of the same name with another
expression, and the other sampled parameters keep the project priors.
The project guide lists those priors and the ones its benchmarks carry.

The test lists rows outside the other EMUL2 support cuts, or with a
CAMB $`\sigma_8`$ outside $`[0.6, 1.0]`$, as unscored; a supplied row
keeps its coordinates and status. It refuses a supplied point table with
a row outside the box, bounds included. Users can check new draws for a
calibration against these limits before they save the sample.

A project stores these inputs in `tests/fisher_reference/`, usually
those of shear in the folder itself and those of the joint probe in a
subfolder named after the probe, such as `3x2pt/`. The standard driver
reads `prior_25_joint.txt` and `focused_25_joint.txt`, and both routes
see the same complete coordinates.

The bounded Fisher approximation supplies the focused draws and plotted
contours. E5, the emulator-accuracy check that scores the full hybrid
route against a separate CAMB-only evaluation, reads these inputs
directly. A comparison that varies cosmology while holding nuisances
fixed measures only that restricted part of the emulator response.

The advisory report of E5 identifies large distances and invalid
candidate predictions. Missing emulator installations can skip the test.
Failure to produce a required CAMB prediction or any valid matched pair
is an error. Check the project's E5 report for the number of valid pairs
and their distances. [Emulator comparisons and reference
handling](emulator.py)

**Benchmarks.** Each probe has a saved benchmark, `benchmark.yaml`, in
the project's `tests/fisher_reference/` folders, and the project's
`test_emul2.py` holds the pytest version of the comparison. The
benchmark fixes the likelihood, the data selection, the sampled
parameters, the fiducial and the MCMC numerical settings.

Each probe reads its own point tables and uses its own precision matrix
and nuisance priors; the bounded Fisher samples of the joint probe also
apply the cuts of the project's example of the joint probe ([Test points
and the selection rule](#survey_points)). The record `joint_points.json`
next to each benchmark identifies the broad seeds and the rows of the
bounded sample that each point came from.

**Physics guard.** Each saved benchmark (`benchmark.yaml` in the
project's `tests/fisher_reference/` folders) contains the CAMB block of
its example: plain `mead2020` with `nnu: 3.046` and
`standard_neutrino_neff: 3.046`.

Before building any model, the comparison, the FoM screen and the
regeneration of a Fisher calibration refuse a benchmark whose CAMB block
is different. The comparison also refuses a saved Fisher calibration, or
a focused table taken from one, when its recorded physics is different
or missing. The error message names the file, each difference and the
regeneration command.

In advisory mode, the comparison saves both vectors and reports the
points above its threshold, which `--limit` sets; the project guide
gives the default of its driver.

## Running the hybrid-emulator comparison <a name="emulator_running"></a>

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`.

By default, the comparison uses the installed emulator weights. To test
other weights, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`; that
checkout must contain `emulmps/w0wa_mead2020/emulator_mead2020.keras`
and its `metadata.joblib`.

**Step :one:**: Choose the project, its joint probe, four OpenMP
threads and one BLAS thread. The comparison measures no times.

- Linux

      export COCOA_PROJECT=lsst_y1
      export COCOA_PROBE=3x2pt
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export COCOA_PROBE=3x2pt
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Before a comparison, run the YAML, provider and
point-table checks.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_emul2.py \
  -k 'TestEmul2YamlsUseOnlyEmulators or test_emul2_runtime_providers or TestBenchmarkTables'
```

A project runs the checks of this selector that its `test_emul2.py`
holds; it may hold only some of them. The runtime check prints each
YAML, the Cobaya theory block that
provides each quantity, a positive $`\sigma_8(0)`$ and the OpenMP thread
counts. Both evaluations must use the configured threads. A provider
failure names the theory connection to inspect; a table failure names an
invalid coordinate or sample count.

**Step :three:**: Run one of these alternatives.

- Pytest

      python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_emul2.py -k e5

- Serial

      python projects/${COCOA_PROJECT:?}/tests/compare_emulator_camb.py --advisory \
        --output projects/${COCOA_PROJECT:?}/chains/emulator_check/shear

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/${COCOA_PROJECT:?}/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/${COCOA_PROJECT:?}/tests/compare_emulator_camb.py --mpi --advisory

The options of the driver:

- `--probe ${COCOA_PROBE:?}`: run the comparison of the joint probe. In
  the serial command, also change the output folder from
  `emulator_check/shear` to `emulator_check/${COCOA_PROBE:?}`.
- `--advisory`: remove it to fail the run when a point reaches the
  threshold.
- `--limit`: set another threshold.
- `--models` and `--seed`: draw a custom set of points.
- `--fisher-reference`: select another saved Fisher calibration folder.
- `--no-fisher`: show only the comparison points.

The comparison plot shows the saved 68% and 95% bounded Fisher contours,
with the nuisance parameters marginalized. The saved Fisher calibration
records the Fisher matrix, priors, fiducial and data selection.

**Redraw a saved comparison.**

**Step :one:**: Redraw the serial run of Step :three: from its saved
points, distances and contours. After an end-to-end run, the comparison
folders are `chains/data_vector_tests/JOB_ID/e5_shear` and
`e5_${COCOA_PROBE}` instead.

```bash
python projects/${COCOA_PROJECT:?}/tests/compare_emulator_camb.py --plot-only projects/${COCOA_PROJECT:?}/chains/emulator_check/shear
```

**Regenerate a saved Fisher calibration.**
`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark. It runs the quick FoM screen of [Checking
a Fisher figure of merit](#fisher) and draws bounded Fisher samples.

It writes `prior_25_joint.txt` and `focused_25_joint.txt` tables, with
every coordinate named, to the output folder, and `reference.json`
records the physics of the run and how it drew both tables. The
calibration does not accept `--ladder`, the option that selects a named
accuracy ladder for the quick screen.

The point tables in the repository keep the selection recorded in each
probe's `joint_points.json`; the comparison reads these rows directly.

**Step :one:**: Choose the project, its joint probe, four OpenMP
threads and one BLAS thread. The calibration measures no times; set the
count per MPI rank.

- Linux

      export COCOA_PROJECT=lsst_y1
      export COCOA_PROBE=3x2pt
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export COCOA_PROBE=3x2pt
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Compute a candidate calibration for one probe. The
commands show cosmic shear; for the joint probe, write
`--probe ${COCOA_PROBE:?}` and end the output folder with
`${COCOA_PROBE:?}` instead of `shear`.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/${COCOA_PROJECT:?}/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/${COCOA_PROJECT:?}/chains/fisher_reference_candidate/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/${COCOA_PROJECT:?}/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/${COCOA_PROJECT:?}/chains/fisher_reference_candidate/shear

The run writes the candidate to `reference/` inside the output folder
and leaves `tests/fisher_reference/` unchanged. The end-to-end run does
not run this calibration; with `--with-fisher` it recomputes the Fisher
summaries of the focused region in the run folder, with
`tests/fisher_region.py compute` in projects that have that file and
with `tests/data_vector/run_fisher_summaries.sh` in the others.

# Checking a Fisher figure of merit <a name="fisher"></a>

A likelihood can predict nearly identical means at one point and still give
inaccurate derivatives nearby. The cheap figure-of-merit (FoM) check measures whether numerical
jitter in those derivatives could change a parameter forecast. The project
driver is `tests/check_fom_convergence.py`. Its benchmark defines the
physical model, fiducial and parameter list.

**What the FoM measures.** The figure of merit (FoM) of a pair of
parameters is the inverse area scale $`1/\sqrt{\det S_{\mathrm{pair}}}`$,
where $`S_{\mathrm{pair}}`$ is the $`2\times2`$ block of the inverse
Fisher matrix $`S = F^{-1}`$ for that pair. Taking the block from the
full inverse marginalizes the other parameters in the Gaussian
approximation. A smaller allowed ellipse gives a larger FoM. Each run
reports the three targets of Table 10 from the same Fisher matrix.

**Table 10.** The three FoM targets: each row names one parameter pair
and what happens to the dark-energy parameters.

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

CPL is the Chevallier–Polarski–Linder form $`w(a) = w_0 + w_a(1-a)`$ of
the dark-energy equation of state. The sampled pair $`(w_0, w_0+w_a)`$
has the same ellipse area as $`(w_0, w_a)`$, but the derivative stencils
point in different directions in the two coordinate systems.

The ΛCDM target fixes the dark-energy pair at the fiducial, so it needs
a fiducial with $`w_0=-1`$ and $`w_a=0`$: the standard forecast runs at
the Evaluate fiducial and removes the dark-energy rows and columns
before inverting the Fisher matrix. The contour calibration of the
hybrid-emulator comparison uses its own fiducial and reports only the
first two targets.

Gaussian priors add their curvature to the Fisher matrix; prior bounds
limit where the stencil points can go.

**The full baseline.** Write $`J`$ for the matrix whose column $`i`$ is
the derivative of the predicted data vector with respect to parameter
$`i`$. The single-step screen obtains a full baseline Fisher matrix at
the specified finite-difference spacing for each numerical column:

```math
F_0=J^{\mathsf T}P J+F_{\rm prior}.
```

Use the MCMC-baseline native and CAMB controls and keep that baseline's
non-Limber cap. Disable both non-Limber early exits at every derivative
stage, including the baseline. The short global High/Higher/Highest
sequence refines only selected columns. Reserve the local-multiplier
cost search for MCMC sampling. Each saved FoM ratio describes the
baseline that produced it.

The five-point stencil evaluates the mean at offsets $`-2h,-h,0,h,2h`$ from
the fiducial for that parameter. A known analytic derivative can supply a
column directly. $`F_{\rm prior}`$ includes supported prior curvature. The
box bounds enter the choice of valid parameter range. For a pair of
parameters, the figure of merit is the inverse square root of the
determinant of their marginalized covariance block. A smaller allowed
ellipse gives a larger FoM.

With $`m_n`$ the predicted vector at the offset $`n\,h_i`$ from the
fiducial value of parameter $`i`$, the five-point derivative is

```math
\frac{\partial m}{\partial\theta_i} \simeq \frac{m_{-2} - 8\,m_{-1} + 8\,m_{+1} - m_{+2}}{12\,h_i} .
```

By default, the step is 2.5% of the fiducial value when that value is
nonzero, and one tenth of the proposal width when it is zero; a project
benchmark can set an absolute step for one parameter. All steps fit
inside the priors.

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

For a smooth prediction the fourth difference scales as $`h_i^4`$, so
halving the step divides it by $`2^4 = 16`$; at a small step, what
remains is mostly numerical noise.

**What the higher settings recompute.** Each requested FoM target ranks
the baseline columns by their estimated contribution. By default the
screen takes columns covering 95% of that contribution for each target
and includes the target coordinates themselves among the numerical
columns. It uses the union of these selections.

The higher rungs recompute their stencils and retain the full baseline
matrix for marginalization. The record `selected_noise_definition.txt`
of each higher setting lists the columns it recomputes (`Measured`) and
those it keeps from the baseline (`Omitted`).

```math
R(a)=\frac{\mathrm{FoM}(F_0+\mathrm{diag}\,a)}
              {\mathrm{FoM}(F_0)},\qquad
\text{estimated fractional shift}
=\frac{R(a_{\rm higher})}{R(a_{\rm default})}-1 .
```

Both evaluations of $`R`$ use the same selected parameter columns. An omitted
column's higher-setting change is unknown. The percentage used for selection
therefore provides no bound on the error of a full refined Fisher matrix.

**Why one full Fisher calculation is enough.** Numerical noise in a
derivative looks like extra information and makes a forecast too tight.
To first order, noise contributions $`a_j`$ change the FoM of a target
pair $`w`$ by

```math
\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2 ,
\qquad
R_j^2=\frac{S_{j,w}\,S_{ww}^{-1}\,S_{w,j}}{\sigma_j^2},
```

with $`j`$ running over all sampled parameters, $`\sigma_j^2=S_{jj}`$
the marginalized variance of parameter $`j`$ and $`R_j^2`$ the fraction
of that variance shared with the target pair. The factor $`\frac{1}{2}`$
comes from the square root in the FoM.

Noise therefore matters most in the columns with large weights
$`R_j^2\sigma_j^2`$, and only those columns are refined at the higher
settings; only the baseline needs every derivative. A small change of
the ratio shows convergence within the noise model. It does not
constrain smooth shifts of the derivatives, or errors in the columns
that the screen did not refine.

**Selecting the Fisher setting.** Let $`\rho_t(q)`$ be the estimated FoM
ratio for the target $`t`$ at the ladder setting $`q`$. The Fisher
setting is the first setting $`q`$ above the baseline that satisfies

```math
\max_{t,\,q'>q}\left|\frac{\rho_t(q')}{\rho_t(q)}-1\right| < 0.01,
```

where the maximum runs over the applicable targets $`t`$ and all
stricter settings $`q'`$. The last row of the ladder cannot confirm
itself, so it cannot be selected. The baseline is never selected, so
the MCMC settings are never used for derivatives. The quick screen runs the default short global
ladder for each probe, with `nonlimber_accuracyboost` fixed.

In `fom_accuracy.tsv`, the verdict compares the last two ladder rungs for
each target using the configured relative tolerance. The project
driver's `--validate-fisher-steps`, where it has the option, runs the
separate full audit at spacings $`h`$ and $`h/2`$ and higher numerical
settings. The project's `--ladder` option selects settings for the
cheap screen.

**Projection settings for derivatives.** A small parameter change can make
an adaptive non-Limber projection stop at a different multipole. The resulting
jump can enter a finite difference and bias a Fisher column. Every derivative
stage therefore sets both early-exit tolerances to zero and uses the
configured non-Limber multipole cap. Outside derivative stages, E5
comparisons use the benchmark's production tolerances.

The likelihood requests the matter power up to `accuracyboost` ×
`kmax_boltzmann`, and the larger of this request and the CAMB `kmax`,
the maximum transfer wavenumber, wins; the FoM ladder of the project
guide gives this limit for each setting.

**The stencil check.** A test evaluates a five-point stencil of a CPL
configuration in $`w_0`$, $`w_a`$ and the linear bias of one lens bin,
with both early exits off, and takes the fourth difference of the
predictions: an early-exit switch inside the stencil shows up there. The
configuration includes galaxy clustering: a CPL benchmark or example of
the joint probe in most projects, of 3×2pt in the others.

The test passes when the noise estimate $`s_i`$ stays below a bound, and
when the rank-five low-rank engine stays within a margin of FKEM at the
same `lmax_nonlimber`.

It also compares the configuration's prediction with both early exits
off against its prediction at the core default tolerances: in real space
only the non-Limber blocks may change, by a $`\Delta\chi^2`$ below a
bound; a Fourier-space prediction must not change. The project guide
states each bound. [Fisher calculation](fisher.py)

## Running the FoM checks <a name="fisher_running"></a>

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`.

**Step :one:**: Choose the project, its joint probe, four OpenMP
threads and one BLAS thread. The FoM checks measure no times; set the
count per MPI rank.

- Linux

      export COCOA_PROJECT=lsst_y1
      export COCOA_PROBE=3x2pt
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export COCOA_PROBE=3x2pt
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Check the Fisher arithmetic without CAMB, on synthetic
matrices and data vectors.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_fisher_noise.py
```

For a worked 3×3 matrix, the test prints the first-order estimate and
the exact FoM ratio. With synthetic noise, the mean estimated variance
divided by the injected variance should be consistent with 1. For a
smooth vector, halving the stencil spacing should reduce the
fourth-difference estimate by a factor of 16.

The same file checks the exact shear-calibration derivatives against
five-point evaluations, and bounded Gaussian draws with a coupled
amplitude cut. These assertions test the estimator; the next steps
measure the numerical forecast itself.

**Step :three:**: Reproduce the shear forecast at the Evaluate
fiducial.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/${COCOA_PROJECT:?}/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/${COCOA_PROJECT:?}/chains/fom_ladder/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/${COCOA_PROJECT:?}/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/${COCOA_PROJECT:?}/chains/fom_ladder/shear

**Step :four:**: Reproduce the forecast of the joint probe with the
same short global ladder.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/${COCOA_PROJECT:?}/tests/check_fom_convergence.py --mpi \
        --probe ${COCOA_PROBE:?} \
        --output projects/${COCOA_PROJECT:?}/chains/fom_ladder/${COCOA_PROBE:?}

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/${COCOA_PROJECT:?}/tests/check_fom_convergence.py --mpi \
        --probe ${COCOA_PROBE:?} \
        --output projects/${COCOA_PROJECT:?}/chains/fom_ladder/${COCOA_PROBE:?}

Each run writes its derivative settings, selected columns and estimates
to `fisher/fom_accuracy.tsv` and to the settings files next to it. The
`# selected Fisher setting` line of the table names the selected
setting.

**Run the stencil check.** This step uses the threads set at the start
of this section.

**Step :one:**: Run the stencil check.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  -k 'TestNonLimberTolerance and (stencil or handoff or svd_noise)'
```

# Running the fiducial checks <a name="fiducial"></a>

The fiducial checks evaluate a project's frozen examples at their
stored points. They catch unintended changes of the predictions, cache
and threading errors, and the effect of a few physics conventions. The
Cosmolike Core README, [The shared data-vector checks](../README.md#dv_checks),
explains what each check tests; this section gives the commands. Every
subsection assumes the activated Cocoa environment
(`source start_cocoa.sh`) and the working directory `cocoa/Cocoa`.

## Frozen regression and likelihood checks <a name="fid_frozen"></a>

The frozen regression tests evaluate each example at fixed parameters
and compare its $`\chi^2`$ with the value stored in `tests/frozen/`
([Frozen references and the race check](../README.md#dv_frozen)). The
likelihood check computes the $`\chi^2`$ of the joint probe again with
NumPy, from the mask, data vector and covariance, to confirm that the
compiled likelihood applies the mask and inverts the covariance
correctly.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. The race-condition check needs at least two threads.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the frozen regression tests of every example.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_examples.py
```

The output shows two comparisons for each test:

- the frozen fit $`\chi^2`$ and the fit $`\chi^2`$ of this run at the
  same parameters, with an allowed drift
  $`\lvert\Delta\chi^2\rvert < 0.2`$;
- the fit $`\chi^2`$ of the fiducial evaluated on its own and after nine
  other points, with an allowed drift
  $`\lvert\Delta\chi^2\rvert < 10^{-4}`$.

A failure of the second comparison means that the result depends on the
order of the evaluations.

**Step :three:**: Check the mask and the likelihood calculation
independently.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_native_likelihood.py
```

The test reads the mask, the data vector and the covariance named in the
frozen `.dataset` file of the joint probe. It keeps the rows that pass
the mask and solves $`C\,x = r`$ with NumPy for a known residual $`r`$.

The compiled likelihood must give the same
$`\chi^2 = r^{\mathsf T} C^{-1} r`$, so a reader that inverts the full
covariance, instead of the block of kept rows, fails the test. A second
check scores the theory vector returned by the likelihood again and
requires the same Cobaya log-likelihood at that point.

## The sector-ladder cache check <a name="fid_cache"></a>

The check walks a ladder of parameter changes in one process, three
steps in each sector (cosmology, intrinsic alignment, source photo-z
shifts, lens photo-z shifts and shear calibration), and requires every
step to change the prediction. A second model walks the ladder in
reverse order, and both must reach the same final vector bit for bit
([The sector-ladder cache check](../README.md#dv_cache_ladder)).

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. This check measures no times, so the thread count does not
change its result.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run one of these alternatives.

- NLA and TATT:

  ```bash
  python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_cache_consistency.py \
    -k "TestCacheConsistency"
  ```

- NLA only:

  ```bash
  python -m pytest -s -v \
    projects/${COCOA_PROJECT:?}/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
  ```

Each step prints `PASS data vector changed after the parameter update`
when the prediction follows the change.

## The per-observable multiplier check <a name="fid_multiplier"></a>

Each observable has its own multiplier, `integration_accuracy_ss`,
`integration_accuracy_gs` or `integration_accuracy_gg`, which scales its
number of integration nodes on top of the global level. This test checks
the wiring of those keys: each must reach the integral of its own
observable and no other, and the code must notice a change. A key that
changed the wrong part of the data vector, or a cache that kept an old
result, would pass every accuracy check.

The test takes the frozen configuration of the joint probe at its frozen
point, at integration level 0. The setter changes only the integration
rules, after Cobaya has supplied the power spectra, so every comparison
shares the same spectra, redshift distributions and parameters. The test
checks that:

- raising one multiplier to 2 changes that observable's block of the
  data vector and leaves every other block identical bit for bit;
- for gs and gg computed with the non-Limber FKEM method, the multiplier
  also reaches the two Limber integrals that FKEM uses as inputs;
- setting the multiplier back to 1 restores the first vector bit for
  bit, so no cache keeps the old result;
- `integration_accuracy_gs: 2` in the yaml and through the accuracy
  setter of the notebook wrapper give the same vector bit for bit;
- a multiplier of 0, −1, nan or inf stops the run with an error that
  names the setting and says it must be finite and positive.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. This check measures no times, so the thread count does not
change its result.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the test.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_projection_quadrature.py
```

## Setting sequences <a name="fid_sequences"></a>

Interactive work, a notebook for example, changes settings on an already
initialized likelihood instead of restarting Python. Each sequence
compares the result with a new process that saw only the final settings,
bit for bit, and a change the loaded data layout cannot follow must stop
with a message that names the required reinitialization ([Setting
sequences](../README.md#dv_sequences)).

The ownership check switches loaded survey data, angular bins, baryon
principal components and FAST-PT tables, each transition in its own
worker process.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. This check measures no times, so the thread count does not
change its result.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the setting sequences.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Each `change` line gives the operation and its arguments. For a
supported change, the line with the number of entries and
`in-process == fresh` compares the vector with that of a separate
process at the same setting. A rejected change passes only when the
child process exits with an error and prints the required message; the
summary prints that message.

**Step :three:**: (optional) List the exact pytest node IDs that can be
selected, without evaluating a model.

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_cache_consistency.py
```

The empty `addopts` turns off the default verbose options of the project
for the listing. To run one test, copy a printed `file::class::method`
after `pytest -s -v`, with the project path of Step :two:.

**Step :four:**: Run the transitions of the ownership check.

```bash
python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_cache_transitions.py::test_native_cache_transition
```

Each case name is printed in brackets. Valid round trips must exit with
status zero. Wrong bin edges, missing baryon components and out-of-date
FAST-PT tables must exit with status 1 and print the message for that
case. The pass line says which outcome the test checked.

## The photo-z convention checks <a name="fid_photoz"></a>

A photo-z (photometric redshift) is a galaxy redshift estimated from
broadband colors. The analysis reads the source and lens redshift
distributions $`n(z)`$ from tabulated files, which do not state where
each tabulated value sits inside its bin or how to interpolate between
rows.

The check changes one reading convention at a time, at the frozen
cosmic-shear fiducial, and scores the prediction against the default
with $`\Delta\chi^2`$ ([Photo-z convention
checks](../README.md#dv_photoz)). Restoring the default must recover the
original vector bit for bit in the same process.

The redshift-table state check changes one reading convention,
reconstruction or interpolation choice at a time on synthetic
histograms, without CAMB: the sampled curves and their bin means must
update, and restoring the choice must recover the original values bit
for bit.

With `photoz_zmid_convention: 0` (`Z_LOW`), the code reads the z column
of the n(z) files as left bin edges and places each tabulated value at
the center of its bin; with `photoz_zmid_convention: 1` (`Z_MID`), it
places each value at the listed redshift, half a bin width lower. The
check evaluates the default, each alternative and the default again.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. This check measures no times, so the thread count does not
change its result.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

The report gives the $`\chi^2`$ of the default convention next to its
frozen reference, then the $`\chi^2`$ of each alternative and its
distance `delta^T C^-1 delta` from the default.

**Step :three:**: (optional) Draw the change of the cosmic-shear
prediction under each convention, into
`chains/generate_photoz_convention_figure/`.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/generate_photoz_convention_figure.py
```

The command builds four NLA cosmic-shear models at the same frozen
fiducial: the default reading, the sample-point (`Z_MID`) reading,
linear interpolation and Steffen interpolation. Each panel compares one
pair of source bins with the default prediction. The command saves no
prediction vector, so each figure run evaluates the models again.

**Step :four:**: Run the redshift-table state checks on synthetic
histograms.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_nz_cache_roundtrip.py
```

Each test name gives the choice under test, and each pass line names the
restored convention or interpolation.

**Step :five:**: (optional) In a project whose guide lists the
histogram-plus-Akima reconstruction checks (Akima: a local cubic
interpolation that limits overshoot), run them alone, on uniform and
irregular redshift bins. The checks compare one OpenMP thread with the
count of Step :one:.

```bash
python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_nz_cache_roundtrip.py::test_histogram_reader_refinement
```

The output (excerpt):

```text
test_nz_cache_roundtrip.py::test_histogram_reader_refinement[False-3]
  PASS uniform histogram: preparation factor 3, lookup refinements agree at rtol=atol=2e-13; requested thread limits 1 and 4 give exactly equal results
PASSED
...
```

Each pass line gives the bin spacing and the preparation factor. A
finer lookup table must agree within relative and absolute tolerances
of $`2\times10^{-13}`$, and going from one OpenMP thread to the
configured thread count must give exactly equal arrays.

## Baryonic feedback checks <a name="fid_baryons"></a>

The accuracy checks measure the numerical error of the MCMC settings
with each feedback model turned on, and the drift tests confirm that
each feedback prediction still equals its frozen value ([Baryonic
feedback: accuracy and drift](../README.md#dv_baryons)). The test script
labels the accuracy checks BF and the drift tests BD.

The suppression-table check applies an external suppression table to the
nonlinear power: the linear power must stay the same, and clearing the
table must restore the nonlinear power of the default calculation.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. This check measures no times, so the thread count does not
change its result.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

**Step :three:**: Check the frozen feedback predictions and the external
suppression table.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"
```

## Frozen emulator checks <a name="fid_emulator"></a>

At the frozen NLA fiducials of cosmic shear and the joint probe, the
drift checks compare the EMUL2 likelihood score, the fit $`\chi^2`$,
with its frozen value. The repeatability checks evaluate the same point
on its own and again after nine other evaluations, with the configured
OpenMP threads, and compare the two scores.

The test script labels the drift checks E1 (shear) and E3 (joint probe),
and the repeatability checks E2 and E4. The distance between the EMUL2
and CAMB predictions belongs to [Testing a hybrid emulator](#emulator).

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. The repeatability checks compare scores at this thread count.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the drift and repeatability checks.

```bash
python -m pytest -s -v \
  projects/${COCOA_PROJECT:?}/tests/data_vector/test_emul2.py::TestEmul2Advisory
```

**Read a frozen-score result.** The absolute drift of the score,
`|delta chi2|`, must be below 0.2. If the check fails, inspect these
items before replacing any reference:

- the frozen input;
- the reference score, `tests/frozen/reference_chi2.json`;
- the installed emulator weights;
- the likelihood settings.

**Read a repeatability result.** The scores `fresh-model chi2` and
`10th of 10 in a row` must agree within $`10^{-4}`$. If they do not,
rerun the reported pytest node (the `file::class::method` name of the
test) with the same thread settings. Then inspect the cached state that
the parameter changes in between leave behind.

## Scale-cut diagnostics <a name="fid_scale_cuts"></a>

A scale cut removes the data points that depend on wavenumbers outside
the trusted range of the matter-power model. Choosing one requires
knowing which wavenumbers each observable responds to. These diagnostics
compute that response; they describe the sensitivity of the measurement
and remove no survey bins.

**Shear.** At the frozen TATT cosmic-shear fiducial, the check computes
the response of a shear spectrum $`C_\ell`$ or correlation function
$`\xi_\pm(\theta)`$ to the matter power at each wavenumber, per
logarithmic wavenumber and normalized. The cumulative response is the
fraction of the absolute response below a chosen wavenumber.

The checks require finite responses, and cumulative responses that stay
between $`-10^{-6}`$ and 1.01; the margins allow for integration error
near the endpoints.

**Clustering.** The UV-fraction cut splits the power spectrum of each
lens bin at $`k_{\rm max}/D(z)`$ into a low-wavenumber (IR, infrared)
and a high-wavenumber (UV, ultraviolet) part. Here $`k_{\rm max}`$ is
the cut at $`z = 0`$, in $`h\,\mathrm{Mpc}^{-1}`$, and $`D(z)`$ is the
linear growth factor normalized at zero redshift.

The cut projects both parts into angular bins and keeps bins, from large
angles down, until the UV fraction reaches 5%. The test runs the cut
with three projection methods: Limber, FKEM and the low-rank SVD ([The
non-Limber checks](#survey_nonlimber)).

**Fourier shear and galaxy–shear.** A Fourier-space project applies the
same cut to its shear and galaxy–shear band powers: it splits each
spectrum at $`k_{\rm max}/D(z)`$ and, for each redshift pair, keeps
consecutive low-multipole bands until the fraction
$`|C_{\rm UV}|/(|C_{\rm IR}|+|C_{\rm UV}|)`$ reaches 5%. Its pytest
class `TestSsGsScaleCut` runs at the end of this section, under "Run the
Fourier cut"; the project guide says which of the other steps apply.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. This check measures no times, so the thread count does not
change its result.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the shear checks.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_scale_cut_diagnostics.py
```

- `test_dlnC_ss_dlnk` and `test_dlnxi_dlnk` require finite responses in
  Fourier and real space and compare single calculations with the
  matching batch entries.
- `test_rf_C_ss` and `test_rf_xi` check the cumulative responses.

For nonempty EE entries, the result at the largest cutoff must be at
least that at the smallest, within $`10^{-6}`$. The Fourier grid
includes $`\ell=3`$ and 10 to test the low-multipole integration branch.

**Step :three:**: Evaluate the frozen shear model and save the
shear-response figure, with an array file next to it.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_scale_cut_diagnostics.py \
  --plot projects/${COCOA_PROJECT:?}/chains/scale_cut_diagnostics/scale_cut_responses.png
```

By default the figure uses 497 logarithmically spaced wavenumbers
(`--samples`) plus the three wavenumbers of the pytest checks
($`k`$ = 0.05, 0.2 and 1 $`h/\mathrm{Mpc}`$).

**Step :four:**: Redraw from the arrays of Step :three: without
evaluating a model.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_scale_cut_diagnostics.py \
  --redraw projects/${COCOA_PROJECT:?}/chains/scale_cut_diagnostics/scale_cut_responses.png
```

**Step :five:**: Run the clustering cut with the Limber, FKEM and
low-rank SVD projections together.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

The output lists the residual $`w_{\rm IR}+w_{\rm UV}-w`$, the maximum
UV fraction and each lens bin's smallest kept angle. With the cut off,
the code must recover the unfiltered $`w(\theta)`$: exactly for Limber,
within the test tolerances for the non-Limber engines. A tighter cut
must keep a subset of a looser cut's angular bins, and restoring the
original settings must recover the initial data vector bit for bit.

**Step :six:**: (optional) In a project with the quadratic-bias study
([Low-rank clustering](#survey_lowrank)), recompute the UV fraction of
clustering at its fiducial in a new folder.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

FKEM and rank-16 SVD run at the study cap, with both early exits off.
For each cutoff $`k_{\rm cut}`$, the cut at $`z = 0`$ in
$`h\,\mathrm{Mpc}^{-1}`$ applied at $`k_{\rm cut}/D(z)`$, the native
code splits the signal into the IR and UV terms.

The figure plots the fraction $`|{\rm UV}|/(|{\rm IR}|+|{\rm UV}|)`$ of
the power and of the angular correlation at logarithmically spaced
cutoffs (`--samples`), with the survey mask fixed.

**Step :seven:**: (optional) Redraw from the saved arrays of Step :six:
without evaluating a model. After an end-to-end run, the study folder
is `chains/data_vector_tests/JOB_ID/tests/data_vector/figures/nonlimber_bias<cap>`,
with `<cap>` the study cap (replace the folder in the command below).

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --output projects/${COCOA_PROJECT:?}/chains/nonlimber_bias_study
```

**Run the Fourier cut.** In a Fourier-space project whose
`test_nonlimber.py` holds `TestSsGsScaleCut`, these steps use the
threads of Step :one: of this section.

**Step :one:**: Run the four Fourier checks.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py::TestSsGsScaleCut
```

- `test_shear`, `test_ggl_limber` and `test_ggl_fkem` require that the
  low- and high-wavenumber spectra add up to the unfiltered spectrum,
  that a tighter cut keeps a subset of the bands of a looser cut, and
  that the original data vector returns bit for bit.
- `test_shear_limber_reference` compares the low-wavenumber shear signal
  with an independent Limber integral.

**Step :two:**: Evaluate the three projected grids of cuts and save the
figure, with array files next to it.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --plot-scale-cuts projects/${COCOA_PROJECT:?}/chains/fourier_scale_cuts
```

**Step :three:**: Redraw from the arrays of Step :two: without
evaluating a model.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_nonlimber.py \
  --redraw-scale-cuts projects/${COCOA_PROJECT:?}/chains/fourier_scale_cuts
```

## HMCode2020 and EuclidEmulator2 <a name="fid_halofit_ee2"></a>

HMCode2020 and EuclidEmulator2 (EE2) are two prescriptions for the
nonlinear matter power, so the distance between their predictions is a
physical model difference, not a numerical error ([Nonlinear matter
power from HMCode2020 and
EuclidEmulator2](../README.md#dv_halofit_ee2)).

Test NL1 predicts cosmic shear and test NL2 the full data vector of the
joint probe, at the same cosmologies, with gravity-only HMCode2020, with
HMCode2020 and feedback at $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$, and
with EE2. Both tests score each HMCode prediction against the EE2
prediction on the selected mask.

The feedback comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. This check measures no times, so the thread count does not
change its result.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run cosmic shear and the joint probe with the frozen
survey mask.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The two files in `chains/nonlinear_comparison/frozen/` store
$`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. In an end-to-end run they go to `nonlinear_comparison/frozen/`
of the run folder. The option `--mask=ones` repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step :three:**: Redraw the prediction distances from the two saved
tables, in `chains/nonlinear_comparison/frozen` after Step :two:. After
an end-to-end run, the run folder `chains/data_vector_tests/JOB_ID/`
holds them in `nonlinear_comparison/frozen/` and a copy in
`tests/data_vector/figures/`; give either folder to `--redraw`.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_matter_power.py \
  --redraw projects/${COCOA_PROJECT:?}/chains/nonlinear_comparison/frozen
```

## The CFASTPT vs FASTPT comparison <a name="fid_fastpt"></a>

CFASTPT is the C implementation of FAST-PT, the code that computes the
one-loop perturbation-theory tables of TATT and of nonlinear galaxy
bias; FASTPT is the Python implementation ([The CFASTPT vs FAST-PT
sweep](../README.md#dv_fastpt) describes the sweep, the zero-baseline
construction and the `--high` and `--mask` options).

The sweep runs on cosmic shear, on the joint probe or 3×2pt (the project
guide says which), and on 2×2pt. In the sweep with clustering, the
frozen configuration fixes the one-loop bias amplitudes at zero, so the
sweep scores only the intrinsic-alignment tables, on the larger data
vector; in the 2×2pt sweep, it scores the TATT tables through
galaxy–galaxy lensing alone.

The saved comparison of the FAST-PT grids keeps the projection settings
fixed and varies the TATT parameters over points shared by both
implementations, with the frozen mask. It scores each FASTPT prediction
against CFASTPT, with the default grids and with refined grids.

The refined grids double the two grid boosts of the Python FAST-PT block
from 1 to 2: `accuracyboost`, the density of its output table, and
`internal_accuracyboost`, the density of its convolution grid. The test
requires every recorded distance to stay below $`\Delta\chi^2 = 0.2`$.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. This check measures no times, so the thread count does not
change its result.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Compare the two implementations at the default CAMB and
CosmoLike settings. Run the alternative that matches the file holding
the sweep; the project guide names it.

- In a project with `test_fastpt.py`:

  ```bash
  python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_fastpt.py
  ```

- In a project that runs the sweep from `test_matter_power.py`:

  ```bash
  python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_matter_power.py \
    -k TestCfastptVsFastptSweep
  ```

**Step :three:**: Repeat the comparison with the higher accuracy
settings. Run the same alternative as in Step :two:.

- In a project with `test_fastpt.py`:

  ```bash
  python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_fastpt.py --high=1
  ```

- In a project that runs the sweep from `test_matter_power.py`:

  ```bash
  python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_matter_power.py \
    -k TestCfastptVsFastptSweep --high=1
  ```

**Step :four:**: Redraw the committed comparison into
`chains/plot_fastpt_sweep/`. After an end-to-end run, the record is
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures/fastpt_grid_comparison.json`
(replace the first path in the command below).

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_accuracy_and_points.py \
  projects/${COCOA_PROJECT:?}/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/${COCOA_PROJECT:?}/chains/plot_fastpt_sweep/fastpt_grid_comparison.png
```

## The EE2 modification tests <a name="fid_ee2"></a>

Cocoa runs a modified EuclidEmulator2 build, which constructs the
emulator once, caches its data, evaluates in parallel and interpolates
bilinearly instead of bicubically. The change of interpolation is why
these tests compare the final shear prediction of that build with the
unmodified EE2 code.

The README of the modified build,
`external_modules/code/euclidemu2/README.md`, section "Cocoa
modifications to EuclidEmulator2", has the details ([The EE2
modification tests](../README.md#dv_ee2)). The tests pass when:

- the shear prediction distance stays below $`\Delta\chi^2 = 0.2`$ at
  every cosmology;
- the fiducial gives the same result on its own and after nine other
  cosmologies.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread. The comparison with the unmodified code times EE2 at its own
thread counts.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the EE2 checks of pytest.

```bash
python -m pytest -s -v projects/${COCOA_PROJECT:?}/tests/data_vector/test_matter_power.py -k TestEE2
```

`-k TestEE2` selects the EE2 test class of the project. Its
repeated-evaluation check evaluates the fiducial on its own and again
after nine other evaluations. In some projects the class also holds the
comparison with the unmodified EE2 code: it prints the ten shear
prediction distances and their maximum, and pytest skips it if the local
checkout lacks commit `ff59f66` of the unmodified code. Every project
runs that comparison as a script in Step :three:.

**Step :three:**: Repeat the matched comparison in a new folder.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_matter_power.py \
  --ee2-benchmark projects/${COCOA_PROJECT:?}/chains/ee2_benchmark
```

**Step :four:**: Redraw without evaluating cosmologies, from the saved
vectors and record of Step :three:.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_matter_power.py --redraw-ee2 projects/${COCOA_PROJECT:?}/chains/ee2_benchmark
```

**Step :five:**: (optional) On a compute allocation, check how the EE2
boost uses its CPUs. The diagnostic replays the ten saved cosmologies
at several thread counts, checks that the boost does not change and
reports how many CPUs the boost calls use. It needs neither CAMB nor a
new survey run.

```bash
python external_modules/code/cosmolike_core/shared_test_units/diagnose_ee2_threads.py --project ${COCOA_PROJECT:?}
```

`--project` reads the published record in
`tests/data_vector/figures/ee2_modifications/`. To replay your own run,
pass the Step :three: folder instead. Add `--mpi` to check every MPI
rank and its worker at `OMP_NUM_THREADS` threads.

# Covariance tests <a name="covariance"></a>

A predicted data vector gives the mean signal in each bin. The covariance
gives how much the measurements fluctuate together. A small error in the
correlation of two bins matters when their difference is measured
precisely. The data-vector checks above measure errors in the mean; the
covariance tests measure how numerical errors in the covariance change
the constraints on cosmological parameters. Each project's
`tests/covariance/README.md` gives its survey facts and its results.

The covariance is the sum of three terms:

- **G**, the Gaussian term: fluctuations set by the two-point spectra of
  pairs of fields, including galaxy shot noise and galaxy shape noise;
- **SSC**, the super-sample covariance: fluctuations of the background
  density on scales larger than the survey footprint, which change every
  structure measured inside it;
- **cNG**, the connected non-Gaussian term: correlations of four fields
  that cannot be reduced to products of pairs.

The core guide's [Covariance calculations](../README.md#covariance)
derives the three terms. The tests have two parts:

1. The **component tests** check single terms on small test surveys
   against a physical identity or an independent calculation
   ([Table 12](#cov_checks)).
2. The **forecast comparison** builds five covariances of the full
   survey and measures how much each changes a Fisher forecast and a
   goodness-of-fit test. The five are three numerical profiles (MCMC,
   Midpoint and Postprocessing) and two finer halo integrals added to
   Postprocessing. All five use one fixed set of data-vector derivatives
   and the same simulated noise.

The forecast comparison is advisory: no accuracy threshold selects a
setting, and the run leaves the covariance used for inference unchanged.
`test_forecast.py` runs the shorter
[project forecast check](../README.md#cov_forecast_check) of the core
guide. Its [FAQ on usable covariances](../README.md#positivity) explains
why positivity alone does not establish convergence.

## Running the covariance tests <a name="cov_running"></a>

Assume Cocoa and the project were compiled with covariance support, the
Cocoa environment is active (`conda activate cocoa` and
`source start_cocoa.sh`) and the working directory is `cocoa/Cocoa`.
Each project's covariance test guide links its build instructions.
Without covariance support, pytest skips these tests.

**Step :one:**: Choose the project, the MPI ranks and the OpenMP threads
of each rank. The example uses ten cores.

- Linux

      export COCOA_PROJECT=lsst_y1
      export COCOA_RANKS=2 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export COCOA_RANKS=2 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

`COCOA_PROJECT` is the project's folder under `projects/`; no script
reads it. The commands below write the project path as
`projects/${COCOA_PROJECT:?}/...`, so bash stops with
`COCOA_PROJECT: parameter null or not set` when the export was skipped.

`COCOA_RANKS` sets the MPI ranks (2 when unset) and `OMP_NUM_THREADS` the
threads of each rank; the runner stops when `OMP_NUM_THREADS` is unset.
Every script below writes inside `projects/${COCOA_PROJECT}/chains/`;
this section starts those paths at `chains/`.

**Step :two:**: Check the installation and inputs without computing a
full covariance.

```bash
source projects/${COCOA_PROJECT:?}/tests/covariance/check_end_to_end.sh
```

The check tests the shell syntax of the run scripts, resolves the
settings of the five covariances, collects the tests and runs the FoM
unit tests. It sets its own threads (four OpenMP, one BLAS) and prints one
pass or fail line per check. Its logs go to
`chains/covariance_tests/check-<time>/logs/`.

**Step :three:**: Run one of the following.

- The component tests and the complete forecast comparison:

  ```bash
  source projects/${COCOA_PROJECT:?}/tests/covariance/run_end_to_end.sh
  ```

- Only the component tests and the small numerical checks:

  ```bash
  python -m pytest projects/${COCOA_PROJECT:?}/tests/covariance
  ```

The full run gives BLAS one thread per process and enables the slower
halo checks. To include those checks in the standalone pytest, run
`export COCOA_HALO_SLOW=1` before it.

**Table 11.** The steps of the full run, in order.

| Stage | Step | What it does |
| --- | --- | --- |
| 0 | `worker_preflight` | Checks the cores of each MPI rank and the OpenMP threads of a fresh worker. |
| 0 | `settings` | Resolves the numerical settings of the five covariances and checks them against their source records. |
| 0 | `pytest` | Runs the component tests. |
| 1 | `derivatives` | Computes the five-point data-vector derivatives once, on every rank. |
| 2 | `matrix_preflight` | Checks the cores of the matrix ranks. |
| 2 | `matrices` | Builds the five covariances, at most one rank per covariance. |
| 2 | `fourier_caps` | Scans the non-Limber cap of the Gaussian term, in projects whose guide describes this scan. |
| 3 | `compare` | Computes the forecasts and the goodness-of-fit statistics of every covariance and the changes between them. |

The quick check of Step 2 computes no derivative and no matrix. In the
full run the matrix ranks build their covariances at the same time, so
the recorded times give the cost under that allocation. Measure the cost
of one production covariance separately, on a quiet machine.

## Holding the data-vector derivatives fixed <a name="cov_derivatives"></a>

The run computes the derivative matrix $`J`$ once. Column $`i`$ of $`J`$
is the change of the mean data vector for a small change of parameter
$`i`$, cosmological or nuisance. Every column uses the full five-point
stencil of [Checking a Fisher figure of merit](#fisher), at the project's
**Highest** Fisher settings with both non-Limber early exits off. The
run does not reuse the column subset that the data-vector FoM check
refines.

The run saves the columns, parameter names, retained rows,
finite-difference steps and Gaussian prior widths in
`derivatives/fisher.npz`. Every covariance meets the same derivatives, so
a change between two covariances comes from the covariance alone.

The derivatives and the covariance keep their own fiducials: the
derivatives use the project's data-vector benchmark and the production
covariance uses its own cosmology. Judge numerical accuracy by the
**relative** FoM changes. The absolute FoMs mix two fiducials and are not
a survey forecast.

## The three profiles and the halo refinements <a name="cov_profiles"></a>

The profiles take their names from the project's data-vector settings:

- **MCMC**: the numerical settings of the project's MCMC yaml;
- **Postprocessing**: the more accurate endpoint that the project's
  data-vector record defines (its guide names the record);
- **Midpoint**: an intermediate numerical experiment, with no data-vector
  accuracy measurement of its own.

The project's profile reader, `tests/covariance/accuracy_profiles.py`,
builds the three profiles and checks the hashes of the records it reads.
Table 1 of the project guide lists the settings. They act on these
controls, from the CosmoLike part to the CAMB part of the table:

- the **Gaussian radial rule** `integration_accuracy_limber`: 128, 256 or
  512 Gauss–Legendre nodes per radial panel;
- the **shared core table factor** `core_accuracyboost` of CosmoLike's
  interpolation tables;
- the **signal cutoff** `ell_max`;
- the **non-Limber correction**: the last corrected multipole
  `nonlimber_lmax` and the FFTLog distance samples;
- **CAMB**: `AccuracyBoost`, `k_per_logint` and the input `kmax`.

The covariance uses **one radial rule for every pair of fields**. With
common positive weights and nonnegative power, the Limber field matrix is
a sum of weighted outer products, so every linear combination of fields
keeps a nonnegative variance. The likelihood's separate shear,
galaxy–shear and clustering quadrature multipliers have no covariance
counterpart.

The global covariance `accuracy_boost` stays at 1: raising it would also
change the survey mask cutoff, the power interpolation and the response
step. When a profile changes the signal cutoff, the non-Gaussian grid
keeps its production spacing in log multipole and gains or loses whole
cells. The covariance uses its own FFTLog grid and distance limits, and
its non-Limber correction runs to the last corrected multipole without
the likelihood's early exits.

CAMB computes the power spectrum up to the larger of its input `kmax` and
the product of `kmax_boltzmann` and the data-vector table boost
`accuracyboost`. Each run reads back from CAMB the transfer range,
sampling, lensing accuracy, neutrino content and nonlinear prescription,
and checks them. The effective range is applied once.

**Halo refinements.** The three profiles use 96 halo nodes, so their
agreement says little about the error of the integrals over halo mass.
Two more covariances repeat Postprocessing with only
`integration_accuracy_halo` raised: `halo_128` (level 1, 128 nodes) and
`halo_256` (level 2, 256 nodes).

This control refines together the radial projections of SSC and cNG, the
halo-mass integrals and the tree-level angular integral. The Gaussian
Limber rule stays at 512 nodes per panel, the angular bins or Fourier
bands keep their 96-node rule, and CAMB, the non-Limber grid and the
survey inputs stay fixed. The Gaussian matrices must agree entry by
entry.

Read the change from Postprocessing to `halo_256` as the error of the
production halo rule, and the change from `halo_128` to `halo_256` as a
sign of whether refining further still moves the forecast. With these
two, the change from Postprocessing to `halo_128` shows whether the
changes are monotonic. The test reports all three and chooses no level.

## Checking the covariance before solving <a name="cov_prechecks"></a>

Before any forecast the test checks the rows and the values of each
covariance:

1. It compares the pair identities and the angular bins or Fourier bands
   of the covariance rows with the likelihood's mask.
2. It applies the same retained indices to both axes of every component.
3. It requires G, SSC and cNG to be finite and symmetric, and their sum
   to reproduce the total.
4. It requires a Cholesky factorization of the full total and of the
   retained submatrix, each scaled to unit diagonal.

A negative mode in cNG alone can be physical. A nonpositive mode in the
total stops the test. The test clips no eigenvalue and adds no diagonal
term to make the solve succeed; the core guide's
[FAQ on usable covariances](../README.md#positivity) explains why.

## Reading the FoM comparison <a name="cov_fom"></a>

Write $`C`$ for the retained covariance, $`J`$ for the fixed derivative
matrix and $`P`$ for the precision of the Gaussian priors. The
calculation solves $`CX=J`$, which gives $`X=C^{-1}J`$ without forming
the inverse, and builds the Fisher matrix $`F`$ and the figure of merit
(FoM) of a parameter pair $`(a,b)`$:

```math
F = J^\mathsf{T} X + P, \qquad
\mathrm{FoM}(a,b) = \frac{1}{\sqrt{\det[(F^{-1})_{a,b}]}} .
```

$`(F^{-1})_{a,b}`$ is the 2×2 block of $`F^{-1}`$ in the rows and columns
of $`a`$ and $`b`$. Taking the block **after** the inversion marginalizes
over the other parameters: they vary freely. Inverting only the 2×2 block
of $`F`$ would hold the other parameters fixed (conditioning) and give a
smaller ellipse. A smaller ellipse gives a larger FoM.

The comparison reports three FoMs:

- the dark-energy pair $`(w_0,w_a)`$;
- the amplitude–matter pair $`(10^9A_s,\Omega_m)`$ with dark energy free;
- the same pair in ΛCDM: the two dark-energy rows and columns leave $`F`$
  before the inversion.

For two covariances A and B the signed percentage change is
$`100\,(\mathrm{FoM}_B/\mathrm{FoM}_A-1)`$, where 100 converts to
percent. A positive change means a smaller forecast ellipse with B. The
same area can describe different ellipse shapes, so the record also gives
the change of each marginalized error, $`100\,(\sigma_B/\sigma_A-1)`$,
and the two variance ratios along the principal directions of the change.
A ratio of one means an unchanged variance in that direction.

The comparison covers six pairs: MCMC to Midpoint, MCMC to
Postprocessing, Midpoint to Postprocessing, Postprocessing to `halo_128`,
`halo_128` to `halo_256` and Postprocessing to `halo_256`.

## The goodness-of-fit comparison <a name="cov_gof"></a>

The run draws Gaussian residuals $`r`$ from the retained Postprocessing
covariance with a fixed seed; `convergence.json` records the count and the
seed. Every candidate covariance $`C`$ scores the same residuals:

```math
\chi^2 = r^{\mathsf T} C^{-1} r .
```

The cosmology is known and held fixed, and no parameter is fitted to the
residuals, so the reference $`\chi^2`$ distribution has one degree of
freedom per retained row. The probability to exceed (PTE) is the fraction
of that distribution above the observed $`\chi^2`$. Under the generating
covariance the PTE is uniform. A covariance that understates the scatter
gives larger $`\chi^2`$ values and smaller PTEs; one that overstates it
gives the opposite.

The report counts the mocks with a PTE below 0.05 and below 0.01, and the
mocks whose verdict changes between the two covariances of a pair. These
shares describe the mocks. They do not decide whether the code passes.

**Component replacements.** A change of G and a change of SSC can cancel
in the total. To look for this, the comparison replaces one term of
Postprocessing by the same term of another covariance: G, SSC or cNG of
MCMC and of Midpoint, and SSC or cNG of each halo refinement (their G is
already identical).

Each replacement reuses the saved arrays, derivatives and noise. If a
mixed total is not positive definite, the record says why that
replacement has no result. All five computed totals must still pass the
matrix checks. A replacement that changes the FoM much more than the
whole matrix does shows that the changes of the components cancel.

## Which errors can the component tests catch? <a name="cov_checks"></a>

The component tests use small cases in which a physical identity, a
single option or an independent answer can be checked. The shared
independent calculations are in
[covariance_suites/reference.py](covariance_suites/reference.py), which
imports no compiled interface.

Several kernel tests use the artificial two-bin surveys of
`survey_inputs.py` and `halo_inputs.py`, which isolate single terms.
Each project keeps the files of Table 12 in its `tests/covariance/`
folder; its guide lists the tests it adds.

**Table 12.** The component test files: each row pairs a wrong result with
the comparison that catches it.

| If the result looks wrong | What the test compares | Test file |
| --- | --- | --- |
| Changing a Gaussian setting shifts the halo terms | Separate Limber and halo refinements, including low multipoles and thread agreement | `test_gaussian_limber.py` |
| A factor of two or a noise term appears twice | Gaussian field pairings, shape and shot noise, integer multipole weights and white-noise limits | `test_covariance_primitives.py` |
| A broad angular bin changes at high multipoles | Full-sky bin averages against polynomial identities and an independent antiderivative | `test_covariance_operators.py` |
| Changing the mask changes the noise unexpectedly | Full-sky and circular footprints, pair area and mask resolution | `test_covariance_mask.py` |
| The lowest multipoles disagree | FFTLog transforms against analytic integrals | `test_covariance_fftlog.py` |
| The lowest multipoles disagree | All-pairs non-Limber spectra against direct spherical-Bessel sums | `test_covariance_nonlimber.py` |
| Switching the alignment model changes an unrelated term | The TATT limit at zero tidal torquing, B-mode signs, and invariance of SSC and cNG under Gaussian-only changes | `test_covariance_ia.py` |
| A low-mass cutoff moves the prediction | Independently summed halo integrals | `test_covariance_halo.py` |
| A low-mass cutoff moves the prediction | The low-mass extrapolation of the mass-weighted bias integral against a deeper finite integral | `test_wynn_cosmologies.py` |
| A connected term has the wrong sign or units | Perturbative diagrams, exchanges of the two pairs and high-precision angular integrals | `test_covariance_perturbation.py` |
| Off-diagonal correlations disappear | Footprint harmonics, background-density responses, mean subtraction and correlated redshift slices | `test_covariance_ssc.py` |
| Moving between real and Fourier space changes the row order | Dense sums, band rebinning on both axes, packed input and scale cuts applied to the same rows of each component | `test_covariance_survey.py` |
| Repeating a call changes the answer | Ownership of input and returned arrays, nested interpolation nodes and results across thread counts | `test_covariance_wrappers.py` |
| A command-line setting seems to be ignored | Explicit YAML overrides, independent grid controls, Gaussian choices, and rejection of unsupported physics and misspelled options | `test_command_line.py` |
| A notebook helper or plot gives a wrong value | The covariance functions and plots of the covariance notebook against direct NumPy sums, analytic polynomials and explicit Wick contractions | `test_notebook_tools.py` |
| The project's covariance adapter builds a wrong survey | The [project forecast check](../README.md#cov_forecast_check): layout lengths, refinement, components, threads, positivity and the saved archive | `test_forecast.py` |
| A retained likelihood row lacks a covariance measurement | The project's likelihood mask, excluded galaxy–shear pairs and row identities | `test_fom_mask.py` |
| An apparently stable FoM hides a bad calculation | Permuted labels, wrong totals, indefinite covariances, incorrect marginalization and a change visible only after joint refinement | `test_fom_accuracy.py` |

## Reading a run and resuming it <a name="cov_records"></a>

The runner prints the folder of each run,
`chains/covariance_tests/<run>`. The folder name is
the Slurm job number or, outside Slurm, the start month, day, hour and
minute. The run writes only inside this folder, with its own copy of
the test yamls, so the covariance file that the likelihood reads stays
unchanged.

**Table 13.** The records of a run: each row names one file or folder
inside the run folder and what to look for in it.

| Record inside the run | What to look for |
| --- | --- |
| `summary.txt` | The project and core commits, then one line per step: stage, step, status and elapsed seconds. Status 0 means success. |
| `progress.txt` | One line when a step starts (`<step> 0`) and one when it passes (`<step> 1`). |
| `logs/<step>.log` | Complete output, including the failing test and assertion. |
| `plan.json` | The derivative setting, input hashes and resolved grids for all five matrices. |
| `derivatives/fisher.npz` | The fixed derivative matrix, parameter names, finite-difference steps and prior widths. |
| `derivatives/inputs.json` | The parameter center, native controls, retained rows and derivative archive digest. |
| `matrices/` | G, SSC, cNG, total, coordinates and controls for each covariance. |
| `convergence.tsv` and `convergence.md` | FoMs, mean $`\chi^2`$, PTE fractions and separate setup and construction times. |
| `convergence.json` | Signed changes and variance ratios for the six pairs, the paired noise tests and the ten component replacements. |

An interrupted run continues in its own folder. A step whose last line in
`progress.txt` ends in `1` is done. The runner skips a finished pytest
step. The derivative and matrix steps reuse their saved work after
checking the plan, the input hashes (dataset and mask included) and the
contents of each saved matrix. A changed plan needs a fresh run.

**Step :one:**: Choose the project, the MPI ranks and the OpenMP threads
of each rank.

- Linux

      export COCOA_PROJECT=lsst_y1
      export COCOA_RANKS=2 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export COCOA_RANKS=2 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
          OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Resume the run, with the printed run folder in place of
`RUN_FOLDER`.

```bash
source projects/${COCOA_PROJECT:?}/tests/covariance/run_end_to_end.sh --resume RUN_FOLDER
```

# The n(z) reconstruction study <a name="nz_reconstruction"></a>

Optional studies explore how numerical settings and modeling choices
affect predictions. They can be expensive, so every survey runs them
separately from its routine tests, through the scripts in its
`tests/studies/` folder.

This section is the shared explanation of the n(z) reconstruction
study. Each survey's `tests/studies/README.md` records only that
survey's measured distances, areas, deviations and saved records.

The study compares the original cubic reconstruction of the redshift
histograms with fixed 3-, 5- and 7-point Akima reconstructions of the
same histograms (Akima: a local cubic interpolation that limits
overshoot). Separately, it compares the original reconstruction at
default and refined accuracy.

## Four reconstructions of the same histogram <a name="nz_reconstructions"></a>

`photoz_histogram_akima: 0` is the default: a curve through the
original bin centres, followed by a natural cubic on a uniform lookup
grid. With `photoz_histogram_akima: 1`, choose
`photoz_histogram_akima_factor: 3`, `5` or `7`. These odd factors
retain the centre of each uniform input bin. Irregular input cells are
remapped with overlap-weighted cell averages. Akima then smooths the
transitions between those prepared cells.

The **preparation factor is fixed independently of accuracy**. Raising
the lookup accuracy subdivides the same Akima polynomial algebraically;
it does not refit or sharpen the curve. Both reconstructions use
uniform-grid lookup.

![Original, 3-, 5- and 7-point preparation on an illustrative histogram](../cosmolike/figures/histogram_original_cubic_vs_three_five_seven_akima.png)

**Figure 1.** The original cubic and the 3-, 5- and 7-point Akima
preparations of the same toy histogram; the lower row closes in on one
edge.

Figure 1 shows a **toy histogram**, generated by
[`plot_nz_akima_preparation.py`](plot_nz_akima_preparation.py).
Its coordinate is in original histogram-bin widths, not redshift.

- The upper row shows the whole prescribed histogram.
- The lower row fixes the edge at coordinate 3 and the range 2.45–3.55,
  which includes both neighbouring cell centres, 2.5 and 3.5.

Each row uses the same axes across all four columns, so the three
smoothing widths are directly comparable. The figure does not use the
survey-dependent selection rule of [The survey figure](#nz_figure).

Table 14 gives the positions of the preparation points, as fractions
of each original bin width measured from its left edge.

**Table 14.** The preparation-point positions of each Akima factor:
each row names one factor and the positions of its points within one
original bin.

| Preparation factor | Point positions within each bin |
|---|---|
| 3 | 1/6, 1/2, 5/6 |
| 5 | 1/10, 3/10, 1/2, 7/10, 9/10 |
| 7 | 1/14, 3/14, 5/14, 1/2, 9/14, 11/14, 13/14 |

All three factors retain the original bin centre. More points narrow
the smoothed edge; all three Akima curves still redistribute
probability between bins.

## Model-vector distances <a name="nz_distances"></a>

The four reconstructions use the same stored NLA example point,
histogram files, mask and supplied covariance. They run at the study
settings `accuracyboost: 5` and `integration_accuracy: 7`: 8,192 nodes
per Limber panel, with every quadrature rule capped at 8,192, including
the source/lens mean-redshift rules. These study settings are expensive
on purpose; they are not likelihood defaults.

The distance between two predicted data vectors $`d_a`$ and $`d_b`$ is

```math
\Delta\chi^2 = (d_b-d_a)^{\mathsf T} C^{-1} (d_b-d_a).
```

Here $`C`$ is the supplied survey covariance. This distance measures
the change in predictions; it is not the change in goodness of fit to
observed data. The study judges practical numerical stability against
$`\Delta\chi^2 = 0.2`$; it does not require an exact continuum limit.

Smaller distances between the 5- and 7-point reconstructions indicate
stability of the sequence at the tested point. They do not prove that
Akima is physically more accurate or that every cosmology has
converged. Covariance construction with an Akima kernel requires its
own numerical checks. Surveys without a physical covariance (an
identity metric) have no statistical distance.

A second comparison changes only `accuracyboost` and
`integration_accuracy`. It compares the original reconstruction at the
likelihood YAML defaults with the refined study settings: numerical
accuracy alone, without changing the histogram interpretation.

## Area accounting <a name="nz_areas"></a>

At zero photo-z shift and unit stretch, the study integrates each
compiled curve over every original histogram cell, splitting at all
polynomial knots. Independent two- and four-point Gauss rules agree to
$`2\times10^{-13}`$ absolute per cell. The redistributed fraction,
expressed as a percentage, is

```math
R = 100 \times \frac{1}{2} \sum_i \left| \frac{q_i}{\sum_j q_j} - p_i \right|.
```

- $`p_i`$: normalized input probability in histogram cell $`i`$.
- $`q_i`$: integral of the reconstructed curve over that same cell.

Multiplying by 100 converts the fraction to percent, while multiplying
by $`1/2`$ avoids counting the same transfer twice: once as a loss and
once as a gain. Moving 10% from one bin to another gives an
absolute-change sum of $`0.10 + 0.10 = 0.20`$, so
$`100 \times \frac{1}{2} \times 0.20 = 10`$, meaning 10% redistributed.

For one source or lens distribution, use the redshift bins of the input
histogram file:

- The denominator $`\sum_j q_j`$ adds the reconstructed curve's area in
  every input bin. Dividing $`q_i`$ by this total gives the
  reconstructed fraction of probability in bin $`i`$.
- The outer sum $`\sum_i`$ compares that fraction with the input
  probability $`p_i`$ in the same bin, takes the absolute difference,
  and adds these differences over all input bins.

These are the original redshift bins, not the finer cells introduced by
upsampling or the different tomographic source/lens distributions. Each
tomographic distribution gets its own value of $`R`$. Normalizing
$`q_i`$ separates redistribution from the total-area change reported in
each survey's table; it only affects this diagnostic.

Akima preserves total area for these uniform-bin constructions while
moving probability between cells. This need not hold for irregular
bins. Both reconstructions retain signed input values without clipping
or area corrections.

## The survey figure <a name="nz_figure"></a>

The script `tests/studies/study_nz_reconstruction.py` of each survey
measures the four reconstructions, then calls
[plot_nz_reconstruction.py](../cosmolike_notebook_utils/plot_nz_reconstruction.py)
of the notebook utilities. The plotter reads the recorded C-reader
curves and writes `reconstructions.png`.

**How the panels are constructed.** The left close-up follows the same
rule for every project:

1. Among all source/lens distributions, select the one with the largest
   probability redistribution under the **original cubic**. This selection
   does not depend on which Akima curve differs most.
2. Divide each input cell's normalized probability by its width to obtain
   histogram heights, then find the largest absolute jump between adjacent
   heights. This chooses an interior **bin edge**, not a bin centre.
3. Show two input cells before that edge and three after it, clipping the
   window to the supplied histogram bounds. Exact ties use the first
   distribution or edge in the saved order.
4. Overlay the saved compiled-reader samples for all four reconstructions
   on that same window. No spline is fitted again for display. The vertical
   range includes the histogram and all four curves, including negative
   ringing or boundary cutoffs, with a small margin.

The right panel includes **every** source/lens distribution,
independently of the close-up selection. Its bars show movement of
normalized probability between original cells; total-area changes are
reported separately in each survey study README.

When the selected edge lies near the end of the histogram, the clipped
window can show where the original curve stops, at the last cell
centre. The rule treats every survey the same way.

## Running the n(z) reconstruction study <a name="nz_reconstruction_running"></a>

Assume the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`.

**Step :one:**: Choose the project, eight OpenMP threads and one BLAS
thread. The study measures no times.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run one of these alternatives.

- Script, with the records in a folder below `chains/`

      python projects/${COCOA_PROJECT:?}/tests/studies/study_nz_reconstruction.py \
        --output projects/${COCOA_PROJECT:?}/chains/nz_reconstruction

- Pytest, with the records in a new `pytest-*` folder below
  `chains/nz_reconstruction/`, which the run prints at completion

      python -m pytest -v -s projects/${COCOA_PROJECT:?}/tests/studies/study_nz_reconstruction.py

The study computes all four reconstructions, compares the default and
refined settings, measures cell areas and draws the figure. It writes
its records (comparison, defaults, refined, probability, and their
adjacent NPZ arrays) and `reconstructions.png` to the output folder.
The survey's `tests/studies/results/` folder holds the published copies;
a run does not change it.

The options of the script:

- `--output`: the folder of the records, below `chains/`; the default
  is `chains/nz_reconstruction/`. The run stops rather than replace a
  record already in the folder, so give a second run a new folder.
- `--part defaults`, `--part refined`, `--part compare` or
  `--part plot`: run one stage. The default, `--part all`, runs all
  four in that order.
- `--boost` and `--integration-accuracy`: change the numerical accuracy
  of the refined stage. The preparation factors stay 3, 5 and 7.

**Step :three:**: (optional) Redraw the figure from saved records
(`probability.json` and `probability.npz`), without a cosmology
calculation.

```bash
python external_modules/code/cosmolike_core/cosmolike_notebook_utils/plot_nz_reconstruction.py \
  projects/${COCOA_PROJECT:?}/chains/nz_reconstruction
```

The redraw writes `reconstructions.png` into the folder it reads. For
the published records in `tests/studies/results/`, it writes into
`chains/nz_reconstruction_redraw/` instead. `--output` names another
PNG file; keep it below `chains/`.

**Step :four:**: (optional) Redraw Figure 1, the toy histogram, with
its numerical checks. This needs no survey and no cosmology calculation.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_nz_akima_preparation.py \
  --output-directory projects/${COCOA_PROJECT:?}/chains/akima_illustration
```

The script writes the figure as PNG and PDF, and its checks as
`histogram_three_five_seven_checks.json`. The published copies are in
`cosmolike/figures/`.

# Finding the implementation <a name="files"></a>

A project's adapter, `tests/cocoa_test_utils.py`, binds the shared test
code to its survey and exposes the factories its tests use; LSST Y1's
example checks, for instance, come from `suites.py`. Table 15 lists the
modules that implement the checks and handle their saved outputs.
[Package entry point](__init__.py)

**Table 15.** The shared source files: each row names one file and the calculation to trace in it.

| Module | Open it to trace |
| --- | --- |
| [common.py](common.py) | Shared thread and tolerance settings, model evaluation and numerical reports. |
| [harness.py](harness.py) | The per-project configuration: frozen state, native workers and settings sequences. |
| [suites.py](suites.py) | Factories for the example, race, accuracy, matter-power and cache checks. |
| [small_suites.py](small_suites.py) | Factories for cache-transition, likelihood-mask, grid-refinement, EMUL2 provider, packed `.npy` covariance and `skip_unused_cb_power` checks. |
| [projection_suites.py](projection_suites.py) | Projection checks: photo-z, non-Limber spectra, scale cuts and per-observable quadrature. |
| [native_integration.py](native_integration.py) | Radial integration trials, reference predictions, MPI point assignments and selection on focused and broad draws. |
| [accuracy_and_grid.py](accuracy_and_grid.py) | Numerical-setting measurements at a fixed point against a common reference, the cost diagnostic (`test_accuracy.py diagnose`) included. |
| [cost_and_memory.py](cost_and_memory.py) | Per-rank memory estimates of the projection tables for several MPI rank counts ([FAQ: How much RAM should I allow for a data-vector run?](#memory)), and the refinement half of the cost diagnostic: `refine` rescores a saved diagnosis against finer native quadrature, and `measure_accuracy_only` saves an untimed target vector. |
| [nonlimber_bias.py](nonlimber_bias.py) | The quadratic-bias study: FKEM and SVD clustering with freely varying quadratic galaxy bias. |
| [nonlimber_checks.py](nonlimber_checks.py) | Non-Limber projection comparisons, the joint refinement against stricter non-Limber and integration settings included. |
| [nonlimber_scans.py](nonlimber_scans.py) | The non-Limber scans: `lmax_nonlimber` and the early exits, the reference convergence, the radial grid density and Limber at every multipole. |
| [fourier_scans.py](fourier_scans.py) | The scan of the non-Limber cap in Fourier space, scored on the data vector and on the covariance. |
| [run_joint_refinement.sh](run_joint_refinement.sh) | The sourced step that runs the joint refinement after the last selection of stage 2 and checks a saved result before reusing it. |
| [nmodels.py](nmodels.py) | The points of the N-random-models check: drawing, restoring and verifying the broad and focused points. |
| [survey_driver.py](survey_driver.py) | A survey's numerical accuracy checks, from the drawn points to the saved scores and reference predictions. |
| [survey_points_and_blocks.py](survey_points_and_blocks.py) | Joint survey points drawn from a saved Fisher forecast, the data-vector block each setting changes, and the live projection-grid checks. |
| [survey_reporting.py](survey_reporting.py) | Selected settings written into the run folder's working yaml copies, and the accuracy and cost reports of a survey run. |
| [verify_survey_draws.sh](verify_survey_draws.sh) | The sourced check that stops a resumed run when its saved survey points no longer match the current joint Fisher matrix. |
| [w0wa_accuracy.py](w0wa_accuracy.py) | The w0wa checks: the candidate settings, the evaluation at fixed w0wa points and the records of their inputs. |
| [w0wa_scoring.py](w0wa_scoring.py) | Distributing and scoring the w0wa calculations over MPI ranks, with CAMB shared within compatible integration trials. |
| [plot_nz_akima_preparation.py](plot_nz_akima_preparation.py) | Figure 1 of the n(z) study: the original cubic and the Akima preparations of a toy histogram, checked against the GSL Akima interpolation. |
| [redshift_checks.py](redshift_checks.py) | Redshift-distribution checks: histogram and Akima reconstructions (Akima: a local cubic interpolation that limits overshoot) and the restoration of the native redshift tables. |
| [fisher.py](fisher.py) | Derivatives, baseline Fisher information, noise estimates and bounded samples. |
| [emulator.py](emulator.py) | The hybrid-emulator comparison (E5): matched theory predictions, reference archives and FoM stage selection. |
| [emulator_inputs_and_ee2.py](emulator_inputs_and_ee2.py) | The inputs of the hybrid-emulator comparison (priors, test box and support caps) and the EE2 implementation comparisons. |
| [diagnose_ee2_threads.py](diagnose_ee2_threads.py) | The EE2 thread diagnostic: saved EE2 cosmologies replayed at several thread counts, with the CPU use of each ([The EE2 modification tests](#fid_ee2)). |
| [covariance_suites/](covariance_suites/__init__.py) | The covariance checks, bound to each survey's compiled interface, and in [reference.py](covariance_suites/reference.py) the independent NumPy calculations they compare against. |
| [covariance_fom_and_checks.py](covariance_fom_and_checks.py) | Covariance forecasts: FoMs with fixed data-vector derivatives, paired noise tests, component replacements and checks against false FoM plateaus. |
| [covariance_check.sh](covariance_check.sh) | The sourced stage that runs a project's covariance unit checks and collects their logs. |
| [covariance_run.sh](covariance_run.sh) | The sourced stages that run a project's covariance forecast steps under MPI with resumable progress. |
| [figures.py](figures.py) | The shared figures of the data-vector checks: photo-z and accuracy comparisons, test points and shear responses. |
| [plot_accuracy_and_points.py](plot_accuracy_and_points.py) | Saved accuracy results drawn over the sampled parameter planes, and the CFASTPT versus FAST-PT distances. |
| [plot_style.py](plot_style.py) | The matplotlib defaults of the test figures. |
| [baseline_yamls.py](baseline_yamls.py) | Checks baseline yamls against examples and likelihood defaults, including optional CAMB nonlinear solver tolerances. |
| [freeze.py](freeze.py) | Frozen survey inputs and their consistency checks. |
| [readme_tables_dv.py](readme_tables_dv.py) | Non-Limber study tables built from saved records and study settings. |
| [update_shared_readme.py](update_shared_readme.py) | Refresh the generated tables in this guide from committed records. |
| [reference_store.py](reference_store.py) | Stored reference vectors and their reuse when the key matches ([FAQ: What are the stored references and receipts?](#reference_store)). |
| [readme_results.py](readme_results.py) | Run-record readers and number formats, such as the $`\Delta\chi^2`$ notation of printed reports and tables. |
| [readme_tables_w0wa_native.py](readme_tables_w0wa_native.py) | The w0wa and native integration tables, such as the one `cost_diagnostic_table.py` prints from the record of the postprocessing search. |
| [worker_process.py](worker_process.py) | Worker processes kept on the CPUs of their MPI rank, the preflight of cores and OpenMP teams, and the schedule of the fiducial checks. |
| [worker_loop.c](worker_loop.c) | The Linux OpenMP placement probe that `worker_process.py --preflight` compiles and loads. |
| [terminal_output.py](terminal_output.py) | Short step reports printed after `tee` has saved the full command output. |

# Checking the shared code itself <a name="core_tests"></a>

Survey tests import the [shared factories and the project
configuration](#project) and call them during project pytest runs. The
standalone checks below have their own entry points. Running a project’s
tests does not launch these checks. The commands assume the activated
Cocoa environment (`source start_cocoa.sh`) and start in `cocoa/Cocoa`.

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

**Table 16.** The unit tests of the shared code: each row names one test module and what it exercises. The pytest command above collects every row.

| Test module | What it exercises |
| --- | --- |
| [test_reference_and_output.py](tests/test_reference_and_output.py) | Preservation of declared physical settings when writing a reference configuration. Check earlier runs, changed settings, forced recomputation and damaged files. When a stored reference is reused or computed again: each key part, the one-row check of other sources, Git LFS (large-file storage) pointers, changed numbers and atomic writes. The baseline YAML summary and file-level failures with temporary files. The terminal view that summarizes advisory EMUL2 versus CAMB comparisons. Regression checks for human-readable test output and the full step log. The setting tables of the quadratic-bias study and the endpoint test, compared cell by cell with the constants of the shared code, without a model. |
| [test_emulator_and_native.py](tests/test_emulator_and_native.py) | Hybrid-theory selection, sampler outputs and checkpoint handling. Eligibility of sampled cosmologies and the accuracy settings used to evaluate them. Check MPI assignment, common warm-ups and ordering with one, two and 18 ranks. Native integration trials assigned across MPI ranks. The focused native selection summary from selected score arrays. The integration imports used by existing survey test scripts. Allocation sizes for the Limber, FKEM and SVD paths. |
| [test_workers_and_distribution.py](tests/test_workers_and_distribution.py) | No test driver or script launches the Conda interpreter (`$CONDA_PREFIX/bin/python`) instead of the `.local` virtual environment's `python`. Thread settings in fresh Python processes and serial access to independent utilities. Complete timing records and collective root failures without model builds. Rank-sized EE2 timing labels and records without running the emulator. MPI job boundaries without constructing cosmological models. Order, completeness and setup ownership in the MPI accuracy checks. Per-node budgets, lens parameters, band centers and simultaneous allocations. Wrong worker placement, separate probe files on resume and failed builds. Worker launches preserving rank affinity and subprocess behavior. Subprocess creation kept in one place so new tests inherit rank affinity. |
| [test_fisher_and_nonlimber.py](tests/test_fisher_and_nonlimber.py) | Bias-study MPI placement with small, deterministic model stand-ins. FAST-PT MPI assembly and record ownership with synthetic sweeps. Work distribution and numerical order of the MPI Fisher refinements. Fisher window handling under pytest and under `mpirun`. Joint settings, boundary points and split scores without a model. Reject incomplete or mismatched joint records before publication. Check that the final settings reach the joint step before Stage 4. |
| [test_covariance_and_fourier.py](tests/test_covariance_and_fourier.py) | Covariance convergence records without evaluating a cosmological model. Profile selection, shared derivative inputs and saved forecast reports. Applied CAMB controls and transfer ranges. Paired noise and component substitutions with small covariances. Covariance forecasts with small analytic Gaussian models. |
| [test_survey_pipeline.py](tests/test_survey_pipeline.py) | Independent project settings and missing declarations. Native block checks with small deterministic masked vectors. Live projection trials with a deterministic in-memory survey. Paired survey table arithmetic and score reconciliation without models. Survey accuracy decisions with fixed synthetic records and no model runs. Diagnostic control coverage and fixed-point scoring without model runs. The saved survey accuracy figure rendered from synthetic point records. Joint Fisher and prior draws without a likelihood evaluation. Independent grid decisions and fixed-CAMB native postprocessing trials. |

**Step :four:**: To check native FFT lengths, run the standalone driver
with the Cocoa compiler, GSL and FFTW available.

```bash
python shared_test_units/tests/native_checks/fft_parity_check/check_fft_parity.py
```

Some FFTLog and FAST-PT kernels split the transform at its midpoint and
require an even length. The driver builds two small C programs against
the current sources. The first compares the selected lengths with
independently enumerated admissible sizes. The second calls the FAST-PT
`J_abl` kernel and checks bitwise agreement across repeated calls and
fresh processes at one and four OpenMP threads.

The requested length 242 illustrates the problem. The next two
admissible sizes are 243 and 245, while the smallest suitable even size
is 250. [FFT parity
check](tests/native_checks/fft_parity_check/check_fft_parity.py)

A project run checks launch sites in the shared code and its own project.
The two launch checks in a standalone core run inspect all participating
projects. [Project selection](tests/test_workers_and_distribution.py)

The remaining native checks take explicit builds, inputs or output paths.
Use the linked entry point or guide to select the relevant one. The pytest
command above requires none of these specialist builds.

**Table 17.** The standalone native checks: each row names one entry point and its calculation and inputs.

| Standalone entry point | Calculation and inputs |
| --- | --- |
| [Allocator driver](tests/native_checks/allocator_zero_check/README.md) | `run_checks.py` builds a C driver and tests empty extents, alignment and ownership against a specified source revision. |
| [Bridge state driver](tests/native_checks/bridge_state_check/check_bridge_state.py) | Compare state transitions in fresh processes using `--interface` and `--module`. Add `--reference-interface` to compare compatible builds. |
| [Bridge cache capture](tests/native_checks/bridge_cache_check/README.md) | Freeze controlled inputs and compare bridge states for two supplied bispectra. |
| [Likelihood input checks](tests/native_checks/likelihood_state_check/test_inputs.py) | Check [copy and hash verification](tests/native_checks/likelihood_state_check/check_likelihood_state.py) with temporary files. A survey owns the likelihood command and frozen cases. |
| [Supplied bispectrum capture](tests/native_checks/supplied_baseline_check/VALIDATION.md) | Save predictions for a complete bispectrum table using the selected extension and project input functions. |
| [Retained FFT plan guide](tests/native_checks/threepcf_fft_plan_check/RUN_RECORD.md) | Build a private extension with FFTW counters and run the copied transform checks. |
| [Three-point variance guide](tests/native_checks/threepcf_variance_check/VALIDATION.md) | Check shared smoothing integrals, supplied inputs and covariance calculations with a selected 3PCF interface. |

Each project keeps its measured records, module names and example choices
under its own `tests/` folder. For a worked example, see
`projects/des_3pcf/tests/studies/native_3pcf_validation.md` in Cocoa.
Keep the inputs and build hashes together when comparing numerical runs.

# Appendices about the data-vector checks <a name="appendix"></a>

## FAQ: What do the terms of the data-vector guides mean? <a name="dv_terms"></a>

Each project guide defines its tomographic bins, probes and likelihoods.
The other terms are shared.

- **IA, NLA, TATT**: intrinsic alignments (IA) are the alignments of
  galaxy shapes by the tidal field, which add to the lensing signal. NLA
  (nonlinear alignment) models them with an amplitude $`A_1^1`$ and a
  redshift power-law index $`A_1^2`$. TATT (tidal alignment and tidal
  torquing) adds a tidal-torquing amplitude $`A_2^1`$, its index
  $`A_2^2`$ and a density weighting $`b_{\rm TA}`$.
- **Limber, non-Limber, FKEM**: the Limber approximation projects the
  three-dimensional power spectrum with one wavenumber per distance; a
  non-Limber projection keeps the integral over wavenumber, with
  spherical Bessel functions. FKEM is the non-Limber method of Fang,
  Krause, Eifler and MacCrann
  ([arXiv:1911.11947](https://arxiv.org/abs/1911.11947)), explained in
  [The non-Limber checks](#survey_nonlimber).
- **`lmax_nonlimber`, early exit**: `lmax_nonlimber`, also written
  $`\ell_{\max,\rm NL}`$, is the largest multipole of the non-Limber
  calculation. Below it, the non-Limber calculation of a lens bin or a
  lens–source pair stops once it agrees with Limber within a tolerance
  (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`)
  ([The non-Limber to Limber transition](#survey_transition)).
- **EE2**: EuclidEmulator2, an emulator of the gravity-only nonlinear
  matter power spectrum.
- **HMCode2020**: the halo-model prescription of the nonlinear matter
  power spectrum in CAMB (`mead2020`;
  [Mead et al. 2021](https://arxiv.org/abs/2009.01858)).
  `mead2020_feedback` adds baryonic feedback, set by
  $`\log_{10}(T_{\rm AGN}/{\rm K})`$.
- **FAST-PT, CFASTPT**: FAST-PT is the algorithm that evaluates the
  one-loop perturbation-theory integrals of TATT and of nonlinear galaxy
  bias with fast Fourier transforms
  ([McEwen et al. 2016](https://arxiv.org/abs/1603.04826)). FAST-PT also
  names its Python package; CFASTPT is its C port in the CosmoLike
  library.
- **EMUL2**: the `use_emulator: 2` likelihood route, in which trained
  emulators supply every theory quantity and CAMB never runs
  ([Testing a hybrid emulator](#emulator)).
- **$`\Delta\chi^2`$**: the distance between two predicted data vectors,
  weighted by the survey covariance
  ([Reading a prediction comparison](#comparison)).
- **MCMC and postprocessing settings**: the MCMC settings are the
  numerical settings a chain (Markov chain Monte Carlo) runs with. The
  postprocessing (post) settings are stricter settings applied after the
  chain, when its samples are evaluated again and reweighted (importance
  sampling).
- **Fiducial, focused, broad and held points**: the parameter points of
  the accuracy checks ([Test points and the selection rule](#survey_points)).
- **Native**: the CosmoLike C library, as opposed to CAMB and the Python
  wrappers.
- **w0waCDM, CPL**: ΛCDM with a dark-energy equation of state that
  changes with the scale factor $`a`$, $`w(a) = w_0 + w_a(1 - a)`$, the
  Chevallier–Polarski–Linder (CPL) form. ΛCDM is $`w_0 = -1`$,
  $`w_a = 0`$.
- **FoM**: the figure of merit of a Fisher forecast, the inverse area of
  the forecast ellipse of a parameter pair
  ([Checking a Fisher figure of merit](#fisher)).

## FAQ: What does a frozen reference contain? <a name="snapshot"></a>

A project's `tests/frozen/` contains the survey inputs needed for these
checks. A copy of the source evaluate YAML records where a setup came
from. Its expanded configuration module records the likelihood/theory
settings and sampled-parameter point.

Depending on the project, a descriptor may select a generated vector for
an alignment model or name a different scale-cut mask.
`frozen/reference_chi2.json` holds the statistic to reproduce.

A project with cosmic-shear and 3×2pt examples keeps these files in
`tests/frozen/`; its guide names the files it adds:

- `frozen_config_example1.py`, `frozen_config_example2.py` and
  `frozen_config_example2_2x2pt.py`: the cosmic-shear, 3×2pt and 2×2pt
  regressions;
- `frozen_config_emul2_example1.py` and `frozen_config_emul2_example2.py`:
  the hybrid-emulator shear and 3×2pt regressions;
- `data/`: the observed vectors, covariance, redshift distributions,
  masks and the generated TATT and feedback vectors;
- `reference_chi2.json`: the reference fit $`\chi^2`$ by model and
  variant;
- `nmodels_example2.npz` and `nmodels_focused_example2.npz`: the
  reference vectors and precision of the broad and held points and of
  the focused points of [the N-random-models check](#survey_nmodels);
- `EXAMPLE_EVALUATE1.yaml`, `EXAMPLE_EVALUATE2.yaml`,
  `EXAMPLE_EMUL2_EVALUATE1.yaml` and `EXAMPLE_EMUL2_EVALUATE2.yaml`:
  copies of the example yamls, to compare the snapshot with the live
  examples.

Each `frozen_config_*.py` stores a fully resolved Cobaya configuration
and its evaluation point. Every TATT variant evaluates against a
synthetic data vector made with TATT when the snapshot was made,
`frozen/data/tatt_<name>.dataset` ([Frozen references and the race
check](../README.md#dv_frozen)). A project with several data vectors,
one per survey or per probe, keeps one TATT vector for each.

A project whose examples read real data also keeps synthetic NLA vectors
made at the fiducial point, `frozen/data/synthetic_<name>.dataset`, for
its NLA variants: the fit $`\chi^2`$ of real data at the frozen point
sits far from its minimum. The project guide names its vectors.

For a project that pins an independent random-model input table, the table
contains the parameter values, held groups and seeds. The pushed vectors
are stored separately. Their reference records the input digest, and the
test compares the exact coordinates before scoring the MCMC-baseline prediction.

`tests/manifest_sha256.json` records a digest for every included file, keyed
by its path. Verification detects a modified file, a missing one and an extra
one. Python bytecode and operating-system metadata are excluded. A matching
manifest establishes input identity. The live likelihood calculation then
tests whether the current implementation still reproduces the reference.

## FAQ: What are the stored references and receipts? <a name="reference_store"></a>

The accuracy scans compare each candidate setting with a much stricter
reference calculation. That reference takes most of their run time, so
computed references are stored and reused.

**What is stored.** A project's `tests/data_vector/references/` keeps
the reference vectors in Git LFS (Git Large File Storage, which commits
a small text pointer and keeps the binary file on the server), with a
plain-text `manifest.json` that lists each entry's setting, points and
checksums.

An entry's key holds the likelihood and step, the resolved numerical
settings, the ordered parameter points and the model physics; a change
to any of these means a new prediction. A stored entry whose file is
only a Git LFS pointer is computed again. The w0wa checks store three
references per probe, and their CosmoLike postprocessing scan two more
(Table 18).

**Table 18.** The stored references of the w0wa checks, per probe: each
row names one entry, its points and its role.

| Entry | Points | Role |
| --- | --- | --- |
| `high` | 25 focused | stability reference: stricter than every candidate |
| `finer` | 25 focused | scoring reference (raises the k range, the integration levels and CAMB once more); every candidate is scored against it |
| `broad_finer` | 25 broad | the `finer` setting at the broad points |
| `post_reference`, `post_finer` | 25 broad | the two references of the CosmoLike postprocessing scan |

**When a stored reference is reused.**

- A run looks for an entry with a matching key in its own store first
  (`tests/data_vector/references/` of the run folder), then in the
  committed store. A check run outside the end-to-end run adds the
  references it computes to the committed store.
- For a missing w0wa reference, the drivers also search earlier runs
  under the project's `chains/data_vector_tests/`. The earlier step
  must have finished successfully (the last status in `summary.txt` and
  the completion marker in `progress.txt` agree), with matching inputs,
  point order, computation sources, key, stored numbers and checksums.
  Keep the earlier run folder intact until the new run has saved its
  copy.
- A source change is an edit of the CosmoLike C code, the project
  interface, CAMB, Cobaya or the data files. After one, a scan with a
  one-row check recomputes the stored point with the largest signal. It
  reuses the entry when the two rows agree to
  $`\Delta\chi^2 < 10^{-4}`$; otherwise it computes the whole reference
  again.
- A passed one-row check is recorded, so the next run reuses the entry
  at no cost. The check covers one parameter point: a change that is
  small there but larger at another stored point goes unnoticed.
- The new calculation checks the data layout and precision against the
  current model before it scores a reused vector. Each scan's record
  lists the entries it used and whether it reused them. Any change the
  key cannot see is the user's responsibility; Table 19 sorts the usual
  changes.

The comparison schedules the focused and broad predictions together
over the MPI ranks, and trials that differ only in the per-probe
integration multipliers can reuse CAMB; neither changes which setting is
selected. A reused vector is not always bit-identical to a new
calculation, but the difference stays far below every test limit.

**How to force a recompute.** Pass `--recompute-references` to a scan,
to `run_end_to_end.sh` or to `run_uofa.sbatch`. The recompute is all or
nothing: every stored reference is computed again. With `--resume` it
acts only on the steps that still run, so a full recompute needs a new
run folder. The new run measures its own times.

**Table 19.** What a change does to the stored references: each column
names one outcome and the changes that lead to it.

| Computed again (the key changes) | Checked on one row, then reused or computed again (the sources change) | Needs `--recompute-references` (nothing sees it) | No recompute needed |
| --- | --- | --- | --- |
| A physics setting: HMCode version, $`N_{\rm eff}`$, dark-energy model | An edit of the CosmoLike C code or the project interface | A rebuild with another compiler or other library versions | An edit of a test or plot script |
| A reference setting of a scan | An update of CAMB or Cobaya | Any other change outside the key and the sources that can move the numbers | An edit of a README, comment or notebook |
| A new sample (a focused or broad table) | New data files (redshift distributions) | | A comment in a yaml file |
| A new covariance, scale cuts or masks (the precision matrix changes) | | | A selection rule or threshold (candidates are always computed again) |
| | | | A file of another project |

The following command re-evaluates the first point of one stored
reference and prints the difference as a $`\Delta\chi^2`$. It assumes
the activated Cocoa environment (`source start_cocoa.sh`) and the
working directory `cocoa/Cocoa`.

**Step :one:**: Choose the project, four OpenMP threads and one BLAS
thread.

- Linux

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export COCOA_PROJECT=lsst_y1
      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Re-evaluate the first point of one stored reference.

```bash
python projects/${COCOA_PROJECT:?}/tests/data_vector/test_accuracy.py --check-reference-store
```

**Receipts.** A receipt is a small file, `receipt.json`, that some steps
write next to their records: the checksums of the code, settings, points
and inputs the result was computed from, so a committed result says what
it was computed from.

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

**Table 20.** First comparisons after a failure: each row pairs a symptom with the comparison to run first.

| First symptom | First comparison |
| --- | --- |
| A module or likelihood cannot be imported | Check the activated Cocoa environment and the project's compiled interface. |
| Frozen inputs changed | Read the missing, extra and changed paths in the manifest error. Compare against the last intentional reference revision. |
| A result changes after a detour | Compare the returning fiducial with the fresh-model arm using identical mask, parameters and thread settings. |
| A prediction distance is unexpectedly large | Compare the ordered means with the same scale cuts and precision, then identify the affected probe or bins. |
| E5 reports invalid points | Inspect the installed theory providers and the per-point CAMB and emulator status in the run directory. |
| The final FoM rung changes appreciably | Inspect `fom_accuracy.tsv`, the measured stencil names and the saved numerical settings for the two rungs. |

## FAQ: What does each file of a data-vector folder do? <a name="dv_files"></a>

Table 21 lists the standard files of a project's `tests/data_vector/`
folder. A project keeps the files its checks need; its guide names the
files it does not hold, the files it adds and the ones it runs
differently. One file can hold several checks, one row each.

**Table 21.** The files of a project's `tests/data_vector/` folder:
each row names one file and one thing it does.

| File | What it does |
| --- | --- |
| `run_end_to_end.sh` | Run every check of the guide in a fixed order and write the results into one run folder ([Running the end-to-end tests](#dv_end_to_end)). |
| `check_end_to_end.sh` | Check the scripts and saved inputs before a long run. |
| `run_numerical_accuracy.sh` | Run stages 1, 2, 4, 5 and 6 of the end-to-end run, which sources it. |
| `run_frozen_regression.sh` | Run stage 3 of the end-to-end run, which sources it. |
| `run_hybrid_emulator.sh` | Run stage 7 of the end-to-end run, which sources it. |
| `run_fom_convergence.sh` | Run stage 8 of the end-to-end run, which sources it. |
| `test_examples.py` | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race-condition check). |
| `test_native_likelihood.py` | Rebuild the masked data and covariance from the data files with numpy and compare the $`\chi^2`$ of a known residual with the compiled likelihood; score the returned data vector again and compare with the Cobaya log-likelihood. |
| `test_projection_quadrature.py` | Raise one probe's radial integration multiplier at a time; check that only that probe's prediction changes and that resetting the multiplier restores the vector. |
| `test_accuracy.py` | Compare the default numerical settings with the reference at focused and broad points; score each difference with $`\Delta\chi^2`$ and check the accepted range of `integration_accuracy`. |
| `cost_diagnostic_table.py` | Print the table of the postprocessing search from its saved record. |
| `plot_nmodels_accuracy.py` | Redraw the N-random-models accuracy figure from the saved points and scores. |
| `test_w0wa_accuracy.py` | Score the full MCMC settings against the reference at the focused and broad w0wa points for shear and 3×2pt. |
| `score_w0wa_broad_baseline.py` | Score the ΛCDM MCMC settings on the same broad w0wa points and compare them with the selected w0wa settings. |
| `score_w0wa_table1_post.py` | Score the w0waCDM postprocessing setting of the guide's summary table as one setting at the w0wa points, against the stored finer reference. |
| `plot_lcdm_w0wa_space.py` | Draw the ΛCDM and w0wa focused points over the contours of each model from the saved points and contours. |
| `plot_lcdm_w0wa_accuracy.py` | Draw the distances of the ΛCDM and w0wa MCMC predictions from the saved records. |
| `plot_cosmolike_postprocessing.py` | Draw the w0wa postprocessing scan of each probe from its saved record. |
| `accuracy_grid_scan.py` | Refine one lookup-table grid at a time and select its MCMC and postprocessing settings. |
| `plot_accuracy_grid_scans.py` | Draw the grid checks from the grid-scan records. |
| `test_grid_refinements.py` | Check the node counts of `pk_z_refinement`, `pk_k_refinement`, `lensing_efficiency_refinement` and `fastpt_refinement` with `accuracyboost`, the refusal of invalid values and the return to the same prediction after a change. |
| `test_matter_power.py` | Compare HMCode2020 with EuclidEmulator2 and the Cocoa EE2 build with the unmodified EE2 code. |
| `test_matter_power.py` | Compare the baryonic-feedback routes with refined settings and with their frozen predictions. |
| `test_fastpt.py` | Score the Python FAST-PT predictions against CFASTPT at points that vary the TATT parameters ([The CFASTPT vs FASTPT comparison](#fid_fastpt)). |
| `test_scale_cut_diagnostics.py` | Compute the response of the shear spectra to each matter-power scale and check its cumulative fraction. |
| `test_nonlimber.py` | Split each clustering spectrum at a wavenumber cut and check the retained angular bins. |
| `test_nonlimber.py` | Change the angular projection of galaxy–galaxy lensing and measure the prediction difference. |
| `test_nonlimber.py` | Change the angular projection of galaxy clustering and measure the prediction difference. |
| `test_nonlimber.py` | Change the non-Limber early-exit tolerance and compare predictions and derivative noise. |
| `nonlimber_settings_scan.py` | Scan `lmax_nonlimber` and the early exits and select the MCMC and postprocessing non-Limber settings. |
| `nonlimber_boost_scan.py` | Scan `nonlimber_accuracyboost` on the N-random-models points. |
| `nonlimber_limber_scan.py` | Score Limber at every multipole for one observable at a time on the N-random-models points. |
| `nonlimber_joint_refinement.py` | Separate the cap and integration-level errors of the MCMC non-Limber setting. |
| `nonlimber_bias.py` | Bind the quadratic-bias clustering study to the project and plot its real-space windows. |
| `test_nonlimber_endpoint.py` | Move the end of the non-Limber radial grid and compare with a fresh process. |
| `test_photoz_conventions.py` | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| `generate_photoz_convention_figure.py` | Draw the change of the prediction under each photo-z reading convention at the frozen fiducial. |
| `test_nz_cache_roundtrip.py` | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| `test_cache_consistency.py` | Walk the sector ladder forward and in reverse and require the same final vector. |
| `test_cache_consistency.py` | Change initialized native settings and compare with a fresh process at the same settings. |
| `test_cache_transitions.py` | Switch the angular binning, the baryon PCs or a FAST-PT table in one process; require the same prediction or a refusal that names the fix. |
| `test_emul2.py` | Check that no EMUL2 yaml can call CAMB and that the hybrid-emulator point tables lie inside the emulator box; run the frozen emulator checks and the hybrid-emulator comparison. |
| `test_fisher_noise.py` | Check the shared Fisher-noise functions on a toy Fisher matrix. |

# Appendices about the data-vector runs <a name="appendix_runs"></a>

## FAQ: What does the end-to-end run do? <a name="run_stages"></a>

The run has ten stages. `run_end_to_end.sh` holds stage 0 and sources
four part scripts for the others: `run_numerical_accuracy.sh` (stages 1,
2, 4, 5 and 6), `run_frozen_regression.sh` (stage 3),
`run_hybrid_emulator.sh` (stage 7) and `run_fom_convergence.sh`
(stage 8). Stage 9, the figures, runs at the end of the part each figure
belongs to. The project guide lists the scripts of each stage in the
order the run calls them.

- **Stage 0, checks**: the workers, the baseline yamls, the unit tests
  and, in projects with `test_w0wa_accuracy.py`, the w0wa replays.
- **Stage 1, samples**: the test points, drawn from the Fisher summaries
  ([Test points and the selection rule](#survey_points)).
- **Stage 2, selections**: the MCMC and postprocessing settings of the
  native integration, non-Limber and grid checks.
- **Stage 3, fiducial checks**: the frozen snapshots, FAST-PT, the
  photo-z conventions, the scale cuts and HMCode2020 against EE2
  ([Running the fiducial checks](#fiducial)).
- **Stage 4**: [the N-random-models check](#survey_nmodels).
- **Stage 5**: the postprocessing search of the N-random-models check.
- **Stage 6**: [the w0waCDM checks](#survey_w0wa) and the w0waCDM
  postprocessing setting.
- **Stage 7**: [the hybrid-emulator comparison](#emulator), EMUL2
  against CAMB.
- **Stage 8**: the [FoM convergence](#fisher) screens, only with
  `--with-fisher`.
- **Stage 9**: the figures.

In projects whose accuracy steps run through
`tests/data_vector/accuracy_run.py`, stage 6 runs before stage 5.

Before the run, `check_end_to_end.sh` checks that the scripts parse and
answer `--help`, runs the steps that have a mode without a model and
redraws the committed figures. The header of `run_end_to_end.sh`
explains its settings, `COCOA_RANKS`, `OMP_NUM_THREADS`,
`COCOA_RUN_NAME` and `LAST_STAGE`, and its options.

The job does not compute two inputs unless `--with-fisher` is given:

- the bounded Fisher contour calibrations that define the Fisher-focused
  region of the hybrid-emulator comparison: with `--with-fisher` the run
  computes the region before the focused draws, with
  `tests/fisher_region.py compute` in projects that have that file and
  with `tests/data_vector/run_fisher_summaries.sh` in the others
  ([Running the hybrid-emulator comparison](#emulator_running));
- the Fisher matrix of the quadratic-bias study: without the option, the
  run draws the study's points from the committed Fisher matrix.

## FAQ: How do I run the data-vector tests on a cluster? <a name="dv_cluster"></a>

Each project ships a Slurm example, `tests/data_vector/run_uofa.sbatch`,
for one node of the University of Arizona (UofA) cluster. Its `#SBATCH`
lines set the layout: the MPI ranks (`--ntasks`), the OpenMP threads of
each rank (`--cpus-per-task`) and the ranks per socket
(`--ntasks-per-socket`), so that the threads of each rank sit on one
socket of a 94-usable-core node (47 per socket).

LSST Y1, for example, runs 18 ranks of five threads, nine per socket.
The example does not span several nodes. Its partition, QoS and account
lines belong to that site; override them with `sbatch` options for
another one.

The finest settings of the tests allocate large tables in every MPI
rank, so check the memory first
([FAQ: How much RAM should I allow for a data-vector run?](#memory)). A
rank count marked `OVER BUDGET` does not fit: use fewer MPI ranks, more
OpenMP threads per rank and a longer time limit.

**With a batch job:**

**Step :one:**: From the activated `Cocoa/` folder, choose the project.
The quick check sets its own threads and the Slurm example sets the
threads of the job, so no thread export is needed here.

```bash
export COCOA_PROJECT=lsst_y1
```

**Step :two:**: Print the memory estimate of each rank count;
`--memory-gib 450` is the memory of one node of the UofA example.

```bash
python external_modules/code/cosmolike_core/shared_test_units/cost_and_memory.py projects/${COCOA_PROJECT:?} --ranks 1 4 10 18 --memory-gib 450
```

**Step :three:**: Check the scripts and saved inputs.

```bash
source projects/${COCOA_PROJECT:?}/tests/data_vector/check_end_to_end.sh
```

**Step :four:**: Submit one job. It runs every stage in one run folder;
the first run builds missing TATT summaries before it draws the native
integration points. Run one of these alternatives.

- With the saved Fisher references:

  ```bash
  sbatch projects/${COCOA_PROJECT:?}/tests/data_vector/run_uofa.sbatch
  ```

- With the Fisher references and the FoM screens computed again
  (`--with-fisher`):

  ```bash
  sbatch projects/${COCOA_PROJECT:?}/tests/data_vector/run_uofa.sbatch --with-fisher
  ```

**On an interactive node:**

**Step :one:**: Allocate one node with the layout of the project's
`run_uofa.sbatch`. The command shows the LSST Y1 layout: copy the
`--ntasks`, `--ntasks-per-node`, `--ntasks-per-socket` and
`--cpus-per-task` values of the project's file, and add `--mem=0` (all
the memory of the node) when the file sets it.

```bash
salloc --nodes=1 --ntasks=18 --ntasks-per-node=18 --ntasks-per-socket=9 \
  --cpus-per-task=5 --exclusive --time=18:00:00
```

**Step :two:**: In that job, from the activated `Cocoa/` folder, choose
the project, the MPI ranks and OpenMP threads of the allocation and one
BLAS thread. Slurm sets `SLURM_NTASKS` to `--ntasks` and
`SLURM_CPUS_PER_TASK` to `--cpus-per-task`.

```bash
export COCOA_PROJECT=lsst_y1
export COCOA_RANKS="${SLURM_NTASKS:?}" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}" \
  COCOA_TEST_OMP_THREADS="${SLURM_CPUS_PER_TASK:?}" OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1
```

**Step :three:**: Start the run.

```bash
source projects/${COCOA_PROJECT:?}/tests/data_vector/run_end_to_end.sh
```

The terminal shows each step and its result. The `STEP LOGS` line gives
the folder of the `<step>.log` files: the launch commands, the MPI
bindings and the detailed output. Results go to
`chains/data_vector_tests/<job id>/`
([Running the end-to-end tests](#dv_end_to_end) describes its files);
the Slurm log file name contains the job number.

## FAQ: How much RAM should I allow for a data-vector run? <a name="memory"></a>

From the activated `Cocoa/` folder, compare the numbers of MPI ranks that
would run **at the same time on one machine**. Run the estimator once,
outside MPI. It reads the test settings and dataset without building a
model or starting a test.

```bash
tool=external_modules/code/cosmolike_core/shared_test_units/cost_and_memory.py
python "$tool" projects/lsst_y1 --ranks 1 2
python "$tool" projects/desy1xplanck --ranks 1 6 10 --memory-gib 503.68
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

The FKEM and low-rank non-Limber transforms reuse 16 rows of
wavenumbers and transform values. Pointer arrays still span the full
multipole range. The companion Limber integral uses every integer below
the cap in real space and the integers bracketing the band centers in
Fourier space.

Galaxy–shear, clustering and galaxy–CMB lensing process independent
groups of multipoles. Each group keeps the full radial quadrature for
every multipole. The group width depends on the active spectra, the
number of bins or pairs and the longest radial grid. The temporary
spectra target about 1 GiB per call, with at least one multipole even
when a single column exceeds that amount.

The estimate includes the modeled optical and CMB arrays. It omits
the separate clustering cross-pair and cluster workspaces, which
depend on the pair lists, richness bins and radial support. Their
grouping limits only temporary spectra. For a full memory budget,
measure a worker over several model evaluations.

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

## FAQ: How do I move a run to a laptop? <a name="dv_laptop"></a>

The run folder holds every record and figure, so a laptop can read the
results without the cluster. In every command, replace `JOB_ID` with the
number that `sbatch` printed.

**Step :one:**: On the cluster, from the activated `Cocoa/` folder,
choose the project.

```bash
export COCOA_PROJECT=lsst_y1
```

**Step :two:**: Pack the run folder. Run one of these alternatives. Keep
the reference store for resuming or for reuse by a later run; when
neither is needed, the smaller archive leaves it out.

- With the reference store:

  ```bash
  tar -C projects/${COCOA_PROJECT:?}/chains/data_vector_tests -cJf ${COCOA_PROJECT:?}_run_JOB_ID.tar.xz JOB_ID
  ```

- Without the reference store:

  ```bash
  tar -C projects/${COCOA_PROJECT:?}/chains/data_vector_tests --exclude='*/data_vector/references' -cJf ${COCOA_PROJECT:?}_run_JOB_ID.tar.xz JOB_ID
  ```

**Step :three:**: Print the checksum of the archive.

```bash
sha256sum ${COCOA_PROJECT:?}_run_JOB_ID.tar.xz
```

**Step :four:**: On the laptop, from the activated `Cocoa/` folder,
choose the same project.

```bash
export COCOA_PROJECT=lsst_y1
```

**Step :five:**: Copy the archive. `HOST` is the cluster login and
`PATH_TO_COCOA` its `Cocoa/` folder.

```bash
rsync -avP HOST:PATH_TO_COCOA/${COCOA_PROJECT:?}_run_JOB_ID.tar.xz .
```

**Step :six:**: Check that the checksum matches the one of Step :three:.

```bash
shasum -a 256 ${COCOA_PROJECT:?}_run_JOB_ID.tar.xz
```

**Step :seven:**: Create the folder of the runs.

```bash
mkdir -p projects/${COCOA_PROJECT:?}/chains/data_vector_tests
```

**Step :eight:**: Unpack the archive.

```bash
tar -C projects/${COCOA_PROJECT:?}/chains/data_vector_tests -xJf ${COCOA_PROJECT:?}_run_JOB_ID.tar.xz
```

The run is then at `chains/data_vector_tests/JOB_ID/`, where the
commands of the project guide read it. Git does not track `chains/`.

## FAQ: How do I resume a run or repeat a step? <a name="dv_resume"></a>

`--resume RUN_FOLDER` runs the unfinished steps of a run in order. The
worker preflight runs at every start, because a resume can sit on a new
allocation.

To repeat a finished step:

1. Set its `1` to `0` in `progress.txt`, or delete its lines.
2. If the step crashed, delete the output folder it left.
3. Source `run_end_to_end.sh --resume RUN_FOLDER` again, with the
   threads and the project of
   [Running the end-to-end tests](#dv_end_to_end).

A failed setup step stops the run; fix its cause before the resume. A
failed test is recorded in `summary.txt`, and the run continued past it.

# Appendices about the test points and their cost <a name="appendix_points"></a>

## FAQ: How do the priors shape the focused points? <a name="focused_covariance"></a>

A prior affects both the **shape of the region** and **which points are
kept**. For example, the shear data alone allow a change in $`H_0`$ to
compensate for changes in $`n_s`$ and $`A_s`$. A limit on $`n_s`$ then
restricts $`H_0`$ as well.

Rejecting a point outside the priors leaves the original Fisher ellipse
unchanged. To find the ellipse within the priors, the test estimates the
covariance $`C_{\rm b}`$ of all the allowed parameters together: the
covariance of the Fisher Gaussian cut to the prior box (b for bounded).

**How the weights undo a narrower proposal.** Let $`x=\theta-\theta_0`$
be the displacement of the sampled parameters $`\theta`$ from the
fiducial point $`\theta_0`$. The joint Fisher matrix $`F`$ includes the
curvature of the Gaussian priors once.

When a marginal standard deviation exceeds the width of a flat prior,
most draws along that coordinate can miss the allowed range. The test
therefore uses importance sampling: it draws from a narrower Gaussian,
the proposal, with precision $`G=F+D`$, and weights each draw. The
diagonal matrix $`D`$ adds precision only along those coordinates.

Let $`p_F`$ be the Gaussian density with precision $`F`$ and $`q_G`$ the
proposal density with precision $`G`$, both centered at $`x = 0`$. For
a positive definite $`F`$ (every eigenvalue positive, so $`p_F`$ is a
proper density), the weight of a draw inside the prior limits is the
ratio of the two densities,

```math
w(x) = \frac{p_F(x)}{q_G(x)}
     = \sqrt{\frac{\det F}{\det G}}\,
       \exp\!\left(\frac{1}{2}x^{\mathrm T}D x\right).
```

The **positive sign** cancels the extra factor
$`\exp(-x^{\mathrm T}D x/2)`$ in the proposal. A point half as frequent
relative to the center receives twice the center's weight. The
determinant factor is common to all points and cancels when the weights
are normalized. Points outside the allowed region keep zero weight.

Let $`x_i`$ be the draws and $`w_i = w(x_i)`$ their weights, where
$`i`$ and $`j`$ count the draws. With the normalized weights
$`\hat w_i=w_i/\sum_j w_j`$, the test computes the mean displacement and
the covariance,

```math
\bar x = \sum_i \hat w_i x_i, \qquad
C_{\rm b} = \sum_i \hat w_i (x_i-\bar x)(x_i-\bar x)^{\mathrm T}.
```

The integration uses independently scrambled Sobol sequences:
quasi-random sequences that cover the space more evenly than random
draws. Its checks compare their effective sample sizes (the number of
equally weighted draws that would give the same noise), means, widths
and normalization; the project's records give the sizes. The
calculation reuses the saved derivatives and needs no additional CAMB
prediction.

**How the 25 points are chosen.** The test draws from a Gaussian
centered at the fiducial $`\theta_0`$ with covariance $`C_{\rm b}`$ and
checks the priors again. The covariance sets the scale, while the
fiducial stays fixed. It keeps 13 points inside the joint 68% region and
12 between 68% and 95%.

These regions are cuts on $`x^{\mathrm T}C_{\rm b}^{-1}x`$ at the 68%
and 95% quantiles of a chi-squared distribution with one degree of
freedom per varying parameter. They describe the Gaussian approximation.
The quadratic-bias study includes each free $`b_2`$ in that same matrix.

Broad points come separately from the priors. A saved table made with
the raw Fisher precision keeps its original distance
$`x^{\mathrm T}F x`$ on replay.

## FAQ: Why do galaxy nodes cost more than shear nodes? <a name="node_cost"></a>

This FAQ counts the cost of the Limber integrals. In the Limber
approximation, CosmoLike computes an angular power spectrum as an
integral over the scale factor $`a`$ that it evaluates with
Gauss–Legendre nodes $`a_p`$ and weights $`w_p`$. These Limber
integrals give cosmic shear at every multipole; galaxy clustering and
galaxy–galaxy lensing use them above `lmax_nonlimber` and in the Limber
terms of FKEM.

CosmoLike measures distances in units of $`c/H_0`$. For two source bins
$`i`$ and $`j`$, cosmic shear ($`\kappa\kappa`$, from the lensing
convergence $`\kappa`$ of each source bin) is

```math
C^{\kappa\kappa}_{ij}(\ell) = \int da\,\frac{d\chi/da}{\chi^2}\,
W_i(a)\,W_j(a)\,P\!\left(\frac{\ell+1/2}{\chi(a)},\,a\right)
\approx \sum_p w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
W_i(a_p)\,W_j(a_p)\,P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
```

where $`\ell`$ is the multipole, $`\chi(a)`$ the comoving distance,
$`d\chi/da`$ its derivative taken as a positive number
($`1/(a^2 H/H_0)`$ in these units), $`W_i`$ the lensing weight of source
bin $`i`$ and $`P`$ the nonlinear matter power spectrum at wavenumber
$`k = (\ell+1/2)/\chi(a)`$. The integral runs over the scale factors
where both weights are nonzero.

At each node the code computes $`\chi`$, $`d\chi/da`$ and the growth
factor once, then reads $`P`$ at every multipole in one batched table
read, which is the expensive step.

Cosmic shear places one set of nodes over the whole source redshift
range, and every pair of source bins uses it. In the sum above, only
$`W_i(a_p)\,W_j(a_p)`$ changes from pair to pair, and the code stores
these weights once per bin and node. All the pairs of source bins
therefore reuse the same $`P`$ reads and add only a product and a sum
each.

Galaxy–galaxy lensing ($`g\kappa`$) between lens bin $`i`$ and source
bin $`j`$, and galaxy clustering ($`gg`$) of lens bin $`i`$, have the
same form,

```math
C^{g\kappa}_{ij}(\ell) \approx \sum_{p \in i} w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
W^g_i(a_p)\,W_j(a_p)\,P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
\qquad
C^{gg}_{ii}(\ell) \approx \sum_{p \in i} w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
\left[W^g_i(a_p)\right]^2 P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
```

with the galaxy weight $`W^g_i`$ of lens bin $`i`$, but the sum runs
over nodes $`p \in i`$ placed inside that lens bin's narrow redshift
range. Each lens bin has its own nodes, at its own redshifts, so the
code reads $`P`$ again for every lens bin.

The galaxy weight of lens bin $`i`$ has two terms:

```math
W^g_i(a) = b_i\,W^{\rm gal}_i(a) + b^{\rm mag}_i\,W^{\mu}_i(a),
\qquad
W^{\rm gal}_i = n_i\big(z(a)\big)\,\frac{dz}{d\chi},
\qquad
W^{\mu}_i = \frac{3}{2}\,\Omega_m\,\frac{\chi(a)}{a}\,g_i(a).
```

Here $`b_i`$ is the linear galaxy bias of lens bin $`i`$,
$`b^{\rm mag}_i`$ its magnification coefficient, $`n_i(z)`$ its
normalized redshift distribution and $`g_i(a)`$ the lensing efficiency
of the lens sample of bin $`i`$. Because distances are in units of
$`c/H_0`$, the factor $`(H_0/c)^2`$ of $`W^{\mu}_i`$ equals 1 and
$`dz/d\chi = H(z)/H_0`$.

The first term, the galaxies themselves, is nonzero only inside the
bin's n(z) range, $`a_{\min,i} \le a \le a_{n(z),i}`$. The second,
magnification, uses $`g_i`$: the matter in front of the bin bends the
light of its galaxies, so the term is nonzero all the way from the bin
to the observer.

When $`b^{\rm mag}_i \neq 0`$, the integration range therefore widens to
the near edge of the source sample,
$`a_{\max} = 1/(1 + z_{\min,\rm source})`$. Let $`N`$ be the number of
nodes of one Gauss–Legendre rule at the chosen level and multiplier.

One rule spread over that whole range would put only a small fraction of
its nodes inside the narrow n(z) range, where the first term lives. The
code therefore uses two panels, a full rule on
$`[a_{\min,i},\, a_{n(z),i}]`$ and a second full rule on
$`[a_{n(z),i},\, a_{\max}]`$: $`2N`$ nodes instead of $`N`$.

At level 0 with unit multipliers and one panel per lens bin, the number
of power-spectrum reads per multipole is:

- cosmic shear: 96 nodes, read once;
- galaxy–galaxy lensing: 64 nodes in each lens bin;
- galaxy clustering: 128 nodes in each lens bin.

Doubling the shear multiplier adds 96 reads, while doubling a galaxy
multiplier adds its nodes once per lens bin. That is why the scan of
integration settings counts galaxy nodes first.

# Appendices about the covariance tests <a name="appendix_covariance"></a>

## FAQ: How do I run the covariance tests on a cluster? <a name="cov_cluster"></a>

Each project ships a Slurm example, `tests/covariance/run_uofa.sbatch`,
for one node of the UofA cluster. Its partition, account and QOS lines
belong to that site; change them for another one. The script sets the
OpenMP threads from `--cpus-per-task`, the MPI ranks from `--ntasks` and
one BLAS thread per process, and names the run folder after the job
number. The project guide gives its example's ranks and threads.

The allocation sizes the two parallel stages of the run:

- **Derivatives** use every rank: `--ntasks` ranks with
  `--cpus-per-task` threads each.
- **Matrices** use at most one rank per covariance. The examples place
  one rank on each of the node's two sockets, each with half of the
  allocated cores (45 threads in the examples). Rank 0 builds
  `halo_256`, the most expensive covariance. Rank 1 builds `halo_128`,
  Postprocessing, Midpoint and MCMC in turn.

A second preflight checks the placement of the matrix ranks before they
start. Submit the job in two steps. The quick check of
[Running the covariance tests](#cov_running) needs the covariance build
but computes no covariance, so a long job never stops on a mistake that
the check catches.

**Step :one:**: Start a short interactive job on a compute node, with the
partition and account lines of the project's Slurm example.

```bash
salloc --nodes=1 --ntasks=1 --cpus-per-task=4 --time=00:30:00
```

**Step :two:**: In that job, from the activated `Cocoa/` folder, choose
the project. The quick check sets its own threads and the Slurm example
sets the threads of the job, so no thread export is needed here.

```bash
export COCOA_PROJECT=lsst_y1
```

**Step :three:**: Run the quick checks and submit. `&&` submits the job
only when every check passes.

```bash
source projects/${COCOA_PROJECT:?}/tests/covariance/check_end_to_end.sh &&
sbatch projects/${COCOA_PROJECT:?}/tests/covariance/run_uofa.sbatch
```
