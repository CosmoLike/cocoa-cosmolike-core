# Contents

1. [Running a frozen data-vector check](#run)
2. [How a project uses the shared checks](#project)
3. [Reading a prediction comparison](#comparison)
4. [Testing a hybrid emulator](#emulator)
5. [Checking a Fisher figure of merit](#fisher)
6. [Covariance tests](#covariance)
   1. [Running the covariance tests](#cov_running)
   2. [Holding the data-vector derivatives fixed](#cov_derivatives)
   3. [The three profiles and the halo refinements](#cov_profiles)
   4. [Checking the covariance before solving](#cov_prechecks)
   5. [Reading the FoM comparison](#cov_fom)
   6. [The goodness-of-fit comparison](#cov_gof)
   7. [Which errors can the component tests catch?](#cov_checks)
   8. [Reading a run and resuming it](#cov_records)
7. [Finding the implementation](#files)
8. [Checking the shared code itself](#core_tests)

### Common questions

9. [Appendices about the data-vector checks](#appendix)
   1. [FAQ: What does a frozen reference contain?](#snapshot)
   2. [FAQ: When should a reference be refreshed?](#refresh)
   3. [FAQ: How can a new project use these checks?](#new_project)
   4. [FAQ: Where should users look when a check fails?](#debug)
   5. [FAQ: How much RAM should I allow for a data-vector run?](#memory)
10. [Appendices about the covariance tests](#appendix_covariance)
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
   ([Table 4](#cov_checks)).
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
Cocoa Conda environment is active and the working directory is
`cocoa/Cocoa`. Each project's covariance test guide links its build
instructions. Without covariance support, pytest skips these tests.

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

**Table 3.** The steps of the full run, in order.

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
`halo_256` (level 2, 256 nodes). This control refines together the
radial projections of SSC and cNG, the halo-mass integrals and the
tree-level angular integral. The Gaussian Limber rule stays at 512 nodes
per panel, the angular bins or Fourier bands keep their 96-node rule, and
CAMB, the non-Limber grid and the survey inputs stay fixed. The Gaussian
matrices must agree entry by entry.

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
already identical). Each replacement reuses the saved arrays, derivatives
and noise. If a mixed total is not positive definite, the record says
why that replacement has no result. All five computed totals must still
pass the matrix checks. A replacement that changes the FoM much more than
the whole matrix does shows that the changes of the components cancel.

## Which errors can the component tests catch? <a name="cov_checks"></a>

The component tests use small cases in which a physical identity, a
single option or an independent answer can be checked. Several kernel
tests use the artificial two-bin surveys of `survey_inputs.py` and
`halo_inputs.py`, which isolate single terms. Each project keeps the
files of Table 4 in its `tests/covariance/` folder; its guide lists the
tests it adds.

**Table 4.** The component test files: each row pairs a wrong result with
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

**Table 5.** The records of a run: each row names one file or folder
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

# Finding the implementation <a name="files"></a>

The project adapter uses `shared_test_units.CocoaTestHarness` and exposes the
shared test factories required by its survey. LSST Y1's example test
classes call `u.example_suite`, which its adapter obtains from
`shared_test_units.suites`. The following modules implement the checks
and handle their saved outputs. [Package entry point](__init__.py)

**Table 6.** The shared source files: each row names one file and the calculation to trace in it.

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

**Table 7.** The unit tests of the shared code: each row names one test module and what it exercises. The pytest command above collects every row.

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

**Table 8.** The standalone native checks: each row names one entry point and its calculation and inputs.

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


# Appendices about the data-vector checks <a name="appendix"></a>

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

**Table 9.** The reference generator options: each row names one option and the files it regenerates.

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

**Table 10.** First comparisons after a failure: each row pairs a symptom with the comparison to run first.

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
