RULE. Read before any covariance work — writing, reviewing, timing or
documenting the two-point covariance module.

# Two-point covariance: standing rules

This file holds the module-wide covariance rules and routes to the
per-component design records and measurement logs (the list at the end).
The architecture contract is `covariance_rewrite.md`; read it before
changing the module's structure.

## Layout, naming and ownership

The implementation lives in the plural `cosmolike/covariances/` directory.
Do not modify any existing C file outside that directory for the port.
Every new covariance C filename ends in `_cov.c`, including future cluster
extensions (`*_cluster_cov.c`). Every new all-pairs cross-bin and
non-Limber C implementation belongs in `cosmolike/covariances/`.

Data-vector and covariance numerical choices remain separately owned.
The covariance tail extends to 1e-40 Msun/h with Wynn epsilon
extrapolation of I11. Keep the data-vector HOD integration floor at 1e4;
the separate halo_sigma_min extends shared variance-table coverage while
preserving its lnM spacing. halo_mass_edges() retains the upper panels.
Keep the fitted bias and multiplicity normalization unchanged. Complete
only the residual zero-k response after extrapolation. The studied tail
is an explicit exception to the 64-node minimum: its rules are
32/64/128/256/512 at integration levels 0/1/2/3/4; ordinary panels retain
96/128/256/512/1024. See `covariance_mass_cutoff.md` for validation and
`wynn_validation_20261006.md` for the regression sweep behind it.
A smaller completion weight is not proof of a more accurate physical
covariance, nor a repair of the separate ordinary mass normalization.

Covariance generation is an offline calculation and never runs inside
MCMC. Reuse explicit shared inputs across its blocks; do not add persistent
cosmology caches just to imitate the data-vector lifetime. Shared core
readers can still have caches and require serial initialization before
parallel reads. Explain this distinction in `cosmolike/README.md`.

## Shared radial quadrature

At each multipole use the same radial nodes and positive quadrature weights
for every galaxy and shear field pair in the Gaussian Limber projection,
including cross-bin pairs and the Limber spectra recomputed at low multipoles.
Refine all pairs together. Do not apply separate data-vector integration
multipliers to shear, galaxy–shear and clustering.

With nonnegative matter power and each field's window reused across
pairs, the baseline field matrix is a sum of outer products with
nonnegative weights. Check it for positive semidefiniteness up to
roundoff. The proof does not cover additional terms such as non-Limber
corrections. Verify positive definiteness of the total covariance on the
subspace used for inversion.

## Non-Limber and alignment scope

Gaussian non-Limber and alignment-model scope is detailed in
`covariance_nonlimber_ia_plan.md`. Covariance-owned FFTLog,
all-pairs gg/gs, Gaussian NLA/TATT E/B and survey wiring are implemented.
Project defaults require independent full-Gaussian refinement checks;
these do not establish Fisher or all-integral convergence. Selected-cluster
non-Limber/IA extensions need separate validation. Gaussian support must
not be described as a corresponding physical extension of SSC/cNG.

## SIMDe and measured optimization

Study the actual `cosmo2D.c`, `cosmo3D.c`, and `halo.c` implementations;
some older study and pattern descriptions predate their current behavior.
Carry over serial FFTW planning/reuse, precomputed node tables, direct grid
indexing, caller-owned grouped scratch, and deterministic OpenMP loops.
Explicitly evaluate SIMDe vectorization: do not assume an OpenMP SIMD
pragma vectorizes strict floating-point arithmetic. Measure loop layouts,
thread counts, precision, and generated instructions before choosing them.
Covariance production code always uses SIMDe for its bulk arithmetic.
Keep scalar comparisons in the external test harness, with no covariance
preprocessor fallback. The same rule applies to existing data-vector
SIMDe paths; see `simd_retirement.md`.

Production chains run on x86 supercomputers. Treat Apple/NEON timings as
local diagnostics, not a reason to discard SIMDe or an x86-oriented
optimization. Vector widths, gather costs, FMA mappings, cache sizes and
register pressure differ. Retain unconditional SIMDe and benchmark the
actual x86 production compiler/CPU before selecting architecture-sensitive
unrolling, tiling or lookup layouts. Never label Mac timings as x86 gains.
SIMDe is the default design choice for independent bulk arithmetic;
measurements refine its layout rather than treating an unimpressive Mac
result as a veto. Run accuracy checks first. Timing reports require a
quiet machine and one benchmark at a time, with no concurrent tests,
builds, CAMB jobs or other computational experiments. Do not report
contended preflight timings as optimization evidence.

## Rejected optimizations (do not reintroduce)

- **Gather-based linear-power reader.** Do not promote or repeat the
  four-wavenumber gather-based linear-power reader on branch `simde`
  (`0c6b2ce`) without a new, measured reason. It was slower on both M2 and
  Intel (the Intel full LSST covariance went from 99.11 to 102.23 s at
  eight threads) despite fewer instructions and more 256-bit arithmetic.
  Keep the existing `p_lin_at_a` row reader in production. This finding is
  specific to that experiment, not a rejection of other SIMDe kernels.
  See `covariance_optimization_review.md` for measurements and the limits
  of the comparison.
- **Per-sample log in the cNG power read.** The cNG angle integrals read
  the linear power through `linear_power_logk_rows_cov` (spectra_cov.c):
  the log10 table is prepared once per run and each radial shell supplies
  one scalar shift, since k = magnitude/f_K makes the logarithm
  shift-invariant. Do not route this read back through `covariance_power`
  with k = magnitude/distance; that restores the per-sample log10 and the
  per-shell grid division, 30-40% of construction time. The dated
  measurements are in `covariance_optimization_review.md` (2026-10-08
  section); the root README's log-k FAQ keeps only the physical
  explanation.
- **Selective 4h-only power preparation.** Covariance power preparation
  uses global natural-cubic upsampling followed by the existing C linear
  readers: `power_accuracyboost=8` resolves to 11,993 k samples from 1,500
  at global AB1. The global boost multiplies this factor, and callers must
  reinitialize when changing it. Linear, nonlinear and cb inputs share the
  dense grid. The selective 4h-only C prototype was slower and has been
  retired; do not reintroduce it. See `covariance_four_halo_power.md` for
  measurements and the current validation record. Data-vector power
  preparation is unchanged.

## Physics sources

Krause and Takada papers are primary physics sources; CosmoCov code and
inferred corrections from older study material are comparison targets, not
a physics oracle (`covariance_des_physics_audit.md`). Keep the
implementation simple, with short guards for unsupported cases; do not
build elaborate recovery paths.

## Cluster components

Cluster count responses and all-pairs Limber projection are recorded in
`covariance_cluster_counts.md` and `covariance_cluster_spectra.md`. They
are validated components, not a completed cluster 6x2pt+N covariance.
Retain the distinct count and two-point response conventions and test all
internal field cross spectra.
Selected mass moments and their exclusive-category convention are in
`covariance_cluster_moments.md`; do not replace one membership
probability by its powers when several legs belong to the same halo.
Joint cluster-lensing localization and its deterministic zero rows are
recorded in `covariance_cluster_joint.md`. Transform every cross block
before applying the likelihood's scale selection.
The joint angular notebook forecast and its explicit approximations are
also in `covariance_cluster_joint.md`. Its connected term uses linearly
biased matter tracers and its count crosses contain SSC only. It is not a
complete selected/discrete-halo covariance. Archive those omissions with
the matrix and retain the defined Y null-row map.

## Optional covariance build

Each project's `export IGNORE_COSMOLIKE_<PROJECT>_COVARIANCE=1` line
ships commented out in `set_installation_options.sh`, so the default
build compiles covariance. With the key exported (any non-empty value,
0 included), the Makefile omits `_cov` sources and objects and defines
`COSMOLIKE_NO_COVARIANCE` so the project interface omits covariance
bindings. Keep ordinary data-vector evaluation and supplied-covariance
inversion usable in the data-vector-only build. Document
activation/recompilation in each project's `covariance/README.md`, linked
from its main README; test the default and the data-vector-only builds
and do not add covariance dependencies to data-vector C files.
The module's `has_covariance` attribute reports the compiled mode.

## Production interfaces and notebook wrappers are separate layers

`_interface` serves CLI/production runs; covariance production bindings
borrow contiguous NumPy arrays without Armadillo/CARMA conversions.
`_wrapper` serves Jupyter exploration, exposing intermediate quantities
through readable Armadillo types. Wrappers perform validation, allocation
and layout conversion only. Heavy integration, table construction, SIMD,
OpenMP scheduling and matrix assembly belong in shared covariance C
routines, called by both layers. Never duplicate a physical calculation
or maintain a second optimized implementation in either C++ layer.
Keep the shared Python survey workflow common too; select its numerical
backend explicitly. Test agreement of both paths, array ownership and
one/eight-thread determinism. Explain this division clearly in human
covariance guides, with separate production and notebook subsections.
The rollout record is `covariance_interface_rollout.md`.

## Accuracy policy

The old study's 1e-6 per-entry reference-refinement target is not a
universal production covariance requirement. Do not transfer the
data-vector |delta chi2| < 0.2 rule to covariance convergence. Assess
numerical refinement through marginalized Figure of Merit and parameter
errors, with positive-definiteness checks and relative covariance-mode
diagnostics. The proposed 1e-3 scale is a starting numerical target, not a
literature-mandated accuracy of the physical covariance model. See
`covariance_accuracy.md` for papers, proposals, limitations and the
measured grid audit. Keep tight algebra, units and determinism checks
separate. Establish a stable high-resolution numerical reference and use
Fisher FoM/errors to select practical settings; a chain is not needed for
the initial local Fisher test, and several cosmologies must be checked
before generalizing.

## Survey conventions (Roman)

roman_real uses eight lens and eight source bins. Eifler et al.,
arXiv:2004.05271, provides survey guidance; do not replace the project's
layout with the paper's ten-bin Fourier analysis. See
`covariance_roman.md`. Start runtime estimates with small representative
components, separating shared tables from work repeated per bin pair; do
not start an hours-long full covariance just to estimate its cost. See
`covariance_roman_timing.md` for the measured pilot and its limits.

## Interpolation and spline architecture

The module-wide didactic pass is recorded in
`covariance_didactic_review.md`. Optimization changes require measured
small component profiles and experiments, including cubic-spline
upsampling as used in `halo.c`, `cosmo2D.c` and `pt_cfastpt.c`. Verify
both runtime and accuracy; do not infer a speedup from adding SIMD or
unrolling.
The intended spline architecture is coarse exact evaluation, cubic-spline
upsampling during table construction, then linear interpolation on the
dense table in the hot path. Do not replace the hot lookup with a cubic
solve/evaluation. Test off-grid linear queries against direct calculations,
in addition to checking the dense nodes, and distinguish interpolation in
physical wavenumber from interpolation along k=(ell+1/2)/chi(a).
When an accuracy boost refines interpolation tables, preserve existing
sample positions: double intervals, not endpoint-inclusive point counts.
If a cutoff grows, extend the same grid rather than stretching it. Test
actual node retention and a high-boost convergence sequence; separate
grid movement from interpolation density, cutoff error and fixed input
power-table resolution. Gauss--Legendre quadrature nodes are a different
case: refine their nodes and weights together and measure convergence.
Study `cosmo2D.c::limber_fill_interp` and the `legendre_sums`/`xipm`
transform helpers when designing covariance lookup and projection:
share grid indices across tables, prefer SIMDe for bulk linear reads,
and reuse spectra/kernels across several output sums.
Measure lookup and contraction separately; preserve each sum's order
and keep the covariance implementation inside its own directory.

## Parallelism

Strong scaling to 8--10 OpenMP cores per process is a primary requirement.
Measure 1, 2, 4 and 8 threads on the development laptop; do not accept
good 2--3-core scaling as sufficient. Audit small outer-loop counts,
serial setup and load imbalance. Test collapse over independent indices or
larger input batches, preserving deterministic sums and the unconditional
SIMDe paths. The laptop has eight performance cores; qualify any 10-thread
result because it also uses efficiency cores. Production x86 scaling still
needs measurement on that hardware. Keep BLAS at one thread.
Covariance C must never call MPI. Cocoa/Cobaya's Python layer owns MPI;
a future C++/Python interface can dispatch independent matrix subblocks
to processes, each using OpenMP internally. Example 40-core layouts are
five MPI processes times eight threads or four times ten. Keep shared
tables reusable within a process and make block inputs explicit; do not
implement an MPI layer or a speculative block framework before needed.
The complete Gaussian C assembler assigns whole observable blocks to
workers; its C primitives suppress inner parallel teams when called from
that outer region. Preserve the fixed multipole sum order and per-worker
scratch ownership. Measurements and checks are recorded in
`covariance_gaussian_scaling.md`; the complete survey still requires
separate scaling measurements, especially its shared matter tables.
The seven-project real/Fourier baseline is recorded in
`covariance_survey_scaling.md`, including its correction for three skipped
project rebuilds. Check the actual compile flag and build log: most
projects use upper-case `IGNORE_COSMOLIKE_*_CODE` names, while DES cluster
uses lower-case `des_cluster`. A zero shell exit alone does not establish
that a skip-guarded build script compiled anything.
Shared matter preparation groups eight radial shells and requests only I11
at displaced derivative endpoints; see `covariance_halo_scaling.md` for
measurements, bitwise checks and the bounded-memory choice. The final
connected projection also assigns complete angular blocks to one worker
team; see `covariance_connected_scaling.md`. Keep its shared radial
weights, per-worker scratch and exact triangular ownership. Shared-table
power reads and smaller projections still need profiling; do not claim
that the complete scaling problem is solved. Limber batch allocation
rules are in `covariance_limber_batches.md`.

## CLI workflows

Each project supplies an `EXAMPLE_EVALUATE_COVARIANCE.yaml` and a thin
Python runner. Use Cobaya's `yaml_load_file` and `Parameterization`,
keeping familiar `theory`, `params`, `sampler: evaluate` and `output`
blocks. Evaluate one explicit cosmology; never silently sample priors.
`covariance` contains measurement and accuracy controls, inheriting the
project's usable `default.yaml` baseline.
CLI OpenMP threads come only from `OMP_NUM_THREADS` in the environment.
Do not add a YAML thread key, a `--threads` override or a hard-coded team
size. Save the resolved environment value with the execution metadata.
Shared reading and assembly belong in `cosmolike_notebook_utils`; runners
select the optimized production interface, not notebook wrappers. Document
HPC usage independently of Jupyter. Explain Armadillo through the Python
notebook API it makes convenient; C++ is a thin bridge to shared C physics.

## Notebook workflows and accuracy boosts

The public examples live in `projects/lsst_y1/covariance/`, using explicit
LSST Y1 survey inputs. Keep reusable Python calculations in
`cosmolike_notebook_utils`, with the initialized project interface passed
by the caller. Project folders own survey choices and thin examples;
design them for replication across projects without copying algorithms.
Port useful Python from external covariance reference work, not its bash
scripts, machine-specific library paths or benchmark scaffolding.
Keep independent numerical test references independent of production
calculations. Separate test modules into `tests/data_vector/` and
`tests/covariance/`, with clear commands for each sector. The ordinary
documented test command selects data-vector tests. Do not refreeze or
modify likelihood snapshots merely to reorganize the test files.
The public entry point is `EXAMPLE_EVALUATE_COVARIANCE.ipynb` in LSST Y1.
Expose one covariance `accuracy_boost`, resolving numerical controls in a
shared helper; do not ask ordinary notebook users to tune a list of grids.
**Boost 1 must be usable.** Each project's `covariance/default.yaml` owns
the fine-tuned base controls needed for its bins and scale range. Establish
their convergence against a high-resolution calculation and further
refinement; a fast smoke configuration must not be the public default.
Study that project's likelihood YAML accuracy choices when setting the
starting baseline, without assuming data-vector convergence certifies a
covariance. Keep test-only small grids explicit in tests.
The global boost multiplies every internal refinement, rather than
replacing or bypassing it: base factors 2 and 3 become effective factors 4
and 6 when the global boost changes from 1 to 2. This applies to
internally tuned non-Gaussian and window tables and shared core reader
refinements. The matching likelihood-side non-Limber boost and endpoint
rules are in the skill's "Accuracy knobs" section.
**Quadrature is separate.** `integration_accuracy` selects GSL rules
through an explicit level ladder, independently of `accuracy_boost`.
Do not multiply rule orders by the global boost or expose arbitrary rule
sizes in project defaults. The native GSL allocator supplies the rules;
there is no custom composite replacement. All fixed-rule ladders cap at
8192 nodes. Ordinary covariance panels retain their minimum order; the
Wynn low-mass tail has its documented lower-order exception.
Python-prepared production integrals obtain the same rules through the
C++ binding; independent references may generate their own rules.
Physical angular panels remain part of the integral definition.
Level zero must be useful: compare every consuming sector with higher
levels and verify stability of the final refinement. Current controls and
evidence are in `covariance_defaults.md` and
`integration_accuracy_4096.md`.
Keep this level unchanged under global table refinements.
For covariance interpolation, multiply interval counts, preserving
existing interpolation nodes under doubling; divide finite-difference step
sizes by the boost. Do not multiply fixed physical bin edges or survey
inputs. Expose and save both base controls and resolved effective
settings, and test non-unit internal factors as well as defaults. For
example, verify base factor 3 at global boosts 1 and 2, not only powers
of two. Any implementation limit must raise a clear error, never silently
cap a resolution and make the global boost ineffective.
The notebook must compute several boosts and show changes in the
covariance, its error bars and relative modes. A largest tested boost is a
comparison reference, not an automatic claim of convergence. Covariance
READMEs follow Cocoa's numbered contents, anchors, assumptions and Step
flows; teach setup, compilation, notebook execution, accuracy changes and
separate tests.
Commit completed pieces incrementally; avoid commits of many thousands of
lines. Keep mechanical test moves separate from numerical changes.
Shared covariance plotting belongs in `cosmolike_notebook_utils`; consult
Krause's papers for interpretable layouts, cite exact figures, and render
and inspect the resulting panels. The plots must preserve signs and
visibly mask undefined ratios, never repair eigenvalues or fabricate a
missing component. See `covariance_notebook_workflows.md`.

## Cross-lens coverage and SSC interpolation

The shipped Roman matrix's negative-eigenvalue localization and a
controlled legacy interpolation failure are recorded in
`covariance_roman_negative_modes.md`. When diagnosing negative
eigenvalues, distinguish the full matrix from the likelihood selection and
trace the responsible scales and components without clipping modes.
The same record finds zero NG between different lens bins despite window
overlap; combining lens families introduces the failing mode. Never copy
the legacy writer's equal-lens-only NG rule into the rewrite. Compute
cross-lens covariance terms even when those spectra are absent from the
data vector; their C implementation stays covariance-owned.
Use the legacy failure to design regression tests: recompute physical
cross-lens responses, retain complete subblock coverage, and check full
and selected total matrices. Historical attribution of the legacy file is
not a prerequisite for developing and validating the new covariance.
For SSC, interpolate common responses before forming their weighted outer
products. Do not independently interpolate auto/cross covariance blocks
with inconsistent value/log prescriptions and assume positivity survives.

## Published timings

Published covariance timings use the **production CLI** and each project's
shipped evaluate YAML. Measure complete G + SSC + cNG construction,
including first-use tables, on a quiet machine with sequential runs.
Distinguish that interval from startup/CAMB and file writing. Label a
joint cluster Limber example separately from galaxy/shear non-Limber
examples. Notebook wrapper timings are a different baseline; quantify
conversion overhead with matched inputs and identical output checks.
Current seven-project measurements and the matched interface comparison
are in `covariance_cli_timing.md`.
Published runtime tables and matched CLI/wrapper speedup factors live in
Cocoa's main README; project guides name it in words, never by a link into
another repository (Cocoa maintenance skill, Section 3.0a). Routine timing checks do
not automatically replace the published values. Put the CLI/exploration
warning in the covariance guide, not at the top of the project README.
Explain that notebook array-conversion overhead is separate from the
shared C kernels without duplicating timing numbers across projects.

## Component records

Design records and measurement logs, one hop from here:

- `covariance_rewrite.md` — the architecture contract (the hub).
- `covariance_accuracy.md` — accuracy targets, papers, grid audit.
- `covariance_defaults.md` — boost and level ladder rules.
- `integration_accuracy_4096.md` — quadrature ladders (shared with the
  data vector).
- `covariance_mass_cutoff.md` — Wynn tail rules and validation;
  `wynn_validation_20261006.md` — the regression sweep.
- `covariance_halo.md` — the halo module contract.
- `covariance_perturbation.md`, `covariance_operators.md`,
  `covariance_non_gaussian.md`, `covariance_ssc.md` — component
  conventions of the connected terms.
- `covariance_mask.md`, `covariance_projection_measurements.md`,
  `covariance_survey_inputs.md` — mask, projection and survey-input
  measurements.
- `covariance_limber_batches.md` — Limber batch allocation.
- `covariance_cluster_counts.md`, `covariance_cluster_spectra.md`,
  `covariance_cluster_moments.md`, `covariance_cluster_joint.md` —
  cluster components, localization and the joint forecast.
- `covariance_nonlimber_ia_plan.md` — non-Limber and IA scope.
- `covariance_gaussian_scaling.md`, `covariance_halo_scaling.md`,
  `covariance_connected_scaling.md`, `covariance_survey_scaling.md` —
  scaling measurements.
- `covariance_optimization_review.md`, `covariance_four_halo_power.md` —
  rejected-experiment evidence.
- `covariance_roman.md`, `covariance_roman_timing.md`,
  `covariance_roman_negative_modes.md` — Roman conventions, pilot timing,
  negative-mode findings.
- `covariance_cli_timing.md` — published CLI timings.
- `covariance_interface_rollout.md` — interface/wrapper rollout record.
- `covariance_didactic_review.md` — the module-wide didactic pass.
- `covariance_des_physics_audit.md` — why DES code is a comparison
  target, not an oracle.
- `covariance_notebook_workflows.md` — the portable notebook contract.
