---
name: cosmolike-dev
description: >-
  Development, optimization, review and debugging of CosmoLike/Cocoa C and
  Python. Use for C patches, hot loops, OpenMP/SIMD, GSL, FFTW/FAST-PT,
  nondeterministic chi2, perf benchmarks and performance claims. Applies to
  Limber and non-Limber calculations, TATT, NLA, 3x2pt, Legendre sums,
  tomographic C_ell, halo models, HOD, 3PCF and fastnc, even without
  optimization work.
  Also covers cosmolike_notebook_utils (data-vector and covariance plotting,
  CAMB and Fisher helpers), shared_test_units/, and each project's likelihoods,
  notebook wrappers, notebooks, tests and scripts.
---

# CosmoLike Development

## Golden rules (check every change against these)

1. Runtime is critical for MCMC, evaluate, Nautilus, minimization and profiles.
   Per configuration, save 25 focused and 25 broad-prior draws with **cosmology
   and nuisance parameters varied together**. Use a fixed seed and reuse the
   exact rows across candidates. Take the focused sample from posterior draws
   or a Fisher approximation. Keep every point, focused or broad, inside the
   emulator-friendly region (cocoa-maintenance skill, section "The
   emulator-friendly region for tests"). Preserve known failures separately.
   Prefer these samples (and the N-models and E5 points that section
   lists) to a sample of a check's own: points far from the fiducial
   usually belong to the N-models check.
   The focused sample sets the minimum acceptable MCMC accuracy. At each
   focused point require $\Delta\chi^2=\delta d^\mathsf{T}C^{-1}\delta d
   <0.2$ against a stable refined prediction with the same parameters, mask
   and full retained-bin covariance. Report broad-prior errors at the MCMC
   setting and at the postprocessing setting. The script takes it from the
   candidates at least as strict as the MCMC setting of each configuration it
   tests (a tolerance no larger, every other control no lower), in a fixed
   order of expected cost: the first with Δχ² below 0.2 at every broad point
   or, if none passes, the one whose largest per-configuration median Δχ² is
   smallest, with a warning that lists the points not below 0.2.
   Broad-prior failures, however many, do not by themselves require a slower
   MCMC default: the test reports and plots them with the number of failing
   points, and the user decides whether to request more precision or to
   correct the broad points in postprocessing.
   The accuracy figure shows the broad draws and the focused points
   together, as lsst_y1's accuracy_nmodels75 figure does: Δχ² against Ωm
   with the 0.2 line, and the (Ωm, A_s) plane with the Fisher contours.
   The focused sample uses the model of the example the test runs (ΛCDM
   when that example fixes w and wa, as lsst_y1's example 2 does), and the
   contours are that model's Fisher contours, centered on the fiducial.
   Fixed-nuisance tests isolate mechanisms.
   Selection: the script tests candidates in a fixed order written in it
   (expected cost; local probe controls before global boosts). The base is the
   first candidate in that order that passes at every focused point (the
   starting set only if it passes); if none passes, the script fails and lists
   the failing points. Higher accuracy wins when it costs little: the script
   selects the last candidate in the order that passes, is stricter than the
   base (every control at least the base's, one higher), has a median gain of
   at least 0.1 (the base's median Δχ² minus the candidate's, over the focused
   or over the broad points), and adds, in CosmoLike time and in CAMB time
   each, under 10% of the base or under 0.01 s per evaluation. The added time
   is measured against the base, never chained. All selections whose controls
   one example carries share one such budget, in CosmoLike time and in CAMB
   time each, measured in committed times from the combination of their bases
   (settings combine at each control's most accurate value); for a w0wa
   example these are its w0wa selections, and the budget starts from the ΛCDM
   bases. Over budget, the selections that add time where it is over return to
   their bases in order of the smallest median gain (focused or broad,
   whichever is larger) until the setting fits; the re-timing step times each
   combination in that order. Bases never return; the guide reports any cost
   over budget. The final combined setting goes in the yamls by rule 11 and
   must pass at every focused point, or the script fails. For a w0wa example,
   the ΛCDM setting is tried first on the w0wa focused sample and kept if it
   passes; otherwise the base is the first passing candidate at least as
   strict as the ΛCDM setting. The guide reports how much slower ΛCDM would
   run with the w0wa setting.
   CosmoLike and CAMB are timed separately (one warm-up, ten changing
   points, same workload, actual OpenMP threads, one BLAS thread; EMUL2
   examples have no CAMB time), committed in the
   script's record for every candidate with a hash of its settings; a
   missing or mismatched entry fails the run. Re-timing is a separate
   explicit step, outside the guide's reproduction order. Timings taken
   during a run are reported and never select. Keep configuration changes
   explicit; the test must not rewrite YAMLs. Check bitwise equality when
   expected and determinism across calls and threads.
2. Fisher convergence starts at the actual ordinary MCMC settings (native
   and CAMB), with the ordinary non-Limber cap. Disable both non-Limber
   early exits for every five-point derivative, including the baseline.
   Build the full baseline once. Use a short global High/Higher/Highest
   ladder with the approximate FoM formula and selected refined columns only.
   The local-multiplier runtime search is for ordinary inference. When ordinary
   settings change, rerun the cheap screen from the new baseline. Keep an existing E5 contour
   calibration separate. The LSST Y1 and Roman real non-Limber cap is 225.
3. Use the converged Fisher settings for derivatives. For E5 and every
   emulator-versus-CAMB comparison, both predictions use the ordinary MCMC
   settings. Keep the E5 benchmarks in `tests/fisher_reference` at that
   accuracy. The postprocessing setting is the one the rule 1 script
   chooses.
4. EMUL2 (`use_emulator: 2`) — the hybrid emulator — means CAMB is out of the
   game: no EMUL2 run, example, chain or sampler configuration involves CAMB
   (no CAMB background, distances, σ8 or growth; no emulator option that
   pulls from CAMB). Emulator-accuracy verdicts (E5 included) evaluate the
   full EMUL2 route against a separate CAMB-only evaluation. Tests may build
   a mixed candidate (CAMB background + an emulated matter power) only as a
   diagnostic that separates the matter-power emulator's error from the
   other emulators' errors — never as the accuracy verdict and never in a
   run. Emulator support is enforced by prior-block cuts and the
   background_caps likelihood. All projects intersect their own analysis
   priors with 0.89 ≤ n_s ≤ 1.04 and Ω_m < 0.475. Preserve tighter priors.
   For a derived Ω_m, enforce the cut on the provider value. Record the
   bounds of the actual draws with saved comparisons and forecasts.
   Both routes use Cocoa's default nonlinear model, HMCode2020
   (`halofit_version: mead2020`), the hybrid emulator's model and the
   more precise one; Takahashi is not used for new work and remains only
   as provenance (earlier shipped covariances, data-vector emulators
   trained on it, external code-comparison inputs).
5. Shared physical quantities (growth factor D(z), σ8 and S8, P_cb, distances,
   Ω_X(z)) come from the shared implementation (the cosmolike core, the emulator
   theory blocks), never from a private re-derivation in a project. A project
   review compares their values numerically with lsst_y1 at one shared point and
   states what it did not compare.
6. Projects stay consistent. lsst_y1 is the reference for layout, physics choices
   and defaults; any difference carries its project-specific reason next to it.
7. Fable writes every README, doc, docstring, comment block and notebook
   markdown cell. Code agents change code and keep only minimal comments next to
   it. Every code change gets a review pass, repeated until clean.
8. Tests: no monkey patches; every test must be able to fail.
9. No untraceable numbers: every number in a README, note or skill is printed by
   code in the repository or held in a committed record. Where a project has
   `tests/data_vector/update_readme_results.py`, write the result tables of
   its `tests/data_vector/README.md` with that script's `--install`
   (rule 18); `shared_test_units/MAINTAINERS.md` of Cosmolike Core names
   each table still copied from a record by hand. Keep the values a run measures or selects out of the prose. Fable
   writes the prose (rule 7); the script writes only the table rows. Before
   committing regenerated tables, have a fresh agent check their numbers
   against the records, the formatter code and the notation of the Cocoa
   maintenance skill, Section 3.1.
10. READMEs and skills describe the current state: no history, "superseded"
    notes or people's names. Avoid dates where possible: keep a date only when it
    is part of a name the reader needs (a data release, a publication, a file or
    folder the code reads); a measurement stays without the date it was taken.
11. Pin every setting explicitly, today's default included: defaults drift and
    break every example built on them. Each likelihood class yaml
    (`likelihood/*.yaml`) declares every CosmoLike option its code reads, with a
    comment a student can follow; every CAMB block states every CAMB extra_arg
    the run depends on (the theory has no class file); likelihoods call every
    setter explicitly; a review flags any setting left to a code default. CAMB's
    own default N_eff is 3.044 while Cocoa uses 3.046, so a block without an
    `nnu` line silently runs at 3.044. Example yamls stay short: their
    likelihood block lists only the options whose value differs from the class
    yaml, each with its comment, plus one line pointing to the class yaml for
    the rest. The class yaml carries the CosmoLike options of rule 1's w0wa
    selection for its own probe combination. A class yaml with no w0wa
    selection of its own takes that of the cheapest combination with a w0wa
    selection that contains it: the lowest committed rule 1 CosmoLike time
    at its selected setting, among combinations that compute every block of
    its data vector with the same samples and bins (3x2pt, not 6x2pt, for
    2x2pt). If none has one, the tests select w0wa for the largest
    combination; until then the class yaml keeps the cheapest containing
    ΛCDM selection, listed as missing in the tests guide. An example whose
    selection differs overrides the options that differ in its own yaml
    (for ΛCDM, an explicit optimization), with a comment naming the
    selecting test; every yaml of that example (EVALUATE and each sampler
    folder) carries the same override (a post/ yaml may raise it to rule
    1's postprocessing setting), and its tests, benchmarks and Fisher
    ladders read it, never the class default.
12. Never push. Commit only in the repository you mean
    (`git rev-parse --show-toplevel`).
13. Check every setting before an expensive run. Before starting anything
    longer than a few minutes (a job queue, a FoM ladder, a Fisher reference,
    E5, N-models, a refreeze), list every configuration the run reads —
    benchmark yamls, frozen configurations, fixtures, and every configuration
    the code derives at runtime (copies, merges, temporary yamls) — and check
    each against the current standard: `halofit_version: mead2020`, `nnu` and
    `standard_neutrino_neff` 3.046, each example's pinned CAMB set, MCMC
    accuracy for route comparisons, Fisher settings only for derivatives, the
    non-Limber early exit off in derivatives. Check twice: once in the files
    (grep the keys in every configuration read) and once in the settings the
    run itself records (its `numerical_settings` output from a short first
    stage, or a dry run). A run whose configurations were not checked is not
    started, and results from a configuration that fails the check are not
    reported.
14. Tests are reproducible end to end by running the committed scripts:
    seeds, test samples, candidate orders and thresholds are fixed in them,
    and no step of a run waits for a decision by a person or an agent ("if
    it fails, investigate" is not a step; a script that scans and selects
    is). Timings never choose, except rule 1's committed times. The tests
    guide lists every script in reproduction order, with rule 1's re-timing
    step listed separately. Every proposal for a new test or study states
    how it meets this rule.
15. Skill edits are gated, typos included. Before changing any
    agent-instruction file (anything under .claude/skills/, a project
    AGENTS.md or .claude/CLAUDE.md), write the edit as removed and added
    lines in a brief with the maintainer's request in their own words. A
    fresh adversarial subagent (never a fork; model named as the delegation
    rules require) reads the whole of each file the edit touches and every
    copy or restatement of the rule, and tries to show that the edit
    misreads the request, contradicts or duplicates another rule, changes
    an earlier ruling, leaves a loophole, is unclear or is longer than the
    request needs, giving file, line and a replacement. The adversary
    reports the edit's net added lines per file. Added agent-instruction
    text beyond the request stays only if it prevents a likely mistake.
    Removing text is a change too: the adversary checks what the removed
    text was for (an exception, a pointer) before it goes.
    If the adversary raises any problem, fix or answer each and run another
    round with a fresh adversary. Never more than three rounds. Points
    still open after the third round, and any the adversary leaves to the
    maintainer, go to the maintainer, and the reply lists every problem
    with its fix or answer. The parent never settles them, and the files
    stay as they are at each disputed point until the maintainer rules.
    Apply the text to every copy of the rule. Only the parent applies these
    edits; workers, Fable included, return proposals. Show the maintainer
    the final diff, never a summary.
16. Changes that feed expensive runs are gated. Before any change
    (tests/, shared_test_units/, a yaml, a likelihood or core code) that a
    run longer than a few minutes (rule 13) will use, write the change and
    the run, with its rough cost, in a brief quoting its reason (the
    maintainer's words, or a finding that passed the triple check in
    "Reviews: writing and receiving"). Rule 15's rounds follow; each fresh
    adversary also checks every configuration the run reads. These rounds
    are the change's rule 7 review, and a code agent applies the change.
    The run never starts before the last round or while a finding is open.
17. Bash scripts (installation scripts, test drivers, sbatch files) use
    bash 3.2 syntax, which every system runs (no associative arrays,
    `mapfile`, `${v,,}`, or `"${a[@]}"` of an empty array under
    `set -u`). They call only bash, `sh`, bash builtins, `conda`, GNU sed,
    what the cocoa conda environment holds on every platform (coreutils,
    python, pip and the tools pip installs, `mpirun`, git, git-lfs, wget,
    curl, make, cmake, compilers, `xz`), and `find`, `tar`, `unzip`,
    `patch`, `awk` and `grep`, each with options all common versions
    share. Never add a command outside these, such as `flock`.
    Sbatch files may also call the cluster's `module` and `hostname`.
    Python and pip run only from the .local environment that
    start_cocoa.sh activates (`python`, `${PYTHON3}`, `${PIP3}`,
    `${ROOTDIR}/.local/bin/python`), never from conda (`conda run`,
    `$CONDA_PREFIX/bin/python*`, `${GLOBALPIP3}`), except
    `${GLOBALPYTHON3} -m venv` in setup_cocoa.sh, which creates .local.
    On an import error, fix the interpreter, never PYTHONPATH or the
    Cobaya install.
18. Project READMEs, and the shared test units README they send readers
    to, are written for an advanced undergraduate who runs the code, not
    for its maintainer. Every script of a project, the covariance build
    and the shared cosmolike_core scripts a project runs included, writes
    below the project's `chains/` folder by default; only an option or
    script whose job is to write into the repository (`--install`,
    `--write-yamls`, `publish_run.sh`, `generate_frozen_reference.py`)
    writes there (`tests/`, `data/`, a README, a yaml). A README gives the
    full path of `chains/` once, near the top, then starts output paths
    in prose at `chains/` (`chains/native_integration/`); commands keep
    the full path. It never explains those options or scripts, nor lists
    them in its file tables or rule 14's order: they stay for the
    maintainer's agent. **Whoever adds, changes or removes such an option
    or script updates its documentation in the `MAINTAINERS.md` of that
    part of Cocoa** (for the test tools, `shared_test_units/MAINTAINERS.md`
    of Cosmolike Core), which no README links. A reader copies a result
    from `chains/` into the repository.

The detailed sections behind these rules: rule 1 — "Core principles", "Designing a
data-vector check" and the validation protocol below; rule 2 — "Fisher derivatives for publication";
rules 3 and 4 — the cocoa-maintenance emulator section (pointer below);
rule 5 — the physics-consistency item of the patch review checklist and
cocoa-maintenance's physics-consistency review step; rule 7 — "Which model
reviews and writes documentation"; rule 8 — `references/python.md`; rule 10 —
the skill-writing contract under "Public documentation".

## Designing a data-vector check

Guidance for keeping the checks of a project's tests/data_vector suite
coherent (rule 1 sets their samples). A check may depart from it when it
needs to; the guide then says why.

- One question, one cosmology. Prefer one question per check, with every
  part of it in the cosmology its own or its group's heading names; two
  halves in different cosmologies read better as two checks. A later
  check usually starts from the settings an earlier check chose instead
  of selecting them again (the advisory one-knob and all-knobs scans
  stay).
- Matched comparisons. The two sides of a comparison should differ only
  in what is tested, every other setting at its MCMC value. The record
  states the settings of both sides; a departure from the MCMC values is
  stated in the record and in the guide.
- A producer and a running step for every record. Each committed record
  should be rewritten by a committed script that a running step of the
  guide calls; a record without them gets them, or goes to the
  maintainer.
- Coverage in the summary table. Map each recommended setting to the
  check that chooses it; the guide's summary table states each setting's
  coverage (the check, "partly" with a link, or a gap). Quote the setting
  the record selects, not one chosen by hand.
- Accuracy criteria and regression guards (core principle 1): call a band
  around a stored value (for example ±10%) a regression guard, so that it
  does not read as the accuracy criterion.
- Cost diagnostics (cost reports only, never rule 1's committed candidate
  times): one point fixed in the script by a stated rule is usually
  enough, timed with one call per configuration after an untimed warm-up.

## Terminal output for test scripts

Follow `setup_cocoa.sh` and `compile_cocoa.sh`. Open each stage with its
number and purpose. For each group, print the following in order.

1. Align the group name and counts, including zeros, as
   `Baseline YAMLs    N checked, P passed, F failed`. Count completed
   checks once. Give elapsed time in seconds when available.
   Report skips separately and exclude unrun checks. Count each baseline
   YAML once, even if several keys fail.
2. Explain what the group verifies in one short sentence, even on success.
   Use bullets for the settings, operations or samples checked. Name the
   settings explicitly and avoid unsupported claims such as “every setting”.
   For point reproducibility, say that the script regenerates parameter
   points from the original seeds and compares their coordinates with the
   saved values. List the Fisher-region and broad-prior counts separately.
3. Print one `FAIL` entry per failed check. Name the file, test or point,
   explain the cause, give observed and expected values when available
   and say how to fix it. Identify missing explicit baseline settings
   by key. Omit individual success lines.

Use the point categories defined in the project's README overview
(fiducial, focused, broad, held). Name the category with the count.
Label table columns and comparisons. Round displayed Δχ² as in the
corresponding README table, preserving full precision for decisions
and records. List selected settings one per line with aligned values.
Name the non-Limber check and explain in one or two lines how the
controls it varies affect the calculation. Use non-Limber ℓ_max in prose and
`lmax_nonlimber` in settings. Distinguish testing a setting from testing
its reference. Say whether this run's YAML copies changed or already
held the selection. Identify them as copies in the run folder under
`chains/`, distinct from the project's defaults.

Separate FoMs computed from the full baseline Fisher matrix from the
stability check. Show the actual controls for the baseline and each
refinement. For each refinement, show the largest absolute percentage
change in estimated FoM from the preceding row, over the applicable
targets. Explain the selection against stricter settings and refer to the
README for the method. If the conditional ΛCDM figure of merit is
skipped, state the actual w₀ and wₐ
and why the check needs w₀ = −1 and wₐ = 0.

Close each stage with totals and elapsed seconds. End a successful step
with only `DONE` on its own blue, underlined line. Keep the time with
the result, without a second timer. Mark failures `FAILED`, give the step
log path and stop on blocking failures. Say when the run continues.
Keep filenames, script and YAML paths, commands, MPI bindings, rank
timings, hashes and routine installation notices in the logs unless
needed to diagnose a failure. Print the log directory at startup.

When `ROOTDIR` is set, display paths under its projects directory as
literal `${ROOTDIR}/projects/…` for copying into a shell. Leave unrelated
text, other paths, executed commands, raw logs and records unchanged.

Use a blue background for stage headings, bold blue for group names,
green for passes, red for failures and their reasons, yellow
for warnings and the default color for other explanations. Keep
redirected output plain.

## Shared contracts (in the Cocoa maintenance skill)

Two contracts shared by the whole Cocoa tree live once, in the Cocoa
maintenance skill. From this skill's directory the file is
`../../../../../../../.claude/skills/cocoa-maintenance/SKILL.md`; the
golden rules block above sits at its top too (anchor
`#golden-rules-check-every-change-against-these`).

- **Emulator accuracy and cheap FoM tests.** For `shared_test_units/` and the
  shared Fisher helpers, read its section "Emulator accuracy and cheap FoM
  tests: keep their purposes separate" (anchor
  `#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate`):
  the EMUL2 scope, the fixed emulator benchmark, the cheap FoM screen and
  the cost and parallel-execution checks. Do not duplicate this machinery
  in projects.
- **Required Cocoa likelihood pattern.** Before editing any likelihood, read
  its section "Required Cocoa likelihood pattern" (anchor
  `#required-cocoa-likelihood-pattern`) and its "Do not overengineer"
  section (anchor `#do-not-overengineer`).

Core-only additions to the likelihood pattern:

- Do not recreate a `cosmolike_3pcf` Python package. Fixed quadrature,
  aperture row grouping, spectra packing and operator decomposition use the
  existing native interfaces. Survey input loading follows the project
  likelihood; matter prescriptions live in `theory/`; Fisher and covariance
  statistics in the existing notebook utilities. Numerical initialization
  is C++.
- Keep the existing numerical validation and cache-invalidation checks; do
  not surround them with a second Python framework. A new generic
  framework, attribute-sealing mechanism or notebook protection system is
  not an improvement merely because it can be written. Before adding a
  helper, identify the concrete calculation it serves and inspect the
  corresponding existing implementation. Documentation should explain that
  calculation, not teach a new programming model invented for one project.

CosmoLike development connects physical equations to accurate, efficient
numerical calculations. Establish the model, units and approximations before
changing an algorithm. Explain why the discretization, interpolation and
parallel layout are appropriate for the quantities being computed.

Optimize measured bottlenecks by reusing shared calculations, organizing
memory access and assigning independent outputs to workers. Validate numerical
accuracy separately from performance: agreement with a stored result checks
regression, refinement checks numerical stability, and an independent physical
reference checks the model. A speedup is useful only within those constraints.

Before writing any optimization, read `references/patterns.md`.

Before reviewing any patch, read `references/pitfalls.md` — it is the catalog
of bugs this codebase has actually had, and doubles as the review checklist.

Before comparing CosmoLike with another code, adding a numerical knob, a
table grid or an allocation, timing cache-keyed code, fixing a core bug or
reviewing C code, read `references/general_lessons.md`: layered
comparisons, runtime knobs, the two-grid principle, Ntable-keyed
allocation, honest timing, the C review rules and the rules for a core fix.

## Where things live

| topic | reference | read when |
|---|---|---|
| optimization catalog (precompute, hoist, vectorize-last) | `references/patterns.md` | before writing any optimization |
| the bug catalog that doubles as the review checklist | `references/pitfalls.md` | before reviewing any patch |
| the Python style contract | `references/python.md` | before writing or reviewing any Python |
| cached-static invalidation: the two-tier rule, failure classes, the setting-sequence test suite | `references/state_invalidation.md` | before adding or keying any file-scope static |
| quadrature rule ladders and measured rule accuracy | `references/integration_accuracy_4096.md` | before changing a GSL rule ladder |
| retirement of the scalar SIMD fallback switches | `references/simd_retirement.md` | before proposing a scalar production path |
| UV-fraction scale cuts | `references/scale_cuts_uv_fraction.md` | before changing `gg_kwin` or the Fourier scale-cut driver and wrappers |
| low-rank non-Limber gg and the cross-bin pair machinery | `references/lowrank_gg_cross_pairs.md` | before changing thin-bin clustering code |
| nonlinear Kaiser terms of the gg engines | `references/nonlinear_kaiser.md` | before changing `nl_kaiser_*` or its templates |
| the growth factor: physics, every consumer, measurements | `references/growth_factor.md` | before changing or explaining D(z), f, the IA 1/D factors |
| halo fields with massive neutrinos: P_cb vs P_mm per consumer, concentration growth | `references/halo_fields_neutrinos.md` | before changing sigma^2(M) or a halo-model consumer |
| sigma(M, z) FFTLog: design, implementation, measured checks | `references/sigma_fftlog_implementation.md` | before changing the variance tables |
| halo-model numerics: quadrature, tables, splines, accuracy protocols | `references/halo_numerics.md` | before changing halo-model numerics or its knobs |
| the halo-model option menu | `references/halo_model_options.md` | before adding or selecting a halo-model option |
| optional Akima histogram n(z) | `references/nz_histogram_akima_option.md` | before changing the histogram readers |
| two-point covariance work, all of it | `references/covariance_overview.md` | before any covariance work; it routes to every `covariance_*.md` component record |
| 3PCF hub: components, adapters, verification limits | `references/threepcf.md` | before any 3PCF work |
| 3PCF state, caches and accuracy controls | `references/threepcf_state_and_accuracy.md` | before changing 3PCF numerics or notebook reuse |
| 3PCF notebooks and comparison policy | `references/threepcf_notebooks.md` | before 3PCF plots or source comparisons |
| 3PCF CLI timing policy | `references/threepcf_timing.md` | before timing 3PCF against LSST Y1 |
| 3PCF FFT plan reuse | `references/threepcf_fft_plan_reuse.md` | before touching 3PCF FFT plans |
| archived 3PCF design study (25 files) | `references/threepcf_study/` | provenance only; its proposals are not features |
| archived unresolved-population study | `references/schmidt_unresolved_population.md` | provenance only |
| recreating a project's test suite after transfer | `references/project_test_transfer.md` | when porting tests to a new survey |
| dated refreeze history | `references/refreeze_20260928.md` | when a frozen reference changes |
| Docker and GPU containers | `references/docker-reference.md` | before any Docker work |
| which file holds which function, type and table | `references/code_map.md` | before naming a location; after moving, splitting, merging or renaming a file |

**Invalidation rule.** A cached static has two tiers and both have
complete keys. The allocation tier compares every size its mallocs
use — directly, as integers, when the size has no dedicated nonce
(bin counts, pair counts, rank, caps, thread counts), through
`Ntable.random` only for grid knobs whose every setter bumps it.
The refill tier keys every input it reads: a nonce the setter
redraws, or the value itself in a key slot. Derived state (masks,
stashes) stamps the settings that shaped it and the consumer stops
with a clear message on mismatch. Every file-scope static outside
the reset structs has a reset invoked by `initial_setup`. See
pitfalls 13 and 14, and `references/state_invalidation.md` for the
full rule, the audited failure classes, the setting-sequence test
checks (LSST Y1 binds them as `TestSettingSequences` in
`tests/data_vector/test_cache_consistency.py`) and the landed fixes,
commit by commit.

Before writing or reviewing any Python — a plotting function, a notebook
wrapper, a notebook cell, a likelihood method, a test, a script — read
`references/python.md`. It is the style contract for Python in these
repositories and holds the conventions of the data-vector plotting
functions.

Before changing the k window of the gg engines (`gg_kwin`,
`set_gg_kwindow`) or the Fourier scale-cut driver and wrappers
(`C_gg_kwindow_tomo_ells`, `gg_scale_cuts_tomo_cpp`), read
`references/scale_cuts_uv_fraction.md`: the UV-fraction IR/UV split of C_l^gg,
where each engine applies the step, the per-bin thresholds and the
high-l cancellation they protect, the finite-k projection of the
one-loop white-noise constant that repairs the low-rank IR/UV split,
the cache and stash guards, the rejected pre-transform prototype, and
the measured validation and remaining limits.

Before changing the thin-bin galaxy-clustering machinery — the low-rank
non-Limber gg engine (the per-bin SVD of sqrt(P_g), `C_cl_tomo_lowrank`),
the gg cross-bin pairs (the pair list, the pair Limber batch with
one-loop bias, alpha_2 and magnification, the FKEM pair twin), the
correction stash between the Fourier entry points, or their setters and
bindings (`init_lowrank_nonlimber_gg`, `init_gg_cross_pairs`,
`init_lmax_nonlimber`) — read
`references/lowrank_gg_cross_pairs.md`: the method, the DD-output
contract the splice depends on, the block memory design, the caches,
nonces and resets (the cross-pair storage guard keys every size it
allocates), the cap dependence of the decomposition's ln k grid, the
thread-safety rules, and the remaining limits.

Before changing the nonlinear Kaiser terms of the non-Limber gg
engines — the switch `use_nonlinear_kaiser_GG` and its binding
`init_nonlinear_kaiser_gg` (yaml key `nonlinear_kaiser`, default 0),
the one-loop velocity templates `get_FPT_kaiser` (the `FPTkaiser`
table), the loop rows and template blocks of the three gg engines
(`nl_kaiser_rows`, `nl_kaiser_loop`, `nl_kaiser_templates_block`), or
the Limber match `nl_kaiser_limber` — read
`references/nonlinear_kaiser.md`: the separability argument and the
Theta = -div v/(aH) convention (f once per velocity leg), the template
quadrature and its grid, the cache keys and row-count guards, the high-l
convention (the halofit hand-off stays; E3's headline swap drops it) as
a recorded design choice, the measured validation against the E3
projections, and the remaining limits.

Before changing or explaining the growth factor (growfac, f_growth, the
G_growth table the likelihoods build), the IA amplitudes (1/D, 1/D^2), the
one-loop D^4 factors or sigma(M, z) = D sigma(M, 0), read
`references/growth_factor.md`: where each D comes from physically, every
consumer by function, why the table's sampling k (5e-4/Mpc, a horizon
scale) matters at w != -1, and the measurements behind it (dark-energy
perturbations on/off, the k scan, neutrino mass dependence vs Eisenstein &
Hu 1999).
Before changing sigma^2(M), the halo-model consumers (mass function,
bias, concentration, HOD, cluster counts) or anything that chooses P_cb
vs P_mm, read `references/halo_fields_neutrinos.md`: which field each
consumer needs with massive neutrinos, the state of the halo-model fits, and
which growth factor the D^1.15 of the Bhattacharya concentration takes
with neutrinos (no paper says; recommended: the cb growth at halo scales
in both the prefactor and nu).

**Neutrino halo model.**
Design, implementation and measured checks:
`references/sigma_fftlog_implementation.md`.
The C FFTLog tables expose both matter and cb variances and mass slopes
at (M,a). Halo statistics always use cb; `halo_matter_field` is retired.
Concentration uses D_cb(M,a) = sigma_cb(M,a)/sigma_cb(M,1). The M200m
radius and lensing mass weight retain total matter. Serial FFTW planning,
reused plans, and complete (field,a) rows follow the non-Limber design;
a split collapse(3) experiment was slower at 1, 4 and 8 threads.
The independent DES reference retains its external non-halo growth
convention; changing that convention and the future CosmoCov halo
implementation remain separate decisions. p_mm/p_my/p_yy remain outside
the compiled code. The cfastpt frequency-window comments already describe
the tapered top fraction correctly.

**Three-point predictions and joint covariance.** Before work on fastnc,
3PCF, third-order aperture statistics, or their two-point cross-covariance,
read `references/threepcf.md`. It records the implemented C components,
the production/notebook adapters and their verification limits, then routes
to the portable 25-file design study in `references/threepcf_study/`.
Both the mean and its covariance numerical work belong in
`cosmolike/3pcf/`. Archived proposals are not completed features; retain
separate DES Y3 and Y6 reproduction and forecast configurations.
Project integration must follow lsst_y1's layout and calling
conventions. Keep survey likelihoods in `likelihood/`, generated
products in ignored `chains/`, and project-specific scripts in `scripts/`.
Numerical preparation belongs in the existing C++ interfaces. Shared
statistics and plotting belong in `cosmolike_notebook_utils/`; matter
prescriptions belong in `theory/`. Do not introduce a separate project framework;
straightforward repeated code is acceptable. Inspect the matching existing
example before writing a launcher, YAML or notebook workflow.
For numerical controls, cache invalidation or notebook reuse, also read
`references/threepcf_state_and_accuracy.md`: it maps allocation sizes,
refill values and reset behavior onto the model/plan owners, documents the
global and stage-specific boosts, and names the fresh-process state tests.
For shared plots, original-source comparisons or DES Fisher notebooks, read
`references/threepcf_notebooks.md`: it separates array presentation from
physical calculations, specifies BLAS/OpenMP ownership, and identifies the
survey and estimator assumptions a comparison must retain.
For CLI timing against LSST Y1, read `references/threepcf_timing.md`:
it defines changed physical points, excluded CAMB preparation, thread
ownership and the timing-only source policy.
Preserve the distinction between upstream finite-operator comparisons,
independent physical references and survey-level reproduction claims.

**Two-point covariance.** Read `references/covariance_overview.md` before
any covariance work — writing, reviewing, timing or documenting it. It
holds the standing rules (the `cosmolike/covariances/` layout and `_cov.c`
naming, offline-only generation, unconditional SIMDe, the interface/wrapper
layering, the optional covariance build, the accuracy and scaling policy,
and the rejected optimizations that must not come back) and routes to every
per-component `covariance_*.md` design record and measurement log.
For Gaussian Limber spectra, enforce its shared radial quadrature rule.

**Notebook C++ wrappers.** Follow the cluster halo wrappers
(`ncl_richness_cpp` and its neighbors) and the Limber spectra wrappers
(`C_ss_tomo_limber_cpp` and its neighbors): numeric inputs, results and
working arrays use `arma::Col`, `arma::Mat` and `arma::Cube`, with named
axes and units.
Keep Python conversion in the binding files. Copy inputs without mutation;
CARMA exports the Armadillo results at the return boundary. Do not
use `py::array_t` aliases, `std::vector` numeric containers, or vectors of
row/plane pointers in notebook wrappers. If a batched C routine requires
C storage, use a short, explicit copy into/out of its ordinary workspace,
as in the data-vector wrappers; do not invent pointer-adapter machinery.
Keep callable C++ declarations in the wrapper header. Dictionaries and
tuples may group independently meaningful Armadillo results; keep
conversion at the return/binding boundary. Prefer named quantities over
packing a fourth numerical axis into a Python-specific container.
These wrappers support readable Jupyter experimentation. Copies and modest
wrapper overhead are acceptable. Production optimization belongs in the
normal interface and C kernels; never obscure the notebook API to avoid
an array copy. Preserve axis order, ownership and input immutability, and
test C-order, Fortran-order and sliced NumPy inputs through CARMA.

**Integration validation.** Refine quadrature independently of interpolation
along a fixed ladder written in the study script, up to the level it states
for the study's purpose. The script states its workload and reports runtime
and memory; higher levels run on laptops as well as servers.
The fixed-rule ladders cap at 8,192 nodes. Retain completed results and
identify the settings of each comparison reference. The highest tested
level is not automatically a converged result.

**Skill documentation.** Keep explanations needed to apply this skill inside
the skill files. Link to skill references for those explanations, rather
than to module READMEs, project studies or temporary validation notes.
The exception is the `MAINTAINERS.md` of a part of Cocoa (golden rule 18):
this skill may point to it for the options and scripts listed there.
Port the necessary equations, assumptions, acceptance criteria and measured
limits into the relevant reference. Function and test names identify code
and executable checks; they do not replace the explanation in the skill.

**Code names, not file paths.** Skill files name code the way a grep finds
it and the way it survives a move between files: by its functions, types
and symbols. The rule applies to every agent that edits the skill.

- Write rules and their reasons without file names, file paths or line
  numbers of core code. When you edit a paragraph that still names a core
  file, replace the file name with the function, type or symbol it means.
- Exception: shared test modules and check folders (`shared_test_units/...`)
  may be named by path, because a run needs the path; list 1 of the check
  keeps them current.
- `references/code_map.md` is the only place that says which file holds
  what. Other files point to it when they need a location. A change that
  moves, splits, merges or renames a file updates the map in the same
  change.
- A new snippet only shows a pattern (a cache-key idiom, a SIMDe blend, a
  test shape). Keep it short, mark it "illustrative", and never copy real
  code into it.
- Exception: an audit may cite file:line only next to the core revision it
  read (`halo.c:677 at e445c2d`); prefer function names.
- Paths outside cosmolike_core (project files, external harnesses, original
  codes, scratch scripts) stay as written.
- Dated records keep the paths they had when they were measured, as
  provenance: the study notes under `references/threepcf_study/`, the
  refreeze logs and the measurement records (a date in the file name).
- After any skill edit or restructuring, run the check from the
  cosmolike_core root (`Cocoa/external_modules/code/cosmolike_core`):
  `python3 .claude/skills/cosmolike-dev/references/check_skill_paths.py`.
  The check is informational and always exits with status 0. Fix every
  path of its list 1 (missing core paths) that points to core code;
  external, project and dated paths stay as written. Use its list 3
  (unknown names) to find a name the current code renamed or retired; most
  entries are yaml keys, project names or quotes from an older revision and
  stay; its list 4 checks the rows of
  the code map.

**Public documentation.** READMEs are
for human readers, including advanced undergraduate physics students.
Explain the physics, define symbols and approximations, and describe each
source file and how its calculation fits into the module. Cite the papers
directly. Never send readers to Claude/bot skills or untracked study
directories for an explanation; no file of Cosmolike Core sends readers
to Cocoa's local `to_reproduce/`. Port the necessary physics into the
README itself. Keep machine-local library paths, build commands, internal
benchmark recipes and technical rationale in the skill references. Keep
execution history in separate logs, not in maintained explanatory references.
Document test suites in public documentation when they are reproducible
from the repository; do not present a developer's external harness as a
public test interface. State implemented capabilities and remaining limits
without turning the README into a development log. Dated refreeze
history lives in `references/refreeze_20260928.md`, not in project test
READMEs. The project-transfer script deletes a donor's tests/ folder;
recreating the suite for a new survey follows
`references/project_test_transfer.md`, the recipe the projects/README
tells users to hand an AI assistant. Per-project results of a shared
check go in each project's tests guide, never in the core READMEs (Cocoa
maintenance skill, Section 3.0a).

Cocoa's maintenance skill governs shared README layout. Project main
READMEs summarize tests and covariance capabilities and link to the
respective guides; numerical details stay in those guides; commands stay
there or in a shared Running section (Cocoa maintenance skill, Section 3.0b).
Introduce optional studies as a bullet at the top of `tests/README.md`.
Keep their instructions in `tests/studies/README.md`, generators beside
that guide and published outputs in `tests/studies/results/`; ordinary data-vector
figures and generators belong in `tests/data_vector/`.
Split accuracy explanations by control, with short paragraphs, code
blocks and tables. Define mathematical factors and summation indices
explicitly for students. Apply common layout changes across projects
without copying project-specific limitations into unrelated pages.

Write every skill Markdown file, including supporting references, as
impersonal technical exposition. Organize it around the problem, assumptions,
method, evidence, limitations and reusable conclusions. State requirements
and their rationale directly; do not narrate requests, approvals, sessions,
commits or the sequence of work. Preserve scientific citations and dated
measurement provenance. Describe rejected approaches only when their failure
explains a useful design constraint, with detailed records linked separately.
Replace superseded status and results rather than appending a new diary entry.

**Fisher derivatives for publication.** Fisher derivatives use five-point
stencils; a term linear in its amplitude uses an exact template. Two
accuracy tiers stay separate. Exploration runs may use fast settings;
final figures and quoted numbers use settings converged in a dedicated
study in the project's `tests/studies/`, above the MCMC settings that
meet golden rule 1 in the focused region, and including CAMB's accuracy
and k sampling.
Convergence is judged on FoMs, marginalized errors and bias responses
under refinement of the step, the non-Limber grid and every accuracy
control; runtime is not a criterion. Numerical noise in a derivative
column adds spurious information and biases the FoM high: in
lssty1xdesi (2026-11-08) the MCMC settings moved a thin-bin
FoM(w0, wa) by 57% at k_max = 0.075 h/Mpc while the fiducial vector
moved by only Delta chi2 = 0.015. DerivKit (Cocoa's `DERIVKIT_*` keys,
`get_ddv_dkit` of the notebook Fisher helpers) cross-checks
the stencil.

Before doing any Docker work — Dockerfile edits, GPU-container debugging,
image size diagnosis, or container build failures —
read `references/docker-reference.md`. It contains
the methodology and conventions for editing Dockerfiles,
the GPU stack model, dependency-resolution patterns, and image-size diagnostics.

## Core principles

1. **Check numerical accuracy and regression separately.** Choose ordinary
   numerical settings with the prediction-distance test in golden rule 1.
   A frozen-reference regression checks |chi2 - reference| < 0.2
   (`CHI2_TOLERANCE`) against the stored result. Record chi2 and its difference to at least four decimals so
   drift below the threshold stays visible. Separately, an optimization or
   refactor that is not meant to change the physics is checked on the full
   unmasked data vector, not on chi2 alone (see the validation protocol).
2. **Measure, never guess.** Every optimization starts with a profile and ends
   with `perf stat -r 3`. Single-evaluation timings on shared nodes (SeaWulf,
   NVWulf) are noise; never accept or report them as evidence.
3. **Algorithms first, SIMD last.** The dominant wins in this codebase came
   from precomputation and factoring redundant work out of loops (cosmo_nodes,
   cfftlog forward-FFT hoisting, trapezoid factorization), not from intrinsics.
   Only vectorize a loop after its algorithm is already minimal.
4. **One change at a time.** Each change is validated and measured in
   isolation. Never bundle a refactor with an optimization in one commit.
5. **Keep a checkable reference for optimizations.** Scalar comparison
   implementations belong in external tests, not selectable production
   branches. `COSMO2D_NOT_USE_SIMD`, `HALO_NOT_USE_SIMD` and the covariance
   scalar switch are retired: optimized and debug builds always
   compile the existing SIMDe paths. Keep scalar single-point kernels and
   vector tails where the algorithm needs them. See the retirement record
   (`references/simd_retirement.md`) for the pinned historical source and
   independent validation checks.
6. **Preserve existing conventions.** Keep the file's variable naming, struct
   layout, and code structure when modifying. Renames happen only as their own
   dedicated, mechanical commits (e.g. `zdistr_photoz` → `nz_source_photoz`).
   Before adding a grid lookup, read and reuse the existing indexing helpers.
   In the distance, growth and power-table readers (`chi_all`,
   `norm_growfac`, `p_lin` and their neighbors), use `piecewise_index` and
   the setter-provided segment metadata for piecewise-uniform redshift
   grids, and direct arithmetic for uniform grids. Do not reintroduce
   binary searches into these optimized paths: they add branches and
   scattered table reads that the existing metadata was designed to
   avoid. This applies to every build, including debug:
   COSMO3D_ASSUME_PIECEWISE_UNIFORM and its binary-search alternatives are
   retired. Setters always construct and validate the metadata.
7. **Determinism is a correctness test.** Pin and hash the binary and all
   likelihood inputs before comparing runs. Identical theory vectors can
   give different chi2 if another process regenerates the observed data.
   With those inputs fixed, variation across runs or `OMP_NUM_THREADS`
   requires investigation of initialization, stale state and races. Do not
   proceed until the cause is established; see pitfalls section 2.
8. **OpenBLAS always uses one thread.** Parallelism belongs to the explicit
   CosmoLike OpenMP loops. Pin OpenBLAS directly at interface initialization
   and before both normal and cluster covariance checks/inversions; do not
   restore a larger BLAS team afterward. Environment variables alone are
   insufficient for an OpenMP-built OpenBLAS. Keep the inverse residual
   checks so a corrupted inverse stops initialization.

## The change loop (mandatory workflow)

```
profile → baseline → change ONE thing → validate → measure → document → commit
```

1. **Profile.** `perf record` / `perf report` on the benchmark to identify the
   actual hot function. Do not optimize code that isn't hot. Sanity-check hot
   percentages against physics combinatorics (e.g. xi_pm at 36 bin pairs x 2
   spins legitimately dominates w_gg at 8 effective combinations).
2. **Baseline.** Default build. Record the reference chi2 at the validation
   point and a `perf stat -r 3` run of the 1000-evaluation benchmark.
3. **Change one thing.**
4. **Validate** per the protocol below. No exceptions, even for "trivial"
   changes — the memset and inline-linkage bugs both came from trivial changes.
5. **Measure.** `perf stat -r 3` again. Report wall time, instructions, IPC,
   and FP-vectorization breakdown. A regression in instructions with flat wall
   time still matters (memory-bound code hides it until the cache budget moves).
6. **Document.** Comments must explain *why* an idiom exists, especially when
   the fast version looks gratuitous (see the `restrict` example below).

## Validation protocol

Run all of these before declaring a change correct:

- **Frozen references:** |chi2 - reference| < 0.2 in the default IEEE build
  (the tests' `CHI2_TOLERANCE`), with chi2 and the difference printed to at
  least four decimals so drift is visible.
- **Full data vector, for optimizations and refactors:** chi2 is one
  covariance-weighted number after the mask; it cannot see a bug in masked
  entries (small scales cut by the scale cuts, which notebooks and other
  masks do use) or in a branch the frozen point never reaches (table edges,
  large photo-z shifts, out-of-grid fallbacks). Compare the full unmasked
  data vector against an external reference build at several parameter
  points. Bitwise equality is the default
  expectation when the operation order is unchanged: it is free and it
  catches a single misplaced rounding. Where an optimization cannot be
  bitwise (a vector libm replacement, reordered sums), say so in a comment
  and in the commit, and state the per-entry tolerance the comparison used.
- **Determinism sweep:** repeat the evaluation several times within one
  process and across processes, at `OMP_NUM_THREADS=1` and a high count
  (e.g. 8 or node-width, subject to the user's current CPU limit). Copy and
  hash the likelihood inputs before this sequence. Investigate any
  variation with these inputs fixed; do not infer a memory bug from tests
  that used different reference data.
- **Both supported build modes** (Makefile):
  - `COSMOLIKE_DEBUG_MODE`: `-O0` + sanitizers. Catches linkage bugs
    (`inline` vs `static inline`), out-of-bounds writes, double frees.
  - default: strict IEEE-754 (`-fno-fast-math -frounding-math
    -ftrapping-math -fsignaling-nans`) with LTO + unrolling. This is the
    bit-reproducibility reference.
  - Aggressive mode is retired. Makefiles
    reject `COSMOLIKE_AGGRESSIVE_MODE`: the fast-math build produced incorrect
    covariance inverses even with OpenBLAS at one thread. Do not reintroduce
    it or enable `-ffast-math`, `-Ofast`, `-funsafe-math-optimizations`,
    `-fassociative-math`, `-ffinite-math-only`, `-freciprocal-math`,
    `-fno-signed-zeros`, or `-fno-trapping-math`. These flags relax the
    floating-point contract; the failing bundle was tested, not each flag
    independently. Retain the optimized strict-IEEE default and debug mode.
- **Both Limber paths** (C_ss and C_gs), **both real-space projections**
  touched (xi_pm, gammat, w_gg), **both theory paths** (emulator and exact
  CAMB), and **both IA branches** (NLA and TATT) when relevant.
- **FFT/FAST-PT changes:** call the function at least twice in the same
  process. Plan-caching and static-state bugs only show on the second call.
- **Non-Limber changes:** verify the per-bin early-exit still converges to the
  same C_ell as the no-early-exit fallback.

## Benchmarking standard

**Judge CosmoLike code by cosmolike's own time, never CAMB's (a repeated
mistake).** Every speed judgment of CosmoLike code is made against
cosmolike's OWN per-step time, with the
Boltzmann/theory time taken out: production will replace CAMB by the
emul2 output emulator, so CAMB seconds are not the denominator. A
whole-`evaluate_chi2` or `logposterior` wall time mixes both and
understates every cosmolike cost (2026-09-29: the halo spectra were
judged "0.1 s of 1.6 s, negligible" - but the 1.6 s was mostly CAMB;
against cosmolike's own 150 ms/step the halo builds were a third of
it). Recipe: cobaya `info["timing"] = True`, one warm-up evaluation,
then N evaluations at jittered cosmologies (e.g. As x (1 + 1e-3 i))
so every table refills, and read the likelihood component's timer
separately from the theory components'. Reference numbers (M2, 4
threads, NLA 3x2pt, 2026-09-29): roman_real cosmolike 150 ms/step
(CAMB 241 ms), lsst_y1 89 ms (CAMB 233 ms).

- Benchmark = 1000 likelihood evaluations of `roman_real.combo_3x2pt` via
  `cobaya-run` under the MPI wrapper.
- Always `perf stat -r 3` (3 repeats, mean ± stddev) with hardware counters:
  cycles, instructions, IPC, `fp_arith_inst_retired` scalar/128/256/512,
  LLC-loads and LLC-load-misses.
- FLOPs = N_scalar + 2*N_128 + 4*N_256 + 8*N_512. Vectorized FP work % =
  (2*N_128 + 4*N_256 + 8*N_512) / FLOPs. The optimized code sits near ~78%
  (CCL, for comparison, ~2.5–31% depending on configuration).
- Confirm auto-vectorization with GCC `-fopt-info-vec-all`; look for
  "loop vectorized using 32 byte vectors" on the loop you care about.
- Under the default strict flags (`-frounding-math`, no
  `-fassociative-math`) clang auto-vectorizes no FP loop, and says
  nothing about it: check `-Rpass=loop-vectorize` /
  `-Rpass-missed=loop-vectorize` remarks before believing a loop is
  vectorized. Verify the instructions emitted for SIMDe intrinsics by
  disassembly. SIMDe and scalar
  may agree to ~1e-12 rather than bitwise when operation order changes.
  Keep the scalar comparison in the external test harness. Native fused
  operations that preserve order should still be checked bitwise.
- Mind IPC interpretation: this workload is memory-bound (~1.1 IPC, ~25% LLC
  miss rate is normal). Low IPC is not by itself a problem to "fix".
- Landmarks (June 2026 snapshot; re-measure, don't trust): full benchmark
  ~111s; per-eval exact CAMB ~165ms, emulator path ~259ms; TATT `get_FPT_IA`
  ~72ms dominates the emulator path; non-Limber ~12ms (was ~150ms).
  Hot path: `xi_pm_tomo` → Limber fill → Legendre summation.

## Which model reviews and writes documentation

Documentation passes and reviews go to **Fable 5** (model id
`claude-fable-5`), not Fable 5.1. This covers every README, docstring,
comment block — inline comment banners included — and notebook markdown
cell: code agents change code and keep only minimal comments next to it,
and Fable writes the prose. The Agent tool's generic `fable` setting
does not pin the version: use the `fable5` agent type
(`.claude/agents/fable5.md`, frontmatter `model: claude-fable-5`) for
every Fable task.

## Clean & Human-Readable Code Style Guide

**Ticket completion gate.** After the
implementation and tests for each major ticket, make a separate didactic
red-eye review pass before starting the next major ticket. A ticket is a
substantial component, such as the Gaussian covariance foundation; it is
not every helper function or intermediate edit. Read the complete changed
component as an advanced undergraduate physics student: verify that the
physics, units, array roles, numerical steps, threading and vectorization
can be followed without unstated specialist knowledge. Fix unclear prose
and dense code, and rerun relevant checks if the review changes behavior.
Record the review and any remaining limitations with the ticket's results.

### Mission
You MUST prioritize human scannability, structural clarity, and
junior-developer (i.e., student) readability over compact or clever code
syntax. Optimized code must remain understandable to a physics student;
runtime performance does not replace clear explanations.

### Non-Negotiable Formatting Boundaries
1. **Vertical Breathing Room:** Always separate logical blocks, variable
   initialization phases, and calculation sequences with single blank
   lines.
2. **Visual Banners:** Use distinct, short uppercase comment banners to
   section out complex algorithms (e.g., `// --- 1. CONFIGURATION ---`).
   A banner is a navigation label, not an explanation. Before a substantial
   sequence, follow it with a short paragraph connecting the physical
   purpose to the calculation: define the quantities, explain why these
   inputs or terms belong together, and state the result this stage supplies
   to the next one. For SIMD, distinguish physical indices from vector lanes
   and explain which quantities interact within one lane. Keep the detailed
   per-call comments too. During didactic review, read each stage introduction
   without its code: it must explain the reasoning, not repeat the heading
   or list operations such as "pack, multiply, store."
3. **Assignment Alignment:** Where clear and practical, vertically align
   consecutive `=` assignment operators to keep variable declarations
   neat and organized.
   Declare one variable per line, including struct members and FFTW
   plans. Give each struct member a short trailing `//` explanation;
   document array dimensions and index meanings as well. Do not pack
   several declarations onto one line: the reader should process one
   quantity at a time.
4. **No Dense Logic Chains:** Break down complex multi-conditional
   statements or ternary operators into individual, well-named temporary
   variables or multi-line structures.
   For cache reuse/reallocation, follow the cache guards of the Limber
   spectra (`C_ss_tomo_limber` and its neighbors): put the cache-change
   conditions directly in the `if`, one comparison or predicate per line.
   This also applies to assignments combining `&&` or `||`, not only guards.
   Use line breaks rather than unnecessary single-use boolean variables.
   Do not introduce a single-use `rebuild` flag for that condition.
5. **Guided Context:** Add bite-sized, purposeful inline comments before
   mathematical equations or data-transformation loops explaining *why*
   the code is performing that action, not just *what* it is doing.
6. **80-Character Lines:** Keep C code and comments within 80 columns.
   Wrap function arguments, comparisons, and intrinsic calls at natural
   boundaries. Check line lengths during the ticket's didactic review.

Variable names say the physics (`n_gal`, `b_gal`,
not `ng`, `bg`, `tq`, `occ`); logs are `ln<quantity>` (`lnk`, `lnx`,
`ln1c` — a bare `l` prefix like `l1c` or `lc` is banned); one statement
per line. Speed is never the excuse: names, blank lines and comments
cost nothing at run time.

### Visual Code Geography

- **Section banners.** Major logical sections are wrapped in distinct
  banners:

```c
// ============================================================================
// [SECTION] COSMOLOGICAL INTEGRATION & HALO BIAS
// ============================================================================
```

- **Vertical whitespace.** 3 blank lines between major algorithmic
  modules / distinct physical steps; 2 blank lines between helper
  functions or mathematical definitions; 1 blank line inside a function
  between phases (pre-computation vs the integration loop).

### SIMD code a student can read

Split nested expressions such as
`nfw_um4(simde_mm256_loadu_pd(conc_gal + q),
simde_mm256_mul_pd(vk, simde_mm256_loadu_pd(r_sg + q)), ...)` into named
steps. Explain **every SIMDe call** immediately before it, including
repetitions of a previously explained intrinsic.
SIMD means applying the same operation to several numbers at once; each
number occupies a vector position called a lane. Do not assume a physics
student already knows these terms or the intrinsic naming conventions.

- Immediately above each substantial SIMD block, show the analogous scalar
  calculation as a short commented C example using the surrounding array
  names. Explain why that calculation gives the physical quantity, then map
  its indices to lanes: adjacent nodes, different bins, or independent sums.
  Keep the scalar example in comments, not a production fallback. Use `fma`
  for fused steps, and state when a summary describes the mathematics rather
  than the exact reduction order. The example complements the per-call
  explanations below; it does not replace them.
- Put one intrinsic per statement, with named intermediate results.
  Immediately before **each call**, explain its inputs, operation and
  result in terms of those physical quantities. A glossary elsewhere,
  or one explanation for the entire loop, does not satisfy this rule.
- Explain broadcasts, loads, arithmetic and stores individually. For
  `set_pd(high, low)`, explicitly give lane order; for `loadu/storeu`,
  give the array indices and explain that no vector-aligned address is
  required. A store still requires enough valid array elements.
- For fused calls, give the exact scalar expression, including the sign
  of `fmsub` or `fnmadd`, and explain the fused rounding convention.
  For reductions, say which entries are added and in what order.
- Explain the two-at-a-time loop bounds, scalar remainder, or repeated
  final lane. Identify where a duplicate result is discarded.
- Use blank lines between loading, physical arithmetic, accumulation
  and output. Within a long block, separate each conceptual step with a
  short explanatory comment and whitespace. Apply this also to scalar
  setup: allocation, boundaries, normalization, quadrature and storage
  are separate steps, not one dense paragraph of code.
- Immediately above every substantial loop, give an overview of its
  purpose, what one iteration represents, which inputs it reads, and
  what it computes or stores. For OpenMP put the overview before the
  pragma. Explain nested loops at their own level too. When SIMD is used,
  the overview must say what each lane represents, what work happens
  together, and whether the lanes are eventually added or remain separate.
  Detailed comments inside a loop do not replace this overview.
- An overview must **explain the reasoning**, not merely narrate operations
  such as "advance a sample, append a trapezoid, save the result." Define
  the physical quantities and explain why this traversal, weighting or
  approximation computes the desired quantity. For example, explain that
  the lensing integrals count galaxies behind a foreground distance, and
  that a trapezoid integrates a straight-line approximation between two
  sampled endpoint values. State what the SIMD lanes mean in that reasoning.
  A list of variable names and programming verbs is not a substitute.

Preserve the original operation graph and test numerical equivalence
when exposing nested calls as named steps. Do not combine operations or
change a fused call into separately rounded multiplication and addition.

### Equation-to-Code Blueprinting

Write for an advanced undergraduate physics student. Introduce the physical
quantity, derive the change of variables, define each new symbol, and only
then explain the numerical operation. Separate those steps into paragraphs
and displayed equations in the comment. A compressed formula plus labels
such as "Mellin kernel", "house spline", or "FFT-friendly tail" is not an
explanation. Describe what is integrated, what an array holds, where extra
nodes are placed, and why the calculation needs them. Use the detailed
function headers of the halo model (`hod_tables` and its neighbors) as
the documentation model, including inputs, outputs, units, cache
ownership, and a map from equations to code.
The header also states the function's side effects in short lines:
which file-scope static state it reads or changes, what must be
initialized before the call, and whether several threads may call it.
This applies to numerical helpers too: explain the algorithm and define
its terminology. For example, an FFT-size helper must explain transform
factorization, what a radix is, why the selected small factors help FFTW,
and what the returned padded length changes. Two lines naming the
algorithm are not sufficient documentation for a student.

Before any complex mathematical loop or physics derivation, insert `//`
lines headed `// PHYSICAL DERIVATION & LOGIC FLOW` that map the code's
math back to the textbook formulas. Use `//` here even where a file has
`/* */` derivation blocks: code regions are commented out with `/* */`,
and an inner `*/` ends that outer comment early.

```c
// PHYSICAL DERIVATION & LOGIC FLOW
// 1. Calculate halo mass m from log-mass space: m = exp(lnM)
// 2. Compute peak height: nu = delta_c / (sigma(m) D(a))
// 3. Compute the HOD expected number: <N> = fc Nc + Ns
// 4. Integrate the weighted bias contribution over the mass function.
```

### Cognitive Complexity Limits (the "physics student" standard)

Assume the reader is a physics student who knows the math and needs
absolute clarity on how variables map to formulas.

- **Do not overengineer or add code bloat for obscure failures.** When
  a rare unsupported condition can be checked with a simple `if` guard,
  check it and stop with a clear error. Do not build recovery machinery,
  retry paths, compatibility layers or speculative fallbacks for cases
  that almost never occur. Keep the implementation focused on the
  supported scientific calculation. This does not remove the numerical
  reference paths required to validate an algorithm change.

- No nested ternary operators; explicit `if / else` blocks.
- No single-line blocks: always braces `{}` on loops and conditionals.
- No unexplained magic numbers: every physical constant, integration
  bound, or unit conversion gets a `const` with a descriptive name.
- Banned: cryptic ultra-short names (`nq`, `sn`, `sb`, `tq`) that hide
  the physics. Required: names mapping to physical concepts or clear
  code spellings of the LaTeX symbols.
- Dated measurements ("Measured 2026-09-29 ... one refill 0.5 s") never
  appear in source comments — they live in the skill references
  (`references/halo_numerics.md`, the covariance measurement records) or
  in session notes. Source comments serve one purpose: the connection to
  the physics, which optimization obscured and the comments restore.

## Code style

- **2-space indentation. Never tabs.**
- One name per concept within a file: do not rotate synonyms (buffer,
  workspace, scratch array) for the same array. Comment prose follows
  the Cocoa maintenance skill's Section 3.6 and its anti-AI reference.
- `//` comments. Section separators in utility files use `// ---` lines.
  Comments explain *why*, with enough detail that the next person doesn't
  "simplify" a load-bearing idiom. Canonical example:

```c
// Local restrict pointers: without these, GCC cannot prove that Pl[i] and
// Cl[nz] don't alias (pointer-to-pointer indirection inside a collapse(2)
// OpenMP region), so it emits conservative reload-checking code -> ~2x
// slowdown on this loop. The body is a single FMA with nothing to hide the
// overhead behind, so aliasing pessimization dominates.
const double* restrict pl = Pl[i];
const double* restrict cl = Cl[nz];
double sum = 0.0;
#pragma omp simd reduction(+:sum)
for (int l=lmin; l<Ntable.LMAX; l++) {
  sum += pl[l]*cl[l];
}
```

- `static inline` always. Bare `inline` breaks linkage in `-O0` DEBUG builds.
- SIMDe typedefs: `typedef simde__m256d v4d;`, `typedef simde__m128d v2d;`,
  `typedef simde__m128i v4i;`. Vector variable names like `vWK1` (prefix `v`,
  no underscore). SIMDe gives AVX2 on Linux and NEON on Apple Silicon from the
  same source — never use raw `_mm256_*` intrinsics.
- Allocation only through the custom `malloc1d/2d/3d/4d` (posix_memalign,
  64-byte cache-line padded rows). Each returns one block, pointer rows
  included: one `free` per table. Zero only through `zero1d/2d/3d/4d`.
  **Never** a flat `memset` over a padded multi-dim allocation (see pitfalls).
- Combine work arrays with matching dimensions and lifetimes into one
  higher-dimensional allocation. For example, the real FFT input, variance
  output and derivative output belong in `malloc3d(threads, 3, nfft)`;
  document the role index and use named local pointers inside the loop.
  Keep arrays with different shapes separate; do not add an allocator
  abstraction merely to combine them.
- Compile production SIMDe paths unconditionally, including in debug
  builds. Keep scalar comparison implementations in external tests; do not
  reintroduce production SIMD opt-out macros.
- Fortran (custom CAMB): all modifications fenced with `!VM BEGINS` /
  `!VM ENDS` so they survive upstream rebases.
- Function naming for the established decompositions: `<name>_work` for
  batched tomographic-block computation, `<name>_fill` for gather-based
  interpolation table fills, `int_for_<name>_core` for scalar integrand cores
  callable from both SIMD bodies and scalar tails, `<name>_params_at` /
  `<name>_core` for a fit split into its per-axis coefficients (once per
  a) and its per-node remainder (the halo-model fits `hb1nu`, `fnu`).
  Batched and scalar callers both run params_at then core, with the same
  arithmetic in the same order, so their results are bitwise identical.

## Hot paths

The hot-path functions of each module, by name; their files are in
`references/code_map.md`.

- Limber spectra (C_ss, C_gs, C_gg) and real-space projections
  (`xi_pm_tomo`, `w_gammat_tomo`, `w_gg_tomo`): the cosmology nodes
  (`cosmo_nodes`, `create_cosmo_nodes`), the `_work`/`_fill` batch
  functions and the Legendre summation loops (`legendre_sums`).
- FAST-PT wrappers: `get_FPT_IA` (TATT, the single most expensive function
  on the emulator path) and `get_FPT_bias`. One `J_abl` call for all bias
  terms and one `J_abJ1J2Jk` call for the TATT terms, static FFTW plan
  cache, `next_fft_size`.
- The C FAST-PT engine (`J_abl`, `J_table`): the FFTLog core used by
  FAST-PT.
- Intrinsic-alignment kernels (NLA, TATT amplitudes: `IA_A1_Z1`,
  `IA_A1_Z1Z2`, `IA_A2_Z1Z2`, `IA_BTA_Z1Z2`).
- Redshift distributions: `nz_source_photoz`, `nz_lens_photoz` (uniform
  fine-grid linear interpolation, no GSL search), lens efficiencies
  `g_tomo`/`g2_tomo`/`g_lens` (factored cumulative trapezoid, P − chi*Q).
- Non-Limber pipeline (`cfftlog_ells_p1`, `cfftlog_ells_p2`): the
  ell-independent forward FFT (`cfftlog_ells_p1`) runs once per call,
  outside the convergence loop.
- Halo model: Tinker multiplicity and bias (`tinker_alpha`, `fnu`,
  `hb1nu`, `bias_norm`), the NFW profile (`u_nfw_c` on the f/G table),
  HOD tables (`hod_tables`: `ngal`, `bgal`), spectra `p_gm`/`p_gg`
  (galaxy–matter and galaxy–galaxy). Every lazily built table is warmed
  by `halo_warmup`. Numerics: `references/halo_numerics.md`.
- Allocators (`malloc1d` ... `malloc4d`), `zero*d` and the interpolation
  utilities (`spline_coeffs_uniform` + direct-index Horner is the house
  spline; `spline2d_upsample_uniform` its tensor-product 2D form).

## Accuracy knobs

`init_accuracy_boost(accuracy_boost, integration_accuracy)` is the
GLOBAL SUPER FUNCTION for sampling accuracy: one call scales every
sampling knob from its first-call baseline (repeated calls rescale the
same baselines — they never compound):

- ceil(baseline x boost): `Ntable.N_a`, `N_ell`, `N_ell_internal`,
  `dCX_dlnk_nlnk`, `dCX_dlnk_nlnk_internal`, `N_M_internal`,
  `halo_uks_nc`, `halo_uks_nz`, `halo_nfw_n`, `NL_Nchi`,
  `nz_fine_sampling_factor`
- baseline x boost (double): `Ntable.FPT_internal_accuracy_boost`
- also written: `Ntable.FPTboost` (int(boost − 1) for boost > 1;
  FAST-PT grids) and `Ntable.high_def_integration =
  integration_accuracy` (the hdi quadrature-order ladders)

The internal coarse grids scale together with their dense tables, so
the coarse/dense ratios are boost-invariant, and a knob whose
baseline is 0 (disabled) stays
0 under any boost. The dedicated setters (`init_ntable_ell_internal`,
`init_ntable_dcx_dlnk_nlnk_internal`, `init_fpt_internal_boost`, ...)
are individual overrides: called before the first boost call they
define the baseline, called after they overwrite the boosted value.

**When adding a new sampling knob, wire it into
init_accuracy_boost's ladder in the same change** — users must never
need a second call to shift overall accuracy.

**Non-Limber boosts and the endpoint.** A boost multiplies interval
counts, not point counts: `nonlimber_accuracyboost: 2` and
`pk_z_refinement: 3` mean effective factors 4 and 6 at `accuracyboost: 2`.
The non-Limber chi grid spans fixed endpoints, so `set_nl_nchi` rounds a
combined factor above 1 up to a power of two and multiplies `NL_Nchi - 1`
by it: lower boosts' nodes stay a subset of higher ones, keeping boost
comparisons node-by-node (`references/lowrank_gg_cross_pairs.md`).
The endpoint is a separate interval control: YAML `nonlimber_zmax`,
native `init_nonlimber_zmax`, stored in `Ntable.NL_zmax`. Reset/default
is 4.0; values below 4.0 or nonfinite values stop initialization.
Neither accuracy boost changes this endpoint. A changed value redraws
`Ntable.random`; unchanged calls preserve caches. Galaxy FKEM, low-rank
gg, cross-bin FKEM, gs and cluster grids share this setting. Project
YAML presets are 5.0 for Roman Fourier, 4.5 for Roman real space and
LSST Y1, and 4.0 for DES. Notebook wrappers apply it after reset and
before each prediction, allowing live endpoint convergence studies.
Endpoint extension changes node spacing at fixed count: refine the
endpoint and radial sampling separately. Regression tests live in each
project's `tests/data_vector/test_nonlimber_endpoint.py` and compare
endpoint changes with fresh processes through the shared suite.

## Deep unrolling (the `_work` technology)

A table build is ONE explicit loop nest in the function that owns the
table, not a chain of calls. The pattern to remove:

```
table[i][j] = X_nointerp(x_i, y_j)     per table point
  -> GSL fixed-order integrator        per table point
    -> int_for_X(node, void* params)   callback, per node
      -> more table lookups            per node
```

It hides the loop nest from the compiler and from the reader.
Invariants get recomputed at the innermost level (e.g. a profile power
theta(x)^p evaluated inside a per-(c, y) integrand callback for every
(c, y, node), although it depends only on (c, node): redundant by the
size of the y axis).
Callbacks through function pointers cannot vectorize. And only the
outermost loop can be threaded.

Rules:

- Outer loops = table axes; innermost loop = quadrature nodes.
- Fold single-caller helpers (`*_nointerp`, `int_for_*` callbacks) into
  the owner and delete them. A `*_work` batch whose only caller is the
  table owner folds in too (`sigma2_work` into `sigma2`; `bias_norm_work`
  into `bias_norm`).
- Hoist every quantity to the outermost loop level it depends on: per
  Ntable (nodes, weights), per cosmology (sigma(M), nu), per parameter
  change (HOD occupations, profile powers), per axis value (fit
  parameters at each a), per node (the rest).
- Innermost loop = a plain multiply-add over node arrays: local
  `restrict` pointers + `omp simd` (SIMDe only where `omp simd` fails).
- Thread/collapse the loops that carry enough independent work, with no
  cross-thread reductions (determinism).
- Quadrature nodes placed on an existing table's grid turn its
  interpolation into a gather with weights 0/1 (e.g. a halo-model mass
  integral quadratured on the sigma2 ln M nodes reads sigma2 exactly).
- Code duplication across consumers is acceptable when it buys speed.
- Gauss-Legendre rules come from the native GSL allocator, using the
  consuming integral's explicit accuracy ladder. Cache each table while
  its order remains unchanged. Stored and generated rules require their
  own analytic checks; neither guarantees resolution of the physical
  integrand. Rules cap at 8192 nodes, with a normal minimum of 64 and
  the covariance Wynn tail's documented 32-node exception. See
  `references/integration_accuracy_4096.md` for measured rule accuracy.

Worked example: `sigma2` — the lobe-node cache is built in its Ntable
rebuild block, and one threaded lobe-sum loop refills the table per
cosmology.

## Optional histogram n(z) reconstruction

Before changing the source/lens histogram readers or their YAML selector,
read `references/nz_histogram_akima_option.md`. The default remains the
original midpoint curve. `photoz_histogram_akima: 1` selects the alternative;
its preparation factor is chosen explicitly (3, 5 or 7) and never scaled
by accuracy. Final lookup refinement preserves the same Akima polynomials.
Preserve exact default and factor round trips.

## Python code

The full contract is `references/python.md`; read it before touching
Python. The rules that are broken most often:

- **The reader** is a library user or physics student who reads C-like
  control flow but may not know advanced Python idioms.
- **Cold paths** (set-up, validation, file handling, figure layout) use
  explicit loops, plain `if` blocks, named intermediate variables and
  named arguments. No walrus operator, nested comprehensions, chained
  ternaries, or chained calls that mix selection, conversion and mutation.
- **Hot paths** (vectorized numpy, the per-evaluation body of a
  likelihood) stay vectorized; they get a comment with the mathematical
  reason or shape invariant, and a numerical check when they change.
- **No monkey patches**, in tests included. Pass the replacement as an
  argument, subclass, or use a separate process configured before import.
- **Validate before mutating**; a failure message says what failed, the
  observed value, the required condition and the repair. No silent
  fallback.
- **A changed return shape, tuple order or unit is an interface change**:
  every project's wrappers, notebooks and tests change with it.
- **Text explains the current code**: reasons, invariants, shapes, units.
  No names, dates, review history or "now does X".
- **`cosmolike_notebook_utils` never imports a project's compiled
  interface**; its plotting modules are pure numpy and matplotlib; cluster
  code goes in `_cluster` files and is imported explicitly.
- **A new plotting function copies the conventions of `plot_datavectors`**
  (signature order, `*_ref` ratio mode, `param` + `colorbarlabel` sweeps,
  glued panels, `show = None` returning `(fig, axes)`, malformed input
  printing one message and returning 0), and its figures are rendered and
  looked at in every mode before it is accepted.
- Python files keep their own indentation (4 spaces); the 2-space rule is
  for C.


## No C code only for tests

A C function whose only caller is a Python binding used by tests (a
`*_nointerp` point diagnostic, plus its header declaration, its
generic_interface/halo_wrapper wrapper and one binding per project) is
maintenance surface in the core with no production value. Delete all of
it and test the production function — the cached table — against an
independent Python (numpy/mpmath) reference:

- at the table's own nodes (interpolation weights 0/1, so exact node
  values: checks the quadrature);
- between nodes (checks the interpolation).

`*_nointerp` functions with real C callers (table fills, other
integrands) stay until deep unrolling folds them into their owner.

## When a request is unclear

If a request is ambiguous, or its interpretation repeatedly needs
correction, do not act on a guess. Before asking for another explanation,
launch a subagent with `model: "fable"`, supplying the request verbatim,
the relevant code paths and the current interpretation. Ask it to identify
the intended scope, exclusions and concrete next action. Act on that
interpretation and state it to the requester in one line.
Clear requests need no consult.

## Patch review checklist

Reject or push back unless all of these hold (details in
`references/pitfalls.md`):

- [ ] Frozen chi2 within 0.2 of the reference (printed to four decimals);
      full unmasked data vector bitwise equal to the reference build, or
      within a stated tolerance where the change documents why it cannot
      be bitwise; determinism sweep clean across thread counts.
- [ ] Builds and runs clean in both supported modes (strict and DEBUG);
      DEBUG sanitizers quiet. Aggressive mode remains retired.
- [ ] New hot loops inside `collapse(2)` regions use local `restrict` pointers.
- [ ] No flat `memset`/`memcpy` over padded multi-dim allocations; uses
      `zero*d`.
- [ ] `static inline`, not `inline`.
- [ ] No new lazily-initialized `static` state without real synchronization
      (double-checked locking on a plain `static int` sentinel is a known,
      previously-shipped race — see pitfalls).
- [ ] FFTW plans created once, cached, and creation is serialized; sizes
      passed through `next_fft_size`.
- [ ] Production SIMDe remains unconditional; any scalar comparison stays
      in external tests, without restoring a retired fallback switch.
- [ ] Comments explain why, not what.
- [ ] A regression test was seen failing with the fix reverted, then
      passing with it.
- [ ] PR cites `perf stat -r 3` numbers (mean ± stddev), never single-eval
      timings; claims of "no perf change" are backed by counters, not vibes.
- [ ] Naming and structure of the surrounding code preserved; 2-space indent.
- [ ] Python in the patch passes the checklist of `references/python.md`
      (Section 12).
- [ ] Shared physical quantities (growth factor D(z), sigma8/S8, P_cb,
      distances, Omega_X(z)) come from the shared implementation, never a
      private re-derivation in a project; a project review compares their
      values numerically with lsst_y1 at one shared point and states what
      it did not compare. Other physics inputs match lsst_y1 and the other
      projects or state a project-specific reason (pitfall 15).
- [ ] Emulator-vs-CAMB comparisons run at the project's MCMC settings, never
      Fisher settings; Fisher settings are for data-vector derivatives only.
- [ ] No setting left to a default; yaml options and setters pinned explicitly.

## Communication norms for reviews

Flag every issue once, clearly and concretely, with the failing case or the
exact fix. If the author explicitly decides to keep something as-is, note it
"for the record" and move on. A settled decision can be reopened, but not
lightly and never silently. Bring the maintainer the evidence for the change,
the evidence against it, and its cost: projects made consistent again, tests
and references rerun, documentation updated. Without that analysis the
decision stands (Cocoa maintenance skill, its `maintainer_decisions.md` reference).
When the reviewer (human or
Claude) makes an error, say so plainly and correct the record. No hedging, no
filler: code and numbers over prose. Verify a finding against the code
before implementing it; never answer with performative agreement ("You're
absolutely right", "Great point"). A High finding, or one whose fix triggers
computation, cites the file the code loads (traced through the loader, never
by name) and survives an adversarial subagent that tries to refute it from the
claim and the code alone before it is released. The full rules for writing and
receiving reviews are in the Cocoa maintenance skill ("Reviews: writing and
receiving").

### Data-vector-only 3PCF builds

The quadrature, xi-bin weights, shear/NLA power-row and xi_from_power bindings
belong to the 3PCF bridge bindings (`bind_threepcf`), not the covariance
bindings (`bind_threepcf_covariance`). The xi mean kernel belongs to the
bridge (`covariance_xi_from_power_3pcf`) and its Armadillo adapter to the
bridge's notebook wrapper (`covariance_xi_cpp_3pcf`). Keep these available
under COSMOLIKE_NO_COVARIANCE. The shared typed array preparation is in the
bridge's interface header (`input_array_3pcf`, `notebook_input_3pcf`).
Verify a real project likelihood initialization and an actual joint
prediction with covariance disabled; an import plus aperture-only test misses
this boundary.
