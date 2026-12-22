"""Shared numerical checks, thread settings and comparison reports.

How to read this module
-----------------------
Start with make_model and evaluate_chi2 to see one model and one score.
Then read the fixed-point tables and report_* printers that make survey
comparisons repeatable. Read the thread checks and child-process helpers
when tracing a launch failure; they are separate from the chi2 algebra.
Here a project helper is the survey's cocoa_test_utils module, which supplies
paths, example names and model settings. A worker is a fresh Python process.

This module holds the pieces every survey's data-vector tests use in
common:

- thread policy: the OpenMP and BLAS thread counts a test process must
  run with (REQUIRED_OMP_THREADS, assert_omp_threads), and the stricter
  counts the timing checks demand (require_timing_threads);
- model evaluation: make_model builds a Cobaya model from a resolved
  configuration dictionary and evaluate_chi2 scores one parameter
  point with it;
- shared point tables: the hard-coded FAST-PT comparison points, the
  nonlinear matter-power comparison points, and the draws of the
  N-models and focused samples, written out or seeded so every run of
  every project evaluates the same cosmologies;
- report printers: the report_* functions print one short, uniform
  block per check so project logs read alike.

A chi2 here is always the Gaussian statistic of a survey data vector
against its covariance; a prediction distance between two settings uses
the same covariance, so a value below 0.2 means the numerical change is
far below the survey's statistical power.
"""

import ctypes
import hashlib
import logging
import os
import signal
import sys
import tempfile

from .worker_process import RANK_CPUS, run_worker

# Cobaya writes its messages through Python's logging. Its INFO and WARNING
# lines (module loaded, evaluation times, repeated parameter labels, external
# priors not normalized) repeat on every MPI rank, so the tests keep only
# ERROR lines. The root logger level is set here for the Prior and
# Parameterization objects built before any model; make_model passes the
# same level to Cobaya's get_model. COBAYA_DEBUG=1 still turns on Cobaya's
# debug output at the model build.
COBAYA_LOG_LEVEL = logging.ERROR
logging.getLogger().setLevel(COBAYA_LOG_LEVEL)


# =============================================================================
# SECTION 1: MODULE CONSTANTS (identical in every project)
# =============================================================================

# The race tests must run multi-threaded: with one thread there is no
# thread scheduling, so an OpenMP race could never show up. Every
# worker subprocess runs at this count too (_run_isolated and the
# comparison sweeps' child programs set it). The value is a string,
# not a number: environment variables only carry text.
# The count is the user's OMP_NUM_THREADS; four when it is unset. It must
# be set before any native library is imported.
REQUIRED_OMP_THREADS = os.environ.get("OMP_NUM_THREADS", "4")

# Accuracy checks accept any thread count. A timing run (a run that
# measures or reports times) uses five OpenMP threads, or every core of a
# machine with fewer than five, so the times of different runs compare.
# The run records its count with the times; a reused timing record must
# hold the same count. The cores are those this process may use
# (os.sched_getaffinity, which a batch system such as SLURM restricts;
# Linux only), else every logical core (os.cpu_count()).
if RANK_CPUS is not None:
    _USABLE_CORES = len(RANK_CPUS)
else:
    _USABLE_CORES = os.cpu_count() or 5
TIMING_OMP_THREADS = str(min(5, _USABLE_CORES))

# Reference tests: |chi2(now) - chi2(frozen reference)| must stay
# below this. The bound is a chosen regression tolerance: wide enough
# to tolerate compiler and library-version noise, tight enough that a
# code or input change is unlikely to hide under it. It is NOT a
# physical detectability limit: with r the residual of the reference
# prediction against the data and e the prediction change,
#   delta chi2 = 2 r^T C^-1 e + e^T C^-1 e,
# so far from a minimum the signed cross term can cancel a large
# prediction change. The zero-based comparisons in harness.py set r = 0.
# Their delta chi2 is the squared prediction distance e^T C^-1 e. Reports
# retain enough decimals to show changes below the bound.
CHI2_TOLERANCE = 0.2

# The full CAMB accuracy ladders refine the multipole sampling independently
# of the global integration boost. Postprocessing starts at 2, and the
# reference pair uses 4 and 5 to test convergence.
CAMB_ANGULAR_POST = 2.0
CAMB_ANGULAR_FINE = 4.0
CAMB_ANGULAR_ULTRA = 5.0


# A missing key leaves the installed CAMB default alone. The two
# controls belong to different branches of CAMB's nonlinear model.
CAMB_NONLINEAR_TOLERANCES = ("halofit_tol", "HMCode_sigma_tol")


def nonlinear_tolerances(
    options,  # requested nonlinear solver tolerances
    model=None,  # live CAMB model, if already initialized
):
    """Check the requested tolerances and, after evaluation, CAMB's values.

    Arguments:
      options = the CAMB extra_args dictionary or one trial's controls.
      model   = the live CAMB NonLinearModel, omitted before initialization.

    Returns:
      The requested tolerance keys and their values. No input is changed.

    Raises:
      ValueError if a tolerance lies outside (0, 1), the CAMB build lacks
      the requested option, or the live value differs from the request.
    """
    active = {}
    for key in CAMB_NONLINEAR_TOLERANCES:
        if key not in options:
            continue
        value = options[key]
        if type(value) not in (int, float) or not 0 < value < 1:
            raise ValueError(f"CAMB {key} must be a number between 0 and 1")
        if model is not None:
            if not hasattr(model, key):
                raise ValueError(f"Rebuild CAMB with PATCH_CAMB_HALOFIT_TOLERANCE for {key}")
            if getattr(model, key) != value:
                raise ValueError(f"CAMB did not apply {key} = {value}")
        active[key] = value
    return active


def post_angular_boost(
    mcmc_angular,  # angular sampling multiplier from the ordinary CAMB configuration
):
    """Return a postprocessing angular step below the fine reference.

    Arguments:
      mcmc_angular = ordinary CAMB lAccuracyBoost, either 1 or 2.

    Returns:
      CAMB lAccuracyBoost 2 or 3, one step above ordinary sampling.

    Raises:
      ValueError if the ordinary multiplier is outside the supported ladder.
    """
    if type(mcmc_angular) not in (int, float) or mcmc_angular not in (1.0, 2.0):
        raise ValueError(
            f"Ordinary CAMB lAccuracyBoost is {mcmc_angular!r}; use 1 or 2 in the "
            "accuracy ladder to keep postprocessing below the fine reference."
        )
    return CAMB_ANGULAR_POST + (mcmc_angular - 1.0)


# Race tests: |chi2(10th of a row) - chi2(fresh model)|. The two
# numbers come from the same code on the same inputs, so only float
# noise is allowed; a state leak produces a much larger shift.
RACE_TOLERANCE = 1.0e-4

# The nine cosmologies a race test evaluates between its two
# evaluations of the fiducial point. Each entry replaces the named
# parameters in the frozen point; a name the configuration does not
# sample is skipped (_ten_in_a_row_impl), so one table serves every
# project. They stay inside the priors of the frozen configurations
# (an out-of-prior point would evaluate to -inf and abort the test),
# and they change the chi2 by orders of magnitude, so state leaked
# from any of them would visibly move the final fiducial evaluation.
RACE_PERTURBATIONS = [
    {"As_1e9": 1.95},
    {"As_1e9": 2.25},
    {"omegam": 0.28},
    {"omegam": 0.33},
    {"H0": 64.0},
    {"H0": 71.0},
    {"ns": 0.95},
    # a configuration that samples w0pwa = w + wa in place of wa
    # keeps wa = 0 when w0pwa moves together with w
    {"w": -1.1, "w0pwa": -1.1},
    {"omegab": 0.052, "mnu": 0.15},
]

# High-accuracy CAMB settings for the accuracy advisory checks: the
# same physics evaluated with the numerical knobs pushed far beyond
# the defaults. The likelihood-side table is project data (real-space
# projects push lmax; Fourier-space projects have no lmax option), so
# it lives in each project's spec. halofit_version, dark_energy_model
# and accurate_massive_neutrino_transfers are physics choices, not
# accuracy knobs: they repeat the frozen configurations' values, so
# the update changes the numerics only.
HIGH_ACCURACY_CAMB_EXTRA_ARGS = {
    "halofit_version": "mead2020",
    "AccuracyBoost": 2.0,       # default 1.05
    "dark_energy_model": "ppf",
    "accurate_massive_neutrino_transfers": False,
    "k_per_logint": 50,         # default 10
    "kmax": 50.0,               # default 5.0-7.5
}

# ---- baryonic feedback methods (bfmt theory block) --------------------------

# One entry per feedback method the bfmt theory block implements:
# (label, theory-block options selecting it, fixed evaluation point
# for its sampled parameters). The SP(k) points are pyspk's
# documented examples; the emulator points are the fiducial values
# quoted in the example yamls. test_accuracy_baryons.py evaluates
# each method at the default and the pushed numerical settings.
BARYON_METHODS = [
    (
        "spk power law",
        {"baryon_model": 1, "spk_fb_model": 1},
        {"fb_a_spk": 0.4, "fb_pow_spk": 0.3},
    ),
    (
        "spk akino",
        {"baryon_model": 1, "spk_fb_model": 2},
        {
            "alpha_spk": 4.189,
            "beta_spk": 1.273,
            "gamma_spk": 0.298,
        },
    ),
    # pyspk's documented double-power-law example (epsilon 0.3,
    # alpha 1.1, beta 0.2, gamma 0.5) pushes fb outside SP(k)'s
    # calibrated band at z >~ 1.4 (pyspk then returns NaN and the
    # block falls back to unity per redshift): a check with that
    # point would test the fallback, not the method. This point
    # matches the Akino relation's amplitude and mass slope at the
    # pivot and stays inside the band over the full z grid.
    (
        "spk double power law",
        {"baryon_model": 1, "spk_fb_model": 3},
        {
            "epsilon_spk": 0.66,
            "alpha_spk": 0.35,
            "beta_spk": 0.2,
            "gamma_spk": 0.3,
        },
    ),
    (
        "bcemu",
        {"baryon_model": 2},
        {
            "log10Mc_bcemu": 13.32,
            "mu_bcemu": 0.93,
            "thej_bcemu": 4.235,
            "gamma_bcemu": 2.25,
            "delta_bcemu": 6.40,
            "eta_bcemu": 0.15,
            "deta_bcemu": 0.14,
        },
    ),
    (
        "flamingo",
        {"baryon_model": 3},
        {
            "fgas_sigma_flamingo": 0.0,
            "mstar_sigma_flamingo": 0.0,
            "jet_frac_flamingo": 0.0,
        },
    ),
    (
        "baccoemu",
        {"baryon_model": 4},
        {
            "M_c_baccoemu": 14.0,
            "eta_baccoemu": -0.3,
            "beta_baccoemu": -0.22,
            "M1_z0_cen_baccoemu": 10.5,
            "theta_inn_baccoemu": -0.86,
        },
    ),
    (
        "bcemu2025",
        {"baryon_model": 5},
        {
            "Theta_co_bcemu25": 0.3,
            "log10Mc_bcemu25": 13.1,
            "mu_bcemu25": 1.0,
            "delta_bcemu25": 6.0,
            "eta_bcemu25": 0.10,
            "deta_bcemu25": 0.22,
            "Nstar_bcemu25": 0.028,
        },
    ),
]

# Cosmology shifts a method needs so that method's own training box
# contains the evaluation point. BACCOemu's omega_baryon floor is 0.04001,
# just above the fiducial omegab = 0.04, so its checks (and its
# generated data vector) evaluate at omegab = 0.049, inside the box
# and inside the yaml prior. Generator and checks apply one shared
# override, so the chi2 still sits at the minimum by construction.
BARYON_POINT_OVERRIDES = {
    "baccoemu": {"omegab": 0.049},
}


def _baryon_method(label):
    """Look one BARYON_METHODS entry up by its label.

    Arguments:
      label = the first field of one BARYON_METHODS entry.

    Returns:
      the (label, theory options, parameter point) tuple.

    Raises:
      ValueError when label names no entry.
    """
    matches = [b for b in BARYON_METHODS if b[0] == label]
    if 1 != len(matches):
        raise ValueError(f"unknown baryon method {label!r}")
    return matches[0]


def _baryon_dataset(label):
    """Return the descriptor name of one feedback method's own vector.

    Arguments:
      label = a BARYON_METHODS label.

    Returns:
      the frozen/data descriptor file name, e.g.
      baryon_spk_akino.dataset for "spk akino".

    """
    return "baryon_" + label.replace(" ", "_") + ".dataset"


# ---- the CFASTPT-vs-FASTPT comparison points --------------------------------

# The comparison evaluates one shared set of intrinsic-alignment
# points in every project: each project's five TATT parameters carry the same
# [-5, 5] and [0, 2] prior boxes, so the same tuples are valid
# everywhere and a divergence can be chased at one shared point.
# The scalar per-point numbers are still each project's own - the
# observables, masks and covariance weights differ - so they are
# not directly interchangeable between projects. The first 20
# points are hard-coded draws:
# drawn one single time, uniformly across the prior boxes, with
# numpy.random.default_rng(20250922), and written out here so every
# run evaluates exactly these points. Points 21-30 are the
# one-parameter-at-a-time family that names the TATT parameter
# driving a divergence: an all-zero null, each amplitude alone at
# both signs, and the redshift powers and BTA riding on the amplitude
# that activates them (alone they are exact nulls). Each tuple is
# (A1_1, A1_2, A2_1, A2_2, BTA_1); fastpt_comparison_points attaches
# a project's parameter prefix.
_FASTPT_COMPARISON_VALUES = [
    (
        -2.347878,
        -2.631529,
        -4.548776,
        4.089803,
        1.299591,
    ),
    (
        -4.5757,
        1.842436,
        -2.778512,
        2.349448,
        1.771619,
    ),
    (
        -1.885483,
        -4.988485,
        -1.485879,
        -4.495962,
        0.884889,
    ),
    (
        4.467901,
        -3.113044,
        0.788438,
        4.321531,
        0.595105,
    ),
    (
        2.925418,
        2.106288,
        3.514003,
        -4.307538,
        0.106922,
    ),
    (
        0.737236,
        -2.601612,
        -3.525379,
        -2.532121,
        1.551288,
    ),
    (
        -2.208689,
        1.166122,
        -3.89846,
        -3.625951,
        1.458385,
    ),
    (
        3.577859,
        -2.150368,
        3.68132,
        -0.800727,
        1.338299,
    ),
    (
        -3.301099,
        -1.899991,
        2.247241,
        -2.085669,
        1.21194,
    ),
    (
        -1.957003,
        2.044701,
        1.357407,
        3.861245,
        0.112379,
    ),
    (
        1.56864,
        -1.191915,
        2.709754,
        -3.689616,
        0.581821,
    ),
    (
        0.092758,
        4.358014,
        -0.665741,
        -1.574787,
        0.158704,
    ),
    (
        1.205006,
        1.544994,
        -2.161392,
        -0.047689,
        1.065058,
    ),
    (
        2.623534,
        -4.583449,
        4.401911,
        3.545763,
        1.463577,
    ),
    (
        -4.459096,
        3.114698,
        -0.526033,
        2.268589,
        1.739542,
    ),
    (
        0.206121,
        -4.811619,
        4.734078,
        -2.90544,
        1.16909,
    ),
    (
        3.56276,
        -0.662237,
        -0.174979,
        4.150983,
        1.275072,
    ),
    (
        3.593366,
        -4.875329,
        2.680328,
        -3.169156,
        0.538465,
    ),
    (
        1.290369,
        0.975332,
        -0.422358,
        -2.637129,
        0.641767,
    ),
    (
        1.835056,
        -1.493955,
        1.138184,
        4.009877,
        1.228736,
    ),
    (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ),
    (
        4.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ),
    (
        -4.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ),
    (
        0.0,
        0.0,
        4.0,
        0.0,
        0.0,
    ),
    (
        0.0,
        0.0,
        -4.0,
        0.0,
        0.0,
    ),
    (
        4.0,
        4.0,
        0.0,
        0.0,
        0.0,
    ),
    (
        4.0,
        -4.0,
        0.0,
        0.0,
        0.0,
    ),
    (
        0.0,
        0.0,
        4.0,
        4.0,
        0.0,
    ),
    (
        0.0,
        0.0,
        4.0,
        -4.0,
        0.0,
    ),
    (
        4.0,
        0.0,
        0.0,
        0.0,
        2.0,
    ),
]


def fastpt_comparison_points(prefix):
    """Return the 30 comparison points under one project's parameter prefix.

    Arguments:
      prefix = the sampled-parameter prefix of the project's five TATT parameters, e.g.
               "roman" (roman_A1_1, ...), "DES", or "ROMAN_KL".

    Returns:
      a list of 30 {parameter name: value} dictionaries, one per
      comparison point, index-aligned with _FASTPT_COMPARISON_VALUES.

    """
    names = [
        f"{prefix}_A1_1",
        f"{prefix}_A1_2",
        f"{prefix}_A2_1",
        f"{prefix}_A2_2",
        f"{prefix}_BTA_1",
    ]
    return [
        dict(zip(names, values))
        for values in _FASTPT_COMPARISON_VALUES
    ]


# ---- the Halofit-vs-EE2 comparison points -----------------------------------

# Advisory checks NL1/NL2 evaluate one shared set of ten cosmologies with the
# two nonlinear-P(k) sources the likelihoods can consume
# (EuclidEmulator2, non_linear_emul: 1, and CAMB's nonlinear P(k),
# non_linear_emul: 2, HMCode2020 through halofit_version mead2020,
# Cocoa's nonlinear model) and compare the
# data vectors. The points are hard-coded draws shared by every
# project: drawn one single time, uniformly in omegam [0.26, 0.38], ns
# [0.93, 0.99], and As_1e9 [1.8, 2.4] (a box inside the sampled
# priors and EE2's training box) with
# numpy.random.default_rng(20260923), and written out here so every
# run of every project evaluates exactly these cosmologies (the
# parameter names are cosmology-level, so no project prefix is
# involved). Every other parameter keeps the project's frozen
# fiducial value.
NONLINEAR_COMPARISON_POINTS = [
    {
        "omegam": 0.378775,
        "ns": 0.961148,
        "As_1e9": 2.311486,
    },
    {
        "omegam": 0.285929,
        "ns": 0.948020,
        "As_1e9": 2.395017,
    },
    {
        "omegam": 0.264959,
        "ns": 0.937756,
        "As_1e9": 1.960748,
    },
    {
        "omegam": 0.351034,
        "ns": 0.972406,
        "As_1e9": 1.905972,
    },
    {
        "omegam": 0.374796,
        "ns": 0.956464,
        "As_1e9": 2.191216,
    },
    {
        "omegam": 0.355271,
        "ns": 0.978809,
        "As_1e9": 1.844406,
    },
    {
        "omegam": 0.299391,
        "ns": 0.985365,
        "As_1e9": 2.345031,
    },
    {
        "omegam": 0.338220,
        "ns": 0.953241,
        "As_1e9": 2.074333,
    },
    {
        "omegam": 0.377881,
        "ns": 0.930398,
        "As_1e9": 2.193133,
    },
    {
        "omegam": 0.291721,
        "ns": 0.965774,
        "As_1e9": 2.088667,
    },
]


# =============================================================================
# SECTION 2: MODULE FUNCTIONS (no project state)
# =============================================================================
def require_cocoa_environment():
    """Refuse to run outside a started Cocoa shell, then move to ROOTDIR.

    start_cocoa.sh exports ROOTDIR (the absolute path of the Cocoa/
    folder) and prepares the library paths the compiled cosmolike
    interface needs. Without it, importing the likelihood would fail
    with a confusing linker error, so this check turns that failure
    into an instruction. The chdir matters because component paths in
    the frozen configuration (for example CAMB's
    ./external_modules/code/CAMB) are relative to ROOTDIR.

    Arguments:
      none.

    Returns:
      nothing; on success the process working directory is ROOTDIR.

    Raises:
      RuntimeError telling the user to activate the cocoa environment
      and source start_cocoa.sh when ROOTDIR is not exported.
    """
    if "ROOTDIR" not in os.environ:
        raise RuntimeError(
            "ROOTDIR is not set. Activate the cocoa conda environment and run "
            "`source start_cocoa.sh` from the Cocoa/ folder before running "
            "these tests.",
        )
    os.chdir(os.environ["ROOTDIR"])


def _validate_test_threads():
    """Require race-test teams, with a scoped target-only reference exception."""
    accuracy_only_single = (
        REQUIRED_OMP_THREADS == "1" and
        os.environ.get("COCOA_ACCURACY_ONLY_SINGLE_THREAD") == "1"
    )
    if (not REQUIRED_OMP_THREADS.isdecimal()
            or (2 > int(REQUIRED_OMP_THREADS) and not accuracy_only_single)):
        raise ValueError(
            f"OMP_NUM_THREADS={REQUIRED_OMP_THREADS!r}; "
            "choose an integer >= 2 so the race checks use multiple threads",
        )


def assert_omp_threads():
    """Require the configured race-test thread count (four by default).

    OpenMP reads OMP_NUM_THREADS once, when the compiled library is
    first loaded, so the value must be in the environment before any
    cobaya or cosmolike import. The test modules set it at their first
    line. This check is an environment prerequisite read at call time:
    it verifies the variable's CURRENT value, but it cannot see when
    an already-loaded library read it, so a stack imported earlier
    under a different value can still pass. The stronger control is
    the worker isolation: each worker subprocess receives the variable
    in its environment before its first import (_run_isolated).

    Arguments:
      none.

    Returns:
      nothing when OMP_NUM_THREADS equals REQUIRED_OMP_THREADS.

    Raises:
      ValueError when the configured OpenMP thread count per worker is invalid.
      RuntimeError when OMP_NUM_THREADS differs from that count.
    """
    # .get returns None when the variable is unset, so the error can
    # show "None" rather than crash on a missing key
    _validate_test_threads()
    observed = os.environ.get("OMP_NUM_THREADS")
    if observed != REQUIRED_OMP_THREADS:
        # !r prints the value in its python literal form: None and
        # the text '4' stay distinguishable in the message
        raise RuntimeError(
            f"OMP_NUM_THREADS={observed!r}; the race-condition tests require "
            f"OMP_NUM_THREADS={REQUIRED_OMP_THREADS} and it must be set "
            "before cobaya/cosmolike are imported.",
        )


def require_timing_threads(
    threads,  # OpenMP threads of this run, int or decimal text
):
    """Require the timing thread count before a run measures times.

    Arguments:
      threads = the OpenMP thread count of the run.

    Returns:
      nothing when threads equals TIMING_OMP_THREADS.

    Raises:
      RuntimeError that names the rule and the fix otherwise.
    """
    if str(threads) != TIMING_OMP_THREADS:
        raise RuntimeError(
            f"This run measures times with {threads} OpenMP threads. Timing "
            "runs use five threads, or every core of a machine with fewer "
            f"than five: {TIMING_OMP_THREADS} here. Set OMP_NUM_THREADS="
            f"{TIMING_OMP_THREADS} before starting Python.",
        )


def timing_record_problem(
    path,  # a record that holds times, before it is published
    pattern,  # regular expression; its first group is a recorded OpenMP count
):
    """Return why a timing record may not be published, or None.

    Published times compare across runs only at one thread count, the
    timing count (TIMING_OMP_THREADS). Every match of pattern in the
    record must name that count, and at least one must exist.

    Arguments:
      path    = the record (text file).
      pattern = a regular expression (re.MULTILINE) whose first group is the OpenMP
                thread count the record states.

    Returns:
      None when the record may be published; else the reason (text) with
      the fix.
    """
    # A timing record with absent or mixed thread counts cannot support a comparable
    # cost claim.
    import re

    with open(path) as stream:
        counts = re.findall(pattern, stream.read(), flags=re.MULTILINE)
    if not counts:
        return f"{path} states no OpenMP thread count; its times cannot be published"
    other = sorted(set(counts) - {TIMING_OMP_THREADS})
    if other:
        return (
            f"{path} holds times measured at {', '.join(other)} OpenMP threads. "
            "Published times use the timing count: five threads, or every "
            f"usable core of a machine with fewer than five ({TIMING_OMP_THREADS} "
            f"here). Rerun with OMP_NUM_THREADS={TIMING_OMP_THREADS}."
        )
    return None


def _flush_refusal_streams(libc):
    """Drain Python and C buffers before the fork and before the child exits."""
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and not getattr(stream, "closed", False):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
    if libc is not None:
        libc.fflush(None)


def _write_refusal(text):
    """Write the Python error directly to the file shared with the C loggers."""
    try:
        remaining = memoryview(text.encode("utf-8", errors="replace"))
        while remaining:
            written = os.write(2, remaining)
            if not written:
                break
            remaining = remaining[written:]
    except BaseException:
        # Even a broken diagnostic must not let the child return to pytest.
        pass


def assert_aborts(
    attempt,  # one argument-free call using the prepared survey
    message,  # literal words from the expected validation error
):
    """Require refusal for the specified reason, with exit status one.

    A fork gives the child the survey already loaded by the parent. Native
    checks write to stdout or stderr and exit. For a Python ValueError the
    child writes the reason and exits with the same status. SystemExit(1)
    also needs a matching message. A signal or a normal return always fails.

    Some surveys have already run OpenMP code. The child has a 60 second
    alarm so a stall after the fork is reported as a failure.

    Arguments:
      attempt = function taking no arguments, with one deliberately bad input.
      message = nonempty literal substring expected in the diagnostic.

    Returns:
      None. The parent raises AssertionError on a wrong status or message.
    """
    if not isinstance(message, str) or not message.strip():
        raise ValueError("assert_aborts requires a non-empty string message")

    # A native exit flushes inherited buffers. Empty them now so an older
    # message from the parent cannot satisfy the new check.
    try:
        libc = ctypes.CDLL(None)
        libc.fflush.argtypes = [ctypes.c_void_p]
        libc.fflush.restype = ctypes.c_int
    except (OSError, AttributeError):
        libc = None
    _flush_refusal_streams(libc)

    # A pipe can fill while the parent waits. Both loggers write to the
    # same temporary file, which the parent rewinds after the child exits.
    with tempfile.TemporaryFile() as capture:
        child = os.fork()
        if 0 == child:
            code = 2
            try:
                fd = capture.fileno()
                os.dup2(fd, 1)
                os.dup2(fd, 2)
                if fd not in (1, 2):
                    os.close(fd)
                signal.signal(signal.SIGALRM, signal.SIG_DFL)
                if hasattr(signal, "pthread_sigmask"):
                    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGALRM})
                signal.alarm(60)
                try:
                    attempt()
                    code = 0
                except SystemExit as error:
                    if error.code is None:
                        code = 0
                    elif type(error.code) is int and 0 <= error.code <= 255:
                        code = error.code
                    else:
                        _write_refusal(f"SystemExit: {error.code!r}\n")
                except ValueError as error:
                    _write_refusal(f"{error}\n")
                    code = 1
                except BaseException as error:
                    _write_refusal(f"{type(error).__name__}: {error}\n")
            finally:
                # os._exit skips normal interpreter cleanup and stdio flushes.
                try:
                    _flush_refusal_streams(libc)
                finally:
                    os._exit(code)

        try:
            _, status = os.waitpid(child, 0)
        except BaseException:
            # An interrupted parent must not leave a running child behind.
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                os.waitpid(child, 0)
            except ChildProcessError:
                pass
            raise
        capture.seek(0)
        output = capture.read().decode("utf-8", errors="replace")

    if not os.WIFEXITED(status):
        number = os.WTERMSIG(status)
        reason = " (60 s timeout)" if number == signal.SIGALRM else ""
        raise AssertionError(f"Malformed-input child died by signal {number}{reason}\n{output}")
    exit_code = os.WEXITSTATUS(status)
    assert 1 == exit_code, f"Malformed input exited {exit_code}, expected 1\n{output}"
    assert message in output, f"Expected refusal containing {message!r}\n{output}"


# The cosmolike C layer keeps the data-vector dimensions in C globals
# and aborts a process that initializes a second configuration with
# different dimensions (WORKER ISOLATION above). In a project whose
# suite holds more than one data-vector layout, the tests that go
# through the harness are covered by its workers, but a test that
# must build its models IN PROCESS (it reads the full data vector
# from the compiled interface, or needs several model builds to share
# the C caches) is not. The own_process decorator gives such a test a
# python process of its own, so two layouts never meet in one
# process. The variable marks the process that runs such a test's
# body.
OWN_PROCESS_FLAG = "COCOA_TESTS_OWN_PROCESS"


def own_process(test_file):
    """Decorator: run one test method in a python process of its own.

    Used as @own_process(__file__) on a unittest test method. In the
    process pytest (or unittest discover) collected the test in, the
    decorated method does not run its body: it starts a fresh python
    on the test's own file, naming that one test on the command line
    (unittest.main runs exactly the test it is given), and passes
    when the child exits with code 0. The child carries
    OWN_PROCESS_FLAG, so there the decorated method runs the body in
    process, as written. The child's report streams to the same
    terminal, so a failure prints its assertion there; the parent
    only relays the verdict.

    Arguments:
      test_file = the path of the test module (__file__ in that module), the file the
                  child process runs.

    Returns:
      the decorator to apply to the test method.

    Raises:
      The wrapped test raises AssertionError if its child exits with a
      nonzero status. The child's error is printed in the terminal, and
      stopping prevents a failed race check from being counted as passed.
    """
    # functools.wraps copies the method's name and docstring onto the
    # wrapper, so unittest and pytest still collect and report the
    # test under its own name
    import functools

    def decorator(test_method):
        """Return the replacement of test_method running it in a child.

        Arguments:
          test_method = the unittest test method being decorated.

        Returns:
          wrapper, which keeps test_method's name and docstring.
        """
        @functools.wraps(test_method)
        def wrapper(self):
            """Run the body here in the child, else start the child.

            functools.wraps replaces this docstring by the test
            method's.

            Arguments:
              self = the unittest.TestCase instance of the test.

            Returns:
              the body's result in the child process; nothing in the
              parent.

            Raises:
              AssertionError in the parent when the child exits
              nonzero.
            """
            _validate_test_threads()
            # .get returns None when the variable is absent: only
            # the child process, which carries the flag, runs the
            # body
            if "1" == os.environ.get(OWN_PROCESS_FLAG):
                return test_method(self)

            # "Class.method", the form unittest.main accepts as a
            # command-line test name inside the file it runs
            test_id = f"{type(self).__name__}.{self._testMethodName}"
            # dict(os.environ) is a COPY of the environment: the
            # edits below reach only the child process
            environment = dict(os.environ)
            environment[OWN_PROCESS_FLAG] = "1"
            # OpenMP reads this at library load inside the fresh
            # process (the test file sets it at its first line too)
            environment["OMP_NUM_THREADS"] = REQUIRED_OMP_THREADS
            print(f"  running {test_id} in its own process ...",
                  flush=True)
            # run_worker starts the child (sys.executable = this
            # same python) and BLOCKS until it exits
            import sys
            completed = run_worker(
                [
                    sys.executable,
                    os.path.abspath(test_file),
                    test_id,
                ],
                env=environment,
            )
            self.assertEqual(
                completed.returncode,
                0,
                f"{test_id} failed in its own process (exit code "
                f"{completed.returncode}); its report is printed "
                "above",
            )
        return wrapper
    return decorator


def sha256_of(path):
    """Calculate a short identifier for the exact contents of a file.

    SHA-256 reads the bytes in order. The resulting string, called a digest,
    lets the test detect a change even if the path and file size are the same.

    Arguments:
      path = absolute path of the file to hash.

    Returns:
      the 64-character lowercase hexadecimal SHA-256 digest of the
      file's bytes. Reading happens in 1 MiB blocks so a frozen
      covariance (some reach hundreds of MB) never sits in memory at
      once.

    Raises:
      OSError when the file cannot be opened or read.
    """
    hasher = hashlib.sha256()
    # "rb" reads raw bytes (hashing is byte-level); the with block
    # closes the file on every exit, an exception included
    with open(path, "rb") as f:
        # the lambda is an unnamed one-line function wrapping f.read;
        # two-argument iter calls it again and again until it returns
        # b"" (end of file); 1 << 20 is 2**20 bytes = 1 MiB per read
        for block in iter(lambda: f.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def make_model(info):
    """Build a cobaya model (theory plus likelihood, ready to evaluate).

    Every test model is built here, so Cobaya's log level is set in one
    place.

    Arguments:
      info = a cobaya input dictionary, for example from load_frozen_info.

    Returns:
      the cobaya Model. Building one loads CAMB and the compiled
      cosmolike interface and reads the frozen data files, which takes
      a few seconds; the callers print a progress line first.

    Raises:
      Cobaya's model-building error when a frozen input no longer builds.
      Stop before scoring chi2; the preceding progress line identifies the
      example, and Cobaya's error identifies the missing or changed setting.
    """
    from cobaya.model import get_model

    # get_model resets the root logger level from debug, so the test level
    # is passed here (see COBAYA_LOG_LEVEL)
    return get_model(info, debug=COBAYA_LOG_LEVEL)


def evaluate_chi2(
    model,  # initialized Cobaya model
    point,  # {parameter name: value} covering the sampled parameters
):
    """Evaluate one point and return the likelihood chi2.

    cached=False turns off cobaya's own component reuse, so CAMB and
    the likelihood recompute at the point: the race tests evaluate
    the same point twice on one model, and letting cobaya return a
    cached value would compare a number with itself. Tables cached
    inside the compiled layers follow their own rebuild rules; the
    race sequence exercises them by changing the cosmology between
    its two fiducial evaluations.

    Arguments:
      model = the cobaya Model to evaluate on.
      point = {parameter name: value} covering the sampled parameters.

    Returns:
      chi2 = -2 ln L of the single likelihood, as a plain float.

    Raises:
      RuntimeError when the model holds more than one likelihood
      (the -2*loglikes[0] extraction would then be ambiguous);
      AssertionError when the chi2 is not finite, which is how an
      out-of-prior or rejected point shows up.
    """
    posterior = model.logposterior(point, cached=False)
    return _checked_chi2(posterior=posterior, point=point)


def _checked_chi2(
    posterior,  # Cobaya evaluation with or without cached theory results
    point,  # parameters to report when the model rejects the point
):
    """Distinguish a prior rejection from a failed likelihood calculation."""
    import numpy as np

    if not np.isfinite(posterior.logprior):
        raise AssertionError(
            f"point outside a prior or a hard cut: log-priors "
            f"{posterior.logpriors} at point {point}")
    # loglikes = one ln L per likelihood component, in model order
    if 1 != len(posterior.loglikes):
        raise RuntimeError(
            f"expected exactly one likelihood: {posterior.loglikes}")
    chi2 = -2.0 * posterior.loglikes[0]
    if not np.isfinite(chi2):
        raise AssertionError(
            f"non-finite chi2 at point {point}: a theory block or the likelihood "
            "rejected it. Run again with COBAYA_DEBUG=1 to print the reason.")
    # float() converts the numpy scalar into a plain python float,
    # which json can store and print cleanly
    return float(chi2)


def _evaluate_cached(
    model,  # initialized Cobaya model
    point,  # {parameter name: value} covering the sampled parameters
):
    """Evaluate one point with cobaya's caching left on.

    The CFASTPT-vs-FASTPT comparison points share one cosmology and
    differ only in the five IA parameters, so letting cobaya skip
    components whose inputs did not change (CAMB, and the fastpt
    theory block) makes each point cost only the likelihood's
    data-vector rebuild. evaluate_chi2 forces cached=False because
    the race tests need full recomputation; this comparison does not.

    Arguments:
      model = the cobaya Model to evaluate on.
      point = {parameter name: value} covering the sampled parameters.

    Returns:
      chi2 = -2 ln L of the single likelihood, as a plain float.

    Raises:
      RuntimeError on more than one likelihood; AssertionError on a
      non-finite chi2 (an out-of-prior or rejected point).
    """
    posterior = model.logposterior(point, cached=True)
    return _checked_chi2(posterior=posterior, point=point)


def _load_datavector(path):
    """Read one printed theory data vector as a 1D numpy array.

    print_datavector writes one line per data point; cosmolike's
    format carries the entry index in the first column and the value
    in the second, so a two-column file is reduced to its value
    column. A one-column file is used as it is.

    Arguments:
      path = the .modelvector file a likelihood evaluation printed.

    Returns:
      the vector values as a 1D float array.

    Raises:
      RuntimeError when the file has more than two columns.
    """
    import numpy as np

    table = np.loadtxt(path)
    # ndim == 1 means one number per line: the values themselves
    if 1 == table.ndim:
        return table
    if 2 == table.shape[1]:
        # [:, 1] selects the second column (all rows): the values
        return table[:, 1]
    raise RuntimeError(
        f"{path}: expected 1 or 2 columns, found {table.shape[1]}")


# ---- terminal reports -------------------------------------------------------
# Each printer returns the difference it printed; the assertion on
# that difference lives in the calling test method, not here.
# The frozen FAST-PT references (the tests that evaluate TATT with the
# python FAST-PT package against their own stored chi2) were computed
# on one 1100-point grid shared by the convolutions and the output
# table. In the fastpt block's boost convention (1.0 = the converged
# two-grid configuration) that table is accuracyboost = 1/5120;
# pinning it here keeps those tests on the configuration their
# references were computed with.
FASTPT_FROZEN_SETTINGS = {
    "accuracyboost": 1.0 / 5120.0,
    "internal_accuracyboost": 1.0,
    "kmax_boltzmann": 7.5,
    "extrap_kmax": 250.0,
}


# Base of the per-model random seeds of the N-random-models accuracy
# check (CocoaTestHarness.nmodels_points): model m draws its point from
# numpy.random.default_rng(RANDOM_MODEL_SEED + m). The value 137 is
# arbitrary; what matters is that it is fixed, so every run on every
# machine evaluates the same points, and that each model has its own
# seed, so model m's point does not depend on how many models exist.
RANDOM_MODEL_SEED = 137

# The number of points of the N-random-models check. It is fixed, like
# the seed: the high-accuracy vector of every point is computed once by
# generate_frozen_reference.py --nmodels and stored in
# frozen/nmodels_<example>.npz, and the check compares the default
# settings against those stored vectors. Other points (another
# cosmology, another prior) mean regenerating the stored vectors.
NMODELS_COUNT = 50

# The EuclidEmulator2 commit that precedes the Cocoa modifications, in
# the repository EE2_URL of set_installation_options.sh (the
# commented-out EE2_GIT_COMMIT alternative there). The EE2 modification
# test builds it side by side and scores the installed, modified EE2
# against it.
EE2_ORIGINAL_COMMIT = "ff59f6683069417f6b4d2fb5d59197044d424445"

# The compatibility patch the original needs to run inside Cocoa at
# all, injected into the original-EE2 worker before the model builds
# (it replaces euclidemu2.get_boost2 in the child process only):
#   - the original has no get_boost2 (the Cocoa addition that takes a
#     pre-built PyEuclidEmulator), so the adapter maps it onto the
#     original get_boost, which builds its own emulator internally;
#   - the original computes at most 101 redshifts per call (its
#     training-grid size) and silently overflows beyond that (the
#     likelihood sends about 110), so the adapter batches the
#     redshifts in chunks of 100 and stacks the per-chunk results
#     (the original returns a per-redshift dict, the likelihood
#     expects a 2D array). The numerics inside each chunk are the
#     original's, untouched.
EE2_ORIGINAL_SHIM = """
import numpy as _np
_orig_get_boost = euclidemu2.get_boost
def _get_boost2(cosmo_par_in, redshifts, ee2_obj, custom_kvec=None):
    redshifts = _np.atleast_1d(_np.asarray(redshifts, dtype=float))
    rows = []
    k = None
    for start in range(0, len(redshifts), 100):
        k, b = _orig_get_boost(cosmo_par_in,
                               redshifts[start:start + 100],
                               custom_kvec)
        if isinstance(b, dict):
            rows.extend(_np.asarray(b[i]) for i in sorted(b))
        else:
            rows.extend(_np.asarray(b))
    return k, _np.array(rows)
euclidemu2.get_boost2 = _get_boost2
"""


def report_chi2_test(
    number,  # the test number shown in the header
    label,  # one line naming the example, probe, and IA model
    chi2,  # the chi2 computed in this run
    ref,  # the frozen reference chi2
    tol,  # the pass limit on |chi2 - ref| (CHI2_TOLERANCE)
):
    """Print one reference-comparison test as a readable block.

    A bare pytest PASSED does not say what was compared, so each test
    prints its own numbers: the freshly computed chi2, the frozen
    reference, their absolute difference, and the limit the assertion
    uses. flush=True makes the block appear immediately (pytest runs
    with -s, so nothing buffers it).

    Arguments:
      number = the test number shown in the header.
      label  = one line naming the example, probe, and IA model.
      chi2   = the chi2 computed in this run.
      ref    = the frozen reference chi2.
      tol    = the pass limit on |chi2 - ref| (CHI2_TOLERANCE).

    Returns:
      |chi2 - ref|, the printed difference.

    """
    delta = abs(chi2 - ref)
    # one multi-line f-string: '-' * 66 repeats the dash 66 times (a
    # rule), :.6f prints a fixed six decimals, and the a-if-else
    # inside the last braces picks the verdict word
    print(
        f"""
{'-' * 66}
TEST {number}: {label}
  chi2 (this run)     = {chi2:.6f}
  frozen reference    = {ref:.6f}
  |delta chi2|        = {delta:.6f}   (limit: < {tol})
  -> {'OK' if delta < tol else 'EXCEEDS LIMIT'}
{'-' * 66}""",
        flush=True,
    )
    return delta


def report_race_test(
    number,  # the test number shown in the header
    label,  # one line naming the example, probe, and IA model
    fresh,  # chi2 of the fiducial point evaluated first on the model
    tenth,  # chi2 of the same point evaluated as the 10th of a row
    tol,  # the pass limit on |tenth - fresh| (RACE_TOLERANCE)
):
    """Print one race-condition test as a readable block.

    Arguments:
      number = the test number shown in the header.
      label  = one line naming the example, probe, and IA model.
      fresh  = chi2 of the fiducial point evaluated first on the model.
      tenth  = chi2 of the same point evaluated as the 10th of a row.
      tol    = the pass limit on |tenth - fresh| (RACE_TOLERANCE).

    Returns:
      |tenth - fresh|, the printed difference.

    """
    delta = abs(tenth - fresh)
    # the same construct as report_chi2_test's block, at :.8f (a
    # fixed eight decimals: the race limit is 1e-4)
    print(
        f"""
{'-' * 66}
TEST {number}: {label}
  fresh-model chi2    = {fresh:.8f}
  10th of 10 in a row = {tenth:.8f}
  |delta chi2|        = {delta:.8f}   (limit: < {tol})
  OMP_NUM_THREADS     = {os.environ.get('OMP_NUM_THREADS')}
  -> {'OK' if delta < tol else 'EXCEEDS LIMIT'}
{'-' * 66}""",
        flush=True,
    )
    return delta


def report_accuracy(
    label,  # one line naming the probe and IA model
    chi2_high,  # chi2 with HIGH_ACCURACY settings, this run
    default_ref,  # the frozen default-settings reference chi2
    default_name="default, frozen",  # the label printed in parentheses on the default-settings line
):
    """Print one default-vs-high-accuracy check. Advisory only.

    The default-settings chi2 is the frozen reference (recorded at
    freeze time); the high-accuracy chi2 is computed in this run. The
    difference is a refinement comparison at this one point: the
    measured sensitivity of the chi2 to pushing every numerical
    setting, under the same physical model. The pushed settings are a
    finer calculation, not the continuum answer, so the difference
    estimates the defaults' numerical error rather than measuring it
    exactly.
    There is no pass/fail because how much numerical error an
    analysis tolerates is a judgment call, not a fixed bound.

    Arguments:
      label        = one line naming the probe and IA model.
      chi2_high    = chi2 with HIGH_ACCURACY settings, this run.
      default_ref  = the frozen default-settings reference chi2.
      default_name = the label printed in parentheses on the default-settings line.

    Returns:
      chi2_high - default_ref, the printed difference.

    """
    delta = chi2_high - default_ref
    # ljust(28) pads each name to the same column so the = signs line
    # up whatever the default is called; :+.6f prints six decimals
    # with the sign ALWAYS shown, so a shift reads as +0.01 at a
    # glance
    line_high = "  chi2 (high accuracy)".ljust(28)
    line_default = f"  chi2 ({default_name})".ljust(28)
    line_delta = "  delta chi2 (high-default) "
    print(
        f"""
{'-' * 66}
ACCURACY: {label}
{line_high}= {chi2_high:.6f}
{line_default}= {default_ref:.6f}
{line_delta}= {delta:+.6f}
{'-' * 66}""",
        flush=True,
    )
    return delta


def report_knob(
    label,  # the ACCURACY_KNOBS entry evaluated
    chi2,  # chi2 with only that knob changed, this run
    default_ref,  # the frozen default-settings reference chi2
):
    """Print one entry of the one-knob-at-a-time scan. Advisory only.

    Arguments:
      label       = the ACCURACY_KNOBS entry evaluated.
      chi2        = chi2 with only that knob changed, this run.
      default_ref = the frozen default-settings reference chi2.

    Returns:
      chi2 - default_ref, the printed difference.

    """
    delta = chi2 - default_ref
    # :30s pads the label to 30 characters so the columns line up;
    # :12.6f = width 12 with six decimals; the + forces the sign
    print(
        f"  KNOB {label:30s} chi2 = {chi2:12.6f}  "
        f"delta = {delta:+12.6f}",
        flush=True,
    )
    return delta


def report_fastpt_comparison(
    number,  # the test number shown in the header
    label,  # one line naming the example
    chi2_cfastpt,  # the per-point chi2 list under IA_code 0
    chi2_fastpt_low,  # the list under IA_code 1 at FASTPT_LOW_SETTINGS
    chi2_fastpt_high,  # the list under IA_code 1 at FASTPT_HIGH_SETTINGS
    dchi2_low,  # per point
    dchi2_high,  # the same for FASTPT(high)
    tol,  # the pass limit on max of dchi2_low
):
    """Print the CFASTPT-vs-FASTPT sweep as a readable block.

    Two lines per comparison point. The first carries the raw chi2
    of each configuration against the shipped data; those values are
    large across the IA prior and are printed only as information,
    because their differences ride the local chi2 slope. The second
    line carries the tested quantities: the chi2 of each FASTPT
    vector against the CFASTPT vector at the same point. The
    fastpt-low entry is the pass/fail quantity; the doubled-grid
    entry is advisory.

    Arguments:
      number           = the test number shown in the header.
      label            = one line naming the example, probe, and the camb/cosmolike
                         settings.
      chi2_cfastpt     = the per-point chi2 list under IA_code 0.
      chi2_fastpt_low  = the list under IA_code 1 at FASTPT_LOW_SETTINGS.
      chi2_fastpt_high = the list under IA_code 1 at FASTPT_HIGH_SETTINGS.
      dchi2_low        = per point, the chi2 of the FASTPT(low) vector against the
                         CFASTPT vector.
      dchi2_high       = the same for FASTPT(high).
      tol              = the pass limit on max of dchi2_low.

    Returns:
      max of dchi2_low over the points, the quantity the calling
      test asserts on.

    """
    import numpy as np

    largest = float(np.max(dchi2_low))
    middle = float(np.median(dchi2_low))
    high_largest = float(np.max(dchi2_high))
    print(f"""
{'-' * 66}
TEST {number}: {label}""", flush=True)
    # zip walks the five lists in step, handing every per-point
    # quantity at once; start=1 makes the rows read 1..30
    for i, (
        c,
        fl,
        fh,
        dl,
        dh,
    ) in enumerate(
        zip(
            chi2_cfastpt,
            chi2_fastpt_low,
            chi2_fastpt_high,
            dchi2_low,
            dchi2_high,
        ),
        start=1,
    ):
        # :14.6f = six decimals in a 14-wide field so the columns
        # line up
        print(
            f"  point {i:2d}:  CFASTPT = {c:14.6f}   "
            f"FASTPT(low) = {fl:14.6f}   FASTPT(high) = {fh:14.6f}",
            flush=True,
        )
        print(
            f"             dchi2 vs the CFASTPT vector:  "
            f"low = {dl:.6f}   high = {dh:.6f}",
            flush=True,
        )
    print(
        f"""  max dchi2(FASTPT low vs CFASTPT)    = {largest:.6f}   \
(limit: < {tol})
  median dchi2(FASTPT low vs CFASTPT) = {middle:.6f}
  max dchi2(FASTPT high vs CFASTPT)   = {high_largest:.6f}   (advisory)
  -> {'OK' if largest < tol else 'EXCEEDS LIMIT'}
{'-' * 66}""",
        flush=True,
    )
    return largest


def build_original_ee2(prefix_dir):
    """Build the pre-modification EE2 into prefix_dir, offline.

    Clones the local euclidemu2 checkout (no internet: the pinned
    clone's history carries the original commit), checks out
    EE2_ORIGINAL_COMMIT, and pip-installs it with the offline flags
    the compile scripts use plus --ignore-installed: without that
    flag pip uninstalls the same-name distribution from .local
    before installing into the prefix, breaking the environment.

    Arguments:
      prefix_dir = the directory the build is installed under (a temporary directory
                   owned by the caller).

    Returns:
      the site-packages path inside prefix_dir, for PYTHONPATH.

    Raises:
      RuntimeError when the original commit is not present in the
      local clone (a shallow checkout); the caller turns this into
      a test skip rather than a failure.
    """
    import sys

    clone_src = os.path.join(
        os.environ["ROOTDIR"],
        "external_modules",
        "code",
        "euclidemu2",
    )
    probe = run_worker(
        [
            "git",
            "-C",
            clone_src,
            "cat-file",
            "-e",
            EE2_ORIGINAL_COMMIT,
        ],
        capture_output=True,
    )
    if 0 != probe.returncode:
        raise RuntimeError(
            f"the local euclidemu2 clone does not carry commit "
            f"{EE2_ORIGINAL_COMMIT} (shallow checkout?)",
        )
    workdir = os.path.join(prefix_dir, "src")
    run_worker([
        "git",
        "clone",
        "-q",
        clone_src,
        workdir,
    ],
                   check=True)
    run_worker(
        [
            "git",
            "-C",
            workdir,
            "checkout",
            "-q",
            EE2_ORIGINAL_COMMIT,
        ],
        check=True,
    )
    env = dict(os.environ)
    # the compile scripts export the compiler pair; pass it through
    # the same way when present
    if "CXX_COMPILER" in env:
        env["CXX"] = env["CXX_COMPILER"]
    if "C_COMPILER" in env:
        env["CC"] = env["C_COMPILER"]
    run_worker(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            workdir,
            "--no-dependencies",
            "--no-index",
            "--no-build-isolation",
            "--ignore-installed",
            f"--prefix={prefix_dir}",
            "--quiet",
        ],
        check=True,
        env=env,
    )
    return os.path.join(
        prefix_dir,
        "lib",
        f"python{sys.version_info.major}.{sys.version_info.minor}",
        "site-packages",
    )


def report_fastpt_test(
    number,  # the test number shown in the header
    label,  # one line naming the example and IA model
    chi2,  # the FASTPT chi2 computed in this run
    ref,  # the frozen FASTPT reference chi2
    cfastpt_ref,  # the frozen cfastpt (IA_code: 0) reference chi2
    tol,  # the pass limit on |chi2 - ref| (CHI2_TOLERANCE)
):
    """Print one frozen-FASTPT reference test as a readable block.

    Two numbers matter here: how far the FASTPT chi2 moved from its
    own frozen reference (the pass/fail criterion, same rule as every
    other reference test), and the difference between the FASTPT and
    cfastpt scalar chi2 values at the same point (informational).
    Both chi2 values are measured against the shipped data, so their
    difference rides the local chi2 slope: it is a difference of
    likelihood scores, not the chi2 distance between the two theory
    vectors. The comparison sweep computes that distance directly,
    as delta^T C^-1 delta of the vectors (_fastpt_comparison_block).

    Arguments:
      number      = the test number shown in the header.
      label       = one line naming the example and IA model.
      chi2        = the FASTPT chi2 computed in this run.
      ref         = the frozen FASTPT reference chi2.
      cfastpt_ref = the frozen cfastpt (IA_code: 0) reference chi2.
      tol         = the pass limit on |chi2 - ref| (CHI2_TOLERANCE).

    Returns:
      |chi2 - ref|, the printed pass/fail difference.
    """
    delta = abs(chi2 - ref)
    # :+.6f = fixed six decimals with the + forcing a sign, so the
    # direction of the FASTPT-minus-CFASTPT difference always shows
    print(
        f"""
{'-' * 66}
TEST {number}: {label}
  chi2 (this run, FASTPT)  = {chi2:.6f}
  frozen FASTPT reference  = {ref:.6f}
  |delta chi2|             = {delta:.6f}   (limit: < {tol})
  frozen CFASTPT reference = {cfastpt_ref:.6f}
  FASTPT - CFASTPT         = {chi2 - cfastpt_ref:+.6f}   (informational)
  -> {'OK' if delta < tol else 'EXCEEDS LIMIT'}
{'-' * 66}""",
        flush=True,
    )
    return delta


def joint_draw_prior(
    info,  # benchmark Cobaya input
    point_names,  # all coordinates supplied to the prior
):
    """Build the same Cobaya prior for broad and focused Fisher draws.

    An example can inherit lens biases and other sampled coordinates
    from its likelihood. Resolve those defaults before Cobaya binds the
    arguments of external cuts. A fully specified benchmark already
    supplies its parameter order and distributions.

    Arguments:
      info        = benchmark parameters, likelihoods and external priors.
      point_names = names in the complete point, including nuisance values.

    Returns:
      Cobaya Prior with the sampled parameters in Cobaya order.
    """
    from cobaya.input import update_info
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    draw_info = info
    for name in point_names:
        entry = info["params"].get(name)
        if not isinstance(entry, dict) or "prior" not in entry:
            draw_info = update_info(info)
            break
    return Prior(
        parameterization=Parameterization(info_params=draw_info["params"]),
        info_prior=draw_info.get("prior"),
    )


# Rejection sampling needs far fewer trials when the joint cuts retain
# at least 0.1% of the prior volume. This limit identifies cuts that
# keep almost none of the trial distribution.
NMODELS_MAX_DRAWS = 100000


def draw_nmodels_prior_rows(
    info,  # resolved Cobaya configuration with its params and prior blocks
    n_models=NMODELS_COUNT,  # number of stress points
    seed=RANDOM_MODEL_SEED,  # base of the per-model seeds, which increase from zero
):
    """Draw the random-model stress points from a resolved Cobaya prior.

    Each model uses its own random generator to draw every sampled
    coordinate, including nuisance parameters. Joint hard cuts reject
    points after the one-dimensional priors generate them, so a rejection
    changes only that model's draw.

    Arguments:
      info     = resolved Cobaya configuration with its params and prior blocks.
      n_models = number of stress points.
      seed     = base of the per-model seeds, which increase from zero.

    Returns:
      (names, values), the sampled column names in Cobaya order and
      the (n_models, len(names)) float64 array in that order.

    Raises:
      ValueError if a seed exhausts the draw budget or a finite external
      prior contributes a nonzero weight instead of a hard cut.
    """
    # Only draws satisfying every prior factor enter the fixed model table; rejection
    # preserves each row seed.
    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    parameterization = Parameterization(info_params=info["params"])
    prior = Prior(parameterization=parameterization, info_prior=info.get("prior"))
    names = tuple(prior.params)
    values = np.empty((n_models, len(names)))
    for index in range(n_models):
        model_seed = seed + index
        rng = np.random.default_rng(model_seed)
        for _ in range(NMODELS_MAX_DRAWS):
            row = prior.sample(ignore_external=True, random_state=rng)[0]
            log_priors = prior.logps(x=row)
            if np.isfinite(log_priors).all():
                if np.any(0.0 != np.asarray(log_priors[1:])):
                    raise ValueError(
                        "The random-model draw needs external priors with hard cuts. "
                        f"Seed {model_seed} returned external weights {log_priors[1:]}.",
                    )
                values[index] = row
                break
        else:
            raise ValueError(
                f"No prior draw accepted for random-model seed {model_seed}.",
            )
    return names, values


# The stream of the Gaussian-prior draws of a point drawn from seed s:
# numpy.random.default_rng([s, GAUSSIAN_PRIOR_STREAM]). A list seed gives
# a stream different from the integer seed s (the draw of the other
# parameters) and from the list seeds [s, 1, k] and [s, 2] of the
# emulator draws, so the new draws leave every other column as it was.
GAUSSIAN_PRIOR_STREAM = 3


def draw_gaussian_prior_values(
    info,  # resolved Cobaya configuration with its params and prior blocks
    point,  # {sampled name: value} with every sampled parameter
    seed,  # integer seed of the point (its row seed)
    prior=None,  # the cobaya Prior of info; None builds it
):
    """Return a copy of point with the Gaussian-prior parameters drawn from their priors.

    A parameter has a Gaussian prior when its prior block names dist norm
    or truncnorm (the shear calibrations and the photo-z shifts). Each
    one is drawn from the scipy distribution Cobaya builds from that
    block, so a truncnorm keeps its min and max. The other values of
    point are kept. A draw outside the joint hard cuts of the prior
    block is redrawn from the same generator.

    Arguments:
      info  = resolved Cobaya configuration with its params and prior blocks.
      point = {sampled name: value} with every sampled parameter.
      seed  = integer seed of the point; the draws use the generator
              numpy.random.default_rng([seed, GAUSSIAN_PRIOR_STREAM]).
      prior = the cobaya Prior of info, built once by a caller that draws many points
              (Cobaya prints notes at every build); None builds it here.

    Returns:
      a new {name: value} dictionary.

    Raises:
      ValueError when no draw passes the hard cuts in NMODELS_MAX_DRAWS draws.
    """
    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from cobaya.tools import get_scipy_1d_pdf

    # Step 1: the Gaussian-prior names, in sorted order (the order the
    # generator is consumed in), and their scipy distributions.
    distributions = {}
    for name in sorted(point):
        specification = info["params"].get(name)
        if not isinstance(specification, dict):
            continue
        prior_block = specification.get("prior")
        if isinstance(prior_block, dict) and prior_block.get("dist") in ("norm", "truncnorm"):
            # a copy: get_scipy_1d_pdf removes keys from its argument
            distributions[name] = get_scipy_1d_pdf(dict(prior_block))

    # Step 2: draw them; redraw while a hard cut rejects the point.
    if prior is None:
        prior = Prior(
            parameterization=Parameterization(info_params=info["params"]),
            info_prior=info.get("prior"),
        )
    rng = np.random.default_rng([int(seed), GAUSSIAN_PRIOR_STREAM])
    drawn = dict(point)
    for _ in range(NMODELS_MAX_DRAWS):
        for name, distribution in distributions.items():
            drawn[name] = float(distribution.rvs(random_state=rng))
        row = np.array([drawn[name] for name in prior.params], dtype=float)
        if np.isfinite(prior.logps(x=row)).all():
            return drawn
    raise ValueError(
        f"No Gaussian-prior draw of seed {seed} passes the hard cuts of the prior.",
    )


# -----------------------------------------------------------------------------
# The focused sample: 25 points near the Fisher center, in two groups
# -----------------------------------------------------------------------------
#
# A focused sample tests the numerical accuracy where the MCMC chains
# spend their time. Its 25 points come from the joint Gaussian of a
# Fisher calculation: every cosmological and nuisance coordinate varies
# together. Two regions of that Gaussian matter:
#   - the joint 68% region: the points whose squared Fisher distance
#     r2 = (x - center)^T C^-1 (x - center) is at most the 68% quantile
#     of a chi2 distribution with one degree of freedom per coordinate;
#   - the joint 95% region: the same with the 95% quantile.
# A plain draw inside 95% puts about 68/95 of the points, roughly 18 of
# 25, inside 68%. The test needs more points in the outer shell, where
# the parameters move further from the fiducial, so the sample has two
# fixed groups (maintainer decision, for LCDM and w0wa samples alike):
FOCUSED_INNER = 13  # rows inside the joint 68% region
FOCUSED_SHELL = 12  # rows between the joint 68% and 95% regions
FOCUSED_INNER_PROBABILITY = 0.68
FOCUSED_OUTER_PROBABILITY = 0.95
# The largest number of proposals before a draw gives up. A full sample
# normally needs below a few hundred; reaching this limit means the
# prior or the support cuts remove almost the whole Fisher region.
FOCUSED_MAX_PROPOSALS = 1000000
# Relative tolerance of every reader's region check: a reader recomputes
# r2 from the saved rows, and the rounding of that solve differs from the
# writer's (and between BLAS builds) by a few ulp.
FOCUSED_RADIUS_TOLERANCE = 1.e-10
# The writer rejects a proposal whose r2 lies within this relative margin
# of either chi2 radius (reason "boundary"). The margin is ten times the
# reader tolerance, so a reader that recomputes r2 can never move a row
# across a radius and flip the 13 / 12 count.
FOCUSED_BOUNDARY_MARGIN = 1.e-9
# Relative tolerance of a replay's row comparison: the proposal walk
# (indices, rejections, groups) is exact on every machine, while the rows
# center + L g differ by ~1e-14 between BLAS builds (Cholesky, gemv); the
# 3x2pt bank replays at 2.7e-13 on one machine, so the limit keeps a margin.
FOCUSED_REPLAY_RTOL = 1.e-11


def focused_limits(
    dimension,  # number of coordinates of the Fisher Gaussian
):
    """Return the chi2 radii of the joint 68% and 95% Fisher regions.

    Arguments:
      dimension = number of coordinates of the Fisher Gaussian (positive int).

    Returns:
      (inner_limit, outer_limit), the chi2 quantiles of probability
      FOCUSED_INNER_PROBABILITY and FOCUSED_OUTER_PROBABILITY with
      dimension degrees of freedom (floats).
    """
    from scipy.stats import chi2

    if not isinstance(dimension, int) or 1 > dimension:
        raise ValueError(
            f"The Fisher region needs a positive integer dimension, got {dimension!r}.",
        )
    inner_limit = float(chi2.ppf(FOCUSED_INNER_PROBABILITY, dimension))
    outer_limit = float(chi2.ppf(FOCUSED_OUTER_PROBABILITY, dimension))
    return inner_limit, outer_limit


def draw_focused_rows(
    proposal,  # dict describing the proposal distribution (see below)
    check_row,  # function(row) -> "" when the row passes, else a reason name
    seed,  # seed of the numpy generator of the proposals
    max_proposals=FOCUSED_MAX_PROPOSALS,  # proposals before giving up
):
    """Draw the 25 focused rows: FOCUSED_INNER inner and FOCUSED_SHELL shell rows.

    Every writer of a focused sample and every replay check calls this
    one function, so a replay walks exactly the proposals of the writer.
    The walk is sequential: proposal number k is the k-th draw of one
    numpy generator seeded with seed. Each proposal has a row and its
    squared Fisher distance r2. In this order:
      0. r2 within FOCUSED_BOUNDARY_MARGIN (relative) of either radius:
         rejected as "boundary", so no saved row sits on a region edge;
      1. r2 > outer_limit (outside the joint 95% region): rejected as
         "joint_95";
      2. the proposal's group is full (inner group when r2 <= inner_limit,
         shell group otherwise): rejected as "group_full";
      3. a nonfinite row, or a row check_row refuses: rejected under
         "prior" or under the reason name check_row returns;
      4. a row equal to an accepted one: rejected as "duplicate";
      5. otherwise the row joins its group.
    The walk stops when both groups are full. Because the group test
    comes before check_row, an expensive check (a CAMB sigma8 window)
    runs only for proposals that can still join the sample.

    The proposal is the Gaussian of the Fisher region:
    proposal = {"kind": "gaussian", "center", "root", "root_of"}.
    One proposal draws g, a vector of independent standard normals
    (generator.normal), and sets r2 = g.g. With root_of = "covariance",
    root is the lower Cholesky factor L of the covariance C = L L^T and
    row = center + L g. With root_of = "precision", root is the lower
    Cholesky factor L of the Fisher precision F = L L^T and
    row = center + dx, where dx solves L^T dx = g. Both rows have
    covariance C = F^-1, and in both cases r2 = g.g is exactly the
    squared Fisher distance of the row.

    Arguments:
      proposal      = dict above; arrays are numpy float64.
      check_row     = function(row) returning "" when the row passes, else a short reason
                      name (for example "prior"), counted in the rejections.
      seed          = integer seed of np.random.default_rng.
      max_proposals = largest number of proposals (default: FOCUSED_MAX_PROPOSALS).

    Returns:
      dict with
        "rows"             = accepted rows (numpy arrays), in acceptance order;
        "inner"            = bool per accepted row, True inside 68%;
        "radius2"          = r2 per accepted row;
        "proposal_indices" = proposal number of each accepted row;
        "proposals"        = proposals used, up to the last accepted one;
        "rejected"         = {reason: count};
        "inner_limit", "joint_95_limit" = chi2 radii of the two regions.

    Raises:
      ValueError for an unknown proposal kind, or when the groups are
      not full after max_proposals proposals.
    """
    import numpy as np
    from scipy.linalg import solve_triangular

    if "gaussian" != proposal["kind"]:
        raise ValueError(
            f"Unknown focused proposal kind {proposal['kind']!r}; use 'gaussian'.",
        )
    center = np.asarray(proposal["center"], dtype=np.float64)
    root = np.asarray(proposal["root"], dtype=np.float64)
    root_of = proposal["root_of"]
    if root_of not in ("covariance", "precision"):
        raise ValueError(
            f"root_of must be 'covariance' or 'precision', got {root_of!r}.",
        )
    dimension = len(center)
    if root.shape != (dimension, dimension):
        raise ValueError(
            f"The Cholesky factor has shape {root.shape}; the center "
            f"needs ({dimension}, {dimension}).",
        )
    inner_limit, outer_limit = focused_limits(dimension=dimension)

    generator = np.random.default_rng(seed)
    rows = []
    inner_flags = []
    radii = []
    proposal_indices = []
    inner = 0
    shell = 0
    # the four reasons every walk can count; a check_row reason other
    # than these is added the first time it occurs
    rejected = {
        "joint_95": 0,
        "prior": 0,
        "duplicate": 0,
        "group_full": 0,
    }
    for index in range(max_proposals):
        if FOCUSED_INNER == inner and FOCUSED_SHELL == shell:
            break
        # one proposal: the row and its squared Fisher distance
        gaussian = generator.normal(size=dimension)
        radius2 = float(gaussian @ gaussian)
        if "covariance" == root_of:
            row = center + root @ gaussian
        else:
            # dx solves L^T dx = g (L^T is upper triangular)
            offset = solve_triangular(root.T, gaussian, lower=False)
            row = center + offset
        # 0. too close to a region edge for a reader to classify safely;
        # the reason is added on first use, so a walk that never meets
        # an edge keeps the four standard reasons only
        near_inner = abs(radius2 - inner_limit) <= FOCUSED_BOUNDARY_MARGIN * inner_limit
        near_outer = abs(radius2 - outer_limit) <= FOCUSED_BOUNDARY_MARGIN * outer_limit
        if near_inner or near_outer:
            if "boundary" not in rejected:
                rejected["boundary"] = 0
            rejected["boundary"] += 1
            continue
        # 1. outside the joint 95% region
        if radius2 > outer_limit:
            rejected["joint_95"] += 1
            continue
        # 2. the group of this proposal is already full
        is_inner = radius2 <= inner_limit
        if is_inner and FOCUSED_INNER == inner:
            rejected["group_full"] += 1
            continue
        if not is_inner and FOCUSED_SHELL == shell:
            rejected["group_full"] += 1
            continue
        # 3. a nonfinite row is outside every prior; then the caller's
        # checks (prior, hard cuts, support, windows)
        reason = ""
        if not np.isfinite(row).all():
            reason = "prior"
        else:
            reason = check_row(row)
        if "" != reason:
            if reason not in rejected:
                rejected[reason] = 0
            rejected[reason] += 1
            continue
        # 4. the same row twice would test one point twice
        duplicate = False
        for previous in rows:
            if np.array_equal(row, previous):
                duplicate = True
        if duplicate:
            rejected["duplicate"] += 1
            continue
        # 5. accepted
        rows.append(row)
        inner_flags.append(is_inner)
        radii.append(radius2)
        proposal_indices.append(index)
        if is_inner:
            inner += 1
        else:
            shell += 1
    if FOCUSED_INNER != inner or FOCUSED_SHELL != shell:
        raise ValueError(
            f"After {max_proposals} proposals the focused sample has {inner} "
            f"inner and {shell} shell rows; it needs {FOCUSED_INNER} and "
            f"{FOCUSED_SHELL}. Rejections: {rejected}. The prior or support "
            "cuts remove almost the whole Fisher region.",
        )
    return {
        "rows": rows,
        "inner": inner_flags,
        "radius2": radii,
        "proposal_indices": proposal_indices,
        # proposals used: up to and including the last accepted one
        "proposals": proposal_indices[-1] + 1,
        "rejected": rejected,
        "inner_limit": inner_limit,
        "joint_95_limit": outer_limit,
    }


def focused_radius2(
    rows,  # (n, d) saved rows, columns in the matrix order
    center,  # (d,) Fisher center
    matrix,  # (d, d) covariance C or precision F = C^-1
    matrix_kind,  # "covariance" or "precision"
):
    """Return the squared Fisher distance r2 of every saved row.

    r2 = (x - center)^T C^-1 (x - center). With a covariance, the
    Cholesky factor L (C = L L^T) gives z = L^-1 (x - center), a vector
    of unit covariance, and r2 = z.z. With a precision F, r2 = dx^T F dx
    directly.

    Arguments:
      rows        = (n, d) float array, columns in the order of matrix.
      center      = (d,) Fisher center.
      matrix      = (d, d) covariance or precision.
      matrix_kind = "covariance" or "precision".

    Returns:
      (n,) float array of r2.
    """
    import numpy as np

    offsets = np.asarray(rows, dtype=np.float64) - np.asarray(center, dtype=np.float64)
    if "covariance" == matrix_kind:
        root = np.linalg.cholesky(matrix)
        normalized = np.linalg.solve(root, offsets.T).T
        return np.sum(normalized * normalized, axis=1)
    if "precision" == matrix_kind:
        # einsum "ni,ij,nj->n" is the quadratic form of each row n
        return np.einsum("ni,ij,nj->n", offsets, matrix, offsets)
    raise ValueError(
        f"matrix_kind must be 'covariance' or 'precision', got {matrix_kind!r}.",
    )


def check_focused_groups(
    radius2,  # (25,) squared Fisher distances of the saved rows
    dimension,  # number of coordinates of the Fisher Gaussian
    label,  # file or sample named in an error
    inner=None,  # optional saved bool per row, True for the inner group
):
    """Require FOCUSED_INNER rows inside 68% and FOCUSED_SHELL rows in the 68-95% shell.

    Every reader of a focused sample calls this check before using the
    rows. Without saved group flags, each row is classified by its r2.
    With saved flags (written by draw_focused_rows), the flags give the
    counts and each r2 must agree with its flag up to
    FOCUSED_RADIUS_TOLERANCE, so a boundary row recomputed with
    different rounding does not fail.

    Arguments:
      radius2   = (n,) float array of r2 values of the saved rows.
      dimension = number of coordinates of the Fisher Gaussian.
      label     = file or sample named in an error.
      inner     = optional (n,) bool array of saved group flags.

    Returns:
      (n,) bool array, True for the inner rows.

    Raises:
      ValueError when the counts are not FOCUSED_INNER and FOCUSED_SHELL,
      a row lies outside the joint 95% region, or a saved flag
      disagrees with its r2.
    """
    # The inner and shell counts are checked separately so a valid total cannot hide a
    # misplaced focused point.
    import numpy as np

    radius2 = np.asarray(radius2, dtype=np.float64)
    inner_limit, outer_limit = focused_limits(dimension=dimension)
    count = FOCUSED_INNER + FOCUSED_SHELL
    if (count,) != radius2.shape or not np.isfinite(radius2).all():
        raise ValueError(
            f"{label}: a focused sample has {count} finite distances, "
            f"got shape {radius2.shape}.",
        )
    high = 1.0 + FOCUSED_RADIUS_TOLERANCE
    low = 1.0 - FOCUSED_RADIUS_TOLERANCE
    if inner is None:
        flags = radius2 <= inner_limit
    else:
        flags = np.asarray(inner)
        if flags.dtype != bool or flags.shape != radius2.shape:
            raise ValueError(f"{label}: save one bool group flag per row.")
    problems = []
    # Pointwise radii enforce the intended inner region and shell, beyond the aggregate
    # counts.
    for row in range(count):
        if radius2[row] > outer_limit * high:
            problems.append(f"row {row}: r2 = {radius2[row]:.6g} outside 95%")
        elif flags[row] and radius2[row] > inner_limit * high:
            problems.append(f"row {row}: inner flag but r2 = {radius2[row]:.6g}")
        elif not flags[row] and radius2[row] <= inner_limit * low:
            problems.append(f"row {row}: shell flag but r2 = {radius2[row]:.6g}")
    inner_count = int(np.count_nonzero(flags))
    if FOCUSED_INNER != inner_count:
        problems.append(
            f"{inner_count} inner and {count - inner_count} shell rows",
        )
    if problems:
        raise ValueError(
            f"{label}: the focused sample needs {FOCUSED_INNER} rows inside the "
            f"joint 68% region (r2 <= {inner_limit:.6g}) and {FOCUSED_SHELL} "
            f"between 68% and 95% (r2 <= {outer_limit:.6g}): "
            + "; ".join(problems)
            + ". Redraw the sample with the shared draw_focused_rows.",
        )
    return flags


def load_reference_focused_summary(
    reference,  # saved Fisher reference folder
):
    """Read the Fisher summary that defines a reference's focused region.

    A saved Fisher reference folder (an E5 benchmark under
    tests/fisher_reference, or a matched w0wa MCMC bank) is the
    committed definition of its focused region: reference.json holds
    the Fisher names, the center and the prior bounds, and
    bounded_covariance.txt the covariance of the Fisher Gaussian
    restricted to those bounds. Nothing else is needed to draw or to
    check a focused sample.

    Arguments:
      reference = folder with reference.json and bounded_covariance.txt.

    Returns:
      dict with "names" (list), "center" (d,), "covariance" (d, d),
      "lower" and "upper" (d,), float64 arrays in the name order; a
      missing bound (None in reference.json, or no bounds at all)
      becomes -inf or +inf.

    Raises:
      ValueError when the covariance header names differ from
      reference.json or the shapes disagree.
    """
    import json
    from pathlib import Path

    import numpy as np

    reference = Path(reference)
    metadata = json.loads((reference / "reference.json").read_text())
    names = list(metadata["names"])
    path = reference / "bounded_covariance.txt"
    with path.open() as stream:
        header = stream.readline().removeprefix("#").split()
    covariance = np.loadtxt(path, ndmin=2)
    if header != names or covariance.shape != (len(names), len(names)):
        raise ValueError(
            f"{path}: the covariance must have the reference.json names in "
            f"order and shape ({len(names)}, {len(names)}).",
        )
    # a matched w0wa bank records no bounds: its draw checks the MCMC
    # prior instead, so its bounds are infinite here
    saved_lower = metadata.get("lower", [None] * len(names))
    saved_upper = metadata.get("upper", [None] * len(names))
    lower = []
    upper = []
    for index in range(len(names)):
        # JSON stores an infinite bound as null (None in Python)
        low = saved_lower[index]
        high = saved_upper[index]
        lower.append(-np.inf if low is None else float(low))
        upper.append(np.inf if high is None else float(high))
    return {
        "names": names,
        "center": np.asarray(metadata["center"], dtype=np.float64),
        "covariance": covariance,
        "lower": np.asarray(lower),
        "upper": np.asarray(upper),
    }


def check_reference_focused_table(
    table,  # path of a named-column focused table ("# name ..." header)
    reference,  # saved Fisher reference folder of that table
):
    """Check the 13 inner and 12 shell rows of a saved focused table.

    The reference folder defines the region (load_reference_focused_summary).
    The table may hold more columns than the Fisher (fixed coordinates
    such as the extra TATT parameters); only the Fisher columns enter r2.

    Arguments:
      table     = path of the focused table, first line "# name name ...".
      reference = folder with reference.json and bounded_covariance.txt.

    Returns:
      (25,) bool array, True for the rows inside the joint 68% region.

    Raises:
      ValueError when a Fisher name is missing from the table, or the
      rows are not 13 inside 68% and 12 between 68% and 95%.
    """
    # The reference summary fixes parameter order before the table is checked for the
    # expected focused geometry.
    from pathlib import Path

    import numpy as np

    table = Path(table)
    summary = load_reference_focused_summary(reference)
    names = summary["names"]
    with table.open() as stream:
        header = stream.readline().removeprefix("#").split()
    rows = np.loadtxt(table, ndmin=2)
    columns = []
    for name in names:
        if name not in header:
            raise ValueError(f"{table}: the Fisher coordinate {name} is missing.")
        columns.append(header.index(name))
    radius2 = focused_radius2(
        rows=rows[:, columns],
        center=summary["center"],
        matrix=summary["covariance"],
        matrix_kind="covariance",
    )
    return check_focused_groups(
        radius2=radius2,
        dimension=len(names),
        label=str(table),
    )


def focused_table_digest(
    path,  # saved focused N-models table (.npz with names, values, seed)
):
    """Identify a set of focused points by its names, values and random seed.

    These three inputs are the payload, the part of the table that defines
    the sample. The archive also records how points were drawn, including
    rejected proposals. Rewriting that history can change the file even
    when the points stay the same. The project therefore stores the expected
    digest of just the sample in NMODELS_FOCUSED_POINT_TABLES.

    The payload text is the JSON of {"names": [...], "seed": int},
    followed by the values as little-endian float64 bytes in row order.
    A table with TATT rows (tatt_names, tatt_values) adds the JSON of
    {"tatt_names": [...]} and those values the same way; a table without
    them keeps its digest.

    Arguments:
      path = path of the .npz table.

    Returns:
      the hexadecimal SHA-256 digest (str).
    """
    # Hash names and little-endian values together; equal bytes with different parameter
    # labels are different samples.
    import json

    import numpy as np

    with np.load(path, allow_pickle=False) as table:
        names = table["names"].tolist()
        values = np.ascontiguousarray(table["values"], dtype="<f8")
        seed = int(table["seed"])
        tatt = None
        if "tatt_values" in table.files:
            tatt = (table["tatt_names"].tolist(),
                    np.ascontiguousarray(table["tatt_values"], dtype="<f8"))
    header = json.dumps({"names": names, "seed": seed}, sort_keys=True)
    hasher = hashlib.sha256()
    hasher.update(header.encode())
    hasher.update(values.tobytes())
    if tatt is not None:
        hasher.update(json.dumps({"tatt_names": tatt[0]}).encode())
        hasher.update(tatt[1].tobytes())
    return hasher.hexdigest()


# The date and time written for every member of a deterministic .npz.
# A zip archive stores a modification time per member; numpy.savez
# writes the current time, so two saves of the same arrays differ in
# bytes. 1980-01-01 00:00:00 is the earliest time the zip format can
# store, the usual choice for reproducible archives.
NPZ_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)


def save_npz_deterministic(
    path,  # file to write (.npz)
    arrays,  # {name: numpy array}, written in the given order
):
    """Write arrays to an .npz file whose bytes depend only on the arrays.

    An .npz file is a zip archive with one .npy member per array.
    numpy.savez stamps each member with the current time, so the same
    arrays saved twice give two files with different SHA-256 digests,
    and every record that quotes the digest of the file changes with
    them. This writer builds the same archive with a fixed member time
    (NPZ_FIXED_DATE_TIME), no compression and the members in the order
    of arrays, so equal arrays always give equal bytes. numpy.load reads
    the file exactly like one written by numpy.savez.

    Arguments:
      path   = the .npz file to write; an existing file is replaced.
      arrays = dict {name: numpy array}; each name becomes the member "<name>.npy".
               Object arrays are refused (allow_pickle off), as numpy.load refuses them
               by default.

    Returns:
      nothing.

    Side effects:
      Writes path through a temporary file and a rename, so an
      interrupted write never leaves half an archive.
    """
    import io
    import zipfile

    import numpy as np

    temporary = str(path) + ".tmp"
    with zipfile.ZipFile(temporary, mode="w", compression=zipfile.ZIP_STORED) as archive:
        for name in arrays:
            # write_array produces the .npy bytes (a small header with
            # dtype and shape, then the raw data) into an in-memory file
            buffer = io.BytesIO()
            np.lib.format.write_array(
                buffer,
                np.asanyarray(arrays[name]),
                allow_pickle=False,
            )
            member = zipfile.ZipInfo(
                filename=name + ".npy",
                date_time=NPZ_FIXED_DATE_TIME,
            )
            # 0o600 << 16: the member's unix permission bits (rw for the
            # owner); fixed, so the umask of the machine never enters
            member.external_attr = 0o600 << 16
            archive.writestr(member, buffer.getvalue())
    os.replace(temporary, path)


def cocoa_relative_path(
    path,  # a file or folder named in a record
    tests_dir,  # the project's tests/ folder (u.TESTS_DIR)
):
    """Return how a record names a path: relative to the Cocoa/ folder.

    A record (a summary, a table, a log of changed files) is committed and
    read on other machines, so it must not carry the folders of the
    machine that wrote it. The Cocoa/ folder is three levels above a
    project's tests/ folder (Cocoa/projects/<project>/tests).

    Arguments:
      path      = a file or folder, absolute or relative to the current folder.
      tests_dir = the project's tests/ folder.

    Returns:
      the path relative to Cocoa/ (text), for example
      "projects/lsst_y1/chains/run/fisher.npz"; a path outside Cocoa/
      gives "outside-cocoa/<file name>", which names the file but not
      the machine's folders.
    """
    cocoa_root = os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(tests_dir))))
    absolute = os.path.abspath(path)
    relative = os.path.relpath(absolute, cocoa_root)
    # relpath climbs with ".." when the path is not below cocoa_root
    if relative.startswith(".."):
        return "outside-cocoa/" + os.path.basename(absolute)
    return relative


# -----------------------------------------------------------------------------
# Computation identity: what a saved record may be gated on
# -----------------------------------------------------------------------------
#
# A gate may only compare what the test computes from. The sources of the
# computation are the compiled CosmoLike code and its interface, the
# project likelihood, Cobaya, CAMB and the survey data. Test scripts,
# their comments, receipts and timing rows do not change a computed
# number: a saved record keeps their digests for the reader, but a check
# never compares them. Paths are relative to the Cocoa folder; the
# project's own folders are added by computation_sources_digest.
COMPUTATION_CORE_ROOTS = (
    "external_modules/code/cosmolike_core/cosmolike",
    "external_modules/code/cosmolike_core/cfastpt",
    "external_modules/code/cosmolike_core/theory",
    "cobaya/cobaya",
    "external_modules/code/CAMB",
)
# Build products and caches change with every compilation, not with the
# source; they are left out (as in the lsst_y1 w0wa accuracy provenance).
COMPUTATION_BUILD_SUFFIXES = (".so", ".o", ".a", ".dylib", ".pyc", ".mod")


def computation_sources_digest(
    cocoa_root,  # the Cocoa folder
    project,  # project folder name, for example "lsst_y1"
):
    """Return one SHA-256 digest of every source file of the computation.

    The files are those under COMPUTATION_CORE_ROOTS plus the project's
    likelihood/ and interface/ folders and its data folder
    external_modules/data/<project>. The cosmolike/3pcf folder counts only
    for a 3PCF project (folder name containing "3pcf"). A folder named .git, build,
    Releaselib, __pycache__ or *.egg-info and the COMPUTATION_BUILD_SUFFIXES
    files are skipped. The digest is that of the JSON text of the sorted
    {relative path: file digest} table, so the same files give the same
    digest on every machine, whatever the checkout folder.

    Arguments:
      cocoa_root = path of the Cocoa folder.
      project    = project folder name.

    Returns:
      the hexadecimal SHA-256 digest (str).

    Raises:
      ValueError when a root folder is missing or holds no files.
    """
    import json
    from pathlib import Path

    cocoa_root = Path(cocoa_root)
    roots = list(COMPUTATION_CORE_ROOTS)
    roots.append(f"projects/{project}/likelihood")
    roots.append(f"projects/{project}/interface")
    roots.append(f"external_modules/data/{project}")
    files = {}
    for relative_root in roots:
        root = cocoa_root / relative_root
        if not root.is_dir():
            raise ValueError(f"Computation source folder missing: {root}")
        count = 0
        # rglob("*") lists every file and folder below root, recursively
        for path in sorted(root.rglob("*")):
            # test only the parts below root, so the name of the checkout
            # folder itself never matters
            parts = path.relative_to(root).parts
            skip = False
            for part in parts:
                if part in (".git", "build", "Releaselib", "__pycache__"):
                    skip = True
                if part.endswith(".egg-info"):
                    skip = True
            if path.suffix in COMPUTATION_BUILD_SUFFIXES:
                skip = True
            # The three-point (3PCF) module computes no two-point data
            # vector, so its sources enter only the digest of a 3PCF
            # project (one whose folder name contains "3pcf"); a change of
            # that module then leaves the stored two-point references valid.
            if (relative_root == COMPUTATION_CORE_ROOTS[0] and parts
                    and "3pcf" == parts[0] and "3pcf" not in project):
                skip = True
            if skip or not path.is_file():
                continue
            files[str(path.relative_to(cocoa_root))] = sha256_of(path)
            count += 1
        if 0 == count:
            raise ValueError(f"Computation source folder has no files: {root}")
    text = json.dumps(files, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


# Every project names its linear galaxy-bias parameters
# <SURVEY>_B1_<bin> (LSST_B1_1, DESI_B1_3, ...), and its amplitude
# As_1e9 (10^9 A_s)
LINEAR_BIAS_TAG = "_B1_"
AMPLITUDE_NAME = "As_1e9"


def largest_amplitude_ratio(
    point,  # {parameter name: value}
    fiducial,  # the frozen {parameter name: value} point
):
    """Return the largest clustering-amplitude ratio of a point.

    For linear, density-only galaxy clustering at fixed shape, the
    power of lens bin i is proportional to A_s b_i^2 (A_s the
    primordial amplitude, b_i the bin's linear bias), so a point's
    amplitude relative to the fiducial is
    A_i = (A_s/A_s,fid)(b_i/b_i,fid)^2. IF an entire error vector
    scaled by one common factor A_i at fixed covariance, its delta
    chi2 would grow by A_i^2. Velocity terms, other probes,
    nonlinear shape changes and unequal per-bin factors break that
    single-factor picture, so A_i is a diagnostic proxy for sorting
    a scan, not a decomposition of each error's cause.

    Arguments:
      point    = {parameter name: value}.
      fiducial = the frozen {parameter name: value} point.

    Returns:
      the largest A_i over the linear biases (LINEAR_BIAS_TAG) as a
      float, or None when the point samples no bias or no amplitude.
    """
    if AMPLITUDE_NAME not in point:
        return None
    as_ratio = point[AMPLITUDE_NAME]/fiducial[AMPLITUDE_NAME]
    largest = None
    for name in point:
        if LINEAR_BIAS_TAG not in name:
            continue
        amplitude = as_ratio*(point[name]/fiducial[name])**2
        if largest is None or amplitude > largest:
            largest = amplitude
    return largest


def held_parameter(
    name,  # a sampled parameter name
    hold,  # the hold list, a tuple of names and prefixes
):
    """Return whether the N-random-models hold list covers one parameter.

    An entry ending in "_" is a name prefix (<SURVEY>_B1_ covers every
    <SURVEY>_B1_<bin>); any other entry is an exact name.

    Arguments:
      name = a sampled parameter name.
      hold = the hold list, a tuple of names and prefixes.

    Returns:
      True when an entry covers the name.
    """
    for entry in hold:
        if entry.endswith("_"):
            if name.startswith(entry):
                return True
        elif name == entry:
            return True
    return False



# -----------------------------------------------------------------------------
# The sigma8 window of the test samples
# -----------------------------------------------------------------------------
#
# A broad test sample keeps only points whose CAMB sigma8 lies inside a
# window (the project's SIGMA8_WINDOW, for example 0.6 <= sigma8 <= 1).
# The box priors alone allow points far outside every survey constraint
# (sigma8 up to 1.6), where the accuracy of a setting says little about
# the chains. Each writer of a sample applies the window inside its own
# draw, so a script reproduces every row; the readers never run CAMB.


def sigma8_window_model(
    yaml_path,  # evaluate or benchmark yaml of the sample
    nuisance_prefix,  # name prefix of the survey nuisance parameters
):
    """Return a Cobaya model that computes CAMB's sigma8 and nothing else.

    The model keeps the theory block and the cosmological parameters of
    the yaml, so sigma8 is the example's own derived parameter. The
    survey likelihood is replaced by Cobaya's "one" (a constant
    likelihood): no data vector is computed. The survey nuisance
    parameters (their names start with nuisance_prefix) and the external
    prior block are left out, because only the survey likelihood reads
    them.

    Arguments:
      yaml_path       = the yaml whose CAMB block the sample is evaluated with.
      nuisance_prefix = the name prefix of the survey parameters, for example "LSST_".

    Returns:
      the Cobaya model; the caller closes it (model.close()).

    Raises:
      ValueError when the yaml does not derive sigma8.
    """
    # Nuisance parameters are fixed while the cosmology varies, isolating the sigma8
    # window from survey nuisance draws.
    from copy import deepcopy

    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(yaml_path))
    params = {}
    for name, spec in info["params"].items():
        if not name.startswith(nuisance_prefix):
            params[name] = spec
    model = make_model({
        "likelihood": {"one": None},
        "theory": deepcopy(info["theory"]),
        "params": params,
    })
    if "sigma8" not in model.parameterization.derived_params():
        model.close()
        raise ValueError(f"{yaml_path} does not derive sigma8.")
    return model


def camb_sigma8(
    model,  # sigma8_window_model() result
    point,  # {parameter name: value}; extra names are ignored
):
    """Return CAMB sigma8 at one point, or NaN when the evaluation fails.

    Arguments:
      model = the sigma8 model.
      point = the point; it must hold every sampled parameter of the model (the
              cosmological parameters).

    Returns:
      sigma8 (float); NaN for an exception, a nonfinite likelihood or a
      nonfinite sigma8 (a point outside the yaml's priors included).
    """
    import numpy as np

    values = {}
    for name in model.parameterization.sampled_params():
        values[name] = float(point[name])
    try:
        posterior = model.logposterior(params_values=values, cached=False)
        derived = dict(zip(model.parameterization.derived_params(), posterior.derived))
        value = float(derived.get("sigma8", np.nan))
    except Exception:
        return float("nan")
    if not (np.isfinite(posterior.loglike) and np.isfinite(value)):
        return float("nan")
    return value


def inside_sigma8_window(
    value,  # camb_sigma8() result
    window,  # (lower, upper)
):
    """Return True when a sigma8 value lies inside the window.

    A NaN (a failed evaluation) also returns True: the point is kept, so
    the scoring run records it as failed; failures are never redrawn
    (the rule of emulator._inside_sigma8_window).
    """
    import math

    if not math.isfinite(value):
        return True
    return window[0] <= value <= window[1]


def report_random_model(
    index,  # the model counter, 0-based (printed 1-based)
    n_models,  # how many models the run evaluates in total
    point,  # the drawn {parameter name: value} point
    chi2_high,  # the delta chi2 of the point
):
    """Print one N-random-models block. Advisory only.

    The delta is (v_high - v_default)^T C^-1 (v_high - v_default),
    with v_high the stored high-accuracy vector of the point and
    v_default the vector at the default settings, both masked, and C
    the frozen covariance. The three printed parameters locate the
    point inside the prior at a glance; the full point is
    reproducible from RANDOM_MODEL_SEED + index.

    Arguments:
      index     = the model counter, 0-based (printed 1-based).
      n_models  = how many models the run evaluates in total.
      point     = the drawn {parameter name: value} point.
      chi2_high = the delta chi2 of the point.

    Returns:
      chi2_high, the printed delta.
    """
    # inside the triple-quoted f-string, a backslash at the end of a
    # source line eats the newline: As_1e9, omegam, and ns print on
    # one line
    print(
        f"""
{'-' * 66}
RANDOM MODEL {index + 1}/{n_models}
  As_1e9 = {point['As_1e9']:.6f}   omegam = {point['omegam']:.6f}   \
ns = {point['ns']:.6f}
  delta chi2 = {chi2_high:+.6f}
{'-' * 66}""",
        flush=True,
    )
    return chi2_high


def report_random_model_summary(deltas):
    """Print the spread of the N-random-models deltas. Advisory only.

    The median rather than the mean: one point near a prior edge can
    carry a delta far above the rest, and the median keeps the
    typical numerical error readable next to that outlier (which the
    max still shows).

    Arguments:
      deltas = the per-model delta chi2 list of the N-random-models check, one float per
               model.

    Returns:
      (minimum, median, maximum) of the deltas as floats.
    """
    # The median describes typical broad-point error, while the maximum keeps the worst
    # model visible.
    import numpy as np

    lowest = float(np.min(deltas))
    middle = float(np.median(deltas))
    highest = float(np.max(deltas))
    print(
        f"  RANDOM MODELS SUMMARY ({len(deltas)} models): delta chi2 "
        f"min = {lowest:+.6f}  median = {middle:+.6f}  "
        f"max = {highest:+.6f}",
        flush=True,
    )
    return (
        lowest,
        middle,
        highest,
    )


def report_emul2_advisory(
    label,  # one line naming the emulated configuration
    chi2,  # the emulator chi2 computed in this run
    frozen_ref,  # the frozen emulator reference chi2
    exact_ref,  # the non-emulated reference chi2
    limit,  # historical score threshold retained for existing callers
):
    """Report the installed EMUL2 score and drift from its frozen score.

    The last two arguments and the return value preserve the calling
    convention used by older projects. The returned absolute difference
    of observed-data scores does not measure emulator prediction accuracy.
    """
    drift = chi2 - frozen_ref
    print(
        f"  {label}: EMUL2 chi2 = {chi2:.6f}, "
        f"frozen EMUL2 chi2 = {frozen_ref:.6f}, drift = {drift:+.6f}",
        flush=True,
    )
    return abs(chi2 - exact_ref)


def report_emul2_race(
    label,  # one line naming the emulated configuration
    fresh,  # chi2 of the point evaluated first on the model
    tenth,  # chi2 of the same point as the 10th of a row
):
    """Print one EMUL2 race check, advisory only.

    Arguments:
      label = one line naming the emulated configuration.
      fresh = chi2 of the point evaluated first on the model.
      tenth = chi2 of the same point as the 10th of a row.

    Returns:
      |tenth - fresh|, the printed difference. A value above
      RACE_TOLERANCE is flagged as a possible race or state leak, but
      nothing fails: the emulator checks only alert.
    """
    delta = abs(tenth - fresh)
    # the a-if-else expression picks the note from the comparison
    note = ("consistent" if delta < RACE_TOLERANCE
            else "WARNING: possible race condition or state leak")
    print(
        f"""
{'-' * 66}
EMUL2 ADVISORY: {label}
  fresh-model chi2    = {fresh:.8f}
  10th of 10 in a row = {tenth:.8f}
  |delta chi2|        = {delta:.8f}   ({note})
  OMP_NUM_THREADS     = {os.environ.get('OMP_NUM_THREADS')}
{'-' * 66}""",
        flush=True,
    )
    return delta


def report_nonlinear_comparison(
    label,  # one line naming the example, probe, and mask
    dchi2s,  # one squared prediction distance per fixed cosmology
):
    """Print the nonlinear prescription's distances from EE2.

    One row per cosmology with its drawn parameters and the chi2 of
    the selected prediction against the EE2 prediction, then the max and the
    median. There is no pass limit: the caller only checks that
    every cosmology produced a number.

    Arguments:
      label  = one line naming the example, probe, and mask.
      dchi2s = squared distances in the order of NONLINEAR_COMPARISON_POINTS.

    Returns:
      nothing; the report goes to stdout.
    """
    # Nonlinear-model distances are advisory; no acceptance limit is inferred from this
    # report.
    import numpy as np

    print(f"\n==== {label} ====", flush=True)
    for i, (cosmology, d) in enumerate(
            zip(NONLINEAR_COMPARISON_POINTS, dchi2s), start=1):
        print(
            f"  cosmology {i:2d}: omegam = {cosmology['omegam']:.6f}"
            f"  ns = {cosmology['ns']:.6f}"
            f"  As_1e9 = {cosmology['As_1e9']:.6f}"
            f"   delta chi2 = {d:.4f}",
            flush=True,
        )
    print(f"  max dchi2    = {max(dchi2s):.4f}   (advisory; no pass "
          "limit)", flush=True)
    print(f"  median dchi2 = {float(np.median(dchi2s)):.4f}",
          flush=True)


def _emulator_baryon_density_allowed(
    omegab,  # present-day baryon density fraction
    hubble,  # Hubble constant in km/s/Mpc
):
    """Say whether the physical baryon density sits inside the trained box.

    The matter-power emulators are trained with the physical density
    omega_b h^2 below 0.035; a point at or above that bound has no
    trained prediction and must be excluded from emulator comparisons.

    Returns:
      a boolean, or a boolean array when omegab is an array.
    """
    return 0.035 > omegab * (hubble / 100.0)**2


def _emulator_baryon_sample_mask(
    names,  # sampled parameter column names
    values,  # sampled values in column order
    record,  # saved cosmological parameter information
):
    """Mask the sampled rows whose baryon density the emulators support.

    Each coordinate (omegab, H0) comes from the sampled columns when the
    parameter varies, or from the record's fixed_<name> entry when it is
    held. When neither source names a coordinate the mask is True
    everywhere: such inputs carry no baryon-density information to test.

    Returns:
      a boolean array over the rows of values, or the scalar True.
    """
    coordinates = {}
    for name in ("omegab", "H0"):
        if name in names:
            coordinates[name] = values[..., names.index(name)]
        elif f"fixed_{name}" in record:
            coordinates[name] = float(record[f"fixed_{name}"])
        else:
            # Analytic test inputs and older saved archives can omit these coordinates.
            return True
    return _emulator_baryon_density_allowed(coordinates["omegab"], coordinates["H0"])
