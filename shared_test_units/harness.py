"""Shared harness machinery for the Cocoa project unit tests.

How to read this module
-----------------------
Start at CocoaTestHarness.__init__ for the project inputs, then follow
load_reference and the prediction and chi2 methods used by its tests.
Read the sequence-operation helpers only when tracing a compiled-interface
state change; the FAST-PT and nonlinear worker methods concern separate
comparison suites. A harness is this shared test controller bound to one
survey. The project module cocoa_test_utils.py is the adapter, or shim,
that supplies its settings. The .dataset file names the observed vector,
covariance and mask. The manifest lists the expected files and the SHA-256
digest of each one, a fingerprint calculated from its contents.

Each project checks its pinned configurations, reference chi2, repeated
evaluations on one model, numerical accuracy, baryonic feedback,
CFASTPT against FAST-PT, and Halofit against EuclidEmulator2.
Its tests/cocoa_test_utils.py supplies the examples, TATT point,
accuracy settings, datasets and comparison bounds. It builds one
CocoaTestHarness and exports its bound methods to the project tests and
generate_frozen_reference.py. A worked project example appears below.

The candidate matter-spectrum prior check is a separate accuracy study:
run_matter_emulator_prior_check reads the chosen current example, compares
two freshly computed predictions, and records the source, points and code
revisions under chains/. It never refreshes a frozen regression reference.

The frozen-state doctrine

The inputs and reference predictions live under tests/frozen/.
tests/manifest_sha256.json records a SHA-256 digest for every file.
The tests run the current likelihood, compiled CosmoLike, CAMB and
numerical dependencies on these saved inputs. Editing a live example,
likelihood default or survey file leaves the saved inputs unchanged.
The manifest verifies their identity. The reference comparisons test
the predictions made by the current code at the original sampled point.
This distinction matters when the numerical libraries or native binary
change between runs and the manifest itself still passes. Three types of file enter a check.

  - frozen/frozen_config_*.py: one auto-generated module per
    configuration holding (a) the complete cobaya configuration as a
    yaml string, with every likelihood option and every parameter
    written out, including the ones that normally come from the
    likelihood default files, and (b) the exact sampled-parameter
    point the reference chi2 was evaluated at. Because every default
    is materialized in the frozen copy, a later edit to a live
    default file is shadowed and cannot reach the test.
  - frozen/data/: the tests' own copy of the data vectors,
    covariances, n(z), and masks.
  - frozen/reference_chi2.json: the chi2 values recorded at freeze
    time; each reference test compares its freshly computed chi2
    against one of them. (frozen/EXAMPLE_*.yaml snapshots sit next
    to them to show which example supplied each configuration. The
    reference tests never load them, though a check may read one to
    recover a frozen option value, as LSST Y1's non-Limber cap
    check does.)

Every test first verifies the manifest (verify_frozen) and refuses
to run when any frozen file changed: a tampered frozen state must
not produce a plausible-looking chi2. Refreshing the frozen state is
a deliberate maintainer action: generate_frozen_reference.py
--overwrite.

Worker isolation

single_model_chi2, ten_in_a_row_chi2 and the baryon checks start a fresh
Python process, import the project's cocoa_test_utils by filename and
return their numbers in a temporary JSON file. Progress goes to the
terminal. Native data-vector dimensions live in C globals. Installing
a different-sized mask in the same process causes the native error
"IP::set_mask: inconsistent mask".

The race check runs all 11 evaluations on one model so state leaked
between evaluations changes the comparison. The default and higher
accuracy baryon models share example1's dimensions and can run in one
child. The parent sets COCOA_TESTS_WORKER=1 and OMP_NUM_THREADS in the
child's environment.

The zero-based comparisons

The numerical-accuracy checks compare the ordinary and refined theory vectors
at fixed physical parameters using the survey precision. Their squared distance
vanishes when the predictions agree, including away from an observed-data minimum.

Other families of checks also avoid comparing chi2 values taken against
shipped data far from its minimum, where the chi2 responds LINEARLY
to tiny numerical changes and a harmless rounding-level shift reads
as an alarming difference:

  - the baryon accuracy checks write the default-settings theory
    vector at the fiducial point, make it the data of a temporary
    dataset descriptor, and evaluate the pushed-settings model
    against it: the default chi2 against its own vector is zero by
    construction, so the pushed model's chi2 IS the delta, a pure
    numerics response at a minimum (_baryon_accuracy_delta_impl);
  - the CFASTPT-vs-FASTPT comparison prints each implementation's
    theory vector at the same 30 IA points and computes
    delta^T C^-1 delta between the vectors, with C^-1 the masked
    inverse covariance from the compiled interface: the chi2 of the
    implementation DIFFERENCE, zero when the vectors agree. Each of
    the three blocks (cfastpt; python FAST-PT at the pinned low
    settings; python FAST-PT at the doubled grids) runs in its own
    fresh subprocess, so no cobaya cache, CAMB state, or C global
    survives from one block into the next
    (_fastpt_comparison_block);
  - the Halofit-vs-EE2 comparison (advisory checks NL1/NL2) applies
    the same quadratic form to two nonlinear-P(k) sources at ten
    cosmologies: at each cosmology the EuclidEmulator2 vector is the
    reference the Halofit vector is measured against, again with one
    fresh subprocess per block (_nonlinear_comparison_block).

RUNNING A PROJECT SUITE

Each project keeps its test modules in tests/data_vector/; the
shim, conftest.py, generate_frozen_reference.py, frozen/, the
manifest, and pytest.ini sit one level up, in tests/. The
pytest.ini adds -s to every run, so each test's printed report
reaches the terminal instead of a bare PASSED. From the Cocoa/
folder, with the cocoa conda environment active:

    source start_cocoa.sh
    python -m pytest ./projects/<project>/tests/data_vector

A path to one file (.../data_vector/test_fastpt.py) runs that file
alone. Two options steer the comparison sweeps (conftest_addoption):
--high=1 runs the CFASTPT-vs-FASTPT sweep at the high-accuracy
settings instead of the frozen defaults, and --mask=<name> runs the
CFASTPT-vs-FASTPT and Halofit-vs-EE2 sweeps under another scale-cut
mask the project offers. Run one project per pytest invocation:
every project names its shim cocoa_test_utils, and a python process
keeps the first module it imports under a name, so a second
project's tests would bind to the first project's shim.

A WORKED EXAMPLE: A PROJECT SHIM

A new project "demo" whose compiled interface imports as
cosmolike_demo_interface writes tests/cocoa_test_utils.py as below
(data values abbreviated; the test modules, the generator,
conftest.py and the worker subprocesses reach this module only
through the shim's names):

    import os
    import sys

    TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
    FROZEN_DIR = os.path.join(TESTS_DIR, "frozen")
    MANIFEST_FILE = os.path.join(TESTS_DIR, "manifest_sha256.json")
    REFERENCE_FILE = os.path.join(FROZEN_DIR, "reference_chi2.json")

    # path-based import so it works before start_cocoa.sh's
    # python-path setup
    _CORE_DIR = os.path.abspath(os.path.join(
        TESTS_DIR, "..", "..", "..", "external_modules", "code",
        "cosmolike_core"))
    if _CORE_DIR not in sys.path:
        sys.path.insert(0, _CORE_DIR)
    import shared_test_units as _cct

    # ---- the project data --------------------------------------
    TATT_POINT = {"demo_A2_1": 0.05, ...}
    TATT_GENERATORS = {"tatt_demo.dataset": "example2"}
    EXAMPLES = {
        "example1": {
            "frozen_module": "frozen_config_example1.py",
            "provenance": "EXAMPLE_EVALUATE1.yaml",
            "likelihood": "demo.cosmic_shear",
            "tatt_dataset": "tatt_demo.dataset",
        },
        "example2": {...},
    }
    HIGH_ACCURACY_LIKELIHOOD = {...}
    ACCURACY_KNOBS = [...]
    FASTPT_COMPARISON_TOLERANCE = 0.2
    FASTPT_LOW_SETTINGS = {...}
    FASTPT_HIGH_SETTINGS = {...}

    # ---- project-independent constants, re-exported ------------
    REQUIRED_OMP_THREADS = _cct.REQUIRED_OMP_THREADS
    CHI2_TOLERANCE = _cct.CHI2_TOLERANCE
    RACE_TOLERANCE = _cct.RACE_TOLERANCE
    RACE_PERTURBATIONS = _cct.RACE_PERTURBATIONS
    HIGH_ACCURACY_CAMB_EXTRA_ARGS = (
        _cct.HIGH_ACCURACY_CAMB_EXTRA_ARGS)
    BARYON_METHODS = _cct.BARYON_METHODS
    BARYON_POINT_OVERRIDES = _cct.BARYON_POINT_OVERRIDES
    FASTPT_COMPARISON_POINTS = (
        _cct.fastpt_comparison_points("demo"))
    NONLINEAR_COMPARISON_POINTS = _cct.NONLINEAR_COMPARISON_POINTS

    # ---- the harness -------------------------------------------
    _H = _cct.CocoaTestHarness(
        worker_file=__file__,
        interface_module="cosmolike_demo_interface",
        examples=EXAMPLES,
        tatt_point=TATT_POINT,
        accuracy_knobs=ACCURACY_KNOBS,
        high_accuracy_likelihood=HIGH_ACCURACY_LIKELIHOOD,
        fastpt_low_settings=FASTPT_LOW_SETTINGS,
        fastpt_high_settings=FASTPT_HIGH_SETTINGS,
        fastpt_points=FASTPT_COMPARISON_POINTS,
    )

    # ---- module functions, re-exported -------------------------
    require_cocoa_environment = _cct.require_cocoa_environment
    assert_omp_threads = _cct.assert_omp_threads
    sha256_of = _cct.sha256_of
    make_model = _cct.make_model
    evaluate_chi2 = _cct.evaluate_chi2
    _evaluate_cached = _cct._evaluate_cached
    _load_datavector = _cct._load_datavector
    _baryon_method = _cct._baryon_method
    _baryon_dataset = _cct._baryon_dataset
    report_chi2_test = _cct.report_chi2_test
    report_race_test = _cct.report_race_test
    report_accuracy = _cct.report_accuracy
    report_knob = _cct.report_knob
    report_fastpt_comparison = _cct.report_fastpt_comparison
    report_nonlinear_comparison = _cct.report_nonlinear_comparison

    # ---- bound harness methods, re-exported --------------------
    compute_manifest = _H.compute_manifest
    verify_frozen = _H.verify_frozen
    load_reference = _H.load_reference
    _frozen_module = _H._frozen_module
    load_frozen_info = _H.load_frozen_info
    load_frozen_point = _H.load_frozen_point
    build_point = _H.build_point
    _single_model_chi2_impl = _H._single_model_chi2_impl
    _ten_in_a_row_impl = _H._ten_in_a_row_impl
    single_model_chi2 = _H.single_model_chi2
    ten_in_a_row_chi2 = _H.ten_in_a_row_chi2
    baryon_accuracy_delta = _H.baryon_accuracy_delta
    baryon_drift_chi2 = _H.baryon_drift_chi2
    _worker = _H._worker
    _run_isolated = _H._run_isolated
    _fastpt_comparison_info = _H._fastpt_comparison_info
    _fastpt_comparison_block = _H._fastpt_comparison_block
    _run_fastpt_comparison_worker = _H._run_fastpt_comparison_worker
    cfastpt_vs_fastpt_chi2s = _H.cfastpt_vs_fastpt_chi2s
    _nonlinear_comparison_block = _H._nonlinear_comparison_block
    halofit_vs_ee2_dchi2s = _H.halofit_vs_ee2_dchi2s

A project with one project-wide synthetic NLA vector also passes
nla_dataset="synthetic_demo.dataset" to the constructor; a project
whose EXAMPLES entries carry their own "nla_dataset" keys needs
nothing extra (the per-example key wins); a project that evaluates
NLA against its shipped data_file passes neither. A project whose
comparison sweeps offer more scale-cut masks passes, for example,
fastpt_masks=("frozen", "ones") and ships the matching frozen
dataset variants (the class docstring gives the naming rule). A
project with extra data blocks the generator reads
(SYNTHETIC_VECTORS, a NLA_DATASET constant) or project-only report
printers keeps them in the shim next to the data.

Some shim names are looked up by name from another process or file,
so they must keep their exact spelling: _worker (called by
_WORKER_DRIVER inside every worker), _fastpt_comparison_block and
_nonlinear_comparison_block (called by the child programs of the
comparison sweeps, so a project that runs those sweeps needs them),
and _cct and _H (read by the project's conftest.py; see the banner
before conftest_addoption). A missing name surfaces only where it is
looked up, as an AttributeError.

ADDING A TEST MODULE

A new test file in tests/data_vector/ copies the opening of an
existing one; the order of its first lines matters:

    import os

    # OpenMP reads OMP_NUM_THREADS once, when the compiled libraries
    # load: set it before ANY cobaya/cosmolike import
    os.environ["OMP_NUM_THREADS"] = "4"

    import sys
    import unittest

    # the shim lives one folder up, in tests/
    sys.path.insert(0, os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))
    import cocoa_test_utils as u

    class TestDemo(unittest.TestCase):

        @classmethod
        def setUpClass(cls):
            u.require_cocoa_environment()
            u.verify_frozen()
            cls.reference = u.load_reference()

        def test_1_chi2_matches_frozen_reference(self):
            chi2 = u.single_model_chi2("example1", tatt=False)
            ref = self.reference["example1_nla"]
            delta = u.report_chi2_test(
                1, "example1 (cosmic shear, NLA)", chi2, ref,
                u.CHI2_TOLERANCE)
            self.assertLess(
                delta, u.CHI2_TOLERANCE,
                msg=f"chi2 = {chi2:.6f} vs frozen reference "
                    f"{ref:.6f} (|delta| >= {u.CHI2_TOLERANCE})")

Each test computes its quantity through a harness method (which
spawns the worker), prints it with the matching report_* printer,
and asserts on the difference the printer returns; the printers
never assert. A race test calls u.assert_omp_threads() first.
Reference values enter frozen/reference_chi2.json only through
generate_frozen_reference.py --overwrite: a hand edit fails
verify_frozen.

MAP OF THIS FILE

  Section 1: MODULE CONSTANTS (identical in every project)
    REQUIRED_OMP_THREADS, CHI2_TOLERANCE, RACE_TOLERANCE
    RACE_PERTURBATIONS, HIGH_ACCURACY_CAMB_EXTRA_ARGS
    BARYON_METHODS, BARYON_POINT_OVERRIDES
    _baryon_method, _baryon_dataset  label helpers of BARYON_METHODS
    fastpt_comparison_points  the 30 comparison points, built for a
                              project's parameter prefix
    NONLINEAR_COMPARISON_POINTS  the ten Halofit-vs-EE2 cosmologies

  Section 2: MODULE FUNCTIONS (no project state)
    require_cocoa_environment, assert_omp_threads, sha256_of
    make_model, evaluate_chi2, _evaluate_cached, _load_datavector
    report_chi2_test, report_race_test, report_accuracy, report_knob
    report_fastpt_comparison, report_nonlinear_comparison

  Section 3: WORKER-SUBPROCESS PLUMBING (shared text)
    _WORKER_FLAG, _WORKER_DRIVER, _SEQUENCE_DRIVER
    setting sequences        SEQUENCE_OPS, SEQUENCE_EVALUATORS,
                             SEQUENCE_CHECKS (the settings changes, the
                             compared vectors and the reach checks of
                             setting_sequence_suite)

  Section 4: class CocoaTestHarness (bound to one project's spec)
    frozen-state integrity   compute_manifest, verify_frozen,
                             load_reference
    the chi2 pipeline        _frozen_module, load_frozen_info,
                             load_frozen_point, build_point,
                             _single_model_chi2_impl,
                             _ten_in_a_row_impl
    baryonic feedback        _baryon_accuracy_delta_impl,
                             _baryon_drift_chi2_impl
    worker isolation         _worker, _run_isolated
    setting sequences        _sequence_build, _sequence_worker,
                             run_sequence_leg
    test quantities          single_model_chi2, ten_in_a_row_chi2,
                             baryon_accuracy_delta, baryon_drift_chi2
    CFASTPT vs FASTPT        _fastpt_comparison_info,
                             _fastpt_comparison_block,
                             _run_fastpt_comparison_worker,
                             cfastpt_vs_fastpt_chi2s
    Halofit vs EE2           _nonlinear_comparison_block,
                             _run_nonlinear_comparison_worker,
                             halofit_vs_ee2_dchi2s
                             (points: NONLINEAR_COMPARISON_POINTS,
                             printer: report_nonlinear_comparison)

Module functions after the class: conftest_addoption and
conftest_configure, the shared implementation of every project's
conftest.py (see the section banner at the end of the file).
"""

import hashlib
import json
import os
import shutil
import tempfile

from .worker_process import run_worker
from .common import (
    _validate_test_threads,
    REQUIRED_OMP_THREADS,
    RACE_PERTURBATIONS,
    HIGH_ACCURACY_CAMB_EXTRA_ARGS,
    BARYON_POINT_OVERRIDES,
    _baryon_method,
    _baryon_dataset,
    NONLINEAR_COMPARISON_POINTS,
    require_cocoa_environment,
    sha256_of,
    make_model,
    evaluate_chi2,
    _evaluate_cached,
    _load_datavector,
    FASTPT_FROZEN_SETTINGS,
    RANDOM_MODEL_SEED,
    NMODELS_COUNT,
    EE2_ORIGINAL_COMMIT,
    EE2_ORIGINAL_SHIM,
    build_original_ee2,
    NMODELS_MAX_DRAWS,
    LINEAR_BIAS_TAG,
    AMPLITUDE_NAME,
    largest_amplitude_ratio,
    held_parameter,
)


# =============================================================================
# SECTION 3: WORKER-SUBPROCESS PLUMBING (shared text)
# =============================================================================
# One flag separates the two roles: the parent process (pytest or the
# generator) spawns workers; a process carrying this environment
# variable IS a worker and runs the physics in-process.
_WORKER_FLAG = "COCOA_TESTS_WORKER"

# The driver handed to `python -c` inside the worker: load the
# project's cocoa_test_utils from its file path (which builds its
# harness and re-exports _worker) and call _worker with the seven
# command-line arguments. The * in _worker(*sys.argv[2:9]) spreads
# the seven-element slice into seven separate arguments.
_WORKER_DRIVER = (
    "import importlib.util, sys\n"
    "spec = importlib.util.spec_from_file_location("
    "'cocoa_test_utils_worker', sys.argv[1])\n"
    "module = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(module)\n"
    "module._worker(*sys.argv[2:])\n"
)

# The setting-sequence worker's driver: the same file-path import, then
# _sequence_worker(spec file, result file).
_SEQUENCE_DRIVER = (
    "import importlib.util, sys\n"
    "spec = importlib.util.spec_from_file_location("
    "'cocoa_test_utils_worker', sys.argv[1])\n"
    "module = importlib.util.module_from_spec(spec)\n"
    "spec.loader.exec_module(module)\n"
    "module._sequence_worker(sys.argv[2], sys.argv[3])\n"
)


def _fiducial_prediction_distance(
    vector,  # current theory vector in full probe order
    precision,  # masked inverse survey covariance
    reference_path,  # private ordinary prediction and precision file
    ordinary,  # True saves the ordinary prediction before any refinement
):
    """Save the ordinary vector or measure a refinement in the same metric."""
    import numpy as np

    if 1 != vector.ndim or (vector.size, vector.size) != precision.shape:
        raise ValueError("Prediction and masked precision have incompatible shapes.")
    if not np.isfinite(vector).all() or not np.isfinite(precision).all():
        raise ValueError("Nonfinite fiducial prediction or masked precision.")

    # The first evaluation fixes both the prediction and its metric. A later change in
    # precision would invalidate the comparison.
    if ordinary:
        np.savez(
            reference_path,
            vector=vector,
            precision=precision,
        )
        return 0.0

    with np.load(reference_path, allow_pickle=False) as baseline:
        if vector.shape != baseline["vector"].shape:
            raise ValueError("The refinement changed the fiducial vector shape.")
        np.testing.assert_array_equal(precision, baseline["precision"])
        delta = vector - baseline["vector"]
    distance = float(delta @ precision @ delta)
    if not np.isfinite(distance) or 0 > distance:
        raise ValueError(f"Invalid fiducial prediction distance {distance}.")
    return distance


# ---- setting sequences: the named settings changes --------------------------
#
# A setting sequence (setting_sequence_suite in shared_test_units/suites.py)
# changes cosmolike settings in one process and compares the result with
# a process that saw only the final settings. Each operation below is one
# settings change a notebook can make between evaluations. It receives
# the worker's context dictionary (ci = the compiled interface, like =
# the likelihood object, model, point, harness) and keyword arguments
# read from the sequence's json description. Every array crossing into
# the compiled interface is a numpy array: carma turns a plain list of
# more than 16 entries into zeros.

def _sequence_nz_table(
    ctx,  # the worker context (ci, like)
    kind,  # "lens" or "source"
    nbin,  # the number of bins of the returned table
):
    """The likelihood's n(z) table cut or extended to nbin bins.

    The table has the z grid in column 0 and one n(z) per bin after it
    (read_nz_sample's layout). Extra bins repeat the last bin's n(z), a
    valid sample with a known support.

    Arguments:
      ctx  = the worker context (ci, like).
      kind = "lens" or "source".
      nbin = the number of bins of the returned table.

    Returns:
      a numpy array of shape (n_z, nbin + 1).
    """
    import numpy as np
    like = ctx["like"]
    tables = ctx["ci"].read_redshift_distributions(
        lens_multihisto_file=like.lens_file,
        lens_ntomo=int(like.lens_ntomo),
        source_multihisto_file=like.source_file,
        source_ntomo=int(like.source_ntomo),
    )
    if "lens" == kind:
        table = np.array(tables[0], dtype=float)
    else:
        table = np.array(tables[1], dtype=float)
    loaded = table.shape[1] - 1
    if nbin <= loaded:
        return np.ascontiguousarray(table[:, :nbin + 1])

    # The first column holds redshift. The slice -1: keeps the last bin
    # two-dimensional so it can stand in for extra bins in this cache test.
    columns = [table]
    for _ in range(nbin - loaded):
        columns.append(table[:, -1:])
    return np.ascontiguousarray(np.hstack(columns))


def _sequence_op_source_bins(
    ctx,  # the worker context
    nbin,  # the new number of source bins
    recount=True,  # True also calls init_ntomo_powerspectra
):
    """Install nbin source bins with zero shear calibration and photo-z.

    Arguments:
      ctx     = the worker context.
      nbin    = the new number of source bins.
      recount = True also calls init_ntomo_powerspectra (the pair counts follow the new
                bins).
    """
    import numpy as np
    ci = ctx["ci"]
    ci.init_source_sample_size(int(nbin))
    ci.set_source_sample(_sequence_nz_table(
        ctx,
        "source",
        int(nbin),
    ))
    ci.set_nuisance_shear_calib(M=np.zeros(int(nbin)))
    ci.set_nuisance_shear_photoz(bias=np.zeros(int(nbin)))
    if recount:
        ci.init_ntomo_powerspectra()


def _sequence_op_lens_bins(
    ctx,  # the worker context
    nbin,  # the new number of lens bins
    b1=1.5,  # the linear bias of every bin
    recount=True,  # True also calls init_ntomo_powerspectra
):
    """Install nbin lens bins with bias b1, no other bias and no photo-z.

    Arguments:
      ctx     = the worker context.
      nbin    = the new number of lens bins.
      b1      = the linear bias of every bin.
      recount = True also calls init_ntomo_powerspectra.
    """
    import numpy as np
    ci = ctx["ci"]
    n = int(nbin)
    ci.init_lens_sample_size(n)
    ci.set_lens_sample(_sequence_nz_table(
        ctx,
        "lens",
        n,
    ))
    ci.set_nuisance_bias(
        B1=np.full(n, float(b1)),
        B2=np.zeros(n),
        B_MAG=np.zeros(n),
        B3nl=np.zeros(n),
        BK=np.zeros(n),
    )
    try:
        ci.set_nuisance_clustering_photoz(bias=np.zeros(n))
    except TypeError:
        # some interfaces bind the setter with a second required
        # argument, the photo-z stretch (a width factor per bin, 1 =
        # unstretched); calling their binding without it raises
        # TypeError before any C++ runs, so the retry below is safe
        ci.set_nuisance_clustering_photoz(bias=np.zeros(n),
                                          stretch=np.ones(n))
    if hasattr(ci, "set_point_mass"):
        ci.set_point_mass(PMV=np.zeros(n))
    if recount:
        ci.init_ntomo_powerspectra()


def _sequence_op_recount(ctx):
    """Recount the tomographic pairs (init_ntomo_powerspectra)."""
    ctx["ci"].init_ntomo_powerspectra()


def _sequence_op_ggl_exclude(
    ctx,  # the worker context
    pairs,  # a list of [lens bin, source bin] pairs
):
    """Replace the excluded (lens, source) pairs.

    Arguments:
      ctx   = the worker context.
      pairs = a list of [lens bin, source bin] pairs.
    """
    import numpy as np
    flat = np.array(pairs, dtype=np.int32).flatten()
    ctx["ci"].init_ggl_exclude(flat)


def _sequence_op_call(
    ctx,  # the worker context
    name,  # the interface function, e.g. "init_IA"
    **kwargs,  # keyword arguments passed to the numerical operation
):
    """Call one interface setter by name with keyword arguments.

    Lists among the arguments become numpy arrays (integers stay
    integers), so long lists cross the pybind boundary intact.

    Arguments:
      ctx      = the worker context.
      name     = the interface function, e.g. "init_IA".
      **kwargs = its keyword arguments.
    """
    import numpy as np
    arguments = {}
    for key, value in kwargs.items():
        if isinstance(value, list):
            value = np.array(value)
        arguments[key] = value
    getattr(ctx["ci"], name)(**arguments)


def _sequence_op_init_data(
    ctx,  # the worker context
    mask="frozen",  # "frozen" for the likelihood's mask file
    drop=0,  # the number of leading kept entries to mask in addition
):
    """Reload the covariance, mask and data vector (init_data).

    Arguments:
      ctx  = the worker context.
      mask = "frozen" for the likelihood's mask file, or a file name in the same folder.
      drop = the number of leading kept entries to mask in addition, so two calls can load
             two different masks.
    """
    import numpy as np
    like = ctx["like"]
    mask_file = like.mask_file
    if "frozen" != mask:
        mask_file = os.path.join(os.path.dirname(like.mask_file), mask)
    if 0 < drop:
        table = np.loadtxt(mask_file)
        kept = np.flatnonzero(0 < table[:, 1])
        table[kept[:int(drop)], 1] = 0.0
        mask_file = os.path.join(ctx["scratch"], f"mask_drop{int(drop)}.mask")
        np.savetxt(
            mask_file,
            table,
            fmt=["%d", "%.1f"],
        )

    # After the mask change, select the initializer that matches the native data
    # layout. Cluster counts need a different layout from optical pairs.
    ci = ctx["ci"]
    extended = (hasattr(ci, "compute_data_vector_fourier_with_gg_cross_sizes")
                and 0 < int(ci.compute_data_vector_fourier_with_gg_cross_sizes()[3]))
    if extended:
        ci.init_data_fourier_gg_cross(
            like.cov_file,
            mask_file,
            like.data_vector_file,
        )
    elif hasattr(ci, "init_data_fourier") and "fourier" == ctx["space"]:
        ci.init_data_fourier(
            like.cov_file,
            mask_file,
            like.data_vector_file,
        )
    else:
        ci.init_data_real(
            like.cov_file,
            mask_file,
            like.data_vector_file,
        )


def _sequence_op_baryons(
    ctx,  # the worker context
    sim,  # the scenario label, e.g. "antilles-2"
    allsims,  # the library file name
):
    """Contaminate P(k) with one baryon scenario of an HDF5 library.

    Arguments:
      ctx     = the worker context.
      sim     = the scenario label, e.g. "antilles-2".
      allsims = the library file name, in the folder of the likelihood's mask file (the
                dataset folder).
    """
    folder = os.path.dirname(ctx["like"].mask_file)
    ctx["ci"].init_baryons_contamination(
        sim=sim, allsims=os.path.join(folder, allsims))


def _sequence_op_ia_model(
    ctx,  # the worker context
    model,  # 0 (NLA) or 1 (TATT)
):
    """Switch the intrinsic-alignment model, keeping the likelihood's
    redshift evolution and FAST-PT code (init_IA).

    Arguments:
      ctx   = the worker context.
      model = 0 (NLA) or 1 (TATT).
    """
    like = ctx["like"]
    ctx["ci"].init_IA(
        ia_model=int(model),
        ia_redshift_evolution=int(like.IA_redshift_evolution),
        ia_code=int(like.IA_code),
    )


def _sequence_op_bias_b1(
    ctx,  # the worker context
    code=None,  # the new b1 code; None restores the likelihood's own model
):
    """Replace the b1 evolution code of the likelihood's bias model.

    Arguments:
      ctx  = the worker context.
      code = the new b1 code; None restores the likelihood's own model.
    """
    import numpy as np
    model = np.array(ctx["like"].bias_model, dtype=float)
    if code is not None:
        model[0] = float(code)
    ctx["ci"].init_bias(bias_model=model)


def _sequence_op_halve_binning(ctx):
    """Keep every other angular bin or band center (a new layout)."""
    import numpy as np
    like = ctx["like"]
    if hasattr(like, "band_ells"):
        # every other center; a contiguous copy (carma refuses a strided view)
        ells = np.ascontiguousarray(np.array(like.band_ells, dtype=float)[::2])
        ctx["ci"].init_binning_fourier_ells(
            ells=ells, lmax_shear=int(np.ceil(ells[-1])))
    elif hasattr(like, "ncl"):
        # log-spaced bands: (count, l_min, l_max, l_max of shear), under
        # the two attribute spellings the Fourier likelihoods use
        lmin = getattr(
            like,
            "l_min",
            getattr(
                like,
                "lmin",
                None,
            ),
        )
        lmax = getattr(
            like,
            "l_max",
            getattr(
                like,
                "lmax",
                None,
            ),
        )
        lmax_shear = getattr(
            like,
            "l_max_shear",
            getattr(
                like,
                "lmax_shear",
                None,
            ),
        )
        ctx["ci"].init_binning(
            int(like.ncl)//2,
            int(lmin),
            int(lmax),
            int(lmax_shear),
        )
    else:
        ctx["ci"].init_binning(
            int(like.ntheta)//2,
            like.theta_min_arcmin,
            like.theta_max_arcmin,
        )


def _sequence_op_cluster_ytransform(ctx):
    """Flip the cluster-lensing Y transform, keeping the likelihood's
    other cluster model choices (init_cluster_model).

    Arguments:
      ctx = the worker context.
    """
    like = ctx["like"]
    current = int(getattr(
        like,
        "cluster_ytransform",
        1,
    ))

    # Keep the cluster selection fixed and switch the binary transform with 1 -
    # current. This isolates the transform in the cache transition.
    ctx["ci"].init_cluster_model(
        mor_model=0,
        kernel_mode=int(getattr(
            like,
            "cluster_kernel_mode",
            0,
        )),
        selection_model=int(like.cluster_selection_model),
        ytransform=1 - current,
        include_ia=int(getattr(
            like,
            "cluster_include_ia",
            1,
        )),
        magnification=float(getattr(
            like,
            "cluster_magnification",
            -2.0,
        )),
    )


def _sequence_op_scale_band_centers(
    ctx,  # the worker context
    factor,  # the multiplier of the likelihood's band centers
):
    """Move every Fourier band center by one factor (the same count).

    Arguments:
      ctx    = the worker context.
      factor = the multiplier of the likelihood's band centers.
    """
    import numpy as np
    ells = float(factor)*np.array(ctx["like"].band_ells, dtype=float)
    ctx["ci"].init_binning_fourier_ells(
        ells=ells, lmax_shear=int(np.ceil(ells[-1])))


def _sequence_op_rebuild(
    ctx,  # the worker context; model, like and point are replaced
    example,  # the key of EXAMPLES to build
    overrides=None,  # optional {likelihood key: value}
):
    """Build a second likelihood in the same process and evaluate it.

    The likelihood's initialize runs initial_setup and its own setters,
    as a notebook building a second model does.

    Arguments:
      ctx       = the worker context; model, like and point are replaced.
      example   = the key of EXAMPLES to build.
      overrides = optional {likelihood key: value}.
    """
    ctx["harness"]._sequence_build(
        ctx,
        example,
        overrides,
    )
    evaluate_chi2(ctx["model"], ctx["point"])


SEQUENCE_OPS = {
    "source_bins": _sequence_op_source_bins,
    "lens_bins": _sequence_op_lens_bins,
    "recount": _sequence_op_recount,
    "ggl_exclude": _sequence_op_ggl_exclude,
    "call": _sequence_op_call,
    "init_data": _sequence_op_init_data,
    "baryons": _sequence_op_baryons,
    "ia_model": _sequence_op_ia_model,
    "bias_b1": _sequence_op_bias_b1,
    "halve_binning": _sequence_op_halve_binning,
    "cluster_ytransform": _sequence_op_cluster_ytransform,
    "scale_band_centers": _sequence_op_scale_band_centers,
    "rebuild": _sequence_op_rebuild,
}


# ---- setting sequences: what is compared ------------------------------------

# Multipoles of the Fourier spectra evaluators: integers and band-like
# centers from the non-Limber range up to the Limber range.
SEQUENCE_ELLS = (
    2.0,
    10.5,
    30.0,
    75.5,
    140.0,
    212.5,
    400.0,
    1000.0,
)


def _sequence_masked(ctx):
    """The masked theory vector the likelihood scores (data-vector space).

    Returns:
      a numpy array, the masked vector of the native space.
    """
    import numpy as np
    ci = ctx["ci"]
    # a single-space interface binds the generic name to its own space; a
    # dual-space one keeps it on the real layout and adds Fourier twins
    if ("fourier" == ctx["space"]
            and hasattr(ci, "compute_data_vector_fourier_masked")):
        if (hasattr(ci, "compute_data_vector_fourier_with_gg_cross_sizes")
                and 0 < int(ci.compute_data_vector_fourier_with_gg_cross_sizes()[3])):
            return np.array(ci.compute_data_vector_fourier_gg_cross_masked())
        return np.array(ci.compute_data_vector_fourier_masked())
    return np.array(ci.compute_data_vector_masked())


def _sequence_cluster(ctx):
    """The masked theory vector of the joint cluster analysis."""
    import numpy as np
    return np.array(ctx["ci"].compute_data_vector_cluster_masked())


def _sequence_sizes(ctx):
    """The probe-block sizes of the current layout (the pair counts)."""
    import numpy as np
    ci = ctx["ci"]
    if ("fourier" == ctx["space"]
            and hasattr(ci, "compute_data_vector_3x2pt_fourier_sizes")):
        return np.array(ci.compute_data_vector_3x2pt_fourier_sizes(),
                        dtype=float)
    return np.array(ci.compute_data_vector_3x2pt_real_sizes(), dtype=float)


def _sequence_chi2(ctx):
    """The masked vector followed by its chi2 against the loaded data."""
    import numpy as np
    vector = _sequence_masked(ctx)
    chi2 = ctx["ci"].compute_chi2(vector)
    return np.append(vector, float(chi2))


def _sequence_spectra(name):
    """An evaluator returning one family of tomographic spectra, flattened.

    Arguments:
      name = the interface function: xi_pm_tomo, w_gammat_tomo, w_gg_tomo, w_gk_tomo,
             w_ks_tomo (real space, no arguments), or C_ss_tomo_limber, C_gs_tomo_limber,
             C_gg_tomo_limber, C_gg_tomo, C_gk_tomo_limber, C_ks_tomo_limber (at
             SEQUENCE_ELLS).

    Returns:
      a function of the worker context returning a flat numpy array.
    """
    def evaluate(ctx):
        """Call the named interface function and flatten its arrays.

        ctx is the worker context dictionary; ctx["ci"] is the compiled
        interface. Tuple results (several tomographic blocks) are
        concatenated into one flat float array so sequences compare
        every entry.
        """
        import numpy as np
        function = getattr(ctx["ci"], name)
        if name.startswith("C_"):
            result = function(np.array(SEQUENCE_ELLS))
        else:
            result = function()

        # A single spectrum needs a one-element tuple. This lets the same loop
        # preserve the order of all returned blocks.
        parts = result if isinstance(result, tuple) else (result,)
        flat = []
        for part in parts:
            flat.append(np.array(part, dtype=float).flatten())
        return np.concatenate(flat)
    return evaluate


SEQUENCE_EVALUATORS = {
    "masked": _sequence_masked,
    "chi2": _sequence_chi2,
    "sizes": _sequence_sizes,
    "cluster": _sequence_cluster,
}
for _name in (
    "xi_pm_tomo",
    "w_gammat_tomo",
    "w_gg_tomo",
    "w_gk_tomo",
    "w_ks_tomo",
    "C_ss_tomo_limber",
    "C_gs_tomo_limber",
    "C_gg_tomo_limber",
    "C_gg_tomo",
    "C_gk_tomo_limber",
    "C_ks_tomo_limber",
):
    SEQUENCE_EVALUATORS[_name] = _sequence_spectra(_name)


# ---- setting sequences: reach checks ----------------------------------------

def _sequence_check_band_centers(
    ctx,  # project setting-sequence state
    low,  # lower multipole cutoff, inclusive
    high,  # upper multipole cutoff, exclusive
):
    """Raise unless a Fourier band center lies in [low, high).

    A multipole cap raised from low to high changes only band centers
    between the two caps; without one, the sequence never reaches the
    storage it tests.
    """
    import numpy as np
    ells = np.array(ctx["like"].band_ells, dtype=float)
    inside = (ells >= low) & (ells < high)
    if not np.any(inside):
        raise AssertionError(
            f"no band center in [{low}, {high}): the band centers run from "
            f"{ells.min()} to {ells.max()}; choose caps around a band center",
        )


SEQUENCE_CHECKS = {
    "band_centers": _sequence_check_band_centers,
}


# =============================================================================
# SECTION 4: THE PROJECT-BOUND HARNESS
# =============================================================================
class CocoaTestHarness:
    """The shared test machinery, bound to one project's data.

    A project's tests/cocoa_test_utils.py builds ONE instance and
    re-exports its bound methods under the names the test modules
    already import, so the project file reduces to its data plus the
    binding.

    Constructor arguments (the project spec):
      worker_file      = the project's cocoa_test_utils.py path
                         (__file__ in that module); the tests/ paths
                         and the worker-subprocess target derive from
                         it.
      interface_module = the compiled interface's import name, e.g.
                         "cosmolike_roman_real_interface" (the
                         CFASTPT-vs-FASTPT comparison reads the
                         masked inverse covariance from it).
      examples         = the project's EXAMPLES table, {name: entry}.
                         The harness reads these entry keys:
                         "frozen_module" (the configuration's file in
                         frozen/), "likelihood" (the cobaya likelihood
                         component name), "tatt_dataset" (the data
                         descriptor of the TATT variant, needed by
                         tatt=True and by a non-frozen mask), the
                         optional "nla_dataset" (a synthetic NLA
                         descriptor), and "emulator": True with
                         "exact_example" (the non-emulated entry
                         whose ggl_exclude layout an emulator entry
                         copies; see load_frozen_info). Other keys
                         serve the generator and the test modules.
      tatt_point       = the project's TATT_POINT, {parameter name:
                         value} replacing the frozen point's TATT
                         values.
      accuracy_knobs   = the project's ACCURACY_KNOBS list of (label,
                         likelihood overrides, camb extra_args
                         overrides) tuples, each evaluated alone.
      high_accuracy_likelihood = the project's likelihood-side
                         high-accuracy settings, {option: value},
                         applied together with
                         HIGH_ACCURACY_CAMB_EXTRA_ARGS.
      fastpt_low_settings, fastpt_high_settings = the comparison's
                         pinned fastpt extra_args tables.
      fastpt_points    = the comparison points under the project's
                         parameter prefix (fastpt_comparison_points).
      nla_dataset      = None, or one synthetic-NLA dataset name used
                         by EVERY example (a project whose examples
                         name their own carries "nla_dataset" keys in
                         EXAMPLES instead, which take precedence).
      fastpt_masks     = the scale-cut masks the CFASTPT-vs-FASTPT
                         comparison can run under (the --mask option
                         of the tests). "frozen" (always first) keeps
                         each example's own tatt_dataset; every other
                         name selects the frozen dataset variant
                         "<tatt_dataset stem>_<name>.dataset", a copy
                         of that descriptor whose mask_file line
                         names the chosen mask (e.g. "ones" for the
                         no-scale-cuts all-ones mask). The default
                         offers "frozen" alone.
      sequence_inputs  = optional callable taking an EXAMPLES key
                         and a TATT flag and returning a live Cobaya
                         configuration and its sampled parameter point.
                         With no callable, setting sequences use the
                         saved configurations and manifest.
    """

    __module__ = "shared_test_units"

    def __init__(
        self,
        worker_file,  # Python entry point for checks in a fresh process
        interface_module,  # compiled interface module for this project
        examples,  # project configurations indexed by example name
        tatt_point,  # sampled values for the TATT alignment model
        accuracy_knobs,  # likelihood accuracy settings varied by the checks
        high_accuracy_likelihood,  # likelihood settings for the high-accuracy reference
        fastpt_low_settings,  # coarse FAST-PT accuracy settings
        fastpt_high_settings,  # refined FAST-PT accuracy settings
        fastpt_points,  # cosmological points used for the FAST-PT comparison
        nla_dataset=None,  # dataset for the nonlinear-alignment example
        fastpt_masks=("frozen",),  # scale-cut masks for the FAST-PT checks
        sequence_inputs=None,  # configuration inputs for the setting-sequence checks
    ):
        """Bind the shared machinery to one project's data.

        Arguments:
          see the class docstring, which documents every constructor
          argument once, next to the project spec it belongs to.

        Returns:
          nothing; the instance carries the spec plus the tests/
          paths derived from worker_file.

        Raises:
          ValueError when the configured OpenMP thread count per worker is invalid.
          TypeError when sequence_inputs is given but is not callable.
        """
        _validate_test_threads()
        if sequence_inputs is not None and not callable(sequence_inputs):
            raise TypeError(
                f"sequence_inputs must be callable, got {type(sequence_inputs).__name__}. "
                "Pass a function returning the sequence configuration and point.",
            )
        # Everything the tests read or write lives relative to the
        # project's tests folder, so the suite works no matter which
        # directory pytest is launched from.
        self.worker_file = os.path.abspath(worker_file)
        self.tests_dir = os.path.dirname(self.worker_file)
        # the frozen state of a test run is its copy in RUN/tests/ (it
        # writes the N-models vectors there, never into tests/); otherwise
        # the committed one (baseline_yamls.test_output)
        from .baseline_yamls import test_output

        self.frozen_dir = test_output(
            tests_dir=self.tests_dir,
            relative="frozen",
        )
        self.manifest_file = test_output(
            tests_dir=self.tests_dir,
            relative="manifest_sha256.json",
        )
        self.reference_file = os.path.join(self.frozen_dir,
                                           "reference_chi2.json")
        self.interface_module = interface_module
        self.examples = examples
        self.tatt_point = tatt_point
        self.accuracy_knobs = accuracy_knobs
        self.high_accuracy_likelihood = high_accuracy_likelihood
        self.fastpt_low_settings = fastpt_low_settings
        self.fastpt_high_settings = fastpt_high_settings
        self.fastpt_points = fastpt_points
        self.nla_dataset = nla_dataset
        self.fastpt_masks = tuple(fastpt_masks)
        self.sequence_inputs = sequence_inputs

    # ---- frozen-state integrity ---------------------------------------------
    def compute_manifest(self):
        """Hash every file currently under tests/frozen/.

        __pycache__ folders and .pyc files are skipped: Python writes
        them as a side effect of importing the frozen modules, so
        hashing them would make the manifest fail after the first
        run. .DS_Store files (macOS Finder metadata) are skipped for
        the same reason.

        Arguments:
          none.

        Returns:
          a dictionary {relative path: sha256 digest}, with paths
          relative to the tests/ folder using "/" separators, sorted
          by path so the manifest file is stable across platforms.

        Raises:
          OSError when a frozen file cannot be read.
        """
        files = {}
        # os.walk visits every folder under frozen/, handing back the
        # folder path, its subfolder names, and its file names
        for (
            base,
            dirs,
            names,
        ) in os.walk(self.frozen_dir):
            # the comprehension keeps every subfolder name except
            # __pycache__; assigning through dirs[:] rewrites
            # os.walk's own list in place, which stops the walk from
            # entering the dropped folders (a plain dirs = ... would
            # not)
            dirs[:] = [d for d in dirs if "__pycache__" != d]
            for name in sorted(names):
                if ".DS_Store" == name or name.endswith(".pyc"):
                    continue
                full = os.path.join(base, name)
                # relative to the folder holding frozen/, so a run's
                # copy gives the same "frozen/..." names
                rel = os.path.relpath(
                    full,
                    os.path.dirname(self.frozen_dir),
                ).replace(os.sep, "/")
                files[rel] = sha256_of(full)
        # sorted(files.items()) orders the (path, digest) pairs by
        # path; dict() rebuilds the table in that order, so the
        # manifest json written from it never reshuffles between runs
        return dict(sorted(files.items()))

    def verify_frozen(self):
        """Fail every test up front when the frozen state was edited.

        Compares the stored manifest with a fresh hash of
        tests/frozen/ in both directions, so an edited file
        (CHANGED), a deleted file (MISSING), and a new file (EXTRA)
        are all reported. This runs before any model is built: a
        tampered frozen state must not produce a plausible-looking
        chi2.

        Arguments:
          none.

        Returns:
          nothing when every frozen file matches the manifest.

        Raises:
          AssertionError listing every mismatched path and pointing
          to generate_frozen_reference.py --overwrite for a
          deliberate refresh; AssertionError also when the manifest
          file itself is absent (the frozen state was never
          generated).
        """
        if not os.path.isfile(self.manifest_file):
            raise AssertionError(
                "tests/manifest_sha256.json is missing; run "
                "generate_frozen_reference.py --overwrite to create the "
                "frozen test state.",
            )
        # expected = the {relative path: sha256 digest} table written
        # at freeze time; it is the definition of "untouched"
        with open(self.manifest_file) as f:
            expected = json.load(f)["files"]
        # actual = the same table computed from the files on disk now
        actual = self.compute_manifest()
        # collect every discrepancy before raising: a report naming
        # all problem files at once beats failing on the first one
        problems = []
        for rel, digest in expected.items():
            if rel not in actual:
                # the manifest lists it but the file is gone from disk
                problems.append(f"MISSING  {rel}")
            elif actual[rel] != digest:
                # the file exists but at least one byte differs
                problems.append(f"CHANGED  {rel}")
        # both directions matter: a file ADDED to frozen/ is as
        # suspicious as an edited one, so the reverse scan runs too
        for rel in actual:
            if rel not in expected:
                problems.append(f"EXTRA    {rel}")
        if problems:
            raise AssertionError(
                "Frozen test data does not match tests/manifest_sha256.json "
                "(someone edited the frozen copies; the tests refuse to "
                "run):\n  "
                + "\n  ".join(problems)
                + "\nIf the change is deliberate, regenerate with "
                "generate_frozen_reference.py --overwrite.",
            )

    def load_reference(self):
        """Read the frozen reference chi2 values.

        Arguments:
          none.

        Returns:
          the dictionary stored in frozen/reference_chi2.json: one
          entry per configuration plus a "_meta" entry recording when
          and how the references were generated. The file sits inside
          frozen/, so verify_frozen() also protects it from editing.

        Raises:
          OSError when the reference file is absent (the frozen state
          was never generated).
        """
        with open(self.reference_file) as f:
            return json.load(f)

    # ---- the chi2 pipeline --------------------------------------------------
    def has_tatt(self, example):
        """Tell whether one example carries a TATT variant.

        The harness reads the TATT data vector of a configuration
        from its "tatt_dataset" key, so that key IS the statement
        "this example runs TATT": an example without it never gets
        the variant (the cluster combinations, whose lensing code has
        no TATT, are the standing case). The freeze generator asks
        before it evaluates a TATT reference; test modules of such
        examples simply never request the variant.

        Arguments:
          example = a key of the project's EXAMPLES table.

        Returns:
          True when the example has a TATT variant.

        Raises:
          KeyError when example names no EXAMPLES entry.
        """
        return "tatt_dataset" in self.examples[example]

    # cobaya and numpy are imported inside the functions, not at the
    # top of this module. The reason is OpenMP: OMP_NUM_THREADS must
    # be in the environment before the compiled libraries load, and
    # it is the TEST modules that set it, on their first line, before
    # importing this module's callers.
    def _frozen_module(self, example):
        """Load one frozen configuration module from its file path.

        importlib is used instead of a plain import statement because
        the frozen modules live inside frozen/, which is data, not a
        package: it has no __init__.py and is never on sys.path.
        Loading by path also guarantees the file that verify_frozen()
        hashed is exactly the file being executed.

        Arguments:
          example = a key of the project's EXAMPLES table.

        Returns:
          the loaded module, carrying the attributes `yaml_string`
          (the complete configuration) and `point` (the frozen
          evaluation point).

        Raises:
          KeyError when example names no EXAMPLES entry; OSError
          when the frozen module file is absent.
        """
        import importlib.util

        path = os.path.join(self.frozen_dir,
                            self.examples[example]["frozen_module"])
        # the importlib three-step: describe the file (spec), create
        # an empty module object from the description, then run the
        # file's code inside that object to fill in its attributes
        spec = importlib.util.spec_from_file_location(
            f"frozen_{example}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def load_frozen_info(
        self,
        example,  # a key of the project's EXAMPLES table
        tatt,  # True selects the TATT IA model, False keeps NLA
        high_accuracy=False,  # use the high-accuracy numerical settings
        overrides=None,  # None, or a pair
        baryon=None,  # baryonic-feedback choice for this evaluation
        fastpt=False,  # True computes the TATT terms with the python FAST-PT package
        fastpt_extra_args=None,  # the fastpt block's settings table
    ):
        """Build the cobaya input dictionary for one frozen configuration.

        Starts from the frozen module's yaml string and applies the
        run-time adjustments the tests need: the likelihood `path` is
        pointed at the absolute location of frozen/data, IA_model
        selects the intrinsic-alignment model, the data_file switches
        to the generated TATT or synthetic NLA vector when the
        project carries one, and cobaya's log level is raised so the
        component-loading chatter does not bury the test reports.

        An EXAMPLES entry carrying the "emulator" flag gets two more
        adjustments, both serving the accuracy measurement of
        test_emul2.py: its data_file becomes the non-emulated
        counterpart's synthetic vector (so |emulator - non-emulated|
        is the disagreement at the same data and nothing else), and
        the counterpart's ggl_exclude is copied in, because cosmolike
        only accepts a mask whose length equals the data-vector
        layout it computes from ggl_exclude.

        Arguments:
          example           = a key of the project's EXAMPLES table.
          tatt              = True selects the TATT IA model, False keeps NLA.
          high_accuracy     = True applies the project's high-accuracy likelihood settings
                              and HIGH_ACCURACY_CAMB_EXTRA_ARGS on top of the frozen
                              configuration (accuracy advisory checks only; not available
                              for emulator configurations, which have no camb block).
          overrides         = None, or a pair (likelihood overrides, camb extra_args
                              overrides) applied on top of the frozen configuration;
                              _single_model_chi2_impl builds this pair from one
                              ACCURACY_KNOBS entry.
          baryon            = None, or a BARYON_METHODS label: the bfmt theory block is
                              added with that method selected, the likelihood's
                              external_baryon_suppression switch is turned on, and the
                              method's parameter point enters the params block as fixed
                              values.
          fastpt            = True computes the TATT terms with the python FAST-PT package
                              (IA_code: 1) instead of the C cfastpt, adding the fastpt
                              theory block the computation requires. IA_code only matters
                              under TATT, so fastpt=True is combined with tatt=True.
          fastpt_extra_args = the fastpt block's settings table; None selects
                              FASTPT_FROZEN_SETTINGS, the configuration the frozen FAST-PT
                              references were computed with.

        Returns:
          the input dictionary ready for cobaya's get_model.

        Raises:
          ValueError when tatt or high_accuracy is requested for an
          emulator entry (the emulators were trained for the shipped
          IA settings and carry no camb accuracy knobs to push), or
          when a TATT_POINT name is absent from the frozen params.
        """
        from cobaya.yaml import yaml_load

        cfg = self.examples[example]
        # cfg.get("emulator") is None (falsy) for the non-emulated
        # entries, which do not carry the flag at all
        if cfg.get("emulator") and (tatt or high_accuracy):
            raise ValueError(
                f"{example}: the emulator configurations run only at "
                "their shipped IA settings (no TATT variant) and carry "
                "no camb accuracy knobs (no high_accuracy variant)",
            )
        # _frozen_module loads frozen/<frozen_module>.py by path and
        # hands back its yaml_string attribute: the complete
        # configuration with every option and parameter written out
        # at freeze time
        info = yaml_load(self._frozen_module(example).yaml_string)
        # the tests drive the model directly, so a sampler or output
        # block left in the info would only confuse cobaya; pop's
        # second argument makes the removal a no-op instead of an
        # error when the key is absent
        info.pop("sampler", None)
        info.pop("output", None)
        # log level WARNING (30): component-loading chatter would
        # bury the test reports
        info["debug"] = 30
        info["timing"] = False
        likelihood_block = info["likelihood"][cfg["likelihood"]]
        # the frozen string stores the ROOTDIR-relative data path;
        # the absolute path is independent of the working directory
        likelihood_block["path"] = os.path.join(self.frozen_dir, "data")
        # tests must not write files as a side effect: an example can
        # ship print_datavector: True aimed at chains/, which does
        # not exist in a fresh clone (the vector generators re-enable
        # printing deliberately, into their own directories)
        likelihood_block["print_datavector"] = False
        # intrinsic-alignment model selection: 0 = NLA, 1 = TATT (the
        # `1 if tatt else 0` form yields 1 when tatt is True, else 0)
        likelihood_block["IA_model"] = 1 if tatt else 0
        if tatt:
            # TATT evaluates against its own generated data vector so
            # the chi2 sits at a minimum (see the TATT_GENERATORS
            # comment in the project file)
            likelihood_block["data_file"] = cfg["tatt_dataset"]
        else:
            # a project with synthetic NLA vectors does the same for
            # NLA: the shipped data_file is real data (or an
            # off-minimum modelvector) and the fiducial point sits
            # away from its minimum. Per-example "nla_dataset" keys
            # win over the project-wide constant; a project with
            # neither keeps the shipped data_file.
            nla = cfg.get("nla_dataset") or self.nla_dataset
            if nla is not None:
                likelihood_block["data_file"] = nla
        if cfg.get("emulator"):
            # the dataset just selected belongs to the exact
            # counterpart, and cosmolike only accepts a mask whose
            # length equals the data-vector layout it computes from
            # ggl_exclude (see the docstring); copy the counterpart's
            # frozen layout so the two configurations describe the
            # same data vector
            exact_cfg = self.examples[cfg["exact_example"]]
            exact_module = self._frozen_module(cfg["exact_example"])
            exact_info = yaml_load(exact_module.yaml_string)
            exact_block = exact_info["likelihood"][exact_cfg["likelihood"]]
            # a cosmic-shear counterpart has no galaxy-galaxy lensing
            # part and therefore no ggl_exclude key; without the key
            # both configurations already use the default layout, so
            # there is nothing to copy
            if "ggl_exclude" in exact_block:
                likelihood_block["ggl_exclude"] = (
                    exact_block["ggl_exclude"])
        if high_accuracy:
            # dict.update merges the pushed settings into the block
            # in place, overwriting any key both sides carry
            likelihood_block.update(self.high_accuracy_likelihood)
            info["theory"]["camb"]["extra_args"].update(
                HIGH_ACCURACY_CAMB_EXTRA_ARGS)
        if overrides is not None:
            # one knob at a time (an ACCURACY_KNOBS entry): the same
            # mechanism as high_accuracy, restricted to a single
            # setting; the overrides pair unpacks into its two
            # dictionaries
            like_over, camb_over = overrides
            likelihood_block.update(like_over)
            info["theory"]["camb"]["extra_args"].update(camb_over)
        if tatt:
            # a TATT parameter can be SAMPLED in the frozen
            # configuration (it has a prior; build_point then sets
            # its value in the evaluation point) or FIXED (a block
            # with a value and no prior; it must be replaced here,
            # before the model is built, because a fixed parameter
            # cannot change per evaluation)
            for name, value in self.tatt_point.items():
                # .get returns None instead of raising when the name
                # is missing, so the error below can name the
                # parameter
                block = info["params"].get(name)
                if block is None:
                    raise ValueError(
                        f"TATT parameter {name} is not in the frozen "
                        "configuration",
                    )
                if isinstance(block, dict) and "prior" not in block:
                    block["value"] = value
        if fastpt:
            likelihood_block["IA_code"] = 1
            # the frozen configurations carry no fastpt block (the
            # live examples ship it commented out), so it is added
            # here with the same path the examples use. setdefault
            # hands back the existing "theory" dictionary, or first
            # inserts the empty {} and hands that back, so the
            # assignment lands inside info either way
            info.setdefault("theory", {})["fastpt"] = {
                "path": "./external_modules/code/FAST-PT",
            }
            if fastpt_extra_args is None:
                # the frozen references were computed on one shared
                # grid; FASTPT_FROZEN_SETTINGS reproduces it (see its
                # comment)
                fastpt_extra_args = FASTPT_FROZEN_SETTINGS
            # dict(...) copies, so a caller's settings table is never
            # shared with (or mutated through) the built model
            info["theory"]["fastpt"]["extra_args"] = dict(fastpt_extra_args)
        if baryon is not None:
            (
                _,
                theory_options,
                baryon_point,
            ) = _baryon_method(baryon)
            # the likelihood requests the suppression product only
            # when this switch is on (see external_baryon_suppression
            # in likelihood/_cosmolike_prototype_base.py)
            likelihood_block["external_baryon_suppression"] = True
            # dict(a, **b) builds a new dictionary with a's entries
            # plus b's: python_path tells cobaya where the bfmt class
            # lives
            info["theory"]["bfmt"] = dict(
                {"python_path": os.path.join(
                    os.environ["ROOTDIR"],
                    "external_modules",
                    "code",
                    "baryon_suppression",
                )},
                **theory_options,
            )
            for name, value in baryon_point.items():
                info["params"][name] = value
        return info

    def load_frozen_point(self, example):
        """Read the frozen evaluation point of one example.

        Arguments:
          example = a key of the project's EXAMPLES table.

        Returns:
          a fresh {parameter name: value} dictionary (copied, so a
          caller may modify it without affecting later calls).

        Raises:
          KeyError when example names no EXAMPLES entry (through
          _frozen_module).
        """
        # dict(...) builds a COPY of the module's point table: the
        # edits a caller makes stay in its copy, never in the module
        return dict(self._frozen_module(example).point)

    def build_point(
        self,
        model,  # initialized Cobaya model
        example,  # a key of the project's EXAMPLES table
        tatt,  # True replaces the TATT_POINT values
    ):
        """Assemble the exact point a test evaluates, with a safety check.

        The frozen point must cover the model's sampled parameters
        one to one. When likelihood or theory code changes its
        parameter set (a new nuisance parameter appears, or one is
        removed), evaluating would either fail cryptically or
        silently pick up a new default, so the mismatch is reported
        here by name instead.

        Arguments:
          model   = the cobaya Model the point will be evaluated on.
          example = a key of the project's EXAMPLES table.
          tatt    = True replaces the TATT_POINT values (nonzero A2/BTA) in the frozen
                    point; False evaluates it unchanged.

        Returns:
          a {parameter name: value} dictionary covering every sampled
          parameter of the model.

        Raises:
          AssertionError listing the parameters that appeared or
          vanished when the model's sampled set differs from the
          frozen point.
        """
        # load_frozen_point returns a copy of the frozen module's
        # point: the exact {parameter: value} table the references
        # were computed at
        point = self.load_frozen_point(example)
        # sampled = the parameters THIS model, built from today's
        # code, expects to receive; the frozen point must cover them
        # exactly. set() turns the name list into a set so the two
        # sides can be compared and subtracted; set(point) takes the
        # dictionary's KEYS
        sampled = set(model.parameterization.sampled_params())
        if tatt:
            # a TATT trial that samples the TATT coefficients
            # (projection_suites._open_tatt_coefficients) starts at
            # their TATT_POINT values
            for name, value in self.tatt_point.items():
                if name in sampled and name not in point:
                    point[name] = value
        if sampled != set(point):
            # sampled - set(point) = names only the model has; the
            # reversed difference = names only the point has;
            # sorted() fixes the order so the message is reproducible
            raise AssertionError(
                "sampled-parameter set differs from the frozen point (the "
                "likelihood/theory code changed its parameters):\n"
                f"  new since freeze: {sorted(sampled - set(point))}\n"
                f"  gone since freeze: {sorted(set(point) - sampled)}",
            )
        if tatt:
            # only SAMPLED TATT parameters appear in the point; the
            # fixed ones were already replaced inside the
            # configuration by load_frozen_info (which also catches
            # unknown names)
            for name, value in self.tatt_point.items():
                if name in point:
                    point[name] = value
        return point

    def _single_model_chi2_impl(
        self,
        example,  # a key of the project's EXAMPLES table
        tatt,  # True evaluates the TATT variant
        high_accuracy=False,  # True evaluates with the pushed numerical settings
        knob=None,  # None, or the label of one ACCURACY_KNOBS entry
        baryon=None,  # baryonic-feedback choice for this evaluation
        fastpt=False,  # perturbation-theory implementation selected for this run
        reference_path=None,  # private ordinary-vector file for accuracy checks
    ):
        """Evaluate single_model_chi2's quantity in-process (worker side).

        Runs inside the worker subprocess only: building a model
        here, next to a model of different dimensions, would abort
        the process (see _run_isolated). It chains the pipeline:
        load_frozen_info, make_model, build_point, evaluate_chi2.

        Arguments:
          example        = a key of the project's EXAMPLES table.
          tatt           = True evaluates the TATT variant, False the NLA one.
          high_accuracy  = True evaluates with the pushed numerical settings (see
                           load_frozen_info).
          knob           = None, or the label of one ACCURACY_KNOBS entry; that knob's
                           overrides are applied alone (the one-at-a-time scan of
                           test_accuracy.py).
          baryon         = None, or a BARYON_METHODS label: the bfmt theory block computes
                           the baryonic suppression of the nonlinear power spectrum
                           (test_accuracy_baryons.py).
          reference_path = accuracy checks save the ordinary prediction here, or compare a
                           refinement with it at the same physical point.

        Returns:
          the prediction distance when reference_path is supplied. Otherwise,
          the chi2 as a float, or None when, with a baryon method
          enabled, the evaluation returned a non-finite chi2. The
          usual cause is the method rejecting the frozen fiducial (a
          training-range violation, identified by the bfmt block's
          own log line); the None alone does not name the cause.

        Raises:
          ValueError when knob names no ACCURACY_KNOBS entry;
          AssertionError when the sampled-parameter set differs from
          the frozen point (build_point) or, without baryon, when the
          chi2 is not finite (evaluate_chi2).
        """
        # `"TATT" if tatt else "NLA"` picks the first name when tatt
        # is True, the second otherwise
        ia_label = "TATT" if tatt else "NLA"
        if fastpt:
            ia_label += "+FASTPT"
        if high_accuracy:
            ia_label += ", high accuracy"
        overrides = None
        if knob is not None:
            # knob = a label from ACCURACY_KNOBS; the comprehension
            # keeps only the entries whose first field k[0] equals
            # it, so matches is a list with one member (or none:
            # unknown label)
            matches = [k for k in self.accuracy_knobs if k[0] == knob]
            if 1 != len(matches):
                raise ValueError(f"unknown accuracy knob {knob!r}")
            overrides = (matches[0][1], matches[0][2])
            ia_label += f", knob: {knob}"
        if baryon is not None:
            ia_label += f", baryons: {baryon}"
        print(f"  building model ({example}, {ia_label}) ...", flush=True)
        # load_frozen_info returns the frozen configuration
        # dictionary with the run-time adjustments applied;
        # make_model turns it into an evaluable cobaya Model (loads
        # CAMB and the cosmolike interface)
        info = self.load_frozen_info(
            example,
            tatt,
            high_accuracy=high_accuracy,
            overrides=overrides,
            baryon=baryon,
            fastpt=fastpt,
        )
        model = make_model(info)
        # build_point returns the frozen evaluation point after
        # checking that the point and the model name the same
        # sampled parameters: if the likelihood or theory code gained
        # or lost a sampled parameter since the freeze, the mismatch
        # is reported by name instead of failing deep inside cobaya
        point = self.build_point(
            model,
            example,
            tatt,
        )
        if baryon is not None:
            # dict(point) copies before the in-place update below
            point = dict(point)
            point.update(BARYON_POINT_OVERRIDES.get(baryon, {}))
        print("  evaluating the fiducial point ...", flush=True)
        if baryon is not None:
            # With the feedback on, a non-finite chi2 is expected
            # when the method rejects the frozen fiducial (a
            # training-range violation; the bfmt block logs a warning
            # naming the offending parameter). The non-finite value
            # alone does not identify the cause - that log line does.
            # The docstring makes this case a None return the caller
            # can report, so hand back None instead of letting the
            # assertion kill the worker.
            try:
                return evaluate_chi2(model, point)
            except AssertionError:
                return None
        chi2 = evaluate_chi2(model, point)
        if reference_path is None:
            return chi2

        import importlib
        import numpy as np

        # Recover the scored vector at full precision. The model's text export
        # rounds each entry. Include fixed and derived input parameters when
        # asking the likelihood for the prediction again at the evaluated point.
        like = model.likelihood[self.examples[example]["likelihood"]]
        if hasattr(like, "last_datavector"):
            vector = np.array(like.last_datavector, copy=True)
        else:
            sampled = model.parameterization.check_sampled(point)
            inputs = model.parameterization.to_input(sampled_params_values=sampled)
            vector = np.asarray(like.get_datavector(**inputs))
        np.testing.assert_allclose(
            -2.0 * like.compute_logp(datavector=vector),
            chi2,
            rtol=1.e-12,
            atol=1.e-8,
        )
        ci = importlib.import_module(self.interface_module)
        if getattr(like, "has_clusters", False):
            precision = np.asarray(ci.get_inv_cov_masked_cluster())
        else:
            precision = np.asarray(ci.get_inv_cov_masked())
        return _fiducial_prediction_distance(
            vector=vector,
            precision=precision,
            reference_path=reference_path,
            ordinary=not high_accuracy and knob is None,
        )

    def _ten_in_a_row_impl(
        self,
        example,  # a key of the project's EXAMPLES table
        tatt,  # True runs the TATT variant
        ee2=False,  # True sources the nonlinear P(k) from EuclidEmulator2
    ):
        """Run ten_in_a_row_chi2's race check in-process (worker side).

        Race check: the fiducial evaluated fresh and as 10th of a
        row. On ONE model instance, in order: the fiducial point (the
        fresh value), then the nine RACE_PERTURBATIONS cosmologies,
        then the fiducial again as the 10th point of the row. State
        leaked between evaluations, or an OpenMP race under
        REQUIRED_OMP_THREADS threads, shifts the second fiducial
        value away from the first; correct code reproduces it to
        float noise. Agreement is evidence for this sequence,
        observable and thread count - it does not prove the absence
        of every possible race or state leak. Each evaluation prints
        its chi2, so a stuck or slow run is visible line by line.

        Arguments:
          example = a key of the project's EXAMPLES table.
          tatt    = True runs the TATT variant, False the NLA one.
          ee2     = True sources the nonlinear P(k) from EuclidEmulator2 (non_linear_emul:
                    1) instead of the frozen setting; EE2's compute is OpenMP-threaded, so
                    this variant exercises its threading inside the race sequence.

        Returns:
          (fresh, tenth): chi2 of the first fiducial evaluation and
          chi2 of the fiducial as the 10th point of the row, both
          floats.

        Raises:
          AssertionError when the sampled-parameter set differs from
          the frozen point (build_point) or a chi2 is not finite
          (evaluate_chi2), or when the restored full vector differs.
          Equal chi-squared values alone do not establish vector equality.
        """
        import numpy as np

        # `"TATT" if tatt else "NLA"` picks the first name when tatt
        # is True, the second otherwise
        ia_label = "TATT" if tatt else "NLA"
        if ee2:
            ia_label += "+EE2"
        print(f"  building model ({example}, {ia_label}) ...", flush=True)
        # one model instance for the whole sequence: sharing the
        # instance is the point, since leaked state lives inside it
        info = self.load_frozen_info(example, tatt)
        if ee2:
            info["likelihood"][self.examples[example]["likelihood"]][
                "non_linear_emul"] = 1
        model = make_model(info)
        likelihood = model.likelihood[self.examples[example]["likelihood"]]
        original_score = likelihood.compute_logp
        score_was_local = "compute_logp" in vars(likelihood)
        vectors = []

        def record_score(
            datavector,  # prediction vector supplied to the scoring method
            *args,  # positional arguments passed to the numerical operation
            **kwargs,  # keyword arguments passed to the numerical operation
        ):
            """Record the scored data vector, then score it unchanged."""
            # Copy the exact argument being scored, including Python-side
            # contributions such as baryon PCs. A second native getter could
            # omit those contributions or rebuild the state under test.
            # This hook belongs only to this isolated test worker; it always
            # delegates to the real likelihood and is restored below.
            vectors.append(np.array(
                datavector,
                dtype=float,
                copy=True,
            ))
            return original_score(
                datavector,
                *args,
                **kwargs,
            )

        likelihood.compute_logp = record_score
        try:
            point = self.build_point(
                model,
                example,
                tatt,
            )
            # the fresh value: the fiducial evaluated before anything
            # else touched this model instance
            fresh = evaluate_chi2(model, point)
            # :.8f prints the value with a fixed eight decimals (:.4f
            # below: four); :2d pads the row counter to a width of two
            print(f"  fresh model, fiducial point:  chi2 = {fresh:.8f}",
                  flush=True)
            # enumerate yields (counter, entry) pairs; start=1 makes the
            # printed row numbers begin at 1 instead of 0
            for i, perturbation in enumerate(RACE_PERTURBATIONS, start=1):
                # an emulator configuration can sample fewer parameters
                # than the exact ones (mnu is fixed inside the emulator
                # training), so a perturbation key the model does not
                # sample is dropped rather than kept in a separate
                # perturbation table per configuration. The comprehension
                # builds a new dictionary from the (name, value) pairs
                # whose name the point carries.
                applied = {
                    k: v
                    for k, v in perturbation.items()
                    if k in point
                }
                # {**point, **applied} is a NEW dictionary: point's
                # entries with the applied ones written over them; point
                # itself stays untouched for the final fiducial
                # evaluation
                chi2 = evaluate_chi2(model, {**point, **applied})
                # one "name=value" text per changed parameter, glued with
                # ", " into the progress line
                changed = ", ".join(f"{k}={v}" for k, v in applied.items())
                print(f"  row {i:2d}/10 ({changed}):  chi2 = {chi2:.4f}",
                      flush=True)
            tenth = evaluate_chi2(model, point)
            print(f"  row 10/10 (fiducial again):  chi2 = {tenth:.8f}",
                  flush=True)
            if len(vectors) != len(RACE_PERTURBATIONS) + 2:
                raise AssertionError(
                    "The race sequence did not capture every scored vector.",
                )
            # The score is a scalar: different residual vectors can lie on
            # the same chi-squared surface. Check every restored entry too.
            np.testing.assert_allclose(
                vectors[-1],
                vectors[0],
                rtol=1.e-11,
                atol=1.e-30,
                equal_nan=False,
                err_msg="Returning to the fiducial changed the scored data vector.",
            )
            print("  first/final scored vectors agree (rtol=1e-11)", flush=True)
            return fresh, tenth
        finally:
            if score_was_local:
                likelihood.compute_logp = original_score
            else:
                del likelihood.compute_logp
            model.close()

    # ---- baryonic feedback --------------------------------------------------
    def _baryon_accuracy_delta_impl(
        self,
        baryon,  # a BARYON_METHODS label
        knob=None,  # None for the all-knobs high-accuracy comparison
    ):
        """Compute one feedback method's delta chi2 against its own vector.

        The zero-based mechanism at the frozen fiducial: a
        DEFAULT-settings model with this method's feedback on writes
        its theory vector during evaluation (print_datavector); that
        vector becomes the data of a temporary dataset descriptor, so
        the default chi2 against it is zero by construction; a second
        model (high accuracy, or one accuracy knob alone) evaluates
        at that same point against that descriptor, and its chi2 is exactly

            delta chi2 = chi2(pushed settings) - chi2(default)

        a pure numerics response at the minimum. Nothing is written
        into frozen/ (the manifest pins every byte there); the
        vector, the descriptor, and the symlinked data folder live
        and die inside a temporary directory. The evaluation point is
        the frozen fiducial plus the method's cosmology override
        (BARYON_POINT_OVERRIDES), applied to BOTH evaluations. Both
        models share example1's data-vector dimensions, so building
        them one after another inside one worker process is safe.

        Arguments:
          baryon = a BARYON_METHODS label.
          knob   = None for the all-knobs high-accuracy comparison, or an ACCURACY_KNOBS
                   label evaluated alone.

        Returns:
          the delta chi2 as a float.

        Raises:
          ValueError when knob names no ACCURACY_KNOBS entry;
          RuntimeError when the evaluation printed no vector, the
          vector's length disagrees with the original data, or the
          descriptor's data_file line is not unique.
        """
        cfg = self.examples["example1"]
        frozen_data_dir = os.path.join(self.frozen_dir, "data")
        info = self.load_frozen_info(
            "example1",
            tatt=False,
            baryon=baryon,
        )
        likelihood_block = info["likelihood"][cfg["likelihood"]]
        workdir = tempfile.mkdtemp(prefix="cocoa_baryon_model_")
        try:
            slug = baryon.replace(" ", "_")
            vector_name = f"baryon_{slug}.modelvector"
            descriptor_name = f"baryon_{slug}.dataset"
            # the likelihood joins path + filename for EVERY file a
            # descriptor names, so the temporary directory must look
            # like a complete data folder: symlink each frozen data
            # file in, except the two files written below. frozen/
            # holds a vector and a descriptor of these names (the
            # drift tests' own), and a write to a symlink goes through
            # to its target: it would overwrite the frozen copies
            for name in sorted(os.listdir(frozen_data_dir)):
                if name in (vector_name, descriptor_name):
                    continue
                os.symlink(
                    os.path.join(frozen_data_dir, name),
                    os.path.join(workdir, name),
                )
            vector_path = os.path.join(workdir, vector_name)
            # the default model's evaluation writes the theory
            # vector; its chi2 (against the frozen no-feedback data)
            # plays no role
            likelihood_block["print_datavector"] = True
            likelihood_block["print_datavector_file"] = vector_path
            print(f"  building the default model ({baryon}) ...",
                  flush=True)
            model = make_model(info)
            point = dict(self.build_point(
                model,
                "example1",
                tatt=False,
            ))
            point.update(BARYON_POINT_OVERRIDES.get(baryon, {}))
            print("  evaluating (writes the synthetic vector) ...",
                  flush=True)
            evaluate_chi2(model, point)
            if not os.path.isfile(vector_path):
                raise RuntimeError(
                    f"print_datavector wrote no file at {vector_path}")
            # full-length check: the covariance and the masks select
            # entries by position, so a short vector would misalign
            # them. sum(1 for _ in f) counts lines: the generator
            # yields 1 per line of the file and sum adds them up
            with open(vector_path) as f:
                generated_lines = sum(1 for _ in f)
            with open(os.path.join(frozen_data_dir,
                                   likelihood_block["data_file"])) as f:
                descriptor = f.read()
            original_vector = None
            for line in descriptor.splitlines():
                if line.strip().startswith("data_file"):
                    # split("=", 1) cuts at the first "=" only; [1] is
                    # the text after it, the vector's file name
                    original_vector = line.split("=", 1)[1].strip()
            with open(os.path.join(frozen_data_dir,
                                   original_vector)) as f:
                original_lines = sum(1 for _ in f)
            if generated_lines != original_lines:
                raise RuntimeError(
                    f"generated vector has {generated_lines} lines; "
                    f"the original {original_vector} has "
                    f"{original_lines}",
                )
            # the temporary descriptor: the frozen text with only the
            # data_file line renamed, so the same covariance, n(z),
            # and masks are read but the synthetic vector is the data
            replaced = 0
            out_lines = []
            for line in descriptor.splitlines(keepends=True):
                if line.strip().startswith("data_file"):
                    out_lines.append(f"data_file = {vector_name}\n")
                    replaced += 1
                else:
                    out_lines.append(line)
            if 1 != replaced:
                raise RuntimeError(
                    "expected exactly one data_file line, found "
                    f"{replaced}",
                )
            with open(os.path.join(workdir, descriptor_name), "w") as f:
                f.write("".join(out_lines))
            # the pushed-settings model, at the same point, against
            # the synthetic vector: its chi2 is the delta by
            # construction
            overrides = None
            high_accuracy = knob is None
            if knob is not None:
                matches = [
                    k
                    for k in self.accuracy_knobs
                    if k[0] == knob
                ]
                if 1 != len(matches):
                    raise ValueError(f"unknown accuracy knob {knob!r}")
                overrides = (matches[0][1], matches[0][2])
            info_high = self.load_frozen_info(
                "example1",
                tatt=False,
                baryon=baryon,
                high_accuracy=high_accuracy,
                overrides=overrides,
            )
            block_high = info_high["likelihood"][cfg["likelihood"]]
            block_high["path"] = workdir
            block_high["data_file"] = descriptor_name
            label = knob if knob is not None else "high accuracy"
            print(f"  building the pushed model ({label}) ...",
                  flush=True)
            model_high = make_model(info_high)
            print("  evaluating against the synthetic vector ...",
                  flush=True)
            return float(evaluate_chi2(model_high, point))
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _baryon_drift_chi2_impl(self, baryon):
        """Compute one feedback method's drift chi2 against its FROZEN vector.

        The frozen vector was written at freeze time by
        generate_frozen_reference.py --baryons: the default-settings
        theory prediction with this method's feedback on, at the
        frozen fiducial plus the method's cosmology override. At
        freeze time the chi2 against it was zero by construction, so
        any chi2 above the tolerance today means cosmolike or the
        bfmt theory block changed its prediction since the freeze:
        the same pinning idea as the reference tests, applied to the
        feedback pipeline.

        Arguments:
          baryon = a BARYON_METHODS label.

        Returns:
          the chi2 as a float.

        Raises:
          AssertionError when the sampled-parameter set differs from
          the frozen point (build_point) or the chi2 is not finite
          (evaluate_chi2).
        """
        cfg = self.examples["example1"]
        info = self.load_frozen_info(
            "example1",
            tatt=False,
            baryon=baryon,
        )
        likelihood_block = info["likelihood"][cfg["likelihood"]]
        # the method's own frozen dataset: same covariance, n(z), and
        # masks, but the freeze-time feedback prediction as the data
        likelihood_block["data_file"] = _baryon_dataset(baryon)
        print(f"  building model ({baryon}, frozen vector) ...",
              flush=True)
        model = make_model(info)
        point = dict(self.build_point(
            model,
            "example1",
            tatt=False,
        ))
        point.update(BARYON_POINT_OVERRIDES.get(baryon, {}))
        print("  evaluating the fiducial point ...", flush=True)
        return float(evaluate_chi2(model, point))

    # ---- worker-subprocess isolation ----------------------------------------
    # ---- the N-random-models check -------------------------------------------
    def draw_uniform_point(
        self,
        info,  # the cobaya input dictionary of the frozen configuration
        example,  # a key of the EXAMPLES table
        rng,  # a numpy random Generator
        box_overrides=None,  # optional sampling bounds keyed by parameter
    ):
        """Draw one random sampled-parameter point across the priors.

        Every freely varied parameter with a uniform box prior (a
        `prior` block with `min` and `max`) is drawn uniformly across
        its box, which is a draw from the prior. Two kinds of sampled
        parameters are not drawn and keep their frozen point value
        instead: those whose prior is a Gaussian rather than a box
        (`dist: norm`, no min/max; typically the photo-z shifts and
        the shear calibrations), and any parameter without a prior
        block at all. Keeping their frozen values leaves the draw well
        inside those Gaussian priors while the box-prior parameters
        explore the full volume.

        A box override narrows the box of one parameter for the draw
        (a project whose examples tightened a prior after the freeze
        passes the new box instead of refreezing). The draw still
        consumes one random number per parameter in the same order, so
        an override changes only that parameter's values: every other
        parameter of a seeded point is the same with and without it.

        Arguments:
          info          = the cobaya input dictionary of the frozen configuration (a
                          load_frozen_info result); its params block holds every parameter's
                          prior.
          example       = a key of the EXAMPLES table; names the frozen point that fills the
                          parameters no box prior covers.
          rng           = a numpy random Generator; the caller seeds it, which is what makes
                          the draw reproducible.
          box_overrides = None, or {parameter name: (min, max)}: the box to draw that
                          parameter from instead of its frozen one (nmodels_points validates
                          it).

        Returns:
          {parameter name: value} with the same names as the frozen
          point, every box-prior parameter replaced by a uniform draw.
        """
        # load_frozen_point returns a copy of the frozen evaluation
        # point; its keys are exactly the sampled parameters
        point = self.load_frozen_point(example)
        drawn = {}
        # sorted() fixes the order the rng is consumed in: dict order
        # would also be stable here (the generator writes the point
        # sorted), but reproducibility must not hang on that detail
        for name in sorted(point):
            spec = info["params"][name]
            prior = spec.get("prior")
            # `"min" in prior` asks whether the dictionary carries
            # that key; a prior dict holding min and max is a uniform
            # box
            if isinstance(prior, dict) and "min" in prior and "max" in prior:
                # a uniform box prior: the draw is a prior sample
                low = prior["min"]
                high = prior["max"]
                if box_overrides is not None and name in box_overrides:
                    low, high = box_overrides[name]
                drawn[name] = float(rng.uniform(low, high))
            else:
                # Gaussian prior or no prior: keep the frozen value
                drawn[name] = point[name]
        return drawn

    def nmodels_points(
        self,
        example,  # a key of the project's EXAMPLES table
        box_overrides=None,  # optional sampling bounds keyed by parameter
        hold=None,  # None, or a tuple of parameter names
        amplitude_cut=None,  # None, or the largest clustering-amplitude ratio
        n_models=NMODELS_COUNT,  # the number of points (NMODELS_COUNT)
        seed=RANDOM_MODEL_SEED,  # the seed base (RANDOM_MODEL_SEED)
    ):
        """Return the fixed points of the N-random-models check.

        The points are a designed stress sample, not a draw from the
        whole joint prior. Model m draws every box-prior parameter
        uniformly with numpy.random.default_rng(seed + m)
        (draw_uniform_point) while the Gaussian-prior parameters keep
        their frozen values; box_overrides can narrow a box,
        amplitude_cut can reject and redraw, and with a hold list
        every odd model resets the listed parameters to the frozen
        point, so half of the models measure what the other
        parameters alone do to the accuracy. Statistics over the
        points (the maximum, the fraction above a limit) describe
        these evaluated points, not probabilities under the
        scientific prior.

        The points never change: the project's stored high-accuracy
        vectors (frozen/nmodels_<example>.npz) were evaluated at exactly
        these points, and the check redraws them and compares, so a
        changed prior or draw setting is caught instead of comparing
        vectors of different points.

        Arguments:
          example       = a key of the project's EXAMPLES table.
          box_overrides = None, or {parameter name: (min, max)}: a narrower box for a
                          box-prior parameter (see draw_uniform_point); each must lie inside
                          the frozen box.
          hold          = None, or a tuple of parameter names (an entry ending in "_" is a
                          name prefix; held_parameter) that every odd model (m = 1, 3, ...)
                          resets to the frozen point after the draw.
          amplitude_cut = None, or the largest clustering-amplitude ratio
                          (largest_amplitude_ratio) a draw may have: a draw above it is
                          replaced by the next draw of the same generator, so the points
                          stay a uniform, reproducible sample of the box inside the cut. It
                          must exceed 1, the ratio of the fiducial.
          n_models      = the number of points (NMODELS_COUNT).
          seed          = the seed base (RANDOM_MODEL_SEED).

        Returns:
          (points, held): the list of n_models point dictionaries
          {sampled parameter name: value}, and the list of n_models
          booleans, True for a model that holds the hold list.

        Raises:
          ValueError when a box override lies outside its frozen box,
          or a hold entry or the amplitude cut does not fit the frozen
          configuration (an override for a parameter the example does
          not sample with a min/max prior is skipped);
          RuntimeError when no draw falls inside the amplitude cut in
          NMODELS_MAX_DRAWS draws.
        """
        import numpy as np

        info = self.load_frozen_info(example, tatt=False)
        frozen_point = self.load_frozen_point(example)
        if box_overrides is not None:
            # One override table serves every example of a project, so an
            # example that fixes or omits a parameter (lssty1xdesi's
            # example4 fixes the LRG1/LRG2 tilts) skips its override. The
            # cost: a misspelled name is skipped too, so keep override
            # names copied from the yaml.
            box_overrides = {
                name: box
                for name, box in box_overrides.items()
                if isinstance(info["params"].get(name), dict)
                             and isinstance(info["params"][name].get("prior"), dict)
                             and "min" in info["params"][name]["prior"]
                             and "max" in info["params"][name]["prior"]
            }
            for name in box_overrides:
                low, high = box_overrides[name]
                prior = info["params"][name]["prior"]
                if not (prior["min"] <= low < high <= prior["max"]):
                    raise ValueError(
                        f"box override for {name!r} is ({low}, {high}); "
                        "it must satisfy min < max inside the frozen box "
                        f"({prior['min']}, {prior['max']})",
                    )
        if hold is not None:
            for entry in hold:
                covered = False
                for name in frozen_point:
                    if held_parameter(name, (entry,)):
                        covered = True
                if not covered:
                    raise ValueError(
                        f"hold entry {entry!r} covers no sampled "
                        f"parameter of {example} "
                        f"({sorted(frozen_point)}): use an exact name, "
                        "or a prefix ending in '_'",
                    )
        if amplitude_cut is not None:
            if not 1.0 < amplitude_cut:
                raise ValueError(
                    f"amplitude_cut = {amplitude_cut}: the cut must exceed "
                    "1, the amplitude ratio of the fiducial",
                )
            if largest_amplitude_ratio(frozen_point, frozen_point) is None:
                raise ValueError(
                    f"amplitude_cut needs {AMPLITUDE_NAME} and linear "
                    f"biases (*{LINEAR_BIAS_TAG}*) among the sampled "
                    f"parameters of {example} ({sorted(frozen_point)})",
                )
        # the frozen configuration's external prior block (emulator
        # support caps, amplitude cuts written as lambdas): a draw where
        # it is -inf has no likelihood value, so it is redrawn too
        from cobaya.parameterization import Parameterization
        from cobaya.prior import Prior
        prior = Prior(
            parameterization=Parameterization(info_params=info["params"]),
            info_prior=info.get("prior"),
        )

        def rejected(point):
            """Say whether a drawn point must be redrawn.

            A point is rejected when its largest amplitude ratio against
            the frozen point exceeds the cut, or when any external prior
            (emulator support caps, amplitude cuts) gives it -inf.
            """
            if (amplitude_cut is not None and
                    largest_amplitude_ratio(point, frozen_point) > amplitude_cut):
                return True
            row = np.array([point[name] for name in prior.params], dtype=float)
            return not np.isfinite(prior.logps(x=row)).all()

        points = []
        held = []
        for m in range(n_models):
            rng = np.random.default_rng(seed + m)
            point = self.draw_uniform_point(
                info,
                example,
                rng,
                box_overrides=box_overrides,
            )
            # redraw from the same generator until the point is inside
            # the amplitude cut and the external priors: a uniform
            # sample of the restricted box
            draws = 1
            while rejected(point):
                if draws >= NMODELS_MAX_DRAWS:
                    raise RuntimeError(
                        f"model {m}: no draw inside amplitude_cut = "
                        f"{amplitude_cut} and the external priors in "
                        f"{draws} draws; they exclude almost the whole box",
                    )
                point = self.draw_uniform_point(
                    info,
                    example,
                    rng,
                    box_overrides=box_overrides,
                )
                draws += 1
            is_held = hold is not None and 1 == m % 2
            if is_held:
                for name in point:
                    if held_parameter(name, hold):
                        point[name] = frozen_point[name]
            points.append(point)
            held.append(is_held)
        return points, held

    def nmodels_config_hash(self, example):
        """Return the fingerprint of the example's high-accuracy setup.

        The stored N-random-models vectors hold the theory at the
        pushed accuracy settings on top of the frozen configuration.
        The fingerprint is the SHA-256 of that configuration's
        resolved likelihood and theory dictionaries, with every
        "path" entry left out (they are absolute paths that differ
        between machines). A change of those recorded settings - the
        frozen configuration, the high-accuracy overrides, or the
        likelihood defaults the freeze expanded - changes the
        fingerprint, and the check then asks for the stored vectors
        to be regenerated.

        The fingerprint identifies only those recorded settings. It
        does not hash the params block, the source code, the
        compiled libraries, or the CONTENT of input files: a data
        file changed under the same filename leaves it unchanged.
        Matching it therefore does not prove that a retained vector
        was produced by the current calculation; regenerating after
        such a change is a separate maintainer decision (see the
        preservation note in shared_test_units.freeze's freeze_main).

        Arguments:
          example = a key of the project's EXAMPLES table.

        Returns:
          the hexadecimal SHA-256 string.
        """
        import hashlib
        import json

        def without_paths(value):
            """Copy nested dictionaries and lists, dropping every "path" key.

            Absolute paths differ between installations; dropping them
            keeps the fingerprint identical for the same physics.
            """
            if isinstance(value, dict):
                kept = {}
                for key in value:
                    if "path" != key:
                        kept[key] = without_paths(value[key])
                return kept
            if isinstance(value, list):
                items = []
                for item in value:
                    items.append(without_paths(item))
                return items
            return value

        info = self.load_frozen_info(
            example,
            tatt=False,
            high_accuracy=True,
        )
        blocks = {
            "likelihood": without_paths(info.get("likelihood")),
            "theory": without_paths(info.get("theory")),
        }
        # sort_keys makes the text independent of dictionary order;
        # default=str prints any non-JSON value (a numpy number) the
        # same way every time
        text = json.dumps(
            blocks,
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(text.encode()).hexdigest()

    # ---- the EE2 modification test --------------------------------------------
    def _ee2_comparison_block(
        self,
        example,  # a key of the EXAMPLES table (the cosmic-shear NLA entry)
        label,  # the file-name tag of this block's printed vectors
        vectors_dir,  # the directory the per-cosmology vectors are printed into
        reference_label,  # None to only print vectors
        original_site=None,  # None for the installed build
        save_boost_inputs=False,  # keep the evaluated vectors and EE2 inputs for timing
    ):
        """Run the ten-cosmology sweep on one EE2 build (the pin's worker).

        The same construction as the Halofit-vs-EE2 blocks: the frozen
        NLA configuration with non_linear_emul: 1, evaluated at every
        NONLINEAR_COMPARISON_POINTS entry with the printed data vector
        per cosmology; a block given a reference_label reports the
        per-cosmology delta^T C^-1 delta against the reference block's
        vectors (the reference is the installed, modified EE2, so its
        own chi2 against itself is zero by construction). The worker
        asserts which euclidemu2 binary it imported, so a path mistake
        cannot silently compare a build against itself. Unlike the
        other workers, the child program here is written out in full
        (it does not call a block function of the shim).

        Arguments:
          example           = a key of the EXAMPLES table (the cosmic-shear NLA entry).
          label             = the file-name tag of this block's printed vectors ("cocoa",
                              "original").
          vectors_dir       = the directory the per-cosmology vectors are printed into,
                              shared by the two blocks.
          save_boost_inputs = record the full-precision vector, survey metric and actual EE2
                              arguments for a separate boost-only timing.
          reference_label   = None to only print vectors, or the label of the block to
                              measure against.
          original_site     = None for the installed build, or the site-packages path of the
                              original build (the worker then expects euclidemu2 to resolve
                              there; the caller prepends it to the child's PYTHONPATH and
                              the shim is applied).

        Returns:
          {"dchi2_vs_reference": per-cosmology list or None}.
        """
        import sys

        workdir = tempfile.mkdtemp(prefix="cocoa_ee2_check_")
        out_path = os.path.join(workdir, "result.json")
        # expect = a path fragment the child's euclidemu2 file must
        # contain: the original build's site-packages, or .local
        # (where Cocoa installs the modified EE2); shim = the
        # EE2_ORIGINAL_SHIM text, pasted into the child program for
        # the original build only
        expect = original_site if original_site else ".local"
        shim = EE2_ORIGINAL_SHIM if original_site else ""
        capture = ""
        if save_boost_inputs:
            capture = (
                "    from shared_test_units.emulator_inputs_and_ee2 import capture_point\n"
                f"    capture_point(model, u, {example!r}, {label!r}, {vectors_dir!r}, i)\n"
            )
        child_code = (
            "import os\n"
            f"os.environ['OMP_NUM_THREADS'] = {REQUIRED_OMP_THREADS!r}\n"
            "import json\n"
            "import sys\n"
            f"sys.path.insert(0, {self.tests_dir!r})\n"
            "import cocoa_test_utils as u\n"
            "import euclidemu2\n"
            f"assert {expect!r} in euclidemu2.__file__, euclidemu2.__file__\n"
            "print('  euclidemu2 =', euclidemu2.__file__, flush=True)\n"
            f"{shim}\n"
            "import numpy as np\n"
            "u.require_cocoa_environment()\n"
            f"info = u.load_frozen_info({example!r}, tatt=False)\n"
            f"lb = info['likelihood'][u.EXAMPLES[{example!r}]['likelihood']]\n"
            "lb['non_linear_emul'] = 1\n"
            f"cur = os.path.join({vectors_dir!r}, {label!r}"
            " + '_cur.modelvector')\n"
            "lb['print_datavector'] = True\n"
            "lb['print_datavector_file'] = cur\n"
            "model = u.make_model(info)\n"
            f"base = u.build_point(model, {example!r}, tatt=False)\n"
            "for i, cosmo in enumerate(u.NONLINEAR_COMPARISON_POINTS, 1):\n"
            # _evaluate_cached: only the printed data vector matters
            # here, and the ten points share everything but the
            # cosmology, so cobaya may reuse unchanged components
            "    u._evaluate_cached(model, dict(base, **cosmo))\n"
            f"{capture}"
            "    assert os.path.isfile(cur), 'no vector printed'\n"
            f"    os.replace(cur, os.path.join({vectors_dir!r},\n"
            f"        {label!r} + '_pt%02d.modelvector' % i))\n"
            f"    print('  ' + {label!r} + ' cosmology %2d/10' % i,\n"
            "          flush=True)\n"
            "result = {}\n"
            f"ref = {reference_label!r}\n"
            "if ref is not None:\n"
            f"    import {self.interface_module} as ci\n"
            "    icov = np.array(ci.get_inv_cov_masked())\n"
            "    dchi2s = []\n"
            "    for i in range(1, 11):\n"
            f"        own = u._load_datavector(os.path.join({vectors_dir!r},\n"
            f"            {label!r} + '_pt%02d.modelvector' % i))\n"
            f"        rv = u._load_datavector(os.path.join({vectors_dir!r},\n"
            "            ref + '_pt%02d.modelvector' % i))\n"
            "        assert own.shape == rv.shape == (icov.shape[0],)\n"
            "        d = own - rv\n"
            "        dchi2s.append(float(d @ icov @ d))\n"
            "    result['dchi2_vs_reference'] = dchi2s\n"
            f"with open({out_path!r}, 'w') as f:\n"
            "    json.dump(result, f)\n"
        )
        # the child's environment is a copy of this one; for the
        # original build its site-packages goes first on PYTHONPATH,
        # so the child's `import euclidemu2` finds the original before
        # the installed one
        env = dict(os.environ)
        if original_site:
            env["PYTHONPATH"] = (original_site + os.pathsep
                                 + env.get("PYTHONPATH", ""))
        try:
            run_worker(
                [
                    sys.executable,
                    "-c",
                    child_code,
                ],
                check=True,
                env=env,
            )
            with open(out_path) as f:
                return json.load(f)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def ee2_original_vs_cocoa_dchi2s(self, example):
        """Return the per-cosmology differences of the two EE2 builds.

        Builds the pre-modification EE2 into a temporary prefix
        (build_original_ee2), then runs the two blocks: the installed,
        modified EE2 prints the reference vectors, and the original
        (through the compatibility shim) is measured against them at
        the ten shared cosmologies. Everything temporary dies with
        this call; the installed environment is never touched
        (--ignore-installed protects .local).

        Arguments:
          example = a key of the EXAMPLES table (the cosmic-shear NLA entry).

        Returns:
          the per-cosmology delta^T C^-1 delta list, index-aligned
          with NONLINEAR_COMPARISON_POINTS.

        Raises:
          RuntimeError from build_original_ee2 when the original
          commit is unavailable locally (the test turns this into a
          skip).
        """
        prefix_dir = tempfile.mkdtemp(prefix="cocoa_ee2_original_")
        vectors_dir = tempfile.mkdtemp(prefix="cocoa_ee2_vectors_")
        try:
            print(
                "  building the pre-modification EE2 "
                f"({EE2_ORIGINAL_COMMIT[:7]}) ...",
                flush=True,
            )
            original_site = build_original_ee2(prefix_dir)

            # The modified and original builds share a directory of vectors so the
            # second worker can score the same cosmologies against the first.
            self._ee2_comparison_block(
                example,
                "cocoa",
                vectors_dir,
                None,
            )
            original = self._ee2_comparison_block(
                example,
                "original",
                vectors_dir,
                "cocoa",
                original_site=original_site,
            )
        finally:
            shutil.rmtree(vectors_dir, ignore_errors=True)
            shutil.rmtree(prefix_dir, ignore_errors=True)
        return original["dchi2_vs_reference"]

    def _worker(
        self,
        function,  # worker action, including "single" or "prediction"
        example,  # a key of the project's EXAMPLES table
        tatt,  # "1" for the TATT variant, "0" for NLA
        high_accuracy,  # "1" for the pushed numerical settings, "0" not
        knob,  # an ACCURACY_KNOBS label evaluated alone
        baryon,  # baryonic-feedback choice for this evaluation
        result_path,  # file the result is written into as json
        reference_path="",  # private ordinary-vector file for accuracy comparisons
    ):
        """Worker-side entry: run one evaluation and save the numbers.

        Arguments:
          function       = "single" or "single_fastpt" (one chi2; the second computes the
                           TATT terms with python FAST-PT); "race" or "race_ee2" (fresh,
                           tenth; "race_ee2" takes the nonlinear P(k) from EuclidEmulator2);
                           "bdelta" or "bdrift" (the baryon checks).
          example        = a key of the project's EXAMPLES table.
          tatt           = "1" for the TATT variant, "0" for NLA.
          high_accuracy  = "1" for the pushed numerical settings, "0" not.
          knob           = an ACCURACY_KNOBS label evaluated alone, or the empty string for
                           none.
          baryon         = a BARYON_METHODS label switching the bfmt theory block on, or the
                           empty string for none.
          reference_path = ordinary-vector file, used only for "prediction".
          result_path    = file the result is written into as json; the parent reads it
                           back. Progress prints go to the inherited stdout, so the terminal
                           streams them.

        Returns:
          nothing; the result lands in result_path.

        Raises:
          whatever the selected implementation raises; the parent
          then sees a nonzero exit code instead of a result file
          (_run_isolated turns that into a RuntimeError).
        """
        require_cocoa_environment()
        # the flags arrive as text (command-line arguments are
        # strings); comparing against "1" turns them back into
        # booleans
        tatt = "1" == tatt
        high_accuracy = "1" == high_accuracy
        if function in ("single", "single_fastpt", "prediction"):
            # `knob or None` turns the empty string (no knob) into
            # None: `or` hands back its second operand when the first
            # is empty. The fastpt flag rides in the function name
            # (the race_ee2 pattern) so the argv stays unchanged.
            value = self._single_model_chi2_impl(
                example,
                tatt,
                high_accuracy=high_accuracy,
                knob=knob or None,
                baryon=baryon or None,
                fastpt=("single_fastpt" == function),
                reference_path=reference_path or None,
            )
        elif "bdelta" == function:
            value = self._baryon_accuracy_delta_impl(baryon,
                                                     knob=knob or None)
        elif "bdrift" == function:
            value = self._baryon_drift_chi2_impl(baryon)
        else:
            # "race" and "race_ee2" both land here; the ee2 flag is
            # carried by the function name so the worker argv stays
            # unchanged
            value = list(
                self._ten_in_a_row_impl(
                    example,
                    tatt,
                    ee2=("race_ee2" == function),
                ),
            )
        # json.dump writes the value into the file as json text; the
        # parent reads it back with json.load. The with block closes
        # the file even when the dump fails
        with open(result_path, "w") as f:
            json.dump(value, f)

    def _sequence_build(
        self,
        ctx,  # the worker context; model, like, point and space are (re)placed
        example,  # a key of the project's EXAMPLES table
        overrides=None,  # optional {likelihood key: value}
        tatt=False,  # True builds the TATT variant and its parameter point
    ):
        """Build one example's model into the worker context.

        Arguments:
          ctx       = the worker context; model, like, point and space are (re)placed.
          example   = a key of the project's EXAMPLES table.
          overrides = optional {likelihood key: value}.
          tatt      = True builds the TATT variant and its parameter point.
        """
        import importlib
        if self.sequence_inputs is None:
            info = self.load_frozen_info(example, tatt=tatt)
        else:
            info, point = self.sequence_inputs(example=example, tatt=tatt)
        lk_name = self.examples[example]["likelihood"]
        for key, value in (overrides or {}).items():
            info["likelihood"][lk_name][key] = value
        model = make_model(info)
        try:
            if self.sequence_inputs is None:
                sampled_point = self.build_point(
                    model,
                    example,
                    tatt=tatt,
                )
            else:
                names = model.parameterization.sampled_params()
                sampled_point = {key: point[key] for key in names}
        except Exception:
            model.close()
            raise
        ctx["model"] = model
        ctx["like"] = model.likelihood[lk_name]
        ctx["point"] = sampled_point
        ctx["ci"] = importlib.import_module(self.interface_module)
        # the native space of the example: a Fourier likelihood carries
        # band centers or an n_cl count
        fourier = (hasattr(ctx["like"], "band_ells")
                   or hasattr(ctx["like"], "ncl"))
        ctx["space"] = "fourier" if fourier else "real"

    def _sequence_worker(
        self,
        spec_path,  # the json file of the spec
        result_path,  # file to which the child process writes its result
    ):
        """Worker-side entry of one setting-sequence leg.

        The spec (json) holds the sequence of setting_sequence_suite
        plus "leg": "inprocess" or "fresh", and for the fresh leg
        "upto", the number of steps it applies.

        The in-process leg builds the base, evaluates it through cobaya
        (cosmology and nuisance parameters set, every table filled),
        runs the optional reach check, then applies one step at a time
        and evaluates after each. The fresh leg applies the operations
        of steps 1..upto at once (of "fresh_steps" when the spec gives
        them: the operations a correct code needs for the same final
        state) and evaluates one time. With "fresh":
        "ops_first" (the default) the operations run before the first
        cobaya evaluation, so no table ever saw an earlier setting. With
        "base_first" (steps that change bin counts, which the
        likelihood's own per-point setters cannot follow) the base is
        evaluated first. A step holding a "rebuild" starts the fresh
        leg from that model.

        Arguments:
          spec_path   = the json file of the spec.
          result_path = the npz file the vectors are written to (v0 = the base, v<k> = after
                        step k; the fresh leg writes v<upto>).
        """
        import numpy as np
        require_cocoa_environment()
        with open(spec_path) as f:
            spec = json.load(f)
        ctx = {"harness": self, "scratch": os.path.dirname(result_path)}
        evaluators = spec["evaluate"]
        if isinstance(evaluators, str):
            evaluators = [evaluators]

        def evaluate():
            """Run every requested evaluator and join the flat arrays."""
            parts = []
            for name in evaluators:
                parts.append(SEQUENCE_EVALUATORS[name](ctx))
            return np.concatenate(parts)

        def apply(ops):
            """Apply the named setting operations to the worker context."""
            for name, kwargs in ops:
                SEQUENCE_OPS[name](ctx, **kwargs)

        def check():
            """Run the spec's optional consistency check, when present."""
            if spec.get("check"):
                name, kwargs = spec["check"]
                SEQUENCE_CHECKS[name](ctx, **kwargs)

        vectors = {}
        tatt = bool(spec.get("tatt", False))
        if "inprocess" == spec["leg"]:
            self._sequence_build(
                ctx,
                spec["base"],
                spec.get("overrides"),
                tatt,
            )
            evaluate_chi2(ctx["model"], ctx["point"])
            check()
            vectors["v0"] = evaluate()
            for k, step in enumerate(spec["steps"]):
                apply(step)
                vectors[f"v{k + 1}"] = evaluate()
        else:
            upto = int(spec["upto"])
            base = spec["base"]
            overrides = spec.get("overrides")
            ops = []
            for step in spec.get("fresh_steps", spec["steps"])[:upto]:
                for name, kwargs in step:
                    if "rebuild" == name:
                        # the fresh leg starts from the rebuilt model
                        base = kwargs["example"]
                        overrides = kwargs.get("overrides")
                        tatt = False
                        ops = []
                    else:
                        ops.append((name, kwargs))
            self._sequence_build(
                ctx,
                base,
                overrides,
                tatt,
            )
            if "ops_first" == spec.get("fresh", "ops_first"):
                apply(ops)
                evaluate_chi2(ctx["model"], ctx["point"])
                check()
            else:
                evaluate_chi2(ctx["model"], ctx["point"])
                check()
                apply(ops)
            vectors[f"v{upto}"] = evaluate()
        np.savez(result_path, **vectors)

    def run_sequence_leg(
        self,
        spec,  # the sequence (see setting_sequence_suite)
        leg,  # "inprocess" or "fresh"
        upto=None,  # the fresh leg's number of applied steps
    ):
        """Spawn one setting-sequence worker and hand back its output.

        Arguments:
          spec = the sequence (see setting_sequence_suite).
          leg  = "inprocess" or "fresh".
          upto = the fresh leg's number of applied steps.

        Returns:
          (exit code, captured output text, {name: vector} or None).
        """
        import subprocess
        import sys

        import numpy as np
        folder = tempfile.mkdtemp(prefix="cocoa_sequence_")
        try:
            spec_path = os.path.join(folder, "spec.json")
            result_path = os.path.join(folder, "result.npz")
            leg_spec = dict(spec)
            leg_spec["leg"] = leg
            leg_spec["upto"] = upto
            with open(spec_path, "w") as f:
                json.dump(leg_spec, f)
            environment = dict(os.environ)
            environment[_WORKER_FLAG] = "1"
            environment["OMP_NUM_THREADS"] = REQUIRED_OMP_THREADS
            # stdout and stderr are captured together: an expected fatal
            # is recognized by its message, and a failure prints them
            completed = run_worker(
                [
                    sys.executable,
                    "-c",
                    _SEQUENCE_DRIVER,
                    self.worker_file,
                    spec_path,
                    result_path,
                ],
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            vectors = None
            if 0 == completed.returncode and os.path.exists(result_path):
                with np.load(result_path) as data:
                    vectors = {}
                    for name in data.files:
                        vectors[name] = np.array(data[name])
            return (
                completed.returncode,
                completed.stdout,
                vectors,
            )
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _run_isolated(
        self,
        function,  # worker action implemented by _worker
        example,  # a key of the project's EXAMPLES table
        tatt,  # True for the TATT variant
        high_accuracy=False,  # True for the pushed numerical settings
        knob=None,  # an ACCURACY_KNOBS label evaluated alone, or None
        baryon=None,  # a BARYON_METHODS label, or None
        reference_path=None,  # private ordinary-vector file for "prediction"
    ):
        """Spawn one worker subprocess and hand back its result.

        Every test quantity runs in its own worker: in a project
        whose examples use different data-set dimensions, the
        cosmolike C layer aborts a process that initializes both,
        and every project keeps one architecture so they all behave
        identically.

        Arguments:
          function       = "single", "race", "race_ee2", "bdelta", or "bdrift" (see
                           _worker).
          example        = a key of the project's EXAMPLES table.
          tatt           = True for the TATT variant.
          high_accuracy  = True for the pushed numerical settings.
          knob           = an ACCURACY_KNOBS label evaluated alone, or None.
          baryon         = a BARYON_METHODS label, or None.
          reference_path = a temporary file shared by one ordinary prediction and its
                           refinements for a "prediction" worker.

        Returns:
          the json value the worker wrote: a float for "single"
          (None when a baryon method rejected the fiducial), "bdelta"
          and "bdrift"; a two-element list [fresh, tenth] for "race"
          and "race_ee2".

        Raises:
          RuntimeError naming the configuration when the worker dies
          without writing a result (the cosmolike C layer aborts the
          process on an internal inconsistency instead of raising).
        """
        import sys

        if ("prediction" == function) != bool(reference_path):
            raise ValueError("A prediction worker requires an ordinary-vector file.")
        # delete=False keeps the file when the with block closes it:
        # only a fresh unique NAME is needed here; the worker writes
        # the file and the finally below removes it
        with tempfile.NamedTemporaryFile(
            "w",
            suffix=".json",
            delete=False,
        ) as tmp:
            result_path = tmp.name
        # dict(os.environ) is a COPY of the environment: the edits
        # below reach only the worker subprocess, never this process
        environment = dict(os.environ)
        environment[_WORKER_FLAG] = "1"
        # OpenMP reads this at library load inside the fresh worker,
        # so the requirement holds for every spawned evaluation
        environment["OMP_NUM_THREADS"] = REQUIRED_OMP_THREADS
        # subprocess.run starts the worker and BLOCKS until it exits;
        # env=environment hands the child the edited environment
        # copy. The booleans travel as "1"/"0" text (command-line
        # arguments are strings; _worker decodes them), and `knob or
        # ""` turns None into the empty string the same way
        completed = run_worker(
            [
                sys.executable,
                "-c",
                _WORKER_DRIVER,
                self.worker_file,
                function,
                example,
                "1" if tatt else "0",
                "1" if high_accuracy else "0",
                knob or "",
                baryon or "",
                result_path,
                reference_path or "",
            ],
            env=environment,
        )
        # the finally below runs on EVERY exit from the try, an
        # exception included, so once the worker has exited the
        # temporary file never outlives this call
        try:
            if 0 != completed.returncode:
                raise RuntimeError(
                    f"worker for ({function}, {example}, tatt={tatt}) "
                    f"exited with code {completed.returncode} before "
                    "writing a result; a cosmolike-level abort prints "
                    "its reason (e.g. IP::set_mask) just above",
                )
            # json.load parses the worker's file back into the value
            # the worker json.dump-ed (a float, or a two-element
            # list)
            with open(result_path) as f:
                return json.load(f)
        finally:
            if os.path.exists(result_path):
                os.unlink(result_path)

    # ---- test quantities ----------------------------------------------------
    def single_model_chi2(
        self,
        example,  # a key of the project's EXAMPLES table
        tatt,  # True evaluates the TATT variant
        high_accuracy=False,  # True evaluates with the pushed numerical settings
        knob=None,  # None, or the label of one ACCURACY_KNOBS entry
        baryon=None,  # None, or a BARYON_METHODS label
        fastpt=False,  # perturbation-theory implementation selected for this run
    ):
        """Evaluate the chi2 of the frozen fiducial point in a fresh worker.

        This is the quantity the reference tests compare against the
        frozen reference and the quantity the generator stores as
        that reference. The evaluation runs in a subprocess (see
        _run_isolated for why isolation is mandatory).

        Arguments:
          example       = a key of the project's EXAMPLES table.
          tatt          = True evaluates the TATT variant, False the NLA one.
          high_accuracy = True evaluates with the pushed numerical settings; expect minutes
                          instead of seconds.
          knob          = None, or the label of one ACCURACY_KNOBS entry; forwarded to the
                          worker, which applies that knob's overrides alone (the
                          one-at-a-time scan of test_accuracy.py).
          baryon        = None, or a BARYON_METHODS label.
          fastpt        = True computes the TATT terms with the python FAST-PT package at
                          FASTPT_FROZEN_SETTINGS (the frozen FAST-PT reference checks; see
                          load_frozen_info).

        Returns:
          the chi2 as a float, or None when a baryon method rejected
          the frozen fiducial.

        Raises:
          RuntimeError when the worker dies without writing a result
          (_run_isolated).
        """
        # .get returns None when the variable is absent, so a normal
        # (parent) process fails this test and spawns a worker
        # instead
        if "1" == os.environ.get(_WORKER_FLAG):
            return self._single_model_chi2_impl(
                example,
                tatt,
                high_accuracy=high_accuracy,
                knob=knob,
                baryon=baryon,
                fastpt=fastpt,
            )
        # the fastpt flag travels in the worker function name (the
        # race_ee2 pattern), so the worker argv stays unchanged
        value = self._run_isolated(
            "single_fastpt" if fastpt else "single",
            example,
            tatt,
            high_accuracy=high_accuracy,
            knob=knob,
            baryon=baryon,
        )
        # a None from the worker means a baryon method rejected the
        # frozen fiducial (see _single_model_chi2_impl); it travels
        # as json null
        return None if value is None else float(value)

    def baryon_accuracy_delta(
        self,
        baryon,  # a BARYON_METHODS label
        knob=None,  # None for the all-knobs high-accuracy comparison
    ):
        """Compute one feedback method's delta chi2 in a fresh worker.

        See _baryon_accuracy_delta_impl for the mechanism (the
        synthetic on-the-fly data vector). Both models of the pair
        run inside ONE worker subprocess.

        Arguments:
          baryon = a BARYON_METHODS label.
          knob   = None for the all-knobs high-accuracy comparison, or an ACCURACY_KNOBS
                   label evaluated alone.

        Returns:
          the delta chi2 as a float.

        Raises:
          RuntimeError when the worker dies without writing a result
          (_run_isolated).
        """
        if "1" == os.environ.get(_WORKER_FLAG):
            return self._baryon_accuracy_delta_impl(baryon, knob=knob)
        return float(
            self._run_isolated(
                "bdelta",
                "example1",
                False,
                knob=knob,
                baryon=baryon,
            ),
        )

    def baryon_drift_chi2(self, baryon):
        """Compute one feedback method's drift chi2 in a fresh worker.

        See _baryon_drift_chi2_impl for the mechanism (the frozen
        feedback vector written at freeze time).

        Arguments:
          baryon = a BARYON_METHODS label.

        Returns:
          the chi2 as a float.

        Raises:
          RuntimeError when the worker dies without writing a result
          (_run_isolated).
        """
        if "1" == os.environ.get(_WORKER_FLAG):
            return self._baryon_drift_chi2_impl(baryon)
        return float(self._run_isolated(
            "bdrift",
            "example1",
            False,
            baryon=baryon,
        ))

    def ten_in_a_row_chi2(
        self,
        example,  # a key of the project's EXAMPLES table
        tatt,  # True runs the TATT variant
        ee2=False,  # True runs the row with the nonlinear P(k) from EuclidEmulator2
    ):
        """Run the race check in one fresh worker subprocess.

        The whole 11-evaluation sequence runs inside ONE worker: the
        race check needs the evaluations to share a model instance,
        and the worker boundary only isolates this configuration from
        the other configurations' dimensions.

        Arguments:
          example = a key of the project's EXAMPLES table.
          tatt    = True runs the TATT variant, False the NLA one.
          ee2     = True runs the row with the nonlinear P(k) from EuclidEmulator2
                    (non_linear_emul: 1), the EE2 race check.

        Returns:
          (fresh, tenth): chi2 of the first fiducial evaluation and
          chi2 of the fiducial as the 10th point of the row, both
          floats.

        Raises:
          RuntimeError when the worker dies without writing a result
          (_run_isolated).
        """
        # .get returns None when the variable is absent, so a normal
        # (parent) process fails this test and spawns a worker
        # instead
        if "1" == os.environ.get(_WORKER_FLAG):
            return self._ten_in_a_row_impl(
                example,
                tatt,
                ee2=ee2,
            )
        # the worker's two-element json list unpacks into the two
        # names; the ee2 flag travels as the function name so the
        # worker argv stays unchanged
        fresh, tenth = self._run_isolated(
            "race_ee2" if ee2 else "race",
            example,
            tatt,
        )
        return float(fresh), float(tenth)

    # ---- the CFASTPT vs FASTPT comparison -----------------------------------
    def _fastpt_comparison_info(
        self,
        example,  # a key of the project's EXAMPLES table
        fastpt,  # False keeps cfastpt
        high,  # True applies the HIGH_ACCURACY settings on top
        fastpt_settings,  # None, or the fastpt block's extra_args table
        mask="frozen",  # a fastpt_masks entry: "frozen"
    ):
        """Build the cobaya input of one comparison block.

        Starts from the project's frozen TATT configuration
        (load_frozen_info) and applies the comparison's two
        adjustments: IA_code selects the perturbation-theory
        implementation (0 keeps cfastpt, 1 asks the python FAST-PT
        package through the fastpt theory block, which is added here
        with the path the examples use), and fastpt_settings becomes
        that block's extra_args.

        A project can FIX some TATT second-order parameters
        (value: 0.0) in its configuration instead of sampling them;
        the comparison varies all five IA parameters, so any fixed
        comparison parameter is promoted to a sampled one carrying
        its prior box (a no-op in the projects that sample all five).

        Arguments:
          example         = a key of the project's EXAMPLES table; the comparison uses
                            "example1" (cosmic shear).
          fastpt          = False keeps cfastpt (IA_code 0), True selects python FAST-PT
                            (IA_code 1).
          high            = True applies the HIGH_ACCURACY settings on top (the --high=1
                            option of the tests).
          fastpt_settings = None, or the fastpt block's extra_args table
                            (FASTPT_LOW_SETTINGS or FASTPT_HIGH_SETTINGS).
          mask            = a fastpt_masks entry: "frozen" keeps the example's own
                            tatt_dataset; any other name swaps the data_file for the frozen
                            variant "<tatt_dataset stem>_<mask>.dataset", identical except
                            for its mask_file line (the --mask option of the tests)
                            (default: "frozen").

        Returns:
          the input dictionary ready for cobaya's get_model.

        Raises:
          ValueError when mask is not a fastpt_masks entry, or from
          load_frozen_info when example names an emulator entry (the
          comparison never evaluates one).
        """
        if mask not in self.fastpt_masks:
            raise ValueError(
                f"mask {mask!r} is not offered by this project; the "
                f"choices are {self.fastpt_masks}",
            )
        info = self.load_frozen_info(
            example,
            tatt=True,
            high_accuracy=high,
        )
        likelihood_block = info["likelihood"][
            self.examples[example]["likelihood"]]
        if "frozen" != mask:
            # the variant descriptor follows the naming rule the
            # class docstring states; str.removesuffix drops the
            # ".dataset" tail so the mask lands before it
            stem = self.examples[example]["tatt_dataset"].removesuffix(
                ".dataset")
            likelihood_block["data_file"] = f"{stem}_{mask}.dataset"
        if fastpt:
            likelihood_block["IA_code"] = 1
            # setdefault hands back the existing "theory" dictionary,
            # or first inserts the empty {} and hands that back, so
            # the assignment lands inside info either way
            info.setdefault("theory", {})["fastpt"] = {
                "path": "./external_modules/code/FAST-PT",
            }
            if fastpt_settings is not None:
                # dict(...) copies, so a caller's settings table is
                # never shared with (or mutated through) the built
                # model
                info["theory"]["fastpt"]["extra_args"] = dict(
                    fastpt_settings)

        # promote any fixed comparison parameter to a sampled one
        # with its prior box; the evaluation base gains it with a
        # zero default in _fastpt_comparison_block. ref and proposal
        # only serve a sampler, which these tests never run.
        for name in self.fastpt_points[0]:
            spec = info["params"].get(name)
            if (isinstance(spec, dict) and "value" in spec
                    and "prior" not in spec):
                lo, hi = ((0.0, 2.0) if name.endswith("BTA_1")
                          else (-5.0, 5.0))
                info["params"][name] = {
                    "prior": {"min": lo, "max": hi},
                    "ref": spec["value"],
                    "proposal": 0.1,
                    "latex": spec.get("latex", name),
                }
        return info

    def _fastpt_comparison_block(
        self,
        example,  # a key of the project's EXAMPLES table
        fastpt,  # False evaluates with cfastpt
        high,  # False keeps the frozen default settings
        fastpt_settings=None,  # None for the cfastpt block
        label=None,  # the file-name tag of this block's printed vectors
        vectors_dir=None,  # the directory the per-point vectors are printed into
        reference_label=None,  # None to only print vectors
        mask="frozen",  # a fastpt_masks entry, forwarded to _fastpt_comparison_info
        indices=None,  # optional original row indices of one MPI worker
    ):
        """Run the 30-point sweep on ONE model: the comparison's worker half.

        Builds the frozen TATT configuration with one
        perturbation-theory implementation selected and evaluates
        every comparison point on it. Each evaluation prints its
        theory data vector into vectors_dir, and a block given a
        reference_label measures itself against the vectors a
        previous block left there: at every point it computes

            delta chi2 = delta^T C^-1 delta,
            delta = dv(this block) - dv(reference block),

        with C^-1 the masked inverse covariance from the compiled
        interface. That is exactly the chi2 this block would score
        against a dataset whose data vector IS the reference block's
        prediction at the same point: the reference block's own chi2
        against it is zero, so the number is a pure second-order
        deviation and never rides the slope of the distance to the
        shipped data.

        The vector contract: every printed theory vector keeps the
        full, unshortened data-vector length [n_full] of the frozen configuration;
        masking never shortens it. The inverse covariance is
        [n_full, n_full] as the compiled interface supplies it, with
        the rows and columns of masked entries zeroed, so excluded
        entries carry zero weight in the quadratic form instead of
        being dropped. Each covariance entry carries the product of
        its two observables' units, which is what makes
        delta^T C^-1 delta dimensionless.

        This function is meant to run inside a FRESH python process
        (see cfastpt_vs_fastpt_chi2s): process isolation is what
        guarantees that nothing computed under the other
        implementation, or under the other accuracy settings,
        survives into this block: cobaya's caches, CAMB's state, and
        the C globals of the compiled cosmolike interface all die
        with their process, so there is no cache to flush by hand.

        Arguments:
          example         = a key of the project's EXAMPLES table.
          fastpt          = False evaluates with cfastpt (IA_code 0), True with python
                            FAST-PT (IA_code 1).
          high            = False keeps the frozen default settings; True applies the
                            HIGH_ACCURACY settings on top.
          fastpt_settings = None for the cfastpt block; the fastpt blocks pass
                            FASTPT_LOW_SETTINGS or FASTPT_HIGH_SETTINGS.
          label           = the file-name tag of this block's printed vectors.
          vectors_dir     = the directory the per-point vectors are printed into, shared by
                            the three blocks of one sweep.
          reference_label = None to only print vectors, or the label of the block to measure
                            against.
          mask            = a fastpt_masks entry, forwarded to _fastpt_comparison_info (see
                            there): the scale-cut mask this block's dataset carries. Under a
                            non-frozen mask the shipped TATT data vector does not apply (it
                            was generated under the frozen mask), so the block regenerates
                            the baseline: the CFASTPT fiducial vector under the chosen mask
                            becomes the sweep's data vector and every reported chi2 is
                            measured against it, from a zero baseline.

        Returns:
          {"chi2s": the per-point chi2 list (informational; against
          the shipped data under the frozen mask, against the CFASTPT
          fiducial vector under any other), "dchi2_vs_reference": the
          per-point delta^T C^-1 delta list or None, "eval_seconds":
          per-point wall-clock seconds}. The block's first evaluation
          carries CAMB plus the PT tables: under the frozen mask that
          is eval_seconds[0]; under another mask it is the baseline
          evaluation, timed and printed separately before the loop.

        Raises:
          AssertionError when the sampled-parameter set differs from
          the frozen point plus the promoted IA parameters;
          RuntimeError when an evaluation did not print its vector.
        """
        import time

        import numpy as np

        require_cocoa_environment()
        code = "FASTPT" if fastpt else "CFASTPT"
        if fastpt_settings is not None:
            # name the fastpt settings by their accuracyboost, which
            # differs between the low and high tables
            code += f"(boost {fastpt_settings['accuracyboost']:g})"
        setting = "high accuracy" if high else "default settings"
        print(
            f"  building model ({example}, TATT, {code}, {setting}, "
            f"mask {mask}) ...",
            flush=True,
        )
        info = self._fastpt_comparison_info(
            example,
            fastpt,
            high,
            fastpt_settings,
            mask=mask,
        )
        # every evaluation rewrites this one file; the loop below
        # moves it to a per-point name right after each evaluation
        current_path = os.path.join(vectors_dir,
                                    f"{label}_current.modelvector")
        likelihood_block = info["likelihood"][
            self.examples[example]["likelihood"]]
        likelihood_block["print_datavector"] = True
        likelihood_block["print_datavector_file"] = current_path
        model = make_model(info)
        # the frozen point does not carry a promoted parameter (it is
        # fixed in the shipped configuration), so the evaluation base
        # is assembled here: the frozen point plus a zero for each
        # promoted name, checked against the model's sampled set the
        # same way build_point checks the unpromoted configurations
        base = dict(self.load_frozen_point(example))
        for name in self.fastpt_points[0]:
            if name not in base:
                base[name] = 0.0
        sampled = set(model.parameterization.sampled_params())
        if sampled != set(base):
            raise AssertionError(
                "sampled-parameter set differs from the frozen point "
                "plus the promoted IA parameters: model only "
                f"{sorted(sampled - set(base))}; point only "
                f"{sorted(set(base) - sampled)}",
            )
        points = self.fastpt_points
        if indices is not None:
            points = [points[index] for index in indices]
        n_points = len(points)
        fiducial_truth = None
        if "frozen" != mask:
            # Under a non-frozen mask the shipped TATT data vector
            # does not apply: it was generated under the frozen
            # contract's mask, so rows this mask newly unmasks would
            # be compared against zeros and the chi2 against it
            # would be meaningless. The baseline is regenerated
            # instead, the same construction the accuracy checks use
            # when they change cosmology: the fiducial TATT point is
            # evaluated first, and the CFASTPT block's printed
            # vector at it becomes the data vector of the whole
            # sweep, so the reported chi2 starts from a zero
            # baseline (CFASTPT at the fiducial scores exactly
            # zero). The fastpt blocks read the cfastpt fiducial
            # from vectors_dir, where the cfastpt block (always
            # first) left it.
            started = time.perf_counter()
            _evaluate_cached(model, base)
            elapsed = time.perf_counter() - started
            if not os.path.isfile(current_path):
                raise RuntimeError(
                    f"{code} fiducial: the evaluation printed no "
                    f"data vector at {current_path}",
                )
            os.replace(
                current_path,
                os.path.join(vectors_dir,
                                    f"{label}_fiducial.modelvector"),
            )
            # the compiled interface was initialized by the
            # likelihood build above; its masked inverse covariance
            # carries the chosen mask
            import importlib

            ci = importlib.import_module(self.interface_module)
            icov_fid = np.array(ci.get_inv_cov_masked())
            # "cfastpt" is the label the driver gives the reference
            # block, which always runs first, so this file exists
            # for every block (the cfastpt block reads its own)
            fiducial_truth = _load_datavector(
                os.path.join(vectors_dir,
                             "cfastpt_fiducial.modelvector"),
            )
            print(
                f"  {code} fiducial under mask {mask}: baseline "
                f"regenerated ({elapsed:.2f} s); the chi2 below "
                "is measured against the CFASTPT fiducial vector",
                flush=True,
            )
        chi2s = []
        eval_seconds = []
        # enumerate pairs each point with a counter; start=1 makes
        # the printed rows read 1..30 instead of 0..29
        for i, ia_values in enumerate(points, start=1):
            # perf_counter is a monotonic wall clock; the difference
            # of two readings is the elapsed time of the evaluation
            # alone
            started = time.perf_counter()
            # {**base, **ia_values} builds a NEW dictionary: the
            # fiducial entries first, then the five IA values
            # replacing their fiducial counterparts; base itself
            # stays untouched
            chi2 = _evaluate_cached(model, {**base, **ia_values})
            elapsed = time.perf_counter() - started
            eval_seconds.append(elapsed)
            if not os.path.isfile(current_path):
                raise RuntimeError(
                    f"{code} point {i}: the evaluation printed no "
                    f"data vector at {current_path} (did "
                    "print_datavector's path handling change?)",
                )
            # os.replace moves the freshly printed vector to its
            # per-point name; the next evaluation must write
            # current_path anew, which the isfile check above
            # enforces point by point
            os.replace(
                current_path,
                os.path.join(vectors_dir,
                                    f"{label}_point{i:02d}.modelvector"),
            )
            if fiducial_truth is not None:
                # the reported chi2 is measured against the
                # regenerated baseline: the quadratic form of this
                # point's printed vector against the CFASTPT
                # fiducial vector, which IS the chi2 against a
                # dataset whose data vector is that fiducial (the
                # likelihood's own chi2 is measured against the
                # frozen dataset's data vector, not this baseline,
                # and is discarded)
                own = _load_datavector(
                    os.path.join(vectors_dir,
                                 f"{label}_point{i:02d}.modelvector"),
                )
                delta = own - fiducial_truth
                chi2 = float(delta @ icov_fid @ delta)
            chi2s.append(chi2)
            print(
                f"  {code} point {i:2d}/{n_points}: chi2 = "
                f"{chi2:.6f}   ({elapsed:.2f} s)",
                flush=True,
            )
        # the first evaluation carries the one-time work (CAMB plus
        # this implementation's perturbation-theory tables); the mean
        # of the rest is the steady per-point cost. eval_seconds[1:]
        # is the list without its first entry.
        if 1 < n_points:
            print(
                f"  {code}: first evaluation {eval_seconds[0]:.2f} s "
                f"(CAMB + PT tables + data vector); later evaluations "
                f"mean {float(np.mean(eval_seconds[1:])):.3f} s",
                flush=True,
            )
        if reference_label is None:
            return {
                "chi2s": chi2s,
                "dchi2_vs_reference": None,
                "eval_seconds": eval_seconds,
            }
        # the compiled interface was initialized by the likelihood
        # build above, so its masked inverse covariance (masked rows
        # and columns zeroed, full data-vector dimensions) is
        # available here; the import resolves because start_cocoa.sh
        # puts the project interface folder on the python path
        import importlib

        ci = importlib.import_module(self.interface_module)

        icov = np.array(ci.get_inv_cov_masked())
        dchi2s = []
        for i in range(1, n_points + 1):
            own = _load_datavector(
                os.path.join(vectors_dir,
                             f"{label}_point{i:02d}.modelvector"),
            )
            ref = _load_datavector(
                os.path.join(vectors_dir,
                             f"{reference_label}_point{i:02d}"
                             ".modelvector"),
            )
            if own.shape != ref.shape or icov.shape[0] != own.shape[0]:
                raise RuntimeError(
                    f"point {i}: vector/covariance shapes disagree "
                    f"({own.shape}, {ref.shape}, {icov.shape})",
                )
            delta = own - ref
            # delta @ icov @ delta is the quadratic form delta^T C^-1
            # delta: the chi2 of the difference vector in units of
            # the statistical error the covariance defines
            dchi2s.append(float(delta @ icov @ delta))
        return {
            "chi2s": chi2s,
            "dchi2_vs_reference": dchi2s,
            "eval_seconds": eval_seconds,
        }

    def _run_fastpt_comparison_worker(
        self,
        example,  # configuration key in the project examples
        fastpt,  # perturbation-theory implementation selected for this run
        high,  # use the high-accuracy configuration
        fastpt_settings,  # perturbation-theory settings applied to the likelihood
        label,  # name of this FAST-PT comparison
        vectors_dir,  # directory containing the stored prediction vectors
        reference_label,  # label of the reference prediction
        mask="frozen",  # data-vector entries selected for the comparison
        indices=None,  # optional original row indices of one MPI worker
    ):
        """Run one _fastpt_comparison_block in a fresh python subprocess.

        A fresh process is the cache flush: cobaya's component
        caches, CAMB, and the C globals of the compiled cosmolike
        interface start empty in each block, so no block can reuse
        anything another block computed. The child inherits this
        process's environment, sets OMP_NUM_THREADS before its first
        import, adds the project's tests/ to its import path, calls
        _fastpt_comparison_block, and writes the result as json into
        a temporary file the parent reads back; its per-point
        progress lines stream to the same terminal because stdout is
        inherited.

        Arguments:
          example, fastpt, high, fastpt_settings, label, vectors_dir,
          reference_label, mask = forwarded to
          _fastpt_comparison_block.

        Returns:
          the block's result dictionary.

        Raises:
          subprocess.CalledProcessError if a FAST-PT calculation stops
          before returning its predictions. The worker log gives the
          original error. Its exit status identifies the failed command.
          RuntimeError if the child returns the wrong number of chi2 values;
          incomplete values cannot be matched to comparison points.
        """
        import sys

        workdir = tempfile.mkdtemp(prefix="cocoa_fastpt_compare_")
        out_path = os.path.join(workdir, "result.json")
        # the child program, line by line: pin the OpenMP thread
        # count BEFORE any import can load the compiled libraries,
        # make the project's tests/ importable, run the block, dump
        # the result. !r prints each interpolated value as python
        # source, so the generated program is valid python.
        child_code = (
            "import os\n"
            f"os.environ['OMP_NUM_THREADS'] = "
            f"{REQUIRED_OMP_THREADS!r}\n"
            "import json\n"
            "import sys\n"
            f"sys.path.insert(0, {self.tests_dir!r})\n"
            "import cocoa_test_utils as u\n"
            f"result = u._fastpt_comparison_block({example!r}, "
            f"fastpt={fastpt!r}, high={high!r}, "
            f"fastpt_settings={fastpt_settings!r}, "
            f"label={label!r}, vectors_dir={vectors_dir!r}, "
            f"reference_label={reference_label!r}, mask={mask!r}, indices={indices!r})\n"
            f"with open({out_path!r}, 'w') as f:\n"
            "    json.dump(result, f)\n"
        )
        try:
            # sys.executable is this python interpreter; check=True
            # raises when the child exits nonzero (its traceback has
            # already streamed to the inherited stderr)
            run_worker(
                args=[sys.executable, "-c", child_code],
                check=True,
            )
            with open(out_path) as f:
                result = json.load(f)
        finally:
            # a finally block runs on EVERY exit from the try, so no
            # failure mode leaves the temporary directory behind
            shutil.rmtree(workdir, ignore_errors=True)
        expected = len(self.fastpt_points) if indices is None else len(indices)
        if len(result["chi2s"]) != expected:
            raise RuntimeError(
                f"worker returned {len(result['chi2s'])} chi2 values "
                f"for {expected} comparison points",
            )
        return result

    def cfastpt_vs_fastpt_chi2s(
        self,
        example,  # a key of the project's EXAMPLES table
        high=False,  # False compares at the frozen default camb/cosmolike settings
        mask="frozen",  # a fastpt_masks entry, applied to all three
        indices=None,  # optional original row indices of one MPI worker
    ):
        """Compute the per-point quantities under the three configurations.

        The same 30 hard-coded intrinsic-alignment points evaluated
        three times with everything else identical:

          1. cfastpt (IA_code 0), the reference: its printed data
             vector at each point becomes the fiducial the other
             blocks are measured against (its own chi2 against that
             vector is zero by construction);
          2. python FAST-PT (IA_code 1) at FASTPT_LOW_SETTINGS, the
             pass configuration;
          3. python FAST-PT at FASTPT_HIGH_SETTINGS, the doubled
             boosts.

        Block 2's per-point delta^T C^-1 delta against block 1 is the
        pass/fail quantity; block 3's shows how the deviation
        responds to the FAST-PT grids (advisory). Each configuration
        runs in its own subprocess, one after the other; the
        per-point vectors travel through one shared temporary
        directory that dies with this call.

        Arguments:
          example = a key of the project's EXAMPLES table; the comparison uses "example1".
          high    = False compares at the frozen default camb/cosmolike settings; True
                    repeats all three blocks with the HIGH_ACCURACY settings (the --high=1
                    command line option of the tests).
          mask    = a fastpt_masks entry, applied to all three blocks: "frozen" (the
                    default) keeps each example's own tatt_dataset; any other name swaps in
                    the matching frozen dataset variant (the --mask command line option of
                    the tests).

        Returns:
          (chi2_cfastpt, chi2_fastpt_low, chi2_fastpt_high,
          dchi2_low, dchi2_high): five lists index-aligned with the
          comparison points.

        Raises:
          subprocess.CalledProcessError if any FAST-PT run reports a
          failure. All three runs must finish to compare the same points.
          RuntimeError if a child returns fewer or more chi2 values than
          comparison points, since those values cannot be matched to rows.
        """
        vectors_dir = tempfile.mkdtemp(prefix="cocoa_fastpt_vectors_")
        try:
            cfastpt = self._run_fastpt_comparison_worker(
                example,
                fastpt=False,
                high=high,
                fastpt_settings=None,
                label="cfastpt",
                vectors_dir=vectors_dir,
                reference_label=None,
                mask=mask,
                indices=indices,
            )
            fastpt_low = self._run_fastpt_comparison_worker(
                example,
                fastpt=True,
                high=high,
                fastpt_settings=self.fastpt_low_settings,
                label="fastpt_low",
                vectors_dir=vectors_dir,
                reference_label="cfastpt",
                mask=mask,
                indices=indices,
            )
            fastpt_high = self._run_fastpt_comparison_worker(
                example,
                fastpt=True,
                high=high,
                fastpt_settings=self.fastpt_high_settings,
                label="fastpt_high",
                vectors_dir=vectors_dir,
                reference_label="cfastpt",
                mask=mask,
                indices=indices,
            )
        finally:
            # the shared vectors die with the sweep, whether it
            # finished or an exception is on its way out
            shutil.rmtree(vectors_dir, ignore_errors=True)
        return (
            cfastpt["chi2s"],
            fastpt_low["chi2s"],
            fastpt_high["chi2s"],
            fastpt_low["dchi2_vs_reference"],
            fastpt_high["dchi2_vs_reference"],
        )

    def _nonlinear_comparison_block(
        self,
        example,  # a key of the project's EXAMPLES table
        emul,  # emulator choice in the project likelihood
        label=None,  # the file-name tag of this block's printed vectors
        vectors_dir=None,  # the directory the per-cosmology vectors are printed into
        reference_label=None,  # None to only print vectors
        mask="frozen",  # dataset supplying the analysis mask and covariance
        prescription=None,  # CAMB halofit_version, or None for the frozen settings
    ):
        """Run the ten-cosmology sweep on ONE nonlinear-P(k) source.

        The worker half of the nonlinear-power advisory checks
        (NL1/NL2). Builds the frozen NLA configuration with one
        nonlinear-P(k) source selected (non_linear_emul 1 =
        EuclidEmulator2, 2 = CAMB's HMCode2020) and evaluates
        every NONLINEAR_COMPARISON_POINTS entry on it. Each
        evaluation prints its theory data vector into vectors_dir,
        and a block given a reference_label measures itself against
        the vectors a previous block left there: at every cosmology

            delta chi2 = delta^T C^-1 delta,
            delta = dv(this block) - dv(reference block),

        with C^-1 the masked inverse covariance of the chosen mask.
        The reference block's own chi2 against its vector is zero by
        construction, so the number IS the chi2 the Halofit vector
        would score against a dataset whose data vector is the EE2
        prediction at the same cosmology: a zero-baseline
        measurement at every point. Each cosmology carries its own
        regenerated fiducial, so no stored data vector enters the
        metric anywhere.

        Runs inside a FRESH python process
        (_run_nonlinear_comparison_worker); unlike the FASTPT sweep,
        every point changes the cosmology, so each evaluation pays a
        CAMB run. Ten points stay cheap.

        Arguments:
          example         = a key of the project's EXAMPLES table; NL1 uses the cosmic-shear
                            example, NL2 the 3x2pt one.
          emul            = 1 for EE2's boost below z=10 and CAMB above it, 2 for CAMB's
                            nonlinear spectrum at every redshift.
          prescription    = CAMB's halofit_version. The feedback calculation uses
                            mead2020_feedback and log10(T_AGN/K) = 7.7. None keeps the
                            source example's CAMB settings.
          label           = the file-name tag of this block's printed vectors ("ee2",
                            "halofit").
          vectors_dir     = the directory the per-cosmology vectors are printed into, shared
                            by the two blocks of one sweep.
          reference_label = None to only print vectors (the reference block), or the label
                            of the block to measure against.
          mask            = a fastpt_masks entry: "frozen" keeps the configuration's own
                            dataset; any other name swaps in the example's tatt_dataset
                            variant "<stem>_<mask>.dataset", whose mask and covariance
                            weight the difference (the data vector it names plays no role in
                            this check's metric, so no baseline regeneration is needed)
                            (default: "frozen").

        Returns:
          {"dchi2_vs_reference": the per-cosmology delta^T C^-1
          delta list, or None for the reference block,
          "eval_seconds": the per-cosmology wall-clock seconds}.

        Raises:
          ValueError when mask is not a fastpt_masks entry or a
          comparison-point parameter is not sampled by the model;
          RuntimeError when an evaluation did not print its vector
          or the vector/covariance shapes disagree.
        """
        import time

        import numpy as np

        require_cocoa_environment()
        if mask not in self.fastpt_masks:
            raise ValueError(
                f"mask {mask!r} is not offered by this project; the "
                f"choices are {self.fastpt_masks}",
            )
        code = "EE2" if 1 == emul else (prescription or "frozen CAMB")
        print(
            f"  building model ({example}, NLA, {code}, "
            f"mask {mask}) ...",
            flush=True,
        )
        info = self.load_frozen_info(example, tatt=False)
        likelihood_block = info["likelihood"][
            self.examples[example]["likelihood"]]
        likelihood_block["non_linear_emul"] = emul
        if prescription is not None:
            # EE2 multiplies linear CAMB power by its gravity-only boost
            # below z=10 and uses gravity-only HMCode2020 above that range.
            camb = info["theory"]["camb"]["extra_args"]
            if likelihood_block.get("external_baryon_suppression", False):
                raise ValueError(
                    f"{example}: disable external_baryon_suppression when comparing "
                    "nonlinear prescriptions."
                )
            if "HMCode_logT_AGN" in camb:
                raise ValueError(
                    f"{example}: the input already sets HMCode_logT_AGN; "
                    "the comparison needs a gravity-only baseline."
                )
            camb["halofit_version"] = prescription
            if "mead2020_feedback" == prescription:
                camb["HMCode_logT_AGN"] = 7.7
        if "frozen" != mask:
            # the variant descriptor follows the fastpt_masks naming
            # rule; its data vector is never read by the metric
            stem = self.examples[example][
                "tatt_dataset"].removesuffix(".dataset")
            likelihood_block["data_file"] = f"{stem}_{mask}.dataset"
        current_path = os.path.join(vectors_dir,
                                    f"{label}_current.modelvector")
        likelihood_block["print_datavector"] = True
        likelihood_block["print_datavector_file"] = current_path
        model = make_model(info)
        base = self.build_point(
            model,
            example,
            tatt=False,
        )
        n_points = len(NONLINEAR_COMPARISON_POINTS)
        eval_seconds = []
        for i, cosmology in enumerate(NONLINEAR_COMPARISON_POINTS,
                                      start=1):
            for name in cosmology:
                if name not in base:
                    raise ValueError(
                        f"comparison parameter {name} is not sampled "
                        f"by {example}; the parameterization changed "
                        "since NONLINEAR_COMPARISON_POINTS was drawn",
                    )
            started = time.perf_counter()
            # the chi2 against the dataset's stored vector is
            # discarded: the evaluation's purpose is the printed
            # theory vector. {**base, **cosmology} is a NEW
            # dictionary: the fiducial with this cosmology's three
            # values written over it
            _evaluate_cached(model, {**base, **cosmology})
            elapsed = time.perf_counter() - started
            eval_seconds.append(elapsed)
            if not os.path.isfile(current_path):
                raise RuntimeError(
                    f"{code} cosmology {i}: the evaluation printed "
                    f"no data vector at {current_path} (did "
                    "print_datavector's path handling change?)",
                )
            os.replace(
                current_path,
                os.path.join(vectors_dir,
                                    f"{label}_point{i:02d}"
                                    ".modelvector"),
            )
            print(
                f"  {code} cosmology {i:2d}/{n_points} evaluated "
                f"({elapsed:.2f} s)",
                flush=True,
            )
        if reference_label is None:
            return {"dchi2_vs_reference": None,
                    "eval_seconds": eval_seconds}
        # the compiled interface was initialized by the likelihood
        # build above, so the masked inverse covariance of the
        # chosen mask is available here
        import importlib

        ci = importlib.import_module(self.interface_module)

        icov = np.array(ci.get_inv_cov_masked())
        dchi2s = []
        for i in range(1, n_points + 1):
            own = _load_datavector(
                os.path.join(vectors_dir,
                             f"{label}_point{i:02d}.modelvector"),
            )
            ref = _load_datavector(
                os.path.join(vectors_dir,
                             f"{reference_label}_point{i:02d}"
                             ".modelvector"),
            )
            if own.shape != ref.shape or icov.shape[0] != own.shape[0]:
                raise RuntimeError(
                    f"cosmology {i}: vector/covariance shapes "
                    f"disagree ({own.shape}, {ref.shape}, "
                    f"{icov.shape})",
                )
            delta = own - ref
            # the quadratic form delta^T C^-1 delta, as in
            # _fastpt_comparison_block
            dchi2s.append(float(delta @ icov @ delta))
        return {"dchi2_vs_reference": dchi2s,
                "eval_seconds": eval_seconds}

    def _run_nonlinear_comparison_worker(
        self,
        example,  # configuration key in the project examples
        emul,  # emulator choice in the project likelihood
        label,  # name of this nonlinear-spectrum comparison
        vectors_dir,  # directory containing the stored prediction vectors
        reference_label,  # label of the reference prediction
        mask,  # data-vector entries selected for the comparison
        prescription=None,  # optional CAMB halofit_version for this worker
    ):
        """Run one _nonlinear_comparison_block in a fresh subprocess.

        The same isolation mechanism as
        _run_fastpt_comparison_worker (see there): the fresh process
        is the cache flush; the child pins OMP_NUM_THREADS, puts the
        project's tests/ first on its import path, imports
        cocoa_test_utils, and calls the shim's re-exported
        _nonlinear_comparison_block.

        Arguments:
          example, emul, label, vectors_dir, reference_label, mask, prescription =
                    forwarded to _nonlinear_comparison_block.

        Returns:
          the block's result dictionary.

        Raises:
          subprocess.CalledProcessError if the separate model calculation
          fails. Its log shows which prescription could not return a vector.
        """
        import sys

        workdir = tempfile.mkdtemp(prefix="cocoa_nonlinear_compare_")
        out_path = os.path.join(workdir, "result.json")

        # The child imports the chosen model in isolation. Changing a theory in the
        # parent could leave native tables from another prescription.
        child_code = (
            "import os\n"
            f"os.environ['OMP_NUM_THREADS'] = "
            f"{REQUIRED_OMP_THREADS!r}\n"
            "import json\n"
            "import sys\n"
            f"sys.path.insert(0, {self.tests_dir!r})\n"
            "import cocoa_test_utils as u\n"
            f"result = u._nonlinear_comparison_block({example!r}, "
            f"emul={emul!r}, label={label!r}, "
            f"vectors_dir={vectors_dir!r}, "
            f"reference_label={reference_label!r}, mask={mask!r}, "
            f"prescription={prescription!r})\n"
            f"with open({out_path!r}, 'w') as f:\n"
            "    json.dump(result, f)\n"
        )

        # Read the result before deleting the temporary directory, even when several
        # comparisons run at once.
        try:
            run_worker(
                args=[sys.executable, "-c", child_code],
                check=True,
            )
            with open(out_path) as f:
                result = json.load(f)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
        return result

    def halofit_vs_ee2_dchi2s(
        self,
        example,  # a key of the project's EXAMPLES table
        mask="frozen",  # a fastpt_masks entry
    ):
        """Compute the per-cosmology Halofit-vs-EE2 differences (NL1/NL2).

        The ten hard-coded cosmologies
        (NONLINEAR_COMPARISON_POINTS) evaluated twice with
        everything else identical:

          1. EuclidEmulator2 (non_linear_emul 1), the reference of
             the comparison (a chosen baseline, not exact physics):
             its printed data vector at each cosmology becomes the
             fiducial the Halofit block is measured against;
          2. CAMB's nonlinear P(k) (non_linear_emul 2), HMCode2020
             through halofit_version mead2020, Cocoa's nonlinear model.

        Block 2 returns, at every cosmology, the chi2 of its
        data-vector difference against block 1 (delta^T C^-1 delta
        under the chosen mask). The check is advisory: the numbers
        say how much of the statistical error budget the
        Halofit-vs-emulator difference consumes under those scale
        cuts. Each block runs in its own subprocess; the
        per-cosmology vectors travel through one shared temporary
        directory that dies with this call.

        Arguments:
          example = a key of the project's EXAMPLES table; NL1 uses the cosmic-shear
                    example, NL2 the 3x2pt one.
          mask    = a fastpt_masks entry (the --mask command line option of the tests).

        Returns:
          the per-cosmology delta^T C^-1 delta list, index-aligned
          with NONLINEAR_COMPARISON_POINTS.

        Raises:
          subprocess.CalledProcessError if either model fails. A distance
          needs both predictions at the same cosmology.
        """
        results = self.nonlinear_model_distances(
            example=example,
            mask=mask,
            prescriptions=(None,),
        )
        return results[None]

    def nonlinear_model_distances(
        self,
        example,  # project example providing the fiducial and data covariance
        mask="frozen",  # selected scale cuts
        prescriptions=("mead2020", "mead2020_feedback"),  # nonlinear CAMB models
    ):
        """Compare the requested nonlinear spectra with one EE2 sweep.

        The default evaluates ten shared cosmologies per prescription,
        changing only the nonlinear power. Feedback uses log10(T_AGN/K)=7.7.
        Each prediction difference is scored with the masked inverse
        covariance. The returned lists follow NONLINEAR_COMPARISON_POINTS.
        The legacy two-model check requests a single None to keep the
        source example's CAMB settings.
        """
        reference = "mead2020"
        if (None,) == prescriptions:
            reference = None
        results = {}
        with tempfile.TemporaryDirectory(prefix="cocoa_nonlinear_") as directory:
            self._run_nonlinear_comparison_worker(
                example=example,
                emul=1,
                label="ee2",
                vectors_dir=directory,
                reference_label=None,
                mask=mask,
                prescription=reference,
            )

            # Use the same EE2 vector as the reference for every prescription.
            for method in prescriptions:
                result = self._run_nonlinear_comparison_worker(
                    example=example,
                    emul=2,
                    label=method or "halofit",
                    vectors_dir=directory,
                    reference_label="ee2",
                    mask=mask,
                    prescription=method,
                )
                results[method] = result["dchi2_vs_reference"]

            # The else belongs to the for loop. It runs only if no differing vector
            # triggered break, indicating an ineffective feedback switch.
            if "mead2020" in results and "mead2020_feedback" in results:
                import numpy as np

                for index in range(1, 1 + len(NONLINEAR_COMPARISON_POINTS)):
                    suffix = f"_point{index:02d}.modelvector"
                    plain = os.path.join(directory, "mead2020" + suffix)
                    feedback = os.path.join(directory, "mead2020_feedback" + suffix)
                    if not np.array_equal(
                        _load_datavector(plain), _load_datavector(feedback),
                    ):
                        break
                else:
                    raise ValueError(
                        "HMCode feedback changed none of the ten data vectors."
                    )
        return results


# =============================================================================
# SHARED pytest CONFTEST IMPLEMENTATION
# =============================================================================
# pytest discovers conftest.py only by walking up from the collected
# test files, so every project must keep a physical conftest.py inside
# its tests/ folder. The IMPLEMENTATION lives here once; a project's
# conftest.py reduces to a shim binding these two functions:
#
#     import os
#     import sys
#     sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
#     import cocoa_test_utils as u
#
#     def pytest_addoption(parser):
#         u._cct.conftest_addoption(parser, u._H.fastpt_masks)
#
#     def pytest_configure(config):
#         u._cct.conftest_configure(config)
#
# A run collecting several projects at once loads each project's
# conftest.py; the FIRST registration of an option name wins and the
# later ones step aside (the try/except below), so in a multi-project
# run the --mask choices are the first project's. The chosen values
# still reach every project through the environment variables, and a
# mask a project does not offer is refused by its harness
# (_fastpt_comparison_info and _nonlinear_comparison_block raise
# ValueError).


def conftest_addoption(
    parser,  # pytest's option parser (supplied by pytest to the conftest hook)
    mask_choices=("frozen",),  # the mask names this project offers
):
    """Register --high, --mask, --install-records and --yamls.

    A project's conftest.py forwards pytest's option parser here.
    --high=0 (the default) runs the CFASTPT-vs-FASTPT sweeps at the
    frozen default settings; --high=1 repeats them with the
    HIGH_ACCURACY settings applied to both implementations (the full
    comparison is both invocations). --mask selects the scale-cut
    mask of the CFASTPT-vs-FASTPT and Halofit-vs-EE2 sweeps:
    "frozen" (the default) keeps each example's own dataset, and
    every other offered name selects the matching frozen dataset
    variant. --yamls FOLDER makes the checks that load an example
    yaml while they run read it from FOLDER, which has the layout of
    the project (the project folder itself tests the user's examples);
    without it they read the baseline copies, tests/baseline_yamls/.
    --install-records makes the checks that save their printed values
    (the photo-z conventions, the CFASTPT-vs-FASTPT sweeps, the
    HMCode2020-vs-EE2 tables) write the published records
    (baseline_yamls.record_path). The frozen-snapshot checks resolve
    their yamls when the project's test utilities are imported, before
    this option is read, so they keep the baseline copies.

    Arguments:
      parser       = pytest's option parser (supplied by pytest to the conftest hook).
      mask_choices = the mask names this project offers, normally the harness's fastpt_masks
                     tuple (default: "frozen" alone).

    Returns:
      nothing; the options become readable through config.getoption.
    """
    # action="store" keeps the given text as the option's value;
    # choices rejects anything except the documented settings. The
    # second registration of the same option name (another project's
    # conftest in the same run) raises ValueError; the first
    # registration already serves every project, so this one steps
    # aside.
    try:
        parser.addoption(
            "--high",
            action="store",
            default="0",
            choices=("0", "1"),
            help="1 repeats the CFASTPT-vs-FASTPT comparison at the "
                 "HIGH_ACCURACY settings instead of the frozen "
                 "defaults",
        )
    except ValueError:
        pass
    try:
        parser.addoption(
            "--mask",
            action="store",
            default="frozen",
            choices=tuple(mask_choices),
            help="the scale-cut mask of the CFASTPT-vs-FASTPT "
                 "comparison: frozen (the contract mask, the "
                 "default) or another mask this project offers",
        )
    except ValueError:
        pass
    try:
        parser.addoption(
            "--install-records",
            action="store_true",
            default=False,
            help="write the records of the checks that save their printed "
                 "values into tests/data_vector/figures/ (in a run of "
                 "run_end_to_end.sh, its copy); default chains/test_records/",
        )
    except ValueError:
        pass
    try:
        parser.addoption(
            "--yamls",
            action="store",
            default=None,
            help="folder of the example yamls the checks load while "
                 "they run, with the layout of the project (the project "
                 "folder tests the user's examples); default "
                 "tests/baseline_yamls/",
        )
    except ValueError:
        pass


def conftest_configure(config):
    """Copy the option values where the test classes read them.

    A project's conftest.py forwards pytest's configuration object
    here after the command line is parsed. The values land in the
    COCOA_FASTPT_HIGH and COCOA_FASTPT_MASK environment variables
    (the tests are unittest.TestCase classes, whose methods cannot
    receive arguments injected by pytest), which the test modules read with the
    "0" and "frozen" defaults, so a run without the options and a
    run outside pytest behave the same.

    COCOA_MPI_CLASSES tells the unittest factories whether to collect
    the one-knob refinements individually for MPI assignment.

    Arguments:
      config = pytest's configuration object (supplied by pytest to the conftest hook).

    --yamls sets COCOA_TEST_YAMLS (baseline_yamls.yaml_folder), the
    folder every reader of an example yaml takes its file from.

    Returns:
      nothing; the environment of this process gains the variables.
    """
    from .baseline_yamls import INSTALL_RECORDS_VARIABLE, WORKING_YAMLS_VARIABLE

    os.environ["COCOA_FASTPT_HIGH"] = str(config.getoption("--high"))
    os.environ["COCOA_FASTPT_MASK"] = str(config.getoption("--mask"))
    # Build one unittest method per refinement only for MPI distribution.
    split = config.getoption("--mpi-classes", default=False)
    os.environ["COCOA_MPI_CLASSES"] = "1" if split else "0"
    if config.getoption("--mpi-fastpt", default=False):
        from mpi4py import MPI
        from .worker_process import RankTimes

        config.pluginmanager.register(RankTimes(rank=MPI.COMM_WORLD.Get_rank()))
    # "1" with --install-records: the checks that save a record write the
    # published copy (baseline_yamls.record_path)
    install = "0"
    if config.getoption("--install-records"):
        install = "1"
    os.environ[INSTALL_RECORDS_VARIABLE] = install
    folder = config.getoption("--yamls")
    if folder is not None:
        os.environ[WORKING_YAMLS_VARIABLE] = os.path.abspath(folder)
