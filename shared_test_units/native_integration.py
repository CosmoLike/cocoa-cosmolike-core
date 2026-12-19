"""Measure the accuracy of CosmoLike line-of-sight integration.

How to read this module
-----------------------
Start at native_integration_suite and _native_trial: a trial holds the
cosmology fixed while changing one numerical integration setting. Then
read check_focused_native_accuracy and select_focused_native_setting for
the focused-sample pass rule. Follow _native_postprocessing_choice for the
broad-prior rule. Skip _native_trial_jobs and _merge_native_parts on a
first reading unless investigating MPI row ownership. Native here means
the compiled CosmoLike projection code, rather than the CAMB background.

A trial keeps the physical point and the survey covariance fixed and changes
the quadrature rule. The focused draws test the numerical settings used for
sampling. The broader prior draws test settings for reweighting a chain.

Each survey supplies its own likelihood and retained data-vector layout.
The two interface helpers also serve the independent projection checks.
For the test commands, see the survey's tests/data_vector/README.md.
"""

import os
import unittest

from .common import TIMING_OMP_THREADS


def _interface(u):
    """The project's compiled interface module, imported on first use.

    The harness already knows the module's name (the shim passes it to
    CocoaTestHarness); importing through it keeps the factories free
    of project names. The import happens inside the test bodies, so
    collecting the tests never loads the compiled library.

    Arguments:
      u = the project's cocoa_test_utils module.

    Returns:
      the imported interface module.
    """
    import importlib
    return importlib.import_module(u._H.interface_module)


def _native_space(
    u,  # the project's cocoa_test_utils module
    ci,  # the imported interface module
):
    """The binning space the project's frozen examples score in.

    A single-space interface binds the generic getter names
    (compute_data_vector_masked, the 3x2pt sizes) to its native
    space, so the space follows from which size binding exists. A
    dual-space interface binds both families and keeps the generic
    names on the real-space layout; its shim says which space the
    frozen examples use through a module constant BINNING_SPACE
    ("real" or "fourier").

    Arguments:
      u  = the project's cocoa_test_utils module.
      ci = the imported interface module.

    Returns:
      "real" or "fourier".
    """
    space = getattr(
        u,
        "BINNING_SPACE",
        None,
    )
    if space is None:
        space = ("real"
                 if hasattr(ci, "compute_data_vector_3x2pt_real_sizes")
                 else "fourier")
    return space


#   integration_accuracy    = the global level; it selects the base node
#                             count of every radial integral (cosmic shear
#                             96, galaxy-galaxy lensing 64 and galaxy
#                             clustering 128 nodes at level 0);
#   integration_accuracy_ss = multiplier of the cosmic-shear node count;
#   integration_accuracy_gs = the same for galaxy-galaxy lensing;
#   integration_accuracy_gg = the same for galaxy clustering.
NATIVE_KEYS = (
    "integration_accuracy",
    "integration_accuracy_ss",
    "integration_accuracy_gs",
    "integration_accuracy_gg",
)
NATIVE_6X2PT_KEYS = NATIVE_KEYS + (
    "integration_accuracy_gk",
    "integration_accuracy_ks",
    "integration_accuracy_kk",
)
# The reference: level 7 with every multiplier at 1. Level 7 reaches the
# 8192-node cap of the cosmic-shear, galaxy-galaxy lensing and galaxy
# clustering rules, 85 times the level-0 cosmic-shear count.
NATIVE_REFERENCE = (
    7,
    1.0,
    1.0,
    1.0,
)
# Columns follow NATIVE_KEYS. This is the row order of the saved tables and
# of the figure; the selection walks the cost order of
# _native_selection_order instead.
# The first five rows vary probe multipliers at level 0; the last four vary
# the global level and, in one case, the two galaxy-probe multipliers.
NATIVE_CANDIDATES = (
    (0, 1.0, 1.0, 1.0),
    (0, 1.0, 4.0, 2.0),
    (0, 1.0, 2.0, 2.0),
    (0, 1.0, 4.0, 4.0),
    (0, 2.0, 4.0, 2.0),
    (1, 1.0, 1.0, 1.0),
    (1, 1.0, 2.0, 2.0),
    (2, 1.0, 1.0, 1.0),
    (3, 1.0, 1.0, 1.0),
)

# Extra stress-test settings used by the surveys with extended comparisons.
NATIVE_EXTENDED_CANDIDATES = NATIVE_CANDIDATES + (
    (0, 4.0, 2.0, 2.0),
    (0, 8.0, 2.0, 2.0),
    (0, 16.0, 2.0, 2.0),
    (4, 1.0, 1.0, 1.0),
    (5, 1.0, 1.0, 1.0),
    (6, 1.0, 1.0, 1.0),
    (7, 1.0, 1.0, 1.0),
    (7, 3.0, 3.0, 3.0),
    # The shear-only postprocessing setting of the lsst_y1 README (ss 4,
    # gs and gg 1), with ss 2 and 8 on either side.
    (0, 2.0, 1.0, 1.0),
    (0, 4.0, 1.0, 1.0),
    (0, 8.0, 1.0, 1.0),
)
# Compare each setting against 16384 and 32768 nodes per probe rule.
NATIVE_EXTENDED_REFERENCE = (7, 2.0, 2.0, 2.0)
NATIVE_EXTENDED_FINER = (7, 4.0, 4.0, 4.0)
# The native integration scan (test_native_integration_accuracy) takes
# hours, so a plain pytest skips it; this variable set to 1, or the
# project script's --native-mpi (which sets native_output), runs it.
NATIVE_SCAN_FLAG = "COCOA_TEST_NATIVE_SCAN"

# Gauss-Legendre node counts per panel of the three Limber rules, one entry
# per integration_accuracy level 0..7. They copy the szint ladders of
# cosmolike/cosmo2D.c:
#
#   - cosmic shear: C_ss_tomo_limber_nointerp_ells, lines 3500-3506;
#   - galaxy-galaxy lensing: C_gs_tomo_limber_nl_lin_nointerp_ells,
#     lines 5244-5250;
#   - galaxy clustering: C_gg_tomo_limber_nl_lin_dd_nointerp_ells,
#     lines 6740-6745 (levels 3 and 4 share 1024 nodes there).
#
# Every level above 7 keeps the 8192 nodes of level 7 in those ladders. A
# probe multiplier m gives ceil(nodes*m) nodes (malloc_gslint_glfixed_scaled
# in cosmolike/basics.c). The selection uses these counts only to order the
# candidates from cheap to expensive; it never reads a timing.
NATIVE_SHEAR_NODES = (96, 128, 256, 512, 1024, 2048, 4096, 8192)
NATIVE_GGL_NODES = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
NATIVE_CLUSTERING_NODES = (128, 256, 512, 1024, 1024, 2048, 4096, 8192)
# The time column is the mean CosmoLike time per evaluation, with 1 BLAS
# thread. The broad check accepts any OpenMP thread count and writes the
# count next to the times. Times compare across runs only at the timing
# count of common.TIMING_OMP_THREADS (five, or the cores of a smaller
# machine), so a table at another count says so in its header. The times
# are reported for information only; they never select a setting.
NATIVE_TIMING_THREADS = TIMING_OMP_THREADS
NATIVE_NONLIMBER_KEYS = (
    "lmax_nonlimber",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
)
NATIVE_RUN_SELECTED_KEYS = (
    *NATIVE_NONLIMBER_KEYS,
    "nonlimber_accuracyboost",
    "pk_z_refinement",
    "pk_k_refinement",
    "lensing_efficiency_refinement",
    "fastpt_refinement",
    "internal_accuracyboost",
)
NATIVE_SVD_KEYS = (
    "nonlimber_lowrank_gg",
    "nonlimber_lowrank_rank",
    "nonlimber_lowrank_lmax",
)

NATIVE_CLASS_YAMLS = (
    "cosmic_shear.yaml",
    "combo_2x2pt.yaml",
    "combo_3x2pt.yaml",
)


def _check_fixed_physics(info):
    """Stop when a frozen configuration lost its fixed physics choices.

    Every trial must model the nonlinear power with HMCode2020
    (halofit_version mead2020) and write N_eff = 3.046 as nnu and
    standard_neutrino_neff (CAMB's own default is 3.044). A distance
    measured after one of these moved would mix a physics change into
    the numerical-error measurement.

    Arguments:
      info = Cobaya configuration dictionary of one trial.

    Raises:
      AssertionError naming the setting that moved and its value.
    """
    camb_args = info["theory"]["camb"]["extra_args"]
    assert "mead2020" == camb_args["halofit_version"], (
        f"halofit_version is {camb_args['halofit_version']!r}, expected "
        "'mead2020': refreeze the configurations with HMCode2020")
    for key in ("nnu", "standard_neutrino_neff"):
        # .get returns None for a missing key, so the message names it
        assert 3.046 == camb_args.get(key), (
            f"{key} is {camb_args.get(key)}, expected 3.046 written in the "
            "CAMB block: a missing value runs CAMB's default 3.044")


def _family_point(
    model,  # the Cobaya model of one likelihood
    point,  # one N-random-models point of the 3x2pt configuration
    seed,  # the seed of that point, printed on failure
):
    """Restrict a 3x2pt point to the sampled parameters of one model.

    Cosmic shear samples a subset of the 3x2pt parameters (no lens
    parameters). Each family keeps its production fixed parameters and
    takes its sampled coordinates from the same draw. For Roman cosmic
    shear the dark energy is fixed to a cosmological constant, while the
    3x2pt draw also includes time-varying dark energy.

    Arguments:
      model = the Cobaya model of one likelihood.
      point = {parameter name: value} of the 3x2pt configuration.
      seed  = the seed of that point, printed on failure.

    Returns:
      {parameter name: value} over the model's sampled parameters.

    Raises:
      AssertionError naming a sampled parameter the 3x2pt point lacks.
    """
    family_point = {}
    for name in model.parameterization.sampled_params():
        assert name in point, (
            f"seed {seed}: the model samples {name}, which the 3x2pt "
            "point does not carry")
        family_point[name] = point[name]
    return family_point


def _check_power_grids(
    model,  # the Cobaya model after a logposterior evaluation
    products,  # (density field, nonlinear flag) pairs used by this likelihood
    seed,  # the seed of the evaluated point
    stored_grids,  # {(seed, field, nonlinear): grid} written by the first trial
):
    """Store or compare the CAMB power grids handed to CosmoLike.

    Every trial must receive identical power spectra, so the distance
    measured afterwards comes from the native quadrature alone. The first
    trial stores the linear and nonlinear total-matter grids and, when
    requested by the likelihood, the linear cold-matter grid. Each later
    trial of that family must reproduce those arrays bit for bit.

    Arguments:
      model        = the Cobaya model after a logposterior evaluation.
      products     = the density fields and linear/nonlinear grids to compare.
      seed         = the seed of the evaluated point.
      stored_grids = {(seed, field, nonlinear): (k, z, P) arrays}, filled by the first trial and
                     read by the others.

    Raises:
      AssertionError when a grid differs from the stored one.
    """
    import numpy as np

    for field, nonlinear in products:
        grid = model.theory["camb"].get_Pk_grid(
            var_pair=(field, field),
            nonlinear=nonlinear,
        )
        key = (seed, field, nonlinear)
        if key not in stored_grids:
            # get_Pk_grid returns arrays owned by the provider; copy them
            # so the next evaluation cannot overwrite the record
            copies = []
            for array in grid:
                copies.append(np.array(array, copy=True))
            stored_grids[key] = copies
        else:
            # zip pairs the k, z and P arrays of the two grids in order;
            # strict=True stops on a different number of arrays
            for actual, expected in zip(
                grid,
                stored_grids[key],
                strict=True,
            ):
                np.testing.assert_array_equal(actual, expected)


def _check_native_threads(
    ci,  # the loaded survey interface
    expected=int(NATIVE_TIMING_THREADS),  # OpenMP threads requested for this run
):
    """Check the loaded project library and every loaded BLAS pool."""
    # The native OpenMP team and every BLAS pool are checked together so measured costs
    # use the declared thread policy.
    from ctypes import CDLL
    from threadpoolctl import threadpool_info

    runtime = CDLL(ci.__file__)
    omp = runtime.omp_get_max_threads()
    limit = runtime.omp_get_thread_limit()
    if expected != omp or limit < expected or runtime.omp_get_dynamic():
        raise RuntimeError(
            f"Expected a fixed {expected}-thread native OpenMP configuration. "
            f"Runtime maximum {omp}, thread limit {limit}, "
            f"dynamic adjustment {runtime.omp_get_dynamic()}."
        )
    blas = {
        pool["num_threads"]
        for pool in threadpool_info()
        if "blas" == pool["user_api"]
    }
    if {1} != blas:
        raise RuntimeError(f"Expected one thread per BLAS pool, observed {blas}.")


def _open_tatt_coefficients(
    u,  # project test inputs (TATT_PRIORS, when the project declares it)
    info,  # Cobaya input of a frozen TATT configuration, changed in place
):
    """Sample the TATT coefficients that a frozen TATT configuration fixes.

    A project that declares TATT_PRIORS ({name: prior block}) evaluates
    its TATT variants at TATT points: every TATT coefficient of the
    point is used, never the fixed value of the frozen configuration.
    Each name of TATT_PRIORS becomes a sampled parameter with that prior.
    A project without TATT_PRIORS keeps its configuration as it is.

    Returns:
      True when the coefficients were opened, else False.
    """
    priors = getattr(u, "TATT_PRIORS", None)
    if not priors:
        return False
    for name, prior in priors.items():
        latex = info["params"][name].get("latex", name)
        info["params"][name] = {"prior": dict(prior), "latex": latex}
    return True


def _native_trial_info(
    u,  # project test inputs and native interface
    config,  # example key and intrinsic-alignment model of this family
    expected_camb,  # all CAMB extra_args in the ordinary survey example
    setting,  # one value per key in keys
    inputs=None,  # optional pair of survey model configuration and warm-up point
    keys=NATIVE_KEYS,  # controls represented by setting
):
    """Return the Cobaya input of one native trial, before any model is built.

    A frozen trial inherits the cap and early exits from the class YAML.
    In a test run, the working example supplies the selected non-Limber
    and grid controls. An explicitly supplied model keeps its own inputs.
    The requested trial setting takes precedence in both cases. The
    CAMB block must equal the ordinary example's and hold the scan's
    CAMB settings (u.NATIVE_SCAN_CAMB). _native_trial builds its model
    from this input; _native_reference_key identifies a stored reference
    by it.

    Arguments:
      u             = project test inputs and compiled interface binding.
      config        = the family's example key and intrinsic-alignment choice.
      expected_camb = the ordinary example's complete CAMB extra_args.
      setting       = one value per key in keys.
      inputs        = optional (configuration, warm-up point).
      keys          = the native controls of setting.

    Returns:
      (info, like_name, nonlimber): the Cobaya input (a new dict), the
      likelihood name and the (cap, gg tolerance, gs tolerance) of
      NATIVE_NONLIMBER_KEYS the trial runs with.

    Raises:
      ValueError when the CAMB block differs from the ordinary source or
      from u.NATIVE_SCAN_CAMB.
    """
    from copy import deepcopy

    example = config["example"]
    like_name = u.EXAMPLES[example]["likelihood"]
    if inputs is None:
        info = u.load_frozen_info(
            example=example,
            tatt=config["tatt"],
        )
        if config["tatt"]:
            # the TATT coefficients come from each point (TATT_PRIORS)
            _open_tatt_coefficients(u=u, info=info)
    else:
        info = deepcopy(inputs[0])
    arguments = info["theory"]["camb"]["extra_args"]
    if arguments != expected_camb:
        changed = []
        for key in sorted(arguments.keys() | expected_camb.keys()):
            if key not in arguments or key not in expected_camb:
                changed.append(key)
            elif arguments[key] != expected_camb[key]:
                changed.append(key)
        raise ValueError(
            f"{example}: frozen CAMB settings differ from the ordinary source: {changed}."
        )
    for key, value in u.NATIVE_SCAN_CAMB.items():
        if value != arguments.get(key):
            raise ValueError(
                f"{example}: frozen CAMB {key}={arguments.get(key)!r}, "
                f"expected {value}. Regenerate the scan configurations."
            )
    # Read the cap and exits of this likelihood once the non-Limber scan is applied.
    filename = like_name.split(".")[-1] + ".yaml"
    nonlimber = _shipped_setting(u, filename, keys=NATIVE_NONLIMBER_KEYS)
    if inputs is not None:
        block = info["likelihood"][like_name]
        nonlimber = tuple(
            block.get(key, default)
            for key, default in zip(NATIVE_NONLIMBER_KEYS, nonlimber, strict=True)
        )
    info["likelihood"][like_name].update(zip(NATIVE_NONLIMBER_KEYS, nonlimber))
    if inputs is None and os.environ.get("COCOA_TEST_YAMLS"):
        from pathlib import Path
        from .freeze import _read_freeze_source

        case = u.EXAMPLES[example]
        source = _read_freeze_source(
            project_dir=str(Path(u.TESTS_DIR).parent),
            source=case["provenance"],
        )
        source_name = case.get("source_likelihood", like_name)
        selected = source["likelihood"][source_name] or {}
        block = info["likelihood"][like_name]
        for key in NATIVE_RUN_SELECTED_KEYS:
            if key in selected:
                block[key] = selected[key]
        nonlimber = tuple(block[key] for key in NATIVE_NONLIMBER_KEYS)
    # Cobaya times each component only when timing is on
    info["timing"] = True
    block = info["likelihood"][like_name]
    for key, value in zip(
        keys,
        setting,
        strict=True,
    ):
        block[key] = value
    return info, like_name, nonlimber


def _native_reference_key(
    store,  # reference_store context of the project
    u,  # project test inputs and native interface
    config,  # example key and intrinsic-alignment model of this family
    expected_camb,  # all CAMB extra_args in the ordinary survey example
    family,  # one of the project's probe and IA labels
    setting,  # one value per key in keys
    points,  # the (row id, point) pairs the trial evaluates
    inputs=None,  # optional pair of survey model configuration and warm-up point
    keys=NATIVE_KEYS,  # controls represented by setting
):
    """Return the reference-store key of one native trial.

    The setting of the key is the resolved trial input (Cobaya's
    update_info fills every default of the likelihood class): its
    likelihood block and CAMB extra_args. The physics digest is a SHA-256
    fingerprint of its params, prior and other theory options
    (reference_store.physics_digest).
    The name holds the likelihood, the family and the native setting, so
    every caller that evaluates the same trial (the focused selection and
    the focused pytest check) shares one entry.

    Arguments:
      store  = the store context.
      u, config, expected_camb, setting, inputs, keys = as in _native_trial_info.
      family = the probe and IA label.
      points = the (row id, point) pairs; only the points enter the key.

    Returns:
      the key dict of reference_store.reference_key.
    """
    # The reference key includes resolved physics and point rows; a numeric match from
    # other inputs is not reusable.
    from copy import deepcopy
    from cobaya.input import update_info
    from . import reference_store

    (
        info,
        like_name,
        _,
    ) = _native_trial_info(
        u=u,
        config=config,
        expected_camb=expected_camb,
        setting=setting,
        inputs=inputs,
        keys=keys,
    )
    resolved = update_info(deepcopy(info))
    numerical = {
        "likelihood": resolved["likelihood"][like_name],
        "camb": resolved["theory"]["camb"]["extra_args"],
    }
    evaluated = []
    for _, point in points:
        evaluated.append(point)
    return reference_store.reference_key(
        context=store,
        name=f"native/{like_name}/{family}/{_native_setting_text(setting=setting)}",
        setting=numerical,
        points=evaluated,
        physics_sha256=reference_store.physics_digest(
            info=resolved,
            cocoa_root=store["cocoa_root"],
        ),
    )


def _checked_native_entry(
    store,  # reference_store context of the project
    key,  # _native_reference_key of the trial
    entry,  # reference_store.lookup(check=True) result, or None
    setting,  # the native setting of the trial
    common,  # the other keyword arguments of _native_trial
):
    """Return a stored native entry after its row check, or None to compute it.

    An entry computed with other computation sources (check_pending) is
    reused only when one of its rows, computed again with the same
    setting, agrees with the stored row (reference_store.check_stored_row).
    The first model is built only to read the precision (the stored
    vectors come back without an evaluation); the row is then evaluated
    as a trial of that single point, so it runs the checks of every trial.

    Arguments:
      store   = the store context.
      key     = the key of the trial; key["reason"] tells the outcome.
      entry   = the stored entry, or None.
      setting = the native setting of the trial.
      common  = dict of the other _native_trial arguments ("u", "config", "expected_camb",
                "family", "points", "stored_grids" and, when given, "inputs", "expected_threads",
                "keys").

    Returns:
      the entry (no check pending), or None when the reference must be
      computed again (no entry, or the row check failed).
    """
    # A pending reference is verified against the current source before it contributes a
    # saved comparison.
    from . import reference_store

    if entry is None or not entry["check_pending"]:
        return entry
    (
        _,
        _,
        precision,
    ) = _native_trial(
        setting=setting,
        expected_precision=None,
        stored=entry,
        **common,
    )

    def evaluate_row(
        row,  # index of the point in common["points"]
    ):
        """Return the trial vector of one point (n_data,)."""
        single = dict(common)
        single["points"] = [common["points"][row]]
        (
            vectors,
            _,
            _,
        ) = _native_trial(
            setting=setting,
            expected_precision=precision,
            **single,
        )
        return vectors[0]

    # Recompute one row before trusting an entry inherited from a previous run.
    passed = reference_store.check_stored_row(
        context=store,
        key=key,
        entry=entry,
        precision=precision,
        evaluate_row=evaluate_row,
    )
    print(f"  {common['family']} {setting}: reference store: {key['reason']}", flush=True)
    if not passed:
        return None
    return entry


def _focused_native_rows(
    mpi_comm,  # MPI communicator
    request,  # one setting and the rows of one family, in saved order
    u,  # local survey inputs and native interface
    stored_grids,  # local CAMB grids of this family across all settings
):
    """Evaluate every Nth row and gather the vectors on rank zero.

    Each active rank warms up one model. Return its precision only on
    rank zero and compare the digests from the other ranks. Include
    failures in the gather so every worker can receive the stop message.
    """

    # Partition points by MPI rank before constructing the local request.
    rank = mpi_comm.Get_rank()
    size = mpi_comm.Get_size()
    local = dict(request)
    local["points"] = request["points"][rank::size]

    # Empty ranks still participate in gather with a result placeholder.
    precision = None
    result = None
    error = None

    # Capture a local failure so the root rank can report all workers coherently.
    if local["points"]:
        try:
            vectors, seconds, precision = _native_trial(
                u=u,
                expected_precision=None,
                stored_grids=stored_grids,
                report=False,
                **local,
            )
            result = (vectors, seconds, _native_array_digest(precision))
        except Exception as caught:
            error = f"rank {rank}: {type(caught).__name__}: {caught}"

    # Only rank zero combines the gathered point results.
    gathered = mpi_comm.gather((error, result), root=0)
    if 0 == rank:
        return _collect_focused_native_rows(
            gathered=gathered,
            count=len(request["points"]),
            precision=precision,
        )


def _collect_focused_native_rows(
    gathered,  # (error, result) pairs in rank order
    count,  # number of rows of the complete bank
    precision,  # masked inverse covariance from rank zero
):
    """Restore input order before either scoring or storing a trial."""
    # Every rank must return the same masked precision before vectors can be reassembled
    # by point index.
    import numpy as np

    for error, _ in gathered:
        if error is not None:
            raise RuntimeError(f"Focused native evaluation failed on {error}")
    digest = _native_array_digest(precision)
    size = len(gathered)
    vectors = np.empty((count, len(precision)), dtype=float)
    elapsed = 0.
    for rank, (_, result) in enumerate(gathered):
        if rank >= count and result is None:
            continue
        rows = vectors[rank::size]
        if result is None or result[0].shape != rows.shape:
            raise ValueError(f"Incomplete focused native rows on rank {rank}.")
        values, seconds, actual = result
        if actual != digest:
            raise ValueError(f"Focused native precision differs on rank {rank}.")
        rows[:] = values
        elapsed += seconds * len(rows)
    return vectors, elapsed / count, precision


def _focused_native_trial(
    setting,  # quadrature controls
    expected_precision,  # reference precision or None on the first trial
    common,  # full set of _native_trial inputs for one family
    mpi_comm,  # communicator on rank zero, or None for serial
):
    """Run a complete trial, distributing only the uncached model evaluations."""
    import time
    import numpy as np

    if mpi_comm is None:
        return _native_trial(
            setting=setting,
            expected_precision=expected_precision,
            **common,
        )

    # Neither the compiled interface nor the growing CAMB cache needs
    # to cross the network. Each process has its own copy of both.
    request = dict(common, setting=setting)
    u = request.pop("u")
    grids = request.pop("stored_grids")
    start = time.monotonic()
    mpi_comm.bcast(request, root=0)
    vectors, seconds, precision = _focused_native_rows(
        mpi_comm=mpi_comm,
        request=request,
        u=u,
        stored_grids=grids,
    )
    if expected_precision is not None:
        np.testing.assert_array_equal(precision, expected_precision)
    print(
        f"  {common['family']} {setting}: {len(vectors)} points on "
        f"{min(len(vectors), mpi_comm.Get_size())} ranks "
        f"({time.monotonic() - start:.1f} s)",
        flush=True,
    )
    return vectors, seconds, precision


def _stored_native_trial(
    store,  # reference_store context, or None to evaluate without a store
    setting,  # one value per native key
    expected_precision,  # None in the first trial, else its masked C^-1
    common,  # the other keyword arguments of _native_trial
    mpi_comm=None,  # rank zero can send uncached focused rows to other ranks
):
    """Return a reference trial from the store, or evaluate it and store it.

    With no store this is _native_trial. With a store, the key of the
    trial (_native_reference_key) is looked up; a stored entry is reused
    after its row check when it was computed with other sources
    (_checked_native_entry), and _native_trial with stored=entry checks
    its precision digest, mask and row count. Otherwise the trial is
    evaluated and its vectors are written into the store. Call it in one
    process only: it writes. With mpi_comm, only new evaluations use the
    other ranks. Lookup and validation still use the full list of points.

    Arguments:
      store              = the store context, or None.
      setting            = the native setting of the trial.
      expected_precision = as in _native_trial.
      common             = dict of the other _native_trial arguments ("u", "config",
                           "expected_camb", "family", "points", "stored_grids" and, when given,
                           "inputs", "expected_threads", "keys").

    Returns:
      (vectors, seconds, precision) as _native_trial; seconds is NaN for
      a reused entry.
    """
    # An available stored reference is checked before reuse; otherwise the focused trial
    # computes it afresh.
    from . import reference_store

    if store is None:
        return _focused_native_trial(
            setting=setting,
            expected_precision=expected_precision,
            common=common,
            mpi_comm=mpi_comm,
        )
    key = _native_reference_key(
        store=store,
        u=common["u"],
        config=common["config"],
        expected_camb=common["expected_camb"],
        family=common["family"],
        setting=setting,
        points=common["points"],
        inputs=common.get("inputs"),
        keys=common.get("keys", NATIVE_KEYS),
    )
    entry = reference_store.lookup(
        context=store,
        key=key,
        check=True,
    )
    print(f"  {common['family']} {setting}: reference store: {key['reason']}", flush=True)
    entry = _checked_native_entry(
        store=store,
        key=key,
        entry=entry,
        setting=setting,
        common=common,
    )
    # A valid stored vector avoids repeated expensive native evaluation.
    if entry is not None:
        return _native_trial(
            setting=setting,
            expected_precision=expected_precision,
            stored=entry,
            **common,
        )
    vectors, seconds, precision = _focused_native_trial(
        setting=setting,
        expected_precision=expected_precision,
        common=common,
        mpi_comm=mpi_comm,
    )
    reference_store.save(
        context=store,
        key=key,
        vectors=vectors,
        precision=precision,
        mask=reference_store.mask_from_precision(precision=precision),
    )
    return vectors, seconds, precision


def _native_point_settings(
    ci,  # project interface with the current cosmology loaded
    like,  # active real-space likelihood
    base,  # integration controls used for the full Cobaya call
    baseline,  # masked prediction of that call
    predictions,  # setting -> list of additional vectors, in point order
    data,  # observed masked data vector
    precision,  # inverse covariance in the same order
):
    """Score the other integration settings while CAMB still holds this point.

    Only the quadrature changes. Calling logp directly runs the likelihood
    with the current nuisance parameters and the same theory provider.
    The last evaluation restores the starting rule and checks its vector.
    """
    import numpy as np

    # Visit equal levels together, then restore the base for the next point.
    order = sorted(predictions)
    order.append(base)
    for setting in order:
        # The lens-bin means are integrated when the redshift tables load.
        # A new global level needs those means at the new quadrature order.
        rebuild = setting[0] != like.integration_accuracy
        for key, value in zip(NATIVE_KEYS, setting, strict=True):
            setattr(like, key, value)
        if rebuild:
            like.initialize()
            np.testing.assert_array_equal(ci.get_inv_cov_masked(), precision)
        else:
            ci.init_accuracy_boost(
                accuracy_boost=like.accuracyboost,
                integration_accuracy=int(setting[0]),
                integration_accuracy_ss=setting[1],
                integration_accuracy_gs=setting[2],
                integration_accuracy_gg=setting[3],
            )
        loglike = like.logp(**like.current_state["params"])
        vector = np.array(ci.compute_data_vector_masked(), dtype="float64")
        if setting == base:
            np.testing.assert_array_equal(vector, baseline)
            continue
        if vector.shape != data.shape or not np.isfinite(vector).all():
            raise ValueError(
                f"Invalid native prediction at {setting}, expected a finite "
                f"vector of shape {data.shape}. Check the integration settings."
            )
        residual = vector - data
        np.testing.assert_allclose(
            -2.0 * loglike,
            residual @ precision @ residual,
            rtol=1e-9,
        )
        predictions[setting].append(vector)


def _native_trial(
    u,  # project test inputs and native interface
    config,  # example key and intrinsic-alignment model of this family
    expected_camb,  # all CAMB extra_args in the ordinary survey example
    family,  # one of the project's probe and IA labels
    setting,  # one row of NATIVE_CANDIDATES, or NATIVE_REFERENCE
    points,  # the (seed, point) pairs of _native_points
    stored_grids,  # {(seed, field, nonlinear): grid} shared by the trials of the family
    expected_precision,  # None in the first trial, else its masked C^-1
    *,
    inputs=None,  # optional pair of survey model configuration and warm-up point
    expected_threads=int(NATIVE_TIMING_THREADS),  # desired OpenMP team size
    timing_count=None,  # number of changing points in the mean native time
    projection_controls=None,  # record the instantiated likelihood settings across trials
    settings_readback=None,  # optional record of instantiated numerical settings
    keys=NATIVE_KEYS,  # controls represented by setting, including optional CMB-lensing terms
    stored=None,  # reference_store entry of this trial, or None to evaluate
    report=True,  # false when rank zero reports the whole distributed trial
    sweep=None,  # extra quadratures for the untimed rows of a real-space scan
):
    """Evaluate one likelihood at all supplied points with one quadrature setting.

    The model uses the family's frozen configuration or its supplied
    Fisher benchmark with the requested integration controls set.
    A timed trial warms up at the fiducial. An untimed sweep uses only
    its assigned points and shares each CAMB result across quadratures.
    The checks, in order:
      1. the likelihood applied all requested values;
      2. the masked inverse covariance equals the first trial's, so every
         trial is scored with the same metric;
      3. CAMB handed every trial bit-identical P(k, z) grids
         (_check_power_grids), so the distance measures the native
         quadrature alone;
      4. the vector read back through the interface reproduces the chi2
         the likelihood scored, so the scored vector is the one compared.

    Arguments:
      u                   = project test inputs and compiled interface binding.
      config              = the family's example key and intrinsic-alignment choice;
                            space="cluster" selects the joint cluster vector and covariance.
      expected_camb       = the ordinary example's complete CAMB extra_args.
      family              = one of the project's probe and IA labels.
      points              = the (seed, point) pairs of _native_points.
      stored_grids        = {(seed, field, nonlinear): grid}, shared by the trials of one family.
      inputs              = optional (configuration, warm-up point) for a family whose Fisher
                            calibration samples parameters fixed in the example.
      stored              = an entry of the project's reference store (reference_store.lookup)
                            holding this trial's vectors. The model is still built and checks 1
                            and 2 run, and the stored precision digest, mask and row count must
                            match the model (reference_store.check_entry; skipped while the
                            entry's row check is pending, the caller then checks it); then the
                            stored vectors are returned without any evaluation, and seconds is
                            NaN.

      setting             = one value per key in keys.
      expected_precision  = None in the family's first trial, else the masked inverse covariance
                            that trial returned.
      expected_threads    = OpenMP thread count to check after evaluations.
      timing_count        = time this many initial points, all if omitted, zero for a helper.
      projection_controls = optional dictionary for recording and checking the instantiated
                            non-Limber controls across trials.
      settings_readback   = optional dictionary filled with the instantiated native controls,
                            CAMB arguments and precision digest.
      sweep               = optional mapping of additional native settings to output lists, each
                            filled in the same row order as points.

    Returns:
      (vectors, seconds, precision):
        vectors   = array (n_points, n_data), the theory vectors (masked rows 0);
        seconds   = mean CosmoLike time per evaluation after the warm-up
                    [s] (Cobaya's likelihood timer; CAMB is a separate
                    component and is not included);
        precision = the masked inverse covariance (n_data, n_data), masked
                    rows and columns zero.

    Raises:
      AssertionError from any check above, or on a non-finite posterior.
    """
    import time
    import numpy as np

    ci = _interface(u)
    (
        info,
        like_name,
        nonlimber,
    ) = _native_trial_info(
        u=u,
        config=config,
        expected_camb=expected_camb,
        setting=setting,
        inputs=inputs,
        keys=keys,
    )
    example = config["example"]
    _check_fixed_physics(info)
    if report:
        print(f"  {family}: building the model at {setting} ...", flush=True)
    start = time.time()
    with u.make_model(info) as model:
        like = model.likelihood[like_name]
        products = [("delta_tot", False), ("delta_tot", True)]
        requested = like.get_requirements()["Pk_interpolator"]["vars_pairs"]
        if ("delta_nonu", "delta_nonu") in requested:
            products.append(("delta_nonu", False))
        for key, value in zip(
            keys,
            setting,
            strict=True,
        ):
            assert value == getattr(like, key), (
                f"{family}: the likelihood applied {key} = "
                f"{getattr(like, key)}, requested {value}")
        assert tuple(getattr(like, key) for key in NATIVE_NONLIMBER_KEYS) == nonlimber
        if projection_controls is not None:
            actual = {
                key: getattr(like, key)
                for key in (*NATIVE_NONLIMBER_KEYS, *NATIVE_SVD_KEYS)
                if hasattr(like, key)
            }
            if projection_controls:
                assert actual == projection_controls, (
                    f"{family}: projection controls changed from "
                    f"{projection_controls} to {actual}")
            projection_controls.update(actual)
        cluster_space = config.get("space") == "cluster"
        precision = np.array(
            ci.get_inv_cov_masked_cluster() if cluster_space else ci.get_inv_cov_masked(),
            dtype="float64",
        )
        if expected_precision is not None:
            np.testing.assert_array_equal(precision, expected_precision)
        if stored is not None:
            # a stored reference: the model was built only to check that
            # the entry belongs to this precision, mask and point count; an
            # entry whose row check is pending is checked by the caller
            # (_checked_native_entry), which reads the precision here
            from .reference_store import check_entry, mask_from_precision

            if not stored["check_pending"]:
                check_entry(
                    entry=stored,
                    precision=precision,
                    mask=mask_from_precision(precision=precision),
                    count=len(points),
                )
                print(f"  {family} {setting}: stored vectors {stored['file']} reused",
                      flush=True)
            return np.array(stored["vectors"], dtype="float64"), float("nan"), precision
        if settings_readback is not None:
            import hashlib

            settings_readback.update({
                "camb_extra_args": model.info()["theory"]["camb"]["extra_args"],
                "native_settings": {
                    key: getattr(like, key)
                    for key in (*keys, *NATIVE_NONLIMBER_KEYS,
                                "kmax_boltzmann", "nonlimber_zmax", "pk_z_refinement")
                },
                "lmax": like.lmax,
                "IA_model": like.IA_model,
                "precision_shape": list(precision.shape),
                "precision_sha256": hashlib.sha256(precision.tobytes()).hexdigest(),
            })
        data = np.array(
            ci.get_dv_masked_cluster() if cluster_space else ci.get_dv_masked(),
            dtype="float64",
        )

        if sweep is None:
            if inputs is None:
                warmup = u.build_point(
                    model=model,
                    example=example,
                    tatt=config["tatt"],
                )
            else:
                warmup = inputs[1]
                sampled = set(model.parameterization.sampled_params())
                assert set(warmup) == sampled, "Incomplete Fisher warm-up coordinates"
            result = model.logposterior(warmup, cached=False)
            assert np.isfinite(result.logpost), (
                f"{family} {setting}: the warm-up point scored a non-finite "
                "posterior")
            _check_native_threads(ci=ci, expected=expected_threads)
        elif (inputs is not None or 0 != timing_count or report or cluster_space
              or like.use_baryon_pca or "real" != _native_space(u, ci)):
            raise ValueError(
                f"{family}: CAMB reuse requires untimed, frozen real-space "
                "predictions without baryon PCs. Check the native scan inputs."
            )

        if timing_count is None:
            timing_count = len(points)
        assert 0 <= timing_count <= len(points)
        seconds = None
        vectors = []
        for index, (seed, point) in enumerate(points, start=1):
            if inputs is not None:
                missing = sampled - set(point)
                assert not missing, f"Incomplete sampled coordinates at row {seed}: {missing}"
            family_point = _family_point(
                model=model,
                point=point,
                seed=seed,
            )
            result = model.logposterior(family_point, cached=False)
            assert np.isfinite(result.logpost), (
                f"{family} {setting} seed {seed}: non-finite posterior")
            if index == timing_count:
                assert timing_count == like.timer.n_avg()
                seconds = like.timer.get_time_avg()
                assert np.isfinite(seconds) and 0 < seconds

            _check_power_grids(
                model=model,
                products=products,
                seed=seed,
                stored_grids=stored_grids,
            )
            # CosmoLike keeps the C_ell of the current parameters, so this
            # call reads back the vector the likelihood just scored
            if cluster_space:
                vector = np.array(ci.compute_data_vector_cluster_masked(), dtype="float64")
            elif getattr(like, "use_baryon_pca", False):
                prefix = config.get("baryon_prefix")
                if not prefix:
                    raise ValueError(f"{family}: baryon-PC readback needs a parameter prefix.")
                amplitudes = [family_point.get(f"{prefix}{index + 1}", 0.0)
                              for index in range(like.npcs)]
                vector = np.array(
                    ci.compute_data_vector_masked_with_baryon_pcs(Q=amplitudes),
                    dtype="float64",
                )
            else:
                vector = np.array(ci.compute_data_vector_masked(), dtype="float64")
            assert vector.shape == data.shape and np.isfinite(vector).all(), (
                f"{family} {setting} seed {seed}: the theory vector has shape "
                f"{vector.shape} (data {data.shape}) or a non-finite entry")
            residual = vector - data
            np.testing.assert_allclose(
                -2.0 * result.loglike,
                residual @ precision @ residual,
                rtol=1e-9,
            )
            vectors.append(vector)
            if sweep is not None:
                _native_point_settings(
                    ci=ci,
                    like=like,
                    base=setting,
                    baseline=vector,
                    predictions=sweep,
                    data=data,
                    precision=precision,
                )

        _check_native_threads(ci=ci, expected=expected_threads)
        if sweep is None:
            assert len(points) == like.timer.n_avg(), (
                f"{family} {setting}: the timer averaged {like.timer.n_avg()} "
                f"calls, expected {len(points)}")
        else:
            for name in ("camb", "camb.transfers"):
                calls = model.theory[name].timer.n
                if len(points) != calls:
                    raise RuntimeError(
                        f"{family}: {calls} {name} evaluations for {len(points)} "
                        "untimed points. Check theory reuse across native settings."
                    )
    if report:
        print(
            f"  {family} {setting}: {seconds:.3f} s per evaluation "
            f"(first {timing_count} changing points; {time.time() - start:.0f} s for trial)",
            flush=True,
        )
    return np.array(vectors), seconds, precision


def _shipped_setting(
    u,  # project test inputs
    name,  # survey likelihood class YAML filename
    keys=NATIVE_KEYS,  # numerical settings in the requested order
):
    """Read the requested numerical settings from the survey likelihood class.

    Arguments:
      name = file name of a class yaml in likelihood/.

    Returns:
      Tuple of values in the order of keys.

    Raises:
      AssertionError naming a key the yaml does not declare.
    """
    from cobaya.yaml import yaml_load_file

    path = os.path.join(
        os.path.dirname(u.TESTS_DIR),
        "likelihood",
        name,
    )
    options = yaml_load_file(path)
    values = []
    for key in keys:
        assert key in options, (
            f"{path} does not declare {key}: every class yaml pins it")
        values.append(options[key])
    return tuple(values)


def _native_time_note(
    u,  # project test inputs
):
    """Return the thread layout of the native times, for a table header."""
    note = f"{u.REQUIRED_OMP_THREADS} OpenMP threads, 1 BLAS thread"
    if NATIVE_TIMING_THREADS != u.REQUIRED_OMP_THREADS:
        note += (f" (not the timing count {NATIVE_TIMING_THREADS}: compare these "
                 "times only within this run)")
    return note


def _write_family_table(
    u,  # project test inputs
    config,  # example key and intrinsic-alignment model of this family
    directory,  # output folder under the project chains directory
    survey,  # survey label in the table header
    family,  # one of the project's probe and IA labels
    points,  # the (seed, point) pairs of _native_points
    distances,  # array (n_candidates, 10) of Delta chi^2 against the reference
    seconds,  # array (n_candidates,) of times per evaluation [s]
    reference_seconds,  # time per evaluation of the reference [s]
    projection_controls,  # non-Limber controls read from the model in every trial
    candidates=NATIVE_CANDIDATES,  # quadrature settings in the saved row order
    reference_setting=NATIVE_REFERENCE,  # quadrature used in the distance and timing columns
    coverage_note="",  # identify a measured seed omitted from the accuracy maxima
    keys=NATIVE_KEYS,  # integration controls in each setting
    source_label="frozen configuration",  # provenance of the evaluated model
):
    """Save one likelihood's distances and timings before any pass rule.

    Arguments:
      family            = one of the project's probe and IA labels.
      points            = the (seed, point) pairs of _native_points.
      distances         = Delta chi^2 of each candidate (rows, candidates order) at each point (columns
                          in the order printed by _native_points).
      seconds           = mean CosmoLike time per evaluation of each candidate [s].
      reference_seconds = the same for the reference.
      candidates        = quadrature controls, one tuple for each measured row.

    Returns:
      None. Writes native_integration_<family>.txt in the output directory.
    """
    import numpy as np

    # one column name per point: delta_chi2_seed<seed>
    seeds = []
    columns = []
    for seed, unused_point in points:
        seeds.append(str(seed))
        columns.append(f"delta_chi2_seed{seed}")
    rows = []
    for setting, time_s, row in zip(
        candidates,
        seconds,
        distances,
        strict=True,
    ):
        rows.append(list(setting) + [time_s] + list(row))
    header_lines = [
        f"{survey} {config['label']}, {source_label} {config['example']}",
        f"CAMB {u.NATIVE_SCAN_CAMB}, HMCode2020, N_eff = 3.046",
        f"Configured non-Limber likelihood controls: {projection_controls}",
        f"reference {reference_setting} = {keys}, "
        f"{reference_seconds:.6f} s per evaluation",
        f"time = mean CosmoLike time per evaluation after one warm-up, "
        f"{_native_time_note(u)}",
        f"points = point ids {' '.join(seeds)} (the project's native points)",
    ]
    if coverage_note:
        header_lines.append(coverage_note.rstrip("\n"))
    header_lines.append(" ".join((*keys, "time_s", *columns)))
    header = "\n".join(header_lines)
    np.savetxt(
        fname=os.path.join(directory, f"native_integration_{family}.txt"),
        X=np.array(rows),
        header=header,
        fmt="%.6g",
    )


def _native_distances(
    predictions,  # candidate vectors, shape (..., n_data)
    reference,  # reference vector, shape (n_data,) or broadcastable prefix
    precision,  # masked inverse covariance, shape (n_data, n_data)
):
    """Return each squared covariance-weighted distance, shape (...)."""
    import numpy as np

    delta = predictions - reference
    distances = np.einsum("...i,ij,...j->...", delta, precision, delta)
    if not np.all(np.isfinite(distances)) or np.any(distances < 0):
        raise ValueError("The native quadrature comparison has an invalid prediction distance.")
    return distances


def _native_setting_text(
    setting,  # one quadrature setting, values in key order
):
    """Write one quadrature setting as compact text, for example (0,4,1,1).

    Arguments:
      setting = the integration level and the probe multipliers, in the order of the native keys.

    Returns:
      A string with the values in %g format, separated by commas without
      spaces, inside parentheses, so a whole order fits on one header line.
    """
    values = []
    for value in setting:
        values.append(f"{float(value):g}")
    return "(" + ",".join(values) + ")"


def _native_summary_score(
    value,  # unrounded delta chi2
    tolerance,  # strict pass limit
):
    """Format a delta chi2 with two significant digits without hiding a pass.

    Arguments:
      value     = measured delta chi2 before rounding.
      tolerance = strict upper bound for a passing value.

    Returns:
      A short display string; a passing value that rounds to the limit is
      shown as less than the limit.
    """
    displayed = f"{value:.2g}"
    if value < tolerance and float(displayed) >= tolerance:
        return f"<{tolerance:g}"
    return displayed


def _native_node_counts(
    setting,  # (level, m_ss, m_gs, m_gg, optional further multipliers)
):
    """Count the Gauss-Legendre nodes of the shear and galaxy Limber rules.

    A setting fixes the global level L = integration_accuracy and one
    multiplier per probe rule. Each rule uses ceil(nodes[L] * m) nodes per
    panel, with nodes[L] read from the NATIVE_*_NODES ladders (copies of the
    cosmolike/cosmo2D.c ladders). Two sums describe the cost:

      S = shear-rule nodes  = ceil(shear[L] * m_ss);
      G = galaxy-rule nodes = ceil(ggl[L] * m_gs) + ceil(clustering[L] * m_gg).

    Only the first four values enter. Further multipliers (the CMB-lensing
    rules of a 6x2pt setting, the cluster rules) are not counted here;
    _native_selection_order compares them after the node counts.

    Arguments:
      setting = integration level (an integer, its sign ignored as in cosmo2D.c) and the shear,
                galaxy-galaxy lensing and clustering multipliers (positive numbers), in that
                order.

    Returns:
      (galaxy_nodes, shear_nodes), two integers: G and S above.

    Raises:
      ValueError when the level is not an integer or a multiplier is not
      positive.
    """
    import math

    level_value = float(setting[0])
    if not level_value.is_integer():
        raise ValueError(
            f"Native setting {setting} has the level {setting[0]}: "
            "integration_accuracy must be an integer.")
    # cosmo2D.c reads abs(integration_accuracy); every level above 7 keeps
    # the level-7 node counts (the last ladder entry)
    level = abs(int(level_value))
    ladder_index = min(level, len(NATIVE_SHEAR_NODES) - 1)
    multiplier_ss = float(setting[1])
    multiplier_gs = float(setting[2])
    multiplier_gg = float(setting[3])
    for multiplier in (multiplier_ss, multiplier_gs, multiplier_gg):
        if not multiplier > 0:
            raise ValueError(
                f"Native setting {setting} has the multiplier {multiplier}: "
                "every probe multiplier must be positive.")
    # ceil(nodes * m) is the node count of malloc_gslint_glfixed_scaled
    shear_nodes = math.ceil(NATIVE_SHEAR_NODES[ladder_index] * multiplier_ss)
    ggl_nodes = math.ceil(NATIVE_GGL_NODES[ladder_index] * multiplier_gs)
    clustering_nodes = math.ceil(
        NATIVE_CLUSTERING_NODES[ladder_index] * multiplier_gg)
    galaxy_nodes = ggl_nodes + clustering_nodes
    return galaxy_nodes, shear_nodes


def _native_selection_order(
    candidates,  # quadrature settings in the saved table row order
):
    """Order the candidate settings from the cheapest to the most expensive.

    The cost of a setting is measured by its Gauss-Legendre node counts
    (_native_node_counts), never by a timing, so the order is the same on
    every machine and in every run. The sort key of a setting is

      (G, S, L, m_ss, m_gs, m_gg, further multipliers),

    compared entry by entry (G = galaxy-rule nodes, S = shear-rule nodes,
    L = level). G comes before S because a galaxy-rule node costs more
    than a shear-rule node: galaxy-galaxy lensing and clustering integrate
    up to two panels per lens bin with per-bin kernels, while cosmic shear
    uses one shared table. The remaining entries only break ties between
    settings with equal node counts.

    The saved tables and the figure keep the row order of candidates; only
    the selection walks this order.

    Arguments:
      candidates = sequence of settings, each (level, m_ss, m_gs, m_gg, ...) with the same
                   length.

    Returns:
      A list of row indices into candidates, cheapest setting first.

    Raises:
      RuntimeError when the result is not a permutation of the candidate
      rows (each row exactly once).
    """
    sort_keys = []
    for row in range(len(candidates)):
        setting = candidates[row]
        galaxy_nodes, shear_nodes = _native_node_counts(setting=setting)
        key = [galaxy_nodes, shear_nodes]
        for value in setting:
            key.append(float(value))
        # the row index comes last: it never decides between two different
        # settings, it carries the row through the sort
        key.append(row)
        sort_keys.append(tuple(key))
    # list.sort compares tuples entry by entry, like sorting words
    # letter by letter, and reorders the list in place
    sort_keys.sort()
    order = []
    for key in sort_keys:
        order.append(key[-1])
    # every candidate row must appear once: the walk below may then skip no
    # setting and visit none twice
    if sorted(order) != list(range(len(candidates))):
        raise RuntimeError(
            f"The native selection order {order} is not a permutation of the "
            f"{len(candidates)} candidate rows: check _native_selection_order.")
    return order


def _native_mcmc_floor(
    u,  # project test inputs and compiled interface
    families,  # example, IA flag and label for each tested likelihood
    keys,  # integration controls, the level first
    inputs_factory=None,  # optional project factory for live survey inputs
):
    """Find the loosest setting the postprocessing choice may return.

    The postprocessing setting re-scores chains run with the MCMC setting
    of each tested configuration, so it must be at least as strict as every
    one of them: no control lower than the MCMC value. This function reads
    the MCMC controls of each family and keeps, key by key, the largest
    value. The level integration_accuracy is compared through its absolute
    value, as cosmo2D.c reads it; the probe multipliers are compared as
    numbers.

    The MCMC controls come from the likelihood block of the configuration
    the trials evaluate: u.load_frozen_info for a frozen configuration, or
    the first entry of inputs_factory(config) for a live one. A frozen
    configuration keeps the controls of the day it was frozen, while the
    MCMC default lives in the likelihood class yaml (a focused selection
    may have raised it since), so for a frozen configuration each key the
    class yaml states also enters the floor.

    Arguments:
      u              = project test inputs; supplies EXAMPLES and load_frozen_info.
      families       = mapping family name -> configuration with "example" and "tatt" entries, as
                       passed to native_integration_suite.
      keys           = the integration control names, integration_accuracy first.
      inputs_factory = None, or a callable returning (resolved info, warm-up point) for one
                       family configuration.

    Returns:
      Tuple of floats, one per key: the absolute level, then the largest
      multiplier of each probe rule over the families.

    Raises:
      ValueError when a configuration does not pin one of the keys or a
      value is not a finite number.
    """
    import math

    floor = None
    for family in families:
        config = families[family]
        like_name = u.EXAMPLES[config["example"]]["likelihood"]
        if inputs_factory is None:
            info = u.load_frozen_info(
                example=config["example"],
                tatt=config["tatt"],
            )
        else:
            # the factory returns (resolved info, warm-up point); only the
            # resolved info holds the likelihood controls
            factory_output = inputs_factory(config)
            info = factory_output[0]
        block = info["likelihood"][like_name]
        values = []
        for index in range(len(keys)):
            key = keys[index]
            if key not in block:
                raise ValueError(
                    f"{family}: the likelihood block of {config['example']} does "
                    f"not pin {key}; the floor of the postprocessing choice needs "
                    "every integration control. Pin it in the configuration.")
            value = float(block[key])
            if not math.isfinite(value):
                raise ValueError(
                    f"{family}: {key} = {block[key]} is not a finite number.")
            # the level enters through its absolute value, as in cosmo2D.c
            if 0 == index:
                value = abs(value)
            values.append(value)
        if inputs_factory is None:
            # the class yaml default, where it states the key (a frozen
            # configuration may predate it)
            class_values = _class_yaml_values(
                u=u,
                name=like_name.split(".")[-1] + ".yaml",
                keys=keys,
            )
            for index in range(len(keys)):
                value = class_values.get(keys[index])
                if value is None:
                    continue
                if 0 == index:
                    value = abs(value)
                if value > values[index]:
                    values[index] = value
        if floor is None:
            floor = values
        else:
            for index in range(len(keys)):
                if values[index] > floor[index]:
                    floor[index] = values[index]
    return tuple(floor)


def _class_yaml_values(
    u,  # project test inputs
    name,  # survey likelihood class YAML filename
    keys,  # control names
):
    """Read the controls a likelihood class yaml states, as numbers.

    Arguments:
      u    = project test inputs (TESTS_DIR locates likelihood/).
      name = file name of a class yaml in likelihood/.
      keys = control names.

    Returns:
      {key: float} for the keys the yaml states with a finite number; an
      empty dict when the file does not exist.
    """
    # Only finite declared class YAML controls can enter the native setting table.
    import math

    from cobaya.yaml import yaml_load_file

    path = os.path.join(os.path.dirname(u.TESTS_DIR), "likelihood", name)
    if not os.path.isfile(path):
        return {}
    options = yaml_load_file(path)
    values = {}
    for key in keys:
        if key not in options:
            continue
        value = float(options[key])
        if math.isfinite(value):
            values[key] = value
    return values


def _native_at_least_floor(
    setting,  # one quadrature setting, values in key order
    floor,  # the loosest allowed setting, same order
):
    """Tell whether a setting is at least as strict as the floor.

    Arguments:
      setting = integration level and probe multipliers, in key order.
      floor   = the result of _native_mcmc_floor, in the same order.

    Returns:
      True when the absolute level and every multiplier are >= the floor
      entry of the same key.
    """
    for index in range(len(floor)):
        value = float(setting[index])
        # the level enters through its absolute value, as in cosmo2D.c
        if 0 == index:
            value = abs(value)
        if value < floor[index]:
            return False
    return True


def _native_postprocessing_choice(
    distances,  # per family: array (n_candidates, n_points) of eligible Delta chi^2
    finer_passes,  # bool array (n_candidates,): passes against the finer reference
    reference_stable,  # True when the reference agrees with the finer reference
    floor,  # loosest allowed setting (_native_mcmc_floor), key order
    tolerance,  # Delta chi^2 limit at every eligible broad point (0.2)
    candidates,  # quadrature settings in the saved table row order
    families,  # family names, in the order of distances
    seeds,  # eligible seeds, in the column order of every distances array
):
    """Choose the postprocessing setting from the measured broad-prior errors.

    The goal is Delta chi^2 < tolerance at every broad (wide-prior) point, not a
    zero error. The rule uses only the measured Delta chi^2 and the fixed cost order
    of _native_selection_order; timings never enter, so the same table
    always gives the same choice.

      1. A candidate is eligible when it passes the check against the
         finer reference (finer_passes) and is at least as strict as the
         floor: no control below the MCMC setting of any tested
         configuration (_native_mcmc_floor). When the reference itself
         moves under refinement, or no candidate is eligible, the
         function stops.
      2. An eligible candidate passes when Delta chi^2 < tolerance at every eligible
         point of every family.
      3. The choice is the first passing candidate in the cost order.
      4. When no candidate passes, postprocessing must bring down the
         largest error: each eligible candidate gets the score (largest Delta chi^2
         over every eligible point of every family, largest per-family
         median Delta chi^2). The smallest largest value wins; the median breaks a
         tie, then the earlier row of the cost order. The warning lines then
         list, per family, every point with Delta chi^2 >= tolerance at the chosen
         row.

    Arguments:
      distances        = list with one numpy array per family, shape (n_candidates, n_points):
                         the Delta chi^2 of each candidate (rows in candidates order) at each eligible
                         point.
      finer_passes     = numpy bool array, shape (n_candidates,): True when the candidate has Delta chi^2
                         < tolerance against the finer reference at every eligible point of every
                         family. Without a finer reference every entry is True.
      reference_stable = True when the reference and the finer reference agree within tolerance
                         at every eligible point.
      floor            = tuple, one value per key: the absolute level and the multipliers a
                         candidate must reach or exceed.
      tolerance        = the Delta chi^2 limit, u.CHI2_TOLERANCE (0.2).
      candidates       = the settings, one per row of every distances array.
      families         = the family names, in the order of distances.
      seeds            = the eligible seeds, one per column of every distances array.

    Returns:
      (order, passes, eligible, chosen, warning_lines):
        order = list of row indices, cheapest setting first;
        passes = numpy bool array, shape (n_candidates,), step 2 above;
        eligible = numpy bool array, shape (n_candidates,), step 1 above;
        chosen = row index of the chosen setting;
        warning_lines = list of strings, empty when a candidate passes.

    Raises:
      RuntimeError when the reference is unstable or no candidate is
      eligible. ValueError when the array shapes do not match.
    """
    import numpy as np

    # validate every input before any choice
    if not reference_stable:
        raise RuntimeError(
            "The reference quadrature differs from the finer reference by "
            f"Δχ² >= {tolerance:g} at an eligible point: the measured errors "
            "are not valid. Raise the reference setting and rerun the check.")
    n_candidates = len(candidates)
    family_names = list(families)
    if len(distances) != len(family_names):
        raise ValueError(
            f"Got {len(distances)} distance arrays for {len(family_names)} "
            "families: pass one array per family.")
    # zip(..., strict=True) pairs the lists entry by entry and raises if their lengths differ
    for family, family_distances in zip(family_names, distances, strict=True):
        if family_distances.shape != (n_candidates, len(seeds)):
            raise ValueError(
                f"{family}: distances have shape {family_distances.shape}, "
                f"expected ({n_candidates}, {len(seeds)}) = "
                "(candidates, eligible points).")
        if (not np.all(np.isfinite(family_distances))
                or np.any(family_distances < 0)):
            raise ValueError(
                f"{family}: distances must be finite and nonnegative; "
                "repair the saved native trial results.")
    if finer_passes.shape != (n_candidates,):
        raise ValueError(
            f"finer_passes has shape {finer_passes.shape}, expected "
            f"({n_candidates},): one flag per candidate.")
    for setting in candidates:
        if len(setting) != len(floor):
            raise ValueError(
                f"Native setting {setting} has {len(setting)} values but the "
                f"floor {floor} has {len(floor)}: both follow the same keys.")

    # step 1: eligible = passes against the finer reference and reaches
    # the floor in every control
    eligible = np.zeros(n_candidates, dtype=bool)
    for row in range(n_candidates):
        at_least_floor = _native_at_least_floor(
            setting=candidates[row],
            floor=floor,
        )
        eligible[row] = bool(finer_passes[row]) and at_least_floor
    if not np.any(eligible):
        raise RuntimeError(
            "No candidate both passes the check against the finer reference "
            f"and reaches the MCMC floor {_native_setting_text(setting=floor)}: "
            "the measured errors cannot choose a setting. Add stricter "
            "candidates and rerun the check.")

    order = _native_selection_order(candidates=candidates)

    # step 2: an eligible row passes when every family stays below the
    # tolerance at every eligible point
    passes = np.zeros(n_candidates, dtype=bool)
    for row in range(n_candidates):
        if not eligible[row]:
            continue
        row_passes = True
        for family_distances in distances:
            if not np.all(family_distances[row] < tolerance):
                row_passes = False
        passes[row] = row_passes

    # step 3: the first passing row in the cost order
    for row in order:
        if passes[row]:
            return order, passes, eligible, row, []

    # step 4: no row passes; postprocessing must bring down the largest
    # error. Score each eligible row by the pair (largest Delta chi^2 over every
    # eligible point of every family, largest per-family median) and keep
    # the smallest pair: the median only breaks a tie of the largest values
    chosen = None
    best_score = None
    for row in order:
        if not eligible[row]:
            continue
        largest = None
        median = None
        for family_distances in distances:
            family_largest = float(np.max(family_distances[row]))
            family_median = float(np.median(family_distances[row]))
            if largest is None or family_largest > largest:
                largest = family_largest
            if median is None or family_median > median:
                median = family_median
        # tuples compare entry by entry; a strict comparison keeps the
        # earlier row of the order on a full tie
        if best_score is None or (largest, median) < best_score:
            best_score = (largest, median)
            chosen = row

    warning_lines = [
        f"WARNING: no candidate has delta chi2 < {tolerance:g} at every "
        "eligible point of every likelihood; chosen "
        f"{_native_setting_text(setting=candidates[chosen])}, the smallest "
        f"largest delta chi2 over every likelihood ({best_score[0]:.4g}; "
        f"largest-per-likelihood median {best_score[1]:.4g})",
    ]
    # zip(..., strict=True) pairs the lists entry by entry and raises if their lengths differ
    for family, family_distances in zip(family_names, distances, strict=True):
        failures = []
        for column in range(len(seeds)):
            value = family_distances[chosen, column]
            if value >= tolerance:
                failures.append(f"seed {seeds[column]} ({value:.4g})")
        if failures:
            warning_lines.append(
                f"WARNING {family}: delta chi2 >= {tolerance:g} at "
                + ", ".join(failures))
        else:
            warning_lines.append(
                f"WARNING {family}: delta chi2 < {tolerance:g} at every "
                "eligible point")
    return order, passes, eligible, chosen, warning_lines


def _native_array_digest(array):
    """Fingerprint an array's dtype, shape and bytes with SHA-256.

    The digest changes when any bit of the contiguous data changes, so
    saved trial records can prove two runs scored identical vectors.
    """
    import hashlib
    import numpy as np

    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(contiguous.dtype.str.encode("ascii"))
    digest.update(str(contiguous.shape).encode("ascii"))
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _native_trial_jobs(
    families,  # family names in record order
    settings,  # reference, candidates and optional finer reference
    size,  # MPI ranks
    npoints,  # changing points in one trial
    stored_finer=None,  # finer entries already available for reuse
    shared_rows=None,  # optional output: tail ranges owned by each family and rank
):
    """Assign the longest predicted trials first to the least loaded rank.

    Use whole-trial costs including the common CAMB work. On Puma, the
    25-point LSST Y1 trials took about 60 s before the extra integration
    work. The rounded costs below are per level-7 grid of each probe.
    These weights only assign ranks. They never enter the accuracy test.

    Return rank-to-row ranges per task. With shared_rows and more than ten
    points, each task owns its timed prefix; the output mapping gives each
    family one contiguous tail range per rank. A stored finer reference owns
    its complete range in the task mapping. The first ten changing points
    stay on one rank to preserve the timing calculation.

    Arguments:
      families     = family names in record order.
      settings     = ordered integration settings, ending in a finer reference.
      size         = number of MPI ranks, positive integer.
      npoints      = number of changing cosmologies in each trial.
      stored_finer = optional cached finer references by family.
      shared_rows  = optional mutable mapping filled with family tail ranges.
    Returns:
      List of task mappings from rank to half-open point range. The optional
      shared_rows mapping is filled in place with family/rank tail ranges.
    """
    costs = []
    for family in families:
        probe, _, ia = family.rpartition("_")
        if probe not in ("shear", "2x2pt", "3x2pt") or ia not in ("nla", "tatt"):
            # No timing model for other probe combinations.
            if shared_rows is None or npoints <= 10:
                return [{index % size: (0, npoints)}
                        for index in range(len(families) * len(settings))]
            costs.extend([60.] * len(settings))
            continue
        shear_cost = 18 if "tatt" == ia else 10
        galaxy_cost = 140 if "tatt" == ia else 90
        for index, setting in enumerate(settings):
            if (index == len(settings) - 1 and stored_finer is not None
                    and stored_finer.get(family) is not None):
                # A cache hit still builds the model to verify its precision.
                costs.append(1.)
                continue
            galaxy, shear = _native_node_counts(setting=setting)
            cost = 60.
            if "2x2pt" != probe:
                cost += shear_cost * shear / NATIVE_SHEAR_NODES[-1]
            if "shear" != probe:
                cost += galaxy_cost * galaxy / (NATIVE_GGL_NODES[-1]
                                               + NATIVE_CLUSTERING_NODES[-1])
            costs.append(cost)

    if shared_rows is not None and npoints > 10:
        loads = [0.] * size
        jobs = [{} for _ in costs]
        tail_counts = {}
        parts = []
        setting_count = len(settings)
        for family_index, family in enumerate(families):
            tail_counts[family] = [0] * size
            tail_cost = 60.
            cached_finer = (stored_finer is not None
                            and stored_finer.get(family) is not None)
            for setting_index in range(setting_count):
                task = family_index * setting_count + setting_index
                if cached_finer and setting_index == setting_count - 1:
                    # Cached vectors still need one owner for their model check.
                    parts.append((1., task, family))
                    continue
                cost = costs[task]
                # One warm-up and ten changing points belong to the timed trial.
                parts.append(((10 + 1) * cost, task, family))
                if cost > 60.:
                    tail_cost += cost - 60.
            # Every tail cosmology is indivisible across its active settings.
            for point_index in range(10, npoints):
                parts.append((tail_cost, None, family))

        for weight, task, family in sorted(parts, key=lambda part: -part[0]):
            rank = min(range(size), key=loads.__getitem__)
            if task is None:
                tail_counts[family][rank] += 1
            else:
                family_index, setting_index = divmod(task, setting_count)
                cached_finer = (stored_finer is not None
                                and stored_finer.get(family) is not None
                                and setting_index == setting_count - 1)
                stop = npoints if cached_finer else 10
                jobs[task][rank] = (0, stop)
            loads[rank] += weight

        for family in families:
            ranges = {}
            start = 10
            for rank, count in enumerate(tail_counts[family]):
                if 0 == count:
                    continue
                stop = start + count
                ranges[rank] = (start, stop)
                start = stop
            shared_rows[family] = ranges
        return jobs

    # A second model needs its own warm-up. Split only trials that take
    # at least twice a basic trial and half the average work of a rank.
    # The first ten changing points must stay together for the timing.
    threshold = max(120., sum(costs) / (2 * size))
    parts = []
    for task, cost in enumerate(costs):
        stop = npoints
        if size > 1 and npoints > 10 and cost >= threshold:
            stop = max(10, (npoints + 1) // 2)
            parts.append((cost * (npoints - stop + 1), task, stop, npoints))
        parts.append((cost * (stop + 1), task, 0, stop))

    loads = [0.] * size
    jobs = [{} for _ in costs]
    for weight, task, start, stop in sorted(parts, key=lambda part: -part[0]):
        available = (rank for rank in range(size) if rank not in jobs[task])
        rank = min(available, key=loads.__getitem__)
        jobs[task][rank] = (start, stop)
        loads[rank] += weight
    return jobs


def _merge_native_parts(
    gathered,  # each rank's local trial records
    jobs,  # expected ranges for each rank in each trial
    points,  # original ordered (seed, point) pairs
    families,  # model names in record order
    settings,  # reference, candidates and optional finer reference
    stored_finer=None,  # cached finer references, with no live CAMB grids
    shared_rows=None,  # additional point ranges evaluated across settings
):
    """Reassemble vectors in point order and keep one timing per trial."""
    import numpy as np

    # A rank can own both a timed and an untimed range of the same trial.
    # Identify each part by rank and starting row.
    parts = [{} for _ in jobs]
    for rank, records in enumerate(gathered):
        for record in records:
            task = record["task"]
            key = (rank, record["start"])
            if not 0 <= task < len(jobs) or key in parts[task]:
                raise RuntimeError("Unexpected or duplicate native MPI partition.")
            parts[task][key] = record

    merged = []
    names = list(families)
    for task, records in enumerate(parts):
        family_index, index = divmod(task, len(settings))
        family = names[family_index]
        cached = (index == len(settings) - 1 and stored_finer is not None
                  and stored_finer.get(family) is not None)
        expected = {}
        for rank, (start, stop) in jobs[task].items():
            expected[rank, start] = stop
        if shared_rows and not cached:
            for rank, (start, stop) in shared_rows[family].items():
                expected[rank, start] = stop
        if not records or records.keys() != expected.keys():
            raise RuntimeError("Incomplete native MPI partitions.")
        for owner, part in records.items():
            if expected[owner] != part["stop"]:
                raise RuntimeError("Unexpected native MPI partition endpoint.")
        ordered = sorted(records.values(), key=lambda part: part["start"])
        first = ordered[0]
        grids = {}
        offset = 0
        for part in ordered:
            start, stop = part["start"], part["stop"]
            values = part["vectors"]
            if (start != offset or not start < stop <= len(points)
                    or values.ndim != 2 or values.shape[0] != stop - start
                    or values.shape[1:] != first["vectors"].shape[1:]):
                raise RuntimeError("Invalid native MPI vector range or shape.")
            if (part["family"] != family or part["setting_index"] != index
                    or part["precision_digest"] != first["precision_digest"]
                    or part["controls"] != first["controls"]):
                raise RuntimeError("Native MPI partition settings or precision differ.")
            if (start == 0) != (part["seconds"] is not None):
                raise RuntimeError("Expected only one native timing at the first point.")
            if (start == 0 and index == 0) != (part["precision"] is not None):
                raise RuntimeError("Expected one native precision matrix per family.")
            # A cache hit reuses the full array and computes no power spectra.
            digests = part["grid_digests"]
            if cached:
                if digests or len(ordered) != 1:
                    raise RuntimeError("Unexpected cached native MPI partition.")
            else:
                seeds = {seed for seed, _ in points[start:stop]}
                if grids.keys() & digests.keys() or {key[0] for key in digests} != seeds:
                    raise RuntimeError("Missing or duplicate native CAMB grids.")
                grids.update(digests)
            offset = stop
        if offset != len(points):
            raise RuntimeError("Incomplete native MPI point coverage.")
        if len(ordered) > 1:
            first = dict(first, vectors=np.concatenate([part["vectors"] for part in ordered]),
                         grid_digests=grids, stop=offset)
        merged.append(first)
    return merged


def _native_mpi_trials(
    u,  # project inputs
    families,  # ordered probe and intrinsic-alignment choices
    settings,  # reference, candidates, and optional finer reference
    points,  # identical named coordinates on every rank
    comm,  # independent MPI communicator or None for serial execution
    expected_threads=int(NATIVE_TIMING_THREADS),  # fixed team size for each trial
    keys=NATIVE_KEYS,  # integration controls in every setting
    inputs_factory=None,  # optional project factory for live survey inputs
    stored_finer=None,  # {family: reference_store entry or None} of the last setting
    reuse_camb=False,  # share CAMB across settings after the timing rows
):
    """Run the native trials of every family and setting over MPI ranks.

    Task IDs retain family and setting order. _native_trial_jobs balances
    their estimated costs across ranks. With
    stored_finer, the last setting of a family (the finer reference) that
    has a stored entry is not evaluated: _native_trial checks the entry
    against the model and returns its vectors.

    Returns:
      on rank 0, _collect_native_mpi_trials of every task; None elsewhere.
    """
    import time
    import numpy as np
    from .freeze import _read_freeze_source

    shared_rows = {} if reuse_camb else None
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    total_tasks = len(families) * len(settings)
    jobs = _native_trial_jobs(
        families=families,
        settings=settings,
        size=size,
        npoints=len(points),
        stored_finer=stored_finer,
        shared_rows=shared_rows,
    )
    report_progress = "COCOA_TEST_RUN" in os.environ
    if report_progress and 0 == rank:
        print(
            f"NATIVE_PLAN {len(points)} {total_tasks} {' '.join(families)}",
            flush=True,
        )
    work_seconds = 0.
    local = []
    for column, (family, config) in enumerate(families.items()):
        source = _read_freeze_source(
            project_dir=os.path.dirname(u.TESTS_DIR),
            source=u.EXAMPLES[config["example"]]["provenance"],
        )
        offset = column * len(settings)
        cached = None if stored_finer is None else stored_finer.get(family)
        ranges = shared_rows.get(family, {}) if shared_rows else {}
        # A timed job holds one setting. Each additional range holds one
        # set of cosmologies and all the settings still needing predictions.
        batches = []
        for index in range(len(settings)):
            owners = jobs[offset + index]
            if rank in owners:
                batches.append((owners[rank], [index]))
        if rank in ranges:
            count = len(settings) - int(cached is not None)
            batches.append((ranges[rank], list(range(count))))

        for (start, stop), indices in batches:
            began = time.perf_counter()
            events = []
            for index in indices:
                task = offset + index
                parts = len(jobs[task])
                if cached is None or index != len(settings) - 1:
                    parts += len(ranges)
                events.append(f"{task} {total_tasks} {start} {parts}")
            if report_progress:
                for event in events:
                    print(f"NATIVE_START {event}", flush=True)

            # Use the cheapest quadrature for the ordinary call and the
            # restoration check. The reference remains first in the records.
            first = indices[0]
            sweep = None
            if 1 < len(indices):
                first = settings.index((0, 1, 1, 1))
                sweep = {}
                for index in indices:
                    if index != first:
                        sweep[settings[index]] = []
            stored = cached if first == len(settings) - 1 else None
            grids = {}
            controls = {}
            (
                vectors,
                elapsed,
                precision,
            ) = _native_trial(
                u=u,
                config=config,
                expected_camb=source["theory"]["camb"]["extra_args"],
                family=family,
                setting=settings[first],
                points=points[start:stop],
                timing_count=min(10, len(points)) if 0 == start else 0,
                report=0 == start,
                stored_grids=grids,
                expected_precision=None,
                projection_controls=controls,
                expected_threads=expected_threads,
                keys=keys,
                inputs=inputs_factory(config) if inputs_factory else None,
                stored=stored,
                sweep=sweep,
            )
            grid_digests = {}
            for key, arrays in grids.items():
                grid_digests[key] = [_native_array_digest(array) for array in arrays]
            precision_digest = _native_array_digest(precision)
            for index in indices:
                values = vectors
                if index != first:
                    values = np.array(sweep[settings[index]])
                local.append({
                    "task": offset + index,
                    "start": start,
                    "stop": stop,
                    "family": family,
                    "setting_index": index,
                    "vectors": values,
                    "seconds": elapsed,
                    "precision": precision if 0 == index and 0 == start else None,
                    "precision_digest": precision_digest,
                    "grid_digests": grid_digests,
                    "controls": controls,
                })
            if report_progress:
                for event in events:
                    print(f"NATIVE_FINISH {event}", flush=True)
            del grids
            work_seconds += time.perf_counter() - began
    # Stop the clock before the gather. The test duration includes time
    # waiting for other ranks and cannot reveal the actual distribution.
    print(f"MPI work for native rank {rank}: {work_seconds:.3f} s before gather, "
          f"{len(local)} assignments", flush=True)
    gathered = [local] if comm is None else comm.gather(local, root=0)
    if 0 != rank:
        return None
    merged = _merge_native_parts(
        gathered=gathered,
        jobs=jobs,
        points=points,
        families=families,
        settings=settings,
        stored_finer=stored_finer,
        shared_rows=shared_rows,
    )
    return _collect_native_mpi_trials(
        gathered=[merged],
        families=families,
        settings=settings,
    )


def _collect_native_mpi_trials(
    gathered,  # trial records grouped by MPI rank
    families,  # requested family order
    settings,  # requested setting order within each family
):
    """Merge the ranks' trial records back into the requested order.

    Each record carries the task index it was assigned; the merge
    refuses a duplicate or missing index, so a lost rank cannot produce
    a silently incomplete comparison.

    Returns:
      {family: {setting: record}} in the requested orders.
    """
    ordered = {}
    for records in gathered:
        for record in records:
            task_index = record["task"]
            if task_index in ordered:
                raise RuntimeError("Duplicate native MPI trial.")
            ordered[task_index] = record
    if sorted(ordered) != list(range(len(families) * len(settings))):
        raise RuntimeError("Incomplete native MPI trial collection.")
    results = {}
    task = 0
    for family in families:
        means = []
        times = []
        reference = ordered[task]
        for setting_index in range(len(settings)):
            record = ordered[task]
            if family != record["family"] or setting_index != record["setting_index"]:
                raise RuntimeError("Native MPI trial order differs from the requested scan.")
            for key in ("precision_digest", "grid_digests", "controls"):
                # a stored trial evaluated no point, so it has no CAMB grids
                if "grid_digests" == key and not record[key]:
                    continue
                if record[key] != reference[key]:
                    raise RuntimeError(f"{family}: native MPI precision, CAMB grids or controls differ.")
            means.append(record["vectors"])
            times.append(record["seconds"])
            task += 1
        results[family] = (means, times, reference["precision"], reference["controls"])
    return results


def _native_scan_finer_store(
    u,  # project inputs and survey interface
    families,  # example, IA flag and label for each survey probe
    finer_setting,  # the finer reference quadrature
    points,  # the (seed, point) pairs of the scan
    keys,  # native controls of every setting
    inputs_factory,  # optional project factory for live survey inputs
    producer,  # project script that runs the scan
    recompute,  # True computes every finer reference again
):
    """Open the reference store and look up the finer reference of each family.

    Run it on one process (MPI rank 0): opening the store hashes the
    computation sources, and only this process writes entries. A stored
    entry computed with other sources gets its row check here
    (_checked_native_entry), so the trials see only checked entries.

    Arguments:
      u, families, keys, inputs_factory = as in native_integration_suite.
      finer_setting = the finer reference quadrature.
      points        = the (seed, point) pairs the scan evaluates.
      producer      = path of the project script, recorded in the manifest.
      recompute     = True turns every lookup into a miss.

    Returns:
      (store, keys_by_family, entries_by_family): the store context, the
      key of each family's finer reference and its stored entry (None
      when it is evaluated in this run).
    """
    # Finer references are keyed per family because probe combinations use different
    # masks and point banks.
    from . import reference_store
    from .freeze import _read_freeze_source

    store = reference_store.open_store(
        tests_dir=u.TESTS_DIR,
        producer=producer,
        recompute=recompute,
    )
    keys_by_family = {}
    entries_by_family = {}
    # Each family gets its own resolved key and source check before reuse.
    for family in families:
        config = families[family]
        source = _read_freeze_source(
            project_dir=os.path.dirname(u.TESTS_DIR),
            source=u.EXAMPLES[config["example"]]["provenance"],
        )
        inputs = None
        if inputs_factory is not None:
            inputs = inputs_factory(config)
        key = _native_reference_key(
            store=store,
            u=u,
            config=config,
            expected_camb=source["theory"]["camb"]["extra_args"],
            family=family,
            setting=finer_setting,
            points=points,
            inputs=inputs,
            keys=keys,
        )
        keys_by_family[family] = key
        entry = reference_store.lookup(
            context=store,
            key=key,
            check=True,
        )
        print(f"  {family} finer {finer_setting}: reference store: {key['reason']}",
              flush=True)
        entries_by_family[family] = _checked_native_entry(
            store=store,
            key=key,
            entry=entry,
            setting=finer_setting,
            common={
                "u": u,
                "config": config,
                "expected_camb": source["theory"]["camb"]["extra_args"],
                "family": family,
                "points": points,
                "stored_grids": {},
                "inputs": inputs,
                "keys": keys,
            },
        )
    return store, keys_by_family, entries_by_family


def _print_native_candidates(
    keys,  # integration controls in their recorded order
    families,  # likelihood names in column order
    candidates,  # one setting per row
    largest,  # maximum prediction distance per candidate and family
    total,  # sum over families of mean evaluation times in seconds
    eligible,  # reaches the MCMC floor and passes the finer comparison
    passes,  # eligible and below the limit at the eligible points
    chosen,  # row selected for postprocessing
    tolerance,  # strict prediction-distance limit
):
    """Show the broad-point comparison in the same order as the saved table."""

    # Column headings reflect the candidate controls selected for this run.
    headings = ["Level"]
    for key in keys[1:]:
        headings.append(key.removeprefix("integration_accuracy_"))
    controls = " ".join(f"{name:>3}" for name in headings)

    # Group columns by probe and model before printing candidate rows.
    probes = ""
    models = ""
    for family in families:
        probe, _, model = family.rpartition("_")
        probe = probe.replace("x", "×")
        probes += f" {probe:>8}"
        models += f" {model.upper():>8}"

    # State the broad-point limit and eligibility rule above the table.
    print(f"  Largest Δχ² over eligible broad points per model (limit {tolerance:g})")
    print("  ss = shear, gs = galaxy–shear, gg = clustering. Time sums the model means.")
    print("  Eligible settings meet the MCMC minimum and pass the finer-grid check.")
    print(f"  {'':{len(controls)}}{probes}   Total")
    print(f"  {controls}{models}     [s] Eligible  Pass")

    # Each row reports its score and timing alongside whether it may be chosen.
    for row, setting in enumerate(candidates):
        fields = f"{setting[0]:>5g}"
        for multiplier in setting[1:]:
            fields += f" {multiplier:>3g}"
        for distance in largest[row]:
            fields += f" {_native_summary_score(distance, tolerance):>8}"
        allowed = "yes" if eligible[row] else "no"
        passed = "yes" if passes[row] else "no"
        marker = "  ← selected" if row == chosen else ""
        print(f"  {fields}  {total[row]:>7.3f} {allowed:>8} {passed:>5}{marker}")


def _print_native_broad_summary(
    families,  # ordered names of the likelihood models
    distances,  # per-model arrays (candidate, eligible broad point)
    chosen,  # selected candidate row
    selected,  # selected native controls in keys order
    keys,  # names of the native controls
    tolerance,  # strict per-point delta chi2 limit
):
    """Print the selected postprocessing controls and broad-point accuracy.

    Arguments:
      families  = model names, in the order of distances.
      distances = candidate-to-reference delta chi2 at eligible broad points.
      chosen    = selected row in each distance array.
      selected  = selected integration controls, in keys order.
      keys      = names of those integration controls.
      tolerance = strict per-point delta chi2 limit.

    Side effects:
      Prints the selected setting and its per-model broad-point results.
    """
    # The broad summary reports the largest point error for each family so the selected
    # postprocessing setting is auditable.
    import numpy as np

    key_width = 0
    for key in keys:
        key_width = max(key_width, len(key))
    print("  Selected postprocessing setting")
    for key, value in zip(keys, selected, strict=True):
        print(f"    {key:<{key_width}}  {float(value):g}")

    checked = 0
    passed = 0
    model_width = len("Model (points)")
    model_rows = []
    for column, family in enumerate(families):
        row_scores = distances[column][chosen]
        count = len(row_scores)
        checked += count
        family_passed = int(np.count_nonzero(row_scores < tolerance))
        passed += family_passed
        name = f"{family} ({count})"
        model_width = max(model_width, len(name))
        largest = float(np.max(row_scores))
        result = "PASS" if family_passed == count else "FAIL"
        model_rows.append((name, _native_summary_score(largest, tolerance), result))

    print(f"\nBroad native accuracy    {checked} checked, {passed} passed, "
          f"{checked - passed} failed")
    print(f"  Require Δχ² < {tolerance:g} against the reference at each eligible broad point.")
    print(f"  {'Model (points)':<{model_width}}  {'largest Δχ²':>12}  Result")
    for name, largest, result in model_rows:
        print(f"  {name:<{model_width}}  {largest:>12}  {result}")


def native_integration_suite(
    u,  # project inputs and survey interface
    survey,  # name printed in results
    families,  # example, IA flag and label for each survey probe
    select_points,  # project function returning broad (seed, parameter dictionary) pairs
    candidates=NATIVE_CANDIDATES,  # controls compared on the broad stress sample
    reference_setting=NATIVE_REFERENCE,  # nominal quadrature for the accuracy and time plots
    finer_setting=None,  # separate quadrature used to validate the nominal reference
    excluded_seed=None,  # named extreme stress point, still measured and included in timing
    keys=NATIVE_KEYS,  # global level and probe-specific integration controls
    class_yamls=NATIVE_CLASS_YAMLS,  # likelihood defaults to print after the scan
    inputs_factory=None,  # optional project factory for live survey inputs
    reference_producer=None,  # project script that uses the reference store, or None
    reuse_camb=False,  # share a point's CAMB predictions after the timed rows
):
    """Build the project's native projection quadrature check.

    Arguments:
      u                  = project configuration, stored survey inputs and native interface.
      survey             = survey name printed in the measured tables.
      families           = probe labels mapped to example keys and IA model choices.
      select_points      = callable returning full-coordinate broad-prior points.
      inputs_factory     = optional callable returning (resolved info, warm-up point).

      candidates         = quadrature settings to compare on those points.
      reference_setting  = quadrature used for the plotted distances and runtimes.
      finer_setting      = optional independent refinement. The check stops when the two
                           references disagree; a candidate is eligible for the postprocessing
                           choice only when it also passes against it.
      excluded_seed      = optional seed to retain in the raw scores and timing only.
      keys               = one control name per value in every setting tuple.
      reuse_camb         = vary quadrature on the same CAMB prediction after the ten timing rows
                           of a frozen real-space model.

      class_yamls        = likelihood class defaults to report.
      reference_producer = path of the project script that runs the scan. When given (and
                           finer_setting too), the finer reference of each family is reused from
                           the project's reference store when its key matches and written into it
                           otherwise; the class attribute recompute_references = True computes it
                           again. The reference itself is always evaluated: its time is the unit
                           of the time axis of the figure. None uses no store (default: None).

    Returns:
      A unittest class that writes broad-prior distances and timings and
      chooses the postprocessing setting (_native_postprocessing_choice).
      Large finite distances give a warning, not a failure. Invalid model
      evaluations, mismatched physical inputs, inconsistent scored vectors
      and a reference that moves under refinement fail.
    """
    if reuse_camb:
        if (keys != NATIVE_KEYS or inputs_factory is not None
                or (0, 1, 1, 1) not in candidates):
            raise ValueError(
                "CAMB reuse requires frozen models, the four native controls "
                "and the level 0 unit candidate. Check the scan configuration."
            )
    if reference_setting in candidates or finer_setting in candidates:
        raise ValueError("A reference quadrature cannot also be a candidate.")
    if finer_setting == reference_setting:
        raise ValueError("The two reference quadratures must differ.")
    if len(keys) != len(set(keys)) or not keys or keys[0] != "integration_accuracy":
        raise ValueError("Native integration controls need distinct keys and a global level.")
    # every setting to check: the candidates, the reference and, when given,
    # the finer reference
    all_settings = list(candidates)
    all_settings.append(reference_setting)
    if finer_setting:
        all_settings.append(finer_setting)
    for setting in all_settings:
        if len(setting) != len(keys):
            raise ValueError(f"Native setting {setting} has {len(setting)} values for {len(keys)} keys.")
    default_directory = os.path.join(os.path.dirname(u.TESTS_DIR), "chains", "native_integration")

    class TestNativeIntegrationAccuracy(unittest.TestCase):
        """Measure broad-prior errors and settings suitable for postprocessing.

        The check holds CAMB fixed and compares, at broad points away from the
        fiducial, every candidate with the supplied reference on the
        requested likelihood families. Each distance is

            Delta chi^2 = delta^T C^-1 delta,

        with delta the candidate vector minus the reference vector and C^-1
        the masked inverse covariance of that likelihood: the chi^2 a model with
        the candidate setting would score against data generated with the
        reference.

        A candidate passes when Delta chi^2 < 0.2 at every eligible point of every
        likelihood. The postprocessing setting is the first passing
        candidate in a fixed cost order, fewest galaxy-rule Gauss-Legendre
        nodes first, then fewest shear-rule nodes (_native_selection_order).
        When no candidate passes, the smallest largest Delta chi^2 over every
        likelihood is chosen (ties: the smaller largest-per-likelihood
        median, then the earlier candidate) and the table records a warning. Timings are recorded
        for information only. Ordinary defaults are validated separately on
        focused cosmology and nuisance points.
        """

        native_output = None
        recompute_references = False

        def test_native_integration_accuracy(self):
            """Report numerical errors without imposing tail settings on chains."""
            if self.native_output is None and "1" != os.environ.get(NATIVE_SCAN_FLAG):
                self.skipTest(
                    f"the native integration scan takes hours: set {NATIVE_SCAN_FLAG}=1, "
                    "or run the project script's --native-mpi")
            launched_ranks = 1
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
                launched_ranks = max(launched_ranks, int(os.environ.get(key, "1")))
            if 1 < launched_ranks and "1" != os.environ.get("COCOA_NATIVE_MPI"):
                raise RuntimeError("Native MPI launch requires --native-mpi or COCOA_NATIVE_MPI=1.")
            import numpy as np
            from .figures import plot_native_integration
            from .freeze import _read_freeze_source

            u.require_cocoa_environment()
            u.verify_frozen()
            # the loosest setting the choice may return: key by key, the
            # largest MCMC control of the tested configurations; read before
            # any trial so a configuration without pinned controls stops
            # the check at once
            mcmc_floor = _native_mcmc_floor(
                u=u,
                families=families,
                keys=keys,
                inputs_factory=inputs_factory,
            )
            # stop before any trial when no candidate reaches the floor
            reachable = False
            for setting in candidates:
                if _native_at_least_floor(setting=setting, floor=mcmc_floor):
                    reachable = True
            if not reachable:
                raise RuntimeError(
                    "No native candidate reaches the MCMC floor "
                    f"{_native_setting_text(setting=mcmc_floor)}: add a candidate "
                    "at least as strict as the MCMC setting.")
            comm = None
            if "1" == os.environ.get("COCOA_NATIVE_MPI"):
                if "1" != os.environ.get("COBAYA_NOMPI"):
                    raise RuntimeError("Native MPI requires COBAYA_NOMPI=1 before Python starts.")
                from mpi4py import MPI

                comm = MPI.COMM_WORLD
                if 2 > comm.Get_size():
                    raise RuntimeError("Native MPI requires at least two MPI ranks.")
            directory = default_directory
            if self.native_output is not None:
                directory = os.path.abspath(self.native_output)
            settings = (reference_setting, *candidates)
            if finer_setting is not None:
                settings = (*settings, finer_setting)
            points = None
            mpi_results = None
            # the store of the finer references, opened by rank 0 only
            store = None
            finer_keys = {}
            finer_entries = {}
            use_store = reference_producer is not None and finer_setting is not None
            try:
                if comm is None or 0 == comm.Get_rank():
                    if self.native_output is not None:
                        os.makedirs(directory, exist_ok=False)
                    points = select_points()
                    if use_store:
                        (
                            store,
                            finer_keys,
                            finer_entries,
                        ) = _native_scan_finer_store(
                            u=u,
                            families=families,
                            finer_setting=finer_setting,
                            points=points,
                            keys=keys,
                            inputs_factory=inputs_factory,
                            producer=reference_producer,
                            recompute=self.recompute_references,
                        )
                if comm is not None:
                    directory = comm.bcast(directory, root=0)
                    points = comm.bcast(points, root=0)
                    finer_entries = comm.bcast(finer_entries, root=0)
                if comm is not None or reuse_camb:
                    mpi_results = _native_mpi_trials(
                        u=u,
                        families=families,
                        settings=settings,
                        points=points,
                        comm=comm,
                        expected_threads=int(u.REQUIRED_OMP_THREADS),
                        keys=keys,
                        inputs_factory=inputs_factory,
                        stored_finer=finer_entries if use_store else None,
                        reuse_camb=reuse_camb,
                    )
            except BaseException:
                if comm is not None:
                    import traceback

                    traceback.print_exc()
                    comm.Abort(1)
                raise
            if comm is not None and 0 != comm.Get_rank():
                return
            os.makedirs(directory, exist_ok=True)
            seeds = [seed for seed, point in points]
            if excluded_seed is not None and seeds.count(excluded_seed) != 1:
                raise ValueError(f"Expected one measured point with excluded seed {excluded_seed}.")
            eligible = np.array([seed != excluded_seed for seed in seeds])
            coverage_note = "" if excluded_seed is None else (
                f"excluded seed {excluded_seed}: retained raw stress point; omitted from accuracy maxima and selection only\n"
            )

            n_families = len(families)
            n_candidates = len(candidates)
            largest = np.zeros((n_candidates, n_families))
            seconds = np.zeros((n_candidates, n_families))
            reference_seconds = []
            # (family, largest eligible delta chi2 of the reference against
            # the finer reference): the record states the reference's own
            # convergence
            reference_drift = []
            # inputs of the postprocessing choice: the Delta chi^2 of every
            # candidate at the eligible points of each family, the seeds of
            # those points, and the two checks against the finer reference
            eligible_distances = []
            eligible_seeds = []
            for seed, is_eligible in zip(seeds, eligible, strict=True):
                if is_eligible:
                    eligible_seeds.append(seed)
            finer_passes = np.ones(n_candidates, dtype=bool)
            reference_stable = True
            for column, family in enumerate(families):
                example = families[family]["example"]
                source = _read_freeze_source(
                    project_dir=os.path.dirname(u.TESTS_DIR),
                    source=u.EXAMPLES[example]["provenance"],
                )
                expected_camb = source["theory"]["camb"]["extra_args"]
                stored_grids = {}
                projection_controls = {}
                # Each model starts from the same fiducial. Its timer covers the
                # same first ten changing cosmology and nuisance points.
                settings = (reference_setting, *candidates)
                if finer_setting is not None:
                    settings = (*settings, finer_setting)
                means = []
                times = []
                precision = None
                if mpi_results is not None:
                    means, times, precision, projection_controls = mpi_results[family]
                else:
                    for index, setting in enumerate(settings):
                        # the finer reference (the last setting) may come
                        # from the store
                        stored = None
                        if use_store and len(settings) - 1 == index:
                            stored = finer_entries.get(family)
                        vectors, elapsed, precision = _native_trial(
                            u=u,
                            config=families[family],
                            expected_camb=expected_camb,
                            family=family,
                            setting=setting,
                            points=points,
                            timing_count=min(10, len(points)),
                            stored_grids=stored_grids,
                            expected_precision=precision,
                            projection_controls=projection_controls,
                            expected_threads=int(u.REQUIRED_OMP_THREADS),
                            keys=keys,
                            inputs=None if inputs_factory is None else inputs_factory(families[family]),
                            stored=stored,
                        )
                        means.append(vectors)
                        times.append(elapsed)
                if use_store and finer_entries.get(family) is None:
                    # a finer reference evaluated in this run enters the store
                    from .reference_store import mask_from_precision, save

                    save(
                        context=store,
                        key=finer_keys[family],
                        vectors=means[-1],
                        precision=precision,
                        mask=mask_from_precision(precision=precision),
                    )

                reference_time = times[0]
                reference_seconds.append(reference_time)
                seconds[:, column] = times[1:n_candidates + 1]
                predictions = np.stack(means[1:n_candidates + 1])
                distances = _native_distances(predictions, means[0], precision)
                largest[:, column] = distances[:, eligible].max(axis=1)
                eligible_distances.append(distances[:, eligible])
                if finer_setting is not None:
                    finer_distances = _native_distances(predictions, means[-1], precision)
                    drift = _native_distances(means[0], means[-1], precision)
                    # a candidate is eligible only when it also passes
                    # against the finer reference at every eligible point
                    finer_passes &= np.all(finer_distances[:, eligible] < u.CHI2_TOLERANCE, axis=1)
                    # the reference must not move under refinement, or no
                    # distance to it measures a numerical error
                    if not np.all(drift[eligible] < u.CHI2_TOLERANCE):
                        reference_stable = False
                    print(f"  {family} reference refinement: largest eligible Δχ² {drift[eligible].max():.6g}",
                          flush=True)
                    reference_drift.append((family, float(drift[eligible].max())))
                    np.savez_compressed(
                        os.path.join(directory, f"native_reference_check_{family}.npz"),
                        seeds=seeds,
                        eligible=eligible,
                        settings=settings,
                        means=means,
                        seconds=times,
                        precision=precision,
                        delta_chi2=distances,
                        finer_delta_chi2=finer_distances,
                        reference_delta_chi2=drift,
                    )
                # save every measured distance before the pass rule, so a
                # failed run keeps its numbers
                _write_family_table(
                    u=u,
                    config=families[family],
                    directory=directory,
                    survey=survey,
                    family=family,
                    points=points,
                    distances=distances,
                    seconds=seconds[:, column],
                    reference_seconds=reference_time,
                    projection_controls=projection_controls,
                    candidates=candidates,
                    reference_setting=reference_setting,
                    coverage_note=coverage_note,
                    keys=keys,
                    source_label=("live Evaluate configuration" if inputs_factory
                                  else "frozen configuration"),
                )

            # Selection: the first eligible candidate of the node-count
            # order with Delta chi^2 < tolerance at every eligible point of every
            # family, or, when none passes, the eligible candidate with the
            # smallest largest Delta chi^2 (ties: the smaller largest-per-family
            # median, then the earlier candidate), with a warning. Eligible =
            # passes against the finer reference and reaches mcmc_floor. It
            # stops when the reference is unstable or no candidate is
            # eligible.
            (
                order,
                passes,
                candidate_eligible,
                chosen,
                warning_lines,
            ) = _native_postprocessing_choice(
                distances=eligible_distances,
                finer_passes=finer_passes,
                reference_stable=reference_stable,
                floor=mcmc_floor,
                tolerance=u.CHI2_TOLERANCE,
                candidates=candidates,
                families=list(families),
                seeds=eligible_seeds,
            )
            selected_flags = np.zeros(n_candidates)
            selected_flags[chosen] = 1.0
            # the summed time is reported, never used by the selection
            total = seconds.sum(axis=1)
            order_texts = []
            for row in order:
                order_texts.append(_native_setting_text(setting=candidates[row]))
            order_line = (
                "selection order, fewest galaxy-rule then shear-rule "
                "Gauss-Legendre nodes first: " + " ".join(order_texts)
            )

            _print_native_candidates(
                keys=keys,
                families=families,
                candidates=candidates,
                largest=largest,
                total=total,
                eligible=candidate_eligible,
                passes=passes,
                chosen=chosen,
                tolerance=u.CHI2_TOLERANCE,
            )
            print(f"  {order_line}", flush=True)
            print(
                "  MCMC floor of the postprocessing choice: "
                f"{_native_setting_text(setting=mcmc_floor)}",
                flush=True,
            )

            # the column names and the reference timings of the header, one
            # entry per likelihood
            reference_text = []
            maximum_columns = []
            time_columns = []
            for name, value in zip(
                families,
                reference_seconds,
                strict=True,
            ):
                reference_text.append(f"{name} {value:.6f}")
                maximum_columns.append(f"max_delta_chi2_{name}")
                time_columns.append(f"time_s_{name}")
            finer_note = ""
            if finer_setting is not None:
                finer_note = (
                    f"reference stability and candidate distances also checked against {finer_setting}; "
                    "the reference must agree with it and a candidate must pass "
                    "against it at every eligible point to be eligible\n"
                )
            header_lines = [
                f"{survey} native integration accuracy: candidates against the "
                f"reference {reference_setting} = {keys}",
            ]
            for note in (finer_note, coverage_note):
                if note:
                    header_lines.append(note.rstrip("\n"))
            for family, value in reference_drift:
                header_lines.append(
                    f"reference to finer, largest delta chi2: {family} {value:.6g}")
            if use_store:
                from .reference_store import usage_lines

                for line in usage_lines(context=store):
                    header_lines.append(line)
            header_lines.extend((
                f"largest delta chi2 over {int(eligible.sum())} eligible points of each likelihood; time = "
                "mean CosmoLike time per evaluation after one warm-up, "
                f"{_native_time_note(u)}",
                "reference time per evaluation [s]: " + " ".join(reference_text),
                "postprocessing choice: the first eligible candidate (finer check "
                "passed, no control below the MCMC floor) of the "
                f"selection order with delta chi2 < {u.CHI2_TOLERANCE:g} at every "
                "eligible point of every likelihood; if none passes, the eligible "
                "candidate with the smallest largest delta chi2 over every "
                "likelihood (ties: the smaller largest-per-likelihood median, then "
                "the earlier candidate), with a warning; times are for information "
                "only",
                order_line,
                "MCMC floor, the largest MCMC control of the tested likelihoods "
                f"(level as absolute value): {_native_setting_text(setting=mcmc_floor)}; "
                "a candidate below it in any control is not eligible; "
                "passes = eligible (finer check passed, no control below the "
                "MCMC floor) and delta chi2 < 0.2 at every eligible point",
            ))
            # the warning lines exist only when no candidate passes
            for line in warning_lines:
                header_lines.append(line)
            # column names: the controls, the largest distance and the time
            # of every family, then the summary columns
            heading_words = []
            for word in keys:
                heading_words.append(word)
            for word in maximum_columns:
                heading_words.append(word)
            for word in time_columns:
                heading_words.append(word)
            for word in ("time_s_total", "passes", "selected"):
                heading_words.append(word)
            header_lines.append(" ".join(heading_words))
            header = "\n".join(header_lines)
            summary = np.column_stack((
                np.array(candidates, dtype=float),
                largest,
                seconds,
                total,
                passes.astype(float),
                selected_flags,
            ))
            np.savetxt(
                fname=os.path.join(directory, "native_integration_selection.txt"),
                X=summary,
                header=header,
                fmt="%.6g",
            )
            plot_native_integration(
                directory=directory,
                families=families,
                n_candidates=len(candidates),
                tolerance=u.CHI2_TOLERANCE,
                keys=keys,
            )
            print(f"  wrote the tables and figure in {directory}", flush=True)

            for line in warning_lines:
                print(f"  {line}", flush=True)
            selected = candidates[chosen]
            print(
                f"  Postprocessing setting {dict(zip(keys, selected, strict=True))}",
                flush=True,
            )
            _print_native_broad_summary(
                families=families,
                distances=eligible_distances,
                chosen=chosen,
                selected=selected,
                keys=keys,
                tolerance=u.CHI2_TOLERANCE,
            )
            for name in class_yamls:
                shipped = _shipped_setting(u, name, keys=keys)
                print(
                    f"  likelihood/{name}: class defaults "
                    f"{dict(zip(keys, shipped, strict=True))}",
                    flush=True,
                )
            print(
                "  Example YAML overrides set the effective MCMC controls. "
                "The focused comparison tests those resolved controls.",
                flush=True,
            )

    return TestNativeIntegrationAccuracy


def _focused_native_inputs(
    u,  # survey test inputs and compiled interface
    family,  # probe and intrinsic-alignment label
    config,  # the family's example and IA prescription
    directory,  # folder containing the probe's Fisher benchmark and draws
    table_hash,  # SHA-256 pin of saved parameter names, values and seed, or file bytes
    table=None,  # LCDM native focused table (write_native_focused_table), or None
):
    """Verify the benchmark's joint Fisher draws and MCMC baseline settings.

    A project with a pin file pins the table by the digest of its payload
    (names, values, seed; common.focused_table_digest), not by its file
    bytes: the receipts inside the table (the benchmark digest, for
    example) may change while the points stay the same. A project that
    quotes the SHA-256 of the file bytes keeps working: either digest of
    the table on disk is accepted (two different SHA-256 inputs cannot
    give the same digest in practice).

    With table = None the points are directory/focused_nuisance_25.npz,
    drawn from the w0wa Fisher benchmark of the E5 check, and the trials
    build that benchmark model. With a table (a project's opt-in) the
    points and the model are the LCDM ones of _focused_native_table_inputs:
    the frozen example, as in the broad half of the native check;
    directory is not read.
    """
    import json
    from pathlib import Path
    from cobaya.yaml import yaml_load_file
    from .common import focused_table_digest
    import numpy as np

    if table is not None:
        return _focused_native_table_inputs(
            u=u,
            family=family,
            config=config,
            table=table,
            table_hash=table_hash,
        )
    u.require_cocoa_environment()
    directory = Path(directory)
    table = directory / "focused_nuisance_25.npz"
    pins = (focused_table_digest(table), u.sha256_of(table))
    assert table_hash in pins, f"Changed Fisher draws in {table}"
    info = yaml_load_file(str(directory / "benchmark.yaml"))
    warmup = info.pop("sampler")["evaluate"]["override"]
    info.pop("output", None)
    case = u.EXAMPLES[config["example"]]
    like = case["likelihood"]
    assert set(info["likelihood"]) == {like}
    assert set(info["theory"]) == {"camb"}
    block = info["likelihood"][like]
    assert 0 == block["use_emulator"] and 2 == block["non_linear_emul"]
    block["IA_model"] = int(config["tatt"])
    extra_key = "nla_extra_json"
    if config["tatt"]:
        extra_key = "tatt_extra_json"

    with np.load(table, allow_pickle=False) as saved:
        names = saved["names"].tolist()
        values = saved["values"]
        # proposal numbers of the shared focused draw (distinct row ids)
        indices = saved["proposal_indices"]
        extras = json.loads(saved[extra_key].item())
        # A Fisher row may omit sampled alignment amplitudes, or the benchmark
        # may fix them as Cobaya parameter values. Only sampled inputs go into
        # the point passed to logposterior.
        extra = {}
        for name, value in extras.items():
            if name in warmup:
                extra[name] = value
            else:
                parameter = info["params"][name]
                assert "value" in parameter and "prior" not in parameter, name
                parameter["value"] = value
        assert (25, len(names)) == values.shape
        assert 25 == len(set(indices))
        assert np.all(np.isfinite(values))
        assert not set(names).intersection(extra)
        assert set(warmup) == set(names).union(extra)
        # 13 rows inside the joint 68% Fisher region and 12 between 68% and
        # 95%; the reference folder holds the Fisher names, center and
        # bounded covariance that define the regions
        from .common import check_focused_groups, focused_radius2
        reference = json.loads((directory / "reference.json").read_text())
        fisher_columns = [names.index(name) for name in reference["names"]]
        check_focused_groups(
            radius2=focused_radius2(
                rows=values[:, fisher_columns],
                center=reference["center"],
                matrix=np.loadtxt(directory / "bounded_covariance.txt", ndmin=2),
                matrix_kind="covariance",
            ),
            dimension=len(reference["names"]),
            label=str(table),
        )
        focused = directory / "focused_25.txt"
        assert u.sha256_of(focused) == saved["original_E5_table_sha256"].item()
        with focused.open() as stream:
            coordinates = stream.readline().removeprefix("# ").split()
        columns = [names.index(name) for name in coordinates]
        np.testing.assert_array_equal(values[:, columns], np.loadtxt(focused))
        points = []
        for row_id, row in zip(indices, values, strict=True):
            point = dict(zip(names, row, strict=True))
            point.update(extra)
            points.append((int(row_id), point))
    warmup.update(extra)
    source, ordinary = _native_mcmc_controls(
        u=u,
        family=family,
        case=case,
        block=block,
        label="benchmark",
    )
    common = {
        "u": u,
        "config": config,
        "expected_camb": source["theory"]["camb"]["extra_args"],
        "family": family,
        "points": points,
        "stored_grids": {},
        "inputs": (info, warmup),
        "expected_threads": int(u.REQUIRED_OMP_THREADS),
    }
    return common, ordinary


def _native_mcmc_controls(
    u,  # survey test inputs
    family,  # probe and intrinsic-alignment label
    case,  # the u.EXAMPLES entry of the family's example
    block,  # likelihood block of the model the trials build
    label,  # name of that model in an error ("benchmark" or "frozen")
):
    """Check every non-native control of a trial model against the MCMC example.

    The MCMC example is the family's Evaluate yaml (case["provenance"])
    over the class yaml defaults. Only the native keys (NATIVE_KEYS) may
    differ between the trials, so every other numerical control of the
    model (accuracy boosts, kmax, non-Limber controls, lmax, the
    clustering projection method) must equal the example's.

    Arguments:
      u      = project test inputs.
      family = probe and intrinsic-alignment label, named in an error.
      case   = the u.EXAMPLES entry of the family's example.
      block  = the likelihood block of the trial model (benchmark or frozen configuration).
      label  = the name of that model in an error.

    Returns:
      (source, ordinary): the example's Evaluate input
      (freeze._read_freeze_source) and the MCMC native setting, a tuple
      in NATIVE_KEYS order.

    Raises:
      AssertionError naming the first control that differs.
    """
    from pathlib import Path
    from cobaya.yaml import yaml_load_file
    from .freeze import _read_freeze_source

    like = case["likelihood"]
    class_file = like.split(".")[-1] + ".yaml"
    project = Path(u.TESTS_DIR).parent
    defaults = yaml_load_file(str(project / "likelihood" / class_file))
    source = _read_freeze_source(
        project_dir=str(project),
        source=case["provenance"],
    )
    source_name = case.get("source_likelihood", like)
    live = defaults | (source["likelihood"][source_name] or {})
    model = defaults | block
    controls = (
        "accuracyboost",
        "internal_accuracyboost",
        "kmax_boltzmann",
        "nonlimber_accuracyboost",
        "nonlimber_zmax",
        *NATIVE_NONLIMBER_KEYS,
    )
    # Surveys can omit controls they do not use. Compare each control
    # declared on either side, including the clustering projection method.
    for key in (
        "lmax",
        "pk_z_refinement",
        *NATIVE_SVD_KEYS,
    ):
        if key in live or key in model:
            controls += (key,)
    for key in controls:
        assert live[key] == model[key], (
            f"{family}: {label} {key}={model[key]}, MCMC baseline {live[key]}"
        )
    ordinary = tuple(live[key] for key in NATIVE_KEYS)
    return source, ordinary


def _focused_native_table_inputs(
    u,  # survey test inputs and compiled interface
    family,  # probe and intrinsic-alignment label
    config,  # the family's example and IA prescription
    table,  # LCDM native focused table (write_native_focused_table)
    table_hash,  # pin of the table (payload or file digest)
):
    """Read the LCDM focused points of the native check and its frozen model.

    The native integration check is a check in LCDM: its broad half
    evaluates the frozen examples, and so does this focused half. The
    table holds 25 points of the frozen example's sampled coordinates
    (cosmology and nuisance), drawn from the example's conditional LCDM
    Fisher Gaussian (w0 = -1, wa = 0 fixed). The checks, before any model:
      1. the table's payload digest (or file digest) is the pin;
      2. its example is the family's, its names are the sampled
         parameters of the frozen configuration and its center is the
         frozen point;
      3. 13 rows lie inside the joint 68% region of the saved precision
         and 12 between 68% and 95% (common.check_focused_groups);
      4. every row passes the frozen prior (hard cuts included);
      5. the TATT coefficients outside the table (nla_extra_json or
         tatt_extra_json) are fixed by the frozen configuration of this
         IA model at the saved values. A project with TATT_PRIORS reads
         the TATT rows of the table for a TATT family (tatt_names,
         tatt_values: drawn from the TATT Fisher, every TATT coefficient
         free), and refuses a table without them;
      6. the trial's other numerical controls match the MCMC example,
         including non-Limber and grid settings already selected in the
         run (_native_trial_info and _native_mcmc_controls).
    The trials then build the frozen configuration (_native_trial with
    no inputs), whose warm-up is the frozen point.

    Arguments:
      u, family, config, table_hash = as in _focused_native_inputs.
      table = path of the table.

    Returns:
      (common, ordinary) as _focused_native_inputs; common has no
      "inputs" entry (the frozen configuration is the model).

    Raises:
      AssertionError or ValueError naming the failed check.
    """
    import json
    from pathlib import Path

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    from .common import check_focused_groups, focused_radius2, focused_table_digest
    from .freeze import _read_freeze_source

    u.require_cocoa_environment()
    table = Path(table)
    # Step 1: the pin
    pins = (focused_table_digest(table), u.sha256_of(table))
    assert table_hash in pins, f"Changed focused draws in {table}"
    example = config["example"]
    case = u.EXAMPLES[example]
    like = case["likelihood"]
    info = u.load_frozen_info(example=example, tatt=config["tatt"])
    tatt_rows = config["tatt"] and _open_tatt_coefficients(u=u, info=info)
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    fiducial = u.load_frozen_point(example)
    extra_key = "nla_extra_json"
    if config["tatt"]:
        extra_key = "tatt_extra_json"
    # the TATT rows: TATT_POINT is the center of the TATT Fisher
    prefix = ""
    if tatt_rows:
        prefix = "tatt_"
        fiducial.update(u.TATT_POINT)
    with np.load(table, allow_pickle=False) as saved:
        if tatt_rows and "tatt_names" not in saved.files:
            raise ValueError(
                f"{table} has no TATT rows; the TATT variants need focused points "
                "from the TATT Fisher (fisher_region.py draw --tables native).")
        saved_example = saved["example"].item()
        names = saved[prefix + "names"].tolist()
        values = saved[prefix + "values"]
        indices = saved[prefix + "proposal_indices"]
        center = saved[prefix + "center"]
        precision = saved[prefix + "fisher_precision"]
        inner = saved[prefix + "inner"]
        extras = json.loads(saved[extra_key].item())

    # Step 2: the table belongs to this frozen example
    assert example == saved_example, f"{table} holds points of {saved_example}"
    assert sorted(names) == sorted(prior.params), (
        f"{table}: the names differ from the sampled parameters of the frozen "
        f"{example}: {sorted(set(names) ^ set(prior.params))}")
    assert (25, len(names)) == values.shape and np.isfinite(values).all()
    assert 25 == len(set(indices.tolist()))
    frozen_center = []
    for name in names:
        frozen_center.append(fiducial[name])
    np.testing.assert_array_equal(center, frozen_center)

    # Step 3: 13 rows inside the joint 68% region, 12 between 68% and 95%
    check_focused_groups(
        radius2=focused_radius2(
            rows=values,
            center=center,
            matrix=precision,
            matrix_kind="precision",
        ),
        dimension=len(names),
        label=str(table),
        inner=inner,
    )

    # Step 4: the frozen prior; row[order] lists the values in the Cobaya
    # prior order
    order = []
    for name in prior.params:
        order.append(names.index(name))
    for row_id, row in zip(indices, values, strict=True):
        assert np.isfinite(prior.logps(x=row[order])).all(), (
            f"{table}: Fisher row {row_id} is outside the frozen prior of {example}")

    # Step 5: the coefficients outside the table
    for name, value in extras.items():
        parameter = info["params"].get(name)
        assert isinstance(parameter, dict) and "prior" not in parameter, name
        assert value == parameter["value"], (
            f"{table}: {name} = {value}, the frozen {example} fixes "
            f"{parameter['value']}")

    # Step 6: compare the assembled trial against the MCMC example after
    # applying any earlier non-Limber and grid selections from this run.
    source = _read_freeze_source(
        project_dir=str(Path(u.TESTS_DIR).parent),
        source=case["provenance"],
    )
    trial, _, _ = _native_trial_info(
        u=u,
        config=config,
        expected_camb=source["theory"]["camb"]["extra_args"],
        setting=_shipped_setting(u, like.split(".")[-1] + ".yaml"),
    )
    source, ordinary = _native_mcmc_controls(
        u=u,
        family=family,
        case=case,
        block=trial["likelihood"][like],
        label="frozen trial",
    )
    points = []
    for row_id, row in zip(indices, values, strict=True):
        points.append((int(row_id), dict(zip(names, row, strict=True))))
    common = {
        "u": u,
        "config": config,
        "expected_camb": source["theory"]["camb"]["extra_args"],
        "family": family,
        "points": points,
        "stored_grids": {},
        "expected_threads": int(u.REQUIRED_OMP_THREADS),
    }
    return common, ordinary


def _focused_table_label(
    u,  # survey test inputs
    table,  # LCDM native focused table, or None for focused_nuisance_25.npz
):
    """Return how a record names the focused table it read.

    Arguments:
      u     = project test inputs.
      table = the table path, or None.

    Returns:
      "focused_nuisance_25.npz" for None; else the table path relative
      to the Cocoa/ folder (a run's copy under its committed name).
    """
    if table is None:
        return "focused_nuisance_25.npz"
    from .baseline_yamls import stable_path
    from .common import cocoa_relative_path

    return cocoa_relative_path(
        path=stable_path(table),
        tests_dir=os.path.realpath(u.TESTS_DIR),
    )


def check_focused_native_accuracy(
    u,  # survey test inputs and compiled interface
    family,  # probe and intrinsic-alignment label
    config,  # the family's example and IA prescription
    directory,  # folder containing the probe's Fisher benchmark and draws
    table_hash,  # pin of the saved full-coordinate table (payload or file digest)
    reference_setting=NATIVE_REFERENCE,  # quadrature used as the comparison reference
    finer_setting=None,  # independent refinement checking reference stability
    store=None,  # reference_store context of the project, or None
    table=None,  # LCDM native focused table, or None for focused_nuisance_25.npz
):
    """Check the MCMC quadrature against level seven in the Fisher region.

    Each compact row contains the cosmology and nuisance parameters of
    one draw from the probe's bounded Fisher distribution. Its original
    row index identifies a failure. Extra alignment coefficients keep
    their saved values for this IA model. A TATT evaluation on an NLA
    calibration measures the TATT response at those same coordinates.

    All trials use the physical model of the calibration, including its
    sampled dark-energy parameters. The MCMC quadrature includes the
    example's overrides of the class defaults. CAMB grids and survey precision must
    agree between trials. Every prediction distance must be below the
    project's tolerance.

    Arguments:
      u, family, config = survey test inputs, family label and IA model.
      directory         = the matching Fisher reference directory.
      table_hash        = the pin of focused_nuisance_25.npz: its payload digest
                          (common.focused_table_digest) or its file SHA-256.
      reference_setting = native quadrature used for the comparison; projects with an
                          independently checked finer grid can choose it.
      finer_setting     = optional independent quadrature refinement. When supplied, the saved
                          record includes MCMC-to-finer and reference-to-finer distances on the
                          same 25 points, and both must pass the same prediction-distance bound.
      store             = the project's reference store (reference_store.open_store): the
                          reference and finer trials are reused from it when their key matches
                          and written into it otherwise (_stored_native_trial). None evaluates
                          them.
      table             = None reads directory/focused_nuisance_25.npz and builds the Fisher
                          benchmark; a path reads that LCDM table and builds the frozen example
                          (_focused_native_table_inputs; directory unused).

    Returns:
      None. A failed comparison reports the original Fisher sample index.
    """
    from pathlib import Path
    import numpy as np

    common, ordinary = _focused_native_inputs(
        u=u,
        family=family,
        config=config,
        directory=directory,
        table_hash=table_hash,
        table=table,
    )
    indices = [row for row, _ in common["points"]]
    project = Path(u.TESTS_DIR).parent
    reference, _, precision = _stored_native_trial(
        store=store,
        setting=reference_setting,
        expected_precision=None,
        common=common,
    )
    model, _, _ = _native_trial(
        setting=ordinary,
        expected_precision=precision,
        **common,
    )
    delta = model - reference
    scores = np.sum((delta @ precision) * delta, axis=1)
    columns = [indices, scores]
    heading = "original_fisher_row mcmc_to_reference_delta_chi2"
    if finer_setting is not None:
        finer, _, _ = _stored_native_trial(
            store=store,
            setting=finer_setting,
            expected_precision=precision,
            common=common,
        )
        mcmc_finer = model - finer
        reference_finer = reference - finer
        mcmc_finer_scores = np.sum((mcmc_finer @ precision) * mcmc_finer, axis=1)
        stability_scores = np.sum((reference_finer @ precision) * reference_finer, axis=1)
        columns.extend((mcmc_finer_scores, stability_scores))
        heading += " mcmc_to_finer_delta_chi2 reference_to_finer_delta_chi2"
    for column in columns[1:]:
        assert np.isfinite(column).all() and np.all(0 <= column)
    output = project / "chains" / "native_integration"
    output.mkdir(parents=True, exist_ok=True)
    # one header line per store entry the references came from
    store_text = ""
    if store is not None:
        from .reference_store import usage_lines

        for line in usage_lines(context=store):
            store_text += line + "\n"
    np.savetxt(
        fname=output / f"focused_{family}.txt",
        X=np.column_stack(columns),
        fmt=("%d",) + ("%.17g",) * (len(columns) - 1),
        header=(
            f"{family}; {NATIVE_KEYS}\nMCMC baseline {ordinary}; "
            f"reference {reference_setting}; finer {finer_setting}\n"
            f"{_focused_table_label(u, table)} pin {table_hash}\n"
            + store_text
            + heading
        ),
    )
    worst = int(np.argmax(scores))
    print(
        f"{family}: MCMC baseline {ordinary}, largest focused prediction "
        f"distance {scores[worst]:.6g} at Fisher row {indices[worst]}",
        flush=True,
    )
    assert scores[worst] < u.CHI2_TOLERANCE, (
        f"{family}: Fisher row {indices[worst]} gives "
        f"delta chi2 = {scores[worst]:.6g} at {ordinary}"
    )
    if finer_setting is not None:
        assert np.max(mcmc_finer_scores) < u.CHI2_TOLERANCE, (
            f"{family}: MCMC-to-finer prediction distance "
            f"{np.max(mcmc_finer_scores):.6g} exceeds {u.CHI2_TOLERANCE}"
        )
        assert np.max(stability_scores) < u.CHI2_TOLERANCE, (
            f"{family}: reference-to-finer prediction distance "
            f"{np.max(stability_scores):.6g} exceeds {u.CHI2_TOLERANCE}"
        )


# The record line that names the MCMC native setting chosen on the focused
# points; read_focused_native_selection reads it back for the yaml writer.
FOCUSED_NATIVE_SELECTION_PREFIX = "# selected MCMC setting: "


def _first_passing_in_order(
    order,  # candidate rows, cheapest first
    passes,  # function(row) -> True when that candidate passes
):
    """Walk the rows in order and stop at the first one that passes.

    The walk evaluates a candidate only when every cheaper one failed, so
    an expensive candidate is never computed when a cheaper one passes.

    Arguments:
      order  = list of row indices, cheapest first (_native_selection_order).
      passes = function of one row index; returns True when the candidate of that row passes. It
               is called once per tried row, in order.

    Returns:
      (chosen, tried): chosen = the first passing row, or None when no
      row passes; tried = the rows evaluated, in order.
    """
    tried = []
    for row in order:
        tried.append(row)
        if passes(row):
            return row, tried
    return None, tried


def read_focused_native_selection(
    path,  # a focused_native_selection_<probe>.txt record
):
    """Return the MCMC native setting a focused selection record names.

    Arguments:
      path = record written by select_focused_native_setting.

    Returns:
      tuple (level as int, then the probe multipliers as floats), in the
      order of NATIVE_KEYS; None when the file is missing or names no
      selected setting (no candidate passed).
    """
    if not os.path.isfile(path):
        return None
    text = None
    with open(path) as handle:
        for line in handle:
            if line.startswith(FOCUSED_NATIVE_SELECTION_PREFIX):
                text = line[len(FOCUSED_NATIVE_SELECTION_PREFIX):].strip()
    if text is None:
        return None
    # the record writes the setting as "(0,2,1,1)" (_native_setting_text)
    values = text.strip("()").split(",")
    if len(values) != len(NATIVE_KEYS):
        raise ValueError(
            f"{path}: the selected setting {text} has {len(values)} values; "
            f"{len(NATIVE_KEYS)} are required ({', '.join(NATIVE_KEYS)}).")
    setting = [int(float(values[0]))]
    for value in values[1:]:
        setting.append(float(value))
    return tuple(setting)


def _print_focused_native_summary(
    label,  # selected probe, "shear" or "3x2pt"
    selected_setting,  # selected native controls in NATIVE_KEYS order
    reference_setting,  # comparison reference controls
    finer_setting,  # independent refinement controls
    scores,  # family to (selected-to-reference, selected-to-finer) arrays
    tolerance,  # strict per-point delta chi2 limit
):
    """Print the focused selection result using the selected score arrays.

    Arguments:
      label             = probe whose controls and model families are displayed.
      selected_setting  = selected native integration controls.
      reference_setting = native controls of the comparison reference.
      finer_setting     = native controls of the finer reference.
      scores            = per-family pairs of per-point delta chi2 arrays.
      tolerance         = strict per-point delta chi2 limit.

    Side effects:
      Prints one summary of the selected setting to standard output.
    """
    # Focused and finer scores are shown beside selected controls to expose the cost of
    # the chosen native accuracy.
    import numpy as np

    keys = NATIVE_KEYS[:2] if "shear" == label else NATIVE_KEYS
    grid_lines = []
    for name, setting in (("Reference", reference_setting),
                          ("Finer", finer_setting)):
        controls = []
        for index, key in enumerate(keys):
            if index:
                controls.append(f"{key.removeprefix('integration_accuracy_')} "
                                f"×{float(setting[index]):g}")
        grid_lines.append(f"  {name} grid: level {setting[0]}, " + ", ".join(controls))

    checked = 0
    passed = 0
    model_counts = []
    model_rows = []
    for family, (reference_scores, finer_scores) in scores.items():
        count = len(reference_scores)
        checked += count
        passed += int(np.count_nonzero((reference_scores < tolerance)
                                       & (finer_scores < tolerance)))
        model = family.rsplit("_", 1)[-1].upper()
        model_counts.append(f"{model} ({count})")
        maxima = (float(np.max(reference_scores)), float(np.max(finer_scores)))
        displayed = []
        for value in maxima:
            displayed.append(_native_summary_score(value, tolerance))
        model_passes = maxima[0] < tolerance and maxima[1] < tolerance
        result = "PASS" if model_passes else "FAIL"
        model_rows.append(f"  {model:<7} {displayed[0]:>12} {displayed[1]:>14}  {result}")

    print(
        f"\nFocused native accuracy    {checked} checked, {passed} passed, "
        f"{checked - passed} failed"
    )
    print(f"  Require Δχ² < {tolerance:g} against both grids at each focused point.")
    for line in grid_lines:
        print(line)
    print(f"  Largest Δχ² over focused points: {', '.join(model_counts)}")
    print(f"  {'Model':<7} {'vs reference':>12} {'vs finer grid':>14}  Result")
    for row in model_rows:
        print(row)
    print("  Selected MCMC setting")
    for key in keys:
        index = NATIVE_KEYS.index(key)
        print(f"    {key:<26} {float(selected_setting[index]):g}")


def select_focused_native_setting(
    u,  # survey test inputs and compiled interface
    label,  # probe label of the record names, for example "shear"
    families,  # {family: config} of the probe, NLA and TATT
    directory,  # folder containing the probe's Fisher benchmark and draws
    table_hash,  # pin of the saved full-coordinate table (payload or file digest)
    candidates,  # quadrature settings, one per row (NATIVE_KEYS order)
    reference_setting,  # quadrature of the comparison reference
    finer_setting,  # independent refinement checking the reference
    output,  # new folder receiving the records
    store=None,  # reference_store context of the project, or None
    table=None,  # LCDM native focused table, or None for focused_nuisance_25.npz
    mpi_comm=None,  # each rank evaluates its own rows at every setting
):
    """Select the MCMC native setting on the 25 focused points of one probe.

    The MCMC native setting (integration_accuracy and the probe
    multipliers of NATIVE_KEYS) is the default the likelihood class yaml
    ships. Golden rule 1 makes it the base: the cheapest candidate that
    is accurate enough where the chains spend their time. Here:

      1. Each family (the NLA and the TATT model of the probe) evaluates
         the 25 focused points (13 inside the joint 68% Fisher region, 12
         between 68% and 95%) with reference_setting and finer_setting.
         The reference must agree with the finer one, delta chi2 below
         u.CHI2_TOLERANCE at every point, or the errors measured against
         it mean nothing and the function stops.
      2. The candidates are walked in the node-count order of
         _native_selection_order (cheapest first, never a timing).
      3. A candidate passes when, for every family, its delta chi2 is
         below u.CHI2_TOLERANCE at every focused point against the
         reference and against the finer reference.
      4. The selection is the first passing candidate; the walk stops
         there, so a more expensive candidate is never evaluated.

    delta chi2 = (v - v_ref)^T P (v - v_ref), P the masked inverse
    covariance of the likelihood and v the theory vector, as in
    check_focused_native_accuracy. Only NATIVE_KEYS change between the
    trials; every other control is the one the MCMC example runs with.

    Arguments:
      u                 = project test inputs and compiled interface.
      label             = probe label used in the record names.
      families          = {family name: config with "example" and "tatt"}; every family must use
                          the same example (one class yaml).
      directory         = the probe's Fisher reference folder.
      table_hash        = the pin of focused_nuisance_25.npz (payload or file digest).
      table             = None reads directory/focused_nuisance_25.npz and builds the Fisher
                          benchmark; a path reads that LCDM table and builds the frozen example
                          (_focused_native_table_inputs; directory unused). The records name the
                          table and its pin.

      candidates        = sequence of settings (level, m_ss, m_gs, m_gg).
      reference_setting = the reference quadrature.
      finer_setting     = the independent finer quadrature.

      store             = the project's reference store (reference_store.open_store): the
                          reference and finer trials of step 1 are reused from it when their key
                          matches and written into it otherwise (_stored_native_trial); None
                          evaluates them. The record lists every entry used.
      mpi_comm          = optional communicator. Rank zero chooses the next trial, checks the
                          references and writes the ordered records.

      output            = folder for the records; it must not exist yet.

    Returns:
      the selected setting, a tuple in NATIVE_KEYS order.

    Side effects:
      Writes output/focused_native_selection_<label>.txt (the walk and
      the selected setting) and output/focused_<family>.txt for each
      family (per-point delta chi2 of the selected setting, in the
      layout of check_focused_native_accuracy).

    Raises:
      ValueError when output exists, the families use different examples,
      or a candidate row does not have the length of NATIVE_KEYS.
      RuntimeError when the reference is unstable, or when no candidate
      passes (after the record of the walk is written).
    """
    if mpi_comm is not None and 1 == mpi_comm.Get_size():
        mpi_comm = None
    if mpi_comm is not None and 0 != mpi_comm.Get_rank():
        # A point always visits the same rank at every accuracy. Keep its
        # CAMB grids there for the comparison with the next trial.
        grids = {}
        while True:
            request = mpi_comm.bcast(None, root=0)
            if "error" in request:
                raise RuntimeError(request["error"])
            if "selected" in request:
                return request["selected"]
            _focused_native_rows(
                mpi_comm=mpi_comm,
                request=request,
                u=u,
                stored_grids=grids.setdefault(request["family"], {}),
            )

    try:
        selected = _choose_focused_native(
            u=u,
            label=label,
            families=families,
            directory=directory,
            table_hash=table_hash,
            candidates=candidates,
            reference_setting=reference_setting,
            finer_setting=finer_setting,
            output=output,
            store=store,
            table=table,
            mpi_comm=mpi_comm,
        )
    except Exception as error:
        if mpi_comm is not None:
            mpi_comm.bcast({"error": str(error)}, root=0)
        raise
    if mpi_comm is not None:
        mpi_comm.bcast({"selected": selected}, root=0)
    return selected


def _choose_focused_native(
    u,  # survey test inputs
    label,  # probe name
    families,  # likelihood configurations
    directory,  # benchmark directory
    table_hash,  # pin of the full table
    candidates,  # candidate quadrature settings
    reference_setting,  # comparison reference
    finer_setting,  # independent refinement
    output,  # new directory for this selection
    store,  # reference store or None
    table,  # saved LCDM points or None
    mpi_comm,  # workers waiting for the next setting, or None
):
    """Walk the candidates on rank zero and return the first passing setting."""
    from pathlib import Path
    import numpy as np

    # validate every input before the first model is built
    output = Path(output)
    if output.exists():
        raise ValueError(
            f"{output} exists; the selection writes a new folder. Remove it or "
            "choose another --output.")
    examples = set()
    for family in families:
        examples.add(families[family]["example"])
    if 1 != len(examples):
        raise ValueError(
            f"The families {list(families)} use the examples {sorted(examples)}; "
            "one selection covers one likelihood class, so pass the families "
            "of one example.")
    for setting in candidates:
        if len(setting) != len(NATIVE_KEYS):
            raise ValueError(
                f"Candidate {setting} has {len(setting)} values; one per key of "
                f"{NATIVE_KEYS} is required.")
    tolerance = float(u.CHI2_TOLERANCE)

    # Step 1: the inputs, the reference and the finer reference of each
    # family. trials[family] = (inputs, reference vectors, finer vectors,
    # precision, focused row ids).
    trials = {}
    shipped = None
    stability = {}
    for family in families:
        common, ordinary = _focused_native_inputs(
            u=u,
            family=family,
            config=families[family],
            directory=directory,
            table_hash=table_hash,
            table=table,
        )
        if shipped is None:
            shipped = ordinary
        reference, _, precision = _stored_native_trial(
            store=store,
            setting=reference_setting,
            expected_precision=None,
            common=common,
            mpi_comm=mpi_comm,
        )
        finer, _, _ = _stored_native_trial(
            store=store,
            setting=finer_setting,
            expected_precision=precision,
            common=common,
            mpi_comm=mpi_comm,
        )
        difference = reference - finer
        # one delta chi2 per point: row-wise (d P d) of the difference rows
        scores = np.sum((difference @ precision) * difference, axis=1)
        stability[family] = scores
        row_ids = []
        for row_id, _ in common["points"]:
            row_ids.append(row_id)
        trials[family] = (common, reference, finer, precision, row_ids)
    unstable = []
    for family in stability:
        largest = float(np.max(stability[family]))
        if not largest < tolerance:
            unstable.append(f"{family} ({largest:.6g})")
    if unstable:
        raise RuntimeError(
            f"The reference {_native_setting_text(setting=reference_setting)} "
            f"differs from the finer reference "
            f"{_native_setting_text(setting=finer_setting)} by delta chi2 >= "
            f"{tolerance:g} at a focused point of {', '.join(unstable)}: the "
            "measured errors are not valid. Raise both reference settings.")

    # Steps 2-4: the walk. scored[row][family] = (to reference, to finer),
    # arrays of 25 delta chi2.
    order = _native_selection_order(candidates=candidates)
    scored = {}

    def candidate_passes(row):
        """Evaluate one candidate for every family; True when it passes.

        The families are evaluated in order and the walk leaves at the
        first failing family, so a failing candidate costs one family
        when the NLA model already fails.
        """

        # One candidate holds separate scores for every trial family.
        scored[row] = {}

        # Every family must pass before the candidate is accepted.
        for family in trials:
            common, reference, finer, precision, _ = trials[family]
            vectors, _, _ = _focused_native_trial(
                setting=candidates[row],
                expected_precision=precision,
                common=common,
                mpi_comm=mpi_comm,
            )

            # Use the same precision matrix to score both strict references.
            to_reference = vectors - reference
            to_finer = vectors - finer
            reference_scores = np.sum((to_reference @ precision) * to_reference, axis=1)
            finer_scores = np.sum((to_finer @ precision) * to_finer, axis=1)
            for column in (reference_scores, finer_scores):
                if not (np.isfinite(column).all() and np.all(0 <= column)):
                    raise RuntimeError(
                        f"{family}: candidate {candidates[row]} gives a delta "
                        "chi2 that is not a finite non-negative number.")
            scored[row][family] = (reference_scores, finer_scores)

            # Report both errors so a rejection identifies the limiting reference.
            print(
                f"{family}: {_native_setting_text(setting=candidates[row])} largest "
                f"focused delta chi2 {np.max(reference_scores):.6g} (reference), "
                f"{np.max(finer_scores):.6g} (finer)",
                flush=True,
            )
            if not (np.max(reference_scores) < tolerance
                    and np.max(finer_scores) < tolerance):
                return False
        return True

    chosen, tried = _first_passing_in_order(
        order=order,
        passes=candidate_passes,
    )

    # The records: the walk, then the per-point scores of the selection.
    output.mkdir(parents=True)
    order_text = []
    for row in order:
        order_text.append(_native_setting_text(setting=candidates[row]))
    lines = [
        f"# focused native selection: {label}; keys {', '.join(NATIVE_KEYS)}",
        "# rule: walk the candidates in the node-count order "
        "(_native_selection_order) and select the first with delta chi2 < "
        f"{tolerance:g} at every focused point of every family, against the "
        "reference and against the finer reference",
        f"# reference {_native_setting_text(setting=reference_setting)}; finer "
        f"{_native_setting_text(setting=finer_setting)}",
        f"# {_focused_table_label(u, table)} pin {table_hash}",
        f"# MCMC setting before the selection: {_native_setting_text(setting=shipped)}",
        "# node-count order: " + " ".join(order_text),
    ]
    for family in stability:
        lines.append(
            f"# reference to finer, largest delta chi2: {family} "
            f"{float(np.max(stability[family])):.6g}")
    # every CosmoLike and CAMB setting each family is built with, class
    # defaults included (update_info resolves the benchmark or frozen
    # input); the candidates then change only the NATIVE_KEYS (records only)
    from copy import deepcopy

    from cobaya.input import update_info
    from .baseline_yamls import settings_lines

    for family in trials:
        inputs = trials[family][0].get("inputs")
        if inputs is None:
            # Preserve earlier selections in the run's trial input.
            family_info, _, _ = _native_trial_info(
                u=u,
                config=families[family],
                expected_camb=trials[family][0]["expected_camb"],
                setting=shipped,
            )
        else:
            family_info = deepcopy(inputs[0])
        family_like = u.EXAMPLES[families[family]["example"]]["likelihood"]
        resolved = update_info(family_info)
        for line in settings_lines(info=resolved, likelihood_name=family_like):
            lines.append(f"# {family} {line}")
    if store is not None:
        from .reference_store import usage_lines

        for line in usage_lines(context=store):
            lines.append("# " + line)
    lines.append(
        "# level m_ss m_gs m_gg family max_to_reference max_to_finer "
        "worst_fisher_row passes")
    for row in tried:
        for family in scored[row]:
            reference_scores, finer_scores = scored[row][family]
            worst = int(np.argmax(reference_scores))
            row_ids = trials[family][4]
            family_passes = (np.max(reference_scores) < tolerance
                             and np.max(finer_scores) < tolerance)
            values = []
            for value in candidates[row]:
                values.append(f"{float(value):g}")
            lines.append(
                f"{' '.join(values)} {family} {np.max(reference_scores):.6g} "
                f"{np.max(finer_scores):.6g} {row_ids[worst]} "
                f"{'yes' if family_passes else 'no'}")
    if chosen is None:
        lines.append(
            "# no candidate passes at every focused point; no MCMC setting is "
            "selected")
    else:
        lines.append(
            FOCUSED_NATIVE_SELECTION_PREFIX
            + _native_setting_text(setting=candidates[chosen]))
    record = output / f"focused_native_selection_{label}.txt"
    record.write_text("\n".join(lines) + "\n")
    if os.environ.get("COCOA_TEST_RUN"):
        print("\n".join(lines), flush=True)
    if chosen is None:
        raise RuntimeError(
            f"{label}: no candidate passes at every focused point (record "
            f"{record}); add stricter candidates.")

    _print_focused_native_summary(
        label=label,
        selected_setting=candidates[chosen],
        reference_setting=reference_setting,
        finer_setting=finer_setting,
        scores=scored[chosen],
        tolerance=tolerance,
    )

    # per family: the per-point scores of the selected setting, in the
    # layout of check_focused_native_accuracy (the README links them)
    for family in trials:
        reference_scores, finer_scores = scored[chosen][family]
        row_ids = trials[family][4]
        np.savetxt(
            fname=output / f"focused_{family}.txt",
            X=np.column_stack((row_ids, reference_scores, finer_scores,
                               stability[family])),
            fmt=("%d", "%.17g", "%.17g", "%.17g"),
            header=(
                f"{family}; {NATIVE_KEYS}\nselected MCMC setting "
                f"{tuple(candidates[chosen])}; reference {reference_setting}; "
                f"finer {finer_setting}\n"
                f"{_focused_table_label(u, table)} pin {table_hash}\n"
                "original_fisher_row mcmc_to_reference_delta_chi2 "
                "mcmc_to_finer_delta_chi2 reference_to_finer_delta_chi2"
            ),
        )
    selected = tuple(candidates[chosen])
    return selected


def _cheapest_native_setting(
    measured,  # setting to (focused maximum, broad maximum, native seconds)
    tolerance,  # strict prediction-distance limit
    include_broad,  # require the recommendation to cover both populations
):
    """Return the fastest qualifying measured setting, or None if all missed.

    Report only: times depend on the machine and its load, so this never
    chooses a shipped or postprocessing setting (golden rule 14). The
    scripted choice is _native_postprocessing_choice.
    """
    from math import isfinite

    best = None
    for setting, (focused, broad, seconds) in measured.items():
        if not isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{setting}: invalid measured likelihood time {seconds}")
        if focused >= tolerance or (include_broad and broad >= tolerance):
            continue
        if best is None or seconds < measured[best][2]:
            best = setting
    return best


def search_native_integration_cost(
    u,  # survey test settings and likelihood interface
    families,  # NLA and TATT variants of one likelihood class
    active_keys,  # local quadratures entering this probe's retained vector
    directory,  # benchmark and both named joint 25-point tables
    table_hash,  # digest of the full-coordinate focused archive
    table=None,  # LCDM native focused table, or None for the w0wa E5 draws
    broad_points=None,  # with table: the 25 (id, point) broad pairs of the native check
    reference_setting=NATIVE_REFERENCE,  # quadrature used as the comparison reference
    report_name=None,  # the report is cost_<report_name>.txt; None uses the example key
):
    """Compare local refinements when the minimum quadrature misses a target.

    The 25 focused rows determine ordinary accuracy. A separate recommendation
    may also cover the 25 broad rows. Both IA models use the same quadrature
    in a survey class. A stage compares all its settings before choosing the
    fastest passing sum of the two mean likelihood times, each measured over
    the first ten changing focused points after warm-up. The search stops when
    both targets have a recommendation. The broad-prior points in
    native_integration_suite remain a separate diagnostic.

    The points and the model:
      - table = None: the w0wa E5 draws of directory (focused_25_joint.txt,
        prior_25_joint.txt) and the Fisher benchmark model;
      - a table (a project's opt-in): the LCDM points of the native check,
        the 25 focused rows of the table and the 25 broad_points, and the
        frozen example as the model (_focused_native_table_inputs);
        directory is not read.
    """
    import json
    from pathlib import Path
    import numpy as np

    from .common import require_timing_threads

    # a timing run: the timing thread count (common.TIMING_OMP_THREADS)
    require_timing_threads(threads=u.REQUIRED_OMP_THREADS)
    tables = []
    metadata = []
    if table is not None:
        if broad_points is None or 25 != len(broad_points):
            raise ValueError("The LCDM route needs the 25 broad points of the native check.")
        metadata.append(f"focused: {_focused_table_label(u, table)} pin {table_hash}")
        metadata.append("broad: the 25 broad points of the native check")
    else:
        directory = Path(directory)
        with (directory / "focused_25.txt").open() as stream:
            cosmology = stream.readline().removeprefix("# ").split()
        with np.load(directory / "focused_nuisance_25.npz", allow_pickle=False) as saved:
            fixed_nla = json.loads(saved["nla_extra_json"].item())
        # 13 focused rows inside the joint 68% Fisher region, 12 between 68%
        # and 95% of the reference's bounded Fisher
        from .common import check_reference_focused_table
        check_reference_focused_table(
            table=directory / "focused_25_joint.txt",
            reference=directory,
        )
        for filename in ("focused_25_joint.txt", "prior_25_joint.txt"):
            path = directory / filename
            with path.open() as stream:
                names = stream.readline().removeprefix("# ").split()
            data = np.loadtxt(path)
            assert (25, len(names)) == data.shape and len(set(names)) == len(names)
            assert np.isfinite(data).all()
            for i, name in enumerate(names):
                if "focused_25_joint.txt" == filename and name in fixed_nla:
                    assert np.all(data[:, i] == fixed_nla[name])
                else:
                    assert np.ptp(data[:, i]) > 0, f"{filename}: {name} stays fixed"
            cosmo = [names.index(name) for name in cosmology]
            nuisance = [i for i, name in enumerate(names) if name not in cosmology]
            assert nuisance and 25 == len(np.unique(data[:, cosmo], axis=0))
            assert 25 == len(np.unique(data[:, nuisance], axis=0))
            rows = []
            for row in data:
                rows.append(dict(zip(names, row, strict=True)))
            tables.append(rows)
            metadata.append(f"{filename} SHA-256 {u.sha256_of(path)}")

    prepared = {}
    for family, config in families.items():
        inputs, _ = _focused_native_inputs(
            u=u,
            family=family,
            config=config,
            directory=directory,
            table_hash=table_hash,
            table=table,
        )
        if table is not None:
            # the 25 focused rows, then the 25 broad points; each trial
            # keeps the parameters its model samples (_family_point)
            assert 25 == len(inputs["points"])
            inputs["points"] = list(inputs["points"]) + list(broad_points)
            # the row ids key the stored CAMB grids, so they must differ
            assert 50 == len({row for row, _ in inputs["points"]})
            inputs["timing_count"] = 10
            prepared[family] = inputs
            continue
        focused = inputs["points"]
        assert set(tables[0][0]) == set(tables[1][0])
        assert set(tables[0][0]) == set(focused[0][1])
        joint_points = []
        for index, point in enumerate(tables[0] + tables[1]):
            if index < 25:
                # The NLA Fisher leaves three alignment coordinates fixed.
                # Its paired TATT response uses the designated nonzero values.
                if config["tatt"]:
                    point = point.copy()
                    for name, value in u.TATT_POINT.items():
                        if name in point:
                            point[name] = value
                assert point == focused[index][1], f"Different Fisher row {index}"
            # The broad table samples these same coordinates, so the TATT
            # prediction uses the actual draw in every active parameter.
            joint_points.append((index, point))
        inputs["points"] = joint_points
        inputs["timing_count"] = 10
        prepared[family] = inputs
    trials = {}
    for family, inputs in prepared.items():
        reference, _, precision = _native_trial(
            setting=reference_setting,
            expected_precision=None,
            **inputs,
        )
        trials[family] = (inputs, reference, precision)

    unit = (0, 1, 1, 1)
    stages = [[unit], []]
    assert active_keys and len(set(active_keys)) == len(active_keys)
    for key in active_keys:
        assert key in NATIVE_KEYS[1:]
        for factor in (2, 4):
            setting = list(unit)
            setting[NATIVE_KEYS.index(key)] = factor
            stages[1].append(tuple(setting))
    if len(active_keys) > 1:
        combined = []
        for factor in (2, 4):
            setting = list(unit)
            for key in active_keys:
                setting[NATIVE_KEYS.index(key)] = factor
            combined.append(tuple(setting))
        stages.append(combined)
    stages.append([(1, 1, 1, 1), (2, 1, 1, 1), (3, 1, 1, 1)])

    output = Path(u.TESTS_DIR).parent / "chains" / "native_integration"
    output.mkdir(parents=True, exist_ok=True)
    measured = {}
    ordinary = None
    postprocessing = None
    probe = next(iter(families.values()))["example"]
    assert all(config["example"] == probe for config in families.values())
    if report_name is not None:
        probe = report_name
    with (output / f"cost_{probe}.txt").open("w") as stream:
        for line in metadata:
            print("#", line, file=stream)
        print("# reference", reference_setting, "settings", NATIVE_KEYS, file=stream)
        if table is None:
            print("# focused TATT extras", u.TATT_POINT, file=stream)
            print("# broad TATT uses every saved coordinate", file=stream)
        else:
            print("# TATT coefficients outside the table: the frozen "
                  "configuration of each IA model, or the TATT rows of the "
                  "table (TATT_PRIORS)", file=stream)
        print(
            "# family L ss gs gg native_mean_first10_s max_focused max_broad",
            file=stream,
        )
        for stage in stages:
            for setting in stage:
                peak_focus = peak_broad = total = 0.0
                for family, (inputs, reference, precision) in trials.items():
                    vectors, seconds, _ = _native_trial(
                        setting=setting,
                        expected_precision=precision,
                        **inputs,
                    )
                    delta = vectors - reference
                    scores = np.sum((delta @ precision) * delta, axis=1)
                    assert np.isfinite(scores).all() and np.all(scores >= 0)
                    focus = float(np.max(scores[:25]))
                    broad = float(np.max(scores[25:]))
                    peak_focus = max(peak_focus, focus)
                    peak_broad = max(peak_broad, broad)
                    total += seconds
                    print(
                        family, *setting, seconds, focus, broad,
                        file=stream, flush=True,
                    )
                    suffix = "_".join(map(str, setting))
                    np.savetxt(
                        fname=output / f"cost_{family}_{suffix}.txt",
                        X=np.column_stack((scores[:25], scores[25:])),
                        header="focused_delta_chi2 broad_delta_chi2 (named row order)",
                        fmt="%.17g",
                    )
                measured[setting] = (peak_focus, peak_broad, total)
            # A later stage required by the tails can also contain a faster
            # focused choice. Compare every setting already measured.
            ordinary = _cheapest_native_setting(
                measured=measured,
                tolerance=u.CHI2_TOLERANCE,
                include_broad=False,
            )
            postprocessing = _cheapest_native_setting(
                measured=measured,
                tolerance=u.CHI2_TOLERANCE,
                include_broad=True,
            )
            if postprocessing is not None:
                break
        print("# ordinary", ordinary, "postprocessing", postprocessing, file=stream)
    # report only: the fastest passing settings on this machine (golden rule 14)
    print(f"{probe}: fastest passing on this machine (report only): focused "
          f"{ordinary}, focused and broad {postprocessing}", flush=True)
    assert ordinary is not None, f"{probe}: all measured settings miss the focused limit"
