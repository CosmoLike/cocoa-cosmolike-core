"""Factories that build the shared test classes for one project.

Every project's test suite runs the same checks on its own survey:
the test classes are therefore shared code, and this module is where
they live. Each factory takes a project's cocoa_test_utils module
(the shim that binds the shared harness in shared_test_units/harness.py to that
project's tables) and returns a ready test class closed over it. A
project's test file binds the class to the module-level name pytest
collects:

    import cocoa_test_utils as u
    TestBaryonDrift = u.baryon_drift_suite(u)

Pytest finds the class through the module attribute. With --mpi-classes
each one-knob scan lists its refinements under the same selector. A
method with mpi_independent_cost runs in isolation, so the scheduler can
assign it separately. Otherwise methods share their class-level setup
(the model their setUpClass builds once per class).

Each factory's docstring, or the docstring of the test method it
builds, states what the check runs and the physical question it
answers; this repository's README gives the overview that connects
the checks.
"""

import os
import re
import unittest

from .worker_process import run_worker
from .baseline_yamls import run_tests_dir, stable_path, tests_output, tests_path
from .fisher import _bounded_native_covariance

from .projection_suites import (
    _interface,
    _make_evaluate_model,
    _native_space,
    _masked_vector_fn,
    _ggx_len,
    _ggl_excluded,
    _fourier_nlen,
    photoz_conventions_suite,
    nonlimber_suite,
    lowrank_gg_suite,
    NONLIMBER_TOL_STEP,
    NONLIMBER_TOL_FKEM_LMAX,
    NONLIMBER_TOL_SVD_LMAX,
    NONLIMBER_TOL_CORE_DEFAULTS,
    NONLIMBER_TOL_SVD_RANK,
    NONLIMBER_TOL_NOISE_FLOOR,
    NONLIMBER_TOL_CHANGE_FLOOR,
    _cube_diagonal_at_one_ell,
    nonlimber_tolerance_suite,
    W_GG_SCALE_CUT_KMAX_RANGE,
    W_GG_SCALE_CUT_KMAX_HIGH,
    W_GG_SCALE_CUT_ALPHA,
    W_GG_SCALE_CUT_ENGINES,
    W_GG_SCALE_CUT_NONLIMBER_RTOL,
    W_GG_SCALE_CUT_PARTITION_RTOL,
    W_GG_SCALE_CUT_PARTITION_KMAX,
    W_GG_SCALE_CUT_LIMBER_RTOL,
    W_GG_SCALE_CUT_LIMBER_KMAX,
    W_GG_SCALE_CUT_ELL_CHUNK,
    _w_gg_scale_cut_kmax,
    _w_gg_legendre_kernel,
    w_gg_scale_cut_suite,
    SS_GS_SCALE_CUT_KMAX_RANGE,
    SS_GS_SCALE_CUT_KMAX_HIGH,
    SS_GS_SCALE_CUT_ALPHA,
    SS_GS_SCALE_CUT_GS_ENGINES,
    SS_GS_SCALE_CUT_PARTITION_RTOL,
    SS_GS_SCALE_CUT_PARTITION_KMAX,
    SS_GS_SCALE_CUT_LIMBER_RTOL,
    SS_GS_SCALE_CUT_LIMBER_KMAX,
    SS_GS_SCALE_CUT_REFERENCE_NZ,
    _ss_gs_scale_cut_kmax,
    _source_bin_values,
    _ss_limber_reference,
    fourier_ss_gs_scale_cut_suite,
    PAIR_QUADRATURE_FISHER_DCHI2,
    PAIR_QUADRATURE_FISHER_BAND,
    PAIR_QUADRATURE_REFERENCE_DCHI2,
    PAIR_QUADRATURE_FLOOR,
    PAIR_QUADRATURE_DEEP_FLAG,
    _pair_block_scores,
    pair_quadrature_suite,
)


def _chi2_method(
    u,  # the project's cocoa_test_utils module
    example,  # the key of u.EXAMPLES the method evaluates
    number,  # the test number as a string, possibly x-prefixed
    label,  # the opening of the printed report line, up to the IA model, e.g
    tatt,  # True for the TATT variant of the frozen point
):
    """Build one chi2-vs-frozen-reference test method.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = the key of u.EXAMPLES the method evaluates.
      number  = the test number as a string, possibly x-prefixed; the prefix stays in the
                method name and drops out of the printed report.
      label   = the opening of the printed report line, up to the IA model, e.g.
                "example1 (cosmic shear".
      tatt    = True for the TATT variant of the frozen point.

    Returns:
      the test method, named and documented; example_suite installs
      it on the class it builds.
    """
    ia_key = "tatt" if tatt else "nla"
    ia_label = "TATT" if tatt else "NLA"

    def test(self):
        chi2 = u.single_model_chi2(example, tatt=tatt)
        # reference_chi2.json names each entry <example>_<IA model>
        ref = self.reference[f"{example}_{ia_key}"]
        # report_chi2_test prints chi2, the reference, their
        # difference and the limit; it never asserts (the assertion
        # follows)
        u.report_chi2_test(
            int(number.lstrip("x")),
            f"{label}, {ia_label}) chi2 vs frozen reference",
            chi2,
            ref,
            u.CHI2_TOLERANCE,
        )
        # assertLess(a, b) passes when a < b and fails with msg
        # otherwise; in that message, :.6f prints fixed six decimals
        self.assertLess(
            abs(chi2 - ref),
            u.CHI2_TOLERANCE,
            msg=f"chi2 = {chi2:.6f} vs frozen reference {ref:.6f} "
                f"(|delta| >= {u.CHI2_TOLERANCE})",
        )

    # the method name carries the test number; pytest and unittest
    # find the method under this name on the built class
    test.__name__ = (f"test_{number}_chi2_matches_frozen_reference"
                     + ("_tatt" if tatt else ""))
    test.mpi_independent_cost = 4
    if tatt:
        test.__doc__ = (
            "The chi2 check repeated with the TATT IA model.\n\n"
            "        TATT replaces the NLA point's zero second-order\n"
            "        amplitudes with the nonzero values of TATT_POINT,\n"
            "        so the frozen TATT reference genuinely exercises\n"
            "        the tidal second-order terms.\n        ")
    else:
        test.__doc__ = (
            "chi2 at the frozen NLA point stays within 0.2 of the "
            "reference.\n\n"
            "        u.single_model_chi2 starts one worker, which\n"
            "        builds the cobaya model (CAMB plus the\n"
            "        likelihood) from the frozen configuration, checks\n"
            "        that the frozen point names exactly the\n"
            "        parameters the model samples, and returns\n"
            "        chi2 = -2 ln L at that point. The pass limit\n"
            "        CHI2_TOLERANCE = 0.2 is a chosen regression\n"
            "        tolerance for every frozen chi2: wide enough for\n"
            "        compiler and library-version noise, tight enough\n"
            "        that a code or input change is unlikely to hide\n"
            "        under it; it is not a physical detectability\n"
            "        limit. A failure means the code or the frozen\n"
            "        inputs changed the prediction.\n        ")
    return test


def _race_method(
    u,  # project test utilities
    example,  # configuration key in the project examples
    number,  # identifier used in the test report
    label,  # description of the probe and model under test
    tatt,  # activate the tidal-alignment and tidal-torquing model
):
    """Build one ten-in-a-row race-check test method.

    Arguments: as in _chi2_method.

    Returns:
      the test method, named and documented; example_suite installs
      it on the class it builds.
    """
    ia_label = "TATT" if tatt else "NLA"

    def test(self):
        # with one thread no race can occur: a process that did not
        # get the 4 threads set at the top of the test file stops here
        u.assert_omp_threads()
        # the function returns a (fresh, tenth) pair; the assignment
        # unpacks it into the two names
        fresh, tenth = u.ten_in_a_row_chi2(example, tatt=tatt)
        u.report_race_test(
            int(number.lstrip("x")),
            f"{label}, {ia_label}) race check: "
            "10 cosmologies in a row",
            fresh,
            tenth,
            u.RACE_TOLERANCE,
        )
        self.assertLess(
            abs(tenth - fresh),
            u.RACE_TOLERANCE,
            msg=f"10th-in-a-row chi2 = {tenth:.8f} vs fresh "
                f"{fresh:.8f}",
        )

    test.__name__ = (f"test_{number}_no_race_condition_ten_in_a_row"
                     + ("_tatt" if tatt else ""))
    # The ten changes and the initial prediction stay in one worker.
    test.mpi_independent_cost = 12
    if tatt:
        test.__doc__ = ("The race check repeated with the TATT IA "
                        "model.\n        ")
    else:
        test.__doc__ = (
            "The fiducial as 10th of 10 cosmologies matches a fresh "
            "run.\n\n"
            "        u.ten_in_a_row_chi2 starts one worker that\n"
            "        builds one model and evaluates on it, in order:\n"
            "        the frozen fiducial point (the fresh value), the\n"
            "        nine cosmologies of RACE_PERTURBATIONS, and the\n"
            "        fiducial again, the 10th point of the row.\n"
            "        The worker captures the actual scored vectors\n"
            "        and checks every restored entry at rtol=1e-11.\n"
            "        This separate scalar check uses RACE_TOLERANCE\n"
            "        = 1e-4. Equal scores alone would not establish\n"
            "        equal vectors: different residuals can lie on\n"
            "        the same chi-squared surface. Agreement tests\n"
            "        this sequence, not every possible race.\n        ")
    return test


def example_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    example,  # the key of u.EXAMPLES the class evaluates
    label,  # the opening of every printed report line, up to the IA model, e.g
    numbers,  # the (chi2 test, race test) numbers as strings, e.g
    tatt_numbers=None,  # the same pair for the TATT variants
):
    """Build one frozen-example test class (chi2 + race, maybe TATT).

    Arguments:
      u            = the project's cocoa_test_utils module.
      name         = the class name to build; the caller assigns the class to this same
                     module-level name, which is what pytest collects, so the test ids do
                     not change.
      example      = the key of u.EXAMPLES the class evaluates.
      label        = the opening of every printed report line, up to the IA model, e.g.
                     "example1 (cosmic shear".
      numbers      = the (chi2 test, race test) numbers as strings, e.g. ("1", "2") or
                     ("x11", "x12"); an x prefix only keeps unittest's alphabetical
                     ordering aligned with the numbering (test_11 would sort before
                     test_2) and drops out of the printed reports.
      tatt_numbers = the same pair for the TATT variants, or None for a configuration
                     without them (the cluster combinations use no TATT variant).

    Returns:
      a unittest.TestCase subclass named `name`.
    """
    # each helper returns a ready method; the dict keys must equal
    # the methods' own __name__ for unittest to find and run them
    methods = [
        _chi2_method(
            u,
            example,
            numbers[0],
            label,
            tatt=False,
        ),
        _race_method(
            u,
            example,
            numbers[1],
            label,
            tatt=False,
        ),
    ]
    if tatt_numbers is not None:
        methods.append(_chi2_method(
            u,
            example,
            tatt_numbers[0],
            label,
            tatt=True,
        ))
        methods.append(_race_method(
            u,
            example,
            tatt_numbers[1],
            label,
            tatt=True,
        ))

    @classmethod
    def setUpClass(cls):
        """Move to ROOTDIR, verify the frozen state, load the references."""
        u.require_cocoa_environment()
        u.verify_frozen()
        cls.reference = u.load_reference()

    # the class docstring names the test-number range; int(...) of
    # the x-stripped strings recovers the printed numbers
    spanned = [
        int(n.lstrip("x"))
        for n in tuple(numbers) + tuple(tatt_numbers or ())
    ]
    doc = f"""Tests {min(spanned)}-{max(spanned)}, sharing one frozen-state verification.

    setUpClass runs once before the tests: it moves to ROOTDIR,
    verifies every frozen file against the SHA-256 manifest (an edited
    frozen state must fail loudly before any physics runs), and loads
    the frozen reference chi2 values.
    """

    # type(name, bases, namespace) builds the class exactly as a
    # class statement would, with the name chosen at run time
    namespace = {"__doc__": doc, "setUpClass": setUpClass}
    for method in methods:
        namespace[method.__name__] = method
    return type(
        name,
        (unittest.TestCase,),
        namespace,
    )


def nmodels_file(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.EXAMPLES
    focused=False,  # select the separate Fisher-region reference
):
    """Return the path of an example's stored N-random-models vectors.

    generate_frozen_reference.py --nmodels writes the file; the
    manifest pins it with the rest of frozen/.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = a key of u.EXAMPLES.

    Returns:
      the path frozen/nmodels_<example>.npz.
    """
    prefix = "nmodels_focused" if focused else "nmodels"
    return os.path.join(u.FROZEN_DIR, f"{prefix}_{example}.npz")


def nmodels_current_info(
    u,  # the project's cocoa_test_utils module
    example,  # an EXAMPLES key whose provenance names the evaluation YAML
    high_accuracy=False,  # use all the numerical refinements together
):
    """Return the live evaluation of the current-prior N-models check.

    It keeps the example's survey files, parameter prescriptions,
    physical theory, IA model and MCMC accuracy: the ordinary prediction
    is the example exactly as its samplers run it. The pushed prediction
    adds the project's established likelihood accuracy settings and the
    shared higher CAMB transfer resolution, keeping any numerical CAMB
    control the example already sets higher.

    Arguments:
      u             = the project's cocoa_test_utils module.
      example       = an EXAMPLES key whose provenance names the evaluation YAML.
      high_accuracy = use all the numerical refinements together.

    Returns:
      The fully resolved Cobaya input and the evaluation's fiducial overrides.
    """
    from pathlib import Path

    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file
    from .common import HIGH_ACCURACY_CAMB_EXTRA_ARGS

    project = Path(u.TESTS_DIR).parent
    case = u.EXAMPLES[example]
    path = project / case["provenance"]
    info = yaml_load_file(str(path))
    fiducial = info.pop("sampler")["evaluate"]["override"]
    info.pop("output", None)
    info["debug"] = 30
    info["timing"] = False
    info["stop_at_error"] = True
    likelihood = info["likelihood"][case["likelihood"]]
    likelihood["print_datavector"] = False
    camb = info["theory"]["camb"]
    camb["stop_at_error"] = True
    arguments = camb["extra_args"]
    if high_accuracy:
        likelihood.update(u.HIGH_ACCURACY_LIKELIHOOD)
        # A numerical CAMB control takes the larger of the example's and
        # the pushed value, so the pushed side never lowers one; the
        # physics keys of the table (strings, booleans) are copied.
        for key, value in HIGH_ACCURACY_CAMB_EXTRA_ARGS.items():
            numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
            if numeric and key in arguments:
                arguments[key] = max(arguments[key], value)
            else:
                arguments[key] = value
    return update_info(info), fiducial


def tatt_current_info(
    u,  # the project's cocoa_test_utils module (TATT_POINT, TATT_PRIORS)
    example,  # an EXAMPLES key whose provenance names the evaluation YAML
):
    """Return the example's evaluation with TATT and its three TATT coefficients free.

    The TATT variant of an example: IA_model 1, and the coefficients
    of u.TATT_PRIORS (the TATT-only amplitudes and the source-density
    weighting, which an NLA example fixes) sampled with those priors
    and centered at u.TATT_POINT. The TATT Fisher summary and the TATT
    focused draws read this configuration.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = an EXAMPLES key whose provenance names the evaluation YAML.

    Returns:
      (info, fiducial) as nmodels_current_info.
    """
    info, fiducial = nmodels_current_info(u=u, example=example)
    info["likelihood"][u.EXAMPLES[example]["likelihood"]]["IA_model"] = 1
    for name, prior in u.TATT_PRIORS.items():
        latex = info["params"][name].get("latex", name)
        info["params"][name] = {"prior": dict(prior), "latex": latex}
        fiducial[name] = u.TATT_POINT[name]
    return info, fiducial


def _check_nmodels_sigma8_record(
    table,  # the open N-models table (numpy NpzFile)
    seeds,  # its seeds, one per slot
    previous,  # its seeds before the sigma8 step
    first,  # the first seed the sigma8 step may use
    path,  # the table path, for the error message
):
    """Check the sigma8 record of an N-models table (no model runs).

    The sigma8 step (write_nmodels_sigma8_rows) kept every slot inside
    the window and gave each other slot, in slot order, the next fresh
    seed whose point lies inside it. So:
      - a slot not marked "sigma8" keeps its previous seed and is marked
        "domain" when that seed is a domain replacement, else "";
      - the seeds of the "sigma8" slots increase in slot order, and with
        the skipped seeds they form the contiguous run first, first + 1,
        ...;
      - every finite recorded sigma8 lies inside sigma8_window (a NaN is
        a failed evaluation, kept and never redrawn).

    Raises:
      ValueError naming the table when one of these fails.
    """
    import json

    import numpy as np

    reasons = table["replacement_reason"]
    sigma8 = np.asarray(table["sigma8"], dtype=float)
    window = np.asarray(table["sigma8_window"], dtype=float)
    rejected = json.loads(str(table["rejected_seeds_json"]))
    marked = reasons == "sigma8"
    expected = np.where(previous != table["original_seeds"], "domain", "")
    run = sorted(seeds[marked].tolist() + [entry["seed"] for entry in rejected])
    finite = np.isfinite(sigma8)
    if (reasons.shape != seeds.shape or sigma8.shape != seeds.shape
            or window.shape != (2,)
            or not np.array_equal(seeds[~marked], previous[~marked])
            or not np.array_equal(reasons[~marked], expected[~marked])
            or not np.all(np.diff(seeds[marked]) > 0)
            or run != list(range(first, first + len(run)))
            or not np.all((window[0] <= sigma8[finite]) & (sigma8[finite] <= window[1]))):
        raise ValueError(f"Invalid random-model sigma8 record in {path}")


def _nmodels_table_points(
    path,  # independently saved sample coordinates and per-row source seeds
    expected_hash,  # SHA-256 of the project input table
    info,  # current resolved priors and joint hard cuts
    fiducial,  # reference values for any held parameters
    hold,  # names and prefixes fixed on the alternating held rows
    amplitude_cut,  # optional upper limit on relative clustering amplitude
):
    """Read the named stress points independently of their reference vectors.

    Retained rows keep their original row seed. Replacements use sequential
    fresh seeds beyond the original 50. The project pins the table digest,
    including the revision and hash of the source used to select the rows.

    A table with a sigma8 record (write_nmodels_sigma8_rows) carries the
    seeds before that step in previous_seeds; those pass the check above.
    The slots it replaced ("sigma8" in replacement_reason) and the seeds
    it skipped form the next contiguous run of seeds, in slot order, and
    every recorded sigma8 lies inside sigma8_window. A table without the
    record keeps the check above alone.

    A table with a Gaussian-prior record (write_nmodels_gaussian_rows)
    names its Gaussian-prior columns in gaussian_names; every row must
    come back bit for bit from draw_gaussian_prior_values with its row
    seed and the current priors.
    """
    import hashlib
    import io
    from pathlib import Path

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from .common import (
        NMODELS_COUNT,
        RANDOM_MODEL_SEED,
        draw_gaussian_prior_values,
        held_parameter,
        largest_amplitude_ratio,
    )

    data = Path(path).read_bytes()
    if expected_hash != hashlib.sha256(data).hexdigest():
        raise ValueError(f"Random-model input table has changed: {path}")
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    slots = np.arange(NMODELS_COUNT)
    original_seeds = RANDOM_MODEL_SEED + slots
    with np.load(file=io.BytesIO(data), allow_pickle=False) as table:
        names = table["names"].tolist()
        values = table["values"]
        held = table["held"]
        if sorted(prior.params) != sorted(names):
            raise ValueError(f"Random-model parameter names disagree with {path}")
        if values.shape != (NMODELS_COUNT, len(names)) or not np.isfinite(values).all():
            raise ValueError(f"Invalid random-model coordinates in {path}")
        expected_held = (1 == slots % 2) & bool(hold)
        if held.dtype != bool or not np.array_equal(held, expected_held):
            raise ValueError(f"Random-model held groups disagree with {path}")
        seeds = table["seeds"].copy()
        if seeds.shape != slots.shape or not np.array_equal(table["source_rows"], slots):
            raise ValueError(f"Random-model source rows disagree with {path}")
        # the seeds before the sigma8 step, when the table records one
        sigma8_record = "replacement_reason" in table.files
        previous = seeds
        if sigma8_record:
            previous = table["previous_seeds"].copy()
        replaced = previous != original_seeds
        fresh = RANDOM_MODEL_SEED + NMODELS_COUNT + np.arange(replaced.sum())
        if (not np.array_equal(previous[replaced], fresh)
                or not np.array_equal(table["original_seeds"], original_seeds)
                or not np.array_equal(table["replacement"], seeds != original_seeds)
                or not re.fullmatch("[0-9a-f]{40}", str(table["source_revision"]))
                or not re.fullmatch("[0-9a-f]{64}", str(table["source_sha256"]))):
            raise ValueError(f"Invalid random-model source record in {path}")
        if sigma8_record:
            _check_nmodels_sigma8_record(
                table=table,
                seeds=seeds,
                previous=previous,
                first=RANDOM_MODEL_SEED + NMODELS_COUNT + int(replaced.sum()),
                path=path,
            )
        gaussian_record = "gaussian_names" in table.files

    points = []
    for index, row in enumerate(values):
        point = dict(zip(names, row, strict=True))
        if not (0.475 > point["omegam"] and 0.89 <= point["ns"] <= 1.04):
            raise ValueError(f"Row {index + 1} outside Omega_m or ns bounds in {path}")
        ordered = np.array([point[name] for name in prior.params])
        if not np.isfinite(prior.logps(x=ordered)).all():
            raise ValueError(f"Row {index + 1} outside the current prior in {path}")
        if (amplitude_cut is not None
                and largest_amplitude_ratio(point, fiducial) > amplitude_cut):
            raise ValueError(f"Row {index + 1} exceeds the amplitude cut in {path}")
        if held[index] and any(
                point[name] != fiducial[name] for name in names
                if held_parameter(name, hold)):
            raise ValueError(f"Row {index + 1} changed a held parameter in {path}")
        # the Gaussian-prior values come back from the row seed; the
        # other values are copied by the redraw
        if gaussian_record and point != draw_gaussian_prior_values(
                info=info, point=point, seed=int(seeds[index]), prior=prior):
            raise ValueError(f"Row {index + 1}: the Gaussian-prior values do not "
                             f"come back from seed {seeds[index]} in {path}")
        points.append(point)
    return points, held.tolist()


def write_nmodels_sigma8_rows(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.NMODELS_POINT_TABLES
):
    """Replace the N-models rows outside the sigma8 window; no data vector runs.

    The pinned table (NMODELS_POINT_TABLES) keeps every slot whose CAMB
    sigma8 lies inside u.SIGMA8_WINDOW, bit for bit. Each other slot, in
    slot order, takes the next fresh seed (after every seed the table
    already used) whose point lies inside the window; a seed whose point
    lies outside is skipped and recorded.

    The per-seed draw is the domain replacement of the table: numpy's
    default_rng(seed), draw_uniform_point over the frozen boxes with
    u.NMODELS_REPLACEMENT_BOX, redraws from the same generator until the
    amplitude cut and the external priors pass, and on odd slots the
    NMODELS_HOLD parameters at the frozen point. sigma8 is evaluated on
    that final point. Before any new seed is drawn, the domain rows of
    the table are drawn again from their seeds and must agree bit for
    bit, so the draw is the one that wrote them.

    sigma8 comes from the CAMB block of the example's yaml
    (common.sigma8_window_model, u.SIGMA8_NUISANCE_PREFIX). The new table
    adds previous_seeds, replacement_reason ("", "domain" or "sigma8"),
    sigma8 (one per slot), rejected_seeds_json, sigma8_window and
    sigma8_yaml; the reader (_nmodels_table_points) checks them. The new
    digest goes into the project's pin file (u.write_focused_pin).

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = a key of u.NMODELS_POINT_TABLES.

    Returns:
      the SHA-256 digest of the new table (str).

    Raises:
      ValueError when the table already holds a sigma8 record, or a
      domain row does not come back bit for bit;
      RuntimeError when no draw passes the cuts in NMODELS_MAX_DRAWS draws.
    """
    import hashlib
    import json

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    from .common import (
        NMODELS_MAX_DRAWS,
        camb_sigma8,
        held_parameter,
        inside_sigma8_window,
        largest_amplitude_ratio,
        save_npz_deterministic,
        sigma8_window_model,
    )

    # Step 1: the pinned table, checked by its reader.
    filename, expected_hash = u.NMODELS_POINT_TABLES[example]
    path = tests_path(u, filename)
    info, fiducial = nmodels_current_info(u=u, example=example)
    hold = getattr(u, "NMODELS_HOLD", None)
    cut = getattr(u, "NMODELS_AMPLITUDE_CUT", None)
    _nmodels_table_points(
        path=path,
        expected_hash=expected_hash,
        info=info,
        fiducial=fiducial,
        hold=hold,
        amplitude_cut=cut,
    )
    with np.load(path, allow_pickle=False) as saved:
        table = {name: saved[name] for name in saved.files}
    if "replacement_reason" in table:
        raise ValueError(f"{path} already holds a sigma8 record.")
    names = table["names"].tolist()
    seeds = table["seeds"].copy()
    original = table["original_seeds"]

    # Step 2: the per-seed draw of the domain replacements.
    frozen_info = u.load_frozen_info(example, tatt=False)
    frozen_point = u.load_frozen_point(example)
    box = {}
    for name, (low, high) in u.NMODELS_REPLACEMENT_BOX.items():
        bounds = frozen_info["params"][name]["prior"]
        # None keeps the bound of the frozen box
        box[name] = (bounds["min"] if low is None else low,
                     bounds["max"] if high is None else high)
    prior = Prior(
        parameterization=Parameterization(info_params=frozen_info["params"]),
        info_prior=frozen_info.get("prior"),
    )

    def rejected(point):
        if cut is not None and largest_amplitude_ratio(point, frozen_point) > cut:
            return True
        row = np.array([point[name] for name in prior.params], dtype=float)
        return not np.isfinite(prior.logps(x=row)).all()

    def draw(seed, slot):
        rng = np.random.default_rng(seed)
        point = u.draw_uniform_point(frozen_info, example, rng, box_overrides=box)
        draws = 1
        while rejected(point):
            if draws >= NMODELS_MAX_DRAWS:
                raise RuntimeError(f"seed {seed}: no draw passes the cuts")
            point = u.draw_uniform_point(frozen_info, example, rng, box_overrides=box)
            draws += 1
        if hold is not None and 1 == slot % 2:
            for name in point:
                if held_parameter(name, hold):
                    point[name] = frozen_point[name]
        return np.array([point[name] for name in names])

    for slot in np.flatnonzero(seeds != original):
        if not np.array_equal(draw(int(seeds[slot]), slot), table["values"][slot]):
            raise ValueError(f"Slot {slot} (seed {seeds[slot]}) is not reproduced by "
                             "the domain-replacement draw.")
    print(f"N-models {example}: the {int((seeds != original).sum())} domain rows "
          "come back bit for bit from their seeds", flush=True)

    # Step 3: sigma8 at every slot, then the replacements in slot order.
    window = tuple(float(value) for value in u.SIGMA8_WINDOW)
    yaml_path = os.path.join(os.path.dirname(u.TESTS_DIR), u.EXAMPLES[example]["provenance"])
    model = sigma8_window_model(yaml_path, u.SIGMA8_NUISANCE_PREFIX)
    values = table["values"].copy()
    sigma8 = np.empty(len(seeds))
    for slot in range(len(seeds)):
        sigma8[slot] = camb_sigma8(model, dict(zip(names, values[slot])))
    reasons = np.where(seeds != original, "domain", "")
    previous = seeds.copy()
    skipped = []
    next_seed = int(max(seeds.max(), original.max())) + 1
    for slot in range(len(seeds)):
        if inside_sigma8_window(sigma8[slot], window):
            continue
        old_sigma8 = sigma8[slot]
        while True:
            row = draw(next_seed, slot)
            value = camb_sigma8(model, dict(zip(names, row)))
            if inside_sigma8_window(value, window):
                break
            skipped.append({"slot": int(slot), "seed": next_seed, "sigma8": value})
            next_seed += 1
        print(f"  slot {slot}: seed {seeds[slot]} (sigma8 {old_sigma8:.4f}) -> "
              f"{next_seed} (sigma8 {value:.4f})", flush=True)
        values[slot] = row
        seeds[slot] = next_seed
        sigma8[slot] = value
        reasons[slot] = "sigma8"
        next_seed += 1
    model.close()

    # Step 4: the new table and its pin.
    count = int((reasons == "sigma8").sum())
    table.update({
        "values": values,
        "seeds": seeds,
        "replacement": seeds != original,
        "previous_seeds": previous,
        "replacement_reason": reasons,
        "sigma8": sigma8,
        "rejected_seeds_json": np.array(json.dumps(skipped)),
        "sigma8_window": np.array(window),
        "sigma8_yaml": np.array(u.EXAMPLES[example]["provenance"]),
        "proposal": np.array(
            str(table["proposal"]) + f" Then {count} slots outside CAMB sigma8 in "
            f"[{window[0]}, {window[1]}] took, in slot order, the next fresh seed "
            f"from {int(max(previous.max(), original.max())) + 1} whose point (same "
            "draw, held slots reset) lies inside; skipped seeds are recorded."),
    })
    save_npz_deterministic(path=path, arrays=table)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"N-models {example}: {count} slots replaced, {len(skipped)} seeds skipped; "
          f"wrote {path} (SHA-256 {digest})", flush=True)
    write_pin = getattr(u, "write_focused_pin", None)
    if write_pin is None:
        print("Pin the new digest in NMODELS_POINT_TABLES of cocoa_test_utils.py.",
              flush=True)
    else:
        write_pin(filename, digest)
    return digest


def write_nmodels_gaussian_rows(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.NMODELS_POINT_TABLES
    output=None,  # None: the table in tests/ and its pin; a path: that file only
):
    """Draw the Gaussian-prior columns of the broad N-models table; no model runs.

    The pinned table (NMODELS_POINT_TABLES) kept the parameters with
    Gaussian priors (the shear calibrations and the photo-z shifts) at
    the fiducial point. This step draws them from the priors of the
    example yaml (nmodels_current_info), row by row, with the row seed
    (common.draw_gaussian_prior_values). Every other column, the seeds
    and the records stay as they are: the sigma8 window, the amplitude
    cut and the held parameters do not depend on these parameters.

    The new table adds gaussian_names (the drawn columns) and
    gaussian_yaml; its reader (_nmodels_table_points) draws every row
    again and compares.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = a key of u.NMODELS_POINT_TABLES.
      output  = None writes the table in tests/ (the run's copy in a test run) and its
                pin; a path writes that file only and prints its digest (dry runs).

    Returns:
      the SHA-256 digest of the new table (str).

    Raises:
      ValueError when the table already holds a Gaussian-prior record,
      or when the example samples no parameter with a Gaussian prior.
    """
    import hashlib

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    from .common import draw_gaussian_prior_values, save_npz_deterministic

    # Step 1: the pinned table, checked by its reader.
    filename, expected_hash = u.NMODELS_POINT_TABLES[example]
    path = tests_path(u, filename)
    info, fiducial = nmodels_current_info(u=u, example=example)
    points, _ = _nmodels_table_points(
        path=path,
        expected_hash=expected_hash,
        info=info,
        fiducial=fiducial,
        hold=getattr(u, "NMODELS_HOLD", None),
        amplitude_cut=getattr(u, "NMODELS_AMPLITUDE_CUT", None),
    )
    with np.load(path, allow_pickle=False) as saved:
        table = {name: saved[name] for name in saved.files}
    if "gaussian_names" in table:
        raise ValueError(f"{path} already holds a Gaussian-prior record.")
    names = table["names"].tolist()
    seeds = table["seeds"]

    # Step 2: the Gaussian-prior columns of every row, from its row seed.
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    values = table["values"].copy()
    for slot, point in enumerate(points):
        drawn = draw_gaussian_prior_values(info=info, point=point,
                                           seed=int(seeds[slot]), prior=prior)
        values[slot] = [drawn[name] for name in names]
    changed = np.any(values != table["values"], axis=0)
    gaussian_names = [name for name, moved in zip(names, changed) if moved]
    if not gaussian_names:
        raise ValueError(f"{example} samples no parameter with a Gaussian prior.")

    # Step 3: the new table and its pin.
    table.update({
        "values": values,
        "gaussian_names": np.array(gaussian_names),
        "gaussian_yaml": np.array(u.EXAMPLES[example]["provenance"]),
        "proposal": np.array(
            str(table["proposal"]) + " Then every parameter with a Gaussian prior "
            "was drawn from that prior of the example yaml, row by row, with "
            "numpy default_rng([row seed, 3]); the other columns stay as they are."),
    })
    destination = tests_output(u, filename) if output is None else str(output)
    os.makedirs(os.path.dirname(os.path.abspath(destination)), exist_ok=True)
    save_npz_deterministic(path=destination, arrays=table)
    digest = hashlib.sha256(open(destination, "rb").read()).hexdigest()
    print(f"N-models {example}: drew {len(gaussian_names)} Gaussian-prior columns "
          f"in {len(points)} rows; wrote {destination} (SHA-256 {digest})", flush=True)
    if output is None:
        write_pin = getattr(u, "write_focused_pin", None)
        if write_pin is None:
            print("Pin the new digest in NMODELS_POINT_TABLES of cocoa_test_utils.py.",
                  flush=True)
        else:
            write_pin(filename, digest)
    return digest


def _nmodels_focused_check_row(
    prior,  # Cobaya Prior of the current example
    order,  # column of each prior.params name in the table order
    names,  # table column names
    center,  # evaluation fiducial {name: value} of the amplitude cut
    limit,  # NMODELS_AMPLITUDE_CUT, or None
):
    """Return the row check of the focused N-models draw (prior, amplitude cut).

    The writer and the reader pass the same check to the shared
    draw_focused_rows, so both walk and reject the same proposals.

    Arguments:
      prior  = Cobaya Prior of the current example (hard cuts included).
      order  = position in the table row of each prior.params name.
      names  = table column names, in row order.
      center = evaluation fiducial {name: value}; the amplitude ratio
               (A_s/A_s,fid)(b_i/b_i,fid)^2 is measured against it.
      limit  = largest allowed amplitude ratio, or None for no cut.

    Returns:
      function(row) -> "" when the row passes, "prior" outside the
      prior, "amplitude" above the amplitude cut.
    """
    import numpy as np

    from .common import largest_amplitude_ratio

    def check_row(row):
        # row[order] lists the values in the Cobaya prior order
        if not np.isfinite(prior.logps(x=row[order])).all():
            return "prior"
        if limit is not None:
            point = dict(zip(names, row, strict=True))
            # None: the point samples no linear bias (cosmic shear)
            ratio = largest_amplitude_ratio(point, center)
            if ratio is not None and ratio > limit:
                return "amplitude"
        return ""

    return check_row


def write_nmodels_fisher_summary(
    u,  # project input paths and survey checks
    example,  # a key of u.EXAMPLES (N-models or native focused draw)
    fisher_path,  # fisher.npz of a Fisher calculation at the example's fiducial
    output,  # JSON file receiving the summary
    tatt=False,  # True: the TATT variant of the example (tatt_current_info)
):
    """Save the Fisher summary that defines a focused LCDM region.

    The focused region of an N-models example (and of the native
    integration check, write_native_focused_table) is the conditional Fisher
    Gaussian of its sampled coordinates: a coordinate the example fixes
    (w and w0pwa in a LCDM example) must sit at the Fisher center, and
    conditioning a Gaussian on its center leaves the sub-matrix of the
    other coordinates as their precision. The summary keeps only what
    the draw needs (names, center, raw precision, bounded covariance, the
    fixed coordinates and the prior bounds), so the definition is a text file
    and the large Fisher archive stays outside the repository; its path
    (relative to the Cocoa/ folder, so the record names no folder of the
    machine) and digest are kept as provenance.

    Arguments:
      u           = the project's cocoa_test_utils module.
      example     = a key of u.EXAMPLES: an N-models example, or the frozen example of
                    the native integration check (write_native_focused_table).
      fisher_path = path of the Fisher archive (keys names, center, lower, upper and
                    fisher or fisher_fine).
      output      = path of the JSON summary to write.
      tatt        = True for a TATT Fisher: the sampled parameters are those of the TATT
                    variant of the example (tatt_current_info).

    Returns:
      the SHA-256 digest of the written summary (str).

    Raises:
      ValueError when the Fisher names do not cover the sampled
      parameters, a fixed coordinate is off the Fisher center, or the
      Fisher center differs from the evaluation fiducial.
    """
    import json
    from pathlib import Path

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    from .common import cocoa_relative_path

    fisher_path = Path(fisher_path)
    if tatt:
        info, center = tatt_current_info(u=u, example=example)
    else:
        info, center = nmodels_current_info(u=u, example=example)
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    sampled = list(prior.params)
    with np.load(fisher_path, allow_pickle=False) as record:
        fisher_names = record["names"].tolist()
        fisher_center = record["center"].astype(np.float64)
        fisher_lower = record["lower"].astype(np.float64)
        fisher_upper = record["upper"].astype(np.float64)
        if "fisher" in record.files:
            matrix = record["fisher"].astype(np.float64)
        else:
            matrix = record["fisher_fine"].astype(np.float64)
    missing = []
    for name in sampled:
        if name not in fisher_names:
            missing.append(name)
    if missing:
        raise ValueError(
            f"{fisher_path}: the Fisher matrix lacks sampled parameters {missing}.",
        )
    names = []
    fixed = {}
    for position, name in enumerate(fisher_names):
        if name in sampled:
            names.append(name)
            continue
        parameter = info["params"].get(name)
        if not isinstance(parameter, dict) or "value" not in parameter:
            raise ValueError(
                f"{name} is in the Fisher matrix but neither sampled nor fixed.",
            )
        if parameter["value"] != fisher_center[position]:
            raise ValueError(
                f"{name} is fixed at {parameter['value']} but the Fisher center "
                f"is {fisher_center[position]}; recompute the Fisher matrix.",
            )
        fixed[name] = float(parameter["value"])
    columns = []
    for name in names:
        columns.append(fisher_names.index(name))
    for name, column in zip(names, columns, strict=True):
        if center[name] != fisher_center[column]:
            raise ValueError(
                f"{fisher_path}: the Fisher center of {name} differs from the "
                "evaluation fiducial of the example; recompute the Fisher matrix.",
            )
    precision = matrix[np.ix_(columns, columns)]
    sampled_lower = []
    sampled_upper = []
    prior_bounds = prior.bounds()
    for name, column in zip(names, columns, strict=True):
        prior_column = sampled.index(name)
        sampled_lower.append(max(fisher_lower[column], prior_bounds[prior_column][0]))
        sampled_upper.append(min(fisher_upper[column], prior_bounds[prior_column][1]))
    sampled_lower = np.asarray(sampled_lower, dtype=np.float64)
    sampled_upper = np.asarray(sampled_upper, dtype=np.float64)
    if np.any(sampled_lower >= sampled_upper):
        raise ValueError(f"{fisher_path}: sampled bounds have an empty intersection.")
    bounded_covariance = _bounded_native_covariance(
        info=info,
        names=names,
        center=fisher_center[columns],
        lower=sampled_lower,
        upper=sampled_upper,
        precision=precision,
    )
    lower = []
    upper = []
    for low, high in zip(sampled_lower, sampled_upper, strict=True):
        # JSON has no infinity: an open bound is written as null
        lower.append(None if not np.isfinite(low) else float(low))
        upper.append(None if not np.isfinite(high) else float(high))
    summary = {
        "example": example,
        "ia_model": "tatt" if tatt else "nla",
        "names": names,
        "center": fisher_center[columns].tolist(),
        "matrix_kind": "precision",
        "precision": precision.tolist(),
        "metric_kind": "prior_bounded_covariance",
        "bounded_covariance": bounded_covariance.tolist(),
        "fixed": fixed,
        "lower": lower,
        "upper": upper,
        "provenance": {
            "source": cocoa_relative_path(path=fisher_path, tests_dir=u.TESTS_DIR),
            "source_sha256": u.sha256_of(fisher_path),
            "method": "sub-matrix of the sampled coordinates; the fixed "
                      "coordinates sit at the Fisher center",
            "bounded_method": "independent Sobol integration of the conditional "
                              "Fisher Gaussian with prior bounds and joint hard cuts",
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # json writes each float with repr, the shortest text that reads back
    # to the same float64, so the summary is exact
    output.write_text(json.dumps(summary, indent=1) + "\n")
    digest = u.sha256_of(output)
    print(f"Wrote {output}: {len(names)} coordinates, SHA-256 {digest}", flush=True)
    return digest


def _focused_fisher_draw(
    u,  # project input paths and survey checks
    example,  # a key of u.EXAMPLES whose Evaluate yaml the summary describes
    summary_path,  # Fisher summary JSON (write_nmodels_fisher_summary)
    seed,  # seed of the Gaussian proposals
    tatt=False,  # True: the TATT variant of the example (tatt_current_info)
):
    """Draw 13 inner and 12 shell rows of an example from its Fisher summary.

    No model is built. The summary (names, center, conditional precision)
    must describe the example: its names are the sampled parameters of
    the example's Evaluate yaml, its fixed coordinates and its center are
    the example's values. Use the intersection of its bounds and the
    example prior. The joint draw uses the prior-bounded covariance.
    Each proposed row must pass
    the example's prior (hard cuts included) and the project's amplitude
    cut NMODELS_AMPLITUDE_CUT (_nmodels_focused_check_row).

    Arguments:
      u            = the project's cocoa_test_utils module.
      example      = a key of u.EXAMPLES.
      summary_path = the summary JSON (pathlib.Path).
      seed         = integer seed of the proposals.
      tatt         = True for a TATT summary (tatt_current_info).

    Returns:
      dict with "summary" (the JSON), "names", "values" (25 rows),
      "center", "precision" (the draw metric), "raw_precision",
      "bounded_covariance", "metric_kind", "mahalanobis2" (r2 of each row) and
      "drawn" (the result of draw_focused_rows).

    Raises:
      ValueError when the summary does not describe the example or the
      draw cannot fill both groups.
    """
    import json

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    from .common import draw_focused_rows

    summary = json.loads(summary_path.read_text())
    if tatt:
        info, center = tatt_current_info(u=u, example=example)
    else:
        info, center = nmodels_current_info(u=u, example=example)
    if summary.get("ia_model", "nla") != ("tatt" if tatt else "nla"):
        raise ValueError(f"{summary_path} is not the {'TATT' if tatt else 'NLA'} summary.")
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    sampled = list(prior.params)

    # Step 1: the summary must describe this example.
    names = list(summary["names"])
    if "precision" != summary["matrix_kind"] or sorted(names) != sorted(sampled):
        raise ValueError(
            f"{summary_path}: a precision over the sampled parameters of {example} "
            "is required; write it with write_nmodels_fisher_summary.",
        )
    for name, value in summary["fixed"].items():
        if info["params"][name]["value"] != value:
            raise ValueError(f"{summary_path}: {name} is fixed at another value.")
    draw_center = np.asarray(summary["center"], dtype=np.float64)
    evaluation_center = []
    for name in names:
        evaluation_center.append(center[name])
    if not np.array_equal(draw_center, evaluation_center):
        raise ValueError(
            f"{summary_path}: the Fisher center differs from the evaluation "
            "fiducial of the example; recompute the Fisher summary.",
        )
    raw_precision = np.asarray(summary["precision"], dtype=np.float64)
    metric_kind = summary.get("metric_kind", "raw_fisher_precision")
    if metric_kind == "prior_bounded_covariance":
        bounded_covariance = np.asarray(summary["bounded_covariance"], dtype=np.float64)
        if bounded_covariance.shape != raw_precision.shape:
            raise ValueError(f"{summary_path}: bounded covariance has the wrong shape.")
        precision = np.linalg.inv(bounded_covariance)
    elif metric_kind == "raw_fisher_precision":
        bounded_covariance = None
        precision = raw_precision
    else:
        raise ValueError(f"{summary_path}: unknown focused metric {metric_kind!r}.")
    # Legacy rows used the example prior only. New rows also use the
    # intersection of the summary's bounds and the sampled prior.
    prior_bounds = prior.bounds()
    lower_bounds = np.asarray([
        -np.inf if value is None else value for value in summary["lower"]
    ])
    upper_bounds = np.asarray([
        np.inf if value is None else value for value in summary["upper"]
    ])
    for index, name in enumerate(names):
        prior_position = sampled.index(name)
        lower_bounds[index] = max(lower_bounds[index], prior_bounds[prior_position][0])
        upper_bounds[index] = min(upper_bounds[index], prior_bounds[prior_position][1])
    if np.any(lower_bounds >= upper_bounds):
        raise ValueError(f"{summary_path}: sampled bounds have an empty intersection.")
    if metric_kind == "raw_fisher_precision":
        bounded_covariance = _bounded_native_covariance(
            info=info,
            names=names,
            center=draw_center,
            lower=lower_bounds,
            upper=upper_bounds,
            precision=raw_precision,
        )
        precision = np.linalg.inv(bounded_covariance)
        metric_kind = "prior_bounded_covariance"

    # Step 2: the shared draw, 13 rows inside the joint 68% region and
    # 12 between 68% and 95%.
    order = []
    for name in sampled:
        order.append(names.index(name))
    limit = getattr(u, "NMODELS_AMPLITUDE_CUT", None)
    prior_check = _nmodels_focused_check_row(
        prior=prior,
        order=order,
        names=names,
        center=center,
        limit=limit,
    )

    def check_row(row):
        if np.any(row < lower_bounds) or np.any(row > upper_bounds):
            return "bounds"
        return prior_check(row)

    lower = np.linalg.cholesky(precision)
    drawn = draw_focused_rows(
        proposal={
            "kind": "gaussian",
            "center": draw_center,
            "root": lower,
            "root_of": "precision",
        },
        check_row=check_row,
        seed=seed,
    )
    values = np.asarray(drawn["rows"])
    offsets = values - draw_center
    mahalanobis2 = np.einsum("ni,ij,nj->n", offsets, precision, offsets)

    return {
        "summary": summary,
        "names": names,
        "values": values,
        "center": draw_center,
        "precision": precision,
        "raw_precision": raw_precision,
        "bounded_covariance": bounded_covariance,
        "metric_kind": metric_kind,
        "mahalanobis2": mahalanobis2,
        "drawn": drawn,
    }


def write_nmodels_focused_table(
    u,  # project input paths and survey checks
    example,  # a key of u.NMODELS_FOCUSED_POINT_TABLES
    summary_path=None,  # Fisher summary JSON; None reads the pinned committed one
    output_dir=None,  # folder receiving the table; None writes into tests/
):
    """Draw and save the focused N-models table: 13 inner and 12 shell rows.

    The table is the input of the focused N-models check
    (test_ax99_nmodels_focused_<example>): 25 points that vary every
    sampled coordinate together near the fiducial. The region is the
    committed Fisher summary of write_nmodels_fisher_summary (names,
    center, conditional precision and prior bounds), pinned with its digest in
    u.NMODELS_FOCUSED_FISHER. The proposals are those of the shared
    draw_focused_rows with a Gaussian proposal built from the prior-bounded
    covariance,
    seed RANDOM_MODEL_SEED; a row must pass the example's prior (hard
    cuts included) and the project's amplitude cut NMODELS_AMPLITUDE_CUT.

    The broad N-models digests saved in the table are receipts. The
    payload digest of the new table is the pin of
    u.NMODELS_FOCUSED_POINT_TABLES: the reader and every consumer refuse
    a table whose payload differs. A project with a pin file
    (u.write_focused_pin) gets the new pin written there; another
    project pins the printed digest in its cocoa_test_utils.py.

    Arguments:
      u            = the project's cocoa_test_utils module.
      example      = a key of u.NMODELS_FOCUSED_POINT_TABLES.
      summary_path = a summary JSON (for a new Fisher calculation), or None for the
                     pinned committed summary.
      output_dir   = folder of the table and of its pin file (pins.json), for a dry run;
                     None writes the table into tests/ and the pin into the project's pin
                     file.

    Returns:
      the payload digest of the written table (str).

    Side effects:
      Replaces tests/<table name of u.NMODELS_FOCUSED_POINT_TABLES> (or
      the table in output_dir), writes its pin when the project has a
      pin file, and prints its old and new digests.

    Raises:
      ValueError when the committed summary differs from its pin, the
      summary names differ from the sampled parameters, a fixed value or
      the center differs from the example, or the draw cannot fill both
      groups.
    """
    import json
    from pathlib import Path

    import numpy as np

    from .common import (
        FOCUSED_INNER,
        FOCUSED_INNER_PROBABILITY,
        FOCUSED_OUTER_PROBABILITY,
        FOCUSED_SHELL,
        RANDOM_MODEL_SEED,
        cocoa_relative_path,
        focused_table_digest,
    )

    filename, pinned = u.NMODELS_FOCUSED_POINT_TABLES[example]
    tests = Path(u.TESTS_DIR)
    if summary_path is None:
        relative, expected = u.NMODELS_FOCUSED_FISHER[example]
        summary_path = Path(tests_path(u, relative))
        if u.sha256_of(summary_path) != expected:
            raise ValueError(
                f"{summary_path} differs from its pin in NMODELS_FOCUSED_FISHER.",
            )
    summary_path = Path(summary_path)
    # Steps 1-2: the shared draw (_focused_fisher_draw), 13 rows inside
    # the joint 68% region and 12 between 68% and 95%.
    seed = RANDOM_MODEL_SEED
    region = _focused_fisher_draw(
        u=u,
        example=example,
        summary_path=summary_path,
        seed=seed,
    )
    summary = region["summary"]
    names = region["names"]
    values = region["values"]
    draw_center = region["center"]
    precision = region["precision"]
    mahalanobis2 = region["mahalanobis2"]
    drawn = region["drawn"]

    # Step 3: save the table. The points depend on the summary and the
    # seed only; the summary provenance and the broad-input digests are
    # receipts (written for the reader, never compared).
    score_file = Path(tests_path(u, u.EXAMPLES[example]["nmodels_broad_scores"]))
    fixed_names = list(summary["fixed"])
    fixed_values = []
    for name in fixed_names:
        fixed_values.append(float(summary["fixed"][name]))
    record = {
        "names": np.array(names),
        "values": values,
        "center": draw_center,
        "fisher_precision": precision,
        "metric_kind": np.array(region["metric_kind"]),
        "raw_fisher_precision": region["raw_precision"],
        "fixed_names": np.array(fixed_names),
        "fixed_values": np.array(fixed_values),
        "inner": np.array(drawn["inner"], dtype=bool),
        "inner_probability": np.array(FOCUSED_INNER_PROBABILITY),
        "outer_probability": np.array(FOCUSED_OUTER_PROBABILITY),
        "inner_limit": np.array(drawn["inner_limit"]),
        "outer_limit": np.array(drawn["joint_95_limit"]),
        "mahalanobis2": mahalanobis2,
        "proposal_indices": np.array(drawn["proposal_indices"], dtype=np.int64),
        "proposals": np.array(drawn["proposals"], dtype=np.int64),
        "rejected_json": np.array(json.dumps(drawn["rejected"], sort_keys=True)),
        "seed": np.array(seed, dtype=np.int64),
        # paths relative to the Cocoa/ folder: the table names no folder
        # of the machine that wrote it; stable_path gives a run's copy
        # its committed name (both sides with symbolic links resolved)
        "summary_path": np.array(cocoa_relative_path(
            path=stable_path(summary_path),
            tests_dir=os.path.realpath(u.TESTS_DIR))),
        "summary_sha256": np.array(u.sha256_of(summary_path)),
        "fisher_path": np.array(summary["provenance"]["source"]),
        "fisher_sha256": np.array(summary["provenance"]["source_sha256"]),
        "broad_point_sha256": np.array(u.NMODELS_POINT_TABLES[example][1]),
        "broad_reference_sha256": np.array(u.sha256_of(nmodels_file(u, example))),
        "broad_scores_sha256": np.array(u.sha256_of(score_file)),
    }
    if region["bounded_covariance"] is not None:
        record["bounded_covariance"] = region["bounded_covariance"]
    path = Path(tests_output(u, filename))
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        path = Path(output_dir) / filename
    old = focused_table_digest(path) if path.is_file() else "none"
    np.savez(path, **record)
    # the pin is the digest of the payload (names, values, seed), not of
    # the .npz bytes: the receipts above may change with the same points
    digest = focused_table_digest(path)
    print(
        f"Wrote {path}: {FOCUSED_INNER} inner and {FOCUSED_SHELL} shell rows "
        f"from {drawn['proposals']} proposals, rejections {drawn['rejected']}.\n"
        f"  old payload SHA-256 {old} (pinned {pinned})\n"
        f"  new payload SHA-256 {digest}",
        flush=True,
    )
    write_pin = getattr(u, "write_focused_pin", None)
    if write_pin is None:
        print("Pin the new digest in NMODELS_FOCUSED_POINT_TABLES of "
              "cocoa_test_utils.py.", flush=True)
    elif output_dir is None:
        write_pin(filename, digest)
    else:
        write_pin(filename, digest, path=str(Path(output_dir) / "pins.json"))
    return digest


# The seed of the focused draw of the native integration check: the base
# seed 137 of the random models plus 20000, so its proposals are
# independent of the N-models draw (137) and of the E5 draw (10137).
NATIVE_FOCUSED_SEED = 20137


def write_native_focused_table(
    u,  # project input paths and survey checks
    example,  # frozen LCDM example whose model the native check builds
    summary_path,  # its LCDM conditional Fisher summary JSON
    output,  # the .npz table to write
    seed=NATIVE_FOCUSED_SEED,  # seed of the Gaussian proposals
):
    """Draw and save the 25 focused points of the native integration check.

    The native check (projection_suites._focused_native_inputs with a
    table) evaluates the frozen LCDM example at these points. The region
    is the example's prior-bounded conditional Fisher Gaussian (w0 = -1 and wa = 0
    fixed; write_nmodels_fisher_summary): 13 rows inside its joint 68%
    region and 12 between 68% and 95%, every sampled coordinate of the
    example drawn together (_focused_fisher_draw: prior, hard cuts and
    amplitude cut of the example).

    The TATT coefficients the example fixes (u.TATT_POINT names outside
    the table) are saved as the NLA and TATT values of the frozen model
    (nla_extra_json, tatt_extra_json), as in the E5 focused tables; the
    reader requires the frozen model to fix them at these values.

    A project with TATT focused points (u.NATIVE_FOCUSED_TATT) gets a
    second set of 25 rows for its TATT variants, drawn with the same
    seed from the example's TATT Fisher summary (TATT coefficients
    free, tatt_current_info): tatt_names, tatt_values, tatt_center,
    tatt_fisher_precision, tatt_inner, tatt_mahalanobis2 and the
    summary's path and digest. Then no TATT coefficient is fixed
    (tatt_extra_json is empty). The reader draws these rows again from
    the pinned summary.

    Arguments:
      u            = the project's cocoa_test_utils module.
      example      = a key of u.EXAMPLES with a frozen configuration.
      summary_path = the summary JSON.
      output       = the table to write (.npz, written with fixed zip metadata,
                     save_npz_deterministic).
      seed         = integer seed of the proposals, saved in the table.

    Returns:
      the payload digest of the table (common.focused_table_digest), the
      pin of the table.

    Raises:
      ValueError when the summary does not describe the example, a TATT
      coefficient outside the table is not fixed by the frozen model, or
      the draw cannot fill both groups.
    """
    import json
    from pathlib import Path

    import numpy as np

    from .common import (
        FOCUSED_INNER,
        FOCUSED_SHELL,
        cocoa_relative_path,
        focused_table_digest,
        save_npz_deterministic,
    )

    summary_path = Path(summary_path)
    output = Path(output)

    # Step 1: the shared draw from the summary.
    region = _focused_fisher_draw(
        u=u,
        example=example,
        summary_path=summary_path,
        seed=seed,
    )
    names = region["names"]
    summary = region["summary"]

    # Step 2: the TATT coefficients outside the table, as the frozen
    # model fixes them under NLA (tatt False) and TATT (tatt True).
    tatt_focused = getattr(u, "NATIVE_FOCUSED_TATT", {}).get(example)
    extras = {}
    for tatt in (False, True):
        if tatt and tatt_focused is not None:
            # the TATT rows below carry every TATT coefficient
            extras[tatt] = {}
            continue
        info = u.load_frozen_info(example=example, tatt=tatt)
        values = {}
        for name in u.TATT_POINT:
            if name in names:
                continue
            parameter = info["params"].get(name)
            if (not isinstance(parameter, dict) or "prior" in parameter
                    or "value" not in parameter):
                raise ValueError(
                    f"{example}: {name} is neither in {summary_path} nor fixed "
                    "by the frozen configuration.")
            values[name] = float(parameter["value"])
        extras[tatt] = values

    # Step 3: the table. Its pin is the digest of the payload (names,
    # values, seed); the other arrays are the region and receipts.
    record = {
        "names": np.array(names),
        "values": region["values"],
        "seed": np.array(seed, dtype=np.int64),
        "example": np.array(example),
        "center": region["center"],
        "fisher_precision": region["precision"],
        "metric_kind": np.array(region["metric_kind"]),
        "raw_fisher_precision": region["raw_precision"],
        "fixed_names": np.array(list(summary["fixed"])),
        "fixed_values": np.array([float(value) for value in summary["fixed"].values()]),
        "inner": np.array(region["drawn"]["inner"], dtype=bool),
        "mahalanobis2": region["mahalanobis2"],
        "proposal_indices": np.array(region["drawn"]["proposal_indices"], dtype=np.int64),
        "proposals": np.array(region["drawn"]["proposals"], dtype=np.int64),
        "rejected_json": np.array(json.dumps(region["drawn"]["rejected"], sort_keys=True)),
        "nla_extra_json": np.array(json.dumps(extras[False], sort_keys=True)),
        "tatt_extra_json": np.array(json.dumps(extras[True], sort_keys=True)),
        # paths relative to the Cocoa/ folder (stable_path gives a run's
        # copy its committed name)
        "summary_path": np.array(cocoa_relative_path(
            path=stable_path(summary_path),
            tests_dir=os.path.realpath(u.TESTS_DIR))),
        "summary_sha256": np.array(u.sha256_of(summary_path)),
        "fisher_path": np.array(summary["provenance"]["source"]),
        "fisher_sha256": np.array(summary["provenance"]["source_sha256"]),
    }
    if region["bounded_covariance"] is not None:
        record["bounded_covariance"] = region["bounded_covariance"]
    if tatt_focused is not None:
        # Step 3b: the TATT rows, from the pinned TATT Fisher summary
        tatt_summary = Path(u.test_input(tatt_focused))
        if not tatt_summary.is_file() or u.sha256_of(tatt_summary) != u.focused_pin(tatt_focused):
            raise ValueError(
                f"{tatt_summary} is missing or differs from its pin; compute the TATT "
                "Fisher first (fisher_region.py compute --kind nmodels --model tatt).")
        tatt_region = _focused_fisher_draw(
            u=u,
            example=example,
            summary_path=tatt_summary,
            seed=seed,
            tatt=True,
        )
        record.update({
            "tatt_names": np.array(tatt_region["names"]),
            "tatt_values": tatt_region["values"],
            "tatt_center": tatt_region["center"],
            "tatt_fisher_precision": tatt_region["precision"],
            "tatt_metric_kind": np.array(tatt_region["metric_kind"]),
            "tatt_raw_fisher_precision": tatt_region["raw_precision"],
            "tatt_inner": np.array(tatt_region["drawn"]["inner"], dtype=bool),
            "tatt_mahalanobis2": tatt_region["mahalanobis2"],
            "tatt_proposal_indices": np.array(tatt_region["drawn"]["proposal_indices"],
                                              dtype=np.int64),
            "tatt_summary_path": np.array(cocoa_relative_path(
                path=stable_path(tatt_summary),
                tests_dir=os.path.realpath(u.TESTS_DIR))),
            "tatt_summary_sha256": np.array(u.sha256_of(tatt_summary)),
        })
        if tatt_region["bounded_covariance"] is not None:
            record["tatt_bounded_covariance"] = tatt_region["bounded_covariance"]
    old = focused_table_digest(output) if output.is_file() else "none"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_npz_deterministic(path=output, arrays=record)
    digest = focused_table_digest(output)
    print(
        f"Wrote {output}: {FOCUSED_INNER} inner and {FOCUSED_SHELL} shell rows "
        f"of {example} from {region['drawn']['proposals']} proposals (seed {seed}), "
        f"rejections {region['drawn']['rejected']}.\n"
        f"  old payload SHA-256 {old}\n"
        f"  new payload SHA-256 {digest}",
        flush=True,
    )
    return digest


def nmodels_focused_points(
    u,  # project input paths and survey checks
    example,  # production likelihood evaluated at the focused points
):
    """Read the complete Fisher-region draws for this example.

    The table (written by write_nmodels_focused_table) pins the
    draw metric, raw conditional Fisher precision, the original broad reference and the
    50 published scores. The reader checks the actual resolved prior,
    including correlated hard cuts, and the two groups of the focused
    sample: 13 rows inside the joint 68% Fisher region and 12 between
    the joint 68% and 95% regions. It then replays the draw with the
    shared draw_focused_rows: the accepted proposal numbers, the
    rejection counts and the group flags must match the table exactly,
    the rows to rounding.
    """
    import json

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from cobaya.yaml import yaml_load_file

    from .common import (
        FOCUSED_INNER,
        FOCUSED_INNER_PROBABILITY,
        FOCUSED_OUTER_PROBABILITY,
        FOCUSED_REPLAY_RTOL,
        FOCUSED_SHELL,
        check_focused_groups,
        draw_focused_rows,
        focused_table_digest,
    )

    filename, digest = u.NMODELS_FOCUSED_POINT_TABLES[example]
    table = tests_path(u, filename)
    # the pin covers the payload (names, values, seed), not the receipts
    assert focused_table_digest(table) == digest, f"Changed focused input: {table}"
    info, center = nmodels_current_info(u=u, example=example)
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    count = FOCUSED_INNER + FOCUSED_SHELL
    with np.load(table, allow_pickle=False) as data:
        names = data["names"].tolist()
        values = data["values"]
        assert set(names) == set(prior.params) == set(center)
        assert len(names) == len(center) and (count, len(names)) == values.shape
        assert np.isfinite(values).all() and np.all(np.ptp(values, axis=0) > 0)
        evaluation_center = [center[n] for n in names]
        if "evaluation_center" in data or "benchmark_sha256" in data:
            # A separate diagnostic fiducial must match the published benchmark.
            np.testing.assert_array_equal(data["evaluation_center"], evaluation_center)
            # data["benchmark_sha256"] (raw yaml bytes) is a receipt; the
            # parsed overrides are compared with the center below
            benchmark = os.path.join(u.TESTS_DIR, "fisher_reference", "3x2pt", "benchmark.yaml")
            overrides = yaml_load_file(benchmark)["sampler"]["evaluate"]["override"]
            np.testing.assert_array_equal(data["center"], [overrides[n] for n in names])
        else:
            np.testing.assert_array_equal(data["center"], evaluation_center)
        for name, value in zip(data["fixed_names"], data["fixed_values"], strict=True):
            assert info["params"][name]["value"] == value
        draw_center = data["center"].copy()
        precision = data["fisher_precision"].copy()
        metric_kind = "raw_fisher_precision"
        if "metric_kind" in data.files:
            metric_kind = str(data["metric_kind"].item())
        if metric_kind == "prior_bounded_covariance":
            raw_precision = data["raw_fisher_precision"].copy()
            saved_bounded_covariance = data["bounded_covariance"].copy()
            if raw_precision.shape != precision.shape:
                raise ValueError(f"{table}: raw Fisher precision has the wrong shape.")
        elif metric_kind != "raw_fisher_precision":
            raise ValueError(f"{table}: unknown focused metric {metric_kind!r}.")
        inner = data["inner"].copy()
        seed = int(data["seed"])
        proposal_indices = data["proposal_indices"].tolist()
        rejected = json.loads(data["rejected_json"].item())
        assert FOCUSED_INNER_PROBABILITY == data["inner_probability"]
        assert FOCUSED_OUTER_PROBABILITY == data["outer_probability"]
        offsets = values - draw_center
        distances = np.einsum("ni,ij,nj->n", offsets, precision, offsets)
        np.testing.assert_allclose(distances, data["mahalanobis2"], rtol=1e-10)
        assert np.all(np.diff(data["proposal_indices"]) > 0)
        # broad_reference_sha256, broad_point_sha256 and broad_scores_sha256
        # are receipts: the focused draw depends on the Fisher matrix, the
        # center and the seed only, so a new broad reference never
        # invalidates the focused table

    # The two groups: 13 rows inside the joint 68% Fisher region and 12
    # between 68% and 95%, in the dimension of the table.
    check_focused_groups(
        radius2=distances,
        dimension=len(names),
        label=table,
        inner=inner,
    )

    # Replay the draw with the writer's function, proposal and checks.
    # A marked table uses the inverse bounded covariance. An unmarked
    # stored table retains its original conditional Fisher precision.
    order = [names.index(name) for name in prior.params]
    check_row = _nmodels_focused_check_row(
        prior=prior,
        order=order,
        names=names,
        center=center,
        limit=getattr(u, "NMODELS_AMPLITUDE_CUT", None),
    )
    if metric_kind == "prior_bounded_covariance":
        from pathlib import Path

        summary_path = Path(tests_path(u, u.NMODELS_FOCUSED_FISHER[example][0]))
        if u.sha256_of(summary_path) != u.NMODELS_FOCUSED_FISHER[example][1]:
            raise ValueError(f"{table}: bounded Fisher summary differs from its pin.")
        summary = json.loads(summary_path.read_text())
        np.testing.assert_array_equal(raw_precision, summary["precision"])
        lower_bounds = np.asarray([
            -np.inf if value is None else value for value in summary["lower"]
        ])
        upper_bounds = np.asarray([
            np.inf if value is None else value for value in summary["upper"]
        ])
        prior_bounds = prior.bounds()
        for index, name in enumerate(names):
            prior_position = list(prior.params).index(name)
            lower_bounds[index] = max(lower_bounds[index], prior_bounds[prior_position][0])
            upper_bounds[index] = min(upper_bounds[index], prior_bounds[prior_position][1])
        if summary.get("metric_kind", "raw_fisher_precision") == metric_kind:
            bounded_covariance = np.asarray(summary["bounded_covariance"])
        elif summary.get("metric_kind", "raw_fisher_precision") == "raw_fisher_precision":
            bounded_covariance = _bounded_native_covariance(
                info=info,
                names=names,
                center=draw_center,
                lower=lower_bounds,
                upper=upper_bounds,
                precision=raw_precision,
            )
        else:
            raise ValueError(f"{table}: bounded Fisher summary has another metric.")
        covariance_scale = np.sqrt(np.outer(
            np.diag(bounded_covariance), np.diag(bounded_covariance)
        ))
        np.testing.assert_allclose(
            saved_bounded_covariance / covariance_scale,
            bounded_covariance / covariance_scale,
            rtol=1.e-9,
            atol=1.e-10,
        )
        metric_scale = np.sqrt(np.outer(np.diag(precision), np.diag(precision)))
        np.testing.assert_allclose(
            precision / metric_scale,
            np.linalg.inv(bounded_covariance) / metric_scale,
            rtol=1.e-9,
            atol=1.e-10,
        )
        prior_check = check_row

        def check_row(row):
            if np.any(row < lower_bounds) or np.any(row > upper_bounds):
                return "bounds"
            return prior_check(row)
    drawn = draw_focused_rows(
        proposal={
            "kind": "gaussian",
            "center": draw_center,
            "root": np.linalg.cholesky(precision),
            "root_of": "precision",
        },
        check_row=check_row,
        seed=seed,
    )
    assert drawn["proposal_indices"] == proposal_indices, "Changed Fisher proposal."
    assert drawn["rejected"] == rejected, "Changed Fisher rejection counts."
    np.testing.assert_array_equal(drawn["inner"], inner)
    # Different BLAS implementations round the Cholesky factor and the
    # triangular solve differently (~1e-14); the walk above is exact.
    # Always evaluate the published cosmological coordinates.
    np.testing.assert_allclose(drawn["rows"], values, rtol=FOCUSED_REPLAY_RTOL, atol=0)
    points = []
    for row in values:
        # dict(zip(...)) pairs the i-th name with the i-th value
        points.append(dict(zip(names, row, strict=True)))
    return points, [False] * len(points)


def _check_focused_distances(
    distances,  # prediction distances in the order of the focused draws
    limit,  # maximum allowed prediction distance, strictly excluded
):
    """Identify all Fisher-region rows that miss the accuracy requirement."""
    failures = []
    for row, distance in enumerate(distances, start=1):
        if not 0.0 <= distance < limit:
            failures.append(row)
    if failures:
        raise AssertionError(f"Focused rows outside [0, {limit}): {failures}")


def nmodels_draw(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.EXAMPLES
):
    """Return the fixed N-random-models points of one example.

    Projects with a pinned input table use its recorded sample coordinates.
    Other projects sample their resolved Cobaya prior or use the recorded
    stress design with held parameters. The test and reference
    generator share this function.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = a key of u.EXAMPLES.

    Returns:
      (points, held), sampled parameter dictionaries and hold flags.
    """
    table = getattr(u, "NMODELS_POINT_TABLES", {}).get(example)
    if table is not None:
        filename, expected_hash = table
        info, fiducial = nmodels_current_info(u=u, example=example)
        return _nmodels_table_points(
            path=tests_path(u, filename),
            expected_hash=expected_hash,
            info=info,
            fiducial=fiducial,
            hold=getattr(u, "NMODELS_HOLD", None),
            amplitude_cut=getattr(u, "NMODELS_AMPLITUDE_CUT", None),
        )
    if getattr(
        u,
        "NMODELS_CURRENT_PRIOR",
        False,
    ):
        from .common import draw_nmodels_prior_rows

        info, _ = nmodels_current_info(u=u, example=example)
        names, values = draw_nmodels_prior_rows(info=info)
        points = [
            dict(zip(
                names,
                row,
                strict=True,
            ))
            for row in values
        ]
        return points, [False] * len(points)
    return u.nmodels_points(
        example,
        box_overrides=getattr(
            u,
            "NMODELS_BOX",
            None,
        ),
        hold=getattr(
            u,
            "NMODELS_HOLD",
            None,
        ),
        amplitude_cut=getattr(
            u,
            "NMODELS_AMPLITUDE_CUT",
            None,
        ),
    )


def nmodels_vectors(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.EXAMPLES
    points,  # the {sampled name: value} points
    high_accuracy,  # True builds the model with the project's pushed accuracy settings
    expected_precision=None,  # saved masked inverse covariance
):
    """Return the masked theory vector of every point, from one model.

    One cobaya model is built for the whole list and each point costs
    one evaluation. The compiled interface holds one model at a time,
    so the default and the high-accuracy vectors come from two
    separate calls, never from two live models.

    Arguments:
      u                  = the project's cocoa_test_utils module.
      example            = a key of u.EXAMPLES.
      points             = the {sampled name: value} points.
      high_accuracy      = True builds the model with the project's pushed accuracy
                           settings, False with ordinary settings.
      expected_precision = saved masked inverse covariance. The current-prior replay
                           checks this before calculating any vectors.

    Returns:
      (vectors, inv_cov): a (len(points), n) float64 array of masked
      theory vectors, and the (n, n) masked inverse covariance of the
      frozen data set.

    Raises:
      AssertionError when a point and the model disagree on the
      sampled parameters (the likelihood or theory code changed its
      parameters since the freeze).
    """
    from contextlib import chdir, nullcontext
    import time

    import numpy as np

    ci = _interface(u)
    masked_vector = _masked_vector_fn(u, ci)
    current = getattr(
        u,
        "NMODELS_CURRENT_PRIOR",
        False,
    )
    if current:
        info, _ = nmodels_current_info(
            u=u,
            example=example,
            high_accuracy=high_accuracy,
        )
        where = chdir(os.environ["ROOTDIR"])
    else:
        info = u.load_frozen_info(
            example,
            tatt=False,
            high_accuracy=high_accuracy,
        )
        where = nullcontext()
    if high_accuracy:
        label = "high-accuracy"
    else:
        label = "default-settings"
    print(f"  building the {label} model of {example} ...", flush=True)
    start = time.time()
    with where, u.make_model(info) as model:
        print(f"  built in {time.time() - start:.0f} s", flush=True)
        inv_cov = np.array(ci.get_inv_cov_masked(), dtype="float64")
        if expected_precision is not None:
            np.testing.assert_allclose(
                inv_cov,
                expected_precision,
                rtol=1e-10,
                atol=1e-12,
            )
        if current:
            like_name = u.EXAMPLES[example]["likelihood"]
            like = model.likelihood[like_name]
            options = info["likelihood"][like_name]
            effective = {}
            for name in u.HIGH_ACCURACY_LIKELIHOOD:
                effective[name] = getattr(like, name)
                assert effective[name] == options[name], (
                    example,
                    name,
                    effective[name],
                )
            print(f"  native controls {effective}", flush=True)
        sampled = set(model.parameterization.sampled_params())
        vectors = []
        for index, point in enumerate(points):
            if sampled != set(point):
                raise AssertionError(
                    "sampled-parameter set differs from the saved point:\n"
                    f"  new: {sorted(sampled - set(point))}\n"
                    f"  gone: {sorted(set(point) - sampled)}",
                )
            start = time.time()
            u.evaluate_chi2(model, point)
            vector = np.array(masked_vector(), dtype="float64")
            if vector.shape != (len(inv_cov),) or not np.isfinite(vector).all():
                raise ValueError(
                    f"{example} model {index + 1} returned an invalid vector.",
                )
            vectors.append(vector)
            if current and 0 == index:
                from ctypes import CDLL

                from threadpoolctl import threadpool_info

                _, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
                params = transfer.Params
                requested = info["theory"]["camb"]["extra_args"]
                boost = params.Accuracy.AccuracyBoost
                spacing = params.Transfer.k_per_logint
                assert boost == requested["AccuracyBoost"]
                assert spacing == requested["k_per_logint"]
                assert params.Transfer.kmax >= requested["kmax"]
                print(
                    f"  CAMB boost={boost:g}, k_per_logint={spacing}, "
                    f"requested/effective kmax={requested['kmax']:g}/"
                    f"{params.Transfer.kmax:g}",
                    flush=True,
                )
                native_threads = CDLL(ci.__file__).omp_get_max_threads()
                blas = {
                    pool["num_threads"]
                    for pool in threadpool_info()
                    if "blas" == pool["user_api"]
                }
                print(
                    f"  native OpenMP={native_threads}, BLAS={sorted(blas)}",
                    flush=True,
                )
                expected_threads = int(os.environ["OMP_NUM_THREADS"])
                assert native_threads == expected_threads and blas == {1}, (
                    f"{example}: measured OpenMP={native_threads}, BLAS={sorted(blas)}. "
                    f"Expected OpenMP={expected_threads} and BLAS=[1]."
                )
            print(
                f"  model {index + 1}/{len(points)}: {label} vector "
                f"({time.time() - start:.1f} s)",
                flush=True,
            )
    return np.array(vectors), inv_cov


def _nmodels_figure_dir():
    """Return the folder the N-random-models figure is written into.

    COCOA_ACCURACY_NMODELS_FIGURES names it. Unset, the figure goes
    into the system temporary folder, so an ordinary test run changes
    no project file. The check calls this before evaluating any model,
    so a wrong folder fails in seconds, not after minutes of models.

    Returns:
      the folder path.

    Raises:
      AssertionError when the named folder does not exist.
    """
    import tempfile

    figure_dir = os.environ.get("COCOA_ACCURACY_NMODELS_FIGURES", "")
    if "" == figure_dir:
        return tempfile.gettempdir()
    if not os.path.isdir(figure_dir):
        raise AssertionError(
            f"COCOA_ACCURACY_NMODELS_FIGURES={figure_dir!r} is not an "
            "existing folder: create it, or unset the variable to write "
            "the figure into the system temporary folder",
        )
    return figure_dir


def _nmodels_figure(
    u,  # the project's cocoa_test_utils module
    example,  # configuration key in the project examples
    points,  # the drawn points, one {name: value} dict per model
    deltas,  # the per-model delta chi2, in the same order
    figure_dir,  # the folder of _nmodels_figure_dir
    seed,  # the seed base of the points
    limit,  # the delta chi2 of the dashed line
    held=None,  # flags for points with selected parameters held fixed
    focused=None,  # flags for the additional full-coordinate Fisher draws
    case=None,  # None, or the check's label of the example
    fiducial=None,  # saved center for a redraw without resolving a model configuration
):
    """Draw the N-random-models figure of one example; return its path.

    The file name carries the example and the seed base, so the figure
    names how to redraw its points. matplotlib is imported here, inside
    the call, so importing the suites never loads it.

    Arguments:
      u          = the project's cocoa_test_utils module.
      example    = the key of u.EXAMPLES the models were drawn for.
      points     = the drawn points, one {name: value} dict per model.
      deltas     = the per-model delta chi2, in the same order.
      held       = None, or one bool per model: True for a model that kept the hold list
                   at the frozen point.
      focused    = optional flags for the additional Fisher-region points.
      fiducial   = saved parameter center, or None to read the configuration.

      seed       = the seed base of the points.
      limit      = the delta chi2 of the dashed line.
      case       = None, or the check's label of the example (for instance "example4
                   (Delta z = 0.2, NLA)"); with the project name, the number of models
                   and the seed base it titles the figure.

      figure_dir = the folder of _nmodels_figure_dir.

    Returns:
      the PNG path, or the score record's path when the project draws
      no broad-only figure (NMODELS_BROAD_FIGURE = False).
    """
    import matplotlib
    import numpy as np

    from . import figures

    prefix = "accuracy_nmodels" if focused is None else "accuracy_nmodels75"
    path = os.path.join(figure_dir, f"{prefix}_{example}_seed{seed}.png")
    # A project whose 75-point figure (broad and focused draws) contains
    # the broad-only figure sets NMODELS_BROAD_FIGURE = False: the broad
    # check then writes its score record but no PNG.
    draw = focused is not None or getattr(u, "NMODELS_BROAD_FIGURE", True)
    if case is None:
        case = example
    color_ceiling = figures.NMODELS_COLOR_CEILING
    color_floor = None
    extend = "max"
    data_path = None
    current = getattr(
        u,
        "NMODELS_CURRENT_PRIOR",
        False,
    )
    if current:
        if fiducial is None:
            _, fiducial = nmodels_current_info(u=u, example=example)
        label = case
    else:
        if fiducial is None:
            fiducial = u.load_frozen_point(example)
        project = os.path.basename(os.path.dirname(u.TESTS_DIR))
        label = (f"{project}, {case.replace('Delta z', 'Δz')}: "
                 f"{len(points)} models, seed base {seed}")
    fisher_panel = None
    contour = "nmodels_fisher" if focused is None else "nmodels_focused_fisher"
    reference = u.EXAMPLES[example].get(contour)
    # The table owns the draw covariance even when the input summary
    # predates the bounded integration. Use it for both plotted planes.
    table_ref = getattr(u, "NMODELS_FOCUSED_POINT_TABLES", {}).get(example)
    bounded_table = None
    if focused is not None and table_ref is not None:
        table_path = tests_path(u, table_ref[0])
        with np.load(table_path, allow_pickle=False) as table:
            if "bounded_covariance" in table.files:
                bounded_table = table_path
    if bounded_table is not None:
        fisher_panel = figures.summary_ellipses(
            path=bounded_table,
            pair=("omegam", "As_1e9"),
        )
    elif reference is not None:
        fisher_panel = figures.saved_nmodels_fisher_panel(
            path=tests_path(u, reference),
        )
    # the intrinsic-alignment panel: the project's NMODELS_IA_PAIR, labeled
    # with the latex of its params yamls, with the ellipses of the
    # focused N-models Fisher summary when it is committed
    ia_pair = getattr(u, "NMODELS_IA_PAIR", None)
    ia_labels = {}
    ia_panel = None
    if ia_pair is not None and fisher_panel is not None:
        from cobaya.yaml import yaml_load_file

        project_dir = os.path.dirname(u.TESTS_DIR)
        likelihood_dir = os.path.join(project_dir, "likelihood")
        for name in sorted(os.listdir(likelihood_dir)):
            if name.startswith("params_") and name.endswith(".yaml"):
                blocks = yaml_load_file(os.path.join(likelihood_dir, name)) or {}
                for parameter in ia_pair:
                    block = blocks.get(parameter)
                    if isinstance(block, dict) and "latex" in block:
                        ia_labels[parameter] = "$" + block["latex"] + "$"
        summary = getattr(u, "NMODELS_FOCUSED_FISHER", {}).get(example)
        if bounded_table is not None:
            ia_panel = figures.summary_ellipses(
                path=bounded_table,
                pair=tuple(ia_pair),
            )
        elif summary is not None and os.path.isfile(tests_path(u, summary[0])):
            ia_panel = figures.summary_ellipses(
                path=tests_path(u, summary[0]),
                pair=tuple(ia_pair),
            )
    if current or fisher_panel is not None:
        # the shared delta chi2 color scale, arrows at both ends
        color_floor, color_ceiling = figures.DELTA_CHI2_COLOR_RANGE
        extend = "both"
        data_path = os.path.splitext(path)[0] + ".txt"
    if not draw and data_path is None:
        raise ValueError(
            "NMODELS_BROAD_FIGURE = False writes only the score record, and this "
            "example has none (no committed nmodels_fisher contour and no "
            "NMODELS_CURRENT_PRIOR)")
    # the score record lists every CosmoLike and CAMB setting of the
    # ordinary and of the pushed prediction, class defaults included
    data_header = None
    if data_path is not None:
        data_header = _nmodels_settings_lines(
            u=u,
            example=example,
            current=current,
        )
    with matplotlib.rc_context():
        if current:
            # Match the other current survey figures without changing the legacy style.
            matplotlib.rcParams['mathtext.fontset'] = 'stix'
            matplotlib.rcParams['font.family'] = 'STIXGeneral'
            matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
            matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
            matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
            matplotlib.rcParams['xtick.bottom'] = True
            matplotlib.rcParams['xtick.top'] = False
            matplotlib.rcParams['ytick.right'] = False
            matplotlib.rcParams['axes.edgecolor'] = 'black'
            matplotlib.rcParams['axes.linewidth'] = '1.0'
            matplotlib.rcParams['axes.labelsize'] = 'medium'
            matplotlib.rcParams['axes.grid'] = True
            matplotlib.rcParams['grid.linewidth'] = '0.0'
            matplotlib.rcParams['grid.alpha'] = '0.18'
            matplotlib.rcParams['grid.color'] = 'lightgray'
            matplotlib.rcParams['legend.labelspacing'] = 0.77
            matplotlib.rcParams['savefig.bbox'] = 'tight'
            matplotlib.rcParams['savefig.format'] = 'pdf'
        figures.random_models_triangle(
            points=points,
            deltas=deltas,
            fiducial=fiducial,
            path=path if draw else None,
            limit=limit,
            held=held,
            label=label,
            colorbarlabel=r"$\Delta\chi^2$",
            color_ceiling=color_ceiling,
            color_floor=color_floor,
            colorbar_extend=extend,
            ia_pair=ia_pair,
            ia_labels=ia_labels,
            ia_panel=ia_panel,
            data_path=data_path,
            fisher_panel=fisher_panel,
            focused=focused,
            data_header=data_header,
        )
    if not draw:
        return data_path
    return path


def _nmodels_settings_lines(
    u,  # the project's cocoa_test_utils module
    example,  # configuration key in the project examples
    current,  # True: NMODELS_CURRENT_PRIOR (the evaluation yaml); False: frozen
):
    """Return the settings lines of the N-models score record.

    The ordinary prediction is the example as its samplers run it; the
    pushed prediction adds the high-accuracy settings. Both come from
    the same functions the check evaluates (nmodels_current_info, or the
    frozen configuration), resolved, so a class default appears with its
    value. Records only: no number of the check depends on these lines.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = the key of u.EXAMPLES.
      current = whether the check reads the current evaluation yaml.

    Returns:
      list of text lines, "ordinary setting ..." then "pushed setting ...".
    """
    from .baseline_yamls import settings_lines

    likelihood_name = u.EXAMPLES[example]["likelihood"]
    lines = []
    for label, high_accuracy in (("ordinary", False), ("pushed", True)):
        if current:
            info, _ = nmodels_current_info(
                u=u,
                example=example,
                high_accuracy=high_accuracy,
            )
        else:
            info = u.load_frozen_info(
                example,
                tatt=False,
                high_accuracy=high_accuracy,
            )
        for line in settings_lines(info=info, likelihood_name=likelihood_name):
            lines.append(label + " " + line)
    return lines


def _knob_scans(knobs):
    """Keep the ordinary selector and expose its individual cases to MPI."""
    if not knobs or "1" != os.environ.get("COCOA_MPI_CLASSES"):
        return [("", knobs)]

    scans = []
    for index, knob in enumerate(knobs, start=1):
        label = re.sub(r"[^a-zA-Z0-9_]+", "_", knob[0]).strip("_")
        scans.append((f"[{index:02}_{label}]", [knob]))
    return scans


def accuracy_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    checks,  # numerical accuracy cases used to create the test methods
    knob_scan=None,  # the EXAMPLES key the one-knob-at-a-time scan evaluates
):
    """Build the accuracy-advisory class (A-checks, K-scan, N-models).

    Arguments:
      u         = the project's cocoa_test_utils module.
      name      = the class name to build; the caller assigns the class to this same
                  module-level name, so pytest collects unchanged test ids.
      checks    = one (method_name, advisory, example, tatt, label) tuple per A-check:
                  the full collected method name (e.g. "test_a1_cosmic_shear_nla"), the
                  printed advisory label (e.g. "A1"), the key of u.EXAMPLES, the IA-model
                  flag, and the printed report line (e.g. "example1 (cosmic shear,
                  NLA)").
      knob_scan = the EXAMPLES key the one-knob-at-a-time scan evaluates (the method
                  test_a0_one_knob_at_a_time, computing an ordinary NLA prediction), a
                  tuple of keys for one scan per example (the first keeps that name, each
                  further key adds test_a0_one_knob_at_a_time_<key>), or None for a
                  project without the scan.

    The N-random-models check (test_ax99_nmodels, one per example) is
    configured in the project's cocoa_test_utils, which
    generate_frozen_reference.py --nmodels also reads:
      NMODELS_EXAMPLES      = (EXAMPLES key, display label) pairs, or
                              () for a project without the check; the
                              first keeps the name test_ax99_nmodels,
                              each further key adds
                              test_ax99_nmodels_<key>.
      NMODELS_LIMIT         = None keeps the check advisory (finite
                              deltas only); a number makes every
                              model's |delta chi2| stay below it.
      NMODELS_CURRENT_PRIOR = True uses the corresponding current
                              evaluation as its samplers run it (CAMB
                              settings and IA model included) and all
                              its sampled priors.
      NMODELS_BOX, NMODELS_HOLD, NMODELS_AMPLITUDE_CUT
                            = the draw settings of nmodels_points.

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    class TestAccuracy(unittest.TestCase):
        """The advisory accuracy checks, one test method each.

        They share one frozen-state verification (setUpClass) and one
        implementation (_accuracy_check), which evaluates a
        configuration in a worker subprocess and prints the report
        block. For the A-checks and the K scan there is no pass/fail
        on the size of the delta: how much numerical error an
        analysis tolerates is a judgment call, so only a broken
        evaluation fails. The N-random-models check on this class is
        the exception: with NMODELS_LIMIT set it enforces that bound
        on every model's delta.
        """

        # @classmethod is a decorator (a line starting with @ that
        # wraps the function defined below it): it hands the method
        # the class itself (cls), not an instance; unittest calls
        # setUpClass once before the first test of the class
        @classmethod
        def setUpClass(cls):
            """Verify the frozen inputs and create private space for ordinary vectors."""
            import tempfile

            u.require_cocoa_environment()
            u.verify_frozen()
            scratch = tempfile.TemporaryDirectory(prefix="cocoa_fiducial_vectors_")
            cls.addClassCleanup(scratch.cleanup)
            cls.reference_dir = scratch.name
            cls.reference_paths = {}

        def _ordinary_vector(
            self,
            example,  # frozen configuration key
            tatt,  # True selects the tidal-alignment and tidal-torquing model
        ):
            """Evaluate once per probe and IA model, including single-test runs."""
            key = (example, tatt)
            if key not in self.reference_paths:
                suffix = "tatt" if tatt else "nla"
                path = os.path.join(self.reference_dir, f"{example}_{suffix}.npz")
                u._run_isolated(
                    function="prediction",
                    example=example,
                    tatt=tatt,
                    reference_path=path,
                )
                self.reference_paths[key] = path
            return self.reference_paths[key]

        def _accuracy_check(
            self,
            check,  # advisory check identifier
            example,  # frozen configuration key
            tatt,  # True selects the tidal-alignment and tidal-torquing model
            label,  # probe and IA model shown in the report
        ):
            """Compare ordinary and pushed predictions at the same frozen point.

            Both workers use the same mask, precision, physical parameters and
            likelihood. Their dimensionless distance is delta.T @ precision @
            delta, where delta is the difference of the two theory vectors.
            """
            distance = u._run_isolated(
                function="prediction",
                example=example,
                tatt=tatt,
                high_accuracy=True,
                reference_path=self._ordinary_vector(example=example, tatt=tatt),
            )
            print(
                f"  {check}: {label}: prediction delta chi2 = {distance:.6g}",
                flush=True,
            )

    # the A-check methods: one small closure per roster row, named
    # by the row's method_name so the collected ids do not change
    def make_check(
        check_name,  # test method name
        advisory,  # identifier in the advisory report
        example,  # configuration key in the project examples
        tatt,  # activate the tidal-alignment and tidal-torquing model
        label,  # probe and configuration shown in the report
    ):
        def test(self):
            self._accuracy_check(
                advisory,
                example,
                tatt,
                label,
            )
        test.__name__ = check_name
        test.mpi_independent_cost = 16
        test.__doc__ = (f"{advisory}: {label}, default vs high "
                        "accuracy.\n        ")
        return test

    for row in checks:
        method = make_check(*row)
        setattr(
            TestAccuracy,
            method.__name__,
            method,
        )

    # One scan per bound example. Only the distributed run lists
    # the refinements as individual tests.
    scans = ((knob_scan,) if isinstance(knob_scan, str)
             else tuple(knob_scan or ()))

    def make_scan(
        example,  # frozen configuration key
        knobs,  # the full serial scan or a single MPI refinement
    ):
        """Bind each probe and its refinements before collection."""
        def test_a0_one_knob_at_a_time(self):
            """Report each knob's prediction distance from one ordinary NLA vector."""
            reference = self._ordinary_vector(example=example, tatt=False)
            for (
                label,
                _,
                _,
            ) in knobs:
                distance = u._run_isolated(
                    function="prediction",
                    example=example,
                    tatt=False,
                    knob=label,
                    reference_path=reference,
                )
                print(
                    f"  {example}, {label}: prediction delta chi2 = {distance:.6g}",
                    flush=True,
                )
        return test_a0_one_knob_at_a_time

    for k, example in enumerate(scans):
        base = "test_a0_one_knob_at_a_time"
        if k:
            base += f"_{example}"
        for suffix, knobs in _knob_scans(u.ACCURACY_KNOBS):
            method = make_scan(example=example, knobs=knobs)
            method.__name__ = base + suffix
            method.mpi_independent_cost = 8
            setattr(
                TestAccuracy,
                method.__name__,
                method,
            )

    # NMODELS_EXAMPLES is a tuple of (example key, display label)
    # pairs; the generator copies each pair into a plain tuple, and a
    # project without the constant yields no pairs and no check
    nmodels_pairs = tuple(
        tuple(pair)
        for pair
                          in getattr(
                              u,
                              "NMODELS_EXAMPLES",
                              (),
                          )
    )
    nmodels_limit = getattr(
        u,
        "NMODELS_LIMIT",
        None,
    )

    def make_nmodels(
        nm_example,  # configuration used for the cosmological draws
        nm_label,  # description shown in the draw report
        focused=False,  # evaluate only the additional Fisher-region rows
    ):
        """Build the N-models test method for one example.

        The returned method closes over the example key and label; its
        own docstring below explains the check. A separate method per
        example keeps each example's result its own pytest item.
        """
        def test_ax99_nmodels(self):
            """N-random-models check at the fixed stress points.

            The A-checks report the measured sensitivity to the
            pushed accuracy settings at the one frozen fiducial
            point. This check measures that sensitivity at
            NMODELS_COUNT fixed points of the designed stress sample
            (nmodels_points). For each point

                delta chi2 = (v_high - v_default)^T C^-1 (v_high - v_default),

            with v_high the stored vector at the pushed accuracy
            settings (frozen/nmodels_<example>.npz, written once by
            generate_frozen_reference.py --nmodels), v_default the
            vector at the default settings, computed here, and C the
            frozen covariance. Storing the expensive half keeps the
            check to one model build and one evaluation per point.

            A pinned project input table records each original or replacement
            seed. Generated samples use RANDOM_MODEL_SEED + m for model m
            with the project’s prior or stress settings. The test verifies
            that the points and reference settings match the saved
            file. Current checks also compare the precision matrix
            before calculating their ordinary predictions.

            The deltas have to be finite. With NMODELS_LIMIT set,
            each |delta| must also stay below it; with the limit
            None the check is advisory. Before the limit applies, the check
            draws the Omega_m - clustering-amplitude triangle of the
            points (shared_test_units.figures.random_models_triangle)
            into the folder COCOA_ACCURACY_NMODELS_FIGURES names, or
            the system temporary folder. The ax99 in the method name
            sorts this check after the A-checks.

            The focused method adds 25 complete parameter draws inside the
            joint Fisher region. Each focused prediction distance must be
            below CHI2_TOLERANCE. Its 75-row report retains the original
            50 advisory distances and their source order.
            """
            import json
            import math

            import numpy as np
            from shared_test_units import (
                RANDOM_MODEL_SEED, report_random_model, report_random_model_summary,
            )

            path = nmodels_file(u, nm_example, focused=focused)
            if focused:
                self.assertTrue(os.path.isfile(path), f"Generate {path} with --nmodels-focused")
            if not os.path.isfile(path):
                self.skipTest(
                    f"no stored N-random-models vectors for "
                    f"{nm_example} (frozen/{os.path.basename(path)}); "
                    "generate them with generate_frozen_reference.py "
                    "--nmodels",
                )
            # checked before the models run, which take minutes
            figure_dir = _nmodels_figure_dir()
            seed = RANDOM_MODEL_SEED
            if focused:
                points, held = nmodels_focused_points(u=u, example=nm_example)
            else:
                points, held = nmodels_draw(u, nm_example)
            n_models = len(points)
            print(
                f"\n  N-random-models check: {n_models} models, "
                f"{nm_label}, seed base {seed}",
                flush=True,
            )
            nmodels_box = getattr(
                u,
                "NMODELS_BOX",
                None,
            )
            nmodels_hold = getattr(
                u,
                "NMODELS_HOLD",
                None,
            )
            nmodels_cut = getattr(
                u,
                "NMODELS_AMPLITUDE_CUT",
                None,
            )
            if nmodels_box is not None:
                for box_name in nmodels_box:
                    box_low, box_high = nmodels_box[box_name]
                    print(
                        f"  box override: {box_name} drawn in "
                        f"[{box_low}, {box_high}]",
                        flush=True,
                    )
            if nmodels_cut is not None:
                print(
                    "  amplitude cut: (A_s/A_s,fid)(b_i/b_i,fid)^2 <= "
                    f"{nmodels_cut:g} in every bin",
                    flush=True,
                )
            if nmodels_hold is not None and not focused:
                print(
                    "  odd models hold at the fiducial: "
                    f"{', '.join(nmodels_hold)}",
                    flush=True,
                )

            # the stored vectors must belong to these points and to
            # today's high-accuracy configuration
            stored = np.load(path, allow_pickle=False)
            switch = "--nmodels-focused" if focused else "--nmodels"
            regenerate = f"run generate_frozen_reference.py {switch} {nm_example}"
            self.assertEqual(int(stored["seed"]), seed)
            group = "NMODELS_FOCUSED_POINT_TABLES" if focused else "NMODELS_POINT_TABLES"
            table = getattr(u, group, {}).get(nm_example)
            if table is not None:
                self.assertEqual(
                    str(stored.get("point_table_sha256", "")),
                    table[1],
                    msg=f"the reference used a different random-model table; {regenerate}",
                )
            names = []
            for name in stored["names"]:
                names.append(str(name))
            self.assertEqual(
                names,
                sorted(points[0]),
                msg="the stored points have other parameters than "
                    f"today's draw; {regenerate}",
            )
            values = np.zeros((n_models, len(names)))
            for index in range(n_models):
                for column in range(len(names)):
                    values[index, column] = points[index][names[column]]
            self.assertTrue(
                np.array_equal(values, stored["values"]),
                msg="the stored points differ from today's draw (the "
                    "prior, the draw settings or the fiducial "
                    f"changed); {regenerate}",
            )
            expected_precision = None
            if getattr(
                u,
                "NMODELS_CURRENT_PRIOR",
                False,
            ):
                pushed, _ = nmodels_current_info(
                    u=u,
                    example=nm_example,
                    high_accuracy=True,
                )
                configuration = json.dumps(pushed, sort_keys=True)
                self.assertEqual(
                    str(stored["pushed_configuration"]),
                    configuration,
                    msg=f"the pushed reference configuration changed; {regenerate}",
                )
                if focused:
                    ordinary, _ = nmodels_current_info(u=u, example=nm_example)
                    ordinary_json = json.dumps(ordinary, sort_keys=True)
                    self.assertEqual(
                        stored["ordinary_configuration"].item(), ordinary_json,
                    )
                expected_precision = stored["precision"]
            else:
                self.assertEqual(
                    str(stored["config_hash"]),
                    u.nmodels_config_hash(nm_example),
                    msg=f"the pushed reference configuration changed; {regenerate}",
                )
            high_vectors = stored["vectors"]
            stored.close()
            self.assertTrue(2 == high_vectors.ndim and len(high_vectors) == n_models)
            self.assertTrue(np.isfinite(high_vectors).all())

            from .freeze import distributed_nmodels_vectors

            measured = distributed_nmodels_vectors(
                u=u,
                example=nm_example,
                points=points,
                high_accuracy=False,
                expected_precision=expected_precision,
                mpi_comm=getattr(u, "NMODELS_COMM", None),
            )
            if measured is None:
                # Only rank zero compares the assembled bank and writes the figure.
                return
            default_vectors, inv_cov = measured
            self.assertEqual(
                high_vectors.shape,
                default_vectors.shape,
                msg="the stored vectors have another length than "
                    f"today's masked data vector; {regenerate}",
            )
            deltas = []
            for index in range(n_models):
                difference = high_vectors[index] - default_vectors[index]
                delta = float(difference @ inv_cov @ difference)
                report_random_model(
                    index,
                    n_models,
                    points[index],
                    delta,
                )
                deltas.append(delta)
            # enumerate pairs each delta with its position, counted
            # from 0, so a broken model is named by number
            for index, delta in enumerate(deltas):
                # advisory: the size of the delta is a judgment
                # call, but a non-finite one means the evaluation
                # itself broke
                self.assertTrue(
                    math.isfinite(delta) and 0.0 <= delta,
                    msg=f"model {index}: invalid delta chi2 "
                        f"{delta!r}",
                )
            report_random_model_summary(deltas)
            if nmodels_hold is not None and not focused:
                drawn_deltas = []
                held_deltas = []
                for index in range(n_models):
                    if held[index]:
                        held_deltas.append(deltas[index])
                    else:
                        drawn_deltas.append(deltas[index])
                print("  models drawn across the prior:", flush=True)
                report_random_model_summary(drawn_deltas)
                if 0 < len(held_deltas):
                    print(
                        "  models holding "
                        f"{', '.join(nmodels_hold)} at the fiducial:",
                        flush=True,
                    )
                    report_random_model_summary(held_deltas)
            # drawn before the limit applies, so a failing run still
            # shows where in the prior its deltas sit; an advisory
            # check draws the 0.2 band of the reference tests
            if nmodels_limit is not None:
                figure_limit = nmodels_limit
            else:
                figure_limit = u.CHI2_TOLERANCE
            focused_flags = None
            focused_deltas = list(deltas) if focused else []
            if focused:
                # The ordinary broad predictions have already been compared against
                # this exact archived reference. Reuse their unrounded distances.
                broad, broad_held = nmodels_draw(u, nm_example)
                score_file = u.EXAMPLES[nm_example]["nmodels_broad_scores"]
                score_file = tests_path(u, score_file)
                # the table's broad_scores_sha256 is a receipt; the broad
                # scores are checked against the broad points below
                with np.load(tests_path(u, table[0])) as input_table:
                    proposal_indices = input_table["proposal_indices"]
                with np.load(nmodels_file(u, nm_example)) as archive:
                    self.assertEqual(archive["ordinary_configuration"].item(), ordinary_json)
                    self.assertEqual(archive["pushed_configuration"].item(), configuration)
                    np.testing.assert_array_equal(archive["precision"], expected_precision)
                    np.testing.assert_array_equal(archive["held"], broad_held)
                np.testing.assert_array_equal(inv_cov, expected_precision)
                broad_scores = np.loadtxt(score_file)
                self.assertEqual((len(broad), 3), broad_scores.shape)
                np.testing.assert_array_equal(
                    broad_scores[:, 0], [point["omegam"] for point in broad],
                )
                self.assertTrue(np.isfinite(broad_scores).all())
                self.assertTrue(np.all(broad_scores[:, 2] >= 0))
                focused_flags = [False] * len(broad) + [True] * len(points)
                points = broad + points
                held = broad_held + held
                deltas = broad_scores[:, 2].tolist() + deltas
            figure_path = _nmodels_figure(
                u,
                example=nm_example,
                points=points,
                deltas=deltas,
                figure_dir=figure_dir,
                seed=seed,
                limit=figure_limit,
                held=held,
                focused=focused_flags,
                case=nm_label,
            )
            print(f"  N-random-models figure: {figure_path}",
                  flush=True)
            if focused:
                if os.environ.get("COCOA_ACCURACY_NMODELS_FIGURES"):
                    # Export only the new ordinary predictions. The frozen
                    # pushed archive already contains the full survey precision.
                    output = os.path.splitext(figure_path)[0] + "_ordinary.npz"
                    np.savez_compressed(
                        output,
                        vectors=default_vectors,
                        proposal_indices=proposal_indices,
                        point_table_sha256=table[1],
                        ordinary_configuration=ordinary_json,
                    )
                _check_focused_distances(distances=focused_deltas, limit=u.CHI2_TOLERANCE)
            elif nmodels_limit is not None:
                # the comprehension collects the (index, delta) pair
                # of every model at or over the limit, so the failure
                # message names each offending model and its seed
                above = [
                    (index, delta)
                    for index, delta
                         in enumerate(deltas)
                    if abs(delta) >= nmodels_limit
                ]
                self.assertFalse(
                    above,
                    msg="models with |delta chi2| >= "
                        f"{nmodels_limit}: " + ", ".join(
                            f"{index} (seed {seed + index}): "
                            f"{delta:+.4f}"
                            for index, delta in above
                        ),
                )

        return test_ax99_nmodels

    for k, (nm_example, nm_label) in enumerate(nmodels_pairs):
        method = make_nmodels(nm_example, nm_label)
        method.__name__ = ("test_ax99_nmodels" if 0 == k
                           else f"test_ax99_nmodels_{nm_example}")
        setattr(
            TestAccuracy,
            method.__name__,
            method,
        )

        if nm_example in getattr(u, "NMODELS_FOCUSED_POINT_TABLES", {}):
            method = make_nmodels(nm_example, nm_label, focused=True)
            method.__name__ = "test_ax99_nmodels_focused_" + nm_example
            setattr(TestAccuracy, method.__name__, method)

    # rename the class last; type(name, ...) is not needed because
    # the class statement above already built it, so only the two
    # name attributes change
    TestAccuracy.__name__ = name
    TestAccuracy.__qualname__ = name
    return TestAccuracy


def fastpt_reference_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    cases,  # FAST-PT configurations and reference vectors to test
):
    """Build the FASTPT frozen-reference class (TATT via python FAST-PT).

    Arguments:
      u     = the project's cocoa_test_utils module.
      name  = the class name to build (assigned by the caller to the same module-level
              name, so test ids do not change).
      cases = one (method_name, number, example, label) tuple per check: the collected
              method name, the printed test number, the key of u.EXAMPLES (one that
              carries a frozen FASTPT reference), and the full report line, e.g.
              "example1 (cosmic shear, TATT+FASTPT) chi2 vs frozen reference".

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    class TestFastptReference(unittest.TestCase):
        """The FASTPT TATT checks, sharing one frozen-state verification.

        Each check evaluates the frozen TATT point with the python
        FAST-PT package (IA_code: 1) instead of the built-in cfastpt,
        compares the chi2 with its own frozen FASTPT reference under
        the usual CHI2_TOLERANCE rule, and prints the frozen
        FASTPT-minus-CFASTPT difference next to it, so a numerics
        change in either implementation is visible at a glance.
        """

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR, verify the frozen state, load the references."""
            u.require_cocoa_environment()
            u.verify_frozen()
            cls.reference = u.load_reference()

        def _run_fastpt_case(
            self,
            number,  # the test number shown in the report header
            example,  # a key of u.EXAMPLES
            label,  # one line naming the example and probe
        ):
            """Evaluate one FASTPT TATT case against its frozen reference.

            Arguments:
              number  = the test number shown in the report header.
              example = a key of u.EXAMPLES.
              label   = one line naming the example and probe.

            Returns:
              nothing; the assertion fails the test when
              |chi2 - ref| >= CHI2_TOLERANCE.
            """
            chi2 = u.single_model_chi2(
                example,
                tatt=True,
                fastpt=True,
            )
            ref = self.reference[f"{example}_tatt_fastpt"]
            cfastpt_ref = self.reference[f"{example}_tatt"]
            u.report_fastpt_test(
                number,
                label,
                chi2,
                ref,
                cfastpt_ref,
                u.CHI2_TOLERANCE,
            )
            frozen_diff = self.reference[
                f"{example}_fastpt_minus_cfastpt"]
            # the + in :+.6f forces a sign, so the direction of the
            # frozen difference always shows
            print(
                "  frozen FASTPT - CFASTPT difference = "
                f"{frozen_diff:+.6f}",
                flush=True,
            )
            self.assertLess(
                abs(chi2 - ref),
                u.CHI2_TOLERANCE,
                msg=f"FASTPT chi2 = {chi2:.6f} vs frozen reference "
                    f"{ref:.6f} (|delta| >= {u.CHI2_TOLERANCE})",
            )

    def make_case(
        method_name,  # Python method name generated for this check
        number,  # identifier used in the test report
        example,  # configuration key in the project examples
        label,  # description of the FAST-PT reference comparison
    ):
        def test(self):
            self._run_fastpt_case(
                number,
                example,
                label,
            )
        test.__name__ = method_name
        test.__doc__ = (f"{example} TATT with python FAST-PT stays "
                        "on its reference.\n        ")
        return test

    for row in cases:
        method = make_case(*row)
        setattr(
            TestFastptReference,
            method.__name__,
            method,
        )
    TestFastptReference.__name__ = name
    TestFastptReference.__qualname__ = name
    return TestFastptReference


def _fastpt_sweeps_by_rank(
    u,  # project settings and isolated FAST-PT workers
    cases,  # the probes in the record's order
    comm,  # MPI communicator
):
    """Distribute probe and IA point pairs while keeping each comparison together.

    Alternate probes first so each worker can reuse a single cosmology
    for all of its points of a probe. Only rank zero writes the joint record.
    Return the ordered columns and this rank's point count and work in
    seconds, measured before waiting for the other ranks.
    """
    from time import perf_counter

    count = len(u.FASTPT_COMPARISON_POINTS)
    rank = comm.Get_rank()
    size = comm.Get_size()
    local = []
    error = None
    start = perf_counter()
    try:
        for probe, (_, _, example, _) in enumerate(cases):
            indices = []
            for row in range(count):
                if rank == (row * len(cases) + probe) % size:
                    indices.append(row)
            if indices:
                columns = u.cfastpt_vs_fastpt_chi2s(
                    example=example,
                    high="1" == os.environ.get("COCOA_FASTPT_HIGH", "0"),
                    mask=os.environ.get("COCOA_FASTPT_MASK", "frozen"),
                    indices=indices,
                )
                local.append((probe, indices, columns))
    except Exception as caught:
        error = f"rank {rank}: {caught}"
    work = perf_counter() - start
    points = sum(len(indices) for _, indices, _ in local)
    results = [[[None] * count for _ in range(5)] for _ in cases]
    for failure, parts in comm.allgather((error, local)):
        if failure is not None:
            raise RuntimeError(f"FAST-PT sweep failed on {failure}")
        for probe, indices, columns in parts:
            for values, target in zip(columns, results[probe], strict=True):
                for index, value in zip(indices, values, strict=True):
                    if target[index] is not None:
                        raise ValueError(f"Repeated FAST-PT point {index} for probe {probe}.")
                    target[index] = value
    for columns in results:
        if any(None in column for column in columns):
            raise ValueError("Incomplete FAST-PT sweep.")
    return results, (points, work)


def fastpt_sweep_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    cases,  # configurations and parameter sweeps to compare
):
    """Build the CFASTPT-vs-FASTPT sweep class.

    Arguments:
      u     = the project's cocoa_test_utils module.
      name  = the class name to build (assigned by the caller to the same module-level
              name, so test ids do not change).
      cases = one (method_name, number, example, label) tuple per sweep: the collected
              method name, the printed test number, the key of u.EXAMPLES, and the
              opening of the report line up to the IA model, e.g. "example2 (3x2pt".

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    class TestFastptSweep(unittest.TestCase):
        """The direct CFASTPT-vs-FASTPT comparison, one sweep per probe.

        Each sweep evaluates the project's hard-coded points across
        the intrinsic-alignment prior (u.FASTPT_COMPARISON_POINTS,
        cosmology fixed at the frozen fiducial) three times: with
        cfastpt, with FASTPT at the converged two-grid defaults, and
        with FASTPT at the doubled boosts. The CFASTPT vector is the
        fiducial of each point, so the pass rule is the chi2 of the
        FASTPT(low) vector against it (delta^T C^-1 delta), under
        u.FASTPT_COMPARISON_TOLERANCE; FASTPT(high)'s deviation
        prints as the advisory grid response. The sweeps read the
        --high and --mask options (conftest.py). setUpClass loads no
        reference chi2: these tests compare the two implementations
        against each other, so the frozen state only supplies the
        configuration and the data files.
        """

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify the frozen state, once per class."""
            u.require_cocoa_environment()
            u.verify_frozen()
            if getattr(u, "FASTPT_COMM", None) is not None:
                cls.sweeps, cls.mpi_sweep_work = _fastpt_sweeps_by_rank(
                    u=u,
                    cases=cases,
                    comm=u.FASTPT_COMM,
                )

    def make_sweep(
        method_name,  # Python method name generated for this check
        number,  # identifier used in the test report
        example,  # configuration key in the project examples
        label,  # description of the numerical sweep
        index,  # position of this sweep in cases (its entry in the record)
    ):
        """Build one CFASTPT versus Python FAST-PT sweep method.

        The two implementations compute the same perturbation-theory
        mode-coupling integrals; the sweep scores their prediction
        distance on one example and reports it per column, so a
        divergence names the affected term.
        """
        def test(self):
            """Score the sweep's prediction distances and report them."""
            # the conftest copies the --high command line option into
            # this variable; .get with the "0" default keeps a run
            # outside pytest on the default settings unless the
            # variable is exported by hand
            high = "1" == os.environ.get("COCOA_FASTPT_HIGH", "0")
            setting = "high accuracy" if high else "default settings"
            mask = os.environ.get("COCOA_FASTPT_MASK", "frozen")
            if getattr(u, "FASTPT_COMM", None) is None:
                columns = u.cfastpt_vs_fastpt_chi2s(example, high=high, mask=mask)
            else:
                if 0 != u.FASTPT_COMM.Get_rank():
                    return
                columns = self.sweeps[index]
            (
                chi2_cfastpt,
                chi2_fastpt_low,
                chi2_fastpt_high,
                dchi2_low,
                dchi2_high,
            ) = columns
            largest = u.report_fastpt_comparison(
                number,
                f"{label}, TATT, camb/cosmolike {setting}, "
                f"mask {mask}): CFASTPT vs FASTPT at 30 "
                "hard-coded points",
                chi2_cfastpt,
                chi2_fastpt_low,
                chi2_fastpt_high,
                dchi2_low,
                dchi2_high,
                u.FASTPT_COMPARISON_TOLERANCE,
            )
            self.assertLess(
                largest,
                u.FASTPT_COMPARISON_TOLERANCE,
                msg="max chi2 of the FASTPT(low)-vs-CFASTPT "
                    f"data-vector difference = {largest:.6f} over "
                    f"the comparison points ({setting}); limit "
                    f"{u.FASTPT_COMPARISON_TOLERANCE}",
            )
            import numpy as np

            # the record of the printed distances (write_sweep_record)
            write_sweep_record(
                example=example,
                index=index,
                entry={
                    "test_number": number,
                    "description": (f"{label}, TATT, camb/cosmolike {setting}, "
                                    f"mask {mask}): CFASTPT vs FASTPT at 30 "
                                    "hard-coded points"),
                    "number_of_points": len(dchi2_low),
                    "max_delta_chi2_default_grid": float(np.max(dchi2_low)),
                    "median_delta_chi2_default_grid": float(np.median(dchi2_low)),
                    "max_delta_chi2_refined_grid": float(np.max(dchi2_high)),
                    "point_delta_chi2_default_grid": [float(v) for v in dchi2_low],
                    "point_delta_chi2_refined_grid": [float(v) for v in dchi2_high],
                },
                high=high,
                mask=mask,
            )
        test.__name__ = method_name
        test.__doc__ = (f"{example}: cfastpt and FASTPT agree at the "
                        "30 IA points.\n        ")
        return test

    def write_sweep_record(
        example,  # the key of u.EXAMPLES of the sweep (its CAMB block)
        index,  # the position of the sweep in cases
        entry,  # the sweep's distances and summary
        high,  # True at the raised CAMB and CosmoLike settings
        mask,  # the scale-cut mask of the sweep
    ):
        """Write one sweep into fastpt_grid_comparison.json.

        The record holds one list of len(cases) entries per setting:
        default_camb_and_cosmolike (--high=0) and raised_camb_and_cosmolike
        (--high=1). Each sweep replaces its own entry and keeps the others,
        so the two pytest invocations of the full comparison fill one
        record. It goes to chains/test_records/ or, with --install-records,
        to tests/data_vector/figures/ (baseline_yamls.record_path); a
        record of another mask is started again. Only the frozen mask is
        published.
        """
        import json

        from .baseline_yamls import record_path

        path = record_path(
            tests_dir=u.TESTS_DIR,
            name="fastpt_grid_comparison.json",
        )
        if "frozen" != mask:
            path = path.replace(".json", f"_{mask}.json")
        record = {}
        if os.path.isfile(path):
            with open(path) as stream:
                record = json.load(stream)
        if record.get("mask") != mask:
            record = {}
        camb = u.load_frozen_info(example, tatt=False)["theory"]["camb"]["extra_args"]
        # the header: the project folder name, the sweep size and physics,
        # and the thread counts of this invocation
        project_dir = os.path.dirname(os.path.abspath(u.TESTS_DIR))
        record["project"] = os.path.basename(project_dir)
        record["number_of_points_per_probe"] = entry["number_of_points"]
        record["mask"] = mask
        record["nonlinear_model"] = camb.get("halofit_version")
        record["nnu"] = camb.get("nnu")
        record["standard_neutrino_neff"] = camb.get("standard_neutrino_neff")
        record["omp_threads"] = int(os.environ.get("OMP_NUM_THREADS", "0"))
        record["blas_threads"] = int(os.environ.get("OPENBLAS_NUM_THREADS", "0"))
        section = "default_camb_and_cosmolike"
        if high:
            section = "raised_camb_and_cosmolike"
        for key in ("default_camb_and_cosmolike", "raised_camb_and_cosmolike"):
            if len(record.get(key, [])) != len(cases):
                record[key] = [None] * len(cases)
        record[section][index] = entry
        with open(path, "w") as stream:
            stream.write(json.dumps(record, indent=2) + "\n")
        print(f"  wrote {path} ({section}, entry {index})", flush=True)

    for index, row in enumerate(cases):
        method = make_sweep(*row, index)
        setattr(
            TestFastptSweep,
            method.__name__,
            method,
        )
    TestFastptSweep.__name__ = name
    TestFastptSweep.__qualname__ = name
    return TestFastptSweep


def ee2_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    race,  # optional thread-consistency check specification
    original=None,  # optional original prediction comparison
):
    """Build the EuclidEmulator2 class (race check, maybe original).

    Arguments:
      u        = the project's cocoa_test_utils module.
      name     = the class name to build (assigned by the caller to the same module-level
                 name, so test ids do not change).
      race     = a (method_name, number, example, label) tuple for the EE2 race check,
                 label up to " race check", e.g. "example1 (cosmic shear, NLA+EE2)".
      original = a (method_name, number, example) tuple enabling the comparison of the
                 installed, modified EE2 against the pre-modification build
                 (u.EE2_ORIGINAL_COMMIT), or None for a project without that check.

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    class TestEE2(unittest.TestCase):
        """The EuclidEmulator2 checks, sharing one frozen-state verification.

        setUpClass loads no reference chi2: the original-vs-modified
        check compares the two EE2 builds against each other and the
        race check compares one build against itself, so the frozen
        state only supplies the configuration and the data files.
        """

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify the frozen state, once per class."""
            u.require_cocoa_environment()
            u.verify_frozen()

    (
        race_name,
        race_number,
        race_example,
        race_label,
    ) = race

    def race_test(self):
        """The fiducial with EE2 as 10th of 10 matches a fresh run.

        EE2's OpenMP-threaded compute runs inside every evaluation
        of the row, so a thread race or leaked state in it moves
        the second fiducial value.
        """
        u.assert_omp_threads()
        fresh, tenth = u.ten_in_a_row_chi2(
            race_example,
            tatt=False,
            ee2=True,
        )
        u.report_race_test(
            race_number,
            f"{race_label} race check: 10 cosmologies in a row",
            fresh,
            tenth,
            u.RACE_TOLERANCE,
        )
        self.assertLess(
            abs(tenth - fresh),
            u.RACE_TOLERANCE,
            msg=f"10th-in-a-row chi2 = {tenth:.8f} vs fresh "
                f"{fresh:.8f}",
        )

    race_test.__name__ = race_name
    setattr(
        TestEE2,
        race_name,
        race_test,
    )

    if original is not None:
        (
            orig_name,
            orig_number,
            orig_example,
        ) = original

        def original_test(self):
            """The modified EE2 reproduces the original's data vectors.

            The per-cosmology delta chi2 of the pre-modification
            build against the installed one, at the ten shared
            cosmologies, must stay below CHI2_TOLERANCE (0.2), the
            band of the reference tests.
            """
            try:
                dchi2s = u.ee2_original_vs_cocoa_dchi2s(orig_example)
            except RuntimeError as error:
                # a shallow local clone cannot supply the original
                # commit; that is an installation limitation, not an
                # EE2 regression
                self.skipTest(str(error))
            print(
                f"\n==== test {orig_number}: modified EE2 vs "
                f"original EE2 ({orig_example}, NLA, 10 "
                "cosmologies) ====",
                flush=True,
            )
            for i, d in enumerate(dchi2s, start=1):
                print(f"  cosmology {i:2d}: dchi2 = {d:.8f}",
                      flush=True)
            largest = max(dchi2s)
            print(
                f"  max dchi2 = {largest:.8f}   (limit: < "
                f"{u.CHI2_TOLERANCE})",
                flush=True,
            )
            self.assertLess(
                largest,
                u.CHI2_TOLERANCE,
                msg=f"max dchi2 of the original-vs-modified EE2 data "
                    f"vectors = {largest:.8f} over the ten "
                    f"cosmologies (limit {u.CHI2_TOLERANCE})",
            )

        original_test.__name__ = orig_name
        setattr(
            TestEE2,
            orig_name,
            original_test,
        )

    TestEE2.__name__ = name
    TestEE2.__qualname__ = name
    return TestEE2


def nonlinear_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    cases,  # nonlinear-spectrum configurations to check
):
    """Build the HMCode2020 and EuclidEmulator2 comparison class.

    Arguments:
      u     = the project's cocoa_test_utils module.
      name  = the class name to build (assigned by the caller to the same module-level
              name, so test ids do not change).
      cases = one (method_name, advisory, example, label) tuple per check: the collected
              method name, the printed advisory label (e.g. "NL1"), the key of
              u.EXAMPLES, and the opening of the report line up to the IA model, e.g.
              "example1 (cosmic shear".

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    class TestNonlinear(unittest.TestCase):
        """Compare HMCode2020 predictions with gravity-only EE2.

        The two HMCode runs use gravity only and AGN feedback at
        log10(T_AGN/K)=7.7. Each uses the same ten cosmologies, EE2
        predictions and mask. The squared distances describe differences
        between physical models. The test saves them for redrawing and
        checks that every cosmology produced a finite, nonnegative score.
        """

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify the frozen state, once per class."""
            u.require_cocoa_environment()
            u.verify_frozen()

    def make_check(
        method_name,  # Python method name generated for this check
        advisory,  # identifier in the advisory report
        example,  # configuration key in the project examples
        label,  # description of the nonlinear-spectrum comparison
    ):
        """Build one nonlinear matter-power comparison method.

        The method measures HMCode2020, with and without baryonic
        feedback, against one EuclidEmulator2 reference at each shared
        comparison cosmology. The distances are advisory: they quantify
        a change of physical prescription, so the test enforces finite,
        nonnegative values and leaves the size to interpretation.
        """
        def test(self):
            """Check that every comparison distance is finite and nonnegative."""
            from pathlib import Path

            import numpy as np

            mask = os.environ.get("COCOA_FASTPT_MASK", "frozen")
            distances = u._H.nonlinear_model_distances(example=example, mask=mask)
            points = u.NONLINEAR_COMPARISON_POINTS
            columns = []
            for key in ("omegam", "ns", "As_1e9"):
                columns.append([point[key] for point in points])
            for method in ("mead2020", "mead2020_feedback"):
                scores = np.asarray(distances[method])
                self.assertEqual(scores.shape, (len(points),))
                self.assertTrue(
                    np.all(np.isfinite(scores)), f"{method}: nonfinite distance",
                )
                self.assertTrue(np.all(0 <= scores), f"{method}: negative distance")
                u.report_nonlinear_comparison(
                    label=f"{advisory}: {label}, NLA, mask {mask}): {method} vs EE2",
                    dchi2s=scores,
                )
                columns.append(scores)
            # Separate masks and probes retain independent, reusable records.
            # In a run of run_end_to_end.sh (COCOA_TEST_RUN set) the tables
            # go into the run folder, else into the project's chains/.
            chains = Path(u.TESTS_DIR).parent / "chains"
            run = run_tests_dir()
            if run is not None:
                chains = Path(run).parent
            directory = chains / "nonlinear_comparison" / mask
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / f"nonlinear_{example}.txt"
            np.savetxt(
                fname=path,
                X=np.column_stack(columns),
                header=(
                    f"source={example}; mask={mask}; HMCode2020 versus EuclidEmulator2; "
                    f"{getattr(u, 'NONLINEAR_COMPARISON_PHYSICS', 'physics from frozen configuration')}\n"
                    "omegam ns As_1e9 delta_chi2_hmcode2020 "
                    "delta_chi2_hmcode2020_feedback"
                ),
            )
            print(f"Nonlinear comparison table: {path}", flush=True)
            # With --install-records the table of the frozen mask is also
            # published (tests/data_vector/figures/, or the run's copy),
            # where the README links it and --redraw draws its figure
            import shutil

            from .baseline_yamls import INSTALL_RECORDS_VARIABLE, record_path

            if ("frozen" == mask
                    and "1" == os.environ.get(INSTALL_RECORDS_VARIABLE, "0")):
                published = record_path(
                    tests_dir=u.TESTS_DIR,
                    name=path.name,
                )
                shutil.copyfile(path, published)
                print(f"Installed {published}", flush=True)
        test.__name__ = method_name
        test.__doc__ = f"{advisory}: compare both HMCode2020 predictions with EE2."
        return test

    for row in cases:
        method = make_check(*row)
        setattr(
            TestNonlinear,
            method.__name__,
            method,
        )
    TestNonlinear.__name__ = name
    TestNonlinear.__qualname__ = name
    return TestNonlinear


def baryon_accuracy_suite(u):
    """Build the BF0-BF7 baryonic-feedback accuracy class for a project.

    Arguments:
      u = the project's cocoa_test_utils module. The class reads its BARYON_METHODS
          labels, ACCURACY_KNOBS table and baryon_accuracy_delta through it, so the
          returned class is bound to that project's frozen state and tables.

    Returns:
      a unittest.TestCase subclass; the caller assigns it to the name
      TestBaryonAccuracyAdvisory so pytest collects it with the same
      test ids as before the factory existed.
    """

    class TestBaryonAccuracyAdvisory(unittest.TestCase):
        """Advisory checks BF0-BF7: accuracy with baryonic feedback on.

        Each check evaluates this project's example1 configuration
        (cosmic shear, NLA) with the bfmt theory block computing one
        feedback method, and reports

            delta chi2 = chi2(high accuracy) - chi2(default)

        against a vector the default-settings model generated on the
        fly (so the default chi2 is zero by construction and nothing
        is stored in frozen/). The delta is advisory: only a
        non-finite value fails. BF0 additionally runs the
        one-knob-at-a-time scan with the Akino SP(k) method on, so a
        large delta names the knob causing it.

        setUpClass runs once: it moves to ROOTDIR and verifies every
        frozen file against the SHA-256 manifest before any physics
        runs.
        """

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify the frozen state, once per class."""
            u.require_cocoa_environment()
            u.verify_frozen()

        def _baryon_accuracy_check(
            self,
            name,  # the advisory label (BF1-BF7) for the report
            baryon,  # a label of cocoa_test_utils.BARYON_METHODS
            label,  # one line naming the feedback method
        ):
            """Print the default-vs-high-accuracy delta with one method on.

            Arguments:
              name   = the advisory label (BF1-BF7) for the report.
              baryon = a label of cocoa_test_utils.BARYON_METHODS.
              label  = one line naming the feedback method.

            Returns:
              nothing; only a non-finite delta fails the check.
            """
            # the default chi2 is zero by construction (the default
            # model produced the very vector it is compared with), so
            # the pushed evaluation's chi2 is the delta; only that is
            # printed
            delta = u.baryon_accuracy_delta(baryon)
            # delta == delta is False only for NaN (NaN compares
            # unequal to itself); with the infinity check, the
            # assertion demands a finite delta
            self.assertTrue(
                delta == delta and abs(delta) != float("inf"),
                f"{name}: non-finite delta",
            )
            print(
                f"""
{'-' * 66}
ACCURACY: {name}: {label}
  delta chi2 (high-default) = {delta:+.6f}
{'-' * 66}""",
                flush=True,
            )

        # Both predictions of each feedback comparison share one worker.
        mpi_independent_cost = 16

        def _feedback_scan(
            self,
            knobs,  # the full serial scan or a single MPI refinement
        ):
            """BF0: each accuracy knob alone, Akino SP(k) feedback on.

            Advisory: the same K-scan as test_accuracy.py, with the
            bfmt block computing the Akino SP(k) suppression and the
            chi2 measured against that method's own generated vector.
            A knob whose delta rivals the all-knobs delta of BF2 is
            the driver of the numerical error under feedback.
            """
            print("", flush=True)
            # each entry is (label, likelihood overrides, camb
            # overrides); the two _ discard the tables, which
            # baryon_accuracy_delta looks up again by label
            for (
                label,
                _,
                _,
            ) in knobs:
                # each knob's chi2 against the on-the-fly vector is
                # its delta (the default against that vector is zero)
                delta = u.baryon_accuracy_delta("spk akino", knob=label)
                print(f"  KNOB {label:30s} delta chi2 = {delta:+12.6f}",
                      flush=True)

        def test_bf1_spk_power_law(self):
            """BF1: SP(k) with the power-law fb relation."""
            self._baryon_accuracy_check(
                "BF1",
                "spk power law",
                "SP(k), power-law fb relation",
            )

        def test_bf2_spk_akino(self):
            """BF2: SP(k) with the Akino et al. 2022 fb relation."""
            self._baryon_accuracy_check(
                "BF2",
                "spk akino",
                "SP(k), Akino et al. 2022",
            )

        def test_bf3_spk_double_power_law(self):
            """BF3: SP(k) with the double power-law fb relation."""
            self._baryon_accuracy_check(
                "BF3",
                "spk double power law",
                "SP(k), double power-law fb relation",
            )

        def test_bf4_bcemu(self):
            """BF4: BCEmu."""
            self._baryon_accuracy_check(
                "BF4",
                "bcemu",
                "BCEmu",
            )

        def test_bf5_flamingo(self):
            """BF5: FlamingoBaryonResponseEmulator."""
            self._baryon_accuracy_check(
                "BF5",
                "flamingo",
                "FlamingoBaryonResponseEmulator",
            )

        def test_bf6_baccoemu(self):
            """BF6: BACCOemu."""
            self._baryon_accuracy_check(
                "BF6",
                "baccoemu",
                "BACCOemu",
            )

        def test_bf7_bcemu2025(self):
            """BF7: BCemu2025."""
            self._baryon_accuracy_check(
                "BF7",
                "bcemu2025",
                "BCemu2025",
            )

    def make_scan(knobs):
        """Bind the feedback refinements to the method pytest will collect."""
        def test_bf0_one_knob_at_a_time(self):
            """Compare Akino feedback with each assigned numerical refinement."""
            self._feedback_scan(knobs=knobs)
        return test_bf0_one_knob_at_a_time

    for suffix, knobs in _knob_scans(u.ACCURACY_KNOBS):
        method = make_scan(knobs=knobs)
        method.__name__ += suffix
        method.mpi_independent_cost = 8
        setattr(
            TestBaryonAccuracyAdvisory,
            method.__name__,
            method,
        )
    return TestBaryonAccuracyAdvisory


def baryon_drift_suite(u):
    """Build the BD1-BD7 baryonic-feedback drift class for a project.

    Arguments:
      u = the project's cocoa_test_utils module. The class reads its BARYON_METHODS
          labels, CHI2_TOLERANCE and baryon_drift_chi2 through it, so the returned class
          is bound to that project's frozen state and tables.

    Returns:
      a unittest.TestCase subclass; the caller assigns it to the name
      TestBaryonDrift so pytest collects it with the same test ids as
      before the factory existed.
    """

    class TestBaryonDrift(unittest.TestCase):
        """Drift tests BD1-BD7: the feedback pipeline against its freeze.

        Each test evaluates this project's example1 configuration
        (cosmic shear, NLA) with the bfmt theory block computing one
        feedback method, against that method's frozen data vector
        (written at freeze time by generate_frozen_reference.py
        --baryons, when the chi2 against it was zero by
        construction). The assertion chi2 <= CHI2_TOLERANCE therefore
        pins the whole feedback pipeline: a failure means cosmolike
        or the bfmt theory block changed its prediction since the
        freeze. The accuracy checks (BF) regenerate their vector per
        run and can never see drift; these tests hold the frozen
        vector still, so they measure drift and nothing else.

        setUpClass runs once: it moves to ROOTDIR and verifies every
        frozen file against the SHA-256 manifest before any physics
        runs.
        """

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify the frozen state, once per class."""
            u.require_cocoa_environment()
            u.verify_frozen()

        # Each drift check reads its own frozen vector in a fresh worker.
        mpi_independent_cost = 8

        def _baryon_drift_check(
            self,
            name,  # the test label (BD1-BD7) for the report
            baryon,  # a label of cocoa_test_utils.BARYON_METHODS
            label,  # one line naming the feedback method
        ):
            """Check one method's chi2 against its frozen feedback vector.

            Arguments:
              name   = the test label (BD1-BD7) for the report.
              baryon = a label of cocoa_test_utils.BARYON_METHODS.
              label  = one line naming the feedback method.

            Returns:
              nothing; the assertion fails when the chi2 exceeds
              CHI2_TOLERANCE.
            """
            chi2 = u.baryon_drift_chi2(baryon)
            print(
                f"""
{'-' * 66}
DRIFT: {name}: {label}
  chi2 against the frozen feedback vector = {chi2:.6f}
  (zero at freeze time; tolerance {u.CHI2_TOLERANCE})
{'-' * 66}""",
                flush=True,
            )
            self.assertLessEqual(
                chi2,
                u.CHI2_TOLERANCE,
                f"{name}: chi2 {chi2:.6f} exceeds the tolerance "
                f"{u.CHI2_TOLERANCE}; cosmolike or the bfmt theory "
                "block changed its prediction since the freeze",
            )

        def test_bd1_spk_power_law(self):
            """BD1: SP(k) with the power-law fb relation."""
            self._baryon_drift_check(
                "BD1",
                "spk power law",
                "SP(k), power-law fb relation",
            )

        def test_bd2_spk_akino(self):
            """BD2: SP(k) with the Akino et al. 2022 fb relation."""
            self._baryon_drift_check(
                "BD2",
                "spk akino",
                "SP(k), Akino et al. 2022",
            )

        def test_bd3_spk_double_power_law(self):
            """BD3: SP(k) with the double power-law fb relation."""
            self._baryon_drift_check(
                "BD3",
                "spk double power law",
                "SP(k), double power-law fb relation",
            )

        def test_bd4_bcemu(self):
            """BD4: BCEmu."""
            self._baryon_drift_check(
                "BD4",
                "bcemu",
                "BCEmu",
            )

        def test_bd5_flamingo(self):
            """BD5: FlamingoBaryonResponseEmulator."""
            self._baryon_drift_check(
                "BD5",
                "flamingo",
                "FlamingoBaryonResponseEmulator",
            )

        def test_bd6_baccoemu(self):
            """BD6: BACCOemu."""
            self._baryon_drift_check(
                "BD6",
                "baccoemu",
                "BACCOemu",
            )

        def test_bd7_bcemu2025(self):
            """BD7: BCemu2025."""
            self._baryon_drift_check(
                "BD7",
                "bcemu2025",
                "BCemu2025",
            )

    return TestBaryonDrift


# ---- the sector-ladder cache checks -----------------------------------------

# Sector membership by sampled-parameter name. re.compile builds a
# regular-expression matcher: ^(a|b)$ matches exactly the names a or
# b, "_A1_|_A2_" matches a name containing either text, and "_M[0-9]+$"
# a name ending in _M plus digits. _ladder_sector_of returns the first
# sector whose pattern matches, so the order matters and "other" (the
# pattern "." matches any name) collects the rest. "fog" holds the
# finger-of-god velocity dispersions of spectroscopic samples. A sector
# outside the suite's phases (by default bias, fog and other) moves only
# in the scramble step.
LADDER_SECTORS = (
    ("cosmo",
     re.compile(r"^(As_1e9|H0|ns|omegab|omegam|mnu|w|w0pwa)$")),
    ("ia", re.compile(r"_A1_|_A2_|_BTA_")),
    ("dz_source", re.compile(r"_DZ_S")),
    ("dz_lens", re.compile(r"_DZ_L")),
    ("nz_source_modes", re.compile(r"_U_S[0-9]+$")),
    ("nz_lens_modes", re.compile(r"_U_L[0-9]+_[0-9]+$")),
    ("m", re.compile(r"_M[0-9]+$")),
    ("bias", re.compile(r"_B1_|_B2_|_BMAG_")),
    ("fog", re.compile(r"_SIGV_")),
    ("other", re.compile(r".")),
)

# Ladder phases (the default sector order of the forward walk; a
# project passes its own through cache_ladder_suite) and the per-step
# offsets: parameter value = fiducial + step * delta, deterministic.
# A key of LADDER_DELTAS is either an exact parameter name (a string)
# or a compiled pattern matched against the names. The offsets are
# small moves inside the priors that still change the data vector
# visibly.
LADDER_PHASES = (
    "cosmo",
    "ia",
    "dz_source",
    "dz_lens",
    "m",
)
LADDER_DELTAS = {
    "cosmo": {
        "omegam": 0.002,
        "H0": 0.2,
        "As_1e9": 0.02,
    },
    "ia": {
        re.compile(r"_A1_1$"): 0.05,
        re.compile(r"_A1_2$"): 0.05,
        re.compile(r"_A2_1$"): 0.05,
        re.compile(r"_A2_2$"): 0.05,
        re.compile(r"_BTA_1$"): 0.05,
    },
    "dz_source": {re.compile(r"_DZ_S"): 0.001},
    "dz_lens": {re.compile(r"_DZ_L"): 0.001},
    # The n(z) coefficients are in units of a standard-normal draw. The
    # furthest point, the four-step scramble, moves each mode by 0.20.
    "nz_source_modes": {re.compile(r"_U_S[0-9]+$"): 0.05},
    "nz_lens_modes": {re.compile(r"_U_L[0-9]+_[0-9]+$"): 0.05},
    "m": {re.compile(r"_M[0-9]+$"): 0.005},
    "bias": {re.compile(r"_B1_"): 0.05},
    "fog": {re.compile(r"_SIGV_"): 5.0},  # km/s
}
# LADDER_NSTEP = steps per sector on the ladder; LADDER_SCRAMBLE_STEP
# = the step count of every sector at the scramble point, beyond the
# ladder's end; LADDER_RESCALE_RTOL = relative tolerance of the
# analytic shear-calibration rescale, a few roundings of a product of
# double-precision factors.
LADDER_NSTEP = 3
LADDER_SCRAMBLE_STEP = 4  # every sector at step 4, bias included
LADDER_RESCALE_RTOL = 1.0e-12


def _ladder_sector_of(name):
    """Return the sector of one sampled-parameter name.

    Arguments:
      name = a sampled-parameter name, e.g. a survey's "..._DZ_S1".

    Returns:
      the name of the first LADDER_SECTORS entry whose pattern
      matches (pat.search looks for the pattern anywhere in the
      name).
    """
    for sector, pat in LADDER_SECTORS:
        if pat.search(name):
            return sector
    return "other"


def _ladder_deltas_for(
    sector,  # a LADDER_SECTORS name
    names,  # the sampled-parameter names that belong to the sector
):
    """Return {parameter: per-step delta} for one sector's sampled names.

    Arguments:
      sector = a LADDER_SECTORS name.
      names  = the sampled-parameter names that belong to the sector.

    Returns:
      a dictionary with one entry per name that a LADDER_DELTAS key
      of the sector matches; names no key matches are left out.
    """
    # .get(sector, {}) returns an empty table for a sector without
    # offsets (bias moves only in the scramble, "other" never)
    table = LADDER_DELTAS.get(sector, {})
    out = {}
    for name in names:
        for key, delta in table.items():
            if isinstance(key, str):
                matches = key == name
            else:
                matches = key.search(name)
            if matches:
                out[name] = delta
                break
    return out


def cache_ladder_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    example="example2",  # the key of u.EXAMPLES the ladder evaluates
    required_sectors=(
        "cosmo",
        "dz_source",
        "m",
    ),  # sectors requiring at least one sampled parameter
    phases=LADDER_PHASES,  # the sectors of the ladder, in forward order
    *,
    evaluate_inputs=None,  # inputs needed to initialize the Evaluate configuration
    interface=None,  # the compiled survey module when evaluate_inputs is supplied
):
    """Build the sector-wise cache-invalidation class (the ladder).

    cosmolike keeps the result of every expensive stage in memory and
    recomputes it only when an input it depends on changed. The class
    walks a deterministic parameter ladder in one process (three
    steps per sector: cosmology, IA, source photo-z, lens photo-z,
    shear calibration; a sector the configuration samples no
    parameters in drops out), evaluating after every step, and
    asserts: every step changes the vector; each M-only step is the
    analytic (1+m_i)(1+m_j) rescale; a no-op update is bitwise
    neutral; returning to the ladder's final point after a scramble
    reproduces vector and chi2 bit for bit; and a second model
    walking the mirrored ladder lands on the same final vector. Both
    IA models run (the TATT ladder exercises the FAST-PT rebuild
    machinery NLA never touches), and every evaluation bypasses
    cobaya's cache, so the checks test cosmolike's own invalidation.

    Arguments:
      u                = the project's cocoa_test_utils module.
      name             = the class name to build (assigned by the caller to the same
                         module-level name, so test ids do not change).
      example          = the key of u.EXAMPLES the ladder evaluates (the flagship
                         combination, so every sector enters its data vector).
      required_sectors = the sectors that must sample at least one parameter: the typo
                         net (an accidentally empty sector would pass every later check
                         vacuously). Projects that declare no source nuisance parameters
                         shrink this to the sectors they sample.
      phases           = the sectors of the ladder, in forward order (the mirrored walk
                         reverses it); every other sector moves only at the scramble
                         point. A clustering-only project walks ("cosmo", "bias", "fog").
      evaluate_inputs  = optional callable receiving example and tatt keywords and
                         returning a Cobaya configuration and fiducial. Supply this for a
                         ladder on live Evaluate inputs.
      interface        = the compiled survey module when evaluate_inputs is supplied.

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    if (evaluate_inputs is None) != (interface is None):
        raise ValueError("supply evaluate_inputs and interface together")
    if evaluate_inputs is None:
        evaluate_chi2 = u.evaluate_chi2
        require_cocoa_environment = u.require_cocoa_environment
    else:
        from .common import evaluate_chi2, require_cocoa_environment

    class TestCacheLadder(unittest.TestCase):
        """Sector-ladder cache check at the configuration's fiducial."""

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify frozen inputs when supplied."""
            require_cocoa_environment()
            if evaluate_inputs is None:
                u.verify_frozen()

        def _point_at(
            self,
            fid,  # the fiducial {parameter name: value} point
            steps,  # {sector name: step count}
        ):
            """Return the ladder point with each sector at its step count.

            Arguments:
              fid   = the fiducial {parameter name: value} point.
              steps = {sector name: step count}; each parameter of the sector moves to
                      fiducial + step * delta.

            Returns:
              a new {parameter name: value} dictionary (fid is not
              changed).
            """
            point = dict(fid)
            for sector, step in steps.items():
                for n, d in self.sector_deltas[sector].items():
                    point[n] = fid[n] + step * d
            return point

        def _mpairs(
            self,
            like,  # the likelihood object
            np_,  # the numpy module
        ):
            """Per data-vector entry, the source bins of its (1+m) factors.

            Cosmic shear scales by both bins' factors (1+m_i)(1+m_j),
            gamma_t (and the ks cross where present) by the source
            bin's, clustering, gk and kk by nothing. Fourier data
            vectors use ncl entries per block, real ones ntheta; the
            xi_pm split doubles the shear block in real space.

            Arguments:
              like = the likelihood object (read for its bin counts and, when present,
                     its ggl_exclude pairs).
              np_  = the numpy module, passed in because numpy is imported inside the
                     test methods.

            Returns:
              int array [n_data, 2]: row k = (i, j), the source bins
              whose factors multiply entry k; -1 marks "no factor"
              (for gamma_t the row is (-1, source bin); for
              clustering both are -1).
            """
            ci = _interface(u) if evaluate_inputs is None else interface
            real = "real" == _native_space(u, ci)
            sizes = [
                int(x)
                for x in
                     (ci.compute_data_vector_3x2pt_real_sizes()
                      if real else
                      ci.compute_data_vector_3x2pt_fourier_sizes())
            ]
            nlen = int(like.ntheta) if real else _fourier_nlen(like)
            nsrc = int(like.source_ntomo)
            # sspairs = every source pair (i, j) with i <= j, in
            # data-vector order (the two for clauses nest like two C
            # loops, i outer)
            sspairs = [
                (i, j)
                for i in range(nsrc)
                for j in range(i, nsrc)
            ]
            # excluded = the set of (lens, source) pairs the
            # likelihood drops from gamma_t ("all" excludes every
            # pair)
            excluded = _ggl_excluded(like)
            # gglpairs = every (lens, source) pair kept in gamma_t,
            # lens bin outer, source bin inner
            gglpairs = []
            if 0 < sizes[1]:
                gglpairs = [
                    (zl, zs)
                    for zl in range(int(like.lens_ntomo))
                    for zs in range(nsrc)
                    if (zl, zs) not in excluded
                ]
            # start with -1 ("no factor") everywhere; the loops below
            # fill the shear and gamma_t rows block by block
            # an appended gg-cross block carries no factor: its rows
            # stay (-1, -1) like the rest of clustering
            fac = np_.zeros((sum(sizes) + _ggx_len(ci), 2),
                            dtype=int) - 1
            k = 0
            # xi_plus + xi_minus in real space
            ssrep = sspairs + sspairs if real else sspairs
            for (i, j) in ssrep:
                for t in range(nlen):
                    fac[k] = (i, j)
                    k += 1
            for (zl, zs) in gglpairs:
                for t in range(nlen):
                    fac[k] = (-1, zs)
                    k += 1
            # skip clustering
            k = sizes[0] + sizes[1] + sizes[2]
            # 6x2pt: gk (no factor), ks (source), kk (none)
            if 3 < len(sizes):
                k += sizes[3]
                for zs in range(nsrc):
                    for t in range(nlen):
                        fac[k] = (-1, zs)
                        k += 1
            return fac

        def _run_ladder(self, tatt):
            """Walk the forward and mirrored ladders; assert checks 1-5.

            Each order builds its own model in this process (the two
            models share the compiled library's C globals); check 5
            compares their final vectors bit for bit.

            Arguments:
              tatt = True runs the TATT variant, False the NLA one.

            Returns:
              nothing; a failed check raises AssertionError.
            """
            import numpy as np
            ci = _interface(u) if evaluate_inputs is None else interface
            masked_vector = _masked_vector_fn(u, ci)

            results = {}
            for order in ("forward", "mirrored"):
                if evaluate_inputs is None:
                    lk_name = u.EXAMPLES[example]["likelihood"]
                    info = u.load_frozen_info(example, tatt=tatt)
                    model = u.make_model(info)
                    fid = dict(u.build_point(
                        model,
                        example,
                        tatt=tatt,
                    ))
                else:
                    (
                        model,
                        lk_name,
                        fid,
                    ) = _make_evaluate_model(
                        evaluate_inputs=evaluate_inputs,
                        example=example,
                        tatt=tatt,
                    )
                    self.addCleanup(model.close)
                # sector_deltas = {sector: {parameter: per-step
                # delta}}; the inner comprehension lists the
                # fiducial's names that belong to sector s
                self.sector_deltas = {
                    s: _ladder_deltas_for(
                        s, [
                            n
                            for n in fid
                            if _ladder_sector_of(n) == s
                        ])
                    for s, _ in LADDER_SECTORS
                }
                for s in required_sectors:
                    self.assertTrue(
                        self.sector_deltas[s],
                        f"no sampled parameters in sector {s}",
                    )
                # a sector nothing samples drops out of the ladder:
                # lenses that are the source sample carry no separate
                # DZ_L shifts, and a configuration may fix every IA
                # amplitude
                active = tuple(
                    s
                    for s in phases
                    if self.sector_deltas[s]
                )

                walk = (active if "forward" == order
                        else tuple(reversed(active)))
                print(
                    f"\n  {example}, {'TATT' if tatt else 'NLA'}: {order} parameter order. "
                    "Cobaya caching is bypassed; native caches are tested.",
                    flush=True,
                )
                # every sector starts at step 0 (the fiducial point)
                steps = {s: 0 for s in self.sector_deltas}
                if evaluate_inputs is not None:
                    # The endpoints bound the independent scalar priors along
                    # the ladder. The evaluations also check the coupled priors.
                    scramble = dict.fromkeys(self.sector_deltas, LADDER_SCRAMBLE_STEP)
                    for point in (fid, self._point_at(fid, scramble)):
                        names = model.parameterization.sampled_params()
                        values = np.array([point[name] for name in names])
                        self.assertTrue(
                            np.isfinite(model.prior.logps_internal(values)),
                            f"the ladder endpoint {point} must lie in the sampled prior",
                        )
                evaluate_chi2(model, self._point_at(fid, steps))
                # compute_data_vector_masked returns the theory
                # vector of the state the last evaluation left in
                # cosmolike
                prev = np.array(masked_vector())
                mfac = self._mpairs(model.likelihood[lk_name], np)

                for sector in walk:
                    print(
                        "    changing " + ", ".join(self.sector_deltas[sector]),
                        flush=True,
                    )
                    for r in range(1, LADDER_NSTEP + 1):
                        m_prev = {
                            n: fid[n] + steps["m"] * d
                            for n, d in
                            self.sector_deltas["m"].items()
                        }
                        steps[sector] = r
                        point = self._point_at(fid, steps)
                        evaluate_chi2(model, point)
                        dv = np.array(masked_vector())
                        self.assertFalse(
                            np.array_equal(dv, prev),
                            f"{order}: {sector} step {r} left the "
                            "data vector unchanged (dead sector flag, "
                            "or a sector cache that did not rebuild)",
                        )
                        if "m" == sector:
                            # check 2: the expected ratio dv/prev of
                            # every entry is the product of
                            # (1+m_new)/(1+m_old) over the source
                            # bins mfac names for it
                            m_now = {
                                n: point[n]
                                for n in self.sector_deltas["m"]
                            }
                            # M1..M5 in bin order
                            mp = sorted(m_prev)
                            ratio = np.ones(dv.size)
                            for k in range(dv.size):
                                i, j = mfac[k]
                                if 0 <= j:
                                    ratio[k] *= ((1 + m_now[mp[j]]) /
                                                 (1 + m_prev[mp[j]]))
                                if 0 <= i:
                                    ratio[k] *= ((1 + m_now[mp[i]]) /
                                                 (1 + m_prev[mp[i]]))
                            # nz = boolean mask of the entries where
                            # prev is nonzero (masked entries are 0
                            # and cannot carry a ratio); rel =
                            # relative deviation from the analytic
                            # rescale on those entries
                            nz = 0 != prev
                            rel = np.abs(
                                dv[nz]/(prev[nz]*ratio[nz]) - 1.0)
                            self.assertLess(
                                rel.max(),
                                LADDER_RESCALE_RTOL,
                                f"{order}: M step {r} is not the "
                                "analytic (1+m_i)(1+m_j) rescale "
                                f"(max {rel.max():.2e})",
                            )
                            print(
                                f"      step {r}: PASS analytic shear rescaling; "
                                f"largest relative error {rel.max():.2e} "
                                f"< {LADDER_RESCALE_RTOL:.0e}",
                                flush=True,
                            )
                        print(
                            f"      step {r}: PASS data vector changed "
                            "after the parameter update",
                            flush=True,
                        )
                        prev = dv

                final_point = self._point_at(fid, steps)
                final_chi2 = evaluate_chi2(model, final_point)
                final_dv = np.array(masked_vector())

                # no-op probe: identical point again, bitwise
                evaluate_chi2(model, dict(final_point))
                self.assertTrue(
                    np.array_equal(
                        np.array(masked_vector()),
                        final_dv),
                    f"{order}: a no-op re-evaluation changed the "
                    "data vector",
                )
                print("    PASS identical parameters reproduce the vector bit for bit",
                      flush=True)

                # scramble: every sector at once, bias included
                scr = {
                    s: LADDER_SCRAMBLE_STEP
                    for s in self.sector_deltas
                }
                evaluate_chi2(model, self._point_at(fid, scr))

                # return: the ladder's final point must reproduce
                # bitwise
                back_chi2 = evaluate_chi2(model, final_point)
                back_dv = np.array(masked_vector())
                self.assertTrue(
                    np.array_equal(back_dv, final_dv),
                    f"{order}: returning after the scramble did not "
                    "reproduce the data vector bit for bit (a "
                    "sector cache that did not rebuild)",
                )
                self.assertEqual(
                    back_chi2,
                    final_chi2,
                    f"{order}: chi2 after the scramble return "
                    "differs",
                )
                results[order] = final_dv
                print(
                    "    PASS return after changing all parameter groups: "
                    "vector and likelihood score exactly restored",
                    flush=True,
                )

            self.assertTrue(
                np.array_equal(results["forward"],
                               results["mirrored"]),
                "the mirrored-order ladder landed on a different "
                "data vector: the answer depends on the invalidation "
                "history",
            )
            print("  PASS forward and reversed parameter orders give identical vectors",
                  flush=True)

        def test_cache_consistency_nla(self):
            """The ladder checks 1-5 hold for the NLA configuration."""
            self._run_ladder(tatt=False)

        def test_cache_consistency_tatt(self):
            """The ladder checks 1-5 hold for the TATT configuration."""
            if evaluate_inputs is None and not getattr(
                u,
                "TATT_POINT",
                None,
            ):
                self.skipTest(
                    "the project declares no TATT parameters")
            self._run_ladder(tatt=True)

    TestCacheLadder.__name__ = name
    TestCacheLadder.__qualname__ = name
    return TestCacheLadder


# ---- the setting-sequence checks --------------------------------------------

# The likelihood settings of every endpoint sequence of
# nonlimber_endpoint_suite. The sequence starts at the library default
# endpoint, 4.0. Both clustering engines compute non-Limber up to the same
# multipole (lmax_nonlimber = nonlimber_lowrank_lmax), the low-rank SVD
# engine at rank 5, and both early exits are off, so the switch to Limber
# cannot move between two evaluations. The suite adds the engine and, for
# a likelihood with galaxy–galaxy lensing, NONLIMBER_ENDPOINT_GS_OVERRIDES.
NONLIMBER_ENDPOINT_OVERRIDES = {
    "nonlimber_zmax": 4.0,
    "adopt_limber_gg": 0,
    "nonlimber_lowrank_rank": 5,
    "nonlimber_lowrank_lmax": 200,
    "lmax_nonlimber": 200,
    "nonlimber_tolerance_gg": 0.0,
    "nonlimber_tolerance_gs": 0.0,
}
# Galaxy–galaxy lensing stays non-Limber below the cap as well.
NONLIMBER_ENDPOINT_GS_OVERRIDES = {
    "adopt_limber_gs": 0,
}
# The clustering engines of the sequences (nonlimber_lowrank_gg): FKEM (0)
# and low-rank SVD (1).
NONLIMBER_ENDPOINT_ENGINES = (0, 1)
# The endpoints each sequence moves to after its start, in order: up, to an
# interior value, then back to the start.
NONLIMBER_ENDPOINT_STEPS = (5.0, 4.5, 4.0)


def nonlimber_endpoint_suite(
    u,  # the project's cocoa_test_utils module
    name,  # name assigned to the returned unittest class
    example,  # frozen example containing the lens and source samples
    project_endpoint,  # endpoint explicitly selected by the project YAML
    tatt=True,  # whether this example has a TATT variant
    cluster=False,  # whether to read the joint cluster vector
    galaxy_lensing=True,  # whether the likelihood supports adopt_limber_gs
):
    """Check endpoint validation, reset behavior and cached projections.

    The endpoint sets the largest redshift of the FFTLog distance grid.
    It does not set the number of nodes. Each numerical sequence starts
    at zmax = 4, moves to 5, then 4.5, then returns to 4. The shared
    sequence tests compare the intermediate and restored vectors against
    fresh processes, bit for bit. Galaxy tests exercise FKEM and rank-5
    SVD clustering, with NLA and, when supported, TATT. A cluster test
    reads the joint cluster vector with both cluster projections enabled.

    Arguments:
      u                = the project's cocoa_test_utils module.
      name             = name assigned to the returned unittest class.
      example          = frozen example containing the lens and source samples.
      project_endpoint = endpoint explicitly selected by the project YAML.
      tatt             = whether this example has a TATT variant.
      cluster          = whether to read the joint cluster vector.
      galaxy_lensing   = whether the likelihood supports adopt_limber_gs.
                         Shear-plus-clustering layouts can omit this probe.
    Returns:
      A unittest.TestCase subclass. Invalid settings run in child processes
      because the C++ initialization contract exits on invalid input.
    """
    sequences = []
    variants = [False]
    if tatt:
        variants.append(True)
    for use_tatt in variants:
        for engine in NONLIMBER_ENDPOINT_ENGINES:
            suffix = "tatt" if use_tatt else "nla"
            # a copy, so the engine and the probe switches stay per sequence
            overrides = dict(NONLIMBER_ENDPOINT_OVERRIDES)
            overrides["nonlimber_lowrank_gg"] = engine
            if galaxy_lensing:
                overrides.update(NONLIMBER_ENDPOINT_GS_OVERRIDES)
            evaluator = "masked"
            if cluster:
                overrides["cluster_adopt_limber_cc"] = 0
                overrides["cluster_adopt_limber_cg"] = 0
                evaluator = "cluster"
            steps = []
            for endpoint in NONLIMBER_ENDPOINT_STEPS:
                operation = ("call", {
                    "name": "init_nonlimber_zmax",
                    "zmax": endpoint,
                })
                steps.append([operation])
            sequences.append(
                {
                    "name": f"endpoint_{suffix}_engine{engine}",
                    "base": example,
                    "tatt": use_tatt,
                    "overrides": overrides,
                    "steps": steps,
                    "evaluate": evaluator,
                    "compare": [
                        1,
                        2,
                        3,
                    ],
                    "expect": "bitwise",
                },
            )
    numerical = setting_sequence_suite(
        u=u,
        name=name,
        sequences=sequences,
    )

    class TestEndpoint(numerical):
        """The radial endpoint is a validated, resettable numerical setting."""

        def test_default_and_accuracy_independence(self):
            """Reset restores 4 and sampling boosts preserve an explicit endpoint."""
            ci = _interface(u)
            ci.initial_setup()
            self.assertEqual(ci.get_nonlimber_zmax(), 4.0)
            ci.init_nonlimber_zmax(zmax=5.0)
            ci.init_accuracy_boost(accuracy_boost=2.0, integration_accuracy=3)
            ci.init_nonlimber_accuracy_boost(nonlimber_boost=2.0)
            self.assertEqual(ci.get_nonlimber_zmax(), 5.0)
            ci.initial_setup()
            self.assertEqual(ci.get_nonlimber_zmax(), 4.0)

        def test_project_yaml_endpoint(self):
            """An omitted example override receives the explicit project preset."""
            info = u.load_frozen_info(example=example, tatt=False)
            likelihood_name = u.EXAMPLES[example]["likelihood"]
            # Remove any explicit value so this check tests the live YAML.
            info["likelihood"][likelihood_name].pop("nonlimber_zmax", None)
            model = u.make_model(info=info)
            try:
                endpoint = _interface(u).get_nonlimber_zmax()
                self.assertEqual(endpoint, project_endpoint)
            finally:
                model.close()

        def test_notebook_endpoint_validation(self):
            """A rejected notebook setting preserves its previous configuration."""
            import importlib.util
            from pathlib import Path

            native = _interface(u)
            project = native.__name__[len("cosmolike_"):-len("_interface")]
            module_name = "cosmolike_" + project + "_notebook_wrappers"
            directory = Path(os.environ["ROOTDIR"]) / "projects" / project
            filename = directory / "interface" / (module_name + ".py")
            spec = importlib.util.spec_from_file_location(
                name=module_name,
                location=filename,
            )
            wrapper = importlib.util.module_from_spec(spec=spec)
            spec.loader.exec_module(module=wrapper)
            for endpoint in [
                4.0,
                4.5,
                5.0,
            ]:
                wrapper.configure(nonlimber_zmax=endpoint)
                self.assertEqual(wrapper._CONFIG["nonlimber_zmax"], endpoint)
                self.assertEqual(native.get_nonlimber_zmax(), endpoint)
            for value in [
                3.999,
                3.0,
                0.0,
                -1.0,
                float("nan"),
                float("inf"),
                -float("inf"),
            ]:
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "finite value >= 4.0"):
                        wrapper.configure(nonlimber_zmax=value)
                    self.assertEqual(wrapper._CONFIG["nonlimber_zmax"], 5.0)
                    self.assertEqual(native.get_nonlimber_zmax(), 5.0)

        def test_endpoint_changes_projection(self):
            """The two endpoints must produce different finite predictions."""
            import numpy as np

            info = u.load_frozen_info(example=example, tatt=False)
            likelihood_name = u.EXAMPLES[example]["likelihood"]
            block = info["likelihood"][likelihood_name]
            block["nonlimber_zmax"] = 4.0
            block["adopt_limber_gg"] = 0
            if galaxy_lensing:
                block["adopt_limber_gs"] = 0
            if cluster:
                block["cluster_adopt_limber_cc"] = 0
                block["cluster_adopt_limber_cg"] = 0
            model = u.make_model(info=info)
            try:
                point = u.build_point(
                    model=model,
                    example=example,
                    tatt=False,
                )
                u.evaluate_chi2(model=model, point=point)
                ci = _interface(u)
                evaluate = _masked_vector_fn(u, ci)
                if cluster:
                    evaluate = ci.compute_data_vector_cluster_masked
                first = np.asarray(evaluate()).copy()
                ci.init_nonlimber_zmax(zmax=5.0)
                second = np.asarray(evaluate()).copy()
                self.assertTrue(np.isfinite(first).all())
                self.assertTrue(np.isfinite(second).all())
                self.assertFalse(np.array_equal(first, second))
                ci.init_nonlimber_zmax(zmax=4.0)
                restored = np.asarray(evaluate()).copy()
                self.assertTrue(np.array_equal(first, restored))
            finally:
                model.close()

        def test_invalid_endpoints(self):
            """Reject values below four, NaN and either infinity before prediction."""
            import sys

            ci = _interface(u)
            directory = os.path.dirname(os.path.abspath(ci.__file__))
            module = ci.__name__
            code = (
                "import importlib, sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "ci = importlib.import_module(sys.argv[2])\n"
                "ci.initial_setup()\n"
                "ci.init_nonlimber_zmax(zmax=float(sys.argv[3]))\n"
            )
            for value in [
                "3.999",
                "3",
                "0",
                "-1",
                "nan",
                "inf",
                "-inf",
            ]:
                with self.subTest(value=value):
                    command = [
                        sys.executable,
                        "-B",
                        "-c",
                        code,
                        directory,
                        module,
                        value,
                    ]
                    result = run_worker(
                        args=command,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "must be finite and >= 4.0",
                        result.stdout + result.stderr,
                    )

    TestEndpoint.__name__ = name
    TestEndpoint.__qualname__ = name
    return TestEndpoint


def common_sequences(
    space,  # "real" or "fourier", the examples' binning space
    shear_example=None,  # an EXAMPLES key whose evaluation computes cosmic shear
    lens_example=None,  # an EXAMPLES key with lens bins in its vector
    nsource=0,  # number of source redshift bins
    nlens=0,  # number of lens redshift bins
    tatt=False,  # True when shear_example has a TATT variant
    rebuild_example=None,  # the EXAMPLES key S10 builds after lens_example
    baryons=None,  # baryonic-feedback choices for the checks
    lens_bins=True,  # False skips S2
):
    """The setting sequences every project with these examples can run.

    Each sequence reproduces one class of notebook-safety gap (the
    catalog of the notebook-safety plan): bin counts changed in one
    process (S1, S2, and S2-without-recount, which must stop with a
    named error), the IA model (S6), the bias model (S7), the run mode
    (S8), a baryon scenario loaded and reset (S9), a second model built
    after initial_setup (S10), init_data called twice (S11), and a
    binning or probe change after init_data (S12, a named error).

    Arguments:
      space           = "real" or "fourier", the examples' binning space.
      shear_example   = an EXAMPLES key whose evaluation computes cosmic shear (S1, S6,
                        S8), or None.
      lens_example    = an EXAMPLES key with lens bins in its vector (S2, S7, S9, S11,
                        S12), or None.
      nsource, nlens  = the source and lens bin counts of those examples.
      tatt            = True when shear_example has a TATT variant (S6 starts from the
                        TATT point, whose second-order amplitudes are not zero).
      rebuild_example = the EXAMPLES key S10 builds after lens_example, or None to skip
                        S10.
      baryons         = (scenario, HDF5 library file in the dataset folder) for S9 and
                        S10, or None.
      lens_bins       = False skips S2 (a gg cross-pair list names lens bins, so the lens
                        count cannot change under it).

    Returns:
      a list of sequence dictionaries (setting_sequence_suite).
    """
    if "real" == space:
        shear = ["xi_pm_tomo"]
        lens = ["w_gg_tomo", "w_gammat_tomo"]
    else:
        shear = ["C_ss_tomo_limber"]
        lens = ["C_gg_tomo", "C_gs_tomo_limber"]
    sequences = []
    if shear_example is not None:
        sequences.append(
            {
                "name": "S1_source_bins",
                "base": shear_example,
                "steps": [
                    [("source_bins", {"nbin": nsource - 1})],
                    [("source_bins", {"nbin": nsource + 1})],
                    [("source_bins", {"nbin": nsource})],
                ],
                "evaluate": shear,
                "fresh": "base_first",
                "compare": [2, 3],
                "expect": "bitwise",
            },
        )
        sequences.append(
            {
                "name": "S8_runmode_round_trip",
                "base": shear_example,
                "steps": [
                    [("call", {"name": "init_cosmo_runmode",
                                 "is_linear": True})],
                    [("call", {"name": "init_cosmo_runmode",
                                 "is_linear": False})],
                ],
                "evaluate": "masked",
                "compare": [1, 2],
                "expect": "bitwise",
            },
        )
        if tatt:
            sequences.append(
                {
                    "name": "S6_ia_model_round_trip",
                    "base": shear_example,
                    "tatt": True,
                    "steps": [[("ia_model", {"model": 0})],
                          [("ia_model", {"model": 1})]],
                    "evaluate": "masked",
                    "compare": [1, 2],
                    "expect": "bitwise",
                },
            )
    if lens_example is not None:
        recount = [
            ("call", {"name": "init_adopt_limber_gg",
                             "adopt_limber_gg": 0}),
            ("lens_bins", {"nbin": nlens - 1}),
        ]
    if lens_example is not None and lens_bins:
        sequences.append(
            {
                "name": "S2_lens_bins",
                "base": lens_example,
                "steps": [recount, [("lens_bins", {"nbin": nlens + 1})]],
                "evaluate": lens,
                "fresh": "base_first",
                "compare": [1, 2],
                "expect": "bitwise",
            },
        )
        if "real" == space:
            sequences.append(
                {
                    "name": "S2_lens_bins_without_recount",
                    "base": lens_example,
                    "steps": [
                        recount,
                        [("lens_bins", {"nbin": nlens + 1,
                                          "recount": False})],
                    ],
                    "evaluate": "w_gg_tomo",
                    "fresh": "base_first",
                    "expect": "fatal:call init_ntomo_powerspectra",
                },
            )
    if lens_example is not None:
        sequences.append(
            {
                "name": "S7_bias_model_round_trip",
                "base": lens_example,
                "steps": [[("bias_b1", {"code": 2})], [("bias_b1", {})]],
                "evaluate": "masked",
                "compare": [1, 2],
                "expect": "bitwise",
            },
        )
        sequences.append(
            {
                "name": "S11_init_data_twice",
                "base": lens_example,
                "steps": [[("init_data", {"drop": 40})],
                      [("init_data", {"drop": 120})]],
                "evaluate": "chi2",
                "compare": [1, 2],
                "expect": "bitwise",
            },
        )
        sequences.append(
            {
                "name": "S12_binning_change_after_init_data",
                "base": lens_example,
                "steps": [[("halve_binning", {})]],
                "evaluate": "masked",
                "expect": "fatal:re-run init_data",
            },
        )
        sequences.append(
            {
                "name": "S12_probe_change_after_init_data",
                "base": lens_example,
                "steps": [[("call", {"name": "init_probes",
                                 "possible_probes": "xi"})]],
                "evaluate": "masked",
                "expect": "fatal:re-run init_data",
            },
        )
        if baryons is not None:
            load = ("baryons", {"sim": baryons[0], "allsims": baryons[1]})
            sequences.append(
                {
                    "name": "S9_baryons_load_and_reset",
                    "base": lens_example,
                    "steps": [[load], [("call", {"name": "reset_bary_struct"})]],
                    "evaluate": "masked",
                    "compare": [1, 2],
                    "expect": "bitwise",
                },
            )
        if rebuild_example is not None:
            # the first model turns settings on (linear P(k), a baryon
            # scenario); the rebuild then constructs a second model in
            # the same process, whose initialize runs initial_setup, so
            # any first-model state that survives the reset shows up
            # against a fresh build of the second model
            setup = [("call", {"name": "init_cosmo_runmode",
                               "is_linear": True})]
            if baryons is not None:
                setup.append(("baryons", {"sim": baryons[0],
                                          "allsims": baryons[1]}))
            setup.append(("rebuild", {"example": rebuild_example}))
            sequences.append(
                {
                    "name": "S10_second_model_after_initial_setup",
                    "base": lens_example,
                    "steps": [setup],
                    "evaluate": "masked",
                    "expect": "bitwise",
                },
            )
    return sequences


def setting_sequence_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    sequences,  # the list of sequence dictionaries
):
    """Build the class that changes settings in one process.

    A notebook changes cosmolike settings between evaluations without
    restarting the kernel. Every such change must give the numbers a
    process seeing only the final settings gives. Each sequence is a
    plain dictionary:

      {"name": str, "base": EXAMPLES key, "overrides": optional
       {likelihood key: value} of the base build,
       "steps": [[(op, kwargs), ...], ...], "evaluate": an evaluator
       name or a list of them, "expect": "bitwise" or "fatal:<text>",
       "compare": optional step numbers whose vectors are compared
       (default: the last), "fresh": optional "ops_first" or
       "base_first", "fresh_steps": optional steps of the fresh leg
       (default: "steps"), "check": optional (check name, kwargs)}

    The operations, evaluators and checks are the SEQUENCE_OPS,
    SEQUENCE_EVALUATORS and SEQUENCE_CHECKS tables in shared_test_units/harness.py;
    _sequence_worker documents the two legs. For "bitwise" the class
    runs the in-process leg once and one fresh leg per compared step,
    each in its own worker, and asserts exact float64 equality. For
    "fatal:<text>" the in-process leg must exit with an error whose
    output contains <text>.

    Arguments:
      u         = the project's cocoa_test_utils module.
      name      = the class name to build (the caller assigns the class to this same
                  module-level name).
      sequences = the list of sequence dictionaries; each becomes one test method
                  test_<sequence name>.

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    class TestSettingSequences(unittest.TestCase):
        """Settings changed in one process against a fresh process."""

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify saved inputs when the project uses them."""
            u.require_cocoa_environment()
            if u._H.sequence_inputs is None:
                u.verify_frozen()

    def make_test(sequence):
        """Build the test method for one settings sequence.

        A sequence changes CosmoLike settings step by step in one
        process, as a notebook does between evaluations. The method
        compares that in-process leg against a fresh process started
        directly at the final settings: `expect` "bitwise" requires
        exact agreement, and an `expect` of "fatal:<text>" requires
        the unsafe change to stop with the named error.
        """
        def test(self):
            """Run the sequence's legs and compare or expect the refusal."""
            import numpy as np
            print(
                f"\n  sequence {sequence['name']} (base "
                f"{sequence['base']}, {len(sequence['steps'])} steps)",
                flush=True,
            )
            for step, operations in enumerate(sequence["steps"], start=1):
                for operation, arguments in operations:
                    print(f"    change {step}: {operation} {arguments}", flush=True)
            print("    checking updates in one process against independent fresh processes"
                  if "bitwise" == sequence["expect"] else
                  "    checking that the unsafe change is refused with the required message",
                  flush=True)
            (
                code,
                output,
                inprocess,
            ) = u._H.run_sequence_leg(
                sequence, "inprocess")
            expect = sequence["expect"]
            if expect.startswith("fatal:"):
                text = expect[len("fatal:"):]
                self.assertNotEqual(
                    code,
                    0,
                    f"{sequence['name']}: the sequence ran to the end; it "
                    f"must stop with an error naming '{text}'",
                )
                self.assertIn(
                    text,
                    output,
                    f"{sequence['name']}: the process stopped (exit code "
                    f"{code}) without the message '{text}':\n"
                    f"{output[-3000:]}",
                )
                print(f"    PASS expected rejection (exit {code}): {text}", flush=True)
                return
            self.assertEqual(
                code,
                0,
                f"{sequence['name']}: the in-process leg failed (exit code "
                f"{code}):\n{output[-3000:]}",
            )
            compare = sequence.get("compare", [len(sequence["steps"])])
            for upto in compare:
                (
                    code,
                    output,
                    fresh,
                ) = u._H.run_sequence_leg(
                    sequence,
                    "fresh",
                    upto=upto,
                )
                self.assertEqual(
                    code,
                    0,
                    f"{sequence['name']}: the fresh leg of step {upto} "
                    f"failed (exit code {code}):\n{output[-3000:]}",
                )
                key = f"v{upto}"
                same = np.array_equal(inprocess[key], fresh[key])
                print(
                    f"    step {upto}: {inprocess[key].size} entries, "
                    f"in-process {'==' if same else '!='} fresh",
                    flush=True,
                )
                self.assertTrue(
                    same,
                    f"{sequence['name']}: after step {upto} the in-process "
                    "vector differs from a fresh process at the same "
                    "settings: a cached table did not follow the change",
                )
                print(f"    PASS step {upto}: exact equality, no numerical tolerance",
                      flush=True)

        test.__name__ = f"test_{sequence['name']}"
        # One job includes the complete in-process sequence and all
        # its fresh comparisons. Separate sequences share no workers.
        legs = 1
        if "bitwise" == sequence["expect"]:
            legs += len(sequence.get("compare", [len(sequence["steps"])]))
        test.mpi_independent_cost = 4 * legs
        test.__doc__ = f"Setting sequence {sequence['name']}."
        return test

    for sequence in sequences:
        test = make_test(sequence)
        setattr(
            TestSettingSequences,
            test.__name__,
            test,
        )
    TestSettingSequences.__name__ = name
    TestSettingSequences.__qualname__ = name
    return TestSettingSequences
