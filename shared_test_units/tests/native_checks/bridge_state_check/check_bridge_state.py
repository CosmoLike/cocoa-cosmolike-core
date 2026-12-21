#!/usr/bin/env python3
"""Check state transitions of a supplied-bispectrum three-point bridge.

Use --interface and --module to select a current native extension. Each
sequence runs in a fresh process, so fatal native guards cannot end the
parent check and state from one sequence cannot affect another. The tests
compare IA mode switches and source-bin resizing against fresh-process
results, require named refusals, and check that retained models remain valid.

A second current-compatible extension may be supplied with
--reference-interface. The consistent IA sequence must then give identical
bitwise fingerprints in both builds.

Example, from Cocoa with its local Python environment active:

    python "$CORE/shared_test_units/tests/native_checks/bridge_state_check/check_bridge_state.py" \\
      --interface "$INTERFACE" --module "$MODULE" --threads 1

How to read this file:
  Read `main` for the parent process and its sequence order. `run_child` isolates each
  native state transition; `require_success` and `require_refusal` interpret its
  result. The `sequence_` functions build the test states, while `child_main` imports
  the selected extension inside the child.
"""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from shared_test_units import worker_process

# A child evaluates at most a few small models. The timeout
# only exists so a hanging child fails the check instead of stalling it.
CHILD_TIMEOUT_SECONDS = 300

# A child prints its result as one JSON line that starts with this tag.
RESULT_TAG = "RESULT "

# The diagnostics the two refusals print through log_fatal.
CT_DIAGNOSTIC = "C_t needs nuisance.IA = IA_REDSHIFT_EVOLUTION"
TABLE_DIAGNOSTIC = "the source table was installed for {} bins but {} are declared"

# Text that UBSan prints for every undefined-behavior report.
SANITIZER_TEXT = "runtime error:"

# IA registry flags of IA.h, as the bridge's init_IA receives them.
IA_MODEL_TATT = 1
IA_REDSHIFT_BINNING = 2
IA_REDSHIFT_EVOLUTION = 3

# The final power-law amplitudes every IA sequence ends with: entry 0 is
# the amplitude, entry 1 the redshift exponent, and B_TA uses entry 0
# only. The arrays have three entries because the setter needs at least
# one per declared source bin.
POWER_LAW = {
    "A1": (
        0.8,
        0.35,
        0.0,
    ),
    "A2": (
        -1.1,
        -0.65,
        0.0,
    ),
    "B_TA": (
        0.9,
        0.0,
        0.0,
    ),
}

# A different earlier power law for the round trip of stage 4.
EARLY_POWER_LAW = {
    "A1": (
        1.2,
        0.1,
        0.0,
    ),
    "A2": (
        0.4,
        0.2,
        0.0,
    ),
    "B_TA": (
        0.5,
        0.0,
        0.0,
    ),
}

# The binned amplitudes of the red-team reproduction: one entry per source
# bin. The bin-2 A2 value 1.7 is the one that leaked into C_t.
BINNED = {
    "A1": (
        0.3,
        0.4,
        0.5,
    ),
    "A2": (
        0.7,
        0.8,
        1.7,
    ),
    "B_TA": (
        0.0,
        0.0,
        0.0,
    ),
}


def run_child(
    name,  # the sequence name (a key of SEQUENCES)
    build,  # build folder of the extension the child imports
    threads,  # OMP_NUM_THREADS of the child
):
    """Run one sequence in a child process and return what it reported.

    Arguments:
      name    = the sequence name (a key of SEQUENCES)
      build   = build folder of the extension the child imports
      threads = OMP_NUM_THREADS of the child

    Returns:
      a dict with "code" (the exit code; negative for a signal), "output"
      (stdout and stderr joined) and "result" (the parsed RESULT line, or
      None when the child printed none).

    Raises:
      AssertionError when the child's output holds a sanitizer report;
      subprocess.TimeoutExpired when the child hangs.
    """

    # Give each sequence a fresh extension process and a fixed thread setting.
    environment = dict(os.environ)
    environment["OMP_NUM_THREADS"] = str(threads)
    for key in ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS",
                "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[key] = "1"
    child = worker_process.run_worker(
        [
            sys.executable,
            os.path.abspath(__file__),
            "--child",
            name,
            "--build",
            build,
            "--threads",
            str(threads),
        ],
        capture_output=True,
        text=True,
        env=environment,
        timeout=CHILD_TIMEOUT_SECONDS,
    )

    # Native fatal guards report on stderr; the tagged JSON result appears only after a
    # successful sequence.
    output = child.stdout + child.stderr
    assert SANITIZER_TEXT not in output, (
        f"sequence {name} in {build} printed a sanitizer report:\n{output}")
    result = None
    for line in child.stdout.splitlines():
        if line.startswith(RESULT_TAG):
            result = json.loads(line[len(RESULT_TAG):])
    return {
        "code": child.returncode,
        "output": output,
        "result": result,
    }


def require_success(
    run,  # the dict from run_child
    name,  # the sequence name, for the message
):
    """Assert that a child finished normally and reported a result.

    Arguments:
      run  = the dict from run_child
      name = the sequence name, for the message

    Returns:
      the child's result dict.
    """
    assert 0 == run["code"] and run["result"] is not None, (
        f"sequence {name} must succeed; it exited {run['code']} with "
        f"output:\n{run['output']}")
    return run["result"]


def require_refusal(
    run,  # the dict from run_child
    name,  # the sequence name, for the message
    diagnostic,  # text the refusal must print
):
    """Assert that a child stopped through log_fatal with a diagnostic.

    log_fatal is followed by exit(1), so the exit code must be exactly 1:
    a negative code is a signal (a crash), and 0 means the refused call
    went through.

    Arguments:
      run        = the dict from run_child
      name       = the sequence name, for the message
      diagnostic = text the refusal must print

    Returns:
      nothing.
    """

    # A refusal passes only when the child exits as expected, names the native guard,
    # and emits no success result.
    assert 1 == run["code"], (
        f"sequence {name} must exit 1 through log_fatal; it exited "
        f"{run['code']} with output:\n{run['output']}")
    assert diagnostic in run["output"], (
        f"sequence {name} exited 1 without the diagnostic "
        f"{diagnostic!r}; output:\n{run['output']}")
    assert run["result"] is None, (
        f"sequence {name} reported a result after the refused call")


def check_ia_switch(
    live,  # build folder of the live extension
    threads,  # OpenMP threads of the children
):
    """Stage 3: binned to power law against a fresh power-law process.

    Arguments:
      live    = build folder of the live extension
      threads = OpenMP threads of the children

    Returns:
      the fresh power-law result, reused by stage 4.
    """

    # Compare a direct power-law state with a binned-to-power-law switch in separate
    # children.
    fresh = require_success(run_child(
        "fresh_power_law",
        live,
        threads,
    ),
                            "fresh_power_law")
    switched = require_success(
        run_child(
            "binned_to_power_law",
            live,
            threads,
        ),
        "binned_to_power_law",
    )

    # The binned C_t term must not survive the mode switch into a power-law calculation.
    assert 0.0 == switched["ct"], (
        f"after the binned-to-power-law switch C_t = {switched['ct']}; "
        "the old bin-2 A2 amplitude 1.7 leaked into the C_t slot")
    assert switched["ia"] == fresh["ia"], (
        "the IA dictionary after the switch differs from a fresh "
        f"power-law process:\n{switched['ia']}\n{fresh['ia']}")
    assert switched["multipoles"] == fresh["multipoles"], (
        "the b_L multipoles after the switch differ from a fresh "
        "power-law process")
    print(
        "PASS stage 3: binned -> power law gives C_t = 0.0 and the "
        "fresh process's IA dictionary and b_L bitwise",
    )
    return fresh


def check_round_trip(
    live,  # build folder of the live extension
    threads,  # OpenMP threads of the children
    fresh,  # the fresh power-law result of stage 3
):
    """Stage 4: power law -> binned -> power law against a fresh process.

    Arguments:
      live    = build folder of the live extension
      threads = OpenMP threads of the children
      fresh   = the fresh power-law result of stage 3

    Returns:
      nothing.
    """

    # Return to the same final power-law model after visiting another IA mode.
    trip = require_success(
        run_child(
            "power_law_round_trip",
            live,
            threads,
        ),
        "power_law_round_trip",
    )

    # Confirm the intermediate C_t value was installed, then remove that diagnostic from
    # the final-state comparison.
    assert 0.25 == trip.pop("ct_installed"), (
        "the explicitly installed C_t = 0.25 did not read back before the "
        "round trip, so the sequence does not test its reset")
    assert 0.0 == trip["ct"], (
        f"after the round trip C_t = {trip['ct']}; neither the old C_t "
        "0.25 nor the bin-2 A2 amplitude 1.7 may survive the mode changes")
    assert trip["ia"] == fresh["ia"], (
        "the IA dictionary after the round trip differs from a fresh "
        f"power-law process:\n{trip['ia']}\n{fresh['ia']}")
    assert trip["multipoles"] == fresh["multipoles"], (
        "the b_L multipoles after the round trip differ from a fresh "
        "power-law process")
    print(
        "PASS stage 4: power law with C_t = 0.25 -> binned -> power law "
        "reads C_t = 0.0 and equals the fresh process bitwise",
    )


def check_ct_refusal(
    live,  # build folder of the live extension
    threads,  # OpenMP threads of the children
):
    """Stage 5: the C_t setter under the binned mode exits through log_fatal.

    Arguments:
      live    = build folder of the live extension
      threads = OpenMP threads of the children

    Returns:
      nothing.
    """
    run = run_child(
        "ct_under_binned",
        live,
        threads,
    )
    require_refusal(
        run,
        "ct_under_binned",
        CT_DIAGNOSTIC,
    )
    print("PASS stage 5: C_t under IA_REDSHIFT_BINNING exits 1 through "
          "log_fatal")


def check_source_resize(
    live,  # build folder of the live extension
    threads,  # OpenMP threads of the children
):
    """Stage 6: bin-count changes refuse until the matching table arrives.

    Arguments:
      live    = build folder of the live extension
      threads = OpenMP threads of the children

    Returns:
      nothing.
    """

    # Growing or shrinking the declared source-bin count before reinstalling a table
    # must trigger a named refusal.
    grow = run_child(
        "grow_before_install",
        live,
        threads,
    )
    require_refusal(
        grow,
        "grow_before_install",
        TABLE_DIAGNOSTIC.format(2, 3),
    )
    shrink = run_child(
        "shrink_before_install",
        live,
        threads,
    )
    require_refusal(
        shrink,
        "shrink_before_install",
        TABLE_DIAGNOSTIC.format(3, 2),
    )

    # A legal resize and reinstall must advance the model generation and recover the
    # original three-bin result.
    trip = require_success(
        run_child(
            "resize_round_trip",
            live,
            threads,
        ),
        "resize_round_trip",
    )
    assert trip["generations"][0] < trip["generations"][1] < \
        trip["generations"][2], (
            f"every resize must build a new model: generations "
            f"{trip['generations']}")
    assert trip["three_bin_finite"], (
        "the three-bin model's b_L multipoles are not finite")
    assert trip["first"] == trip["last"], (
        "the two-bin model after 2 -> 3 -> 2 bins differs from the first "
        "two-bin model")
    print(
        "PASS stage 6: 2 -> 3 and 3 -> 2 bins without a new table exit 1; "
        "2 -> 3 -> 2 with matching tables builds and returns bitwise",
    )


def check_control(
    live,  # build folder of the live extension
    reference,  # build folder of the reference extension
    threads,  # OpenMP threads of the children
):
    """Compare a consistent sequence across two current-compatible builds.

    Arguments:
      live      = build folder of the live extension
      reference = build folder of the reference extension
      threads   = OpenMP threads of the children

    Returns:
      nothing.
    """

    # Run identical consistent states against the selected and comparison builds.
    selected = require_success(run_child(
        "consistent",
        live,
        threads,
    ),
                          "consistent (live)")
    comparison = require_success(
        run_child(
            "consistent",
            reference,
            threads,
        ),
        "consistent (reference)",
    )

    # Compare every recorded state fingerprint rather than a single summary number.
    for key in selected:
        assert selected[key] == comparison[key], (
            f"the consistent sequence differs between current builds "
            f"in {key!r}:\n{selected[key]}\n{comparison[key]}")
    print(
        "PASS consistent sequence: bitwise-identical IA dictionaries, "
        "b_L and radial tables across the selected builds",
    )


# ---------------------------------------------------------------------------
# Child side: the sequences, run inside the child process.
# ---------------------------------------------------------------------------


def analytic_point(
    numpy,  # the numpy module
    nbin,  # number of source bins (at most three)
):
    """Deterministic analytic inputs for one model, with nbin source bins.

    The forms use controlled spectra and source densities: a
    smooth linear spectrum, a nonlinear table that evolves differently
    from D^2, chi(z) = 3000 z / (1 + 0.35 z) in Mpc/h, D(z) = 1/(1+z) (so
    the core's G = D (1+z) is one), and source densities
    z^2 exp(-(z/z0)^1.5) that vanish at z = 0, with z0 = 0.6, 0.95, 1.3.

    Arguments:
      numpy = the numpy module
      nbin  = number of source bins (at most three)

    Returns:
      a dict of the installer arrays, plus los_zmin and nlos, the lower
      redshift end and the Gauss-Legendre order of the line of sight.
    """

    # Build the controlled power-spectrum and redshift grids; these arrays stand in for
    # supplied theory inputs.
    k = numpy.geomspace(
        1.0e-5,
        1.0e3,
        96,
    )
    z = numpy.linspace(
        0.0,
        2.0,
        41,
    )
    linear = 2.0e4 * k / (1.0 + (k / 0.15) ** 2) ** 1.8
    nonlinear0 = linear * (1.0 + (k / 0.35) ** 2) ** 0.22
    nonlinear = nonlinear0[None, :] / (1.0 + z[:, None]) ** 2.4
    growth = 1.0 / (1.0 + z)
    linear_table = linear[None, :] * growth[:, None] ** 2

    # Give each declared source bin its own normalized redshift distribution.
    sources = []
    for z0 in (
        0.6,
        0.95,
        1.3,
    )[:nbin]:
        sources.append(z ** 2 * numpy.exp(-(z / z0) ** 1.5))
    # The installers take ln P flattened as lnP[i*nz + j] with i the k
    # index and j the z index; Fortran order of an [nz, nk] array is
    # exactly that layout.
    return {
        "log10k": numpy.ascontiguousarray(numpy.log10(k)),
        "z": z,
        "lnPnl": numpy.ascontiguousarray(
            numpy.log(nonlinear).flatten(order="F")),
        "lnPlin": numpy.ascontiguousarray(
            numpy.log(linear_table).flatten(order="F")),
        "chi": 3000.0 * z / (1.0 + 0.35 * z),
        "G": numpy.ascontiguousarray(growth * (1.0 + z)),
        "nofz": numpy.ascontiguousarray(
            numpy.column_stack([z] + sources)),
        "los_zmin": 0.005,
        "nlos": 25,
    }


def install_background(
    core,  # the extension's core submodule
    numpy,  # the numpy module
    nbin,  # number of source bins
):
    """Install cosmology, tables, sources and scalars; no IA state.

    Arguments:
      core  = the extension's core submodule
      numpy = the numpy module
      nbin  = number of source bins

    Returns:
      nothing.
    """

    # Install the controlled cosmology, power tables and distance background before
    # constructing a model.
    point = analytic_point(numpy, nbin)
    core.set_cosmological_parameters(
        omega_matter=0.3,
        omega_baryon=0.048,
        hubble=70.0,
        omega_nu_h2=0.0,
    )
    core.set_non_linear_power_spectrum(
        log10k=point["log10k"],
        z=point["z"],
        lnP=point["lnPnl"],
    )

    # The linear and nonlinear tables share the same wave-number and redshift grids.
    core.set_linear_power_spectrum(
        log10k=point["log10k"],
        z=point["z"],
        lnP=point["lnPlin"],
    )
    core.set_distances(z=point["z"], chi=point["chi"])
    core.set_growth(z=point["z"], G=point["G"])
    install_sources(
        core,
        numpy,
        nbin,
    )
    core.set_scalars(
        ns=0.965,
        sigma8=0.8,
        w0=-1.0,
        wa=0.0,
    )
    core.set_los(
        los_zmin=point["los_zmin"],
        nlos=point["nlos"],
    )
    core.set_resolution(
        kernel_nz=101,
        source_readers=1,
        table_boost=8,
    )

    # Return the installed input record for later state and ownership comparisons.
    baseline = {
        "z": numpy.linspace(0.0, 2.0, 4),
        "logk": numpy.linspace(-16.0, 16.0, 5),
        "logu": numpy.linspace(-40.0, 0.0, 6),
        "v": numpy.linspace(0.0, 1.0, 4),
        "log_bispectrum": numpy.full(4 * 5 * 6 * 4, numpy.log(7.0)),
        "boost": 2,
        "clamp": 0,
    }
    core.set_baseline_bispectrum(
        baseline=baseline,
        omega_m_z=numpy.full(point["z"].shape, 0.3),
        sigma8=0.8,
    )


def install_sources(
    core,  # the extension's core submodule
    numpy,  # the numpy module
    nbin,  # number of source bins
):
    """Declare nbin source bins and install their matching n(z) table.

    Arguments:
      core  = the extension's core submodule
      numpy = the numpy module
      nbin  = number of source bins

    Returns:
      nothing.
    """
    point = analytic_point(numpy, nbin)
    core.set_source_sample_size(ntomo=nbin)
    core.set_source_sample(nofz=point["nofz"])
    core.set_nuisance_shear_photoz(bias=numpy.zeros(nbin))


def install_ia(
    core,  # the extension's core submodule
    numpy,  # the numpy module
    mode,  # IA_REDSHIFT_BINNING or IA_REDSHIFT_EVOLUTION
    values,  # one of the amplitude dicts (POWER_LAW, BINNED, ...)
):
    """Select an IA redshift mode (TATT model) and install its amplitudes.

    Arguments:
      core   = the extension's core submodule
      numpy  = the numpy module
      mode   = IA_REDSHIFT_BINNING or IA_REDSHIFT_EVOLUTION
      values = one of the amplitude dicts (POWER_LAW, BINNED, ...)

    Returns:
      nothing.
    """
    core.init_IA(
        ia_model=IA_MODEL_TATT,
        ia_redshift_evolution=mode,
        ia_code=0,
    )
    core.set_nuisance_ia(
        A1=numpy.array(values["A1"]),
        A2=numpy.array(values["A2"]),
        B_TA=numpy.array(values["B_TA"]),
    )


def fingerprint(
    numpy,  # the numpy module
    value,  # a float, int, numpy array or dict of those
):
    """Exact, JSON-safe form of a result, for bitwise comparison.

    Floats become their hexadecimal form (float.hex is exact), arrays
    their shape, dtype and the SHA-256 of their bytes; dicts are
    fingerprinted entry by entry.

    Arguments:
      numpy = the numpy module
      value = a float, int, numpy array or dict of those

    Returns:
      the fingerprint (str, int, list or dict).
    """

    # Preserve dictionary keys and array bytes in the fingerprint so equal hashes mean
    # equal reported state.
    if isinstance(value, dict):
        return {key: fingerprint(numpy, value[key]) for key in sorted(value)}
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, int):
        return value
    array = numpy.ascontiguousarray(value)
    digest = hashlib.sha256(array.tobytes()).hexdigest()
    return [
        list(array.shape),
        str(array.dtype),
        digest,
    ]


def multipoles(
    core,  # the extension's core submodule
    numpy,  # the numpy module
    bins,  # three source-bin indices of the sampled triplet
):
    """Build (or reuse) the model and sample its b_L multipoles.

    The b_L table is the model's IA-dependent prediction; it is sampled
    with the IA dictionary the bridge translates from the structs.

    Arguments:
      core  = the extension's core submodule
      numpy = the numpy module
      bins  = three source-bin indices of the sampled triplet

    Returns:
      (ia, table): the IA dictionary and the b_L array.
    """

    # Materialize the native model only after all supplied tables and IA controls are
    # installed.
    model = core.model_from_core()
    ia = core.ia_parameters_from_core()
    ell = numpy.geomspace(
        20.0,
        3000.0,
        12,
    )
    triplet = numpy.array(bins, dtype=numpy.int32)

    # Read the same three-point multipoles used by the bridge, then compare their
    # bitwise fingerprints.
    table = model.multipoles(
        ell=ell,
        bins=triplet,
        parameters=ia,
        lmax=3,
        nmu=16,
    )
    return ia, table


def ia_result(
    core,  # the extension's core submodule
    numpy,  # the numpy module
):
    """The IA part of a stage 3 or 4 result, after the final power law.

    Arguments:
      core  = the extension's core submodule
      numpy = the numpy module

    Returns:
      a dict with the plain C_t value and the fingerprints.
    """
    ia, table = multipoles(
        core,
        numpy,
        (
            0,
            1,
            2,
        ),
    )

    if not numpy.all(numpy.isfinite(table)):
        raise AssertionError("IA multipoles must be finite")

    # Report both the IA parameters and the resulting multipoles from the same model
    # state.
    return {
        "ct": ia["ct"],
        "ia": fingerprint(numpy, ia),
        "multipoles": fingerprint(numpy, table),
    }


def sequence_fresh_power_law(
    core,  # compiled CosmoLike interface under test
    numpy,  # NumPy module used to construct the input arrays
):
    """A process that only ever installs the final power law."""
    core.initial_setup()
    install_background(
        core,
        numpy,
        3,
    )
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_EVOLUTION,
        POWER_LAW,
    )
    return ia_result(core, numpy)


def sequence_binned_to_power_law(
    core,  # compiled CosmoLike interface under test
    numpy,  # NumPy module used to construct the input arrays
):
    """The red-team sequence: binned amplitudes, then the power law."""
    # Switch from binned to power-law IA in one process to test retained bridge state.
    core.initial_setup()
    install_background(
        core,
        numpy,
        3,
    )
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_BINNING,
        BINNED,
    )
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_EVOLUTION,
        POWER_LAW,
    )
    return ia_result(core, numpy)


def sequence_power_law_round_trip(
    core,  # compiled CosmoLike interface under test
    numpy,  # NumPy module used to construct the input arrays
):
    """Power law with C_t and a built model, binned, then the power law."""
    core.initial_setup()
    install_background(
        core,
        numpy,
        3,
    )
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_EVOLUTION,
        EARLY_POWER_LAW,
    )
    core.set_nuisance_ia_ct(ct=0.25)
    ia, table = multipoles(
        core,
        numpy,
        (
            0,
            1,
            2,
        ),
    )

    # Capture the intermediate C_t coefficient before returning to the final power-law
    # mode.
    installed = ia["ct"]
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_BINNING,
        BINNED,
    )
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_EVOLUTION,
        POWER_LAW,
    )

    # The final record is compared with a fresh power-law process, including the
    # multipoles.
    result = ia_result(core, numpy)
    result["ct_installed"] = installed
    return result


def sequence_ct_under_binned(
    core,  # compiled CosmoLike interface under test
    numpy,  # NumPy module used to construct the input arrays
):
    """The C_t setter in binned mode; the setter must stop the process."""
    core.initial_setup()
    core.set_source_sample_size(ntomo=3)
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_BINNING,
        BINNED,
    )
    core.set_nuisance_ia_ct(ct=0.3)
    return {"reached": "the C_t setter returned under the binned mode"}


def sequence_grow_before_install(
    core,  # compiled CosmoLike interface under test
    numpy,  # NumPy module used to construct the input arrays
):
    """A two-bin model, then three bins declared without a new table."""

    # Grow the declared source-bin count without reinstalling its old smaller source
    # table.
    core.initial_setup()
    install_background(
        core,
        numpy,
        2,
    )
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_EVOLUTION,
        POWER_LAW,
    )
    multipoles(
        core,
        numpy,
        (
            0,
            1,
            0,
        ),
    )
    core.set_source_sample_size(ntomo=3)
    core.model_from_core()
    return {"reached": "a model was built from the two-bin table"}


def sequence_shrink_before_install(
    core,  # compiled CosmoLike interface under test
    numpy,  # NumPy module used to construct the input arrays
):
    """A three-bin model, then two bins declared without a new table."""

    # Shrink the declared source-bin count without reinstalling its old larger source
    # table.
    core.initial_setup()
    install_background(
        core,
        numpy,
        3,
    )
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_EVOLUTION,
        POWER_LAW,
    )
    multipoles(
        core,
        numpy,
        (
            0,
            1,
            2,
        ),
    )
    core.set_source_sample_size(ntomo=2)
    core.model_from_core()
    return {"reached": "a model was built from the three-bin table"}


def sequence_resize_round_trip(
    core,  # compiled CosmoLike interface under test
    numpy,  # NumPy module used to construct the input arrays
):
    """2 -> 3 -> 2 source bins, each with its matching table."""
    core.initial_setup()
    install_background(
        core,
        numpy,
        2,
    )
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_EVOLUTION,
        POWER_LAW,
    )

    # Track each model generation as the declared source-bin count and installed table
    # change.
    generations = []
    ia, first = multipoles(
        core,
        numpy,
        (
            0,
            1,
            0,
        ),
    )
    generations.append(core.model_generation())

    # Each legal resize updates the source table before constructing the next model.
    install_sources(
        core,
        numpy,
        3,
    )
    ia, middle = multipoles(
        core,
        numpy,
        (
            0,
            1,
            2,
        ),
    )
    generations.append(core.model_generation())
    install_sources(
        core,
        numpy,
        2,
    )
    ia, last = multipoles(
        core,
        numpy,
        (
            0,
            1,
            0,
        ),
    )
    generations.append(core.model_generation())

    # Report both endpoints so the parent can prove that the resize round trip restores
    # the same model.
    return {
        "generations": generations,
        "three_bin_finite": bool(numpy.all(numpy.isfinite(middle))),
        "first": fingerprint(numpy, first),
        "last": fingerprint(numpy, last),
    }


def sequence_consistent(
    core,  # compiled CosmoLike interface under test
    numpy,  # NumPy module used to construct the input arrays
):
    """A correct power-law setup, a model, a C_t change and a rebuild."""
    core.initial_setup()
    install_background(
        core,
        numpy,
        3,
    )
    install_ia(
        core,
        numpy,
        IA_REDSHIFT_EVOLUTION,
        POWER_LAW,
    )
    core.set_nuisance_ia_ct(ct=0.25)
    ia_a, table_a = multipoles(
        core,
        numpy,
        (
            0,
            1,
            2,
        ),
    )

    # The consistent sequence also reads the radial source table, which must agree
    # across builds.
    radial = core.model_from_core().radial()
    core.set_nuisance_ia_ct(ct=0.4)
    ia_b, table_b = multipoles(
        core,
        numpy,
        (
            0,
            2,
            1,
        ),
    )
    for table in (table_a, table_b):
        if not numpy.all(numpy.isfinite(table)):
            raise AssertionError("sequence multipoles must be finite")
    return {
        "ia_first": fingerprint(numpy, ia_a),
        "multipoles_first": fingerprint(numpy, table_a),
        "radial": fingerprint(numpy, dict(radial)),
        "ia_second": fingerprint(numpy, ia_b),
        "multipoles_second": fingerprint(numpy, table_b),
    }


SEQUENCES = {
    "fresh_power_law": sequence_fresh_power_law,
    "binned_to_power_law": sequence_binned_to_power_law,
    "power_law_round_trip": sequence_power_law_round_trip,
    "ct_under_binned": sequence_ct_under_binned,
    "grow_before_install": sequence_grow_before_install,
    "shrink_before_install": sequence_shrink_before_install,
    "resize_round_trip": sequence_resize_round_trip,
    "consistent": sequence_consistent,
}


def child_main(
    name,  # the sequence name
    build,  # build folder holding the extension
    threads,  # OpenMP threads of the extension
):
    """Run one sequence against the extension in build and print its result.

    Arguments:
      name    = the sequence name
      build   = build folder holding the extension
      threads = OpenMP threads of the extension

    Returns:
      nothing; prints one RESULT line.
    """
    import numpy
    sys.path.insert(0, build)

    # Import the selected extension only inside this child; verify its file lies in the
    # requested build folder.
    module = os.environ.get("COCOA_3PCF_MODULE")
    if not module:
        raise ValueError("COCOA_3PCF_MODULE must name the selected extension")
    compiled = importlib.import_module(module)
    where = os.path.dirname(os.path.abspath(compiled.__file__))
    assert where == os.path.abspath(build), (
        f"imported {compiled.__file__} instead of the extension in {build}")
    compiled.set_omp_threads(nthreads=threads)
    result = SEQUENCES[name](compiled.core, numpy)
    print(RESULT_TAG + json.dumps(result), flush=True)


def main():
    """Run every state sequence against an explicitly selected current build."""

    # The hidden child arguments preserve one public CLI while allowing isolated native
    # sequences.
    parser = argparse.ArgumentParser(
        description="Check the supplied-B three-point bridge state transitions.",
    )
    parser.add_argument("--interface", type=Path)
    parser.add_argument("--module")
    parser.add_argument("--reference-interface", type=Path)
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="OpenMP threads of every child (default 4)",
    )
    parser.add_argument("--child", choices=sorted(SEQUENCES),
                        help=argparse.SUPPRESS)
    parser.add_argument("--build", help=argparse.SUPPRESS)
    arguments = parser.parse_args()

    # A child runs exactly one sequence and returns its tagged JSON result.
    if arguments.child is not None:
        if arguments.build is None:
            parser.error("--child requires --build")
        child_main(arguments.child, arguments.build, arguments.threads)
        return
    if arguments.interface is None or not arguments.module:
        parser.error(
            "current checks require --interface and --module; the older "
            "source-revision builder remains in Git history at 324d8fc"
        )
    if arguments.threads < 1:
        parser.error(f"--threads must be positive; observed {arguments.threads}")
    live = str(arguments.interface.resolve())
    if not Path(live).is_dir():
        parser.error(f"--interface is not a directory: {live}")
    reference = None
    if arguments.reference_interface is not None:
        reference = str(arguments.reference_interface.resolve())
        if not Path(reference).is_dir():
            parser.error(f"--reference-interface is not a directory: {reference}")
    os.environ["COCOA_3PCF_MODULE"] = arguments.module

    # Run state transitions in fixed order; each helper starts fresh children to isolate
    # native guards.
    fresh = check_ia_switch(live, arguments.threads)
    check_round_trip(live, arguments.threads, fresh)
    check_ct_refusal(live, arguments.threads)
    check_source_resize(live, arguments.threads)
    if reference is None:
        require_success(
            run_child("consistent", live, arguments.threads),
            "consistent",
        )
        print("PASS consistent IA sequence and radial table")
    else:
        check_control(live, reference, arguments.threads)
    print("bridge state check: PASS (current supplied-B interface)")


if "__main__" == __name__:
    main()
