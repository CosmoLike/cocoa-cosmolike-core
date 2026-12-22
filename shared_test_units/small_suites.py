r"""Bind focused data-vector checks to the project's own survey interface.

How to read this module
-----------------------
Start with build_cache_transition_test and run_sequence for compiled-state
changes, then check_mask_data_and_quadratic_form for the covariance check.
The build_grid_tests and build_emul2_tests factories bind later numerical
and provider checks to a project's interface. Skip C structure declarations
and worker launch code on a first reading. A test factory returns tests
for project pytest files; importing this module does not run a survey.

For cluster surveys, build_cluster_input_tests checks the measurement
files and the numerical kernels. Its synthetic catalog has one cluster
redshift bin and one richness bin, independent of either survey release.
"""

from ctypes import (
    CDLL,
    POINTER,
    Structure,
    c_double,
    c_int,
    c_void_p,
    cast,
)
import os
import math
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
import unittest
import tempfile

import pytest
import numpy as np
from cobaya.yaml import yaml_load_file
from cosmolike_notebook_utils.fisher import (
    get_FoM,
    get_ddv,
    get_fom_noise_weights,
    get_stencil_noise,
    predict_fom_noise,
)

from .worker_process import (
    omp_max_threads,
    required_omp_threads,
    run_worker,
)
from .projection_suites import _interface, _masked_vector_fn
from .emulator import check_emul2_providers


# Exercise native cache ownership transitions for real-space surveys.
#
# The C library owns measured vectors, binning, baryon PCs and FAST-PT tables.
# ``run_sequence`` changes one state in a child process so expected native
# refusals can exit without ending pytest. ``build_cache_transition_test``
# binds that worker to each survey's thin test wrapper.

class FastPTTable(Structure):
    """Mirror the C struct FPT (cosmolike/structs.h) for read-only table checks.

    A ctypes Structure lays out its _fields_ in memory the way a C
    compiler lays out a struct: in the listed order, with the platform's
    alignment. The Python names may differ from the C names, but the
    order and the C types must match FPT exactly, or every field after
    the first mismatch reads the wrong bytes. The C fields, in order:
    N, N_int, krange[2], k_cutoff, sigma4, tab, tab_int.

    POINTER(POINTER(c_double)) is the C type double**: an array of row
    pointers, one per table row, each pointing to the doubles of a row.
    """

    _fields_ = [
        ("count", c_int),
        ("internal_count", c_int),
        ("k_range", c_double * 2),
        ("cutoff", c_double),
        ("sigma4", c_double),
        ("table", POINTER(POINTER(c_double))),
        ("internal_table", POINTER(POINTER(c_double))),
    ]


def _table_rows(
    table,  # native FAST-PT table holding the spectrum and wavenumber rows
    count,  # number of native rows to copy
):
    """Copy the read-only native table before a producer replaces its allocation.

    Arguments:
        table = the FAST-PT struct exported by the native library.
        count = number of spectrum and wavenumber rows.
    Returns:
        A float array with shape (count, number of wavenumbers).
    """
    import numpy as np

    if count <= 0 or table.count <= 0 or not bool(table.table):
        raise ValueError(
            f"FAST-PT table has {table.count} columns and a null row array; "
            "positive columns and an allocated row array are required. "
            "Rebuild the native FAST-PT table before reading it."
        )
    rows = []
    for index in range(count):
        if not bool(table.table[index]):
            raise ValueError(
                f"FAST-PT row {index} is null; all {count} requested rows "
                "must be allocated. Rebuild the native table before reading it."
            )
        # table.table[index] is the C pointer of one row (a double*);
        # as_array wraps the C memory without a copy, so .copy() below
        # keeps the values after the C code frees that row
        row = np.ctypeslib.as_array(table.table[index], shape=(table.count,))
        rows.append(row.copy())
    return np.array(rows)


def _check_p13_convolutions(
    library,  # C functions of the loaded survey
    table,  # native IA spectra, k and linear power
):
    """Check native IA rows 3 and 7 against direct sums on the internal grid."""
    count = table.internal_count
    if not (count == 1300 and bool(table.internal_table)):
        raise ValueError(
            f"FAST-PT IA internal grid has {count} nodes and "
            f"allocated={bool(table.internal_table)}; expected 1300 allocated "
            "nodes. Set accuracy_boost=2 before rebuilding the native table."
        )
    rows = {}
    for index in (3, 7, 10, 11):
        if not bool(table.internal_table[index]):
            raise ValueError(
                f"FAST-PT IA internal row {index} is null; expected an "
                "allocated row. Rebuild the native IA table."
            )
        rows[index] = np.ctypeslib.as_array(
            table.internal_table[index], shape=(count,)
        ).copy()
    k = rows[10]
    pin = rows[11]
    if not (
        np.isclose(k[0], 0.05, rtol=1e-12, atol=0.0)
        and np.isclose(
            k[-1], 1e6 * math.exp(-math.log(k[1] / k[0])),
            rtol=1e-12, atol=0.0,
        )
        and np.all(np.diff(k) > 0.0)
    ):
        raise ValueError(
            "FAST-PT IA internal k grid differs from the 1300-node "
            "[0.05, 1e6) log grid; restore the native IA grid."
        )
    dlnk = math.log(k[1] / k[0])
    ratios = np.empty(2 * count - 1)
    delta_e2 = np.empty(2 * count - 1)
    mix_b = np.empty(2 * count - 1)
    native_kernels = library.fpt_ia_kernels
    native_kernels.argtypes = [c_int, c_double] + [POINTER(c_double)] * 3
    native_kernels.restype = None
    native_kernels(
        count,
        dlnk,
        ratios.ctypes.data_as(POINTER(c_double)),
        delta_e2.ctypes.data_as(POINTER(c_double)),
        mix_b.ctypes.data_as(POINTER(c_double)),
    )
    if not (np.isfinite(ratios).all() and np.isfinite(delta_e2).all()
            and np.isfinite(mix_b).all()):
        raise ValueError("FAST-PT IA kernels are nonfinite; expected finite values.")
    if not (
        ratios[0] > 1.0 and ratios[count-1] == 1.0 and ratios[-1] < 1.0
        and delta_e2[count-1] == 96.0
        and mix_b[count-1] == -1.0 / 42.0
    ):
        raise ValueError(
            "FAST-PT IA kernel ratio direction or midpoint normalization "
            "differs from the P13 definitions."
        )
    for index, kernel, numerator, denominator in (
        (3, delta_e2, 2., 896.),
        (7, mix_b, 4., 2.),
    ):
        # The slice at count-1+i sums Pin[j] kernel[count-1+i-j].
        convolution = np.convolve(pin, kernel)[count-1:2*count-1]
        reference = (
            numerator * (k*k*k) / (denominator * math.pi * math.pi)
            * pin * convolution * dlnk
        )
        actual = rows[index]
        if not (np.isfinite(reference).all() and np.isfinite(actual).all()
                and np.all(reference != 0.0)):
            raise ValueError(
                f"FAST-PT IA row {index} contains nonfinite or zero reference "
                "values; expected finite, nonzero values at every grid node."
            )
        relative_error = np.abs((actual - reference) / reference)
        worst = int(np.argmax(relative_error))
        maximum = float(relative_error[worst])
        if not maximum < 1e-11:
            raise AssertionError(
                f"FAST-PT IA row {index} differs from the direct sum by "
                f"{maximum:.3e} at node {worst}, k={k[worst]:.9g}. "
                "The maximum relative error must be below 1e-11."
            )


def _switch_fastpt(
    ci,  # compiled survey interface
    sector,  # FAST-PT table: ia for alignment or bias for galaxy bias
    changed_payload,  # True perturbs one value of the supplied Python spectrum
):
    """Check that native FAST-PT replaces a Python table at the same cosmology.

    The sequence: build the table with C-FAST-PT, install the same table
    (or a perturbed one) from Python, rebuild it natively twice, and, for
    the unperturbed table, read it once more. That last read must stop
    the process, because the native rebuild replaced the Python table
    that ia_code = 1 requires.

    Arguments:
        ci              = the populated compiled survey interface.
        sector          = which table to switch, either intrinsic alignment or
                          galaxy bias.
        changed_payload = whether to perturb one Python spectrum value.
    """
    import numpy as np

    # CDLL opens the compiled interface a second time; the dynamic loader
    # returns the copy already in memory, so library reaches the same C
    # globals that ci uses.
    library = CDLL(ci.__file__)
    # rebuild = the native producer (C-FAST-PT); read = the read path of
    # the data vector, which refuses a Python table that a rebuild
    # replaced; install = the Python setter of the same table
    if "ia" == sector:
        symbol = "FPTIA"
        rebuild = library.get_FPT_IA
        read = library.FPT_IA_tables
        install = ci.set_IA_PS
        # 12 rows: ten one-loop spectra, then k (row 10) and P_lin (row 11)
        rows, k_row = 12, 10
    elif "bias" == sector:
        symbol = "FPTbias"
        rebuild = library.get_FPT_bias
        read = library.FPT_bias_tables
        install = ci.set_bias_PS
        # 8 rows: five spectra and Pd1p3, then k (row 6) and P_lin (row 7)
        rows, k_row = 8, 6
    else:
        raise ValueError(
            f"FAST-PT sector {sector!r} is unknown; expected 'ia' or 'bias'. "
            "Pass a supported cache-transition check."
        )
    # both C functions take no argument and return void
    rebuild.restype = None
    rebuild.argtypes = []
    read.restype = None
    read.argtypes = []
    rebuild()
    # in_dll returns a view onto the global C struct FPTIA or FPTbias of
    # the library, not a copy: its fields always show the current values
    table = FastPTTable.in_dll(library, symbol)
    original = _table_rows(table, rows)
    # The setters take k in h/Mpc and P in (Mpc/h)^3. The C table
    # stores k times c/(100 km/s) and the spectra divided by its cube.
    scale = 2997.92458
    arguments = {
        "kmin": table.k_range[0] / scale,
        "kmax": table.k_range[1] / scale,
        "cutoff": table.cutoff / scale,
        "N": table.count,
    }
    if "bias" == sector:
        arguments["sigma4"] = table.sigma4 * scale**3
    # The payload is the array passed back to the C setter. Its k row
    # carries different units from the power spectra in the other rows.
    payload = original * scale**3
    payload[k_row] = original[k_row] / scale
    if changed_payload:
        # A changed spectrum makes the producer switch visible in the table.
        column = int(np.argmax(np.abs(payload[0])))
        if not (0.0 != payload[0, column]):
            raise ValueError(
                f"FAST-PT spectrum peak is {payload[0, column]}; expected a "
                "nonzero value before perturbation. Check the native table."
            )
        payload[0, column] *= 1.125
    # TATT (ia_model 1) with redshift evolution (3, IA_REDSHIFT_EVOLUTION).
    # ia_code = 1 selects the Python FAST-PT route: from here on the read
    # path accepts only a table installed by set_IA_PS / set_bias_PS.
    ci.init_IA(
        ia_model=1,
        ia_redshift_evolution=3,
        ia_code=1,
    )
    # The address of the row-pointer array as a Python int: cast
    # reinterprets the double** as a void*, and .value is its address.
    # The same address after the setter means it allocated nothing new.
    address = cast(table.table, c_void_p).value
    # ravel flattens the rows into one 1D array, row after row; the
    # ** prefix passes the dictionary entries as keyword arguments
    install(PS=payload.ravel(), **arguments)
    # the setter marked the table as installed from Python: accepted
    read()
    if changed_payload:
        if not (table.table[0][column] != original[0, column]):
            raise ValueError(
                f"FAST-PT changed payload produced {table.table[0][column]} "
                f"at column {column}; expected a change from {original[0, column]}. "
                "Check the Python setter."
            )
    else:
        # Identical input takes the setter's no-allocation path. The Python
        # setter still claims the table even though the address is unchanged.
        if not (cast(table.table, c_void_p).value == address):
            raise ValueError(
                "FAST-PT setter reallocated an identical table; expected the "
                "same row-array address. Check the no-allocation setter path."
            )
        np.testing.assert_array_equal(_table_rows(table, rows), original)
    # The first rebuild finds a Python table and replaces it with the
    # C-FAST-PT table at the same cosmology: the original rows, bit for
    # bit. The second finds nothing changed and must leave the table as
    # it is.
    rebuild()
    np.testing.assert_array_equal(_table_rows(table, rows), original)
    rebuild()
    np.testing.assert_array_equal(_table_rows(table, rows), original)
    if not changed_payload:
        # The expected refusal: the read path now finds the C table where
        # ia_code = 1 requires an installed Python one, and the process
        # stops with "call set_IA_PS again" (or set_bias_PS).
        read()


def run_sequence(
    check,  # requested cache check
    tests_dir,  # project test directory
    interface_loader,  # load the survey library
    thread_variable,  # environment key for team size
):
    """Evaluate the real optical likelihood, then exercise one native transition.

    Runs in the worker interpreter that test_native_cache_transition
    starts; a refusal in the C code ends this process with exit code 1.

    Arguments:
        check = the transition to run: data, geometry_vector,
                geometry_chi2, pca, ia, bias, ia_changed, ia_p13 or
                bias_changed. ia_length and bias_length exercise the
                lower bound of the interpolation grid.
    """
    allowed_checks = {
        "data",
        "geometry_vector",
        "geometry_chi2",
        "pca",
        "ia",
        "bias",
        "ia_changed",
        "ia_p13",
        "bias_changed",
        "ia_length",
        "bias_length",
    }
    if check not in allowed_checks:
        raise ValueError(
            f"cache transition {check!r} is unknown; expected one of "
            f"{sorted(allowed_checks)}. Pass a supported worker check."
        )
    sys.path.insert(0, str(tests_dir))
    import cocoa_test_utils as u

    threads = required_omp_threads({"OMP_NUM_THREADS": os.environ.get(thread_variable)})
    # Cap OpenMP-linked BLAS during import. The survey uses its normal
    # OpenMP team once the library has finished loading.
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np
    ci = interface_loader()
    from threadpoolctl import threadpool_info

    os.environ["OMP_NUM_THREADS"] = str(threads)
    ci.set_omp_threads(n=threads)

    if check in ("ia_length", "bias_length"):
        # A two-node table is the smallest interval a reader may use.
        # Verify that it installs before trying one node in this worker.
        ci.initial_setup()
        for nodes in (2, 1):
            if "ia_length" == check:
                ci.set_IA_PS(
                    PS=np.ones(12 * nodes), kmin=0.1, kmax=1.0,
                    cutoff=1.0, N=nodes,
                )
            else:
                ci.set_bias_PS(
                    PS=np.ones(8 * nodes), kmin=0.1, kmax=1.0,
                    cutoff=1.0, sigma4=0.0, N=nodes,
                )
        raise AssertionError("The native reader accepted a one-node table")

    u.verify_frozen()
    info = u.load_frozen_info("example2", tatt=False)
    with u.make_model(info) as model:
        point = u.build_point(
            model,
            "example2",
            tatt=False,
        )
        result = model.logposterior(point, cached=False)
        if not (np.isfinite(result.logpost)):
            raise ValueError(
                f"frozen log posterior is {result.logpost}; expected a finite "
                "value. Check the frozen configuration and native setup."
            )
        # the OpenMP thread count of the library, read through a second
        # handle to the same loaded copy
        if not (omp_max_threads(CDLL(ci.__file__)) == threads):
            raise ValueError(
                f"native OpenMP team differs from requested {threads}; expected "
                "the interface to retain the requested team. Check the setter."
            )
        # threadpoolctl lists the thread pools of the native libraries
        # loaded in this process; every BLAS pool must run one thread, so
        # BLAS threads do not multiply with the OpenMP threads
        blas_threads = {
            pool["num_threads"]
            for pool in threadpool_info()
            if "blas" == pool["user_api"]
        }
        if not (blas_threads == {1}):
            raise ValueError(
                f"BLAS thread counts are {blas_threads}; expected {{1}}. "
                "Set the BLAS thread environment before loading NumPy."
            )
        name = u.EXAMPLES["example2"]["likelihood"]
        like = model.likelihood[name]
        baseline = np.asarray(ci.compute_data_vector_masked())
        mask = np.asarray(ci.get_mask(), dtype=bool)
        if not (mask.any() and baseline.shape == mask.shape):
            raise ValueError(
                f"native mask shape {mask.shape} and vector shape "
                f"{baseline.shape} disagree or mask is empty; expected equal "
                "nonempty arrays. Check the loaded measurement."
            )
        if check.startswith(("ia", "bias")):
            if "ia_p13" == check:
                _set_boost(ci, 2)
                # Override the survey fraction after the global boost. Use
                # the same 1300 samples for the transform and its output.
                ci.init_fpt_internal_boost(internal_boost=1.0)
                ci.init_fastpt_refinement(refinement=1)
                library = CDLL(ci.__file__)
                rebuild = library.get_FPT_IA
                rebuild.argtypes = []
                rebuild.restype = None
                rebuild()
                table = FastPTTable.in_dll(library, "FPTIA")
                _check_p13_convolutions(library, table)
                return
            # partition splits at the first "_": "ia_changed" gives
            # ("ia", "_", "changed"), "ia" gives ("ia", "", "")
            (
                sector,
                _,
                payload,
            ) = check.partition("_")
            _switch_fastpt(
                ci,
                sector=sector,
                changed_payload="changed" == payload,
            )
            return
        if check.startswith("geometry_"):
            # Finer quadrature acts on the same measured rows and must
            # leave the loaded mask and covariance usable.
            accuracy = {
                "accuracy_boost": like.accuracyboost,
                "integration_accuracy": int(like.integration_accuracy),
                "integration_accuracy_ss": like.integration_accuracy_ss,
                "integration_accuracy_gs": like.integration_accuracy_gs,
                "integration_accuracy_gg": like.integration_accuracy_gg,
            }
            finer_accuracy = accuracy.copy()
            finer_accuracy["integration_accuracy_ss"] *= 2.0
            ci.init_accuracy_boost(**finer_accuracy)
            prediction = np.asarray(ci.compute_data_vector_masked())
            if not (prediction.shape == baseline.shape and np.isfinite(prediction).all()):
                raise ValueError(
                    f"refined prediction has shape {prediction.shape} and "
                    f"finite={np.isfinite(prediction).all()}; expected finite "
                    f"rows of shape {baseline.shape}. Check the quadrature setter."
                )
            if not (np.isfinite(ci.compute_chi2(datavector=prediction))):
                raise ValueError(
                    "refined prediction has nonfinite chi2; expected a finite "
                    "score. Check the loaded covariance and quadrature setting."
                )
            ci.init_accuracy_boost(**accuracy)
            reference = {
                "ntheta_bins": int(like.ntheta),
                "theta_min_arcmin": like.theta_min_arcmin,
                "theta_max_arcmin": like.theta_max_arcmin,
            }
            shifted = reference.copy()
            shifted["theta_min_arcmin"] *= 1.05
            shifted["theta_max_arcmin"] *= 1.05
            ci.init_binning(**shifted)
            ci.init_binning(**reference)
            # Restoring the original edges keeps the measured rows aligned.
            np.testing.assert_array_equal(ci.compute_data_vector_masked(), baseline)
            if not (np.isfinite(ci.compute_chi2(datavector=baseline))):
                raise ValueError(
                    "restored binning has nonfinite chi2; expected a finite "
                    "score. Check the binning restoration."
                )
            # With the shifted edges left in place, the next prediction or
            # chi2 must stop the process: the loaded measurements belong
            # to the original binning.
            ci.init_binning(**shifted)
            if "geometry_vector" == check:
                ci.compute_data_vector_masked()
            else:
                ci.compute_chi2(datavector=baseline)
            return
        if "pca" == check:
            if not (not like.use_baryon_pca):
                raise ValueError(
                    f"baryon PCA enabled={like.use_baryon_pca}; expected false "
                    "before installing test PCs. Check the frozen likelihood."
                )
            # One PC of ones with amplitude Q = 1 adds exactly 1 to every
            # unmasked row, a known change. The next model (below) must
            # start without these PCs: its prediction equals the baseline
            # and a PC call stops with "baryon PCs not set".
            # order="F" (Fortran, column-major) is the memory layout of the
            # Armadillo matrix the C++ setter receives; for one column the
            # two layouts coincide
            eigenvectors = np.ones((len(baseline), 1), order="F")
            ci.set_baryon_pcs(eigenvectors=eigenvectors)
            shifted = np.asarray(ci.compute_data_vector_masked_with_baryon_pcs(Q=[1.0]))
            np.testing.assert_array_equal(shifted[mask], baseline[mask] + 1.0)

    # data: initial_setup releases the loaded measurements, so the mask,
    # the data vector and both covariances are empty afterwards
    if "data" == check:
        ci.initial_setup()
        if not (0 == np.asarray(ci.get_mask()).size):
            raise ValueError("mask remained allocated after initial_setup; expected zero rows.")
        if not (0 == np.asarray(ci.get_dv_masked()).size):
            raise ValueError("data vector remained allocated after initial_setup; expected zero rows.")
        if not (0 == np.asarray(ci.get_cov_masked()).size):
            raise ValueError("covariance remained allocated after initial_setup; expected zero rows.")
        if not (0 == np.asarray(ci.get_inv_cov_masked()).size):
            raise ValueError("inverse covariance remained allocated after initial_setup; expected zero rows.")
    elif "pca" == check:
        with u.make_model(info) as model:
            result = model.logposterior(point, cached=False)
            if not (np.isfinite(result.logpost)):
                raise ValueError(
                    f"restored model log posterior is {result.logpost}; expected "
                    "a finite value. Check the model reset after PCA."
                )
            np.testing.assert_array_equal(ci.compute_data_vector_masked(), baseline)
            ci.compute_data_vector_masked_with_baryon_pcs(Q=[1.0])


def build_cache_transition_test(script_path):
    """Bind the worker script that owns one survey interface."""
    # Run each cache transition in isolation so one native abort cannot hide another.
    @pytest.mark.parametrize(
        ("check", "expected"),
        [
            ("data", ""),
            ("geometry_vector", "the measurement binning changed"),
            ("geometry_chi2", "the measurement binning changed"),
            ("pca", "compute_add_baryons_pcs: baryon PCs not set"),
            ("ia", "call set_IA_PS again"),
            ("bias", "set_bias_PS again"),
            ("ia_changed", ""),
            ("ia_p13", ""),
            ("bias_changed", ""),
            ("ia_length", "set_IA_PS: invalid FAST-PT row length N = 1"),
            ("bias_length", "set_bias_PS: invalid FAST-PT row length N = 1"),
        ],
    )
    def test_native_cache_transition(
        check,  # cache transition selected in the worker process
        expected,  # required diagnostic, or an empty string for normal exit
    ):
        """Check one restored or refused state in an independent interpreter.

        The sequences (_run_sequence, _switch_fastpt): data (normal exit);
        geometry_vector and geometry_chi2 (a 5% bin-edge shift is refused with
        "the measurement binning changed"); pca (refused with "baryon PCs not
        set"); ia and bias (a Python table that a native rebuild replaced is
        refused with "call set_IA_PS again" / "set_bias_PS again");
        ia_changed and bias_changed (normal exit); ia_p13 (direct P13 sums
        agree with both internal native IA rows). The ownership checks live
        in generic_interface.cpp (IP::check_binning) and pt_cfastpt.c
        (FPT_IA_tables, FPT_bias_tables).

        run_worker starts "python test_cache_transitions.py CHECK" through
        the project wrapper, waits at most 120 s, and returns the exit
        code and the captured output. pytest runs the test once per
        (check, expected) pair of the parametrize list.

        Arguments:
            check    = sequence passed to the worker.
            expected = diagnostic after a native refusal, or empty for normal exit.
        """
        # Each child begins with fresh native state before testing one transition.
        from .worker_process import run_worker

        worker = run_worker(
            [
                sys.executable,
                str(script_path),
                check,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        output = worker.stdout + worker.stderr
        if expected:
            assert 1 == worker.returncode and expected in output, output
            print(f"  PASS {check}: expected rejection: {expected}", flush=True)
        else:
            assert 0 == worker.returncode, output
            print(f"  PASS {check}: all reset and restoration assertions passed", flush=True)


    return test_native_cache_transition


# Rebuild native likelihood inputs and scores independently in NumPy.
#
# The survey likelihood reads a row mask, measured vector and covariance from
# files. These checks rebuild the retained covariance and its quadratic form,
# then compare them with the compiled likelihood. Project test wrappers supply
# their own survey setup and compiled interface.

def _read_covariance(
    path,  # the covariance file the dataset names
    ndata,  # the full data-vector length (masked entries included)
):
    """Rebuild the full covariance matrix from a CosmoLike covariance file.

    One entry per line, in the three formats the C reader accepts: 3 columns
    (i, j, value), 4 (i, j, Gaussian, non-Gaussian) or 10 (i, j, theta_i,
    theta_j, four bin indices, Gaussian, non-Gaussian). The value is the sum
    of the parts; both (i, j) and (j, i) are filled.

    Arguments:
      path  = the covariance file the dataset names.
      ndata = the full data-vector length (masked entries included).

    Returns:
      the (ndata, ndata) covariance matrix.

    Raises:
      ValueError when the file has another number of columns.
    """
    # The file layouts place covariance pieces in different columns; combine them before filling symmetry.
    entries = np.loadtxt(path)
    ncolumns = entries.shape[1]
    if 3 == ncolumns:
        values = entries[:, 2]
    elif 4 == ncolumns:
        values = entries[:, 2] + entries[:, 3]
    elif 10 == ncolumns:
        values = entries[:, 8] + entries[:, 9]
    else:
        raise ValueError(
            f"{path} has {ncolumns} columns; the CosmoLike covariance "
            "format has 3, 4 or 10. Regenerate the covariance file.")
    covariance = np.zeros((ndata, ndata))
    i = entries[:, 0].astype(int)
    j = entries[:, 1].astype(int)
    covariance[i, j] = values
    covariance[j, i] = values
    return covariance



def check_logp_buffers(
    project,  # installed likelihood package name
    space,  # real, fourier, or fourier_cross
    tmp_path,  # temporary directory for the synthetic measurements
):
    """Run the scoring check in a fresh native process for this survey.

    The project's other tests can already have imported their interface
    or initialized a measurement. The synthetic measurement belongs
    to its own process, which also honors COCOA_TEST_INTERFACE_DIR.
    """
    from .common import require_cocoa_environment

    require_cocoa_environment()
    env = os.environ.copy()
    core_dir = str(Path(__file__).resolve().parents[1])
    interface_dir = env.get(
        "COCOA_TEST_INTERFACE_DIR",
        str(Path(env["ROOTDIR"]) / "projects" / project / "interface"),
    )
    # Put the selected interface and shared tests first even when pytest
    # already loaded a different build in its own process.
    env["PYTHONPATH"] = os.pathsep.join((
        interface_dir,
        core_dir,
        env.get("PYTHONPATH", ""),
    ))
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from shared_test_units.small_suites import _check_logp_buffers\n"
        "_check_logp_buffers(sys.argv[1], sys.argv[2], Path(sys.argv[3]))\n"
    )
    run_worker(
        args=[sys.executable, "-c", code, project, space, str(tmp_path)],
        env=env,
        check=True,
    )


def _check_logp_buffers(
    project,  # installed likelihood package name
    space,  # real, fourier, or fourier_cross
    tmp_path,  # temporary directory for the synthetic measurements
):
    """Score the same masked vector with every supported array layout.

    Only the native scoring state is needed: one source bin, four
    angular or multipole bins, one lens bin (two for the cross-spectrum
    layout), a diagonal covariance of 4, and a mask. No cosmology,
    emulator, frozen input or theory prediction is required. The
    residual in row i is 2*(i+1), so log L is exactly -1/2 times the
    sum of (i+1)^2 over the retained rows.

    The likelihood must accept strided, read-only and misaligned arrays,
    as well as the native predictor's usual float64 array or list,
    without changing the input or computed likelihood.
    """
    from .common import require_cocoa_environment

    require_cocoa_environment()
    module = import_module(f"cobaya.likelihoods.{project}._cosmolike_prototype_base")
    ci = module.ci
    requested = os.environ.get("COCOA_TEST_INTERFACE_DIR")
    if requested is not None:
        assert Path(ci.__file__).parent.resolve() == Path(requested).resolve(), (
            f"Expected interface in {requested}, got {ci.__file__}"
        )
    print(f"{project}: {ci.__file__}", flush=True)

    ci.initial_setup()
    try:
        ci.init_probes(possible_probes="3x2pt")
        ci.init_source_sample_size(Ntomo=1)
        if "fourier_cross" == space:
            ci.init_lens_sample_size(Ntomo=2)
        else:
            ci.init_lens_sample_size(Ntomo=1)
        ci.init_ntomo_powerspectra()

        # Real space has xi+ and xi-, then gs and gg; Fourier space
        # has one shear spectrum. The cross layout adds one gg cross
        # spectrum to ss, two gs and two gg auto spectra.
        if "real" == space:
            ci.init_binning(
                ntheta_bins=4,
                theta_min_arcmin=2.0,
                theta_max_arcmin=30.0,
            )
            count = 16
            init_data = ci.init_data_real
        elif "fourier" == space:
            # Roman Fourier calls the first argument ncl_bins and
            # Roman KL calls it nells; both accept the same positional value.
            ci.init_binning(4, lmin=20, lmax=400, lmax_shear=4000)
            count = 12
            init_data = ci.init_data_fourier
        else:
            ci.init_binning_fourier_ells(
                ells=np.array([40.0, 80.0, 120.0, 160.0]),
                lmax_shear=4000,
            )
            ci.init_gg_cross_pairs(pairs=np.array([0, 1], dtype=np.int32))
            count = 24
            init_data = ci.init_data_fourier_gg_cross

        index = np.arange(count)
        mask = index % 3 != 0
        data = 2 * index
        variance = np.full(count, 4.0)
        cov_file = str(tmp_path / "cov")
        mask_file = str(tmp_path / "mask")
        data_file = str(tmp_path / "data")
        np.savetxt(cov_file, np.column_stack((index, index, variance)))
        np.savetxt(mask_file, np.column_stack((index, mask)))
        np.savetxt(data_file, np.column_stack((index, data)))
        init_data(
            COV=cov_file,
            MASK=mask_file,
            DATA=data_file,
        )
        np.testing.assert_array_equal(np.asarray(ci.get_mask(), dtype=bool), mask)

        theory = np.array(data + 2 * (index + 1), dtype=np.float64)
        expected = -0.5 * np.sum((index[mask] + 1)**2)
        storage = np.zeros(2 * count)
        storage[::2] = theory
        strided = storage[::2]
        readonly = theory.copy()
        readonly.setflags(write=False)
        readonly_strided = strided.view()
        readonly_strided.setflags(write=False)
        reversed_storage = theory[::-1].copy()
        reversed_view = reversed_storage[::-1]
        # Starting a float64 array one byte into a byte array guarantees
        # misalignment. It still contains the same finite theory values.
        unaligned = np.ndarray(
            shape=(count,),
            dtype=np.float64,
            buffer=np.zeros(8 * count + 1, dtype=np.uint8),
            offset=1,
        )
        unaligned[:] = theory

        score = module._cosmolike_prototype_base.compute_logp
        # compute_logp consumes only the vector and initialized native state,
        # so it can be called without constructing a Cobaya model.
        for label, vector in (
            ("owned", theory.copy()),
            ("contiguous view", theory.view()),
            ("strided", strided),
            ("readonly", readonly),
            ("readonly strided", readonly_strided),
            ("negative stride", reversed_view),
            ("unaligned", unaligned),
            ("list", theory.tolist()),
            ("float32", theory.astype(np.float32)),
        ):
            before = np.array(vector, copy=True)
            result = score(None, datavector=vector)
            assert result == expected, (project, label, result, expected)
            np.testing.assert_array_equal(vector, before, err_msg=label)
        np.testing.assert_array_equal(storage[1::2], np.zeros(count))
    finally:
        ci.initial_setup()


def check_mask_data_and_quadratic_form(
    likelihood, ci, covariance_adjuster=None, check_sampler_inputs=False
):
    """Check that the C++ likelihood inverts the kept covariance, then applies it.

    The mask and data files list (index, value) per line; the last
    column is the value. The test compares the compiled mask and masked
    data with the files, then scores a known theory vector: the data
    plus a residual on the retained rows. With numpy,
    chi2 = residual^T C_kept^-1 residual, where C_kept is the retained
    block of the covariance rebuilt from the file; the compiled
    compute_logp must give -chi2/2.

    Raises:
      ValueError when a helper check of the compiled mask or data fails;
      numpy's array comparison raises when a reconstructed value differs.
    """
    (
        instance,
        _,
        _,
        _,
        _,
    ) = likelihood
    mask = np.loadtxt(instance.mask_file)[:, -1].astype(bool)
    data = np.loadtxt(instance.data_vector_file)[:, -1]
    if len(mask) != len(data):
        raise ValueError(
            f"mask has {len(mask)} rows but data has {len(data)}; counts must "
            "agree. Regenerate the dataset files."
        )
    covariance = _read_covariance(
        path=instance.cov_file,
        ndata=len(mask),
    )
    if covariance_adjuster is not None:
        covariance_adjuster(instance, covariance)
    # rows = the indices of the retained entries; np.ix_ picks the
    # block of those rows and columns
    rows = np.flatnonzero(mask)
    selected = covariance[np.ix_(rows, rows)]

    compiled_mask = np.asarray(ci.get_mask(), dtype=bool)
    compiled_data = np.asarray(ci.get_dv_masked())
    np.testing.assert_array_equal(compiled_mask, mask)
    np.testing.assert_array_equal(compiled_data[rows], data[rows])
    masked_nonzero = np.count_nonzero(compiled_data[~mask])
    if 0 != masked_nonzero:
        raise ValueError(
            f"{masked_nonzero} masked rows of compiled data are nonzero; "
            "expected zeros outside the mask. Check native dataset loading."
        )

    if check_sampler_inputs:
        if not (mask[-1] and compiled_data[-1] != 0.0):
            raise ValueError(
                "last sampler data row is masked or zero; expected a retained "
                "nonzero row. Check the sampler fixture."
            )
        matched = compiled_data.tolist()
        if not (instance.compute_logp(datavector=matched) == 0.0):
            raise ValueError(
                "matching sampler vector has nonzero log likelihood; expected "
                "zero. Check the native quadratic form."
            )
        matched[-1] = 0.0
        if not (instance.compute_logp(datavector=matched) < 0.0):
            raise ValueError(
                "zeroing the last sampler row did not lower log likelihood; "
                "expected a negative value. Check sampler vector conversion."
            )

    # A smooth deterministic residual exercises the off-diagonal
    # entries. Each row's residual is scaled by its own standard
    # deviation, so cosmic shear and galaxy clustering enter with
    # comparable weight. np.linalg.solve finds x with C x = residual
    # in Python, independently of the inverse the compiled likelihood
    # keeps.
    sigma = np.sqrt(np.diag(selected))
    residual = sigma*np.sin(np.arange(len(rows)) + 0.4)
    theory = np.zeros(len(mask))
    theory[rows] = data[rows] + residual
    expected = residual @ np.linalg.solve(selected, residual)
    if check_sampler_inputs:
        storage = np.full(2 * len(theory), np.nan)
        view = storage[::2]
        view[:] = theory
        view.setflags(write=False)
        for vector in (theory, theory.tolist(), view):
            np.testing.assert_allclose(
                -2.0 * instance.compute_logp(datavector=vector), expected,
                rtol=2e-10, atol=1e-9,
            )
        np.testing.assert_array_equal(view, theory)
    else:
        np.testing.assert_allclose(
            -2.0*instance.compute_logp(theory),
            expected,
            rtol=2e-10,
            atol=1e-9,
        )


def check_fiducial_likelihood_matches_its_vector(likelihood, u):
    """Check that the frozen point's data vector reproduces its log-likelihood.

    The data vector that get_datavector returns at the frozen point,
    scored again with compute_logp, must reproduce the log-likelihood
    Cobaya computed for the same point. A failure means the likelihood
    scores a different vector from the one it returns (an out-of-date native
    state, or a mask or calibration step applied on one path only).

    Raises:
      ValueError when a value is not finite; numpy's array comparison
      raises when the two log-likelihoods differ.
    """
    (
        instance,
        model,
        _,
        result,
        inputs,
    ) = likelihood
    # loglikes holds one value per likelihood, in the order of
    # model.likelihood; this picks the selected survey likelihood
    index = list(model.likelihood).index(u.EXAMPLES["example2"]["likelihood"])
    loglike = float(result.loglikes[index])
    if not (np.isfinite(loglike)):
        raise ValueError(f"the frozen point scored log-likelihood {loglike}")
    vector = np.asarray(instance.get_datavector(**inputs))
    if not (np.all(np.isfinite(vector))):
        raise ValueError("the frozen point's data vector has a non-finite entry")
    np.testing.assert_allclose(
        instance.compute_logp(vector),
        loglike,
        rtol=1e-12,
        atol=1e-9,
    )


def check_cb_power_option(u, example):
    """Compare a frozen optical prediction with and without the cold table.

    Arguments:
      u = the project's test utilities, including its frozen model builder.
      example = key of an optical example without halo terms.

    Returns:
      None. The checks compare every row of the masked prediction, its log
      likelihood and the massive-neutrino density at the same point.
    """
    u.require_cocoa_environment()
    u.verify_frozen()
    name = u.EXAMPLES[example]["likelihood"]
    predictions = []

    for omit in (False, True):
        info = u.load_frozen_info(example, tatt=False)
        settings = info["likelihood"][name]
        settings["print_datavector"] = False
        if omit:
            settings["skip_unused_cb_power"] = True

        with u.make_model(info) as model:
            like = model.likelihood[name]
            pairs = like.get_requirements()["Pk_interpolator"]["vars_pairs"]
            assert ("delta_tot", "delta_tot") in pairs
            assert (("delta_nonu", "delta_nonu") in pairs) == (not omit)

            point = u.build_point(model, example, tatt=False)
            result = model.logposterior(point, cached=False)
            assert np.isfinite(result.loglike)

            # Cobaya converts the sampled coordinates into likelihood inputs.
            ordered = model.parameterization.check_sampled(point)
            inputs = model.parameterization.to_input(sampled_params_values=ordered)
            vector = np.asarray(like.get_datavector(**inputs), dtype=np.float64)
            assert vector.size > 0 and np.all(np.isfinite(vector))

            # The optional spectrum is independent of Omega_nu h^2. It
            # must vanish from the transfer without losing this density.
            h = like.provider.get_param("H0") / 100.0
            density, cold = like.get_neutrino_inputs(lnPL=np.empty(0), h=h)
            nodes = len(like.z_interp_2D) * len(like.log10k_interp_2D)
            assert cold.size == (0 if omit else nodes)
            predictions.append((vector.tobytes(), float(result.loglike), density))

    assert predictions[0] == predictions[1]


# Cluster counts, correlations and lensing have one native implementation
# for the surveys that enable them. Check the measurement and the numerical
# kernels separately so a bad mask cannot hide a projection error.


def _cluster_files(
    folder,  # temporary measurement directory
    mask,  # one flag per row
    data,  # values in the original row order
    covariance,  # full symmetric matrix
    columns=3,  # number of fields in each text row
    npy_version=None,  # NumPy archive version for a packed upper triangle
):
    """Write a synthetic measurement in any supported covariance format."""
    n = len(mask)
    mask_file, data_file = folder / "mask.txt", folder / "data.txt"
    np.savetxt(mask_file, np.column_stack((np.arange(n), mask)), fmt="%.17g")
    np.savetxt(data_file, np.column_stack((np.arange(n), data)), fmt="%.17g")
    upper = np.triu_indices(n)
    values = covariance[upper]
    # Packed NumPy files store only the upper triangle. Text files
    # give both indices and either one total or two additive terms.
    if npy_version is not None:
        cov_file = folder / "cov.npy"
        with cov_file.open("wb") as stream:
            np.lib.format.write_array(stream, values, version=(npy_version, 0))
    else:
        cov_file = folder / "cov.txt"
        if 3 == columns:
            rows = np.column_stack((*upper, values))
        elif 4 == columns:
            rows = np.column_stack((*upper, values * 0.25, values * 0.75))
        elif 10 == columns:
            rows = np.zeros((len(values), 10))
            rows[:, 0], rows[:, 1] = upper
            rows[:, 8], rows[:, 9] = values * 0.25, values * 0.75
        else:
            raise ValueError(columns)
        np.savetxt(cov_file, rows, fmt="%.17g")
    return cov_file, mask_file, data_file


def build_cluster_input_tests(
    ci,  # the project's compiled module
    test_file,  # the project test module that runs each child
):
    """Bind the joint measurement and early bounds checks to either compiled interface."""
    from .common import assert_aborts, own_process, require_cocoa_environment

    class TestClusterInput(unittest.TestCase):
        """Check the compiled count and correlation paths on synthetic data."""

        # unittest runs setUp in the parent before a decorated method.
        # Keep all native setup and cleanup inside the isolated child.
        def prepare(self):
            """Build one count and five angular samples, all initially retained."""
            requested = os.environ.get("COCOA_TEST_INTERFACE_DIR")
            if requested is not None and Path(ci.__file__).parent.resolve() != Path(requested).resolve():
                raise RuntimeError(f"Expected the cluster interface in {requested}, got {ci.__file__}")
            require_cocoa_environment()
            tempdir = tempfile.TemporaryDirectory()
            self.addCleanup(tempdir.cleanup)
            self.folder = Path(tempdir.name)
            ci.initial_setup()
            self.addCleanup(ci.initial_setup)
            ci.init_probes_cluster(possible_probes="N_CC")
            ci.init_binning(ntheta_bins=5, theta_min_arcmin=1.0, theta_max_arcmin=10.0)
            ci.init_cluster_richness_bins(
                lambda_min=np.array([20.0]), lambda_max=np.array([30.0]))
            ci.set_cluster_zdist(
                nofz=np.array([[0.1, 1.0], [0.2, 1.0], [0.3, 0.0]]),
                zbin_min=np.array([0.1]), zbin_max=np.array([0.3]))
            self.n = int(np.asarray(ci.compute_data_vector_cluster_sizes()).sum())
            self.assertGreater(self.n, 1)
            # A non-diagonal matrix reveals rounding differences between
            # the two triangles of an independently solved inverse.
            self.mask = np.ones(self.n)
            self.data = np.zeros(self.n)
            basis = np.random.default_rng(1302).normal(size=(self.n, self.n))
            self.covariance = basis.T @ basis + np.eye(self.n)

        def write(self, mask=None, data=None, covariance=None, **format_args):
            """Replace the selected inputs and keep the other valid ones."""
            return _cluster_files(
                self.folder,
                self.mask if mask is None else mask,
                self.data if data is None else data,
                self.covariance if covariance is None else covariance,
                **format_args)

        @own_process(test_file)
        def test_covariance_formats_and_inverse(self):
            """All six layouts give one exactly symmetric inverse."""
            self.prepare()

            for format_args in (
                {"columns": 3}, {"columns": 4}, {"columns": 10},
                {"npy_version": 1}, {"npy_version": 2}, {"npy_version": 3},
            ):
                with self.subTest(format=format_args):
                    cov_file, mask_file, data_file = self.write(**format_args)
                    ci.init_data_cluster(
                        COV=str(cov_file), MASK=str(mask_file),
                        DATA=str(data_file))
                    np.testing.assert_array_equal(
                        np.asarray(ci.get_cov_masked_cluster()), self.covariance)
                    inverse = np.asarray(ci.get_inv_cov_masked_cluster())
                    np.testing.assert_array_equal(inverse, inverse.T)
                    np.testing.assert_allclose(
                        inverse, np.linalg.inv(self.covariance), rtol=1e-12,
                        atol=1e-12)

        @own_process(test_file)
        def test_failed_reload_clears_the_joint_measurement(self):
            """A caught parse error must not leave an old or partial inverse."""
            self.prepare()
            for target in ("data", "covariance"):
                cov, mask, data = self.write()
                paths = dict(COV=str(cov), MASK=str(mask), DATA=str(data))
                ci.init_data_cluster(**paths)
                self.assertEqual(self.n, len(ci.get_mask_cluster()))
                # The optical getters must never expose this joint vector.
                self.assertEqual(0, len(ci.get_mask()))
                self.assertEqual(0, len(ci.get_dv_masked()))

                broken = data if "data" == target else cov
                broken.write_text("bad 0 1\n")
                with self.assertRaises(RuntimeError):
                    ci.init_data_cluster(**paths)
                self.assertEqual(0, len(ci.get_mask_cluster()))
                self.assertEqual(0, len(ci.get_dv_masked_cluster()))
                self.assertEqual(0, np.asarray(ci.get_inv_cov_masked_cluster()).size)

        @own_process(test_file)
        def test_invalid_packed_covariance(self):
            """Check the file structure and data before accepting a triangle."""
            ci.set_omp_threads(n=1)
            self.prepare()
            packed, mask, data = self.write(npy_version=1)
            content = packed.read_bytes()
            bad = self.folder / "bad.npy"

            def load():
                """Load the candidate cluster covariance and data files."""
                ci.init_data_cluster(COV=str(bad), MASK=str(mask), DATA=str(data))

            # Loading the intact file first also identifies a required
            # variance, since Y localization may force other rows to zero.
            bad.write_bytes(content)
            load()
            retained = int(np.flatnonzero(ci.get_mask_cluster())[0])
            upper = np.triu_indices(self.n)
            values = self.covariance[upper]
            diagonal = np.flatnonzero(upper[0] == upper[1])[retained]

            malformed = content.replace(b"'descr':", b"'descr';", 1)
            self.assertNotEqual(malformed, content)
            for label, invalid, message in (
                ("malformed dictionary", malformed, "is not a 1-D"),
                ("truncated data", content[:-1], "incorrect number of covariance bytes"),
                ("trailing byte", content + b"\x00", "incorrect number of covariance bytes"),
            ):
                with self.subTest(case=label):
                    bad.write_bytes(invalid)
                    assert_aborts(load, message)

            # A rank-two table with the correct number of doubles is
            # still invalid. The header must describe one packed vector.
            nonfinite = values.copy()
            nonfinite[1] = np.nan
            negative = values.copy()
            negative[diagonal] = -1.0
            for label, invalid, message in (
                ("rank two", values.reshape(1, -1), "is not a 1-D"),
                ("short triangle", values[:-1], "is not a 1-D"),
                ("nonfinite value", nonfinite, "has non-finite entry"),
                ("negative required variance", negative, "non-positive variance"),
            ):
                with self.subTest(case=label):
                    np.save(bad, invalid)
                    assert_aborts(load, message)

        @own_process(test_file)
        def test_malformed_inputs_are_refused(self):
            """Invalid measurements must be refused even in masked rows."""
            # This process forks to check rejection. read_table must not
            # start an OpenMP team in the child just to parse a bad file.
            ci.set_omp_threads(n=1)
            self.prepare()
            cases = (
                ("fractional mask", "mask", -1, 0.5),
                ("rounded mask", "mask", -1, 1.9),
                ("NaN mask", "mask", -1, np.nan),
                ("infinite mask", "mask", -1, np.inf),
                ("masked NaN data", "data_masked", -1, np.nan),
                ("infinite data", "data", 0, np.inf),
                ("masked NaN diagonal", "cov_diag_masked", -1, np.nan),
                ("masked NaN cross term", "cov_masked", -1, np.nan),
                ("NaN covariance", "cov", 0, np.nan),
            )
            for label, target, index, value in cases:
                with self.subTest(case=label):
                    mask, data, covariance = (
                        self.mask.copy(), self.data.copy(), self.covariance.copy())
                    if target == "mask":
                        message = "invalid mask at row"
                        mask[index] = value
                    elif target in ("data", "data_masked"):
                        message = "non-finite data at row"
                        data[index] = value
                    else:
                        message = "has non-finite entry"
                        if "cov_masked" == target:
                            covariance[0, index] = value
                        else:
                            covariance[index, index] = value
                    if target.endswith("_masked"):
                        mask[index] = 0
                    paths = self.write(mask=mask, data=data, covariance=covariance)
                    assert_aborts(lambda paths=paths: ci.init_data_cluster(
                        COV=str(paths[0]), MASK=str(paths[1]),
                        DATA=str(paths[2])), message)

            cov_file, mask_file, data_file = self.write()
            for label, row in (("fractional covariance index", "0.5 0 1\n"),
                               ("NaN covariance index", "nan 0 1\n"),
                               ("infinite covariance index", "inf 0 1\n")):
                with self.subTest(case=label):
                    with cov_file.open("a") as stream:
                        stream.write(row)
                    assert_aborts(lambda: ci.init_data_cluster(
                        COV=str(cov_file), MASK=str(mask_file),
                        DATA=str(data_file)), "outside [0,")
                    cov_file, mask_file, data_file = self.write()

            # Refuse truncated length fields and impossible allocations
            # before trying to read the covariance entries.
            for label, header_bytes, message in (
                ("truncated NumPy lead", b"\x93NUMPY\x02", "truncated .npy lead bytes"),
                ("truncated v1 length", b"\x93NUMPY\x01\x00\x01", "truncated .npy header length"),
                ("truncated NumPy header length", b"\x93NUMPY\x02\x00\x01\x00",
                 "truncated .npy header length"),
                ("oversized NumPy header",
                 b"\x93NUMPY\x02\x00" + (2**30).to_bytes(4, "little"),
                 "invalid .npy header length"),
            ):
                with self.subTest(case=label):
                    bad = self.folder / "bad.npy"
                    bad.write_bytes(header_bytes)
                    assert_aborts(lambda: ci.init_data_cluster(
                        COV=str(bad), MASK=str(mask_file),
                        DATA=str(data_file)), message)

            ci.init_data_cluster(COV=str(cov_file), MASK=str(mask_file),
                                 DATA=str(data_file))
            # A finite prediction can also overflow when squared.
            for value in (np.nan, np.inf, 1.e200):
                with self.subTest(theory=value):
                    theory = np.zeros(self.n)
                    theory[0] = value
                    assert_aborts(lambda: ci.compute_chi2_cluster(theory.tolist()),
                                  "IP::get_chi2: chi2 =")

        @own_process(test_file)
        def test_cluster_kernels(self):
            """Exercise independent probes before testing invalid inputs."""
            self.prepare()
            _check_cluster_batch_rejections(ci)
            _cluster_kernel_checks(ci=ci, directory=self.folder)

            for redshift in (-1.0, -1.5):
                with self.subTest(redshift=redshift):
                    assert_aborts(lambda redshift=redshift:
                                  ci.prob_richness_bin_given_m(
                                      lnM=np.log(2.e14), z=redshift, nl=0),
                                  "z must exceed -1")
                    assert_aborts(lambda redshift=redshift:
                                  ci.prob_richness_bin_given_m(
                                      lnM=np.array([np.log(2.e14)]),
                                      z=np.array([redshift])), "z must exceed -1")

            for value in (0.0, -1.0, np.nan, np.inf):
                with self.subTest(k=value):
                    assert_aborts(lambda value=value: ci.pcm_1h_richness(
                        k=value, a=0.5, nl=0), "not positive")
                    assert_aborts(lambda value=value: ci.pcm_1h_richness(
                        k=np.array([value]), a=np.array([0.5])),
                        "k needs finite samples" if not np.isfinite(value) else "not positive")
            assert_aborts(lambda: ci.pcm_1h_richness(
                k=1.0, a=np.nan, nl=0), "expected a finite input")
            for method in (ci.ncl_richness, ci.bcl_richness):
                with self.subTest(method=method.__name__):
                    assert_aborts(lambda method=method: method(a=np.nan, nl=0),
                                  "expected a finite input")
            assert_aborts(lambda: ci.phi_cluster(z=np.nan, ni=0),
                          "expected a finite input")
            assert_aborts(lambda: ci.nz_cluster(z=np.nan, ni=0, nl=0),
                          "expected a finite input")
            for value in (0.0, 1.0, np.nan, np.inf):
                with self.subTest(a=value):
                    assert_aborts(lambda value=value: ci.W_cluster(
                        a=value, ni=0, nl=0), "outside (0, 1)")
                    assert_aborts(lambda value=value: ci.W_mag_cluster(
                        a=value, ni=0, nl=0), "outside (0, 1)")
            for value in (-0.5, 0.0, np.nan, np.inf):
                with self.subTest(ell=value):
                    for method, indices in (
                        (ci.C_cc_tomo_limber, {"nl1": 0, "nl2": 0, "ni": 0}),
                        (ci.C_cg_tomo_limber, {"nl": 0, "ni": 0, "ng": 0}),
                        (ci.C_cs_tomo_limber, {"nl": 0, "ni": 0, "ns": 0}),
                    ):
                        assert_aborts(lambda method=method, indices=indices:
                                      method(l=value, **indices), "need finite l > 0")
                        assert_aborts(lambda method=method: method(
                            l=np.array([value])),
                            "multipoles must be positive and finite")

            for sigma in (0.0, -0.1, 1.e-180, 1.e180):
                with self.subTest(sigma_int=sigma):
                    assert_aborts(lambda sigma=sigma:
                                  ci.set_nuisance_cluster_mor(
                                      MOR=[4.26, 0.943, sigma, 0.207]),
                                  "needs a finite positive variance")

            _check_area_reset(ci=ci, directory=self.folder)
            # A representable scatter below the ordinary absolute comparison
            # tolerance must replace zero, even on the first call after reset.
            ci.init_cluster_richness_bins(lambda_min=[20.], lambda_max=[30.])
            ci.set_nuisance_cluster_mor(MOR=[4.26, 0.943, 1.e-50, 0.207])
            probability = ci.prob_richness_bin_given_m(lnM=32., z=0.4, nl=0)
            assert np.isfinite(probability) and 0. <= probability <= 1.

            # With no selection bias, only the setup guard can reject this.
            ci.init_cluster_model(
                mor_model=0,
                kernel_mode=1,
                selection_model=0,
                ytransform=0,
                include_ia=0,
                magnification=0.,
            )
            assert_aborts(ci.get_cluster_selection_factor,
                          "initialize cluster and angular bins and distances")

    return TestClusterInput


def _cluster_kernel_checks(ci, directory):
    """Exercise the cluster-only paths and the Python array boundary.

    The small, synthetic survey supplies only background and power tables.
    Reinstalling them after initial_setup leaves zero galaxy lens bins.
    """
    import json

    from .covariance_suites import survey_and_cli

    survey_and_cli.create_inputs(directory=directory, area_deg2=4000.)
    metadata = json.loads((directory / "configuration.json").read_text())
    with np.load(directory / "camb.npz") as archive:
        inputs = dict(archive)
    for name in ("omegam", "omegab", "H0"):
        inputs[name] = metadata["cosmology"][name]
    inputs["omegan2"] = float(inputs["omegan2"])

    # Read the same two-column selection table as a typical user.
    z = np.linspace(0., 1., 101)
    phi = np.maximum(0., 1. - ((z - 0.4) / 0.2)**2)**2
    path = directory / "kernel.txt"
    np.savetxt(path, np.column_stack((z, phi)))
    table = np.loadtxt(path)
    saved = table.copy()
    view = table[:, 1]
    strides = table.strides
    mor = [4.26, 0.943, 0.15, 0.207]

    def install(probe):
        """Set one cluster bin with no alignment or magnification."""
        ci.init_probes_cluster(possible_probes=probe)
        ci.init_cluster_model(
            mor_model=0,
            kernel_mode=1,
            selection_model=2,
            ytransform=0,
            include_ia=0,
            magnification=0.,
        )
        ci.init_cluster_richness_bins(lambda_min=[20.], lambda_max=[30.])
        ci.set_cluster_zdist(nofz=table, zbin_min=[0.2], zbin_max=[0.6])
        np.testing.assert_array_equal(table, saved)
        np.testing.assert_array_equal(view, saved[:, 1])
        assert table.strides == strides
        ci.init_cluster_pairs(cg_lens_bin=[0 if probe == "6x2pt_N" else -1])
        ci.set_nuisance_cluster_mor(MOR=mor)

    # No angular binning or selection-bias parameters for a count.
    ci.initial_setup()
    ci.init_cosmo_runmode(is_linear=False)
    ci.init_survey_parameters(surveyname="test", area=4000., sigma_e=0.)
    install("N")
    ci.set_cosmology(**inputs)
    size = sum(ci.compute_data_vector_cluster_sizes())
    index = np.arange(size)
    mask = directory / "mask"
    data = directory / "data"
    cov = directory / "cov"
    np.savetxt(mask, np.column_stack((index, np.ones(size))))
    np.savetxt(data, np.column_stack((index, np.zeros(size))))
    np.savetxt(cov, np.column_stack((index, index, np.ones(size))))
    ci.init_data_cluster(COV=str(cov), MASK=str(mask), DATA=str(data))
    vector = np.asarray(ci.compute_data_vector_cluster_masked())
    assert 1 == np.count_nonzero(vector)
    assert np.isfinite(vector[0]) and vector[0] > 0.
    np.testing.assert_equal(vector[0], ci.N_cluster_tomo()[0, 0])

    # Neither the measurement nor a changed radial endpoint may survive
    # a full setup. No explicit cluster reset should be needed.
    ci.init_nonlimber_zmax(zmax=5.)
    assert 5. == ci.get_nonlimber_zmax()
    ci.initial_setup()
    assert 4. == ci.get_nonlimber_zmax()
    assert 0 == len(ci.get_mask_cluster())

    # Clustering with no lens sample still needs the cluster density
    # and its redshift-space distortion, but has no galaxy radial rows.
    ci.init_binning(ntheta_bins=5, theta_min_arcmin=2.5, theta_max_arcmin=250.)
    ci.init_cosmo_runmode(is_linear=False)
    ci.init_lmax_nonlimber(lmax=150)
    ci.init_survey_parameters(surveyname="test", area=4000., sigma_e=0.)
    install("cc")
    ci.set_cosmology(**inputs)
    cc = ci.w_cc_tomo(limber=0)
    assert np.isfinite(cc).all() and np.any(cc)

    # Grow both FFTLog axes and return to the first grid in the same
    # process. A radial table left from the larger grid would change the
    # repeated prediction.
    for cap, boost in ((200, 2.), (150, 1.)):
        ci.init_lmax_nonlimber(lmax=cap)
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=boost)
        repeated = ci.w_cc_tomo(limber=0)
        assert np.isfinite(repeated).all()
    np.testing.assert_array_equal(repeated, cc)

    # A vanishing abundance gives no angular signal. Keep a positive
    # selection in the input file but let its product with the density
    # floor underflow, so this really tests a zero normalized kernel.
    tiny = table.copy()
    tiny[:, 1] *= 1.e-315
    ci.set_nuisance_cluster_mor(MOR=[100., 0., 0.15, 0.])
    ci.set_cluster_zdist(nofz=tiny, zbin_min=[0.2], zbin_max=[0.6])
    assert 0. == ci.g_cluster(a=1., ni=0, nl=0)
    np.testing.assert_array_equal(ci.w_cc_tomo(limber=0), np.zeros_like(cc))

    # If only the first richness bin is empty, the second bin supplies the
    # growth pivot. Its auto-correlation must agree with that bin on its own.
    ci.set_nuisance_cluster_mor(MOR=mor)
    single = ci.w_cc_tomo(limber=0).copy()
    assert np.isfinite(single).all() and np.any(single)
    ci.init_cluster_richness_bins(lambda_min=[1.e-4, 20.], lambda_max=[1.e-3, 30.])
    ci.init_cluster_pairs(cg_lens_bin=[-1])
    assert 0. == ci.g_cluster(a=1., ni=0, nl=0)
    assert 0. < ci.g_cluster(a=1., ni=0, nl=1)
    mixed = ci.w_cc_tomo(limber=0)
    np.testing.assert_array_equal(mixed[:, 1, 1, :], single[:, 0, 0, :])
    assert not np.any(mixed[:, 0, :, :])
    assert not np.any(mixed[:, :, 0, :])

    # A linear ramp ending at zero must return exactly the stored endpoint.
    edge = np.linspace(0.12, 0.53, 9)
    values = np.ones_like(edge)
    values[-1] = 0.
    ci.set_cluster_zdist(
        nofz=np.column_stack((edge, values)),
        zbin_min=[0.2],
        zbin_max=[0.5],
        zmid_convention=1,
    )
    assert 0. == ci.phi_cluster(z=edge[-1], ni=0)

    # The same radial inputs also support cluster lensing and the
    # cross-correlation with a galaxy sample.
    survey_and_cli.initialize(ci=ci, directory=directory, lens_stretch=(1., 1.))
    ci.init_binning(ntheta_bins=5, theta_min_arcmin=2.5, theta_max_arcmin=250.)
    ci.init_survey_parameters(surveyname="test", area=4000., sigma_e=0.)
    ci.init_lmax_nonlimber(lmax=150)
    install("6x2pt_N")
    _check_cluster_arrays(ci=ci, directory=directory, table=table, mor=mor)
    _check_alternating_cluster_probes(ci=ci, mor=mor)


def _check_alternating_cluster_probes(
    ci,   # compiled cluster interface
    mor,  # fiducial mass-richness parameters
):
    """The smaller cc and larger cg transforms reuse the same radial rows."""
    # Vary the mass relation to force new transforms rather than reading
    # cached correlations. A call to cg must not leave its lens rows
    # behind in cc.
    cc = ci.w_cc_tomo(limber=0).copy()
    cg = ci.w_cg_tomo(limber=0).copy()
    changed = list(mor)
    changed[0] += 0.03
    ci.set_nuisance_cluster_mor(MOR=changed)
    changed_cc = ci.w_cc_tomo(limber=0)
    changed_cg = ci.w_cg_tomo(limber=0)
    for values in (cc, cg, changed_cc, changed_cg):
        assert np.isfinite(values).all()
    assert not np.array_equal(cc, changed_cc)
    assert not np.array_equal(cg, changed_cg)
    ci.set_nuisance_cluster_mor(MOR=mor)
    np.testing.assert_array_equal(ci.w_cc_tomo(limber=0), cc)
    np.testing.assert_array_equal(ci.w_cg_tomo(limber=0), cg)


def _check_cluster_arrays(
    ci,         # compiled cluster interface
    directory,  # private files of this survey
    table,      # redshift and selection probability
    mor,        # mass-richness parameters
):
    """Check inputs and angular spectra after installing both catalogs."""
    z = table[:, 0].copy()
    # A sliced selection table must work without making the caller's
    # array writable. The same rule applies to the area and nuisances.
    def readonly(values):
        """Return a strided view whose underlying values are unchanged."""
        view = np.repeat(values, 2, axis=0)[::2]
        view.flags.writeable = False
        return view

    ci.init_cluster_richness_bins(lambda_min=readonly([20.]), lambda_max=readonly([30.]))
    ci.set_cluster_zdist(
        nofz=readonly(table), zbin_min=readonly([0.2]), zbin_max=readonly([0.6]),
    )
    area = np.array([[0., 4000.], [0.5, 3950.], [1., 3000.]])
    before = area.copy()
    layout = area.strides
    ci.set_cluster_area(area=area)
    np.testing.assert_array_equal(area, before)
    assert area.strides == layout
    ci.set_cluster_area(area=readonly(area))
    ci.set_nuisance_cluster_mor(MOR=readonly(mor))
    ci.set_nuisance_cluster_selection(SEL=readonly([1., 0., 1., 0.]))
    ell = np.array([100., 200.])
    a = 1. / (1. + z[30:50:10])
    columns = (
        (ci.prob_richness_bin_given_m, [np.log([2.e14, 5.e14]), z[30:50:10]]),
        (ci.ncl_richness, [a]),
        (ci.bcl_richness, [a]),
        (ci.pcm_1h_richness, [np.array([300., 1000.]), a]),
        (ci.phi_cluster, [z[30:50:10]]),
        (ci.nz_cluster, [z[30:50:10]]),
        (ci.g_cluster, [a]),
        (ci.W_cluster, [a]),
        (ci.W_mag_cluster, [a]),
        (ci.C_cs_tomo_limber, [ell]),
        (ci.C_cc_tomo_limber, [ell]),
        (ci.C_cg_tomo_limber, [ell]),
    )
    for function, args in columns:
        reference = function(*args)
        views = [readonly(values) for values in args]
        np.testing.assert_array_equal(function(*views), reference)

    masses = np.log(np.linspace(2.e14, 5.e14, 17)).tolist()
    expected = ci.prob_richness_bin_given_m(
        lnM=np.asarray(masses), z=np.array([0.3]))
    np.testing.assert_array_equal(
        ci.prob_richness_bin_given_m(lnM=masses, z=[0.3]), expected)
    integer_ells = np.array([100, 200], dtype=np.int64)
    np.testing.assert_array_equal(
        ci.C_cc_tomo_limber(l=integer_ells),
        ci.C_cc_tomo_limber(l=integer_ells.astype(float)))
    float32_z = np.array([0.25, 0.5], dtype=np.float32)
    np.testing.assert_array_equal(
        ci.phi_cluster(z=float32_z),
        ci.phi_cluster(z=float32_z.astype(float)))
    np.testing.assert_array_equal(
        ci.phi_cluster(z=np.array([[0.3], [0.4]])),
        ci.phi_cluster(z=np.array([0.3, 0.4])))

    with pytest.raises(ValueError, match="vector or a single column"):
        ci.phi_cluster(z=np.ones((2, 2)))
    with pytest.raises(ValueError, match="cluster table"):
        ci.set_cluster_area(area=np.ones((2, 2, 2)))

    _check_cluster_c_guards(ci)

    variable = ci.N_cluster_tomo().copy()
    ci.set_cluster_area(area=np.empty((0, 2)))
    constant = ci.N_cluster_tomo()
    assert np.all(constant > variable)
    ci.set_cluster_area(area=area)
    np.testing.assert_array_equal(ci.N_cluster_tomo(), variable)

    for function in (
        ci.C_cs_tomo_limber,
        ci.C_cc_tomo_limber,
        ci.C_cg_tomo_limber,
    ):
        assert function(100, 0, 0, 0) == function(100., 0, 0, 0)
    _check_disabled_alignment(ci=ci, directory=directory)


def _check_cluster_c_guards(ci):
    """Call exported C readers with valid and malformed arguments."""
    from .common import assert_aborts

    library = CDLL(ci.__file__)
    probability = library.prob_richness_bin_given_m
    probability.argtypes = [c_double, c_double, c_int]
    probability.restype = c_double
    assert 0. <= probability(np.log(2.e14), 0.3, 0) <= 1.
    assert_aborts(lambda: probability(np.log(2.e14), -1.0, 0),
                  "invalid MOR inputs")
    assert_aborts(lambda: probability(np.nan, 0.3, 0), "invalid MOR inputs")
    for name in ("ncl_richness", "bcl_richness", "phi_cluster", "nz_cluster"):
        function = getattr(library, name)
        bins = (0, 0) if "nz_cluster" == name else (0,)
        function.argtypes = [c_double] + [c_int]*len(bins)
        function.restype = c_double
        assert np.isfinite(function(0.75, *bins))
        message = ("invalid redshift z" if name in ("phi_cluster", "nz_cluster")
                   else "invalid scale factor a")
        assert_aborts(lambda function=function, bins=bins: function(np.nan, *bins),
                      message)

    for probe in ("cs", "cc", "cg"):
        scalar = getattr(library, f"C_{probe}_tomo_limber")
        scalar.argtypes = [c_double, c_int, c_int, c_int]
        scalar.restype = c_double
        assert np.isfinite(scalar(100., 0, 0, 0))
        assert_aborts(lambda scalar=scalar: scalar(np.nan, 0, 0, 0),
                      "invalid cluster multipole l")
        assert_aborts(lambda scalar=scalar: scalar(0., 0, 0, 0),
                      "invalid cluster multipole l")
        if "cg" == probe:
            # Lens bin one is not paired. Invalid multipoles must still fail.
            assert 0. == scalar(100., 0, 0, 1)
            assert_aborts(lambda: scalar(np.nan, 0, 0, 1),
                          "invalid cluster multipole l")



def _check_cluster_batch_rejections(ci):
    """Reject malformed public batches before setup, allocation or OpenMP."""
    from .common import assert_aborts

    # There is no valid projection yet. Check the actual diagnostic so
    # failing later on missing survey inputs cannot make this test pass.
    ci.initial_setup()
    library = CDLL(ci.__file__)
    multipole = (c_double * 1)(100.)
    output = cast(multipole, c_void_p)
    for probe in ("cs", "cc", "cg"):
        batch = getattr(library, f"C_{probe}_tomo_limber_nointerp_ells")
        batch.argtypes = [POINTER(c_double), c_int, c_void_p]
        batch.restype = None
        cases = (
            (multipole, -1, output),
            (multipole, 0, output),
            (multipole, 1, None),
            (None, 1, output),
        )
        for arguments in cases:
            assert_aborts(lambda batch=batch, arguments=arguments: batch(*arguments),
                          "invalid cluster multipole batch")


def _check_disabled_alignment(
    ci,         # compiled cluster interface
    directory,  # private folder for the native probe
):
    """Check inactive alignment and expose the native area cache key."""
    import ctypes
    import shlex

    # The Python setter accepts only supported IA models. Use the native
    # structure definition to insert a sentinel and restore it after the call.
    source = directory / "ia_mode.c"
    library = directory / "ia_mode.so"
    source.write_text(
        '#include <stdint.h>\n'
        '#include "cosmolike/structs.h"\n'
        '#include "cosmolike/cluster_data_vector/structs_cluster.h"\n'
        'int change_ia(nuisanceparams *state, int mode) {\n'
        '  int previous = state->IA;\n'
        '  state->IA = mode;\n'
        '  return previous;\n'
        '}\n'
        'uint64_t read_random_area(clusterparams *state) {\n'
        '  return state->random_area;\n'
        '}\n'
    )
    compiler = shlex.split(os.environ.get("C_COMPILER", "cc"))
    mode = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    code = Path(__file__).resolve().parents[2]
    include_args = [
        "-I", str(code / "cosmolike_core"),
        "-I", str(code.parents[1] / ".local/include"),
    ]
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        include_args.extend(["-I", str(Path(conda_prefix) / "include")])
    run_worker(
        args=compiler + [mode, "-fPIC"] + include_args + [
            str(source), "-o", str(library)],
        check=True,
    )
    probe = ctypes.CDLL(str(library))
    probe.change_ia.argtypes = [ctypes.c_void_p, ctypes.c_int]
    probe.change_ia.restype = ctypes.c_int
    state = ctypes.c_byte.in_dll(ctypes.CDLL(ci.__file__), "nuisance")
    address = ctypes.addressof(state)
    baseline = ci.C_cs_tomo_limber(np.array([100.]))
    previous = probe.change_ia(address, -7)
    try:
        actual = ci.C_cs_tomo_limber(np.array([100.]))
    finally:
        probe.change_ia(address, previous)
    np.testing.assert_array_equal(actual, baseline)


def _check_area_reset(
    ci,         # compiled cluster interface
    directory,  # folder containing the existing C probe
):
    """Read the native area nonce before and after initial_setup."""
    import ctypes

    probe = ctypes.CDLL(str(directory / "ia_mode.so"))
    probe.read_random_area.argtypes = [ctypes.c_void_p]
    probe.read_random_area.restype = ctypes.c_uint64
    cluster_state = ctypes.c_byte.in_dll(ctypes.CDLL(ci.__file__), "cluster")
    cluster_address = ctypes.addressof(cluster_state)
    area_key = probe.read_random_area(cluster_address)
    ci.initial_setup()
    reset_key = probe.read_random_area(cluster_address)
    assert 0 != area_key and 0 != reset_key and reset_key != area_key


# Check each real-space projection's quadrature control and native setter.
#
# Each probe multiplier should change only its own data-vector block. For
# galaxy-shear and galaxy-galaxy spectra, the check also reads the full and
# linear Limber inputs to FKEM, the low-multipole split calculation.
# ``probe_quadrature_round_trip`` tests a finite multiplier and its reset;
# ``invalid_probe_quadrature_factor`` checks native refusal in a child process.

# The combined setter accepts factors for every probe the project links.
KNOWN_PROBES = ("ss", "gs", "gg", "gk", "ks", "kk", "cg", "cc", "cs", "n")
FACTORS = {f"integration_accuracy_{probe}": 1.0 for probe in KNOWN_PROBES}
EXAMPLE = "example2"
INTEGRATION_LEVEL = 0


def _fkem_limber_terms(
    ci,  # the compiled survey interface
    probe,  # spectrum being projected, gs or gg
    n_spectra,  # number of bin pairs (gs) or bins (gg) of that probe
):
    """Read the full and linear Limber terms sent to the FKEM split.

    Calls C_<probe>_tomo_limber_nl_lin_nointerp_ells (cosmo2D.c) through
    ctypes at three multipoles, at the cosmology the last evaluation left in
    the library, then with each output alone (a null pointer for the other),
    which must give the same values.

    Arguments:
      ci        = the compiled project interface (its __file__ is the .so).
      probe     = gs or gg, naming the C function.
      n_spectra = number of bin pairs (gs) or bins (gg) of that probe.

    Returns:
      (full, linear), two arrays of shape (n_spectra, 3).

    Raises:
      ValueError when a term is not finite; numpy's array comparison
      raises when the one-output calls disagree with the two-output call.
    """
    from ctypes import CDLL, POINTER, c_double, c_int

    if probe not in ("gs", "gg"):
        raise ValueError(
            f"FKEM probe {probe!r} is unsupported; expected 'gs' or 'gg'. "
            "Pass a supported non-Limber probe."
        )
    if n_spectra <= 0:
        raise ValueError(
            f"FKEM probe {probe!r} has {n_spectra} spectra; a positive "
            "count is required. Check the probe block size."
        )
    pair = getattr(
        CDLL(ci.__file__),
        f"C_{probe}_tomo_limber_nl_lin_nointerp_ells",
    )
    # row = a C double* (one spectrum); rows = a double** (one pointer
    # per spectrum). argtypes tells ctypes how to pass each argument.
    row = POINTER(c_double)
    rows = POINTER(row)
    pair.argtypes = [
        row,
        c_int,
        c_int,
        rows,
        rows,
    ]
    pair.restype = None
    # Three multipoles below the configured non-Limber cap exercise FKEM.
    ell = np.array([
        28.,
        55.,
        105.,
    ])
    full = np.empty((n_spectra, len(ell)))
    linear = np.empty_like(full)
    # (row * n_spectra) is a C array type of n_spectra pointers. The
    # explicit loops collect one pointer per row of each numpy array, so
    # the C code writes straight into full and linear.
    full_pointers = []
    linear_pointers = []
    for index in range(n_spectra):
        full_pointers.append(full[index].ctypes.data_as(row))
        linear_pointers.append(linear[index].ctypes.data_as(row))
    # the * spreads the list into separate arguments of the array type
    full_rows = (row * n_spectra)(*full_pointers)
    linear_rows = (row * n_spectra)(*linear_pointers)
    # The C signature: (multipoles, number of multipoles, number of
    # spectra, full output rows, linear output rows).
    ell_pointer = ell.ctypes.data_as(row)
    pair(
        ell_pointer,
        len(ell),
        n_spectra,
        full_rows,
        linear_rows,
    )
    both = (
        full.copy(),
        linear.copy(),
    )
    pair(
        ell_pointer,
        len(ell),
        n_spectra,
        full_rows,
        None,
    )
    pair(
        ell_pointer,
        len(ell),
        n_spectra,
        None,
        linear_rows,
    )
    np.testing.assert_array_equal(full, both[0])
    np.testing.assert_array_equal(linear, both[1])
    if not (np.isfinite(full).all() and np.isfinite(linear).all()):
        raise ValueError(
            f"C_{probe}: full or linear Limber input has a nonfinite term; "
            "both inputs must be finite. Check the native projection."
        )
    return both


def probe_quadrature_round_trip(u, ci, probes, forwarded, fkem_probes, fkem_gs=None):
    """Check that each multiplier owns only its projection and its cache.

    Steps:
      1. Build the frozen multi-probe model with one forwarded multiplier at 2
         and the other multipliers at 1 in the likelihood
         configuration, evaluate the frozen point, and keep the
         vector (the yaml path).
      2. Reset every multiplier to 1 through the setter (the baseline),
         and check that passing the ten defaults explicitly gives the
         same vector.
      3. For each probe with retained rows: raise its multiplier to 2,
         check that only its block moves (and both FKEM Limber inputs
         for each active FKEM probe), compare the forwarded probe with step 1,
         and reset.

    Raises:
      ValueError when a multiplier leaves its block unchanged or
      changes another block, when the yaml and setter paths disagree,
      or when resetting the multipliers does not restore the baseline.
    """
    if forwarded not in probes:
        raise ValueError(
            f"forwarded probe {forwarded!r} is absent from {probes!r}; "
            "it must belong to the project probes. Check the project wrapper."
        )
    for probe in probes:
        if probe in KNOWN_PROBES:
            continue
        raise ValueError(
            f"project probe {probe!r} is unsupported; expected one of "
            f"{KNOWN_PROBES!r}. Check the project wrapper."
        )
    for probe in fkem_probes:
        if probe in ("gs", "gg"):
            continue
        raise ValueError(
            f"FKEM probe {probe!r} is unsupported; expected gs or gg. "
            "Check the project wrapper."
        )
    u.require_cocoa_environment()
    u.verify_frozen()
    name = u.EXAMPLES[EXAMPLE]["likelihood"]
    # The likelihood overrides of step 1: the test level, every
    # multiplier of this project at 1, the forwarded one at 2.
    like_overrides = {"integration_accuracy": INTEGRATION_LEVEL}
    for probe in probes:
        like_overrides[f"integration_accuracy_{probe}"] = 1.0
    like_overrides[f"integration_accuracy_{forwarded}"] = 2.0
    if fkem_gs is not None:
        fkem_probes = ("gg",)
        if fkem_gs:
            like_overrides["adopt_limber_gs"] = 0
            fkem_probes = ("gs", "gg")
    # overrides = (likelihood overrides, camb extra_args overrides)
    info = u.load_frozen_info(
        EXAMPLE,
        tatt=False,
        overrides=(
            like_overrides,
            {},
        ),
    )

    with u.make_model(info) as model:
        like = model.likelihood[name]
        if fkem_gs is not None:
            if not fkem_gs:
                if 1 != int(like.adopt_limber_gs):
                    raise ValueError(
                        f"adopt_limber_gs={like.adopt_limber_gs}; expected 1 "
                        "for frozen gs. Check the frozen likelihood."
                    )
            if 0 != int(like.nonlimber_lowrank_gg):
                raise ValueError(
                    f"nonlimber_lowrank_gg={like.nonlimber_lowrank_gg}; "
                    "expected 0 for FKEM. Check the frozen likelihood."
                )
        for probe in fkem_probes:
            if probe not in ("gs", "gg"):
                raise ValueError(
                    f"FKEM probe {probe!r} is unsupported; expected gs or gg. "
                    "Check the project wrapper."
                )
            adopt = int(getattr(like, f"adopt_limber_{probe}"))
            if 0 != adopt:
                raise ValueError(
                    f"adopt_limber_{probe}={adopt} in frozen {EXAMPLE}; "
                    "expected 0 to test FKEM inputs. Check the frozen likelihood."
                )
        point = u.build_point(
            model,
            EXAMPLE,
            tatt=False,
        )
        result = model.logposterior(point, cached=False)
        # loglikes holds one value per likelihood, in the order of
        # model.likelihood; this picks the survey likelihood
        index = list(model.likelihood).index(name)
        loglike = float(result.loglikes[index])
        if not np.isfinite(loglike):
            raise ValueError(
                f"{EXAMPLE}: frozen log likelihood is {loglike}; expected "
                "finite. Check the benchmark point."
            )
        if INTEGRATION_LEVEL != int(like.integration_accuracy):
            raise ValueError(
                f"{EXAMPLE}: integration_accuracy={like.integration_accuracy}; "
                f"expected {INTEGRATION_LEVEL}. Check the likelihood override."
            )

        sizes = np.asarray(ci.compute_data_vector_3x2pt_real_sizes())
        mask = np.asarray(ci.get_mask(), dtype=bool)
        if len(probes) != len(sizes):
            raise ValueError(
                f"native vector has {len(sizes)} probe blocks; expected "
                f"{len(probes)}. Check the project probe list."
            )
        if int(np.sum(sizes)) != len(mask):
            raise ValueError(
                f"probe blocks hold {int(np.sum(sizes))} rows but the mask "
                f"has {len(mask)}; sizes must agree. Check native setup."
            )
        # np.array(..., copy=True): the next native call must not be able
        # to change the kept vector
        measured = np.array(ci.compute_data_vector_masked(), copy=True)
        # the vector of step 1 is the one the likelihood scored
        np.testing.assert_allclose(
            ci.compute_chi2(datavector=measured),
            -2.0*loglike,
            rtol=1e-12,
            atol=1e-9,
        )

        # Step 2. Calling the setter without multipliers resets every
        # multiplier to its default of 1; passing the defaults explicitly
        # must give the same vector bit for bit. **nominal and **FACTORS
        # spread the two dictionaries into keyword arguments of one call.
        nominal = {
            "accuracy_boost": like.accuracyboost,
            "integration_accuracy": INTEGRATION_LEVEL,
        }
        factors = dict(FACTORS)
        if not hasattr(ci, "init_accuracy_boost_cluster"):
            for name in ("cg", "cc", "cs", "n"):
                factors.pop(f"integration_accuracy_{name}")
        if not hasattr(ci, "init_accuracy_boost_cmb"):
            for name in ("gk", "ks", "kk"):
                factors.pop(f"integration_accuracy_{name}")
        ci.init_accuracy_boost(**nominal)
        baseline = np.array(ci.compute_data_vector_masked(), copy=True)
        ci.init_accuracy_boost(**nominal, **factors)
        np.testing.assert_array_equal(ci.compute_data_vector_masked(), baseline)

        # Step 3. np.r_[0, cumsum] lists the first row of every probe
        # block plus the vector length, so block k is
        # [boundaries[k], boundaries[k + 1]).
        boundaries = np.r_[0, np.cumsum(sizes)]
        for k in range(len(probes)):
            probe = probes[k]
            start = int(boundaries[k])
            end = int(boundaries[k + 1])
            if not mask[start:end].any():
                # a probe with no retained rows has nothing to check
                continue
            # active = a copy of FACTORS with this probe's multiplier at 2
            active = dict(factors)
            active[f"integration_accuracy_{probe}"] = 2.0
            fkem = probe in fkem_probes
            # The CMB auto-spectrum has one row per bandpower. Only
            # the correlation functions use the survey's angular bins.
            block_rows = end - start
            if "kk" == probe:
                from getdist import IniFile

                dataset = IniFile(os.path.join(like.path, like.data_file))
                bins = dataset.int("nbp_kk")
                if block_rows != bins:
                    raise ValueError(f"kk has {block_rows} rows for {bins} bandpowers")
            else:
                bins = int(like.ntheta)
            if bins <= 0 or block_rows % bins != 0:
                raise ValueError(
                    f"{probe} block has {block_rows} rows and {bins} bins. "
                    "The bin count must be positive and divide the block."
                )
            n_spectra = block_rows // bins
            if fkem:
                terms_before = _fkem_limber_terms(
                    ci,
                    probe=probe,
                    n_spectra=n_spectra,
                )
            ci.init_accuracy_boost(**nominal, **active)
            changed = np.array(ci.compute_data_vector_masked(), copy=True)
            if not np.isfinite(changed).all():
                raise ValueError(
                    f"{probe} multiplier 2 produced a nonfinite prediction; "
                    "all rows must be finite. Check the projection integral."
                )
            np.testing.assert_array_equal(changed[:start], baseline[:start])
            np.testing.assert_array_equal(changed[end:], baseline[end:])
            if np.array_equal(changed[start:end], baseline[start:end]):
                raise ValueError(
                    f"raising integration_accuracy_{probe} to 2 left its own "
                    "block unchanged; the multiplier must reach its integral. "
                    "Check the native setter."
                )
            if forwarded == probe:
                # the setter path must reproduce the yaml path of step 1
                np.testing.assert_array_equal(changed, measured)
            if fkem:
                terms_after = _fkem_limber_terms(
                    ci,
                    probe=probe,
                    n_spectra=n_spectra,
                )
                for label, before, after in (
                    ("full", terms_before[0], terms_after[0]),
                    ("linear", terms_before[1], terms_after[1]),
                ):
                    if np.array_equal(before, after):
                        raise ValueError(
                            f"raising integration_accuracy_{probe} to 2 left "
                            f"the {label} FKEM input unchanged; it must update. "
                            "Check the FKEM cache."
                        )
            ci.init_accuracy_boost(**nominal, **factors)
            np.testing.assert_array_equal(
                ci.compute_data_vector_masked(),
                baseline,
            )

            # No global setter between A, B and A. A missing cache refresh
            # in the module itself would leave predictions built for the
            # earlier setting.
            if probe in ("gk", "ks", "kk"):
                ci.init_accuracy_boost_cmb(**{f"integration_accuracy_{probe}": 2.0})
                np.testing.assert_array_equal(ci.compute_data_vector_masked(), changed)
                ci.init_accuracy_boost_cmb()
                np.testing.assert_array_equal(ci.compute_data_vector_masked(), baseline)


def invalid_probe_quadrature_factor(
    interface_dir,
    interface_module,
    keyword,  # the multiplier key passed to init_accuracy_boost
    value,  # the invalid value, as text for the child command line
):
    """Check that the native setter refuses an invalid multiplier.

    A multiplier must be finite and positive. The C code
    (init_accuracy_boost in cosmolike_core, generic_interface.cpp)
    prints an error and exits the process for 0, -1, nan and inf, so
    each call runs in a child Python process; the test checks its
    nonzero exit status and that the message names the key and the
    condition.

    Arguments:
      keyword = the multiplier key passed to init_accuracy_boost.
      value   = the invalid value, as text for the child command line.

    Raises:
      ValueError when the child accepts the value or its message
      does not name the key and the condition.
    """
    # The child program; the variable parts arrive through sys.argv:
    # argv[1] = the interface folder, argv[2] = the key, argv[3] = the
    # value. **{name: value} passes the keyword argument whose name is
    # the text in argv[2].
    code = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[2] "
        "/ 'external_modules/code/cosmolike_core'))\n"
        "from shared_test_units.worker_process import RANK_CPUS\n"
        "import importlib\n"
        "ci = importlib.import_module(sys.argv[4])\n"
        "ci.initial_setup()\n"
        "ci.init_accuracy_boost(**{sys.argv[2]: float(sys.argv[3])})\n"
    )
    # dict(os.environ, KEY=...) is a copy of the environment with one
    # entry replaced; the child needs no threads
    environment = dict(os.environ, OMP_NUM_THREADS="1")
    result = run_worker(
        [
            sys.executable,
            "-c",
            code,
            str(interface_dir),
            keyword,
            value,
            interface_module,
        ],
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    diagnostic = result.stdout + result.stderr
    if 0 == result.returncode:
        raise ValueError(
            f"{keyword}={value} was accepted; a multiplier must be finite "
            f"and positive. Check the native setter:\n{diagnostic}"
        )
    if keyword not in diagnostic:
        raise ValueError(
            f"rejection of {keyword}={value} did not name the key; it must "
            f"identify the invalid setting. Check native diagnostics:\n{diagnostic}"
        )
    if "must be finite and positive" not in diagnostic:
        raise ValueError(
            f"rejection of {keyword}={value} omitted the required condition; "
            f"check native diagnostics:\n{diagnostic}"
        )


# Shared scalar and array scale-cut diagnostic checks.

# the probed grid: three wavenumbers (cutoffs, for the response
# functions) and four multipoles, two of them on the low-l branch
# (l <= 20); RTOL = the agreement required between the scalar and
# array overloads, which run the same batch engines (rounding only)
KK = np.array([
    0.05,
    0.2,
    1.0,
])       # wavenumbers in (Mpc/h)^-1
ELL = np.array([
    3.0,
    10.0,
    100.0,
    1000.0,
])  # two multipoles on the low-l branch (l <= 20), which must stay finite
RTOL = 1e-10


def test_dlnC_ss_dlnk(shear_state):
    """dlnC_ss/dlnk is finite, and its scalar and array overloads agree.

    Arguments:
      shear_state = the compiled interface at the fiducial (test setup).
    """
    ci = shear_state
    # array overload: EE, BB of shape (n_k, n_ell, n_source, n_source);
    # [1, 2, 0, 1] = k = 0.2, l = 100, source bins (0, 1), the entry the
    # scalar call below computes
    (EE, BB) = ci.dlnC_ss_dlnk_tomo_limber(k=KK, l=ELL)
    EE, BB = np.asarray(EE), np.asarray(BB)
    assert np.isfinite(EE).all() and np.isfinite(BB).all()
    (ee, bb) = ci.dlnC_ss_dlnk_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[2]),
        ni=0,
        nj=1,
    )
    assert np.isclose(
        ee,
        EE[1, 2, 0, 1],
        rtol=RTOL,
    )
    assert np.isclose(
        bb,
        BB[1, 2, 0, 1],
        rtol=RTOL,
    )
    # Repeated calls must leave both returned arrays intact after the
    # native batch buffer is released by its caller.
    (EE_again, BB_again) = ci.dlnC_ss_dlnk_tomo_limber(k=KK, l=ELL)
    (ee_again, bb_again) = ci.dlnC_ss_dlnk_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[2]),
        ni=0,
        nj=1,
    )
    np.testing.assert_array_equal(EE, np.asarray(EE_again))
    np.testing.assert_array_equal(BB, np.asarray(BB_again))
    assert ee == ee_again
    assert bb == bb_again


def test_rf_C_ss(shear_state):
    """rf_C_ss is a finite fraction in [0, 1] that grows with the cutoff.

    Arguments:
      shear_state = the compiled interface at the fiducial (test setup).
    """
    ci = shear_state
    (EE, tmp) = ci.rf_C_ss_tomo_limber(k=KK, l=ELL)
    EE = np.asarray(EE)
    assert np.isfinite(EE).all()
    # a normalized cumulative fraction, monotone in the cutoff; the
    # slack (1e-6 below 0, 1% above 1) absorbs quadrature error
    assert (-1e-6 < EE).all() and (EE < 1.0 + 1e-2).all()
    # filled = the entries the array overload computes (bin pairs with
    # i <= j; the others stay 0); EE[-1] (largest cutoff) must not lie
    # below EE[0] (smallest cutoff) on them
    filled = 1e-12 < np.abs(EE[-1])
    assert (EE[-1][filled] >= EE[0][filled] - 1e-6).all()
    (ee, bb) = ci.rf_C_ss_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[0]),
        ni=0,
        nj=1,
    )  # l = 3: a point on the low-l branch (l <= 20)
    assert np.isclose(
        ee,
        EE[1, 0, 0, 1],
        rtol=RTOL,
    )
    (EE_again, tmp_again) = ci.rf_C_ss_tomo_limber(k=KK, l=ELL)
    (ee_again, bb_again) = ci.rf_C_ss_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[0]),
        ni=0,
        nj=1,
    )
    np.testing.assert_array_equal(EE, np.asarray(EE_again))
    np.testing.assert_array_equal(np.asarray(tmp), np.asarray(tmp_again))
    assert ee == ee_again
    assert bb == bb_again


def test_dlnxi_dlnk(shear_state):
    """dlnxi_pm/dlnk is finite, and its two overloads agree.

    Arguments:
      shear_state = the compiled interface at the fiducial (test setup).
    """
    # A vectorized k call must agree with each scalar slice for both shear signs.
    ci = shear_state
    (XP, XM) = ci.dlnxi_dlnk_pm_tomo_limber(k=KK)
    XP, XM = np.asarray(XP), np.asarray(XM)
    assert np.isfinite(XP).all() and np.isfinite(XM).all()
    (xp, xm) = ci.dlnxi_dlnk_pm_tomo_limber(k=float(KK[1]))
    assert np.allclose(
        np.asarray(xp),
        XP[1],
        rtol=RTOL,
    )
    assert np.allclose(
        np.asarray(xm),
        XM[1],
        rtol=RTOL,
    )


def build_rf_xi_test(check_xm_bounds):
    """Bind the xi-minus response bound used by this survey."""
    def test_rf_xi(shear_state):
        """rf_xi (xi+ and xi-) is finite, within [0, 1], and its two overloads agree.

        Arguments:
          shear_state = the compiled interface at the fiducial (test setup).
        """
        ci = shear_state
        # XP, XM of shape (n_k, n_theta, n_source, n_source); [0, 5, 0, 1]
        # = k = 0.05, angular bin 5, source bins (0, 1)
        (XP, XM) = ci.rf_xi_tomo_limber(k=KK[:2])
        XP, XM = np.asarray(XP), np.asarray(XM)
        assert np.isfinite(XP).all() and np.isfinite(XM).all()
        assert (-1e-6 < XP).all() and (XP < 1.0 + 1e-2).all()
        if check_xm_bounds:
            assert (-1e-6 < XM).all() and (XM < 1.0 + 1e-2).all()
        (xp, xm) = ci.rf_xi_tomo_limber(
            k=float(KK[0]),
            nt=5,
            ni=0,
            nj=1,
        )
        assert np.isclose(
            xp,
            XP[0, 5, 0, 1],
            rtol=RTOL,
        )
        assert np.isclose(
            xm,
            XM[0, 5, 0, 1],
            rtol=RTOL,
        )
        (XP_again, XM_again) = ci.rf_xi_tomo_limber(k=KK[:2])
        (xp_again, xm_again) = ci.rf_xi_tomo_limber(
            k=float(KK[0]),
            nt=5,
            ni=0,
            nj=1,
        )
        np.testing.assert_array_equal(XP, np.asarray(XP_again))
        np.testing.assert_array_equal(XM, np.asarray(XM_again))
        assert xp == xp_again
        assert xm == xm_again


    return test_rf_xi


# Shared refinement tests for the power, efficiency and FAST-PT grids.

# The node counts with every refinement key at its default 1, at
# accuracyboost 1, 2 and 3: N_a = (256 - 1) m + 1 with m the boost rounded
# up to a power of two; the FAST-PT output grid 1100 + 200 int(boost - 1);
# the internal P(k, z) z nodes 175 m + 34 m + 1; the k nodes
# int(1250 + 250 boost). CAMB keeps the 210 redshifts of the base grid.
BOOST_COUNTS = {
    1.0: {"n_a": 256, "fastpt": 1100, "pk_z": 210, "pk_k": 1500},
    2.0: {"n_a": 511, "fastpt": 1300, "pk_z": 419, "pk_k": 1750},
    3.0: {"n_a": 1021, "fastpt": 1500, "pk_z": 837, "pk_k": 2000},
}
# At accuracyboost 2 with r = 2 each grid doubles the intervals of the
# boost-2 grid (for pk_z this is the boost-4 count).
BOOST2_R2_COUNTS = {"n_a": 1021, "fastpt": 2600, "pk_z": 837, "pk_k": 3499}


def _set_boost(
    ci,  # the compiled interface
    boost,  # accuracyboost
):
    """Call init_accuracy_boost with level 0 and unit probe multipliers.

    Arguments:
      ci    = the compiled interface.
      boost = accuracyboost.
    """
    ci.init_accuracy_boost(
        accuracy_boost=boost,
        integration_accuracy=0,
        integration_accuracy_ss=1.0,
        integration_accuracy_gs=1.0,
        integration_accuracy_gg=1.0,
    )


def _c_counts(
    ci,  # the compiled interface
    boost,  # accuracyboost
    refinement,  # both C refinements
    setter_first,  # True calls the refinement setters before the boost
):
    """Return (N_a, FAST-PT output nodes) of a fresh setup.

    Arguments:
      ci           = the compiled interface.
      boost        = accuracyboost.
      refinement   = the value of both C refinements (lensing efficiency
                     and FAST-PT).
      setter_first = True calls the refinement setters before the boost,
                     False after it; both orders must give the same nodes.

    Returns:
      (N_a, FAST-PT nodes): the scale-factor nodes of the
      lensing-efficiency table and the FAST-PT output nodes.
    """
    ci.initial_setup()
    if setter_first:
        ci.init_lensing_efficiency_refinement(refinement=refinement)
        ci.init_fastpt_refinement(refinement=refinement)
    _set_boost(ci=ci, boost=boost)
    if not setter_first:
        ci.init_lensing_efficiency_refinement(refinement=refinement)
        ci.init_fastpt_refinement(refinement=refinement)
    return ci.get_lensing_efficiency_nodes(), ci.get_fastpt_nodes()


def build_grid_tests(
    u,  # survey test helpers
    project,  # survey project directory
):
    """Bind grid tests to one survey's harness and compiled likelihood.

    The Python grid setter is checked before constructing any cosmology.
    Only the restoration check evaluates a model.
    """
    def _pk_counts(
        boost,  # accuracyboost
        z_refinement,  # pk_z_refinement
        k_refinement,  # pk_k_refinement
    ):
        """Return (z nodes, k nodes) of set_pk_grids for these settings.

        set_pk_grids reads only these attributes and the logger, so it runs on
        a plain namespace standing in for the likelihood object.

        Arguments:
          boost        = accuracyboost.
          z_refinement = pk_z_refinement (a positive integer is valid).
          k_refinement = pk_k_refinement (a positive integer is valid).

        Returns:
          (number of z nodes, number of k nodes) of the internal P(k, z) grid.

        Raises:
          cobaya's LoggedError when a refinement is not a positive integer;
          ValueError when a grid count or endpoint differs; numpy's array
          comparison raises when the CAMB z grid or spacing differs.
        """
        from cobaya.log import get_logger
        module = import_module(f"cobaya.likelihoods.{project}._cosmolike_prototype_base")

        like = SimpleNamespace(
            accuracyboost=boost,
            pk_z_refinement=z_refinement,
            pk_k_refinement=k_refinement,
            log=get_logger("test_grid_refinements"),
        )
        module._cosmolike_prototype_base.set_pk_grids(like)
        if not (like.len_z_interp_2D == len(like.z_interp_2D)):
            raise ValueError(
                f"z grid declares {like.len_z_interp_2D} nodes but has "
                f"{len(like.z_interp_2D)}; counts must agree. Check set_pk_grids."
            )
        if not (like.len_log10k_interp_2D == len(like.log10k_interp_2D)):
            raise ValueError(
                f"k grid declares {like.len_log10k_interp_2D} nodes but has "
                f"{len(like.log10k_interp_2D)}; counts must agree. Check set_pk_grids."
            )
        camb = np.concatenate((
            np.linspace(0.0, 5.0, 175, endpoint=False),
            np.linspace(5.0, 49.99, 35),
        ))
        np.testing.assert_array_equal(like.z_interp_2D_camb, camb)

        redshifts = like.z_interp_2D
        # m = the boost rounded up to a power of two (at most 16), times the
        # z refinement, as set_pk_grids computes it; join = index of z = 5,
        # where the dense block (dz = 1/(35 m)) ends
        m = int(min(2**np.ceil(np.log2(max(1.0, boost))), 16)) * z_refinement
        join = 175 * m
        # Every CAMB redshift remains an internal node. When m is not a
        # power of two, the two step sizes can round slightly differently.
        np.testing.assert_allclose(redshifts[::m], camb, rtol=1.e-14, atol=0.)
        if not (redshifts[0] == 0.0 and redshifts[join] == 5.0):
            raise ValueError(
                f"z grid endpoints are {redshifts[0]} and {redshifts[join]}; "
                "expected 0 and 5 at the dense-grid join. Check z refinement."
            )
        if not (redshifts[-1] == 49.99):
            raise ValueError(
                f"z grid ends at {redshifts[-1]}; expected 49.99. "
                "Check set_pk_grids."
            )
        np.testing.assert_allclose(np.diff(redshifts[:join + 1]), 1.0 / (35 * m))
        np.testing.assert_allclose(np.diff(redshifts[join:]), 44.99 / (34 * m))
        return like.len_z_interp_2D, like.len_log10k_interp_2D


    @pytest.mark.parametrize("boost, refinement, expected", [
        (1.0, 1, 210), (2.0, 1, 419), (3.0, 1, 837), (2.0, 2, 837),
        (1.0, 3, 628),
    ])
    def test_python_pk_z_grid_transition(
        boost,  # overall accuracy multiplier
        refinement,  # grid multiplier
        expected,  # expected grid dimensions
    ):
        """Both grids change spacing at z = 5. Only the internal grid refines.

        Arguments:
          boost      = accuracyboost.
          refinement = pk_z_refinement.
          expected   = the number of internal z nodes.

        pytest runs the function once per tuple of the parametrize list.
        """
        assert _pk_counts(boost, refinement, 1)[0] == expected


    def test_boost_still_raises_every_grid():
        """At r = 1 the boost gives the BOOST_COUNTS nodes; at boost 2, r multiplies them."""
        u.require_cocoa_environment()
        ci = _interface(u)
        # Step 1: r = 1 at boosts 1, 2 and 3, with the setters before and after
        # the boost call
        for boost, counts in BOOST_COUNTS.items():
            assert (counts["pk_z"], counts["pk_k"]) == _pk_counts(boost, 1, 1), boost
            for setter_first in (True, False):
                assert (counts["n_a"], counts["fastpt"]) == _c_counts(
                    ci=ci,
                    boost=boost,
                    refinement=1,
                    setter_first=setter_first,
                ), (boost, setter_first)
        # Step 2: r = 2 on top of boost 2
        assert (BOOST2_R2_COUNTS["pk_z"], BOOST_COUNTS[2.0]["pk_k"]) == _pk_counts(2.0, 2, 1)
        assert (BOOST_COUNTS[2.0]["pk_z"], BOOST2_R2_COUNTS["pk_k"]) == _pk_counts(2.0, 1, 2)
        for setter_first in (True, False):
            assert (BOOST2_R2_COUNTS["n_a"], BOOST2_R2_COUNTS["fastpt"]) == _c_counts(
                ci=ci,
                boost=2.0,
                refinement=2,
                setter_first=setter_first,
            ), setter_first
        # Step 3: a refinement survives repeated boost calls; a new setup resets it
        ci.initial_setup()
        ci.init_lensing_efficiency_refinement(refinement=4)
        _set_boost(ci=ci, boost=1.0)
        _set_boost(ci=ci, boost=2.0)
        assert (511 - 1)*4 + 1 == ci.get_lensing_efficiency_nodes()
        ci.initial_setup()
        assert 256 == ci.get_lensing_efficiency_nodes()
        assert 1100 == ci.get_fastpt_nodes()


    @pytest.mark.parametrize("key", ["pk_z_refinement", "pk_k_refinement"])
    @pytest.mark.parametrize("value", [0, -1, 1.5])
    def test_python_refinement_rejects_invalid(
        key,  # name of the control
        value,  # trial value
    ):
        """A P(k, z) refinement that is not a positive integer stops set_pk_grids.

        Arguments:
          key   = pk_z_refinement or pk_k_refinement, the key set to value.
          value = an invalid refinement (0, -1 or 1.5).
        """
        from cobaya.log import LoggedError

        settings = {"pk_z_refinement": 1, "pk_k_refinement": 1}
        settings[key] = value
        with pytest.raises(LoggedError):
            _pk_counts(1.0, settings["pk_z_refinement"], settings["pk_k_refinement"])


    @pytest.mark.parametrize("setter", ["init_fastpt_refinement",
                                        "init_lensing_efficiency_refinement"])
    @pytest.mark.parametrize("value", [0, 17])
    def test_c_refinement_rejects_invalid(
        setter,  # native setter name
        value,  # trial value
    ):
        """A C refinement outside 1-16 stops the process with a message naming the setter.

        Arguments:
          setter = name of the interface setter under test.
          value  = an invalid refinement (0 or 17).
        """
        u.require_cocoa_environment()
        ci = _interface(u)
        # The setter calls exit(1), so it runs in a separate interpreter:
        # python -c CODE runs the code string. The child imports
        # shared_test_units.worker_process before the compiled library, as
        # every worker does, then the interface from the folder of this
        # process's ci, and calls the setter with the invalid value.
        core_dir = Path(__file__).resolve().parents[1]
        code = (f"import sys; sys.path.insert(0, {str(core_dir)!r}); "
                "from shared_test_units.worker_process import RANK_CPUS; "
                f"sys.path.insert(0, {os.path.dirname(ci.__file__)!r}); "
                f"import {ci.__name__} as ci; ci.initial_setup(); "
                f"ci.{setter}(refinement={value})")
        worker = run_worker([sys.executable, "-c", code], capture_output=True, text=True)
        assert 0 != worker.returncode
        message = worker.stdout + worker.stderr
        assert setter in message and "must be an integer in [1, 16]" in message
        # a float is not converted to an integer: the binding raises TypeError
        with pytest.raises(TypeError):
            getattr(ci, setter)(refinement=2.0)


    def test_refinements_leave_no_state():
        """r = 1, 8, 1 (A/B/A) on frozen 3x2pt TATT: equal ends bit for bit, a changed middle."""
        u.require_cocoa_environment()
        ci = _interface(u)
        read = _masked_vector_fn(u, ci)
        info = u.load_frozen_info(example="example2", tatt=True)
        with u.make_model(info) as model:
            like = model.likelihood[u.EXAMPLES["example2"]["likelihood"]]
            u.evaluate_chi2(model, u.build_point(model=model, example="example2", tatt=True))
            baseline = np.array(read(), dtype="float64")

            def python_key(key):
                """Return a setter for one P(k, z) refinement key of the likelihood."""
                # the P(k, z) keys: new nodes, then the tables again from the
                # CAMB results of the evaluation above
                def apply(value):
                    """Write the key, rebuild the grids and refill the tables."""
                    setattr(like, key, value)
                    like.set_pk_grids()
                    like.set_cosmo_related()
                return apply

            def set_lensing_refinement(value):
                """Set the native lensing-efficiency refinement."""
                ci.init_lensing_efficiency_refinement(refinement=value)

            def set_fastpt_refinement(value):
                """Set the native FAST-PT refinement."""
                ci.init_fastpt_refinement(refinement=value)

            # Each key maps to a function of one value that applies it: the
            # P(k, z) keys through the likelihood, the C keys through the
            # corresponding interface setter.
            setters = {
                "pk_z_refinement": python_key("pk_z_refinement"),
                "pk_k_refinement": python_key("pk_k_refinement"),
                "lensing_efficiency_refinement": set_lensing_refinement,
                "fastpt_refinement": set_fastpt_refinement,
            }
            for key, apply in setters.items():
                apply(1)
                first = np.array(read(), dtype="float64")
                apply(8)
                other = np.array(read(), dtype="float64")
                apply(1)
                again = np.array(read(), dtype="float64")
                print(f"  {key}: r = 1, 8, 1: max |change| at 8 "
                      f"{np.max(np.abs(other - first)):.3e}", flush=True)
                assert np.array_equal(first, baseline), key
                assert not np.array_equal(first, other), key
                assert np.array_equal(first, again), key

    return {
        "transition": test_python_pk_z_grid_transition,
        "boost": test_boost_still_raises_every_grid,
        "python_invalid": test_python_refinement_rejects_invalid,
        "native_invalid": test_c_refinement_rejects_invalid,
        "restore": test_refinements_leave_no_state,
    }


# Check the providers and native threads of a published EMUL2 graph.

def check_runtime_providers(
    u,  # survey test helpers
    ci,  # compiled survey interface
    yaml_path,  # path to the survey configuration
    filename,  # input file name
    cmb_provider_file=None,  # optional provider metadata
):
    """Evaluate the published graph, then request emulator sigma8 at z=0.

    Returns:
      The initial supplier map, sigma8(z=0), and native thread counts
      after model construction and both posterior evaluations.
    """
    # Read back providers from the live model to catch a nominal setting that was ignored.
    u.require_cocoa_environment()
    info = yaml_load_file(str(yaml_path))
    sampler = info.pop("sampler")
    info.pop("output", None)
    expected_threads = required_omp_threads()
    library = CDLL(ci.__file__)
    with u.make_model(info) as model:
        thread_counts = [omp_max_threads(library)]
        original = check_emul2_providers(model)
        expected = {"rdrag": "emulrdrag"}
        if filename == cmb_provider_file:
            expected.update({
                "H0": "emultheta",
                "Cl": "emulcmb",
                "angular_diameter_distance": "emulbaosn",
                "Hubble": "emulbaosn",
            })
        else:
            expected["H0"] = "input"
        for quantity, supplier in expected.items():
            observed = original.get(quantity)
            if supplier != observed:
                raise ValueError(
                    f"{filename}: supplier for {quantity} is {observed!r}; "
                    f"expected {supplier!r}. Check the EMUL2 theory graph."
                )
        if "evaluate" in sampler:
            point = sampler["evaluate"]["override"]
            posterior = model.logposterior(point, cached=False)
        else:
            point, posterior = model.get_valid_point(
                max_tries=50 * model.prior.d(),
                random_state=np.random.default_rng(42),
            )
        if not (np.isfinite(posterior.logpost)):
            raise ValueError(
                f"{filename}: log posterior is {posterior.logpost}; expected a "
                "finite value. Check the benchmark point and emulator inputs."
            )
        thread_counts.append(omp_max_threads(library))
        if not (original == check_emul2_providers(model)):
            raise ValueError(
                f"{filename}: provider map changed after evaluation from {original} "
                "to the current map; suppliers must remain fixed. Check the "
                "EMUL2 theory graph."
            )

        model.add_requirements({"sigma8_z": {"z": [0.0]}})
        sigma8_supplier = check_emul2_providers(model).get("sigma8_z")
        if "emulmps" != sigma8_supplier:
            raise ValueError(
                f"{filename}: sigma8_z supplier is {sigma8_supplier!r}; "
                "expected 'emulmps'. Check the added provider requirement."
            )
        posterior = model.logposterior(point, cached=False)
        if not (np.isfinite(posterior.logpost)):
            raise ValueError(
                f"{filename}: sigma8 check log posterior is {posterior.logpost}; "
                "expected a finite value. Check the emulator inputs."
            )
        thread_counts.append(omp_max_threads(library))
        sigma8_supplier = check_emul2_providers(model).get("sigma8_z")
        if "emulmps" != sigma8_supplier:
            raise ValueError(
                f"{filename}: sigma8_z supplier after evaluation is "
                f"{sigma8_supplier!r}; expected 'emulmps'. Check the graph."
            )
        sigma8 = np.asarray(model.provider.get_sigma8_z([0.0]))
        if (1,) != sigma8.shape:
            raise ValueError(
                f"{filename}: sigma8_z has shape {sigma8.shape}; expected one "
                "value at z=0. Check the provider response."
            )
        if not np.isfinite(sigma8[0]) or sigma8[0] <= 0:
            raise ValueError(
                f"{filename}: sigma8_z(0) is {sigma8[0]}; expected a positive "
                "finite value. Check the emulator prediction."
            )
        if not (thread_counts[1:] == [expected_threads] * 2):
            raise ValueError(
                f"{filename}: native thread counts are {thread_counts[1:]}; "
                f"expected {expected_threads} after each evaluation. Check "
                "the OpenMP team setup."
            )
        return original, float(sigma8[0]), thread_counts


# Run the saved hybrid-emulator vector comparison for one benchmark.

def run_hybrid_comparison(
    testcase,  # unittest instance
    project,  # survey project directory
    output,  # output file or folder
    tables,  # saved point files and lengths
    cli_options,  # additional comparison arguments
    label,  # heading for the comparison report
):
    """Check installed networks and point rows, then run one advisory comparison.

    Arguments:
      testcase = unittest case whose assertions and skip report the result.
      project = survey project folder containing compare_emulator_camb.py.
      output = distinct destination folder for this comparison's records.
      tables = (path, expected row count) pairs for saved point tables.
      cli_options = benchmark-specific CLI arguments before --advisory.
      label = the one-line report heading printed with the destination.
    """
    root = project.parents[1]
    code = Path(os.environ.get(
        "EMULATOR_CODE_DIR", root / "external_modules/code/emulators/emultrf"))
    data = Path(os.environ.get(
        "EMULATOR_DATA_DIR", root / "external_modules/data/emultrf"))
    # The linear network is installed at the Cocoa path used by emulmps;
    # EMULATOR_DATA_DIR redirects only the nonlinear HMCode network.
    linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
    nonlinear = data / "emulmps/w0wa_mead2020"
    required = (
        code / "emulmps/emulmps.py",
        code / "emulmps/emulmps_emul/emulmps_w0wa.py",
        linear / "emulator_npce.keras",
        linear / "metadata.joblib",
        nonlinear / "emulator_mead2020.keras",
        nonlinear / "metadata.joblib",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        testcase.skipTest("Hybrid emulator inputs are not installed: "
                          + ", ".join(missing))

    for path, count in tables:
        rows = [line for line in path.read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        testcase.assertEqual(len(rows), count, str(path))

    environment = os.environ.copy()
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    environment["VECLIB_MAXIMUM_THREADS"] = "1"
    print(label, output, flush=True)
    result = run_worker(
        [sys.executable, str(project / "tests/compare_emulator_camb.py"),
         *cli_options, "--advisory", "--output", str(output)],
        cwd=root,
        env=environment,
        check=False,
    )
    testcase.assertEqual(
        result.returncode, 0,
        "Emulator vector comparison failed; inspect " + str(output))


# Bind hybrid-emulator tests to each survey's thin test module.
#
# EMUL2 obtains matter power, distances and growth from emulator providers.
# The bound tests inspect the published theory graph, evaluate its provider
# routes, check saved point tables and frozen scores, and run the separate
# advisory comparison against CAMB. ``build_emul2_tests`` returns the five
# pytest and unittest test objects in the order documented there.

def build_emul2_tests(
    u, test_file, interface_loader, runtime_files, e5_benchmarks, e5_tables,
    yaml_folders, cmb_provider_file=None, fixed_focused_params=(),
):
    """Bind the shared EMUL2 checks to a survey's files and theory graph.

    Returns:
      A five-item tuple, in order: YAML graph test class, runtime provider
      pytest function, benchmark-table test class, frozen-score advisory
      test class, and E5 comparison test class. Project wrappers unpack
      these objects to expose them to their test runners.
    """
    project_dir = Path(test_file).resolve().parents[2]
    tests_dir = Path(test_file).resolve().parents[1]

    class TestEmul2YamlsUseOnlyEmulators(unittest.TestCase):
        """Check statically that no EMUL2 yaml of the project can call CAMB.

        EMUL2 (use_emulator: 2) means CAMB is out of the run: the emulators
        give the matter power, the distances and sigma8. This check parses
        every EXAMPLE_EMUL2_*.yaml of the project (no model is built, no
        library is loaded) and requires, for each file:

          - no camb theory block;
          - emulbaosn provides comoving_radial_distance, so the distances
            come from the emulator;
          - emulmps takes both the linear power and its nonlinear boost from
            the emulator (lin_source and boost_source "emul"; a missing key
            means the default, "emul");
          - emulmps provides sigma8, so no derived sigma8 can request CAMB
            transfer functions.

        A failure names the file and the condition it breaks.
        """

        def test_every_root_emul2_example_has_a_baseline_copy(self):
            """Every EXAMPLE_EMUL2_*.yaml of the project has a baseline copy.

            The checks read the baseline copies (u.BASELINE_YAMLS), so a new
            example without a copy would go untested.
            """
            project = project_dir
            missing = []
            for folder in yaml_folders:
                for filename in sorted((project / folder).glob("EXAMPLE_EMUL2_*.yaml")):
                    relative = os.path.relpath(filename, project)
                    if relative not in u.BASELINE_YAMLS:
                        missing.append(relative)
            self.assertEqual(
                [],
                missing,
                msg="examples without a baseline copy (add them to BASELINE_YAMLS "
                    "and write their copies in tests/baseline_yamls/)",
            )

        def test_numbered_emul2_theory_uses_only_emulators(self):
            """Every EXAMPLE_EMUL2_*.yaml: emulator theory blocks only."""
            from cobaya.yaml import yaml_load_file

            project = project_dir
            inputs = []
            for folder in yaml_folders:
                # sorted(...) gives a fixed order, so a failure report is
                # reproducible
                yamls = project / u.test_yaml(folder)
                for filename in sorted(yamls.glob("EXAMPLE_EMUL2_*.yaml")):
                    inputs.append(filename)
            self.assertTrue(
                len(inputs) > 0,
                msg=f"no EXAMPLE_EMUL2_*.yaml found under {project / u.test_yaml('.')}",
            )
            for filename in inputs:
                # relpath, not relative_to: a --yamls folder may lie outside
                # the project
                label = os.path.relpath(filename, project)
                with self.subTest(yaml=label):
                    # cobaya's loader, because the yamls may use its !defaults tag
                    theory = yaml_load_file(str(filename))["theory"]
                    self.assertNotIn(
                        "camb",
                        theory,
                        msg=f"{label} has a camb theory block",
                    )
                    # .get(key, []) returns an empty list when the block
                    # declares no provides, so the assertion names the file
                    distances = theory["emulbaosn"].get("provides", [])
                    self.assertIn(
                        "comoving_radial_distance",
                        distances,
                        msg=f"{label}: emulbaosn must provide the distances",
                    )
                    matter = theory["emulmps"].get("extra_args", {})
                    # get(key, "emul"): a missing key means the default,
                    # the emulator
                    lin_source = matter.get("lin_source", "emul")
                    boost_source = matter.get("boost_source", "emul")
                    self.assertEqual(
                        "emul",
                        lin_source,
                        msg=f"{label}: emulmps lin_source is {lin_source}; "
                            "EMUL2 needs emul",
                    )
                    self.assertEqual(
                        "emul",
                        boost_source,
                        msg=f"{label}: emulmps boost_source is {boost_source}; "
                            "EMUL2 needs emul",
                    )
                    self.assertIn(
                        "sigma8",
                        theory["emulmps"].get("provides", []),
                        msg=f"{label}: emulmps must provide sigma8",
                    )


    @pytest.mark.parametrize("filename", runtime_files)
    def test_emul2_runtime_providers(filename):
        """Evaluate the published graph, then request sigma8 at z=0 on the same model.

        The Evaluate files give the point explicitly. For MCMC, use Cobaya's
        finite reference draw with the hybrid launcher's seed. The original
        likelihood, numerical precision and all sampled priors are retained.
        Both checks inspect the actual supplier of each required quantity and
        whether a nested CAMB backend was constructed during evaluation.

        Arguments:
          filename = the yaml, relative to the project folder; pytest runs the
                     function once per entry of the parametrize list.
        """

        ci = interface_loader()
        original, sigma8, thread_counts = check_runtime_providers(
            u, ci, project_dir / u.test_yaml(filename), filename,
            cmb_provider_file=cmb_provider_file,
        )
        print(f"{filename}: {original}; sigma8_z(0) = {sigma8:.4f}; "
              f"native OpenMP after build and both evaluations = {thread_counts}")


    class TestBenchmarkTables(unittest.TestCase):
        """Check the saved E5 point tables: row counts and the emulator box.

        Without CAMB or emulators, every row of both probes must lie inside the
        emulator-test box E5 builds from the probe's benchmark.yaml (priors,
        w0 + wa cut and support caps) with omegab h^2 < 0.035, and each table
        must hold 25 rows. A failure names the table, row and parameter; the fix
        is a regenerated benchmark, never an edited table.
        """

        def test_tables_hold_25_joint_points_inside_the_box(self):
            """Both probes: two sets of 25 joint rows inside the emulator-test box."""
            import numpy as np
            from cobaya.parameterization import Parameterization
            from cobaya.prior import Prior
            # cocoa_test_utils (imported above) put cosmolike_core on the
            # import path; these two functions are the ones E5 itself uses
            from shared_test_units import (
                _emulator_baryon_density_allowed,
                _matter_emulator_configuration,
            )

            for probe, folder in e5_benchmarks:
                benchmark = tests_dir / folder
                # The function returns five values; this check needs the
                # fiducial point (the yaml's evaluate override), the box
                # {parameter: (lower, upper)} and the fixed omegab and H0
                # of a benchmark that does not sample them.
                (
                    info,
                    base_point,
                    test_bounds,
                    fixed_baryon_coordinates,
                    _,
                ) = _matter_emulator_configuration(benchmark / "benchmark.yaml")
                prior = Prior(
                    parameterization=Parameterization(info_params=info["params"]),
                    info_prior=info.get("prior"),
                )
                self.assertEqual(set(prior.params), set(base_point))
                for name, count in e5_tables:
                    path = benchmark / name
                    with self.subTest(probe=probe, table=name):
                        # keep the non-empty lines that are not "#" comments:
                        # one line per saved cosmology
                        rows = []
                        for line in path.read_text().splitlines():
                            if line.strip() and not line.startswith("#"):
                                rows.append(line)
                        self.assertEqual(
                            len(rows),
                            count,
                            msg=f"{path} holds {len(rows)} points; the saved "
                                f"benchmark table must hold {count}",
                        )

                        # Read the table as the comparison does: names=True
                        # takes the column names from the "# name ..." header,
                        # and each row overrides the yaml fiducial point.
                        # atleast_1d keeps a one-row table iterable.
                        table = np.atleast_1d(np.genfromtxt(path, names=True))
                        self.assertEqual(set(table.dtype.names), set(base_point))
                        if "focused_25_joint.txt" == name:
                            # 13 rows inside the joint 68% Fisher region and 12
                            # between 68% and 95% (reference.json center and
                            # bounded_covariance.txt of the benchmark folder)
                            from shared_test_units.common import (
                                check_reference_focused_table,
                            )
                            check_reference_focused_table(table=path, reference=benchmark)
                        for key in base_point:
                            # The NLA Fisher has no information in the extra TATT
                            # coordinates. Only these remain fixed in focused rows.
                            if "focused_25_joint.txt" == name and key in fixed_focused_params:
                                self.assertTrue(np.all(table[key] == base_point[key]))
                                continue
                            self.assertGreater(np.ptp(table[key]), 0, f"{path}: fixed {key}")
                        for index, row in enumerate(table):
                            point = dict(base_point)
                            for column in table.dtype.names:
                                point[column] = float(row[column])
                            ordered = np.array([point[key] for key in prior.params])
                            self.assertTrue(
                                np.isfinite(prior.logps(x=ordered)).all(),
                                f"{path} row {index}: outside the joint analysis prior",
                            )
                            for parameter, (lower, upper) in test_bounds.items():
                                if parameter not in point:
                                    continue
                                value = point[parameter]
                                self.assertTrue(
                                    lower <= value <= upper,
                                    msg=f"{path} row {index}: {parameter} = "
                                        f"{value} is outside the emulator-test "
                                        f"bounds [{lower}, {upper}]",
                                )
                            # a | b is a new dictionary in which b's entries
                            # win: the row's omegab and H0 when it has them,
                            # else the benchmark's fixed values
                            trial = fixed_baryon_coordinates | point
                            omegabh2 = trial["omegab"]*(trial["H0"]/100.0)**2
                            self.assertTrue(
                                _emulator_baryon_density_allowed(
                                    trial["omegab"],
                                    trial["H0"],
                                ),
                                msg=f"{path} row {index}: omegab h^2 = "
                                    f"{omegabh2} is not below 0.035",
                            )


    class TestEmul2Advisory(unittest.TestCase):
        """Compare each frozen EMUL2 score with its reference and test repeatability."""

        # the classmethod decorator hands the method the class itself
        # (cls), not an instance; unittest calls setUpClass once before
        # the first test of the class
        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR, verify the frozen state, load the references."""
            u.require_cocoa_environment()
            u.verify_frozen()
            cls.reference = u.load_reference()

        def _accuracy_check(
            self,
            name,  # advisory identifier printed in the report
            example,  # emulator configuration key in EXAMPLES
            label,  # description of the emulated configuration
        ):
            """Compare an EMUL2 fiducial score with its own frozen regression value.

            Arguments:
              name    = the advisory label (E1 or E3) for the report.
              example = a key of cocoa_test_utils.EXAMPLES with the "emulator" flag.
              label   = one line naming the emulated configuration.

            Returns:
              nothing; a drift of CHI2_TOLERANCE or more fails the test.
            """
            chi2 = u.single_model_chi2(example, tatt=False)
            frozen_ref = self.reference[f"{example}_nla"]
            drift = u.report_chi2_test(
                number=name,
                label=label,
                chi2=chi2,
                ref=frozen_ref,
                tol=u.CHI2_TOLERANCE,
            )
            self.assertLess(drift, u.CHI2_TOLERANCE, msg=f"{example}: frozen EMUL2 drift")

        def _race_check(
            self,
            name,  # advisory identifier printed in the report
            example,  # emulator configuration key in EXAMPLES
            label,  # description of the emulated configuration
        ):
            """Require repeatability after changing and restoring emulator inputs.

            Arguments:
              name    = the advisory label (E2 or E4) for the report.
              example = a key of cocoa_test_utils.EXAMPLES with the "emulator" flag.
              label   = one line naming the emulated configuration.

            Returns:
              nothing; a difference above RACE_TOLERANCE fails the test.
            """
            u.assert_omp_threads()
            # the function returns a (fresh, tenth) pair; the assignment
            # unpacks it into the two names
            fresh, tenth = u.ten_in_a_row_chi2(example, tatt=False)
            u.report_emul2_race(
                f"{name}: {label}",
                fresh,
                tenth,
            )
            # Emulator accuracy against CAMB is advisory; identical inputs
            # must still give a repeatable numerical likelihood.
            self.assertLess(
                abs(tenth - fresh),
                u.RACE_TOLERANCE,
                msg="The emulated likelihood changed after returning "
                    "to its fiducial point.",
            )

        def test_e1_emul2_example1_accuracy(self):
            """emul2 example1: recover its frozen EMUL2 likelihood score."""
            self._accuracy_check(
                "E1",
                "emul2_example1",
                "example1 (cosmic shear, emulated)",
            )

        def test_e2_emul2_example1_race(self):
            """emul2 example1: 10-in-a-row race check, required repeatability."""
            self._race_check(
                "E2",
                "emul2_example1",
                "example1 (cosmic shear, emulated) race check",
            )

        def test_e3_emul2_example2_accuracy(self):
            """emul2 example2: recover its frozen EMUL2 likelihood score."""
            self._accuracy_check(
                "E3",
                "emul2_example2",
                "example2 (3x2pt, emulated)",
            )

        def test_e4_emul2_example2_race(self):
            """emul2 example2: 10-in-a-row race check, required repeatability."""
            self._race_check(
                "E4",
                "emul2_example2",
                "example2 (3x2pt, emulated) race check",
            )


    class TestHybridEmulator(unittest.TestCase):
        """E5: cosmic shear and full 3x2pt, each with a separate saved Fisher.

        Unlike E1-E4, E5 reads no frozen reference chi2. Its inputs are the
        saved benchmark of each probe (tests/fisher_reference/ and its 3x2pt/
        folder: the YAML, the point tables and the Fisher contours), and its
        reference is a fresh CAMB prediction at every point.

        It runs only when the candidate code and networks are installed;
        otherwise it is skipped. Large prediction distances and individual
        nonfinite candidate predictions are reported, not failed (the
        comparison runs with --advisory). A missing CAMB prediction or a
        comparison with no valid vector fails the test: look first at the
        status.txt and summary.txt of the run folder the failure names. The
        saved Fisher contours only draw the figure and never change the
        verdict.
        """

        def test_e5_hybrid_emulator_accuracy(self):
            """Compare 25 broad and 25 focused joint parameter points per probe.

            The point tables are counted before the run: a missing row would
            change the fraction of passing points even when CAMB succeeds.
            """
            # Use separate E5 probe receipts so a passing route cannot mask another probe.
            from datetime import datetime, timezone

            project = project_dir
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            output = project / "chains/hybrid_emulator_tests" / (
                stamp + "_" + str(os.getpid()))
            for probe, folder in e5_benchmarks:
                benchmark = tests_dir / folder
                with self.subTest(probe=probe):
                    destination = output.with_name(f"{output.name}-{probe}")
                    run_hybrid_comparison(
                        self, project, destination,
                        tuple((benchmark / name, count)
                              for name, count in e5_tables),
                        ("--probe", probe),
                        "E5 hybrid emulator vector accuracy:",
                    )

    return (TestEmul2YamlsUseOnlyEmulators,
            test_emul2_runtime_providers,
            TestBenchmarkTables,
            TestEmul2Advisory,
            TestHybridEmulator)


# External baryon-suppression provider check for EMUL2 likelihoods.

def check_external_baryon_suppression(
    ci,  # compiled survey interface
    yaml_path,  # path to the survey configuration
    likelihood_name,  # selected survey likelihood
    make_model,  # Cobaya model constructor
    stop_at_error=False,  # propagate model errors
):
    """Check a cosmic-shear likelihood with known nonlinear power ratios.

    The test provider supplies unity or a ratio that varies across the
    requested grid. At fixed cosmology the factor at a chosen node must
    scale nonlinear power and leave linear power unchanged. A zero factor
    must raise before CosmoLike's tables are updated.
    """
    import numpy as np
    import pytest
    from cobaya.theory import Theory
    from cobaya.yaml import yaml_load_file

    class FixedSuppression(Theory):
        """Supply known power ratios on the grid requested by the likelihood.

        A minimal Cobaya theory block. Cobaya calls must_provide with what
        the likelihood requests (here the z and k nodes of the table),
        get_can_provide to learn what the block supplies, and calculate at
        every new point. params declares the block's one input parameter,
        feedback_factor, which Cobaya passes to calculate.
        """

        params = {"feedback_factor": None}

        def must_provide(self, **requirements):
            """Store the redshifts and wavenumbers passed by Cobaya."""
            super().must_provide(**requirements)
            self.grid = requirements["baryon_suppression"]

        def get_can_provide(self):
            """Advertise the product the likelihood reads."""
            return ["baryon_suppression"]

        def calculate(
            self,
            state,  # Cobaya state receiving the baryon-suppression table
            want_derived=True,  # Cobaya derived-output request, unused here
            **params_values_dict,  # sampled feedback_factor used to construct the table
        ):
            """Write the sampled factor's table into the Cobaya state.

            Arguments:
              state              = Cobaya's dictionary of results for this
                                   point; the table goes into
                                   state["baryon_suppression"].
              want_derived       = Cobaya's request for derived parameters;
                                   this block has none.
              params_values_dict = the input parameters, collected by
                                   ** into a dictionary; feedback_factor
                                   sets the table.

            Side effects:
              state["baryon_suppression"] = {z node: ratio at the k nodes}.
            """
            factor = params_values_dict["feedback_factor"]
            rows = {}
            k = self.grid["k"]
            # factor 1 gives exactly one (no feedback); any other factor a
            # ratio that varies with z and k, so a table read at the wrong
            # node gives a wrong expected value below
            for z in self.grid["z"]:
                if 1.0 == factor:
                    rows[z] = np.ones_like(k)
                else:
                    rows[z] = factor * (1.0 + 0.005 * z + 0.02 * np.log10(k))
            state["baryon_suppression"] = rows

    # the baseline copy (or the --yamls file), never the user's example
    info = yaml_load_file(str(yaml_path))
    point = info.pop("sampler")["evaluate"]["override"]
    info.pop("output")
    if stop_at_error:
        info["stop_at_error"] = True
    info["likelihood"][likelihood_name]["external_baryon_suppression"] = True
    # "external" lets Cobaya take the class itself instead of a module name
    info["theory"]["fixed_suppression"] = {"external": FixedSuppression}
    info["params"]["feedback_factor"] = {"prior": {"min": -0.5, "max": 1.5}}
    point["feedback_factor"] = 1.0

    with make_model(info) as model:
        if "camb" in model.theory:
            raise ValueError(
                f"EMUL2 theory contains {list(model.theory)}; expected no CAMB "
                "block. Check the benchmark theory graph."
            )
        likelihood = model.likelihood[likelihood_name]
        grid = likelihood.get_requirements()["baryon_suppression"]
        # Any interior node serves. With the default grids of this yaml
        # (accuracyboost 1, refinements 1) the node is z = 25/35 ~ 0.71 and
        # log10(k Mpc) ~ -0.39, k ~ 0.41/Mpc: a mildly nonlinear scale
        # inside the range cosmic shear probes.
        redshift = grid["z"][25]
        k_index = 987
        # Convert the requested node to CosmoLike's (c/H0)^-1 units.
        k = grid["k"][k_index] * 299792.458 / point["H0"]
        a = 1.0 / (1.0 + redshift)
        unity = model.logposterior(point, cached=False)
        if not np.isfinite(unity.logpost):
            raise ValueError(
                f"unity suppression log posterior is {unity.logpost}; expected "
                "finite. Check the benchmark point."
            )
        linear = ci.p_lin(k=k, a=a)
        nonlinear = ci.Pdelta(k=k, a=a)

        point["feedback_factor"] = 0.8
        suppressed = model.logposterior(point, cached=False)
        if not np.isfinite(suppressed.logpost):
            raise ValueError(
                f"suppressed log posterior is {suppressed.logpost}; expected "
                "finite. Check the supplied ratio grid."
            )
        observed_linear = ci.p_lin(k=k, a=a)
        if observed_linear != linear:
            raise ValueError(
                f"linear power changed from {linear} to {observed_linear}; "
                "expected equality under baryon suppression. Check the setter."
            )
        rows = model.provider.get_result("baryon_suppression")
        expected = rows[redshift][k_index] * nonlinear
        scaled_power = ci.Pdelta(k=k, a=a)
        np.testing.assert_allclose(scaled_power, expected)
        if scaled_power == nonlinear:
            raise ValueError(
                f"nonlinear power stayed {scaled_power}; expected a change from "
                f"{nonlinear}. Check the suppression provider."
            )
        if np.array_equal(suppressed.loglikes, unity.loglikes):
            raise ValueError(
                "suppressed and unity likelihood scores are equal; expected a "
                "change. Check the provider to likelihood connection."
            )

        point["feedback_factor"] = 0.0
        with pytest.raises(ValueError, match="Invalid baryon suppression"):
            model.logposterior(point, cached=False)
        if ci.Pdelta(k=k, a=a) != scaled_power:
            raise ValueError(
                "invalid zero suppression changed nonlinear power; expected "
                "the last valid table to remain. Check rejection order."
            )

        point["feedback_factor"] = 1.0
        restored = model.logposterior(point, cached=False)
        np.testing.assert_array_equal(restored.loglikes, unity.loglikes)
        if ci.Pdelta(k=k, a=a) != nonlinear:
            raise ValueError(
                "restoring unity did not restore nonlinear power; expected "
                f"{nonlinear}. Check table invalidation."
            )


# Unit test: the FoM-noise estimate of cosmolike_notebook_utils.fisher.
#
# How to read this module
# -----------------------
# Start with test_toy_example_of_the_note: its small Fisher matrix has a
# hand-checkable answer. Then read test_noise_estimate_recovers_sigma0 and
# test_exact_shear_calibration_matches_five_point for known-noise and exact
# derivative cases. The input-validation and bounded-proposal cases test
# failure rules; skip their synthetic setup on a first reading. A spurious
# FoM gain is apparent forecast information created by numerical noise.
#
# Pure numpy checks (no CosmoLike, no CAMB) of get_stencil_noise,
# get_fom_noise_weights and predict_fom_noise: the hand-worked 3x3 toy
# Fisher matrix of the lssty1xdesi fisher_machinery note, a random
# positive-definite F (first order against the exact ratio), and a synthetic
# data vector with noise of known whitened size. The last five tests cover
# shear_calibration_derivatives and sample_matter_emulator_fisher, helpers
# of tests/check_fom_convergence.py.
#
# To run (from the Cocoa/ folder, cocoa environment active):
#
#     python -m pytest ./projects/<survey>/tests/data_vector/test_fisher_noise.py


# cosmolike_core is on the import path because tests/conftest.py puts it
# there before pytest imports this module

# The toy Fisher matrix of the note, parameters (w0, wa, o) in this
# order: positive definite, a strong w0-wa anticorrelation and a
# sizeable correlation of o with the pair. Its inverse is
# (1/18) [[11, -10, 3], [-10, 14, -6], [3, -6, 9]].
TOY_F = np.array([
    [
        5.0,
        4.0,
        1.0,
    ],
    [
        4.0,
        5.0,
        2.0,
    ],
    [
        1.0,
        2.0,
        3.0,
    ],
])

# The synthetic data vector: N_DATA entries; three parameters with the
# three step branches of get_ddv: a positive fiducial (relative step),
# a zero fiducial (absolute step) and a negative fiducial (relative
# step whose signed size h p0 is negative)
N_DATA = 240
FIDUCIAL = np.array([
    0.3,
    0.0,
    -0.9,
])
# the relative step of the checks: get_ddv's default
STEP = 0.02


def smooth_model_coefficients():
    """Return the fixed coefficients of the smooth synthetic model.

    The model, entry by entry (a = 0 .. N_DATA - 1),

        m_a(p) = A_a exp(c_a p_0) + B_a cos(k_a p_1 + phase_a)
                 + G_a p_2^5 + E_a p_0 p_2,

    is smooth in every parameter, with a nonzero fourth derivative
    along each one, and couples p_0 with p_2 so that F has an
    off-diagonal entry.

    Returns:
      dict of 1D arrays (N_DATA,): "A", "c", "B", "k", "phase", "G", "E".
    """
    # seed 20261117 only fixes the coefficients; any seed works
    rng = np.random.default_rng(seed=20261117)
    coefficients = {
        "A": rng.uniform(
            low=0.5,
            high=1.5,
            size=N_DATA,
        ),
        "c": rng.uniform(
            low=-1.5,
            high=1.5,
            size=N_DATA,
        ),
        "B": rng.uniform(
            low=0.2,
            high=0.8,
            size=N_DATA,
        ),
        "k": rng.uniform(
            low=0.5,
            high=2.0,
            size=N_DATA,
        ),
        "phase": rng.uniform(
            low=0.0,
            high=2.0*np.pi,
            size=N_DATA,
        ),
        "G": rng.uniform(
            low=-0.3,
            high=0.3,
            size=N_DATA,
        ),
        "E": rng.uniform(
            low=-0.5,
            high=0.5,
            size=N_DATA,
        ),
    }
    return coefficients


def smooth_model(
    param,  # three model parameters (p0, p1, p2)
    coefficients,  # smooth-model coefficient arrays from smooth_model_coefficients
):
    """Evaluate the smooth synthetic model at one parameter vector.

    Arguments:
      param        = 1D array (3,), the parameters (p_0, p_1, p_2).
      coefficients = the dict of smooth_model_coefficients.

    Returns:
      1D array (N_DATA,).
    """
    exponential = coefficients["A"]*np.exp(coefficients["c"]*param[0])
    oscillation = coefficients["B"]*np.cos(
        coefficients["k"]*param[1]
                                           + coefficients["phase"],
    )
    power = coefficients["G"]*param[2]**5
    coupling = coefficients["E"]*param[0]*param[2]
    return exponential + oscillation + power + coupling


def synthetic_covariance():
    """Return a correlated data covariance, its inverse and Cholesky factor.

    C = S R S with S = diag(error bars) and R the correlation
    rho^|a - b| of neighbouring entries (rho = 0.6), so that whitening
    differs from dividing by the error bars.

    Returns:
      (covariance, inverse_covariance, cholesky): three (N_DATA, N_DATA)
      arrays; cholesky is the lower-triangular L with C = L L^T.
    """
    # error bars between 2% and 8% of an order-one data vector; seed
    # 7 only fixes them
    rng = np.random.default_rng(seed=7)
    error_bars = rng.uniform(
        low=0.02,
        high=0.08,
        size=N_DATA,
    )
    entry = np.arange(N_DATA)
    distance = np.abs(entry[:, None] - entry[None, :])
    correlation = 0.6**distance
    covariance = error_bars[:, None]*correlation*error_bars[None, :]
    inverse_covariance = np.linalg.inv(covariance)
    cholesky = np.linalg.cholesky(covariance)
    return (
        covariance,
        inverse_covariance,
        cholesky,
    )


class NoisyModel:
    """A synthetic data-vector function: smooth model plus Gaussian noise.

    Every call draws a fresh noise vector n = (sigma0/sqrt(N_DATA)) L z
    (z standard normal, C = L L^T), so the noise of different
    evaluations is independent and its whitened size is sigma0:
    <n^T C^-1 n> = sigma0^2. With deterministic = True the draw is
    seeded by the bytes of the parameter vector instead, so the same
    parameters give the same noisy vector: a stand-in for numerical
    noise, irregular in the parameters but reproducible. The calls are
    counted and the AccuracyBoost values recorded, so the tests can
    check what the functions under test did.
    """

    def __init__(
        self,
        sigma0,  # whitened noise amplitude per model evaluation
        cholesky,  # lower Cholesky factor of the data covariance
        coefficients,  # smooth-model coefficient arrays from smooth_model_coefficients
        seed=0,  # seed for the noise generator
        deterministic=False,  # True seeds each noise draw from the parameters
    ):
        """Store the noise size, the covariance factor and the generator.

        Arguments:
          sigma0        = whitened noise of one evaluation (>= 0).
          cholesky      = the (N_DATA, N_DATA) factor L of C = L L^T.
          coefficients  = the dict of smooth_model_coefficients.
          seed          = seed of the noise generator (ignored when deterministic is
                          True).
          deterministic = True seeds each draw by the parameters.
        """
        self.sigma0 = sigma0
        self.cholesky = cholesky
        self.coefficients = coefficients
        self.rng = np.random.default_rng(seed=seed)
        self.deterministic = deterministic
        self.calls = 0
        self.boosts = []

    def dv(
        self,
        param,  # three model parameters (p0, p1, p2)
        AccuracyBoost=1.0,  # recorded accuracy multiplier; the synthetic model ignores it
    ):
        """Return the noisy data vector at param (the dv argument form).

        Arguments:
          param         = 1D array (3,) of parameters.
          AccuracyBoost = recorded only; the model has no accuracy knob.

        Returns:
          1D array (N_DATA,).
        """
        self.calls = self.calls + 1
        self.boosts.append(AccuracyBoost)
        if self.deterministic:
            # the 3 float64 parameters as 6 unsigned 32-bit integers:
            # numpy's seed sequence takes such a list as the seed
            words = np.frombuffer(
                np.asarray(param, dtype=np.float64).tobytes(),
                dtype=np.uint32,
            )
            generator = np.random.default_rng(seed=[int(w) for w in words])
        else:
            generator = self.rng
        unit_normals = generator.standard_normal(size=N_DATA)
        noise = (self.sigma0/np.sqrt(N_DATA))*(self.cholesky @ unit_normals)
        return smooth_model(param, self.coefficients) + noise


def test_toy_example_of_the_note():
    """Reproduce the hand-worked toy of the note (3x3 F, pair (w0, wa)).

    With F^-1 = (1/18) [[11, -10, 3], [-10, 14, -6], [3, -6, 9]]:
      - sigma_j^2 = (11/18, 14/18, 1/2);
      - for the other parameter o, (F^-1)_{o,w} = (1/6, -1/3) and the
        quadratic form (F^-1)_{o,w} C_w^-1 (F^-1)_{w,o} = 1/6, so
        R_o^2 = (1/6)/(1/2) = 1/3; R^2 = 1 for w0 and wa themselves;
      - noise a_o = 0.6 on the o column alone: first order
        dlnFoM = 1/2 (1/3)(1/2)(0.6) = 0.05, exact ratio
        (6.50/6)^1/2 = 1.041 (the Schur complement with f_33 = 3.6 has
        determinant 6.5);
      - the other two cases of the note's table: a = (0.5, 0.3, 0)
        gives the exact 1.251 against the first order 1 + 0.269, and
        a = (0.05, 0.05, 0) gives 1.034 against 1 + 0.035.
    """
    steps = np.array([
        0.1,
        0.2,
        0.3,
    ])
    weights = get_fom_noise_weights(
        F=TOY_F,
        i=0,
        j=1,
        eps=steps,
    )
    np.testing.assert_allclose(
        weights["sigma2"],
        [
            11/18,
            14/18,
            0.5,
        ],
        rtol=1e-13,
    )
    np.testing.assert_allclose(
        weights["R2"],
        [
            1.0,
            1.0,
            1.0/3.0,
        ],
        rtol=1e-13,
    )
    quadratic_form = weights["R2"][2]*weights["sigma2"][2]
    assert quadratic_form == pytest.approx(1.0/6.0, rel=1e-13)
    expected_lever = weights["R2"]*weights["sigma2"]/steps**2
    np.testing.assert_allclose(
        weights["lever"],
        expected_lever,
        rtol=1e-15,
    )

    # the o column alone
    result = predict_fom_noise(
        F=TOY_F,
        i=0,
        j=1,
        a=[
            0.0,
            0.0,
            0.6,
        ],
    )
    assert result["dlnFoM"] == pytest.approx(0.05, rel=1e-13)
    np.testing.assert_allclose(
        result["terms"],
        [
            0.0,
            0.0,
            0.1,
        ],
        rtol=1e-13,
        atol=1e-15,
    )
    assert result["ratio"] == pytest.approx(np.sqrt(6.5/6.0), rel=1e-13)
    assert 1.041 == round(result["ratio"], 3)

    # noise on the pair's own columns: the exact determinant of
    # F + diag(a_w0, a_wa, 0) by cofactor expansion,
    # det F' = 18 + 11 a_w0 + 14 a_wa + 3 a_w0 a_wa, against the two
    # rounded reference values worked out by hand in the note
    cases = (
        (
            0.5,
            0.3,
            1.251,
            0.269,
        ),
        (
            0.05,
            0.05,
            1.034,
            0.035,
        ),
    )
    for (
        a_w0,
        a_wa,
        exact_rounded,
        first_order_rounded,
    ) in cases:
        result = predict_fom_noise(
            F=TOY_F,
            i=0,
            j=1,
            a=[
                a_w0,
                a_wa,
                0.0,
            ],
        )
        determinant_ratio = (18.0 + 11.0*a_w0 + 14.0*a_wa
                             + 3.0*a_w0*a_wa)/18.0
        assert result["ratio"] == pytest.approx(np.sqrt(determinant_ratio),
                                                rel=1e-13)
        assert round(result["ratio"], 3) == exact_rounded
        assert round(result["dlnFoM"], 3) == first_order_rounded
    print(
        f"\n  toy: R_o^2 = {weights['R2'][2]:.6f}, "
        f"first order 0.05 against exact ratio "
        f"{np.sqrt(6.5/6.0):.4f}",
    )


def test_first_order_agrees_with_exact_ratio_at_small_a():
    """The first order and the exact ratio differ at second order in a.

    A random positive-definite 6x6 F, the pair (0, 1), and additions
    a_j = s u_j / sigma_j^2 with fixed positive u_j, so every term
    a_j sigma_j^2 is of order s. Then ln(ratio) - dlnFoM = O(s^2): the
    difference falls a hundredfold per tenfold step in s.
    """
    # seed 11 only fixes the random matrix and directions
    rng = np.random.default_rng(seed=11)
    factor = rng.standard_normal(size=(6, 6))
    fisher = factor @ factor.T + 0.5*np.eye(6)
    directions = rng.uniform(
        low=0.5,
        high=1.5,
        size=6,
    )
    sigma2 = np.diag(np.linalg.inv(fisher))
    differences = []
    for scale in (
        1e-2,
        1e-3,
        1e-4,
    ):
        additions = scale*directions/sigma2
        result = predict_fom_noise(
            F=fisher,
            i=0,
            j=1,
            a=additions,
        )
        exact = np.log(result["ratio"])
        differences.append(abs(exact - result["dlnFoM"]))
        # the first order itself is of order s
        assert 0.1*scale < result["dlnFoM"] < 10.0*scale
    for k in range(len(differences) - 1):
        reduction = differences[k + 1]/differences[k]
        assert 0.0095 < reduction < 0.0105, (
            f"|ln ratio - dlnFoM| fell by {reduction} for a tenfold "
            "smaller a; second order predicts 0.01")
    print(
        f"\n  |ln ratio - dlnFoM| at s = 1e-2, 1e-3, 1e-4: "
        f"{differences[0]:.3e}, {differences[1]:.3e}, {differences[2]:.3e}",
    )


def test_noise_estimate_recovers_sigma0():
    """get_stencil_noise recovers the planted noise size, on average.

    The squared estimate sigma^2 = |L^-1 Delta4 m|^2/70 has the mean
    sigma0^2 for independent noise of whitened size sigma0, as long as
    the smooth part of the fourth difference, eps^4 m'''', is
    negligible; the test first checks that the noise-free estimate is
    below 2% of sigma0 = 1e-2 (a share below 4e-4 of sigma^2). Over 400
    seeds the mean of sigma^2/sigma0^2 must then be 1 within five
    standard errors; the standard error is about
    sqrt(2/N_DATA)/sqrt(400) = 0.5%.
    """

    # A smooth model gives a known derivative before random noise is added.
    coefficients = smooth_model_coefficients()
    (
        _,
        inverse_covariance,
        cholesky,
    ) = synthetic_covariance()

    # Fix the noise amplitude and independent seeds for a reproducible estimate.
    sigma0 = 1e-2
    n_seeds = 400
    smooth = NoisyModel(
        sigma0=0.0,
        cholesky=cholesky,
        coefficients=coefficients,
    )

    # Estimate each parameter's noise over the same seed bank.
    for index in range(len(FIDUCIAL)):
        smooth_result = get_stencil_noise(
            smooth.dv,
            index=index,
            h=STEP,
            CV=FIDUCIAL,
            AccuracyBoost=1.0,
            invcov=inverse_covariance,
        )
        assert smooth_result["sigma"] < 0.02*sigma0

        # Random realizations estimate noise variance after the smooth baseline check.
        ratios = np.zeros(n_seeds)
        for seed in range(n_seeds):
            model = NoisyModel(
                sigma0=sigma0,
                cholesky=cholesky,
                coefficients=coefficients,
                seed=seed,
            )

            # Use a fresh seeded model for each independent noise draw.
            result = get_stencil_noise(
                model.dv,
                index=index,
                h=STEP,
                CV=FIDUCIAL,
                AccuracyBoost=1.0,
                invcov=inverse_covariance,
            )
            ratios[seed] = (result["sigma"]/sigma0)**2

        # Compare the mean squared ratio with its sampling uncertainty.
        mean = np.mean(ratios)
        standard_error = np.std(ratios, ddof=1)/np.sqrt(n_seeds)
        assert abs(mean - 1.0) < 5.0*standard_error, (
            f"parameter {index}: <sigma^2>/sigma0^2 = {mean} +- "
            f"{standard_error}; it must be 1")
        print(
            f"\n  parameter {index}: <sigma^2>/sigma0^2 = {mean:.4f} "
            f"+- {standard_error:.4f}",
        )


def test_smooth_vector_gives_eps4_noise():
    """A noise-free smooth vector gives sigma = eps^4 |m''''|/sqrt(70).

    Along p_0 the model is A exp(c p_0) plus terms linear in p_0, so its
    fourth derivative is m'''' = A c^4 exp(c p_0) and
        Delta4 m = eps^4 m'''' + (eps^6/6) m'''''' + ...
    The estimate must equal eps^4 sqrt(m''''^T C^-1 m'''')/sqrt(70) up
    to the relative correction of order eps^2 c^2 (about 1e-5 here),
    and halving the step must divide it by 16.
    """

    # Known smooth coefficients isolate the fourth-order truncation term.
    coefficients = smooth_model_coefficients()
    (
        _,
        inverse_covariance,
        cholesky,
    ) = synthetic_covariance()
    model = NoisyModel(
        sigma0=0.0,
        cholesky=cholesky,
        coefficients=coefficients,
    )

    # Halving the step should reduce this truncation noise by a factor of sixteen.
    estimates = []
    for step in (STEP, 0.5*STEP):
        result = get_stencil_noise(
            model.dv,
            index=0,
            h=step,
            CV=FIDUCIAL,
            AccuracyBoost=1.0,
            invcov=inverse_covariance,
        )

        # The analytic fourth derivative predicts the stencil truncation scale.
        eps = step*FIDUCIAL[0]
        fourth_derivative = (coefficients["A"]*coefficients["c"]**4
                             *np.exp(coefficients["c"]*FIDUCIAL[0]))
        whitened_length = np.sqrt(
            fourth_derivative @ inverse_covariance
                                  @ fourth_derivative,
        )
        expected = eps**4*whitened_length/np.sqrt(70.0)
        assert result["sigma"] == pytest.approx(expected, rel=1e-3)
        estimates.append(result["sigma"])

    # The ratio tests fourth-order scaling without needing an absolute threshold.
    assert estimates[0]/estimates[1] == pytest.approx(16.0, rel=1e-3)
    print(
        f"\n  smooth vector: sigma = {estimates[0]:.3e} at h = {STEP}, "
        f"ratio {estimates[0]/estimates[1]:.4f} for half the step",
    )


def test_derivative_equals_get_ddv():
    """The returned derivative is get_ddv's, bit for bit, on all branches.

    With a deterministic noisy model (same parameters, same vector), the
    four off-center evaluations of get_stencil_noise and get_ddv see
    the same vectors, and the same arithmetic must give the same
    derivative exactly: for a positive fiducial (relative step), a zero
    fiducial (absolute step) and a negative one. The call makes five
    evaluations, forwards AccuracyBoost to each, returns eps = h |p0|
    (or h) and leaves CV unchanged.
    """

    # The analytic derivative supplies a reference for each finite-difference column.
    coefficients = smooth_model_coefficients()
    (
        _,
        inverse_covariance,
        cholesky,
    ) = synthetic_covariance()
    expected_eps = (
        STEP*0.3,
        STEP,
        STEP*0.9,
    )

    # Check each parameter separately so one accurate column cannot hide another.
    for index in range(len(FIDUCIAL)):
        model = NoisyModel(
            sigma0=1e-3,
            cholesky=cholesky,
            coefficients=coefficients,
            deterministic=True,
        )
        fiducial = FIDUCIAL.copy()

        # The test passes a copy so the stencil routine cannot alter the fiducial input.
        result = get_stencil_noise(
            model.dv,
            index=index,
            h=STEP,
            CV=fiducial,
            AccuracyBoost=2.5,
            invcov=inverse_covariance,
        )
        assert 5 == model.calls
        assert model.boosts == [2.5]*5
        np.testing.assert_array_equal(fiducial, FIDUCIAL)

        # Compare the returned derivative with the dedicated derivative routine.
        reference = get_ddv(
            model.dv,
            index=index,
            h=STEP,
            CV=FIDUCIAL,
            AccuracyBoost=2.5,
        )
        np.testing.assert_array_equal(result["ddv"], reference)
        assert result["eps"] == pytest.approx(expected_eps[index], rel=1e-15)
        expected_a = (130.0/144.0)*(result["sigma"]/result["eps"])**2
        assert result["a"] == pytest.approx(expected_a, rel=1e-15)


def test_mean_spurious_prior():
    """Noisy columns raise the diagonal of F by a = (130/144) sigma0^2/eps^2.

    Over 1000 seeds, the Fisher matrix of the three noisy five-point
    columns, F = D^T C^-1 D, is compared with the one of the noise-free
    columns (the same stencil on the smooth model, so the eps^4
    truncation cancels). On average the diagonal entry j exceeds the
    noise-free one by a_j = <e_j^T C^-1 e_j> = (130/144) sigma0^2/eps_j^2,
    the 130 = 1 + 64 + 64 + 1 of the squared stencil weights, and the
    off-diagonal entries are unchanged. sigma0 is chosen so that every
    a_j is at least F_jj: the zero-mean cross term 2 d_j^T C^-1 e_j then
    scatters by at most 2/sqrt(N_DATA) of a_j per seed. The mean of
    the a returned by get_stencil_noise (from the estimated sigma) must
    match as well. Five standard errors stay below the 10% gap between
    130/144 and 1, so the check tells the two apart.
    """
    coefficients = smooth_model_coefficients()
    (
        _,
        inverse_covariance,
        cholesky,
    ) = synthetic_covariance()
    smooth = NoisyModel(
        sigma0=0.0,
        cholesky=cholesky,
        coefficients=coefficients,
    )
    n_params = len(FIDUCIAL)
    columns = []
    for index in range(n_params):
        columns.append(
            get_ddv(
                smooth.dv,
                index=index,
                h=STEP,
                CV=FIDUCIAL,
                AccuracyBoost=1.0,
            ),
        )
    derivatives_smooth = np.column_stack(columns)
    fisher_smooth = derivatives_smooth.T @ inverse_covariance @ derivatives_smooth
    eps = np.array([
        STEP*0.3,
        STEP,
        STEP*0.9,
    ])
    # the smallest sigma0 with a_j >= F_jj for every column
    sigma0 = np.max(np.sqrt(np.diag(fisher_smooth)*144.0/130.0)*eps)
    expected_a = (130.0/144.0)*sigma0**2/eps**2

    n_seeds = 1000
    excess = np.zeros((
        n_seeds,
        n_params,
        n_params,
    ))
    estimated_a = np.zeros((n_seeds, n_params))
    for seed in range(n_seeds):
        model = NoisyModel(
            sigma0=sigma0,
            cholesky=cholesky,
            coefficients=coefficients,
            seed=seed,
        )
        columns = []
        for index in range(n_params):
            result = get_stencil_noise(
                model.dv,
                index=index,
                h=STEP,
                CV=FIDUCIAL,
                AccuracyBoost=1.0,
                invcov=inverse_covariance,
            )
            columns.append(result["ddv"])
            estimated_a[seed, index] = result["a"]
        derivatives = np.column_stack(columns)
        fisher = derivatives.T @ inverse_covariance @ derivatives
        excess[seed] = fisher - fisher_smooth

    for index in range(n_params):
        diagonal = excess[:, index, index]/expected_a[index]
        mean = np.mean(diagonal)
        standard_error = np.std(diagonal, ddof=1)/np.sqrt(n_seeds)
        assert 5.0*standard_error < 1.0 - 130.0/144.0
        assert abs(mean - 1.0) < 5.0*standard_error, (
            f"column {index}: <F_jj - F_jj,true>/a_j = {mean} +- "
            f"{standard_error}; it must be 1")
        estimate = estimated_a[:, index]/expected_a[index]
        estimate_error = np.std(estimate, ddof=1)/np.sqrt(n_seeds)
        assert abs(np.mean(estimate) - 1.0) < 5.0*estimate_error
        print(
            f"\n  column {index}: <F_jj - F_jj,true>/a_j = {mean:.4f} "
            f"+- {standard_error:.4f}; <a_estimated>/a_j = "
            f"{np.mean(estimate):.4f} +- {estimate_error:.4f}",
        )
    # off the diagonal: zero on average, in units of the geometric mean
    # of the two diagonal additions
    for row in range(n_params):
        for col in range(row + 1, n_params):
            scale = np.sqrt(expected_a[row]*expected_a[col])
            off_diagonal = excess[:, row, col]/scale
            standard_error = np.std(off_diagonal, ddof=1)/np.sqrt(n_seeds)
            assert abs(np.mean(off_diagonal)) < 5.0*standard_error


def test_input_validation():
    """Each malformed input stops with one ValueError naming the problem."""
    coefficients = smooth_model_coefficients()
    (
        _,
        inverse_covariance,
        cholesky,
    ) = synthetic_covariance()
    model = NoisyModel(
        sigma0=0.0,
        cholesky=cholesky,
        coefficients=coefficients,
    )
    bad_stencil_calls = (
        ({"CV": None, "invcov": inverse_covariance}, "CV is None"),
        ({"CV": np.ones((3, 1)), "invcov": inverse_covariance}, "1D array"),
        ({"CV": [
            0.3,
            np.nan,
            1.0,
        ], "invcov": inverse_covariance},
         "nonfinite"),
        ({
            "CV": FIDUCIAL,
            "invcov": inverse_covariance,
            "index": 1.0,
        },
         "not an integer"),
        ({
            "CV": FIDUCIAL,
            "invcov": inverse_covariance,
            "index": 3,
        },
         "outside CV"),
        ({
            "CV": FIDUCIAL,
            "invcov": inverse_covariance,
            "h": "0.02",
        },
         "not a number"),
        ({
            "CV": FIDUCIAL,
            "invcov": inverse_covariance,
            "h": 0.0,
        },
         "finite and > 0"),
        ({"CV": FIDUCIAL, "invcov": None}, "invcov is None"),
        ({"CV": FIDUCIAL, "invcov": np.ones((N_DATA, 3))}, "square"),
        ({"CV": FIDUCIAL, "invcov": np.eye(N_DATA + 1)}, "dv returned shape"),
        ({"CV": FIDUCIAL, "invcov": -np.eye(N_DATA)},
         "not positive semi-definite"),
    )
    for arguments, message in bad_stencil_calls:
        with pytest.raises(ValueError, match=message):
            get_stencil_noise(model.dv, **arguments)

    bad_weight_calls = (
        ({
            "F": np.ones((3, 2)),
            "i": 0,
            "j": 1,
        }, "square"),
        ({
            "F": np.full((3, 3), np.inf),
            "i": 0,
            "j": 1,
        }, "nonfinite"),
        ({
            "F": TOY_F,
            "i": 0.0,
            "j": 1,
        }, "not an"),
        ({
            "F": TOY_F,
            "i": 0,
            "j": 3,
        }, "outside F"),
        ({
            "F": TOY_F,
            "i": 1,
            "j": 1,
        }, "two different"),
        ({
            "F": -TOY_F,
            "i": 0,
            "j": 1,
        }, "not positive definite"),
        ({
            "F": TOY_F,
            "i": 0,
            "j": 1,
            "eps": [0.1, 0.2],
        }, "one step"),
        ({
            "F": TOY_F,
            "i": 0,
            "j": 1,
            "eps": [
                0.1,
                0.0,
                0.3,
            ],
        },
         "finite and > 0"),
    )
    for arguments, message in bad_weight_calls:
        with pytest.raises(ValueError, match=message):
            get_fom_noise_weights(**arguments)

    bad_additions = (
        ([0.1, 0.2], "one addition per column"),
        ([
            0.1,
            np.nan,
            0.3,
        ], "nonfinite"),
        ([
            0.1,
            -0.2,
            0.3,
        ], "negative"),
    )
    for additions, message in bad_additions:
        with pytest.raises(ValueError, match=message):
            predict_fom_noise(
                F=TOY_F,
                i=0,
                j=1,
                a=additions,
            )

    # zero additions leave the FoM unchanged, exactly
    result = predict_fom_noise(
        F=TOY_F,
        i=0,
        j=1,
        a=np.zeros(3),
    )
    assert 0.0 == result["dlnFoM"]
    assert 1.0 == result["ratio"]
    assert get_FoM(
        0,
        1,
        TOY_F,
    ) == pytest.approx(np.sqrt(6.0), rel=1e-13)


@pytest.mark.parametrize("real_space", [False, True])
def test_exact_shear_calibration_matches_five_point(real_space):
    """Auto/cross pairs and masked rows agree with independent stencils.

    The toy cosmic-shear vector has two source bins, so three pairs
    (0,0), (0,1), (1,1), with two angular bins each (and xi+ and xi-
    blocks in real space), followed by three zero rows of other probes.
    Each pair is a fixed number times (1 + m_i)(1 + m_j). That is a
    quadratic in m, so the five-point stencil is exact up to rounding at
    any step; the two steps 0.01 and 0.005 and the 1e-12 tolerance
    therefore test the algebra, not a step choice. One entry is zero, as
    a masked row is, and must stay zero.
    """
    from cosmolike_notebook_utils.fisher import shear_calibration_derivatives

    calibration = np.array([0.03, -0.02])
    nrows = 12 if real_space else 6
    baseline = np.arange(1.0, nrows + 1.0)
    baseline[1] = 0.0  # One masked angular entry must stay zero.

    def prediction(values):
        """Return the toy data vector: the baseline scaled by the two calibrations."""
        # Two angular entries for each of (0,0), (0,1), (1,1).
        factors = np.repeat(
            [
                (1 + values[0])**2,
                (1 + values[0])*(1 + values[1]),
                (1 + values[1])**2,
            ],
            2,
        )
        if real_space:
            factors = np.tile(factors, 2)  # Separate xi+ and xi- blocks.
        return np.r_[baseline*factors, np.zeros(3)]

    exact = shear_calibration_derivatives(
        vector=prediction(calibration),
        calibration=calibration,
        nangular=2,
        real_space=real_space,
    )
    for index in range(2):
        for step in (0.01, 0.005):
            direction = np.eye(2)[index]*step
            numerical = (-prediction(calibration + 2*direction)
                         + 8*prediction(calibration + direction)
                         - 8*prediction(calibration - direction)
                         + prediction(calibration - 2*direction))/(12*step)
            np.testing.assert_allclose(
                exact[:, index],
                numerical,
                rtol=1.e-12,
                atol=1.e-12,
            )


def test_exact_shear_calibration_refuses_other_active_probes():
    """A calibration formula for shear alone must not zero a ggl derivative.

    The formula is only valid when every nonzero row is cosmic shear.
    A vector with nonzero rows after the shear block (for example
    galaxy-galaxy lensing in 3x2pt) must raise "shear-only" instead of
    returning derivatives that are zero on those rows. A calibration
    m = -1 makes 1 + m = 0, a division by zero, and must also raise.
    """
    from cosmolike_notebook_utils.fisher import shear_calibration_derivatives

    with pytest.raises(ValueError, match="shear-only"):
        shear_calibration_derivatives(
            vector=np.ones(4),
            calibration=[0.0],
            nangular=1,
        )
    with pytest.raises(ValueError, match="nonzero 1.m"):
        shear_calibration_derivatives(
            vector=np.zeros(2),
            calibration=[-1.0],
            nangular=1,
        )


def test_bounded_fisher_gaussian_proposal_matches_truncated_normal(tmp_path):
    """All bounds apply to a joint Gaussian, including nuisance bounds.

    A diagonal Fisher matrix diag(100, 4) is a Gaussian with standard
    deviations 0.1 and 0.5. The bounds cut it at +-1 and +-3 standard
    deviations, so each marginal variance must equal the textbook
    variance of a truncated normal (formula below). The 0.4% tolerance
    leaves room for the sampling error of the 2^14 Sobol points per
    scramble. Every accepted sample must lie inside the bounds.
    """
    from scipy.stats import norm
    from shared_test_units import sample_matter_emulator_fisher

    np.savez(
        tmp_path / "fisher.npz",
        names=["As_1e9", "nuisance"],
        center=[2.0, 0.0],
        lower=[1.9, -1.5],
        upper=[2.1, 1.5],
        fisher_fine=np.diag([100.0, 4.0]),
        fisher_coarse=np.diag([100.0, 4.0]),
    )
    result = sample_matter_emulator_fisher(tmp_path, sample_power=14)
    # For a standard Gaussian truncated symmetrically at +/-a,
    # Var = 1 - 2*a*phi(a)/(2*Phi(a)-1), from integrating x^2 phi(x).
    limits = np.array([1.0, 3.0])
    expected = np.array([0.01, 0.25]) * (
        1 - 2*limits*norm.pdf(limits)/(2*norm.cdf(limits)-1))
    np.testing.assert_allclose(
        np.diag(result["covariance"]),
        expected,
        rtol=0.004,
    )
    with np.load(tmp_path / "bounded_samples.npz") as saved:
        assert "joint Gaussian" == str(saved["proposal"])
        values = saved["values"][0 < saved["weights"]]
        assert np.all((values >= saved["lower"]) & (values <= saved["upper"]))


def test_bounded_fisher_keeps_uniform_null_direction(tmp_path):
    """A proper flat prior remains available when no full Gaussian exists.

    The second parameter has zero Fisher information, so the Fisher
    matrix has no inverse. Its flat prior on [-2, 2] still bounds it,
    and the sampler must integrate it uniformly: the variance of a
    uniform distribution of width 4 is 4^2/12 = 4/3.
    """
    # A flat Fisher direction must retain its uniform proposal after bounding.
    from shared_test_units import sample_matter_emulator_fisher

    np.savez(
        tmp_path / "fisher.npz",
        names=["As_1e9", "nuisance"],
        center=[2.0, 0.0],
        lower=[1.0, -2.0],
        upper=[3.0, 2.0],
        fisher_fine=np.diag([100.0, 0.0]),
        fisher_coarse=np.diag([100.0, 0.0]),
    )
    result = sample_matter_emulator_fisher(tmp_path, sample_power=14)
    np.testing.assert_allclose(
        result["covariance"][1, 1],
        4.0/3.0,
        rtol=0.005,
    )
    with np.load(tmp_path / "bounded_samples.npz") as saved:
        assert "uniform and conditional Gaussian" == str(saved["proposal"])


def test_bounded_fisher_gaussian_keeps_coupled_amplitude_cut(tmp_path):
    """The Gaussian proposal must retain a coupled amplitude/bias prior.

    The cut (A/2)(b/1)^2 <= 1 couples the amplitude A (As_1e9) and the
    bias b, the form of the amplitude cuts of the 3x2pt benchmarks. No
    accepted sample may cross it, and more than 1000 samples must
    survive, so the cut trims the Gaussian instead of emptying it.
    """
    # Apply the amplitude cut to the joint draw, since independent bounds miss the coupling.
    from shared_test_units import sample_matter_emulator_fisher

    np.savez(
        tmp_path / "fisher.npz",
        names=["As_1e9", "bias"],
        center=[2.0, 1.0],
        lower=[1.0, 0.5],
        upper=[3.0, 1.5],
        fisher_fine=np.diag([100.0, 100.0]),
        fisher_coarse=np.diag([100.0, 100.0]),
        amplitude_bias_cut_parameters=[["As_1e9", "bias"]],
        amplitude_bias_cut_scales=[[
            2.0,
            1.0,
            1.0,
        ]],
    )
    result = sample_matter_emulator_fisher(tmp_path, sample_power=13)
    values = result["values"][0 < result["weights"]]
    assert np.all(1.0 >= (values[:, 0]/2.0)*values[:, 1]**2)
    assert 1000 < len(values)
