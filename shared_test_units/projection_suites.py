"""Projection checks for photo-z, non-Limber spectra, scale cuts and pair quadrature.

How to read this module
-----------------------
Start with the test-class factories that accept a project's
cocoa_test_utils module; each returns checks bound to that survey's data
vector. Read the photo-z, non-Limber, scale-cut and pair-quadrature groups
as separate physical questions. For the numerical integration selection,
follow native_integration_suite in native_integration.py; this module also
re-exports its names for project scripts. Skip the re-export list and
worker-launch helpers on a first reading. Native means compiled CosmoLike.

A projection turns the three-dimensional matter and galaxy power into
the observed angular statistics: each tomographic bin's redshift
distribution weights the line-of-sight integral that produces the
angular spectra and correlation functions. The factories in this
module build the test classes that compare projection choices on one
survey: photo-z convention changes, the non-Limber calculation of the
clustering spectra (where the Limber approximation fails at low
multipoles) and its early-exit tolerances, the low-rank (SVD)
alternative to the FKEM non-Limber route, scale cuts in real and
Fourier space, and the quadrature over angular-bin pairs. Each factory
follows the pattern of suites.py: it takes the project's
cocoa_test_utils module and returns a ready test class.
"""

import os
import re
import unittest

from .worker_process import run_worker
from .common import TIMING_OMP_THREADS

# Survey tests import both families from projection_suites. Keep the
# integration controls and helpers available here, including the private
# names used by project scripts. The integration module stands on its own.
from .native_integration import (
    _interface,
    _native_space,
    NATIVE_KEYS,
    NATIVE_6X2PT_KEYS,
    NATIVE_REFERENCE,
    NATIVE_CANDIDATES,
    NATIVE_EXTENDED_CANDIDATES,
    NATIVE_EXTENDED_REFERENCE,
    NATIVE_EXTENDED_FINER,
    NATIVE_SCAN_FLAG,
    NATIVE_SHEAR_NODES,
    NATIVE_GGL_NODES,
    NATIVE_CLUSTERING_NODES,
    NATIVE_TIMING_THREADS,
    NATIVE_NONLIMBER_KEYS,
    NATIVE_SVD_KEYS,
    NATIVE_CLASS_YAMLS,
    _check_fixed_physics,
    _family_point,
    _check_power_grids,
    _check_native_threads,
    _open_tatt_coefficients,
    _native_trial_info,
    _native_reference_key,
    _checked_native_entry,
    _focused_native_rows,
    _collect_focused_native_rows,
    _focused_native_trial,
    _stored_native_trial,
    _native_point_settings,
    _native_trial,
    _shipped_setting,
    _native_time_note,
    _write_family_table,
    _native_distances,
    _native_setting_text,
    _native_summary_score,
    _native_node_counts,
    _native_selection_order,
    _native_mcmc_floor,
    _class_yaml_values,
    _native_at_least_floor,
    _native_postprocessing_choice,
    _native_array_digest,
    _native_trial_jobs,
    _merge_native_parts,
    _native_mpi_trials,
    _collect_native_mpi_trials,
    _native_scan_finer_store,
    _print_native_candidates,
    _print_native_broad_summary,
    native_integration_suite,
    _focused_native_inputs,
    _native_mcmc_controls,
    _focused_native_table_inputs,
    _focused_table_label,
    check_focused_native_accuracy,
    FOCUSED_NATIVE_SELECTION_PREFIX,
    _first_passing_in_order,
    read_focused_native_selection,
    _print_focused_native_summary,
    select_focused_native_setting,
    _choose_focused_native,
    _cheapest_native_setting,
    search_native_integration_cost,
)


def _make_evaluate_model(
    evaluate_inputs,  # inputs needed to initialize the Evaluate configuration
    example,  # configuration name passed through to the caller
    tatt,  # select the TATT variant when the test supplies two IA models
):
    """Build a single-survey model from the input and point of an Evaluate test.

    Arguments:
      evaluate_inputs = callable accepting example and tatt keyword arguments and
                        returning a Cobaya configuration and its point.
      example         = configuration name passed through to the caller.
      tatt            = select the TATT variant when the test supplies two IA models.

    Returns:
      The Cobaya model, its likelihood name and a sampled-parameter dictionary
      in the order resolved by Cobaya. The caller closes the model.
    """
    # Keep only sampled coordinates when evaluating a model with fixed parameters.
    from .common import make_model

    info, point = evaluate_inputs(example=example, tatt=tatt)
    likelihood_name, = info["likelihood"]
    model = make_model(info=info)
    try:
        sampled = {name: point[name] for name in model.parameterization.sampled_params()}
    except KeyError:
        model.close()
        raise
    return (
        model,
        likelihood_name,
        sampled,
    )


def _masked_vector_fn(
    u,  # the project's cocoa_test_utils module
    ci,  # the imported interface module
):
    """The masked theory-vector getter matching _native_space.

    compute_data_vector_masked returns the theory vector of the
    state the last evaluation left in cosmolike. On a dual-space
    interface that name keeps the real-space layout and indexes out
    of bounds when the loaded dataset holds Fourier band powers, so
    the Fourier twin must be read instead.

    A Fourier project may append a gg-cross block after the three
    probe blocks; the plain Fourier getter leaves those entries
    zero, so the extended getter is the vector the likelihood
    scores. The choice is made at call time, because the cross-pair
    list is installed by the first model build, after this function
    is bound.

    Arguments:
      u  = the project's cocoa_test_utils module.
      ci = the imported interface module.

    Returns:
      a zero-argument callable returning the masked theory vector.
    """
    def masked_vector():
        """Return the masked theory vector for the loaded data space."""
        if ("fourier" == _native_space(u, ci)
                and hasattr(ci, "compute_data_vector_fourier_masked")):
            if 0 < _ggx_len(ci):
                return ci.compute_data_vector_fourier_gg_cross_masked()
            return ci.compute_data_vector_fourier_masked()
        return ci.compute_data_vector_masked()
    return masked_vector


def _ggx_len(ci):
    """The appended gg-cross block's entry count (0 when absent).

    Interfaces with an extended [EE | gs | gg | gg-cross] Fourier
    layout expose the four block sizes; the fourth stays zero until
    the likelihood installs its cross-pair list.

    Arguments:
      ci = the imported interface module.

    Returns:
      the number of appended gg-cross entries.
    """
    if hasattr(ci, "compute_data_vector_fourier_with_gg_cross_sizes"):
        return int(
            ci.compute_data_vector_fourier_with_gg_cross_sizes()[3])
    return 0


def _ggl_excluded(like):
    """The excluded (lens, source) ggl pairs as a set of tuples.

    The likelihood yaml accepts a list of pairs or the string "all"
    (a clustering-only likelihood drops every pair).

    Arguments:
      like = the likelihood object.

    Returns:
      {(lens bin, source bin), ...} of the excluded pairs.
    """
    raw = getattr(
        like,
        "ggl_exclude",
        None,
    )
    if isinstance(raw, str):
        excluded = set()
        for lens_bin in range(int(like.lens_ntomo)):
            for source_bin in range(int(like.source_ntomo)):
                excluded.add((lens_bin, source_bin))
        return excluded
    return {(int(a), int(b)) for a, b in (raw or [])}


def _fourier_nlen(like):
    """The entries per spectrum of a Fourier data vector.

    Fourier likelihoods carry the multipole count under one of two
    names: an n_cl dataset key (ncl), or an explicit list of band
    centers (band_ells).

    Arguments:
      like = the likelihood object.

    Returns:
      the number of multipole entries per spectrum.
    """
    if hasattr(like, "ncl"):
        return int(like.ncl)
    return len(like.band_ells)


# ---- the interface-level families (in-process cache checks) -----------------

# The photo-z convention sweep is built inside the factory from the
# project's default pair (interp_default, zmid_default): the default,
# each alternative stage-1 interpolant, the other z-column reading,
# and the default again (the round trip).


def photoz_conventions_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    example="example1",  # the key of u.EXAMPLES the sweep evaluates
    interp_default=0,  # the project's photoz_interpolation_type default
    zmid_default=0,  # the project's photoz_zmid_convention default
    zmid_floor=1.0e-2,  # the dead-flag floor of the z-reading flip
    own_process_file=None,  # optional worker script for incompatible native data sets
    write_record=True,  # whether this survey stores the sweep result
):
    """Build the runtime photo-z convention sweep class.

    The likelihood exposes two runtime knobs that control how the
    n(z) table files are turned into the smooth distributions the
    Limber integrals consume: photoz_interpolation_type (the stage-1
    interpolant) and photoz_zmid_convention (how the z column of the
    n(z) file is read). The class evaluates the frozen fiducial of the
    bound example under the five settings of its sweep in one process, measures
    each alternative's delta chi2 = delta^T C^-1 delta against the
    default vector, and asserts the dead-flag floors, the frozen
    reference, and the bitwise round trip back to the default.
    Running everything in one process is the point: the n(z) caches
    inside the compiled interface must notice a runtime flag change
    and rebuild.

    Arguments:
      u              = the project's cocoa_test_utils module.
      name           = the class name to build (assigned by the caller to the same
                       module-level name, so test ids do not change).
      example        = the key of u.EXAMPLES the sweep evaluates.
      interp_default = the project's photoz_interpolation_type default (0 cubic spline, 1
                       linear, 2+ Steffen).
      zmid_default   = the project's photoz_zmid_convention default (0: the z column holds
                       left bin edges, 1: it holds the sample points). The frozen
                       references carry the project defaults, so the sweep's baseline must
                       sit there, not at a universal (0, 0).
      zmid_floor     = the dead-flag floor of the z-reading flip. The flip shifts every
                       distribution by half a histogram cell, which moves chi2 by about
                       0.01-0.05 on narrow bins but less on wide ones (about 1e-3 on Delta
                       z = 0.2 bins); a dead flag gives exactly zero, so any floor far
                       above numerical noise (1e-8) detects it.

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    # The sweep: the default pair, the two alternative stage-1
    # interpolants at the default z reading, the other z reading at
    # the default interpolant, and the default pair again (the round
    # trip).
    interp_names = {
        0: "cspline",
        1: "linear",
        2: "steffen",
    }
    zmid_names = {0: "Z_LOW", 1: "Z_MID"}
    default_tag = (f"{interp_names[interp_default]}/"
                   f"{zmid_names[zmid_default]} (default)")
    alternatives = [
        (
            interp_names[i],
            i,
            zmid_default,
        )
        for i in sorted(interp_names)
        if i != interp_default
    ]
    alternatives.append((
        zmid_names[1 - zmid_default],
        interp_default,
        1 - zmid_default,
    ))
    settings = (
        (
            default_tag,
            interp_default,
            zmid_default,
        ),
        *alternatives,
        (
            "default again (round trip)",
            interp_default,
            zmid_default,
        ),
    )
    # The alternatives must be seen (an n(z) cache that failed to
    # rebuild would give exactly zero); the floors are orders of
    # magnitude below the measured deltas, so they only catch a dead
    # flag, never normal numerical drift. The z-reading flip shifts
    # every distribution by dz/2, hence its larger floor.
    floors = {
        tag: (zmid_floor if tag in zmid_names.values() else 1.0e-8)
        for (
            tag,
            _,
            _,
        ) in alternatives
    }

    def run_in_own_process(method):
        """Run the sweep in its project script when process isolation is needed."""
        if own_process_file is None:
            return method
        return u.own_process(own_process_file)(method)

    class TestPhotozConventions(unittest.TestCase):
        """The five-setting sweep, sharing one frozen-state verification."""

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR, verify the frozen state, load the references."""
            u.require_cocoa_environment()
            u.verify_frozen()
            cls.reference = u.load_reference()

        @run_in_own_process
        def test_photoz_conventions(self):
            """Every alternative is seen, and the default round trip is exact."""
            import shutil
            import tempfile

            import numpy as np
            ci = _interface(u)

            vectors_dir = tempfile.mkdtemp(prefix="photoz_conventions_")
            # addCleanup registers a call unittest makes after the
            # test, pass or fail: here it removes the temporary folder
            self.addCleanup(
                shutil.rmtree,
                vectors_dir,
                ignore_errors=True,
            )

            results = {}
            icov = None
            for (
                tag,
                interp,
                zmid,
            ) in settings:
                print(f"  building model ({example}, NLA, {tag}) ...",
                      flush=True)
                info = u.load_frozen_info(example, tatt=False)
                likelihood_block = info["likelihood"][
                    u.EXAMPLES[example]["likelihood"]
                ]
                likelihood_block["photoz_interpolation_type"] = interp
                likelihood_block["photoz_zmid_convention"] = zmid
                vector_path = os.path.join(
                    vectors_dir, f"dv_{interp}_{zmid}.modelvector")
                likelihood_block["print_datavector"] = True
                likelihood_block["print_datavector_file"] = vector_path
                model = u.make_model(info)
                point = u.build_point(
                    model,
                    example,
                    tatt=False,
                )
                chi2 = u.evaluate_chi2(model, point)
                if not os.path.isfile(vector_path):
                    raise RuntimeError(
                        f"print_datavector wrote no file at "
                        f"{vector_path}",
                    )
                results[tag] = (chi2, u._load_datavector(vector_path))
                if icov is None:
                    # all five settings share one dataset (mask,
                    # covariance), so the masked inverse covariance of
                    # the first build serves every comparison
                    icov = np.array(ci.get_inv_cov_masked())

            chi2_default, dv_default = results[settings[0][0]]
            reference_key = f"{example}_nla"

            print(f"\n  chi2 report ({example}, NLA):")
            print(
                f"    default: chi2 = {chi2_default:.6f} "
                f"(frozen reference "
                f"{self.reference[reference_key]:.6f})",
            )
            for (
                tag,
                _,
                _,
            ) in alternatives:
                chi2, dv = results[tag]
                delta = dv - dv_default
                dchi2 = float(delta @ icov @ delta)
                print(
                    f"    {tag:8s}: chi2 = {chi2:.6f}, "
                    f"delta^T C^-1 delta vs default = {dchi2:.6e}",
                )
                self.assertGreater(
                    dchi2,
                    floors[tag],
                    f"{tag}: the flag change was not seen by the n(z) "
                    "cache (delta chi2 at or below the dead-flag "
                    "floor)",
                )

            # the default must agree with the frozen reference within
            # the band the reference tests demand
            self.assertLess(
                abs(chi2_default - self.reference[reference_key]),
                u.CHI2_TOLERANCE,
            )

            # round trip: after all the flips, the default settings
            # must reproduce the first vector identically: the cache
            # rebuilt back to the same state
            _, dv_return = results[settings[-1][0]]
            self.assertTrue(
                np.array_equal(dv_return, dv_default),
                "returning to the default settings changed the default data "
                "vector within its nine printed digits; the n(z) cache did "
                "not rebuild cleanly on the way back",
            )

            if write_record:
                # The record of the printed values, written after every
                # assertion passed: photoz_conventions_<example>.json, in
                # chains/test_records/ or, with --install-records, in
                # tests/data_vector/figures/ (baseline_yamls.record_path)
                import json

                from .baseline_yamls import record_path

                distances = {}
                for (
                    tag,
                    _,
                    _,
                ) in alternatives:
                    delta = results[tag][1] - dv_default
                    distances[tag] = float(delta @ icov @ delta)
                # the project folder name, so the command carries no folder
                # of the machine
                project = os.path.basename(os.path.dirname(os.path.abspath(u.TESTS_DIR)))
                record = {
                    "command": (f"python -m pytest -s -v projects/{project}/tests/data_vector/"
                                f"test_photoz_conventions.py::{name}::test_photoz_conventions"),
                    "example": f"frozen {example}, NLA",
                    "openmp_threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
                    "blas_threads": int(os.environ.get("OPENBLAS_NUM_THREADS", "0")),
                    "frozen_reference_chi2": float(self.reference[reference_key]),
                    "printed_default_chi2": round(float(chi2_default), 6),
                    "delta_chi2": distances,
                    "result": "passed",
                }
                path = record_path(
                    tests_dir=u.TESTS_DIR,
                    name=f"photoz_conventions_{example}.json",
                )
                with open(path, "w") as stream:
                    stream.write(json.dumps(record, indent=2) + "\n")
                print(f"  wrote {path}", flush=True)

    TestPhotozConventions.__name__ = name
    TestPhotozConventions.__qualname__ = name
    return TestPhotozConventions


def nonlimber_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    kind,  # projected observable, clustering or galaxy-galaxy lensing
    measured,  # the delta chi2 measured for this project's frozen fiducial
    default=0,  # the project's adopt_limber_* default (0 non-Limber, 1 Limber)
    rtol=0.05,  # the relative band around `measured`
    floor=1.0e-6,  # the dead-flag floor on the delta chi2
    example="example2",  # the key of u.EXAMPLES the sweep evaluates
):
    """Build one Limber-vs-non-Limber class (clustering or ggl).

    The likelihood key adopt_limber_gg (clustering) or adopt_limber_gs
    (galaxy-galaxy lensing) chooses between the full non-Limber
    projection integral at low multipoles (within the adopted
    modeling prescriptions) and the Limber approximation at every
    multipole. The class
    evaluates the frozen fiducial three times in one process (the
    default, the other setting, the default again) and asserts: the
    delta is seen (dead-flag floor), only the probe's own block
    changes, the round trip reproduces the first vector bitwise, the
    delta chi2 matches the project's measured value to the relative
    band, and the default reproduces the frozen reference (last, so an
    out-of-date snapshot cannot hide the other checks).

    Arguments:
      u        = the project's cocoa_test_utils module.
      name     = the class name to build (assigned by the caller to the same module-level
                 name, so test ids do not change).
      kind     = "gg" (clustering, adopt_limber_gg, the block after cosmic shear and ggl)
                 or "ggl" (galaxy-galaxy lensing, adopt_limber_gs, the block after cosmic
                 shear).
      measured = the delta chi2 measured for this project's frozen fiducial (survey data).
      default  = the project's adopt_limber_* default (0 non-Limber, 1 Limber).
      rtol     = the relative band around `measured`.
      floor    = the dead-flag floor on the delta chi2.
      example  = the key of u.EXAMPLES the sweep evaluates.

    Returns:
      a unittest.TestCase subclass named `name`.
    """
    flag_key = {"gg": "adopt_limber_gg", "ggl": "adopt_limber_gs"}[kind]
    probe = {"gg": "clustering", "ggl": "ggl"}[kind]

    # (report tag, flag value): the default, the other setting, the
    # default again
    names = {0: "non-Limber", 1: "Limber"}
    settings = (
        (f"{names[default]} (default)", default),
        (names[1 - default], 1 - default),
        (f"{names[default]} again (round trip)", default),
    )

    class TestNonLimber(unittest.TestCase):
        """Limber vs non-Limber on the frozen fiducial."""

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR, verify the frozen state, load the references."""
            u.require_cocoa_environment()
            u.verify_frozen()
            cls.reference = u.load_reference()

        def _run_sweep(self):
            """Evaluate the three settings and assert the five checks."""
            import time

            import numpy as np
            ci = _interface(u)
            masked_vector = _masked_vector_fn(u, ci)

            reference_key = f"{example}_nla"
            vectors = {}
            chi2s = {}
            icov = None
            sizes = None
            nlen = None
            pairs = None
            for tag, flag in settings:
                print(f"  building model ({example}, NLA, {tag}) ...",
                      flush=True)
                info = u.load_frozen_info(example, tatt=False)
                lk_name = u.EXAMPLES[example]["likelihood"]
                info["likelihood"][lk_name][flag_key] = flag
                model = u.make_model(info)
                point = u.build_point(
                    model,
                    example,
                    tatt=False,
                )
                start = time.perf_counter()
                chi2s[tag] = u.evaluate_chi2(model, point)
                elapsed = time.perf_counter() - start
                print(
                    f"    chi2 = {chi2s[tag]:.6f}  ({elapsed:.1f} s, "
                    "first evaluation of the model)",
                    flush=True,
                )
                # full-precision model vector (the printed one keeps
                # 9 digits)
                vectors[tag] = np.array(masked_vector())
                if icov is None:
                    # all settings share one data set (mask,
                    # covariance), so the first build's masked inverse
                    # covariance serves all
                    icov = np.array(ci.get_inv_cov_masked())
                    like = model.likelihood[lk_name]
                    if "real" == _native_space(u, ci):
                        sizes = ci.compute_data_vector_3x2pt_real_sizes()
                        nlen = int(like.ntheta)
                    else:
                        sizes = ci.compute_data_vector_3x2pt_fourier_sizes()
                        nlen = _fourier_nlen(like)
                    # clustering physics may extend past the three
                    # probe blocks (an appended gg-cross block)
                    ggx = _ggx_len(ci)
                    if "ggl" == kind:
                        # the kept (lens, source) pairs, lens bin
                        # outer, for the per-pair report labels
                        excluded = _ggl_excluded(like)
                        pairs = []
                        for lens_bin in range(int(like.lens_ntomo)):
                            for source_bin in range(int(like.source_ntomo)):
                                pair = (lens_bin, source_bin)
                                if pair not in excluded:
                                    pairs.append(pair)

            # tags = {flag value: report tag} of the first two
            # settings, so tags[0] names the non-Limber run and
            # tags[1] the Limber one (the delta enters quadratically,
            # so its sign never matters)
            tags = {flag: tag for tag, flag in settings[:2]}
            dv_default = vectors[settings[0][0]]
            delta = vectors[tags[0]] - vectors[tags[1]]
            dchi2 = float(delta @ icov @ delta)

            if "gg" == kind:
                # the clustering block follows cosmic shear and
                # galaxy-galaxy lensing in every probe combination:
                # entries [b0, b1), one block of nlen entries per
                # spectrum. An appended gg-cross block is clustering
                # physics, so the window spans it too.
                b0 = int(sizes[0]) + int(sizes[1])
                b1 = b0 + int(sizes[2]) + ggx
                nblocks = (int(sizes[2]) + ggx) // nlen
                block_label = "lens bin" if 0 == ggx else "spectrum"
                per_block_note = (
                    "per lens bin (the bin's block alone):"
                    if 0 == ggx else
                    "per clustering spectrum (the spectrum's block "
                    "alone):")
            else:
                # the ggl block follows cosmic shear: entries
                # [b0, b1), one block of nlen entries per kept
                # (lens, source) pair
                b0 = int(sizes[0])
                b1 = b0 + int(sizes[1])
                nblocks = int(sizes[1]) // nlen
                block_label = "pair"
                per_block_note = ("per lens-source pair (the pair's "
                                  "block alone):")

            print(f"\n  delta chi2 report ({example}, NLA):")
            print(
                f"    {settings[0][0]}: chi2 = "
                f"{chi2s[settings[0][0]]:.6f} "
                f"(frozen reference "
                f"{self.reference[reference_key]:.6f})",
            )
            print(f"    {settings[1][0]}: chi2 = "
                  f"{chi2s[settings[1][0]]:.6f}")
            print(f"    delta^T C^-1 delta = {dchi2:.12g} "
                  f"(pinned {measured:.12g})")
            print(f"    {per_block_note}")
            # Per-block scores, printed largest first; the loop stops
            # at the first one below 0.1% of the total. Each score
            # zeroes every entry outside one bin pair and applies the
            # full (never per-block) precision matrix W = C^-1: for a difference split
            # over two disjoint blocks, delta = delta_1 + delta_2,
            #   delta^T W delta = delta_1^T W delta_1
            #                     + delta_2^T W delta_2
            #                     + 2 delta_1^T W delta_2,
            # and the printed scores omit the cross term, so they
            # rank the sensitive blocks without adding up to the
            # total (with W = [[1, 1/2], [1/2, 1]] and delta = (1, 1)
            # the two blocks score 1 and 1 while the total is 3).
            rows = []
            for b in range(nblocks):
                block = np.zeros_like(delta)
                sl = slice(b0 + b*nlen, b0 + (b + 1)*nlen)
                block[sl] = delta[sl]
                rows.append((float(block @ icov @ block), b))
            for contribution, b in sorted(rows, reverse=True):
                if contribution < 1.0e-3*max(dchi2, floor):
                    break
                if (
                    "ggl" == kind and pairs is not None
                    and len(pairs) == nblocks
                ):
                    label = f"(lens {pairs[b][0]}, source {pairs[b][1]})"
                    print(f"      {label:24s} {contribution:.8g}")
                else:
                    print(f"      {block_label} {b:<14d} "
                          f"{contribution:.8g}")

            self.assertGreater(
                dchi2,
                floor,
                f"non-Limber {probe} did not change the data vector: "
                f"the {flag_key} flag did not reach the C code, or "
                f"the {probe} cache did not rebuild",
            )

            outside = np.concatenate((delta[:b0], delta[b1:]))
            self.assertTrue(
                np.all(0.0 == outside),
                f"entries outside the {probe} block changed with "
                f"{flag_key}",
            )

            self.assertTrue(
                np.array_equal(vectors[settings[-1][0]], dv_default),
                "returning to the default did not reproduce the first "
                f"data vector bit for bit; the {probe} cache did not "
                "rebuild cleanly",
            )

            self.assertLess(
                abs(dchi2/measured - 1.0),
                rtol,
                f"delta chi2 = {dchi2:.4f} differs from the measured "
                f"{measured:.4f} by more than {rtol:.0%}",
            )

            # last, so that an out-of-date frozen snapshot does not
            # hide the four checks above
            self.assertLess(
                abs(chi2s[settings[0][0]]
                    - self.reference[reference_key]),
                u.CHI2_TOLERANCE,
                f"{settings[0][0]}: chi2 = "
                f"{chi2s[settings[0][0]]:.6f} vs frozen reference "
                f"{self.reference[reference_key]:.6f}",
            )

    def test(self):
        """Run the selected Limber versus non-Limber sweep."""
        self._run_sweep()
    test.__name__ = f"test_nonlimber_{kind}"
    test.__doc__ = (f"Limber vs non-Limber {probe}: the five checks "
                    "of the factory docstring.\n        ")
    setattr(
        TestNonLimber,
        test.__name__,
        test,
    )
    TestNonLimber.__name__ = name
    TestNonLimber.__qualname__ = name
    return TestNonLimber


def lowrank_gg_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    measured,  # the engine delta chi2 measured for this project's frozen fiducial
    rtol=0.10,  # the relative band around `measured`
    floor=1.0e-8,  # the dead-flag floor on the delta chi2
    example="example2",  # the key of u.EXAMPLES the sweep evaluates
    default=0,  # the project's nonlimber_lowrank_gg default
    overrides=None,  # optional {likelihood key: value} applied to all three builds, e.g
):
    """Build one FKEM-vs-low-rank-SVD clustering class.

    The likelihood key nonlimber_lowrank_gg picks the non-Limber
    clustering engine: 0 = FKEM, 1 = the low-rank SVD thin-bin
    engine (C_cl_tomo_lowrank in cosmo2D_nonlimber_svd.c); the `default` argument
    names the engine the project's likelihood defaults to. The
    delta compares the two implementations at the frozen
    configuration: their main modeling differences are FKEM's
    Limber treatment of the nonlinear density term and its
    multipole cap lmax_nonlimber against the SVD's rank truncation,
    on top of the numerical controls each engine carries. Neither
    engine is the exact physical answer, so agreement with the
    recorded `measured` value checks that the comparison
    reproduces, not that either engine is right. The delta's size
    depends on the bins: small for photometric ones, large for thin
    spectroscopic ones unless FKEM's cap covers every band.

    The class evaluates the frozen fiducial three times in one
    process (the default engine, the other one, the default again)
    and asserts:

      1. the engine delta chi2 is above a dead-flag floor (the flag
         reached the C code and the clustering cache rebuilt);
      2. only clustering entries change;
      3. the round trip reproduces the first vector bitwise;
      4. the delta chi2 matches the project's measured value to the
         relative band;
      5. the default engine reproduces the frozen reference chi2
         (last, so an out-of-date frozen snapshot cannot hide
         checks 1-4).

    It also reports each engine's steady-state runtime (one second
    evaluation per model; informational, never asserted).

    Arguments:
      u         = the project's cocoa_test_utils module.
      name      = the class name to build (assigned by the caller to the same module-level
                  name, so test ids do not change).
      measured  = the engine delta chi2 measured for this project's frozen fiducial.
      rtol      = the relative band around `measured`.
      floor     = the dead-flag floor on the delta chi2.
      example   = the key of u.EXAMPLES the sweep evaluates.
      default   = the project's nonlimber_lowrank_gg default (0 = FKEM, 1 = the low-rank
                  SVD engine): the sweep starts and ends on it, with the other engine in
                  between.
      overrides = optional {likelihood key: value} applied to all three builds, e.g.
                  {"lmax_nonlimber": 550} for an FKEM cap that covers every band. Each
                  engine ignores the other's keys, so one dictionary serves both; with
                  None every build keeps the frozen configuration.

    Returns:
      a unittest.TestCase subclass named `name`.
    """
    if default not in (0, 1):
        raise ValueError(
            f"lowrank_gg_suite: default = {default!r}; the project's "
            "nonlimber_lowrank_gg default is 0 (FKEM) or 1 (low-rank SVD)",
        )
    names = {0: "FKEM", 1: "low-rank SVD"}
    settings = (
        (f"{names[default]} (default)", default),
        (names[1 - default], 1 - default),
        (f"{names[default]} again (round trip)", default),
    )

    class TestLowrank(unittest.TestCase):
        """FKEM vs low-rank SVD clustering on the frozen fiducial."""

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR, verify the frozen state, load the references."""
            u.require_cocoa_environment()
            u.verify_frozen()
            cls.reference = u.load_reference()

        def _run_sweep(self):
            """Evaluate the three settings and assert the five checks."""
            import time

            import numpy as np
            ci = _interface(u)
            masked_vector = _masked_vector_fn(u, ci)

            reference_key = f"{example}_nla"
            vectors = {}
            chi2s = {}
            steady = {}
            icov = None
            sizes = None
            for tag, flag in settings:
                print(f"  building model ({example}, NLA, {tag}) ...",
                      flush=True)
                info = u.load_frozen_info(example, tatt=False)
                lk_name = u.EXAMPLES[example]["likelihood"]
                info["likelihood"][lk_name]["nonlimber_lowrank_gg"] = flag
                # the same overrides in every build, so the engine
                # flag is the only difference between them
                for key, value in (overrides or {}).items():
                    info["likelihood"][lk_name][key] = value
                model = u.make_model(info)
                point = u.build_point(
                    model,
                    example,
                    tatt=False,
                )
                chi2s[tag] = u.evaluate_chi2(model, point)
                start = time.perf_counter()
                u.evaluate_chi2(model, point)
                steady[tag] = time.perf_counter() - start
                print(
                    f"    chi2 = {chi2s[tag]:.6f}  (steady-state "
                    f"evaluation {steady[tag]:.2f} s)",
                    flush=True,
                )
                vectors[tag] = np.array(masked_vector())
                if icov is None:
                    # all settings share one data set (mask,
                    # covariance), so the first build's masked
                    # inverse covariance serves all
                    icov = np.array(ci.get_inv_cov_masked())
                    if "real" == _native_space(u, ci):
                        sizes = ci.compute_data_vector_3x2pt_real_sizes()
                    else:
                        sizes = (
                            ci.compute_data_vector_3x2pt_fourier_sizes())
                    # an appended gg-cross block is clustering too
                    ggx = _ggx_len(ci)

            dv_default = vectors[settings[0][0]]
            delta = vectors[settings[1][0]] - dv_default
            dchi2 = float(delta @ icov @ delta)

            # the clustering block follows cosmic shear and
            # galaxy-galaxy lensing in every probe combination; an
            # appended gg-cross block belongs to it as well
            b0 = int(sizes[0]) + int(sizes[1])
            b1 = b0 + int(sizes[2]) + ggx

            print(
                f"\n  engine report ({example}, NLA"
                f"{', ' + str(overrides) if overrides else ''}):",
            )
            print(
                f"    {settings[0][0]}: chi2 = "
                f"{chi2s[settings[0][0]]:.6f} (frozen reference "
                f"{self.reference[reference_key]:.6f}), "
                f"{steady[settings[0][0]]:.2f} s",
            )
            print(
                f"    {settings[1][0]}: chi2 = "
                f"{chi2s[settings[1][0]]:.6f}, "
                f"{steady[settings[1][0]]:.2f} s",
            )
            print(f"    delta^T C^-1 delta = {dchi2:.12g} "
                  f"(pinned {measured:.12g})")

            self.assertGreater(
                dchi2,
                floor,
                "switching the engine did not change the data vector: "
                "the nonlimber_lowrank_gg flag did not reach the C "
                "code, or the clustering cache did not rebuild",
            )

            outside = np.concatenate((delta[:b0], delta[b1:]))
            self.assertTrue(
                np.all(0.0 == outside),
                "entries outside the clustering block changed with "
                "nonlimber_lowrank_gg",
            )

            self.assertTrue(
                np.array_equal(vectors[settings[-1][0]], dv_default),
                "returning to the default engine did not reproduce "
                "the first data vector bit for bit; the clustering "
                "cache did not rebuild cleanly",
            )

            self.assertLess(
                abs(dchi2/measured - 1.0),
                rtol,
                f"engine delta chi2 = {dchi2:.6e} differs from the "
                f"measured {measured:.6e} by more than {rtol:.0%}",
            )

            # last, so that an out-of-date frozen snapshot does not
            # hide the four checks above
            self.assertLess(
                abs(chi2s[settings[0][0]]
                    - self.reference[reference_key]),
                u.CHI2_TOLERANCE,
                f"{settings[0][0]}: chi2 = "
                f"{chi2s[settings[0][0]]:.6f} vs frozen reference "
                f"{self.reference[reference_key]:.6f}",
            )

    def test(self):
        """Run the low-rank clustering sweep against FKEM."""
        self._run_sweep()
    test.__name__ = "test_nonlimber_lowrank_gg"
    test.__doc__ = ("FKEM vs low-rank SVD clustering: the five "
                    "checks of the factory docstring.")
    setattr(
        TestLowrank,
        test.__name__,
        test,
    )
    TestLowrank.__name__ = name
    TestLowrank.__qualname__ = name
    return TestLowrank


# ---- the early-exit tolerance of the non-Limber C_l --------------------------

# The Fisher step of the example notebooks: a relative step h = 0.025 (an
# absolute one for a parameter whose fiducial is 0, such as wa = 0).
NONLIMBER_TOL_STEP = 0.025
# The FKEM caps (Ntable.LMAX_NOLIMBER) of the hand-off check: the default
# 150 and the higher cap the comparison is judged against, 200. The
# low-rank (SVD) engine runs at the same two caps, with its own cap.
NONLIMBER_TOL_FKEM_LMAX = (150, 200)
NONLIMBER_TOL_SVD_LMAX = (150, 200)
# The core defaults of the two tolerances, (gg, gs): the values
# reset_Ntable_struct stores and the default arguments of
# init_nonlimber_tolerance. Tests 2-4 and 8 switch the early exit on
# with them, so they keep testing the setting in a project whose
# production tolerances are 0 (no early exit).
NONLIMBER_TOL_CORE_DEFAULTS = (0.002, 0.01)
# SVD ranks kept per lens bin in the low-rank runs: the likelihoods'
# default (nonlimber_lowrank_rank: 5)
NONLIMBER_TOL_SVD_RANK = 5
# Absolute slack of every comparison between two noise values, in
# sqrt(chi^2) units: far below every measured noise floor (1e-4 to 1e-3),
# far above the round-off noise of a column on which the data vector
# depends as a polynomial of degree below 4 (a linear bias: about 1e-12),
# whose fourth difference vanishes.
NONLIMBER_TOL_NOISE_FLOOR = 1.0e-6
# Dead-setter floor of the real-space change delta^T C^-1 delta between
# tolerance 0 and the core defaults: the measured changes are 1.4e-4 to
# 4.1e-2, so a value below this floor means the setter never reached the
# C code or the real-space cache did not rebuild.
NONLIMBER_TOL_CHANGE_FLOOR = 1.0e-8


def _cube_diagonal_at_one_ell(cube):
    """Return the auto spectra of a (one ell, bin, bin) C_l cube.

    C_gg_tomo and C_gg_tomo_limber return an arma::Cube with the
    multipoles on its first axis and the bin pair on the other two; with
    a single multipole the multipole axis has length 1.

    Arguments:
      cube = the array the binding returns for one multipole.

    Returns:
      1D array (n_lens,): the (b, b) entries.

    Raises:
      ValueError when the array is not three-dimensional with a
      multipole axis of length 1.
    """
    # Find the singleton multipole axis before taking the tomographic diagonal.
    import numpy as np

    array = np.asarray(cube, dtype=np.float64)
    if 3 != array.ndim:
        raise ValueError(
            f"a C_l cube for one multipole has shape {array.shape}; "
            "a three-dimensional array was expected",
        )
    if 1 == array.shape[0]:
        matrix = array[0]
    elif 1 == array.shape[1]:
        matrix = array[:, 0, :]
    else:
        raise ValueError(
            f"a C_l cube for one multipole has shape {array.shape}; "
            "no axis of length 1 holds the multipole",
        )
    return np.diag(matrix).copy()


def nonlimber_tolerance_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    example,  # key of the configuration in u.EXAMPLES
    bias_parameter,  # the sampled linear-bias parameter of the highest lens bin, e.g
    expected_defaults,  # expected numerical settings in the likelihood
    change_bound=None,  # upper bound of the real-space delta^T C^-1 delta of test 3
    noise_bound=None,  # upper bound of sigma at tolerance 0 and the production cap
    handoff_margin=None,  # relative margin of test 5
    svd_rule=None,  # "not_larger", "bound" or None (record only)
    svd_margin=None,  # relative margin of the "not_larger" rule
    expected_lmax_nonlimber=None,  # expected upper non-Limber multipole
    *,
    evaluate_inputs=None,  # inputs needed to initialize the Evaluate configuration
    interface=None,  # the compiled survey module when evaluate_inputs is supplied
    stencil_pair="w:wa",  # the two non-bias stencil columns, "x:y" (resolve_pairs)
):
    """Build the class of the non-Limber early-exit and hand-off checks.

    Real-space w_gg_tomo and w_gammat_tomo evaluate non-Limber C_l in
    blocks of 16 multipoles. A gg bin or gs pair switches to Limber when
    its last C_l in a block agrees within tolerance. The switch multipole
    can move across a finite-difference stencil as parameters vary, giving
    the Fisher matrix an artificial derivative. init_nonlimber_tolerance
    sets gg and gs independently. Ntable.NL_tol_gg and Ntable.NL_tol_gs
    default to 0.002 and 0.01 (NONLIMBER_TOL_CORE_DEFAULTS). Project YAML
    keys nonlimber_tolerance_gg/gs set production values. Zero disables
    the exit. The Fourier C_gg_tomo_ells and C_gs_tomo_ells always bypass
    this exit.

    cosmolike_notebook_utils.fisher.get_stencil_noise uses five masked
    vectors at p0 + k eps, k=-2..2. It reports the fourth difference
    sigma = sqrt(Delta4 m^T C^-1 Delta4 m/70), in sqrt(chi^2) units.
    Smooth fourth-order curvature contributes at order eps^4. A switch
    between stencil points contributes roughly its whitened size.
    Interpreting sigma as independent evaluation noise needs an error
    model. Holding the galaxy-shear cap fixed compares engines while
    retaining both contributions.

    The three columns are the plane stencil_pair (default w:wa, that is
    w0 and wa) and the highest lens-bin bias, using h=0.025 (absolute
    for wa=0). The plane is resolved by figures.resolve_pairs on the
    sampled names of the point: Cobaya uses w=w0 and w0pwa=w0+wa, so
    the plane (w, wa) is built from the columns (w, w0pwa) with the map
    T = [[1, 0], [-1, 1]], and a stencil point (x, y) sets the columns
    T^-1 (x, y) = (x, x + y). Varying w0 at fixed wa changes both
    inputs. Frozen examples retain their recorded settings. Evaluate
    inputs use the configuration loader.

    One model is built for the class; every test restores the production
    settings (the tolerances, the FKEM cap and the gg engine the
    likelihood set) in a finally block, and the last test checks that
    the fiducial vector after the suite equals the one before it bit for
    bit. The early exit of tests 2-4 and 8 is the one of the core
    defaults, whatever the production tolerances. The tests:

      1. the production settings reproduce the frozen reference chi2
         or the native masked quadratic for an Evaluate input,
         the likelihood applied this project's production tolerances
         (expected_defaults), and the binding's default arguments give
         the vector of the core defaults bit for bit;
      2. the core defaults, then tolerance 0, then the production
         tolerances give the production vector back bit for bit (the
         real-space caches key on the tolerance values);
      3. real space: tolerance 0 against the core defaults changes only
         the non-Limber blocks, by a whitened delta^T C^-1 delta above
         a dead-setter floor and below change_bound; Fourier space:
         nothing changes;
      4. real space: the stencil noise of the three columns at the core
         defaults and at 0, at the production FKEM cap; at 0 every
         column stays below noise_bound;
      5. the FKEM hand-off at the fixed cap, tolerance 0: the noise at
         lmax_nonlimber = 150 and 200; at 150 it is at most
         (1 + handoff_margin) times the 200 value and below noise_bound.
         This empirical one-sided bound can flag a hand-off contribution;
         passing it does not exclude one. It
         also prints |C_l^FKEM/C_l^Limber - 1| at l = lmax - 1 per lens
         bin and the whitened change of the fiducial vector between the
         caps 150 and 200;
      6. the low-rank (SVD) engine, tolerance 0, at its caps 150 and
         200, next to FKEM with the same galaxy-shear cap in each pair:
         svd_rule "not_larger" asserts
         sigma_SVD <= (1 + svd_margin) sigma_FKEM at each cap, "bound"
         asserts sigma_SVD < noise_bound;
      7. a negative or nonfinite tolerance stops the process with a
         message naming it (checked in a subprocess, since the C code
         exits);
      8. the global accuracy boost AB divides the tolerances in use by
         1 + 2 (AB - 1) above AB = 1 (get_nonlimber_tolerance at AB = 1,
         2, 3 for the core defaults; a setting of 0 stays 0), and at
         AB = 2 the vector at the scaled core defaults lies at least as
         close to the tolerance-0 vector of the same boost as the vector
         at the unscaled ones (the AB = 1 distance is printed next to
         them; Fourier space: no change at either boost);
      9. the production state is back: the fiducial vector equals the
         first one bit for bit.

    A pre-change comparison (the default against the build before the
    tolerance became a setting) needs the old library and runs outside
    this suite.

    The bounds are set from this project's measurement; None turns the
    corresponding assertion into a printed record only.

    Arguments:
      u                 = the project's cocoa_test_utils module.
      name              = the class name to build (assigned by the caller to the same
                          module-level name).
      example           = the key of u.EXAMPLES the suite evaluates (a configuration with
                          galaxy clustering).
      bias_parameter    = the sampled linear-bias parameter of the highest lens bin, e.g.
                          "LSST_B1_5".
      evaluate_inputs   = optional callable receiving example and tatt keywords and
                          returning a Cobaya configuration and fiducial. This uses the
                          live native masked quadratic for check 1.
      interface         = the compiled survey module when evaluate_inputs is supplied.

      expected_defaults = (gg, gs): the production tolerances this project's likelihood
                          yamls set, which test 1 asserts, e.g. (0.002, 0.01) (the core
                          defaults) or (0.0, 0.0) (no early exit).
      change_bound      = upper bound of the real-space delta^T C^-1 delta of test 3, or
                          None.
      noise_bound       = upper bound of sigma at tolerance 0 and the production cap
                          (tests 4, 5 and the "bound" rule of 6), or None.
      handoff_margin    = relative margin of test 5 (sigma at cap 150 over sigma at cap
                          200), or None.
      svd_rule          = "not_larger", "bound" or None (record only).
      svd_margin        = relative margin of the "not_larger" rule.
      expected_lmax_nonlimber = optional production FKEM cap checked against the resolved
          likelihood configuration.
      stencil_pair      = "x:y" text of the two non-bias columns, resolved on the sampled
                          names of the point (for example "w_growth:w_geometry" for a
                          growth-geometry split); default "w:wa".

    Returns:
      a unittest.TestCase subclass named `name`.

    Raises:
      ValueError for an unknown svd_rule, "not_larger" without a
      margin, or expected_defaults that are not two finite values
      >= 0.
    """
    import math

    if (evaluate_inputs is None) != (interface is None):
        raise ValueError("supply evaluate_inputs and interface together")
    if 2 != len(expected_defaults):
        raise ValueError(
            f"nonlimber_tolerance_suite: expected_defaults = "
            f"{expected_defaults!r}; give the pair (gg, gs) of the "
            "production tolerances",
        )
    expected_defaults = (float(expected_defaults[0]),
                         float(expected_defaults[1]))
    for value in expected_defaults:
        if not (math.isfinite(value) and 0.0 <= value):
            raise ValueError(
                f"nonlimber_tolerance_suite: expected_defaults = "
                f"{expected_defaults!r}; each tolerance is finite and "
                ">= 0",
            )
    if svd_rule not in (
        None,
        "not_larger",
        "bound",
    ):
        raise ValueError(
            f"nonlimber_tolerance_suite: svd_rule = {svd_rule!r}; use "
            "'not_larger', 'bound' or None",
        )
    if "not_larger" == svd_rule and svd_margin is None:
        raise ValueError(
            "nonlimber_tolerance_suite: svd_rule = 'not_larger' needs "
            "svd_margin (the relative margin of sigma_SVD over sigma_FKEM)",
        )
    # the printed names of the three stencil columns: the two names of
    # the plane, then the bias
    pair_tokens = []
    for token in stencil_pair.split(":"):
        pair_tokens.append(token.strip())
    if 2 != len(pair_tokens):
        raise ValueError(
            f"nonlimber_tolerance_suite: stencil_pair = {stencil_pair!r}; "
            "write one plane as x:y, for example w:wa",
        )
    columns = (
        pair_tokens[0],
        pair_tokens[1],
        bias_parameter,
    )
    reference_key = f"{example}_nla"
    if evaluate_inputs is None:
        evaluate_chi2 = u.evaluate_chi2
        require_cocoa_environment = u.require_cocoa_environment
    else:
        from .common import evaluate_chi2, require_cocoa_environment

    class TestNonLimberTolerance(unittest.TestCase):
        """Early-exit tolerance, FKEM hand-off and SVD noise checks."""

        @classmethod
        def setUpClass(cls):
            """Build the model, evaluate the fiducial, keep the state."""
            import numpy as np

            require_cocoa_environment()
            print(f"\n  building model ({example}, NLA) ...", flush=True)
            if evaluate_inputs is None:
                u.verify_frozen()
                cls.reference = u.load_reference()
                cls.ci = _interface(u)
                info = u.load_frozen_info(example, tatt=False)
                lk_name = u.EXAMPLES[example]["likelihood"]
                cls.model = u.make_model(info)
                cls.addClassCleanup(cls.model.close)
                cls.point = u.build_point(
                    cls.model,
                    example,
                    tatt=False,
                )
            else:
                cls.ci = interface
                (
                    cls.model,
                    lk_name,
                    cls.point,
                ) = _make_evaluate_model(
                    evaluate_inputs=evaluate_inputs,
                    example=example,
                    tatt=False,
                )
                cls.addClassCleanup(cls.model.close)
            # staticmethod: a plain function stored on the class would be
            # bound to the instance (called with self) when a test method
            # reads it as self.masked_vector
            cls.masked_vector = staticmethod(_masked_vector_fn(u, cls.ci))
            cls.like = cls.model.likelihood[lk_name]
            from .figures import resolve_pairs

            if bias_parameter not in cls.point:
                raise ValueError(
                    f"the point of {example} has no sampled parameter "
                    f"{bias_parameter!r}; the bias column needs a sampled "
                    "lens bias",
                )
            # the plane of the first two columns: its two sampled names
            # and the map T from them to the plotted coordinates
            # (raises when the point cannot build the plane)
            cls.plane = resolve_pairs(
                names=list(cls.point),
                spec=stencil_pair,
            )[0]
            point_names = list(cls.point)
            cls.plane_names = (
                point_names[cls.plane["columns"][0]],
                point_names[cls.plane["columns"][1]],
            )
            # the settings the likelihood applied at initialize, read
            # back with the defaults of its own getattr calls
            cls.production = {
                "gg_tol": float(getattr(
                    cls.like,
                    "nonlimber_tolerance_gg",
                    0.002,
                )),
                "gs_tol": float(getattr(
                    cls.like,
                    "nonlimber_tolerance_gs",
                    0.01,
                )),
                "lmax_nonlimber": int(getattr(
                    cls.like,
                    "lmax_nonlimber",
                    150,
                )),
                "lowrank_flag": int(getattr(
                    cls.like,
                    "nonlimber_lowrank_gg",
                    0,
                )),
                "lowrank_rank": int(getattr(
                    cls.like,
                    "nonlimber_lowrank_rank",
                    5,
                )),
                "lowrank_lmax": int(getattr(
                    cls.like,
                    "nonlimber_lowrank_lmax",
                    150,
                )),
                "accuracy_boost": float(getattr(
                    cls.like,
                    "accuracyboost",
                    1.0,
                )),
                "integration_accuracy": int(getattr(
                    cls.like,
                    "integration_accuracy",
                    0,
                )),
                "probe_integration_factors": {
                    "integration_accuracy_ss": float(
                        getattr(
                            cls.like,
                            "integration_accuracy_ss",
                            1.0,
                        ),
                    ),
                    "integration_accuracy_gs": float(
                        getattr(
                            cls.like,
                            "integration_accuracy_gs",
                            1.0,
                        ),
                    ),
                    "integration_accuracy_gg": float(
                        getattr(
                            cls.like,
                            "integration_accuracy_gg",
                            1.0,
                        ),
                    ),
                },
            }
            if hasattr(cls.ci, "init_accuracy_boost_cluster"):
                for name in ("cg", "cc", "cs", "n"):
                    key = f"integration_accuracy_{name}"
                    cls.production["probe_integration_factors"][key] = float(
                        getattr(cls.like, key, 1.0)
                    )
            if hasattr(cls.ci, "init_accuracy_boost_cmb"):
                for name in ("gk", "ks", "kk"):
                    key = f"integration_accuracy_{name}"
                    cls.production["probe_integration_factors"][key] = float(
                        getattr(cls.like, key, 1.0)
                    )
            # the emulator path of the likelihoods replaces the yaml
            # accuracy by a fixed low one (boost 0.35, level -1)
            if 1 == int(getattr(
                cls.like,
                "use_emulator",
                0,
            )):
                cls.production["accuracy_boost"] = 0.35
                cls.production["integration_accuracy"] = -1
            cls.space = _native_space(u, cls.ci)
            cls.chi2 = evaluate_chi2(cls.model, cls.point)
            cls.vector = np.array(cls.masked_vector())
            cls.icov = np.array(cls.ci.get_inv_cov_masked())
            # {(engine, cap, tolerance): record} shared by tests 4-6, so
            # each setting is measured once whatever the test order
            cls.measurements = {}
            cls.zero_vector = None
            print(
                f"  production settings: {cls.production}; "
                f"{cls.space} space, chi2 = {cls.chi2:.6f}",
                flush=True,
            )

        @classmethod
        def _restore_production(cls):
            """Restore the accuracy settings, tolerances, FKEM cap and gg engine.

            init_accuracy_boost rescales every boosted table size from the
            baselines the likelihood's own call captured, so the production
            boost gives back the production sizes exactly.
            """
            # Restore every production control after a tolerance probe to avoid state leakage.
            production = cls.production
            cls.ci.init_accuracy_boost(
                accuracy_boost=production["accuracy_boost"],
                integration_accuracy=production["integration_accuracy"],
                **production["probe_integration_factors"],
            )
            cls.ci.init_nonlimber_tolerance(
                gg_tol=production["gg_tol"],
                gs_tol=production["gs_tol"],
            )
            cls.ci.init_lmax_nonlimber(lmax=production["lmax_nonlimber"])
            cls.ci.init_lowrank_nonlimber_gg(
                flag=production["lowrank_flag"],
                nrank=production["lowrank_rank"],
                lmax=production["lowrank_lmax"],
            )

        @classmethod
        def _vector_at(
            cls,
            param,  # 1D array (3,): the two plane coordinates and the bias
            AccuracyBoost=1.0,  # unused: the frozen accuracy settings hold
        ):
            """Evaluate the masked vector at (x, y, b) (the dv form).

            Arguments:
              param         = 1D array (3,): the plane coordinates (x, y) of stencil_pair
                              (default w0, wa) and the bias.
              AccuracyBoost = unused: the frozen accuracy settings hold.

            Returns:
              1D array, the masked theory vector at the point.
            """
            import numpy as np

            point = dict(cls.point)
            # the sampled columns of the plane: T^-1 (x, y); each product
            # is one multiplication, so for (w, wa) the columns are
            # exactly x and x + y
            inverse = cls.plane["inverse"]
            x = float(param[0])
            y = float(param[1])
            point[cls.plane_names[0]] = float(inverse[0, 0] * x + inverse[0, 1] * y)
            point[cls.plane_names[1]] = float(inverse[1, 0] * x + inverse[1, 1] * y)
            point[bias_parameter] = float(param[2])
            if evaluate_inputs is not None:
                names = cls.model.parameterization.sampled_params()
                values = np.array([point[name] for name in names])
                assert np.isfinite(cls.model.prior.logps_internal(values)), (
                    f"the {columns} stencil point {param} must lie in the sampled prior")
            evaluate_chi2(cls.model, point)
            vector = np.array(cls.masked_vector())
            cls.last_vector = vector
            return vector

        @classmethod
        def _fiducial_vector(cls):
            """Evaluate the fiducial and return its masked vector."""
            import numpy as np

            evaluate_chi2(cls.model, cls.point)
            return np.array(cls.masked_vector())

        @classmethod
        def _measure(
            cls,
            engine,  # projection implementation evaluated at this tolerance
            lmax,  # largest multipole computed by the projection
            tolerance,  # the pair (gg_tol, gs_tol), e.g
        ):
            """Measure sigma of the three columns at one setting.

            Arguments:
              engine    = "FKEM" (cap = lmax) or "SVD" (the low-rank engine with its own
                          cap = lmax).
              lmax      = the engine's non-Limber cap and the shared FKEM cap used by
                          galaxy shear in both cases.
              tolerance = the pair (gg_tol, gs_tol), e.g. NONLIMBER_TOL_CORE_DEFAULTS or
                          (0.0, 0.0).

            Returns:
              dict: "sigma" {column: sigma}, "center" (the fiducial
              vector at this setting), "dev" (FKEM only: the auto
              spectra's C_l^FKEM/C_l^Limber - 1 at l = lmax - 1, one per
              lens bin), "seconds".
            """
            import time

            import numpy as np
            from cosmolike_notebook_utils.fisher import get_stencil_noise

            key = (
                engine,
                lmax,
                tolerance,
            )
            if key in cls.measurements:
                return cls.measurements[key]
            production = cls.production
            # the fiducial plane coordinates T (value_i, value_j), then
            # the bias; for (w, wa) this is (w, w0pwa - w) exactly
            transform = cls.plane["transform"]
            first = cls.point[cls.plane_names[0]]
            second = cls.point[cls.plane_names[1]]
            fiducial = np.array(
                [
                    transform[0, 0] * first + transform[0, 1] * second,
                    transform[1, 0] * first + transform[1, 1] * second,
                    cls.point[bias_parameter],
                ],
                dtype=np.float64,
            )
            start = time.perf_counter()
            try:
                cls.ci.init_nonlimber_tolerance(gg_tol=tolerance[0],
                                                gs_tol=tolerance[1])
                if "FKEM" == engine:
                    cls.ci.init_lowrank_nonlimber_gg(
                        flag=0,
                        nrank=production["lowrank_rank"],
                        lmax=production["lowrank_lmax"],
                    )
                else:
                    cls.ci.init_lowrank_nonlimber_gg(
                        flag=1,
                        nrank=NONLIMBER_TOL_SVD_RANK,
                        lmax=lmax,
                    )
                # SVD replaces only gg. Give gs the same FKEM cap in
                # both runs so its contribution to the fourth difference
                # cannot change when the gg engine is compared.
                cls.ci.init_lmax_nonlimber(lmax=lmax)
                sigma = {}
                for index, column in enumerate(columns):
                    result = get_stencil_noise(
                        cls._vector_at,
                        index=index,
                        h=NONLIMBER_TOL_STEP,
                        CV=fiducial,
                        AccuracyBoost=1.0,
                        invcov=cls.icov,
                    )
                    sigma[column] = result["sigma"]
                # get_stencil_noise evaluates the center last, so the
                # last vector is the fiducial one at this setting
                center = cls.last_vector
                dev = None
                if "FKEM" == engine:
                    # C_gg_tomo keeps the Limber value from cap - 1 on, so
                    # the cap goes up by one for the FKEM value at
                    # l = lmax - 1, the last multipole the real-space
                    # path computes with FKEM
                    ells = np.array([lmax - 1.0])
                    cls.ci.init_lmax_nonlimber(lmax=lmax + 1)
                    nonlimber = _cube_diagonal_at_one_ell(
                        cls.ci.C_gg_tomo(l=ells))
                    limber = _cube_diagonal_at_one_ell(
                        cls.ci.C_gg_tomo_limber(l=ells))
                    cls.ci.init_lmax_nonlimber(lmax=lmax)
                    dev = nonlimber/limber - 1.0
            finally:
                cls._restore_production()
            record = {
                "sigma": sigma,
                "center": center,
                "dev": dev,
                "seconds": time.perf_counter() - start,
            }
            cls.measurements[key] = record
            label = f"{tolerance[0]}/{tolerance[1]}"
            if 0.0 == tolerance[0] and 0.0 == tolerance[1]:
                label = "0"
            print(
                f"  measured {engine} cap {lmax}, tolerance {label}: "
                  + ", ".join(f"{c} {sigma[c]:.3e}" for c in columns)
                  + f" ({record['seconds']:.0f} s)",
                flush=True,
            )
            return record

        def _write_stencil_record(self):
            """Write the stencil noise measured so far at tolerance 0.

            Tests 4-6 measure the whitened fourth difference sigma (the
            norm divided by sqrt(70), get_stencil_noise) of each engine and
            cap with both early exits off; each test calls this after its
            assertions, so the record holds every setting measured in the
            process. It goes to nonlimber_stencil_level<L>.json, with L the
            production integration level, in chains/test_records/ or, with
            pytest's --install-records, in tests/data_vector/figures/
            (baseline_yamls.record_path).

            Returns:
              nothing; writes the record and prints its path.
            """
            import json

            from .baseline_yamls import record_path

            production = self.production
            sigma = {}
            # the keys are (engine, cap, tolerance pair); sorted gives a
            # fixed order in the record
            for key, record in sorted(self.measurements.items()):
                (
                    engine,
                    lmax,
                    tolerance,
                ) = key
                if (0.0, 0.0) != tuple(tolerance):
                    continue
                values = []
                for column in columns:
                    values.append(float(record["sigma"][column]))
                sigma[f"{engine}_cap_{lmax}"] = values
            # the project folder name, so the command carries no folder
            # of the machine
            project = os.path.basename(os.path.dirname(os.path.abspath(u.TESTS_DIR)))
            level = int(production["integration_accuracy"])
            record = {
                "command": (f"python -m pytest -s -v projects/{project}/tests/"
                            f"data_vector/test_nonlimber.py::{name} "
                            "-k 'stencil or handoff or svd_noise'"),
                "openmp_threads": int(os.environ.get("OMP_NUM_THREADS", "0")),
                "blas_threads": int(os.environ.get("OPENBLAS_NUM_THREADS", "0")),
                "configuration": {
                    "step": NONLIMBER_TOL_STEP,
                    "integration_accuracy": level,
                    "ordinary_cap": int(production["lmax_nonlimber"]),
                    "ordinary_early_exits_gg_gs": [
                        float(production["gg_tol"]),
                        float(production["gs_tol"]),
                    ],
                    "stencil_early_exits_gg_gs": [0.0, 0.0],
                    "SVD_rank": NONLIMBER_TOL_SVD_RANK,
                },
                "coordinate_order": list(columns),
                "whitened_fourth_difference_divided_by_sqrt70": sigma,
                "checks": {
                    "absolute_bound": noise_bound,
                    "svd_rule": svd_rule,
                    "svd_margin": svd_margin,
                },
            }
            path = record_path(
                tests_dir=u.TESTS_DIR,
                name=f"nonlimber_stencil_level{level}.json",
            )
            with open(path, "w") as stream:
                stream.write(json.dumps(record, indent=2) + "\n")
            print(f"  wrote {path}", flush=True)

        def _noise_table(self, rows):
            """Print sigma per column for a list of (label, record)."""
            header = "    " + f"{'setting':34s}" + "".join(
                f"{c:>16s}" for c in columns)
            print(header)
            for label, record in rows:
                values = "".join(
                    f"{record['sigma'][c]:16.3e}"
                    for c in columns
                )
                print(f"    {label:34s}{values}")

        def _check_default_tolerances(self):
            """Check the production score and the Python binding defaults.

            A frozen model reproduces its stored chi2. An Evaluate model
            reproduces the native masked quadratic against the survey data.
            The default setter restores the core-default vector bit for bit.
            """
            # Check both the binding defaults and the compiled core defaults against the same vector.
            import numpy as np

            print(
                f"\n  chi2 = {self.chi2:.6f}; production tolerances "
                f"(gg, gs) = ({self.production['gg_tol']}, "
                f"{self.production['gs_tol']}), expected "
                f"{expected_defaults}",
            )
            self.assertEqual(
                (self.production["gg_tol"], self.production["gs_tol"]),
                expected_defaults,
                "the likelihood applied other production tolerances than "
                "the ones this project's test file expects",
            )
            if expected_lmax_nonlimber is not None:
                self.assertEqual(
                    self.production["lmax_nonlimber"],
                    expected_lmax_nonlimber,
                    "the likelihood applied a different FKEM cap from "
                    "the one this project's test file expects",
                )
            if evaluate_inputs is None:
                reference = self.reference[reference_key]
                print(
                    f"  frozen reference {reference:.6f}, "
                    f"difference {self.chi2 - reference:+.6f}",
                )
                self.assertLess(
                    abs(self.chi2 - reference),
                    u.CHI2_TOLERANCE,
                    f"chi2 = {self.chi2:.6f} vs frozen reference {reference:.6f}",
                )
            else:
                # The Evaluate route has no frozen score, so recompute its masked quadratic.
                data = np.asarray(self.ci.get_dv_masked())
                residual = self.vector - data
                quadratic = float(residual @ self.icov @ residual)
                np.testing.assert_allclose(
                    self.chi2,
                    quadratic,
                    rtol=1e-12,
                    atol=1e-9,
                )
                boost = self.production["accuracy_boost"]
                divisor = max(1.0, 1.0 + 2.0 * (boost - 1.0))
                expected = np.asarray(expected_defaults) / divisor
                np.testing.assert_array_equal(self.ci.get_nonlimber_tolerance(), expected)
            # Restore production even if a default-tolerance call raises midway.
            core = NONLIMBER_TOL_CORE_DEFAULTS
            try:
                self._fiducial_vector()
                self.ci.init_nonlimber_tolerance(gg_tol=core[0],
                                                 gs_tol=core[1])
                explicit = np.array(self.masked_vector())
                self.ci.init_nonlimber_tolerance(gg_tol=0.0, gs_tol=0.0)
                self.masked_vector()
                self.ci.init_nonlimber_tolerance()
                restored = np.array(self.masked_vector())
            finally:
                self._restore_production()
            self.assertTrue(
                np.array_equal(restored, explicit),
                "init_nonlimber_tolerance() with its default arguments "
                f"did not give the vector of the core defaults {core}: "
                "the binding defaults differ from the core's",
            )

        if evaluate_inputs is None:
            test_1_default_reproduces_frozen_reference = _check_default_tolerances
        else:
            test_1_default_reproduces_native_chi2 = _check_default_tolerances

        @classmethod
        def _tolerance_zero_vectors(cls):
            """Evaluate the fiducial, then read it with and without the exit.

            The cosmology stays at the fiducial: only the tolerance
            changes between the reads (core defaults, 0, production),
            so the real-space caches must rebuild on the tolerance key
            alone.

            Returns:
              (fiducial, early, zero, back): the masked vectors at the
              production tolerances, at the core defaults, at 0, and at
              the production values again; computed once per class.
            """
            # Cache the zero-tolerance result only after restoring the production settings.
            import numpy as np

            if cls.zero_vector is not None:
                return cls.zero_vector
            production = cls.production
            core = NONLIMBER_TOL_CORE_DEFAULTS
            try:
                fiducial = cls._fiducial_vector()
                cls.ci.init_nonlimber_tolerance(gg_tol=core[0],
                                                gs_tol=core[1])
                early = np.array(cls.masked_vector())
                cls.ci.init_nonlimber_tolerance(gg_tol=0.0, gs_tol=0.0)
                zero = np.array(cls.masked_vector())
                cls.ci.init_nonlimber_tolerance(
                    gg_tol=production["gg_tol"],
                    gs_tol=production["gs_tol"],
                )
                back = np.array(cls.masked_vector())
            finally:
                cls._restore_production()
            cls.zero_vector = (
                fiducial,
                early,
                zero,
                back,
            )
            return cls.zero_vector

        def test_2_tolerance_round_trip_is_bitwise(self):
            """A detour through other tolerances gives the vector back bitwise."""
            # Returning to production must reproduce the original vector bit for bit.
            import numpy as np

            (
                fiducial,
                early,
                zero,
                back,
            ) = self._tolerance_zero_vectors()
            self.assertTrue(
                np.array_equal(fiducial, self.vector),
                "re-evaluating the fiducial changed the vector",
            )
            self.assertTrue(
                np.array_equal(back, self.vector),
                "returning to the production tolerances did not give the "
                "production vector back bit for bit: a real-space cache "
                "did not rebuild",
            )

        def test_3_tolerance_zero_change(self):
            """Tolerance 0 changes only the non-Limber blocks, by little."""
            import numpy as np

            (
                fiducial,
                early,
                zero,
                back,
            ) = self._tolerance_zero_vectors()
            delta = zero - early
            dchi2 = float(delta @ self.icov @ delta)
            if "real" != self.space:
                print(
                    f"\n  Fourier space: tolerance 0 changes "
                    f"{int(np.count_nonzero(delta))} entries "
                    f"(delta^T C^-1 delta = {dchi2:.3e})",
                )
                self.assertTrue(
                    np.array_equal(zero, self.vector),
                    "a Fourier data vector changed with the early-exit "
                    "tolerance, which only the real-space path reads",
                )
                return
            covariance = np.array(self.ci.get_cov_masked())
            sigma = np.sqrt(np.abs(np.diag(covariance)))
            used = 0.0 < sigma
            worst = float(np.max(np.abs(delta[used])/sigma[used]))
            sizes = self.ci.compute_data_vector_3x2pt_real_sizes()
            xi_end = int(sizes[0])
            gs_end = xi_end + int(sizes[1])
            gg_end = gs_end + int(sizes[2])
            # each block's own delta^T C^-1 delta, the entries outside it
            # set to zero (so the cross terms between blocks are left out)
            block_scores = {}
            for (
                label,
                begin,
                end,
            ) in (
                (
                    "gamma_t",
                    xi_end,
                    gs_end,
                ),
                (
                    "w(theta)",
                    gs_end,
                    gg_end,
                ),
            ):
                block = np.zeros_like(delta)
                block[begin:end] = delta[begin:end]
                block_scores[label] = float(block @ self.icov @ block)
            print(
                f"\n  tolerance 0 against the core defaults "
                f"{NONLIMBER_TOL_CORE_DEFAULTS} (gg, gs): "
                f"delta^T C^-1 delta = {dchi2:.4e}, max |delta|/sigma "
                f"= {worst:.4e}; blocks: gamma_t "
                f"{block_scores['gamma_t']:.3e}, w(theta) "
                f"{block_scores['w(theta)']:.3e}; bound {change_bound}",
            )
            self.assertGreater(
                dchi2,
                NONLIMBER_TOL_CHANGE_FLOOR,
                "tolerance 0 did not change the real-space vector: the "
                "setter did not reach the C code, or a cache did not "
                "rebuild",
            )
            self.assertTrue(
                np.all(0.0 == delta[:xi_end]),
                "cosmic shear changed with the tolerance",
            )
            self.assertTrue(
                np.all(0.0 == delta[gg_end:]),
                "entries after the clustering block changed",
            )
            if 1 == int(getattr(
                self.like,
                "adopt_limber_gs",
                1,
            )):
                self.assertTrue(
                    np.all(0.0 == delta[xi_end:gs_end]),
                    "Limber gamma_t changed with the tolerance",
                )
            if change_bound is not None:
                self.assertLess(
                    dchi2,
                    change_bound,
                    f"delta^T C^-1 delta = {dchi2:.4e} >= {change_bound}",
                )

        def test_4_stencil_noise_without_early_exit(self):
            """Real space: the stencil noise at the core defaults and at 0."""

            # Stencil noise is relevant only for the real-space projection.
            if "real" != self.space:
                self.skipTest(
                    "the Fourier data vectors never take the "
                    "early exit (test 3: identical vectors)",
                )

            # Compare the default exits with both exits disabled at the production cap.
            lmax = self.production["lmax_nonlimber"]
            core = NONLIMBER_TOL_CORE_DEFAULTS
            default = self._measure(
                "FKEM",
                lmax,
                core,
            )
            zero = self._measure(
                "FKEM",
                lmax,
                (0.0, 0.0),
            )

            # Print the measured difference before applying any noise threshold.
            print(
                f"\n  stencil noise sigma (h = {NONLIMBER_TOL_STEP}, FKEM "
                f"cap {lmax}), bound at tolerance 0: {noise_bound}",
            )
            self._noise_table(
                [
                    (f"tolerance {core[0]}/{core[1]} (gg/gs)", default),
                    ("tolerance 0", zero),
                ],
            )

            # Only a finite noise bound can certify the stencil comparison.
            if noise_bound is not None:
                for column in columns:
                    self.assertLess(
                        zero["sigma"][column],
                        noise_bound,
                        f"{column}: sigma = {zero['sigma'][column]:.3e} "
                        f"at tolerance 0 is not below {noise_bound}",
                    )
            self._write_stencil_record()

        def test_5_fkem_handoff_adds_no_jump(self):
            """FKEM at caps 150 and 200 with tolerance 0."""
            import numpy as np

            records = {}
            for lmax in NONLIMBER_TOL_FKEM_LMAX:
                records[lmax] = self._measure(
                    "FKEM",
                    lmax,
                    (0.0, 0.0),
                )
            low = NONLIMBER_TOL_FKEM_LMAX[0]
            high = NONLIMBER_TOL_FKEM_LMAX[-1]
            print(
                f"\n  FKEM hand-off, tolerance 0 (margin "
                f"{handoff_margin}, bound {noise_bound}):",
            )
            rows = []
            for lmax in NONLIMBER_TOL_FKEM_LMAX:
                rows.append((f"FKEM cap {lmax}", records[lmax]))
            self._noise_table(rows)
            for lmax in NONLIMBER_TOL_FKEM_LMAX:
                dev = records[lmax]["dev"]
                print(
                    f"    |C_FKEM/C_Limber - 1| at l = {lmax - 1}, per "
                    "lens bin: " + ", ".join(f"{abs(d):.2e}" for d in dev),
                )
            delta = records[high]["center"] - records[low]["center"]
            print(
                f"    fiducial vector, cap {high} against {low}: "
                f"delta^T C^-1 delta = "
                f"{float(delta @ self.icov @ delta):.4e}",
            )
            for column in columns:
                at_low = records[low]["sigma"][column]
                at_high = records[high]["sigma"][column]
                # A larger low-cap fourth difference can flag a hand-off
                # contribution. This empirical one-sided bound does not
                # exclude one: smooth curvature and the added non-Limber
                # multipoles also contribute to the high-cap statistic.
                if handoff_margin is not None:
                    self.assertLessEqual(
                        at_low,
                        (1.0 + handoff_margin)*at_high
                        + NONLIMBER_TOL_NOISE_FLOOR,
                        f"{column}: sigma = {at_low:.3e} at cap {low} "
                        f"exceeds (1 + {handoff_margin}) times its "
                        f"{at_high:.3e} at cap {high}: the low-cap fourth "
                        "difference exceeds the regression bound",
                    )
                if noise_bound is not None:
                    self.assertLess(
                        at_low,
                        noise_bound,
                        f"{column}: sigma = {at_low:.3e} at cap {low} is "
                        f"not below {noise_bound}",
                    )
            self._write_stencil_record()

        def test_6_svd_noise(self):
            """The low-rank engine's noise at caps 150 and 200, next to FKEM."""

            # Measure FKEM and SVD at each cap before comparing their noise estimates.
            fkem = {}
            svd = {}
            for lmax in NONLIMBER_TOL_SVD_LMAX:
                fkem[lmax] = self._measure(
                    "FKEM",
                    lmax,
                    (0.0, 0.0),
                )
                svd[lmax] = self._measure(
                    "SVD",
                    lmax,
                    (0.0, 0.0),
                )

            # Keep the printed cap comparison aligned with the computed rows.
            print(
                f"\n  SVD (rank {NONLIMBER_TOL_SVD_RANK}) against FKEM, "
                f"tolerance 0 (rule {svd_rule}, margin {svd_margin}, "
                f"bound {noise_bound}):",
            )

            # The noise table summarizes both methods at every cap.
            rows = []
            for lmax in NONLIMBER_TOL_SVD_LMAX:
                rows.append((f"FKEM cap {lmax}", fkem[lmax]))
                rows.append((f"SVD cap {lmax}", svd[lmax]))
            self._noise_table(rows)

            # Compare each cap's noise with the allowed SVD floor.
            for lmax in NONLIMBER_TOL_SVD_LMAX:
                for column in columns:
                    value = svd[lmax]["sigma"][column]
                    other = fkem[lmax]["sigma"][column]
                    if "not_larger" == svd_rule:
                        self.assertLessEqual(
                            value,
                            (1.0 + svd_margin)*other
                            + NONLIMBER_TOL_NOISE_FLOOR,
                            f"{column}, cap {lmax}: sigma_SVD = "
                            f"{value:.3e} > (1 + {svd_margin}) sigma_FKEM "
                            f"= {other:.3e}",
                        )

                    # The absolute bound applies separately from the relative FKEM
                    # comparison.
                    if "bound" == svd_rule:
                        self.assertLess(
                            value,
                            noise_bound,
                            f"{column}, cap {lmax}: sigma_SVD = "
                            f"{value:.3e} is not below {noise_bound}",
                        )
            self._write_stencil_record()

        def test_7_invalid_tolerance_is_refused(self):
            """A negative or nonfinite tolerance stops with its name.

            The C setter refuses the value with a message and exit(1), so
            each case runs in a fresh python process that imports the
            interface and calls the setter.
            """
            # A fatal native refusal runs in a child so it cannot end the remaining tests.
            import sys

            code = (
                "import sys\n"
                f"import {self.ci.__name__} as ci\n"
                "ci.initial_setup()\n"
                "ci.init_nonlimber_tolerance(gg_tol=float(sys.argv[1]), "
                "gs_tol=float(sys.argv[2]))\n"
                "print('accepted')\n")
            environment = dict(os.environ)
            environment["PYTHONPATH"] = os.pathsep.join(sys.path)
            cases = (
                (
                    "-0.001",
                    "0.01",
                    "gg_tol",
                ),
                (
                    "0.002",
                    "-0.001",
                    "gs_tol",
                ),
                (
                    "nan",
                    "0.01",
                    "gg_tol",
                ),
            )
            for (
                gg_tol,
                gs_tol,
                refused,
            ) in cases:
                completed = run_worker(
                    [
                        sys.executable,
                        "-c",
                        code,
                        gg_tol,
                        gs_tol,
                    ],
                    capture_output=True,
                    text=True,
                    env=environment,
                    timeout=300,
                )
                output = completed.stdout + completed.stderr
                print(
                    f"\n  gg_tol = {gg_tol}, gs_tol = {gs_tol}: return "
                    f"code {completed.returncode}",
                )
                self.assertNotEqual(
                    completed.returncode,
                    0,
                    f"gg_tol = {gg_tol}, gs_tol = {gs_tol} "
                    "was accepted",
                )
                self.assertNotIn("accepted", completed.stdout)
                self.assertIn(
                    f"invalid {refused}",
                    output,
                    f"the refusal does not name {refused}",
                )

        def test_8_accuracy_boost_divides_tolerance(self):
            """The tolerance in use is the setting over 1 + 2 (AB - 1).

            get_nonlimber_tolerance returns what w_gg_tomo and
            w_gammat_tomo use: the setting at AB = 1, a third at AB = 2, a
            fifth at AB = 3, and 0 at every boost when the setting is 0.
            The nonzero setting is the core defaults.
            """

            # Use the resolved production settings as the reference for this check.
            production = self.production
            settings = NONLIMBER_TOL_CORE_DEFAULTS
            rows = []

            # Restore native settings even if an intermediate assertion fails.
            try:
                for boost in (
                    1.0,
                    2.0,
                    3.0,
                ):
                    self.ci.init_accuracy_boost(
                        accuracy_boost=boost,
                        integration_accuracy=production[
                            "integration_accuracy"],
                        **production["probe_integration_factors"],
                    )

                    # Read the effective tolerance after setting the boost, then repeat at
                    # zero tolerance.
                    self.ci.init_nonlimber_tolerance(
                        gg_tol=settings[0],
                        gs_tol=settings[1],
                    )
                    effective = self.ci.get_nonlimber_tolerance()
                    self.ci.init_nonlimber_tolerance(gg_tol=0.0, gs_tol=0.0)
                    zero = self.ci.get_nonlimber_tolerance()
                    rows.append((
                        boost,
                        effective,
                        zero,
                    ))
            finally:
                self._restore_production()

            # Print the read-back tolerances to expose boost-dependent scaling.
            print("\n  tolerances in use (gg, gs) against the accuracy boost:")
            for (
                boost,
                effective,
                zero,
            ) in rows:
                print(
                    f"    boost {boost}: setting {settings} -> "
                    f"({effective[0]:.6g}, {effective[1]:.6g}); setting "
                    f"0 -> {tuple(zero)}",
                )

                # The native divisor changes only above boost one.
                divisor = 1.0
                if 1.0 < boost:
                    divisor = 1.0 + 2.0*(boost - 1.0)
                for index in range(2):
                    self.assertAlmostEqual(
                        effective[index],
                        settings[index]/divisor,
                        delta=1.0e-15*settings[index],
                        msg=f"boost {boost}: tolerance in use "
                            f"{effective[index]} != {settings[index]}/"
                            f"{divisor}",
                    )

                    # A requested zero tolerance must stay exactly zero after boosting.
                    self.assertEqual(
                        zero[index],
                        0.0,
                        f"boost {boost}: a setting of 0 became "
                        f"{zero[index]}",
                    )

        def test_8_boosted_vector_moves_toward_tolerance_zero(self):
            """At AB = 2 the scaled tolerance brings the vector closer to 0's.

            At each boost the fiducial vector at the core defaults is
            compared with the one at tolerance 0 at the same boost, so the
            other boosted tables cancel and only the switching step stays;
            its whitened size delta^T C^-1 delta is printed at AB = 1 and
            AB = 2. The assertion isolates the scaling at AB = 2: the
            vector at the scaled tolerance (a third) is at least as close
            to the tolerance-0 vector as the one at the unscaled tolerance
            (settings times 3, so the tolerance in use is the core
            default). A smaller tolerance can only move a switch to a
            later block, so fewer multipoles keep the Limber value; the
            distance stays equal when no switch moves. Fourier space:
            every distance is 0 (no early exit).
            """
            import numpy as np

            production = self.production
            core = NONLIMBER_TOL_CORE_DEFAULTS
            distances = {}
            try:
                self._fiducial_vector()
                for boost in (1.0, 2.0):
                    self.ci.init_accuracy_boost(
                        accuracy_boost=boost,
                        integration_accuracy=production[
                            "integration_accuracy"],
                        **production["probe_integration_factors"],
                    )
                    self.ci.init_nonlimber_tolerance(gg_tol=0.0, gs_tol=0.0)
                    zero = np.array(self.masked_vector())
                    # 1 + 2 (AB - 1): the divisor of the scaled tolerance
                    divisor = 1.0 + 2.0*(boost - 1.0)
                    for label, factor in (("scaled", 1.0),
                                          ("unscaled", divisor)):
                        if 1.0 == boost and "unscaled" == label:
                            continue
                        self.ci.init_nonlimber_tolerance(
                            gg_tol=core[0]*factor,
                            gs_tol=core[1]*factor,
                        )
                        vector = np.array(self.masked_vector())
                        delta = vector - zero
                        distances[(boost, label)] = float(
                            delta @ self.icov @ delta)
            finally:
                self._restore_production()
            print(
                f"\n  delta^T C^-1 delta to the tolerance-0 vector of the "
                f"same boost: boost 1: {distances[(1.0, 'scaled')]:.4e}; "
                f"boost 2, scaled tolerance: "
                f"{distances[(2.0, 'scaled')]:.4e}, unscaled: "
                f"{distances[(2.0, 'unscaled')]:.4e}",
            )
            if "real" == self.space:
                self.assertLessEqual(
                    distances[(2.0, "scaled")],
                    distances[(2.0, "unscaled")]*(1.0 + 1.0e-9),
                    "the scaled tolerance did not bring the vector closer "
                    "to the one without early exit",
                )
            else:
                for key in distances:
                    self.assertEqual(
                        distances[key],
                        0.0,
                        f"a Fourier vector changed with the "
                        f"tolerance at {key}",
                    )

        def test_9_production_state_restored(self):
            """After the suite the fiducial vector is the first one, bitwise."""
            import numpy as np

            vector = self._fiducial_vector()
            self.assertTrue(
                np.array_equal(vector, self.vector),
                "the fiducial vector after the suite differs from the one "
                "before it: a setting was not restored",
            )

    TestNonLimberTolerance.__name__ = name
    TestNonLimberTolerance.__qualname__ = name
    return TestNonLimberTolerance


# ---- the UV-fraction scale cut of w(theta) ----------------------------------

# The cut grid of the w(theta) scale-cut checks, in h/Mpc at z = 0: the
# grid of the example notebooks, (first, last, count) of log-spaced
# values, then a high cut. A survey resolving still smaller angles can
# specify the bins this cut excludes and check a second, higher endpoint.
W_GG_SCALE_CUT_KMAX_RANGE = (
    0.05,
    1.0,
    12,
)
W_GG_SCALE_CUT_KMAX_HIGH = 20.0
W_GG_SCALE_CUT_ALPHA = 0.05

# The three clustering projections the cut runs on, as likelihood
# overrides: Limber at every multipole, the FKEM non-Limber split and the
# low-rank (SVD) non-Limber engine. The cut follows whichever the
# likelihood selected.
W_GG_SCALE_CUT_ENGINES = {
    "Limber": {"adopt_limber_gg": 1, "nonlimber_lowrank_gg": 0},
    "FKEM": {"adopt_limber_gg": 0, "nonlimber_lowrank_gg": 0},
    "SVD": {"adopt_limber_gg": 0, "nonlimber_lowrank_gg": 1},
}

# Window off, the non-Limber driver differs from w_gg_tomo: the Fourier
# entry it uses below the cap has no early exit, while w_gg_tomo switches
# each bin to Limber once |C_l/C_l^limber - 1| < 0.002. The difference
# is relative to the largest |w| of the lens bin, the scale that stays
# finite where w crosses zero at large angles; it stays below 4e-5 on
# FKEM and SVD in the four real-space projects.
W_GG_SCALE_CUT_NONLIMBER_RTOL = 1.0e-4

# The step splits every mode into an IR or a UV mode, and the projection
# is linear, so w_IR + w_UV = w up to rounding on every engine (the
# low-rank engine forms its UV part as full - IR). The tolerance is
# relative to |w_IR| + |w_UV|, the scale of the two summands (w itself
# can cross zero at large angles).
W_GG_SCALE_CUT_PARTITION_RTOL = 1.0e-12
# the cuts of the partition check: below, inside and above the range
# where the notebooks' cuts bite
W_GG_SCALE_CUT_PARTITION_KMAX = (
    0.1,
    0.3,
    1.0,
)

# The Limber cross-check compares the driver's w_IR with a reference
# built from the exact windowed Limber C_l at every integer multipole.
# The driver interpolates its C_l table linearly in ln l above l = 20,
# so their difference is the table's interpolation error. That error
# enters the Legendre sum at the size of its terms, so it is bounded
# relative to S_i = sum_l |Pl[i, l] C_l|, the sum of the absolute
# terms of angular bin i. w itself is no usable scale: at large angles
# it cancels down to ~2e-3 of S_i near its zero crossing, and a bound
# relative to |w| must be loosened everywhere to cover that one place.
# Measured: up to 2.25e-3 of S_i (des_y3, the largest of the four
# real-space projects; the other three stay at or below 1.1e-3);
# doubling the table nodes (accuracyboost 2) shrinks the window-off
# error fourfold, the signature of linear interpolation.
W_GG_SCALE_CUT_LIMBER_RTOL = 1.0e-2
W_GG_SCALE_CUT_LIMBER_KMAX = 0.3   # h/Mpc at z = 0, the notebooks' panel
# multipoles per call of the reference spectra: the Limber batch holds
# per-node work arrays of size (lens bins) x (multipoles) x (nodes), so
# the integers up to lmax ~ 1e5 go through it in chunks
W_GG_SCALE_CUT_ELL_CHUNK = 2048


def _check_uv_cut(
    cuts,  # dictionary returned by one native cut function
    alpha,  # UV fraction at which a bin is removed
    from_end,  # True for angles, where the largest angles are kept first
):
    """Rebuild the UV fraction and the kept bins at every k_max.

    A mask can be nested and still follow another threshold. This check
    repeats the rule in NumPy from the returned full and IR spectra. It
    keeps consecutive bins while |UV|/(|UV| + |IR|) < alpha, starting at
    the lowest multipole or at the largest angle. A bin that a larger
    k_max removes is also removed at every smaller k_max.

    Arguments:
      cuts     = mapping with full (spectrum, bin) and ir, uv_fraction and
                 mask (spectrum, bin, cut).
      alpha    = UV fraction at which a bin is removed.
      from_end = True when the kept bins are the last ones.

    Raises:
      AssertionError when the fraction or the mask does not follow the rule.
    """
    import numpy as np

    ir = np.array(cuts["ir"])
    uv = np.array(cuts["full"])[:, :, None] - ir
    total = np.abs(uv) + np.abs(ir)
    fraction = np.divide(
        np.abs(uv),
        total,
        out=np.zeros_like(total),
        where=0.0 < total,
    )
    np.testing.assert_allclose(
        actual=np.asarray(cuts["uv_fraction"]),
        desired=fraction,
        rtol=1.e-13,
        atol=0.,
    )

    # cumprod stays 1 until the first failing bin and is 0 after it.
    passed = fraction < alpha
    if from_end:
        passed = passed[:, ::-1]
    keep = np.cumprod(passed, axis=1)
    if from_end:
        keep = keep[:, ::-1]
    # The minimum over all larger cuts makes the masks nested in k_max.
    keep = np.minimum.accumulate(keep[:, :, ::-1], axis=2)[:, :, ::-1]
    np.testing.assert_array_equal(np.array(cuts["mask"]), keep)


def _w_gg_scale_cut_kmax():
    """The cut grid of the w(theta) checks, ascending, in h/Mpc at z = 0.

    Returns:
      numpy array: the log-spaced W_GG_SCALE_CUT_KMAX_RANGE grid
      followed by W_GG_SCALE_CUT_KMAX_HIGH.
    """
    import numpy as np
    (
        first,
        last,
        count,
    ) = W_GG_SCALE_CUT_KMAX_RANGE
    grid = np.geomspace(
        first,
        last,
        count,
    )
    return np.append(grid, W_GG_SCALE_CUT_KMAX_HIGH)


def _w_gg_legendre_kernel(
    theta_min_arcmin,  # lower edge of the angular range, arcmin
    theta_max_arcmin,  # upper edge of the angular range, arcmin
    ntheta,  # number of angular bins
    lmax,  # one past the last multipole of the sum
):
    """The bin-averaged Legendre kernel of w(theta), coded independently.

    w(theta_i) = sum_l Pl[i, l] C_l, with Pl[i, l] the average of
    (2l + 1)/(4 pi) P_l(cos theta) over angular bin i. With x = cos theta
    the antiderivative of P_l is (P_{l+1} - P_{l-1})/(2l + 1), so

        Pl[i, l] = [P_{l+1}(x_lo) - P_{l+1}(x_hi)
                    - P_{l-1}(x_lo) + P_{l-1}(x_hi)]
                   / (4 pi (x_lo - x_hi)),

    where x_lo and x_hi are the cosines of the bin's smaller and larger
    angle (x_lo > x_hi). The Legendre polynomials come from the upward
    recurrence (l + 1) P_{l+1} = (2l + 1) x P_l - l P_{l-1}, which is
    stable for |x| <= 1; the C code uses GSL instead, so the two kernels
    are independent implementations of the same formula.

    The bin edges are log-spaced between theta_min and theta_max, the
    binning of init_binning.

    Arguments:
      theta_min_arcmin = lower edge of the angular range, arcmin.
      theta_max_arcmin = upper edge of the angular range, arcmin.
      ntheta           = number of angular bins.
      lmax             = one past the last multipole of the sum (Ntable.LMAX, the
                         likelihood key lmax).

    Returns:
      numpy array (ntheta, lmax): Pl[i, l], with Pl[:, 0] = 0 (the sum
      starts at l = 1, as in w_gg_tomo).
    """
    import numpy as np
    arcmin = np.pi/10800.0   # one arcmin in radians
    ln_edges = np.linspace(
        np.log(theta_min_arcmin*arcmin),
        np.log(theta_max_arcmin*arcmin),
        ntheta + 1,
    )
    edges = np.exp(ln_edges)
    x_lo = np.cos(edges[:-1])   # cosine of each bin's smaller angle
    x_hi = np.cos(edges[1:])    # cosine of each bin's larger angle

    # P[l] = P_l at the 2*ntheta edge cosines: columns 0 .. ntheta-1 are
    # x_lo, columns ntheta .. 2*ntheta-1 are x_hi
    x = np.concatenate((x_lo, x_hi))
    P = np.empty((lmax + 1, 2*ntheta))
    P[0] = 1.0
    P[1] = x
    for l in range(1, lmax):
        P[l + 1] = ((2*l + 1)*x*P[l] - l*P[l - 1])/(l + 1)

    # dP[l, i] = P_l(x_lo[i]) - P_l(x_hi[i])
    dP = P[:, :ntheta] - P[:, ntheta:]
    kernel = np.zeros((ntheta, lmax))
    width = 4.0*np.pi*(x_lo - x_hi)
    # rows 2 .. lmax of dP are l + 1 for l = 1 .. lmax - 1, rows
    # 0 .. lmax - 2 are l - 1; .T turns (l, bin) into (bin, l)
    kernel[:, 1:lmax] = (dP[2:lmax + 1] - dP[0:lmax - 1]).T/width[:, None]
    return kernel


def w_gg_scale_cut_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    example="example2",  # the key of u.EXAMPLES the checks evaluate
    excluded_at_high_k=(),  # zero-based (lens, angle) pairs at 20 h/Mpc
):
    """Build the class that checks the UV-fraction scale cut of w(theta).

    The cut (arXiv:2603.13031) splits each clustering spectrum as
    C_l = C_l^IR + C_l^UV with a step on the 3D power spectrum at
    k_max/D(z), projects both parts with the Legendre kernel of
    w(theta), and keeps an angular bin while
    |w_UV|/(|w_UV| + |w_IR|) < alpha. The bindings under test:
    w_gg_kwindow_tomo (the driver: w, w_IR or w_UV), w_gg_scale_cuts_tomo
    (the cut on a k_max grid) and C_gg_kwindow_tomo_ells (the windowed
    spectra at given multipoles, used as a reference).

    The cut runs the projection the likelihood selected. One test method
    per engine of W_GG_SCALE_CUT_ENGINES (Limber, FKEM, SVD) builds the
    frozen fiducial of `example` with that engine and checks:
      1. window off, the driver against the data vector's w_gg_tomo:
         bit for bit on the Limber path, within
         W_GG_SCALE_CUT_NONLIMBER_RTOL on the non-Limber engines;
      2. w_IR (keep_ir = 1) plus an independently computed w_UV
         (keep_ir = 0) equals w to W_GG_SCALE_CUT_PARTITION_RTOL;
      4. at 20 h/Mpc the UV fractions and cut mask match the survey's
         expected bins. If any are excluded, also check that all bins
         pass at 1000 h/Mpc;
      5. theta_min does not increase as k_max increases, per lens bin,
         and every row of the mask is the enforced suffix: the kept
         bins of one cut are the largest angles, and each cut keeps
         every bin a smaller cut keeps;
      and that running the cut leaves the model as it was: the next
      ordinary evaluation gives the same data vector bit for bit.
    test_engine_limber_reference adds, on the Limber path:
      3. the driver's w_IR agrees with a reference summed from the
         exact windowed Limber C_l at every integer l and an
         independently coded Legendre kernel, on every angular bin,
         within W_GG_SCALE_CUT_LIMBER_RTOL of sum_l |Pl C_l|, the
         cancellation-free scale of the Legendre sum.
    Runtimes of the driver, the cut and the reference are printed
    (informational, never asserted).

    Arguments:
      u       = the project's cocoa_test_utils module.
      name    = the class name to build (the caller assigns the class to this same
                module-level name).
      example = the key of u.EXAMPLES the checks evaluate; its likelihood must compute
                galaxy clustering in real space.
      excluded_at_high_k = bins expected to reach or exceed alpha at
                           W_GG_SCALE_CUT_KMAX_HIGH. By default all bins pass.

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    class TestWggScaleCut(unittest.TestCase):
        """The UV-fraction scale cut of w(theta) on the frozen fiducial."""

        # the engine of the last build with its model, point, likelihood
        # and masked data vector: an engine lives in the compiled
        # interface's global state, so switching it means a new model
        _engine = None
        _model = None
        _point = None
        _like = None
        _dv = None

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify the frozen state."""
            u.require_cocoa_environment()
            u.verify_frozen()

        @classmethod
        def tearDownClass(cls):
            """Close the retained Cobaya model after the scale-cut checks."""
            if cls._model is not None:
                cls._model.close()
            cls._model = None
            cls._engine = None
            cls._point = None
            cls._like = None
            cls._dv = None

        @classmethod
        def _ensure(cls, engine):
            """Leave the interface at the frozen fiducial with this engine.

            Builds and evaluates a new model when the last one used
            another engine; otherwise the interface already holds the
            state.

            Arguments:
              engine = a key of W_GG_SCALE_CUT_ENGINES.

            Returns:
              the likelihood object of the model (its lmax and angular
              binning are the interface's).
            """

            # Reuse a model only when its engine matches the requested one.
            import numpy as np
            if cls._engine == engine:
                return cls._like

            # Release the previous engine before constructing a new model.
            if cls._model is not None:
                cls._model.close()
            cls._engine = None
            cls._model = None
            cls._point = None
            cls._like = None
            cls._dv = None

            # Load the frozen example and set the requested clustering engine.
            lk_name = u.EXAMPLES[example]["likelihood"]
            print(f"  building model ({example}, NLA, {engine}) ...",
                  flush=True)
            info = u.load_frozen_info(example, tatt=False)
            for key, value in W_GG_SCALE_CUT_ENGINES[engine].items():
                info["likelihood"][lk_name][key] = value

            # Evaluate once before reading the masked vector from the native interface.
            model = u.make_model(info)
            try:
                point = u.build_point(
                    model,
                    example,
                    tatt=False,
                )
                u.evaluate_chi2(model, point)
                ci = _interface(u)
                like = model.likelihood[lk_name]
                vector = np.array(_masked_vector_fn(u, ci)())
            except Exception:
                model.close()
                raise

            # Cache the model and vector together so later calls use matching controls.
            cls._engine = engine
            cls._model = model
            cls._point = point
            cls._like = like
            cls._dv = vector
            return cls._like

        def _engine_checks(self, engine):
            """Checks 1, 2, 4 and 5 and the untouched model, one engine."""
            import time

            import numpy as np
            ci = _interface(u)
            self._ensure(engine)

            # 1. window off against the data vector's w_gg_tomo, read
            # before any cut runs: (ntheta, nbin, nbin), autos on the
            # diagonal
            wgg = np.array(ci.w_gg_tomo())
            start = time.perf_counter()
            full = np.array(ci.w_gg_kwindow_tomo(kmax=-1.0, keep_ir=1))
            elapsed = time.perf_counter() - start
            nbin = full.shape[0]
            print(
                f"    {engine}: driver {elapsed:.3f} s, {nbin} lens "
                f"bins x {full.shape[1]} angular bins",
                flush=True,
            )
            for s in range(nbin):
                reference = wgg[:, s, s]
                if "Limber" == engine:
                    self.assertTrue(
                        np.array_equal(full[s], reference),
                        f"{engine}, lens bin {s}: the window-off driver "
                        "differs from w_gg_tomo (max |difference| = "
                        f"{np.max(np.abs(full[s] - reference)):.3e}); "
                        "its fill no longer repeats w_gg_tomo's",
                    )
                else:
                    scale = np.max(np.abs(reference))
                    worst = float(np.max(np.abs(full[s] - reference))/scale)
                    print(
                        f"    {engine}, lens bin {s}: max |w - w_gg_tomo|"
                        f"/max|w_gg_tomo| = {worst:.2e}",
                        flush=True,
                    )
                    self.assertLess(
                        worst,
                        W_GG_SCALE_CUT_NONLIMBER_RTOL,
                        f"{engine}, lens bin {s}: the window-off driver "
                        f"differs from w_gg_tomo by {worst:.3e} of the "
                        f"bin's largest |w| (limit "
                        f"{W_GG_SCALE_CUT_NONLIMBER_RTOL:.0e})",
                    )

            # 2. the partition
            for kmax in W_GG_SCALE_CUT_PARTITION_KMAX:
                w_ir = np.array(ci.w_gg_kwindow_tomo(kmax=kmax, keep_ir=1))
                w_uv = np.array(ci.w_gg_kwindow_tomo(kmax=kmax, keep_ir=0))
                scale = np.abs(w_ir) + np.abs(w_uv)
                residual = np.abs(w_ir + w_uv - full)
                worst = float(np.max(residual/scale))
                print(
                    f"    {engine}, k_max = {kmax}: max |w_IR + w_UV - w|"
                    f"/(|w_IR| + |w_UV|) = {worst:.3e}",
                    flush=True,
                )
                self.assertTrue(
                    np.all(residual <= W_GG_SCALE_CUT_PARTITION_RTOL*scale),
                    f"{engine}, k_max = {kmax}: w_IR + w_UV misses w by "
                    f"{worst:.3e} of |w_IR| + |w_UV| (limit "
                    f"{W_GG_SCALE_CUT_PARTITION_RTOL:.0e})",
                )

            # 4. and 5., on the cut grid
            kmax = _w_gg_scale_cut_kmax()
            high = len(kmax) - 1
            if excluded_at_high_k:
                kmax = np.append(kmax, 1000.0)
            start = time.perf_counter()
            cuts = ci.w_gg_scale_cuts_tomo(kmax=kmax,
                                           alpha=W_GG_SCALE_CUT_ALPHA)
            elapsed = time.perf_counter() - start
            print(
                f"    {engine}: w_gg_scale_cuts_tomo, {len(kmax)} cuts in "
                f"{elapsed:.2f} s",
                flush=True,
            )
            uv = np.array(cuts["uv_fraction"])
            theta_min = np.array(cuts["theta_min"])   # (nbin, nk)
            mask = np.array(cuts["mask"])             # (nbin, ntheta, nk)
            _check_uv_cut(
                cuts=cuts,
                alpha=W_GG_SCALE_CUT_ALPHA,
                from_end=True,
            )
            # An empty selection stores the upper edge, beyond the last center.
            theta = np.ravel(cuts["theta"])
            kept = mask.any(axis=1)
            first = np.argmax(mask, axis=1)
            np.testing.assert_array_equal(theta_min[kept], theta[first[kept]])
            self.assertTrue(np.all(theta_min[~kept] > theta[-1]))
            self.assertTrue(np.all((0 <= uv) & (uv <= 1)), f"{engine}: invalid UV fraction")
            # Check the fractions and mask independently. A broken mask
            # that drops extra bins must not hide an incorrect UV fraction.
            for index in range(high, len(kmax)):
                fraction = uv[:, :, index]
                expected = np.ones(fraction.shape, dtype=bool)
                if index == high:
                    for lens, angle in excluded_at_high_k:
                        expected[lens, angle] = False
                label = f"{engine}, k_max = {kmax[index]} h/Mpc"
                np.testing.assert_array_equal(
                    fraction < W_GG_SCALE_CUT_ALPHA, expected,
                    err_msg=f"{label}: UV fraction crosses alpha in unexpected bins",
                )
                np.testing.assert_array_equal(mask[:, :, index], expected, err_msg=label)
                print(f"    {label}: max UV fraction = {np.max(fraction):.3e}", flush=True)

            for s in range(theta_min.shape[0]):
                print(
                    f"    {engine}, lens bin {s}: theta_min [arcmin] = "
                      + " ".join(f"{t:.3g}" for t in theta_min[s]),
                    flush=True,
                )
            self.assertTrue(
                np.all(0.0 >= np.diff(theta_min, axis=1)),
                f"{engine}: theta_min grows with k_max in some lens bin: "
                f"{theta_min}",
            )
            # a suffix in theta: along the theta axis a mask row only
            # steps from 0 to 1; nested in k_max: a larger cut keeps at
            # least the bins of a smaller one
            self.assertTrue(
                np.all(0.0 <= np.diff(mask, axis=1)),
                f"{engine}: a mask row is not a suffix in theta",
            )
            self.assertTrue(
                np.all(0.0 <= np.diff(mask, axis=2)),
                f"{engine}: a smaller k_max keeps a bin a larger k_max cuts",
            )

            # the cut leaves the model as it was: the next ordinary
            # evaluation gives the data vector of the build bit for bit
            u.evaluate_chi2(self._model, self._point)
            after = np.array(_masked_vector_fn(u, ci)())
            self.assertTrue(
                np.array_equal(after, self._dv),
                f"{engine}: the data vector after the cut differs from "
                "the one before (max |difference| = "
                f"{np.max(np.abs(after - self._dv)):.3e}); the cut left "
                "state behind",
            )

        def test_engine_fkem(self):
            """FKEM: checks 1, 2, 4 and 5, and the untouched model."""
            self._engine_checks("FKEM")

        def test_engine_limber(self):
            """Limber at every l: checks 1, 2, 4 and 5, and the model."""
            self._engine_checks("Limber")

        def test_engine_limber_reference(self):
            """Check 3: the Limber w_IR against the exact-C_l reference."""
            import time

            import numpy as np
            ci = _interface(u)
            like = self._ensure("Limber")
            kmax = W_GG_SCALE_CUT_LIMBER_KMAX
            lmax = int(like.lmax)

            kernel = _w_gg_legendre_kernel(
                theta_min_arcmin=float(like.theta_min_arcmin),
                theta_max_arcmin=float(like.theta_max_arcmin),
                ntheta=int(like.ntheta),
                lmax=lmax,
            )

            # the exact windowed Limber C_l at l = 1 .. lmax - 1; column
            # 0 (l = 0) stays zero, as in the driver
            start = time.perf_counter()
            cl = None
            for first in range(
                1,
                lmax,
                W_GG_SCALE_CUT_ELL_CHUNK,
            ):
                last = min(first + W_GG_SCALE_CUT_ELL_CHUNK, lmax)
                ells = np.arange(
                    first,
                    last,
                    dtype=float,
                )
                (autos, pairs) = ci.C_gg_kwindow_tomo_ells(
                    kmax=kmax,
                    keep_ir=1,
                    ells=ells,
                )
                autos = np.array(autos)
                if cl is None:
                    cl = np.zeros((autos.shape[0], lmax))
                cl[:, first:last] = autos
            reference = cl @ kernel.T   # (nbin, ntheta)
            elapsed = time.perf_counter() - start
            print(
                f"    reference: exact C_l at {lmax - 1} multipoles, "
                f"{elapsed:.1f} s",
                flush=True,
            )

            w_ir = np.array(ci.w_gg_kwindow_tomo(kmax=kmax, keep_ir=1))
            # the cancellation-free scale of the Legendre sum: the
            # interpolation error of the driver's C_l table enters
            # w_IR at the size of the sum's terms, while w_IR itself
            # cancels toward zero at large angles
            scale = np.abs(cl) @ np.abs(kernel).T
            relative = np.abs(w_ir - reference)/scale
            worst = float(np.max(relative))
            print(
                f"    k_max = {kmax}: max |w_IR - reference|"
                f"/sum_l |Pl C_l| = {worst:.3e}",
                flush=True,
            )
            self.assertLess(
                worst,
                W_GG_SCALE_CUT_LIMBER_RTOL,
                f"k_max = {kmax}: the driver's w_IR differs from the "
                f"exact-C_l reference by {worst:.3e} of the sum of "
                f"absolute Legendre terms (limit "
                f"{W_GG_SCALE_CUT_LIMBER_RTOL:.0e})",
            )

        def test_engine_svd(self):
            """Low-rank SVD: checks 1, 2, 4 and 5, and the untouched model."""
            self._engine_checks("SVD")

    TestWggScaleCut.__name__ = name
    TestWggScaleCut.__qualname__ = name
    return TestWggScaleCut


# ---- the UV-fraction scale cut of the Fourier C_ss and C_gs -----------------

# The cut grid of the C_ss and C_gs scale-cut checks, in h/Mpc at z = 0:
# (first, last, count) of log-spaced values covering the range where the
# notebooks' cuts bite, then one cut far above every scale the band
# centers resolve, where the UV fraction must be small in every band.
# 50 h/Mpc, not 20: the lensing kernel of the lowest source bin reaches
# k > 20 h/Mpc at the highest band (roman_fourier, l = 3398: UV fraction
# up to 7.5e-2 at 20, 5.1e-3 at 50).
SS_GS_SCALE_CUT_KMAX_RANGE = (
    0.05,
    1.0,
    12,
)
SS_GS_SCALE_CUT_KMAX_HIGH = 50.0
SS_GS_SCALE_CUT_ALPHA = 0.05

# The two galaxy-galaxy lensing projections the cut runs on, as likelihood
# overrides: Limber at every band center and the FKEM non-Limber split.
# The cut follows whichever the likelihood selected. Cosmic shear is
# Limber in every configuration (the core has no non-Limber shear
# engine), so its checks run on whichever model is loaded.
SS_GS_SCALE_CUT_GS_ENGINES = {
    "Limber": {"adopt_limber_gs": 1},
    "FKEM": {"adopt_limber_gs": 0},
}

# The step splits every quadrature node (and every FFTLog summand of the
# FKEM sum) into an IR or a UV contribution, and each spectrum is a
# linear sum of them, so C_IR + C_UV = C up to the rounding of the two
# sums. The tolerance is relative to |C_IR| + |C_UV|, the scale of the
# summands (C_gs can pass through zero).
SS_GS_SCALE_CUT_PARTITION_RTOL = 1.0e-12
# the cuts of the partition check: below, inside and above the range
# where the notebooks' cuts bite
SS_GS_SCALE_CUT_PARTITION_KMAX = (
    0.1,
    0.3,
    1.0,
)

# The Limber cross-check of C_ss compares the driver's IR part, with the
# intrinsic alignment switched off, against an independent numpy Limber
# integral: the lensing efficiency from the project's n(z) by cumulative
# trapezoids, P_NL and the growth factor D from CAMB's interpolators, the
# step at k_max/D(z), all on SS_GS_SCALE_CUT_REFERENCE_NZ redshift nodes.
# The two differ by quadrature and interpolation, not physics. The
# difference is the driver's Gauss-Legendre quadrature of an integrand
# the step makes discontinuous: at the frozen integration_accuracy it
# reaches 4.8e-3 (roman_fourier, level 0) and 2.8e-3 (roman_kl, level 1)
# of |C_IR| on a kept band, and it falls to 8e-4 at level 3 and 1.5e-4 at
# level 6, while the reference moves by 2.6e-4 from 8000 to 16000 nodes.
# The tolerance is relative to |C_IR| on the kept bands.
SS_GS_SCALE_CUT_LIMBER_RTOL = 1.0e-2
SS_GS_SCALE_CUT_LIMBER_KMAX = 0.3   # h/Mpc at z = 0, the notebooks' panel
# redshift nodes of the reference integral, uniform from the n(z) table's
# lower edge to its shifted upper edge
SS_GS_SCALE_CUT_REFERENCE_NZ = 8000


def _ss_gs_scale_cut_kmax():
    """The cut grid of the C_ss and C_gs checks, ascending, h/Mpc at z = 0.

    Returns:
      numpy array: the log-spaced SS_GS_SCALE_CUT_KMAX_RANGE grid
      followed by SS_GS_SCALE_CUT_KMAX_HIGH.
    """
    import numpy as np
    (
        first,
        last,
        count,
    ) = SS_GS_SCALE_CUT_KMAX_RANGE
    grid = np.geomspace(
        first,
        last,
        count,
    )
    return np.append(grid, SS_GS_SCALE_CUT_KMAX_HIGH)


def _source_bin_values(
    values,  # {parameter name: value}
    suffix,  # the name part before the bin number, e.g
    nbin,  # the number of source bins
):
    """One nuisance value per source bin, read from a parameter table.

    The likelihoods name a per-source-bin nuisance <survey><suffix><i>,
    with i counting from 1 (roman_M1, ROMAN_KL_DZ_S3); a bin without its
    parameter takes 0, as the likelihood does (params.get(p, 0)).

    Arguments:
      values = {parameter name: value}, the sampled point merged with the model's fixed
               parameters.
      suffix = the name part before the bin number, e.g. "_M" (shear calibration) or
               "_DZ_S" (source photo-z shift).
      nbin   = the number of source bins.

    Returns:
      numpy array (nbin,) of the values, bin 0 first.
    """
    import numpy as np
    pattern = re.compile(re.escape(suffix) + r"([0-9]+)$")
    out = np.zeros(nbin)
    for key, value in values.items():
        found = pattern.search(key)
        if found is None:
            continue
        b = int(found.group(1)) - 1
        if 0 <= b < nbin:
            out[b] = float(value)
    return out


def _ss_limber_reference(
    ci,  # the compiled interface (reads the n(z) file)
    like,  # the likelihood object
    values,  # {parameter name: value} of the evaluated point
    kmax,  # largest wavenumber used in the reference calculation
    ells,  # numpy array (nell,), the band centers
    pairs,  # numpy array (nspec, 2) of source bins (i, j) per row
    nz_nodes,  # number of uniform redshift nodes of the integral
):
    """The Limber C_ss^IR of pure lensing, coded independently in numpy.

    With the intrinsic alignment off, the shear spectrum of source bins
    i and j is the Limber integral

        C_l^ij = F_l int dchi W_i(chi) W_j(chi)/chi^2
                 P_NL((l + 1/2)/chi, z(chi)) Theta(k <= k_max/D(z)),

    with the curved-sky prefactor F_l = l (l - 1)(l + 1)(l + 2)/(l + 1/2)^4
    of cosmolike's shear spectra, the lensing kernel

        W_i(chi) = (3/2) Omega_m (H0/c)^2 chi (1 + z) g_i(chi),
        g_i(chi) = int_z^zmax dz' n_i(z') (1 - chi/chi(z')),

    and Theta the IR step at the redshift's own threshold. g_i is the
    difference A - chi B of two tail integrals of n_i and n_i/chi, each
    a cumulative trapezoid. n_i(z) is the model's curve: the histogram
    heights placed at the cell centers (the file's z column holds the
    left edges), divided by the histogram area, joined by a natural cubic
    spline (scipy here, GSL in cosmolike), zero outside the first and
    last centers, and evaluated at z - Delta z_i (the photo-z shift).
    P_NL and the growth factor D(z) = sqrt(P_lin(z, k_g)/P_lin(0, k_g))
    at the likelihood's growth_k come from CAMB's interpolators, as the
    likelihood reads them. Units: chi in Mpc/h, k in h/Mpc, P in
    (Mpc/h)^3.

    Arguments:
      ci       = the compiled interface (reads the n(z) file).
      like     = the likelihood object (its provider holds CAMB's results at the evaluated
                 point).
      values   = {parameter name: value} of the evaluated point.
      kmax     = the cut at z = 0 in h/Mpc.
      ells     = numpy array (nell,), the band centers.
      pairs    = numpy array (nspec, 2) of source bins (i, j) per row.
      nz_nodes = number of uniform redshift nodes of the integral.

    Returns:
      numpy array (nspec, nell), C_l^IR of every pair.
    """
    import numpy as np
    from scipy.integrate import cumulative_trapezoid
    from scipy.integrate import trapezoid
    from scipy.interpolate import CubicSpline

    c_over_H0 = 2997.92458   # c/H0 in Mpc/h
    provider = like.provider
    h = provider.get_param("H0")/100.0
    omegam = provider.get_param("omegam")

    # the source n(z) table as cosmolike reads it: column 0 = the left
    # edges of uniform cells, one column per source bin after it
    tables = ci.read_redshift_distributions(
        lens_multihisto_file=like.lens_file,
        lens_ntomo=int(like.lens_ntomo),
        source_multihisto_file=like.source_file,
        source_ntomo=int(like.source_ntomo),
    )
    table = np.array(tables[1], dtype=float)
    nbin = table.shape[1] - 1
    z_left = table[:, 0]
    cell = (z_left[-1] - z_left[0])/(len(z_left) - 1)
    centers = z_left + 0.5*cell
    shifts = _source_bin_values(
        values,
        "_DZ_S",
        nbin,
    )

    # the line-of-sight nodes, from the table's lower edge (cosmolike's
    # Limber range starts there) to its upper edge plus the largest
    # positive shift
    z_low = max(float(z_left[0]), 1.0e-6)
    z_high = float(z_left[-1]) + cell + max(0.0, float(np.max(shifts)))
    z = np.linspace(
        z_low,
        z_high,
        nz_nodes,
    )
    # CAMB gives distances only at the redshifts the likelihood requested
    # (its 1D grid z_interp_1D); a cubic spline through them gives chi on
    # the reference nodes
    chi_on_grid = provider.get_comoving_radial_distance(like.z_interp_1D)*h
    chi = CubicSpline(like.z_interp_1D, chi_on_grid)(z)

    # n_i(z) on the nodes: zero outside the spline's support
    nz = np.zeros((nbin, nz_nodes))
    for b in range(nbin):
        heights = table[:, b + 1]
        density = heights/(np.sum(heights)*cell)
        spline = CubicSpline(
            centers,
            density,
            bc_type="natural",
        )
        z_true = z - shifts[b]
        inside = (z_true > centers[0]) & (z_true < centers[-1])
        nz[b, inside] = spline(z_true[inside])

    # tail integrals int_z^z_high: the full integral minus the running
    # one from z_low (cumulative_trapezoid with initial=0 starts at 0)
    total_n = trapezoid(
        nz,
        x=z,
        axis=1,
    )
    total_q = trapezoid(
        nz/chi,
        x=z,
        axis=1,
    )
    tail_n = total_n[:, None] - cumulative_trapezoid(
        nz,
        x=z,
        axis=1,
        initial=0.0,
    )
    tail_q = total_q[:, None] - cumulative_trapezoid(
        nz/chi,
        x=z,
        axis=1,
        initial=0.0,
    )
    efficiency = tail_n - chi*tail_q
    kernel = 1.5*omegam/c_over_H0**2*chi*(1.0 + z)*efficiency

    extrap_kmax = 2.5e2*float(like.accuracyboost)
    p_nonlinear = provider.get_Pk_interpolator(
        ("delta_tot", "delta_tot"),
        nonlinear=True,
        extrap_kmin=1e-6,
        extrap_kmax=extrap_kmax,
    )
    p_linear = provider.get_Pk_interpolator(
        ("delta_tot", "delta_tot"),
        nonlinear=False,
        extrap_kmin=1e-6,
        extrap_kmax=extrap_kmax,
    )
    growth_k = float(getattr(
        like,
        "growth_k",
        0.05,
    ))   # 1/Mpc
    growth = np.sqrt(p_linear.P(z, growth_k)/p_linear.P(0.0, growth_k))
    threshold = kmax/growth   # h/Mpc, per node

    out = np.zeros((len(pairs), len(ells)))
    for n, ell in enumerate(ells):
        prefactor = ell*(ell - 1.0)*(ell + 1.0)*(ell + 2.0)/(ell + 0.5)**4
        k = (ell + 0.5)/chi   # h/Mpc
        keep = k <= threshold
        # P is read only on the kept nodes (k <= k_max/D, well inside
        # CAMB's range); the others contribute zero to the IR part
        power = np.zeros(nz_nodes)
        power[keep] = (p_nonlinear.P(
            z[keep],
            k[keep]*h,
            grid=False,
        )
                       *h**3)
        for s in range(len(pairs)):
            (i, j) = (int(pairs[s][0]), int(pairs[s][1]))
            integrand = kernel[i]*kernel[j]/chi**2*power
            out[s, n] = prefactor*trapezoid(integrand, x=chi)
    return out


def fourier_ss_gs_scale_cut_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    example="example2",  # the key of u.EXAMPLES the checks evaluate
    output_directory=None,  # optional folder for the three saved Fourier cut grids
):
    """Build the class that checks the UV-fraction cut of C_ss and C_gs.

    Split C_ell into infrared and ultraviolet contributions at k_max/D(z).
    Keep consecutive low-ell bands while |C_UV|/(|C_IR| + |C_UV|) < alpha
    (arXiv:2603.13031). Shear uses Limber, galaxy-galaxy lensing uses either
    Limber or FKEM. Each projection checks the same frozen Fourier fiducial:

      1. Unfiltered spectra match the data-vector path bitwise after applying
         the source-bin shear calibration (1 + m) to galaxy-galaxy lensing.
      2. Independently computed IR and UV parts sum to the unfiltered spectrum.
      3. With intrinsic alignments disabled, the separate NumPy Limber shear
         integral reproduces the IR spectrum on retained bands.
      4. At 50 h/Mpc all bands lie below the UV-fraction threshold.
      5. Each pair retains a prefix of bands that grows or stays fixed
         with increasing k_max. The subsequent data vector is bitwise intact.

    The checks report driver timings. SS_GS_SCALE_CUT_PARTITION_RTOL and
    SS_GS_SCALE_CUT_LIMBER_RTOL bound checks 2 and 3, respectively.

    Arguments:
      u                = project test inputs.
      name             = public test class name.
      example          = frozen Fourier cosmic-shear and galaxy-galaxy lensing
                         configuration.
      output_directory = optional destination for native cut grids and configuration.

    Returns:
      a unittest.TestCase subclass named `name`.
    """

    class TestSsGsScaleCut(unittest.TestCase):
        """The UV-fraction scale cut of C_ss and C_gs on the frozen fiducial."""

        # the gs engine of the last build with its model, point,
        # likelihood and masked data vector: the engine lives in the
        # compiled interface's global state, so switching it means a new
        # model
        _engine = None
        _model = None
        _point = None
        _like = None
        _dv = None

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify the frozen state."""
            u.require_cocoa_environment()
            u.verify_frozen()

        @classmethod
        def tearDownClass(cls):
            """Close the retained Cobaya model after the scale-cut checks."""
            if cls._model is not None:
                cls._model.close()
            cls._model = None
            cls._engine = None
            cls._point = None
            cls._like = None
            cls._dv = None

        @classmethod
        def _ensure(cls, engine):
            """Leave the interface at the frozen fiducial with this engine.

            Builds and evaluates a new model when the last one used
            another gs engine; otherwise the interface already holds the
            state. engine = None accepts whichever model is loaded (the
            shear checks do not depend on the gs engine) and builds the
            example's own configuration when none is.

            Arguments:
              engine = a key of SS_GS_SCALE_CUT_GS_ENGINES, or None.

            Returns:
              the likelihood object of the model.
            """

            # A default-engine request may reuse only the cached default model.
            import numpy as np
            if engine is None and cls._model is not None:
                return cls._like
            if engine is not None and cls._engine == engine:
                return cls._like

            # Resolve the requested engine before constructing its model.
            lk_name = u.EXAMPLES[example]["likelihood"]
            label = "default gs engine" if engine is None else engine
            print(f"  building model ({example}, NLA, {label}) ...",
                  flush=True)
            info = u.load_frozen_info(example, tatt=False)

            # Change the galaxy-shear engine only when the caller specified one.
            if engine is not None:
                overrides = SS_GS_SCALE_CUT_GS_ENGINES[engine]
                for key, value in overrides.items():
                    info["likelihood"][lk_name][key] = value

            # Evaluate once before keeping the model and masked vector together.
            if cls._model is not None:
                cls._model.close()
                cls._model = None
                cls._engine = None
                cls._point = None
                cls._like = None
                cls._dv = None
            model = u.make_model(info)
            try:
                point = u.build_point(
                    model,
                    example,
                    tatt=False,
                )
                u.evaluate_chi2(model, point)
                ci = _interface(u)
                like = model.likelihood[lk_name]
                vector = np.array(_masked_vector_fn(u, ci)())
            except Exception:
                model.close()
                raise
            cls._engine = engine
            cls._model = model
            cls._point = point
            cls._like = like
            cls._dv = vector
            return cls._like

        def _point_values(self):
            """Return all fixed and sampled input parameters at the evaluated point."""
            values = dict(self._model.parameterization.constant_params())
            values.update(self._point)
            return values

        def _partition(
            self,
            probe,  # "ss" or "gs" plus the engine, for the messages
            driver,  # the binding (C_ss_kwindow_tomo or C_gs_kwindow_tomo)
            full,  # numpy array (nspec, nell), the window-off spectra
        ):
            """Check C_IR + C_UV against the unfiltered spectrum at three cuts."""
            import numpy as np
            for kmax in SS_GS_SCALE_CUT_PARTITION_KMAX:
                c_ir = np.array(driver(kmax=kmax, keep_ir=1))
                c_uv = np.array(driver(kmax=kmax, keep_ir=0))
                scale = np.abs(c_ir) + np.abs(c_uv)
                residual = np.abs(c_ir + c_uv - full)
                # entries with scale = 0 have residual 0 too; the maximum
                # below skips them
                ratio = np.zeros_like(residual)
                nonzero = 0.0 < scale
                ratio[nonzero] = residual[nonzero]/scale[nonzero]
                worst = float(np.max(ratio))
                print(
                    f"    {probe}, k_max = {kmax}: max |C_IR + C_UV - C|"
                    f"/(|C_IR| + |C_UV|) = {worst:.3e}",
                    flush=True,
                )
                self.assertTrue(
                    np.all(residual <= SS_GS_SCALE_CUT_PARTITION_RTOL*scale),
                    f"{probe}, k_max = {kmax}: C_IR + C_UV misses C by "
                    f"{worst:.3e} of |C_IR| + |C_UV| (limit "
                    f"{SS_GS_SCALE_CUT_PARTITION_RTOL:.0e})",
                )

        def _cut_grid(
            self,
            probe,  # "ss" or "gs" plus the engine, for the messages
            cutter,  # the binding (ss_scale_cuts_tomo or gs_scale_cuts_tomo)
        ):
            """Check the high-k endpoint and nested masks, then return the native grid."""
            import time

            import numpy as np
            kmax = _ss_gs_scale_cut_kmax()
            start = time.perf_counter()
            cuts = cutter(kmax=kmax, alpha=SS_GS_SCALE_CUT_ALPHA)
            elapsed = time.perf_counter() - start
            print(f"    {probe}: {len(kmax)} cuts in {elapsed:.2f} s",
                  flush=True)

            uv = np.array(cuts["uv_fraction"])[:, :, -1]
            print(
                f"    {probe}, k_max = {SS_GS_SCALE_CUT_KMAX_HIGH}: max "
                f"UV fraction = {float(np.max(uv)):.3e}",
                flush=True,
            )
            self.assertTrue(
                np.all(uv < SS_GS_SCALE_CUT_ALPHA),
                f"{probe}, k_max = {SS_GS_SCALE_CUT_KMAX_HIGH} h/Mpc: UV "
                f"fraction up to {float(np.max(uv)):.3e}, not below "
                f"alpha = {SS_GS_SCALE_CUT_ALPHA}",
            )

            lmax = np.array(cuts["lmax"])     # (nspec, nk)
            mask = np.array(cuts["mask"])     # (nspec, nell, nk)
            _check_uv_cut(
                cuts=cuts,
                alpha=SS_GS_SCALE_CUT_ALPHA,
                from_end=False,
            )
            centers = np.ravel(cuts["ell"])[None, :, None]
            np.testing.assert_array_equal(lmax, np.max(mask*centers, axis=1))
            pairs = np.array(cuts["pairs"])   # (nspec, 2)
            for s in range(lmax.shape[0]):
                print(
                    f"    {probe}, pair ({pairs[s][0]}, {pairs[s][1]}): "
                    "l_max = " + " ".join(f"{v:.0f}" for v in lmax[s]),
                    flush=True,
                )
            self.assertTrue(
                np.all(0.0 <= np.diff(lmax, axis=1)),
                f"{probe}: l_max decreases with k_max in some pair: {lmax}",
            )
            # a prefix in l: along the l axis a mask row only steps from
            # 1 to 0; nested in k_max: a larger cut keeps at least the
            # bands of a smaller one
            self.assertTrue(
                np.all(0.0 >= np.diff(mask, axis=1)),
                f"{probe}: a mask row is not a prefix in l",
            )
            self.assertTrue(
                np.all(0.0 <= np.diff(mask, axis=2)),
                f"{probe}: a smaller k_max keeps a band a larger k_max cuts",
            )
            if output_directory is not None:
                import json
                from pathlib import Path

                # Preserve both masks. The proposed UV cut has one prefix per
                # k_max and pair; the survey mask belongs to the data.
                destination = Path(output_directory)
                destination.mkdir(parents=True, exist_ok=True)
                ci = _interface(u)
                module = u.EXAMPLES[example]["frozen_module"]
                frozen = Path(u.FROZEN_DIR) / module
                controls = {}
                for key in (
                    "accuracyboost",
                    "internal_accuracyboost",
                    "integration_accuracy",
                    "integration_accuracy_ss",
                    "integration_accuracy_gs",
                    "integration_accuracy_gg",
                    "nonlimber_accuracyboost",
                    "lmax_nonlimber",
                    "adopt_limber_gs",
                    "adopt_limber_gg",
                ):
                    controls[key] = getattr(self._like, key)
                tag = probe.replace(" ", "_").lower()
                np.savez_compressed(
                    destination / f"fourier_{tag}.npz",
                    probe=probe,
                    likelihood=u.EXAMPLES[example]["likelihood"],
                    frozen_module=module,
                    frozen_sha256=u.sha256_of(frozen),
                    settings_json=json.dumps(controls, sort_keys=True),
                    native_nonlimber_zmax=ci.get_nonlimber_zmax(),
                    native_tolerances_gg_gs=ci.get_nonlimber_tolerance(),
                    survey_mask=ci.get_mask(),
                    survey_mask_file=Path(self._like.mask_file).name,
                    survey_mask_sha256=u.sha256_of(self._like.mask_file),
                    **cuts,
                )
            return cuts

        def _model_untouched(self, probe):
            """The next ordinary evaluation gives the build's data vector.

            Arguments:
              probe = the label of the messages.
            """
            import numpy as np
            ci = _interface(u)
            u.evaluate_chi2(self._model, self._point)
            after = np.array(_masked_vector_fn(u, ci)())
            self.assertTrue(
                np.array_equal(after, self._dv),
                f"{probe}: the data vector after the cut differs from "
                "the one before (max |difference| = "
                f"{np.max(np.abs(after - self._dv)):.3e}); the cut left "
                "state behind",
            )

        def _ggl_checks(self, engine):
            """Checks 1, 2, 4 and 5 of C_gs and the untouched model."""
            import time

            import numpy as np
            ci = _interface(u)
            like = self._ensure(engine)
            probe = f"gs {engine}"

            start = time.perf_counter()
            full = np.array(ci.C_gs_kwindow_tomo(kmax=-1.0, keep_ir=1))
            elapsed = time.perf_counter() - start
            print(
                f"    {probe}: driver {elapsed:.3f} s, {full.shape[0]} "
                f"pairs x {full.shape[1]} band centers",
                flush=True,
            )

            cuts = self._cut_grid(probe, ci.gs_scale_cuts_tomo)
            pairs = np.array(cuts["pairs"])
            self.assertTrue(
                np.array_equal(np.array(cuts["full"]), full),
                f"{probe}: the cut's full spectra differ from the "
                "window-off driver",
            )

            # 1. window off against the gs block of the masked data
            # vector: the block follows cosmic shear, one row of nell
            # entries per ggl pair; a kept entry is C_gs times
            # (1 + m) of its source bin, a masked one is zero
            sizes = ci.compute_data_vector_3x2pt_fourier_sizes()
            start_gs = int(sizes[0])
            nell = full.shape[1]
            nspec = full.shape[0]
            self.assertEqual(
                int(sizes[1]),
                nspec*nell,
                f"{probe}: the gs block has {int(sizes[1])} entries, the "
                f"driver {nspec} x {nell}",
            )
            calibration = _source_bin_values(
                self._point_values(),
                "_M",
                int(like.source_ntomo),
            )
            block = self._dv[start_gs:start_gs + nspec*nell]
            block = block.reshape((nspec, nell))
            expected = np.zeros_like(full)
            for s in range(nspec):
                zs = int(pairs[s][1])
                expected[s] = full[s]*(1.0 + calibration[zs])
            kept = 0.0 != block
            print(
                f"    {probe}: window off vs the gs block, "
                f"{int(kept.sum())} kept entries",
                flush=True,
            )
            self.assertGreater(
                int(kept.sum()),
                0,
                f"{probe}: the gs block is masked entirely, so the "
                "window-off check compares nothing",
            )
            self.assertTrue(
                np.array_equal(block[kept], expected[kept]),
                f"{probe}: the window-off driver differs from the gs "
                "block of the data vector (max |difference| = "
                f"{np.max(np.abs(block[kept] - expected[kept])):.3e}); "
                "its calls no longer repeat the data vector's",
            )

            self._partition(
                probe,
                ci.C_gs_kwindow_tomo,
                full,
            )
            self._model_untouched(probe)

        def test_ggl_fkem(self):
            """C_gs, FKEM: checks 1, 2, 4 and 5, and the untouched model."""
            self._ggl_checks("FKEM")

        def test_ggl_limber(self):
            """C_gs, Limber: checks 1, 2, 4 and 5, and the untouched model."""
            self._ggl_checks("Limber")

        def test_shear(self):
            """C_ss: checks 1, 2, 4 and 5, and the untouched model."""
            import time

            import numpy as np
            ci = _interface(u)
            self._ensure(None)
            probe = "ss"

            start = time.perf_counter()
            full = np.array(ci.C_ss_kwindow_tomo(kmax=-1.0, keep_ir=1))
            elapsed = time.perf_counter() - start
            print(
                f"    {probe}: driver {elapsed:.3f} s, {full.shape[0]} "
                f"pairs x {full.shape[1]} band centers",
                flush=True,
            )

            cuts = self._cut_grid(probe, ci.ss_scale_cuts_tomo)
            pairs = np.array(cuts["pairs"])
            self.assertTrue(
                np.array_equal(np.array(cuts["full"]), full),
                f"{probe}: the cut's full spectra differ from the "
                "window-off driver",
            )

            # 1. window off against C_ss_tomo_limber at the band centers:
            # (EE, BB) cubes (nell, nbin, nbin), the pair (i, j) with
            # i <= j at [:, i, j]; the dict's ell holds the band centers
            # as one column
            ells = np.ascontiguousarray(np.ravel(cuts["ell"]))
            (ee, bb) = ci.C_ss_tomo_limber(l=ells)
            ee = np.array(ee)
            for s in range(full.shape[0]):
                (i, j) = (int(pairs[s][0]), int(pairs[s][1]))
                self.assertTrue(
                    np.array_equal(full[s], ee[:, i, j]),
                    f"{probe}, pair ({i}, {j}): the window-off driver "
                    "differs from C_ss_tomo_limber (max |difference| = "
                    f"{np.max(np.abs(full[s] - ee[:, i, j])):.3e})",
                )

            self._partition(
                probe,
                ci.C_ss_kwindow_tomo,
                full,
            )
            self._model_untouched(probe)

        def test_shear_limber_reference(self):
            """Check 3: the C_ss IR part against the numpy Limber integral."""
            import time

            import numpy as np
            ci = _interface(u)
            like = self._ensure(None)
            # the reference models CAMB's halofit P_NL without baryons,
            # what the likelihood hands cosmolike in these settings
            self.assertEqual(
                int(like.use_emulator),
                0,
                "the Limber reference needs the CAMB path (use_emulator "
                "= 0)",
            )
            self.assertEqual(
                int(like.non_linear_emul),
                2,
                "the Limber reference needs CAMB's halofit "
                "(non_linear_emul = 2)",
            )
            self.assertFalse(
                bool(getattr(
                    like,
                    "external_baryon_suppression",
                    False,
                )),
                "the Limber reference has no baryon suppression",
            )

            # Turn off intrinsic alignment only for this reference.
            nbin = int(like.source_ntomo)
            zeros = np.zeros(nbin)
            try:
                ci.set_nuisance_ia(
                    A1=zeros,
                    A2=zeros,
                    B_TA=zeros,
                )

                kmax = SS_GS_SCALE_CUT_LIMBER_KMAX
                c_ir = np.array(ci.C_ss_kwindow_tomo(kmax=kmax, keep_ir=1))
                cuts = ci.ss_scale_cuts_tomo(
                    kmax=np.array([kmax]),
                    alpha=SS_GS_SCALE_CUT_ALPHA,
                )
                kept = 0.5 < np.array(cuts["mask"])[:, :, 0]
                pairs = np.array(cuts["pairs"])
                ells = np.ravel(cuts["ell"])

                start = time.perf_counter()
                reference = _ss_limber_reference(
                    ci=ci,
                    like=like,
                    values=self._point_values(),
                    kmax=kmax,
                    ells=ells,
                    pairs=pairs,
                    nz_nodes=SS_GS_SCALE_CUT_REFERENCE_NZ,
                )
                elapsed = time.perf_counter() - start
                print(
                    f"    reference: numpy Limber integral on "
                    f"{SS_GS_SCALE_CUT_REFERENCE_NZ} nodes, {elapsed:.1f} s",
                    flush=True,
                )

                relative = np.abs(c_ir - reference)/np.abs(reference)
                worst_kept = float(np.max(relative[kept]))
                worst_all = float(np.max(relative))
                print(
                    f"    k_max = {kmax}: max |C_IR - reference|/|reference| "
                    f"= {worst_kept:.3e} on the {int(kept.sum())} kept bands "
                    f"({worst_all:.3e} on all bands)",
                    flush=True,
                )
                self.assertGreater(
                    int(kept.sum()),
                    0,
                    f"k_max = {kmax}: the cut keeps no band, so the "
                    "cross-check compares nothing",
                )
                self.assertLess(
                    worst_kept,
                    SS_GS_SCALE_CUT_LIMBER_RTOL,
                    f"k_max = {kmax}: the driver's C_IR differs from the "
                    f"numpy Limber integral by {worst_kept:.3e} on a kept "
                    f"band (limit {SS_GS_SCALE_CUT_LIMBER_RTOL:.0e})",
                )

            finally:
                u.evaluate_chi2(self._model, self._point)

            self._model_untouched("ss reference")

    TestSsGsScaleCut.__name__ = name
    TestSsGsScaleCut.__qualname__ = name
    return TestSsGsScaleCut


# ---- the pair-quadrature accuracy checks ------------------------------------

# The cross-pair Gauss-Legendre rule (gg_pair_glrule in cosmo2D.c) has
# 128 + 64*abs(level) nodes per panel, capped at 8192 nodes from level
# 126 on, where level is the likelihood key integration_accuracy. These
# tolerances judge the pair block (the appended gg-cross entries of the
# data vector) against a converged reference.
#
# The default level is an MCMC setting, so it must pass the reference
# rule of every frozen test, |delta chi2| < CHI2_TOLERANCE (0.2). A
# Fisher run raises integration_accuracy; at the project's Fisher level
# the pair block must sit 200 times deeper, and no kept band power (one
# entry of the pair block) may move by more than 1% of its error bar.
# These are accuracy targets on the FIDUCIAL vector at different
# quadrature settings, under one fixed covariance. A Fisher derivative
# divides the difference of nearby parameter points by a step, so a
# small error at the fiducial does not by itself bound the derivative
# error: derivative stability is a separate check, run with the Fisher
# machinery itself.
PAIR_QUADRATURE_FISHER_DCHI2 = 1.0e-3
PAIR_QUADRATURE_FISHER_BAND = 1.0e-2
# The reference must agree with a rule twice as fine to this level, far
# below every other tolerance here, so that the errors measured against
# it are the tested level's own (measured at or below 1e-9 on thin- and
# wide-bin layouts).
PAIR_QUADRATURE_REFERENCE_DCHI2 = 1.0e-8
# Above this delta chi2 the pair-block error falls as nodes are added;
# below it the error oscillates from one rule to the next (the nodes
# move across the integrands' sharp features), so two levels are
# compared only when one of them is above it.
PAIR_QUADRATURE_FLOOR = 1.0e-6
# Set this environment variable to 1 to run the full ladder sweep
# (test_pair_quadrature_ladder). At the factory's default arguments the
# sweep builds eight models per layout; the routine check builds four.
PAIR_QUADRATURE_DEEP_FLAG = "COCOA_PAIR_QUADRATURE_DEEP"


def _pair_block_scores(
    delta,  # theory-vector difference
    icov,  # the masked inverse covariance
    sigma,  # the square root of the covariance diagonal, per entry
    pair,  # boolean mask of the appended gg-cross entries
    used,  # boolean mask of the entries the likelihood keeps
):
    """The delta chi2 of a vector difference, whole and pair block alone.

    The pair and outside scores zero the complementary entries and
    apply the full precision matrix, so they omit the cross term
    2 delta_pair^T C^-1 delta_outside and need not add up to the
    whole-vector score; they locate where the difference sits, not a
    partition of it. The precision matrix is the masked inverse of
    the full covariance, not the inverse of a separately
    marginalized sub-covariance.

    Arguments:
      delta = theory-vector difference (tested level minus reference), the masked layout
              of the likelihood.
      icov  = the masked inverse covariance (zero rows and columns on masked entries).
      sigma = the square root of the covariance diagonal, per entry.
      pair  = boolean mask of the appended gg-cross entries.
      used  = boolean mask of the entries the likelihood keeps.

    Returns:
      (dchi2 of the whole vector, dchi2 of the pair entries alone, the
      largest |delta|/sigma over the kept pair entries, the dchi2 of
      every entry outside the pair block).
    """
    # Separate pair-block error from leakage outside the block under the full inverse covariance.
    import numpy as np
    in_pairs = np.where(
        pair,
        delta,
        0.0,
    )
    outside = np.where(
        pair,
        0.0,
        delta,
    )
    kept = pair & used & (0.0 < sigma)
    band = float(np.max(np.abs(delta[kept])/sigma[kept])) if np.any(kept) else 0.0
    return (
        float(delta @ icov @ delta),
        float(in_pairs @ icov @ in_pairs),
        band,
        float(outside @ icov @ outside),
    )


def pair_quadrature_suite(
    u,  # the project's cocoa_test_utils module
    name,  # the class name to build
    example,  # the key of u.EXAMPLES
    fisher_level=1,  # the integration_accuracy the project's Fisher runs use
    reference_level=30,  # the level of the reference vector
    check_level=62,  # the finer level that shows the reference is converged (deep tier)
    deep_levels=(
        2,
        3,
        6,
        14,
    ),  # the further levels of the deep sweep
):
    """Build the pair-quadrature accuracy class of one layout.

    The class evaluates the frozen fiducial of `example` at several
    values of the likelihood key integration_accuracy, in one process,
    and compares the appended gg-cross block (the cross-bin pair
    spectra) with the same block at `reference_level`.

    test_pair_quadrature (always runs; four models at the default
    arguments) asserts:
      1. the level reaches the pair rule: the pair block at level 0
         differs from the reference;
      2. the sign of the level is ignored: level -1 reproduces level 1
         bit for bit, pair block and every other entry;
      3. the default level passes the MCMC rule against the reference,
         |delta chi2| < CHI2_TOLERANCE, for the whole vector and for
         the pair block;
      4. the next level is no worse than the default: its pair-block
         delta chi2 is at most the default's, unless both sit below
         PAIR_QUADRATURE_FLOOR (both converged);
      5. the Fisher level meets the Fisher tolerances: pair-block
         delta chi2 below PAIR_QUADRATURE_FISHER_DCHI2 and every kept
         pair band within PAIR_QUADRATURE_FISHER_BAND of its error.

    test_pair_quadrature_ladder (runs when the environment variable
    COCOA_PAIR_QUADRATURE_DEEP is 1; eight models at the default
    arguments) adds:
      6. the reference is converged: it agrees with `check_level` to
         PAIR_QUADRATURE_REFERENCE_DCHI2 in the pair block;
      7. every level of the sweep passes the MCMC rule, and every level
         from the Fisher level up meets the Fisher tolerances;
      8. above the floor, every finer level is no worse than the
         default.
    It prints the whole table and, when the environment variable
    COCOA_PAIR_QUADRATURE_RESULTS names a folder, writes it there as
    pair_quadrature_<example>.json.

    Arguments:
      u               = the project's cocoa_test_utils module.
      name            = the class name to build (the caller assigns the class to this same
                        module-level name).
      example         = the key of u.EXAMPLES; its frozen dataset must install a gg-cross
                        pair list.
      fisher_level    = the integration_accuracy the project's Fisher runs use.
      reference_level = the level of the reference vector.
      check_level     = the finer level that shows the reference is converged (deep tier).
      deep_levels     = the further levels of the deep sweep.

    Returns:
      a unittest.TestCase subclass named `name`.

    Raises:
      ValueError unless 0 <= fisher_level < reference_level <
      check_level and every deep level lies below reference_level: a
      higher level is a finer quadrature rule, every assertion measures
      a level against the reference, and only the check level (which
      certifies the reference itself) may sit above it.
    """
    if not (0 <= fisher_level < reference_level < check_level):
        raise ValueError(
            f"pair_quadrature_suite: fisher_level = {fisher_level}, "
            f"reference_level = {reference_level}, check_level = "
            f"{check_level}; they must satisfy 0 <= fisher_level < "
            "reference_level < check_level",
        )
    for level in deep_levels:
        if not (0 <= level < reference_level):
            raise ValueError(
                f"pair_quadrature_suite: deep level {level} must lie in "
                f"[0, reference_level = {reference_level})",
            )

    class TestPairQuadrature(unittest.TestCase):
        """The cross-pair Gauss-Legendre ladder on one frozen layout."""

        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR and verify the frozen state."""
            u.require_cocoa_environment()
            u.verify_frozen()

        def _vectors(self, levels):
            """Evaluate the frozen fiducial at every level, in order.

            Arguments:
              levels = the integration_accuracy values to evaluate.

            Returns:
              (dict level -> masked theory vector, the masked inverse
              covariance, sigma per entry, the pair-block mask, the
              kept-entry mask).
            """
            import numpy as np
            ci = _interface(u)
            # the interface alone decides this: check it before any build
            if not hasattr(ci, "compute_data_vector_3x2pt_fourier_sizes"):
                raise ValueError(
                    f"{example}: the pair quadrature suite needs a Fourier "
                    "project (compute_data_vector_3x2pt_fourier_sizes)",
                )
            masked_vector = _masked_vector_fn(u, ci)
            lk_name = u.EXAMPLES[example]["likelihood"]
            vectors = {}
            icov = sigma = pair = used = None
            for level in levels:
                print(
                    f"  building model ({example}, NLA, "
                    f"integration_accuracy = {level}) ...",
                    flush=True,
                )
                info = u.load_frozen_info(example, tatt=False)
                info["likelihood"][lk_name]["integration_accuracy"] = level
                model = u.make_model(info)
                point = u.build_point(
                    model,
                    example,
                    tatt=False,
                )
                u.evaluate_chi2(model, point)
                vectors[level] = np.array(masked_vector())
                if icov is None:
                    icov = np.array(ci.get_inv_cov_masked())
                    # masked rows of the covariance are zero; the clip
                    # keeps a round-off negative diagonal entry out of
                    # the square root (the kept mask drops sigma = 0)
                    sigma = np.sqrt(
                        np.clip(
                            np.diag(
                        np.array(ci.get_cov_masked())),
                            0.0,
                            None,
                        ),
                    )
                    sizes = ci.compute_data_vector_3x2pt_fourier_sizes()
                    # the cross-pair list is installed by the first
                    # model build, so this check cannot run earlier
                    ggx = _ggx_len(ci)
                    if 0 == ggx:
                        raise ValueError(
                            f"{example}: the frozen dataset installs no "
                            "gg-cross pair list, so there is no pair "
                            "block to test",
                        )
                    start = int(sizes[0]) + int(sizes[1]) + int(sizes[2])
                    pair = np.zeros(len(vectors[level]), dtype=bool)
                    pair[start:start + ggx] = True
                    used = 0.0 < icov.diagonal()
            return (
                vectors,
                icov,
                sigma,
                pair,
                used,
            )

        def _report(
            self,
            vectors,  # prediction vectors included in the check
            icov,  # inverse data covariance
            sigma,  # uncertainty per measured data entry
            pair,  # tomographic pair being tested
            used,  # integration settings used in each comparison
            levels,  # integration accuracy levels compared
        ):
            """Score every level against the reference and print the table.

            Returns:
              dict level -> (dchi2 whole, dchi2 pair block, max band
              |delta|/sigma, dchi2 outside the pair block).
            """

            # All levels are scored against the same reference vector.
            ref = vectors[reference_level]
            scores = {}

            # Print the reference metadata before showing each level's errors.
            print(
                f"\n  pair-quadrature report ({example}, reference "
                f"level {reference_level} = "
                f"{128 + 64*abs(reference_level)} nodes per panel):",
            )
            print(
                "    level  nodes  dchi2 whole   dchi2 pairs   "
                "max |dd|/sigma  dchi2 outside",
            )

            # Return scores in the same order as the tested levels.
            for level in levels:
                if level == reference_level:
                    continue
                score = _pair_block_scores(
                    vectors[level] - ref,
                    icov,
                    sigma,
                    pair,
                    used,
                )

                # Print the computed score on the same row as its level and grid size.
                scores[level] = score
                print(
                    f"    {level:5d}  {128 + 64*abs(level):5d}  "
                    f"{score[0]:.3e}     {score[1]:.3e}     "
                    f"{score[2]:.3e}       {score[3]:.3e}",
                )
            return scores

        def _assert_fisher(
            self,
            scores,  # measured prediction distances for the quadrature settings
            level,  # integration accuracy level being tested
        ):
            """Assert the Fisher tolerances at one level."""
            # Both pair-block error and off-band leakage must meet the Fisher bound.
            self.assertLess(
                scores[level][1],
                PAIR_QUADRATURE_FISHER_DCHI2,
                f"{example}: level {level} leaves pair-block delta chi2 "
                f"= {scores[level][1]:.3e}, above the Fisher tolerance "
                f"{PAIR_QUADRATURE_FISHER_DCHI2:.1e}; a Fisher run needs "
                "a higher integration_accuracy",
            )
            self.assertLess(
                scores[level][2],
                PAIR_QUADRATURE_FISHER_BAND,
                f"{example}: level {level} moves a pair band by "
                f"{scores[level][2]:.3e} of its error, above "
                f"{PAIR_QUADRATURE_FISHER_BAND:.0e}",
            )

        def test_pair_quadrature(self):
            """Default, next and Fisher levels against the reference (checks 1-5)."""
            # Compare each integration rung against a finer reference on identical data rows.
            import numpy as np
            levels = sorted({
                0,
                1,
                fisher_level,
            }) + [-1, reference_level]
            (
                vectors,
                icov,
                sigma,
                pair,
                used,
            ) = self._vectors(levels)
            scores = self._report(
                vectors,
                icov,
                sigma,
                pair,
                used,
                [level for level in levels if -1 != level],
            )

            self.assertFalse(
                np.array_equal(vectors[0][pair], vectors[reference_level][pair]),
                f"{example}: the pair block is identical at levels 0 and "
                f"{reference_level}: integration_accuracy does not reach "
                "the pair rule",
            )
            self.assertTrue(
                np.array_equal(vectors[-1], vectors[1]),
                f"{example}: integration_accuracy = -1 does not reproduce "
                "level 1; the pair rule must read only abs(level)",
            )
            self.assertLess(
                abs(scores[0][0]),
                u.CHI2_TOLERANCE,
                f"{example}: the default level misses the MCMC rule on the "
                f"whole vector: delta chi2 = {scores[0][0]:.3e}",
            )
            self.assertLess(
                abs(scores[0][1]),
                u.CHI2_TOLERANCE,
                f"{example}: the default level misses the MCMC rule on the "
                f"pair block: delta chi2 = {scores[0][1]:.3e}",
            )
            if max(scores[0][1], scores[1][1]) > PAIR_QUADRATURE_FLOOR:
                self.assertLessEqual(
                    scores[1][1],
                    scores[0][1],
                    f"{example}: level 1 ({scores[1][1]:.3e}) is worse "
                    f"than level 0 ({scores[0][1]:.3e}) in the pair block",
                )
            self._assert_fisher(scores, fisher_level)

        @unittest.skipUnless(
            "1" == os.environ.get(PAIR_QUADRATURE_DEEP_FLAG),
            f"set {PAIR_QUADRATURE_DEEP_FLAG}=1 for the full ladder sweep",
        )
        def test_pair_quadrature_ladder(self):
            """The full ladder sweep (checks 6-8)."""
            # Keep the deeper ladder and its saved scores tied to one reference calculation.
            import json
            levels = (sorted({
                0,
                1,
                fisher_level,
                *deep_levels,
            })
                      + [reference_level, check_level])
            (
                vectors,
                icov,
                sigma,
                pair,
                used,
            ) = self._vectors(levels)
            scores = self._report(
                vectors,
                icov,
                sigma,
                pair,
                used,
                levels,
            )

            self.assertLess(
                scores[check_level][1],
                PAIR_QUADRATURE_REFERENCE_DCHI2,
                f"{example}: the reference (level {reference_level}) and "
                f"level {check_level} differ by pair-block delta chi2 = "
                f"{scores[check_level][1]:.3e}; the reference is not "
                "converged",
            )
            sweep = [
                level
                for level in levels
                if level not in (reference_level, check_level)
            ]
            for level in sweep:
                self.assertLess(
                    abs(scores[level][0]),
                    u.CHI2_TOLERANCE,
                    f"{example}: level {level} misses the MCMC rule: "
                    f"delta chi2 = {scores[level][0]:.3e}",
                )
                if level >= fisher_level:
                    self._assert_fisher(scores, level)
            for fine in sweep:
                if 0 >= fine:
                    continue
                if max(scores[0][1], scores[fine][1]) > PAIR_QUADRATURE_FLOOR:
                    self.assertLessEqual(
                        scores[fine][1],
                        scores[0][1],
                        f"{example}: level {fine} ({scores[fine][1]:.3e}) "
                        f"is worse than the default level 0 "
                        f"({scores[0][1]:.3e}) in the pair block",
                    )

            folder = os.environ.get("COCOA_PAIR_QUADRATURE_RESULTS")
            if folder:
                os.makedirs(folder, exist_ok=True)
                path = os.path.join(folder, f"pair_quadrature_{example}.json")
                with open(path, "w") as handle:
                    json.dump(
                        {
                            "example": example,
                            "reference_level": reference_level,
                            "check_level": check_level,
                            "nodes_per_panel": {
                                str(level): 128 + 64*abs(level)
                                for level in levels
                            },
                            "columns": [
                                "dchi2_whole",
                                "dchi2_pairs",
                                "max_band_over_sigma",
                                "dchi2_outside",
                            ],
                            "scores": {
                                str(level): list(score)
                                for level, score in scores.items()
                            },
                        },
                        handle,
                        indent=1,
                    )
                print(f"  wrote {path}")

    TestPairQuadrature.__name__ = name
    TestPairQuadrature.__qualname__ = name
    return TestPairQuadrature
