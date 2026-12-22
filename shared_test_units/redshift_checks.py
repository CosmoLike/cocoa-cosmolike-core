r"""Check how the redshift distribution changes the predicted data vector.

Study scripts call main to compare redshift interpolation conventions
with identical cosmology and mask, then evaluate the saved differences.

How to read this file
---------------------
Start with compare_histogram_reconstructions to see how the same redshift
histogram can produce different predictions. compare_akima_preparation
varies the density of the interpolation grid at fixed covariance.
calculate saves the predictions. compare_saved measures their difference
with that covariance, and audit_and_plot draws the comparison.
For a result that depends on the order of calls, start at build_nz_cache_tests.
"""

import hashlib
import json
import os
import tempfile
import sys
from pathlib import Path
import argparse
import time
import ctypes

import numpy as np
from cobaya.yaml import yaml_load_file
import pytest

from .worker_process import run_worker
from .survey_reporting import load as load_survey_settings


def default_nz_study_output(project_path):
    """Choose the common output directory for the n(z) study stages.

    Arguments: project_path = survey project folder.
    Returns: resolved Path to the study folder below chains/.
    Raises: ValueError for a path that escapes chains/.
    """
    from cosmolike_notebook_utils.caches import checked_chains_path

    return checked_chains_path(
        project=project_path,
        output=Path(project_path) / "chains/nz_reconstruction",
    )


def new_nz_study_output(project_path):
    """Create a unique persistent output folder for one pytest study run.

    Arguments: project_path = survey project folder.
    Returns: absolute Path to the new pytest directory.
    Raises: ValueError for a path outside chains/, OSError on creation failure.
    """
    output = default_nz_study_output(project_path)
    output.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="pytest-", dir=output))



# Compare the two public galaxy n(z) reconstructions on frozen survey data.
#
# The comparison uses the same cosmology, nuisance parameters, mask and
# covariance. It measures a distance between model vectors, not a change in
# chi2 to the observed data. No frozen inputs or references are rewritten.

def _physical_covariance(
    harness,  # project test module under tests/
    project,  # project name supplied by the study
):
    """Read whether this project's selected test inputs carry a survey covariance.

    Arguments:
      harness = the project's test harness module, located under tests/.
      project = project name supplied by the caller.

    Returns:
      True for physical survey covariance; False for a placeholder metric.
    Side effects: none.
    """
    # A placeholder metric must not be described as survey-weighted evidence.
    project_path = Path(harness.__file__).resolve().parents[1]
    if project_path.name != project:
        raise ValueError(
            f"harness belongs to {project_path.name}, not {project}; "
            "pass the matching project name"
        )
    declarations = load_survey_settings(
        project=project_path,
        required=("redshift_physical_covariance",),
    )
    physical = declarations["redshift_physical_covariance"]
    if not isinstance(physical, bool):
        raise ValueError(
            f"{project_path}/tests/survey_test_settings.py must declare "
            "redshift_physical_covariance as True or False"
        )
    return physical


def compare_akima_preparation(
    harness,  # project's cocoa_test_utils object with frozen inputs
    native,  # project's compiled CosmoLike interface
    project,  # project whose likelihood and input data are checked
    example,  # configuration key in the project examples
    integration_accuracy,  # int Numerical level for both reconstructions
    preparation_factor=5,  # int Alternative to compare with three: five or seven
):
    """Compare fixed 3x with 5x or 7x preparation at one frozen survey point.

    The first factor changes the smooth model. Integration accuracy only
    changes its numerical evaluation. Keep the cosmology, signed histogram
    cells, mask and covariance fixed. Switch the live C preparation from
    its factor 3 to the alternative and back to 3; requiring the original
    vector again detects a cache left from the alternative setting.
    Compare the alternative vector with a separately initialized YAML
    model at the same factor.

    Arguments:
      harness = project's cocoa_test_utils helper with frozen example paths
                and model builders.
      native = compiled CosmoLike interface for that project.
      project = survey name used to locate its covariance and output.
      example = key of the frozen NLA configuration.
      integration_accuracy = numerical integration level used for both
                             reconstructions, independent of preparation.
      preparation_factor = alternative factor, 5 or 7; the baseline is 3.

    Returns:
      Tuple of measurement dictionary, full-length model-vector dictionary,
      and inverse covariance with masked rows and columns zeroed. A declared
      placeholder metric has no statistical interpretation. If
      COCOA_NZ_REPORT_DIR is set, the record and vectors are also saved
      under factor-specific filenames.
    """
    if preparation_factor not in (5, 7):
        raise ValueError("Comparison factor must be 5 or 7; baseline is 3")
    physical_covariance = _physical_covariance(harness=harness, project=project)
    name = "five" if 5 == preparation_factor else "seven"
    harness.require_cocoa_environment()
    harness.verify_frozen()
    likelihood_name = harness.EXAMPLES[example]["likelihood"]
    info = harness.load_frozen_info(example=example, tatt=False)
    options = info["likelihood"][likelihood_name]
    options["integration_accuracy"] = integration_accuracy
    options["print_datavector"] = False
    options["photoz_histogram_akima"] = 1
    options["photoz_histogram_akima_factor"] = 3

    model = harness.make_model(info=info)
    try:
        point = harness.build_point(
            model=model,
            example=example,
            tatt=False,
        )
        (
            three,
            inverse,
            _,
        ) = _snapshot(
            harness=harness,
            native=native,
            model=model,
            point=point,
            likelihood_name=likelihood_name,
        )
        likelihood = model.likelihood[likelihood_name]
        boost = float(likelihood.accuracyboost)
        inputs = {}
        for key in (
            "source_file",
            "lens_file",
            "cov_file",
            "mask_file",
            "data_vector_file",
        ):
            filename = getattr(
                likelihood,
                key,
                None,
            )
            if filename is not None:
                path = Path(filename).resolve()
                inputs[key] = {
                    "name": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }

        # This changes neither the histogram values nor the mode flag.
        # It therefore specifically tests the preparation-factor cache key.
        native.init_photoz_histogram_akima(
            enabled=1,
            preparation_factor=preparation_factor,
        )
        (
            alternative_live,
            inverse_live,
            _,
        ) = _snapshot(
            harness=harness,
            native=native,
            model=model,
            point=point,
            likelihood_name=likelihood_name,
        )
        np.testing.assert_array_equal(x=inverse_live, y=inverse)

        native.init_photoz_histogram_akima(enabled=1, preparation_factor=3)
        (
            returned,
            inverse_returned,
            _,
        ) = _snapshot(
            harness=harness,
            native=native,
            model=model,
            point=point,
            likelihood_name=likelihood_name,
        )
        np.testing.assert_array_equal(x=returned, y=three)
        np.testing.assert_array_equal(x=inverse_returned, y=inverse)
    finally:
        model.close()

    # A fresh YAML model must agree with the live switch, including its
    # integration bounds and lens means used by the photo-z stretch.
    options["photoz_histogram_akima_factor"] = preparation_factor
    model = harness.make_model(info=info)
    try:
        repeated_point = harness.build_point(
            model=model,
            example=example,
            tatt=False,
        )
        assert repeated_point == point
        (
            alternative,
            inverse_yaml,
            _,
        ) = _snapshot(
            harness=harness,
            native=native,
            model=model,
            point=point,
            likelihood_name=likelihood_name,
        )
        np.testing.assert_array_equal(x=alternative, y=alternative_live)
        np.testing.assert_array_equal(x=inverse_yaml, y=inverse)
    finally:
        model.close()

    selected = 0.0 < np.diag(inverse)
    np.linalg.cholesky(inverse[np.ix_(selected, selected)])
    np.testing.assert_array_equal(x=inverse[~selected, :], y=0.0)
    difference = alternative - three
    distance = float(difference @ inverse @ difference)
    assert np.isfinite(distance) and 0.0 < distance
    record = {
        "project": project,
        "example": example,
        "point": point,
        "input_files": inputs,
        "integration_accuracy": integration_accuracy,
        "accuracyboost": boost,
        "preparation_factors": [3, preparation_factor],
        "delta_chi2": distance,
        "physical_covariance": physical_covariance,
        "roundtrip_bitwise_equal": True,
        "yaml_live_bitwise_equal": True,
        "inverse_covariance_unchanged": True,
    }
    label = "Delta chi2"
    if not record["physical_covariance"]:
        label = "Identity-covariance distance (not survey Delta chi2)"
    print(f"{project}: 3x -> {preparation_factor}x {label} = {distance:.12g}")
    vectors = {"three": three, name: alternative}

    # Retain the vectors when studying integration refinement. A factor
    # suffix keeps the five- and seven-point runs from overwriting each other.
    output_name = os.environ.get("COCOA_NZ_REPORT_DIR")
    if output_name:
        output = Path(output_name).resolve()
        output.mkdir(parents=True, exist_ok=True)
        stem = output / f"{project}_factor{preparation_factor}"
        stem.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        np.savez_compressed(file=stem.with_suffix(".npz"), **vectors)

    return (
        record,
        vectors,
        inverse,
    )


def _snapshot(
    harness,  # project object that sets up the native checks
    native,  # compiled CosmoLike interface for the project
    model,  # initialized Cobaya model
    point,  # sampled parameter values for this evaluation
    likelihood_name,  # name of the project likelihood in the Cobaya model
):
    """Evaluate one state and copy its vector and masked inverse covariance."""
    chi2 = harness.evaluate_chi2(model=model, point=point)
    likelihood = model.likelihood[likelihood_name]
    if getattr(
        likelihood,
        "has_clusters",
        False,
    ):
        vector = np.array(native.compute_data_vector_cluster_masked(), copy=True)
        inverse = np.array(native.get_inv_cov_masked_cluster(), copy=True)
    else:
        getter = native.compute_data_vector_masked
        if ("fourier" == getattr(
            harness,
            "BINNING_SPACE",
            "real",
        )
                and hasattr(native, "compute_data_vector_fourier_masked")):
            # A dual-space interface keeps the generic name on the
            # real-space layout; band-power projects read a fourier
            # twin - the extended one when an appended gg-cross block
            # is installed, since that is the vector the likelihood
            # scores.
            getter = native.compute_data_vector_fourier_masked
            if hasattr(native,
                       "compute_data_vector_fourier_with_gg_cross_sizes"):
                sizes = (
                    native.compute_data_vector_fourier_with_gg_cross_sizes())
                if 0 < int(sizes[3]):
                    getter = (
                        native.compute_data_vector_fourier_gg_cross_masked)
        vector = np.array(getter(), copy=True)
        inverse = np.array(native.get_inv_cov_masked(), copy=True)
    if not np.all(np.isfinite(vector)) or not np.all(np.isfinite(inverse)):
        raise AssertionError(
            "The n(z) comparison produced a nonfinite vector or covariance",
        )
    return (
        vector,
        inverse,
        float(chi2),
    )


def compare_histogram_reconstructions(
    harness,  # project's cocoa_test_utils object with frozen inputs
    native,  # project's compiled CosmoLike interface
    project,  # project whose likelihood and input data are checked
    example,  # configuration key in the project examples
    integration_accuracy=6,  # numerical level selected by the project test
):
    """Compare two histogram reconstructions at one frozen survey point.

    Select reconstruction mode 0 in YAML, then switch the live compiled
    interface to mode 1 and back to 0. The restored mode-0 prediction must
    match the first one bit for bit; otherwise a C cache kept mode-1 data.
    The first histogram preparation factor remains 3 at every level.

    Arguments:
      harness = project's cocoa_test_utils helper with its frozen example.
      native = compiled CosmoLike interface for that project.
      project = survey name used to locate its covariance and output.
      example = key of the frozen NLA configuration.
      integration_accuracy = numerical level selected by the project test;
                             level 6 uses 4096 nodes per physical Limber
                             panel to reproduce the refined reference.

    Returns:
      Dictionary with the model-vector distance, inputs and settings. If
      COCOA_NZ_REPORT_DIR is set, the full vectors and record are also saved.
      A placeholder-covariance distance is only a software diagnostic.
    """
    harness.require_cocoa_environment()
    physical_covariance = _physical_covariance(harness=harness, project=project)
    harness.verify_frozen()
    likelihood_name = harness.EXAMPLES[example]["likelihood"]
    info = harness.load_frozen_info(example=example, tatt=False)
    options = info["likelihood"][likelihood_name]
    options["integration_accuracy"] = integration_accuracy
    options["print_datavector"] = False
    # Omission exercises the public YAML default rather than injecting zero.
    options.pop("photoz_histogram_akima", None)
    model = harness.make_model(info=info)
    point = harness.build_point(
        model=model,
        example=example,
        tatt=False,
    )
    try:
        (
            original,
            inverse,
            original_chi2,
        ) = _snapshot(
            harness=harness,
            native=native,
            model=model,
            point=point,
            likelihood_name=likelihood_name,
        )
        likelihood = model.likelihood[likelihood_name]
        assert 0 == likelihood.photoz_histogram_akima
        inputs = {}
        for key in (
            "source_file",
            "lens_file",
            "cov_file",
            "mask_file",
            "data_vector_file",
        ):
            filename = getattr(
                likelihood,
                key,
                None,
            )
            if filename is not None:
                path = Path(filename).resolve()
                inputs[key] = {
                    "name": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
        boost = float(likelihood.accuracyboost)
        source_file = str(likelihood.source_file)
        lens_file = str(likelihood.lens_file)

        # Changing only the native selector must update the n(z), integration
        # limits, lens means and every dependent projection on this same model.
        native.init_photoz_histogram_akima(enabled=1)
        (
            akima_live,
            inverse_live,
            _,
        ) = _snapshot(
            harness=harness,
            native=native,
            model=model,
            point=point,
            likelihood_name=likelihood_name,
        )
        np.testing.assert_array_equal(x=inverse_live, y=inverse)
        native.init_photoz_histogram_akima(enabled=0)
        (
            returned,
            inverse_returned,
            _,
        ) = _snapshot(
            harness=harness,
            native=native,
            model=model,
            point=point,
            likelihood_name=likelihood_name,
        )
        np.testing.assert_array_equal(
            x=returned,
            y=original,
            err_msg="0 -> 1 -> 0 changed the original vector",
        )
        np.testing.assert_array_equal(x=inverse_returned, y=inverse)
    finally:
        model.close()

    # A separately initialized YAML opt-in must reproduce the live switch.
    # This catches a missing YAML -> likelihood -> C binding even when the
    # native setter itself works correctly.
    options["photoz_histogram_akima"] = 1
    model = harness.make_model(info=info)
    try:
        point_again = harness.build_point(
            model=model,
            example=example,
            tatt=False,
        )
        assert point_again == point
        (
            akima,
            inverse_yaml,
            akima_chi2,
        ) = _snapshot(
            harness=harness,
            native=native,
            model=model,
            point=point_again,
            likelihood_name=likelihood_name,
        )
        np.testing.assert_array_equal(x=inverse_yaml, y=inverse)
        np.testing.assert_array_equal(
            x=akima,
            y=akima_live,
            err_msg="YAML Akima differs from the live selector",
        )
    finally:
        model.close()

    # Masked entries have zero rows/columns in this interface. Check the
    # selected covariance metric before using it for the model distance.
    selected = 0.0 < np.diag(inverse)
    metric = inverse[np.ix_(selected, selected)]
    np.linalg.cholesky(metric)
    np.testing.assert_array_equal(x=inverse[~selected, :], y=0.0)
    delta = akima - original
    distance = float(delta @ inverse @ delta)
    assert np.isfinite(distance) and 0.0 < distance, "The reconstruction selector had no effect"
    record = {
        "project": project,
        "example": example,
        "alignment": "NLA",
        "integration_accuracy": integration_accuracy,
        "accuracyboost": boost,
        "histogram_preparation_factor": 3,
        "input_control"
            : "unchanged frozen histograms; no clipping or resampling in the test",
        "input_files": inputs,
        "point": point,
        "delta_chi2": distance,
        "chi2_to_data_original": original_chi2,
        "chi2_to_data_akima": akima_chi2,
        "full_vector_size": int(original.size),
        "selected_vector_size": int(np.count_nonzero(selected)),
        "physical_covariance": physical_covariance,
        "default_roundtrip_bitwise_equal": True,
        "yaml_and_live_selection_bitwise_equal": True,
        "inverse_covariance_unchanged": True,
    }
    label = "Delta chi2"
    if not record["physical_covariance"]:
        label = "Identity-covariance software distance (not survey Delta chi2)"
    print(f"\n{project}: {label} = {distance:.12g}")
    print(f"  integration_accuracy={integration_accuracy}, accuracyboost={boost:g}")
    print("  YAML selection and 0 -> 1 -> 0 round trip: bitwise agreement")
    areas, area_arrays = histogram_probability_audit(
        native=native,
        source_file=source_file,
        lens_file=lens_file,
    )
    record["probability_audit"] = areas
    output_name = os.environ.get("COCOA_NZ_REPORT_DIR")
    if output_name:
        output = Path(output_name).resolve()
        output.mkdir(parents=True, exist_ok=True)
        stem = output / project
        stem.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
        np.savez_compressed(
            file=stem.with_suffix(".npz"),
            original=original,
            akima=akima,
            inverse_covariance=inverse,
            mask=selected,
            **area_arrays,
        )
    return record


def histogram_probability_audit(
    native,  # compiled CosmoLike interface for the project
    source_file,  # source redshift distribution file
    lens_file,  # lens redshift distribution file
    preparation_factors=(3,),  # refinements of the input redshift histogram
    accuracyboost=1.0,  # native table-density multiplier
):
    """Integrate the compiled curves over every original Z_LOW histogram cell.

    Shifts and stretch are reset, so this measures reconstruction alone. The
    optional preparation_factors select fixed histogram models; accuracyboost
    sets only their final lookup density (and the default cubic's second
    fit). The integration partition splits at every reader knot, so each
    subinterval holds one polynomial piece: a two-point Gauss rule integrates
    a cubic exactly, and a four-point rule independently checks the
    partition. No Limber or cosmology is involved. Returns per-distribution
    metrics and arrays suitable for area plots.

    Side effects: each arm calls native.initial_setup, installs its own
    accuracy settings and redshift distributions, and leaves that state in
    the shared compiled library - the caller's previously initialized model
    is NOT restored. A caller that needs its own configuration afterwards
    must reinitialize it completely.
    """
    import ctypes

    library = ctypes.CDLL(str(Path(native.__file__).resolve()))
    tables = {}
    for sample, filename in (("source", source_file), ("lens", lens_file)):
        tables[sample] = np.loadtxt(fname=filename)
    arrays = {}
    rows = []
    if not preparation_factors or any(
        factor not in (
            3,
            5,
            7,
        )
        for factor in preparation_factors
    ):
        raise ValueError("Choose preparation factors from 3, 5 and 7")
    if 1 > accuracyboost:
        raise ValueError("The probability audit requires accuracyboost >= 1")
    arms = [(0, "original")]
    names = {
        3: "three",
        5: "five",
        7: "seven",
    }
    for factor in preparation_factors:
        label = "akima" if 1 == len(preparation_factors) else names[factor]
        arms.append((factor, label))
    final_factor = int(np.ceil(5 * accuracyboost))
    for factor, arm in arms:
        enabled = int(0 != factor)
        native.initial_setup()
        native.init_accuracy_boost(accuracy_boost=accuracyboost, integration_accuracy=0)
        native.init_photoz_histogram_akima(
            enabled=enabled,
            preparation_factor=max(factor, 3),
        )
        native.init_redshift_distributions_from_files(
            lens_multihisto_file=str(lens_file),
            lens_ntomo=tables["lens"].shape[1] - 1,
            source_multihisto_file=str(source_file),
            source_ntomo=tables["source"].shape[1] - 1,
        )
        for sample in ("source", "lens"):
            table = tables[sample]
            z = table[:, 0]
            count = z.size
            edges = np.append(z, z[-1] + z[-1] - z[-2])
            if 0 == enabled:
                lower = max(z[0], 1.e-5)
                upper = z[-1] + (z[-1] - z[0]) / (count - 1)
                width = (upper - lower) / count
                knots = np.linspace(
                    start=lower + .5 * width + 1.e-15,
                    stop=lower + (count - .5) * width - 1.e-15,
                    num=final_factor * count + 1,
                )
            else:
                prepared = factor * count
                width = (edges[-1] - edges[0]) / prepared
                refinement = int(np.ceil(max(4, final_factor) / factor))
                node_count = refinement * (prepared + 1) + 1
                knots = edges[0] - .5 * width + np.arange(node_count) * width / refinement
            inside = (knots > edges[0]) & (knots < edges[-1])
            partition = np.unique(np.concatenate((edges, knots[inside])))
            centres = .5 * (partition[:-1] + partition[1:])
            half_widths = .5 * np.diff(partition)
            cells = np.searchsorted(
                edges,
                centres,
                side="right",
            ) - 1
            cells = np.minimum(cells, count - 1)
            target = table[:, 1:].T * np.diff(edges)[None, :]
            target /= np.sum(target, axis=1)[:, None]
            reader = getattr(library, "nz_" + sample + "_photoz")
            reader.argtypes = [ctypes.c_double, ctypes.c_int]
            reader.restype = ctypes.c_double
            # The quadrature arrays: s labels subintervals (split at
            # every histogram edge and reader knot), q labels the Gauss
            # nodes inside one subinterval. positions[s, q] =
            # centres[s] + half_widths[s]*nodes[q] has shape
            # (n_subintervals, order). The reader returns n(z), a
            # density per unit redshift, so the subinterval area is
            # a_s = half_widths[s] * sum_q weights[q] * n(z_sq); the
            # half-width is the Jacobian of mapping the [-1, 1] Gauss
            # nodes onto the subinterval. cells[s] names the original
            # histogram cell containing subinterval s, so bincount adds
            # the areas back into input cells: each bins row has shape
            # (n_input_cells,), and the stacked result
            # (n_tomographic_bins, n_input_cells).
            masses = []
            for order in (2, 4):
                nodes, weights = np.polynomial.legendre.leggauss(deg=order)
                positions = centres[:, None] + half_widths[:, None] * nodes[None, :]
                bins = []
                for tomo in range(table.shape[1] - 1):
                    # This diagnostic uses the exported production reader,
                    # avoiding a second implementation of its spline rules.
                    values = np.fromiter(
                        (reader(float(x), tomo) for x in positions.flat),
                        dtype=float,
                        count=positions.size,
                    )
                    values = values.reshape(positions.shape)
                    areas = half_widths * (values @ weights)
                    bins.append(np.bincount(
                        cells,
                        weights=areas,
                        minlength=count,
                    ))
                masses.append(np.asarray(bins))
            np.testing.assert_allclose(
                actual=masses[0],
                desired=masses[1],
                atol=2.e-13,
                rtol=0.0,
            )
            # Total area and redistribution are separate questions: a
            # curve can integrate to one while moving mass between
            # cells, or keep the relative cell weights while losing
            # total area. total is the integral over the table's
            # support; normalized renormalizes it to one before the
            # cell-by-cell comparison with the target.
            actual = masses[1]
            total = np.sum(actual, axis=1)
            normalized = actual / total[:, None]
            prefix = sample + "_" + arm
            arrays[prefix + "_edges"] = edges
            arrays[prefix + "_target"] = target
            arrays[prefix + "_areas"] = actual
            query = np.linspace(
                start=edges[0],
                stop=edges[-1],
                num=4001,
            )
            curves = []
            for tomo in range(table.shape[1] - 1):
                curves.append(
                    np.fromiter(
                        (reader(float(x), tomo) for x in query),
                        dtype=float,
                        count=query.size,
                    ),
                )
                # bin_redistribution_pct: the 50 is 100/2, percent of
                # half the L1 difference. For nonnegative normalized
                # cells, half the sum of |changes| is exactly the
                # fraction of mass moved between cells (each transfer
                # counts once as a loss and once as a gain). With
                # signed cells - negative_input_cells counts them in
                # the raw table - it stays half an L1 difference, not
                # a probability fraction.
                rows.append(
                    {
                        "sample": sample,
                        "arm": arm,
                        "tomographic_bin": tomo + 1,
                        "total_area": float(total[tomo]),
                        "total_area_error_pct": float(100 * (total[tomo] - 1)),
                        "bin_redistribution_pct": float(
                            50 * np.sum(np.abs(normalized[tomo] - target[tomo])),
                        ),
                        "negative_input_cells": int(
                            np.count_nonzero(0.0 > table[:, tomo + 1]),
                        ),
                        "two_vs_four_point_max_difference": float(
                            np.max(np.abs(masses[0][tomo] - actual[tomo])),
                        ),
                    },
                )
            arrays[prefix + "_z"] = query
            arrays[prefix + "_density"] = np.asarray(curves)
    _sample_histogram_edge(
        native=native,
        source_file=source_file,
        lens_file=lens_file,
        rows=rows,
        arrays=arrays,
        arms=arms,
        accuracyboost=accuracyboost,
    )
    return {
        "final_grid_factor": final_factor,
        "shift": 0,
        "lens_stretch": 1,
        "rows": rows,
    }, arrays


def _sample_histogram_edge(
    native,  # compiled CosmoLike interface for the project
    source_file,  # source redshift distribution file
    lens_file,  # lens redshift distribution file
    rows,  # redshift-bin audit results used to select the edge
    arrays,  # output arrays receiving the dense samples
    arms,  # histogram preparations compared at the selected edge
    accuracyboost,  # native table-density multiplier
):
    """Add dense C-reader samples of one interior transition for the figure.

    Choose the distribution with the largest original-bin redistribution,
    then its largest interior density jump. The full-domain samples alone
    can undersample a close-up. No spline is fitted to those plotted points.
    """
    import ctypes

    originals = []
    for row in rows:
        if "original" == row["arm"]:
            originals.append(row)
    # Match the plotter's selection: the original cubic's largest all-cell
    # redistribution determines the distribution, independently of Akima.
    selected = originals[0]
    for row in originals[1:]:
        if row["bin_redistribution_pct"] > selected["bin_redistribution_pct"]:
            selected = row
    sample = selected["sample"]
    tomo = selected["tomographic_bin"] - 1
    prefix = sample + "_original"
    edges = arrays[prefix + "_edges"]
    heights = arrays[prefix + "_target"][tomo] / np.diff(edges)
    # The largest adjacent density jump locates an interior input edge.
    # Its index is one above the left cell's index. Two cells before and
    # three after supply context; clipping to the input bounds explains
    # shorter windows near the first or last cell. Keep this rule aligned
    # with plot_nz_four_reconstructions so the saved samples fill its axes.
    cell = int(np.argmax(np.abs(np.diff(heights)))) + 1
    left = max(0, cell - 2)
    right = min(heights.size, cell + 3)
    query = np.linspace(
        start=edges[left],
        stop=edges[right],
        num=2001,
    )
    library = ctypes.CDLL(str(Path(native.__file__).resolve()))
    reader = getattr(library, "nz_" + sample + "_photoz")
    reader.argtypes = [ctypes.c_double, ctypes.c_int]
    reader.restype = ctypes.c_double
    source_count = np.loadtxt(fname=source_file).shape[1] - 1
    lens_count = np.loadtxt(fname=lens_file).shape[1] - 1
    for factor, arm in arms:
        native.initial_setup()
        native.init_accuracy_boost(accuracy_boost=accuracyboost, integration_accuracy=0)
        native.init_photoz_histogram_akima(
            enabled=int(0 != factor),
            preparation_factor=max(factor, 3),
        )
        native.init_redshift_distributions_from_files(
            lens_multihisto_file=str(lens_file),
            lens_ntomo=lens_count,
            source_multihisto_file=str(source_file),
            source_ntomo=source_count,
        )
        prefix = sample + "_" + arm
        # Reinitializing for the close-up must recover exactly the curve
        # used for the area audit, not a differently configured reader.
        previous = arrays[prefix + "_z"]
        check = np.fromiter(
            (reader(float(z), tomo) for z in previous),
            dtype=float,
            count=previous.size,
        )
        np.testing.assert_array_equal(x=check, y=arrays[prefix + "_density"][tomo])
        arrays[prefix + "_zoom_z"] = query
        arrays[prefix + "_zoom_density"] = np.fromiter(
            (reader(float(z), tomo) for z in query),
            dtype=float,
            count=query.size,
        )


# Run an opt-in study of n(z) interpretation and numerical refinement.
#
# The physical inputs come from the project's stored NLA point of the
# example argument ("example2", the 3x2pt entry of most projects, by
# default; a project whose EXAMPLES table names its flagship
# combination differently passes that key).
# Only accuracyboost and integration_accuracy are taken from today's likelihood
# YAML for the default arm. The refined arms compare the original midpoint
# curve with fixed 3/5/7-point histogram preparation followed by Akima.
#
# This is a model sensitivity study, not a frozen-output regression. Structural
# checks require finite vectors, an unchanged covariance, and a reproducible
# switch back to the original curve; no expected Delta chi2 is asserted.

def calculate(harness, native, project, output, part, boost=5.0, level=7,
              example="example2"):
    """Save one default or refined calculation without overwriting a result.

    Arguments:
        harness, native: Project test utilities and compiled interface.
        project: Survey name matched to the harness's declared covariance input.
        output: Destination directory, outside the stored test inputs.
        part: 'defaults' evaluates original only; 'refined' evaluates four curves.
        boost, level: Refined interpolation and integration settings.
        example: Key of the harness EXAMPLES table whose stored NLA
            point and likelihood supply the physical inputs.

    Returns:
        The measurement dictionary. The adjacent NPZ holds model vectors;
        inverse_covariance.npz stores the common masked inverse covariance once.
    """
    if not _physical_covariance(harness=harness, project=project):
        raise ValueError(
            f"{project} test inputs use a placeholder covariance; "
            "choose a case with a physical survey covariance"
        )
    if part not in ("defaults", "refined") or level not in range(8) or boost < 1:
        raise ValueError("Use defaults/refined, boost >= 1 and level between 0 and 7")
    output = Path(output).resolve()
    stem = output / part
    if stem.with_suffix(".json").exists() or stem.with_suffix(".npz").exists():
        raise FileExistsError(f"Preserve existing results: choose a new output for {stem}")

    harness.require_cocoa_environment()
    harness.verify_frozen()
    name = harness.EXAMPLES[example]["likelihood"]
    project_root = Path(harness.__file__).resolve().parents[1]
    defaults_path = project_root / "likelihood" / (name.split(".")[-1] + ".yaml")
    defaults = yaml_load_file(file_name=str(defaults_path))
    if part == "defaults":
        boost = float(defaults["accuracyboost"])
        level = int(defaults["integration_accuracy"])

    info = harness.load_frozen_info(example=example, tatt=False)
    options = info["likelihood"][name]
    options.update(
        photoz_histogram_akima=0,
        accuracyboost=boost,
        integration_accuracy=level,
        print_datavector=False,
    )
    arms = (("original", 0),)
    if part == "refined":
        arms = (("original", 0), ("three", 3), ("five", 5), ("seven", 7))

    started = time.monotonic()
    model = harness.make_model(info=info)
    vectors = {}
    try:
        point = harness.build_point(model=model, example=example, tatt=False)
        likelihood = model.likelihood[name]
        inputs = {}
        for key in ("source_file", "lens_file", "cov_file", "mask_file", "data_vector_file"):
            filename = getattr(likelihood, key, None)
            if filename is not None:
                path = Path(filename).resolve()
                inputs[key] = {
                    "name": path.name,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }

        inverse = None
        for label, factor in arms:
            native.init_photoz_histogram_akima(
                enabled=int(factor != 0), preparation_factor=max(factor, 3))
            vector, current_inverse, _ = _snapshot(
                harness=harness, native=native, model=model, point=point,
                likelihood_name=name)
            if inverse is None:
                inverse = current_inverse
            else:
                np.testing.assert_array_equal(x=current_inverse, y=inverse)
            vectors[label] = vector
            print(f"{project}: {part}, {label} complete", flush=True)

        if part == "refined":
            # A repeated physical model must recover the same vector after
            # changing reconstruction; otherwise the comparison mixes cache states.
            native.init_photoz_histogram_akima(enabled=0)
            returned, current_inverse, _ = _snapshot(
                harness=harness, native=native, model=model, point=point,
                likelihood_name=name)
            np.testing.assert_array_equal(x=returned, y=vectors["original"])
            np.testing.assert_array_equal(x=current_inverse, y=inverse)
    finally:
        model.close()

    selected = np.diag(inverse) > 0
    np.linalg.cholesky(inverse[np.ix_(selected, selected)])
    distances = {}
    if part == "refined":
        for left, right in (("original", "three"), ("three", "five"),
                            ("three", "seven"), ("five", "seven")):
            delta = vectors[right] - vectors[left]
            distances[left + "_to_" + right] = float(delta @ inverse @ delta)

    record = {
        "project": project,
        "part": part,
        "point": point,
        "input_files": inputs,
        "accuracyboost": boost,
        "integration_accuracy": level,
        "defaults_yaml_sha256": hashlib.sha256(defaults_path.read_bytes()).hexdigest(),
        "interface_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        "study_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "delta_chi2": distances,
        "elapsed_seconds": time.monotonic() - started,
        "thread_environment": {},
    }
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        record["thread_environment"][key] = os.environ.get(key)
    output.mkdir(parents=True, exist_ok=True)
    covariance_path = output / "inverse_covariance.npz"
    if covariance_path.exists():
        with np.load(file=covariance_path) as saved:
            np.testing.assert_array_equal(x=inverse, y=saved["inverse_covariance"])
    else:
        np.savez_compressed(file=covariance_path, inverse_covariance=inverse)
    record["inverse_covariance_sha256"] = hashlib.sha256(
        covariance_path.read_bytes()).hexdigest()
    np.savez_compressed(file=stem.with_suffix(".npz"), **vectors)
    stem.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def compare_saved(output):
    """Measure original default versus original refined with identical inputs.

    Both files must be produced with the same binary and stored physical point.
    The distance uses the supplied survey covariance, not a difference in fits.
    """
    # Default and refined vectors must share inputs and the same covariance bytes.
    output = Path(output).resolve()
    default = json.loads((output / "defaults.json").read_text())
    refined = json.loads((output / "refined.json").read_text())
    for key in ("project", "point", "input_files", "interface_sha256",
                "inverse_covariance_sha256"):
        if default[key] != refined[key]:
            raise ValueError(f"Default and refined records disagree in {key}")
    covariance_path = output / "inverse_covariance.npz"
    if hashlib.sha256(covariance_path.read_bytes()).hexdigest() != default["inverse_covariance_sha256"]:
        raise ValueError("The saved inverse covariance fingerprint changed")
    with np.load(file=output / "defaults.npz") as first:
        with np.load(file=output / "refined.npz") as second:
            with np.load(file=output / "inverse_covariance.npz") as covariance:
                inverse = covariance["inverse_covariance"]
            delta = second["original"] - first["original"]
            distance = float(delta @ inverse @ delta)
    report = {
        "project": default["project"],
        "default_accuracyboost": default["accuracyboost"],
        "default_integration_accuracy": default["integration_accuracy"],
        "refined_accuracyboost": refined["accuracyboost"],
        "refined_integration_accuracy": refined["integration_accuracy"],
        "original_default_to_refined": distance,
        "reconstruction_distances": refined["delta_chi2"],
    }
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def audit_and_plot(harness, native, project, output):
    """Integrate all four compiled reconstructions over the original input cells.

    This uses unshifted histograms, not the nuisance-shifted fiducial vectors.
    Every piecewise-cubic segment is integrated independently, so narrow edge
    transitions cannot be missed by a quadrature rule spanning many cells.
    """
    # Recheck histogram hashes before assigning normalization error to interpolation.
    from cosmolike_notebook_utils.plot_nz_reconstruction import plot_nz_four_reconstructions

    output = Path(output).resolve()
    record = json.loads((output / "refined.json").read_text())
    frozen_data = Path(harness.__file__).resolve().parent / "frozen/data"
    paths = {}
    for sample in ("source", "lens"):
        metadata = record["input_files"][sample + "_file"]
        path = frozen_data / metadata["name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["sha256"]:
            raise ValueError(f"The histogram changed: {path}")
        paths[sample] = path
    areas, arrays = histogram_probability_audit(
        native=native, source_file=paths["source"], lens_file=paths["lens"],
        preparation_factors=(3, 5, 7), accuracyboost=record["accuracyboost"])
    report = {
        "project": project,
        "project_label": project.replace("_", " ").upper(),
        "input_files": record["input_files"],
        "probability_audit": areas,
    }
    report_path = output / "probability.json"
    arrays_path = output / "probability.npz"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(file=arrays_path, **arrays)
    plot_nz_four_reconstructions(report_file=report_path, arrays_file=arrays_path,
                                output_file=output / "reconstructions.png")


def main(
    harness,  # project test module in tests/
    native,  # compiled interface
    project,  # survey label in the audit
    example="example2",  # baseline evaluate case
):
    """Parse the explicitly requested study; ordinary pytest never calls this."""
    # Comparison and plotting read the saved default and refined calculations.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--part", choices=("all", "defaults", "refined", "compare", "plot"),
                        default="all")
    parser.add_argument("--boost", type=float, default=5.0)
    parser.add_argument("--integration-accuracy", type=int, default=7)
    args = parser.parse_args()
    from cosmolike_notebook_utils.caches import checked_chains_path

    project_path = Path(harness.__file__).resolve().parents[1]
    try:
        if args.output is None:
            output = default_nz_study_output(project_path)
        else:
            output = checked_chains_path(project=project_path, output=args.output)
    except ValueError as error:
        parser.error(str(error))
    parts = ("defaults", "refined") if args.part == "all" else (args.part,)
    for part in parts:
        if part in ("defaults", "refined"):
            calculate(harness=harness, native=native, project=project,
                      example=example,
                      output=output, part=part, boost=args.boost,
                      level=args.integration_accuracy)
    if args.part in ("all", "compare"):
        compare_saved(output=output)
    if args.part in ("all", "plot"):
        audit_and_plot(harness=harness, native=native, project=project, output=output)


# Shared n(z) cache and sample-node checks for survey interfaces.
#
# How to read this module
# -----------------------
# Start at build_nz_cache_tests: it returns checks bound to one compiled
# survey interface. Read test_zmid_convention_round_trip and
# test_reconstruction_round_trip to see a setting change and restoration;
# then read the sample-node checks for interpolation at known coordinates.
# Skip synthetic histogram writers on a first reading. A round trip means
# switching one live n(z) mode away and back, then requiring the original
# prediction bit for bit, so C cache state left from the other mode is
# exposed.
#
# Live n(z) selection changes must behave like any other cache
# invalidation. Flipping the z-column reading (Z_LOW left edges, Z_MID
# sample points), the reconstruction (midpoint curve, histogram plus
# Akima), the preparation factor or the stage-1 interpolant must take
# effect on the very next query, move the fiducial means together with
# the curves, and restore every value bit for bit when the original
# selection returns.
#
# The cache checks compare readouts and fiducial means bitwise on
# synthetic histograms without evaluating cosmology. The means matter
# because the lens means are the pivot of the photo-z stretch. A
# separate sample-node check compares the production readers with an
# analytic linear density.
#
# Each project's tests/data_vector/test_nz_cache_roundtrip.py is a thin
# stub. It resolves its compiled interface and binds the three common
# cache checks returned by build_nz_cache_tests. DESI and DES Y6 also bind
# the sample-node check.


# How many trailing entries of _state() hold fiducial means (two lens
# bins, then two source bins); the rest are dense reader samples.
NMEANS = 4


def _compiled_readers(ci):
    """The production C readers and mean accessors inside the module.

    ci is the project's compiled interface module; the shared C
    symbols are reached through the same loaded library with ctypes,
    exactly as the projects' reader regressions do.
    """
    library = ctypes.CDLL(str(Path(ci.__file__).resolve()))
    for name in ("nz_source_photoz", "nz_lens_photoz"):
        getattr(library, name).argtypes = [ctypes.c_double, ctypes.c_int]
        getattr(library, name).restype = ctypes.c_double
    for name in ("zmean", "zmean_source"):
        getattr(library, name).argtypes = [ctypes.c_int]
        getattr(library, name).restype = ctypes.c_double
    return library


def _write_histogram(
    tmp_path,  # isolated test folder
    irregular,  # use nonuniform bin widths
):
    """A two-bin synthetic histogram file, uniform or irregular in z."""
    z = np.arange(9, dtype=float) * .1 + .05
    if irregular:
        z = np.array([.05, .11, .18, .24, .39, .42, .61, .76, .85])
    heights = np.array([0., .2, .7, 1., .4, .6, .1, 0., 0.])
    table = np.column_stack((z, heights, heights[::-1]))
    filename = tmp_path / "histogram.nz"
    np.savetxt(fname=filename, X=table)
    return filename


def _load_sample(
    ci,  # compiled survey interface
    filename,  # input file name
):
    """Load the two-bin test histogram as both lens and source n(z)."""
    ci.init_redshift_distributions_from_files(
        lens_multihisto_file=str(filename), lens_ntomo=2,
        source_multihisto_file=str(filename), source_ntomo=2)


def _write_ss_endpoint_histogram(
    tmp_path,  # isolated test folder
    terminal_bins,  # bins near the upper edge
    late_second=False,  # add a second peak near the upper edge
):
    """Write two compact source bins, optionally reaching the last sample.

    The long zero tail after the second bin makes its natural-cubic
    interpolation smaller than machine precision well before the final row.

    Arguments:
      tmp_path      = pytest temporary directory for the histogram.
      terminal_bins = bin indices with a nonzero final density sample.
      late_second   = whether bin 1 also has support near the final row.

    Returns:
      Path to the two-bin histogram on a uniform redshift grid.
    """
    z = .05 + np.arange(161, dtype=float) * .01
    heights = np.zeros((z.size, 2))
    heights[18:29, 0] = 1.
    heights[42:53, 1] = 1.
    if late_second:
        heights[-9:-4, 1] = 1.
    for tomo in terminal_bins:
        heights[-1, tomo] = 1.
    filename = tmp_path / "ss_endpoint.nz"
    np.savetxt(fname=filename, X=np.column_stack((z, heights)))
    return filename


def _ss_endpoint_reader(ci):
    """Resolve the shear and full-source endpoints from the loaded library.

    Arguments:
      ci = compiled project interface containing the shared C library.

    Returns:
      Two ctypes functions returning endpoints in redshift.
    """
    library = _compiled_readers(ci)
    endpoint = library.zmax_ss_limber
    endpoint.argtypes = []
    endpoint.restype = ctypes.c_double
    library.zmax_source_photoz.argtypes = []
    library.zmax_source_photoz.restype = ctypes.c_double
    return endpoint, library.zmax_source_photoz


def _state(library):
    """Everything one n(z) selection owns: curves plus fiducial means.

    The dense samples watch the reconstructed curves; the means watch
    how each change in sampling propagates into the moments.
    """
    query = np.linspace(start=.025, stop=1.0, num=2001)
    values = []
    for sample in ("source", "lens"):
        reader = getattr(library, "nz_" + sample + "_photoz")
        for tomo in range(2):
            values.append(np.fromiter(
                (reader(float(x), tomo) for x in query),
                dtype=float, count=query.size))
    means = [library.zmean(tomo) for tomo in range(2)]
    means += [library.zmean_source(tomo) for tomo in range(2)]
    return np.concatenate([np.asarray(values).ravel(), np.asarray(means)])


def build_nz_cache_tests(ci):
    """Build the reader checks against one compiled interface.

    Returns a dict of pytest test callables. The project stub assigns
    each to a module-level name, which is how pytest collects them:

        _suite = build_nz_cache_tests(ci)
        test_zmid_convention_round_trip = _suite["zmid_convention"]
        test_density_at_sample_nodes = _suite["sample_nodes"]
        test_reconstruction_round_trip = _suite["reconstruction"]
        test_interpolant_round_trip = _suite["interpolant"]
        test_histogram_reader_refinement = _suite["histogram_refinement"]
    """

    @pytest.mark.parametrize("akima", (0, 1))
    def test_post_load_boost(akima, tmp_path):
        """The lens stretch pivot must agree with a freshly refined grid."""
        library = _compiled_readers(ci)
        filename = _write_histogram(tmp_path, irregular=bool(akima))

        def load(boost, level):
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=boost, integration_accuracy=level)
            ci.init_photoz_histogram_akima(enabled=akima, preparation_factor=3)
            _load_sample(ci, filename)

        def pivots():
            return np.array([library.zmean(i) for i in range(2)])

        try:
            load(1, 0)
            coarse = pivots()
            ci.init_accuracy_boost(accuracy_boost=2, integration_accuracy=2)
            # Ask for the pivot first. Reading the curve or sending the
            # sample again could otherwise hide a zmean value left from
            # the coarse settings.
            refined = pivots()
            state = _state(library)
            _load_sample(ci, filename)
            np.testing.assert_array_equal(_state(library), state)

            load(2, 2)
            np.testing.assert_array_equal(pivots(), refined)
            np.testing.assert_array_equal(_state(library), state)
            if akima:
                # This histogram has a measurable quadrature correction.
                assert not np.array_equal(refined, coarse)
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("mode,factor", ((0, 3), (1, 3), (1, 7)))
    @pytest.mark.parametrize("irregular", (False, True))
    def test_zmid_convention_round_trip(
        irregular,  # use nonuniform bin widths
        mode,  # redshift convention
        factor,  # refinement factor
        tmp_path,  # isolated test folder
    ):
        """Z_LOW <-> Z_MID flips rebuild curves and means, and restore bitwise."""
        filename = _write_histogram(tmp_path, irregular)
        if irregular and 0 == mode:
            # The native file reader exits on a bad grid. Isolate it so
            # the test can check that the message identifies the remedy.
            check = """
import importlib, sys
sys.path.insert(0, sys.argv[1])
ci = importlib.import_module(sys.argv[2])
ci.initial_setup()
ci.init_redshift_distributions_from_files(sys.argv[3], 2, sys.argv[3], 2)
"""
            result = run_worker(
                args=[sys.executable, "-c", check, str(Path(ci.__file__).parent),
                      ci.__name__, str(filename)],
                capture_output=True,
                text=True,
            )
            assert 1 == result.returncode
            assert "photoz_histogram_akima: 1" in result.stdout + result.stderr
            return
        library = _compiled_readers(ci)
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            ci.init_photoz_histogram_akima(enabled=mode,
                                           preparation_factor=factor)
            _load_sample(ci, filename)
            base = _state(library)

            # Repeating the same selection must not move a single bit.
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            np.testing.assert_array_equal(_state(library), base)

            # The flip reads the same z column as sample points instead
            # of left edges, which moves every histogram edge by half a
            # cell: the curves and the fiducial means must change
            # together, on the very next query.
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
            flipped = _state(library)
            assert np.all(np.isfinite(flipped))
            assert not np.array_equal(flipped[:-NMEANS], base[:-NMEANS])
            assert not np.array_equal(flipped[-NMEANS:], base[-NMEANS:])

            # Returning to the original reading restores the original
            # state exactly; no residue of the visited selection may
            # survive.
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            np.testing.assert_array_equal(_state(library), base)
            print("  PASS left edges -> sample points -> left edges: "
                  "curves and mean redshifts change, then return bit for bit",
                  flush=True)
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("zmid", (0, 1))
    def test_density_at_sample_nodes(
        zmid,  # redshift convention
        tmp_path,  # isolated test folder
    ):
        """Both readers retain a linear density at each interior input node."""
        library = _compiled_readers(ci)
        z = .05017 + np.arange(257, dtype=float) * .0041
        heights = np.column_stack((1. + 3.*z, 2. - z))
        dz = (z[-1] - z[0]) / (len(z) - 1)
        filename = tmp_path / "linear_density.nz"
        np.savetxt(filename, np.column_stack((z, heights)))

        # The two-stage spline represents a line exactly. Its endpoint
        # padding is outside this check, so query interior sample nodes only.
        query = z[1:-1]
        if zmid == 0:
            # A Z_LOW input is tabulated at the left edge of each cell.
            query = query + .5*dz
        expected = heights[1:-1] / (heights.sum(axis=0) * dz)
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=zmid)
            _load_sample(ci, filename)
            for reader in (library.nz_source_photoz, library.nz_lens_photoz):
                for tomo in range(2):
                    actual = np.array([reader(value, tomo) for value in query])
                    np.testing.assert_allclose(actual, expected[:, tomo], rtol=2e-12, atol=0)
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("first,second", (
        ((0, 3), (1, 3)),   # midpoint curve <-> Akima reconstruction
        ((1, 3), (1, 7)),   # Akima preparation factor
        ((1, 7), (0, 3)),   # Akima back to the midpoint curve
    ))
    def test_reconstruction_round_trip(
        first,  # initial interpolation method
        second,  # replacement interpolation method
        tmp_path,  # isolated test folder
    ):
        """Reconstruction and factor switches take effect and restore bitwise."""
        # Switching interpolation must alter the vector and restoration must be bitwise.
        library = _compiled_readers(ci)
        filename = _write_histogram(tmp_path,
                                    irregular=bool(first[0] and second[0]))
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            ci.init_photoz_histogram_akima(enabled=first[0],
                                           preparation_factor=first[1])
            _load_sample(ci, filename)
            base = _state(library)

            ci.init_photoz_histogram_akima(enabled=second[0],
                                           preparation_factor=second[1])
            switched = _state(library)
            assert np.all(np.isfinite(switched))
            assert not np.array_equal(switched, base)

            ci.init_photoz_histogram_akima(enabled=first[0],
                                           preparation_factor=first[1])
            np.testing.assert_array_equal(_state(library), base)
            print(f"  PASS reconstruction (Akima enabled, preparation factor) "
                  f"{first} -> {second} -> {first}: "
                  "changed n(z) state and exact restoration", flush=True)
        finally:
            ci.initial_setup()

    def test_interpolant_round_trip(tmp_path):
        """The midpoint curve's stage-1 interpolant switch restores bitwise."""
        library = _compiled_readers(ci)
        filename = _write_histogram(tmp_path, irregular=False)
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            _load_sample(ci, filename)
            base = _state(library)

            # cspline (0) to linear (1) changes the midpoint curve.
            ci.init_photoz_conventions(interpolation_type=1, zmid_convention=0)
            switched = _state(library)
            assert np.all(np.isfinite(switched))
            assert not np.array_equal(switched, base)

            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=0)
            np.testing.assert_array_equal(_state(library), base)
            print("  PASS cubic spline -> linear -> cubic spline: "
                  "changed n(z) state and exact restoration", flush=True)
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("zmid", (0, 1))
    def test_ss_terminal_endpoint(
        zmid,  # redshift convention
        tmp_path,  # isolated test folder
    ):
        """A terminal bin sets the shifted last-center endpoint for either z column."""
        endpoint, full_endpoint = _ss_endpoint_reader(ci)
        filename = _write_ss_endpoint_histogram(tmp_path, terminal_bins=(0,))
        z_last = np.loadtxt(filename)[-1, 0]
        # Z_LOW stores left cell edges; its density samples sit half a
        # 0.01-wide cell above the input z value.
        last_center = z_last + (.005 if 0 == zmid else 0.)
        shifts = (
            (.07, .30),   # earlier-completed bin has the larger positive shift
            (-.06, .30),  # the terminal bin controls even with a negative shift
            (-.06, -.12),  # all source shifts are negative
        )
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=zmid)
            _load_sample(ci, filename)
            base = None
            for terminal_shift, earlier_shift in shifts:
                ci.set_nuisance_shear_photoz(bias=[terminal_shift, earlier_shift])
                actual = endpoint()
                expected = last_center + terminal_shift
                np.testing.assert_allclose(actual, expected, rtol=0, atol=5e-13)
                assert actual < full_endpoint()
                if base is None:
                    base = actual
                else:
                    ci.set_nuisance_shear_photoz(bias=list(shifts[0]))
                    assert endpoint() == base

            ci.init_photoz_conventions(interpolation_type=0,
                                       zmid_convention=1 - zmid)
            assert endpoint() != base
            ci.init_photoz_conventions(interpolation_type=0,
                                       zmid_convention=zmid)
            assert endpoint() == base
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("case", ("late_support", "akima", "no_terminal"))
    def test_ss_endpoint_fallback(
        case,  # boundary case
        tmp_path,  # isolated test folder
    ):
        """Keep the full range when a terminal shortcut could lose source support."""
        endpoint, full_endpoint = _ss_endpoint_reader(ci)
        terminal_bins = () if "no_terminal" == case else (0,)
        late_second = "late_support" == case
        filename = _write_ss_endpoint_histogram(
            tmp_path, terminal_bins=terminal_bins, late_second=late_second)
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
            mode = 1 if "akima" == case else 0
            ci.init_photoz_histogram_akima(enabled=mode, preparation_factor=3)
            _load_sample(ci, filename)
            ci.set_nuisance_shear_photoz(bias=[0., .4])
            if "late_support" == case:
                library = _compiled_readers(ci)
                # Bin 1 has substantial density near its shifted last
                # nonzero sample, beyond the terminal edge of bin 0.
                assert library.nz_source_photoz(1.99, 1) > 0.
            assert endpoint() == full_endpoint()
            if late_second:
                # The second bin extends the full range past bin 0's
                # terminal jump. That one jump still needs a correction.
                cutoffs = library.shear_cutoffs
                cutoffs.argtypes = [ctypes.c_double, ctypes.c_double,
                                   ctypes.POINTER(ctypes.c_double)]
                cutoffs.restype = ctypes.c_int
                edges = (ctypes.c_double * 2)()
                amin = 1. / (1. + full_endpoint())
                count = cutoffs(amin, 1., edges)
                assert 1 == count
                np.testing.assert_allclose(edges[0], 1. / (1. + 1.65),
                                           rtol=0, atol=5e-13)
            ci.set_nuisance_shear_photoz(bias=[0., 0.])
            if late_second:
                # Without the shift the last center covers both bins again.
                np.testing.assert_allclose(endpoint(), 1.65, rtol=0, atol=5e-13)
            else:
                assert endpoint() == full_endpoint()
            ci.set_nuisance_shear_photoz(bias=[0., .4])
            assert endpoint() == full_endpoint()
        finally:
            ci.initial_setup()

    def test_ss_multiple_terminal_bins(tmp_path):
        """The shear endpoint retains the support of every terminal bin."""
        endpoint, _ = _ss_endpoint_reader(ci)
        filename = _write_ss_endpoint_histogram(tmp_path, terminal_bins=(0, 1))
        try:
            ci.initial_setup()
            ci.init_accuracy_boost(accuracy_boost=1, integration_accuracy=0)
            ci.init_photoz_conventions(interpolation_type=0, zmid_convention=1)
            ci.init_photoz_histogram_akima(enabled=0, preparation_factor=3)
            _load_sample(ci, filename)
            ci.set_nuisance_shear_photoz(bias=[.02, .25])
            np.testing.assert_allclose(endpoint(), 1.65 + .25, rtol=0, atol=5e-13)
        finally:
            ci.initial_setup()

    @pytest.mark.parametrize("preparation_factor", (
        3,
        5,
        7,
    ))
    @pytest.mark.parametrize("irregular", (False, True))
    def test_histogram_reader_refinement(
        irregular,  # True uses irregularly spaced redshift bin centers
        preparation_factor,  # refinement factor for the redshift histogram reconstruction
        tmp_path,  # temporary directory supplied by pytest
    ):
        """Lookup refinement and thread count preserve the same reconstructed curve.

        Each trial loads the same two-bin histogram as source and lens sample
        and reads both curves at 2001 redshifts with the production C
        readers. accuracy_boost 2, 3 and 4 may refine the lookup, never the
        reconstruction, so their curves must equal the boost-1 curve up to
        rounding (2e-13). The parallel trial must equal the one-thread trial
        bit for bit: the reconstruction must not depend on how OpenMP splits
        the work.

        Arguments:
          irregular          = True uses the irregular redshift nodes below,
                               False nine nodes 0.1 apart.
          preparation_factor = constant cells per input cell of the Akima
                               reconstruction (3, 5 or 7).
          tmp_path           = a new empty folder for the histogram file
                               (pytest-provided setup).

        Side effects:
          changes the OpenMP thread count and the redshift tables of the
          compiled library; the finally block restores the thread count and
          calls initial_setup.
        """
        # ctypes.CDLL opens the compiled interface (the .so file that Python
        # imported as ci) a second time. The dynamic loader returns the copy
        # already in memory, so the C functions reached through library work
        # on the same global tables that ci fills.
        library = ctypes.CDLL(str(Path(ci.__file__).resolve()))
        # omp_set_num_threads and omp_get_max_threads belong to the OpenMP
        # runtime the library links to. argtypes and restype tell ctypes the
        # C types of the arguments and of the return value.
        library.omp_set_num_threads.argtypes = [ctypes.c_int]
        library.omp_get_max_threads.restype = ctypes.c_int
        previous_threads = library.omp_get_max_threads()
        parallel_threads = int(os.environ.get("OMP_NUM_THREADS", "8"))
        if parallel_threads < 2:
            pytest.skip(f"Parallel histogram lookup needs at least two threads. "
                        f"OMP_NUM_THREADS={parallel_threads}.")
        # the z column of the histogram file: nine nodes 0.1 apart
        z = np.arange(9, dtype=float) * .1 + .05
        if irregular:
            z = np.array([
                .05,
                .11,
                .18,
                .24,
                .39,
                .42,
                .61,
                .76,
                .85,
            ])
        heights = np.array([
            0.,
            .2,
            .7,
            1.,
            .4,
            .6,
            .1,
            0.,
            0.,
        ])
        # The file layout of a histogram: column 0 holds z, then one column
        # per tomographic bin. Bin 1 is bin 0 reversed (heights[::-1]), so
        # the two bins differ.
        table = np.column_stack((
            z,
            heights,
            heights[::-1],
        ))
        filename = tmp_path / "histogram.nz"
        np.savetxt(fname=filename, X=table)
        # query redshifts from below the first node to beyond the last one,
        # so the reader is also checked at the edges of the table
        query = np.linspace(
            start=.025,
            stop=1.0,
            num=2001,
        )
        results = {}
        try:
            # (accuracy_boost, OpenMP threads): four lookup refinements on one
            # thread, then boost 1 on parallel_threads threads. Each trial
            # starts from a fresh setup and loads the histogram again.
            for boost, threads in (
                (1, 1),
                (2, 1),
                (3, 1),
                (4, 1),
                (1, parallel_threads),
            ):
                ci.initial_setup()
                library.omp_set_num_threads(threads)
                ci.init_accuracy_boost(accuracy_boost=boost, integration_accuracy=0)
                ci.init_photoz_histogram_akima(
                    enabled=1,
                    preparation_factor=preparation_factor,
                )
                ci.init_redshift_distributions_from_files(
                    lens_multihisto_file=str(filename),
                    lens_ntomo=2,
                    source_multihisto_file=str(filename),
                    source_ntomo=2,
                )
                values = []
                for sample in ("source", "lens"):
                    # the C reader nz_source_photoz or nz_lens_photoz, found by
                    # name in the library; its C signature is
                    # double f(double z, int bin)
                    reader = getattr(library, "nz_" + sample + "_photoz")
                    reader.argtypes = [ctypes.c_double, ctypes.c_int]
                    reader.restype = ctypes.c_double
                    for tomo in range(2):
                        # np.fromiter fills a float array from a generator: the
                        # expression in parentheses calls the C reader once per
                        # query redshift; count lets numpy allocate it at once
                        values.append(
                            np.fromiter(
                                (reader(float(x), tomo) for x in query),
                                dtype=float,
                                count=query.size,
                            ),
                        )
                # shape (4, 2001): source bins 0 and 1, then lens bins 0 and 1
                results[boost, threads] = np.asarray(values)
            for boost in (
                2,
                3,
                4,
            ):
                np.testing.assert_allclose(
                    actual=results[boost, 1],
                    desired=results[1, 1],
                    rtol=2.e-13,
                    atol=2.e-13,
                )
            np.testing.assert_array_equal(results[1, parallel_threads], results[1, 1])
            print(f"  PASS {'irregular' if irregular else 'uniform'} histogram: "
                  f"preparation factor {preparation_factor}, lookup refinements agree "
                  f"at rtol=atol=2e-13; requested thread limits 1 and "
                  f"{parallel_threads} give exactly equal results",
                  flush=True)
        finally:
            # the next test starts with the thread count and the default state
            # it had before this one
            library.omp_set_num_threads(previous_threads)
            ci.initial_setup()

    return {
        "post_load_boost": test_post_load_boost,
        "zmid_convention": test_zmid_convention_round_trip,
        "histogram_refinement": test_histogram_reader_refinement,
        "sample_nodes": test_density_at_sample_nodes,
        "reconstruction": test_reconstruction_round_trip,
        "interpolant": test_interpolant_round_trip,
        "ss_terminal_endpoint": test_ss_terminal_endpoint,
        "ss_endpoint_fallback": test_ss_endpoint_fallback,
        "ss_multiple_terminal_bins": test_ss_multiple_terminal_bins,
    }
