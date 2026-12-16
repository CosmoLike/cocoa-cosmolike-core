"""Measure covariance sensitivity with one fixed set of data-vector derivatives.

Each candidate covariance gives parameter widths and figures of merit
with one fixed set of data-vector derivatives. A survey can supply three
profiles with optional halo quadrature trials. Other surveys use the four-trial
screen for convergence in quadrature and interpolation. Both paths
reject inconsistent components, layouts and nonpositive total matrices.

main() runs the comparison for one project and writes its records into
the project's covariance test output folder.
"""

import argparse
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from . import covariance_profiles
from .survey_test_settings import load as load_survey_settings


# The two single-control trials separate quadrature error from interpolation.
TRIALS = {"default": (1, 0), "quadrature": (1, 1), "tables": (2, 0), "both": (2, 1)}
LIMIT = 0.01


def _encode(item):
    """Convert numerical arrays, scalars and paths to JSON values. Reject other types."""
    if isinstance(item, np.ndarray):
        return item.tolist()
    if isinstance(item, np.generic):
        return item.item()
    if isinstance(item, Path):
        return str(item)
    raise TypeError(f"Cannot record {type(item)}")


def _save(
    path,  # JSON record inside this run
    record,  # numerical inputs or results
):
    """Write the numerical record as JSON. Refuse unsupported or nonfinite values."""
    text = json.dumps(record, indent=2, default=_encode, allow_nan=False)
    path.write_text(text + "\n")


def _fingerprint(settings):
    """Return a stable digest of resolved settings, rejecting nonfinite values."""
    text = json.dumps(settings, sort_keys=True, default=_encode, allow_nan=False)
    return sha256(text.encode()).hexdigest()


def _hash(path):
    """Return the SHA-256 digest of the complete file at path."""
    digest = sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _dataset_hashes(dataset):
    """Follow the same relative file names as the data-vector likelihood.

    Arguments:
      dataset = resolved path to the survey's .dataset file.
    Returns:
      Content hashes of the dataset, scale cuts and Fisher inputs.
    """
    from getdist import IniFile

    ini = IniFile(str(dataset))
    hashes = {"dataset": _hash(dataset)}
    for key in (
        "mask_file",
        "data_file",
        "cov_file",
        "nz_lens_file",
        "nz_source_file",
    ):
        hashes[key] = _hash(Path(ini.relativeFileName(key)))
    if "nz_cluster_file" in ini.params:
        # A joint mask can inherit its catalog and bin definitions through DEFAULT.
        hashes["nz_cluster_file"] = _hash(Path(ini.relativeFileName("nz_cluster_file")))
        hashes["resolved_dataset"] = _fingerprint(ini.params)
    return hashes


def _covariance_settings(
    original,  # resolved production settings
    trial,  # fixed key in TRIALS
):
    """Resolve one numerical trial from the original production controls.

    The input contains the unboosted settings. Apply the requested boost
    once and replace the quadrature level. Return a new settings dictionary
    without changing the cosmology, survey geometry or Gaussian model."""
    from cosmolike_notebook_utils.covariance.accuracy import covariance_accuracy

    boost, level = TRIALS[trial]
    parameters = dict(original["accuracy_parameters"])
    parameters["integration_accuracy"] = level
    result = dict(original)
    result.update(covariance_accuracy(accuracy_boost=boost, **parameters))
    return result


def _rows(
    lenses,  # lens-bin count
    sources,  # source-bin count
    ggl,  # ordered list of observed lens-source pairs
    space,  # real or fourier
):
    """Construct probe and field IDs independently of the covariance generator."""
    rows = []
    for signal in ((0, 1) if space == "real" else (0,)):
        for i in range(sources):
            for j in range(i, sources):
                rows.append((signal, lenses + i, lenses + j))
    for i, j in ggl:
        rows.append((2, i, j + lenses))
    for i in range(lenses):
        rows.append((3, i, i))
    return np.array(rows, dtype=np.int32)


def _layout(
    ci,  # initialized likelihood extension
    like,  # survey likelihood
    space,  # native measurement space
    settings,  # resolved covariance inputs
):
    """Map the likelihood mask to covariance indices by observable and bin."""
    if "cluster_ytransform" in settings:
        return _cluster_layout(ci=ci, like=like, settings=settings)
    nlens = like.lens_ntomo
    nsource = like.source_ntomo
    pairs = np.asarray(ci.get_gs_redshift_bins())
    if (pairs.ndim != 2 or pairs.shape[1] != 2 or not np.isfinite(pairs).all()
            or not np.array_equal(pairs, pairs.astype(int))):
        raise ValueError("Invalid native galaxy–shear bin order")
    native = _rows(lenses=nlens, sources=nsource, ggl=pairs.astype(int), space=space)
    n_l = len(settings["lens_density_arcmin2"])
    n_s = len(settings["source_density_arcmin2"])
    excluded = set(map(tuple, settings["excluded_gammat"]))
    included = []
    for lens in range(n_l):
        for source in range(n_s):
            if (lens, source) not in excluded:
                included.append((lens, source))
    measured = _rows(lenses=n_l, sources=n_s, ggl=included, space=space)
    if space == "real":
        count = int(like.ntheta)
        sizes = ci.compute_data_vector_3x2pt_real_sizes()
        native_edges = np.geomspace(like.theta_min_arcmin, like.theta_max_arcmin, count + 1)
        edges = np.array(settings["theta_edges_arcmin"])
        np.testing.assert_allclose(native_edges[:len(edges)], edges, rtol=1.e-10, atol=0)
        bins = len(edges) - 1
        centers = np.sqrt(edges[:-1] * edges[1:])
    else:
        sizes = ci.compute_data_vector_3x2pt_fourier_sizes()
        count = len(ci.get_binning_fourier_space())
        bins = len(settings["band_first"])
        centers = np.sqrt(settings["band_first"] * settings["band_last"])
        if count != bins:
            raise ValueError("Fourier covariance and likelihood have different band counts")
        low = getattr(like, "l_min", getattr(like, "lmin", None))
        high = getattr(like, "l_max", getattr(like, "lmax", None))
        bounds = np.geomspace(low, high, count + 1)
        np.testing.assert_allclose(ci.get_binning_fourier_space(),
                                   np.sqrt(bounds[:-1] * bounds[1:]), rtol=1.e-10)
        rounded = np.rint(np.geomspace(low, high + 1, count + 1)).astype(int)
        np.testing.assert_array_equal(settings["band_first"], rounded[:-1])
        np.testing.assert_array_equal(settings["band_last"], rounded[1:] - 1)
    lengths = []
    for signals in ((0, 1), (2,), (3,)):
        lengths.append(int(np.isin(native[:, 0], signals).sum()) * count)
    if list(sizes[:3]) != lengths:
        raise ValueError(f"Likelihood block sizes {sizes} disagree with layout {lengths}")
    mask = np.asarray(ci.get_mask())
    if (mask.ndim != 1 or len(mask) != sum(sizes) or not np.isin(mask, [0, 1]).all()
            or np.any(mask[sum(lengths):])):
        raise ValueError("The covariance lacks an active data-vector block")
    lookup = {}
    for i, (probe, first, second) in enumerate(measured):
        # Source IDs in each survey start after that survey's lens bins.
        key = (probe, first - n_l if probe < 2 else first,
               second - n_l if probe < 3 else second)
        lookup[key] = i
    mapping = []
    for row in np.flatnonzero(mask):
        observable, angular = divmod(int(row), count)
        probe, first, second = native[observable]
        key = (probe, first - nlens if probe < 2 else first,
               second - nlens if probe < 3 else second)
        if key not in lookup or angular >= bins:
            raise ValueError(f"Retained row {row} ({key}, bin {angular}) lacks a covariance")
        mapping.append(lookup[key] * bins + angular)
    if not mapping or len(set(mapping)) != len(mapping):
        raise ValueError("The retained covariance indices must be distinct and nonempty")
    return {
        "native_rows": np.flatnonzero(mask).tolist(),
        "covariance_rows": list(map(int, mapping)),
        "observables": measured.tolist(),
        "coordinate": centers.tolist(),
        "size": int(len(measured) * bins),
        "space": space,
    }


def _cluster_layout(
    ci,  # cluster wrapper
    like,  # joint likelihood
    settings,  # survey settings with count and lensing definitions
):
    """Match count and correlation positions to the native cluster mask.

    Compare the native starts and sizes with the survey ordering. Return
    full-vector positions and positions after removal of the last localized
    lensing bins. Reject a retained null row or a changed count ordering."""
    from cosmolike_notebook_utils.covariance.survey_cluster import observable_layout

    bins = like.ntheta
    edges = np.geomspace(like.theta_min_arcmin, like.theta_max_arcmin, bins + 1)
    np.testing.assert_allclose(settings["theta_edges_arcmin"], edges, rtol=1.e-12)
    np.testing.assert_array_equal(settings["cg_lens_bin"], like.cg_lens_bins)
    np.testing.assert_array_equal(settings["cluster_richness_edges"], like.richness_edges)
    table = observable_layout(
        nlens=like.lens_ntomo,
        nsource=like.source_ntomo,
        ncluster_z=like.cluster_ntomo,
        nrichness=len(like.richness_edges) - 1,
        cg_lens_bin=like.cg_lens_bins,
        nbin=bins,
        excluded_gammat=settings["excluded_gammat"],
    )
    sizes = np.asarray(ci.compute_data_vector_cluster_sizes(), dtype=int)
    starts = np.asarray(ci.compute_data_vector_cluster_starts(), dtype=int)
    mask = np.asarray(ci.get_mask_cluster())
    np.testing.assert_array_equal(starts, np.cumsum(np.r_[0, sizes[:-1]]))
    if not np.isin(mask, [0, 1]).all() or mask.size != sum(sizes):
        raise ValueError("Cluster mask and native blocks disagree")
    counts = np.arange(starts[4], starts[4] + sizes[4])
    np.testing.assert_array_equal(counts, table["count_positions"])
    valid = np.arange(len(mask))
    if settings["cluster_ytransform"]:
        nulls = table["cluster_lensing_positions"][:, -1]
        if mask[nulls].any():
            raise ValueError("Scale cuts retain a structurally null cluster-lensing row")
        valid = np.delete(valid, nulls)
    selected = np.flatnonzero(mask)
    return {
        "native_rows": selected.tolist(),
        "covariance_rows": np.searchsorted(valid, selected).tolist(),
        "valid_indices": valid.tolist(),
        "count_positions": counts.tolist(),
        "two_point_positions": table["two_point_positions"].tolist(),
        "observables": table["rows"].tolist(),
        "coordinate": np.sqrt(edges[:-1] * edges[1:]).tolist(),
        "size": len(mask),
        "space": "real",
    }


def validate_matrix(
    matrices,  # raw G, SSC, cNG, total, row labels and coordinates
    layout,  # native observable identities and bins
):
    """Reject changed labels, incomplete sums and nonphysical total covariances."""
    n = layout["size"]
    np.testing.assert_array_equal(matrices["rows"], layout["observables"])
    np.testing.assert_allclose(matrices["coordinate"], layout["coordinate"], rtol=1.e-12, atol=0)
    for component in ("gaussian", "ssc", "cng", "total"):
        values = matrices[component]
        if values.shape != (n, n) or not np.isfinite(values).all():
            raise ValueError(f"{component} must be a finite {n} by {n} matrix")
        if not np.array_equal(values, values.T):
            raise ValueError(f"Asymmetric {component} matrix")
    total = matrices["total"]
    expected = matrices["gaussian"] + matrices["ssc"] + matrices["cng"]
    np.testing.assert_allclose(total, expected, rtol=1.e-12, atol=0)
    if "valid_indices" in layout:
        for name in ("valid_indices", "two_point_positions", "count_positions"):
            np.testing.assert_array_equal(matrices[name], layout[name])
        valid = np.asarray(layout["valid_indices"])
        nulls = np.setdiff1d(np.arange(n), valid)
        for component in ("gaussian", "ssc", "cng", "total"):
            if np.any(matrices[component][nulls] != 0):
                raise ValueError(f"Nonzero {component} in a cluster-lensing null row")
        np.testing.assert_array_equal(valid[layout["covariance_rows"]], layout["native_rows"])
        total = total[np.ix_(valid, valid)]
    if np.any(np.diag(total) <= 0):
        raise ValueError("Nonpositive total covariance variance")
    scale = np.sqrt(np.diag(total))
    np.linalg.cholesky(total / np.outer(scale, scale))
    return total


def compare_trials(metrics):
    """Check all componentwise refinements relative to the candidate under test."""
    from .covariance_metrics import metric_shifts

    if set(metrics) != set(TRIALS):
        raise ValueError("The covariance comparison needs the complete set of trials")
    report = {}
    selected = None
    for label, (boost, level) in TRIALS.items():
        comparisons = {}
        for other, (b, q) in TRIALS.items():
            if label == other or b < boost or q < level:
                continue
            comparisons[other] = metric_shifts(base=metrics[label], other=metrics[other])
        shifts = []
        for other in comparisons.values():
            shifts.extend(abs(v) for v in other["fom"].values())
        largest = max(shifts) if shifts else None
        tests_both = any(TRIALS[other][0] > boost and TRIALS[other][1] > level
                         for other in comparisons)
        passed = tests_both and largest is not None and np.isfinite(largest) and largest < LIMIT
        if passed and selected is None:
            selected = label
        report[label] = {"settings": TRIALS[label], "comparisons": comparisons,
                         "max_fraction": largest, "passed": bool(passed) if tests_both else None}
    return {"limit": LIMIT, "selected": selected, "trials": report, "metrics": metrics}


def assignments(size):
    """On four workers run one matrix each. On two, pair opposite costs."""
    if not 1 <= size <= 4:
        raise ValueError("Use one to four MPI ranks for the four covariance matrices")
    if size == 2:
        return ("both", "tables", "default", "quadrature")
    if size == 3:
        return ("quadrature", "tables", "both", "default")
    return ("both", "tables", "quadrature", "default")


def _resolve(project):
    """Load the compiled survey and the production covariance configuration.

    Return the interface, survey adapter, resolved physical and numerical
    settings, and CLI options. Refuse a data-vector-only build or an
    unsupported mass or nonlinear prescription before any expensive work."""
    from cosmolike_notebook_utils.covariance.command_line import load_run_configuration

    declarations = load_survey_settings(project=project, required=("covariance",))
    covariance = declarations["covariance"]
    adapter = covariance["adapter"]
    source_name = covariance["source"]
    joint = covariance["joint"]
    module = importlib.import_module(adapter)
    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    if not getattr(ci, "has_covariance", False):
        raise RuntimeError("Rebuild the project with covariance support before running these tests")
    source = project / source_name
    settings, options = load_run_configuration(filename=source, survey=module, joint=joint)
    if settings["cosmology"]["mnu"] != 0 or settings["cosmology"]["halofit_version"] != "mead2020":
        raise ValueError("Full covariance needs massless neutrinos and HMCode2020")
    if (settings["accuracy_boost"], settings["integration_accuracy"]) != TRIALS["default"]:
        raise ValueError("The first trial must reproduce the production covariance defaults")
    if options["camb_path"] is not None:
        import sys

        sys.path.insert(0, str(Path(options["camb_path"]).resolve()))
    return ci, module, settings, options


def _derivative_inputs(project):
    """Return the Highest model, its sampled center and stencil steps.

    Use the survey's data-vector test ladder. Keep both dark-energy
    parameters free at the ΛCDM center. Abort on a changed physics
    prescription or an active non-Limber early exit."""
    declarations = load_survey_settings(project=project, required=("covariance",))
    matched_derivatives = declarations["covariance"]["matched_derivatives"]
    if not matched_derivatives:
        from .covariance_derivatives import inputs

        return inputs(project)
    import mcmc_w0wa_fisher as matched
    from check_fom_convergence import JOINT_LADDER

    _, info, center, _ = matched.configuration(probe="3x2pt")
    stages = dict(matched.stage_configurations(info=info, ladder=JOINT_LADDER))
    model = stages["confirmation_accuracy"]
    key, = model["likelihood"]
    native = model["likelihood"][key]
    camb = model["theory"]["camb"]["extra_args"]
    if (native["nonlimber_tolerance_gg"] != 0 or native["nonlimber_tolerance_gs"] != 0
            or camb["nnu"] != 3.046 or camb["standard_neutrino_neff"] != 3.046
            or camb["halofit_version"] != "mead2020"):
        raise ValueError("Fisher inputs changed the neutrino, nonlinear or early-exit settings")
    return model, center, info.get("fisher_steps", matched.DEFAULT_STEPS)


def _derivatives(
    project,  # survey folder
    run,  # this run's scratch folder
    ci,  # compiled interface
    settings,  # covariance field and bin definitions
    space,  # real or Fourier
    comm,  # MPI communicator for the derivative evaluations
):
    """Evaluate the full Jacobian once and bind its rows to this run.

    The MPI ranks share the finite differences. Rank zero writes the
    retained-row by parameter array in fisher.npz and records the layout
    and input hashes. A column, scale cut or runtime setting that disagrees
    with the requested model fails this step. Close the model on failure."""
    declarations = load_survey_settings(project=project, required=("covariance",))
    covariance = declarations["covariance"]
    matched_derivatives = covariance["matched_derivatives"]
    cluster_precision = covariance["cluster_precision"]
    if matched_derivatives:
        import mcmc_w0wa_fisher as matched
    else:
        from . import covariance_derivatives as matched
    from .fisher import compute_matter_emulator_fisher, declared_amplitude_bias_cuts

    rank = 0 if comm is None else comm.Get_rank()
    model_input, center, steps = _derivative_inputs(project)
    directory = run / "derivatives"
    model, like, precision, mask, readback = matched.instantiate(
        settings=model_input,
        center=center,
        precision_reader=(ci.get_inv_cov_masked_cluster if cluster_precision
                          else ci.get_inv_cov_masked),
        native=ci,
    )
    try:
        from .projection_suites import _check_native_threads

        _check_native_threads(ci=ci, expected=int(os.environ["OMP_NUM_THREADS"]))
        _, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
        requested = model_input["theory"]["camb"]["extra_args"]
        actual = transfer.Params
        if (actual.Accuracy.AccuracyBoost != requested["AccuracyBoost"]
                or actual.Transfer.k_per_logint != requested["k_per_logint"]
                or actual.Transfer.kmax < requested["kmax"]
                or abs(actual.N_eff - 3.046) > 1.e-12
                or actual.NonLinearModel.halofit_version != "mead2020"):
            raise ValueError("The derivative model did not apply its CAMB controls")
        layout = _layout(ci=ci, like=like, space=space, settings=settings)
        active = np.flatnonzero(mask)
        np.testing.assert_array_equal(active, np.flatnonzero(np.diag(precision) > 0))
        if rank == 0:
            print(f"  Highest accuracy    {len(center)} parameters, {len(active)} retained rows",
                  flush=True)
        compute_matter_emulator_fisher(
            model=model,
            likelihood=like,
            center=center,
            precision=precision,
            params=model.info()["params"],
            output=directory,
            steps=steps,
            amplitude_bias_cuts=declared_amplitude_bias_cuts(model_input.get("prior")),
            mpi_comm=comm,
            sample=False,
            single_step=True,
        )
        if tuple(ci.get_nonlimber_tolerance()) != (0., 0.):
            raise ValueError("Early exit changed during the derivative stencils")
    finally:
        model.close()
    if rank == 0:
        archive = directory / "fisher.npz"
        with np.load(archive, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["rows"], layout["native_rows"])
            if set(data["names"]) != set(center):
                raise ValueError("Missing parameter in the full derivative matrix")
            if not np.isfinite(data["derivatives"]).all():
                raise ValueError("Nonfinite derivative")
        _save(directory / "inputs.json", {
            "layout": layout, "center": center, "readback": readback,
            "sha256": _hash(archive), "run": _hash(run / "plan.json"),
        })


def _check_inputs(
    project,  # project root
    run,  # current run
    settings,  # production settings
    space,  # native space
    profiles=None,  # survey-specific accuracy comparison
):
    """Record or verify the derivative and covariance definitions in plan.json.

    Resolve the requested grids without evaluating a covariance. A changed
    input, including the native library or a redshift file, invalidates
    an interrupted run before any matrices can be reused."""
    model, center, steps = _derivative_inputs(project)
    name, = model["likelihood"]
    native = model["likelihood"][name]
    camb = model["theory"]["camb"]["extra_args"]
    predictions = {}
    if profiles is None:
        for trial in TRIALS:
            resolved = _covariance_settings(original=settings, trial=trial)
            predictions[trial] = {}
            for key in (
                "accuracy_boost",
                "integration_accuracy",
                "ell_max",
                "nonlimber_lmax",
                "nonlimber_nchi",
                "radial_nquad",
                "angle_nquad",
                "halo_mass_nquad",
                "tree_nquad",
            ):
                predictions[trial][key] = resolved[key]
    else:
        for label in covariance_profiles.trial_names(profiles):
            profile = profiles[label]
            resolved = covariance_profiles.resolve(original=settings, profile=profile)
            predictions[label] = covariance_profiles.controls(settings=resolved)
        covariance_profiles.check_halo_controls(trials=predictions)
    plan = {
        "project": project.name, "space": space, "center": center, "steps": steps,
        "highest": [native["accuracyboost"], native["integration_accuracy"],
                    native["nonlimber_accuracyboost"], camb["AccuracyBoost"],
                    camb["k_per_logint"]],
        "derivative_mnu": model["params"]["mnu"]["value"],
        "covariance_cosmology": settings["cosmology"],
        "covariance_nnu": 3.046, "covariance_standard_neutrino_neff": 3.046,
        "covariance_neutrino_source": "cosmolike_notebook_utils/camb_cosmology.py",
        "covariance_gaussian": settings["gaussian"], "trials": predictions,
    }
    if center.get("w", -1.) != -1. or center.get("w0pwa", -1.) != -1. or center.get("wa", 0.) != 0.:
        raise ValueError("The fixed ΛCDM target needs a Fisher center at w0=-1, wa=0")
    declarations = load_survey_settings(project=project, required=("covariance",))
    expected_highest = declarations["covariance"]["highest"]
    if expected_highest is not None and plan["highest"] != list(expected_highest):
        raise ValueError(
            f"Highest {plan['highest']} differs from declared {expected_highest}"
        )
    # Record physical inputs and file contents as well as the numerical
    # settings. A resumed comparison must never mix survey definitions.
    if profiles is not None:
        plan["profiles"] = profiles
        dataset = project.parents[1] / native["path"] / native["data_file"]
        plan["data_vector_inputs"] = _dataset_hashes(dataset)
    plan["model_sha256"] = _fingerprint(model)
    plan["covariance_sha256"] = _fingerprint(settings)
    plan["nz"] = {}
    for key in ("lens_file", "source_file", "cluster_file"):
        if key in settings:
            plan["nz"][key] = _hash(project / settings[key])
    plan["interface"] = _hash(Path(importlib.import_module(
        f"cosmolike_{project.name}_interface").__file__))
    run.mkdir(parents=True, exist_ok=True)
    plan_file = run / "plan.json"
    if plan_file.exists():
        if _fingerprint(json.loads(plan_file.read_text())) != _fingerprint(plan):
            raise ValueError("Run inputs changed. Start a new covariance run.")
    else:
        _save(plan_file, plan)
    print(f"  {project.name}    {len(center)} derivatives at Highest {plan['highest']}")
    print(f"  Covariance inputs    {len(predictions)} checked, {len(predictions)} passed, 0 failed")
    if profiles is not None:
        print("  Profile\tLimber\tHalo\tCore\tell_max\tNL last ell\tNL samples"
              "\tCAMB boost\tk_per_logint\tkmax")
        for label, values in predictions.items():
            cosmology = values["cosmology"]
            print(f"  {label}\t{values['limber_nquad']}\t{values['halo_mass_nquad']}"
                  f"\t{values['core_accuracyboost']}\t{values['ell_max']}"
                  f"\t{values['nonlimber_lmax']}\t{values['nonlimber_nchi']}"
                  f"\t{cosmology['CAMBAccuracyBoost']}\t{cosmology['k_per_logint']}"
                  f"\t{cosmology['kmax']}")


def _fixed_matrix(run):
    """Load one run's derivative array, parameter order and prior widths.

    Check the saved digest and the retained-row indices. Refuse a changed
    archive or plan instead of mixing derivatives from different runs."""
    directory = run / "derivatives"
    inputs = json.loads((directory / "inputs.json").read_text())
    archive = directory / "fisher.npz"
    if inputs["run"] != _hash(run / "plan.json") or inputs["sha256"] != _hash(archive):
        raise ValueError("Derivative archive and current run inputs disagree")
    with np.load(archive, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["rows"], inputs["layout"]["native_rows"])
        inputs["derivatives"] = saved["derivatives"]
        inputs["names"] = saved["names"].tolist()
        inputs["gaussian_width"] = saved["gaussian_width"]
    return inputs


def _matrices(
    ci,  # compiled interface
    survey,  # project production adapter
    run,  # run folder
    settings,  # unchanged production input
    options,  # measurement space and threads
    comm,  # optional communicator
    profiles=None,  # requested endpoint and midpoint inputs
):
    """Assign whole production matrices to MPI ranks and save their components.

    Each calculation uses one OpenMP team. The array shape is the square
    of the full survey length. Each receipt binds the matrix to the input
    plan and the derivative archive. A missing or damaged matrix is rebuilt
    when this step resumes. Invalid totals fail before a receipt is written."""
    joint = "cluster_ytransform" in settings
    if joint:
        from cosmolike_notebook_utils.covariance.forecast_cluster import save_forecast
    else:
        from cosmolike_notebook_utils.covariance.forecast import save_forecast

    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    fixed = _fixed_matrix(run)
    folder = run / "matrices"
    folder.mkdir(exist_ok=True)
    if profiles is None:
        assigned = assignments(size)[rank::size]
    else:
        assigned = covariance_profiles.assigned_trials(
            profiles=profiles, rank=rank, size=size,
        )
    for name in assigned:
        target = folder / (name + ".npz")
        receipt = target.with_suffix(".json")
        if profiles is None:
            trial = _covariance_settings(original=settings, trial=name)
            definition = list(TRIALS[name])
        else:
            trial = covariance_profiles.resolve(original=settings, profile=profiles[name])
            definition = covariance_profiles.controls(settings=trial)
        if receipt.exists() and target.exists():
            previous = json.loads(receipt.read_text())
            if (previous["derivatives"] == fixed["sha256"]
                    and previous["plan"] == fixed["run"]
                    and previous["trial"] == definition
                    and previous["sha256"] == _hash(target)):
                continue
        start = perf_counter()
        if profiles is not None:
            trial["cosmology"]["accuracy_record"] = {}
        ci.set_omp_threads(n=options["threads"])
        survey.initialize(interface=ci, settings=trial)
        if profiles is not None:
            covariance_profiles.check_camb(settings=trial)
        ci.set_omp_threads(n=options["threads"])
        if profiles is not None:
            from .native_integration import _check_native_threads

            _check_native_threads(ci=ci, expected=options["threads"])
        arguments = {} if joint else {"space": options["space"]}
        initialized = perf_counter()
        result = survey.compute(
            interface=ci,
            settings=trial,
            backend=ci.covariance,
            **arguments,
        )
        finished = perf_counter()
        seconds = finished - start
        validate_matrix(matrices=result, layout=fixed["layout"])
        save_forecast(result=result, filename=target)
        _save(receipt, {
            "trial": definition, "seconds": seconds, "rank": rank,
            "setup_s": initialized - start, "matrix_s": finished - initialized,
            "threads": options["threads"], "sha256": _hash(target),
            "derivatives": fixed["sha256"], "plan": fixed["run"],
        })
        print(f"  {name}    covariance complete in {seconds:.2f} s", flush=True)


def compare(
    run,  # folder containing the derivative archive and full covariances
    profiles=None,  # survey-specific comparison instead of the global screen
):
    """Compute all FoMs from the saved matrices and the same Jacobian.

    Write the numerical comparisons, parameter errors and variance ratios
    under the run folder. Profile differences are advisory. The global
    screen returns zero only when the two-control check passes.
    Reject mixed archives, invalid measurement labels or singular matrices."""
    from .covariance_metrics import forecast_metrics

    fixed = _fixed_matrix(run)
    metrics = {}
    seconds = {}
    components = {}
    timing = {}
    definitions = TRIALS
    if profiles is not None:
        plan = json.loads((run / "plan.json").read_text())
        if plan.get("profiles") != profiles:
            raise ValueError("Saved covariance profiles differ from the survey inputs")
        definitions = plan["trials"]
        if set(definitions) != set(profiles):
            raise ValueError("Incomplete covariance profile set")
        covariance_profiles.check_halo_controls(trials=definitions)
    for name, pair in definitions.items():
        path = run / "matrices" / (name + ".npz")
        receipt = json.loads(path.with_suffix(".json").read_text())
        expected = list(pair) if profiles is None else pair
        if (receipt["derivatives"] != fixed["sha256"] or receipt["plan"] != fixed["run"]
                or receipt["trial"] != expected or receipt["sha256"] != _hash(path)):
            raise ValueError(f"Stale or damaged covariance archive for {name}")
        seconds[name] = receipt["seconds"]
        with np.load(path, allow_pickle=False) as saved:
            actual = json.loads(str(saved["settings_json"]))
            if profiles is not None:
                covariance_profiles.check_camb(settings=actual)
                if covariance_profiles.controls(settings=actual) != expected:
                    raise ValueError(f"Unexpected covariance profile in {path}")
                timing[name] = {
                    "setup_s": receipt["setup_s"],
                    "matrix_s": receipt["matrix_s"],
                }
            elif (actual["accuracy_boost"], actual["integration_accuracy"]) != pair:
                raise ValueError(f"Unexpected covariance controls in {path}")
            arrays = {key: saved[key] for key in (
                "rows", "coordinate", "gaussian", "ssc", "cng", "total",
            )}
            if "valid_indices" in fixed["layout"]:
                for field in ("valid_indices", "two_point_positions", "count_positions"):
                    arrays[field] = saved[field]
        total = validate_matrix(matrices=arrays, layout=fixed["layout"])
        if profiles is not None:
            # The joint likelihood indexes the compact matrix after removing
            # structural Y nulls. Use those same axes for each component swap.
            components[name] = {"total": total}
            for term in ("gaussian", "ssc", "cng"):
                values = arrays[term]
                if "valid_indices" in fixed["layout"]:
                    valid = fixed["layout"]["valid_indices"]
                    values = values[np.ix_(valid, valid)]
                components[name][term] = values
        metrics[name] = forecast_metrics(
            total=total,
            rows=np.array(fixed["layout"]["covariance_rows"]),
            derivatives=fixed["derivatives"],
            names=fixed["names"],
            gaussian_width=fixed["gaussian_width"],
        )
    if profiles is not None:
        return covariance_profiles.report(
            run=run,
            metrics=metrics,
            components=components,
            timing=timing,
            fixed=fixed,
        )
    result = compare_trials(metrics)
    result["seconds"] = seconds
    result["derivatives"] = fixed["sha256"]
    _save(run / "convergence.json", result)
    targets = list(metrics["default"]["fom"])
    lines = ["\t".join(["accuracy_boost", "integration_accuracy", *targets,
                        "largest_change_percent", "seconds"])]
    print("  Compare each FoM with all tested stricter settings.")
    print("  Only Default has a stricter trial in both controls.")
    print("  Boost   Level    " + "  ".join(f"{target:>15}" for target in targets)
          + "   Max |ΔFoM|    Time")
    for label, (boost, level) in TRIALS.items():
        largest = result["trials"][label]["max_fraction"]
        change = "—" if largest is None else f"{100 * largest:.4g}%"
        values = [metrics[label]["fom"][key] for key in targets]
        print(f"  {boost:5}   {level:5}    " + "  ".join(f"{v:15.6g}" for v in values)
              + f"   {change:>10}  {seconds[label]:.2f} s")
        lines.append("\t".join(map(str, [
            boost, level, *values, "" if largest is None else 100 * largest, seconds[label],
        ])))
    (run / "convergence.tsv").write_text("\n".join(lines) + "\n")
    table = ["| " + " | ".join(lines[0].split("\t")) + " |",
             "|" + " ---: |" * len(lines[0].split("\t"))]
    for line in lines[1:]:
        table.append("| " + " | ".join(line.split("\t")) + " |")
    (run / "convergence.md").write_text("\n".join(table) + "\n")
    if result["selected"] is None:
        print("  FAIL  Default missed the 1% limit. Higher settings need further refinement.")
        return 1
    boost, level = TRIALS[result["selected"]]
    print(f"  First setting below 1%    accuracy_boost={boost}, integration_accuracy={level}")
    print("  The remaining rows diagnose individual changes.")
    return 0


def main(
    project,  # path to the project
    profiles=None,  # optional survey profiles and independent halo trials
):
    """Run one covariance step for the supplied project folder.

    Parse the step, run path and MPI mode from the command line. The two
    numerical steps require a checked plan. The comparison reads saved
    arrays only. An unsupported invocation or invalid result fails the run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step", choices=("check", "derivatives", "matrices", "fourier_caps", "compare"),
    )
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    comm = None
    if args.mpi:
        if args.step not in ("derivatives", "matrices", "fourier_caps"):
            parser.error("--mpi is for derivatives, matrices and fourier_caps")
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", 1)) > 1:
        parser.error("Use --mpi for a multi-rank step")
    run = args.run.resolve()
    if args.step == "compare":
        return compare(run=run, profiles=profiles)
    ci, survey, settings, options = _resolve(project)
    fourier_profiles = profiles is not None and options["space"] == "fourier"
    if fourier_profiles and not getattr(ci, "has_covariance_svd", False):
        raise RuntimeError(
            f"Rebuild {project.name} with the covariance SVD bindings before running the scan"
        )
    if args.step == "fourier_caps" and not fourier_profiles:
        parser.error("fourier_caps needs a Fourier covariance profile suite")
    if args.step != "check" and not (run / "plan.json").is_file():
        raise ValueError("Run the settings check before the numerical steps")
    if comm is None or comm.Get_rank() == 0:
        _check_inputs(
            project=project,
            run=run,
            settings=settings,
            space=options["space"],
            profiles=profiles,
        )
    if args.step == "check":
        return 0
    if comm is not None:
        comm.Barrier()
    if args.step == "fourier_caps":
        from .fourier_covariance_scan import run_scan

        return run_scan(
            ci=ci, survey=survey, settings=settings, profiles=profiles,
            run=run, comm=comm, threads=options["threads"],
        )
    if args.step == "derivatives":
        if profiles is not None and (run / "derivatives/inputs.json").is_file():
            _fixed_matrix(run)
            if comm is None or 0 == comm.Get_rank():
                print("  Reused the verified derivative archive")
            return 0
        _derivatives(project=project, run=run, ci=ci, settings=settings,
                     space=options["space"], comm=comm)
    else:
        _matrices(
            ci=ci,
            survey=survey,
            run=run,
            settings=settings,
            options=options,
            comm=comm,
            profiles=profiles,
        )
    return 0
