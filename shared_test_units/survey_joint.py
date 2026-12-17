"""Build and replay a full, case-specific Fisher for survey test points."""

from copy import deepcopy
from hashlib import sha256
import importlib
import json
from pathlib import Path

import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.yaml import yaml_dump

from . import common, fisher, survey_joint_draws, survey_points
from .common import check_focused_groups, make_model
from .emulator import _fisher_derivative_mode


METRIC = "prior_bounded_joint_covariance_v1"
SAMPLE_POWER = 18
SCRAMBLES = (137, 138)
MIN_EFFECTIVE = 200


def refined(info):
    """Apply the survey Fisher Higher controls on the derivative path only."""
    derivative = deepcopy(info)
    block, = derivative["likelihood"].values()
    block["accuracyboost"] = max(block["accuracyboost"], 2.0)
    block["integration_accuracy"] = max(abs(block["integration_accuracy"]), 1)
    block["nonlimber_accuracyboost"] = max(block["nonlimber_accuracyboost"], 16.0)
    block["nonlimber_tolerance_gg"] = 0.0
    block["nonlimber_tolerance_gs"] = 0.0
    camb = derivative["theory"]["camb"]["extra_args"]
    camb["AccuracyBoost"] = max(camb["AccuracyBoost"], 2.0)
    camb["k_per_logint"] = max(camb["k_per_logint"], 50)
    return derivative


def sampled_center(info):
    """Use exactly the coordinates Cobaya varies, in its own order."""
    names = list(Parameterization(info_params=info["params"]).sampled_params())
    override = info["sampler"]["evaluate"]["override"]
    missing = set(names) - set(override)
    if missing:
        raise ValueError(f"Missing fiducial values for {sorted(missing)}")
    return {name: float(override[name]) for name in names}


def fisher_inputs(info):
    """Resolve the hard cuts and finite differences on a private model copy."""
    model_info = deepcopy(info)
    center = sampled_center(info)
    model_info.pop("sampler")
    model_info.pop("output", None)
    priors = model_info.get("prior", {})
    baryon = priors.pop("emulator_omegabh2_cap", None)
    cuts = fisher.prepare_amplitude_bias_cuts(info=model_info, declared=None)
    if cuts is None:
        cuts = fisher.declared_amplitude_bias_cuts(priors=priors)
    if baryon is not None:
        expected = "lambda omegab, H0: 0.0 if omegab*(H0/100)**2 < 0.035 else -np.inf"
        if baryon != expected:
            raise ValueError("Unknown physical baryon-density prior in the survey input")
        model_info["prior"]["emulator_omegabh2_cap"] = baryon
        cuts["emulator_omegabh2_cap"] = (
            "omegab",
            "H0",
            1.0,
            100.0,
            0.035,
        )
    if set(model_info.get("prior", {})) != set(cuts):
        raise ValueError("Declare every external prior in the joint survey Fisher")
    names = list(center)
    fisher._fisher_bounds_and_steps(
        names=names,
        params=model_info["params"],
        center=center,
        steps=None,
        single_step=True,
    )
    name, = model_info["likelihood"]
    options = model_info["likelihood"][name]
    options["nonlimber_tolerance_gg"] = 0.0
    options["nonlimber_tolerance_gs"] = 0.0
    return model_info, center, cuts


def _bias_steps(
    model,  # initialized refined model
    likelihood,  # native prediction and likelihood
    center,  # all sampled parameters
    precision,  # full masked data metric
    quadratic,  # active b2 names
    comm,  # optional MPI communicator
):
    """Check h versus 2h for every quadratic bias, including the zero switch."""
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    predict = fisher._FisherPrediction(
        model=model,
        likelihood=likelihood,
        select_vector=None,
        n_data=len(precision),
        selected=slice(None),
    )
    local = {}
    problem = None
    try:
        base = predict(center)
        for index in range(rank, len(quadratic), size):
            name = quadratic[index]
            h = 0.025 * abs(center[name])
            if not 0 < h or abs(center[name]) + 4*h >= 3.0:
                raise ValueError(f"Invalid quadratic bias stencil at {name}={center[name]}")
            offsets = {0: np.zeros_like(base)}
            for i in (-4, -2, -1, 1, 2, 4):
                trial = dict(center)
                trial[name] += i*h
                offsets[i] = predict(trial) - base
            slopes = []
            for j in (1, 2):
                column = np.stack([offsets[i*j] for i in range(-2, 3)])
                slopes.append(fisher._fisher_stencil_derivative(column, j*h))
            change = slopes[1] - slopes[0]
            norm = float(slopes[0] @ precision @ slopes[0])
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError(f"Unresolved quadratic response for {name}")
            fraction = float(np.sqrt((change @ precision @ change) / norm))
            if not np.isfinite(fraction) or fraction >= 0.01:
                raise ValueError(f"{name} derivative changed by {fraction:.6%} at twice the step")
            local[name] = {"h": h, "relative_derivative_difference": fraction}
            if 0 == index:
                around = []
                for value in (-1.e-5, 0., 1.e-5):
                    trial = dict(center)
                    trial[name] = value
                    around.append(predict(trial))
                jump = 0.5 * (around[0] + around[2]) - around[1]
                local[name]["even_jump_delta_chi2_at_zero"] = float(jump @ precision @ jump)
        np.testing.assert_array_equal(predict(center), base)
    except Exception as error:
        problem = f"rank {rank}: {type(error).__name__}: {error}"
    parts = [(local, problem)] if comm is None else comm.allgather((local, problem))
    checks = {}
    for records, issue in parts:
        if issue:
            raise ValueError(issue)
        checks.update(records)
    if set(checks) != set(quadratic):
        raise ValueError("Incomplete set of quadratic-bias derivative checks")
    return checks


def metric_for_case(
    project,  # survey project directory
    case,  # selected native vector layout
):
    """Read precision and mask from this likelihood, including joint clusters."""
    from .survey_accuracy import survey

    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    _, read_mask, read_precision, _ = survey(ci=ci, case=case)
    mask = np.asarray(read_mask()).reshape(-1)
    precision = np.array(read_precision(), dtype=np.float64)
    if not np.isin(mask, (0, 1)).all() or not mask.any():
        raise ValueError("Invalid joint Fisher mask")
    if precision.shape != (mask.size, mask.size) or not np.isfinite(precision).all():
        raise ValueError("Invalid joint Fisher precision matrix")
    if not np.array_equal(mask.astype(bool), np.diag(precision) > 0):
        raise ValueError("Joint Fisher metric does not match the active survey mask")
    return precision


def reference_identity(
    project,  # owning project
    case,  # observable layout
    likelihood,  # initialized survey
    precision,  # current full masked precision
    folder,  # derivative archive
):
    """Bind a point forecast to its model, native data and numerical evidence."""
    from .survey_accuracy import _code_digest, survey

    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    _, mask, _, data = survey(ci=ci, case=case)
    signature = sha256(precision.tobytes())
    signature.update(np.asarray(mask()).tobytes())
    signature.update(np.asarray(data()).tobytes())
    for key in ("lens_file", "source_file", "nz_cluster_file"):
        path = getattr(likelihood, key, None)
        if path:
            signature.update(Path(path).read_bytes())
    source = sha256(_code_digest(project).encode())
    for module in (common, fisher, survey_joint_draws, survey_points):
        source.update(Path(module.__file__).read_bytes())
    source.update(Path(__file__).read_bytes())
    return {
        "survey": signature.hexdigest(),
        "sources": source.hexdigest(),
        "matrix": sha256((folder / "fisher.npz").read_bytes()).hexdigest(),
        "reference": sha256((folder / "reference.json").read_bytes()).hexdigest(),
        "covariance": sha256((folder / "bounded_covariance.txt").read_bytes()).hexdigest(),
        "model": sha256((folder / "benchmark.yaml").read_bytes()).hexdigest(),
    }


def verify_reference(
    project,  # survey root
    case,  # native layout
    info,  # current model, possibly with selected numerical controls
    folder,  # previously completed Fisher
):
    """Verify the live masked data before a resume reuses saved draws."""
    model_info, _, _ = fisher_inputs(info)
    name, = model_info["likelihood"]
    with make_model(info=model_info) as model:
        precision = metric_for_case(project=project, case=case)
        identity = reference_identity(
            project=project,
            case=case,
            likelihood=model.likelihood[name],
            precision=precision,
            folder=folder,
        )
    if json.loads((folder / "identity.json").read_text()) != identity:
        raise ValueError(f"{folder}: joint Fisher inputs changed. Start a fresh run.")
    return precision


def check_ranks(
    comm,  # optional communicator
    model,  # live CAMB model
    likelihood,  # survey likelihood
    info,  # resolved settings and priors
    center,  # full sampled point
    precision,  # raw masked inverse covariance
):
    """Check the native state before combining columns from different ranks."""
    from .survey_accuracy import digest

    prediction = fisher._FisherPrediction(
        model=model,
        likelihood=likelihood,
        select_vector=None,
        n_data=len(precision),
        selected=slice(None),
    )
    vector = prediction(center)
    if comm is not None:
        identity = (
            digest(info),
            sha256(precision.tobytes()).hexdigest(),
            sha256(vector.tobytes()).hexdigest(),
        )
        if 1 != len(set(comm.allgather(identity))):
            raise ValueError("Joint Fisher ranks disagree on the configuration, precision or fiducial prediction")


def fit(
    project,  # survey root
    case,  # selected mask and combination
    info,  # resolved configuration with derivative controls
    folder,  # run-local archive directory
    comm,  # optional MPI communicator
    quadratic=(),  # additional bias coordinates to check before differentiation
):
    """Distribute one complete five-point Fisher over all active dimensions."""
    from .survey_accuracy import check_root_phase, save

    rank = 0 if comm is None else comm.Get_rank()
    model_info, center, cuts = fisher_inputs(info)
    name, = model_info["likelihood"]
    problem = None
    if 0 == rank:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "benchmark.yaml").write_text(yaml_dump(info))
        except OSError as error:
            problem = str(error)
    check_root_phase(comm=comm, problem=problem)
    with make_model(info=model_info) as model:
        likelihood = model.likelihood[name]
        if list(model.parameterization.sampled_params()) != list(center):
            raise ValueError("Cobaya changed the joint Fisher parameter order")
        precision = metric_for_case(project=project, case=case)
        with _fisher_derivative_mode(likelihood=likelihood, project=project):
            check_ranks(
                comm=comm,
                model=model,
                likelihood=likelihood,
                info=info,
                center=center,
                precision=precision,
            )
            if quadratic:
                checks = _bias_steps(
                    model=model,
                    likelihood=likelihood,
                    center=center,
                    precision=precision,
                    quadratic=quadratic,
                    comm=comm,
                )
            fisher.compute_matter_emulator_fisher(
                model=model,
                likelihood=likelihood,
                center=center,
                precision=precision,
                params=model.info()["params"],
                output=folder,
                parameters=list(center),
                amplitude_bias_cuts=cuts,
                single_step=True,
                sample=False,
                mpi_comm=comm,
            )
        if 0 == rank:
            try:
                if quadratic:
                    save(folder / "quadratic_stencils.json", checks)
                export_reference(folder=folder, info=info)
                identity = reference_identity(
                    project=project,
                    case=case,
                    likelihood=likelihood,
                    precision=precision,
                    folder=folder,
                )
                save(folder / "identity.json", identity)
            except Exception as error:
                problem = f"{name}: {type(error).__name__}: {error}"
        check_root_phase(comm=comm, problem=problem)
    return precision


def read_joint(
    folder,  # stored derivative archive
    info,  # configuration which defines the sampled coordinates
):
    """Reject omitted parameters, changed centers or an invalid joint metric."""
    center = sampled_center(info)
    with np.load(folder / "fisher.npz", allow_pickle=False) as archive:
        names = archive["names"].tolist()
        if names != list(center):
            raise ValueError("The full Fisher must include every sampled coordinate in order")
        mu = archive["center"]
        if not np.array_equal(mu, list(center.values())):
            raise ValueError("Joint Fisher fiducial changed")
        matrix = archive["fisher"]
        bounds = archive["lower"], archive["upper"]
    if (matrix.shape != (len(names), len(names)) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=1.e-10, atol=1.e-10)):
        raise ValueError("Invalid Fisher shape, symmetry or entries")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"Unresolved joint Fisher for {names}; check the model and derivatives") from error
    return names, mu, matrix, bounds


def _sampling_record(folder):
    """Bind the proposal to its joint Fisher, integration controls and checks."""
    files = {}
    for filename in (
        "fisher.npz",
        "bounded_covariance.txt",
        "sampling_checks.txt",
        "sampling_convergence.txt",
        "sampling_definition.txt",
    ):
        files[filename] = sha256((folder / filename).read_bytes()).hexdigest()
    return {
        "metric": METRIC,
        "sample_power": SAMPLE_POWER,
        "seeds": list(SCRAMBLES),
        "minimum_effective": MIN_EFFECTIVE,
        "sha256": files,
    }


def read_covariance(
    folder,  # run-local joint forecast
    names,  # ordered sampled coordinates in the raw archive
):
    """Require the complete covariance from a successful bounded integration."""
    record = json.loads((folder / "reference.json").read_text())
    if record.get("sampling") != _sampling_record(folder):
        raise ValueError(f"{folder}: bounded covariance or Fisher inputs changed. Redraw points.")
    path = folder / "bounded_covariance.txt"
    with path.open() as stream:
        header = stream.readline().removeprefix("# ").split()
    covariance = np.loadtxt(path, ndmin=2)
    if header != names or record["names"] != names:
        raise ValueError(f"{path}: covariance coordinates differ from the joint Fisher.")
    if (covariance.shape != (len(names), len(names))
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=1.e-10, atol=1.e-12)):
        raise ValueError(f"{path}: expected one symmetric finite covariance over all parameters.")
    np.linalg.cholesky(covariance)
    return covariance


def export_reference(
    folder,  # run-local Fisher directory
    info,  # resolved model with fiducial
):
    """Use the same named reference format as the ordinary survey draw tools."""
    from .survey_accuracy import save

    names, mu, matrix, bounds = read_joint(folder=folder, info=info)
    # The Fisher already contains Gaussian prior curvature. Integrate its
    # hard cuts once, then keep the bounded covariance for every replay.
    samples = fisher.sample_matter_emulator_fisher(
        output=folder,
        sample_power=SAMPLE_POWER,
        seeds=SCRAMBLES,
        min_effective=MIN_EFFECTIVE,
        save_samples=False,
    )
    if list(samples["names"]) != names:
        raise ValueError(f"{folder}: integration changed the order of the Fisher columns.")
    covariance = samples["covariance"]
    np.linalg.cholesky(covariance)
    np.savetxt(
        fname=folder / "bounded_covariance.txt",
        X=covariance,
        header=" ".join(names),
    )
    record = {
        "names": names,
        "center": mu.tolist(),
        "sampling": _sampling_record(folder),
    }
    for key, side in zip(("lower", "upper"), bounds, strict=True):
        record[key] = [float(v) if np.isfinite(v) else None for v in side]
    np.savetxt(
        fname=folder / "fisher.txt",
        X=matrix,
        header=" ".join(names),
    )
    save(folder / "reference.json", record)


def joint_draws(
    folder,  # run-local full Fisher
    info,  # sampled priors including the physical hard cuts
    seed,  # independent deterministic focused and broad sequences
):
    """Draw and classify every focused row in the same prior-bounded metric."""
    names, mu, unused_fisher, bounds = read_joint(folder=folder, info=info)
    covariance = read_covariance(folder=folder, names=names)
    focused, broad = survey_joint_draws.draw_joint_points(
        info=info,
        names=names,
        center=mu,
        covariance=covariance,
        bounds=bounds,
        seed=seed,
    )
    coordinates = np.array([[point[name] for name in names] for point in focused])
    radii = common.focused_radius2(
        rows=coordinates,
        center=mu,
        matrix=covariance,
        matrix_kind="covariance",
    )
    inner = check_focused_groups(
        radius2=radii,
        dimension=len(names),
        label="Survey joint Fisher",
    )
    if not np.all(np.ptp(coordinates, axis=0) > 0):
        raise ValueError("A focused Fisher coordinate never varies")
    return focused, broad, radii.tolist(), inner.tolist()
