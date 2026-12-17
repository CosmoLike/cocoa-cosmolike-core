"""Compare galaxy clustering projections on the survey accuracy point banks.

The ordinary study keeps quadratic bias fixed. Each free-bias comparison
computes a joint Fisher for this mask, alignment model and cosmology. The
25 focused rows and 25 separate prior draws are shared by all engines.
Use --check for configuration validation, --fisher to compute and draw,
and the default action to compare the verified predictions.

Run ``python shared_test_units/survey_bias.py --project PROJECT --case LABEL
--check`` to inspect the input without a model. Use ``--mpi`` under mpi4py.
"""

import argparse
from copy import deepcopy
from hashlib import sha256
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

# Direct execution starts Python in shared_test_units/, one level below the
# package root; add that root before importing the shared modules.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared_test_units.survey_accuracy import (
    check_root_phase,
    configuration,
    digest,
    save,
    controls,
    distance,
    evaluate,
)
from shared_test_units import survey_joint
from shared_test_units.nonlimber_bias import quadratic_bias_center
from shared_test_units.survey_test_settings import load as load_survey_settings


# The LSST free-quadratic-bias comparison uses this flat support for b2.
BIAS_MIN = -3.0
BIAS_MAX = 3.0
# Refinement tests four times the production radial density; KL starts at 4.
RADIAL_FACTOR = 4.0
# The focused and broad rows each have this count in survey_accuracy.
POINT_COUNT = 25
# The free-bias projection comparison uses the two published SVD ranks.
SVD_RANKS = (5, 16)
# The ordinary accuracy checks use this full-metric focused threshold.
FOCUSED_LIMIT = 0.2


def load_case(
    project,  # survey project directory
    label,  # case name in accuracy_run.py
):
    """Load the survey case table without constructing a theory model.

    The case table defines which example, prior and mask supplied the saved
    joint points. Loading that table prevents a label from silently using a
    different example when this study is resumed.

    Arguments:
      project = path to one survey project.
      label   = key in that project's accuracy_run.CASES.

    Returns:
      Case selected by label.

    Raises:
      ValueError when the label or case table is missing.
    """
    path = project / "tests/data_vector/accuracy_run.py"
    spec = importlib.util.spec_from_file_location("survey_accuracy_run", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load survey cases from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if label not in module.CASES:
        raise ValueError(f"{label} is absent from {path}")
    return module.CASES[label]


def free_bias_model(info):
    """Vary b2 with the sampled lens bins, using the LSST study fiducial."""
    center = info["sampler"]["evaluate"]["override"]
    params = info["params"]
    quadratic_names = []
    for linear in survey_joint.sampled_center(info):
        if "_B1_" not in linear:
            continue
        quadratic = linear.replace("_B1_", "_B2_", 1)
        spec = params.get(quadratic)
        if not isinstance(spec, dict) or spec.get("value") != 0 or "prior" in spec:
            raise ValueError(f"Expected fixed zero {quadratic} before the free-bias test")
        # The relation sets the expansion point only. Each b2 has its own
        # derivative column and prior, as in nonlimber_bias.BiasStudy.
        b = center[linear]
        value = quadratic_bias_center(linear=b)
        if not BIAS_MIN < value < BIAS_MAX or 0 == value:
            raise ValueError(f"Invalid quadratic bias center {quadratic}={value}")
        center[quadratic] = value
        spec.pop("value")
        spec["prior"] = {"min": BIAS_MIN, "max": BIAS_MAX}
        quadratic_names.append(quadratic)
    if not quadratic_names:
        raise ValueError("The free-bias study needs sampled linear galaxy biases")
    return quadratic_names


def prepare(
    project,  # project directory
    label,  # exact mask and physical model
):
    """Resolve the free-bias Fisher and matched comparisons independently of draw files."""
    case = load_case(project=project, label=label)
    declarations = load_survey_settings(
        project=project,
        required=("bias_production", "bias_fourier_layout", "bias_fisher"),
    )
    if "gg" not in case.active:
        raise ValueError(f"{label} has no galaxy clustering block")
    info = configuration(project=project, case=case)
    quadratic_names = free_bias_model(info)

    likelihood_name, = info["likelihood"]
    base = info["likelihood"][likelihood_name]
    if (0 != base["adopt_limber_gg"]
            or base["nonlimber_accuracyboost"] <= 0
            or base["lmax_nonlimber"] <= 0):
        raise ValueError(f"{label} needs active non-Limber gg and positive controls")
    cap = int(base["lmax_nonlimber"])
    production = declarations["bias_production"]
    if production is not None:
        production_rank, production_cap = production
        if (1 != base["nonlimber_lowrank_gg"]
                or production_rank != base["nonlimber_lowrank_rank"]
                or production_cap != base["nonlimber_lowrank_lmax"]):
            raise ValueError(
                f"{project.name} production must retain SVD rank "
                f"{production_rank} to {production_cap}"
            )
        cap = int(base["nonlimber_lowrank_lmax"])
    radial = float(base["nonlimber_accuracyboost"])
    modes = {}
    for name, switch, rank, boost in (
        ("fkem", 0, 5, radial),
        ("svd5", 1, SVD_RANKS[0], radial),
        ("svd16", 1, SVD_RANKS[1], radial),
        ("fkem_radial", 0, 5, radial * RADIAL_FACTOR),
        ("svd16_radial", 1, SVD_RANKS[1], radial * RADIAL_FACTOR),
    ):
        setting = deepcopy(info)
        block = setting["likelihood"][likelihood_name]
        block["lmax_nonlimber"] = cap
        block["nonlimber_lowrank_lmax"] = cap
        block["nonlimber_lowrank_gg"] = switch
        block["nonlimber_lowrank_rank"] = rank
        block["nonlimber_accuracyboost"] = boost
        block["nonlimber_tolerance_gg"] = 0.0
        block["nonlimber_tolerance_gs"] = 0.0
        modes[name] = setting
    if production is not None:
        setting = deepcopy(modes["svd5"])
        block = setting["likelihood"][likelihood_name]
        block["nonlimber_lowrank_rank"] = production_rank
        modes["svd2_matched"] = setting
        setting = deepcopy(modes["svd2_matched"])
        block = setting["likelihood"][likelihood_name]
        block["lmax_nonlimber"] = int(base["lmax_nonlimber"])
        modes["svd2_production_caps"] = setting
    forecast = survey_joint.refined(modes["fkem"])
    native = forecast["likelihood"][likelihood_name]
    native.update(declarations["bias_fisher"])
    survey_joint.fisher_inputs(forecast)
    provenance = {
        "case": label,
        "seed": 25026,
        "quadratic_names": quadratic_names,
        "quadratic_prior": [BIAS_MIN, BIAS_MAX],
        "fisher_names": list(survey_joint.sampled_center(forecast)),
        "focused_count": POINT_COUNT,
        "broad_count": POINT_COUNT,
        "focused_scope": "Joint Fisher including all active quadratic biases",
        "metric": survey_joint.METRIC,
        "matched_gg_cap": cap,
        "matched_gs_cap": cap,
        "radial_base": radial,
        "radial_refined": radial * RADIAL_FACTOR,
    }
    return case, forecast, modes, provenance


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def proof(
    project,  # project containing the likelihood and sources
    forecast,  # private joint forecast inputs
    folder,  # study output directory
    precision,  # native data precision for the current case
):
    """Bind the sampled points to the inputs, code, survey metric and full matrix."""
    from shared_test_units.survey_accuracy import _code_digest
    from shared_test_units import common, fisher, survey_joint_draws, survey_points

    code = {}
    for path in (
        __file__,
        common.__file__,
        fisher.__file__,
        survey_joint.__file__,
        survey_joint_draws.__file__,
        survey_points.__file__,
    ):
        code[Path(path).name] = checksum(Path(path))
    files = {}
    for name in (
        "fisher.npz",
        "benchmark.yaml",
        "quadratic_stencils.json",
        "bounded_covariance.txt",
        "reference.json",
    ):
        files[name] = checksum(folder / name)
    return {
        "survey_code": _code_digest(project),
        "sources": code,
        "files": files,
        "forecast": digest(forecast),
        "precision_sha256": sha256(precision.tobytes()).hexdigest(),
    }


def point_record(
    folder,  # run-local Fisher and point bank
    forecast,  # actual sampled priors and center
    provenance,  # names, seed and mask label
    receipt,  # hashes of configuration, model, Fisher and metric
):
    """Reproduce and classify all 25 joint focused and 25 prior points."""
    focused, broad, radii, inner = survey_joint.joint_draws(
        folder=folder,
        info=forecast,
        seed=provenance["seed"],
    )
    return {
        "source_sha256": receipt["files"]["fisher.npz"],
        "joint_fisher": receipt,
        "provenance": provenance,
        "groups": ["focused"] * POINT_COUNT + ["broad"] * POINT_COUNT,
        "points": focused + broad,
        "focused_radius2": radii,
        "focused_inner": inner,
    }


def study_points(
    project,  # project root
    case,  # mask, likelihood and physics
    forecast,  # full free-bias derivative model
    provenance,  # point and setting definitions
    folder,  # case-local files
    comm,  # optional MPI communicator
    build,  # compute a new matrix and point banks
):
    """Generate or verify the same full bank on rank zero before distribution."""
    rank = 0 if comm is None else comm.Get_rank()
    if build:
        precision = survey_joint.fit(
            project=project,
            case=case,
            info=forecast,
            folder=folder,
            comm=comm,
            quadratic=provenance["quadratic_names"],
        )
    else:
        precision = survey_joint.verify_reference(
            project=project,
            case=case,
            info=forecast,
            folder=folder,
        )
    receipt = proof(
        project=project,
        forecast=forecast,
        folder=folder,
        precision=precision,
    )
    if comm is not None:
        signatures = comm.allgather(digest(receipt))
        if 1 != len(set(signatures)):
            raise ValueError(f"{folder.name}: ranks disagree on joint Fisher inputs")
    problem = None
    saved = None
    if 0 == rank:
        try:
            path = folder / "bias_points.json"
            saved = point_record(
                folder=folder,
                forecast=forecast,
                provenance=provenance,
                receipt=receipt,
            )
            if build:
                save(path, saved)
                dimension = len(provenance["fisher_names"])
                print(f"Joint Fisher    {dimension} parameters    "
                      "25 focused points (13 inner, 12 shell)    25 broad-prior points",
                      flush=True)
            elif saved != json.loads(path.read_text()):
                raise ValueError(f"Stale free-bias points in {path}. Repeat --fisher.")
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
    check_root_phase(comm=comm, problem=problem)
    if comm is not None:
        saved = comm.bcast(saved, root=0)
    return saved


def run_case(
    comm,  # MPI communicator or None
    project,  # survey project directory
    label,  # case key in accuracy_run.py
    run,  # run folder holding input and output
    action,  # check, fisher, verify, verify-results or compare
):
    """Evaluate each projection on identical rows and score the full vector.

    Every rank owns a strided set of complete points for every mode. The
    inverse covariance is obtained from the same survey model and mask as
    the vectors. A declared production-cap result is a separate diagnostic
    from comparisons made at a matched multipole cap.

    Arguments:
      comm    = MPI communicator or None for one process.
      project = path to one survey project.
      label   = accuracy_run case key.
      run     = directory holding the free-bias Fisher, points and scores.
      action  = check inputs, build the Fisher, verify points or saved
                results, or compare projections.

    Returns:
      None. Rank zero writes a JSON report and compressed prediction arrays.

    Raises:
      ValueError when masks, metrics, point banks or predictions disagree.
    """
    case, forecast, modes, provenance = prepare(
        project=project,
        label=label,
    )
    declarations = load_survey_settings(
        project=project,
        required=("bias_production", "bias_fourier_layout"),
    )
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    if "check" == action:
        if 0 == rank:
            inspected = {}
            for name, info in modes.items():
                inspected[name] = controls(info)
                inspected[name]["physical_camb"] = info["theory"]["camb"]["extra_args"]
            report = {
                "fisher": controls(forecast),
                "modes": inspected,
                **provenance,
            }
            print(json.dumps(report, indent=2))
        return
    folder = run / "tests/data_vector/survey_bias" / label
    record = study_points(
        project=project,
        case=case,
        forecast=forecast,
        provenance=provenance,
        folder=folder,
        comm=comm,
        build="fisher" == action,
    )
    if action in ("fisher", "verify"):
        return
    points = record["points"]
    provenance["point_sha256"] = checksum(folder / "bias_points.json")
    provenance["fisher_sha256"] = record["source_sha256"]
    provenance["comparisons_sha256"] = digest(modes)
    if "verify-results" == action:
        saved = json.loads((folder / "results.json").read_text())
        if (saved["provenance"] != provenance
                or saved["predictions_sha256"] != checksum(folder / "predictions.npz")
                or saved["precision_sha256"] != record["joint_fisher"]["precision_sha256"]
                or saved["scores_sha256"] != digest(saved["scores"])):
            raise ValueError(f"{label}: free-bias comparison changed since the joint draw")
        report_comparisons(label=label, scores=saved["scores"])
        return
    if size > len(points):
        raise ValueError(f"Use at most {len(points)} MPI ranks for {label}")
    indices = list(range(rank, len(points), size))
    local = {}
    identity = None
    precision = None
    for name, info in modes.items():
        settings = controls(info)
        rows, current, matrix = evaluate(
            project=project,
            case=case,
            info=info,
            setting=settings,
            points=[points[index] for index in indices],
            warmup=points[-1],
            mode="scores",
        )
        if identity is not None and current != identity:
            raise ValueError(f"{label} changed survey mask or covariance in {name}")
        identity = current
        if precision is None:
            precision = matrix
        else:
            np.testing.assert_array_equal(precision, matrix)
        local[name] = np.stack([row["vector"] for row in rows])
    batch = (indices, local, identity)
    gathered = [batch] if comm is None else comm.gather(batch, root=0)
    if 0 != rank:
        return
    if len({part[2] for part in gathered}) != 1:
        raise ValueError(f"{label} MPI ranks used different masked survey data")
    order = np.argsort(np.concatenate([part[0] for part in gathered]))
    ids = np.concatenate([part[0] for part in gathered])[order]
    np.testing.assert_array_equal(ids, np.arange(len(points)))
    vectors = {}
    for name in modes:
        combined = np.concatenate([part[1][name] for part in gathered])
        vectors[name] = combined[order]
    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    if "N" in case.active:
        sizes = list(ci.compute_data_vector_cluster_sizes())
        if len(sizes) != 7 or sum(sizes) != vectors["fkem"].shape[1]:
            raise ValueError(f"{label} cluster block sizes disagree with its vector")
        gg_start = sum(sizes[:2])
        gg_end = gg_start + sizes[2]
    elif declarations["bias_fourier_layout"]:
        sizes = list(ci.compute_data_vector_3x2pt_fourier_sizes())
        if len(sizes) != 3 or sum(sizes) > vectors["fkem"].shape[1]:
            raise ValueError(f"{label} Fourier block sizes disagree with its vector")
        gg_start = sum(sizes[:2])
        # An appended Fourier gg-cross block is also galaxy clustering.
        gg_end = vectors["fkem"].shape[1]
    else:
        sizes = list(ci.compute_data_vector_3x2pt_real_sizes())
        if len(sizes) != 3 or sum(sizes) != vectors["fkem"].shape[1]:
            raise ValueError(f"{label} optical block sizes disagree with its vector")
        gg_start = sum(sizes[:2])
        gg_end = gg_start + sizes[2]
    for name in ("svd5", "svd16"):
        if not np.array_equal(vectors["fkem"][:, :gg_start],
                              vectors[name][:, :gg_start]):
            raise ValueError(f"{label} {name} changed a block before gg")
        if not np.array_equal(vectors["fkem"][:, gg_end:],
                              vectors[name][:, gg_end:]):
            raise ValueError(f"{label} {name} changed a block after gg")
    if np.array_equal(vectors["fkem"][:, gg_start:gg_end],
                      vectors["svd16"][:, gg_start:gg_end]):
        raise ValueError(f"{label} FKEM and SVD rank 16 have identical gg rows")
    pairs = (
        ("fkem", "svd5"),
        ("fkem", "svd16"),
        ("svd5", "svd16"),
        ("fkem", "fkem_radial"),
        ("svd16", "svd16_radial"),
    )
    if declarations["bias_production"] is not None:
        pairs += (
            ("svd2_matched", "svd5"),
            ("svd2_matched", "svd16"),
            ("svd2_production_caps", "svd2_matched"),
        )
    scores = {}
    for left, right in pairs:
        key = f"{left}_vs_{right}"
        scores[key] = []
        for first, second in zip(vectors[left], vectors[right], strict=True):
            scores[key].append(distance(
                left=first,
                right=second,
                precision=precision,
            ))
    if sha256(precision.tobytes()).hexdigest() != record["joint_fisher"]["precision_sha256"]:
        raise ValueError(f"{label} comparison uses a different data precision from its Fisher")
    np.savez_compressed(folder / "predictions.npz", **vectors)
    mode_settings = {}
    for name, info in modes.items():
        mode_settings[name] = controls(info)
        mode_settings[name]["physical_camb"] = info["theory"]["camb"]["extra_args"]
        likelihood_name, = info["likelihood"]
        mode_settings[name]["IA_model"] = info["likelihood"][likelihood_name]["IA_model"]
        block = info["likelihood"][likelihood_name]
        mode_settings[name]["bias_model"] = block["bias_model"]
    record = {
        "provenance": provenance,
        "modes": mode_settings,
        "survey_identity": identity,
        "vector_length": int(precision.shape[0]),
        "gg_rows": [gg_start, gg_end],
        "precision_sha256": sha256(precision.tobytes()).hexdigest(),
        "scores": scores,
        "scores_sha256": digest(scores),
        "predictions_sha256": checksum(folder / "predictions.npz"),
    }
    (folder / "results.json").write_text(json.dumps(record, indent=2) + "\n")
    report_comparisons(label=label, scores=scores)


def report_comparisons(
    label,  # probe name in the log
    scores,  # 25 focused and 25 broad distances for each comparison
):
    """Count focused checks before rounding the maxima for display."""
    failures = []
    checked = 0
    for name, values in scores.items():
        print(f"{label} {name}: focused max {max(values[:POINT_COUNT])}; "
              f"broad max {max(values[POINT_COUNT:])}", flush=True)
        if name == "svd2_production_caps_vs_svd2_matched":
            continue
        checked += len(values[:POINT_COUNT])
        for index, value in enumerate(values[:POINT_COUNT]):
            if value >= FOCUSED_LIMIT or not np.isfinite(value):
                failures.append((name, index, value))
    print(f"Focused comparisons (Δχ² < {FOCUSED_LIMIT:g})    {checked} checked, "
          f"{checked - len(failures)} passed, {len(failures)} failed", flush=True)
    if failures:
        details = ", ".join(
            f"{name} point {index}: {value:.4g}"
            for name, index, value in failures
        )
        raise ValueError(f"{label} focused projection distances exceed "
                         f"{FOCUSED_LIMIT}: {details}")


def main():
    """Parse a run-local survey bias comparison and distribute its models.

    Arguments:
      none; command-line options name the project, case and run directory.

    Returns:
      integer process status for use by the project shell driver.

    Raises:
      argparse errors for missing paths or invalid MPI usage.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--run", type=Path)
    stage = parser.add_mutually_exclusive_group()
    for action in ("check", "fisher", "verify", "verify-results"):
        stage.add_argument("--" + action, action="store_const", dest="action", const=action)
    parser.set_defaults(action="compare")
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    run_name = args.run or os.environ.get("COCOA_TEST_RUN")
    if run_name is None:
        parser.error("Pass --run or set COCOA_TEST_RUN")
    run = Path(run_name).resolve()
    sys.path.insert(0, str(project / "tests"))
    interface = os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface")
    sys.path.insert(0, str(interface))
    sys.path.insert(0, str(project.parents[1] / "cobaya"))
    comm = None
    if args.mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Pass --mpi for more than one process")
    run_case(
        comm=comm,
        project=project,
        label=args.case,
        run=run,
        action=args.action,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
