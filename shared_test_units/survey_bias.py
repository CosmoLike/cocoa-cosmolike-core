"""Compare galaxy clustering projections on the survey accuracy point banks.

The ordinary accuracy study fixes quadratic galaxy bias to zero. This study
keeps its 25 focused and 25 broad joint cosmology and nuisance rows, then
samples the previously fixed quadratic biases independently from the flat
[-3, 3] study prior. The focused label therefore describes the original
coordinates, not a Fisher region in the enlarged parameter space.

Run ``python shared_test_units/survey_bias.py --project PROJECT --case LABEL
--check`` to inspect the input without a model. Omit ``--check`` and pass
``--mpi`` under mpi4py to evaluate the full masked survey vectors.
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
    configuration,
    controls,
    distance,
    evaluate,
)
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


def bias_names(
    info,  # resolved survey configuration
    points,  # original 50 named rows
):
    """Identify the active lens bins with a declared quadratic-bias input.

    Some likelihood parameter files retain zero-valued placeholders beyond
    the data set's lens bins. A lens bin enters this study only if its linear
    bias is sampled in the point bank or fixed at a nonzero value.

    Arguments:
      info   = resolved Cobaya input from survey_accuracy.configuration.
      points = original focused plus broad named parameter dictionaries.

    Returns:
      tuple of active quadratic-bias parameter names in lens-bin order.

    Raises:
      ValueError when an active lens bin lacks a fixed-zero b2 input.
    """
    parameters = info["params"]
    selected = []
    for quadratic in sorted(parameters):
        if "_B2_" not in quadratic:
            continue
        linear = quadratic.replace("_B2_", "_B1_", 1)
        if linear not in parameters:
            continue
        linear_spec = parameters[linear]
        sampled = linear in points[0]
        fixed = isinstance(linear_spec, dict) and linear_spec.get("value", 0) != 0
        if not sampled and not fixed:
            continue
        quadratic_spec = parameters[quadratic]
        if not isinstance(quadratic_spec, dict) or quadratic_spec.get("value") != 0:
            raise ValueError(f"{quadratic} must be fixed to zero before this study")
        selected.append(quadratic)
    if not selected:
        raise ValueError("No active quadratic lens biases were found")
    selected.sort(key=lambda name: int(name.rsplit("_", 1)[1]))
    return tuple(selected)


def prepare(
    project,  # survey project directory
    label,  # case key in accuracy_run.py
    run,  # run folder containing survey_accuracy points
):
    """Resolve settings and extend the same 50 survey rows with free b2.

    A digest of the original point file seeds the b2 generator. A changed
    point bank therefore changes the free-bias rows in a reproducible way;
    no published Fisher or an invented surrogate covariance is used.

    Arguments:
      project = path to one survey project.
      label   = case key in accuracy_run.py.
      run     = run folder containing tests/data_vector/survey_accuracy.

    Returns:
      (Case, resolved input, 50 points, modes, provenance) for evaluation.

    Raises:
      ValueError when points, bias inputs or projection controls disagree.
    """
    case = load_case(project=project, label=label)
    declarations = load_survey_settings(
        project=project,
        required=("bias_production", "bias_fourier_layout"),
    )
    if "gg" not in case.active:
        raise ValueError(f"{label} has no galaxy clustering block")
    source = run / "tests/data_vector/survey_accuracy" / label / "points.json"
    source_bytes = source.read_bytes()
    saved = json.loads(source_bytes)
    focused = saved["focused"]
    broad = saved["broad"]
    if POINT_COUNT != len(focused) or POINT_COUNT != len(broad):
        raise ValueError(f"{source} must contain 25 focused and 25 broad rows")
    points = focused + broad
    first_names = set(points[0])
    info = configuration(project=project, case=case)
    sampled_names = set(saved["names"])
    if not sampled_names.issubset(first_names):
        raise ValueError(f"{source} omits a sampled parameter from its rows")
    # A cluster Fisher proposal covers fewer coordinates than its full
    # jointly varying rows. Every extra coordinate still needs a declared
    # survey parameter; its saved values are kept exactly.
    for name in first_names - sampled_names:
        specification = info["params"].get(name)
        if not isinstance(specification, dict):
            raise ValueError(f"{source} has undeclared extra parameter {name}")
    for index, row in enumerate(points):
        if set(row) != first_names:
            raise ValueError(f"{source} row {index} has different parameters")

    quadratic_names = bias_names(info=info, points=points)
    for quadratic in quadratic_names:
        info["params"][quadratic].pop("value")
        info["params"][quadratic]["prior"] = {
            "min": BIAS_MIN,
            "max": BIAS_MAX,
        }
    # The first 25 rows retain their original Fisher-focused coordinates.
    # Each new b2 coordinate is an independent draw from its declared prior.
    source_hash = sha256(source_bytes).hexdigest()
    seed = int(source_hash[:16], 16)
    generator = np.random.default_rng(seed)
    extended = []
    for row in points:
        point = dict(row)
        for quadratic in quadratic_names:
            point[quadratic] = float(generator.uniform(BIAS_MIN, BIAS_MAX))
        extended.append(point)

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
    provenance = {
        "point_file": str(source),
        "point_sha256": source_hash,
        "seed": seed,
        "quadratic_names": quadratic_names,
        "quadratic_prior": [BIAS_MIN, BIAS_MAX],
        "focused_scope": "Original survey coordinates only; b2 draws use flat prior",
        "matched_gg_cap": cap,
        "matched_gs_cap": cap,
        "radial_base": radial,
        "radial_refined": radial * RADIAL_FACTOR,
    }
    return case, extended, modes, provenance


def run_case(
    comm,  # MPI communicator or None
    project,  # survey project directory
    label,  # case key in accuracy_run.py
    run,  # run folder holding input and output
    check,  # stop after no-model validation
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
      run     = directory holding survey_accuracy points and receiving
                results.
      check   = true to inspect configurations without constructing a model.

    Returns:
      None. Rank zero writes a JSON report and compressed prediction arrays.

    Raises:
      ValueError when masks, metrics, point banks or predictions disagree.
    """
    case, points, modes, provenance = prepare(
        project=project,
        label=label,
        run=run,
    )
    declarations = load_survey_settings(
        project=project,
        required=("bias_production", "bias_fourier_layout"),
    )
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    if check:
        if 0 == rank:
            inspected = {}
            for name, info in modes.items():
                inspected[name] = controls(info)
                inspected[name]["physical_camb"] = info["theory"]["camb"]["extra_args"]
            report = {
                "case": label,
                "modes": inspected,
                **provenance,
            }
            print(json.dumps(report, indent=2))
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
    folder = run / "tests/data_vector/survey_bias" / label
    folder.mkdir(parents=True, exist_ok=True)
    point_record = {
        "source_sha256": provenance["point_sha256"],
        "groups": ["focused"] * POINT_COUNT + ["broad"] * POINT_COUNT,
        "points": points,
    }
    (folder / "bias_points.json").write_text(json.dumps(point_record, indent=2) + "\n")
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
    parser.add_argument("--check", action="store_true")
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
        check=args.check,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
