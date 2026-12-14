"""Compare complete predictions at fixed joint points for one survey at a time."""

import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from functools import lru_cache
import importlib
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from . import baseline_yamls, survey_points
from .common import make_model
from .projection_suites import _check_native_threads, _masked_vector_fn


LIMIT = 0.2
COUNT = 25
OPTICAL = ("ss", "gs", "gg")
BLOCKS = {
    "cosmic_shear": ("ss",),
    "combo_2x2pt": ("gs", "gg"),
    "combo_3x2pt": OPTICAL,
    "combo_6x2pt": (*OPTICAL, "gk", "ks", "kk"),
    "combo_4x2pt_N": ("gg", "cg", "N", "cc", "cs"),
    "combo_6x2pt_N": (*OPTICAL, "cg", "N", "cc", "cs"),
    "combo_6x2ptN": ("gg", "cg", "N", "cc", "cs"),
}
CAMB_KEYS = ("AccuracyBoost", "k_per_logint", "kmax")
GRID_KEYS = (
    "pk_z_refinement", "pk_k_refinement", "lensing_efficiency_refinement",
    "fastpt_refinement",
)


@dataclass(frozen=True)
class Case:
    """One Evaluate configuration and the saved covariance used to propose points."""

    example: int
    probe: str
    reference: str
    recenter: bool = False
    sampler: int | None = None
    lcdm: str | None = None
    tatt: bool = False

    @property
    def active(self):
        return BLOCKS[self.probe]


def digest(value):
    text = json.dumps(value, sort_keys=True, allow_nan=False)
    return sha256(text.encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def configuration(
    project,  # project folder
    case,  # Evaluate source and requested likelihood
):
    """Resolve the target class before choosing its sampled coordinates."""
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file

    folder = Path(baseline_yamls.yaml_folder(tests_dir=project / "tests"))
    source = folder / f"EXAMPLE_EVALUATE{case.example}.yaml"
    info = yaml_load_file(str(source))
    name = f"{project.name}.{case.probe}"
    original, = info["likelihood"]
    block = info["likelihood"][original]
    if original != name:
        # An optical subset inherits the common inputs. Its data file,
        # fixed parameters and block layout belong to the target class.
        from .baseline_yamls import _class_options

        block = _class_options(project_dir=project, likelihood_name=name)
        for key in ("path", "kmax_boltzmann", "IA_model"):
            block[key] = info["likelihood"][original][key]
        info["likelihood"] = {name: block}
    if case.sampler is not None:
        path = folder / "mcmc" / f"EXAMPLE_MCMC{case.sampler}.yaml"
        sampler = yaml_load_file(str(path))
        if set(sampler["likelihood"]) != {name}:
            raise ValueError(f"{path} does not sample {name}")
        sampler["sampler"] = info["sampler"]
        info = sampler
        block = info["likelihood"][name]
    info.pop("output", None)
    info["timing"] = True
    info["debug"] = False
    info["stop_at_error"] = True
    block["print_datavector"] = False
    if block["use_emulator"] != 0 or block["non_linear_emul"] != 2:
        raise ValueError(f"{name} requires the ordinary CAMB route")
    extra = info["theory"]["camb"]["extra_args"]
    physics = (extra["halofit_version"], extra["nnu"], extra["standard_neutrino_neff"])
    if physics != ("mead2020", 3.046, 3.046):
        raise ValueError(f"{source} has inconsistent nonlinear or neutrino settings")
    resolved = update_info(info)
    if case.tatt:
        # These are the TATT variants of each project's frozen optical checks.
        import runpy

        origin = runpy.run_path(str(project / "tests/cocoa_test_utils.py"))
        resolved["likelihood"][name]["IA_model"] = 1
        for key, value in origin["TATT_POINT"].items():
            parameter = resolved["params"][key]
            if isinstance(parameter, dict) and "prior" in parameter:
                continue
            resolved["params"][key] = {"value": float(value)}
    if case.probe == "combo_2x2pt":
        # The joint example's numerical overrides also apply to this mask.
        parent = replace(case, probe="combo_3x2pt")
        if project.name in ("roman_fourier", "roman_kl"):
            parent = replace(parent, sampler=2)
        if project.name == "des_y6":
            parent = replace(parent, example=1 if case.example == 4 else 3)
        joint = configuration(project=project, case=parent)
        shared = controls(joint)
        for key, value in shared["native"].items():
            if key in resolved["likelihood"][name]:
                resolved["likelihood"][name][key] = value
        resolved["theory"]["camb"]["extra_args"].update(shared["camb"])
    return resolved


def controls(info):
    name, = info["likelihood"]
    block = info["likelihood"][name]
    native = {}
    for key in block:
        if key.startswith(("integration_accuracy", "adopt_limber_", "nonlimber_",
                           "cluster_adopt_limber_")) or key in (
            "accuracyboost", "internal_accuracyboost", "lmax", "lmax_nonlimber",
            "kmax_boltzmann", *GRID_KEYS,
        ):
            native[key] = block[key]
    camb = info["theory"]["camb"]["extra_args"]
    return {"native": native, "camb": {key: camb[key] for key in CAMB_KEYS}}


def settings(
    info,  # resolved input
    case,  # active probe blocks
    lcdm=None,  # selected controls for the matching fixed-dark-energy model
    local=None,  # control minima of the one-at-a-time focused checks
):
    """Construct cumulative trials, then two independent accuracy targets."""
    current = controls(info)
    if lcdm is not None:
        current = deepcopy(lcdm)
    native = current["native"]
    camb = current["camb"]
    local_keys = []
    for block in case.active:
        key = "integration_accuracy_" + block.lower()
        if key not in native:
            raise ValueError(f"Missing {key} for {case.probe}")
        local_keys.append(key)
    trials = {"ordinary": deepcopy(current)}
    for key, value in (local or {}).items():
        if key in native and native[key] < value:
            native[key] = type(native[key])(value)
    if native != trials["ordinary"]["native"]:
        trials["local_grids"] = deepcopy(current)
    if "gg" in case.active:
        native["nonlimber_tolerance_gg"] = 0.0
        native["nonlimber_tolerance_gs"] = 0.0
        if current != list(trials.values())[-1]:
            trials["no_early_exit"] = deepcopy(current)
        native["lmax_nonlimber"] = max(400, native["lmax_nonlimber"])
        if current != list(trials.values())[-1]:
            trials["higher_multipoles"] = deepcopy(current)
        for block in case.active:
            if block not in ("gg", "gs", "cg", "cc"):
                continue
            key = f"adopt_limber_{block}"
            if block in ("cg", "cc"):
                key = "cluster_" + key
            if native.get(key) == 1:
                native[key] = 0
                trials[f"nonlimber_{block}"] = deepcopy(current)
    if native["kmax_boltzmann"] < 10:
        native["kmax_boltzmann"] = 10.0
        trials["kmax10"] = deepcopy(current)
    for key in local_keys:
        native[key] = max(native[key], 2.0)
    if "gg" in case.active:
        native["nonlimber_accuracyboost"] = max(2, native["nonlimber_accuracyboost"])
        if native["nonlimber_lowrank_gg"]:
            native["nonlimber_accuracyboost"] = max(8, native["nonlimber_accuracyboost"])
    if current != list(trials.values())[-1]:
        trials["denser_integrals"] = deepcopy(current)
    for key in GRID_KEYS:
        native[key] = max(native[key], 2)
    if current != list(trials.values())[-1]:
        trials["denser_grids"] = deepcopy(current)
    camb.update(AccuracyBoost=2, k_per_logint=50, kmax=50)
    trials["denser_camb"] = deepcopy(current)
    native.update(accuracyboost=max(3, native["accuracyboost"]),
                  internal_accuracyboost=max(2, native["internal_accuracyboost"]),
                  integration_accuracy=max(10, native["integration_accuracy"]),
                  kmax_boltzmann=40.0)
    if "lmax" in native:
        native["lmax"] = max(native["lmax"], 200000)
    if "gg" in case.active:
        native["lmax_nonlimber"] = max(native["lmax_nonlimber"], 800)
        native["nonlimber_accuracyboost"] = max(4, native["nonlimber_accuracyboost"])
        if native["nonlimber_lowrank_gg"]:
            native["nonlimber_lowrank_rank"] = max(8, native["nonlimber_lowrank_rank"])
    for key in GRID_KEYS:
        native[key] = max(native[key], 4)
    for key in local_keys:
        floor = 3 if "N" in case.active else 2
        native[key] = max(native[key], floor)
    trials["reference"] = deepcopy(current)
    native["kmax_boltzmann"] = 60.0
    if "gg" in case.active:
        native["lmax_nonlimber"] *= 2
        native["nonlimber_accuracyboost"] *= 2
        if native["nonlimber_lowrank_gg"]:
            native["nonlimber_lowrank_rank"] = 16
    for key in GRID_KEYS:
        native[key] = max(native[key], 8)
    for key in local_keys:
        native[key] = max(4.0, native[key])
    camb.update(AccuracyBoost=3, k_per_logint=70, kmax=70)
    trials["finer"] = current
    return trials


def sample(
    project,  # project folder
    case,  # fixed probe combination
    info,  # resolved inputs, including Evaluate override
):
    source = project / "tests/fisher_reference" / case.reference
    run = os.environ.get("COCOA_TEST_RUN")
    if run and not case.lcdm:
        probe = case.probe.replace("combo_", "").replace("cosmic_shear", "shear")
        if probe == "2x2pt":
            probe = "3x2pt"
        if probe == "6x2ptN":
            probe = "4x2pt_N"
        if case.tatt:
            probe += "_tatt"
        if project.name == "des_y6" and probe != "4x2pt_N":
            name, = info["likelihood"]
            probe += "_tatt" if info["likelihood"][name]["IA_model"] else "_nla"
        reference = Path(run).resolve() / "survey_fisher" / probe / "reference"
        if reference.is_dir():
            summary = json.loads((reference / "reference.json").read_text())
            # A fixed-dark-energy result cannot supply varying w coordinates.
            if ("prior" not in info["params"]["w"] or "w" in summary["names"]):
                source = reference
    args = dict(
        info=info,
        reference_dir=source,
        recenter=case.recenter,
        bounded=project.name == "desy1xplanck",
    )
    focused, broad = survey_points.draw_points(**args, count=COUNT)
    origin = survey_points.point_source(**args)
    root = project
    if run and source.is_relative_to(Path(run).resolve()):
        root = Path(run).resolve()
    origin["reference_dir"] = str(source.relative_to(root))
    for field in ("fisher_matrix_path", "proposal_matrix_path"):
        if field in origin:
            origin[field] = str(Path(origin[field]).relative_to(root))
    names, center, covariance = survey_points.fisher_region(**args)
    return {
        "source": origin,
        "names": list(names),
        "center": center.tolist(),
        "covariance": covariance.tolist(),
        "focused": focused,
        "broad": broad,
    }


def validate(
    project,  # project root
    cases,  # available checks
    out=None,  # when given, store points in this run
):
    checked = 0
    for label, case in cases.items():
        info = configuration(project=project, case=case)
        draws = sample(project=project, case=case, info=info)
        ladder = settings(info=info, case=case)
        for entry in ladder.values():
            for key in GRID_KEYS:
                if entry["native"][key] < 1:
                    raise ValueError(f"{label} needs a positive {key}")
        if out is not None:
            save(out / label / "points.json", draws)
        print(f"  {label}   25 focused and 25 broad points   "
              f"blocks {', '.join(case.active)}")
        if draws["source"]["proposal_only"]:
            path = draws["source"]["reference_dir"]
            print(f"    Proposal uses {path} with this example's priors.")
        checked += 1
    print(f"  Survey inputs    {checked} checked, {checked} passed, 0 failed")


def distance(
    left,  # masked prediction
    right,  # matched target on the same rows
    precision,  # full masked inverse covariance
):
    residual = left - right
    value = float(residual @ precision @ residual)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"Invalid prediction distance {value}")
    return value


def survey(
    ci,  # active project extension
    case,  # optical, Fourier or cluster container
):
    if "N" in case.active:
        return (ci.compute_data_vector_cluster_masked, ci.get_mask_cluster,
                ci.get_inv_cov_masked_cluster, ci.get_dv_masked_cluster)
    read = _masked_vector_fn(u=None, ci=ci)
    return read, ci.get_mask, ci.get_inv_cov_masked, ci.get_dv_masked


def ordered(
    groups,  # lists of (original index, result) returned by the MPI ranks
    count,  # number of input rows
):
    rows = [None] * count
    for group in groups:
        for index, result in group:
            if not 0 <= index < count or rows[index] is not None:
                raise ValueError(f"Unexpected or duplicate row {index}")
            rows[index] = result
    if None in rows:
        raise ValueError(f"Missing MPI row {rows.index(None)}")
    return rows


def model_input(
    info,  # resolved scientific configuration
    setting,  # only numerical settings change
):
    trial = deepcopy(info)
    trial.pop("sampler", None)
    name, = trial["likelihood"]
    trial["likelihood"][name].update(setting["native"])
    trial["theory"]["camb"]["extra_args"].update(setting["camb"])
    return trial


@lru_cache(maxsize=None)
def _code_digest(project):
    """Hash the loaded libraries and Python prediction sources once per process."""
    import camb

    extension = importlib.import_module(f"cosmolike_{project.name}_interface")
    paths = [Path(extension.__file__), Path(__file__)]
    paths.extend(sorted((project / "likelihood").glob("*.py")))
    source = Path(camb.__file__).parent
    for pattern in ("*.py", "*.so", "*.dylib"):
        paths.extend(sorted(source.glob(pattern)))
    fingerprint = sha256()
    for path in paths:
        fingerprint.update(path.name.encode())
        fingerprint.update(path.read_bytes())
    return fingerprint.hexdigest()


def physical_inputs(
    project,  # project and compiled library
    info,  # resolved likelihood including fixed cosmology and nuisance settings
):
    """Bind cached predictions to the physical model, alongside the trial controls."""
    physical = deepcopy(info)
    name, = physical["likelihood"]
    block = physical["likelihood"][name]
    for key in controls(info)["native"]:
        block.pop(key)
    for key in CAMB_KEYS:
        physical["theory"]["camb"]["extra_args"].pop(key)
    return digest([physical, _code_digest(project)])


def evaluate(
    project,  # survey folder
    case,  # probe combination
    info,  # resolved input
    setting,  # single configuration
    points,  # rows on this rank
    warmup,  # fixed first model call before timing
    mode,  # timing, scores, preflight, block or projections
):
    """Keep the provider and the matching native vector in the same process."""
    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    threads = int(os.environ["OMP_NUM_THREADS"])
    read, read_mask, read_precision, read_data = survey(ci=ci, case=case)
    trial = model_input(info=info, setting=setting)
    name, = trial["likelihood"]
    rows = []
    with make_model(info=trial) as model:
        like = model.likelihood[name]
        theory = []
        for key, component in model.theory.items():
            if key == "camb" or key.startswith("camb."):
                theory.append(component)
        if not theory:
            raise ValueError(f"{name} has no CAMB timer")
        for key, value in setting["native"].items():
            if getattr(like, key) != value:
                raise ValueError(f"Native setting {key} differs from {value}")
        preflight = mode == "preflight"
        if preflight:
            if threads < 2:
                raise ValueError("The thread comparison needs two or more OpenMP threads")
            like.set_cache_size(0)
        ci.set_omp_threads(n=threads)
        warm = model.logposterior(warmup, cached=preflight)
        if not np.isfinite(warm.logpost):
            raise ValueError(f"{name} has a nonfinite warm-up posterior")
        _check_native_threads(ci=ci, expected=threads)
        _, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
        params = transfer.Params
        camb = setting["camb"]
        if (params.Accuracy.AccuracyBoost != camb["AccuracyBoost"]
                or params.Transfer.k_per_logint != camb["k_per_logint"]
                or params.Transfer.kmax < camb["kmax"]
                or abs(params.N_eff - 3.046) > 1.e-12
                or params.NonLinearModel.halofit_version != "mead2020"):
            raise ValueError(f"CAMB readback differs for {name}")
        mask = np.asarray(read_mask()).reshape(-1).copy()
        precision = np.array(read_precision(), dtype=np.float64)
        data = np.array(read_data(), dtype=np.float64)
        if (not np.isin(mask, [0, 1]).all() or not mask.any()
                or precision.shape != (mask.size, mask.size)
                or data.shape != mask.shape or not np.isfinite(precision).all()):
            raise ValueError(f"{name} has inconsistent data, mask or covariance")
        identity_hash = sha256(physical_inputs(project=project, info=info).encode())
        for array in (mask, precision, data):
            identity_hash.update(array.tobytes())
        for attribute in ("lens_file", "source_file", "nz_cluster_file"):
            path = getattr(like, attribute, None)
            if path:
                identity_hash.update(Path(path).read_bytes())
        identity = identity_hash.hexdigest()
        for index, point in enumerate(points):
            ci.set_omp_threads(n=threads)
            team = threads
            if preflight:
                if index == len(points) - 1:
                    team = 1
                like._cosmolike_omp_threads = team
            try:
                before = like.timer.time_sum
                camb_before = sum(part.timer.time_sum for part in theory)
                result = model.logposterior(point, cached=preflight)
                times = [like.timer.time_sum - before,
                         sum(part.timer.time_sum for part in theory) - camb_before]
                _check_native_threads(ci=ci, expected=team)
                if getattr(like, "use_baryon_pca", False):
                    if project.name != "desy1xplanck":
                        raise ValueError(f"{name} needs its baryon parameter prefix")
                    coefficients = []
                    for pc in range(like.npcs):
                        coefficients.append(point.get(f"DES_BARYON_Q{pc + 1}", 0.0))

                    def read():
                        return ci.compute_data_vector_masked_with_baryon_pcs(Q=coefficients)

                vector = np.array(read(), dtype=np.float64)
                if (vector.shape != mask.shape or not np.isfinite(vector).all()
                        or not np.isfinite(result.logpost)):
                    raise ValueError(f"{name} produced an invalid prediction at {point}")
                np.testing.assert_array_equal(mask, np.asarray(read_mask()).reshape(-1))
                np.testing.assert_array_equal(precision, read_precision())
                np.testing.assert_allclose(
                    distance(left=vector, right=data, precision=precision),
                    -2.0 * result.loglikes[0],
                    rtol=1.e-8,
                    atol=1.e-8,
                )
                row = {"vector": vector, "time": times}
                if mode == "blocks":
                    from .survey_blocks import SURVEY_CASES, check_blocks

                    probe = case.probe
                    if project.name == "des_y6" and "N" in case.active:
                        probe = "observed_4x2ptN"
                    if (project.name, probe) in SURVEY_CASES:
                        row["response"] = check_blocks(
                            like=like,
                            ci=ci,
                            read_vector=read,
                            project=project.name,
                            probe=probe,
                        )
                    row["retained"] = int(mask.sum())
                    row["length"] = int(mask.size)
                if mode == "projections":
                    from .survey_projections import variants
                    from .survey_refinement import grid_scores

                    vectors = variants(like=like, ci=ci, read_vector=read, active=case.active)
                    row["grid_scores"] = grid_scores(vectors=vectors, precision=precision)
                    row["distances"] = projection_distances(
                        vectors=vectors,
                        precision=precision,
                    )
                rows.append(row)
            finally:
                ci.set_omp_threads(n=threads)
        if preflight:
            for index in (1, 3):
                np.testing.assert_array_equal(rows[0]["vector"], rows[index]["vector"])
            if np.array_equal(rows[0]["vector"], rows[2]["vector"]):
                raise ValueError("Changing the cosmology left the prediction unchanged")
            np.testing.assert_allclose(rows[0]["vector"], rows[4]["vector"],
                                       rtol=1.e-10, atol=1.e-12)
    return rows, identity, precision


def projection_distances(
    vectors,  # pairs of matched engines and independent grid refinements
    precision,  # inverse covariance of this exact probe
):
    results = {}
    for name, vector in vectors.items():
        if name == "ordinary" or name.startswith("grid:"):
            continue
        prefix = name.split(";", 1)[0]
        target = "ordinary"
        if prefix.endswith((":FKEM", ":non-Limber")):
            continue
        if prefix.endswith(":SVD"):
            target = name.replace(":SVD", ":FKEM", 1)
        if prefix.endswith(":Limber"):
            target = name.replace(":Limber", ":non-Limber", 1)
        results[name] = distance(left=vector, right=vectors[target], precision=precision)
    return results


def select(
    scores,  # candidates in increasing accuracy order, focused rows first
    times,  # paired native and CAMB costs in original point order
):
    """Apply the focused requirement before considering broad-prior performance."""
    passing = []
    for name, values in scores.items():
        if len(values) != 2 * COUNT or not np.all(np.isfinite(values)):
            raise ValueError(f"Missing or invalid scores for {name}")
        if max(values[:COUNT]) < LIMIT:
            passing.append(name)
    if not passing:
        raise ValueError("No setting passes all 25 focused points")
    base = passing[0]
    selected = base
    base_time = np.mean(times[base], axis=0)
    for name in passing[1:]:
        gain = []
        for group in (slice(None, COUNT), slice(COUNT, None)):
            gain.append(np.median(scores[base][group]) - np.median(scores[name][group]))
        extra = np.mean(times[name], axis=0) - base_time
        if max(gain) >= 0.1 and np.all((extra < 0.1 * base_time) | (extra < 0.01)):
            selected = name
    eligible = list(passing)
    eligible = eligible[eligible.index(selected):]
    post = min(eligible, key=lambda name: np.median(scores[name][COUNT:]))
    for name in eligible:
        if max(scores[name][COUNT:]) < LIMIT:
            post = name
            break
    return base, selected, post


def plan_rows(
    counts,  # fixed count for each calculation
    size,  # participating ranks
    weights,  # fixed relative cost per row
):
    """Assign expensive settings first. Each rank gets whole model evaluations."""
    plan = [[] for _ in counts]
    load = [0] * size
    for job in sorted(range(len(counts)), key=lambda i: -weights[i]):
        for _ in range(counts[job]):
            owner = min(range(size), key=load.__getitem__)
            load[owner] += weights[job]
            plan[job].append(owner)
    return plan


def distribute(
    comm,  # optional MPI communicator
    project,  # survey root
    case,  # probe and data layout
    info,  # resolved input
    trials,  # all configurations for these same points
    points,  # original row order
    mode,  # measurement type
    offset=0,  # rotate the first paired position across probes
):
    """Return ordered vectors on rank zero, keeping timing pairs on one rank."""
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    n = len(points)
    weights = {"finer": 14, "reference": 7, "denser_camb": 3}
    owners = plan_rows(
        counts=[n] * len(trials),
        size=size,
        weights=[weights.get(key, 1) for key in trials],
    )
    local = []
    start = perf_counter()
    identity = None
    precision = None
    count = 0
    for job, (name, setting) in enumerate(trials.items()):
        parts = owners[job]
        if mode == "timing":
            parts = [(offset + i) % size for i in range(n)]
        indices = [i for i, owner in enumerate(parts) if rank == owner]
        if not indices:
            continue
        rows, check, precision = evaluate(
            project=project,
            case=case,
            info=info,
            setting=setting,
            points=[points[i] for i in indices],
            warmup=points[-1],
            mode=mode,
        )
        if identity is not None and identity != check:
            raise ValueError("The covariance, mask or data changed across settings")
        identity = check
        for i, row in zip(indices, rows, strict=True):
            local.append((job * n + i, row))
        count += len(indices)
    work = perf_counter() - start
    group = (local, identity, count, work)
    groups = [group] if comm is None else comm.gather(group, root=0)
    if rank:
        return None, None, None
    identities = {g[1] for g in groups if g[1] is not None}
    if len(identities) != 1:
        raise ValueError("MPI ranks used different covariance, mask or data")
    for index, (_, _, num, secs) in enumerate(groups):
        print(f"MPI work for {mode} rank {index}: {num} rows in {secs:.3f} s")
    merged = ordered(groups=[g[0] for g in groups], count=len(trials) * n)
    output = {}
    for job, name in enumerate(trials):
        output[name] = merged[job * n:(job + 1) * n]
    return output, identities.pop(), precision


def grid_choice(
    out,  # numerical output folder
    label,  # probe combination
):
    name = label.replace("2x2pt", "3x2pt")
    path = out / name / "grid_selection.json"
    record = json.loads(path.read_text())
    if record["unresolved"]:
        raise ValueError(f"Unresolved integration controls in {path}")
    return record["selected"]


def baseline_for_case(
    case,  # assigned probe
    out,  # current run
):
    if not case.lcdm:
        return None
    result = json.loads((out / case.lcdm / "results.json").read_text())
    return result["settings"][result["selected"]]


def check_preflight(
    comm,  # optional MPI communicator
    project,  # project root
    cases,  # configurations
    out,  # record root
):
    """Run the repeat/change/revisit test with a full CAMB team."""
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    jobs = []
    weights = []
    for label, case in cases.items():
        info = configuration(project=project, case=case)
        ordinary = baseline_for_case(case=case, out=out)
        ladder = settings(info=info, case=case, lcdm=ordinary,
                          local=grid_choice(out=out, label=label))
        draws = json.loads((out / label / "points.json").read_text())
        for name, setting in ladder.items():
            jobs.append((label, case, info, name, setting, draws["focused"][:2]))
            weights.append({"finer": 14, "reference": 7, "denser_camb": 3}.get(name, 1))
    plan = plan_rows(counts=[1] * len(jobs), size=size, weights=weights)
    local = []
    for index, job in enumerate(jobs):
        if plan[index][0] != rank:
            continue
        label, case, info, name, setting, (first, other) = job
        start = perf_counter()
        rows, identity, _ = evaluate(
            project=project,
            case=case,
            info=info,
            setting=setting,
            points=[first, first, other, first, first],
            warmup=first,
            mode="preflight",
        )
        print(f"MPI work for {label} {name} rank {rank}: {perf_counter() - start:.3f} s")
        local.append((index, {
            "label": label, "setting": name, "survey": identity,
            "inputs": digest([setting, first, other]),
            "threads": int(os.environ["OMP_NUM_THREADS"]),
        }))
    groups = [local] if comm is None else comm.gather(local, root=0)
    if not rank:
        checks = ordered(groups=groups, count=len(jobs))
        for label in cases:
            results = [item for item in checks if item["label"] == label]
            save(out / label / "thread_checks.json", results)
        print(f"  Cache and thread consistency    {len(jobs)} checked, "
              f"{len(jobs)} passed, 0 failed")


def report_projection(
    rows,  # individual measurements at 25 focused and 25 broad points
    folder,  # this probe's output
    identity,  # digest of the actual retained survey
):
    from .survey_refinement import choose_grids

    grid = choose_grids(rows=[row["grid_scores"] for row in rows])
    save(folder / "grid_selection.json", grid)
    for key, problem in grid["unresolved"].items():
        print(f"  FAIL  {key}   {problem['reason']} at rows {problem['points']}")
    if grid["unresolved"]:
        raise ValueError(f"{folder.name} cannot certify the listed projection settings")
    values = {}
    for key in rows[0]["distances"]:
        values[key] = [item["distances"][key] for item in rows]
    save(folder / "projection_checks.json", {"survey": identity, "scores": values})
    print("      Largest Δχ² vs ordinary settings          Focused    Broad")
    for key, series in values.items():
        label = key.split(";", 1)[0]
        if label.endswith(":Limber"):
            label += " vs non-Limber"
        elif label.endswith(":SVD"):
            label += " vs FKEM"
        print(f"      {label:<40} {max(series[:COUNT]):8.2g} {max(series[COUNT:]):8.2g}")


def run_case(
    comm,  # MPI communicator or None
    project,  # project folder
    case,  # this data vector
    label,  # stable name in the run folder
    out,  # numerical records from this run
    mode,  # stage within this run
    recompute,  # ignore the current run's stored reference predictions
):
    rank = 0 if comm is None else comm.Get_rank()
    info = configuration(project=project, case=case)
    folder = out / label
    draws = json.loads((folder / "points.json").read_text())
    points = draws["focused"] + draws["broad"]
    lcdm = baseline_for_case(case=case, out=out)
    local = None if mode == "projections" else grid_choice(out=out, label=label)
    ladder = settings(info=info, case=case, lcdm=lcdm, local=local)
    ordinary = {"ordinary": ladder["ordinary"]}
    if mode == "projections":
        rows, identity, _ = distribute(
            comm=comm,
            project=project,
            case=case,
            info=info,
            trials=ordinary,
            points=points,
            mode=mode,
        )
        if rank:
            return
        report_projection(rows=rows["ordinary"], folder=folder, identity=identity)
        return
    candidates = {k: v for k, v in ladder.items() if k not in ("reference", "finer")}
    fingerprint = digest([label, ladder, points, int(os.environ["OMP_NUM_THREADS"])])
    timings = out.parents[2] / "paired_times" / f"{label}.json"
    measurement = json.loads(timings.read_text())
    verify_thread_checks(
        path=folder / "thread_checks.json",
        trials=ladder,
        points=points,
        identity=measurement["survey"],
    )
    if measurement["inputs"] != fingerprint:
        raise ValueError(f"Repeat the paired timing for {label}. The inputs changed.")
    active = dict(ladder)
    path = folder / "reference.npz"
    references = {}
    if not recompute and path.is_file():
        with np.load(path, allow_pickle=False) as saved:
            if (str(saved["inputs"]) == fingerprint
                    and str(saved["survey"]) == measurement["survey"]):
                for key in ("reference", "finer"):
                    references[key] = saved[key].copy()
                    del active[key]
    rows, identity, precision = distribute(
        comm=comm,
        project=project,
        case=case,
        info=info,
        trials=active,
        points=points,
        mode="scores",
    )
    if rank:
        return
    if identity != measurement["survey"]:
        raise ValueError("Survey changed since the timing step")
    if not references:
        for key in ("reference", "finer"):
            references[key] = np.stack([row["vector"] for row in rows[key]])
        np.savez_compressed(path, inputs=fingerprint, survey=identity, **references)
    target = references["finer"]
    if target.shape != (len(points), len(precision)):
        raise ValueError("The reference dimensions disagree with the current survey")
    scores = {}
    for name in (*candidates, "reference"):
        vectors = references.get(name)
        if vectors is None:
            vectors = [row["vector"] for row in rows[name]]
        scores[name] = []
        for vector, expected in zip(vectors, target, strict=True):
            scores[name].append(distance(left=vector, right=expected, precision=precision))
    stability = scores.pop("reference")
    save(folder / "distances.json", {"scores": scores, "reference_to_finer": stability})
    if max(stability) >= LIMIT:
        raise ValueError(f"{label} reference changes by Δχ² = {max(stability):.3g} "
                         "on refinement. No setting can be certified.")
    eligible = dict(scores)
    if "local_grids" in ladder and not case.lcdm:
        del eligible["ordinary"]
    base, selected, post = select(scores=eligible, times=measurement["times"])
    if case.probe == "combo_2x2pt":
        # This is a masked diagnostic of the 3x2pt choice. An independent
        # timing fluctuation must never choose controls for this subset.
        parent = label.replace("2x2pt", "3x2pt")
        shared = json.loads((out / parent / "results.json").read_text())
        selected = shared["selected"]
        post = shared["postprocessing"]
        if post == "reference":
            scores[post] = stability
        for stage in (selected, post):
            shared_trial = shared["settings"][stage]
            for key, value in ladder[stage]["native"].items():
                if key == "integration_accuracy_ss":
                    continue
                if shared_trial["native"].get(key) != value:
                    raise ValueError(f"{label} differs from {parent} in {key}")
        if max(scores[selected][:COUNT]) >= LIMIT:
            raise ValueError(f"{label} fails with the shared {parent} setting {selected}")
    result = {
        "label": label, "survey": identity, "settings": ladder, "base": base,
        "selected": selected, "postprocessing": post, "scores": scores,
        "reference_to_finer": stability, "inputs": fingerprint,
    }
    save(folder / "results.json", result)
    print("      Largest Δχ² against the finer prediction")
    print("      Setting                  Focused    Broad")
    for name, values in scores.items():
        print(f"      {name:<23} {max(values[:COUNT]):8.3g} {max(values[COUNT:]):8.3g}")
    print(f"      Selected {selected} for MCMC and {post} for postprocessing.")
    for index, value in enumerate(scores[post][COUNT:], 1):
        if value >= LIMIT:
            print(f"      Warning   Broad point {index} has Δχ² = {value:.3g} after reweighting.")


def apply_results(
    project,  # project root
    cases,  # selected subset
    out,  # records
):
    """Write only the matching Evaluate and sampler copies in the active run."""
    from .survey_settings import apply_settings
    from cobaya.yaml import yaml_load_file

    run = out.parents[2]
    folder = run / "yamls"
    for label, case in cases.items():
        record = json.loads((out / label / "results.json").read_text())
        selected = record["settings"][record["selected"]]
        files = [f"EXAMPLE_EVALUATE{case.example}.yaml"]
        if case.sampler is not None:
            files.append(f"mcmc/EXAMPLE_MCMC{case.sampler}.yaml")
        if case.tatt:
            continue
        for relative in files:
            path = folder / relative
            data = yaml_load_file(str(path))
            key = f"{project.name}.{case.probe}"
            if key not in data["likelihood"]:
                continue
            for block, values in (
                (("likelihood", key), selected["native"]),
                (("theory", "camb", "extra_args"), selected["camb"]),
            ):
                apply_settings(
                    path=str(path),
                    block=block,
                    values=values,
                    selection=f"{label} focused accuracy",
                    change_log=str(run / "working_changes.tsv"),
                    write=True,
                )


def publish(
    project,  # project root
    run,  # a finished run
):
    """Publish the generated records separately from the ephemeral timings."""
    import shutil

    if not (run / "summary.txt").is_file() or not (run / "yamls").is_dir():
        raise ValueError(f"{run} is missing its summary or working inputs")
    tests = project / "tests"
    outputs = [(run / "tests", tests), (run / "yamls", tests / "baseline_yamls")]
    if (run / "survey_fisher").is_dir():
        outputs.append((run / "survey_fisher", tests / "fisher_reference/survey_fisher"))
    for pattern, folder in (("e5_*", "data_vector/figures"), ("fom_*", "fisher_reference")):
        for path in sorted(run.glob(pattern)):
            if path.is_dir():
                outputs.append((path, tests / folder / path.name))
    for source, target in outputs:
        for path in sorted(source.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            if path.name in ("timing.json", ".DS_Store", "reference.npz",
                             "table1_paired.md", "table1_paired.json") or path.suffix in (".py", ".pyc"):
                continue
            destination = target / path.relative_to(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)


def main(
    project,  # owning survey
    cases,  # case labels in report order
):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=(
        "baseline", "check", "draw", "blocks", "preflight", "projections",
        "timing", "scores", "apply", "cost", "native-post", "table", "plot", "publish",
    ))
    parser.add_argument("--probe", choices=tuple(cases))
    parser.add_argument("--group", choices=("ordinary", "w0wa"))
    parser.add_argument("--mpi", action="store_true")
    parser.add_argument("--recompute-references", action="store_true")
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.step == "publish":
        if not args.run:
            parser.error("publish needs --run")
        publish(project=project, run=args.run.resolve())
        return 0
    if args.step == "baseline":
        tests = project / "tests"
        files = sorted(tests.glob("baseline_yamls/**/*.yaml"))
        paths = [str(p.relative_to(tests / "baseline_yamls")) for p in files]
        expected = {f"EXAMPLE_EVALUATE{case.example}.yaml" for case in cases.values()}
        for case in cases.values():
            if case.sampler is not None:
                expected.add(f"mcmc/EXAMPLE_MCMC{case.sampler}.yaml")
        paths = sorted(set(paths) | expected)
        inputs = SimpleNamespace(TESTS_DIR=str(tests), BASELINE_YAMLS=paths)
        problems = baseline_yamls.check_baseline_yamls(u=inputs)
        print(f"Baseline YAMLs    {len(paths)} checked, {len(paths) - len(problems)} "
              f"passed, {len(problems)} failed")
        for problem in problems:
            print(f"FAIL  {problem}")
        return int(bool(problems))
    if args.probe:
        cases = {args.probe: cases[args.probe]}
    if args.group:
        paired = args.group == "w0wa"
        cases = {k: c for k, c in cases.items() if bool(c.lcdm) == paired}
    if not cases:
        parser.error("No matching cases")
    if args.step == "check":
        validate(project=project, cases=cases)
        return 0
    comm = None
    rank = 0
    if args.mpi:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
    elif int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1:
        parser.error("Use --mpi to distribute evaluations")
    run = Path(os.environ["COCOA_TEST_RUN"]).resolve()
    out = run / "tests/data_vector/survey_accuracy"
    if args.step == "native-post":
        from .survey_refinement import confirm_post, run_native_post

        run_native_post(comm=comm, project=project, cases=cases, out=out)
        confirm_post(comm=comm, project=project, cases=cases, out=out)
    elif args.step == "table":
        from .survey_table import run_table

        run_table(comm=comm, project=project, cases=cases, out=out)
    elif args.step == "draw":
        validate(project=project, cases=cases, out=out)
    elif args.step == "preflight":
        check_preflight(comm=comm, project=project, cases=cases, out=out)
    elif args.step in ("blocks", "timing"):
        measure_group(
            comm=comm,
            project=project,
            cases=cases,
            out=out,
            mode=args.step,
        )
    elif args.step == "cost":
        from .survey_cost import run_cost

        run_cost(comm=comm, project=project, cases=cases, out=out)
    elif args.step == "apply":
        if rank == 0:
            apply_results(project=project, cases=cases, out=out)
    elif args.step == "plot":
        from .survey_plots import plot_accuracy

        for label in cases:
            plot_accuracy(folder=out / label)
    else:
        for label, case in cases.items():
            run_case(
                comm=comm,
                project=project,
                case=case,
                label=label,
                out=out,
                mode=args.step,
                recompute=args.recompute_references,
            )
    return 0


def verify_thread_checks(
    path,  # recorded per-candidate preflight checks
    trials,  # ordered comparison
    points,  # trial points
    identity,  # mask, data and precision digest
):
    checks = json.loads(path.read_text())
    if len(checks) != len(trials):
        raise ValueError(f"{path} does not cover the current candidates")
    for check, (name, trial) in zip(checks, trials.items(), strict=True):
        if (check["setting"] != name or check["survey"] != identity
                or check["threads"] != int(os.environ["OMP_NUM_THREADS"])
                or check["inputs"] != digest([trial, *points[:2]])):
            raise ValueError(f"Repeat the cache and thread check for {name}")


def measure_group(
    comm,  # optional communicator
    project,  # project folder
    cases,  # cases sharing this MPI allocation
    out,  # current numerical output
    mode,  # blocks or timing
):
    """Deal independent probes together. Each MPI rank keeps a row across trials."""
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    count = 10 if mode == "timing" else 1
    local = []
    start = perf_counter()
    for index, (label, case) in enumerate(cases.items()):
        positions = [i for i in range(count) if (index * count + i) % size == rank]
        if not positions:
            continue
        info = configuration(project=project, case=case)
        folder = out / label
        draws = json.loads((folder / "points.json").read_text())
        points = draws["focused"] + draws["broad"]
        ordinary = baseline_for_case(case=case, out=out)
        ladder = settings(info=info, case=case, lcdm=ordinary,
                          local=grid_choice(out=out, label=label))
        entries = {}
        for name, setting in ladder.items():
            if name in ("reference", "finer"):
                continue
            if mode == "blocks" and name != "ordinary":
                continue
            rows, identity, _ = evaluate(
                project=project,
                case=case,
                info=info,
                setting=setting,
                points=[points[i] for i in positions],
                warmup=points[count],
                mode=mode,
            )
            verify_thread_checks(
                path=folder / "thread_checks.json",
                trials=ladder,
                points=points,
                identity=identity,
            )
            for position, row in zip(positions, rows, strict=True):
                if mode == "blocks":
                    entries[position] = {
                        "survey": identity,
                        "active": case.active,
                        "length": row["length"],
                        "retained": row["retained"],
                        "changed": row.get("response", {}),
                    }
                else:
                    entries.setdefault(position, {})[name] = row["time"]
        key = digest([label, ladder, points, int(os.environ["OMP_NUM_THREADS"])])
        for position in positions:
            local.append((index * count + position, (key, identity, entries[position])))
    elapsed = perf_counter() - start
    print(f"MPI work for {mode} rank {rank}: {len(local)} rows in {elapsed:.3f} s")
    groups = [local] if comm is None else comm.gather(local, root=0)
    if rank:
        return
    assembled = ordered(groups=groups, count=len(cases) * count)
    for index, label in enumerate(cases):
        records = assembled[index * count:(index + 1) * count]
        key, identity, first = records[0]
        if mode == "blocks":
            save(out / label / "blocks.json", first)
            print(f"      {label}    {first['retained']} of {first['length']} rows retained")
            continue
        costs = {name: [] for name in first}
        for fingerprint, survey_id, row in records:
            if fingerprint != key or survey_id != identity or row.keys() != first.keys():
                raise ValueError(f"Different MPI inputs for {label}")
            for name, times in row.items():
                if not np.all(np.isfinite(times)) or min(times) <= 0:
                    raise ValueError(f"Invalid paired time {times} for {label} {name}")
                costs[name].append(times)
        path = out.parents[2] / "paired_times" / f"{label}.json"
        save(path, {"inputs": key, "survey": identity, "times": costs})
        print(f"      {label}    10 changing points after warm-up, paired by rank.")
