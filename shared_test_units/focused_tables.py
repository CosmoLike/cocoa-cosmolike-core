"""Write the E5 focused tables of a saved Fisher reference folder.

E5 compares the EMUL2 and CAMB predictions at 25 broad and 25 focused
points of each probe. The focused points are drawn from the Fisher
region of the probe's saved reference folder (tests/fisher_reference/
for cosmic shear, tests/fisher_reference/3x2pt/ for 3x2pt). That folder
is the committed definition of the region: reference.json holds the
Fisher names, center and prior bounds, bounded_covariance.txt the
covariance (common.load_reference_focused_summary). No Fisher archive or
bounded-sample file is read.

The draw is the shared one (common.draw_focused_rows through
emulator.draw_matter_emulator_focused_points): 13 rows inside the joint
68% Fisher region and 12 between the joint 68% and 95% regions, from a
fixed seed. This module only writes the draw in the four formats the
readers expect:
  - focused_25_joint.txt   every benchmark coordinate, one row per point
                           (E5, test_emul2 and the native checks);
  - focused_25.txt         the cosmological columns only (the Fisher
                           names the survey likelihood does not declare
                           in its params block, in the Fisher order);
  - focused_nuisance_25.npz the Fisher coordinates, the proposal numbers
                           and the NLA and TATT values of the coordinates
                           outside the Fisher (native integration check),
                           written with fixed zip metadata
                           (common.save_npz_deterministic), so the same
                           draw always gives the same bytes; it is pinned
                           by the digest of its payload (names, values,
                           seed; common.focused_table_digest);
  - joint_points.json      the provenance of both tables of the folder.
The project driver tests/fisher_region.py (mode draw) calls it.
"""

import copy
import json
from pathlib import Path

import numpy as np

from .common import (
    check_reference_focused_table,
    focused_table_digest,
    load_reference_focused_summary,
    make_model,
    save_npz_deterministic,
    sha256_of,
)
from .emulator import (
    _inside_sigma8_window,
    _match_matter_emulator_prescription,
    _matter_emulator_configuration,
    _matter_emulator_emul2_example,
    check_benchmark_physics,
    check_reference_physics,
    draw_matter_emulator_focused_points,
)


# The seed of the E5 focused draw: the comparison's base seed 137 plus
# the offset 10000 that run_matter_emulator_prior_check uses.
E5_FOCUSED_SEED = 10137


def redraw_e5_focused_tables(
    project,  # project folder, for example Cocoa/projects/lsst_y1
    reference,  # saved Fisher reference folder of one probe
    sigma8_window,  # (lower, upper) bounds on CAMB sigma8, or None
    tatt_point,  # {name: value} of the extra TATT coordinates
    destination=None,  # folder receiving the tables; None writes into reference
    seed=E5_FOCUSED_SEED,  # seed of the Gaussian proposals
    get_model=None,  # Cobaya model constructor; None uses make_model
    mpi_comm=None,  # split the CAMB window checks across ranks
):
    """Redraw the four focused tables of one E5 reference folder.

    Steps:
      1. read the benchmark (reference/benchmark.yaml) as the E5
         comparison does, and check its physics and the reference's;
      2. read the Fisher summary of the folder (center, covariance,
         bounds);
      3. build the CAMB model of the sigma8 window, as the comparison
         does, and draw 13 inner and 12 shell rows through the analysis
         box, the baryon-density cut, the benchmark priors, the matched
         EMUL2 support and the window;
      4. write focused_25_joint.txt, focused_25.txt,
         focused_nuisance_25.npz, the draw records and joint_points.json;
      5. check the written joint table with the reader's own check.

    The coordinates outside the Fisher (the extra TATT coefficients) keep
    their benchmark (NLA) values in the joint table; the native check
    also evaluates TATT at tatt_point, recorded in the .npz.

    Arguments:
      project       = project folder (Path or str).
      reference     = saved Fisher reference folder with benchmark.yaml,
                      reference.json, bounded_covariance.txt and
                      joint_points.json.
      sigma8_window = (lower, upper) CAMB sigma8 window, or None.
      tatt_point    = {name: value} of the TATT coordinates; its names must be
                      exactly the benchmark coordinates outside the Fisher.
      destination   = output folder; None replaces the tables of reference.
      seed          = seed of the Gaussian proposals.
      get_model     = Cobaya model constructor.
      mpi_comm      = optional MPI communicator; only rank zero publishes the
                      tables.

    Returns:
      {file name: digest} of the four written files: the SHA-256 of the
      file bytes, except focused_nuisance_25.npz, whose digest is the
      payload digest of common.focused_table_digest (names, values,
      seed), the value its pin holds.

    Side effects:
      Writes the four files plus focused_definition.txt and
      focused_selection.json into destination; prints their digests.

    Raises:
      ValueError when the physics, the names or the TATT coordinates
      disagree, or the draw cannot fill both groups.
    """
    from tempfile import TemporaryDirectory

    if get_model is None:
        get_model = make_model

    project = Path(project)
    reference = Path(reference)
    destination = reference if destination is None else Path(destination)

    # Step 1: the benchmark, read and adjusted as the E5 comparison does.
    benchmark = reference / "benchmark.yaml"
    (
        info,
        base_point,
        _,
        _,
        _,
    ) = _matter_emulator_configuration(benchmark)
    likelihood_name = next(iter(info["likelihood"]))
    check_benchmark_physics(info=info, source=benchmark, project=project)
    check_reference_physics(directory=reference, project=project)
    _match_matter_emulator_prescription(info, likelihood_name, True)
    (
        _,
        emul2_example,
        _,
    ) = _matter_emulator_emul2_example(project, info, likelihood_name)

    # Step 2: the committed definition of the region.
    summary = load_reference_focused_summary(reference)
    names = summary["names"]
    outside = []
    for name in sorted(base_point):
        if name not in names:
            outside.append(name)
    if set(outside) != set(tatt_point):
        raise ValueError(
            f"The benchmark coordinates outside the Fisher {outside} must be "
            f"the TATT coordinates {sorted(tatt_point)}.",
        )

    # Step 3: the window model and the draw.
    model = None
    window_check = None
    window_label = None
    if sigma8_window is not None:
        settings = copy.deepcopy(info)
        settings["likelihood"][likelihood_name]["use_emulator"] = 0
        model = get_model(settings)
        if "sigma8" not in model.parameterization.derived_params():
            model.close()
            raise ValueError("The sigma8 window needs sigma8 as a derived parameter.")

        def window_check(point):
            """True when CAMB's derived sigma8 at point is inside the window."""
            return _inside_sigma8_window(model, point, sigma8_window)

        window_label = f"CAMB sigma8 in {list(sigma8_window)}"
    try:
        with TemporaryDirectory() as work:
            table = draw_matter_emulator_focused_points(
                summary=summary,
                destination=work,
                seed=seed,
                base_point=base_point,
                prior_info=info,
                support_example=emul2_example,
                support_info=info,
                window_check=window_check,
                window_label=window_label,
                window_comm=mpi_comm,
            )
            if mpi_comm is not None and 0 != mpi_comm.Get_rank():
                return None
            joint_text = Path(table).read_text()
            definition = (Path(work) / "focused_definition.txt").read_text()
            selection = json.loads((Path(work) / "focused_selection.json").read_text())
    finally:
        if model is not None:
            model.close()

    # Step 4: the four tables and the records.
    destination.mkdir(parents=True, exist_ok=True)
    joint_path = destination / "focused_25_joint.txt"
    joint_path.write_text(joint_text)
    (destination / "focused_definition.txt").write_text(definition)
    (destination / "focused_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n",
    )
    header = joint_text.splitlines()[0].removeprefix("#").split()
    rows = np.loadtxt(joint_path, ndmin=2)
    fisher_columns = []
    for name in names:
        fisher_columns.append(header.index(name))
    # The cosmological columns: every Fisher name the survey likelihood
    # does not declare as its own (nuisance) parameter in the params
    # block of the benchmark, in the Fisher order. A new model's names
    # (w1, omegam_growth, ...) are cosmological by the same rule.
    nuisance = info["likelihood"][likelihood_name].get("params") or {}
    cosmology = []
    cosmology_columns = []
    for name in names:
        if name not in nuisance:
            cosmology.append(name)
            cosmology_columns.append(header.index(name))
    if not cosmology:
        raise ValueError(
            f"Every Fisher name of {reference} is a parameter of the likelihood "
            f"{likelihood_name}; focused_25.txt needs cosmological columns.",
        )
    cosmology_path = destination / "focused_25.txt"
    np.savetxt(cosmology_path, rows[:, cosmology_columns], header=" ".join(cosmology))
    nla_extra = {}
    tatt_extra = {}
    for name in outside:
        nla_extra[name] = float(base_point[name])
        tatt_extra[name] = float(tatt_point[name])
    nuisance_path = destination / "focused_nuisance_25.npz"
    # fixed zip metadata: the same draw always gives the same file bytes,
    # so joint_points.json (which quotes them) changes only with the draw
    save_npz_deterministic(
        path=nuisance_path,
        arrays={
            "names": np.array(names),
            "values": rows[:, fisher_columns],
            "proposal_indices": np.array(selection["proposal_indices"], dtype=np.int64),
            "inner": np.array(selection["inner"], dtype=bool),
            "radius2": np.array(selection["radius2"]),
            "seed": np.array(seed, dtype=np.int64),
            "original_E5_table_sha256": np.array(sha256_of(cosmology_path)),
            # receipts, never compared by a reader
            "reference_sha256": np.array(sha256_of(reference / "reference.json")),
            "covariance_sha256": np.array(sha256_of(reference / "bounded_covariance.txt")),
            "benchmark_sha256": np.array(sha256_of(benchmark)),
            "nla_extra_json": np.array(json.dumps(nla_extra, sort_keys=True)),
            "tatt_extra_json": np.array(json.dumps(tatt_extra, sort_keys=True)),
        },
    )
    provenance = json.loads((reference / "joint_points.json").read_text())
    if provenance["columns"] != header:
        raise ValueError(f"{reference}/joint_points.json lists other columns.")
    provenance["sha256"]["focused_25_joint.txt"] = sha256_of(joint_path)
    provenance["focused"] = {
        "source": "focused_nuisance_25.npz",
        "source_sha256": sha256_of(nuisance_path),
        "original_cosmology_table": "focused_25.txt",
        "original_cosmology_table_sha256": sha256_of(cosmology_path),
        "region": "reference.json center and bounded_covariance.txt",
        "seed": seed,
        "proposal_indices": selection["proposal_indices"],
        "rejected": selection["rejected"],
        "method": (
            "Shared draw_focused_rows: Gaussian proposals center + L g with "
            "L L^T the bounded covariance; 13 rows with r2 = g.g inside the "
            "joint 68% region and 12 between 68% and 95%. Proposals pass the "
            "Fisher bounds, the analysis box, omegabh2 < 0.035, the benchmark "
            "priors, the matched EMUL2 support and the CAMB sigma8 window."
        ),
        "nla_fixed_columns": nla_extra,
        "tatt_fixed_for_native_crosscheck": tatt_extra,
        "scope": (
            "The native TATT response is evaluated on the NLA focused rows "
            "with its extra coefficients fixed. These points do not "
            "independently sample the TATT nuisance posterior."
        ),
    }
    provenance_path = destination / "joint_points.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")

    # Step 5: the reader's own check of 13 inner and 12 shell rows.
    check_reference_focused_table(table=joint_path, reference=reference)
    digests = {}
    for path in (joint_path, cosmology_path, nuisance_path, provenance_path):
        digests[path.name] = sha256_of(path)
        print(f"Wrote {path}: SHA-256 {digests[path.name]}", flush=True)
    # the pin of the .npz is the digest of its payload (names, values,
    # seed): the receipts inside it (the benchmark digest, for example)
    # may change while the points stay the same
    digests[nuisance_path.name] = focused_table_digest(nuisance_path)
    print(f"Payload SHA-256 of {nuisance_path.name} (its pin): "
          f"{digests[nuisance_path.name]}", flush=True)
    return digests
