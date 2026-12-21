"""Read, draw and verify parameter points for the N-random-models check.

How to read this module
-----------------------
Start at nmodels_draw for broad-prior points and nmodels_focused_points for
points near the Fisher forecast. Read _nmodels_table_points for how stored
seeds restore the same coordinates, then nmodels_vectors for predictions.
The write_* functions intentionally regenerate records; skip them on a
first reading of a check. A focused bank tests sampler accuracy near the
posterior; a broad bank probes farther inside the allowed prior.

A survey's test_accuracy.py calls the factory in suites. These functions
resolve the sampled coordinates, check prior support and compare focused
and broad samples with the corresponding saved predictions. Only explicit
generation commands write point banks. The two banks serve different
purposes, so their settings, proposal order and labels travel with them.
"""

import os
import re

from .baseline_yamls import stable_path, tests_output, tests_path
from .fisher import _bounded_native_covariance
from .projection_suites import _interface, _masked_vector_fn
from .plot_style import set_figure_style
from .worker_process import omp_max_threads


def nmodels_file(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.EXAMPLES
    focused=False,  # select the separate Fisher-region reference
):
    """Return the path of an example's stored N-random-models vectors.

    generate_frozen_reference.py --nmodels writes the file. The manifest
    lists the expected fingerprint of each file under frozen/, including
    these vectors. A digest is the fingerprint computed from the bytes.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = a key of u.EXAMPLES.

    Returns:
      the path frozen/nmodels_<example>.npz.
    """
    prefix = "nmodels_focused" if focused else "nmodels"
    return os.path.join(u.FROZEN_DIR, f"{prefix}_{example}.npz")


def nmodels_current_info(
    u,  # the project's cocoa_test_utils module
    example,  # an EXAMPLES key whose provenance field gives the input YAML path
    high_accuracy=False,  # use all the numerical refinements together
):
    """Return the live evaluation of the current-prior N-models check.

    It keeps the example's survey files, parameter prescriptions,
    physical theory, IA model and MCMC accuracy: the ordinary prediction
    is the example exactly as its samplers run it. The pushed prediction
    adds the project's established likelihood accuracy settings and the
    shared higher CAMB transfer and angular resolution, keeping any numerical CAMB
    control the example already sets higher.

    Arguments:
      u             = the project's cocoa_test_utils module.
      example       = an EXAMPLES key whose provenance names the evaluation YAML.
      high_accuracy = use all the numerical refinements together.

    Returns:
      The fully resolved Cobaya input and the evaluation's fiducial overrides.
    """
    from pathlib import Path

    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file
    from .common import CAMB_ANGULAR_FINE, HIGH_ACCURACY_CAMB_EXTRA_ARGS

    project = Path(u.TESTS_DIR).parent
    case = u.EXAMPLES[example]
    path = project / case["provenance"]
    info = yaml_load_file(str(path))
    fiducial = info.pop("sampler")["evaluate"]["override"]
    info.pop("output", None)
    info["debug"] = 30
    info["timing"] = False
    info["stop_at_error"] = True
    likelihood = info["likelihood"][case["likelihood"]]
    likelihood["print_datavector"] = False
    camb = info["theory"]["camb"]
    camb["stop_at_error"] = True
    arguments = camb["extra_args"]
    if high_accuracy:
        likelihood.update(u.HIGH_ACCURACY_LIKELIHOOD)
        # A numerical CAMB control takes the larger of the example's and
        # the pushed value, so the pushed side never lowers one; the
        # physics keys of the table (strings, booleans) are copied.
        for key, value in HIGH_ACCURACY_CAMB_EXTRA_ARGS.items():
            numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
            if numeric and key in arguments:
                arguments[key] = max(arguments[key], value)
            else:
                arguments[key] = value
        arguments["lAccuracyBoost"] = max(
            arguments.get("lAccuracyBoost", 1), CAMB_ANGULAR_FINE,
        )
    return update_info(info), fiducial


def nmodels_score_matches_angular_grid(
    scores,  # saved broad N-models score file
    ordinary_angular,  # CAMB angular resolution of the ordinary model
    reference_angular,  # CAMB angular resolution of the fine reference
):
    """Check both CAMB angular settings before reusing saved N-models distances.

    Arguments:
      scores            = path of the broad N-models score table.
      ordinary_angular  = requested CAMB lAccuracyBoost of the ordinary model.
      reference_angular = requested CAMB lAccuracyBoost of the fine reference.

    Returns:
      True when the header records each expected angular setting once.
    """
    labels = {"ordinary": ordinary_angular, "pushed": reference_angular}
    with open(scores) as stream:
        header = stream.read().splitlines()
    for role, angular in labels.items():
        prefix = f"# {role} setting theory camb extra_args lAccuracyBoost = "
        entries = []
        for line in header:
            if line.startswith(prefix):
                entries.append(line.removeprefix(prefix))
        if len(entries) != 1:
            return False
        try:
            saved_angular = float(entries[0])
        except ValueError:
            return False
        if saved_angular != angular:
            return False
    return True


def tatt_current_info(
    u,  # the project's cocoa_test_utils module (TATT_POINT, TATT_PRIORS)
    example,  # an EXAMPLES key whose provenance names the evaluation YAML
):
    """Return the example's evaluation with TATT and its three TATT coefficients free.

    The TATT variant of an example: IA_model 1, and the coefficients
    of u.TATT_PRIORS (the TATT-only amplitudes and the source-density
    weighting, which an NLA example fixes) sampled with those priors
    and centered at u.TATT_POINT. The TATT Fisher summary and the TATT
    focused draws read this configuration.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = an EXAMPLES key whose provenance names the evaluation YAML.

    Returns:
      (info, fiducial) as nmodels_current_info.
    """
    info, fiducial = nmodels_current_info(u=u, example=example)
    info["likelihood"][u.EXAMPLES[example]["likelihood"]]["IA_model"] = 1
    for name, prior in u.TATT_PRIORS.items():
        latex = info["params"][name].get("latex", name)
        info["params"][name] = {"prior": dict(prior), "latex": latex}
        fiducial[name] = u.TATT_POINT[name]
    return info, fiducial


def _check_nmodels_sigma8_record(
    table,  # the open N-models table (numpy NpzFile)
    seeds,  # its seeds, one per slot
    previous,  # its seeds before the sigma8 step
    first,  # the first seed the sigma8 step may use
    path,  # the table path, for the error message
):
    """Check the sigma8 record of an N-models table (no model runs).

    The sigma8 step (write_nmodels_sigma8_rows) kept every slot inside
    the window and gave each other slot, in slot order, the next fresh
    seed whose point lies inside it. So:
      - a slot not marked "sigma8" keeps its previous seed and is marked
        "domain" when that seed is a domain replacement, else "";
      - the seeds of the "sigma8" slots increase in slot order, and with
        the skipped seeds they form the contiguous run first, first + 1,
        ...;
      - every finite recorded sigma8 lies inside sigma8_window (a NaN is
        a failed evaluation, kept and never redrawn).

    Raises:
      ValueError if the saved replacements, rejected seeds or sigma8 values
      cannot reproduce the stated selection.
    """
    # The sigma8 record must match the sampled names and window before its points can be
    # reused.
    import json

    import numpy as np

    reasons = table["replacement_reason"]
    sigma8 = np.asarray(table["sigma8"], dtype=float)
    window = np.asarray(table["sigma8_window"], dtype=float)
    rejected = json.loads(str(table["rejected_seeds_json"]))
    marked = reasons == "sigma8"
    expected = np.where(previous != table["original_seeds"], "domain", "")
    run = sorted(seeds[marked].tolist() + [entry["seed"] for entry in rejected])
    finite = np.isfinite(sigma8)
    if (reasons.shape != seeds.shape or sigma8.shape != seeds.shape
            or window.shape != (2,)
            or not np.array_equal(seeds[~marked], previous[~marked])
            or not np.array_equal(reasons[~marked], expected[~marked])
            or not np.all(np.diff(seeds[marked]) > 0)
            or run != list(range(first, first + len(run)))
            or not np.all((window[0] <= sigma8[finite]) & (sigma8[finite] <= window[1]))):
        raise ValueError(f"Invalid random-model sigma8 record in {path}")


def _nmodels_table_points(
    path,  # independently saved sample coordinates and per-row source seeds
    expected_hash,  # SHA-256 of the project input table
    info,  # current resolved priors and joint hard cuts
    fiducial,  # reference values for any held parameters
    hold,  # names and prefixes fixed on the alternating held rows
    amplitude_cut,  # optional upper limit on relative clustering amplitude
):
    """Read the named stress points independently of their reference vectors.

    Retained rows keep their original row seed. Replacements use sequential
    fresh seeds beyond the original 50. The project pins the table digest,
    including the revision and hash of the source used to select the rows.

    A table with a sigma8 record (write_nmodels_sigma8_rows) carries the
    seeds before that step in previous_seeds; those pass the check above.
    The slots it replaced ("sigma8" in replacement_reason) and the seeds
    it skipped form the next contiguous run of seeds, in slot order, and
    every recorded sigma8 lies inside sigma8_window. A table without the
    record keeps the check above alone.

    A table with a Gaussian-prior record (write_nmodels_gaussian_rows)
    names its Gaussian-prior columns in gaussian_names; every row must
    come back bit for bit from draw_gaussian_prior_values with its row
    seed and the current priors.
    """
    import hashlib
    import io
    from pathlib import Path

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from .common import (
        NMODELS_COUNT,
        RANDOM_MODEL_SEED,
        draw_gaussian_prior_values,
        held_parameter,
        largest_amplitude_ratio,
    )

    data = Path(path).read_bytes()
    if expected_hash != hashlib.sha256(data).hexdigest():
        raise ValueError(f"Random-model input table has changed: {path}")
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    slots = np.arange(NMODELS_COUNT)
    original_seeds = RANDOM_MODEL_SEED + slots
    with np.load(file=io.BytesIO(data), allow_pickle=False) as table:
        names = table["names"].tolist()
        values = table["values"]
        held = table["held"]
        if sorted(prior.params) != sorted(names):
            raise ValueError(f"Random-model parameter names disagree with {path}")
        if values.shape != (NMODELS_COUNT, len(names)) or not np.isfinite(values).all():
            raise ValueError(f"Invalid random-model coordinates in {path}")
        expected_held = (1 == slots % 2) & bool(hold)
        if held.dtype != bool or not np.array_equal(held, expected_held):
            raise ValueError(f"Random-model held groups disagree with {path}")
        seeds = table["seeds"].copy()
        if seeds.shape != slots.shape or not np.array_equal(table["source_rows"], slots):
            raise ValueError(f"Random-model source rows disagree with {path}")
        # the seeds before the sigma8 step, when the table records one
        sigma8_record = "replacement_reason" in table.files
        previous = seeds
        if sigma8_record:
            previous = table["previous_seeds"].copy()
        replaced = previous != original_seeds
        fresh = RANDOM_MODEL_SEED + NMODELS_COUNT + np.arange(replaced.sum())
        if (not np.array_equal(previous[replaced], fresh)
                or not np.array_equal(table["original_seeds"], original_seeds)
                or not np.array_equal(table["replacement"], seeds != original_seeds)
                or not re.fullmatch("[0-9a-f]{40}", str(table["source_revision"]))
                or not re.fullmatch("[0-9a-f]{64}", str(table["source_sha256"]))):
            raise ValueError(f"Invalid random-model source record in {path}")
        if sigma8_record:
            _check_nmodels_sigma8_record(
                table=table,
                seeds=seeds,
                previous=previous,
                first=RANDOM_MODEL_SEED + NMODELS_COUNT + int(replaced.sum()),
                path=path,
            )
        gaussian_record = "gaussian_names" in table.files

    points = []
    for index, row in enumerate(values):
        point = dict(zip(names, row, strict=True))
        if not (0.475 > point["omegam"] and 0.89 <= point["ns"] <= 1.04):
            raise ValueError(f"Row {index + 1} outside Omega_m or ns bounds in {path}")
        ordered = np.array([point[name] for name in prior.params])
        if not np.isfinite(prior.logps(x=ordered)).all():
            raise ValueError(f"Row {index + 1} outside the current prior in {path}")
        if (amplitude_cut is not None
                and largest_amplitude_ratio(point, fiducial) > amplitude_cut):
            raise ValueError(f"Row {index + 1} exceeds the amplitude cut in {path}")
        if held[index] and any(
                point[name] != fiducial[name] for name in names
                if held_parameter(name, hold)):
            raise ValueError(f"Row {index + 1} changed a held parameter in {path}")
        # the Gaussian-prior values come back from the row seed; the
        # other values are copied by the redraw
        if gaussian_record and point != draw_gaussian_prior_values(
                info=info, point=point, seed=int(seeds[index]), prior=prior):
            raise ValueError(f"Row {index + 1}: the Gaussian-prior values do not "
                             f"come back from seed {seeds[index]} in {path}")
        points.append(point)
    return points, held.tolist()


def write_nmodels_sigma8_rows(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.NMODELS_POINT_TABLES
):
    """Replace the N-models rows outside the sigma8 window; no data vector runs.

    The pinned table (NMODELS_POINT_TABLES) keeps every slot whose CAMB
    sigma8 lies inside u.SIGMA8_WINDOW, bit for bit. Each other slot, in
    slot order, takes the next fresh seed (after every seed the table
    already used) whose point lies inside the window; a seed whose point
    lies outside is skipped and recorded.

    The per-seed draw is the domain replacement of the table: numpy's
    default_rng(seed), draw_uniform_point over the frozen boxes with
    u.NMODELS_REPLACEMENT_BOX, redraws from the same generator until the
    amplitude cut and the external priors pass, and on odd slots the
    NMODELS_HOLD parameters at the frozen point. sigma8 is evaluated on
    that final point. Before any new seed is drawn, the domain rows of
    the table are drawn again from their seeds and must agree bit for
    bit, so the draw is the one that wrote them.

    sigma8 comes from the CAMB block of the example's yaml
    (common.sigma8_window_model, u.SIGMA8_NUISANCE_PREFIX). The new table
    adds previous_seeds, replacement_reason ("", "domain" or "sigma8"),
    sigma8 (one per slot), rejected_seeds_json, sigma8_window and
    sigma8_yaml; the reader (_nmodels_table_points) checks them. The new
    digest goes into the project's pin file (u.write_focused_pin).

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = a key of u.NMODELS_POINT_TABLES.

    Returns:
      the SHA-256 digest of the new table (str).

    Raises:
      ValueError when the table already holds a sigma8 record, or a
      domain row does not come back bit for bit;
      RuntimeError when no draw passes the cuts in NMODELS_MAX_DRAWS draws.
    """
    import hashlib
    import json

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    from .common import (
        NMODELS_MAX_DRAWS,
        camb_sigma8,
        held_parameter,
        inside_sigma8_window,
        largest_amplitude_ratio,
        save_npz_deterministic,
        sigma8_window_model,
    )

    # Step 1: the pinned table, checked by its reader.
    filename, expected_hash = u.NMODELS_POINT_TABLES[example]
    path = tests_path(u, filename)
    info, fiducial = nmodels_current_info(u=u, example=example)
    hold = getattr(u, "NMODELS_HOLD", None)
    cut = getattr(u, "NMODELS_AMPLITUDE_CUT", None)
    _nmodels_table_points(
        path=path,
        expected_hash=expected_hash,
        info=info,
        fiducial=fiducial,
        hold=hold,
        amplitude_cut=cut,
    )
    with np.load(path, allow_pickle=False) as saved:
        table = {name: saved[name] for name in saved.files}
    if "replacement_reason" in table:
        raise ValueError(f"{path} already holds a sigma8 record.")
    names = table["names"].tolist()
    seeds = table["seeds"].copy()
    original = table["original_seeds"]

    # Step 2: the per-seed draw of the domain replacements.
    frozen_info = u.load_frozen_info(example, tatt=False)
    frozen_point = u.load_frozen_point(example)
    box = {}
    for name, (low, high) in u.NMODELS_REPLACEMENT_BOX.items():
        bounds = frozen_info["params"][name]["prior"]
        # None keeps the bound of the frozen box
        box[name] = (bounds["min"] if low is None else low,
                     bounds["max"] if high is None else high)
    prior = Prior(
        parameterization=Parameterization(info_params=frozen_info["params"]),
        info_prior=frozen_info.get("prior"),
    )

    def rejected(point):
        """Reject draws outside the amplitude cut or Cobaya prior."""
        if cut is not None and largest_amplitude_ratio(point, frozen_point) > cut:
            return True
        row = np.array([point[name] for name in prior.params], dtype=float)
        return not np.isfinite(prior.logps(x=row)).all()

    def draw(seed, slot):
        """Reproduce one accepted row from its seed and slot."""
        rng = np.random.default_rng(seed)
        point = u.draw_uniform_point(frozen_info, example, rng, box_overrides=box)
        draws = 1
        while rejected(point):
            if draws >= NMODELS_MAX_DRAWS:
                raise RuntimeError(f"seed {seed}: no draw passes the cuts")
            point = u.draw_uniform_point(frozen_info, example, rng, box_overrides=box)
            draws += 1
        if hold is not None and 1 == slot % 2:
            for name in point:
                if held_parameter(name, hold):
                    point[name] = frozen_point[name]
        return np.array([point[name] for name in names])

    for slot in np.flatnonzero(seeds != original):
        if not np.array_equal(draw(int(seeds[slot]), slot), table["values"][slot]):
            raise ValueError(f"Slot {slot} (seed {seeds[slot]}) is not reproduced by "
                             "the domain-replacement draw.")
    print(f"N-models {example}: the {int((seeds != original).sum())} domain rows "
          "come back bit for bit from their seeds", flush=True)

    # Step 3: sigma8 at every slot, then the replacements in slot order.
    window = tuple(float(value) for value in u.SIGMA8_WINDOW)
    yaml_path = os.path.join(os.path.dirname(u.TESTS_DIR), u.EXAMPLES[example]["provenance"])
    model = sigma8_window_model(yaml_path, u.SIGMA8_NUISANCE_PREFIX)
    values = table["values"].copy()
    sigma8 = np.empty(len(seeds))
    for slot in range(len(seeds)):
        sigma8[slot] = camb_sigma8(model, dict(zip(names, values[slot])))
    reasons = np.where(seeds != original, "domain", "")
    previous = seeds.copy()
    skipped = []
    next_seed = int(max(seeds.max(), original.max())) + 1
    for slot in range(len(seeds)):
        if inside_sigma8_window(sigma8[slot], window):
            continue
        old_sigma8 = sigma8[slot]
        while True:
            row = draw(next_seed, slot)
            value = camb_sigma8(model, dict(zip(names, row)))
            if inside_sigma8_window(value, window):
                break
            skipped.append({"slot": int(slot), "seed": next_seed, "sigma8": value})
            next_seed += 1
        print(f"  slot {slot}: seed {seeds[slot]} (sigma8 {old_sigma8:.4f}) -> "
              f"{next_seed} (sigma8 {value:.4f})", flush=True)
        values[slot] = row
        seeds[slot] = next_seed
        sigma8[slot] = value
        reasons[slot] = "sigma8"
        next_seed += 1
    model.close()

    # Step 4: the new table and its pin.
    count = int((reasons == "sigma8").sum())
    table.update({
        "values": values,
        "seeds": seeds,
        "replacement": seeds != original,
        "previous_seeds": previous,
        "replacement_reason": reasons,
        "sigma8": sigma8,
        "rejected_seeds_json": np.array(json.dumps(skipped)),
        "sigma8_window": np.array(window),
        "sigma8_yaml": np.array(u.EXAMPLES[example]["provenance"]),
        "proposal": np.array(
            str(table["proposal"]) + f" Then {count} slots outside CAMB sigma8 in "
            f"[{window[0]}, {window[1]}] took, in slot order, the next fresh seed "
            f"from {int(max(previous.max(), original.max())) + 1} whose point (same "
            "draw, held slots reset) lies inside; skipped seeds are recorded."),
    })
    save_npz_deterministic(path=path, arrays=table)
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print(f"N-models {example}: {count} slots replaced, {len(skipped)} seeds skipped; "
          f"wrote {path} (SHA-256 {digest})", flush=True)
    write_pin = getattr(u, "write_focused_pin", None)
    if write_pin is None:
        print("Pin the new digest in NMODELS_POINT_TABLES of cocoa_test_utils.py.",
              flush=True)
    else:
        write_pin(filename, digest)
    return digest


def write_nmodels_gaussian_rows(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.NMODELS_POINT_TABLES
    output=None,  # None: the table in tests/ and its pin; a path: that file only
):
    """Draw the Gaussian-prior columns of the broad N-models table; no model runs.

    The pinned table (NMODELS_POINT_TABLES) kept the parameters with
    Gaussian priors (the shear calibrations and the photo-z shifts) at
    the fiducial point. This step draws them from the priors of the
    example yaml (nmodels_current_info), row by row, with the row seed
    (common.draw_gaussian_prior_values). Every other column, the seeds
    and the records stay as they are: the sigma8 window, the amplitude
    cut and the held parameters do not depend on these parameters.

    The new table adds gaussian_names (the drawn columns) and
    gaussian_yaml; its reader (_nmodels_table_points) draws every row
    again and compares.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = a key of u.NMODELS_POINT_TABLES.
      output  = None writes the table in tests/ (the run's copy in a test run) and its
                pin; a path writes that file only and prints its digest (dry runs).

    Returns:
      the SHA-256 digest of the new table (str).

    Raises:
      ValueError when the table already holds a Gaussian-prior record,
      or when the example samples no parameter with a Gaussian prior.
    """
    import hashlib

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    from .common import draw_gaussian_prior_values, save_npz_deterministic

    # Step 1: the pinned table, checked by its reader.
    filename, expected_hash = u.NMODELS_POINT_TABLES[example]
    path = tests_path(u, filename)
    info, fiducial = nmodels_current_info(u=u, example=example)
    points, _ = _nmodels_table_points(
        path=path,
        expected_hash=expected_hash,
        info=info,
        fiducial=fiducial,
        hold=getattr(u, "NMODELS_HOLD", None),
        amplitude_cut=getattr(u, "NMODELS_AMPLITUDE_CUT", None),
    )
    with np.load(path, allow_pickle=False) as saved:
        table = {name: saved[name] for name in saved.files}
    if "gaussian_names" in table:
        raise ValueError(f"{path} already holds a Gaussian-prior record.")
    names = table["names"].tolist()
    seeds = table["seeds"]

    # Step 2: the Gaussian-prior columns of every row, from its row seed.
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    values = table["values"].copy()
    for slot, point in enumerate(points):
        drawn = draw_gaussian_prior_values(info=info, point=point,
                                           seed=int(seeds[slot]), prior=prior)
        values[slot] = [drawn[name] for name in names]
    changed = np.any(values != table["values"], axis=0)
    gaussian_names = [name for name, moved in zip(names, changed) if moved]
    if not gaussian_names:
        raise ValueError(f"{example} samples no parameter with a Gaussian prior.")

    # Step 3: the new table and its pin.
    table.update({
        "values": values,
        "gaussian_names": np.array(gaussian_names),
        "gaussian_yaml": np.array(u.EXAMPLES[example]["provenance"]),
        "proposal": np.array(
            str(table["proposal"]) + " Then every parameter with a Gaussian prior "
            "was drawn from that prior of the example yaml, row by row, with "
            "numpy default_rng([row seed, 3]); the other columns stay as they are."),
    })
    destination = tests_output(u, filename) if output is None else str(output)
    os.makedirs(os.path.dirname(os.path.abspath(destination)), exist_ok=True)
    save_npz_deterministic(path=destination, arrays=table)
    digest = hashlib.sha256(open(destination, "rb").read()).hexdigest()
    print(f"N-models {example}: drew {len(gaussian_names)} Gaussian-prior columns "
          f"in {len(points)} rows; wrote {destination} (SHA-256 {digest})", flush=True)
    if output is None:
        write_pin = getattr(u, "write_focused_pin", None)
        if write_pin is None:
            print("Pin the new digest in NMODELS_POINT_TABLES of cocoa_test_utils.py.",
                  flush=True)
        else:
            write_pin(filename, digest)
    return digest


def _nmodels_focused_check_row(
    prior,  # Cobaya Prior of the current example
    order,  # column of each prior.params name in the table order
    names,  # table column names
    center,  # evaluation fiducial {name: value} of the amplitude cut
    limit,  # NMODELS_AMPLITUDE_CUT, or None
):
    """Return the row check of the focused N-models draw (prior, amplitude cut).

    The writer and the reader pass the same check to the shared
    draw_focused_rows, so both walk and reject the same proposals.

    Arguments:
      prior  = Cobaya Prior of the current example (hard cuts included).
      order  = position in the table row of each prior.params name.
      names  = table column names, in row order.
      center = evaluation fiducial {name: value}; the amplitude ratio
               (A_s/A_s,fid)(b_i/b_i,fid)^2 is measured against it.
      limit  = largest allowed amplitude ratio, or None for no cut.

    Returns:
      function(row) -> "" when the row passes, "prior" outside the
      prior, "amplitude" above the amplitude cut.
    """
    import numpy as np

    from .common import largest_amplitude_ratio

    def check_row(row):
        # row[order] lists the values in the Cobaya prior order
        """Report whether the row violates the prior or amplitude cut."""
        if not np.isfinite(prior.logps(x=row[order])).all():
            return "prior"
        if limit is not None:
            point = dict(zip(names, row, strict=True))
            # None: the point samples no linear bias (cosmic shear)
            ratio = largest_amplitude_ratio(point, center)
            if ratio is not None and ratio > limit:
                return "amplitude"
        return ""

    return check_row


def write_nmodels_fisher_summary(
    u,  # project input paths and survey checks
    example,  # a key of u.EXAMPLES (N-models or native focused draw)
    fisher_path,  # fisher.npz of a Fisher calculation at the example's fiducial
    output,  # JSON file receiving the summary
    tatt=False,  # True: the TATT variant of the example (tatt_current_info)
):
    """Save the Fisher summary that defines a focused LCDM region.

    The focused region of an N-models example (and of the native
    integration check, write_native_focused_table) is the conditional Fisher
    Gaussian of its sampled coordinates: a coordinate the example fixes
    (w and w0pwa in a LCDM example) must sit at the Fisher center, and
    conditioning a Gaussian on its center leaves the sub-matrix of the
    other coordinates as their precision. The summary keeps only what
    the draw needs (names, center, raw precision, bounded covariance, the
    fixed coordinates and the prior bounds), so the definition is a text file
    and the large Fisher archive stays outside the repository; its path
    (relative to the Cocoa/ folder, so the record names no folder of the
    machine) and digest are kept as provenance.

    Arguments:
      u           = the project's cocoa_test_utils module.
      example     = a key of u.EXAMPLES: an N-models example, or the frozen example of
                    the native integration check (write_native_focused_table).
      fisher_path = path of the Fisher archive (keys names, center, lower, upper and
                    fisher or fisher_fine).
      output      = path of the JSON summary to write.
      tatt        = True for a TATT Fisher: the sampled parameters are those of the TATT
                    variant of the example (tatt_current_info).

    Returns:
      the SHA-256 digest of the written summary (str).

    Raises:
      ValueError when the Fisher names do not cover the sampled
      parameters, a fixed coordinate is off the Fisher center, or the
      Fisher center differs from the evaluation fiducial.
    """
    import json
    from pathlib import Path

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    from .common import cocoa_relative_path

    fisher_path = Path(fisher_path)
    if tatt:
        info, center = tatt_current_info(u=u, example=example)
    else:
        info, center = nmodels_current_info(u=u, example=example)
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    sampled = list(prior.params)
    with np.load(fisher_path, allow_pickle=False) as record:
        fisher_names = record["names"].tolist()
        fisher_center = record["center"].astype(np.float64)
        fisher_lower = record["lower"].astype(np.float64)
        fisher_upper = record["upper"].astype(np.float64)
        if "fisher" in record.files:
            matrix = record["fisher"].astype(np.float64)
        else:
            matrix = record["fisher_fine"].astype(np.float64)
    missing = []
    for name in sampled:
        if name not in fisher_names:
            missing.append(name)
    if missing:
        raise ValueError(
            f"{fisher_path}: the Fisher matrix lacks sampled parameters {missing}.",
        )
    names = []
    fixed = {}
    for position, name in enumerate(fisher_names):
        if name in sampled:
            names.append(name)
            continue
        parameter = info["params"].get(name)
        if not isinstance(parameter, dict) or "value" not in parameter:
            raise ValueError(
                f"{name} is in the Fisher matrix but neither sampled nor fixed.",
            )
        if parameter["value"] != fisher_center[position]:
            raise ValueError(
                f"{name} is fixed at {parameter['value']} but the Fisher center "
                f"is {fisher_center[position]}; recompute the Fisher matrix.",
            )
        fixed[name] = float(parameter["value"])
    columns = []
    for name in names:
        columns.append(fisher_names.index(name))
    for name, column in zip(names, columns, strict=True):
        if center[name] != fisher_center[column]:
            raise ValueError(
                f"{fisher_path}: the Fisher center of {name} differs from the "
                "evaluation fiducial of the example; recompute the Fisher matrix.",
            )
    precision = matrix[np.ix_(columns, columns)]
    sampled_lower = []
    sampled_upper = []
    prior_bounds = prior.bounds()
    for name, column in zip(names, columns, strict=True):
        prior_column = sampled.index(name)
        sampled_lower.append(max(fisher_lower[column], prior_bounds[prior_column][0]))
        sampled_upper.append(min(fisher_upper[column], prior_bounds[prior_column][1]))
    sampled_lower = np.asarray(sampled_lower, dtype=np.float64)
    sampled_upper = np.asarray(sampled_upper, dtype=np.float64)
    if np.any(sampled_lower >= sampled_upper):
        raise ValueError(f"{fisher_path}: sampled bounds have an empty intersection.")
    bounded_covariance = _bounded_native_covariance(
        info=info,
        names=names,
        center=fisher_center[columns],
        lower=sampled_lower,
        upper=sampled_upper,
        precision=precision,
    )
    lower = []
    upper = []
    for low, high in zip(sampled_lower, sampled_upper, strict=True):
        # JSON has no infinity: an open bound is written as null
        lower.append(None if not np.isfinite(low) else float(low))
        upper.append(None if not np.isfinite(high) else float(high))
    summary = {
        "example": example,
        "ia_model": "tatt" if tatt else "nla",
        "names": names,
        "center": fisher_center[columns].tolist(),
        "matrix_kind": "precision",
        "precision": precision.tolist(),
        "metric_kind": "prior_bounded_covariance",
        "bounded_covariance": bounded_covariance.tolist(),
        "fixed": fixed,
        "lower": lower,
        "upper": upper,
        "provenance": {
            "source": cocoa_relative_path(path=fisher_path, tests_dir=u.TESTS_DIR),
            "source_sha256": u.sha256_of(fisher_path),
            "method": "sub-matrix of the sampled coordinates; the fixed "
                      "coordinates sit at the Fisher center",
            "bounded_method": "independent Sobol integration of the conditional "
                              "Fisher Gaussian with prior bounds and joint hard cuts",
        },
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # json writes each float with repr, the shortest text that reads back
    # to the same float64, so the summary is exact
    output.write_text(json.dumps(summary, indent=1) + "\n")
    digest = u.sha256_of(output)
    print(f"Wrote {output}: {len(names)} coordinates, SHA-256 {digest}", flush=True)
    return digest


def _focused_fisher_draw(
    u,  # project input paths and survey checks
    example,  # a key of u.EXAMPLES whose Evaluate yaml the summary describes
    summary_path,  # Fisher summary JSON (write_nmodels_fisher_summary)
    seed,  # seed of the Gaussian proposals
    tatt=False,  # True: the TATT variant of the example (tatt_current_info)
):
    """Draw 13 inner and 12 shell rows of an example from its Fisher summary.

    No model is built. The summary (names, center, conditional precision)
    must describe the example: its names are the sampled parameters of
    the example's Evaluate yaml, its fixed coordinates and its center are
    the example's values. Use the intersection of its bounds and the
    example prior. The joint draw uses the prior-bounded covariance.
    Each proposed row must pass
    the example's prior (hard cuts included) and the project's amplitude
    cut NMODELS_AMPLITUDE_CUT (_nmodels_focused_check_row).

    Arguments:
      u            = the project's cocoa_test_utils module.
      example      = a key of u.EXAMPLES.
      summary_path = the summary JSON (pathlib.Path).
      seed         = integer seed of the proposals.
      tatt         = True for a TATT summary (tatt_current_info).

    Returns:
      dict with "summary" (the JSON), "names", "values" (25 rows),
      "center", "precision" (the draw metric), "raw_precision",
      "bounded_covariance", "metric_kind", "mahalanobis2" (r2 of each row) and
      "drawn" (the result of draw_focused_rows).

    Raises:
      ValueError when the summary does not describe the example or the
      draw cannot fill both groups.
    """
    import json

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    from .common import draw_focused_rows

    summary = json.loads(summary_path.read_text())
    if tatt:
        info, center = tatt_current_info(u=u, example=example)
    else:
        info, center = nmodels_current_info(u=u, example=example)
    if summary.get("ia_model", "nla") != ("tatt" if tatt else "nla"):
        raise ValueError(f"{summary_path} is not the {'TATT' if tatt else 'NLA'} summary.")
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    sampled = list(prior.params)

    # Step 1: the summary must describe this example.
    names = list(summary["names"])
    if "precision" != summary["matrix_kind"] or sorted(names) != sorted(sampled):
        raise ValueError(
            f"{summary_path}: a precision over the sampled parameters of {example} "
            "is required; write it with write_nmodels_fisher_summary.",
        )
    for name, value in summary["fixed"].items():
        if info["params"][name]["value"] != value:
            raise ValueError(f"{summary_path}: {name} is fixed at another value.")
    draw_center = np.asarray(summary["center"], dtype=np.float64)
    evaluation_center = []
    for name in names:
        evaluation_center.append(center[name])
    if not np.array_equal(draw_center, evaluation_center):
        raise ValueError(
            f"{summary_path}: the Fisher center differs from the evaluation "
            "fiducial of the example; recompute the Fisher summary.",
        )
    raw_precision = np.asarray(summary["precision"], dtype=np.float64)
    metric_kind = summary.get("metric_kind", "raw_fisher_precision")
    if metric_kind == "prior_bounded_covariance":
        bounded_covariance = np.asarray(summary["bounded_covariance"], dtype=np.float64)
        if bounded_covariance.shape != raw_precision.shape:
            raise ValueError(f"{summary_path}: bounded covariance has the wrong shape.")
        precision = np.linalg.inv(bounded_covariance)
    elif metric_kind == "raw_fisher_precision":
        bounded_covariance = None
        precision = raw_precision
    else:
        raise ValueError(f"{summary_path}: unknown focused metric {metric_kind!r}.")
    # Legacy rows used the example prior only. New rows also use the
    # intersection of the summary's bounds and the sampled prior.
    prior_bounds = prior.bounds()
    lower_bounds = np.asarray([
        -np.inf if value is None else value for value in summary["lower"]
    ])
    upper_bounds = np.asarray([
        np.inf if value is None else value for value in summary["upper"]
    ])
    for index, name in enumerate(names):
        prior_position = sampled.index(name)
        lower_bounds[index] = max(lower_bounds[index], prior_bounds[prior_position][0])
        upper_bounds[index] = min(upper_bounds[index], prior_bounds[prior_position][1])
    if np.any(lower_bounds >= upper_bounds):
        raise ValueError(f"{summary_path}: sampled bounds have an empty intersection.")
    if metric_kind == "raw_fisher_precision":
        bounded_covariance = _bounded_native_covariance(
            info=info,
            names=names,
            center=draw_center,
            lower=lower_bounds,
            upper=upper_bounds,
            precision=raw_precision,
        )
        precision = np.linalg.inv(bounded_covariance)
        metric_kind = "prior_bounded_covariance"

    # Step 2: the shared draw, 13 rows inside the joint 68% region and
    # 12 between 68% and 95%.
    order = []
    for name in sampled:
        order.append(names.index(name))
    limit = getattr(u, "NMODELS_AMPLITUDE_CUT", None)
    prior_check = _nmodels_focused_check_row(
        prior=prior,
        order=order,
        names=names,
        center=center,
        limit=limit,
    )

    def check_row(row):
        """Check box bounds before the focused prior and amplitude tests."""
        if np.any(row < lower_bounds) or np.any(row > upper_bounds):
            return "bounds"
        return prior_check(row)

    lower = np.linalg.cholesky(precision)
    drawn = draw_focused_rows(
        proposal={
            "kind": "gaussian",
            "center": draw_center,
            "root": lower,
            "root_of": "precision",
        },
        check_row=check_row,
        seed=seed,
    )
    values = np.asarray(drawn["rows"])
    offsets = values - draw_center
    mahalanobis2 = np.einsum("ni,ij,nj->n", offsets, precision, offsets)

    return {
        "summary": summary,
        "names": names,
        "values": values,
        "center": draw_center,
        "precision": precision,
        "raw_precision": raw_precision,
        "bounded_covariance": bounded_covariance,
        "metric_kind": metric_kind,
        "mahalanobis2": mahalanobis2,
        "drawn": drawn,
    }


def write_nmodels_focused_table(
    u,  # project input paths and survey checks
    example,  # a key of u.NMODELS_FOCUSED_POINT_TABLES
    summary_path=None,  # Fisher summary JSON; None reads the pinned committed one
    output_dir=None,  # folder receiving the table; None writes into tests/
):
    """Draw and save the focused N-models table: 13 inner and 12 shell rows.

    The table is the input of the focused N-models check
    (test_ax99_nmodels_focused_<example>): 25 points that vary every
    sampled coordinate together near the fiducial. The region is the
    committed Fisher summary of write_nmodels_fisher_summary (names,
    center, conditional precision and prior bounds), pinned with its digest in
    u.NMODELS_FOCUSED_FISHER. The proposals are those of the shared
    draw_focused_rows with a Gaussian proposal built from the prior-bounded
    covariance,
    seed RANDOM_MODEL_SEED; a row must pass the example's prior (hard
    cuts included) and the project's amplitude cut NMODELS_AMPLITUDE_CUT.

    The table records which broad points were used. The reader checks
    the focused sample separately, using its parameter names, values
    and seed. These form the payload. Its expected fingerprint, called
    the pin, lives in u.NMODELS_FOCUSED_POINT_TABLES. A project with
    u.write_focused_pin saves the pin in its own file. Other projects
    keep the printed fingerprint in cocoa_test_utils.py.

    Arguments:
      u            = the project's cocoa_test_utils module.
      example      = a key of u.NMODELS_FOCUSED_POINT_TABLES.
      summary_path = a summary JSON (for a new Fisher calculation), or None for the
                     pinned committed summary.
      output_dir   = folder of the table and of its pin file (pins.json), for a dry run;
                     None writes the table into tests/ and the pin into the project's pin
                     file.

    Returns:
      the payload digest of the written table (str).

    Side effects:
      Replaces tests/<table name of u.NMODELS_FOCUSED_POINT_TABLES> (or
      the table in output_dir), writes its pin when the project has a
      pin file, and prints its old and new digests.

    Raises:
      ValueError when the committed summary differs from its pin, the
      summary names differ from the sampled parameters, a fixed value or
      the center differs from the example, or the draw cannot fill both
      groups.
    """
    import json
    from pathlib import Path

    import numpy as np

    from .common import (
        FOCUSED_INNER,
        FOCUSED_INNER_PROBABILITY,
        FOCUSED_OUTER_PROBABILITY,
        FOCUSED_SHELL,
        RANDOM_MODEL_SEED,
        cocoa_relative_path,
        focused_table_digest,
    )

    filename, pinned = u.NMODELS_FOCUSED_POINT_TABLES[example]
    tests = Path(u.TESTS_DIR)
    if summary_path is None:
        relative, expected = u.NMODELS_FOCUSED_FISHER[example]
        summary_path = Path(tests_path(u, relative))
        if u.sha256_of(summary_path) != expected:
            raise ValueError(
                f"{summary_path} differs from its pin in NMODELS_FOCUSED_FISHER.",
            )
    summary_path = Path(summary_path)
    # Steps 1-2: the shared draw (_focused_fisher_draw), 13 rows inside
    # the joint 68% region and 12 between 68% and 95%.
    seed = RANDOM_MODEL_SEED
    region = _focused_fisher_draw(
        u=u,
        example=example,
        summary_path=summary_path,
        seed=seed,
    )
    summary = region["summary"]
    names = region["names"]
    values = region["values"]
    draw_center = region["center"]
    precision = region["precision"]
    mahalanobis2 = region["mahalanobis2"]
    drawn = region["drawn"]

    # Step 3: save the table. The points depend on the summary and the
    # seed only; the summary provenance and the broad-input digests are
    # receipts (written for the reader, never compared).
    score_file = Path(tests_path(u, u.EXAMPLES[example]["nmodels_broad_scores"]))
    fixed_names = list(summary["fixed"])
    fixed_values = []
    for name in fixed_names:
        fixed_values.append(float(summary["fixed"][name]))
    record = {
        "names": np.array(names),
        "values": values,
        "center": draw_center,
        "fisher_precision": precision,
        "metric_kind": np.array(region["metric_kind"]),
        "raw_fisher_precision": region["raw_precision"],
        "fixed_names": np.array(fixed_names),
        "fixed_values": np.array(fixed_values),
        "inner": np.array(drawn["inner"], dtype=bool),
        "inner_probability": np.array(FOCUSED_INNER_PROBABILITY),
        "outer_probability": np.array(FOCUSED_OUTER_PROBABILITY),
        "inner_limit": np.array(drawn["inner_limit"]),
        "outer_limit": np.array(drawn["joint_95_limit"]),
        "mahalanobis2": mahalanobis2,
        "proposal_indices": np.array(drawn["proposal_indices"], dtype=np.int64),
        "proposals": np.array(drawn["proposals"], dtype=np.int64),
        "rejected_json": np.array(json.dumps(drawn["rejected"], sort_keys=True)),
        "seed": np.array(seed, dtype=np.int64),
        # paths relative to the Cocoa/ folder: the table names no folder
        # of the machine that wrote it; stable_path gives a run's copy
        # its committed name (both sides with symbolic links resolved)
        "summary_path": np.array(cocoa_relative_path(
            path=stable_path(summary_path),
            tests_dir=os.path.realpath(u.TESTS_DIR))),
        "summary_sha256": np.array(u.sha256_of(summary_path)),
        "fisher_path": np.array(summary["provenance"]["source"]),
        "fisher_sha256": np.array(summary["provenance"]["source_sha256"]),
        "broad_point_sha256": np.array(u.NMODELS_POINT_TABLES[example][1]),
        "broad_reference_sha256": np.array(u.sha256_of(nmodels_file(u, example))),
        "broad_scores_sha256": np.array(u.sha256_of(score_file)),
    }
    if region["bounded_covariance"] is not None:
        record["bounded_covariance"] = region["bounded_covariance"]
    path = Path(tests_output(u, filename))
    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        path = Path(output_dir) / filename
    old = focused_table_digest(path) if path.is_file() else "none"
    np.savez(path, **record)
    # the pin is the digest of the payload (names, values, seed), not of
    # the .npz bytes: the receipts above may change with the same points
    digest = focused_table_digest(path)
    print(
        f"Wrote {path}: {FOCUSED_INNER} inner and {FOCUSED_SHELL} shell rows "
        f"from {drawn['proposals']} proposals, rejections {drawn['rejected']}.\n"
        f"  old payload SHA-256 {old} (pinned {pinned})\n"
        f"  new payload SHA-256 {digest}",
        flush=True,
    )
    write_pin = getattr(u, "write_focused_pin", None)
    if write_pin is None:
        print("Pin the new digest in NMODELS_FOCUSED_POINT_TABLES of "
              "cocoa_test_utils.py.", flush=True)
    elif output_dir is None:
        write_pin(filename, digest)
    else:
        write_pin(filename, digest, path=str(Path(output_dir) / "pins.json"))
    return digest


# The seed of the focused draw of the native integration check: the base
# seed 137 of the random models plus 20000, so its proposals are
# independent of the N-models draw (137) and of the E5 draw (10137).
NATIVE_FOCUSED_SEED = 20137


def write_native_focused_table(
    u,  # project input paths and survey checks
    example,  # frozen LCDM example whose model the native check builds
    summary_path,  # its LCDM conditional Fisher summary JSON
    output,  # the .npz table to write
    seed=NATIVE_FOCUSED_SEED,  # seed of the Gaussian proposals
):
    """Draw and save the 25 focused points of the native integration check.

    The native check (projection_suites._focused_native_inputs with a
    table) evaluates the frozen LCDM example at these points. The region
    is the example's prior-bounded conditional Fisher Gaussian (w0 = -1 and wa = 0
    fixed; write_nmodels_fisher_summary): 13 rows inside its joint 68%
    region and 12 between 68% and 95%, every sampled coordinate of the
    example drawn together (_focused_fisher_draw: prior, hard cuts and
    amplitude cut of the example).

    The TATT coefficients the example fixes (u.TATT_POINT names outside
    the table) are saved as the NLA and TATT values of the frozen model
    (nla_extra_json, tatt_extra_json), as in the E5 focused tables; the
    reader requires the frozen model to fix them at these values.

    A project with TATT focused points (u.NATIVE_FOCUSED_TATT) gets a
    second set of 25 rows for its TATT variants, drawn with the same
    seed from the example's TATT Fisher summary (TATT coefficients
    free, tatt_current_info): tatt_names, tatt_values, tatt_center,
    tatt_fisher_precision, tatt_inner, tatt_mahalanobis2 and the
    summary's path and digest. Then no TATT coefficient is fixed
    (tatt_extra_json is empty). The reader draws these rows again from
    the pinned summary.

    Arguments:
      u            = the project's cocoa_test_utils module.
      example      = a key of u.EXAMPLES with a frozen configuration.
      summary_path = the summary JSON.
      output       = the table to write (.npz, written with fixed zip metadata,
                     save_npz_deterministic).
      seed         = integer seed of the proposals, saved in the table.

    Returns:
      the payload digest of the table (common.focused_table_digest), the
      pin of the table.

    Raises:
      ValueError when the summary does not describe the example, a TATT
      coefficient outside the table is not fixed by the frozen model, or
      the draw cannot fill both groups.
    """
    import json
    from pathlib import Path

    import numpy as np

    from .common import (
        FOCUSED_INNER,
        FOCUSED_SHELL,
        cocoa_relative_path,
        focused_table_digest,
        save_npz_deterministic,
    )

    summary_path = Path(summary_path)
    output = Path(output)

    # Step 1: the shared draw from the summary.
    region = _focused_fisher_draw(
        u=u,
        example=example,
        summary_path=summary_path,
        seed=seed,
    )
    names = region["names"]
    summary = region["summary"]

    # Step 2: the TATT coefficients outside the table, as the frozen
    # model fixes them under NLA (tatt False) and TATT (tatt True).
    tatt_focused = getattr(u, "NATIVE_FOCUSED_TATT", {}).get(example)
    extras = {}
    for tatt in (False, True):
        if tatt and tatt_focused is not None:
            # the TATT rows below carry every TATT coefficient
            extras[tatt] = {}
            continue
        info = u.load_frozen_info(example=example, tatt=tatt)
        values = {}
        for name in u.TATT_POINT:
            if name in names:
                continue
            parameter = info["params"].get(name)
            if (not isinstance(parameter, dict) or "prior" in parameter
                    or "value" not in parameter):
                raise ValueError(
                    f"{example}: {name} is neither in {summary_path} nor fixed "
                    "by the frozen configuration.")
            values[name] = float(parameter["value"])
        extras[tatt] = values

    # Step 3: the table. Its pin is the digest of the payload (names,
    # values, seed); the other arrays are the region and receipts.
    record = {
        "names": np.array(names),
        "values": region["values"],
        "seed": np.array(seed, dtype=np.int64),
        "example": np.array(example),
        "center": region["center"],
        "fisher_precision": region["precision"],
        "metric_kind": np.array(region["metric_kind"]),
        "raw_fisher_precision": region["raw_precision"],
        "fixed_names": np.array(list(summary["fixed"])),
        "fixed_values": np.array([float(value) for value in summary["fixed"].values()]),
        "inner": np.array(region["drawn"]["inner"], dtype=bool),
        "mahalanobis2": region["mahalanobis2"],
        "proposal_indices": np.array(region["drawn"]["proposal_indices"], dtype=np.int64),
        "proposals": np.array(region["drawn"]["proposals"], dtype=np.int64),
        "rejected_json": np.array(json.dumps(region["drawn"]["rejected"], sort_keys=True)),
        "nla_extra_json": np.array(json.dumps(extras[False], sort_keys=True)),
        "tatt_extra_json": np.array(json.dumps(extras[True], sort_keys=True)),
        # paths relative to the Cocoa/ folder (stable_path gives a run's
        # copy its committed name)
        "summary_path": np.array(cocoa_relative_path(
            path=stable_path(summary_path),
            tests_dir=os.path.realpath(u.TESTS_DIR))),
        "summary_sha256": np.array(u.sha256_of(summary_path)),
        "fisher_path": np.array(summary["provenance"]["source"]),
        "fisher_sha256": np.array(summary["provenance"]["source_sha256"]),
    }
    if region["bounded_covariance"] is not None:
        record["bounded_covariance"] = region["bounded_covariance"]
    if tatt_focused is not None:
        # Step 3b: the TATT rows, from the pinned TATT Fisher summary
        tatt_summary = Path(u.test_input(tatt_focused))
        if not tatt_summary.is_file() or u.sha256_of(tatt_summary) != u.focused_pin(tatt_focused):
            raise ValueError(
                f"{tatt_summary} is missing or differs from its pin; compute the TATT "
                "Fisher first (fisher_region.py compute --kind nmodels --model tatt).")
        tatt_region = _focused_fisher_draw(
            u=u,
            example=example,
            summary_path=tatt_summary,
            seed=seed,
            tatt=True,
        )
        record.update({
            "tatt_names": np.array(tatt_region["names"]),
            "tatt_values": tatt_region["values"],
            "tatt_center": tatt_region["center"],
            "tatt_fisher_precision": tatt_region["precision"],
            "tatt_metric_kind": np.array(tatt_region["metric_kind"]),
            "tatt_raw_fisher_precision": tatt_region["raw_precision"],
            "tatt_inner": np.array(tatt_region["drawn"]["inner"], dtype=bool),
            "tatt_mahalanobis2": tatt_region["mahalanobis2"],
            "tatt_proposal_indices": np.array(tatt_region["drawn"]["proposal_indices"],
                                              dtype=np.int64),
            "tatt_summary_path": np.array(cocoa_relative_path(
                path=stable_path(tatt_summary),
                tests_dir=os.path.realpath(u.TESTS_DIR))),
            "tatt_summary_sha256": np.array(u.sha256_of(tatt_summary)),
        })
        if tatt_region["bounded_covariance"] is not None:
            record["tatt_bounded_covariance"] = tatt_region["bounded_covariance"]
    old = focused_table_digest(output) if output.is_file() else "none"
    output.parent.mkdir(parents=True, exist_ok=True)
    save_npz_deterministic(path=output, arrays=record)
    digest = focused_table_digest(output)
    print(
        f"Wrote {output}: {FOCUSED_INNER} inner and {FOCUSED_SHELL} shell rows "
        f"of {example} from {region['drawn']['proposals']} proposals (seed {seed}), "
        f"rejections {region['drawn']['rejected']}.\n"
        f"  old payload SHA-256 {old}\n"
        f"  new payload SHA-256 {digest}",
        flush=True,
    )
    return digest


def nmodels_focused_points(
    u,  # project input paths and survey checks
    example,  # production likelihood evaluated at the focused points
):
    """Read the complete Fisher-region draws for this example.

    The original Fourier samples use one joint 95% region. Replay those
    with their own selection rule and whole-file checksum. A failed check
    never changes which sampling rule the project requests.

    The table (written by write_nmodels_focused_table) pins the
    draw metric, raw conditional Fisher precision, the original broad reference and the
    50 published scores. The reader checks the actual resolved prior,
    including correlated hard cuts, and the two groups of the focused
    sample: 13 rows inside the joint 68% Fisher region and 12 between
    the joint 68% and 95% regions. It then replays the draw with the
    shared draw_focused_rows: the accepted proposal numbers, the
    rejection counts and the group flags must match the table exactly,
    the rows to rounding.
    """
    import json

    import numpy as np
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    from cobaya.yaml import yaml_load_file

    from .common import (
        FOCUSED_INNER,
        FOCUSED_INNER_PROBABILITY,
        FOCUSED_OUTER_PROBABILITY,
        FOCUSED_REPLAY_RTOL,
        FOCUSED_SHELL,
        check_focused_groups,
        draw_focused_rows,
        focused_table_digest,
    )

    if getattr(u, "NMODELS_ARCHIVED_FOCUSED", False):
        from .fourier_scans import archived_focused_points

        info, center = nmodels_current_info(u=u, example=example)
        points, _ = archived_focused_points(
            u=u,
            example=example,
            info=info,
            center=center,
            replay=True,
        )
        # Every coordinate varies in a focused sample.
        return points, [False] * len(points)

    filename, digest = u.NMODELS_FOCUSED_POINT_TABLES[example]
    table = tests_path(u, filename)
    # the pin covers the payload (names, values, seed), not the receipts
    assert focused_table_digest(table) == digest, f"Changed focused input: {table}"
    info, center = nmodels_current_info(u=u, example=example)
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    count = FOCUSED_INNER + FOCUSED_SHELL
    with np.load(table, allow_pickle=False) as data:
        names = data["names"].tolist()
        values = data["values"]
        assert set(names) == set(prior.params) == set(center)
        assert len(names) == len(center) and (count, len(names)) == values.shape
        assert np.isfinite(values).all() and np.all(np.ptp(values, axis=0) > 0)
        evaluation_center = [center[n] for n in names]
        if "evaluation_center" in data or "benchmark_sha256" in data:
            # A separate diagnostic fiducial must match the published benchmark.
            np.testing.assert_array_equal(data["evaluation_center"], evaluation_center)
            # data["benchmark_sha256"] (raw yaml bytes) is a receipt; the
            # parsed overrides are compared with the center below
            benchmark = os.path.join(u.TESTS_DIR, "fisher_reference", "3x2pt", "benchmark.yaml")
            overrides = yaml_load_file(benchmark)["sampler"]["evaluate"]["override"]
            np.testing.assert_array_equal(data["center"], [overrides[n] for n in names])
        else:
            np.testing.assert_array_equal(data["center"], evaluation_center)
        for name, value in zip(data["fixed_names"], data["fixed_values"], strict=True):
            assert info["params"][name]["value"] == value
        draw_center = data["center"].copy()
        precision = data["fisher_precision"].copy()
        metric_kind = "raw_fisher_precision"
        if "metric_kind" in data.files:
            metric_kind = str(data["metric_kind"].item())
        if metric_kind == "prior_bounded_covariance":
            raw_precision = data["raw_fisher_precision"].copy()
            saved_bounded_covariance = data["bounded_covariance"].copy()
            if raw_precision.shape != precision.shape:
                raise ValueError(f"{table}: raw Fisher precision has the wrong shape.")
        elif metric_kind != "raw_fisher_precision":
            raise ValueError(f"{table}: unknown focused metric {metric_kind!r}.")
        inner = data["inner"].copy()
        seed = int(data["seed"])
        proposal_indices = data["proposal_indices"].tolist()
        rejected = json.loads(data["rejected_json"].item())
        assert FOCUSED_INNER_PROBABILITY == data["inner_probability"]
        assert FOCUSED_OUTER_PROBABILITY == data["outer_probability"]
        offsets = values - draw_center
        distances = np.einsum("ni,ij,nj->n", offsets, precision, offsets)
        np.testing.assert_allclose(distances, data["mahalanobis2"], rtol=1e-10)
        assert np.all(np.diff(data["proposal_indices"]) > 0)
        # broad_reference_sha256, broad_point_sha256 and broad_scores_sha256
        # are receipts: the focused draw depends on the Fisher matrix, the
        # center and the seed only, so a new broad reference never
        # invalidates the focused table

    # The two groups: 13 rows inside the joint 68% Fisher region and 12
    # between 68% and 95%, in the dimension of the table.
    check_focused_groups(
        radius2=distances,
        dimension=len(names),
        label=table,
        inner=inner,
    )

    # Replay the draw with the writer's function, proposal and checks.
    # A marked table uses the inverse bounded covariance. An unmarked
    # stored table retains its original conditional Fisher precision.
    order = [names.index(name) for name in prior.params]
    check_row = _nmodels_focused_check_row(
        prior=prior,
        order=order,
        names=names,
        center=center,
        limit=getattr(u, "NMODELS_AMPLITUDE_CUT", None),
    )
    if metric_kind == "prior_bounded_covariance":
        from pathlib import Path

        summary_path = Path(tests_path(u, u.NMODELS_FOCUSED_FISHER[example][0]))
        if u.sha256_of(summary_path) != u.NMODELS_FOCUSED_FISHER[example][1]:
            raise ValueError(f"{table}: bounded Fisher summary differs from its pin.")
        summary = json.loads(summary_path.read_text())
        np.testing.assert_array_equal(raw_precision, summary["precision"])
        lower_bounds = np.asarray([
            -np.inf if value is None else value for value in summary["lower"]
        ])
        upper_bounds = np.asarray([
            np.inf if value is None else value for value in summary["upper"]
        ])
        prior_bounds = prior.bounds()
        for index, name in enumerate(names):
            prior_position = list(prior.params).index(name)
            lower_bounds[index] = max(lower_bounds[index], prior_bounds[prior_position][0])
            upper_bounds[index] = min(upper_bounds[index], prior_bounds[prior_position][1])
        if summary.get("metric_kind", "raw_fisher_precision") == metric_kind:
            bounded_covariance = np.asarray(summary["bounded_covariance"])
        elif summary.get("metric_kind", "raw_fisher_precision") == "raw_fisher_precision":
            bounded_covariance = _bounded_native_covariance(
                info=info,
                names=names,
                center=draw_center,
                lower=lower_bounds,
                upper=upper_bounds,
                precision=raw_precision,
            )
        else:
            raise ValueError(f"{table}: bounded Fisher summary has another metric.")
        covariance_scale = np.sqrt(np.outer(
            np.diag(bounded_covariance), np.diag(bounded_covariance)
        ))
        np.testing.assert_allclose(
            saved_bounded_covariance / covariance_scale,
            bounded_covariance / covariance_scale,
            rtol=1.e-9,
            atol=1.e-10,
        )
        metric_scale = np.sqrt(np.outer(np.diag(precision), np.diag(precision)))
        np.testing.assert_allclose(
            precision / metric_scale,
            np.linalg.inv(bounded_covariance) / metric_scale,
            rtol=1.e-9,
            atol=1.e-10,
        )
        prior_check = check_row

        def check_row(row):
            """Check box bounds before the selected prior test."""
            if np.any(row < lower_bounds) or np.any(row > upper_bounds):
                return "bounds"
            return prior_check(row)
    drawn = draw_focused_rows(
        proposal={
            "kind": "gaussian",
            "center": draw_center,
            "root": np.linalg.cholesky(precision),
            "root_of": "precision",
        },
        check_row=check_row,
        seed=seed,
    )
    assert drawn["proposal_indices"] == proposal_indices, "Changed Fisher proposal."
    assert drawn["rejected"] == rejected, "Changed Fisher rejection counts."
    np.testing.assert_array_equal(drawn["inner"], inner)
    # Different BLAS implementations round the Cholesky factor and the
    # triangular solve differently (~1e-14); the walk above is exact.
    # Always evaluate the published cosmological coordinates.
    np.testing.assert_allclose(drawn["rows"], values, rtol=FOCUSED_REPLAY_RTOL, atol=0)
    points = []
    for row in values:
        # dict(zip(...)) pairs the i-th name with the i-th value
        points.append(dict(zip(names, row, strict=True)))
    return points, [False] * len(points)


def _check_focused_distances(
    distances,  # prediction distances in the order of the focused draws
    limit,  # maximum allowed prediction distance, strictly excluded
):
    """Identify all Fisher-region rows that miss the accuracy requirement."""
    failures = []
    for row, distance in enumerate(distances, start=1):
        if not 0.0 <= distance < limit:
            failures.append(row)
    if failures:
        raise AssertionError(f"Focused rows outside [0, {limit}): {failures}")


def nmodels_draw(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.EXAMPLES
):
    """Return the fixed N-random-models points of one example.

    Projects with a pinned input table use its recorded sample coordinates.
    Other projects sample their resolved Cobaya prior or use the recorded
    stress design with held parameters. The test and reference
    generator share this function.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = a key of u.EXAMPLES.

    Returns:
      (points, held), sampled parameter dictionaries and hold flags.
    """
    # An approved saved table takes priority over a new draw to keep random-model
    # comparisons reproducible.
    table = getattr(u, "NMODELS_POINT_TABLES", {}).get(example)
    if table is not None:
        filename, expected_hash = table
        info, fiducial = nmodels_current_info(u=u, example=example)
        return _nmodels_table_points(
            path=tests_path(u, filename),
            expected_hash=expected_hash,
            info=info,
            fiducial=fiducial,
            hold=getattr(u, "NMODELS_HOLD", None),
            amplitude_cut=getattr(u, "NMODELS_AMPLITUDE_CUT", None),
        )
    if getattr(
        u,
        "NMODELS_CURRENT_PRIOR",
        False,
    ):
        from .common import draw_nmodels_prior_rows

        info, _ = nmodels_current_info(u=u, example=example)
        names, values = draw_nmodels_prior_rows(info=info)
        points = [
            dict(zip(
                names,
                row,
                strict=True,
            ))
            for row in values
        ]
        return points, [False] * len(points)
    return u.nmodels_points(
        example,
        box_overrides=getattr(
            u,
            "NMODELS_BOX",
            None,
        ),
        hold=getattr(
            u,
            "NMODELS_HOLD",
            None,
        ),
        amplitude_cut=getattr(
            u,
            "NMODELS_AMPLITUDE_CUT",
            None,
        ),
    )


def nmodels_vectors(
    u,  # the project's cocoa_test_utils module
    example,  # a key of u.EXAMPLES
    points,  # the {sampled name: value} points
    high_accuracy,  # True builds the model with the project's pushed accuracy settings
    expected_precision=None,  # saved masked inverse covariance
):
    """Return the masked theory vector of every point, from one model.

    One cobaya model is built for the whole list and each point costs
    one evaluation. The compiled interface holds one model at a time,
    so the default and the high-accuracy vectors come from two
    separate calls, never from two live models.

    Arguments:
      u                  = the project's cocoa_test_utils module.
      example            = a key of u.EXAMPLES.
      points             = the {sampled name: value} points.
      high_accuracy      = True builds the model with the project's pushed accuracy
                           settings, False with ordinary settings.
      expected_precision = saved masked inverse covariance. The current-prior replay
                           checks this before calculating any vectors.

    Returns:
      (vectors, inv_cov): a (len(points), n) float64 array of masked
      theory vectors, and the (n, n) masked inverse covariance of the
      frozen data set.

    Raises:
      AssertionError when a point and the model disagree on the
      sampled parameters (the likelihood or theory code changed its
      parameters since the freeze).
    """
    # All vectors must use the same masked inverse covariance; otherwise their distances
    # are incomparable.
    from contextlib import chdir, nullcontext
    import time

    import numpy as np

    ci = _interface(u)
    masked_vector = _masked_vector_fn(u, ci)
    current = getattr(
        u,
        "NMODELS_CURRENT_PRIOR",
        False,
    )
    if current:
        info, _ = nmodels_current_info(
            u=u,
            example=example,
            high_accuracy=high_accuracy,
        )
        where = chdir(os.environ["ROOTDIR"])
    else:
        info = u.load_frozen_info(
            example,
            tatt=False,
            high_accuracy=high_accuracy,
        )
        where = nullcontext()
    if high_accuracy:
        label = "high-accuracy"
    else:
        label = "default-settings"
    print(f"  building the {label} model of {example} ...", flush=True)
    start = time.time()
    # One model evaluates the full ordered point bank with a single covariance metric.
    with where, u.make_model(info) as model:
        print(f"  built in {time.time() - start:.0f} s", flush=True)
        inv_cov = np.array(ci.get_inv_cov_masked(), dtype="float64")
        if expected_precision is not None:
            np.testing.assert_allclose(
                inv_cov,
                expected_precision,
                rtol=1e-10,
                atol=1e-12,
            )
        if current:
            like_name = u.EXAMPLES[example]["likelihood"]
            like = model.likelihood[like_name]
            options = info["likelihood"][like_name]
            effective = {}
            for name in u.HIGH_ACCURACY_LIKELIHOOD:
                effective[name] = getattr(like, name)
                assert effective[name] == options[name], (
                    example,
                    name,
                    effective[name],
                )
            print(f"  native controls {effective}", flush=True)
        sampled = set(model.parameterization.sampled_params())
        vectors = []
        for index, point in enumerate(points):
            if sampled != set(point):
                raise AssertionError(
                    "sampled-parameter set differs from the saved point:\n"
                    f"  new: {sorted(sampled - set(point))}\n"
                    f"  gone: {sorted(set(point) - sampled)}",
                )
            start = time.time()
            u.evaluate_chi2(model, point)
            vector = np.array(masked_vector(), dtype="float64")
            if vector.shape != (len(inv_cov),) or not np.isfinite(vector).all():
                raise ValueError(
                    f"{example} model {index + 1} returned an invalid vector.",
                )
            vectors.append(vector)
            if current and 0 == index:
                from ctypes import CDLL

                from threadpoolctl import threadpool_info

                _, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
                params = transfer.Params
                requested = info["theory"]["camb"]["extra_args"]
                boost = params.Accuracy.AccuracyBoost
                angular = params.Accuracy.lAccuracyBoost
                spacing = params.Transfer.k_per_logint
                assert boost == requested["AccuracyBoost"]
                assert angular == requested["lAccuracyBoost"], (
                    f"{example}: CAMB applied lAccuracyBoost={angular:g}; "
                    f"requested {requested['lAccuracyBoost']:g}."
                )
                assert spacing == requested["k_per_logint"]
                assert params.Transfer.kmax >= requested["kmax"]
                print(
                    f"  CAMB boost={boost:g}, lAccuracyBoost={angular:g}, "
                    f"k_per_logint={spacing}, "
                    f"requested/effective kmax={requested['kmax']:g}/"
                    f"{params.Transfer.kmax:g}",
                    flush=True,
                )
                native_threads = omp_max_threads(CDLL(ci.__file__))
                blas = {
                    pool["num_threads"]
                    for pool in threadpool_info()
                    if "blas" == pool["user_api"]
                }
                print(
                    f"  native OpenMP={native_threads}, BLAS={sorted(blas)}",
                    flush=True,
                )
                expected_threads = int(os.environ["OMP_NUM_THREADS"])
                assert native_threads == expected_threads and blas == {1}, (
                    f"{example}: measured OpenMP={native_threads}, BLAS={sorted(blas)}. "
                    f"Expected OpenMP={expected_threads} and BLAS=[1]."
                )
            print(
                f"  model {index + 1}/{len(points)}: {label} vector "
                f"({time.time() - start:.1f} s)",
                flush=True,
            )
    return np.array(vectors), inv_cov


def _nmodels_figure_dir():
    """Return the folder the N-random-models figure is written into.

    COCOA_ACCURACY_NMODELS_FIGURES names it. Unset, the figure goes
    into the system temporary folder, so an ordinary test run changes
    no project file. The check calls this before evaluating any model,
    so a wrong folder fails in seconds, not after minutes of models.

    Returns:
      the folder path.

    Raises:
      AssertionError when the named folder does not exist.
    """
    import tempfile

    figure_dir = os.environ.get("COCOA_ACCURACY_NMODELS_FIGURES", "")
    if "" == figure_dir:
        return tempfile.gettempdir()
    if not os.path.isdir(figure_dir):
        raise AssertionError(
            f"COCOA_ACCURACY_NMODELS_FIGURES={figure_dir!r} is not an "
            "existing folder: create it, or unset the variable to write "
            "the figure into the system temporary folder",
        )
    return figure_dir


def _nmodels_figure(
    u,  # the project's cocoa_test_utils module
    example,  # configuration key in the project examples
    points,  # the drawn points, one {name: value} dict per model
    deltas,  # the per-model delta chi2, in the same order
    figure_dir,  # the folder of _nmodels_figure_dir
    seed,  # the seed base of the points
    limit,  # the delta chi2 of the dashed line
    held=None,  # flags for points with selected parameters held fixed
    focused=None,  # flags for the additional full-coordinate Fisher draws
    case=None,  # None, or the check's label of the example
    fiducial=None,  # saved center for a redraw without resolving a model configuration
):
    """Draw the N-random-models figure of one example; return its path.

    The file name carries the example and the seed base, so the figure
    names how to redraw its points. matplotlib is imported here, inside
    the call, so importing the suites never loads it.

    Arguments:
      u          = the project's cocoa_test_utils module.
      example    = the key of u.EXAMPLES the models were drawn for.
      points     = the drawn points, one {name: value} dict per model.
      deltas     = the per-model delta chi2, in the same order.
      held       = None, or one bool per model: True for a model that kept the hold list
                   at the frozen point.
      focused    = optional flags for the additional Fisher-region points.
      fiducial   = saved parameter center, or None to read the configuration.

      seed       = the seed base of the points.
      limit      = the delta chi2 of the dashed line.
      case       = None, or the check's label of the example (for instance "example4
                   (Delta z = 0.2, NLA)"); with the project name, the number of models
                   and the seed base it titles the figure.

      figure_dir = the folder of _nmodels_figure_dir.

    Returns:
      the PNG path, or the score record's path when the project draws
      no broad-only figure (NMODELS_BROAD_FIGURE = False).
    """
    import matplotlib
    import numpy as np

    from . import figures

    prefix = "accuracy_nmodels" if focused is None else "accuracy_nmodels75"
    path = os.path.join(figure_dir, f"{prefix}_{example}_seed{seed}.png")
    # A project whose 75-point figure (broad and focused draws) contains
    # the broad-only figure sets NMODELS_BROAD_FIGURE = False: the broad
    # check then writes its score record but no PNG.
    draw = focused is not None or getattr(u, "NMODELS_BROAD_FIGURE", True)
    if case is None:
        case = example
    color_ceiling = figures.NMODELS_COLOR_CEILING
    color_floor = None
    extend = "max"
    data_path = None
    current = getattr(
        u,
        "NMODELS_CURRENT_PRIOR",
        False,
    )
    if current:
        if fiducial is None:
            _, fiducial = nmodels_current_info(u=u, example=example)
        label = case
    else:
        if fiducial is None:
            fiducial = u.load_frozen_point(example)
        project = os.path.basename(os.path.dirname(u.TESTS_DIR))
        label = (f"{project}, {case.replace('Delta z', 'Δz')}: "
                 f"{len(points)} models, seed base {seed}")
    fisher_panel = None
    contour = "nmodels_fisher" if focused is None else "nmodels_focused_fisher"
    reference = u.EXAMPLES[example].get(contour)
    # The table owns the draw covariance even when the input summary
    # predates the bounded integration. Use it for both plotted planes.
    table_ref = getattr(u, "NMODELS_FOCUSED_POINT_TABLES", {}).get(example)
    bounded_table = None
    if focused is not None and table_ref is not None:
        table_path = tests_path(u, table_ref[0])
        with np.load(table_path, allow_pickle=False) as table:
            if "bounded_covariance" in table.files:
                bounded_table = table_path
    if bounded_table is not None:
        fisher_panel = figures.summary_ellipses(
            path=bounded_table,
            pair=("omegam", "As_1e9"),
        )
    elif reference is not None:
        fisher_panel = figures.saved_nmodels_fisher_panel(
            path=tests_path(u, reference),
        )
    # the intrinsic-alignment panel: the project's NMODELS_IA_PAIR, labeled
    # with the latex of its params yamls, with the ellipses of the
    # focused N-models Fisher summary when it is committed
    ia_pair = getattr(u, "NMODELS_IA_PAIR", None)
    ia_labels = {}
    ia_panel = None
    if ia_pair is not None and fisher_panel is not None:
        from cobaya.yaml import yaml_load_file

        project_dir = os.path.dirname(u.TESTS_DIR)
        likelihood_dir = os.path.join(project_dir, "likelihood")
        for name in sorted(os.listdir(likelihood_dir)):
            if name.startswith("params_") and name.endswith(".yaml"):
                blocks = yaml_load_file(os.path.join(likelihood_dir, name)) or {}
                for parameter in ia_pair:
                    block = blocks.get(parameter)
                    if isinstance(block, dict) and "latex" in block:
                        ia_labels[parameter] = "$" + block["latex"] + "$"
        summary = getattr(u, "NMODELS_FOCUSED_FISHER", {}).get(example)
        if bounded_table is not None:
            ia_panel = figures.summary_ellipses(
                path=bounded_table,
                pair=tuple(ia_pair),
            )
        elif summary is not None and os.path.isfile(tests_path(u, summary[0])):
            ia_panel = figures.summary_ellipses(
                path=tests_path(u, summary[0]),
                pair=tuple(ia_pair),
            )
    if current or fisher_panel is not None:
        # the shared delta chi2 color scale, arrows at both ends
        color_floor, color_ceiling = figures.DELTA_CHI2_COLOR_RANGE
        extend = "both"
        data_path = os.path.splitext(path)[0] + ".txt"
    if not draw and data_path is None:
        raise ValueError(
            "NMODELS_BROAD_FIGURE = False writes only the score record, and this "
            "example has none (no committed nmodels_fisher contour and no "
            "NMODELS_CURRENT_PRIOR)")
    # the score record lists every CosmoLike and CAMB setting of the
    # ordinary and of the pushed prediction, class defaults included
    data_header = None
    if data_path is not None:
        data_header = _nmodels_settings_lines(
            u=u,
            example=example,
            current=current,
        )
    with matplotlib.rc_context():
        if current:
            # Match the other current survey figures without changing the legacy style.
            set_figure_style()
        figures.random_models_triangle(
            points=points,
            deltas=deltas,
            fiducial=fiducial,
            path=path if draw else None,
            limit=limit,
            held=held,
            label=label,
            colorbarlabel=r"$\Delta\chi^2$",
            color_ceiling=color_ceiling,
            color_floor=color_floor,
            colorbar_extend=extend,
            ia_pair=ia_pair,
            ia_labels=ia_labels,
            ia_panel=ia_panel,
            data_path=data_path,
            fisher_panel=fisher_panel,
            focused=focused,
            data_header=data_header,
        )
    if not draw:
        return data_path
    return path


def _nmodels_settings_lines(
    u,  # the project's cocoa_test_utils module
    example,  # configuration key in the project examples
    current,  # True: NMODELS_CURRENT_PRIOR (the evaluation yaml); False: frozen
):
    """Return the settings lines of the N-models score record.

    The ordinary prediction is the example as its samplers run it; the
    pushed prediction adds the high-accuracy settings. Both come from
    the same functions the check evaluates (nmodels_current_info, or the
    frozen configuration), resolved, so a class default appears with its
    value. Records only: no number of the check depends on these lines.

    Arguments:
      u       = the project's cocoa_test_utils module.
      example = the key of u.EXAMPLES.
      current = whether the check reads the current evaluation yaml.

    Returns:
      list of text lines, "ordinary setting ..." then "pushed setting ...".
    """
    # Ordinary and pushed settings are printed side by side to identify which accuracy
    # changed between vectors.
    from .baseline_yamls import settings_lines

    likelihood_name = u.EXAMPLES[example]["likelihood"]
    lines = []
    for label, high_accuracy in (("ordinary", False), ("pushed", True)):
        if current:
            info, _ = nmodels_current_info(
                u=u,
                example=example,
                high_accuracy=high_accuracy,
            )
        else:
            info = u.load_frozen_info(
                example,
                tatt=False,
                high_accuracy=high_accuracy,
            )
        for line in settings_lines(info=info, likelihood_name=likelihood_name):
            lines.append(label + " " + line)
    return lines
