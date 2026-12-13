"""Matter emulator prior checks, reference predictions and checkpoint records."""

import os
from contextlib import contextmanager
from dataclasses import dataclass

from .common import (
    FOCUSED_INNER,
    FOCUSED_SHELL,
    check_reference_focused_table,
    sha256_of,
    _emulator_baryon_density_allowed,
    _emulator_baryon_sample_mask,
)
from .fisher import (
    FISHER_NOISE_FRACTION,
    _fisher_point_assignments,
    _noise_screen_selection,
    _save_fisher_points,
    compute_matter_emulator_fisher,
    _fom_screen_stages,
    _top_accuracy_controls,
    _read_fom_target_shifts,
    _fom_accuracy_table,
    compare_matter_emulator_fisher_accuracy,
    sample_matter_emulator_fisher,
    _matter_emulator_plot_names,
    _matter_emulator_plot_columns,
    _matter_emulator_contours,
    plot_matter_emulator_fisher,
)


def check_emul2_providers(model):
    """Inspect the theory objects and observable assignments in a built EMUL2 model.

    Use before and after a likelihood evaluation. The matter emulator can lazily
    build its own CAMB model even when Cobaya lists no top-level CAMB theory.
    A cold spectrum obtained from its Eisenstein–Hu transfer ratio is supported.
    The five installed theory classes below cover the audited LSST examples. An
    additional backend (such as a baryon emulator) or observable needs a
    separate source review. Only requested and directly supplied products appear
    in the returned mapping.

    Return the resolved mapping of observables to theory names or model inputs.
    Raise ValueError for an unexpected theory, missing supplier or CAMB route.
    """
    from cobaya.component import get_component_class

    products = {
        "emulmps": (
            "Pk_interpolator",
            "Pk_grid",
            "sigma8",
            "sigma8_z",
            "sigma8_cb_z",
            "sigma8_theta_cb_z",
        ),
        "emulbaosn": (
            "comoving_radial_distance",
            "angular_diameter_distance",
            "Hubble",
            "luminosity_distance",
            "angular_diameter_distance_2",
        ),
        "emulrdrag": ("rdrag",),
        "emultheta": (
            "H0",
            "omegam",
            "omegab",
        ),
        "emulcmb": ("Cl",),
    }
    for name, theory in model.theory.items():
        if name not in products or type(theory) is not get_component_class(
            name=name,
            kind="theory",
            allow_external=False,
        ):
            identity = f"{type(theory).__module__}.{type(theory).__name__}"
            raise ValueError(f"Unaudited EMUL2 theory {name}: {identity}")
    matter = model.theory.get("emulmps")
    if matter is None:
        raise ValueError("EMUL2 requires a matter-power emulator.")
    if ("emul" != matter.lin_source or "emul" != matter.boost_source
            or matter._use_camb or matter._camb_model is not None):
        raise ValueError(
            "The matter emulator uses a CAMB power source or nested CAMB model."
        )
    if matter._need_cold_power and "eisenstein_hu" != matter.cold_power:
        raise ValueError(
            "The cold matter spectrum requires the Eisenstein–Hu transfer ratio."
        )

    # Cobaya routes requested quantities through the Provider. Some scalar outputs
    # only appear on the theory's output_params when no other component requests them.
    providers = model.provider.requirement_providers
    resolved = {}
    for name, quantities in products.items():
        theory = model.theory.get(name)
        for quantity in quantities:
            if quantity in providers:
                if theory is None or providers[quantity] is not theory:
                    raise ValueError(f"Expected {name} to supply {quantity}.")
                resolved[quantity] = name
            elif quantity in model.parameterization.input_params():
                if "emultheta" != name:
                    raise ValueError(f"{quantity} is a model input; expected {name}.")
                resolved[quantity] = "input"
            elif quantity in model.output_params:
                if theory is None or quantity not in theory.output_params:
                    raise ValueError(f"Expected derived {quantity} from {name}.")
                resolved[quantity] = name
    for quantity in providers:
        if quantity not in resolved:
            raise ValueError(f"Unaudited EMUL2 observable {quantity}.")
    for quantity in (
        "Pk_interpolator",
        "comoving_radial_distance",
        "H0",
    ):
        if quantity not in resolved:
            raise ValueError(f"The EMUL2 model is missing its supplier of {quantity}.")
    return resolved


def _write_matter_emulator_json(
    path,  # destination JSON path
    value,  # numerical results to serialize
):
    import json
    path.write_text(json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n")


def _reference_table_names(
    broad_count,  # number of prior draws in this calibration
    focused_count,  # number of bounded Fisher draws
):
    """Name the saved tables consumed by the corresponding benchmark drivers."""
    # Projects using the 50/25 benchmark read this pair in their E5 drivers.
    if (50, 25) == (broad_count, focused_count):
        return "prior_50.txt", "focused_25.txt"
    return f"prior_{broad_count}_joint.txt", f"focused_{focused_count}_joint.txt"


def freeze_matter_emulator_reference(
    output,  # directory containing the computed reference outputs
    destination,  # directory receiving the frozen reference files
    broad,  # sample points drawn across the prior
    focused,  # sample points drawn near the Fisher contours
    include_contours=True,  # include the Fisher contours in the saved reference
    point_tables=None,  # saved cosmological sample tables
    pairs=None,  # --pairs text that adds columns to the saved contour panels
):
    """Copy compact Gaussian Fisher evidence from a completed CAMB calibration.

    broad is the joint prior table and focused the joint table that
    draw_matter_emulator_focused_points drew from this calibration's
    bounded Fisher samples. point_tables, when given, is the record of how
    both were drawn ({table name: text}); reference.json keeps it.
    pairs (the --pairs text of figures.resolve_pairs; None = the default
    planes) adds the columns of its planes to the standard contour
    panels (fisher._matter_emulator_plot_columns).
    """
    import shutil
    from pathlib import Path
    import numpy as np
    from cobaya.yaml import yaml_load_file

    output = Path(output)
    destination = Path(destination)
    fisher_dir = output / "fisher"
    sample_path = fisher_dir / "bounded_samples.npz"
    with np.load(fisher_dir / "fisher.npz") as record, np.load(sample_path) as samples:
        single_step = "fisher" in record.files
        if not bool(samples["sampling_valid"]):
            raise ValueError("The saved bounded Fisher contour is unresolved.")
        if single_step:
            gate = (fisher_dir
                / "refined_accuracy/selected_noise_definition.txt").read_text()
            shift_path = fisher_dir / "refined_accuracy/estimated_fom_shift.txt"
            saved_shift = np.loadtxt(shift_path)
            shift = float(saved_shift)
            max_change = abs(shift)
            quality = "approximate" if include_contours else "unreliable"
            quality_note = (
                f"Saved Fisher reference {quality}, estimated FoM shift {max_change:.2%}."
            )
        else:
            status_path = fisher_dir / "fom_convergence_status.txt"
            status_lines = status_path.read_text().splitlines()
            gate = status_lines[0]
            compared = np.loadtxt(fisher_dir / "fom_convergence.txt", ndmin=2)
            max_change = float(np.max(np.abs(compared[:, 2])))
            if "passed=True" in gate:
                quality = "converged"
            elif include_contours:
                quality = "approximate"
            else:
                quality = "unreliable"
            quality_note = (
                f"Saved Fisher reference {quality}, maximum FoM shift {max_change:.2%}."
            )
        if not np.isfinite(max_change):
            raise ValueError("The saved FoM diagnostics are nonfinite.")
        if not include_contours:
            quality_note += " Contour omitted."
        names = record["names"].tolist()
        covariance_weights = samples["weights"]
        positive = 0 < covariance_weights
        values = samples["values"][positive]
        normalized = covariance_weights[positive] / covariance_weights[positive].sum()
        centered = values - normalized @ values
        bounded_covariance = centered.T @ (normalized[:, None] * centered)
        result = {
            "quality": quality,
            "quality_note": quality_note,
            "names": names,
            "center": record["center"].tolist(),
            "lower": [float(x) if np.isfinite(x) else None for x in record["lower"]],
            "upper": [float(x) if np.isfinite(x) else None for x in record["upper"]],
            "gaussian_width": [
                float(w) if np.isfinite(w) else None
                for w in record["gaussian_width"]
            ],
            "steps": record["steps"].tolist(),
            "rows": record["rows"].tolist(),
            "max_fom_change": max_change,
            "accuracy_checks": gate,
            "point_tables": point_tables,
            # what check_reference_physics compares with the standard
            "physics": _configuration_physics(
                yaml_load_file(str(output / "source.yaml"))),
        }
        figures = None
        if include_contours:
            with Path(broad).open() as table:
                point_names = table.readline().lstrip("#").split()
            plot_names = _matter_emulator_plot_columns(
                fisher_names=names,
                point_names=point_names,
                pairs=pairs,
            )
            figures = _matter_emulator_contours(samples, plot_names)
            figures["quality_note"] = quality_note
        destination.mkdir(parents=True, exist_ok=True)
        matrices = {"bounded_covariance": bounded_covariance}
        for key in (("fisher",) if single_step else ("fisher_fine", "fisher_coarse")):
            matrices[key] = record[key]
        for key, matrix in matrices.items():
            np.savetxt(
                destination / f"{key}.txt",
                matrix,
                header=" ".join(names),
                fmt="%.17g",
            )
    counts = []
    for path in (broad, focused):
        with Path(path).open() as stream:
            count = sum(
                1 for line in stream if line.strip() and not line.startswith("#")
            )
            counts.append(count)
    filenames = _reference_table_names(broad_count=counts[0], focused_count=counts[1])
    for path, filename in zip((broad, focused), filenames, strict=True):
        target = destination / filename
        if Path(path).resolve() != target.resolve():
            shutil.copyfile(path, target)
    for name in (
        "focused_definition.txt",
        "focused_selection.json",
        "numerical_settings.txt",
        "noise_definition.txt",
        "noise_h.txt",
        "noise_half_h.txt",
        "fom_convergence.txt",
        "sampling_checks.txt",
        "coarse_sampling_checks.txt",
    ):
        candidate = fisher_dir / name
        if candidate.is_file():
            shutil.copyfile(candidate, destination / name)
    for directory in fisher_dir.glob("*_accuracy"):
        for name in (
            "numerical_settings.txt",
            "selected_noise_definition.txt",
            "selected_noise_h.txt",
            "estimated_fom_shift.txt",
        ):
            settings = directory / name
            if settings.is_file():
                shutil.copyfile(settings, destination / f"{directory.name}_{name}")
    if figures is not None:
        _write_matter_emulator_json(destination / "contours.json", figures)
    shutil.copyfile(output / "source.yaml", destination / "benchmark.yaml")
    _write_matter_emulator_json(destination / "reference.json", result)


def _load_matter_emulator_reference(directory):
    """Load the chosen benchmark's previously calculated plot geometry."""
    import json
    from pathlib import Path

    directory = Path(directory)
    result = json.loads((directory / "reference.json").read_text())
    result["contours"] = None
    # The saved geometry locates the focused comparison region even when
    # its FoM is approximate. Keep the quality note visible, not a gate.
    geometry = directory / "contours.json"
    if geometry.is_file():
        result["contours"] = json.loads(geometry.read_text())
    return result


# The one-parameter support caps of the EMUL2 examples (their emulator_*
# priors) that a benchmark may carry: {prior name: (expression, parameter,
# side of the box it bounds, bound)}. Each cap includes its bound.
EMULATOR_BOX_CAPS = {
    "emulator_ns_cap": (
        "lambda ns: 0.0 if ns <= 1.0625 else -np.inf",
        "ns",
        "upper",
        1.0625,
    ),
    "emulator_w_cap": (
        "lambda w: 0.0 if w >= -1.35 else -np.inf",
        "w",
        "lower",
        -1.35,
    ),
    "emulator_w0pwa_cap": (
        "lambda w0pwa: 0.0 if w0pwa <= -0.7 else -np.inf",
        "w0pwa",
        "upper",
        -0.7,
    ),
}


# Top-level keys a benchmark yaml may add for the Fisher route; Cobaya
# has no such blocks, so _matter_emulator_configuration removes them
# before any model reads the configuration:
#   fisher_steps = {parameter name: absolute finite-difference step};
#   fom_pairs    = FoM target pairs in the --pairs text form
#                  (figures.resolve_pairs), for example "omegam:As_1e9,w:wa".
FISHER_YAML_KEYS = (
    "fisher_steps",
    "fom_pairs",
)


def fisher_yaml_options(
    source,  # path of a benchmark or evaluate yaml
):
    """Return the Fisher options a yaml declares (FISHER_YAML_KEYS).

    Arguments:
      source = path of the yaml.

    Returns:
      {key: value} of the FISHER_YAML_KEYS the yaml writes; an absent
      key is not listed, so the caller keeps its own default.

    Raises:
      ValueError when fisher_steps is not a mapping of names to positive
      numbers or fom_pairs is not a text.
    """
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(source))
    options = {}
    if "fisher_steps" in info:
        steps = info["fisher_steps"]
        if not isinstance(steps, dict):
            raise ValueError(
                f"{source}: fisher_steps = {steps!r}; write a mapping "
                "{parameter name: absolute step}.",
            )
        for name, step in steps.items():
            if isinstance(step, bool) or not isinstance(step, (int, float)) or 0 >= step:
                raise ValueError(
                    f"{source}: fisher_steps {name} = {step!r}; a step is a "
                    "positive number.",
                )
        options["fisher_steps"] = dict(steps)
    if "fom_pairs" in info:
        if not isinstance(info["fom_pairs"], str):
            raise ValueError(
                f"{source}: fom_pairs = {info['fom_pairs']!r}; write the pairs "
                "as text, for example \"omegam:As_1e9,w:wa\".",
            )
        options["fom_pairs"] = info["fom_pairs"]
    return options


def _matter_emulator_configuration(source):
    """Read the evaluate YAML and apply the fixed benchmark's cosmology cuts.

    The test box: every bound below applies only to a parameter the yaml
    names (10^9 A_s, H0, Omega_m, ns; today's equation of state w0,
    called w by CAMB, takes CAMB's value -1 when the yaml has none).
    The bound w0 + wa < -0.4 needs the sum coordinate of CPL: w0pwa
    when the yaml samples it, else w with a fixed wa. A yaml that writes
    wa in another form (another w(z) model) has no such coordinate; it
    is accepted without that bound unless it declares an EMUL2 support
    cap (EMULATOR_BOX_CAPS), since the EMUL2 comparison needs an
    explicit support adapter for a model it was not trained on.

    Arguments:
      source = path of the benchmark yaml.

    Returns:
      (info, base_point, test_bounds, fixed_baryon_coordinates, w_today):
      the Cobaya input without sampler, output and FISHER_YAML_KEYS; the
      evaluate override; {name: (lower, upper)} of the test box; the
      fixed omegab and H0 values; the name of today's equation of state.

    Raises:
      ValueError for an unknown cap expression, a fiducial outside the
      box, an empty prior, omegabh2 >= 0.035, more than one likelihood,
      or a non-CPL wa together with an EMUL2 support cap.
    """
    import numpy as np
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(str(source))
    for key in FISHER_YAML_KEYS:
        info.pop(key, None)
    base_point = dict(info["sampler"]["evaluate"]["override"])
    base_point.pop("mnu", None)
    info.pop("sampler")
    info.pop("output", None)
    info["params"]["mnu"] = {"value": 0.06}
    priors = info.get("prior", {})
    if "emulator_omegabh2_cap" in priors:
        # The comparison and bounded sampler enforce this same joint cut.
        # Keep the likelihood smooth across the boundary for the Fisher stencils.
        expression = "lambda omegab, H0: 0.0 if omegab*(H0/100)**2 < 0.035 else -np.inf"
        if priors["emulator_omegabh2_cap"] != expression:
            raise ValueError(
                "Unknown emulator_omegabh2_cap expression in the comparison YAML.",
            )
        del priors["emulator_omegabh2_cap"]
    # The one-parameter support caps of the EMUL2 examples: each bounds
    # one coordinate, so it becomes an exact edge of the test box below
    # (the Fisher matrix, its bounded samples and every draw then respect
    # it) instead of an external prior.
    box_caps = {}
    for name, (
        expression,
        parameter,
        side,
        value,
    ) in EMULATOR_BOX_CAPS.items():
        if name not in priors:
            continue
        if priors[name] != expression:
            raise ValueError(
                f"Unknown {name} expression {priors[name]!r} in the "
                f"comparison YAML; expected {expression!r}.",
            )
        del priors[name]
        box_caps[parameter] = (side, value)
    if "prior" in info and not priors:
        del info["prior"]
    # Intersect the example's priors before constructing either theory
    # or Fisher. In CPL, CAMB's w is today's w0; w0pwa has its own prior.
    # Move open endpoints inward by one representable float so that a
    # bounded Fisher draw and an explicitly supplied point obey the same cut.
    w_today = "w0" if "w0" in info["params"] else "w"
    # the box, in this order; a bound enters only for a name the yaml has
    box = {
        "As_1e9": (float(np.nextafter(1.0, np.inf)), 3.5),
        "H0": (-np.inf, float(np.nextafter(85.0, -np.inf))),
        "omegam": (
            float(np.nextafter(0.2, np.inf)),
            float(np.nextafter(0.475, -np.inf)),
        ),
        "ns": (0.89, 1.04),
    }
    test_bounds = {
        w_today: (float(np.nextafter(-2.0, np.inf)), np.inf),
    }
    for name, bounds in box.items():
        if name in info["params"]:
            test_bounds[name] = bounds
    camb_extra = (info.get("theory", {}).get("camb") or {}).get("extra_args", {})
    wa = info["params"].get("wa", camb_extra.get("wa", 0.))
    wa = wa.get("value") if isinstance(wa, dict) else wa
    sum_coordinate, offset = w_today, 0.
    # CPL with w0pwa sampled: wa is Cobaya's lambda w0pwa - w
    cpl = (
        isinstance(wa, str)
        and "".join(wa.split()) in {
            f"lambdaw0pwa,{w_today}:w0pwa-{w_today}",
            f"lambda{w_today},w0pwa:w0pwa-{w_today}",
        }
        and "w0pwa" in info["params"]
    )
    if isinstance(wa, (int, float)) and np.isfinite(wa):
        offset = wa
    elif cpl:
        pair = info["params"]["w0pwa"]
        value = pair.get("value") if isinstance(pair, dict) else pair
        if (
            not isinstance(value, str)
                or "".join(value.split()) != f"lambda{w_today}:{w_today}"
        ):
            sum_coordinate = "w0pwa"
    elif box_caps:
        raise ValueError(
            "The emulator test supports fixed wa or CPL wa derived from "
            "w0pwa; an oscillatory or other w(z) parameterization needs an "
            "explicit EMUL2 support adapter."
        )
    else:
        # another w(z) model without EMUL2 support caps (the pure-CAMB
        # route): it has no w0 + wa coordinate to bound
        sum_coordinate = None
        print(
            f"{source}: wa = {wa!r} is not CPL and the yaml declares no EMUL2 "
            "support cap; the test box has no w0 + wa < -0.4 bound.",
            flush=True,
        )
    if sum_coordinate is not None:
        lo = test_bounds.get(sum_coordinate, (-np.inf, np.inf))[0]
        test_bounds[sum_coordinate] = (lo, float(np.nextafter(-0.4 - offset, -np.inf)))
    # Fold the support caps into the box. The w0pwa cap bounds w0 + wa,
    # the sum coordinate above (w0pwa itself, or w with a fixed wa offset).
    for parameter, (side, value) in box_caps.items():
        name = parameter
        if "w0pwa" == parameter:
            name, value = sum_coordinate, value - offset
        lo, hi = test_bounds.get(name, (-np.inf, np.inf))
        if "upper" == side:
            hi = min(hi, value)
        else:
            lo = max(lo, value)
        test_bounds[name] = (lo, hi)
    for name, (lo, hi) in test_bounds.items():
        default = camb_extra.get(w_today, -1.) if name == w_today else None
        spec = info["params"].get(name, default)
        if isinstance(spec, dict) and "prior" in spec:
            prior = spec["prior"]
            lo, hi = max(lo, float(prior["min"])), min(hi, float(prior["max"]))
            if name == sum_coordinate and -0.4 <= lo + (hi - lo) + offset:
                # Cobaya reconstructs uniform endpoints from loc and scale.
                hi = min(hi, float(lo + np.nextafter(hi - lo, -np.inf)))
            if not lo < hi:
                raise ValueError(f"Empty emulator-test prior for {name}.")
            prior.update(min=lo, max=hi)
            test_bounds[name] = (lo, hi)
            value = base_point[name]
        else:
            value = spec.get("value") if isinstance(spec, dict) else spec
        if not isinstance(value, (int, float)) or not lo <= value <= hi:
            raise ValueError(f"{name} fiducial {value} outside emulator-test bounds.")
    fixed_baryon_coordinates = {}
    for name in ("omegab", "H0"):
        if name not in base_point:
            spec = info["params"][name]
            fixed_baryon_coordinates[name] = float(
                spec["value"] if isinstance(spec, dict) else spec,
            )
    fiducial = fixed_baryon_coordinates | base_point
    if not _emulator_baryon_density_allowed(fiducial["omegab"], fiducial["H0"]):
        raise ValueError("Emulator-test fiducial must satisfy omegabh2 < 0.035.")
    if 1 != len(info["likelihood"]):
        raise ValueError("Choose one project's likelihood for this comparison.")
    likelihood_name = next(iter(info["likelihood"]))
    return (
        info,
        base_point,
        test_bounds,
        fixed_baryon_coordinates,
        w_today,
    )


def _matter_emulator_emul2_example(
    project,  # project directory below Cocoa/projects
    info,  # benchmark Cobaya configuration
    likelihood_name,  # key of the survey likelihood in info
):
    """Find the project's EMUL2 example that the comparison reproduces.

    The candidates are the EXAMPLE_EMUL2_*.yaml baseline copies the tests
    read (baseline_yamls.yaml_folder: tests/baseline_yamls/, or the working
    copies of a test run), at the top of that folder, then in its mcmc/,
    in numerical order, whose only likelihood is the
    benchmark's. The first one whose H(z) network fits the benchmark's dark
    energy is chosen: a network that reads w and wa when the benchmark
    varies dark energy, one that does not when it keeps w = -1.

    Arguments:
      project = project directory below Cocoa/projects.
      info = benchmark Cobaya configuration.
      likelihood_name = key of the survey likelihood in info.

    Returns:
      (path, example, matched): the example's path and loaded dictionary,
      and whether its H(z) network fits the benchmark. Without a fitting
      example it returns the first candidate with matched False, and
      without any candidate (None, {}, False).
    """
    import re
    from cobaya.yaml import yaml_load_file

    camb_dark_energy = (
        info.get("theory", {}).get("camb", {}).get("extra_args", {})
            .get("dark_energy_model")
    )
    if camb_dark_energy != "ppf":
        raise ValueError(
            "EMUL2 H(z) matching supports the declared CAMB CPL/ΛCDM ppf "
            f"background; dark_energy_model={camb_dark_energy!r} needs an "
            "explicit support adapter for this model."
        )
    params = info["params"]
    varies_dark_energy = any(
        isinstance(params.get(name), dict) and "prior" in params[name]
        for name in (
            "w",
            "w0",
            "w0pwa",
            "wa",
        )
    )

    def number(path):
        found = re.search(r"(\d+)$", path.stem)
        return int(found.group(1)) if found else 0

    from pathlib import Path

    from .baseline_yamls import yaml_folder

    # the baseline copies, never the user's examples: an edit of an
    # example must not change which networks and support cuts E5 uses
    folder = Path(yaml_folder(tests_dir=project / "tests"))
    candidates = (sorted(folder.glob("EXAMPLE_EMUL2_*.yaml"), key=number)
                  + sorted(folder.glob("mcmc/EXAMPLE_EMUL2_*.yaml"), key=number))
    first = (
        None,
        {},
        False,
    )
    for path in candidates:
        example = yaml_load_file(str(path))
        theory = example.get("theory") or {}
        if list(example.get("likelihood") or {}) != [likelihood_name]:
            continue
        if "emulbaosn" not in theory:
            continue
        inputs = set()
        for group in theory["emulbaosn"]["extra_args"]["ord"]:
            if isinstance(group, list):
                inputs.update(group)
        if ({"w", "wa"} <= inputs) == varies_dark_energy:
            return (
                path,
                example,
                True,
            )
        if first[0] is None:
            first = (
                path,
                example,
                False,
            )
    return first


def _matter_emulator_support(
    example,  # loaded EMUL2 example ({} for none, which applies no cut)
    points,  # list of parameter dictionaries
    info,  # benchmark Cobaya configuration, for fixed parameter values
    return_reasons=False,  # include each point's failed emulator_* cut names
):
    """Flag the points inside the EMUL2 example's emulator support.

    The support cuts are the example's priors named emulator_* (for
    example emulator_ns_cap and emulator_omegabh2_cap), evaluated as Cobaya
    evaluates them while sampling: a point is inside when every cut
    returns a finite log prior.

    Arguments:
      example = loaded EMUL2 example ({} for none, which applies no cut).
      points = list of parameter dictionaries.
      info = benchmark Cobaya configuration, for fixed parameter values.
      return_reasons = also return failed cut names by point.

    Returns:
      (inside, cuts): one boolean per point, and the {name: expression}
      cuts that were applied. With return_reasons, append a list of failed
      cut names for each point.
    """
    import inspect
    import numpy as np
    from cobaya.tools import get_external_function

    cuts = {
        name: expression
        for name, expression in (example.get("prior") or {}).items()
        if name.startswith("emulator_")
    }
    inside = np.ones(len(points), dtype=bool)
    reasons = [[] for _ in points] if return_reasons else None
    for name, expression in cuts.items():
        function = get_external_function(expression, name=name)
        arguments = list(inspect.signature(function).parameters)
        for index, point in enumerate(points):
            values = []
            for argument in arguments:
                spec = info["params"].get(argument)
                value = point.get(
                    argument,
                    spec.get("value") if isinstance(spec, dict) else spec,
                )
                if not isinstance(value, (int, float)):
                    raise ValueError(
                        f"The EMUL2 support cut {name} needs a value of {argument}.",
                    )
                values.append(float(value))
            accepted = bool(np.isfinite(function(*values)))
            inside[index] &= accepted
            if reasons is not None and not accepted:
                reasons[index].append(name)
    return (inside, cuts, reasons) if return_reasons else (inside, cuts)


def _inside_sigma8_window(
    model,  # the comparison's CAMB reference model (Cobaya)
    point,  # parameter dictionary
    window,  # (lower, upper) bounds on sigma8
):
    """Whether a point's CAMB sigma8 lies inside the sigma8 window.

    Arguments:
      model = the comparison's CAMB reference model (Cobaya).
      point = parameter dictionary.
      window = (lower, upper) bounds on sigma8.

    Returns:
      True inside the window. A failed evaluation (an exception, a
      nonfinite likelihood or sigma8) also returns True: the point is kept,
      so the scoring run records it as FAILED; failures are never redrawn.
    """
    import numpy as np

    try:
        posterior = model.logposterior(params_values=point, cached=False)
        derived = dict(zip(model.parameterization.derived_params(), posterior.derived))
        value = float(derived.get("sigma8", np.nan))
    except Exception:
        return True
    if not (np.isfinite(posterior.loglike) and np.isfinite(value)):
        return True
    return bool(window[0] <= value <= window[1])


def _matter_emulator_score_counts(
    distances,  # one squared prediction distance per requested row
    scored,  # eligibility mask after emulator support and CAMB sigma8 cuts
    limit,  # strict comparison threshold
):
    """Count only eligible rows in the saved comparison summary."""
    import numpy as np

    distances = np.asarray(distances, dtype=float)
    scored = np.asarray(scored, dtype=bool)
    if distances.shape != scored.shape:
        raise ValueError("Distance and eligibility arrays have different shapes.")
    finite = np.isfinite(distances)
    eligible = finite & scored
    nonnegative = eligible & (0.0 <= distances)
    return {
        "scored": int(np.count_nonzero(scored)),
        "passed": int(np.count_nonzero(nonnegative & (distances < limit))),
        "nonfinite": int(np.count_nonzero(scored & ~finite)),
        "median": float(np.median(distances[eligible])) if eligible.any() else None,
        "maximum": float(np.max(distances[eligible])) if eligible.any() else None,
        "below": {
            threshold: int(np.count_nonzero(nonnegative & (distances < threshold)))
            for threshold in (0.2, 0.5, 1.0, 4.0)
        },
        "at_least_four": int(np.count_nonzero(eligible & (distances >= 4.0))),
    }


def _matter_emulator_reference_complete(
    scored,  # support and sigma8 eligibility mask
    finite_reference,  # CAMB likelihood is finite at each row
    camb_sigma8,  # CAMB sigma8 values, possibly nonfinite
    sigma8_window,  # None when no CAMB sigma8 screen was requested
):
    """Return the per-row completeness mask used by the E5 failure gate."""
    import numpy as np

    complete = np.asarray(scored, dtype=bool) & np.asarray(
        finite_reference, dtype=bool
    )
    if sigma8_window is not None:
        complete &= np.isfinite(camb_sigma8)
    return complete


def _matter_emulator_window_draws(
    candidates,  # points already drawn
    draw,  # function of the candidate index returning a new point
    inside,  # function of a point, True inside the window
    n_models,  # number of points to keep
    window_batch=None,  # optional ordered check of a list of candidates
):
    """Keep the first n_models candidate points inside the sigma8 window.

    Arguments:
      candidates = points already drawn; candidate k is candidates[k],
        and draw(k) for k >= len(candidates).
      draw = function of the candidate index returning a new point.
      inside = function of a point, True inside the window.
      window_batch = optional batch check replacing inside for Fisher references.
      n_models = number of points to keep.

    Returns:
      (kept, discarded): the kept points in candidate order and the
      number of candidates outside the window. Raises ValueError after
      20 n_models candidates.
    """
    kept, index = [], 0
    while len(kept) < n_models:
        if index >= 20 * n_models:
            raise ValueError(
                f"Only {len(kept)} of {index} random draws have CAMB "
                "sigma8 inside the window.",
            )
        # Never draw beyond the last possible acceptance in this batch.
        count = 1
        if window_batch is not None:
            count = min(n_models - len(kept), 20 * n_models - index)
        batch = []
        for row in range(index, index + count):
            point = candidates[row] if row < len(candidates) else draw(row)
            batch.append(point)
        if window_batch is None:
            accepted = [inside(batch[0])]
        else:
            accepted = window_batch(batch)
        for point, keep in zip(batch, accepted, strict=True):
            if keep:
                kept.append(point)
        index += count
    return kept, index - n_models


# The physics every E5 benchmark, FoM screen and saved Fisher reference
# shares with the examples: plain HMCode2020 (no feedback key) and
# N_eff = 3.046 written explicitly as nnu and standard_neutrino_neff.
# CAMB's own default N_eff is 3.044, so a missing value is an error.
STANDARD_HALOFIT = "mead2020"
STANDARD_NEFF = 3.046

def _configuration_physics(info):
    """Return the nonlinear model and N_eff a Cobaya configuration gives CAMB.

    nnu reaches CAMB either as a fixed parameter of the params block or
    as a CAMB extra_arg; the parameter wins when both exist.

    Arguments:
      info = Cobaya input dictionary (a yaml read with yaml_load_file).
    Returns:
      {"halofit_version", "HMCode_logT_AGN", "nnu", "standard_neutrino_neff"},
      None for a key the configuration does not write, and nnu =
      "sampled" when nnu has a prior.
    """
    camb = (info.get("theory") or {}).get("camb") or {}
    arguments = camb.get("extra_args") or {}
    physics = {}
    for key in (
        "halofit_version",
        "HMCode_logT_AGN",
        "nnu",
        "standard_neutrino_neff",
    ):
        physics[key] = arguments.get(key)
    specification = (info.get("params") or {}).get("nnu")
    if isinstance(specification, dict) and "prior" in specification:
        physics["nnu"] = "sampled"
    elif isinstance(specification, dict):
        physics["nnu"] = specification.get("value")
    elif specification is not None:
        physics["nnu"] = specification
    return physics


def _standard_physics_problems(physics):
    """List how a physics record differs from the examples' standard.

    Arguments:
      physics = a dictionary of _configuration_physics.
    Returns:
      list of readable differences; empty when the record is standard.
    """
    problems = []
    if physics.get("halofit_version") != STANDARD_HALOFIT:
        problems.append(
            f"halofit_version = {physics.get('halofit_version')!r} "
            f"(required {STANDARD_HALOFIT!r})",
        )
    if physics.get("HMCode_logT_AGN") is not None:
        problems.append(
            f"HMCode_logT_AGN = {physics['HMCode_logT_AGN']} "
            "(plain mead2020 has no feedback key)",
        )
    for key in ("nnu", "standard_neutrino_neff"):
        value = physics.get(key)
        if value is None:
            problems.append(
                f"{key} missing (CAMB would use its default 3.044; "
                f"required {STANDARD_NEFF})",
            )
            continue
        try:
            standard = float(value) == STANDARD_NEFF
        except (TypeError, ValueError):
            standard = False
        if not standard:
            problems.append(f"{key} = {value} (required a fixed {STANDARD_NEFF})")
    return problems


def _fisher_reference_command(project):
    """Return the command that regenerates a project's saved Fisher reference."""
    return (f"python projects/{project.name}/tests/check_fom_convergence.py "
            "--save-fisher-contours, with the options that select this benchmark "
            "(see the project's tests README)")


def check_benchmark_physics(
    info,  # the benchmark's Cobaya input dictionary
    source,  # path of the benchmark yaml, named in the error
    project,  # the project directory, named in the repair command
):
    """Refuse a benchmark whose CAMB block is not at the examples' physics.

    E5 (both routes), the FoM screens and the regeneration of a saved
    Fisher reference all run this configuration's CAMB block, so it is
    checked before any model is built (golden rule 13). No path is
    exempt: the documented external-code comparisons (des_y6 lighthouse
    and CosmoSIS inputs) never reach these tests.

    Arguments:
      info = the benchmark's Cobaya input dictionary.
      source = path of the benchmark yaml, named in the error.
      project = the project directory, named in the repair command.
    Raises:
      ValueError naming the file, every difference and the repair.
    """
    problems = _standard_physics_problems(_configuration_physics(info))
    if problems:
        raise ValueError(
            f"{source}: the CAMB block is not at the examples' physics: "
            f"{'; '.join(problems)}. Write halofit_version: {STANDARD_HALOFIT}, "
            f"nnu: {STANDARD_NEFF} and standard_neutrino_neff: {STANDARD_NEFF} "
            "as in the example this benchmark mirrors, then regenerate its saved "
            f"Fisher reference with {_fisher_reference_command(project)}.",
        )


def _reference_physics_records(directory):
    """Return the physics each record of a saved Fisher reference holds.

    reference.json holds a "physics" entry when it was written by
    freeze_matter_emulator_reference. Otherwise each stage's
    *numerical_settings.txt is read: its "physics={...}" line, else the
    CAMB extra_args of its "CAMB={...}" or "Ordinary comparison CAMB:
    {...}" line (older references, which never record a nnu parameter).

    Arguments:
      directory = the saved reference folder.
    Returns:
      {file name: _configuration_physics dictionary}; empty when no file
      records the physics.
    """
    import ast
    import json
    from pathlib import Path

    directory = Path(directory)
    record = json.loads((directory / "reference.json").read_text())
    if "physics" in record:
        return {"reference.json": record["physics"]}
    records = {}
    for path in sorted(directory.glob("*numerical_settings.txt")):
        for line in path.read_text().splitlines():
            # a stage's physics line follows its CAMB line and replaces it
            if line.startswith("physics="):
                records[path.name] = ast.literal_eval(line[len("physics="):])
            for prefix in ("CAMB=", "Ordinary comparison CAMB: "):
                if line.startswith(prefix):
                    arguments = ast.literal_eval(line[len(prefix):])
                    records[path.name] = _configuration_physics(
                        {"theory": {"camb": {"extra_args": arguments}}},
                    )
    return records


def check_reference_physics(
    directory,  # the saved reference folder (with reference.json)
    project,  # the project directory, named in the repair command
):
    """Refuse a saved Fisher reference not computed at the examples' physics.

    E5 reads the reference's focused points region, its bounded
    covariance and its contour; they must describe the same physics as
    the benchmark. A reference that records no physics cannot show it
    and is refused as well.

    Arguments:
      directory = the saved reference folder (with reference.json).
      project = the project directory, named in the repair command.
    Raises:
      ValueError naming the file, the differences and the regeneration
      command.
    """
    from pathlib import Path

    directory = Path(directory)
    records = _reference_physics_records(directory)
    if not records:
        raise ValueError(
            f"{directory}: the saved Fisher reference records no physics (no "
            "'physics' entry in reference.json and no CAMB line in any "
            "*numerical_settings.txt). Regenerate it with "
            f"{_fisher_reference_command(project)}.",
        )
    for name, physics in records.items():
        problems = _standard_physics_problems(physics)
        if problems:
            raise ValueError(
                f"{directory / name}: the saved Fisher reference was computed at "
                f"other physics: {'; '.join(problems)}. Regenerate it with "
                f"{_fisher_reference_command(project)}.",
            )


def _match_matter_emulator_prescription(
    info,  # Cobaya configuration whose nonlinear prescription is updated
    likelihood_name,  # name of the project likelihood in the Cobaya model
    use_emulator_switch,  # apply the emulator comparison prescription
):
    """Match physical power prescriptions while retaining benchmark accuracy."""
    if use_emulator_switch:
        import copy
        from cobaya.input import update_info

        options = info["likelihood"][likelihood_name]
        # Test the likelihood's resolved options (yaml plus defaults), not
        # the yaml alone. des_3pcf reads the nonlinear P(k) from the
        # provider and has no non_linear_emul option.
        defaults = update_info(copy.deepcopy(info))["likelihood"][likelihood_name]
        if "non_linear_emul" in defaults:
            options["non_linear_emul"] = 2
        options["print_datavector"] = False
    camb_args = info["theory"]["camb"]["extra_args"]
    camb_args["halofit_version"] = "mead2020"
    camb_args.pop("HMCode_logT_AGN", None)
    return camb_args


def _matter_emulator_candidate(
    info,  # reference Cobaya configuration with the benchmark cuts applied
    likelihood_name,  # key of the survey likelihood in info
    root,  # Cocoa root, where the common background and linear models live
    data_dir,  # data directory of the candidate nonlinear emulator
    matter_theory,  # Cobaya theory class for the selected matter emulator
    candidate_extra_args,  # optional model-specific matter emulator options
    use_emulator_switch,  # True for the full EMUL2 route
    emul2_theory=None,  # theory block of the project's EMUL2 example
):
    """Build the candidate from the shared comparison's fixed model inputs.

    Arguments:
      info = reference Cobaya configuration with the benchmark cuts applied.
      likelihood_name = key of the survey likelihood in info.
      root = Cocoa root, where the common background and linear models live.
      data_dir = data directory of the candidate nonlinear emulator.
      matter_theory = Cobaya theory class for the selected matter emulator.
      candidate_extra_args = optional model-specific matter emulator options.
      use_emulator_switch = True for the full EMUL2 route (no CAMB), False
        for the matter-power-only diagnostic (CAMB background and sigma8).
      emul2_theory = theory block of the project's EMUL2 example; the full
        route copies its emulbaosn and emulrdrag (unused by the diagnostic).

    Returns:
      candidate model settings, with the reference dictionary left intact.
    """
    import copy

    settings = copy.deepcopy(info)
    params = settings["params"]
    theories = settings["theory"]
    provides = ["Pk_interpolator", "Pk_grid"]
    if not use_emulator_switch:
        # emulmps can also provide sigma8_z; the kept CAMB supplies it here.
        camb = theories["camb"]
        camb["provides"] = list(camb.get("provides") or []) + ["sigma8_z"]
    else:
        settings["likelihood"][likelihood_name]["use_emulator"] = 2
        del theories["camb"]
        provides += ["sigma8", "sigma8_z"]
        # As in the des_3pcf EMUL2 examples: BiHalofit reads the emulators.
        if "bihalofit" in theories:
            theories["bihalofit"] = dict(theories["bihalofit"] or {})
            theories["bihalofit"]["use_emulator"] = 2
        # The survey-only candidate has no reionization calculation, and
        # nnu is a CAMB input. The emulators assume N_eff = 3.046 (as in
        # emulmps), the value check_benchmark_physics requires before
        # this candidate is built, so the fixed nnu and tau are dropped.
        for name in ("tau", "nnu"):
            if name not in params:
                continue
            spec = params[name]
            if isinstance(spec, dict) and "prior" in spec:
                raise ValueError(f"The EMUL2 candidate cannot vary {name}.")
            if isinstance(spec, dict):
                spec["drop"] = True
            else:
                params[name] = {"value": spec, "drop": True}
        # The comparison records vectors and their scores. These CAMB-only
        # columns are reporting outputs, never inputs of the EMUL2 probes.
        for name in (
            "omegal",
            "age",
            "yheused",
            "omegan2",
        ):
            specification = params.get(name)
            if specification is None or (
                isinstance(specification, dict)
                and "value" not in specification
                and "prior" not in specification
                and specification.get("derived", True) is True
            ):
                params.pop(name, None)
        # The benchmark also reports Omega_nu from CAMB's Omega_nu h^2.
        # Omit this reporting column when its source column is gone.
        neutrino_fraction = params.get("omegan")
        if "omegan2" not in params and isinstance(neutrino_fraction, dict):
            if (
                "lambda omegan2, H0: omegan2/((H0/100)**2)" == neutrino_fraction.get("derived")
            ):
                del params["omegan"]

        # Use the H(z) and r_drag networks of the project's EMUL2 example,
        # so the comparison runs the same background as the samplers.
        # Relative file names in the example are relative to Cocoa/.
        def absolute(value):
            if isinstance(value, dict):
                return {key: absolute(item) for key, item in value.items()}
            if isinstance(value, list):
                return [absolute(item) for item in value]
            if isinstance(value, str) and (root / value).is_file():
                return str(root / value)
            return value

        for name in ("emulbaosn", "emulrdrag"):
            if emul2_theory is None or name not in emul2_theory:
                raise ValueError(f"The EMUL2 example has no {name} theory block.")
            theories[name] = absolute(emul2_theory[name])

    linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
    nonlinear = data_dir / "emulmps/w0wa_mead2020"
    matter_args = {
        "model_file": str(linear / "emulator_npce.keras"),
        "metadata_file": str(linear / "metadata.joblib"),
        "nl_model_file": str(nonlinear / "emulator_mead2020.keras"),
        "nl_metadata_file": str(nonlinear / "metadata.joblib"),
        "param_order": [
            "As_1e9",
            "ns",
            "H0",
            "omegab",
            "omegam",
            "w",
            "wa",
        ],
        "fixed_params": {"mnu": 0.06},
        # Linear cold matter from the same massive-neutrino cosmology.
        "cold_power": "eisenstein_hu",
        "cold_neutrino_species": 1,
        "use_syren": False,
    }
    if candidate_extra_args is not None:
        matter_args.update(candidate_extra_args)
    lin_source = str(matter_args.get("lin_source", "emul")).lower()
    boost_source = str(matter_args.get("boost_source", "emul")).lower()
    if "camb" == lin_source or "camb" == boost_source:
        raise ValueError(
            "The emulator candidate requires emulmps lin_source and "
            "boost_source to be 'emul'",
        )
    theories["emulmps"] = {
        "external": matter_theory,
        "stop_at_error": True,
        "provides": provides,
        "extra_args": matter_args,
    }
    # CAMB-only examples drop these values before passing inputs to CAMB.
    # The emulator networks consume them directly.
    params["As_1e9"]["drop"] = False
    for name in ("omegam", "omegab"):
        if isinstance(params.get(name), dict):
            params[name]["drop"] = False
    return settings


@dataclass(frozen=True)
class MatterEmulatorCheckSettings:
    """Hold the options of one call of run_matter_emulator_prior_check.

    run_matter_emulator_prior_check builds this object once, from its own
    arguments, and hands it to every stage function, so a stage reads
    settings.<option> instead of receiving dozens of arguments. The
    object is frozen (a dataclass with frozen=True refuses assignment),
    so no stage can change an option behind the others' back; values
    the stages compute go to _PriorCheckRun instead. Each field below is
    the argument of the same name; the docstring of
    run_matter_emulator_prior_check explains each in full.
    """

    project: object  # project directory below Cocoa/projects
    configuration: object  # benchmark yaml, relative to the project
    get_precision: object  # native masked precision reader
    n_models: int  # number of broad draws
    seed: int  # draw k uses numpy.random.default_rng(seed + k)
    limit: float  # strict upper bound on delta_chi2
    points_file: object  # optional named-column broad table
    fisher: bool  # True runs the CAMB-only Fisher calibration
    output_dir: object  # optional result folder below chains/
    fisher_sample_power: int  # log2 proposals per bounded-Fisher repetition
    fisher_center: object  # optional Fisher fiducial point
    fisher_parameters: object  # optional differentiated names
    fisher_steps: object  # optional {name: absolute step}
    fisher_probe: object  # None (complete vector) or "xi"
    get_covariance: object  # native full covariance reader ("xi" only)
    advisory: bool  # True reports errors without failing on them
    candidate_extra_args: object  # extra emulator theory options
    use_emulator_switch: bool  # True: full EMUL2 route; False: diagnostic
    select_vector: object  # optional native mask/compression callable
    focused_models: int  # rows of the focused table, 0 skips it
    local_points_file: object  # optional fixed focused table
    derivative_provider: object  # optional supplied derivative columns
    amplitude_bias_cuts: object  # declared amplitude-bias hard cuts
    mpi_comm: object  # optional MPI communicator
    fisher_accuracy_likelihood: object  # likelihood refinements (Higher)
    fisher_accuracy_camb: object  # CAMB refinements (Higher)
    fisher_confirmation_settings: object  # (likelihood, CAMB) for Highest
    fisher_top_settings: object  # (likelihood, CAMB) for Highest+1
    fisher_accuracy_ladder: object  # list of (likelihood, CAMB) rungs
    fisher_fom_tolerance: float  # relative FoM tolerance
    fisher_reference: object  # saved Fisher reference folder
    validate_fisher_steps: bool  # True runs the explicit full audit
    save_fisher_contours: bool  # True saves a Fisher reference
    stencil_rows_provider: object  # optional stencil row masks
    get_model: object  # Cobaya model builder, None for make_model
    matter_theory: object  # candidate theory class, None imports emulmps
    run_jobs: object  # MPI job owner, None for run_owned_jobs
    emulator_code_dir: object  # emulator code checkout, None for the default
    emulator_data_dir: object  # emulator data checkout, None for the default
    sigma8_window: object  # optional (lower, upper) bounds on CAMB sigma8
    project_name: object  # optional figure title
    fisher_fom_pairs: object  # optional FoM target pairs "x:y,..."
    plot_pairs: object  # optional --pairs planes of the figure


@dataclass
class _PriorCheckRun:
    """Hold what the stages of one prior check compute and share.

    The configuration stage (_prior_check_configuration) fills the
    first block from the benchmark yaml; the point-table stage fills
    points, points_file, points_path, n_models and output.
    run_matter_emulator_prior_check assigns every later field itself,
    so the reader sees in one place where each value comes from.
    """

    rank: int  # MPI rank of this process (0 without MPI)
    size: int  # number of MPI ranks (1 without MPI)
    get_model: object  # the Cobaya model builder in use
    run_jobs: object  # the MPI job owner in use
    project: object  # resolved project directory
    root: object  # Cocoa root (two levels above the project)
    source: object  # path of the benchmark yaml
    code_dir: object  # emulator code checkout
    data_dir: object  # emulator data checkout
    info: dict  # Cobaya input with the matched CAMB prescription
    base_point: dict  # the evaluate override: the fiducial sampled point
    test_bounds: dict  # {name: (lower, upper)} of the emulator test box
    fixed_baryon_coordinates: dict  # fixed omegab and H0 values
    likelihood_name: str  # key of the survey likelihood in info
    camb_args: dict  # the matched CAMB extra_args
    fisher_settings: dict  # copy of info that the Fisher stages start from
    emul2_path: object  # the project's matched EMUL2 example yaml, or None
    emul2_example: dict  # that example's Cobaya input
    emul2_matched: bool  # True when its H(z) network fits this dark energy
    draw_cuts: list  # names of the EMUL2 support cuts
    draw_prior: object  # Cobaya Prior of the broad draws, or None
    points: list = None  # broad points, {name: value} each
    points_file: object = None  # broad table path, None for random draws
    points_path: object = None  # resolved supplied table, or None
    n_models: int = None  # number of broad points
    output: object = None  # result folder below the project's chains/


def run_matter_emulator_prior_check(
    project,  # project directory below Cocoa/projects
    configuration,  # existing evaluate YAML, including its nuisance point
    get_precision,  # the initialized native masked precision reader
    n_models=25,  # number of joint cosmology and nuisance draws
    seed=137,  # model i uses numpy.random.default_rng(seed + i)
    limit=1.0,  # strict upper bound on the prediction-distance statistic
    points_file=None,  # optional named-column text table of explicit parameter points
    fisher=False,  # run the separate CAMB-only Fisher and FoM convergence test
    output_dir=None,  # optional destination below the project chains directory
    fisher_sample_power=18,  # log2 proposal count per bounded-Fisher repetition
    fisher_center=None,  # fiducial sampled parameter values
    fisher_parameters=None,  # parameters differentiated in the information matrix
    fisher_steps=None,  # finite-difference spacings by parameter
    fisher_probe=None,  # None for the complete vector
    get_covariance=None,  # initialized native full covariance reader
    advisory=False,  # report prediction errors and finite FoM tolerance misses
    candidate_extra_args=None,  # explicit additional emulator theory options
    use_emulator_switch=True,  # use the full EMUL2 accuracy comparison
    select_vector=None,  # optional native mask/compression callable
    focused_models=25,  # number of sample points near the Fisher contours
    local_points_file=None,  # optional fixed focused sample
    derivative_provider=None,  # reader for supplied derivative columns
    amplitude_bias_cuts=None,  # declared joint cuts on amplitude and bias
    mpi_comm=None,  # optional MPI communicator. Each rank owns one live model
    fisher_accuracy_likelihood=None,  # likelihood settings for the Fisher derivatives
    fisher_accuracy_camb=None,  # CAMB settings for the Fisher derivatives
    fisher_confirmation_settings=None,  # settings for the derivative confirmation
    fisher_top_settings=None,  # settings for the highest-accuracy derivative calculation
    fisher_accuracy_ladder=None,  # named accuracy settings used for the convergence check
    fisher_fom_tolerance=0.01,  # relative target-pair FoM tolerance, default 1%
    fisher_reference=None,  # saved Fisher reference used for the comparison
    validate_fisher_steps=False,  # compare both steps and the refined information matrix
    save_fisher_contours=False,  # optional offline bounded integration after the screen
    stencil_rows_provider=None,  # optional callable with the same call form returning
    get_model=None,  # Cobaya model constructor used for the trial
    matter_theory=None,  # Cobaya theory class of the candidate matter emulator
    run_jobs=None,  # execute the forecast jobs selected by the configuration
    emulator_code_dir=None,  # directory containing the emulator implementation
    emulator_data_dir=None,  # directory containing the emulator data
    sigma8_window=None,  # optional (lower, upper) bounds on CAMB sigma8
    project_name=None,  # optional display label on the prediction-distance figure
    fisher_fom_pairs=None,  # declared FoM target pairs "x:y,..."; None detects them
    plot_pairs=None,  # --pairs planes added to the figure and saved contours
):
    """Compare a candidate matter emulator with CAMB on random cosmologies.

    Evaluate the project's Cobaya example using its native masked
    precision. Each cosmology updates the theory and cached=False forces a
    new likelihood evaluation. Random draws vary cosmology and nuisance
    parameters together. points_file supplies saved joint draws. Both routes
    and every Fisher stage require plain HMCode2020, mnu=0.06 eV and
    nnu=standard_neutrino_neff=3.046. check_benchmark_physics and
    check_reference_physics verify the example and saved Fisher reference.
    Full EMUL2 supplies distances and spectra. The matter-only diagnostic
    uses CAMB distances for both predictions.

    Both means and derivatives use the project box with 0.2 < Omega_m < 0.475,
    0.89 <= ns <= 1.04,
    w0 > -2, 1 < 10^9 A_s <= 3.5, H0 < 85 and omegab*(H0/100)^2 < 0.035.
    EMULATOR_BOX_CAPS further limits ns, w and w0pwa. Fixed parameters stay
    fixed. Broad draws are uniform subject to the EMUL2 support priors and
    optional CAMB sigma8_window. Saved Fisher focused draws filter the
    matched EMUL2 support before weighted selection; their CAMB sigma8 window
    is checked by the comparison. Calculation failures are recorded without
    redrawing the point. Supplied rows outside
    support or the window are listed as unscored. Any row outside the test
    box or its one-parameter caps rejects the table.

    The score is delta_model.T @ precision @ delta_model. A value below
    limit passes the pointwise agreement check. Effective sample size for
    importance weighting requires a separate calculation.

    The work runs in named stages, each a function of this file that
    reads the options from one MatterEmulatorCheckSettings object:

      1. configuration (_prior_check_configuration): the benchmark yaml,
         the physics checks, the matched EMUL2 example and the prior of
         the broad draws;
      2. point table (_prior_check_point_table, _prior_check_output):
         the broad points, drawn or read, and the result folder;
      3. Fisher calibration (_run_fisher_calibration, fisher=True only;
         the call ends there): the accuracy stages of the FoM screen and
         the optional saved reference;
      4. comparison: the saved Fisher reference for the figure
         (_load_fisher_reference), the sigma8-window draws
         (_broad_window_points), the provenance record
         (_write_comparison_metadata) and both routes at every point
         (_compare_routes);
      5. records and plots (_write_comparison_records, the focused
         comparison through a second call of this function, and
         _finish_comparison).

    Arguments:
      project = project directory below Cocoa/projects.
      configuration = existing evaluate YAML, including its nuisance point.
      get_precision = the initialized native masked precision reader.
      n_models = number of joint prior draws; default 25.
      seed = model i uses numpy.random.default_rng(seed + i).
      limit = strict upper bound on the prediction-distance statistic.
      points_file = optional named-column text table of explicit parameter
        points; supplied values replace the example's overrides. Its row
        count replaces n_models and no random cosmologies are drawn.
      fisher = run the separate CAMB-only Fisher and FoM convergence test.
        It does not evaluate or score the candidate emulator. Every stage
        takes its derivatives with the non-Limber early exit off (both
        tolerances 0 in the likelihood options and in the interface, on every
        MPI rank), and restores the interface settings afterwards.
      validate_fisher_steps = explicitly compare h and h/2 and the full improved accuracy matrix.
      save_fisher_contours = offline bounded integration after the screen.
        Write output/reference, including reference.json, n_models broad
        draws with the stated seed, cuts and window, and 25 focused Fisher
        draws. This mode ignores points_file and local_points_file.
      project_name = optional figure title identifying the survey and probe.
      fisher_reference = optional directory of a saved bounded Fisher model
        and contour geometry. Its validity affects only the displayed contour.
        Its recorded physics must be the standard (check_reference_physics);
        mnu is fixed to 0.06 eV.
      output_dir = optional destination below the project chains directory.
      fisher_sample_power = log2 proposal count per bounded-Fisher repetition.
      fisher_center, fisher_parameters, fisher_steps = optional reference
        point, differentiated parameter names and absolute derivative steps.
      fisher_probe = None for the complete vector, or "xi" for the initial
        real-space shear rows. The latter requires get_covariance.
      get_covariance = initialized native full covariance reader.
      candidate_extra_args = explicit additional emulator theory options.
      use_emulator_switch = True (the default) for the full EMUL2 route,
        the accuracy verdict. False is a diagnostic: the matter spectra alone
        are emulated and CAMB keeps the background and sigma8; its results go
        next to the full route's (a _matter_power_only folder) and are never
        a pass/fail.
      select_vector = optional native mask/compression callable, applied
        after the full vector is checked against its likelihood.
      advisory = report prediction errors and finite FoM tolerance misses.
        Invalid sampling or an incomplete Fisher calculation still fails.
      focused_models = count of additional bounded Fisher draws after the broad
        test. Zero skips them. Supplied broad and focused rows are evaluated
        as saved. Rows outside the support or sigma8 window are recorded and
        an incomplete comparison fails.
      mpi_comm = optional MPI communicator. Each rank owns one live model;
        point indices are distributed in rank order and only rank zero writes.
        Completed checkpoint rows are retained on resubmission.
      local_points_file = optional fixed focused sample. It must contain
        focused_models rows. The emulator check does not generate new draws.
        Its folder must be a saved reference whose recorded physics is the
        standard (check_reference_physics).
      fisher_accuracy_likelihood, fisher_accuracy_camb = optional overrides
        of the explicit next numerical setting used for the Fisher check.
        Without them, native sampling doubles up to the established boost
        cap of three, integration advances one level, CAMB AccuracyBoost
        reaches at least two and k_per_logint at least fifty. 3PCF's separate
        sampling/integration controls double. Existing larger boosts stay.
      fisher_fom_tolerance = relative target-pair FoM tolerance, default 1%.
        The cheap test compares the last two selected-column estimates.
        The explicit full audit also checks both derivative steps.
      fisher_confirmation_settings = optional pair of likelihood and CAMB
        refinements for the third numerical setting. The cheap test estimates
        the change at both higher settings using the same selected columns
        and full default-accuracy Fisher weights. The explicit full audit
        runs the third setting only if these overrides are supplied.
      fisher_top_settings = optional pair of likelihood and CAMB
        refinements for the fourth setting of the cheap test (Highest+1),
        applied on top of the third. Without it, the fourth setting
        raises CosmoLike accuracyboost to at least 4, integration_accuracy
        to at least 3, CAMB AccuracyBoost to at least 4 and k_per_logint
        to at least 100 (larger values stay), and multiplies 3PCF's
        sampling/integration controls by 4/3; the non-Limber radial boost
        stays fixed. The cheap test decides the tolerance from the third
        to the fourth setting. The explicit full audit has no fourth
        setting.
      fisher_accuracy_ladder = optional list of (likelihood, CAMB) control
        dictionaries for the cheap test. Rung k applies entry k to the
        ordinary settings; the rungs replace the refined, confirmation
        and fourth settings, and the last two rungs decide the tolerance.
        A ladder run cannot save a Fisher reference
        (save_fisher_contours), which needs the refined setting.
      The cheap test reports up to three FoM targets from each run
      (_fom_targets): the CPL pair (w0, wa), (10^9 A_s, Omega_m) with w0
      and wa marginalized, and (10^9 A_s, Omega_m) with w0 = -1 and wa = 0
      fixed (only for that fiducial). It measures the union of the
      columns each target selects, writes one block per target to
      fisher/fom_accuracy.tsv, and passes only when every target passes.
      Every Fisher stencil runs with the non-Limber gg and gs early-exit
      tolerances set to zero. The production tolerances apply to ordinary
      matter-emulator and CAMB predictions outside the derivative stages.
      derivative_provider = optional callable with the call form
        derivative_provider(model, likelihood, center, steps) returning
        exact derivative columns for named parameters; passed unchanged
        to the Fisher stage (compute_matter_emulator_fisher documents
        the returned table). Supplied columns replace those parameters'
        finite differences.
      stencil_rows_provider = optional callable with the same call form
        returning, for each named parameter, the boolean mask of the
        data rows its one-step stencil changes; passed unchanged to the
        Fisher stage, where columns with disjoint rows then share model
        calls.
      amplitude_bias_cuts = optional declared coupled hard priors,
        {external prior name: (amplitude name, bias name, reference
        amplitude A0, reference bias b0, limit)}, each the cut
        (amplitude/A0)*(bias/b0)^2 <= limit; passed unchanged to the
        Fisher stage, which keeps every cut's boundary in the bounded
        integrals.
      get_model = function that builds every Cobaya model of this routine
        from an input dictionary, called as get_model(settings); None
        (the default) uses make_model (Cobaya's get_model with Cobaya's
        log at ERROR). A test passes a toy model builder here, so no
        Cobaya function is replaced at run time.
      matter_theory = Cobaya theory class of the candidate matter
        emulator; None (the default) imports emulmps from
        EMULATOR_CODE_DIR. Python imports a module once per process, so
        when emulmps is already imported from a folder other than the
        requested one, the routine raises ValueError rather than record
        hashes of code that never ran; check each emulator folder in a
        fresh Python process. A test passes a placeholder class here, so
        the trained-network package is never imported.
      run_jobs = MPI job owner with the call form
        run_jobs(mpi_comm, jobs, evaluate) of
        cosmolike_notebook_utils.mpi_batching.run_owned_jobs; None (the
        default) uses that function. A test passes a recording owner here
        to see which rows each MPI round schedules.
      emulator_code_dir, emulator_data_dir = the candidate emulator's code
        and data checkouts; None (the default) reads EMULATOR_CODE_DIR and
        EMULATOR_DATA_DIR, and without them the installed
        external_modules/code/emulators/emultrf and
        external_modules/data/emultrf. A test passes its own toy tree
        here, so the result never depends on the user's environment.
      sigma8_window = optional (lower, upper) bounds on CAMB sigma8.
        Random draws outside it are discarded and drawn again (at most
        20 n_models draws; a restart reuses the saved points). Fixed broad
        and focused tables keep every submitted row. Points outside
        it are listed as outside the sigma8 window and not scored. A point
        whose CAMB evaluation fails is kept and recorded as FAILED, never
        redrawn. None (the default) applies no window.
      fisher_fom_pairs = optional FoM target pairs in the --pairs text form
        of figures.resolve_pairs, passed to every Fisher stage
        (compute_matter_emulator_fisher fom_pairs). None (the default)
        keeps the detected targets of _fom_targets.
      plot_pairs = optional --pairs text; its planes add columns to the
        prediction-distance figure and to the saved contours
        (fisher._matter_emulator_plot_columns). None (the default) uses
        figures.DEFAULT_PAIRS.

    Returns:
      number of failed or nonfinite comparisons. Generated vectors, points,
      status records and a summary are written under the project's chains/.
      EMULATOR_CODE_DIR and EMULATOR_DATA_DIR select candidate checkouts.
      The project driver selects the native interface before calling this
      routine; production configuration files remain unchanged.
    """
    # Every option of this call in one frozen object; the stage
    # functions below read it instead of taking these arguments again.
    settings = MatterEmulatorCheckSettings(
        project=project,
        configuration=configuration,
        get_precision=get_precision,
        n_models=n_models,
        seed=seed,
        limit=limit,
        points_file=points_file,
        fisher=fisher,
        output_dir=output_dir,
        fisher_sample_power=fisher_sample_power,
        fisher_center=fisher_center,
        fisher_parameters=fisher_parameters,
        fisher_steps=fisher_steps,
        fisher_probe=fisher_probe,
        get_covariance=get_covariance,
        advisory=advisory,
        candidate_extra_args=candidate_extra_args,
        use_emulator_switch=use_emulator_switch,
        select_vector=select_vector,
        focused_models=focused_models,
        local_points_file=local_points_file,
        derivative_provider=derivative_provider,
        amplitude_bias_cuts=amplitude_bias_cuts,
        mpi_comm=mpi_comm,
        fisher_accuracy_likelihood=fisher_accuracy_likelihood,
        fisher_accuracy_camb=fisher_accuracy_camb,
        fisher_confirmation_settings=fisher_confirmation_settings,
        fisher_top_settings=fisher_top_settings,
        fisher_accuracy_ladder=fisher_accuracy_ladder,
        fisher_fom_tolerance=fisher_fom_tolerance,
        fisher_reference=fisher_reference,
        validate_fisher_steps=validate_fisher_steps,
        save_fisher_contours=save_fisher_contours,
        stencil_rows_provider=stencil_rows_provider,
        get_model=get_model,
        matter_theory=matter_theory,
        run_jobs=run_jobs,
        emulator_code_dir=emulator_code_dir,
        emulator_data_dir=emulator_data_dir,
        sigma8_window=sigma8_window,
        project_name=project_name,
        fisher_fom_pairs=fisher_fom_pairs,
        plot_pairs=plot_pairs,
    )

    # Stage 1: configuration. Refuses a benchmark at other physics
    # before any model is built.
    run = _prior_check_configuration(settings=settings)

    # Stage 2: the broad point table and the result folder.
    (
        run.points,
        run.points_file,
        run.points_path,
        run.n_models,
    ) = _prior_check_point_table(
        settings=settings,
        run=run,
    )
    run.output = _prior_check_output(
        settings=settings,
        run=run,
    )

    # Stage 3: the CAMB-only Fisher calibration replaces the comparison.
    if settings.fisher:
        return _run_fisher_calibration(
            settings=settings,
            run=run,
        )

    # Stage 4: the comparison. The saved Fisher reference only draws
    # the contour of the figure (rank zero reads it).
    (
        reference,
        reference_note,
    ) = _load_fisher_reference(
        settings=settings,
        run=run,
    )
    matter_theory = settings.matter_theory
    if matter_theory is None:
        matter_theory = _import_matter_theory(code_dir=run.code_dir)
    if settings.use_emulator_switch and not run.emul2_matched:
        raise ValueError(
            f"No EMUL2 example of {run.project.name} with the likelihood "
            f"{run.likelihood_name} has an H(z) network for this benchmark's dark "
            "energy (first candidate: "
            f"{None if run.emul2_path is None else run.emul2_path.name}). The full "
            "EMUL2 route cannot be compared; the matter-power-only diagnostic "
            "still runs.",
        )
    # Random draws inside the sigma8 window replace the first draws;
    # a supplied table keeps every row.
    window_note = ""
    if settings.sigma8_window is not None and run.points_file is None:
        (
            run.points,
            window_note,
        ) = _broad_window_points(
            settings=settings,
            run=run,
        )
    # inside[k] = point k lies in the EMUL2 support; support_reasons[k]
    # names the cuts it fails
    (
        inside,
        support_cuts,
        support_reasons,
    ) = _matter_emulator_support(
        run.emul2_example,
        run.points,
        run.info,
        return_reasons=True,
    )
    candidate_settings = _matter_emulator_candidate(
        info=run.info,
        likelihood_name=run.likelihood_name,
        root=run.root,
        data_dir=run.data_dir,
        matter_theory=matter_theory,
        candidate_extra_args=settings.candidate_extra_args,
        use_emulator_switch=settings.use_emulator_switch,
        emul2_theory=run.emul2_example.get("theory"),
    )
    _write_comparison_metadata(
        settings=settings,
        run=run,
        inside=inside,
        support_cuts=support_cuts,
        window_note=window_note,
    )
    (
        vectors,
        loglikes,
        reference_precision,
        camb_sigma8,
        outside_window,
    ) = _compare_routes(
        settings=settings,
        run=run,
        inside=inside,
        support_reasons=support_reasons,
        candidate_settings=candidate_settings,
    )

    # Stage 5: records and plots. Rank zero scores the points and
    # writes distances.txt, likelihood_relevance.txt and summary.txt.
    scores = None
    if 0 == run.rank:
        scores = _write_comparison_records(
            settings=settings,
            run=run,
            vectors=vectors,
            loglikes=loglikes,
            reference_precision=reference_precision,
            inside=inside,
            support_reasons=support_reasons,
            camb_sigma8=camb_sigma8,
            outside_window=outside_window,
            window_note=window_note,
        )
    # The focused table runs as a second comparison of this same
    # function, with its results in the local/ subfolder.
    (
        local_input,
        setup_error,
    ) = _focused_table_input(
        settings=settings,
        run=run,
    )
    focused_failed = 0
    if setup_error is None and local_input is not None:
        focused_failed = run_matter_emulator_prior_check(
            project=run.project,
            configuration=settings.configuration,
            get_precision=settings.get_precision,
            points_file=local_input,
            output_dir=run.output / "local",
            limit=settings.limit,
            advisory=settings.advisory,
            candidate_extra_args=settings.candidate_extra_args,
            use_emulator_switch=settings.use_emulator_switch,
            select_vector=settings.select_vector,
            focused_models=0,
            mpi_comm=settings.mpi_comm,
            get_model=run.get_model,
            matter_theory=matter_theory,
            run_jobs=run.run_jobs,
            emulator_code_dir=run.code_dir,
            emulator_data_dir=run.data_dir,
            sigma8_window=settings.sigma8_window,
        )
    result = None
    if 0 == run.rank:
        result = _finish_comparison(
            settings=settings,
            run=run,
            scores=scores,
            camb_sigma8=camb_sigma8,
            reference=reference,
            reference_note=reference_note,
            local_input=local_input,
            setup_error=setup_error,
            focused_failed=focused_failed,
        )
    if settings.mpi_comm is None:
        return result
    return settings.mpi_comm.bcast(result, root=0)


# ---------------------------------------------------------------------
# Stage 1: configuration
# ---------------------------------------------------------------------


def _prior_check_configuration(
    settings,  # MatterEmulatorCheckSettings of this call
):
    """Read the benchmark and resolve everything the later stages share.

    The order matters: options that contradict each other are refused
    first, then the benchmark physics (golden rule 13: a benchmark, or a
    saved reference the comparison would read, at other physics is
    refused before any model is built; every rank reads the same files,
    so every rank raises together), then the CAMB prescription is
    matched. The Fisher stages start from a copy taken after that
    match, so they share the comparison's physics.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.

    Returns:
      a _PriorCheckRun with its configuration fields filled.

    Raises:
      ValueError for a negative or non-integer focused_models, a ladder
      run that would save a reference, a benchmark or reference at other
      physics, or a focused table without a saved reference beside it.
    """
    import copy
    from pathlib import Path

    # None selects the real collaborator; an explicit argument replaces it
    # for this call only (see get_model and run_jobs in the docstring of
    # run_matter_emulator_prior_check).
    get_model = settings.get_model
    if get_model is None:
        from .common import make_model as get_model
    run_jobs = settings.run_jobs
    if run_jobs is None:
        from cosmolike_notebook_utils.mpi_batching import run_owned_jobs as run_jobs

    mpi_comm = settings.mpi_comm
    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    size = 1 if mpi_comm is None else mpi_comm.Get_size()

    focused_models = settings.focused_models
    if not isinstance(focused_models, int) or 0 > focused_models:
        raise ValueError("focused_models must be a nonnegative integer.")
    if (settings.fisher and settings.save_fisher_contours
            and settings.fisher_accuracy_ladder is not None):
        # freeze_matter_emulator_reference reads fisher/refined_accuracy,
        # which a ladder (rung_k folders) never writes
        raise ValueError(
            "save_fisher_contours cannot follow a fisher_accuracy_ladder "
            "run: the saved reference needs the refined setting of the "
            "cheap test without a ladder. Run the ladder alone (no "
            "--save-fisher-contours), then save the reference with a "
            "run without --ladder.",
        )

    project = Path(settings.project).resolve()
    root = project.parents[1]
    source = project / settings.configuration
    emulator_code_dir = settings.emulator_code_dir
    if emulator_code_dir is None:
        emulator_code_dir = os.environ.get(
            "EMULATOR_CODE_DIR",
            root / "external_modules/code/emulators/emultrf",
        )
    emulator_data_dir = settings.emulator_data_dir
    if emulator_data_dir is None:
        emulator_data_dir = os.environ.get(
            "EMULATOR_DATA_DIR",
            root / "external_modules/data/emultrf",
        )
    code_dir = Path(emulator_code_dir)
    data_dir = Path(emulator_data_dir)
    # the fifth value, the name of today's equation of state, is not
    # used here
    (
        info,
        base_point,
        test_bounds,
        fixed_baryon_coordinates,
        _,
    ) = (
        _matter_emulator_configuration(source))
    likelihood_name = next(iter(info["likelihood"]))
    # Golden rule 13: refuse a benchmark, or a saved reference the
    # comparison would read, at other physics before any model is built.
    # Every rank reads the same files, so every rank raises together.
    check_benchmark_physics(
        info=info,
        source=source,
        project=project,
    )
    fisher_reference = settings.fisher_reference
    if (not settings.fisher and fisher_reference is not None
            and (Path(fisher_reference) / "reference.json").is_file()):
        check_reference_physics(directory=fisher_reference, project=project)
    local_points_file = settings.local_points_file
    if not settings.fisher and local_points_file is not None:
        # a focused table is drawn from a saved Fisher reference, also
        # with --no-fisher: its folder must record that reference's physics
        focused_folder = Path(local_points_file).resolve().parent
        if not (focused_folder / "reference.json").is_file():
            raise ValueError(
                f"{local_points_file}: the focused table's folder has no "
                "reference.json, so the physics of the Fisher matrix it was drawn "
                "from is unknown. Use a focused table from a saved reference, or "
                f"regenerate one with {_fisher_reference_command(project)}.",
            )
        check_reference_physics(directory=focused_folder, project=project)
    camb_args = _match_matter_emulator_prescription(
        info,
        likelihood_name,
        settings.use_emulator_switch,
    )
    # The Fisher stages keep the benchmark's ordinary accuracy and share
    # the comparison's physics: the copy is taken after the prescription
    # above is applied.
    fisher_settings = copy.deepcopy(info)
    # The comparison runs the project's EMUL2 example: its H(z) and
    # r_drag networks, and its emulator support cuts. Random draws are
    # rejected outside that support, as outside omegabh2 < 0.035; points
    # of a supplied table outside it are reported, never evaluated or scored.
    (
        emul2_path,
        emul2_example,
        emul2_matched,
    ) = _matter_emulator_emul2_example(
        project,
        info,
        likelihood_name,
    )
    # the second value of _matter_emulator_support is the set of cut
    # names; no point is tested here
    draw_cuts = sorted(_matter_emulator_support(
        emul2_example,
        [],
        info,
    )[1])

    # Random draws need the resolved prior: with a supplied table there
    # is nothing to draw, unless a saved reference draws its own table.
    draw_prior = None
    saved_reference = settings.fisher and settings.save_fisher_contours
    if settings.points_file is None or saved_reference:
        draw_prior = _broad_draw_prior(
            info=info,
            base_point=base_point,
        )

    return _PriorCheckRun(
        rank=rank,
        size=size,
        get_model=get_model,
        run_jobs=run_jobs,
        project=project,
        root=root,
        source=source,
        code_dir=code_dir,
        data_dir=data_dir,
        info=info,
        base_point=base_point,
        test_bounds=test_bounds,
        fixed_baryon_coordinates=fixed_baryon_coordinates,
        likelihood_name=likelihood_name,
        camb_args=camb_args,
        fisher_settings=fisher_settings,
        emul2_path=emul2_path,
        emul2_example=emul2_example,
        emul2_matched=emul2_matched,
        draw_cuts=draw_cuts,
        draw_prior=draw_prior,
    )


def _broad_draw_prior(
    info,  # Cobaya input of the benchmark
    base_point,  # the evaluate override: the fiducial sampled point
):
    """Build the Cobaya prior the broad draws sample from.

    Resolve the likelihood's nuisance priors before drawing. The parameter
    order and distributions are Cobaya's, including Gaussian photo-z priors;
    copying only the cosmological box would leave nuisance parameters fixed.
    When a sampled parameter of the fiducial point has no prior in the
    yaml (it comes from the likelihood's defaults), update_info adds the
    defaults first.

    Arguments:
      info = Cobaya input of the benchmark.
      base_point = the evaluate override: the fiducial sampled point.

    Returns:
      a cobaya.prior.Prior over the sampled parameters.
    """
    from cobaya.input import update_info
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    draw_info = info
    for name in base_point:
        entry = info["params"].get(name)
        if not isinstance(entry, dict) or "prior" not in entry:
            draw_info = update_info(info)
            break
    return Prior(
        parameterization=Parameterization(info_params=draw_info["params"]),
        info_prior=draw_info.get("prior"),
    )


def _draw_broad_point(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the configuration fields filled
    index,  # index of the draw
):
    """Draw random point index inside the support.

    Points 0 to n_models - 1 use the generator seed + index. The extra
    draws of the sigma8 window and the focused redraws use list seeds
    ([seed, 1, index], [seed, 2]), whose streams differ from those of
    the integer seeds seed + k (random and focused Fisher draws).

    Arguments:
      settings = MatterEmulatorCheckSettings of this call (seed and
        n_models are read).
      run = _PriorCheckRun with the configuration fields filled.
      index = index of the draw.

    Returns:
      {name: value}: the fiducial point with every sampled value drawn.

    Raises:
      ValueError when an external prior is not a hard cut, or when
      10000 tries find no point inside omegabh2 < 0.035 and the EMUL2
      support.
    """
    import numpy as np

    seed = settings.seed
    n_models = settings.n_models
    draw_prior = run.draw_prior
    random = np.random.default_rng(
        seed + index if index < n_models else [
            seed,
            1,
            index,
        ],
    )
    for _ in range(10_000):
        point = dict(run.base_point)
        row = draw_prior.sample(ignore_external=True, random_state=random)[0]
        log_priors = draw_prior.logps(x=row)
        if not np.isfinite(log_priors).all():
            continue
        if np.any(0.0 != np.asarray(log_priors[1:])):
            raise ValueError("Broad draws require external priors to be hard cuts.")
        for name, value in zip(draw_prior.params, row, strict=True):
            point[name] = float(value)
        # the | operator merges two dictionaries; the point's values win
        trial = run.fixed_baryon_coordinates | point
        if (_emulator_baryon_density_allowed(trial["omegab"], trial["H0"])
                and _matter_emulator_support(
                    run.emul2_example,
                    [trial],
                    run.info,
                )[0][0]):
            return point
    raise ValueError(
        "Could not draw an emulator-test point with omegabh2 < 0.035 "
        f"inside the support cuts {run.draw_cuts} of "
        f"{None if run.emul2_path is None else run.emul2_path.name}.",
    )


def _sigma8_window_model(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the configuration fields filled
):
    """Build the CAMB reference model that measures sigma8 for the window.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the configuration fields filled.

    Returns:
      a Cobaya model of the CAMB route; the caller closes it.

    Raises:
      ValueError when the benchmark does not derive sigma8.
    """
    import copy

    model_settings = copy.deepcopy(run.info)
    if settings.use_emulator_switch:
        model_settings["likelihood"][run.likelihood_name]["use_emulator"] = 0
    model = run.get_model(model_settings)
    if "sigma8" not in model.parameterization.derived_params():
        model.close()
        raise ValueError(
            "The sigma8 window needs sigma8 as a derived "
            "parameter of the benchmark.",
        )
    return model


@contextmanager
def _fisher_window_checks(
    settings,  # Fisher reference settings, including the optional σ8 window
    run,  # forecast inputs and worker rank
    phase,  # broad or focused
):
    """Give rank zero an ordered batch check while the other ranks evaluate CAMB.

    Only rank zero advances the random stream and writes the reference.
    Each worker owns one model for the duration of this draw. A final
    message releases idle workers even if rank zero fails between batches.
    """
    from time import perf_counter

    comm = settings.mpi_comm
    enabled = settings.save_fisher_contours and settings.sigma8_window is not None
    size = 1 if comm is None else comm.Get_size()
    model = None
    count = 0
    seconds = 0.
    batch_seconds = 0.

    def check(points):
        nonlocal model, count, seconds, batch_seconds
        sent = perf_counter()
        if comm is not None:
            points = comm.bcast(points, root=0)
        if points is None:
            return None
        started = perf_counter()
        decisions = []
        failure = None
        try:
            for point in points[run.rank::size]:
                if model is None:
                    model = _sigma8_window_model(settings=settings, run=run)
                accepted = _inside_sigma8_window(
                    model=model,
                    point=point,
                    window=settings.sigma8_window,
                )
                decisions.append(accepted)
                count += 1
        except Exception as error:
            failure = f"rank {run.rank}: {type(error).__name__}: {error}"
        seconds += perf_counter() - started

        parts = [(failure, decisions)]
        if comm is not None:
            parts = comm.gather((failure, decisions), root=0)
        if 0 != run.rank:
            return []
        batch_seconds += perf_counter() - sent
        ordered = [None] * len(points)
        for rank, (failure, values) in enumerate(parts):
            if failure is not None:
                raise RuntimeError(f"CAMB σ8 {phase} check failed on {failure}")
            ordered[rank::size] = values
        return ordered

    problem = None
    try:
        if not enabled:
            yield None
        elif 0 == run.rank:
            try:
                yield check
            finally:
                if comm is not None:
                    comm.bcast(None, root=0)
        else:
            while check(None) is not None:
                pass
            yield None
    except Exception as error:
        problem = f"{type(error).__name__}: {error}"
    finally:
        if model is not None:
            try:
                model.close()
            except Exception as error:
                problem = f"{problem or ''} CAMB close failed on rank {run.rank}: {error}"

    # End the work timer before waiting. The timing file is diagnostic only.
    results = [(problem, count, seconds)]
    if comm is not None:
        results = comm.allgather((problem, count, seconds))
    for error, _, _ in results:
        if error is not None:
            raise ValueError(error)
    if not enabled:
        return
    if 0 == run.rank:
        try:
            mode = "w" if "broad" == phase else "a"
            with (run.output / "sigma8_times.tsv").open(mode) as stream:
                if "w" == mode:
                    stream.write("sample\trank\tevaluations\tseconds\n")
                for rank, (_, evaluations, elapsed) in enumerate(results):
                    stream.write(f"{phase}\t{rank}\t{evaluations}\t{elapsed:.6f}\n")
            print(f"MPI work for {phase} CAMB σ8 checks: {batch_seconds:.3f} s", flush=True)
        except Exception as error:
            problem = f"Cannot report {phase} CAMB σ8 timings: {error}"
    if comm is not None:
        problem = comm.bcast(problem, root=0)
    if problem is not None:
        raise RuntimeError(problem)


def _window_draws(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the configuration and point fields filled
    model,  # CAMB model that measures sigma8
    window_batch=None,  # optional distributed check supplied by a Fisher run
):
    """Keep drawing until n_models broad points lie inside the sigma8 window.

    Each candidate costs one CAMB evaluation. The first n_models
    candidates are the points already drawn; the replacements come from
    _draw_broad_point with their own seeds.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the configuration and point fields filled.
      model = CAMB model that measures sigma8 (_sigma8_window_model).
      window_batch = ordered Fisher check, or None to use model.

    Returns:
      (points, discarded): the kept points and the number of candidates
      outside the window.
    """

    def draw(index):
        """Return replacement draw index (_draw_broad_point)."""
        return _draw_broad_point(
            settings=settings,
            run=run,
            index=index,
        )

    def inside_window(point):
        """Return True when CAMB sigma8 at point is inside the window."""
        return _inside_sigma8_window(
            model,
            point,
            settings.sigma8_window,
        )

    return _matter_emulator_window_draws(
        candidates=run.points,
        draw=draw,
        inside=inside_window,
        n_models=run.n_models,
        window_batch=window_batch,
    )


# ---------------------------------------------------------------------
# Stage 2: point table and result folder
# ---------------------------------------------------------------------


def _prior_check_point_table(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the configuration fields filled
):
    """Draw the broad points, or read them from the supplied table.

    A saved Fisher reference always draws its own table: a supplied
    table may come from older settings. A supplied table is checked
    row by row: its columns must be sampled parameters, every value
    finite, inside the test box and with omegabh2 < 0.035. Its row count
    replaces n_models.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the configuration fields filled.

    Returns:
      (points, points_file, points_path, n_models): the points
      ({name: value} each), the table path or None for random draws,
      the resolved table path or None, and the number of points.

    Raises:
      ValueError for a table without named columns or rows, with
      unknown columns, or with a row that fails a check above.
    """
    from pathlib import Path

    import numpy as np

    points_file = settings.points_file
    n_models = settings.n_models
    if settings.fisher and settings.save_fisher_contours and points_file is not None:
        # a saved reference draws its broad table inside today's box and
        # support cuts; a supplied table may come from older settings
        print(
            f"Broad table {points_file} not used: the saved reference draws "
            f"{n_models} points with seed {settings.seed}.",
            flush=True,
        )
        points_file = None
    points = []
    if points_file is None:
        for index in range(n_models):
            points.append(
                _draw_broad_point(
                    settings=settings,
                    run=run,
                    index=index,
                ),
            )
    points_path = None
    if points_file is not None:
        points_path = Path(points_file).resolve()
        supplied = np.atleast_1d(np.genfromtxt(points_path, names=True))
        if not supplied.dtype.names or not len(supplied):
            raise ValueError("The parameter table needs named columns and rows.")
        unknown = set(supplied.dtype.names) - set(run.base_point)
        if unknown:
            raise ValueError(f"Unknown or fixed parameter columns: {sorted(unknown)}")
        for row in supplied:
            point = dict(run.base_point)
            for name in supplied.dtype.names:
                point[name] = float(row[name])
            if not all(np.isfinite(value) for value in point.values()):
                raise ValueError("Supplied parameter points must be finite.")
            for name, (lo, hi) in run.test_bounds.items():
                if name in point and not lo <= point[name] <= hi:
                    raise ValueError(
                        f"{name} in supplied table is outside the emulator-test bounds.",
                    )
            trial = run.fixed_baryon_coordinates | point
            if not _emulator_baryon_density_allowed(trial["omegab"], trial["H0"]):
                raise ValueError(
                    "Supplied parameter points must satisfy omegabh2 < 0.035.",
                )
            points.append(point)
        n_models = len(points)
    return points, points_file, points_path, n_models


def _prior_check_output(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields filled
):
    """Choose the result folder below the project's chains/.

    Without output_dir, the folder is chains/matter_emulator_prior/<yaml
    name> (random draws) or chains/matter_emulator_points/<yaml
    name>/<table name> (a supplied table), with a _matter_power_only
    suffix for the diagnostic, a fisher_calibration subfolder for the
    Fisher calibration and a UTC time stamp, sent from rank zero to
    every rank.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the point fields filled.

    Returns:
      the result folder (a pathlib.Path).

    Raises:
      ValueError when output_dir is not below the project's chains/.
    """
    from datetime import datetime, timezone
    from pathlib import Path

    project = run.project
    if run.points_path is not None:
        output = (
            project / "chains/matter_emulator_points" / run.source.stem
            / run.points_path.stem
        )
    else:
        output = project / "chains/matter_emulator_prior" / run.source.stem
    if not settings.use_emulator_switch and not settings.fisher:
        output = output.with_name(output.name + "_matter_power_only")
    if settings.fisher:
        output = output / "fisher_calibration"
    if settings.output_dir is None:
        output = output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        if settings.mpi_comm is not None:
            output = settings.mpi_comm.bcast(output if 0 == run.rank else None, root=0)
    if settings.output_dir is not None:
        output = Path(settings.output_dir).resolve()
        if not output.is_relative_to(project / "chains"):
            raise ValueError("Comparison output must stay below project chains/.")
    return output


# ---------------------------------------------------------------------
# Stage 3: Fisher calibration (fisher=True)
# ---------------------------------------------------------------------


def _run_fisher_calibration(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields and output filled
):
    """Run the CAMB-only Fisher FoM screen and, optionally, save a reference.

    The screen computes the Fisher matrix at several numerical settings
    (_fom_screen_stages: Default, Higher, Highest, Highest+1, or the
    rungs of a ladder) and compares the FoM of each target between the
    last two (_fom_accuracy_table) or, for the explicit full audit,
    with both derivative steps (compare_matter_emulator_fisher_accuracy).
    It never evaluates the candidate emulator.

    Any failure after the option checks is reported, not raised: the
    routine prints it and returns 1, on every rank.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the point fields and output filled.

    Returns:
      the number of failed FoM targets (0 when all pass), 1 when the
      calibration failed, the same value on every rank.

    Raises:
      ValueError for contradictory screen options (_check_fisher_screen_options).

    Side effects:
      writes source.yaml, points.txt, fisher/ (one subfolder per stage),
      wall_time.txt and, with save_fisher_contours, reference/ in the
      result folder (rank zero).
    """
    from time import perf_counter

    from cobaya.input import update_info

    mpi_comm = settings.mpi_comm
    # the likelihood options with Cobaya's defaults filled in: the
    # ordinary accuracy controls every stage starts from
    native_defaults = update_info(run.fisher_settings)["likelihood"][run.likelihood_name]
    single_step = not settings.validate_fisher_steps
    _check_fisher_screen_options(
        settings=settings,
        single_step=single_step,
    )
    start = perf_counter()
    try:
        (
            run.points,
            run.points_file,
            window_discarded,
        ) = _write_fisher_setup(
            settings=settings,
            run=run,
        )
        if 0 == run.rank and settings.save_fisher_contours:
            print(f"MPI work for Fisher setup: {perf_counter() - start:.3f} s", flush=True)
        stages, stage_labels = _fom_screen_stages(
            single_step=single_step,
            confirmation=settings.fisher_confirmation_settings is not None,
            ladder=settings.fisher_accuracy_ladder,
        )
        # {stage: the Cobaya input of that stage}, in run order
        stage_inputs = _fisher_stage_settings(
            settings=settings,
            run=run,
            native_defaults=native_defaults,
            stages=stages,
        )
        reference_precision = None
        stage_rows = []
        physics = None
        split_points = (
            single_step and 1 < run.size and settings.stencil_rows_provider is None
        )
        # Only Default needs the full matrix for a distributed screen.
        for stage in (stages[:1] if split_points else stages):
            (
                reference_precision,
                stage_row,
                physics,
            ) = _run_fisher_stage(
                settings=settings,
                run=run,
                stage=stage,
                current=stage_inputs[stage],
                stages=stages,
                stage_labels=stage_labels,
                single_step=single_step,
                reference_precision=reference_precision,
            )
            if stage_row is not None:
                stage_rows.append(stage_row)
        if split_points:
            rows, physics = _run_fisher_refinements(
                settings=settings,
                run=run,
                stages=stages,
                stage_inputs=stage_inputs,
                stage_labels=stage_labels,
                reference_precision=reference_precision,
            )
            stage_rows.extend(rows)
        # the explicit full audit compares its last two settings; the
        # cheap test decides later, from fom_accuracy.tsv
        _fisher_full_audit_gate(
            settings=settings,
            run=run,
            stages=stages,
            single_step=single_step,
        )
        failed = None
        with _fisher_window_checks(
            settings=settings,
            run=run,
            phase="focused",
        ) as window_batch:
            if 0 == run.rank:
                failed = _finish_fisher_calibration(
                    settings=settings,
                    run=run,
                    stage_rows=stage_rows,
                    stage_labels=stage_labels,
                    physics=physics,
                    single_step=single_step,
                    window_discarded=window_discarded,
                    start=start,
                    window_batch=window_batch,
                )
    except Exception as error:
        print(f"Fisher calibration failed: {error}", flush=True)
        failed = 1
    if mpi_comm is None:
        return failed
    return mpi_comm.bcast(failed, root=0)


def _check_fisher_screen_options(
    settings,  # MatterEmulatorCheckSettings of this call
    single_step,  # True for the cheap test
):
    """Refuse Fisher screen options that contradict each other.

    A ladder belongs to the cheap test, replaces the refined and
    confirmation settings, and needs two rungs; the fourth setting
    (fisher_top_settings) belongs to the cheap test without a ladder.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      single_step = True for the cheap test.

    Returns:
      nothing.

    Raises:
      ValueError naming the conflicting options.
    """
    ladder = settings.fisher_accuracy_ladder
    if ladder is not None and (
            not single_step or settings.fisher_confirmation_settings is not None):
        raise ValueError(
            "fisher_accuracy_ladder needs the cheap test and no "
            "fisher_confirmation_settings.",
        )
    if settings.fisher_top_settings is not None and (
            not single_step or ladder is not None):
        raise ValueError(
            "fisher_top_settings belongs to the cheap test without a ladder.",
        )
    if ladder is not None and 2 > len(ladder):
        raise ValueError("fisher_accuracy_ladder needs at least two rungs.")
    if ladder is not None and (
            settings.fisher_accuracy_likelihood is not None
                or settings.fisher_accuracy_camb is not None):
        raise ValueError(
            "fisher_accuracy_ladder replaces fisher_accuracy_likelihood "
            "and fisher_accuracy_camb; pass the ladder alone.",
        )


def _write_fisher_setup(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields and output filled
):
    """Write the calibration's yaml copy and broad table (rank zero).

    A saved reference with a sigma8 window keeps drawing until n_models
    points have CAMB sigma8 inside the window, as the comparison's
    random draws do, so the saved broad table holds only points the
    comparison scores. Drawn points are saved as points.txt.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the point fields and output filled.

    Returns:
      (points, points_file, window_discarded): on rank zero the kept
      points, the saved table and the number of draws outside the
      window (None without one); other ranks get run.points and
      run.points_file back unchanged.

    Raises:
      ValueError on every rank when rank zero failed.
    """
    import numpy as np

    output = run.output
    points = run.points
    points_file = run.points_file
    window_discarded = None
    with _fisher_window_checks(
        settings=settings,
        run=run,
        phase="broad",
    ) as window_batch:
        if 0 == run.rank:
            output.mkdir(parents=True, exist_ok=True)
            (output / "source.yaml").write_text(run.source.read_text())
            if settings.save_fisher_contours and settings.sigma8_window is not None:
                # the saved broad table holds only points E5 scores:
                # draw again until n_models have CAMB sigma8 inside
                # the window, as the comparison's random draws do
                points, window_discarded = _window_draws(
                    settings=settings,
                    run=run,
                    model=None,
                    window_batch=window_batch,
                )
            if points_file is None:
                columns = sorted(points[0])
                points_file = output / "points.txt"
                np.savetxt(
                    points_file,
                    [
                        [point[name] for name in columns]
                        for point in points
                    ],
                    header=" ".join(columns),
                )
    return points, points_file, window_discarded


def _zero_nonlimber_early_exit(
    stage_settings,  # Cobaya input of one Fisher stage (changed in place)
    likelihood_name,  # key of the survey likelihood
    native_defaults,  # the likelihood options with Cobaya's defaults
):
    """Set the likelihood's non-Limber early-exit tolerances to zero.

    Fisher derivatives never use the non-Limber early exit. A real-space
    C_l (w(theta), gamma_t, cluster w_cc and w_cg) switches to Limber at
    a multipole that is an integer and moves with the parameters, so
    stencil points on either side of a switch put a step into the
    derivative, which the Fisher matrix reads as information. Two
    settings enforce it in every stage and every mode: these likelihood
    options (before each model is built and after any accuracy override)
    and the compiled interface itself during the stencils
    (_fisher_derivative_mode), which also covers likelihoods that never
    set the tolerances and so run at the core defaults 0.002 (gg) and
    0.01 (gs).

    Arguments:
      stage_settings = Cobaya input of one Fisher stage.
      likelihood_name = key of the survey likelihood.
      native_defaults = the likelihood options with Cobaya's defaults;
        only tolerances the likelihood declares are set.

    Returns:
      nothing; stage_settings is changed in place.
    """
    options = stage_settings["likelihood"][likelihood_name]
    for key in ("nonlimber_tolerance_gg", "nonlimber_tolerance_gs"):
        if key in native_defaults:
            options[key] = 0.0


def _fisher_derivative_mode(
    likelihood,  # the stage's project likelihood
    project,  # resolved project directory (its name finds the interface)
):
    """Return a context that keeps the non-Limber early exit off in the interface.

    Inside the returned context (a with-block), the compiled interface
    the likelihood calls runs with both early-exit tolerances at zero;
    on exit, including after an exception,
    cosmolike_notebook_utils.fisher.nonlimber_derivative_mode restores
    the production values (the likelihood's own, else the core defaults
    0.002 for gg and 0.01 for gs). When the interface can report its
    tolerances, they are checked before and after the stencils.

    Arguments:
      likelihood = the stage's project likelihood.
      project = resolved project directory; cosmolike_<name>_interface
        is the fallback module name of the interface.

    Returns:
      a context manager (contextlib.nullcontext for an interface without
      the tolerance setter: such an interface binds no projection with
      an early exit).

    Raises:
      ValueError when the interface is not found, or when the
      tolerances are not zero before or after the stencils.
    """
    import contextlib
    import sys

    from cosmolike_notebook_utils import fisher as cf

    # the compiled interface the likelihood itself calls: its
    # module imports it as ci; the project-name lookup is the
    # fallback
    native = getattr(
        sys.modules.get(type(likelihood).__module__),
        "ci",
        None,
    )
    if native is None:
        native = sys.modules.get(f"cosmolike_{project.name}_interface")
    if native is None:
        raise ValueError(
            "Fisher stencils: the likelihood's compiled interface "
            "was not found, so its non-Limber early exit cannot "
            "be switched off",
        )
    if not hasattr(native, "init_nonlimber_tolerance"):
        # an interface without the setter binds no projection
        # with an early exit (des_3pcf: Limber shear only)
        return contextlib.nullcontext()
    # ExitStack collects the cleanup steps; closing it runs them in
    # reverse order (the check below first, then the restore)
    mode = contextlib.ExitStack()
    can_report = hasattr(native, "get_nonlimber_tolerance")
    # the likelihoods' own fallbacks are the core defaults;
    # nonlimber_derivative_mode restores them on exit, also
    # after an exception
    mode.enter_context(
        cf.nonlimber_derivative_mode(
            interface=native,
            production_gg=getattr(
                likelihood,
                "nonlimber_tolerance_gg",
                0.002,
            ),
            production_gs=getattr(
                likelihood,
                "nonlimber_tolerance_gs",
                0.01,
            ),
        ),
    )
    try:
        if can_report:
            in_use = tuple(float(x) for x in native.get_nonlimber_tolerance())
            if in_use != (0.0, 0.0):
                raise ValueError(
                    "Fisher stencils need the non-Limber early "
                    "exit off; the interface reports tolerances "
                    f"{in_use}",
                )

            # runs on exit before the production values return,
            # so it reads the tolerances the last stencil used
            def check_after_stencils():
                after = tuple(
                    float(x)
                    for x in native.get_nonlimber_tolerance()
                )
                if after != (0.0, 0.0):
                    raise ValueError(
                        "A Fisher stencil changed the non-Limber "
                        f"early-exit tolerances to {after}",
                    )

            mode.callback(check_after_stencils)
    except BaseException:
        mode.close()
        raise
    return mode


def _fisher_stage_settings(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the configuration fields filled
    native_defaults,  # the likelihood options with Cobaya's defaults
    stages,  # stage names in run order (_fom_screen_stages)
):
    """Build the Cobaya input of every Fisher stage.

    Every stage starts from the benchmark's ordinary settings with the
    CAMB route selected (normal):
      - default_accuracy keeps the ordinary controls; it also builds the
        refined controls the next stages start from: CosmoLike
        accuracyboost doubled up to a cap of 3, integration_accuracy one
        level higher, 3PCF sampling/integration doubled, CAMB
        AccuracyBoost at least 2 and k_per_logint at least 50, then the
        optional fisher_accuracy_likelihood/camb overrides;
      - refined_accuracy uses the refined controls;
      - confirmation_accuracy raises them by 1.5 (accuracyboost capped
        at 3), or applies fisher_confirmation_settings;
      - top_accuracy raises the confirmation controls again
        (_top_accuracy_controls), or applies fisher_top_settings;
      - rung_k applies ladder entry k to the ordinary settings.
    Every stage then gets the early exit off (_zero_nonlimber_early_exit).
    Two stages with identical resolved controls are refused: they would
    measure nothing.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the configuration fields filled.
      native_defaults = the likelihood options with Cobaya's defaults.
      stages = stage names in run order (_fom_screen_stages).

    Returns:
      {stage: Cobaya input of that stage}, in run order.

    Raises:
      ValueError when two stages have identical likelihood and CAMB
      controls.
    """
    import copy

    import numpy as np

    likelihood_name = run.likelihood_name
    normal = copy.deepcopy(run.fisher_settings)
    if settings.use_emulator_switch:
        normal["likelihood"][likelihood_name]["use_emulator"] = 0
    refined = None
    highest = None
    stage_inputs = {}
    compared = {}
    for stage in stages:
        # a copy: _zero_nonlimber_early_exit below must not reach normal
        # or refined, which later accuracy stages copy again
        current = copy.deepcopy(normal if refined is None else refined)
        if "confirmation_accuracy" == stage:
            current = copy.deepcopy(refined)
            if settings.fisher_confirmation_settings is None:
                options = refined["likelihood"][likelihood_name]
                boost = float(options["accuracyboost"])
                native_controls = {
                    "accuracyboost": max(boost, min(3., 1.5*boost)),
                    "integration_accuracy": abs(
                        int(options["integration_accuracy"]),
                    ) + 1,
                }
                if "threepcf_accuracy" in options:
                    controls = dict(options["threepcf_accuracy"] or {})
                    for key in ("accuracy_boost", "integration_accuracy_boost"):
                        controls[key] = 1.5*float(controls.get(key, 1.))
                    native_controls["threepcf_accuracy"] = controls
                args = refined["theory"]["camb"]["extra_args"]
                camb_controls = {
                    "AccuracyBoost": 1.5*float(args["AccuracyBoost"]),
                    "k_per_logint": int(np.ceil(1.5*args["k_per_logint"])),
                }
            else:
                native_controls, camb_controls = settings.fisher_confirmation_settings
            current["likelihood"][likelihood_name].update(native_controls)
            current["theory"]["camb"]["extra_args"].update(camb_controls)
            highest = current
        if "top_accuracy" == stage:
            # Highest+1 advances the integration level once more
            # while leaving the non-Limber radial grid unchanged.
            current = copy.deepcopy(highest)
            if settings.fisher_top_settings is None:
                native_controls, camb_controls = _top_accuracy_controls(
                    highest["likelihood"][likelihood_name],
                    highest["theory"]["camb"]["extra_args"],
                )
            else:
                native_controls, camb_controls = settings.fisher_top_settings
            current["likelihood"][likelihood_name].update(native_controls)
            current["theory"]["camb"]["extra_args"].update(camb_controls)
        if stage.startswith("rung_"):
            # rung_k uses entry k - 1 of the ladder list
            rung = int(stage[5:]) - 1
            native_controls, camb_controls = settings.fisher_accuracy_ladder[rung]
            current = copy.deepcopy(normal)
            current["likelihood"][likelihood_name].update(native_controls)
            current["theory"]["camb"]["extra_args"].update(camb_controls)
        if "default_accuracy" == stage:
            # Advance the numerical controls from their ordinary values.
            refined = copy.deepcopy(normal)
            options = refined["likelihood"][likelihood_name]
            boost = float(native_defaults["accuracyboost"])
            options["accuracyboost"] = max(boost, min(3., 2.*boost))
            options["integration_accuracy"] = abs(
                int(native_defaults["integration_accuracy"]),
            )+1
            if "threepcf_accuracy" in native_defaults:
                controls = dict(native_defaults["threepcf_accuracy"] or {})
                controls["accuracy_boost"] = 2.*float(
                    controls.get("accuracy_boost", 1.),
                )
                controls["integration_accuracy_boost"] = 2.*float(
                    controls.get("integration_accuracy_boost", 1.),
                )
                options["threepcf_accuracy"] = controls
            options.update(settings.fisher_accuracy_likelihood or {})
            fine_camb = refined["theory"]["camb"]["extra_args"]
            fine_camb["AccuracyBoost"] = max(
                2.,
                float(fine_camb.get("AccuracyBoost", 1.)),
            )
            fine_camb["k_per_logint"] = max(
                50,
                int(fine_camb.get("k_per_logint", 0)),
            )
            fine_camb.update(settings.fisher_accuracy_camb or {})
        _zero_nonlimber_early_exit(
            stage_settings=current,
            likelihood_name=likelihood_name,
            native_defaults=native_defaults,
        )
        # Compare the inherited options as well as the explicit
        # overrides. The native integrators use the magnitude
        # of the signed level.
        resolved = dict(native_defaults)
        resolved.update(current["likelihood"][likelihood_name])
        level = resolved["integration_accuracy"]
        resolved["integration_accuracy"] = abs(level)
        camb = {"AccuracyBoost": 1., "k_per_logint": 0}
        camb.update(current["theory"]["camb"]["extra_args"])
        for previous, controls in compared.items():
            if (resolved, camb) == controls:
                raise ValueError(
                    f"Fisher settings {previous} and {stage} have "
                    "identical likelihood and CAMB controls."
                )
        compared[stage] = (resolved, camb)
        stage_inputs[stage] = current
    return stage_inputs


def _run_fisher_refinements(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun after the Default matrix
    stages,  # Default followed by the refinement levels
    stage_inputs,  # {stage: resolved model input}
    stage_labels,  # {stage: printed name}
    reference_precision,  # native precision of the Default model
):
    """Distribute all selected stencils together, then report in ladder order.

    Each rank closes one model before building the next. Ranks can skip
    levels, so no collective belongs inside the local loop. Gather errors
    with the vectors so a failed evaluation cannot strand another rank.

    Return the ordered table rows and final CAMB physics on rank zero.
    """
    comm = settings.mpi_comm
    destination = run.output / "fisher"
    assignments = None
    baseline = None
    error = None
    if 0 == run.rank:
        try:
            baseline, _, selected = _noise_screen_selection(
                noise_reference=destination,
                single_step=True,
                noise_fraction=FISHER_NOISE_FRACTION,
                names=None,
                remaining=None,
            )
            assignments = _fisher_point_assignments(
                stages=stages[1:],
                selected_names=selected,
                size=run.size,
            )
        except Exception as caught:
            error = f"Fisher point selection: {caught}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise ValueError(error)

    local = {}
    for stage, points in comm.scatter(assignments, root=0).items():
        try:
            _, local[stage], _ = _run_fisher_stage(
                settings=settings,
                run=run,
                stage=stage,
                current=stage_inputs[stage],
                stages=stages,
                stage_labels=stage_labels,
                single_step=True,
                reference_precision=reference_precision,
                screen_points=points,
            )
        except Exception as caught:
            error = f"{stage}, rank {run.rank}: {caught}"
            break
    gathered = comm.gather((error, local), root=0)
    rows = []
    physics = None
    if 0 == run.rank:
        try:
            with baseline:
                for failure, _ in gathered:
                    if failure is not None:
                        raise ValueError(failure)
                times = [
                    "# Levels overlap. Each level's wall_time.txt gives the longest "
                    "rank duration.\n",
                    "stage\trank\tevaluations\tseconds\n",
                ]
                for stage in stages[1:]:
                    record, seconds = _save_fisher_points(
                        output=destination / stage,
                        baseline=baseline,
                        selected_names=selected,
                        results=[data.get(stage) for _, data in gathered],
                        times=times,
                    )
                    physics, row = _write_fisher_stage_records(
                        settings=settings,
                        run=run,
                        stage=stage,
                        stage_labels=stage_labels,
                        destination=destination / stage,
                        record=record,
                        seconds=seconds,
                        single_step=True,
                        baseline_stage=False,
                    )
                    rows.append(row)
                (destination / "refinement_times.tsv").write_text("".join(times))
        except Exception as caught:
            error = f"Fisher refinements: {caught}"
    error = comm.bcast(error, root=0)
    if error is not None:
        raise ValueError(error)
    return rows, physics


def _run_fisher_stage(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with output filled
    stage,  # stage name
    current,  # Cobaya input of this stage
    stages,  # every stage name in run order
    stage_labels,  # {stage: printed name}
    single_step,  # True for the cheap test
    reference_precision,  # precision of the first stage, or None
    screen_points=None,  # local evaluations of a distributed refinement
):
    """Build one stage's model, compute its Fisher matrix and record its settings.

    Every stage must read the same native precision; the first stage's
    is the reference. The cheap test writes the Default stage into
    fisher/ and every later stage into fisher/<stage>; the explicit full
    audit writes the last stage into fisher/. Each later stage of the
    cheap test screens only the columns the Default matrix ranks as
    noisy (noise_reference). The model is closed before returning, and
    also when a step fails.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with output filled.
      stage = stage name.
      current = Cobaya input of this stage (_fisher_stage_settings).
      stages = every stage name in run order.
      stage_labels = {stage: printed name}.
      single_step = True for the cheap test.
      reference_precision = precision of the first stage, or None for it.
      screen_points = local (name, multiple) pairs, or None for a whole stage.

    Returns:
      (reference_precision, stage_row, physics): the reference
      precision; on rank zero of the cheap test the row of
      _fom_accuracy_table (else None); on rank zero the model's
      CAMB physics (else None). For local evaluations, the
      second item holds the predictions, center metadata and elapsed time.

    Raises:
      ValueError when a model setup fails on any rank, the precision
      differs between stages, or fisher_probe is not "xi" with a
      covariance reader.
    """
    from time import perf_counter

    import numpy as np

    mpi_comm = settings.mpi_comm
    output = run.output
    stage_start = perf_counter()
    model = None
    stage_row = None
    physics = None
    try:
        error = None
        try:
            model = run.get_model(current)
            likelihood = model.likelihood[run.likelihood_name]
            native_precision = np.asarray(settings.get_precision())
            if reference_precision is None:
                reference_precision = native_precision.copy()
            else:
                np.testing.assert_array_equal(
                    native_precision,
                    reference_precision,
                )
        except Exception as caught:
            error = f"{type(caught).__name__}: {caught}"
        errors = [error]
        if mpi_comm is not None and screen_points is None:
            errors = mpi_comm.allgather(error)
        if any(item is not None for item in errors):
            raise ValueError(f"Fisher model setup failed: {errors}")
        fisher_rows, fisher_covariance = None, None
        if settings.fisher_probe is not None:
            if "xi" != settings.fisher_probe or settings.get_covariance is None:
                raise ValueError(
                    "Shear Fisher requires probe xi and a covariance reader.",
                )
            # the cosmic-shear rows come first: xi_+ and xi_- for each
            # of the nsource*(nsource+1)/2 source-bin pairs and each
            # angular bin, of which only the unmasked rows are kept
            nsource = likelihood.source_ntomo
            nshear = nsource*(nsource+1)*likelihood.ntheta
            fisher_rows = np.flatnonzero(
                (0. < np.diag(reference_precision))
                & (np.arange(len(reference_precision))<nshear),
            )
            fisher_covariance = np.asarray(settings.get_covariance())
        destination = output/"fisher"
        baseline_stage = "default_accuracy" == stage
        if (
            (single_step and not baseline_stage)
                or (not single_step and stage != stages[-1])
        ):
            destination = destination/stage
        center = settings.fisher_center
        if center is None:
            center = run.base_point
        noise_reference = None
        if not baseline_stage:
            if single_step:
                noise_reference = output/"fisher"
            else:
                noise_reference = output/"fisher"/"default_accuracy"
        if 0 == run.rank and single_step and baseline_stage:
            record = _fisher_stage_record(model=model, name=run.likelihood_name)
            boost, level, radial, camb, spacing = record[3]
            print("    1. Calculate the full Fisher matrix at Default accuracy")
            print("       CosmoLike")
            print(f"           accuracyboost={boost:g}")
            print(f"           integration_accuracy={level}")
            if "" != radial:
                print(f"           nonlimber_accuracyboost={radial:g}")
            print("       CAMB")
            print(f"           AccuracyBoost={camb:g}")
            print(f"           k_per_logint={spacing}",
                  flush=True)
        with _fisher_derivative_mode(
            likelihood=likelihood,
            project=run.project,
        ):
            result = compute_matter_emulator_fisher(
                screen_points=screen_points,
                model=model,
                likelihood=likelihood,
                center=center,
                precision=reference_precision,
                params=model.info()["params"],
                output=destination,
                sample_power=settings.fisher_sample_power,
                parameters=settings.fisher_parameters,
                steps=settings.fisher_steps,
                rows=fisher_rows,
                covariance=fisher_covariance,
                select_vector=settings.select_vector,
                derivative_provider=settings.derivative_provider,
                stencil_rows_provider=settings.stencil_rows_provider,
                amplitude_bias_cuts=settings.amplitude_bias_cuts,
                fom_pairs=settings.fisher_fom_pairs,
                mpi_comm=mpi_comm,
                sample=not single_step and stage == stages[-1],
                noise_screen=True,
                single_step=single_step,
                noise_reference=noise_reference,
            )
        if screen_points is not None:
            predictions, metadata, count = result
            if metadata is not None:
                record = _fisher_stage_record(model=model, name=run.likelihood_name)
                metadata = (*metadata, record)
            stage_row = (predictions, metadata, count, perf_counter() - stage_start)
        else:
            # All ranks need the completed Default archive before the
            # scatter. A write error must reach them before that call.
            error = None
            if 0 == run.rank:
                try:
                    physics, stage_row = _write_fisher_stage_records(
                        settings=settings,
                        run=run,
                        stage=stage,
                        stage_labels=stage_labels,
                        destination=destination,
                        record=_fisher_stage_record(model=model, name=run.likelihood_name),
                        seconds=perf_counter() - stage_start,
                        single_step=single_step,
                        baseline_stage=baseline_stage,
                    )
                except Exception as caught:
                    error = f"{stage} records: {caught}"
            if mpi_comm is not None:
                error = mpi_comm.bcast(error, root=0)
            if error is not None:
                raise ValueError(error)
    finally:
        # Each process has one native state, shared by all its models.
        if model is not None:
            model.close()
    return reference_precision, stage_row, physics


def _fisher_stage_record(
    model,  # model on the rank that evaluated the fiducial
    name,  # project likelihood name
):
    """Keep the printed settings and FoM controls, excluding Cobaya callables."""
    info = model.info()
    native = info["likelihood"][name]
    camb = info["theory"]["camb"]["extra_args"]
    controls = (
        native["accuracyboost"],
        native["integration_accuracy"],
        native.get("nonlimber_accuracyboost", ""),
        camb.get("AccuracyBoost", 1.),
        camb.get("k_per_logint", 0),
    )
    return str(native), str(camb), _configuration_physics(info), controls


def _write_fisher_stage_records(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with output filled
    stage,  # stage name
    stage_labels,  # {stage: printed name}
    destination,  # folder of this stage's Fisher archive
    record,  # data from _fisher_stage_record
    seconds,  # wall time of the stage so far [s]
    single_step,  # True for the cheap test
    baseline_stage,  # True for default_accuracy
):
    """Write one stage's wall time and numerical settings (rank zero).

    Side effects:
      writes wall_time.txt and numerical_settings.txt (the effective
      likelihood and CAMB controls, the physics, the tolerance and the
      fiducial likelihood) in destination, and prints the stage time
      and evaluation counts.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with output filled.
      stage = stage name.
      stage_labels = {stage: printed name}.
      destination = folder of this stage's Fisher archive.
      record = likelihood and CAMB settings from _fisher_stage_record.
      seconds = wall time of the stage so far [s].
      single_step = True for the cheap test.
      baseline_stage = True for default_accuracy (it has no shift file).

    Returns:
      (physics, stage_row): the model's CAMB physics, and
      for the cheap test the row (stage, controls, shifts, settings
      file) of _fom_accuracy_table, else None.
    """
    counts = (destination / "evaluation_counts.txt").read_text().rstrip()
    (destination / "wall_time.txt").write_text(
        f"{stage}: {seconds:.6f} seconds\n",
    )
    print(
        f"{stage} ({stage_labels.get(stage, stage)}): {seconds:.3f} s. {counts}",
        flush=True,
    )
    settings_file = destination / "numerical_settings.txt"
    native_options, camb_options, physics, controls = record
    settings_file.write_text(
        f"stage={stage}\n"
        f"likelihood={native_options}\n"
        f"CAMB={camb_options}\n"
        f"physics={physics}\n"
        f"FoM relative tolerance={settings.fisher_fom_tolerance}\n"
        "Fisher uses the example's physical theory with mnu=0.06 eV.\n"
        "Non-Limber early exit off: tolerances 0 during the stencils.\n"
        + (destination/"fiducial_likelihood.txt").read_text(),
    )
    stage_row = None
    if single_step:
        # the baseline has no shift file: every target is 1
        shifts = None if baseline_stage else _read_fom_target_shifts(
            destination,
        )
        stage_row = (
            stage,
            controls,
            shifts,
            settings_file.relative_to(run.output / "fisher"),
        )
    return physics, stage_row


def _fisher_full_audit_gate(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with output filled
    stages,  # stage names in run order
    single_step,  # True for the cheap test, which has no gate here
):
    """Compare the last two settings of the explicit full audit (rank zero).

    compare_matter_emulator_fisher_accuracy writes
    fisher/fom_convergence_status.txt; a failure to compare (not a
    failed tolerance) is sent to every rank and raised. The cheap test
    compares nothing here, but every rank still takes part in the
    broadcast, so the MPI calls are the same in both modes.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with output filled.
      stages = stage names in run order.
      single_step = True for the cheap test, which has no gate here.

    Returns:
      nothing.

    Raises:
      ValueError on every rank when the comparison failed.
    """
    gate_error = None
    if 0 == run.rank and not single_step:
        try:
            compare_matter_emulator_fisher_accuracy(
                base=run.output/"fisher"/stages[-2],
                refined=run.output/"fisher",
                tolerance=settings.fisher_fom_tolerance,
                require_convergence=False,
            )
        except Exception as caught:
            gate_error = f"{type(caught).__name__}: {caught}"
    if settings.mpi_comm is not None:
        gate_error = settings.mpi_comm.bcast(gate_error, root=0)
    if gate_error is not None:
        raise ValueError(gate_error)


def _finish_fisher_calibration(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with output and points_file filled
    stage_rows,  # rows of _fom_accuracy_table (cheap test)
    stage_labels,  # {stage: printed name}
    physics,  # CAMB physics of the last stage
    single_step,  # True for the cheap test
    window_discarded,  # broad draws outside the sigma8 window, or None
    start,  # perf_counter value at the start of the calibration
    window_batch,  # ordered σ8 checks of focused points, or None
):
    """Write the FoM verdict and, optionally, the saved reference (rank zero).

    The cheap test writes fisher/fom_accuracy.tsv (_fom_accuracy_table);
    the explicit full audit reads the verdict the gate wrote.

    Side effects:
      writes fisher/fom_accuracy.tsv (cheap test), reference/ (with
      save_fisher_contours) and wall_time.txt; prints the total time.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with output and points_file filled.
      stage_rows = rows of _fom_accuracy_table (cheap test).
      stage_labels = {stage: printed name}.
      physics = CAMB physics of the last stage.
      single_step = True for the cheap test.
      window_discarded = broad draws outside the sigma8 window, or None.
      start = perf_counter value at the start of the calibration.
      window_batch = distributed σ8 check for a saved reference, or None.

    Returns:
      the number of failed FoM targets (cheap test), or 1 when the full
      audit did not pass, else 0.
    """
    from time import perf_counter

    output = run.output
    destination = output / "fisher"
    if single_step:
        table, failed = _fom_accuracy_table(
            stage_rows,
            stage_labels,
            settings.fisher_fom_tolerance,
            physics=physics,
        )
        (destination / "fom_accuracy.tsv").write_text(table)
    else:
        gate = (destination / "fom_convergence_status.txt").read_text()
        failed = int("passed=True" not in gate.splitlines()[0])
    if settings.save_fisher_contours:
        save_start = perf_counter()
        _save_fisher_reference(
            settings=settings,
            run=run,
            destination=destination,
            single_step=single_step,
            window_discarded=window_discarded,
            window_batch=window_batch,
        )
        print(f"MPI work for saving Fisher reference: {perf_counter() - save_start:.3f} s",
              flush=True)
    total = perf_counter() - start
    (output / "wall_time.txt").write_text(f"total: {total:.6f} seconds\n")
    print(f"Total standalone Fisher calibration: {total:.3f} s", flush=True)
    return failed


def _save_fisher_reference(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with output and points_file filled
    destination,  # the calibration's fisher/ folder
    single_step,  # True for the cheap test
    window_discarded,  # broad draws outside the sigma8 window, or None
    window_batch,  # ordered σ8 checks of focused points, or None
):
    """Draw the focused table and save the calibration as a Fisher reference.

    Both tables are drawn by this run (a supplied table may come from
    older physics or a wider box): the broad one by the setup, the
    focused one here from this Fisher matrix, 13 rows inside the joint
    68% Fisher region and 12 between 68% and 95%
    (draw_matter_emulator_focused_points), screened by the CAMB sigma8
    window when one is set. freeze_matter_emulator_reference then writes
    reference/ with both tables and their descriptions.

    Side effects:
      integrates the bounded contours (cheap test), writes the focused
      table into destination and reference/ into the result folder.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with output and points_file filled.
      destination = the calibration's fisher/ folder.
      single_step = True for the cheap test.
      window_discarded = broad draws outside the sigma8 window, or None.
      window_batch = ordered σ8 check, or None without a window.

    Returns:
      nothing.
    """
    import numpy as np

    seed = settings.seed
    n_models = run.n_models
    sigma8_window = settings.sigma8_window
    if single_step:
        sample_matter_emulator_fisher(
            destination,
            sample_power=settings.fisher_sample_power,
        )
    # Both tables are drawn by this run (a supplied table
    # may come from older physics or a wider box): the broad
    # one above, the focused one from this Fisher matrix.
    if settings.local_points_file is not None:
        print(
            f"Focused table {settings.local_points_file} not used: the saved "
            "reference draws its focused table from this Fisher "
            "matrix.",
            flush=True,
        )
    focus_window_label = None
    if sigma8_window is not None:
        focus_window_label = f"CAMB sigma8 in {list(sigma8_window)}"
    local_points_file = draw_matter_emulator_focused_points(
        summary=bounded_fisher_summary(destination),
        destination=destination,
        seed=seed + 10000,
        base_point=run.base_point,
        prior_info=run.info,
        support_example=run.emul2_example,
        support_info=run.info,
        window_batch=window_batch,
        window_label=focus_window_label,
    )
    # the test box as JSON-ready lists, an infinite bound as None
    box = {}
    for name, (lo, hi) in run.test_bounds.items():
        box[name] = [
            float(lo) if np.isfinite(lo) else None,
            float(hi) if np.isfinite(hi) else None,
        ]
    window = "no sigma8 window"
    if sigma8_window is not None:
        window = (f"CAMB sigma8 inside {list(sigma8_window)} "
                  f"({window_discarded} draws outside it discarded)")
    broad_name, focused_name = _reference_table_names(
        broad_count=n_models,
        focused_count=25,
    )
    point_tables = {
        broad_name: (
            f"drawn by this reference: {n_models} prior draws, generator "
            f"seed {seed} + index (replacements [{seed}, 1, index]), "
            f"inside the test box {box} (support caps included), "
            f"omegabh2 < 0.035, EMUL2 support {run.draw_cuts} and {window}"
        ),
        focused_name: (
            "drawn by this reference: 25 joint Gaussian Fisher rows "
            "(center, bounded covariance), 13 inside the joint 68% "
            f"region and 12 between 68% and 95%, seed {seed + 10000}; "
            "proposals filtered through the matched "
            f"EMUL2 support cuts {run.draw_cuts} before selection; "
            f"CAMB sigma8 window {sigma8_window} screened during "
            "selection, with calculation failures retained."
        ),
    }
    freeze_matter_emulator_reference(
        run.output,
        run.output / "reference",
        run.points_file,
        local_points_file,
        point_tables=point_tables,
        pairs=settings.plot_pairs,
    )


# ---------------------------------------------------------------------
# Stage 4: comparison
# ---------------------------------------------------------------------


def _load_fisher_reference(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun of this call
):
    """Read the saved Fisher reference that draws the figure's contour (rank zero).

    The reference is read when a focused comparison follows or a
    reference folder is given. A missing or unreadable reference only
    removes the contour: the vector comparison does not need it, and
    the note says so.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun of this call.

    Returns:
      (reference, reference_note): the loaded reference dictionary or
      None, and its quality note or the reason it is unavailable ("" on
      other ranks and when no reference is needed).
    """
    from pathlib import Path
    from time import perf_counter

    fisher_reference = settings.fisher_reference
    reference = None
    reference_note = ""
    if 0 == run.rank and (0 < settings.focused_models or fisher_reference is not None):
        reference_start = perf_counter()
        try:
            if (
                fisher_reference is None
                    or not (Path(fisher_reference) / "reference.json").is_file()
            ):
                raise FileNotFoundError(f"no saved reference at {fisher_reference}")
            reference = _load_matter_emulator_reference(fisher_reference)
            reference_note = reference["quality_note"]
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ) as error:
            reference_note = (
                f"Fisher contour unavailable: {error}. Vector errors remain applicable."
            )
        print(reference_note, flush=True)
        print(
            f"Fisher reference lookup: {perf_counter() - reference_start:.3f} s.",
            flush=True,
        )
    return reference, reference_note


def _import_matter_theory(
    code_dir,  # emulator code checkout holding the emulmps package
):
    """Import the emulmps theory class from the requested emulator checkout.

    The requested folder goes first on the import path, even when it is
    already further down the list, so it wins over any other emulmps
    checkout on the path. Python imports a module once per process: if
    an earlier call imported emulmps from another folder, the import
    returns that copy, and the provenance hashes would describe code
    that never ran, so that case is refused.

    Arguments:
      code_dir = emulator code checkout holding the emulmps package.

    Returns:
      the emulmps Cobaya theory class.

    Raises:
      ValueError when emulmps is already imported from another folder.
    """
    import sys
    from pathlib import Path

    # The requested folder goes first on the import path, even when it
    # is already further down the list, so it wins over any other
    # emulmps checkout on the path.
    while str(code_dir) in sys.path:
        sys.path.remove(str(code_dir))
    sys.path.insert(0, str(code_dir))
    from emulmps.emulmps import emulmps as matter_theory
    # Python imports a module once per process. If an earlier call
    # imported emulmps from another folder, the import above returns
    # that copy, and the hashes below would describe code that never
    # ran; refuse instead.
    imported_file = Path(sys.modules["emulmps.emulmps"].__file__).resolve()
    if imported_file.parent != (Path(code_dir) / "emulmps").resolve():
        raise ValueError(
            f"emulmps is already imported from {imported_file.parent}, not "
            f"from the requested {code_dir}; check each emulator folder in "
            "a fresh Python process.",
        )
    return matter_theory


def _broad_window_points(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields and output filled
):
    """Keep the random draws whose CAMB sigma8 lies inside the window.

    Keep drawing until n_models points have CAMB sigma8 inside the
    window. Each candidate costs one CAMB reference evaluation; the CAMB
    route repeats it for the kept points. A restart reuses the kept
    points of the output folder; the provenance check of
    _write_comparison_metadata confirms they belong to the same
    settings. Rank zero draws and sends the result to every rank.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the point fields and output filled.

    Returns:
      (points, window_note): the kept points and the line recording how
      many draws were discarded.

    Raises:
      ValueError on every rank when rank zero failed.
    """
    import numpy as np

    output = run.output
    points = run.points
    window_note = ""
    window_error = None
    if 0 == run.rank:
        try:
            saved_points = output / "points.txt"
            saved_provenance = output / "provenance.txt"
            if saved_points.exists() and saved_provenance.exists():
                # the header line "# name name ..." gives the columns
                columns = saved_points.read_text().splitlines()[0].lstrip("#").split()
                points = []
                for row in np.loadtxt(saved_points, ndmin=2):
                    point = {}
                    for name, value in zip(columns, row):
                        point[name] = float(value)
                    points.append(point)
                window_note = ""
                for line in saved_provenance.read_text().splitlines():
                    if "random draws discarded" in line:
                        window_note += line + "\n"
            else:
                model = _sigma8_window_model(
                    settings=settings,
                    run=run,
                )
                try:
                    points, discarded = _window_draws(
                        settings=settings,
                        run=run,
                        model=model,
                    )
                finally:
                    model.close()
                window_note = (f"{discarded} random draws discarded: CAMB sigma8 outside "
                               f"the window {settings.sigma8_window}\n")
            print(
                window_note,
                end="",
                flush=True,
            )
        except Exception as error:
            window_error = (
                f"{type(error).__name__}: {error} "
                f"(sigma8 window {settings.sigma8_window})"
            )
    if settings.mpi_comm is not None:
        (
            points,
            window_note,
            window_error,
        ) = settings.mpi_comm.bcast(
            (
                points,
                window_note,
                window_error,
            ),
            root=0,
        )
    if window_error is not None:
        raise ValueError(window_error)
    return points, window_note


def _cocoa_relative_label(
    path,  # a file or folder, or None
    root,  # Cocoa root
):
    """Return the location of path relative to the Cocoa root, for the records.

    Arguments:
      path = a file or folder, or None.
      root = Cocoa root.

    Returns:
      the relative path text ("None" for None).
    """
    from pathlib import Path

    if path is None:
        return "None"
    return os.path.relpath(Path(path).resolve(), root.resolve())


def _write_comparison_metadata(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields and output filled
    inside,  # boolean array, True for points inside the EMUL2 support
    support_cuts,  # names of the EMUL2 support cuts
    window_note,  # line recording the sigma8-window draws, or ""
):
    """Write source.yaml, points.txt and provenance.txt, refusing a mismatched resume.

    A folder with earlier results resumes only when the parsed yaml,
    the points and the compared part of the provenance are the same: a
    resume must never mix vectors of two computations. The saved yaml
    text is a record only, so an edited comment does not stop a resume.

    Side effects (rank zero): creates the result folder and writes
    points.txt, source.yaml and provenance.txt.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the point fields and output filled.
      inside = boolean array, True for points inside the EMUL2 support.
      support_cuts = names of the EMUL2 support cuts.
      window_note = line recording the sigma8-window draws, or "".

    Returns:
      nothing.

    Raises:
      ValueError on every rank when the saved yaml, points or provenance
      differ, or when vectors exist without a provenance record.
    """
    import numpy as np

    output = run.output
    points = run.points
    metadata_error = None
    if 0 == run.rank:
        try:
            output.mkdir(parents=True, exist_ok=True)
            if (output / "source.yaml").exists():
                # Compare the parsed configurations: the saved text is a
                # record only, so an edited yaml comment does not stop a
                # resume, while any changed setting or prior does.
                from cobaya.yaml import yaml_load_file

                saved_source = yaml_load_file(str(output / "source.yaml"))
                if saved_source != yaml_load_file(str(run.source)):
                    raise ValueError(
                        "Saved YAML differs; choose a new --output directory.",
                    )
            columns = sorted(points[0])
            table = []
            for point in points:
                table.append([point[name] for name in columns])
            if (output / "points.txt").exists():
                previous = np.loadtxt(output / "points.txt", ndmin=2)
                if previous.shape != np.shape(table) or not np.array_equal(
                    previous,
                    table,
                ):
                    raise ValueError(
                        "Saved points differ; choose a new output directory.",
                    )
            np.savetxt(
                fname=output / "points.txt",
                X=table,
                header=" ".join(columns),
            )
            (output / "source.yaml").write_text(run.source.read_text())
            (
                provenance,
                receipt_text,
            ) = _comparison_provenance(
                settings=settings,
                run=run,
                inside=inside,
                support_cuts=support_cuts,
                window_note=window_note,
            )
            # provenance.txt = the compared computation, then the marker
            # line, then the receipt; only the text before the marker is
            # compared. A file from before this split has no marker: its
            # whole text is compared, so such a run cannot resume.
            marker = "# record only, not compared on resume:\n"
            previous_provenance = output / "provenance.txt"
            if not previous_provenance.exists() and any(output.glob("*_vectors.npy")):
                raise ValueError(
                    "Missing checkpoint provenance; use a fresh output directory.",
                )
            if previous_provenance.exists():
                # partition splits at the first marker: (before, marker, after)
                saved = previous_provenance.read_text().partition(marker)[0]
                if saved != provenance:
                    raise ValueError(
                        "Saved model provenance differs; choose a new output directory.",
                    )
            previous_provenance.write_text(provenance + marker + receipt_text)

        except Exception as error:
            metadata_error = f"{type(error).__name__}: {error}"
    if settings.mpi_comm is not None:
        metadata_error = settings.mpi_comm.bcast(metadata_error, root=0)
    if metadata_error is not None:
        raise ValueError(metadata_error)


def _comparison_provenance(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields and output filled
    inside,  # boolean array, True for points inside the EMUL2 support
    support_cuts,  # names of the EMUL2 support cuts
    window_note,  # line recording the sigma8-window draws, or ""
):
    """Write the provenance text of a comparison: settings, then file checksums.

    The compared part lists the settings and the SHA-256 checksum of
    every file the computation reads: the survey inputs (including the
    measured vector, whose score is checkpointed), the likelihood
    package, the compiled module, CAMB, the theory packages, the
    networks and the emulmps code. A Git revision survives local edits,
    so it goes to the record-only receipt, together with the test code
    (shared_test_units) and the EMUL2 yaml text: the test scripts do not
    change the computed vectors, and the support cuts the yaml defines
    are already compared in the settings.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the point fields and output filled.
      inside = boolean array, True for points inside the EMUL2 support.
      support_cuts = names of the EMUL2 support cuts.
      window_note = line recording the sigma8-window draws, or "".

    Returns:
      (provenance, receipt_text): the compared text and the record-only
      text.
    """
    import io
    import subprocess
    import sys
    from pathlib import Path

    import numpy as np

    project = run.project
    root = run.root
    code_dir = run.code_dir
    data_dir = run.data_dir
    info = run.info
    likelihood_name = run.likelihood_name
    emul2_path = run.emul2_path
    candidate_extra_args = settings.candidate_extra_args
    use_emulator_switch = settings.use_emulator_switch

    def source_label(path):
        """Record a location relative to Cocoa while retaining its checksum.

        A file of a test run's folder (the working copies) is named by
        its committed path (baseline_yamls.stable_path), so the compared
        provenance does not change from one run folder to the next.
        """
        from .baseline_yamls import stable_path

        return _cocoa_relative_label(
            path=stable_path(path),
            root=root,
        )

    with io.StringIO() as record:
        record.write(
            f"models={run.n_models}\nseed={settings.seed}\nlimit={settings.limit}\n",
        )
        record.write(
            f"effective emulator test bounds={run.test_bounds}; omegabh2 < 0.035\n",
        )
        record.write(
            f"EMUL2 example={source_label(emul2_path)}; support cuts={support_cuts}; "
            f"outside support (model_index)={np.flatnonzero(~inside).tolist()}\n",
        )
        record.write(
            f"sigma8 window (CAMB sigma8)={settings.sigma8_window}\n" + window_note,
        )
        if run.points_file is not None:
            record.write(
                f"explicit parameter table={source_label(run.points_path)}; "
                "seed unused\n",
            )
        record.write(
            f"mnu=0.06 eV; plain mead2020; CAMB extra_args={run.camb_args}\n",
        )
        if use_emulator_switch:
            record.write(
                "CAMB reference; EMUL2 candidate uses emulated distances and spectra\n",
            )
        else:
            record.write(
                "Diagnostic matter-power-only comparison with CAMB background "
                "and sigma8 on both routes; not a pass/fail\n",
            )
        record.write(
            f"candidate_extra_args={candidate_extra_args}; "
            f"native_selection={settings.select_vector is not None}\n",
        )
        record.write(
            f"use_emulator_switch={use_emulator_switch}; "
            f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}\n",
        )
        # receipt = the record-only part of provenance.txt: written
        # for the reader, never compared on resume. A Git revision
        # changes with any commit (a comment, a README), and the
        # test scripts below do not change the computed vectors.
        receipt = io.StringIO()
        for directory in (
            project,
            Path(__file__).resolve().parents[1],
            code_dir,
            data_dir,
        ):
            result = subprocess.run(
                [
                    "git",
                    "-C",
                    str(directory),
                    "rev-parse",
                    "HEAD",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            revision = (
                result.stdout.strip() if 0 == result.returncode else "unversioned"
            )
            receipt.write(f"{source_label(directory)}: {revision}\n")
        # A Git revision survives local edits. Hash the survey inputs,
        # including the measured vector (its score is checkpointed),
        # and the actual compiled module and networks selected here.
        files = set()
        options = info["likelihood"][likelihood_name]
        dataset_path = options.get("path")
        folder = project / "data" if dataset_path is None else root / dataset_path
        dataset = folder / options["data_file"]
        files.add(dataset)
        # the .dataset file lists the data files, one "key = file" line
        # each; a "#" starts a comment
        for line in dataset.read_text().splitlines():
            entry = line.split("#", 1)[0]
            if "=" in entry:
                value = entry.split("=", 1)[1].strip()
                if value and (folder / value).is_file():
                    files.add(folder / value)
        for value in options.values():
            if isinstance(value, str) and value and (root / value).is_file():
                files.add(root / value)
        # Cobaya expands likelihood defaults from the project's package.
        for pattern in ("*.yaml", "*.py"):
            files.update((project / "likelihood").glob(pattern))
        native = sys.modules[f"cosmolike_{project.name}_interface"]
        files.add(Path(native.__file__))
        camb_package = root / info["theory"]["camb"]["path"] / "camb"
        files.add(camb_package / "camblib.so")
        files.update(camb_package.glob("*.py"))
        for theory in info["theory"]:
            package = Path(__file__).resolve().parents[1] / "theory" / theory
            if package.is_dir():
                files.update(package.glob("*.py"))
                files.update(package.glob("*.yaml"))
        linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
        nonlinear = data_dir / "emulmps/w0wa_mead2020"
        networks = {
            "model_file": linear / "emulator_npce.keras",
            "metadata_file": linear / "metadata.joblib",
            "nl_model_file": nonlinear / "emulator_mead2020.keras",
            "nl_metadata_file": nonlinear / "metadata.joblib",
        }
        for key, path in networks.items():
            files.add(Path((candidate_extra_args or {}).get(key, path)))
        files.update((code_dir / "emulmps").rglob("*.py"))
        # Resuming compares the computation only: the files above
        # (survey data, likelihood, compiled module, CAMB, theory
        # packages, networks, emulmps code) and the settings
        # written before them. The test code (shared_test_units)
        # and the EMUL2 yaml text go to the record-only receipt:
        # the support cuts the yaml defines are already compared
        # in the settings above.
        for path in sorted(files):
            record.write(f"{source_label(path)} {sha256_of(path)}\n")
        record_only = []
        for filename in (
            "__init__.py",
            "harness.py",
            "common.py",
            "fisher.py",
            "emulator.py",
        ):
            record_only.append(Path(__file__).with_name(filename))
        if emul2_path is not None:
            record_only.append(emul2_path)
        for path in record_only:
            receipt.write(f"{source_label(path)} {sha256_of(path)}\n")
        provenance = record.getvalue()
        receipt_text = receipt.getvalue()
        receipt.close()
    return provenance, receipt_text


def _compare_routes(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields and output filled
    inside,  # boolean array, True for points inside the EMUL2 support
    support_reasons,  # per point, the support cuts it fails
    candidate_settings,  # Cobaya input of the candidate route
):
    """Evaluate the CAMB route, then the candidate route, at every point.

    Finish one model before initializing the next: the C library has one
    global state, and two live likelihood instances would make their
    setters and caches interfere with each other. Each route resumes
    from its checkpoint (_resume_route), evaluates the missing points in
    rounds of one point per rank, and saves the checkpoint after each
    round (_save_route_round). The candidate scores only points whose
    CAMB sigma8 lies inside the window; a failed CAMB row (NaN) stays
    scored, so it still counts as an incomplete reference.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the point fields and output filled.
      inside = boolean array [n_models], True inside the EMUL2 support.
      support_reasons = per point, the support cuts it fails.
      candidate_settings = Cobaya input of the candidate route.

    Returns:
      (vectors, loglikes, reference_precision, camb_sigma8,
      outside_window): {route: predictions [n_models, n_data]},
      {route: log-likelihoods [n_models]}, the native precision
      [n_data, n_data], CAMB sigma8 [n_models] (NaN when not read) and
      the boolean array [n_models] of points outside the window. NaN
      rows mark points not evaluated or failed.

    Side effects (rank zero): appends to status.txt, writes
    effective_reference.yaml, precision.npy and the checkpoints
    <route>_vectors.npy, <route>_loglikes.npy, <route>_done.npy and
    camb_sigma8.npy.
    """
    import copy
    import io
    from time import perf_counter

    import numpy as np
    from cobaya.yaml import yaml_dump

    mpi_comm = settings.mpi_comm
    rank = run.rank
    output = run.output
    n_models = run.n_models
    vectors = {}
    loglikes = {}
    reference_precision = None
    camb_sigma8 = None
    outside_window = None
    status = (output / "status.txt").open("a") if 0 == rank else io.StringIO()
    try:
        # Finish one model before initializing the next: the C library has
        # one global state. Holding two live likelihood instances would make
        # their setters and caches interfere with each other.
        for route in ("camb", "candidate"):
            route_start = perf_counter()
            if "camb" == route:
                route_settings = copy.deepcopy(run.info)
                if settings.use_emulator_switch:
                    route_settings["likelihood"][run.likelihood_name]["use_emulator"] = 0
            else:
                route_settings = candidate_settings
            model = _route_model(
                settings=settings,
                run=run,
                route=route,
                route_settings=route_settings,
            )
            likelihood = model.likelihood[run.likelihood_name]
            if 0 == rank and "camb" == route:
                effective_reference = yaml_dump(route_settings)
                (output / "effective_reference.yaml").write_text(effective_reference)
                print(f"Effective matched CAMB settings: {run.camb_args}", flush=True)
            (
                precision,
                reference_precision,
            ) = _route_precision(
                settings=settings,
                run=run,
                reference_precision=reference_precision,
            )
            (
                rows,
                loglike_rows,
                sigma8_rows,
                done,
            ) = _resume_route(
                settings=settings,
                run=run,
                route=route,
                n_data=len(precision),
            )
            reused = int(np.count_nonzero(done))

            def evaluate_point(job):
                """Evaluate one point (the call form run_jobs expects)."""
                return _evaluate_route_point(
                    settings=settings,
                    run=run,
                    route=route,
                    model=model,
                    likelihood=likelihood,
                    n_data=len(precision),
                    inside=inside,
                    support_reasons=support_reasons,
                    outside_window=outside_window,
                    camb_sigma8=camb_sigma8,
                    job=job,
                )

            # Use the same shared MPI job owner as the established DESI
            # Fisher driver. Small rounds let rank zero save checkpoints
            # between rounds, without another scheduling implementation.
            pending = np.flatnonzero(~done)
            rank_counts = [0] * run.size
            rank_seconds = [0.] * run.size
            for first in range(
                0,
                len(pending),
                run.size,
            ):
                # one job per rank: the tuple (point index,)
                jobs = [(int(index),) for index in pending[first:first + run.size]]
                if mpi_comm is None:
                    gathered = [evaluate_point(job) for job in jobs]
                else:
                    results, timings = run.run_jobs(
                        mpi_comm,
                        jobs,
                        evaluate_point,
                    )
                    if 0 == rank:
                        for owner, timing in enumerate(timings):
                            rank_counts[owner] += timing["jobs"]
                            rank_seconds[owner] += timing["seconds"]
                    gathered = list(results.values()) if 0 == rank else None
                _save_route_round(
                    settings=settings,
                    run=run,
                    route=route,
                    gathered=gathered,
                    rows=rows,
                    loglike_rows=loglike_rows,
                    sigma8_rows=sigma8_rows,
                    done=done,
                    status=status,
                )
            if mpi_comm is not None:
                (
                    rows,
                    loglike_rows,
                    sigma8_rows,
                ) = mpi_comm.bcast(
                    (
                        rows,
                        loglike_rows,
                        sigma8_rows,
                    ),
                    root=0,
                )
            vectors[route], loglikes[route] = rows, loglike_rows
            if "camb" == route:
                # The candidate scores only points whose CAMB sigma8 lies in
                # the window; a failed CAMB row (NaN) stays scored, so it
                # still counts as an incomplete reference.
                camb_sigma8 = sigma8_rows
                outside_window = np.zeros(n_models, dtype=bool)
                if settings.sigma8_window is not None:
                    lower, upper = (float(value) for value in settings.sigma8_window)
                    outside_window = (np.isfinite(camb_sigma8)
                                      & ((camb_sigma8 < lower) | (camb_sigma8 > upper)))
            if model is not None:
                model.close()
            if 0 == rank:
                elapsed = perf_counter() - route_start
                if mpi_comm is not None:
                    workloads = []
                    for count, seconds in zip(rank_counts, rank_seconds):
                        workloads.append((count, round(seconds, 2)))
                    print(f"MPI work for {route} (points, seconds) by rank: {workloads}",
                          flush=True)
                print(
                    f"{output.name} {route}: {elapsed:.3f} s; "
                    f"{n_models - reused} new points; {reused} reused.",
                    flush=True,
                )
    finally:
        status.close()
    return vectors, loglikes, reference_precision, camb_sigma8, outside_window


def _route_model(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun of this call
    route,  # "camb" or "candidate"
    route_settings,  # Cobaya input of this route
):
    """Build the model of one route on every rank and check its providers.

    The full EMUL2 candidate must take every quantity from the
    emulators (_verify_emul2_candidate); the CAMB route must derive
    sigma8 when a window is set. A failure on any rank stops every
    rank.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun of this call.
      route = "camb" or "candidate".
      route_settings = Cobaya input of this route.

    Returns:
      the live Cobaya model; the caller closes it.

    Raises:
      RuntimeError on every rank when any rank failed.
    """
    model = None
    model_error = None
    try:
        model = run.get_model(route_settings)
        if "candidate" == route and settings.use_emulator_switch:
            _verify_emul2_candidate(
                model=model,
                route_settings=route_settings,
                rank=run.rank,
            )
        if ("camb" == route and settings.sigma8_window is not None
                and "sigma8" not in model.parameterization.derived_params()):
            raise ValueError(
                "The sigma8 window needs sigma8 as a derived "
                "parameter of the benchmark.",
            )
    except Exception as error:
        model_error = f"{type(error).__name__}: {error}"
    errors = [model_error]
    if settings.mpi_comm is not None:
        errors = settings.mpi_comm.allgather(model_error)
    if any(error is not None for error in errors):
        if model is not None:
            model.close()
        raise RuntimeError(f"MPI model initialization failed: {errors}")
    return model


def _verify_emul2_candidate(
    model,  # the candidate's live Cobaya model
    route_settings,  # its Cobaya input
    rank,  # MPI rank (rank zero prints the confirmation)
):
    """Check that the full EMUL2 candidate never falls back to CAMB.

    The candidate must take distances from emulbaosn, P(k) and sigma8
    from emulmps, r_drag from emulrdrag, and H0 as a direct input; no
    CAMB theory may be present.

    Arguments:
      model = the candidate's live Cobaya model.
      route_settings = its Cobaya input.
      rank = MPI rank (rank zero prints the confirmation).

    Returns:
      nothing.

    Raises:
      ValueError naming the first quantity with another provider.
    """
    matter = model.theory["emulmps"]
    if matter._use_camb or any(
        type(theory).__module__.startswith("cobaya.theories.camb")
        for theory in model.theory.values()
    ):
        raise ValueError(
            "The EMUL2 comparison candidate resolved a CAMB backend",
        )
    providers = model.provider.requirement_providers
    expected = {
        "comoving_radial_distance": "emulbaosn",
        "Pk_interpolator": "emulmps",
        "rdrag": "emulrdrag",
    }
    for quantity, theory in expected.items():
        if providers.get(quantity) is not model.theory[theory]:
            raise ValueError(
                f"The EMUL2 candidate requires {theory} for {quantity}",
            )
    if "camb" in model.theory:
        raise ValueError("The EMUL2 candidate must not contain CAMB")
    if providers.get("sigma8_z", matter) is not matter:
        raise ValueError(
            "The EMUL2 candidate requires emulmps for sigma8_z",
        )
    if (
        "sigma8" in route_settings["params"]
            and "sigma8" not in matter.output_params
    ):
        raise ValueError(
            "The EMUL2 candidate must report sigma8 from emulmps",
        )
    if "H0" not in model.parameterization.input_params():
        raise ValueError(
            "Supply H0 directly in the fixed vector comparison",
        )
    if 0 == rank:
        print(
            "EMUL2 candidate providers verified: emulbaosn distance, "
            "emulmps P(k) and sigma8, emulrdrag, direct H0",
            flush=True,
        )


def _route_precision(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with output filled
    reference_precision,  # precision of the first route, or None
):
    """Read the native precision and check it against the saved one.

    The first route saves precision.npy, or compares with it on a
    resume; the second route must read the same matrix.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with output filled.
      reference_precision = precision of the first route, or None.

    Returns:
      (precision, reference_precision): this route's precision and the
      reference precision [n_data, n_data].

    Raises:
      RuntimeError on every rank when any rank read another precision.
    """
    import numpy as np

    output = run.output
    precision = np.asarray(settings.get_precision())
    precision_error = None
    try:
        if reference_precision is None:
            reference_precision = precision.copy()
            if 0 == run.rank:
                if (output / "precision.npy").exists():
                    np.testing.assert_array_equal(
                        np.load(output / "precision.npy"),
                        precision,
                    )
                else:
                    np.save(file=output / "precision.npy", arr=precision)
        else:
            np.testing.assert_array_equal(precision, reference_precision)
    except Exception as error:
        precision_error = f"{type(error).__name__}: {error}"
    errors = [precision_error]
    if settings.mpi_comm is not None:
        errors = settings.mpi_comm.allgather(precision_error)
    if any(error is not None for error in errors):
        raise RuntimeError(f"Saved/native precision differs: {errors}")
    return precision, reference_precision


def _resume_route(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with output and n_models filled
    route,  # "camb" or "candidate"
    n_data,  # length of a prediction (the precision size)
):
    """Load one route's checkpoint, or start an empty one.

    A row is done when its completion flag is set; without a flag file,
    a row with a finite vector and likelihood counts as done. Rank zero
    reads the files and sends the arrays to every rank.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with output and n_models filled.
      route = "camb" or "candidate".
      n_data = length of a prediction (the precision size).

    Returns:
      (rows, loglike_rows, sigma8_rows, done): predictions [n_models,
      n_data], log-likelihoods [n_models], CAMB sigma8 [n_models] (NaN
      when not evaluated) and completion flags [n_models].

    Raises:
      ValueError on every rank when a saved array has another shape.
    """
    import numpy as np

    output = run.output
    n_models = run.n_models
    rows = np.full((n_models, n_data), np.nan)
    loglike_rows = np.full(n_models, np.nan)
    # sigma8 of each CAMB reference evaluation (NaN when not evaluated)
    sigma8_rows = np.full(n_models, np.nan)
    done = np.zeros(n_models, dtype=bool)
    resume_error = None
    if 0 == run.rank:
        try:
            vector_path = output / f"{route}_vectors.npy"
            loglike_path = output / f"{route}_loglikes.npy"
            done_path = output / f"{route}_done.npy"
            sigma8_path = output / f"{route}_sigma8.npy"
            if "camb" == route and sigma8_path.exists():
                sigma8_rows = np.load(sigma8_path)
                if sigma8_rows.shape != (n_models,):
                    raise ValueError(
                        "Saved CAMB sigma8 values have another shape.",
                    )
            if vector_path.exists() and loglike_path.exists():
                saved_rows = np.load(vector_path)
                saved_loglikes = np.load(loglike_path)
                if (
                    saved_rows.shape != rows.shape
                        or saved_loglikes.shape != loglike_rows.shape
                ):
                    raise ValueError(
                        "Saved comparison checkpoint has another shape.",
                    )
                rows, loglike_rows = saved_rows, saved_loglikes
                done = (np.all(np.isfinite(rows), axis=1)
                        & np.isfinite(loglike_rows))
                if done_path.exists():
                    saved_done = np.load(done_path)
                    if saved_done.shape != done.shape:
                        raise ValueError(
                            "Saved completion flags have another shape.",
                        )
                    done = saved_done.astype(bool)
        except Exception as error:
            resume_error = f"{type(error).__name__}: {error}"
    if settings.mpi_comm is not None:
        resume_error = settings.mpi_comm.bcast(resume_error, root=0)
        (
            rows,
            loglike_rows,
            sigma8_rows,
            done,
        ) = settings.mpi_comm.bcast(
            (
                rows,
                loglike_rows,
                sigma8_rows,
                done,
            ),
            root=0,
        )
    if resume_error is not None:
        raise ValueError(resume_error)
    return rows, loglike_rows, sigma8_rows, done


def _evaluate_route_point(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields filled
    route,  # "camb" or "candidate"
    model,  # the route's live Cobaya model
    likelihood,  # its project likelihood
    n_data,  # length of a prediction (the precision size)
    inside,  # boolean array, True inside the EMUL2 support
    support_reasons,  # per point, the support cuts it fails
    outside_window,  # boolean array outside the sigma8 window (candidate)
    camb_sigma8,  # CAMB sigma8 per point (candidate)
    job,  # the tuple (point index,)
):
    """Evaluate one route at one point and return its row of the checkpoint.

    A point outside the EMUL2 support, or (candidate route) outside the
    sigma8 window, is not evaluated. A failure is kept as a NaN row:
    never reuse a previous vector, redraw a point, or count a rejection
    as a pass. The saved vector is scored again through the same
    likelihood; a disagreement means the repeated getter changed state,
    and such a row is invalid, not an emulator accuracy result.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the point fields filled.
      route = "camb" or "candidate".
      model = the route's live Cobaya model.
      likelihood = its project likelihood.
      n_data = length of a prediction (the precision size).
      inside = boolean array [n_models], True inside the EMUL2 support.
      support_reasons = per point, the support cuts it fails.
      outside_window = boolean array [n_models] outside the sigma8
        window; read by the candidate route only (None for CAMB).
      camb_sigma8 = CAMB sigma8 per point; read by the candidate route
        only (None for CAMB).
      job = the tuple (point index,).

    Returns:
      (index, vector or None, log-likelihood, status message, sigma8):
      sigma8 is read on the CAMB route with a window, else NaN.
    """
    import numpy as np

    n_models = run.n_models
    index = job[0]
    point = run.points[index]
    vector = None
    loglike = np.nan
    sigma8 = np.nan
    if not inside[index]:
        return (
            index,
            None,
            loglike,
            f"{route} cosmology {index + 1}/{n_models}: outside emulator "
            f"support ({', '.join(support_reasons[index])}), not scored",
            sigma8,
        )
    if "candidate" == route and outside_window[index]:
        return (
            index,
            None,
            loglike,
            f"{route} cosmology {index + 1}/{n_models}: outside the sigma8 "
            f"window (CAMB sigma8 {camb_sigma8[index]:.6g}), not scored",
            sigma8,
        )
    try:
        posterior = model.logposterior(params_values=point, cached=False)
        if not np.isfinite(posterior.loglike):
            raise ValueError(
                "Nonfinite likelihood; no current prediction accepted.",
            )
        if hasattr(likelihood, "last_datavector"):
            # The uncached posterior call just evaluated this
            # vector, including any Python stochastic templates.
            # Retain it without repeating expensive native setters.
            vector = np.array(likelihood.last_datavector, copy=True)
        else:
            # to_input(dict) changes Cobaya's internal sampled
            # ordering. Its canonical check prevents assigning
            # values to the wrong names on the next evaluation.
            inputs = model.parameterization.to_input(
                sampled_params_values=model.parameterization.check_sampled(
                    point,
                ),
            )
            vector = np.asarray(likelihood.get_datavector(**inputs))
        if 1 != vector.ndim or not np.all(np.isfinite(vector)):
            raise ValueError("Prediction shape or finite-value check failed.")
        # Re-score the saved vector through the same likelihood.
        # A disagreement means the repeated getter changed state;
        # such a row is invalid, not an emulator accuracy result.
        repeated_loglike = likelihood.compute_logp(datavector=vector)
        if not np.isclose(
            a=repeated_loglike,
            b=posterior.loglike,
            rtol=1.e-12,
            atol=1.e-8,
        ):
            raise ValueError(
                "Saved prediction does not reproduce its likelihood.",
            )
        if settings.select_vector is not None:
            vector = np.asarray(settings.select_vector(vector))
        if vector.shape != (n_data,) or not np.all(
            np.isfinite(vector),
        ):
            raise ValueError(
                "Selected prediction does not match its precision.",
            )
        loglike = posterior.loglike
        if "camb" == route and settings.sigma8_window is not None:
            # sigma8 for the window; a failed read leaves NaN
            # (scored) and never discards the vector
            try:
                derived = dict(
                    zip(
                        model.parameterization.derived_params(),
                        posterior.derived,
                    ),
                )
                sigma8 = float(derived["sigma8"])
            except Exception:
                sigma8 = np.nan
        message = f"{route} cosmology {index + 1}/{n_models}: evaluated"
    except Exception as error:
        vector = None
        loglike = np.nan
        sigma8 = np.nan
        # Keep the failed row as NaN. Never reuse a previous
        # vector, redraw a point, or count a rejection as a pass.
        message = f"{route} cosmology {index + 1}/{n_models}: FAILED {type(error).__name__}: {error}"
    return (
        index,
        vector,
        loglike,
        message,
        sigma8,
    )


def _save_route_round(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with output filled
    route,  # "camb" or "candidate"
    gathered,  # results of _evaluate_route_point (rank zero), else None
    rows,  # predictions [n_models, n_data], updated in place
    loglike_rows,  # log-likelihoods [n_models], updated in place
    sigma8_rows,  # CAMB sigma8 [n_models], updated in place
    done,  # completion flags [n_models], updated in place
    status,  # open status.txt (rank zero) or a text buffer
):
    """Store one round's results and save the route's checkpoint (rank zero).

    Side effects (rank zero): fills the rows of the arrays in place,
    prints and appends each status message, and saves
    <route>_vectors.npy, <route>_loglikes.npy, <route>_done.npy and,
    for the CAMB route, camb_sigma8.npy.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with output filled.
      route = "camb" or "candidate".
      gathered = results of _evaluate_route_point on rank zero (None
        entries come from idle ranks), None on other ranks.
      rows, loglike_rows, sigma8_rows, done = the checkpoint arrays,
        updated in place.
      status = open status.txt (rank zero) or a text buffer.

    Returns:
      nothing.

    Raises:
      RuntimeError on every rank when rank zero failed to save.
    """
    import numpy as np

    output = run.output
    checkpoint_error = None
    if 0 == run.rank:
        try:
            for item in gathered:
                if item is None:
                    continue
                (
                    index,
                    vector,
                    loglike,
                    message,
                    sigma8,
                ) = item
                if vector is not None:
                    rows[index] = vector
                    loglike_rows[index] = loglike
                    sigma8_rows[index] = sigma8
                done[index] = True
                print(message, flush=True)
                status.write(message + "\n")
            status.flush()
            np.save(output / f"{route}_vectors.npy", rows)
            np.save(output / f"{route}_loglikes.npy", loglike_rows)
            np.save(output / f"{route}_done.npy", done)
            if "camb" == route:
                np.save(output / "camb_sigma8.npy", sigma8_rows)
        except Exception as error:
            checkpoint_error = f"{type(error).__name__}: {error}"
    if settings.mpi_comm is not None:
        checkpoint_error = settings.mpi_comm.bcast(checkpoint_error, root=0)
    if checkpoint_error is not None:
        raise RuntimeError(checkpoint_error)


# ---------------------------------------------------------------------
# Stage 5: records and plots
# ---------------------------------------------------------------------


def _write_comparison_records(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields and output filled
    vectors,  # {route: predictions [n_models, n_data]}
    loglikes,  # {route: log-likelihoods [n_models]}
    reference_precision,  # native precision [n_data, n_data]
    inside,  # boolean array, True inside the EMUL2 support
    support_reasons,  # per point, the support cuts it fails
    camb_sigma8,  # CAMB sigma8 [n_models]
    outside_window,  # boolean array outside the sigma8 window
    window_note,  # line recording the sigma8-window draws, or ""
):
    """Score every point and write the comparison records (rank zero).

    The score of point k is the prediction distance
    delta_chi2_k = r_k^T C^-1 r_k, with r_k = m_candidate - m_CAMB and
    C^-1 the native precision. A point passes when it is scored (inside
    the support and the window), finite, nonnegative and below limit.
    likelihood_relevance.txt compares each point's CAMB likelihood with
    the best saved point: prior draws include points that fit the data
    very poorly, which matters before an error is read as relevant to
    inference. That is neither a profile likelihood nor a marginalized
    exclusion test.

    Side effects:
      writes distances.txt, likelihood_relevance.txt and summary.txt.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun with the point fields and output filled.
      vectors = {route: predictions [n_models, n_data]}.
      loglikes = {route: log-likelihoods [n_models]}.
      reference_precision = native precision [n_data, n_data].
      inside = boolean array [n_models], True inside the EMUL2 support.
      support_reasons = per point, the support cuts it fails.
      camb_sigma8 = CAMB sigma8 [n_models].
      outside_window = boolean array [n_models] outside the window.
      window_note = line recording the sigma8-window draws, or "".

    Returns:
      (summary, distances, finite, passed, scored, finite_reference):
      the summary text so far, delta_chi2 [n_models], its finite mask,
      the pass mask, the scored mask and the finite-CAMB-likelihood mask.
    """
    import numpy as np

    output = run.output
    n_models = run.n_models
    limit = settings.limit
    use_emulator_switch = settings.use_emulator_switch
    sigma8_window = settings.sigma8_window
    residuals = vectors["candidate"] - vectors["camb"]
    # distances[i] = residuals[i] @ precision @ residuals[i], one
    # quadratic form per point (einsum sums over j and k)
    distances = np.einsum(
        "ij,jk,ik->i",
        residuals,
        reference_precision,
        residuals,
    )
    finite = np.isfinite(distances)
    log_weights = loglikes["camb"] - loglikes["candidate"]
    # Scored points: inside the emulator support and the sigma8 window.
    scored = inside & ~outside_window
    passed = finite & scored & (0.0 <= distances) & (distances < limit)
    counts = _matter_emulator_score_counts(distances, scored, limit)
    result_table = np.column_stack(
        (
            np.arange(n_models),
            distances,
            passed.astype(int),
            log_weights,
            inside.astype(int),
            camb_sigma8,
            (~outside_window).astype(int),
        ),
    )
    # The diagnostic never passes or fails; its column says so.
    verdict = (
        "passes_strict_limit" if use_emulator_switch else "below_limit_diagnostic"
    )
    np.savetxt(
        fname=output / "distances.txt",
        X=result_table,
        header=f"model_index delta_chi2 {verdict} log_L_CAMB_minus_log_L_emulator "
               "inside_emulator_support CAMB_sigma8 inside_sigma8_window",
    )
    # Prior draws include points that fit the data very poorly. Compare their
    # CAMB likelihoods with the best saved point before interpreting an error
    # as relevant to inference. Each row supplies its nuisance coordinates.
    # This is neither a profile likelihood nor a marginalized exclusion test.
    fit_penalty = np.full(n_models, np.nan)
    finite_reference = np.isfinite(loglikes["camb"])
    if finite_reference.any():
        best_loglike = np.max(loglikes["camb"][finite_reference])
        fit_penalty[finite_reference] = -2.0 * (
            loglikes["camb"][finite_reference] - best_loglike
        )
    np.savetxt(
        fname=output / "likelihood_relevance.txt",
        X=np.column_stack(
            (
                np.arange(n_models),
                loglikes["camb"],
                fit_penalty,
                distances,
            ),
        ),
        header="index logL_CAMB prescribed_nuisance_fit_penalty emulator_vector_error",
    )
    n_scored = counts["scored"]
    if use_emulator_switch:
        summary = f"{counts['passed']}/{n_scored} pass delta_chi2 < {limit}"
    else:
        summary = (
            f"{counts['passed']}/{n_scored} below delta_chi2 < {limit} (diagnostic)"
        )
    summary += f"; {counts['nonfinite']} nonfinite\n"
    if not inside.all():
        failed_cuts = {}
        for index in np.flatnonzero(~inside):
            failed_cuts[int(index)] = support_reasons[index]
        summary += (f"{int((~inside).sum())} outside emulator support, not scored: "
                    f"model_index {np.flatnonzero(~inside).tolist()}, "
                    f"failed cuts {failed_cuts} of {run.emul2_path.name}\n")
    summary += window_note
    if (
        sigma8_window is not None
            and (run.points_file is not None or outside_window.any())
    ):
        lower, upper = (float(value) for value in sigma8_window)
        summary += (f"{int(outside_window.sum())} outside the sigma8 window "
                    f"[{lower}, {upper}] (CAMB sigma8), not scored: "
                    f"model_index {np.flatnonzero(outside_window).tolist()}\n")
    if not use_emulator_switch:
        summary = ("Diagnostic: matter-power-only error (CAMB background and sigma8); "
                   "not a pass/fail. Compare with the full EMUL2 route.\n" + summary)
    if counts["median"] is not None:
        summary += (
            f"median={counts['median']:.9g}; "
            f"maximum={counts['maximum']:.9g}\n"
        )
    for threshold in (
        0.2,
        0.5,
        1.0,
        4.0,
    ):
        count = counts["below"][threshold]
        summary += f"delta_chi2 < {threshold}: {count}/{n_scored}\n"
    summary += f"delta_chi2 >= 4: {counts['at_least_four']}/{n_scored}\n"
    (output / "summary.txt").write_text(summary)
    return summary, distances, finite, passed, scored, finite_reference


def _focused_table_input(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun of this call
):
    """Check the focused table before its comparison runs (rank zero).

    The focused sample must hold focused_models rows, 13 inside the joint
    68% Fisher region and 12 between 68% and 95%. A saved reference
    folder defines the region (reference.json, bounded covariance); a
    table drawn in this run carries the record of
    draw_matter_emulator_focused_points (focused_selection.json).

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun of this call.

    Returns:
      (local_input, setup_error), the same on every rank: the focused
      table to compare, or None (no table, or a failed check), and the
      reason the check failed, or None.
    """
    from pathlib import Path

    import numpy as np

    local_input = None
    setup_error = None
    if (0 == run.rank and 0 < settings.focused_models
            and settings.local_points_file is not None):
        try:
            local_input = settings.local_points_file
            supplied = np.atleast_1d(np.genfromtxt(local_input, names=True))
            if len(supplied) != settings.focused_models:
                raise ValueError("Focused table row count differs from focused_models.")
            # The focused sample must hold 13 rows inside the joint 68%
            # Fisher region and 12 between 68% and 95%. A saved reference
            # folder defines the region (reference.json, bounded
            # covariance); a table drawn in this run carries the record
            # of draw_matter_emulator_focused_points.
            folder = Path(local_input).parent
            if (folder / "reference.json").is_file():
                check_reference_focused_table(table=local_input, reference=folder)
            else:
                import json

                selection_path = folder / "focused_selection.json"
                if not selection_path.is_file():
                    raise ValueError(
                        f"{local_input}: no reference.json or focused_selection.json "
                        "next to the focused table defines its Fisher region.",
                    )
                selection = json.loads(selection_path.read_text())
                if ((FOCUSED_INNER, FOCUSED_SHELL)
                        != (selection["inner_count"], selection["shell_count"])
                        or FOCUSED_INNER != sum(selection["inner"])):
                    raise ValueError(
                        f"{selection_path}: the focused sample needs "
                        f"{FOCUSED_INNER} inner and {FOCUSED_SHELL} shell rows.",
                    )
        except Exception as error:
            local_input = None
            setup_error = f"{type(error).__name__}: {error}"
    if settings.mpi_comm is not None:
        local_input, setup_error = settings.mpi_comm.bcast(
            (local_input, setup_error),
            root=0,
        )
    return local_input, setup_error


def _finish_comparison(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun of this call
    scores,  # the tuple _write_comparison_records returns
    camb_sigma8,  # CAMB sigma8 [n_models]
    reference,  # saved Fisher reference, or None
    reference_note,  # its quality note or unavailability reason
    local_input,  # focused table that was compared, or None
    setup_error,  # reason the focused check failed, or None
    focused_failed,  # failures of the focused comparison
):
    """Draw the figure, close the summary and return the verdict (rank zero).

    The figure (plot_matter_emulator_fisher) needs the saved reference's
    contours; a failed figure is reported in the summary, never raised.
    The comparison is incomplete when a requested row has no eligible
    CAMB reference (_matter_emulator_reference_complete) or no
    candidate distance is finite and nonnegative.

    Side effects:
      writes fisher/contours.json and the figure (with a reference),
      rewrites summary.txt and prints it.

    Arguments:
      settings = MatterEmulatorCheckSettings of this call.
      run = _PriorCheckRun of this call.
      scores = (summary, distances, finite, passed, scored,
        finite_reference) of _write_comparison_records.
      camb_sigma8 = CAMB sigma8 [n_models].
      reference = saved Fisher reference, or None.
      reference_note = its quality note or unavailability reason.
      local_input = focused table that was compared, or None.
      setup_error = reason the focused check failed, or None.
      focused_failed = failures of the focused comparison.

    Returns:
      with advisory or the diagnostic, 1 for an incomplete calculation
      else 0; otherwise the number of rows that did not pass, plus one
      for a failed focused check, plus the focused failures.
    """
    from time import perf_counter

    import numpy as np

    (
        summary,
        distances,
        finite,
        passed,
        scored,
        finite_reference,
    ) = scores
    output = run.output
    n_models = run.n_models
    if setup_error is not None:
        summary += f"Focused setup FAILED {setup_error}\n"
    elif local_input is not None:
        summary += (
            f"Focused comparison: {settings.focused_models} points; "
            "see local/summary.txt.\n"
        )
    elif settings.focused_models:
        summary += "Focused table unavailable; only the supplied broad points were compared.\n"
    summary += reference_note + "\n"
    contour_file = output / "fisher" / "contours.json"
    if reference is not None and reference.get("contours") is not None:
        try:
            plot_start = perf_counter()
            contour_file.parent.mkdir(exist_ok=True)
            _write_matter_emulator_json(contour_file, reference["contours"])
            project_name = settings.project_name
            if project_name is None:
                project_name = run.project.name
            local_points = None
            local_distances = None
            if local_input is not None:
                local_points = output / "local/points.txt"
                local_distances = output / "local/distances.txt"
            plot_matter_emulator_fisher(
                output=contour_file.parent,
                points_file=output / "points.txt",
                distances_file=output / "distances.txt",
                project_name=project_name,
                local_points_file=local_points,
                local_distances_file=local_distances,
                pairs=settings.plot_pairs,
            )
            print(
                f"Saved Fisher contour replot: {perf_counter() - plot_start:.3f} s.",
                flush=True,
            )
        except Exception as error:
            summary += f"Fisher plot unavailable: {type(error).__name__}: {error}\n"
    complete = _matter_emulator_reference_complete(
        scored,
        finite_reference,
        camb_sigma8,
        settings.sigma8_window,
    )
    if not complete.all():
        summary += (f"Incomplete reference: {int(complete.sum())}/{n_models} "
                    f"requested rows eligible; missing indices "
                    f"{np.flatnonzero(~complete).tolist()}.\n")
    any_candidate = np.any(complete & finite & (0.0 <= distances))
    if not any_candidate:
        summary += "No eligible finite nonnegative prediction distances.\n"
    calculation_failed = bool(
        setup_error or focused_failed or not complete.all() or not any_candidate
    )
    (output / "summary.txt").write_text(summary)
    print(summary, flush=True)
    # The matter-power-only diagnostic reports errors but never fails on them.
    if settings.advisory or not settings.use_emulator_switch:
        return int(calculation_failed)
    return (
        int((~(passed & complete)).sum())
            + int(setup_error is not None) + focused_failed
    )


def bounded_fisher_summary(
    fisher_dir,  # folder with fisher.npz and bounded_samples.npz of one calibration
):
    """Return the Fisher summary of a fresh calibration (center, covariance, bounds).

    The summary defines the focused region, exactly as a saved reference
    folder does (common.load_reference_focused_summary): the Fisher
    center and the covariance of the Fisher Gaussian restricted to the
    prior bounds. The covariance is the weighted covariance of the
    bounded samples, with the formula freeze_matter_emulator_reference
    writes to bounded_covariance.txt (rows of positive weight only).

    Arguments:
      fisher_dir = folder with fisher.npz and bounded_samples.npz.

    Returns:
      dict with "names", "center", "covariance", "lower", "upper"
      (float64 arrays in the Fisher name order).

    Raises:
      ValueError when the bounded sampling did not converge, the two
      files name different coordinates, too few samples have a positive
      weight for a covariance, or a positively weighted sample is
      nonfinite.
    """
    from pathlib import Path
    import numpy as np

    fisher_dir = Path(fisher_dir)
    with np.load(fisher_dir / "fisher.npz") as record:
        names = record["names"].tolist()
        center = record["center"].astype(np.float64)
        lower = record["lower"].astype(np.float64)
        upper = record["upper"].astype(np.float64)
    with np.load(fisher_dir / "bounded_samples.npz") as samples:
        if not bool(samples["sampling_valid"]):
            raise ValueError("The saved bounded Fisher contour is unresolved.")
        if samples["names"].tolist() != names:
            raise ValueError(
                f"{fisher_dir}: fisher.npz and bounded_samples.npz names differ.",
            )
        weights = samples["weights"]
        # a NaN weight compares False, so it is left out with the zero
        # and negative weights
        positive = 0 < weights
        count = int(np.count_nonzero(positive))
        # a covariance of d coordinates needs more than d weighted rows;
        # with fewer it is singular and no Gaussian proposal exists
        if count <= len(names):
            raise ValueError(
                f"Too few positively weighted bounded Fisher samples in {fisher_dir}: "
                f"{count} for a covariance of {len(names)} coordinates; rerun the "
                "bounded sampling with a larger sample power.",
            )
        values = samples["values"][positive]
        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{fisher_dir}: a positively weighted bounded Fisher sample is "
                "nonfinite, so the covariance is undefined; rerun the bounded "
                "sampling.",
            )
        normalized = weights[positive] / weights[positive].sum()
    centered = values - normalized @ values
    covariance = centered.T @ (normalized[:, None] * centered)
    return {
        "names": names,
        "center": center,
        "covariance": covariance,
        "lower": lower,
        "upper": upper,
    }


# The analysis box of the focused draws, as the text of the draw record:
# {parameter name: its cut}. A cut applies only to a name the drawn point
# carries (a Fisher coordinate or a benchmark value); the checks
# themselves are written out in check_row below.
FOCUSED_ANALYSIS_BOX = {
    "omegam": "0.2 < Omega_m < 0.475",
    "ns": "0.89 <= ns <= 1.04",
    "As_1e9": "1e9 As <= 3.5",
}


def draw_matter_emulator_focused_points(
    summary,  # Fisher summary: names, center, covariance, lower, upper
    destination,  # folder receiving the table and its records
    seed=10137,  # seed of the Gaussian proposals of the focused draw
    base_point=None,  # benchmark values for coordinates omitted from the Fisher
    prior_info=None,  # benchmark Cobaya configuration whose hard priors apply
    support_example=None,  # matched EMUL2 YAML with exact emulator_* priors
    support_info=None,  # benchmark configuration for fixed support coordinates
    window_check=None,  # callable testing exact CAMB sigma8 at one joint point
    window_label=None,  # human-readable CAMB window for the provenance text
    window_comm=None,  # MPI communicator for the CAMB checks only
    window_batch=None,  # Fisher driver checks proposed points in order
):
    """Save the focused draws of a Fisher summary: 13 inner and 12 shell rows.

    The focused region is defined by the Fisher center and covariance
    only (summary; for a saved reference, reference.json and
    bounded_covariance.txt). The draw is the shared draw_focused_rows
    (common.py) with the Gaussian proposal of the matched w0wa bank:
    row = center + L g, with L the Cholesky factor of the covariance and
    g standard normals, so r2 = g.g sorts each proposal into the inner
    group (inside the joint 68% region) or the shell group (between 68%
    and 95%). Seeded proposals make the table a function of the summary,
    the cuts and the seed.

    A proposal must pass, in this order (the reason names are counted in
    focused_selection.json):
      "bounds"             the Fisher prior bounds (summary lower/upper);
      "analysis_box"       0.2 < Omega_m < 0.475, 0.89 <= ns <= 1.04,
                           1e9 As <= 3.5 (FOCUSED_ANALYSIS_BOX), each
                           for a name the point carries; a warning is
                           printed when it carries none of them;
      "baryon_density"     Omega_b h^2 < 0.035 (fixed omegab or H0 taken
                           from base_point);
      "prior"              the hard priors of prior_info (Cobaya),
                           external cuts included;
      "emul2_support"      the matched EMUL2 support caps;
      "camb_sigma8_window" CAMB sigma8 inside the window (the expensive
                           check, run only for a proposal whose group
                           still has room).
    Selection never uses emulator errors or observed-data fit scores.
    These are local Fisher draws, not samples from an inferred posterior.

    Arguments:
      summary = dict with "names", "center", "covariance", "lower",
                "upper" (load_reference_focused_summary or
                bounded_fisher_summary).
      destination = folder receiving the table and its records.
      seed = seed of the Gaussian proposals.
      base_point = benchmark coordinates for parameters absent from the Fisher.
      prior_info = benchmark Cobaya configuration whose hard priors apply.
      support_example = matched EMUL2 example whose emulator_* priors define support.
      support_info = benchmark configuration for fixed cut coordinates.
      window_check = optional exact CAMB sigma8 test of one joint point
                     (True inside the window).
      window_label = description of the exact CAMB window when it is checked.
      window_comm = optional communicator for distributing independent sigma8 checks.
      window_batch = root-only batch check instead of window_check and window_comm.

    Returns:
      path of focused_points.txt; the file contains named parameter columns
      (all base_point names when base_point is given, else the Fisher names).

    Side effects:
      Writes focused_points.txt, focused_definition.txt and
      focused_selection.json (seed, limits, group flags, r2, proposal
      numbers, rejections) in destination.

    Raises:
      ValueError for inconsistent arguments, or a walk that cannot fill
      both groups (draw_focused_rows).
    """
    from pathlib import Path
    import json
    import numpy as np
    from .common import draw_focused_rows

    destination = Path(destination)
    if (support_example is None) != (support_info is None):
        raise ValueError("EMUL2 support example and benchmark info must be supplied together.")
    if support_example is not None and base_point is None:
        raise ValueError("EMUL2 support filtering needs the full benchmark point.")
    if window_batch is not None and (window_comm is not None or window_check is not None):
        raise ValueError("Supply only one focused CAMB window check.")
    if (window_check is not None or window_batch is not None) and not window_label:
        raise ValueError("A focused CAMB window check needs a provenance label.")
    names = list(summary["names"])
    center = np.asarray(summary["center"], dtype=np.float64)
    lower = np.asarray(summary["lower"], dtype=np.float64)
    upper = np.asarray(summary["upper"], dtype=np.float64)
    root = np.linalg.cholesky(np.asarray(summary["covariance"], dtype=np.float64))
    if base_point is not None and not set(names).issubset(base_point):
        raise ValueError("Fisher columns are missing from the benchmark point.")
    # the analysis-box cuts that apply: those of the names a drawn point
    # carries (the Fisher names and, when given, the benchmark names)
    point_names = list(names)
    if base_point is not None:
        point_names = list(base_point)
    box_cuts = []
    for name, cut in FOCUSED_ANALYSIS_BOX.items():
        if name in point_names:
            box_cuts.append(cut)
    box_text = "no analysis box"
    if box_cuts:
        box_text = ", ".join(box_cuts)
    else:
        print(
            f"Warning: the focused points carry none of {list(FOCUSED_ANALYSIS_BOX)}; "
            "no analysis-box cut applies to the draw.",
            flush=True,
        )
    prior = None
    if prior_info is not None:
        from cobaya.parameterization import Parameterization
        from cobaya.prior import Prior

        prior = Prior(
            parameterization=Parameterization(info_params=prior_info["params"]),
            info_prior=prior_info.get("prior"),
        )

    def as_point(row):
        # the full benchmark point with the Fisher coordinates of row
        point = dict(zip(names, row, strict=True))
        if base_point is not None:
            point = base_point | point
        return point

    decisions = {}
    window_rejections = [0]
    window_budget = 20 * (FOCUSED_INNER + FOCUSED_SHELL)

    def check_row(row):
        # "" when the row passes every cut, else the name of the first cut
        # it fails (the order of the docstring)
        if np.any(row < lower) or np.any(row > upper):
            return "bounds"
        point = as_point(row)
        if "omegam" in point and not 0.2 < point["omegam"] < 0.475:
            return "analysis_box"
        if "ns" in point and not 0.89 <= point["ns"] <= 1.04:
            return "analysis_box"
        if "As_1e9" in point and not point["As_1e9"] <= 3.5:
            return "analysis_box"
        if "omegab" in point and "H0" in point:
            if not _emulator_baryon_density_allowed(point["omegab"], point["H0"]):
                return "baryon_density"
        if prior is not None:
            # the sampled values in the Cobaya prior order
            sampled = []
            for name in prior.params:
                sampled.append(point[name])
            if not np.isfinite(prior.logps(x=np.asarray(sampled))).all():
                return "prior"
        if support_example is not None:
            inside, _ = _matter_emulator_support(support_example, [point], support_info)
            if not inside[0]:
                return "emul2_support"
        if window_check is None and window_batch is None:
            return ""
        if window_comm is None and window_batch is None:
            accepted = window_check(point)
        else:
            accepted = decisions.get(row.tobytes(), True)
        if not accepted:
            window_rejections[0] += 1
            if window_rejections[0] > window_budget:
                raise ValueError("Too few focused Fisher draws inside CAMB window.")
            return "camb_sigma8_window"
        return ""

    # Propose a complete bank before running CAMB. If a point fails the
    # window, replay the same proposal stream with its rejection known.
    # Only the final walk counts proposals and rejections in the record.
    while True:
        window_rejections[0] = 0
        drawn = draw_focused_rows(
            proposal={
                "kind": "gaussian",
                "center": center,
                "root": root,
                "root_of": "covariance",
            },
            check_row=check_row,
            seed=seed,
        )

        if window_batch is None and (window_comm is None or window_check is None):
            break
        pending = []
        for row in drawn["rows"]:
            if row.tobytes() not in decisions:
                pending.append(row)
        if not pending:
            break
        if window_batch is not None:
            accepted = window_batch([as_point(row) for row in pending])
            for row, keep in zip(pending, accepted, strict=True):
                decisions[row.tobytes()] = keep
        else:
            rank = window_comm.Get_rank()
            size = window_comm.Get_size()
            local = {}
            for row in pending[rank::size]:
                local[row.tobytes()] = window_check(as_point(row))
            for part in window_comm.allgather(local):
                decisions.update(part)
        if all(decisions[row.tobytes()] for row in pending):
            break

    # Write the table, its definition and the selection record.
    columns = names
    rows = drawn["rows"]
    if base_point is not None:
        columns = sorted(base_point)
        result = []
        for row in rows:
            point = as_point(row)
            result.append([point[name] for name in columns])
        rows = result
    destination.mkdir(parents=True, exist_ok=True)
    table = destination / "focused_points.txt"
    np.savetxt(
        fname=table,
        X=rows,
        header=" ".join(columns),
    )
    cuts = []
    if support_example is not None:
        cuts = sorted(_matter_emulator_support(support_example, [], support_info)[1])
    (destination / "focused_definition.txt").write_text(
        f"Gaussian Fisher draws; {FOCUSED_INNER} inside the joint 68% region "
        f"(r2 <= {drawn['inner_limit']:.8g}) and {FOCUSED_SHELL} between 68% "
        f"and 95% (r2 <= {drawn['joint_95_limit']:.8g}); seed={seed}.\n"
        "row = center + L g with C = L L^T the bounded Fisher covariance; "
        f"chi2 dimension {len(names)}.\n"
        f"Cuts in order: Fisher bounds; {box_text}; omegabh2 < 0.035; "
        "benchmark hard priors; "
        f"EMUL2 support {cuts}; {window_label or 'no CAMB sigma8 window'}.\n"
        "No selection on emulator error. "
        "Both theories evaluate every saved coordinate at the same value.\n",
    )
    selection = {
        "seed": seed,
        "inner_count": FOCUSED_INNER,
        "shell_count": FOCUSED_SHELL,
        "inner_limit": drawn["inner_limit"],
        "joint_95_limit": drawn["joint_95_limit"],
        "support_cuts": cuts,
        "sigma8_window": window_label,
        "proposals": drawn["proposals"],
        "proposal_indices": drawn["proposal_indices"],
        "rejected": drawn["rejected"],
        "inner": drawn["inner"],
        "radius2": drawn["radius2"],
    }
    (destination / "focused_selection.json").write_text(
        json.dumps(selection, indent=2, sort_keys=True) + "\n"
    )
    return table
