"""Matter emulator prior checks, reference predictions and checkpoint records.

This module implements the E5 comparison: scoring the full EMUL2 route
(the `use_emulator: 2` configuration, in which trained emulators supply
every theory quantity and CAMB never runs) against a separate CAMB-only
evaluation of the same survey prediction. check_emul2_providers proves
the hybrid model takes no quantity from CAMB;
freeze_matter_emulator_reference computes and saves the CAMB reference
predictions; run_matter_emulator_prior_check evaluates both routes at
the stored points and scores their prediction distances; and the
checkpoint records let an interrupted run resume at the last finished
point instead of recomputing. draw_matter_emulator_focused_points draws
the complete joint points inside the emulator-supported region, cut by
the analysis box, the baryon-density bound, the priors and the optional
sigma8 window.
"""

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
    """Inspect theory objects and observable suppliers in an EMUL2 model.

    Check before and after evaluation: emulmps can build a nested CAMB model lazily. Its
    Eisenstein-Hu cold transfer ratio is supported. The five theory classes below cover
    audited LSST examples; other backends or observables need source review.

    Arguments:
      model = built EMUL2 Cobaya model.

    Returns:
      Mapping of requested observables to theory names or model inputs.

    Raises:
      ValueError for unexpected theories, missing suppliers or CAMB routes.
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

    # Provider lists requested quantities; unrequested scalars can stay on
    # theory.output_params.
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
    """Write a compact JSON record with sorted keys, ending in a newline."""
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
    draw_matter_emulator_focused_points drew from this calibration's bounded Fisher
    samples. point_tables, when given, is the record of how both were drawn ({table
    name: text}); reference.json keeps it. pairs (the --pairs text of
    figures.resolve_pairs; None = the default planes) adds the columns of its planes to
    the standard contour panels (fisher._matter_emulator_plot_columns).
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
    geometry = directory / "contours.json"
    if geometry.is_file():
        result["contours"] = json.loads(geometry.read_text())
    return result


# One-parameter emulator_* caps: {prior: (expression, parameter, box side, bound)}.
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


# Remove Fisher-only YAML keys before Cobaya reads the benchmark.
# fisher_steps gives absolute steps; fom_pairs gives --pairs targets.
FISHER_YAML_KEYS = (
    "fisher_steps",
    "fom_pairs",
)


def fisher_yaml_options(
    source,  # path of a benchmark or evaluate yaml
):
    """Read declared FISHER_YAML_KEYS from a YAML file.

    Arguments:
      source = YAML path.

    Returns:
      {key: value} for present keys; absent keys keep caller defaults.

    Raises:
      ValueError unless fisher_steps maps names to positive numbers and fom_pairs is
      text.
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
    """Read the benchmark YAML and apply its fixed cosmology test box.

    Bounds apply only to named coordinates: 10^9 A_s, H0, Omega_m, ns and today's w0
    (CAMB's w, default -1). The CPL sum bound w0+wa < -0.4 uses sampled w0pwa or fixed
    wa plus w. Another w(z) form has no such coordinate; an EMUL2 cap then requires an
    explicit support adapter.

    Arguments:
      source = benchmark YAML path.

    Returns:
      (info, base_point, test_bounds, fixed_baryon_coordinates, w_today):
      Cobaya input without sampler/output/FISHER_YAML_KEYS, evaluate point,
      {name: (lower, upper)}, fixed omegab/H0, and today's w name.

    Raises:
      ValueError for unknown caps, a point outside the box, empty prior, Omega_b h^2 >=
      0.035, multiple likelihoods or unsupported w(z).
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
        # The same joint cut keeps Fisher stencils smooth across the boundary.
        expression = "lambda omegab, H0: 0.0 if omegab*(H0/100)**2 < 0.035 else -np.inf"
        if priors["emulator_omegabh2_cap"] != expression:
            raise ValueError(
                "Unknown emulator_omegabh2_cap expression in the comparison YAML.",
            )
        del priors["emulator_omegabh2_cap"]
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
    # Intersect priors before building either theory or Fisher. Move open endpoints
    # inward by one float so bounded draws and supplied points obey the same cut.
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
    """Find the EMUL2 example that matches the benchmark's dark energy.

    Search the baseline YAML folder (or test-run copies), then mcmc/, in numerical
    order. A candidate must have only the benchmark likelihood. Its H(z) network must
    read w and wa if they vary, or omit them for w=-1.

    Arguments:
      project         = project directory below Cocoa/projects.
      info            = benchmark Cobaya input.
      likelihood_name = benchmark survey likelihood key.

    Returns:
      (path, example, matched). Without a matching network, return the
      first candidate with False; without candidates, (None, {}, False).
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
        """The trailing integer of a yaml name, 0 when it has none."""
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
    """Flag points inside every emulator_* prior of the EMUL2 example.

    Cobaya accepts a point when each cut, such as emulator_ns_cap or
    emulator_omegabh2_cap, returns a finite log prior.

    Arguments:
      example        = loaded EMUL2 example; {} applies no cuts.
      points         = list of parameter dictionaries.
      info           = benchmark input for fixed parameters.
      return_reasons = include failed cut names by point.

    Returns:
      (inside, cuts): boolean mask and {name: expression}; append failed
      names by point when return_reasons is True.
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
    """Test a point's CAMB sigma8 against inclusive window bounds.

    Arguments:
      model  = CAMB reference Cobaya model.
      point  = parameter dictionary.
      window = (lower, upper) sigma8 bounds.

    Returns:
      True inside the window. Exceptions, nonfinite likelihoods and nonfinite sigma8
      also return True, retaining a FAILED scoring row rather than redrawing it.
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
    """Keep the first n_models points inside the sigma8 window.

    Arguments:
      candidates   = existing points; draw(k) supplies later indices.
      draw         = new point from candidate index.
      inside       = point predicate for the window.
      window_batch = optional Fisher batch check replacing inside.
      n_models     = accepted point count.

    Returns:
      (kept, discarded) in candidate order and excluded count.

    Raises:
      ValueError after 20 n_models candidates.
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


# E5, FoM screens and saved Fisher references use plain HMCode2020 and
# N_eff=3.046 explicitly; CAMB defaults to 3.044.
STANDARD_HALOFIT = "mead2020"
STANDARD_NEFF = 3.046

def _configuration_physics(info):
    """Read a Cobaya configuration's nonlinear model and N_eff.

    A fixed params.nnu overrides CAMB extra_args.nnu.

    Arguments:
      info = Cobaya input dictionary.

    Returns:
      Dict of halofit_version, HMCode_logT_AGN, nnu and standard_neutrino_neff. Missing
      values are None; sampled nnu is
      "sampled".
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
    """Refuse a benchmark at physics different from the examples.

    E5, FoM screens and Fisher reference regeneration all use its CAMB block, checked
    before model construction. External-code comparisons such as des_y6 lighthouse and
    CosmoSIS do not enter these tests.

    Arguments:
      info    = benchmark Cobaya input.
      source  = benchmark YAML path named in errors.
      project = project directory named in the repair command.

    Raises:
      ValueError naming file, differences and repair.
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
    """Read physics from every saved Fisher reference record.

    Prefer the physics in reference.json. Older records with only CAMB
    extra_args can include nnu but omit overrides from params.nnu.

    Arguments:
      directory = saved reference folder.

    Returns:
      {file name: _configuration_physics result}; empty if no record.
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
    """Refuse saved Fisher contours at different or unrecorded physics.

    E5 uses their focused region, bounded covariance and contour, all of which must
    match the benchmark's physics.

    Arguments:
      directory = saved reference folder with reference.json.
      project   = directory named in the repair command.

    Raises:
      ValueError naming file, differences and regeneration command.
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
        # Check resolved likelihood options: des_3pcf has no non_linear_emul key.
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
    """Build the candidate from the benchmark's fixed model inputs.

    Arguments:
      info                 = reference Cobaya input after benchmark cuts.
      likelihood_name      = survey likelihood key.
      root                 = Cocoa root for shared background and linear models.
      data_dir             = candidate nonlinear-emulator data directory.
      matter_theory        = selected matter-emulator Cobaya class.
      candidate_extra_args = additional matter-emulator options.
      use_emulator_switch  = True for full EMUL2 without CAMB; False for matter-only
                             spectra with CAMB background and sigma8.
      emul2_theory         = EMUL2 example's theory block; full EMUL2 copies emulbaosn
                             and emulrdrag, unused by the diagnostic.

    Returns:
      Candidate settings; info remains unchanged.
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
        # EMUL2 needs neither reionization nor CAMB nnu; verified N_eff=3.046
        # is built into the emulator, so drop fixed nnu and tau.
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
        neutrino_fraction = params.get("omegan")
        if "omegan2" not in params and isinstance(neutrino_fraction, dict):
            if (
                "lambda omegan2, H0: omegan2/((H0/100)**2)" == neutrino_fraction.get("derived")
            ):
                del params["omegan"]

        # Use the sampler example's H(z) and r_drag networks;
        # relative paths start at Cocoa/.
        def absolute(value):
            """Copy nested values, making file paths absolute from Cocoa/."""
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

    run_matter_emulator_prior_check builds this object once, from its own arguments, and
    hands it to every stage function, so a stage reads settings.<option> instead of
    receiving dozens of arguments. The object is frozen (a dataclass with frozen=True
    refuses assignment), so no stage can change an option behind the others' back;
    values the stages compute go to _PriorCheckRun instead. Each field below is the
    argument of the same name; the docstring of run_matter_emulator_prior_check explains
    each in full.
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

    The configuration stage (_prior_check_configuration) fills the first block from the
    benchmark yaml; the point-table stage fills points, points_file, points_path,
    n_models and output. run_matter_emulator_prior_check assigns every later field
    itself, so the reader sees in one place where each value comes from.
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
    """Compare joint model draws against CAMB with the project's masked precision.

    Each point reevaluates the likelihood with cached=False. The full EMUL2 route
    supplies spectra and distances; the matter-only diagnostic keeps CAMB distances and
    sigma8. Both routes and every Fisher stage require HMCode2020, mnu=0.06 eV and
    nnu=standard_neutrino_neff=3.046. The saved Fisher physics are checked before use.

    Broad and Fisher draws obey 0.2 < Omega_m < 0.475, 0.89 <= ns <= 1.04, w0 > -2, 1 <
    10^9 A_s <= 3.5, H0 < 85, Omega_b h^2 < 0.035, and the EMULATOR_BOX_CAPS limits on
    ns, w and w0pwa. Fixed coordinates stay fixed. Random broad draws also obey EMUL2
    priors and sigma8_window. Saved focused draws are filtered by EMUL2 support.
    Submitted rows outside support or the window are unscored; rows outside the test box
    reject the table. Calculation failures stay in the table rather than being redrawn.

    The point score is delta_model.T @ precision @ delta_model; values below limit pass.
    Importance-weighted effective sample size is a separate test. The stages configure
    the benchmark, collect or read points, optionally calibrate a CAMB-only Fisher
    reference, compare both routes, and write records and plots. fisher=True stops after
    calibration.

    Arguments:
      project              = project directory under Cocoa/projects.
      configuration        = evaluate YAML with its nuisance point.
      get_precision        = initialized native masked precision reader.
      points_file          = optional named-column joint point table; overrides the
                             example's point and disables random drawing.
      get_covariance       = initialized native full covariance reader.
      local_points_file    = fixed focused table with focused_models rows; its saved
                             reference must record the standard physics.
      fisher_reference     = saved bounded Fisher model; its physics must match the
                             standard, with mnu=0.06 eV. Validity affects the contour
                             only.

      n_models             = joint broad draws; a points_file sets the count
                             (default: 25).
      limit                = strict upper bound on the point score.
      fisher               = run the CAMB-only Fisher/FoM screen, without emulator
                             scores. Both non-Limber early exits are zero during
                             derivatives on every rank; interface settings are restored
                             afterward.
      fisher_probe         = None for all rows or "xi" for real-space shear; "xi"
                             requires get_covariance.
      advisory             = report prediction errors and finite FoM tolerance misses;
                             invalid sampling and incomplete Fisher calculations still
                             fail.
      candidate_extra_args = additional matter-emulator theory options.
      use_emulator_switch  = True for full EMUL2 scoring; False compares matter spectra
                             only, saves _matter_power_only, and never scores a pass.
      select_vector        = optional native mask/compression after vector checking.
      focused_models       = additional bounded Fisher points; zero skips them.
      amplitude_bias_cuts  = {prior name: (amplitude, bias, A0, b0, limit)}; each cut
                             requires (amplitude/A0)*(bias/b0)^2 <= limit.
      sigma8_window        = optional inclusive CAMB sigma8 bounds. Random draws retry
                             at most 20 n_models times; fixed tables retain every row.
                             Outside rows are unscored, and failed CAMB rows remain
                             FAILED.

      fisher_sample_power  = log2 proposals per bounded-Fisher repetition.
      fisher_center        = optional Fisher reference point.
      fisher_parameters    = optional differentiated parameter names.
      fisher_steps         = optional absolute derivative steps by parameter.
      derivative_provider  = optional (model, likelihood, center, steps) callable
                             providing exact named derivative columns to the Fisher
                             stage.
      fisher_accuracy_likelihood = optional refined native Fisher controls.
      fisher_accuracy_camb = optional refined CAMB Fisher controls. Without either
                             override, controls double native sampling up to boost 3,
                             advance integration one level, reach CAMB AccuracyBoost 2
                             and k_per_logint 50, and double separate 3PCF controls.
                             Larger controls stay. The cheap test compares selected FoM
                             columns.
      fisher_confirmation_settings = optional third-stage native/CAMB pair. The cheap
          screen uses selected columns and default Fisher weights; the full audit runs
          this stage only when supplied.
      fisher_top_settings  = optional fourth-stage pair. By default the fourth stage
                             reaches native boost 4, integration_accuracy 3, CAMB
                             AccuracyBoost 4, k_per_logint 100 and 4/3 times the 3PCF
                             controls; larger values and the radial non-Limber boost
                             stay. Only the cheap screen runs this stage.
      fisher_accuracy_ladder = optional (likelihood, CAMB) dictionaries applied to
          ordinary controls, replacing the refined, third and fourth stages. Its last
          two rungs decide tolerance. A ladder cannot save_fisher_contours.
      fisher_fom_tolerance = relative target-pair FoM limit. The explicit audit checks
                             both derivative steps (default: 1%).
      validate_fisher_steps = audit h, h/2 and the refined full matrix.
      save_fisher_contours = integrate bounded contours offline and save
                             output/reference with reference.json, n_models broad draws
                             and 25 focused draws; ignores supplied point tables.
      stencil_rows_provider = optional (model, likelihood, center, steps) callable
          returning changed-row masks by parameter. Disjoint stencils share model calls
          in the Fisher stage.
      fisher_fom_pairs     = optional --pairs FoM targets; None detects them.

      seed                 = base seed; model i uses default_rng(seed + i).
      mpi_comm             = optional MPI communicator; one live model per rank, with
                             rank-ordered point ownership and rank-zero writes.
                             Resubmission keeps completed checkpoint rows.
      get_model            = Cobaya model builder accepting settings. Tests can supply a
                             toy builder without replacing Cobaya at runtime
                             (default: make_model).
      matter_theory        = candidate theory class; default imports emulmps from
                             EMULATOR_CODE_DIR. An existing import from another
                             directory raises; use a fresh process for each code
                             checkout.
      run_jobs             = (mpi_comm, jobs, evaluate) job owner
                             (default: cosmolike_notebook_utils.mpi_batching.run_owned_jobs).
      emulator_code_dir    = candidate code path, else EMULATOR_CODE_DIR.
      emulator_data_dir    = candidate data path, else EMULATOR_DATA_DIR. Absent
                             variables use the installed
                             external_modules/code/emulators/emultrf and data/emultrf.

      output_dir           = destination below the project's chains directory.
      project_name         = optional survey/probe title on the distance figure.
      plot_pairs           = optional --pairs figure and contour planes; None uses
                             figures.DEFAULT_PAIRS.

    The Fisher screen reports up to three FoMs: (w0, wa), marginalized
    (10^9 A_s, Omega_m), and fixed w0=-1, wa=0 (10^9 A_s, Omega_m).
    It writes fisher/fom_accuracy.tsv and requires every target to pass. Ordinary
    predictions retain the production non-Limber early exits.

    Returns:
      Failed or nonfinite comparison count. Writes vectors, points, status, summary and
      figures under chains/. Production YAMLs stay unchanged.
    """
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

    run = _prior_check_configuration(settings=settings)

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

    if settings.fisher:
        return _run_fisher_calibration(
            settings=settings,
            run=run,
        )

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
    window_note = ""
    if settings.sigma8_window is not None and run.points_file is None:
        (
            run.points,
            window_note,
        ) = _broad_window_points(
            settings=settings,
            run=run,
        )
    # inside[k] marks support; support_reasons[k] lists failed cuts.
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


# Stage 1: configuration


def _prior_check_configuration(
    settings,  # MatterEmulatorCheckSettings of this call
):
    """Resolve the benchmark settings shared by later stages.

    Check contradictory options and benchmark/reference physics before building any
    model, on every rank. Match CAMB prescription next; Fisher stages copy the matched
    settings so both tests use the same physics.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.

    Returns:
      _PriorCheckRun with configuration fields.

    Raises:
      ValueError for invalid focused_models, a ladder saving a reference, mismatched
      physics or a focused table without a saved reference.
    """
    import copy
    from pathlib import Path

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
    (
        info,
        base_point,
        test_bounds,
        fixed_baryon_coordinates,
        _,
    ) = (
        _matter_emulator_configuration(source))
    likelihood_name = next(iter(info["likelihood"]))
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
        # Even without Fisher calibration, focused points need a reference with physics.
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
    fisher_settings = copy.deepcopy(info)
    (
        emul2_path,
        emul2_example,
        emul2_matched,
    ) = _matter_emulator_emul2_example(
        project,
        info,
        likelihood_name,
    )
    # Only cut names are needed here; no point is tested yet.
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
    """Build the Cobaya prior for joint broad draws.

    Cobaya supplies sampled parameter order and distributions, including Gaussian
    photo-z priors. update_info fills likelihood defaults for sampled coordinates
    missing from the YAML, so nuisance values vary.

    Arguments:
      info       = benchmark Cobaya input.
      base_point = evaluated sampled point.

    Returns:
      cobaya.prior.Prior over sampled coordinates.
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
    """Draw a joint prior point at a fixed index inside emulator support.

    Initial indices use seed + index. Sigma8 replacements use [seed, 1, index] and
    focused redraws use [seed, 2], giving separate streams from the integer seeds.

    Arguments:
      settings = MatterEmulatorCheckSettings with seed and n_models.
      run      = _PriorCheckRun with configuration.
      index    = draw index.

    Returns:
      {name: value}, including fixed fiducial and sampled coordinates.

    Raises:
      ValueError for a non-hard external prior or 10000 failed attempts at Omega_b h^2 <
      0.035 and EMUL2 support.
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
    """Build the CAMB reference model used for sigma8 cuts.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.
      run      = _PriorCheckRun with configuration.

    Returns:
      Live CAMB Cobaya model; the caller closes it.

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

    Only rank zero advances the random stream and writes the reference. Each worker owns
    one model for the duration of this draw. A final message releases idle workers even
    if rank zero fails between batches.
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
        """Decide the sigma8 window for one broadcast batch of points.

        Rank 0 sends the batch (None ends the loop); every rank scores
        its slice with the shared CAMB model and the gathered decisions
        return on rank 0. A failure on any rank is collected rather
        than raised mid-collective, so the ranks stay synchronized.
        """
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
    """Draw until n_models broad points pass the CAMB sigma8 window.

    Start with the existing n_models points; replacement seeds belong to
    _draw_broad_point. Each candidate costs a CAMB evaluation.

    Arguments:
      settings     = MatterEmulatorCheckSettings for this call.
      run          = _PriorCheckRun with configuration and points.
      model        = CAMB model measuring sigma8.
      window_batch = ordered Fisher check, or None to use model.

    Returns:
      (points, discarded): accepted points and excluded candidate count.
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


# Stage 2: points and output


def _prior_check_point_table(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the configuration fields filled
):
    """Draw broad points or read a named-column table.

    A saved Fisher reference always draws its own points, since a supplied table may use
    older settings. Supplied columns must be sampled names; rows must be finite, inside
    the test box and satisfy Omega_b h^2 < 0.035. The row count replaces n_models.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.
      run      = _PriorCheckRun with configuration fields.

    Returns:
      (points, points_file, points_path, n_models): parameter dictionaries,
      table path or None for draws, resolved path or None, and row count.

    Raises:
      ValueError for missing/unknown columns, empty rows or a failed cut.
    """
    from pathlib import Path

    import numpy as np

    points_file = settings.points_file
    n_models = settings.n_models
    if settings.fisher and settings.save_fisher_contours and points_file is not None:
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
    """Choose a result folder below the project's chains/.

    The default is matter_emulator_prior/<yaml> for draws or
    matter_emulator_points/<yaml>/<table> for supplied points. The diagnostic adds
    _matter_power_only, Fisher adds fisher_calibration, and rank zero distributes a UTC
    time stamp to every rank.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.
      run      = _PriorCheckRun with points.

    Returns:
      Result folder (pathlib.Path).

    Raises:
      ValueError when output_dir lies outside chains/.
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


# Stage 3: CAMB-only Fisher calibration


def _run_fisher_calibration(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun with the point fields and output filled
):
    """Run the CAMB-only Fisher FoM screen and optionally save a reference.

    Default, Higher, Highest and Highest+1 (or ladder rungs) give the selected-column
    FoM test. The full audit also compares derivative steps. Neither route evaluates the
    emulator. After option checks, failures print and return 1 on every rank.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.
      run      = _PriorCheckRun with points and output.

    Returns:
      Failed FoM target count, or 1 on calibration failure; all ranks agree.

    Raises:
      ValueError for contradictory screen options.

    Side effects:
      Rank zero writes source.yaml, points.txt, fisher/ stage folders, wall_time.txt and
      optional reference/.
    """
    from time import perf_counter

    from cobaya.input import update_info

    mpi_comm = settings.mpi_comm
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
    """Refuse conflicting Fisher screen options.

    A ladder needs at least two rungs and replaces refined/confirmation controls in the
    cheap screen. Top settings require a cheap screen without a ladder.

    Arguments:
      settings    = MatterEmulatorCheckSettings for this call.
      single_step = True for cheap screen.

    Returns:
      Nothing.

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
    """Save the calibration YAML and broad table on rank zero.

    When saving Fisher contours with a sigma8 window, draw until n_models
    points pass the CAMB cut. A new points.txt then holds the accepted rows.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.
      run      = _PriorCheckRun with points and output.

    Returns:
      (points, points_file, window_discarded): rank-zero accepted rows,
      saved table and excluded count (None without a window); other ranks retain
      run.points and run.points_file.

    Raises:
      ValueError on every rank if rank zero fails.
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
    """Disable both likelihood non-Limber early exits for Fisher stages.

    Real-space w(theta), gamma_t, w_cc and w_cg switch to Limber at an integer
    multipole. A parameter-dependent switch can make a false derivative step. Set
    declared likelihood tolerances to zero after accuracy overrides.
    _fisher_derivative_mode also sets the compiled interface, covering core defaults
    0.002 (gg) and 0.01 (gs).

    Arguments:
      stage_settings  = one Fisher stage's Cobaya input, changed in place.
      likelihood_name = survey likelihood key.
      native_defaults = likelihood options with Cobaya defaults; only declared
                        tolerances are set.

    Returns:
      Nothing; stage_settings is changed in place.
    """
    options = stage_settings["likelihood"][likelihood_name]
    for key in ("nonlimber_tolerance_gg", "nonlimber_tolerance_gs"):
        if key in native_defaults:
            options[key] = 0.0


def _fisher_derivative_mode(
    likelihood,  # the stage's project likelihood
    project,  # resolved project directory (its name finds the interface)
):
    """Keep both compiled non-Limber early exits off during stencils.

    The returned with-block sets both tolerances to zero and restores production values
    even after exceptions. It checks readable settings before and after stencils.
    Production values are likelihood settings or core defaults 0.002 (gg) and 0.01 (gs).

    Arguments:
      likelihood = project likelihood of the stage.
      project    = resolved directory; its cosmolike_<name>_interface is the fallback
                   module name.

    Returns:
      Context manager; nullcontext if the interface has no setter and binds no
      projection with an early exit.

    Raises:
      ValueError for a missing interface or nonzero stencil tolerances.
    """
    import contextlib
    import sys

    from cosmolike_notebook_utils import fisher as cf

    # The likelihood imports its compiled interface as ci; use the project name if absent.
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
        return contextlib.nullcontext()
    # ExitStack runs the final check before restoring production values.
    mode = contextlib.ExitStack()
    can_report = hasattr(native, "get_nonlimber_tolerance")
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
                """Refuse a stencil that changed the early-exit tolerances."""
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
    """Build the Cobaya input for each CAMB-only Fisher stage.

    Default keeps ordinary controls. Refined doubles native boost up to 3, advances
    integration one level, doubles 3PCF controls, reaches CAMB AccuracyBoost 2 and
    k_per_logint 50, then applies optional overrides. Confirmation raises refined
    controls by 1.5 (boost capped at 3) or applies overrides. Top raises them again or
    applies top overrides. Ladder rung k instead refines ordinary controls directly.
    Every stage disables both non-Limber early exits. Identical resolved stages fail.

    Arguments:
      settings        = MatterEmulatorCheckSettings for this call.
      run             = _PriorCheckRun with configuration.
      native_defaults = likelihood controls with Cobaya defaults.
      stages          = ordered stage names.

    Returns:
      {stage: Cobaya input}, in stage order.

    Raises:
      ValueError for identical likelihood and CAMB controls.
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
        # Copy so disabling early exits cannot change later stages.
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
        # Compare resolved controls; native integrators use signed-level magnitude.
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

    Each rank closes one model before building the next. Ranks can skip levels, so no
    collective belongs inside the local loop. Gather errors with the vectors so a failed
    evaluation cannot strand another rank.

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
    """Compute one stage's Fisher matrix and record its settings.

    Every stage uses the first stage's native precision. The cheap test writes Default
    in fisher/ and later stages in fisher/<stage>; the full audit writes its last stage
    in fisher/. Later cheap stages screen only columns ranked noisy by Default. The
    model closes even on failure.

    Arguments:
      settings            = MatterEmulatorCheckSettings for this call.
      run                 = _PriorCheckRun with output.
      stage               = current stage name.
      current             = stage Cobaya input.
      stages              = ordered stage names.
      stage_labels        = {stage: printed name}.

      single_step         = True for cheap screen.
      reference_precision = first-stage precision, or None for Default.
      screen_points       = local (name, multiple) pairs, or None for all points.

    Returns:
      (reference_precision, stage_row, physics): precision; rank-zero
      FoM table row (or local predictions, center and time); rank-zero CAMB physics.
      Unavailable values are None.

    Raises:
      ValueError for model setup failure, precision drift, or a non-xi fisher_probe with
      a covariance reader.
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
            # Shear xi_+ and xi_- rows lead the vector; retain only unmasked bins.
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
            # All ranks need the completed Default archive before scattering work.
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
    """Write one stage's time and resolved settings on rank zero.

    Arguments:
      settings       = MatterEmulatorCheckSettings for this call.
      run            = _PriorCheckRun with output.
      stage          = current stage name.
      stage_labels   = {stage: printed name}.

      destination    = stage Fisher folder.
      record         = likelihood/CAMB controls from _fisher_stage_record.
      seconds        = elapsed stage time [s].

      single_step    = True for cheap screen.
      baseline_stage = True for Default, which has no shift file.

    Returns:
      (physics, stage_row): CAMB physics and cheap-screen FoM table row;
      the latter is None for the full audit.

    Side effects:
      Writes wall_time.txt and numerical_settings.txt with controls, physics, tolerance
      and fiducial likelihood; prints time and counts.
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
    """Compare the explicit audit's last two Fisher settings on rank zero.

    compare_matter_emulator_fisher_accuracy writes the status file. Comparison errors
    are broadcast and raised; a tolerance miss is a verdict. Cheap-screen ranks still
    broadcast to keep MPI calls aligned.

    Arguments:
      settings    = MatterEmulatorCheckSettings for this call.
      run         = _PriorCheckRun with output.
      stages      = ordered stage names.
      single_step = True for cheap screen, which skips comparison.

    Returns:
      Nothing.

    Raises:
      ValueError on every rank for comparison failure.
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
    """Write the FoM verdict and optional Fisher reference on rank zero.

    The cheap screen writes fisher/fom_accuracy.tsv; the full audit reads its gate's
    verdict.

    Arguments:
      settings         = MatterEmulatorCheckSettings for this call.
      run              = _PriorCheckRun with output and points_file.
      stage_rows       = cheap-screen FoM rows.
      stage_labels     = {stage: printed name}.
      physics          = CAMB physics of the last stage.

      single_step      = True for cheap screen.
      window_discarded = broad draws outside sigma8 window, or None.
      start            = calibration start from perf_counter.
      window_batch     = distributed sigma8 reference check, or None.

    Returns:
      Failed FoM target count; full audit returns 1 on failure, else 0.

    Side effects:
      Writes FoM table, wall_time.txt and optional reference/; prints time.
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
    """Draw focused points and save this calibration's Fisher reference.

    The setup drew the broad table; this stage draws 13 points inside the joint 68%
    Fisher region and 12 between 68% and 95%. An optional CAMB sigma8 window screens
    them. Supplied tables cannot enter this record because their physics or support box
    may differ.

    Arguments:
      settings         = MatterEmulatorCheckSettings for this call.
      run              = _PriorCheckRun with output and points_file.
      destination      = calibration fisher/ folder.
      single_step      = True for cheap screen.
      window_discarded = excluded broad draws, or None.
      window_batch     = ordered CAMB sigma8 check, or None.

    Returns:
      Nothing.

    Side effects:
      Integrates bounded contours for the cheap screen, saves the focused table and
      writes reference/ with both tables and descriptions.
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


# Stage 4: route comparison


def _load_fisher_reference(
    settings,  # MatterEmulatorCheckSettings of this call
    run,  # _PriorCheckRun of this call
):
    """Read the saved Fisher reference for the figure on rank zero.

    A focused comparison or explicit reference needs the contour. An unreadable
    reference removes only the contour and explains why; vector comparison continues.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.
      run      = _PriorCheckRun for this call.

    Returns:
      (reference, reference_note): loaded record or None and quality or
      absence reason. Other ranks and runs needing no reference use "".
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
    """Import emulmps from the requested emulator checkout.

    Put the checkout first on the import path. Python reuses imported modules, so an
    emulmps already loaded elsewhere is refused: its code would disagree with the
    recorded checksum.

    Arguments:
      code_dir = checkout containing the emulmps package.

    Returns:
      emulmps Cobaya theory class.

    Raises:
      ValueError for an earlier emulmps import from another folder.
    """
    import sys
    from pathlib import Path

    while str(code_dir) in sys.path:
        sys.path.remove(str(code_dir))
    sys.path.insert(0, str(code_dir))
    from emulmps.emulmps import emulmps as matter_theory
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
    """Keep random draws inside the CAMB sigma8 window.

    Draw until n_models pass; each candidate and kept comparison point costs a CAMB
    evaluation. A restart reuses points after provenance confirms their settings. Rank
    zero draws and broadcasts them.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.
      run      = _PriorCheckRun with points and output.

    Returns:
      (points, window_note): accepted points and exclusion count text.

    Raises:
      ValueError on every rank if rank zero fails.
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
    """Write source.yaml, points.txt and provenance.txt for a comparison.

    Resume only if parsed YAML, points and computational provenance agree; otherwise
    checkpoints could mix vectors. YAML comments do not affect the parsed settings.

    Arguments:
      settings     = MatterEmulatorCheckSettings for this call.
      run          = _PriorCheckRun with points and output.
      inside       = EMUL2-support mask by point.
      support_cuts = EMUL2 support cut names.
      window_note  = sigma8-window draw record or empty text.

    Returns:
      Nothing.

    Raises:
      ValueError on every rank for mismatched records or vectors without provenance.

    Side effects:
      Rank zero creates the folder and writes the three records.
    """
    import numpy as np

    output = run.output
    points = run.points
    metadata_error = None
    if 0 == run.rank:
        try:
            output.mkdir(parents=True, exist_ok=True)
            if (output / "source.yaml").exists():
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
            # Compare provenance before its receipt marker. Old unmarked records
            # compare in full and therefore cannot resume.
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
    """Record compared settings and checksums, then a separate receipt.

    Compared checksums cover survey inputs, measured vector, likelihood, compiled
    module, CAMB, theory packages, networks and emulmps code. The measured vector
    matters because its likelihood is checkpointed. Git revisions, shared_test_units and
    EMUL2 YAML text go in the receipt: revisions can hide local edits, and support cuts
    already enter the compared settings.

    Arguments:
      settings     = MatterEmulatorCheckSettings for this call.
      run          = _PriorCheckRun with points and output.
      inside       = EMUL2-support mask by point.
      support_cuts = EMUL2 support cut names.
      window_note  = sigma8-window draw record or empty text.

    Returns:
      (provenance, receipt_text): compared and record-only text.
    """
    import io
    from .worker_process import run_worker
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
        receipt = io.StringIO()
        for directory in (
            project,
            Path(__file__).resolve().parents[1],
            code_dir,
            data_dir,
        ):
            result = run_worker(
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
    """Evaluate CAMB, then the candidate, at every eligible point.

    The C library has one global state, so finish one model before building the next.
    Each route resumes its checkpoint, evaluates missing points one per rank per round,
    and saves after each round. A failed CAMB row remains scored as an incomplete
    reference; the candidate otherwise scores only points inside the CAMB sigma8 window.

    Arguments:
      settings           = MatterEmulatorCheckSettings for this call.
      run                = _PriorCheckRun with points and output.
      inside             = EMUL2-support mask [n_models].
      support_reasons    = failed support cuts by point.
      candidate_settings = candidate Cobaya input.

    Returns:
      (vectors, loglikes, reference_precision, camb_sigma8,
      outside_window): route predictions [n_models, n_data], route log-likelihoods
      [n_models], precision [n_data, n_data], CAMB sigma8 [n_models] and outside-window
      mask. Unevaluated rows contain NaN.

    Side effects:
      Rank zero appends status.txt and writes effective_reference.yaml, precision.npy,
      camb_sigma8.npy and each route's vectors, loglikes and done checkpoint arrays.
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

            # One point per rank lets rank zero save a checkpoint after each round.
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
    """Build one route's model on every rank and check its providers.

    Full EMUL2 must supply every quantity through emulators; CAMB must derive sigma8
    when a window is set. One rank's failure stops all ranks.

    Arguments:
      settings       = MatterEmulatorCheckSettings for this call.
      run            = _PriorCheckRun for this call.
      route          = "camb" or "candidate".
      route_settings = Cobaya input for the route.

    Returns:
      Live Cobaya model; the caller closes it.

    Raises:
      RuntimeError on every rank if any rank failed.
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
    """Check every full EMUL2 provider and exclude CAMB.

    Distances come from emulbaosn, P(k) and sigma8 from emulmps, r_drag from emulrdrag,
    and H0 from direct input.

    Arguments:
      model          = live candidate Cobaya model.
      route_settings = candidate Cobaya input.
      rank           = MPI rank; zero prints confirmation.

    Returns:
      Nothing.

    Raises:
      ValueError naming the first unexpected provider.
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
    """Read and compare each route's native precision.

    The first route saves precision.npy or checks it on resume. The candidate route must
    read the same matrix.

    Arguments:
      settings            = MatterEmulatorCheckSettings for this call.
      run                 = _PriorCheckRun with output.
      reference_precision = first-route matrix or None.

    Returns:
      (precision, reference_precision): route and reference matrices,
      both [n_data, n_data].

    Raises:
      RuntimeError on every rank for a precision mismatch.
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
    """Load a route checkpoint or start empty arrays.

    Completion flags mark done rows. Without flags, finite vectors and likelihoods mark
    done rows. Rank zero reads and broadcasts arrays.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.
      run      = _PriorCheckRun with output and n_models.
      route    = "camb" or "candidate".
      n_data   = prediction length, equal to precision size.

    Returns:
      (rows, loglike_rows, sigma8_rows, done): predictions
      [n_models, n_data], log-likelihoods [n_models], CAMB sigma8 [n_models] (NaN if
      unread) and completion flags [n_models].

    Raises:
      ValueError on every rank for a saved array of another shape.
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
    """Evaluate a point and return its checkpoint row.

    Unsupported or out-of-window candidate points are skipped. Failures remain NaN,
    never redraw or pass. Rechecking a saved vector through the likelihood must agree; a
    mismatch marks changing getter state rather than an emulator error.

    Arguments:
      settings        = MatterEmulatorCheckSettings for this call.
      run             = _PriorCheckRun with points.
      route           = "camb" or "candidate".
      model           = live Cobaya route model.
      likelihood      = project likelihood of the model.
      n_data          = prediction length, equal to precision size.

      inside          = EMUL2-support mask [n_models].
      support_reasons = failed support cuts by point.
      outside_window  = sigma8 exclusion mask [n_models], candidate only.
      camb_sigma8     = CAMB sigma8 [n_models], candidate only.

      job             = one-tuple of point index.

    Returns:
      (index, vector or None, log-likelihood, status, sigma8);
      sigma8 is read on CAMB with a window, else NaN.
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
            # Retain the uncached vector without repeating expensive native setters.
            vector = np.array(likelihood.last_datavector, copy=True)
        else:
            # Canonicalize input order to avoid assigning values to wrong names.
            inputs = model.parameterization.to_input(
                sampled_params_values=model.parameterization.check_sampled(
                    point,
                ),
            )
            vector = np.asarray(likelihood.get_datavector(**inputs))
        if 1 != vector.ndim or not np.all(np.isfinite(vector)):
            raise ValueError("Prediction shape or finite-value check failed.")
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
    """Save one checkpoint round on rank zero.

    Arguments:
      settings     = MatterEmulatorCheckSettings for this call.
      run          = _PriorCheckRun with output.
      route        = "camb" or "candidate".
      gathered     = _evaluate_route_point results, including None for idle ranks; None
                     on other ranks.

      rows         = prediction checkpoint array, updated in place.
      loglike_rows = likelihood checkpoint array, updated in place.
      sigma8_rows  = CAMB sigma8 checkpoint array, updated in place.
      done         = completion flags, updated in place.

      status       = rank-zero status.txt or text buffer.

    Returns:
      Nothing.

    Raises:
      RuntimeError on every rank if rank zero cannot save.

    Side effects:
      Prints/appends statuses and saves route vector, likelihood, done arrays and CAMB
      sigma8 where applicable.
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


# Stage 5: records and plots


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
    """Score points with the native precision and write rank-zero records.

    For residual r = candidate - CAMB, the score is r^T C^-1 r. A point passes only if
    scored, finite, nonnegative and below limit. likelihood_relevance.txt compares each
    CAMB likelihood with the best saved point, since broad draws can fit data poorly. It
    is neither a profile likelihood nor a marginalized exclusion test.

    Arguments:
      settings            = MatterEmulatorCheckSettings for this call.
      run                 = _PriorCheckRun with points and output.
      vectors             = route predictions [n_models, n_data].
      loglikes            = route log-likelihoods [n_models].
      reference_precision = native precision [n_data, n_data].

      inside              = EMUL2-support mask [n_models].
      support_reasons     = failed support cuts by point.
      camb_sigma8         = CAMB sigma8 [n_models].
      outside_window      = sigma8 exclusion mask [n_models].

      window_note         = sigma8-window draw record, or empty text.

    Returns:
      (summary, distances, finite, passed, scored, finite_reference):
      summary text, scores [n_models] and four boolean masks [n_models].

    Side effects:
      Writes distances.txt, likelihood_relevance.txt and summary.txt.
    """
    import numpy as np

    output = run.output
    n_models = run.n_models
    limit = settings.limit
    use_emulator_switch = settings.use_emulator_switch
    sigma8_window = settings.sigma8_window
    residuals = vectors["candidate"] - vectors["camb"]
    # einsum sums residual[i,j] * precision[j,k] * residual[i,k] per point.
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
    """Check focused table shape and Fisher region before comparison.

    Require focused_models rows: 13 inside joint 68% and 12 in the 68%-95% shell. A
    saved reference defines the region through its bounded covariance; a fresh draw
    carries focused_selection.json.

    Arguments:
      settings = MatterEmulatorCheckSettings for this call.
      run      = _PriorCheckRun for this call.

    Returns:
      (local_input, setup_error) on every rank: table or None and a
      failure reason or None.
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
    """Draw the figure, close the summary and return the rank-zero verdict.

    A failed figure adds a summary note. Missing eligible CAMB rows or no finite,
    nonnegative candidate distance make the comparison incomplete.

    Arguments:
      settings       = MatterEmulatorCheckSettings for this call.
      run            = _PriorCheckRun for this call.
      scores         = six-part result of _write_comparison_records.
      camb_sigma8    = CAMB sigma8 [n_models].

      reference      = saved Fisher reference or None.
      reference_note = contour quality or absence reason.
      local_input    = compared focused table or None.

      setup_error    = focused-check failure reason or None.
      focused_failed = focused comparison failure count.

    Returns:
      Advisory or diagnostic: 1 for incomplete work, else 0. Otherwise failed broad
      rows, plus one for a failed focused setup, plus focused failures.

    Side effects:
      Writes contours.json and figure with a reference, rewrites summary.txt, and prints
      the summary.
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
    """Read a calibration's center, bounded covariance and prior bounds.

    The covariance uses positive-weight bounded Fisher samples, as
    freeze_matter_emulator_reference writes to bounded_covariance.txt. These values
    define the focused region of a fresh calibration.

    Arguments:
      fisher_dir = folder with fisher.npz and bounded_samples.npz.

    Returns:
      Dict of "names", "center", "covariance", "lower", "upper"; float64 arrays follow
      Fisher name order.

    Raises:
      ValueError for unconverged sampling, mismatched names, too few positive-weight
      samples or nonfinite positively weighted values.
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
    """Save 13 inner and 12 shell Fisher draws with their selection record.

    draw_focused_rows proposes center + L g, with L the covariance Cholesky factor and g
    standard normals. The squared radius g.g places points inside the joint 68% region
    or in its 68%-95% shell. The summary, cuts and seed fix the table. These are local
    Fisher draws, not posterior draws; selection never uses emulator error or data fit.

    Proposals pass cuts in this order, recorded in focused_selection.json:
      "bounds": Fisher lower/upper limits;
      "analysis_box": 0.2 < Omega_m < 0.475, 0.89 <= ns <= 1.04,
        1e9 As <= 3.5 for present coordinates; warn if none are present;
      "baryon_density": Omega_b h^2 < 0.035, using base_point for
        fixed omegab or H0;
      "prior": Cobaya hard priors, including external cuts;
      "emul2_support": matched emulator_* caps;
      "camb_sigma8_window": exact CAMB sigma8, checked only while a
        proposal's group still needs points.

    Arguments:
      summary         = Fisher names, center, covariance and lower/upper limits.
      base_point      = benchmark coordinates absent from Fisher.
      prior_info      = benchmark Cobaya input for hard priors.
      support_example = matched EMUL2 example for emulator_* cuts.
      support_info    = benchmark input for fixed support coordinates.

      seed            = Gaussian proposal seed.
      window_check    = exact CAMB sigma8 test on one joint point, optional.
      window_label    = description of the CAMB window.
      window_comm     = MPI communicator for independent sigma8 checks.
      window_batch    = root-only batch check in place of window_check/comm.

      destination     = folder receiving table and records.

    Returns:
      focused_points.txt path; columns use all base_point names when supplied, otherwise
      Fisher names.

    Raises:
      ValueError for inconsistent arguments or failure to fill both groups.

    Side effects:
      Writes focused_points.txt, focused_definition.txt and focused_selection.json with
      seed, limits, group, radius, proposal numbers and rejection counts.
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
        """Complete a drawn Fisher row into a full benchmark point."""
        # the full benchmark point with the Fisher coordinates of row
        point = dict(zip(names, row, strict=True))
        if base_point is not None:
            point = base_point | point
        return point

    decisions = {}
    window_rejections = [0]
    window_budget = 20 * (FOCUSED_INNER + FOCUSED_SHELL)

    def check_row(row):
        """Name the first cut a drawn row fails, or "" when it passes all."""
        # the cuts run in the documented order: bounds, analysis box,
        # baryon density, prior, emulator support, sigma8 window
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

    # Propose before CAMB; replay with known window rejections so only
    # the final walk counts proposals and failures.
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
