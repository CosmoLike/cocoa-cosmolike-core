r"""Build and validate the physical inputs to a matter-emulator comparison.

How to read this module
-----------------------
Start at check_emul2_providers to see which theory supplies each observable.
Then read _matter_emulator_support for the allowed parameter region and
_matter_emulator_candidate for the emulator-only comparison input. The
freeze/load reference helpers preserve the independent CAMB forecast;
skip their file format on a first reading. A provider is the Cobaya theory
object that actually supplies a requested physical quantity.

The emulator predicts the matter power and background quantities in place
of CAMB. These functions verify the supplier of each observable, restrict
the parameters to the supported region, and save the reference forecast.
The numerical comparison itself starts in emulator.run_matter_emulator_prior_check.
"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter, process_time

from .common import (
    _emulator_baryon_density_allowed,
    EE2_ORIGINAL_COMMIT,
    EE2_ORIGINAL_SHIM,
    build_original_ee2,
)
from .fisher import (
    _matter_emulator_contours,
    _matter_emulator_plot_columns,
    _read_fom_target_shifts,
)
from .worker_process import RANK_CPUS, run_worker
from .projection_suites import _interface, _masked_vector_fn
from .plot_style import set_figure_style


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
            folder = fisher_dir / "refined_accuracy"
            quality = "approximate" if include_contours else "unreliable"
            if (folder / "estimated_fom_shift_targets.txt").is_file():
                shifts = _read_fom_target_shifts(folder)["targets"]
                if not shifts or not all(np.isfinite(value) for _, value in shifts.values()):
                    raise ValueError("Missing or nonfinite Fisher target shifts.")
                label = max(shifts, key=lambda name: abs(shifts[name][1]))
                max_change = abs(shifts[label][1])
                suffix = f" ({label})"
            else:
                # Older screens measured just one plane.
                max_change = abs(float(np.loadtxt(folder / "estimated_fom_shift.txt")))
                suffix = ""
            quality_note = (
                f"Saved Fisher reference {quality}, estimated FoM shift {max_change:.2%}{suffix}."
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
            "estimated_fom_shift_targets.txt",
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


# The joint baryon-density cap the comparison accepts: Omega_b h^2 below
# this bound, with h = H0/100.
EMULATOR_OMEGABH2_BOUND = 0.035
EMULATOR_OMEGABH2_CAP = (
    f"lambda omegab, H0: 0.0 if omegab*(H0/100)**2 < {EMULATOR_OMEGABH2_BOUND} "
    "else -np.inf"
)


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

        # Python treats a boolean as an integer. Reject it explicitly so a YAML switch
        # cannot become a derivative step of one.
        for name, step in steps.items():
            if isinstance(step, bool) or not isinstance(step, (int, float)) or 0 >= step:
                raise ValueError(
                    f"{source}: fisher_steps {name} = {step!r}; a step is a "
                    "positive number.",
                )
        options["fisher_steps"] = dict(steps)

    # The figure-of-merit pairs are passed to the Fisher driver as one string.
    if "fom_pairs" in info:
        if not isinstance(info["fom_pairs"], str):
            raise ValueError(
                f"{source}: fom_pairs = {info['fom_pairs']!r}; write the pairs "
                "as text, for example \"omegam:As_1e9,w:wa\".",
            )
        options["fom_pairs"] = info["fom_pairs"]
    return options


def _dark_energy_value(
    info,  # benchmark after removing the sampler
    name,  # w, w0, wa or w0pwa
):
    """Read a fixed value, leaving a sampled parameter unspecified."""
    params = info["params"]
    if name in params:
        spec = params[name]
        if isinstance(spec, dict):
            if "prior" in spec:
                return None
            return spec.get("value")
        return spec
    camb = info.get("theory", {}).get("camb") or {}
    extra = camb.get("extra_args") or {}
    if name in ("w", "w0"):
        return extra.get(name, extra.get("w", -1.))
    return extra.get(name, 0. if "wa" == name else None)


def _cpl_difference(
    wa,  # expression for the evolution parameter
    today,  # benchmark name for the present equation of state
):
    """Recognize both argument orders of the shipped CPL expression."""
    if not isinstance(wa, str):
        return False
    return "".join(wa.split()) in {
        f"lambdaw0pwa,{today}:w0pwa-{today}",
        f"lambda{today},w0pwa:w0pwa-{today}",
    }


def _is_fixed_lcdm(info):
    """Require w = -1 and wa = 0, independent of the sampler's starting point."""
    today = "w0" if "w0" in info["params"] else "w"
    if -1. != _dark_energy_value(info=info, name=today):
        return False
    wa = _dark_energy_value(info=info, name="wa")
    if _cpl_difference(wa=wa, today=today):
        total = _dark_energy_value(info=info, name="w0pwa")
        if isinstance(total, str):
            return "".join(total.split()) == f"lambda{today}:{today}"
        return -1. == total
    return 0. == wa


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
        expression = EMULATOR_OMEGABH2_CAP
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
    wa = _dark_energy_value(info=info, name="wa")
    sum_coordinate, offset = w_today, 0.
    cpl = _cpl_difference(wa=wa, today=w_today) and "w0pwa" in info["params"]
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
    read w and wa unless the benchmark fixes w=-1 and wa=0. At that
    point either a CPL network or a LambdaCDM network can be used.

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
        if {"w", "wa"} <= inputs or (not varies_dark_energy and _is_fixed_lcdm(info)):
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

    # The comprehension creates a separate list for each point. Sharing a list would
    # attribute one rejection to several points.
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
                # Some benchmarks send w and wa separately to CAMB.
                # The network's support may instead be stated in their sum.
                if "w0pwa" == argument and argument not in point:
                    today = "w0" if "w0" in info["params"] else "w"
                    w = point.get(today, _dark_energy_value(info=info, name=today))
                    if argument not in info["params"]:
                        wa = point.get("wa", _dark_energy_value(info=info, name="wa"))
                        if isinstance(w, (int, float)) and isinstance(wa, (int, float)):
                            value = w + wa
                    elif isinstance(value, str) and "".join(value.split()) == f"lambda{today}:{today}":
                        value = w
                if not isinstance(value, (int, float)):
                    raise ValueError(
                        f"The EMUL2 support cut {name} needs a value of {argument}.",
                    )
                values.append(float(value))

            # The star passes one positional argument per value in the order declared
            # by the prior function. A rejected point stays outside on later cuts.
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

    # The operator & tests both masks at each row. Keep out-of-range cosmologies
    # separate from numerical failures inside the domain.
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
      ValueError if 20 times the requested number of proposals still
      leaves too few cosmologies in the sigma8 window.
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

    # The radiation density can be a sampled parameter or a fixed value. Only the
    # latter gives a single value to compare across runs.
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

    # Collect every nonstandard nonlinear or neutrino setting in one report.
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

    # Both neutrino keys must agree with the shared physical convention.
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

    # A directory can contain settings from several probes. Check every record before
    # accepting the forecast.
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


# Compare EE2 implementations on the survey's actual inputs and time the boost alone.
#
# EuclidEmulator2 (EE2) predicts the nonlinear boost: the ratio of the
# nonlinear to the linear matter power spectrum. This module captures the
# survey's actual EE2 inputs at one point, replays them against each
# installed EE2 implementation, compares the returned boosts, and times
# the boost call alone, separated from the rest of the likelihood. The
# timing thread counts are sized to the rank's CPUs so a contended
# machine cannot masquerade as a slow implementation. main() drives the
# capture, comparison and report; redraw() rebuilds the saved figures
# without recomputing.

# How to read this module
# -----------------------
# Start at capture_point for the survey inputs, compare for the two EE2
# boost predictions, and time_boost for the isolated timing. timing_capacity
# limits the team to CPUs the rank can actually use. main runs the saved
# comparison; redraw only reuses records. The boost is nonlinear matter power
# divided by linear matter power at the same wave number and redshift.


PARAMETERS = {
    "Omm": "omegam",
    "As": "As",
    "Omb": "omegab",
    "ns": "ns",
    "h": "H0",
    "mnu": "mnu",
    "w": "w",
    "wa": "wa",
}


def timing_capacity(
    cpus,  # initial rank mask, or None without the Linux affinity API
    topology=Path("/sys/devices/system/cpu"),  # Linux CPU topology
    environment=None,  # explicit OpenMP settings for a topology check
):
    """Count CPU places for the benchmark without dropping siblings from the mask.

    With OMP_PLACES=cores, two hardware threads of the same core form
    one place. If sysfs is hidden, the driver still supplies the rank's
    thread limit. Each worker also checks its runtime's actual places.
    """
    if environment is None:
        environment = os.environ
    if cpus is None:
        capacity = os.cpu_count() or 1
    else:
        capacity = len(cpus)
    limit = environment.get("OMP_THREAD_LIMIT", "")
    if limit.isdecimal():
        capacity = min(capacity, int(limit))

    # Logical CPUs with the same sibling list share a physical core. A set counts each
    # such list once.
    if cpus is not None and "cores" == environment.get("OMP_PLACES", "").lower():
        siblings = set()
        for cpu in cpus:
            path = topology / f"cpu{cpu}" / "topology/thread_siblings_list"
            try:
                siblings.add(path.read_text().strip())
            except (FileNotFoundError, PermissionError):
                return capacity
        capacity = min(capacity, len(siblings))
    return capacity


def timing_thread_counts(capacity):
    """Choose the usual EE2 thread counts without exceeding this rank's CPUs.

    Arguments:
      capacity = positive number of CPUs available to the rank.

    Returns:
      Tuple of distinct OpenMP thread counts in increasing order.

    Raises:
      ValueError when no CPU capacity was measured.
    """
    if capacity is None or 1 > capacity:
        raise ValueError(
            f"EE2 timing needs at least one available CPU; measured {capacity}."
        )
    counts = []
    for count in (1, min(4, capacity), min(8, capacity)):
        if count not in counts:
            counts.append(count)
    return tuple(counts)


def timing_tags(timings):
    """Order the original and measured Cocoa timing records by thread count.

    Arguments:
      timings = mapping of timing tags to records with omp_max_threads.

    Returns:
      Tuple of tags with original first and Cocoa counts ascending.
    """
    cocoa = []
    for tag, record in timings.items():
        if tag.startswith("cocoa"):
            cocoa.append((record["omp_max_threads"], tag))
    cocoa.sort()
    ordered = ["original"]
    for _, tag in cocoa:
        ordered.append(tag)
    return tuple(ordered)


def capture_point(
    model,  # evaluated survey model supplying live CAMB parameters
    u,  # survey test inputs and compiled interface name
    example,  # frozen shear model used by the EE2 modification check
    label,  # cocoa or original
    directory,  # temporary comparison directory
    index,  # one-based cosmology number
):
    """Keep the inputs used by get_boost2 and the just-evaluated survey prediction."""
    import numpy as np

    directory = Path(directory)
    ci = _interface(u)
    like = model.likelihood[u.EXAMPLES[example]["likelihood"]]
    if 1 == index:
        np.save(directory / f"{label}_precision.npy", ci.get_inv_cov_masked())
        # Save the actual z < 10 and h/Mpc grids for both builds.
        np.savez(
            directory / f"{label}_grid.npz",
            z=like.z_interp_2D[like.z_interp_2D < 10],
            k=10**np.linspace(-2.0589, 0.973, like.len_log10k_interp_2D),
        )
    params = [model.provider.get_param(name) for name in PARAMETERS.values()]
    params[list(PARAMETERS).index("h")] /= 100.0
    # The provider supplies total neutrino mass in eV and the physical
    # primordial amplitude A_s. EE2 takes these values directly.
    np.savez(
        directory / f"{label}_{index}.npz",
        params=params,
        vector=_masked_vector_fn(u, ci)(),
    )


def time_boost(
    module,  # EE2 binary imported by this isolated interpreter
    directory,  # replay inputs and temporary boost arrays
    tag,  # timing label identifying the implementation and OpenMP setting
    threads,  # configured OpenMP maximum; upstream is serial
    expected_site,  # directory that must contain the imported extension
    entry_cpus,  # Linux worker CPU mask captured before native imports
):
    """Measure ten changed cosmologies after warming the public production boost API."""
    import numpy as np

    from threadpoolctl import threadpool_info

    binary = Path(module.__file__).resolve()
    if not binary.is_relative_to(Path(expected_site).resolve()):
        raise RuntimeError(f"Wrong EE2 binary for {tag}: {binary}")
    installed = tag != "original"
    maximum = None
    available_places = None
    if installed:
        runtime = ctypes.CDLL(str(binary))
        get_places = getattr(runtime, "omp_get_num_places", None)
        if get_places is not None:
            available_places = get_places()
            if 0 < available_places < threads:
                raise RuntimeError(
                    f"EE2 {tag} requests {threads} threads but the bound worker "
                    f"has {available_places} OpenMP places; reduce the thread count."
                )
        runtime.omp_set_num_threads(threads)
        maximum = runtime.omp_get_max_threads()
        if (
            maximum != threads
            or runtime.omp_get_thread_limit() < threads
            or runtime.omp_get_dynamic()
        ):
            raise RuntimeError(f"Unexpected EE2 OpenMP settings for {tag}.")
    blas = sorted({p["num_threads"] for p in threadpool_info() if p["user_api"] == "blas"})
    if blas != [1]:
        raise RuntimeError(f"Expected one BLAS thread, measured {blas}.")
    directory = Path(directory)
    with np.load(directory / "inputs.npz") as saved:
        params, z, k = saved["params"], saved["z"], saved["k"]
    emulator = module.PyEuclidEmulator() if installed else None
    points = [dict(zip(PARAMETERS, row, strict=True)) for row in params]
    # Warm on the last point, then time every distinct cosmology once in order.
    module.get_boost2(points[-1], z, emulator, k)
    seconds = []
    cpu_seconds = []
    boosts = []
    for point in points:
        cpu_start = process_time()
        start = perf_counter()
        nodes, boost = module.get_boost2(point, z, emulator, k)
        seconds.append(perf_counter() - start)
        cpu_seconds.append(process_time() - cpu_start)
        np.testing.assert_array_equal(k, nodes)
        boost = np.asarray(boost)
        if (
            boost.shape != (z.size, k.size)
            or not np.isfinite(boost).all()
            or np.any(boost <= 0)
        ):
            raise ValueError(f"Invalid nonlinear boost for {point}.")
        boosts.append(boost.copy())
    np.save(directory / f"{tag}_boost.npy", boosts)
    record = {
        "implementation": "Cocoa" if installed else "upstream serial",
        "omp_max_threads": maximum,
        "blas_threads": blas,
        "entry_cpus": entry_cpus,
        "omp_available_places": available_places,
        "seconds": seconds,
        "cpu_seconds": cpu_seconds,
        "cpu_per_wall": sum(cpu_seconds) / sum(seconds),
        "mean_seconds": float(np.mean(seconds)),
        "mean_cpu_seconds": float(np.mean(cpu_seconds)),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "binary": binary.name,
        "training_sha256": hashlib.sha256(
            (binary.parent / "euclidemu2/ee2_bindata.dat").read_bytes()
        ).hexdigest(),
    }
    (directory / f"{tag}.json").write_text(json.dumps(record, indent=2) + "\n")


def compare(
    u,  # survey test helpers
    output,  # output file or folder
):
    """Build the original once, run the existing matched survey check, then time EE2."""
    output.mkdir(parents=True, exist_ok=False)
    from .freeze import configure_nmodels_threads

    # Set the thread budget before importing NumPy, which may initialize a BLAS thread
    # pool on import.
    configure_nmodels_threads(u=u)
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="ee2_test_") as work:
        work = Path(work)
        prefix = work / "upstream"
        prefix.mkdir()
        original_site = build_original_ee2(str(prefix))
        official = Path(original_site) / "euclidemu2/ee2_bindata.dat"
        training_sha = hashlib.sha256(official.read_bytes()).hexdigest()
        checkout = Path(os.environ["ROOTDIR"]) / "external_modules/code/euclidemu2"
        trained = (checkout / "ee2_bindata.dat").read_bytes()
        if training_sha != hashlib.sha256(trained).hexdigest():
            raise ValueError("Original and modified builds have different training data.")

        # Both builds must see the same ten cosmologies and the same grid. Checking
        # those inputs first isolates changes in the boost algorithm.
        for tag, reference, site in (
            ("cocoa", None, None),
            ("original", "cocoa", original_site),
        ):
            result = u._H._ee2_comparison_block(
                example="example1",
                label=tag,
                vectors_dir=str(work),
                reference_label=reference,
                original_site=site,
                save_boost_inputs=True,
            )
        with np.load(work / "cocoa_grid.npz") as grid:
            z, k = grid["z"], grid["k"]
        with np.load(work / "original_grid.npz") as grid:
            np.testing.assert_array_equal(z, grid["z"])
            np.testing.assert_array_equal(k, grid["k"])
        predictions = {}
        parameters = {}
        for tag in ("cocoa", "original"):
            vectors, cosmos = [], []
            for index in range(1, 11):
                with np.load(work / f"{tag}_{index}.npz") as one:
                    vectors.append(one["vector"])
                    cosmos.append(one["params"])
            predictions[tag] = np.array(vectors)
            parameters[tag] = np.array(cosmos)
        np.testing.assert_array_equal(parameters["cocoa"], parameters["original"])
        params = parameters["cocoa"]
        if len(np.unique(params, axis=0)) != 10:
            raise ValueError("EE2 timing requires ten distinct cosmologies.")

        # Each row of delta is one cosmology. The repeated i in the einsum output
        # retains one quadratic distance per row.
        precision = np.load(work / "cocoa_precision.npy")
        np.testing.assert_array_equal(np.load(work / "original_precision.npy"), precision)
        delta = predictions["cocoa"] - predictions["original"]
        distances = np.einsum("ij,ij->i", delta @ precision, delta)
        if not np.isfinite(distances).all() or np.any(distances < 0):
            raise ValueError("Invalid EE2 survey prediction distances.")
        np.savez(work / "inputs.npz", params=params, z=z, k=k)
        installed_site = Path(os.environ["ROOTDIR"]) / ".local"
        timings = {}
        reference_boost = None
        capacity = timing_capacity(cpus=RANK_CPUS)
        requested = []
        for count in timing_thread_counts(capacity):
            requested.append((f"cocoa{count}", count))
        requested.append(("original", 1))

        # Use a fresh process per thread count. OpenMP can read the environment when
        # the extension first loads.
        for tag, threads in requested:
            env = dict(os.environ)
            shared_root = str(Path(__file__).resolve().parent.parent)
            env["PYTHONPATH"] = shared_root + os.pathsep + env.get("PYTHONPATH", "")
            env.update(
                OMP_NUM_THREADS="1",
                OMP_THREAD_LIMIT=str(threads),
                OMP_DYNAMIC="FALSE",
                OPENBLAS_NUM_THREADS="1",
                OPENBLAS_DEFAULT_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            # The shim adapts the original EE2 interface to the same call
            # used for the installed build. It runs only in that worker.
            shim, site = "", str(installed_site)
            if "original" == tag:
                shim, site = EE2_ORIGINAL_SHIM, original_site
                env["PYTHONPATH"] = site + os.pathsep + env.get("PYTHONPATH", "")

            # Capture the launch mask in the child before EE2 has a chance to bind its
            # main thread to one core.
            code = (
                "import os\n"
                "entry_cpus = (sorted(os.sched_getaffinity(0)) "
                "if hasattr(os, 'sched_getaffinity') else None)\n"
                "from shared_test_units.emulator_inputs_and_ee2 import time_boost\n"
                "import euclidemu2\n" + shim + "\n"
                f"time_boost(euclidemu2, {str(work)!r}, {tag!r}, "
                f"{threads}, {site!r}, entry_cpus)"
            )
            run_worker([sys.executable, "-c", code], env=env, check=True)
            timings[tag] = json.loads((work / f"{tag}.json").read_text())
            if RANK_CPUS is not None and timings[tag]["entry_cpus"] != sorted(RANK_CPUS):
                raise RuntimeError(
                    f"EE2 {tag} worker CPU mask {timings[tag]['entry_cpus']} differs "
                    f"from rank mask {sorted(RANK_CPUS)}; check worker affinity."
                )

            # A change of thread count alone must preserve the boost array exactly.
            # The independent upstream build is compared by fractional error.
            if timings[tag]["training_sha256"] != training_sha:
                raise ValueError(f"Training data differ for {tag}.")
            boost = np.load(work / f"{tag}_boost.npy")
            if reference_boost is None:
                reference_boost = boost
            elif "original" != tag:
                np.testing.assert_array_equal(boost, reference_boost)
            else:
                fractional = np.max(np.abs(boost / reference_boost - 1), axis=(1, 2))

    # Save the unrounded vectors and their common precision so the distance can be
    # checked without rebuilding either emulator.
    np.savez_compressed(
        output / "ee2_predictions.npz",
        parameter_names=list(PARAMETERS),
        parameters=params,
        redshifts=z,
        k_h_Mpc=k,
        cocoa_vectors=predictions["cocoa"],
        original_vectors=predictions["original"],
        precision=precision,
        delta_chi2=distances,
        printed_delta_chi2=result["dchi2_vs_reference"],
        maximum_relative_boost_difference=fractional,
    )
    report = {
        "project": Path(u.TESTS_DIR).parent.name,
        "system": platform.platform(),
        "processor": platform.machine(),
        "upstream_commit": EE2_ORIGINAL_COMMIT,
        "cocoa_commit": subprocess.check_output(
            ["git", "-C", str(Path(os.environ["ROOTDIR"]) / "external_modules/code/euclidemu2"),
             "rev-parse", "HEAD"], text=True,
        ).strip(),
        "training_data_sha256": training_sha,
        "survey": "Cosmic shear, NLA",
        "grid": [len(z), len(k)],
        "timings": timings,
        "maximum_delta_chi2": float(distances.max()),
        "maximum_relative_boost_difference": float(fractional.max()),
    }
    (output / "ee2_timing.json").write_text(json.dumps(report, indent=2) + "\n")
    redraw(output)

    # The printed data vector has its own rounding error. Both representations must
    # pass the same survey threshold.
    printed = np.asarray(result["dchi2_vs_reference"])
    report_measurements(
        distances=distances,
        printed=printed,
        timings=timings,
        tolerance=u.CHI2_TOLERANCE,
    )
    if not np.isfinite(printed).all() or max(distances.max(), printed.max()) >= (
        u.CHI2_TOLERANCE
    ):
        raise AssertionError(f"Modified EE2 fails the survey tolerance {u.CHI2_TOLERANCE}.")


def report_measurements(
    distances,  # survey distances from the unrounded vectors
    printed,  # survey distances from the printed vectors
    timings,  # one timing record per implementation and thread count
    tolerance,  # survey's strict accuracy limit
):
    """Report one verdict per cosmology, followed by descriptive boost timings.

    Both vector representations must pass. The terminal formatter shows
    these results while the log retains the full numerical configuration.
    """
    import numpy as np

    if printed.shape != distances.shape:
        raise ValueError("The two EE2 comparisons must cover the same cosmologies.")

    # The masks combine row by row. A cosmology counts once even if both vector
    # comparisons fail.
    passed_rows = np.isfinite(printed) & (distances < tolerance) & (printed < tolerance)
    passed = int(np.count_nonzero(passed_rows))
    maximum = np.maximum(distances, printed).max()
    print(f"EE2_REPORT accuracy\t{len(distances)}\t{passed}\t"
          f"{maximum:.8g}\t{tolerance:.8g}", flush=True)
    for index in np.flatnonzero(~passed_rows):
        print(f"FAIL EE2 cosmology {index + 1}   "
              f"vector Δχ² {distances[index]:.4g}, "
              f"printed vector Δχ² {printed[index]:.4g}", flush=True)

    # The speed ratio uses the original serial implementation as its numerator for
    # every thread count.
    upstream = timings["original"]["mean_seconds"]
    for tag in timing_tags(timings):
        measured = timings[tag]
        threads = measured["omp_max_threads"] or "serial"
        mean = measured["mean_seconds"]
        print(f"EE2_REPORT speed\t{tag}\t{threads}\t"
              f"{1000 * mean:.8g}\t{upstream / mean:.8g}", flush=True)


def redraw(directory):
    """Draw the ten survey distances and tabulate elapsed boost times from disk."""
    import numpy as np

    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator

    # The saved column names fix the parameter order. Convert the primordial amplitude
    # to the plotted units of 10^9 A_s.
    with np.load(directory / "ee2_predictions.npz") as saved:
        names = list(saved["parameter_names"])
        omega = saved["parameters"][:, names.index("Omm")]
        amplitude = 1.e9 * saved["parameters"][:, names.index("As")]
        scores = saved["delta_chi2"]
    report = json.loads((directory / "ee2_timing.json").read_text())
    project_titles = {
        "lsst_y1": "LSST Y1",
        "roman_real": "Roman real space",
        "roman_fourier": "Roman Fourier space",
        "roman_kl": "Roman KL",
        "des_y3": "DES Y3",
        "desy1xplanck": "DES Y3 × Planck PR4",
    }
    project = report.get("project", "")
    title = project_titles.get(project, project or "Survey")

    # Save the timings in milliseconds while taking the speed ratio in the original
    # units.
    timings = report["timings"]
    serial = timings["original"]["mean_seconds"]
    lines = ["implementation\tOpenMP_threads\tmean_ms\tspeedup_vs_upstream"]
    for tag in timing_tags(timings):
        run = timings[tag]
        mean = run["mean_seconds"]
        count = run["omp_max_threads"] or "serial"
        lines.append(
            f"{run['implementation']}\t{count}\t{mean*1000:.8g}\t{serial/mean:.8g}"
        )
    (directory / "ee2_speed.tsv").write_text("\n".join(lines) + "\n")
    with matplotlib.rc_context():
        set_figure_style()
        figure, ax = plt.subplots(figsize=(7.4, 5.2), layout="constrained")
        figure.suptitle(
            f"{title}: Cocoa versus original EE2\nCosmic shear prediction distance",
            fontsize=16,
        )

        # Zero has no logarithm. Anchor the colour scale on positive distances and
        # plot exact matches at its lower limit.
        positive = scores[scores > 0]
        lower = 1.e-6
        if len(positive):
            lower = min(1.e-1, 10**np.floor(np.log10(positive.min())))
        upper = (max(lower * 10., 10**np.ceil(np.log10(positive.max())))
                 if len(positive) else lower * 10.)
        points = ax.scatter(
            omega,
            amplitude,
            c=np.maximum(scores, lower),
            cmap="cividis",
            norm=LogNorm(vmin=lower, vmax=upper, clip=True),
            edgecolors="black",
            linewidths=0.8,
            s=100,
        )
        ax.set_xlabel(r"$\Omega_\mathrm{m}$", fontsize=24)
        ax.set_ylabel(r"$10^9 A_\mathrm{s}$", fontsize=24)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(.12)
        ax.tick_params(labelsize=19)
        color = figure.colorbar(points, ax=ax, pad=.035)
        color.set_label(r"Cosmic shear $\Delta\chi^2$", fontsize=21)
        color.ax.tick_params(labelsize=17)
        prefix = directory / "ee2_modifications"
        figure.savefig(prefix.with_suffix(".png"), dpi=180)
        figure.savefig(prefix.with_suffix(".pdf"))
        plt.close(figure)
    return prefix.with_suffix(".png")


def main(
    u,  # survey test helpers
    argv,  # command arguments
):
    """Run the matched original comparison, inspect its settings, or redraw its output."""

    # Require an explicit benchmark or redraw action before reading model inputs.
    parser = argparse.ArgumentParser(description="Compare EuclidEmulator2 implementations on a common sample.")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--ee2-benchmark", type=Path, metavar="NEW_DIRECTORY")
    actions.add_argument("--redraw-ee2", type=Path, metavar="RESULT_DIRECTORY")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify inputs without building EE2.",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="With --ee2-benchmark, copy the published files into "
             "tests/data_vector/figures/ee2_modifications/ (in a run of "
             "run_end_to_end.sh, its copy).",
    )

    # A redraw needs saved results; a fresh benchmark checks frozen inputs first.
    args = parser.parse_args(argv)
    if args.redraw_ee2 is not None:
        print(redraw(args.redraw_ee2))
        return
    u.require_cocoa_environment()
    u.verify_frozen()
    info = u.load_frozen_info("example1", tatt=False)
    like = info["likelihood"][u.EXAMPLES["example1"]["likelihood"]]
    if len(u.NONLINEAR_COMPARISON_POINTS) != 10:
        raise ValueError("Expected ten named EE2 cosmologies.")
    print(json.dumps({
        "ordinary_likelihood": u.EXAMPLES["example1"]["likelihood"],
        "integration_accuracy": like["integration_accuracy"],
        "non_linear_emul": 1,
        "camb": info["theory"]["camb"]["extra_args"],
        "points": u.NONLINEAR_COMPARISON_POINTS,
        "upstream_commit": EE2_ORIGINAL_COMMIT,
        "boost_openmp_threads": list(timing_thread_counts(timing_capacity(cpus=RANK_CPUS))),
        "blas_threads": 1,
    }, indent=2), flush=True)

    # Installation is valid only with a newly computed benchmark record.
    if args.install and args.ee2_benchmark is None:
        parser.error("--install needs --ee2-benchmark")
    if not args.dry_run:
        started = perf_counter()
        try:
            compare(u, args.ee2_benchmark.resolve())
            if args.install:
                install(u, args.ee2_benchmark.resolve())
        finally:
            print(f"EE2_REPORT elapsed\t{perf_counter() - started:.2f}", flush=True)


def install(
    u,  # survey test helpers
    directory,  # record directory
):
    """Copy the published files of a finished benchmark into the tests.

    The data-vector guide links the timing table, the timing record, the
    shear vectors and the figure of tests/data_vector/figures/
    ee2_modifications/. baseline_yamls.test_output names that folder, or
    its copy in a run of run_end_to_end.sh, so a run never writes tests/.

    Arguments:
      u         = the project's test utilities (TESTS_DIR).
      directory = the folder --ee2-benchmark wrote.

    Returns:
      nothing; prints each installed file.

    Raises:
      FileNotFoundError when the folder lacks one of the files.
    """
    import shutil

    from .baseline_yamls import test_output

    names = (
        "ee2_speed.tsv",
        "ee2_timing.json",
        "ee2_predictions.npz",
        "ee2_modifications.png",
    )
    # every file must exist before the first copy
    for name in names:
        if not (directory / name).is_file():
            raise FileNotFoundError(f"{directory / name} is missing; rerun --ee2-benchmark")
    for name in names:
        target = test_output(u.TESTS_DIR, os.path.join("data_vector", "figures",
                                                        "ee2_modifications", name))
        shutil.copyfile(directory / name, target)
        print(f"Installed {target}", flush=True)
