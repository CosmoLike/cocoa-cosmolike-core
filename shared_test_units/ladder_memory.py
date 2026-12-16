"""Read native integration and w0wa settings from the project test drivers.

The memory advisor uses these resolved likelihood options to size arrays before
MPI starts. This module imports the project's test driver and builds its
settings; it never constructs a Cobaya model or evaluates a data vector.
"""

from pathlib import Path
import re
import runpy


def possible_lens_term(
    parameters,  # Cobaya bin parameters of the actual trial
    term,  # B2 (one-loop galaxy bias) or BMAG (magnification)
):
    """Only exclude a kernel if every corresponding parameter is fixed at zero.

    A sampled parameter, a computed value or a missing declaration leaves
    the expensive path possible. Both as-supplied numbers and Cobaya's
    resolved value dictionaries can specify a constant.
    """
    found = False
    for name, definition in parameters.items():
        if not re.fullmatch(r".+_" + term + r"_[0-9]+", name):
            continue
        found = True
        if isinstance(definition, dict):
            if "prior" in definition:
                return True
            definition = definition.get("value")
        if definition != 0:
            return True
    return not found


def _active_blocks(
    name,  # resolved likelihood name
):
    """Map an optical likelihood to the probe blocks it evaluates.

    Arguments:
      name = resolved likelihood name ending in its probe combination.

    Returns:
      tuple of lower-case active probe blocks.
    Raises:
      ValueError for a combination this adapter cannot size.
    """
    from .survey_accuracy import BLOCKS

    probe = name.rsplit(".", 1)[-1]
    if probe not in BLOCKS:
        raise ValueError(f"likelihood {name!r} needs an active-probe mapping")
    return BLOCKS[probe]


def _lcdm_trials(
    project: Path,  # absolute Cocoa project path
):
    """Yield the LCDM native integration scan from its project test driver.

    The shared trial-input builder applies the same frozen example, TATT
    choice, current non-Limber controls, and native quadrature tuple as the
    actual scan. This reads YAMLs and frozen Python data only.

    Arguments:
      project = absolute Cocoa project path.

    Returns:
      iterator of (label, likelihood, active, parameters) scan rows.
    """
    from .baseline_yamls import _class_options
    from .freeze import _read_freeze_source
    from .native_integration import (
        NATIVE_EXTENDED_CANDIDATES,
        NATIVE_EXTENDED_FINER,
        NATIVE_EXTENDED_REFERENCE,
        NATIVE_KEYS,
        _native_trial_info,
    )

    driver = project / "tests/data_vector/test_accuracy.py"
    namespace = runpy.run_path(str(driver))
    test_inputs = namespace["u"]
    reference = namespace.get("NATIVE_REFERENCE", NATIVE_EXTENDED_REFERENCE)
    finer = namespace.get("NATIVE_FINER", NATIVE_EXTENDED_FINER)
    settings = list(NATIVE_EXTENDED_CANDIDATES)
    settings.extend((reference, finer))
    for family, config in namespace["NATIVE_FAMILIES"].items():
        example = config["example"]
        case = test_inputs.EXAMPLES[example]
        source = _read_freeze_source(
            project_dir=str(project),
            source=case["provenance"],
        )
        expected_camb = source["theory"]["camb"]["extra_args"]
        # Cobaya fills omitted options in the frozen examples from the
        # likelihood class, including the lensing-efficiency grid.
        info, name, _ = _native_trial_info(
            u=test_inputs,
            config=config,
            expected_camb=expected_camb,
            setting=reference,
        )
        active = _active_blocks(name=name)
        defaults = _class_options(project_dir=project, likelihood_name=name)
        defaults.update(info["likelihood"][name])
        # As in _native_point_settings, only these quadrature keys change.
        for index, setting in enumerate(settings):
            native = defaults.copy()
            native.update(zip(NATIVE_KEYS, setting, strict=True))
            kind = "candidate"
            if index == len(settings) - 2:
                kind = "reference"
            elif index == len(settings) - 1:
                kind = "finer"
            label = f"lcdm native {family} {kind} {setting}"
            yield label, native, active, info["params"]


def trials(
    project: Path,  # absolute Cocoa project with test_w0wa_accuracy.py
):
    """Yield w0wa and LCDM projection settings from the project tests.

    The project drivers resolve their own baseline YAMLs and construct the
    candidate ladders. This adapter reads those results without copying any
    numerical rungs. Its labels name the driver stage, probe, and candidate.
    Dataset paths remain as the resolved likelihood declares them.

    Arguments:
      project = absolute Path to a Cocoa project directory.

    Returns:
      an iterator of (label, likelihood, active, parameters), where
      likelihood is the full merged likelihood options dictionary, active
      is the tuple of probe names and parameters holds the lens terms.

    Raises:
      ValueError when the project path or a resolved likelihood is incomplete;
      FileNotFoundError when the project has no w0wa accuracy driver.
    Side effects: imports the project's Python test helpers; no files are
      written and no numerical model is built.
    """
    driver = project / "tests/data_vector/test_w0wa_accuracy.py"
    namespace = runpy.run_path(str(driver))
    for probe in namespace["PROBES"]:
        info, name = namespace["configuration"](probe=probe)
        likelihood = info["likelihood"][name]
        active = _active_blocks(name=name)
        for key in ("data_file", "path"):
            if key not in likelihood or likelihood[key] is None:
                raise ValueError(
                    f"resolved likelihood {name!r} has {key} = "
                    f"{likelihood.get(key)!r}; set it in the example YAML"
                )
        parameters = info["params"]
        ladder, finer = namespace["candidates"](
            info=info,
            like=name,
            probe=probe,
        )
        for setting_name, setting in ladder:
            label = f"w0wa {probe} candidate {setting_name}"
            yield label, setting["likelihood"], active, parameters
        yield f"w0wa {probe} candidate finer", finer["likelihood"], active, parameters

        post = namespace["cosmolike_post_settings"](
            info=info,
            like=name,
            probe=probe,
            finer=finer,
        )
        yield (
            f"w0wa {probe} post mcmc",
            post["mcmc"]["likelihood"],
            active,
            parameters,
        )
        for row, setting in zip(post["grid"], post["candidates"], strict=True):
            label = f"w0wa {probe} post grid {row}"
            yield label, setting["likelihood"], active, parameters
        for group in ("rungs", "combined", "nonlimber", "nonlimber_combined"):
            for setting_name, setting in post[group]:
                label = f"w0wa {probe} post {group} {setting_name}"
                yield label, setting["likelihood"], active, parameters
        for target in ("reference", "finer_reference"):
            label = f"w0wa {probe} post {target}"
            yield label, post[target]["likelihood"], active, parameters
    yield from _lcdm_trials(project=project)
