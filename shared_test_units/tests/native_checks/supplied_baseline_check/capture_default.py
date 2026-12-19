#!/usr/bin/env python3
"""Capture unchanged-route outputs for comparison across private builds.

This script evaluates small analytic inputs from the selected project's
controlled-input module. It does not load survey observations or time an
implementation. Run it in separate processes against current supplied-B
extensions, then compare every saved array exactly. Use one and four
OpenMP threads in separate processes to check preparation ownership.

Arguments select the interface folder, pinned fixture folder, output NPZ,
and thread count. The fixture folder is the project's tests/ folder, which
holds the harness cocoa_test_utils.py, the helper that prepares the
project's controlled inputs and prediction setup.
All arrays are saved; a JSON companion records the binary and fixture hashes.
BLAS stays at one thread while OpenMP owns the requested worker count.

How to read this file:
  Read `capture` for the controlled physical inputs and arrays written to the NPZ.
  `main` validates the selected extension, fixture and output paths before calling it;
  the JSON companion records the input and binary hashes.
"""

import argparse
import hashlib
import importlib
import importlib.util
from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
from pathlib import Path
import sys


def capture(
    *,
    interface,  # Directory containing the selected native extension
    module,  # Explicit import name of the selected native extension
    fixtures,  # project tests directory containing cocoa_test_utils.py
    output,  # Destination NPZ; its parent must already exist
    threads,  # OpenMP workers, between one and six
):
    """Save deterministic default-route predictions and their source identity.

    Arguments:
        interface: Directory containing the selected native extension.
        module: Explicit import name of that extension.
        fixtures: Project tests/ folder holding the harness cocoa_test_utils.py.
        output: Destination NPZ; its parent must already exist.
        threads: OpenMP workers, between one and six.

    Returns:
        Nothing. Writes the NPZ and a neighboring JSON identity record.

    Raises:
        ValueError for unsupported worker counts or non-unit BLAS settings.
        FileNotFoundError when the extension or fixture is absent.
    """

    # Refuse unsupported worker counts before importing the extension or writing output.
    if 1 > threads or 6 < threads:
        raise ValueError("threads must be between one and six")
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        if "1" != os.environ.get(name, "1"):
            raise ValueError(f"{name} must be one; assign workers to OpenMP")
        os.environ[name] = "1"
    os.environ["OMP_NUM_THREADS"] = str(threads)

    # Confirm the selected binary and controlled fixture exist, then import exactly that
    # binary.
    binaries = [interface / (module + suffix)
                for suffix in EXTENSION_SUFFIXES
                if (interface / (module + suffix)).is_file()]
    if len(binaries) != 1:
        raise FileNotFoundError(
            f"Expected one selected extension for {module} in {interface}; "
            f"found {binaries}"
        )
    binary = binaries[0]
    fixture = fixtures / "cocoa_test_utils.py"
    for path in (binary, fixture):
        if not path.is_file():
            raise FileNotFoundError(path)
    sys.path.insert(0, str(interface))
    # The theory packages (bihalofit) live in cosmolike_core.
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    import numpy as np
    compiled = importlib.import_module(module)
    if Path(compiled.__file__).resolve() != binary.resolve():
        raise ImportError(
            f"Imported {compiled.__file__}; expected the selected {binary}"
        )
    # Load the harness by path, under the name the project tests use.
    harness_spec = importlib.util.spec_from_file_location(
        "cocoa_selected_3pcf_test_helper",
        fixture,
    )
    harness = importlib.util.module_from_spec(harness_spec)
    harness_spec.loader.exec_module(harness)
    compact_grid_settings = harness.compact_grid_settings
    physical_inputs = harness.physical_inputs
    from theory.bihalofit.variance import reference_physics_model

    compiled.set_omp_threads(nthreads=threads)

    # Use fixed small triangle shapes and redshifts for raw bispectrum and projected
    # checks.
    sides = np.array([[
        0.03,
        0.04,
        0.05,
    ], [
        0.2,
        0.3,
        0.4,
    ]])
    redshifts = np.array([0.2, 1.3])
    angular = np.array([[
        120.0,
        180.0,
        250.0,
    ], [
        200.0,
        270.0,
        340.0,
    ]])
    bins = np.array([
        0,
        1,
        0,
    ], dtype=np.int32)
    parameters = {
        "a1": 0.4,
        "a2": 0.7,
        "bta": 0.9,
        "ct": 0.2,
    }

    # Evaluate each input with and without native source readers, retaining every output
    # array.
    results = {}
    for source_readers in (False, True):
        inputs = physical_inputs()
        inputs["source_readers"] = source_readers
        model = reference_physics_model(factory=compiled.PhysicsModel, **inputs)
        prefix = f"source{int(source_readers)}"
        for component in (0, 1):
            results[f"{prefix}_matter{component}"] = model.matter(
                sides=sides,
                redshifts=redshifts,
                component=component,
            )
        for mode in range(3):
            mode_parameters = {**parameters, "power_mode": mode}
            results[f"{prefix}_power{mode}"] = model.power(
                k=sides[:, 0].copy(),
                z=redshifts,
                mode=mode,
            )
            results[f"{prefix}_ia{mode}"] = model.ia(
                sides=sides,
                redshifts=redshifts,
                parameters=mode_parameters,
            )
        # Preserve the previous projected route's mode without leaving the
        # loop's last choice in the shared parameter dictionary.
        projected_parameters = {**parameters, "power_mode": 2}
        for component in range(3):
            results[f"{prefix}_projected{component}"] = model.projected(
                sides=angular,
                bins=bins,
                parameters=projected_parameters,
                component=component,
            )
        grid = model.projection_grid(
            bins=bins,
            parameters=projected_parameters,
            settings=compact_grid_settings(reference_mode=0),
        )
        for component in range(3):
            results[f"{prefix}_grid{component}"] = grid.projected(
                sides=angular,
                component=component,
            )
        for name, values in model.radial().items():
            results[f"{prefix}_radial_{name}"] = values
    np.savez(file=output, **results)

    # The companion record identifies the exact binary and fixture bytes.
    identity = {
        "module": module,
        "interface_contract": "supplied_full_b",
        "matter_components": [0, 1],
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "fixture": fixture.name,
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "threads": threads,
        "blas_threads": 1,
        "array_count": len(results),
    }
    output.with_suffix(".json").write_text(
        json.dumps(obj=identity, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {len(results)} arrays to {output}")


def main():
    """Parse explicit paths and run one deterministic capture."""

    # Keep the public CLI explicit so a capture always names its selected binary and
    # fixture.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--interface",
        type=Path,
        required=True,
    )
    parser.add_argument("--module", required=True)
    parser.add_argument(
        "--fixtures",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
    )
    arguments = parser.parse_args()
    capture(
        interface=arguments.interface,
        module=arguments.module,
        fixtures=arguments.fixtures,
        output=arguments.output,
        threads=arguments.threads,
    )


if "__main__" == __name__:
    main()
