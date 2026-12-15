"""Check supplied matter tables beside the shared variance calculation.

The projection model reads an absolute matter bispectrum supplied by theory.
The legacy fit-anchor argument cannot select or renormalize that bispectrum.
The companion test_snapshot.py checks the shared FFTLog variance numerically.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared_test_units import worker_process
from shared_test_units.tests.native_3pcf import selected_helper, selected_module

import numpy as np
import pytest

compiled = selected_module()
inputs = selected_helper()

SIDES = np.array([[0.3, 0.4, 0.5], [0.8, 1.0, 1.3]])
REDSHIFTS = np.array([0.2, 0.8])


def matter(model):
    """Read two unequal triangles from one immutable model owner."""
    return model.matter(sides=SIDES, redshifts=REDSHIFTS)


def install_baseline(
    core,  # native three-point bridge
    physical,  # installed power and cosmology inputs
    baseline,  # absolute matter bispectrum table
):
    """Certify a complete supplied B against the installed physical inputs."""
    core.set_baseline_bispectrum(
        baseline=baseline,
        omega_m_z=np.full(shape=physical["z"].shape, fill_value=0.3),
        sigma8=physical["sigma8"],
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_supplied_b_owns_inputs_and_preserves_power(adapter):
    """Changing caller arrays cannot change the full B or linear power."""
    physical = inputs.supplied_inputs()
    baseline = inputs.baseline_input(varying=False)
    factory = getattr(compiled, adapter).PhysicsModelWithBispectrum
    model = factory(**physical, baseline=baseline)
    expected_matter = matter(model)
    wave = np.ascontiguousarray(physical["k"][10:60:8])
    expected_power = physical["p_linear0"][10:60:8].copy()
    np.testing.assert_allclose(expected_matter, 7.0, rtol=2.0e-14)
    baseline["log_bispectrum"][:] = 99.0
    physical["p_linear0"][:] = 99.0
    np.testing.assert_array_equal(matter(model), expected_matter)
    np.testing.assert_allclose(
        model.power(k=wave, z=np.zeros_like(wave), mode=0),
        expected_power,
        rtol=2.0e-14,
    )


@pytest.mark.parametrize("adapter", ["production", "notebook"])
def test_legacy_fit_argument_does_not_select_matter(adapter):
    """A retired fit input cannot silently replace the theory-supplied B."""
    physical = inputs.supplied_inputs()
    baseline = inputs.baseline_input(varying=False)
    redshift = np.linspace(start=0.0, stop=2.0, num=33)
    fit = {
        "z": redshift,
        "rnl": 1.0 / (1.0 + redshift)**2,
        "neff": np.full(shape=redshift.size, fill_value=-1.8),
        "sigma8": 0.8 / (1.0 + redshift),
    }
    factory = getattr(compiled, adapter).PhysicsModelWithBispectrum
    first = factory(**physical, baseline=baseline)
    second = factory(**physical, baseline=baseline, variance=fit)
    np.testing.assert_array_equal(matter(first), matter(second))
    fit["rnl"] *= 1.1
    third = factory(**physical, baseline=baseline, variance=fit)
    np.testing.assert_array_equal(matter(first), matter(third))


def test_notebook_copies_strided_baseline():
    """The copying adapter accepts sliced B arrays with the same prediction."""
    physical = inputs.supplied_inputs()
    baseline = inputs.baseline_input(varying=False)
    sliced = {}
    for name, value in baseline.items():
        if isinstance(value, np.ndarray):
            sliced[name] = np.repeat(value, 2)[::2]
        else:
            sliced[name] = value
    first = compiled.production.PhysicsModelWithBispectrum(
        **physical,
        baseline=baseline,
    )
    second = compiled.notebook.PhysicsModelWithBispectrum(
        **physical,
        baseline=sliced,
    )
    np.testing.assert_array_equal(matter(first), matter(second))


@pytest.mark.parametrize(
    "mode,diagnostic",
    [
        ("missing", "install a theory-supplied matter bispectrum"),
        ("strided", "production baseline arrays must be contiguous float64"),
    ],
)
def test_current_input_refusals(
    mode,  # missing table or noncontiguous production input
    diagnostic,  # required diagnostic from the native guard
):
    """Missing B and a noncontiguous production table fail in native code."""
    result = worker_process.run_worker(
        args=[
            sys.executable,
            "-B",
            str(Path(__file__)),
            mode,
            "none",
        ],
        capture_output=True,
        text=True,
    )
    assert 1 == result.returncode
    assert diagnostic in result.stdout + result.stderr


def test_bridge_replacement_and_reset():
    """A/B/A table changes rebuild while returned models retain their B."""
    physical = inputs.physical_inputs()
    inputs.install_bridge(
        compiled=compiled,
        inputs=physical,
        install_scalars=True,
    )
    core = compiled.core
    first_table = inputs.baseline_input(varying=False)
    install_baseline(
        core=core,
        physical=physical,
        baseline=first_table,
    )
    first = core.model_from_core()
    first_values = matter(first)
    install_baseline(
        core=core,
        physical=physical,
        baseline=first_table,
    )
    assert core.model_from_core() is first
    second_table = inputs.baseline_input(amplitude=14.0, varying=False)
    install_baseline(
        core=core,
        physical=physical,
        baseline=second_table,
    )
    second = core.model_from_core()
    np.testing.assert_allclose(matter(second), 2.0 * first_values, rtol=2.0e-14)
    assert second is not first
    install_baseline(
        core=core,
        physical=physical,
        baseline=first_table,
    )
    np.testing.assert_array_equal(matter(core.model_from_core()), first_values)
    core.initial_setup()
    np.testing.assert_array_equal(matter(first), first_values)


@pytest.mark.parametrize("change", ["power", "cosmology"])
def test_bridge_refuses_stale_b_and_accepts_resupply(change):
    """A power or cosmology edit requires a matching supplied B."""
    command = [
        sys.executable,
        "-B",
        str(Path(__file__)),
        "stale",
        change,
    ]
    failed = worker_process.run_worker(
        args=command,
        capture_output=True,
        text=True,
    )
    assert 1 == failed.returncode
    assert "supplied matter bispectrum is out of date" in (
        failed.stdout + failed.stderr
    )
    command[3] = "resupply"
    passed = worker_process.run_worker(
        args=command,
        capture_output=True,
        text=True,
    )
    assert 0 == passed.returncode, passed.stdout + passed.stderr


def child(
    mode,  # refusal or recovery sequence
    change,  # input replaced after constructing the first model
):
    """Exercise a fatal bridge guard in a separate interpreter."""
    physical = inputs.physical_inputs()
    inputs.install_bridge(
        compiled=compiled,
        inputs=physical,
        install_scalars=True,
    )
    core = compiled.core
    baseline = inputs.baseline_input(varying=False)
    if "missing" == mode:
        core.model_from_core()
        return
    if "strided" == mode:
        sliced = {}
        for name, value in baseline.items():
            if isinstance(value, np.ndarray):
                sliced[name] = np.repeat(value, 2)[::2]
            else:
                sliced[name] = value
        supplied = inputs.supplied_inputs()
        compiled.production.PhysicsModelWithBispectrum(
            **supplied,
            baseline=sliced,
        )
        return
    install_baseline(
        core=core,
        physical=physical,
        baseline=baseline,
    )
    first = core.model_from_core()
    before = matter(first)
    if "power" == change:
        linear = physical["growth"][:, None]**2 * physical["p_linear0"][None, :]
        core.set_linear_power_spectrum(
            log10k=np.log10(physical["k"]),
            z=physical["z"],
            lnP=np.log(1.1 * linear).ravel(order="F"),
        )
    elif "cosmology" == change:
        core.set_cosmological_parameters(
            omega_matter=0.31,
            omega_baryon=0.05,
            hubble=70.0,
            omega_nu_h2=0.0,
        )
    else:
        raise ValueError(f"Unknown change: {change}")
    if "resupply" == mode:
        install_baseline(
            core=core,
            physical=physical,
            baseline=baseline,
        )
    elif "stale" != mode:
        raise ValueError(f"Unknown mode: {mode}")
    second = core.model_from_core()
    if "resupply" == mode:
        np.testing.assert_array_equal(matter(first), before)
        np.testing.assert_array_equal(matter(second), before)


if "__main__" == __name__:
    child(mode=sys.argv[1], change=sys.argv[2])
