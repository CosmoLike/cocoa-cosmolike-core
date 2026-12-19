"""Check copied core variances and their optional halo-covariance consumer.

Set COCOA_3PCF_MODULE to the selected native extension and
COCOA_3PCF_TEST_HELPER to the project file providing controlled covariance
inputs. Put the extension and its dependencies on PYTHONPATH. These checks
use a power-law oracle and controlled arrays. They establish neither survey
convergence nor equivalence of factorized growth and an evolving spectrum.

How to read this file:
  Read `install_power` and `request_snapshot` for the controlled spectrum and result
  shape. The oracle tests compare analytic and quadrature variances; later tests
  exercise copied ownership, table replacement, halo covariance and native refusals.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from shared_test_units.worker_process import run_worker
from shared_test_units.tests.native_3pcf import selected_helper, selected_module

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.optimize import brentq
from scipy.special import gamma

compiled = selected_module()
survey_utils = selected_helper()


def install_power(
    amplitude=30.0,  # normalization of the power-law test spectrum
    reset=True,  # clear the installed state before setting the new spectrum
    slope=-2.2,  # spectral slope of the power-law input
):
    """Install P(k,z)=A k^slope a^2, with k in h/Mpc and no neutrinos.

    The default power-law slope matches FFTLog's bias and checks
    normalization. The parameterized oracle includes other slopes; the
    independent quadrature cases supply curved comparisons with and
    without a growing FFTLog tail.
    Dense redshift sampling limits interpolation of log power in redshift.
    """

    # Use one native worker for the analytic oracle, then install the same controlled
    # power law at every redshift.
    compiled.set_omp_threads(nthreads=1)
    core = compiled.core
    if reset:
        core.initial_setup()
    core.set_cosmological_parameters(
        omega_matter=0.3,
        omega_baryon=0.05,
        hubble=70.0,
        omega_nu_h2=0.0,
    )
    log10k = np.linspace(
        start=-5.0,
        stop=3.0,
        num=257,
    )
    wave = 10.0**log10k
    redshift = np.linspace(
        start=0.0,
        stop=40.0,
        num=4001,
    )

    # The outer product has one row per wave number and one column per redshift;
    # flattening follows the native input layout.
    power = amplitude * wave[:, None]**slope / (1.0 + redshift[None, :])**2
    core.set_linear_power_spectrum(
        log10k=np.log10(wave),
        z=redshift,
        lnP=np.log(power).ravel(),
    )
    return core


def request_snapshot(
    core,  # compiled CosmoLike interface under test
    z,  # redshift grid for the supplied physical quantities
    mass,  # mass nodes at which the variance is requested
    include_fit=True,  # also request the variance values needed for the fit
):
    """Request the current covariance's total-matter radius convention."""
    return core.variance_snapshot(
        z=z,
        mass=mass,
        reference_rho=2.77536627e11 * 0.3,
        include_fit=include_fit,
    )


def attach_snapshot(
    arguments,  # calculation arguments receiving the variance arrays
    snapshot,  # saved arrays of variance and fit quantities
):
    """Keep the coordinates and density with the variance values."""
    result = dict(arguments)
    result["halo_z"] = snapshot["z"]
    result["halo_mass"] = snapshot["mass"]
    result["halo_sigma2"] = snapshot["halo_sigma2"]
    result["halo_dlnsigma_dlnm"] = snapshot["halo_dlnsigma_dlnm"]
    result["halo_reference_rho"] = snapshot["reference_rho"]
    return result


@pytest.mark.parametrize("spectral_slope", [
    -2.5,
    -2.4,
    -2.2,
    -2.0,
    -1.5,
])
def test_power_law_oracle(spectral_slope):
    """Compare Gaussian/top-hat quantities with analytic infinite integrals."""
    core = install_power(slope=spectral_slope)
    z = np.array(object=[
        0.0,
        0.5,
        1.0,
    ])
    mass = np.array(object=[
        1.0e11,
        1.0e12,
        1.0e14,
    ])
    result = request_snapshot(
        core=core,
        z=z,
        mass=mass,
    )

    # The analytic variance scales with squared linear growth at each redshift.
    growth2 = (1.0 + z)**-2
    radius = np.cbrt(3.0 * mass / (4.0 * np.pi * result["reference_rho"]))
    exponent = 3.0 + spectral_slope
    # Integrating k^exponent against each window gives its Mellin
    # integral. These closed forms set the infinite-range reference.
    tophat = (4.5 * np.pi * gamma(4.0 - exponent) * gamma(exponent / 2.0)
              / (2.0**(4.0 - exponent) * gamma((5.0 - exponent) / 2.0)**2
                 * gamma(4.0 - exponent / 2.0)))

    # Compare the top-hat mass variance, nonlinear radius and sigma8 with closed-form
    # integrals.
    expected_sigma2 = (30.0 * tophat / (2.0 * np.pi**2)
                       * growth2[:, None] * radius[None, :]**-exponent)
    expected_rnl = (30.0 * gamma(exponent / 2.0) * growth2
                    / (4.0 * np.pi**2))**(1.0 / exponent)
    expected_sigma8 = np.sqrt(
        30.0 * tophat * growth2 / (2.0 * np.pi**2 * 8.0**exponent))
    np.testing.assert_allclose(
        result["rnl"],
        expected_rnl,
        rtol=1.0e-3,
    )
    np.testing.assert_allclose(
        result["neff"],
        spectral_slope,
        rtol=1.0e-3,
    )
    np.testing.assert_allclose(
        result["sigma8"],
        expected_sigma8,
        rtol=1.0e-3,
    )
    np.testing.assert_allclose(
        result["halo_sigma2"],
        expected_sigma2,
        rtol=1.0e-3,
    )
    np.testing.assert_allclose(
        result["halo_dlnsigma_dlnm"],
        -exponent / 6.0,
        rtol=1.0e-3,
    )


@pytest.mark.parametrize("spectrum", [
    "ordinary",
    "high_tail",
    "low_tail",
    "both_tails",
])
def test_curved_spectrum_quadrature(spectrum):
    """Compare a turnover spectrum with direct smoothing integrals.

    The reference integrates the supplied log-linear reconstruction, with
    its endpoint power laws, on 200001 log-k nodes. It shares no FFTLog
    coefficients or variance lookup with the C calculation.
    """
    core = install_power()
    log10k = np.linspace(
        start=-5.0,
        stop=3.0,
        num=513,
    )
    wave = 10.0**log10k
    redshift = np.linspace(
        start=0.0,
        stop=40.0,
        num=4001,
    )

    # Select a curved spectrum or a low-wave-number tail to test beyond the power-law
    # oracle.
    if "ordinary" == spectrum:
        linear = 2.0e4 * wave / (1.0 + (wave / 0.15)**2)**1.8
    elif "high_tail" == spectrum:
        linear = 2.0e4 * wave / (1.0 + (wave / 0.15)**2)**1.5
    elif "low_tail" == spectrum:
        linear = 30.0 * wave**-2.5 / (1.0 + (wave / 0.15)**2)**0.3
    else:
        linear = 30.0 * (wave**-2.5 + wave**-1.5)
    power = linear[:, None] / (1.0 + redshift[None, :])**2
    core.set_linear_power_spectrum(
        log10k=np.log10(wave),
        z=redshift,
        lnP=np.log(power).ravel(),
    )
    z = np.array(object=[
        0.0,
        0.5,
        1.0,
    ])
    mass = np.array(object=[
        1.0e11,
        1.0e12,
        1.0e14,
    ])
    actual = request_snapshot(
        core=core,
        z=z,
        mass=mass,
    )
    coarse_rnl = actual["rnl"].copy()
    if "low_tail" == spectrum:
        # Its z=1 crossing lies at R about 0.005 Mpc/h, where this
        # nearly saturated variance makes the inverse radius sensitive
        # to scale-factor sampling. Test the existing nested refinement
        # rather than relaxing the independent accuracy requirement.
        sampling = core.variance_sampling()
        for name in (
            "gaussian_radius_nodes",
            "gaussian_scale_factor_nodes",
            "gaussian_inverse_nodes",
        ):
            sampling[name] = 4 * (sampling[name] - 1) + 1
        core.set_variance_sampling(**sampling)
        actual = request_snapshot(
            core=core,
            z=z,
            mass=mass,
        )

    # Integrate an independent dense log-wave-number grid to check FFTLog interpolation
    # and tails.
    log_wave = np.log(wave)
    log_power = np.log(linear)
    # The low-tail cases have Delta^2 proportional to sqrt(k). Cutting
    # their independent integral at 1e-7 omits about 0.001 of variance,
    # enough to move the unit-variance radius. Extend the reference well
    # below that cutoff; this does not change the spectrum passed to C.
    nodes = np.linspace(
        start=np.log(1.0e-16),
        stop=np.log(1.0e4),
        num=200001,
    )
    values = np.interp(
        x=nodes,
        xp=log_wave,
        fp=log_power,
    )
    low = nodes < log_wave[0]
    high = nodes > log_wave[-1]
    values[low] = (log_power[0] + (nodes[low] - log_wave[0])
                   * (log_power[1] - log_power[0]) / (log_wave[1] - log_wave[0]))
    values[high] = (log_power[-1] + (nodes[high] - log_wave[-1])
                    * (log_power[-1] - log_power[-2])
                    / (log_wave[-1] - log_wave[-2]))
    k = np.exp(nodes)
    delta = np.exp(values + 3.0 * nodes) / (2.0 * np.pi**2)

    # Solve the unit-variance crossing separately at each requested redshift.
    expected_rnl = []
    expected_neff = []
    for value in z:
        growth2 = (1.0 + value)**-2

        def crossing(radius):
            return simpson(y=delta * np.exp(-(k * radius)**2), x=nodes) * growth2 - 1.0

        radius = brentq(
            f=crossing,
            a=1.0e-3,
            b=100.0,
        )
        slope_integrand = delta * (k * radius)**2 * np.exp(-(k * radius)**2)
        expected_rnl.append(radius)
        expected_neff.append(-3.0 + 2.0 * simpson(y=slope_integrand, x=nodes) * growth2)
    radius = np.cbrt(3.0 * mass / (4.0 * np.pi * actual["reference_rho"]))

    # Integrate the top-hat window at each halo mass with the same density convention.
    expected_variance = []
    for value in radius:
        argument = k * value
        small = 1.0e-3 > argument
        window = np.empty_like(argument)
        window[small] = 1.0 - argument[small]**2 / 10.0 + argument[small]**4 / 280.0
        large = argument[~small]
        window[~small] = 3.0 * (np.sin(large) - large * np.cos(large)) / large**3
        expected_variance.append(simpson(y=delta * window**2, x=nodes))
    expected_variance = np.asarray(expected_variance)[None, :] / (1.0 + z[:, None])**2
    if "low_tail" == spectrum:
        coarse_error = np.max(np.abs(coarse_rnl / expected_rnl - 1.0))
        fine_error = np.max(np.abs(actual["rnl"] / expected_rnl - 1.0))
        assert fine_error < 0.3 * coarse_error
    np.testing.assert_allclose(
        actual["rnl"],
        expected_rnl,
        rtol=1.0e-3,
    )
    np.testing.assert_allclose(
        actual["neff"],
        expected_neff,
        rtol=1.0e-3,
    )
    np.testing.assert_allclose(
        actual["halo_sigma2"],
        expected_variance,
        rtol=1.0e-3,
    )


def test_owned_snapshot_and_replacement():
    """A/B/A installation restores arrays without modifying an old snapshot."""
    z = np.array(object=[0.0, 1.0])
    mass = np.array(object=[1.0e12, 1.0e14])
    core = install_power()
    first = request_snapshot(
        core=core,
        z=z,
        mass=mass,
    )

    # A copied snapshot must retain its bytes when the core cache later installs another
    # spectrum.
    saved = first["halo_sigma2"].copy()
    generation = core.model_generation()
    repeat = request_snapshot(
        core=core,
        z=z,
        mass=mass,
    )
    assert generation == core.model_generation()
    np.testing.assert_array_equal(repeat["halo_sigma2"], saved)

    # Changing the amplitude must change the next result while leaving the previous
    # owned array intact.
    core = install_power(amplitude=60.0, reset=False)
    changed = request_snapshot(
        core=core,
        z=z,
        mass=mass,
    )
    np.testing.assert_allclose(
        changed["halo_sigma2"],
        2.0 * saved,
        rtol=1.0e-12,
    )
    np.testing.assert_array_equal(first["halo_sigma2"], saved)
    core = install_power(reset=False)
    restored = request_snapshot(
        core=core,
        z=z,
        mass=mass,
    )
    np.testing.assert_array_equal(restored["halo_sigma2"], saved)
    z[:] += 0.2
    mass[:] *= 2.0
    np.testing.assert_array_equal(first["z"], [0.0, 1.0])
    np.testing.assert_array_equal(first["mass"], [1.0e12, 1.0e14])


@pytest.mark.parametrize("spectral_slope", [
    -2.2,
    -2.0,
    -2.5,
])
def test_reset_and_thread_count(spectral_slope):
    """Explicit reset and worker changes preserve results and owned snapshots."""
    core = install_power(slope=spectral_slope)
    z = np.array(object=[0.0, 1.0])
    mass = np.array(object=[1.0e12, 1.0e14])
    first = request_snapshot(
        core=core,
        z=z,
        mass=mass,
    )
    compiled.set_omp_threads(nthreads=4)
    try:
        # Compare the four-worker table with the same input after reset.
        parallel = request_snapshot(core=core, z=z, mass=mass)
        core = install_power(slope=spectral_slope)
        reset = request_snapshot(core=core, z=z, mass=mass)
        for name in (
            "rnl", "neff", "sigma8", "halo_sigma2",
            "halo_dlnsigma_dlnm",
        ):
            np.testing.assert_array_equal(parallel[name], first[name])
            np.testing.assert_array_equal(reset[name], first[name])
    finally:
        compiled.set_omp_threads(nthreads=1)


@pytest.mark.parametrize("step", [
    0.001,
    0.0005,
    0.00025,
])
def test_power_slope_derivative_at_bias_boundary(step):
    """Changing a spectral slope must not expose the numerical FFT bias.

    One stencil endpoint lies exactly at the bias-matched exponent 0.8.
    Its analytic normalization is part of the derivative, so a special
    uncorrected floor at that single spectrum cannot hide in a mean test.
    """
    mass = np.array(object=[
        1.0e11,
        1.0e12,
        1.0e14,
    ])
    z = np.array(object=[0.0])
    center = -2.2 + step
    measured = []
    exact = []

    # Compare centered finite differences on both sides of the FFTLog bias boundary.
    for slope in (center - step, center + step):
        core = install_power(slope=slope)
        result = request_snapshot(
            core=core,
            z=z,
            mass=mass,
        )
        measured.append(result["rnl"][0])
        exponent = 3.0 + slope
        exact.append((30.0 * gamma(exponent / 2.0)
                      / (4.0 * np.pi**2))**(1.0 / exponent))
    actual = (measured[1] - measured[0]) / (2.0 * step)
    expected = (exact[1] - exact[0]) / (2.0 * step)
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=1.0e-3,
    )


@pytest.mark.parametrize(
    "setting",
    [
        "mass_nodes",
        "scale_factor_nodes",
        "gaussian_radius_nodes",
        "gaussian_scale_factor_nodes",
        "gaussian_inverse_nodes",
    ],
)
def test_sampling_replacement_and_restoration(setting):
    """Each shared-table count refills its values and restores them exactly."""
    core = install_power()

    # A curved spectrum makes changes in sampling visible; a pure power law could
    # conceal them.
    log10k = np.linspace(
        start=-5.0,
        stop=3.0,
        num=257,
    )
    wave = 10.0**log10k
    z = np.linspace(
        start=0.0,
        stop=40.0,
        num=4001,
    )
    linear = 2.0e4 * wave / (1.0 + (wave / 0.15)**2)**1.8
    power = linear[:, None] / (1.0 + z[None, :])**2
    core.set_linear_power_spectrum(
        log10k=log10k,
        z=z,
        lnP=np.log(power).ravel(),
    )
    query = np.array(object=[
        0.0,
        0.37,
        0.89,
    ])
    mass = np.array(object=[
        1.3e11,
        2.7e12,
        4.1e14,
    ])

    # Capture the original table sizes and result before replacing one sampling count.
    baseline = core.variance_sampling()
    first = request_snapshot(
        core=core,
        z=query,
        mass=mass,
    )
    core.set_variance_sampling(**baseline)
    repeat = request_snapshot(
        core=core,
        z=query,
        mass=mass,
    )

    # Use an odd refined count with roughly twice the intervals for the one selected
    # table.
    refined = dict(baseline)
    refined[setting] = 2 * (baseline[setting] - 1) + 1
    core.set_variance_sampling(**refined)
    assert core.variance_sampling() == refined
    changed = request_snapshot(
        core=core,
        z=query,
        mass=mass,
    )
    core.set_variance_sampling(**baseline)
    restored = request_snapshot(
        core=core,
        z=query,
        mass=mass,
    )

    # Restoring the original counts must reproduce every original array; the refined
    # result must change at least one.
    differences = []
    for name in (
        "rnl",
        "neff",
        "sigma8",
        "halo_sigma2",
        "halo_dlnsigma_dlnm",
    ):
        np.testing.assert_array_equal(repeat[name], first[name])
        np.testing.assert_array_equal(restored[name], first[name])
        differences.append(not np.array_equal(changed[name], first[name]))
    assert any(differences)
    core.initial_setup()
    assert core.variance_sampling() == baseline


def test_halo_only_and_fit_only():
    """Halo-only works when the nonlinear radius lies outside the fit table."""
    core = install_power(amplitude=1.0e-7)
    result = request_snapshot(
        core=core,
        z=np.array(object=[0.0]),
        mass=np.array(object=[1.0e12]),
        include_fit=False,
    )
    assert 0 == result["rnl"].size
    assert np.all(np.isfinite(result["halo_sigma2"]))
    assert np.all(0.0 < result["halo_sigma2"])
    core = install_power()
    fit = core.variance_snapshot(z=np.array(object=[0.0]), mass=None)
    assert fit["halo_sigma2"].shape == (1, 0)
    assert fit["rnl"].shape == (1,)


@pytest.mark.parametrize("adapter_name", ["production", "notebook"])
def test_covariance_consumes_exact_snapshot(adapter_name):
    """Both adapters use supplied variances and the correct mass derivative."""
    core = install_power()
    model = survey_utils.make_covariance_model(compiled=compiled)
    arguments = survey_utils.covariance_arguments()
    z = model.radial()["z"]

    # Supply the exact saved variance arrays to both covariance adapters.
    snapshot = request_snapshot(
        core=core,
        z=z,
        mass=arguments["mass"],
        include_fit=False,
    )
    values = attach_snapshot(arguments=arguments, snapshot=snapshot)
    adapter = getattr(compiled, adapter_name)
    actual = adapter.halo_tables(
        model=model,
        inputs=values,
        z=z,
        k_profile=np.array(object=[0.0, 0.1]),
    )
    np.testing.assert_array_equal(actual[0], snapshot["halo_sigma2"])

    # Recompute the halo abundance from the supplied variance and its mass derivative as
    # an independent check.
    peak = values["delta_c"]**2 / snapshot["halo_sigma2"]
    apeak = values["st_a"] * peak
    multiplicity = (values["st_norm"] * np.sqrt(2.0 * apeak / np.pi)
                    * (1.0 + apeak**-values["st_p"]) * np.exp(-0.5 * apeak))
    expected_abundance = (-values["halo_reference_rho"]
                          / values["mass"][None, :]**2
                          * snapshot["halo_dlnsigma_dlnm"] * multiplicity)
    np.testing.assert_allclose(
        actual[1],
        expected_abundance,
        rtol=2.0e-14,
    )
    np.testing.assert_array_equal(actual[4][:, :, 0], 1.0)


def test_covariance_term_selection():
    """Replacing halo variances preserves the mean and non-halo contractions."""
    core = install_power()
    model = survey_utils.make_covariance_model(compiled=compiled)
    arguments = survey_utils.covariance_arguments()

    # Change only the supplied halo variance to isolate which covariance contraction
    # responds.
    snapshot = request_snapshot(
        core=core,
        z=model.radial()["z"],
        mass=arguments["mass"],
        include_fit=False,
    )
    values = attach_snapshot(arguments=arguments, snapshot=snapshot)
    old_mean, old_terms = compiled.production.physical_covariance(
        model=model,
        inputs=arguments,
    )
    mean, terms = compiled.production.physical_covariance(
        model=model, inputs=values)
    copied_mean, copied_terms = compiled.notebook.physical_covariance(
        model=model,
        inputs=values,
    )
    np.testing.assert_array_equal(mean, old_mean)
    np.testing.assert_array_equal(copied_mean, mean)
    np.testing.assert_array_equal(copied_terms, terms)
    np.testing.assert_array_equal(terms[[
        0,
        1,
        3,
    ]], old_terms[[
        0,
        1,
        3,
    ]])
    assert np.all(np.isfinite(terms))
    assert np.any(terms[4] != old_terms[4])


def refusal_case(name):
    """Exercise process-stopping C guards without ending the pytest process."""
    core = install_power()

    # Each branch creates one invalid native request so the parent can check a process-
    # level refusal.
    if "reset_without_power" == name:
        core.variance_snapshot(z=np.array(object=[0.0]))
        core.initial_setup()
        print("VARIANCE_REQUEST_REACHED", flush=True)
        core.variance_snapshot(z=np.array(object=[0.0]))
        return
    if "no_outputs" == name:
        print("VARIANCE_REQUEST_REACHED", flush=True)
        core.variance_snapshot(z=np.array(object=[0.0]), include_fit=False)
        return
    if "negative_density" == name:
        print("VARIANCE_REQUEST_REACHED", flush=True)
        core.variance_snapshot(z=np.array(object=[0.0]), reference_rho=-1.0)
        return
    if "descending_z" == name:
        print("VARIANCE_REQUEST_REACHED", flush=True)
        core.variance_snapshot(z=np.array(object=[1.0, 0.0]))
        return
    model = survey_utils.make_covariance_model(compiled=compiled)
    arguments = survey_utils.covariance_arguments()
    z = model.radial()["z"]
    snapshot = request_snapshot(
        core=core,
        z=z,
        mass=arguments["mass"],
        include_fit=False,
    )
    values = attach_snapshot(arguments=arguments, snapshot=snapshot)
    if "mass_changed" == name:
        values["mass"] = 1.01 * values["mass"]
    elif "redshift_changed" == name:
        values["halo_z"] = values["halo_z"] + 0.01
    elif "density_changed" == name:
        values["halo_reference_rho"] *= 1.01
    elif "negative_variance" == name:
        values["halo_sigma2"][0, 0] = -1.0
    elif "positive_slope" == name:
        values["halo_dlnsigma_dlnm"][0, 0] = 1.0
    elif "partial" == name:
        del values["halo_mass"]
    elif "shape" == name:
        values["halo_sigma2"] = values["halo_sigma2"][:, :1].copy()
    else:
        raise ValueError(f"Unknown refusal case {name}")
    print("VARIANCE_REQUEST_REACHED", flush=True)
    compiled.production.halo_tables(
        model=model,
        inputs=values,
        z=z,
        k_profile=np.array(object=[0.0, 0.1]),
    )


@pytest.mark.parametrize(
    "name",
    [
        "reset_without_power",
        "no_outputs",
        "negative_density",
        "descending_z",
        "mass_changed",
        "redshift_changed",
        "density_changed",
        "negative_variance",
        "positive_slope",
        "partial",
        "shape",
    ],
)
def test_refusal(name):
    """Invalid or stale snapshot inputs stop before a covariance is returned."""
    result = run_worker(
        args=[
            sys.executable,
            str(Path(__file__).resolve()),
            "--refusal",
            name,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert 1 == result.returncode, result.stdout + result.stderr
    # An import or setup failure is not evidence that the intended guard
    # rejected its input. The marker is emitted immediately before it.
    assert "VARIANCE_REQUEST_REACHED" in result.stdout
    assert "Traceback" not in result.stderr
    diagnostics = {
        "reset_without_power": "installed linear power table",
        "no_outputs": "variance snapshot requests no output",
        "negative_density": "finite nonnegative reference_rho",
        "descending_z": "redshifts must increase",
        "mass_changed": "variance masses differ",
        "redshift_changed": "variance redshifts differ",
        "density_changed": "current halo reference density",
        "negative_variance": "snapshot variance must be positive",
        "positive_slope": "logarithmic mass slope negative",
        "partial": "supply halo_z, halo_mass",
        "shape": "matrix shape disagrees with physical labels",
    }
    output = result.stdout + result.stderr
    assert diagnostics[name] in output, output


if "__main__" == __name__:
    if 3 != len(sys.argv) or "--refusal" != sys.argv[1]:
        raise SystemExit("Use pytest, or --refusal followed by one case name.")
    refusal_case(name=sys.argv[2])
