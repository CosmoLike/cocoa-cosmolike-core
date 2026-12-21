"""Shared physics setup and the last step of each synthetic survey.

Read the survey script first. Come here to see how the analytic samples
enter CosmoLike and how to apply one scale cut to both axes of a matrix.
"""

import argparse
from pathlib import Path
import sys

import numpy as np

import cosmolike_core as cl


# Flat Lambda CDM. As_1e9 means 10^9 times the primordial scalar amplitude.
# The halo covariance in these examples assumes massless neutrinos.
COSMOLOGY = dict(omegam=0.30, omegab=0.048, H0=68.0, ns=0.965, As_1e9=2.1,
                 mnu=0.0, w=-1.0, wa=0.0)

# The likelihood uses one massive species. The halo covariance code
# assumes massless neutrinos, so it receives its own fiducial tables.
MCMC_COSMOLOGY = dict(COSMOLOGY, mnu=0.06, tau=0.0697186)

# Rounded DES Y3 MagLim and source densities per square arcminute. Each
# normalized n_i(z) fixes a shape. These numbers set the amount of noise.
Y3_LENS_DENSITY = np.array([0.150, 0.107, 0.109, 0.146, 0.106, 0.100])
Y3_SOURCE_DENSITY = np.array([1.476, 1.479, 1.484, 1.461])
Y3_SIGMA_E = np.array([0.244, 0.262, 0.259, 0.310])  # per component


def install_cosmology(threads, power_refinement=8, *, cosmology=COSMOLOGY):
    """Prepare the tables for the covariance calculation."""
    return _install_tables(threads, cosmology, power_refinement, kmax=20., k_per_logint=20)


def install_mcmc_cosmology(threads, *, cosmology, accuracy_boost=1.,
                           pk_z_refinement=1, pk_k_refinement=1, kmax=10.):
    """Use the two-point MCMC CAMB controls and the project's native grid."""
    # Explicit mode separates the CAMB hierarchy from the CosmoLike
    # table grid. Roman Fourier doubles the latter and needs kmax=20.
    return _install_tables(
        threads, {"tau": 0.0697186, **cosmology}, pk_k_refinement, explicit_accuracy=True,
        CAMBAccuracyBoost=1.05, lAccuracyBoost=1., lens_potential_accuracy=1.,
        CLAccuracyBoost=accuracy_boost, pk_z_refinement=pk_z_refinement,
        kmax=kmax, k_per_logint=10, halofit_version="mead2020",
    )


def _install_tables(threads, cosmology, refinement, **controls):
    cl.set_omp_threads(threads)
    tables = cl.get_camb_cosmology(**cosmology, **controls)
    tables = cl.covariance.refine_power_tables(tables, refinement=refinement)
    cl.set_omp_threads(threads)
    cl.raw.set_cosmology(
        omegam=cosmology["omegam"], omegab=cosmology["omegab"],
        H0=cosmology["H0"], **tables,
    )
    return tables


def setup_optical(threads, name, area_deg2, sigma_e, lens_nz, source_nz, bias,
                  *, ia_amplitude=0.5, power_refinement=8, cosmology=COSMOLOGY):
    """Install two galaxy catalogs, linear galaxy bias and the NLA model."""
    # Reset first. The native library has one active survey per process.
    cl.initialize(n_threads=threads)
    raw = cl.raw
    # The survey header accepts a single rms. The covariance calculations
    # use the per-bin dispersions and densities in the individual scripts.
    rms = float(np.sqrt(np.mean(np.square(sigma_e))))
    raw.init_survey_parameters(surveyname=name, area=area_deg2, sigma_e=rms)
    raw.init_probes(possible_probes="3x2pt")
    raw.init_cosmo_runmode(is_linear=False)

    # The first column is the redshift at the center of each histogram bin.
    # Linear interpolation keeps the nonnegative samples nonnegative.
    nlens = lens_nz.shape[1] - 1
    nsource = source_nz.shape[1] - 1
    raw.init_photoz_conventions(interpolation_type=1, zmid_convention=1)
    raw.init_lens_sample_size(nlens)
    raw.set_lens_sample(lens_nz)
    raw.init_source_sample_size(nsource)
    raw.set_source_sample(source_nz)
    raw.init_ntomo_powerspectra()

    # A1 has a constant amplitude and zero redshift slope. The quadratic
    # tidal terms vanish. Set A1 to zero to switch off intrinsic alignments.
    raw.init_IA(ia_model=0, ia_redshift_evolution=3, ia_code=0)
    raw.init_bias(bias_model=np.zeros(5, dtype=np.int32))
    raw.init_adopt_limber_gg(1)
    raw.init_adopt_limber_gs(1)
    tables = install_cosmology(threads, power_refinement, cosmology=cosmology)
    zero = np.zeros(nlens)
    raw.set_nuisance_bias(B1=np.asarray(bias, dtype=float), B2=zero, B_MAG=zero,
                          B3nl=zero, BK=zero)
    raw.set_nuisance_ia(A1=np.array([ia_amplitude, 0.]), A2=np.zeros(2),
                        B_TA=np.zeros(1))

    # Photo-z scatter is already in the analytic samples. Do not shift them.
    raw.set_nuisance_clustering_photoz(bias=zero)
    raw.set_nuisance_shear_photoz(bias=np.zeros(nsource))
    raw.set_nuisance_shear_calib(M=np.zeros(nsource))
    return tables


def apply_mask(signal, covariance, mask):
    """Keep the same measurements in the prediction and both matrix axes."""
    # np.ix_ selects every pair of retained rows. Indexing C[mask, mask]
    # instead would pick only the diagonal and discard the correlations.
    return signal[mask], covariance[np.ix_(mask, mask)]


def run_example(compute, description):
    """Calculate a forecast or redraw a saved one with the notebook plotters."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--threads", type=int, default=4, help="OpenMP workers")
    archive = parser.add_mutually_exclusive_group()
    archive.add_argument("--output", type=Path, help="new .npz file for the full calculation")
    archive.add_argument("--from-npz", type=Path, help="redraw a saved forecast without CAMB")
    parser.add_argument("--plots", type=Path, help="directory for the survey figures")
    parser.add_argument("--plot-format", choices=["png", "pdf"], default="png")
    args = parser.parse_args()
    case = Path(sys.argv[0]).stem
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output and (args.output.suffix != ".npz" or args.output.exists()):
        parser.error("choose a new .npz file for --output")
    if args.from_npz and not args.plots:
        parser.error("--from-npz requires --plots DIRECTORY")
    if args.from_npz and (args.from_npz.suffix != ".npz" or not args.from_npz.is_file()):
        parser.error("--from-npz needs a saved .npz file")

    # Keep the default numerical run independent of Matplotlib. Check
    # plotting support before starting the expensive native calculation.
    if args.plots:
        try:
            import matplotlib
            matplotlib.use("Agg")
            from _plots import SURVEYS, save_figures
        except ModuleNotFoundError as error:
            if error.name != "matplotlib":
                raise
            parser.error("plotting needs the 'cosmolike-core[plot]' extra")
        if args.plots.is_file() or any(args.plots.glob(f"{case}_*.{args.plot_format}")):
            parser.error("choose a directory without existing plots for this survey")

    if args.from_npz:
        with np.load(args.from_npz, allow_pickle=False) as saved:
            result = dict(saved)
        # LSST Y1 and Roman Real share probe names but use different bins.
        if str(result.get("survey_script", case)) != case:
            parser.error("the archive was generated by a different survey script")
        if case in ("lsst_y1_3x2pt", "roman_real_3x2pt"):
            expected = 5 if case == "lsst_y1_3x2pt" else 8
            if "source_nz" not in result or result["source_nz"].shape[1] != expected + 1:
                parser.error(f"the archive's source bins do not match {case}")
        if list(dict.fromkeys(result.get("probe", []))) != SURVEYS[case][1].split():
            parser.error(f"the archive's probe layout does not match {case}")
        print(f"Redrawing {args.from_npz}", flush=True)
    else:
        print(description.splitlines()[0], flush=True)
        result = compute(args.threads)
    signal = result["signal"]
    mask = result["mask"]
    probe = result["probe"]
    if signal.ndim != 1 or mask.shape != signal.shape or probe.shape != signal.shape:
        raise ValueError("Each measurement needs one prediction, a flag and a probe name")
    if mask.dtype != np.bool_ or not mask.any():
        raise ValueError("The boolean mask must keep at least one measurement")
    if not np.isfinite(signal).all():
        raise ValueError("Nonfinite prediction")
    print(f"Kept {mask.sum()} of {signal.size} measurements")
    for name in dict.fromkeys(probe):
        rows = probe == name
        print(f"  {name:12s}  {np.count_nonzero(rows & mask):5d} of {rows.sum():5d}")

    # The DES triangle selection defines a different statistic from the
    # full-aperture Gaussian forecast. Its example supplies the mean alone.
    if case == "des_3pcf":
        if str(result.get("aperture_estimator")) != "finite_sas":
            parser.error("DES 3PCF requires a finite-SAS archive. Run the example again.")
        print(f"First retained signal {signal[mask][0]:.6g}")
    else:
        covariance = result["covariance"]
        if covariance.shape != (signal.size, signal.size) or not np.isfinite(covariance).all():
            raise ValueError("Expected a finite covariance for the full vector")
        np.testing.assert_allclose(covariance, covariance.T, rtol=1.e-10, atol=0.)
        # Some measurements can be redundant before cuts. Check precisely
        # the submatrix a likelihood would use, without a diagonal offset.
        kept, cov_kept = apply_mask(signal, covariance, mask)
        np.linalg.cholesky(cov_kept)
        print(f"First retained signal {kept[0]:.6g} +/- {np.sqrt(cov_kept[0, 0]):.6g}")
        print(f"Positive definite covariance {kept.size} x {kept.size}")

    # Save the uncut arrays. This lets a student try another selection
    # without recomputing CAMB or projecting the covariance a second time.
    if args.output:
        result["survey_script"] = case
        if "cosmology_parameter" not in result:
            result["cosmology_parameter"] = np.array(list(COSMOLOGY))
            result["cosmology_value"] = np.array(list(COSMOLOGY.values()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez(stream, **result)
        print(f"Saved {args.output}")

    if args.plots:
        save_figures(result, case, args.plots, args.plot_format)
