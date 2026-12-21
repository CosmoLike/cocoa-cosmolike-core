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

# Rounded DES Y3 MagLim and source densities per square arcminute. Each
# normalized n_i(z) fixes a shape. These numbers set the amount of noise.
Y3_LENS_DENSITY = np.array([0.150, 0.107, 0.109, 0.146, 0.106, 0.100])
Y3_SOURCE_DENSITY = np.array([1.476, 1.479, 1.484, 1.461])
Y3_SIGMA_E = np.array([0.244, 0.262, 0.259, 0.310])  # per component


def install_cosmology(threads, power_refinement=8):
    """Compute distances, growth and linear and nonlinear power once."""
    cl.set_omp_threads(threads)
    tables = cl.get_camb_cosmology(**COSMOLOGY, kmax=20., k_per_logint=20)
    # Subdivide the intervals of the CAMB k grid before interpolating P(k,z).
    tables = cl.covariance.refine_power_tables(tables, refinement=power_refinement)
    cl.set_omp_threads(threads)
    cl.raw.set_cosmology(
        omegam=COSMOLOGY["omegam"], omegab=COSMOLOGY["omegab"],
        H0=COSMOLOGY["H0"], **tables,
    )
    return tables


def setup_optical(threads, name, area_deg2, sigma_e, lens_nz, source_nz, bias,
                  *, ia_amplitude=0.5, power_refinement=8):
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
    tables = install_cosmology(threads, power_refinement)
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
        case = Path(sys.argv[0]).stem
        if args.plots.is_file() or any(args.plots.glob(f"{case}_*.{args.plot_format}")):
            parser.error("choose a directory without existing plots for this survey")

    if args.from_npz:
        with np.load(args.from_npz, allow_pickle=False) as saved:
            result = dict(saved)
        # Match the vector layout before reporting or drawing any rows.
        if list(dict.fromkeys(result.get("probe", []))) != SURVEYS[case][1].split():
            parser.error(f"the archive's probe layout does not match {case}")
        print(f"Redrawing {args.from_npz}", flush=True)
    else:
        print(description.splitlines()[0], flush=True)
        result = compute(args.threads)
    signal = result["signal"]
    covariance = result["covariance"]
    mask = result["mask"]
    probe = result["probe"]
    if signal.ndim != 1 or mask.shape != signal.shape or probe.shape != signal.shape:
        raise ValueError("Each measurement needs one prediction, a flag and a probe name")
    if mask.dtype != np.bool_ or not mask.any():
        raise ValueError("The boolean mask must keep at least one measurement")
    if covariance.shape != (signal.size, signal.size):
        raise ValueError("The covariance must cover the full vector")
    if not np.isfinite(signal).all() or not np.isfinite(covariance).all():
        raise ValueError("Nonfinite prediction or covariance")
    np.testing.assert_allclose(covariance, covariance.T, rtol=1.e-10, atol=0.)

    # Some measurements can be redundant before cuts. Test precisely the
    # submatrix a likelihood would use, without adding a diagonal offset.
    kept, cov_kept = apply_mask(signal, covariance, mask)
    np.linalg.cholesky(cov_kept)
    print(f"Kept {kept.size} of {signal.size} measurements")
    for name in dict.fromkeys(probe):
        rows = probe == name
        print(f"  {name:12s}  {np.count_nonzero(rows & mask):5d} of {rows.sum():5d}")
    print(f"First retained signal {kept[0]:.6g} +/- {np.sqrt(cov_kept[0, 0]):.6g}")
    print(f"Positive definite covariance {kept.size} x {kept.size}")

    # Save the uncut arrays. This lets a student try another selection
    # without recomputing CAMB or projecting the covariance a second time.
    if args.output:
        result["cosmology_parameter"] = np.array(list(COSMOLOGY))
        result["cosmology_value"] = np.array(list(COSMOLOGY.values()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as stream:
            np.savez(stream, **result)
        print(f"Saved {args.output}")

    if args.plots:
        save_figures(result, case, args.plots, args.plot_format)
