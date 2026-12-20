"""Notebook preparation for galaxy and shear covariance forecasts.

How to read this module
-----------------------

The module installs a galaxy and shear forecast in a project interface
and computes its covariance. Start at initialize_forecast, then read
compute_forecast and save_forecast. The helpers after them resolve,
check and install the choices of the Gaussian spectra.

  initialize_forecast       check the inputs, build the CAMB tables and
                            install cosmology, n(z) and nuisance state
  compute_forecast          check the rows and geometry, then compute G,
                            SSC and cNG with survey.py in real or Fourier
                            space
  save_forecast             write the components and resolved settings
                            to a NumPy archive
  gaussian_model            resolve the Gaussian-only choices: non-Limber,
                            lens RSD, IA model and amplitudes
  set_gaussian_model        install the resolved IA model
  _check_forecast_gaussian  check a complete Gaussian model before the
                            native state changes
  _ia_arrays                IA amplitudes as contiguous float arrays
  _theta_edges              check the angular bin edges
  _band_centers             geometric centers of the Fourier bands
  _json_array               JSON encoder for numpy settings

A project supplies its redshift files, cosmology, catalog densities and
measurement bins. This module installs that forecast through the ordinary
project setters and binds those inputs to the shared Gaussian (G),
super-sample (SSC) and connected non-Gaussian (cNG) calculation. It
imports no project interface and reads no supplied likelihood covariance.

The forecast model:
  - massless neutrinos and linear bias b1, with zero magnification,
    photo-z shifts and shear calibration;
  - optional per-bin quadratic and tidal biases (bias2, bias_s2) add the
    one-loop galaxy-bias terms to the Gaussian spectra;
  - Gaussian IA and non-Limber choices are explicit; SSC and cNG always
    use the linear-bias, zero-IA Limber model.

CMB and cluster fields need separate models; increasing the galaxy-bin
count is insufficient.
"""

import json
from pathlib import Path

import numpy as np

from ..camb_cosmology import get_camb_cosmology
from .kernels import correlation_pair_area, footprint_area, noise_powers, refine_power_tables
from .survey import (
    _check_observable_field_types,
    observable_rows, realspace_covariance, fourier_covariance,
    has_oneloop_bias, _survey_gaussian, _fourier_bands,
)


def gaussian_model(
    gaussian,  # optional mapping of the Gaussian-spectra choices
    nsource,  # number of source bins
):
    """Resolve Gaussian-only spectra choices before changing core state.

    Arguments:
        gaussian = optional mapping with nonlimber (bool, default True), rsd
                   (bool, default False: add the lens redshift-space distortions
                   to the Gaussian spectra - the Limber window, and the
                   distortion transfer of the non-Limber recompute when nonlimber
                   is true. Peculiar velocities shift each galaxy's apparent
                   redshift, so galaxies move across the edges of the radial
                   selection; a narrow radial window retains more of this effect
                   than a broad one. rsd=False records an adopted modeling
                   choice: its adequacy is a property of the analyzed forecast,
                   not of bin width alone), ia (none/NLA/TATT, default none), A1,
                   A2 and B_TA (default 0). Amplitudes are constants per source
                   bin: a scalar applies to all bins; an array needs one value
                   per bin. The core supplies the standard growth dependence. No
                   redshift power law is inferred from a two-element list.
                   nonlimber_lowrank_rank=1..16 selects nonlinear SVD for
                   galaxy-galaxy pairs through nonlimber_lmax; zero or an
                   absent key keeps FKEM. This requires nonlimber=true,
                   rsd=false, zero one-loop bias and zero magnification.
                   SSC/cNG retain zero IA and Limber.
        nsource  = number of source bins.

    Returns:
        A new mapping with nonlimber, rsd, ia and explicit per-bin
        amplitude lists A1, A2 and B_TA. It includes
        nonlimber_lowrank_rank only when supplied. The supplied mapping
        is not modified.

    Raises:
        ValueError for an unknown key, a non-boolean nonlimber or rsd,
        another IA model, nonfinite amplitudes or a wrong amplitude
        count, nonzero amplitudes with ia=none, nonzero A2/B_TA with
        NLA, or a nonlimber_lowrank_rank outside 0..16 or combined with
        nonlimber=false or rsd=true.

    The defaults above describe this resolver only: gaussian=None, or a
    key absent from a supplied mapping, selects the default shown.

    An absent gaussian entry in the forecast settings means something
    else: set_gaussian_model and the survey assembly then use Limber,
    zero-IA spectra without redshift-space distortions.

    The survey assembly reads the settings' gaussian entry directly,
    without this resolver, and a supplied entry must state nonlimber, rsd
    and ia explicitly. In a forecast, supply a complete gaussian mapping
    or omit the entry. At assembly, a supplied mapping missing any of rsd,
    nonlimber or ia raises a ValueError naming the missing entries.
    """
    # --- 1. THE SUPPLIED MAPPING: ONLY THE KNOWN KEYS ---

    # dict(gaussian) copies the caller's mapping, so nothing below writes
    # into it; gaussian=None selects every default. set(choices)-allowed is
    # the set of supplied keys outside the allowed ones, so a misspelled
    # key such as nonLimber or a1 raises instead of being ignored.
    choices = {} if gaussian is None else dict(gaussian)
    allowed = {
        "nonlimber",
        "nonlimber_lowrank_rank",
        "rsd",
        "ia",
        "A1",
        "A2",
        "B_TA",
    }
    unknown = set(choices)-allowed
    if unknown:
        raise ValueError(f"unknown Gaussian model choices: {sorted(unknown)}")

    # --- 2. THE THREE SWITCHES: NON-LIMBER, LENS RSD AND THE IA MODEL ---

    # choices.get(key, default) returns the default when the key is absent:
    # non-Limber spectra on, no RSD, no IA. isinstance(nonlimber, bool) accepts
    # only True and False, so an integer such as nonlimber: 1 in a YAML file
    # raises.
    nonlimber = choices.get("nonlimber", True)
    rsd = choices.get("rsd", False)
    model = choices.get("ia", "none")
    if not isinstance(nonlimber, (bool, np.bool_)):
        raise ValueError("gaussian.nonlimber must be true or false")
    if not isinstance(rsd, (bool, np.bool_)):
        raise ValueError("gaussian.rsd must be true or false")
    if model not in (
        "none",
        "NLA",
        "TATT",
    ):
        raise ValueError("gaussian.ia must be none, NLA or TATT")

    if "nonlimber_lowrank_rank" in choices:
        rank = choices["nonlimber_lowrank_rank"]
        if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or not 0 <= rank <= 16:
            raise ValueError("gaussian.nonlimber_lowrank_rank must be an integer from 0 to 16")
        if 0 < rank and not nonlimber:
            raise ValueError("gaussian.nonlimber_lowrank_rank requires gaussian.nonlimber=true")
        if 0 < rank and rsd:
            raise ValueError("gaussian.nonlimber_lowrank_rank requires gaussian.rsd=false")

    # --- 3. IA AMPLITUDES: ONE FINITE CONSTANT PER SOURCE BIN ---

    # The loop adds A1, A2 and B_TA as plain lists of nsource floats, zeros
    # included, so set_gaussian_model always passes three explicit lists.
    result = {
        "nonlimber": bool(nonlimber),
        "rsd": bool(rsd),
        "ia": model,
    }
    if "nonlimber_lowrank_rank" in choices:
        result["nonlimber_lowrank_rank"] = int(rank)
    for name in (
        "A1",
        "A2",
        "B_TA",
    ):
        # A scalar arrives as a 0-d array (ndim 0), and np.full copies it into
        # every source bin. An array must already hold one value per bin; a
        # two-element list is never read as a redshift power law.
        values = np.asarray(choices.get(name, 0.0), dtype=float)
        if 0 == values.ndim:
            values = np.full(nsource, float(values))
        if values.shape != (nsource,) or not np.all(np.isfinite(values)):
            raise ValueError(f"gaussian.{name} needs a finite scalar or {nsource} values")

        # Each model reads only some amplitudes. ia=none is installed as NLA
        # with zero amplitudes (set_gaussian_model), so a nonzero value would
        # switch IA on. NLA has no A2 or B_TA term, so a nonzero value there
        # would be dropped without notice.
        if "none" == model and np.any(0 != values):
            raise ValueError("nonzero IA amplitudes require gaussian.ia=NLA or TATT")
        if "NLA" == model and "A1" != name and np.any(0 != values):
            raise ValueError("NLA permits A1 only; A2 and B_TA require TATT")
        result[name] = values.tolist()
    return result


def set_gaussian_model(
    interface,  # compiled project interface
    settings,  # mapping with source_density_arcmin2
):
    """Install explicitly resolved per-bin IA for the Gaussian calculation.

    Arguments:
        interface = compiled project interface.
        settings  = mapping with source_density_arcmin2 (one entry per source
                    bin) and an optional gaussian mapping (see gaussian_model).

    Side effects:
        Replaces the interface's IA model and amplitudes: TATT when
        requested, otherwise NLA, with constant per-bin amplitudes
        (ia_redshift_evolution=2); ia=none installs zero amplitudes.
    """
    nsource = len(settings["source_density_arcmin2"])
    # Settings without a gaussian entry select zero IA and Limber spectra
    # without RSD; the survey assembler applies the same absent-entry
    # convention. This differs from gaussian_model(None), whose defaults
    # describe a supplied but partial mapping (nonlimber on).
    requested = _survey_gaussian(settings)
    model = gaussian_model(gaussian=requested, nsource=nsource)
    interface.init_IA(
        ia_model=1 if "TATT" == model["ia"] else 0,
        ia_redshift_evolution=2,
        ia_code=0,
    )
    interface.set_nuisance_ia(**_ia_arrays(model))


def _ia_arrays(model):
    """Use native float arrays even for lists longer than CARMA's small buffer."""
    return {
        "A1": np.ascontiguousarray(model["A1"], dtype=float),
        "A2": np.ascontiguousarray(model["A2"], dtype=float),
        "B_TA": np.ascontiguousarray(model["B_TA"], dtype=float),
    }


def _check_forecast_gaussian(
    settings,  # survey controls, including the resolved quadrature rules
    nsource,  # number of tomographic source samples
):
    """Check a complete Gaussian model before setting native state.

    Arguments: settings = survey dictionary, nsource = number of source bins.

    Returns: None for a consistent model.

    Raises: ValueError for a partial model or unresolved integration rule.
    """
    gaussian_model(gaussian=_survey_gaussian(settings), nsource=nsource)


def initialize_forecast(
    interface,  # caller's compiled project interface
    settings,  # resolved project mapping. cosmology supplies CAMB inputs
    project,  # project directory, a Path or string
    camb_arrays=None,  # optional already resolved CAMB tuple for this cosmology
):
    """Install the specified galaxy/shear forecast and return its CAMB tables.

    Arguments:
        interface = caller's compiled project interface, with covariance
                    generation enabled at build time.
        settings  = resolved project mapping. cosmology supplies CAMB inputs;
                    lens_file/source_file are paths relative to project;
                    lens_density_arcmin2/source_density_arcmin2 give one density
                    per bin, in objects per arcmin^2; sigma_e_component gives one
                    per-component shape dispersion per source bin; bias contains
                    one linear bias per lens bin; the optional bias2 and bias_s2
                    contain one quadratic and one tidal bias per lens bin
                    (default zero, linear bias), in the normalization delta_g =
                    b1 delta + (b2/2) delta^2 + (bs2/2) s^2 of the core;
                    photoz_interpolation and photoz_zmid select the project's
                    redshift-file convention. power_refinement,
                    core_accuracyboost and integration_accuracy set the power
                    tables and core accuracy; gaussian is the optional Gaussian
                    IA model (see gaussian_model). lens_photoz_stretch, when
                    present, supplies the per-bin width factors required by the
                    DES x Planck, DES Y6 and DES cluster setters.
        project   = project directory, a Path or string.
        camb_arrays = optional get_camb_cosmology tuple already evaluated
                      for settings["cosmology"]; None runs CAMB here.

    Returns:
        Installed power and background arrays in the set_cosmology format.
        Power tables include the resolved power_refinement. Reinitialize
        after changing that refinement, including a global accuracy boost.

    Side effects:
        Replaces the interface's cosmology and galaxy/source nuisance state.
        No likelihood data, mask or covariance is read or overwritten.

    Raises:
        These checks all run before the interface state changes:
          - RuntimeError when the build lacks covariance support, or when
            one-loop bias is requested from an interface without
            set_nuisance_bias_tidal;
          - FileNotFoundError for a missing redshift file;
          - ValueError for missing bins, a bias count that differs from
            the lens count, nonfinite bias2/bias_s2 entries, a nonzero
            bias_s2 with bias2 zero in every bin, nonzero mnu, invalid
            densities or dispersions, an invalid lens_photoz_stretch or an
            invalid Gaussian model, or a CAMB tuple with a count other than ten.
    """
    # --- 1. PREFLIGHT CHECKS: THE INTERFACE IS NOT TOUCHED UNTIL THESE PASS ---

    # getattr with a default reads False when the build does not define the
    # flag at all. Without covariance support the C entry points used by
    # compute_forecast are missing, so fail here and name the remedy.
    if not getattr(
        interface,
        "has_covariance",
        False,
    ):
        raise RuntimeError(
            "Covariance generation is not enabled in this interface. "
            "Follow the project's README covariance build steps, then "
            "restart the notebook kernel.",
        )

    # Redshift file names are relative to the project directory; the Path
    # "/" operator joins the two pieces into one path.
    project = Path(project)
    lens_file = project/settings["lens_file"]
    source_file = project/settings["source_file"]
    if not lens_file.is_file() or not source_file.is_file():
        raise FileNotFoundError(
            f"forecast needs redshift files {lens_file} and {source_file}",
        )

    # One density per tomographic bin fixes the bin counts, and the linear
    # bias list must match the lens count. The halo-model terms assume
    # massless neutrinos.
    nlens = len(settings["lens_density_arcmin2"])
    nsource = len(settings["source_density_arcmin2"])
    if 1 > nlens or 1 > nsource or len(settings["bias"]) != nlens:
        raise ValueError("forecast needs lens/source bins and one bias per lens")

    # Optional one-loop galaxy bias: one quadratic (bias2) and one tidal
    # (bias_s2) bias per lens bin; an absent key means zero in every bin.
    # The data vector switches its one-loop terms on through b2, and the
    # core setter stops the process for a tidal bias with b2 = 0 in every
    # bin; that input is rejected here first, with an exception.
    higher = {}
    for name in ("bias2", "bias_s2"):
        values = np.asarray(settings.get(name, np.zeros(nlens)), dtype=float)
        if values.shape != (nlens,) or not np.all(np.isfinite(values)):
            raise ValueError(
                f"{name} needs one finite value per lens bin "
                f"({nlens}); got shape {values.shape}: supply "
                f"{nlens} finite numbers or omit the key",
            )
        higher[name] = values
    oneloop = has_oneloop_bias(settings)
    if oneloop and np.all(0.0 == higher["bias2"]):
        raise ValueError(
            "bias_s2 is nonzero while bias2 is zero in every "
            "lens bin; the core one-loop terms need a nonzero "
            "b2: set bias2, or set bias_s2 to zero",
        )
    if oneloop and not hasattr(interface, "set_nuisance_bias_tidal"):
        raise RuntimeError(
            "one-loop covariance bias needs the interface's "
            "set_nuisance_bias_tidal binding; add it to the "
            "project interface.cpp and recompile",
        )
    cosmology = settings["cosmology"]
    if 0.0 != cosmology["mnu"]:
        raise ValueError("the full halo forecast currently requires mnu=0")

    # Validate the catalog densities and dispersions before changing C
    # state; compute_forecast recomputes these powers, so the result is
    # discarded here. n(z) fixes each bin's radial shape, not its number
    # of observed objects.
    noise_powers(
        lens_density=settings["lens_density_arcmin2"],
        source_density=settings["source_density_arcmin2"],
        sigma_component=settings["sigma_e_component"],
    )
    _check_forecast_gaussian(settings=settings, nsource=nsource)
    if "lens_photoz_stretch" in settings:
        stretch = np.asarray(settings["lens_photoz_stretch"], dtype=float)
        if stretch.shape != (nlens,) or not np.all(np.isfinite(stretch)):
            raise ValueError(
                f"lens_photoz_stretch has shape {stretch.shape}; expected "
                f"{nlens} finite values, one per lens bin: correct the setting",
            )

    # --- 2. CAMB TABLES, REFINED IN log k FOR THE CORE READERS ---

    # The ordered tuple is the documented CAMB/set_cosmology interchange.
    # Keep the tables so a notebook can archive the inputs of its forecast.
    arrays = camb_arrays
    if arrays is None:
        arrays = get_camb_cosmology(**cosmology)
    names = (
        "log10k_2D",
        "z_2D",
        "lnP_linear",
        "lnP_nonlinear",
        "G",
        "z_G",
        "z_1D",
        "chi",
        "omegan2",
        "lnP_linear_cb",
    )
    # zip pairs each name with the corresponding CAMB array. strict=True
    # requires the full tuple before any native setup. dict stores those
    # pairs so the spline can refine the k intervals while leaving the z
    # nodes in place.
    tables = refine_power_tables(
        tables=dict(zip(names, arrays, strict=True)),
        refinement=settings["power_refinement"],
    )

    # --- 3. INSTALL THE FORECAST IN THE INTERFACE ---

    # initial_setup resets every core struct, so it precedes all other init_
    # and set_ calls. IA starts as NLA with zero amplitudes and is replaced
    # by set_gaussian_model below. Bias model code 0 in each of the five
    # slots (b1, b2, bs2, b3, bmag) keeps one constant amplitude per lens bin.
    interface.initial_setup()
    interface.init_accuracy_boost(
        accuracy_boost=settings["core_accuracyboost"],
        integration_accuracy=settings["integration_accuracy"],
    )
    interface.init_probes(possible_probes="3x2pt")
    interface.init_IA(
        ia_model=0,
        ia_redshift_evolution=2,
        ia_code=0,
    )
    interface.init_bias(bias_model=[
        0,
        0,
        0,
        0,
        0,
    ])

    # The project's n(z) file convention: the interpolant of the histogram,
    # and whether the file's z column holds left bin edges or sample points.
    # is_linear=False selects the nonlinear matter power.
    interface.init_photoz_conventions(
        interpolation_type=settings["photoz_interpolation"],
        zmid_convention=settings["photoz_zmid"],
    )
    interface.init_cosmo_runmode(is_linear=False)
    interface.init_redshift_distributions_from_files(
        lens_multihisto_file=str(lens_file),
        lens_ntomo=nlens,
        source_multihisto_file=str(source_file),
        source_ntomo=nsource,
    )

    # **tables passes every refined table as a keyword argument named by
    # its key (log10k_2D=..., z_2D=..., and so on).
    interface.set_cosmology(
        omegam=cosmology["omegam"],
        omegab=cosmology["omegab"],
        H0=cosmology["H0"],
        **tables,
    )

    # Nuisance state of the forecast: linear bias B1 per lens bin, and zero
    # for every other bias term, photo-z shift and shear calibration.
    #
    # Every per-bin vector crosses the pybind/carma boundary as a numpy
    # array, never a Python list: a list longer than about 16 entries
    # arrives zero-filled on the C++ side. A 5-bin list passes intact, so
    # only thin-bin surveys (76 spectroscopic bins, for example) expose it.
    lens_zero = np.zeros(nlens)
    source_zero = np.zeros(nsource)
    if oneloop:
        # One-loop bias: the tidal setter stores b2 and bs2 as given,
        # where set_nuisance_bias would derive bs2 from b1; b3 and bK stay
        # zero, the terms the covariance does not model.
        interface.set_nuisance_bias_tidal(
            B1=np.ascontiguousarray(settings["bias"], dtype=float),
            B2=np.ascontiguousarray(higher["bias2"]),
            BS2=np.ascontiguousarray(higher["bias_s2"]),
            B_MAG=lens_zero,
            B3nl=lens_zero,
            BK=lens_zero,
        )
    else:
        interface.set_nuisance_bias(
            B1=np.ascontiguousarray(settings["bias"], dtype=float),
            B2=lens_zero,
            B_MAG=lens_zero,
            B3nl=lens_zero,
            BK=lens_zero,
        )
    set_gaussian_model(interface=interface, settings=settings)
    interface.set_nuisance_shear_photoz(bias=source_zero)

    # The DES x Planck, DES Y6 and DES cluster setters need stretch;
    # other projects accept only the photo-z shift.
    if "lens_photoz_stretch" in settings:
        interface.set_nuisance_clustering_photoz(
            bias=lens_zero,
            stretch=np.ascontiguousarray(stretch),
        )
    else:
        interface.set_nuisance_clustering_photoz(bias=lens_zero)
    interface.set_nuisance_shear_calib(M=source_zero)
    return tables


def _theta_edges(values):
    """Return increasing angular bin edges in arcminutes before any native call."""
    edges = np.asarray(values, dtype=float)
    if (1 != edges.ndim or 2 > len(edges)
            or not np.all(np.isfinite(edges))
            or np.any(0.0 >= edges)
            or np.any(0.0 >= np.diff(edges))
            or edges[-1] > 180.0*60.0):
        raise ValueError(
            f"theta_edges_arcmin has shape {edges.shape}; expected finite, "
            "positive, increasing angular edges: correct the bin edges",
        )
    return edges


def _band_centers(settings):
    """Validate the Fourier bands before assembly and return geometric centers."""
    first, last = _fourier_bands(settings)
    # Multipoles above 46340 can overflow a 32-bit integer product.
    return np.sqrt(first.astype(float)*last.astype(float))


def compute_forecast(
    interface,  # already initialized project interface
    settings,  # resolved project mapping with covariance_accuracy values
    space="real",  # "real" for angular bins, "fourier" for E-mode bandpowers
    rows=None,  # optional int32 [nobservable,3] (type,A,B) table
    progress=None,  # optional callable taking (stage, elapsed_seconds)
    backend=None,  # None uses notebook wrappers
):
    """Compute all 3x2pt rows, or a supplied subset, with separate components.

    Arguments:
        interface = already initialized project interface.
        settings  = resolved project mapping with covariance_accuracy values,
                    cosmology, densities, area_deg2, theta_edges_arcmin, a_edges,
                    lnm_edges, excluded_gammat, band_first and band_last. An
                    optional gaussian entry must be a complete mapping stating
                    nonlimber, rsd and ia (see gaussian_model); an absent entry
                    selects Limber, zero-IA spectra without redshift-space
                    distortions. Optional mask_cl is the raw binary-mask power
                    spectrum from kernels.load_mask_cl. It supplies SSC and the
                    noise pair areas; its area sqrt(4*pi*C_0) must agree with
                    area_deg2 to 0.1% and becomes the common area. Optional
                    mask_pair_correlation supplies one measured w_W per angular
                    bin (the fraction of galaxy pairs at that separation that the
                    footprint keeps, kernels.correlation_pair_area) and replaces
                    only the real-space noise pair areas. SSC still uses mask_cl,
                    or a cap when no mask spectrum is supplied. These inputs do
                    not add the coupling of signal multipoles by the mask (the
                    mixing of nearby ell that a masked sky produces) to the
                    Gaussian signal term.
        space     = "real" for angular bins, "fourier" for E-mode bandpowers.
        backend   = None uses notebook wrappers; interface.covariance uses the
                    direct production bindings to the same C calculations.
        rows      = optional int32 [nobservable,3] (type,A,B) table. None selects
                    the project's full galaxy/shear forecast layout. A subset
                    only reduces measured rows; all internal crossed spectra
                    remain.
        progress  = optional callable taking (stage, elapsed_seconds).

    Returns:
        Dict with G/SSC/cNG/total, mean signals and diagnostic arrays from
        the survey assembler, plus coordinate (geometric bin or band
        centers, in arcminutes or multipoles), coordinate_label and the
        fully resolved integration settings. No files are written and no
        eigenvalues are repaired.

    Side effects:
        Reapplies the core accuracy boost and the Gaussian IA model to
        interface before the calculation.
    """
    # --- 1. THE CORE STATE, REAPPLIED ON EVERY CALL ---

    # The space is checked first, so a misspelled space leaves the core alone.
    if space not in ("real", "fourier"):
        raise ValueError("space must be 'real' or 'fourier'")
    if "fourier" == space and settings.get("mask_pair_correlation") is not None:
        raise ValueError("mask_pair_correlation describes real-space angular bins")

    # Validate all caller-owned arrays and geometry before touching the core.
    nlens = len(settings["lens_density_arcmin2"])
    nsource = len(settings["source_density_arcmin2"])
    _check_forecast_gaussian(settings=settings, nsource=nsource)
    if rows is None:
        rows = observable_rows(
            nlens=nlens,
            nsource=nsource,
            excluded_gammat=settings["excluded_gammat"],
        )
        if "fourier" == space:
            rows = rows[1 != rows[:, 0]]
    rows = np.asarray(rows)
    if (2 != rows.ndim or 0 == len(rows) or 3 != rows.shape[1]
            or rows.dtype.kind not in "iu"
            or np.any(0 > rows)
            or np.any(rows > np.iinfo(np.int32).max)
            or np.any(3 < rows[:, 0])
            or np.any(nlens+nsource <= rows[:, 1:])
            or ("fourier" == space and np.any(1 == rows[:, 0]))):
        raise ValueError(
            f"observable rows have shape {rows.shape} and dtype {rows.dtype}; "
            "expected nonnegative int32-compatible (probe,A,B) rows: "
            "correct the row table",
        )
    _check_observable_field_types(rows, nlens, nsource)
    rows = np.ascontiguousarray(rows, dtype=np.int32)
    noise = noise_powers(
        lens_density=settings["lens_density_arcmin2"],
        source_density=settings["source_density_arcmin2"],
        sigma_component=settings["sigma_e_component"],
    )
    area_sr = footprint_area(
        area_deg2=settings["area_deg2"],
        mask_cl=settings.get("mask_cl"),
    )
    edges = None
    if "real" == space:
        edges = _theta_edges(settings["theta_edges_arcmin"])
    if settings.get("mask_pair_correlation") is not None:
        correlation_pair_area(
            area_sr=area_sr,
            edges_rad=edges*np.pi/(180.0*60.0),
            correlation=settings["mask_pair_correlation"],
        )
    if "fourier" == space:
        centers = _band_centers(settings)

    # Reapply the core accuracy boost (the resolution of the C table
    # readers) and the Gaussian IA model on every calculation. The caller
    # must reinitialize when changing power_refinement; those input tables
    # are prepared before this assembly step. Covariance quadrature does
    # not follow the core boost.
    interface.init_accuracy_boost(
        accuracy_boost=settings["core_accuracyboost"],
        integration_accuracy=settings["integration_accuracy"],
    )
    set_gaussian_model(interface=interface, settings=settings)

    # The production bindings belong to the same compiled module, so they
    # read the core state configured above.
    if backend is not None:
        interface = backend

    # --- 2. SETTINGS IN THE UNITS THE C CODE READS ---

    # resolved is a shallow copy of settings plus derived values: (pi/180)^2
    # converts deg^2 to sr and pi/(180*60) converts arcmin to rad. It is
    # returned with the result, so a saved forecast records its inputs.
    resolved = dict(settings)
    resolved["space"] = space
    resolved["mnu"] = settings["cosmology"]["mnu"]
    resolved["area_sr"] = area_sr
    if edges is not None:
        resolved["edges_rad"] = edges*np.pi/(180.0*60.0)

    # --- 3. G, SSC AND cNG IN THE REQUESTED SPACE ---

    if "real" == space:
        result = realspace_covariance(
            interface=interface,
            settings=resolved,
            rows=rows,
            noise=noise,
            progress=progress,
        )
        # The plotted coordinate is each bin's geometric center
        # sqrt(lower*upper) in arcmin: edges[:-1] holds the lower edges and
        # edges[1:] the upper ones.
        result["coordinate"] = np.sqrt(edges[:-1]*edges[1:])
        result["coordinate_label"] = r"$\theta\;[\mathrm{arcmin}]$"
    else:
        result = fourier_covariance(
            interface=interface,
            settings=resolved,
            rows=rows,
            noise=noise,
            progress=progress,
        )
        result["coordinate"] = centers
        result["coordinate_label"] = r"$\ell$"
    result["settings"] = resolved
    return result


def _json_array(value):
    """Represent numerical settings in JSON without losing their resolved values.

    json.dumps calls this function for each value it cannot encode itself.

    Arguments:
        value = the value json.dumps could not encode.

    Returns:
        A list for a numpy array, or the Python scalar of a numpy scalar.

    Raises:
        TypeError for any other type, so no setting is written in a
        silently changed form.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot save setting of type {type(value).__name__}")


def save_forecast(
    result,  # dict returned by compute_forecast
    filename,  # output .npz path, outside the likelihood's data directory
):
    """Write a computed forecast and its resolved settings to a NumPy archive.

    Arguments:
        result   = dict returned by compute_forecast.
        filename = output .npz path, outside the likelihood's data directory;
                   numpy.savez appends .npz when the name lacks it.

    Returns:
        Nothing. Replaces the named output if it already exists.
        Arrays load with numpy.load(..., allow_pickle=False). settings_json
        and stages_json are text scalars read with json.loads(str(...)).
        Archive CAMB input tables separately when exact input reuse is needed.

    Raises:
        ValueError when the result lacks ssc_normalization_signal and its
        Gaussian model differs from the zero-IA Limber SSC mean.
    """
    settings = json.dumps(
        result["settings"],
        default=_json_array,
        allow_nan=False,
    )
    # A result without ssc_normalization_signal falls back to its Gaussian
    # signal for the SSC mean. The two are equal only for zero-IA,
    # linear-bias Limber spectra without RSD on one radial rule; any other
    # model raises instead.
    if "ssc_normalization_signal" in result:
        ssc_signal = result["ssc_normalization_signal"]
    else:
        model = result["settings"].get("gaussian")
        ordinary = model is None or (
            model.get("ia") == "none"
            and not model.get("nonlimber", False)
            and not model.get("rsd", False)
        )
        radial = result["settings"].get("radial_nquad")
        limber = result["settings"].get("limber_nquad", radial)
        if not ordinary or has_oneloop_bias(result["settings"]) or limber != radial:
            raise ValueError(
                "ssc_normalization_signal is absent but the Gaussian model "
                "differs from the SSC mean; save the zero-IA Limber signal "
                "with the forecast result",
            )
        ssc_signal = result["signal"]
    np.savez(
        file=filename,
        gaussian=result["gaussian"],
        ssc=result["ssc"],
        cng=result["cng"],
        total=result["total"],
        signal=result["signal"],
        ssc_normalization_signal=ssc_signal,
        rows=result["rows"],
        coordinate=result["coordinate"],
        coordinate_label=result["coordinate_label"],
        geometry=result["geometry"],
        coarse_ell=result["coarse_ell"],
        pair_area_sr2=result["pair_area_sr2"],
        settings_json=settings,
        stages_json=json.dumps(result["stages_s"], allow_nan=False),
    )
