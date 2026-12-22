"""Direct comparisons of the FAST-PT tables used by CosmoLike.

All wavenumbers and spectra in the Python interface here are in h/Mpc and
(Mpc/h)^3. The native wrappers handle the conversion to and from code units.

Matching the input grid and P_lin isolates differences between engines from
differences in their Boltzmann inputs. It retains each engine's production
FFTLog settings. In particular, C-FAST-PT uses different padding and
extrapolation lengths than Python FAST-PT, and the Python tensor transform
applies a P window. The C sigma4 is half of the first P_d2d2 node, whereas
Python FAST-PT integrates its reconstructed linear spectrum. P_d1p3 in C
comes from a fixed table while Python computes it for the current cosmology.
"""
from decimal import Decimal, localcontext
import math

import numpy as np


COVER_H0 = 2997.92458
K_MIN = 0.05 / COVER_H0
K_MAX = 1e6 / COVER_H0  # excluded endpoint of the native grids
IA_KEYS = (
    "tt_E", "tt_B", "ta_dE1", "ta_dE2", "ta_0E0E", "ta_0B0B",
    "mix_A", "mix_B", "mix_DEE", "mix_DBB",
)
BIAS_KEYS = (
    "P_d1d2", "P_d2d2", "P_d1s2", "P_d2s2", "P_s2s2", "P_d1p3",
)
KAISER_KEYS = ("P22_dt", "P22_tt", "P13_d", "P13_t")
SUBTRACTIONS = {"P_d2d2": 2.0, "P_d2s2": 4.0 / 3, "P_s2s2": 8.0 / 9}
BANDS = ((1e-3, 0.1), (0.1, 1.0), (1.0, 10.0))
RELATIVE_FLOOR = 1e-3


def run_python_fastpt_matched(
    k_hMpc, plin_Mpc3h3, *, P_window=(0.2, 0.2), C_window=0.65,
    low_extrap=-5, high_extrap=3, n_pad=None,
):
    """Compute the same four FAST-PT families as Cobaya's theory block.

    Keep the supplied even log-uniform grid (including its Plin values)
    exactly. Return (ia, bias), with native table row names and units.
    """
    from fastpt import FASTPT

    k = np.asarray(k_hMpc, dtype=float)
    plin = np.asarray(plin_Mpc3h3, dtype=float)
    if (k.ndim != 1 or k.size < 2 or k.size % 2 or k.shape != plin.shape
            or not np.isfinite(k).all() or not np.isfinite(plin).all()
            or np.any(k <= 0) or np.any(plin <= 0)):
        raise ValueError("FAST-PT requires an even positive finite k and P_lin grid")
    dlnk = np.diff(np.log(k))
    if dlnk[0] <= 0 or not np.allclose(dlnk, dlnk[0], rtol=1e-8, atol=1e-12):
        raise ValueError("FAST-PT requires an increasing log-uniform k grid")

    model = FASTPT(
        k, low_extrap=low_extrap, high_extrap=high_extrap,
        n_pad=len(k) // 2 if n_pad is None else n_pad,
    )
    windows = {"P_window": P_window, "C_window": C_window}
    ia_values = (
        *model.IA_tt(plin, **windows),
        *model.IA_ta(plin, **windows),
        *model.IA_mix(plin, **windows),
    )
    # The first two return values (P_1loop, reconstructed Ps) are not
    # bias templates. The scalar sigma4 precedes Pd1p3.
    terms = model.one_loop_dd_bias_b3nl(plin, **windows)
    metadata = {"k": k, "P_lin": plin, "N": len(k), "N_int": len(k),
                "units_k": "h/Mpc", "units_P": "(Mpc/h)^3"}
    ia = {**metadata, **dict(zip(IA_KEYS, ia_values, strict=True))}
    bias = {**metadata, **dict(zip(BIAS_KEYS, (*terms[2:7], terms[8]), strict=True)),
            "sigma4": float(terms[7])}
    _validate_table(ia, IA_KEYS)
    _validate_table(bias, BIAS_KEYS)
    return ia, bias


def _validate_table(table, keys):
    k = np.asarray(table["k"])
    if k.ndim != 1 or len(k) < 2 or len(k) != table["N"]:
        raise ValueError("Invalid FAST-PT table grid size")
    for name in ("k", "P_lin", *keys):
        values = np.asarray(table[name])
        if values.shape != k.shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid or nonfinite FAST-PT table row {name}")
    if np.any(k <= 0) or np.any(np.diff(k) <= 0) or np.any(table["P_lin"] <= 0):
        raise ValueError("Invalid FAST-PT table k or P_lin")
    if "sigma4" in table and not np.isfinite(table["sigma4"]):
        raise ValueError("Nonfinite FAST-PT sigma4")


def spectrum_residuals(k, c, python):
    """Signed difference and band-normalized residual of one spectrum.

    Relative errors are signed and NaN where |P_Py| is at most 0.001 times
    the band's peak absolute Python value. Peak-normalized residuals are
    absolute, and remain defined at zero crossings. Bands are disjoint
    (half-open except the final upper endpoint). The grid outside the three
    reporting bands has its own low- and high-k normalizations for plotting.
    """
    k, c, python = map(np.asarray, (k, c, python))
    if k.ndim != 1 or k.shape != c.shape or k.shape != python.shape:
        raise ValueError("Residual arrays must share a 1D k grid")
    if not all(np.isfinite(arr).all() for arr in (k, c, python)):
        raise ValueError("Residual arrays must be finite")
    delta = c - python
    relative = np.full(delta.shape, np.nan)
    peak_normalized = np.full(delta.shape, np.nan)
    bands = {}
    selections = [k < BANDS[0][0]]
    selections.extend(
        (k >= lo) & ((k <= hi) if (lo, hi) == BANDS[-1] else (k < hi))
        for lo, hi in BANDS
    )
    selections.append(k > BANDS[-1][1])
    for band, select in zip((None, *BANDS, None), selections, strict=True):
        n = int(select.sum())
        peak = float(np.max(np.abs(python[select]))) if n else np.nan
        if peak > 0:
            away = select & (np.abs(python) > RELATIVE_FLOOR * peak)
            relative[away] = delta[away] / np.abs(python[away])
            peak_normalized[select] = np.abs(delta[select]) / peak
            max_relative = float(np.max(np.abs(relative[away]))) if away.any() else np.nan
            max_peak_normalized = float(np.max(peak_normalized[select]))
            n_relative = int(away.sum())
        else:
            n_relative = 0
            max_relative = max_peak_normalized = np.nan
        if band is not None:
            bands[band] = {
                "peak": peak, "n": n, "n_relative": n_relative,
                "max_relative": max_relative, "max_peak_normalized": max_peak_normalized,
            }
    return {"delta": delta, "relative": relative,
            "peak_normalized": peak_normalized, "bands": bands}


def _compare_tables(c, python, keys):
    np.testing.assert_array_equal(c["k"], python["k"])
    np.testing.assert_array_equal(c["P_lin"], python["P_lin"])
    c = dict(c)
    python = dict(python)
    if "sigma4" in c:
        for key, factor in SUBTRACTIONS.items():
            for table in (c, python):
                table[f"{key}_subtracted"] = table[key] - factor * table["sigma4"]
        keys = (*keys, *(f"{key}_subtracted" for key in SUBTRACTIONS))
    python["k_cutoff"] = c["k_cutoff"]
    result = {
        "c": c,
        "python": python,
        "residuals": {key: spectrum_residuals(c["k"], c[key], python[key]) for key in keys},
    }
    if "sigma4" in c:
        c_sigma4, py_sigma4 = c["sigma4"], python["sigma4"]
        difference = c_sigma4 - py_sigma4
        result["sigma4"] = {
            "c": c_sigma4, "python": py_sigma4, "delta": difference,
            "relative": difference / abs(py_sigma4) if py_sigma4 != 0 else np.nan,
        }
    return result


def analytic_ia_kernels(k_ratio):
    """Blazek et al. (2019), Appendix A, renormalized P13 radial kernels.

    Return 224 r^3 (Z2(r) - 10/21) and r^3 (Z1(r) - 29/315)/2,
    the normalization of fpt_ia_kernels in pt_cfastpt.c. Evaluate the
    closed forms with independent extended precision for both tails.
    Direct double precision subtraction of high powers of r loses the
    result there; an asymptotic implementation identical to C would miss
    errors in those series. At r=1 use the removable limits 96 and -1/42.
    """
    ratios = np.asarray(k_ratio, dtype=float)
    if not np.isfinite(ratios).all() or np.any(ratios <= 0):
        raise ValueError("The radial kernel needs finite positive q/k")
    de2 = np.empty_like(ratios)
    mix = np.empty_like(ratios)
    for index, value in np.ndenumerate(ratios):
        if value == 1.0:
            de2[index] = 96.0
            mix[index] = -1.0 / 42
            continue
        # The terms contain powers up to r^10 before cancellation and
        # also cancel at small r. Add guard digits beyond that scale.
        with localcontext() as ctx:
            ctx.prec = 40 + int(12 * abs(np.log10(value)))
            r = Decimal.from_float(float(value))
            r2 = r * r
            logarithm = (abs(r - 1) / (r + 1)).ln()
            rm1_4 = (r2 - 1) ** 4
            de2[index] = r * (
                30 + 146 * r2 - 110 * r2**2 + 30 * r2**3
                + 15 * rm1_4 / r * logarithm
            )
            mix[index] = r / 2 * (
                (2 * r * (225 - 600 * r2 + 1198 * r2**2 - 600 * r2**3 + 225 * r2**4)
                 + 225 * rm1_4 * (r2 + 1) * logarithm) / (20160 * r**3)
                - Decimal(29) / 315 * r2
            )
    return {"delta_e2": de2, "mix_b": mix}


def _compare_p13_kernels(ci, table):
    nk = int(table["N_int"])
    dlnk = np.log(1e6 / 0.05) / nk
    native = ci.get_cfastpt_IA_kernels(nk, dlnk)
    r = np.asarray(native["k_ratio"])
    np.testing.assert_allclose(r, np.exp(-dlnk * np.arange(1 - nk, nk)), rtol=1e-13)
    analytic = analytic_ia_kernels(r)
    c = {key: np.asarray(native[key]) for key in analytic}
    delta = {key: c[key] - analytic[key] for key in c}
    relative = {key: delta[key] / np.abs(analytic[key]) for key in delta}
    return {"k_ratio": r, "c": c, "python": analytic, "delta": delta,
            "relative": relative}


def _validate_diagnostic_grid(internal_boost, refinement, fpt_boost):
    """Check the public arguments before resetting or installing a model."""
    # bool is a subclass of int. A True supplied as a refinement would
    # otherwise silently select a one-fold grid.
    if (isinstance(internal_boost, (bool, np.bool_))
            or not np.isfinite(internal_boost) or internal_boost <= 0
            or isinstance(refinement, bool) or not isinstance(refinement, (int, np.integer))
            or not 1 <= refinement <= 16
            or isinstance(fpt_boost, bool) or not isinstance(fpt_boost, (int, np.integer))
            or fpt_boost < 0):
        raise ValueError("Invalid FAST-PT diagnostic grid settings")


def _set_diagnostic_grid(ci, internal_boost, refinement, fpt_boost):
    ci.init_cfastpt_diagnostic_grid(
        internal_boost=internal_boost, refinement=refinement, fpt_boost=fpt_boost,
    )


def _get_native_tables(ci):
    ia = ci.get_cfastpt_IA_table()
    bias = ci.get_cfastpt_bias_table()
    _validate_table(ia, IA_KEYS)
    _validate_table(bias, BIAS_KEYS)
    np.testing.assert_array_equal(ia["k"], bias["k"])
    np.testing.assert_array_equal(ia["P_lin"], bias["P_lin"])
    return ia, bias


def _compare_pair(native, python, internal_boost):
    return {
        "internal_boost": internal_boost,
        "ia": _compare_tables(native[0], python[0], IA_KEYS),
        "bias": _compare_tables(native[1], python[1], BIAS_KEYS),
    }


def _cobaya_grid_reference(ci, native):
    """Use Cobaya's default 1100-point internal grid and cubic upsampling.

    Use the linear power of the installed cosmology throughout. This
    compares the theory block's grid strategy; an independent Cobaya
    calculation would also introduce a different Boltzmann interpolator.
    """
    from scipy.interpolate import CubicSpline

    target = native[0]["k"]
    k = np.logspace(np.log10(0.05), 6.0, 1100, endpoint=False) / COVER_H0
    plin = np.array([ci.p_lin(float(x * COVER_H0), 1.0) for x in k]) * COVER_H0**3
    source = run_python_fastpt_matched(k, plin)
    predicted = []
    for family, table, keys in zip(source, native, (IA_KEYS, BIAS_KEYS), strict=True):
        values = {**family, "k": table["k"], "P_lin": table["P_lin"], "N": table["N"]}
        for key in keys:
            values[key] = CubicSpline(np.log(k), family[key])(np.log(target))
        _validate_table(values, keys)
        predicted.append(values)
    return tuple(predicted)


def compare_cfastpt_vs_fastpt(
    ci, *, camb_params=None, internal_boost=1.0, refinement=1, fpt_boost=0,
    include_exact_internal=True, include_cobaya_grid=False, include_p13_kernels=True,
):
    """Compare native and Python z=0 spectra on the native output grid.

    Optionally install a fiducial cosmology using install_camb_cosmology.
    A single-grid (internal_boost=1) diagnostic distinguishes the native
    convolution's resolution effect from the engine-to-engine differences.
    The default uses one convolution node per output node. Asking for a
    different fraction adds the full grid as an independent reference.
    The requested internal and output grids are active upon return. These
    native getters replace any Python tables previously installed into ci;
    callers that subsequently use Python FAST-PT must reinstall them.
    """
    _validate_diagnostic_grid(internal_boost, refinement, fpt_boost)
    if camb_params is not None:
        install_camb_cosmology(ci, camb_params)

    exact_native = None
    if include_exact_internal and internal_boost != 1.0:
        _set_diagnostic_grid(ci, 1.0, refinement, fpt_boost)
        exact_native = _get_native_tables(ci)
    _set_diagnostic_grid(ci, internal_boost, refinement, fpt_boost)
    native = _get_native_tables(ci)
    python = run_python_fastpt_matched(native[0]["k"], native[0]["P_lin"])
    requested = _compare_pair(native, python, internal_boost)
    exact = None
    if include_exact_internal:
        exact = requested if exact_native is None else _compare_pair(exact_native, python, 1.0)
    kaiser = ci.get_cfastpt_kaiser_table()
    _validate_table(kaiser, KAISER_KEYS)

    return {
        "requested": requested, "exact_internal": exact,
        "p13_kernels": _compare_p13_kernels(ci, native[0]) if include_p13_kernels else None,
        "cobaya_grid": (_compare_pair(native, _cobaya_grid_reference(ci, native), internal_boost)
                        if include_cobaya_grid else None),
        "kaiser": kaiser, "refinement": refinement, "fpt_boost": fpt_boost,
    }


def _install_python_table(ci, name, table, keys):
    # Match the native endpoint-exclusive geometry, including the last
    # interval. Passing the last node as kmax instead would shift all the
    # interpolation nodes because the C reader divides the log span by N.
    kwargs = {
        "PS": np.vstack([table[key] for key in (*keys, "k", "P_lin")]).ravel(),
        "kmin": table["k"][0],
        "kmax": K_MAX,
        "cutoff": table["k_cutoff"], "N": table["N"],
    }
    if name == "ia":
        ci.set_IA_PS(**kwargs)
    else:
        ci.set_bias_PS(**kwargs, sigma4=table["sigma4"])


def _interpolate_templates(table, keys, k, D4, *, from_python=False):
    # The upper endpoint is excluded from the stored table, but the C
    # reader holds the last value up to that endpoint. It returns zero
    # outside the stored range.
    # Compare logarithms in code units, as the native reader does. The
    # round trip through physical units can move an exact endpoint by an
    # ulp, so comparing physical k directly can mask or introduce a node.
    logk = np.array([math.log(float(x * COVER_H0)) for x in k])
    lnkmin = math.log(table["k"][0] * COVER_H0 if from_python else 0.05)
    lnkmax = math.log(K_MAX * COVER_H0 if from_python else 1e6)
    inside = (logk >= lnkmin) & (logk <= lnkmax)
    expected = {
        key: np.where(inside, D4 * np.interp(np.log(k), np.log(table["k"]), table[key]), 0.0)
        for key in keys
    }
    if "sigma4" in table:
        expected["sigma4"] = table["sigma4"] * D4
    return expected


def _physical_templates(template):
    return {
        key: (float(values) if np.ndim(values) == 0 else np.asarray(values).ravel()) * COVER_H0**3
        for key, values in template.items()
    }


def compare_redshift_templates(ci, comparison, *, k_hMpc=None, z=0.5, include_python=True):
    """Evaluate the actual interpol1d and D(a)^4 readers in both backends.

    The matched Python table is installed with the excluded upper endpoint,
    just like the native table. The likelihood's Python setter currently
    passes the last sample instead, which slightly shifts its actual read
    nodes. Use the native geometry here to compare the same physical k.
    For native-only projects pass include_python=False. All resulting spectra
    are in physical FAST-PT units, and the interface returns to the C backend.
    """
    k = (np.geomspace(1e-3, 1.0, 50) if k_hMpc is None
         else np.asarray(k_hMpc, dtype=float))
    if (k.ndim != 1 or k.size == 0 or not np.isfinite(k).all() or np.any(k <= 0)
            or not np.isfinite(z) or z < 0):
        raise ValueError("Redshift templates require positive finite k and finite z >= 0")
    if include_python and not all(hasattr(ci, name) for name in ("init_IA", "set_IA_PS", "set_bias_PS")):
        raise ValueError("This interface has no Python table backend; use include_python=False")
    a = 1.0 / (1.0 + z)
    D4 = float(ci.growfac(a)) ** 4
    if not np.isfinite(D4) or D4 <= 0:
        raise ValueError("The installed growth factor must be finite and positive")
    requested = comparison["requested"]
    result = {"k": k, "z": z, "a": a, "D4": D4,
              "python_kmax": K_MAX if include_python else None}
    _set_diagnostic_grid(ci, requested["internal_boost"], comparison["refinement"],
                         comparison["fpt_boost"])
    if hasattr(ci, "init_IA"):
        ci.init_IA(ia_model=1, ia_redshift_evolution=3, ia_code=0)
    readers = (ci.FPT_IA_templates, ci.FPT_bias_templates)
    families = (("ia", IA_KEYS), ("bias", BIAS_KEYS))
    for (family, keys), reader in zip(families, readers, strict=True):
        tables = requested[family]
        result[family] = {
            "c": _physical_templates(reader(k * COVER_H0, a)),
            "expected_c": _interpolate_templates(tables["c"], keys, k, D4),
            "python": None, "expected_python": None,
        }
    if include_python:
        try:
            for family, keys in families:
                _install_python_table(ci, family, requested[family]["python"], keys)
            ci.init_IA(ia_model=1, ia_redshift_evolution=3, ia_code=1)
            for (family, keys), reader in zip(families, readers, strict=True):
                result[family]["python"] = _physical_templates(reader(k * COVER_H0, a))
                result[family]["expected_python"] = _interpolate_templates(
                    requested[family]["python"], keys, k, D4, from_python=True,
                )
        finally:
            ci.init_IA(ia_model=1, ia_redshift_evolution=3, ia_code=0)
            # Restore native producer flags and actual tables, as well as
            # selecting the C backend.
            ci.get_cfastpt_IA_table()
            ci.get_cfastpt_bias_table()
    return result

# ---------------------------------------------------------------------------
# One cosmology for both implementations
# ---------------------------------------------------------------------------
def fiducial_parameters(project):
    """Read the evaluation point and fixed cosmological inputs from example 1."""
    from pathlib import Path
    from cobaya.yaml import yaml_load_file
    from shared_test_units.baseline_yamls import BASELINE_SUBFOLDER, yaml_path

    root = Path(__file__).resolve().parents[4]
    folder = root / "projects" / project
    committed = folder / "tests" / BASELINE_SUBFOLDER / "EXAMPLE_EVALUATE1.yaml"
    if committed.is_file():
        path = Path(yaml_path(tests_dir=folder / "tests",
                              relative="EXAMPLE_EVALUATE1.yaml"))
    else:
        path = folder / "EXAMPLE_EVALUATE1.yaml"
    info = yaml_load_file(str(path))
    point = dict(info["sampler"]["evaluate"]["override"])
    for name in ("w", "wa", "w0pwa", "mnu"):
        fixed = info["params"].get(name)
        if isinstance(fixed, dict):
            fixed = fixed.get("value")
        if isinstance(fixed, (int, float)):
            point.setdefault(name, fixed)
    if "w0pwa" not in point:
        point["w0pwa"] = point["w"] + point["wa"]

    if project == "desi":
        # DESI supplies physical densities. Invert the same massive-neutrino
        # conversion used by get_camb_cosmology so CAMB sees the supplied CDM.
        h2 = (point["H0"] / 100.0)**2
        neutrino_h2 = point["mnu"] * (3.046 / 3)**0.75 / 94.0708
        point["omegab"] = point["omegabh2"] / h2
        point["omegam"] = (point["omegabh2"] + point["omegach2"] + neutrino_h2) / h2
    return {k: float(point[k]) for k in
            ("omegam", "omegab", "H0", "ns", "As_1e9", "w", "w0pwa", "mnu")}


def install_camb_cosmology(ci, camb_params):
    """Supply the same total-matter linear spectrum and growth to the core."""
    from cosmolike_notebook_utils import get_camb_cosmology

    (k, z, linear, nonlinear, growth, z_growth, z_dist, chi,
     neutrino_h2, cb) = get_camb_cosmology(**camb_params)
    omega_m, omega_b, hubble = (camb_params[key] for key in ("omegam", "omegab", "H0"))
    if hasattr(ci, "set_cosmology"):
        ci.set_cosmology(
            omegam=omega_m, omegab=omega_b, H0=hubble, omegan2=neutrino_h2,
            log10k_2D=k, z_2D=z, lnP_linear=linear, lnP_linear_cb=cb,
            lnP_nonlinear=nonlinear, G=growth, z_G=z_growth, z_1D=z_dist, chi=chi,
        )
    else:
        # The DESI interface loads the individual tables separately.
        ci.set_cosmological_parameters(omega_m, omega_b, hubble, neutrino_h2)
        ci.set_linear_power_spectrum(k, z, linear)
        ci.set_growth(z_growth, growth)


def install_fiducial(ci, *, project, internal_boost=1.0, refinement=1):
    """Reset the diagnostic session and install the project's CAMB inputs.

    Run in a dedicated process or notebook. initial_setup clears previous
    measurements and tables in this project interface.
    """
    _validate_diagnostic_grid(internal_boost, refinement, 0)
    params = fiducial_parameters(project)
    ci.initial_setup()
    ci.init_cfastpt_diagnostic_grid(internal_boost, refinement)
    install_camb_cosmology(ci, params)
    return params


# ---------------------------------------------------------------------------
# Text and machine-readable results
# ---------------------------------------------------------------------------
def _sample_indices(k, k_min, k_max, n_print):
    """Pick actual log-grid nodes, including both ends of the selected band."""
    if not 0 < k_min < k_max or not np.isfinite(k_max) or n_print < 1:
        raise ValueError("Choose 0 < k_min < k_max and at least one sample")
    inside = np.flatnonzero((k_min <= k) & (k <= k_max))
    if not inside.size:
        raise ValueError("No output nodes in the requested k interval")
    return np.linspace(inside[0], inside[-1], min(n_print, inside.size),
                       dtype=int)


def print_fastpt_tables(comparison, *, k_min=1e-4, k_max=10., n_print=25, stream=None):
    """Print the three band summaries and signed spectra at selected nodes.

    The same k samples appear in both columns. At a zero crossing a dash
    replaces the unstable pointwise ratio. The peak error remains useful.
    """
    import sys
    if stream is None:
        stream = sys.stdout

    def line(text=""):
        print(text, file=stream)

    result = comparison["requested"]
    ia = result["ia"]["c"]
    k = ia["k"]
    indices = _sample_indices(k, k_min, k_max, n_print)
    line(f"FAST-PT at z = 0    {ia['N_int']} internal nodes    {len(k)} output nodes")
    line("k in h/Mpc    P and sigma4 in (Mpc/h)^3    delta = C - Python")
    line("P_d1p3 uses a fixed C table. Python recomputes it for this cosmology.")
    line("Relative errors are omitted below 0.1% of the Python band peak.")
    for run in ("requested", "exact_internal"):
        grid = comparison[run]
        if grid is None or (run == "exact_internal" and grid is result):
            continue
        sigma = grid["bias"]["sigma4"]
        line()
        line(f"Internal fraction {grid['internal_boost']:g}    "
             f"sigma4    C {sigma['c']:.8g}    Python {sigma['python']:.8g}    "
             f"fractional difference {sigma['relative']:+.3e}")
        line(f"{'Spectrum':<23}" + "".join(
            f"{f'{low:g} to {high:g}':^24}" for low, high in BANDS))
        line(" " * 23 + "   max rel    max/peak  " * len(BANDS))
        for family in ("ia", "bias"):
            for key, row in grid[family]["residuals"].items():
                line(f"{key:<23}" + "".join(
                    f"{band['max_relative']:11.3e} {band['max_peak_normalized']:11.3e} "
                    for band in row["bands"].values()))
    for family, label in (("ia", "Intrinsic alignment"), ("bias", "Galaxy bias")):
        table = result[family]
        line()
        line(label)
        line(f"{'Spectrum':<23}{'k':>12}{'C-FAST-PT':>16}{'Python FAST-PT':>16}"
             f"{'delta/|Py|':>13}{'|delta|/peak':>15}")
        for key, row in table["residuals"].items():
            for i in indices:
                rel = row["relative"][i]
                ratio = f"{rel:+.3e}" if np.isfinite(rel) else "-"
                line(f"{key:<23}{k[i]:12.5e}{table['c'][key][i]:16.7e}"
                     f"{table['python'][key][i]:16.7e}{ratio:>13}"
                     f"{row['peak_normalized'][i]:15.3e}")


def write_fastpt_csv(comparison, out_dir):
    """Save every signed spectrum, the residuals and the two radial kernels.

    An empty relative-error cell denotes a masked ratio, including at a
    sign change. No sample is dropped. Each table uses one row per k.
    """
    import csv
    from pathlib import Path

    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(name, columns):
        path = folder / name
        with path.open("w", encoding="ascii", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for row in zip(*columns.values(), strict=True):
                writer.writerow(value if np.isfinite(value) else "" for value in row)
        paths.append(path)

    for name, family in (("IA", "ia"), ("bias", "bias")):
        data = comparison["requested"][family]
        k = data["c"]["k"]
        columns = {"k_h_Mpc": k, "P_lin": data["c"]["P_lin"]}
        if family == "bias":
            for source in ("c", "python"):
                columns[f"sigma4_{source}"] = np.full_like(k, data[source]["sigma4"])
        for key, row in data["residuals"].items():
            for source in ("c", "python"):
                columns[f"{key}_{source}"] = data[source][key]
            for field in ("delta", "relative", "peak_normalized"):
                columns[f"{key}_{field}"] = row[field]
        save(f"cfastpt_vs_fastpt_{name}.csv", columns)
    kernels = comparison["p13_kernels"]
    if kernels is not None:
        columns = {"k_ratio": kernels["k_ratio"]}
        for key in kernels["c"]:
            for field in ("c", "python", "delta", "relative"):
                columns[f"{key}_{field}"] = kernels[field][key]
        save("cfastpt_IA_p13_kernels.csv", columns)
    return paths


def _load_interface(project):
    """Load the project's own compiled module, including isolated test builds."""
    import importlib
    import os
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[4]
    module = f"cosmolike_{project}_interface"
    directory = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR",
                                     root / "projects" / project / "interface"))
    sys.path.insert(0, str(directory))
    try:
        ci = importlib.import_module(module)
    finally:
        sys.path.pop(0)
    if Path(ci.__file__).resolve().parent != directory.resolve():
        raise ImportError(f"Expected {module} in {directory}, loaded {ci.__file__}")
    return ci


def main(project=None):
    """Run the matched-input comparison from Cocoa or a project test script."""
    import argparse
    import os
    from pathlib import Path

    # Direct execution puts shared_test_units itself on the search path.
    # Add its parent so both notebook helpers and test modules are visible.
    if not __package__:
        import sys
        core = str(Path(__file__).resolve().parents[1])
        if core not in sys.path:
            sys.path.insert(0, core)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    if project is None:
        parser.add_argument("--project", required=True)
    parser.add_argument("--k-min", type=float, default=1.e-4, help="h/Mpc")
    parser.add_argument("--k-max", type=float, default=10., help="h/Mpc")
    parser.add_argument("--n-print", type=int, default=25, help="samples per spectrum")
    parser.add_argument("--internal-boost", type=float, default=1.0,
                        help="convolution/output node ratio (default 1, try 0.5 to compare)")
    parser.add_argument("--refinement", type=int, default=1, choices=range(1, 17))
    parser.add_argument("--csv", action="store_true", help="save full-grid CSV tables")
    parser.add_argument("--plots", action="store_true", help="save three PNG figures")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    project = project or args.project
    if not project.isidentifier():
        parser.error("Use a project name such as lsst_y1")
    if (not np.isfinite(args.internal_boost) or args.internal_boost <= 0 or
            not 0 < args.k_min < args.k_max or not np.isfinite(args.k_max) or
            args.n_print < 1):
        parser.error("Use a positive grid fraction, ordered positive k bounds and n-print >= 1")
    os.environ.setdefault("OMP_NUM_THREADS", os.environ.get("COCOA_TEST_OMP_THREADS", "4"))
    if args.plots:
        from shared_test_units.plot_style import configure_plotting
        configure_plotting()

    ci = _load_interface(project)
    grid = dict(internal_boost=args.internal_boost, refinement=args.refinement)
    params = install_fiducial(ci, project=project, **grid)
    result = compare_cfastpt_vs_fastpt(ci, **grid)
    print(f"{project}    EXAMPLE_EVALUATE1    " +
          "    ".join(f"{key}={value:g}" for key, value in params.items()))
    print_fastpt_tables(result, k_min=args.k_min, k_max=args.k_max, n_print=args.n_print)
    if args.csv or args.plots:
        folder = args.output_dir or (Path(__file__).resolve().parents[4] / "projects"
                                     / project / "chains" / "print_fastpt_kernels")
        folder.mkdir(parents=True, exist_ok=True)
        if args.csv:
            write_fastpt_csv(result, folder)
        if args.plots:
            from cosmolike_notebook_utils import plot_fastpt
            import matplotlib.pyplot as plt
            for plot in (plot_fastpt.plot_ia_comparison, plot_fastpt.plot_bias_comparison,
                         plot_fastpt.plot_internal_boost_and_p13_kernels):
                fig, _ = plot(result, save_path=folder / (plot.__name__ + ".png"))
                plt.close(fig)
        print(f"Saved results in {folder}")


def fastpt_kernel_parity_suite(project, *, name="TestFastptKernelParity"):
    """Bind one CAMB evaluation and the kernel checks to a survey.

    The per-band limits below test numerical implementations at the
    example cosmologies. They do not replace the projected chi-square test.
    """
    import unittest

    class KernelParity(unittest.TestCase):
        @classmethod
        def setUpClass(cls):
            cls.ci = _load_interface(project)
            cls.addClassCleanup(cls.ci.initial_setup)
            install_fiducial(cls.ci, project=project)
            # Exercise the regridding path explicitly alongside the default
            # full grid. Both calculations use the same linear spectrum.
            cls.comparison = compare_cfastpt_vs_fastpt(cls.ci, internal_boost=0.5)
            # Some surveys clear native tables between test methods. Finish
            # every native read here and keep only independent snapshots.
            k = np.r_[1e-6, np.geomspace(1e-3, 1., 51), 1e3]
            cls.templates = compare_redshift_templates(
                cls.ci, cls.comparison, k_hMpc=k, z=0.5,
                include_python=project not in ("desi", "des_3pcf"),
            )

            # A diagnostic can be the first grid change after setup. A
            # subsequent global boost should leave the two-fold output
            # refinement intact and use the original setup fraction.
            cls.ci.init_cfastpt_diagnostic_grid(0.75, 2)
            cls.ci.init_accuracy_boost(accuracy_boost=1.0, integration_accuracy=0)
            table = cls.ci.get_cfastpt_IA_table()
            cls.after_boost = table["N"], table["N_int"]

        def test_diagnostic_fraction_and_refinement(self):
            # DESI controls FAST-PT separately from its global boost.
            expected = 0.75 if project == "desi" else 0.5
            nodes, internal = self.after_boost
            self.assertEqual(nodes, 2 * self.comparison["requested"]["ia"]["c"]["N"])
            self.assertEqual(internal, int(expected * nodes))
            with self.assertRaises(ValueError):
                compare_cfastpt_vs_fastpt(self.ci, refinement=True)

        def test_matched_spectra(self):
            # At half resolution the convolution and cubic upsampling both
            # contribute. At full resolution only the engine choices differ.
            for arm, limit, sigma_limit in (("requested", 5e-4, 2e-5),
                                            ("exact_internal", 1e-6, 1e-7)):
                run = self.comparison[arm]
                self.assertLess(abs(run["bias"]["sigma4"]["relative"]), sigma_limit)
                for family in ("ia", "bias"):
                    block = run[family]
                    native = block["c"]
                    self.assertEqual(native["N_int"], int(native["N"] * run["internal_boost"]))
                    for key, row in block["residuals"].items():
                        if key == "P_d1p3":
                            continue
                        for band in BANDS[:2]:
                            with self.subTest(grid=arm, family=family, key=key, band=band):
                                stats = row["bands"][band]
                                self.assertGreater(stats["n_relative"], 0)
                                self.assertLess(stats["max_peak_normalized"], limit)

        def test_fixed_bias_and_kaiser(self):
            # The native P_d1p3 is a fixed spectrum, independent of the
            # internal FFT grid. Python recomputes it for the supplied P_lin.
            arrays = [self.comparison[arm]["bias"]["c"]["P_d1p3"]
                      for arm in ("requested", "exact_internal")]
            np.testing.assert_array_equal(*arrays)
            self.assertTrue(np.any(arrays[0]))
            kaiser = self.comparison["kaiser"]
            _validate_table(kaiser, KAISER_KEYS)
            self.assertEqual(kaiser["N"], 4 * kaiser["N_int"])
            for key in KAISER_KEYS:
                self.assertTrue(np.any(kaiser[key]), key)

        def test_radial_kernels(self):
            kernels = self.comparison["p13_kernels"]
            ratios = kernels["k_ratio"]
            self.assertLess(ratios.min(), np.exp(-3))
            self.assertGreater(ratios.max(), np.exp(3))
            self.assertEqual(np.count_nonzero(ratios == 1), 1)
            for key in ("delta_e2", "mix_b"):
                np.testing.assert_allclose(kernels["c"][key], kernels["python"][key],
                                           rtol=2e-7, atol=0, equal_nan=False)

        def test_growth_and_interpolation(self):
            dual = project not in ("desi", "des_3pcf")
            result = self.templates
            self.assertTrue(0 < result["D4"] < 1)
            for family in ("ia", "bias"):
                block = result[family]
                for source in (("c", "python") if dual else ("c",)):
                    for key, expected in block["expected_" + source].items():
                        actual = block[source][key]
                        scale = np.max(np.abs(expected))
                        np.testing.assert_allclose(
                            actual, expected, rtol=1e-9, atol=1e-12 * scale,
                            equal_nan=False, err_msg=f"{family} {source} {key}",
                        )
                        if key != "sigma4":
                            np.testing.assert_array_equal(actual[[0, -1]], 0)
                if dual:
                    for key, reference in block["python"].items():
                        if key != "P_d1p3":
                            self.assertLess(np.max(np.abs(block["c"][key] - reference)),
                                            5e-4 * np.max(np.abs(reference)), key)

    KernelParity.__name__ = KernelParity.__qualname__ = name
    return KernelParity


if __name__ == "__main__":
    raise SystemExit(main())
