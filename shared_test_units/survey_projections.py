"""Compare live projection settings on one loaded CAMB survey prediction.

Limber projection replaces a three-dimensional radial integral with a local
approximation. FKEM evaluates low-multipole galaxy correlations with a radial
FFT, while the optional low-rank SVD engine treats galaxy clustering's
density term differently. This diagnostic varies their controls at one fixed
model point and returns full masked vectors for covariance scoring elsewhere.

The caller first evaluates a CAMB-backed Cobaya model. Its provider then
supplies the same cosmology when a denser P(k,z) table is requested. Native
settings, grid arrays and the starting vector are restored after each trial.
This module creates no model, reads no files and writes no files.
"""

from collections import OrderedDict

import numpy as np


# These native factors cover every optical, CMB-lensing and cluster block.
# The compiled setter accepts them together, even where a survey masks some.
PROBE_FACTORS = ("ss", "gs", "gg", "gk", "ks", "kk", "cg", "n", "cc", "cs")

# These are the projections with a live Limber switch in the native binding.
# CMB-lensing and cluster-lensing projections have no such switch here.
LIMBER_PROBES = ("gg", "gs", "cc", "cg")


STANDARD_GRID = (2, 4, 8)
SHEAR_GRID = STANDARD_GRID + (16, 32)
JOINT_SHEAR_GRID = SHEAR_GRID + (64, 128, 256)


def grid_levels(control, count):
    """Require a complete ladder for the control being scored."""
    if count == len(STANDARD_GRID):
        return STANDARD_GRID
    if control in ("integration_accuracy_ss", "integration_accuracy_ks"):
        if count == len(SHEAR_GRID):
            return SHEAR_GRID
    if control == "integration_accuracy_ss" and count == len(JOINT_SHEAR_GRID):
        return JOINT_SHEAR_GRID
    raise ValueError(f"{control}: unexpected number of refinements ({count})")


def _refine_redshift_grid(grid, factor=2):
    """Multiply each interval in the two-segment internal P(k,z) table grid.

    The internal table uses a uniform [0, 5) segment with its upper endpoint
    excluded, followed by an inclusive [5, 49.99] segment. Refining both
    segments preserves every original node and the interpolation endpoints.

    Arguments:
      grid   = the initialized one-dimensional redshift array, from 0 to
               49.99.
      factor = positive integer multiplier of the original intervals.

    Returns:
      A float array with factor times as many intervals in each segment.

    Raises:
      ValueError if the grid does not have the likelihood's two segments.

    Side effects: none.
    """
    if int(factor) != factor or factor < 1:
        raise ValueError("P(k,z) redshift refinement must be a positive integer")
    low_count = int(np.count_nonzero(grid < 5.0))
    if low_count < 2 or low_count + 2 > len(grid):
        raise ValueError("P(k,z) redshift grid must contain both survey segments")
    if 5.0 != grid[low_count]:
        raise ValueError(
            f"P(k,z) redshift grid joins at {grid[low_count]}, but must "
            "join at z=5; pass the internal z_interp_2D table grid"
        )
    low = np.linspace(grid[0], 5.0, factor * low_count, endpoint=False)
    high_intervals = len(grid) - low_count - 1
    high = np.linspace(5.0, grid[-1], factor * high_intervals + 1)
    return np.concatenate((low, high))


def variants(
    like,  # evaluated CAMB-backed likelihood holding the provider and grids
    ci,  # compiled interface that the likelihood initialized
    read_vector,  # callable returning the full masked native vector
    active,  # retained probe names in raw block order
    gg_cap_source="strict",  # strict cap or the survey's production low-rank cap
    extend_shear_quadrature=False,  # additional reference pairs for ss and ks
):
    """Return one-control projection trials and matched Limber comparisons.

    Every trial starts at the likelihood's pinned settings. The two sides of
    a named Limber pair share doubled radial resolution, doubled exact
    multipole cap and zero early-exit tolerances; they differ only in the
    named probe's Limber flag. The FKEM/SVD pair uses those same settings,
    one exact cap, and differs only in the gg density engine. The project
    may supply its production SVD ceiling for that matched comparison.

    Arguments:
      like          = initialized likelihood at the current CAMB parameter
                      point; use_emulator must be zero and set_cosmo_related
                      must be callable.
      ci            = its native project interface with projection setters.
      read_vector   = callable returning the full masked native prediction.
      active        = names of retained probe blocks, using N for cluster
                      counts.
      gg_cap_source = "strict" or "lowrank" for the matched gg pair's cap.
      extend_shear_quadrature = refine ss and ks through ×32. In a joint
        CMB-lensing and shear vector, also refine ss through ×256.

    Returns:
      OrderedDict mapping descriptive setting labels to copied float64
      full-length masked vectors. Matched pair keys begin with
      ``gg:Limber``, ``gg:non-Limber``, ``gg:FKEM`` or ``gg:SVD`` and
      analogous Limber keys for gs, cc and cg; text after a semicolon lists
      their common numeric settings. ``grid:<control>=<value>`` keys give
      independent x2, x4 and x8 trials and any finer shear references.
      ``ordinary`` is the starting vector.

    Raises:
      ValueError if the point is not CAMB-backed or a setting is invalid.
      AssertionError if a trial changes vector length or restoration fails.

    Side effects: temporarily changes native projection controls and the
    likelihood's P(k,z) grids; refills native power from the current Cobaya
    provider after a grid trial; restores all settings and the start vector.
    No model is built and no file is written.
    """
    if 0 != int(like.use_emulator) or like.provider is None:
        raise ValueError("projection variants require an evaluated CAMB provider")
    if gg_cap_source not in ("strict", "lowrank"):
        raise ValueError(
            f"gg cap source {gg_cap_source!r} must be strict or lowrank"
        )
    if not callable(getattr(like, "set_cosmo_related", None)):
        raise ValueError("projection variants require like.set_cosmo_related")

    active_names = tuple(active)
    if len(set(active_names)) != len(active_names):
        raise ValueError(f"active probe names {active_names} must be unique")
    for name in active_names:
        if name.lower() not in PROBE_FACTORS:
            raise ValueError(f"active probe {name} has no native factor")

    base = {
        "accuracy_boost": float(like.accuracyboost),
        "integration_accuracy": int(like.integration_accuracy),
        "lensing_refinement": int(getattr(like, "lensing_efficiency_refinement", 1)),
        "fastpt_refinement": int(getattr(like, "fastpt_refinement", 1)),
        "nonlimber_boost": float(getattr(like, "nonlimber_accuracyboost", 1.0)),
        "lmax_nonlimber": int(getattr(like, "lmax_nonlimber", 150)),
        "gg_tol": float(getattr(like, "nonlimber_tolerance_gg", 0.002)),
        "gs_tol": float(getattr(like, "nonlimber_tolerance_gs", 0.01)),
        "adopt_gg": int(getattr(like, "adopt_limber_gg", 0)),
        "adopt_gs": int(getattr(like, "adopt_limber_gs", 1)),
        "adopt_cc": int(getattr(like, "cluster_adopt_limber_cc", 0)),
        "adopt_cg": int(getattr(like, "cluster_adopt_limber_cg", 0)),
        "lowrank_flag": int(getattr(like, "nonlimber_lowrank_gg", 0)),
        "lowrank_rank": int(getattr(like, "nonlimber_lowrank_rank", 5)),
        "lowrank_lmax": int(getattr(like, "nonlimber_lowrank_lmax", 150)),
    }
    factors = {}
    for name in PROBE_FACTORS:
        key = f"integration_accuracy_{name}"
        factors[key] = float(getattr(like, key, 1.0))
    base["factors"] = factors
    for key, field in (
        ("lensing_efficiency_refinement", "lensing_refinement"),
        ("fastpt_refinement", "fastpt_refinement"),
    ):
        if not 1 <= base[field] or 8 * base[field] > 16:
            raise ValueError(
                f"{key}={base[field]} cannot be checked against x8 "
                "within the native 1-16 limit"
            )

    redshift_grid = np.asarray(like.z_interp_2D).copy()
    wavenumber_grid = np.asarray(like.log10k_interp_2D).copy()
    redshift_count = int(like.len_z_interp_2D)
    wavenumber_count = int(like.len_log10k_interp_2D)
    original = np.asarray(read_vector(), dtype=float).copy()
    if 1 != original.ndim or not np.isfinite(original).all():
        raise ValueError("starting native vector must be finite and one-dimensional")

    has_cluster_switch = "cc" in active_names or "cg" in active_names
    if has_cluster_switch and not hasattr(ci, "init_cluster_adopt_limber"):
        raise ValueError("active cluster blocks require init_cluster_adopt_limber")

    def apply(state):
        """Apply every tracked native control from one complete state.

        Arguments:
          state = full mapping of global, local and engine controls.

        Returns: None.
        Side effects: changes only native numerical and projection settings.
        """
        ci.init_accuracy_boost(
            accuracy_boost=state["accuracy_boost"],
            integration_accuracy=state["integration_accuracy"],
            **state["factors"],
        )
        ci.init_lensing_efficiency_refinement(
            refinement=state["lensing_refinement"]
        )
        ci.init_fastpt_refinement(refinement=state["fastpt_refinement"])
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=state["nonlimber_boost"])
        ci.init_nonlimber_tolerance(
            gg_tol=state["gg_tol"],
            gs_tol=state["gs_tol"],
        )
        ci.init_lmax_nonlimber(lmax=state["lmax_nonlimber"])
        ci.init_adopt_limber_gg(adopt_limber_gg=state["adopt_gg"])
        ci.init_adopt_limber_gs(adopt_limber_gs=state["adopt_gs"])
        ci.init_lowrank_nonlimber_gg(
            flag=state["lowrank_flag"],
            nrank=state["lowrank_rank"],
            lmax=state["lowrank_lmax"],
        )
        if has_cluster_switch:
            ci.init_cluster_adopt_limber(
                adopt_limber_cc=state["adopt_cc"],
                adopt_limber_cg=state["adopt_cg"],
            )

    def measure(name, edits, z_factor=1, k_factor=1):
        """Measure one trial and verify an exact return to the start vector.

        Arguments:
          name     = diagnostic label including changed numeric settings.
          edits    = subset of native state fields to replace for this trial.
          z_factor = multiplier of each P(k,z) redshift interval.
          k_factor = multiplier of each P(k,z) wavenumber interval.

        Returns: a copied full-length float64 vector for the trial.
        Raises: AssertionError on a shape or restoration mismatch.
        Side effects: changes and restores native state and grid arrays.
        """
        state = dict(base)
        state.update(edits)
        try:
            if z_factor != 1:
                like.z_interp_2D = _refine_redshift_grid(redshift_grid, z_factor)
                like.len_z_interp_2D = len(like.z_interp_2D)
            if k_factor != 1:
                intervals = k_factor * (wavenumber_count - 1)
                like.log10k_interp_2D = np.linspace(
                    wavenumber_grid[0], wavenumber_grid[-1], intervals + 1
                )
                like.len_log10k_interp_2D = len(like.log10k_interp_2D)
            apply(state)
            if z_factor != 1 or k_factor != 1:
                like.set_cosmo_related()
            value = np.asarray(read_vector(), dtype=float).copy()
            if value.shape != original.shape or not np.isfinite(value).all():
                raise AssertionError(
                    f"{name}: vector shape {value.shape} and finiteness must "
                    f"match the starting {original.shape}"
                )
        finally:
            like.z_interp_2D = redshift_grid
            like.log10k_interp_2D = wavenumber_grid
            like.len_z_interp_2D = redshift_count
            like.len_log10k_interp_2D = wavenumber_count
            apply(base)
            if z_factor != 1 or k_factor != 1:
                like.set_cosmo_related()
            restored = np.asarray(read_vector(), dtype=float)
            if not np.array_equal(restored, original):
                raise AssertionError(f"{name}: starting vector was not restored")
        return value

    apply(base)
    if not np.array_equal(np.asarray(read_vector(), dtype=float), original):
        raise AssertionError(
            "pinned native controls do not reproduce the starting vector"
        )
    results = OrderedDict()
    results["ordinary"] = original

    for name in active_names:
        key = f"integration_accuracy_{name.lower()}"
        trial_factors = dict(factors)
        trial_factors[key] *= 2.0
        label = f"{key}={trial_factors[key]:g}"
        results[label] = measure(label, {"factors": trial_factors})
        results[f"grid:{key}={trial_factors[key]:.17g}"] = results[label]
        levels = STANDARD_GRID
        if extend_shear_quadrature:
            if name == "ss":
                levels = JOINT_SHEAR_GRID if "ks" in active_names else SHEAR_GRID
            elif name == "ks":
                levels = SHEAR_GRID
        for multiplier in levels[1:]:
            trial_factors = dict(factors)
            trial_factors[key] *= multiplier
            grid_label = f"grid:{key}={trial_factors[key]:.17g}"
            results[grid_label] = measure(grid_label, {"factors": trial_factors})

    joint_factors = dict(factors)
    joint_values = []
    for name in active_names:
        key = f"integration_accuracy_{name.lower()}"
        joint_factors[key] *= 2.0
        joint_values.append(f"{name}={joint_factors[key]:g}")
    joint_label = "joint integration factors " + ",".join(joint_values)
    results[joint_label] = measure(joint_label, {"factors": joint_factors})

    z_factor = 2 * int(getattr(like, "pk_z_refinement", 1))
    z_label = f"pk_z_refinement={z_factor}"
    results[z_label] = measure(z_label, {}, z_factor=2)
    results[f"grid:{z_label}"] = results[z_label]
    for multiplier in (4, 8):
        grid_label = f"grid:pk_z_refinement={multiplier * z_factor // 2}"
        results[grid_label] = measure(grid_label, {}, z_factor=multiplier)
    k_factor = 2 * int(getattr(like, "pk_k_refinement", 1))
    k_label = f"pk_k_refinement={k_factor}"
    results[k_label] = measure(k_label, {}, k_factor=2)
    results[f"grid:{k_label}"] = results[k_label]
    for multiplier in (4, 8):
        grid_label = f"grid:pk_k_refinement={multiplier * k_factor // 2}"
        results[grid_label] = measure(grid_label, {}, k_factor=multiplier)

    for name, field in (
        ("lensing_efficiency_refinement", "lensing_refinement"),
        ("fastpt_refinement", "fastpt_refinement"),
    ):
        raised = 2 * base[field]
        label = f"{name}={raised}"
        results[label] = measure(label, {field: raised})
        results[f"grid:{label}"] = results[label]
        for multiplier in (4, 8):
            grid_label = f"grid:{name}={multiplier * base[field]}"
            results[grid_label] = measure(grid_label, {field: multiplier * base[field]})

    strict_boost = 2.0 * base["nonlimber_boost"]
    strict_lmax = 2 * base["lmax_nonlimber"]
    label = f"nonlimber_accuracyboost={strict_boost:g}"
    results[label] = measure(label, {"nonlimber_boost": strict_boost})
    label = "nonlimber_tolerance_gg=0; nonlimber_tolerance_gs=0"
    results[label] = measure(label, {"gg_tol": 0.0, "gs_tol": 0.0})
    label = f"lmax_nonlimber={strict_lmax}"
    results[label] = measure(label, {"lmax_nonlimber": strict_lmax})

    # The strict pairs change exactly one engine switch, with every other
    # accuracy control shared. The low-rank density engine exists only for gg.
    strict = {
        "nonlimber_boost": strict_boost,
        "lmax_nonlimber": strict_lmax,
        "gg_tol": 0.0,
        "gs_tol": 0.0,
        "lowrank_flag": 0,
    }
    for probe in LIMBER_PROBES:
        if probe not in active_names:
            continue
        field = f"adopt_{probe}"
        opposite = 1 - base[field]
        label = f"adopt_limber_{probe}={opposite}"
        if probe in ("cc", "cg"):
            label = f"cluster_{label}"
        results[label] = measure(label, {field: opposite})

        suffix = (
            f"; lmax_nonlimber={strict_lmax}"
            f"; nonlimber_accuracyboost={strict_boost:g}; tolerances=0,0"
        )
        for engine, flag in (("Limber", 1), ("non-Limber", 0)):
            pair_label = f"{probe}:{engine}{suffix}"
            state = dict(strict)
            state[field] = flag
            results[pair_label] = measure(pair_label, state)

    if "gg" in active_names and 0 == int(getattr(like, "include_HOD_GX", 0)):
        pair_lmax = strict_lmax
        if "lowrank" == gg_cap_source:
            pair_lmax = base["lowrank_lmax"]
        suffix = (
            f"; lmax_nonlimber={pair_lmax}"
            f"; nonlimber_accuracyboost={strict_boost:g}"
            f"; tolerances=0,0; rank={base['lowrank_rank']}"
        )
        for engine, flag in (("FKEM", 0), ("SVD", 1)):
            pair_label = f"gg:{engine}{suffix}"
            state = dict(strict)
            state["lmax_nonlimber"] = pair_lmax
            state["lowrank_flag"] = flag
            state["lowrank_lmax"] = pair_lmax
            state["adopt_gg"] = 0
            results[pair_label] = measure(pair_label, state)

    return results
