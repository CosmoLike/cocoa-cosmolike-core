"""Estimate dominant CosmoLike C projection allocations from resolved controls.

The result separates arrays retained between model evaluations from scratch
arrays used by one projection call. Values are allocated bytes, including the
64-byte row padding and pointer tables of the core's malloc*d functions.
Several projections run in sequence, so callers add retained arrays to the
largest scratch entry. This is an allocation guide, not a process RSS bound:
CAMB, Python, FFTW, power tables, and allocator behavior are outside it.
"""

from math import ceil, isfinite, log2

from .native_integration import (
    NATIVE_CLUSTERING_NODES,
    NATIVE_GGL_NODES,
    NATIVE_SHEAR_NODES,
)


def _aligned(size):
    """Round a byte count to the C allocator's 64-byte boundary.

    Arguments:
      size = unpadded byte count, nonnegative integer.

    Returns:
      Integer byte count, aligned to 64 bytes.
    """
    return max(64, 64 * ceil(size / 64))


def _array_bytes(*shape):
    """Count a malloc2d/3d/4d double block, including its pointer tables.

    Arguments:
      shape = the two to four logical extents, outermost first.

    Returns:
      Integer allocated bytes for one C block.
    """
    pointer_tables = 0
    rows = 1
    for extent in shape[:-1]:
        rows *= extent
        pointer_tables += _aligned(rows * 8)
    data = rows * _aligned(shape[-1] * 8)
    return pointer_tables + data


def _positive(
    native,  # resolved likelihood settings
    key,  # numerical control name
):
    """Read a required positive numerical control without substituting a default.

    Arguments:
      native = fully resolved CosmoLike control dictionary.
      key    = required numerical control name.

    Returns:
      Finite positive float.

    Raises:
      ValueError when the control is missing or outside its valid range.
    """
    if key not in native:
        raise ValueError(f"Missing resolved {key}; resolve the likelihood options first")
    value = native[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} = {value!r}; provide a positive finite number")
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{key} = {value!r}; provide a positive finite number")
    return float(value)


def _quadrature_nodes(
    native,  # resolved likelihood settings
    block,  # spectrum key
    panels,  # number of radial intervals for a lens bin
):
    """Count the per-bin nodes of one Limber integral, including lens panels.

    Arguments:
      native = fully resolved CosmoLike control dictionary.
      block  = one probe name: ss, gs, gg, gk, or ks.
      panels = maximum lens panels, one or two.

    Returns:
      Integer node count of the largest bin.
    """
    level = abs(int(native["integration_accuracy"]))
    if "gg" == block:
        base = NATIVE_CLUSTERING_NODES
    elif "ss" == block:
        base = NATIVE_SHEAR_NODES
    else:
        base = NATIVE_GGL_NODES
    rule = base[min(level, len(base) - 1)]
    factor = _positive(native=native, key="integration_accuracy_" + block)
    nodes = ceil(rule * factor)
    if block in ("gs", "gg", "gk"):
        nodes *= panels
    return nodes


def _batch_size(
    cap,  # first multipole outside the non-Limber run
    centers,  # Fourier band centers, or None for real space
):
    """Count the integer multipoles sent to the batched Limber calculation.

    In real space the call covers the entire range. C_gs_tomo_ells and
    C_gg_tomo_ells need only the integers on either side of each eligible
    Fourier band center. The retained FFTLog arrays still use the full cap.
    """
    if centers is None:
        return cap
    needed = set()
    for ell in centers:
        if 2 <= ell < cap - 1:
            needed.add(int(ell))
            needed.add(int(ell) + 1)
    return len(needed)


def estimate(
    native,           # fully resolved numerical controls of one trial
    active,           # tuple of probe keys, such as ("ss", "gs", "gg")
    nlens,            # number of lens tomographic bins
    nsource,          # number of source tomographic bins
    nonlinear_bias,   # whether any lens bin has nonzero b2
    panels=2,         # maximum lens quadrature panels: one or two
    centers=None,     # log-spaced Fourier band centers, None for real space
):
    """Estimate the largest named C arrays of one native projection trial.

    The non-Limber cores retain full-cap transform arrays. Their paired
    Limber call in real space batches every integer below the cap and can use
    far more scratch than the ordinary interpolation-table fill. The table
    fill uses the C baseline of 512 dense and 192 coarse multipoles, each
    scaled by accuracyboost. Lens quadrature may split into two panels when
    magnification extends past a lens bin's density support; the default is
    the conservative maximum. Each scratch entry is a separate call peak.

    Arguments:
      native         = resolved CosmoLike controls, including per-probe levels.
      active         = tuple of probe keys in the data vector.
      nlens          = lens-bin count, positive when a lens probe is active.
      nsource        = source-bin count, positive for a source probe.
      nonlinear_bias = true if any lens bin has nonzero b2.
      panels         = maximum lens panels, either 1 or 2.
      centers        = Fourier band centers for direct calls, if applicable.

    Returns:
      Dictionary with persistent and scratch byte dictionaries and notes.

    Raises:
      ValueError when a required control or dimension is invalid.
    """
    if not isinstance(native, dict):
        raise ValueError("native must be a resolved control dictionary")
    if not isinstance(active, tuple) or not all(isinstance(key, str) for key in active):
        raise ValueError("active must be a tuple of probe names")
    for name, count in (("nlens", nlens), ("nsource", nsource)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} = {count!r}; provide a nonnegative integer")
    if isinstance(panels, bool) or panels not in (1, 2):
        raise ValueError(f"panels = {panels!r}; use 1 or 2")
    if not isinstance(nonlinear_bias, bool):
        raise ValueError("nonlinear_bias must be a bool from the resolved model")

    lens_blocks = ("gs", "gg", "gk")
    source_blocks = ("ss", "gs", "ks")
    if 0 == nlens and any(key in lens_blocks for key in active):
        raise ValueError("A lens probe is active with nlens = 0; resolve the bin count")
    if 0 == nsource and any(key in source_blocks for key in active):
        raise ValueError(
            "A source probe is active with nsource = 0; resolve the bin count"
        )
    for block in ("gg", "gs"):
        if block in active:
            key = "adopt_limber_" + block
            if native.get(key) not in (0, 1):
                raise ValueError(f"{key} = {native.get(key)!r}; resolve a 0 or 1 flag")

    boost = _positive(native=native, key="accuracyboost")
    level = native.get("integration_accuracy")
    if isinstance(level, bool) or not isinstance(level, int) or level < 0:
        raise ValueError(
            f"integration_accuracy = {level!r}; provide a nonnegative integer"
        )
    dense_ell = ceil(512 * boost)
    coarse_ell = ceil(192 * boost)
    if centers is not None:
        if not len(centers):
            raise ValueError("The Fourier calculation requires at least one band")
        dense_ell = len(centers)
        coarse_ell = len(centers)
    persistent = {}
    scratch = {}
    notes = []
    if centers is not None:
        notes.append("Fourier FFTLog reserves the full cap but may touch fewer rows.")

    # g_tomo and g_lens retain their fine trapezoid samples across calls.
    # The global boost refines the 255 baseline intervals by a power of two.
    refinement = _positive(native=native, key="lensing_efficiency_refinement")
    if int(refinement) != refinement:
        raise ValueError("lensing_efficiency_refinement must be an integer")
    if boost > 1:
        table_multiplier = min(2 ** ceil(log2(boost)), 16)
        table_intervals = 255 * table_multiplier * int(refinement)
    else:
        table_intervals = (ceil(256 * boost) - 1) * int(refinement)
    fine_intervals = 60 * (1 + level) * table_intervals
    fine_nodes = fine_intervals + 1
    if any(key in source_blocks for key in active):
        persistent["source_lensing_trapezoids"] = 2 * _array_bytes(
            nsource, fine_nodes,
        )
    if any(key in lens_blocks for key in active):
        persistent["lens_lensing_trapezoids"] = 2 * _array_bytes(
            nlens, fine_nodes,
        )

    if any(key in ("gg", "gs") for key in active):
        nl_boost = _positive(native=native, key="nonlimber_accuracyboost")
        factor = boost * nl_boost
        if factor > 1:
            multiplier = 2 ** ceil(log2(factor))
            nchi = 511 * multiplier + 1
        else:
            nchi = ceil(512 * factor)
        cap = native.get("lmax_nonlimber")
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 32:
            raise ValueError(f"lmax_nonlimber = {cap!r}; provide an integer >= 32")
    else:
        nchi = 0
        cap = 0

    if "gg" in active:
        nodes = _quadrature_nodes(native=native, block="gg", panels=panels)
        scratch["gg_limber_table"] = _array_bytes(3, nlens, dense_ell, nodes)
        if nonlinear_bias:
            scratch["gg_limber_table"] += _array_bytes(
                6, nlens, dense_ell, nodes,
            )
        if 0 == native.get("adopt_limber_gg"):
            lowrank = native.get("nonlimber_lowrank_gg")
            if lowrank not in (0, 1):
                raise ValueError("Resolve nonlimber_lowrank_gg to 0 or 1")
            gg_cap = cap
            if 1 == lowrank:
                gg_cap = native.get("nonlimber_lowrank_lmax")
                rank = native.get("nonlimber_lowrank_rank")
                if isinstance(gg_cap, bool) or not isinstance(gg_cap, int) or gg_cap < 32:
                    raise ValueError("Resolve nonlimber_lowrank_lmax to an integer >= 32")
                if (isinstance(rank, bool) or not isinstance(rank, int)
                        or not 1 <= rank <= 16):
                    raise ValueError("Resolve nonlimber_lowrank_rank to an integer 1..16")
            batch = _batch_size(cap=gg_cap, centers=centers)
            if batch and lowrank:
                # Add two optional velocity rows per bin: an upper count when
                # nonlinear Kaiser is off. The shared y grid has one copy.
                rows = nlens * (rank + 3)
                persistent["gg_lowrank_pools_upper"] = (
                    _array_bytes(gg_cap, nchi)
                    + _array_bytes(rows, 3, 16, nchi)
                    + 2 * _array_bytes(nlens, 16, nchi)
                )
                scratch["gg_lowrank_limber_batch"] = _array_bytes(
                    4, nlens, batch, nodes,
                )
                if nonlinear_bias:
                    scratch["gg_lowrank_limber_batch"] += _array_bytes(
                        7, nlens, batch, nodes,
                    )
                notes.append(
                    "The SVD pools include optional velocity rows. "
                    "SVD factors, cross-pair arrays and FFTW work are excluded."
                )
            elif batch:
                persistent["gg_fkem_full_cap"] = (
                    _array_bytes(nlens, cap, nchi)
                    + _array_bytes(nlens, 3, cap, nchi)
                    + _array_bytes(nlens, cap, nchi)
                )
                scratch["gg_nonlimber_limber_batch"] = _array_bytes(
                    4, nlens, batch, nodes,
                )
                if nonlinear_bias:
                    scratch["gg_nonlimber_limber_batch"] += _array_bytes(
                        6, nlens, batch, nodes,
                    )

    if "gs" in active:
        nodes = _quadrature_nodes(native=native, block="gs", panels=panels)
        scratch["gs_limber_table"] = _array_bytes(10, nlens, coarse_ell, nodes)
        batch = _batch_size(cap=cap, centers=centers)
        if 0 == native.get("adopt_limber_gs") and batch:
            persistent["gs_fkem_full_cap"] = (
                _array_bytes(nlens + nsource, cap, nchi)
                + _array_bytes(nlens + nsource, 3, cap, nchi)
            )
            scratch["gs_nonlimber_limber_batch"] = _array_bytes(
                10, nlens, batch, nodes,
            )

    if "ss" in active:
        nodes = _quadrature_nodes(native=native, block="ss", panels=1)
        scratch["ss_limber_table"] = _array_bytes(11, coarse_ell, nodes)
    if "gk" in active:
        nodes = _quadrature_nodes(native=native, block="gk", panels=panels)
        scratch["gk_limber_table"] = _array_bytes(3, nlens, coarse_ell, nodes)
    if "ks" in active:
        nodes = _quadrature_nodes(native=native, block="ks", panels=1)
        scratch["ks_limber_table"] = _array_bytes(nsource, coarse_ell, nodes)

    unknown = sorted(set(active) - {"ss", "gs", "gg", "gk", "ks"})
    if unknown:
        notes.append("Probe blocks not modeled: " + ", ".join(unknown))
    return {"persistent": persistent, "scratch": scratch, "notes": notes}
