"""Check which observed data-vector block a local integration control changes.

A probe block contains one observable, such as galaxy clustering or cluster
counts. Native size functions report the raw blocks, including rows removed by
the scale-cut mask. Native prediction functions return that same raw length
with removed rows set to zero. A retained row is one whose mask entry is one.

This module accepts native read functions from an initialized project model.
It raises one probe's quadrature multiplier at a time, checks that no other
observable changes, and restores the starting settings after every trial.
It performs no model initialization and writes no files.
"""

import numpy as np


# The six slots come from compute_data_vector_Mx2pt_N_sizes<0,6>.
CMB_BLOCKS = ("ss", "gs", "gg", "gk", "ks", "kk")

# The three slots come from compute_data_vector_Mx2pt_N_sizes<0,3>.
OPTICAL_BLOCKS = ("ss", "gs", "gg")

# The seven slots come from compute_data_vector_cluster_sizes().
CLUSTER_BLOCKS = ("ss", "gs", "gg", "cg", "N", "cc", "cs")

def _read_masked_vector(
    read_vector,  # native function returning the full masked prediction
    mask,  # one 0/1 flag per raw data-vector row
):
    """Read one native vector and check its raw and retained layouts.

    The native likelihood fills removed rows with zeros. Checking them on
    every trial catches a prediction whose changed shape or stale mask could
    otherwise make a block comparison look plausible.

    Arguments:
      read_vector = callable returning one full-length masked prediction.
      mask        = one-dimensional integer array of 0/1 flags, raw row order.

    Returns:
      A copied float64 array of raw length, with removed rows zero.

    Raises:
      AssertionError if length, finiteness or masked zeros disagree.

    Side effects: calls the native prediction function; writes no files.
    """
    vector = np.asarray(read_vector(), dtype=float).copy()
    if 1 != vector.ndim or len(mask) != len(vector):
        raise AssertionError(
            f"native vector shape {vector.shape} does not match raw mask "
            f"length {len(mask)}; check the selected size and mask getters"
        )
    if not np.isfinite(vector).all():
        raise AssertionError("native vector has nonfinite rows; check the model point")
    if np.any(vector[0 == mask] != 0.0):
        raise AssertionError(
            "native vector has nonzero masked rows; use the masked native getter"
        )
    return vector


def check_block_sensitivity(
    *,
    block_names,  # raw block names, in native data-vector order
    expected_active,  # blocks required to have at least one retained row
    read_sizes,  # native function returning raw block lengths
    read_mask,  # native function returning full-length 0/1 mask
    configure_factors,  # callback accepting every block's multiplier
    read_vector,  # native function returning full-length masked prediction
    read_starts=None,  # native function returning raw block starts, if present
    base_factors=None,  # current positive factor for each block, or None for ones
    factor=2.0,  # ratio of trial multiplier to its starting value
):
    """Measure each active block's response to its own quadrature control.

    The caller must first evaluate a fully initialized Cobaya model so the
    native theory inputs and mask are live. ``configure_factors`` must call
    the native accuracy setter with fixed global controls and the complete
    factor mapping supplied here. The helper reads the raw layout before
    changing settings, then compares each trial with the same baseline.
    A zero changed-row count means the probe was numerically insensitive at
    this point and factor; it is reported rather than rejected. Any change
    outside the selected raw block is a failure.

    Arguments:
      block_names       = unique probe names in raw native block order.
      expected_active   = probe names that must have retained mask rows.
      base_factors      = optional mapping of every probe to its current
                          factor.

      read_sizes        = callable returning one integer length per raw block.
      read_mask         = callable returning one binary flag per raw row.
      configure_factors = callable taking {probe name: positive factor} and
                          restoring all fixed global accuracy controls on
                          every call.
      read_vector       = callable returning the full native masked vector.
      read_starts       = optional callable returning each raw block's start
                          row.

      factor            = finite multiplier greater than one for each
                          single-probe trial.

    Returns:
      A dictionary from each active probe name to the number of changed
      retained rows. Counts of zero indicate no measurable response.

    Raises:
      ValueError if controls or block names are inconsistent.
      AssertionError if the raw layout, retained layout, native vector, a
        probe's isolation, or a setting round trip fails.

    Side effects: temporarily changes native accuracy settings and computes
    predictions; restores base factors in a finally block; writes no files.
    """
    names = tuple(block_names)
    active = tuple(expected_active)
    if not names or len(set(names)) != len(names):
        raise ValueError(f"block names {names} must be nonempty and unique")
    if len(set(active)) != len(active) or not set(active).issubset(names):
        raise ValueError(f"active blocks {active} must be unique names in {names}")
    if not np.isfinite(factor) or factor <= 1.0:
        raise ValueError(f"trial factor {factor} must be finite and greater than one")

    if base_factors is None:
        base = dict.fromkeys(names, 1.0)
    else:
        base = dict(base_factors)
        if set(base) != set(names):
            raise ValueError(f"base factor keys {tuple(base)} must equal {names}")
    for name in names:
        value = base[name]
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"base factor {name}={value} must be finite and positive")

    sizes = np.asarray(read_sizes())
    if 1 != sizes.ndim or len(names) != len(sizes):
        raise AssertionError(
            f"native block sizes {sizes.shape} must have {len(names)} entries"
        )
    if not np.issubdtype(sizes.dtype, np.integer) or np.any(sizes <= 0):
        raise AssertionError(f"native block sizes {sizes} must be positive integers")
    starts = np.zeros(len(names), dtype=int)
    if len(names) > 1:
        starts[1:] = np.cumsum(sizes[:-1])
    if read_starts is not None:
        native_starts = np.asarray(read_starts())
        if not np.array_equal(native_starts, starts):
            raise AssertionError(
                f"native starts {native_starts} must equal cumulative sizes {starts}"
            )

    mask = np.asarray(read_mask())
    if 1 != mask.ndim or int(np.sum(sizes)) != len(mask):
        raise AssertionError(
            f"raw block total {int(np.sum(sizes))} must equal mask length "
            f"{len(mask)}"
        )
    if not np.all((0 == mask) | (1 == mask)):
        raise AssertionError("native mask must contain only 0 and 1 flags")

    retained = {}
    for index, name in enumerate(names):
        start = int(starts[index])
        end = start + int(sizes[index])
        retained[name] = int(np.count_nonzero(mask[start:end]))
        if name in active and 0 == retained[name]:
            raise AssertionError(f"active block {name} has no retained rows")
        if name not in active and 0 != retained[name]:
            raise AssertionError(
                f"inactive block {name} has {retained[name]} retained rows"
            )

    counts = {}
    try:
        configure_factors(dict(base))
        baseline = _read_masked_vector(read_vector=read_vector, mask=mask)
        for index, name in enumerate(names):
            if name not in active:
                continue
            trial = dict(base)
            trial[name] *= factor
            configure_factors(trial)
            changed = _read_masked_vector(read_vector=read_vector, mask=mask)
            start = int(starts[index])
            end = start + int(sizes[index])
            if not np.array_equal(changed[:start], baseline[:start]):
                raise AssertionError(f"{name} multiplier changed an earlier block")
            if not np.array_equal(changed[end:], baseline[end:]):
                raise AssertionError(f"{name} multiplier changed a later block")
            changed_rows = changed[start:end] != baseline[start:end]
            counts[name] = int(np.count_nonzero(changed_rows))
            configure_factors(dict(base))
            restored = _read_masked_vector(read_vector=read_vector, mask=mask)
            if not np.array_equal(restored, baseline):
                raise AssertionError(f"{name} multiplier round trip changed the baseline")
    finally:
        configure_factors(dict(base))
    return counts


def check_blocks(
    like,  # initialized survey likelihood at the evaluated point
    ci,  # compiled interface used by that likelihood
    read_vector,  # callable returning the native full masked prediction
    block_names,  # raw block names in native order, supplied by the project
    expected_active,  # blocks with retained rows in this survey case
):
    """Check one supplied survey case with its actual native layout.

    The source vector is read before changing controls and checked again
    after restoration. This catches a callback that restores factor values
    but leaves another native cache at a different prediction.

    Arguments:
      like            = initialized likelihood with pinned global and local
                        controls.
      ci              = compiled project interface with native size, mask and
                        setters.
      read_vector     = callable returning a full raw-length masked vector.
      block_names     = ordered raw probe names supplied by the project test.
      expected_active = names whose blocks retain measured rows.

    Returns:
      A mapping from active probe name to changed retained-row count.

    Raises:
      ValueError for an inconsistent block declaration.
      AssertionError for invalid native layout, cross-block response, or
        failure to restore the original prediction.

    Side effects: temporarily changes native integration multipliers and
    recomputes predictions; restores their starting values; writes no files.
    """
    names = tuple(block_names)
    active = tuple(expected_active)
    base = {}
    for name in names:
        key = f"integration_accuracy_{name.lower()}"
        base[name] = float(getattr(like, key))

    def configure_factors(factors):
        """Pass all trial probe factors with the fixed global settings.

        Arguments:
          factors = mapping from every raw block name to its trial factor.

        Returns: None.
        Side effects: changes native quadrature controls only.
        """
        native_factors = {}
        for name in names:
            key = f"integration_accuracy_{name.lower()}"
            native_factors[key] = factors[name]
        ci.init_accuracy_boost(
            accuracy_boost=float(like.accuracyboost),
            integration_accuracy=int(like.integration_accuracy),
            **native_factors,
        )

    starts = None
    if CLUSTER_BLOCKS == names:
        sizes = ci.compute_data_vector_cluster_sizes
        starts = ci.compute_data_vector_cluster_starts
        mask = ci.get_mask_cluster
    else:
        sizes = ci.compute_data_vector_3x2pt_real_sizes
        mask = ci.get_mask

    original = np.asarray(read_vector(), dtype=float).copy()
    try:
        counts = check_block_sensitivity(
            block_names=names,
            expected_active=active,
            read_sizes=sizes,
            read_starts=starts,
            read_mask=mask,
            configure_factors=configure_factors,
            read_vector=read_vector,
            base_factors=base,
        )
    finally:
        restored = np.asarray(read_vector(), dtype=float)
        if not np.array_equal(restored, original):
            raise AssertionError(
                "survey block check did not restore its original native vector"
            )
    return counts
