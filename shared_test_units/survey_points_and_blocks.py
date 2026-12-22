r"""Check observable blocks, projection grids and joint survey point draws.

How to read this file
---------------------
Read block_layout and check_blocks to understand raw data-vector rows,
scale-cut masks and which observable changes when one integration control
is raised. breakdown assigns the full covariance-weighted prediction
distance to diagonal block terms and signed cross terms. variants makes
one-at-a-time native and projection-engine trials, restoring the starting
setting after each. draw_joint_points samples all varying cosmology and
nuisance coordinates together from the bounded Fisher region and the prior.
The later Fisher helpers build that case's reference; grid_scores and
choose_grids check each grid control against the accuracy limit;
run_native_post checks a
broader postprocessing choice at fixed CAMB settings.

A block is one observable's consecutive raw rows. The scale-cut mask marks
retained rows; excluded rows remain present but zero in the native vector.
For error vector d and inverse covariance C^-1, Delta chi^2 = d^T C^-1 d.
Cross-block terms can be negative, so scoring each block in isolation does
not recover the full distance. A Fisher covariance is a local approximation
to the joint uncertainty in the sampled parameters.

From Cocoa/ with its test environment active, study grid distances with:
  S=external_modules/code/cosmolike_core/shared_test_units
  python -B "$S/worker_process.py" -m pytest -o addopts= \
    -p no:cacheprovider -q -k grid_distances \
    "$S/tests/test_survey_pipeline.py"
"""

from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
import importlib
import json
from pathlib import Path

import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.prior import Prior
from cobaya.yaml import yaml_dump, yaml_load_file

from .common import (
    CAMB_ANGULAR_FINE,
    FOCUSED_INNER,
    FOCUSED_SHELL,
    CHI2_TOLERANCE,
    draw_focused_rows,
    check_focused_groups,
    make_model,
)
from . import common, fisher
from .emulator import _fisher_derivative_mode


# Check which observed data-vector block a local integration control changes.
#
# A probe block contains one observable, such as galaxy clustering or cluster
# counts. Native size functions report the raw blocks, including rows removed by
# the scale-cut mask. Native prediction functions return that same raw length
# with removed rows set to zero. A retained row is one whose mask entry is one.
#
# This module accepts native read functions from an initialized project model.
# It raises one probe's quadrature multiplier at a time, checks that no other
# observable changes, and restores the starting settings after every trial.
# It performs no model initialization and writes no files.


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
    every trial catches a prediction whose changed shape or out-of-date
    mask could otherwise make a block comparison look plausible.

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


def layout_getters(
    ci,  # compiled interface of the current likelihood
    names,  # names of the raw observable blocks
):
    """Return the size, optional start and mask getters for one vector."""
    starts = None
    if CLUSTER_BLOCKS == names:
        sizes = ci.compute_data_vector_cluster_sizes
        starts = ci.compute_data_vector_cluster_starts
        mask = ci.get_mask_cluster
    else:
        sizes = ci.compute_data_vector_3x2pt_real_sizes
        mask = ci.get_mask
    return sizes, starts, mask


def block_layout(
    names,  # all raw blocks in native order
    active,  # blocks expected to have retained rows
    read_sizes,  # native size getter
    read_starts,  # native start getter or None
    mask,  # one binary flag per raw row
):
    """Validate the raw vector and return active [start, stop) slices and counts."""
    # Raw block boundaries must partition the mask exactly before any response is scored.
    if not names or len(set(names)) != len(names):
        raise ValueError(f"block names {names} must be nonempty and unique")
    if len(set(active)) != len(active) or not set(active).issubset(names):
        raise ValueError(f"active blocks {active} must be unique names in {names}")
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
    # Native offsets must agree with cumulative lengths or block attribution is wrong.
    if read_starts is not None:
        native_starts = np.asarray(read_starts())
        if not np.array_equal(native_starts, starts):
            raise AssertionError(
                f"native starts {native_starts} must equal cumulative sizes {starts}"
            )

    mask = np.asarray(mask)
    if 1 != mask.ndim or int(np.sum(sizes)) != len(mask):
        raise AssertionError(
            f"raw block total {int(np.sum(sizes))} must equal mask length "
            f"{len(mask)}"
        )
    if not np.all((0 == mask) | (1 == mask)):
        raise AssertionError("native mask must contain only 0 and 1 flags")

    layout = {}
    for index, name in enumerate(names):
        start = int(starts[index])
        end = start + int(sizes[index])
        retained = int(np.count_nonzero(mask[start:end]))
        if name in active and 0 == retained:
            raise AssertionError(f"active block {name} has no retained rows")
        if name not in active and 0 != retained:
            raise AssertionError(
                f"inactive block {name} has {retained} retained rows"
            )

        if retained:
            layout[name] = (start, end, retained)
    return layout


def changed_rows(
    baseline,  # starting prediction or the matched comparison arm
    trial,  # prediction after changing one control
    bounds,  # raw start, stop and retained count for this control
    label,  # name of this comparison
):
    """Count the affected rows and reject a change in any other block."""
    start, end, _ = bounds
    if not np.array_equal(trial[:start], baseline[:start]):
        raise AssertionError(f"{label} changed an earlier block")
    if not np.array_equal(trial[end:], baseline[end:]):
        raise AssertionError(f"{label} changed a later block")
    return int(np.count_nonzero(trial[start:end] != baseline[start:end]))


def projection_responses(
    vectors,  # ordinary and refined predictions already computed by variants()
    layout,  # active native slices of this survey
    mask,  # one flag per raw row
    compare_svd=True,  # the density-only comparison is unavailable with HOD
):
    """Check isolation on every existing quadrature trial and matched engine pair.

    A fully converged control can change zero rows. The count for each setting
    is kept for every point, including zeros. A change outside its observable
    or on a removed row always fails.
    """

    # A grid change is valid only within its own retained observable rows.
    mask = np.asarray(mask)
    if mask.ndim != 1 or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("projection mask must be a one-dimensional array of 0/1 flags")
    if "ordinary" not in vectors:
        raise ValueError("projection vectors need an ordinary baseline")
    controls = {}
    for name in layout:
        controls["grid:integration_accuracy_" + name.lower()] = name
    counts = {}
    # Every trial must preserve zeroed scale-cut rows before response isolation.
    for label, trial in vectors.items():
        if (trial.shape != mask.shape or not np.isfinite(trial).all()
                or np.any(trial[mask == 0] != 0)):
            raise AssertionError(f"{label}: invalid masked prediction")
        key = label.split("=", 1)[0]
        if key in controls:
            name = controls[key]
            counts[label] = changed_rows(
                baseline=vectors["ordinary"],
                trial=trial,
                bounds=layout[name],
                label=label,
            )
    for key in controls:
        tested = [label for label in counts if label.startswith(key + "=")]
        grid_levels(key.removeprefix("grid:"), len(tested))

    pairs = []
    for name in LIMBER_PROBES:
        if name in layout:
            pairs.append((name, "Limber", "non-Limber"))
    if compare_svd and "gg" in layout:
        pairs.append(("gg", "SVD", "FKEM"))
    for name, engine, reference in pairs:
        prefix = f"{name}:{engine};"
        labels = [key for key in vectors if key.startswith(prefix)]
        if 1 != len(labels):
            raise ValueError(f"Expected one {prefix} trial, found {len(labels)}")
        label = labels[0]
        other = label.replace(prefix, f"{name}:{reference};", 1)
        if other not in vectors:
            raise ValueError(f"{label}: missing matched {other} prediction")
        counts[label] = changed_rows(
            baseline=vectors[other],
            trial=vectors[label],
            bounds=layout[name],
            label=label,
        )
    return counts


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
    # Compare each multiplier with one common baseline to expose cross-block leakage.
    names = tuple(block_names)
    active = tuple(expected_active)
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

    mask = np.asarray(read_mask())
    layout = block_layout(
        names=names,
        active=active,
        read_sizes=read_sizes,
        read_starts=read_starts,
        mask=mask,
    )
    counts = {}
    try:
        configure_factors(dict(base))
        baseline = _read_masked_vector(read_vector=read_vector, mask=mask)
        for name in layout:
            trial = dict(base)
            trial[name] *= factor
            configure_factors(trial)
            changed = _read_masked_vector(read_vector=read_vector, mask=mask)
            counts[name] = changed_rows(
                baseline=baseline,
                trial=changed,
                bounds=layout[name],
                label=f"{name} multiplier",
            )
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
    # Preserve the original native prediction while temporarily raising block controls.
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

    sizes, starts, mask = layout_getters(ci=ci, names=names)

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


# Split survey prediction distances among active data-vector blocks.
#
# Each full masked vector retains the native block positions. A diagonal term
# uses the corresponding block of the full precision matrix; a signed cross
# term uses the precision between two blocks. Their sum is the joint distance.


def breakdown(
    rows,  # setting -> matched rows with full masked vectors
    target,  # setting name used as the refined prediction
    precision,  # full masked inverse covariance, shape [n_data, n_data]
    totals,  # setting -> existing joint distances, except target
    focused_count,  # number of initial points in the focused group
):
    """Return diagonal and signed cross terms at every matched point.

    Arguments:
      rows          = setting -> point rows; each row has a one-dimensional
                      masked vector, and fresh rows carry block_layout.
      target        = name of the refined setting in rows.
      precision     = full masked inverse covariance [n_data, n_data].
      totals        = setting -> existing joint distances [n_points].
      focused_count = number of first points in the focused sample.

    Returns:
      JSON-compatible mapping with layout (native start, stop, retained
      count), group_sizes, and points. Each point has one-based point, group,
      and settings; each setting has diagonal, cross, and total distances.

    Raises:
      ValueError for missing or inconsistent rows, layout, precision, or
      scores. No vectors or precision entries are changed.
    """
    if not isinstance(rows, dict) or target not in rows or len(rows) < 2:
        raise ValueError("Rows must contain the target and another setting; supply both.")
    if not isinstance(totals, dict) or set(totals) != set(rows) - {target}:
        found = set(totals) if isinstance(totals, dict) else type(totals)
        raise ValueError("Totals must name every setting except the target; "
                         f"found {found}.")
    point_count = len(rows[target])
    if (point_count < 2 or not isinstance(focused_count, int)
            or not 0 < focused_count < point_count):
        raise ValueError(f"Focused count {focused_count} must lie between 1 and "
                         f"{point_count - 1}; supply both point groups.")
    for name, setting_rows in rows.items():
        if len(setting_rows) != point_count:
            raise ValueError(f"Setting {name} has {len(setting_rows)} rows; "
                             f"expected {point_count} matched rows.")

    matrix = np.asarray(precision)
    if (matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]
            or not np.issubdtype(matrix.dtype, np.number)
            or np.issubdtype(matrix.dtype, np.complexfloating)
            or not np.isfinite(matrix).all()):
        raise ValueError(f"Precision shape {matrix.shape} must be square and finite; "
                         "supply the full masked inverse covariance.")
    data_count = matrix.shape[0]
    if data_count < 1:
        raise ValueError("Precision is empty; supply the full masked inverse covariance.")
    # Counts and shear have different units. Compare P_ij and P_ji on the
    # scale sqrt(P_ii P_jj), including when the cross term is close to zero.
    # Scan one row at a time to avoid a second full precision matrix.
    diagonal_precision = np.diag(matrix)
    if np.any(diagonal_precision < 0):
        raise ValueError("The masked precision has a negative diagonal entry.")
    scale = np.sqrt(diagonal_precision)
    for index, row in enumerate(matrix):
        difference = np.abs(row - matrix[:, index])
        if np.any(difference > 1.e-10 * scale[index] * scale):
            raise ValueError(f"Precision is asymmetric at raw row {index}.")
    checked_totals = {}
    for name, values in totals.items():
        existing = np.asarray(values)
        if (existing.shape != (point_count,)
                or not np.issubdtype(existing.dtype, np.number)
                or np.issubdtype(existing.dtype, np.complexfloating)
                or not np.isfinite(existing).all()
                or np.any(existing < 0)):
            raise ValueError(f"Setting {name} totals shape {existing.shape} must "
                             f"be ({point_count},), finite and nonnegative; "
                             "supply existing distances.")
        checked_totals[name] = existing

    layout = None
    for name, setting_rows in rows.items():
        for point, row in enumerate(setting_rows, start=1):
            if not isinstance(row, dict) or "vector" not in row:
                raise ValueError(f"Setting {name} point {point} lacks a vector; "
                                 "supply each full masked prediction.")
            vector = np.asarray(row["vector"])
            if (vector.shape != (data_count,)
                    or not np.issubdtype(vector.dtype, np.number)
                    or np.issubdtype(vector.dtype, np.complexfloating)
                    or not np.isfinite(vector).all()):
                raise ValueError(f"Setting {name} point {point} vector shape "
                                 f"{vector.shape} must be ({data_count},) and finite; "
                                 "check the masked prediction.")
            if "block_layout" not in row:
                continue
            candidate = row["block_layout"]
            if not isinstance(candidate, dict) or not candidate:
                raise ValueError(f"Setting {name} point {point} block layout must be "
                                 "a nonempty mapping of active slices.")
            if layout is None:
                layout = candidate
            elif candidate != layout:
                raise ValueError(f"Setting {name} point {point} block layout differs "
                                 "from other fresh rows; evaluate with one common mask.")
    if layout is None:
        raise ValueError("No fresh row has block_layout; supply native active slices.")
    for point in range(point_count):
        has_layout = False
        for setting_rows in rows.values():
            if "block_layout" in setting_rows[point]:
                has_layout = True
                break
        if not has_layout:
            raise ValueError(
                f"Point {point + 1} has no fresh block layout; evaluate a candidate "
                "with this point and mask."
            )

    positions = np.zeros(data_count, dtype=bool)
    output_layout = {}
    for block, entry in layout.items():
        if (not isinstance(block, str) or not block
                or not isinstance(entry, (tuple, list))
                or len(entry) != 3):
            raise ValueError(f"Block {block} layout {entry} must be a named "
                             "(start, stop, retained_count) triple.")
        start, stop, retained_count = entry
        if (any(not isinstance(value, (int, np.integer))
                or isinstance(value, (bool, np.bool_)) for value in entry)
                or not 0 <= start < stop <= data_count
                or not 0 < retained_count <= stop - start):
            raise ValueError(f"Block {block} layout {entry} must have an in-range "
                             "positive slice and retained count; check native "
                             "sizes and mask.")
        if positions[start:stop].any():
            raise ValueError(f"Block {block} slice {entry} overlaps another block; "
                             "check native starts and sizes.")
        positions[start:stop] = True
        output_layout[block] = {
            "start": int(start),
            "stop": int(stop),
            "retained_count": int(retained_count),
        }

    inactive = ~positions
    blocks = list(output_layout)
    points = []
    for point in range(point_count):
        group = "focused" if point < focused_count else "broad"
        point_settings = {}
        right = np.asarray(rows[target][point]["vector"])
        for name, setting_rows in rows.items():
            if name == target:
                continue
            delta = np.asarray(setting_rows[point]["vector"]) - right
            if not np.isfinite(delta).all() or np.any(delta[inactive] != 0):
                raise ValueError(f"Setting {name} point {point + 1} has nonfinite or "
                                 "nonzero differences outside active blocks; "
                                 "check the mask.")
            diagonal = {}
            cross = {}
            for first_index, first in enumerate(blocks):
                first_range = output_layout[first]
                first_slice = slice(first_range["start"], first_range["stop"])
                first_delta = delta[first_slice]
                diagonal[first] = float(first_delta @ matrix[first_slice, first_slice]
                                        @ first_delta)
                for second in blocks[first_index + 1:]:
                    second_range = output_layout[second]
                    second_slice = slice(second_range["start"], second_range["stop"])
                    # Keep both orientations of the supplied precision so
                    # their sum matches the original quadratic form.
                    second_delta = delta[second_slice]
                    forward = first_delta @ matrix[first_slice, second_slice] @ second_delta
                    reverse = second_delta @ matrix[second_slice, first_slice] @ first_delta
                    cross[f"{first}:{second}"] = float(forward + reverse)
            reconstructed = sum(diagonal.values()) + sum(cross.values())
            total = float(checked_totals[name][point])
            direct = float(delta @ matrix @ delta)
            if (not np.isfinite(reconstructed) or not np.isfinite(direct)
                    or not np.isclose(reconstructed, direct, rtol=1.e-8, atol=1.e-8)
                    or not np.isclose(direct, total, rtol=1.e-8, atol=1.e-8)):
                raise ValueError(f"Setting {name} point {point + 1} block sum "
                                 f"{reconstructed}, direct {direct}, existing "
                                 f"total {total} must agree; check layout, "
                                 "precision and saved distances.")
            point_settings[name] = {
                "diagonal": diagonal,
                "cross": cross,
                "total": total,
            }
        points.append({
            "point": point + 1,
            "group": group,
            "settings": point_settings,
        })
    return {
        "layout": output_layout,
        "group_sizes": {"focused": focused_count, "broad": point_count - focused_count},
        "points": points,
    }


# Compare live projection settings on one loaded CAMB survey prediction.
#
# Limber projection replaces a three-dimensional radial integral with a local
# approximation. FKEM evaluates low-multipole galaxy correlations with a radial
# FFT, while the optional low-rank SVD engine treats galaxy clustering's
# density term differently. This diagnostic varies their controls at one fixed
# model point and returns full masked vectors for covariance scoring elsewhere.
#
# The caller first evaluates a CAMB-backed Cobaya model. Its provider then
# supplies the same cosmology when a denser P(k,z) table is requested. Native
# settings, grid arrays and the starting vector are restored after each trial.
# This module creates no model, reads no files and writes no files.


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
    shear_orders=None,  # optional actual node count at each shear trial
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
      extend_shear_quadrature = refine ss and ks through x32. In a joint
        CMB-lensing and shear vector, also refine ss through x256.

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
        if name in ("gk", "ks", "kk") and not hasattr(
            ci, "init_accuracy_boost_cmb"
        ):
            continue
        if name in ("cg", "cc", "cs", "n") and not hasattr(
            ci, "init_accuracy_boost_cluster"
        ):
            continue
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
    # P(k,z) grid trials refill native tables. Keep the original arrays,
    # lengths and vector so each trial can prove it returned to the same
    # evaluated cosmology before the next control is raised.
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

        # Restore global and lensing integration controls before probe choices.
        ci.init_accuracy_boost(
            accuracy_boost=state["accuracy_boost"],
            integration_accuracy=state["integration_accuracy"],
            **state["factors"],
        )
        ci.init_lensing_efficiency_refinement(
            refinement=state["lensing_refinement"]
        )
        ci.init_fastpt_refinement(refinement=state["fastpt_refinement"])

        # Set the non-Limber grid and early-exit controls together.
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

        # Cluster-specific switches apply only when this interface exposes them.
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
            # Change only one requested grid or native control at a time;
            # all other values come from the common starting state.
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
            if shear_orders is not None and "ss" in active_names:
                if name.startswith(("grid:integration_accuracy_ss=", "integration_accuracy_ss=")):
                    factor = state["factors"]["integration_accuracy_ss"]
                    shear_orders[factor] = ci.get_shear_quadrature_nodes()
            if value.shape != original.shape or not np.isfinite(value).all():
                raise AssertionError(
                    f"{name}: vector shape {value.shape} and finiteness must "
                    f"match the starting {original.shape}"
                )
        finally:
            # Restoration must also happen after an invalid trial vector.
            # A grid left from the trial would contaminate every later
            # comparison.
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

    if shear_orders is not None and "ss" in active_names:
        shear_orders[factors["integration_accuracy_ss"]] = ci.get_shear_quadrature_nodes()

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


# Draw complete focused and independent broad banks for a survey likelihood.
#
# Each forecast uses its own probe and priors. Every sampled parameter must
# have a column in the joint precision, including every varying quadratic
# bias. The broad bank draws independently from the full Cobaya prior.


def _draw_controls(
    count,  # points per bank
    seed,  # common seed for separate random streams
):
    """Require supported deterministic row counts and independent stream seeds."""
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 25:
        raise ValueError(f"count={count!r} must be an integer from 1 through 25.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed={seed!r} must be an integer.")


def _draw_setup(info):
    """Build the actual Cobaya prior and fixed coordinates for draw checks."""
    # Fixed coordinates enter external cuts even though the prior samples
    # only free ones.
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    likelihoods = list(info.get("likelihood", {}).values())
    use_emulator = any(
        isinstance(options, dict) and options.get("use_emulator") == 2
        for options in likelihoods
    )
    fixed = {}
    for name, specification in info["params"].items():
        if isinstance(specification, dict):
            value = specification.get("value")
        else:
            value = specification
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            fixed[name] = float(value)
    prior_names = list(prior.params)
    return prior, prior_names, fixed, use_emulator


def _check_prior_row(
    point,  # sampled coordinate dictionary
    prior,  # actual Cobaya prior
    prior_names,  # ordered coordinates
    fixed,  # fixed values used by the external cuts
    use_emulator,  # apply the tighter dark-energy range
):
    """Accept only joint rows inside the Cobaya prior and test region."""
    if not _inside_test_region(fixed | point, use_emulator, vary_mnu="mnu" in prior_names):
        return "test_region"
    prior_row = np.asarray([point[name] for name in prior_names])
    log_priors = prior.logps(x=prior_row)
    if not np.isfinite(log_priors).all():
        return "prior"
    if np.any(np.asarray(log_priors[1:]) != 0.0):
        raise ValueError(
            "An external prior has a finite nonzero weight; joint point "
            "drawing requires external hard cuts only."
        )
    return ""


def draw_broad_points(
    *,
    info,  # resolved model
    seed=10137,  # base seed for independent prior streams
    count=25,  # number of rows
):
    """Draw an independent Cobaya-prior bank with the numerical test cuts.

    Arguments:
      info  = resolved Cobaya input with sampled priors and external hard cuts.
      seed  = integer seed; broad row i uses stream [seed, 1, i].
      count = number of prior rows, integer from 1 through 25.

    Returns:
      List of count sampled-parameter dictionaries.

    Raises:
      ValueError for unsupported controls, non-hard external weights, or an
      exhausted row budget.
    Side effects: none.
    """
    # Independent row streams keep accepted points stable when another
    # row rejects proposals.
    _draw_controls(count=count, seed=seed)
    prior, prior_names, fixed, use_emulator = _draw_setup(info=info)
    broad = []
    for index in range(count):
        generator = np.random.default_rng([seed, 1, index])
        for _ in range(MAX_BROAD_PROPOSALS):
            row = prior.sample(ignore_external=True, random_state=generator)[0]
            point = dict(zip(prior_names, map(float, row), strict=True))
            reason = _check_prior_row(
                point=point,
                prior=prior,
                prior_names=prior_names,
                fixed=fixed,
                use_emulator=use_emulator,
            )
            if reason == "":
                broad.append(point)
                break
        else:
            raise ValueError(
                f"Broad prior seed {index} exhausted {MAX_BROAD_PROPOSALS} "
                "proposals; check the project prior and numerical test region."
            )
    return broad


def draw_joint_points(
    *,
    info,  # resolved model
    names,  # all sampled coordinates in Fisher order
    center,  # fiducial values
    covariance,  # full prior-bounded covariance
    bounds,  # lower and upper limits, in Fisher order
    seed=10137,  # base seed for independent streams
    count=25,  # rows in each bank
):
    """Draw the prior-bounded joint Fisher bank and a separate broad-prior bank.

    Every sampled parameter has a Fisher coordinate, including active
    quadratic bias. The focused bank has 13 rows in the joint 68% region
    and 12 in the outer 95% shell at count=25. Smaller counts select
    proportionate rows of that same fixed-seed bank. Each candidate must
    satisfy Fisher bounds, Cobaya priors, external hard cuts and the common
    numerical test region.

    Arguments:
      info      = resolved Cobaya input with sampled priors and hard cuts.
      names     = ordered list of every sampled parameter name.
      center    = finite floating array [n] in the order of names.
      covariance = finite symmetric positive-definite floating array [n, n].
      bounds    = (lower, upper) float arrays [n] with lower < upper.
      seed      = integer seed for independent focused and broad streams.
      count     = number of rows per bank, integer from 1 through 25.

    Returns:
      (focused, broad), each a list of count sampled-parameter dictionaries.

    Raises:
      ValueError for incomplete or invalid Fisher inputs, unsupported controls,
      non-hard external weights, or an exhausted draw budget.
    Side effects: none.
    """
    _draw_controls(count=count, seed=seed)
    if (not isinstance(names, list) or not names
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError(
            f"Fisher names {names!r} must be a nonempty list of unique strings; "
            "supply every sampled parameter once."
        )
    dimension = len(names)
    if (not isinstance(center, np.ndarray) or center.shape != (dimension,)
            or not np.issubdtype(center.dtype, np.floating)
            or not np.isfinite(center).all()):
        raise ValueError(
            f"Fisher center must be a finite float array of shape ({dimension},); "
            "supply the sampled center in Fisher order."
        )
    if (not isinstance(covariance, np.ndarray)
            or covariance.shape != (dimension, dimension)
            or not np.issubdtype(covariance.dtype, np.floating)
            or not np.isfinite(covariance).all()):
        raise ValueError(
            f"Bounded Fisher covariance must be a finite float array of shape "
            f"({dimension}, {dimension}); supply the full joint matrix."
        )
    if not np.allclose(covariance, covariance.T, rtol=1.e-10, atol=1.e-10):
        raise ValueError(
            "Bounded Fisher covariance is asymmetric; supply a symmetric full joint matrix."
        )
    try:
        # A Cholesky factor exists only for a positive-definite covariance;
        # a singular Fisher proposal cannot define independent joint draws.
        root = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "Bounded Fisher covariance is not positive definite; supply the full "
            "joint Fisher matrix."
        ) from error
    if (not isinstance(bounds, tuple) or len(bounds) != 2
            or any(not isinstance(bound, np.ndarray)
                   or bound.shape != (dimension,)
                   or not np.issubdtype(bound.dtype, np.floating)
                   or np.isnan(bound).any() for bound in bounds)):
        raise ValueError(
            f"Fisher bounds must be two float arrays of shape ({dimension},) "
            "without NaN; supply lower and upper bounds in Fisher order."
        )
    lower, upper = bounds
    if np.any(lower >= upper):
        raise ValueError(
            "Fisher lower bounds must be below upper bounds in every dimension; "
            "correct the saved bounds."
        )
    prior, prior_names, fixed, use_emulator = _draw_setup(info=info)
    missing = sorted(set(prior_names) - set(names))
    extra = sorted(set(names) - set(prior_names))
    if missing or extra:
        raise ValueError(
            f"Joint Fisher names differ from sampled parameters: missing {missing}, "
            f"extra {extra}; compute the Fisher matrix for every varying parameter."
        )
    focused_points = {}
    # Keep each accepted vector by its exact bytes so the focused helper's
    # chosen Gaussian rows recover the matching named parameter dictionary.

    def check_focused_row(row):
        """Apply the bounds and external hard cuts to the Gaussian draw."""
        # Reject out-of-bound Gaussian rows before applying the full physical prior.
        if np.any(row < lower) or np.any(row > upper):
            return "bounds"
        point = {}
        for name, value in zip(names, row, strict=True):
            point[name] = float(value)
        reason = _check_prior_row(
            point=point,
            prior=prior,
            prior_names=prior_names,
            fixed=fixed,
            use_emulator=use_emulator,
        )
        if reason == "":
            focused_points[row.tobytes()] = point
        return reason

    proposal = {
        "kind": "gaussian",
        "center": center,
        "root": root,
        "root_of": "covariance",
    }
    focused_draw = draw_focused_rows(
        proposal=proposal,
        check_row=check_focused_row,
        seed=seed,
    )
    inner_needed = round(count * FOCUSED_INNER / (FOCUSED_INNER + FOCUSED_SHELL))
    # For count=25 this preserves the intended 13 inner and 12 shell rows.
    shell_needed = count - inner_needed
    inner_selected = 0
    shell_selected = 0
    focused = []
    for row, is_inner in zip(
        focused_draw["rows"], focused_draw["inner"], strict=True
    ):
        if is_inner:
            if inner_selected == inner_needed:
                continue
            inner_selected += 1
        else:
            if shell_selected == shell_needed:
                continue
            shell_selected += 1
        focused.append(focused_points[row.tobytes()])

    broad = draw_broad_points(info=info, seed=seed, count=count)
    return focused, broad


# Build and replay a full, case-specific Fisher for survey test points.


METRIC = "prior_bounded_joint_covariance_v1"
SAMPLE_POWER = 18
SCRAMBLES = (137, 138)
MIN_EFFECTIVE = 200


def refined(info):
    """Apply the survey Fisher Higher controls on the derivative path only."""
    derivative = deepcopy(info)
    block, = derivative["likelihood"].values()
    block["accuracyboost"] = max(block["accuracyboost"], 2.0)
    block["integration_accuracy"] = max(abs(block["integration_accuracy"]), 1)
    block["nonlimber_accuracyboost"] = max(block["nonlimber_accuracyboost"], 16.0)
    block["nonlimber_tolerance_gg"] = 0.0
    block["nonlimber_tolerance_gs"] = 0.0
    camb = derivative["theory"]["camb"]["extra_args"]
    camb["AccuracyBoost"] = max(camb["AccuracyBoost"], 2.0)
    camb["k_per_logint"] = max(camb["k_per_logint"], 50)
    return derivative


def sampled_center(info):
    """Use exactly the coordinates Cobaya varies, in its own order."""
    names = list(Parameterization(info_params=info["params"]).sampled_params())
    override = info["sampler"]["evaluate"]["override"]
    missing = set(names) - set(override)
    if missing:
        raise ValueError(f"Missing fiducial values for {sorted(missing)}")
    return {name: float(override[name]) for name in names}


def fisher_inputs(info):
    """Resolve the hard cuts and finite differences on a private model copy."""

    # Work on a copy so Fisher-only prior and tolerance changes cannot leak.
    model_info = deepcopy(info)
    center = sampled_center(info)
    model_info.pop("sampler")
    model_info.pop("output", None)
    priors = model_info.get("prior", {})
    baryon = priors.pop("emulator_omegabh2_cap", None)

    # Rebuild the amplitude-bias cuts for the sampled center and bounds.
    cuts = fisher.prepare_amplitude_bias_cuts(info=model_info, declared=None)
    if cuts is None:
        cuts = fisher.declared_amplitude_bias_cuts(priors=priors)
    if baryon is not None:
        expected = "lambda omegab, H0: 0.0 if omegab*(H0/100)**2 < 0.035 else -np.inf"
        if baryon != expected:
            raise ValueError("Unknown physical baryon-density prior in the survey input")
        model_info["prior"]["emulator_omegabh2_cap"] = baryon
        cuts["emulator_omegabh2_cap"] = (
            "omegab",
            "H0",
            1.0,
            100.0,
            0.035,
        )
    if set(model_info.get("prior", {})) != set(cuts):
        raise ValueError("Declare every external prior in the joint survey Fisher")

    # Check Fisher stencil bounds before disabling non-Limber early exits.
    names = list(center)
    fisher._fisher_bounds_and_steps(
        names=names,
        params=model_info["params"],
        center=center,
        steps=None,
        single_step=True,
    )
    name, = model_info["likelihood"]
    options = model_info["likelihood"][name]
    options["nonlimber_tolerance_gg"] = 0.0
    options["nonlimber_tolerance_gs"] = 0.0
    return model_info, center, cuts


def _bias_steps(
    model,  # initialized refined model
    likelihood,  # native prediction and likelihood
    center,  # all sampled parameters
    precision,  # full masked data metric
    quadratic,  # active b2 names
    comm,  # optional MPI communicator
):
    """Check h versus 2h for every quadratic bias, including the zero switch."""

    # Assign independent bias directions to ranks under one Fisher predictor.
    rank = 0 if comm is None else comm.Get_rank()
    size = 1 if comm is None else comm.Get_size()
    predict = fisher._FisherPrediction(
        model=model,
        likelihood=likelihood,
        select_vector=None,
        n_data=len(precision),
        selected=slice(None),
    )

    # Catch each rank's failure before collecting quadratic bias responses.
    local = {}
    problem = None
    try:
        base = predict(center)
        for index in range(rank, len(quadratic), size):
            name = quadratic[index]
            h = 0.025 * abs(center[name])
            if not 0 < h or abs(center[name]) + 4*h >= 3.0:
                raise ValueError(f"Invalid quadratic bias stencil at {name}={center[name]}")
            offsets = {0: np.zeros_like(base)}
            for i in (-4, -2, -1, 1, 2, 4):
                trial = dict(center)
                trial[name] += i*h
                offsets[i] = predict(trial) - base
            slopes = []
            for j in (1, 2):
                column = np.stack([offsets[i*j] for i in range(-2, 3)])
                slopes.append(fisher._fisher_stencil_derivative(column, j*h))
            change = slopes[1] - slopes[0]
            norm = float(slopes[0] @ precision @ slopes[0])
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError(f"Unresolved quadratic response for {name}")
            fraction = float(np.sqrt((change @ precision @ change) / norm))
            if not np.isfinite(fraction) or fraction >= 0.01:
                raise ValueError(f"{name} derivative changed by {fraction:.6%} at twice the step")
            local[name] = {"h": h, "relative_derivative_difference": fraction}
            if 0 == index:
                around = []
                for value in (-1.e-5, 0., 1.e-5):
                    trial = dict(center)
                    trial[name] = value
                    around.append(predict(trial))
                jump = 0.5 * (around[0] + around[2]) - around[1]
                local[name]["even_jump_delta_chi2_at_zero"] = float(jump @ precision @ jump)
        np.testing.assert_array_equal(predict(center), base)
    except Exception as error:
        problem = f"rank {rank}: {type(error).__name__}: {error}"

    # All ranks must agree on the complete set of measured bias directions.
    parts = [(local, problem)] if comm is None else comm.allgather((local, problem))
    checks = {}
    for records, issue in parts:
        if issue:
            raise ValueError(issue)
        checks.update(records)
    if set(checks) != set(quadratic):
        raise ValueError("Incomplete set of quadratic-bias derivative checks")
    return checks


def metric_for_case(
    project,  # survey project directory
    case,  # selected native vector layout
):
    """Read precision and mask from this likelihood, including joint clusters."""
    from .survey_driver import survey

    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    _, read_mask, read_precision, _ = survey(ci=ci, case=case)
    mask = np.asarray(read_mask()).reshape(-1)
    precision = np.array(read_precision(), dtype=np.float64)
    if not np.isin(mask, (0, 1)).all() or not mask.any():
        raise ValueError("Invalid joint Fisher mask")
    if precision.shape != (mask.size, mask.size) or not np.isfinite(precision).all():
        raise ValueError("Invalid joint Fisher precision matrix")
    if not np.array_equal(mask.astype(bool), np.diag(precision) > 0):
        raise ValueError("Joint Fisher metric does not match the active survey mask")
    return precision


def reference_identity(
    project,  # owning project
    case,  # observable layout
    likelihood,  # initialized survey
    precision,  # current full masked precision
    folder,  # derivative archive
):
    """Bind a point forecast to its model, native data and numerical evidence."""
    from .survey_driver import _code_digest, survey

    ci = importlib.import_module(f"cosmolike_{project.name}_interface")
    _, mask, _, data = survey(ci=ci, case=case)
    signature = sha256(precision.tobytes())
    signature.update(np.asarray(mask()).tobytes())
    signature.update(np.asarray(data()).tobytes())
    for key in ("lens_file", "source_file", "nz_cluster_file"):
        path = getattr(likelihood, key, None)
        if path:
            signature.update(Path(path).read_bytes())
    source = sha256(_code_digest(project).encode())
    # The joint draw and Fisher helpers in this module share one source file.
    for module in (common, fisher):
        source.update(Path(module.__file__).read_bytes())
    source.update(Path(__file__).read_bytes())
    return {
        "survey": signature.hexdigest(),
        "sources": source.hexdigest(),
        "matrix": sha256((folder / "fisher.npz").read_bytes()).hexdigest(),
        "reference": sha256((folder / "reference.json").read_bytes()).hexdigest(),
        "covariance": sha256((folder / "bounded_covariance.txt").read_bytes()).hexdigest(),
        "model": sha256((folder / "benchmark.yaml").read_bytes()).hexdigest(),
    }


def verify_reference(
    project,  # survey root
    case,  # native layout
    info,  # current model, possibly with selected numerical controls
    folder,  # previously completed Fisher
):
    """Verify the live masked data before a resume reuses saved draws."""
    model_info, _, _ = fisher_inputs(info)
    name, = model_info["likelihood"]
    with make_model(info=model_info) as model:
        precision = metric_for_case(project=project, case=case)
        identity = reference_identity(
            project=project,
            case=case,
            likelihood=model.likelihood[name],
            precision=precision,
            folder=folder,
        )
    if json.loads((folder / "identity.json").read_text()) != identity:
        raise ValueError(f"{folder}: joint Fisher inputs changed. Start a fresh run.")
    return precision


def check_ranks(
    comm,  # optional communicator
    case,  # supplies the physical model of this joint forecast
    model,  # live CAMB model
    likelihood,  # survey likelihood
    info,  # resolved settings and priors
    center,  # full sampled point
    precision,  # raw masked inverse covariance
):
    """Check the native state before combining columns from different ranks."""
    # A common Fisher column set is meaningful only under identical rank-local state.
    from .survey_driver import digest, _check_camb, controls

    prediction = fisher._FisherPrediction(
        model=model,
        likelihood=likelihood,
        select_vector=None,
        n_data=len(precision),
        selected=slice(None),
    )
    vector = prediction(center)
    # Verify the same physics and numerical controls before differentiating
    # the ordinary and free-bias joint models on each MPI rank.
    _, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
    _check_camb(
        params=transfer.Params, like=likelihood, camb=controls(info)["camb"],
        name=case.probe, physics=case.camb_physics,
    )
    if comm is not None:
        identity = (
            digest(info),
            sha256(precision.tobytes()).hexdigest(),
            sha256(vector.tobytes()).hexdigest(),
        )
        if 1 != len(set(comm.allgather(identity))):
            raise ValueError("Joint Fisher ranks disagree on the configuration, precision or fiducial prediction")


def fit(
    project,  # survey root
    case,  # selected mask and combination
    info,  # resolved configuration with derivative controls
    folder,  # run-local archive directory
    comm,  # optional MPI communicator
    quadratic=(),  # additional bias coordinates to check before differentiation
):
    """Distribute one complete five-point Fisher over all active dimensions."""
    # Rank zero owns archive writes; every rank must pass that phase before derivatives.
    from .survey_driver import check_root_phase, save

    rank = 0 if comm is None else comm.Get_rank()
    model_info, center, cuts = fisher_inputs(info)
    name, = model_info["likelihood"]
    problem = None
    if 0 == rank:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "benchmark.yaml").write_text(yaml_dump(info))
        except OSError as error:
            problem = str(error)
    check_root_phase(comm=comm, problem=problem)
    with make_model(info=model_info) as model:
        likelihood = model.likelihood[name]
        if list(model.parameterization.sampled_params()) != list(center):
            raise ValueError("Cobaya changed the joint Fisher parameter order")
        precision = metric_for_case(project=project, case=case)
        # All ranks differentiate with both non-Limber early exits disabled.
        with _fisher_derivative_mode(likelihood=likelihood, project=project):
            check_ranks(
                comm=comm,
                case=case,
                model=model,
                likelihood=likelihood,
                info=info,
                center=center,
                precision=precision,
            )
            if quadratic:
                checks = _bias_steps(
                    model=model,
                    likelihood=likelihood,
                    center=center,
                    precision=precision,
                    quadratic=quadratic,
                    comm=comm,
                )
            fisher.compute_matter_emulator_fisher(
                model=model,
                likelihood=likelihood,
                center=center,
                precision=precision,
                params=model.info()["params"],
                output=folder,
                parameters=list(center),
                amplitude_bias_cuts=cuts,
                single_step=True,
                sample=False,
                mpi_comm=comm,
            )
        if 0 == rank:
            try:
                if quadratic:
                    save(folder / "quadratic_stencils.json", checks)
                export_reference(folder=folder, info=info)
                identity = reference_identity(
                    project=project,
                    case=case,
                    likelihood=likelihood,
                    precision=precision,
                    folder=folder,
                )
                save(folder / "identity.json", identity)
            except Exception as error:
                problem = f"{name}: {type(error).__name__}: {error}"
        check_root_phase(comm=comm, problem=problem)
    return precision


def read_joint(
    folder,  # stored derivative archive
    info,  # configuration which defines the sampled coordinates
):
    """Reject omitted parameters, changed centers or an invalid joint metric."""
    # Parameter order and fiducial values must match the derivative archive exactly.
    center = sampled_center(info)
    with np.load(folder / "fisher.npz", allow_pickle=False) as archive:
        names = archive["names"].tolist()
        if names != list(center):
            raise ValueError("The full Fisher must include every sampled coordinate in order")
        mu = archive["center"]
        if not np.array_equal(mu, list(center.values())):
            raise ValueError("Joint Fisher fiducial changed")
        matrix = archive["fisher"]
        bounds = archive["lower"], archive["upper"]
    if (matrix.shape != (len(names), len(names)) or not np.isfinite(matrix).all()
            or not np.allclose(matrix, matrix.T, rtol=1.e-10, atol=1.e-10)):
        raise ValueError("Invalid Fisher shape, symmetry or entries")
    try:
        np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError as error:
        raise ValueError(f"Unresolved joint Fisher for {names}; check the model and derivatives") from error
    return names, mu, matrix, bounds


def _sampling_record(folder):
    """Bind the proposal to its joint Fisher, integration controls and checks."""
    # A changed bounded integration invalidates the proposal even with the same Fisher.
    files = {}
    for filename in (
        "fisher.npz",
        "bounded_covariance.txt",
        "sampling_checks.txt",
        "sampling_convergence.txt",
        "sampling_definition.txt",
    ):
        files[filename] = sha256((folder / filename).read_bytes()).hexdigest()
    return {
        "metric": METRIC,
        "sample_power": SAMPLE_POWER,
        "seeds": list(SCRAMBLES),
        "minimum_effective": MIN_EFFECTIVE,
        "sha256": files,
    }


def read_covariance(
    folder,  # run-local joint forecast
    names,  # ordered sampled coordinates in the raw archive
):
    """Require the complete covariance from a successful bounded integration."""
    # Reject a covariance detached from the bounded sampling checks or coordinate order.
    record = json.loads((folder / "reference.json").read_text())
    if record.get("sampling") != _sampling_record(folder):
        raise ValueError(f"{folder}: bounded covariance or Fisher inputs changed. Redraw points.")
    path = folder / "bounded_covariance.txt"
    with path.open() as stream:
        header = stream.readline().removeprefix("# ").split()
    covariance = np.loadtxt(path, ndmin=2)
    if header != names or record["names"] != names:
        raise ValueError(f"{path}: covariance coordinates differ from the joint Fisher.")
    if (covariance.shape != (len(names), len(names))
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=1.e-10, atol=1.e-12)):
        raise ValueError(f"{path}: expected one symmetric finite covariance over all parameters.")
    np.linalg.cholesky(covariance)
    return covariance


def export_reference(
    folder,  # run-local Fisher directory
    info,  # resolved model with fiducial
):
    """Use the same named reference format as the ordinary survey draw tools."""
    from .survey_driver import save

    names, mu, matrix, bounds = read_joint(folder=folder, info=info)
    # The Fisher already contains Gaussian prior curvature. Integrate its
    # hard cuts once, then keep the bounded covariance for every replay.
    samples = fisher.sample_matter_emulator_fisher(
        output=folder,
        sample_power=SAMPLE_POWER,
        seeds=SCRAMBLES,
        min_effective=MIN_EFFECTIVE,
        save_samples=False,
    )
    if list(samples["names"]) != names:
        raise ValueError(f"{folder}: integration changed the order of the Fisher columns.")
    covariance = samples["covariance"]
    np.linalg.cholesky(covariance)
    np.savetxt(
        fname=folder / "bounded_covariance.txt",
        X=covariance,
        header=" ".join(names),
    )
    record = {
        "names": names,
        "center": mu.tolist(),
        "sampling": _sampling_record(folder),
    }
    for key, side in zip(("lower", "upper"), bounds, strict=True):
        record[key] = [float(v) if np.isfinite(v) else None for v in side]
    np.savetxt(
        fname=folder / "fisher.txt",
        X=matrix,
        header=" ".join(names),
    )
    save(folder / "reference.json", record)


def joint_draws(
    folder,  # run-local full Fisher
    info,  # sampled priors including the physical hard cuts
    seed,  # independent deterministic focused and broad sequences
):
    """Draw and classify every focused row in the same prior-bounded metric."""

    # Read the same Fisher center, bounds and covariance used for the draw.
    names, mu, unused_fisher, bounds = read_joint(folder=folder, info=info)
    covariance = read_covariance(folder=folder, names=names)
    focused, broad = draw_joint_points(
        info=info,
        names=names,
        center=mu,
        covariance=covariance,
        bounds=bounds,
        seed=seed,
    )

    # Check the focused sample's Mahalanobis radii and group coverage.
    coordinates = np.array([[point[name] for name in names] for point in focused])
    radii = common.focused_radius2(
        rows=coordinates,
        center=mu,
        matrix=covariance,
        matrix_kind="covariance",
    )
    inner = check_focused_groups(
        radius2=radii,
        dimension=len(names),
        label="Survey joint Fisher",
    )

    # Each sampled coordinate must vary across the focused bank.
    if not np.all(np.ptp(coordinates, axis=0) > 0):
        raise ValueError("A focused Fisher coordinate never varies")
    return focused, broad, radii.tolist(), inner.tolist()


# Score independent survey grid refinements and choose native postprocessing.
#
# The grid check changes one control at a time at a fixed CAMB point. A separate
# native scan uses the saved w0wa points, the exact survey covariance and the
# selected CAMB settings to choose a broad-prior postprocessing setting.


LIMIT = CHI2_TOLERANCE
COUNT = 25
GRID_NAMES = (
    "pk_z_refinement", "pk_k_refinement", "lensing_efficiency_refinement",
    "fastpt_refinement",
)


def _distance(left, right, precision):
    """Measure the full-covariance squared distance between masked vectors.

    Arguments:
      left      = one finite masked prediction.
      right     = matched prediction at the same parameter point.
      precision = inverse covariance for precisely these retained bins.

    Returns: nonnegative finite float Delta chi squared.
    Raises: ValueError for incompatible or invalid inputs.
    Side effects: none.
    """
    left_vector = np.asarray(left, dtype=float)
    right_vector = np.asarray(right, dtype=float)
    if left_vector.shape != right_vector.shape:
        raise ValueError("Matched grid predictions have different shapes")
    difference = left_vector - right_vector
    inverse = np.asarray(precision, dtype=float)
    if difference.ndim != 1 or inverse.shape != (difference.size, difference.size):
        raise ValueError("Grid vectors and inverse covariance have incompatible shapes")
    score = float(difference @ inverse @ difference)
    if not np.isfinite(score) or score < 0:
        raise ValueError(f"Invalid grid distance {score}")
    return score


def grid_scores(
    vectors,  # ordinary and grid-prefixed vectors from variants()
    precision,  # full masked inverse covariance for this survey
):
    """Score ordinary and doubled controls against x4 and x8 references.

    Each grid-prefixed key names one native or CAMB sampling control and its
    actual value. Three refinement values, x2, x4 and x8 relative to ordinary,
    are required so the x4 to x8 distance independently tests convergence.
    The optional shear ladders continue to x32 or x256 at the same point.

    Arguments:
      vectors   = mapping of copied one-point masked predictions.
      precision = two-dimensional inverse covariance for those predictions.

    Returns: JSON-compatible mapping from control to its actual values and
      covariance-weighted distances, including any extra shear comparisons.
    Raises: ValueError for missing, duplicate or invalid grid predictions.
    Side effects: none.
    """
    # Every distance uses the same ordinary vector and full masked inverse
    # covariance. Grid labels carry the control name and its actual value.
    if "ordinary" not in vectors:
        raise ValueError("Grid scores require the ordinary prediction")
    groups = OrderedDict()
    for label, vector in vectors.items():
        if not label.startswith("grid:"):
            continue
        control, separator, number = label[5:].partition("=")
        if not separator or not control or not number:
            raise ValueError(f"Invalid grid label {label}")
        if control in GRID_NAMES:
            value = int(number)
        elif control.startswith("integration_accuracy_"):
            value = float(number)
        else:
            raise ValueError(f"Unexpected grid control {control}")
        entries = groups.setdefault(control, {})
        if value in entries:
            raise ValueError(f"Repeated {control}={value}")
        entries[value] = vector

    if not groups:
        raise ValueError("No grid-prefixed predictions were supplied")

    # The first grid value is x2 relative to ordinary. Later values must
    # follow the control's exact doubling ladder before scores are compared.
    results = OrderedDict()
    for control, entries in groups.items():
        values = sorted(entries)
        multipliers = grid_levels(control, len(values))
        levels = [f"x{factor}" for factor in multipliers]
        expected = [values[0] * (factor // 2) for factor in multipliers]
        if (values[0] <= 0 or not np.isfinite(values).all() or
                not np.allclose(values, expected, rtol=0, atol=1.e-12)):
            raise ValueError(f"{control} requires successive doublings {levels}")
        ordinary_value = values[0] / 2
        if control in GRID_NAMES:
            ordinary_value = values[0] // 2
        settings = dict(zip(levels, values, strict=True))
        settings["ordinary"] = ordinary_value
        result = {"values": settings}

        # Compare ordinary and x2 with each finer reference, then compare
        # neighboring references to test whether refinement has stabilized.
        for level in levels[1:]:
            target = entries[settings[level]]
            result[f"ordinary_to_{level}"] = _distance(
                vectors["ordinary"], target, precision,
            )
            result[f"x2_to_{level}"] = _distance(entries[values[0]], target, precision)
        for left, right in zip(levels[1:], levels[2:]):
            result[f"{left}_to_{right}"] = _distance(
                entries[settings[left]], entries[settings[right]], precision,
            )
        results[control] = result
    return results


def choose_grids(
    rows,  # 25 focused then 25 broad grid_scores dictionaries
):
    """Choose at most a doubled value for each independently stable grid.

    The same reference pair must agree at all 50 points. If x4/x8 fails,
    the extended shear check uses x16/x32 for the entire bank. Joint shear
    has a final x128/x256 pair if x16/x32 also fails.
    Ordinary or x2 must lie within the survey limit of both references
    at every focused point. Broad failures are recorded without tightening the
    MCMC choice. No timing or result from another survey enters this choice.

    Arguments:
      rows = exactly 50 per-point dictionaries from grid_scores(), in saved focused then
             broad point order.

    Returns: JSON-compatible dictionary with per-control selected values,
      per-point distances and explicit unresolved or broad failing rows.
    Raises: ValueError if point count, control coverage or values disagree.
    Side effects: reports the maxima if joint shear needs the final pair.
    """
    # The bank has a fixed ordering so only the first COUNT rows decide the
    # MCMC floor; broad rows are retained as postprocessing diagnostics.
    if len(rows) != 2 * COUNT:
        raise ValueError("Grid selection requires 25 focused and 25 broad points")
    controls = tuple(rows[0])
    if not controls:
        raise ValueError("Grid selection has no controls")
    selected = {}
    scores = {}
    unresolved = {}
    broad_failures = {}
    reference_pairs = {}
    for control in controls:
        # A common reference pair is selected from all 50 points; using a
        # different pair per point would make the maximum score meaningless.
        values = rows[0][control]["values"]
        multipliers = grid_levels(control, len(values) - 1)
        levels = [f"x{factor}" for factor in multipliers]
        if set(values) != {"ordinary", *levels}:
            raise ValueError(f"Incomplete grid for {control}")
        distance_keys = []
        for level in levels[1:]:
            distance_keys.extend((f"ordinary_to_{level}", f"x2_to_{level}"))
        for left, right in zip(levels[1:], levels[2:]):
            distance_keys.append(f"{left}_to_{right}")

        # Collect each distance across the whole bank, checking that every
        # point tested the same controls at the same actual values.
        gathered = {key: [] for key in distance_keys}
        for index, row in enumerate(rows):
            if tuple(row) != controls or row[control]["values"] != values:
                raise ValueError(f"Grid controls or values change at point {index}")
            for key in distance_keys:
                score = float(row[control][key])
                if not np.isfinite(score) or score < 0:
                    raise ValueError(f"Invalid {control} {key} at point {index}")
                gathered[key].append(score)
        scores[control] = gathered

        # Select one stable reference pair for all points. The optional
        # longer shear ladder is used only when a coarser pair is unstable.
        low, high = "x4", "x8"
        if control == "integration_accuracy_ss" and "nodes" in rows[0][control]:
            # A close pair of cutoffs can promote both requests to the
            # same grid. Equal predictions then tell us nothing about
            # convergence. Require a genuinely finer reference for every row.
            orders = [row[control]["nodes"] for row in rows]
            for first, second in (("x4", "x8"), ("x16", "x32"), ("x128", "x256")):
                if second not in values:
                    break
                low, high = first, second
                collapsed = [
                    i for i, n in enumerate(orders)
                    if n[low] <= 0 or n[high] <= n[low]
                ]
                if not collapsed and max(gathered[f"{low}_to_{high}"]) < LIMIT:
                    break
            failed = [i for i, n in enumerate(orders) if 0 in n.values()]
            if failed or collapsed:
                reference_pairs[control] = [low, high]
                selected[control] = None
                unresolved[control] = {
                    "reason": "unresolved_cutoff" if failed else "same_shear_grid",
                    "points": failed or collapsed,
                }
                continue
        elif "x32" in values and max(gathered["x4_to_x8"]) >= LIMIT:
            low, high = "x16", "x32"
            if "x256" in values and max(gathered["x16_to_x32"]) >= LIMIT:
                low, high = "x128", "x256"
        reference_pairs[control] = [low, high]
        # If the finest pair itself disagrees, neither ordinary nor x2 can
        # be certified against a stable numerical target.
        comparison = f"{low}_to_{high}"
        unstable = [i for i, score in enumerate(gathered[comparison]) if score >= LIMIT]
        if unstable:
            selected[control] = None
            unresolved[control] = {"reason": f"{comparison}_unstable", "points": unstable}
            continue

        # Try ordinary first, then x2. Both must agree with both reference
        # vectors at every focused point before the control is certified.
        for level in ("ordinary", "x2"):
            # Both targets must pass at every focused point. Broad failures
            # are retained for postprocessing rather than raising the MCMC floor.
            near = gathered[f"{level}_to_{low}"]
            far = gathered[f"{level}_to_{high}"]
            failed = [i for i in range(COUNT) if max(near[i], far[i]) >= LIMIT]
            if not failed:
                break
        if failed:
            selected[control] = None
            unresolved[control] = {"reason": "x2_fails_focused", "points": failed}
            continue

        # Broad failures are reported without raising the MCMC control.
        selected[control] = values[level]
        broad = [i for i in range(COUNT, 2 * COUNT) if max(near[i], far[i]) >= LIMIT]
        if broad:
            broad_failures[control] = broad
    return {
        "selected": selected,
        "scores": scores,
        "reference_pairs": reference_pairs,
        "unresolved": unresolved,
        "broad_failures": broad_failures,
    }


def _native_floor(
    native,  # numerical controls of one candidate
    floor,  # corresponding LCDM postprocessing controls
):
    """Raise ordered native controls to the LCDM postprocessing floor.

    The non-Limber early-exit tolerances and Limber flags become stricter as
    they decrease. The low-rank engine flag selects a different algorithm and
    has no accuracy order, so the selected engine remains fixed.

    Arguments:
      native = one candidate's complete native control mapping.
      floor  = native controls from the matching LCDM postprocessing choice.

    Returns: copied mapping satisfying the LCDM numerical floor.
    Raises: ValueError if a control is missing or the engine differs.
    Side effects: none.
    """
    # Lower tolerances and Limber flags are stricter; other numeric controls rise.
    raised = deepcopy(native)
    for key, minimum in floor.items():
        if key not in raised:
            raise ValueError(f"Native postprocessing candidate lacks {key}")
        if key == "nonlimber_lowrank_gg":
            if raised[key] != minimum:
                raise ValueError("LCDM and w0wa require different non-Limber engines")
        elif key.startswith("nonlimber_tolerance_") or key.startswith(
            ("adopt_limber_", "cluster_adopt_limber_")
        ):
            raised[key] = min(raised[key], minimum)
        else:
            raised[key] = max(raised[key], minimum)
    for key in ("fastpt_refinement", "lensing_efficiency_refinement"):
        if not 1 <= raised[key] <= 16:
            raise ValueError(f"{key}={raised[key]} exceeds the native 1-16 limit")
    return raised


def native_post_trials(
    selected,  # complete w0wa setting chosen for MCMC
    lcdm_floor,  # native setting of matching LCDM postprocessing choice
    ladder,  # saved w0wa settings including reference and finer
    active,  # probe blocks in this data vector
):
    """Build an ordered native scan with one selected CAMB setting.

    Single local factors and grids expose which block needs work. The saved
    accuracy ladder supplies combined global rungs and independent reference
    and finer targets. The unfloored MCMC setting remains as a broad-prior
    diagnostic when the LCDM floor raises it, but it cannot be selected.
    Duplicate eligible settings keep their first, cheaper-positioned name.

    Arguments:
      selected   = saved setting with native and CAMB mappings.
      lcdm_floor = native mapping from the LCDM postprocessing selection.
      ladder     = saved complete w0wa accuracy ladder.
      active     = block names, with N denoting cluster counts.

    Returns: ordered mapping of names to complete settings, ending with
      native_reference and native_finer; every CAMB mapping is identical.
    Raises: ValueError when native controls or required targets are absent.
    Side effects: none.
    """
    # Keep CAMB fixed so this ladder isolates native postprocessing accuracy.
    from .survey_driver import GRID_KEYS

    camb = deepcopy(selected["camb"])
    start = _native_floor(selected["native"], lcdm_floor)
    reference = _native_floor(ladder["reference"]["native"], start)
    finer = _native_floor(ladder["finer"]["native"], reference)
    trials = OrderedDict()
    if selected["native"] != start:
        trials["selected_mcmc"] = deepcopy(selected)

    def add(name, native):
        """Add a floored candidate unless an equal setting is already queued."""
        candidate = _native_floor(native, start)
        duplicate = False
        for item in trials.values():
            if item["native"] == candidate:
                duplicate = True
                break
        if not duplicate:
            trials[name] = {"native": candidate, "camb": deepcopy(camb)}

    # Local and joint rungs show whether one probe or a shared grid sets the error.
    add("mcmc_floor", start)
    joint = deepcopy(start)
    for probe in active:
        key = "integration_accuracy_" + probe.lower()
        if key not in start:
            raise ValueError(f"Native postprocessing lacks {key}")
        raised = min(start[key] * 2, reference[key])
        single = deepcopy(start)
        single[key] = raised
        add(key, single)
        joint[key] = raised
    add("joint_integration", joint)
    grids = deepcopy(start)
    for key in GRID_KEYS:
        single = deepcopy(start)
        single[key] = min(2 * start[key], reference[key])
        add(key, single)
        grids[key] = single[key]
    add("joint_grids", grids)
    for name, setting in ladder.items():
        if name in ("ordinary", "reference", "finer"):
            continue
        add(name, setting["native"])
    if reference == finer:
        raise ValueError("Native reference and finer settings are identical")
    trials["native_reference"] = {"native": reference, "camb": deepcopy(camb)}
    trials["native_finer"] = {"native": finer, "camb": deepcopy(camb)}
    return trials


def run_native_post(
    comm,  # optional MPI communicator
    project,  # project directory containing the survey likelihood
    cases,  # label to Case mapping for this run
    out,  # current run's survey_accuracy output directory
    recompute=False,  # force fresh native reference predictions
):
    """Select w0wa native postprocessing from saved 25+25 point records.

    All candidates use the CAMB settings of the saved w0wa MCMC choice. The
    native floor includes the matching LCDM postprocessing choice. Prediction
    distances use the current survey mask and full covariance. The reference
    to finer comparison must pass before a candidate can be selected.

    Arguments:
      comm      = MPI communicator or None for serial execution.
      project   = owning project directory.
      cases     = mapping of run labels to configured Case objects.
      out       = current run's writable survey_accuracy directory.
      recompute = force both native targets to be evaluated again.

    Returns: None; only rank zero writes a native_postprocessing.json for
      each w0wa case.
    Raises: ValueError on out-of-date inputs, unstable targets or no
      focused pass.
    Side effects: evaluates CAMB-backed predictions and writes run-local JSON.
    """
    from .survey_driver import (
        NATIVE_REFERENCES,
        SurveyComparison,
        configuration,
        digest,
        distance,
        distribute_with_references,
        save,
    )

    rank = 0 if comm is None else comm.Get_rank()
    for label, case in cases.items():
        if case.lcdm is None:
            continue
        folder = out / label
        saved = json.loads((folder / "results.json").read_text())
        lcdm = json.loads((out / case.lcdm / "results.json").read_text())
        draws = json.loads((folder / "points.json").read_text())
        if len(draws["focused"]) != COUNT or len(draws["broad"]) != COUNT:
            raise ValueError(f"{label} requires 25 focused and 25 broad points")
        points = draws["focused"] + draws["broad"]
        selected = saved["settings"][saved["selected"]]
        # CAMB stays fixed at this w0wa case's MCMC choice. Native controls
        # start no lower than the matching LCDM postprocessing selection.
        lcdm_name = lcdm["postprocessing"]
        lcdm_floor = lcdm["settings"][lcdm_name]["native"]
        trials = native_post_trials(
            selected=selected,
            lcdm_floor=lcdm_floor,
            ladder=saved["settings"],
            active=case.active,
        )
        info = configuration(project=project, case=case)
        fingerprint = digest([saved["inputs"], lcdm["inputs"], points, trials])
        source = native_reference_source(draws=draws)
        comparison = SurveyComparison(
            folder=folder, trials=trials, draws=draws, fingerprint=fingerprint,
            survey=saved["survey"], source=source, files=NATIVE_REFERENCES,
        )
        rows, identity, precision, reference_checksum = distribute_with_references(
            comm=comm, project=project, case=case, info=info,
            comparison=comparison, recompute=recompute,
        )
        if rank:
            problem = comm.bcast(None, root=0)
            if problem is not None:
                raise ValueError(problem)
            continue
        try:
            if identity != saved["survey"]:
                raise ValueError(f"{label} survey changed since its accuracy selection")
            target = rows["native_finer"]
            reference = rows["native_reference"]
            stability = []
            # If the two finest native vectors disagree, there is no stable
            # target against which to certify a cheaper candidate.
            for left, right in zip(reference, target, strict=True):
                stability.append(distance(left=left["vector"], right=right["vector"],
                                          precision=precision))
            if max(stability) >= LIMIT:
                raise ValueError(f"{label} native reference is unstable: "
                                 f"largest Delta chi squared {max(stability):.3g}")
            scores = OrderedDict()
            for name, entries in trials.items():
                if name == "native_finer":
                    continue
                scores[name] = []
                for left, right in zip(rows[name], target, strict=True):
                    scores[name].append(distance(left=left["vector"],
                                                 right=right["vector"],
                                                 precision=precision))
            eligible = []
            # Focused points set the mandatory pass; broad points then pick
            # the first all-pass trial or the smallest remaining median.
            for name, values in scores.items():
                if name == "selected_mcmc":
                    continue
                if max(values[:COUNT]) < LIMIT:
                    eligible.append(name)
            if not eligible:
                raise ValueError(f"{label} has no native postprocessing focused pass")
            chosen = None
            for name in eligible:
                if max(scores[name][COUNT:]) < LIMIT:
                    chosen = name
                    break
            if chosen is None:
                chosen = min(eligible, key=lambda name: np.median(scores[name][COUNT:]))
            broad_failures = []
            for index, score in enumerate(scores[chosen][COUNT:], start=COUNT):
                if score >= LIMIT:
                    broad_failures.append({"point": index, "distance": score})
            record = {
                "label": label,
                "survey": identity,
                "inputs": fingerprint,
                "reference_source": source,
                "reference_sha256": reference_checksum,
                "camb": selected["camb"],
                "requested_camb_kmax": {
                    name: setting["native"]["kmax_boltzmann"]
                    * setting["native"]["accuracyboost"]
                    for name, setting in trials.items()
                },
                "lcdm_postprocessing_floor": lcdm_floor,
                "settings": trials,
                "selected": chosen,
                "scores": scores,
                "reference_to_finer": stability,
                "broad_failures": broad_failures,
            }
            first = next(iter(trials))
            if "block_layout" in rows[first][0]:

                record["blocks"] = breakdown(
                    rows=rows,
                    target="native_finer",
                    precision=precision,
                    totals=scores,
                    focused_count=COUNT,
                )
            save(folder / "native_postprocessing.json", record)
            print(f"      {label} native postprocessing {chosen}; "
                  f"{len(broad_failures)} broad points remain above {LIMIT:g}")
        except Exception as error:
            if comm is not None:
                comm.bcast(str(error), root=0)
            raise
        if comm is not None:
            comm.bcast(None, root=0)


def native_reference_source(
    draws,  # current point sample and Fisher source record
):
    """Bind native references to their point source and scan implementation."""
    from .survey_driver import digest

    code = sha256(Path(__file__).read_bytes()).hexdigest()
    return digest([draws["source"], code])

def confirm_post(
    comm,  # MPI communicator or None
    project,  # survey root
    cases,  # w0wa examples with a matching fixed-dark-energy calculation
    out,  # run-local accuracy records
):
    """Check the combined CAMB and native choice against the original finer vectors.

    The native scan holds the selected CAMB controls fixed. The final setting
    must also include the CAMB controls of the complete postprocessing test.
    A previously measured combination uses its saved distances.
    """
    from . import survey_driver as accuracy

    rank = 0 if comm is None else comm.Get_rank()
    for label, case in cases.items():
        if not case.lcdm:
            continue
        folder = out / label
        result = json.loads((folder / "results.json").read_text())
        native = json.loads((folder / "native_postprocessing.json").read_text())
        parent = json.loads((out / case.lcdm / "results.json").read_text())
        draws = json.loads((folder / "points.json").read_text())
        points = draws["focused"] + draws["broad"]
        chosen = result["settings"][result["postprocessing"]]
        matched = native["settings"][native["selected"]]
        combined = deepcopy(chosen)
        combined["native"] = _native_floor(native=chosen["native"], floor=matched["native"])
        previous = parent["settings"][parent["postprocessing"]]
        for key, value in previous["camb"].items():
            combined["camb"][key] = max(value, combined["camb"][key])
        if native["survey"] != result["survey"]:
            raise ValueError(f"{label} has incompatible survey and grid selections")
        scores = None
        diagnostics = {}
        for name, setting in result["settings"].items():
            if combined == setting and name in result["scores"]:
                scores = result["scores"][name]
                if "blocks" in native:
                    # Its signed terms already live in the complete accuracy record.
                    diagnostics["block_setting_in_distances"] = name
                break
        if scores is None:
            info = accuracy.configuration(project=project, case=case)
            rows, identity, precision = accuracy.checked_score_distribution(
                comm=comm,
                project=project,
                case=case,
                info=info,
                trials={"combined": combined},
                points=points,
            )
            problem = None
            if not rank:
                try:
                    with np.load(folder / "reference.npz", allow_pickle=False) as saved:
                        if (identity != result["survey"]
                                or str(saved["survey"]) != identity
                                or str(saved["inputs"]) != result["inputs"]):
                            raise ValueError(f"{label} needs a new complete reference")
                        scores = []
                        finer = saved["finer"]
                        for row, target in zip(rows["combined"], finer, strict=True):
                            scores.append(accuracy.distance(
                                left=row["vector"], right=target, precision=precision,
                            ))
                        if "block_layout" in rows["combined"][0]:

                            rows["finer"] = [{"vector": vector} for vector in finer]
                            diagnostics["blocks"] = breakdown(
                                rows=rows,
                                target="finer",
                                precision=precision,
                                totals={"combined": scores},
                                focused_count=COUNT,
                            )
                except Exception as error:
                    problem = f"{type(error).__name__}: {error}"
            accuracy.check_root_phase(comm=comm, problem=problem)
        problem = None
        if not rank:
            try:
                if max(scores[:COUNT]) >= LIMIT:
                    raise ValueError(
                        f"{label} combined postprocessing fails the focused check"
                    )
                accuracy.save(folder / "combined_postprocessing.json", {
                    "inputs": result["inputs"], "settings": combined, "scores": scores,
                    "selection": _post_source(result=result),
                    **diagnostics,
                })
                print(f"      {label} combined postprocessing    largest focused Δχ² "
                      f"{max(scores[:COUNT]):.3g}    broad {max(scores[COUNT:]):.3g}")
                for index, score in enumerate(scores[COUNT:], 1):
                    if score >= LIMIT:
                        print(
                            f"      Warning   {label} broad point {index} "
                            f"has Δχ² = {score:.3g}"
                        )
            except Exception as error:
                problem = f"{type(error).__name__}: {error}"
        accuracy.check_root_phase(comm=comm, problem=problem)


def _post_source(result):
    """Identify the scored choices, which can change when the same trials are retimed."""
    from .survey_driver import digest

    choices = [result["survey"]]
    for role in ("selected", "postprocessing"):
        name = result[role]
        choices.append([name, result["settings"][name]])
    return digest(choices)


def include_post(
    folder,  # saved probe records
    result,  # validated original accuracy record
):
    """Use a separately validated combined setting for reporting, preserving its source."""
    path = folder / "combined_postprocessing.json"
    if path.is_file():
        final = json.loads(path.read_text())
        floor = result["settings"][result["postprocessing"]]["camb"]["lAccuracyBoost"]
        level = final["settings"]["camb"]["lAccuracyBoost"]
        if (final["inputs"] != result["inputs"] or final.get("selection") != _post_source(result)
                or not floor <= level < CAMB_ANGULAR_FINE):
            raise ValueError(f"{path} differs from the current choices. Repeat native-post.")
        result["settings"]["combined"] = final["settings"]
        result["scores"]["combined"] = final["scores"]
        result["postprocessing"] = "combined"


# Draw joint survey test points from a checked Fisher forecast.
#
# Read _sample_setup to see how the saved matrix and resolved Evaluate input
# are matched, including conditioning on fixed coordinates and labeling any
# borrowed approximation. fisher_region exposes the resulting center and
# covariance; point_source records where that proposal came from.
# _inside_test_region enforces the numerical support bounds. draw_points then
# draws 13 focused rows inside the joint 68% Fisher region, 12 in its outer
# 95% shell, and a separate broad bank from the full Cobaya prior.
#
# The Fisher matrix approximates likelihood curvature near the fiducial
# parameters. Its inverse estimates covariance across cosmology and nuisance
# values, including their correlations. External hard cuts accept or reject a
# row without assigning it a partial statistical weight. A missing nuisance
# coordinate may be drawn from its prior and labeled; a missing cosmology
# coordinate would change the model and is refused. No model runs here.
#
# From Cocoa/ with its test environment active, study conditional draws with:
#   S=external_modules/code/cosmolike_core/shared_test_units
#   python -B "$S/worker_process.py" -m pytest -o addopts= \
#     -p no:cacheprovider -q -k joint_points \
#     "$S/tests/test_survey_pipeline.py"


# A missing cosmological column changes the model; prior-only completion is
# confined to survey nuisance parameters whose Fisher response is unavailable.
COSMOLOGY_NAMES = {
    "As_1e9", "As", "logA", "ns", "H0", "omegab", "omegam", "w", "wa",
    "w0", "w0pwa", "sigma8", "S8", "mnu",
}
# The per-row draw budget catches a prior or support region too narrow for
# practical test sampling without hiding the failure in a model run.
MAX_BROAD_PROPOSALS = 100000


def _sample_setup(info, reference_dir, recenter=False, bounded=False):
    """Check the saved forecast against one fully resolved Evaluate example.

    A fixed Fisher coordinate is conditioned at its configured value. The
    resulting precision is the sampled block of the full precision, and its
    center shifts if a fixed value differs from the saved forecast center.
    Every sampled coordinate must have a saved Fisher column so nuisance
    correlations cannot disappear silently.

    Arguments:
      info          = resolved Cobaya Evaluate input, retaining
                      sampler.evaluate.override.
      reference_dir = directory with reference.json and fisher.txt or
                      fisher_fine.txt.
      recenter      = allow an explicitly labeled shift of the saved Fisher
                      curvature to the Evaluate fiducial, without recalculating
                      it.
      bounded       = use the saved bounded covariance as the joint proposal,
                      with its inverse as the conditional precision.

    Returns:
      (prior, names, center, precision, bounds, missing, source), with names
      in Fisher order, center and bounds as length-n
      arrays, precision as an n by n array, and source as a metadata dict.

    Raises:
      ValueError if coordinates, center, matrix, or inputs are inconsistent.
    Side effects: none.
    """
    reference_dir = Path(reference_dir)
    metadata_path = reference_dir / "reference.json"
    metadata = json.loads(metadata_path.read_text())
    fisher_path = reference_dir / "fisher_fine.txt"
    if not fisher_path.is_file():
        fisher_path = reference_dir / "fisher.txt"
    if not fisher_path.is_file():
        raise ValueError(
            f"{reference_dir} has no saved Fisher matrix; provide a matching "
            "reference directory with fisher.txt or fisher_fine.txt."
        )
    matrix_path = reference_dir / "bounded_covariance.txt" if bounded else fisher_path
    if not matrix_path.is_file():
        raise ValueError(
            f"{matrix_path} is missing; bounded=True needs the saved "
            "bounded covariance of this Fisher reference."
        )

    fisher_names = list(metadata["names"])
    # Column order is physical here: it ties the saved Fisher matrix to the
    # parameter values later passed to Cobaya's prior and Evaluate model.
    dimension = len(fisher_names)
    if dimension == 0 or len(set(fisher_names)) != dimension:
        raise ValueError(f"{metadata_path}: Fisher names must be unique and nonempty.")
    saved_center = np.asarray(metadata["center"], dtype=np.float64)
    saved_lower = np.asarray(
        [float("-inf") if value is None else value for value in metadata["lower"]],
        dtype=np.float64,
    )
    saved_upper = np.asarray(
        [float("inf") if value is None else value for value in metadata["upper"]],
        dtype=np.float64,
    )
    if any(array.shape != (dimension,) for array in
           (saved_center, saved_lower, saved_upper)):
        raise ValueError(f"{metadata_path}: center and bounds need {dimension} values.")
    if not np.isfinite(saved_center).all() or np.any(saved_lower >= saved_upper):
        raise ValueError(f"{metadata_path}: center or Fisher bounds are invalid.")

    with matrix_path.open() as stream:
        header = stream.readline().strip().removeprefix("# ").split()
    if header != fisher_names:
        raise ValueError(
            f"{matrix_path}: matrix header names differ from reference.json; "
            "use the matching saved reference matrix."
        )
    matrix = np.atleast_2d(np.loadtxt(matrix_path))
    if matrix.shape != (dimension, dimension) or not np.isfinite(matrix).all():
        raise ValueError(
            f"{matrix_path}: matrix shape {matrix.shape} must be "
            f"({dimension}, {dimension}) with finite entries."
        )
    if not np.allclose(matrix, matrix.T, rtol=1.e-10, atol=1.e-10):
        raise ValueError(f"{matrix_path}: reference matrix must be symmetric.")
    if bounded:
        try:
            np.linalg.cholesky(matrix)
            matrix = np.linalg.inv(matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError(
                f"{matrix_path}: bounded covariance must be positive "
                "definite before conditioning."
            ) from error
        matrix = 0.5 * (matrix + matrix.T)

    benchmark = yaml_load_file(str(reference_dir / "benchmark.yaml"))
    reference_likelihood = list(benchmark.get("likelihood", {}))
    example_likelihood = list(info.get("likelihood", {}))
    if len(reference_likelihood) != 1 or len(example_likelihood) != 1:
        raise ValueError(
            "A saved Fisher proposal and Evaluate example each need exactly "
            "one likelihood; select a single survey configuration."
        )

    override = info.get("sampler", {}).get("evaluate", {}).get("override")
    if not isinstance(override, dict):
        raise ValueError(
            "The resolved Evaluate info needs sampler.evaluate.override "
            "to verify the exact Fisher fiducial."
        )
    prior = Prior(
        parameterization=Parameterization(info_params=info["params"]),
        info_prior=info.get("prior"),
    )
    sampled = list(prior.params)
    missing = sorted(set(sampled) - set(fisher_names))
    missing_cosmology = sorted(set(missing) & COSMOLOGY_NAMES)
    if missing_cosmology:
        raise ValueError(
            f"{reference_dir}: Fisher matrix lacks cosmological coordinates "
            f"{missing_cosmology}; use a reference for the same cosmology."
        )
    sample_columns = []
    fixed_columns = []
    fixed_values = []
    marginalized_columns = []
    for column, name in enumerate(fisher_names):
        if name in sampled:
            sample_columns.append(column)
            continue
        specification = info["params"].get(name)
        if isinstance(specification, dict):
            value = specification.get("value")
        else:
            value = specification
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            fixed_columns.append(column)
            fixed_values.append(float(value))
        elif name not in COSMOLOGY_NAMES:
            marginalized_columns.append(column)
        else:
            raise ValueError(
                f"{reference_dir}: reference cosmological coordinate {name} is "
                "neither sampled nor fixed; use a reference for this cosmology."
            )
    names = [fisher_names[column] for column in sample_columns]
    if not names:
        raise ValueError(
            f"{reference_dir}: no Fisher coordinates match the sampled model; "
            "select a related saved reference."
        )
    remaining = sample_columns + marginalized_columns
    remaining_precision = matrix[np.ix_(remaining, remaining)]
    remaining_center = saved_center[remaining].copy()
    if fixed_columns:
        displacement = np.asarray(fixed_values) - saved_center[fixed_columns]
        coupling = matrix[np.ix_(remaining, fixed_columns)]
        remaining_center -= np.linalg.solve(
            remaining_precision, coupling @ displacement
        )
    sample_count = len(sample_columns)
    center = remaining_center[:sample_count]
    precision = remaining_precision[:sample_count, :sample_count].copy()
    if marginalized_columns:
        sample_to_extra = remaining_precision[:sample_count, sample_count:]
        extra_to_sample = remaining_precision[sample_count:, :sample_count]
        extra_precision = remaining_precision[sample_count:, sample_count:]
        precision -= sample_to_extra @ np.linalg.solve(
            extra_precision, extra_to_sample
        )
    saved_proposal_center = center.copy()
    recentered_parameters = []
    for column, name in enumerate(names):
        expected = override.get(name)
        if expected is None:
            raise ValueError(
                f"The Evaluate override lacks sampled Fisher coordinate {name}; "
                "retain its complete fiducial overrides."
            )
        if float(expected) != center[column]:
            if not recenter:
                raise ValueError(
                    f"{reference_dir}: conditional Fisher center {name}="
                    f"{center[column]} differs from Evaluate fiducial {expected}; "
                    "use a matching reference or request a recentered "
                    "proposal explicitly."
                )
            recentered_parameters.append(name)
            center[column] = float(expected)
    for column, value in zip(fixed_columns, fixed_values, strict=True):
        name = fisher_names[column]
        if name in override and float(override[name]) != value:
            raise ValueError(
                f"{reference_dir}: fixed {name}={value} differs from its "
                f"Evaluate override {override[name]}; fix the example."
            )
    try:
        np.linalg.cholesky(precision)
    except np.linalg.LinAlgError as error:
        raise ValueError(
            f"{fisher_path}: sampled Fisher precision is not positive definite; "
            "use a resolved matching reference."
        ) from error
    bounds = (saved_lower[sample_columns], saved_upper[sample_columns])
    proposal_only = (
        reference_likelihood != example_likelihood
        or bool(missing)
        or bool(marginalized_columns)
        or bool(recentered_parameters)
    )
    if recentered_parameters:
        approximation_label = (
            "recentered Fisher curvature proposal; not a forecast of this example"
        )
    elif proposal_only:
        approximation_label = (
            "borrowed or prior-completed Fisher proposal; "
            "not a forecast of this example"
        )
    else:
        approximation_label = ""
    source = {
        "reference_dir": str(reference_dir.resolve()),
        "fisher_matrix_path": str(fisher_path.resolve()),
        "proposal_matrix_path": str(matrix_path.resolve()),
        "bounded": bounded,
        "reference_likelihood": reference_likelihood[0],
        "example_likelihood": example_likelihood[0],
        "proposal_only": proposal_only,
        "approximation_label": approximation_label,
        "reference_names": fisher_names,
        "reference_center": saved_center.tolist(),
        "fisher_names": names,
        "saved_conditional_center": saved_proposal_center.tolist(),
        "proposal_center": center.tolist(),
        "recentered_parameters": recentered_parameters,
        "prior_only_parameters": missing,
        "marginalized_reference_parameters": [
            fisher_names[column] for column in marginalized_columns
        ],
        "conditioned_fixed_parameters": [
            fisher_names[column] for column in fixed_columns
        ],
    }
    return prior, names, center, precision, bounds, missing, source


def fisher_region(info, reference_dir, *, recenter=False, bounded=False):
    """Return the conditional Fisher region for plotting the sampled model.

    The full saved precision is conditioned on coordinates fixed by the
    example. Inverting its sampled block gives the covariance for contours
    in the same parameter order as the focused and broad dictionaries.

    Arguments:
      info          = fully resolved Evaluate input with its fiducial override.
      reference_dir = directory of the saved Fisher reference.
      recenter      = explicitly shift its covariance proposal to the example
                      fiducial when saved centers differ.
      bounded       = use the saved bounded covariance for contours.

    Returns:
      (names, center, covariance): names is a list, center is length n,
      and covariance is n by n, in the sampled parameter units.

    Raises:
      ValueError when the saved Fisher columns, matrix or center cannot
      describe this example's sampled and fixed parameters.
    Side effects: none.
    """
    _, names, center, precision, _, _, _ = _sample_setup(
        info, reference_dir, recenter=recenter, bounded=bounded
    )
    covariance = np.linalg.inv(precision)
    return names, center, covariance


def point_source(info, reference_dir, *, recenter=False, bounded=False):
    """Describe a saved Fisher proposal's relation to the example.

    The caller prints this information with figures and saved points so a
    borrowed Fisher matrix cannot be mistaken for a forecast of the example.

    Arguments:
      info          = fully resolved Evaluate input with its fiducial override.
      reference_dir = directory of the saved Fisher reference.
      recenter      = explicitly allow a shifted covariance proposal.
      bounded       = use the saved bounded covariance as proposal.

    Returns:
      dict with absolute source directory, both likelihood names, a
      proposal_only flag, and prior-only, marginalized, and fixed names.

    Raises:
      ValueError when the saved Fisher columns, matrix or center cannot
      describe this example's sampled and fixed parameters.
    Side effects: none.
    """
    return _sample_setup(
        info, reference_dir, recenter=recenter, bounded=bounded
    )[-1]


def _inside_test_region(point, use_emulator, vary_mnu=False):
    """Check a joint point against the numerical tests' cosmology region.

    The project prior handles survey cuts. This additional common region
    keeps the draw inside the range used for CAMB and hybrid emulator tests.

    Arguments:
      point        = sampled and fixed cosmological coordinates as a dictionary.
      use_emulator = whether the example uses the tighter hybrid route.
      vary_mnu     = a CAMB-only run samples the neutrino mass from its prior.

    Returns:
      bool: whether all present coordinates lie in the test region.
    Side effects: none.
    """

    # Keep both CAMB and emulator test points in the common checked region.
    if "omegam" in point and not 0.2 < point["omegam"] < 0.475:
        return False
    if "As_1e9" in point and not 1.0 < point["As_1e9"] <= 3.5:
        return False
    if "H0" in point and not point["H0"] < 85.0:
        return False
    if "ns" in point and not 0.89 <= point["ns"] <= 1.04:
        return False

    # The baryon density check uses both omega_b and H0 when available.
    if "omegab" in point and "H0" in point:
        if not point["omegab"] * (point["H0"] / 100.0)**2 < 0.035:
            return False
    # Cobaya checks sampled masses against the full analysis prior. Hybrid
    # models and fixed-mass reference tests still require exactly 0.06 eV.
    if "mnu" in point and (use_emulator or not vary_mnu) and point["mnu"] != 0.06:
        return False

    # Dark-energy combinations have their own joint support limits.
    if "w" in point:
        if use_emulator:
            if not -1.35 <= point["w"] <= -0.01:
                return False
        elif not -2.0 < point["w"] <= -0.01:
            return False
    if "w0pwa" in point:
        if use_emulator:
            if not -3.0 <= point["w0pwa"] <= -0.7:
                return False
        elif not -3.0 <= point["w0pwa"] < -0.4:
            return False
    return True


def draw_points(
    info, reference_dir, *, count=25, seed=10137, recenter=False, bounded=False
):
    """Draw focused Fisher points and broad prior points jointly.

    The focused bank uses the saved projected Fisher precision and keeps 13
    points inside its joint 68% region and 12 in the outer 95% shell. A
    smaller count selects proportionate rows of that same fixed-seed bank.
    Coordinates missing from the Fisher proposal are drawn from their
    Cobaya priors with each focused point. Broad rows draw all sampled
    coordinates together from Cobaya's prior.
    Every candidate is checked against external hard cuts and the test
    region; a rejected candidate is replaced by the next seeded proposal.

    Arguments:
      info          = resolved Cobaya Evaluate input retaining
                      sampler.evaluate.override.
      reference_dir = matching saved Fisher reference directory.
      count         = number of rows per set, integer from 1 through 25.
      seed          = integer seed of both independent random streams.
      recenter      = explicitly shift a borrowed Fisher curvature to the
                      Evaluate fiducial; report point_source's approximation
                      label.
      bounded       = use the saved bounded covariance as the joint Gaussian
                      proposal rather than the inverse unbounded Fisher matrix.

    Returns:
      (focused, broad), two lists of count dictionaries of sampled Cobaya
      parameter values, with every sampled coordinate included.

    Raises:
      ValueError for a mismatched reference or exhausted draw budget.
    Side effects: none.
    """
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 25:
        raise ValueError(f"count={count!r} must be an integer from 1 through 25.")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed={seed!r} must be an integer.")
    prior, names, center, precision, bounds, missing, _ = _sample_setup(
        info, reference_dir, recenter=recenter, bounded=bounded
    )
    likelihoods = list(info.get("likelihood", {}).values())
    use_emulator = any(
        isinstance(options, dict) and options.get("use_emulator") == 2
        for options in likelihoods
    )
    fixed = {}
    for name, specification in info["params"].items():
        if isinstance(specification, dict):
            value = specification.get("value")
        else:
            value = specification
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            fixed[name] = float(value)
    prior_names = list(prior.params)
    focused_points = {}
    missing_generator = np.random.default_rng([seed, 2])
    # A separate random stream fills nuisance coordinates absent from the
    # borrowed Fisher proposal, without changing its Gaussian draw sequence.

    def check_prior_row(point):
        """Accept a joint row inside the Cobaya prior and test region."""
        if not _inside_test_region(fixed | point, use_emulator):
            return "test_region"
        prior_row = np.asarray([point[name] for name in prior_names])
        log_priors = prior.logps(x=prior_row)
        if not np.isfinite(log_priors).all():
            return "prior"
        if np.any(np.asarray(log_priors[1:]) != 0.0):
            raise ValueError(
                "An external prior has a finite nonzero weight; joint point "
                "drawing requires external hard cuts only."
            )
        return ""

    def check_focused_row(row):
        """Accept a focused row within saved bounds and the actual prior."""
        # Reject out-of-bound Gaussian rows before applying the full physical prior.
        if np.any(row < bounds[0]) or np.any(row > bounds[1]):
            return "bounds"
        if missing:
            prior_row = prior.sample(
                ignore_external=True, random_state=missing_generator
            )[0]
            point = dict(zip(prior_names, map(float, prior_row), strict=True))
        else:
            point = {}
        for name, value in zip(names, row, strict=True):
            point[name] = float(value)
        reason = check_prior_row(point)
        if reason == "":
            focused_points[row.tobytes()] = point
        return reason

    root = np.linalg.cholesky(precision)
    # The shared focused-row helper receives a factor of the precision;
    # its radius test then selects the joint inner and outer Fisher regions.
    proposal = {
        "kind": "gaussian",
        "center": center,
        "root": root,
        "root_of": "precision",
    }
    focused_draw = draw_focused_rows(
        proposal=proposal,
        check_row=check_focused_row,
        seed=seed,
    )
    inner_needed = round(count * FOCUSED_INNER / (FOCUSED_INNER + FOCUSED_SHELL))
    shell_needed = count - inner_needed
    inner_selected = 0
    shell_selected = 0
    focused = []
    for row, is_inner in zip(
        focused_draw["rows"], focused_draw["inner"], strict=True
    ):
        if is_inner:
            if inner_selected == inner_needed:
                continue
            inner_selected += 1
        else:
            if shell_selected == shell_needed:
                continue
            shell_selected += 1
        focused.append(focused_points[row.tobytes()])

    broad = []
    # Each broad row has its own seeded stream. Rejecting one prior proposal
    # therefore cannot change the later rows or the focused bank.
    for index in range(count):
        generator = np.random.default_rng([seed, 1, index])
        for _ in range(MAX_BROAD_PROPOSALS):
            row = prior.sample(ignore_external=True, random_state=generator)[0]
            point = dict(zip(prior_names, map(float, row), strict=True))
            if check_prior_row(point) == "":
                broad.append(point)
                break
        else:
            raise ValueError(
                f"Broad prior seed {index} exhausted {MAX_BROAD_PROPOSALS} "
                "proposals; "
                "check the project prior and Fisher bounds."
            )
    return focused, broad
