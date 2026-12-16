"""Split survey prediction distances among active data-vector blocks.

Each full masked vector retains the native block positions. A diagonal term
uses the corresponding block of the full precision matrix; a signed cross
term uses the precision between two blocks. Their sum is the joint distance.
"""

import numpy as np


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
