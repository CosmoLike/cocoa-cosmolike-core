"""Shared non-Limber scan driver bound to one project's settings scan."""

import argparse
from ctypes import CDLL
import math
import os
import resource
import shutil
import sys
import time
import traceback

import numpy as np


# The caps: the settings-scan reference (800), then 1.5x and 2x it, so a
# step of the cap is as large as the step 400 -> 600 -> 800 the settings
# scan already reports.
CAPS = (800, 1200, 1600)
# The radial-grid boosts: each doubles NL_Nchi. 4, 8 and 16 are the top
# of the boost scan's ladder (its reference is 8 and its finer reference
# 16), so these cells repeat the scan's best-converged grids.
BOOSTS = (4.0, 8.0, 16.0)
# The corner: the largest cap with the finest grid, the best-converged cell.
CORNER = (CAPS[-1], BOOSTS[-1])
# The cap whose cells enter the reference store (the most expensive ones).
STORED_CAP = CAPS[-1]
# The number of points: six points where the reference moved most keep a
# full run within minutes, and the record can list every value.
N_SELECTED = 6
# init_lmax_nonlimber refuses a cap below 32 (two blocks of 16 multipoles).
SMALLEST_CAP = 32
# set_nl_nchi refuses a radial-grid factor above 1024.
LARGEST_GRID_FACTOR = 1024.0

# The likelihood settings of the record, read back from the initialized
# likelihood: the MCMC settings every cell shares, and the cap, boost and
# tolerances the cells replace. lmax is the largest multipole of the C_l
# tables (Ntable.LMAX), the upper limit of the cap.
RECORDED_KEYS = (
    "accuracyboost",
    "integration_accuracy",
    "nonlimber_accuracyboost",
    "nonlimber_lowrank_gg",
    "adopt_limber_gg",
    "adopt_limber_gs",
    "lmax_nonlimber",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
    "nonlimber_zmax",
    "lmax",
)
RECORD_NAME = "nonlimber_reference_convergence.txt"
# The lines of the broad settings-scan record this script reads.
RECORD_POINTS_PREFIX = "# points: "
RECORD_STABILITY_PREFIX = "# reference stability: delta chi2 per point (h = held): "



class ReferenceConvergence:
    def __init__(self, scan, project_name, source_file, module_doc):
        self.scan = scan
        self.project_label = project_name
        self.source_file = source_file
        self.module_doc = module_doc

    def project_name(self):
        """Return the name of the project folder that holds this copy."""
        return os.path.basename(os.path.dirname(self.scan.TESTS_DIR))


    def cell_text(self,
        cell,  # (cap, boost)
    ):
        """Return "cap 800, boost 4" for a cell, the form of the record."""
        return f"cap {cell[0]}, boost {cell[1]:g}"


    def read_stability_record(self,
        path,  # the broad settings-scan record
        archive_sha256,  # SHA-256 of the points archive this run loads
        held,  # (n_points,) boolean held flags of the archive
    ):
        """Read the per-point cap-600-against-cap-800 delta chi2 of the record.

        The record must name the loaded archive by its SHA-256 digest, and its
        held-point marks must agree with the archive's held flags.

        Arguments:
          path           = the broad record (scan.RECORD_FILES["broad"]).
          archive_sha256 = the digest of the archive this run loads.
          held           = the archive's held flags, one per point.

        Returns:
          float64 array (n_points,): the record's value at every point.

        Raises:
          FileNotFoundError when the record is missing;
          ValueError when the record names another archive, has no per-point
          stability line, or lists another number of points or held flags.
        """
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"{path} is missing; run nonlimber_settings_scan.py --bank broad first",
            )
        # the summary line names the two caps the per-point values compare
        summary = (f"# reference stability: cap {self.scan.STABILITY_CAP} against the "
                   f"reference cap {self.scan.REFERENCE_CAP} ")
        record_sha256 = None
        stability = None
        has_summary = False
        with open(path) as f:
            for line in f:
                if line.startswith(summary):
                    has_summary = True
                if line.startswith(RECORD_POINTS_PREFIX):
                    # "... (sha256 <digest>), ..." -> the word after "sha256"
                    words = line.replace("(", " ").replace(")", " ").split()
                    if "sha256" in words:
                        record_sha256 = words[words.index("sha256") + 1].rstrip(",")
                if line.startswith(RECORD_STABILITY_PREFIX):
                    stability = line[len(RECORD_STABILITY_PREFIX):].split()
        if record_sha256 != archive_sha256:
            raise ValueError(
                f"{path} scores the points of archive sha256 {record_sha256}; this "
                f"run loads sha256 {archive_sha256}. Rerun nonlimber_settings_scan.py "
                "--bank broad on the current archive first",
            )
        if stability is None or not has_summary:
            raise ValueError(
                f"{path} lacks a line starting with {summary!r} or with "
                f"{RECORD_STABILITY_PREFIX!r}; rerun nonlimber_settings_scan.py --bank broad",
            )
        if len(stability) != len(held):
            raise ValueError(
                f"{path} lists {len(stability)} per-point values; the archive has "
                f"{len(held)} points",
            )
        values = np.zeros(len(stability))
        for row in range(len(stability)):
            text = stability[row]
            marked = text.endswith("h")
            if marked:
                text = text[:-1]
            if marked != bool(held[row]):
                raise ValueError(
                    f"{path}: row {row} is marked held={marked} in the record and "
                    f"held={bool(held[row])} in the archive; the rows disagree",
                )
            values[row] = float(text)
        return values


    def select_rows(self,
        values,  # (n_points,) the record's delta chi2 per point
        count,  # the number of rows to select
    ):
        """Return the rows with the largest values, largest first.

        A tie goes to the earlier row: the sort key is (-value, row), so equal
        values keep the archive order.

        Arguments:
          values = float array (n_points,), the record's delta chi2 per point.
          count  = number of rows to select, at most n_points.

        Returns:
          list of int, count rows of the archive.
        """
        keys = []
        for row in range(len(values)):
            keys.append((-float(values[row]), row))
        keys.sort()
        rows = []
        for position in range(count):
            rows.append(keys[position][1])
        return rows


    def grid_cells(self,
        settings_reference,  # (cap, boost) of the settings-scan reference
    ):
        """List the evaluated cells: the grid, cap-major, then the extra cell.

        The extra cell is the settings-scan reference when its boost (the
        example's own) is not one of BOOSTS.

        Returns:
          list of (cap, boost) tuples.
        """
        cells = []
        for cap in CAPS:
            for boost in BOOSTS:
                cells.append((cap, boost))
        if settings_reference not in cells:
            cells.append(settings_reference)
        return cells


    def check_cells(self,
        cells,  # list of (cap, boost)
        table_lmax,  # the likelihood's lmax (Ntable.LMAX)
        accuracy_boost,  # the likelihood's accuracyboost
    ):
        """Refuse a cell the compiled setters would reject, before any setter runs.

        init_lmax_nonlimber accepts 32 <= cap <= Ntable.LMAX and
        set_nl_nchi accepts a radial-grid factor (accuracyboost x boost,
        rounded up to a power of two) of at most 1024; both stop the process
        with exit(1) otherwise. Checking in Python first gives an error
        message instead of a dead MPI process.

        Arguments:
          cells          = list of (cap, boost) tuples.
          table_lmax     = the likelihood's lmax (Ntable.LMAX), the largest
                           allowed cap.
          accuracy_boost = the likelihood's accuracyboost, which multiplies the
                           boost in the radial-grid factor.

        Raises:
          ValueError naming the cell, the value and the allowed range.
        """
        for cap, boost in cells:
            if cap < SMALLEST_CAP or cap > table_lmax:
                raise ValueError(
                    f"cap {cap} is outside {SMALLEST_CAP} .. lmax = {table_lmax} "
                    "(Ntable.LMAX); raise the likelihood's lmax or drop the cap",
                )
            factor = accuracy_boost * boost
            rounded = 1.0
            if factor > 1.0:
                rounded = 2.0 ** math.ceil(math.log2(factor))
            if rounded > LARGEST_GRID_FACTOR:
                raise ValueError(
                    f"boost {boost:g} at accuracyboost {accuracy_boost:g} gives the "
                    f"radial-grid factor {rounded:g} > {LARGEST_GRID_FACTOR:g}",
                )


    def apply_cell(self,
        ci,  # the project's compiled interface
        cell,  # (cap, boost)
    ):
        """Send one cell to cosmolike: both exits off, the boost, then the cap.

        The boost and the cap setters both draw a new table nonce, so every
        cosmolike table rebuilds at the next data-vector request.

        Arguments:
          ci   = the project's compiled interface.
          cell = (cap, boost): lmax_nonlimber and nonlimber_accuracyboost.

        Returns:
          nothing; cosmolike's global non-Limber settings change.
        """
        ci.init_nonlimber_tolerance(
            gg_tol=0.0,
            gs_tol=0.0,
        )
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=cell[1])
        ci.init_lmax_nonlimber(lmax=cell[0])


    def apply_production(self,
        ci,  # the project's compiled interface
        production,  # {"cap", "boost", "gg_tol", "gs_tol"} of the likelihood
    ):
        """Send the likelihood's own cap, boost and tolerances back to cosmolike.

        Arguments:
          ci         = the project's compiled interface.
          production = dict with "cap", "boost", "gg_tol" and "gs_tol", the
                       likelihood's own values.

        Returns:
          nothing; cosmolike's global non-Limber settings change.
        """
        ci.init_nonlimber_tolerance(
            gg_tol=production["gg_tol"],
            gs_tol=production["gs_tol"],
        )
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=production["boost"])
        ci.init_lmax_nonlimber(lmax=production["cap"])


    def vector_at(self,
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        cell,  # (cap, boost)
    ):
        """Set one cell and return the data vector of the loaded cosmology.

        Arguments:
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.
          cell        = (cap, boost).

        Returns:
          float64 array (n_data,), masked entries 0.

        Raises:
          AssertionError when the vector is not finite.
        """
        self.apply_cell(
            ci=ci,
            cell=cell,
        )
        vector = np.array(read_vector(), dtype="float64")
        if not np.isfinite(vector).all():
            raise AssertionError(f"{self.cell_text(cell)}: the data vector is not finite")
        return vector


    def check_tolerances(self,
        ci,  # the project's compiled interface
        cells,  # list of (cap, boost)
    ):
        """Read back the early-exit tolerances in use at every cell.

        The cells must differ only in cap and radial grid, so the tolerances
        in use must be 0 (the exit off) at every cell.

        Arguments:
          ci    = the project's compiled interface.
          cells = list of (cap, boost) tuples.

        Returns:
          the record line of the check.

        Raises:
          AssertionError naming the cell whose tolerances are not 0.
        """
        for cell in cells:
            self.apply_cell(
                ci=ci,
                cell=cell,
            )
            gg_tol, gs_tol = ci.get_nonlimber_tolerance()
            if 0.0 != float(gg_tol) or 0.0 != float(gs_tol):
                raise AssertionError(
                    f"{self.cell_text(cell)}: tolerances in use (gg, gs) = ({gg_tol}, "
                    f"{gs_tol}), required (0, 0)",
                )
        return "early-exit tolerances in use (gg, gs) = (0, 0) at every cell, read back"


    def check_leftover_state(self,
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
    ):
        """Evaluate the smallest cell, then the corner, then the smallest again.

        Arguments:
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.

        Returns:
          the record line of the check.

        Raises:
          AssertionError when the two vectors of the smallest cell differ in
          any bit (a table kept the corner's cap or grid), or when the corner
          vector equals them (the setters did not force a rebuild).
        """
        smallest = (CAPS[0], BOOSTS[0])
        first = self.vector_at(
            ci=ci,
            read_vector=read_vector,
            cell=smallest,
        )
        other = self.vector_at(
            ci=ci,
            read_vector=read_vector,
            cell=CORNER,
        )
        again = self.vector_at(
            ci=ci,
            read_vector=read_vector,
            cell=smallest,
        )
        if np.array_equal(first, other):
            raise AssertionError(
                f"the corner ({self.cell_text(CORNER)}) gave the vector of "
                f"{self.cell_text(smallest)} bit for bit: the setters did not rebuild",
            )
        if not np.array_equal(first, again):
            largest = float(np.max(np.abs(first - again)))
            raise AssertionError(
                f"A/B/A: {self.cell_text(smallest)} after the corner differs from its "
                f"first vector by up to {largest:.3e}: a cached table keeps the "
                "corner's cap or grid, so the check is not valid",
            )
        return (f"A/B/A at the first point: {self.cell_text(smallest)}, then "
                f"{self.cell_text(CORNER)}, then {self.cell_text(smallest)}: the two vectors "
                "of the smallest cell are identical bit for bit; the corner differs")


    def check_applied(self,
        model,  # the Cobaya model, after one evaluation
        ci,  # the project's compiled interface
        threads,  # the requested OpenMP threads
        camb_physics,  # dict of checked CAMB settings, completed here
    ):
        """Check the OpenMP team and the N_eff CAMB applied; add N_eff to the record.

        Arguments:
          model        = the Cobaya model, after one evaluation (CAMB has run).
          ci           = the project's compiled interface.
          threads      = the requested OpenMP threads (OMP_NUM_THREADS).
          camb_physics = dict of the checked CAMB settings of the record.

        Raises:
          AssertionError when either differs from the requested value.

        Side effects:
          adds the key "N_eff applied" to camb_physics.
        """
        # CDLL opens the library already loaded, so this is the OpenMP team
        # in use
        native = CDLL(ci.__file__).omp_get_max_threads()
        if native != threads:
            raise AssertionError(
                f"cosmolike runs {native} OpenMP threads, OMP_NUM_THREADS asks {threads}",
            )
        # the first return value (CAMB's results object) is not needed
        unused_results, transfer = model.theory["camb.transfers"].get_CAMB_transfers()
        neff = float(transfer.Params.N_eff)
        required = self.scan.REQUIRED_CAMB_PHYSICS["nnu"]
        if 1e-6 < abs(neff - required):
            raise AssertionError(f"CAMB ran with N_eff = {neff}, the run requires {required}")
        camb_physics["N_eff applied"] = round(neff, 6)


    def scan_point(self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        point,  # {sampled name: value}
        cells,  # list of (cap, boost), the evaluation order
        production,  # the likelihood's own settings
        threads,  # OpenMP threads of the timed calls
        first,  # True at the first point of the process: the A/B/A check
        stored,  # {cell: stored vector of this point} for the stored cells
    ):
        """Evaluate one point with Cobaya once, then every cell without CAMB.

        Arguments:
          model       = the Cobaya model of the example.
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.

          point       = dict {sampled parameter name: value}.
          cells       = list of (cap, boost), the evaluation order.
          production  = dict with "cap", "boost", "gg_tol" and "gs_tol", the
                        likelihood's own values.
          stored      = {cell: vector of this point} for the cells read from
                        the reference store; these cells are not computed.

          threads     = OpenMP threads of the timed calls.
          first       = True at the first point of this process: run the A/B/A
                        check.

        Returns:
          (vectors, seconds, abba): {cell: float64 (n_data,)}; {cell: time of
          one data-vector computation [s], NaN when stored}; the A/B/A record
          line, or None after the first point.

        Raises:
          AssertionError when a vector is not finite, when the A/B/A check
          fails, or when the likelihood's settings, restored after the cells,
          do not give back the Cobaya vector bit for bit.
        """
        # the full evaluation (CAMB, then the likelihood) at the likelihood's
        # own settings; it loads the cosmology every cell below reuses
        self.apply_production(
            ci=ci,
            production=production,
        )
        self.scan.evaluate_point(
            model=model,
            point=point,
        )
        cobaya_vector = np.array(read_vector(), dtype="float64")
        abba = None
        if first:
            abba = self.check_leftover_state(
                ci=ci,
                read_vector=read_vector,
            )
        vectors = {}
        seconds = {}
        for cell in cells:
            if cell in stored:
                vectors[cell] = np.array(stored[cell], dtype="float64")
                seconds[cell] = np.nan
                continue
            self.apply_cell(
                ci=ci,
                cell=cell,
            )
            # some libraries reset the OpenMP team; every timed call starts
            # from the same thread count
            ci.set_omp_threads(n=threads)
            start = time.perf_counter()
            vector = read_vector()
            seconds[cell] = time.perf_counter() - start
            vectors[cell] = np.array(vector, dtype="float64")
            if not np.isfinite(vectors[cell]).all():
                raise AssertionError(f"{self.cell_text(cell)}: non-finite vector at {point}")
        self.apply_production(
            ci=ci,
            production=production,
        )
        returned = np.array(read_vector(), dtype="float64")
        if not np.array_equal(returned, cobaya_vector):
            raise AssertionError(
                f"the likelihood's settings {production}, restored, gave another "
                f"vector than the Cobaya evaluation at {point}: the setter path "
                "does not reproduce the likelihood",
            )
        return vectors, seconds, abba


    def delta_chi2(self,
        first,  # float64 (n_data,)
        second,  # float64 (n_data,)
        precision,  # (n_data, n_data) masked inverse covariance
    ):
        """Return (first - second)^T C^-1 (first - second).

        Arguments:
          first, second = float64 data vectors (n_data,).
          precision     = (n_data, n_data) masked inverse covariance C^-1.

        Returns:
          float, the delta chi2 of the two vectors.
        """
        difference = first - second
        return float(difference @ precision @ difference)


    def reference_key(self,
        store,  # the reference-store context
        inputs,  # the return value of scan.load_scan_inputs
        points,  # the selected points, in evaluation order
        cell,  # (cap, boost)
    ):
        """Return the store key of one stored cell.

        The key parts are those of the settings scan's reference: the resolved
        likelihood block (every class default filled) with the cell's cap and
        boost and both tolerances 0, the CAMB extra_args, the selected points
        and the physics digest.

        Arguments:
          store  = the reference-store context of reference_store.open_store.
          inputs = the return value of scan.load_scan_inputs.
          points = list of the selected points ({name: value}), in evaluation
                   order.
          cell   = (cap, boost) of the stored cell.

        Returns:
          the store key of reference_store.reference_key (a dict; its
          "reason" says whether a stored entry matches).
        """
        from copy import deepcopy
        from cobaya.input import update_info
        from shared_test_units import reference_store

        resolved = update_info(deepcopy(inputs["info"]))
        block = resolved["likelihood"][inputs["likelihood"]]
        block["lmax_nonlimber"] = cell[0]
        block["nonlimber_accuracyboost"] = cell[1]
        block["nonlimber_tolerance_gg"] = 0.0
        block["nonlimber_tolerance_gs"] = 0.0
        setting = {
            "likelihood": block,
            "camb": resolved["theory"]["camb"]["extra_args"],
        }
        physics = reference_store.physics_digest(
            info=resolved,
            cocoa_root=store["cocoa_root"],
        )
        return reference_store.reference_key(
            context=store,
            name=(f"nonlimber_reference_convergence/{inputs['example']}/"
                  f"{inputs['likelihood']}/cap{cell[0]}_boost{cell[1]:g}"),
            setting=setting,
            points=points,
            physics_sha256=physics,
        )


    def score_column(self,
        results,  # {point position: ({cell: vector}, {cell: seconds})}
        first,  # (cap, boost)
        second,  # (cap, boost)
        precision,  # (n_data, n_data) masked inverse covariance
    ):
        """Return delta chi2 (first, second) at every selected point.

        Arguments:
          results   = {point position: ({cell: vector}, {cell: seconds})}.
          first     = (cap, boost) of the first cell.
          second    = (cap, boost) of the second cell.
          precision = (n_data, n_data) masked inverse covariance C^-1.

        Returns:
          float64 array (n_selected,), in the order of the selected rows.
        """
        values = np.zeros(len(results))
        for index in range(len(results)):
            vectors = results[index][0]
            values[index] = self.delta_chi2(
                first=vectors[first],
                second=vectors[second],
                precision=precision,
            )
        return values


    def peak_memory_gb(self):
        """Return the peak resident memory of this process so far [GB].

        getrusage reports ru_maxrss in bytes on macOS and in kilobytes on
        Linux.
        """
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if "darwin" == sys.platform:
            return peak / 1e9
        return peak * 1024.0 / 1e9


    def value_columns(self,
        values,  # (n_selected,) delta chi2 per point
    ):
        """Return the table cells "max | median | v_1 | ... | v_K" (4 digits)."""
        cells = [f"{float(np.max(values)):.4g}", f"{float(np.median(values)):.4g}"]
        for value in values:
            cells.append(f"{float(value):.4g}")
        return " | ".join(cells)


    def write_record(self,
        header,  # list of header lines
        rows,  # the selected archive rows, the column order
        corner_rows,  # list of (cell, (n_selected,) delta chi2 against the corner)
        step_rows,  # list of (axis, fixed, step, (n_selected,) delta chi2)
        footer,  # list of lines after the tables
        record,  # path of the record
    ):
        """Print the two tables and write the record (the file is rewritten).

        Arguments:
          header      = list of header lines; each is written after "# ".
          rows        = the selected archive rows, the order of the value
                        columns.
          corner_rows = list of (cell, (n_selected,) delta chi2 against the
                        corner).
          step_rows   = list of (axis, fixed value, step, (n_selected,) delta
                        chi2), one per step along the cap or the boost axis.
          footer      = list of lines after the tables; each is written after
                        "# ".
          record      = path of the record.
        """
        row_titles = []
        for row in rows:
            row_titles.append(f"row {row}")
        lines = []
        for line in header:
            lines.append("# " + line)
        lines.append("")
        lines.append(f"| cap | boost | against the corner: max | median | "
                     f"{' | '.join(row_titles)} |")
        lines.append("|---" * (4 + len(rows)) + "|")
        for cell, values in corner_rows:
            lines.append(f"| {cell[0]} | {cell[1]:g} | {self.value_columns(values)} |")
        lines.append("")
        lines.append(f"| axis | at | step | max | median | {' | '.join(row_titles)} |")
        lines.append("|---" * (5 + len(rows)) + "|")
        for axis, fixed, step, values in step_rows:
            lines.append(f"| {axis} | {fixed} | {step} | {self.value_columns(values)} |")
        lines.append("")
        for line in footer:
            lines.append("# " + line)
        text = "\n".join(lines) + "\n"
        print(text, flush=True)
        os.makedirs(os.path.dirname(record), exist_ok=True)
        with open(record, "w") as f:
            f.write(text)
        print(f"record written: {record}", flush=True)


    def summarize(self,
        gathered,  # one (results, failure, A/B/A line, CAMB settings) per process
        inputs,  # the return value of scan.load_scan_inputs
        selection,  # dict: "rows", "values", "record", "record_sha256"
        cells,  # the evaluated cells
        settings_reference,  # (cap, boost) of the settings-scan reference
        precision,  # (n, n) masked inverse covariance
        store_use,  # (store, keys, stored) of the stored cells
        context,  # dict of the header facts: recorded, tolerance_line, ...
    ):
        """Score the cells, store the largest-cap cells and write the record (rank 0).

        Arguments:
          gathered           = list with one (results, failure, A/B/A line,
                               CAMB settings) per process; failure = None or
                               the error text of the process.
          inputs             = the return value of scan.load_scan_inputs.
          selection          = dict with "rows", "values", "record" and
                               "record_sha256" of the point rule.
          cells              = list of the evaluated (cap, boost) cells.
          settings_reference = (cap, boost) of the settings-scan reference.
          precision          = (n_data, n_data) masked inverse covariance C^-1.

          store_use          = (store, keys, stored): the store context, the
                               store key and the stored entry (or None) of
                               each stored cell.
          context            = dict of the header facts: camb_physics,
                               recorded, tolerance_line, cap_line, space,
                               threads, size and record.

        Raises:
          RuntimeError when a process failed or a point has no result.

        Side effects:
          saves the stored cells this run computed into the reference store;
          writes and prints the record; prints the times.
        """
        from shared_test_units import reference_store

        rows = selection["rows"]
        n_selected = len(rows)
        results = {}
        abba_line = None
        camb_physics = context["camb_physics"]
        for part in gathered:
            (
                part_results,
                part_failure,
                part_abba,
                part_physics,
            ) = part
            if part_failure is not None:
                raise RuntimeError(f"the run failed: {part_failure}")
            results.update(part_results)
            if part_abba is not None:
                abba_line = part_abba
                camb_physics = part_physics
        if len(results) != n_selected:
            raise RuntimeError(f"{n_selected - len(results)} points have no result")

        # Step 1: the cells against the corner (the corner itself scores 0 and
        # is left out), then the steps along each axis.
        corner_rows = []
        for cell in cells:
            if CORNER == cell:
                continue
            values = self.score_column(
                results=results,
                first=cell,
                second=CORNER,
                precision=precision,
            )
            corner_rows.append((cell, values))
        step_rows = []
        for boost in BOOSTS:
            for position in range(len(CAPS) - 1):
                low = (CAPS[position], boost)
                high = (CAPS[position + 1], boost)
                values = self.score_column(
                    results=results,
                    first=low,
                    second=high,
                    precision=precision,
                )
                step_rows.append((
                    "cap",
                    f"boost {boost:g}",
                    f"{low[0]} -> {high[0]}",
                    values,
                ))
        for cap in CAPS:
            for position in range(len(BOOSTS) - 1):
                low = (cap, BOOSTS[position])
                high = (cap, BOOSTS[position + 1])
                values = self.score_column(
                    results=results,
                    first=low,
                    second=high,
                    precision=precision,
                )
                step_rows.append((
                    "boost",
                    f"cap {cap}",
                    f"{low[1]:g} -> {high[1]:g}",
                    values,
                ))

        # Step 2: the stored cells computed in this run enter the store.
        store, keys, stored = store_use
        mask = reference_store.mask_from_precision(precision=precision)
        for cell in keys:
            if stored[cell] is None:
                vectors = []
                for index in range(n_selected):
                    vectors.append(results[index][0][cell])
                reference_store.save(
                    context=store,
                    key=keys[cell],
                    vectors=np.vstack(vectors),
                    precision=precision,
                    mask=mask,
                )

        # Step 3: the "converged?" lines: the last step of each axis, at every
        # value of the other axis; numbers only.
        last_cap = []
        for boost in BOOSTS:
            values = self.score_column(
                results=results,
                first=(CAPS[-2], boost),
                second=(CAPS[-1], boost),
                precision=precision,
            )
            last_cap.append(f"boost {boost:g}: max {float(np.max(values)):.4g}, "
                            f"median {float(np.median(values)):.4g}")
        last_boost = []
        for cap in CAPS:
            values = self.score_column(
                results=results,
                first=(cap, BOOSTS[-2]),
                second=(cap, BOOSTS[-1]),
                precision=precision,
            )
            last_boost.append(f"cap {cap}: max {float(np.max(values)):.4g}, "
                              f"median {float(np.median(values)):.4g}")
        reference_values = self.score_column(
            results=results,
            first=settings_reference,
            second=CORNER,
            precision=precision,
        )

        # Step 4: the record.
        camb_text = []
        for key in camb_physics:
            camb_text.append(f"{key} {camb_physics[key]}")
        likelihood_text = []
        for key in context["recorded"]:
            likelihood_text.append(f"{key} {context['recorded'][key]}")
        selected_text = []
        for position in range(n_selected):
            row = rows[position]
            selected_text.append(f"row {row} ({selection['values'][row]:.4g})")
        cap_text = []
        for cap in CAPS:
            cap_text.append(f"{cap}")
        boost_text = []
        for boost in BOOSTS:
            boost_text.append(f"{boost:g}")
        n_points = len(inputs["points"])
        header = [
            f"non-Limber reference convergence: {self.project_name()} {inputs['example']} "
            f"({context['space']} space): cap and radial grid of the settings-scan "
            "reference",
            "script: tests/data_vector/nonlimber_reference_convergence.py",
            f"configuration: {inputs['configuration']}, the N-random-models example",
            f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
            f"{n_points} broad points; rows counted from 0",
            f"rule: the {n_selected} rows with the largest cap-{self.scan.STABILITY_CAP}-against-"
            f"cap-{self.scan.REFERENCE_CAP} delta chi2 of {selection['record']} (sha256 "
            f"{selection['record_sha256']}, per-point reference-stability line); a tie "
            "goes to the earlier row",
            "selected rows (record value): " + ", ".join(selected_text),
            "CAMB: " + ", ".join(camb_text),
            "likelihood (the MCMC settings every cell shares, read back; each cell "
            "replaces the cap, the boost and the tolerances): " + ", ".join(likelihood_text),
            context["tolerance_line"],
            context["cap_line"],
            f"grid: lmax_nonlimber {', '.join(cap_text)} x nonlimber_accuracyboost "
            f"{', '.join(boost_text)}, both early exits off; corner {self.cell_text(CORNER)}",
            "the boost sets only the radial grid, NL_Nchi = 511 m + 1 with m = "
            "accuracyboost x boost rounded up to a power of two (cosmolike set_nl_nchi)",
            f"threads: {context['threads']} OpenMP per process, "
            f"{context['size']} process(es)",
            "delta chi2 (a, b) = (d_a - d_b)^T C^-1 (d_a - d_b), C^-1 the masked "
            "inverse covariance; values with 4 significant digits",
            abba_line,
        ]
        footer = [
            f"settings-scan reference ({self.cell_text(settings_reference)}, the example's "
            f"boost) against the corner: max {float(np.max(reference_values)):.4g}, "
            f"median {float(np.median(reference_values)):.4g}",
            f"converged? cap axis, last step {CAPS[-2]} -> {CAPS[-1]}: "
            + "; ".join(last_cap) + "; reported, no limit applied",
            f"converged? boost axis, last step {BOOSTS[-2]:g} -> {BOOSTS[-1]:g}: "
            + "; ".join(last_boost) + "; reported, no limit applied",
        ]
        footer.extend(reference_store.usage_lines(context=store))
        self.write_record(
            header=header,
            rows=rows,
            corner_rows=corner_rows,
            step_rows=step_rows,
            footer=footer,
            record=context["record"],
        )

        # Step 5: the times, printed only (they change with the machine load).
        print("time of one data-vector computation per cell [ms], mean over the "
              "points this run computed:", flush=True)
        for cell in cells:
            times = []
            for index in range(n_selected):
                times.append(results[index][1][cell])
            times = np.array(times)
            if np.isnan(times).all():
                print(f"  {self.cell_text(cell)}: stored, not timed", flush=True)
                continue
            print(f"  {self.cell_text(cell)}: {1000.0 * np.nanmean(times):.1f}", flush=True)


    def dry_run(self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        point,  # the first selected point
        cells,  # the evaluated cells
        production,  # the likelihood's own settings
        threads,  # OpenMP threads
        camb_physics,  # dict of checked CAMB settings
        n_selected,  # number of selected points
    ):
        """Check every cell and time one evaluation of each at one point.

        Steps: the Cobaya evaluation at the likelihood's settings, the run-time
        checks (OpenMP team, N_eff), the A/B/A check, one untimed pass over the
        cells (each accepted by the setters, each vector finite), one timed
        pass, then the likelihood's settings restored and compared with the
        Cobaya vector bit for bit. Nothing is written.

        Arguments:
          model        = the Cobaya model of the example.
          ci           = the project's compiled interface.
          read_vector  = zero-argument function returning the masked theory
                         vector.

          point        = dict {sampled parameter name: value}, the first
                         selected point.
          cells        = list of the evaluated (cap, boost) cells.
          production   = dict with "cap", "boost", "gg_tol" and "gs_tol", the
                         likelihood's own values.

          threads      = OpenMP threads.
          camb_physics = dict of the checked CAMB settings; check_applied adds
                         "N_eff applied".
          n_selected   = number of selected points, for the run-time estimate.

        Raises:
          AssertionError from the checks, or when the restored settings do not
          give back the Cobaya vector bit for bit.
        """
        start = time.perf_counter()
        self.apply_production(
            ci=ci,
            production=production,
        )
        self.scan.evaluate_point(
            model=model,
            point=point,
        )
        cobaya_seconds = time.perf_counter() - start
        cobaya_vector = np.array(read_vector(), dtype="float64")
        self.check_applied(
            model=model,
            ci=ci,
            threads=threads,
            camb_physics=camb_physics,
        )
        print(f"N_eff applied by CAMB: {camb_physics['N_eff applied']}", flush=True)
        abba_start = time.perf_counter()
        print(self.check_leftover_state(ci=ci, read_vector=read_vector), flush=True)
        abba_seconds = time.perf_counter() - abba_start
        for cell in cells:
            self.vector_at(
                ci=ci,
                read_vector=read_vector,
                cell=cell,
            )
            print(f"  accepted: {self.cell_text(cell)} (finite vector)", flush=True)
        timing = {}
        for cell in cells:
            self.apply_cell(
                ci=ci,
                cell=cell,
            )
            ci.set_omp_threads(n=threads)
            start = time.perf_counter()
            read_vector()
            timing[cell] = time.perf_counter() - start
        self.apply_production(
            ci=ci,
            production=production,
        )
        returned = np.array(read_vector(), dtype="float64")
        if not np.array_equal(returned, cobaya_vector):
            raise AssertionError("the likelihood's settings, restored, gave another "
                                 "vector than the Cobaya evaluation")
        print(f"first point: Cobaya evaluation (CAMB + likelihood) {cobaya_seconds:.2f} s; "
              f"A/B/A check {abba_seconds:.2f} s", flush=True)
        per_point = cobaya_seconds
        for cell in cells:
            per_point = per_point + timing[cell]
            ratio = timing[cell] / timing[(CAPS[0], BOOSTS[0])]
            print(f"  {self.cell_text(cell)}: {1000.0 * timing[cell]:.1f} ms, "
                  f"{ratio:.2f} x {self.cell_text((CAPS[0], BOOSTS[0]))}", flush=True)
        # every cell computed (no stored cell), plus one A/B/A per process
        for size in (1, 2):
            share = math.ceil(n_selected / size)
            estimate = share * per_point + abba_seconds
            print(f"estimate with {size} process(es) of {threads} threads: "
                  f"{share} points each, about {estimate / 60.0:.1f} min after the "
                  "model build", flush=True)
        print(f"peak resident memory of this process: {self.peak_memory_gb():.2f} GB "
              "(the corner sets it; each MPI process needs about as much)", flush=True)
        print("dry run: nothing written", flush=True)


    def main(self):
        """Run the convergence check (or the dry run).

        Returns:
          the exit status: 0 once every point has a result (no limit applied).
        """
        parser = argparse.ArgumentParser(description=self.module_doc.split("\n")[0])
        parser.add_argument("--output-dir", default=None,
                            help="folder of the record (default "
                                 "chains/nonlimber_reference_convergence)")
        parser.add_argument("--recompute-references", action="store_true",
                            help=f"compute the cap-{STORED_CAP} cells again")
        parser.add_argument("--dry-run", action="store_true",
                            help="check every cell and time each at the first "
                                 "point; write nothing")
        parser.add_argument("--mpi", action="store_true",
                            help="split the points over the MPI processes of mpirun")
        args = parser.parse_args()
        output_dir = args.output_dir
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(self.scan.TESTS_DIR), "chains",
                                      "nonlimber_reference_convergence")
        record = os.path.join(os.path.abspath(output_dir), RECORD_NAME)
        if args.dry_run and args.mpi:
            parser.error("--dry-run runs in one process; drop --mpi")
        communicator = None
        rank = 0
        size = 1
        if args.mpi:
            from mpi4py import MPI

            communicator = MPI.COMM_WORLD
            rank = communicator.Get_rank()
            size = communicator.Get_size()
        else:
            # the launchers of Open MPI, MPICH, PMIx and MVAPICH set one of
            # these; without --mpi every process would repeat the run
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                        "MV2_COMM_WORLD_SIZE"):
                if 1 < int(os.environ.get(key, "1")):
                    parser.error("use --mpi under mpirun")
        threads = int(os.environ["OMP_NUM_THREADS"])

        # Step 1: the configuration, the broad points, the CAMB physics check
        # (golden rule 13) and the point rule, before the model is built.
        self.scan.prepare_environment()
        inputs = self.scan.load_scan_inputs(bank="broad")
        camb_physics = self.scan.check_camb_physics(
            info=inputs["info"],
            configuration=inputs["configuration"],
        )
        record_path = self.scan.RECORD_FILES["broad"]
        values = self.read_stability_record(
            path=record_path,
            archive_sha256=inputs["archive_sha256"],
            held=inputs["held"],
        )
        rows = self.select_rows(
            values=values,
            count=N_SELECTED,
        )
        points = []
        for row in rows:
            points.append(inputs["points"][row])
        selection = {
            "rows": rows,
            "values": values,
            "record": self.scan.project_relative(record_path),
            "record_sha256": self.scan.sha256_of_file(record_path),
        }
        if 0 == rank:
            for row in rows:
                print(f"selected row {row}: record delta chi2 {values[row]:.4g}", flush=True)

        # Step 2: the stored cells; rank 0 looks them up, every process
        # receives them.
        stored_cells = []
        for boost in BOOSTS:
            stored_cells.append((STORED_CAP, boost))
        store = None
        keys = {}
        stored = {}
        for cell in stored_cells:
            stored[cell] = None
        if 0 == rank:
            from shared_test_units import reference_store

            store = reference_store.open_store(
                tests_dir=self.scan.TESTS_DIR,
                producer=os.path.abspath(self.source_file),
                recompute=args.recompute_references,
            )
            for cell in stored_cells:
                keys[cell] = self.reference_key(
                    store=store,
                    inputs=inputs,
                    points=points,
                    cell=cell,
                )
                stored[cell] = reference_store.lookup(context=store, key=keys[cell])
                print(f"reference store, {self.cell_text(cell)}: {keys[cell]['reason']}",
                      flush=True)
        if communicator is not None:
            # bcast sends rank 0's dict to every process; on the other ranks it
            # replaces their own dict, which holds None for every cell
            stored = communicator.bcast(stored, root=0)

        # Step 3: the model, the settings every cell shares and the checks.
        local = {}
        failure = None
        abba_line = None
        with self.scan.build_model(info=inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            sampled = set(model.parameterization.sampled_params())
            if sampled != set(points[0]):
                raise AssertionError(
                    "the stored points and the model sample different parameters: "
                    f"only in the model {sorted(sampled - set(points[0]))}, only in "
                    f"the points {sorted(set(points[0]) - sampled)}",
                )
            recorded = {}
            for key in RECORDED_KEYS:
                if not hasattr(like, key):
                    raise AttributeError(
                        f"the likelihood {inputs['likelihood']} has no {key}",
                    )
                recorded[key] = getattr(like, key)
            production = {
                "cap": int(recorded["lmax_nonlimber"]),
                "boost": float(recorded["nonlimber_accuracyboost"]),
                "gg_tol": float(recorded["nonlimber_tolerance_gg"]),
                "gs_tol": float(recorded["nonlimber_tolerance_gs"]),
            }
            # the settings scan's reference: cap REFERENCE_CAP at the example's
            # own boost (it scans only the cap and the tolerances)
            settings_reference = (self.scan.REFERENCE_CAP, production["boost"])
            cells = self.grid_cells(settings_reference=settings_reference)
            self.check_cells(
                cells=cells,
                table_lmax=int(recorded["lmax"]),
                accuracy_boost=float(recorded["accuracyboost"]),
            )
            cap_line = (f"caps checked before the setters: {SMALLEST_CAP} <= cap <= lmax "
                        f"= {int(recorded['lmax'])} (Ntable.LMAX, the init_lmax_nonlimber "
                        "range)")
            (
                ci,
                read_vector,
                precision,
                space,
            ) = self.scan.vector_reader(model=model)
            for cell in stored:
                if stored[cell] is not None:
                    from shared_test_units import reference_store

                    reference_store.check_entry(
                        entry=stored[cell],
                        precision=precision,
                        mask=reference_store.mask_from_precision(precision=precision),
                        count=len(points),
                    )
            tolerance_line = self.check_tolerances(
                ci=ci,
                cells=cells,
            )
            cell_list = []
            for cell in cells:
                cell_list.append(f"({cell[0]}, {cell[1]:g})")
            if 0 == rank:
                print(f"plan: {len(points)} broad points ({inputs['archive']}), {space} "
                      f"space, cells (cap, boost) {', '.join(cell_list)}, {threads} "
                      f"OpenMP threads x {size} process(es); record {record}", flush=True)
                likelihood_text = []
                for key in recorded:
                    likelihood_text.append(f"{key} {recorded[key]}")
                print("likelihood: " + ", ".join(likelihood_text), flush=True)
                camb_text = []
                for key in camb_physics:
                    camb_text.append(f"{key} {camb_physics[key]}")
                print("CAMB: " + ", ".join(camb_text), flush=True)
                print(cap_line, flush=True)
                print(tolerance_line, flush=True)
            if args.dry_run:
                self.dry_run(
                    model=model,
                    ci=ci,
                    read_vector=read_vector,
                    point=points[0],
                    cells=cells,
                    production=production,
                    threads=threads,
                    camb_physics=camb_physics,
                    n_selected=len(points),
                )
                return 0

            # Step 4: this process's points: rank, rank + size, ... Every MPI
            # process runs this same code; the stride hands each point to
            # exactly one process.
            try:
                for index in range(rank, len(points), size):
                    start = time.perf_counter()
                    row_stored = {}
                    for cell in stored:
                        if stored[cell] is not None:
                            row_stored[cell] = stored[cell]["vectors"][index]
                    (
                        vectors,
                        seconds,
                        abba,
                    ) = self.scan_point(
                        model=model,
                        ci=ci,
                        read_vector=read_vector,
                        point=points[index],
                        cells=cells,
                        production=production,
                        threads=threads,
                        first=(0 == len(local)),
                        stored=row_stored,
                    )
                    if abba is not None:
                        abba_line = abba
                        self.check_applied(
                            model=model,
                            ci=ci,
                            threads=threads,
                            camb_physics=camb_physics,
                        )
                    local[index] = (vectors, seconds)
                    print(f"  rank {rank}: point {index + 1}/{len(points)} (row "
                          f"{rows[index]}, {time.perf_counter() - start:.1f} s, peak "
                          f"memory {self.peak_memory_gb():.2f} GB)", flush=True)
            except Exception as error:
                if communicator is None:
                    raise
                # every process must reach the gather below, or the others wait
                traceback.print_exc()
                failure = f"rank {rank}: {type(error).__name__}: {error}"

        # Step 5: rank 0 scores and writes the record. gather is a collective
        # call: every process sends its tuple, rank 0 receives the list of all
        # of them (in rank order) and the others receive None.
        gathered = [(local, failure, abba_line, camb_physics)]
        if communicator is not None:
            gathered = communicator.gather(gathered[0], root=0)
        status = 0
        if 0 == rank:
            try:
                self.summarize(
                    gathered=gathered,
                    inputs=inputs,
                    selection=selection,
                    cells=cells,
                    settings_reference=settings_reference,
                    precision=precision,
                    store_use=(store, keys, stored),
                    context={
                        "camb_physics": camb_physics,
                        "recorded": recorded,
                        "tolerance_line": tolerance_line,
                        "cap_line": cap_line,
                        "space": space,
                        "threads": threads,
                        "size": size,
                        "record": record,
                    },
                )
            except Exception:
                if communicator is None:
                    raise
                # the other processes wait in the broadcast below; -1 tells
                # them to stop with an error instead of waiting forever
                traceback.print_exc()
                status = -1
        if communicator is not None:
            status = communicator.bcast(status, root=0)
        if 0 > status:
            raise RuntimeError("rank 0 could not summarize the run (traceback above)")
        return status
