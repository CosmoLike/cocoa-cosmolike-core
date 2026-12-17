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


# The candidates, in the order the selection walks them (cheapest first).
CANDIDATES = (1.0, 2.0, 4.0)
# The reference: twice the grid density of the largest candidate.
REFERENCE = 8.0
# The finer reference: reports the error of the reference (no limit).
FINER = 16.0
# The samples that evaluate FINER at every point. One boost-16 evaluation
# costs about 1.8x a boost-8 one (dry run, 5 threads), below the 5x at
# which only the focused sample would evaluate it.
FINER_BANKS = ("focused", "broad")

# The likelihood settings of the record, read back from the initialized
# likelihood: everything the rows share, and the boost the example ships.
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
)
RECORD_NAMES = {
    "focused": "nonlimber_boost_scan_focused.txt",
    "broad": "nonlimber_boost_scan.txt",
}
# The record line of the focused choice; the broad run reads it back.
MCMC_PREFIX = "# selected MCMC setting: nonlimber_accuracyboost "



class BoostScan:
    def __init__(self, scan, project_name, source_file, module_doc):
        self.scan = scan
        self.project_name = project_name
        self.source_file = source_file
        self.module_doc = module_doc

    def vector_at(self,
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        boost,  # nonlimber_accuracyboost
    ):
        """Set the boost and return the data vector of the loaded cosmology.

        init_nonlimber_accuracy_boost redraws the table nonce, so the vector
        comes from rebuilt tables, as at a new MCMC step.

        Arguments:
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.
          boost       = float, the nonlimber_accuracyboost to install.

        Returns:
          float64 array (n_data,), masked entries 0.
        """
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=boost)
        return np.array(read_vector(), dtype="float64")


    def check_leftover_state(self,
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
    ):
        """Evaluate boost 1, then the reference, then 1 again (A/B/A).

        Arguments:
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.

        Returns:
          the record line of the check.

        Raises:
          AssertionError when the two boost-1 vectors differ in any bit (a
          table kept the reference grid), or when the reference vector equals
          them (the setter did not force a rebuild).
        """
        first = self.vector_at(ci=ci, read_vector=read_vector, boost=CANDIDATES[0])
        other = self.vector_at(ci=ci, read_vector=read_vector, boost=REFERENCE)
        again = self.vector_at(ci=ci, read_vector=read_vector, boost=CANDIDATES[0])
        if np.array_equal(first, other):
            raise AssertionError(
                f"boost {REFERENCE:g} gave the boost-{CANDIDATES[0]:g} vector bit "
                "for bit: init_nonlimber_accuracy_boost did not rebuild the tables",
            )
        if not np.array_equal(first, again):
            largest = float(np.max(np.abs(first - again)))
            raise AssertionError(
                f"A/B/A: boost {CANDIDATES[0]:g} after {REFERENCE:g} differs from "
                f"the first boost-{CANDIDATES[0]:g} vector by up to {largest:.3e}: "
                "a cached table keeps the old grid, so the scan is not valid",
            )
        return (f"A/B/A at the first point: boosts {CANDIDATES[0]:g}, {REFERENCE:g}, "
                f"{CANDIDATES[0]:g}: the two boost-{CANDIDATES[0]:g} vectors are "
                f"identical bit for bit; boost {REFERENCE:g} differs from them")


    def scan_point(self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        point,  # {sampled name: value}
        boosts,  # the evaluated values, in table order
        production,  # the likelihood's own nonlimber_accuracyboost
        rotation,  # position of the first timed value
        threads,  # OpenMP threads of the timed calls
        first,  # True at the first point of the process: A/B/A and a warm-up
        stored,  # {boost: stored vector of this point, or None}
    ):
        """Evaluate one point with Cobaya once, then every boost without CAMB.

        The order of the timed boosts rotates from point to point, so an order
        effect spreads over all of them; the first point runs one untimed pass
        first, so first-time allocations stay out of the times.

        Arguments:
          model       = the Cobaya model of the example.
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.

          point       = dict {sampled parameter name: value}.
          boosts      = list of the evaluated boosts, in table order.
          production  = float, the likelihood's own nonlimber_accuracyboost.
          stored      = {boost: vector of this point read from the reference
                        store, or None (computed here)}.

          rotation    = index into boosts of the first timed value.
          threads     = OpenMP threads of the timed calls.
          first       = True at the first point of this process: run the A/B/A
                        check and one untimed warm-up pass.

        Returns:
          (vectors, seconds, abba): {boost: float64 (n_data,)}; {boost: time
          of one data-vector computation [s], NaN when stored}; the A/B/A
          record line, or None after the first point.

        Raises:
          AssertionError when a vector is not finite, when the A/B/A check
          fails, or when the likelihood's boost, restored after the scan, does
          not give back the Cobaya vector bit for bit.
        """
        # the full evaluation (CAMB, then the likelihood) at the likelihood's
        # own boost; it loads the cosmology every boost below reuses
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=production)
        self.scan.evaluate_point(model=model, point=point)
        cobaya_vector = np.array(read_vector(), dtype="float64")
        abba = None
        if first:
            abba = self.check_leftover_state(ci=ci, read_vector=read_vector)
            for boost in boosts:
                if stored[boost] is None:
                    self.vector_at(ci=ci, read_vector=read_vector, boost=boost)
        vectors = {}
        seconds = {}
        for step in range(len(boosts)):
            # the modulo wraps the index: rotation 2 of 5 boosts times the
            # boosts in the order 2, 3, 4, 0, 1
            boost = boosts[(rotation + step) % len(boosts)]
            if stored[boost] is not None:
                vectors[boost] = np.array(stored[boost], dtype="float64")
                seconds[boost] = np.nan
                continue
            ci.init_nonlimber_accuracy_boost(nonlimber_boost=boost)
            # some libraries reset the OpenMP team; every timed call starts
            # from the same thread count
            ci.set_omp_threads(n=threads)
            start = time.perf_counter()
            vector = read_vector()
            seconds[boost] = time.perf_counter() - start
            vectors[boost] = np.array(vector, dtype="float64")
            if not np.isfinite(vectors[boost]).all():
                raise AssertionError(f"boost {boost:g}: non-finite vector at {point}")
        returned = self.vector_at(ci=ci, read_vector=read_vector, boost=production)
        if not np.array_equal(returned, cobaya_vector):
            raise AssertionError(
                f"the likelihood's boost {production:g}, restored, gave another "
                f"vector than the Cobaya evaluation at {point}: the setter path "
                "does not reproduce the likelihood",
            )
        return vectors, seconds, abba


    def select_boost(self,
        deltas,  # (n_points, n_boosts) delta chi2 against the reference
        boosts,  # the evaluated values, the column order of deltas
        lower_bound,  # the smallest candidate allowed
    ):
        """Return the first candidate >= lower_bound passing at every point, or None.

        Arguments:
          deltas      = (n_points, n_boosts) delta chi2 against the reference.
          boosts      = list of the evaluated boosts, the column order of
                        deltas.
          lower_bound = float, the smallest candidate allowed.
        """
        for candidate in CANDIDATES:
            if candidate < lower_bound:
                continue
            column = deltas[:, boosts.index(candidate)]
            if np.all(column < self.scan.DELTA_CHI2_LIMIT):
                return candidate
        return None


    def apply_selection(self,
        source,  # a focused record of this scan
        yamls,  # the working copies of a test run (RUN/yamls)
        change_log,  # tab-separated log of every yaml change, or None
    ):
        """Write the MCMC setting of a focused record into the working copies.

        apply_selected_settings.apply_working writes nonlimber_accuracyboost into
        every block of the classes with non-Limber spectra
        (nonlimber_settings_scan.NONLIMBER_DEFAULTS).

        Arguments:
          source     = the focused record (nonlimber_boost_scan_focused.txt).
          yamls      = the working copies of the run.
          change_log = the run's working_changes.tsv, or None.

        Returns:
          0.

        Raises:
          ValueError when the record names no selected MCMC setting.
        """
        # apply_selected_settings.py sits next to this script (the folder
        # Python puts first on the import path when it runs a script)
        from apply_selected_settings import apply_working

        value = None
        with open(source) as f:
            for line in f:
                if line.startswith(MCMC_PREFIX):
                    value = line[len(MCMC_PREFIX):].split()[0]
        if value is None or "none" == value:
            raise ValueError(f"{source} names no selected MCMC setting; rerun --bank focused")
        made = apply_working(
            folder=yamls,
            likelihoods=self.scan.NONLIMBER_DEFAULTS,
            values={"nonlimber_accuracyboost": float(value)},
            selection="nonlimber_boost_scan.py --bank focused",
            change_log=change_log,
        )
        print(f"working copies: MCMC nonlimber_accuracyboost {value} ({len(made)} yaml "
              f"lines changed in {yamls})", flush=True)
        return 0


    def mcmc_lower_bound(self,
        output_dir,  # folder of the records
        example_value,  # the example's nonlimber_accuracyboost
    ):
        """Return (lower bound, its source) of the postprocessing selection.

        The bound is the MCMC setting of the focused record in output_dir.
        Without that record, or when it selected nothing, the bound is the
        example's own value, and the returned text says so.

        Arguments:
          output_dir    = folder of the records.
          example_value = float, the example's nonlimber_accuracyboost.
        """
        path = os.path.join(output_dir, RECORD_NAMES["focused"])
        if os.path.isfile(path):
            with open(path) as f:
                for line in f:
                    if not line.startswith(MCMC_PREFIX):
                        continue
                    value = line[len(MCMC_PREFIX):].split()[0]
                    if "none" != value:
                        return float(value), f"the MCMC setting of {RECORD_NAMES['focused']}"
        return example_value, (f"the example's value: {RECORD_NAMES['focused']} is "
                               "absent or selects nothing")


    def reference_key(self,
        store,  # the reference-store context
        inputs,  # the return value of scan.load_scan_inputs
        boost,  # REFERENCE or FINER
    ):
        """Return the store key of one reference value.

        The key parts are those of the settings scan's reference: the resolved
        likelihood block (every class default filled) with the reference
        boost, the CAMB extra_args, the points and the physics digest.

        Arguments:
          store  = the reference-store context of reference_store.open_store.
          inputs = the return value of scan.load_scan_inputs.
          boost  = REFERENCE or FINER.

        Returns:
          the store key of reference_store.reference_key (a dict; its
          "reason" says whether a stored entry matches).
        """
        from copy import deepcopy
        from cobaya.input import update_info
        from shared_test_units import reference_store

        resolved = update_info(deepcopy(inputs["info"]))
        block = resolved["likelihood"][inputs["likelihood"]]
        block["nonlimber_accuracyboost"] = boost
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
            name=(f"nonlimber_boost_scan/{inputs['example']}/"
                  f"{inputs['likelihood']}/boost{boost:g}"),
            setting=setting,
            points=inputs["points"],
            physics_sha256=physics,
        )


    def write_record(self,
        header,  # list of header lines
        boosts,  # the evaluated values
        deltas,  # (n_points, n_boosts) delta chi2
        seconds,  # (n_points, n_boosts) time per evaluation [s]
        held,  # (n_points,) boolean held flags
        bank,  # "focused" or "broad"
        footer,  # list of lines after the table
        record,  # path of the record
    ):
        """Print the table and write the record (the file is rewritten).

        Arguments:
          header  = list of header lines; each is written after "# ".
          boosts  = list of the evaluated boosts, the row order.
          deltas  = (n_points, n_boosts) delta chi2 against the reference.
          seconds = (n_points, n_boosts) time per evaluation [s], NaN for a
                    stored boost.
          held    = (n_points,) boolean, True for a held point.
          bank    = "focused" or "broad"; the broad table splits the points
                    into held and drawn.
          footer  = list of lines after the table; each is written after "# ".
          record  = path of the record.
        """
        groups = [(bank, np.ones(len(held), dtype=bool))]
        if "broad" == bank:
            groups = [("held", held), ("drawn", np.logical_not(held))]
        titles = []
        for name, unused_selected in groups:
            titles.append(f"{name}: max / median / >= 0.2")
        lines = []
        for line in header:
            lines.append("# " + line)
        lines.append("")
        lines.append(f"| boost | role | {' | '.join(titles)} | all: max | time [ms] |")
        lines.append("|---" * (4 + len(groups)) + "|")
        for position in range(len(boosts)):
            boost = boosts[position]
            column = deltas[:, position]
            role = "candidate"
            if REFERENCE == boost:
                role = "reference"
            if FINER == boost:
                role = "finer reference, no limit"
            cells = []
            for name, selected in groups:
                (
                    largest,
                    median,
                    above,
                    count,
                ) = self.scan.group_statistics(deltas=column, selected=selected)
                cells.append(f"{self.scan.format_number(largest)} / "
                             f"{self.scan.format_number(median)} / {above} of {count}")
            milliseconds = 1000.0 * seconds[:, position]
            time_text = "stored, not timed"
            if not np.isnan(milliseconds).all():
                # standard error of the mean: the sample standard deviation
                # (ddof=1 divides by n - 1) over sqrt(n)
                error = float(np.std(milliseconds, ddof=1)) / np.sqrt(len(milliseconds))
                time_text = f"{np.mean(milliseconds):.1f} +- {error:.1f}"
            lines.append(f"| {boost:g} | {role} | {' | '.join(cells)} | "
                         f"{self.scan.format_number(float(column.max()))} | {time_text} |")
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
        boosts,  # the evaluated values
        precision,  # (n, n) masked inverse covariance
        store_use,  # (store, keys, stored) of the references
        context,  # dict of the header facts: recorded, tolerance_line, ...
    ):
        """Score, select, store the references and write the record (rank 0).

        Arguments:
          gathered  = list with one (results, failure, A/B/A line, CAMB
                      settings) per process; failure = None or the error text
                      of the process.
          inputs    = the return value of scan.load_scan_inputs.
          boosts    = list of the evaluated boosts.
          precision = (n_data, n_data) masked inverse covariance C^-1.
          store_use = (store, keys, stored): the store context, the store key
                      and the stored entry (or None) of each reference.
          context   = dict of the header facts: camb_physics, recorded,
                      production, tolerance_line, space, threads, size and
                      record.

        Returns:
          the exit status: 1 when the focused sample selects nothing, else 0.

        Raises:
          RuntimeError when a process failed or a point has no result.

        Side effects:
          saves the references this run computed into the reference store;
          writes and prints the record.
        """
        from shared_test_units import reference_store

        points = inputs["points"]
        bank = inputs["bank"]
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
                raise RuntimeError(f"the scan failed: {part_failure}")
            results.update(part_results)
            if part_abba is not None:
                abba_line = part_abba
                camb_physics = part_physics
        if len(results) != len(points):
            raise RuntimeError(f"{len(points) - len(results)} points have no result")
        # Step 1: delta chi2 of every row against the reference, and the times.
        deltas = np.zeros((len(points), len(boosts)))
        seconds = np.zeros((len(points), len(boosts)))
        for index in range(len(points)):
            vectors, times = results[index]
            for position in range(len(boosts)):
                difference = vectors[boosts[position]] - vectors[REFERENCE]
                # @ is the matrix product: d^T C^-1 d, one number
                deltas[index, position] = float(difference @ precision @ difference)
                seconds[index, position] = times[boosts[position]]
        # Step 2: the references computed in this run enter the store.
        store, keys, stored = store_use
        mask = reference_store.mask_from_precision(precision=precision)
        for boost in keys:
            if stored[boost] is None:
                rows = []
                for index in range(len(points)):
                    rows.append(results[index][0][boost])
                reference_store.save(
                    context=store,
                    key=keys[boost],
                    vectors=np.vstack(rows),
                    precision=precision,
                    mask=mask,
                )
        # Step 3: the selection (it reads only delta chi2).
        label = "MCMC"
        lower_bound = CANDIDATES[0]
        bound_source = "the smallest candidate"
        if "broad" == bank:
            label = "postprocessing"
            lower_bound, bound_source = self.mcmc_lower_bound(
                output_dir=os.path.dirname(context["record"]),
                example_value=context["production"],
            )
        selected = self.select_boost(deltas=deltas, boosts=boosts, lower_bound=lower_bound)
        status = 0
        selected_text = "none (no candidate passes at every point)"
        if selected is not None:
            selected_text = f"{selected:g}"
        elif "focused" == bank:
            status = 1
        # Step 4: the record.
        camb_text = []
        for key in camb_physics:
            camb_text.append(f"{key} {camb_physics[key]}")
        likelihood_text = []
        for key in context["recorded"]:
            likelihood_text.append(f"{key} {context['recorded'][key]}")
        candidate_text = []
        for candidate in CANDIDATES:
            candidate_text.append(f"{candidate:g}")
        n_held = int(np.sum(inputs["held"]))
        finer_text = "evaluated at every point"
        if FINER not in boosts:
            finer_text = "not evaluated on this sample"
        header = [
            f"nonlimber_accuracyboost scan: {self.project_name} {inputs['example']} "
            f"({context['space']} space): the {label} setting from the {bank} points",
            "script: tests/data_vector/nonlimber_boost_scan.py",
            f"configuration: {inputs['configuration']}, the N-random-models example",
            f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
            f"{len(points)} points: {len(points) - n_held} drawn, {n_held} held",
            "CAMB: " + ", ".join(camb_text),
            "likelihood, shared by every row but for the boost: "
            + ", ".join(likelihood_text),
            context["tolerance_line"],
            "the boost sets only the radial grid, NL_Nchi = 511 m + 1 with m = "
            "accuracyboost x boost rounded up to a power of two, and the FFTLog "
            "padding that scales with it (cosmolike set_nl_nchi)",
            f"threads: {context['threads']} OpenMP per process, "
            f"{context['size']} process(es)",
            f"reference: nonlimber_accuracyboost {REFERENCE:g}; finer reference "
            f"{FINER:g}, {finer_text}",
            "delta chi2 = (d - d_ref)^T C^-1 (d - d_ref), C^-1 the masked inverse "
            f"covariance; '>= 0.2' counts the points at or above {self.scan.DELTA_CHI2_LIMIT}",
            "time: one cosmolike data-vector computation after the table refresh, "
            "mean +- standard error over the points; reported only",
            abba_line,
        ]
        footer = [
            f"rule: the first of {', '.join(candidate_text)} at least {lower_bound:g} "
            f"({bound_source}) with delta chi2 < {self.scan.DELTA_CHI2_LIMIT} at every one "
            f"of the {len(points)} points; none passing selects nothing",
        ]
        if FINER in boosts:
            column = deltas[:, boosts.index(FINER)]
            footer.append(f"reference to finer: boost {REFERENCE:g} against {FINER:g}: "
                          f"maximum delta chi2 {column.max():.4g}, median "
                          f"{np.median(column):.4g}; reported, no limit")
        footer.append(f"selected {label} setting: nonlimber_accuracyboost {selected_text}")
        footer.extend(reference_store.usage_lines(context=store))
        self.write_record(
            header=header,
            boosts=boosts,
            deltas=deltas,
            seconds=seconds,
            held=inputs["held"],
            bank=bank,
            footer=footer,
            record=context["record"],
        )
        return status


    def dry_run(self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        point,  # the first point of the sample
        production,  # the likelihood's own nonlimber_accuracyboost
    ):
        """Run the A/B/A check and time one evaluation per boost at one point.

        Every value, FINER included, is timed after one untimed pass, so the
        times compare as in the scan. Nothing is written.

        Arguments:
          model       = the Cobaya model of the example.
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory
                        vector.
          point       = dict {sampled parameter name: value}, the first point
                        of the sample.
          production  = float, the likelihood's own nonlimber_accuracyboost.
        """
        start = time.perf_counter()
        ci.init_nonlimber_accuracy_boost(nonlimber_boost=production)
        self.scan.evaluate_point(model=model, point=point)
        cobaya_seconds = time.perf_counter() - start
        print(self.check_leftover_state(ci=ci, read_vector=read_vector), flush=True)
        every_boost = list(CANDIDATES) + [REFERENCE, FINER]
        for boost in every_boost:
            self.vector_at(ci=ci, read_vector=read_vector, boost=boost)
        timing = {}
        for boost in every_boost:
            start = time.perf_counter()
            self.vector_at(ci=ci, read_vector=read_vector, boost=boost)
            timing[boost] = time.perf_counter() - start
        print(f"first point: Cobaya evaluation (CAMB + likelihood) {cobaya_seconds:.2f} s")
        for boost in every_boost:
            ratio = timing[boost] / timing[REFERENCE]
            print(f"  boost {boost:g}: {1000.0 * timing[boost]:.1f} ms, "
                  f"{ratio:.2f} x boost {REFERENCE:g}")
        print("dry run: nothing written", flush=True)


    def main(self):
        """Run the scan (or the dry run) of one sample.

        Returns:
          the exit status: 1 when the focused sample selects nothing, else 0.
        """
        parser = argparse.ArgumentParser(description=self.module_doc.split("\n")[0])
        parser.add_argument("--bank", choices=("focused", "broad"), default="focused",
                            help="25 focused points (MCMC) or 50 broad (postprocessing)")
        parser.add_argument("--output-dir", default=None,
                            help="folder of the records "
                                 "(default chains/nonlimber_boost_scan)")
        parser.add_argument("--recompute-references", action="store_true",
                            help="compute the boost 8 and 16 vectors again")
        parser.add_argument("--dry-run", action="store_true",
                            help="check and time each boost at the first point; "
                                 "write nothing")
        parser.add_argument("--mpi", action="store_true",
                            help="split the points over the MPI processes of mpirun")
        parser.add_argument("--apply-selection", default=None, metavar="RECORD",
                            help="write the MCMC setting of a focused record into the "
                                 "working copies --yamls (no model)")
        parser.add_argument("--yamls", default=None,
                            help="--apply-selection: the working copies of a test run")
        parser.add_argument("--change-log", default=None,
                            help="--apply-selection: tab-separated log of every yaml change")
        args = parser.parse_args()
        if args.apply_selection is not None:
            if args.yamls is None:
                parser.error("--apply-selection needs --yamls, the working copies "
                             "of a test run")
            return self.apply_selection(
                source=args.apply_selection,
                yamls=args.yamls,
                change_log=args.change_log,
            )
        output_dir = args.output_dir
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(self.scan.TESTS_DIR), "chains",
                                      "nonlimber_boost_scan")
        record = os.path.join(os.path.abspath(output_dir), RECORD_NAMES[args.bank])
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
            # these; without --mpi every process would repeat the scan
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                        "MV2_COMM_WORLD_SIZE"):
                if 1 < int(os.environ.get(key, "1")):
                    parser.error("use --mpi under mpirun")
        threads = int(os.environ["OMP_NUM_THREADS"])

        # Step 1: the configuration, the points and the CAMB physics check
        # (golden rule 13), before the model is built.
        self.scan.prepare_environment()
        inputs = self.scan.load_scan_inputs(bank=args.bank)
        camb_physics = self.scan.check_camb_physics(
            info=inputs["info"],
            configuration=inputs["configuration"],
        )
        points = inputs["points"]
        boosts = list(CANDIDATES) + [REFERENCE]
        if args.bank in FINER_BANKS:
            boosts.append(FINER)

        # Step 2: the stored references; rank 0 looks them up, every process
        # receives them.
        store = None
        keys = {}
        stored = {}
        for boost in boosts:
            stored[boost] = None
        if 0 == rank:
            from shared_test_units import reference_store

            store = reference_store.open_store(
                tests_dir=self.scan.TESTS_DIR,
                producer=os.path.abspath(self.source_file),
                recompute=args.recompute_references,
            )
            for boost in (REFERENCE, FINER):
                if boost not in boosts:
                    continue
                keys[boost] = self.reference_key(store=store, inputs=inputs, boost=boost)
                stored[boost] = reference_store.lookup(context=store, key=keys[boost])
                print(f"reference store, boost {boost:g}: {keys[boost]['reason']}",
                      flush=True)
        if communicator is not None:
            # bcast sends rank 0's dict to every process; on the other ranks it
            # replaces their own dict, which holds None for every boost
            stored = communicator.bcast(stored, root=0)

        # Step 3: the model and the settings every row shares.
        local = {}
        failure = None
        abba_line = None
        with self.scan.build_model(info=inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            recorded = {}
            for key in RECORDED_KEYS:
                recorded[key] = getattr(like, key)
            production = float(recorded["nonlimber_accuracyboost"])
            (
                ci,
                read_vector,
                precision,
                space,
            ) = self.scan.vector_reader(model=model)
            for boost in stored:
                if stored[boost] is not None:
                    from shared_test_units import reference_store

                    reference_store.check_entry(
                        entry=stored[boost],
                        precision=precision,
                        mask=reference_store.mask_from_precision(precision=precision),
                        count=len(points),
                    )
            # the early-exit tolerances in use: equal at every boost, or the
            # rows would differ in more than the radial grid
            tolerances = {}
            for boost in list(CANDIDATES) + [REFERENCE, FINER]:
                ci.init_nonlimber_accuracy_boost(nonlimber_boost=boost)
                gg_tol, gs_tol = ci.get_nonlimber_tolerance()
                tolerances[boost] = (float(gg_tol), float(gs_tol))
            if 1 != len(set(tolerances.values())):
                raise AssertionError(
                    f"the tolerances in use change with the boost: {tolerances}; "
                    "the rows would not differ only in the radial grid",
                )
            tolerance_line = (f"early-exit tolerances in use (gg, gs) "
                              f"{tolerances[REFERENCE]} at every boost, read back")
            print(f"plan: {args.bank} sample, {len(points)} points ({inputs['archive']}), "
                  f"{space} space, boosts {boosts}, {threads} OpenMP threads x "
                  f"{size} process(es); record {record}", flush=True)
            print("likelihood: " + ", ".join(f"{k} {recorded[k]}" for k in recorded))
            print("CAMB: " + ", ".join(f"{k} {camb_physics[k]}" for k in camb_physics))
            print(tolerance_line, flush=True)
            if args.dry_run:
                self.dry_run(
                    model=model,
                    ci=ci,
                    read_vector=read_vector,
                    point=points[0],
                    production=production,
                )
                return 0

            # Step 4: this process's points: rank, rank + size, ... Every MPI
            # process runs this same code; the stride hands each point to
            # exactly one process.
            try:
                for index in range(rank, len(points), size):
                    start = time.perf_counter()
                    row = {}
                    for boost in boosts:
                        row[boost] = None
                        if stored[boost] is not None:
                            row[boost] = stored[boost]["vectors"][index]
                    (
                        vectors,
                        seconds,
                        abba,
                    ) = self.scan_point(
                        model=model,
                        ci=ci,
                        read_vector=read_vector,
                        point=points[index],
                        boosts=boosts,
                        production=production,
                        rotation=index % len(boosts),
                        threads=threads,
                        first=(0 == len(local)),
                        stored=row,
                    )
                    if abba is not None:
                        abba_line = abba
                        # CDLL opens the library already loaded, so this is the
                        # OpenMP team in use; then the N_eff CAMB applied
                        native = CDLL(ci.__file__).omp_get_max_threads()
                        if native != threads:
                            raise AssertionError(f"cosmolike runs {native} OpenMP "
                                                 f"threads, OMP_NUM_THREADS asks {threads}")
                        # the first return value (CAMB's results) is not needed
                        unused_results, transfer = (
                            model.theory["camb.transfers"].get_CAMB_transfers()
                        )
                        camb_physics["N_eff applied"] = round(float(transfer.Params.N_eff), 6)
                    local[index] = (vectors, seconds)
                    print(f"  rank {rank}: point {index + 1}/{len(points)} "
                          f"({time.perf_counter() - start:.1f} s)", flush=True)
            except Exception as error:
                if communicator is None:
                    raise
                # every process must reach the gather below, or the others wait
                traceback.print_exc()
                failure = f"rank {rank}: {type(error).__name__}: {error}"

        # Step 5: rank 0 scores, selects and writes the record. gather is a
        # collective call: every process sends its tuple, rank 0 receives the
        # list of all of them (in rank order) and the others receive None.
        gathered = [(local, failure, abba_line, camb_physics)]
        if communicator is not None:
            gathered = communicator.gather(gathered[0], root=0)
        status = 0
        if 0 == rank:
            try:
                status = self.summarize(
                    gathered=gathered,
                    inputs=inputs,
                    boosts=boosts,
                    precision=precision,
                    store_use=(store, keys, stored),
                    context={
                        "camb_physics": camb_physics,
                        "recorded": recorded,
                        "production": production,
                        "tolerance_line": tolerance_line,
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
            raise RuntimeError("rank 0 could not summarize the scan (traceback above)")
        return status
