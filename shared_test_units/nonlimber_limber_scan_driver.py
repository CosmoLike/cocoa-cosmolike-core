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


# The observables with a Limber switch, in the fixed order of the rows and
# of the record: (likelihood key, name in the record).
OBSERVABLES = (
    ("adopt_limber_gs", "galaxy-galaxy lensing"),
    ("adopt_limber_gg", "galaxy clustering"),
)
# The likelihood settings of the record, read back from the initialized
# likelihood: everything the rows share.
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
)
# The record of each sample, in --output-dir and in figures/.
RECORD_NAMES = {
    "focused": "nonlimber_limber_scan_focused.txt",
    "broad": "nonlimber_limber_scan.txt",
}
# The record line of each decision; the broad run and --install read them.
SELECTION_PREFIXES = {
    "focused": "# selected MCMC setting: ",
    "broad": "# selected postprocessing setting: ",
}



class LimberScan:
    def __init__(self, scan, project_name, source_file, module_doc):
        self.scan = scan
        self.project_name = project_name
        self.source_file = source_file
        self.module_doc = module_doc

    def set_limber(self,
        ci,  # the project's compiled interface
        key,  # "adopt_limber_gs" or "adopt_limber_gg"
        value,  # 1 = Limber at every multipole, 0 = the non-Limber calculation
    ):
        """Send one Limber switch to CosmoLike.

        Arguments:
          ci    = the project's compiled interface.
          key   = the likelihood key of the observable.
          value = 1 (Limber at every multipole) or 0 (non-Limber below the cap).

        Returns:
          nothing; CosmoLike's global flag changes, and the cache of the
          observable rebuilds at the next data-vector request (the cache keys
          on the flag).

        Raises:
          ValueError when key names no observable of OBSERVABLES.
        """
        if "adopt_limber_gs" == key:
            ci.init_adopt_limber_gs(adopt_limber_gs=value)
        elif "adopt_limber_gg" == key:
            ci.init_adopt_limber_gg(adopt_limber_gg=value)
        else:
            raise ValueError(f"unknown Limber switch {key!r}; use adopt_limber_gs "
                             "or adopt_limber_gg")


    def scan_point(self,
        model,  # the Cobaya model of the example, built with both switches 0
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        precision,  # (n, n) masked inverse covariance
        point,  # {sampled name: value}
    ):
        """Evaluate one point with Cobaya once, then Limber for each observable.

        CAMB runs once per point: the Limber rows reuse the cosmology the
        Cobaya evaluation loaded into CosmoLike and change one flag each.

        Arguments:
          model       = the Cobaya model, built with adopt_limber_gs = 0 and
                        adopt_limber_gg = 0.
          ci          = the project's compiled interface.
          read_vector = zero-argument function returning the masked theory vector of
                        the state loaded in CosmoLike.
          precision   = (n, n) masked inverse covariance.
          point       = {sampled name: value}.

        Returns:
          {likelihood key: delta chi2 of Limber against the baseline}.

        Raises:
          AssertionError when a vector is not finite, when a Limber vector
          equals the baseline (the flag did not reach the C code), or when the
          baseline flags, restored, do not give back the Cobaya vector bit for
          bit.
        """
        # the full evaluation (CAMB, then the likelihood) at the baseline; it
        # loads the cosmology the Limber rows reuse
        for key, unused_name in OBSERVABLES:
            self.set_limber(ci=ci, key=key, value=0)
        self.scan.evaluate_point(model=model, point=point)
        baseline = np.array(read_vector(), dtype="float64")
        deltas = {}
        for key, name in OBSERVABLES:
            self.set_limber(ci=ci, key=key, value=1)
            limber = np.array(read_vector(), dtype="float64")
            self.set_limber(ci=ci, key=key, value=0)
            if not np.isfinite(limber).all():
                raise AssertionError(f"{key} 1: non-finite vector at {point}")
            if np.array_equal(limber, baseline):
                raise AssertionError(
                    f"{key} 1 gave the baseline vector bit for bit at {point}: the "
                    f"flag did not reach the C code, or the {name} cache did not "
                    "rebuild",
                )
            difference = limber - baseline
            deltas[key] = float(difference @ precision @ difference)
        # both switches are back at 0: the vector must be the Cobaya one, or a
        # row leaked into the next point
        returned = np.array(read_vector(), dtype="float64")
        if not np.array_equal(returned, baseline):
            largest = float(np.max(np.abs(returned - baseline)))
            raise AssertionError(
                f"after the Limber rows the baseline vector differs by up to "
                f"{largest:.3e} at {point}: a cache kept the Limber state",
            )
        return deltas


    def decide(self,
        deltas,  # {likelihood key: float array (n_points,) of delta chi2}
        bank,  # "focused" (MCMC) or "broad" (postprocessing)
        mcmc=None,  # {likelihood key: 0 or 1}, the MCMC decision; broad only
    ):
        """Decide, per observable, whether the non-Limber calculation is needed.

        One point at or above scan.DELTA_CHI2_LIMIT is enough: the decision
        protects the worst point, not the typical one. On the broad sample the
        MCMC decision is a lower bound, because postprocessing must be at
        least as strict as the MCMC run it follows.

        Arguments:
          deltas = {likelihood key: float array (n_points,)}, one entry per observable
                   of OBSERVABLES.
          bank   = "focused" or "broad".
          mcmc   = {likelihood key: 0 or 1} on the broad sample; ignored on the
                   focused sample.

        Returns:
          {likelihood key: 0 (the non-Limber calculation is needed) or 1
          (Limber at every multipole suffices)}.

        Raises:
          ValueError when bank is unknown, when an observable has no points
          or a non-finite delta chi2, or when the broad sample has no MCMC
          decision for an observable.
        """
        if bank not in ("focused", "broad"):
            raise ValueError(f"unknown test sample {bank!r}; use focused or broad")
        selected = {}
        for key, unused_name in OBSERVABLES:
            column = np.asarray(deltas[key], dtype="float64")
            if 0 == column.size:
                raise ValueError(f"{key}: no delta chi2; every point needs a result")
            if not np.isfinite(column).all():
                raise ValueError(f"{key}: non-finite delta chi2 {column}")
            # 1 (Limber) unless one point reaches the limit
            value = 1
            if np.any(self.scan.DELTA_CHI2_LIMIT <= column):
                value = 0
            if "broad" == bank:
                if mcmc is None or mcmc.get(key) not in (0, 1):
                    raise ValueError(f"{key}: the broad decision needs the MCMC "
                                     f"value 0 or 1, got {mcmc}")
                if 0 == mcmc[key]:
                    value = 0
            selected[key] = value
        return selected


    def format_selection(self, selected):
        """Return the text of a decision, e.g. "adopt_limber_gs 0, adopt_limber_gg 0".

        Arguments:
          selected = {likelihood key: 0 or 1}, the return value of decide.

        Returns:
          the keys in OBSERVABLES order, each followed by its value.
        """
        parts = []
        for key, unused_name in OBSERVABLES:
            parts.append(f"{key} {selected[key]}")
        return ", ".join(parts)


    def parse_selection(self, text):
        """Read back a decision written by format_selection.

        Arguments:
          text = the text after a SELECTION_PREFIXES line.

        Returns:
          {likelihood key: 0 or 1}.

        Raises:
          ValueError when the text does not name every observable once with
          the value 0 or 1.
        """
        selected = {}
        for part in text.strip().split(","):
            words = part.split()
            if 2 != len(words) or words[1] not in ("0", "1"):
                raise ValueError(f"cannot read the decision {text!r}: each part must "
                                 "be '<key> 0' or '<key> 1'")
            selected[words[0]] = int(words[1])
        expected = []
        for key, unused_name in OBSERVABLES:
            expected.append(key)
        if sorted(expected) != sorted(selected):
            raise ValueError(f"the decision {text!r} must name {expected} once each")
        return selected


    def recorded_selection(self,
        path,  # a record of this script
        bank,  # "focused" or "broad"
    ):
        """Return the decision of a record as {key: value}, or None when absent.

        Arguments:
          path = a record of this script.
          bank = the sample of the record; picks the SELECTION_PREFIXES line.

        Returns:
          the parsed decision, or None when the file is missing or has no line.
        """
        prefix = SELECTION_PREFIXES[bank]
        if not os.path.isfile(path):
            return None
        with open(path) as handle:
            for line in handle:
                if line.startswith(prefix):
                    return self.parse_selection(text=line[len(prefix):])
        return None


    def install(self,
        output_dir,  # the folder of the two records of a run
    ):
        """Copy both records into the published figures folder.

        The target is tests/data_vector/figures/, or the run's copy of it when
        run_end_to_end.sh sets COCOA_TEST_RUN (baseline_yamls.test_output).

        Arguments:
          output_dir = the folder of the two records.

        Returns:
          0; a changed decision prints a line that starts with "CHANGED".

        Raises:
          ValueError when a record is missing or names no decision.
        """
        from shared_test_units.baseline_yamls import test_output

        # check both records before copying either
        for bank in ("focused", "broad"):
            source = os.path.join(output_dir, RECORD_NAMES[bank])
            if self.recorded_selection(path=source, bank=bank) is None:
                raise ValueError(f"{source} is missing or names no decision; run "
                                 f"--bank {bank} with --output-dir {output_dir} first")
        for bank in ("focused", "broad"):
            source = os.path.join(output_dir, RECORD_NAMES[bank])
            target = test_output(
                tests_dir=self.scan.TESTS_DIR,
                relative=os.path.join("data_vector", "figures", RECORD_NAMES[bank]),
            )
            new = self.recorded_selection(path=source, bank=bank)
            old = self.recorded_selection(path=target, bank=bank)
            old_text = "none"
            if old is not None:
                old_text = self.format_selection(old)
            if os.path.abspath(source) != os.path.abspath(target):
                shutil.copyfile(source, target)
                print(f"Installed {target}", flush=True)
            if new == old:
                print(f"{bank}: decision unchanged: {self.format_selection(new)}", flush=True)
            else:
                print(f"CHANGED: {bank}: {self.format_selection(new)}; replaced record: "
                      f"{old_text}. The README section Limber at every multipole "
                      "quotes it.", flush=True)
        return 0


    def mcmc_bound(self,
        output_dir,  # folder of the records
    ):
        """Return (the MCMC decision, its source) for the broad decision.

        The non-Limber calculation is on by default: without the focused
        record the bound keeps it on for both observables, and only a check
        that passes at every point turns it off.

        Arguments:
          output_dir = the folder of the focused record.

        Returns:
          ({likelihood key: 0 or 1}, text naming where it came from).
        """
        path = os.path.join(output_dir, RECORD_NAMES["focused"])
        selected = self.recorded_selection(path=path, bank="focused")
        if selected is not None:
            return selected, f"the MCMC decision of {RECORD_NAMES['focused']}"
        default = {key: 0 for key, unused_name in OBSERVABLES}
        return default, f"non-Limber, the default: {RECORD_NAMES['focused']} is absent"


    def write_record(self,
        header,  # list of header lines
        deltas,  # {likelihood key: (n_points,) delta chi2}
        held,  # (n_points,) boolean held flags
        bank,  # "focused" or "broad"
        footer,  # list of lines after the tables
        record,  # path of the record
    ):
        """Print the per-point table and the summary, and write the record.

        Arguments:
          header = list of header lines; each is written after "# ".
          deltas = {likelihood key: (n_points,) delta chi2 of Limber against
                   the baseline}.
          held   = (n_points,) boolean, True for a held point.
          bank   = "focused" or "broad"; the broad summary splits the points
                   into drawn and held.
          footer = list of lines after the tables; each is written after "# ".
          record = path of the record.

        Returns:
          nothing; the record file is rewritten.
        """
        groups = [(bank, np.ones(len(held), dtype=bool))]
        if "broad" == bank:
            groups = [("drawn", np.logical_not(held)), ("held", held)]
        lines = []
        for line in header:
            lines.append("# " + line)
        lines.append("")
        # the per-point table, in the order of the point table
        titles = []
        for key, name in OBSERVABLES:
            titles.append(f"{name} ({key} 1)")
        lines.append(f"| point | sample | {' | '.join(titles)} |")
        lines.append("|---" * (2 + len(OBSERVABLES)) + "|")
        for index in range(len(held)):
            sample = bank
            if "broad" == bank:
                sample = "drawn"
                if held[index]:
                    sample = "held"
            cells = []
            for key, unused_name in OBSERVABLES:
                cells.append(f"{deltas[key][index]:.4g}")
            lines.append(f"| {index + 1} | {sample} | {' | '.join(cells)} |")
        lines.append("")
        # the summary: per observable and group, the largest, the median and
        # the count at or above the limit
        group_titles = []
        for name, unused_selected in groups:
            group_titles.append(f"{name}: max / median / >= 0.2")
        lines.append(f"| observable | {' | '.join(group_titles)} | all: max |")
        lines.append("|---" * (2 + len(groups)) + "|")
        for key, name in OBSERVABLES:
            cells = []
            for unused_group, selected in groups:
                (
                    largest,
                    median,
                    above,
                    count,
                ) = self.scan.group_statistics(deltas=deltas[key], selected=selected)
                cells.append(f"{self.scan.format_number(largest)} / "
                             f"{self.scan.format_number(median)} / {above} of {count}")
            lines.append(f"| {name} | {' | '.join(cells)} | "
                         f"{self.scan.format_number(float(np.max(deltas[key])))} |")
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
        gathered,  # one (results, failure) per process
        inputs,  # the return value of scan.load_scan_inputs
        context,  # dict of the header facts: recorded, shipped, space, ...
    ):
        """Collect the scores, decide and write the record (rank 0).

        Arguments:
          gathered = list with one (results, failure) per process; results =
                     {point index: {likelihood key: delta chi2}}, failure =
                     None or the error text of the process.
          inputs   = the return value of scan.load_scan_inputs.
          context  = dict of the header facts: camb_physics, recorded,
                     shipped, space, threads, size and record.

        Returns:
          0.

        Raises:
          RuntimeError when a process failed or a point has no result.
        """
        points = inputs["points"]
        bank = inputs["bank"]
        results = {}
        for part_results, part_failure in gathered:
            if part_failure is not None:
                raise RuntimeError(f"the scan failed: {part_failure}")
            results.update(part_results)
        if len(results) != len(points):
            raise RuntimeError(f"{len(points) - len(results)} points have no result")
        # Step 1: one column of delta chi2 per observable, in point order.
        deltas = {}
        for key, unused_name in OBSERVABLES:
            column = np.zeros(len(points))
            for index in range(len(points)):
                column[index] = results[index][key]
            deltas[key] = column
        # Step 2: the decision (it reads only delta chi2).
        label = "MCMC"
        mcmc = None
        bound_line = "bound: none (the focused points decide MCMC alone)"
        rule_tail = ""
        if "broad" == bank:
            label = "postprocessing"
            mcmc, source = self.mcmc_bound(output_dir=os.path.dirname(context["record"]))
            bound_line = f"bound: {self.format_selection(mcmc)} ({source})"
            rule_tail = ", or when the bound sets its key to 0"
        selected = self.decide(deltas=deltas, bank=bank, mcmc=mcmc)
        # Step 3: the record.
        camb_text = []
        for key in context["camb_physics"]:
            camb_text.append(f"{key} {context['camb_physics'][key]}")
        likelihood_text = []
        for key in context["recorded"]:
            likelihood_text.append(f"{key} {context['recorded'][key]}")
        n_held = int(np.sum(inputs["held"]))
        header = [
            f"Limber at every multipole: {self.project_name} {inputs['example']} "
            f"({context['space']} space): the {label} decision from the {bank} points",
            "script: tests/data_vector/nonlimber_limber_scan.py",
            f"configuration: {inputs['configuration']}, the N-random-models example",
            f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
            f"{len(points)} points: {len(points) - n_held} drawn, {n_held} held",
            "CAMB: " + ", ".join(camb_text),
            "baseline likelihood (MCMC settings, both switches 0): "
            + ", ".join(likelihood_text),
            f"the example ships {self.format_selection(context['shipped'])}",
            f"threads: {context['threads']} OpenMP per process, {context['size']} "
            "process(es); no times are measured",
            "delta chi2 = (d_Limber - d)^T C^-1 (d_Limber - d): d the baseline, "
            "d_Limber the same with one switch at 1, C^-1 the masked inverse "
            f"covariance; '>= 0.2' counts the points at or above {self.scan.DELTA_CHI2_LIMIT}",
            "state checks at every point: each Limber vector differs from the "
            "baseline, and the restored switches give back the Cobaya vector bit for bit",
        ]
        footer = [
            f"rule: an observable needs the non-Limber calculation (its key 0) when "
            f"delta chi2 >= {self.scan.DELTA_CHI2_LIMIT} at any of the {len(points)} "
            f"points{rule_tail}",
            bound_line,
        ]
        for key, name in OBSERVABLES:
            above = int(np.sum(self.scan.DELTA_CHI2_LIMIT <= deltas[key]))
            verdict = "Limber suffices"
            if 0 == selected[key]:
                verdict = "the non-Limber calculation is needed"
            footer.append(f"{name}: {above} of {len(points)} points at or above "
                          f"{self.scan.DELTA_CHI2_LIMIT}; {label}: {verdict} ({key} "
                          f"{selected[key]})")
        # the prefix without its leading "# ", which write_record adds back
        footer.append(SELECTION_PREFIXES[bank][2:] + self.format_selection(selected))
        self.write_record(
            header=header,
            deltas=deltas,
            held=inputs["held"],
            bank=bank,
            footer=footer,
            record=context["record"],
        )
        return 0


    def main(self):
        """Run the scan of one sample, the dry run, or the installer.

        Returns:
          the exit status: 0 once every point has a result.
        """
        parser = argparse.ArgumentParser(description=self.module_doc.split("\n")[0])
        parser.add_argument("--bank", choices=("focused", "broad"), default="focused",
                            help="25 focused points (MCMC) or 50 broad and held "
                                 "(postprocessing)")
        parser.add_argument("--output-dir", default=None,
                            help="folder of the records "
                                 "(default chains/nonlimber_limber_scan)")
        parser.add_argument("--dry-run", action="store_true",
                            help="score the first point only; write nothing")
        parser.add_argument("--install", action="store_true",
                            help="copy both records of --output-dir into figures/; "
                                 "no model")
        parser.add_argument("--mpi", action="store_true",
                            help="split the points over the MPI processes of mpirun")
        args = parser.parse_args()
        output_dir = args.output_dir
        if output_dir is None:
            output_dir = os.path.join(os.path.dirname(self.scan.TESTS_DIR), "chains",
                                      "nonlimber_limber_scan")
        output_dir = os.path.abspath(output_dir)
        record = os.path.join(output_dir, RECORD_NAMES[args.bank])
        if args.dry_run and args.mpi:
            parser.error("--dry-run runs in one process; drop --mpi")
        if args.install and (args.dry_run or args.mpi):
            parser.error("--install only copies records; drop --dry-run and --mpi")
        if args.install:
            return self.install(output_dir=output_dir)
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
        # the values the example ships (update_info fills in the defaults of
        # the class yaml), then the baseline: both switches at 0, non-Limber
        from copy import deepcopy
        from cobaya.input import update_info

        resolved = update_info(deepcopy(inputs["info"]))
        block = inputs["info"]["likelihood"][inputs["likelihood"]]
        shipped = {}
        for key, unused_name in OBSERVABLES:
            shipped[key] = int(resolved["likelihood"][inputs["likelihood"]][key])
            block[key] = 0

        # Step 2: the model and the settings every row shares.
        local = {}
        failure = None
        with self.scan.build_model(info=inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            recorded = {}
            for key in RECORDED_KEYS:
                recorded[key] = getattr(like, key)
            (
                ci,
                read_vector,
                precision,
                space,
            ) = self.scan.vector_reader(model=model)
            print(f"plan: {args.bank} sample, {len(points)} points ({inputs['archive']}), "
                  f"{space} space, {threads} OpenMP threads x {size} process(es); "
                  f"record {record}", flush=True)
            recorded_text = []
            for key in recorded:
                recorded_text.append(f"{key} {recorded[key]}")
            print("baseline likelihood: " + ", ".join(recorded_text), flush=True)
            print(f"the example ships {self.format_selection(shipped)}", flush=True)
            if args.dry_run:
                deltas = self.scan_point(
                    model=model,
                    ci=ci,
                    read_vector=read_vector,
                    precision=precision,
                    point=points[0],
                )
                for key, name in OBSERVABLES:
                    print(f"first point: {name} ({key} 1): delta chi2 {deltas[key]:.4g}")
                print("dry run: nothing written", flush=True)
                return 0

            # Step 3: this process's points: rank, rank + size, ...
            try:
                for index in range(rank, len(points), size):
                    local[index] = self.scan_point(
                        model=model,
                        ci=ci,
                        read_vector=read_vector,
                        precision=precision,
                        point=points[index],
                    )
                    print(f"  rank {rank}: point {index + 1}/{len(points)} done",
                          flush=True)
            except Exception as error:
                if communicator is None:
                    raise
                # every process must reach the gather below, or the others wait
                traceback.print_exc()
                failure = f"rank {rank}: {type(error).__name__}: {error}"

        # Step 4: rank 0 decides and writes the record.
        gathered = [(local, failure)]
        if communicator is not None:
            gathered = communicator.gather(gathered[0], root=0)
        status = 0
        if 0 == rank:
            try:
                status = self.summarize(
                    gathered=gathered,
                    inputs=inputs,
                    context={
                        "camb_physics": camb_physics,
                        "recorded": recorded,
                        "shipped": shipped,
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
