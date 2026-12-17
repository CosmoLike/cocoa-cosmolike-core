"""Run the native integration checks for a survey with a focused selection.

The project keeps its advisory test roster, the family labels and its
reference settings. The shared driver uses the same native suite for the
command-line run and the corresponding pytest checks.
"""

import os
import sys
import unittest

import numpy as np
import pytest

from . import projection_suites, reference_store
from .worker_process import run_worker


def boundary_suite(script, verbose=True):
    """Build the integration-level check against the project's own library."""
    class TestAccuracyBoundaries(unittest.TestCase):
        """Check the accepted range of integration_accuracy, with no cosmology.

        init_accuracy_boost accepts levels in [-126, 126] (the cross-bin
        clustering rule reaches the 8192-node cap at 126; the emulated-vector
        route asks for -1) and exits the process outside it. Each trial imports
        the compiled library in its own process, so a refused level ends that
        process and not pytest.
        """

        def test_integration_levels(self):
            """Accept every level in [-126, 126]; refuse +-127 with the message."""
            from pathlib import Path

            project = Path(script).resolve().parents[2]
            interface = project / "interface"
            code = (
                "import sys\n"
                "sys.path.insert(0, sys.argv[1])\n"
                "from pathlib import Path\n"
                "sys.path.insert(0, str(Path(sys.argv[1]).resolve().parents[2] "
                "/ 'external_modules/code/cosmolike_core'))\n"
                "from shared_test_units.worker_process import RANK_CPUS\n"
                f"import cosmolike_{project.name}_interface as ci\n"
                "ci.initial_setup()\n"
                "ci.init_accuracy_boost(accuracy_boost=1.0, "
                "integration_accuracy=int(sys.argv[2]))\n"
            )
            for level in (
                -1,
                0,
                10,
                62,
                126,
                -126,
                127,
                -127,
            ):
                with self.subTest(level=level):
                    result = run_worker(
                        args=[
                            sys.executable,
                            "-c",
                            code,
                            str(interface),
                            str(level),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if 126 >= abs(level):
                        self.assertEqual(
                            result.returncode,
                            0,
                            result.stderr,
                        )
                        if verbose:
                            print(f"  PASS integration_accuracy={level}: accepted", flush=True)
                    else:
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(
                            "must be in [-126, 126]",
                            result.stdout + result.stderr,
                        )
                        if verbose:
                            print(f"  PASS integration_accuracy={level}: rejected; "
                                  "message confirms the allowed interval [-126, 126]",
                                  flush=True)

    return TestAccuracyBoundaries


# The six likelihoods, in the order of the A-checks. Each entry names its
# frozen configuration (a key of u.EXAMPLES, which holds the MCMC example
# settings), the intrinsic-alignment model (tatt False = NLA, True = TATT)
# and the label of the figure.
NATIVE_FAMILIES = {
    "shear_nla": {
        "example": "example1",
        "tatt": False,
        "label": "cosmic shear, NLA",
    },
    "shear_tatt": {
        "example": "example1",
        "tatt": True,
        "label": "cosmic shear, TATT",
    },
    "2x2pt_nla": {
        "example": "example2_2x2pt",
        "tatt": False,
        "label": "2x2pt, NLA",
    },
    "2x2pt_tatt": {
        "example": "example2_2x2pt",
        "tatt": True,
        "label": "2x2pt, TATT",
    },
    "3x2pt_nla": {
        "example": "example2",
        "tatt": False,
        "label": "3x2pt, NLA",
    },
    "3x2pt_tatt": {
        "example": "example2",
        "tatt": True,
        "label": "3x2pt, TATT",
    },
}


AGREEMENT_FAMILY = "shear_tatt"
# A recomputed row must agree with the stored row to delta chi2 below this
# value: far above the noise between two processes (about 1e-11 for TATT)
# and far below the 0.2 accuracy limit of the tests.
AGREEMENT_LIMIT = 1.e-4


def test_native_cost_ranking():
    """A faster local refinement can beat the first passing setting."""
    unit = (0, 1, 1, 1)
    shear = (0, 2, 1, 1)
    clustering = (0, 1, 1, 2)
    # Each record gives max focused, max broad, and summed mean times in seconds.
    measured = {unit: (0.05, 0.3, 1.5)}
    assert unit == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=False,
    )
    assert None is projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=True,
    )
    measured[shear] = (0.05, 0.1, 1.2)
    measured[clustering] = (0.05, 0.2, 0.8)
    assert clustering == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=False,
    )
    assert shear == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=True,
    )
    assert None is projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.04,
        include_broad=False,
    )
    for seconds in (0.0, float("nan")):
        with pytest.raises(ValueError, match="invalid measured likelihood time"):
            projection_suites._cheapest_native_setting(
                measured={unit: (0.05, 0.05, seconds)},
                tolerance=0.2,
                include_broad=False,
            )


# The rules of diagnose --cost-point. "largest": the broad N-models point
# with the largest delta chi2 of the MCMC settings against the pushed
# settings, in the score record the diagnosis itself reads.
COST_POINT_RULES = ("largest",)


class NativeAccuracy:
    """Settings and input readers for one project's native comparisons.

    Arguments:
      u = Cocoa test harness for this project.
      script = path of its test_accuracy.py, including for reference hashes.
      defaults = the likelihood classes belonging to each probe.
      excluded = folders and examples protected from default changes.
      reference, finer = the two quadrature settings to compare.
      joint_reference = project reader of a joint Fisher directory and its
          pin, or None for surveys with a focused LCDM table.
      cost_seed = optional survey-specific check of broad score coordinates.
      diagnostic_seed = optional reader of the native 3x2pt diagnostic seed.
      install_pdf = include the PDF in the recorded cost scan.
      check_timing = require the published thread count when installing.
    """

    def __init__(self, u, script, defaults, reference, finer, excluded, joint_reference=None,
                 cost_seed=None, diagnostic_seed=None, install_pdf=False, check_timing=True):
        self.u = u
        self.script = os.path.abspath(script)
        self.defaults = defaults
        self.excluded = excluded
        self.reference = reference
        self.finer = finer
        self.joint_reference = joint_reference
        self.cost_seed = cost_seed or self.cost_point_seed
        self.diagnostic_seed = diagnostic_seed
        self.install_pdf = install_pdf
        self.check_timing = check_timing
        self.published = u.test_output("data_vector/figures")

    def focused_inputs(self, example):
        """Return the directory, table and pin for one focused sample."""
        if self.joint_reference is not None:
            folder, pin = self.joint_reference(example)
            return folder, None, pin
        table, pin = self._native_focused_table(example)
        return None, table, pin

    def _native_points(self):
        """Return the 25 broad points of the native check.

        The points are the rows of fisher_reference/3x2pt/prior_25_joint.txt,
        the broad table of the hybrid-emulator check and Figure 1 of the
        README, checked against the SHA-256 that joint_points.json records.
        Their ids are 1000 + the row number (1001 to 1025). Each likelihood
        keeps only the parameters it samples (projection_suites._family_point):
        the native models are LCDM, so the rows' w and w0pwa are not used.

        Returns:
          25 (id, point) pairs in table order.
        """
        import json

        folder = os.path.join(self.u.test_input("fisher_reference"), "3x2pt")
        table = os.path.join(folder, "prior_25_joint.txt")
        with open(os.path.join(folder, "joint_points.json")) as stream:
            expected = json.load(stream)["sha256"]["prior_25_joint.txt"]
        if expected != self.u.sha256_of(table):
            raise ValueError(f"{table} differs from the digest of joint_points.json.")
        with open(table) as stream:
            names = stream.readline().removeprefix("#").split()
        rows = np.loadtxt(table, ndmin=2)
        if rows.shape != (25, len(names)):
            raise ValueError(f"{table} must hold 25 rows of {len(names)} columns.")
        selected = []
        print("\n  Native integration points: the 25 broad points", flush=True)
        for row, values in enumerate(rows, start=1):
            point = {}
            for name, value in zip(names, values, strict=True):
                point[name] = float(value)
            print(f"    broad row {row} (id {1000 + row}): Omega_m "
                  f"{point['omegam']:.4f}, n_s {point['ns']:.4f}", flush=True)
            selected.append((1000 + row, point))
        return selected


    def _open_reference_store(
        self,
        recompute=False,  # True computes every reference again
    ):
        """Return the context of the project's reference store.

        Opening the store hashes the source files of the computation (a few
        seconds); each command opens it once.

        Arguments:
          recompute = True turns every lookup into a miss (--recompute-references).

        Returns:
          the context of shared_test_units.reference_store.open_store.
        """
        return reference_store.open_store(
            tests_dir=self.u.TESTS_DIR,
            producer=self.script,
            recompute=recompute,
        )


    def plot_native_integration(self, directory):
        """Redraw the native quadrature figure from saved survey results.

        Arguments:
          directory = folder of the saved per-likelihood tables.

        Side effects:
          writes the figure into directory.
        """
        from shared_test_units.figures import plot_native_integration as draw

        draw(
            directory=directory,
            families=NATIVE_FAMILIES,
            n_candidates=None,
            tolerance=self.u.CHI2_TOLERANCE,
        )


    def _native_focused_table(
        self,
        example,  # frozen example of the probe (example1 or example2)
    ):
        """Return the LCDM focused table of the native check and its pin.

        The native integration check is a check in LCDM. The 25 focused
        points of a probe (13 inside the joint 68% region, 12 between 68%
        and 95%) are drawn from the frozen example's conditional LCDM Fisher
        summary (w0 = -1, wa = 0 fixed; u.NATIVE_FOCUSED).

        The trials build the frozen example, as the broad half does
        (projection_suites._focused_native_table_inputs).

        The pin is the digest of the table's payload (names, values, seed)
        in tests/fisher_reference/pins.json; tests/fisher_region.py draw
        --tables native writes both.

        Arguments:
          example = the frozen example of the probe, example1 (shear) or
                    example2 (3x2pt).

        Returns:
          (table path, pin); the run's copy of the table in a run of
          run_end_to_end.sh, else the committed one.
        """
        relative = self.u.NATIVE_FOCUSED[example][1]
        return self.u.test_input(relative), self.u.focused_pin(relative)


    def _native_selected_setting(
        self,
        path,  # a native_integration_selection.txt
    ):
        """Return the selected native setting of a selection table, or None.

        The table has one row per candidate: the controls first (one column
        per name of the header line), the last column the selected flag (1
        for the postprocessing choice).

        Arguments:
          path = the selection table.

        Returns:
          the controls of the selected row as a tuple of floats, or None
          when the file is missing or does not select exactly one row.
        """
        import numpy as np

        if not os.path.isfile(path):
            return None
        table = np.atleast_2d(np.loadtxt(path, comments="#"))
        chosen = np.flatnonzero(1 == table[:, -1])
        if 1 != len(chosen):
            return None
        count = len(self.reference)
        return tuple(float(value) for value in table[chosen[0], :count])


    def install_native(
        self,
        directory,  # folder of a completed native scan (--native-output)
        published=None,  # folder of the published records
    ):
        """Install a native scan's records and compare its postprocessing choice.

        Copies the per-likelihood tables, the selection table and the figure
        from directory into published, then compares the new selected setting
        with the published one. The installed selection table is the record of
        the postprocessing setting (not a yaml default).

        Arguments:
          directory = folder of a completed native scan (--native-output).
          published = folder of the published records (default:
                      NATIVE_PUBLISHED, tests/data_vector/figures or its copy
                      in a test run).

        Returns:
          0. A changed setting is printed on a line that starts with
          "CHANGED" (git diff shows the new records).

        Raises:
          FileNotFoundError when a record of the scan is missing;
          ValueError when a per-likelihood table holds times measured at a
          count other than the timing count (common.timing_record_problem).
        """
        import shutil

        from shared_test_units.common import timing_record_problem

        if published is None:
            published = self.published
        names = []
        for family in NATIVE_FAMILIES:
            names.append(f"native_integration_{family}.txt")
        for name in ("native_integration_selection.txt",
                     "native_integration_candidates.png"):
            names.append(name)
        if self.install_pdf:
            names.append("native_integration_candidates.pdf")
        for name in names:
            if not os.path.isfile(os.path.join(directory, name)):
                raise FileNotFoundError(f"{directory} lacks {name}; rerun the native scan.")
        # the published times (Figure 2) must come from the timing count
        if self.check_timing:
            for name in names:
                if not name.endswith(".txt"):
                    continue
                problem = timing_record_problem(
                    path=os.path.join(directory, name),
                    pattern=r"time = .*?, (\d+) OpenMP threads",
                )
                if problem is not None:
                    raise ValueError(problem)
        selection = "native_integration_selection.txt"
        old = self._native_selected_setting(os.path.join(published, selection))
        new = self._native_selected_setting(os.path.join(directory, selection))
        if new is None:
            raise ValueError(f"{directory}/{selection} has no selected row.")
        os.makedirs(published, exist_ok=True)
        for name in names:
            shutil.copyfile(os.path.join(directory, name), os.path.join(published, name))
            print(f"Installed {os.path.join(published, name)}", flush=True)
        keys = ("integration_accuracy", "integration_accuracy_ss",
                "integration_accuracy_gs", "integration_accuracy_gg")
        if old == new:
            print(f"Native postprocessing setting unchanged: {dict(zip(keys, new))}",
                  flush=True)
            return 0
        print(
            "CHANGED: native postprocessing setting "
            f"{dict(zip(keys, new))}; previously {old}. The README conclusion of "
            "'The 17-setting scan' quotes the setting.",
            flush=True,
        )
        return 0


    @pytest.mark.parametrize(
        "family",
        [
            "shear_nla",
            "shear_tatt",
            "3x2pt_nla",
            "3x2pt_tatt",
        ],
    )
    def test_focused_native_accuracy(
        self,
        family,  # survey probe and intrinsic-alignment prescription
    ):
        """Require ordinary quadrature to agree with level seven on the 25 full draws.

        Use the project's joint Fisher directory or its focused LCDM table.
        TATT rows include every sampled intrinsic-alignment parameter.

        Arguments:
          family = a key of NATIVE_FAMILIES; pytest runs the function once
                   per entry of the parametrize list above.
        """
        directory, table, table_hash = self.focused_inputs(NATIVE_FAMILIES[family]["example"])
        projection_suites.check_focused_native_accuracy(
            u=self.u,
            family=family,
            config=NATIVE_FAMILIES[family],
            directory=directory,
            table_hash=table_hash,
            reference_setting=self.reference,
            finer_setting=self.finer,
            store=self._open_reference_store(),
            table=table,
        )


    # The stored reference the agreement check recomputes: the level-7
    # reference of cosmic shear with TATT on its 25 focused points. TATT is
    # the family whose vectors differ most between two processes (FAST-PT
    # amplifies the last bits of CAMB's linear power), and cosmic shear is
    # the cheapest probe to evaluate.
    def check_reference_store(
        self,
        dry_run=False,  # True checks the stored files only (no model)
    ):
        """Recompute the first row of one stored reference and compare it with the store.

        First every manifest entry is checked against its file (alone with
        dry_run). Then the first point of the stored level-7 reference of
        AGREEMENT_FAMILY is evaluated again and
        delta chi2 = (v_new - v_stored)^T C^-1 (v_new - v_stored) is printed.

        Arguments:
          dry_run = True checks the stored files only.

        Returns:
          0 when the row agrees to delta chi2 < AGREEMENT_LIMIT, when the
          store holds no entry with today's key, or with dry_run; 1 when the
          row differs by more.

        Raises:
          ValueError when the manifest cannot be read or the stored entry
          does not belong to today's precision and mask.
        """
        store_path = os.path.join(self.u.TESTS_DIR, reference_store.STORE_SUBFOLDER)
        checked, problems = reference_store.verify_store(path=store_path)
        print(f"reference store: {checked} entries hold the numbers of the manifest",
              flush=True)
        for line in problems:
            print(f"  not reusable (computed again when needed): {line}", flush=True)
        if dry_run:
            return 0
        family = AGREEMENT_FAMILY
        config = NATIVE_FAMILIES[family]
        directory, table, table_hash = self.focused_inputs(config["example"])
        common, _ = projection_suites._focused_native_inputs(
            u=self.u,
            family=family,
            config=config,
            directory=directory,
            table_hash=table_hash,
            table=table,
        )
        store = self._open_reference_store()
        setting = self.reference
        key = projection_suites._native_reference_key(
            store=store,
            u=self.u,
            config=config,
            expected_camb=common["expected_camb"],
            family=family,
            setting=setting,
            points=common["points"],
            inputs=common.get("inputs"),
        )
        entry = reference_store.lookup(context=store, key=key)
        if entry is None:
            print(f"reference store agreement: no entry for {key['name']} "
                  f"({key['reason']}); nothing to compare", flush=True)
            return 0
        # the same trial at the first focused point only
        first = dict(common)
        first["points"] = common["points"][:1]
        vectors, _, precision = projection_suites._native_trial(
            setting=setting,
            expected_precision=None,
            **first,
        )
        reference_store.check_entry(
            entry=entry,
            precision=precision,
            mask=reference_store.mask_from_precision(precision=precision),
            count=len(common["points"]),
        )
        difference = vectors[0] - entry["vectors"][0]
        delta = float(difference @ precision @ difference)
        row_id = common["points"][0][0]
        print(f"reference store agreement: {family} {setting}, Fisher row {row_id}: "
              f"delta chi2 {delta:.3g} between the stored and the new vector "
              f"(limit {AGREEMENT_LIMIT:g}; {entry['file']})", flush=True)
        if not delta < AGREEMENT_LIMIT:
            return 1
        return 0


    def select_focused_native(
        self,
        probe,  # "shear" or "3x2pt"
        output,  # new folder receiving the records
        recompute_references=False,  # True computes the stored references again
        mpi_comm=None,  # distribute the rows of every trial over these ranks
    ):
        """Select the MCMC native setting of one probe on its 25 focused points.

        The NLA and TATT families walk the native candidates in node-count order
        and stop at the first with delta chi2 < 0.2 at every focused point against
        the reference and the finer reference
        (projection_suites.select_focused_native_setting). References come from
        the reference store when their key matches.

        With MPI, rank 0 walks the candidates and the other ranks evaluate
        the rows rank 0 sends them.

        Arguments:
          probe                = shear or 3x2pt; the NLA and TATT families
                                 of that probe are selected together.
          output               = new folder that receives the records.
          recompute_references = True computes the stored level-7 references
                                 again and rewrites their store entries.
          mpi_comm             = MPI communicator whose ranks share the rows
                                 of every trial, or None for one process.

        Returns:
          0. The records go to output (focused_native_selection_<probe>.txt,
          focused_<family>.txt).

        Raises:
          RuntimeError when the reference is unstable or no candidate passes.
        """
        families = {}
        for ia in ("nla", "tatt"):
            family = f"{probe}_{ia}"
            families[family] = NATIVE_FAMILIES[family]
        directory, table, table_hash, store = None, None, None, None
        root = mpi_comm is None or 0 == mpi_comm.Get_rank()
        error = None
        if root:
            try:
                directory, table, table_hash = self.focused_inputs(families[f"{probe}_nla"]["example"])
                store = self._open_reference_store(recompute=recompute_references)
            except Exception as caught:
                error = str(caught)
        # Only rank 0 reads the table and opens the store. If it failed alone,
        # the other ranks would wait forever for its first request. bcast is
        # a collective call: every rank calls it, and every rank receives
        # rank 0's value of error (None on success), so all ranks stop
        # together with the same message.
        if mpi_comm is not None:
            error = mpi_comm.bcast(error, root=0)
        if error is not None:
            raise RuntimeError(error)
        setting = projection_suites.select_focused_native_setting(
            u=self.u,
            label=probe,
            families=families,
            directory=directory,
            table_hash=table_hash,
            table=table,
            candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
            reference_setting=self.reference,
            finer_setting=self.finer,
            output=output,
            store=store,
            mpi_comm=mpi_comm,
        )
        if root and self.joint_reference is not None:
            print(f"{probe}: selected MCMC native setting {setting}", flush=True)
        return 0


    def apply_focused_native(
        self,
        directory,  # folder of a completed selection (--select-focused-native)
        probe,  # "shear" or "3x2pt"
        project=None,  # project folder to write; None = this project
        figures=None,  # published records folder; None = <project>/tests/data_vector/figures
        change_log=None,  # tab-separated log of every yaml change, or None
        write=False,  # True writes the yamls and the records; False only reports
        yamls=None,  # the working copies of a test run to write instead, or None
    ):
        """Make a focused native selection the MCMC default and publish its records.

        The selected setting goes into the class yamls of
        FOCUSED_NATIVE_DEFAULTS[probe] and every pinning yaml (apply_defaults),
        and the records are copied into figures. With write=False it only
        reports; with yamls (a test run) it writes the working copies and
        publishes nothing.

        Arguments:
          directory  = folder of a completed selection
                       (--select-focused-native --output).
          probe      = shear or 3x2pt.
          project    = project folder whose yamls are written; None means
                       this project.
          figures    = folder of the published records; None means
                       <project>/tests/data_vector/figures.
          change_log = tab-separated file that logs every yaml change (or
                       recommendation), or None.
          write      = True writes the yamls and publishes the records;
                       False only reports the changes.
          yamls      = folder of the working copies of a test run (RUN/yamls)
                       to write instead, or None; nothing is then published
                       into tests/.

        Returns:
          0. A changed default is printed on a line that starts with
          "CHANGED"; git diff shows the yamls.

        Raises:
          ValueError when the record names no selected setting or a record
          file is missing.
        """
        import shutil

        from .survey_settings import apply_defaults

        if project is None:
            project = os.path.dirname(self.u.TESTS_DIR)
        if figures is None:
            figures = os.path.join(project, "tests", "data_vector", "figures")
        record = os.path.join(directory, f"focused_native_selection_{probe}.txt")
        names = [os.path.basename(record)]
        for ia in ("nla", "tatt"):
            names.append(f"focused_{probe}_{ia}.txt")
        # validate every input before the first write
        for name in names:
            if not os.path.isfile(os.path.join(directory, name)):
                raise ValueError(f"{directory} lacks {name}; rerun --select-focused-native.")
        setting = projection_suites.read_focused_native_selection(record)
        if setting is None:
            raise ValueError(f"{record} names no selected MCMC setting.")
        values = {}
        for key, value in zip(projection_suites.NATIVE_KEYS, setting, strict=True):
            values[key] = value
        if yamls is not None:
            from .survey_settings import apply_working

            made = apply_working(
                folder=yamls,
                likelihoods=self.defaults[probe],
                values=values,
                selection=f"test_accuracy.py --select-focused-native ({probe})",
                change_log=change_log,
            )
            print(f"working copies: MCMC native default of {probe} {values} "
                  f"({len(made)} yaml lines changed in {yamls})", flush=True)
            # in a test run the records go into the run's copy of the published
            # folder (RUN/tests/data_vector/figures), where publish --kind run
            # finds them; never into tests/
            from shared_test_units.baseline_yamls import run_tests_dir

            if run_tests_dir() is not None:
                run_figures = os.path.join(run_tests_dir(), "data_vector", "figures")
                os.makedirs(run_figures, exist_ok=True)
                for name in names:
                    shutil.copyfile(os.path.join(directory, name),
                                    os.path.join(run_figures, name))
                    print(f"Installed {os.path.join(run_figures, name)}", flush=True)
            return 0
        made = apply_defaults(
            project=project,
            likelihoods=self.defaults[probe],
            values=values,
            selection=f"test_accuracy.py --select-focused-native ({probe})",
            change_log=change_log,
            write=write,
            excluded=self.excluded,
        )
        if not write:
            if made:
                print(f"RECOMMENDED: MCMC native default of {probe} {values} "
                      f"({len(made)} yaml lines, not written; --write-yamls writes "
                      "them and publishes the records)", flush=True)
            else:
                print(f"MCMC native default of {probe} unchanged: {values}", flush=True)
            return 0
        os.makedirs(figures, exist_ok=True)
        for name in names:
            shutil.copyfile(os.path.join(directory, name), os.path.join(figures, name))
            print(f"Installed {os.path.join(figures, name)}", flush=True)
        if made:
            print(f"CHANGED: MCMC native default of {probe} is now {values} "
                  f"({len(made)} yaml lines). The README quotes the MCMC settings.",
                  flush=True)
        else:
            print(f"MCMC native default of {probe} unchanged: {values}", flush=True)
        return 0


    @pytest.mark.skipif(
        "1" != os.environ.get("COCOA_NATIVE_COST_SEARCH"),
        reason="set COCOA_NATIVE_COST_SEARCH=1 to time quadrature refinements",
    )
    @pytest.mark.parametrize("probe", ["shear", "3x2pt"])
    def test_native_cost_search(
        self,
        probe,  # survey data vector, evaluated under NLA and TATT
    ):
        """Measure only settings required to find ordinary and broad-prior accuracy.

        Arguments:
          probe = shear or 3x2pt; pytest runs the function once per value.
        """
        families = {}
        for ia in ("nla", "tatt"):
            family = f"{probe}_{ia}"
            families[family] = NATIVE_FAMILIES[family]
        # the LCDM points of the native check: the probe's focused table and
        # the 25 broad points, scored against the reference of Table 2
        directory, table, table_hash = self.focused_inputs(families[f"{probe}_nla"]["example"])
        active = ("integration_accuracy_ss",)
        if "3x2pt" == probe:
            active = projection_suites.NATIVE_KEYS[1:]
        if self.joint_reference is not None:
            projection_suites.search_native_integration_cost(
                u=self.u,
                families=families,
                active_keys=active,
                directory=directory,
                table_hash=table_hash,
            )
            return
        projection_suites.search_native_integration_cost(
            u=self.u,
            families=families,
            active_keys=active,
            directory=directory,
            table_hash=table_hash,
            table=table,
            broad_points=self._native_points(),
            reference_setting=self.reference,
            report_name=probe,
        )


    def cost_point_seed(
        self,
        rule,  # a name of COST_POINT_RULES
    ):
        """Return the seed of the cost-diagnostic point that a rule selects.

        The record is the broad score record of the N-random-models check; its
        row i belongs to the broad point of seed seeds[i], and its third column
        is the delta chi2 of the MCMC settings.

        Arguments:
          rule = "largest": the row with the largest delta chi2 (first on a tie).

        Returns:
          (seed, row, delta chi2, record path relative to tests/).

        Raises:
          ValueError for an unknown rule, or when the record and the point
          table have different row counts.
        """
        from shared_test_units.baseline_yamls import tests_path

        if rule not in COST_POINT_RULES:
            raise ValueError(f"unknown --cost-point rule {rule!r}; use one of {COST_POINT_RULES}")
        relative = self.u.EXAMPLES["example2"]["nmodels_broad_scores"]
        scores = np.loadtxt(tests_path(self.u, relative), ndmin=2)
        table = tests_path(self.u, self.u.NMODELS_POINT_TABLES["example2"][0])
        with np.load(table, allow_pickle=False) as saved:
            seeds = saved["seeds"].tolist()
        if len(seeds) != len(scores):
            raise ValueError(f"{relative} has {len(scores)} rows, the point table "
                             f"{len(seeds)}")
        row = int(np.argmax(scores[:, 2]))
        return int(seeds[row]), row, float(scores[row, 2]), relative


    # __name__ is "__main__" only when this file runs directly as a
    # script; pytest imports the module instead, so this block stays
    # idle under pytest
    def main(self, native_suite):
        """Run the same project test class directly or under the MPI launcher."""
        if sys.argv[1:2] == ["--native-mpi"]:
            import argparse

            parser = argparse.ArgumentParser()
            parser.add_argument("--native-mpi", action="store_true", required=True)
            parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
            parser.add_argument("--recompute-references", action="store_true",
                                help="compute the finer references again and rewrite "
                                     "their reference-store entries")
            args = parser.parse_args()
            # One instance of the test class, for one method. The test method
            # reads native_output and recompute_references from its instance,
            # the way this script passes the options; a set native_output also
            # lifts the skip that pytest applies to the hours-long scan.
            test = native_suite("test_native_integration_accuracy")
            test.native_output = args.native_output
            test.recompute_references = args.recompute_references
            suite = unittest.TestSuite()
            suite.addTest(test)
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
        elif sys.argv[1:2] == ["diagnose"]:
            from shared_test_units.accuracy_diagnostic import main

            # --cost-point RULE: the point chosen by a rule (cost_point_seed),
            # passed on to the diagnosis as --seed
            argv = sys.argv[2:]
            if "--cost-point" in argv:
                if "--seed" in argv:
                    raise SystemExit("Use --cost-point or --seed, not both.")
                position = argv.index("--cost-point")
                if position + 1 == len(argv):
                    raise SystemExit(f"--cost-point needs a rule: {COST_POINT_RULES}")
                rule = argv[position + 1]
                seed, row, value, record = self.cost_seed(rule=rule)
                print(f"cost-diagnostic point: --cost-point {rule} is seed {seed} (broad "
                      f"row {row}, MCMC delta chi2 {value:.3g} in {record})", flush=True)
                # the slice assignment replaces the two entries
                # "--cost-point RULE" of argv, in place, by "--seed SEED"
                argv[position:position + 2] = ["--seed", str(seed)]
            main(u=self.u, argv=argv)
        elif sys.argv[1:2] == ["--redraw-native"]:
            import argparse
            from shared_test_units.figures import plot_native_integration

            parser = argparse.ArgumentParser(description="Redraw the native integration comparison.")
            parser.add_argument("--redraw-native", required=True, metavar="TABLE_DIRECTORY")
            args = parser.parse_args()
            plot_native_integration(
                directory=args.redraw_native,
                families=NATIVE_FAMILIES,
                n_candidates=None,
                tolerance=0.2,
            )
        elif sys.argv[1:2] == ["--install-native"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Install a native scan's records into tests/data_vector/"
                            "figures and print whether its postprocessing setting "
                            "changed.")
            parser.add_argument("--install-native", required=True, metavar="SCAN_DIRECTORY")
            parser.add_argument("--figures", default=self.published,
                                help="published folder (default tests/data_vector/figures)")
            args = parser.parse_args()
            raise SystemExit(self.install_native(directory=args.install_native,
                                            published=args.figures))
        elif sys.argv[1:2] == ["--select-focused-native"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Select the MCMC native setting of a probe on its 25 "
                            "focused points (first passing candidate in node-count "
                            "order).")
            parser.add_argument("--select-focused-native", action="store_true", required=True)
            parser.add_argument("--mpi", action="store_true",
                                help="split the focused points across MPI ranks")
            parser.add_argument("--probe", choices=tuple(self.defaults), required=True)
            parser.add_argument("--output", required=True, metavar="FRESH_DIRECTORY")
            parser.add_argument("--recompute-references", action="store_true",
                                help="compute the level-7 references again and rewrite "
                                     "their reference-store entries")
            args = parser.parse_args()
            comm = None
            if args.mpi:
                from mpi4py import MPI
                comm = MPI.COMM_WORLD
            raise SystemExit(self.select_focused_native(
                mpi_comm=comm,
                probe=args.probe,
                output=args.output,
                recompute_references=args.recompute_references,
            ))
        elif sys.argv[1:2] == ["--apply-focused-native"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Report (default) or write (--write-yamls) a focused "
                            "native selection in the class yamls and every pinning "
                            "example or benchmark yaml; --write-yamls also publishes "
                            "its records.")
            parser.add_argument("--apply-focused-native", required=True,
                                metavar="SELECTION_DIRECTORY")
            parser.add_argument("--probe", choices=tuple(self.defaults), required=True)
            parser.add_argument("--project", default=None,
                                help="project folder to write (default this project; "
                                     "a copy in dry runs)")
            parser.add_argument("--figures", default=None,
                                help="published records folder (default "
                                     "<project>/tests/data_vector/figures)")
            parser.add_argument("--change-log", default=None,
                                help="tab-separated log of every yaml change "
                                     "(or recommendation)")
            parser.add_argument("--write-yamls", action="store_true",
                                help="write the yamls and publish the records "
                                     "(default: report the changes only)")
            parser.add_argument("--yamls", default=None, metavar="WORKING_COPIES",
                                help="write the working copies of a test run "
                                     "(RUN/yamls) instead; no record is published")
            args = parser.parse_args()
            if args.yamls is not None and (args.write_yamls or args.project is not None
                                           or args.figures is not None):
                parser.error("--yamls writes only the working copies; drop "
                             "--write-yamls, --project and --figures")
            raise SystemExit(self.apply_focused_native(
                directory=args.apply_focused_native,
                probe=args.probe,
                project=args.project,
                figures=args.figures,
                change_log=args.change_log,
                write=args.write_yamls,
                yamls=args.yamls,
            ))
        elif self.diagnostic_seed is not None and sys.argv[1:2] == ["--cost-seed"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Print the seed of the cost-diagnostic point: the native "
                            "point with the largest 3x2pt NLA delta chi2 at level 0.")
            parser.add_argument("--cost-seed", required=True, metavar="NATIVE_3X2PT_NLA_RECORD")
            args = parser.parse_args()
            print(self.diagnostic_seed(record=args.cost_seed))
        elif sys.argv[1:2] == ["--check-reference-store"]:
            import argparse

            parser = argparse.ArgumentParser(
                description="Recompute the first row of one stored reference and "
                            "compare it with the reference store.")
            parser.add_argument("--check-reference-store", action="store_true", required=True)
            parser.add_argument("--dry-run", action="store_true",
                                help="check the stored files against the manifest only "
                                     "(no model)")
            args = parser.parse_args()
            raise SystemExit(self.check_reference_store(dry_run=args.dry_run))
        else:
            unittest.main(verbosity=2)



def fourier_focused_test(u, reference):
    """Bind a focused test to the project's own pinned Fourier Fisher tables."""
    @pytest.mark.parametrize(
        "family",
        [
            "shear_nla",
            "shear_tatt",
            "3x2pt_nla",
            "3x2pt_tatt",
        ],
    )
    def test_focused_native_accuracy(
        family,  # survey probe and intrinsic-alignment prescription
    ):
        """Require MCMC quadrature to agree with level seven on the 25 full draws.

        Each probe uses its own CPL Fisher calibration. NLA and TATT compare the
        same cosmologies and nuisances, with the extra TATT coefficients fixed at
        the project's test values.

        Arguments:
          family = a key of NATIVE_FAMILIES; pytest runs the function once
                   per entry of the parametrize list above.
        """
        directory, table_hash = reference(NATIVE_FAMILIES[family]["example"])
        projection_suites.check_focused_native_accuracy(
            u=u,
            family=family,
            config=NATIVE_FAMILIES[family],
            directory=directory,
            table_hash=table_hash,
            reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
            finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
        )

    return test_focused_native_accuracy


def fourier_main(u, native_suite):
    """Run the Fourier native scan, cost diagnostic, redraw or unit tests."""
    if sys.argv[1:2] == ["--native-mpi"]:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--native-mpi", action="store_true", required=True)
        parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
        args = parser.parse_args()
        # One instance of the test class, for one method. The test method
        # reads native_output from its instance; a set native_output also
        # lifts the skip that pytest applies to the hours-long scan.
        test = native_suite("test_native_integration_accuracy")
        test.native_output = args.native_output
        suite = unittest.TestSuite()
        suite.addTest(test)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        # status 1 also for a skipped scan: the user asked for the scan
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    elif sys.argv[1:2] == ["diagnose"]:
        from shared_test_units.accuracy_diagnostic import main

        main(u=u, argv=sys.argv[2:])
    elif sys.argv[1:2] == ["--redraw-native"]:
        import argparse
        from shared_test_units.figures import plot_native_integration

        parser = argparse.ArgumentParser(
            description="Redraw the native integration comparison.",
        )
        parser.add_argument(
            "--redraw-native",
            required=True,
            metavar="TABLE_DIRECTORY",
        )
        args = parser.parse_args()
        plot_native_integration(
            directory=args.redraw_native,
            families=NATIVE_FAMILIES,
            n_candidates=None,
            tolerance=0.2,
        )
    else:
        unittest.main(verbosity=2)
