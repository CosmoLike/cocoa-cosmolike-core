"""Shared real-space early-exit and cap scan for the matching forecast surveys."""

import argparse
from ctypes import CDLL
import hashlib
import os
import sys
import time
import traceback

import numpy as np
from shared_test_units import nonlimber_scan_common as scan_helpers
from shared_test_units.nonlimber_scan_common import (
    apply_setting,
    eligible_positions,
    example_setting,
    format_number,
    selection_order,
    sha256_of_file,
)
from shared_test_units.suites import (
    nmodels_current_info,
    nmodels_draw,
    nmodels_focused_points,
)
from shared_test_units.projection_suites import (
    _interface,
    _masked_vector_fn,
    _native_space,
)


class RealSettingsScan:
    def __init__(
        self, *, source_file, module_doc, TESTS_DIR, u, DELTA_CHI2_LIMIT,
        SCAN_SETTINGS, REFERENCE_CAP, REFERENCE_PAIR, STABILITY_CAP,
        REQUIRED_CAMB_PHYSICS, SHIPPED_KEYS, RECORDED_LIKELIHOOD_KEYS,
        SCAN_OUTPUT, RECORD_FILES, SELECTION_PREFIXES, NONLIMBER_DEFAULTS,
    ):
        self.source_file = source_file
        self.module_doc = module_doc
        self.TESTS_DIR = TESTS_DIR
        self.u = u
        self.DELTA_CHI2_LIMIT = DELTA_CHI2_LIMIT
        self.SCAN_SETTINGS = SCAN_SETTINGS
        self.REFERENCE_CAP = REFERENCE_CAP
        self.REFERENCE_PAIR = REFERENCE_PAIR
        self.STABILITY_CAP = STABILITY_CAP
        self.REQUIRED_CAMB_PHYSICS = REQUIRED_CAMB_PHYSICS
        self.SHIPPED_KEYS = SHIPPED_KEYS
        self.RECORDED_LIKELIHOOD_KEYS = RECORDED_LIKELIHOOD_KEYS
        self.SCAN_OUTPUT = SCAN_OUTPUT
        self.RECORD_FILES = RECORD_FILES
        self.SELECTION_PREFIXES = SELECTION_PREFIXES
        self.NONLIMBER_DEFAULTS = NONLIMBER_DEFAULTS

    def install_record(
        self,
        source,  # a record of a broad scan (for example in a run folder)
        target,  # the record it replaces (by default the committed one)
    ):
        """Copy a broad scan record onto the published one and compare the choices.

        Arguments:
          source = path of a broad scan record (for example in a run folder).
          target = path of the record it replaces (by default the committed
                   one).

        Returns:
          0; a changed choice (or a replaced record that named none) is
          printed on a line that starts with "CHANGED".

        Raises:
          ValueError when source names no selected postprocessing setting, or
          holds times measured at a count other than the timing count
          (common.timing_record_problem).
        """
        import shutil

        from shared_test_units.common import timing_record_problem

        new = self.recorded_selection(path=source, bank="broad")
        if new is None:
            raise ValueError(f"{source} names no selected postprocessing setting")
        # the published times (Table 7) must come from the timing count
        problem = timing_record_problem(
            path=source,
            pattern=r"^# threads: (\d+) OpenMP per process",
        )
        if problem is not None:
            raise ValueError(problem)
        old = self.recorded_selection(path=target, bank="broad")
        if os.path.abspath(source) != os.path.abspath(target):
            shutil.copyfile(source, target)
            print(f"Installed {target}", flush=True)
        if new == old:
            print(f"Postprocessing setting unchanged: {new}", flush=True)
            return 0
        print(f"CHANGED: postprocessing setting {new}; replaced record: {old}. "
              "The README non-Limber early-exit section quotes it.", flush=True)
        return 0


    def recorded_selection(
        self,
        path,  # a record of this script
        bank="broad",  # the test sample of the record
    ):
        """Return the selected setting of a record, or None.

        Arguments:
          path = a record of this script.
          bank = "focused" (the MCMC setting) or "broad" (the postprocessing setting).

        Returns:
          the text after SELECTION_PREFIXES[bank] (for example
          "lmax_nonlimber 225, nonlimber_tolerance_gs 0.0001,
          nonlimber_tolerance_gg 0.0001"), or None when the file is missing
          or has no line that starts with SELECTION_PREFIXES[bank].
        """
        prefix = self.SELECTION_PREFIXES[bank]
        if not os.path.isfile(path):
            return None
        with open(path) as handle:
            for line in handle:
                if line.startswith(prefix):
                    return line[len(prefix):].strip()
        return None


    def parse_selection(self, text):
        return scan_helpers.parse_selection(
            text=text,
            SHIPPED_KEYS=self.SHIPPED_KEYS,
        )


    def apply_selection(
        self,
        source,  # a focused record (for example in a run folder)
        target,  # the published focused record
        project,  # project folder whose yamls are written
        change_log,  # tab-separated log of every yaml change, or None
        write=False,  # True writes the yamls; False only reports
        yamls=None,  # the working copies of a test run to write instead, or None
    ):
        """Make the MCMC setting of a focused record the default, then publish it.

        With yamls (a test run) the selection goes into the working copies of
        the run (apply_selected_settings.apply_working) and nothing is
        published: the record stays in the run folder.

        Steps:
          1. read the selected MCMC setting of source;
          2. write it into the class yamls of NONLIMBER_DEFAULTS and into
             every example or benchmark yaml that pins one of the keys
             (apply_selected_settings.apply_defaults), or with write=False
             only report those changes;
          3. with write=True, copy source onto target (a record that is not
             the default is not published).

        Arguments:
          source     = path of a focused record (for example in a run folder).
          target     = path of the published focused record.
          project    = project folder whose yamls are written.
          change_log = path of the tab-separated log of every yaml change, or
                       None (no log).
          write      = True writes the yamls and publishes source; False only
                       reports the lines that would change.
          yamls      = folder of the working copies of a test run, written in
                       place of the project's yamls; None writes the
                       project's yamls.

        Returns:
          0; a changed default prints a line that starts with "CHANGED", a
          recommended one a line that starts with "RECOMMENDED".

        Raises:
          ValueError when source names no selected MCMC setting.
        """
        import shutil

        # apply_selected_settings.py sits next to this script (the folder
        # Python puts first on the import path when it runs a script)
        from apply_selected_settings import apply_defaults

        text = self.recorded_selection(path=source, bank="focused")
        if text is None:
            raise ValueError(f"{source} names no selected MCMC setting")
        values = self.parse_selection(text)
        if yamls is not None:
            from apply_selected_settings import apply_working

            made = apply_working(
                folder=yamls,
                likelihoods=self.NONLIMBER_DEFAULTS,
                values=values,
                selection="nonlimber_settings_scan.py --bank focused",
                change_log=change_log,
            )
            print(f"working copies: MCMC non-Limber default {text} ({len(made)} yaml "
                  f"lines changed in {yamls})", flush=True)
            # in a test run the record goes into the run's copy of the published
            # file (RUN/tests/...), where publish --kind run finds it; never
            # into tests/
            from shared_test_units.baseline_yamls import run_tests_dir

            if run_tests_dir() is not None:
                relative = os.path.relpath(self.RECORD_FILES["focused"], self.TESTS_DIR)
                run_record = os.path.join(run_tests_dir(), relative)
                os.makedirs(os.path.dirname(run_record), exist_ok=True)
                shutil.copyfile(source, run_record)
                print(f"Installed {run_record}", flush=True)
            return 0
        made = apply_defaults(
            project=project,
            likelihoods=self.NONLIMBER_DEFAULTS,
            values=values,
            selection="nonlimber_settings_scan.py --bank focused",
            change_log=change_log,
            write=write,
        )
        if not write:
            if made:
                print(f"RECOMMENDED: MCMC non-Limber default {text} ({len(made)} yaml "
                      "lines, not written; --write-yamls writes them)", flush=True)
            else:
                print(f"MCMC non-Limber default unchanged: {text}", flush=True)
            return 0
        if os.path.abspath(source) != os.path.abspath(target):
            os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
            shutil.copyfile(source, target)
            print(f"Installed {target}", flush=True)
        if made:
            print(f"CHANGED: MCMC non-Limber default is now {text} ({len(made)} yaml "
                  "lines). The README non-Limber early-exit section quotes it.",
                  flush=True)
        else:
            print(f"MCMC non-Limber default unchanged: {text}", flush=True)
        return 0


    def project_relative(self, path):
        """Return a path relative to the project folder, for the record.

        The record must not carry the user's local folders.

        Arguments:
          path = an absolute path inside the project.

        Returns:
          the path relative to the survey project.
        """
        project_dir = os.path.dirname(self.TESTS_DIR)
        return os.path.relpath(path, project_dir)


    def prepare_environment(self):
        return scan_helpers.prepare_environment(
            u=self.u,
        )


    def build_model(self, info):
        return scan_helpers.build_model(
            info=info,
            u=self.u,
        )


    def evaluate_point(
        self,
        model,  # the Cobaya model
        point,  # {sampled name: value}
    ):
        return scan_helpers.evaluate_point(
            model=model,
            point=point,
            u=self.u,
        )


    def vector_reader(self, model):
        """Return what the scan needs to read and score the data vector.

        Arguments:
          model = the Cobaya model (unused here; the harness functions read the
                  compiled interface directly).

        Returns:
          (ci, read_vector, precision, space): the compiled interface; a
          zero-argument function returning the masked theory vector (masked
          entries 0) of the state loaded in cosmolike; the (n, n) masked
          inverse covariance; "real" or "fourier".
        """
        ci = _interface(self.u)
        read_vector = _masked_vector_fn(self.u, ci)
        precision = np.array(ci.get_inv_cov_masked(), dtype="float64")
        space = _native_space(self.u, ci)
        return ci, read_vector, precision, space


    def load_scan_inputs(
        self,
        bank,  # the test sample: "focused" or "broad"
    ):
        """Load the N-models example configuration and the points of one sample.

        The configuration is the one the N-random-models check builds its ordinary
        model from; the points come from its pinned point tables.

        Arguments:
          bank = "focused" or "broad", the value of the --bank option.

        Returns:
          dict with
            "example"        = the EXAMPLES key of the N-models check;
            "info"           = the Cobaya input dictionary;
            "likelihood"     = the likelihood name, e.g. "lsst_y1.combo_3x2pt";
            "configuration"  = the configuration file, relative to the project;
            "archive"        = the archive path, relative to the project;
            "archive_sha256" = the archive's SHA-256 digest;
            "bank"           = the test sample, "focused" or "broad";
            "points"         = list of {sampled name: value} dictionaries, 25
                               (focused) or 50 (broad);
            "held"           = boolean array (n_points,), True for a held point.

        Raises:
          ValueError when bank is neither "focused" nor "broad";
          FileNotFoundError when the archive is missing;
          ValueError when the archive's arrays have inconsistent shapes.
        """
        # refuse an unknown sample before the configuration is loaded
        if bank not in ("focused", "broad"):
            raise ValueError(
                f"unknown test sample {bank!r}; --bank takes focused or broad",
            )
        # NMODELS_EXAMPLES holds (example key, display label) pairs; the
        # N-models check of every project scans one example
        example = self.u.NMODELS_EXAMPLES[0][0]
        likelihood_name = self.u.EXAMPLES[example]["likelihood"]
        current_prior = getattr(
            self.u,
            "NMODELS_CURRENT_PRIOR",
            False,
        )
        if current_prior:
            # the example yaml with every Cobaya default filled in; the second
            # return value (the evaluate point) is not needed here
            info, unused_fiducial = nmodels_current_info(
                u=self.u,
                example=example,
                high_accuracy=False,
            )
            # the committed name of the yaml (a run's working copy is labelled
            # as its baseline yaml), so the record does not name a job folder
            from shared_test_units.baseline_yamls import stable_path

            # realpath: stable_path resolves symbolic links, so the project
            # folder is resolved too
            project_dir = os.path.realpath(os.path.dirname(self.TESTS_DIR))
            configuration = os.path.relpath(
                stable_path(os.path.join(project_dir, self.u.EXAMPLES[example]["provenance"])),
                project_dir,
            )
        else:
            # the frozen configuration is checked against the SHA-256 manifest
            # of tests/frozen/ before it is used
            self.u.verify_frozen()
            info = self.u.load_frozen_info(
                example,
                tatt=False,
                high_accuracy=False,
            )
            configuration = os.path.join(
                "tests",
                "frozen",
                self.u.EXAMPLES[example]["frozen_module"],
            )
        info["theory"]["camb"]["extra_args"].update(self.u.NATIVE_SCAN_CAMB)
        shipped, _ = self.read_shipped_values(likelihood_name=likelihood_name)
        info["likelihood"][likelihood_name].update(shipped)
        # each table entry is (file name, pin); the point readers verify the
        # pin, so only the name is needed here
        if "focused" == bank:
            points, held = nmodels_focused_points(
                u=self.u,
                example=example,
            )
            table_name, _ = self.u.NMODELS_FOCUSED_POINT_TABLES[example]
        else:
            points, held = nmodels_draw(
                u=self.u,
                example=example,
            )
            table_name, _ = self.u.NMODELS_POINT_TABLES[example]
        archive = os.path.join(self.TESTS_DIR, table_name)
        return {
            "example": example,
            "info": info,
            "likelihood": likelihood_name,
            "configuration": configuration,
            "archive": self.project_relative(archive),
            "archive_sha256": sha256_of_file(archive),
            "bank": bank,
            "points": points,
            "held": np.asarray(held, dtype=bool),
        }


    def check_camb_physics(
        self,
        info,  # the Cobaya input dictionary the model is built from
        configuration,  # its file name, for the error message
    ):
        """Refuse a configuration off the current physics standard.

        Golden rule 13: every configuration a long run reads is checked before
        the run starts. The CAMB block must state HMCode2020 and N_eff = 3.046
        explicitly; a missing key is an error, never replaced by CAMB's default.

        Arguments:
          info          = the Cobaya input dictionary the model is built from.
          configuration = its file name, for the error message.

        Returns:
          dict {key: value} of the checked CAMB settings, for the record.

        Raises:
          ValueError naming the key, its value and the required value.
        """
        extra_args = info["theory"]["camb"]["extra_args"]
        checked = {}
        for key, required in (self.REQUIRED_CAMB_PHYSICS | self.u.NATIVE_SCAN_CAMB).items():
            if key not in extra_args:
                raise ValueError(
                    f"{configuration}: the CAMB extra_args do not state {key}; "
                    f"the run requires {key}: {required} written explicitly",
                )
            if extra_args[key] != required:
                raise ValueError(
                    f"{configuration}: CAMB {key} = {extra_args[key]!r}, the run "
                    f"requires {required!r}; move the configuration to the "
                    "current physics before scanning",
                )
            checked[key] = extra_args[key]
        return checked


    def read_shipped_values(self, likelihood_name):
        """Read the cap and tolerances of the Lambda-CDM example under test.

        Arguments:
          likelihood_name = the Cobaya likelihood name, e.g. "lsst_y1.combo_3x2pt";
                            its class yaml is likelihood/combo_3x2pt.yaml.

        Returns:
          (values, paths): {key: value} for SHIPPED_KEYS, and the class and
          example yaml paths relative to the project.

        Raises:
          KeyError naming a key the class yaml does not declare.
        """
        from cobaya.yaml import yaml_load_file

        # "lsst_y1.combo_3x2pt" -> "combo_3x2pt": the text after the last dot
        module_name = likelihood_name.split(".")[-1]
        path = os.path.join(
            os.path.dirname(self.TESTS_DIR),
            "likelihood",
            module_name + ".yaml",
        )
        declared = yaml_load_file(path)
        values = {}
        for key in self.SHIPPED_KEYS:
            if key not in declared:
                raise KeyError(
                    f"{path} does not declare {key}; every class yaml states "
                    "every CosmoLike option its likelihood reads",
                )
            values[key] = declared[key]
        example = self.u.NMODELS_EXAMPLES[0][0]
        source_path = os.path.join(os.path.dirname(self.TESTS_DIR),
                                   self.u.EXAMPLES[example]["provenance"])
        source = yaml_load_file(source_path)["likelihood"][likelihood_name]
        for key in self.SHIPPED_KEYS:
            if key in source:
                values[key] = source[key]
        # the committed name of the yaml (a run's working copy is labelled as
        # its baseline yaml), so the record does not name a job folder;
        # realpath: stable_path resolves symbolic links
        from shared_test_units.baseline_yamls import stable_path

        project_dir = os.path.realpath(os.path.dirname(self.TESTS_DIR))
        source_label = os.path.relpath(stable_path(source_path), project_dir)
        return values, self.project_relative(path) + " + " + source_label


    def build_settings(self, space):
        return scan_helpers.build_settings(
            space=space,
            SCAN_SETTINGS=self.SCAN_SETTINGS,
            REFERENCE_CAP=self.REFERENCE_CAP,
        )


    def reference_entry(
        self,
        inputs,  # the return value of load_scan_inputs
        recompute,  # True computes the reference again (--recompute-references)
    ):
        """Open the reference store and look up the reference of this sample.

        The key: the name of the example and its likelihood, the resolved
        likelihood block (Cobaya's update_info fills every class default)
        with the reference cap and both tolerances 0, the CAMB extra_args,
        the points of the sample and the computation identity. The MCMC cap
        and tolerances the likelihood is built with do not enter: the
        reference row sets its own with the compiled setters.

        Arguments:
          inputs    = the return value of load_scan_inputs.
          recompute = True turns the lookup into a miss.

        Returns:
          (store, key, entry): the store context, the key and the stored
          entry, or None when the reference is computed in this run.
        """
        from copy import deepcopy
        from cobaya.input import update_info
        from shared_test_units import reference_store

        store = reference_store.open_store(
            tests_dir=self.TESTS_DIR,
            producer=os.path.abspath(self.source_file),
            recompute=recompute,
        )
        resolved = update_info(deepcopy(inputs["info"]))
        block = resolved["likelihood"][inputs["likelihood"]]
        block["lmax_nonlimber"] = self.REFERENCE_CAP
        block["nonlimber_tolerance_gg"] = self.REFERENCE_PAIR[1]
        block["nonlimber_tolerance_gs"] = self.REFERENCE_PAIR[0]
        key = reference_store.reference_key(
            context=store,
            name=(f"nonlimber_settings_scan/{inputs['example']}/"
                  f"{inputs['likelihood']}/reference"),
            setting={
                "likelihood": block,
                "camb": resolved["theory"]["camb"]["extra_args"],
            },
            points=inputs["points"],
            physics_sha256=reference_store.physics_digest(
                info=resolved,
                cocoa_root=store["cocoa_root"],
            ),
        )
        entry = reference_store.lookup(context=store, key=key)
        print(f"reference store ({inputs['bank']} sample): {key['reason']}", flush=True)
        return store, key, entry


    def scan_point(
        self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        precision,  # (n, n) masked inverse covariance
        point,  # {sampled name: value}
        settings,  # the list of build_settings
        reference_index,  # position of the reference in settings
        production,  # the likelihood's own setting, {"cap", "gs_tol", "gg_tol"}
        rotation,  # position of the first timed setting
        threads,  # OpenMP threads of the timed calls
        warm_up,  # True runs one untimed pass over the settings first
        stored_reference=None,  # the stored reference vector of the point, or None
    ):
        return scan_helpers.scan_point(
            model=model,
            ci=ci,
            read_vector=read_vector,
            precision=precision,
            point=point,
            settings=settings,
            reference_index=reference_index,
            production=production,
            rotation=rotation,
            threads=threads,
            warm_up=warm_up,
            stored_reference=stored_reference,
            apply_setting=apply_setting,
            evaluate_point=self.evaluate_point,
        )


    def group_statistics(
        self,
        deltas,  # (n_points,) delta chi2 of one setting
        selected,  # (n_points,) boolean, the points of the group
    ):
        return scan_helpers.group_statistics(
            deltas=deltas,
            selected=selected,
            DELTA_CHI2_LIMIT=self.DELTA_CHI2_LIMIT,
        )


    def reference_stability(
        self,
        settings,  # the list of build_settings
        deltas,  # (n_points, n_settings) delta chi2 against the reference
        held,  # (n_points,) boolean held flags
    ):
        return scan_helpers.reference_stability(
            settings=settings,
            deltas=deltas,
            held=held,
            STABILITY_CAP=self.STABILITY_CAP,
            REFERENCE_CAP=self.REFERENCE_CAP,
        )


    def choose_setting(
        self,
        settings,  # the list of build_settings
        deltas,  # (n_points, n_settings) delta chi2
        held,  # (n_points,) boolean held flags
        example,  # the example's setting, {"cap", "gg_tol", "gs_tol"}
        bank="broad",  # the test sample: "focused" or "broad"
    ):
        """Choose the setting of one test sample by the rule of the module docstring.

        Keeps the eligible settings (eligible_positions: every setting on the
        focused sample, those at least as strict as the example's on the
        broad sample), walks them in the cheapest-first order of
        selection_order and selects the first whose delta chi2 is below
        DELTA_CHI2_LIMIT at every point. When none passes, it still selects:
        on the broad sample the eligible setting with the smallest largest
        delta chi2 over the points (ties: the smaller median, then the earlier
        setting of the order), on the focused sample the one with the smallest
        median (ties: the earlier setting), together with a warning that lists
        every point at or above the limit for the selected setting. The times
        are not an argument: the selection must not depend on the load of the
        machine.

        Arguments:
          settings = the settings in the declared scan order.
          deltas   = (n_points, n_settings) delta chi2 against the reference.
          held     = (n_points,) boolean, True for a point drawn with Omega_m, A_s
                     and the lens biases held at the fiducial; it only labels the
                     points of the warning.
          example  = the Lambda-CDM example's setting, from example_setting.
          bank     = "focused" or "broad".

        Returns:
          dict with
            "eligible" = list of the eligible positions, in scan order;
            "order"    = the eligible positions, cheapest first;
            "passing"  = list of the positions that pass, in scan order (looser
                         settings included, for the table);
            "chosen"   = the position of the selected setting;
            "chosen_note" = the table note of the selected row;
            "warning"  = list of warning lines, empty when a setting passes.

        Raises:
          ValueError when no setting is at least as strict as the example.
        """
        return scan_helpers.choose_setting(
            settings=settings,
            deltas=deltas,
            held=held,
            example=example,
            bank=bank,
            eligible_positions=eligible_positions,
            selection_order=selection_order,
            DELTA_CHI2_LIMIT=self.DELTA_CHI2_LIMIT,
        )


    def write_record(
        self,
        header,  # list of header lines (settings of the run)
        settings,  # the list of build_settings
        in_use,  # list of (gg, gs) tolerances in use per setting, or None
        deltas,  # (n_points, n_settings) delta chi2
        seconds,  # (n_points, n_settings) time per evaluation [s]
        held,  # (n_points,) boolean held flags
        selection,  # the return value of choose_setting
        reference_index,  # position of the reference in settings
        footer,  # list of lines after the table (choice and verdict)
        record,  # path of the record to write
    ):
        """Print the table and write it to record.

        Arguments:
          settings        = the list of build_settings.
          in_use          = list of (gg, gs) tolerances in use per setting (they
                            differ from the settings above accuracyboost 1), or None
                            in Fourier space.
          deltas          = (n_points, n_settings) delta chi2.
          seconds         = (n_points, n_settings) time per evaluation [s].
          held            = (n_points,) boolean held flags.
          selection       = the dictionary choose_setting returns; its "chosen" and
                            "passing" fill the last two columns.
          reference_index = position of the reference in settings.

          header          = list of header lines (settings of the run).
          footer          = list of lines after the table.

          record          = path of the record (by default the file of
                            RECORD_FILES[bank] with the same name in SCAN_OUTPUT).

        Returns:
          nothing. Side effect: record is rewritten.
        """
        chosen = selection["chosen"]
        passing = selection["passing"]
        n_points = deltas.shape[0]
        drawn = np.logical_not(held)
        everything = np.ones(n_points, dtype=bool)
        lines = []
        for line in header:
            lines.append("# " + line)
        lines.append("")
        lines.append(
            "| cap | tol gs | tol gg | tol in use gg/gs "
            "| held: max / median / >= 0.2 "
            "| drawn: max / median / >= 0.2 "
            "| all: max | time [ms] | passes | note |",
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for index in range(len(settings)):
            setting = settings[index]
            column = deltas[:, index]
            held_stats = self.group_statistics(
                deltas=column,
                selected=held,
            )
            drawn_stats = self.group_statistics(
                deltas=column,
                selected=drawn,
            )
            all_stats = self.group_statistics(
                deltas=column,
                selected=everything,
            )
            if 0 == held_stats[3]:
                held_text = "no held points"
            else:
                held_text = (f"{format_number(held_stats[0])} / "
                             f"{format_number(held_stats[1])} / "
                             f"{held_stats[2]} of {held_stats[3]}")
            drawn_text = (f"{format_number(drawn_stats[0])} / "
                          f"{format_number(drawn_stats[1])} / "
                          f"{drawn_stats[2]} of {drawn_stats[3]}")
            milliseconds = 1000.0 * seconds[:, index]
            if np.isnan(milliseconds).all():
                # a reference row reused from the reference store is not timed
                time_text = "stored, not timed"
            else:
                error = float(np.std(milliseconds, ddof=1)) / np.sqrt(n_points)
                time_text = f"{np.mean(milliseconds):.1f} +- {error:.1f}"
            if in_use is None:
                in_use_text = "-"
            else:
                in_use_text = f"{in_use[index][0]:g}/{in_use[index][1]:g}"
            notes = []
            if index == reference_index:
                notes.append("reference")
            if index not in selection["eligible"]:
                notes.append("looser than the example, not eligible")
            if index == chosen:
                notes.append(selection["chosen_note"])
            passes = "no"
            if index in passing:
                passes = "yes"
            lines.append(
                f"| {setting['cap']} | {setting['gs_tol']:g} | "
                f"{setting['gg_tol']:g} | {in_use_text} | {held_text} | "
                f"{drawn_text} | {format_number(all_stats[0])} | {time_text} | "
                f"{passes} | {', '.join(notes)} |",
            )
        lines.append("")
        for line in footer:
            lines.append("# " + line)
        # "\n".join puts one newline between the lines; the last one ends the file
        text = "\n".join(lines) + "\n"
        print(text, flush=True)
        with open(record, "w") as f:
            f.write(text)
        print(f"record written: {self.project_relative(record)}", flush=True)


    def scan_local_points(
        self,
        model,  # the Cobaya model of the example
        ci,  # the project's compiled interface
        read_vector,  # zero-argument function returning the masked theory vector
        precision,  # (n, n) masked inverse covariance
        points,  # all stored points
        settings,  # the list of build_settings
        reference_index,  # position of the reference in settings
        production,  # the likelihood's own setting
        threads,  # OpenMP threads of the timed calls
        rank,  # this process's MPI rank (0 without MPI)
        size,  # number of MPI processes (1 without MPI)
        camb_physics,  # dict of checked CAMB settings, completed here
        stored=None,  # reference_store entry of the sample, or None
    ):
        return scan_helpers.scan_local_points(
            model=model,
            ci=ci,
            read_vector=read_vector,
            precision=precision,
            points=points,
            settings=settings,
            reference_index=reference_index,
            production=production,
            threads=threads,
            rank=rank,
            size=size,
            camb_physics=camb_physics,
            stored=stored,
            scan_point=self.scan_point,
            REQUIRED_CAMB_PHYSICS=self.REQUIRED_CAMB_PHYSICS,
        )


    def summarize_scan(
        self,
        gathered,  # one (results, failure, CAMB settings) tuple per process
        inputs,  # the return value of load_scan_inputs
        settings,  # the list of build_settings
        reference_index,  # position of the reference in settings
        in_use,  # list of (gg, gs) tolerances in use per setting, or None
        recorded,  # the likelihood settings the example runs with
        space,  # "real" or "fourier"
        shipped,  # effective Lambda-CDM example controls
        class_yaml,  # class and example yaml paths, relative to the project
        threads,  # OpenMP threads per process
        size,  # number of processes
        camb_physics,  # dict of checked CAMB settings of this process
        record,  # path of the record to write
        reference_store_use,  # (store, key, entry, precision) of the reference
    ):
        """Assemble the results, choose the setting, write the record.

        Arguments:
          gathered            = one (results, failure, CAMB settings) tuple per
                                process; results is {point index: (deltas, seconds,
                                reference vector)} and failure None or the text of a
                                process's error.
          inputs              = the return value of load_scan_inputs.
          settings            = the list of build_settings.
          reference_index     = position of the reference in settings.
          in_use              = list of (gg, gs) tolerances in use per setting, or
                                None in Fourier space.
          reference_store_use = (store, key, entry, precision): the store context, the
                                key of the sample's reference, its stored entry (None:
                                the reference vectors of this run are written into the
                                store here) and the precision matrix of the run.

          recorded            = the likelihood settings the example runs with.
          space               = "real" or "fourier".
          shipped             = effective Lambda-CDM example controls.
          class_yaml          = class and example yaml paths, relative to the project.
          camb_physics        = dict of checked CAMB settings of this process.

          threads             = OpenMP threads per process.
          size                = number of processes.

          record              = path of the record to write.

        Returns:
          the exit status: on the focused sample 0 when a setting passes at
          every focused point, 1 otherwise; on the broad sample 0.

        Raises:
          RuntimeError when a process failed or a point has no result.
        """
        bank = inputs["bank"]
        points = inputs["points"]
        held = inputs["held"]
        n_points = len(points)
        status = 0
        failures = []
        deltas = np.zeros((n_points, len(settings)))
        seconds = np.zeros((n_points, len(settings)))
        references = [None] * n_points
        filled = np.zeros(n_points, dtype=bool)
        for part in gathered:
            (
                part_results,
                part_failure,
                part_physics,
            ) = part
            if part_failure is not None:
                failures.append(part_failure)
            for index in part_results:
                deltas[index] = part_results[index][0]
                seconds[index] = part_results[index][1]
                references[index] = part_results[index][2]
                filled[index] = True
            if "N_eff applied" in part_physics:
                camb_physics = part_physics
        if 0 < len(failures):
            raise RuntimeError("the scan failed:\n  " + "\n  ".join(failures))
        if not filled.all():
            raise RuntimeError(
                f"{int(np.sum(~filled))} of {n_points} points have no result",
            )
        # a reference computed in this run enters the store (rank 0 only)
        (
            store,
            store_key,
            store_entry,
            precision,
        ) = reference_store_use
        if store_entry is None:
            from shared_test_units import reference_store

            reference_store.save(
                context=store,
                key=store_key,
                vectors=np.vstack(references),
                precision=precision,
                mask=reference_store.mask_from_precision(precision=precision),
            )
        # the selection reads only the delta chi2 values; the times go to the
        # table for information
        shipped_setting = example_setting(shipped=shipped)
        selection = self.choose_setting(
            settings=settings,
            deltas=deltas,
            held=held,
            example=shipped_setting,
            bank=bank,
        )
        chosen = settings[selection["chosen"]]
        n_held = int(np.sum(held))
        project = os.path.basename(os.path.dirname(self.TESTS_DIR))
        camb_text = []
        for key in camb_physics:
            camb_text.append(f"{key} {camb_physics[key]}")
        likelihood_text = []
        for key in recorded:
            likelihood_text.append(f"{key} {recorded[key]}")
        shipped_text = []
        for key in self.SHIPPED_KEYS:
            shipped_text.append(f"{key} {shipped[key]}")
        # the eligible settings in the order the selection walks them, written
        # in the order of a SCAN_SETTINGS row: (cap, gg tolerance, gs tolerance)
        order_text = []
        for index in selection["order"]:
            setting = settings[index]
            order_text.append(
                f"({setting['cap']}, {setting['gg_tol']:g}, {setting['gs_tol']:g})",
            )
        if "focused" == bank:
            purpose = [
                f"Non-Limber settings scan: {project} {inputs['example']} "
                f"({space} space): errors at the focused points and the MCMC "
                "setting",
                "this scan chooses the MCMC setting the class yamls ship "
                "(--apply-selection writes it); every row is eligible",
            ]
            eligible_text = "eligible: every row (the MCMC setting itself is chosen)"
            chosen_label = "selected MCMC setting"
        else:
            purpose = [
                f"Non-Limber settings scan: {project} {inputs['example']} "
                f"({space} space): errors at the broad points and the "
                "postprocessing setting",
                "the MCMC setting is chosen on the focused points (--bank focused), "
                "not here; this scan reports broad-point errors and chooses the "
                "postprocessing setting among the rows at least as strict as the "
                "example's",
            ]
            eligible_text = (
                f"eligible: cap >= {shipped_setting['cap']}, tol gg <= "
                f"{shipped_setting['gg_tol']:g}, tol gs <= {shipped_setting['gs_tol']:g} "
                "(at least as strict as the Lambda-CDM example)")
            chosen_label = "selected postprocessing setting"
        header = purpose + [
            "script: tests/data_vector/nonlimber_settings_scan.py",
            f"configuration: {inputs['configuration']}, the N-random-models "
            "example as that check evaluates it",
            f"points: {inputs['archive']} (sha256 {inputs['archive_sha256']}), "
            f"{n_points} points: {n_points - n_held} drawn, {n_held} held",
            "CAMB: " + ", ".join(camb_text),
            "likelihood before the trial setters: " + ", ".join(likelihood_text),
            f"threads: {threads} OpenMP per process, {size} process(es)",
            f"reference: lmax_nonlimber {self.REFERENCE_CAP}, tolerances (gs, gg) = "
            f"({self.REFERENCE_PAIR[0]:g}, {self.REFERENCE_PAIR[1]:g}), the exit off",
            "delta chi2 = (d - d_ref)^T C^-1 (d - d_ref), C^-1 the masked "
            f"inverse covariance; '>= 0.2' counts the points at or above {self.DELTA_CHI2_LIMIT}",
            "time: one cosmolike data-vector computation after a table "
            f"refresh, mean +- standard error over the {n_points} points; "
            "reported only, the selection does not read it",
            eligible_text,
            "selection order of the eligible rows, cheapest first, as "
            "(cap, tol gg, tol gs): " + ", ".join(order_text),
        ]
        # every CosmoLike and CAMB setting of the scanned configuration, class
        # defaults included, before the trial setters change the cap and the
        # tolerances of each row
        header.extend(self.u.settings_lines(
            info=inputs["info"],
            likelihood_name=inputs["likelihood"],
        ))
        fallback = ("the smallest median delta chi2 over the points (a tie goes "
                    "to the earlier row of the order)")
        if "broad" == bank:
            fallback = ("the smallest largest delta chi2 over the points (a tie goes "
                        "to the smaller median, then to the earlier row of the order)")
        footer = [
            "rule: walk the selection order of the eligible rows and select the "
            f"first with delta chi2 < {self.DELTA_CHI2_LIMIT} at every one of the "
            f"{n_points} points; when none passes, select the eligible row with "
            f"{fallback} and warn",
            f"{chosen_label}: lmax_nonlimber "
            f"{chosen['cap']}, nonlimber_tolerance_gs {chosen['gs_tol']:g}, "
            f"nonlimber_tolerance_gg {chosen['gg_tol']:g}",
        ]
        # the warning of choose_setting (empty when a setting passes) goes into
        # the record right after the selected setting it explains
        for line in selection["warning"]:
            footer.append(line)
        # the reference-store entry of the reference rows, reused or written
        from shared_test_units.reference_store import usage_lines

        for line in usage_lines(context=store):
            footer.append(line)
        footer.append(
            f"Lambda-CDM example, the shipped MCMC setting ({class_yaml}): "
            + ", ".join(shipped_text),
        )
        # the shipped setting's errors are stated for information; they set
        # the exit status of neither sample
        if shipped_setting not in settings:
            footer.append("Lambda-CDM example setting: not one of the scanned rows")
        else:
            shipped_index = settings.index(shipped_setting)
            largest = float(deltas[:, shipped_index].max())
            footer.append(f"Lambda-CDM example setting: maximum delta chi2 {largest:.4g} "
                          f"over the {n_points} {bank} points against cap "
                          f"{self.REFERENCE_CAP} with both exits off")
        # the reference itself: the STABILITY_CAP row against it (a report)
        stability_lines = self.reference_stability(
            settings=settings,
            deltas=deltas,
            held=held,
        )
        for line in stability_lines:
            footer.append(line)
        if "focused" == bank:
            # 1 when no row passes and choose_setting selected the eligible
            # row with the smallest median instead (the warning above)
            status = int(selection["chosen"] not in selection["passing"])
        self.write_record(
            header=header,
            settings=settings,
            in_use=in_use,
            deltas=deltas,
            seconds=seconds,
            held=held,
            selection=selection,
            reference_index=reference_index,
            footer=footer,
            record=record,
        )
        return status


    def main(
        self,
        argv=None,  # the command-line arguments, or None for sys.argv[1:]
    ):
        """Run the scan, choose the setting and write the record, or publish one.

        Without --bank a scan runs the focused sample, then the broad one
        (one call of main per sample, with --bank added). It stops after the
        focused sample when that scan fails or when its selection differs
        from the shipped MCMC setting (--apply-selection first).

        Returns:
          the process exit status: on the focused sample 0 when a setting
          passes at every focused point, 1 otherwise; 0 on the broad sample
          and for --apply-selection and --install-record; without --bank the
          focused status when it is not 0, 1 when the focused selection is
          not shipped, else the broad status.
        """
        parser = argparse.ArgumentParser(
            description="Scan the non-Limber early exit and cap on the "
                        "N-random-models points",
        )
        parser.add_argument(
            "--mpi",
            action="store_true",
            help="split the points over the MPI processes of mpirun",
        )
        parser.add_argument(
            "--bank",
            choices=("broad", "focused"),
            default=None,
            help="the test sample: the 50 broad (postprocessing setting) or the "
                 "25 focused N-models points (MCMC setting); without --bank a "
                 "scan runs the focused sample, then the broad one",
        )
        parser.add_argument(
            "--record",
            default=None,
            help="record to write (scan default chains/nonlimber_settings_scan/"
                 "nonlimber_settings_scan_focused.txt for --bank focused, "
                 "nonlimber_settings_scan.txt for --bank broad; publishing modes "
                 "default to the published record in tests/data_vector/figures)",
        )
        parser.add_argument(
            "--install-record",
            metavar="PATH",
            default=None,
            help="no scan: copy the broad record PATH onto --record and print "
                 "whether the postprocessing choice changed",
        )
        parser.add_argument(
            "--apply-selection",
            metavar="PATH",
            default=None,
            help="no scan: report the yaml lines the MCMC setting of the focused "
                 "record PATH changes in the class yamls and every pinning yaml; "
                 "with --write-yamls write them and copy PATH onto --record "
                 "(default the published focused record)",
        )
        parser.add_argument(
            "--change-log",
            default=None,
            help="--apply-selection: tab-separated log of every yaml change "
                 "(or recommendation)",
        )
        parser.add_argument(
            "--write-yamls",
            action="store_true",
            help="--apply-selection: write the yamls and publish the record "
                 "(default: report the changes only)",
        )
        parser.add_argument(
            "--project",
            default=None,
            help="--apply-selection: project folder to write (default this "
                 "project; a copy in dry runs)",
        )
        parser.add_argument(
            "--yamls",
            default=None,
            metavar="WORKING_COPIES",
            help="--apply-selection: write the working copies of a test run "
                 "(RUN/yamls) instead; nothing is published",
        )
        parser.add_argument(
            "--recompute-references",
            action="store_true",
            help="scan: compute the reference rows again and rewrite their "
                 "reference-store entry",
        )
        if argv is None:
            argv = sys.argv[1:]
        args = parser.parse_args(argv)
        if args.install_record is not None and args.apply_selection is not None:
            parser.error("--install-record and --apply-selection are separate steps")
        if args.install_record is not None:
            if args.bank not in (None, "broad"):
                parser.error("--install-record publishes a broad record; a focused "
                             "record is published by --apply-selection")
            target = args.record
            if target is None:
                target = self.RECORD_FILES["broad"]
            return self.install_record(source=args.install_record, target=target)
        if args.apply_selection is not None:
            project = args.project
            if project is None:
                project = os.path.dirname(self.TESTS_DIR)
            target = args.record
            if target is None:
                target = os.path.join(project, os.path.relpath(self.RECORD_FILES["focused"],
                                                               os.path.dirname(self.TESTS_DIR)))
            if args.yamls is not None and (args.write_yamls or args.project is not None):
                parser.error("--yamls writes only the working copies; drop "
                             "--write-yamls and --project")
            return self.apply_selection(source=args.apply_selection, target=target,
                                   project=project, change_log=args.change_log,
                                   write=args.write_yamls, yamls=args.yamls)
        if (args.change_log is not None or args.project is not None or args.write_yamls
                or args.yamls is not None):
            parser.error("--change-log, --project, --write-yamls and --yamls belong "
                         "to --apply-selection")
        if args.recompute_references and (args.install_record is not None
                                          or args.apply_selection is not None):
            parser.error("--recompute-references belongs to a scan")
        if args.bank is None:
            # the README order: the focused sample (MCMC setting), then the
            # broad one (postprocessing setting)
            if args.record is not None:
                parser.error("--record names the record of one sample; give --bank "
                             "focused or --bank broad with it")
            status = self.main(argv=[*argv, "--bank", "focused"])
            if 0 != status:
                print("No setting passes at the focused points; the broad scan "
                      "does not run.", flush=True)
                return status
            # The broad scan chooses among the settings at least as strict as
            # the shipped MCMC setting, so a new MCMC setting is shipped first.
            focused = os.path.join(self.SCAN_OUTPUT, os.path.basename(self.RECORD_FILES["focused"]))
            text = self.recorded_selection(path=focused, bank="focused")
            if text is None:
                raise ValueError(f"{focused} names no selected MCMC setting")
            likelihood = self.load_scan_inputs(bank="broad")["likelihood"]
            shipped, _ = self.read_shipped_values(likelihood_name=likelihood)
            if self.parse_selection(text) != shipped:
                print(f"The focused selection ({text}) differs from the shipped MCMC "
                      f"setting {shipped}. Run --apply-selection {focused} "
                      "--write-yamls first (as run_end_to_end.sh does), then "
                      "--bank broad.", flush=True)
                return 1
            return self.main(argv=[*argv, "--bank", "broad"])
        # a scan writes into chains/ unless --record names a file; only
        # --install-record and --apply-selection write the published records
        record = args.record
        if record is None:
            name = os.path.basename(self.RECORD_FILES[args.bank])
            record = os.path.join(self.SCAN_OUTPUT, name)
            os.makedirs(self.SCAN_OUTPUT, exist_ok=True)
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
            # these variables; without --mpi every process would repeat the scan
            launched = 1
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
                        "MV2_COMM_WORLD_SIZE"):
                launched = max(launched, int(os.environ.get(key, "1")))
            if 1 < launched:
                parser.error("use --mpi under mpirun, or every process repeats the scan")
        threads = int(os.environ["OMP_NUM_THREADS"])

        # every check below runs before the model is built; it also moves the
        # process to ROOTDIR, the folder the yaml paths are relative to
        self.prepare_environment()
        inputs = self.load_scan_inputs(bank=args.bank)
        camb_physics = self.check_camb_physics(
            info=inputs["info"],
            configuration=inputs["configuration"],
        )
        (
            shipped,
            class_yaml,
        ) = self.read_shipped_values(likelihood_name=inputs["likelihood"])
        points = inputs["points"]
        # the stored reference rows: rank 0 opens the store and looks up the
        # entry, then every process receives it
        store = None
        store_key = None
        stored = None
        if 0 == rank:
            (
                store,
                store_key,
                stored,
            ) = self.reference_entry(
                inputs=inputs,
                recompute=args.recompute_references,
            )
        if communicator is not None:
            stored = communicator.bcast(stored, root=0)

        if 0 == rank:
            print(
                f"building the model of {inputs['example']} "
                f"({inputs['configuration']}) in {size} process(es) ...",
                flush=True,
            )
        local = {}
        failure = None
        with self.build_model(info=inputs["info"]) as model:
            like = model.likelihood[inputs["likelihood"]]
            sampled = set(model.parameterization.sampled_params())
            if sampled != set(points[0]):
                raise AssertionError(
                    "the stored points and the model sample different parameters:\n"
                    f"  only in the model: {sorted(sampled - set(points[0]))}\n"
                    f"  only in the points: {sorted(set(points[0]) - sampled)}\n"
                    "regenerate the archive with generate_frozen_reference.py "
                    "--nmodels",
                )
            recorded = {}
            for key in self.RECORDED_LIKELIHOOD_KEYS:
                if not hasattr(like, key):
                    raise AttributeError(
                        f"the likelihood {inputs['likelihood']} has no {key}; "
                        f"declare it in {class_yaml}",
                    )
                recorded[key] = getattr(like, key)
            production = {
                "cap": int(recorded["lmax_nonlimber"]),
                "gs_tol": float(recorded["nonlimber_tolerance_gs"]),
                "gg_tol": float(recorded["nonlimber_tolerance_gg"]),
            }
            (
                ci,
                read_vector,
                precision,
                space,
            ) = self.vector_reader(model=model)
            (
                settings,
                reference_index,
            ) = self.build_settings(space=space)
            # stop before the hours of scanning when no row could be chosen;
            # every MPI process raises here alike, so none waits in the gather
            eligible_positions(
                settings=settings,
                example=example_setting(shipped=shipped),
                bank=args.bank,
            )
            if stored is not None:
                # a stored reference belongs to this run's precision, mask
                # and points; check_entry stops every process alike otherwise
                from shared_test_units import reference_store

                reference_store.check_entry(
                    entry=stored,
                    precision=precision,
                    mask=reference_store.mask_from_precision(precision=precision),
                    count=len(points),
                )

            # the tolerances in use (divided by 1 + 2 (accuracyboost - 1) above
            # accuracyboost 1), read back from cosmolike for every real-space
            # setting
            in_use = None
            if "real" == space:
                in_use = []
                for setting in settings:
                    apply_setting(
                        ci=ci,
                        setting=setting,
                    )
                    effective = ci.get_nonlimber_tolerance()
                    in_use.append((float(effective[0]), float(effective[1])))

            try:
                local = self.scan_local_points(
                    model=model,
                    ci=ci,
                    read_vector=read_vector,
                    precision=precision,
                    points=points,
                    settings=settings,
                    reference_index=reference_index,
                    production=production,
                    threads=threads,
                    rank=rank,
                    size=size,
                    camb_physics=camb_physics,
                    stored=stored,
                )
            except Exception as error:
                if communicator is None:
                    raise
                # under MPI every process must reach the gather below, or the
                # others wait forever; rank 0 raises the error after it
                traceback.print_exc()
                failure = f"rank {rank}: {type(error).__name__}: {error}"

        if communicator is not None:
            gathered = communicator.gather(
                (local, failure, camb_physics),
                root=0,
            )
        else:
            gathered = [(local, failure, camb_physics)]
        status = 0
        summary_error = None
        if 0 == rank:
            try:
                status = self.summarize_scan(
                    gathered=gathered,
                    inputs=inputs,
                    settings=settings,
                    reference_index=reference_index,
                    in_use=in_use,
                    recorded=recorded,
                    space=space,
                    shipped=shipped,
                    class_yaml=class_yaml,
                    threads=threads,
                    size=size,
                    camb_physics=camb_physics,
                    record=os.path.abspath(record),
                    reference_store_use=(store, store_key, stored, precision),
                )
            except Exception:
                if communicator is None:
                    raise
                # the other processes wait in the broadcast below; they leave
                # with this error instead of waiting forever
                traceback.print_exc()
                summary_error = "rank 0 could not summarize the scan (traceback above)"
        if communicator is not None:
            # every process leaves with rank 0's verdict
            (
                status,
                summary_error,
            ) = communicator.bcast(
                (status, summary_error),
                root=0,
            )
            if summary_error is not None:
                raise RuntimeError(summary_error)
        return status
