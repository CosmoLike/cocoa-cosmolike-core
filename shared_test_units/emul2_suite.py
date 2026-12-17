"""Shared EMUL2 YAML, benchmark, provider and regression checks."""

import os
from pathlib import Path
import sys
import unittest

import pytest

def build_emul2_tests(
    u, test_file, interface_loader, runtime_files, e5_benchmarks, e5_tables,
    yaml_folders, cmb_provider_file=None, fixed_focused_params=(),
):
    """Bind the shared EMUL2 checks to a survey's files and theory graph."""
    project_dir = Path(test_file).resolve().parents[2]
    tests_dir = Path(test_file).resolve().parents[1]

    class TestEmul2YamlsUseOnlyEmulators(unittest.TestCase):
        """Check statically that no EMUL2 yaml of the project can call CAMB.

        EMUL2 (use_emulator: 2) means CAMB is out of the run: the emulators
        give the matter power, the distances and sigma8. This check parses
        every EXAMPLE_EMUL2_*.yaml of the project (no model is built, no
        library is loaded) and requires, for each file:

          - no camb theory block;
          - emulbaosn provides comoving_radial_distance, so the distances
            come from the emulator;
          - emulmps takes both the linear power and its nonlinear boost from
            the emulator (lin_source and boost_source "emul"; a missing key
            means the default, "emul");
          - emulmps provides sigma8, so no derived sigma8 can request CAMB
            transfer functions.

        A failure names the file and the condition it breaks.
        """

        def test_every_root_emul2_example_has_a_baseline_copy(self):
            """Every EXAMPLE_EMUL2_*.yaml of the project has a baseline copy.

            The checks read the baseline copies (u.BASELINE_YAMLS), so a new
            example without a copy would go untested.
            """
            from pathlib import Path

            project = project_dir
            missing = []
            for folder in yaml_folders:
                for filename in sorted((project / folder).glob("EXAMPLE_EMUL2_*.yaml")):
                    relative = os.path.relpath(filename, project)
                    if relative not in u.BASELINE_YAMLS:
                        missing.append(relative)
            self.assertEqual(
                [],
                missing,
                msg="examples without a baseline copy (add them to BASELINE_YAMLS "
                    "and write their copies in tests/baseline_yamls/)",
            )

        def test_numbered_emul2_theory_uses_only_emulators(self):
            """Every EXAMPLE_EMUL2_*.yaml: emulator theory blocks only."""
            from pathlib import Path

            from cobaya.yaml import yaml_load_file

            project = project_dir
            inputs = []
            for folder in yaml_folders:
                # sorted(...) gives a fixed order, so a failure report is
                # reproducible
                yamls = project / u.test_yaml(folder)
                for filename in sorted(yamls.glob("EXAMPLE_EMUL2_*.yaml")):
                    inputs.append(filename)
            self.assertTrue(
                len(inputs) > 0,
                msg=f"no EXAMPLE_EMUL2_*.yaml found under {project / u.test_yaml('.')}",
            )
            for filename in inputs:
                # relpath, not relative_to: a --yamls folder may lie outside
                # the project
                label = os.path.relpath(filename, project)
                with self.subTest(yaml=label):
                    # cobaya's loader, because the yamls may use its !defaults tag
                    theory = yaml_load_file(str(filename))["theory"]
                    self.assertNotIn(
                        "camb",
                        theory,
                        msg=f"{label} has a camb theory block",
                    )
                    # .get(key, []) returns an empty list when the block
                    # declares no provides, so the assertion names the file
                    distances = theory["emulbaosn"].get("provides", [])
                    self.assertIn(
                        "comoving_radial_distance",
                        distances,
                        msg=f"{label}: emulbaosn must provide the distances",
                    )
                    matter = theory["emulmps"].get("extra_args", {})
                    # get(key, "emul"): a missing key means the default,
                    # the emulator
                    lin_source = matter.get("lin_source", "emul")
                    boost_source = matter.get("boost_source", "emul")
                    self.assertEqual(
                        "emul",
                        lin_source,
                        msg=f"{label}: emulmps lin_source is {lin_source}; "
                            "EMUL2 needs emul",
                    )
                    self.assertEqual(
                        "emul",
                        boost_source,
                        msg=f"{label}: emulmps boost_source is {boost_source}; "
                            "EMUL2 needs emul",
                    )
                    self.assertIn(
                        "sigma8",
                        theory["emulmps"].get("provides", []),
                        msg=f"{label}: emulmps must provide sigma8",
                    )


    @pytest.mark.parametrize("filename", runtime_files)
    def test_emul2_runtime_providers(filename):
        """Evaluate the published graph, then request sigma8 at z=0 on the same model.

        The Evaluate files give the point explicitly. For MCMC, use Cobaya's
        finite reference draw with the hybrid launcher's seed. The original
        likelihood, numerical precision and all sampled priors are retained.
        Both checks inspect the actual supplier of each required quantity and
        whether a nested CAMB backend was constructed during evaluation.

        Arguments:
          filename = the yaml, relative to the project folder; pytest runs the
                     function once per entry of the parametrize list.
        """
        from .emul2_provider_check import check_runtime_providers

        ci = interface_loader()
        original, sigma8, thread_counts = check_runtime_providers(
            u, ci, project_dir / u.test_yaml(filename), filename,
            cmb_provider_file=cmb_provider_file,
        )
        print(f"{filename}: {original}; sigma8_z(0) = {sigma8:.4f}; "
              f"native OpenMP after build and both evaluations = {thread_counts}")


    class TestBenchmarkTables(unittest.TestCase):
        """Check the saved E5 point tables: row counts and the emulator box.

        Without CAMB or emulators, every row of both probes must lie inside the
        emulator-test box E5 builds from the probe's benchmark.yaml (priors,
        w0 + wa cut and support caps) with omegab h^2 < 0.035, and each table
        must hold 25 rows. A failure names the table, row and parameter; the fix
        is a regenerated benchmark, never an edited table.
        """

        def test_tables_hold_25_joint_points_inside_the_box(self):
            """Both probes: two sets of 25 joint rows inside the emulator-test box."""
            from pathlib import Path

            import numpy as np
            from cobaya.parameterization import Parameterization
            from cobaya.prior import Prior
            # cocoa_test_utils (imported above) put cosmolike_core on the
            # import path; these two functions are the ones E5 itself uses
            from shared_test_units import (
                _emulator_baryon_density_allowed,
                _matter_emulator_configuration,
            )

            for probe, folder in e5_benchmarks:
                benchmark = tests_dir / folder
                # The function returns five values; this check needs the
                # fiducial point (the yaml's evaluate override), the box
                # {parameter: (lower, upper)} and the fixed omegab and H0
                # of a benchmark that does not sample them.
                (
                    info,
                    base_point,
                    test_bounds,
                    fixed_baryon_coordinates,
                    _,
                ) = _matter_emulator_configuration(benchmark / "benchmark.yaml")
                prior = Prior(
                    parameterization=Parameterization(info_params=info["params"]),
                    info_prior=info.get("prior"),
                )
                self.assertEqual(set(prior.params), set(base_point))
                for name, count in e5_tables:
                    path = benchmark / name
                    with self.subTest(probe=probe, table=name):
                        # keep the non-empty lines that are not "#" comments:
                        # one line per saved cosmology
                        rows = []
                        for line in path.read_text().splitlines():
                            if line.strip() and not line.startswith("#"):
                                rows.append(line)
                        self.assertEqual(
                            len(rows),
                            count,
                            msg=f"{path} holds {len(rows)} points; the saved "
                                f"benchmark table must hold {count}",
                        )

                        # Read the table as the comparison does: names=True
                        # takes the column names from the "# name ..." header,
                        # and each row overrides the yaml fiducial point.
                        # atleast_1d keeps a one-row table iterable.
                        table = np.atleast_1d(np.genfromtxt(path, names=True))
                        self.assertEqual(set(table.dtype.names), set(base_point))
                        if "focused_25_joint.txt" == name:
                            # 13 rows inside the joint 68% Fisher region and 12
                            # between 68% and 95% (reference.json center and
                            # bounded_covariance.txt of the benchmark folder)
                            from shared_test_units.common import (
                                check_reference_focused_table,
                            )
                            check_reference_focused_table(table=path, reference=benchmark)
                        for key in base_point:
                            # The NLA Fisher has no information in the extra TATT
                            # coordinates. Only these remain fixed in focused rows.
                            if "focused_25_joint.txt" == name and key in fixed_focused_params:
                                self.assertTrue(np.all(table[key] == base_point[key]))
                                continue
                            self.assertGreater(np.ptp(table[key]), 0, f"{path}: fixed {key}")
                        for index, row in enumerate(table):
                            point = dict(base_point)
                            for column in table.dtype.names:
                                point[column] = float(row[column])
                            ordered = np.array([point[key] for key in prior.params])
                            self.assertTrue(
                                np.isfinite(prior.logps(x=ordered)).all(),
                                f"{path} row {index}: outside the joint analysis prior",
                            )
                            for parameter, (lower, upper) in test_bounds.items():
                                if parameter not in point:
                                    continue
                                value = point[parameter]
                                self.assertTrue(
                                    lower <= value <= upper,
                                    msg=f"{path} row {index}: {parameter} = "
                                        f"{value} is outside the emulator-test "
                                        f"bounds [{lower}, {upper}]",
                                )
                            # a | b is a new dictionary in which b's entries
                            # win: the row's omegab and H0 when it has them,
                            # else the benchmark's fixed values
                            trial = fixed_baryon_coordinates | point
                            omegabh2 = trial["omegab"]*(trial["H0"]/100.0)**2
                            self.assertTrue(
                                _emulator_baryon_density_allowed(
                                    trial["omegab"],
                                    trial["H0"],
                                ),
                                msg=f"{path} row {index}: omegab h^2 = "
                                    f"{omegabh2} is not below 0.035",
                            )


    class TestEmul2Advisory(unittest.TestCase):
        """Compare each frozen EMUL2 score with its reference and test repeatability."""

        # the classmethod decorator hands the method the class itself
        # (cls), not an instance; unittest calls setUpClass once before
        # the first test of the class
        @classmethod
        def setUpClass(cls):
            """Move to ROOTDIR, verify the frozen state, load the references."""
            u.require_cocoa_environment()
            u.verify_frozen()
            cls.reference = u.load_reference()

        def _accuracy_check(
            self,
            name,  # advisory identifier printed in the report
            example,  # emulator configuration key in EXAMPLES
            label,  # description of the emulated configuration
        ):
            """Compare an EMUL2 fiducial score with its own frozen regression value.

            Arguments:
              name    = the advisory label (E1 or E3) for the report.
              example = a key of cocoa_test_utils.EXAMPLES with the "emulator" flag.
              label   = one line naming the emulated configuration.

            Returns:
              nothing; a drift of CHI2_TOLERANCE or more fails the test.
            """
            chi2 = u.single_model_chi2(example, tatt=False)
            frozen_ref = self.reference[f"{example}_nla"]
            drift = u.report_chi2_test(
                number=name,
                label=label,
                chi2=chi2,
                ref=frozen_ref,
                tol=u.CHI2_TOLERANCE,
            )
            self.assertLess(drift, u.CHI2_TOLERANCE, msg=f"{example}: frozen EMUL2 drift")

        def _race_check(
            self,
            name,  # advisory identifier printed in the report
            example,  # emulator configuration key in EXAMPLES
            label,  # description of the emulated configuration
        ):
            """Require repeatability after changing and restoring emulator inputs.

            Arguments:
              name    = the advisory label (E2 or E4) for the report.
              example = a key of cocoa_test_utils.EXAMPLES with the "emulator" flag.
              label   = one line naming the emulated configuration.

            Returns:
              nothing; a difference above RACE_TOLERANCE fails the test.
            """
            u.assert_omp_threads()
            # the function returns a (fresh, tenth) pair; the assignment
            # unpacks it into the two names
            fresh, tenth = u.ten_in_a_row_chi2(example, tatt=False)
            u.report_emul2_race(
                f"{name}: {label}",
                fresh,
                tenth,
            )
            # Emulator accuracy against CAMB is advisory; identical inputs
            # must still give a repeatable numerical likelihood.
            self.assertLess(
                abs(tenth - fresh),
                u.RACE_TOLERANCE,
                msg="The emulated likelihood changed after returning "
                    "to its fiducial point.",
            )

        def test_e1_emul2_example1_accuracy(self):
            """emul2 example1: recover its frozen EMUL2 likelihood score."""
            self._accuracy_check(
                "E1",
                "emul2_example1",
                "example1 (cosmic shear, emulated)",
            )

        def test_e2_emul2_example1_race(self):
            """emul2 example1: 10-in-a-row race check, required repeatability."""
            self._race_check(
                "E2",
                "emul2_example1",
                "example1 (cosmic shear, emulated) race check",
            )

        def test_e3_emul2_example2_accuracy(self):
            """emul2 example2: recover its frozen EMUL2 likelihood score."""
            self._accuracy_check(
                "E3",
                "emul2_example2",
                "example2 (3x2pt, emulated)",
            )

        def test_e4_emul2_example2_race(self):
            """emul2 example2: 10-in-a-row race check, required repeatability."""
            self._race_check(
                "E4",
                "emul2_example2",
                "example2 (3x2pt, emulated) race check",
            )


    class TestHybridEmulator(unittest.TestCase):
        """E5: cosmic shear and full 3×2pt, each with a separate saved Fisher.

        Unlike E1-E4, E5 reads no frozen reference chi2. Its inputs are the
        saved benchmark of each probe (tests/fisher_reference/ and its 3x2pt/
        folder: the YAML, the point tables and the Fisher contours), and its
        reference is a fresh CAMB prediction at every point.

        It runs only when the candidate code and networks are installed;
        otherwise it is skipped. Large prediction distances and individual
        nonfinite candidate predictions are reported, not failed (the
        comparison runs with --advisory). A missing CAMB prediction or a
        comparison with no valid vector fails the test: look first at the
        status.txt and summary.txt of the run folder the failure names. The
        saved Fisher contours only draw the figure and never change the
        verdict.
        """

        def test_e5_hybrid_emulator_accuracy(self):
            """Compare 25 broad and 25 focused joint parameter points per probe.

            The point tables are counted before the run: a missing row would
            change the fraction of passing points even when CAMB succeeds.
            """
            from datetime import datetime, timezone
            from .emul2_comparison import run_hybrid_comparison

            project = project_dir
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            output = project / "chains/hybrid_emulator_tests" / (
                stamp + "_" + str(os.getpid()))
            for probe, folder in e5_benchmarks:
                benchmark = tests_dir / folder
                with self.subTest(probe=probe):
                    destination = output.with_name(f"{output.name}-{probe}")
                    run_hybrid_comparison(
                        self, project, destination,
                        tuple((benchmark / name, count)
                              for name, count in e5_tables),
                        ("--probe", probe),
                        "E5 hybrid emulator vector accuracy:",
                    )

    return (TestEmul2YamlsUseOnlyEmulators,
            test_emul2_runtime_providers,
            TestBenchmarkTables,
            TestEmul2Advisory,
            TestHybridEmulator)
