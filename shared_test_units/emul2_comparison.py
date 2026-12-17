"""Run the saved hybrid-emulator vector comparison for one benchmark."""

from pathlib import Path
import os
import sys

from .worker_process import run_worker


def run_hybrid_comparison(testcase, project, output, tables, cli_options, label):
    """Check installed networks and point rows, then run one advisory comparison.

    Arguments:
      testcase = unittest case whose assertions and skip report the result.
      project = survey project folder containing compare_emulator_camb.py.
      output = distinct destination folder for this comparison's records.
      tables = (path, expected row count) pairs for saved point tables.
      cli_options = benchmark-specific CLI arguments before --advisory.
      label = the one-line report heading printed with the destination.
    """
    root = project.parents[1]
    code = Path(os.environ.get(
        "EMULATOR_CODE_DIR", root / "external_modules/code/emulators/emultrf"))
    data = Path(os.environ.get(
        "EMULATOR_DATA_DIR", root / "external_modules/data/emultrf"))
    linear = root / "external_modules/data/emultrf/emulmps/npce_emul"
    nonlinear = data / "emulmps/w0wa_mead2020"
    required = (
        code / "emulmps/emulmps.py",
        code / "emulmps/emulmps_emul/emulmps_w0wa.py",
        linear / "emulator_npce.keras",
        linear / "metadata.joblib",
        nonlinear / "emulator_mead2020.keras",
        nonlinear / "metadata.joblib",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        testcase.skipTest("Hybrid emulator inputs are not installed: "
                          + ", ".join(missing))

    for path, count in tables:
        rows = [line for line in path.read_text().splitlines()
                if line.strip() and not line.startswith("#")]
        testcase.assertEqual(len(rows), count, str(path))

    environment = os.environ.copy()
    environment["OPENBLAS_NUM_THREADS"] = "1"
    environment["MKL_NUM_THREADS"] = "1"
    environment["VECLIB_MAXIMUM_THREADS"] = "1"
    print(label, output, flush=True)
    result = run_worker(
        [sys.executable, str(project / "tests/compare_emulator_camb.py"),
         *cli_options, "--advisory", "--output", str(output)],
        cwd=root,
        env=environment,
        check=False,
    )
    testcase.assertEqual(
        result.returncode, 0,
        "Emulator vector comparison failed; inspect " + str(output))
