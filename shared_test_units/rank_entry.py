"""Capture the rank's CPU mask before a test script or a pytest plug-in loads OpenMP.

The MPI launcher has already assigned this rank its cores. Run the original
script or module in this interpreter so it keeps that exact startup mask.
"""

from pathlib import Path
import runpy
import sys


def main():
    """Forward the original arguments, import search path and exit status."""
    sys.path[0] = str(Path(__file__).resolve().parents[1])
    import shared_test_units.worker_process

    sys.argv.pop(0)
    if "-m" == sys.argv[0]:
        sys.argv.pop(0)
        sys.path.insert(0, str(Path.cwd()))
        runpy.run_module(
            mod_name=sys.argv[0],
            run_name="__main__",
            alter_sys=True,
        )
    else:
        script = Path(sys.argv[0]).resolve()
        sys.path.insert(0, str(script.parent))
        runpy.run_path(str(script), run_name="__main__")


if "__main__" == __name__:
    main()
