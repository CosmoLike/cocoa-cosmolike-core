"""Write the generated tables of the shared test units README.

The shared test units README (README.md in this folder) gives the
settings of the quadratic-bias study and of the endpoint test in tables
that readme_tables_dv.py writes from the constants of the
shared code, so they need no test run and no model. This driver writes
every such table into OUTPUT/README_results.md under its marker key.
With --install it also replaces, in README.md, the table that follows
each marker line

    <!-- results: KEY -->

with install_tables of readme_results.py, as the project drivers do.

How to read this file
---------------------
Start with main for the table list and output path, then follow
readme_tables_dv for the study constants and readme_results for
marker replacement. The table values need no model run.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python \\
        external_modules/code/cosmolike_core/shared_test_units/update_shared_readme.py \\
        --output OUTPUT [--install]
"""

import argparse
import os
import sys

# Direct execution starts in this folder, one level below the package root.
if "__main__" == __name__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shared_test_units import readme_tables_dv as nonlimber
from shared_test_units.readme_results import install_tables

README = os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md")

# Every generated table of README.md, in README order: (marker key,
# function that returns the table text).
TABLES = (
    ("bias_study_fisher", nonlimber.table_study_fisher),
    ("bias_study_comparison", nonlimber.table_study_comparison),
    ("bias_study_radial", nonlimber.table_study_radial),
    ("endpoint_fixed", nonlimber.table_endpoint_fixed),
    ("endpoint_sequence", nonlimber.table_endpoint_sequence),
)


def main(
    argv=None,  # the command-line arguments (None: sys.argv)
):
    """Write the tables, and with --install replace the marked tables of README.md.

    Arguments:
      argv = the command-line arguments, None for sys.argv.

    Returns:
      0 when every table was written (and, with --install, README.md has
      a marker for each), 1 otherwise.
    """
    parser = argparse.ArgumentParser(
        description="Write the generated tables of the shared test units README")
    parser.add_argument("--output", required=True,
                        help="folder of README_results.md")
    parser.add_argument("--install", action="store_true",
                        help=f"replace the marked tables of {README}")
    args = parser.parse_args(argv)

    # Step 1: every table under its key, in README_results.md.
    texts = {}
    for key, formatter in TABLES:
        texts[key] = formatter()
    lines = [
        "# Generated tables of the shared test units README",
        "",
        "Each table below replaces the table that follows the line",
        "`<!-- results: KEY -->` in shared_test_units/README.md (or run",
        "update_shared_readme.py again with --install).",
        "",
    ]
    for key, text in texts.items():
        lines.append(f"## {key}")
        lines.append("")
        lines.append(text)
        lines.append("")
    output = os.path.abspath(args.output)
    os.makedirs(output, exist_ok=True)
    path = os.path.join(output, "README_results.md")
    with open(path, "w") as stream:
        stream.write("\n".join(lines))
    print(f"wrote {path} ({len(texts)} tables)", flush=True)

    # Step 2: --install replaces each marked table of README.md.
    if not args.install:
        return 0
    changed, missing = install_tables(readme=README, texts=texts)
    print(f"README tables changed: {', '.join(changed) or 'none'}", flush=True)
    if missing:
        print(f"README has no marker for: {', '.join(missing)}", flush=True)
        return 1
    return 0


if "__main__" == __name__:
    sys.exit(main())
