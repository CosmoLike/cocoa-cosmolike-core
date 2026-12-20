#!/usr/bin/env python3
"""Build and check the actual core allocators without a survey likelihood.

The reference source uses its matching basics.h. The probe uses current
declarations, structs and logging code. Candidate-only checks are omitted
from the reference build. Positive-shape output records logical row
offsets and must match byte for byte. Empty shapes are checked only in
the candidate because the reference has no portable non-NULL contract for
zero-byte requests. No runtime function or module is replaced.

How to read this file:
  Read this file from `main`: it fixes the compiler and thread environment, builds
  both allocator versions in three modes, then compares the positive-size layouts and
  worker-count results. `run_command` records each compiler or probe output;
  `save_record` makes paths portable in the JSON record.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from shared_test_units import worker_process


def digest(path):
    """Return the SHA-256 of a source, executable or saved test output."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_record(
    output,  # directory holding the build logs and results.json
    record,  # hashes, compiler commands and run results
):
    """Write paths relative to the recorded build roles, including compiler flags.

    The commands that actually run still use their full local paths.
    Replace the longer roots first when the output lies inside Cocoa.
    """
    roots = {
        str(output): "${OUTPUT}",
        os.environ["ROOTDIR"]: "${ROOTDIR}",
        os.environ["CONDA_PREFIX"]: "${CONDA_PREFIX}",
        os.environ["C_COMPILER"]: "${C_COMPILER}",
    }
    text = json.dumps(record, indent=2)
    for path in sorted(roots, key=len, reverse=True):
        if os.path.isabs(path):
            text = text.replace(path, roots[path])
    (output / "results.json").write_text(text + "\n")


def run_command(
    command,  # command and arguments run in the child process
    directory,  # working directory for the child process
    environment,  # environment variables used by the child process
    output,  # destination for the command output
):
    """Run one command and retain combined output; abort on failure."""
    with output.open(mode="w") as stream:
        worker_process.run_worker(
            args=command,
            cwd=directory,
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=True,
        )


def main():
    """Compile strict, UBSan and ASan checks and compare their layouts."""

    # Read the reference revision and output directory from the same command-line
    # contract used by the validation record.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    core = here.parents[3]

    # A missing environment would silently select different headers, libraries or
    # compiler; refuse it before creating output.
    required = [
        "ROOTDIR",
        "CONDA_PREFIX",
        "C_COMPILER",
    ]
    for name in required:
        if not os.environ.get(name):
            raise RuntimeError(
                f"{name} is unset; activate the Cocoa environment and source "
                "start_cocoa.sh before running this check.",
            )
    cocoa = Path(os.environ["ROOTDIR"])
    conda = Path(os.environ["CONDA_PREFIX"])
    compiler = os.environ["C_COMPILER"]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    # Compile the old implementation with its own declarations. Other support
    # sources come from this checkout.
    def git_output(*args):
        """Read the pinned version of a source from the local checkout."""
        return worker_process.run_worker(
            args=["git", *args], cwd=core, capture_output=True, check=True,
        ).stdout

    reference = output / "reference_basics.c"
    reference.write_bytes(git_output("show", f"{args.reference}:cosmolike/basics.c"))
    # A quoted include looks beside the source first. The pinned version
    # can use declarations that the current header no longer supplies.
    reference_header = output / "basics.h"
    reference_header.write_bytes(
        git_output("show", f"{args.reference}:cosmolike/basics.h"),
    )

    # Pin nested BLAS to one thread while the allocator probe compares one and six
    # OpenMP workers.
    environment = dict(os.environ)
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[name] = "1"
    environment["OMP_NUM_THREADS"] = "6"
    environment["OMP_THREAD_LIMIT"] = "6"
    environment["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
    environment["ASAN_OPTIONS"] = "halt_on_error=1:detect_leaks=0"

    # Build both versions with matching flags, support sources and
    # libraries.
    includes = [
        core,
        core / "cosmolike",
        cocoa / ".local/include",
        conda / "include",
        cocoa / "external_modules/code/simde",
    ]
    flags = [
        "-std=gnu99",
        "-fopenmp",
        "-fno-fast-math",
        "-fno-associative-math",
        "-frounding-math",
        "-ftrapping-math",
    ]
    for directory in includes:
        flags.append("-I" + str(directory))
    libraries = []
    for directory in (cocoa / ".local/lib", conda / "lib"):
        libraries.extend(["-L" + str(directory), "-Wl,-rpath," + str(directory)])
    libraries.extend([
        "-lgsl",
        "-lgslcblas",
        "-lfftw3",
        "-lm",
    ])
    common_sources = [
        core / "cosmolike/structs.c",
        core / "log.c/src/log.c",
        here / "check_allocators.c",
    ]

    # The optimized, undefined-behavior and address-sanitized builds expose different
    # failure classes.
    modes = {
        "strict": ["-O3", "-march=native"],
        "debug": [
            "-O0",
            "-g",
            "-fsanitize=undefined,float-divide-by-zero",
            "-fno-sanitize-recover=all",
        ],
        "address": [
            "-O1",
            "-g",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-fno-sanitize-recover=all",
        ],
    }

    # Record source hashes and exact commands so a result can be tied to the bytes that
    # produced it.
    record = {
        "reference": args.reference,
        "core_head": git_output("rev-parse", "HEAD").decode().strip(),
        "compiler": compiler,
        "blas_threads": 1,
        "source_hashes": {},
        "modes": {},
        "empty_reference_scope": (
            "Empty reference allocations are not required to fail on this "
            "platform; POSIX permits either NULL or a freeable pointer for "
            "a zero-byte request. Candidate checks require a non-NULL owner."
        ),
    }
    sources = common_sources + [
        core / "cosmolike/basics.c",
        core / "cosmolike/basics.h",
        reference,
        reference_header,
    ]
    for source in sources:
        record["source_hashes"][str(source)] = digest(path=source)
    save_record(output=output, record=record)

    # Each mode builds both allocator versions, then runs the same positive-shape
    # comparison.
    for mode, mode_flags in modes.items():
        directory = output / mode
        directory.mkdir()
        mode_record = {"builds": {}, "runs": {}}
        record["modes"][mode] = mode_record
        for label, source in (
            ("reference", reference),
            ("candidate", core / "cosmolike/basics.c"),
        ):
            executable = directory / label
            command = [compiler] + flags + mode_flags
            if label == "candidate":
                command.append("-DCHECK_CANDIDATE_ONLY")
            command.extend([str(source)] + [str(path) for path in common_sources])
            command.extend(libraries + ["-o", str(executable)])
            log = directory / (label + "_build.log")
            run_command(
                command=command,
                directory=core,
                environment=environment,
                output=log,
            )

            # Each build record keeps its executable and compiler log hash for later
            # audit.
            mode_record["builds"][label] = {
                "command": command,
                "executable_sha256": digest(path=executable),
                "log_sha256": digest(path=log),
            }

        # Only the candidate runs empty shapes: the reference has no portable zero-byte
        # ownership rule.
        for (
            label,
            positive,
            workers,
        ) in (
            (
                "reference",
                True,
                1,
            ),
            (
                "candidate",
                True,
                1,
            ),
            (
                "candidate",
                True,
                6,
            ),
            (
                "candidate",
                False,
                1,
            ),
            (
                "candidate",
                False,
                6,
            ),
        ):

            # The five cases separate positive-only layouts from candidate checks that
            # also include empty shapes.
            name = f"{label}_{'positive' if positive else 'all'}_{workers}"
            command = [str(directory / label)]
            if positive:
                command.append("--positive")
            environment["OMP_NUM_THREADS"] = str(workers)
            log = directory / (name + ".log")
            run_command(
                command=command,
                directory=core,
                environment=environment,
                output=log,
            )
            text = log.read_text()
            if not text.endswith("allocator checks passed\n"):
                raise RuntimeError(f"Allocator check did not complete: {log}")
            mode_record["runs"][name] = {
                "command": command,
                "omp_threads": workers,
                "output_sha256": digest(path=log),
            }

        # Positive layouts must match the old version byte for byte; candidate output
        # must also be independent of worker count.
        old = (directory / "reference_positive_1.log").read_bytes()
        for name in ("candidate_positive_1.log", "candidate_positive_6.log"):
            if old != (directory / name).read_bytes():
                raise RuntimeError(f"Positive allocation layout differs: {name}")
        if ((directory / "candidate_all_1.log").read_bytes()
                != (directory / "candidate_all_6.log").read_bytes()):
            raise RuntimeError(f"Allocator output depends on worker count: {mode}")
        mode_record["positive_layout_equal"] = True
        mode_record["empty_and_positive_worker_outputs_equal"] = True
        save_record(output=output, record=record)
        print(f"{mode}: five runs passed; positive layouts match; workers 1/6 agree.")


if "__main__" == __name__:
    main()
