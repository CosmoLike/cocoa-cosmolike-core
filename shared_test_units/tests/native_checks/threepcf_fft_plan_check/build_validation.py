"""Build a private FFTW-instrumented extension and copy transform checks.

The supplied output directory receives its own source snapshot, extension,
project test copies, and build artifacts. The installed project and core
sources remain unchanged. Run the generated tests in a separate process;
its import directory selects the private extension without monkey patches.

How to read this file:
  Read `main` in order: prepare a private source tree, instrument FFTW calls, build
  the extension, and copy the tests into that private tree. The installed project
  sources are not edited by this builder.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from shared_test_units.worker_process import run_worker


def main():
    """Build the private extension and prepare its isolated test directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
    )
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--module", required=True)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--transform-test", type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=range(1, 7), default=4)
    parser.add_argument(
        "--python",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--conda",
        type=Path,
        required=True,
    )
    parser.add_argument("--debug", action="store_true")
    arguments = parser.parse_args()
    here = Path(__file__).resolve().parent
    core = here.parents[3]  # The core repository above shared_test_units/.
    project = arguments.project.resolve()
    output = arguments.output.resolve()
    root = arguments.root.resolve()
    if not arguments.transform_test.is_file() or not arguments.helper.is_file():
        parser.error("Provide existing --transform-test and --helper Python files")
    compiler = os.environ.get("C_COMPILER") or str(arguments.conda / "bin/clang")
    cxx_compiler = (os.environ.get("CXX_COMPILER")
                    or str(arguments.conda / "bin/clang++"))
    for name, selected in (("C_COMPILER", compiler),
                           ("CXX_COMPILER", cxx_compiler)):
        if shutil.which(selected) is None:
            parser.error(f"{name}={selected} is not an executable compiler")

    # The output tree cannot contain the live installation, which must remain untouched.
    if output == root or root in output.parents:
        raise ValueError("Validation output must be outside the Cocoa tree")
    output.mkdir(parents=True, exist_ok=True)

    # Copy the C and C++ sources into a private build tree before adding FFTW tracing.
    source = output / "source"
    source.mkdir(exist_ok=True)
    hashes = {}
    for folder in ("cosmolike", "cfastpt", "log.c"):
        shutil.copytree(
            src=core / folder,
            dst=source / folder,
            dirs_exist_ok=True,
        )
        for path in sorted((source / folder).rglob("*")):
            if path.is_file():
                relative = str(path.relative_to(source))
                hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    (output / "source_sha256.json").write_text(
        json.dumps(hashes, indent=2) + "\n")
    interface = output / "interface"
    interface.mkdir(exist_ok=True)
    makefile = project / "interface" / "MakefileCosmolike"
    shutil.copy2(src=makefile, dst=interface / makefile.name)

    # Insert the tracer binding at the unique three-point bridge registration site.
    entry = (project / "interface" / "interface.cpp").read_text()
    entry = '#include "trace_fftw.hpp"\n' + entry
    marker = "  cosmolike_interface::bind_threepcf(module);"
    if 1 != entry.count(marker):
        raise RuntimeError("Private registration marker must occur once")
    entry = entry.replace(marker, "  bind_fftw_trace(module);\n" + marker)
    (interface / "interface.cpp").write_text(entry)
    for name in ("trace_fftw.cpp", "trace_fftw.hpp"):
        shutil.copy2(src=here / name, dst=interface / name)
    extra = """
OBJECTS += $(BUILD)/trace_fftw.o
$(TARGET): $(BUILD)/trace_fftw.o
$(BUILD)/trace_fftw.o: trace_fftw.cpp | $(BUILD)
\t$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(BUILD)/transform_3pcf.o: CPPFLAGS += -Dfftw_malloc=trace_malloc
$(BUILD)/transform_3pcf.o: CPPFLAGS += -Dfftw_destroy_plan=trace_destroy
$(BUILD)/transform_3pcf.o: CPPFLAGS += -Dfftw_plan_dft_r2c_2d=trace_plan_r2c
$(BUILD)/transform_3pcf.o: CPPFLAGS += -Dfftw_plan_dft_c2r_2d=trace_plan_c2r
$(BUILD)/transform_3pcf.o: CPPFLAGS += -Dfftw_execute_dft_r2c=trace_execute_r2c
$(BUILD)/transform_3pcf.o: CPPFLAGS += -Dfftw_execute_dft_c2r=trace_execute_c2r
"""
    with (interface / makefile.name).open("a") as handle:
        handle.write(extra)

    # Copy the controlled tests beside the private extension so imports select that
    # build.
    tests = output / "tests" / "data_vector"
    tests.mkdir(parents=True, exist_ok=True)
    # The copied tests need the selected module in both pytest and children.
    private_paths = repr([str(interface), str(core)])
    private_config = (
        "import importlib\n"
        "import os\n"
        "import sys\n"
        "import pytest\n"
        "\n"
        f"NATIVE_PATHS = {private_paths}\n"
        f"os.environ['COCOA_3PCF_MODULE'] = {arguments.module!r}\n"
        "for path in reversed(NATIVE_PATHS):\n"
        "    sys.path.insert(0, path)\n"
        "previous = os.environ.get('PYTHONPATH')\n"
        "paths = list(NATIVE_PATHS)\n"
        "if previous:\n"
        "    paths.append(previous)\n"
        "os.environ['PYTHONPATH'] = os.pathsep.join(paths)\n"
        "\n"
        "@pytest.fixture(scope='session')\n"
        "def compiled():\n"
        "    module = importlib.import_module(os.environ['COCOA_3PCF_MODULE'])\n"
        "    module.set_omp_threads(nthreads=1)\n"
        "    return module\n"
    )
    (tests.parent / "conftest.py").write_text(private_config)
    helper_source = arguments.helper.read_text()
    root_line = "ROOT_DIR = PROJECT_DIR.parents[1]"
    if root_line in helper_source:
        helper_source = helper_source.replace(
            root_line,
            f"ROOT_DIR = Path({str(root)!r})",
        )
    (tests.parent / "cocoa_test_utils.py").write_text(helper_source)
    shutil.copy2(src=arguments.transform_test, dst=tests / "test_transform.py")
    for path in sorted(arguments.transform_test.parent.glob("test_transform_*.py")):
        if path == arguments.transform_test:
            continue
        shutil.copy2(src=path, dst=tests / path.name)
    shutil.copy2(src=here / "test_retained_plan.py",
                 dst=tests / "test_retained_plan.py")

    # Pin nested numerical libraries and construct the child process search path for the
    # private build.
    environment = os.environ.copy()
    for name in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        environment[name] = "1"
    environment["OMP_NUM_THREADS"] = str(arguments.threads)
    environment["OMP_THREAD_LIMIT"] = str(arguments.threads)
    environment["OMP_DYNAMIC"] = "FALSE"
    environment["CONDA_PREFIX"] = str(arguments.conda)
    environment["COCOA_3PCF_MODULE"] = arguments.module
    python_paths = [str(interface), str(core)]
    if environment.get("PYTHONPATH"):
        python_paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_paths)
    command = [
        "make",
        "-f",
        makefile.name,
        "-j2",
        "all",
        "CORE=" + str(source),
        "ROOTDIR=" + str(arguments.root),
        "PYTHON=" + str(arguments.python),
        "C_COMPILER=" + compiler,
        "CXX_COMPILER=" + cxx_compiler,
    ]
    if arguments.debug:
        command.append("COSMOLIKE_DEBUG_MODE=1")
    run_worker(
        args=command,
        cwd=interface,
        env=environment,
        check=True,
    )


if "__main__" == __name__:
    main()
