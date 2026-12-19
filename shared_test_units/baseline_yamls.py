"""Write once, check and compare the baseline yamls of a project's tests.

How to read this module
-----------------------
Start with build_baseline to see which explicit settings a test pins.
Then read check_baseline_yamls and identity_problems for the refusal when
an example or likelihood default drifts. write_baseline_yamls is a
maintainer-only creation path; skip path formatting and report printers
on a first reading. A resolved setting is the example after Cobaya has
filled its class defaults; a digest fingerprints the resulting bytes.

What a baseline yaml is. The example yamls at a project's root and in its
sampler folders (EXAMPLE_EVALUATE1.yaml, mcmc/EXAMPLE_MCMC3.yaml, ...)
belong to the user, who may edit them. The tests must not change when a
user edits an example, so every test that needs an example reads its
baseline copy instead: tests/baseline_yamls/<the same relative path>.
A baseline yaml states every setting the tests compute with:

  - the likelihood block of each project likelihood lists every option
    of its class yaml (likelihood/<class>.yaml), the class defaults
    included, so a later change of a class default does not change what
    the tests compute;
  - every other block (params, prior, theory with the CAMB extra_args,
    sampler, output and the top-level options) is the example's block.
    The examples already state every CAMB extra_arg their run depends on
    (golden rule 11; the freeze checks _CAMB_FREEZE_PINS), so the CAMB
    block is copied as it is.

Who changes a baseline yaml. write_baseline_yamls() creates the first
copies from the examples, once: it refuses to run when any copy exists.
After that only developers change a baseline yaml, by a deliberate,
reviewed edit. No test run and no user script writes one
(apply_selected_settings.py refuses the folder).

Why the stored references keep their keys when the copies are created.
Cobaya's update_info fills every class default into a likelihood block.
An option written out at its default value therefore resolves to the
same block as an option left out, and the resolved copy equals the
resolved example. The reference store (reference_store.py) and the
receipts digest only resolved blocks, so their keys do not change.
write_baseline_yamls() checks this for every copy before it writes any
file (identity_problems).

Working copies of a test run. A run of the end-to-end script copies
tests/baseline_yamls/ into its run folder (chains/mpi_accuracy/<run>/
yamls/) and names that folder in the environment variable
COCOA_TEST_YAMLS. Every reader of an example then takes its file from
yaml_folder(): the working copies when the variable is set, the
committed baseline yamls otherwise. The selection steps of the run write
their choices into the working copies, so a later step computes with
the settings an earlier step chose, and nothing in the repository is
written.

Published files of a test run. The same run names its folder in the
environment variable COCOA_TEST_RUN and, before its first stage, copies
every published file a step writes into RUN/tests/ (the layout of
tests/). test_input() returns RUN/tests/<path> when that file or folder
exists and the committed tests/<path> otherwise, so a step reads what an
earlier step of the run wrote. A writer resolves its target with
test_output(): RUN/tests/<path> whenever the variable is set, whether
or not the file exists yet, so a run never writes into tests/, also in a
project that has no published file yet. Without the variable (a fresh
clone, a single test) every path is the committed one. Publishing a run
into tests/ is a separate developer command (fisher_region.py publish
--kind run). stable_path() maps a path inside a run folder back to its
committed name, for the labels of records and receipts.

The check and the report. check_baseline_yamls() fails on a missing
copy, a class option a copy leaves out, or a CAMB block without the
pinned keys. report_differences() lists, for every copy, the CosmoLike
and CAMB settings in which the user's example differs from it; it only
prints, since a user may run an example at other settings than the
tests start from.
"""

import copy
import os
from pathlib import Path
from sys import float_info


# The folder of the copies inside a project's tests/ folder.
BASELINE_SUBFOLDER = "baseline_yamls"
# The environment variable naming the working copies of a test run; unset,
# the tests read the committed baseline yamls.
WORKING_YAMLS_VARIABLE = "COCOA_TEST_YAMLS"
# The environment variable naming the folder of a test run; its tests/
# subfolder holds the run's copies of the published files.
RUN_FOLDER_VARIABLE = "COCOA_TEST_RUN"
# The environment variable of pytest's --install-records (conftest.py):
# "1" makes the checks that save a record write the published copy.
INSTALL_RECORDS_VARIABLE = "COCOA_TEST_INSTALL_RECORDS"
# The two comment lines at the top of every copy; {source} is the
# example's path relative to the project.
HEADER = (
    "# Baseline copy of {source} for the tests: every CosmoLike and CAMB "
    "setting stated.\n"
    "# Changed only by reviewed developer edits; no test run or user script "
    "writes it.\n"
)
# The width yaml_dump may use for one line. Long prior lambdas stay on
# one line, so a reviewer reads each value on one line of the diff.
DUMP_WIDTH = 100000
# CAMB extra_args every copy with a CAMB block must state: the physics
# standard of the tests (HMCode2020 and N_eff = 3.046) and the numerical
# controls the accuracy selections scan.
REQUIRED_CAMB_KEYS = (
    "halofit_version",
    "nnu",
    "standard_neutrino_neff",
    "AccuracyBoost",
    "lAccuracyBoost",
    "k_per_logint",
    "kmax",
)
STANDARD_CAMB = (
    ("halofit_version", "mead2020"),
    ("nnu", 3.046),
    ("standard_neutrino_neff", 3.046),
)


def chains_root(project):
    """Return the real output directory, including a link to scratch storage.

    A link to the project, one of its parents or the saved tests would
    let an output check accept the very inputs it is meant to protect.
    """
    project = Path(project).resolve()
    chains = (project / "chains").resolve()
    tests = (project / "tests").resolve()
    if (project.is_relative_to(chains) or tests.is_relative_to(chains)
            or chains.is_relative_to(tests)):
        raise ValueError(f"Unsafe chains directory for {project}: {chains}")
    return chains


def baseline_path(
    u,  # the project's cocoa_test_utils module
    relative,  # the example's path relative to the project
):
    """Return the path of the committed baseline copy of one example.

    The committed copy, whatever COCOA_TEST_YAMLS says: the producer, the
    check and the report work on the files in git. Readers of the tests
    use yaml_path().

    Arguments:
      u        = the project's cocoa_test_utils module.
      relative = the example's path relative to the project, for example
                 "mcmc/EXAMPLE_MCMC3.yaml".

    Returns:
      tests/baseline_yamls/<relative> as an absolute path (str).
    """
    return os.path.join(u.TESTS_DIR, BASELINE_SUBFOLDER, relative)


def yaml_folder(
    tests_dir,  # the project's tests/ folder
):
    """Return the folder the tests read their example yamls from.

    The folder named by COCOA_TEST_YAMLS (the working copies of a test
    run) when the variable is set, else tests/baseline_yamls/. A
    variable that names no folder is an error, never a silent switch to
    the committed copies.

    Arguments:
      tests_dir = the project's tests/ folder (str or Path).

    Returns:
      the absolute folder path (str).

    Raises:
      ValueError when COCOA_TEST_YAMLS is set to a path that is not a
      folder.
    """
    working = os.environ.get(WORKING_YAMLS_VARIABLE, "")
    if "" == working:
        return os.path.join(os.path.abspath(str(tests_dir)), BASELINE_SUBFOLDER)
    if not os.path.isdir(working):
        raise ValueError(f"{WORKING_YAMLS_VARIABLE}={working!r} is not a folder; "
                         "unset it (or drop pytest --yamls) to read tests/baseline_yamls/")
    return os.path.abspath(working)


def yaml_path(
    tests_dir,  # the project's tests/ folder
    relative,  # the example's path relative to the project
):
    """Return the file a test reads for one example (see yaml_folder).

    Arguments:
      tests_dir = the project's tests/ folder.
      relative  = the example's path relative to the project, for example
                  "mcmc/EXAMPLE_MCMC3.yaml".

    Returns:
      the absolute path (str).
    """
    return os.path.join(yaml_folder(tests_dir=tests_dir), relative)


def run_tests_dir():
    """Return RUN/tests of the test run named by COCOA_TEST_RUN, or None.

    Returns:
      the absolute path (str), or None when the variable is unset.

    Raises:
      ValueError when the variable names a path that is not a folder.
    """
    run = os.environ.get(RUN_FOLDER_VARIABLE, "")
    if "" == run:
        return None
    if not os.path.isdir(run):
        raise ValueError(f"{RUN_FOLDER_VARIABLE}={run!r} is not a folder; unset it "
                         "to read the committed tests/ files")
    return os.path.join(os.path.abspath(run), "tests")


def test_input(
    tests_dir,  # the project's tests/ folder
    relative,  # a path relative to tests/, for example "fisher_reference/pins.json"
):
    """Return the run's copy of a published file or folder, else the committed one.

    RUN/tests/<relative> when COCOA_TEST_RUN is set and that path exists
    (the run copied it, or a step of the run wrote it); tests/<relative>
    otherwise.

    Arguments:
      tests_dir = the project's tests/ folder.
      relative  = the path relative to tests/.

    Returns:
      the absolute path (str).
    """
    run = run_tests_dir()
    if run is not None:
        candidate = os.path.join(run, relative)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(os.path.abspath(str(tests_dir)), relative)


def test_output(
    tests_dir,  # the project's tests/ folder
    relative,  # a path relative to tests/
):
    """Return where a writer puts a published file or folder.

    RUN/tests/<relative> whenever COCOA_TEST_RUN is set (its parent
    folder is created), so a test run never writes into tests/;
    tests/<relative> otherwise.

    Arguments:
      tests_dir = the project's tests/ folder.
      relative  = the path relative to tests/.

    Returns:
      the absolute path (str).
    """
    run = run_tests_dir()
    if run is None:
        return os.path.join(os.path.abspath(str(tests_dir)), relative)
    target = os.path.join(run, relative)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    return target


def record_path(
    tests_dir,  # the project's tests/ folder
    name,  # the file name of the record, for example "fastpt_grid_comparison.json"
):
    """Return where a check writes the record of its printed values.

    A few checks save the values they print in a record that the
    data-vector guide links (tests/data_vector/figures/<name>). They
    write the published copy only when the user asks for it with
    pytest's --install-records (COCOA_TEST_INSTALL_RECORDS = "1"):
    test_output(tests_dir, "data_vector/figures/<name>"), which is the
    run's copy in a run of run_end_to_end.sh. Otherwise the record goes
    to test_records/ of the project's chains/ folder (git does not track
    it), or of the run folder in a run of run_end_to_end.sh.

    Arguments:
      tests_dir = the project's tests/ folder.
      name      = the file name of the record.

    Returns:
      the absolute path (str); its parent folder exists.
    """
    if "1" == os.environ.get(INSTALL_RECORDS_VARIABLE, "0"):
        return test_output(tests_dir, os.path.join("data_vector", "figures", name))
    # chains/ sits next to tests/ in the project; a run keeps its own
    # records in its run folder (RUN/tests/ is inside it)
    folder = os.path.join(os.path.dirname(os.path.abspath(str(tests_dir))), "chains")
    run = run_tests_dir()
    if run is not None:
        folder = os.path.dirname(run)
    folder = os.path.join(folder, "test_records")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, name)


def _committed_tests(run):
    """Find the project's tests from <project>/chains/data_vector_tests/<run>.

    Go up three levels before resolving links. On a cluster, chains can
    point to a different disk whose parent has no connection to the project.
    """
    project = Path(os.path.abspath(run)).parents[2]
    return os.path.realpath(project / "tests")


def stable_path(
    path,  # a file path, possibly inside a run folder
):
    """Return the committed name of a file of a test run, for labels.

    RUN/yamls/<relative> becomes <tests>/baseline_yamls/<relative> and
    RUN/tests/<relative> becomes <tests>/<relative>, with <tests> the
    project's tests/ folder (RUN is chains/mpi_accuracy/<run>/ of the
    project); any other path is returned as it is. Records and receipts
    write labels from this, so they do not name a job folder and do not
    change from one run to the next. The bytes are always read from the
    real path.

    Arguments:
      path = the path (str or Path).

    Returns:
      the absolute path (str).
    """
    path = os.path.realpath(str(path))
    run = os.environ.get(RUN_FOLDER_VARIABLE, "")
    if "" == run:
        return path
    tests = _committed_tests(run)
    # Match paths written with either the project link or the scratch path.
    run = os.path.realpath(run)
    pairs = [
        (os.path.join(run, "yamls"), os.path.join(tests, BASELINE_SUBFOLDER)),
        (os.path.join(run, "tests"), tests),
    ]
    for folder, committed in pairs:
        if path.startswith(folder + os.sep):
            return os.path.join(committed, os.path.relpath(path, folder))
    return path


def stable_text(
    text,  # a text that may contain paths inside a run folder
):
    """Return a text with every run-folder path replaced by its committed name.

    The same mapping as stable_path, applied to every place in a longer
    text where a path of the run starts: RUN/yamls becomes
    <tests>/baseline_yamls and RUN/tests becomes <tests>. The reference
    store writes the keys of its entries from this, so a data folder
    that a test run reads from its copy of frozen/ gives the same key
    as the committed folder, and a run reuses the committed entries.
    Outside a test run the text is returned as it is.

    Arguments:
      text = the text (str).

    Returns:
      the converted text (str).
    """
    run = os.environ.get(RUN_FOLDER_VARIABLE, "")
    if "" == run:
        return text
    # the run folder as given and with symbolic links resolved, since a
    # path in the text can carry either form
    tests = _committed_tests(run)
    for base in (os.path.abspath(run), os.path.realpath(run)):
        pairs = [
            (os.path.join(base, "yamls"), os.path.join(tests, BASELINE_SUBFOLDER)),
            (os.path.join(base, "tests"), tests),
        ]
        for folder, committed in pairs:
            # a path inside the folder, then the folder itself at the end
            # of the text
            text = text.replace(folder + os.sep, committed + os.sep)
            if text.endswith(folder):
                text = text[:len(text) - len(folder)] + committed
    return text


def tests_output(
    u,  # the project's cocoa_test_utils module
    relative,  # a path relative to tests/
):
    """Return test_output(u.TESTS_DIR, relative): where a writer puts a file.

    Arguments:
      u        = the project's cocoa_test_utils module.
      relative = the path relative to tests/.

    Returns:
      the absolute path (str).
    """
    return test_output(
        tests_dir=u.TESTS_DIR,
        relative=relative,
    )


def tests_path(
    u,  # the project's cocoa_test_utils module
    relative,  # a path relative to tests/
):
    """Return test_input(u.TESTS_DIR, relative): the run's copy, else the committed file.

    Arguments:
      u        = the project's cocoa_test_utils module.
      relative = the path relative to tests/.

    Returns:
      the absolute path (str).
    """
    return test_input(
        tests_dir=u.TESTS_DIR,
        relative=relative,
    )


def _class_options(
    project_dir,  # the project folder
    likelihood_name,  # Cobaya likelihood name, for example "lsst_y1.combo_3x2pt"
):
    """Return the options a likelihood class yaml declares, or None.

    The class yaml is likelihood/<text after the last dot>.yaml of the
    project. Its "params" entry (Cobaya's !defaults include of the
    parameter files) is a parameter block, not an option, and is left
    out.

    Arguments:
      project_dir     = the project folder.
      likelihood_name = the Cobaya likelihood name.

    Returns:
      {option: value} in the order of the class yaml, or None when the
      project has no class yaml of that name (a likelihood of another
      package, copied as it is).
    """
    from cobaya.yaml import yaml_load_file

    module = likelihood_name.split(".")[-1]
    path = os.path.join(project_dir, "likelihood", module + ".yaml")
    if not os.path.isfile(path):
        return None
    declared = yaml_load_file(path)
    options = {}
    for key in declared:
        if "params" == key:
            continue
        options[key] = copy.deepcopy(declared[key])
    return options


def build_baseline(
    project_dir,  # the project folder
    relative,  # the example's path relative to the project
):
    """Return an example and its baseline copy, both as dictionaries.

    The copy keeps every top-level key of the example in its order. In
    the likelihood block, each project likelihood gets the options of
    its class yaml, in the class order, updated with the example's
    options (Python's dict.update keeps the position of a key that is
    already present and appends a new one at the end). Every other block
    is a deep copy of the example's block.

    Arguments:
      project_dir = the project folder.
      relative    = the example's path relative to the project.

    Returns:
      (example, baseline): the example as Cobaya's yaml reader returns
      it, and the copy.

    Raises:
      ValueError when the example does not exist or has no likelihood
      block.
    """
    from cobaya.yaml import yaml_load_file

    path = os.path.join(project_dir, relative)
    if not os.path.isfile(path):
        raise ValueError(f"{path} does not exist; the baseline yamls are "
                         "written from the project's examples")
    example = yaml_load_file(path)
    if not isinstance(example.get("likelihood"), dict):
        raise ValueError(f"{path} has no likelihood block")

    # deepcopy gives the baseline its own nested settings. Pinning a likelihood must
    # leave the example available for the comparison below.
    baseline = {}
    for key in example:
        if "likelihood" != key:
            baseline[key] = copy.deepcopy(example[key])
            continue
        block = {}
        for name in example["likelihood"]:
            options = example["likelihood"][name] or {}
            pinned = _class_options(
                project_dir=project_dir,
                likelihood_name=name,
            )
            if pinned is None:
                block[name] = copy.deepcopy(options)
                continue

            # update replaces matching defaults with the values explicitly given in
            # the example.
            pinned.update(copy.deepcopy(options))
            block[name] = pinned
        baseline[key] = block
    return example, baseline


def _ordered_equal(
    first,  # a value read from yaml
    second,  # another value read from yaml
):
    """Return True when two yaml values are equal, dictionary order included.

    Python's == ignores the order of dictionary keys. The copies must
    keep the example's order too, because matched_benchmark() of
    fisher_region.py writes the benchmark yaml in that order and its
    bytes are pinned. type() is compared as well, so 1 (an int) and 1.0
    (a float) differ: their JSON text, and so the digest of a resolved
    setting, differs.

    Arguments:
      first, second = the two values.

    Returns:
      True or False.
    """
    if type(first) is not type(second):
        return False

    # list(mapping) gives the keys in insertion order. Plain dictionary equality would
    # miss a reordered parameter list.
    if isinstance(first, dict):
        if list(first) != list(second):
            return False
        for key in first:
            if not _ordered_equal(first[key], second[key]):
                return False
        return True
    if isinstance(first, list):
        if len(first) != len(second):
            return False
        for index in range(len(first)):
            if not _ordered_equal(first[index], second[index]):
                return False
        return True
    return first == second


def _resolved(
    info,  # a configuration read from yaml
):
    """Return a configuration with every Cobaya default filled in.

    The sampler and output blocks are removed first, as every test does
    before it builds a model. cobaya.input.update_info imports each
    likelihood class and merges its class yaml, so this needs the Cocoa
    environment (start_cocoa.sh).

    Arguments:
      info = the configuration.

    Returns:
      the resolved configuration (a new dictionary).
    """
    from cobaya.input import update_info

    work = copy.deepcopy(info)
    work.pop("sampler", None)
    work.pop("output", None)
    return update_info(work)


def identity_problems(
    project_dir,  # the project folder
    relative,  # the example's path relative to the project
    example,  # the example, from build_baseline
    loaded,  # the copy as read back from its yaml text
):
    """List every way a copy could change a test result of its example.

    Three comparisons, each needed by a different reader of the copies:
      1. every block except likelihood equals the example's block, order
         and number types included (the readers of the raw yaml: the
         matched benchmark, the prior and physics hash of
         mcmc_w0wa_fisher.mcmc_support_hash, the evaluate point);
      2. each likelihood block, laid over its class yaml, equals the
         example's block laid over the class yaml (the same hash, and
         the matched benchmark's likelihood block);
      3. the resolved copy equals the resolved example (update_info;
         the keys of the reference store and every receipt).

    Arguments:
      project_dir = the project folder.
      relative    = the example's path relative to the project.
      example     = the example dictionary.
      loaded      = the copy read back from the text that would be written.

    Returns:
      a list of text lines, empty when the copy is identical in effect.
    """
    from cobaya.yaml import yaml_load_file

    problems = []
    for key in example:
        if "likelihood" == key:
            continue
        if key not in loaded or not _ordered_equal(example[key], loaded[key]):
            problems.append(f"{relative}: block {key} differs from the example")
    if list(example) != list(loaded):
        problems.append(f"{relative}: the top-level keys are not in the example's order")
    for name in example["likelihood"]:
        module = name.split(".")[-1]
        path = os.path.join(project_dir, "likelihood", module + ".yaml")
        base = {}
        if os.path.isfile(path):
            base = yaml_load_file(path)
        expected = copy.deepcopy(base)
        expected.update(example["likelihood"][name] or {})
        found = copy.deepcopy(base)
        found.update(loaded["likelihood"].get(name) or {})
        if not _ordered_equal(expected, found):
            problems.append(f"{relative}: likelihood {name} over its class yaml "
                            "differs from the example over its class yaml")
    # canonical_digest writes the dictionary as JSON with sorted keys, the
    # text the reference store digests; unlike ==, it tells 1 from 1.0
    from .reference_store import canonical_digest

    resolved_example = canonical_digest(value=_resolved(info=example))
    resolved_copy = canonical_digest(value=_resolved(info=loaded))
    if resolved_example != resolved_copy:
        problems.append(f"{relative}: the resolved copy differs from the "
                        "resolved example (update_info)")
    return problems


def write_baseline_yamls(
    u,  # the project's cocoa_test_utils module
):
    """Create the first baseline copy of every example of BASELINE_YAMLS.

    A one-time step: it refuses to run when any copy exists, because
    after their creation the baseline yamls change only by reviewed
    developer edits.

    Steps:
      1. for every example: build the copy (build_baseline), write its
         text (HEADER + yaml_dump) to a temporary file next to the copy,
         read it back with Cobaya's yaml reader and check it with
         identity_problems;
      2. only when every copy passes step 1, move each temporary file
         onto its copy (os.replace renames in one step: a reader sees no
         file or the whole file, never half of one).

    Arguments:
      u = the project's cocoa_test_utils module; BASELINE_YAMLS lists the examples (paths
          relative to the project).

    Returns:
      0 when every copy was written; 1 when a copy exists or a copy
      would compute differently from its example (nothing is written).
    """
    from cobaya.yaml import yaml_dump, yaml_load_file

    project_dir = os.path.dirname(u.TESTS_DIR)
    existing = []
    for relative in u.BASELINE_YAMLS:
        target = baseline_path(
            u=u,
            relative=relative,
        )
        if os.path.exists(target):
            existing.append(target)
    if existing:
        for target in existing:
            print(f"REFUSED {target} exists: the baseline yamls change only by "
                  "reviewed developer edits", flush=True)
        return 1

    # Stage the files together. If even one copy changes the resolved model, none of
    # the copies should become the new baseline.
    planned = []
    problems = []
    for relative in u.BASELINE_YAMLS:
        example, baseline = build_baseline(
            project_dir=project_dir,
            relative=relative,
        )
        text = HEADER.format(source=relative) + yaml_dump(baseline, width=DUMP_WIDTH)
        target = baseline_path(
            u=u,
            relative=relative,
        )
        os.makedirs(os.path.dirname(target), exist_ok=True)
        temporary = target + ".tmp"
        with open(temporary, "w") as handle:
            handle.write(text)
        planned.append((temporary, target))

        # Read the YAML back to catch changes in type or ordering introduced by
        # serialization.
        loaded = yaml_load_file(temporary)
        found = identity_problems(
            project_dir=project_dir,
            relative=relative,
            example=example,
            loaded=loaded,
        )
        problems.extend(found)
    if problems:
        for temporary, _ in planned:
            os.remove(temporary)
        for line in problems:
            print("NOT IDENTICAL " + line, flush=True)
        return 1

    # Each pair in planned names the temporary file first and the final path second.
    for temporary, target in planned:
        os.replace(temporary, target)
        print(f"written {target}", flush=True)
    return 0


def check_baseline_yamls(
    u,  # the project's cocoa_test_utils module
    case_physics=None,  # additional analysis settings keyed by their exact YAML paths
):
    """List the problems of the copies that make a test unreliable.

    A copy must exist, must state every option of its likelihood's class
    yaml (otherwise a class default would still set a test result), and
    a copy with a CAMB block must state the extra_args of
    REQUIRED_CAMB_KEYS. A survey case can declare its analysis physics
    separately from the standard HMCode2020 and N_eff = 3.046 settings.
    The angular accuracy multiplier lAccuracyBoost must
    also be a finite positive number. No model is built.

    Arguments:
      u = the project's cocoa_test_utils module.

    Returns:
      one text line per failed copy, empty when every copy passes.
    """
    from cobaya.yaml import yaml_load_file

    project_dir = os.path.dirname(u.TESTS_DIR)
    problems = []
    for relative in u.BASELINE_YAMLS:
        reasons = []
        path = baseline_path(
            u=u,
            relative=relative,
        )
        if not os.path.isfile(path):
            problems.append(f"{relative}: baseline YAML is missing; commit its copy "
                            "under tests/baseline_yamls/")
            continue
        try:
            loaded = yaml_load_file(path)
        except Exception as error:
            detail = str(error).replace("\n", " ")
            problems.append(f"{relative}: invalid baseline YAML ({detail}); "
                            "correct its syntax")
            continue
        if not isinstance(loaded, dict):
            kind = type(loaded).__name__
            problems.append(f"{relative}: baseline YAML contains {kind}, expected a "
                            "mapping; correct its contents")
            continue

        # A likelihood may still load if a key is missing. Its value would then follow
        # future changes to the class defaults.
        for name in loaded.get("likelihood") or {}:
            declared = _class_options(
                project_dir=project_dir,
                likelihood_name=name,
            )
            if declared is None:
                continue
            block = loaded["likelihood"][name] or {}
            for key in declared:
                if key not in block:
                    reasons.append(f"Missing explicit likelihood setting: {key} "
                                   f"({name}); add it to the baseline YAML")

        # CAMB has its own defaults, outside the likelihood block.
        theory = loaded.get("theory") or {}
        if "camb" in theory:
            arguments = (theory["camb"] or {}).get("extra_args") or {}
            for key in REQUIRED_CAMB_KEYS:
                if key not in arguments:
                    reasons.append(f"Missing explicit CAMB setting: {key}; "
                                   "add it to extra_args")
            expected = dict(STANDARD_CAMB)
            if case_physics is not None:
                expected.update(case_physics.get(relative, ()))
            for key, value in expected.items():
                if key not in arguments and key in REQUIRED_CAMB_KEYS:
                    continue  # Already reported above.
                if arguments.get(key) != value:
                    reasons.append(f"CAMB {key} = {arguments.get(key)!r}, expected "
                                   f"{value!r}; set it in extra_args")
            from .common import nonlinear_tolerances
            try:
                nonlinear_tolerances(options=arguments)
            except ValueError as error:
                reasons.append(str(error))
            if "lAccuracyBoost" in arguments:
                angular_boost = arguments["lAccuracyBoost"]
                # CAMB reads a double. Test the type first so YAML booleans
                # and quoted numbers cannot pass a numeric comparison.
                if (type(angular_boost) not in (int, float)
                        or not 0 < angular_boost <= float_info.max):
                    reasons.append(f"CAMB lAccuracyBoost = {angular_boost!r}, expected "
                                   "a finite positive number; set it in extra_args")
        if reasons:
            problems.append(f"{relative}: " + "; ".join(reasons))
    return problems


def _setting_differences(
    example,  # resolved example
    baseline,  # resolved copy
):
    """Return the CosmoLike and CAMB settings in which two configurations differ.

    Arguments:
      example  = the resolved example (update_info).
      baseline = the resolved copy.

    Returns:
      list of (block text, key, example value, copy value); a key one
      side lacks shows "(not set)" on that side.
    """
    missing = "(not set)"
    pairs = []
    likelihoods = list(example.get("likelihood") or {})
    for name in baseline.get("likelihood") or {}:
        if name not in likelihoods:
            likelihoods.append(name)
    for name in likelihoods:
        pairs.append((
            f"likelihood {name}",
            (example.get("likelihood") or {}).get(name) or {},
            (baseline.get("likelihood") or {}).get(name) or {},
        ))

    # Check theory settings separately. A change to CAMB can shift the prediction even
    # with identical likelihood options.
    theories = list(example.get("theory") or {})
    for name in baseline.get("theory") or {}:
        if name not in theories:
            theories.append(name)
    for name in theories:
        first = dict((example.get("theory") or {}).get(name) or {})
        second = dict((baseline.get("theory") or {}).get(name) or {})
        pairs.append((f"theory {name} extra_args",
                      first.pop("extra_args", None) or {},
                      second.pop("extra_args", None) or {}))
        pairs.append((f"theory {name}", first, second))

    # The missing marker distinguishes an unset key from an explicit value such as
    # zero.
    differences = []
    for label, first, second in pairs:
        keys = list(first)
        for key in second:
            if key not in keys:
                keys.append(key)
        for key in keys:
            one = first.get(key, missing)
            two = second.get(key, missing)
            if one != two:
                differences.append((label, key, one, two))
    return differences


def report_differences(
    u,  # the project's cocoa_test_utils module
    output=None,  # tab-separated file of the differences, or None
):
    """Print the settings in which each example differs from its copy.

    Report only: the user may run an example at other settings than the
    tests start from, and this lists where. Both sides are resolved with
    update_info, so a class default counts as a setting. The params and
    prior blocks are compared too and reported as one line each, since
    they are the model, not a numerical setting.

    Arguments:
      u      = the project's cocoa_test_utils module.
      output = path of a tab-separated table (example, block, key, example value,
               baseline value), or None.

    Returns:
      the number of differing settings (information; never an error).
    """
    from cobaya.yaml import yaml_load_file

    project_dir = os.path.dirname(u.TESTS_DIR)
    rows = []
    for relative in u.BASELINE_YAMLS:
        path = baseline_path(
            u=u,
            relative=relative,
        )
        source = os.path.join(project_dir, relative)
        if not (os.path.isfile(path) and os.path.isfile(source)):
            print(f"baseline report: {relative} skipped (a file is missing)",
                  flush=True)
            continue
        try:
            example_info = yaml_load_file(source)
            baseline_info = yaml_load_file(path)
        except Exception as error:
            detail = str(error).replace("\n", " ")
            print(f"baseline report: {relative} skipped (invalid YAML: {detail})",
                  flush=True)
            continue

        # Resolve defaults on both sides before comparing the numerical choices.
        example = _resolved(info=example_info)
        baseline = _resolved(info=baseline_info)
        differences = _setting_differences(
            example=example,
            baseline=baseline,
        )
        for block in ("params", "prior"):
            if example.get(block) != baseline.get(block):
                differences.append((block, "(block)", "differs", "differs"))
        if not differences:
            print(f"baseline report: {relative} runs the baseline settings",
                  flush=True)
        for label, key, one, two in differences:
            print(f"baseline report: {relative}: {label}: {key}: "
                  f"example {one!r}, baseline {two!r}", flush=True)
            rows.append(f"{relative}\t{label}\t{key}\t{one!r}\t{two!r}")

    # The tab-separated file is optional. The terminal still reports the count.
    if output is not None:
        with open(output, "w") as handle:
            handle.write("example\tblock\tkey\texample value\tbaseline value\n")
            for row in rows:
                handle.write(row + "\n")
    print(f"baseline report: {len(rows)} setting(s) differ", flush=True)
    return len(rows)


def settings_lines(
    info,  # a resolved configuration (update_info)
    likelihood_name,  # the likelihood whose options are listed
):
    """Return one text line per CosmoLike and CAMB setting of a configuration.

    The records of the tests list every setting they used, the defaults
    included. The likelihood block and the CAMB block are expected
    resolved (update_info), so a class default appears with its value.

    Arguments:
      info            = the resolved configuration.
      likelihood_name = the likelihood whose options are listed.

    Returns:
      list of "setting <block> <key> = <value>" lines, likelihood
      options first, then the CAMB theory options, then its extra_args.
    """
    from .reference_store import portable

    # A resolved value can hold an absolute path (the likelihood's data
    # folder). portable() writes it with $ROOTDIR and the committed name
    # of a run-folder path, so a record (and a receipt that hashes it)
    # names no machine folder and no job folder.
    root = os.environ.get("ROOTDIR", "")

    def shown(value):
        """Write a value with $ROOTDIR in place of the machine's Cocoa path."""
        if "" == root:
            return value
        return portable(value=value, cocoa_root=root)

    lines = []
    options = info["likelihood"][likelihood_name] or {}
    for key in options:
        lines.append(f"setting likelihood {likelihood_name} {key} = {shown(options[key])!r}")
    camb = dict((info.get("theory") or {}).get("camb") or {})
    arguments = camb.pop("extra_args", None) or {}
    for key in camb:
        lines.append(f"setting theory camb {key} = {shown(camb[key])!r}")
    for key in arguments:
        lines.append(f"setting theory camb extra_args {key} = {shown(arguments[key])!r}")
    return lines


def baseline_main(
    u,  # the project's cocoa_test_utils module
    argv,  # the command-line words after the script name
):
    """Run --write-baseline-yamls, --check-baseline-yamls or --report-baseline-yamls.

    --write-baseline-yamls
        write_baseline_yamls (one time: refuses when a copy exists).
    --check-baseline-yamls [--report-output FILE]
        check_baseline_yamls (exit 1 on a problem), then
        report_differences (printed only; it never changes the exit code).
    --report-baseline-yamls [--report-output FILE]
        report_differences only; exit 0.

    Arguments:
      u    = the project's cocoa_test_utils module.
      argv = the command-line words (sys.argv[1:]).

    Returns:
      the exit code.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Create once, check or compare the baseline yamls of the "
                    "tests (tests/baseline_yamls/).")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write-baseline-yamls", action="store_true")
    modes.add_argument("--check-baseline-yamls", action="store_true")
    modes.add_argument("--report-baseline-yamls", action="store_true")
    parser.add_argument("--report-output", default=None,
                        help="tab-separated table of the differences")
    args = parser.parse_args(argv)

    # Writing is a separate mode because it creates the files the other two modes
    # inspect.
    if args.write_baseline_yamls:
        if args.report_output is not None:
            parser.error("--report-output belongs to the check and the report")
        return write_baseline_yamls(u=u)
    status = 0
    if args.check_baseline_yamls:
        problems = check_baseline_yamls(u=u)
        failed = len(problems)
        passed = len(u.BASELINE_YAMLS) - failed
        print(f"Baseline YAMLs    {len(u.BASELINE_YAMLS)} checked, "
              f"{passed} passed, {failed} failed", flush=True)
        for line in problems:
            print("FAIL  " + line, flush=True)
        if problems:
            status = 1

    # Keep the differences visible even when a failed check sets the exit status.
    report_differences(
        u=u,
        output=args.report_output,
    )
    return status
