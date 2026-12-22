"""When can a survey trust an old prediction, and what should a run report?

A reference is a prediction computed at high numerical accuracy. Reusing
it saves time, but comparing a model with the wrong reference can make a
good approximation look bad. The tests use small arrays and temporary
files to make these errors visible without running a survey.

How to read this file
---------------------
1. Start with _toy and test_hit_after_save. Follow three parameter points
   from a calculation into the reference store and back.
2. Read test_previous_run_misses to see when a different run is unsafe.
3. The freeze tests save and reload the settings behind a prediction.
4. The baseline tests compare example YAML files with the test inputs.
5. The README table tests turn measured settings into recommendations.
6. The emulator tests keep focused and broad samples separate on screen.
7. The terminal tests combine messages from many MPI processes.
8. Follow a numerical setting into the YAML that owns it.
9. The final section checks the settings grids for the bias and endpoint runs.

From an activated Cocoa directory, run the entire file or just the tests
whose names contain previous_run. The -k option selects by name.

    S=external_modules/code/cosmolike_core/shared_test_units
    python -B "$S/worker_process.py" -m pytest -q "$S/tests/test_reference_and_output.py"

To run only the checks on records from earlier jobs, use

    test_file="$S/tests/test_reference_and_output.py"
    python -B "$S/worker_process.py" -m pytest -q "$test_file" -k previous_run

worker_process.py makes the shared package visible to Python and records
the CPU cores assigned to this process before OpenMP starts.

Reading a saved prediction
--------------------------
The payload is the .npz file containing the arrays. The manifest is the
JSON index connecting each calculation to its file. A key identifies the
calculation by its name, settings, ordered points and physics. A SHA-256
digest is a 64-character fingerprint of bytes. For keys, canonical JSON
sorts dictionary keys so their insertion order cannot change the digest.
Point order still matters because each score belongs to a particular row.

Provenance records where the numbers came from, including the code and
inputs. A hit means a matching result is available. A miss means the
calculation must run again. A change of source code can require a fresh
check at one point before the old vectors may be used. The live mask and
precision (inverse covariance) are the anchor for this comparison. They
specify which data are used and how differences are weighted.

How pytest runs the checks
--------------------------
pytest supplies the named arguments called fixtures. tmp_path is an empty
directory unique to a test. capsys captures the text printed by the code.
capsys.readouterr().out returns the standard output since the last read
and clears that capture. A parametrize decorator runs one copy of the test
per case. The block with pytest.raises(ValueError, match=...) passes only
if the call rejects the input with that error and its message matches the
given regular expression. A missing error is itself a test failure.
"""

import io
import json
import os
from pathlib import Path
import runpy
import sys
import time
from types import SimpleNamespace

from shared_test_units import fisher
from shared_test_units import readme_tables_dv as nonlimber
from shared_test_units import readme_tables_w0wa_native as table_rules
from shared_test_units import reference_store as store
from shared_test_units.publication_guard import (
    changed_paths,
    check_replacement,
    publish_yamls,
    snapshot_run,
)
from shared_test_units import survey_reporting as settings
from shared_test_units.baseline_yamls import baseline_main, check_baseline_yamls
from shared_test_units.emulator_inputs_and_ee2 import report_measurements
from shared_test_units.emulator import EMULATOR_BOX_CAPS, EMULATOR_OMEGABH2_BOUND
from shared_test_units.freeze import freeze_example
from shared_test_units.harness import _fiducial_prediction_distance
from shared_test_units.nonlimber_bias import (
    COMPARE_MODES,
    FISHER_ACCURACYBOOST,
    RADIAL_FACTOR,
    RADIAL_MODES,
    STUDY_TOLERANCES,
    SVD_RANKS,
    BiasStudy,
    _print_bias_comparison,
    _print_radial_comparison,
)
from shared_test_units.readme_results import Table, record_finder, write_tables
from shared_test_units.suites import (
    NONLIMBER_ENDPOINT_ENGINES,
    NONLIMBER_ENDPOINT_GS_OVERRIDES,
    NONLIMBER_ENDPOINT_OVERRIDES,
    NONLIMBER_ENDPOINT_STEPS,
    _check_focused_distances,
)
from shared_test_units.terminal_output import _terminal_lines, scan_lines, show_step
from shared_test_units.w0wa_accuracy import W0waAccuracyCore
from shared_test_units.w0wa_scoring import W0waAccuracyDriver, old_record_rows
from shared_test_units.worker_process import run_worker

from cobaya.yaml import yaml_dump, yaml_load, yaml_load_file
import numpy as np
import pytest


# 1. Is the reference for this calculation?
#
# For a change d between two predictions the score is d.T @ precision @ d.
# The toy precision has one zero row and column. Changing a masked value
# must not count toward that score.

# A real SHA-256 value has 64 hexadecimal characters. Repeated zeros
# and ones give two distinct stand-ins without hashing a source tree.
SOURCES = "0" * 64
# A second digest: the same tests with changed computation sources.
OTHER_SOURCES = "1" * 64


def _context(
    tmp_path,  # pytest's temporary folder
    sources=SOURCES,  # stand-in computation sources digest
    recompute=False,  # --recompute-references
):
    """Return a store context rooted in tmp_path, standing in for a checkout.

    A context bundles what one step of a real run passes to the store:
    the store folder, the Cocoa root used to make paths portable, the
    digest of the computation sources, the producing script and the
    recompute flag. Pointing it at a temporary folder gives each test a
    private, empty store.

    Arguments:
      tmp_path = pytest's temporary folder.
      sources = stand-in computation sources digest.
      recompute = imitate the --recompute-references option.
    """
    # The test chooses the folder and source digest so it can imitate a second run.
    return store.make_context(
        path=tmp_path / "Cocoa" / "store",
        cocoa_root=tmp_path / "Cocoa",
        sources_sha256=sources,
        producer="projects/toy/tests/data_vector/toy.py",
        recompute=recompute,
    )


def _toy(
    tmp_path,  # pytest's temporary folder
):
    """Return a toy setting, three points, vectors, a precision and its mask.

    The pieces have the shapes a real reference has, at toy size: a
    resolved setting with one likelihood and one CAMB control, three
    parameter points, a (3 points, 4 data entries) vector array, and a
    diagonal precision with one masked data point (index 2, a zero row,
    as in CosmoLike's masked inverse covariance). The stored vectors are
    zero at the masked entry, as a masked data vector is.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Rows represent cosmologies. Columns represent four measured data bins.
    setting = {
        "likelihood": {
            "integration_accuracy": 7,
            "path": str(tmp_path / "Cocoa" / "external_modules" / "data" / "toy"),
        },
        "camb": {"AccuracyBoost": 3},
    }
    points = [
        {"omegam": 0.30, "As_1e9": 2.1},
        {"omegam": 0.31, "As_1e9": 2.0},
        {"omegam": 0.29, "As_1e9": 2.2},
    ]
    precision = np.diag([1.0, 2.0, 0.0, 4.0])
    vectors = np.arange(12, dtype="float64").reshape(3, 4) / 7.0
    vectors[:, 2] = 0.0
    mask = store.mask_from_precision(precision=precision)
    return setting, points, vectors, precision, mask


def _key(
    context,  # store context
    setting,  # setting dict
    points,  # list of points
    name="toy/lsst.combo/reference",  # entry name
    physics="2" * 64,  # stand-in physics digest
):
    """Return the four-part store key of the toy reference.

    The defaults give the same key on every call, so a test changes one
    named part (name, setting, points or physics digest) to probe one
    miss condition at a time.

    Arguments:
      context = location and input descriptions of the test store.
      setting = likelihood and CAMB controls of this calculation.
      points  = ordered list of parameter dictionaries.
      name    = identifier of the requested projection and probe.
      physics = fingerprint of the requested physical model.
    """
    # Use the same physics identifier in both runs unless that is what the test changes.
    return store.reference_key(
        context=context,
        name=name,
        setting=setting,
        points=points,
        physics_sha256=physics,
    )


def _saved_toy(tmp_path):
    """Store one toy reference and return its inputs, key and payload name.

    The later-run tests can then change one source, key part or payload
    without repeating the identical store setup in each case.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context=context, setting=setting, points=points)
    name = store.save(
        context=context,
        key=key,
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    return context, setting, points, vectors, precision, mask, key, name


def test_hit_after_save(tmp_path):
    """Check the plain hit path: save, then reuse with the same key.

    A fresh store misses and says so in the key's reason. After save(),
    a second context (a later run) must get back the exact vectors and
    mask, pass check_entry against the same precision, and record the
    entry as "reused" in its usage list, which the terminal report
    prints. The manifest must hold the full setting in plain JSON and
    name the producing script, so a reader can audit an entry without
    opening the binary payload.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # The first request has no matching prediction. A later run should
    # find the same vectors without computing another model.
    context = _context(tmp_path)
    (
        setting,
        points,
        vectors,
        precision,
        mask,
    ) = _toy(tmp_path)
    key = _key(
        context=context,
        setting=setting,
        points=points,
    )
    assert store.lookup(context=context, key=key) is None
    assert "no stored entry" in key["reason"]
    store.save(
        context=context,
        key=key,
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    assert "recomputed" == context["used"][-1]["status"]

    later = _context(tmp_path)
    again = _key(
        context=later,
        setting=setting,
        points=points,
    )
    entry = store.lookup(context=later, key=again)
    assert entry is not None
    np.testing.assert_array_equal(entry["vectors"], vectors)
    np.testing.assert_array_equal(entry["mask"], mask)
    store.check_entry(
        entry=entry,
        precision=precision,
        mask=mask,
        count=3,
    )
    assert "reused" == later["used"][-1]["status"]
    assert later["used"][-1]["file"].startswith("store/")
    # the manifest is plain JSON text with the full setting
    index_path = tmp_path / "Cocoa" / "store" / store.MANIFEST_NAME
    manifest = json.loads(index_path.read_text())
    listed = manifest["entries"][key["key_sha256"]]
    assert 3 == listed["setting"]["camb"]["AccuracyBoost"]
    assert "projects/toy/tests/data_vector/toy.py" == listed["producer"]
    assert 1 == len(store.usage_lines(context=later))


def test_miss_on_each_key_part(tmp_path):
    """Check that each key part alone separates entries.

    Five variations change exactly one part: the entry name, one control
    of the setting, one coordinate of one point (by 1e-10, far below any
    physical difference), the order of the points, and the physics
    digest. Each must produce a different key digest and a miss. If any
    of them still hit, a run would score candidates against a reference
    computed for other inputs.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Change one input at a time so a miss identifies exactly which check worked.
    context, setting, points, vectors, precision, mask, key, name = _saved_toy(tmp_path)

    other_setting = json.loads(json.dumps(setting))
    other_setting["likelihood"]["integration_accuracy"] = 8
    other_points = json.loads(json.dumps(points))
    other_points[1]["omegam"] = 0.3100000001
    keys = [
        _key(
            context=context,
            setting=setting,
            points=points,
            name='toy/lsst.combo/finer',
        ),
        _key(
            context=context,
            setting=other_setting,
            points=points,
        ),
        _key(
            context=context,
            setting=setting,
            points=other_points,
        ),
        _key(
            context=context,
            setting=setting,
            points=points[::-1],
        ),
        _key(
            context=context,
            setting=setting,
            points=points,
            physics='3' * 64,
        ),
    ]
    for changed in keys:
        assert changed["key_sha256"] != key["key_sha256"]
        assert store.lookup(context=context, key=changed) is None
        assert "no stored entry" in changed["reason"]


def test_recompute_option_misses(tmp_path):
    """Check that --recompute-references turns a stored entry into a miss.

    The user-facing option exists to force a fresh reference after a
    suspected problem. A context created with recompute=True must miss
    on a key that would otherwise hit, and the miss reason must name the
    option, so the terminal report explains why hours are recomputed.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Even a valid file must be ignored when the run asks for new references.
    context, setting, points, vectors, precision, mask, key, name = _saved_toy(tmp_path)
    forced = _context(tmp_path, recompute=True)
    again = _key(
        context=forced,
        setting=setting,
        points=points,
    )
    assert store.lookup(context=forced, key=again) is None
    assert "--recompute-references" == again["reason"]


def test_lfs_pointer_misses(tmp_path):
    """Check that a Git LFS pointer file is a miss, not a crash or a hit.

    A clone without "git lfs pull" holds a small text pointer where the
    .npz payload should be. The test overwrites a saved entry with such
    a pointer: lookup must miss with a reason naming Git LFS (telling
    the user the repair), and verify_store must count zero valid entries
    and report the pointer as a problem.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Git LFS can leave a small text pointer until the large file is downloaded.
    # Replace the arrays with that pointer to imitate an incomplete checkout.
    context, setting, points, vectors, precision, mask, key, name = _saved_toy(tmp_path)
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "a" * 64 + "\nsize 1234\n"
    )
    (tmp_path / "Cocoa" / "store" / name).write_text(pointer)
    again = _key(
        context=context,
        setting=setting,
        points=points,
    )
    assert store.lookup(context=context, key=again) is None
    assert "Git LFS pointer" in again["reason"]
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 0 == checked
    assert 1 == len(problems)
    assert "Git LFS pointer" in problems[0]


def test_changed_numbers_miss(tmp_path):
    """Check that a payload that no longer matches its manifest is a miss.

    The manifest stores a digest of the entry's numbers. The test
    rewrites the payload with one vector entry moved by 1e-12, a change
    far too small to notice in a plot but enough to change the digest,
    and then with the file cut in half. Both must be misses with a clear
    reason and must be reported by verify_store, never a traceback: the
    store must not serve numbers that differ from what was certified.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # A tiny change to one array element should fail the exact file check.
    # This is a storage test, so the scientific tolerance does not apply.
    context, setting, points, vectors, precision, mask, key, name = _saved_toy(tmp_path)
    changed = vectors.copy()
    changed[0, 0] += 1.e-12
    store.save_npz_deterministic(
        path=tmp_path / "Cocoa" / "store" / name,
        arrays={
            "vectors": changed,
            "mask": mask,
            "precision_sha256": np.array(store.precision_digest(precision=precision)),
            "key_sha256": np.array(key["key_sha256"]),
        },
    )
    again = _key(
        context=context,
        setting=setting,
        points=points,
    )
    assert store.lookup(context=context, key=again) is None
    assert "differ from the manifest digest" in again["reason"]
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 0 == checked
    assert 1 == len(problems)
    # a truncated file is a miss for lookup and a listed problem for
    # verify_store, never a traceback
    whole = (tmp_path / "Cocoa" / "store" / name).read_bytes()
    (tmp_path / "Cocoa" / "store" / name).write_bytes(whole[: len(whole) // 2])
    again = _key(
        context=context,
        setting=setting,
        points=points,
    )
    assert store.lookup(context=context, key=again) is None
    assert "cannot be read" in again["reason"]
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 0 == checked
    assert 1 == len(problems)
    assert "cannot be read" in problems[0]


def test_atomic_write_keeps_other_entries(tmp_path):
    """Check that save() is atomic and local to its own key.

    Entries are written through temporary files that are renamed into
    place, so an interrupted save never leaves a half-written payload
    that a later run could read. The test saves two entries, overwrites
    the first with new numbers, and checks: no *.tmp leftovers, exactly
    two payload files and two manifest lines, the overwritten key serves
    the new numbers, and verify_store finds the whole store healthy.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # An atomic rename replaces a file in one operation after a temporary
    # file is complete. This test checks the finished files and the index.
    # It does not simulate a crash during the rename.
    context = _context(tmp_path)
    (
        setting,
        points,
        vectors,
        precision,
        mask,
    ) = _toy(tmp_path)
    first = _key(
        context=context,
        setting=setting,
        points=points,
    )
    second = _key(
        context=context,
        setting=setting,
        points=points,
        name='toy/lsst.combo/finer',
    )
    store.save(
        context=context,
        key=first,
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    store.save(
        context=context,
        key=second,
        vectors=2 * vectors,
        precision=precision,
        mask=mask,
    )
    # Replace the first calculation. The second must remain readable and
    # the directory should contain exactly two completed archives.
    store.save(
        context=context,
        key=first,
        vectors=3 * vectors,
        precision=precision,
        mask=mask,
    )
    folder = tmp_path / "Cocoa" / "store"
    leftovers = sorted(folder.glob("*.tmp"))
    assert [] == leftovers
    manifest = store.read_manifest(path=folder)
    assert {first["key_sha256"], second["key_sha256"]} == set(manifest["entries"])
    assert 2 == len(list(folder.glob("*.npz")))
    entry = store.lookup(
        context=_context(tmp_path),
        key=_key(
            context=context,
            setting=setting,
            points=points,
        ),
    )
    np.testing.assert_array_equal(entry["vectors"], 3 * vectors)
    checked, problems = store.verify_store(path=folder)
    assert 2 == checked
    assert [] == problems


def test_check_entry_refuses_other_data(tmp_path):
    """Check that check_entry ties a reused entry to the run's own survey data.

    A stored Delta chi^2 target only makes sense with the precision it
    was scored with. The test changes one precision element, one mask
    entry, and the expected point count in turn; each must raise a
    ValueError naming the mismatch. Without this, a run whose survey
    data changed (a new covariance or mask) would quietly reuse vectors
    scored for the old data.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Matching parameter points are insufficient if different data bins contribute.
    context, setting, points, vectors, precision, mask, key, name = _saved_toy(tmp_path)
    entry = store.lookup(
        context=context,
        key=_key(
            context=context,
            setting=setting,
            points=points,
        ),
    )
    other_precision = precision.copy()
    other_precision[0, 0] = 1.5
    with pytest.raises(ValueError, match="precision digest"):
        store.check_entry(
            entry=entry,
            precision=other_precision,
            mask=mask,
            count=3,
        )
    other_mask = mask.copy()
    other_mask[0] = 0
    with pytest.raises(ValueError, match="mask"):
        store.check_entry(
            entry=entry,
            precision=precision,
            mask=other_mask,
            count=3,
        )
    with pytest.raises(ValueError, match="shape"):
        store.check_entry(
            entry=entry,
            precision=precision,
            mask=mask,
            count=2,
        )


def test_paths_do_not_enter_the_key(tmp_path):
    """Check that machine paths never enter the key.

    A resolved setting carries absolute paths (here the likelihood's
    data path). The store rewrites the Cocoa root as the $ROOTDIR
    placeholder before hashing, so the same physics in two different
    checkouts produces the same key. Otherwise every user and every
    cluster would rebuild every committed reference.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Two copies of the same survey may live under different installation paths.
    (
        setting,
        points,
        _,
        _,
        _,
    ) = _toy(tmp_path)
    here = _context(tmp_path)
    there = store.make_context(
        path=tmp_path / "elsewhere" / "store",
        cocoa_root=tmp_path / "elsewhere" / "Cocoa",
        sources_sha256=SOURCES,
        producer="projects/toy/tests/data_vector/toy.py",
    )
    moved = json.loads(json.dumps(setting))
    moved["likelihood"]["path"] = str(
        tmp_path / "elsewhere" / "Cocoa" / "external_modules" / "data" / "toy")
    first = _key(
        context=here,
        setting=setting,
        points=points,
    )
    second = _key(
        context=there,
        setting=moved,
        points=points,
    )
    assert first["setting"]["likelihood"]["path"].startswith(store.COCOA_PLACEHOLDER)
    assert first["key_sha256"] == second["key_sha256"]


class _RowEvaluator:
    """A stand-in for the expensive per-row model evaluation.

    In a real run the row evaluator calls CosmoLike to compute one data
    vector row again for the row check. This stand-in returns the stored
    row plus a constant offset and records every row index it is asked
    for, so a test can prove both which row was checked and that no row
    was computed when none should be. Offset 0 reproduces the stored
    numbers exactly (a passing check); a nonzero offset imitates changed
    computation sources (a failing check when the offset is large).
    Masked entries stay zero, as in a CosmoLike masked vector.
    """

    def __init__(
        self,
        vectors,  # float64 array (n_points, n_data), the stored rows
        offset=0.0,  # value added to each nonzero entry
    ):
        """Keep the stored vectors and the chosen perturbation for this test.

        Arguments:
          vectors = reference array indexed by point and data bin.
          offset  = perturbation added to each nonzero vector element.
        """
        self.vectors = vectors
        self.offset = offset
        self.rows = []

    def __call__(
        self,
        row,  # row index asked for
    ):
        """Record the request and perturb a copy of the retained data.

        Arguments:
          row = zero-based index of a stored parameter point.
        """
        self.rows.append(row)
        fresh = self.vectors[row].copy()
        # Leave all zeros alone. This keeps masked entries zero but also
        # leaves genuine zeros in retained bins unchanged, as in toy row 0.
        fresh[0.0 != fresh] += self.offset
        return fresh


def _old_key(
    key,  # reference_key() result
):
    """Return the key digest an older store layout would have filed this under.

    The key digest once combined the name, setting and points digests
    with the identity digest (source code and physics together).
    This helper rebuilds that older
    digest, so tests can write an entry the way an existing store on disk
    holds it and prove that today's lookup still finds it by comparing
    the key parts themselves.

    Arguments:
      key = current lookup fields of the saved prediction.
    """
    # Construct the key used by the older index so the compatibility path is tested.
    old = dict(key)
    old["key_sha256"] = store.canonical_digest(value={
        "name": key["name"],
        "setting_sha256": key["setting_sha256"],
        "points_sha256": key["points_sha256"],
        "identity_sha256": key["identity_sha256"],
    })
    return old


def test_same_sources_reuse_without_evaluation(tmp_path):
    """Check that matching sources skip the row check completely.

    An entry computed with today's computation sources is trusted as is:
    lookup returns it with check_pending False, check_stored_row asks
    the evaluator for no row at all, and no checks.json appears. This is
    the common fast path of an unchanged checkout; an unnecessary row
    evaluation here would cost one model call per reference per run.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # A repeated lookup must leave the evaluator’s list of requested rows empty.
    context, setting, points, vectors, precision, mask, key, name = _saved_toy(tmp_path)
    later = _context(tmp_path)
    again = _key(
        context=later,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=later,
        key=again,
        check=True,
    )
    assert entry is not None
    assert not entry["check_pending"]
    evaluator = _RowEvaluator(vectors=vectors)
    assert store.check_stored_row(
        context=later,
        key=again,
        entry=entry,
        precision=precision,
        evaluate_row=evaluator,
    )
    assert [] == evaluator.rows
    assert not (tmp_path / "Cocoa" / "store" / store.CHECKS_NAME).exists()


def test_other_sources_check_one_row(tmp_path):
    """Check the pending-entry path: one row computed, the pass recorded.

    Changed computation sources keep the same key (sources are not a key
    part) but make the entry pending. The test checks the whole
    sequence: lookup says one row will be checked and lists nothing as
    reused yet; check_stored_row evaluates exactly row 2, the toy row
    with the largest signal v^T C^-1 v; a tiny offset (1e-9) passes
    below CHECK_LIMIT; the pass lands in checks.json with the sources
    digest, the checked row, its Delta chi^2 and the payload digest; and
    the next run with the same sources reuses the entry with no
    evaluation at all.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Keep the inputs fixed and change only the code identifier.
    # Row 2 has the largest weighted signal and serves as the independent check.
    context, setting, points, vectors, precision, mask, key, name = _saved_toy(tmp_path)

    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(
        context=changed,
        setting=setting,
        points=points,
    )
    assert again["key_sha256"] == key["key_sha256"]
    assert again["identity_sha256"] != key["identity_sha256"]
    entry = store.lookup(
        context=changed,
        key=again,
        check=True,
    )
    assert entry["check_pending"]
    assert "one row is checked" in again["reason"]
    # nothing is listed as reused before the check passes
    assert [] == changed["used"]
    evaluator = _RowEvaluator(vectors=vectors, offset=1.e-9)
    assert store.check_stored_row(
        context=changed,
        key=again,
        entry=entry,
        precision=precision,
        evaluate_row=evaluator,
    )
    # row 2 has the largest signal v^T C^-1 v of the toy rows
    assert [2] == evaluator.rows
    assert "reused" == changed["used"][-1]["status"]
    checks = store.read_checks(path=tmp_path / "Cocoa" / "store")
    record = checks[key["key_sha256"]]
    assert OTHER_SOURCES == record["computation_sources_sha256"]
    assert entry["payload_sha256"] == record["payload_sha256"]
    assert 2 == record["row"]
    assert record["delta_chi2"] < store.CHECK_LIMIT

    # the next lookup with the same sources needs no evaluation
    next_run = _context(tmp_path, sources=OTHER_SOURCES)
    third = _key(
        context=next_run,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=next_run,
        key=third,
        check=True,
    )
    assert not entry["check_pending"]
    assert "passed its check" in third["reason"]
    evaluator = _RowEvaluator(vectors=vectors)
    assert store.check_stored_row(
        context=next_run,
        key=third,
        entry=entry,
        precision=precision,
        evaluate_row=evaluator,
    )
    assert [] == evaluator.rows


def test_failing_row_recomputes(tmp_path):
    """Check the failing row check and what later lookups prefer.

    An offset of 0.01 pushes the recomputed row past CHECK_LIMIT, so the
    check fails: a miss with a "computed again" reason, no pass record,
    and the caller recomputes and saves the reference under the same
    key. Afterwards two entries share the key parts; a lookup with the
    new sources must serve the entry of those sources directly, and a
    lookup with a third, unseen sources digest must pick the newest
    write and mark it pending for its own row check.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # The deliberate offset is too large to accept the old vectors.
    context = _context(tmp_path)
    (
        setting,
        points,
        vectors,
        precision,
        mask,
    ) = _toy(tmp_path)
    key = _key(
        context=context,
        setting=setting,
        points=points,
    )
    store.save(
        context=context,
        key=_old_key(key),
        vectors=vectors,
        precision=precision,
        mask=mask,
    )

    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(
        context=changed,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=changed,
        key=again,
        check=True,
    )
    evaluator = _RowEvaluator(vectors=vectors, offset=0.01)
    assert not store.check_stored_row(
        context=changed,
        key=again,
        entry=entry,
        precision=precision,
        evaluate_row=evaluator,
    )
    assert 1 == len(evaluator.rows)
    assert "computed again" in again["reason"]
    assert not (tmp_path / "Cocoa" / "store" / store.CHECKS_NAME).exists()
    # the caller's miss path: the whole reference computed and saved
    store.save(
        context=changed,
        key=again,
        vectors=2 * vectors,
        precision=precision,
        mask=mask,
    )
    assert "recomputed" == changed["used"][-1]["status"]
    # both entries match the key parts; the one of today's sources wins
    entry = store.lookup(
        context=_context(tmp_path, sources=OTHER_SOURCES),
        key=_key(
            context=changed,
            setting=setting,
            points=points,
        ),
        check=True,
    )
    assert not entry["check_pending"]
    np.testing.assert_array_equal(entry["vectors"], 2 * vectors)
    # with a third sources digest neither entry is current; the entry
    # filed under the new key digest (the newest write) is checked
    third = _context(tmp_path, sources="4" * 64)
    entry = store.lookup(
        context=third,
        key=_key(
            context=third,
            setting=setting,
            points=points,
        ),
        check=True,
    )
    assert entry["check_pending"]
    assert key["key_sha256"] == entry["manifest_key"]


def test_pending_entry_without_check_misses(tmp_path):
    """Check that a caller without a row evaluator never reuses a pending entry.

    Some steps call lookup with check=False because they cannot compute
    a row (no model is loaded). For them an entry of other sources must
    be a plain miss with a reason saying the step runs no row check:
    reusing unverified numbers would be a silent gamble, and pretending
    the check passed would be worse.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # A pending entry needs a calculation. A caller unable to do it must miss.
    context, setting, points, vectors, precision, mask, key, name = _saved_toy(tmp_path)
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(
        context=changed,
        setting=setting,
        points=points,
    )
    assert store.lookup(context=changed, key=again) is None
    assert "runs no row check" in again["reason"]


def test_precision_roundoff_and_changed_correlations(tmp_path):
    """Reuse a rounded inversion, then change only a cross-bin weight."""
    context, setting, points, vectors, matrix, mask, key, name = _saved_toy(tmp_path)
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(
        context=changed,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=changed,
        key=again,
        check=True,
    )
    rounded = matrix * (1. + 1.e-13)
    assert store.check_stored_row(
        context=changed,
        key=again,
        entry=entry,
        precision=rounded,
        evaluate_row=_RowEvaluator(vectors=vectors, offset=0.),
    )
    store.check_entry(
        entry=entry,
        precision=rounded,
        mask=mask,
        count=len(points),
    )
    other = matrix.copy()
    other[0, 1] = other[1, 0] = 0.05
    assert not store.same_precision(entry=entry, precision=other)
    assert not store.same_precision(entry=entry, precision=rounded[:, 0])
    assert not store.same_precision(entry=entry, precision=rounded[:, :-1])
    for bad in (np.ones(1), np.full(len(matrix), np.nan)):
        invalid = dict(entry, precision_probe=bad)
        assert not store.same_precision(entry=invalid, precision=rounded)
    legacy = {"precision_sha256": entry["precision_sha256"]}
    assert store.same_precision(entry=legacy, precision=matrix)
    assert not store.same_precision(entry=legacy, precision=rounded)


def test_other_precision_misses(tmp_path):
    """Check that a pending entry is never row-checked with another precision.

    The row check compares Delta chi^2 computed with the precision the
    entry was stored with. If the run's precision differs (changed
    survey data), the comparison would mix two different metrics, so
    check_stored_row must decline without evaluating any row and report
    a miss whose reason names the other precision. This is a normal
    recompute condition, not an error.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Changing the metric changes which differences count toward the score.
    context, setting, points, vectors, precision, mask, key, name = _saved_toy(tmp_path)
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(
        context=changed,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=changed,
        key=again,
        check=True,
    )
    other_precision = precision.copy()
    other_precision[0, 0] = 1.5
    evaluator = _RowEvaluator(vectors=vectors)
    assert not store.check_stored_row(
        context=changed,
        key=again,
        entry=entry,
        precision=other_precision,
        evaluate_row=evaluator,
    )
    assert [] == evaluator.rows
    assert "another precision" in again["reason"]


def test_old_manifest_entry(tmp_path):
    """Check that entries of the older store layout are still served.

    Committed stores on disk hold entries filed under the older key
    digest (the one that included the sources digest). Lookup must find
    them by comparing the key parts: with the same sources they are
    reused at once, with other sources they go through the ordinary row
    check, and verify_store counts them as healthy. Breaking this would
    discard every committed reference at once.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Rebuild the older index format while keeping the actual predictions fixed.
    context = _context(tmp_path)
    (
        setting,
        points,
        vectors,
        precision,
        mask,
    ) = _toy(tmp_path)
    key = _key(
        context=context,
        setting=setting,
        points=points,
    )
    old = _old_key(key)
    assert old["key_sha256"] != key["key_sha256"]
    store.save(
        context=context,
        key=old,
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    # the same sources: reused at once
    entry = store.lookup(
        context=_context(tmp_path),
        key=_key(
            context=context,
            setting=setting,
            points=points,
        ),
    )
    assert entry is not None
    assert not entry["check_pending"]
    assert old["key_sha256"] == entry["manifest_key"]
    # other sources: the row check decides
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(
        context=changed,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=changed,
        key=again,
        check=True,
    )
    assert entry["check_pending"]
    assert store.check_stored_row(
        context=changed,
        key=again,
        entry=entry,
        precision=precision,
        evaluate_row=_RowEvaluator(vectors=vectors),
    )
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 1 == checked
    assert [] == problems


def test_run_folder_writes_only_its_copy(tmp_path):
    """Check that a test run never writes into the committed store.

    A test run (COCOA_TEST_RUN) gets its own store beside the committed
    one; lookup searches the run's store first and the committed one
    second. The test proves three things: a row-check pass lands in the
    run's checks.json while every committed byte stays identical; a rank
    other than zero (write=False) decides the same check without
    creating any store at all, because only rank zero may write; and
    publish_store copies the run's check record into the committed store
    at the end. Without this separation, parallel ranks and unpublished
    runs would race on the committed files.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Treat the committed store as read-only and let this job own a separate copy.
    context = _context(tmp_path)
    (
        setting,
        points,
        vectors,
        precision,
        mask,
    ) = _toy(tmp_path)
    key = _key(
        context=context,
        setting=setting,
        points=points,
    )
    store.save(
        context=context,
        key=key,
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    committed = tmp_path / "Cocoa" / "store"
    before = {}
    for path in sorted(committed.iterdir()):
        before[path.name] = path.read_bytes()

    run_store = tmp_path / "run" / "store"
    run = store.make_context(
        path=run_store,
        cocoa_root=tmp_path / "Cocoa",
        sources_sha256=OTHER_SOURCES,
        producer="projects/toy/tests/data_vector/toy.py",
        committed=committed,
    )
    again = _key(
        context=run,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=run,
        key=again,
        check=True,
    )
    assert entry["check_pending"]
    assert committed == entry["store"]
    assert store.check_stored_row(
        context=run,
        key=again,
        entry=entry,
        precision=precision,
        evaluate_row=_RowEvaluator(vectors=vectors),
    )
    after = {}
    for path in sorted(committed.iterdir()):
        after[path.name] = path.read_bytes()
    assert before == after
    assert key["key_sha256"] in store.read_checks(path=run_store)
    # the run's next lookup reads its own record
    second = _key(
        context=run,
        setting=setting,
        points=points,
    )
    assert not store.lookup(
        context=run,
        key=second,
        check=True,
    )["check_pending"]
    # write=False (an MPI rank other than 0) decides without a record
    quiet_store = tmp_path / "quiet" / "store"
    quiet = store.make_context(
        path=quiet_store,
        cocoa_root=tmp_path / "Cocoa",
        sources_sha256=OTHER_SOURCES,
        producer="projects/toy/tests/data_vector/toy.py",
        committed=committed,
    )
    third = _key(
        context=quiet,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=quiet,
        key=third,
        check=True,
    )
    assert store.check_stored_row(
        context=quiet,
        key=third,
        entry=entry,
        precision=precision,
        evaluate_row=_RowEvaluator(vectors=vectors),
        write=False,
    )
    assert not quiet_store.exists()
    # publishing copies the record into the committed store
    written = store.publish_store(run_store=run_store, committed=committed)
    assert [str(committed / store.CHECKS_NAME)] == written
    assert key["key_sha256"] in store.read_checks(path=committed)


def test_check_row_index_ties():
    """Check the choice of the row the row check recomputes.

    For the same fractional change e in each prediction v, the squared
    distance is e^2 times v^T C^-1 v. The row with the largest weighted
    signal therefore gives the largest distance for this kind of change.
    Masked entries have zero weight. An exact tie must take the
    lowest index, so the choice is deterministic across runs. The toy
    signals are 1, 2, 1.5 and 2: rows 1 and 3 tie and row 1 wins.
    """
    # A tie must pick the same row on every rank, regardless of work assignment.
    precision = np.diag([1.0, 2.0, 0.0])
    vectors = np.array([
        [1.0, 0.0, 5.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.5, 9.0],
        [0.0, 1.0, 0.0],
    ])
    # signals: 1, 2, 1.5, 2 (the masked third entry does not count)
    assert 1 == store.check_row_index(vectors=vectors, precision=precision)


def test_pass_belongs_to_its_numbers(tmp_path):
    """Check that a recorded pass is bound to the exact numbers it checked.

    The sequence imitates two checkouts taking turns: sources S1 pass
    the row check against the original numbers; sources S2 fail it and
    save new numbers under the same key. When S1 returns, its old pass
    must not cover the new numbers, the entry is pending again and one
    row is evaluated against the new payload. Finally, a check record
    whose payload digest is removed must count as no pass at all. The
    binding through payload_sha256 is what prevents a pass from leaking
    onto numbers it never saw.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # A recorded pass authenticates specific numbers. Replacing them must
    # invalidate that pass even if the input key has not changed.
    (
        setting,
        points,
        vectors,
        precision,
        mask,
    ) = _toy(tmp_path)
    first_sources = "5" * 64
    second_sources = "6" * 64
    context = _context(tmp_path)
    store.save(
        context=context,
        key=_key(
            context=context,
            setting=setting,
            points=points,
        ),
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    # sources S1: the row agrees, the pass is recorded
    first = _context(tmp_path, sources=first_sources)
    key = _key(
        context=first,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=first,
        key=key,
        check=True,
    )
    assert store.check_stored_row(
        context=first,
        key=key,
        entry=entry,
        precision=precision,
        evaluate_row=_RowEvaluator(vectors=vectors),
    )
    # sources S2: the row differs; the miss path saves other numbers
    # under the same key
    second = _context(tmp_path, sources=second_sources)
    key = _key(
        context=second,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=second,
        key=key,
        check=True,
    )
    assert not store.check_stored_row(
        context=second,
        key=key,
        entry=entry,
        precision=precision,
        evaluate_row=_RowEvaluator(
            vectors=vectors,
            offset=0.01,
        ),
    )
    store.save(
        context=second,
        key=key,
        vectors=2 * vectors,
        precision=precision,
        mask=mask,
    )
    # sources S1 again: the S1 pass checked the old numbers only
    again = _context(tmp_path, sources=first_sources)
    key = _key(
        context=again,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=again,
        key=key,
        check=True,
    )
    np.testing.assert_array_equal(entry["vectors"], 2 * vectors)
    assert entry["check_pending"]
    assert store.lookup(
        context=again,
        key=_key(
            context=again,
            setting=setting,
            points=points,
        ),
    ) is None
    evaluator = _RowEvaluator(vectors=2 * vectors)
    assert store.check_stored_row(
        context=again,
        key=key,
        entry=entry,
        precision=precision,
        evaluate_row=evaluator,
    )
    assert 1 == len(evaluator.rows)
    # a record without the payload digest is no pass
    folder = tmp_path / "Cocoa" / "store"
    checks = store.read_checks(path=folder)
    del checks[key["key_sha256"]]["payload_sha256"]
    (folder / store.CHECKS_NAME).write_text(json.dumps(checks))
    later = _context(tmp_path, sources=first_sources)
    assert store.lookup(
        context=later,
        key=_key(
            context=later,
            setting=setting,
            points=points,
        ),
        check=True,
    )["check_pending"]


def test_damaged_checks_file_rechecks(tmp_path):
    """Recompute the check row if its saved pass cannot be read.

    checks.json is an optimization: it only remembers passed row checks.
    The test truncates it mid-file and then replaces it with valid JSON
    of the wrong shape; in both cases the store must treat the records
    as absent (the entry becomes pending and is rechecked) instead of
    raising. Losing the optimization costs one row evaluation; crashing
    would stop a whole run over a cache file.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # First record a successful check, then damage only the file of prior checks.
    context = _context(tmp_path)
    (
        setting,
        points,
        vectors,
        precision,
        mask,
    ) = _toy(tmp_path)
    store.save(
        context=context,
        key=_key(
            context=context,
            setting=setting,
            points=points,
        ),
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    key = _key(
        context=changed,
        setting=setting,
        points=points,
    )
    entry = store.lookup(
        context=changed,
        key=key,
        check=True,
    )
    assert store.check_stored_row(
        context=changed,
        key=key,
        entry=entry,
        precision=precision,
        evaluate_row=_RowEvaluator(vectors=vectors),
    )
    checks_path = tmp_path / "Cocoa" / "store" / store.CHECKS_NAME
    whole = checks_path.read_text()
    # Keep just the first half, as if a write stopped partway through.
    checks_path.write_text(whole[: len(whole) // 2])
    later = _context(tmp_path, sources=OTHER_SOURCES)
    entry = store.lookup(
        context=later,
        key=_key(
            context=later,
            setting=setting,
            points=points,
        ),
        check=True,
    )
    assert entry["check_pending"]
    # This time the JSON is complete but a list cannot index checks by key.
    checks_path.write_text("[1, 2]")
    assert {} == store.read_checks(path=tmp_path / "Cocoa" / "store")


def test_reuse_rows_of_replaced_sample(tmp_path):
    """Check that reuse_rows recovers the still-valid rows of a changed sample.

    When one point of a sample is replaced, the other points' expensive
    rows are still correct. reuse_rows must map them from the old order
    to the new one (here old rows 0 and 2 land at new positions 2 and 0)
    and leave the new point to be computed. For an entry of other
    sources the same pending rule applies as everywhere else: without a
    row evaluator the reuse is refused, and with one it happens after a
    passing check.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # The middle cosmology will change. Keep the other two identifiable by value.
    context = _context(tmp_path)
    (
        setting,
        points,
        vectors,
        precision,
        mask,
    ) = _toy(tmp_path)
    store.save(
        context=context,
        key=_key(
            context=context,
            setting=setting,
            points=points,
        ),
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    # row 1 replaced: rows 0 and 2 are reused, in the new order
    new_points = [points[2], {"omegam": 0.33, "As_1e9": 1.9}, points[0]]
    later = _context(tmp_path)
    reused = store.reuse_rows(
        context=later,
        old_key=_key(
            context=later,
            setting=setting,
            points=points,
        ),
        old_points=points,
        new_points=new_points,
    )
    assert sorted(reused["rows"]) == [0, 2]
    assert store.same_precision(entry=reused, precision=precision * (1. + 1.e-13))
    np.testing.assert_array_equal(reused["rows"][0], vectors[2])
    np.testing.assert_array_equal(reused["rows"][2], vectors[0])
    # computed with other sources: a miss without a row check, reused after one
    other = _context(tmp_path, sources=OTHER_SOURCES)
    assert store.reuse_rows(
        context=other,
        old_key=_key(
            context=other,
            setting=setting,
            points=points,
        ),
        old_points=points,
        new_points=new_points,
    ) is None
    checked = store.reuse_rows(
        context=other,
        old_key=_key(
            context=other,
            setting=setting,
            points=points,
        ),
        old_points=points,
        new_points=new_points,
        precision=precision,
        evaluate_row=_RowEvaluator(vectors=vectors),
    )
    assert sorted(checked["rows"]) == [0, 2]


@pytest.mark.parametrize("source", [
    "cosmolike/halo_cluster.c",
    "cosmolike/cluster_data_vector/selection.c",
    "cosmolike/cmb_data_vector/cosmo2D_cmb.c",
    "cosmolike/cmb_data_vector/selection.cpp",
])
def test_optical_replay_refuses_a_linked_module(tmp_path, source):
    """A build may only ignore sources for modules that it does not link."""
    class Optical(W0waAccuracyCore):
        PROJECT = tmp_path
        CLUSTER_FREE_BUILD = True
        CMB_FREE_BUILD = True

    recipe = tmp_path / "interface/MakefileCosmolike"
    recipe.parent.mkdir()
    recipe.write_text(f"CSOURCES += {source}\n")
    module = "CMB" if "cmb" in source else "CLUSTER"
    with pytest.raises(ValueError, match=f"Remove {module}_FREE_BUILD"):
        Optical().provenance(
            probe="shear",
            info={},
            ladder=[],
            finer=None,
        )


@pytest.mark.parametrize("module", ["cluster", "cmb"])
def test_w0wa_sources_are_build_specific(module):
    """A module edit invalidates only builds that can use those kernels."""
    core = "external_modules/code/cosmolike_core/cosmolike/"

    class Survey(W0waAccuracyCore):
        COMPUTATION_ROOTS = ("projects/survey/", "external_modules/code/")
        THREE_POINT_ROOT = core + "3pcf/"

    class Optical(Survey):
        CLUSTER_FREE_BUILD = "cluster" == module
        CMB_FREE_BUILD = "cmb" == module

    saved = {"prior_physics_sha256": "model", "candidates": "base", "finer": "fine"}
    saved["files"] = {}
    for name in (f"cosmo2D_{module}.c", f"generic_interface_{module}.cpp",
                 f"generic_interface_{module}.hpp", f"structs_{module}.h"):
        saved["files"][core + name] = "old"
    current = dict(saved, files={})
    for path in saved["files"]:
        name = Path(path).name
        current["files"][core + f"{module}_data_vector/" + name] = "new"
    current["files"][core + f"{module}_data_vector/README.md"] = "guide"
    assert Survey().computation_identity(saved) != Survey().computation_identity(current)

    identity = Optical().computation_identity
    assert identity(saved) == identity(current)
    assert "old" == saved["files"][core + f"structs_{module}.h"]
    for path in (core + "cosmo2D.c", core + "structs.h",
                 core + "covariances/cluster_cov.c",
                 core + f"{module}_data_vector_extra/halo_cluster.c",
                 "projects/survey/interface/MakefileCosmolike",
                 "projects/survey/likelihood/source_cluster.cpp"):
        changed = dict(current, files=dict(current["files"]))
        changed["files"][path] = "new"
        assert identity(saved) != identity(changed), path


def test_w0wa_reuse_all_rows(tmp_path):
    """A new ordering of the same cosmologies must reuse the correct rows.

    The saved vectors need a live inverse covariance and mask to interpret
    their differences. A complete match supplies every vector, so there is
    no newly evaluated row from which to recover those two arrays.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """

    # The subclass refuses any new evaluation, so the test fails if a fully
    # reusable bank schedules even one expensive calculation.
    class Study(W0waAccuracyCore):
        """Use the toy physics signature and reject unexpected model calls."""

        def provenance_support(
            self,
            probe,  # survey observable
        ):
            """Match the physics signature used by the test store.

            Arguments:
              probe = survey observable being checked.
            """
            return "2" * 64

        def evaluate_all(
            self,
            jobs,  # new model requests
            mpi_comm=None,  # optional MPI communicator
        ):
            """A complete match must not schedule new model evaluations.

            Arguments:
              jobs     = reference evaluations requested by the reader.
              mpi_comm = MPI communicator or None for a single process.
            """
            assert not jobs, "No new reference rows should be requested"
            return []

    (
        setting,
        points,
        vectors,
        precision,
        mask,
    ) = _toy(tmp_path)
    context = _context(tmp_path)
    key = _key(
        context=context,
        setting=setting,
        points=points,
        name="test_w0wa_accuracy/shear/toy/broad_finer",
    )
    store.save(
        context=context,
        key=key,
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    study = Study()
    # Reverse the request while leaving the stored file alone. A reader
    # that simply copies the file would return row zero for the last point.
    reversed_points = list(reversed(points))
    lookup_context = _context(tmp_path)

    def reuse(
        current_precision,  # live inverse covariance
        current_mask,  # one flag per retained or discarded observation
    ):
        """Request the same three cosmologies with a specified data selection.

        Arguments:
          current_precision = masked inverse covariance for this calculation.
          current_mask      = one flag per data bin, with zero for an excluded bin.
        """
        anchor = {"precision": current_precision, "mask": current_mask}
        return study.reused_reference(
            probe="shear",
            like="toy",
            label="broad_finer",
            setting=setting,
            rows=reversed_points,
            old_rows=points,
            store=lookup_context,
            work=tmp_path,
            anchor=anchor,
        )

    result = reuse(current_precision=precision, current_mask=mask)
    np.testing.assert_array_equal(result["vectors"], np.flip(vectors, axis=0))
    np.testing.assert_array_equal(result["mask"], mask)
    np.testing.assert_array_equal(result["precision"], precision)

    # Keep the point list unchanged and invalidate one data input at a time.
    with pytest.raises(ValueError, match="other data"):
        reuse(current_precision=2 * precision, current_mask=mask)
    with pytest.raises(ValueError, match="other data"):
        reuse(current_precision=precision, current_mask=1 - mask)


def test_postprocessing_reuse_requires_matching_row_order(tmp_path):
    """A score at row i belongs to the cosmology originally measured at i.

    Matching the numerical settings alone cannot detect swapped points.
    The old table has a separate ordered digest for each sample. Changing
    either digest must stop the reuse before any score can be assigned.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """

    # Give the two prior points different scores so reversing their order matters.
    # The saved table used five threads per process. Keep that fixed
    # so rejection can only come from a changed sample.
    environment = {"OMP_NUM_THREADS": "5"}
    digest = W0waAccuracyCore().canonical
    focused = digest([{"x": 1}])
    broad = [{"x": 2}, {"x": 3}]
    path = tmp_path / "table1_postprocessing.txt"
    path.write_text(
        "# setting sha256 (canonical JSON): selected\n"
        "# finer reference setting sha256 (canonical JSON): finer\n"
        f"# broad points: prior.txt, rows sha256 {digest(broad)}\n"
        f"# focused points: focused.txt, rows sha256 {focused}\n"
        "# times (report only, 5 OpenMP threads)\n"
        "focused 0 0.01 1 2\nbroad 0 0.02 3 4\nbroad 1 0.03 5 6\n"
    )
    def read_rows(
        focused_digest,  # signature of the requested focused sample
        old_points,  # positions that identify the saved broad scores
    ):
        """Run the same reader with different input orderings.

        Arguments:
          focused_digest = fingerprint of the ordered focused sample.
          old_points     = ordered broad points that produced the table.
        """
        return old_record_rows(
            path=path,
            setting_sha="selected",
            finer_sha="finer",
            focused_sha=focused_digest,
            broad_sha=digest(old_points),
            environment=environment,
        )

    scores = read_rows(focused_digest=focused, old_points=broad)
    assert scores["broad", 0] == (0.02, 3., 4.)
    with pytest.raises(ValueError, match="other broad points"):
        read_rows(focused_digest=focused, old_points=broad[::-1])
    with pytest.raises(ValueError, match="other focused points"):
        read_rows(focused_digest=digest(broad), old_points=broad)


def test_fresh_w0wa_run_never_reads_standalone_or_published_results(tmp_path):
    """An active job must read its own measurements and thread checks.

    Standalone plots may use published records when no local run exists.
    An active job with a missing file must repeat the measurement instead
    of silently substituting results from a different computation.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """

    # Put an apparently valid result in each fallback location, then start
    # a job whose own directory contains no measurement.
    probe = "shear"
    study = W0waAccuracyDriver()
    study.PUBLISHED = tmp_path / "published"
    study.OUTPUT = tmp_path / "chains/test_w0wa_accuracy"
    standalone = {}
    for root in (study.PUBLISHED, study.OUTPUT):
        (root / probe).mkdir(parents=True)
        (root / probe / "results.json").touch()
        assert study.records_for(
            probe=probe,
            filename="results.json",
            environment=standalone,
        ) == root
    # Once the launcher names a new run, neither fallback is permitted.
    job = {"COCOA_TEST_RUN": str(tmp_path / "fresh")}
    study.OUTPUT = tmp_path / "fresh/tests/data_vector/w0wa_accuracy"
    for filename in ("results.json", "preflight/runtime_preflight.json"):
        assert study.records_for(
            probe=probe,
            filename=filename,
            environment=job,
        ) == study.OUTPUT


def test_w0wa_post_ladder_preserves_sampler_and_measures_raised_rung(tmp_path):
    """A broad MCMC prediction cannot supply the raised angular post score."""
    class Study(W0waAccuracyDriver):
        LIMIT = 0.2

        def evaluate_all_rows(self, jobs, mpi_comm):
            assert len(jobs) == 1
            assert jobs[0]["target"].name.startswith("post_l3_")
            assert jobs[0]["setting"] == dict(post)["camb2"]
            return [{"distance": np.array([0.1]), "costs": np.array([[1., 2.]])}]

        def distances(self, result, reference):
            return result["distance"]

    study = Study()
    ladder = [
        ("base", {"camb": {"lAccuracyBoost": 1.0}}),
        ("camb2", {"camb": {"lAccuracyBoost": 2.0}}),
        ("mcmc_high", {"likelihood": {"lmax": 200000}, "camb": {"lAccuracyBoost": 2.0}}),
        ("high", {"likelihood": {"lmax": 200000}, "camb": {"lAccuracyBoost": 4.0}}),
    ]
    assert study.sampler_ladder(ladder, 1.) == ladder[:-1]
    assert study.sampler_ladder(ladder, 2.) == ladder[1:-1]
    runtime = dict(study.runtime_ladder(ladder))
    ordinary_post, _ = study.full_post_ladder(ladder, "base", mcmc_angular=1.)
    assert dict(ordinary_post)["high"]["camb"]["lAccuracyBoost"] == 3.
    assert runtime[study.post_trial_name(dict(ordinary_post)["high"])] == dict(ordinary_post)["high"]
    post, adjusted = study.full_post_ladder(ladder, "camb2", mcmc_angular=1.)
    assert [name for name, _ in post] == ["camb2", "mcmc_high"]
    assert adjusted == {"camb2", "mcmc_high", "high"}
    assert dict(ladder)["camb2"]["camb"]["lAccuracyBoost"] == 2.
    assert dict(post)["camb2"]["camb"]["lAccuracyBoost"] == 3.
    assert runtime[study.post_trial_name(dict(post)["camb2"])] == dict(post)["camb2"]
    scores = {}
    assert study.postprocessing(
        "shear", post, "camb2", {"broad": [{"x": 1}]}, None, scores, {}, tmp_path,
        prepared={"camb2_broad.npz": {"deferred_error": "unused sampler prediction"}},
        adjusted=adjusted,
    ) == ("camb2", "")
    np.testing.assert_array_equal(scores["camb2"], [0.1])
    selection = {"selected": "base", "selected_controls": dict(ladder)["base"],
                 "post": "base", "post_candidate_settings": dict(ordinary_post),
                 "post_controls": dict(ordinary_post)["base"]}
    assert study.checked_post_setting(ladder, selection, 1.) == dict(ordinary_post)["base"]
    for angular in (2.5, 3.):
        wrong = dict(selection, post_controls={"camb": {"lAccuracyBoost": angular}})
        with pytest.raises(ValueError, match="named trial"):
            study.checked_post_setting(ladder, wrong, 1.)
    with pytest.raises(ValueError, match="eligible candidate"):
        study.check_sampler_selection(ladder, selection, 2.)


# 2. Can a completed run supply these vectors?
#
# The previous run has a separate folder. Its log must say that the right
# step finished successfully. The current run then checks the arrays against
# its own data before copying them into its store.

PREVIOUS_SOURCES = "a" * 64


def _fixture(
    tmp_path,  # private directory supplied by pytest
    sources=PREVIOUS_SOURCES,  # code fingerprint
    recompute=False,  # request a new calculation
):
    """Build two sibling run folders with one genuine entry in the prior one.

    The old run is marked successful for the w0wa shear step and holds a
    saved store entry (two toy vectors, a precision with one masked
    row); the current run has an empty store pointing at the same
    committed location. Both contexts build the same key, so the current
    run should find the prior entry unless a test breaks one condition.

    Arguments:
      tmp_path  = private directory supplied by pytest.
      sources   = fingerprint of the code used by the new run.
      recompute = True forces a calculation even if a file matches.

    Returns:
      (current context, key, old run folder, old context, payload file
      name, vectors, precision, mask).
    """
    # Use separate folders so a failed lookup cannot accidentally read this run.
    cocoa = tmp_path / "Cocoa"
    runs = cocoa / "projects" / "lsst_y1" / "chains" / "data_vector_tests"
    old = runs / "01-old"
    current = runs / "02-current"
    old.mkdir(parents=True)
    current.mkdir()
    (old / "summary.txt").write_text(
        "stage\tstep\tstatus\tseconds\n"
        "6\tw0wa_run_shear\t0\t2\n")
    (old / "progress.txt").write_text(
        "w0wa_run_shear 0\nw0wa_run_shear 1\n")
    producer = "projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py"
    old_context = store.make_context(
        path=old / "tests" / store.STORE_SUBFOLDER,
        cocoa_root=cocoa,
        sources_sha256=PREVIOUS_SOURCES,
        producer=producer,
    )
    context = store.make_context(
        path=current / "tests" / store.STORE_SUBFOLDER,
        committed=cocoa / "projects" / "lsst_y1" / "tests" / store.STORE_SUBFOLDER,
        cocoa_root=cocoa,
        sources_sha256=sources,
        producer=producer,
        recompute=recompute,
    )
    points = [{"omega_m": 0.3}, {"omega_m": 0.31}]
    setting = {"likelihood": {"integration_accuracy": 7}}
    key = store.reference_key(
        context=context,
        name="test_w0wa_accuracy/shear/lsst_y1.cosmic_shear/high",
        setting=setting,
        points=points,
        physics_sha256="b" * 64,
    )
    old_key = store.reference_key(
        context=old_context,
        name=key["name"],
        setting=setting,
        points=points,
        physics_sha256="b" * 64,
    )
    precision = np.diag([2.0, 0.0, 3.0])
    mask = store.mask_from_precision(precision=precision)
    vectors = np.array([[1.0, 0.0, 2.0], [3.0, 0.0, 4.0]])
    file_name = store.save(
        context=old_context,
        key=old_key,
        vectors=vectors,
        precision=precision,
        mask=mask,
    )
    return context, key, old, old_context, file_name, vectors, precision, mask


def test_previous_run_hit_and_save(tmp_path):
    """Check that a later run verifies a prediction before copying it.

    The current run must find the prior entry with the exact vectors and
    a reason naming the prior folder, without listing it as used yet.
    save_previous_entry must then record one "reused" usage line, write
    the entry into the current store (a later lookup finds it locally),
    and leave every byte of the earlier run's manifest intact.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Looking up a file and accepting its numbers are separate operations.
    # Only the latter may add the file to the new run.
    (
        context,
        key,
        old,
        _,
        _,
        vectors,
        precision,
        mask,
    ) = _fixture(tmp_path)
    entry = store.previous_run_entry(
        context=context,
        key=key,
        step="w0wa_run_shear",
    )
    assert entry is not None
    np.testing.assert_array_equal(entry["vectors"], vectors)
    assert old.name in key["reason"]
    assert context["used"] == []
    old_manifest = (old / "tests" / store.STORE_SUBFOLDER / store.MANIFEST_NAME)
    before = old_manifest.read_bytes()
    store.save_previous_entry(
        context=context,
        key=key,
        entry=entry,
        precision=precision,
        mask=mask,
        count=2,
    )
    assert old_manifest.read_bytes() == before
    assert 1 == len(context["used"])
    assert "reused" == context["used"][0]["status"]
    assert context["used"][0]["reason"] == key["reason"]
    stored = store.lookup(context=context, key=dict(key))
    assert stored is not None
    np.testing.assert_array_equal(stored["vectors"], vectors)


@pytest.mark.parametrize("cause", [
    "failed_step", "unfinished_step", "wrong_step", "other_sources", "recompute",
    "wrong_key", "damaged_payload", "outside_file", "malformed_manifest",
])
def test_previous_run_misses(
    tmp_path,  # private directory supplied by pytest
    cause,  # reason a previous run is unsafe
):
    """Check every condition that must turn the cross-run lookup into a miss.

    Each parameter breaks one trust condition in the prior run: the step
    failed, never finished, or has another name; the current sources
    differ; recompute is forced; one key part changed; the payload bytes
    are damaged; the manifest points at a file outside the store (which
    must never be followed); or the manifest itself is not valid JSON.
    In every case the lookup must return None quietly and record no
    usage, a miss here is normal and the reference is simply
    recomputed.

    Arguments:
      tmp_path = private directory supplied by pytest.
      cause    = one deliberately invalid condition in the earlier run.
    """
    # Each parameter value breaks one requirement of the same successful run.
    (
        context,
        key,
        old,
        _,
        file_name,
        _,
        _,
        _,
    ) = _fixture(tmp_path)
    previous_store = old / "tests" / store.STORE_SUBFOLDER
    manifest_path = previous_store / store.MANIFEST_NAME
    if "failed_step" == cause:
        (old / "summary.txt").write_text("6\tw0wa_run_shear\t1\t2\n")
    elif "unfinished_step" == cause:
        (old / "progress.txt").write_text("w0wa_run_shear 0\n")
    elif "wrong_step" == cause:
        (old / "summary.txt").write_text("6\tw0wa_run_3x2pt\t0\t2\n")
    elif "other_sources" == cause:
        context["sources_sha256"] = "c" * 64
    elif "recompute" == cause:
        context["recompute"] = True
    elif "wrong_key" == cause:
        key["setting_sha256"] = "d" * 64
    elif "damaged_payload" == cause:
        (previous_store / file_name).write_bytes(b"damaged")
    elif "outside_file" == cause:
        manifest = json.loads(manifest_path.read_text())
        # Each ".." goes up one directory. Starting from the store in
        # tests/data_vector/references, this path escapes to tests/.
        # Reject it before trying to read the named file.
        manifest["entries"][key["key_sha256"]]["file"] = "../../summary.txt"
        manifest_path.write_text(json.dumps(manifest))
    elif "malformed_manifest" == cause:
        manifest_path.write_text("{")
    assert store.previous_run_entry(
        context=context,
        key=key,
        step="w0wa_run_shear",
    ) is None
    assert context["used"] == []


def test_previous_run_checks_current_anchor(tmp_path):
    """Refuse a saved prediction if the current survey weights have changed.

    The earlier run saved prediction vectors, a mask and the digest of
    its inverse covariance. A different inverse covariance in the new
    run must stop the copy before it creates a store or records a hit.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # A matching filename cannot establish that the retained observations agree.
    (
        context,
        key,
        _,
        _,
        _,
        _,
        precision,
        mask,
    ) = _fixture(tmp_path)
    entry = store.previous_run_entry(
        context=context,
        key=key,
        step="w0wa_run_shear",
    )
    assert entry is not None
    changed = precision.copy()
    changed[0, 0] += 1.0
    with pytest.raises(ValueError, match="precision digest"):
        store.save_previous_entry(
            context=context,
            key=key,
            entry=entry,
            precision=changed,
            mask=mask,
            count=2,
        )
    assert context["used"] == []
    assert not context["path"].exists()


def test_previous_run_folders_require_last_matching_success(tmp_path):
    """Check which sibling runs qualify as sources, and in which order.

    A run whose last summary line for the step is a failure is excluded
    even if an earlier attempt succeeded. The search sorts eligible
    folders by name, so 00-other precedes 01-old regardless of time.
    The entire step name must match, including the probe suffix.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # A retry supersedes an earlier outcome for the same step. The last
    # matching status decides whether the result is safe to read.
    (
        context,
        _,
        old,
        _,
        _,
        _,
        _,
        _,
    ) = _fixture(tmp_path)
    run = context["path"].parents[2]
    other = run.parent / "00-other"
    other.mkdir()
    (other / "summary.txt").write_text(
        "6\tw0wa_run_shear\t0\t1\n"
        "6\tw0wa_run_shear\t1\t1\n")
    (other / "progress.txt").write_text("w0wa_run_shear 1\n")
    assert store.previous_run_folders(
        run=run,
        step="w0wa_run_shear",
    ) == [old]
    (other / "summary.txt").write_text("6\tw0wa_run_shear\t0\t1\n")
    assert store.previous_run_folders(
        run=run,
        step="w0wa_run_shear",
    ) == [other, old]
    assert store.previous_run_folders(
        run=run,
        step="w0wa_run_shear_extra",
    ) == []


# 3. Can the saved settings reproduce the calculation?
#
# Freezing a model saves its fully resolved options for a later comparison.
# Explicit CAMB values prevent a library upgrade from changing the physics
# silently. The tests here use temporary examples, never the survey archive.

@pytest.mark.parametrize("theory", ["camb", "emulbaosn"])
def test_freeze_preserves_ia_and_theory_settings(
    tmp_path,  # directory for the test project
    theory,  # CAMB or the emulated background provider
):
    """Save a CAMB example and an emulator example, then read both files back.

    The frozen module's yaml snapshot must carry the example's
    intrinsic-alignment choice (IA_model 1, the TATT model) and its full
    theory block unchanged, for both a fully pinned CAMB example and an
    emulated background provider. For CAMB, removing one pin
    (DoLateRadTruncation) must make a refreeze fail with an error naming
    the file and the key, and the existing archive must keep its bytes:
    a reference must never be replaced by one with fewer pins.

    Arguments:
      tmp_path = private directory supplied by pytest.
      theory   = provider name for the CAMB or emulator example.
    """
    # Use a tiny example with explicit theory options and intrinsic alignment (IA).
    tests = tmp_path / "tests"
    frozen = tests / "frozen"
    frozen.mkdir(parents=True)
    source = tmp_path / "example.yaml"
    target = frozen / "frozen_config_example.py"
    example = {
        "provenance": source.name,
        "frozen_module": target.name,
        "likelihood": "survey",
    }
    if "camb" == theory:
        args = {
            "neutrino_hierarchy": "degenerate",
            "MassiveNuMethod": "Nu_best",
            "meffsterile": 0.,
            "TCMB": 2.7255,
            "bbn_predictor": "PRIMAT_Yp_DH_ErrorMC_2021.dat",
            "Alens": 1.,
            "omk": 0.,
            "recombination_model": "Recfast",
            "reionization_model": "Tanh",
            "non_linear_model": "Halofit",
            "initial_power_model": "InitialPowerLaw",
            "lSampleBoost": 1.,
            "lAccuracyBoost": 1.,
            "DoLateRadTruncation": True,
            "lens_margin": 150,
            "k_eta_fac": 2.5,
            "lens_k_eta_reference": 18000.,
        }
    else:
        example["emulator"] = True
        args = {"device": "cpu"}
    info = {
        "likelihood": {"survey": {"IA_model": 1}},
        "theory": {theory: {"extra_args": args}},
        "sampler": {"evaluate": {"override": {}}},
        "params": {},
    }
    source.write_text(yaml_dump(info))

    def build(settings):
        """Provide only the two model queries used by the file writer.

        Arguments:
          settings = resolved likelihood and theory parameters.
        """
        def resolved_info():
            """Stand in for Cobaya returning a resolved configuration."""
            return settings

        # SimpleNamespace stores named fields much like a C struct. The
        # writer calls sampled_params(). Passing the dict constructor gives
        # it a function that returns an empty mapping of sampled parameters.

        return SimpleNamespace(
            info=resolved_info,
            parameterization=SimpleNamespace(sampled_params=dict),
        )

    project = SimpleNamespace(
        TESTS_DIR=str(tests),
        FROZEN_DIR=str(frozen),
        EXAMPLES={"example": example},
        make_model=build,
    )
    freeze_example(
        u=project,
        example="example",
        stamp="test",
    )
    # Execute the generated Python file in a fresh namespace. Reading
    # yaml_string back tests the file on disk, including its quoting.
    module = runpy.run_path(path_name=str(target))
    snapshot = yaml_load(module["yaml_string"])
    assert 1 == snapshot["likelihood"]["survey"]["IA_model"]
    assert snapshot["theory"] == info["theory"]
    if "camb" == theory:
        # A missing pin must fail before the current reference is replaced.
        before = target.read_bytes()
        del args["DoLateRadTruncation"]
        source.write_text(yaml_dump(info))
        with pytest.raises(ValueError, match="example.yaml.*DoLateRadTruncation"):
            freeze_example(
                u=project,
                example="example",
                stamp="test",
            )
        assert target.read_bytes() == before


@pytest.mark.parametrize("use_scratch", [False, True])
def test_frozen_input_commands_keep_outputs_inside_chains(tmp_path, use_scratch):
    """An input check may write a report, but never into a saved input."""
    from shared_test_units.freeze import check_frozen_inputs_main, plot_nmodels_accuracy_main

    tests = tmp_path / "tests"
    tests.mkdir()
    saved = tests / "frozen.txt"
    saved.write_text("original")
    project = SimpleNamespace(
        TESTS_DIR=str(tests), BASELINE_YAMLS=(), NMODELS_FOCUSED_POINT_TABLES={"sample": ()},
    )
    chains = tmp_path / "chains"
    if use_scratch:
        # Puma users can put the whole chains directory on a scratch disk.
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        chains.symlink_to(scratch, target_is_directory=True)
    report = chains / "checks" / "report.tsv"
    args = ["--check-baseline-yamls", "--report-output"]
    assert 0 == check_frozen_inputs_main(u=project, argv=args + [str(report)])
    assert report.read_text().startswith("example\tblock\tkey")

    # A link inside chains can still point back to a protected file.
    (chains / "outside").symlink_to(tests, target_is_directory=True)
    linked = chains / "linked.tsv"
    linked.hardlink_to(saved)
    for path in (saved, chains / ".." / "tests" / saved.name,
                 chains / "outside" / saved.name, linked):
        with pytest.raises(SystemExit) as refused:
            check_frozen_inputs_main(u=project, argv=args + [str(path)])
        assert 2 == refused.value.code
        assert "original" == saved.read_text()

    # The plot command must reject the path before reading any scores.
    with pytest.raises(SystemExit) as refused:
        plot_nmodels_accuracy_main(
            u=project,
            argv=["--example", "sample", "--output", str(tests / "figure.png")],
        )
    assert 2 == refused.value.code
    assert not (tests / "figure.png").exists()

    with pytest.raises(SystemExit) as refused:
        plot_nmodels_accuracy_main(
            u=project,
            argv=["--plot-nmodels", "sample", "--output", str(chains / "figure.png")],
        )
    assert 2 == refused.value.code
    assert not (chains / "figure.png").exists()


def test_linked_run_uses_project_labels_and_scratch_outputs(tmp_path):
    """A run on scratch keeps the same input names and reference keys."""
    from shared_test_units.baseline_yamls import stable_path, stable_text
    from shared_test_units.emulator import _prior_check_output

    project = tmp_path / "survey"
    tests = project / "tests"
    tests.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (project / "chains").symlink_to(scratch, target_is_directory=True)
    run = project / "chains" / "data_vector_tests" / "123"
    run.mkdir(parents=True)

    # The shell names the run via the project. Python may already have
    # resolved that link when it looks up a reference.
    previous = os.environ.get("COCOA_TEST_RUN")
    os.environ["COCOA_TEST_RUN"] = str(run)
    try:
        for base in (run, run.resolve()):
            config = base / "yamls" / "example.yaml"
            expected = tests / "baseline_yamls" / "example.yaml"
            assert str(expected) == stable_path(config)
            assert str(expected) == stable_text(str(config))
            assert str(tests / "data") == stable_text(str(base / "tests" / "data"))
    finally:
        if previous is None:
            del os.environ["COCOA_TEST_RUN"]
        else:
            os.environ["COCOA_TEST_RUN"] = previous

    survey = SimpleNamespace(project=project, source=config, points_path=None)
    options = SimpleNamespace(use_emulator_switch=True, fisher=True, output_dir=run / "fisher")
    assert run.resolve() / "fisher" == _prior_check_output(options, survey)
    (run / "escape").symlink_to(tests, target_is_directory=True)
    options.output_dir = run / "escape" / "fisher"
    with pytest.raises(ValueError, match="chains"):
        _prior_check_output(options, survey)


def test_linked_chains_cannot_include_the_project_or_its_inputs(tmp_path):
    """A misdirected scratch link must never turn saved inputs into outputs."""
    from shared_test_units.freeze import checked_chains_file

    project = tmp_path / "project"
    tests = project / "tests"
    frozen = tests / "frozen"
    frozen.mkdir(parents=True)
    chains = project / "chains"
    for destination in (tmp_path, project, tests, frozen):
        chains.symlink_to(destination, target_is_directory=True)
        with pytest.raises(ValueError):
            checked_chains_file(project, chains / "report.tsv")
        chains.unlink()


def test_study_paths_keep_separate_runs_and_allow_scratch(tmp_path):
    """A study keeps its measurements even when pytest clears temporary files."""
    from cosmolike_notebook_utils.caches import checked_chains_path
    from shared_test_units.redshift_checks import (
        default_nz_study_output,
        new_nz_study_output,
    )
    from cosmolike_notebook_utils.plot_nz_reconstruction import (
        default_redraw_output,
        _redraw_path,
    )

    project = tmp_path / "projects/survey"
    inputs = project / "tests/studies/results"
    inputs.mkdir(parents=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    chains = project / "chains"
    chains.symlink_to(scratch, target_is_directory=True)

    # The script reopens the same directory for --part. Pytest starts fresh.
    folder = default_nz_study_output(project_path=project)
    first = new_nz_study_output(project_path=project)
    second = new_nz_study_output(project_path=project)
    assert first != second and first.is_dir() and second.is_dir()
    assert first.parent == second.parent == folder == scratch / "nz_reconstruction"
    (scratch / "covariance").symlink_to(inputs, target_is_directory=True)
    for path in (chains / "covariance/forecast.npz", project / "tests/plot.png"):
        with pytest.raises(ValueError, match="chains"):
            checked_chains_path(project=project, output=path)

    for source in (inputs, project / "tests", project / "data"):
        assert default_redraw_output(source) == (
            scratch / "nz_reconstruction_redraw/reconstructions.png"
        )
    assert default_redraw_output(first) == first / "reconstructions.png"
    with pytest.raises(ValueError, match="chains"):
        _redraw_path(directory=inputs, output=chains / "covariance/oops.png")
    with pytest.raises(ValueError, match="chains"):
        checked_chains_path(project=project, output=None)
    bad = tmp_path / "projects/file"
    bad.mkdir()
    (bad / "chains").touch()
    with pytest.raises(ValueError, match="is a file"):
        default_nz_study_output(project_path=bad)


def test_notebook_cache_rejects_irreversible_keys_and_objects(tmp_path):
    """A failed new cache must leave a previous numerical result readable."""
    from cosmolike_notebook_utils import caches

    settings = {"model": {"data_files": {"mask": "1234"}}}
    request = dict(name="example", settings=settings, folder=tmp_path)
    good = {"ops": {"bias": np.array([1., 2.])}}
    caches.write_fisher_cache(result=good, **request)
    for bad in (
        {"ops/bias": 3},
        {"__record__": 0},
        {"nested": {"bias": np.array([None], dtype=object)}},
    ):
        with pytest.raises(ValueError):
            caches.write_fisher_cache(result=bad, overwrite=True, **request)
    with pytest.raises(FileExistsError):
        caches.write_fisher_cache(result=good, **request)
    read = caches.read_fisher_cache(**request)
    np.testing.assert_array_equal(read["ops"]["bias"], good["ops"]["bias"])
    assert not list(tmp_path.glob("*.partial"))


def test_readme_redraw_preserves_existing_figure_outside_chains(tmp_path):
    """Identify the plot by its script before the redraw removes any file."""
    from shared_test_units.readme_results import Figure, main

    run = tmp_path / "chains" / "run"
    run.mkdir(parents=True)
    (run / "summary.txt").touch()
    tests = tmp_path / "tests"
    tests.mkdir()
    plot = tests / "figure.png"
    command = ("tests/data_vector/plot_nmodels_accuracy.py", "--example", "sample",
               "--output", "{figure}")
    figures = [Figure("other.png"), Figure(plot.name, command)]

    # Redrawing would unlink the name in tests even if the PNG lives on scratch.
    plot.symlink_to(run / "figure.png")
    plot.write_bytes(b"original")
    with pytest.raises(ValueError, match="chains"):
        main(project_dir=tmp_path, figures=figures, tables=[],
             argv=["--run", str(run), "--output", str(tests)])
    assert plot.is_symlink()
    assert b"original" == plot.read_bytes()

    # A valid report directory may still contain a link to published figures.
    (run / "figures").symlink_to(tests, target_is_directory=True)
    with pytest.raises(ValueError, match="chains"):
        main(project_dir=tmp_path, figures=[Figure("figures/figure.png", command)],
             tables=[], argv=["--run", str(run), "--output", str(run)])
    assert plot.is_symlink()
    assert b"original" == plot.read_bytes()


def test_generator_refuses_moved_options_before_any_write(tmp_path):
    """Even a mixed command must stop before entering a maintainer mode."""
    program = """
from shared_test_units.freeze import freeze_main
from types import SimpleNamespace
project = SimpleNamespace(TESTS_DIR="tests", BASELINE_YAMLS=(), NMODELS_FOCUSED_POINT_TABLES={})
raise SystemExit(freeze_main(u=project, script_file="generator.py", usage="", vectors={}))
"""
    # Use a disposable survey so a regression cannot reach real references.
    core = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    inherited = env.get("PYTHONPATH")
    env["PYTHONPATH"] = str(core)
    if inherited:
        env["PYTHONPATH"] += os.pathsep + inherited
    for option, script in (
        ("--plot-nmodels=sample", "plot_nmodels_accuracy.py"),
        ("--replay-focused-draws", "check_frozen_inputs.py"),
        ("--check-baseline-yamls", "check_frozen_inputs.py"),
        ("--report-baseline-yamls", "check_frozen_inputs.py"),
    ):
        result = run_worker(
            args=[sys.executable, "-c", program, "--overwrite", option],
            cwd=tmp_path, env=env, text=True, capture_output=True,
        )
        assert 2 == result.returncode
        assert script in result.stderr and 1 == len(result.stderr.splitlines())
        if "plot_nmodels_accuracy.py" == script:
            assert "Use --example EXAMPLE there." in result.stderr
    assert not (tmp_path / "tests").exists()


def test_overwrite_rejects_missing_camb_pins_before_removing_data(tmp_path):
    """Check that --overwrite validates pins before deleting anything.

    The generator's overwrite mode replaces the frozen data wholesale,
    so the pin check must run first. A CAMB example with empty
    extra_args must make the child process exit with an error naming the
    missing pins, and the existing reference_chi2.json must keep its
    exact content. The test runs freeze_main in a separate Python
    process, as the real generator script does.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """
    # Place a recognizable result in the destination before requesting replacement.
    tests = tmp_path / "tests"
    frozen = tests / "frozen"
    frozen.mkdir(parents=True)
    previous = frozen / "reference_chi2.json"
    previous.write_text('{"example1_nla": 0.25}\n')
    source = tmp_path / "example.yaml"
    source.write_text("theory: {camb: {extra_args: {}}}\n")
    # Run the real command in a child process. A mistaken --overwrite
    # can reach only the disposable survey under tmp_path.
    program = """
from types import SimpleNamespace
from shared_test_units import require_cocoa_environment
from shared_test_units.freeze import freeze_main

project = SimpleNamespace(
    TESTS_DIR="tests",
    FROZEN_DIR="tests/frozen",
    EXAMPLES={"example": {"provenance": "example.yaml"}},
    require_cocoa_environment=require_cocoa_environment,
)
freeze_main(
    u=project,
    script_file="generate_frozen_reference.py",
    usage="",
    vectors={},
)
"""
    # From this test, parents[0] is tests, [1] is shared_test_units
    # and [2] is cosmolike_core, which makes the package importable.
    core = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment["ROOTDIR"] = str(tmp_path)
    source_path = environment.get("PYTHONPATH", "")
    # os.pathsep separates entries in the module search path. Keep
    # the caller's entries after the local checkout.
    environment["PYTHONPATH"] = str(core) + os.pathsep + source_path
    # Use this interpreter. Its -c option runs program as Python source.
    # A nonzero exit is expected, so inspect stderr before checking the file.
    completed = run_worker(
        args=[
            sys.executable,
            "-c",
            program,
            "--overwrite",
        ],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    # Rejecting the input is only half the requirement. The previous
    # result must also survive the failed command byte for byte.
    assert 0 != completed.returncode
    assert "example.yaml: missing explicit CAMB extra_args" in completed.stderr
    assert '{"example1_nla": 0.25}\n' == previous.read_text()


def test_fiducial_prediction_distance_off_the_observed_minimum(tmp_path):
    """Check that the distance compares predictions, not observed fits.

    Two predictions displaced symmetrically about the measured vector
    give identical observed chi^2, yet they differ from each other by
    (2 offset)^T C^-1 (2 offset) = four times that chi^2. The first call
    stores the ordinary prediction; the second must return exactly that
    factor of four. Each observed chi^2 is 1.75, so subtracting those
    fit statistics would give zero. The distance between the predictions
    is 4 × 1.75 = 7.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """

    # Put two predictions on opposite sides of the same measurement.
    measured = np.array([4.0, -2.0])
    offset = np.array([1.0, 0.5])
    precision = np.array([[2.0, -0.5], [-0.5, 1.0]])
    reference = tmp_path / "ordinary.npz"
    # Symmetric displacements give the same observed chi2. The distance
    # between their predictions is four times either observed chi2.
    observed_chi2 = float(offset @ precision @ offset)
    _fiducial_prediction_distance(
        vector=measured - offset,
        precision=precision,
        reference_path=reference,
        ordinary=True,
    )
    distance = _fiducial_prediction_distance(
        vector=measured + offset,
        precision=precision,
        reference_path=reference,
        ordinary=False,
    )
    assert 1.75 == observed_chi2
    assert 4.0 * observed_chi2 == distance


def test_focused_threshold_detects_correlated_prediction_error(tmp_path):
    """Check that the focused limit uses the full covariance, strictly.

    With precision cross term 0.75, the shift [0.25, 0.25] scores 0.125 from the
    diagonal terms alone but 0.21875 with the off-diagonal terms, above
    the 0.2 limit a diagonal-only check would miss. The focused check
    must accept scores strictly below 0.2, and must fail listing every
    offending point (here indices 2 and 3, counted from 1), with a score
    exactly at 0.2 counted as a failure.

    Arguments:
      tmp_path = private directory supplied by pytest.
    """

    # Give both bins the same shift. Their positive cross term must increase Δχ².
    precision = np.array([[1.0, 0.75], [0.75, 1.0]])
    reference = tmp_path / "ordinary.npz"
    _fiducial_prediction_distance(
        vector=np.zeros(2),
        precision=precision,
        reference_path=reference,
        ordinary=True,
    )
    distance = _fiducial_prediction_distance(
        vector=np.array([0.25, 0.25]),
        precision=precision,
        reference_path=reference,
        ordinary=False,
    )
    # The diagonal contribution is 0.125; the off-diagonal adds 0.09375.
    assert 0.21875 == distance
    _check_focused_distances(distances=[0.0, 0.199], limit=0.2)
    # Backslashes make the brackets literal in the regular expression.
    # The error must name both bad rows using one-based numbering.
    with pytest.raises(AssertionError, match=r"\[2, 3\]"):
        _check_focused_distances(distances=[0.199, 0.2, distance], limit=0.2)


# 4. Is a baseline input missing or merely different?
#
# A baseline is the copy of an example used for the tests. An unreadable
# baseline prevents a calculation. A different value in a live example is
# reported separately so it can be reviewed.

# A complete CAMB block isolates the effect of removing or changing one pin.
_BASELINE_CAMB_BLOCK = """theory:
  camb:
    extra_args:
      halofit_version: mead2020
      nnu: 3.046
      standard_neutrino_neff: 3.046
      AccuracyBoost: 1
      lAccuracyBoost: {angular_boost}
      k_per_logint: 10
      kmax: 10
"""


def test_baseline_check_counts_files_and_lists_reasons(
    tmp_path,  # private directory supplied by pytest
    capsys,  # captured terminal output
):
    """Check the per-file counting and the named reasons.

    The bad copy leaves out a likelihood setting, kmax and lAccuracyBoost,
    and sets nnu to 3.044. It must still count as one failed file, with
    all four reasons in its message. A missing file and an unparseable
    one fail with their own reasons. The summary line must read
    4 checked, 1 passed, 3 failed, and the exit status must be nonzero.

    Arguments:
      tmp_path = temporary project folder.
      capsys   = pytest's capture of the command output.
    """
    # The four files distinguish a valid example from several independent failures.
    tests = tmp_path / "tests"
    copies = tests / "baseline_yamls"
    copies.mkdir(parents=True)
    classes = tmp_path / "likelihood"
    classes.mkdir()
    (classes / "survey.yaml").write_text("integration_accuracy: 1\n")
    good = "likelihood: {survey: {integration_accuracy: 1}}\n"
    good += _BASELINE_CAMB_BLOCK.format(angular_boost="1.0")
    (copies / "good.yaml").write_text(good)
    bad = good.replace("integration_accuracy: 1", "other_setting: 1")
    bad = bad.replace("nnu: 3.046", "nnu: 3.044")
    bad = bad.replace("      kmax: 10\n", "")
    bad = bad.replace("      lAccuracyBoost: 1.0\n", "")
    (copies / "bad.yaml").write_text(bad)
    (copies / "invalid.yaml").write_text("likelihood: [\n")
    (tmp_path / "invalid.yaml").write_text("likelihood: {}\n")
    project = SimpleNamespace(
        TESTS_DIR=str(tests),
        BASELINE_YAMLS=(
            "good.yaml",
            "bad.yaml",
            "missing.yaml",
            "invalid.yaml",
        ),
    )

    problems = check_baseline_yamls(u=project)
    assert 3 == len(problems)
    assert problems[0].startswith("bad.yaml: ")
    assert "Missing explicit likelihood setting: integration_accuracy" in problems[0]
    assert "CAMB nnu = 3.044, expected 3.046" in problems[0]
    assert "Missing explicit CAMB setting: kmax" in problems[0]
    assert "Missing explicit CAMB setting: lAccuracyBoost" in problems[0]
    assert problems[1].startswith("missing.yaml: baseline YAML is missing")
    assert problems[2].startswith("invalid.yaml: invalid baseline YAML")

    status = baseline_main(u=project, argv=["--check-baseline-yamls"])
    output = capsys.readouterr().out.splitlines()
    assert 1 == status
    assert "Baseline YAMLs    4 checked, 1 passed, 3 failed" == output[0]
    failures = []
    skipped_invalid = False
    for line in output:
        if line.startswith("FAIL  "):
            failures.append(line)
        if line.startswith("baseline report: invalid.yaml skipped (invalid YAML:"):
            skipped_invalid = True
    assert 3 == len(failures)
    assert failures[0].startswith("FAIL  bad.yaml: ")
    assert failures[1].startswith("FAIL  missing.yaml: ")
    assert failures[2].startswith("FAIL  invalid.yaml: ")
    assert skipped_invalid

    show_step(
        stage=0,
        name="baseline_yamls",
        ranks=1,
        lines=output,
    )
    displayed = capsys.readouterr().out
    assert "CAMB AccuracyBoost, lAccuracyBoost, k_per_logint and kmax" in displayed
    assert "Missing explicit CAMB setting: lAccuracyBoost" in displayed


@pytest.mark.parametrize(
    "yaml_value, valid",
    (
        ("1", True),
        ("2.5", True),
        ("-1", False),
        ("0", False),
        (".nan", False),
        (".inf", False),
        ("-.inf", False),
        ("true", False),
        ("null", False),
        ('"2"', False),
    ),
)
def test_baseline_check_validates_camb_angular_boost(
    tmp_path,  # private directory supplied by pytest
    yaml_value,  # literal YAML text for the angular multiplier
    valid,  # whether the value is a finite positive YAML number
):
    """The check refuses angular multipliers CAMB should never read.

    YAML can supply booleans, strings and nonfinite values even when the
    key is present. Only positive finite numbers serve as the angular
    accuracy multiplier.

    Arguments:
      tmp_path   = temporary project folder.
      yaml_value = text written after the lAccuracyBoost key.
      valid      = whether the check should accept that value.
    """
    tests = tmp_path / "tests"
    copies = tests / "baseline_yamls"
    copies.mkdir(parents=True)
    camb_block = _BASELINE_CAMB_BLOCK.format(angular_boost=yaml_value)
    (copies / "example.yaml").write_text(camb_block)
    project = SimpleNamespace(
        TESTS_DIR=str(tests),
        BASELINE_YAMLS=("example.yaml",),
    )

    problems = check_baseline_yamls(u=project)
    if valid:
        assert [] == problems
    else:
        assert 1 == len(problems)
        assert "example.yaml: CAMB lAccuracyBoost = " in problems[0]
        assert "expected a finite positive number" in problems[0]


def test_baseline_check_passes_complete_copy(
    tmp_path,  # private directory supplied by pytest
    capsys,  # captured terminal output
):
    """Check the passing path: zero status and no per-file success line.

    A complete copy passes with the summary counting it once; individual
    success lines are deliberately omitted (the terminal rules print
    failures, not successes), so the test asserts no FAIL line and a
    zero exit status.

    Arguments:
      tmp_path = temporary project folder.
      capsys = pytest's capture of the command output.
    """
    # A complete baseline should contribute one success and no per-file warning.
    tests = tmp_path / "tests"
    copies = tests / "baseline_yamls"
    copies.mkdir(parents=True)
    (copies / "complete.yaml").write_text("likelihood: {}\n")
    project = SimpleNamespace(
        TESTS_DIR=str(tests),
        BASELINE_YAMLS=("complete.yaml",),
    )

    status = baseline_main(u=project, argv=["--check-baseline-yamls"])
    output = capsys.readouterr().out.splitlines()
    assert 0 == status
    assert "Baseline YAMLs    1 checked, 1 passed, 0 failed" == output[0]
    for line in output:
        assert not line.startswith("FAIL  ")


def test_example_difference_remains_report_only(
    tmp_path,  # private directory supplied by pytest
    capsys,  # captured terminal output
):
    """Check that example drift is a report, never a failure.

    The project's live example differs from the baseline copy in one
    params value. The baseline itself is still valid, so the check must
    pass with status zero while the report names the differing block and
    counts the differing settings, the reader decides whether the
    baseline needs refreshing, the check does not decide for them.

    Arguments:
      tmp_path = temporary project folder.
      capsys = pytest's capture of the command output.
    """
    # Change the live value only. A readable baseline is still suitable for testing.
    tests = tmp_path / "tests"
    copies = tests / "baseline_yamls"
    copies.mkdir(parents=True)
    (copies / "example.yaml").write_text("likelihood: {}\nparams: {x: 1}\n")
    (tmp_path / "example.yaml").write_text("likelihood: {}\nparams: {x: 2}\n")
    project = SimpleNamespace(
        TESTS_DIR=str(tests),
        BASELINE_YAMLS=("example.yaml",),
    )

    status = baseline_main(u=project, argv=["--check-baseline-yamls"])
    output = capsys.readouterr().out.splitlines()
    assert 0 == status
    assert "Baseline YAMLs    1 checked, 1 passed, 0 failed" == output[0]
    difference = (
        "baseline report: example.yaml: params: (block): example 'differs', "
        "baseline 'differs'"
    )
    assert difference in output
    assert "baseline report: 1 setting(s) differ" in output


# 5. Do the published tables agree with the measured controls?
#
# A small text or JSON record supplies each example. The table writer must
# reject contradictory evidence even when the formatted values look plausible.

def test_same_formatter_with_two_numbering_schemes(tmp_path):
    """Two survey guides can give the same numerical scan different numbers.

    The same decision should point to Table 20 in the first guide and
    Table 6 in the second. Each guide also chooses whether to show the
    descriptive name or the setting key. Both must agree on the scores.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """
    # Both guides use the same prediction distances. Their table numbers and
    # labels differ, so a hard-coded cross-reference would be wrong for one.
    result = {
        "selected": "higher",
        "base": "base",
        "focused_delta_chi2": {"higher": [0.02]},
        "broad": {"selected": {"delta_chi2": [0.1, 0.3], "failures": 1}},
        "threshold": 0.2,
    }
    for probe in ("shear", "3x2pt"):
        folder = tmp_path / "tests/data_vector/w0wa_accuracy" / probe
        folder.mkdir(parents=True)
        (folder / "results.json").write_text(json.dumps(result))
    # The two guides describe exactly the same measured candidate.
    tables = [
        Table(
            key="named",
            formatter=table_rules.table_w0wa_selected,
            options={"candidate_table": 20, "candidate_labels": [("higher", "Raised")]},
        ),
        Table(
            key="keys",
            formatter=table_rules.table_w0wa_selected,
            options={"candidate_table": 6, "candidate_labels": None},
        ),
    ]
    texts, failures = write_tables(tables=tables, run=tmp_path)
    assert not failures
    assert 2 == texts["named"].count('"Raised" of Table 20')
    assert 2 == texts["keys"].count("`higher` of Table 6")

    # Of the broad scores 0.1 and 0.3, exactly one exceeds 0.2. Both
    # tables must reject the inconsistent count even if their labels differ.
    result["broad"]["selected"]["failures"] = 0
    (folder / "results.json").write_text(json.dumps(result))
    texts, failures = write_tables(tables=tables, run=tmp_path)
    assert not texts
    assert set(failures) == {"named", "keys"}
    assert "failures" in failures["keys"]


def test_read_selected_radial_boost(tmp_path):
    """A Fisher table must identify the radial sampling actually tested.

    A scan with fixed radial sampling may omit the boost. If the scan
    varies it, the selected rows for different targets must agree on
    the value. Otherwise the table would describe no single calculation.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """
    # Start with a table that did not record radial resolution. Only a reader
    # requesting that control must reject the missing column.
    path = tmp_path / "ladder.tsv"
    records = record_finder(tmp_path)
    heading = "# selected Fisher setting: Higher (refined)\n"
    columns = "\t".join(table_rules.FOM_COLUMNS)
    row = "A\tHigher\trefined\t2\t4\t2\t50\t0.001"
    path.write_text(f"{heading}{columns}\n{row}\n")
    assert table_rules.read_fom_ladder(
        records=records,
        relative=path.name,
    )["radial"] is None
    with pytest.raises(ValueError, match="nonlimber_accuracyboost"):
        table_rules.read_fom_ladder(
            records=records,
            relative=path.name,
            read_radial=True,
        )
    columns += "\tnonlimber_accuracyboost"
    path.write_text(f"{heading}{columns}\n{row}\t4\n")
    assert 4 == table_rules.read_fom_ladder(
        records=records,
        relative=path.name,
        read_radial=True,
    )["radial"]
    other = row.replace("A", "B")
    path.write_text(f"{heading}{columns}\n{row}\t4\n{other}\t2\n")
    with pytest.raises(ValueError, match="radial boosts"):
        table_rules.read_fom_ladder(
            records=records,
            relative=path.name,
            read_radial=True,
        )


def test_nonlimber_defaults_validate_component_without_camb(tmp_path):
    """Read the projection switches from the intended survey likelihood.

    A non-Limber projection keeps radial structure that the Limber
    approximation neglects. The switches are inputs to the likelihood.
    Reading them requires neither CAMB nor a data-vector calculation.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """
    # A switch belongs to a particular likelihood. No power spectrum is needed.
    folder = tmp_path / "yamls"
    folder.mkdir()
    name = "survey.combo_3x2pt"
    settings = {}
    for title, key in nonlimber.NONLIMBER_ROWS:
        # The label belongs in the figure. The key belongs in the YAML.
        settings[key] = 1
    example = {"likelihood": {name: settings}}
    (folder / "EXAMPLE_EVALUATE2.yaml").write_text(json.dumps(example))
    records = record_finder(tmp_path)
    result = nonlimber.table_nonlimber_defaults(
        records=records,
        likelihoods={"3x2pt": name},
        heading="Survey default",
    )
    assert "Survey default" in result
    assert "low-rank SVD" in result
    with pytest.raises(ValueError, match="expected the likelihood"):
        nonlimber.table_nonlimber_defaults(
            records=records,
            likelihoods={"3x2pt": "other.combo_3x2pt"},
            heading="Different survey",
        )


def test_grid_without_selection_requires_explicit_choice(tmp_path):
    """Distinguish an unsuccessful scan from an accepted setting.

    A grid table can report that no row passed. A calculation that needs
    a selected setting must stop instead of taking an arbitrary row.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """
    # The reader may return None only when the caller explicitly allows it.
    records = record_finder(tmp_path)
    path = tmp_path / "scan.txt"
    path.write_text("# selected postprocessing setting: none (no row passed)\n")
    with pytest.raises(ValueError, match="no postprocessing setting"):
        table_rules.selected_post(
            records=records,
            relative=path.name,
        )
    assert table_rules.selected_post(
        records=records,
        relative=path.name,
        allow_none=True,
    ) is None


def test_compact_layout_rejects_an_unshown_change():
    """A shorter table must not hide a change in galaxy–shear integration.

    The compact layout focuses on shear. The extended layout also shows
    the galaxy controls, so it can report a change in how accurately the
    galaxy–shear correlation is integrated.
    """
    # The galaxy–shear node multiplier doubles. A compact table that
    # omits that control would conceal the change.
    before = {"likelihood": {"integration_accuracy_gs": 1}, "camb": {}}
    after = {"likelihood": {"integration_accuracy_gs": 2}, "camb": {}}
    with pytest.raises(ValueError, match="integration_accuracy_gs"):
        table_rules.check_rows(
            mcmc=before,
            post=after,
            probe="shear",
            column="LCDM",
        )
    table_rules.check_rows(
        mcmc=before,
        post=after,
        probe="shear",
        column="LCDM",
        rows=table_rules.EXTENDED_TABLE1_ROWS,
    )


def test_failed_integration_only_cost_cannot_upgrade_by_default(tmp_path):
    """Check the integration setting before crediting other accuracy changes.

    Changing the projection alone must pass the required distance test.
    A second calculation with more accurate CAMB tables could conceal
    a failure of the integration setting being advertised.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """
    # The tuple holds the global level and shear, galaxy–shear and galaxy
    # clustering multipliers. A score equal to the strict limit fails.
    choice = (0, 1, 1, 1)
    data = {
        "native_scan_choice": {"setting": choice},
        "results": {"integration": {"delta_chi2": 0.2}},
        "limit": 0.2,
    }
    with pytest.raises(ValueError, match="post integration setting alone fails"):
        table_rules.lcdm_post_setting(
            records=record_finder(tmp_path),
            probe="shear",
            mcmc={},
            post_native={"setting": choice},
            cost=(data, "costs.json", "integration", "raised"),
        )


def test_survey_bias_prefixes():
    """Preserve the lens-bin number in the title of a linear bias parameter.

    Different surveys use different prefixes, sometimes with underscores.
    The identifying fields are B1 and the bin number. Treating a quadratic
    B2 coefficient as the same quantity would mislabel the forecast.
    """
    # The final integer indexes a lens bin. B1 and B2 describe different biases.
    assert "$`b_8`$" == table_rules.coordinate_title("survey_B1_8")
    assert "$`b_10`$" == table_rules.coordinate_title("OTHER_KL_B1_10")
    with pytest.raises(ValueError, match="no README title"):
        table_rules.coordinate_title("survey_B2_8")


def test_emul2_caps_list_every_support_prior():
    """Show the bounds that keep samples inside the emulator training range.

    A support prior excludes a parameter point the emulator cannot model.
    The table must include both the individual parameter bounds and the
    bound on the physical baryon density, Omega_b times h squared.
    """

    # Each bound limits the region where the trained emulator is used.
    text = table_rules.table_emul2_caps(records=None)
    assert "`emulator_omegabh2_cap`" in text
    assert table_rules.setting_text(EMULATOR_OMEGABH2_BOUND) in text
    # The four fields are the condition, parameter, side of the allowed
    # interval and numerical bound. The table must print that last value.
    for name, cap in EMULATOR_BOX_CAPS.items():
        assert f"`{name}`" in text
        assert table_rules.setting_text(cap[3]) in text


def test_reference_rows_need_the_mcmc_camb_and_k_range():
    """Isolate a change of projection accuracy from a change of input power.

    A more accurate projection may increase the number of integration
    nodes. It must keep CAMB and the requested wavenumber range fixed
    for the comparison to measure the projection alone.
    """
    # Doubling the boost while halving kmax_boltzmann keeps their product fixed.
    mcmc = {
        "likelihood": {"accuracyboost": 1.0, "kmax_boltzmann": 5.0, "lmax": 50000,
                       "integration_accuracy": 0},
        "camb": {"AccuracyBoost": 1.05},
    }
    reference = {
        "likelihood": {"accuracyboost": 2.0, "kmax_boltzmann": 2.5, "lmax": 200000,
                       "integration_accuracy": 7},
        "camb": {"AccuracyBoost": 1.05},
    }
    scan = {"mcmc_controls": mcmc, "reference_controls": reference,
            "keys": ["integration_accuracy"]}
    raised = table_rules.raised_controls(
        scan=scan,
        name="reference_controls",
        path="scan",
    )
    assert raised == {"accuracyboost": 2.0, "lmax": 200000}
    reference["likelihood"]["kmax_boltzmann"] = 5.0
    with pytest.raises(ValueError, match="k up to"):
        table_rules.raised_controls(
            scan=scan,
            name="reference_controls",
            path="scan",
        )
    reference["likelihood"]["kmax_boltzmann"] = 2.5
    reference["camb"] = {"AccuracyBoost": 2.0}
    with pytest.raises(ValueError, match="changes CAMB"):
        table_rules.raised_controls(
            scan=scan,
            name="reference_controls",
            path="scan",
        )


def test_rung_settings_give_the_matter_power_range(tmp_path):
    """Recover the effective upper wavenumber of each Fisher calculation.

    The theory code may already request more power-spectrum coverage
    than the likelihood needs. Otherwise the likelihood extends the range.
    The table must use both requests when it reports the larger one.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """
    # The input files specify what each calculation actually requested.
    folder = tmp_path / "fom_shear" / "fisher"
    (folder / "higher").mkdir(parents=True)
    (folder / "fom_accuracy.tsv").write_text(
        "# selected Fisher setting: Higher (higher)\n"
        "target\tsetting\tnumerical_settings_file\n"
        "A\tDefault\tnumerical_settings.txt\n"
        "A\tHigher\thigher/numerical_settings.txt\n")
    (folder / "numerical_settings.txt").write_text(
        "likelihood={'accuracyboost': 1.0, 'kmax_boltzmann': 5.0}\nCAMB={'kmax': 10}\n")
    (folder / "higher" / "numerical_settings.txt").write_text(
        "likelihood={'accuracyboost': 3.0, 'kmax_boltzmann': 5.0}\nCAMB={'kmax': 10}\n")
    rungs = table_rules.fom_rung_settings(records=record_finder(tmp_path), probe="shear")
    assert list(rungs) == ["Default", "Higher"]
    # CAMB covers max(kmax, accuracyboost * kmax_boltzmann).
    # With the same kmax of 10, the requests 1 × 5 and 3 × 5 therefore
    # give two different effective limits, 10 and 15 per Mpc.
    assert 10 == table_rules.power_limit(rung=rungs["Default"], where="Default")
    assert 15 == table_rules.power_limit(rung=rungs["Higher"], where="Higher")
    (folder / "higher" / "numerical_settings.txt").write_text("CAMB={'kmax': 10}\n")
    with pytest.raises(ValueError, match="no line likelihood="):
        table_rules.fom_rung_settings(records=record_finder(tmp_path), probe="shear")


# 6. Which emulator points were actually scored?
#
# The emulator predicts theory quantities within a restricted parameter
# range. Points outside that range do not enter pass fractions. The focused
# sample tests the region around the forecast. The broad sample tests the
# wider prior and informs postprocessing.

def test_nested_focused_summary_keeps_broad_and_focused_counts(capsys):
    """The terminal matches the two summaries when focused results arrive first.

    The broad comparison calls the focused comparison before printing its own
    summary. MPI messages and CAMB settings enter the log between the route
    measurements, while skipped points stay out of scored denominators.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # StringIO lets the parser read text as a file. The ANSI sequence \033[0m
    # resets the terminal color and may arrive in front of a useful message.
    log = io.StringIO(
        "Effective matched CAMB settings: {'halofit_version': 'mead2020', "
        "'AccuracyBoost': 1.05, 'k_per_logint': 10, 'kmax': 10, "
        "'nnu': 3.046, 'standard_neutrino_neff': 3.046}\n"
        "\033[0m...camb cosmology 2/25: evaluated\n"
        "camb cosmology 1/25: evaluated\n"
        "1/18 (0,): 2.8 s\n"
        "MPI work for camb (points, seconds) by rank: [(2, 4.1), (1, 3.9)]\n"
        "shear camb: 8.125 s; 24 new points; 1 reused.\n"
        "candidate cosmology 2/25: evaluated\n"
        "shear candidate: 7.250 s; 23 new points; 2 reused.\n"
        "Effective matched CAMB settings: {'halofit_version': 'mead2020', "
        "'AccuracyBoost': 1.05, 'k_per_logint': 10, 'kmax': 10, "
        "'nnu': 3.046, 'standard_neutrino_neff': 3.046}\n"
        "local camb: 5.000 s; 20 new points; 0 reused.\n"
        "local candidate: 4.000 s; 19 new points; 1 reused.\n"
        "18/20 pass delta_chi2 < 0.2; 0 nonfinite\n"
        "median=0.015; maximum=0.32\n"
        "delta_chi2 < 0.2: 18/20\n"
        "delta_chi2 < 1.0: 20/20\n"
        "delta_chi2 < 4.0: 20/20\n"
        "delta_chi2 >= 4: 0/20\n"
        "15/23 pass delta_chi2 < 0.2; 1 nonfinite\n"
        "1 outside emulator support, not scored: model_index [3], failed cuts {}\n"
        "1 outside the sigma8 window [0.7, 0.9] (CAMB sigma8), not scored: "
        "model_index [7]\n"
        "median=0.031; maximum=5.6\n"
        "delta_chi2 < 0.2: 15/23\n"
        "delta_chi2 < 1.0: 21/23\n"
        "delta_chi2 < 4.0: 21/23\n"
        "delta_chi2 >= 4: 1/23\n"
    )
    original_log = log.getvalue()

    show_step(
        stage=7,
        name="emulator_shear",
        ranks=18,
        lines=log,
    )
    output = capsys.readouterr().out

    assert "18 MPI ranks" in output
    assert 1 == output.count("\tEffective matched CAMB settings:\n")
    assert "\t\t'halofit_version': 'mead2020'\n" in output
    assert "\t\t'AccuracyBoost': 1.05\n" in output
    assert "\t\t'k_per_logint': 10\n" in output
    assert "\t\t'kmax': 10\n" in output
    assert "\t\t'nnu': 3.046\n" in output
    assert "\t\t'standard_neutrino_neff': 3.046\n" in output
    assert "Effective matched CAMB settings: {" not in output
    assert "cosmology 1/25" not in output
    assert "cosmology 2/25" not in output
    assert "1/18 (0,)" not in output
    assert "MPI work for" not in output
    assert "43 checked, 42 passed, 1 failed" in output
    assert "25 checked" not in output
    assert "outside emulator support" in output
    assert "outside the sigma8 window" in output
    assert "8.12 s" in output or "8.13 s" in output
    assert "7.25 s" in output
    assert "1 reused" in output

    # The leading tab leaves an empty field. The next five columns are
    # the sample, median, maximum and pass fractions at 0.2 and 1.
    table_rows = {}
    for line in output.splitlines():
        fields = line.split("\t")
        if 6 != len(fields):
            continue
        sample = fields[1].strip()
        if sample in ("Broad prior", "Focused"):
            numbers = []
            for field in fields[2:]:
                numbers.append(field.strip())
            table_rows[sample] = tuple(numbers)

    assert list(table_rows) == ["Broad prior", "Focused"]
    assert ("0.03", "5.60", "15/23", "21/23") == table_rows["Broad prior"]
    assert ("0.01", "0.32", "18/20", "20/20") == table_rows["Focused"]
    assert log.getvalue() == original_log


def test_focused_only_step_with_one_rank(capsys):
    """A separate focused step reports only its own eligible points.

    One focused point exceeds the advisory 0.2 distance but remains a finite
    comparison. The displayed failure count therefore stays zero.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # A focused-only log must not acquire a broad row from a previous summary.
    lines = [
        "Effective matched CAMB settings: {'halofit_version': 'mead2020'}\n",
        "local camb: 2.000 s; 5 new points; 0 reused.\n",
        "local candidate: 1.500 s; 5 new points; 0 reused.\n",
        "4/5 pass delta_chi2 < 0.2; 0 nonfinite\n",
        "median=0.02; maximum=0.31\n",
        "delta_chi2 < 0.2: 4/5\n",
        "delta_chi2 < 1.0: 5/5\n",
        "delta_chi2 < 4.0: 5/5\n",
        "delta_chi2 >= 4: 0/5\n",
    ]
    original_lines = lines.copy()

    show_step(
        stage=7,
        name="emulator_3x2pt_focused",
        ranks=1,
        lines=lines,
    )
    output = capsys.readouterr().out

    assert "1 MPI rank" in output
    assert "5 checked, 5 passed, 0 failed" in output
    assert "4/5" in output
    assert "5/5" in output
    assert "0.02" in output
    assert "0.31" in output
    assert "Broad prior" not in output
    assert "2.00 s" in output
    assert "1.50 s" in output
    assert lines == original_lines


def test_distinct_matched_camb_settings_are_each_shown(capsys):
    """Check that distinct matched CAMB settings each stay visible.

    Repeated identical settings lines from many ranks collapse to one,
    but a line with a different value (AccuracyBoost 2.0) is a different
    measurement condition and must print as its own block. Collapsing it
    with the others would hide that two comparisons ran under different
    CAMB settings.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Give the two calls different CAMB settings. Only exact repeats may collapse.
    lines = [
        "Effective matched CAMB settings: {'AccuracyBoost': 1.05}\n",
        "Effective matched CAMB settings: {'AccuracyBoost': 1.05}\n",
        "Effective matched CAMB settings: {'AccuracyBoost': 2.0}\n",
    ]
    show_step(
        stage=7,
        name="emulator_shear",
        ranks=18,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert 2 == output.count("\tEffective matched CAMB settings:\n")
    assert 1 == output.count("\t\t'AccuracyBoost': 1.05\n")
    assert 1 == output.count("\t\t'AccuracyBoost': 2.0\n")
    assert lines[0].endswith("{'AccuracyBoost': 1.05}\n")


def test_reported_sigma8_zero_rows_and_accuracy_counts(capsys):
    """Check the table when nothing was discarded and both samples scored.

    Rows reporting zero points outside the sigma8 window are pure noise
    and must disappear, while the labeled Broad prior and Focused rows
    keep their rounded medians, maxima and threshold fractions, and the
    checked count sums both samples. A display that printed the zero
    rows would suggest discards that never happened.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Even a sample with no eligible rows needs an explicit count.
    lines = [
        "Effective matched CAMB settings: {'halofit_version': 'mead2020'}",
        "e5_3x2pt camb: 2.8 s; 25 new points; 0 reused.",
        "e5_3x2pt candidate: 3.1 s; 25 new points; 0 reused.",
        "local camb: 2.6 s; 25 new points; 0 reused.",
        "local candidate: 2.9 s; 25 new points; 0 reused.",
        "25/25 pass delta_chi2 < 1.0; 0 nonfinite",
        "0 outside the sigma8 window [0.6, 1.0] (CAMB sigma8), "
        "not scored: model_index []",
        "0 outside the sigma8 window [0.6, 1.0] (CAMB sigma8), "
        "not scored: model_index []",
        "median=0.0798198137; maximum=0.145778432",
        "delta_chi2 < 0.2: 25/25",
        "delta_chi2 < 1.0: 25/25",
        "delta_chi2 < 4.0: 25/25",
        "delta_chi2 >= 4: 0/25",
        "15/25 pass delta_chi2 < 1.0; 0 nonfinite",
        "median=0.607791779; maximum=3.77954135",
        "delta_chi2 < 0.2: 3/25",
        "delta_chi2 < 1.0: 15/25",
        "delta_chi2 < 4.0: 25/25",
        "delta_chi2 >= 4: 0/25",
    ]
    show_step(
        stage=7,
        name="emulator_3x2pt",
        ranks=18,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "50 checked, 50 passed, 0 failed" in output
    assert "sigma8 window" not in output
    assert "Broad prior" in output
    assert "Focused" in output
    assert "0.08\t   0.15" in output
    assert "0.61\t   3.78" in output
    assert "3/25" in output
    assert "15/25" in output
    assert "25/25" in output


def test_early_failure_keeps_cause_and_warning(capsys):
    """An incomplete advisory comparison still exposes its failure cause.

    The model may fail before either score summary exists. The terminal must
    show the failed point, the incomplete reference, and distinct warnings.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # The first error gives the cause. Later launcher messages can obscure it.
    lines = [
        "Effective matched CAMB settings: {'halofit_version': 'mead2020'}\n",
        "camb cosmology 1/25: evaluated\n",
        "\033[0m...candidate cosmology 2/25: FAILED ValueError: "
        "prediction is nonfinite\n",
        "WARNING: one route did not finish\n",
        "WARNING: one route did not finish\n",
        "Incomplete reference: 24/25 requested rows eligible; missing indices [1].\n",
        "Focused setup FAILED RuntimeError: no valid focused rows\n",
        "No eligible finite nonnegative prediction distances.\n",
    ]

    show_step(
        stage=7,
        name="emulator_shear",
        ranks=18,
        lines=lines,
    )
    output = capsys.readouterr().out

    assert "point 2 (EMUL2)" in output
    assert "ValueError: prediction is nonfinite" in output
    assert 1 == output.count("WARNING: one route did not finish")
    assert "Incomplete reference: 24/25" in output
    assert "Focused setup FAILED" in output
    assert "No eligible finite nonnegative prediction distances" in output
    assert "0 checked" not in output


def test_negative_distance_and_mpi_abort(capsys):
    """Check that a negative distance counts as a failure, not a pass.

    Delta chi^2 is a covariance-weighted square and can never be
    negative, so a finite negative median means the comparison itself is
    broken; the display must count the point as failed and keep both the
    "no eligible distances" line and the MPI abort message, which name
    the cause and how the run died.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # A negative squared distance is invalid, even though it is below the limit.
    show_step(
        stage=7,
        name="emulator_shear",
        ranks=18,
        lines=[
            "e5_shear candidate: 2.0 s; 1 new points; 0 reused.",
            "0/1 pass delta_chi2 < 1.0; 0 nonfinite",
            "median=-2; maximum=-2",
            "delta_chi2 < 4.0: 0/1",
            "delta_chi2 >= 4: 0/1",
            "No eligible finite nonnegative prediction distances.",
            "application called MPI_Abort(MPI_COMM_WORLD, 1) - process 1",
        ],
    )
    output = capsys.readouterr().out
    assert "1 checked, 0 passed, 1 failed" in output
    assert "MPI_Abort" in output
    assert "No eligible finite" in output


# 7. What did the MPI ranks finish?
#
# Each MPI rank is a process that may print progress or a failure. A terminal
# summary should show the decision once, preserve the cause of a failure and
# leave the detailed per-rank output in the log. The test strings reproduce
# the actual input format, including tabs and terminal color codes.

def test_openmp_preflight_reports(capsys):
    """Show whether numerical workers can use their assigned cores.

    A rank is one MPI process. Each rank starts a worker with an OpenMP
    team. A correct summary distinguishes a successful placement check,
    an unavailable check and a failure, without dumping every memory address.

    Arguments:
      capsys   = pytest capture of the messages written to the terminal.
    """
    # The log includes the library paths and address, followed by the placement
    # verdict. Only the latter and the concise library names belong on screen.
    libraries = "OpenMP libraries\tCosmoLike libgomp.so.1\tCAMB libgomp.so.1"
    details = [
        "ldd CosmoLike /project/interface.so\n",
        "\tlibgomp.so.1 => /lib/libgomp.so.1 (0x1234)\n",
        libraries + "\n",
        'OpenMP rank 0\t{"child": {"cpus": [1, 2]}}\n',
    ]
    layouts = (
        ("worker_preflight", 18, 5),
        ("survey_preflight", 10, 9),
    )
    for name, ranks, threads in layouts:
        checked = f"OpenMP checked {ranks} ranks × {threads} cores."
        lines = details + [checked + "\n"]
        original = lines.copy()
        show_step(
            stage=0,
            name=name,
            ranks=ranks,
            lines=lines,
        )
        output = capsys.readouterr().out.splitlines()
        assert "Check OpenMP placement" in output[0]
        assert f"{ranks} MPI ranks" in output[0]
        expected = ["\t" + checked]
        if "worker_preflight" == name:
            expected.insert(0, "\t" + libraries)
        assert output[1:] == expected
        assert lines == original

        for message in ("skipped: no affinity API", "FAIL  rank 0 overlaps rank 1",
                        "RuntimeError: wrong number of ranks"):
            show_step(
                stage=0,
                name=name,
                ranks=ranks,
                lines=[message + "\n"],
            )
            assert capsys.readouterr().out.splitlines()[1:] == ["\t" + message]


def test_mpi_reset_runs_before_stage_six_summary(capsys):
    """Check that ANSI reset codes from MPI ranks never hide a line.

    Every rank may print the color-reset escape code, so a line can
    arrive with eighteen of them glued to its front. The line reader must
    strip them and keep the text (here a selected setting and a FAIL
    line), drop the line that is empty after stripping, and leave the
    caller's list unchanged for the log file.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Each of the 18 ranks may reset its terminal color at the same instant.
    resets = "\033[0m" * 18
    lines = [
        resets + "      Selected postprocessing setting: high\n",
        resets + "\n",
        "\033[31mFAIL reference changed\033[0m\n",
    ]
    assert list(_terminal_lines(lines)) == [
        lines[0][len(resets):],
        "FAIL reference changed\n",
    ]
    show_step(
        stage=6,
        name="w0wa_cosmolike_post_shear",
        ranks=18,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "Selected postprocessing setting: high" in output
    assert "FAIL reference changed" in output
    assert "\033[" not in output
    assert "\033[31mFAIL reference changed\033[0m\n" == lines[2]


def test_ee2_terminal_report(capsys):
    """Check the condensed display of a passing EuclidEmulator2 benchmark.

    The raw step mixes the measured EE2_REPORT lines with setup noise
    (JSON configuration, classy notices, file paths). The display must
    build the accuracy count, the Delta chi^2 verdict against its limit
    and the speed table from the report lines, must hide every setup
    line, and must leave the input list unchanged for the log.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Separate timing records describe the serial and threaded EE2 calculations.
    lines = [
        "{\n",
        '  "ordinary_likelihood": "lsst_y1.cosmic_shear",\n',
        '  "bbn_predictor": "PRIMAT_Yp_DH_ErrorMC_2021.dat"\n',
        "}\n",
        "Classy could not be found in your system.\n",
        "Here are some suggestions:\n",
        "NOTICE: Even without classy you can still use EuclidEmulator2\n",
        "        full power spectra, though.\n",
        "  euclidemu2 = /tmp/ee2_test/upstream/euclidemu2.so\n",
        "  original cosmology 10/10\n",
        "/tmp/ee2_test/upstream/ee2_bindata.dat\n",
        "==== survey separator ====\n",
        "EE2_REPORT accuracy\t10\t10\t0.0032\t0.2\n",
        "EE2_REPORT speed\toriginal\tserial\t40.5\t1\n",
        "EE2_REPORT speed\tcocoa1\t1\t30.2\t1.34\n",
        "EE2_REPORT speed\tcocoa4\t4\t12.1\t3.35\n",
        "EE2_REPORT speed\tcocoa8\t8\t8.1\t5\n",
        "EE2_REPORT elapsed\t522.4\n",
    ]
    original = lines.copy()
    show_step(
        stage=3,
        name="ee2_benchmark",
        ranks=1,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "EuclidEmulator2 comparison" in output
    assert "modified and upstream EE2" in output
    assert "10 checked, 10 passed, 0 failed" in output
    assert "Maximum Δχ² 0.0032    required Δχ² < 0.2" in output
    assert "Mean [ms]" in output
    assert "Speed vs upstream" in output
    assert "Upstream EE2" in output
    assert "Cocoa modified" in output
    assert "Elapsed 522.40 s" in output
    assert "boost time separately after warm-up" in output
    for hidden in ("ErrorMC", "Classy", "cosmology 10/10", "ee2_bindata.dat",
                   "separator", "/tmp/", "ordinary_likelihood"):
        assert hidden not in output
    assert lines == original


def test_ee2_failure_keeps_cause(capsys):
    """Check that an EE2 failure keeps its count, verdict and traceback.

    A failing benchmark must show the failed count (9 of 10), the
    Delta chi^2 that broke the limit, and the Python traceback that says
    where, the display may condense a passing run, but a failure needs
    its cause on the terminal.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # The failure explanation must remain visible when normal output is condensed.
    lines = [
        "EE2_REPORT accuracy\t10\t9\t0.25\t0.2\n",
        "EE2_REPORT elapsed\t91.2\n",
        "Traceback (most recent call last):\n",
        '  File "comparison.py", line 260, in compare\n',
        "AssertionError: Modified EE2 fails the survey tolerance 0.2.\n",
    ]
    show_step(
        stage=3,
        name="ee2_benchmark",
        ranks=1,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "10 checked, 9 passed, 1 failed" in output
    assert "Maximum Δχ² 0.25    required Δχ² < 0.2" in output
    assert "Elapsed 91.20 s" in output
    assert "Traceback (most recent call last)" in output
    assert "comparison.py" in output
    assert "AssertionError: Modified EE2 fails" in output


def test_broad_progress(capsys):
    """Check the live progress counter against disordered, repeated events.

    MPI ranks emit NATIVE_START/NATIVE_FINISH markers in whatever order
    they finish, and a marker can appear twice. The streaming reader must
    count each trial once, report the plan (25 broad points, 2 trials),
    pass a real warning through as a line, and hide the per-point chatter.
    A double-counted finish would report a run complete while a rank
    still works.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Yield sends one event per request. The pause is longer than the reporting
    # interval so the display has time to show the half-complete state.
    def events():
        """Send each event when the display requests its next line."""
        yield "NATIVE_START 0 2\n"
        yield "NATIVE_PLAN 25 2 shear_nla shear_tatt\n"
        yield "NATIVE_START 1 2\n"
        yield "NATIVE_FINISH 1 2\n"
        yield "NATIVE_FINISH 1 2\n"
        yield "  shear_tatt: building the model at (0, 1, 1, 1) ...\n"
        time.sleep(0.04)
        yield "WARNING delayed worker\n"
        yield "NATIVE_FINISH 0 2\n"

    assert list(scan_lines(events(), interval=0.01)) == ["WARNING delayed worker\n"]
    output = capsys.readouterr().out
    assert "25 broad points" in output
    assert "1/2 trials complete (50%) · 1 in progress" in output
    assert 1 == output.count("2/2 trials complete")


def test_summary_keeps_failures(capsys):
    """Check that routine install lines hide while errors and totals show.

    "Installed" and "Wrote" lines are bookkeeping and belong in the log;
    the WARNING, the ERROR with its file, and the total elapsed seconds
    must reach the terminal. The elapsed time stays in seconds (no
    minutes conversion), and the source stream keeps its full text.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Treat this string like a step log. Keep errors even when ordinary progress
    # lines are hidden.
    lines = io.StringIO(
        "Installed /path/one.yaml\nWrote /path/file.npz\n"
        "WARNING: atypical inputs\nERROR: could not read /path/other.yaml\n"
        "Total standalone Fisher calibration: 414.000 s\n"
    )
    show_step(
        stage=1,
        name="fisher_summary_emulator_shear",
        ranks=18,
        lines=lines,
    )
    result = capsys.readouterr().out
    assert "one.yaml" not in result
    assert "file.npz" not in result
    assert "other.yaml" in result
    assert "WARNING" in result
    assert "414.00 s" in result
    assert " min " not in result
    assert "Installed" in lines.getvalue()


def test_nonlimber_summary(capsys):
    """Check the display of the non-Limber selection and stability lines.

    The producer writes "cap" for the non-Limber multipole limit; the
    display must say ℓ_max in prose (the skill's naming rule), show the
    stability comparison as "600 vs 800", round the Delta chi^2 values
    for reading, and list the selected settings one per line.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # The condensed report must show the selected projection and the worst error.
    show_step(
        stage=2,
        name="nonlimber_focused",
        ranks=18,
        lines=[
            "# selected MCMC setting: lmax_nonlimber 225, nonlimber_tolerance_gg 0.001",
            "# Lambda-CDM example setting: maximum delta chi2 0.01426 over the 25 "
            "focused points against cap 800 with both exits off",
            "# reference stability: cap 600 against the reference cap 800 "
            "(both exits off): maximum delta chi2 0.0006121 over the 25 points, "
            "median 0.0001107",
        ],
    )
    result = capsys.readouterr().out
    assert "25 focused points" in result
    assert "ℓ_max 600 vs 800" in result
    assert "cap " not in result
    assert "0.00061" in result
    assert "0.00011" in result
    assert "225\n        nonlimber_tolerance_gg" in result


def test_fisher_forecast_and_stability(capsys):
    """Check the Fisher FoM targets, ladder table and stability display.

    _fom_targets must add the conditional LCDM figure of merit only when
    the center sits at w0 = -1, wa = 0, and otherwise explain why it is
    skipped, stating the actual w0 and wa. The ladder table shows, for
    each refinement row, the FoM change from the preceding row, and the
    selection is explained against the stricter settings; the display
    must show those percentage changes, count the skipped target
    separately, and name the selected setting.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # The second coordinate is w0 + wa. Equal first and second coordinates
    # therefore give wa = 0. Only w0 = -1 also gives the LCDM target.
    names = ["w", "w0pwa", "As_1e9", "omegam"]
    targets, note = fisher._fom_targets(names=names, center=[-0.9, -0.9, 2.1, 0.3])
    assert 2 == len(targets)
    assert "w₀ = -0.9, wₐ = 0" in note
    lcdm, message = fisher._fom_targets(names=names, center=[-1., -1., 2.1, 0.3])
    assert 3 == len(lcdm)
    assert not message
    info = {}
    for label, pair, kept in targets:
        info[label] = {"pair": pair, "kept": kept}
    fisher._print_default_foms(
        matrix=np.eye(4),
        names=names,
        targets=info,
    )
    # The first three entries set CosmoLike's table boost, integration
    # level and radial sampling. The last two are CAMB's accuracy boost
    # and transfer samples per logarithmic wavenumber interval.
    controls = [
        (1, 0, 1, 1.05, 10),
        (2, 4, 1, 2, 50),
        (3, 5, 1, 3, 75),
        (4, 6, 1, 4, 100),
    ]
    labels = ["Default", "Higher", "Highest", "Highest+1"]
    rows = []
    for index, shift in enumerate((None, 0.01, 0.014, 0.018)):
        shifts = None
        if shift is not None:
            values = {}
            for key, pair, kept in targets:
                values[key] = (",".join(pair), shift)
            shifts = {"targets": values, "note": note}
        rows.append((labels[index], controls[index], shifts, "settings.txt"))
    # Synthetic shifts are fractions of Default. A candidate is compared
    # with every stricter setting relative to its own figure of merit.
    stage_labels = {}
    for label in labels:
        stage_labels[label] = label
    table, failed = fisher._fom_accuracy_table(
        stage_rows=rows,
        stage_labels=stage_labels,
        tolerance=0.01,
    )
    assert not failed
    assert "# selected Fisher setting: Higher" in table
    text = capsys.readouterr().out
    assert "2 checked, 2 passed, 0 failed, 1 skipped" in text
    # Higher is the first eligible row after Default. Its largest shift
    # is 100 × (1.018 - 1.010) / 1.010 = 0.7921%, below the 1% tolerance.
    # For Highest the final step is 100 × (1.018 - 1.014) / 1.014.
    assert "0.7921%" in text
    assert "0.3945%" in text
    assert "w₀ and wₐ" in text
    assert "Selected Higher" in text


def test_native_parts_count_once(capsys):
    """Check that a trial counts as complete only when both halves finished.

    A trial's work is split over ranks, so two NATIVE_START/FINISH pairs
    with different starting rows belong to one trial, and the helper rank
    can finish before the main one. The display must not report the
    trial complete after the first pair (nor after a repeated finish),
    and must count it exactly once after the second; rank timings and
    unittest chatter stay in the log.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Each marker gives trial index, number of trials, first row and part count.
    # The part starting at row 13 reports its finish twice before the
    # part starting at row 0 finishes. Together they count as one trial.
    events = [
        "NATIVE_PLAN 25 1 3x2pt_tatt",
        "NATIVE_START 0 1 13 2",
        "NATIVE_FINISH 0 1 13 2",
        "NATIVE_FINISH 0 1 13 2",
        "NATIVE_START 0 1 0 2",
        "MPI work for native rank 1: 319.314 s before gather, 1 assignments",
        "Ran 1 test in 1342.481s",
        "ok",
        "OK",
    ]
    show_step(
        stage=2,
        name="integration_scan",
        ranks=18,
        lines=events,
    )
    partial = capsys.readouterr().out
    assert "1/1 trials complete" not in partial
    assert "before gather" not in partial
    assert "1342" not in partial
    show_step(
        stage=2,
        name="integration_scan",
        ranks=18,
        lines=events + ["NATIVE_FINISH 0 1 0 2"],
    )
    assert 1 == capsys.readouterr().out.count("1/1 trials complete")


def test_grid_verbosity(capsys):
    """Check the grid-scan display against eighteen ranks of repetition.

    Every rank prints the same plan and configuration lines; the display
    must state the sample ("25 broad points") once, hide the plan,
    configuration and table rows, and still keep the selected
    postprocessing setting and every [warn]/[fatal]/[critical] line.
    Pure bookkeeping steps (installs, figure writes) must print no file
    names at all.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # The terminal needs the chosen grid. Individual point evaluations stay in the log.
    lines = [
        "plan: fastpt on shear_tatt, broad sample, 25 points (file), settings [1,2]",
        "CAMB: halofit_version mead2020",
        "likelihood: accuracyboost 1",
    ] * 18
    lines += [
        "| (16, 1) | finer reference: the reference's own error, no limit | 0.1 |",
        "# selected postprocessing setting: fastpt_refinement 1, "
        "internal_accuracyboost 1",
        "[warn] keep this",
        "[fatal] keep this",
        "[critical] keep this",
    ]
    show_step(
        stage=2,
        name="grid_broad_fastpt_shear",
        ranks=18,
        lines=lines,
    )
    text = capsys.readouterr().out
    assert 1 == text.count("25 broad points")
    assert "plan:" not in text
    assert "CAMB:" not in text
    assert "likelihood:" not in text
    assert "finer reference" not in text
    assert 3 == text.count("keep this")
    assert "fastpt_refinement" in text
    assert "internal_accuracyboost" in text
    show_step(
        stage=2,
        name="grid_install",
        ranks=1,
        lines=["installed file.txt"] * 16,
    )
    show_step(
        stage=2,
        name="grid_plot",
        ranks=1,
        lines=["figure written: file.png"],
    )
    assert "file." not in capsys.readouterr().out


def test_bias_terminal(capsys):
    """Check the display of the non-Limber bias comparisons.

    The radial and engine comparisons print one summary per pair of
    methods; the display must keep those four comparisons, labeled by
    point category (Broad 3, Focused 29), and hide the per-point BEGIN/
    END chatter and the native cap settings. The bias comparison must
    count the 25 points, print one FAIL that names the failing focused
    point, and report the broad maximum separately.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """

    # FKEM and SVD are two ways of computing galaxy clustering beyond Limber.
    # Compare both at two radial resolutions before checking the printed summary.
    _print_radial_comparison(
        indices=[3, 29],
        base=1,
        high=2,
        scores={
            "fkem_radial1__svd16_radial1": [0.01788386, 0.00243733],
            "fkem_radial2__svd16_radial2": [0.01788885, 0.00242279],
            "fkem_radial1__fkem_radial2": [0.00004893, 0.00073584],
            "svd16_radial1__svd16_radial2": [0.00004943, 0.00077170],
        },
    )
    lines = [
        "BEGIN fkem_radial1 point 29",
        "Native FKEM/SVD caps, SVD switch and rank: (250, 250, 0, 5)",
        "END fkem_radial1 point 29",
    ] + capsys.readouterr().out.splitlines()
    show_step(
        stage=2,
        name="bias_radial",
        ranks=1,
        lines=lines,
    )
    text = capsys.readouterr().out
    assert "BEGIN" not in text
    assert "caps" not in text
    assert "Broad 3" in text
    assert "Focused 29" in text
    assert "4.89e-05" in text
    assert "0.000772" in text
    values = np.zeros((1, 50))
    values[0, 3] = 0.4
    values[0, 29] = 0.2
    _print_bias_comparison(
        pairs=[("fkem", "svd16", 0)],
        scores=values,
        limit=0.2,
    )
    text = capsys.readouterr().out
    assert "25 checked, 24 passed, 1 failed" in text
    assert 1 == text.count("FAIL ")
    assert "focused point 29" in text
    assert "Broad maximum Δχ² = 0.4" in text


def test_mpi_pytest_summary(capsys):
    """Check that a pytest summary repeated by every rank counts once.

    All 18 ranks run the same tests and print the same pytest summary
    line, so the display must report the counts once, take the duration
    of the last (slowest) rank, and drop the "deselected" noise. A
    failure on any rank must surface as a WARNING with the failed count,
    never as "0 failed".

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # These ranks repeat the same outcome. Counting every copy would multiply
    # the number of checks by 18.
    lines = ["...  [100%]2 passed, 16 deselected in 20.37s\n"] * 17
    lines.append("2 passed, 16 deselected in 22.16s\n")
    show_step(
        stage=4,
        name="nmodels",
        ranks=18,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "2 checked, 2 passed, 0 failed in 22.16 s" in output
    assert "deselected" not in output
    assert 1 == output.count("passed")
    lines[-1] = "1 failed, 1 passed, 16 deselected in 22.16s\n"
    show_step(
        stage=4,
        name="nmodels",
        ranks=18,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "WARNING" in output
    assert "1 failed" in output
    assert "0 failed" not in output


def test_stage_five_costs(capsys):
    """Check the cost-measurement display under leading ANSI reset codes.

    The paired cost lines (Delta chi^2 plus CAMB + CosmoLike and
    CosmoLike-only seconds) arrive with rank reset codes glued to their
    front and must still be recognized, labeled by stage (MCMC,
    Postprocessing) and shown with their timings; warnings and [error]
    lines pass through, the parameter dump stays in the log, and the
    input list is unchanged.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # The displayed ratio uses the complete cost of the reference as its denominator.
    lines = [
        "Target: {many parameters}",
        "\033[0m" * 3 + "ordinary: delta chi2 = 1.01547; "
        "CAMB + CosmoLike 2.247 s, CosmoLike 0.1199 s",
        "\033[0m" * 15 + "native L0(4,1,1): delta chi2 = 0.0813264; "
        "CAMB + CosmoLike 2.273 s, CosmoLike 0.124 s",
        "\033[36mreference: delta chi2 = 0; "
        "CAMB + CosmoLike 30.85 s, CosmoLike 7.124 s\033[0m",
        "\033[0mWARNING unstable timing",
        "\033[0m[error] missing measurement",
    ]
    original_lines = lines.copy()
    show_step(
        stage=5,
        name="cost_base",
        ranks=18,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "many parameters" not in output
    assert "MCMC" in output
    assert "1.02" in output
    assert "2.247" in output
    assert "Postprocessing" in output
    assert "0.0813" in output
    assert "2.273" in output
    assert "30.85" in output
    assert "7.124" in output
    assert "WARNING" in output
    assert "[error]" in output
    assert lines == original_lines


def test_stage_five_reference_stability(capsys):
    """Check that the reference-stability line survives a leading reset code.

    The refined-reference stability check prints one line comparing the
    x4 and x8 boosts; the display must show the comparison and its
    rounded Delta chi^2 even when a rank's reset code precedes the text.
    Losing this line would hide the only evidence that the reference
    itself is stable.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Strip terminal formatting before reading the difference between references.
    line = ("\033[0mReference local×4 stability Δχ²=3.50794e-08; "
            "finer local×8 timed at 5 OMP")
    show_step(
        stage=5,
        name="cost_refined",
        ranks=18,
        lines=[line],
    )
    output = capsys.readouterr().out
    assert "×4 vs ×8" in output
    assert "3.51e-08" in output


def test_w0wa_worker_errors(capsys):
    """Check that identical tracebacks from many ranks print once.

    All 18 ranks fail the same preflight check and print the same
    traceback; the display must show that cause once, without the long
    file paths, while a warning and a traceback with a different cause
    still appear. Eighteen copies of one traceback would bury the second,
    different failure.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Errors may arrive from several workers. Keep each distinct cause.
    lines = [
        "Traceback (most recent call last):",
        '  File "/long/path/test.py", line 221, in dependencies',
        "    _validate_test_threads()",
        "ValueError: OMP_NUM_THREADS='1'",
    ] * 18
    lines.extend(["  [warn] critical issue", "RuntimeError: different cause"])
    show_step(
        stage=6,
        name="w0wa_preflight",
        ranks=18,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert 1 == output.count("OMP_NUM_THREADS")
    assert "long/path" not in output
    assert "different cause" in output
    assert "critical issue" in output


def test_w0wa_baseline_display(capsys):
    """Check the broad-baseline display for both probes.

    Broad points above 0.2 are diagnostics that guide postprocessing,
    not hard failures of the run, and the display must say so while
    still counting them (3 of 21, equality at the limit included) and
    showing the maximum against the requirement. Real warnings and FAIL
    lines pass through; the long reference file name stays in the log.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Broad failures inform reprocessing. They must not veto the sampling setting.
    for probe, label in (("shear", "Cosmic shear"), ("3x2pt", "3×2pt")):
        show_step(
            stage=6,
            name=f"w0wa_lcdm_baseline_{probe}",
            ranks=7,
            lines=[
                f"{probe}: results.json, preflight receipt and broad reference "
                "(long-reference-file.npz) match the current computation",
                f"{probe} broad baseline: 3 of 21 above 0.2 ; maximum 0.8442814023",
                "WARNING: broad threshold reached",
                "FAIL preflight receipt changed",
            ],
        )
        output = capsys.readouterr().out
        assert label in output
        assert "7 MPI ranks" in output
        assert "21 checked, 18 passed, 3 failed" in output
        assert "Maximum Δχ² 0.84" in output
        assert "Required Δχ² < 0.2" in output
        assert "Broad points guide postprocessing" in output
        assert "long-reference-file" not in output
        assert "WARNING: broad threshold reached" in output
        assert "FAIL preflight receipt changed" in output


def test_w0wa_table1_display(capsys):
    """Check the postprocessing-table display: counts, timing wording, reuse.

    The table step prints broad and focused counts, cost ratios measured
    only as a report (never Table 1 timings), and which rows were reused
    from an earlier record. The display must keep those statements and
    caveats, mark reused timings as coming from an earlier run, pass
    unfamiliar diagnostics, warnings and errors through, and hide the
    raw setting dictionaries. Dropping a caveat would present report-only
    ratios as committed timings.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # An upper bound on integration error requires a sufficiently fine comparison.
    # Report the distances and failing counts. The full lists of CAMB
    # and CosmoLike settings should appear only in the detailed log.
    for probe in ("shear", "3x2pt"):
        show_step(
            stage=6,
            name=f"w0wa_table1_{probe}",
            ranks=12,
            lines=[
                f"{probe} LCDM postprocessing floor: "
                "{'integration_accuracy_ss': 4.0, 'lmax': 50000}",
                f"{probe} Table 1 setting, likelihood keys that differ from MCMC: "
                "{'integration_accuracy_ss': 4.0, 'lmax': 200000}; "
                "CAMB AccuracyBoost 2, k_per_logint 50, kmax 50",
                "# broad: largest delta chi2 0.2, median 0.0031949, "
                "points >= 0.2: 1 of 23",
                "# focused: largest delta chi2 0.013151, median 0.000141, "
                "points >= 0.2: 0 of 19",
                "# time over the MCMC setting at the broad points (report only, "
                "3 OpenMP threads): CosmoLike 5.06 (ratio of the means), "
                "CAMB 13.2 (median of the per-point ratios), CosmoLike + CAMB "
                "13 (median of the per-point ratios)",
                "# not the timing count 5: these ratios are not Table 1 timings",
                "# rows kept from the previous record (same setting, finer reference "
                "and focused points): every focused row; their times come from that run",
                f"{probe}: 19 rows kept from the record; broad rows evaluated: [1, 4]",
                "# unfamiliar diagnostic: inspect this",
                "# WARNING: reference changed",
                "ERROR: failed to open output",
            ],
        )
        output = capsys.readouterr().out
        assert "12 MPI ranks" in output
        assert "at least as strict as ΛCDM" in output
        assert "integration_accuracy_ss" not in output
        assert "k_per_logint" not in output
        assert "23 checked, 22 passed, 1 failed" in output
        assert "Maximum Δχ² ≥ 0.2" in output
        assert "19 checked, 19 passed, 0 failed" in output
        assert "Median Δχ² 0.0032" in output
        assert "Maximum Δχ² 0.013" in output
        assert "ΛCDM MCMC on broad w0wa points" in output
        assert "5.06×" in output
        assert "not Table 1 timings" in output
        assert "19 rows reused" in output
        assert "timings from an earlier run" in output
        assert "unfamiliar diagnostic" in output
        assert "WARNING" in output
        assert "ERROR: failed to open output" in output


def test_w0wa_retime_titles_show_actual_ranks(capsys):
    """Check that the retiming headings state the caller's actual rank count.

    The retiming step runs its timing on one rank across settings, and
    the heading must say so with the rank count the caller supplied (9,
    or the singular "1 MPI rank"), for each retiming variant. A
    hard-coded count would misdescribe how a timing was taken.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # The launcher can assign a whole team or a subgroup to one probe.
    names = ("w0wa_retime_both", "w0wa_retime_shear", "w0wa_retime_3x2pt")
    for name in names:
        show_step(
            stage=6,
            name=name,
            ranks=9,
            lines=["WARNING timing changed"],
        )
        output = capsys.readouterr().out
        assert "9 MPI ranks" in output
        assert "one rank across settings" in output
        assert "WARNING timing changed" in output
    show_step(
        stage=6,
        name="w0wa_retime_both",
        ranks=1,
        lines=[],
    )
    assert "1 MPI rank" in capsys.readouterr().out


def test_ee2_report_names_each_failing_cosmology(capsys):
    """Check that every failing EE2 cosmology is named, whichever check failed.

    The benchmark compares both the full-precision and the printed
    vectors; here cosmology 2 fails the first and cosmology 9 the
    second. The report and its display must count both failures and
    print one FAIL line per failing cosmology, numbered as the input
    rows are, so the user knows which cosmology to rerun.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """

    # Give the two comparisons different failing rows. Equality with 0.2 fails.
    timings = {}
    teams = (
        ("original", None),
        ("cocoa1", 1),
        ("cocoa4", 4),
        ("cocoa8", 8),
    )
    for name, threads in teams:
        timings[name] = {"omp_max_threads": threads, "mean_seconds": 0.001}
    full = np.zeros(10)
    printed = np.zeros(10)
    full[1] = 0.2
    printed[8] = 0.45
    report_measurements(
        distances=full,
        printed=printed,
        timings=timings,
        tolerance=0.2,
    )
    lines = capsys.readouterr().out.splitlines()
    show_step(
        stage=3,
        name="ee2_benchmark",
        ranks=1,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "10 checked, 8 passed, 2 failed" in output
    assert "FAIL EE2 cosmology 2 " in output
    assert "FAIL EE2 cosmology 9 " in output
    assert 2 == output.count("FAIL EE2 cosmology")


def test_fiducial_ranks_and_warnings(capsys):
    """Check the fiducial-pytest totals across ranks with disjoint work.

    The ranks run disjoint test subsets (12, 9 and 0 tests), so the
    display must add the pytest summaries (19 checked) instead of taking
    one rank's line. A repeated scikit-learn version warning must be
    condensed to one readable sentence, and routine emulator notices,
    progress bars and documentation links stay in the log.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # The ranks receive disjoint tests here. Add their counts, but print a
    # repeated warning once even if several ranks issue it.
    warning = (
        "  InconsistentVersionWarning: Trying to unpickle estimator PCA "
        "from version 1.9.0 when using version 1.6.1. This might lead to problems."
    )
    lines = [
        "Fiducial tests per rank: [12, 9, 0]",
        "ss...............                   [100%]",
        "12 passed, 178 deselected in 2.80s",
        "====================== warnings summary =======================",
        "data_vector/test_emul2.py::test_providers[EXAMPLE_EMUL2_EVALUATE1.yaml]",
        warning,
        warning,
        "  EmulatorWarning: [emulmps] Boost model covers k <= 48.64 1/Mpc, "
        "linear model k <= 100: using both on the common range.",
        "  EmulatorWarning: [emulmps] Nonlinear boost model loaded from /a/model.keras",
        "-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html",
        "7 passed, 2 skipped, 181 deselected, 32 warnings in 61.45s (0:01:01)",
    ]
    show_step(
        stage=3,
        name="fiducial_pytest",
        ranks=3,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "19 checked, 19 passed, 0 failed, 2 skipped in 61.45 s" in output
    assert 1 == output.count("PCA saved with scikit-learn 1.9.0, loaded with 1.6.1")
    assert "deselected" not in output
    assert "EXAMPLE_EMUL2" not in output
    assert "model.keras" not in output
    assert "https://" not in output
    assert "Boost model covers" not in output
    assert "shared range" not in output
    assert "[100%]" not in output
    assert "warnings summary" not in output


def test_emulator_notices_stay_in_log_and_failures_show(capsys):
    """Check that emulator notices hide, while an emulator FAIL shows.

    The emulmps load notices are routine and stay in the log, but a line
    that starts with FAIL must reach the terminal even when its text
    looks like one of the hidden notices. The input list stays unchanged
    so the log keeps the notices.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # A model-loading notice and a calculation failure have different consequences.
    lines = [
        "EmulatorWarning: [emulmps] Boost model covers k <= 48.64 1/Mpc, "
        "linear model k <= 100: using both on the common range.\n",
        "EmulatorWarning: [emulmps] Nonlinear boost model loaded from /a/model.keras\n",
        "FAIL EmulatorWarning: [emulmps] model prediction is nonfinite\n",
    ]
    original = lines.copy()
    show_step(
        stage=3,
        name="thread_checks_shear",
        ranks=2,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "Boost model covers" not in output
    assert "model.keras" not in output
    assert "FAIL EmulatorWarning: [emulmps] model prediction is nonfinite" in output
    assert lines == original


def test_fiducial_failure_and_incomplete_results(capsys):
    """Check that missing rank summaries never read as a passing step.

    With two ranks announced but only one pytest summary present (and a
    progress bar showing an F), the display must report the step as
    incomplete with a visible failure, never "0 failed". Once the second
    rank's summary and the failed test's lines arrive, it must show the
    combined counts, the failing test name and its assertion message.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # A progress bar is not a final result. A missing rank summary leaves the
    # overall outcome unknown, even if every other rank passed.
    lines = [
        "Fiducial tests per rank: [2, 1]",
        "1 passed, 2 deselected in 0.80s",
        "...........F....                    [100%]",
    ]
    show_step(
        stage=3,
        name="fiducial_pytest",
        ranks=2,
        lines=lines,
    )
    partial = capsys.readouterr().out
    assert "Incomplete fiducial" in partial
    assert "0 failed" not in partial
    assert "failure" in partial

    lines.extend([
        "E           AssertionError: missing prediction",
        "FAILED test_vectors.py::test_repeat - AssertionError: missing prediction",
        "1 failed, 1 passed, 1 deselected in 10.20s",
    ])
    show_step(
        stage=3,
        name="fiducial_pytest",
        ranks=2,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "3 checked, 2 passed, 1 failed" in output
    assert "test_repeat" in output
    assert "missing prediction" in output
    assert "Incomplete" not in output


def test_fastpt_counts_only_root_checks(capsys):
    """Check the FAST-PT counts when only rank zero checks the references.

    Both ranks compute the same sweeps but only rank zero compares them
    with the references, so its larger pytest summary (5 passed) is the
    step's count and the helper rank's lines are noise. A failure must
    turn into a WARNING, and a run where rank zero's summary never
    arrived must read as incomplete, not as passing.

    Arguments:
      capsys = pytest capture of the printed report and errors.
    """
    # Only the rank collecting FAST-PT comparisons owns the combined verdict.
    lines = [
        "MPI test rank 1  test_error_budget  setup 2 s  call 0 s  teardown 0 s",
        "MPI FAST-PT rank 1  45 comparisons  98.000 s before gather",
        "3 passed in 102.10s (0:01:42)",
        "5 passed in 103.22s (0:01:43)",
    ]
    show_step(
        stage=3,
        name="fastpt_high",
        ranks=2,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "FAST-PT tests\t5 checked, 5 passed, 0 failed in 103.22 s" in output
    assert "rank 1" not in output
    assert "test_error_budget" not in output

    lines[-1] = "1 failed, 4 passed in 103.22s (0:01:43)"
    show_step(
        stage=3,
        name="fastpt_high",
        ranks=2,
        lines=lines,
    )
    output = capsys.readouterr().out
    assert "WARNING" in output
    assert "0 failed" not in output

    show_step(
        stage=3,
        name="fastpt_default",
        ranks=2,
        lines=lines[:-1],
    )
    output = capsys.readouterr().out
    assert "Incomplete" in output
    assert "0 failed" not in output


# 8. Which file should receive the selected setting?
#
# Cobaya first reads the shared likelihood class YAML. An example can inherit
# a setting simply by omitting it, or override it with its own value.
# A class change reaches every example that inherits the key.

def _project(folder):
    """Give two example files a common likelihood class and no local boost.

    The examples differ in dark energy, but both read their accuracyboost
    from likelihood/shear.yaml until one supplies an explicit value.

    Arguments:
      folder   = directory for the temporary likelihood and example files.
    """
    # The likelihood file owns the shared default. Both examples initially inherit it.
    (folder / "likelihood").mkdir()
    (folder / "mcmc").mkdir()
    (folder / "likelihood/shear.yaml").write_text("accuracyboost: 1\n")
    for example, dark_energy in (
        ("fixed.yaml", "value: -1"),
        ("mcmc/EXAMPLE_MCMC3.yaml", "prior: {min: -2, max: 0}"),
    ):
        (folder / example).write_text(
            f"params:\n  w:\n    {dark_energy}\n"
            "likelihood:\n  survey.shear:\n    lmax: 50000\n"
        )


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("absent_current", [False, True])
def test_inherited_keys_follow_selection_owner(
    tmp_path,  # private directory supplied by pytest
    separate,  # use distinct dark-energy selections
    absent_current,  # report uses None for an unstated independent key
):
    """Write a shared accuracy choice once and keep an independent override.

    The fixed model is LCDM. The second example samples dark energy.
    In separate selections, WORKING_EXCLUDED lists examples that must
    keep their own setting. Here that includes the varying model.
    In the joint selection the prior on w identifies the varying model
    as the owner of the shared value. The fixed model gets the override.

    Arguments:
      tmp_path = private run directory supplied by pytest.
      separate = True for separate sampling choices, False for the joint rule.
    """
    # A fixed example has w = -1. The second samples w. An explicit override
    # protects its independent choice when the shared class value changes.
    _project(tmp_path)
    fixed = "fixed.yaml"
    varying = "mcmc/EXAMPLE_MCMC3.yaml"
    # With separate selections the fixed example sets the class default.
    # Otherwise reverse the two roles. In both cases only the independent
    # example should carry an explicit accuracyboost value.
    if separate:
        class_owner, override = fixed, varying
        examples = settings.WORKING_EXCLUDED
    else:
        class_owner, override = varying, fixed
        examples = None
    # Separate w0wa selections report absent overrides as None. Joint
    # selections report the effective inherited value for the same key.
    current = "None" if separate and absent_current else "1"
    report = tmp_path / "recommended_settings.tsv"
    report.write_text(
        "\t".join(settings.WORKING_REPORT_COLUMNS) + "\n"
        f"{class_owner}\tlikelihood/survey.shear\taccuracyboost\t1\t2\tclass\n"
        f"{override}\tlikelihood/survey.shear\taccuracyboost\t{current}\t3\toverride\n"
    )
    made, refused = settings.apply_report(
        report=report,
        project=tmp_path,
        separate_examples=examples,
    )
    assert 2 == len(made)
    assert not refused
    assert 2 == yaml_load_file(str(tmp_path / "likelihood/shear.yaml"))["accuracyboost"]
    for example in (fixed, varying):
        block = yaml_load_file(str(tmp_path / example))["likelihood"]["survey.shear"]
        if example == override:
            assert "accuracyboost" in block
            assert 3 == block["accuracyboost"]
        else:
            assert "accuracyboost" not in block


def test_report_names_unmeasured_inheritance(tmp_path, capsys):
    """Name an unmeasured inheritor after a real class write."""
    _project(tmp_path)
    baseline = tmp_path / "tests/baseline_yamls"
    baseline.mkdir(parents=True)
    for name in ("fixed.yaml", "other.yaml"):
        (tmp_path / name).write_text((tmp_path / "fixed.yaml").read_text())
        (baseline / name).write_text((tmp_path / name).read_text())
    (tmp_path / "other.yaml").write_text(
        "params:\n  w:\n    value: -1\nlikelihood:\n  survey.shear:\n"
    )
    report = tmp_path / "recommended_settings.tsv"
    report.write_text(
        "\t".join(settings.WORKING_REPORT_COLUMNS) + "\n"
        "fixed.yaml\tlikelihood/survey.shear\taccuracyboost\t1\t2\tselection\n"
    )
    made, refused = settings.apply_report(report=report, project=tmp_path,
                                           separate_examples=settings.WORKING_EXCLUDED)
    assert len(made) == 1 and not refused
    output = capsys.readouterr().out
    assert (f"INHERITS: {tmp_path / 'other.yaml'} uses accuracyboost=2 from "
            f"{tmp_path / 'likelihood/shear.yaml'}") in output


def test_report_recognizes_selected_sibling_through_checkout_alias(tmp_path, capsys):
    """An explicit 2x2pt recommendation suppresses the sibling warning."""
    _project(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    report = tmp_path / "recommended_settings.tsv"
    rows = ["file\tblock\tkey\tcurrent\trecommended\tselection"]
    for probe, boost in (("3x2pt", 2), ("2x2pt", 3)):
        path = alias / f"likelihood/combo_{probe}.yaml"
        path.write_text("accuracyboost: 1\n")
        rows.append(f"{path}\t(top level)\taccuracyboost\t1\t{boost}\tselection")
    report.write_text("\n".join(rows) + "\n")
    made, refused = settings.apply_report(report=report, project=alias)
    assert len(made) == 2 and not refused
    assert "NOTE:" not in capsys.readouterr().out


def test_report_notes_unselected_sibling_class(tmp_path, capsys):
    """Warn about a public class sibling after updating the 3x2pt class."""
    _project(tmp_path)
    (tmp_path / "likelihood/combo_3x2pt.yaml").write_text("accuracyboost: 1\n")
    (tmp_path / "likelihood/combo_2x2pt.yaml").write_text("accuracyboost: 1\n")
    (tmp_path / "fixed.yaml").write_text(
        "params:\n  w:\n    value: -1\n"
        "likelihood:\n  survey.combo_3x2pt:\n    lmax: 50000\n"
    )
    report = tmp_path / "recommended_settings.tsv"
    report.write_text(
        "\t".join(settings.WORKING_REPORT_COLUMNS) + "\n"
        "fixed.yaml\tlikelihood/survey.combo_3x2pt\taccuracyboost\t1\t2\tselection\n"
    )
    made, refused = settings.apply_report(report=report, project=tmp_path,
                                           separate_examples=settings.WORKING_EXCLUDED)
    assert len(made) == 1 and not refused
    output = capsys.readouterr().out
    assert (f"NOTE: {tmp_path / 'likelihood/combo_2x2pt.yaml'} "
            "keeps accuracyboost=1") in output


@pytest.mark.parametrize("live_value, expected", [(2, "unchanged"), (4, "refused")])
def test_report_warnings_require_written_class(tmp_path, capsys, live_value, expected):
    """Suppress inheritance and sibling notices when no class value was written."""
    _project(tmp_path)
    baseline = tmp_path / "tests/baseline_yamls"
    baseline.mkdir(parents=True)
    (baseline / "fixed.yaml").write_text((tmp_path / "fixed.yaml").read_text())
    (baseline / "other.yaml").write_text((tmp_path / "fixed.yaml").read_text())
    (tmp_path / "other.yaml").write_text((tmp_path / "fixed.yaml").read_text())
    (tmp_path / "likelihood/shear.yaml").write_text(f"accuracyboost: {live_value}\n")
    report = tmp_path / "recommended_settings.tsv"
    report.write_text(
        "\t".join(settings.WORKING_REPORT_COLUMNS) + "\n"
        "fixed.yaml\tlikelihood/survey.shear\taccuracyboost\t1\t2\tselection\n"
    )
    made, refused = settings.apply_report(
        report=report, project=tmp_path,
        separate_examples=settings.WORKING_EXCLUDED,
    )
    assert not made
    assert bool(refused) == (expected == "refused")
    output = capsys.readouterr().out
    assert "INHERITS:" not in output and "NOTE:" not in output


def test_conflicting_class_defaults_write_nothing(tmp_path):
    """Detect incompatible choices before changing either example.

    Two examples inherit one value from the class YAML. Writing the last
    recommendation would silently change the other example. The original
    shared value must survive the refusal.

    Arguments:
      tmp_path = private run directory supplied by pytest.
    """
    # Write two different recommendations for the very same shared value.
    _project(tmp_path)
    other = tmp_path / "other.yaml"
    other.write_bytes((tmp_path / "fixed.yaml").read_bytes())
    report = tmp_path / "recommended_settings.tsv"
    report.write_text(
        "\t".join(settings.WORKING_REPORT_COLUMNS) + "\n"
        "fixed.yaml\tlikelihood/survey.shear\taccuracyboost\t1\t2\tfirst\n"
        "other.yaml\tlikelihood/survey.shear\taccuracyboost\t1\t3\tsecond\n"
    )
    with pytest.raises(ValueError, match="from two examples"):
        settings.apply_report(
            report=report,
            project=tmp_path,
            separate_examples=settings.WORKING_EXCLUDED,
        )
    assert "accuracyboost: 1\n" == (tmp_path / "likelihood/shear.yaml").read_text()


# 9. Settings grids computed from the quadratic-bias and endpoint controls.
# These tables describe configured checks, so no model or scan record is needed.


def table_cells(
    text,  # a markdown table: header, separator, rows
):
    """Return the header and the rows of a markdown table as lists of cells.

    Arguments:
      text = the table text, one line per row, without a caption.

    Returns:
      (header, rows): the column titles and one list of cells per row.
    """

    # Split each Markdown line into cells, then skip the alignment row.
    lines = text.split("\n")
    cells = []
    for line in lines:
        assert line.startswith("| ") and line.endswith(" |"), line
        cells.append(line[2:-2].split(" | "))
    return cells[0], cells[2:]


def engine_title(
    mode,  # "fisher", "fkem" or a key of SVD_RANKS
):
    """Return the column title chosen by BiasStudy.configuration.

    Arguments:
      mode = "fisher", "fkem" or a key of SVD_RANKS.
    """

    # The low-rank modes name their SVD rank; the others use FKEM.
    if mode in SVD_RANKS:
        return f"SVD rank {SVD_RANKS[mode]}"
    return "FKEM"


def make_study(
    compare_caps,  # the caps the study compares besides its own
    fisher_camb=None,  # the CAMB settings of the Fisher stage
):
    """Return a BiasStudy with cap 250 and Fisher integration_accuracy 4.

    Arguments:
      compare_caps = caps the study compares besides its own.
      fisher_camb = optional CAMB settings of the Fisher stage.
    """

    # Build only the study settings needed by the table formatter.
    return BiasStudy(
        likelihood="project.combo_3x2pt",
        linear_names=(),
        bias_names=(),
        dimension=1,
        amplitude=1.,
        cap=250,
        radial=1,
        fisher_integration=4,
        sizes_getter="sizes",
        fisher_camb=fisher_camb,
        compare_caps=compare_caps,
    )


def test_setting_cell():
    """Integral floats lose their ".0", others keep their digits without an exponent."""

    # Check integer, fractional and small-number rendering, then reject bool.
    assert "`4`" == nonlimber.setting_cell(value=4.0)
    assert "`4.5`" == nonlimber.setting_cell(value=4.5)
    assert "`200`" == nonlimber.setting_cell(value=200)
    assert "`0.00004`" == nonlimber.setting_cell(value=4e-05)
    with pytest.raises(TypeError, match="not an int or a float"):
        nonlimber.setting_cell(value=True)


def test_fisher_stage():
    """The Fisher row: FKEM at the study cap, the study's exits, FISHER_ACCURACYBOOST."""

    # Match each Fisher-stage column to the setting used by the study.
    header, rows = table_cells(nonlimber.table_study_fisher())
    assert 1 == len(rows)
    settings = dict(zip(header, rows[0], strict=True))
    assert engine_title(mode="fisher") == settings["Engine"]
    assert nonlimber.STUDY_CAP_NAME == settings["`lmax_nonlimber`"]
    assert nonlimber.STUDY_CAP_NAME == settings["`nonlimber_lowrank_lmax`"]
    for key, value in STUDY_TOLERANCES.items():
        assert nonlimber.setting_cell(value=value) == settings[f"`{key}`"]
    expected = nonlimber.setting_cell(value=FISHER_ACCURACYBOOST)
    assert expected == settings["`accuracyboost`"]
    assert "project's value" == settings["`integration_accuracy`"]


def test_comparison_grid():
    """One column per engine of COMPARE_MODES, a check mark at every cap."""

    # Check the cap rows and one engine column per configured mode.
    header, rows = table_cells(nonlimber.table_study_comparison())
    titles = ["`lmax_nonlimber`"]
    for mode in COMPARE_MODES:
        titles.append(engine_title(mode=mode))
    assert titles == header
    names = [nonlimber.STUDY_CAP_NAME, nonlimber.EXAMPLE_CAP_NAME]
    names.extend(nonlimber.SCAN_CAP_NAMES)
    assert names == [row[0] for row in rows]
    for row in rows:
        assert [nonlimber.CHECK] * len(COMPARE_MODES) == row[1:]


def test_radial_grid():
    """RADIAL_MODES columns; rows at the example's boost and RADIAL_FACTOR times it."""

    # Check both radial densities and every engine run at each density.
    header, rows = table_cells(nonlimber.table_study_radial())
    titles = ["`nonlimber_accuracyboost`"]
    for mode in RADIAL_MODES:
        titles.append(engine_title(mode=mode))
    assert titles == header
    name = nonlimber.EXAMPLE_BOOST_NAME
    assert [name, f"{RADIAL_FACTOR} × {name}"] == [row[0] for row in rows]
    for row in rows:
        assert [nonlimber.CHECK] * len(RADIAL_MODES) == row[1:]


def test_endpoint_fixed():
    """Every override of the endpoint sequences, except the endpoint and the rank."""

    # Rebuild the fixed columns from the endpoint suite overrides.
    header, rows = table_cells(nonlimber.table_endpoint_fixed())
    assert 1 == len(rows)
    expected = {}
    for key, value in NONLIMBER_ENDPOINT_OVERRIDES.items():
        if key not in ("nonlimber_zmax", "nonlimber_lowrank_rank"):
            expected[f"`{key}`"] = nonlimber.setting_cell(value=value)
    for key, value in NONLIMBER_ENDPOINT_GS_OVERRIDES.items():
        expected[f"`{key}`"] = nonlimber.setting_cell(value=value)
    assert expected == dict(zip(header, rows[0], strict=True))


def test_endpoint_sequence():
    """The start, then each step of NONLIMBER_ENDPOINT_STEPS, for every engine."""

    # Match the starting endpoint and each subsequent step per engine.
    header, rows = table_cells(nonlimber.table_endpoint_sequence())
    rank = NONLIMBER_ENDPOINT_OVERRIDES["nonlimber_lowrank_rank"]
    titles = ["Step", "`nonlimber_zmax`"]
    for engine in NONLIMBER_ENDPOINT_ENGINES:
        if 0 == engine:
            titles.append("FKEM")
        else:
            titles.append(f"SVD rank {rank}")
    assert titles == header
    endpoints = [NONLIMBER_ENDPOINT_OVERRIDES["nonlimber_zmax"]]
    endpoints.extend(NONLIMBER_ENDPOINT_STEPS)
    assert len(endpoints) == len(rows)
    for index, row in enumerate(rows):
        assert nonlimber.setting_cell(value=endpoints[index]) == row[1]
        assert [nonlimber.CHECK] * len(NONLIMBER_ENDPOINT_ENGINES) == row[2:]
    assert "start" == rows[0][0]


def test_project_values():
    """The project's caps, radial boost and Fisher settings, under the shared names."""

    # The first table names each project cap, the example's radial boost
    # (an example value 2.0, not the study's fallback radial = 1) and the
    # Fisher settings.
    study = make_study(compare_caps=(225, 600, 800))
    text = nonlimber.table_project_values(
        None,
        study=study,
        example_cap=225,
        scan_caps=(600, 800),
        example_boost=2.0,
    )
    header, rows = table_cells(text)
    assert ["Setting", "Value"] == header
    names = [nonlimber.STUDY_CAP_NAME, nonlimber.EXAMPLE_CAP_NAME]
    names.extend(nonlimber.SCAN_CAP_NAMES)
    names.append(f"{nonlimber.EXAMPLE_BOOST_NAME} of `nonlimber_accuracyboost`")
    names.append(nonlimber.FISHER_INTEGRATION_NAME)
    names.append(nonlimber.FISHER_CAMB_NAME)
    assert names == [row[0] for row in rows]
    expected = ["`250`", "`225`", "`600`", "`800`", "`2`", "`4`"]
    assert expected == [row[1] for row in rows[:6]]

    # the CAMB settings of the Fisher stage, one row each
    camb = {"AccuracyBoost": 2., "kmax": 10}
    study = make_study(compare_caps=(600, 800), fisher_camb=camb)
    text = nonlimber.table_project_values(
        None,
        study=study,
        example_cap=250,
        scan_caps=(600, 800),
        example_boost=1,
    )
    unused_header, rows = table_cells(text)
    assert ["CAMB `AccuracyBoost` of the Fisher stage", "`2`"] == rows[-2]
    assert ["CAMB `kmax` of the Fisher stage", "`10`"] == rows[-1]


def test_project_values_refuse_other_caps():
    """Caps the study does not compare, a missing scan cap or a text boost stop the table."""

    # Reject caps that disagree with the study or omit a named scan cap.
    study = make_study(compare_caps=(225, 600, 800))
    with pytest.raises(ValueError, match="compares the caps"):
        nonlimber.table_project_values(
            None,
            study=study,
            example_cap=300,
            scan_caps=(600, 800),
            example_boost=1,
        )
    with pytest.raises(ValueError, match="one cap per name"):
        nonlimber.table_project_values(
            None,
            study=study,
            example_cap=225,
            scan_caps=(600,),
            example_boost=1,
        )
    # a boost that is not a number, here the text "1", stops the table
    with pytest.raises(TypeError, match="not an int or a float"):
        nonlimber.table_project_values(
            None,
            study=study,
            example_cap=225,
            scan_caps=(600, 800),
            example_boost="1",
        )


def test_redshift_plot_rejects_swapped_or_missing_bars(tmp_path):
    """A duplicate in one bin cannot fill an absent reader in another."""
    from cosmolike_notebook_utils.plot_nz_reconstruction import plot_nz_four_reconstructions

    report = tmp_path / "probability.json"
    rows = []
    for number in (1, 2):
        for arm in ("original", "three", "five", "seven"):
            rows.append(dict(sample="lens", tomographic_bin=number, arm=arm,
                             bin_redistribution_pct=1.))
    for broken in (rows[:-1], rows[:-1] + [rows[3]]):
        report.write_text(json.dumps({"probability_audit": {"rows": broken}}))
        with pytest.raises(ValueError, match="Missing|Duplicate"):
            plot_nz_four_reconstructions(
                report_file=report, arrays_file=tmp_path / "unused.npz",
                output_file=tmp_path / "unused.png",
            )


def test_notebook_cache_comparable_checks_stored_extra_key(tmp_path):
    """A selector retaining a stored-only physics key must reject the cache."""
    from cosmolike_notebook_utils import caches

    caches.write_fisher_cache(
        result={"value": 1.0},
        name="extra_cosmology",
        settings={"cosmology": {"om": 0.3, "w0": -0.8}, "yaml": "old"},
        folder=tmp_path,
    )
    request = {
        "name": "extra_cosmology",
        "settings": {"cosmology": {"om": 0.3}, "yaml": "new"},
        "folder": tmp_path,
    }
    with pytest.raises(ValueError, match="cosmology/w0"):
        caches.read_fisher_cache(comparable=lambda settings: settings, **request)

    def without_yaml(settings):
        return {"cosmology": settings["cosmology"]}

    with pytest.raises(ValueError, match="cosmology/w0"):
        caches.read_fisher_cache(comparable=without_yaml, **request)

    caches.read_fisher_cache(
        comparable=lambda settings: {"cosmology": {"om": settings["cosmology"]["om"]}},
        **request,
    )


def test_notebook_cache_comparable_uses_same_schema(tmp_path):
    """A selector sees JSON types and the checksums are compared separately."""
    from cosmolike_notebook_utils import caches

    settings = {
        "yaml": "old.yaml",
        "bins": np.array([1, 2]),
        "survey": {"bounds": (0.1, 0.5), "data_files": {"old/nz.txt": "digest"}},
        "model": {},
    }
    caches.write_fisher_cache(
        result={"value": 1.0}, name="normalized", settings=settings, folder=tmp_path,
    )

    def comparable(settings):
        assert [1, 2] == settings["bins"]
        assert {"bounds": [0.1, 0.5]} == settings["survey"]
        assert {} == settings["model"]
        settings.pop("yaml")
        return settings

    settings["yaml"] = "new.yaml"
    settings["survey"]["data_files"] = {"new/nz.txt": "digest"}
    request = dict(name="normalized", settings=settings, comparable=comparable,
                   folder=tmp_path)
    assert {"value": 1.0} == caches.read_fisher_cache(**request)
    assert "new.yaml" == settings["yaml"]
    settings["survey"]["data_files"]["new/nz.txt"] = "changed"
    with pytest.raises(ValueError, match="nz.txt: cache digest, now changed"):
        caches.read_fisher_cache(**request)


@pytest.mark.parametrize("flat", [
    {"a": 1, "a/b": 2},
    {"a/b": 2, "a": 1},
    {"a": {}, "a/b": 2},
    {"a/b": 2, "a": {}},
    {"a//b": 1},
    {"/a": 1},
    {"a/": 1},
])
def test_notebook_cache_comparable_refuses_malformed_paths(tmp_path, flat):
    """Even a selector dropping all settings cannot hide an ambiguous stored path."""
    from cosmolike_notebook_utils import caches

    record = caches.cache_record(name="broken", settings={})
    record["settings"] = flat
    np.savez_compressed(tmp_path / "broken.npz", __record__=np.array(json.dumps(record)),
                        __values__=np.array("{}"))
    with pytest.raises(ValueError, match="cache setting path"):
        caches.read_fisher_cache(
            name="broken", settings={}, comparable=lambda settings: {}, folder=tmp_path,
        )


def test_notebook_cache_comparable_reads_legacy_empty_settings(tmp_path):
    """The historical empty root record is equivalent to an empty mapping."""
    from cosmolike_notebook_utils import caches

    record = caches.cache_record(name="empty", settings={})
    record["settings"] = {"": {}}
    np.savez_compressed(tmp_path / "empty.npz", __record__=np.array(json.dumps(record)),
                        __values__=np.array("{}"))
    assert {} == caches.read_fisher_cache(
        name="empty", settings={}, comparable=lambda settings: settings, folder=tmp_path,
    )


def test_notebook_cache_types_and_exclusive_publication(tmp_path):
    """An empty mapping, a Boolean and a measured one have different meanings."""
    from cosmolike_notebook_utils import caches

    assert {} == caches.cache_record(name="test", settings={})["settings"]
    request = dict(name="test", folder=tmp_path)
    path = caches.write_fisher_cache(
        settings={"flags": [True], "model": {}}, result={"signal": np.array([1.])}, **request,
    )
    with pytest.raises(ValueError, match="flags"):
        caches.read_fisher_cache(settings={"flags": [1], "model": {}}, **request)
    # The hard-link fallback must preserve a file that another job published.
    partial = tmp_path / "second.partial"
    partial.write_bytes(b"second")
    before = Path(path).read_bytes()
    with pytest.raises(FileExistsError):
        caches._publish_with_claim(partial=partial, path=path)
    assert before == Path(path).read_bytes()
    other = tmp_path / "other.npz"
    claim = Path(str(other) + ".claim")
    claim.write_text("another writer")
    with pytest.raises(FileExistsError, match=r"other[.]npz[.]claim"):
        caches._publish_with_claim(partial=partial, path=other)
    assert claim.read_text() == "another writer"
    assert not other.exists()
    claim.unlink()
    caches._publish_with_claim(partial=partial, path=other)
    assert b"second" == other.read_bytes()


def test_notebook_cross_pairs_and_coloring():
    """A negative index must not wrap to the last tomographic bin."""
    from cosmolike_notebook_utils.caches import pair_coloring

    for pair in ((-1, 2), (0, 4), (True, 2), (0, 0)):
        with pytest.raises(ValueError):
            pair_coloring(nbins=4, pairs=[pair])
    assert [0, 1, 2, 0] == pair_coloring(nbins=4, pairs=[(0, 1), (1, 2), (0, 2), (2, 3)])


@pytest.mark.parametrize("rescale", [None, 1])
def test_curve_limits_preserve_sign_and_ignore_log_zeros(rescale):
    """Include the smallest positive value and both ends of negative curves."""
    import matplotlib.pyplot as plt
    from cosmolike_notebook_utils import plot_C_gg_tomo

    for values, linear in (([-1., -2., -3.], True), ([0., 1., 10.], False)):
        figure, axes = plot_C_gg_tomo(
            ell=np.array([35., 100., 200.]), C_gg=[np.array(values)[:, None, None]],
            forcelinearyscale=linear, rescale=rescale, show=None,
        )
        try:
            plotted = axes[0].lines[0].get_ydata()
            low, high = axes[0].get_ylim()
            assert low < min(plotted[plotted != 0]) and high > max(plotted)
            if not linear:
                assert 0 < low
        finally:
            plt.close(figure)


def test_angular_curves_share_bins_but_not_resolution():
    """Compare five and nine angles while keeping the same tomographic bins."""
    import matplotlib.pyplot as plt
    from cosmolike_notebook_utils import plot_datavectors as plots
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    a = np.geomspace(4., 100., 5)
    b = np.geomspace(3., 200., 9)
    first = np.ones((5, 1, 1))
    second = np.ones((9, 1, 1))
    curves = [(a, first), (b, second)]
    shear = [(a, first, first), (b, second, second)]
    cases = [
        (plots.plot_xi, {"xi": shear, "pm": 1}),
        (plots.plot_wtheta_tomo, {"theta_wtheta": curves}),
        (plots.plot_gammat_tomo_limber, {"theta_gammat": curves}),
    ]
    for draw, options in cases:
        figure, axes = draw(show=None, **options)
        try:
            panel = np.ravel(axes)[0]
            assert [5, 9] == [len(line.get_xdata()) for line in panel.lines]
            assert panel.get_xlim()[1] >= b[-1]
        finally:
            plt.close(figure)
    # The reference is a denominator, so it must match every grid.
    assert 0 == plots.plot_xi(
        pm=1,
        xi=shear,
        xi_ref=shear[0],
        show=None,
    )
    wrong = np.ones((9, 2, 2))
    for bad in ((b, wrong), (b, 0.), (0., second), (b[:0], second[:0]), (b, first)):
        assert 0 == plots.plot_wtheta_tomo(theta_wtheta=[curves[0], bad], show=None)

    short = first[..., None]
    long = second[..., None]
    assert cluster._check_unsliced_shapes(entries=[short, long])
    assert not cluster._check_unsliced_shapes(entries=[short, wrong[..., None]])
    sigma = [(a, short), (b, long)]
    figure, axes = cluster.plot_sigma_cluster_tomo(
        theta_sigma=sigma,
        thetashow=[3., 300.],
        show=None,
    )
    try:
        assert np.ravel(axes)[0].get_xlim()[1] == pytest.approx(b[-2])
    finally:
        plt.close(figure)
    assert 0 == cluster.plot_sigma_cluster_tomo(
        theta_sigma=[sigma[0], (b[:1], long[:1])],
        show=None,
    )
    assert 0 == cluster.plot_sigma_cluster_tomo(
        theta_sigma=sigma,
        data=(a[:1], short[:1], None),
        show=None,
    )


def test_nonlinear_records_must_share_the_frozen_model(tmp_path):
    """Reject a mixed pair before plotting or reporting either distance."""
    from shared_test_units.readme_results import check_nonlinear_pair

    paths = [tmp_path / "shear", tmp_path / "joint"]
    header = "# source=example{}; mask=frozen; frozen={}\n"
    paths[0].write_text(header.format(1, "a"))
    paths[1].write_text(header.format(2, "a"))
    check_nonlinear_pair(paths)
    paths[1].write_text(header.format(2, "b"))
    with pytest.raises(ValueError, match="frozen settings"):
        check_nonlinear_pair(paths)
    legacy = "# omegam ns As_1e9 delta_chi2_hmcode2020 delta_chi2_hmcode2020_feedback\n"
    paths[1].write_text(legacy)
    with pytest.raises(ValueError, match="frozen settings"):
        check_nonlinear_pair(paths)
    paths[0].write_text(legacy)
    with pytest.warns(UserWarning, match="no source headers"):
        check_nonlinear_pair(paths)


def test_cluster_data_can_use_fewer_angular_bins_than_theory():
    """Measured angles have their own axis, with matching errors and bin IDs."""
    from cosmolike_notebook_utils.plot_datavectors_cluster import _check_unsliced_shapes

    theory = np.ones((5, 2, 1, 3))
    angles = np.array([3., 7.])
    data = theory[:2].copy()
    assert _check_unsliced_shapes(entries=[theory], data=(angles, data, data))
    assert not _check_unsliced_shapes(entries=[theory], data=(angles, data, theory))
    assert not _check_unsliced_shapes(entries=[theory], data=(angles, data[:, :1], None))


def test_signed_panel_scale_tracks_the_largest_magnitude():
    """The scale and upper limit use the same amplitude on a log axis."""
    from cosmolike_notebook_utils.plot_datavectors import _scaled_panel

    curves = [np.array([-20., 1., 2.])]
    np.testing.assert_allclose(_scaled_panel(curves=curves), (-1., 0.1, 2.))
    np.testing.assert_allclose(_scaled_panel(curves=curves, linear=True),
                               (-1., -2., 0.2))


def test_invalid_curve_styles_leave_no_figures():
    """Empty style cycles and invalid slice counts must stop before drawing."""
    import matplotlib.pyplot as plt
    import cosmolike_notebook_utils as plots
    from cosmolike_notebook_utils import plot_datavectors_cluster as cluster

    figures = plt.get_fignums()
    x = np.array([1., 2., 3.])
    y = np.ones((3, 1, 1))
    assert 0 == plots.plot_C_gg_tomo(ell=x, C_gg=[y], linestyle=[], show=None)
    assert 0 == cluster.plot_N_cluster(N=[np.ones((2, 1))], marker=[], show=None)
    assert 0 == plots.plot_response_function(
        k=x, resp=y, labels=["one"], ylabel="test", ntomo=2.5, show=False,
    )
    plots.plot_response_function(k=x, resp=y, labels=["one"], ylabel="test", show=False)
    assert figures == plt.get_fignums()


def test_dense_shear_sweep_leaves_room_for_its_label():
    """The absolute shear panels can be filled by a sweep of cosmologies."""
    import matplotlib.pyplot as plt
    from cosmolike_notebook_utils import plot_xi

    theta = np.geomspace(3., 200., 20)
    curves = []
    for amplitude in np.linspace(0.1, 1., 16):
        # Constant theta * xi fills the width of a shear panel at every height.
        xi = (amplitude/theta)[:, None, None]
        curves.append((theta, xi, xi))
    figure, axes = plot_xi(
        pm=1,
        xi=curves,
        figsize=(3., 2.5),
        thetashow=[3., 200.],
        show=None,
    )
    try:
        figure.canvas.draw()
        axis = axes[0, 0]
        box = axis.texts[0].get_window_extent().padded(2.)
        assert len(curves) == len(axis.lines)
        for line in axis.lines:
            path = line.get_path().transformed(line.get_transform())
            assert not path.intersects_bbox(box, filled=False)
    finally:
        plt.close(figure)


def test_finite_max_rejects_nan_after_finite():
    """Python max can otherwise hide a later NaN in a README table."""
    from shared_test_units.readme_tables_w0wa_native import _finite_max

    assert 0.2 == _finite_max([0.1, 0.2], "scores")
    for scores in ([0.1, np.nan], [np.inf, 0.1], []):
        with pytest.raises(ValueError, match="scores needs nonempty finite values"):
            _finite_max(scores, "scores")


def test_gaussian_contours_reject_nonfinite_covariance():
    """A missing variance must stop the plot before fitting an ellipse."""
    pytest.importorskip("getdist")
    from shared_test_units.plot_accuracy_and_points import _gaussian_contours

    with pytest.raises(ValueError, match="nonfinite"):
        _gaussian_contours(
            ax=None,
            center=np.zeros(2),
            covariance=np.diag([1.0, np.nan]),
            plane={"columns": [0, 1], "transform": np.eye(2)},
            color="black",
        )


def _working_copies(tmp_path):
    """Start with the same survey and YAML inputs in both locations."""
    project = tmp_path / "project"
    run = tmp_path / "run"
    (project / "tests/baseline_yamls").mkdir(parents=True)
    (project / "tests/data_vector/figures/e5_shear").mkdir(parents=True)
    (run / "tests").mkdir(parents=True)
    (run / "yamls").mkdir()
    (project / "tests/record.txt").write_text("start")
    (project / "tests/baseline_yamls/settings.yaml").write_text("start")
    (project / "tests/data_vector/figures/e5_shear/result.txt").write_text("start")
    (run / "tests/record.txt").write_text("start")
    (run / "yamls/settings.yaml").write_text("start")
    snapshot_run(project=project, run=run)
    return project, run


def test_three_way_check_and_derived_outputs(tmp_path):
    """Publish changed results only when nobody changed the destination."""
    project, run = _working_copies(tmp_path)
    (run / "tests/record.txt").write_text("run")
    (run / "yamls/settings.yaml").write_text("run")
    generated = run / "e5_shear"
    generated.mkdir()
    (generated / "result.txt").write_text("run")
    published = project / "tests/data_vector/figures/e5_shear"
    outputs = ((generated, published),)
    changed = changed_paths(project=project, run=run, extra_outputs=outputs)
    assert changed == {
        "tests/record.txt",
        "tests/baseline_yamls/settings.yaml",
        "tests/data_vector/figures/e5_shear/result.txt",
    }
    publish_yamls(project=project, run=run)
    assert (project / "tests/baseline_yamls/settings.yaml").read_text() == "run"
    (published / "result.txt").write_text("newer")
    with pytest.raises(ValueError, match="e5_shear/result.txt"):
        changed_paths(project=project, run=run, extra_outputs=outputs)


def test_snapshot_pins_uncopied_targets_on_second_publication(tmp_path):
    """A new run may replace outputs that its test-copy step omits."""
    import hashlib

    project = tmp_path / "project"
    target = project / "tests/data_vector/survey_accuracy/shear/results.json"
    target.parent.mkdir(parents=True)
    target.write_text("first\n")
    uncopied = project / "tests/data_vector/accuracy_nmodels_example2.txt"
    uncopied.write_text("first\n")
    (project / "tests/copied.txt").write_text("checkout\n")

    for number in (1, 2):
        run = tmp_path / f"run{number}"
        (run / "tests").mkdir(parents=True)
        (run / "yamls").mkdir()
        (run / "tests/copied.txt").write_text("run copy\n")
        snapshot_run(project=project, run=run)
        before = json.loads((run / "publication_start.json").read_text())
        assert before["tests/copied.txt"] == hashlib.sha256(b"run copy\n").hexdigest()
        assert "tests/data_vector/survey_accuracy/shear/results.json" in before
        assert "tests/data_vector/accuracy_nmodels_example2.txt" in before
        output = run / "survey_accuracy/shear"
        output.mkdir(parents=True)
        (output / "results.json").write_text(f"run{number}\n")
        record = run / uncopied.relative_to(project)
        record.parent.mkdir(parents=True)
        record.write_text(f"run{number}\n")
        assert changed_paths(
            project=project, run=run, extra_outputs=((output, target.parent),),
        ) == {
            "tests/data_vector/survey_accuracy/shear/results.json",
            "tests/data_vector/accuracy_nmodels_example2.txt",
        }
        target.write_text(f"run{number}\n")
        uncopied.write_text(record.read_text())

    uncopied.write_text("independent update")
    with pytest.raises(ValueError, match="accuracy_nmodels_example2"):
        changed_paths(project=project, run=run)


def test_replacement_preserves_later_records(tmp_path):
    """The E5 publisher would delete a new file absent from the old run."""
    project, run = _working_copies(tmp_path)
    target = project / "tests/data_vector/figures/e5_shear"
    source = run / "e5_shear"
    source.mkdir()
    (source / "result.txt").write_text("new result")
    check_replacement(project=project, source=source, target=target)
    (target / "later.txt").write_text("written after the run started")
    with pytest.raises(ValueError, match="later.txt"):
        check_replacement(project=project, source=source, target=target)


def test_replacement_resolves_checkout_alias_and_ignores_ds_store(tmp_path):
    """An alias to the checkout and Finder metadata do not block a run."""
    project, run = _working_copies(tmp_path)
    alias = tmp_path / "project_alias"
    alias.symlink_to(project, target_is_directory=True)
    target = alias / "tests/data_vector/figures/e5_shear"
    source = run / "e5_shear"
    (source / "fisher").mkdir(parents=True)
    (source / "result.txt").write_text("start")
    (target / ".DS_Store").write_bytes(b"Finder metadata")
    figure = alias / "tests/data_vector/figures/e5_shear.png"
    figure.write_bytes(b"same image")
    (source / "fisher/emulator_fisher.png").write_bytes(b"same image")
    check_replacement(
        project=alias, source=source, target=target, figure=figure,
    )
    check_replacement(
        project=alias,
        source=Path(os.path.relpath(source)),
        target=Path(os.path.relpath(target)),
        figure=Path(os.path.relpath(figure)),
    )


def test_replacement_refuses_links_before_resolving_targets(tmp_path):
    """Broken, directory and top-level links cannot hide a replacement."""
    project, run = _working_copies(tmp_path)
    target = project / "tests/data_vector/figures/e5_shear"
    source = run / "e5_shear"
    source.mkdir()
    (source / "result.txt").write_text("start")
    linked = target / "broken.txt"
    linked.symlink_to(tmp_path / "absent")
    with pytest.raises(ValueError, match="Cannot replace"):
        check_replacement(project=project, source=source, target=target)
    linked.unlink()

    linked = target / "directory"
    linked.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Cannot replace"):
        check_replacement(project=project, source=source, target=target)
    linked.unlink()

    (source / "fisher").mkdir()
    (source / "fisher/emulator_fisher.png").write_bytes(b"image")
    figure = target.parent / "e5_shear.png"
    figure.symlink_to(tmp_path / "absent-image")
    with pytest.raises(ValueError, match="Cannot replace"):
        check_replacement(project=project, source=source, target=target, figure=figure)
    figure.unlink()

    alias = project / "tests/data_vector/figures/linked_e5"
    alias.symlink_to(target, target_is_directory=True)
    with pytest.raises(ValueError, match="linked publication target"):
        check_replacement(project=project, source=source, target=alias)


def test_legacy_lfs_pointer_and_missing_summary(tmp_path):
    """Older runs compare with the start commit and the LFS data it names."""
    import hashlib
    import subprocess

    project, run = _working_copies(tmp_path)
    (run / "publication_start.json").unlink()
    with pytest.raises(ValueError, match="summary.txt"):
        changed_paths(project=project, run=run)

    data = b"large archive payload"
    digest = hashlib.sha256(data).hexdigest()
    pointer = ("version https://git-lfs.github.com/spec/v1\n"
               f"oid sha256:{digest}\nsize {len(data)}\n")
    (project / "tests/record.txt").write_text(pointer)
    run_worker(["git", "init", "-q", str(project)], check=True)
    run_worker(
        ["git", "-C", str(project), "add", "tests/record.txt"], check=True,
    )
    run_worker(
        ["git", "-C", str(project), "-c", "user.name=Test",
         "-c", "user.email=test@example.invalid", "commit", "-qm", "base"],
        check=True,
    )
    commit = subprocess.check_output(
        ["git", "-C", str(project), "rev-parse", "HEAD"], text=True,
    ).strip()
    (run / "summary.txt").write_text(f"# today project {commit} core unused\n")
    (project / "tests/record.txt").write_bytes(data)
    (run / "tests/record.txt").write_bytes(data)
    assert changed_paths(project=project, run=run) == set()
    (project / "tests/record.txt").write_text("newer")
    (run / "tests/record.txt").write_text("run")
    with pytest.raises(ValueError, match="tests/record.txt"):
        changed_paths(project=project, run=run)



@pytest.mark.parametrize("extra", ["--recompute-references", "--with-regression"])
def test_resume_preserves_run_options(
    tmp_path,  # initial run directory
    extra,  # second option accepted by this kind of driver
):
    """A resume restores both choices and rejects a conflicting request."""
    script = Path(__file__).parents[1] / "run_options.sh"
    # Use the same sourced file as the drivers in a clean Bash process.
    commands = '''
        error() { printf '%s\n' "$1"; }
        RUN_DIR=$1
        WITH_FISHER=$2
        RESUME=$3
        WITH_REGRESSION=$4
        RECOMPUTE_OPTION=
        if [[ $4 == 1 ]]; then RECOMPUTE_OPTION=--recompute-references; fi
        source "$5" "$6" || exit 1
        printf '%s %s %s\n' "$WITH_FISHER" "$WITH_REGRESSION" "$RECOMPUTE_OPTION"
    '''

    def launch(fisher, resume, requested):
        return run_worker(
            args=["bash", "-c", commands, "driver", str(tmp_path), fisher,
                  resume, requested, str(script), extra],
            text=True,
            capture_output=True,
        )

    assert 0 != launch("0", "resume", "0").returncode
    assert 0 == launch("1", "", "1").returncode
    restored = launch("0", "resume", "0")
    assert 0 == restored.returncode
    if "--with-regression" == extra:
        assert "1 1" == restored.stdout.strip()
    else:
        assert "1 0 --recompute-references" == restored.stdout.strip()
    (tmp_path / "options.txt").write_text("0 0\n")
    assert 0 != launch("1", "resume", "0").returncode
    assert 0 != launch("0", "resume", "1").returncode
