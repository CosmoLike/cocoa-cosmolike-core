"""Tests for cross-run reference reuse through the reference store.

What the tested code does in the pipeline
-----------------------------------------
A w0wa accuracy run leaves its expensive reference entries in its own
run folder under chains/data_vector_tests. A later run may adopt them
through reference_store.previous_run_entry, but only with verified
provenance: the prior run's step finished successfully (its summary and
progress files say so), the store key matches exactly (same name,
setting, points and physics), the computation sources are the same, and
the payload is intact. save_previous_entry then copies the adopted
entry into the current run's store — after checking it against the
current run's own precision, mask and point count — so the reuse is
recorded once and later lookups are local.

Why these tests exist, and how they work
----------------------------------------
Crossing run folders is the riskiest reuse in the suite: the prior
folder may hold failed runs, half-finished steps, or entries of other
code states, and a damaged manifest can even point at files outside its
own store, which must never be read. The tests build two sibling
run folders with one genuine store entry (toy vectors, a masked
precision) and check the one happy path plus every miss: a failed or
unfinished or different step, other sources, forced recompute, a
changed key part, a damaged payload, a manifest entry whose file path
escapes the store, and a malformed manifest — all silent misses that
never enter the usage list. The anchor test pins that an adopted entry
cannot be saved under a different precision. No model runs.

A failure points at previous_run_entry, save_previous_entry or
previous_run_folders in reference_store.py.
"""

import json

import numpy as np
import pytest

from shared_test_units import reference_store as store


SOURCES = "a" * 64


def _fixture(tmp_path, sources=SOURCES, recompute=False):
    """Build two sibling run folders with one genuine entry in the prior one.

    The old run is marked successful for the w0wa shear step and holds a
    saved store entry (two toy vectors, a precision with one masked
    row); the current run has an empty store pointing at the same
    committed location. Both contexts build the same key, so the current
    run should find the prior entry unless a test breaks one condition.

    Returns:
      (current context, key, old run folder, old context, payload file
      name, vectors, precision, mask).
    """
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
        sources_sha256=SOURCES,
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
    """Check the happy path: find, verify, adopt and record once.

    The current run must find the prior entry with the exact vectors and
    a reason naming the prior folder, without listing it as used yet.
    save_previous_entry must then record one "reused" usage line, write
    the entry into the current store (a later lookup finds it locally),
    and leave the prior run's manifest byte-identical — adoption never
    writes into someone else's run folder.
    """
    context, key, old, _, _, vectors, precision, mask = _fixture(tmp_path)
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
    assert len(context["used"]) == 1
    assert context["used"][0]["status"] == "reused"
    assert context["used"][0]["reason"] == key["reason"]
    stored = store.lookup(context=context, key=dict(key))
    assert stored is not None
    np.testing.assert_array_equal(stored["vectors"], vectors)


@pytest.mark.parametrize("cause", [
    "failed_step", "unfinished_step", "wrong_step", "other_sources", "recompute",
    "wrong_key", "damaged_payload", "outside_file", "malformed_manifest",
])
def test_previous_run_misses(tmp_path, cause):
    """Check every condition that must turn the cross-run lookup into a miss.

    Each parameter breaks one trust condition in the prior run: the step
    failed, never finished, or has another name; the current sources
    differ; recompute is forced; one key part changed; the payload bytes
    are damaged; the manifest points at a file outside the store (which
    must never be followed); or the manifest itself is not valid JSON.
    In every case the lookup must return None quietly and record no
    usage — a miss here is normal and the reference is simply
    recomputed.
    """
    context, key, old, _, file_name, _, _, _ = _fixture(tmp_path)
    previous_store = old / "tests" / store.STORE_SUBFOLDER
    manifest_path = previous_store / store.MANIFEST_NAME
    if cause == "failed_step":
        (old / "summary.txt").write_text("6\tw0wa_run_shear\t1\t2\n")
    elif cause == "unfinished_step":
        (old / "progress.txt").write_text("w0wa_run_shear 0\n")
    elif cause == "wrong_step":
        (old / "summary.txt").write_text("6\tw0wa_run_3x2pt\t0\t2\n")
    elif cause == "other_sources":
        context["sources_sha256"] = "c" * 64
    elif cause == "recompute":
        context["recompute"] = True
    elif cause == "wrong_key":
        key["setting_sha256"] = "d" * 64
    elif cause == "damaged_payload":
        (previous_store / file_name).write_bytes(b"damaged")
    elif cause == "outside_file":
        manifest = json.loads(manifest_path.read_text())
        manifest["entries"][key["key_sha256"]]["file"] = "../../summary.txt"
        manifest_path.write_text(json.dumps(manifest))
    elif cause == "malformed_manifest":
        manifest_path.write_text("{")
    assert store.previous_run_entry(
        context=context,
        key=key,
        step="w0wa_run_shear",
    ) is None
    assert context["used"] == []


def test_previous_run_checks_current_anchor(tmp_path):
    """Check that adoption is blocked when the current survey data differ.

    The found entry was scored with the prior precision; saving it while
    the current run holds a changed precision must raise, record no
    usage, and create no current store at all. Copying it anyway would
    let scores computed with one covariance pass as scores for another.
    """
    context, key, _, _, _, _, precision, mask = _fixture(tmp_path)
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
    even though an earlier line succeeded: the last status is the run's
    final word. Once that run's record ends in success, it is searched
    before the older run (newest first), and a step name that matches
    only as a prefix finds nothing — the match must be exact.
    """
    context, _, old, _, _, _, _, _ = _fixture(tmp_path)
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
