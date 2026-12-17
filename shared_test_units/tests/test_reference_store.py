"""Tests for shared_test_units/reference_store.py, the reference cache.

What the tested code does in the pipeline
-----------------------------------------
An accuracy test scores a candidate numerical setting against a much
stricter reference setting at the same parameter points, with
Delta chi^2 = (d - d_ref)^T C^-1 (d - d_ref), where d and d_ref are the
two data vectors and C^-1 is the masked precision matrix (the inverse
data covariance, with zero rows at masked data points). Computing d_ref
takes hours per project, and it does not change when only the candidate
settings change. reference_store.py therefore keeps the reference
vectors in a store: a Git LFS folder with one .npz entry per reference,
a manifest.json that records each entry's key and digests, and a
checks.json that records row-check passes. The module docstring of
reference_store.py explains the full design; the terms used below come
from there.

An entry is found by a four-part key (name, resolved setting, point
list, physics digest). The digest of the computation sources (every
CosmoLike, CAMB, likelihood and data file) is deliberately not part of
the key: instead, an entry computed with other sources than today's is
"pending" and must pass a row check first — one stored row (the one
with the largest signal v^T C^-1 v) is computed again and compared with
the stored numbers at the CHECK_LIMIT threshold.

Why these tests exist
---------------------
The store sits between an expensive computation and a scientific score,
so both failure directions matter. A wrong hit silently scores every
candidate against numbers that belong to other settings, points or
physics; a wrong miss recomputes hours of reference work for nothing.
Every test here pins one hit or miss rule using toy vectors in a
temporary folder, with no CAMB and no compiled interface, so the whole
file runs in about a second.

The tests cover four groups of rules:

- The key: a saved entry is reused with the same key, and any changed
  key part (name, setting, points, their order, physics) is a miss;
  machine paths are written as $ROOTDIR so two checkouts share keys;
  --recompute-references forces a miss.
- The files: a Git LFS pointer left by a clone without "git lfs pull",
  a payload whose numbers differ from the manifest digest, and a
  truncated file are misses and are reported by verify_store; save()
  writes atomically and never disturbs other entries; a reused entry
  must match the run's precision, mask and point count.
- The row check: same sources reuse without any evaluation; other
  sources compute exactly one row and record the pass with the digest
  of the numbers it checked; a failing or impossible check (no
  evaluator, another precision) is a miss; a pass never covers numbers
  saved later under the same key; a damaged checks.json only makes
  entries pending again.
- Run folders: a test run writes its new entries and check records into
  its own store, never into the committed one, and publish_store copies
  them over afterwards; reuse_rows carries the still-valid rows of a
  replaced sample into the new point order.

What a failure means
--------------------
The fixtures are synthetic and deterministic, so a failure is a logic
change in reference_store.py, not a numerical effect. The assertion
messages name the rule; start at the matching function (lookup, save,
check_stored_row, reuse_rows, verify_store, publish_store).

Run this file with pytest from the activated Cocoa environment.
"""

import json

import numpy as np
import pytest

from shared_test_units import reference_store as store


# A digest that stands for the computation sources of a checkout; the
# tests never hash CosmoLike or CAMB.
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
    """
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
    """
    return store.reference_key(
        context=context,
        name=name,
        setting=setting,
        points=points,
        physics_sha256=physics,
    )


def test_hit_after_save(tmp_path):
    """Check the plain hit path: save, then reuse with the same key.

    A fresh store misses and says so in the key's reason. After save(),
    a second context (a later run) must get back the exact vectors and
    mask, pass check_entry against the same precision, and record the
    entry as "reused" in its usage list, which the terminal report
    prints. The manifest must hold the full setting in plain JSON and
    name the producing script, so a reader can audit an entry without
    opening the binary payload.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    assert store.lookup(context=context, key=key) is None
    assert "no stored entry" in key["reason"]
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    assert "recomputed" == context["used"][-1]["status"]

    later = _context(tmp_path)
    again = _key(later, setting, points)
    entry = store.lookup(context=later, key=again)
    assert entry is not None
    np.testing.assert_array_equal(entry["vectors"], vectors)
    np.testing.assert_array_equal(entry["mask"], mask)
    store.check_entry(entry=entry, precision=precision, mask=mask, count=3)
    assert "reused" == later["used"][-1]["status"]
    assert later["used"][-1]["file"].startswith("store/")
    # the manifest is plain JSON text with the full setting
    manifest = json.loads((tmp_path / "Cocoa" / "store" / store.MANIFEST_NAME).read_text())
    listed = manifest["entries"][key["key_sha256"]]
    assert listed["setting"]["camb"]["AccuracyBoost"] == 3
    assert listed["producer"] == "projects/toy/tests/data_vector/toy.py"
    assert 1 == len(store.usage_lines(context=later))


def test_miss_on_each_key_part(tmp_path):
    """Check that each key part alone separates entries.

    Five variations change exactly one part: the entry name, one control
    of the setting, one coordinate of one point (by 1e-10, far below any
    physical difference), the order of the points, and the physics
    digest. Each must produce a different key digest and a miss. If any
    of them still hit, a run would score candidates against a reference
    computed for other inputs.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)

    other_setting = json.loads(json.dumps(setting))
    other_setting["likelihood"]["integration_accuracy"] = 8
    other_points = json.loads(json.dumps(points))
    other_points[1]["omegam"] = 0.3100000001
    keys = [
        _key(context, setting, points, name="toy/lsst.combo/finer"),
        _key(context, other_setting, points),
        _key(context, setting, other_points),
        _key(context, setting, points[::-1]),
        _key(context, setting, points, physics="3" * 64),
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
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    forced = _context(tmp_path, recompute=True)
    again = _key(forced, setting, points)
    assert store.lookup(context=forced, key=again) is None
    assert "--recompute-references" == again["reason"]


def test_lfs_pointer_misses(tmp_path):
    """Check that a Git LFS pointer file is a miss, not a crash or a hit.

    A clone without "git lfs pull" holds a small text pointer where the
    .npz payload should be. The test overwrites a saved entry with such
    a pointer: lookup must miss with a reason naming Git LFS (telling
    the user the repair), and verify_store must count zero valid entries
    and report the pointer as a problem.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    name = store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    pointer = (
        "version https://git-lfs.github.com/spec/v1\n"
        "oid sha256:" + "a" * 64 + "\nsize 1234\n"
    )
    (tmp_path / "Cocoa" / "store" / name).write_text(pointer)
    again = _key(context, setting, points)
    assert store.lookup(context=context, key=again) is None
    assert "Git LFS pointer" in again["reason"]
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 0 == checked
    assert 1 == len(problems) and "Git LFS pointer" in problems[0]


def test_changed_numbers_miss(tmp_path):
    """Check that a payload that no longer matches its manifest is a miss.

    The manifest stores a digest of the entry's numbers. The test
    rewrites the payload with one vector entry moved by 1e-12 — a change
    far too small to notice in a plot but enough to change the digest —
    and then with the file cut in half. Both must be misses with a clear
    reason and must be reported by verify_store, never a traceback: the
    store must not serve numbers that differ from what was certified.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    name = store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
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
    again = _key(context, setting, points)
    assert store.lookup(context=context, key=again) is None
    assert "differ from the manifest digest" in again["reason"]
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 0 == checked and 1 == len(problems)
    # a truncated file is a miss for lookup and a listed problem for
    # verify_store, never a traceback
    whole = (tmp_path / "Cocoa" / "store" / name).read_bytes()
    (tmp_path / "Cocoa" / "store" / name).write_bytes(whole[: len(whole) // 2])
    again = _key(context, setting, points)
    assert store.lookup(context=context, key=again) is None
    assert "cannot be read" in again["reason"]
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 0 == checked and 1 == len(problems) and "cannot be read" in problems[0]


def test_atomic_write_keeps_other_entries(tmp_path):
    """Check that save() is atomic and local to its own key.

    Entries are written through temporary files that are renamed into
    place, so an interrupted save never leaves a half-written payload
    that a later run could read. The test saves two entries, overwrites
    the first with new numbers, and checks: no *.tmp leftovers, exactly
    two payload files and two manifest lines, the overwritten key serves
    the new numbers, and verify_store finds the whole store healthy.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    first = _key(context, setting, points)
    second = _key(context, setting, points, name="toy/lsst.combo/finer")
    store.save(context=context, key=first, vectors=vectors, precision=precision, mask=mask)
    store.save(context=context, key=second, vectors=2 * vectors, precision=precision, mask=mask)
    # the same key written again replaces its file and its manifest line
    store.save(context=context, key=first, vectors=3 * vectors, precision=precision, mask=mask)
    folder = tmp_path / "Cocoa" / "store"
    leftovers = sorted(path.name for path in folder.iterdir() if path.name.endswith(".tmp"))
    assert [] == leftovers
    manifest = store.read_manifest(path=folder)
    assert {first["key_sha256"], second["key_sha256"]} == set(manifest["entries"])
    assert 2 == len(list(folder.glob("*.npz")))
    entry = store.lookup(context=_context(tmp_path), key=_key(context, setting, points))
    np.testing.assert_array_equal(entry["vectors"], 3 * vectors)
    checked, problems = store.verify_store(path=folder)
    assert 2 == checked and [] == problems


def test_check_entry_refuses_other_data(tmp_path):
    """Check that check_entry ties a reused entry to the run's own survey data.

    A stored Delta chi^2 target only makes sense with the precision it
    was scored with. The test changes one precision element, one mask
    entry, and the expected point count in turn; each must raise a
    ValueError naming the mismatch. Without this, a run whose survey
    data changed (a new covariance or mask) would quietly reuse vectors
    scored for the old data.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    entry = store.lookup(context=context, key=_key(context, setting, points))
    other_precision = precision.copy()
    other_precision[0, 0] = 1.5
    with pytest.raises(ValueError, match="precision digest"):
        store.check_entry(entry=entry, precision=other_precision, mask=mask, count=3)
    other_mask = mask.copy()
    other_mask[0] = 0
    with pytest.raises(ValueError, match="mask"):
        store.check_entry(entry=entry, precision=precision, mask=other_mask, count=3)
    with pytest.raises(ValueError, match="shape"):
        store.check_entry(entry=entry, precision=precision, mask=mask, count=2)


def test_paths_do_not_enter_the_key(tmp_path):
    """Check that machine paths never enter the key.

    A resolved setting carries absolute paths (here the likelihood's
    data path). The store rewrites the Cocoa root as the $ROOTDIR
    placeholder before hashing, so the same physics in two different
    checkouts produces the same key. Otherwise every user and every
    cluster would rebuild every committed reference.
    """
    setting, points, _, _, _ = _toy(tmp_path)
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
    first = _key(here, setting, points)
    second = _key(there, moved, points)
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
        offset=0.0,  # value added to every retained entry of the row
    ):
        self.vectors = vectors
        self.offset = offset
        self.rows = []

    def __call__(
        self,
        row,  # row index asked for
    ):
        self.rows.append(row)
        fresh = self.vectors[row].copy()
        # masked entries stay zero, as in a CosmoLike masked vector
        fresh[fresh != 0.0] += self.offset
        return fresh


def _old_key(
    key,  # reference_key() result
):
    """Return the key digest an older store layout would have filed this under.

    The key digest once combined the name, setting and points digests
    with the sources digest ("identity"). This helper rebuilds that older
    digest, so tests can write an entry the way an existing store on disk
    holds it and prove that today's lookup still finds it by comparing
    the key parts themselves.
    """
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
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    later = _context(tmp_path)
    again = _key(later, setting, points)
    entry = store.lookup(context=later, key=again, check=True)
    assert entry is not None and not entry["check_pending"]
    evaluator = _RowEvaluator(vectors=vectors)
    assert store.check_stored_row(context=later, key=again, entry=entry,
                                  precision=precision, evaluate_row=evaluator)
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
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)

    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    assert again["key_sha256"] == key["key_sha256"]
    assert again["identity_sha256"] != key["identity_sha256"]
    entry = store.lookup(context=changed, key=again, check=True)
    assert entry["check_pending"]
    assert "one row is checked" in again["reason"]
    # nothing is listed as reused before the check passes
    assert [] == changed["used"]
    evaluator = _RowEvaluator(vectors=vectors, offset=1.e-9)
    assert store.check_stored_row(context=changed, key=again, entry=entry,
                                  precision=precision, evaluate_row=evaluator)
    # row 2 has the largest signal v^T C^-1 v of the toy rows
    assert [2] == evaluator.rows
    assert "reused" == changed["used"][-1]["status"]
    checks = store.read_checks(path=tmp_path / "Cocoa" / "store")
    record = checks[key["key_sha256"]]
    assert OTHER_SOURCES == record["computation_sources_sha256"]
    assert entry["payload_sha256"] == record["payload_sha256"]
    assert 2 == record["row"] and record["delta_chi2"] < store.CHECK_LIMIT

    # the next lookup with the same sources needs no evaluation
    next_run = _context(tmp_path, sources=OTHER_SOURCES)
    third = _key(next_run, setting, points)
    entry = store.lookup(context=next_run, key=third, check=True)
    assert not entry["check_pending"]
    assert "passed its check" in third["reason"]
    evaluator = _RowEvaluator(vectors=vectors)
    assert store.check_stored_row(context=next_run, key=third, entry=entry,
                                  precision=precision, evaluate_row=evaluator)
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
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=_old_key(key), vectors=vectors,
               precision=precision, mask=mask)

    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    entry = store.lookup(context=changed, key=again, check=True)
    evaluator = _RowEvaluator(vectors=vectors, offset=0.01)
    assert not store.check_stored_row(context=changed, key=again, entry=entry,
                                      precision=precision, evaluate_row=evaluator)
    assert 1 == len(evaluator.rows)
    assert "computed again" in again["reason"]
    assert not (tmp_path / "Cocoa" / "store" / store.CHECKS_NAME).exists()
    # the caller's miss path: the whole reference computed and saved
    store.save(context=changed, key=again, vectors=2 * vectors,
               precision=precision, mask=mask)
    assert "recomputed" == changed["used"][-1]["status"]
    # both entries match the key parts; the one of today's sources wins
    entry = store.lookup(context=_context(tmp_path, sources=OTHER_SOURCES),
                         key=_key(changed, setting, points), check=True)
    assert not entry["check_pending"]
    np.testing.assert_array_equal(entry["vectors"], 2 * vectors)
    # with a third sources digest neither entry is current; the entry
    # filed under the new key digest (the newest write) is checked
    third = _context(tmp_path, sources="4" * 64)
    entry = store.lookup(context=third, key=_key(third, setting, points), check=True)
    assert entry["check_pending"]
    assert key["key_sha256"] == entry["manifest_key"]


def test_pending_entry_without_check_misses(tmp_path):
    """Check that a caller without a row evaluator never reuses a pending entry.

    Some steps call lookup with check=False because they cannot compute
    a row (no model is loaded). For them an entry of other sources must
    be a plain miss with a reason saying the step runs no row check:
    reusing unverified numbers would be a silent gamble, and pretending
    the check passed would be worse.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    assert store.lookup(context=changed, key=again) is None
    assert "runs no row check" in again["reason"]


def test_other_precision_misses(tmp_path):
    """Check that a pending entry is never row-checked with another precision.

    The row check compares Delta chi^2 computed with the precision the
    entry was stored with. If the run's precision differs (changed
    survey data), the comparison would mix two different metrics, so
    check_stored_row must decline without evaluating any row and report
    a miss whose reason names the other precision. This is a normal
    recompute condition, not an error.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    entry = store.lookup(context=changed, key=again, check=True)
    other_precision = precision.copy()
    other_precision[0, 0] = 1.5
    evaluator = _RowEvaluator(vectors=vectors)
    assert not store.check_stored_row(context=changed, key=again, entry=entry,
                                      precision=other_precision, evaluate_row=evaluator)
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
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    old = _old_key(key)
    assert old["key_sha256"] != key["key_sha256"]
    store.save(context=context, key=old, vectors=vectors, precision=precision, mask=mask)
    # the same sources: reused at once
    entry = store.lookup(context=_context(tmp_path), key=_key(context, setting, points))
    assert entry is not None and not entry["check_pending"]
    assert old["key_sha256"] == entry["manifest_key"]
    # other sources: the row check decides
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    again = _key(changed, setting, points)
    entry = store.lookup(context=changed, key=again, check=True)
    assert entry["check_pending"]
    assert store.check_stored_row(context=changed, key=again, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors))
    checked, problems = store.verify_store(path=tmp_path / "Cocoa" / "store")
    assert 1 == checked and [] == problems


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
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    key = _key(context, setting, points)
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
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
    again = _key(run, setting, points)
    entry = store.lookup(context=run, key=again, check=True)
    assert entry["check_pending"] and committed == entry["store"]
    assert store.check_stored_row(context=run, key=again, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors))
    after = {}
    for path in sorted(committed.iterdir()):
        after[path.name] = path.read_bytes()
    assert before == after
    assert key["key_sha256"] in store.read_checks(path=run_store)
    # the run's next lookup reads its own record
    second = _key(run, setting, points)
    assert not store.lookup(context=run, key=second, check=True)["check_pending"]
    # write=False (an MPI rank other than 0) decides without a record
    quiet_store = tmp_path / "quiet" / "store"
    quiet = store.make_context(
        path=quiet_store,
        cocoa_root=tmp_path / "Cocoa",
        sources_sha256=OTHER_SOURCES,
        producer="projects/toy/tests/data_vector/toy.py",
        committed=committed,
    )
    third = _key(quiet, setting, points)
    entry = store.lookup(context=quiet, key=third, check=True)
    assert store.check_stored_row(context=quiet, key=third, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors),
                                  write=False)
    assert not quiet_store.exists()
    # publishing copies the record into the committed store
    written = store.publish_store(run_store=run_store, committed=committed)
    assert [str(committed / store.CHECKS_NAME)] == written
    assert key["key_sha256"] in store.read_checks(path=committed)


def test_check_row_index_ties():
    """Check the choice of the row the row check recomputes.

    The checked row is the stored row with the largest signal
    v^T C^-1 v, because the row that carries the most statistical weight
    is the most sensitive to a changed computation. Masked entries (zero
    precision rows) must not count, and an exact tie must take the
    lowest index, so the choice is deterministic across runs. The toy
    signals are 1, 2, 1.5 and 2: rows 1 and 3 tie and row 1 wins.
    """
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
    must not cover the new numbers — the entry is pending again and one
    row is evaluated against the new payload. Finally, a check record
    whose payload digest is removed must count as no pass at all. The
    binding through payload_sha256 is what prevents a pass from leaking
    onto numbers it never saw.
    """
    setting, points, vectors, precision, mask = _toy(tmp_path)
    first_sources = "5" * 64
    second_sources = "6" * 64
    context = _context(tmp_path)
    store.save(context=context, key=_key(context, setting, points), vectors=vectors,
               precision=precision, mask=mask)
    # sources S1: the row agrees, the pass is recorded
    first = _context(tmp_path, sources=first_sources)
    key = _key(first, setting, points)
    entry = store.lookup(context=first, key=key, check=True)
    assert store.check_stored_row(context=first, key=key, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors))
    # sources S2: the row differs; the miss path saves other numbers
    # under the same key
    second = _context(tmp_path, sources=second_sources)
    key = _key(second, setting, points)
    entry = store.lookup(context=second, key=key, check=True)
    assert not store.check_stored_row(context=second, key=key, entry=entry,
                                      precision=precision,
                                      evaluate_row=_RowEvaluator(vectors=vectors,
                                                                 offset=0.01))
    store.save(context=second, key=key, vectors=2 * vectors, precision=precision,
               mask=mask)
    # sources S1 again: the S1 pass checked the old numbers only
    again = _context(tmp_path, sources=first_sources)
    key = _key(again, setting, points)
    entry = store.lookup(context=again, key=key, check=True)
    np.testing.assert_array_equal(entry["vectors"], 2 * vectors)
    assert entry["check_pending"]
    assert store.lookup(context=again, key=_key(again, setting, points)) is None
    evaluator = _RowEvaluator(vectors=2 * vectors)
    assert store.check_stored_row(context=again, key=key, entry=entry,
                                  precision=precision, evaluate_row=evaluator)
    assert 1 == len(evaluator.rows)
    # a record without the payload digest is no pass
    folder = tmp_path / "Cocoa" / "store"
    checks = store.read_checks(path=folder)
    del checks[key["key_sha256"]]["payload_sha256"]
    (folder / store.CHECKS_NAME).write_text(json.dumps(checks))
    later = _context(tmp_path, sources=first_sources)
    assert store.lookup(context=later, key=_key(later, setting, points),
                        check=True)["check_pending"]


def test_damaged_checks_file_rechecks(tmp_path):
    """Check that a damaged checks.json degrades to a recheck, never a crash.

    checks.json is an optimization: it only remembers passed row checks.
    The test truncates it mid-file and then replaces it with valid JSON
    of the wrong shape; in both cases the store must treat the records
    as absent (the entry becomes pending and is rechecked) instead of
    raising. Losing the optimization costs one row evaluation; crashing
    would stop a whole run over a cache file.
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    store.save(context=context, key=_key(context, setting, points), vectors=vectors,
               precision=precision, mask=mask)
    changed = _context(tmp_path, sources=OTHER_SOURCES)
    key = _key(changed, setting, points)
    entry = store.lookup(context=changed, key=key, check=True)
    assert store.check_stored_row(context=changed, key=key, entry=entry,
                                  precision=precision,
                                  evaluate_row=_RowEvaluator(vectors=vectors))
    checks_path = tmp_path / "Cocoa" / "store" / store.CHECKS_NAME
    whole = checks_path.read_text()
    checks_path.write_text(whole[: len(whole) // 2])
    later = _context(tmp_path, sources=OTHER_SOURCES)
    entry = store.lookup(context=later, key=_key(later, setting, points), check=True)
    assert entry["check_pending"]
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
    """
    context = _context(tmp_path)
    setting, points, vectors, precision, mask = _toy(tmp_path)
    store.save(context=context, key=_key(context, setting, points), vectors=vectors,
               precision=precision, mask=mask)
    # row 1 replaced: rows 0 and 2 are reused, in the new order
    new_points = [points[2], {"omegam": 0.33, "As_1e9": 1.9}, points[0]]
    later = _context(tmp_path)
    reused = store.reuse_rows(context=later, old_key=_key(later, setting, points),
                              old_points=points, new_points=new_points)
    assert sorted(reused["rows"]) == [0, 2]
    np.testing.assert_array_equal(reused["rows"][0], vectors[2])
    np.testing.assert_array_equal(reused["rows"][2], vectors[0])
    # computed with other sources: a miss without a row check, reused after one
    other = _context(tmp_path, sources=OTHER_SOURCES)
    assert store.reuse_rows(context=other, old_key=_key(other, setting, points),
                            old_points=points, new_points=new_points) is None
    checked = store.reuse_rows(context=other, old_key=_key(other, setting, points),
                               old_points=points, new_points=new_points,
                               precision=precision, evaluate_row=lambda row: vectors[row])
    assert sorted(checked["rows"]) == [0, 2]


def test_w0wa_reuse_all_rows(tmp_path):
    """A reordered bank needs no new reference evaluations or guessed precision."""
    from shared_test_units.w0wa_accuracy_core import W0waAccuracyCore

    class Study(W0waAccuracyCore):
        def provenance_support(self, probe):
            return "2" * 64

        def evaluate_all(self, jobs, mpi_comm=None):
            assert not jobs, "No new reference rows should be requested"
            return []

    setting, points, vectors, precision, mask = _toy(tmp_path)
    context = _context(tmp_path)
    key = _key(context, setting, points, name="test_w0wa_accuracy/shear/toy/broad_finer")
    store.save(context=context, key=key, vectors=vectors, precision=precision, mask=mask)
    study = Study()
    request = {
        "probe": "shear", "like": "toy", "label": "broad_finer",
        "setting": setting, "rows": points[::-1], "old_rows": points,
        "store": _context(tmp_path), "work": tmp_path,
    }
    anchor = {"precision": precision, "mask": mask}
    result = study.reused_reference(**request, anchor=anchor)
    np.testing.assert_array_equal(result["vectors"], vectors[::-1])
    np.testing.assert_array_equal(result["mask"], mask)
    np.testing.assert_array_equal(result["precision"], precision)
    for bad in (dict(anchor, precision=2 * precision), dict(anchor, mask=1 - mask)):
        with pytest.raises(ValueError, match="other data"):
            study.reused_reference(**request, anchor=bad)


def test_postprocessing_reuse_requires_matching_row_order(tmp_path, monkeypatch):
    """A score at row i belongs only to the stored cosmology at row i."""
    from shared_test_units.w0wa_accuracy_core import W0waAccuracyCore
    from shared_test_units.w0wa_table1_post import old_record_rows

    monkeypatch.setenv("OMP_NUM_THREADS", "5")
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
    args = (path, "selected", "finer")
    scores = old_record_rows(*args, focused, digest(broad))
    assert scores["broad", 0] == (0.02, 3., 4.)
    with pytest.raises(ValueError, match="other broad points"):
        old_record_rows(*args, focused, digest(broad[::-1]))
    with pytest.raises(ValueError, match="other focused points"):
        old_record_rows(*args, digest(broad), digest(broad))


def test_fresh_w0wa_run_never_reads_standalone_or_published_results(tmp_path, monkeypatch):
    """A new job must use its own inputs even when other records exist."""
    from shared_test_units.w0wa_accuracy_driver import W0waAccuracyDriver

    probe = "shear"
    study = W0waAccuracyDriver()
    study.PUBLISHED = tmp_path / "published"
    study.OUTPUT = tmp_path / "chains/test_w0wa_accuracy"
    monkeypatch.delenv("COCOA_TEST_RUN", raising=False)
    for root in (study.PUBLISHED, study.OUTPUT):
        (root / probe).mkdir(parents=True)
        (root / probe / "results.json").touch()
        assert study.records_for(probe, "results.json") == root
    monkeypatch.setenv("COCOA_TEST_RUN", str(tmp_path / "fresh"))
    study.OUTPUT = tmp_path / "fresh/tests/data_vector/w0wa_accuracy"
    assert study.records_for(probe, "results.json") == study.OUTPUT
    assert study.records_for(probe, "preflight/runtime_preflight.json") == study.OUTPUT
