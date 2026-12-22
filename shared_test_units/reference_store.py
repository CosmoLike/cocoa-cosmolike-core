"""Keep refined reference data vectors so that a later run can reuse them.

How to read this module
-----------------------
Start with make_context, open_store and reference_key to see which settings
and sampled points identify one saved vector. Follow lookup and check_entry
for the read path, then save for the write path. Read previous_run_entry
and publish_store only when tracing reuse or publication across runs.
A digest is a SHA-256 fingerprint of exact bytes; the payload is the .npz
file holding numerical arrays; the manifest is its JSON index. An atomic
rename replaces a complete file in one operating-system step, so an
interrupted write cannot leave a half-written reference.
Provenance is the recorded source files and settings used to compute an entry;
it lets a later run check whether that entry still belongs to its calculation.

What a reference is. An accuracy test compares the data vector d of a
candidate setting with the data vector d_ref of a much stricter setting
(the reference) at the same parameter points:

    delta chi2 = (d - d_ref)^T C^-1 (d - d_ref),

with C^-1 the masked inverse covariance (the precision matrix). The
reference is the most expensive part of such a test, and it does not
depend on the candidates, nor on the MCMC defaults the tests select. A run
that changes only the MCMC defaults would otherwise compute the same
reference vectors again. This module stores them once and gives them back
when nothing that sets their numbers has changed.

The store. A folder of the project, tests/data_vector/references/, kept
in Git LFS (Git Large File Storage: git commits a small text "pointer"
and the server keeps the binary file):
  - one .npz file per entry, with the float64 vectors (one row per
    parameter point), the 0/1 mask of the retained data points and the
    SHA-256 digest of the precision matrix the vectors were scored with;
  - manifest.json, a plain-text table of every entry: the full setting,
    the digests of its key, the digest of its numbers and the script that
    wrote it.

The key of an entry has four parts. An entry is a candidate for reuse
only when all four parts are equal:
  1. the name: the likelihood or example and the step that writes it;
  2. the setting: the canonical digest of the full resolved numerical
     setting of the reference (the likelihood block after Cobaya filled
     every default, and the CAMB extra_args);
  3. the points: the digest of the parameter names and values of the
     evaluated points, in their order;
  4. the physics: the digest of the model physics the setting does not
     hold (the params, prior and theory blocks).
Test scripts, thread counts and timing records are not part of it: they
do not change a computed number.

The computation sources are not part of the key. Their digest
(common.computation_sources_digest: every file of CosmoLike, the project
likelihood and interface, Cobaya, CAMB and the survey data) changes with
any commit there, also with a README or a 3PCF-only change. A key that
held it would discard every reference of every project at each such
commit (hours of computation per project). The manifest still records
the digest of the sources an entry was computed with (its "identity").

The row check. An entry computed with other sources than today's is
checked before it is reused: the caller computes one row again (the
check row, check_row_index: the stored row with the largest signal
v^T C^-1 v) and the store compares it with the stored row,

    delta chi2 = (v_new - v_stored)^T C^-1 (v_new - v_stored).

Below CHECK_LIMIT the entry is reused and the pass is recorded in
checks.json next to the manifest, under today's sources digest and the
digest of the numbers it checked (payload_sha256), so the next run reuses
the same numbers at no cost; an entry saved again under the same key has
other numbers and is checked again. At or above it the entry is a miss:
the caller computes the whole reference and saves it. A caller that
cannot compute a row (lookup with check=False) treats such an entry as a
miss. The check covers every data point at one parameter point: a change
that stays below CHECK_LIMIT at the check row but is larger at another
stored point is accepted. That is the price of checking one row instead
of computing all of them again.

Reuse. lookup() returns an entry when the key matches, the file is the
real file and not an LFS pointer (a clone without "git lfs pull" holds
only the pointer text, which starts with "version https://git-lfs"), and
the digest of the stored numbers equals the one of the manifest. Anything
else is a miss, and the caller computes the reference again. The caller
then checks the precision digest and the mask against its own model
(check_entry): a reused vector is scored only with the precision it was
computed with. An entry written before the sources left the key is found
by its four key parts in the same way.

A test run (COCOA_TEST_RUN, see baseline_yamls.py) writes only into its
own folder: its new entries and its check records go into
RUN/tests/data_vector/references/, a store with its own manifest and
checks.json, and lookup() searches that store first and the committed
store second. publish_store() copies the entries and the check records of
a run store into the committed store (the developer's publish command).

Writing. save() writes the .npz and the manifest through a temporary file
and a rename, so an interrupted run never leaves half a file. Only MPI
rank 0 calls save(); the other ranks only read. Two runs of one project
never write at the same time (run_end_to_end.sh holds a project lock).

Records. Every lookup and every save is listed in the context
(context["used"]). Each test adds that list to its own record
(usage_lines() for a text record), so a reader sees which references a
result used and whether they were reused or computed in the run.

Reproducibility. A reused vector and a newly computed one agree to the
recorded noise of the computation (about 1e-11 in delta chi2 for TATT
between two processes), far below every limit of the tests; they are not
always identical bit for bit.
"""

import hashlib
import json
import os
from pathlib import Path
import zipfile

import numpy as np

from .common import computation_sources_digest, save_npz_deterministic


# The folder of the store inside a project's tests/ folder.
STORE_SUBFOLDER = os.path.join("data_vector", "references")
# The plain-text table of every entry, inside the store folder.
MANIFEST_NAME = "manifest.json"
# The plain-text table of the passed row checks, next to the manifest:
# {manifest key: {"computation_sources_sha256", "payload_sha256", "row",
# "delta_chi2", "producer"}}, one record per entry (the last pass).
CHECKS_NAME = "checks.json"
# A recomputed check row must agree with the stored row to delta chi2
# below this value: far above the noise between two processes (about
# 1e-11 for TATT) and far below the 0.2 accuracy limit of the tests. It
# is the limit of the reference-store agreement check of the projects
# (AGREEMENT_LIMIT of tests/data_vector/test_accuracy.py).
CHECK_LIMIT = 1.e-4
# A Git LFS pointer file starts with these bytes. A clone without
# "git lfs pull" holds this short text in place of the binary file.
LFS_POINTER_PREFIX = b"version https://git-lfs"
# The text that replaces the Cocoa folder in every stored path, so a key
# computed on one machine matches the key of another checkout.
COCOA_PLACEHOLDER = "$ROOTDIR"
# The longest part of an entry's file name taken from its name; the file
# name ends with the first 16 hexadecimal digits of the key digest.
FILE_NAME_LENGTH = 60
# The errors of reading a damaged or truncated .npz (an .npz is a zip
# archive, so a cut file raises zipfile.BadZipFile): such a file is a miss,
# never a traceback.
READ_ERRORS = (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile)


def canonical_digest(
    value,  # dict, list or scalar to identify
):
    """Return the SHA-256 digest of a value written as JSON with sorted keys.

    sort_keys=True writes the keys of every dictionary in sorted order,
    so two dictionaries with the same entries give the same text and the
    same digest, whatever order they were built in. default=str writes a
    value JSON cannot store (a Path, for example) as its text.

    Arguments:
      value = the dictionary, list or scalar.

    Returns:
      the digest, 64 hexadecimal characters (str).
    """
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def portable(
    value,  # dict, list or scalar of a Cobaya input
    cocoa_root,  # the Cocoa folder of this checkout
):
    """Return a copy of a value with the Cocoa folder replaced by $ROOTDIR.

    Cobaya can write absolute paths into a resolved input (a data folder,
    a code folder). The key of an entry must not depend on where Cocoa is
    installed, so every text that contains the Cocoa folder (as given or
    with symbolic links resolved) gets COCOA_PLACEHOLDER in its place.
    numpy numbers become plain Python numbers, so the JSON text does not
    depend on the numpy type.

    Arguments:
      value      = dictionary, list, tuple or scalar.
      cocoa_root = path of the Cocoa folder.

    Returns:
      the converted copy (tuples become lists, as JSON writes them).
    """
    roots = [str(cocoa_root), os.path.realpath(str(cocoa_root))]
    if isinstance(value, dict):
        result = {}
        for key in value:
            result[str(key)] = portable(value=value[key], cocoa_root=cocoa_root)
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            result.append(portable(value=item, cocoa_root=cocoa_root))
        return result
    if isinstance(value, str):
        # a path inside a test run's folder first becomes its committed
        # name (baseline_yamls.stable_text), so the key does not change
        # from one run folder to the next
        from .baseline_yamls import stable_text
        text = stable_text(text=value)
        for root in roots:
            text = text.replace(root, COCOA_PLACEHOLDER)
        return text
    if isinstance(value, np.generic):
        # .item() turns a numpy scalar (np.float64, np.int64) into the
        # Python number with the same value
        return value.item()
    return value


def physics_digest(
    info,  # resolved Cobaya input of the model
    cocoa_root,  # the Cocoa folder of this checkout
):
    """Return the digest of the model physics that a setting dict does not hold.

    The setting of an entry holds the likelihood block and the CAMB
    extra_args. The params block (sampled and fixed parameters, derived
    expressions), the prior block and the other theory options also set
    the numbers, so they enter the identity of the entry.

    Arguments:
      info       = the resolved Cobaya input (after cobaya.input.update_info).
      cocoa_root = path of the Cocoa folder.

    Returns:
      the digest, 64 hexadecimal characters (str).
    """
    theory = {}
    for name in info.get("theory", {}):
        options = dict(info["theory"][name] or {})
        # the CAMB extra_args are part of the setting, not of the physics
        options.pop("extra_args", None)
        theory[name] = options
    physics = {
        "params": info.get("params"),
        "prior": info.get("prior"),
        "theory": theory,
    }
    return canonical_digest(value=portable(value=physics, cocoa_root=cocoa_root))


def points_digest(
    points,  # list of {parameter name: value}, in evaluation order
):
    """Return the digest of the names and values of a list of points.

    The payload is the JSON text of the sorted names, then the values as
    little-endian float64 bytes, one row per point in the given order
    (the payload of common.focused_table_digest). Receipts that a point
    table may also hold (seeds, rejection counts) do not enter: only the
    numbers the model is evaluated at.

    Arguments:
      points = list of dictionaries; every point names the same parameters.

    Returns:
      the digest, 64 hexadecimal characters (str).

    Raises:
      ValueError when the list is empty or a point names other parameters.
    """
    if 0 == len(points):
        raise ValueError("A reference needs at least one point; the list is empty.")

    # Sort parameter names once for a consistent column order. Keep point order
    # because each saved vector belongs to a specific row.
    names = sorted(points[0])
    rows = []
    for index, point in enumerate(points):
        if sorted(point) != names:
            raise ValueError(
                f"Point {index} names {sorted(point)}, point 0 names {names}; "
                "every point of a reference must name the same parameters.")
        row = []
        for name in names:
            row.append(float(point[name]))
        rows.append(row)

    # The digest includes both column names and numerical bytes. Relabeling an
    # unchanged array must change the key.
    values = np.ascontiguousarray(rows, dtype="<f8")
    hasher = hashlib.sha256()
    hasher.update(json.dumps({"names": names}, sort_keys=True).encode())
    hasher.update(values.tobytes())
    return hasher.hexdigest()


def precision_digest(
    precision,  # masked inverse covariance, shape (n_data, n_data)
):
    """Return the digest of a precision matrix: its shape and float64 bytes.

    Arguments:
      precision = the masked inverse covariance (masked rows and columns zero).

    Returns:
      the digest, 64 hexadecimal characters (str).
    """
    matrix = np.ascontiguousarray(precision, dtype="<f8")
    hasher = hashlib.sha256()
    hasher.update(str(matrix.shape).encode())
    hasher.update(matrix.tobytes())
    return hasher.hexdigest()


def same_precision(
    entry,  # stored reference or subset of its rows
    precision,  # inverse covariance used to score the live prediction
):
    """Check whether two inversions give the same survey weights.

    An exact match works for every archive. When rounding differs, compare
    both the diagonal and the action on a fixed vector. The latter also
    samples off-diagonal weights. These two tests detect changes without
    storing a second full matrix, but cannot prove elementwise equality.
    """
    matrix = np.asarray(precision, dtype="float64")
    if 2 != matrix.ndim or matrix.shape[0] != matrix.shape[1]:
        return False
    if not np.isfinite(matrix).all():
        return False
    if precision_digest(precision=matrix) == entry["precision_sha256"]:
        return True

    # Older files only store an exact fingerprint.
    diagonal = entry.get("precision_diagonal")
    probe = entry.get("precision_probe")
    if diagonal is None or probe is None:
        return False
    diagonal = np.asarray(diagonal, dtype="float64")
    probe = np.asarray(probe, dtype="float64")
    if diagonal.shape != (len(matrix),) or probe.shape != diagonal.shape:
        return False
    if not np.isfinite(diagonal).all() or not np.isfinite(probe).all():
        return False
    if not np.allclose(
        a=np.diag(matrix),
        b=diagonal,
        rtol=1.e-10,
        atol=0.,
    ):
        return False

    # A sum with cancelling terms can be near zero. Measure its error
    # relative to the sum of the absolute contributions in that row.
    fixed = np.cos(np.arange(len(matrix), dtype="float64"))
    scale = np.abs(matrix) @ np.abs(fixed)
    difference = np.abs(matrix @ fixed - probe)
    return bool(np.isfinite(scale).all() and np.all(difference <= 1.e-10 * scale))


def mask_from_precision(
    precision,  # masked inverse covariance, shape (n_data, n_data)
):
    """Return the 0/1 mask of the retained data points of a precision matrix.

    CosmoLike sets the rows and columns of every masked data point of the
    masked inverse covariance to zero; a retained point has a positive
    diagonal entry. A test that does not read the mask of the likelihood
    itself gets it from the precision this way.

    Arguments:
      precision = the masked inverse covariance.

    Returns:
      int8 array (n_data,): 1 for a retained point, 0 for a masked one.
    """
    diagonal = np.diag(np.asarray(precision, dtype="float64"))
    return (0 != diagonal).astype("int8")


def payload_digest(
    vectors,  # float64 array (n_points, n_data)
    mask,  # 0/1 array (n_data,)
    precision_sha256,  # precision_digest() of the scoring precision
):
    """Return the digest of the numbers of an entry.

    The manifest stores this digest, so a stored file whose numbers were
    changed (or truncated) is recognized and computed again. It is a
    digest of the arrays, not of the .npz bytes, so the zip layout of the
    file never matters.

    Arguments:
      vectors          = the reference vectors, one row per point.
      mask             = the mask of the retained data points.
      precision_sha256 = digest of the precision the vectors belong to.

    Returns:
      the digest, 64 hexadecimal characters (str).
    """
    rows = np.ascontiguousarray(vectors, dtype="<f8")
    retained = np.ascontiguousarray(mask, dtype="int8")
    hasher = hashlib.sha256()
    hasher.update(str(rows.shape).encode())
    hasher.update(rows.tobytes())
    hasher.update(retained.tobytes())
    hasher.update(str(precision_sha256).encode())
    return hasher.hexdigest()


def make_context(
    path,  # folder of the store
    cocoa_root,  # the Cocoa folder of this checkout
    sources_sha256,  # common.computation_sources_digest of this checkout
    producer,  # the script that uses the store, relative to Cocoa
    recompute=False,  # True computes every reference again (--recompute-references)
    committed=None,  # a second store lookup() reads after path, or None
):
    """Return the state of one script's use of a store.

    Arguments:
      path           = the store folder (it may not exist yet; save() creates it).
      committed      = the committed store of a test run, which lookup() searches when path
                       has no entry with the key; save() never writes it. None outside a test
                       run.
      cocoa_root     = path of the Cocoa folder.
      sources_sha256 = digest of every source file of the computation.
      producer       = the script name written into the manifest, relative to the Cocoa
                       folder (never a path of this machine).
      recompute      = True turns every lookup into a miss, so every reference is computed
                       again and its entry rewritten.

    Returns:
      dict {"path", "committed", "cocoa_root", "sources_sha256",
      "producer", "recompute", "used"}; "used" is the list of entries
      the script reused or wrote, filled by lookup() and save().
    """
    if committed is not None:
        committed = Path(committed)
    return {
        "path": Path(path),
        "committed": committed,
        "cocoa_root": Path(cocoa_root),
        "sources_sha256": sources_sha256,
        "producer": producer,
        "recompute": bool(recompute),
        "used": [],
    }


def open_store(
    tests_dir,  # the project's tests/ folder
    producer,  # path of the calling script (any form)
    recompute=False,  # True computes every reference again
):
    """Return the context of the project's store (make_context).

    The Cocoa folder is three levels above a project's tests/ folder
    (Cocoa/projects/<project>/tests). Hashing the computation sources
    reads every source file of CosmoLike, Cobaya and CAMB (a few
    seconds), so a script opens the store once.

    Arguments:
      tests_dir = the project's tests/ folder (u.TESTS_DIR).
      producer  = path of the calling script; the manifest records it relative to the Cocoa
                  folder.
      recompute = True computes every reference again.

    Returns:
      the context dict of make_context().
    """
    tests = Path(tests_dir).resolve()
    cocoa_root = tests.parents[2]
    sources = computation_sources_digest(
        cocoa_root=cocoa_root,
        project=tests.parent.name,
    )
    relative = os.path.relpath(os.path.realpath(str(producer)),
                               os.path.realpath(str(cocoa_root)))
    # in a test run the run's own store takes the new entries and the
    # committed store is searched second; otherwise the committed store
    from .baseline_yamls import run_tests_dir

    path = tests / STORE_SUBFOLDER
    committed = None
    run = run_tests_dir()
    if run is not None:
        committed = path
        path = Path(run) / STORE_SUBFOLDER
    return make_context(
        path=path,
        cocoa_root=cocoa_root,
        sources_sha256=sources,
        producer=relative,
        recompute=recompute,
        committed=committed,
    )


def reference_key(
    context,  # the store context (open_store)
    name,  # likelihood or example name and the step that writes the entry
    setting,  # full resolved numerical setting of the reference
    points,  # list of {parameter name: value}, in evaluation order
    physics_sha256,  # physics_digest() of the model, or another digest of its physics
):
    """Return the key of one reference: its four parts and their digest.

    The key digest covers the name, the setting, the points and the
    physics. The computation sources digest of the context is kept in
    "identity" for the manifest (the provenance of the entry), outside
    the key digest: an entry computed with other sources is found by the
    same key and then checked on one row (check_stored_row).

    Arguments:
      context        = the store context.
      name           = text naming the likelihood or example and the step, for example
                       "test_w0wa_accuracy/shear/lsst_y1.cosmic_shear/high".
      setting        = the full resolved setting dict; paths inside the Cocoa folder are
                       written with $ROOTDIR (portable()).
      points         = the evaluated points.
      physics_sha256 = digest of the model physics outside the setting.

    Returns:
      dict {"name", "setting" (portable copy), "setting_sha256",
      "points_sha256", "identity" ({"computation_sources_sha256",
      "physics_sha256"}), "identity_sha256", "key_sha256", "reason"}.
      "reason" is filled by lookup().
    """
    setting_text = portable(value=setting, cocoa_root=context["cocoa_root"])
    identity = {
        "computation_sources_sha256": context["sources_sha256"],
        "physics_sha256": physics_sha256,
    }
    key = {
        "name": name,
        "setting": setting_text,
        "setting_sha256": canonical_digest(value=setting_text),
        "points_sha256": points_digest(points=points),
        "identity": identity,
        "identity_sha256": canonical_digest(value=identity),
        "reason": "",
    }

    # The lookup key identifies the physical comparison. A source change is checked
    # separately by replaying a stored prediction.
    key["key_sha256"] = canonical_digest(value={
        "name": key["name"],
        "setting_sha256": key["setting_sha256"],
        "points_sha256": key["points_sha256"],
        "physics_sha256": physics_sha256,
    })
    return key


def read_manifest(
    path,  # folder of the store
):
    """Return the manifest of a store; an empty one when the file is absent.

    Arguments:
      path = the store folder.

    Returns:
      dict {"entries": {key_sha256: entry dict}}.

    Raises:
      ValueError if the expected JSON index is instead a Git LFS pointer
      or unrelated text. Stop rather than treating an unreadable index as
      an empty store; the error names the file to restore or inspect.
    """
    manifest_path = Path(path) / MANIFEST_NAME
    if not manifest_path.is_file():
        return {"entries": {}}
    content = manifest_path.read_bytes()
    if content.startswith(LFS_POINTER_PREFIX):
        raise ValueError(
            f"{manifest_path} is a Git LFS pointer; the manifest is plain text "
            "and must not be stored in LFS (check the .gitattributes rule).")
    manifest = json.loads(content.decode())
    if not isinstance(manifest, dict) or not isinstance(manifest.get("entries"), dict):
        raise ValueError(f"{manifest_path} has no 'entries' table.")
    return manifest


def read_checks(
    path,  # folder of the store
):
    """Return the passed row checks of a store; an empty table when absent.

    The table only saves row checks: a damaged file (cut, not JSON, not a
    table) is read as an empty table, with a printed line, so every entry
    is checked again rather than the step stopping.

    Arguments:
      path = the store folder.

    Returns:
      dict {manifest key: {"computation_sources_sha256", "payload_sha256",
      "row", "delta_chi2", "producer"}}.
    """
    checks_path = Path(path) / CHECKS_NAME
    if not checks_path.is_file():
        return {}
    try:
        checks = json.loads(checks_path.read_text())
    except (OSError, ValueError) as error:
        print(f"reference store: {checks_path} cannot be read "
              f"({type(error).__name__}); its row checks are repeated", flush=True)
        return {}
    if not isinstance(checks, dict):
        print(f"reference store: {checks_path} holds no table; its row checks "
              "are repeated", flush=True)
        return {}
    return checks


def _check_passed(
    record,  # one checks.json record, or None
    sources_sha256,  # today's computation sources digest
    payload_sha256,  # payload_digest of the entry's numbers
):
    """Return True when a check record is a pass for these numbers under these sources.

    A record counts only for the numbers it checked: an entry saved again
    under the same key (a failed check, --recompute-references, a
    published run) has another payload digest and is checked again. A
    record without "payload_sha256" never counts.

    Arguments:
      record         = the record, or None when the entry has none.
      sources_sha256 = today's sources digest.
      payload_sha256 = the digest of the entry's numbers (manifest).

    Returns:
      bool.
    """
    if record is None:
        return False
    if record.get("computation_sources_sha256") != sources_sha256:
        return False
    return record.get("payload_sha256") == payload_sha256


def _write_json(
    path,  # file to write
    value,  # dict to write as JSON text
):
    """Write a dict as sorted JSON text through a temporary file and a rename.

    An interrupted run leaves the previous complete file.

    Arguments:
      path  = the file.
      value = the dictionary.

    Returns:
      nothing.
    """
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def _find_entry(
    store,  # folder of one store
    key,  # reference_key() result
    sources_sha256,  # computation sources digest of this checkout
    checks,  # read_checks() of every searched store, merged
):
    """Return (manifest key, entry) of the stored entry with this key, or (None, None).

    An entry matches when its name, setting digest, points digest and
    physics digest equal the key's. An old store can hold several
    matching entries computed with different sources (entries written
    while the sources digest was part of the key). The choice, in order:
      1. an entry computed with today's sources;
      2. an entry with a passed row check of its numbers under today's
         sources;
      3. the entry filed under today's key digest (the newest write);
      4. the first of the others in the order of their manifest keys.

    Arguments:
      store          = the store folder.
      key            = the key of the reference.
      sources_sha256 = today's computation sources digest.
      checks         = the passed row checks, by manifest key.

    Returns:
      (manifest key, manifest entry), or (None, None).
    """
    manifest = read_manifest(path=store)
    best = None
    for manifest_key in sorted(manifest["entries"]):
        entry = manifest["entries"][manifest_key]
        identity = entry.get("identity", {})
        if (entry.get("name") != key["name"]
                or entry.get("setting_sha256") != key["setting_sha256"]
                or entry.get("points_sha256") != key["points_sha256"]
                or identity.get("physics_sha256") != key["identity"]["physics_sha256"]):
            continue
        passed = _check_passed(
            record=checks.get(manifest_key),
            sources_sha256=sources_sha256,
            payload_sha256=entry.get("payload_sha256"),
        )
        if identity.get("computation_sources_sha256") == sources_sha256:
            rank = 1
        elif passed:
            rank = 2
        elif manifest_key == key["key_sha256"]:
            rank = 3
        else:
            rank = 4
        # the lowest rank wins; on a tie the first manifest key stays
        if best is None or rank < best[0]:
            best = (rank, manifest_key, entry)
    if best is None:
        return None, None
    return best[1], best[2]


def _entry_file_name(
    key,  # reference_key() result
):
    """Return the file name of an entry: its name made safe, then the key digest.

    Every character outside letters, digits, "-" and "." becomes "_", so
    the name never contains a folder separator.

    Arguments:
      key = the key of the entry.

    Returns:
      text such as "test_w0wa_accuracy_shear_lsst_y1.cosmic_shear_high-0123456789abcdef.npz".
    """
    characters = []
    for character in key["name"]:
        if character.isalnum() or character in "-.":
            characters.append(character)
        else:
            characters.append("_")
    stem = "".join(characters)[:FILE_NAME_LENGTH]
    return f"{stem}-{key['key_sha256'][:16]}.npz"


def _usage(
    context,  # the store context
    key,  # reference_key() result
    file_name,  # file name of the entry inside the store
    status,  # "reused" or "recomputed"
    folder=None,  # the store holding the entry; None = context["path"]
):
    """Append one line of use to context["used"] (the record of the step).

    Arguments:
      context   = the store context.
      key       = the key of the entry.
      file_name = the entry's file name.
      status    = "reused" or "recomputed".
      folder    = the store holding the entry (the committed store for an entry a test run
                  reused from it); None = context["path"].

    Returns:
      nothing.
    """
    if folder is None:
        folder = context["path"]
    # a test run's store is named by the committed store's path
    # (baseline_yamls.stable_path), so the records of two runs agree
    from .baseline_yamls import stable_path

    folder = os.path.relpath(stable_path(os.path.realpath(str(folder))),
                             os.path.realpath(str(context["cocoa_root"])))
    context["used"].append({
        "file": os.path.join(folder, file_name),
        "name": key["name"],
        "key_sha256": key["key_sha256"],
        "setting_sha256": key["setting_sha256"],
        "points_sha256": key["points_sha256"],
        "identity_sha256": key["identity_sha256"],
        "status": status,
        "reason": key["reason"],
    })


def lookup(
    context,  # the store context
    key,  # reference_key() result
    check=False,  # True when the caller runs check_stored_row on a pending entry
):
    """Return a stored entry with this key, or None when it must be computed.

    The checks, in order (the first that fails sets key["reason"] and
    returns None):
      1. --recompute-references was not given (context["recompute"]);
      2. a manifest holds an entry with the four key parts (_find_entry;
         the run's store first, then in a test run the committed store);
      3. the entry's file exists and is not a Git LFS pointer;
      4. the file holds the entry's manifest key, and the digest of its
         numbers (payload_digest) equals the manifest's;
      5. the entry was computed with today's sources, or a row check of
         these numbers passed under today's sources (_check_passed);
         otherwise, with check=True, the entry comes back with
         "check_pending" True, and with check=False it is a miss.

    Arguments:
      context = the store context.
      key     = the key of the reference.
      check   = True when the caller can compute one row of the reference and calls
                check_stored_row on a pending entry before using it; False (a caller with no
                row evaluator) turns a pending entry into a miss.

    Returns:
      dict {"vectors" (float64 (n_points, n_data)), "mask" (int8
      (n_data,)), "precision_sha256", "file", "store" (the folder holding
      it), "manifest_key", "payload_sha256", "check_pending" (bool)} for a
      stored entry, or
      None. An entry with no pending check is listed in context["used"];
      check_entry() must then compare its precision digest and mask with
      the caller's model.
    """
    if context["recompute"]:
        key["reason"] = "--recompute-references"
        return None
    # the passed checks of both stores; the run's records come last, so
    # they replace a committed record of the same entry
    checks = {}
    if context.get("committed") is not None:
        checks.update(read_checks(path=context["committed"]))
    checks.update(read_checks(path=context["path"]))
    # the run's store first, then (in a test run) the committed store
    store = Path(context["path"])
    (
        manifest_key,
        entry,
    ) = _find_entry(
        store=store,
        key=key,
        sources_sha256=context["sources_sha256"],
        checks=checks,
    )
    if entry is None and context.get("committed") is not None:
        store = Path(context["committed"])
        (
            manifest_key,
            entry,
        ) = _find_entry(
            store=store,
            key=key,
            sources_sha256=context["sources_sha256"],
            checks=checks,
        )
    if entry is None:
        key["reason"] = "no stored entry with this key"
        return None
    path = store / entry["file"]
    if not path.is_file():
        key["reason"] = f"{entry['file']} is missing"
        return None
    with open(path, "rb") as handle:
        head = handle.read(len(LFS_POINTER_PREFIX))
    if head.startswith(LFS_POINTER_PREFIX):
        key["reason"] = f"{entry['file']} is a Git LFS pointer (run git lfs pull)"
        return None
    try:
        with np.load(path, allow_pickle=False) as saved:
            vectors = np.array(saved["vectors"], dtype="float64")
            mask = np.array(saved["mask"], dtype="int8")
            precision_sha256 = str(saved["precision_sha256"])
            diagonal = saved.get("precision_diagonal")
            probe = saved.get("precision_probe")
            stored_key = str(saved["key_sha256"])
    except READ_ERRORS as error:
        key["reason"] = f"{entry['file']} cannot be read ({type(error).__name__})"
        return None
    if stored_key != manifest_key:
        key["reason"] = f"{entry['file']} holds another key"
        return None
    numbers = payload_digest(
        vectors=vectors,
        mask=mask,
        precision_sha256=precision_sha256,
    )
    if numbers != entry["payload_sha256"]:
        key["reason"] = f"{entry['file']}: its numbers differ from the manifest digest"
        return None
    # a pending entry was computed with other sources and has no passed
    # row check of these numbers under today's sources
    computed_with = entry.get("identity", {}).get("computation_sources_sha256")
    passed = _check_passed(
        record=checks.get(manifest_key),
        sources_sha256=context["sources_sha256"],
        payload_sha256=numbers,
    )
    pending = computed_with != context["sources_sha256"] and not passed
    if pending and not check:
        key["reason"] = (f"{entry['file']} was computed with other sources and "
                         "this step runs no row check")
        return None
    if pending:
        key["reason"] = (f"{entry['file']} was computed with other sources; "
                         "one row is checked before reuse")
    elif computed_with == context["sources_sha256"]:
        key["reason"] = "the key, the file and the manifest digest match"
    else:
        key["reason"] = ("the key, the file and the manifest digest match; row "
                         f"{checks[manifest_key]['row']} passed its check with "
                         "today's sources")
    if not pending:
        _usage(
            context=context,
            key=key,
            file_name=entry["file"],
            status="reused",
            folder=store,
        )
    return {
        "vectors": vectors,
        "mask": mask,
        "precision_sha256": precision_sha256,
        "precision_diagonal": diagonal,
        "precision_probe": probe,
        "file": entry["file"],
        "store": store,
        "manifest_key": manifest_key,
        "payload_sha256": numbers,
        "check_pending": pending,
    }


def previous_run_folders(
    run,  # current RUN folder under chains/data_vector_tests
    step,  # exact completed step name
):
    """Return sorted sibling runs whose last record of a step succeeded.

    Both the summary status and the progress completion marker must agree.
    An absent, malformed, or linked record is ignored.

    Arguments:
      run  = current run folder below chains/data_vector_tests.
      step = exact step name recorded by run_end_to_end.sh.

    Returns:
      list of sibling Path objects in deterministic name order.
    """
    current = Path(run)
    runs = current.parent
    if (runs.name != "data_vector_tests" or not runs.is_dir()
            or not isinstance(step, str) or not step
            or any(character.isspace() for character in step)):
        return []
    successful = []

    # Only real sibling directories qualify. A symbolic link could lead back into the
    # current run or outside its project.
    for candidate in sorted(runs.iterdir()):
        if candidate == current or not candidate.is_dir() or candidate.is_symlink():
            continue
        summary = candidate / "summary.txt"
        progress = candidate / "progress.txt"
        if (summary.is_symlink() or progress.is_symlink()
                or not summary.is_file() or not progress.is_file()):
            continue
        try:

            # A resumed run can list a step several times. The final entry in each
            # file is the one that determines eligibility.
            summary_status = None
            for line in summary.read_text().splitlines():
                fields = line.split("\t")
                if (len(fields) == 4 and fields[0].isdigit()
                        and fields[1] == step):
                    summary_status = fields[2]
            progress_status = None
            for line in progress.read_text().splitlines():
                fields = line.split()
                if len(fields) == 2 and fields[0] == step:
                    progress_status = fields[1]
        except (OSError, UnicodeError):
            continue
        if summary_status == "0" and progress_status == "1":
            successful.append(candidate)
    return successful


def previous_run_entry(
    context,  # current run's store context
    key,  # reference_key() result after current and committed misses
    step,  # successful step that produced the reference
):
    """Find a verified same-source reference in a successful sibling run.

    Only the current test run's sibling folders are searched. Each candidate
    must have completed the named step, hold the exact key under the current
    computation sources, and pass lookup's full payload check. No prior store
    is changed and the caller's usage list is unchanged.

    Arguments:
      context = current run's store context.
      key     = exact reference key requested by the current run.
      step    = exact step name recorded by run_end_to_end.sh.

    Returns:
      lookup() entry dict, or None. On a hit key["reason"] names its run.
    """
    if context["recompute"]:
        return None
    store = Path(context["path"])
    if store.parts[-3:] != ("tests", "data_vector", "references"):
        return None
    run = store.parents[2]
    if context.get("committed") is None:
        return None

    # Search only runs that completed this step. An interrupted calculation can leave
    # a plausible file with no final score.
    for candidate in previous_run_folders(run=run, step=step):
        previous_store = candidate / "tests" / STORE_SUBFOLDER
        if not previous_store.is_dir():
            continue
        if any(part.is_symlink() for part in (candidate / "tests",
                                               candidate / "tests" / "data_vector",
                                               previous_store)):
            continue
        try:
            manifest_path = previous_store / MANIFEST_NAME
            checks_path = previous_store / CHECKS_NAME
            if manifest_path.is_symlink() or checks_path.is_symlink():
                continue
            if checks_path.is_file():
                checks = json.loads(checks_path.read_text())
                if not isinstance(checks, dict):
                    continue

            # Match the setting, ordered points and computation sources before opening
            # a potentially large prediction file.
            manifest = read_manifest(path=previous_store)
            listed = manifest["entries"].get(key["key_sha256"])
            if not isinstance(listed, dict):
                continue
            identity = listed.get("identity")
            if not isinstance(identity, dict):
                continue
            if (listed.get("name") != key["name"]
                    or listed.get("setting") != key["setting"]
                    or listed.get("setting_sha256") != key["setting_sha256"]
                    or listed.get("points_sha256") != key["points_sha256"]
                    or identity != key["identity"]
                    or listed.get("identity_sha256") != key["identity_sha256"]
                    or identity.get("computation_sources_sha256")
                       != context["sources_sha256"]):
                continue

            # Derive the expected filename from the key. A manifest cannot redirect
            # the read to another file.
            file_name = listed.get("file")
            if file_name != _entry_file_name(key=key):
                continue
            file_path = previous_store / file_name
            if file_path.is_symlink() or not file_path.is_file():
                continue
            previous = make_context(
                path=previous_store,
                cocoa_root=context["cocoa_root"],
                sources_sha256=context["sources_sha256"],
                producer=context["producer"],
            )
            entry = lookup(context=previous, key=dict(key))
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue

        # A pending one-row check is insufficient here. Reuse requires verified arrays
        # with the precision and shape recorded by this producer.
        if (entry is None or entry["check_pending"]
                or entry["manifest_key"] != key["key_sha256"]
                or entry["store"] != previous_store):
            continue
        if (entry["precision_sha256"] != listed.get("precision_sha256")
                or list(entry["vectors"].shape) != listed.get("shape")
                or 2 != entry["vectors"].ndim or 1 != entry["mask"].ndim
                or entry["vectors"].shape[1] != entry["mask"].size
                or not np.isfinite(entry["vectors"]).all()
                or not np.isin(entry["mask"], (0, 1)).all()):
            continue
        key["reason"] = f"reused from successful previous run {candidate.name}"
        return entry
    return None


def save_previous_entry(
    context,  # current run's store context
    key,  # reference_key() result with previous-run reason
    entry,  # previous_run_entry() result
    precision,  # current model's masked inverse covariance
    mask,  # current model's retained-bin mask
    count,  # number of evaluated parameter points
):
    """Save a prior reference in this run after checking its current model.

    Arguments:
      context   = current run's store context, written only by rank zero.
      key       = exact reference key, with the source run in its reason.
      entry     = verified previous-run lookup result.
      precision = current model's masked inverse covariance.
      mask      = current model's retained-bin mask.
      count     = number of evaluated parameter points.

    Returns:
      the file name in this run's store. One reused usage record is appended.

    Raises:
      ValueError when the precision, mask, or vector shape differs.
    """
    check_entry(entry=entry, precision=precision, mask=mask, count=count)
    file_name = save(
        context=context,
        key=key,
        vectors=entry["vectors"],
        precision=precision,
        mask=mask,
    )
    context["used"][-1]["status"] = "reused"
    return file_name


def read_point_table(
    path,  # .npz with names and values, or text table with a "# name ..." header
):
    """Return the points of a saved point table as a list of {name: float}.

    Arguments:
      path = an .npz file with the arrays "names" and "values" (one row per point), or a text
             table whose first line is "# name name ..." and whose rows are the points.

    Returns:
      list of dicts, one per row, in the row order.
    """
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as table:
            names = [str(name) for name in table["names"]]
            values = np.array(table["values"], dtype="float64")
    else:
        names = path.read_text().splitlines()[0].lstrip("#").split()
        values = np.loadtxt(path, ndmin=2, dtype="float64")
    points = []
    for row in values:
        points.append({name: float(value) for name, value in zip(names, row)})
    return points


def reuse_rows(
    context,  # the store context
    old_key,  # reference_key() of the same reference at the old points
    old_points,  # the points of the old entry, in its row order
    new_points,  # the points of this run
    precision=None,  # the caller's masked inverse covariance, for a row check
    evaluate_row=None,  # callable(old row index) -> vector, or None: no row check
    write=True,  # False on MPI ranks other than 0
):
    """Return the stored vectors of the rows an older sample shares with this one.

    After a few rows of a sample are replaced, the entry of the old sample
    still holds the reference vectors of every kept row. This function
    finds that entry and returns its vector of every new point equal to an
    old point (same names, same values). The caller computes the other
    rows and saves the merged entry under its own key; the old entry stays
    in the store.

    An entry computed with other sources is reused only after its row
    check (check_stored_row with precision and evaluate_row, which computes
    the reference at one old point); without evaluate_row such an entry is
    a miss.

    Arguments:
      context    = the store context.
      old_key    = the key the reference had at the old points (same name, setting and
                   physics; old_points as the points).
      old_points = the old points, in the order of the stored rows.
      new_points = the points of this run.
      precision, evaluate_row, write = as in check_stored_row; evaluate_row takes the row
          index of the old entry.

    Returns:
      None when no usable entry has old_key (or its row check failed); else
      dict {"rows": {new row
      index: float64 vector}, "mask", "precision_sha256", "file"}. The
      entry is listed in context["used"] as reused.

    Raises:
      ValueError when the old entry does not hold one row per old point.
    """
    entry = lookup(context=context, key=old_key, check=evaluate_row is not None)
    if entry is None:
        return None
    if not check_stored_row(context=context, key=old_key, entry=entry,
                            precision=precision, evaluate_row=evaluate_row,
                            write=write):
        return None
    if entry["vectors"].shape[0] != len(old_points):
        raise ValueError(f"{entry['file']} holds {entry['vectors'].shape[0]} rows; "
                         f"{len(old_points)} old points were given.")

    # Index the result by its position in the new bank. Matching by old row number
    # would break after a point is inserted.
    rows = {}
    for index, point in enumerate(new_points):
        for old_index, old in enumerate(old_points):
            if dict(point) == dict(old):
                rows[index] = entry["vectors"][old_index]
                break
    return {
        "rows": rows,
        "mask": entry["mask"],
        "precision_sha256": entry["precision_sha256"],
        "precision_diagonal": entry.get("precision_diagonal"),
        "precision_probe": entry.get("precision_probe"),
        "file": entry["file"],
    }


def check_row_index(
    vectors,  # float64 array (n_points, n_data), the stored rows
    precision,  # masked inverse covariance, shape (n_data, n_data)
):
    """Return the index of the check row: the stored row with the largest signal.

    The signal of row i is s_i = v_i^T C^-1 v_i, the chi2 of the vector
    against zero. A change of the computation that rescales the vector
    shifts the chi2 most where the signal is largest, so this row shows
    it most clearly. The choice depends only on the stored numbers and
    the precision, so every run picks the same row. On a tie the lowest
    index wins (numpy.argmax returns the first maximum).

    Arguments:
      vectors   = the stored rows.
      precision = the precision the rows are scored with.

    Returns:
      the row index (int).
    """
    rows = np.asarray(vectors, dtype="float64")
    matrix = np.asarray(precision, dtype="float64")
    # (rows @ matrix) * rows summed over the data axis is v_i^T C^-1 v_i
    # for every row i at once
    signal = np.sum((rows @ matrix) * rows, axis=1)
    return int(np.argmax(signal))


def check_stored_row(
    context,  # the store context
    key,  # reference_key() result
    entry,  # lookup(check=True) result
    precision,  # the caller's masked inverse covariance
    evaluate_row,  # callable(row index) -> float64 array (n_data,)
    write=True,  # False on MPI ranks other than 0: no record is written
):
    """Return True when a stored entry may be reused, after its row check if pending.

    An entry with no pending check returns True at once. Otherwise the
    check row (check_row_index) is computed again with the entry's own
    setting through evaluate_row, and

        delta chi2 = (v_new - v_stored)^T C^-1 (v_new - v_stored)

    is compared with CHECK_LIMIT. A pass is written into checks.json of
    the context's store (the run's copy in a test run, never the
    committed store then), under today's sources digest and the entry's
    payload digest, so the next lookup reuses the same numbers without a
    check. A failure returns False: the
    caller computes the whole reference and saves it (the miss path).

    Arguments:
      context      = the store context.
      key          = the key of the reference; key["reason"] tells the outcome.
      entry        = the stored entry.
      precision    = the precision of the caller's model.
      evaluate_row = function that computes the reference vector of one point (the row index
                     of the entry's points) with the entry's setting, and returns it (n_data
                     values, the layout of the stored rows).
      write        = True writes the pass record; False only decides (every MPI rank decides
                     alike, rank 0 writes).

    Returns:
      True when the entry is reused, False when it must be computed again
      (the row differs, or the precision is not the one the entry was
      scored with). Call it before check_entry, which refuses another
      precision with an error.

    Raises:
      ValueError when the computed row has another shape or a nonfinite
      entry.
    """
    if not entry["check_pending"]:
        return True
    matrix = np.asarray(precision, dtype="float64")
    # the survey data are among the computation sources: a new covariance
    # or mask gives another precision, and the entry is computed again
    if not same_precision(entry=entry, precision=matrix):
        key["reason"] = (f"{entry['file']} was scored with another precision "
                         "(changed data or an older archive requiring an exact match). "
                         "The reference will be computed again.")
        return False
    row = check_row_index(vectors=entry["vectors"], precision=matrix)
    fresh = np.asarray(evaluate_row(row), dtype="float64")
    stored = entry["vectors"][row]
    if fresh.shape != stored.shape or not np.isfinite(fresh).all():
        raise ValueError(
            f"Row check of {entry['file']}: the computed row {row} has shape "
            f"{fresh.shape} (stored {stored.shape}) or a nonfinite entry; the "
            "row evaluator must return the reference vector of that point.")
    difference = fresh - stored
    delta_chi2 = float(difference @ matrix @ difference)
    # "not <" also sends a NaN to the miss path
    if not delta_chi2 < CHECK_LIMIT:
        key["reason"] = (f"row {row} of {entry['file']} differs by delta chi2 "
                         f"{delta_chi2:.3g} (limit {CHECK_LIMIT:g}); computed again")
        return False
    key["reason"] = (f"row {row} of {entry['file']} computed again with today's "
                     f"sources: delta chi2 {delta_chi2:.3g} < {CHECK_LIMIT:g}")
    if write:
        folder = Path(context["path"])
        folder.mkdir(parents=True, exist_ok=True)
        checks = read_checks(path=folder)
        checks[entry["manifest_key"]] = {
            "computation_sources_sha256": context["sources_sha256"],
            "payload_sha256": entry["payload_sha256"],
            "row": row,
            "delta_chi2": delta_chi2,
            "producer": context["producer"],
        }
        _write_json(path=folder / CHECKS_NAME, value=checks)
    entry["check_pending"] = False
    _usage(
        context=context,
        key=key,
        file_name=entry["file"],
        status="reused",
        folder=entry["store"],
    )
    return True


def check_entry(
    entry,  # lookup() result
    precision,  # the caller's masked inverse covariance
    mask,  # the caller's 0/1 mask of the retained data points
    count,  # number of points the caller evaluates
):
    """Check that a reused entry belongs to the caller's data and points.

    The survey data files are among the computation sources: an entry
    computed with other sources passes check_stored_row first, which
    turns another precision into a miss. This check compares what the
    model of this run actually uses: the precision matrix, the mask and
    the number of points.

    Arguments:
      entry     = the reused entry.
      precision = the precision matrix of the caller's model.
      mask      = the mask of the caller's model (any 0/1 numeric array).
      count     = the number of points (rows of the entry).

    Returns:
      nothing.

    Raises:
      ValueError naming the stored file, the part that differs and the
      corrective action (--recompute-references).
    """
    if not same_precision(entry=entry, precision=precision):
        actual = precision_digest(precision=precision)
        raise ValueError(
            f"Stored reference {entry['file']}: its precision digest "
            f"{entry['precision_sha256']} differs from the model's {actual}. "
            "The survey data changed or the older file requires an exact "
            "match. Rerun with --recompute-references.")

    # Equal row counts do not guarantee the same observables. Compare the actual mask
    # before scoring a stored vector.
    retained = np.asarray(mask).astype("int8")
    if not np.array_equal(retained, entry["mask"]):
        raise ValueError(
            f"Stored reference {entry['file']}: its mask differs from the "
            "model's mask; rerun with --recompute-references.")
    if entry["vectors"].shape != (count, retained.size):
        raise ValueError(
            f"Stored reference {entry['file']} holds vectors of shape "
            f"{entry['vectors'].shape}; the run needs ({count}, {retained.size}). "
            "Rerun with --recompute-references.")


def save(
    context,  # the store context
    key,  # reference_key() result
    vectors,  # float64 array (n_points, n_data)
    precision,  # masked inverse covariance the vectors are scored with
    mask,  # 0/1 array (n_data,) of the retained data points
):
    """Write one entry and its manifest line. Call it on MPI rank 0 only.

    The .npz goes through common.save_npz_deterministic (a temporary file,
    then a rename), and so does the manifest: an interrupted run leaves
    the previous complete files. The manifest is read again just before it
    is written, so the entries other steps wrote stay.

    Arguments:
      context   = the store context.
      key       = the key of the reference.
      vectors   = the reference vectors, one row per point.
      precision = the precision matrix of the run.
      mask      = the mask of the retained data points.

    Returns:
      the file name of the entry inside the store.

    Raises:
      ValueError if a vector contains a nonfinite number or its columns do
      not match the mask and precision matrix. Stop before writing, because
      such arrays cannot be scored against this survey covariance.
    """
    # Validate the full vector/precision geometry before creating a store
    # directory; an invalid reference must leave no publishable file behind.
    rows = np.array(vectors, dtype="float64")
    retained = np.asarray(mask).astype("int8")
    if 2 != rows.ndim or rows.shape[1] != retained.size:
        raise ValueError(
            f"Reference {key['name']}: vectors of shape {rows.shape} and a mask "
            f"of {retained.size} entries; one row of {retained.size} values per "
            "point is required.")
    if np.shape(precision) != (retained.size, retained.size):
        raise ValueError(
            f"Reference {key['name']}: the precision has shape "
            f"{np.shape(precision)}, the mask {retained.size} entries.")
    if not np.isfinite(rows).all():
        raise ValueError(f"Reference {key['name']}: a vector has a nonfinite entry.")
    matrix = np.asarray(precision, dtype="float64")
    if not np.isfinite(matrix).all():
        raise ValueError(f"Reference {key['name']} has a nonfinite precision matrix.")
    fixed = np.cos(np.arange(len(matrix), dtype="float64"))
    store = Path(context["path"])
    store.mkdir(parents=True, exist_ok=True)
    file_name = _entry_file_name(key=key)
    digest_of_precision = precision_digest(precision=precision)
    # Embed the key and precision fingerprints with the numbers so a later
    # read can detect a file moved under another manifest entry.
    save_npz_deterministic(
        path=store / file_name,
        arrays={
            "vectors": rows,
            "mask": retained,
            "precision_sha256": np.array(digest_of_precision),
            "precision_diagonal": np.diag(matrix),
            "precision_probe": matrix @ fixed,
            "key_sha256": np.array(key["key_sha256"]),
        },
    )
    # Re-read the index after writing the array file so entries produced by
    # other stages of this run remain listed when this entry is added.
    manifest = read_manifest(path=store)
    manifest["entries"][key["key_sha256"]] = {
        "name": key["name"],
        "file": file_name,
        "setting": key["setting"],
        "setting_sha256": key["setting_sha256"],
        "points_sha256": key["points_sha256"],
        "identity": key["identity"],
        "identity_sha256": key["identity_sha256"],
        "payload_sha256": payload_digest(
            vectors=rows,
            mask=retained,
            precision_sha256=digest_of_precision,
        ),
        "precision_sha256": digest_of_precision,
        "shape": list(rows.shape),
        "producer": context["producer"],
    }
    _write_json(path=store / MANIFEST_NAME, value=manifest)
    _usage(
        context=context,
        key=key,
        file_name=file_name,
        status="recomputed",
    )
    return file_name


def usage_lines(
    context,  # the store context
):
    """Return one text line per entry a step used, for a text record.

    Arguments:
      context = the store context.

    Returns:
      list of str, each "reference store: <file> <status> key <digest>
      (<reason>)"; empty when the step used no entry.
    """
    lines = []
    for used in context["used"]:
        lines.append(
            f"reference store: {used['file']} {used['status']} key "
            f"{used['key_sha256']} (setting {used['setting_sha256'][:16]}, points "
            f"{used['points_sha256'][:16]}, identity {used['identity_sha256'][:16]}; "
            f"{used['reason']})")
    return lines


def publish_store(
    run_store,  # the store of a test run (RUN/tests/data_vector/references)
    committed,  # the committed store (tests/data_vector/references)
):
    """Copy every entry and row check of a run's store into the committed store.

    Each entry's .npz is copied, then the committed manifest is read
    again and the run's entries are added to it (an entry with the same
    key is replaced), and the manifest is written through a temporary
    file and a rename. The run's passed row checks (checks.json) are
    added to the committed checks.json the same way. Entries and checks
    of the committed store that the run did not write stay.

    Arguments:
      run_store = the run's store folder.
      committed = the committed store folder.

    Returns:
      the list of the files written (str): the entries, then the
      manifest, then checks.json; empty when the run's store has no
      entry and no row check.
    """
    import shutil

    run_manifest = read_manifest(path=run_store)
    run_checks = read_checks(path=run_store)
    if not run_manifest["entries"] and not run_checks:
        return []
    committed = Path(committed)
    committed.mkdir(parents=True, exist_ok=True)
    written = []

    # Copy each vector file before adding its name to the destination manifest.
    if run_manifest["entries"]:
        for key_sha256 in sorted(run_manifest["entries"]):
            name = run_manifest["entries"][key_sha256]["file"]
            shutil.copyfile(Path(run_store) / name, committed / name)
            written.append(str(committed / name))
        manifest = read_manifest(path=committed)
        for key_sha256 in sorted(run_manifest["entries"]):
            manifest["entries"][key_sha256] = run_manifest["entries"][key_sha256]
        _write_json(path=committed / MANIFEST_NAME, value=manifest)
        written.append(str(committed / MANIFEST_NAME))

    # Keep existing checks for unrelated settings when merging the new validation
    # records.
    if run_checks:
        checks = read_checks(path=committed)
        for key_sha256 in sorted(run_checks):
            checks[key_sha256] = run_checks[key_sha256]
        _write_json(path=committed / CHECKS_NAME, value=checks)
        written.append(str(committed / CHECKS_NAME))
    return written


def verify_store(
    path,  # folder of the store
):
    """Check every manifest entry against its file, without any model.

    Arguments:
      path = the store folder.

    Returns:
      (checked, problems): the number of entries whose file holds the
      manifest's numbers, and a list of text lines, one per entry that
      would not be reused (missing file, LFS pointer, other numbers) and
      one per .npz file the manifest does not list. A file that cannot
      be read (damaged or truncated) is listed, not raised.

    Raises:
      ValueError when the manifest itself cannot be read (read_manifest).
    """
    store = Path(path)
    manifest = read_manifest(path=store)
    checked = 0
    problems = []
    listed = set()
    for key_sha256 in sorted(manifest["entries"]):
        entry = manifest["entries"][key_sha256]
        listed.add(entry["file"])
        file_path = store / entry["file"]
        if not file_path.is_file():
            problems.append(f"{entry['file']}: missing")
            continue
        with open(file_path, "rb") as handle:
            head = handle.read(len(LFS_POINTER_PREFIX))
        if head.startswith(LFS_POINTER_PREFIX):
            problems.append(f"{entry['file']}: a Git LFS pointer (run git lfs pull)")
            continue
        # a damaged or truncated file is listed, as lookup() treats it
        # as a miss; it is not an error of the check
        try:
            with np.load(file_path, allow_pickle=False) as saved:
                numbers = payload_digest(
                    vectors=saved["vectors"],
                    mask=saved["mask"],
                    precision_sha256=str(saved["precision_sha256"]),
                )
                stored_key = str(saved["key_sha256"])
        except READ_ERRORS as error:
            problems.append(f"{entry['file']}: cannot be read ({type(error).__name__})")
            continue
        if stored_key != key_sha256 or numbers != entry["payload_sha256"]:
            problems.append(f"{entry['file']}: its key or numbers differ from the manifest")
            continue
        checked += 1
    if store.is_dir():
        for file_path in sorted(store.glob("*.npz")):
            if file_path.name not in listed:
                problems.append(f"{file_path.name}: not listed in {MANIFEST_NAME}")
    return checked, problems
