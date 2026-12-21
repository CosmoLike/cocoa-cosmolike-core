"""Notebook result caches and the MPI job helpers of the derivative drivers.

How to read this module
-----------------------
The module has two parts. The first keeps a notebook's expensive results
in .npz files: a cache is read when present, built when missing, and
never replaced. The second serves the MPI derivative drivers. MPI
(Message Passing Interface) runs one script as several cooperating
processes; these helpers spread independent jobs over the processes and
group tomographic bins into batches.

Read the cache part first, in this order:
  - cache_name: the name of a cache, from what it holds, the bin layout,
    a variant and the accuracy tier;
  - read_or_build: the one call a notebook makes per cache;
  - write_fisher_cache, read_fisher_cache_header and read_fisher_cache:
    write a result with its record, read the record alone, and read the
    result after comparing its record with the current settings;
  - cache_record, _differences and _file_differences: how a record is
    built and how two records are compared;
  - checked_chains_path: checks that a default output path stays below
    the project's chains/.
The other private helpers (_cache_path, _plain, _flatten, _same_setting,
_check_result_keys and the two _publish functions) do one step each.

Read the MPI part when tracing a driver; the comment above pair_coloring
defines its terms:
  - pair_coloring and bins_of_color: bins that share a cross spectrum go
    to different batches;
  - task_owners and run_owned_jobs: which process (rank) runs which job,
    the loop that runs the jobs, and the results gathered on rank 0;
  - peak_rss_mb: the peak memory the run reports print.

A project's notebooks keep their expensive results (data vectors,
derivatives, Fisher matrices) in <folder>/<name>.npz, where <folder> is the
project's chains/ (not in git). read_or_build reads the file when it is
there, and otherwise computes the result and writes it, so each notebook
runs on its own on a fresh clone and reuses its caches afterwards.

A file is never replaced. A cache made with other settings stops the read,
with a message naming every difference; write_fisher_cache refuses an
existing file unless it is called with overwrite=True.

The file layout. A cache is one .npz file (numpy's zip archive of arrays):
  - each array of the result is stored under its path in the result,
    joined by "/" (e.g. "ops/b1");
  - the other entries of the result (numbers, text, lists of them) go to
    the JSON text entry "__values__";
  - the JSON text entry "__record__" says how the cache was made:

      {"name", "created", "settings": {flat key: value}, "parameters": [...],
       "data_files": {file name: sha256}}

"settings" is the settings dict the caller passed, flattened with "/"
(e.g. {"camb": {"lmax": 2000}} becomes {"camb/lmax": 2000}). The keys that
end in data_files/<file> are data-file checksums: the SHA-256 digest of the
file, a 64-character text that changes when any byte of the file changes.

The checksums go to "data_files", keyed by the file name when that name is
unique and by the full settings path when two inputs share a name (e.g. two
datasets' mask.txt), so neither checksum can replace the other. A read with
settings compares both entry by entry. The file holds no pickles (Python's
serialized objects), so reading a cache runs no code.

A "tier" is a label of the accuracy settings a result was computed with,
for example "final" (the settings of the published numbers) or
"exploration" (faster settings for quick checks). The project defines the
tiers; here the label is only part of the cache name and, on a read, can be
required to match.

Every cache function takes the cache folder as its folder argument; a
project wraps them with its own chains/ as the default."""

import datetime
import errno
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np


def checked_chains_path(
    project,  # project directory containing chains/
    output,  # requested file or subdirectory, relative to the working directory
):
    """Resolve a default output below the project's chains directory.

    A project may link chains to scratch storage. Reject links back into
    project inputs and paths that escape the output directory. Return the
    resolved Path so mkdir never creates intermediate folders before '..'.

    Arguments:
      project = survey project root.
      output  = requested file or folder below chains/.

    Returns:
      Absolute Path after following links, including a link to scratch storage.

    Raises:
      ValueError for a missing name, a file in place of chains/ or an escape.
    """
    project = Path(project).resolve()
    try:
        chains = (project / "chains").resolve()
        path = Path(output).resolve()
    except (TypeError, ValueError, OSError, RuntimeError) as error:
        raise ValueError(
            f"Cannot resolve {output!r} for {project}. "
            "Choose a valid path below chains/ and check the links."
        ) from error
    if chains.exists() and not chains.is_dir():
        raise ValueError(
            f"{chains} is a file. Provide a directory or a link to a scratch "
            "directory for chains/."
        )
    if (project.is_relative_to(chains)
            or chains != project / "chains" and chains.is_relative_to(project)):
        raise ValueError(
            f"Unsafe chains directory for {project}: {chains}. "
            "Use the project's chains/ or link it to external scratch storage."
        )
    if chains not in path.parents:
        raise ValueError(
            f"Output {output} must be below the project's chains/ directory "
            f"({chains}). Choose a path there."
        )
    return path


# A cache name is lower-case letters, digits and underscores, e.g.
# model_derivatives_dz0p05_final: what it holds, the layout, the tier.
# The regular expression [a-z0-9_]+ means "one or more characters, each a
# lower-case letter, a digit or an underscore"; re.fullmatch requires the
# whole name to match. Excluding "/" and "." keeps a name from pointing into
# another folder or carrying its own suffix.
CACHE_NAME_PATTERN = r"[a-z0-9_]+"


def cache_name(
    quantity,  # what the cache holds, e.g. 'model_derivatives'
    layout=None,  # the project's tag of a tomographic-bin layout
    variant=None,  # a project tag of a variant of the layout
    tier="final",  # the accuracy tier of the result
):
    """Return the name of a cache: <quantity>[_<layout>][_<variant>]_<tier>.

    Every notebook and script builds its cache names here, so that they all
    find one cache under one name. Only the layout, the variant and the tier
    go into the name. Every other setting is in the cache's record and is
    compared on a read.

    Arguments:
      quantity = what the cache holds, e.g. 'model_derivatives', 'model_scale_cuts',
                 'linear_probes'.
      layout   = the project's tag of a tomographic-bin layout, or None for a cache of
                 every layout. In lssty1xdesi, 'dz0p02' means redshift bins of width
                 Delta z = 0.02 ('p' stands for the decimal point) and 'dcom62' bins
                 of comoving width 62 Mpc.
      variant  = a project tag of a variant of the layout ('pairmax', 'sigv600',
                 'lsst_ab3'), or None.
      tier     = the accuracy tier of the result ('final' or 'exploration'; see the
                 module docstring).

    Returns:
      str, e.g. cache_name('model_derivatives', 'dz0p02', 'pairmax') =
      'model_derivatives_dz0p02_pairmax_final'.

    Raises:
      ValueError when the name holds a character outside CACHE_NAME_PATTERN.
    """
    parts = [quantity]

    if layout is not None:
        parts.append(str(layout))

    if variant is not None:
        parts.append(str(variant))

    parts.append(tier)
    name = "_".join(parts)

    if re.fullmatch(CACHE_NAME_PATTERN, name) is None:
        raise ValueError(
            f"cache name {name!r}: lower case letters, digits and underscores",
        )

    return name


def _cache_path(
    folder,  # the cache folder (the project's chains/); None is refused
    name,  # the bare cache name, as cache_name returns it
):
    """Return folder/<name>.npz.

    Arguments:
      folder = the cache folder (the project's chains/); None is refused.
      name   = the bare cache name, as cache_name returns it.

    Raises:
      ValueError unless name is a bare cache name (no folder, no suffix), or
      when folder is None.
    """
    if not isinstance(name, str) or re.fullmatch(CACHE_NAME_PATTERN, name) is None:
        raise ValueError(
            f"cache name {name!r}: lower case letters, digits and "
            "underscores, without a folder or the .npz suffix",
        )

    if folder is None or "" == folder:
        raise ValueError(
            f"Invalid cache folder {folder!r}. Supply the project's chains/ folder."
        )

    return os.path.join(folder, name + ".npz")


def _plain(value):
    """Return value in JSON types: numpy scalars and arrays become numbers and lists.

    Dictionaries, lists and tuples are converted entry by entry (tuples become
    lists, dictionary keys become text). Other values are returned unchanged.
    """
    if isinstance(value, dict):
        out = {}
        for key in value:
            out[str(key)] = _plain(value[key])
        return out

    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.append(_plain(item))
        return out

    if isinstance(value, np.ndarray):
        return value.tolist()

    # np.generic is the base class of numpy scalars (np.float64, np.int64...).
    if isinstance(value, np.generic):
        return value.item()

    return value


def _flatten(
    value,  # the nested dict (or a leaf)
    prefix,  # the path of value so far ("" at the top)
    out,  # the dict being filled
):
    """Fill out with {path joined by "/": leaf} of a nested dict, and return out.

    Example: _flatten({"a": {"b": 1}, "c": 2}, "", {}) = {"a/b": 1, "c": 2}.
    An empty dict is a leaf, so it is kept.

    Arguments:
      value  = the nested dict (or a leaf).
      prefix = the path of value so far ("" at the top).
      out    = the dict being filled.
    """
    if isinstance(value, dict) and not value and not prefix:
        return out
    if isinstance(value, dict) and value:
        for key in value:
            if prefix:
                path = f"{prefix}/{key}"
            else:
                path = str(key)
            _flatten(
                value[key],
                path,
                out,
            )
    else:
        if prefix in out:
            raise ValueError(f"Cache settings contain duplicate path {prefix!r}")
        out[prefix] = value

    return out


def _check_setting_keys(value, in_data_files=False):
    """Reject ambiguous setting names while allowing relative file paths.

    Arguments:
      value = nested settings dictionary or leaf.
      in_data_files = true only below a data_files key.

    Returns:
      Nothing; raises ValueError for names that cannot flatten safely.
    """
    if not isinstance(value, dict):
        return
    for key, child in value.items():
        if (not isinstance(key, str) or not key
                or ("/" in key and not in_data_files)):
            raise ValueError(f"Invalid cache setting key {key!r}")
        _check_setting_keys(child, in_data_files or "data_files" == key)


def _unflatten_settings(flat):
    """Rebuild the nested settings of a cache record from its slash-joined paths.

    Arguments:
      flat = the settings dictionary of a record, with the checksums removed.

    Returns:
      The nested settings in JSON types.

    Raises:
      ValueError if a path is empty or is also a parent of another setting.
    """
    if not isinstance(flat, dict):
        raise ValueError("Cache settings must be a flat dictionary")

    nested = {}
    for path, value in flat.items():
        parts = path.split("/")
        if not all(parts):
            raise ValueError(f"Invalid cache setting path {path!r}")
        parent = nested
        for index, part in enumerate(parts[:-1], start=1):
            prefix = "/".join(parts[:index])
            # A leaf, even an empty dictionary, cannot also be a branch.
            # Check the complete flat mapping so the order cannot hide a collision.
            if prefix in flat:
                raise ValueError(f"Colliding cache setting paths {prefix!r} and {path!r}")
            parent = parent.setdefault(part, {})
        parent[parts[-1]] = value
    return nested


def cache_record(
    name,  # the cache name
    settings,  # the nested settings dict
    result=None,  # the result; its "names" entry, if any, becomes "parameters"
):
    """Return the record of a cache: its settings flat, the data files apart.

    The same function builds the record that write_fisher_cache stores and
    the record of the current settings that read_fisher_cache compares with
    it, so both sides are flattened and keyed by one rule.

    Arguments:
      name     = the cache name.
      settings = the nested settings dict.
      result   = the result; its "names" entry, if any, becomes "parameters".

    Returns:
      dict {"name", "created", "settings", "data_files"[, "parameters"]},
      in JSON types.
    """
    _check_setting_keys(settings)
    flat = _plain(_flatten(settings, "", {}))
    try:
        json.dumps(flat, allow_nan=False)
    except ValueError as error:
        raise ValueError("Cache settings need finite JSON numbers") from error

    record = {
        "name": name,
        "created": datetime.date.today().isoformat(),
        "settings": {},
        "data_files": {},
    }

    # A key ending in data_files/<file> is a checksum (the project's settings
    # function, model_settings in lssty1xdesi, puts them there); every other
    # key is a setting.
    checksums = {}
    for key in flat:
        parts = key.split("/")
        if "data_files" in parts[:-1]:
            checksums[key] = flat[key]
        else:
            record["settings"][key] = flat[key]

    # A unique file name is the key on its own; two inputs with the same file
    # name keep their full settings path, so the second checksum cannot
    # overwrite the first. Example: the keys a/data_files/mask.txt and
    # b/data_files/mask.txt stay as they are, while a lone
    # a/data_files/source.nz becomes source.nz.
    #
    # files = the last path part (the file name) of every checksum key, in
    # order; files.count(file) is how many inputs carry that name, and the
    # one-line "if ... else" picks the short key only when it is 1.
    files = [key.split("/")[-1] for key in checksums]
    for key, value in checksums.items():
        file = key.split("/")[-1]
        record["data_files"][file if 1 == files.count(file) else key] = value

    if isinstance(result, dict) and "names" in result:
        record["parameters"] = _plain(result["names"])

    # The JSON round trip turns the current record into exactly what a stored
    # one reads back as (tuples become lists, for example), so the two compare.
    return json.loads(json.dumps(record))


def _file_differences(
    stored,  # the "data_files" of the stored record
    current,  # the "data_files" of the current record
):
    """Return one line per data-file checksum that differs between two records.

    A record keys a checksum by the file name, or by its full settings path
    when two inputs share a name (cache_record). When one current input has
    a name, both records use the bare name and the two checksums are
    compared directly.

    Cache files exist whose records keep one checksum per bare name even
    where several inputs shared it; the current record then holds that
    name under two or more full paths. The stored record has only one
    checksum for all of them, so it cannot show what the others were when
    the cache was written.

    This counts as a difference and the cache must be recomputed, even if
    every current entry happens to carry the stored checksum. A stored key
    with no current entry, and a current key with no stored entry, also
    count as differences.

    Arguments:
      stored  = the "data_files" of the stored record.
      current = the "data_files" of the current record.

    Returns:
      list of str, empty when every checksum agrees.
    """
    out = []

    # by_name = {file name: [(current key, checksum), ...]}, the current
    # entries of each file name, whether keyed short or by path.
    # setdefault(name, []) returns the list already stored under name, or
    # stores an empty list and returns it, so append always has a list.
    by_name = {}
    for key, value in current.items():
        by_name.setdefault(key.split("/")[-1], []).append((key, value))

    # covered = the current keys already matched to a stored key; the last
    # loop reports every current key left out as new.
    covered = set()
    for key, value in stored.items():
        if key in current:
            covered.add(key)
            if current[key] != value:
                out.append(f"{key}: cache {value}, now {current[key]}")
            continue

        # A bare name in the stored record matches only when one current
        # input carries that name; with several, the checksums the stored
        # record did not keep cannot be verified. A stored full path that is
        # not among the current keys has no current entry at all.
        entries = by_name.get(key, []) if "/" not in key else []
        if not entries:
            out.append(f"{key}: cache {value}, now (absent)")
            continue
        if 1 < len(entries):
            for current_key, _ in entries:
                covered.add(current_key)
            out.append(
                f"{key}: cache stored one checksum, now {len(entries)} "
                "inputs share this name; recompute the cache",
            )
            continue
        for current_key, current_value in entries:
            covered.add(current_key)
            if current_value != value:
                out.append(f"{current_key}: cache {value}, now {current_value}")

    for key, value in current.items():
        if key not in covered:
            out.append(f"{key}: cache (absent), now {value}")

    return out


def _same_setting(
    old,  # saved JSON value
    new,  # current JSON value
):
    """Compare JSON settings while keeping Boolean flags distinct from numbers."""
    if isinstance(old, bool) or isinstance(new, bool):
        return type(old) is type(new) and old == new
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return False
        for left, right in zip(old, new):
            if not _same_setting(left, right):
                return False
        return True
    if isinstance(old, dict) and isinstance(new, dict):
        if old.keys() != new.keys():
            return False
        for key in old:
            if not _same_setting(old[key], new[key]):
                return False
        return True
    return old == new


def _differences(
    stored,  # the "settings" of the stored record, {flat key: value}
    current,  # the "settings" of the current record, same form
    ignored=(),  # the keys not compared (those comparable drops)
):
    """Return one line per key whose value differs between two flat dicts.

    A key present on one side only shows "(absent)" on the other. Keys in
    ignored are skipped.

    Arguments:
      stored  = the "settings" of the stored record, {flat key: value}.
      current = the "settings" of the current record, same form.
      ignored = the keys not compared (those comparable drops).

    Returns:
      list of str, one "key: cache <stored>, now <current>" line per
      difference, in sorted key order; empty when every value agrees.
    """
    out = []
    every_key = sorted(set(stored) | set(current))

    for key in every_key:
        if key in ignored:
            continue

        old = stored.get(key, "(absent)")
        new = current.get(key, "(absent)")
        if key not in stored or key not in current or not _same_setting(old, new):
            out.append(f"{key}: cache {old}, now {new}")

    return out


def _check_result_keys(result):
    """Check that joining nested result keys with '/' is reversible.

    Arguments:
      result = nested dictionaries of arrays and JSON values.

    Returns:
      None.

    Raises:
      ValueError for ambiguous names or arrays that require pickle.
    """
    if not isinstance(result, dict):
        raise ValueError("A cache result must be a dictionary of named entries.")
    for key, value in result.items():
        if (not isinstance(key, str) or not key or "/" in key
                or key in ("__record__", "__values__", "file", "allow_pickle")):
            raise ValueError(
                f"Invalid cache result key {key!r}. Use a nonempty name without "
                "'/' or a reserved archive name."
            )
        if isinstance(value, dict):
            _check_result_keys(value)
        elif isinstance(value, np.ndarray) and value.dtype.hasobject:
            raise ValueError(
                f"Cache entry {key!r} contains Python objects. "
                "Convert it to a numeric or text array for pickle-free storage."
            )


def _publish_with_claim(
    partial,  # completed temporary archive
    path,  # requested cache path
):
    """Publish a completed archive atomically on a filesystem without hard links."""
    claim = Path(str(path) + ".claim")
    try:
        descriptor = os.open(claim, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise FileExistsError(
            f"Cache claim {claim} already exists; check whether another writer "
            "is active, then remove this claim only if that writer has stopped"
        ) from error
    os.close(descriptor)
    try:
        if os.path.lexists(path):
            raise FileExistsError(
                f"{path} exists; nothing was written. Pass "
                "overwrite=True to replace it"
            )
        os.replace(partial, path)
    finally:
        claim.unlink()


def _publish_without_overwrite(
    partial,  # completed temporary archive
    path,  # requested cache path
):
    """Claim a cache name before exposing the complete temporary archive."""
    try:
        os.link(partial, path)
    except OSError as error:
        unsupported = (
            errno.ENOSYS,
            errno.EOPNOTSUPP,
            errno.ENOTSUP,
            errno.EPERM,
            errno.EXDEV,
        )
        if error.errno not in unsupported:
            raise
        _publish_with_claim(partial=partial, path=path)


def write_fisher_cache(
    result,  # nested dicts of numpy arrays, numbers, text and lists
    name,  # the cache name, e.g. 'model_derivatives_dz0p05_final'
    settings,  # configuration saved with the cached numerical result
    overwrite=False,  # True to replace an existing file
    folder=None,  # the folder of the file; the project's cache folder (required)
):
    """Write a computed result to <folder>/<name>.npz with its record.

    Arguments:
      result    = nested dicts of numpy arrays, numbers, text and lists.
      name      = the cache name, e.g. 'model_derivatives_dz0p05_final'.
      settings  = the settings it was computed with (model_settings for each model
                  among them).
      overwrite = True to replace an existing file.
      folder    = the folder of the file; the project's cache folder (required).

    Returns:
      the path written.

    Raises:
      FileExistsError when the file exists and overwrite is False.
      ValueError for ambiguous keys or arrays that require pickle.
    """
    path = _cache_path(folder, name)

    if os.path.lexists(path) and not overwrite:
        raise FileExistsError(
            f"{path} exists; nothing was written. Pass "
            "overwrite=True to replace it",
        )

    # Arrays are stored as arrays; every other leaf goes to the JSON entry.
    # The two JSON texts are stored as np.array(text), a zero-dimensional
    # array holding one string; read_fisher_cache gets the string back with
    # .item().
    _check_result_keys(result)
    arrays = {}
    values = {}
    flat = _flatten(
        result,
        "",
        {},
    )
    for key in flat:
        if isinstance(flat[key], np.ndarray):
            arrays[key] = flat[key]
        else:
            values[key] = _plain(flat[key])

    arrays["__values__"] = np.array(json.dumps(values))

    record = cache_record(
        name,
        settings,
        result,
    )
    arrays["__record__"] = np.array(json.dumps(record, indent=1))

    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Write to a temporary name first, then rename: an interrupted write
    # leaves no truncated cache under the real name.
    # Concurrent jobs need distinct temporary files. A hard link publishes
    # the completed file only if no other job has claimed the name.
    with tempfile.NamedTemporaryFile(
        dir=folder,
        suffix=".partial",
        delete=False,
    ) as stream:
        partial = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.close()
            if overwrite:
                os.replace(partial, path)
            else:
                _publish_without_overwrite(partial=partial, path=path)
        finally:
            partial.unlink(missing_ok=True)

    print(f"wrote {path}", flush=True)
    return path


def read_fisher_cache_header(
    name,  # the cache name
    folder=None,  # the folder of the file; the project's cache folder (required)
):
    """Return the record of <folder>/<name>.npz without reading any array.

    np.load on an .npz file reads an entry only when it is indexed, so here
    only the "__record__" entry is decompressed and the arrays stay on disk.

    Arguments:
      name   = the cache name.
      folder = the folder of the file; the project's cache folder (required).

    Returns:
      dict, the record as cache_record built it (see the module docstring).
    """
    path = _cache_path(folder, name)

    with np.load(path, allow_pickle=False) as data:
        record_text = data["__record__"].item()

    return json.loads(record_text)


def read_fisher_cache(
    name,  # the cache name
    settings=None,  # the notebook's settings for this cache
    comparable=None,  # comparison settings required in the cached result
    tier=None,  # Fisher accuracy level whose result is read
    folder=None,  # the folder of the file; the project's cache folder (required)
):
    """Read <folder>/<name>.npz after checking its record; nothing is recomputed.

    Arguments:
      name       = the cache name.
      settings   = the notebook's settings for this cache, or None to skip the
                   comparison. Every flat entry (and every data-file checksum) must
                   equal the stored one.
      comparable = None, or a function(settings) returning the settings without the
                   entries that may differ (file paths, for example). The entries it
                   drops are ignored on both sides. Both inputs are nested settings
                   in JSON types (arrays and tuples become lists), with data-file
                   checksums removed. Those checksums are compared separately and
                   always have to match, even for a different file path.
      tier       = None, or the tier that every "tier" entry of the stored settings
                   must have (entries set to None pass). A stored record with no tier
                   entry set is refused.
      folder     = the folder of the file; the project's cache folder (required).

    Returns:
      the cached result: nested dicts, as write_fisher_cache received them.

    Raises:
      FileNotFoundError without the file; ValueError naming every differing
      setting with both values, or the other tier.
    """
    path = _cache_path(folder, name)

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} does not exist: compute the result and "
            "write it with read_or_build or write_fisher_cache",
        )

    # 1. Read the record, the JSON values and every array. allow_pickle=False
    # makes np.load refuse any entry stored as a pickle, so the read runs no
    # code from the file; the with-block closes the file at its end.
    with np.load(path, allow_pickle=False) as data:
        record = json.loads(data["__record__"].item())
        flat = json.loads(data["__values__"].item())
        for key in data.files:
            if key not in ("__record__", "__values__"):
                flat[key] = data[key]

    # 2. Compare the stored settings and checksums with the current ones.
    if settings is not None:
        current = cache_record(name, settings)

        # Older empty settings were written as a single unnamed dictionary.
        stored = record["settings"]
        if stored == {"": {}}:
            stored = {}

        # Apply the same selector to each side. A stored key absent from the
        # current settings must still be compared if the selector retains it.
        compared_stored = stored
        compared_current = current["settings"]
        if comparable is not None:
            try:
                nested_current = _unflatten_settings(current["settings"])
                kept = cache_record(name, comparable(nested_current))
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{path} cannot select current cache settings ({error!r}); "
                    "supply the required current settings"
                ) from error
            try:
                nested_stored = _unflatten_settings(stored)
                kept_stored = cache_record(name, comparable(nested_stored))
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"{path} cannot select stored cache settings ({error!r}); "
                    "rebuild the cache with the current settings"
                ) from error
            compared_stored = kept_stored["settings"]
            compared_current = kept["settings"]
        lines = _differences(compared_stored, compared_current)
        lines += _file_differences(record["data_files"], current["data_files"])

        if lines:
            raise ValueError(
                f"{path} was made with other settings ({len(lines)} "
                "differ): " + "; ".join(lines),
            )

    # 3. Check the tier: every stored "tier" entry that is set must match.
    if tier is not None:
        tiers = {}
        for key in record["settings"]:
            value = record["settings"][key]
            if "tier" == key.split("/")[-1] and value is not None:
                tiers[key] = value

        wrong_tier = False
        for key in tiers:
            if tiers[key] != tier:
                wrong_tier = True

        if not tiers or wrong_tier:
            raise ValueError(
                f"{path} has the tier entries {tiers}; this notebook "
                f"runs the {tier!r} tier",
            )

    # 4. Rebuild the nested dicts from the "/"-joined keys.
    result = {}
    for key in flat:
        value = flat[key]

        # A zero-dimensional array (one number) comes back as that number.
        if isinstance(value, np.ndarray) and 0 == value.ndim:
            value = value[()]

        # Walk down the path, creating each missing level: setdefault returns
        # the existing dict, or inserts an empty one and returns it.
        parts = key.split("/")
        node = result
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    print(f"read {path} (written {record['created']})", flush=True)
    return result


def read_or_build(
    name,  # the cache name
    settings,  # the settings of the result (stored, and compared on a read)
    build,  # a function with no arguments that returns the result
    comparable=None,  # passed to read_fisher_cache
    tier=None,  # passed to read_fisher_cache
    folder=None,  # the folder of the file; the project's cache folder (required)
):
    """Read <folder>/<name>.npz if it exists; otherwise build the result and write it.

    This is the one call a notebook makes per cache, so that it runs on a
    fresh clone and reuses its caches afterwards.

      - An existing file is read with read_fisher_cache, which raises when its
        settings differ from settings: a cache is never recomputed or replaced
        behind the user's back.
      - A missing file is computed by build() and written with
        write_fisher_cache. The result returned is then read back from the
        file, so both paths give the same types (dictionary keys as text,
        scalars as numbers).

    Arguments:
      name       = the cache name.
      settings   = the settings of the result (stored, and compared on a read).
      build      = a function with no arguments that returns the result; it is called
                   only when the file is missing.
      comparable = passed to read_fisher_cache.
      tier       = passed to read_fisher_cache.
      folder     = the folder of the file; the project's cache folder (required).

    Returns:
      the cached result, as read_fisher_cache returns it.
    """
    path = _cache_path(folder, name)

    current = cache_record(name, settings)
    if os.path.lexists(path):
        print(f"{name}: reading the cache", flush=True)
    else:
        if tier is not None:
            tiers = {
                key: value for key, value in current["settings"].items()
                if "tier" == key.split("/")[-1] and value is not None
            }
            if not tiers or any(value != tier for value in tiers.values()):
                raise ValueError(
                    f"Cannot build cache {name!r} at {path}: requested tier "
                    f"{tier!r} conflicts with settings tier entries {tiers}; "
                    "choose matching settings or a different cache name"
                )
        print(f"{name}: no cache at {path}; computing it", flush=True)
        result = build()
        write_fisher_cache(
            result,
            name,
            settings,
            folder=folder,
        )

    return read_fisher_cache(
        name,
        settings=settings,
        comparable=comparable,
        tier=tier,
        folder=folder,
    )


# Spread independent jobs over MPI ranks, and group bins into batches.
#
# Two pieces of the MPI derivative drivers that do not depend on a project:
#   - pair_coloring and bins_of_color: a greedy coloring of the tomographic
#     bins, so that two bins that share a cross spectrum never sit in the same
#     batch (one batch of bins is stepped together in one evaluation);
#   - task_owners, run_owned_jobs and peak_rss_mb: a fixed assignment of jobs
#     to ranks, the loop that runs a rank's jobs, and the peak memory report.
#
# Words used here:
#   - MPI (Message Passing Interface) runs several copies of one Python
#     program at once (mpirun -n 4 python script.py). Each copy is a rank,
#     numbered 0, 1, ..., N - 1; the communicator (mpi4py's MPI.COMM_WORLD)
#     is the object that tells a copy its rank and the number N of ranks,
#     and that moves data between them.
#   - A job is one independent piece of work, e.g. one data-vector
#     evaluation at one stencil point; its result does not depend on the
#     other jobs, so the jobs can run on any rank in any order.
#   - Why batches of bins. A derivative with respect to a per-bin parameter
#     (the linear bias b_i of lens bin i, for example) steps that parameter
#     and evaluates the data vector again. Stepping the parameters of several
#     bins in one evaluation saves evaluations.
#   - The batch rule. Stepping several bins at once works only if every
#     spectrum depends on at most one stepped bin: then the change of each
#     spectrum belongs to one bin alone. A cross spectrum of bins i and j
#     depends on both, so i and j must go to different batches.
#   - Graph coloring. Giving every bin a "color" such that the two bins of
#     a pair differ is graph coloring; the bins of one color form one batch.
#
# The communicator is passed in, so importing this module does not need mpi4py.


def pair_coloring(
    nbins,  # the number of bins to color (the lens bins, for example)
    pairs,  # the cross pairs, 0-based (i, j)
):
    """Return a color per bin: the smallest one its lower-numbered partners lack.

    The partners of a bin are the bins it forms a cross pair with. The bins
    are colored in bin order (greedy coloring): bin i takes the smallest
    color (0, 1, 2, ...) that none of its already colored partners j < i
    has. Two bins of one pair therefore never share a color.

    The order is fixed, so the coloring is reproducible. A greedy coloring
    need not use the fewest colors possible; it is used because each bin's
    color follows from the rule above and can be checked by hand.

    Example: nbins = 4 and pairs = [(0, 1), (1, 2), (0, 2), (2, 3)].
      bin 0: no colored partner        -> color 0
      bin 1: partner 0 has 0           -> color 1
      bin 2: partners 0, 1 have 0, 1   -> color 2
      bin 3: partner 2 has 2           -> color 0
    The result is [0, 1, 2, 0]: three batches, {0, 3}, {1} and {2}.

    Arguments:
      nbins = the number of bins to color (the lens bins, for example).
      pairs = the cross pairs, 0-based (i, j).

    Returns:
      list of int: the color of every bin, length nbins.
    """
    # partners[i] = the set of bins paired with bin i (both directions).
    # The assignment a, b = pair unpacks the two bin indices in order.
    if (isinstance(nbins, bool) or not isinstance(nbins, (int, np.integer))
            or 0 > nbins):
        raise ValueError(
            f"Invalid bin count {nbins!r}. Supply a nonnegative integer."
        )
    partners = []
    for _ in range(nbins):
        partners.append(set())
    try:
        entries = iter(pairs)
    except TypeError as error:
        raise ValueError("Supply pairs as an iterable of two bin indices.") from error
    for pair in entries:
        try:
            a, b = pair
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid pair {pair!r}. Supply exactly two bin indices."
            ) from error
        for index in (a, b):
            if (isinstance(index, bool)
                    or not isinstance(index, (int, np.integer))
                    or not 0 <= index < nbins):
                raise ValueError(
                    f"Invalid pair {pair!r} for {nbins} bins. "
                    "Use integer indices from 0 through nbins - 1."
                )
        if a == b:
            raise ValueError(
                f"Invalid pair {pair!r}. A bin cannot be paired with itself."
            )
        partners[a].add(b)
        partners[b].add(a)

    color = []
    for i in range(nbins):
        # the colors taken by the partners that are already colored
        used = set()
        for j in partners[i]:
            if j < i:
                used.add(color[j])

        # the smallest free color
        c = 0
        while c in used:
            c += 1
        color.append(c)

    return color


def bins_of_color(
    color,  # the color of every bin (pair_coloring)
    c,  # the color
):
    """Return the 0-based bins of color c, as an int array.

    Arguments:
      color = the color of every bin (pair_coloring).
      c     = the color.

    Returns:
      int array of the bins with color c, in bin order.
    """
    members = []
    for i in range(len(color)):
        if color[i] == c:
            members.append(i)
    return np.array(members, dtype=int)


def task_owners(
    n_tasks,  # the number of jobs, at least 1
    n_ranks,  # the number of MPI ranks
):
    """Return the rank of each task: k mod n_ranks, the last one on the last rank.

    Round robin (job k on rank k mod n_ranks) spreads the jobs evenly. The
    drivers put an evaluation at the fiducial point first and a second one
    last; comparing the two shows whether a parameter step left a changed
    value behind in the process.

    The last job is therefore moved to the last rank: with several ranks it
    then runs in another process than the first fiducial evaluation (rank
    0), after that process has applied its own steps.

    Example: n_tasks = 7, n_ranks = 3 gives [0, 1, 2, 0, 1, 2, 2]: job 6
    would be on rank 0 by round robin and goes to rank 2.

    Arguments:
      n_tasks = the number of jobs, at least 1.
      n_ranks = the number of MPI ranks.

    Returns:
      list of int: the rank of every job.

    Raises:
      ValueError for a nonpositive or noninteger job or rank count.
    """
    for label, count in (("jobs", n_tasks), ("ranks", n_ranks)):
        if (isinstance(count, bool) or not isinstance(count, (int, np.integer))
                or 1 > count):
            raise ValueError(
                f"Invalid number of {label}: {count!r}. Supply a positive integer."
            )
    owners = []
    for k in range(n_tasks):
        owners.append(k % n_ranks)
    owners[n_tasks - 1] = n_ranks - 1
    return owners


def peak_rss_mb():
    """Return this process's peak memory in MB (the run reports print it).

    Returns:
      float: the peak resident set size (the largest physical memory the
      process has used) in MB.
    """
    # resource is a standard module of Unix systems (Linux, macOS);
    # getrusage(RUSAGE_SELF).ru_maxrss is the peak resident set size of this
    # process.
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # macOS reports bytes, Linux kilobytes; MB here is 10^6 bytes
    if "darwin" == sys.platform:
        return peak/1.0e6
    return peak*1024.0/1.0e6


def run_owned_jobs(
    comm,  # the MPI communicator (MPI.COMM_WORLD)
    jobs,  # the job list
    evaluate,  # a function job -> result, run on the owning rank
):
    """Evaluate this rank's share of a job list and gather every result on rank 0.

    Job k runs on the rank task_owners gives it: k mod N (N = the number of
    ranks), the last job on the last rank. Every rank computes the same
    owner list from the same job list, so no message is needed to agree on
    who runs what.

    Each rank evaluates its jobs in list order; only rank 0 prints the time
    of each of its own jobs (the progress lines), so the output does not
    grow with the rank count. comm.gather then sends every rank's
    {job: result} dict to rank 0, which merges them. With one rank (plain
    python or mpirun -n 1) this is the serial run in list order.

    Arguments:
      comm     = the MPI communicator (MPI.COMM_WORLD).
      jobs     = the job list; every rank must hold the same list. Jobs are
                 hashable (tuples), because they key the result dict.
      evaluate = a function job -> result, run on the owning rank.

    Returns:
      (results, timings) on rank 0: results = {job: result}; timings = one
      dict per rank, in rank order, {"jobs", "seconds", "peak_rss_mb"}.
      (None, None) on every other rank.

    Raises:
      ValueError for repeated jobs; RuntimeError when an evaluation fails
      on any rank or a result is missing.
    """
    rank = comm.Get_rank()
    owners = task_owners(n_tasks=len(jobs), n_ranks=comm.Get_size())
    # Results are keyed by the complete job. Check all ranks' assignments
    # before the first evaluation so a repeated key cannot erase a result.
    if len(set(jobs)) != len(jobs):
        raise ValueError(
            "Duplicate MPI jobs would overwrite results. "
            "Give each repeated evaluation a distinct job key."
        )
    evaluation_start = time.perf_counter()

    # mine maps each job of this rank to its result
    mine = {}
    failure = None
    for k in range(len(jobs)):
        if owners[k] == rank:
            job_start = time.perf_counter()
            try:
                mine[jobs[k]] = evaluate(jobs[k])
            except Exception as error:
                failure = (
                    f"rank {rank}, job {k + 1}/{len(jobs)} {jobs[k]!r}: "
                    f"{type(error).__name__}: {error}"
                )
                break
            if 0 == rank:
                print(
                    f"{k + 1}/{len(jobs)} {jobs[k]}: "
                    f"{time.perf_counter() - job_start:.1f} s",
                    flush=True,
                )

    timing = {
        "jobs": len(mine),
        "seconds": time.perf_counter() - evaluation_start,
        "peak_rss_mb": peak_rss_mb(),
    }

    # Every rank reaches this collective even if one evaluator failed.
    failures = comm.allgather(failure)
    problems = [message for message in failures if message is not None]
    if problems:
        raise RuntimeError("MPI evaluation failed: " + "; ".join(problems))

    # gather returns a list of every rank's value on rank 0, None elsewhere
    gathered = comm.gather(mine, root=0)
    timings = comm.gather(timing, root=0)
    if 0 != rank:
        return None, None

    results = {}
    for part in gathered:
        results.update(part)

    missing = []
    for job in jobs:
        if job not in results:
            missing.append(job)
    if missing:
        raise RuntimeError(f"no rank returned the jobs {missing}")
    return results, timings
