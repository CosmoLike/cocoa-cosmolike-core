"""Copy and verify frozen likelihood inputs against a SHA-256 manifest.

How to read this file:
  Read `file_hash` for the byte-level identity check, `copy_inputs` for the frozen
  copy, and `verify_snapshot` for the later comparison with its manifest. The
  companion `test_inputs.py` exercises replacement and mismatch cases.
"""

import hashlib
import json
import shutil


def file_hash(path):
    """Return the SHA-256 of a file, reading at most one MiB at a time.

    Arguments:
        path = pathlib.Path of the input file.
    Returns:
        Hexadecimal digest string identifying the file's bytes.
    """
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(1024 * 1024)
            if not block:
                break
            result.update(block)
    return result.hexdigest()


def verify_snapshot(tests):
    """Check every frozen file against the copied manifest; return its hashes.

    Arguments:
        tests = private directory containing frozen/ and manifest_sha256.json.
    Returns:
        Dictionary mapping relative filenames to SHA-256 strings.
    Raises:
        RuntimeError if any file differs from the recorded input version.
    """
    manifest = json.loads((tests / "manifest_sha256.json").read_text())
    hashes = manifest["files"]
    for name, expected in hashes.items():
        actual = file_hash(tests / name)
        if actual != expected:
            raise RuntimeError(
                f"Input {name} has SHA-256 {actual}, expected {expected}. "
                "Repeat the check from a consistent frozen-input snapshot.",
            )
    return hashes


def copy_inputs(
    project,  # project path containing tests/frozen and its manifest
    destination,  # unused directory that will hold the private tests/ copy
):
    """Copy and verify the project's frozen files without following later edits.

    Arguments:
        project     = project path containing tests/frozen and its manifest.
        destination = unused directory that will hold the private tests/ copy.
    Returns:
        The verified snapshot's file hashes.
    """
    source = project / "tests"
    destination.mkdir(parents=True)
    # The manifest is copied first. A refreeze during the subsequent copy
    # causes a hash failure instead of silently mixing two input versions.
    for name in ("manifest_sha256.json", "cocoa_test_utils.py"):
        shutil.copy2(source / name, destination / name)
    shutil.copytree(
        source / "frozen",
        destination / "frozen",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    return verify_snapshot(tests=destination)
