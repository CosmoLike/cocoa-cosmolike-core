"""Compare a run's copied records with the checkout at its start and today."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


SNAPSHOT = "publication_start.json"
REFERENCE_STORE = ("tests", "data_vector", "references")


def _hash_stream(stream):
    """Read a large archive in chunks, without a second copy in memory."""
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _digest(path):
    """Hash the contents of one local file."""
    with path.open("rb") as stream:
        return _hash_stream(stream)


def _ignored(relative):
    """Skip code and the two reference-store indexes, which are merged."""
    if relative.suffix in (".py", ".pyc"):
        return True
    if relative.name == ".DS_Store" or any(
        part in ("__pycache__", ".pytest_cache") for part in relative.parts
    ):
        return True
    if relative.parts[:3] == REFERENCE_STORE:
        return relative.name in ("manifest.json", "checks.json")
    return False


def _copied_files(run):
    """Yield the two working copies under their repository-relative names."""
    folders = (
        (run / "tests", Path("tests")),
        (run / "yamls", Path("tests/baseline_yamls")),
    )
    for folder, prefix in folders:
        if not folder.is_dir():
            continue
        for source in sorted(folder.rglob("*")):
            if not source.is_file() or source.is_symlink():
                continue
            relative = prefix / source.relative_to(folder)
            if not _ignored(relative):
                yield relative, source


def snapshot_run(project, run):
    """Save starting digests once, after the run copies tests and yamls."""
    project = Path(project).resolve()
    run = Path(run).resolve()
    target = run / SNAPSHOT
    if target.exists():
        return
    if not (run / "tests").is_dir() or not (run / "yamls").is_dir():
        raise ValueError(f"{run}: snapshot needs tests/ and yamls/ copies")
    digests = {}
    for relative, source in _copied_files(run):
        digests[str(relative)] = _digest(source)

    # Pin all published targets already in the checkout. A run need not
    # copy every tests/ folder that its publisher can update.
    tests = project / "tests"
    for folder, dirs, files in os.walk(tests, followlinks=False):
        dirs[:] = sorted(
            name for name in dirs
            if not (Path(folder) / name).is_symlink()
            and not _ignored((Path(folder) / name).relative_to(project))
        )
        for name in sorted(files):
            source = Path(folder) / name
            relative = source.relative_to(project)
            key = str(relative)
            if (key not in digests and not _ignored(relative)
                    and source.is_file() and not source.is_symlink()):
                digests[key] = _digest(source)
    target.write_text(json.dumps(digests, sort_keys=True, indent=2) + "\n")


def _start_commit(run):
    """Read the original project revision of a pre-snapshot run."""
    summary = run / "summary.txt"
    if not summary.is_file():
        raise ValueError(f"{run}: no start snapshot or summary.txt")
    match = re.search(
        r"^# .* project ([0-9a-f]{40}) core ",
        summary.read_text(),
        re.M,
    )
    if match is None:
        raise ValueError(f"{run}: no start snapshot or project revision")
    return match.group(1)


def _original_digest(
    project,  # project repository
    commit,  # original Git revision, before publication snapshots
    relative,  # project-relative file name
):
    """Use an LFS pointer's data hash or hash the original Git blob."""
    if __package__:
        from .worker_process import run_worker
    else:
        from worker_process import run_worker

    with tempfile.TemporaryFile() as stream:
        result = run_worker(
            args=["git", "-C", str(project), "show", f"{commit}:{relative}"],
            stdout=stream,
            stderr=subprocess.DEVNULL,
        )
        if 0 != result.returncode:
            return None
        stream.seek(0)
        first = stream.read(1024)
        if first.startswith(b"version https://git-lfs.github.com/spec/v1\n"):
            match = re.search(rb"^oid sha256:([0-9a-f]{64})$", first, re.M)
            if match is None:
                raise ValueError(f"Invalid LFS pointer for {relative}")
            return match.group(1).decode()
        stream.seek(0)
        return _hash_stream(stream)


def changed_paths(
    project,  # owning project directory
    run,  # completed run directory
    extra_outputs=(),  # pairs of generated source and published target folders
):
    """Return changed paths or stop on a three-way publication conflict.

    B is the file at run start, R its run copy, and T the checkout today.
    Publish when R differs from B and T equals B. Skip unchanged copies.
    For pre-snapshot runs B comes from the project start commit in summary.txt.
    """
    project = Path(project).resolve()
    run = Path(run).resolve()
    if not (run / "tests").is_dir() or not (run / "yamls").is_dir():
        raise ValueError(f"{run}: missing tests/ or yamls/ working copy")
    snapshot = run / SNAPSHOT
    before = json.loads(snapshot.read_text()) if snapshot.exists() else None
    commit = None if before is not None else _start_commit(run)
    candidates = list(_copied_files(run))
    for source, target in extra_outputs:
        source = Path(source).resolve()
        target = Path(target).resolve()
        if not source.is_dir():
            continue
        for path in sorted(source.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            relative = (target / path.relative_to(source)).relative_to(project)
            if not _ignored(relative):
                candidates.append((relative, path))

    changed = set()
    conflicts = set()
    for relative, source in candidates:
        key = str(relative)
        current = project / relative
        if current.is_symlink() or not current.resolve().is_relative_to(project):
            raise ValueError(f"Refusing linked publication target {current}")
        run_digest = _digest(source)
        target_digest = _digest(current) if current.is_file() else None
        if run_digest == target_digest:
            continue
        if before is None:
            base = _original_digest(project, commit, relative)
        else:
            base = before.get(key)
        if relative.parts[:3] == REFERENCE_STORE:
            # publish_store copies entries named by the run manifest.
            # An unchanged entry with a newer checkout copy must stop too.
            if run_digest == base and target_digest != base:
                conflicts.add(key)
                continue
        if run_digest == base:
            continue
        if target_digest != base:
            conflicts.add(key)
        else:
            changed.add(key)
    if conflicts:
        names = ", ".join(sorted(conflicts))
        raise ValueError(f"Repository files changed since this run started: {names}")
    return changed


def check_replacement(
    project,  # survey repository
    source,  # E5 or FoM folder inside the run
    target,  # whole published folder replaced by this stage
    figure=None,  # optional E5 PNG published alongside the text files
):
    """Protect records that a folder replacement would overwrite or remove.

    Standalone studies have no parent run snapshot. For end-to-end runs
    check even the files absent from the new results, since the publisher
    replaces the whole directory.
    """
    project = Path(project).resolve()
    source = Path(source).resolve()
    target = Path(target)
    run = source.parent
    if not (run / "tests").is_dir() and not (run / SNAPSHOT).exists():
        return
    if target.is_symlink():
        raise ValueError(f"Cannot replace linked publication target {target}.")
    target = target.resolve()
    if not target.is_relative_to(project / "tests"):
        return
    snapshot = run / SNAPSHOT
    before = json.loads(snapshot.read_text()) if snapshot.exists() else None
    commit = None if before is not None else _start_commit(run)
    paths = [path for path in target.rglob("*") if path.is_file() or path.is_symlink()]
    image = source / "fisher" / "emulator_fisher.png"
    if figure is not None:
        figure = Path(figure)
        figure = figure.parent.resolve() / figure.name
        if not figure.parent.is_relative_to(project):
            raise ValueError(f"Figure target is outside the project: {figure}")
        if image.is_file() and (figure.is_file() or figure.is_symlink()):
            paths.append(figure)
    for path in paths:
        relative = path.relative_to(project)
        incoming = image if path == figure else source / path.relative_to(target)
        if path.is_symlink() or path.suffix in (".py", ".pyc"):
            raise ValueError(f"Cannot replace {target} containing {relative}.")
        if path.name == ".DS_Store":
            continue
        if incoming.is_file() and _digest(path) == _digest(incoming):
            continue
        if before is None:
            original = _original_digest(project, commit, relative)
        else:
            original = before.get(str(relative))
        if _digest(path) != original:
            raise ValueError(f"Repository file changed since the run started: {relative}")


def publish_yamls(project, run):
    """Copy only working yamls changed by the run after the conflict check."""
    import shutil

    project = Path(project).resolve()
    run = Path(run).resolve()
    changed = changed_paths(project=project, run=run)
    for relative, source in _copied_files(run):
        if relative.parts[:2] != ("tests", "baseline_yamls"):
            continue
        if str(relative) not in changed:
            continue
        target = project / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main():
    """Support the shell run and publication scripts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("snapshot", "check", "publish-yamls"))
    parser.add_argument("project", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    if "snapshot" == args.action:
        snapshot_run(project=args.project, run=args.run)
    elif "check" == args.action:
        changed_paths(project=args.project, run=args.run)
    else:
        publish_yamls(project=args.project, run=args.run)


if __name__ == "__main__":
    main()
