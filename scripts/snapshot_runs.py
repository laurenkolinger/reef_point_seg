#!/usr/bin/env python3
"""Module: snapshot_runs.py

Purpose
-------
Nightly point-in-time copy of reef_point_seg's live run data so annotation
and training work survives an accidental delete, a bad merge, or a crashed
process. Copies every run_* project directory plus the platform-wide
_mask_registry, _expert_id_library, _composite, _bbox and _standalone
directories out of the module's inprocess/ tree into a dated, read-only
snapshot under <run_snapshots>/daily/, where <run_snapshots> is the one
setting paths.run_snapshots_dir of config/pipeline.yaml (blank: the folder
run_snapshots in VEGA's folder of the VICARIUS data home, today
/mnt/rip/vicarius_data/reef_point_seg/run_snapshots; scripts/run_snapshots_home.py
reads it). Uses rsync --link-dest
against the newest previous finished snapshot so a file unchanged since
last night costs no extra disk space: it is hard-linked, not copied.
Keeps the newest 14 finished snapshots and prunes older ones, but only
after the new snapshot has verified clean; a failed or unverified run
leaves its partial copy in place for inspection and prunes nothing.

A verify mismatch is not necessarily corruption: reef_point_seg's own
orchestrator or an open annotator can rewrite a file (most often
_mask_registry/manifest.csv), or delete its own temp save file, while the
copy is in flight. On a mismatch the script re-runs rsync into the same
.partial (against the same --link-dest, with --delete so a file that
vanished from source since the last pass is removed from the .partial
too, not left behind as a permanent phantom mismatch) and re-verifies, up
to VERIFY_MAX_ATTEMPTS (3) times, waiting VERIFY_RETRY_WAIT_SECONDS (60)
between attempts. Each failed attempt is logged with the files that
mismatched. Only after the last attempt still mismatches does the run
give up, leave the .partial, and prune nothing. Separately, rsync exiting
with code 24 (some source files vanished mid-transfer, most often a temp
save file, before rsync could even read them) is logged as a warning, not
treated as a failure, and the run proceeds straight to verification. A
genuine disk-full failure (ENOSPC, or "No space left" in rsync's stderr)
is logged explicitly as "disk full" before the error is raised.

Without --dest, the copies made so far are found through the platform's
list of moved folders (run_snapshots_home.chain_place): copies listed as
moved are followed to the setting's place; copies not moved yet are joined
where they are, with a sentence in the log; copies in two places, or moved
somewhere the setting does not name, stop the run with exit 1. So the
retention below carries on across the move with no gap and no second chain.
A destination that should already hold copies is never made anew: a listed
move whose folder is missing, and the old place missing on a drive that is
not mounted, stop the run with exit 1. Any other missing destination folder
is made, unless the nearest existing folder is the top of a drive or above
it (the drive is not mounted, or the folder would be new at a drive's top);
that holds for --dest too. A full destination drive, or a run folder rsync
cannot read, is one sentence on stderr and exit 1.

Every --dest must end in a folder literally named "daily" unless
--allow-dest is passed; this catches a typo'd or copy-pasted --dest
before its retention logic (which deletes old finished snapshots) can run
against the wrong directory. A fixed PROTECTED_SNAPSHOT_NAMES set
(currently just the one-off snapshot 20260926-222311, made by hand before
this script existed) is never pruned even if it somehow ends up inside
dest.

Retention has two more guards against quietly losing the last good copy.
First, a shrink guard: count-based pruning is count-only, so if inprocess
is ever emptied or reset, a snapshot of the now-empty tree still verifies
cleanly against itself, and after --keep nights the last snapshot that
actually held real data would age out. Before pruning, this run's file
count and byte total are compared to the previous finished snapshot's
manifest; if either has dropped below SHRINK_GUARD_FRACTION (0.5, half)
of the previous value, the new snapshot still finishes normally, but
pruning is skipped for this run and a warning names both counts.
--allow-shrink prunes anyway. Because each shrunk run still finishes and
becomes the new comparison base for the next run, this guard catches a
single large drop but not a slow, multi-night bleed down to zero; that
tradeoff is what "finish the snapshot" requires. Second, a monthly tier:
the oldest finished snapshot in each of the most recent
MONTHLY_TIER_MAX_MONTHS (12) calendar months is kept out of count-based
pruning entirely, so long-term monthly milestones survive independently
of the --keep nightly window.

A manifest.json that exists but fails to parse (disk trouble, a hand
edit) is never allowed to fail a run outright. latest_finished_snapshot
treats it exactly like a missing manifest when choosing a --link-dest
base, logging one warning naming the file; the shrink guard's own read of
it is wrapped the same way as defense in depth. Count-based pruning never
needed a special case for this: list_finished_snapshots and
prune_old_snapshots never look inside a manifest at all, so a finished
snapshot with an unreadable one still counts as a normal, existing copy
and is never removed while it is the only one left (the existing --keep
>= 1 floor already covers it); it prunes normally once it stops being
the only copy.

_models (trained model weights) is excluded by default. Measured at
build time it was 7.5 GB, as large as every run directory combined, and
7.2 GB of that was one directory of checkpoints. A trained model can be
regenerated by retraining from the surviving dataset and labels; a human
annotation cannot be regenerated at all, so this script's default budget
protects the annotations first. Pass --include-models to back it up too.

Symlinks in the source (for example a project's all_images/*.jpeg
pointing into routed_input/raw, or step1's all_points.csv pointing
outside inprocess entirely) are copied AS SYMLINKS: rsync -a's default
link handling, never followed and never dereferenced. Every chmod in
this script skips symlinks outright, so a permission change can never
reach a file the symlink happens to point at outside the snapshot.

Inputs
------
--source PATH        Directory to copy from. Default: the module's
                      inprocess/ run directory (reef_point_seg/inprocess,
                      resolved from this file's own location).
--dest PATH           Directory dated snapshots are written under.
                      Default: <run_snapshots>/daily/ from the setting,
                      or the place the copies made so far are (see above).
--keep N              How many finished snapshots to retain. Default 14.
--include-models      Also copy inprocess/_models. Off by default (see
                      Purpose above).
--allow-dest          Allow a --dest whose final folder is not named
                      "daily". Off by default; see Purpose above.
--allow-shrink        Prune normally even if this run's shrink guard
                      fired. Off by default; see Purpose above.
--dry-run             Print what would be copied and pruned; write, move,
                      delete or chmod nothing.

Outputs
-------
<dest>/<YYYYMMDD-HHMMSS>/         A read-only (chmod a-w) copy of the
                                  included source directories, named by
                                  the Atlantic Standard Time (UTC-4)
                                  moment the snapshot started, holding its
                                  own manifest.json (written before this
                                  directory gets its final name; see
                                  <stamp>.partial/ below).
<dest>/<stamp>/manifest.json      Stamp, source, included directories,
                                  file counts, total bytes, and the list
                                  of files whose sha256 was checked
                                  against source.
<dest>/<stamp>.partial/           A snapshot in progress, or one whose
                                  last verify attempt still mismatched.
                                  Renamed to <stamp>/ only after
                                  verification passes. A failed run's
                                  .partial is left in place so it can be
                                  inspected, but only until the NEXT run:
                                  sweep_stale_partials() removes any
                                  leftover .partial, once it holds the
                                  lock, at the start of every run. Check
                                  it (and the run's log line) before the
                                  next scheduled attempt.
<dest>/.snapshot.lock             An empty lock file; holds an flock for
                                  the life of one run so two snapshot
                                  runs can never write into the same
                                  dest at once.

Two module-level seams exist only for scripts/tests/test_snapshot_runs.py
and are not part of the CLI: tests monkeypatch _now_ast to control the
stamp (so two "nights" of one fixture can run inside one process), and
they exercise a verification failure by monkeypatching _sha256_of rather
than by adding a hidden flag to production code.

Run with /usr/bin/python3 scripts/snapshot_runs.py [options] (stdlib
only, plus PyYAML from the python3-yaml package to read the setting when
--dest is not given; no virtualenv needed).
"""

import argparse
import errno
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import run_snapshots_home as home

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

_REPO = Path(__file__).resolve().parent.parent  # .../reef_point_seg/github_repo
DEFAULT_SOURCE = _REPO.parent / "inprocess"      # .../reef_point_seg/inprocess
DEFAULT_KEEP = 14

RUN_PREFIX = "run_"
FIXED_INCLUDED_SUBDIRS = (
    "_mask_registry",
    "_expert_id_library",
    "_composite",
    "_bbox",
    "_standalone",
)
MODELS_SUBDIR = "_models"

# --dest's final folder must have this name unless --allow-dest overrides
# the check: a guard against a typo'd or copy-pasted --dest quietly
# pointing this script's retention (which deletes old finished snapshots)
# at the wrong directory.
REQUIRED_DEST_BASENAME = "daily"

# Snapshot names that must never be pruned, no matter what --keep says or
# how they got inside dest. 20260926-222311 is a one-off copy made by hand
# on 2026-09-26, before this script existed; it carries no manifest.json
# of this script's own, so latest_finished_snapshot() also never chooses
# it as a --link-dest base (see that function).
PROTECTED_SNAPSHOT_NAMES = frozenset({"20260926-222311"})

# Shrink guard: a new snapshot whose file count or byte total falls below
# this fraction of the previous finished snapshot's manifest skips
# pruning for this run (see check_shrink_guard and the module docstring).
SHRINK_GUARD_FRACTION = 0.5

# Monthly tier: the oldest finished snapshot in each of this many most
# recent calendar months is kept out of count-based pruning entirely
# (see _monthly_tier_protected_names).
MONTHLY_TIER_MAX_MONTHS = 12

STAMP_FORMAT = "%Y%m%d-%H%M%S"
STAMP_RE = re.compile(r"^\d{8}-\d{6}$")
PARTIAL_SUFFIX = ".partial"
LOCK_FILENAME = ".snapshot.lock"
MANIFEST_FILENAME = "manifest.json"

# A verify mismatch right after the copy is often a live writer (the
# orchestrator on port 5050, an open annotator) rewriting a file mid-rsync,
# not real corruption: re-running rsync into the SAME .partial picks up
# only what changed, so a second (or third) look usually clears it without
# re-copying the whole tree. Only after every attempt still mismatches does
# the run give up, leave the .partial for inspection, and prune nothing.
VERIFY_MAX_ATTEMPTS = 3
VERIFY_RETRY_WAIT_SECONDS = 60

# rsync's own exit code for "some files vanished before they could be
# transferred": a source file existed when rsync built its file list but
# was gone by the time it tried to read it. On this box that is almost
# always an annotator's own temp save file, not a real problem, so it is
# logged and treated as success rather than raised as SnapshotError.
RSYNC_VANISHED_SOURCE_EXIT_CODE = 24

# Substrings (checked case-insensitively) in rsync's stderr that mean the
# destination filesystem ran out of space, so that failure can be called
# out plainly instead of reported as just another opaque nonzero exit.
_DISK_FULL_STDERR_MARKERS = ("no space left", "enospc")

# Files whose byte-for-byte content is proven equal (sha256) between
# source and the fresh copy, on top of the file-count check that covers
# everything else. These four are what a lost or truncated write would
# hurt most: the per-project label and provenance records.
VERIFY_FILENAMES = frozenset({
    "segmentations.json",
    "label_provenance.csv",
    "project.json",
    "manifest.csv",
})

AST = timezone(timedelta(hours=-4))
_WRITE_BITS = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


class SnapshotError(Exception):
    """Base class for every error this script raises on purpose."""


class SnapshotLockError(SnapshotError):
    """Another snapshot_runs.py run already holds the lock for this dest."""


class SnapshotVerificationError(SnapshotError):
    """The fresh copy did not match the source it was copied from."""


# --------------------------------------------------------------------------
# Test seams (see module docstring). Production code always reaches these
# through the module-level names below so a test can monkeypatch them
# without touching any other function.
# --------------------------------------------------------------------------

def _now_ast():
    """Return the current moment in Atlantic Standard Time (UTC-4).

    Returns:
        A timezone-aware datetime. Tests monkeypatch this name directly
        to control the snapshot stamp and to simulate two nights of the
        same fixture inside one process; production code never overrides
        it.
    """
    return datetime.now(AST)


def _sha256_of(path):
    """Compute the sha256 hex digest of a regular file.

    Parameters:
        path: Path to the file to hash. A symlink is read through (its
              target is hashed); every VERIFY_FILENAMES member has been a
              real output file, never a symlink, in every project this
              script has seen.

    Returns:
        The lowercase hex digest string.

    Raises:
        SnapshotError: if the file cannot be opened or read.
    """
    hasher = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                hasher.update(chunk)
    except OSError as exc:
        raise SnapshotError(f"could not read {path} to verify it: {exc}") from exc
    return hasher.hexdigest()


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def validate_source(source):
    """Raise a clear error if source cannot be copied from.

    Parameters:
        source: The path that should be the inprocess/ run directory.

    Raises:
        SnapshotError: if source does not exist, or exists but is not a
        directory (for example a stray file left at that path).
    """
    if not source.exists():
        raise SnapshotError(f"source does not exist: {source}")
    if not source.is_dir():
        raise SnapshotError(f"source is not a directory: {source}")


def prepare_dest(dest):
    """Make the destination folder and its missing parents.

    Parameters:
        dest: The snapshot destination directory.

    Returns:
        The folders made, outermost first (empty when dest existed).

    Raises:
        SnapshotError: when the nearest existing folder is the top of a
        drive or above it (the drive is not mounted, or the folder would be
        new at a drive's top), something on the way is not a folder, or a
        folder cannot be made; the message names it.
    """
    try:
        return home.ensure_folder(dest)
    except home.HomeError as exc:
        raise SnapshotError(f"the destination {dest} cannot be used: {exc}") from exc


def validate_dest_name(dest, allow_dest=False):
    """Refuse a --dest whose final folder is not named "daily", unless the
    caller explicitly opts out.

    Every real destination this script has ever run against is named
    .../daily. A --dest with a different final folder
    name is far more likely to be a typo or a copy-pasted path than a
    deliberate choice, and this script's retention logic deletes old
    finished snapshots inside whatever --dest it is given, so a silent
    wrong-directory run is worth refusing outright.

    Parameters:
        dest: The destination directory the CLI was given.
        allow_dest: True to skip this check because the operator has
                    confirmed the non-standard name on purpose (the CLI's
                    --allow-dest flag).

    Raises:
        SnapshotError: if dest's final folder is not named
        REQUIRED_DEST_BASENAME ("daily") and allow_dest is False.
    """
    if allow_dest:
        return
    dest = Path(dest)
    if dest.name != REQUIRED_DEST_BASENAME:
        raise SnapshotError(
            f"--dest's final folder must be named '{REQUIRED_DEST_BASENAME}', "
            f"got {dest.name!r} in {dest}; pass --allow-dest if this is deliberate"
        )


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------

def discover_source_paths(source, include_models):
    """List the top-level source directories one snapshot copies.

    Parameters:
        source: The inprocess/ root (or a fixture standing in for it).
        include_models: Also include _models (trained weights) when True.

    Returns:
        A sorted list of Path objects, each an existing, non-symlinked
        directory directly under source. Every run_* project directory is
        included; a missing optional platform directory (for example a
        fresh checkout with no _standalone yet) is silently skipped
        rather than treated as an error, since its absence is normal on a
        young checkout. A top-level entry that is itself a symlink is
        skipped: nothing in the real data is ever laid out that way, and
        following one could copy from, or chmod, somewhere unexpected.

    Raises:
        SnapshotError: if source is not a directory.
    """
    validate_source(source)
    paths = []
    for entry in sorted(source.iterdir()):
        if entry.is_symlink():
            continue
        if entry.is_dir() and entry.name.startswith(RUN_PREFIX):
            paths.append(entry)
    for name in FIXED_INCLUDED_SUBDIRS:
        candidate = source / name
        if candidate.is_dir() and not candidate.is_symlink():
            paths.append(candidate)
    if include_models:
        candidate = source / MODELS_SUBDIR
        if candidate.is_dir() and not candidate.is_symlink():
            paths.append(candidate)
    return paths


def _count_files(root):
    """Count filesystem entries that are not directories under root.

    Parameters:
        root: Directory to count. A symlinked directory encountered along
              the way is counted as one entry and never descended into,
              on both the source and the destination side alike, so the
              two counts stay comparable.

    Returns:
        The total file count, or 0 if root does not exist (a fixed
        subdirectory such as _standalone is optional).
    """
    if not root.exists():
        return 0
    total = 0
    for _current, _dirnames, filenames in os.walk(root, followlinks=False):
        total += len(filenames)
    return total


# --------------------------------------------------------------------------
# Copy
# --------------------------------------------------------------------------

def _stderr_indicates_disk_full(stderr):
    """True if rsync's stderr text looks like the destination ran out of
    space (ENOSPC), checked case-insensitively against
    _DISK_FULL_STDERR_MARKERS.

    Parameters:
        stderr: The rsync process's captured stderr text.

    Returns:
        True if a known disk-full marker appears anywhere in stderr.
    """
    lowered = stderr.lower()
    return any(marker in lowered for marker in _DISK_FULL_STDERR_MARKERS)


def run_rsync(paths, dest_partial, link_dest, log=print):
    """Copy every directory in paths into dest_partial with rsync -a.

    Parameters:
        paths: Source directories to copy; each becomes a same-named
               subdirectory of dest_partial. An empty list is valid (an
               empty source) and only creates dest_partial.
        dest_partial: The .partial destination directory. --delete keeps
                      it in sync with source on a retry: a file this
                      script already copied here that has since vanished
                      from source (most often an annotator's own temp
                      save file cleaned up between attempts) is removed
                      from dest_partial too, instead of staying behind as
                      a phantom extra file that would make the file-count
                      check mismatch on every subsequent attempt even
                      though nothing is actually wrong. --delete only
                      ever removes files inside dest_partial itself; it
                      never touches link_dest or source.
        link_dest: The previous finished snapshot to hard-link unchanged
                   files against, or None for the first-ever snapshot.
        log: A callable taking one string. Used only to warn when rsync
             reports vanished source files (exit code
             RSYNC_VANISHED_SOURCE_EXIT_CODE) instead of failing.

    Raises:
        SnapshotError: if rsync exits nonzero with any code other than
        RSYNC_VANISHED_SOURCE_EXIT_CODE. A stderr mentioning ENOSPC or
        "No space left" is called out explicitly as "disk full" in the
        log and in the raised error's message.
    """
    dest_partial.mkdir(parents=True, exist_ok=True)
    if not paths:
        return
    # -a without perms/owner/group: this script chmods every finished snapshot
    # read-only (_chmod_tree_read_only), and rsync -a's default behaviour is
    # to make each new copy's permissions match the SOURCE's. Once a snapshot
    # has been write-protected, that would make every following night's copy
    # of an unchanged file look "different" from its --link-dest candidate
    # (whose permissions are now read-only, not the source's normal mode),
    # so rsync would fall back to a fresh copy instead of a hard link, and
    # nightly retention would cost full disk space instead of nearly none.
    # Recursion, symlinks, times and device/special files are still preserved.
    # --delete: see the dest_partial parameter above.
    command = ["rsync", "-a", "--delete", "--no-perms", "--no-owner", "--no-group"]
    if link_dest is not None:
        command.append(f"--link-dest={link_dest}")
    command.extend(str(p) for p in paths)
    command.append(str(dest_partial) + os.sep)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode == RSYNC_VANISHED_SOURCE_EXIT_CODE:
        log(f"  rsync warning: exit {RSYNC_VANISHED_SOURCE_EXIT_CODE} (some source "
            "file(s) vanished mid-transfer, most likely a temp save file); "
            "continuing to verification")
        return
    if result.returncode != 0:
        if _stderr_indicates_disk_full(result.stderr):
            log(f"  rsync failed: disk full (exit {result.returncode})")
            raise SnapshotError(
                f"rsync exited {result.returncode} (disk full): {result.stderr.strip()}"
            )
        raise SnapshotError(f"rsync exited {result.returncode}: {result.stderr.strip()}")


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------

def verify_counts(paths, dest_root):
    """Confirm the destination has exactly as many files as the source,
    directory by directory.

    Parameters:
        paths: The source directories this snapshot copied (as returned
               by discover_source_paths).
        dest_root: The (still-partial) destination directory the source
                   directories were rsynced into.

    Returns:
        A dict mapping each source directory's name to
        {"source": n, "dest": n}.

    Raises:
        SnapshotVerificationError: if any pair of counts disagrees,
        naming every mismatched directory and its two counts in one
        message.
    """
    counts = {}
    mismatches = []
    for source_path in paths:
        name = source_path.name
        source_count = _count_files(source_path)
        dest_count = _count_files(dest_root / name)
        counts[name] = {"source": source_count, "dest": dest_count}
        if source_count != dest_count:
            mismatches.append(f"{name}: source has {source_count}, copy has {dest_count}")
    if mismatches:
        raise SnapshotVerificationError("file count mismatch after copy: " + "; ".join(mismatches))
    return counts


def verify_hashes(paths, dest_root):
    """Confirm every segmentations.json, label_provenance.csv,
    project.json and manifest.csv copied byte-for-byte identical to its
    source.

    Parameters:
        paths: The source directories this snapshot copied.
        dest_root: The (still-partial) destination directory to compare
                   against.

    Returns:
        A sorted list of the relative paths (as strings, relative to the
        inprocess root) that were checked, for the manifest.

    Raises:
        SnapshotVerificationError: naming every file that is missing from
        the copy or whose sha256 differs from its source.
    """
    checked = []
    mismatches = []
    for source_path in paths:
        for current_dir, _dirnames, filenames in os.walk(source_path, followlinks=False):
            for filename in filenames:
                if filename not in VERIFY_FILENAMES:
                    continue
                source_file = Path(current_dir) / filename
                if source_file.is_symlink():
                    continue  # never seen in practice; a real output file, not a link
                rel = source_file.relative_to(source_path.parent)
                dest_file = dest_root / rel
                if not dest_file.is_file():
                    mismatches.append(f"{rel}: missing from copy")
                    continue
                if _sha256_of(source_file) != _sha256_of(dest_file):
                    mismatches.append(f"{rel}: sha256 differs")
                    continue
                checked.append(str(rel))
    if mismatches:
        raise SnapshotVerificationError("content mismatch after copy: " + "; ".join(mismatches))
    return sorted(checked)


# --------------------------------------------------------------------------
# Locking
# --------------------------------------------------------------------------

class SnapshotLock:
    """Holds an exclusive, non-blocking flock on <dest>/.snapshot.lock for
    the life of one snapshot run, so a second concurrent run refuses
    cleanly instead of writing into the same .partial directory."""

    def __init__(self, dest):
        self._path = dest / LOCK_FILENAME
        self._handle = None

    def __enter__(self):
        self._handle = open(self._path, "a+")
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._handle.close()
            self._handle = None
            raise SnapshotLockError(
                f"another snapshot_runs.py run holds the lock at {self._path}"
            ) from exc
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
        return False


# --------------------------------------------------------------------------
# Retention and permissions
# --------------------------------------------------------------------------

def sweep_stale_partials(dest):
    """Remove every *.partial directory in dest whose name (minus the
    suffix) matches the snapshot stamp pattern.

    A .partial directory only survives past the end of a run when that
    run crashed, or its last verify attempt still mismatched, before it
    could be renamed; the lock this function runs under proves no other
    run is using dest right now, so any *.partial found here is
    abandoned. A name that does not match the stamp pattern is left alone
    untouched, on the chance it is something else entirely.

    Parameters:
        dest: The snapshot destination directory.

    Returns:
        A list of the removed paths (possibly empty).
    """
    removed = []
    if not dest.is_dir():
        return removed
    for entry in sorted(dest.iterdir()):
        if entry.is_symlink() or not entry.name.endswith(PARTIAL_SUFFIX):
            continue
        stem = entry.name[: -len(PARTIAL_SUFFIX)]
        if not STAMP_RE.fullmatch(stem) or not entry.is_dir():
            continue
        _restore_tree_write(entry)
        shutil.rmtree(entry)
        removed.append(entry)
    return removed


def _remove_write_bit(path):
    """Remove every write bit (owner, group, other) from one file or
    directory. A symlink is skipped outright: permission bits on the link
    itself are meaningless on Linux, and changing them would follow the
    link to whatever it points at, possibly outside the snapshot."""
    if path.is_symlink():
        return
    mode = os.stat(path, follow_symlinks=False).st_mode
    os.chmod(path, mode & ~_WRITE_BITS)


def _chmod_tree_read_only(root):
    """Remove every write bit under root, in every directory and file,
    without ever following a symlink.

    Parameters:
        root: The finished snapshot directory to write-protect.
    """
    for current_dir, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(current_dir)
        for name in filenames:
            _remove_write_bit(current / name)
        for name in dirnames:
            _remove_write_bit(current / name)
    _remove_write_bit(root)


def _restore_tree_write(root):
    """Add the owner write bit back to every directory under root so
    shutil.rmtree can delete it.

    Deleting a directory entry (file or subdirectory) needs write
    permission on its containing directory, not on the entry itself, so
    only directories are touched here; files never need their own write
    bit restored. A symlinked directory is skipped, never chmod'd and
    never descended into, so restoring permissions for a deletion can
    never reach anything outside root.

    Parameters:
        root: The directory tree that is about to be deleted.

    Raises:
        SnapshotError: if root itself is a symlink (refuses outright
        rather than risk restoring permissions through it).
    """
    if root.is_symlink():
        raise SnapshotError(f"refusing to restore permissions through a symlink: {root}")
    for current_dir, _dirnames, _filenames in os.walk(root, topdown=True, followlinks=False):
        current = Path(current_dir)
        if not current.is_symlink():
            mode = os.stat(current, follow_symlinks=False).st_mode
            os.chmod(current, mode | stat.S_IWUSR)


def list_finished_snapshots(dest):
    """List every finished snapshot directly under dest, oldest first.

    A finished snapshot is a real directory, never a symlink, whose name
    matches the stamp pattern exactly. Nothing else in dest, including a
    same-looking symlink or a *.partial directory, is ever selected as a
    rotation candidate by this or any other function in this script.

    Parameters:
        dest: The snapshot destination directory.

    Returns:
        A list of Path objects sorted oldest-to-newest by name (the fixed
        width YYYYMMDD-HHMMSS format sorts lexically in time order).
    """
    if not dest.is_dir():
        return []
    found = [
        entry for entry in dest.iterdir()
        if not entry.is_symlink() and entry.is_dir() and STAMP_RE.fullmatch(entry.name)
    ]
    return sorted(found, key=lambda p: p.name)


def latest_finished_snapshot(dest, log=lambda message: None):
    """The most recent finished snapshot in dest with a manifest.json that
    is present AND readable as valid JSON, or None if there is not one.

    A finished-looking directory without a usable manifest.json is
    skipped rather than trusted as a --link-dest base. Two cases look
    alike here but are treated differently for logging: a MISSING
    manifest.json is common and unremarkable (the one-off snapshot
    20260926-222311, made by hand before this script existed; or,
    defensively, a directory left behind by a crash between
    write_manifest and the rename in some future version of this script)
    and is skipped silently. A manifest.json that EXISTS but fails to
    parse (corrupted by disk trouble, or edited by hand) is unusual and
    worth a human's attention, so it is skipped with exactly one warning
    naming the file. Either way, rsync's --link-dest quick check trusts
    whatever files it finds in the chosen directory; one this script
    cannot even confirm it finished writing correctly should never be
    that trusted.

    Parameters:
        dest: The snapshot destination directory.
        log: A callable taking one string, for the corrupt-manifest
             warning described above. Defaults to a no-op so callers that
             do not care about logging (most tests) need not pass one.

    Returns:
        A Path, or None if dest holds no finished snapshot with a usable
        manifest yet (including the very first run, or every finished
        snapshot present having a missing or corrupt one).
    """
    for candidate in reversed(list_finished_snapshots(dest)):
        manifest_path = candidate / MANIFEST_FILENAME
        if not manifest_path.is_file():
            continue
        try:
            json.loads(manifest_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            log(f"  WARNING: skipping {candidate} as a link-dest base; its manifest.json "
                f"at {manifest_path} is unreadable or corrupt ({exc}); treating it as absent")
            continue
        return candidate
    return None


def _monthly_tier_protected_names(finished):
    """The name of the oldest finished snapshot in each of the most
    recent MONTHLY_TIER_MAX_MONTHS calendar months present in `finished`.

    A calendar month is read straight off the stamp (the first six
    characters of YYYYMMDD-HHMMSS, e.g. "202609"), so this is the
    snapshot's own Atlantic Standard Time month, not a filesystem
    timestamp. Keeping one milestone per recent month, independent of
    --keep, means a long enough gap in the nightly rolling window still
    leaves a trail of monthly copies rather than nothing older than
    --keep nights.

    Parameters:
        finished: Finished snapshots (Path objects), any order.

    Returns:
        A set of snapshot name strings (YYYYMMDD-HHMMSS stamps), one per
        month, for at most the MONTHLY_TIER_MAX_MONTHS most recent
        distinct months present. Empty if `finished` is empty.
    """
    oldest_by_month = {}
    for snapshot in finished:
        month = snapshot.name[:6]
        if month not in oldest_by_month or snapshot.name < oldest_by_month[month]:
            oldest_by_month[month] = snapshot.name
    most_recent_months = sorted(oldest_by_month, reverse=True)[:MONTHLY_TIER_MAX_MONTHS]
    return {oldest_by_month[month] for month in most_recent_months}


def prune_old_snapshots(dest, keep):
    """Delete the oldest finished snapshots beyond the newest `keep`,
    excusing two kinds of snapshot from count-based pruning entirely.

    Parameters:
        dest: The snapshot destination directory.
        keep: How many of the newest, non-excused finished snapshots to
              retain. Must be at least 1: a --keep of 0 would delete
              every snapshot on its own next run, which nightly retention
              never means.

    Returns:
        The list of removed Path objects, oldest first (possibly empty).

    Raises:
        SnapshotError: if keep is less than 1, or (defense in depth,
        should list_finished_snapshots ever be bypassed) a removal
        candidate is a symlink, sits outside dest, its name does not
        match the stamp pattern, or its name is in
        PROTECTED_SNAPSHOT_NAMES or the monthly tier (see
        _monthly_tier_protected_names).
    """
    if keep < 1:
        raise SnapshotError(f"--keep must be at least 1, got {keep}")
    all_finished = list_finished_snapshots(dest)
    # A name in PROTECTED_SNAPSHOT_NAMES or the monthly tier never counts
    # toward `keep` and is never a removal candidate: both are invisible
    # to this rotation entirely, computed from the full, unfiltered list.
    excused = PROTECTED_SNAPSHOT_NAMES | _monthly_tier_protected_names(all_finished)
    finished = [p for p in all_finished if p.name not in excused]
    if len(finished) <= keep:
        return []
    to_remove = finished[: len(finished) - keep]
    removed = []
    for candidate in to_remove:
        if candidate.name in excused:
            raise SnapshotError(f"refusing to prune a protected snapshot name: {candidate}")
        if candidate.is_symlink():
            raise SnapshotError(f"refusing to prune a symlink: {candidate}")
        if candidate.parent != dest:
            raise SnapshotError(f"refusing to prune outside dest: {candidate}")
        if not STAMP_RE.fullmatch(candidate.name):
            raise SnapshotError(f"refusing to prune a non-stamp name: {candidate}")
        _restore_tree_write(candidate)
        shutil.rmtree(candidate)
        removed.append(candidate)
    return removed


# --------------------------------------------------------------------------
# Manifest
# --------------------------------------------------------------------------

def _tree_size_bytes(root):
    """Total size in bytes of every file under root.

    Uses each symlink's own size, never its target's, so a snapshot's
    reported size can never be inflated (or a read attempted) by
    following a symlink to a file outside the snapshot.

    Parameters:
        root: The directory tree to size.

    Returns:
        The total byte count.
    """
    total = 0
    for current_dir, _dirnames, filenames in os.walk(root, followlinks=False):
        for name in filenames:
            path = Path(current_dir) / name
            try:
                total += os.stat(path, follow_symlinks=False).st_size
            except OSError:
                continue
    return total


def write_manifest(snapshot_dir, stamp, created_at, source, paths, include_models,
                    link_dest, counts, verified_files, total_bytes):
    """Write manifest.json describing one snapshot.

    Called on the .partial directory BEFORE it is renamed to its final
    name (see take_snapshot), so a crash between this write and the
    rename leaves, at worst, a .partial that already has its own
    manifest.json; sweep_stale_partials() removes the whole thing on the
    next run either way. This ordering is what makes it impossible for a
    finished (non-.partial) snapshot to exist without a manifest.json of
    its own.

    Parameters:
        snapshot_dir: The (still-partial) directory to write into.
        stamp: The snapshot's own name, YYYYMMDD-HHMMSS in AST.
        created_at: The AST datetime the run started (same moment stamp
                    was derived from).
        source: The inprocess/ root this snapshot was copied from.
        paths: The source directories that were included.
        include_models: Whether _models was part of this run.
        link_dest: The previous snapshot rsync hard-linked against, or
                   None for the first-ever snapshot.
        counts: The per-directory file-count dict from verify_counts.
        verified_files: The relative paths whose sha256 was checked.
        total_bytes: This snapshot's total size, from _tree_size_bytes.
                     Passed in (rather than computed here) so the caller
                     can reuse the same number for the shrink guard
                     without walking the whole tree twice.
    """
    manifest = {
        "stamp": stamp,
        "created_at": created_at.isoformat(),
        "source": str(source),
        "included_top_level": [p.name for p in paths],
        "include_models": include_models,
        "link_dest": link_dest.name if link_dest else None,
        "file_counts": counts,
        "total_bytes": total_bytes,
        "verified_files": verified_files,
    }
    (snapshot_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _read_manifest(snapshot_dir):
    """Read and parse a finished snapshot's manifest.json.

    Parameters:
        snapshot_dir: A finished snapshot directory. latest_finished_snapshot
                      never returns a candidate without a manifest.json, so
                      callers that got snapshot_dir from there can expect
                      this to succeed.

    Returns:
        The parsed manifest dict.

    Raises:
        SnapshotError: if manifest.json is missing, unreadable, or not
        valid JSON.
    """
    manifest_path = snapshot_dir / MANIFEST_FILENAME
    try:
        return json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SnapshotError(f"could not read manifest at {manifest_path}: {exc}") from exc


def check_shrink_guard(new_file_count, new_total_bytes, previous_manifest):
    """Compare a new snapshot's size against the previous finished
    snapshot's manifest, to catch inprocess having been emptied or reset.

    Count-based retention (prune_old_snapshots) only looks at how many
    snapshots exist, never at what is inside them, so a snapshot of an
    emptied inprocess/ verifies just as cleanly as a full one and would
    otherwise, after --keep nights, push out the last snapshot that held
    real data.

    Parameters:
        new_file_count: This run's total file count (summed across every
                        copied directory).
        new_total_bytes: This run's total size in bytes.
        previous_manifest: The previous finished snapshot's parsed
                            manifest.json (from _read_manifest), or None
                            if this is the first-ever snapshot.

    Returns:
        A (shrunk, message) tuple. shrunk is False (message None) when
        there is no previous manifest to compare against, or when neither
        the file count nor the byte total fell below SHRINK_GUARD_FRACTION
        of the previous snapshot's own count and total. Otherwise shrunk
        is True and message names all four numbers.
    """
    if previous_manifest is None:
        return False, None
    previous_file_count = sum(c["dest"] for c in previous_manifest["file_counts"].values())
    previous_total_bytes = previous_manifest.get("total_bytes", 0)
    count_shrunk = previous_file_count > 0 and new_file_count < SHRINK_GUARD_FRACTION * previous_file_count
    bytes_shrunk = previous_total_bytes > 0 and new_total_bytes < SHRINK_GUARD_FRACTION * previous_total_bytes
    if not (count_shrunk or bytes_shrunk):
        return False, None
    message = (
        f"shrink guard: new snapshot has {new_file_count} file(s) and "
        f"{new_total_bytes} byte(s); previous finished snapshot had "
        f"{previous_file_count} file(s) and {previous_total_bytes} byte(s) "
        f"(below {SHRINK_GUARD_FRACTION:.0%} of the previous)"
    )
    return True, message


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def _verify_with_retries(paths, partial, prev, log, verify_retry_wait_seconds):
    """Verify a copy, retrying the rsync into the same .partial when a
    mismatch looks transient.

    A mismatch right after the initial copy is often a live writer (the
    orchestrator on port 5050, an open annotator) rewriting a file while
    rsync was mid-copy, not real corruption. Re-running rsync into the
    same .partial, against the same --link-dest, only re-transfers what
    still differs, so a second or third look usually clears it without
    re-copying the whole tree.

    Parameters:
        paths: The source directories this snapshot copied.
        partial: The .partial destination directory to verify, and, on a
                 retry, to re-copy into.
        prev: The previous finished snapshot rsync hard-links against.
              The same value is used for every retry, per VERIFY_MAX_ATTEMPTS.
        log: The progress-logging callable from take_snapshot. Each failed
             attempt is logged with the mismatched files it found.
        verify_retry_wait_seconds: Seconds to wait before each retry copy.
                                   0 skips the wait (tests use this).

    Returns:
        A (counts, verified_files, attempts_used) tuple from whichever
        attempt finally verified clean.

    Raises:
        SnapshotVerificationError: the last attempt's mismatch, if every
        one of VERIFY_MAX_ATTEMPTS attempts still found one.
    """
    last_error = None
    for attempt in range(1, VERIFY_MAX_ATTEMPTS + 1):
        try:
            counts = verify_counts(paths, partial)
            verified_files = verify_hashes(paths, partial)
            return counts, verified_files, attempt
        except SnapshotVerificationError as exc:
            last_error = exc
            log(f"  verify attempt {attempt}/{VERIFY_MAX_ATTEMPTS} found a mismatch: {exc}")
            if attempt == VERIFY_MAX_ATTEMPTS:
                break
            log(f"  waiting {verify_retry_wait_seconds}s, then re-copying into the same "
                ".partial before verifying again")
            if verify_retry_wait_seconds > 0:
                time.sleep(verify_retry_wait_seconds)
            run_rsync(paths, partial, prev, log=log)
    raise last_error


def take_snapshot(source, dest, keep=DEFAULT_KEEP, include_models=False, dry_run=False,
                   verify_retry_wait_seconds=VERIFY_RETRY_WAIT_SECONDS, allow_shrink=False,
                   log=print):
    """Run one full snapshot cycle: discover, lock, copy, verify (with
    bounded retry), finish, prune (unless the shrink guard fires).

    Parameters:
        source: The inprocess/ root to copy from. Read-only to this
                function: nothing under it is ever written, moved,
                deleted or chmod'd.
        dest: The directory finished and in-progress snapshots live
              under.
        keep: How many finished snapshots to retain.
        include_models: Also copy _models (trained weights).
        dry_run: Print the plan and touch nothing on disk (not even the
                 lock file).
        verify_retry_wait_seconds: Seconds to wait between a failed verify
                                   and the next retry copy. Defaults to
                                   VERIFY_RETRY_WAIT_SECONDS (60); tests
                                   pass 0 so a forced mismatch does not
                                   really sleep.
        allow_shrink: Prune normally even if check_shrink_guard finds this
                      run's file count or byte total below
                      SHRINK_GUARD_FRACTION of the previous finished
                      snapshot's. Off by default: pruning is skipped for
                      this run instead, and a warning is logged.
        log: A callable taking one string, for the "Step N complete"
             progress checkpoints. Defaults to print.

    Returns:
        A dict: stamp, final_dir (None on a dry run), counts,
        verified_files, pruned (list of removed paths), dry_run.

    Raises:
        SnapshotError (or a subclass): source missing, dest's parent
        missing, the lock already held, rsync failing (other than a
        vanished-source warning or a retried mismatch), or every one of
        VERIFY_MAX_ATTEMPTS verify attempts finding a mismatch. In every
        one of the last three cases the .partial directory (if any) is
        left in place, until the next run's stale-partial sweep, and
        nothing is pruned this run.
    """
    source = Path(source)
    dest = Path(dest)

    paths = discover_source_paths(source, include_models)
    log(f"Step 1 complete: source validated, {len(paths)} top-level path(s) to copy from {source}")

    if dry_run:
        prev = latest_finished_snapshot(dest, log=log)
        finished = list_finished_snapshots(dest)
        would_prune = finished[: max(0, len(finished) - keep)]
        log("DRY RUN: nothing was copied, deleted or chmod'd.")
        log(f"  would copy: {[p.name for p in paths] or '(nothing; empty source)'}")
        log(f"  would link-dest against: {prev.name if prev else '(none; first snapshot)'}")
        log(f"  would prune: {[p.name for p in would_prune] or '(nothing)'}")
        return {"stamp": None, "final_dir": None, "counts": {}, "verified_files": [],
                "pruned": [], "dry_run": True}

    made = prepare_dest(dest)
    if made:
        log(f"  made the destination folder(s): {', '.join(str(p) for p in made)}")

    with SnapshotLock(dest):
        log("Step 2 complete: lock acquired")
        stale = sweep_stale_partials(dest)
        if stale:
            log(f"  swept {len(stale)} stale .partial dir(s) left by a crashed earlier run")

        prev = latest_finished_snapshot(dest, log=log)
        moment = _now_ast()
        stamp = moment.strftime(STAMP_FORMAT)
        partial = dest / f"{stamp}{PARTIAL_SUFFIX}"
        if partial.exists():
            raise SnapshotError(f"a .partial for this exact stamp already exists: {partial}")

        run_rsync(paths, partial, prev, log=log)
        log(f"Step 3 complete: rsync finished into {partial}")

        counts, verified_files, attempts_used = _verify_with_retries(
            paths, partial, prev, log, verify_retry_wait_seconds
        )
        total_files = sum(c["dest"] for c in counts.values())
        total_bytes = _tree_size_bytes(partial)
        log(f"Step 4 complete: verified {total_files} file(s) by count, "
            f"{len(verified_files)} by content (attempt {attempts_used}/{VERIFY_MAX_ATTEMPTS})")

        # Shrink guard, computed against the previous finished snapshot's
        # manifest BEFORE this run's own manifest overwrites nothing (each
        # snapshot has its own file): see check_shrink_guard's docstring.
        # latest_finished_snapshot already skips a prev whose manifest is
        # missing or corrupt, so this read should always succeed; the
        # try/except is defense in depth (for example a race that
        # corrupts the file between that check and this read) so a
        # metadata problem on the PREVIOUS snapshot can never fail
        # tonight's run outright.
        previous_manifest = None
        if prev is not None:
            try:
                previous_manifest = _read_manifest(prev)
            except SnapshotError as exc:
                log(f"  WARNING: could not read the previous snapshot's manifest at "
                    f"{prev / MANIFEST_FILENAME}; treating it as absent for the shrink "
                    f"guard ({exc})")
        shrunk, shrink_message = check_shrink_guard(total_files, total_bytes, previous_manifest)

        # Manifest written into the .partial BEFORE the rename: see
        # write_manifest's own docstring for why this order matters.
        write_manifest(partial, stamp, moment, source, paths, include_models, prev,
                        counts, verified_files, total_bytes)
        final_dir = dest / stamp
        partial.rename(final_dir)
        _chmod_tree_read_only(final_dir)
        log(f"Step 5 complete: {final_dir} finished, manifested and made read-only")

        if shrunk and not allow_shrink:
            log(f"  WARNING: {shrink_message}; skipping retention pruning this run "
                "(pass --allow-shrink to override)")
            pruned = []
        else:
            if shrunk:
                log(f"  WARNING: {shrink_message}; pruning anyway (--allow-shrink)")
            pruned = prune_old_snapshots(dest, keep)
        log(f"Step 6 complete: retention kept {len(list_finished_snapshots(dest))}, "
            f"pruned {len(pruned)}")

    return {"stamp": stamp, "final_dir": final_dir, "counts": counts,
            "verified_files": verified_files, "pruned": pruned, "dry_run": False}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parse_args(argv=None):
    """Parse command-line arguments.

    Parameters:
        argv: Argument list, or None to use sys.argv[1:].

    Returns:
        The parsed argparse.Namespace.
    """
    parser = argparse.ArgumentParser(
        description="Nightly point-in-time copy of reef_point_seg's inprocess/ run data."
    )
    parser.add_argument("--source", default=str(DEFAULT_SOURCE),
                         help=f"Directory to copy from. Default: {DEFAULT_SOURCE}")
    parser.add_argument("--dest", default=None,
                         help="Directory dated snapshots are written under. Default: "
                              f"<{home.SETTING_KEY}>/{home.DAILY_NAME} from config/pipeline.yaml, "
                              "or where the copies made so far are until they are moved")
    parser.add_argument("--keep", type=int, default=DEFAULT_KEEP,
                         help=f"Number of finished snapshots to retain. Default: {DEFAULT_KEEP}")
    parser.add_argument("--include-models", action="store_true",
                         help="Also copy inprocess/_models (trained weights). Off by default.")
    parser.add_argument("--allow-dest", action="store_true",
                         help=f"Allow a --dest whose final folder is not named "
                              f"'{REQUIRED_DEST_BASENAME}'. Off by default.")
    parser.add_argument("--allow-shrink", action="store_true",
                         help="Prune normally even if this run's file count or byte "
                              f"total is below {SHRINK_GUARD_FRACTION:.0%} of the "
                              "previous finished snapshot's. Off by default.")
    parser.add_argument("--dry-run", action="store_true",
                         help="Print what would be copied and pruned; write nothing.")
    return parser.parse_args(argv)


def resolve_dest(given, log=print):
    """Return the destination: --dest when given, else the chain's place from the setting.

    Parameters:
        given: the --dest value, or None.
        log: a callable taking one string, for the sentence about copies
             that have not moved yet.

    Raises:
        SnapshotError: the setting cannot be read, the copies made so far
        are in two places or moved somewhere the setting does not name, a
        listed move's folder is missing, or the old place is missing on a
        drive that is not mounted.
    """
    if given is not None:
        return Path(given)
    try:
        place, note = home.chain_place(home.daily_dir(), home.FORMER_ROOT / home.DAILY_NAME)
    except home.HomeError as exc:
        raise SnapshotError(f"the destination cannot be decided: {exc}") from exc
    if note:
        log(f"  NOTE: {note}")
    return place


def _os_error_sentence(exc):
    """One sentence for an OSError a run hit; a full drive says "disk full"."""
    where = f" at {exc.filename}" if getattr(exc, "filename", None) else ""
    if exc.errno == errno.ENOSPC:
        return f"disk full{where}: {exc.strerror}; nothing was pruned, free space and run again"
    return f"a file operation failed{where}: {exc.strerror or exc}"


def main(argv=None):
    """Parse arguments, validate them, run one snapshot cycle, and report
    the result. Entry point for the cron job and for manual runs.

    Returns:
        0 on success (including a clean dry run); 1 if a SnapshotError
        (or subclass) was raised, or a file operation failed (a full drive
        among them), each as one sentence on stderr.
    """
    args = parse_args(argv)
    try:
        dest = resolve_dest(args.dest)
        validate_dest_name(dest, args.allow_dest)
        validate_source(Path(args.source))
        result = take_snapshot(
            source=args.source,
            dest=dest,
            keep=args.keep,
            include_models=args.include_models,
            dry_run=args.dry_run,
            allow_shrink=args.allow_shrink,
        )
    except SnapshotError as exc:
        print(f"snapshot_runs.py: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"snapshot_runs.py: {_os_error_sentence(exc)}", file=sys.stderr)
        return 1

    if not result["dry_run"]:
        print(f"snapshot_runs.py: done. {result['final_dir']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
