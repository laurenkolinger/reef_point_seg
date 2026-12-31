#!/usr/bin/env python3
"""Module: independent_backup.py

Purpose
-------
Copy VEGA's annotation projects to a device other than the one they live on,
so that one failed disk, one bad removal or one full disk cannot take the
annotations and every copy of them at once. The nightly copy
(scripts/snapshot_runs.py) sits on the live disk; this tool is the copy that
does not.

What is copied. Projects are found in the places the code writes them, never
from a fixed list: the projects folder (paths.projects_dir of
config/pipeline.yaml; init_run.py makes run_<id> there), the archive beside it
(<projects folder>/../archive, where shelve_run.py puts a shelved run and the
integrity check looks), the Annotate Images sessions folder
(TCRMP_STANDALONE_ROOT, else inprocess/_standalone, as the annotator's
config.py says) and the former projects folder of April 2026
(FORMER_PROJECTS_DIRS). A run folder is a project to back up when it holds an
annotation record (ANNOTATION_MARKERS); a training project with no annotation
record is left out, as are the trained weights in _models. From each project
the record tier is copied: the folder without previews, reviewed overlays and
_superseded set-aside copies. The image copies (every folder named raw, for
example routed_input/raw) come from every project by default (--images all),
from live projects and sessions only with --images live, and from none with
--images none. The shared stores
_mask_registry, _composite, _expert_id_library and _bbox are copied whole. The
nightly copy chain is never read or copied.

Read only. Live files are opened O_RDONLY|O_NOFOLLOW and never written, locked
or rewritten, and nothing is made beside them. A SQLite database is never
opened by SQLite where it lives: its file and its -wal or -journal file are
copied byte for byte into a staging folder inside the backup, SQLite opens
that staged copy (replaying the WAL or rolling back an unfinished
transaction), and its backup API writes the last committed state. Because a person may be saving in an annotator while the
copy runs, every file is hashed again on both sides after the copy, and a file
whose source or copy differs is copied again, up to --max-rounds rounds; a
file that is still changing after that stops the run with a sentence that
names it.

Links. A link whose target is inside the copied set becomes a relative link
inside the backup. A link to a file elsewhere on the VICARIUS drive
(--external-root) is copied once under _external/<its absolute path> and
linked relatively. A link to a folder outside the set, a link that leaves the
drive, a broken link and a link loop are not copied; each is a row of
LINKS.tsv and the run finishes with findings. One repair is made: a broken
link whose name is an image copied in the backup (an archived project's
all_images link still names the folder it was shelved from, or a frame whose
image another project holds) becomes a relative link to that copy, the
project's own copy first (by name; the content is not compared); LINKS.tsv
keeps the old link text and the choice. So no link in a backup leads to a live
file. Text inside record files (for example image_path_abs in
segmentations.json) keeps its bytes in the backup; restore rewrites it in the
restored copy (see Commands).

Project folders that are links. A run folder in a project place that is a
link is never followed or copied; it is a finding, so it is never left out
without a word. An unreadable or non-object segmentations.json or class map is
a finding too.

Unfinished copies. A backup is built as <stamp>.partial with the marker file
.independent_backup_partial in it; the marker is removed just before the
folder is sealed and renamed. A run that is refused or stopped leaves its
.partial behind; every later run names it as a finding, and clean-partial
removes it (only a .partial holding this tool's marker, never while a run
holds the lock).

Repeat runs. A file whose source path, size, modification time and SHA-256
equal the newest finished backup in the same target is a hard link to it, so
a second backup costs only what changed. Backups that share a hard link hold
one physical copy of that file: its mode and bytes belong to every name it
has. Never chmod -R or edit a backup; remove and clean-partial remove one by
unlinking names only, so the others keep every file as it was.

Order. The clock never decides order. Each backup records in BACKUP.json a
sequence number one above the highest already recorded in the target, and
every decision orders backups by it; backups made before tool version 1.2.0
carry none and count, by name, as older than every backup that has one. A run
whose clock gives a stamp not after the previous backup's is still written;
the fault is a sentence in BACKUP.json (clock_fault), in the log and in the
status file. prune shows a folder stamped more than CLOCK_TOLERANCE (1 day)
ahead of the clock as a clock fault; it blocks no later night.

Removal. Nothing removes a backup unattended. prune only lists the backups
that may go, with paths and sizes, and saves that list in the status folder;
remove takes exact paths from one saved list, once, and refuses any other.
Coverage is read from the files, never from BACKUP.json's claims: a backup's
content is its own verified SHA256SUMS, agreeing with its SOURCES.tsv. A
backup may go only when a newer kept backup that verifies holds every one of
its files: an image copy (under raw/) or an _external file with the same
SHA-256 (at any path), any other file (a record people edit) at the same
path. So a removal can lose older versions of record files: the listing
names, under each backup, every record whose version no kept backup holds,
with its size, and warns when the newest copy is smaller or empty. A folder
whose manifest is not the tool's own verified output covers nothing, and a
malformed BACKUP.json is a finding in words. Each list has its SHA-256 beside
it; an edited list, or a copy under another name, is refused.

Lock. Every run that writes (backup, remove, clean-partial --run) records its
command, process and start in the lock file while it holds it; a refused run
names that holder.

Room. The free space on the target disk must cover the bytes to write (the
files that are not hard links, plus their manifest rows and folders) and
--margin-gib, which may not be under MIN_MARGIN_GIB (10 GiB). It is read
before the copy and again before every file; a disk that falls under the
margin stops the run, which leaves its marked .partial for clean-partial.

Status. Every real backup run writes independent_backup_status.json (and every
remove run independent_backup_removal_status.json) in the
location reef_point_seg/independent_backup_status (kind state, declared in
module.yaml: /home/bizon/.local/state/vicarius/reef_point_seg by default,
VEGA_INDEPENDENT_BACKUP_STATE_DIR moves it): running when it starts, with a
stale_after time RUNNING_STALE_AFTER_HOURS (6) later, then done, findings,
refused or failed, with the message, the exit code and last_good_backup, the
newest backup on that run's target that verifies. A rejected command line of
a real run is refused. A live run's running status is never replaced by
another run. The status command, and the next run, mark a running status
stale when its process is gone or its stale_after time has passed, naming any
unfinished folder. A run the margin refuses because the disk is full is
refused there, with the free space in its message. Nothing reads the files
yet.

The target. Without --target, the location reef_point_seg/independent_backup
declared in module.yaml, read through the platform locations library: the
variable VEGA_INDEPENDENT_BACKUP_DIR, else the machine file's entry, else the
default /home/bizon/vicarius_backups/vega. This copy is the only one on a
device other than the live disk: the weekly home mirror
(tools/maintenance/machine_backup.py) does not carry it further while its
destination disk is below that tool's free-space floor. Refused, before
anything is written: a target on the same device as any project (device ids
read at run time), a target inside a project place, inside the machine backup
folder (machine_backup.py owns it) or whose new folders would sit in a drive
top, the root, /home or a home folder itself ($HOME or the account's home in
the user database), and a target without room for the
copy plus --margin-gib (default 10 GiB). One run at a time per target (a lock
file .independent_backup.lock in the target).

Commands
--------
backup         [--run] [--target DIR] [--images live|all|none] [--project NAME ...]
               [--projects-dir DIR] [--archive-dir DIR] [--standalone-dir DIR]
               [--former-dir DIR ...] [--external-root DIR ...]
               [--margin-gib N] [--max-rounds N]
               Dry run by default: prints what would be copied and the checks.
               With --run writes <target>/<YYYYMMDD-HHMMSS>/ (built as
               <stamp>.partial and renamed when complete).
verify BACKUP  Rehashes every file against SHA256SUMS, finds files it does not
               list, and checks that every link is relative, resolves and stays
               inside the backup. Writes nothing.
restore BACKUP --into DIR
               Verifies the backup and restores it into DIR (absolute, new or
               empty, never inside the backup or over a live place, no quote,
               comma or other character that cannot sit in a record). Every
               JSON, JSONL, YAML and CSV file of the restored copy that names
               an original folder (each project's path, an archived project's
               former path in the projects folder, a file copied under
               _external) is rewritten to name the restored folder, so the
               annotator finds every frame image (image_path_abs) there. The
               backup itself is never changed.
restore-check BACKUP --into DIR [--expect JSON]
               Restores as restore does, then reads the counts of every
               project back with the module's own readers
               (check_project_integrity.py), compares them with the counts
               recorded at backup time and, when given, an expected-counts file
               ({"<project or backup prefix>": {"<count>": n}}), counts the
               frames whose image the annotator finds, opens every restored
               project with VEGA's project reader
               (pipeline_orchestrator/project_manager.py load_project), and
               counts the record files still naming an original folder (must
               be none) or anything else under the VICARIUS drive. Writes
               DIR/RESTORE_CHECK.json.
clean-partial  [--target DIR] [--run]
               Lists the unfinished copies in the target with their sizes;
               with --run removes those that hold this tool's marker.
status         Prints the status file, marking a running status stale first
               when it is; exit 1 when the last run did not finish cleanly.
prune          [--target DIR] [--keep-newest N] [--keep-months M]
               Lists, with exact paths, sizes and the bytes removal would
               free, the backups decide_prune lets go, and saves that list as
               removal_lists/<stamp>-<pid>.tsv in the status folder. Removes
               nothing. Never listed: the newest N (default KEEP_NEWEST 14, or
               VEGA_INDEPENDENT_BACKUP_KEEP_NEWEST); the oldest full-scope
               backup of each of the M most recent months (default KEEP_MONTHS
               12, or VEGA_INDEPENDENT_BACKUP_KEEP_MONTHS); the newest backup
               that verifies and anything newer; a backup that does not verify
               or whose manifest is not the tool's own (a finding); a backup
               holding a file no newer kept verified backup holds (see
               Removal); a folder whose BACKUP.json does not name this tool.
               Under each listed backup, every record file whose version would
               be lost, with its size, and a warning when the newest copy is
               smaller or empty. A folder stamped ahead of the clock is a
               clock-fault finding. When two backups share a sequence number,
               nothing is listed. A run holding the lock refuses it.
remove --list LIST BACKUP [BACKUP ...]
               Removes exactly the named backups, each of which must be on
               LIST, a list prune saved; a list serves one run
               (removal_lists/used-<its SHA-256> records it). Refused before
               anything is removed: a list whose SHA-256 does not match the one
               saved beside it, a path not on the list, a backup whose
               SHA256SUMS changed since the listing,
               and a backup the decision made now, under the keep rule the list
               records, would keep. Writes independent_backup_removal_status.json.

Outputs of a backup
-------------------
inprocess/, archive/, former/<folder>/, standalone/ (the copied projects and
stores, by where they came from), _external/ (link targets outside the set),
SHA256SUMS (GNU sha256sum format, every file but itself and backup.log),
SOURCES.tsv (backup path, source path, kind, size, mtime, hash, how copied),
LINKS.tsv (every link and what became of it), BACKUP.json (places, roots,
counts per project, devices, totals, findings), backup.log (the run log).
Files and folders are made read-only when the backup is complete.
Paths in the TSV files are escaped: backslash, tab, newline and carriage return
as \\\\, \\t, \\n, \\r, and a byte that is not UTF-8 as \\xNN.

Exit codes: 0 done, 1 finished with findings, 2 refused or failed.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import json
import os
import pwd
import re
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Optional

sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPTS_DIR.parent
MODULE_ROOT = REPO_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

TOOL_VERSION = '1.3.0'
TOOL_PATH = 'scripts/independent_backup.py'  # written in BACKUP.json; prune removes only backups naming it
AST = timezone(timedelta(hours=-4))  # Atlantic Standard Time, no daylight saving
STAMP_FORMAT = '%Y%m%d-%H%M%S'
STAMP_PATTERN = re.compile(r'\d{8}-\d{6}')
PARTIAL_SUFFIX = '.partial'
TEXT_TIME = '%Y-%m-%d %H:%M:%S AST'

EXIT_OK, EXIT_FINDINGS, EXIT_REFUSED = 0, 1, 2

TARGET_ENV = 'VEGA_INDEPENDENT_BACKUP_DIR'
DEFAULT_TARGET = Path('/home/bizon/vicarius_backups/vega')
STANDALONE_ENV = 'TCRMP_STANDALONE_ROOT'
VICARIUS_DRIVE = Path('/mnt/rip/vicarius_drive')
#: The April 2026 projects folder, the projects place before inprocess/ (its projects are in the composites).
FORMER_PROJECTS_DIRS = (VICARIUS_DRIVE / 'hopper' / 'CVR_CLIP_forAI' / 'projects',)
#: Owned by tools/maintenance/machine_backup.py (the location platform/backup); never a target.
MACHINE_BACKUP_ROOT = Path('/mnt/tear/vicar-mainframe_backup')
DRIVE_PARENTS = (Path('/mnt'), Path('/media'))

ARCHIVE_NAME = 'archive'
RUN_PREFIX = 'run_'
SHARED_STORES = ('_mask_registry', '_composite', '_expert_id_library', '_bbox')
EXCLUDED_DIRS = frozenset({'previews', 'overlays_reviewed', '_superseded'})
IMAGE_DIR_NAME = 'raw'
ANNOTATION_MARKERS = frozenset({'segmentations.json', 'label_provenance.csv', 'mask_status_log.jsonl'})
MARKER_SEARCH_DEPTH = 5
EXPORT_DIR = 'step4test_combinedAnnotate'
SEGMENTATIONS_NAME = 'segmentations.json'

KIND_LIVE, KIND_ARCHIVE, KIND_STANDALONE, KIND_FORMER, KIND_SHARED = 'live', 'archive', 'standalone', 'former', 'shared'
IMAGES_LIVE, IMAGES_ALL, IMAGES_NONE = 'live', 'all', 'none'

LINK_INSIDE = 'inside'                # rewritten as a relative link inside the backup
LINK_EXTERNAL = 'external_copy'       # target copied under _external, linked relatively
LINK_IMAGES_LEFT_OUT = 'images_left_out'  # points at an image copy this run leaves out; not a finding
LINK_FOLDER = 'folder_outside'        # a folder outside the copied set: not copied
LINK_OUTSIDE = 'outside_drive'        # leaves the VICARIUS drive, or is not a regular file: not copied
LINK_BROKEN = 'broken'                # missing target or a loop: not copied
LINK_RELINKED = 'relinked_by_name'    # target missing; linked to the backup's copy of an image of the same name
LINK_FINDINGS = (LINK_FOLDER, LINK_OUTSIDE, LINK_BROKEN)
EXTERNAL_DIR = '_external'

SQLITE_SUFFIXES = ('.db', '.sqlite', '.sqlite3', '.db3')
SQLITE_MAGIC = b'SQLite format 3\x00'
SQLITE_SIDECARS = ('-wal', '-shm', '-journal')
SQLITE_STAGE = '.sqlite_stage'  # staging folders beside a database's copy, removed after use

GIB = 1 << 30
DEFAULT_MARGIN_GIB = 10
MIN_MARGIN_GIB = 10  # the floor: a smaller --margin-gib is refused, so the home disk never fills
MANIFEST_BYTES_PER_FILE = 1024  # SHA256SUMS, SOURCES.tsv and LINKS.tsv rows per file, rounded up
FOLDER_BYTES = 4096  # one directory entry block per folder

# The keep rule of prune, the same shape as the nightly copy's: the newest KEEP_NEWEST
# backups and the oldest backup of each of the KEEP_MONTHS most recent calendar months.
KEEP_NEWEST, KEEP_MONTHS = 14, 12
KEEP_NEWEST_ENV, KEEP_MONTHS_ENV = 'VEGA_INDEPENDENT_BACKUP_KEEP_NEWEST', 'VEGA_INDEPENDENT_BACKUP_KEEP_MONTHS'

# The status file: the outcome of the last real run, in the module's state folder, the declared
# location reef_point_seg/independent_backup_status (kind state) of module.yaml.
STATE_LOCATION_KEY = 'independent_backup_status'
STATE_ENV = 'VEGA_INDEPENDENT_BACKUP_STATE_DIR'
DEFAULT_STATE_DIR = Path('/home/bizon/.local/state/vicarius/reef_point_seg')
STATUS_NAME = 'independent_backup_status.json'
REMOVAL_STATUS_NAME = 'independent_backup_removal_status.json'
REMOVAL_LISTS_DIR = 'removal_lists'  # inside the status folder: one file per prune listing, used by one remove run
REMOVAL_LIST_MARKER = '# scripts/independent_backup.py removal list'
REMOVAL_HEADER = ('path', 'bytes_in_files', 'bytes_freed', 'sums_sha256')
REMOVAL_HASH_SUFFIX = '.sha256'  # beside each list: the list's own SHA-256, so an edited list is refused
REMOVAL_USED_PREFIX = 'used-'  # removal_lists/used-<list sha256>: that list served its run
CLOCK_TOLERANCE = timedelta(days=1)  # prune shows a folder stamped further ahead than this as a clock fault
EMPTY_RECORD_MAX_BYTES = 4  # a record of this size or less ({}, [], {}\n) holds no annotations
MANIFEST_NAMES = frozenset({'SOURCES.tsv', 'LINKS.tsv', 'BACKUP.json'})  # listed in SHA256SUMS, not data
RUNNING_STALE_AFTER_HOURS = 6  # a whole run takes minutes; a running status older than this is stale
MARGIN_BYTES = DEFAULT_MARGIN_GIB * GIB
DEFAULT_MAX_ROUNDS = 3
MAX_ROUNDS_LIMIT = 10
CHUNK = 1 << 20
LOCK_NAME = '.independent_backup.lock'
STAMP_TRIES = 3

SUMS_NAME, SOURCES_NAME, LINKS_NAME, META_NAME, LOG_NAME = (
    'SHA256SUMS', 'SOURCES.tsv', 'LINKS.tsv', 'BACKUP.json', 'backup.log')
RESTORE_RESULT_NAME = 'RESTORE_CHECK.json'
PARTIAL_MARKER = '.independent_backup_partial'  # written in every unfinished copy; clean-partial removes only these
PARTIAL_MARKER_TEXT = 'scripts/independent_backup.py unfinished copy\n'
MODULE_ID = 'reef_point_seg'
LOCATION_KEY = 'independent_backup'
REWRITE_SUFFIXES = ('.json', '.jsonl', '.yaml', '.yml', '.csv')
REWRITE_MAX_BYTES = 1 << 30
UNSAFE_RESTORE_CHARS = set('"\\\'`,;$\n\r\t')
UNLISTED_NAMES = frozenset({SUMS_NAME, LOG_NAME})
SOURCES_HEADER = ('backup_path', 'source_path', 'kind', 'size', 'mtime_ns', 'mtime_ast', 'sha256', 'how')
LINKS_HEADER = ('backup_path', 'source_path', 'link_text', 'resolved_target', 'status', 'written_as', 'reason')
COUNT_KEYS = ('segmentation_files', 'frame_records', 'exported', 'reviewed', 'accepted_outlines',
              'accepted_outlines_on_exported', 'accepted_frames', 'accepted_frames_with_image', 'label_files',
              'label_lines', 'image_links', 'image_links_resolving_inside', 'raw_images', 'class_map_sha256')
KIND_ORDER = (KIND_LIVE, KIND_STANDALONE, KIND_ARCHIVE, KIND_FORMER, KIND_SHARED)
TEXT_SCAN_SUFFIXES = REWRITE_SUFFIXES
TEXT_SCAN_MAX_BYTES = 64 << 20


class BackupError(Exception):
    """A file or a record that cannot be read or written; the message says which and why."""


class Refused(BackupError):
    """A check that stops the run before or during the copy; the message is one plain sentence."""


# ---------------------------------------------------------------- small helpers
def now_ast() -> datetime:
    """Return the current time in Atlantic Standard Time."""
    return datetime.now(AST)


def ast_text(ns: int) -> str:
    """Return a modification time in nanoseconds as YYYY-MM-DD HH:MM:SS AST."""
    return datetime.fromtimestamp(ns / 1e9, AST).strftime(TEXT_TIME)


def escape_text(name: str) -> str:
    """Escape a path for one TSV cell: backslash, tab, newline, CR, and undecodable bytes as \\xNN.

    Parameters: name, a str (undecodable bytes appear as surrogate escapes).
    Returns text with no tab or newline. unescape_text reverses it.
    """
    out = []
    for ch in name:
        code = ord(ch)
        if ch == '\\':
            out.append('\\\\')
        elif ch == '\t':
            out.append('\\t')
        elif ch == '\n':
            out.append('\\n')
        elif ch == '\r':
            out.append('\\r')
        elif 0xDC80 <= code <= 0xDCFF:
            out.append(f'\\x{code - 0xDC00:02x}')
        else:
            out.append(ch)
    return ''.join(out)


def unescape_text(text: str) -> str:
    """Reverse escape_text. Raises BackupError on a malformed escape."""
    out, i = [], 0
    simple = {'\\': '\\', 't': '\t', 'n': '\n', 'r': '\r'}
    while i < len(text):
        ch = text[i]
        if ch != '\\':
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1:i + 2]
        if nxt in simple:
            out.append(simple[nxt])
            i += 2
        elif nxt == 'x' and re.fullmatch(r'[0-9a-f]{2}', text[i + 2:i + 4]):
            out.append(chr(0xDC00 + int(text[i + 2:i + 4], 16)))
            i += 4
        else:
            raise BackupError(f'malformed escape at character {i} of {text[:80]!r}')
    return ''.join(out)


def sums_line(rel: bytes, digest: str) -> bytes:
    """Return one SHA256SUMS line in GNU sha256sum format for the relative path rel (bytes)."""
    if not re.fullmatch(r'[0-9a-f]{64}', digest):
        raise BackupError(f'not a SHA-256 hex digest: {digest!r}')
    if b'\\' in rel or b'\n' in rel or b'\r' in rel:
        name = rel.replace(b'\\', b'\\\\').replace(b'\n', b'\\n').replace(b'\r', b'\\r')
        return b'\\' + digest.encode() + b'  ' + name + b'\n'
    return digest.encode() + b'  ' + rel + b'\n'


def parse_sums(data: bytes) -> list[tuple[bytes, str]]:
    """Parse SHA256SUMS bytes into (relative path bytes, digest) pairs. Raises BackupError on a bad line."""
    pairs = []
    for number, line in enumerate(data.split(b'\n'), 1):
        if not line:
            continue
        escaped = line.startswith(b'\\')
        body = line[1:] if escaped else line
        match = re.fullmatch(rb'([0-9a-f]{64}) [ *](.+)', body, re.DOTALL)
        if not match:
            raise BackupError(f'SHA256SUMS line {number} is not "<sha256>  <path>": {line[:80]!r}')
        name = match.group(2)
        if escaped:
            name = re.sub(rb'\\(\\|n|r)', lambda m: {b'\\': b'\\', b'n': b'\n', b'r': b'\r'}[m.group(1)], name)
        pairs.append((name, match.group(1).decode()))
    return pairs


def hash_file(path) -> str:
    """Return the SHA-256 of a regular file, opened read-only without following a link."""
    digest = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise BackupError(f'{path} is not a regular file')
        while True:
            block = os.read(fd, CHUNK)
            if not block:
                break
            digest.update(block)
    finally:
        os.close(fd)
    return digest.hexdigest()


def device_of(path) -> int:
    """Return the device id of path (a seam the tests stand in for)."""
    return os.stat(path).st_dev


def free_bytes(path) -> int:
    """Return the bytes free to this account on the file system holding path (a test seam)."""
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize


def nearest_existing(path: Path) -> Path:
    """Return path or its nearest existing ancestor."""
    probe = path
    while not os.path.lexists(probe) and probe != probe.parent:
        probe = probe.parent
    return probe


def real_of(path: Path) -> Path:
    """Return path with every link resolved in its existing part, the missing rest appended."""
    existing = nearest_existing(path)
    rest = path.relative_to(existing) if existing != path else Path()
    return Path(os.path.realpath(existing)) / rest


def is_inside(path: Path, parent: Path) -> bool:
    """True when path equals parent or lies below it (lexical)."""
    return path == parent or parent in path.parents


# ---------------------------------------------------------------- places and discovery
@dataclass(frozen=True)
class CopyRoot:
    """One folder to copy: where it goes in the backup, where it is, what it is, and whether its images come."""
    backup_prefix: str
    path: Path
    kind: str
    images: bool


@dataclass
class Places:
    """The places the code writes projects: the projects folder, the archive, the sessions folder, former folders."""
    projects_dir: Path
    archive_dir: Optional[Path]
    standalone_dir: Optional[Path]
    former_dirs: list


def has_annotation_records(folder: Path) -> bool:
    """True when folder holds an annotation record (ANNOTATION_MARKERS) within MARKER_SEARCH_DEPTH folders."""
    base = len(folder.parts)
    for root, dirs, files in os.walk(folder, followlinks=False):
        if ANNOTATION_MARKERS.intersection(files):
            return True
        depth = len(Path(root).parts) - base
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS and d != IMAGE_DIR_NAME
                   and depth + 1 < MARKER_SEARCH_DEPTH]
    return False


def _real_dirs(folder: Path, findings: list, wanted=lambda p: True) -> list:
    """The real (not linked) subfolders of folder, sorted by name.

    A subfolder that is a link and that wanted() accepts by name is never
    followed; a sentence naming it and its target goes into findings.
    """
    out = []
    for p in sorted(folder.iterdir(), key=lambda p: p.name):
        if p.is_symlink():
            if wanted(p):
                findings.append(f'the project folder {p} is a link to {os.readlink(p)} and is not copied; '
                                'copy or move the real folder into the place instead')
        elif p.is_dir():
            out.append(p)
    return out


def discover(places: Places, images: str) -> tuple[list, list, list]:
    """Find every project and shared store to copy in the code's places.

    Parameters: places, the folders; images, IMAGES_LIVE, IMAGES_ALL or IMAGES_NONE.
    Returns (roots, notes, findings): CopyRoot list; one sentence per place that
    does not exist; one sentence per project folder that is a link.
    Raises Refused when the projects folder is missing.
    """
    if images not in (IMAGES_LIVE, IMAGES_ALL, IMAGES_NONE):
        raise Refused(f'--images must be live, all or none, got {images!r}.')
    if not places.projects_dir.is_dir():
        raise Refused(f'The projects folder {places.projects_dir} does not exist, so there is nothing to back up.')
    live_images = images in (IMAGES_LIVE, IMAGES_ALL)
    old_images = images == IMAGES_ALL
    roots, notes, findings = [], [], []
    is_run = lambda p: p.name.startswith(RUN_PREFIX)  # noqa: E731 - the run folder rule of init_run.py
    for child in _real_dirs(places.projects_dir, findings, is_run):
        if child.name.startswith(RUN_PREFIX) and has_annotation_records(child):
            roots.append(CopyRoot(f'inprocess/{child.name}', child, KIND_LIVE, live_images))
    for name in SHARED_STORES:
        store = places.projects_dir / name
        if store.is_dir() and not store.is_symlink():
            roots.append(CopyRoot(f'inprocess/{name}', store, KIND_SHARED, True))
    if places.standalone_dir is not None:
        sdir = places.standalone_dir
        if sdir.is_dir():
            inside = is_inside(real_of(sdir), real_of(places.projects_dir))
            prefix = 'inprocess/' + str(real_of(sdir).relative_to(real_of(places.projects_dir))) if inside else 'standalone'
            for child in _real_dirs(sdir, findings):
                roots.append(CopyRoot(f'{prefix}/{child.name}', child, KIND_STANDALONE, live_images))
        else:
            notes.append(f'The Annotate Images sessions folder {sdir} does not exist; no sessions to copy.')
    if places.archive_dir is not None:
        if places.archive_dir.is_dir():
            for child in _real_dirs(places.archive_dir, findings, is_run):
                if child.name.startswith(RUN_PREFIX) and has_annotation_records(child):
                    roots.append(CopyRoot(f'{ARCHIVE_NAME}/{child.name}', child, KIND_ARCHIVE, old_images))
        else:
            notes.append(f'The archive folder {places.archive_dir} does not exist; no archived projects to copy.')
    seen_former = set()
    for fdir in places.former_dirs:
        if not fdir.is_dir():
            notes.append(f'The former projects folder {fdir} does not exist; nothing to copy from it.')
            continue
        if fdir.name in seen_former:
            raise Refused(f'Two former projects folders are both named {fdir.name}; give folders with distinct names.')
        seen_former.add(fdir.name)
        for child in _real_dirs(fdir, findings):
            if has_annotation_records(child):
                roots.append(CopyRoot(f'former/{fdir.name}/{child.name}', child, KIND_FORMER, old_images))
    return roots, notes, findings


def select_projects(roots: list, names: list) -> list:
    """Keep the shared stores and the projects named in names. Raises Refused for a bad or missing name."""
    for name in names:
        if not name or name in ('.', '..') or '/' in name or '\x00' in name:
            raise Refused(f'The project name {name!r} is not one folder name.')
    found = {r.path.name for r in roots if r.kind != KIND_SHARED}
    missing = [n for n in names if n not in found]
    if missing:
        raise Refused(f'No project folder named {", ".join(missing)} was found in the project places.')
    return [r for r in roots if r.kind == KIND_SHARED or r.path.name in names]


# ---------------------------------------------------------------- walking and links
def walk_tree(folder: Path, prefix: str, images: bool) -> Iterator[tuple]:
    """Yield (backup relative path, source path, 'dir'|'file'|'link'|'other'|'unreadable') under folder.

    Left out: folders named in EXCLUDED_DIRS, and folders named raw when images is False.
    A linked folder is yielded as a link and never entered.
    """
    errors = []
    for root, dirs, files in os.walk(folder, followlinks=False, onerror=errors.append):
        rel_root = os.path.relpath(root, folder)
        base = prefix if rel_root == '.' else f'{prefix}/{rel_root}'
        yield base, Path(root), 'dir'
        keep = []
        for d in dirs:
            full = os.path.join(root, d)
            if os.path.islink(full):
                yield f'{base}/{d}', Path(full), 'link'
            elif d in EXCLUDED_DIRS or (not images and d == IMAGE_DIR_NAME):
                continue
            else:
                keep.append(d)
        dirs[:] = sorted(keep)
        for name in sorted(files):
            full = os.path.join(root, name)
            mode = os.lstat(full).st_mode
            if stat.S_ISLNK(mode):
                kind = 'link'
            elif stat.S_ISREG(mode):
                kind = 'file'
            else:
                kind = 'other'
            yield f'{base}/{name}', Path(full), kind
    for err in errors:
        yield f'{prefix}/?', Path(getattr(err, 'filename', '') or folder), 'unreadable'


@dataclass
class LinkDecision:
    """What becomes of one link: status, reason, its resolved target, and its place in the backup."""
    status: str
    reason: str
    resolved: str
    backup_target: str


def decide_link(link: Path, roots: list, external_roots: list) -> LinkDecision:
    """Decide what becomes of one link in the backup (see the LINK_* constants)."""
    try:
        resolved = os.path.realpath(link, strict=True)
    except OSError as exc:
        reason = 'a link loop' if exc.errno == errno.ELOOP else 'its target does not exist'
        return LinkDecision(LINK_BROKEN, reason, '', '')
    except RuntimeError:
        return LinkDecision(LINK_BROKEN, 'a link loop', '', '')
    target = Path(resolved)
    for root in roots:
        real_root = Path(os.path.realpath(root.path))
        if not is_inside(target, real_root):
            continue
        sub = target.relative_to(real_root)
        if EXCLUDED_DIRS.intersection(sub.parts):
            break
        if not root.images and IMAGE_DIR_NAME in sub.parts:
            return LinkDecision(LINK_IMAGES_LEFT_OUT, 'its target is an image copy this run leaves out', resolved, '')
        rel = root.backup_prefix if not sub.parts else f'{root.backup_prefix}/{sub}'
        return LinkDecision(LINK_INSIDE, '', resolved, rel)
    if target.is_dir():
        return LinkDecision(LINK_FOLDER, 'its target is a folder outside the copied set', resolved, '')
    if not any(is_inside(target, Path(os.path.realpath(r))) for r in external_roots):
        return LinkDecision(LINK_OUTSIDE, 'its target is outside the VICARIUS drive', resolved, '')
    if not stat.S_ISREG(os.stat(target).st_mode):
        return LinkDecision(LINK_OUTSIDE, 'its target is not a regular file', resolved, '')
    return LinkDecision(LINK_EXTERNAL, '', resolved, f'{EXTERNAL_DIR}{resolved}')


# ---------------------------------------------------------------- the plan
@dataclass
class FileItem:
    """One regular file to copy."""
    rel: str
    src: Path
    kind: str  # 'file' or 'sqlite'
    size: int
    mtime_ns: int
    sha256: str = ''
    how: str = ''


@dataclass
class LinkItem:
    """One link found in the copied set and its decision."""
    rel: str
    src: Path
    text: str
    decision: LinkDecision
    written_as: str = ''


@dataclass
class Plan:
    """Everything one backup run will copy, link, skip and note."""
    roots: list
    dirs: list = field(default_factory=list)
    files: list = field(default_factory=list)
    links: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    extra: list = field(default_factory=list)
    leftovers: list = field(default_factory=list)

    @property
    def findings(self) -> list:
        """Sentences for what needs a person: project folders that are links, links not copied,
        entries skipped, unreadable records and unfinished copies left by earlier runs."""
        out = [f'link {escape_text(li.rel)} is not copied: {li.decision.reason}'
               for li in self.links if li.decision.status in LINK_FINDINGS]
        return out + [f'{escape_text(rel)} is not copied: {why}' for rel, why in self.skipped] + self.extra

    @property
    def total_bytes(self) -> int:
        """Bytes of every file in the plan."""
        return sum(f.size for f in self.files)


def is_sqlite(path: Path) -> bool:
    """True when path has a SQLite name and starts with the SQLite header."""
    if not path.name.lower().endswith(SQLITE_SUFFIXES):
        return False
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        try:
            return os.read(fd, len(SQLITE_MAGIC)) == SQLITE_MAGIC
        finally:
            os.close(fd)
    except OSError:
        return False


def build_plan(roots: list, external_roots: list) -> Plan:
    """Walk every root and decide every file and link. Reads only."""
    plan = Plan(roots=roots)
    externals = {}
    for root in roots:
        for rel, src, kind in walk_tree(root.path, root.backup_prefix, root.images):
            if kind == 'dir':
                plan.dirs.append(rel)
            elif kind == 'file':
                st = os.lstat(src)
                plan.files.append(FileItem(rel, src, 'sqlite' if is_sqlite(src) else 'file', st.st_size, st.st_mtime_ns))
            elif kind == 'link':
                decision = decide_link(src, roots, external_roots)
                plan.links.append(LinkItem(rel, src, os.readlink(src), decision))
                if decision.status == LINK_EXTERNAL and decision.backup_target not in externals:
                    st = os.stat(decision.resolved)
                    externals[decision.backup_target] = FileItem(
                        decision.backup_target, Path(decision.resolved), 'file', st.st_size, st.st_mtime_ns)
            elif kind == 'unreadable':
                plan.skipped.append((rel, f'the folder {src} cannot be read'))
            else:
                plan.skipped.append((rel, 'it is not a file, a link or a folder'))
    sqlite_paths = {str(f.src) for f in plan.files if f.kind == 'sqlite'}
    kept = []
    for item in plan.files:
        sidecar = next((s for s in SQLITE_SIDECARS if str(item.src).endswith(s)), None)
        if sidecar and str(item.src)[:-len(sidecar)] in sqlite_paths:
            plan.notes.append(f'{escape_text(item.rel)} is held in the copy of its database, not copied alone.')
            continue
        kept.append(item)
    plan.files = kept + sorted(externals.values(), key=lambda f: f.rel)
    relink_broken(plan)
    return plan


def image_index(plan: Plan) -> dict:
    """Map each image name to the backup paths of its copies in raw folders, best first.

    Order: the kind of project (KIND_ORDER), then the backup path, so the choice is the same on every run.
    """
    kind_of = {r.backup_prefix: r.kind for r in plan.roots}
    index = {}
    for item in plan.files:
        parts = item.rel.split('/')
        if len(parts) >= 2 and parts[-2] == IMAGE_DIR_NAME:
            index.setdefault(parts[-1], []).append(item.rel)
    def rank(rel):
        prefix = next((p for p in kind_of if rel.startswith(p + '/')), '')
        return (KIND_ORDER.index(kind_of.get(prefix, KIND_SHARED)), rel)
    return {name: sorted(rels, key=rank) for name, rels in index.items()}


def relink_broken(plan: Plan) -> None:
    """Point each broken link named like a copied image at that copy, the link's own project first."""
    index = image_index(plan)
    prefixes = [r.backup_prefix for r in plan.roots]
    for li in plan.links:
        if li.decision.status != LINK_BROKEN:
            continue
        name = li.rel.split('/')[-1]
        copies = index.get(name)
        if not copies:
            continue
        own = next((p for p in prefixes if li.rel.startswith(p + '/')), None)
        chosen = next((c for c in copies if own and c.startswith(own + '/')), copies[0])
        li.decision = LinkDecision(LINK_RELINKED, f'its target was missing ({li.decision.reason}); linked to the '
                                   f'copy of the same image name at {chosen} (matched by name; content not compared)', '', chosen)


# ---------------------------------------------------------------- target checks
def refused_parent(folder: Path) -> Optional[str]:
    """Return why folder may not be made (its parent is the root, a drive parent, a drive top or a home), or None."""
    parent = folder.parent
    if parent == Path('/') or parent in DRIVE_PARENTS or parent.parent in DRIVE_PARENTS:
        return f'its parent {parent} is the root, a drive parent or the top folder of a drive'
    if parent in (Path('/home'), Path(os.path.expanduser('~')), Path(pwd.getpwuid(os.getuid()).pw_dir)):
        return f'its parent {parent} is a home folder itself'
    return None


def check_target(target: Path, roots: list, places: Places) -> Path:
    """Refuse a target that is unsafe; return the nearest existing folder at or above it.

    Checks: absolute; not inside a project place or the machine backup folder;
    no new folder in a drive top, the root or a home folder; a device other than
    every project's. Raises Refused with one sentence.
    """
    if not target.is_absolute():
        raise Refused(f'The target {target} is not an absolute folder.')
    real = real_of(target)
    for place in [places.projects_dir, places.archive_dir, places.standalone_dir, *places.former_dirs,
                  *(r.path for r in roots)]:
        if place is not None and is_inside(real, real_of(place)):
            raise Refused(f'The target {target} is inside the project place {place}; a backup goes elsewhere.')
    if is_inside(real, MACHINE_BACKUP_ROOT):
        raise Refused(f'The target {target} is inside {MACHINE_BACKUP_ROOT}, which machine_backup.py owns; '
                      'choose a folder of its own.')
    existing = nearest_existing(real)
    for folder in [real / 'YYYYMMDD-HHMMSS', real, *real.parents]:
        if folder == existing:
            break
        why = refused_parent(folder)
        if why:
            raise Refused(f'The target {target} would need the new folder {folder}, and {why}.')
    if not existing.is_dir():
        raise Refused(f'The target {target} sits under {existing}, which is not a folder.')
    target_dev = device_of(existing)
    for root in roots:
        if device_of(root.path) == target_dev:
            raise Refused(f'The target {target} is on the same device (id {target_dev}) as the live project '
                          f'folder {root.path}; an independent backup needs another device.')
    return existing


def check_room(existing: Path, needed: int, margin: int) -> None:
    """Refuse when the file system holding existing lacks room for needed bytes plus margin."""
    free = free_bytes(existing)
    if free < needed + margin:
        raise Refused(f'The target disk has {free / GIB:.1f} GiB free, and the copy needs {needed / GIB:.1f} GiB '
                      f'plus a {margin / GIB:.0f} GiB margin; there is not enough room.')


# ---------------------------------------------------------------- previous backup (hard links)
def recorded_sequence(backup: Path) -> Optional[int]:
    """The sequence number a backup's BACKUP.json records, or None (none, unreadable or not a whole number)."""
    try:
        meta = json.loads((backup / META_NAME).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    seq = meta.get('sequence') if isinstance(meta, dict) else None
    return seq if isinstance(seq, int) and not isinstance(seq, bool) and seq >= 0 else None


def by_sequence(backups) -> list:
    """Backups oldest first by their recorded sequence; those without one (made before 1.2.0) first, by name.

    The clock never decides the order: a folder's name is only the time its
    clock read.
    """
    def key(p):
        seq = recorded_sequence(p)
        return (0, 0, p.name) if seq is None else (1, seq, p.name)
    return sorted(backups, key=key)


def finished_backups(target: Path) -> list:
    """The finished backup folders in target, oldest first by sequence (by_sequence)."""
    if not target.is_dir():
        return []
    return by_sequence(p for p in target.iterdir() if p.is_dir() and not p.is_symlink()
                       and STAMP_PATTERN.fullmatch(p.name) and (p / META_NAME).is_file() and (p / SUMS_NAME).is_file())


def read_tsv(path: Path, header: tuple) -> list:
    """Read one of this tool's TSV files into dicts with unescaped paths. Raises BackupError."""
    try:
        lines = path.read_text(encoding='utf-8').split('\n')
    except (OSError, UnicodeDecodeError) as exc:
        raise BackupError(f'{path} cannot be read: {exc}') from exc
    if not lines or tuple(lines[0].split('\t')) != header:
        raise BackupError(f'{path} does not start with the header {"/".join(header)}')
    rows = []
    for number, line in enumerate(lines[1:], 2):
        if not line:
            continue
        cells = line.split('\t')
        if len(cells) != len(header):
            raise BackupError(f'{path} line {number} has {len(cells)} cells, not {len(header)}')
        rows.append({k: unescape_text(v) for k, v in zip(header, cells)})
    return rows


def previous_sources(target: Path) -> tuple[Optional[Path], dict]:
    """Return (newest finished backup, {source path: SOURCES row}); (None, {}) when there is none readable."""
    for backup in reversed(finished_backups(target)):
        try:
            rows = read_tsv(backup / SOURCES_NAME, SOURCES_HEADER)
        except BackupError:
            continue
        return backup, {r['source_path']: r for r in rows}
    return None, {}


# ---------------------------------------------------------------- copying
class Log:
    """The run log: each line timestamped and printed; backup.log gets every line, the early ones included."""

    def __init__(self) -> None:
        self.handle = None
        self.early = []

    def open(self, path: Path) -> None:
        """Write the lines so far to path, then every later line as well."""
        self.handle = open(path, 'a', encoding='utf-8', errors='backslashreplace')
        for stamped in self.early:
            self.handle.write(stamped + '\n')
        self.early = []
        self.handle.flush()

    def line(self, text: str) -> None:
        """Print and record one line."""
        stamped = f'{now_ast().strftime(TEXT_TIME)}  {text}'
        print(stamped, flush=True)
        if self.handle:
            self.handle.write(stamped + '\n')
            self.handle.flush()
        else:
            self.early.append(stamped)

    def close(self) -> None:
        """Stop writing to the file."""
        if self.handle:
            self.handle.close()
            self.handle = None


def copy_regular(src, dest) -> tuple:
    """Copy one regular file read-only into a new file; return (bytes, mtime_ns, sha256 of the bytes read).

    The source is opened O_RDONLY|O_NOFOLLOW and never written; the destination
    must not exist. The copy takes the source's modification time.
    """
    digest, total = hashlib.sha256(), 0
    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise BackupError(f'{src} is no longer a regular file')
        out = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        try:
            while True:
                block = os.read(fd, CHUNK)
                if not block:
                    break
                digest.update(block)
                os.write(out, block)
                total += len(block)
        finally:
            os.close(out)
    finally:
        os.close(fd)
    os.utime(dest, ns=(st.st_atime_ns, st.st_mtime_ns), follow_symlinks=False)
    return total, st.st_mtime_ns, digest.hexdigest()


def stage_database(src, folder: Path) -> Path:
    """Copy a database and its -wal and -journal files byte for byte into folder; return the staged database.

    Only the backup's own folder is written: the live database is read with
    plain read-only opens, never through SQLite, so no -shm or -wal file is
    made beside it and no lock is taken on it.
    """
    folder.mkdir(parents=True, exist_ok=True)
    staged = folder / Path(src).name
    for suffix in ('', '-wal', '-journal'):
        side = Path(str(src) + suffix)
        if suffix and not os.path.lexists(side):
            continue
        copy_regular(side, Path(str(staged) + suffix))
    return staged


def unstage(folder: Path) -> None:
    """Remove a staging folder this tool made beside a copy (its own files only)."""
    shutil.rmtree(folder, ignore_errors=True)


def stage_folder(dest: Path) -> Path:
    """The staging folder beside dest, inside the backup."""
    return dest.parent / f'{SQLITE_STAGE}-{os.getpid()}-{dest.name}'


def copy_sqlite(src, dest: Path) -> tuple:
    """Copy a SQLite database in its last committed state.

    The database and its journal or WAL file are staged inside the backup,
    SQLite opens the staged copy (rolling back an unfinished transaction or
    replaying the WAL), and its backup API writes dest in rollback-journal
    mode. Returns (size, mtime_ns, sha256 of the source bytes).
    """
    st = os.stat(src, follow_symlinks=False)
    source_sha = hash_file(src)
    folder = stage_folder(dest)
    try:
        staged = stage_database(src, folder)
        source = sqlite3.connect(staged)
        try:
            target = sqlite3.connect(dest)
            try:
                source.backup(target)
                target.execute('pragma journal_mode=delete')
            finally:
                target.close()
        finally:
            source.close()
    except sqlite3.DatabaseError as exc:
        raise BackupError(f'the database {src} cannot be copied: {exc}') from exc
    finally:
        unstage(folder)
    os.utime(dest, ns=(st.st_atime_ns, st.st_mtime_ns))
    return st.st_size, st.st_mtime_ns, source_sha


def sqlite_digest(path: Path, stage_beside: Optional[Path] = None) -> str:
    """SHA-256 of a database's SQL dump: its content, not its bytes.

    With stage_beside, path is a live database: it is staged beside that path
    first and the staged copy is read, so nothing is made beside the live file.
    """
    folder = stage_folder(stage_beside) if stage_beside is not None else None
    try:
        readable = stage_database(path, folder) if folder is not None else path
        con = sqlite3.connect(readable)
        try:
            digest = hashlib.sha256()
            for line in con.iterdump():
                digest.update(line.encode('utf-8', 'surrogatepass') + b'\n')
            return digest.hexdigest()
        finally:
            con.close()
    finally:
        if folder is not None:
            unstage(folder)


def place_file(item: FileItem, dest: Path, previous: Optional[Path], prev_rows: dict) -> None:
    """Copy one file into dest, or hard-link it to the previous backup when it is unchanged there."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dest):
        os.unlink(dest)
    if item.kind == 'sqlite':
        item.size, item.mtime_ns, item.sha256 = copy_sqlite(item.src, dest)
        item.how = 'sqlite_backup'
        return
    row = prev_rows.get(str(item.src))
    if previous is not None and row and row['kind'] == 'file' and row['size'] == str(item.size) \
            and row['mtime_ns'] == str(item.mtime_ns):
        old = previous / row['backup_path']
        if old.is_file() and not old.is_symlink() and old.stat().st_size == item.size \
                and hash_file(item.src) == row['sha256']:
            try:
                os.link(old, dest)
                item.sha256, item.how = row['sha256'], 'hard_link'
                return
            except OSError:
                pass  # another file system or too many links: copy instead
    item.size, item.mtime_ns, item.sha256 = copy_regular(item.src, dest)
    item.how = 'copied'


def differs(item: FileItem, dest: Path) -> bool:
    """True when the source or the copy no longer match the hash recorded for item."""
    if item.kind == 'sqlite':
        return sqlite_digest(item.src, stage_beside=dest) != sqlite_digest(dest)
    return hash_file(item.src) != item.sha256 or hash_file(dest) != item.sha256


def settle(files: list, partial: Path, max_rounds: int, log: Log) -> int:
    """Hash both sides of every file; copy again what differs, up to max_rounds rounds.

    Returns how many copies were made again. Raises Refused naming the files
    that still differ after the last round. A source that vanished after its
    copy keeps the copy and is logged.
    """
    pending, again = list(files), 0
    for round_number in range(max_rounds + 1):
        changed = []
        for item in pending:
            try:
                if differs(item, partial / item.rel):
                    changed.append(item)
            except FileNotFoundError:
                log.line(f'note: {escape_text(item.rel)} vanished from the source after its copy; the copy is kept.')
        if not changed:
            return again
        if round_number == max_rounds:
            names = ', '.join(escape_text(i.rel) for i in changed[:5])
            raise Refused(f'{len(changed)} file(s) kept changing while they were copied, after {max_rounds} '
                          f'round(s): {names}. Someone may be saving in VEGA; run the backup again once the '
                          'annotators are closed.')
        for item in changed:
            log.line(f'{escape_text(item.rel)} differs between the source and the copy and is copied again (round '
                     f'{round_number + 1}): the source was saved meanwhile, or the copy\'s file, which earlier '
                     'backups share through a hard link, was changed.')
            place_file(item, partial / item.rel, None, {})
            again += 1
        pending = changed
    return again


def write_links(plan: Plan, partial: Path) -> None:
    """Write every link the backup keeps as a relative link inside it.

    A link whose target did not make it into the backup (the target vanished
    from the source during the copy) becomes a broken-link finding instead.
    """
    for li in plan.links:
        if li.decision.status not in (LINK_INSIDE, LINK_EXTERNAL, LINK_RELINKED):
            continue
        if not os.path.lexists(partial / li.decision.backup_target):
            li.decision = LinkDecision(LINK_BROKEN, 'its target vanished from the source during the copy',
                                       li.decision.resolved, '')
            continue
        dest = partial / li.rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        li.written_as = os.path.relpath(partial / li.decision.backup_target, dest.parent)
        os.symlink(li.written_as, dest)


# ---------------------------------------------------------------- counts (the module's own readers)
def project_counts(project: Path, inside: Path) -> dict:
    """Count one project's annotation records with check_project_integrity.py's readers.

    Parameters: project, the project folder; inside, the folder every image link
    must resolve within. Returns a dict with the COUNT_KEYS and the class map.
    """
    import check_project_integrity as integrity  # the module's own readers
    counts = {k: 0 for k in COUNT_KEYS}
    counts['class_map_sha256'], counts['class_map'], counts['problems'] = '', None, []
    seg_files, present = [], set()
    real_inside = Path(os.path.realpath(inside))
    for root, dirs, files in os.walk(project, followlinks=False):
        if Path(root).name == IMAGE_DIR_NAME:
            present.update(f for f in files if os.path.isfile(os.path.join(root, f)))
            dirs[:] = []
            continue
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS)
        if SEGMENTATIONS_NAME in files:
            seg_files.append(Path(root) / SEGMENTATIONS_NAME)
    images = project / EXPORT_DIR / 'all_images'
    if images.is_dir():
        for p in images.iterdir():
            try:
                if p.is_symlink() and is_inside(Path(os.path.realpath(p, strict=True)), real_inside):
                    present.add(p.name)
            except (OSError, RuntimeError):
                pass
    counts['segmentation_files'] = len(seg_files)
    for path in sorted(seg_files):
        data, err = integrity.load_json(str(path))
        if err or not isinstance(data, dict):
            counts['problems'].append(f'{path.name} in {path.parent}: {err or "not an object"}')
            continue
        for key, frame in data.items():
            if not isinstance(frame, dict):
                continue
            counts['frame_records'] += 1
            exported = frame.get('exported') is True
            counts['exported'] += exported
            counts['reviewed'] += frame.get('reviewed') is True
            accepted = sum(1 for m in integrity.masks_of(frame) if m.get('status') == 'accepted')
            counts['accepted_outlines'] += accepted
            counts['accepted_outlines_on_exported'] += accepted if exported else 0
            if accepted:
                counts['accepted_frames'] += 1
                name = os.path.basename(str(frame.get('image_path') or key))
                counts['accepted_frames_with_image'] += name in present or key in present
    exp = project / EXPORT_DIR
    labels = exp / 'all_labels'
    if labels.is_dir():
        for p in labels.iterdir():
            if p.suffix == '.txt' and p.is_file():
                counts['label_files'] += 1
                with open(p, 'r', encoding='utf-8', errors='replace') as fh:
                    counts['label_lines'] += sum(1 for line in fh if line.strip())
    if images.is_dir():
        for p in images.iterdir():
            if p.is_symlink():
                counts['image_links'] += 1
                try:
                    if is_inside(Path(os.path.realpath(p, strict=True)), real_inside):
                        counts['image_links_resolving_inside'] += 1
                except (OSError, RuntimeError):
                    pass
    raw = exp / 'routed_input' / IMAGE_DIR_NAME
    if raw.is_dir():
        counts['raw_images'] = sum(1 for p in raw.iterdir() if p.is_file() and not p.is_symlink())
    cm_path = exp / 'class_map.json'
    if cm_path.is_file():
        counts['class_map_sha256'] = hash_file(cm_path)
        counts['class_map'], problems = integrity.read_class_map(str(cm_path))
        counts['problems'] += problems
    return counts


def frames_with_image(project: Path) -> list:
    """[frames whose image_path_abs names an existing file, frames that carry an image_path_abs].

    The annotator finds a frame's image only through image_path_abs and
    os.path.exists (app.py _ensure_image_embedded and the export's check in
    export_yolo.py), so this is the count of frames it can show.
    """
    import check_project_integrity as integrity
    found = carried = 0
    for root, dirs, files in os.walk(project, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED_DIRS and d != IMAGE_DIR_NAME)
        if SEGMENTATIONS_NAME not in files:
            continue
        data, err = integrity.load_json(os.path.join(root, SEGMENTATIONS_NAME))
        if err or not isinstance(data, dict):
            continue
        for frame in data.values():
            if isinstance(frame, dict) and isinstance(frame.get('image_path_abs'), str) and frame['image_path_abs']:
                carried += 1
                found += os.path.exists(frame['image_path_abs'])
    return [found, carried]


# ---------------------------------------------------------------- manifests
def tool_commit() -> dict:
    """The commit and dirty state of this tool's clone, read without taking git's optional locks."""
    env = {**os.environ, 'GIT_OPTIONAL_LOCKS': '0'}
    out = {'repository': str(REPO_DIR), 'commit': '', 'branch': '', 'dirty': None}
    try:
        out['commit'] = subprocess.run(['/usr/bin/git', '-C', str(REPO_DIR), 'rev-parse', 'HEAD'], env=env,
                                       capture_output=True, text=True, timeout=30).stdout.strip()
        out['branch'] = subprocess.run(['/usr/bin/git', '-C', str(REPO_DIR), 'branch', '--show-current'], env=env,
                                       capture_output=True, text=True, timeout=30).stdout.strip()
        status = subprocess.run(['/usr/bin/git', '-C', str(REPO_DIR), 'status', '--porcelain', '--', 'scripts'],
                                env=env, capture_output=True, text=True, timeout=60)
        out['dirty'] = bool(status.stdout.strip()) if status.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        pass
    return out


def write_tsv(path: Path, header: tuple, rows: list) -> None:
    """Write rows (tuples of text) under header, every cell escaped."""
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\t'.join(header) + '\n')
        for row in rows:
            fh.write('\t'.join(escape_text(str(c)) for c in row) + '\n')


def write_sums(partial: Path) -> int:
    """Write SHA256SUMS over every regular file in partial but itself and the log; return the count."""
    lines = []
    for root, dirs, files in os.walk(partial, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            full = Path(root) / name
            rel = full.relative_to(partial)
            if str(rel) in UNLISTED_NAMES or full.is_symlink():
                continue
            lines.append(sums_line(os.fsencode(str(rel)), hash_file(full)))
    with open(partial / SUMS_NAME, 'wb') as fh:
        fh.writelines(lines)
    return len(lines)


def make_read_only(folder: Path) -> None:
    """Remove write permission from every file and folder under folder (links untouched), deepest first."""
    for root, dirs, files in os.walk(folder, topdown=False, followlinks=False):
        for name in files + dirs:
            full = os.path.join(root, name)
            if not os.path.islink(full):
                mode = os.lstat(full).st_mode
                os.chmod(full, stat.S_IMODE(mode) & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
    os.chmod(folder, stat.S_IMODE(os.stat(folder).st_mode) & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


# ---------------------------------------------------------------- the backup command
def summarize(plan: Plan, log: Log) -> None:
    """Log what the plan holds, by kind of project, and its links."""
    by_kind = {}
    for root in plan.roots:
        by_kind.setdefault(root.kind, []).append(root)
    for kind, roots in sorted(by_kind.items()):
        names = ', '.join(r.backup_prefix.split('/')[-1] for r in roots)
        log.line(f'{kind}: {len(roots)} folder(s){", images included" if roots[0].images else ""}: {names}')
    statuses = {}
    for li in plan.links:
        statuses[li.decision.status] = statuses.get(li.decision.status, 0) + 1
    log.line(f'files: {len(plan.files)}, {plan.total_bytes:,} bytes ({plan.total_bytes / GIB:.2f} GiB); '
             f'links: {len(plan.links)} ({", ".join(f"{k} {v}" for k, v in sorted(statuses.items()))})')
    for note in plan.notes:
        log.line(f'note: {note}')
    for finding in plan.findings:
        log.line(f'finding: {finding}')


def needed_bytes(plan: Plan, prev_rows: dict) -> int:
    """Bytes the run will write: every file not expected to be a hard link to the previous backup,
    plus the manifest rows of every file and a block per folder."""
    total = len(plan.files) * MANIFEST_BYTES_PER_FILE + len(plan.dirs) * FOLDER_BYTES
    for item in plan.files:
        row = prev_rows.get(str(item.src))
        if not (row and item.kind == 'file' and row['size'] == str(item.size) and row['mtime_ns'] == str(item.mtime_ns)):
            total += item.size
    return total


def load_location_library():
    """The platform locations library, found the way the nightly snapshot finds it."""
    import run_snapshots_home as home
    return home.load_locations()


def locate(key: str, env: str, default: Path) -> tuple[Path, str]:
    """The folder of the declared location reef_point_seg/<key>, and a note when it falls back.

    The location is declared in module.yaml; the library applies its order
    (the location's variable, then the machine file, then use_homes, then the
    default). When the library or module.yaml cannot be read, the variable or
    else default is used and the note says why.
    """
    try:
        import yaml
        block = (yaml.safe_load((REPO_DIR / 'module.yaml').read_text(encoding='utf-8')) or {}).get('locations')
        library = load_location_library()
        return Path(library.export(MODULE_ID, live_locations=block)[env]), ''
    except Exception as exc:  # noqa: BLE001 - any failure falls back, said in words
        chosen = Path(os.environ[env]) if os.environ.get(env) else default
        return chosen, f'the location {MODULE_ID}/{key} could not be read ({exc}); {chosen} is used'


def locate_target() -> tuple[Path, str]:
    """The backup folder: location reef_point_seg/independent_backup."""
    return locate(LOCATION_KEY, TARGET_ENV, DEFAULT_TARGET)


def leftover_partials(target: Path) -> list:
    """The unfinished copies (<stamp>.partial folders) in target, each with whether this tool's marker is in it."""
    if not target.is_dir():
        return []
    out = []
    for p in sorted(target.iterdir()):
        if p.name.endswith(PARTIAL_SUFFIX) and STAMP_PATTERN.fullmatch(p.name[:-len(PARTIAL_SUFFIX)]) \
                and p.is_dir() and not p.is_symlink():
            marker = p / PARTIAL_MARKER
            marked = marker.is_file() and not marker.is_symlink() and \
                marker.read_text(encoding='utf-8', errors='replace') == PARTIAL_MARKER_TEXT
            out.append({'name': p.name, 'marked': marked})
    return out


def leftover_findings(leftovers: list, target: Path) -> list:
    """One sentence per unfinished copy left by an earlier run."""
    out = []
    for row in leftovers:
        if row['marked']:
            out.append(f'the unfinished copy {target / row["name"]} from an earlier refused or stopped run is still '
                       'there; "independent_backup.py clean-partial --run" removes it')
        else:
            out.append(f'{target / row["name"]} looks like an unfinished copy but carries no marker of this tool, '
                       'so the tool leaves it alone')
    return out


def open_lock(target: Path):
    """Open the target's lock file for flock: read only when it exists (a listing writes nothing), else create it."""
    path = target / LOCK_NAME
    return open(path, 'r') if path.is_file() and not path.is_symlink() else open(path, 'a')


def lock_holder(target: Path) -> str:
    """Words for what holds the target's lock, from what the holder wrote in the lock file."""
    try:
        text = (target / LOCK_NAME).read_text(encoding='utf-8', errors='replace').strip()
    except OSError:
        text = ''
    parts = text.split('\t')
    if len(parts) == 3 and parts[1].isdigit() and pid_alive(int(parts[1])):
        return f'a {parts[0]} run (process {parts[1]}, since {parts[2]})'
    return 'another run that records nothing about itself (a prune or clean-partial listing)'


def lock_refusal(target: Path, waits: str) -> Refused:
    """The refusal for a lock held by another run, naming what holds it."""
    return Refused(f'{lock_holder(target)} holds the lock {target / LOCK_NAME}; {waits} waits until it finishes.')


def take_lock(target: Path, command: str):
    """Take the target's lock for a run that writes, and record in it the command, process and time.

    Raises Refused, naming the holder, when another run holds it. Release with release_lock.
    """
    lock = open(target / LOCK_NAME, 'a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise lock_refusal(target, command)
    lock.truncate(0)
    lock.write(f'{command}\t{os.getpid()}\t{now_ast().strftime(TEXT_TIME)}\n')
    lock.flush()
    return lock


def release_lock(lock) -> None:
    """Clear what take_lock recorded and release the lock."""
    try:
        lock.truncate(0)
    finally:
        lock.close()


def take_listing_lock(target: Path, command: str):
    """Take the target's lock for a listing, which writes nothing in the target. Raises Refused naming the holder."""
    lock = open_lock(target)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise lock_refusal(target, command)
    return lock


def run_clean_partial(args) -> int:
    """The clean-partial command: list, and with --run remove, the unfinished copies this tool made in the target."""
    target = Path(args.target) if args.target else locate_target()[0]
    leftovers = leftover_partials(target)
    if not leftovers:
        print(f'No unfinished copies in {target}.')
        return EXIT_OK
    lock = take_lock(target, 'clean-partial') if args.run else take_listing_lock(target, 'clean-partial')
    try:
        for row in leftovers:
            folder = target / row['name']
            if not row['marked']:
                print(f'kept: {folder} carries no marker of this tool')
                continue
            size = tree_bytes(folder)
            if not args.run:
                print(f'would remove: {folder} ({size:,} bytes in its files; add --run)')
                continue
            remove_tree(folder)
            print(f'removed: {folder} ({size:,} bytes)' if not os.path.lexists(folder) else f'not removed: {folder}')
    finally:
        release_lock(lock) if args.run else lock.close()
    return EXIT_OK


def make_writable_tree(folder: Path) -> None:
    """Give the owner write permission on every folder under folder, so its entries can be unlinked.

    Folders only: a file may be a hard link shared with another backup, and
    its mode belongs to every name it has, so no file is ever chmodded.
    """
    for root, dirs, files in os.walk(folder, followlinks=False):
        os.chmod(root, stat.S_IMODE(os.stat(root).st_mode) | stat.S_IWUSR | stat.S_IXUSR | stat.S_IRUSR)


def remove_tree(folder: Path) -> None:
    """Remove a backup or unfinished copy by unlinking its names, never changing a file.

    Folders are made writable (make_writable_tree); files and links are
    unlinked, so a file another backup shares keeps its mode and bytes there;
    folders are removed deepest first. Links are never followed.
    """
    if folder.is_symlink() or not folder.is_dir():
        raise BackupError(f'{folder} is not a real folder, so it is not removed.')
    make_writable_tree(folder)
    for root, dirs, files in os.walk(folder, topdown=False, followlinks=False):
        for name in files:
            os.unlink(os.path.join(root, name))
        for name in dirs:
            full = os.path.join(root, name)
            if os.path.islink(full):
                os.unlink(full)
            else:
                os.rmdir(full)
    os.rmdir(folder)


def tree_bytes(folder: Path) -> int:
    """The sizes of every file under folder added up (links not followed)."""
    total = 0
    for root, dirs, files in os.walk(folder, followlinks=False):
        for name in files:
            total += os.lstat(os.path.join(root, name)).st_size
    return total


def tree_inodes(folder: Path) -> dict:
    """{(device, inode): size} of every regular file under folder."""
    out = {}
    for root, dirs, files in os.walk(folder, followlinks=False):
        for name in files:
            st = os.lstat(os.path.join(root, name))
            if stat.S_ISREG(st.st_mode):
                out[(st.st_dev, st.st_ino)] = st.st_size
    return out


# ---------------------------------------------------------------- retention
def own_backups(target: Path) -> tuple[list, list]:
    """(this tool's finished backups oldest first by sequence, other stamp-named folders) in target.

    A backup is this tool's when its BACKUP.json names this tool and it holds SHA256SUMS.
    """
    ours, others = [], []
    if not target.is_dir():
        return ours, others
    for p in sorted(target.iterdir()):
        if not STAMP_PATTERN.fullmatch(p.name):
            continue
        if p.is_symlink() or not p.is_dir():
            others.append(p)
            continue
        try:
            meta = json.loads((p / META_NAME).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            meta = None
        if isinstance(meta, dict) and meta.get('tool') == TOOL_PATH and (p / SUMS_NAME).is_file():  # the marker
            ours.append(p)
        else:
            others.append(p)
    return by_sequence(ours), others


@dataclass(frozen=True)
class BackupInfo:
    """What prune needs of one backup.

    name: its stamp folder name. seq: its recorded sequence number (order of
    writing). full: made without --project. files: {path: sha256} of its data
    files, read from its own verified manifest, or None when it does not
    verify or its manifest is not this tool's own output; why says which.
    sizes: {path: bytes} of the same files (None when unknown).
    """
    name: str
    seq: int
    full: bool
    files: Optional[dict]
    why: str = ''
    sizes: Optional[dict] = None


@dataclass
class PruneDecision:
    """The backups that may be removed, why each kept backup outside the rule is kept, and the findings.

    lost: {listed name: [(path, bytes, newest copy's backup, its bytes, other listed backups holding the same
    version)]}, one row per record file whose version this backup holds and no kept backup does.
    """
    remove: list = field(default_factory=list)
    lost: dict = field(default_factory=dict)
    kept: dict = field(default_factory=dict)
    findings: list = field(default_factory=list)
    newest_verified: str = ''


def infer_legacy_full(legacy: list) -> dict:
    """{name: full} for backups whose BACKUP.json records no scope (made before tool version 1.1.0).

    Such a backup counts as full-scope when it holds every root of every other
    backup without a recorded scope; the set of those backups never grows, so
    the answer never changes. On this machine that makes 20261231-063657 full
    and 20261231-060417 (made with --project) not. Only the monthly pick uses
    it; coverage is read from the files themselves.
    """
    roots = {row['name']: set(row['roots']) for row in legacy}
    return {name: all(other <= mine for o, other in roots.items() if o != name) for name, mine in roots.items()}


def fixed_content(path: str) -> bool:
    """True for a file whose content never changes in a project: an image copy (under raw/) or a file under _external/."""
    parts = path.split('/')
    return IMAGE_DIR_NAME in parts[:-1] or parts[0] == EXTERNAL_DIR


def check_meta(meta) -> str:
    """'' when a BACKUP.json has the shape prune reads, else what is wrong with it."""
    if not isinstance(meta, dict):
        return f'it holds a JSON {type(meta).__name__}, not an object'
    roots = meta.get('roots')
    if not isinstance(roots, list) or not all(isinstance(r, dict) and isinstance(r.get('backup_prefix'), str)
                                               for r in roots):
        return 'its roots are not a list of folders with a backup_prefix'
    if meta.get('scope') not in (None, 'all', 'selected'):
        return f'its scope {meta.get("scope")!r} is neither all nor selected'
    seq = meta.get('sequence')
    if seq is not None and (not isinstance(seq, int) or isinstance(seq, bool) or seq < 0):
        return f'its sequence {seq!r} is not a whole number of 0 or more'
    return ''


def own_manifest(backup: Path, cache: Optional[dict]) -> tuple[Optional[dict], str, Optional[dict]]:
    """({path: sha256}, '', {path: bytes}) of the data files when the backup verifies and its manifest is the tool's own.

    Own output means SHA256SUMS and SOURCES.tsv name the same data files, with
    the same hash for every plain file (a database's copy is not its source's
    bytes). Otherwise (None, why, None).
    """
    try:
        problems = verify_backup(backup, cache)
    except (Refused, OSError) as exc:
        return None, f'it cannot be checked ({exc}), so it is kept and covers nothing', None
    if problems:
        return None, f'it does not verify ({problems[0]}), so it is kept for a person to look at and covers nothing', None
    try:
        listed_files = {os.fsdecode(rel): digest for rel, digest in parse_sums((backup / SUMS_NAME).read_bytes())
                        if os.fsdecode(rel) not in MANIFEST_NAMES}
        rows = read_tsv(backup / SOURCES_NAME, SOURCES_HEADER)
    except (BackupError, OSError) as exc:
        return None, f'its manifest is not this tool\'s own output ({exc}), so it is kept and covers nothing', None
    sources = {r['backup_path']: r for r in rows}
    if set(sources) != set(listed_files) or any(r['kind'] == 'file' and r['sha256'] != listed_files[p]
                                                 for p, r in sources.items()):
        return None, ('its SOURCES.tsv and SHA256SUMS do not name the same files, so its manifest is not this tool\'s '
                      'own output; it is kept and covers nothing'), None
    sizes = {}
    for rel in listed_files:
        try:
            sizes[rel] = os.lstat(backup / rel).st_size
        except OSError as exc:
            return None, f'{rel} cannot be read ({exc}), so it is kept and covers nothing', None
    return listed_files, '', sizes


def backup_infos(backups: list, cache: Optional[dict] = None) -> list:
    """BackupInfo for each backup folder: sequence and scope from BACKUP.json, files from its verified manifest.

    A backup without a recorded sequence (made before tool version 1.2.0) is
    ordered by name before every backup that has one; a backup whose
    BACKUP.json is malformed is ordered before both and covers nothing.
    """
    metas, bad = {}, {}
    for b in backups:
        try:
            meta = json.loads((b / META_NAME).read_text(encoding='utf-8'))
            problem = check_meta(meta)
        except (OSError, ValueError) as exc:
            meta, problem = None, f'it cannot be read ({exc})'
        if problem:
            bad[b.name] = f'its BACKUP.json is malformed: {problem}; it is kept and covers nothing'
        else:
            metas[b.name] = meta
    legacy_names = sorted(n for n, m in metas.items() if m.get('sequence') is None)
    legacy_full = infer_legacy_full([{'name': n, 'roots': [r['backup_prefix'] for r in metas[n]['roots']]}
                                     for n in legacy_names])
    out = []
    for b in backups:
        if b.name in bad:
            out.append(BackupInfo(b.name, -len(backups) - 1, False, None, bad[b.name]))
            continue
        meta = metas[b.name]
        seq = meta['sequence'] if meta.get('sequence') is not None else legacy_names.index(b.name) - len(legacy_names)
        full = meta['scope'] == 'all' if meta.get('scope') is not None else legacy_full[b.name]
        files, why, sizes = own_manifest(b, cache)
        out.append(BackupInfo(b.name, seq, full, files, why, sizes))
    return out


def keep_by_rule(entries: list, keep_newest: int, keep_months: int) -> set:
    """Names the keep rule keeps: the newest keep_newest backups by sequence, and the first full-scope
    backup (by sequence) of each of the keep_months most recent months (by name) that have one."""
    ordered = sorted(entries, key=lambda e: (e.seq, e.name))
    keep = {e.name for e in ordered[-keep_newest:]} if keep_newest else set()
    oldest = {}
    for e in ordered:
        if e.full:
            oldest.setdefault(e.name[:6], e.name)
    for month in sorted(oldest, reverse=True)[:keep_months]:
        keep.add(oldest[month])
    return keep


def decide_prune(entries: list, keep_newest: int, keep_months: int) -> PruneDecision:
    """Decide which backups may be removed. Reads nothing: every fact is in entries.

    Order is the recorded sequence number alone, never the name (a name is
    only what the clock read). Two backups sharing a number make the order
    unknown: nothing may be removed (a finding). Kept always: the keep rule's
    backups; the newest backup (by sequence) whose files are known, and
    everything newer; every backup whose files are not known (it does not
    verify, or its manifest is not the tool's own; a finding). A backup
    outside the rule may go only when newer kept backups whose files are
    known hold every one of its files: an image copy or an _external file by
    the same SHA-256 (at any path, since the bytes are what is kept), any
    other file (a record that changes as people work) at the same path. So no
    removal leaves an image without a copy of the same bytes, or a record
    path without a newer verified copy. What a removal does lose, the older
    versions of record files no kept backup holds, is named in lost.
    """
    ordered = sorted(entries, key=lambda e: (e.seq, e.name), reverse=True)
    decision = PruneDecision()
    numbered = [e.seq for e in entries if e.seq >= 0]
    if len(set(numbered)) < len(numbered):
        shared = sorted({n for n in numbered if numbered.count(n) > 1})
        decision.findings.append(f'two or more backups record the same sequence number ({", ".join(map(str, shared))}),'
                                 ' so their order is unknown and nothing may be removed until a person sorts it out')
        decision.kept = {e.name: 'the order of the backups is in doubt' for e in entries}
        decision.newest_verified = next((e.name for e in ordered if e.files is not None), '')
        return decision
    keep = keep_by_rule(entries, keep_newest, keep_months)
    for e in ordered:
        keep.add(e.name)
        if e.files is not None:
            decision.newest_verified = e.name
            decision.kept[e.name] = 'the newest backup that verifies'
            break
        decision.findings.append(f'{e.name}: {e.why or "it does not verify"}')
    else:
        decision.findings.append('no backup in the target verifies')
    covering = [e for e in ordered if e.name in keep and e.files is not None]
    for e in ordered:
        if e.name in keep:
            continue
        if e.files is None:
            keep.add(e.name)
            decision.findings.append(f'{e.name}: {e.why or "it does not verify"}')
            continue
        newer = [k for k in covering if k.seq > e.seq]
        paths = set().union(*(k.files for k in newer)) if newer else set()
        digests = set().union(*(k.files.values() for k in newer)) if newer else set()
        alone = sorted(path for path, digest in e.files.items()
                       if not (digest in digests if fixed_content(path) else path in paths))
        if alone:
            keep.add(e.name)
            covering.append(e)
            decision.kept[e.name] = (f'{len(alone)} of its files have no copy in a newer kept backup that verifies, '
                                     f'for example {alone[0]}')
            continue
        decision.remove.append(e.name)
    for e in entries:
        if e.files is None and e.why and f'{e.name}: {e.why}' not in decision.findings:
            decision.findings.append(f'{e.name}: {e.why}')
    decision.remove.sort(key=lambda n: next(e.seq for e in entries if e.name == n))
    decision.lost = lost_versions(entries, decision.remove)
    return decision


def lost_versions(entries: list, remove: list) -> dict:
    """For each backup in remove, the record versions it holds that no kept backup holds (see PruneDecision.lost)."""
    by_name = {e.name: e for e in entries}
    kept = sorted((e for e in entries if e.name not in remove and e.files is not None), key=lambda e: e.seq)
    held = {(p, d) for k in kept for p, d in k.files.items()}
    lost = {}
    for name in remove:
        e = by_name[name]
        rows = []
        for path in sorted(p for p in e.files if not fixed_content(p)):
            if (path, e.files[path]) in held:
                continue
            newest = next((k for k in reversed(kept) if path in k.files), None)
            others = [n for n in remove if n != name and by_name[n].files.get(path) == e.files[path]]
            rows.append((path, (e.sizes or {}).get(path), newest.name if newest else '',
                         (newest.sizes or {}).get(path) if newest else None, others))
        if rows:
            lost[name] = rows
    return lost


def lost_lines(rows: list) -> list:
    """Plain sentences for PruneDecision.lost rows of one listed backup."""
    lines = []
    for path, size, newest, newest_size, others in rows:
        size_text = f'{size:,} bytes' if size is not None else 'size unknown'
        line = f'older version of {path} ({size_text}) is lost if this backup is removed'
        if others:
            line += f'; the same version is also in {", ".join(others)}, so it is lost once all of them are removed'
        lines.append(line)
        if newest and newest_size is not None and size is not None and newest_size < size:
            empty = ', which is empty' if newest_size <= EMPTY_RECORD_MAX_BYTES else ''
            lines.append(f'warning: the newest copy of {path}, in {newest}, is smaller ({newest_size:,} bytes against '
                         f'{size:,}){empty}; this older version may be the good one')
    return lines


def sums_digest(backup: Path) -> str:
    """SHA-256 of a backup's SHA256SUMS: names its content for a removal list."""
    return hash_file(backup / SUMS_NAME)


def plan_removal(target: Path, args) -> tuple[list, PruneDecision, dict]:
    """Verify every backup of this tool in target and decide; return (backups, decision, {name: folder})."""
    ours, others = own_backups(target)
    for p in others:
        print(f'left alone: {p} is not a backup this tool made')
    cache, folders = {}, {b.name: b for b in ours}
    decision = decide_prune(backup_infos(ours, cache), args.keep_newest, args.keep_months)
    return ours, decision, folders


def freed_bytes(ours: list, removing: list) -> dict:
    """{name: bytes its removal frees}, shared files counted once, files kept elsewhere not at all."""
    names = {b.name for b in removing}
    kept_inodes = {}
    for backup in ours:
        if backup.name not in names:
            kept_inodes.update(tree_inodes(backup))
    counted, out = set(), {}
    for backup in removing:
        inodes = tree_inodes(backup)
        out[backup.name] = sum(size for key, size in inodes.items() if key not in kept_inodes and key not in counted)
        counted.update(inodes)
    return out


def save_removal_list(target: Path, rows: list, keep_newest: int, keep_months: int) -> Optional[Path]:
    """Write a removal list, and its SHA-256 beside it, in the status folder.

    rows: (path, bytes in files, bytes freed, SHA256SUMS digest, [sentences]); each sentence is written as a
    '# ' line under its row. Returns the list's path, or None (said on stderr) when it cannot be written.
    """
    folder = state_dir() / REMOVAL_LISTS_DIR
    stamp = now_ast().strftime(STAMP_FORMAT)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{stamp}-{os.getpid()}.tsv'
        lines = [REMOVAL_LIST_MARKER, f'# target\t{escape_text(str(target))}',
                 f'# keep rule\t{keep_newest}\t{keep_months}', f'# made\t{now_ast().strftime(TEXT_TIME)}',
                 '\t'.join(REMOVAL_HEADER)]
        for r in rows:
            lines.append('\t'.join([escape_text(r[0]), str(r[1]), str(r[2]), r[3]]))
            lines += [f'# {escape_text(sentence)}' for sentence in r[4]]
        body = ('\n'.join(lines) + '\n').encode('utf-8')
        with open(path, 'xb') as fh:
            fh.write(body)
        with open(str(path) + REMOVAL_HASH_SUFFIX, 'x', encoding='utf-8') as fh:
            fh.write(hashlib.sha256(body).hexdigest() + '\n')
        return path
    except OSError as exc:
        print(f'The removal list cannot be saved in {folder}: {exc}; nothing can be removed from this listing.',
              file=sys.stderr)
        return None


def list_digest(path: Path) -> str:
    """The SHA-256 of a removal list, once it matches the one prune saved beside it. Raises Refused otherwise.

    Lists sit in the status folder, outside the backups; a list whose bytes
    changed, or a copy under another name, does not match and is refused.
    """
    sidecar = Path(str(path) + REMOVAL_HASH_SUFFIX)
    try:
        digest = hash_file(path)
    except OSError as exc:
        raise Refused(f'The removal list {path} cannot be read: {exc}.') from exc
    try:
        recorded = sidecar.read_text(encoding='utf-8').strip()
    except OSError:
        recorded = ''
    if digest != recorded:
        raise Refused(f'The removal list {path} was changed since prune saved it, or prune did not save it under this '
                      f'name: its SHA-256 does not match {sidecar}. Nothing is removed; run prune for a new list.')
    return digest


def read_removal_list(path: Path) -> tuple[Path, tuple, dict]:
    """(target, (keep_newest, keep_months), {path: row}) of a removal list. Raises Refused naming what is wrong."""
    try:
        lines = path.read_text(encoding='utf-8').split('\n')
    except (OSError, UnicodeDecodeError) as exc:
        raise Refused(f'The removal list {path} cannot be read: {exc}.') from exc
    rule = lines[2].split('\t') if len(lines) > 2 else []
    if len(lines) < 5 or lines[0] != REMOVAL_LIST_MARKER or not lines[1].startswith('# target\t') \
            or len(rule) != 3 or rule[0] != '# keep rule' or not rule[1].isdigit() or not rule[2].isdigit() \
            or int(rule[1]) < 1 or tuple(lines[4].split('\t')) != REMOVAL_HEADER:
        raise Refused(f'{path} is not a removal list written by this tool\'s prune command.')
    target = Path(unescape_text(lines[1].split('\t', 1)[1]))
    rows = {}
    for number, line in enumerate(lines[5:], 6):
        if not line or line.startswith('# '):
            continue
        cells = line.split('\t')
        if len(cells) != len(REMOVAL_HEADER) or not cells[1].isdigit() or not cells[2].isdigit():
            raise Refused(f'{path} line {number} is not a row of a removal list.')
        rows[unescape_text(cells[0])] = {'bytes_in_files': int(cells[1]), 'bytes_freed': int(cells[2]),
                                         'sums_sha256': cells[3]}
    return target, (int(rule[1]), int(rule[2])), rows


def run_prune(args) -> int:
    """The prune command: list the backups that may be removed, with paths and sizes, and save the list.

    It removes nothing. The remove command takes paths from the saved list.
    Never listed: a backup the keep rule keeps, the newest backup that
    verifies and anything newer, a backup that does not verify or whose
    manifest is not the tool's own (a finding), a backup holding a file no
    newer kept verified backup holds (decide_prune), and any folder this tool
    did not make.
    """
    target = Path(args.target) if args.target else locate_target()[0]
    if not own_backups(target)[0]:
        print(f'No backups of this tool in {target}.')
        return EXIT_OK
    lock = take_listing_lock(target, 'prune')
    try:
        ours, decision, folders = plan_removal(target, args)
        for name, why in sorted(decision.kept.items()):
            print(f'kept: {target / name}: {why}')
        removing = [folders[n] for n in decision.remove]
        freed = freed_bytes(ours, removing)
        print(f'keep rule: the newest {args.keep_newest} by sequence and the first full backup of each of the '
              f'{args.keep_months} most recent months, and no removal that leaves a file without a copy in a newer '
              f'verified backup; {len(ours)} backup(s), {len(removing)} may be removed')
        if removing:
            print('Removing a listed backup loses the older versions of record files (annotations) it holds that no '
                  'kept backup holds; each is named under it.')
        rows = []
        for backup in removing:
            size = tree_bytes(backup)
            sentences = lost_lines(decision.lost.get(backup.name, []))
            rows.append((str(backup), size, freed[backup.name], sums_digest(backup), sentences))
            print(f'would remove: {backup} ({size:,} bytes in its files, {freed[backup.name]:,} bytes freed)')
            for sentence in sentences:
                print(f'  {sentence}')
            if not sentences:
                print('  every record file it holds is also in a kept backup, byte for byte')
        print(f'would free: {sum(freed.values()):,} bytes')
        findings = list(decision.findings) + future_stamps(ours)
        for finding in findings:
            name, _, why = finding.partition(': ')
            print(f'finding: {target / name}: {why}' if why and STAMP_PATTERN.fullmatch(name) else f'finding: {finding}')
    finally:
        lock.close()
    if rows:
        saved = save_removal_list(target, rows, args.keep_newest, args.keep_months)
        if saved:
            print(f'removal list: {saved}')
            print(f'To remove some or all of them: independent_backup.py remove --list {saved} <path> [<path> ...]')
        else:
            return EXIT_FINDINGS
    else:
        print('Nothing may be removed; no removal list is saved.')
    return EXIT_FINDINGS if findings else EXIT_OK


def future_stamps(backups: list) -> list:
    """A clock fault finding for each backup stamped more than CLOCK_TOLERANCE after the clock now."""
    now = now_ast()
    out = []
    for backup in backups:
        stamped = datetime.strptime(backup.name, STAMP_FORMAT).replace(tzinfo=AST)
        if stamped - now > CLOCK_TOLERANCE:
            out.append(f'{backup.name}: clock fault: its stamp is {(stamped - now).days} day(s) after the clock reads '
                       f'now ({now.strftime(TEXT_TIME)}), so the clock was wrong when it was written. It is ordered by '
                       f'its sequence number {recorded_sequence(backup)}, never by its name, and blocks no later backup.')
    return out


def run_remove(args) -> int:
    """The remove command: remove exactly the named backups, each on the given removal list, once per list.

    Refused before anything is removed: a list that is not prune's, a list
    already used, a path not on it, a backup whose SHA256SUMS changed since
    the listing, and a backup the decision made now, under the keep rule the
    list records, would keep (its covering backup stopped verifying, or a
    newer one was removed). Removal unlinks
    names only (remove_tree).
    """
    list_path = Path(args.list)
    digest = list_digest(list_path)
    target, (args.keep_newest, args.keep_months), rows = read_removal_list(list_path)
    args.resolved_target = str(target)
    used = state_dir() / REMOVAL_LISTS_DIR / f'{REMOVAL_USED_PREFIX}{digest}'
    if os.path.lexists(used):
        raise Refused(f'The removal list {list_path} was used already ({used}); run prune for a new list.')
    named = list(dict.fromkeys(args.backups))
    missing = [p for p in named if p not in rows]
    if missing:
        raise Refused(f'{", ".join(missing)} is not on the removal list {list_path}; only paths on it are removed.')
    lock = take_lock(target, 'remove')
    try:
        ours, decision, folders = plan_removal(target, args)
        args.newest_verified = str(target / decision.newest_verified) if decision.newest_verified else ''
        problems = []
        for path in named:
            folder = Path(path)
            if folder.parent != target or folder.name not in folders:
                problems.append(f'{path} is no longer a backup of this tool in {target}')
            elif folder.name not in decision.remove:
                problems.append(f'{path} is no longer safe to remove: '
                                f'{decision.kept.get(folder.name) or "the decision made now keeps it"}')
            elif sums_digest(folder) != rows[path]['sums_sha256']:
                problems.append(f'{path} changed since the listing')
        if problems:
            raise Refused('Nothing is removed: ' + '; '.join(problems) + '. Run prune for a new list.')
        try:
            with open(used, 'x', encoding='utf-8') as fh:
                fh.write(f'{list_path} used {now_ast().strftime(TEXT_TIME)} by process {os.getpid()}\n'
                         + '\n'.join(named) + '\n')
        except FileExistsError:
            raise Refused(f'The removal list {list_path} was used already; run prune for a new list.')
        removing = [Path(p) for p in named]
        freed = freed_bytes(ours, removing)
        removed = []
        for folder in removing:
            size = tree_bytes(folder)
            remove_tree(folder)
            gone = not os.path.lexists(folder)
            print(f'removed: {folder} ({size:,} bytes in its files, {freed[folder.name]:,} bytes freed)'
                  if gone else f'not removed: {folder}')
            if gone:
                removed.append(str(folder))
        args.removed, args.findings = removed, list(decision.findings)
    finally:
        release_lock(lock)
    return EXIT_OK if len(removed) == len(named) else EXIT_FINDINGS


# ---------------------------------------------------------------- status for the desktop
def state_dir() -> Path:
    """The folder of the status files: location reef_point_seg/independent_backup_status."""
    return locate(STATE_LOCATION_KEY, STATE_ENV, DEFAULT_STATE_DIR)[0]


def last_good_on(target: str, cache: Optional[dict] = None) -> str:
    """The newest backup of this tool in target that verifies, as a path, or '' when none does."""
    if not target:
        return ''
    ours, _ = own_backups(Path(target))
    for backup in reversed(ours):
        try:
            if not verify_backup(backup, cache):
                return str(backup)
        except (Refused, OSError):
            continue
    return ''


def read_status(path: Path) -> tuple[Optional[dict], str]:
    """(the status dict, '') or (None, a sentence saying why it is missing or damaged)."""
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return None, ''
    except (OSError, ValueError) as exc:
        return None, f'the status file {path} is damaged ({exc}); the next real run replaces it'
    if not isinstance(data, dict):
        return None, (f'the status file {path} is damaged (it holds a JSON {type(data).__name__}, not an object); '
                      'the next real run replaces it')
    return data, ''


def write_status(state: str, code: int, message: str, started: str, target: str, backup: str = '',
                 last_good: Optional[str] = None, name: str = STATUS_NAME, command: str = 'backup') -> None:
    """Write one status file atomically: the outcome of one real backup or prune run.

    state is running, done, findings, refused, failed or stale. last_good_backup
    is last_good when given, else the newest backup of this tool in target that
    verifies (a running status carries the previous one when it still exists
    in target). A running status carries stale_after, RUNNING_STALE_AFTER_HOURS
    later. A live running status of another process is never replaced: that
    is said on stdout and nothing is written. A status that cannot be written
    is said on stderr; neither changes the run's exit code.
    """
    path = state_dir() / name
    old, _ = read_status(path)
    if old and old.get('state') == 'running' and old.get('pid') != os.getpid() and not stale_reason(old):
        print(f'A run (process {old.get("pid")}, started {old.get("started")}) is writing; its status in {path} is '
              'left as it is.')
        return
    if last_good is None:
        if state == 'running':
            previous = str((old or {}).get('last_good_backup') or '')
            inside = bool(previous) and bool(target) and Path(previous).parent == Path(target)
            last_good = previous if inside and Path(previous).is_dir() else ''
        else:
            last_good = last_good_on(target)
    now = now_ast()
    status = {'tool': TOOL_PATH, 'command': command, 'state': state, 'exit': code, 'message': message,
              'started': started, 'written': now.strftime(TEXT_TIME), 'target': target, 'backup': backup,
              'last_good_backup': last_good, 'pid': os.getpid()}
    if state == 'running':
        status['stale_after'] = (now + timedelta(hours=RUNNING_STALE_AFTER_HOURS)).strftime(TEXT_TIME)
    put_status(path, status)


def put_status(path: Path, status: dict) -> None:
    """Replace the status file with status, atomically; a failure is said on stderr."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        temp.write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')
        os.replace(temp, path)
    except OSError as exc:
        print(f'The status file {path} cannot be written: {exc}', file=sys.stderr)


def pid_alive(pid) -> bool:
    """True when a process with this id exists on this machine."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stale_reason(status: dict) -> str:
    """Why a running status is stale (its process is gone, or it is past stale_after), or '' when it is not."""
    if not isinstance(status, dict) or status.get('state') != 'running':
        return ''
    if not pid_alive(status.get('pid')):
        return f'process {status.get("pid")} that wrote it is gone'
    try:
        limit = datetime.strptime(str(status.get('stale_after')), TEXT_TIME).replace(tzinfo=AST)
    except ValueError:
        return 'it carries no readable stale_after time'
    if now_ast() > limit:
        return f'it is past its stale_after time {status.get("stale_after")}'
    return ''


def unfinished_sentence(target: str) -> str:
    """Name the unfinished copies left in target, or say there are none."""
    if not target:
        return 'its target is not recorded, so no unfinished folder can be named'
    rows = leftover_partials(Path(target))
    if not rows:
        return f'no unfinished folder is left in {target}'
    names = ', '.join(str(Path(target) / r['name']) for r in rows)
    return f'unfinished folder(s) left: {names} ("independent_backup.py clean-partial --run" removes marked ones)'


def mark_stale() -> str:
    """Mark a running status stale when stale_reason says so; return the sentence, or ''."""
    path = state_dir() / STATUS_NAME
    status, _ = read_status(path)
    why = stale_reason(status) if status else ''
    if not why:
        return ''
    sentence = (f'the run started {status.get("started")} stopped without finishing (stale: {why}); '
                f'{unfinished_sentence(str(status.get("target") or ""))}')
    put_status(path, {**status, 'state': 'stale', 'message': sentence,
                      'marked_stale': now_ast().strftime(TEXT_TIME)})
    return sentence


def run_status(args) -> int:
    """The status command: print the status files, marking a running backup status stale first when it is."""
    why = mark_stale()
    worst = EXIT_OK
    for name in (STATUS_NAME, REMOVAL_STATUS_NAME):
        path = state_dir() / name
        status, damaged = read_status(path)
        if damaged:
            print(f'{damaged[0].upper()}{damaged[1:]}.')
            worst = EXIT_FINDINGS
            continue
        if status is None:
            print(f'No status yet ({path}).')
            continue
        print(json.dumps(status, indent=2))
        if status.get('state') in ('stale', 'refused', 'failed', 'findings'):
            worst = EXIT_FINDINGS
    if why:
        print(f'stale: {why}')
    return worst


def run_backup_with_status(args) -> int:
    """Run the backup command; for a real run, record its outcome in the status file."""
    if not args.run:
        return run_backup(args)
    started = now_ast().strftime(TEXT_TIME)
    target = args.target or str(locate_target()[0])
    args.stale = mark_stale()
    write_status('running', -1, 'a backup run is writing', started, target)
    try:
        code = run_backup(args)
    except Refused as exc:
        write_status('refused', EXIT_REFUSED, str(exc), started, target)
        raise
    except BaseException as exc:
        write_status('failed', EXIT_REFUSED, f'{type(exc).__name__}: {exc}', started, target)
        raise
    found = getattr(args, 'findings', [])
    written = getattr(args, 'written', '')
    write_status('findings' if code == EXIT_FINDINGS else 'done', code,
                 f'{len(found)} finding(s): {found[0]}' if found else 'backup written', started, target, written,
                 last_good=written if written and getattr(args, 'verified', False) else None)
    return code


def run_remove_with_status(args) -> int:
    """Run the remove command and record its outcome in the removal status file."""
    started = now_ast().strftime(TEXT_TIME)

    def put(state, code, message):
        target = getattr(args, 'resolved_target', '')
        write_status(state, code, message, started, target, last_good=getattr(args, 'newest_verified', None),
                     name=REMOVAL_STATUS_NAME, command='remove')
    try:
        code = run_remove(args)
    except Refused as exc:
        put('refused', EXIT_REFUSED, str(exc))
        raise
    except BaseException as exc:
        put('failed', EXIT_REFUSED, f'{type(exc).__name__}: {exc}')
        raise
    removed = getattr(args, 'removed', [])
    put('done' if code == EXIT_OK else 'findings', code, f'{len(removed)} backup(s) removed: ' + ', '.join(removed))
    return code


def target_in_argv(argv: list) -> str:
    """The --target of a command line argparse refused, else the declared location."""
    for i, word in enumerate(argv):
        if word == '--target' and i + 1 < len(argv):
            return argv[i + 1]
        if word.startswith('--target='):
            return word.split('=', 1)[1]
    return str(locate_target()[0])


def free_stamp(target: Path) -> datetime:
    """The time now, once no folder in target has its stamp (two runs in one second wait for the next)."""
    for _ in range(STAMP_TRIES + 1):
        now = now_ast()
        stamp = now.strftime(STAMP_FORMAT)
        if not (os.path.lexists(target / stamp) or os.path.lexists(target / (stamp + PARTIAL_SUFFIX))):
            return now
        time.sleep(1)  # the stamp is to the second: the next second gives a new name
    raise Refused(f'{target / stamp} already exists; run again in a second.')


def clock_fault(target: Path, stamp: str, sequence: int) -> str:
    """A sentence when stamp does not sort after the previous backup's (by sequence), else ''.

    The run is written anyway and ordered by its sequence number; the
    sentence names both stamps so a person can see which clock reading was
    wrong.
    """
    ours = own_backups(target)[0]
    if not ours or stamp > ours[-1].name:
        return ''
    previous = ours[-1]
    return (f'clock fault: the clock read {stamp}, not later than the stamp {previous.name} of the backup written '
            f'before this one; the backup is written as sequence {sequence} and ordered by that number, never by '
            'its name. One of the two clock readings was wrong; check the clock.')


def next_sequence(target: Path) -> int:
    """One more than the highest sequence recorded in the backups of this tool in target (0 for the first)."""
    return max((s for s in map(recorded_sequence, own_backups(target)[0]) if s is not None), default=-1) + 1


def run_backup(args) -> int:
    """The backup command: plan, check, and with --run write, settle, record and seal one backup."""
    log = Log()
    places = places_from(args)
    roots, notes, linked = discover(places, args.images)
    if args.project:
        roots = select_projects(roots, args.project)
    external_roots = [Path(p) for p in (args.external_root or [VICARIUS_DRIVE])]
    if args.target:
        target, where = Path(args.target), ''
    else:
        target, where = locate_target()
    existing = check_target(target, roots, places)
    log.line(f'independent backup {TOOL_VERSION}: {"writing" if args.run else "dry run, nothing is written"}; '
             f'target {target}')
    if where:
        log.line(f'note: {where}')
    if getattr(args, 'stale', ''):
        log.line(f'note: {args.stale}')
    plan = build_plan(roots, external_roots)
    plan.notes = notes + plan.notes
    plan.leftovers = leftover_partials(target)
    plan.extra += linked + leftover_findings(plan.leftovers, target)
    summarize(plan, log)
    previous, prev_rows = previous_sources(target)
    need = needed_bytes(plan, prev_rows)
    margin = int(args.margin_gib * GIB)
    check_room(existing, need, margin)
    log.line(f'room: {free_bytes(existing) / GIB:.1f} GiB free on the target disk, {need / GIB:.2f} GiB to write '
             f'(the rest hard-linked to {previous.name if previous else "nothing"}), margin {margin / GIB:.0f} GiB')
    if not args.run:
        log.line('dry run: add --run to write the backup.')
        return EXIT_FINDINGS if plan.findings else EXIT_OK
    target.mkdir(parents=True, exist_ok=True)
    try:
        lock = take_lock(target, 'backup')
    except Refused:
        log.close()
        raise
    try:
        previous, prev_rows = previous_sources(target)
        return write_backup(plan, places, target, previous, prev_rows, args, log)
    finally:
        release_lock(lock)
        log.close()


def write_backup(plan: Plan, places: Places, target: Path, previous, prev_rows, args, log: Log) -> int:
    """Write the planned backup into <stamp>.partial, settle it, record it, seal it and rename it."""
    started = free_stamp(target)
    stamp = started.strftime(STAMP_FORMAT)
    final, partial = target / stamp, target / (stamp + PARTIAL_SUFFIX)
    sequence = next_sequence(target)
    fault = clock_fault(target, stamp, sequence)
    partial.mkdir()
    (partial / PARTIAL_MARKER).write_text(PARTIAL_MARKER_TEXT, encoding='utf-8')
    log.open(partial / LOG_NAME)
    log.line(f'writing {partial}')
    if fault:
        plan.extra.append(fault)
        log.line(f'finding: {fault}')
    target_dev = device_of(partial)
    for root in plan.roots:
        if device_of(root.path) == target_dev:
            raise Refused(f'The new folder {partial} is on the same device (id {target_dev}) as the live project '
                          f'folder {root.path}; an independent backup needs another device. The .partial folder '
                          'holds only its log.')
    for rel in plan.dirs:
        (partial / rel).mkdir(parents=True, exist_ok=True)
    margin = int(args.margin_gib * GIB)
    for item in plan.files:
        free = free_bytes(partial)
        if free < item.size + margin:
            raise Refused(f'The target disk fell to {free / GIB:.1f} GiB free while the copy was written, under the '
                          f'{margin / GIB:.0f} GiB margin; the run stopped and left {partial} (clean-partial removes '
                          'it). Free room on the disk, then run again.')
        try:
            place_file(item, partial / item.rel, previous, prev_rows)
        except FileNotFoundError:
            plan.notes.append(f'{escape_text(item.rel)} vanished from the source before its copy.')
            log.line(f'note: {escape_text(item.rel)} vanished from the source before its copy.')
        except PermissionError as exc:
            plan.skipped.append((item.rel, f'it cannot be read ({exc.strerror})'))
    plan.files = [f for f in plan.files if f.how]
    write_links(plan, partial)
    again = settle(plan.files, partial, args.max_rounds, log)
    # A last sweep over every file: a save made after a file's own check is caught here.
    again += settle(plan.files, partial, args.max_rounds, log)
    linked = sum(1 for f in plan.files if f.how == 'hard_link')
    log.line(f'copied {len(plan.files) - linked} file(s), hard-linked {linked}, copied again {again}')
    write_tsv(partial / SOURCES_NAME, SOURCES_HEADER,
              [(f.rel, str(f.src), f.kind, f.size, f.mtime_ns, ast_text(f.mtime_ns), f.sha256, f.how) for f in plan.files])
    write_tsv(partial / LINKS_NAME, LINKS_HEADER,
              [(li.rel, str(li.src), li.text, li.decision.resolved, li.decision.status, li.written_as, li.decision.reason)
               for li in plan.links])
    counts = {r.backup_prefix: project_counts(partial / r.backup_prefix, partial)
              for r in plan.roots if r.kind != KIND_SHARED}
    image_paths = {r.backup_prefix: frames_with_image(partial / r.backup_prefix)
                   for r in plan.roots if r.kind != KIND_SHARED}
    for prefix, c in counts.items():
        plan.extra += [f'{prefix}: {problem}' for problem in c['problems']]
    findings = plan.findings
    meta = {
        'tool': TOOL_PATH, 'version': TOOL_VERSION, 'code': tool_commit(),
        'started': started.strftime(TEXT_TIME), 'finished': now_ast().strftime(TEXT_TIME),
        'places': {'projects_dir': str(places.projects_dir), 'archive_dir': str(places.archive_dir or ''),
                   'standalone_dir': str(places.standalone_dir or ''), 'former_dirs': [str(p) for p in places.former_dirs]},
        'images': args.images,
        'scope': 'selected' if args.project else 'all', 'selected_projects': list(args.project or []),
        'sequence': sequence, 'clock_fault': fault,
        'roots': [{**asdict(r), 'path': str(r.path), 'real_path': str(real_of(r.path))} for r in plan.roots],
        'source_devices': sorted({device_of(r.path) for r in plan.roots}),
        'target_device': device_of(partial),
        'totals': {'files': len(plan.files), 'bytes': plan.total_bytes, 'hard_linked': linked, 'copied_again': again,
                   'links': len(plan.links), 'previous_backup': previous.name if previous else ''},
        'counts': counts, 'image_paths_found_at_source': image_paths,
        'leftover_partials': [{**row, 'path': str(target / row['name'])} for row in plan.leftovers],
        'findings': findings, 'notes': plan.notes,
        'exit': EXIT_FINDINGS if findings else EXIT_OK,
    }
    (partial / META_NAME).write_text(json.dumps(meta, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')
    (partial / PARTIAL_MARKER).unlink()
    listed = write_sums(partial)
    log.line(f'SHA256SUMS lists {listed} file(s); {len(findings)} finding(s)')
    for finding in findings:
        log.line(f'finding: {finding}')
    log.line(f'finished; the backup is {final}')
    log.close()
    make_read_only(partial)
    os.rename(partial, final)
    print(f'Backup written: {final}')
    after = verify_backup(final)
    for finding in after:
        print(f'finding: the new backup does not verify: {finding}')
    findings = findings + [f'the new backup does not verify: {f}' for f in after]
    args.written, args.findings, args.verified = str(final), findings, not after
    return EXIT_FINDINGS if findings else EXIT_OK


# ---------------------------------------------------------------- verify
def require_backup(backup: Path) -> None:
    """Refuse a folder that is not a finished backup of this tool."""
    if backup.name.endswith(PARTIAL_SUFFIX):
        raise Refused(f'{backup} is an unfinished copy (.partial), not a backup.')
    if not (backup / META_NAME).is_file() or not (backup / SUMS_NAME).is_file():
        raise Refused(f'{backup} holds no {META_NAME} and {SUMS_NAME}, so it is not a backup of this tool.')


def cached_hash(path: Path, cache: Optional[dict]) -> str:
    """hash_file(path), remembered by device, inode, size and modification time when cache is a dict.

    Backups share unchanged files through hard links, so one prune hashes each shared file once.
    """
    if cache is None:
        return hash_file(path)
    st = os.lstat(path)
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if key not in cache:
        cache[key] = hash_file(path)
    return cache[key]


def verify_backup(backup: Path, cache: Optional[dict] = None) -> list:
    """Return the findings of a full recheck of one backup (empty when it is whole). Writes nothing."""
    require_backup(backup)
    findings = []
    try:
        listed = parse_sums((backup / SUMS_NAME).read_bytes())
    except BackupError as exc:
        return [str(exc)]
    names = set()
    for rel, digest in listed:
        names.add(rel)
        path = Path(os.fsdecode(os.path.join(os.fsencode(str(backup)), rel)))
        shown = escape_text(os.fsdecode(rel))
        if path.is_symlink() or not path.is_file():
            findings.append(f'missing or not a file: {shown}')
        elif cached_hash(path, cache) != digest:
            findings.append(f'changed since the backup: {shown}')
    real_backup = Path(os.path.realpath(backup))
    seen_links = {}
    for root, dirs, files in os.walk(backup, followlinks=False):
        for name in files + dirs:
            full = Path(root) / name
            rel = full.relative_to(backup)
            shown = escape_text(str(rel))
            if full.is_symlink():
                text = os.readlink(full)
                seen_links[str(rel)] = text
                if os.path.isabs(text):
                    findings.append(f'absolute link: {shown} -> {escape_text(text)}')
                    continue
                try:
                    resolved = Path(os.path.realpath(full, strict=True))
                except (OSError, RuntimeError):
                    findings.append(f'broken link: {shown}')
                    continue
                if not is_inside(resolved, real_backup):
                    findings.append(f'link leads out of the backup: {shown}')
            elif name in files and str(rel) not in UNLISTED_NAMES and os.fsencode(str(rel)) not in names:
                findings.append(f'not listed in {SUMS_NAME}: {shown}')
    try:
        rows = read_tsv(backup / LINKS_NAME, LINKS_HEADER)
    except BackupError as exc:
        return findings + [str(exc)]
    for row in rows:
        if row['written_as'] and seen_links.get(row['backup_path']) != row['written_as']:
            findings.append(f'link {escape_text(row["backup_path"])} differs from {LINKS_NAME}')
    return findings


def run_verify(args) -> int:
    """The verify command: print every finding; exit 0 when the backup is whole."""
    backup = Path(args.backup)
    findings = verify_backup(backup)
    for finding in findings:
        print(f'finding: {finding}')
    print(f'{backup}: {"whole" if not findings else f"{len(findings)} finding(s)"}')
    return EXIT_FINDINGS if findings else EXIT_OK


# ---------------------------------------------------------------- restore check
def restore_tree(backup: Path, into: Path) -> int:
    """Copy every data folder of backup into into (files writable, links as links); return files copied."""
    copied = 0
    for top in sorted(p for p in backup.iterdir() if p.is_dir() and not p.is_symlink()):
        for root, dirs, files in os.walk(top, followlinks=False):
            rel_root = Path(root).relative_to(backup)
            (into / rel_root).mkdir(parents=True, exist_ok=True)
            for name in files + [d for d in dirs if os.path.islink(os.path.join(root, d))]:
                src, dest = Path(root) / name, into / rel_root / name
                if src.is_symlink():
                    os.symlink(os.readlink(src), dest)
                else:
                    copy_regular(src, dest)
                    os.chmod(dest, 0o644)
                    copied += 1
    return copied


def path_pairs(meta: dict, backup: Path, into: Path) -> list:
    """(original folder, restored folder) pairs, as bytes, for every folder the backup holds a copy of.

    Each project and store maps from its recorded path (and its real path) to
    into/<its place in the backup>. An archived project also maps from the
    folder it had in the projects folder before it was shelved, unless a live
    project still has that name. Each file copied from outside the projects
    maps from its own path to its copy under _external.
    """
    pairs = {}
    for root in meta['roots']:
        dest = os.fsencode(str(into / root['backup_prefix']))
        for key in ('path', 'real_path'):
            if root.get(key):
                pairs[os.fsencode(root[key])] = dest
    projects_dir = meta.get('places', {}).get('projects_dir', '')
    if projects_dir:
        for root in meta['roots']:
            if root['kind'] == KIND_ARCHIVE:
                old = os.fsencode(str(Path(projects_dir) / Path(root['path']).name))
                pairs.setdefault(old, os.fsencode(str(into / root['backup_prefix'])))
    for row in read_tsv(backup / LINKS_NAME, LINKS_HEADER):
        if row['status'] == LINK_EXTERNAL and row['resolved_target']:
            pairs.setdefault(os.fsencode(row['resolved_target']),
                             os.fsencode(str(into / (EXTERNAL_DIR + row['resolved_target']))))
    return sorted(pairs.items(), key=lambda kv: -len(kv[0]))


def path_pattern(pairs: list):
    """One bytes pattern matching any original folder as a whole path (not the start of a longer name)."""
    return re.compile(b'(?:' + b'|'.join(re.escape(old) for old, _ in pairs) + b')(?![A-Za-z0-9._-])')


def text_files(folder: Path) -> Iterator[Path]:
    """The record files under folder whose text may name a folder (REWRITE_SUFFIXES), links left out."""
    for root, dirs, files in os.walk(folder, followlinks=False):
        dirs.sort()
        for name in sorted(files):
            full = Path(root) / name
            if name.endswith(REWRITE_SUFFIXES) and not full.is_symlink() and full.is_file():
                yield full


def rewrite_paths(into: Path, pairs: list) -> tuple[int, int, list]:
    """Rewrite every original folder named in the restored record files to its restored folder.

    Returns (files rewritten, paths rewritten, findings). A file over
    REWRITE_MAX_BYTES is left as it is and named in findings.
    """
    if not pairs:
        return 0, 0, []
    pattern, table = path_pattern(pairs), dict(pairs)
    files = paths = 0
    findings = []
    for full in text_files(into):
        if full.stat().st_size > REWRITE_MAX_BYTES:
            findings.append(f'{full} is over {REWRITE_MAX_BYTES >> 20} MiB and its paths are not rewritten')
            continue
        data = full.read_bytes()
        hits = [0]

        def swap(match):
            hits[0] += 1
            return table[match.group(0)]
        changed = pattern.sub(swap, data)
        if hits[0]:
            temp = full.with_name(full.name + '.rewrite')
            temp.write_bytes(changed)
            os.chmod(temp, stat.S_IMODE(full.stat().st_mode))
            os.replace(temp, full)
            files += 1
            paths += hits[0]
    return files, paths, findings


def text_references(folder: Path, needles: list, restored: list = ()) -> int:
    """Count the record files (REWRITE_SUFFIXES) under folder whose text names one of needles.

    restored: folders of the restored copy (bytes); they are struck out first,
    because a copy under _external/<original path> ends with its original path.
    """
    encoded = [os.fsencode(n) for n in needles if n]
    if not encoded:
        return 0
    strike = re.compile(b'|'.join(re.escape(r) for r in sorted(set(restored), key=len, reverse=True))) if restored else None
    hits = 0
    for full in text_files(folder):
        if full.stat().st_size > REWRITE_MAX_BYTES:
            continue
        data = full.read_bytes()
        if strike is not None:
            data = strike.sub(b'', data)
        hits += any(n in data for n in encoded)
    return hits


def check_restore_folder(into: Path, backup: Path, meta: dict) -> None:
    """Refuse a restore folder that is relative, inside the backup, in use, unsafe as text, or over a live place."""
    if not into.is_absolute():
        raise Refused(f'The restore folder {into} must be an absolute path.')
    bad = sorted(UNSAFE_RESTORE_CHARS.intersection(str(into)))
    if bad or any(ord(c) < 32 for c in str(into)):
        raise Refused(f'The restore folder {escape_text(str(into))} holds characters ({escape_text("".join(bad))}) '
                      'that cannot be written into the JSON, YAML and CSV records; choose a plain folder name.')
    if is_inside(real_of(into), real_of(backup)):
        raise Refused(f'{into} is inside the backup; restore somewhere else.')
    places = meta.get('places', {})
    live = [Path(r['path']) for r in meta['roots']] + [Path(p) for p in (
        places.get('projects_dir'), places.get('archive_dir'), places.get('standalone_dir'),
        *places.get('former_dirs', [])) if p]
    for place in live:
        if is_inside(into, place) or is_inside(place, into):
            raise Refused(f'{into} overlaps the live folder {place}; a restore never writes over a live project.')
    if into.exists() and (not into.is_dir() or any(into.iterdir())):
        raise Refused(f'{into} is not a new or empty folder.')


def restore_backup(backup: Path, into: Path) -> dict:
    """Verify backup, copy it into the new folder into and point its records at the restored folders.

    Returns {'meta', 'files', 'rewritten_files', 'rewritten_paths', 'findings'}; raises Refused when the
    backup does not verify or into is unsafe.
    """
    findings = verify_backup(backup)
    if findings:
        for finding in findings:
            print(f'finding: {finding}')
        raise Refused(f'{backup} does not verify ({len(findings)} finding(s)), so it is not restored.')
    meta = json.loads((backup / META_NAME).read_text(encoding='utf-8'))
    check_restore_folder(into, backup, meta)
    into.mkdir(parents=True, exist_ok=True)
    restored = restore_tree(backup, into)
    pairs = path_pairs(meta, backup, into)
    files, paths, problems = rewrite_paths(into, pairs)
    print(f'restored {restored} file(s) into {into}; {paths} path(s) in {files} record file(s) now name the '
          'restored folders')
    return {'meta': meta, 'files': restored, 'rewritten_files': files, 'rewritten_paths': paths,
            'findings': problems, 'pairs': pairs}


def run_restore(args) -> int:
    """The restore command: restore one backup into a new folder, records pointed at the restored copy."""
    done = restore_backup(Path(args.backup), Path(args.into))
    for finding in done['findings']:
        print(f'finding: {finding}')
    return EXIT_FINDINGS if done['findings'] else EXIT_OK


def open_with_vega(into: Path, meta: dict) -> dict:
    """Open every restored project that has a project.json with VEGA's own reader, project_manager.load_project.

    load_project reconciles the state and saves it back; the restored project.json is then put back byte
    for byte, so the restored copy stays equal to the backup.
    Returns {'opened': n, 'errors': [sentences]}.
    """
    out = {'opened': 0, 'errors': [], 'reader': 'scripts/pipeline_orchestrator/project_manager.py load_project'}
    try:
        sys.path.insert(0, str(SCRIPTS_DIR / 'pipeline_orchestrator'))
        import project_manager
    except Exception as exc:  # noqa: BLE001 - a reader that cannot load is a finding, in words
        out['errors'].append(f'VEGA\'s project reader cannot be loaded: {exc}')
        return out
    for root in meta['roots']:
        folder = into / root['backup_prefix']
        if root['kind'] == KIND_SHARED or not (folder / 'project.json').is_file():
            continue
        before = (folder / 'project.json').read_bytes()
        try:
            state = project_manager.load_project(str(folder))
            if Path(state['project_dir']) != folder.resolve() and Path(state['project_dir']) != folder:
                raise ValueError(f'it opened as {state["project_dir"]}')
            out['opened'] += 1
        except Exception as exc:  # noqa: BLE001 - every failure to open is a finding
            out['errors'].append(f'{root["backup_prefix"]}: {exc}')
        finally:
            # The reader saved its reconciled state; the copy is put back as restored.
            (folder / 'project.json').write_bytes(before)
    return out


def run_restore_check(args) -> int:
    """The restore-check command: restore into a new folder, open it with VEGA's reader, read the counts back."""
    backup, into = Path(args.backup), Path(args.into)
    expect = {}
    if args.expect:
        try:
            expect = json.loads(Path(args.expect).read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise Refused(f'The expected counts file {args.expect} cannot be read: {exc}.') from exc
        if not isinstance(expect, dict) or not all(isinstance(v, dict) for v in expect.values()):
            raise Refused(f'The expected counts file {args.expect} must map a project to its counts.')
    done = restore_backup(backup, into)
    meta = done['meta']
    rows, mismatches, frames = {}, list(done['findings']), {}
    at_source = meta.get('image_paths_found_at_source', {})
    for root in meta['roots']:
        if root['kind'] == KIND_SHARED:
            continue
        prefix = root['backup_prefix']
        got = project_counts(into / prefix, into)
        recorded = meta['counts'].get(prefix, {})
        wanted = expect.get(prefix) or expect.get(prefix.split('/')[-1]) or {}
        for key in COUNT_KEYS:
            if recorded.get(key) != got[key]:
                mismatches.append(f'{prefix} {key}: recorded {recorded.get(key)}, restored {got[key]}')
        for key, value in wanted.items():
            if got.get(key) != value:
                mismatches.append(f'{prefix} {key}: expected {value}, restored {got.get(key)}')
        frames[prefix] = frames_with_image(into / prefix)
        if prefix in at_source and frames[prefix][0] < at_source[prefix][0]:
            mismatches.append(f'{prefix}: the annotator finds {frames[prefix][0]} frame image(s) in the restored copy, '
                              f'{at_source[prefix][0]} at the source')
        rows[prefix] = {k: got[k] for k in COUNT_KEYS}
        print(f'{prefix}: frames {got["frame_records"]}, exported {got["exported"]}, accepted '
              f'{got["accepted_outlines_on_exported"]} on exported ({got["accepted_outlines"]} in all), '
              f'frame images found {frames[prefix][0]}/{frames[prefix][1]}')
    outside = []
    real_into = Path(os.path.realpath(into))
    for path in into.rglob('*'):
        if path.is_symlink():
            try:
                if not is_inside(Path(os.path.realpath(path, strict=True)), real_into):
                    outside.append(str(path.relative_to(into)))
            except (OSError, RuntimeError):
                outside.append(str(path.relative_to(into)))
    drive_after = text_references(into, [str(VICARIUS_DRIVE)], [new for _, new in done['pairs']])
    vega = open_with_vega(into, meta)
    mismatches += [f'VEGA\'s reader: {e}' for e in vega['errors']]
    sources_after = text_references(into, [os.fsdecode(old) for old, _ in done['pairs']],
                                    [new for _, new in done['pairs']])
    if sources_after:
        mismatches.append(f'{sources_after} restored record file(s) still name an original folder')
    result = {'backup': str(backup), 'restored_into': str(into), 'checked': now_ast().strftime(TEXT_TIME),
              'files_restored': done['files'], 'rewritten_files': done['rewritten_files'],
              'rewritten_paths': done['rewritten_paths'], 'projects': rows, 'frames_with_image': frames,
              'frames_with_image_at_source': at_source, 'vega_reader': vega, 'mismatches': mismatches,
              'all_equal': not mismatches, 'links_outside': outside, 'links_inside': not outside,
              'text_files_naming_sources_after': sources_after, 'text_files_naming_drive_after': drive_after}
    (into / RESTORE_RESULT_NAME).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for line in mismatches:
        print(f'finding: {line}')
    for rel in outside[:20]:
        print(f'finding: link leads out of the restored copy: {escape_text(rel)}')
    print(f'VEGA\'s project reader opened {vega["opened"]} restored project(s); {drive_after} record file(s) still '
          f'name something else under {VICARIUS_DRIVE} that the backup does not hold (models, settings, sources).')
    ok = not mismatches and not outside
    print('restore check: every count read back equal, every frame image found, every link inside' if ok else
          f'restore check: {len(mismatches)} finding(s), {len(outside)} link(s) outside')
    return EXIT_OK if ok else EXIT_FINDINGS


# ---------------------------------------------------------------- command line
def default_projects_dir() -> Path:
    """paths.projects_dir of config/pipeline.yaml (read by run_snapshots_home's reader), else <module>/inprocess."""
    try:
        import run_snapshots_home as home
        settings = home.settings_file()
        value = home._path_setting(home._read_settings(settings), 'projects_dir', settings)
        if value:
            return Path(value)
    except Exception:  # noqa: BLE001 - an unreadable setting falls back to the folder init_run.py uses
        pass
    return MODULE_ROOT / 'inprocess'


def places_from(args) -> Places:
    """Build the project places from the command line and the code's defaults."""
    projects = Path(args.projects_dir) if args.projects_dir else default_projects_dir()
    archive = Path(args.archive_dir) if args.archive_dir else projects.parent / ARCHIVE_NAME
    standalone = Path(args.standalone_dir) if args.standalone_dir else Path(
        os.environ.get(STANDALONE_ENV) or MODULE_ROOT / 'inprocess' / '_standalone')
    former = [Path(p) for p in args.former_dir] if args.former_dir is not None else list(FORMER_PROJECTS_DIRS)
    return Places(projects, archive, standalone, former)


def _margin(text: str) -> float:
    """argparse type: a margin in GiB, MIN_MARGIN_GIB or more."""
    value = float(text)
    if not value >= MIN_MARGIN_GIB:
        raise argparse.ArgumentTypeError(f'the margin must be {MIN_MARGIN_GIB} GiB or more, so the disk never fills')
    return value


def _count(low: int):
    """argparse type factory: a whole number from low up."""
    def parse(text: str) -> int:
        value = int(text)
        if value < low:
            raise argparse.ArgumentTypeError(f'must be {low} or more')
        return value
    return parse


def _rounds(text: str) -> int:
    """argparse type: a round count from 1 to MAX_ROUNDS_LIMIT."""
    value = int(text)
    if not 1 <= value <= MAX_ROUNDS_LIMIT:
        raise argparse.ArgumentTypeError(f'rounds must be 1 to {MAX_ROUNDS_LIMIT}')
    return value


def build_parser() -> argparse.ArgumentParser:
    """The command line: backup (default), verify, restore, restore-check, clean-partial, prune."""
    parser = argparse.ArgumentParser(prog='independent_backup.py', description=__doc__.split('\n\n')[1],
                                     allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('backup', allow_abbrev=False, help='copy the annotation projects to another device (dry run without --run)')
    b.add_argument('--run', action='store_true', help='write the backup; without it nothing is written')
    b.add_argument('--target', help='the backup folder; without it, location reef_point_seg/independent_backup')
    b.add_argument('--images', default=IMAGES_ALL, choices=(IMAGES_LIVE, IMAGES_ALL, IMAGES_NONE),
                   help='image copies (raw folders) of every project (all, the default), of live projects only, or none')
    b.add_argument('--project', action='append', help='only this project folder (repeatable); shared stores still come')
    b.add_argument('--projects-dir')
    b.add_argument('--archive-dir')
    b.add_argument('--standalone-dir')
    b.add_argument('--former-dir', action='append')
    b.add_argument('--external-root', action='append')
    b.add_argument('--margin-gib', type=_margin, default=DEFAULT_MARGIN_GIB,
                   help=f'free space kept on the target disk, in GiB ({MIN_MARGIN_GIB} or more)')
    b.add_argument('--max-rounds', type=_rounds, default=DEFAULT_MAX_ROUNDS)
    v = sub.add_parser('verify', help='recheck one backup')
    v.add_argument('backup')
    r = sub.add_parser('restore-check', help='restore one backup into a new folder, open it with VEGA and read its counts back')
    r.add_argument('backup')
    r.add_argument('--into', required=True)
    r.add_argument('--expect')
    rs = sub.add_parser('restore', help='restore one backup into a new folder, its records naming the restored folders')
    rs.add_argument('backup')
    rs.add_argument('--into', required=True)
    c = sub.add_parser('clean-partial', allow_abbrev=False, help='list, and with --run remove, unfinished copies this tool left')
    c.add_argument('--target')
    c.add_argument('--run', action='store_true')
    sub.add_parser('status', help='print the status of the last real run, marking a stopped run stale')
    pr = sub.add_parser('prune', allow_abbrev=False, help='list, with paths and sizes, the backups that may be removed, and save the list')
    pr.add_argument('--target')
    pr.add_argument('--keep-newest', type=_count(1), default=int(os.environ.get(KEEP_NEWEST_ENV) or KEEP_NEWEST))
    pr.add_argument('--keep-months', type=_count(0), default=int(os.environ.get(KEEP_MONTHS_ENV) or KEEP_MONTHS))
    rm = sub.add_parser('remove', allow_abbrev=False,
                        help='remove backups named on a removal list that prune saved (each list serves one run)')
    rm.add_argument('--list', required=True, help='the removal list prune saved')
    rm.add_argument('backups', nargs='+', help='exact backup paths from that list')
    return parser


def main(argv=None) -> int:
    """Run one command; return the exit code (0 done, 1 findings, 2 refused or failed)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith('-') and argv[0] not in ('-h', '--help'):
        argv = ['backup', *argv]
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        if exc.code and argv[0] == 'backup' and '--run' in argv:
            write_status('refused', EXIT_REFUSED, 'the command line was refused: ' + ' '.join(argv[1:]),
                         now_ast().strftime(TEXT_TIME), target_in_argv(argv))
        raise
    handlers = {'backup': run_backup_with_status, 'verify': run_verify, 'restore-check': run_restore_check,
                'restore': run_restore, 'clean-partial': run_clean_partial, 'prune': run_prune, 'remove': run_remove_with_status,
                'status': run_status}
    try:
        return handlers[args.command](args)
    except Refused as exc:
        print(f'Refused: {exc}', file=sys.stderr)
        return EXIT_REFUSED
    except (BackupError, OSError) as exc:
        print(f'Failed: {exc}', file=sys.stderr)
        return EXIT_REFUSED


if __name__ == '__main__':
    sys.exit(main())
