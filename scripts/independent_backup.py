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
or rewritten; a SQLite database is copied through SQLite's backup API on a
mode=ro connection. Because a person may be saving in an annotator while the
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
project's own copy first; LINKS.tsv keeps the old link text and the choice. So no link in a backup leads to a
live file. Text inside record files (for example image_path_abs in
segmentations.json) keeps its bytes; restore-check counts the files that name
the live folders, and scripts/rewrite_project_paths.py rewrites them for a
project opened in another place.

Repeat runs. A file whose source path, size, modification time and SHA-256
equal the newest finished backup in the same target is a hard link to it, so
a second backup costs only what changed.

The target. Default /home/bizon/vicarius_backups/vega (VEGA_INDEPENDENT_BACKUP_DIR
overrides it; module.yaml declares it as the location
reef_point_seg/independent_backup). The home folder's mirror, made weekly by
tools/maintenance/machine_backup.py, carries it to a third device. Refused, before
anything is written: a target on the same device as any project (device ids
read at run time), a target inside a project place, inside the machine backup
folder (machine_backup.py owns it) or whose new folders would sit in a drive
top, the root or the home folder itself, and a target without room for the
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
restore-check BACKUP --into DIR [--expect JSON]
               Verifies the backup, restores it into DIR (new or empty), reads
               the counts of every project back with the module's own readers
               (check_project_integrity.py) and compares them with the counts
               recorded at backup time and, when given, an expected-counts file
               ({"<project or backup prefix>": {"<count>": n}}). Writes
               DIR/RESTORE_CHECK.json.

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
import re
import sqlite3
import stat
import subprocess
import sys
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Optional

sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPTS_DIR.parent
MODULE_ROOT = REPO_DIR.parent
sys.path.insert(0, str(SCRIPTS_DIR))

TOOL_VERSION = '1.0.0'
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
SQLITE_TIMEOUT_S = 5.0
SQLITE_STEP_SLEEP_S = 0.05
SQLITE_BUSY, SQLITE_LOCKED = 5, 6  # result codes of sqlite3_backup_step
RETRY_WAIT_S = 2.0

GIB = 1 << 30
DEFAULT_MARGIN_GIB = 10
MARGIN_BYTES = DEFAULT_MARGIN_GIB * GIB
DEFAULT_MAX_ROUNDS = 3
MAX_ROUNDS_LIMIT = 10
CHUNK = 1 << 20
LOCK_NAME = '.independent_backup.lock'

SUMS_NAME, SOURCES_NAME, LINKS_NAME, META_NAME, LOG_NAME = (
    'SHA256SUMS', 'SOURCES.tsv', 'LINKS.tsv', 'BACKUP.json', 'backup.log')
RESTORE_RESULT_NAME = 'RESTORE_CHECK.json'
UNLISTED_NAMES = frozenset({SUMS_NAME, LOG_NAME})
SOURCES_HEADER = ('backup_path', 'source_path', 'kind', 'size', 'mtime_ns', 'mtime_ast', 'sha256', 'how')
LINKS_HEADER = ('backup_path', 'source_path', 'link_text', 'resolved_target', 'status', 'written_as', 'reason')
COUNT_KEYS = ('segmentation_files', 'frame_records', 'exported', 'reviewed', 'accepted_outlines',
              'accepted_outlines_on_exported', 'accepted_frames', 'accepted_frames_with_image', 'label_files',
              'label_lines', 'image_links', 'image_links_resolving_inside', 'raw_images', 'class_map_sha256')
KIND_ORDER = (KIND_LIVE, KIND_STANDALONE, KIND_ARCHIVE, KIND_FORMER, KIND_SHARED)
TEXT_SCAN_SUFFIXES = ('.json', '.yaml', '.yml')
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


def _real_dirs(folder: Path) -> list:
    """The real (not linked) subfolders of folder, sorted by name."""
    return sorted((p for p in folder.iterdir() if p.is_dir() and not p.is_symlink()), key=lambda p: p.name)


def discover(places: Places, images: str) -> tuple[list, list]:
    """Find every project and shared store to copy in the code's places.

    Parameters: places, the folders; images, IMAGES_LIVE, IMAGES_ALL or IMAGES_NONE.
    Returns (roots, notes): CopyRoot list, and one sentence per place that does not exist.
    Raises Refused when the projects folder is missing.
    """
    if images not in (IMAGES_LIVE, IMAGES_ALL, IMAGES_NONE):
        raise Refused(f'--images must be live, all or none, got {images!r}.')
    if not places.projects_dir.is_dir():
        raise Refused(f'The projects folder {places.projects_dir} does not exist, so there is nothing to back up.')
    live_images = images in (IMAGES_LIVE, IMAGES_ALL)
    old_images = images == IMAGES_ALL
    roots, notes = [], []
    for child in _real_dirs(places.projects_dir):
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
            for child in _real_dirs(sdir):
                roots.append(CopyRoot(f'{prefix}/{child.name}', child, KIND_STANDALONE, live_images))
        else:
            notes.append(f'The Annotate Images sessions folder {sdir} does not exist; no sessions to copy.')
    if places.archive_dir is not None:
        if places.archive_dir.is_dir():
            for child in _real_dirs(places.archive_dir):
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
        for child in _real_dirs(fdir):
            if has_annotation_records(child):
                roots.append(CopyRoot(f'former/{fdir.name}/{child.name}', child, KIND_FORMER, old_images))
    return roots, notes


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

    @property
    def findings(self) -> list:
        """Sentences for what the backup cannot hold: links not copied and entries skipped."""
        out = [f'link {escape_text(li.rel)} is not copied: {li.decision.reason}'
               for li in self.links if li.decision.status in LINK_FINDINGS]
        return out + [f'{escape_text(rel)} is not copied: {why}' for rel, why in self.skipped]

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
                                   f'copy of the same image name at {chosen}', '', chosen)


# ---------------------------------------------------------------- target checks
def refused_parent(folder: Path) -> Optional[str]:
    """Return why folder may not be made (its parent is the root, a drive parent, a drive top or a home), or None."""
    parent = folder.parent
    if parent == Path('/') or parent in DRIVE_PARENTS or parent.parent in DRIVE_PARENTS:
        return f'its parent {parent} is the root, a drive parent or the top folder of a drive'
    if parent in (Path('/home'), Path(os.path.expanduser('~'))):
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
def finished_backups(target: Path) -> list:
    """The finished backup folders in target, oldest first."""
    if not target.is_dir():
        return []
    return sorted(p for p in target.iterdir() if p.is_dir() and not p.is_symlink()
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
    """The run log: each line timestamped, printed, and written to backup.log once the folder exists."""

    def __init__(self) -> None:
        self.handle = None

    def open(self, path: Path) -> None:
        """Start writing lines to path as well."""
        self.handle = open(path, 'a', encoding='utf-8', errors='backslashreplace')

    def line(self, text: str) -> None:
        """Print and record one line."""
        stamped = f'{now_ast().strftime(TEXT_TIME)}  {text}'
        print(stamped, flush=True)
        if self.handle:
            self.handle.write(stamped + '\n')
            self.handle.flush()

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


def _ro_uri(path) -> str:
    """A SQLite URI opening path read-only."""
    return 'file:' + urllib.parse.quote(os.fsencode(str(path))) + '?mode=ro'


def _give_up_when_busy(deadline: float):
    """A backup progress callback that stops a step loop still busy or locked after deadline.

    Python's Connection.backup retries a busy or locked step without end; this
    callback raises instead, which aborts the backup.
    """
    def progress(status, remaining, total):
        if status in (SQLITE_BUSY, SQLITE_LOCKED) and time.monotonic() > deadline:
            raise sqlite3.OperationalError('database is locked')
    return progress


def copy_sqlite(src, dest, rel: str, max_rounds: int) -> tuple:
    """Copy a SQLite database through the backup API on a read-only connection.

    Returns (size, mtime_ns, sha256 of the source bytes). Raises Refused when
    the database stays locked through max_rounds attempts.
    """
    st = os.stat(src, follow_symlinks=False)
    for attempt in range(1, max_rounds + 1):
        try:
            if os.path.lexists(dest):
                os.unlink(dest)
            source = sqlite3.connect(_ro_uri(src), uri=True, timeout=SQLITE_TIMEOUT_S)
            try:
                source.execute('select count(*) from sqlite_master').fetchone()  # fails fast when locked
                target = sqlite3.connect(dest)
                try:
                    source.backup(target, progress=_give_up_when_busy(time.monotonic() + SQLITE_TIMEOUT_S),
                                  sleep=SQLITE_STEP_SLEEP_S)
                finally:
                    target.close()
            finally:
                source.close()
            os.utime(dest, ns=(st.st_atime_ns, st.st_mtime_ns))
            return st.st_size, st.st_mtime_ns, hash_file(src)
        except sqlite3.OperationalError as exc:
            if 'locked' not in str(exc) and 'busy' not in str(exc):
                raise BackupError(f'the database {escape_text(rel)} cannot be copied: {exc}') from exc
            if attempt < max_rounds:
                time.sleep(RETRY_WAIT_S)
    raise Refused(f'The database {escape_text(rel)} stayed locked by another program through {max_rounds} '
                  'attempts; run the backup again when it is free.')


def sqlite_digest(path) -> str:
    """SHA-256 of a database's SQL dump, read through a read-only connection: its content, not its bytes."""
    con = sqlite3.connect(_ro_uri(path), uri=True, timeout=SQLITE_TIMEOUT_S)
    try:
        digest = hashlib.sha256()
        for line in con.iterdump():
            digest.update(line.encode('utf-8', 'surrogatepass') + b'\n')
        return digest.hexdigest()
    finally:
        con.close()


def place_file(item: FileItem, dest: Path, previous: Optional[Path], prev_rows: dict, max_rounds: int) -> None:
    """Copy one file into dest, or hard-link it to the previous backup when it is unchanged there."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dest):
        os.unlink(dest)
    if item.kind == 'sqlite':
        item.size, item.mtime_ns, item.sha256 = copy_sqlite(item.src, dest, item.rel, max_rounds)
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
        return sqlite_digest(item.src) != sqlite_digest(dest)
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
            log.line(f'{escape_text(item.rel)} changed during the copy and is copied again (round {round_number + 1}).')
            place_file(item, partial / item.rel, None, {}, max_rounds)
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
    """Bytes the run will write: every file not expected to be a hard link to the previous backup."""
    total = 0
    for item in plan.files:
        row = prev_rows.get(str(item.src))
        if not (row and item.kind == 'file' and row['size'] == str(item.size) and row['mtime_ns'] == str(item.mtime_ns)):
            total += item.size
    return total


def run_backup(args) -> int:
    """The backup command: plan, check, and with --run write, settle, record and seal one backup."""
    log = Log()
    places = places_from(args)
    roots, notes = discover(places, args.images)
    if args.project:
        roots = select_projects(roots, args.project)
    external_roots = [Path(p) for p in (args.external_root or [VICARIUS_DRIVE])]
    target = Path(args.target)
    existing = check_target(target, roots, places)
    log.line(f'independent backup {TOOL_VERSION}: {"writing" if args.run else "dry run, nothing is written"}; '
             f'target {target}')
    plan = build_plan(roots, external_roots)
    plan.notes = notes + plan.notes
    summarize(plan, log)
    previous, prev_rows = previous_sources(target)
    need = needed_bytes(plan, prev_rows)
    margin = int(args.margin_gib * GIB)
    check_room(existing, need, margin)
    log.line(f'room: {free_bytes(existing) / GIB:.1f} GiB free on the target disk, {need / GIB:.2f} GiB to write '
             f'(the rest hard-linked to {previous.name if previous else "nothing"}), margin {margin / GIB:.0f} GiB')
    if not args.run:
        log.line('dry run: add --run to write the backup.')
        return EXIT_OK
    target.mkdir(parents=True, exist_ok=True)
    lock = open(target / LOCK_NAME, 'a')
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise Refused(f'Another backup run holds {target / LOCK_NAME}; wait for it to finish.')
        return write_backup(plan, places, target, previous, prev_rows, args, log)
    finally:
        lock.close()
        log.close()


def write_backup(plan: Plan, places: Places, target: Path, previous, prev_rows, args, log: Log) -> int:
    """Write the planned backup into <stamp>.partial, settle it, record it, seal it and rename it."""
    started = now_ast()
    stamp = started.strftime(STAMP_FORMAT)
    final, partial = target / stamp, target / (stamp + PARTIAL_SUFFIX)
    if os.path.lexists(final) or os.path.lexists(partial):
        raise Refused(f'{final} already exists; run again in a second.')
    partial.mkdir()
    log.open(partial / LOG_NAME)
    log.line(f'writing {partial}')
    target_dev = device_of(partial)
    for root in plan.roots:
        if device_of(root.path) == target_dev:
            raise Refused(f'The new folder {partial} is on the same device (id {target_dev}) as the live project '
                          f'folder {root.path}; an independent backup needs another device. The .partial folder '
                          'holds only its log.')
    for rel in plan.dirs:
        (partial / rel).mkdir(parents=True, exist_ok=True)
    for item in plan.files:
        try:
            place_file(item, partial / item.rel, previous, prev_rows, args.max_rounds)
        except FileNotFoundError:
            plan.notes.append(f'{escape_text(item.rel)} vanished from the source before its copy.')
            log.line(f'note: {escape_text(item.rel)} vanished from the source before its copy.')
        except PermissionError as exc:
            plan.skipped.append((item.rel, f'it cannot be read ({exc.strerror})'))
    plan.files = [f for f in plan.files if f.how]
    write_links(plan, partial)
    again = settle(plan.files, partial, args.max_rounds, log)
    linked = sum(1 for f in plan.files if f.how == 'hard_link')
    log.line(f'copied {len(plan.files) - linked} file(s), hard-linked {linked}, copied again {again}')
    write_tsv(partial / SOURCES_NAME, SOURCES_HEADER,
              [(f.rel, str(f.src), f.kind, f.size, f.mtime_ns, ast_text(f.mtime_ns), f.sha256, f.how) for f in plan.files])
    write_tsv(partial / LINKS_NAME, LINKS_HEADER,
              [(li.rel, str(li.src), li.text, li.decision.resolved, li.decision.status, li.written_as, li.decision.reason)
               for li in plan.links])
    counts = {r.backup_prefix: project_counts(partial / r.backup_prefix, partial)
              for r in plan.roots if r.kind != KIND_SHARED}
    findings = plan.findings
    meta = {
        'tool': 'scripts/independent_backup.py', 'version': TOOL_VERSION, 'code': tool_commit(),
        'started': started.strftime(TEXT_TIME), 'finished': now_ast().strftime(TEXT_TIME),
        'places': {'projects_dir': str(places.projects_dir), 'archive_dir': str(places.archive_dir or ''),
                   'standalone_dir': str(places.standalone_dir or ''), 'former_dirs': [str(p) for p in places.former_dirs]},
        'images': args.images,
        'roots': [{**asdict(r), 'path': str(r.path)} for r in plan.roots],
        'source_devices': sorted({device_of(r.path) for r in plan.roots}),
        'target_device': device_of(partial),
        'totals': {'files': len(plan.files), 'bytes': plan.total_bytes, 'hard_linked': linked, 'copied_again': again,
                   'links': len(plan.links), 'previous_backup': previous.name if previous else ''},
        'counts': counts, 'findings': findings, 'notes': plan.notes,
        'exit': EXIT_FINDINGS if findings else EXIT_OK,
    }
    (partial / META_NAME).write_text(json.dumps(meta, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')
    listed = write_sums(partial)
    log.line(f'SHA256SUMS lists {listed} file(s); {len(findings)} finding(s)')
    for finding in findings:
        log.line(f'finding: {finding}')
    log.line(f'finished; the backup is {final}')
    log.close()
    make_read_only(partial)
    os.rename(partial, final)
    print(f'Backup written: {final}')
    return EXIT_FINDINGS if findings else EXIT_OK


# ---------------------------------------------------------------- verify
def require_backup(backup: Path) -> None:
    """Refuse a folder that is not a finished backup of this tool."""
    if backup.name.endswith(PARTIAL_SUFFIX):
        raise Refused(f'{backup} is an unfinished copy (.partial), not a backup.')
    if not (backup / META_NAME).is_file() or not (backup / SUMS_NAME).is_file():
        raise Refused(f'{backup} holds no {META_NAME} and {SUMS_NAME}, so it is not a backup of this tool.')


def verify_backup(backup: Path) -> list:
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
        elif hash_file(path) != digest:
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


def text_references(folder: Path, needles: list) -> int:
    """Count JSON and YAML files under folder whose text names one of needles (live folders)."""
    hits = 0
    encoded = [n.encode() for n in needles if n]
    for root, dirs, files in os.walk(folder, followlinks=False):
        for name in files:
            full = Path(root) / name
            if not name.endswith(TEXT_SCAN_SUFFIXES) or full.is_symlink() or full.stat().st_size > TEXT_SCAN_MAX_BYTES:
                continue
            data = full.read_bytes()
            hits += any(n in data for n in encoded)
    return hits


def run_restore_check(args) -> int:
    """The restore-check command: verify, restore into a new folder, read the counts back and compare."""
    backup, into = Path(args.backup), Path(args.into)
    findings = verify_backup(backup)
    if findings:
        for finding in findings:
            print(f'finding: {finding}')
        print('The backup does not verify, so it is not restored.')
        return EXIT_FINDINGS
    if is_inside(real_of(into), real_of(backup)):
        raise Refused(f'{into} is inside the backup; restore somewhere else.')
    if into.exists() and (not into.is_dir() or any(into.iterdir())):
        raise Refused(f'{into} is not a new or empty folder.')
    expect = {}
    if args.expect:
        try:
            expect = json.loads(Path(args.expect).read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            raise Refused(f'The expected counts file {args.expect} cannot be read: {exc}.') from exc
        if not isinstance(expect, dict) or not all(isinstance(v, dict) for v in expect.values()):
            raise Refused(f'The expected counts file {args.expect} must map a project to its counts.')
    meta = json.loads((backup / META_NAME).read_text(encoding='utf-8'))
    into.mkdir(parents=True, exist_ok=True)
    restored = restore_tree(backup, into)
    print(f'restored {restored} file(s) into {into}')
    rows, mismatches = {}, []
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
        rows[prefix] = {k: got[k] for k in COUNT_KEYS}
        print(f'{prefix}: frames {got["frame_records"]}, exported {got["exported"]}, accepted '
              f'{got["accepted_outlines_on_exported"]} on exported ({got["accepted_outlines"]} in all), '
              f'image links {got["image_links_resolving_inside"]}/{got["image_links"]} inside')
    outside = []
    real_into = Path(os.path.realpath(into))
    for path in into.rglob('*'):
        if path.is_symlink():
            try:
                if not is_inside(Path(os.path.realpath(path, strict=True)), real_into):
                    outside.append(str(path.relative_to(into)))
            except (OSError, RuntimeError):
                outside.append(str(path.relative_to(into)))
    places = meta.get('places', {})
    needles = [places.get('projects_dir', ''), places.get('archive_dir', ''), *places.get('former_dirs', [])]
    references = text_references(into, needles)
    result = {'backup': str(backup), 'restored_into': str(into), 'checked': now_ast().strftime(TEXT_TIME),
              'files_restored': restored, 'projects': rows, 'mismatches': mismatches,
              'all_equal': not mismatches, 'links_outside': outside, 'links_inside': not outside,
              'record_files_naming_live_folders': references}
    (into / RESTORE_RESULT_NAME).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    for line in mismatches:
        print(f'finding: {line}')
    for rel in outside[:20]:
        print(f'finding: link leads out of the restored copy: {escape_text(rel)}')
    print(f'{references} record file(s) name the live folders as text; scripts/rewrite_project_paths.py '
          'rewrites them for a project opened in another place.')
    ok = not mismatches and not outside
    print('restore check: every count read back equal and every link stays inside' if ok else
          f'restore check: {len(mismatches)} count difference(s), {len(outside)} link(s) outside')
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
    """argparse type: a margin in GiB, zero or more."""
    value = float(text)
    if not value >= 0:
        raise argparse.ArgumentTypeError('the margin must be zero or more GiB')
    return value


def _rounds(text: str) -> int:
    """argparse type: a round count from 1 to MAX_ROUNDS_LIMIT."""
    value = int(text)
    if not 1 <= value <= MAX_ROUNDS_LIMIT:
        raise argparse.ArgumentTypeError(f'rounds must be 1 to {MAX_ROUNDS_LIMIT}')
    return value


def build_parser() -> argparse.ArgumentParser:
    """The command line: backup (default), verify, restore-check."""
    parser = argparse.ArgumentParser(prog='independent_backup.py', description=__doc__.split('\n\n')[1])
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('backup', help='copy the annotation projects to another device (dry run without --run)')
    b.add_argument('--run', action='store_true', help='write the backup; without it nothing is written')
    b.add_argument('--target', default=os.environ.get(TARGET_ENV) or str(DEFAULT_TARGET))
    b.add_argument('--images', default=IMAGES_ALL, choices=(IMAGES_LIVE, IMAGES_ALL, IMAGES_NONE),
                   help='image copies (raw folders) of every project (all, the default), of live projects only, or none')
    b.add_argument('--project', action='append', help='only this project folder (repeatable); shared stores still come')
    b.add_argument('--projects-dir')
    b.add_argument('--archive-dir')
    b.add_argument('--standalone-dir')
    b.add_argument('--former-dir', action='append')
    b.add_argument('--external-root', action='append')
    b.add_argument('--margin-gib', type=_margin, default=DEFAULT_MARGIN_GIB)
    b.add_argument('--max-rounds', type=_rounds, default=DEFAULT_MAX_ROUNDS)
    v = sub.add_parser('verify', help='recheck one backup')
    v.add_argument('backup')
    r = sub.add_parser('restore-check', help='restore one backup into a new folder and read its counts back')
    r.add_argument('backup')
    r.add_argument('--into', required=True)
    r.add_argument('--expect')
    return parser


def main(argv=None) -> int:
    """Run one command; return the exit code (0 done, 1 findings, 2 refused or failed)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith('-') and argv[0] not in ('-h', '--help'):
        argv = ['backup', *argv]
    args = build_parser().parse_args(argv)
    handlers = {'backup': run_backup, 'verify': run_verify, 'restore-check': run_restore_check}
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
