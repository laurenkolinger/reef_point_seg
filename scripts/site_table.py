#!/usr/bin/env python3
"""site_table.py: the TCRMP site package, read for VEGA from its releases only.

Module:  reef_point_seg / site_table
Purpose: Read a release of the TCRMP site package (TCRMP_site_metadata: sites,
         stations, bleaching thresholds and every old code of each site) with
         the package's own reader, and resolve the site code an image name
         carries to the site it means, aliases first: MSR in a name is read as
         MRS, Meri Shoal. Only a release is read: a zip whose sha256 is a row
         of the release list (RELEASES.csv) as committed on the main line of
         the package's clone of record; the working file is never read.
         A package folder is refused before any of its code runs, because a
         working folder moves on, and a freeze that read one could never be
         verified again. VEGA's code holds no copy of the tables; a freeze
         keeps the release zip and the reader it read (keep), so its check
         needs nothing outside the freeze (load_kept).
Inputs:  The release: VEGA_SITE_METADATA when set, else paths.site_metadata of
         config/pipeline.yaml, else the newest release of the release list,
         built by the package's own zip command (python -m
         tcrmp_site_metadata zip, from the release's tag) into
         <VEGA's data folder>/site_table_releases/ when that folder does not
         already hold it. The clone of record is <paths.vicarius_root>/
         modules/tcrmp_site_metadata/github_repo. The reader is
         tcrmp_site_metadata/reader.py at the release's tag (v<version>).
Outputs: A SiteTable (load, load_kept), the kept copies (keep), sentences
         (SiteTableError). Only the default release and the kept copies are
         ever written; nothing is written into the clone of record.

Example:
    table = load()
    table.resolve('MSR')     # 'MRS'
    table.named('CRB')       # 'CRB (Coral Bay)'
"""

import csv
import hashlib
import io
import os
import re
import stat
import subprocess
import sys
import tempfile
import types
import zipfile
from pathlib import Path

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import run_snapshots_home as RSH  # noqa: E402

ENV_KEY = 'VEGA_SITE_METADATA'
SETTING_KEY = 'site_metadata'
PACKAGE_MODULE = 'tcrmp_site_metadata'
PACKAGE_CLONE = 'github_repo'
READER_PATH = 'tcrmp_site_metadata/reader.py'
READER_MODULE = 'tcrmp_site_metadata_reader_for_vega'
ZIP_ROOT = 'TCRMP_site_metadata'
# The files the package's reader reads from a release.
TABLE_FILES = ('VERSION', 'sites.csv', 'stations.csv', 'bleaching_thresholds.csv', 'code_aliases.csv')
FORM_ZIP = 'release zip'
FORM_FOLDER = 'folder'  # what a schema 3 freeze may record; never read now
RELEASES_FILE = 'RELEASES.csv'
LEDGER_COLUMNS = ('version', 'zip_file', 'zip_sha256')
TAG_PREFIX = 'v'
DEFAULT_FOLDER = 'site_table_releases'   # under VEGA's data folder (run_snapshots_home.release_home)
KEPT_FOLDER = 'site_tables'              # beside a freeze file
READER_SUFFIX = '.reader.py'
GIT = '/usr/bin/git'
MAIN_LINE = 'refs/heads/main'
COMMIT_RE = re.compile(r'^[0-9a-f]{40}$')
PACKAGE_SECONDS = 300
# A release is about 210 KB; anything larger than these is no release.
MAX_ZIP_BYTES = 16 * 1024 * 1024
MAX_ZIP_MEMBER_BYTES = 64 * 1024 * 1024
VERSION_RE = re.compile(r'^\d+\.\d+\.\d+$')
SHA_RE = re.compile(r'^[0-9a-f]{64}$')
ZIP_FILE_RE = re.compile(r'^[A-Za-z0-9._-]+\.zip$')
# A site code and a T number at the end of an image name's stem, as TCRMP names carry them.
CODE_IN_NAME_RE = re.compile(r'_([A-Za-z0-9]{2,5})_T\d+$')
READ_ONLY = stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH
TABLE_WORDS = 'the TCRMP site table'
TABLE_START = 'The TCRMP site table'
NAME_A_RELEASE = ("Name a release zip that the list holds, or leave the site table setting blank for the newest "
                  "release.")
_CACHE = {}


class SiteTableError(ValueError):
    """The site table cannot be found or read, or a code means no site or several; one sentence."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------- where it is
def platform_tree(settings_path=None):
    """The VICARIUS platform tree the settings name (paths.vicarius_root). Raises SiteTableError."""
    try:
        root = RSH.path_setting('vicarius_root', settings_path)
    except RSH.HomeError as e:
        raise SiteTableError(f"The platform tree cannot be read from the settings: {e}.") from e
    if not root:
        raise SiteTableError("The settings name no platform tree (paths.vicarius_root is blank), so "
                             f"{TABLE_WORDS} cannot be found.")
    return Path(root)


def clone_of_record(settings_path=None):
    """The package's clone of record: <platform tree>/modules/tcrmp_site_metadata/github_repo."""
    return platform_tree(settings_path) / 'modules' / PACKAGE_MODULE / PACKAGE_CLONE


def named_source(settings_path=None):
    """The release VEGA is told to read: VEGA_SITE_METADATA, else paths.site_metadata, else None.

    Raises SiteTableError when a value given is not an absolute path.
    """
    named = os.environ.get(ENV_KEY, '').strip()
    if named:
        if not os.path.isabs(named):
            raise SiteTableError(f"{ENV_KEY} names {named!r}, which is not a full path, so {TABLE_WORDS} "
                                 "cannot be found.")
        return Path(os.path.normpath(named))
    try:
        return RSH.path_setting(SETTING_KEY, settings_path) or None
    except RSH.HomeError as e:
        raise SiteTableError(f"The site table setting cannot be read: {e}.") from e


def _git(clone, args, what, where):
    """The output bytes of one read-only git command in the clone, without git locks.

    Raises SiteTableError, saying what could not be read from where, when git fails or gives nothing.
    """
    try:
        done = subprocess.run([GIT, '-C', str(clone), *args], capture_output=True,
                              env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'), stdin=subprocess.DEVNULL,
                              timeout=PACKAGE_SECONDS, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SiteTableError(f"{what} cannot be read from {where} ({e}).") from e
    if done.returncode != 0 or not isinstance(done.stdout, bytes) or not done.stdout:
        err = done.stderr if isinstance(done.stderr, bytes) else str(done.stderr or '').encode()
        words = err.decode('utf-8', 'replace').strip().splitlines()
        raise SiteTableError(f"{what} cannot be read from {where} ({words[-1] if words else 'git gave nothing back'}).")
    return done.stdout


def _refuse_repeats(rows, path):
    """Raise SiteTableError naming both rows when a version, zip file or zip hash appears twice."""
    seen = {}
    for n, r in enumerate(rows, start=2):
        for column in LEDGER_COLUMNS:
            first = seen.setdefault((column, r[column]), n)
            if first != n:
                what = f"version {r[column]}" if column == 'version' else f"the {column} of row {first}"
                raise SiteTableError(f"Row {n} of the release list {path} repeats {what}"
                                     + (f" of row {first}" if column == 'version' else '')
                                     + ", so no release can be told apart and none was read.")


def release_list(clone):
    """(rows, commit): the release list (RELEASES.csv) as committed on the main line of the clone.

    rows are dicts with version, zip_file and zip_sha256, oldest first; commit is the main
    line's commit the list was read at. The working file is never read, so a row nobody
    committed is no release. Raises SiteTableError when the list is missing or a row is
    not a release.
    """
    path = Path(clone) / RELEASES_FILE
    if not Path(clone).is_dir():
        raise SiteTableError(f"The release list {path} of {TABLE_WORDS} is missing, so no release can be "
                             "told from another file.")
    where = f"the main line of {clone}"
    commit = _git(clone, ['rev-parse', '--verify', '--quiet', MAIN_LINE + '^{commit}'],
                  f"The release list {path} of {TABLE_WORDS}", where).decode('ascii', 'replace').strip()
    if not COMMIT_RE.match(commit):
        raise SiteTableError(f"The main line of {clone} names no commit ({commit[:60]!r}), so the release list "
                             f"of {TABLE_WORDS} cannot be read.")
    data = _git(clone, ['show', f"{commit}:{RELEASES_FILE}"], f"The release list {path} of {TABLE_WORDS}",
                f"commit {commit[:12]} of {where}")
    try:
        rows = list(csv.DictReader(io.StringIO(data.decode('utf-8'))))
    except (UnicodeDecodeError, csv.Error) as e:
        raise SiteTableError(f"The release list {path} of {TABLE_WORDS} cannot be read ({e}).") from e
    for n, r in enumerate(rows, start=2):
        if not (VERSION_RE.match(r.get('version') or '') and ZIP_FILE_RE.match(r.get('zip_file') or '')
                and SHA_RE.match(r.get('zip_sha256') or '')):
            raise SiteTableError(f"Row {n} of the release list {path} is not a release (version, zip_file and "
                                 "zip_sha256 must each be filled in), so no release can be read.")
    _refuse_repeats(rows, path)
    if not rows:
        raise SiteTableError(f"The release list {path} of {TABLE_WORDS} names no release.")
    return rows, commit


def newest(rows):
    """The row of the highest version."""
    return max(rows, key=lambda r: tuple(int(p) for p in r['version'].split('.')))


# ---------------------------------------------------------------- reading
def _read_once(path, what):
    """The file's bytes, read once and capped at MAX_ZIP_BYTES. Raises SiteTableError."""
    try:
        with open(path, 'rb') as fh:
            data = fh.read(MAX_ZIP_BYTES + 1)
    except FileNotFoundError as e:
        raise SiteTableError(f"{what} {path} is missing, so no site code can be read.") from e
    except OSError as e:
        raise SiteTableError(f"{what} {path} cannot be read ({e}).") from e
    if len(data) > MAX_ZIP_BYTES:
        raise SiteTableError(f"{path} is more than {MAX_ZIP_BYTES:,} bytes, larger than a release of "
                             f"{TABLE_WORDS}, so it was not read.")
    return data


def _git_reader(clone, version):
    """The bytes of the package's reader at the release's tag in the clone. Raises SiteTableError."""
    tag = TAG_PREFIX + version
    return _git(clone, ['show', f"{tag}:{READER_PATH}"], f"The reader of {TABLE_WORDS} release {version}",
                f"tag {tag} in {clone}")


def _members(data, label):
    """{table file: bytes} of a release zip held in memory. Raises SiteTableError."""
    out = {}
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in TABLE_FILES:
                member = f"{ZIP_ROOT}/{name}"
                try:
                    info = z.getinfo(member)
                except KeyError as e:
                    raise SiteTableError(f"{label} holds no {member}, so it is not a release of "
                                         f"{TABLE_WORDS}.") from e
                if info.file_size > MAX_ZIP_MEMBER_BYTES:
                    raise SiteTableError(f"{member} in {label} is {info.file_size:,} bytes, more than a site table "
                                         "holds, so it was not read.")
                out[name] = z.read(member)
    except zipfile.BadZipFile as e:
        raise SiteTableError(f"{label} cannot be read as a release of {TABLE_WORDS} ({e}).") from e
    return out


def _reader_module(code, digest, label):
    """The reader module made from its bytes; registered by name, as its dataclasses need."""
    name = f"{READER_MODULE}_{digest[:12]}"
    if name in sys.modules:
        return sys.modules[name]
    module = types.ModuleType(name)
    module.__file__ = label
    sys.modules[name] = module
    try:
        exec(compile(code, label, 'exec'), module.__dict__)  # noqa: S102 - the package's own reader, hash checked
    except Exception as e:  # noqa: BLE001 - any failure to load is reported in words
        sys.modules.pop(name, None)
        raise SiteTableError(f"The reader of {TABLE_WORDS} ({label}) cannot be loaded ({e}).") from e
    return module


class SiteTable:
    """One release of the TCRMP site package, read.

    Attributes:
        source: the zip read. form: 'release zip'. version, sha256, zip_file:
        the release and its row of the release list (release_list names the
        list, release_list_commit the main line's commit it was read at).
        reader: where the reader came from; reader_sha256 its hash.
        zip_bytes, reader_bytes: what was read, for keep.
    """

    def __init__(self, source, row, release_list_path, zip_bytes, reader_bytes, reader_label, list_commit=''):
        self.source, self.form = str(source), FORM_ZIP
        self.version, self.sha256, self.zip_file = row['version'], row['zip_sha256'], row['zip_file']
        self.release_list, self.release_list_commit = str(release_list_path), list_commit
        self.zip_bytes, self.reader_bytes = zip_bytes, reader_bytes
        self.reader, self.reader_sha256 = reader_label, _sha(reader_bytes)
        reader = _reader_module(reader_bytes, self.reader_sha256, reader_label)
        self._error = reader.ReferenceDataError
        tables = _members(zip_bytes, self.source)
        try:
            with tempfile.TemporaryDirectory(prefix='vega_site_table_') as tmp:
                for name, data in tables.items():
                    Path(tmp, name).write_bytes(data)
                self._ref = reader.load(Path(tmp))
        except reader.ReferenceDataError as e:
            raise SiteTableError(f"{TABLE_START} release {self.version} ({self.source}) does not hold together "
                                 f"({e}).") from e

    def record(self):
        """What a freeze keeps of the table: the release, its row of the list, and the reader."""
        return {'source': self.source, 'form': self.form, 'version': self.version, 'sha256': self.sha256,
                'zip_file': self.zip_file, 'release_list': self.release_list,
                'release_list_commit': self.release_list_commit, 'reader': self.reader,
                'reader_sha256': self.reader_sha256}

    def resolve(self, code):
        """The site code a code means: a site code itself, else through its station or an alias.

        Raises SiteTableError naming the code when it means no site or several.
        """
        try:
            return self._ref.resolve_site(code)
        except self._error as e:
            raise SiteTableError(f"{code}: {e}") from e

    def name(self, site):
        """The site's name, or '' for a code that is not a site code."""
        row = self._ref.sites.get(site)
        return row.site_name if row else ''

    def named(self, site):
        """'CRB (Coral Bay)' for a site code, the code alone when the table has no such site."""
        name = self.name(site)
        return f"{site} ({name})" if name else site


def _table(source, row, list_path, zip_bytes, reader_bytes, reader_label, list_commit=''):
    """A SiteTable, read once per file, release, reader and commit of the release list."""
    key = (str(source), row['zip_sha256'], _sha(reader_bytes), reader_label, list_commit)
    if key not in _CACHE:
        _CACHE[key] = SiteTable(source, row, list_path, zip_bytes, reader_bytes, reader_label, list_commit)
    return _CACHE[key]


# ---------------------------------------------------------------- the default
def _run_package(clone, args):
    """Run one command of the package in its clone, writing no bytecode there. Raises SiteTableError."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', GIT_OPTIONAL_LOCKS='0')
    try:
        done = subprocess.run([sys.executable, '-B', '-m', PACKAGE_MODULE, *args], cwd=clone, env=env,
                              capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=PACKAGE_SECONDS,
                              check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SiteTableError(f"The package's own zip command could not run in {clone} ({e}).") from e
    if done.returncode != 0:
        words = (done.stderr or done.stdout or '').strip().splitlines()
        raise SiteTableError(f"The package's own zip command refused in {clone}: "
                             f"{words[-1] if words else 'it gave no reason'}")


def _link_once(target, data):
    """Write data to target, whole then linked into place, read only; never over another file.

    Returns True when this call wrote it. Raises FileExistsError when another file holds the name.
    """
    fd, tmp = tempfile.mkstemp(prefix='.' + target.name + '.', suffix='.part', dir=target.parent)
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp, READ_ONLY)
        os.link(tmp, target)
    finally:
        os.unlink(tmp)
    return True


def _default_release(clone, rows, settings_path):
    """(path, bytes) of the newest release, built by the package into VEGA's data folder when absent."""
    row = newest(rows)
    try:
        folder = Path(RSH.release_home(settings_path)) / DEFAULT_FOLDER
    except RSH.HomeError as e:
        raise SiteTableError(f"VEGA's data folder, where the newest release of {TABLE_WORDS} is kept, cannot be "
                             f"read ({e}).") from e
    target = folder / row['zip_file']
    if not os.path.lexists(target):
        try:
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='.build-', dir=folder) as tmp:
                _run_package(clone, ['zip', '--version', row['version'], '--out', tmp])
                built = _read_once(Path(tmp) / row['zip_file'], 'The release the package built')
                if _sha(built) != row['zip_sha256']:
                    raise SiteTableError(f"The package built release {row['version']} with the sha256 "
                                         f"{_sha(built)}, not the {row['zip_sha256']} its release list records, so "
                                         "it was not kept.")
                try:
                    _link_once(target, built)
                except FileExistsError:
                    pass  # another freeze built it at the same moment; it is checked below like any file there
        except OSError as e:
            raise SiteTableError(f"The newest release of {TABLE_WORDS} cannot be kept in {folder} ({e}).") from e
    data = _read_once(target, f"{TABLE_START} release")
    if _sha(data) != row['zip_sha256']:
        raise SiteTableError(f"The file {target} is not the release {row['version']} of {TABLE_WORDS} it is named "
                             f"for: its sha256 is {_sha(data)}, and the release list records {row['zip_sha256']}. "
                             "It was left as it is and nothing was read; once it is moved aside, the newest "
                             "release is built there again.")
    return target, data


def load(source=None, settings_path=None):
    """Read a release of the site package: source, else named_source(), else the newest release.

    Raises SiteTableError, naming the file, for a folder (before anything in it is read), a missing
    file, a file the release list does not hold, and a release that cannot be read.
    """
    named = Path(source) if source else named_source(settings_path)
    if named is not None and named.is_dir():
        raise SiteTableError(f"{named} is a folder: {TABLE_WORDS} is read only from a release zip that the "
                             f"package's release list ({RELEASES_FILE}) holds, because a folder moves on and a "
                             f"freeze made from it could not be verified again. {NAME_A_RELEASE}")
    clone = clone_of_record(settings_path)
    rows, commit = release_list(clone)
    list_path = clone / RELEASES_FILE
    if named is not None:
        path, data = named, _read_once(named, f"{TABLE_START} release")
    else:
        path, data = _default_release(clone, rows, settings_path)
    digest = _sha(data)
    row = next((r for r in rows if r['zip_sha256'] == digest), None)
    if row is None:
        raise SiteTableError(f"The file {path} is not a release of {TABLE_WORDS}: its sha256 {digest} is in no row "
                             f"of the release list {list_path} as committed on the main line (commit {commit[:12]}); "
                             f"a row not committed there does not count. {NAME_A_RELEASE}")
    reader_bytes = _git_reader(clone, row['version'])
    label = f"{READER_PATH} at tag {TAG_PREFIX}{row['version']} of {clone}"
    return _table(path, row, list_path, data, reader_bytes, label, commit)


# ---------------------------------------------------------------- kept copies
def kept_names(table):
    """{'zip': ..., 'reader': ...}: where keep puts the copies, relative to a freeze's folder."""
    stem = table.zip_file[:-len('.zip')]
    return {'zip': f"{KEPT_FOLDER}/{table.zip_file}", 'reader': f"{KEPT_FOLDER}/{stem}{READER_SUFFIX}"}


def _keep_one(target, data, digest, what, version, made):
    """Keep one copy at target, read only, or reuse an equal one; append to made what this call wrote.

    Raises SiteTableError when the name is held by other bytes (that file is left) or cannot be written.
    """
    try:
        target.parent.mkdir(exist_ok=True)
        if not os.path.lexists(target):
            try:
                _link_once(target, data)
                made.append(str(target))
                return
            except FileExistsError:
                pass  # written by another freeze a moment ago; compared below
        if _sha(Path(target).read_bytes()) != digest:
            raise SiteTableError(f"{target} holds other bytes than the {what} of {TABLE_WORDS} release {version} "
                                 "it is named for, so it was left as it is.")
    except OSError as e:
        raise SiteTableError(f"The copy of {TABLE_WORDS} cannot be kept at {target} ({e}).") from e


def take_back(paths):
    """Remove kept copies this run wrote (read only as written), when what kept them is refused."""
    for p in paths:
        os.chmod(p, READ_ONLY | stat.S_IWUSR)
        os.unlink(p)


def keep(table, folder):
    """Write read-only copies of the release zip and its reader under folder/site_tables/.

    The caller holds the freeze folder's lock. Returns (kept_names(table), [paths this call
    wrote]). An equal copy already there is reused. Raises SiteTableError when a file of
    that name holds other bytes: that file is left, and the copy this call wrote is taken back.
    """
    kept, made = kept_names(table), []
    try:
        for key, data, digest, what in (('zip', table.zip_bytes, table.sha256, 'zip'),
                                        ('reader', table.reader_bytes, table.reader_sha256, 'reader')):
            _keep_one(Path(folder) / kept[key], data, digest, what, table.version, made)
    except SiteTableError:
        take_back(made)
        raise
    return kept, made


def _kept_path(folder, rel):
    """The kept file a record names, only directly under folder/site_tables/; else None."""
    parts = (rel or '').split('/')
    if len(parts) != 2 or parts[0] != KEPT_FOLDER or not parts[1] or parts[1].startswith('.'):
        return None
    return Path(folder) / KEPT_FOLDER / parts[1]


def load_kept(record, folder, run_reader=True):
    """(SiteTable, []) read from the copies kept beside a freeze, or (None, [problems]).

    Both hashes are checked against the record before the reader runs. With run_reader
    False only the hashes are checked and no byte of the kept reader runs: (None, problems).
    """
    kept = record.get('kept') or {}
    found, problems = {}, []
    for key, digest_key, what in (('zip', 'sha256', 'release zip'), ('reader', 'reader_sha256', 'reader')):
        path = _kept_path(folder, kept.get(key))
        if path is None:
            problems.append(f"The freeze names no {what} of {TABLE_WORDS} kept beside it ({kept.get(key)!r}).")
            continue
        try:
            data = _read_once(path, f"The {what} of {TABLE_WORDS} kept with the freeze,")
        except SiteTableError as e:
            problems.append(str(e))
            continue
        if _sha(data) != record.get(digest_key):
            problems.append(f"The {what} of {TABLE_WORDS} kept with the freeze, {path}, is not the one it recorded "
                            f"(release {record.get('version')}, sha256 {record.get(digest_key)}); the file now has "
                            f"{_sha(data)}" + (", so it was not run." if key == 'reader' else "."))
            continue
        found[key] = data
    if problems or not run_reader:
        return None, problems
    row = {'version': record.get('version'), 'zip_sha256': record.get('sha256'), 'zip_file': record.get('zip_file')}
    try:
        return _table(_kept_path(folder, kept['zip']), row, record.get('release_list', ''), found['zip'],
                      found['reader'], str(_kept_path(folder, kept['reader'])),
                      record.get('release_list_commit', '')), []
    except SiteTableError as e:
        return None, [str(e)]


def verify_record(record, folder, run_reader=True):
    """(problems, SiteTable or None) for the site table a freeze in folder records.

    A freeze that keeps its release is read from the kept copies; with run_reader False
    their hashes alone are checked and the kept reader never runs. An older freeze
    (schema 3) is checked as it was made: one made from a package folder cannot be
    re-verified against a release and is said to be so; one made from a release zip
    is checked against that zip where it was.
    """
    if not record:
        return ["The freeze names no site table."], None
    if record.get('kept'):
        table, problems = load_kept(record, folder, run_reader)
        return problems, table
    source, version = record.get('source'), record.get('version')
    if record.get('form') == FORM_FOLDER:
        return [f"This freeze was made from the package folder {source} (version {version}), not from a release "
                f"of {TABLE_WORDS}, so its site table cannot be re-verified against a release; a freeze made again "
                "from a release can be."], None
    try:
        data = _read_once(source, f"{TABLE_START} release")
    except SiteTableError:
        return [f"The site table {source} (version {version}) the freeze names is missing."], None
    if _sha(data) != record.get('sha256'):
        return [f"The site table {source} changed since the freeze: it recorded version {version} with sha256 "
                f"{record.get('sha256')}, and the file now has {_sha(data)}."], None
    return [], None


def code_in_name(name):
    """The site code an image name carries before its T number, or None."""
    m = CODE_IN_NAME_RE.search(os.path.splitext(os.path.basename(name))[0])
    return m.group(1) if m else None
