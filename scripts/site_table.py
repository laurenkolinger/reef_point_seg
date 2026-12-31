#!/usr/bin/env python3
"""site_table.py: the TCRMP site package, read for VEGA.

Module:  reef_point_seg / site_table
Purpose: Find the TCRMP site package (TCRMP_site_metadata: sites, stations,
         bleaching thresholds and every old code of each site), read it with
         the package's own reader, and resolve the site code an image name
         carries to the site it means, aliases first: MSR in a name is read as
         MRS, Meri Shoal. VEGA keeps no copy of the tables; it records which
         table it read (its version and sha256) so a later check can tell the
         table is still the one.
Inputs:  The package: VEGA_SITE_METADATA when set, else paths.site_metadata of
         config/pipeline.yaml, else the package's clone of record in the
         platform tree (<paths.vicarius_root>/modules/tcrmp_site_metadata/
         github_repo). Either a release zip (TCRMP_site_metadata_v<x.y.z>.zip,
         as the temperature module pins one) or a package folder. The reader
         is the package's own tcrmp_site_metadata/reader.py: the folder's when
         it holds one, else the clone of record's.
Outputs: A SiteTable (load), sentences (SiteTableError), and the problems
         verify_record finds. Nothing is written; a zip is read into a
         temporary folder that is removed at once.

Example:
    table = load()
    table.resolve('MSR')     # 'MRS'
    table.named('CRB')       # 'CRB (Coral Bay)'
"""

import hashlib
import importlib.util
import os
import re
import sys
import tempfile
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
READER_PARTS = ('tcrmp_site_metadata', 'reader.py')
READER_MODULE = 'tcrmp_site_metadata_reader_for_vega'
ZIP_ROOT = 'TCRMP_site_metadata'
# The files the package's reader reads, in the order their hashes are joined
# for a folder (a release zip is hashed whole, as its release list does).
TABLE_FILES = ('VERSION', 'sites.csv', 'stations.csv', 'bleaching_thresholds.csv', 'code_aliases.csv')
FORM_ZIP, FORM_FOLDER = 'release zip', 'folder'
# A site code and a T number at the end of an image name's stem, as TCRMP names carry them.
CODE_IN_NAME_RE = re.compile(r'_([A-Za-z0-9]{2,5})_T\d+$')
HASH_BLOCK = 1024 * 1024
MAX_ZIP_MEMBER_BYTES = 64 * 1024 * 1024
TABLE_WORDS = 'the TCRMP site table'
TABLE_START = 'The TCRMP site table'
_CACHE = {}


class SiteTableError(ValueError):
    """The site table cannot be found or read, or a code means no site or several; one sentence."""


# ---------------------------------------------------------------- finding it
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


def package_path(settings_path=None):
    """The package VEGA reads: VEGA_SITE_METADATA, else paths.site_metadata, else the clone of record.

    Raises SiteTableError when a value given is not an absolute path.
    """
    named = os.environ.get(ENV_KEY, '').strip()
    if named:
        if not os.path.isabs(named):
            raise SiteTableError(f"{ENV_KEY} names {named!r}, which is not a full path, so {TABLE_WORDS} "
                                 "cannot be found.")
        return Path(os.path.normpath(named))
    try:
        setting = RSH.path_setting(SETTING_KEY, settings_path)
    except RSH.HomeError as e:
        raise SiteTableError(f"The site table setting cannot be read: {e}.") from e
    return setting or clone_of_record(settings_path)


def _reader_file(package, settings_path=None):
    """The package's own reader: inside the package folder when it holds one, else the clone of record's."""
    if package.is_dir() and package.joinpath(*READER_PARTS).is_file():
        return package.joinpath(*READER_PARTS)
    return clone_of_record(settings_path).joinpath(*READER_PARTS)


def _load_reader(path):
    """Load the package's reader module from its file. Raises SiteTableError."""
    if not path.is_file():
        raise SiteTableError(f"The reader of {TABLE_WORDS} is missing at {path}, so no site code can be read.")
    spec = importlib.util.spec_from_file_location(READER_MODULE, path)
    module = importlib.util.module_from_spec(spec)
    # The reader's dataclasses look their module up by name while it loads.
    sys.modules[READER_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except Exception as e:  # noqa: BLE001 - any failure to load is reported in words
        sys.modules.pop(READER_MODULE, None)
        raise SiteTableError(f"The reader of {TABLE_WORDS} at {path} cannot be loaded ({e}).") from e
    return module


# ---------------------------------------------------------------- hashing
def _sha_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(HASH_BLOCK), b''):
            digest.update(block)
    return digest.hexdigest()


def _sha_folder(folder):
    """One hash over the files the reader reads: 'name sha256' lines in TABLE_FILES order."""
    lines = [f"{name} {_sha_file(folder / name)}\n" for name in TABLE_FILES]
    return hashlib.sha256(''.join(lines).encode('utf-8')).hexdigest()


def source_sha(source):
    """(form, sha256) of a package: a zip hashed whole, a folder over its table files. Raises OSError."""
    source = Path(source)
    if source.is_dir():
        return FORM_FOLDER, _sha_folder(source)
    return FORM_ZIP, _sha_file(source)


def _extract(zip_path, into):
    """Write the zip's table files into the folder; raises SiteTableError when one is missing or oversized."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            for name in TABLE_FILES:
                member = f"{ZIP_ROOT}/{name}"
                try:
                    info = z.getinfo(member)
                except KeyError as e:
                    raise SiteTableError(f"{zip_path} holds no {member}, so it is not a release of "
                                         f"{TABLE_WORDS}.") from e
                if info.file_size > MAX_ZIP_MEMBER_BYTES:
                    raise SiteTableError(f"{member} in {zip_path} is {info.file_size:,} bytes, more than a site "
                                         "table holds, so it was not read.")
                (into / name).write_bytes(z.read(member))
    except (OSError, zipfile.BadZipFile) as e:
        raise SiteTableError(f"{zip_path} cannot be read as a release of {TABLE_WORDS} ({e}).") from e


# ---------------------------------------------------------------- the table
class SiteTable:
    """One read of the TCRMP site package.

    Attributes:
        source: the zip or folder read. form: 'release zip' or 'folder'.
        version: the package version. sha256: the hash source_sha gives.
        reader: the reader file used, and reader_sha256 its hash.
    """

    def __init__(self, source, form, sha256, reader, reference, reader_error):
        self.source, self.form, self.sha256 = str(source), form, sha256
        self.reader, self.reader_sha256 = str(reader), _sha_file(reader)
        self.version = reference.version
        self._ref, self._error = reference, reader_error

    def record(self):
        """What a freeze keeps of the table: where, which form, version and hashes."""
        return {'source': self.source, 'form': self.form, 'version': self.version, 'sha256': self.sha256,
                'reader': self.reader, 'reader_sha256': self.reader_sha256}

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


def load(source=None, settings_path=None):
    """Read the site package once per source and hash; source None reads package_path().

    Raises SiteTableError naming the package when it is missing or cannot be read.
    """
    source = Path(source) if source else package_path(settings_path)
    if not source.exists():
        raise SiteTableError(f"{TABLE_START} is missing at {source}, so no site code can be read.")
    try:
        form, digest = source_sha(source)
    except OSError as e:
        raise SiteTableError(f"{TABLE_START} at {source} cannot be read ({e}).") from e
    reader_file = _reader_file(source, settings_path)
    key = (str(source), digest, str(reader_file))
    if key not in _CACHE:
        reader = _load_reader(reader_file)
        try:
            if form == FORM_FOLDER:
                reference = reader.load(source)
            else:
                with tempfile.TemporaryDirectory(prefix='vega_site_table_') as tmp:
                    _extract(source, Path(tmp))
                    reference = reader.load(Path(tmp))
        except reader.ReferenceDataError as e:
            raise SiteTableError(f"{TABLE_START} at {source} does not hold together ({e}).") from e
        _CACHE[key] = SiteTable(source, form, digest, reader_file, reference, reader.ReferenceDataError)
    return _CACHE[key]


def code_in_name(name):
    """The site code an image name carries before its T number, or None."""
    m = CODE_IN_NAME_RE.search(os.path.splitext(os.path.basename(name))[0])
    return m.group(1) if m else None


def verify_record(record):
    """The problems with a recorded table: missing, or not the bytes recorded. [] when it holds."""
    source = (record or {}).get('source')
    if not source:
        return ["The freeze names no site table."]
    try:
        form, digest = source_sha(source)
    except OSError:
        return [f"The site table {source} (version {record.get('version')}) the freeze names is missing."]
    if form != record.get('form') or digest != record.get('sha256'):
        return [f"The site table {source} changed since the freeze: it recorded version {record.get('version')} "
                f"with sha256 {record.get('sha256')}, and the file now has {digest}."]
    return []
