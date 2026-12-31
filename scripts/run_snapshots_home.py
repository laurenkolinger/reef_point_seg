#!/usr/bin/env python3
"""Module: run_snapshots_home.py

Purpose
-------
The one place VEGA's two nightly jobs learn where their output goes. The
setting is paths.run_snapshots_dir in config/pipeline.yaml. Blank means the
folder run_snapshots in VEGA's folder of the VICARIUS data home (the platform
location platform/data, read through the platform locations library). The
nightly copy (scripts/snapshot_runs.py) writes into <setting>/daily and the
integrity check (scripts/check_project_integrity.py) into <setting>/integrity.

chain_place() also decides where the copies made so far are, through the
platform's list of moved folders, so a run never starts a second chain of
copies beside the first: copies listed as moved are followed to their new
place; copies not moved yet are joined where they are, with a sentence for
the log; copies in two places, or moved somewhere the setting does not name,
are refused. A folder that should already hold the output is never made
anew: a listed move whose folder is missing, and an old place that is
missing on a drive that is not mounted, are refused. The setting's place is
made only on a first run, with no copies anywhere.

Inputs
------
config/pipeline.yaml (the TCRMP_CONFIG_PATH variable names another file),
its paths.vicarius_root (where the locations library is read from) and
vicarius.module_name; the library's own inputs (VICARIUS_DATA_HOME, the
machine file, the moved-folders list, VICARIUS_OLD_PATHS_FILE).

Outputs
-------
Paths and sentences. ensure_folder() makes missing folders; nothing else is
written. Command line: ``python3 run_snapshots_home.py where [--json]``
prints the three places the setting names and the two places tonight's
runs write (daily_now, integrity_now: the old place until the output made
so far is moved); exit 0, or 2 with a sentence on stderr.

Needs PyYAML (the python3-yaml package and VEGA's own environment carry it).
"""

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

SETTING_KEY = "run_snapshots_dir"
RELEASE_HOME_KEY = "decisions_releases_dir"
CONFIG_ENV = "TCRMP_CONFIG_PATH"
DEFAULT_SETTINGS = Path(__file__).resolve().parent.parent / "config" / "pipeline.yaml"
DATA_SUBFOLDER = "run_snapshots"
DAILY_NAME = "daily"
INTEGRITY_NAME = "integrity"
DATA_LOCATION = "platform/data"
LOCATIONS_READER = ("_METADATA", "locations", "vicarius_locations.py")

# Where both jobs wrote until the move of 2026-12-25. Read only, to find the
# copies made so far through the moved-folders list; never written by name.
FORMER_ROOT = Path("/mnt/tear/vega_run_snapshots")

# The folders drives are mounted in. A folder directly inside one is a drive
# top: a drive that is not mounted leaves it as an empty stand-in, and
# nothing new is ever made at the top of a drive, mounted or not.
DRIVE_PARENTS = (Path("/mnt"), Path("/media"))
PLACEHOLDER = re.compile(r"\$\{(\w+)\}")
PLACEHOLDER_PASSES = 3  # the same depth config/pipeline.yaml's own reader resolves
EXIT_OK, EXIT_ERROR = 0, 2


class HomeError(Exception):
    """A setting, a settings file, the locations library or a folder that cannot be used; the message says which and why."""


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

def settings_file():
    """Return the settings file: TCRMP_CONFIG_PATH when set, else config/pipeline.yaml of this clone."""
    named = os.environ.get(CONFIG_ENV)
    return Path(named) if named else DEFAULT_SETTINGS


def _read_settings(path):
    """Read the settings file and return its top-level mapping.

    Raises HomeError naming the file when it cannot be read, is not valid
    YAML, or has no ``paths`` mapping.
    """
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover - both interpreters VEGA runs carry PyYAML
        raise HomeError(f"PyYAML is missing, so {path} cannot be read: {exc}") from exc
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise HomeError(f"the settings file {path} cannot be read: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise HomeError(f"the settings file {path} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("paths"), dict):
        raise HomeError(f"the settings file {path} has no 'paths' block")
    return data


def _expand(value, scope, where):
    """Replace ${name} from scope, as config/pipeline.yaml's own reader does; refuse what stays unresolved."""
    for _ in range(PLACEHOLDER_PASSES):
        new = PLACEHOLDER.sub(lambda m: str(scope.get(m.group(1), m.group(0))), value)
        if new == value:
            break
        value = new
    if PLACEHOLDER.search(value):
        raise HomeError(f"{where} holds {PLACEHOLDER.search(value).group(0)}, which names no setting")
    return value


def _path_setting(data, key, path):
    """Return paths.<key> as an absolute Path, '' when blank or absent. Raises HomeError when unusable."""
    value = data["paths"].get(key)
    where = f"paths.{key} in {path}"
    if value is None or value == "":
        return ""
    if not isinstance(value, str):
        raise HomeError(f"{where} must be text, got {type(value).__name__}")
    if "\x00" in value:
        raise HomeError(f"{where} holds a NUL byte")
    scope = {"repo_root": str(Path(path).resolve().parent.parent)}
    scope.update({k: v for k, v in data["paths"].items() if isinstance(v, str)})
    expanded = _expand(value, scope, where)
    if not os.path.isabs(expanded):
        raise HomeError(f"{where} must be an absolute folder, got {expanded!r}")
    return Path(os.path.normpath(expanded))


def path_setting(key, settings_path=None):
    """Return paths.<key> of the settings file as an absolute Path, or '' when blank or absent.

    Parameters:
        key: the key under paths, such as site_metadata.
        settings_path: the settings file; None reads settings_file().

    Raises HomeError when the file cannot be read or the value is not an absolute path.
    """
    path = Path(settings_path) if settings_path else settings_file()
    return _path_setting(_read_settings(path), key, path)


def load_locations(settings_path=None):
    """Load the platform locations library named by paths.vicarius_root of the settings file.

    Returns the loaded module. Raises HomeError when the setting is missing
    or the library cannot be loaded.
    """
    path = Path(settings_path) if settings_path else settings_file()
    data = _read_settings(path)
    root = _path_setting(data, "vicarius_root", path)
    if not root:
        raise HomeError(f"paths.vicarius_root in {path} is blank, so the locations library cannot be found")
    reader = root.joinpath(*LOCATIONS_READER)
    spec = importlib.util.spec_from_file_location("vicarius_locations_for_vega_nightly", reader)
    if spec is None or spec.loader is None or not reader.is_file():
        raise HomeError(f"the locations library {reader} is missing")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - any failure to load is reported in words
        raise HomeError(f"the locations library {reader} cannot be loaded: {exc}") from exc
    return module


def snapshot_root(settings_path=None):
    """Return the folder that holds daily/ and integrity/.

    Parameters:
        settings_path: the settings file; None reads settings_file().

    Returns paths.run_snapshots_dir when set, else
    <platform/data>/<vicarius.module_name>/run_snapshots. Raises HomeError.

    Example: with a blank setting on this machine,
    /mnt/rip/vicarius_data/reef_point_seg/run_snapshots.
    """
    path = Path(settings_path) if settings_path else settings_file()
    data = _read_settings(path)
    explicit = _path_setting(data, SETTING_KEY, path)
    if explicit:
        return explicit
    return module_data_folder(path, needed_for=SETTING_KEY) / DATA_SUBFOLDER


def module_data_folder(settings_path=None, needed_for="the module's data folder"):
    """Return VEGA's folder of the VICARIUS data home: <platform/data>/<vicarius.module_name>.

    Parameters:
        settings_path: the settings file; None reads settings_file().
        needed_for: what the folder is the default of, named in a refusal.

    Raises HomeError when the module name is missing or the data home cannot be read.

    Example: on this machine, /mnt/rip/vicarius_data/reef_point_seg.
    """
    path = Path(settings_path) if settings_path else settings_file()
    data = _read_settings(path)
    module_id = (data.get("vicarius") or {}).get("module_name") if isinstance(data.get("vicarius"), dict) else None
    if not isinstance(module_id, str) or not module_id:
        raise HomeError(f"vicarius.module_name in {path} is missing, so {needed_for} has no default folder")
    locations = load_locations(path)
    try:
        home = Path(locations.resolve(DATA_LOCATION))
    except Exception as exc:  # noqa: BLE001 - the library raises its own LocationError
        raise HomeError(f"the data home ({DATA_LOCATION}) cannot be read: {exc}") from exc
    return home / module_id


def release_home(settings_path=None):
    """Return the folder that holds decisions/, releases/ and freezes/.

    Parameters:
        settings_path: the settings file; None reads settings_file().

    Returns paths.decisions_releases_dir when set, else VEGA's folder of the
    VICARIUS data home (module_data_folder). Raises HomeError.

    Example: with a blank setting on this machine, /mnt/rip/vicarius_data/reef_point_seg.
    """
    path = Path(settings_path) if settings_path else settings_file()
    explicit = _path_setting(_read_settings(path), RELEASE_HOME_KEY, path)
    return explicit or module_data_folder(path, needed_for=RELEASE_HOME_KEY)


def daily_dir(settings_path=None):
    """Return <root>/daily, where the nightly copies go."""
    return snapshot_root(settings_path) / DAILY_NAME


def integrity_dir(settings_path=None):
    """Return <root>/integrity, where the nightly integrity reports go."""
    return snapshot_root(settings_path) / INTEGRITY_NAME


# --------------------------------------------------------------------------
# The chain of copies across a move
# --------------------------------------------------------------------------

def _holds_entries(folder):
    """True when folder is a directory with at least one entry. Raises HomeError when it cannot be listed."""
    folder = Path(folder)
    if not folder.is_dir():
        return False
    try:
        return any(True for _ in os.scandir(folder))
    except OSError as exc:
        raise HomeError(f"{folder} cannot be listed: {exc}") from exc


def drive_top(path):
    """Return the drive top ``path`` is on (the folder directly inside a DRIVE_PARENTS entry), or None.

    Example: /mnt/tear/vega_run_snapshots/daily gives /mnt/tear; /tmp/x gives None.
    """
    path = Path(os.path.abspath(path))
    for folder in (path, *path.parents):
        if folder != folder.parent and folder.parent in DRIVE_PARENTS:
            return folder
    return None


def drive_mounted(top):
    """True when the drive top ``top`` is a mount point, that is, when its drive is mounted."""
    return os.path.ismount(top)


def _top_or_above(folder):
    """True when ``folder`` is the root, a DRIVE_PARENTS entry or a drive top: places nothing new is made in."""
    folder = Path(folder)
    return folder == folder.parent or folder in DRIVE_PARENTS or folder.parent in DRIVE_PARENTS


def chain_place(wanted, former, settings_path=None):
    """Return (folder tonight's output goes in, a sentence for the log or None).

    Parameters:
        wanted: the folder the setting names (daily_dir() or integrity_dir()).
        former: the same folder at the place before the move (under FORMER_ROOT).
        settings_path: the settings file, to find the locations library.

    Listed as moved to ``wanted``: ``wanted``, refused when ``wanted`` is
    missing (the moved output is not where the list says). Listed as moved
    elsewhere: refused, since writing at ``wanted`` would start a second
    chain. Not listed and ``former`` missing on a drive that is not mounted:
    refused, since the copies made so far cannot be seen. Not listed and
    ``former`` holds entries: ``former``, with a sentence, unless ``wanted``
    holds entries too (refused: a person rules which chain is kept).
    Otherwise ``wanted``: a first run with no copies anywhere, or the chain
    already there. Raises HomeError.
    """
    wanted, former = Path(wanted), Path(former)
    if wanted == former:
        return wanted, None
    locations = load_locations(settings_path)
    try:
        moved_to = Path(locations.follow(str(former), locations.old_paths()))
    except Exception as exc:  # noqa: BLE001 - the library raises its own LocationError
        raise HomeError(f"the moved-folders list cannot be read: {exc}") from exc
    if moved_to != former:
        if moved_to == wanted:
            if not wanted.is_dir():
                raise HomeError(f"the moved-folders list says the output made so far moved from {former} to "
                                f"{wanted}, but {wanted} is missing; check that its drive is mounted and that the "
                                "move finished, then run again")
            return wanted, None
        raise HomeError(f"the output made so far moved from {former} to {moved_to}, but {SETTING_KEY} names "
                        f"{wanted}; writing there would start a second chain beside the first. Correct the setting "
                        "or move the folder to the place it names.")
    if not former.is_dir():
        top = drive_top(former)
        if top is not None and not drive_mounted(top):
            raise HomeError(f"the output made so far should be at {former}, but that folder is missing, its drive "
                            f"{top} is not mounted and the moved-folders list names no move; mount the drive, or "
                            "move the folder with tools/maintenance/move_data.py, then run again")
        return wanted, None
    if not _holds_entries(former):
        return wanted, None
    if _holds_entries(wanted):
        raise HomeError(f"both {former} and {wanted} hold output and the moved-folders list names neither move; "
                        "a person rules which one is kept before the next run")
    return former, (f"the output made so far is still at {former}: it has not been moved yet, so tonight's run "
                    f"joins it there. Moving it with tools/maintenance/move_data.py points this job at {wanted}.")


# --------------------------------------------------------------------------
# Folders
# --------------------------------------------------------------------------

def ensure_folder(path):
    """Make ``path`` and its missing parents; return the folders made, outermost first.

    Refuses (HomeError, nothing made) when something on the way is not a
    folder, or when the nearest existing folder is the root, a folder drives
    are mounted in (DRIVE_PARENTS) or a drive top: the drive is not mounted,
    or a new folder would be made at the top of a drive.

    Example: /mnt/tear/vega_run_snapshots/daily with /mnt/tear/vega_run_snapshots
    gone is refused, nearest existing folder /mnt/tear.
    """
    path = Path(os.path.abspath(path))
    missing = []
    probe = path
    while not probe.exists() and probe != probe.parent:
        missing.append(probe)
        probe = probe.parent
    if not probe.is_dir():
        raise HomeError(f"cannot make {path}: {probe} is not a folder")
    if missing and _top_or_above(probe):
        raise HomeError(f"cannot make {path}: {missing[-1]} is missing and {probe} is the top of a drive or above "
                        "it, where nothing new is made; check that the drive is mounted and that the folder exists "
                        "on it, then run again")
    made = []
    for folder in reversed(missing):
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        except OSError as exc:
            raise HomeError(f"cannot make {folder}: {exc.strerror or exc}") from exc
        made.append(folder)
    return made


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def main(argv=None):
    """Print the places (where), as text or JSON; exit 0, or 2 with a sentence."""
    parser = argparse.ArgumentParser(description="Where VEGA's nightly copies and integrity reports go.")
    parser.add_argument("action", choices=("where",))
    parser.add_argument("--json", action="store_true", help="print one JSON object")
    args = parser.parse_args(argv)
    try:
        path = settings_file()
        data = _read_settings(path)
        source = "setting" if _path_setting(data, SETTING_KEY, path) else "data home"
        root = snapshot_root(path)
        now = {name: chain_place(root / name, FORMER_ROOT / name, path)[0] for name in (DAILY_NAME, INTEGRITY_NAME)}
    except HomeError as exc:
        print(f"run_snapshots_home.py: {exc}", file=sys.stderr)
        return EXIT_ERROR
    places = {"root": str(root), "daily": str(root / DAILY_NAME), "integrity": str(root / INTEGRITY_NAME),
              "daily_now": str(now[DAILY_NAME]), "integrity_now": str(now[INTEGRITY_NAME]),
              "setting": source, "settings_file": str(path)}
    if args.json:
        print(json.dumps(places))
    else:
        for key, value in places.items():
            print(f"{key}: {value}")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
