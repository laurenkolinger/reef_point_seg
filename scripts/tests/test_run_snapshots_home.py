"""Tests for run_snapshots_home.py (where the nightly copies and integrity reports go).

Every fixture lives under a fresh tempfile.TemporaryDirectory(): a made-up
config/pipeline.yaml, a made-up data home (VICARIUS_DATA_HOME), a made-up
moved-folders list (VICARIUS_OLD_PATHS_FILE) and a missing machine file
(VICARIUS_MACHINE_FILE). The platform locations library is read from the
live tree and only read. Nothing here reads or writes the real
/mnt/tear/vega_run_snapshots or /mnt/rip/vicarius_data.

Covers: a blank setting resolves in VEGA's folder of the data home; an
explicit setting wins; ${repo_root} in the setting expands; a relative,
unresolved or wrong-typed setting is refused; a missing or broken settings
file is refused with a sentence; the chain of copies is found through the
moved-folders list (moved to the setting, moved elsewhere, not moved yet,
copies in both places, nothing anywhere, a listed move whose folder is
missing, the old place missing on a drive that is not mounted); a missing
folder is made below an existing folder and refused when the nearest
existing folder is a drive top (a made-up /mnt stands in for the real one,
and one real path below /mnt is refused before any folder is made); the
command line prints the places.

Run: <clone>/env/bin/python scripts/tests/test_run_snapshots_home.py
"""
# Keep this suite off the live mask registry, expert library and clip index
# when it is run alone: scripts/tests/_isolation.py sets the isolating
# variables to temp dirs and blocks any write to the live stores.
import os as _iso_os
import sys as _iso_sys
_iso_dir = _iso_os.path.dirname(_iso_os.path.abspath(__file__))
while _iso_os.path.basename(_iso_dir) != 'scripts' and _iso_dir != _iso_os.path.dirname(_iso_dir):
    _iso_dir = _iso_os.path.dirname(_iso_dir)
_iso_sys.path.insert(0, _iso_os.path.join(_iso_dir, 'tests'))
import _isolation
_isolation.install()

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
sys.path.insert(0, SCRIPTS)
import run_snapshots_home as H  # noqa: E402

LIVE_VICARIUS_ROOT = "/mnt/rip/vicarius_drive/vicarius"  # the locations library is read from here, never written

_pass = 0
_fail = 0


def check(condition, message):
    """Count and print one assertion."""
    global _pass, _fail
    print(("  PASS " if condition else "  FAIL ") + message)
    if condition:
        _pass += 1
    else:
        _fail += 1


@contextlib.contextmanager
def fixture(setting="''", extra_paths="", write_settings=True):
    """A temp world: settings file, data home, empty moved-folders list, no machine file.

    Yields (tmp Path, settings Path). The environment is restored afterwards.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        repo = tmp / "github_repo"
        (repo / "config").mkdir(parents=True)
        data_home = tmp / "data"
        data_home.mkdir()
        settings = repo / "config" / "pipeline.yaml"
        if write_settings:
            settings.write_text(
                "version: 1\npaths:\n"
                f"  vicarius_root: {LIVE_VICARIUS_ROOT}\n"
                f"  run_snapshots_dir: {setting}\n{extra_paths}"
                "vicarius:\n  module_name: reef_point_seg\n")
        old_paths = tmp / "drive_layout.json"
        old_paths.write_text('{"version": 1, "old_paths": []}\n')
        saved = {k: os.environ.get(k) for k in ("VICARIUS_DATA_HOME", "VICARIUS_OLD_PATHS_FILE",
                                                 "VICARIUS_MACHINE_FILE", "TCRMP_CONFIG_PATH")}
        os.environ.update({"VICARIUS_DATA_HOME": str(data_home), "VICARIUS_OLD_PATHS_FILE": str(old_paths),
                           "VICARIUS_MACHINE_FILE": str(tmp / "no_machine.json"),
                           "TCRMP_CONFIG_PATH": str(settings)})
        try:
            yield tmp, settings
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


@contextlib.contextmanager
def fake_drives(tmp, mounted=()):
    """Stand <tmp>/mnt in for /mnt: its children are drive tops, and only those in ``mounted`` are mounted.

    Yields the stand-in /mnt. H.DRIVE_PARENTS and H.drive_mounted are restored afterwards.
    """
    parent = Path(tmp) / "mnt"
    parent.mkdir(exist_ok=True)
    mounted = {Path(m) for m in mounted}
    saved = getattr(H, "DRIVE_PARENTS", None), getattr(H, "drive_mounted", None)
    H.DRIVE_PARENTS = (parent,)
    H.drive_mounted = lambda top: Path(top) in mounted
    try:
        yield parent
    finally:
        H.DRIVE_PARENTS, H.drive_mounted = saved


def list_moves(tmp, pairs):
    """Write the made-up moved-folders list with (old, new) pairs."""
    entries = [{"old": str(o), "new": str(n), "module": "reef_point_seg",
                "moved_at": "2026-12-25T20:00:00-04:00", "move_record": "test"} for o, n in pairs]
    (tmp / "drive_layout.json").write_text(json.dumps({"version": 1, "old_paths": entries}))


def refused(fn, *args, **kwargs):
    """Return the HomeError text fn raises, or '' when it does not raise."""
    try:
        fn(*args, **kwargs)
    except H.HomeError as exc:
        return str(exc)
    return ""


def test_blank_setting_resolves_in_the_data_home():
    with fixture() as (tmp, settings):
        root = H.snapshot_root(settings)
        check(root == tmp / "data" / "reef_point_seg" / "run_snapshots",
              f"a blank setting is run_snapshots in VEGA's data folder ({root})")
        check(H.daily_dir(settings) == root / "daily", "the copies go in <root>/daily")
        check(H.integrity_dir(settings) == root / "integrity", "the reports go in <root>/integrity")


def test_settings_file_comes_from_the_environment():
    with fixture() as (tmp, settings):
        check(H.settings_file() == settings, "TCRMP_CONFIG_PATH names the settings file")
        check(H.snapshot_root() == tmp / "data" / "reef_point_seg" / "run_snapshots",
              "no argument reads the file the environment names")


def test_explicit_setting_wins():
    with tempfile.TemporaryDirectory() as other:
        with fixture(setting=f"{other}/copies") as (_tmp, settings):
            check(H.snapshot_root(settings) == Path(other) / "copies", "an explicit setting wins over the data home")


def test_release_home_is_the_setting_else_the_data_folder():
    """paths.decisions_releases_dir names the folder of decisions files, releases and freezes; blank is VEGA's data folder."""
    with fixture() as (tmp, settings):
        check(H.release_home(settings) == tmp / "data" / "reef_point_seg",
              f"a blank setting is VEGA's folder of the data home ({H.release_home(settings)})")
    with tempfile.TemporaryDirectory() as other:
        with fixture(extra_paths=f"  decisions_releases_dir: {other}/thesis\n") as (_tmp, settings):
            check(H.release_home(settings) == Path(other) / "thesis", "an explicit setting wins")
    with fixture(extra_paths="  decisions_releases_dir: relative/place\n") as (_tmp, settings):
        text = refused(H.release_home, settings)
        check("absolute" in text and "decisions_releases_dir" in text, f"a relative setting is refused: {text}")
    live = (Path(__file__).resolve().parents[2] / "config" / "pipeline.yaml").read_text()
    check("  decisions_releases_dir: ''" in live, "the module's settings carry the setting, blank")


def test_repo_root_placeholder_expands():
    with fixture(setting="${repo_root}/../elsewhere") as (tmp, settings):
        root = H.snapshot_root(settings)
        check(root == tmp / "elsewhere", f"${{repo_root}} expands and .. folds ({root})")


def test_bad_settings_are_refused():
    with fixture(setting="relative/place") as (_tmp, settings):
        text = refused(H.snapshot_root, settings)
        check("absolute" in text and "run_snapshots_dir" in text, f"a relative setting is refused: {text}")
    with fixture(setting="${nowhere}/x") as (_tmp, settings):
        text = refused(H.snapshot_root, settings)
        check("${nowhere}" in text, f"an unresolved placeholder is refused: {text}")
    with fixture(setting="[1, 2]") as (_tmp, settings):
        text = refused(H.snapshot_root, settings)
        check("text" in text, f"a list is refused: {text}")
    with fixture(setting='"/x\\0y"') as (_tmp, settings):  # YAML reads \0 in double quotes as a NUL byte
        text = refused(H.snapshot_root, settings)
        check("NUL" in text, f"a NUL byte is refused: {text}")


def test_missing_or_broken_settings_file_is_refused():
    with fixture(write_settings=False) as (_tmp, settings):
        text = refused(H.snapshot_root, settings)
        check("cannot be read" in text and str(settings) in text, f"a missing file is a sentence: {text}")
        settings.write_text("paths: [unclosed\n")
        text = refused(H.snapshot_root, settings)
        check("not valid YAML" in text, f"broken YAML is a sentence: {text}")
        settings.write_text("- a list\n")
        text = refused(H.snapshot_root, settings)
        check("paths" in text, f"a file without a paths block is a sentence: {text}")


def test_missing_module_name_is_refused():
    with fixture() as (_tmp, settings):
        settings.write_text(settings.read_text().replace("  module_name: reef_point_seg\n", ""))
        text = refused(H.snapshot_root, settings)
        check("module_name" in text, f"a blank setting needs vicarius.module_name: {text}")


def test_chain_moved_to_the_setting():
    with fixture() as (tmp, settings):
        former = tmp / "tear" / "vega_run_snapshots" / "daily"
        wanted = H.daily_dir(settings)
        (wanted / "20261225-023001").mkdir(parents=True)
        list_moves(tmp, [(former.parent, wanted.parent)])
        place, note = H.chain_place(wanted, former, settings)
        check(place == wanted and note is None, "copies listed as moved to the setting: the setting, no note")


def test_chain_listed_move_with_the_moved_folder_missing_is_refused():
    with fixture() as (tmp, settings):
        former = tmp / "tear" / "vega_run_snapshots" / "daily"
        wanted = H.daily_dir(settings)
        list_moves(tmp, [(former.parent, wanted.parent)])
        text = refused(H.chain_place, wanted, former, settings)
        check("missing" in text and str(wanted) in text and not wanted.exists(),
              f"a listed move whose folder is missing is refused, nothing made: {text}")


def test_chain_old_drive_not_mounted_is_refused():
    with fixture() as (tmp, settings), fake_drives(tmp) as mnt:
        (mnt / "tear").mkdir()  # the empty stand-in a drive that is not mounted leaves
        former = mnt / "tear" / "vega_run_snapshots" / "daily"
        wanted = H.daily_dir(settings)
        text = refused(H.chain_place, wanted, former, settings)
        check("not mounted" in text and str(former) in text and not wanted.exists(),
              f"the old place missing on a drive that is not mounted, no move listed: refused: {text}")
    with fixture() as (tmp, settings), fake_drives(tmp, mounted=[tmp / "mnt" / "tear"]) as mnt:
        (mnt / "tear").mkdir()
        former = mnt / "tear" / "vega_run_snapshots" / "daily"
        place, note = H.chain_place(H.daily_dir(settings), former, settings)
        check(place == H.daily_dir(settings) and note is None,
              "a first run with the old drive mounted and no copies anywhere: the setting's place")


def test_chain_moved_elsewhere_is_refused():
    with fixture() as (tmp, settings):
        former = tmp / "tear" / "vega_run_snapshots" / "daily"
        list_moves(tmp, [(former, tmp / "somewhere" / "daily")])
        text = refused(H.chain_place, H.daily_dir(settings), former, settings)
        check("somewhere" in text and "second chain" in text, f"moved elsewhere is refused: {text}")


def test_chain_not_moved_yet_joins_the_old_place():
    with fixture() as (tmp, settings):
        former = tmp / "tear" / "vega_run_snapshots" / "daily"
        (former / "20261225-023001").mkdir(parents=True)
        place, note = H.chain_place(H.daily_dir(settings), former, settings)
        check(place == former, "copies not moved yet: tonight's copy joins them")
        check(note is not None and "not been moved" in note and "move_data.py" in note,
              f"and says so in a sentence: {note}")


def test_chain_in_both_places_is_refused():
    with fixture() as (tmp, settings):
        former = tmp / "tear" / "vega_run_snapshots" / "daily"
        (former / "20261225-023001").mkdir(parents=True)
        wanted = H.daily_dir(settings)
        (wanted / "20261226-023001").mkdir(parents=True)
        text = refused(H.chain_place, wanted, former, settings)
        check("both" in text, f"copies in both places are refused: {text}")


def test_chain_nothing_anywhere_uses_the_setting():
    with fixture() as (tmp, settings):
        former = tmp / "tear" / "vega_run_snapshots" / "daily"
        place, note = H.chain_place(H.daily_dir(settings), former, settings)
        check(place == H.daily_dir(settings) and note is None, "no copies anywhere: the setting")
        former.mkdir(parents=True)
        place, note = H.chain_place(H.daily_dir(settings), former, settings)
        check(place == H.daily_dir(settings) and note is None, "an empty old folder counts as nothing")


def test_chain_same_place_is_the_setting():
    with fixture() as (tmp, settings):
        wanted = H.daily_dir(settings)
        (wanted / "20261225-023001").mkdir(parents=True)
        place, note = H.chain_place(wanted, wanted, settings)
        check(place == wanted and note is None, "a setting equal to the old place is that place")


def test_damaged_moved_list_is_refused():
    with fixture() as (tmp, settings):
        (tmp / "drive_layout.json").write_text("{not json")
        text = refused(H.chain_place, H.daily_dir(settings), tmp / "old" / "daily", settings)
        check("moved-folders list" in text, f"a damaged list is a sentence: {text}")


def test_ensure_folder_makes_and_refuses():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "a" / "b" / "daily"
        made = H.ensure_folder(target)
        check(target.is_dir() and made == [Path(tmp) / "a", Path(tmp) / "a" / "b", target],
              "missing folders are made below an existing folder, outermost first")
        check(H.ensure_folder(target) == [], "an existing folder makes nothing")
        (Path(tmp) / "file").write_text("x")
        text = refused(H.ensure_folder, Path(tmp) / "file" / "daily")
        check("not a folder" in text, f"a file on the way is refused: {text}")
    text = refused(H.ensure_folder, Path("/no_such_drive_zz9/run_snapshots/daily"))
    check("drive" in text and not Path("/no_such_drive_zz9").exists(),
          f"a path whose drive is missing is refused and nothing is made: {text}")


def test_ensure_folder_refuses_at_a_drive_top():
    with tempfile.TemporaryDirectory() as tmp, fake_drives(tmp) as mnt:
        (mnt / "tear").mkdir()  # the empty stand-in a drive that is not mounted leaves
        target = mnt / "tear" / "vega_run_snapshots" / "daily"
        text = refused(H.ensure_folder, target)
        check("mounted" in text and str(mnt / "tear") in text and not target.parent.exists(),
              f"a folder below an empty drive top is refused and nothing is made: {text}")
        text = refused(H.ensure_folder, mnt / "rip" / "vicarius_data" / "daily")
        check("mounted" in text and not (mnt / "rip").exists(),
              f"a folder below a drive that is not there is refused and nothing is made: {text}")
        (mnt / "rip" / "vicarius_data").mkdir(parents=True)
        made = H.ensure_folder(mnt / "rip" / "vicarius_data" / "reef_point_seg" / "run_snapshots" / "daily")
        check(len(made) == 3, "below an existing folder inside a drive the missing folders are made")
    target = Path("/mnt/zz_vega_nothing_20261225/run_snapshots/daily")
    text = refused(H.ensure_folder, target)
    check("mounted" in text and not target.parents[1].exists(),
          f"a real path below /mnt with no drive is refused before any folder is made: {text}")


def test_command_line_prints_the_places():
    with fixture() as (tmp, settings):
        saved, H.FORMER_ROOT = H.FORMER_ROOT, tmp / "tear" / "vega_run_snapshots"
        try:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = H.main(["where", "--json"])
        finally:
            H.FORMER_ROOT = saved
        data = json.loads(out.getvalue())
        root = tmp / "data" / "reef_point_seg" / "run_snapshots"
        check(code == 0 and data["root"] == str(root) and data["daily"] == str(root / "daily")
              and data["integrity"] == str(root / "integrity") and data["setting"] == "data home",
              f"where --json prints the three places and the source: {data}")
        check(data["daily_now"] == data["daily"] and data["integrity_now"] == data["integrity"],
              "with nothing at the old place, tonight's runs write where the setting says")
        saved, H.FORMER_ROOT = H.FORMER_ROOT, tmp / "tear" / "vega_run_snapshots"
        try:
            (H.FORMER_ROOT / "daily" / "20261225-023001").mkdir(parents=True)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                H.main(["where", "--json"])
            data = json.loads(out.getvalue())
        finally:
            H.FORMER_ROOT = saved
        check(data["daily_now"] == str(tmp / "tear" / "vega_run_snapshots" / "daily")
              and data["integrity_now"] == data["integrity"],
              f"copies not moved yet: daily_now is the old place ({data['daily_now']})")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = H.main(["where"])
        check(code == 0 and str(root / "daily") in out.getvalue(), "where prints the places as text")
    with fixture(write_settings=False):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = H.main(["where"])
        check(code == 2 and "cannot be read" in err.getvalue(), "a missing settings file exits 2 with a sentence")


def main():
    """Run every test in order and exit non-zero on any failure."""
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)]
    for test in tests:
        print(test.__name__)
        try:
            test()
        except Exception as exc:  # noqa: BLE001 - one crashed test is one failure, the rest still run
            check(False, f"{test.__name__} raised {type(exc).__name__}: {exc}")
    print(f"\n{_pass} passed, {_fail} failed")
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
