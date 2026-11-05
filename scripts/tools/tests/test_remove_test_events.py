"""Module: scripts/tools/tests/test_remove_test_events.py

Purpose: prove scripts/tools/remove_test_events.py removes exactly the
rowids it is given, never anything else, and only once backed up, signed
and logged.

Every test builds its own small scratch database (a temporary file, a
minimal "events" table with a handful of fixture rows) and acts only on
that copy; the real live database is never opened, read or written here.
VICARIUS_ROOT is also pointed at a scratch directory for the whole run, so
even the tool's own *default* db/log paths (read only when a test omits
--db/--log on purpose) resolve inside scratch, never to the live install.

Run: env/bin/python scripts/tools/tests/test_remove_test_events.py
"""
import importlib.util
import io
import os
import shutil
import sqlite3
import sys
import tempfile
import traceback
from contextlib import redirect_stdout, redirect_stderr

# Isolate VICARIUS_ROOT for this whole process before importing the tool,
# so its default_db_path()/default_log_path() can never resolve to the live
# install even when a test calls them without overriding --db/--log.
_SCRATCH_ROOT = tempfile.mkdtemp(prefix="remove_test_events_vicarius_root_")
os.environ["VICARIUS_ROOT"] = _SCRATCH_ROOT

_HERE = os.path.dirname(os.path.abspath(__file__))
_TOOL_PATH = os.path.join(os.path.dirname(_HERE), "remove_test_events.py")
_spec = importlib.util.spec_from_file_location("remove_test_events", _TOOL_PATH)
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)

_pass = 0
_fail = 0


def check(cond, msg):
    global _pass, _fail
    if cond:
        _pass += 1
    else:
        _fail += 1
        print("  FAIL:", msg)


def run(name, fn):
    before = _fail
    try:
        fn()
    except Exception:  # noqa: BLE001 - a crash is a failure, reported in place
        check(False, f"{name} raised:\n{traceback.format_exc()}")
    print(f"  {'PASS' if _fail == before else 'FAIL'} {name}")


# ── scratch database fixture ─────────────────────────────────────────────

_SCHEMA = """
CREATE TABLE events (
    event_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    process_module TEXT,
    process_status TEXT,
    context_notes TEXT,
    context_purpose TEXT
);
"""


def make_scratch_db(rows):
    """A fresh temp-file sqlite database with the events table and the
    given rows (event_id, timestamp, event_type, notes), returning its path.
    rowid is sqlite's own implicit one, assigned 1, 2, 3... in insert order."""
    tmp_dir = tempfile.mkdtemp(prefix="remove_test_events_db_")
    path = os.path.join(tmp_dir, "vicarius_events.db")
    with sqlite3.connect(path) as conn:
        conn.executescript(_SCHEMA)
        for event_id, timestamp, event_type, notes in rows:
            conn.execute(
                "INSERT INTO events (event_id, timestamp, event_type, context_notes) VALUES (?, ?, ?, ?)",
                (event_id, timestamp, event_type, notes),
            )
        conn.commit()
    return path, tmp_dir


def fixture_rows(n=5):
    return [(f"evt{i}", f"2026-11-05T04:0{i}:00.000000", "user_note", f"[orch] fixture row {i}")
            for i in range(1, n + 1)]


def all_rows(db_path):
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
        return conn.execute("SELECT rowid, event_id FROM events ORDER BY rowid").fetchall()


def cleanup(*dirs):
    for d in dirs:
        shutil.rmtree(d, ignore_errors=True)


def captured(fn, *a, **kw):
    """Run fn, returning (result, stdout_text, stderr_text)."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        result = fn(*a, **kw)
    return result, out.getvalue(), err.getvalue()


# ── parse_rowids ─────────────────────────────────────────────────────────

def test_parse_rowids_from_list_and_file():
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("10\n# a comment\n\n20\n  30  \n")
        path = fh.name
    try:
        got = tool.parse_rowids(["5", "10"], path)  # 10 appears in both, deduped
        check(got == [5, 10, 20, 30], f"list and file merge, sorted, deduped: {got}")
    finally:
        os.unlink(path)


def test_parse_rowids_rejects_empty_and_bad_values():
    try:
        tool.parse_rowids([], None)
        check(False, "no rowids at all must raise RemovalError")
    except tool.RemovalError:
        check(True, "no rowids at all raises RemovalError")
    for bad in ("abc", "1.5", "0", "-3", ""):
        try:
            tool.parse_rowids([bad], None) if bad else tool.parse_rowids([], None)
            check(bad == "", f"{bad!r} must be refused")
        except tool.RemovalError:
            check(True, f"{bad!r} refused")


def test_parse_rowids_missing_file():
    try:
        tool.parse_rowids([], "/no/such/file/ids.txt")
        check(False, "a missing rowids file must raise RemovalError")
    except tool.RemovalError as exc:
        check("could not be read" in str(exc), f"names the read failure: {exc}")


# ── fetch_matching_rows ──────────────────────────────────────────────────

def test_fetch_matching_rows_returns_exact_set_and_reports_missing():
    db_path, tmp = make_scratch_db(fixture_rows(5))
    try:
        found = tool.fetch_matching_rows(db_path, [2, 4, 999])
        ids = [r[0] for r in found]
        check(ids == [2, 4], f"only the two real rowids come back, in order: {ids}")
        check(found[0][2] == "user_note" and "fixture row 2" in found[0][3],
              f"event_type and text are read correctly: {found[0]}")
    finally:
        cleanup(tmp)


def test_fetch_matching_rows_missing_database():
    try:
        tool.fetch_matching_rows("/no/such/db.sqlite", [1])
        check(False, "a missing database must raise RemovalError")
    except tool.RemovalError as exc:
        check("no database at" in str(exc), f"names the missing file: {exc}")


# ── backup_database ──────────────────────────────────────────────────────

def test_backup_database_is_byte_identical_and_named_with_initials():
    db_path, tmp = make_scratch_db(fixture_rows(3))
    try:
        backup_path = tool.backup_database(db_path, "LO")
        check(os.path.basename(backup_path).startswith(os.path.basename(db_path) + ".backup-"),
              f"backup name is derived from the source: {backup_path}")
        check(backup_path.endswith("-LO"), f"the signer's initials end the backup name: {backup_path}")
        with open(db_path, "rb") as a, open(backup_path, "rb") as b:
            check(a.read() == b.read(), "the backup is byte-identical to the source")
        check(os.path.getsize(backup_path) == os.path.getsize(db_path), "sizes match")
    finally:
        cleanup(tmp)


def test_backup_database_missing_source_refuses():
    try:
        tool.backup_database("/no/such/db.sqlite", "LO")
        check(False, "backing up a missing database must raise RemovalError")
    except tool.RemovalError:
        check(True, "missing source refused")


# ── remove_rows ───────────────────────────────────────────────────────────

def test_remove_rows_deletes_only_the_named_rowids():
    db_path, tmp = make_scratch_db(fixture_rows(5))
    try:
        before = all_rows(db_path)
        check(len(before) == 5, "fixture has 5 rows before removal")
        removed = tool.remove_rows(db_path, [2, 4])
        check(removed == 2, f"reports exactly 2 removed: {removed}")
        after = all_rows(db_path)
        check([r[0] for r in after] == [1, 3, 5], f"only rows 2 and 4 are gone: {after}")
    finally:
        cleanup(tmp)


def test_remove_rows_on_absent_rowids_is_a_harmless_zero():
    db_path, tmp = make_scratch_db(fixture_rows(3))
    try:
        removed = tool.remove_rows(db_path, [9001, 9002])
        check(removed == 0, f"nothing matched, reports 0, does not raise: {removed}")
        check(len(all_rows(db_path)) == 3, "the real rows are untouched")
    finally:
        cleanup(tmp)


def test_remove_rows_mixed_present_and_absent():
    db_path, tmp = make_scratch_db(fixture_rows(5))
    try:
        removed = tool.remove_rows(db_path, [3, 9999])
        check(removed == 1, f"only the one real row counts: {removed}")
        check([r[0] for r in all_rows(db_path)] == [1, 2, 4, 5], "row 3 alone is gone")
    finally:
        cleanup(tmp)


# ── write_log ─────────────────────────────────────────────────────────────

def test_write_log_appends_one_line_with_every_field():
    tmp = tempfile.mkdtemp(prefix="remove_test_events_log_")
    log_path = os.path.join(tmp, "nested", "remove_test_events.log")
    try:
        tool.write_log(log_path, "LO", "/scratch/db.sqlite", "/scratch/db.sqlite.backup-x", [1, 2, 3], 2)
        with open(log_path, encoding="utf-8") as fh:
            lines = fh.readlines()
        check(len(lines) == 1, f"exactly one line written: {lines}")
        line = lines[0]
        for piece in ("by=LO", "db=/scratch/db.sqlite", "backup=/scratch/db.sqlite.backup-x",
                      "requested=3", "removed=2", "rowids=1,2,3", "AST"):
            check(piece in line, f"log line carries {piece!r}: {line!r}")
    finally:
        cleanup(tmp)


def test_write_log_never_raises_when_the_folder_is_unwritable():
    blocker_dir = tempfile.mkdtemp(prefix="remove_test_events_blocker_")
    blocker_file = os.path.join(blocker_dir, "a_file_not_a_directory")
    with open(blocker_file, "w", encoding="utf-8") as fh:
        fh.write("x")
    bad_log_path = os.path.join(blocker_file, "remove_test_events.log")
    try:
        tool.write_log(bad_log_path, "LO", "/db", "/backup", [1], 1)  # must not raise
        check(True, "an unwritable log path is swallowed, not raised")
    finally:
        cleanup(blocker_dir)


# ── run(): the dry-run default ───────────────────────────────────────────

def test_dry_run_changes_nothing():
    db_path, tmp = make_scratch_db(fixture_rows(5))
    before_bytes = open(db_path, "rb").read()
    log_path = os.path.join(tmp, "would_not_be_written.log")
    try:
        code, out, err = captured(tool.run, db_path, [2, 4], False, None, log_path)
        check(code == 0, f"dry run exits 0: {code}")
        check("DRY RUN" in out, "the output says DRY RUN")
        check(open(db_path, "rb").read() == before_bytes, "the database bytes are unchanged")
        check(not os.path.exists(log_path), "no log file is created on a dry run")
        check(not any(f.startswith(os.path.basename(db_path) + ".backup-") for f in os.listdir(tmp)),
              "no backup file is created on a dry run")
        check("fixture row 2" in out and "fixture row 4" in out, f"the preview names the matching rows: {out!r}")
    finally:
        cleanup(tmp)


def test_dry_run_is_the_default_even_with_by_given():
    """--by alone, without --execute, must still be a no-op: --execute is
    the one flag that turns the safety off."""
    db_path, tmp = make_scratch_db(fixture_rows(3))
    before_bytes = open(db_path, "rb").read()
    try:
        code, out, err = captured(tool.main, ["--db", db_path, "--rowids", "1", "--by", "LO"])
        check(code == 0, f"exits 0: {code}")
        check(open(db_path, "rb").read() == before_bytes, "no --execute means nothing changes, even signed")
    finally:
        cleanup(tmp)


# ── run(): --execute ──────────────────────────────────────────────────────

def test_execute_without_by_refuses_and_changes_nothing():
    db_path, tmp = make_scratch_db(fixture_rows(3))
    before_bytes = open(db_path, "rb").read()
    log_path = os.path.join(tmp, "x.log")
    try:
        code, out, err = captured(tool.run, db_path, [1], True, None, log_path)
        check(code == 1, f"refuses with exit 1: {code}")
        check("Refused" in err and "--by" in err, f"the refusal names --by: {err!r}")
        check(open(db_path, "rb").read() == before_bytes, "the database is untouched")
        check(not os.path.exists(log_path), "nothing is logged")
    finally:
        cleanup(tmp)


def test_execute_with_by_backs_up_removes_and_logs():
    db_path, tmp = make_scratch_db(fixture_rows(5))
    log_path = os.path.join(tmp, "remove_test_events.log")
    try:
        code, out, err = captured(tool.run, db_path, [2, 4], True, "LO", log_path)
        check(code == 0, f"exits 0: {code}")
        backups = [f for f in os.listdir(tmp) if ".backup-" in f]
        check(len(backups) == 1, f"exactly one backup file appears: {backups}")
        check(backups[0].endswith("-LO"), "the backup is signed in its name")
        remaining = [r[0] for r in all_rows(db_path)]
        check(remaining == [1, 3, 5], f"rows 2 and 4 are gone from the live (scratch) copy: {remaining}")
        with sqlite3.connect(f"file:{os.path.join(tmp, backups[0])}?mode=ro", uri=True) as conn:
            backup_ids = [r[0] for r in conn.execute("SELECT rowid FROM events ORDER BY rowid")]
        check(backup_ids == [1, 2, 3, 4, 5], f"the backup still holds all 5 rows, taken before the delete: {backup_ids}")
        check(os.path.isfile(log_path), "the log file was created")
        with open(log_path, encoding="utf-8") as fh:
            log_line = fh.read()
        check("by=LO" in log_line and "removed=2" in log_line and "rowids=2,4" in log_line,
              f"the log line records who, how many, and which rowids: {log_line!r}")
    finally:
        cleanup(tmp)


def test_execute_with_no_matching_rowids_makes_no_backup_and_logs_nothing():
    db_path, tmp = make_scratch_db(fixture_rows(3))
    log_path = os.path.join(tmp, "remove_test_events.log")
    try:
        code, out, err = captured(tool.run, db_path, [9001], True, "LO", log_path)
        check(code == 0, f"exits 0 even though nothing matched: {code}")
        check("Nothing to remove" in out, f"says nothing matched: {out!r}")
        check(not any(".backup-" in f for f in os.listdir(tmp)), "no backup file appears")
        check(not os.path.exists(log_path), "nothing is logged when nothing changed")
        check(len(all_rows(db_path)) == 3, "all three fixture rows remain")
    finally:
        cleanup(tmp)


def test_execute_is_exact_other_rows_in_the_live_table_survive():
    """Adversarial: a scratch 'live' table carries rows this run must not
    touch (simulating real rows beside the fixture ones); only the named
    rowids disappear."""
    db_path, tmp = make_scratch_db(fixture_rows(8))
    try:
        code, out, err = captured(tool.run, db_path, [3, 6], True, "LO", os.path.join(tmp, "x.log"))
        check(code == 0, f"exits 0: {code}")
        remaining = [r[0] for r in all_rows(db_path)]
        check(remaining == [1, 2, 4, 5, 7, 8], f"every other row survives untouched: {remaining}")
    finally:
        cleanup(tmp)


# ── main(): argument wiring ────────────────────────────────────────────────

def test_main_rejects_a_malformed_rowid_before_touching_the_database():
    db_path, tmp = make_scratch_db(fixture_rows(2))
    before_bytes = open(db_path, "rb").read()
    try:
        code, out, err = captured(tool.main, ["--db", db_path, "--rowids", "not-a-number", "--execute", "--by", "LO"])
        check(code == 1, f"a bad rowid refuses before any database access: {code}")
        check(open(db_path, "rb").read() == before_bytes, "the database is untouched")
    finally:
        cleanup(tmp)


def test_main_end_to_end_with_rowids_file():
    db_path, tmp = make_scratch_db(fixture_rows(6))
    ids_path = os.path.join(tmp, "ids.txt")
    with open(ids_path, "w", encoding="utf-8") as fh:
        fh.write("# remove these two\n2\n5\n")
    log_path = os.path.join(tmp, "events.log")
    try:
        code, out, err = captured(
            tool.main,
            ["--db", db_path, "--rowids-file", ids_path, "--execute", "--by", "AT", "--log", log_path],
        )
        check(code == 0, f"end to end exits 0: {code}")
        remaining = [r[0] for r in all_rows(db_path)]
        check(remaining == [1, 3, 4, 6], f"rows named in the file are gone, nothing else: {remaining}")
        check(os.path.isfile(log_path), "the log named on the command line was used")
    finally:
        cleanup(tmp)


def test_main_defaults_never_touch_the_real_live_database():
    """The tool's own default --db/--log, exercised with no override at
    all, must resolve under the scratch VICARIUS_ROOT this test file set at
    import time, never the real platform install."""
    check(tool.vicarius_root() == os.environ["VICARIUS_ROOT"],
          "vicarius_root() reads the scratch override this suite installed")
    check(not tool.default_db_path().startswith("/mnt/rip/vicarius_drive"),
          f"the default db path is not the live install: {tool.default_db_path()}")
    check(not tool.default_log_path().startswith("/mnt/rip/vicarius_drive"),
          f"the default log path is not the live install: {tool.default_log_path()}")
    code, out, err = captured(tool.main, ["--rowids", "1"])  # no --db: uses the (scratch) default
    check(code == 1, f"a dry run against a default db that does not exist refuses cleanly: {code}")
    check("no database at" in err, f"names the missing scratch default, never a live path: {err!r}")


def main():
    print("REMOVE_TEST_EVENTS (T20261103-224609 round 2, N10):")
    for name, fn in [
        ("test_parse_rowids_from_list_and_file", test_parse_rowids_from_list_and_file),
        ("test_parse_rowids_rejects_empty_and_bad_values", test_parse_rowids_rejects_empty_and_bad_values),
        ("test_parse_rowids_missing_file", test_parse_rowids_missing_file),
        ("test_fetch_matching_rows_returns_exact_set_and_reports_missing", test_fetch_matching_rows_returns_exact_set_and_reports_missing),
        ("test_fetch_matching_rows_missing_database", test_fetch_matching_rows_missing_database),
        ("test_backup_database_is_byte_identical_and_named_with_initials", test_backup_database_is_byte_identical_and_named_with_initials),
        ("test_backup_database_missing_source_refuses", test_backup_database_missing_source_refuses),
        ("test_remove_rows_deletes_only_the_named_rowids", test_remove_rows_deletes_only_the_named_rowids),
        ("test_remove_rows_on_absent_rowids_is_a_harmless_zero", test_remove_rows_on_absent_rowids_is_a_harmless_zero),
        ("test_remove_rows_mixed_present_and_absent", test_remove_rows_mixed_present_and_absent),
        ("test_write_log_appends_one_line_with_every_field", test_write_log_appends_one_line_with_every_field),
        ("test_write_log_never_raises_when_the_folder_is_unwritable", test_write_log_never_raises_when_the_folder_is_unwritable),
        ("test_dry_run_changes_nothing", test_dry_run_changes_nothing),
        ("test_dry_run_is_the_default_even_with_by_given", test_dry_run_is_the_default_even_with_by_given),
        ("test_execute_without_by_refuses_and_changes_nothing", test_execute_without_by_refuses_and_changes_nothing),
        ("test_execute_with_by_backs_up_removes_and_logs", test_execute_with_by_backs_up_removes_and_logs),
        ("test_execute_with_no_matching_rowids_makes_no_backup_and_logs_nothing", test_execute_with_no_matching_rowids_makes_no_backup_and_logs_nothing),
        ("test_execute_is_exact_other_rows_in_the_live_table_survive", test_execute_is_exact_other_rows_in_the_live_table_survive),
        ("test_main_rejects_a_malformed_rowid_before_touching_the_database", test_main_rejects_a_malformed_rowid_before_touching_the_database),
        ("test_main_end_to_end_with_rowids_file", test_main_end_to_end_with_rowids_file),
        ("test_main_defaults_never_touch_the_real_live_database", test_main_defaults_never_touch_the_real_live_database),
    ]:
        run(name, fn)
    shutil.rmtree(_SCRATCH_ROOT, ignore_errors=True)
    print(f"\n{_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
