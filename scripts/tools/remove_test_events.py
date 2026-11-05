#!/usr/bin/env python3
"""Module: scripts/tools/remove_test_events.py

Purpose: Remove specific rows from the live VICARIUS event database
(VICARIUS_ROOT/_logging/db/vicarius_events.db) by exact rowid. The repair
tool for T20261103-224609 round 2 (review note N10): VEGA's house test
suites wrote fixture process_start / process_end / user_note rows into the
live database, because scripts/tests/_isolation.py did not redirect
VICARIUS_ROOT before the fix that accompanies this tool. This tool never
decides what to remove on its own: the caller supplies the exact rowids
(from a file, one per line, or on the command line), and nothing outside
that list is ever touched. Dry run by default: with no --execute, it only
reads and lists what matches. A real removal always backs up the whole
database first, is signed with the operator's initials, and is logged.

Inputs: --db (the database path, default the live install, from
    VICARIUS_ROOT), --rowids and/or --rowids-file (the exact rows to act
    on), --by (initials signing the removal, required with --execute),
    --execute (without it, nothing is written).
Outputs: with --execute: a timestamped backup of the database made before
    any delete (<db>.backup-<YYYYMMDD-HHMMSS>-<initials>), the named rows
    removed from the events table, and one line appended to the log
    (default beside the database) naming who, when, how many, which
    rowids, and where the backup is. Without --execute: stdout only.

Run (preview, the default; safe against the real live database):
    env/bin/python scripts/tools/remove_test_events.py --rowids-file ids.txt
Run (the real removal; decide to run this, do not run it as part of a
    build or a test; it is here for Lauren to run herself):
    env/bin/python scripts/tools/remove_test_events.py \
        --rowids-file ids.txt --execute --by LO
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
from datetime import datetime, timedelta, timezone

SCRIPT_VERSION = "1.0.0"
AST = timezone(timedelta(hours=-4))
# The real platform install, matching every other tool in this codebase that
# falls back on a hardcoded VICARIUS_ROOT (vicarius_log.py, lock_status.py,
# model_card_hook.py, vicarius_bridge.py, scripts/tests/_isolation.py).
DEFAULT_VICARIUS_ROOT = "/mnt/rip/vicarius_drive/vicarius"
EVENTS_TABLE = "events"


class RemovalError(Exception):
    """A reason this tool refused to go ahead, in a sentence an operator can act on."""


def vicarius_root() -> str:
    """The platform tree, from VICARIUS_ROOT when set, else the default install."""
    return os.environ.get("VICARIUS_ROOT") or DEFAULT_VICARIUS_ROOT


def default_db_path() -> str:
    """The live event database path: VICARIUS_ROOT/_logging/db/vicarius_events.db."""
    return os.path.join(vicarius_root(), "_logging", "db", "vicarius_events.db")


def default_log_path() -> str:
    """Where every real removal is recorded, beside the database it acts on."""
    return os.path.join(vicarius_root(), "_logging", "db", "remove_test_events.log")


def now_ast() -> str:
    """The current time, VICARIUS-stamped: AST, 24-hour, with the zone named."""
    return datetime.now(AST).strftime("%Y-%m-%d %H:%M:%S AST")


def parse_rowids(raw_list, raw_file):
    """Parse and validate the exact rowids to act on.

    Parameters:
        raw_list: an iterable of strings (from --rowids on the command line).
        raw_file: a path to a file of one rowid per line, "#" starting a
            trailing comment, blank lines ignored; or None.
    Returns:
        list[int]: the rowids, sorted, duplicates removed.
    Raises:
        RemovalError: no rowids were given, or a token is not a positive
            whole number.
    """
    tokens = list(raw_list or [])
    if raw_file:
        try:
            with open(raw_file, encoding="utf-8") as fh:
                for line in fh:
                    line = line.split("#", 1)[0].strip()
                    if line:
                        tokens.append(line)
        except OSError as exc:
            raise RemovalError(f"{raw_file} could not be read: {exc}")
    if not tokens:
        raise RemovalError("no rowids given: pass --rowids, --rowids-file, or both")
    rowids = []
    for tok in tokens:
        try:
            value = int(tok)
        except (TypeError, ValueError):
            raise RemovalError(f"{tok!r} is not a whole-number rowid")
        if value <= 0:
            raise RemovalError(f"{tok!r} is not a positive rowid")
        rowids.append(value)
    return sorted(set(rowids))


def fetch_matching_rows(db_path, rowids):
    """Read, read-only, the events rows whose rowid is in ``rowids``.

    Parameters:
        db_path: the database file.
        rowids: the exact rowids to look up.
    Returns:
        list[tuple]: (rowid, timestamp, event_type, text) in rowid order,
        one row per rowid that actually exists; a rowid with no matching
        row is simply absent here (the caller reports that separately).
    Raises:
        RemovalError: the database is missing, or the query failed (for
            example the events table does not exist).
    """
    if not os.path.isfile(db_path):
        raise RemovalError(f"no database at {db_path}")
    placeholders = ",".join("?" * len(rowids))
    try:
        uri = f"file:{db_path}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=5) as conn:
            cur = conn.execute(
                f"SELECT rowid, timestamp, event_type, "
                f"COALESCE(context_notes, context_purpose, '') "
                f"FROM {EVENTS_TABLE} WHERE rowid IN ({placeholders}) ORDER BY rowid",
                rowids,
            )
            return cur.fetchall()
    except sqlite3.Error as exc:
        raise RemovalError(f"{db_path} could not be queried: {exc}")


def backup_database(db_path, by):
    """Copy the whole database file to a timestamped backup beside it.

    Parameters:
        db_path: the database to back up.
        by: the initials signing this removal, folded into the backup's
            name so a reader can tell who made it without opening the log.
    Returns:
        str: the backup file's path.
    Raises:
        RemovalError: the copy failed, or the backup's size does not match
            the source's (a short write, a full disk): nothing is deleted
            when the backup cannot be trusted.
    """
    stamp = datetime.now(AST).strftime("%Y%m%d-%H%M%S")
    backup_path = f"{db_path}.backup-{stamp}-{by}"
    try:
        shutil.copy2(db_path, backup_path)
    except OSError as exc:
        raise RemovalError(f"backup to {backup_path} failed: {exc}")
    source_size = os.path.getsize(db_path)
    backup_size = os.path.getsize(backup_path)
    if backup_size != source_size:
        raise RemovalError(
            f"backup {backup_path} is {backup_size} bytes, the source is "
            f"{source_size}; refusing to delete anything until the backup is trustworthy")
    return backup_path


def remove_rows(db_path, rowids):
    """Delete exactly the given rowids from the events table.

    One DELETE statement, committed once: SQLite's own transaction either
    applies every matching row or none, so a failure here leaves the
    database exactly as the backup recorded it.

    Parameters:
        db_path: the database to modify. The caller has already backed it up.
        rowids: the exact rowids to remove.
    Returns:
        int: the number of rows actually deleted (at most len(rowids); a
        rowid already absent is not an error, just not counted).
    Raises:
        RemovalError: the delete failed.
    """
    placeholders = ",".join("?" * len(rowids))
    try:
        with sqlite3.connect(db_path, timeout=30) as conn:
            cur = conn.execute(f"DELETE FROM {EVENTS_TABLE} WHERE rowid IN ({placeholders})", rowids)
            conn.commit()
            return cur.rowcount
    except sqlite3.Error as exc:
        raise RemovalError(f"delete on {db_path} failed: {exc}")


def write_log(log_path, by, db_path, backup_path, rowids, removed_count):
    """Append one line recording a real removal.

    Never raises: a log write that fails must not hide that the removal
    itself already succeeded, so the line is printed to stderr instead.

    Parameters:
        log_path: the log file to append to (created, with its parent
            folder, if missing).
        by: the initials signing the removal.
        db_path: the database that was modified.
        backup_path: the backup made immediately before the delete.
        rowids: the full list of rowids that were requested.
        removed_count: how many of them were actually present and removed.
    Returns:
        None.
    """
    line = (f"{now_ast()}\tby={by}\tdb={db_path}\tbackup={backup_path}\t"
            f"requested={len(rowids)}\tremoved={removed_count}\t"
            f"rowids={','.join(str(r) for r in rowids)}\n")
    try:
        parent = os.path.dirname(log_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(line)
    except OSError as exc:
        sys.stderr.write(f"removal succeeded but the log at {log_path} could not be written: {exc}\n")
        sys.stderr.write(line)


def _print_preview(db_path, rowids, found):
    """Print the dry-run / pre-delete listing shared by both modes."""
    found_ids = {row[0] for row in found}
    missing = [r for r in rowids if r not in found_ids]
    print(f"Database: {db_path}")
    print(f"remove_test_events.py version {SCRIPT_VERSION}")
    print(f"Rowids requested: {len(rowids)}; found: {len(found)}; not present: {len(missing)}")
    for rowid, timestamp, event_type, text in found:
        print(f"  {rowid}\t{timestamp}\t{event_type}\t{text}")
    if missing:
        print(f"Not present (already removed, or never existed): {missing}")
    return missing


def run(db_path, rowids, execute, by, log_path):
    """Do the work main() wires to argparse: preview, or back up + delete + log.

    Parameters:
        db_path: the database to act on.
        rowids: the exact rowids, already parsed and validated.
        execute: when False (the default), read-only: list what matches
            and change nothing.
        by: the initials signing the removal; required when execute is True.
        log_path: where a real removal is recorded.
    Returns:
        int: a process exit code (0 on success, 1 on a refusal).
    """
    if execute and not by:
        print("Refused: --execute requires --by <initials>: every real removal is signed.", file=sys.stderr)
        return 1
    try:
        found = fetch_matching_rows(db_path, rowids)
    except RemovalError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    _print_preview(db_path, rowids, found)

    if not execute:
        print("\nDRY RUN: nothing was changed. Pass --execute --by <initials> to remove these rows for real.")
        return 0
    if not found:
        print("\nNothing to remove: none of the given rowids are present. No backup was made.")
        return 0

    try:
        backup_path = backup_database(db_path, by)
        print(f"\nBackup written: {backup_path}")
        removed = remove_rows(db_path, rowids)
    except RemovalError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    print(f"Removed {removed} row(s).")
    write_log(log_path, by, db_path, backup_path, rowids, removed)
    print(f"Logged to {log_path}")
    return 0


def main(argv=None):
    """Parse arguments and run. Returns a process exit code."""
    parser = argparse.ArgumentParser(
        description="Remove exact rows from the VICARIUS event database by rowid. "
                    "Dry run by default: lists what matches and changes nothing.")
    parser.add_argument("--db", default=None, help="database path (default: the live install)")
    parser.add_argument("--rowids", nargs="*", default=[], metavar="ROWID",
                        help="rowids to remove, space separated")
    parser.add_argument("--rowids-file", default=None, metavar="PATH",
                        help="a file of one rowid per line (# comments and blank lines ignored)")
    parser.add_argument("--execute", action="store_true",
                        help="actually back up and delete; without this flag, preview only")
    parser.add_argument("--by", default=None, metavar="INITIALS",
                        help="initials signing this removal (required with --execute)")
    parser.add_argument("--log", default=None, metavar="PATH",
                        help="log path (default: beside the database)")
    args = parser.parse_args(argv)

    db_path = args.db or default_db_path()
    log_path = args.log or default_log_path()
    try:
        rowids = parse_rowids(args.rowids, args.rowids_file)
    except RemovalError as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return 1
    return run(db_path, rowids, args.execute, args.by, log_path)


if __name__ == "__main__":
    sys.exit(main())
