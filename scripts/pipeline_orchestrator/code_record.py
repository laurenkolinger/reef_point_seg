"""
Module: scripts/pipeline_orchestrator/code_record.py
Purpose: Build the `code` block a run folder stores when the run starts, so a
    run can be traced to the exact code that made it: repository, branch,
    commit (the full id), dirty, module_version and desktop_commit.
Inputs: the module clone (its git checkout and module.yaml); the shared
    reader <drive>/vicarius_ui_os/code_state.py, loaded by path (it imports
    nothing from the desktop, and this module imports nothing from the
    platform); the environment variables VICARIUS_ROOT and
    VICARIUS_DESKTOP_COMMIT.
Outputs: one plain dict. Nothing is written and nothing raises: whatever
    cannot be read is None and named in the block's `error` sentence.
"""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path
from typing import Callable, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
RULE_KEYS = ("repository", "branch", "commit", "dirty", "module_version", "desktop_commit")
DEFAULT_VICARIUS_ROOT = "/mnt/rip/vicarius_drive/vicarius"
CODE_STATE_REL = ("vicarius_ui_os", "code_state.py")
DESKTOP_COMMIT_ENV = "VICARIUS_DESKTOP_COMMIT"
DESKTOP_UNKNOWN = "this run was not started by the desktop, so desktop_commit is not known"
ERROR_SEPARATOR = "; "
# A full commit id: 40 hexadecimal characters (SHA-1) or 64 (SHA-256).
COMMIT_ID = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")


def reader_path(environ: Mapping[str, str]) -> Path:
    """Where the shared code_state.py sits: beside VICARIUS_ROOT, in the drive's vicarius_ui_os."""
    root = environ.get("VICARIUS_ROOT") or DEFAULT_VICARIUS_ROOT
    return Path(root).parent.joinpath(*CODE_STATE_REL)


def load_reader(path: Path) -> Optional[Callable[[str], dict]]:
    """Load `code_state` from the file at `path`, or return None when the file is not there.

    Raises:
        Exception: whatever executing the file raises; build_code_block turns it into a sentence.
    """
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("vega_shared_code_state", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.code_state


def build_code_block(folder: Path = REPO_ROOT, environ: Optional[Mapping[str, str]] = None) -> dict:
    """Return the run's `code` block: the six rule keys, then `error` (None or one or more sentences).

    Parameters:
        folder: the module clone the run's code comes from.
        environ: where VICARIUS_ROOT and VICARIUS_DESKTOP_COMMIT are read (os.environ when None).

    Example:
        build_code_block()["commit"]   # "5f9a364d26ff83c89883ee5fec268219a7a8da5a"
    """
    environ = os.environ if environ is None else environ
    block = {key: None for key in RULE_KEYS}
    errors: list[str] = []
    path = reader_path(environ)
    try:
        reader = load_reader(path)
        state = reader(str(folder)) if reader else None
    except Exception as exc:  # a broken reader must never stop a run; the reason goes into the record
        reader, state = None, None
        errors.append(f"the code reader {path} failed: {type(exc).__name__}: {exc}")
    if reader is None and not errors:
        errors.append(f"the code reader {path} does not exist, so the code was not read")
    if isinstance(state, dict):
        block.update({key: state.get(key) for key in RULE_KEYS[:-1]})
        if state.get("error"):
            errors.append(str(state["error"]))
    desktop = str(environ.get(DESKTOP_COMMIT_ENV, "")).strip()
    if COMMIT_ID.fullmatch(desktop):
        block["desktop_commit"] = desktop
    else:
        errors.append(DESKTOP_UNKNOWN)
    block["error"] = ERROR_SEPARATOR.join(errors) or None
    return block


def merge_code_block(record: dict, block: dict) -> dict:
    """Put `block` into record["code"], adding keys that are missing or None or empty; return the record.

    A key the desktop launcher already wrote is never removed or overwritten,
    unless its value is None or empty (the launcher could not read it then).
    A `code` value that is not a mapping is left alone and the block is not added.
    """
    existing = record.get("code")
    if existing is None:
        record["code"] = dict(block)
    elif isinstance(existing, dict):
        for key, value in block.items():
            if key == "error":
                value = _error_without_stale_desktop_sentence(value, existing.get("desktop_commit"))
            if existing.get(key) in (None, ""):
                existing[key] = value
    return record


def _error_without_stale_desktop_sentence(error: Optional[str], desktop_commit: Optional[str]) -> Optional[str]:
    """Drop the "desktop_commit is not known" sentence from `error` when the record's desktop_commit is set.

    The launcher knows the desktop's commit even when this process's environment does not,
    so the sentence would contradict the record. Other sentences stay; returns None when none remain.
    """
    if not error or desktop_commit in (None, ""):
        return error
    kept = [part for part in error.split(ERROR_SEPARATOR) if part != DESKTOP_UNKNOWN]
    return ERROR_SEPARATOR.join(kept) or None
