"""
Module: scripts/_code_block.py
Purpose: Give every writer of a VEGA project.json (training projects, the fish
    ablation) the one `code` block the orchestrator already builds, without a
    second builder: it loads scripts/pipeline_orchestrator/code_record.py by
    path and calls its build_code_block.
Inputs: the github_repo folder whose code made the project.
Outputs: one dict: repository, branch, commit, dirty, module_version,
    desktop_commit and error. Nothing is written and nothing raises.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

RECORD_REL = ("pipeline_orchestrator", "code_record.py")
LOADED_NAME = "vega_code_record"


def code_block_for(repo_dir: str | Path) -> dict[str, Any]:
    """Return the `code` block for a project made now by the code in `repo_dir`.

    Parameters:
        repo_dir: the github_repo folder (a str or a Path).

    Returns:
        build_code_block's dict; when code_record.py itself cannot be loaded,
        a block of None values whose `error` says why, so a project is still made.

    Example:
        state["code"] = code_block_for(_REPO_DIR)
    """
    path = Path(__file__).resolve().parent.joinpath(*RECORD_REL)
    try:
        spec = importlib.util.spec_from_file_location(LOADED_NAME, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.build_code_block(Path(repo_dir))
    except Exception as exc:  # a broken reader must never stop a project from being made
        block = {key: None for key in
                 ("repository", "branch", "commit", "dirty", "module_version", "desktop_commit")}
        block["error"] = f"the code record {path} could not be loaded: {type(exc).__name__}: {exc}"
        return block
