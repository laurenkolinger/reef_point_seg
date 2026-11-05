"""
Thin bridge between the orchestrator and the VICARIUS event stream.

Emits process_start / process_end / user_note events via the VICARIUS
Python API (vicarius_log.VICARIUSLog). Degrades to no-ops when:
  - config/pipeline.yaml has `vicarius.enabled: false`, OR
  - the VICARIUS logging library is not importable, OR
  - initialization of the VICARIUSLog singleton raises.

Also writes the platform's own .meta.json sidecar beside a step's declared
outputs (sidecars_for), since this launcher module's steps never reach the
generic runner's _finalize_job pass.

Public API used by app.py:
    process_start(step_name, purpose, inputs=None, notes="") -> Optional[event_id]
    process_end(step_name, parent_event_id, status, duration_sec, outputs=None, notes="")
    note(message, study=None)
    sidecars_for(step, step_folder, project_dir, project_id)
"""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any, Optional

import yaml

from orchestrator_config import PATHS, REPO_DIR, VICARIUS


_log: Optional[Any] = None
_MODULE: str = VICARIUS.get("module_name", "reef_point_seg")
_STUDY: str = VICARIUS.get("study_default", "")
_ENABLED: bool = bool(VICARIUS.get("enabled", False))

# -- sidecar generation (T20260422-204006) -----------------------------------

# _METADATA/sidecar/generate.py, imported by file path the way
# model_card_hook.load_card_modules imports the model-card writer: this
# module lives outside the orchestrator's own package.
_SIDECAR_GENERATOR_RELATIVE = ("_METADATA", "sidecar", "generate.py")
_DEFAULT_VICARIUS_ROOT = "/mnt/rip/vicarius_drive/vicarius"
# A module.yaml path_template scoped to one project's own folder (as opposed
# to a cross-project store such as _mask_registry or _expert_id_library).
_PROJECT_TEMPLATE_PREFIX = "${projects_dir}/{project_id}/"
# The first slice of T20260422-204006: the literal, per-project files a step
# writes straight into its own folder. A path_template still carrying a
# placeholder beyond {project_id} (a run name, a year) is a future slice.
_SIDECAR_EXTENSIONS = (".csv", ".json", ".pdf")


def _init():
    global _log
    if not _ENABLED or _log is not None:
        return
    lib_path = PATHS.get("vicarius_logging_lib", "")
    if not lib_path or not os.path.isdir(lib_path):
        print(f"[vicarius_bridge] lib path missing ({lib_path}) — disabled", file=sys.stderr)
        return
    if lib_path not in sys.path:
        sys.path.insert(0, lib_path)
    try:
        from vicarius_log import VICARIUSLog  # type: ignore
        _log = VICARIUSLog()
    except Exception as exc:
        print(f"[vicarius_bridge] disabled ({exc})", file=sys.stderr)


_init()


def is_enabled() -> bool:
    return _log is not None


def process_start(step_name: str, purpose: str,
                  inputs=None, notes: str = ""):
    """Record a process_start event. Returns the event_id for later linking."""
    if _log is None:
        return None
    try:
        return _log.process_start(
            module=f"{_MODULE}.{step_name}",
            purpose=purpose,
            study=_STUDY or None,
            inputs=inputs or [],
            notes=notes,
        )
    except Exception as exc:
        print(f"[vicarius_bridge] process_start failed: {exc}", file=sys.stderr)
        return None


def process_end(step_name: str, parent_event_id, status: str,
                duration_sec: float, outputs=None, notes: str = ""):
    """Record a process_end event, linked to the matching process_start."""
    if _log is None:
        return
    try:
        _log.process_end(
            module=f"{_MODULE}.{step_name}",
            status=status,
            duration_sec=duration_sec,
            parent_event_id=parent_event_id,
            outputs=outputs or [],
            notes=notes,
        )
    except Exception as exc:
        print(f"[vicarius_bridge] process_end failed: {exc}", file=sys.stderr)


def note(message: str, study: Optional[str] = None):
    """Record a user_note event."""
    if _log is None:
        return
    try:
        _log.user_note(message, study=study or _STUDY or None)
    except Exception as exc:
        print(f"[vicarius_bridge] note failed: {exc}", file=sys.stderr)


def _vicarius_root() -> str:
    """The platform tree, from VICARIUS_ROOT when set, else the default install."""
    return os.environ.get("VICARIUS_ROOT") or _DEFAULT_VICARIUS_ROOT


def _load_sidecar_generator():
    """Import the platform sidecar generator (_METADATA/sidecar/generate.py) by path.

    Returns:
        The generate module, with generate_sidecar() ready to call.
    Raises:
        ImportError naming the path when the file is missing, or when the
        module's own import chain (PyYAML, vicarius_ui_os.dictionary_store)
        fails to load.
    """
    path = os.path.join(_vicarius_root(), *_SIDECAR_GENERATOR_RELATIVE)
    if not os.path.isfile(path):
        raise ImportError(f"the platform sidecar generator is not at {path}")
    spec = importlib.util.spec_from_file_location("vicarius_sidecar_generate_for_vega", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load the sidecar generator at {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)  # type: ignore[union-attr]
    except Exception as exc:
        raise ImportError(f"the sidecar generator at {path} failed to load: {exc}") from exc
    return module


def _module_yaml_outputs(repo_dir: str) -> list:
    """This module's own module.yaml ``outputs:`` list; [] when unreadable.

    Parameters:
        repo_dir: the module clone root (orchestrator_config.REPO_DIR).
    Returns:
        The list of output mappings, or [] on any read or parse failure
        (reported to stderr, never raised: a damaged module.yaml must not
        stop a step from completing).
    """
    path = os.path.join(repo_dir, "module.yaml")
    try:
        with open(path, encoding="utf-8") as fh:
            doc = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError) as exc:
        print(f"[vicarius_bridge] sidecars skipped: {path} unreadable ({exc})", file=sys.stderr)
        return []
    outputs = doc.get("outputs")
    return outputs if isinstance(outputs, list) else []


def _step_output_path(entry: dict, step_folder: str, project_dir: str) -> Optional[str]:
    """The on-disk file one module.yaml output entry names for one step, or
    None when the entry does not apply.

    An entry does not apply when: its path_template is not scoped to one
    project's own folder (a cross-project store such as _mask_registry); the
    template names a folder, not a file (trailing "/"); the template's first
    path segment after {project_id} is not this step's own folder; the
    remainder still carries a placeholder this call cannot fill (a run name,
    a year); or the resolved extension is not one this first slice covers.
    This mirrors the "resolve the path_template, skip when it still holds a
    placeholder or the file does not exist" rule _METADATA/sidecar/README.md
    documents for the generic runner's own sidecar hook.

    Parameters:
        entry: one module.yaml outputs[] mapping (dataset, path_template).
        step_folder: this step's own folder name (project_manager.STEP_DIRS value).
        project_dir: the open project's absolute folder.
    Returns:
        The absolute candidate path (not checked for existence here), or None.
    """
    template = entry.get("path_template")
    if not isinstance(template, str) or not template.startswith(_PROJECT_TEMPLATE_PREFIX):
        return None
    rest = template[len(_PROJECT_TEMPLATE_PREFIX):]
    if rest.endswith("/"):
        return None  # a folder output; a sidecar hashes one file
    first_seg, _, tail = rest.partition("/")
    if first_seg != step_folder or not tail:
        return None  # another step's output, or the template names no file
    if "{" in tail:
        return None  # an unresolved placeholder (a run name, a year): next slice
    if os.path.splitext(tail)[1].lower() not in _SIDECAR_EXTENSIONS:
        return None
    return os.path.join(project_dir, step_folder, tail)


def sidecars_for(step, step_folder: str, project_dir: str, project_id: str) -> None:
    """Write a .meta.json sidecar beside every output this module declares for one finished step.

    Reads this module's own module.yaml outputs: list and, for each entry
    scoped to this project and this step's own folder with no unresolved
    placeholder, hands the real file to the platform sidecar generator
    (_METADATA/sidecar/generate.py, T20260929-123824). A folder output (the
    YOLO training set, a standalone session, a composite export) and an
    output still keyed by a run name or a year are skipped this slice; VEGA
    is a launcher module, so its steps never reach the generic runner's own
    _finalize_job sidecar pass, which is why this call exists here instead.
    Never raises: a missing descriptor, an unreadable module.yaml, or a
    generator import failure is printed to stderr and skipped, so a sidecar
    problem can never fail the step it describes.

    Parameters:
        step: the step key that just finished ("1" through "8").
        step_folder: that step's own folder name (project_manager.STEP_DIRS[str(step)]).
        project_dir: the open project's absolute folder.
        project_id: the open project's id, folded into the sidecar's job_id.
    Returns:
        None.

    Example:
        sidecars_for("1", "step1_makeAllPoints", "/.../26-10-30_fx", "26-10-30_fx")
        writes step1_makeAllPoints/all_points.csv.meta.json when all_points.csv
        is on disk there.
    """
    if not step_folder or not project_dir:
        return
    outputs = _module_yaml_outputs(REPO_DIR)
    if not outputs:
        return
    try:
        generator = _load_sidecar_generator()
    except ImportError as exc:
        print(f"[vicarius_bridge] sidecars skipped: {exc}", file=sys.stderr)
        return
    job_id = f"{project_id}-step{step}"
    for entry in outputs:
        if not isinstance(entry, dict) or not entry.get("dataset"):
            continue
        path = _step_output_path(entry, step_folder, project_dir)
        if path is None or not os.path.isfile(path):
            continue
        try:
            generator.generate_sidecar(path, entry["dataset"], job_id=job_id,
                                       module=_MODULE, step=int(step))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"[vicarius_bridge] sidecar not written for {path}: {exc}", file=sys.stderr)
