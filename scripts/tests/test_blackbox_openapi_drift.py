"""Module: scripts/tests/test_blackbox_openapi_drift.py

Purpose: Every route blackbox/openapi.yaml declares, path and method, must exist
         in the real orchestrator's own URL map, so the black-box kit's contract
         can never silently drift from the app it claims to describe.
Inputs:  blackbox/openapi.yaml (read as text, never imported) and the Flask
         app's url_map, built by importing app.py the way every other house
         test in this module does.
Outputs: PASS and exit 0, or the missing routes and exit 1.
Usage:   env/bin/python scripts/tests/test_blackbox_openapi_drift.py [spec path]
         (the optional argument checks another spec file, for testing this test).

Isolation: importing app.py reads config/pipeline.yaml at import and, with the
module's own config, would start event logging into the live platform event
database and point every path at the live project folder. Before the import,
this test therefore writes a copy of the config into a throwaway folder with
event logging off and every data path inside that folder, and points
TCRMP_CONFIG_PATH, VICARIUS_ROOT, VICARIUS_LOCKS_PATH and
VEGA_BACKEND_TOKEN_PATH there (TCRMP_MODULE_YAML_PATH keeps naming this
repository's module.yaml, which the import only reads). CUDA_VISIBLE_DEVICES is emptied so the import's
graphics card probe sees no card. The folder is removed when the test ends.
"""
import os
import re
import shutil
import sys
import tempfile

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
_ORCHESTRATOR_DIR = os.path.join(_REPO_ROOT, "scripts", "pipeline_orchestrator")
_SPEC_PATH = os.path.join(_REPO_ROOT, "blackbox", "openapi.yaml")
_CONFIG_SOURCE = os.path.join(_REPO_ROOT, "config", "pipeline.yaml")
_HTTP_METHODS = ("get", "post", "put", "patch", "delete")
_VARIABLE_SEGMENT = re.compile(r"\{[^}]+\}|<[^>]+>")
# Data paths the import may read or create, each sent into the throwaway folder
# (the same set blackbox/profile.yaml redirects for the launcher's instance).
_REDIRECTED_PATHS = (
    "supporting_data_dir", "projects_dir", "all_points_csv", "master_codes_csv",
    "duplicate_master_codes", "cpc_all_dir", "tcrmp_cvr_dir", "model_weights_dir",
    "sam3_conda_env", "vicarius_root", "vicarius_logging_lib", "review_dir",
)


def _shape(path):
    """path with every {var} or <var> segment folded to '*', for a structural
    match that ignores an OpenAPI {preset_id} versus a Flask <path:preset_id>."""
    return tuple(_VARIABLE_SEGMENT.sub("*", segment) for segment in path.strip("/").split("/"))


def _spec_routes(spec_path):
    """Every (path shape, METHOD) pair the spec declares."""
    with open(spec_path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    return {(_shape(path), method.upper()): f"{method.upper()} {path}"
            for path, item in spec["paths"].items()
            for method in item if method in _HTTP_METHODS}


def _isolate(scratch):
    """Write the isolated config copy under scratch and set the environment the
    import reads. The ${repo_root} placeholders are filled with this repository
    first, because the loader derives repo_root from the config file's own
    location, which is now the throwaway folder."""
    with open(_CONFIG_SOURCE, encoding="utf-8") as fh:
        config = yaml.safe_load(fh.read().replace("${repo_root}", _REPO_ROOT))
    for key in _REDIRECTED_PATHS:
        config["paths"][key] = os.path.join(scratch, "data", key)
    config.setdefault("vicarius", {})["enabled"] = False
    config_path = os.path.join(scratch, "config", "pipeline.yaml")
    os.makedirs(os.path.dirname(config_path))
    with open(config_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(config, fh)
    os.environ.update({
        "TCRMP_CONFIG_PATH": config_path,
        "VICARIUS_ROOT": os.path.join(scratch, "root"),
        "VICARIUS_LOCKS_PATH": os.path.join(scratch, "root", "module_locks.json"),
        "VEGA_BACKEND_TOKEN_PATH": os.path.join(scratch, "root", "backend_token"),
        "TCRMP_MODULE_YAML_PATH": os.path.join(_REPO_ROOT, "module.yaml"),
        "CUDA_VISIBLE_DEVICES": "",
    })


def main(spec_path=_SPEC_PATH):
    """Compare spec_path's routes with the app's URL map; exit 1 naming any missing route."""
    scratch = tempfile.mkdtemp(prefix="vega_openapi_drift_")
    try:
        _isolate(scratch)
        sys.path.insert(0, _ORCHESTRATOR_DIR)
        from app import create_app  # noqa: E402  (after the environment is isolated)
        live = {(_shape(rule.rule), method)
                for rule in create_app().url_map.iter_rules()
                for method in rule.methods}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    declared = _spec_routes(spec_path)
    missing = sorted(label for key, label in declared.items() if key not in live)
    if missing:
        print(f"FAIL: {spec_path} names routes absent from the app's URL map: {missing}")
        sys.exit(1)
    print(f"PASS: all {len(declared)} routes of {spec_path} exist in the app's URL map")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else _SPEC_PATH)
