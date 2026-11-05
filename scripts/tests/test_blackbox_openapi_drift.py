"""Module: scripts/tests/test_blackbox_openapi_drift.py

Purpose: Every path blackbox/openapi.yaml declares must exist in the real
         orchestrator's own URL map, so the black-box kit's contract can
         never silently drift from the app it claims to describe.
Inputs:  blackbox/openapi.yaml (read as text, never imported) and the Flask
         app's url_map, built the same way every other house test in this
         module imports app.py directly.
Outputs: PASS and exit 0, or the missing paths and exit 1.
"""
import os
import re
import sys

import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, os.path.join(_REPO_ROOT, "scripts", "pipeline_orchestrator"))
from app import create_app  # noqa: E402

_VARIABLE_SEGMENT = re.compile(r"\{[^}]+\}|<[^>]+>")


def _shape(path):
    """path with every {var} or <var> segment folded to '*', for a structural
    match that ignores an OpenAPI {preset_id} versus a Flask <path:preset_id>."""
    return tuple(_VARIABLE_SEGMENT.sub("*", segment) for segment in path.strip("/").split("/"))


def main():
    spec_path = os.path.join(_REPO_ROOT, "blackbox", "openapi.yaml")
    with open(spec_path, encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)
    live_shapes = {_shape(rule.rule) for rule in create_app().url_map.iter_rules()}
    missing = [path for path in spec["paths"] if _shape(path) not in live_shapes]
    if missing:
        print(f"FAIL: blackbox/openapi.yaml names paths absent from the app's URL map: {missing}")
        sys.exit(1)
    print(f"PASS: all {len(spec['paths'])} blackbox/openapi.yaml paths exist in the app's URL map")


if __name__ == "__main__":
    main()
