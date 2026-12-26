"""Module: blackbox/tests/test_lock_gate.py

Purpose: The module lock, end to end through the real HTTP gate. The test
         marks reef_point_seg locked in the throwaway instance's own lock
         registry ({run}/root/_METADATA/module_locks.json, the file
         VICARIUS_LOCKS_PATH names in profile.yaml), and checks the platform
         contract: an API call answers 423 with the lock sentence, a person
         opening a page gets the lock page with its mailto, a write is
         refused before it runs, and a request carrying a made-up backend key
         is still refused, because the instance holds no key file at all. The
         registry is put back to unlocked afterwards, and the instance must
         answer normally again.
Inputs:  the client and expose fixtures, the kit's expected.json.
Outputs: pass or fail.

Only the run folder's copy of the registry is written. The live registry is
on the profile's guard list, so a change there fails the whole run.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from reef_point_seg_client.api.project import get_project_state

pytestmark = pytest.mark.smoke

MODULE_SLUG = "reef_point_seg"
BACKEND_HEADER = "X-VEGA-Backend-Token"
MADE_UP_KEY = "0" * 64


def _registry(expose) -> Path:
    """The run's own lock registry, which the instance reads fresh on every request."""
    path = Path(expose["BLACKBOX_ROOT"]) / "_METADATA" / "module_locks.json"
    assert path.is_file(), f"the run's lock registry is missing: {path}"
    return path


def _set_locked(path: Path, locked: bool) -> None:
    """Write `locked` for reef_point_seg into the run's registry, keeping every other key."""
    data = json.loads(path.read_text(encoding="utf-8"))
    data["locks"][MODULE_SLUG]["locked"] = locked
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def test_locked_module_refuses_api_pages_writes_and_a_made_up_key(client, expose, expected):
    want = expected["lock"]
    registry = _registry(expose)
    raw = client.get_httpx_client()
    _set_locked(registry, True)
    try:
        state = get_project_state.sync_detailed(client=client)
        assert state.status_code == want["status"]
        assert json.loads(state.content) == {"error": want["error"], "message": want["message"]}

        page = raw.get("/", headers={"Accept": "text/html"})
        assert page.status_code == 200
        assert want["page_text"] in page.text
        assert want["mailto"] in page.text

        write = raw.post("/api/project/open", json={"project_dir": "/nowhere"})
        assert write.status_code == want["status"]
        assert write.json()["error"] == want["error"]

        keyed = raw.get("/api/project/state", headers={BACKEND_HEADER: MADE_UP_KEY})
        assert keyed.status_code == want["status"]
    finally:
        _set_locked(registry, False)

    reopened = get_project_state.sync_detailed(client=client)
    assert reopened.status_code == 200
    assert "loaded" in json.loads(reopened.content)
