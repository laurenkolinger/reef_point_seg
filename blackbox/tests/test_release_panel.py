"""Module: blackbox/tests/test_release_panel.py

Purpose: The Decide + Release panel's six routes through the real HTTP API of
         the throwaway instance: the records list answers in its documented
         shape, the releases folder the instance uses is inside the run
         folder, and each write route refuses a malformed or empty request
         with one sentence that names no command, writing nothing.
Inputs:  the client and run_dir fixtures the plugin provides.
Outputs: pass or fail.

The instance's paths.decisions_releases_dir is {run}/data/release_home
(profile.yaml), so nothing here can reach VEGA's data home.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

COMMAND = re.compile(r"\.py\b|(^|\s)--[a-z]|\bpython\b|\bgit\b")
OWNER = "ZZ"


def _files(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()) if root.exists() else []


def _refused(reply, status: int, words: list[str]) -> str:
    assert reply.status_code == status, (reply.status_code, reply.text)
    message = reply.json()["error"]
    assert all(w in message for w in words), message
    assert not COMMAND.search(message), f"a refusal names a command: {message}"
    return message


def test_records_and_releases_answer_in_their_shape_inside_the_run(client, run_dir):
    raw = client.get_httpx_client()
    listed = raw.get("/release/api/records", params={"owner": OWNER})
    assert listed.status_code == 200, listed.text
    body = listed.json()
    assert body["owner"] == OWNER
    for key in ("records", "kinds", "labels", "sources", "carried_from", "decided", "undecided"):
        assert key in body, key
    assert body["decided"] + body["undecided"] == len(body["records"])
    assert all({"key", "scope", "kind", "decision"} <= set(r) for r in body["records"])
    assert all(k["words"] and k["choices"] for k in body["kinds"].values())

    shelves = raw.get("/release/api/releases")
    assert shelves.status_code == 200, shelves.text
    answer = shelves.json()
    assert answer["releases"] == [] and answer["freezes"] == []
    assert Path(answer["home"]).resolve().is_relative_to(Path(run_dir).resolve()), answer["home"]


def test_each_write_refuses_in_one_sentence_and_writes_nothing(client, run_dir):
    raw = client.get_httpx_client()
    home = Path(raw.get("/release/api/releases").json()["home"])
    before = _files(home)
    _refused(raw.get("/release/api/records", params={"owner": "lo"}), 400, ["capital"])
    _refused(raw.post("/release/api/decisions", json={"owner": OWNER, "by": "", "decisions": []}), 400, ["initials"])
    _refused(raw.post("/release/api/decisions", json={"owner": OWNER, "by": "AB", "decisions": "all"}), 400,
             ["list of decisions"])
    _refused(raw.post("/release/api/build", json={"owner": OWNER, "scopes": []}), 400, ["Tick"])
    _refused(raw.post("/release/api/freeze", json={"releases": [], "classes": ["PA"], "version": "v1", "by": "AB"}),
             400, ["Tick"])
    _refused(raw.post("/release/api/freeze", data="not json", headers={"Content-Type": "text/plain"}), 400,
             ["form"])
    _refused(raw.get("/release/api/verify", params={"freeze": "nothing.json"}), 404, ["nothing.json"])
    _refused(raw.get("/release/api/verify", params={"freeze": "../outside.json"}), 404, [])
    assert _files(home) == before, "a refusal wrote nothing"
