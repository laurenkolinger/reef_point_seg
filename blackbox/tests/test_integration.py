"""Module: blackbox/tests/test_integration.py

Purpose: Integration coverage for VEGA's (reef_point_seg) one write route in
         this kit's scope, POST /api/project/open, on the throwaway instance
         only. One flow opens a project the test mints inside the run folder,
         reads it back through GET /api/project/state, and checks that every
         file the instance wrote for it is inside that project folder. A
         second test covers the documented refusal shapes.
Inputs:  the client fixture the plugin provides, plus this kit's own
         conftest.py fixtures (new_project, projects_dir, run_dir).
Outputs: pass or fail per test.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from reef_point_seg_client.api.project import get_project_state, open_project
from reef_point_seg_client.models import ProjectOpenRequest

pytestmark = pytest.mark.integration


def _files_under(root: Path) -> dict[str, float]:
    """{relative path: modification time} for every file under root."""
    return {str(p.relative_to(root)): p.stat().st_mtime for p in root.rglob("*") if p.is_file()}


def test_open_then_read_state_writes_only_inside_the_project(client, new_project, projects_dir, run_dir):
    project = Path(new_project)
    others_before = {k: v for k, v in _files_under(projects_dir).items()
                     if not k.startswith(project.name + "/")}

    reply = open_project.sync_detailed(client=client, body=ProjectOpenRequest(project_dir=new_project))
    assert reply.status_code == 200
    body = json.loads(reply.content)
    assert body["success"] is True
    opened = body["state"]
    assert opened["id"] == opened["name"]
    assert opened["current_step"] == 1
    assert opened["is_training_project"] is False
    assert Path(opened["project_dir"]).resolve() == project.resolve()
    assert Path(opened["project_dir"]).resolve().is_relative_to(run_dir.resolve())
    # The open pass writes every one of the 8 steps back, pending, in the
    # shape the fixture minted it.
    assert sorted(opened["steps"].keys()) == [str(n) for n in range(1, 9)]
    assert all(step["status"] == "pending" for step in opened["steps"].values())

    state = get_project_state.sync_detailed(client=client)
    assert state.status_code == 200
    read_back = json.loads(state.content)
    assert read_back["loaded"] is True
    assert read_back["state"]["project_dir"] == opened["project_dir"]
    assert read_back["state"]["id"] == opened["id"]

    # Nothing outside the opened project changed in the projects folder, and
    # the project.json on disk is the one the instance answers with.
    others_after = {k: v for k, v in _files_under(projects_dir).items()
                    if not k.startswith(project.name + "/")}
    assert others_after == others_before
    on_disk = json.loads((project / "project.json").read_text())
    assert on_disk["id"] == opened["id"]
    assert Path(on_disk["project_dir"]).resolve() == project.resolve()


def test_open_project_refusals(client, run_dir):
    blank = open_project.sync_detailed(client=client, body=ProjectOpenRequest(project_dir=""))
    assert blank.status_code == 400
    assert json.loads(blank.content)["error"] == "Project directory is required"

    null_byte = open_project.sync_detailed(client=client, body=ProjectOpenRequest(project_dir="/x\x00y"))
    assert null_byte.status_code == 400
    assert json.loads(null_byte.content)["error"] == "Project directory holds a null byte"

    no_project_json = str(run_dir / "not_a_real_project")
    missing = open_project.sync_detailed(client=client, body=ProjectOpenRequest(project_dir=no_project_json))
    assert missing.status_code == 500
    assert json.loads(missing.content)["error"]
    assert not Path(no_project_json).exists(), "a refused open must not create the folder it was given"


def _tree(folder: Path) -> dict:
    """Every file under folder with its size and modification time."""
    out = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() or path.is_symlink():
            st = path.lstat()
            out[str(path.relative_to(folder))] = (st.st_size, st.st_mtime_ns)
    return out


def test_rebuild_preview_writes_nothing(client, new_project, projects_dir):
    """POST /matrix/api/composite/{name}/rebuild with {"preview": true} answers with the
    whole account and leaves the projects folder exactly as it was; an unknown set is 404."""
    project_id = json.loads((Path(new_project) / "project.json").read_text())["id"]
    set_dir = Path(projects_dir) / "_composite" / "bb_rebuild_set"
    (set_dir / "all_images").mkdir(parents=True)
    (set_dir / "all_labels").mkdir()
    stem = "TCRMP20161003_clip_BPT_T101"
    (set_dir / "all_images" / f"{stem}.jpg").write_bytes(b"x")
    (set_dir / "all_labels" / f"{stem}.txt").write_text("")
    (set_dir / "release.json").write_text(json.dumps({"schema_version": 1, "images": {f"{stem}.jpg": f"{stem}.txt"}}))
    (set_dir / "composite.json").write_text(json.dumps({
        "name": "bb_rebuild_set", "labels": ["PA"], "source_types": None,
        "projects": [project_id], "negatives": [stem]}))
    before = _tree(Path(projects_dir))
    http = client.get_httpx_client()
    reply = http.post("/matrix/api/composite/bb_rebuild_set/rebuild", json={"preview": True})
    assert reply.status_code == 200, reply.text
    body = reply.json()
    # The set holds one negative; the fresh project holds no record of it, so a rebuild drops it.
    assert body["account"]["pictures_before"] == 1 and body["account"]["negatives_before"] == 1, body
    assert body["account"]["negatives_dropped"] == {"no_record": 1} and len(body["account_lines"]) == 3, body
    assert _tree(Path(projects_dir)) == before
    missing = http.post("/matrix/api/composite/bb_no_such_set/rebuild", json={"preview": True})
    assert missing.status_code == 404, missing.text
    assert _tree(Path(projects_dir)) == before

