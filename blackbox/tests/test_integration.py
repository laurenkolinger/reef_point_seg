"""Module: blackbox/tests/test_integration.py

Purpose: Integration coverage for VEGA's (reef_point_seg) one write route in
         this kit's scope, POST /api/project/open, on the throwaway instance
         only. Confirms the happy path reports a state confined to the run
         folder (proving profile.yaml's isolation actually took effect
         end-to-end, through the real API, not only on paper) and the two
         documented refusal shapes.
Inputs:  the client fixture the plugin provides, plus this kit's own
         conftest.py fixtures (new_project, projects_dir, run_dir).
Outputs: pass or fail per test.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from reef_point_seg_client.api.project import open_project
from reef_point_seg_client.models import ProjectOpenRequest

pytestmark = pytest.mark.integration


def test_open_project_happy_path_reports_state_under_the_run_folder(client, new_project, run_dir):
    reply = open_project.sync_detailed(client=client, body=ProjectOpenRequest(project_dir=new_project))
    assert reply.status_code == 200
    body = json.loads(reply.content)
    assert body["success"] is True
    state = body["state"]
    assert state["id"] == state["name"]
    assert state["current_step"] == 1
    assert state["is_training_project"] is False
    assert Path(state["project_dir"]).resolve() == Path(new_project).resolve()
    assert Path(state["project_dir"]).resolve().is_relative_to(run_dir.resolve())
    # project.json's reconcile pass writes every one of the 8 steps back,
    # pending, in the shape the fixture minted it.
    assert sorted(state["steps"].keys()) == [str(n) for n in range(1, 9)]
    assert all(step["status"] == "pending" for step in state["steps"].values())


def test_open_project_refusals(client, run_dir):
    blank = open_project.sync_detailed(client=client, body=ProjectOpenRequest(project_dir=""))
    assert blank.status_code == 400
    assert json.loads(blank.content)["error"] == "Project directory is required"

    no_project_json = str(run_dir / "not_a_real_project")
    missing = open_project.sync_detailed(client=client, body=ProjectOpenRequest(project_dir=no_project_json))
    assert missing.status_code == 500
    assert json.loads(missing.content)["error"]
