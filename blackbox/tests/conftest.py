"""Module: blackbox/tests/conftest.py

Purpose: Fixtures for VEGA's (reef_point_seg) black-box tests: the hand derived
         expected values, the throwaway instance's own projects folder and
         standalone source fixture, a fresh project minted the way the
         VICARIUS launcher mints one, and a session guard that proves the
         instance really did open that project under the run folder.
Inputs:  the BLACKBOX_* environment the launcher sets (see the skill's
         reference.md) and the plugin fixtures client, base_url, run_dir,
         fixtures_dir and expose.
Outputs: pytest fixtures.

The tests reach VEGA only over HTTP through the generated client; nothing
under blackbox/tests imports the reef_point_seg package (test_kit_rules.py
proves it). The project.json shape below (steps, step dirs, current_step) is
read from scripts/pipeline_orchestrator/project_manager.py's own STEP_DIRS /
STEP_KEYS / STEP_NAMES and project_manager.py's module docstring (the write
contract), not imported from it.
"""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import pytest

from reef_point_seg_client.api.project import get_project_state, open_project
from reef_point_seg_client.models import ProjectOpenRequest

# Mirrors project_manager.py's STEP_DIRS / STEP_KEYS / STEP_NAMES exactly
# (read, not imported): a project.json a fresh test mints must look like one
# the real launcher mints, or pm.load_project's reconcile pass (graft a
# missing step, relock a step whose predecessor never completed) would
# change it out from under an assertion on first open.
STEP_DIRS = {
    "1": "step1_makeAllPoints", "2": "step2_recodeSpecies",
    "3": "step3_chooseImages", "4": "step4_routeChosenImages",
    "5": "step5_segmentImages", "6": "step6_trainModel",
    "7": "step7_evaluateModel", "8": "step8_inference",
}
STEP_NAMES = {
    "1": "Make All Points", "2": "Recode Species", "3": "Choose Images",
    "4": "Place Points", "5": "Segment Images (SAM3)", "6": "Train Model",
    "7": "Evaluate Model", "8": "Model Inference",
}
_project_counter = itertools.count(1)


@pytest.fixture(scope="session")
def expected(fixtures_dir: Path) -> dict:
    """The hand derived expected values (blackbox/fixtures/expected.json)."""
    return json.loads((fixtures_dir / "expected.json").read_text())


@pytest.fixture(scope="session")
def projects_dir(expose) -> Path:
    """Where the instance looks for projects (paths.projects_dir, overridden)."""
    return Path(expose["BLACKBOX_PROJECTS_DIR"])


@pytest.fixture(scope="session")
def standalone_source_dir(expose) -> Path:
    """The committed standalone (Annotate Images shaped) segmentation source fixture."""
    return Path(expose["BLACKBOX_STANDALONE_SOURCE_DIR"])


def mint_project(projects_dir: Path, slug: str) -> dict:
    """Write a fresh project.json on disk the way the VICARIUS launcher mints
    one: every step folder created, every step pending, current_step 1.

    There is deliberately no POST /api/project/create route (app.py's own
    comment: projects are minted as run_* dirs by the VICARIUS launcher and
    only ever opened here), so a black-box test mints the folder directly,
    the same shape /api/project/open itself writes back on first load.

    Parameters:
        projects_dir: the instance's own (isolated) projects root.
        slug: a short, test-unique name; the folder is named run_bb_<slug>.
    Returns:
        The absolute project directory path.
    """
    project_dir = projects_dir / f"run_bb_{slug}"
    steps = {}
    for key, rel in STEP_DIRS.items():
        step_dir = project_dir / rel
        step_dir.mkdir(parents=True, exist_ok=True)
        steps[key] = {"status": "pending", "name": STEP_NAMES[key],
                      "dir": str(step_dir), "config": {}, "outputs": {}}
    state = {"id": f"bb_{slug}", "name": f"bb_{slug}", "project_dir": str(project_dir),
             "created_at": "2026-10-30T00:00:00-04:00",
             "updated_at": "2026-10-30T00:00:00-04:00",
             "current_step": 1, "steps": steps}
    (project_dir / "project.json").write_text(json.dumps(state, indent=2))
    return str(project_dir)


@pytest.fixture
def new_project(projects_dir: Path) -> str:
    """A fresh, unopened project directory minted for one test."""
    return mint_project(projects_dir, str(next(_project_counter)))


def open_ok(client, project_dir: str) -> dict:
    """POST /api/project/open for project_dir; returns the parsed JSON body.

    Fails the test immediately (not a bare assert deep in a helper) when the
    route refuses, naming the status and body so a refusal is legible from
    the first line of a failure.
    """
    reply = open_project.sync_detailed(client=client, body=ProjectOpenRequest(project_dir=project_dir))
    assert reply.status_code == 200, f"open_project refused {project_dir}: {reply.status_code} {reply.content!r}"
    return json.loads(reply.content)


def close_project(client) -> None:
    """POST /api/project/quit directly on the shared httpx client.

    Not part of this kit's covered OpenAPI surface (this kit covers reads and
    the one project-open write only): quitting is test plumbing, used solely
    to reach the "no project loaded" state a refusal test needs, the same way
    a real operator closes a project from the topbar.
    """
    reply = client.get_httpx_client().post("/api/project/quit")
    assert reply.status_code == 200, f"project/quit failed: {reply.status_code} {reply.content!r}"


@pytest.fixture
def opened_project(client, new_project: str) -> dict:
    """A freshly minted project, already opened on the instance; the open reply's state."""
    return open_ok(client, new_project)["state"]


@pytest.fixture(autouse=True, scope="session")
def instance_confines_an_opened_project_to_the_run_folder(request, run_dir: Path, projects_dir: Path, client):
    """Stop the whole session unless a project this fixture opens is reported
    under the run folder, proving the isolation profile.yaml declares (an
    overridden projects_dir, a redirected lock registry) actually took effect
    on the running instance, not only on paper."""
    probe_dir = mint_project(projects_dir, "session_guard")
    body = open_ok(client, probe_dir)
    reported = Path(body["state"]["project_dir"]).resolve()
    if not reported.is_relative_to(run_dir.resolve()):
        pytest.exit(f"The instance opened a project outside the run folder {run_dir}: {reported}. "
                    "No test ran.", returncode=3)
