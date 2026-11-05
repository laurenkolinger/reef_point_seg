"""Module: blackbox/tests/test_smoke.py

Purpose: Smoke coverage for VEGA's (reef_point_seg) GET surface: the main
         page and the two natively mounted dashboards, the project-free
         training-record and composites reads, and the Step 6 / Step 7
         preset and training-data-summary routes. Every expected value
         comes from blackbox/fixtures/expected.json (hand derived, see its
         README) or from reading the route's own contract, never from
         importing the module.
Inputs:  the client/base_url/expose fixtures the plugin provides, plus this
         kit's own conftest.py fixtures (expected, opened_project, ...).
Outputs: pass or fail per test.

No GPU, no subprocess launch, no training run: every route here only reads
small files this kit's own fixtures or a test's own mint_project() write.
"""
from __future__ import annotations

import json

import pytest

from reef_point_seg_client.api.pages import get_index, get_labels_page, get_matrix_page
from reef_point_seg_client.api.project import get_project_state
from reef_point_seg_client.api.step6 import (
    get_step6_preset,
    get_step6_source_summary,
    list_all_runs,
    list_composites,
    list_step6_presets,
)
from reef_point_seg_client.api.step7 import get_step7_preset, list_step7_presets

import conftest

pytestmark = pytest.mark.smoke


def test_index_page_renders_with_no_project_open(client):
    reply = get_index.sync_detailed(client=client)
    assert reply.status_code == 200
    assert b"<html" in reply.content.lower()


def test_matrix_and_labels_pages_render(client):
    matrix = get_matrix_page.sync_detailed(client=client)
    assert matrix.status_code == 200
    assert b"Coverage Matrix" in matrix.content

    labels = get_labels_page.sync_detailed(client=client)
    assert labels.status_code == 200
    assert b"Label Manager" in labels.content


def test_composites_lists_the_standalone_fixture(client, expected):
    reply = list_composites.sync_detailed(client=client)
    assert reply.status_code == 200
    body = json.loads(reply.content)
    rows = [c for c in body["composites"] if c["kind"] == "standalone"]
    assert len(rows) == 1, f"expected exactly one standalone source, got {rows}"
    row = rows[0]
    assert row["name"] == "bb_source"
    assert row["task"] == "seg"
    assert row["n_images"] == expected["source_summary"]["n_images"]
    assert row["n_masks"] == expected["source_summary"]["n_labels"]
    assert row["labels"] == ["coral_a"]
    assert row["usable_here"] is True
    assert row["refusal"] == ""
    # No composite, bbox_seg or bbox row: this kit stages only the one
    # standalone source, and no other root has anything under it.
    assert [c for c in body["composites"] if c["kind"] != "standalone"] == []


def test_all_runs_empty_state(client):
    reply = list_all_runs.sync_detailed(client=client)
    assert reply.status_code == 200
    body = json.loads(reply.content)
    assert body["ok"] is True
    assert body["runs"] == []
    assert body["champion"] is None
    assert body["champion_scope"] == "module"


def test_step6_presets_lists_the_happy_fixture_and_flags_the_malformed_one(client, expected):
    reply = list_step6_presets.sync_detailed(client=client)
    assert reply.status_code == 200
    by_id = {p["id"]: p for p in json.loads(reply.content)["presets"]}
    happy = expected["preset"]["happy"]
    assert by_id[happy["id"]]["name"] == happy["name"]
    assert by_id[happy["id"]]["task"] == "segment"
    assert by_id[happy["id"]]["subject"] == "coral"
    assert by_id[happy["id"]]["classified"] is True
    assert "error" not in by_id[happy["id"]]
    malformed = by_id[expected["preset"]["malformed_id"]]
    assert "error" in malformed and "mapping" in malformed["error"]
    assert malformed["classified"] is False


def test_step6_get_preset_happy(client, expected):
    happy = expected["preset"]["happy"]
    reply = get_step6_preset.sync_detailed(client=client, preset_id=happy["id"])
    assert reply.status_code == 200
    body = json.loads(reply.content)
    assert body == {"id": happy["id"], "name": happy["name"],
                    "description": happy["description"], "params": happy["params"]}


def test_step6_get_preset_refusals(client, expected):
    not_mapping = get_step6_preset.sync_detailed(client=client, preset_id=expected["preset"]["malformed_id"])
    assert not_mapping.status_code == 500
    assert "mapping" in json.loads(not_mapping.content)["error"]

    missing = get_step6_preset.sync_detailed(client=client, preset_id="does_not_exist.yaml")
    assert missing.status_code == 404
    assert "does_not_exist.yaml" in json.loads(missing.content)["error"]

    traversal = get_step6_preset.sync_detailed(client=client, preset_id="../pipeline.yaml")
    assert traversal.status_code == 400
    assert "invalid preset id" == json.loads(traversal.content)["error"]


def test_step7_presets_lists_the_happy_fixture_and_flags_the_malformed_one(client, expected):
    reply = list_step7_presets.sync_detailed(client=client)
    assert reply.status_code == 200
    by_id = {p["id"]: p for p in json.loads(reply.content)["presets"]}
    happy = expected["preset"]["happy"]
    assert by_id[happy["id"]]["name"] == happy["name"]
    assert "error" not in by_id[happy["id"]]
    malformed = by_id[expected["preset"]["malformed_id"]]
    assert "error" in malformed and "mapping" in malformed["error"]


def test_step7_get_preset_happy(client, expected):
    happy = expected["preset"]["happy"]
    reply = get_step7_preset.sync_detailed(client=client, preset_id=happy["id"])
    assert reply.status_code == 200
    body = json.loads(reply.content)
    assert body == {"id": happy["id"], "name": happy["name"],
                    "description": happy["description"], "params": happy["params"]}


def test_step7_get_preset_refusals(client, expected):
    not_mapping = get_step7_preset.sync_detailed(client=client, preset_id=expected["preset"]["malformed_id"])
    assert not_mapping.status_code == 500
    assert "mapping" in json.loads(not_mapping.content)["error"]

    missing = get_step7_preset.sync_detailed(client=client, preset_id="does_not_exist.yaml")
    assert missing.status_code == 404

    traversal = get_step7_preset.sync_detailed(client=client, preset_id="../pipeline.yaml")
    assert traversal.status_code == 400


def test_step6_source_summary_happy(client, opened_project, standalone_source_dir, expected):
    want = expected["source_summary"]
    reply = get_step6_source_summary.sync_detailed(
        client=client, source_dir=str(standalone_source_dir),
        pin_split="0", valid_ratio="0.2", test_ratio="0.1")
    assert reply.status_code == 200
    body = json.loads(reply.content)
    for key in ("ok", "kind", "n_images", "n_labels", "label_noun", "n_classes",
                "n_background", "pictures_sentence"):
        assert body[key] == want[key], f"{key}: {body[key]!r} != {want[key]!r}"
    assert body["split"] == want["split"]
    assert body["warnings"] == []


def test_step6_source_summary_refusal_with_no_project_open(client):
    conftest.close_project(client)
    reply = get_step6_source_summary.sync_detailed(client=client)
    assert reply.status_code == 400
    assert json.loads(reply.content)["error"] == "No project loaded"
