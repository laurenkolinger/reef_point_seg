"""Module: blackbox/tests/test_smoke.py

Purpose: Smoke coverage for VEGA's (reef_point_seg) GET surface: the main
         page and the two natively mounted dashboards, the project-free
         training-record and composites reads, the Step 6 and Step 7 preset
         routes with their refusals, and the Step 6 training-data summary
         with its refusal. Every expected value comes from
         blackbox/fixtures/expected.json (hand derived, see its README) or
         from reading the route's own contract, never from importing the
         module.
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

# Each preset route pair: (step, list function, single-preset function).
PRESET_ROUTES = (
    ("6", list_step6_presets, get_step6_preset),
    ("7", list_step7_presets, get_step7_preset),
)


def test_pages_render_with_no_project_open(client):
    index = get_index.sync_detailed(client=client)
    assert index.status_code == 200
    assert b"<html" in index.content.lower()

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


@pytest.mark.parametrize("step, list_presets, get_preset", PRESET_ROUTES, ids=["step6", "step7"])
def test_presets_list_read_and_refuse(client, expected, step, list_presets, get_preset):
    happy = expected["preset"]["happy"]
    malformed_id = expected["preset"]["malformed_id"]

    listing = list_presets.sync_detailed(client=client)
    assert listing.status_code == 200
    by_id = {p["id"]: p for p in json.loads(listing.content)["presets"]}
    assert by_id[happy["id"]]["name"] == happy["name"]
    assert "error" not in by_id[happy["id"]]
    # One damaged file is reported in place and never takes out the listing.
    assert "mapping" in by_id[malformed_id]["error"]
    if step == "6":
        assert by_id[happy["id"]]["task"] == "segment"
        assert by_id[happy["id"]]["subject"] == "coral"
        assert by_id[happy["id"]]["classified"] is True
        assert by_id[malformed_id]["classified"] is False

    one = get_preset.sync_detailed(client=client, preset_id=happy["id"])
    assert one.status_code == 200
    assert json.loads(one.content) == {"id": happy["id"], "name": happy["name"],
                                       "description": happy["description"], "params": happy["params"]}

    not_mapping = get_preset.sync_detailed(client=client, preset_id=malformed_id)
    assert not_mapping.status_code == 500
    assert "mapping" in json.loads(not_mapping.content)["error"]

    missing = get_preset.sync_detailed(client=client, preset_id="does_not_exist.yaml")
    assert missing.status_code == 404
    assert "does_not_exist.yaml" in json.loads(missing.content)["error"]

    traversal = get_preset.sync_detailed(client=client, preset_id="../pipeline.yaml")
    assert traversal.status_code == 400
    assert json.loads(traversal.content)["error"] == "invalid preset id"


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
