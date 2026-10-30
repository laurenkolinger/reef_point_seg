# CA/tests/test_export_registry_upsert.py
"""export_batch upserts every mask of an exported frame (accepted AND
rejected) into the cross-project canonical mask registry, non-fatally.
Run with env/bin/python.
"""
# Keep this suite off the live mask registry, expert library and clip index
# when it is run alone: scripts/tests/_isolation.py sets the isolating
# variables to temp dirs and blocks any write to the live stores.
import os as _iso_os
import sys as _iso_sys
_iso_dir = _iso_os.path.dirname(_iso_os.path.abspath(__file__))
while _iso_os.path.basename(_iso_dir) != 'scripts' and _iso_dir != _iso_os.path.dirname(_iso_dir):
    _iso_dir = _iso_os.path.dirname(_iso_dir)
_iso_sys.path.insert(0, _iso_os.path.join(_iso_dir, 'tests'))
import _isolation
_isolation.install()

import os, sys, tempfile
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
_SCRIPTS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _SCRIPTS)

import export_yolo as EY
from _reefreview.mask_registry import MaskRegistry

_fail = 0
def check(c, m):
    global _fail
    print(("  PASS " if c else "  FAIL ") + m)
    if not c: _fail += 1


def _img(d, name):
    p = os.path.join(d, name)
    Image.new("RGB", (64, 48), (1, 2, 3)).save(p)
    return p


d = tempfile.mkdtemp(prefix="exp_reg_")
reg_dir = tempfile.mkdtemp(prefix="exp_reg_manifest_")
os.environ['TCRMP_MASK_REGISTRY_DIR'] = reg_dir
# The orchestrator stamps TCRMP_PROJECT_ID (project.json's UNPREFIXED 'id')
# into os.environ for the annotator apps; the hook must prefer that over the
# run_-prefixed dir-derived id so it agrees with the label-coverage matrix's
# lookup key (_matrix/builder.py groups registry rows by project.json's id).
os.environ['TCRMP_PROJECT_ID'] = '20260101_demo'

fn = "TCRMP20201022_clip_SCP_T101.jpeg"
img_path = _img(d, fn)
# run_* segment in the export_dir path so project_id derives deterministically
# in the no-env fallback case (see the second block below).
export_dir = os.path.join(d, "run_20260101_demo", "step5_segmentImages")
os.makedirs(export_dir, exist_ok=True)

segs = {
    fn: {
        "image_path_abs": img_path, "image_width": 64, "image_height": 48,
        "masks": [
            {
                "id": 0, "status": "accepted", "species": "PA", "category": "Coral",
                "source_type": "manual_click", "source_x": 12, "source_y": 34,
                "review": False,
                "rle": {"counts": "abc123", "size": [48, 64]},
                "polygon_norm": [[0.1, 0.1, 0.3, 0.1, 0.3, 0.3]],
                "image_path_abs": img_path,
            },
            {
                "id": 1, "status": "rejected", "species": "OFRA", "category": "Coral",
                "source_type": "manual_click", "source_x": 40, "source_y": 20,
                "review": False, "reviewer": "AB",
                "rle": {"counts": "def456", "size": [48, 64]},
                "polygon_norm": [[0.5, 0.5, 0.6, 0.5, 0.6, 0.6]],
                "image_path_abs": img_path,
            },
        ],
    },
}

class_map = {}
# reviewer= is the export-time session reviewer (D2): stamped onto accepted
# masks that have none, carried into every registry row as the fallback.
stats = EY.export_batch(segs, export_dir, class_map, symlink=False, reviewer='lo')

check(isinstance(stats, dict), "export_batch still returns a stats dict")
check(stats.get("exported_images") == 1, f"exported_images=1, got {stats.get('exported_images')}")
check(stats.get("exported_masks") == 1, f"exported_masks=1 (only the accepted mask), got {stats.get('exported_masks')}")

reg = MaskRegistry(root=reg_dir)
rows = reg.rows()
by_species_status = {(r.get('species'), r.get('status')): r for r in rows}

accepted_row = by_species_status.get(('PA', 'accepted'))
check(accepted_row is not None, f"registry gained accepted PA row (rows={rows})")
if accepted_row:
    # UN-PREFIXED: must equal TCRMP_PROJECT_ID exactly (no run_ prefix), since
    # that is the same unprefixed id the matrix keys registry rows by (it
    # reads project.json's 'id' field, which never carries the run_ prefix).
    check(accepted_row.get('project_id') == '20260101_demo',
          f"accepted row project_id == TCRMP_PROJECT_ID, un-prefixed (got {accepted_row.get('project_id')!r})")
    check(accepted_row.get('project_name') == '20260101_demo',
          f"accepted row project_name defaults to project_id (got {accepted_row.get('project_name')!r})")

rejected_row = by_species_status.get(('OFRA', 'rejected'))
check(rejected_row is not None, f"registry gained rejected OFRA row (rows={rows})")

check(len(rows) == 2, f"exactly 2 registry rows (accepted + rejected), got {len(rows)}")

# Reviewer identity (D2): the accepted mask had no reviewer, so export stamps
# the session reviewer onto it and the registry row; the rejected mask keeps
# its own recorded initials over the session fallback.
check(segs[fn]["masks"][0].get("reviewer") == "LO",
      f"export stamps the session reviewer (normalized) on the accepted mask lacking one (got {segs[fn]['masks'][0].get('reviewer')!r})")
check(segs[fn]["masks"][1].get("reviewer") == "AB",
      "export leaves a mask that already carries reviewer initials alone")
if accepted_row:
    check(accepted_row.get('reviewer') == 'LO',
          f"accepted registry row carries reviewer LO (got {accepted_row.get('reviewer')!r})")
if rejected_row:
    check(rejected_row.get('reviewer') == 'AB',
          f"rejected registry row keeps the mask's own reviewer AB (got {rejected_row.get('reviewer')!r})")

# --- Rejected-only frame: no accepted masks at all on this frame. This mask
# is also review-flagged, so it is a "review-only" frame in combinedAnnotate
# terms and previously hit `if has_review: continue` (or, in segmentImages,
# the unconditional `if not accepted: continue`), returning to the top of the
# loop BEFORE reaching _upsert_registry_for_frame. Before the fix, a frame
# like this never got upserted and a rejected mask silently vanished from the
# registry. The hook must now run before that guard so this frame's rejected
# mask still reaches the registry with status='rejected'.
#
# This block also doubles as the no-env fallback test: TCRMP_PROJECT_ID is
# deliberately absent here, so the hook must fall back to
# _project_id_from_dir(export_dir), which must strip the run_ prefix off the
# matched dir segment (run_20260101_rejonly -> 20260101_rejonly) to match
# project.json's unprefixed 'id' convention.
os.environ.pop('TCRMP_PROJECT_ID', None)
d2 = tempfile.mkdtemp(prefix="exp_reg_rejonly_")
reg_dir2 = tempfile.mkdtemp(prefix="exp_reg_rejonly_manifest_")
os.environ['TCRMP_MASK_REGISTRY_DIR'] = reg_dir2

fn2 = "TCRMP20201022_clip_SCP_T202.jpeg"
img_path2 = _img(d2, fn2)
export_dir2 = os.path.join(d2, "run_20260101_rejonly", "step5_segmentImages")
os.makedirs(export_dir2, exist_ok=True)

segs2 = {
    fn2: {
        "image_path_abs": img_path2, "image_width": 64, "image_height": 48,
        "masks": [
            {
                "id": 0, "status": "rejected", "species": "MCAV", "category": "Coral",
                "source_type": "manual_click", "source_x": 5, "source_y": 6,
                "review": True,
                "rle": {"counts": "ghi789", "size": [48, 64]},
                "polygon_norm": [[0.2, 0.2, 0.4, 0.2, 0.4, 0.4]],
                "image_path_abs": img_path2,
            },
        ],
    },
}

class_map2 = {}
stats2 = EY.export_batch(segs2, export_dir2, class_map2, symlink=False)

check(isinstance(stats2, dict), "export_batch still returns a stats dict (rejected-only case)")
check(stats2.get("exported_masks", 0) == 0,
      f"exported_masks=0 (no accepted masks were written to YOLO labels), got {stats2.get('exported_masks')}")

reg2 = MaskRegistry(root=reg_dir2)
rows2 = reg2.rows()
by_species_status2 = {(r.get('species'), r.get('status')): r for r in rows2}

rejected_only_row = by_species_status2.get(('MCAV', 'rejected'))
check(rejected_only_row is not None,
      f"rejected-only frame's mask still reaches the registry with status='rejected' (rows={rows2})")
if rejected_only_row:
    check(rejected_only_row.get('project_id') == '20260101_rejonly',
          "no-env fallback: run_20260101_rejonly -> 20260101_rejonly, un-prefixed "
          f"(got {rejected_only_row.get('project_id')!r})")

# No reviewer known at export (standalone launch, no env): nothing is stamped
# or inferred; the registry row's reviewer stays blank.
check(not segs2[fn2]["masks"][0].get("reviewer"), "no reviewer at export -> mask left unstamped")
if rejected_only_row:
    check(rejected_only_row.get('reviewer') == '', "no reviewer at export -> registry row reviewer ''")

# --- Re-export after a redraw, a merge and a deletion: no stale rows ---
# A mask's uid hashes its footprint, so drawing over an exported mask mints a
# new uid. The next export of the frame must leave exactly one row per mask on
# it and must not touch another frame. Both exporter copies that carry the
# hook run it: the combined annotator's (Edit Masks keeps a byte-identical
# copy, test_shared_file_parity.py) and Segment Images'.
import importlib.util
from _reefreview.uid import mask_uid

_si_spec = importlib.util.spec_from_file_location(
    "export_yolo_segment_images",
    os.path.join(_SCRIPTS, "TCRMPclip_segmentImages", "src", "export_yolo.py"))
EY_SI = importlib.util.module_from_spec(_si_spec)
_si_spec.loader.exec_module(EY_SI)


def _mask(i, x, counts, species):
    """One accepted mask clicked at (x, 10) whose footprint is `counts`."""
    return {"id": i, "status": "accepted", "species": species, "category": "Coral",
            "source_type": "manual_click", "source_x": x, "source_y": 10, "review": False,
            "rle": {"counts": counts, "size": [48, 64]},
            "polygon_norm": [[0.1, 0.1, 0.3, 0.1, 0.3, 0.3]]}


def _frame_uids(reg_root, project_id, image):
    """The registry uids recorded for one project's frame."""
    return {r['uid'] for r in MaskRegistry(root=reg_root).rows()
            if r['project_id'] == project_id and r['source_image'] == image}


def _seg(path, masks):
    return {"image_path_abs": path, "image_width": 64, "image_height": 48, "masks": masks}


_more_dirs = []
fa, fb = "TCRMP20201022_clip_SCP_T103.jpeg", "TCRMP20201022_clip_SCP_T104.jpeg"
for label, exporter in (("combined annotator", EY), ("Segment Images", EY_SI)):
    d3 = tempfile.mkdtemp(prefix="exp_reg_redraw_")
    _more_dirs.append(d3)
    reg_dir3 = os.path.join(d3, "registry")
    os.environ['TCRMP_MASK_REGISTRY_DIR'] = reg_dir3
    os.environ['TCRMP_PROJECT_ID'] = '20260101_redraw'
    export_dir3 = os.path.join(d3, "run_20260101_redraw", "step4test_combinedAnnotate")
    os.makedirs(export_dir3)
    segs3 = {fa: _seg(_img(d3, fa), [_mask(0, 5, "a1", "PA"), _mask(1, 30, "b1", "OFRA")]),
             fb: _seg(_img(d3, fb), [_mask(0, 5, "c1", "MCAV")])}
    exporter.export_batch(segs3, export_dir3, {}, symlink=False, reviewer='lo')
    first = _frame_uids(reg_dir3, '20260101_redraw', fa)
    other = _frame_uids(reg_dir3, '20260101_redraw', fb)
    check(len(first) == 2 and len(other) == 1,
          f"{label}: first export records two rows and one row (got {first}, {other})")

    segs3[fa]["masks"][0]["rle"] = {"counts": "a2", "size": [48, 64]}   # redraw mask 0
    exporter.export_batch({fa: segs3[fa]}, export_dir3, {}, symlink=False, reviewer='lo')
    now = {mask_uid(fa, m) for m in segs3[fa]["masks"]}
    got = _frame_uids(reg_dir3, '20260101_redraw', fa)
    check(len(first - now) == 1 and got == now,
          f"{label}: after a redraw the frame holds one row per mask and the old uid is gone (got {got})")

    merged = segs3[fa]["masks"][0]                                       # merge mask 1 into mask 0
    merged["rle"] = {"counts": "a3", "size": [48, 64]}
    segs3[fa]["masks"] = [merged]
    exporter.export_batch({fa: segs3[fa]}, export_dir3, {}, symlink=False, reviewer='lo')
    got = _frame_uids(reg_dir3, '20260101_redraw', fa)
    check(got == {mask_uid(fa, merged)}, f"{label}: after a merge only the merged mask's row is left (got {got})")

    segs3[fa]["masks"] = []                                              # every mask deleted
    exporter.export_batch({fa: segs3[fa]}, export_dir3, {}, symlink=False, reviewer='lo')
    check(not _frame_uids(reg_dir3, '20260101_redraw', fa), f"{label}: an emptied frame keeps no row")
    check(_frame_uids(reg_dir3, '20260101_redraw', fb) == other,
          f"{label}: the frame that was not re-exported keeps its row")

# --- An Annotate Images session is never pruned ---
# Every session records under the one project id _standalone (decision record
# docs/adr/0001), so a frame name there can belong to another session.
os.environ.pop('TCRMP_PROJECT_ID', None)
d4 = tempfile.mkdtemp(prefix="exp_reg_standalone_")
_more_dirs.append(d4)
reg_dir4 = os.path.join(d4, "registry")
os.environ['TCRMP_MASK_REGISTRY_DIR'] = reg_dir4
fs = "custom_IMG_0001.jpg"
MaskRegistry(root=reg_dir4).upsert({"uid": "customIMG0001-x9y9-0000aaaa", "source_image": fs,
                                    "species": "PA", "status": "accepted", "project_id": "_standalone"})
export_dir4 = os.path.join(d4, "_standalone", "session_a")
os.makedirs(export_dir4)
EY.export_batch({fs: _seg(_img(d4, fs), [_mask(0, 5, "s1", "PA")])}, export_dir4, {}, symlink=False)
got = _frame_uids(reg_dir4, '_standalone', fs)
check(got == {"customIMG0001-x9y9-0000aaaa", mask_uid(fs, _mask(0, 5, "s1", "PA"))},
      f"a standalone export adds its row and leaves another session's row for the same name (got {got})")

# --- A frame whose masks were not all recorded is not pruned ---
os.environ['TCRMP_PROJECT_ID'] = '20260101_flaky'
d5 = tempfile.mkdtemp(prefix="exp_reg_flaky_")
_more_dirs.append(d5)
reg_dir5 = os.path.join(d5, "registry")
os.environ['TCRMP_MASK_REGISTRY_DIR'] = reg_dir5
export_dir5 = os.path.join(d5, "run_20260101_flaky", "step4test_combinedAnnotate")
os.makedirs(export_dir5)
seg5 = {fa: _seg(_img(d5, fa), [_mask(0, 5, "f1", "PA"), _mask(1, 30, "g1", "OFRA")])}
EY.export_batch(seg5, export_dir5, {}, symlink=False, reviewer='lo')
stale = mask_uid(fa, seg5[fa]["masks"][0])
seg5[fa]["masks"][0]["rle"] = {"counts": "f2", "size": [48, 64]}
_real_upsert = MaskRegistry.upsert


def _upsert_refusing_ofra(self, record):
    """The registry write fails for the OFRA mask only (a simulated disk error)."""
    if record.get('species') == 'OFRA':
        raise OSError("simulated write failure")
    return _real_upsert(self, record)


MaskRegistry.upsert = _upsert_refusing_ofra
try:
    stats5 = EY.export_batch(seg5, export_dir5, {}, symlink=False, reviewer='lo')
finally:
    MaskRegistry.upsert = _real_upsert
check(stats5.get("exported_masks") == 2, "a registry failure never breaks the export")
check(stale in _frame_uids(reg_dir5, '20260101_flaky', fa),
      "no prune when a mask of the frame was not recorded: the old row waits for the next export")
EY.export_batch(seg5, export_dir5, {}, symlink=False, reviewer='lo')
check(_frame_uids(reg_dir5, '20260101_flaky', fa) == {mask_uid(fa, m) for m in seg5[fa]["masks"]},
      "the next export, with every mask recorded, removes it")

# cleanup: every temp dir this test made
import shutil
for _p in (d, reg_dir, d2, reg_dir2, *_more_dirs):
    shutil.rmtree(_p, ignore_errors=True)
check(not any(os.path.exists(_p) for _p in (d, reg_dir, d2, reg_dir2, *_more_dirs)), "temp dirs removed")

print("PASS" if _fail == 0 else f"{_fail} FAILED")
sys.exit(1 if _fail else 0)
