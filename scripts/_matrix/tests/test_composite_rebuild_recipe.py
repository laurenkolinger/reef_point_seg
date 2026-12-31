"""A training set is rebuilt from its own recipe under the current rules (A05).

A set built before the rule of 2026-12-31 (a negative is only a frame a
person recorded absent for every label, signed and dated, on a frame marked
reviewed) can still hold empty label files for frames nobody finished. The
rebuild reads the set's own composite.json (labels, mask sources, and the
projects it drew from), builds the set again under its own name with
the current rules, puts it in place in one step, moves the set it replaced to
_composite/_superseded/<stamp>/, and says in one sentence how many of its
negatives are no longer negatives. A set with no readable recipe, an
unknown set and a request without initials are refused with a sentence and
change nothing. The label matrix page offers the rebuild on every set row.

Run with:
  env/bin/python scripts/_matrix/tests/test_composite_rebuild_recipe.py
"""

import os as _iso_os
import sys as _iso_sys
_iso_dir = _iso_os.path.dirname(_iso_os.path.abspath(__file__))
while _iso_os.path.basename(_iso_dir) != 'scripts' and _iso_dir != _iso_os.path.dirname(_iso_dir):
    _iso_dir = _iso_os.path.dirname(_iso_dir)
_iso_sys.path.insert(0, _iso_os.path.join(_iso_dir, 'tests'))
import _isolation
_isolation.install()

import hashlib
import json
import re
import os
import shutil
import subprocess
import sys
import tempfile
import traceback


def _blocked(*_a, **_k):
    raise RuntimeError("subprocess blocked in tests")


subprocess.run = _blocked
subprocess.Popen = _blocked

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from _matrix.tests._fixture_cell import make_image, make_project, mask, seg_entry, write  # noqa: E402

_fail = 0
_pass = 0
AT = "2026-10-05T20:37:00-04:00"
RUN = "run_oct_20261004_aaaaaa"
N = {n: f"TCRMP20161003_clip_BPT_T{n}.jpg" for n in range(101, 106)}
STEM = {n: os.path.splitext(v)[0] for n, v in N.items()}


def check(c, m):
    global _fail, _pass
    print(("  PASS " if c else "  FAIL ") + m)
    if c:
        _pass += 1
    else:
        _fail += 1


def absent():
    return {"outcome": "not_found", "reviewed": True, "source": "step4test", "reviewer": "AT", "at": AT}


def seg_path(root):
    return os.path.join(root, RUN, "step4test_combinedAnnotate", "segmentations", "segmentations.json")


def fresh_root():
    """One project: two outlined frames and two frames recorded absent and reviewed."""
    root = tempfile.mkdtemp(prefix="a05_recipe_")
    pdir = make_project(root, RUN, "oct", "oct", target_species="PA")
    raw = os.path.join(pdir, "step4test_combinedAnnotate", "routed_input", "raw")
    segs = {
        N[101]: seg_entry(make_image(raw, N[101]), [mask(0, "PA")]),
        N[102]: seg_entry(make_image(raw, N[102]), [], label_outcomes={"PA": absent()}),
        N[103]: seg_entry(make_image(raw, N[103]), [], label_outcomes={"PA": absent()}),
        N[104]: seg_entry(make_image(raw, N[104]), [mask(1, "PA")]),
    }
    write(seg_path(root), json.dumps(segs, indent=1))
    return root


def unfinish(root, name):
    """Turn a confirmed negative into the October case: absent signed, frame not reviewed."""
    with open(seg_path(root)) as fh:
        segs = json.load(fh)
    segs[name]["reviewed"] = False
    write(seg_path(root), json.dumps(segs, indent=1))


def view(d):
    out = {}
    for sub in ("all_images", "all_labels"):
        for n in sorted(os.listdir(os.path.join(d, sub))):
            with open(os.path.join(d, sub, n), "rb") as fh:
                out[sub + "/" + n] = hashlib.sha256(fh.read()).hexdigest()
    with open(os.path.join(d, "composite.json"), "rb") as fh:
        out["composite.json"] = hashlib.sha256(fh.read()).hexdigest()
    return out


def meta_hash(d):
    with open(os.path.join(d, "composite.json"), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def meta(d):
    with open(os.path.join(d, "composite.json")) as fh:
        return json.load(fh)


def rebuild_keeps_the_recipe_and_drops_what_today_leaves_out():
    import _export_release as R
    from _matrix.composite import build_composite, composite_root, rebuild_from_recipe
    root = fresh_root()
    try:
        build_composite(root, "set_r", ["PA"], by="LO", source_types=["manual_click"])
        d = os.path.join(composite_root(root), "set_r")
        before = meta(d)
        check(sorted(before["negatives"]) == [STEM[102], STEM[103]], f"two negatives at first: {before['negatives']}")
        unfinish(root, N[103])
        res = rebuild_from_recipe(root, "set_r", "AL")
        after = meta(d)
        check(after["labels"] == ["PA"], f"the rebuild keeps the set's labels: {after['labels']}")
        check(after["source_types"] == ["manual_click"], f"and its mask sources: {after['source_types']}")
        check(after["project_filter"] == before["projects"],
              f"and draws on the projects the set drew from: {after['project_filter']} {before['projects']}")
        check(after["by"] == "AL", f"it records who rebuilt it: {after['by']}")
        check(len(after.get("history") or []) == 1 and after["history"][0].get("by") == "LO",
              f"the earlier build is kept in its history: {after.get('history')}")
        check(after["negatives"] == [STEM[102]], f"the unfinished frame is no longer a negative: {after['negatives']}")
        check(res.get("negatives_dropped") == [STEM[103]], f"the result names it: {res.get('negatives_dropped')}")
        check(res.get("n_negatives_before") == 2 and res.get("n_negatives") == 1,
              f"and counts before and after: {res.get('n_negatives_before')} {res.get('n_negatives')}")
        note = res.get("rebuild_sentence") or ""
        check(note.count(". ") == 0 and note.endswith(".") and "1 of its 2 negatives kept" in note and "_superseded" in note,
              f"one sentence says how many negatives left and where the old set is: {note!r}")
        check("moved aside in _composite/_superseded in the projects folder, not deleted" in note,
              f"the result says the old set is moved aside, not deleted, and where that folder is: {note!r}")
        check(os.path.join(composite_root(root), "_superseded") in note,
              f"and gives the old set's path in full: {note!r}")
        held = os.path.join(composite_root(root), "_superseded")
        check(any(os.path.basename(r) == "set_r" for r, _d, _f in os.walk(held)),
              "the set it replaced is in _superseded, not removed")
        v = R.training_view(d)
        check(v.source == "release" and sorted(v.names) == sorted([N[101], N[102], N[104]]),
              f"Train reads the rebuilt set by its release: {sorted(v.names)}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def the_preview_says_what_a_rebuild_would_do_and_writes_nothing():
    from _matrix.composite import build_composite, composite_root, preview_rebuild
    root = fresh_root()
    try:
        build_composite(root, "set_p", ["PA"], by="LO")
        d = os.path.join(composite_root(root), "set_p")
        unfinish(root, N[103])
        before = view(d)
        pv = preview_rebuild(root, "set_p")
        check(view(d) == before, "a preview leaves the set exactly as it was")
        check(not os.path.exists(os.path.join(composite_root(root), "_superseded")), "and moves nothing aside")
        check(pv.get("n_negatives_before") == 2 and pv.get("n_kept") == 1, f"it keeps 1 of 2: {pv}")
        check(pv.get("left_out") == {"unanswered": 1}, f"and names why the other leaves: {pv.get('left_out')}")
        note = pv.get("preview_sentence") or ""
        check("keeps 1 of its 2 negatives" in note and note.endswith(".") and note.count(". ") == 0,
              f"in one sentence: {note!r}")
        check(pv.get("left_out_lines") and "open each and save it" in pv["left_out_lines"][0],
              f"with the step that settles each reason: {pv.get('left_out_lines')}")
        check(note.endswith("the set it replaces is then moved aside in _composite/_superseded in the projects "
                            "folder, not deleted."),
              f"the preview ends by saying the old set is moved aside, not deleted, and where: {note!r}")
        line = pv["left_out_lines"][0]
        check("nobody recorded that every label of the set is absent" in line
              and "absent answer" not in line, f"the reason is said in plain words: {line!r}")
        check(pv.get("preview_warnings") == [], f"a rebuild that keeps a negative and drops no outline carries no warning: {pv.get('preview_warnings')!r}")
        unfinish(root, N[102])
        pz = preview_rebuild(root, "set_p")
        warn = (pz.get("preview_warnings") or [""])[0]
        check(warn.startswith("This rebuild keeps none of its 2 negatives"), f"keeping none is a warning: {warn!r}")
        check("2 images where nobody recorded that every label of the set is absent" in warn,
              f"which says why, with the count: {warn!r}")
        check("training on the rebuilt set would then have no negatives" in warn and warn.endswith("."),
              f"and what it means for training: {warn!r}")
        zs = pz.get("preview_sentence") or ""
        check(zs.startswith("Nothing changes until Rebuild now is pressed") and "keeps 0" not in zs,
              f"the nothing-changes sentence follows it, without repeating the count: {zs!r}")
        check(view(d) == before, "and neither preview wrote anything")
        _one_term([zs] + (pz.get("preview_warnings") or []) + (pz.get("account_lines") or [])
                  + (pz.get("left_out_lines") or []), "the keeps-none preview")
    finally:
        shutil.rmtree(root, ignore_errors=True)


_OTHER_TERMS = re.compile(r"\b(frames?|pictures?)\b", re.IGNORECASE)


def _one_term(texts, where):
    """One term per thing: every line the rebuild shows says image, never frame or picture."""
    bad = [t for t in texts if _OTHER_TERMS.search(t or "")]
    check(not bad, f"{where} says image, never frame or picture: {bad}")


def _feature_literals(js):
    """Every quoted string in the page code of the set rebuild (from the rebuild
    comment to the end of rebuildComposite) and in the row's two buttons."""
    start = js.find("// Rebuild a set under its own name")
    end = js.find("function renderComposites(", start)
    row = js.find("var act3 = ")
    row_end = js.find("act3.appendChild", row)
    chunk = js[start:end] + js[row:row_end]
    return re.findall(r"'([^'\\]*(?:\\.[^'\\]*)*)'", chunk)


def every_reason_root():
    """A project whose set, once built, meets every way a picture can leave or join it."""
    root = fresh_root()
    with open(seg_path(root)) as fh:
        segs = json.load(fh)
    raw = os.path.join(root, RUN, "step4test_combinedAnnotate", "routed_input", "raw")
    for n in (105, 106, 107):
        name = f"TCRMP20161003_clip_BPT_T{n}.jpg"
        N[n], STEM[n] = name, os.path.splitext(name)[0]
    segs[N[105]] = seg_entry(make_image(raw, N[105]), [mask(2, "PA")])
    segs[N[106]] = seg_entry(make_image(raw, N[106]), [mask(3, "PA")])
    segs[N[107]] = seg_entry(make_image(raw, N[107]), [], label_outcomes={"PA": absent()})
    write(seg_path(root), json.dumps(segs, indent=1))
    return root


def change_every_way(root):
    """101 stays outlined, 102 stays a negative; 103 is unfinished; 104 gains a mask waiting
    for an expert ID; 105 gains an undecided PA mask; 106's outline is rejected and PA
    recorded absent (a negative now); 107 gains an accepted outline; 108 is new and outlined."""
    with open(seg_path(root)) as fh:
        segs = json.load(fh)
    raw = os.path.join(root, RUN, "step4test_combinedAnnotate", "routed_input", "raw")
    segs[N[103]]["reviewed"] = False
    segs[N[104]]["masks"].append(mask(9, "", status="pending", review=True))
    segs[N[105]]["masks"].append(mask(8, "PA", status="pending"))
    segs[N[106]]["masks"] = [mask(3, "PA", status="rejected")]
    segs[N[106]]["label_outcomes"] = {"PA": absent()}
    segs[N[107]]["masks"] = [mask(7, "PA")]
    segs[N[107]]["label_outcomes"] = {}
    N[108] = "TCRMP20161003_clip_BPT_T108.jpg"
    STEM[108] = os.path.splitext(N[108])[0]
    segs[N[108]] = seg_entry(make_image(raw, N[108]), [mask(6, "PA")])
    write(seg_path(root), json.dumps(segs, indent=1))


def the_whole_account_matches_the_build():
    from _matrix.composite import build_composite, composite_root, preview_rebuild, rebuild_from_recipe
    root = every_reason_root()
    try:
        build_composite(root, "set_e", ["PA"], by="LO")
        d = os.path.join(composite_root(root), "set_e")
        m0 = meta(d)
        check(m0["n_images"] == 7 and sorted(m0["negatives"]) == sorted([STEM[102], STEM[103], STEM[107]]),
              f"the set starts with 7 pictures, 3 of them negatives: {m0['n_images']} {m0['negatives']}")
        change_every_way(root)
        pv = preview_rebuild(root, "set_e")
        a = pv.get("account") or {}
        want = {"images_before": 7, "images_after": 5,
                "outlined_before": 4, "outlined_kept": 1, "outlined_added": 2,
                "outlined_dropped": {"expert_beside_outline": 1, "pending": 1, "now_negative": 1},
                "negatives_before": 3, "negatives_kept": 1, "negatives_added": 1,
                "negatives_dropped": {"unanswered": 1, "now_outlined": 1}}
        for k, v in want.items():
            check(a.get(k) == v, f"preview account {k} = {v}: {a.get(k)}")
        lines = pv.get("account_lines") or []
        check(len(lines) == 3 and lines[0] == "Images in the set: 7 now, 5 after the rebuild.",
              f"the account opens with the images now and after: {lines[:1]}")
        check(lines[1].startswith("Outlined images: 1 kept, 3 dropped (") and lines[1].endswith(", 2 added.")
              and "1 beside a mask waiting for an expert ID: export again after the ID" in lines[1]
              and "1 beside a mask not yet accepted or rejected: accept or reject it" in lines[1]
              and "1 now without an outline, so a negative" in lines[1],
              f"then the outlined images kept, dropped with each reason and the step that settles it, and added: {lines[1:2]}")
        check(lines[2] == ("Negatives: 1 kept, 2 dropped (1 where nobody recorded that every label of the set is "
                           "absent: open each and save it; 1 now with an outline), 1 added."),
              f"then the negatives: {lines[2:3]}")
        warns = pv.get("preview_warnings") or []
        check(len(warns) == 1 and warns[0].startswith("This rebuild drops 3 outlined images: ")
              and warns[0].endswith("."), f"dropping an outlined image is a warning: {warns}")
        _one_term(lines + warns + (pv.get("left_out_lines") or []) + [pv.get("preview_sentence") or ""],
                  "the every-reason preview")
        res = rebuild_from_recipe(root, "set_e", "AL")
        built = meta(d)
        _one_term((res.get("account_lines") or []) + [res.get("rebuild_sentence") or "", res.get("rebuild_done") or ""],
                  "the every-reason result")
        check(res.get("account") == a, f"the build's account is the preview's: {res.get('account')}")
        check(built["n_images"] == a["images_after"], f"the built set holds the images the preview said: {built['n_images']}")
        check(len(built["negatives"]) == a["negatives_kept"] + a["negatives_added"],
              f"and the negatives: {built['negatives']}")
        check(res.get("account_lines") == lines, "and the result shows the same account")
        note = res.get("rebuild_sentence") or ""
        check("it holds 5 images where it held 7" in note
              and "1 of its 4 outlined images kept, 3 dropped and 2 added" in note
              and "1 of its 3 negatives kept" in note, f"the result sentence names the same counts: {note!r}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def an_image_whose_file_is_gone_is_counted_as_the_set_lists_it():
    """A set's image whose file has gone since the build is still one of the
    set's images now: the preview counts it before, drops it for its missing
    file with the warning, and equals the built set on every count."""
    from _matrix.composite import build_composite, composite_root, preview_rebuild, rebuild_from_recipe
    root = fresh_root()
    try:
        build_composite(root, "set_g", ["PA"], by="LO")
        d = os.path.join(composite_root(root), "set_g")
        check(meta(d)["n_images"] == 4, f"the set starts with 4 images: {meta(d)['n_images']}")
        raw = os.path.join(root, RUN, "step4test_combinedAnnotate", "routed_input", "raw")
        src = os.path.join(raw, N[104])
        if not os.path.exists(src):
            src = next(os.path.join(r, f) for r, _d, fs in os.walk(root) for f in fs
                       if f == N[104] and "_composite" not in r)
        moved = os.path.join(root, "moved_away")
        os.makedirs(moved)
        os.rename(src, os.path.join(moved, N[104]))
        pv = preview_rebuild(root, "set_g")
        a = pv.get("account") or {}
        check(a.get("images_before") == 4 and a.get("images_after") == 3,
              f"the preview counts the gone image among the set's 4 now, 3 after: {a}")
        check(a.get("outlined_dropped") == {"missing_image": 1},
              f"and drops it because its file is no longer found: {a.get('outlined_dropped')}")
        warns = pv.get("preview_warnings") or []
        check(any(w.startswith("This rebuild drops 1 outlined image: ") and "no longer found" in w for w in warns),
              f"with the warning: {warns}")
        res = rebuild_from_recipe(root, "set_g", "AL")
        keys = ("images_before", "images_after", "outlined_before", "outlined_kept", "outlined_added",
                "outlined_dropped", "negatives_before", "negatives_kept", "negatives_added", "negatives_dropped")
        built = res.get("account") or {}
        check(all(built.get(k) == a.get(k) for k in keys) and len(keys) == 10,
              f"the built set's account equals the preview on all ten counts: {built} {a}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def the_warning_names_the_biggest_reasons():
    from _matrix.composite import _keeps_none_warning
    counts = {"unanswered": 1438, "pending": 46, "unlabelled": 3, "unsigned": 17, "conflicting": 260}
    w = _keeps_none_warning(1764, counts)
    check(w.startswith("This rebuild keeps none of its 1764 negatives"), f"the count first: {w!r}")
    i1 = w.find("1438 images where nobody recorded")
    i2 = w.find("260 images whose record disagrees with its masks")
    i3 = w.find("46 images with a mask not yet accepted or rejected")
    check(0 < i1 < i2 < i3, f"the three biggest reasons, largest first: {w!r}")
    check("17 " not in w and " 3 " not in w, f"and no more than three: {w!r}")
    check(w.endswith("training on the rebuilt set would then have no negatives."), f"ending on training: {w!r}")
    w1 = _keeps_none_warning(5, {"pending": 5})
    check("5 images with a mask not yet accepted or rejected" in w1, f"one reason reads whole: {w1!r}")


def a_set_built_from_every_project_keeps_its_projects():
    from _matrix.composite import build_composite, composite_root, rebuild_from_recipe
    root = fresh_root()
    try:
        build_composite(root, "set_all", ["PA"], by="LO")
        d = os.path.join(composite_root(root), "set_all")
        before = meta(d)
        check(before["project_filter"] is None, "built from every project, the set records no filter")
        make_project(root, "run_new_20261230_bbbbbb", "new", "new", target_species="PA")
        res = rebuild_from_recipe(root, "set_all", "AL")
        after = meta(d)
        check(after["project_filter"] == before["projects"],
              f"a project made since stays out: {after['project_filter']}")
        check(res.get("negatives_dropped") == [], f"nothing changed, nothing dropped: {res.get('negatives_dropped')}")
        check("2 of its 2 negatives kept" in (res.get("rebuild_sentence") or ""), f"and it says so: {res.get('rebuild_sentence')!r}")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def refusals_change_nothing():
    from _matrix.composite import build_composite, composite_root, rebuild_from_recipe
    root = fresh_root()
    try:
        build_composite(root, "set_x", ["PA"], by="LO")
        d = os.path.join(composite_root(root), "set_x")
        before = view(d)
        for bad in ('{"labels": "PA"}', '{"labels": []}', 'not json', '[]'):
            with open(os.path.join(d, "composite.json")) as fh:
                keep = fh.read()
            write(os.path.join(d, "composite.json"), bad)
            shot = view(d)
            try:
                rebuild_from_recipe(root, "set_x", "AL")
                check(False, f"a recipe of {bad!r} is refused")
            except ValueError as e:
                check("recipe" in str(e) and str(e).endswith("."), f"a recipe of {bad!r} is refused with a sentence: {e}")
            check(view(d) == shot, f"and the set is as it was ({bad!r})")
            write(os.path.join(d, "composite.json"), keep)
        check(view(d) == before, "the set is exactly as it was after every refusal")
        try:
            rebuild_from_recipe(root, "no_such_set", "AL")
            check(False, "an unknown set is refused")
        except FileNotFoundError as e:
            check("no_such_set" in str(e), f"an unknown set is refused, naming it: {e}")
        for by in ("", "A1", "ABCDE", None):
            try:
                rebuild_from_recipe(root, "set_x", by)
                check(False, f"initials {by!r} are refused")
            except ValueError as e:
                check("initials" in str(e), f"initials {by!r} are refused: {e}")
        check(view(d) == before, "and none of them touched the set")
        names = sorted(os.listdir(os.path.join(d, "all_images"))), view(d)["composite.json"]
        shutil.rmtree(os.path.join(root, RUN))
        try:
            rebuild_from_recipe(root, "set_x", "AL")
            check(False, "a set whose project is gone is refused")
        except ValueError as e:
            check("no longer in the projects folder" in str(e), f"a set whose project is gone is refused: {e}")
        check((sorted(os.listdir(os.path.join(d, "all_images"))), meta_hash(d)) == names,
              "and the set is as it was")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def the_route_and_the_page():
    from flask import Flask
    from _matrix import blueprint as bpmod
    from _matrix.composite import build_composite
    root = fresh_root()
    try:
        build_composite(root, "set_w", ["PA"], by="LO")
        unfinish(root, N[102])
        app = Flask("a05_recipe_routes")
        app.register_blueprint(bpmod.make_blueprint(lambda: {"inprocess_root": root}, log_fn=lambda m: None),
                               url_prefix="/matrix")
        c = app.test_client()
        r = c.post("/matrix/api/composite/set_w/rebuild", json={})
        check(r.status_code == 400 and "initials" in (r.get_json() or {}).get("error", ""),
              f"no initials -> 400 with a sentence: {r.status_code} {r.get_json()}")
        r = c.post("/matrix/api/composite/no_such_set/rebuild", json={"by": "AL"})
        check(r.status_code == 404, f"an unknown set -> 404: {r.status_code}")
        r = c.post("/matrix/api/composite/..%2Fescape/rebuild", json={"by": "AL"})
        check(r.status_code in (400, 404), f"a name that leaves the set folder is refused: {r.status_code}")
        shot = view(os.path.join(root, "_composite", "set_w"))
        r = c.post("/matrix/api/composite/set_w/rebuild", json={"preview": True})
        body = r.get_json() or {}
        check(r.status_code == 200 and "keeps 1 of its 2 negatives" in body.get("preview_sentence", ""),
              f"a preview needs no initials and says what would change: {r.status_code} {body.get('preview_sentence')}")
        check(view(os.path.join(root, "_composite", "set_w")) == shot, "and the preview wrote nothing")
        r = c.post("/matrix/api/composite/set_w/rebuild", json={"preview": "yes", "by": "AL"})
        check(r.status_code == 400 and "preview" in (r.get_json() or {}).get("error", ""),
              f"a preview that is not true or false -> 400: {r.status_code}")
        r = c.post("/matrix/api/composite/set_w/rebuild", json={"by": "al"})
        body = r.get_json() or {}
        check(r.status_code == 200 and body.get("negatives_dropped") == [STEM[102]],
              f"a rebuild -> 200 naming the negative that left: {r.status_code} {body.get('negatives_dropped')}")
        check("rebuild_sentence" in body and body.get("by") == "AL", f"with its sentence, initials upper-cased: {body.get('by')}")
        with open(os.path.join(_SCRIPTS, "_matrix", "static", "matrix_stats.js"), encoding="utf-8") as fh:
            js = fh.read()
        check("'/api/composite/' + encodeURIComponent(c.name) + '/rebuild'" in js,
              "every set row posts its own rebuild route")
        i = js.find("Rebuild with current rules")
        check(i > 0, "the row's button reads Rebuild with current rules")
        tip1 = ("Press this to see what rebuilding this training set under the current rules would do. "
                "VICARIUS reports the images, outlined images and negatives the rebuild keeps, drops "
                "and adds, and changes nothing yet.")
        tip2 = ("Press this to replace the training set with the rebuild. VICARIUS moves the old set, whole, "
                "into the _composite/_superseded folder of the projects folder, deletes nothing, and records "
                "your initials as the builder.")
        check(js.count("'" + tip1 + "'") == 1, "the preview button carries the reviewed tooltip, word for word")
        check(js.count("'" + tip2 + "'") == 1, "Rebuild now carries the reviewed tooltip, word for word")
        j = js.find('"Rebuild now"')
        k = js.rfind("control('button'", 0, j)
        check(k > 0 and "'class': 'btn is-prominent'" in js[k:j],
              "Rebuild now takes the error-coloured is-prominent class")
        check("if (!nowBtn.parentNode) btn.parentNode.insertBefore(nowBtn, note);" in js
              and "act3.appendChild(nowBtn)" not in js,
              "and joins the row only after the preview is shown")
        f = js.find("function drawRebuildNote(")
        body = js[f:js.find("\n  }", f)]
        check(f > 0 and 0 < body.find("mx-rebuild-warn") < body.find("mx-rebuild-line")
              < body.find("appendPathText(note, sentence)"),
              "a rebuild note draws its warning lines first, then one line per account line, then its sentence")
        w = js.find("drawRebuildNote(note, j.preview_warnings")
        check(w > 0 and w < js.find("j.account_lines", w) < js.find("j.preview_sentence", w),
              "the preview passes its warnings, then the account, then the nothing-changes sentence")
        pf = js.find("function previewRebuild(")
        check("left_out_lines" not in js[pf:js.find("function rebuildComposite(", pf)],
              "the reasons are listed once, in the account lines, not again in a separate left-out list")
        g = js.find("function appendPathText(")
        helper = js[g:js.find("\n  }", g)]
        check(g > 0 and "createElement('wbr')" in helper and "mx-path-seg" in helper,
              "a path breaks only after a slash: each segment whole, a break opportunity after each slash")
        _one_term(_feature_literals(js), "the page's rebuild strings")
        check(js.count("j.account_lines") == 2, "the preview and the result both draw the whole account")
        with open(os.path.join(_SCRIPTS, "_matrix", "static", "matrix.css"), encoding="utf-8") as fh:
            css = fh.read()
        check(".mx-rebuild-warn" in css and "var(--warning)" in css[css.find(".mx-rebuild-warn"):][:200],
              "the warning line is warning-coloured")
        check(".mx-path-seg" in css and "white-space: nowrap" in css[css.find(".mx-path-seg"):][:120],
              "a path segment never breaks inside")
        check("rebuild_sentence" in js, "the row shows the rebuild's sentence")
        check("preview: true" in js and "preview_sentence" in js,
              "the first press asks for the preview and shows its sentence")
        check('"Rebuild now"' in js, "and only a second press, on Rebuild now, replaces the set")
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main():
    for fn in (rebuild_keeps_the_recipe_and_drops_what_today_leaves_out,
               the_preview_says_what_a_rebuild_would_do_and_writes_nothing,
               the_warning_names_the_biggest_reasons,
               the_whole_account_matches_the_build,
               an_image_whose_file_is_gone_is_counted_as_the_set_lists_it,
               a_set_built_from_every_project_keeps_its_projects, refusals_change_nothing,
               the_route_and_the_page):
        print(f"\n== {fn.__name__}")
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            check(False, f"{fn.__name__} ran to the end: {e}\n{traceback.format_exc()}")
    print(f"\n{_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


if __name__ == "__main__":
    main()
