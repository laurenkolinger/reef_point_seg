"""House-rule checks for the Edit Masks review screen (T20261016-221500).

The 2026-10-16 pixel review found four defects in
scripts/TCRMPclip_editMasks/src/templates/index.html: species show as bare
codes with no full name beside them; the page carries no "Lauren Olinger"
footer credit; the "Refine round: reviewing N" chip shows even when N is 0;
and four tooltips open with "Your" or "This" or address the reader as "you".
This suite pins the fix for all four so none of them comes back silently.

Rendering and DOM probing only, the same harness as
test_editmasks_layout_stability.py (combinedAnnotate's tests, which also
covers Edit Masks): a static jinja2 render of the template for the checks
Jinja alone decides (the species popup, the footer, the tooltip text), and
headless Chrome for the checks that need the live page's JS state (the mask
list's labelNameFor, the loop banner, the frame timer's title). No server,
no SAM3, no GPU. Chrome needs a short TMPDIR on this box (its socket path is
limited); run_all_tests.sh provides one.

VG7 review round 1 (2026-10-30) added three more cases: escHtml itself
(happy path and null/undefined/numeric input); the mask list with a hostile
species/name (a tag and a quote an operator could enter through the relabel
API, PUT /api/image/<file>/masks), proving it renders as text and never
breaks the row's title attribute; and the resolved name's italic style in
both the mask list and the species popup.

No pytest. Run with the unified env python:
    env/bin/python scripts/TCRMPclip_editMasks/tests/test_editmasks_house_rules.py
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

import html
import json
import os
import re
import subprocess
import sys
import tempfile

from jinja2 import Environment, FileSystemLoader

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(os.path.dirname(_HERE), 'src')
_TPL_DIR = os.path.join(_SRC, 'templates')

CHROME = "/usr/bin/google-chrome"
PROBE_TIMEOUT_S = 30
CHROME_ARGS = ["--headless", "--disable-gpu", "--hide-scrollbars", "--no-sandbox"]
WIDTHS = (946, 1280)
# Neither marker is a substring of the other, so the last start marker in the
# dumped DOM is the live result, never the probe's own script text.
_MARK_START = "@@EDITMASKS_HOUSE_PROBE_START@@"
_MARK_END = "@@EDITMASKS_HOUSE_PROBE_END@@"

# Tooltip openers the 2026-10-16 pixel review banned (CLAUDE.md tooltip rule).
_BANNED_OPENERS = ("you ", "your ", "this ")

# Two target labels: PA resolves through the project's own label list; ZZ
# deliberately carries no name anywhere, so the fallback-to-bare-code path
# (the one exception the house rule allows: "a code never stands alone"
# applies only when a name is actually on record) is exercised too.
LABELS = [
    {"code": "PA", "name": "Porites astreoides", "category": "Coral"},
    {"code": "ZZ", "name": "", "category": "Coral"},
]

FAILURES = []


def check(cond, name):
    """Record one assertion and print its verdict."""
    print("  %s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        FAILURES.append(name)


def _render():
    """Render the real template with the same stub context
    test_editmasks_layout_stability.py uses (plus LABELS above in place of
    its two-label fixture), so a change that breaks one suite breaks both
    the same way, as app.index's render_template call would.

    session_mode is 'resume', not 'edit': app.index's own _tpl_mode logic
    (scripts/TCRMPclip_editMasks/src/app.py) hands the template 'resume' for
    every edit session (confirmed by test_edit_boot.py), since editMasks
    never runs a standalone session. A direct Jinja render has no app.index
    in front of it to do that translation, so this stub does it instead.
    """
    env = Environment(loader=FileSystemLoader(_TPL_DIR))
    return env.get_template("index.html").render(
        default_input="/tmp/in", default_export="/tmp/inprocess/run_demo/4test",
        default_categories=["Target species only"],
        all_categories=["Target species only", "Coral"],
        target_species=[lbl["code"] for lbl in LABELS], target_labels=LABELS,
        default_review_dir="/tmp/review", default_contacts="a@b.c",
        target_species_only=True, reference_default=True,
        default_confidence=0.4, default_min_area=100, default_merge_dist=20,
        default_overlap="larger_wins", default_mask_size="generous",
        default_thin_ratio=0.12, default_simplify=1.5, default_exemplar=0.5,
        default_dev_tracker="cuda", default_dev_exemplar="cuda",
        orchestrator_url="", orchestrated=False,
        review_tagging_enabled=False, session_mode="resume",
    )


def _run_probe(probe_body, width, height=900):
    """Load a fresh render() with `probe_body` run on load; return its JSON.

    The probe runs in a classic script appended before </body>, so it sees
    the page's own top-level functions and state as bare names, the same
    technique test_editmasks_layout_stability.py uses.
    """
    page = _render()
    if "</body>" not in page:
        raise RuntimeError("the rendered page has no </body> to put the probe before")
    probe = ("<script>window.addEventListener('load', () => { const out = (() => {%s})(); "
             "const pre = document.createElement('pre'); "
             "pre.textContent = '%s' + JSON.stringify(out) + '%s'; "
             "document.body.appendChild(pre); });</script>") % (probe_body, _MARK_START, _MARK_END)
    page = page.replace("</body>", probe + "\n</body>")
    fd, path = tempfile.mkstemp(suffix=".html", prefix="editmasks_house_probe_")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(page)
        result = subprocess.run(
            [CHROME, *CHROME_ARGS, "--virtual-time-budget=2000",
             "--window-size=%d,%d" % (width, height), "--dump-dom", "file://" + path],
            capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
    finally:
        os.unlink(path)
    dom = result.stdout
    if _MARK_START not in dom or _MARK_END not in dom:
        raise RuntimeError("the probe never reported back (chrome rc=%s); stderr tail: %r"
                           % (result.returncode, result.stderr[-2000:]))
    start = dom.rindex(_MARK_START) + len(_MARK_START)
    raw = dom[start:dom.index(_MARK_END, start)]
    # --dump-dom re-serializes the live page as HTML text, which re-encodes
    # any &, < or > already inside the probe's own JSON.stringify output
    # (for example a value a probe deliberately returns containing one, to
    # prove escaping elsewhere on the page: VG7 review round 1). One
    # html.unescape() pass undoes exactly that one re-encoding so the
    # parsed value matches what the probe actually returned, not a second
    # layer of entities dump-dom added on top.
    return json.loads(html.unescape(raw))


def test_species_popup_shows_full_names_beside_codes():
    """The new-mask species popup pairs PA with its full name; ZZ, which has
    none on record, still renders (bare), never crashing the popup."""
    html = _render()
    popup = html[html.index('id="cat-popup"'):html.index('id="mode-indicator"')]
    check("Porites astreoides" in popup and "PA" in popup,
          "cat-popup: PA shows beside its full name Porites astreoides")
    check(popup.count("cat-row") == len(LABELS),
          "cat-popup: every target label renders its own row (got %d, want %d)"
          % (popup.count("cat-row"), len(LABELS)))
    check('onclick="assignNewMaskSpecies(\'ZZ\')"' in popup,
          "cat-popup: the ZZ button is still wired even with no name on record")
    check('<span class="cat-name">Porites astreoides</span>' in popup,
          "cat-popup: PA's name is in its own cat-name span, not just loose text")


def test_footer_credit_on_startup_and_review():
    """Lauren Olinger's attribution appears on the startup card and the
    review screen (platform rule: on every screen this window can show)."""
    html = _render()
    startup = html[html.index('id="startup"'):html.index('id="processing"')]
    review = html[html.index('id="review"'):]
    for name, fragment in (("startup", startup), ("review", review)):
        check("Lauren Olinger" in fragment and "mailto:lauren.olinger@uvi.edu" in fragment,
              "%s screen credits Lauren Olinger with a mailto link" % name)


_TITLE_RE = re.compile(r'title="([^"]*)"')


def test_no_tooltip_opens_with_you_your_or_this():
    """No title= tooltip in the rendered page opens with You, Your or This
    (the 2026-10-16 pixel review's specific complaint), checked generally
    (every tooltip on the page) and by the four exact phrases it named."""
    html = _render()
    offenders = []
    for m in _TITLE_RE.finditer(html):
        text = m.group(1).strip()
        if not text:
            continue
        lower = text.lower()
        if any(lower.startswith(opener) for opener in _BANNED_OPENERS):
            offenders.append(text)
    check(not offenders, "no tooltip opens with You/Your/This (found %r)" % offenders)
    check("Your initials" not in html,
          "the reviewer-initials tooltip no longer opens with Your")
    check("This is an active-learning refine round" not in html,
          "the loop-banner tooltip no longer opens with This")
    check("This frame: target" not in html,
          "the frame-timer tooltip's static markup no longer opens with This")


def test_frame_timer_title_never_says_this_frame():
    """The frame timer's title is fixed in its JS source too (the idle
    constant and the live template literal), not only the static markup:
    JS overwrites the static title the instant the page loads, so fixing
    only the HTML would never reach what a reviewer actually hovers over."""
    html = _render()
    check("This frame:" not in html,
          "no 'This frame:' literal survives anywhere on the page (static or JS)")
    for width in WIDTHS:
        r = _run_probe("""
          showScreen('review');
          const timerEl = document.getElementById('frame-timer');
          const out = {idle: timerEl.title};
          _frameStartMs = Date.now() - 4200;
          _frameTimesSec = [];
          _timerRender();
          out.live = timerEl.title;
          _frameStartMs = 0;
          _frameTimesSec = [];
          return out;
        """, width)
        check(not r["idle"].lower().startswith("this"),
              "%dpx: the idle timer title does not open with This (got %r)" % (width, r["idle"]))
        check(not r["live"].lower().startswith("this"),
              "%dpx: the live timer title does not open with This (got %r)" % (width, r["live"]))


_MASK_FIXTURES = [
    {"id": 1, "label": "A", "species": "PA", "name": "Porites astreoides",
     "status": "accepted", "area": 500, "score": 0.9},
    # No project name for ZZ and no saved name either: the one case the
    # house rule still allows a bare code.
    {"id": 2, "label": "B", "species": "ZZ", "name": "", "status": "pending",
     "area": 300, "score": 0.5},
    # A code the project's label list does not carry at all (not in LABELS),
    # named only by what this mask itself was saved with (adversarial case:
    # the page must still read it from the mask, never crash on a lookup miss).
    {"id": 3, "label": "C", "species": "XYZ", "name": "Custom thing",
     "status": "pending", "area": 200, "score": 0.4},
]

_MASK_LIST_PROBE = """
  showScreen('review');
  showOnlyTarget = false;
  currentData = {
    filename: 'TCRMPX_clip_AAA_T118.jpeg', masks: %s,
    reference_points: [], image_width: 200, image_height: 100,
  };
  renderMaskList();
  return Array.from(document.querySelectorAll('#mask-list li')).map(li => ({
    species: li.querySelector('.m-species').innerHTML,
    title: li.querySelector('.m-species').title,
    height: Math.round(li.getBoundingClientRect().height),
  }));
""" % json.dumps(_MASK_FIXTURES)


def test_mask_list_shows_full_names_beside_codes():
    """renderMaskList pairs a resolvable code with its name (from the
    project's label list, or from the mask's own saved name when the
    project's list has none); an unresolvable one still shows the bare
    code, never 'undefined' or a blank cell; and a name longer than the
    panel is wide ellipses in place instead of wrapping that row tall
    (2026-10-29 pixel review), with the full name left on the row's title."""
    for width in WIDTHS:
        rows = _run_probe(_MASK_LIST_PROBE, width)
        check(len(rows) == len(_MASK_FIXTURES),
              "%dpx: every fixture mask rendered a row (got %d, want %d)"
              % (width, len(rows), len(_MASK_FIXTURES)))
        species = [r["species"] for r in rows]
        check(any("Porites astreoides" in r and "PA" in r for r in species),
              "%dpx: PA (named by the project's label list) shows its full name "
              "beside the code (got %r)" % (width, species))
        check(any("Custom thing" in r and "XYZ" in r for r in species),
              "%dpx: XYZ (not in the label list, named only on the mask itself) "
              "still shows its full name beside the code (got %r)" % (width, species))
        check(any(r.strip() not in ("", "undefined", "null") and "ZZ" in r for r in species),
              "%dpx: ZZ (no name anywhere) still shows its bare code cleanly, no "
              "placeholder text (got %r)" % (width, species))
        check(any("Porites astreoides (PA)" == r["title"] for r in rows),
              "%dpx: the PA row's title carries the full name and code, so an "
              "ellipsed cell is never a dead end (got %r)"
              % (width, [r["title"] for r in rows]))
        heights = sorted({r["height"] for r in rows})
        check(len(heights) == 1,
              "%dpx: every row holds the same height, so a long name ellipses "
              "instead of wrapping its row tall (saw %s)" % (width, heights))


_HOSTILE_MASK_FIXTURES = [
    # A mask's name is operator data: the relabel API (PUT
    # /api/image/<file>/masks; app.py:2147-2148) writes it with zero
    # validation. A tag must render as literal text, never a real element,
    # and a quote must not break the row's title="..." attribute and spill
    # the rest of the name into new markup (VG7 review round 1,
    # Important #1).
    {"id": 9, "label": "D", "species": "XYZ2",
     "name": 'Custom <b>bold</b> name with a "quote" inside',
     "status": "pending", "area": 100, "score": 0.2},
]

_HOSTILE_MASK_LIST_PROBE = """
  showScreen('review');
  showOnlyTarget = false;
  currentData = {
    filename: 'TCRMPX_clip_AAA_T118.jpeg', masks: %s,
    reference_points: [], image_width: 200, image_height: 100,
  };
  renderMaskList();
  const li = document.querySelector('#mask-list li');
  return {
    rowCount: document.querySelectorAll('#mask-list li').length,
    boldChildren: document.querySelectorAll('#mask-list b').length,
    speciesText: li.querySelector('.m-species').textContent,
    speciesTitle: li.querySelector('.m-species').title,
    checkboxStillWired: li.querySelector('.m-check') !== null,
  };
""" % json.dumps(_HOSTILE_MASK_FIXTURES)


def test_mask_list_escapes_hostile_species_and_name():
    """A mask's name is written by the relabel API with no validation
    (app.py:2147-2148): a <tag> in it must render as literal text, never a
    real element, and a quote in it must not break the row's title="..."
    attribute and spill the rest of the name into new markup (VG7 review
    round 1, Important #1)."""
    expected_title = 'Custom <b>bold</b> name with a "quote" inside (XYZ2)'
    for width in WIDTHS:
        r = _run_probe(_HOSTILE_MASK_LIST_PROBE, width)
        check(r["rowCount"] == 1,
              "%dpx: the hostile fixture still renders its one row (got %d)" % (width, r["rowCount"]))
        check(r["boldChildren"] == 0,
              "%dpx: the embedded <b> tag never became a real element (got %d)" % (width, r["boldChildren"]))
        check("bold" in r["speciesText"],
              "%dpx: the tag's own text still shows, as literal text (got %r)" % (width, r["speciesText"]))
        check(r["speciesTitle"] == expected_title,
              "%dpx: the quote did not break the title attribute; the full name "
              "survives after it (got %r, want %r)" % (width, r["speciesTitle"], expected_title))
        check(r["checkboxStillWired"],
              "%dpx: the row's own checkbox still exists (a broken attribute would "
              "have spilled the rest of the name into new markup here) (got %r)"
              % (width, r["checkboxStillWired"]))


_LOOP_BANNER_PROBE = """
  showScreen('review');
  const chip = document.getElementById('loop-banner-chip');
  _updateLoopBanner(0);
  const zero = {display: chip.style.display, text: chip.textContent};
  _updateLoopBanner(3);
  const three = {display: chip.style.display, text: chip.textContent};
  _updateLoopBanner(1);
  const one = {display: chip.style.display, text: chip.textContent};
  return {zero, three, one};
"""


def test_refine_chip_hidden_when_batch_holds_no_proposed_frames():
    """The refine-round chip never reads "reviewing 0": it shows only when
    the batch actually holds model-proposed frames (T20261016-221500)."""
    for width in WIDTHS:
        r = _run_probe(_LOOP_BANNER_PROBE, width)
        check(r["zero"]["display"] == "none",
              "%dpx: the chip is hidden when the batch holds 0 proposed frames (got %r)"
              % (width, r["zero"]))
        check(r["three"]["display"] != "none" and "reviewing 3" in r["three"]["text"],
              "%dpx: the chip shows and reads 'reviewing 3' with 3 proposed frames (got %r)"
              % (width, r["three"]))
        check(r["one"]["display"] != "none" and "reviewing 1 model-proposed frame." in r["one"]["text"],
              "%dpx: with exactly 1 frame the chip uses the singular (got %r)" % (width, r["one"]))


_LABEL_NAME_FOR_PROBE = """
  return {
    missingCode: labelNameFor(null, 'fallback'),
    emptyCode: labelNameFor('', 'fallback'),
    numericCode: labelNameFor(123, 'a number as a code must not throw'),
    projectWins: labelNameFor('PA', 'ignored, the project list already names PA'),
    fallbackUsed: labelNameFor('XYZ', 'Custom thing'),
    fallbackEqualsCode: labelNameFor('ZZ', 'ZZ'),
    noNameAnywhere: labelNameFor('ZZ', ''),
  };
"""


def test_label_name_for_handles_missing_and_malformed_input():
    """Unit test for the new labelNameFor helper: happy path (the project's
    label list), the fallback path (a mask's own saved name), and the
    failure paths (no code, a non-string code, a fallback equal to the
    code itself) all return a plain string, never throwing."""
    r = _run_probe(_LABEL_NAME_FOR_PROBE, 1280)
    check(r["missingCode"] == "", "a null code returns '' (got %r)" % r["missingCode"])
    check(r["emptyCode"] == "", "an empty code returns '' (got %r)" % r["emptyCode"])
    check(r["numericCode"] == "a number as a code must not throw",
          "a numeric code coerces to a string instead of throwing (got %r)" % r["numericCode"])
    check(r["projectWins"] == "Porites astreoides",
          "the project's label list wins over a fallback name (got %r)" % r["projectWins"])
    check(r["fallbackUsed"] == "Custom thing",
          "a mask's own saved name is used when the label list has none (got %r)" % r["fallbackUsed"])
    check(r["fallbackEqualsCode"] == "",
          "a fallback equal to the code itself is refused, not echoed back (got %r)"
          % r["fallbackEqualsCode"])
    check(r["noNameAnywhere"] == "",
          "nothing on record returns '' so the caller falls back to the bare code (got %r)"
          % r["noNameAnywhere"])


_ESC_HTML_PROBE = """
  return {
    ampersand: escHtml('a & b'),
    tag: escHtml('<b>bold</b>'),
    quote: escHtml('say "hi"'),
    nullish: escHtml(null),
    undef: escHtml(undefined),
    number: escHtml(42),
    plain: escHtml('Porites astreoides'),
  };
"""


def test_esc_html_escapes_every_markup_special_character():
    """Unit test for the new escHtml helper (ported from combinedAnnotate,
    VG7 review round 1, Important #1): the four characters that can break
    out of text content or an attribute (&, <, >, ") are all replaced, and
    a nullish or non-string input returns a safe string instead of
    throwing or leaking the literal word 'null'/'undefined'."""
    r = _run_probe(_ESC_HTML_PROBE, 1280)
    check(r["ampersand"] == "a &amp; b", "escHtml escapes & (got %r)" % r["ampersand"])
    check(r["tag"] == "&lt;b&gt;bold&lt;/b&gt;",
          "escHtml escapes < and > so a tag cannot be injected (got %r)" % r["tag"])
    check(r["quote"] == "say &quot;hi&quot;",
          'escHtml escapes " so an attribute cannot be broken out of (got %r)' % r["quote"])
    check(r["nullish"] == "", "a null input returns '' rather than the string 'null' (got %r)" % r["nullish"])
    check(r["undef"] == "", "an undefined input returns '' rather than the string 'undefined' (got %r)" % r["undef"])
    check(r["number"] == "42", "a numeric input coerces to a string instead of throwing (got %r)" % r["number"])
    check(r["plain"] == "Porites astreoides",
          "plain text with no special characters passes through unchanged (got %r)" % r["plain"])


_ITALIC_PROBE = """
  showScreen('review');
  showOnlyTarget = false;
  currentData = {
    filename: 'TCRMPX_clip_AAA_T118.jpeg', masks: %s,
    reference_points: [], image_width: 200, image_height: 100,
  };
  renderMaskList();
  showCatPopup();
  const catName = document.querySelector('#cat-popup .cat-name');
  const mName = document.querySelector('#mask-list .m-species .m-name');
  const mCode = document.querySelector('#mask-list .m-species .m-code');
  return {
    catNameStyle: catName ? getComputedStyle(catName).fontStyle : null,
    mNameStyle: mName ? getComputedStyle(mName).fontStyle : null,
    mCodeStyle: mCode ? getComputedStyle(mCode).fontStyle : null,
  };
""" % json.dumps(_MASK_FIXTURES)


def test_resolved_names_are_italic_like_the_quickadd_bar():
    """A resolved name beside a code is italic, the same house rule the
    quickadd bar's own .qa-name already follows unconditionally (CLAUDE.md,
    Prose and console: "species binomials in italic"); the dimmed code
    chip beside it stays roman (VG7 review round 1, Important #2)."""
    for width in WIDTHS:
        r = _run_probe(_ITALIC_PROBE, width)
        check(r["catNameStyle"] == "italic",
              "%dpx: the species popup's resolved name is italic (got %r)" % (width, r["catNameStyle"]))
        check(r["mNameStyle"] == "italic",
              "%dpx: the mask list's resolved name is italic (got %r)" % (width, r["mNameStyle"]))
        check(r["mCodeStyle"] == "normal",
              "%dpx: the dimmed code chip beside it stays roman, not italic (got %r)" % (width, r["mCodeStyle"]))


def _run(case):
    """Run one case; a probe that never reports back fails that case only."""
    print(case.__name__)
    try:
        case()
    except Exception as exc:
        check(False, "%s raised %s: %s" % (case.__name__, type(exc).__name__, exc))


def main():
    """Run every case and return the process exit code."""
    for case in (test_species_popup_shows_full_names_beside_codes,
                 test_footer_credit_on_startup_and_review,
                 test_no_tooltip_opens_with_you_your_or_this,
                 test_frame_timer_title_never_says_this_frame,
                 test_mask_list_shows_full_names_beside_codes,
                 test_mask_list_escapes_hostile_species_and_name,
                 test_refine_chip_hidden_when_batch_holds_no_proposed_frames,
                 test_label_name_for_handles_missing_and_malformed_input,
                 test_esc_html_escapes_every_markup_special_character,
                 test_resolved_names_are_italic_like_the_quickadd_bar):
        _run(case)
    print("PASS" if not FAILURES else "%d FAILED" % len(FAILURES))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
