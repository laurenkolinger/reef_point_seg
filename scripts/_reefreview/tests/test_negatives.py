"""
Unit and adversarial tests for the one confirmed-negative rule
(_reefreview.negatives).

A frame counts as a confirmed negative only when a person reviewed it and
recorded "absent" with their initials and a time; a missing, pending or
unanswered case never does.

Run: env/bin/python scripts/_reefreview/tests/test_negatives.py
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

import copy
import os
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _SCRIPTS)

_fail = 0
_pass = 0


def check(cond, msg):
    global _fail, _pass
    print(("  PASS " if cond else "  FAIL ") + msg)
    if cond:
        _pass += 1
    else:
        _fail += 1


AT = '2026-10-05T20:37:00-04:00'


def absent(reviewer='AT', at=AT):
    """A label outcome a person's save records when a target has no outline."""
    return {'outcome': 'not_found', 'reviewed': True, 'source': 'step4test',
            'reviewer': reviewer, 'at': at}


def frame(**kw):
    """A reviewed frame with no masks and PA recorded absent by AT."""
    seg = {'image_path_abs': '/nowhere/F.jpg', 'masks': [], 'reviewed': True,
           'label_outcomes': {'PA': absent()}}
    seg.update(kw)
    return seg


def mask(status='accepted', species='PA', **kw):
    m = {'id': 1, 'status': status, 'species': species,
         'polygon_norm': [[0.1, 0.1, 0.2, 0.1, 0.2, 0.2]]}
    m.update(kw)
    return m


try:
    from _reefreview import negatives as N
except Exception as e:  # red run: the module does not exist yet
    print(f"  FAIL import _reefreview.negatives: {e}")
    print(f"\n0 passed, 1 failed")
    sys.exit(1)


def section(title):
    print(f"\n{title}")


def main():
    section("1. the one confirmed negative: reviewed, recorded absent, signed, dated")
    check(N.negative_status(frame()) == N.CONFIRMED_NEGATIVE,
          "a reviewed empty frame with PA absent by AT at a time is a confirmed negative")
    check(N.is_confirmed_negative(frame()) is True, "is_confirmed_negative agrees")
    two = frame(label_outcomes={'PA': absent(), 'MC': absent('MG')})
    check(N.negative_status(two) == N.CONFIRMED_NEGATIVE,
          "two labels each recorded absent by a named person: confirmed")
    rejected_only = frame(masks=[mask('rejected'), mask('rejected', species='')])
    check(N.negative_status(rejected_only) == N.CONFIRMED_NEGATIVE,
          "a frame whose masks were all rejected and PA recorded absent is confirmed")
    rejected_review = frame(masks=[mask('rejected', species='REVIEW', review=True)])
    check(N.negative_status(rejected_review) == N.CONFIRMED_NEGATIVE,
          "a rejected expert-review mask does not hold the frame back")

    section("2. unanswered: never reviewed, or no absent answer on record")
    oct_frame = frame(reviewed=False, exported=True)
    check(N.negative_status(oct_frame) == N.UNANSWERED,
          "the October shape (exported, review flag off, PA absent stamped) is unanswered")
    check(N.is_confirmed_negative(oct_frame) is False, "and never a confirmed negative")
    check(N.negative_status(frame(reviewed=None)) == N.UNANSWERED, "review flag missing: unanswered")
    check(N.negative_status(frame(reviewed='true')) == N.UNANSWERED,
          "review flag the string 'true' is not a person's review: unanswered")
    check(N.negative_status(frame(reviewed=1)) == N.UNANSWERED,
          "review flag the number 1 is not True: unanswered")
    no_flag = frame()
    del no_flag['reviewed']
    check(N.negative_status(no_flag) == N.UNANSWERED, "no review flag at all: unanswered")
    check(N.negative_status(frame(label_outcomes={})) == N.UNANSWERED,
          "reviewed but no outcome recorded (an old record): unanswered")
    nolo = frame()
    del nolo['label_outcomes']
    check(N.negative_status(nolo) == N.UNANSWERED,
          "reviewed with no label_outcomes block (made before outcomes existed): unanswered")
    check(N.negative_status(frame(label_outcomes=None)) == N.UNANSWERED,
          "label_outcomes null: unanswered")

    section("3. pending: a mask nobody accepted or rejected")
    check(N.negative_status(frame(masks=[mask('pending')])) == N.PENDING,
          "a pending PA mask on a reviewed frame recorded absent: pending, not negative")
    check(N.negative_status(frame(masks=[mask('pending', species='')])) == N.PENDING,
          "a pending mask with no species: pending")
    nostatus = mask()
    del nostatus['status']
    check(N.negative_status(frame(masks=[nostatus])) == N.PENDING,
          "a mask with no status at all: pending")
    check(N.negative_status(frame(masks=[mask('proposed')])) == N.PENDING,
          "an unknown status word: pending")
    check(N.negative_status(frame(masks=[mask(status=None)])) == N.PENDING,
          "status null: pending")
    check(N.negative_status(frame(reviewed=False, masks=[mask('pending')])) == N.PENDING,
          "unreviewed with a pending mask reports pending (the more specific reason)")

    section("4. awaiting an expert ID")
    rev = mask('accepted', species='REVIEW', review=True)
    check(N.negative_status(frame(masks=[rev])) == N.AWAITING_EXPERT,
          "an accepted REVIEW mask: awaiting expert, never a negative")
    check(N.negative_status(frame(masks=[mask('pending', species='PA', review=True)])) == N.AWAITING_EXPERT,
          "a pending mask flagged for review: awaiting expert")

    section("5. an accepted mask with no label")
    check(N.negative_status(frame(masks=[mask('accepted', species='')])) == N.UNLABELLED,
          "accepted mask, blank species: unlabelled, never an empty label file")
    check(N.negative_status(frame(masks=[mask('accepted', species='   ')])) == N.UNLABELLED,
          "accepted mask, whitespace species: unlabelled")
    check(N.negative_status(frame(masks=[mask('accepted', species=None)])) == N.UNLABELLED,
          "accepted mask, species null: unlabelled")

    section("6. unsigned: the absent answer has no person or no time")
    check(N.negative_status(frame(label_outcomes={'PA': absent(reviewer='')})) == N.UNSIGNED,
          "blank reviewer: unsigned")
    check(N.negative_status(frame(label_outcomes={'PA': absent(reviewer='  ')})) == N.UNSIGNED,
          "whitespace reviewer: unsigned")
    check(N.negative_status(frame(label_outcomes={'PA': absent(reviewer=None)})) == N.UNSIGNED,
          "reviewer null: unsigned")
    check(N.negative_status(frame(label_outcomes={'PA': absent(reviewer=7)})) == N.UNSIGNED,
          "reviewer a number: unsigned")
    check(N.negative_status(frame(label_outcomes={'PA': absent(at='')})) == N.UNSIGNED,
          "no time: unsigned")
    check(N.negative_status(frame(label_outcomes={'PA': absent(at='yesterday')})) == N.UNSIGNED,
          "a time that is not a time: unsigned")
    check(N.negative_status(frame(label_outcomes={'PA': absent(at='2026-10-05T20:37:00')})) == N.UNSIGNED,
          "a time with no offset (naive): unsigned")
    check(N.negative_status(frame(label_outcomes={'PA': absent(at=None)})) == N.UNSIGNED,
          "time null: unsigned")
    mixed = frame(label_outcomes={'PA': absent(), 'MC': absent(reviewer='')})
    check(N.negative_status(mixed) == N.UNSIGNED,
          "one label signed, another not: the frame is not confirmed")
    check(N.negative_status(frame(label_outcomes={'PA': absent(reviewer='<script>')})) == N.UNSIGNED,
          "reviewer text that is not initials: unsigned")
    check(N.negative_status(frame(label_outcomes={'PA': absent(reviewer='A' * 5000)})) == N.UNSIGNED,
          "a 5000-character reviewer: unsigned")

    section("7. conflicting: the record says present or pending, the frame has no mask")
    found = frame(label_outcomes={'PA': dict(absent(), outcome='found_manual')})
    check(N.negative_status(found) == N.CONFLICTING,
          "PA recorded found while the frame holds no accepted PA mask: conflicting")
    pend = frame(label_outcomes={'PA': absent(), 'MC': dict(absent(), outcome='pending_expert')})
    check(N.negative_status(pend) == N.CONFLICTING,
          "an expert ID recorded pending with no review mask: conflicting")
    odd = frame(label_outcomes={'PA': dict(absent(), outcome='maybe')})
    check(N.negative_status(odd) == N.CONFLICTING,
          "an outcome word nobody writes: conflicting, never read as absent")

    section("8. positive frames and scrapped frames")
    check(N.negative_status(frame(masks=[mask()])) == N.POSITIVE,
          "an accepted labelled mask makes the frame a positive")
    check(N.negative_status(frame(masks=[mask(), mask('pending')])) == N.POSITIVE,
          "a positive frame stays positive (pending masks on it are reported elsewhere)")
    check(N.negative_status(frame(scrapped=True)) == N.SCRAPPED, "scrapped is scrapped")
    check(N.negative_status(frame(scrapped=True, masks=[mask()])) == N.SCRAPPED,
          "scrapped wins over a positive mask")

    section("9. unreadable records are never negatives")
    check(N.negative_status(frame(masks='none')) == N.UNREADABLE, "masks a string: unreadable")
    check(N.negative_status(frame(masks={'a': 1})) == N.UNREADABLE, "masks a dict: unreadable")
    check(N.negative_status(frame(masks=[1, 'x'])) == N.UNREADABLE, "a mask that is not a record: unreadable")
    check(N.negative_status(frame(label_outcomes=['PA'])) == N.UNREADABLE, "label_outcomes a list: unreadable")
    check(N.negative_status(frame(label_outcomes={'PA': 'not_found'})) == N.UNREADABLE,
          "an outcome that is a bare word: unreadable")
    nomasks = frame()
    del nomasks['masks']
    check(N.negative_status(nomasks) == N.CONFIRMED_NEGATIVE,
          "no masks key on a reviewed, signed frame reads as no masks")
    for bad in (None, 'frame', 3, ['x']):
        try:
            N.negative_status(bad)
            check(False, f"a {type(bad).__name__} frame is refused")
        except TypeError:
            check(True, f"a {type(bad).__name__} frame is refused with TypeError")

    section("10. the rule never changes the record it reads")
    seg = frame(masks=[mask('pending')], label_outcomes={'PA': absent()})
    before = copy.deepcopy(seg)
    N.negative_status(seg)
    N.can_record_absent(seg, 'PA')
    check(seg == before, "negative_status and can_record_absent leave the frame untouched")

    section("11. can_record_absent: when a save may write an absent answer")
    check(N.can_record_absent(frame(), 'PA') is True, "a reviewed empty frame may record PA absent")
    check(N.can_record_absent(frame(reviewed=False), 'PA') is False,
          "an unreviewed frame may not (the export-time stamp of October)")
    check(N.can_record_absent(frame(masks=[mask('pending')]), 'PA') is False,
          "a pending PA mask: PA may not be recorded absent")
    check(N.can_record_absent(frame(masks=[mask('pending', species='MC')]), 'PA') is True,
          "a pending MC mask does not stop PA being recorded absent")
    check(N.can_record_absent(frame(masks=[mask('pending', species='')]), 'PA') is False,
          "a pending mask with no species could be PA: no absent answer")
    check(N.can_record_absent(frame(masks=[mask('accepted', species='')]), 'PA') is False,
          "an accepted mask with no species could be PA: no absent answer")
    check(N.can_record_absent(frame(masks=[mask('accepted')]), 'PA') is False,
          "an accepted PA mask: PA is present, never absent")
    check(N.can_record_absent(frame(masks=[mask('accepted', species='MC')]), 'PA') is True,
          "an accepted MC mask does not stop PA being absent")
    check(N.can_record_absent(frame(scrapped=True), 'PA') is False, "a scrapped frame records nothing")
    check(N.can_record_absent(frame(masks='bad'), 'PA') is False, "an unreadable frame records nothing")
    check(N.can_record_absent(frame(), '') is False, "a blank code is not a label")

    section("12. reason sentences: one plain sentence per reason")
    for reason in N.LEFT_OUT_REASONS:
        text = N.REASON_TEXT.get(reason, '')
        check(bool(text) and text.endswith('.') and '—' not in text and '–' not in text,
              f"{reason} has a plain sentence")
    check(N.CONFIRMED_NEGATIVE not in N.LEFT_OUT_REASONS and N.POSITIVE not in N.LEFT_OUT_REASONS,
          "the two exported states are not reasons to leave a frame out")

    section("13. count_left_out: counts by reason, in a fixed order")
    counts = N.count_left_out([N.UNANSWERED, N.PENDING, N.UNANSWERED, N.CONFIRMED_NEGATIVE, N.POSITIVE])
    check(counts == {N.UNANSWERED: 2, N.PENDING: 1}, f"counts only left-out reasons: {counts}")
    check(list(N.count_left_out([N.PENDING, N.UNANSWERED])) == [N.UNANSWERED, N.PENDING],
          "keys follow the fixed reason order")
    text = N.left_out_sentence({N.UNANSWERED: 132, N.PENDING: 1})
    check('133' in text and '132' in text and 'no absent answer saved' in text.lower(),
          f"left_out_sentence names the total and each reason: {text}")
    check(N.left_out_sentence({}) == '', "nothing left out: no sentence")
    counts = {N.UNANSWERED: 132, N.PENDING: 1}
    check(N.left_out_heading(counts) == "133 frames left out, not exported as negatives:",
          f"the heading names the total: {N.left_out_heading(counts)}")
    check(N.left_out_lines(counts) == ["132 with no absent answer saved: open each and save it",
                                       "1 with a mask not yet accepted or rejected: accept or reject it"],
          f"one line per reason, the count first, for the summary on screen: {N.left_out_lines(counts)}")
    check(text == N.left_out_heading(counts) + " " + "; ".join(N.left_out_lines(counts)) + ".",
          "the one-line sentence is the heading and the lines, separated by semicolons")
    check(all(',' not in N.REASON_SHORT[r] for r in N.LEFT_OUT_REASONS),
          "no reason phrase holds a comma, so the one-line sentence splits cleanly")
    check(N.left_out_heading({N.PENDING: 1}).startswith("1 frame left out"), "one frame: singular")
    check(N.left_out_heading({}) == '' and N.left_out_lines({}) == [], "nothing left out: no heading, no lines")

    section("14. labels_confirmed_absent: every label of a build recorded absent on the frame")
    two = frame(label_outcomes={'PA': absent(), 'MC': absent('MG')})
    check(N.labels_confirmed_absent(two, ['PA', 'MC']) is True, "PA and MC both recorded absent: True")
    check(N.labels_confirmed_absent(frame(), ['PA', 'MC']) is False,
          "MC never recorded (a label added after the review): False")
    check(N.labels_confirmed_absent(frame(reviewed=False), ['PA']) is False, "unreviewed: False")
    check(N.labels_confirmed_absent(frame(label_outcomes={'PA': absent(reviewer='')}), ['PA']) is False,
          "unsigned: False")
    ofav = frame(masks=[mask(species='OFAV')], label_outcomes={'PA': absent(), 'OFAV': dict(absent(), outcome='found_manual')})
    check(N.labels_confirmed_absent(ofav, ['PA']) is True,
          "a frame holding only OFAV, PA recorded absent, is a PA negative for a PA-only build")
    check(N.labels_confirmed_absent(frame(masks=[mask('pending')]), ['PA']) is False,
          "a pending PA mask: False")
    check(N.labels_confirmed_absent(frame(masks=[mask('pending', species='')]), ['PA']) is False,
          "a pending mask with no label: False")
    check(N.labels_confirmed_absent(frame(), []) is False, "an empty label list proves nothing: False")
    september = frame(masks=[mask()], label_outcomes={'PA': absent()})
    check(N.labels_confirmed_absent(september, ['PA']) is False,
          "an accepted PA polygon and a PA absent answer on one frame (September): never a PA negative")
    check(N.negative_status(september) == N.POSITIVE,
          "the September frame exports with its PA polygon, not as a negative")
    check(N.labels_confirmed_absent(frame(masks='x'), ['PA']) is False, "unreadable: False")
    check(N.labels_confirmed_absent('x', ['PA']) is False, "not a record: False")

    section("left-out wording names the thing counted")
    two = {N.UNANSWERED: 2, N.PENDING: 1}
    check(N.left_out_heading(two) == "3 frames left out, not exported as negatives:", "frames by default")
    try:
        check(N.left_out_heading(two, noun='image') == "3 images left out, not exported as negatives:",
              "a training set counts images")
        check(N.left_out_heading({N.PENDING: 1}, noun='image') == "1 image left out, not exported as negatives:",
              "one image in the singular")
        check(N.left_out_sentence(two, noun='image').startswith("3 images left out"), "the sentence takes the noun too")
    except TypeError as exc:
        check(False, f"the left-out heading takes the noun of the thing counted ({exc})")

    section("export_status: the state of a frame for an export of a label set (A04-1, A04-3)")
    es = getattr(N, 'export_status', None)
    check(callable(es), "the rule module names a frame's state for an export of a label set")
    if callable(es):
        both = {'PA': absent(), 'OA': absent()}
        check(es(frame(label_outcomes=both), ['PA', 'OA']) == N.CONFIRMED_NEGATIVE,
              "every export label answered absent and signed: a confirmed negative")
        check(es(frame(), ['PA', 'OA']) == N.UNANSWERED, "PA answered, OA not: unanswered")
        check(es(frame(label_outcomes={'XX': absent()}), ['PA']) == N.UNANSWERED,
              "an absent answer only for a code outside the export: unanswered")
        check(es(frame(label_outcomes=both), []) == N.UNANSWERED, "an export naming no label: unanswered")
        oa = mask(species='OA')
        check(es(frame(masks=[oa, mask('pending', species='PA')]), ['PA', 'OA']) == N.PENDING,
              "an OA outline beside an undecided PA mask: pending")
        check(es(frame(masks=[oa, mask('pending', species='')]), ['PA', 'OA']) == N.PENDING,
              "an OA outline beside an undecided mask with no label: pending")
        check(es(frame(masks=[oa, mask('pending', species='ZZ')]), ['PA', 'OA']) == N.POSITIVE,
              "an undecided mask of a code outside the export does not hold the frame")
        check(es(frame(masks=[oa, mask('pending', species='PA', review=True)]), ['PA', 'OA'])
              == getattr(N, 'EXPERT_BESIDE_OUTLINE', 'missing'),
              "an OA outline beside a mask waiting for an expert ID is left out: that mask may be PA (A04-7)")
        check(es(frame(masks=[oa]), ['PA', 'OA']) == N.POSITIVE, "an OA outline alone: positive")
        check(es(frame(masks=[mask('pending')]), ['PA']) == N.PENDING, "an undecided mask alone: pending, as before")
        check(es(frame(masks='x'), ['PA']) == N.UNREADABLE, "unreadable stays unreadable")
        check(es(frame(scrapped=True), ['PA']) == N.SCRAPPED, "scrapped stays scrapped")

    section("A04-6: only the export's own labels take part; every reason says how to settle it")
    if callable(es):
        mc = frame(masks=[mask(species='MC')],
                   label_outcomes={'PA': absent(), 'OA': absent(), 'MC': dict(absent(), outcome='found_manual')})
        check(es(mc, ['PA', 'OA']) == N.POSITIVE, "a frame holding only an unasked MC outline exports with it")
        signed = frame(label_outcomes={'PA': absent(), 'OA': absent()})
        check(es(signed, ['PA', 'OA']) == N.CONFIRMED_NEGATIVE,
              "PA and OA asked and both signed absent: a negative whatever other labels the batch holds")
    for reason in N.LEFT_OUT_REASONS:
        action = getattr(N, 'REASON_ACTION', {}).get(reason, '')
        check(bool(action) and ',' not in action and not action.endswith('.'),
              f"{reason} says in a few words how to settle it: {action!r}")
        line = N.left_out_lines({reason: 2})
        check(line == [f"2 {N.REASON_SHORT.get(reason)}: {action}"],
              f"{reason}: the summary line names the reason, then how to settle it: {line}")
    check('never reviewed or' not in N.REASON_SHORT.get(N.UNANSWERED, ''),
          "the unanswered reason names one state, not two joined with or")

    section("A04-7: an outline beside a mask waiting for an expert ID is left out, waiting for the expert")
    ebo = getattr(N, 'EXPERT_BESIDE_OUTLINE', None)
    check(ebo in N.LEFT_OUT_REASONS, f"the reason is counted and named: {ebo}")
    if callable(es) and ebo:
        oa = mask(species='OA')
        flag = mask(species='REVIEW', review=True)
        check(es(frame(masks=[oa, dict(flag, id=2)]), ['PA']) == ebo,
              "an OA outline beside an expert flag, export of PA: left out (the flag may be PA)")
        check(es(frame(masks=[oa, dict(flag, id=2)]), ['PA', 'OA']) == ebo,
              "the same frame in an export of PA and OA: left out")
        check(es(frame(masks=[oa, dict(flag, id=2, status='rejected')]), ['PA', 'OA']) == N.POSITIVE,
              "a rejected expert flag holds nothing back")
        check(es(frame(masks=[dict(flag, id=2)]), ['PA']) == N.AWAITING_EXPERT,
              "an expert flag alone still goes to the expert")
        check(bool(N.REASON_TEXT.get(ebo, '')) and bool(N.REASON_SHORT.get(ebo, '')),
              "the reason has its sentence and its short words")
    where = getattr(N, 'left_out_where', None)
    check(callable(where), "the rule module says where left-out images wait")
    if callable(where):
        check(where({N.UNANSWERED: 1}, noun='image') == "They wait in their annotator's queue.",
              f"left out for a person: they wait in the queue: {where({N.UNANSWERED: 1}, noun='image')}")
        check(where({N.UNANSWERED: 1, N.AWAITING_EXPERT: 1}, noun='image')
              == "Images waiting for an expert ID go to the expert; the others wait in their annotator's queue.",
              f"with expert flags: {where({N.UNANSWERED: 1, N.AWAITING_EXPERT: 1}, noun='image')}")
        check(where({}, noun='image') == '', "nothing left out: no line")


try:
    main()
except Exception:
    traceback.print_exc()
    _fail += 1

print(f"\n{_pass} passed, {_fail} failed")
sys.exit(1 if _fail else 0)
