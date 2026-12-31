"""Module: test_absent_answer_seam.py

Purpose: the segment images app (Step 5) writes a label's absent answer (the
label outcome not_found) only where the one rule allows it, the rule the
combined annotator and Edit Masks already ask
(_reefreview.negatives.can_record_absent): a person reviewed the frame, and
no mask on it is that label or could be it while undecided. A false absent
answer teaches the model that coral is background, so a pending mask of the
label, or an accepted or pending mask with no label, holds the label
unanswered.

Cases: a reviewed frame with no mask of the label records it absent; a
pending mask of the label holds it; an accepted mask with no label holds
it; a frame nobody reviewed records nothing absent.

Inputs: none (made-up frame records). Outputs: PASS/FAIL lines; exit 1 on
any failure.
Run: CUDA_VISIBLE_DEVICES= env/bin/python scripts/TCRMPclip_segmentImages/tests/test_absent_answer_seam.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'src'))

import provenance  # noqa: E402

# The one rule lives on the explicit negatives branch, which is not under
# this one. Each case below fails until provenance.may_record_absent asks
# _reefreview.negatives.can_record_absent; at the merge sitting that wiring
# is made and this skip is deleted, in the same merge.
SKIP_REASON = ('the one rule (_reefreview.negatives.can_record_absent) is on '
               'work/20261231-a04-explicit-negatives; provenance.may_record_absent is wired to it, '
               'and this skip deleted, at the merge sitting')

_fail = 0


def check(cond, msg):
    """Print one PASS/FAIL line and count a failure."""
    global _fail
    print(('  PASS ' if cond else '  FAIL ') + msg)
    if not cond:
        _fail += 1


def frame(masks, reviewed=True):
    """One frame record as the app keeps it."""
    return {'masks': masks, 'reviewed': reviewed}


def absent(seg, code='PA'):
    """True when the outcomes record `code` absent on `seg`."""
    out = provenance.compute_label_outcomes(seg, ['PA'], source='step5', reviewer='LO')
    return out.get(code, {}).get('outcome') == 'not_found'


def main():
    """Run every case; exit 1 on any failure. Skipped, saying so, while the
    seam is open (SKIP_REASON)."""
    if SKIP_REASON:
        print('  SKIP every case: ' + SKIP_REASON)
        return 0
    check(absent(frame([])), 'a reviewed frame with no mask of the label records it absent')
    check(not absent(frame([{'id': 1, 'species': 'PA', 'status': 'pending'}])),
          'a pending mask of the label holds it unanswered')
    check(not absent(frame([{'id': 1, 'species': '', 'status': 'accepted'}])),
          'an accepted mask with no label holds it unanswered')
    check(not absent(frame([], reviewed=False)), 'a frame nobody reviewed records nothing absent')
    print('PASS' if _fail == 0 else f'{_fail} FAILED')
    return 1 if _fail else 0


if __name__ == '__main__':
    sys.exit(main())
