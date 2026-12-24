"""Step 3 output informativeness: AST timestamps + missing-reason helper.

No-pytest harness: run with env/bin/python <this file>.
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

import os, sys, re
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), 'src'))
import select_images as si


def check(c, m):
    if not c:
        raise AssertionError(m)


def test_ast_timestamp_format():
    ts = si.ast_timestamp()
    check(re.match(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} AST$', ts),
          f'bad AST timestamp: {ts}')


def test_summary_has_eligibility_funnel():
    # build_summary_lines(...) is a new pure helper returning the funnel block.
    lines = si.build_summary_lines(
        candidates=100, eligible=70, selected=55, reserve=15,
        species_list=["PA"], achieved={"PA": 55}, target=55,
        exclusions={"image_missing": 2, "name_collision": 64, "bad_row": 25,
                    "bad_photo_path": 3})
    txt = "\n".join(lines)
    check("candidates" in txt and "eligible" in txt, "funnel labels present")
    check("PA" in txt and "55/55" in txt, "per-species achieved/target present")
    check("2 frames with no photo on disk" in txt, f"image_missing in words: {txt}")
    check("64 photos sharing a name" in txt, f"name_collision in words: {txt}")
    check("25 points with an unusable value" in txt, f"bad_row in words: {txt}")
    check("3 points with a refused photo path" in txt, f"bad_photo_path in words: {txt}")
    check("cpc_missing" not in txt and "pts_missing" not in txt, "retired reasons gone")


if __name__ == '__main__':
    fails = []
    for fn in (test_ast_timestamp_format,
               test_summary_has_eligibility_funnel):
        try:
            fn(); print(f'  PASS {fn.__name__}')
        except Exception as e:
            fails.append((fn.__name__, e)); print(f'  FAIL {fn.__name__}: {e}')
    print(f'\ntest_outputs_informative: {2 - len(fails)} passed, {len(fails)} failed')
    sys.exit(1 if fails else 0)
