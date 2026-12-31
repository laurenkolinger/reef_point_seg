"""Module: test_kept_edit_page_edit.py

Purpose: Edit Masks keeps a click add, a box add or a drawn edit refused
because the frame changed, and sends it again on one press, exactly as the
combined annotator does (A03b). Runs the combined annotator's
test_kept_edit_page.py against Edit Masks (VEGA_ANNOTATOR=editMasks).

Inputs: none. Outputs: the PASS/FAIL lines of that suite; exit 1 on any failure.
Run: CUDA_VISIBLE_DEVICES= env/bin/python scripts/TCRMPclip_editMasks/tests/test_kept_edit_page_edit.py
"""
import os
import runpy
import sys

SUITE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                     "TCRMPclip_combinedAnnotate", "tests", "test_kept_edit_page.py")

if __name__ == "__main__":
    os.environ["VEGA_ANNOTATOR"] = "editMasks"
    sys.path.insert(0, os.path.dirname(SUITE))
    sys.argv = [SUITE]
    runpy.run_path(SUITE, run_name="__main__")
