"""An export cut at any point keeps the last valid release, in the combined annotator (A05).

The cases live in scripts/tests/_export_cut_route.py and run here against
this app's own export route: an exception part way through the exporter, a
failed reconcile and a killed process each leave the last complete export
exactly as it was and mark no frame of the cut batch exported; the next
export publishes and says in one sentence that the earlier attempt was cut
and where its pieces went. Run with env/bin/python, no graphics card (the
SAM engine is never loaded).
"""
import os as _iso_os
import sys as _iso_sys
_iso_dir = _iso_os.path.dirname(_iso_os.path.abspath(__file__))
while _iso_os.path.basename(_iso_dir) != 'scripts' and _iso_dir != _iso_os.path.dirname(_iso_dir):
    _iso_dir = _iso_os.path.dirname(_iso_dir)
_iso_sys.path.insert(0, _iso_os.path.join(_iso_dir, 'tests'))
import _isolation
_isolation.install()

import os
import sys
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
os.environ.setdefault('TCRMP_TARGET_SPECIES', 'PA')
os.environ.setdefault('TCRMP_MANUAL_ANNOTATE', '1')
os.environ.setdefault('TCRMP_REVIEW_BATCH_SIZE', '20')

_fail = 0
_pass = 0


def check(c, m):
    global _fail, _pass
    print(("  PASS " if c else "  FAIL ") + m)
    if c:
        _pass += 1
    else:
        _fail += 1


def main():
    try:
        import app as A
        import _export_cut_route as CASES
        CASES.run_cases(A, check, 'a05_ca_')
        CASES.run_gone_cases(A, check, 'a05_ca_gone_')
        CASES.run_put_back_cases(A, check, 'a05_ca_back_')
        CASES.run_checker_contradiction_cases(A, check, 'a05_ca_cic_')
    except Exception as e:  # noqa: BLE001
        check(False, f"the cases ran to the end: {e}\n{traceback.format_exc()}")
    print(f"\n{_pass} passed, {_fail} failed")
    sys.exit(1 if _fail else 0)


if __name__ == '__main__':
    main()
