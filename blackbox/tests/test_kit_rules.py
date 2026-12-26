"""Module: blackbox/tests/test_kit_rules.py

Purpose: Keep the kit honest. No test imports the reef_point_seg package, none
         names a production folder, none sleeps for long, neither the tests nor
         the spec name a route that starts or stops a step or an annotator
         (those routes sweep the annotator ports of the whole machine), and the
         committed fixtures are exactly what the maker script would write.
Inputs:  the kit's own files and blackbox/openapi.yaml in the run's snapshot.
Outputs: pass or fail.
"""
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.smoke
TESTS = Path(__file__).resolve().parent
IMPORT_REEF_POINT_SEG = re.compile(
    r"^\s*(import|from)\s+(app|project_manager|orchestrator_config|pipeline_orchestrator)(\s|\.|$)",
    re.MULTILINE,
)
PRODUCTION = re.compile(r"/mnt/(rip|tear)|/home/bizon")
SLEEP = re.compile(r"time\.sleep\(\s*([0-9.]+)")
MAX_SLEEP_S = 1.0
# A path whose last part is run, stop, launch, kill or restart: the orchestrator's
# step and annotator launch and stop routes (POST /api/step/<n>/run,
# /api/step/step4test/run, /api/annotate/stop, ...). all_runs and run_info do not match.
LAUNCH_PATH = re.compile(r"/(run|stop|launch|kill|restart)(?=[\"'/?]|$)")
SPEC = TESTS.parent / "openapi.yaml"


def kit_sources() -> list[Path]:
    return sorted(TESTS.glob("*.py"))


def test_no_test_imports_the_orchestrator_package():
    offenders = [p.name for p in kit_sources() if IMPORT_REEF_POINT_SEG.search(p.read_text())]
    assert not offenders, f"these files import reef_point_seg orchestrator code: {offenders}"


def test_no_test_names_a_production_path():
    offenders = {p.name: PRODUCTION.findall(p.read_text()) for p in kit_sources()
                 if p.name != Path(__file__).name and PRODUCTION.search(p.read_text())}
    assert not offenders, offenders


def test_no_sleep_is_longer_than_polling_needs():
    long_sleeps = [(p.name, m) for p in kit_sources() for m in SLEEP.findall(p.read_text()) if float(m) > MAX_SLEEP_S]
    assert not long_sleeps, long_sleeps


def test_no_launch_or_stop_route_is_named_by_a_test_or_the_spec():
    in_tests = {p.name: LAUNCH_PATH.findall(p.read_text()) for p in kit_sources()
                if p.name != Path(__file__).name and LAUNCH_PATH.search(p.read_text())}
    in_spec = [path for path in yaml.safe_load(SPEC.read_text())["paths"] if LAUNCH_PATH.search(path)]
    assert not in_tests and not in_spec, {"tests": in_tests, "spec": in_spec}


def test_committed_fixtures_match_the_maker_script(fixtures_dir):
    done = subprocess.run([sys.executable, str(fixtures_dir / "make_fixtures.py"), "--check"],
                           capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
