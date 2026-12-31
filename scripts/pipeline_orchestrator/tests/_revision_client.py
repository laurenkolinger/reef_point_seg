"""A Flask test client that sends the open project's revision, as the page does.

Module: scripts/pipeline_orchestrator/tests/_revision_client.py
Purpose: the orchestrator refuses a settings save (PUT /api/project/config/<n>)
    and a Start (POST /api/step/<n>/run, POST /api/step/step4test/run) whose
    "_revision" is not the open project's config_revision, so a stale window
    can never overwrite settings. The page always sends it. Suites written
    before that rule test other things (launch guards, commands, names); this
    client adds the current revision to their requests the way the page does,
    so they keep testing what they were written for. A request that already
    names "_revision", or whose body is not a JSON object, is sent unchanged,
    so a suite can still test a stale or missing revision on purpose. A
    project a suite built only in memory gets its project.json written once
    before its first save or Start, as a real project always has one.
Inputs: the imported orchestrator module (app), passed to install().
Outputs: none; install() wraps app.create_app so every app it builds uses
    RevisionClient as its test client.
"""
import re
from pathlib import Path

from flask.testing import FlaskClient

_REVISION_ROUTES = re.compile(r"^/api/(project/config/\d+|step/(\d+|step4test)/run)/?$")
_INSTALLED = "_revision_client_installed"


def _revision_body(appmod, path, kwargs):
    """Return kwargs with "_revision" added to the JSON body when it is due.

    appmod: the orchestrator module. path: the request path. kwargs: the
    keyword arguments of the test-client call. A body is due a revision when
    the path is a save or Start route, a project is open, and the body is a
    JSON object (or absent) that names no "_revision".
    """
    project = getattr(appmod, "current_project", None)
    if project is None or not isinstance(path, str) or not _REVISION_ROUTES.match(path.split("?")[0]):
        return kwargs
    if "data" in kwargs:
        return kwargs
    body = kwargs.get("json")
    body = {} if body is None else body
    if not isinstance(body, dict) or "_revision" in body:
        return kwargs
    _write_missing_project_file(appmod, project)
    out = dict(kwargs)
    out["json"] = {**body, "_revision": appmod._config_revision(project)}
    return out


def _write_missing_project_file(appmod, project):
    """Write project.json for a project a suite built only in memory.

    A settings save now changes project.json on disk under its lock (and
    refuses when there is none), the way a real project opened through
    load_project always has one. A suite that put a project dict straight into
    app.current_project gets that file written once, from the same dict, before
    its first save or Start. An existing file is never touched.
    appmod: the orchestrator module. project: the open project dict.
    """
    project_dir = project.get("project_dir") if isinstance(project, dict) else None
    if not project_dir:
        return
    path = Path(project_dir) / "project.json"
    if Path(project_dir).is_dir() and not path.exists():
        appmod.pm.save_project(project)


def install(appmod):
    """Make every app appmod.create_app() builds hand out a RevisionClient.

    appmod: the imported orchestrator module. Idempotent. Returns None.
    Raises TypeError when appmod has no create_app.
    """
    if not callable(getattr(appmod, "create_app", None)):
        raise TypeError("install needs the orchestrator module (app), which defines create_app")
    if getattr(appmod, _INSTALLED, False):
        return

    class RevisionClient(FlaskClient):
        """FlaskClient whose put and post carry the open project's revision."""

        def put(self, path, *args, **kwargs):
            """PUT with the open project's revision added when it is due."""
            return super().put(path, *args, **_revision_body(appmod, path, kwargs))

        def post(self, path, *args, **kwargs):
            """POST with the open project's revision added when it is due."""
            return super().post(path, *args, **_revision_body(appmod, path, kwargs))

    original = appmod.create_app

    def create_app(*args, **kwargs):
        """The orchestrator's create_app, with RevisionClient as test client."""
        app = original(*args, **kwargs)
        app.test_client_class = RevisionClient
        return app

    appmod.create_app = create_app
    setattr(appmod, _INSTALLED, True)
