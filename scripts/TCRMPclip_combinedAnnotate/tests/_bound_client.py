"""Module: _bound_client.py

Purpose: a Flask test client for the older annotator suites that binds every
frame change to the frame's picture identity and revision as the server holds
them just before the request, as the page does after it loads a frame (save
binding, A03). A request that already carries a binding header is sent as
written, so a suite can still send a stale or missing binding on purpose.

Inputs: the annotator module (src/app.py imported as `app`). Outputs: none;
install() makes that module's Flask app build this client.

Run: imported by the suites in this folder; not a suite itself.
"""
from urllib.parse import unquote, urlsplit

from flask.testing import FlaskClient
from werkzeug.datastructures import Headers
from werkzeug.exceptions import HTTPException


def _bound_frame(annotator, path, method):
    """The frame a request changes, or None when its route is not bound.

    Args:
        annotator: the imported annotator module.
        path: the request path, query string allowed.
        method: the HTTP method, upper case.

    Returns:
        The frame's file name from the route's own URL argument, or None.
    """
    adapter = annotator.app.url_map.bind('localhost')
    try:
        endpoint, values = adapter.match(urlsplit(path).path, method=method)
    except HTTPException:
        return None
    view = annotator.app.view_functions.get(endpoint)
    if not getattr(view, 'binds_loaded_frame', False):
        return None
    return unquote(values.get('filename', '')) or None


def install(annotator):
    """Make `annotator.app.test_client()` bind every frame change.

    Args:
        annotator: an imported annotator module (app.py).

    Returns:
        True when installed; False, changing nothing, for an annotator with
        no save binding (the editMasks twin some suites run as well).
    """
    if not all(hasattr(annotator, name) for name in ('app', 'frame_binding', 'IMAGE_HEADER', 'REVISION_HEADER')):
        return False

    class BoundClient(FlaskClient):
        """A test client that adds the frame's binding to every frame change."""

        def open(self, *args, **kwargs):
            """Send one request, bound to its frame when its route is bound."""
            path = args[0] if args and isinstance(args[0], str) else kwargs.get('path', '')
            method = str(kwargs.get('method') or 'GET').upper()
            frame = _bound_frame(annotator, path, method) if isinstance(path, str) else None
            if frame:
                headers = Headers(kwargs.get('headers') or {})
                if annotator.IMAGE_HEADER not in headers and annotator.REVISION_HEADER not in headers:
                    binding = annotator.frame_binding(frame)
                    if binding['image_id']:
                        headers[annotator.IMAGE_HEADER] = binding['image_id']
                    if binding['revision']:
                        headers[annotator.REVISION_HEADER] = binding['revision']
                kwargs['headers'] = headers
            return super().open(*args, **kwargs)

    annotator.app.test_client_class = BoundClient
    return True
