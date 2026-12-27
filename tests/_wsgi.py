"""Exercise the same urllib requests in memory. Set ECS_TEST_LIVE_HTTP=1 for TCP."""
from contextlib import contextmanager
from http.client import HTTPMessage
from io import BytesIO
import os
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.response import addinfourl
from wsgiref.util import setup_testing_defaults


@contextmanager
def wsgi_transport():
    if os.environ.get("ECS_TEST_LIVE_HTTP") == "1":
        yield
        return

    def open_request(request, *, timeout):
        url = urlsplit(request.full_url)
        body = request.data or b""
        environ = {
            "REQUEST_METHOD": request.get_method(),
            "PATH_INFO": url.path,
            "QUERY_STRING": url.query,
            "REMOTE_ADDR": url.hostname,
            "CONTENT_LENGTH": str(len(body)),
            "CONTENT_TYPE": request.get_header("Content-type", ""),
            "wsgi.input": BytesIO(body),
        }
        setup_testing_defaults(environ)
        for key, value in request.header_items():
            environ["HTTP_" + key.upper().replace("-", "_")] = value

        def start_response(status, headers):
            response.code = int(status.split()[0])
            for key, value in headers:
                response.headers[key] = value

        response = addinfourl(BytesIO(), HTTPMessage(), request.full_url)
        application = make_server.call_args.args[2]
        response.fp.write(b"".join(application(environ, start_response)))
        response.fp.seek(0)
        if response.status >= 400:
            raise HTTPError(request.full_url, response.status, "request failed", response.headers, response.fp)
        return response

    with patch("ecs.service.make_server") as make_server, patch("urllib.request.urlopen", open_request):
        make_server.return_value.server_port = 80
        yield
