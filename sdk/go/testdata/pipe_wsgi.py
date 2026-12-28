"""Dispatch real client requests to the same WSGI apps without a listener."""
from io import BytesIO
import json
import sys
from wsgiref.util import setup_testing_defaults


def serve(lookup, account_for=lambda account: account):
    for line in sys.stdin:
        req = json.loads(line)
        body = req["body"].encode()
        path = req["path"].encode().decode("latin-1")
        environ = {"REQUEST_METHOD": req["method"], "PATH_INFO": path, "wsgi.input": BytesIO(body),
                   "CONTENT_LENGTH": str(len(body)), "CONTENT_TYPE": req["type"],
                   "HTTP_X_ECS_MIN_EPOCH": req["min_epoch"] or "0",
                   "HTTP_X_API_KEY": account_for(req["account"])}
        setup_testing_defaults(environ)
        codes = []
        app = lookup(req)
        raw = b"".join(app(environ, lambda code, headers: codes.append(int(code.split()[0]))))
        print(json.dumps({"status": codes[0], "body": raw.decode()}), flush=True)
