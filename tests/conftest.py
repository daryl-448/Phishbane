import functools
import threading
from dataclasses import dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest

CAPTURE_FIXTURES = Path(__file__).parent / "fixtures" / "capture"


@dataclass
class FixtureServer:
    url: str
    port: int
    log: list[tuple[str, str]] = field(default_factory=list)


class _Handler(SimpleHTTPRequestHandler):
    server_log: list

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.server_log.append(("GET", self.path))
        if urlsplit(self.path).path == "/log":
            self.send_response(204)
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self):
        self.server_log.append(("POST", self.path))
        self.rfile.read(int(self.headers.get("content-length") or 0))
        self.send_response(200)
        self.end_headers()


@pytest.fixture(scope="session")
def capture_server():
    """The capture fixtures served on 127.0.0.1, with a log of every request."""
    log: list = []
    handler = type("Handler", (_Handler,), {"server_log": log})
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, directory=str(CAPTURE_FIXTURES)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield FixtureServer(f"http://127.0.0.1:{server.server_port}", server.server_port, log)
    server.shutdown()


@pytest.fixture(scope="session")
def browser():
    from livecapture.crawl import Browser

    with Browser() as b:
        yield b
