import functools
import os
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


EXTENSION = Path(__file__).resolve().parent.parent / "extension"


@pytest.fixture
def unpacked_extension():
    """Also run the live Chrome checks against a cleanly extracted release candidate."""
    return Path(os.environ.get("PHISHBANE_UNPACKED", EXTENSION)).resolve()


@pytest.fixture(scope="session")
def ext_server():
    """extension/ served on 127.0.0.1, so a page can import its ES modules and fetch its model files."""
    handler = type("Handler", (_Handler,), {"server_log": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, directory=str(EXTENSION)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.fixture(scope="session")
def playwright_session(browser):
    """The capture browser's sync Playwright driver, shared with the extension tests: a process runs only one."""
    return browser._pw


@pytest.fixture(scope="session")
def ext_page(ext_server, playwright_session):
    """A Chromium page on extension/tests/harness.html. Evaluate `await import('/src/<module>.js')` in it."""
    browser = playwright_session.chromium.launch(channel="chromium")
    page = browser.new_page()
    page.goto(f"{ext_server}/tests/harness.html")
    yield page
    browser.close()
