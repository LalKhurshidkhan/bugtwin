import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from bugtwin.errors import BugTwinError
from bugtwin.github import download_reports


def issue(number, **extra):
    return {"number": number, "title": f"Bug {number}", "body": None, "state": "open",
            "html_url": f"https://github.com/a/b/issues/{number}", **extra}


@pytest.fixture
def github():
    """A small stand-in for GitHub: two pages of issues for a/b, errors for the rest."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            base = f"http://127.0.0.1:{self.server.server_port}"
            status, headers, body = 200, {}, []
            if self.path.startswith("/repos/a/b/"):
                if "page=2" in self.path.replace("per_page", ""):
                    body = [issue(1)]
                else:
                    body = [issue(3), issue(2, pull_request={})]
                    headers["Link"] = f'<{base}/repos/a/b/issues?page=2>; rel="next"'
            elif self.path.startswith("/repos/a/evil/"):
                headers["Link"] = '<https://evil.example/x>; rel="next"'
            elif self.path.startswith("/repos/a/limited/"):
                status, headers = 403, {"X-RateLimit-Remaining": "0"}
            else:
                status = 404
            self.send_response(status)
            for item in headers.items():
                self.send_header(*item)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_reads_all_pages_and_skips_pull_requests(github):
    reports = download_reports("A/b", api=github)
    assert [r["number"] for r in reports] == [3, 1]
    assert reports[0]["body"] == ""


def test_limit(github):
    assert len(download_reports("a/b", limit=1, api=github)) == 1


@pytest.mark.parametrize(
    "repo, message",
    [("a/missing", "no repository"), ("a/limited", "rate limit"), ("a/evil", "another site"),
     ("nonsense", "owner/name"), ("a/..", "owner/name")],
)
def test_problems_are_explained(github, repo, message):
    with pytest.raises(BugTwinError, match=message):
        download_reports(repo, api=github)
