import http.client
import json
import threading

import numpy as np
import pytest

from bugtwin import launcher, library
from bugtwin.server import App, make_server


class WordEmbedder:
    """A tiny stand-in for the language model: texts sharing words are similar."""

    def embed(self, texts):
        out = np.full((len(texts), 256), 0.001, dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, sum(word.encode()) % 256] += 1
        return out


@pytest.fixture
def web(tmp_path, monkeypatch):
    def download(repo, limit, label, progress):
        return [{"number": n, "title": f"{repo} bug {n}", "body": "", "state": "open", "url": None} for n in range(limit)]

    monkeypatch.setattr(library, "download_reports", download)
    app = App(tmp_path, WordEmbedder())
    server = make_server(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        connection.request(method, path, None if body is None else json.dumps(body), headers)
        response = connection.getresponse()
        data = response.read()
        return response.status, json.loads(data) if "json" in response.headers["Content-Type"] else data

    call.app = app
    yield call
    server.shutdown()
    server.server_close()


def test_page_and_sample_search(web):
    status, page = web("GET", "/")
    assert status == 200 and b"BugTwin" in page
    status, data = web("POST", "/api/search", {"text": "payment charged twice"})
    assert status == 200 and data["total"] == 30
    assert data["matches"][0]["title"] == "Payment charged twice"


def test_fetch_then_search_and_refresh(web):
    for limit in (3, 5):  # the second download must replace what was loaded
        assert web("POST", "/api/fetch", {"repo": "A/b_c__d", "limit": limit})[1] == {"repo": "a/b_c__d", "count": limit}
        assert web("GET", "/api/status")[1] == {"repos": ["a/b_c__d"], "progress": ""}
        assert web("POST", "/api/search", {"text": "bug", "repo": "a/b_c__d"})[1]["total"] == limit


def test_only_one_download_at_a_time(web):
    with web.app._fetching:
        status, data = web("POST", "/api/fetch", {"repo": "a/b", "limit": 1})
    assert status == 400 and "still running" in data["error"]


@pytest.mark.parametrize("path, body", [
    ("/api/search", {"text": "  "}), ("/api/search", {"text": 5}), ("/api/search", []),
    ("/api/search", {"text": "x", "repo": "a/never"}), ("/api/search", {"text": "x", "repo": "../../etc"}),
    ("/api/search", {"text": "x" * 200_000}),
    ("/api/fetch", {"repo": "nonsense", "limit": 5}), ("/api/fetch", {"repo": "a/b", "limit": 0}),
])
def test_bad_requests_are_explained(web, path, body):
    status, data = web("POST", path, body)
    assert status == 400 and data["error"]


def test_other_websites_are_refused(web):
    assert web("POST", "/api/search", {"text": "x"}, Origin="https://evil.example")[0] == 403
    assert web("GET", "/api/status", Host="evil.example")[0] == 403


def test_add_to_menu(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.setattr(launcher.sys, "platform", "linux")
    monkeypatch.setattr(launcher.sys, "executable", "/home/a b/python")
    assert 'Exec="/home/a b/python" -m bugtwin web\n' in launcher.add_to_menu().read_text()
