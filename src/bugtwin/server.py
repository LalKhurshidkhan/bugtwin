"""The web page: a small server that only this computer can reach."""
from __future__ import annotations

import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path

from bugtwin import library
from bugtwin.errors import BugTwinError
from bugtwin.github import check_repo
from bugtwin.library import CLOSE, Collection, sample_reports

MAX_BODY = 100_000
MAX_LIMIT = 10_000


class App:
    """What the page can do, separate from HTTP."""

    def __init__(self, home: Path, embedder):
        self.home = home
        self.embedder = embedder
        self.progress = ""
        self._fetching = threading.Lock()
        self._sample = Collection.build(sample_reports(), embedder)
        self._loaded: dict[str, tuple[int, Collection]] = {}

    def status(self) -> dict:
        return {"repos": library.saved_repos(self.home), "progress": self.progress}

    def search(self, request: dict) -> dict:
        text = request.get("text")
        if not isinstance(text, str) or not text.strip():
            raise BugTwinError("Describe the bug you are looking for.")
        collection = self._collection(request.get("repo"))
        matches = collection.search(text, self.embedder, 10)
        return {
            "total": len(collection.reports),
            "close": matches[0].score >= CLOSE,
            "matches": [
                {"score": m.score, **{k: m.report[k] for k in ("number", "title", "state", "url")}}
                for m in matches
            ],
        }

    def fetch(self, request: dict) -> dict:
        repo, limit = check_repo(str(request.get("repo", "")).strip()), request.get("limit")
        if type(limit) is not int or not 1 <= limit <= MAX_LIMIT:
            raise BugTwinError(f"Choose between 1 and {MAX_LIMIT} reports.")
        if not self._fetching.acquire(blocking=False):
            raise BugTwinError("Another download is still running. Wait for it to finish.")
        try:
            count = library.fetch(self.home, repo, self.embedder, limit, say=self._say)
            return {"repo": repo, "count": count}
        finally:
            self.progress = ""
            self._fetching.release()

    def _say(self, message: str) -> None:
        self.progress = message

    def _collection(self, repo) -> Collection:
        if not repo:
            return self._sample
        repo = check_repo(str(repo))
        try:  # reload if `bugtwin fetch` has replaced the saved reports
            changed = library.folder_for(self.home, repo).joinpath("index.bin").stat().st_mtime_ns
        except OSError:
            changed = 0
        if repo not in self._loaded or self._loaded[repo][0] != changed:
            self._loaded[repo] = (changed, Collection.load(self.home, repo))
        return self._loaded[repo][1]


def make_server(app: App, port: int) -> ThreadingHTTPServer:
    page = resources.files("bugtwin").joinpath("web.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not self._from_this_page():
                return
            if self.path == "/":
                self._send(200, "text/html; charset=utf-8", page)
            elif self.path == "/api/status":
                self._json(200, app.status())
            else:
                self._json(404, {"error": "Not found."})

        def do_POST(self):
            if not self._from_this_page():
                return
            action = {"/api/search": app.search, "/api/fetch": app.fetch}.get(self.path)
            if action is None:
                return self._json(404, {"error": "Not found."})
            try:
                length = int(self.headers.get("Content-Length", ""))
                if not 0 <= length <= MAX_BODY:
                    raise ValueError
                request = json.loads(self.rfile.read(length))
                if not isinstance(request, dict):
                    raise ValueError
            except ValueError:
                self.close_connection = True
                return self._json(400, {"error": "That request could not be read. Is the text very long?"})
            try:
                self._json(200, action(request))
            except BugTwinError as error:
                self._json(400, {"error": str(error)})

        def _from_this_page(self) -> bool:
            """Stop other websites, open in the same browser, from using this server."""
            port = self.server.server_port
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts):
                return True
            self.close_connection = True
            self._json(403, {"error": "Open BugTwin from its own address."})
            return False

        def _json(self, status: int, data: dict) -> None:
            self._send(status, "application/json", json.dumps(data).encode())

        def _send(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                "connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(home: Path, embedder, port: int, open_browser: bool = True) -> None:
    try:
        server = make_server(App(home, embedder), port)
    except (OSError, OverflowError) as error:
        raise BugTwinError(
            f"Could not use port {port} ({error}). BugTwin may already be running at "
            f"http://127.0.0.1:{port}. Otherwise try: bugtwin web --port 8700"
        ) from error
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"BugTwin is running at {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
    if open_browser and not webbrowser.open(url):
        print("Open that address in your browser.", file=sys.stderr)
    with server:
        server.serve_forever()
