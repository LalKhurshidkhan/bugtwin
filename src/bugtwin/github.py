"""Step 1: download bug reports (issues) from a GitHub repository."""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

from bugtwin.errors import BugTwinError

API = "https://api.github.com"
REPO = re.compile(r"[A-Za-z0-9-]+/(?!\.\.?$)[A-Za-z0-9._-]+")


def check_repo(repo: str) -> str:
    if not REPO.fullmatch(repo):
        raise BugTwinError(f"'{repo}' is not a repository name. Use owner/name, such as pallets/flask.")
    return repo.lower()  # GitHub ignores case


def download_reports(
    repo: str,
    limit: int = 1000,
    label: str | None = None,
    api: str = API,
    progress: Callable[[int], None] = lambda count: None,
) -> list[dict]:
    """Return up to `limit` issues, open and closed, newest first."""
    query = {"state": "all", "per_page": "100"}
    if label:
        query["labels"] = label
    url: str | None = f"{api}/repos/{check_repo(repo)}/issues?{urllib.parse.urlencode(query)}"
    reports: list[dict] = []
    while url and len(reports) < limit:
        issues, url = _get_page(url, repo, api)
        for issue in issues:
            if "pull_request" in issue:  # GitHub lists pull requests as issues too
                continue
            reports.append(
                {
                    "number": issue["number"],
                    "title": issue["title"],
                    "body": issue["body"] or "",
                    "state": issue["state"],
                    "url": issue["html_url"],
                }
            )
        progress(min(len(reports), limit))
    return reports[:limit]


def _get_page(url: str, repo: str, api: str) -> tuple[list[dict], str | None]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "bugtwin"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as response:
            next_url = _next_link(response.headers.get("Link", ""))
            issues = json.load(response)
    except urllib.error.HTTPError as error:
        raise BugTwinError(_explain(error, repo)) from error
    except (OSError, ValueError) as error:
        raise BugTwinError(f"Could not download from GitHub: {error}") from error
    if next_url and not next_url.startswith(api + "/"):
        raise BugTwinError("GitHub sent a next-page link to another site, so the download stopped.")
    return issues, next_url


def _next_link(header: str) -> str | None:
    match = re.search(r'<([^>]+)>;\s*rel="next"', header)
    return match.group(1) if match else None


def _explain(error: urllib.error.HTTPError, repo: str) -> str:
    if error.code == 429 or error.headers.get("X-RateLimit-Remaining") == "0":
        return "GitHub's rate limit is used up. Wait an hour, or set GITHUB_TOKEN for a higher limit."
    if error.code == 401:
        return "GitHub rejected your GITHUB_TOKEN."
    if error.code == 404:
        return f"GitHub has no repository '{repo}', or it is private and needs a GITHUB_TOKEN."
    if error.code == 410:
        return f"Issues are turned off for '{repo}'."
    return f"GitHub answered with an error: {error.code} {error.reason}"
