"""Saved collections of bug reports, each with its search index."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from bugtwin._engine import HnswIndex
from bugtwin.embed import report_text
from bugtwin.errors import BugTwinError

SAMPLE = "sample"


@dataclass
class Match:
    score: float  # closer to 1 means more similar
    report: dict


def default_home() -> Path:
    return Path(os.environ.get("BUGTWIN_HOME") or Path.home() / ".bugtwin")


def sample_reports() -> list[dict]:
    text = resources.files("bugtwin").joinpath("sample_reports.json").read_text(encoding="utf-8")
    return json.loads(text)


class Collection:
    def __init__(self, reports: list[dict], index: HnswIndex):
        self.reports = reports
        self.index = index

    @classmethod
    def build(cls, reports: list[dict], embedder) -> Collection:
        vectors = embedder.embed([report_text(r) for r in reports])
        index = HnswIndex(vectors.shape[1])
        index.add(vectors)
        return cls(reports, index)

    def search(self, text: str, embedder, count: int = 5) -> list[Match]:
        hits, _ = self.index.search(embedder.embed([text])[0], k=count)
        return [Match(score, self.reports[i]) for i, score in hits]

    def save(self, home: Path, name: str) -> None:
        folder = _folder(home, name)
        folder.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(dir=folder.parent, prefix=".new-"))
        try:
            (temp / "reports.json").write_text(json.dumps(self.reports), encoding="utf-8")
            self.index.save(str(temp / "index.bin"))
            if folder.exists():
                shutil.rmtree(folder)
            temp.rename(folder)
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    @classmethod
    def load(cls, home: Path, name: str) -> Collection:
        folder = _folder(home, name)
        if not folder.is_dir():
            raise BugTwinError(f"No reports saved for {name} yet. Run: bugtwin fetch {name}")
        try:
            reports = json.loads((folder / "reports.json").read_text(encoding="utf-8"))
            index = HnswIndex.load(str(folder / "index.bin"))
            if len(reports) != len(index):
                raise ValueError("the reports and the index do not match")
        except (OSError, ValueError, RuntimeError) as error:
            raise BugTwinError(f"Saved data for {name} is damaged ({error}). Run: bugtwin fetch {name}") from error
        return cls(reports, index)


def _folder(home: Path, name: str) -> Path:
    return home / "reports" / name.replace("/", "__")
