"""The whole path with the real language model (downloaded on the first run)."""
import pytest

from bugtwin import cli, library
from bugtwin.embed import Embedder, report_text
from bugtwin.library import Collection, default_home, sample_reports


@pytest.fixture(scope="module")
def embedder():
    return Embedder(default_home())


@pytest.fixture(scope="module")
def sample(embedder):
    return Collection.build(sample_reports(), embedder)


@pytest.mark.parametrize(
    "text, title",
    [
        ("phone crashes when I open a huge picture", "App closes when uploading a 20 MB photo"),
        ("I got billed two times", "Payment charged twice"),
        ("things I erased keep reappearing", "Deleted notes come back after sync"),
        ("can't sign in with my new credentials", "Cannot log in after changing password"),
    ],
)
def test_finds_the_twin_in_different_words(sample, embedder, text, title):
    assert sample.search(text, embedder)[0].report["title"] == title


def test_save_and_load(sample, embedder, tmp_path):
    for _ in range(2):  # the second save replaces the first
        sample.save(tmp_path, "a/b")
    loaded = Collection.load(tmp_path, "a/b")
    assert loaded.search("no sound", embedder) == sample.search("no sound", embedder)
    assert [p.name for p in (tmp_path / "reports").iterdir()] == ["a__b"]


def test_template_comments_are_ignored():
    assert report_text({"title": "T", "body": "<!-- fill\nthis in -->real"}) == "T\n real"


def test_fetch_then_search(monkeypatch, tmp_path, capsys, embedder):
    report = {"number": 7, "title": "Bad\x1b[2J title", "body": "", "state": "open", "url": "https://x/7"}
    monkeypatch.setenv("BUGTWIN_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "Embedder", lambda home: embedder)
    monkeypatch.setattr(library, "download_reports", lambda *a, **k: [report])
    assert cli.main(["search", "--repo", "a/b", "x"]) == 1
    assert "bugtwin fetch a/b" in capsys.readouterr().err
    assert cli.main(["fetch", "A/b"]) == 0
    capsys.readouterr()
    assert cli.main(["search", "--repo", "a/B", "bad", "title"]) == 0
    out = capsys.readouterr().out
    assert "#7" in out and "https://x/7" in out and "\x1b" not in out


@pytest.mark.parametrize("text, unrelated", [("how do I bake bread", True), ("charged twice", False)])
def test_says_when_nothing_is_close(monkeypatch, capsys, embedder, text, unrelated):
    monkeypatch.setattr(cli, "Embedder", lambda home: embedder)
    assert cli.main(["search", text]) == 0
    assert ("Nothing looks like a duplicate" in capsys.readouterr().out) == unrelated
