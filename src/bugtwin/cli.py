"""Step 4: the command line."""
from __future__ import annotations

import argparse
import sys

from bugtwin.embed import Embedder
from bugtwin.errors import BugTwinError
from bugtwin.github import check_repo, download_reports
from bugtwin.library import SAMPLE, Collection, Match, default_home, sample_reports

CLOSE = 0.35  # a rough guide: below this, matches in the sample data are unrelated


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.run(args)
    except BugTwinError as error:
        print(f"bugtwin: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def fetch(args: argparse.Namespace) -> int:
    repo = check_repo(args.repo)
    print(f"Downloading reports from {repo}...", file=sys.stderr)
    reports = download_reports(
        repo, args.limit, args.label, progress=lambda n: print(f"  {n} so far", file=sys.stderr)
    )
    if not reports:
        raise BugTwinError(f"No matching reports found in {repo}.")
    embedder = Embedder(default_home())
    print(f"Converting {len(reports)} reports to vectors...", file=sys.stderr)
    Collection.build(reports, embedder).save(default_home(), repo)
    print(f'Saved {len(reports)} reports. Try: bugtwin search --repo {repo} "your bug"')
    return 0


def search(args: argparse.Namespace) -> int:
    text = " ".join(args.text).strip()
    if not text:
        raise BugTwinError("Describe the bug you are looking for.")
    if args.repo:
        source = check_repo(args.repo)
        collection = Collection.load(default_home(), source)
        embedder = Embedder(default_home())
    else:
        source = f"the {SAMPLE} data"
        embedder = Embedder(default_home())
        collection = Collection.build(sample_reports(), embedder)
    matches = collection.search(text, embedder, args.count)
    if matches[0].score < CLOSE:
        print("Nothing looks like a duplicate. The nearest reports are only loosely related.\n")
    print(f"Most similar of {len(collection.reports)} reports in {source}:\n")
    print("\n".join(_format(match) for match in matches))
    return 0


def _format(match: Match) -> str:
    report = match.report
    # Titles come from strangers: drop control characters, which could drive the terminal.
    title = "".join(c for c in report["title"] if c.isprintable())
    line = f"  {match.score:.2f}  #{report['number']}  {title} ({report['state']})"
    return f"{line}\n        {report['url']}" if report["url"] else line


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bugtwin", description="Describe a bug in your own words and find the reports most like it."
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    p = commands.add_parser("fetch", help="download a GitHub repository's reports and index them")
    p.add_argument("repo", help="owner/name, such as pallets/flask")
    p.add_argument("--limit", type=_positive, default=1000, help="most reports to download (default 1000)")
    p.add_argument("--label", help="only reports with this label, such as bug")
    p.set_defaults(run=fetch)

    p = commands.add_parser("search", help="find reports similar to your description")
    p.add_argument("text", nargs="+", help="the bug, in your own words")
    p.add_argument("--repo", help="a repository you have fetched (default: the sample data)")
    p.add_argument("-n", "--count", type=_positive, default=5, help="how many to show (default 5)")
    p.set_defaults(run=search)
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
