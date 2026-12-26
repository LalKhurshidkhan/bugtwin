# bugtwin

Type a bug in your own words and see the reports most like it, even when they use different words.

```
$ bugtwin search "phone crashes when I open a huge picture"
Most similar of 30 reports in the sample data:

  0.62  #1  App closes when uploading a 20 MB photo (open)
  0.32  #3  Photo thumbnails are rotated sideways (closed)
  ...
```

The number is a similarity score. Closer to 1 means more similar.

## What it does

Big projects get the same bug reported many times, often in different words. One person writes "phone
crashes when I open a huge picture" and another writes "app closes when uploading a 20 MB photo". A
normal keyword search misses that these are the same problem.

BugTwin compares what reports mean, not only the words they use. With it you can:

- **Check before you report:** see whether someone has already reported your bug.
- **Spot duplicates:** find likely copies when you look after a project's reports.
- **Search any public GitHub project:** download its reports once, then search them on your computer.
- **Use it your way:** on a web page in your browser, or in the terminal.

Each match comes with a similarity score, and BugTwin tells you when nothing looks like a duplicate.
The scores are a guide, so read the top few matches before deciding.

## Install

You need Python 3.10 or newer and a C++17 compiler.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install ".[dev]"
```

## Use the web page

```bash
.venv/bin/bugtwin web
```

This opens BugTwin in your browser. Search from there, and download GitHub projects under "Add or
refresh a GitHub project". Only your own computer can reach the page. Press Ctrl+C to stop it.

On Linux, you can add BugTwin to your app menu:

```bash
.venv/bin/bugtwin web --add-to-menu
```

## Use the terminal

Search the built-in sample data (30 made-up reports):

```bash
.venv/bin/bugtwin search "I got billed two times"
```

Download a GitHub repository's reports, then search them:

```bash
.venv/bin/bugtwin fetch pallets/flask --limit 500
```

```bash
.venv/bin/bugtwin search --repo pallets/flask "your bug here"
```

`fetch` takes the newest issues, open and closed. Add `--label bug` to keep only issues with that
label. Run it again to refresh. Set `GITHUB_TOKEN` for private repositories or a higher rate limit.

The first run downloads the language model (about 80 MB). After that, searches run entirely on your
computer. The model and reports are kept in `~/.bugtwin`; set `BUGTWIN_HOME` to move them.

## How it works

1. **Download** (`src/bugtwin/github.py`): gets issues from GitHub, leaving out pull requests.
2. **Convert** (`src/bugtwin/embed.py`): the all-MiniLM-L6-v2 model turns each report into 384
   numbers, a vector. Reports about similar things get similar vectors. Only about the first 200
   words of a report are read, and the model works best in English.
3. **Search** (`cpp/hnsw.hpp`): a C++ engine links each vector to similar ones (an HNSW graph) and
   follows the links towards your query, so it does not check every report. It is approximate: on
   rare occasions it can miss a close match.
4. **Show** (`src/bugtwin/cli.py`, `src/bugtwin/server.py`): lists the matches with their scores, in
   the terminal or on the web page.

## Test

```bash
.venv/bin/pytest
```

## Licence

[MIT](LICENSE)
