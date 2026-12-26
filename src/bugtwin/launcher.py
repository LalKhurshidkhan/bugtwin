"""Adds BugTwin to the app menu on Linux."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from bugtwin.errors import BugTwinError


def add_to_menu() -> Path:
    if not sys.platform.startswith("linux"):
        raise BugTwinError("--add-to-menu only works on Linux. Run: bugtwin web")
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share")
    path = data / "applications" / "bugtwin.desktop"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Terminal=true gives the app a window: closing it stops BugTwin.
    path.write_text(
        "[Desktop Entry]\nType=Application\nName=BugTwin\nComment=Find similar bug reports\n"
        f"Exec={_quote(sys.executable)} -m bugtwin web\n"
        "Icon=system-search\nTerminal=true\nCategories=Development;\n",
        encoding="utf-8",
    )
    return path


def _quote(argument: str) -> str:
    """Quote for an Exec line: once for the argument, once for the desktop file itself."""
    for char in '\\"`$':
        argument = argument.replace(char, "\\" + char)
    return '"' + argument.replace("\\", "\\\\").replace("%", "%%") + '"'
