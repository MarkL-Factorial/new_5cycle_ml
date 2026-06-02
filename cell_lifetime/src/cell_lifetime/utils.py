"""Small project-wide helpers.

Right now this module hosts only ``swap_symlink`` — the atomic
"point this symlink at a new target" primitive used by both the
``production`` and ``refresh-inference`` subcommands.

Kept in a tiny standalone module so it can be imported from
``cli.py`` and the various ``pipelines/*.py`` without pulling in a
heavy dependency graph.
"""

from __future__ import annotations

import os
from pathlib import Path


def swap_symlink(link: Path, target: str | Path) -> None:
    """Atomically point ``link`` at ``target``.

    Uses the POSIX symlink-then-rename trick so the link is never
    transiently absent — important when concurrent readers (e.g. the
    workbench-app's predictions loader) may follow ``link`` at any
    moment.

    ``target`` is stored as-given (typically a basename or relative
    path so the link stays valid if the parent dir is moved).
    """
    link = Path(link)
    target_str = str(target)
    tmp = link.with_name(link.name + ".tmp")
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    os.symlink(target_str, tmp)
    os.replace(tmp, link)
