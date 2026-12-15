"""Path containment: resolve a user- or repository-supplied relative path under a root, or refuse it.

This module imports nothing from the application, so controllers and services can both use it
without an import cycle.
"""

from pathlib import Path


def _safe_join(root: Path, relative: str) -> Path | None:
    """Resolve `relative` under `root`, or None if it escapes `root`.

    Rejects absolute paths (which would otherwise replace `root` entirely
    when joined via `/`), `..` traversal, and symlinks that resolve outside
    `root` — `.resolve()` follows symlinks, so the containment check below
    catches those too.
    """
    if not relative or Path(relative).is_absolute():
        return None
    try:
        root_resolved = root.resolve()
        candidate = (root / relative).resolve()
    except (OSError, ValueError):
        return None
    if not candidate.is_relative_to(root_resolved):
        return None
    return candidate
