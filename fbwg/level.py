"""Level loading, ported from managers/LevelManager.java."""

from __future__ import annotations

from pathlib import Path

from .config import LEVELS_DIR


def load_level(path: str | Path) -> list[list[int]]:
    """Read a level file.

    Format: first line is "<rows> <cols>", then one line per row. Like the Java
    Scanner code, only the first <cols> numbers of each line are used.
    """
    lines = [ln for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows, cols = (int(v) for v in lines[0].split()[:2])
    grid = []
    for i in range(rows):
        values = [int(v) for v in lines[1 + i].split()[:cols]]
        if len(values) < cols:
            raise ValueError(f"{path}: row {i} has {len(values)} values, expected {cols}")
        grid.append(values)
    return grid


def level_files() -> list[str]:
    """All level files in levels/, in name order (01.txt, 02.txt, ...)."""
    return sorted(p.name for p in LEVELS_DIR.glob("*.txt"))


def level_path(index: int) -> Path:
    return LEVELS_DIR / level_files()[index]


def level_count() -> int:
    return len(level_files())


def save_level(path: str | Path, grid: list[list[int]]) -> None:
    """Write a level in the same format load_level reads, with aligned columns."""
    rows, cols = len(grid), len(grid[0])
    widths = [max(len(str(grid[r][c])) for r in range(rows)) for c in range(cols)]
    lines = [f"{rows} {cols}"]
    for row in grid:
        lines.append(" ".join(str(v).ljust(widths[c]) for c, v in enumerate(row)).rstrip())
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
