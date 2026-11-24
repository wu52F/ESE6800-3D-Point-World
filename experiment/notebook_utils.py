"""Shared standard-library utilities for project overview and stage notebooks."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import unicodedata
from zoneinfo import ZoneInfo


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing ``configs/upstream.lock.json``."""
    base = (start or Path.cwd()).resolve()
    candidates = [base, *base.parents, base / "ese6800-3DPointWorld"]
    root = next((p for p in candidates if (p / "configs/upstream.lock.json").is_file()), None)
    if root is None:
        raise FileNotFoundError("Could not locate repository root containing configs/upstream.lock.json.")
    return root


ROOT: Path = find_project_root(Path(__file__).resolve().parents[1])
VENV_PY: str = str(ROOT / ".venv/bin/python")


def read_record(relative_path: str) -> dict:
    """Load a required JSON record relative to ``ROOT``."""
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def read_optional(relative_path: str) -> dict | None:
    """Load a JSON record relative to ``ROOT`` if present, else ``None``."""
    path = ROOT / relative_path
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _display_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad_cell(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def show_table(headers: list[str], rows: list[list]) -> None:
    """Print an ASCII/Unicode aligned table supporting wide characters."""
    str_rows = [[str(val) for val in row] for row in rows]
    widths = [
        max([_display_width(str(header)), *(_display_width(r[i]) for r in str_rows)])
        for i, header in enumerate(headers)
    ]
    print(" | ".join(_pad_cell(str(header), w) for header, w in zip(headers, widths)))
    print("-+-".join("-" * w for w in widths))
    for row in str_rows:
        print(" | ".join(_pad_cell(val, w) for val, w in zip(row, widths)))


def eastern(timestamp: str) -> str:
    """Format an ISO-8601 timestamp string in ``America/New_York`` time."""
    return (
        datetime.fromisoformat(timestamp)
        .astimezone(ZoneInfo("America/New_York"))
        .strftime("%Y-%m-%d %H:%M %Z")
    )


def run_venv_cmd(args: list[str]) -> None:
    """Run a repository CLI script inside ``.venv`` with ``MPLCONFIGDIR=/tmp/mpl``."""
    env = dict(os.environ)
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl")
    print("Running:", " ".join([VENV_PY, *args]))
    proc = subprocess.run([VENV_PY, *args], cwd=str(ROOT), env=env, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}")


def summarize_config_sync(
    config_path: Path,
    in_cell_cfg: dict,
    save_config: bool,
    summary_items: list[tuple[str, object]] | None = None,
) -> None:
    """Persist ``in_cell_cfg`` when requested, or report sync status and key settings."""
    rel = config_path.relative_to(ROOT) if config_path.is_relative_to(ROOT) else config_path
    if save_config:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(in_cell_cfg, indent=2) + "\n", encoding="utf-8")
        print(f"Saved updated configuration -> {rel}")
    elif config_path.is_file():
        disk_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        status = (
            "IN SYNC with disk"
            if disk_cfg == in_cell_cfg
            else "DIFFERS from disk (set SAVE_CONFIG = True to overwrite)"
        )
        print(f"Config target: {rel} | Status: {status} (SAVE_CONFIG = False)")
    else:
        print(f"Config target: {rel} | Status: DRAFT (not yet written to disk; SAVE_CONFIG = False)")

    if summary_items:
        print()
        show_table(["Setting Group", "Active Value"], [[k, v] for k, v in summary_items])
