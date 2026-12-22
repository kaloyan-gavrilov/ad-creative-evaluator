"""Experiment log: one JSON line per run, committed to git so thesis numbers can be traced."""

import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RUNS_FILE = ROOT / "experiments" / "runs.jsonl"


def git_state(repo: Path = ROOT) -> dict[str, Any]:
    """Commit of the code that ran. `dirty` means it had uncommitted changes."""

    def git(*args: str) -> str:
        command = ["git", "-C", str(repo), *args]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def log_run(
    name: str,
    config: dict[str, Any],
    metrics: dict[str, float],
    split: str,
    path: Path = RUNS_FILE,
) -> None:
    """Append one run. `split` is the fingerprint printed by "adeval split"."""
    row = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "name": name,
        "split": split,
        "config": config,
        "metrics": metrics,
        **git_state(),
    }
    # allow_nan=False: a NaN metric means a broken run and must not enter the log silently.
    line = json.dumps(row, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(line + "\n")
