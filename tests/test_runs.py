import json
import subprocess
from pathlib import Path

import pytest

from adeval.runs import git_state, log_run


def test_runs_are_appended(tmp_path: Path) -> None:
    path = tmp_path / "new" / "runs.jsonl"
    for accuracy in (0.5, 0.75):
        log_run("scorer", {"lr": 0.1}, {"accuracy": accuracy}, "abc", path)
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()]
    assert [row["metrics"]["accuracy"] for row in rows] == [0.5, 0.75]
    assert rows[0]["split"] == "abc" and len(rows[0]["commit"]) == 40


def test_nan_metric_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        log_run("scorer", {}, {"accuracy": float("nan")}, "abc", tmp_path / "runs.jsonl")
    assert not (tmp_path / "runs.jsonl").exists()


def test_dirty_code_is_marked(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        subprocess.run(["git", "-C", str(tmp_path), *identity, *args], check=True)

    git("init", "-q")
    git("commit", "-q", "--allow-empty", "-m", "first")
    assert git_state(tmp_path)["dirty"] is False
    (tmp_path / "file.py").write_text("x = 1")
    assert git_state(tmp_path)["dirty"] is True
