import json
from pathlib import Path

from conftest import GitMinirepo
from typer.testing import CliRunner

from reposcout.cli import app

runner = CliRunner()


def test_index_and_localize_pin_the_requested_commit(
    minirepo_git: GitMinirepo, tmp_path: Path
) -> None:
    root, first, second = minirepo_git
    cache = tmp_path / "index"
    args = ["--commit", first, "--cache-dir", str(cache)]
    index = runner.invoke(app, ["index", str(root), *args])
    assert index.exit_code == 0, index.output
    assert first in index.output and second not in index.output

    result = runner.invoke(
        app,
        [
            "localize",
            "--repo",
            str(root),
            "--issue-text",
            "rate_band charges the wrong rate at the local 500 gram threshold",
            "--localizer",
            "bm25",
            "--json",
            *args,
        ],
    )
    assert result.exit_code == 0, result.output
    prediction = json.loads(result.stdout)
    assert prediction["stats"]["status"] == "complete"
    assert "postbag/rates.py::RateCard.rate_band" in prediction["functions"][:3]


def test_localize_requires_exactly_one_issue_input(minirepo_git: GitMinirepo) -> None:
    result = runner.invoke(app, ["localize", "--repo", str(minirepo_git.root)])
    assert result.exit_code == 2
    assert "Provide exactly one" in result.output


def test_eval_forwards_help() -> None:
    result = runner.invoke(app, ["eval", "run", "--help"])
    assert result.exit_code == 0, result.output
    assert "--max-total-tokens" in result.output


def test_report_accepts_alternate_directory(tmp_path: Path) -> None:
    result = runner.invoke(app, ["report", "--results-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "| Run | Split" in (tmp_path / "LEADERBOARD.md").read_text()
