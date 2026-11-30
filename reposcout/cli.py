"""Command-line interface for commit-pinned localization and evaluation."""

import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated
from urllib.parse import quote
from uuid import uuid4

import typer
from rich.console import Console
from rich.text import Text

from reposcout.contracts.localizer import LocalizerConfig
from reposcout.contracts.models import Candidate, Instance, Localization, Span
from reposcout.eval.__main__ import main as evaluation_main
from reposcout.eval.report import report as build_report
from reposcout.eval.worker import resolve_localizer
from reposcout.index import build_index
from reposcout.index.repository import RepositoryIndex

app = typer.Typer(help=__doc__, no_args_is_help=True)
console = Console()
errors = Console(stderr=True)
DEFAULT_CACHE = Path("cache/index")
RepoArgument = Annotated[Path, typer.Argument(exists=True, file_okay=False, resolve_path=True)]
RefOption = Annotated[str, typer.Option("--commit", help="Git revision to index.")]
CacheOption = Annotated[Path, typer.Option("--cache-dir", file_okay=False)]


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True, stderr=subprocess.DEVNULL
    ).strip()


@contextmanager
def open_index(
    repo: Path, commit: str, cache_dir: Path, *, dense: bool
) -> Iterator[RepositoryIndex]:
    if git(repo, "rev-parse", "--is-bare-repository") == "true":
        root = Path(git(repo, "rev-parse", "--absolute-git-dir"))
    else:
        root = Path(git(repo, "rev-parse", "--show-toplevel"))
    index = build_index(root, commit, cache_dir.resolve(), dense=dense)
    try:
        yield index
    finally:
        index.close()


def localize_issue(
    index: RepositoryIndex,
    repo: Path,
    issue: str,
    localizer_name: str,
    *,
    trace_root: Path | None = None,
) -> Localization:
    if not issue.strip():
        raise ValueError("Issue text must be nonempty.")
    localizer = resolve_localizer(localizer_name)()
    if trace_root is not None:
        from reposcout.agent.localizer import AgentLocalizer

        if isinstance(localizer, AgentLocalizer):
            localizer.trace_root = trace_root
    instance = Instance(
        instance_id=uuid4().hex,
        repo=repo.resolve().name,
        base_commit=index.manifest["commit"],
        problem_statement=issue,
    )
    config = LocalizerConfig(use_dense=index.manifest["dense"])
    return localizer.localize(instance, index, config)


def _citation_link(span: Span, repo: Path, commit: str) -> str | None:
    try:
        remote = git(repo, "config", "--get", "remote.origin.url")
    except subprocess.CalledProcessError:
        remote = ""
    github = re.fullmatch(
        r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
        r"([\w.-]+)/([\w.-]+?)(?:\.git)?/?",
        remote,
    )
    if github:
        path = quote(span.path, safe="/")
        return f"https://github.com/{github[1]}/{github[2]}/blob/{commit}/{path}#L{span.start_line}"
    if git(repo, "rev-parse", "--is-bare-repository") == "false":
        root = Path(git(repo, "rev-parse", "--show-toplevel"))
        path = root / span.path
        if git(repo, "rev-parse", "HEAD") == commit and path.is_file():
            if not git(repo, "status", "--porcelain", "--", span.path):
                return f"{path.as_uri()}#L{span.start_line}"
    return None


def candidate_for(prediction: Localization, value: str, *, function: bool) -> Candidate | None:
    return next(
        (
            candidate
            for candidate in prediction.candidates
            if (candidate.symbol_id if function else candidate.path) == value
        ),
        None,
    )


def _print_prediction(prediction: Localization, repo: Path, commit: str) -> None:
    for heading, values, function in (
        ("Ranked files", prediction.files, False),
        ("Ranked functions", prediction.functions, True),
    ):
        console.print(heading, style="bold")
        for rank, value in enumerate(values, 1):
            console.print(f"{rank}. {value}", markup=False)
            candidate = candidate_for(prediction, value, function=function)
            if candidate is None:
                continue
            console.print(f"   {candidate.rationale}", markup=False)
            for span in candidate.citations:
                citation = Text(f"   {span.path}:{span.start_line}-{span.end_line}")
                link = _citation_link(span, repo, commit)
                if link:
                    citation.stylize(f"link {link}")
                console.print(citation)
    console.print(
        f"{prediction.stats.model or 'Retrieval'} · {prediction.stats.status} · "
        f"{prediction.stats.latency_s:.2f} s",
        markup=False,
    )


@app.command("index")
def index_command(
    repo_path: RepoArgument,
    commit: RefOption = "HEAD",
    cache_dir: CacheOption = DEFAULT_CACHE,
    dense: Annotated[bool, typer.Option("--dense/--no-dense")] = False,
) -> None:
    """Build or reopen a repository index."""
    try:
        with open_index(repo_path, commit, cache_dir, dense=dense) as index:
            typer.echo(f"Indexed {index.manifest['commit']} at {index.directory}")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        errors.print(str(exc), markup=False)
        raise typer.Exit(1) from exc


@app.command()
def localize(
    repo: Annotated[Path, typer.Option("--repo", exists=True, file_okay=False, resolve_path=True)],
    issue_file: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
    issue_text: Annotated[str | None, typer.Option()] = None,
    localizer: Annotated[str, typer.Option("--localizer")] = "agent",
    output_json: Annotated[bool, typer.Option("--json")] = False,
    commit: RefOption = "HEAD",
    cache_dir: CacheOption = DEFAULT_CACHE,
    dense: Annotated[bool | None, typer.Option("--dense/--no-dense")] = None,
) -> None:
    """Rank likely locations for an issue."""
    if (issue_file is None) == (issue_text is None):
        raise typer.BadParameter("Provide exactly one of --issue-file and --issue-text.")
    try:
        issue = issue_file.read_text(encoding="utf-8") if issue_file is not None else issue_text
        assert issue is not None
        resolve_localizer(localizer)
        use_dense = localizer != "bm25" if dense is None else dense
        with open_index(repo, commit, cache_dir, dense=use_dense) as index:
            prediction = localize_issue(index, repo, issue, localizer)
            if output_json:
                typer.echo(prediction.model_dump_json(indent=2))
            else:
                _print_prediction(prediction, repo, index.manifest["commit"])
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        errors.print(str(exc), markup=False)
        raise typer.Exit(1) from exc
    if prediction.stats.status == "error":
        errors.print(prediction.stats.error or "Localization failed.", markup=False)
        raise typer.Exit(1)


@app.command(
    "eval",
    add_help_option=False,
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def eval_command(ctx: typer.Context) -> None:
    """Run the SWE-bench Lite evaluation harness."""
    evaluation_main(ctx.args)


@app.command()
def report(
    results_dir: Annotated[Path, typer.Option("--results-dir", file_okay=False)] = Path("results"),
) -> None:
    """Generate the benchmark leaderboard."""
    typer.echo(build_report(results_dir), nl=False)


def trace_path(prediction: Localization, trace_root: Path) -> Path:
    return (
        trace_root
        / os.getenv("REPOSCOUT_RUN_NAME", "interactive")
        / f"{prediction.instance_id}.jsonl"
    )


if __name__ == "__main__":
    app()
