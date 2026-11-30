"""Run the RepoScout demo on the local machine."""

import json
import os
import re
import subprocess
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import gradio as gr

from reposcout.cli import DEFAULT_CACHE, candidate_for, localize_issue, open_index, trace_path
from reposcout.contracts.models import Localization
from reposcout.index.repository import RepositoryIndex

PROJECT = Path(__file__).resolve().parent.parent
EXAMPLE = (
    "rate_band charges the wrong rate for a local 500 gram letter. "
    "Check the boundary comparison in RateCard."
)
METHODS = ["bm25", "dense", "hybrid_rrf", "hybrid_stacktrace", "agent", "agent_student"]
DISPLAY_LINES = 20


def _render(prediction: Localization, index: RepositoryIndex) -> str:
    summary = (
        f"<p><b>{escape(prediction.stats.status)}</b> · "
        f"{prediction.stats.latency_s:.2f} s · "
        f"{prediction.stats.prompt_tokens + prediction.stats.completion_tokens} tokens</p>"
    )
    if prediction.stats.error:
        summary += f"<p>{escape(prediction.stats.error)}</p>"
    chunks = [summary]
    for heading, ranking, function in (
        ("Ranked files", prediction.files, False),
        ("Ranked functions", prediction.functions, True),
    ):
        chunks.append(f"<h3>{heading}</h3><ol>")
        for row in ranking:
            chunks.append(f"<li><code>{escape(row)}</code>")
            candidate = candidate_for(prediction, row, function=function)
            if candidate:
                chunks.append(f"<p>{escape(candidate.rationale)}</p>")
                for span in candidate.citations:
                    citation = index.read(span, max_lines=DISPLAY_LINES)
                    label = (
                        f"{citation.span.path}:{citation.span.start_line}-{citation.span.end_line}"
                    )
                    snippet = escape(citation.text)
                    if citation.truncated:
                        snippet += "\n[Truncated: open the full cited range in your checkout.]"
                    chunks.append(f"<p><code>{escape(label)}</code></p><pre>{snippet}</pre>")
            chunks.append("</li>")
        chunks.append("</ol>")
    return "\n".join(chunks)


def _tool_steps(trace: Path) -> str:
    if not trace.exists():
        return "No model tool calls were recorded."
    steps = []
    for line in trace.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        if event["event"] not in {"tool_result", "tool_denied"}:
            continue
        name = re.sub(r"[^a-zA-Z0-9_-]", "", event["name"])
        outcome = event.get("error") or "Completed"
        if event.get("truncated"):
            outcome += " · result truncated"
        steps.append(f"{len(steps) + 1}. {name} ({event['node']})\n   {outcome}")
    return "\n".join(steps) or "No model tool calls were recorded."


def replay(repo_path: str, commit: str, issue: str, method: str) -> tuple[str, str]:
    if method not in METHODS:
        raise gr.Error("Unknown localizer.")
    if not repo_path.strip() or not commit.strip():
        raise gr.Error("Provide a repository path and Git revision.")
    repo = Path(repo_path).expanduser()
    try:
        with (
            TemporaryDirectory(prefix="reposcout-demo-") as trace_root,
            open_index(repo, commit, DEFAULT_CACHE, dense=method != "bm25") as index,
        ):
            trace_dir = Path(trace_root)
            result = localize_issue(index, repo, issue, method, trace_root=trace_dir)
            return _render(result, index), _tool_steps(trace_path(result, trace_dir))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        raise gr.Error(str(exc)) from exc


def create_app() -> gr.Blocks:
    with gr.Blocks(title="RepoScout") as demo:
        gr.Markdown("# RepoScout\nFind the Python files and functions behind an issue.")
        with gr.Row():
            repo = gr.Textbox(label="Local Git repository", value=str(PROJECT))
            commit = gr.Textbox(label="Git revision", value="HEAD", scale=1)
        issue = gr.Textbox(label="Issue", value=EXAMPLE, lines=4)
        method = gr.Dropdown(choices=METHODS, label="Localizer", value="bm25")
        submit = gr.Button("Locate code", variant="primary")
        result = gr.HTML()
        with gr.Accordion("Tool calls", open=False):
            trace = gr.Textbox(label="Execution order", interactive=False, lines=5)
        submit.click(replay, inputs=[repo, commit, issue, method], outputs=[result, trace])
    return demo


if __name__ == "__main__":
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    create_app().launch(
        server_name="127.0.0.1",
        share=False,
        blocked_paths=[str(PROJECT / ".env"), str(PROJECT / ".git")],
    )
