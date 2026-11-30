# Localization agent

The graph rewrites the issue, retrieves seed hits, explores through read-only tools, verifies citations, and ranks the available evidence within the configured budgets. The full teacher is `agent`, and the student is `agent_student`.

Run `agent_no_verifier` to skip verification and its loop-back. Run `agent_no_stacktrace` to skip deterministic traceback parsing. The latter still provides the original issue to the model and extracts generic paths and identifiers. `agent_no_graph` disables caller and callee tools. Use the same split, model, embedding model and budgets for comparisons.

```sh
uv sync --extra dense
uv run --extra dense python -m reposcout.eval run --localizer agent --split dev --limit 3
```

Use the [provider setup](../llm/README.md) for Groq or vLLM configuration. See the [trace format](TRACE_FORMAT.md) for how to read a completed run.
