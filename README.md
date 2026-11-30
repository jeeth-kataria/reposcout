# RepoScout

RepoScout takes a Python Git repository, a commit, and an issue description.
It ranks likely file and function locations and returns commit-pinned line citations.
The benchmark measures localization on SWE-bench Lite.

[Replay recorded runs on Vercel](https://resumeproject-woad.vercel.app)

## Run locally

Use Python 3.12 and uv. Install the base CLI with `make setup`; install the dense retrieval dependencies with `uv sync --locked --extra dense`.

```sh
uv run reposcout index ~/src/project --commit HEAD
uv run reposcout localize --repo ~/src/project --commit HEAD \
  --issue-file issue.md --localizer bm25
uv run reposcout localize --repo ~/src/project --commit HEAD \
  --issue-text 'RateCard.rate_band charges the wrong rate at 500 g' --localizer bm25 --json
```

The default localizer, `agent`, uses dense retrieval and a configured teacher. With a local `.env`, run it as follows.

```sh
uv run --extra dense --env-file .env reposcout localize --repo ~/src/project \
  --issue-file issue.md --localizer agent
```

See [provider setup](reposcout/llm/README.md) for Groq, Claude, and local vLLM. Use `make demo` for the [local Gradio demo](demo/README.md), which shows ranked locations, code snippets, and tool calls.

## Architecture

```mermaid
flowchart LR
    A[Issue and Git commit] --> B[Rewrite search queries]
    B --> C[BM25 and dense retrieval]
    C --> D[Explore with bounded tools]
    D --> E[Verify citations]
    E --> F[Rank files and functions]
```

See the [architecture and contracts](docs/ARCHITECTURE.md) for the index, evaluation, and model boundaries.

## Benchmark

<!-- leaderboard:start -->

| Run | Split | n | Scored | Target | file_hit@1 | file_hit@3 | file_hit@5 | file_all@5 | func_recall@5 | func_recall@10 | MRR | mean_tokens | Mean cost (USD) | median_latency_s | error % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25-dev | dev | 23 | 23 | 23 | 0.391 | 0.696 | 0.826 | 0.826 | 0.714 | 0.714 | 0.567 | 0.000 | 0.0000 | 0.029 | 0.0 |
| bm25-dev-pilot | dev | 1 | 1 | 1 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 | 0.000 | 0.0000 | 0.012 | 0.0 |
| bm25-test-50 | test | 50 | 50 | 50 | 0.420 | 0.580 | 0.660 | 0.660 | 0.438 | 0.531 | 0.518 | 0.000 | 0.0000 | 0.127 | 0.0 |
| dense-dev | dev | 23 | 23 | 23 | 0.348 | 0.522 | 0.609 | 0.609 | 0.381 | 0.381 | 0.461 | 0.000 | 0.0000 | 3.896 | 0.0 |
| dense-test-50 | test | 50 | 50 | 50 | 0.260 | 0.580 | 0.600 | 0.600 | 0.264 | 0.337 | 0.425 | 0.000 | 0.0000 | 0.228 | 0.0 |
| hybrid_rrf-dev | dev | 23 | 23 | 23 | 0.478 | 0.739 | 0.826 | 0.826 | 0.619 | 0.714 | 0.630 | 0.000 | 0.0000 | 4.313 | 0.0 |
| hybrid_rrf-test-50 | test | 50 | 50 | 50 | 0.420 | 0.620 | 0.680 | 0.680 | 0.426 | 0.516 | 0.553 | 0.000 | 0.0000 | 4.217 | 0.0 |
| hybrid_stacktrace-dev | dev | 23 | 23 | 23 | 0.609 | 0.826 | 0.870 | 0.870 | 0.667 | 0.714 | 0.725 | 0.000 | 0.0000 | 4.002 | 0.0 |
| hybrid_stacktrace-test-50 | test | 50 | 50 | 50 | 0.400 | 0.600 | 0.660 | 0.660 | 0.450 | 0.516 | 0.529 | 0.000 | 0.0000 | 4.265 | 0.0 |

<!-- leaderboard:end -->

The table records evaluated and target instances, retrieval metrics, mean token use, median localization latency, error rate, and estimated cost when pricing is configured. Retrieval-only runs use zero model tokens. Teacher comparisons and student results require completed runs.

```sh
export REPOSCOUT_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
export OMP_NUM_THREADS=1
uv run --extra dense reposcout eval run --localizer hybrid_stacktrace --split dev \
  --run-name hybrid-stacktrace-minilm-dev --timeout 900
uv run --extra dense reposcout eval run --localizer hybrid_stacktrace --split test \
  --run-name hybrid-stacktrace-minilm-test --timeout 900 --clean-worktrees --temporary-indexes
make report
```

`make report` regenerates [LEADERBOARD.md](results/LEADERBOARD.md) from the saved results and updates this table. Use the published model and embedding configuration when reproducing a particular run.

To evaluate the teacher and each ablation on all 23 development cases, use the same model, embedding configuration, and request pacing for every run. Supply the provider's per-million-token rates with `--input-usd-per-million` and `--output-usd-per-million` to compute an estimate from reported usage.

```sh
for method in agent agent_no_verifier agent_no_stacktrace; do
  uv run --extra dense --env-file .env reposcout eval run --localizer "$method" \
    --split dev --workers 1 --request-interval 65 --timeout 900 \
    --run-name "$method-claude-dev"
done
```

## Limitations

- The index supports Python source. The call graph is heuristic and can miss dynamic dispatch and runtime-generated definitions.
- Results are suggestions for locating a change. RepoScout evaluates ranking and citations against an annotated patch.
- Dense runs need a model and an index cache. Localizer latency excludes checkout and initial indexing.
- Provider limits or a failed tool response can leave a run with partial candidates. Check the reported status and error rate before comparing methods.

Run `make test lint` to verify the offline suite.
