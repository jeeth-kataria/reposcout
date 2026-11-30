.PHONY: setup test lint eval-dev report demo
EMBEDDING_MODEL ?= sentence-transformers/all-MiniLM-L6-v2
setup:
	uv sync --locked
test:
	uv run pytest -m "not integration"
lint:
	uv run ruff check
	uv run ruff format --check
eval-dev:
	@set -e; for method in bm25 dense hybrid_rrf hybrid_stacktrace; do \
		REPOSCOUT_EMBEDDING_MODEL="$(EMBEDDING_MODEL)" OMP_NUM_THREADS=1 \
			uv run --extra dense reposcout eval run --localizer "$$method" --split dev \
			--run-name "$$method-minilm-dev" --timeout 900 --clean-worktrees; \
	done
	REPOSCOUT_EMBEDDING_MODEL="$(EMBEDDING_MODEL)" OMP_NUM_THREADS=1 \
		uv run --extra dense $(if $(wildcard .env),--env-file .env) reposcout eval run \
		--localizer agent --split dev --workers 1 --request-interval 65 --timeout 900 \
		--run-name agent-minilm-dev
report:
	uv run reposcout report
	uv run python -m demo.sync_results
demo:
	uv run --extra dense --extra demo $(if $(wildcard .env),--env-file .env) python -m demo
