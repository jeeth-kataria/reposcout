# Demo decisions

- BM25 is the default for a local session. A repository path must identify a Git checkout or bare repository.
- Source snippets are read from the selected commit index. Each displayed snippet is capped at 20 lines and identifies truncation.
- Agent requests use separate temporary trace directories. The visible trace shows tool names, execution order, and outcomes.
