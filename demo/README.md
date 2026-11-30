# RepoScout local demo

Run `make demo` from a RepoScout checkout. The Gradio app binds to `http://127.0.0.1:7860`. Enter a local Git repository, a commit or ref, and an issue. BM25 works without API credentials. Dense localizers require their model, and agent runs use the configured teacher or student.

The results display ranked files and functions, rationales, line ranges, and commit-pinned snippets. Expand **Tool calls** to inspect agent tool events in execution order. The hosted Vercel site replays benchmark artifacts.
