# Integration after Workstream D

| Check | Result |
| --- | --- |
| Python 3.12 unit suite and Ruff | 107 tests passed. Lint and formatting passed. |
| Real dev slice, index to leaderboard | BM25, hybrid RRF and hybrid stacktrace scored 3 of 3 each with no errors. |
| Live teacher on pinned repository | The paced Groq smoke test completed on `sqlfluff__sqlfluff-1625`. The gold file and function both ranked first. |
| Trace format | The successful trace recorded rewrite, exploration, tool calls and verification. The earlier failure trace also parsed as version 1. |
| Minirepo localization | Scripted end-to-end agent localized the fixture boundary bug. The public CLI is part of Workstream F. |
| Full-split estimate and teacher ablations | Pending the five-instance estimate and the paced dev runs. |

The integration patch in `reposcout/eval/worker.py` preserves the agent's concrete configuration across the subprocess boundary. Its regression test uses a nondefault seed and exploration limit. No frozen contracts changed.

The successful smoke run used `openai/gpt-oss-20b` and the cached `sentence-transformers/all-MiniLM-L6-v2` index with a 65-second request interval. It used 16,734 prompt tokens and 2,401 completion tokens across five LLM calls and three tool calls. It took 262 seconds with zero format repairs. An earlier unpaced run received HTTP 429 during exploration.

The first five-case estimate failed on two fenced rewrite responses, one exhausted rewrite output limit, and two HTTP 413 responses during exploration. The follow-up patch normalizes rewrite formatting, requests low reasoning effort for Groq GPT-OSS, and caps the serialized exploration history while keeping tool calls and their results together. The pilot is excluded from quality comparisons. Live validation moves back to dev before repeating the test estimate.
