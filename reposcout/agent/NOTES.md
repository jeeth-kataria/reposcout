# Localization agent decisions

- Failed provider requests preserve seed candidates and produce a typed error result. JSON format repair can run once and consumes an LLM call.
- The tests use scripted completions to exercise tool recovery, invalid citations, loop-back and budget exhaustion without network calls.
- In the one-case live teacher smoke run, the first request failed before receiving a Groq response. DNS lookup for the Groq API also failed. The run reported zero provider tokens and supplied no live teacher benchmark measurements.
- The next exploration round retains earlier candidates and discards a saved verifier verdict when that candidate's evidence changes. The one format-only repair accepts a Markdown fence or trailing commas when the original typed candidate payload can be recovered and compared exactly.
- The reported format-failure rate is the proportion of predictions that attempted a format repair. It excludes malformed replies that never reached a repair call.
- Rewrite accepts a JSON Markdown fence or trailing commas through deterministic normalization, which is recorded in the trace. Exploration caps seed evidence and conversation history separately. It retains the initial issue and most recent complete tool exchanges and records any omitted messages. The byte cap applies to serialized messages, with provider tool schemas and token accounting handled separately.
