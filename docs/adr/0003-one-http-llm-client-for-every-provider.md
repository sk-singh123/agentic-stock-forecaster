# ADR 0003: One HTTP client for every LLM provider

Status: accepted, December 2026

## Context

The LLM steps (news sentiment, the RAG explainer, Ask) were written against the `ollama` Python package, with each call site setting its own timeout and retries. The Space can't run Ollama, so I needed Groq or Gemini there, and a clean "no LLM" mode.

## Decision

`llm/client.py` has one `chat()` function. `LLM_PROVIDER` picks `ollama`, `groq`, `gemini` or `none`. All three real providers are called over plain HTTP with `requests`. Groq and Gemini both offer OpenAI-compatible chat endpoints, so they share one code path. Timeouts, retries on 429/5xx, error messages, JSON mode, the call log and the run budget all live in this one function.

## What I didn't choose

- **The vendors' SDKs.** That's three more dependencies and three different error types to translate, for two HTTP calls I can read in full.
- **LangChain's chat model wrappers.** They're already a transitive dependency through LangGraph, but they would hide exactly the parts I want to control and log: timeouts, retry rules and token counts.
- **One generic "OpenAI-compatible" provider with a base URL setting.** It's more flexible, but harder to give a clear error like "GROQ_API_KEY is empty".

## Consequences

- With `none`, or a provider that keeps failing, callers get `LLMUnavailable` with a plain reason and mark their step as skipped. The run still finishes.
- Hosted providers are covered by mocked HTTP tests only. I haven't made a live Groq or Gemini call (RESULTS.md says so).
- Embeddings stay a separate setting (`EMBEDDING_PROVIDER`), because the hosted chat providers don't all offer embeddings on their free tiers.
