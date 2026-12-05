# Prompts

Each LLM step loads its system prompt from here by name and version, e.g. `rag_explainer.v1.txt`.
The version in use is written to every line of the LLM call log (`purpose` = `rag_explainer@v1`),
so an eval result can always be tied to the exact prompt that produced it.

To change a prompt, add `name.v2.txt` and bump the version in `llm/prompts.py`; keep v1 so old
results stay reproducible.

| Prompt | Used by | Version |
|---|---|---|
| news_sentiment | `news/sentiment.py` | v1 |
| rag_explainer | `rag/explainer.py` | v1 |
| ask_assistant | `rag/context_assistant.py` | v1 |
| chat_router | `agents/chat.py` | v1 |
