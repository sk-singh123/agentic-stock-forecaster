"""
Scores the RAG explainer on evals/rag_gold.jsonl.

Retrieval is always measured. The answer metrics need an LLM (LLM_PROVIDER=ollama, groq or gemini):

  retrieval recall@k   the gold fact is among the k retrieved facts
  grounded             every number in the answer appears in the retrieved facts
  correct refusal      on unanswerable questions, the answer says the context is insufficient
  false refusal        on answerable questions, it says "insufficient" anyway
  wrong number         on answerable questions, it gives numbers but not the expected value

    python evals/rag_eval.py                 # retrieval only, no LLM
    LLM_PROVIDER=ollama python evals/rag_eval.py
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.settings import settings  # noqa: E402
from llm import LLMUnavailable, active_provider, chat, model_name, prompts  # noqa: E402

GOLD = ROOT / "evals/rag_gold.jsonl"
FACTS = ROOT / "evals/results/rag_facts.json"
TOP_K = 8
INSUFFICIENT = re.compile(r"insufficient|not enough (information|context|data)|do(es)?(n't| not) (contain|include|provide|"
                          r"mention|say)|no (information|data|mention)|cannot (be )?(determine|answer|found)|"
                          r"not (available|provided|included|present|mentioned) in|isn't (in|available)|"
                          r"context (does not|doesn't)", re.IGNORECASE)
NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def numbers(text: str) -> set[float]:
    out = set()
    for token in NUMBER.findall(text or ""):
        try:
            out.add(round(float(token.replace(",", "")), 2))
        except ValueError:
            pass
    return out


def grounded(answer: str, context: str) -> bool:
    """Every number in the answer is in the context (years and small counts like '14-day' included)."""
    allowed = numbers(context)
    return all(any(abs(n - a) <= 0.011 for a in allowed) for n in numbers(answer))


def main() -> int:
    from rag.embeddings import HashEmbeddingClient, default_embedder
    from rag.explainer import StockExplainer
    from rag.vector_store import QdrantStore

    gold = [json.loads(line) for line in GOLD.read_text(encoding="utf-8").splitlines() if line.strip()]
    facts = json.loads(FACTS.read_text(encoding="utf-8"))
    settings.qdrant_mode, settings.qdrant_local_path = "local", str(ROOT / "evals/results/qdrant_rag_eval")
    embedder = default_embedder() if settings.embedding_provider == "ollama" else HashEmbeddingClient()
    store = QdrantStore(collection_name=f"rag_eval_{settings.embedding_provider}")
    if store.collection_name in [c.name for c in store.client.get_collections().collections]:
        store.client.delete_collection(store.collection_name)
    store.ensure_collection()
    points, pid = [], 0
    for symbol, texts in facts.items():
        for text, vector in zip(texts, embedder.embed(texts)):
            points.append({"id": pid, "vector": vector, "payload": {"symbol": symbol, "text": text}})
            pid += 1
    store.upsert(points)

    use_llm = active_provider() != "none"
    explainer = StockExplainer.__new__(StockExplainer)
    rows = []
    for item in gold:
        hits = store.search(embedder.embed([item["question"]])[0], top_k=TOP_K, symbol_filter=item["symbol"])
        retrieved = [h["payload"]["text"] for h in hits]
        row = {"id": item["id"], "answerable": item["answerable"], "human_checked": item.get("human_checked", False),
               "retrieval_hit": item["gold_fact"] in retrieved if item["answerable"] else None}
        if use_llm:
            prompt = explainer.build_prompt(item["symbol"], item["question"], retrieved)
            started = time.perf_counter()
            try:
                reply = chat([{"role": "system", "content": prompts.load("rag_explainer")},
                              {"role": "user", "content": prompt}], purpose=prompts.tag("rag_explainer") + ":eval")
                answer = reply.text
            except LLMUnavailable as exc:
                answer = f"[LLM unavailable: {exc}]"
            context = "\n".join(retrieved)
            says_insufficient = bool(INSUFFICIENT.search(answer))
            expected = numbers(item["expected_value"] or "")
            given = numbers(answer)
            row.update(answer=answer, seconds=round(time.perf_counter() - started, 2), grounded=grounded(answer, context),
                       says_insufficient=says_insufficient,
                       wrong_number=bool(item["answerable"] and given and not (expected & given)))
        rows.append(row)

    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    summary = {"date": time.strftime("%Y-%m-%d"), "questions": len(rows), "answerable": len(answerable),
               "unanswerable": len(unanswerable), "human_checked": sum(r["human_checked"] for r in rows),
               "embedding": settings.embedding_provider, "top_k": TOP_K,
               "retrieval_recall_at_k": sum(r["retrieval_hit"] for r in answerable) / len(answerable)}
    if use_llm:
        summary.update(
            llm=f"{active_provider()}/{model_name()}", prompt=prompts.tag("rag_explainer"),
            grounded_rate=sum(r["grounded"] for r in rows) / len(rows),
            correct_refusal_rate=sum(r["says_insufficient"] for r in unanswerable) / len(unanswerable),
            false_refusal_rate=sum(r["says_insufficient"] for r in answerable) / len(answerable),
            wrong_number_rate=sum(r["wrong_number"] for r in answerable) / len(answerable),
            median_seconds=sorted(r["seconds"] for r in rows)[len(rows) // 2])
    out = ROOT / "evals/results"
    out.mkdir(parents=True, exist_ok=True)
    name = f"rag_eval_{settings.embedding_provider}" + ("_" + active_provider() if use_llm else "")
    (out / f"{name}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
