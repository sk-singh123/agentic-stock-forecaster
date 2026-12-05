"""
StockExplainer: orchestrates the full RAG pipeline for one symbol.
"""

from sqlalchemy.orm import Session

from config.settings import settings
from database.models.explanation_log import ExplanationLog
from database.queries import (
    get_aggregate_sentiment,
    get_backtest_maes,
    get_latest_forecasts,
    get_latest_indicators,
    get_latest_metrics,
    get_latest_risk_metrics,
    get_latest_screening_result,
    screening_result_to_dict,
)
from rag.documents import build_fact_documents
from rag.embeddings import OllamaEmbeddingClient
from rag.vector_store import QdrantStore

SYSTEM_PROMPT = (
    "You are a financial analysis assistant. Explain stock analysis findings "
    "clearly and objectively, using ONLY the facts provided in the context below. "
    "Do not invent numbers or facts that are not present in the context. If the "
    "context is insufficient to fully answer the question, say so explicitly. "
    "This explanation is for research and educational purposes, not investment advice."
)


class StockExplainer:
    def __init__(
        self,
        db: Session,
        vector_store: QdrantStore | None = None,
        embedding_client: OllamaEmbeddingClient | None = None,
        llm_model: str | None = None,
    ):
        self.db = db
        self.store = vector_store or QdrantStore()
        self.embedder = embedding_client or OllamaEmbeddingClient()
        self.llm_model = llm_model or settings.ollama_model

    def gather_symbol_data(self, symbol: str) -> dict:
        metrics = get_latest_metrics(self.db, symbol)
        indicators = get_latest_indicators(self.db, symbol)
        risk = get_latest_risk_metrics(self.db, symbol)
        screening = screening_result_to_dict(get_latest_screening_result(self.db, symbol))
        forecasts = get_latest_forecasts(self.db, symbol)
        backtest_maes = get_backtest_maes(self.db, symbol, list(forecasts.keys()))
        news = get_aggregate_sentiment(self.db, symbol, days=7)
        return {
            "metrics": metrics,
            "indicators": indicators,
            "risk": risk,
            "screening": screening,
            "forecasts": forecasts,
            "backtest_maes": backtest_maes,
            "news": news,
        }

    def index_symbol(self, symbol: str) -> int:
        data = self.gather_symbol_data(symbol)
        docs = build_fact_documents(symbol, **data)
        if not docs:
            return 0

        vectors = self.embedder.embed([d["text"] for d in docs])
        self.store.ensure_collection()
        points = [{"id": d["id"], "vector": v, "payload": d["payload"]} for d, v in zip(docs, vectors)]
        self.store.upsert(points)
        return len(points)

    def build_prompt(self, symbol: str, question: str, retrieved_texts: list[str]) -> str:
        if not retrieved_texts:
            context = "(no indexed facts found for this symbol — index it first)"
        else:
            context = "\n".join(f"- {t}" for t in retrieved_texts)
        return f"Context about {symbol}:\n{context}\n\nQuestion: {question}\n\nAnswer using only the facts above:"

    def explain(self, symbol: str, question: str, top_k: int = 8) -> str:
        query_vector = self.embedder.embed([question])[0]
        retrieved = self.store.search(query_vector, top_k=top_k, symbol_filter=symbol)
        retrieved_texts = [r["payload"]["text"] for r in retrieved]

        prompt = self.build_prompt(symbol, question, retrieved_texts)
        response_text = self._call_llm(prompt)
        self._log(symbol, question, response_text)
        return response_text

    def _call_llm(self, prompt: str) -> str:
        import ollama
        client = ollama.Client(host=settings.ollama_host)
        response = client.chat(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            # num_ctx caps KV-cache VRAM for this request; keep_alive controls
            # how long the model stays resident in VRAM afterward — see
            # config/settings.py for why these matter on a memory-constrained GPU.
            options={"num_ctx": settings.ollama_num_ctx},
            keep_alive=settings.ollama_keep_alive,
        )
        return response.message.content

    def _log(self, symbol: str, question: str, response: str) -> None:
        self.db.add(
            ExplanationLog(symbol=symbol, question=question, response=response, model_name=self.llm_model)
        )
        self.db.commit()