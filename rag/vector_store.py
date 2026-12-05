"""
Qdrant vector store wrapper.
"""

from config.settings import settings

DEFAULT_COLLECTION = "stock_facts"


class QdrantStore:
    def __init__(self, collection_name: str = DEFAULT_COLLECTION, vector_size: int | None = None,
                 host: str | None = None, port: int | None = None):
        # nomic-embed-text gives 768 dims; the offline hash embedder gives HASH_DIMENSIONS.
        if vector_size is None:
            from rag.embeddings import embedding_dimensions
            vector_size = embedding_dimensions()
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._host = host or settings.qdrant_host
        self._port = port or settings.qdrant_port
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from qdrant_client import QdrantClient
            if settings.qdrant_mode == "off":
                raise ConnectionError("Vector retrieval is turned off (QDRANT_MODE=off).")
            if settings.qdrant_mode == "local":
                # Embedded Qdrant on disk: no server, fine for one process like the Space.
                self._client = QdrantClient(path=settings.qdrant_local_path)
            else:
                self._client = QdrantClient(host=self._host, port=self._port, timeout=10)
        return self._client

    def ensure_collection(self) -> None:
        from qdrant_client.models import Distance, VectorParams
        existing_names = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing_names:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )

    def upsert(self, points: list[dict]) -> None:
        from qdrant_client.models import PointStruct
        structs = [PointStruct(id=p["id"], vector=p["vector"], payload=p["payload"]) for p in points]
        self.client.upsert(collection_name=self.collection_name, points=structs)

    def search(self, query_vector: list[float], top_k: int = 5, symbol_filter: str | None = None,
               run_id: str | None = None, revision: str | None = None) -> list[dict]:
        from qdrant_client.models import FieldCondition, Filter, MatchValue
        conditions = []
        if symbol_filter:
            conditions.append(FieldCondition(key="symbol", match=MatchValue(value=symbol_filter)))
        if run_id:
            conditions.append(FieldCondition(key="run_id", match=MatchValue(value=run_id)))
        if revision:
            conditions.append(FieldCondition(key="revision", match=MatchValue(value=revision)))
        query_filter = Filter(must=conditions) if conditions else None
        response = self.client.query_points(
            collection_name=self.collection_name, query=query_vector,
            query_filter=query_filter, limit=top_k,
        )
        return [{"id": p.id, "score": p.score, "payload": p.payload} for p in response.points]
