"""
Embedding client wrapping Ollama's /api/embed endpoint.
"""

from config.settings import settings

DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"


class OllamaEmbeddingClient:
    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL, host: str | None = None):
        self.model = model
        self.host = host or settings.ollama_host

    def embed(self, texts: list[str]) -> list[list[float]]:
        import ollama
        client = ollama.Client(host=self.host, timeout=30)
        response = client.embed(model=self.model, input=texts)
        return response.embeddings
