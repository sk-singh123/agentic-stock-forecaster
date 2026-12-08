"""
Text embeddings for the vector store.

EMBEDDING_PROVIDER=ollama uses nomic-embed-text through a local Ollama server.
EMBEDDING_PROVIDER=hash needs nothing: it hashes words, word pairs and the first
letters of long words into a fixed-size vector. That is lexical matching, not
semantic similarity: "volatile" finds "volatility", but "profit" won't find "earnings". It exists so the RAG path still runs on a
host with no model server, like the free Space.
"""

import hashlib
import math
import re

from config.settings import settings

DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_DIMENSIONS = 768
HASH_DIMENSIONS = 512
_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?")
_STOPWORDS = frozenset("a an and are as at be been by do does for from give has have how in is it its of on or s "
                       "that the this to was were what which who will with".split())
_STEM = 5  # letters of a longer word that stand in for its stem


def embedding_dimensions() -> int:
    return HASH_DIMENSIONS if settings.embedding_provider == "hash" else OLLAMA_DIMENSIONS


class OllamaEmbeddingClient:
    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL, host: str | None = None):
        self.model = model
        self.host = host or settings.ollama_host

    def embed(self, texts: list[str]) -> list[list[float]]:
        import ollama
        client = ollama.Client(host=self.host, timeout=30)
        response = client.embed(model=self.model, input=texts)
        return response.embeddings


class HashEmbeddingClient:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    @staticmethod
    def _vector(text: str) -> list[float]:
        words = [w for w in _TOKEN.findall((text or "").lower()) if w not in _STOPWORDS]
        features = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
        features += [f"{w[:_STEM]}*" for w in words if len(w) > _STEM and w.isalpha()]
        vector = [0.0] * HASH_DIMENSIONS
        for feature in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % HASH_DIMENSIONS
            vector[index] += 1.0 if digest[4] & 1 else -1.0  # signed hashing keeps collisions from piling up
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


def default_embedder():
    return HashEmbeddingClient() if settings.embedding_provider == "hash" else OllamaEmbeddingClient()
