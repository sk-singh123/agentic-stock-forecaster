"""Optional Qdrant news/critic retrieval, fenced by run AND content revision."""
from uuid import uuid5, NAMESPACE_URL
from analysis.context import fingerprint
from rag.vector_store import QdrantStore
from rag.embeddings import OllamaEmbeddingClient


def revision(context):
    return fingerprint({s:context.get(s) for s in ("news","critics")})


def index_run(context, store=None, embedder=None):
    store = store or QdrantStore(collection_name="analysis_run_documents")
    embedder = embedder or OllamaEmbeddingClient()
    version = revision(context)
    documents = []
    for symbol in context.symbols:
        critic = (context.get("critics") or {}).get(symbol)
        if critic:
            documents.append({"symbol":symbol,"text":str(critic),"source":f"run:{context.run_id}/critics/{symbol}"})
        for article in (context.get("news") or {}).get(symbol,{}).get("articles",[]):
            documents.append({"symbol":symbol,"text":article["headline"]+"\n"+article["summary"],"source":article["url"]})
    store.ensure_collection()
    for offset in range(0,len(documents),16):
        batch = documents[offset:offset+16]
        vectors = embedder.embed([d["text"][:8000] for d in batch])
        store.upsert([{"id":str(uuid5(NAMESPACE_URL,context.run_id+version+d["symbol"]+d["source"])),"vector":v,
                       "payload":{**d,"run_id":context.run_id,"revision":version}} for d,v in zip(batch,vectors)])
    return {"run_id":context.run_id,"revision":version,"documents":len(documents)}


def search_run(context, question, symbols, store=None, embedder=None):
    if not set(symbols).issubset(context.symbols):
        raise ValueError("Retrieval outside selection")
    store = store or QdrantStore(collection_name="analysis_run_documents")
    embedder = embedder or OllamaEmbeddingClient()
    vector = embedder.embed([question[:4000]])[0]
    version = revision(context)
    results = []
    for symbol in symbols:
        matches = store.search(vector,top_k=2,symbol_filter=symbol,run_id=context.run_id,revision=version)
        # Defense in depth: never trust a stale or incorrectly-filtered store response.
        results.extend(m["payload"] for m in matches if m["payload"].get("run_id")==context.run_id
                       and m["payload"].get("revision")==version and m["payload"].get("symbol")==symbol)
    return results
