"""Semantic search over the local Chroma collection."""
import chromadb
from sentence_transformers import SentenceTransformer

from src.config import COLLECTION_NAME, EMBEDDING_MODEL, TOP_K, VECTOR_DIR

_client = None
_collection = None
_model = None


def _get_resources():
    global _client, _collection, _model
    if _collection is None:
        _client = chromadb.PersistentClient(path=str(VECTOR_DIR))
        try:
            _collection = _client.get_collection(COLLECTION_NAME)
        except Exception as exc:
            raise RuntimeError("No document index found. Run `python -m src.ingest` first.") from exc
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _collection, _model


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    if not question.strip():
        return []
    collection, model = _get_resources()
    query_embedding = model.encode([question], normalize_embeddings=True)[0].tolist()
    result = collection.query(query_embeddings=[query_embedding], n_results=min(top_k, collection.count()))
    found = []
    for i, text in enumerate(result["documents"][0]):
        found.append({"text": text, "metadata": result["metadatas"][0][i],
                      "distance": result["distances"][0][i]})
    return found
