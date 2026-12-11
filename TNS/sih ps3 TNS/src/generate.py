"""Grounded answer generation through a locally running Ollama server."""
import requests

from src.config import MAX_COSINE_DISTANCE, OLLAMA_MODEL, OLLAMA_URL
from src.retrieve import retrieve


def answer_question(question: str, top_k: int = 4) -> dict:
    sources = retrieve(question, top_k=top_k)
    # A nearest neighbor is not necessarily relevant. Refuse to generate when
    # even the closest passage is too far away in cosine distance.
    if not sources or sources[0]["distance"] > MAX_COSINE_DISTANCE:
        return {"answer": "I could not find relevant information in the indexed documents.",
                "sources": []}
    context = "\n\n".join(
        f"[Source: {s['metadata']['source']}, page {s['metadata']['page']}]\n{s['text']}"
        for s in sources)
    prompt = (
        "Answer the user's question using only the source excerpts below. Be complete: include "
        "all directly relevant steps and details present in the best matching excerpts. If the "
        "excerpts do not contain enough information for any part, say what cannot be determined. "
        "Do not invent facts or add unrelated advice. Cite supporting sources by filename and "
        "page.\n\n"
        f"SOURCE EXCERPTS:\n{context}\n\nQUESTION: {question}"
    )
    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={"model": OLLAMA_MODEL, "messages": [{"role": "user", "content": prompt}],
                  "stream": False, "options": {"temperature": 0.1}}, timeout=180)
        response.raise_for_status()
        text = response.json()["message"]["content"].strip()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_URL}. Start Ollama and pull {OLLAMA_MODEL}. "
            f"Details: {exc}") from exc
    return {"answer": text, "sources": sources}
