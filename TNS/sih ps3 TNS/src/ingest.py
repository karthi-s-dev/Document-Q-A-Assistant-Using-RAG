"""Load Markdown, text, and PDF files, chunk them, and build a local Chroma index."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import (CHUNK_OVERLAP, CHUNK_WORDS, COLLECTION_NAME,
                        DOCUMENTS_DIR, EMBEDDING_MODEL, VECTOR_DIR)


def load_documents(folder: Path = DOCUMENTS_DIR) -> list[dict]:
    """Return page-level text with source metadata from supported files."""
    records: list[dict] = []
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt", ".pdf"}:
            continue
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            for page_num, page in enumerate(PdfReader(str(path)).pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    records.append({"text": text, "source": path.name, "page": page_num})
        else:
            text = path.read_text(encoding="utf-8")
            if text.strip():
                records.append({"text": text, "source": path.name, "page": 1})
    if not records:
        raise FileNotFoundError(f"No readable .md, .txt, or .pdf files found in {folder}")
    return records


def split_text(text: str, chunk_words: int = CHUNK_WORDS,
               overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split on word boundaries, preferring paragraph boundaries where practical."""
    if chunk_words <= 0 or overlap < 0 or overlap >= chunk_words:
        raise ValueError("Require chunk_words > overlap >= 0")
    words = re.findall(r"\S+", text)
    chunks = []
    step = chunk_words - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start:start + chunk_words]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def build_index(folder: Path = DOCUMENTS_DIR, reset: bool = True) -> int:
    client = chromadb.PersistentClient(path=str(VECTOR_DIR))
    if reset:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    model = SentenceTransformer(EMBEDDING_MODEL)
    ids, texts, metadatas = [], [], []
    for record in load_documents(folder):
        for chunk_num, chunk in enumerate(split_text(record["text"]), start=1):
            chunk_id = hashlib.sha1(
                f"{record['source']}:{record['page']}:{chunk_num}:{chunk}".encode("utf-8")
            ).hexdigest()
            ids.append(chunk_id)
            texts.append(chunk)
            metadatas.append({"source": record["source"], "page": record["page"],
                              "chunk": chunk_num})
    if not texts:
        raise ValueError("Documents were found, but no text chunks could be created")
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    collection.upsert(ids=ids, documents=texts, metadatas=metadatas,
                      embeddings=embeddings.tolist())
    return len(texts)


if __name__ == "__main__":
    count = build_index()
    print(f"Indexed {count} chunks in {VECTOR_DIR}")
