# Document Q&A Assistant (RAG)

A complete local Retrieval-Augmented Generation (RAG) demo. It loads Markdown, text, and PDF documents, splits them into overlapping chunks, embeds each chunk with `sentence-transformers`, stores vectors in local ChromaDB, retrieves relevant passages for a question, and asks a local Ollama model to answer from those passages. Streamlit provides the chat interface and shows the retrieved source passages.

The included five-document corpus is a **fictional illustrative sample**, written for this project. It is useful for a reproducible demo; it does not represent real organizational policy. Replace it with documents you are allowed to use before presenting the system as an assistant for a real organization.

## Requirements

- Python 3.10 or newer
- Ollama installed and running locally
- Enough disk space and memory for the embedding model and your selected Ollama model
- Internet access for the initial Python package and model downloads; document processing and inference then run locally

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
```

If that model is too large or slow for your machine, use another Ollama chat model and set `OLLAMA_MODEL` accordingly. ChromaDB uses local persistence. On the first indexing run, Sentence Transformers downloads `all-MiniLM-L6-v2` into its normal local model cache.

## Add documents and build the index

Put `.pdf`, `.txt`, or `.md` files under `data/documents/` (subfolders are scanned too). Scanned PDFs need OCR before this project can extract their text. Then run:

```bash
python -m src.ingest
```

The script rebuilds the local `chroma_db/` index. Default chunk size is 220 whitespace-separated words with 40 words of overlap. Set `CHUNK_WORDS` and `CHUNK_OVERLAP` environment variables to adjust these values, then rebuild. Source filenames and PDF page numbers are retained as metadata.

## Start the chat app

```bash
streamlit run src/app.py
```

Use **Rebuild document index** in the sidebar after changing documents. Ask a question in the chat box. Answers include source citations where supported; expand **Retrieved source passages** to inspect the evidence supplied to the model.

If Ollama is on a different local endpoint, set `OLLAMA_URL`. To use another Ollama model, set `OLLAMA_MODEL`. The app does not call a paid API.

## Evaluate

The 15 questions in `evaluation/questions.json` cover direct facts and questions the corpus cannot answer. With the index built and Ollama running, execute:

```bash
python -m src.evaluate
```

This creates `evaluation/results.csv` with answerability, expected answers, retrieved source names, whether an expected source appeared, and the generated answer. An empty expected-source list marks an unanswerable question; its false source-overlap value is expected. Review answers manually for factual correctness, grounding, completeness, and appropriate abstention. The source overlap column is a simple retrieval diagnostic, not a full answer-quality score.

## Project layout

```text
data/documents/        Sample corpus (replace/add your own)
src/config.py          Paths and configurable settings
src/ingest.py          Load, chunk, embed, and index documents
src/retrieve.py        Semantic top-k retrieval
src/generate.py        Grounded Ollama generation
src/app.py             Streamlit chat UI
src/evaluate.py        Question-set runner and CSV output
evaluation/            Questions and report
```

## Design choices and limitations

- ChromaDB runs locally and stores source metadata with each vector.
- Sentence Transformers creates normalized embeddings; Chroma uses cosine distance.
- Chunking is a transparent word-window baseline. It does not preserve headings as structured metadata, and word counts are only an approximation to model tokens.
- The generator receives the top four retrieved chunks and a prompt that asks it to cite sources and abstain when evidence is missing. Retrieval can still return weak matches for unanswerable questions; inspect citations and evaluate abstention.
- By default, generation abstains if the closest Chroma cosine distance exceeds `0.75`. This is a starting threshold, not a universal value; tune it using answerable and unanswerable questions from your own corpus (`MAX_COSINE_DISTANCE`).
- PDF extraction is text-based; scanned pages need OCR. The current evaluation checks source overlap and saves answers for human review rather than claiming an automated semantic score.

## Viva walkthrough

Explain the path from file extraction to chunk metadata, embeddings, vector search, context construction, local generation, and displayed sources. Demonstrate one answerable and one unanswerable question. Show a retrieved passage, then discuss a failure case and what changed when tuning chunk size, overlap, or top-k.
