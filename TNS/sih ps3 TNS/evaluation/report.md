# Document Q&A Assistant: Project Report

## Aim and data

This project implements a local Retrieval-Augmented Generation assistant for questions about a small document collection. The repository includes five short Markdown documents covering account security, Wi-Fi and devices, phishing and incidents, data handling, and support and backups. They are an explicitly fictional, project-authored demonstration corpus, not external company policies. This choice makes the demonstration reproducible without implying that invented guidance belongs to a real organization. For a real deployment or final presentation, replace or supplement the sample with 5–10 openly usable documents and retain reliable source metadata.

## Pipeline and design

The ingestion stage reads PDF, Markdown, and plain text files from `data/documents/`. PDF pages are extracted separately so citations can refer to page numbers. Text is split into windows of 220 whitespace-separated words with 40 words of overlap. Overlap reduces the chance that a fact split at a boundary loses useful context. Each chunk stores its filename, page, and chunk number. These values are shown with retrieved passages and included in the generation prompt.

`sentence-transformers/all-MiniLM-L6-v2` converts the chunks and questions into normalized vectors. ChromaDB persists these vectors locally and uses cosine distance for similarity search. The retriever returns the top four passages by default. The generator sends those passages and the question to an Ollama model (`llama3.2:3b` by default). Its prompt requires answers to stay within the supplied evidence, cite filename and page, and state when evidence is insufficient. Streamlit offers a chat UI and exposes retrieved passages for inspection.

The chosen design is intentionally small enough to run on a laptop and avoids paid model APIs. Local model performance depends on available memory and hardware; users may configure a different Ollama model. The first run needs internet access to install packages and download model weights, but document indexing and inference are local after setup.

## Evaluation plan and results

`evaluation/questions.json` contains 15 questions: 12 answerable questions spanning the five documents and three questions about facts the corpus does not contain. The runner writes expected answers, retrieved source names, source overlap, and generated answers to `evaluation/results.csv`. Source overlap provides a basic retrieval check; it does not measure passage relevance or answer correctness. Answers and abstentions were reviewed against the expected answers and sample source text.

The final run used Chroma cosine retrieval with `top_k=4`, a maximum cosine distance of `0.75` for generation, and Ollama `llama3.2:3b`. The rebuilt index contains 9 chunks. The expected document appeared among retrieved results for **12 of 12 answerable questions (100% document-level source coverage)**. The assistant correctly abstained on **3 of 3 unanswerable questions**. Manual review found **11 of 12 answerable responses substantially correct and supported by the sample corpus**. Q08 was partial: the assistant identified the sensitive-information check but omitted several other source-backed sharing checks, including audience, approved storage, and link permissions. The coverage measure is document-level and the answer grade is a small manual review; neither establishes performance on other corpora.

The three unanswerable checks (Q13–Q15) produced abstentions rather than a phone number, backup retention period, or staff identity. If retrieval misses relevant evidence, tune chunk size, overlap, or top-k. If retrieval is sound but generation is incomplete, refine the prompt or use a model better suited to the hardware. Rerun the same fixed questions after any change and record both outcomes.

## Limitations and next steps

The included corpus is short and fictional, and the evaluation set is small. The chunker uses whitespace word counts rather than a model tokenizer and does not preserve heading hierarchy as metadata. The runner's source check uses document-level overlap rather than graded relevance. PDF extraction cannot read scanned images without OCR. Similarity retrieval may return a weak passage even when the corpus has no answer, so abstention must be checked explicitly. Future work could add OCR, heading-aware or recursive chunking, a reranker, per-question retrieval relevance labels, and a more structured human evaluation. The system should not be treated as authoritative without testing on the actual documents and use case.
