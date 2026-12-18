# Hybrid runbook RAG

“When does inventory reporting close?” and “When does the dashboard refresh?” look similar but have different answers. This service searches a fictional operations handbook and returns the source paragraph and a file-and-line citation. The included inventory and reporting runbooks use different times so a reviewer can check the answer.

## Try it

Use Python 3.11+ in a virtual environment.

```sh
python -m pip install -r requirements.txt
python rag.py "What is the store inventory reporting cutoff?"
python -m unittest -v
uvicorn app:app
```

The sample returns **06:00 UTC** from [inventory.md, line 3](documents/inventory.md#L3). To use the same pipeline over HTTP:

```sh
curl -s http://localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question":"How long does the weekly archive retain reporting extracts?"}'
```

## How retrieval works

1. Each nonempty Markdown content line is a passage. The file, physical line number and nearest heading travel with it. Keep paragraphs on a single line in this small corpus.
2. BM25 scores exact terminology. An independent cosine search uses dense vectors. The offline baseline learns five latent dimensions from corpus TF-IDF with truncated SVD. An optional Ollama embedding model provides pretrained vectors.
3. Reciprocal rank fusion combines the two lists. A small deterministic reranker weights question-term coverage and heading matches. The offline baseline requires lexical support. With pretrained vectors and model selection, high-similarity paraphrases may also enter the candidate pool.
4. Offline, the top supported passage supplies an extractive answer. In model mode the LLM selects an exact passage or abstains. The verifier checks both the citation and the complete quote against the retrieved source before returning it. This checks provenance; relevance is evaluated separately. Unknown vocabulary can produce an abstention, and overlapping terminology can still retrieve the wrong section.

The tests check four labeled questions against the actual lines on disk, an unrelated question, fabricated evidence and the HTTP endpoint. This small fixture suite is a regression check. It cannot establish retrieval quality on a new corpus.

## Optional backends

- Set `EMBED_MODEL` to an installed Ollama embedding model to build and query its vector index. Set `OLLAMA_URL` if the server runs elsewhere.
- Set `OLLAMA_MODEL` to an installed chat model, or set `OPENAI_MODEL` and `OPENAI_API_KEY` for an OpenAI chat model that supports JSON output. The selected model receives the question and candidate passages. Use the bundled synthetic material for the demo.
- For an embedded Qdrant collection, install `qdrant-client>=1.12,<2` and start the API with `VECTOR_STORE=qdrant`. Both the NumPy and Qdrant indexes are rebuilt at startup. The CLI always uses the offline baseline.
- To run the default API in Docker, use `docker build -t runbook-rag .` and `docker run --rm -p 127.0.0.1:8000:8000 runbook-rag`.

The Markdown files are the source of truth. Restart after editing them so citations and the in-memory index use the same snapshot.
