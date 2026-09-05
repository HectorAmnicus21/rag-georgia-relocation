# Georgia Relocation RAG Assistant

A Retrieval-Augmented Generation (RAG) system that answers questions about
relocating and job hunting in Georgia (Tbilisi) — grounded strictly in a
small local document corpus, instead of relying on the LLM's general
knowledge (which, as shown below, isn't always reliable).

**Live demo:** https://rag-georgia-709560494337.europe-west1.run.app/
*(deployed on Google Cloud Run — see [Deployment](#deployment) for notes on cold starts)*

Built as a portfolio project for transitioning from QA Automation into
MLOps / AI Engineering roles. Companion project: [llm-eval-harness](https://github.com/HectorAmnicus21/llm-eval-harness).

## Why RAG, and why this topic

An LLM answering purely from its own training data will sometimes get
specific, checkable facts wrong — see the concrete example below. RAG
fixes this by retrieving relevant chunks from a trusted document set first,
and instructing the model to answer *only* from that context, admitting
uncertainty rather than guessing when the answer isn't there.

The corpus covers relocation and job-search topics in Georgia: visa rules,
individual entrepreneur (IP) registration, trainee programs at outsourcing
companies, and a couple of AI/MLOps-adjacent reference documents — a topic
chosen because it's one I can verify by hand, which made it easy to catch
retrieval and generation errors during development.

## Before / after: does RAG actually help?

The same question, same underlying model (`llama3.2`, local via Ollama):

**Without RAG** (from the [llm-eval-harness](https://github.com/HectorAmnicus21/llm-eval-harness) project, case_014):
> Q: "Chroma, Pinecone и FAISS — это конкурирующие продукты одной категории или разных?"
> A: *"...являются конкурирующими продуктами разной категории..."* — **wrong**. The judge in that project independently confirmed this was a factual error.

**With this RAG system**, same question:
> A: *"They are competing products of the same category."* — **correct**, grounded in `vector_databases.txt`, with the source chunk and similarity score shown alongside the answer.

Same model, same question — the only difference is retrieval-grounded
context. That's the core value RAG adds, made concrete rather than
theoretical.

## Architecture

```
data/*.txt  →  ingest.py  →  Chroma (local vector store, ./chroma_db)
                                    ↓
                     rag_pipeline.py (retrieval + generation)
                                    ↓
                        app.py (Streamlit chat UI, EN/RU toggle)
```

- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` — local, free, no API key.
- **Vector store:** [Chroma](https://www.trychroma.com/), persisted to disk
  (baked into the Docker image at build time for deployment).
- **Orchestration:** [LlamaIndex](https://www.llamaindex.ai/).
- **Generation model:** switchable via the `LLM_BACKEND` environment variable:
  - `ollama` — `llama3.2`, local, free, no API key (default for local dev).
  - `gemini` — `models/gemini-3.6-flash` via the Gemini API (used for the
    deployed cloud version, since Cloud Run has no GPU/Ollama runtime).
- **UI:** Streamlit chat interface with an English/Russian language toggle,
  showing the source chunks and similarity scores behind every answer.

## Files

- **`data/`** — the source corpus (5 `.txt` files: visa rules, IP
  registration, trainee programs, MLOps portfolio advice, vector databases).
- **`ingest.py`** — chunks the corpus (512 tokens, 50 overlap), embeds it,
  and stores it in a persistent Chroma collection. Run this once whenever
  the corpus changes.
- **`rag_pipeline.py`** — the core RAG logic: retrieves the top-k relevant
  chunks for a question and generates a grounded answer, in either English
  or Russian, using whichever backend `LLM_BACKEND` selects. Can be run
  directly from the command line for quick testing.
- **`app.py`** — Streamlit chat UI wrapping the pipeline, with an
  expandable "sources" panel under every answer and a language toggle
  (defaults to English).
- **`Dockerfile`, `.dockerignore`, `requirements.txt`** — container build
  for Cloud Run deployment (vector index built into the image, Gemini
  backend baked in as the runtime default).

## A concrete pitfall hit during development: context-window OOM

Initializing the Ollama LLM without explicitly capping its context window
caused a memory allocation failure: `llama3.2` supports up to 128k tokens
of context, and without an explicit limit, Ollama attempted to allocate a
KV cache sized for that — around 14 GB — which failed on a normal machine.
Fixed by explicitly setting `context_window=4096` and `num_ctx=4096` on the
`Ollama` LLM instance, which is more than enough for a few short retrieved
chunks plus a question. Worth knowing about before running any local-LLM
project on modest hardware.

## Limitations

- The corpus is intentionally small (5 documents) for a portfolio project —
  a production system would need a much larger and more current knowledge
  base, plus a pipeline to keep it updated.
- The generation model (`llama3.2`, 3B parameters) occasionally mixes in
  words from other languages mid-answer even when correctly grounded — a
  known weakness of small local models discussed at more length in the
  companion [llm-eval-harness](https://github.com/HectorAmnicus21/llm-eval-harness) project.
- Retrieval sometimes surfaces a source with a low similarity score (e.g.
  an unrelated document ranked 3rd out of `top_k=3`) — the system doesn't
  currently filter out low-relevance sources, it just shows all of them
  with their scores so the user can judge relevance themselves.
- No automated evaluation of RAG answer quality yet (see Next steps).

## Deployment

The app is deployed on **Google Cloud Run** (region `europe-west1`),
containerized with Docker. Since Cloud Run has no GPU and no Ollama
runtime, the deployed container runs on the **Gemini API backend**
(`LLM_BACKEND=gemini`) instead of local Ollama; the vector index is built
into the image at build time so no ingestion step runs at container start.

**Live URL:** https://rag-georgia-709560494337.europe-west1.run.app/

**Cold starts:** like most serverless platforms, Cloud Run scales the
container down to zero after a period of no traffic. The first request
after such a gap has to spin the container back up, which can take several
seconds to load; subsequent requests are fast until the container is idled
down again. This is expected serverless behavior, not an application bug —
it could be avoided by setting a minimum instance count, at the cost of the
free tier.

To build and run the container locally:

```bash
docker build -t rag-georgia:latest .
docker run -p 8080:8080 -e GEMINI_API_KEY=your_key_here rag-georgia:latest
# then open http://localhost:8080
```

## Setup & usage (local, Ollama backend)

```bash
# 1. Install Ollama (https://ollama.com) and pull a model
ollama pull llama3.2

# 2. Install Python dependencies
pip install sentence-transformers chromadb llama-index \
    llama-index-embeddings-huggingface llama-index-llms-ollama \
    llama-index-vector-stores-chroma streamlit

# 3. Index the corpus (run once, or whenever data/ changes)
python ingest.py

# 4. Quick command-line test (defaults to English; add --lang=ru for Russian)
python rag_pipeline.py "Does an Armenian citizen need a visa to enter Georgia?"

# 5. Launch the chat UI
python -m streamlit run app.py
# then open http://localhost:8501
```

**Note (Windows):** if `streamlit` isn't recognized as a command, use
`python -m streamlit run app.py` instead — this avoids needing to edit PATH.

## Possible next steps

- Feed this system's Q&A pairs into the [llm-eval-harness](https://github.com/HectorAmnicus21/llm-eval-harness)
  test cases to get an automated quality score for RAG answers specifically
  (not just raw model answers), and track it over corpus/prompt changes.
- Add a relevance threshold so low-similarity sources are filtered out or
  flagged instead of always shown.
- Expand the corpus with real official documents (e.g. actual House of
  Justice registration pages) instead of hand-written summaries.
- Try a stronger local model (or a free-tier cloud model) as the generator
  to see whether the language-mixing issue goes away.