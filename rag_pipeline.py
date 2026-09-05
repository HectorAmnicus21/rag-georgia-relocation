"""
rag_pipeline.py

The core RAG logic: given a question, retrieve the most relevant chunks
from the Chroma vector store (built by ingest.py) and pass them as context
to an LLM to generate a grounded answer.

Supports two LLM backends, selected via the LLM_BACKEND environment
variable:
  - "ollama" (default) -- local model via Ollama. Used for local
    development; needs enough RAM to run the model.
  - "gemini" -- Google's free-tier Gemini API. Used for the cloud
    deployment (Cloud Run), where the container doesn't have enough
    memory to run a local model. Requires GEMINI_API_KEY to be set.

Can be run directly for a quick command-line test, or imported by app.py
(the Streamlit UI).

Usage:
    python rag_pipeline.py "your question" [--lang=en|ru]
    set LLM_BACKEND=gemini & set GEMINI_API_KEY=... & python rag_pipeline.py "..."
"""

import os
import sys

import chromadb
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "georgia_relocation"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL_NAME = "llama3.2"
GEMINI_MODEL_NAME = "models/gemini-3.6-flash"
TOP_K = 3  # how many chunks to retrieve per question

SYSTEM_PROMPTS = {
    "en": """You are an assistant answering questions about relocating and finding work in Georgia.
Answer ONLY based on the context provided below. If the context does not contain the answer,
honestly say you don't have that information in your sources, instead of making something up.
Answer in English, concisely and to the point.""",
    "ru": """Ты — помощник, отвечающий на вопросы о релокации и трудоустройстве в Грузии.
Отвечай ТОЛЬКО на основе предоставленного контекста ниже. Если в контексте нет ответа на вопрос,
честно скажи, что не располагаешь этой информацией в своих источниках, вместо того чтобы придумывать ответ.
Отвечай на русском языке, кратко и по существу.""",
}


def _build_llm():
    """Build the LLM based on LLM_BACKEND env var. Defaults to Ollama (local)."""
    backend = os.environ.get("LLM_BACKEND", "ollama").lower()

    if backend == "gemini":
        from llama_index.llms.gemini import Gemini

        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_BACKEND=gemini but GEMINI_API_KEY is not set. "
                "Get a free key at aistudio.google.com and set it as an env var."
            )
        print(f"Using Gemini backend ({GEMINI_MODEL_NAME})")
        return Gemini(model=GEMINI_MODEL_NAME, api_key=api_key)

    elif backend == "ollama":
        from llama_index.llms.ollama import Ollama

        print(f"Using Ollama backend ({OLLAMA_MODEL_NAME}, local)")
        # context_window/num_ctx capped explicitly -- without this, Ollama can try
        # to allocate a huge KV cache (llama3.2 supports up to 128k context) and
        # run out of memory on a normal machine. 4096 tokens is more than enough
        # for our short retrieved chunks + question.
        return Ollama(
            model=OLLAMA_MODEL_NAME,
            request_timeout=180.0,
            context_window=4096,
            additional_kwargs={"num_ctx": 4096},
        )

    else:
        raise ValueError(f"Unknown LLM_BACKEND '{backend}'. Use 'ollama' or 'gemini'.")


def load_index():
    """Load the embedding model, LLM, and the existing Chroma index (do this once)."""
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)
    Settings.llm = _build_llm()

    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)

    if chroma_collection.count() == 0:
        raise RuntimeError(
            f"Chroma collection '{COLLECTION_NAME}' is empty. Run ingest.py first."
        )

    vector_store_kwargs = {"chroma_collection": chroma_collection}
    from llama_index.vector_stores.chroma import ChromaVectorStore
    vector_store = ChromaVectorStore(**vector_store_kwargs)
    return VectorStoreIndex.from_vector_store(vector_store)


def get_query_engine(index, language: str = "en", top_k: int = TOP_K):
    """Build a query engine for a given language from an already-loaded index.

    Cheap to call repeatedly (e.g. once per language toggle) -- it does NOT
    reload the embedding model, LLM, or vector store.
    """
    if language not in SYSTEM_PROMPTS:
        raise ValueError(f"Unknown language '{language}'. Choose from: {list(SYSTEM_PROMPTS)}")

    return index.as_query_engine(
        similarity_top_k=top_k,
        system_prompt=SYSTEM_PROMPTS[language],
    )


def load_query_engine(language: str = "en", top_k: int = TOP_K):
    """Convenience one-shot helper: load the index AND build a query engine.

    Used by the CLI entry point below. The Streamlit app calls load_index()
    and get_query_engine() separately instead, so it can switch languages
    without reloading the model.
    """
    index = load_index()
    return get_query_engine(index, language=language, top_k=top_k)


def answer_question(question: str, query_engine=None) -> dict:
    """Run a question through the RAG pipeline and return the answer + sources."""
    if query_engine is None:
        query_engine = load_query_engine()

    response = query_engine.query(question)

    sources = [
        {
            "text": node.node.get_text()[:300],
            "file": node.node.metadata.get("file_name", "unknown"),
            "score": round(node.score, 3) if node.score is not None else None,
        }
        for node in response.source_nodes
    ]

    return {
        "question": question,
        "answer": str(response),
        "sources": sources,
    }


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--lang=")]
    lang_args = [a for a in sys.argv[1:] if a.startswith("--lang=")]
    language = lang_args[0].split("=", 1)[1] if lang_args else "en"

    if len(args) < 1:
        print('Usage: python rag_pipeline.py "your question here" [--lang=en|ru]')
        return

    question = args[0]
    print("Loading index and model...")
    query_engine = load_query_engine(language=language)

    print(f"\nQuestion: {question}")
    result = answer_question(question, query_engine)

    print(f"\nAnswer: {result['answer']}")
    print("\nSources used:")
    for i, src in enumerate(result["sources"], start=1):
        print(f"  [{i}] {src['file']} (score: {src['score']}) -- {src['text'][:120]}...")


if __name__ == "__main__":
    main()