"""
ingest.py

Reads all .txt files from data/, splits them into chunks, embeds each chunk
using a local sentence-transformers model, and stores everything in a local
Chroma vector database (persisted to disk in ./chroma_db).

Run this once whenever the corpus in data/ changes. rag_pipeline.py then
queries the resulting Chroma store at answer time.

Usage:
    python ingest.py
"""

import os

import chromadb
from llama_index.core import SimpleDirectoryReader, VectorStoreIndex, StorageContext, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

DATA_DIR = "data"
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "georgia_relocation"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    if not os.path.isdir(DATA_DIR) or not os.listdir(DATA_DIR):
        print(f"ERROR: '{DATA_DIR}/' is empty or missing. Add your .txt source files there first.")
        return

    print(f"Loading documents from '{DATA_DIR}/'...")
    documents = SimpleDirectoryReader(DATA_DIR).load_data()
    print(f"Loaded {len(documents)} document(s).")

    # Local embedding model -- runs on CPU, no API key, no cost.
    print(f"Loading embedding model '{EMBED_MODEL_NAME}' (first run downloads it, ~90MB)...")
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL_NAME)

    # Split documents into chunks (~512 tokens with overlap) before embedding.
    Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

    # Set up a persistent local Chroma collection.
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    print("Embedding and indexing chunks into Chroma...")
    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
    )

    print(f"\nDone. Indexed into Chroma collection '{COLLECTION_NAME}' at '{PERSIST_DIR}/'.")
    print(f"Total chunks in collection: {chroma_collection.count()}")


if __name__ == "__main__":
    main()