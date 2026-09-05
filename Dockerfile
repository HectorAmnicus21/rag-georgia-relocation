# Dockerfile for the Georgia Relocation RAG Assistant
#
# Built for Google Cloud Run deployment: uses the Gemini backend (not Ollama --
# Cloud Run containers don't have enough memory/CPU budget to run a local LLM
# cost-effectively). The vector index is built once at image-build time by
# running ingest.py, so the container doesn't need to re-embed the corpus on
# every cold start.

FROM python:3.11-slim

WORKDIR /app

# System deps needed by chromadb / sentence-transformers wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install CPU-only PyTorch first -- otherwise sentence-transformers pulls in
# the full CUDA/GPU build of torch (multiple GB of unused nvidia_*/triton
# packages), which is pointless on Cloud Run (no GPU) and makes the build
# painfully slow.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# App code and corpus
COPY data/ ./data/
COPY ingest.py rag_pipeline.py app.py ./

# Build the vector index at image-build time (baked into the image, so the
# container starts fast and doesn't need write access to persist it).
RUN python ingest.py

# Force the cloud backend -- this image is meant for Cloud Run, where a local
# Ollama model isn't a realistic option.
ENV LLM_BACKEND=gemini

# Cloud Run injects $PORT and expects the app to listen on 0.0.0.0:$PORT.
# Streamlit doesn't read $PORT automatically, so it's passed explicitly below.
EXPOSE 8080
CMD streamlit run app.py \
    --server.port=${PORT:-8080} \
    --server.address=0.0.0.0 \
    --server.headless=true \
    --browser.gatherUsageStats=false