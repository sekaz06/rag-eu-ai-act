# Demo image: Streamlit app + corpus + embedding model, ready to run without any download.
#   docker build -t rag-eu-ai-act .
#   docker run -p 8501:8501 -e LLM_BASE_URL=... -e LLM_API_KEY=... -e LLM_MODEL=... rag-eu-ai-act
# Without a reachable LLM the app starts in retrieval-only mode.
FROM python:3.11-slim

ARG EMBEDDING_MODEL=BAAI/bge-m3
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    TOKENIZERS_PARALLELISM=false \
    PIP_NO_CACHE_DIR=1

# Hugging Face Spaces run containers as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

# CPU-only PyTorch keeps the image small (no CUDA libraries).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY --chown=user pyproject.toml README.md ./
COPY --chown=user src ./src
RUN pip install ".[dense,app]"

COPY --chown=user app ./app
COPY --chown=user data/processed ./data/processed
RUN chown -R user:user /home/user
USER user

# Download the embedding model and embed the corpus at build time, so the app starts instantly.
RUN python -c "from ragbench.pipeline import RAGPipeline; RAGPipeline('dense')"

# Default: a local Ollama on the host. Override with any OpenAI-compatible endpoint.
ENV LLM_BASE_URL=http://host.docker.internal:11434/v1
EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
