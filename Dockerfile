FROM python:3.11-slim
WORKDIR /app
COPY requirements-render.txt ./
RUN pip install --no-cache-dir -r requirements-render.txt
COPY . ./

ENV AETHER_ENV=production \
    AETHER_HOST=0.0.0.0 \
    AETHER_MODEL_KEY=SmolLM2-360M-Instruct \
    AETHER_MODEL_NAME=HuggingFaceTB/SmolLM2-360M-Instruct \
    AETHER_GGUF_PATH=/app/checkpoints/model.gguf \
    AETHER_CTX_LEN=1024 \
    AETHER_CTX_BUDGET=640 \
    AETHER_N_BATCH=64 \
    AETHER_N_THREADS=1 \
    AETHER_MAX_CONCURRENCY=1 \
    AETHER_EAGER_LOAD=0 \
    AETHER_LAZY_RAG=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1

# Model is downloaded and checksum-verified once, at build time
RUN python scripts/download_model.py --model SmolLM2-360M-Instruct \
    && useradd -m -u 1000 aether && mkdir -p data && chown -R aether:aether data
USER aether
EXPOSE 5002
CMD ["python", "serving/server.py"]
