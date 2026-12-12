FROM python:3.11-slim

# Choose checkpoint at build time: v11_sm_grpo (29.4M, 115 MB, default), v20_apex_frontier (132.5M BF16, 274 MB), or v20_ultra_gspo_r1 (185.1M FP32, 715 MB)
ARG MODEL=v11_sm_grpo
ARG MODEL_FILE=v11_sm_grpo.safetensors

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MODEL_CKPT=/app/checkpoints/${MODEL_FILE} \
    TOKENIZER_PATH=/app/checkpoints/tokenizer_v10.json \
    PINGSHUI_PATH=/app/data/v9/pingshui_table.json \
    POEM_DB_PATH=/tmp/poems.db \
    PORT=7860

WORKDIR /app

# Lightweight CPU-only PyTorch + FastAPI stack
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir "numpy>=1.24.0" "fastapi>=0.110.0" "uvicorn[standard]>=0.27.0" "pydantic>=2.0.0"

# Copy license/notices, runtime code, web UI, tokenizer, and static Pingshui / synonym tables
COPY LICENSE THIRD_PARTY_NOTICES.md /app/
COPY src/ /app/src/
COPY web/ /app/web/
COPY scripts/download_weights.py /app/scripts/download_weights.py
COPY checkpoints/tokenizer_v10.json /app/checkpoints/tokenizer_v10.json
COPY data/v9/pingshui_table.json /app/data/v9/pingshui_table.json
COPY data/v10/synonym_fields.json /app/data/v10/synonym_fields.json

# Pre-fetch SafeTensors checkpoint from Hugging Face Hub for instant startup
RUN python /app/scripts/download_weights.py --source hf --model "${MODEL}" --out-dir /app/checkpoints

# Run as non-root user (UID 1000, required by Hugging Face Spaces)
RUN useradd -m -u 1000 user \
 && chown -R 1000:1000 /app
USER 1000

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/api/health')"

CMD ["sh", "-c", "uvicorn server:app --app-dir /app/src --host 0.0.0.0 --port ${PORT}"]
