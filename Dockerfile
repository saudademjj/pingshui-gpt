FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MODEL_CKPT=/app/checkpoints/v11_sm_grpo.safetensors \
    TOKENIZER_PATH=/app/checkpoints/tokenizer_v10.json \
    PINGSHUI_PATH=/app/data/v9/pingshui_table.json \
    POEM_DB_PATH=/tmp/poems.db \
    PORT=7860

WORKDIR /app

# Lightweight CPU-only PyTorch + FastAPI stack
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install --no-cache-dir "fastapi>=0.110.0" "uvicorn[standard]>=0.27.0" "pydantic>=2.0.0"

# Copy runtime code, web UI, tokenizer, and static Pingshui rhyme table
COPY src/ /app/src/
COPY web/ /app/web/
COPY scripts/download_weights.py /app/scripts/download_weights.py
COPY checkpoints/tokenizer_v10.json /app/checkpoints/tokenizer_v10.json
COPY data/v9/pingshui_table.json /app/data/v9/pingshui_table.json

# Pre-fetch the 29.4M v11_sm_grpo checkpoint from Hugging Face Hub for instant startup
RUN python /app/scripts/download_weights.py --source hf --model v11_sm_grpo --out-dir /app/checkpoints

# Run as non-root user (UID 1000, required by Hugging Face Spaces)
RUN useradd -m -u 1000 user \
 && chown -R 1000:1000 /app
USER 1000

EXPOSE 7860

CMD ["sh", "-c", "uvicorn server:app --app-dir /app/src --host 0.0.0.0 --port ${PORT}"]
