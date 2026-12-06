#!/usr/bin/env bash
# End-to-end v11 alignment pipeline for AMD MI300X (192GB HBM3).
# Optional: start a local 70B judge server on port 8000 (vLLM) before running.
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-.venv_v11_rocm/bin/python}"
BASE_CKPT="${BASE_CKPT:-checkpoints/v10_sm_hq.safetensors}"
TOKENIZER="${TOKENIZER:-checkpoints/tokenizer_v10.json}"
JUDGE_URL="${JUDGE_URL:-http://127.0.0.1:8000/v1}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen2.5-72B-Instruct}"
N_PROMPTS="${N_PROMPTS:-4000}"
GRPO_STEPS="${GRPO_STEPS:-500}"

mkdir -p checkpoints/v11 data/v11 outputs/v11

if [ ! -f "$BASE_CKPT" ]; then
  echo "[v11] Base checkpoint missing; downloading v10_sm_hq.safetensors from Hugging Face..."
  "$PYTHON_BIN" scripts/download_weights.py --source hf --model v10_sm_hq
fi

# Auto-detect whether a local 70B vLLM judge server is listening on port 8000
JUDGE_ARGS=()
if curl -sf "${JUDGE_URL}/models" >/dev/null 2>&1; then
  echo "[v11] Detected live 70B judge at ${JUDGE_URL} (${JUDGE_MODEL})"
  JUDGE_ARGS=(--judge-base-url "$JUDGE_URL" --judge-model "$JUDGE_MODEL" --judge-workers 32)
else
  echo "[v11] No local 70B judge detected at ${JUDGE_URL}; using composite rule Reward only."
fi

echo "=== Step 1: Synthesize v11 preference pairs (${N_PROMPTS} prompts x 8 candidates) ==="
"$PYTHON_BIN" src/build_v11_pref_pairs.py \
  --ckpt "$BASE_CKPT" \
  --tokenizer "$TOKENIZER" \
  --n-prompts "$N_PROMPTS" \
  --k 8 \
  --enforce-inner-tone \
  --out data/v11/pref_pairs.jsonl \
  "${JUDGE_ARGS[@]}"

echo "=== Step 2: Online GRPO reinforcement learning (${GRPO_STEPS} steps) ==="
"$PYTHON_BIN" src/grpo_v11.py \
  --ckpt "$BASE_CKPT" \
  --tokenizer "$TOKENIZER" \
  --steps "$GRPO_STEPS" \
  --group-size 8 \
  --lr 1e-5 \
  --kl-beta 0.04 \
  --out checkpoints/v11/v11_sm_grpo.safetensors

echo "=== Step 3: Strict v10/v11 evaluation ==="
"$PYTHON_BIN" src/eval_v10_models.py \
  --ckpt checkpoints/v11/v11_sm_grpo.safetensors \
  --tokenizer "$TOKENIZER" \
  --mode rerank \
  --per_format 50 \
  --out outputs/v11/v11_sm_grpo_eval.json || true

echo "[ok] v11 MI300X pipeline complete -> checkpoints/v11/v11_sm_grpo.safetensors"
