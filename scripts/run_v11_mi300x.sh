#!/usr/bin/env bash
# End-to-end staged v11 pipeline for AMD Instinct MI300X (192GB HBM3, ROCm).
#
# Why staged?
#   Stage 0: Ensure full title pool & diction_ngram.json exist (no silent 40-title fallback).
#   Stage 1: GPU-exclusive batched candidate sampling (fast, zero vLLM VRAM contention).
#   Stage 2: Optional 32B/70B vLLM judging (or pure rule scoring) -> data/v11/pref_pairs.jsonl.
#   Stage 3: Million-scale/10k+ DPO training (SafeTensors, dropout disabled, [TONE]/[CIPAI] aware).
#   Stage 4: Multi-step Prompt-Batched GRPO (dropout disabled, anti-collapse penalty, Song Ci).
#   Stage 5: Strict v10/v11 side-by-side evaluation (v10_sm_hq vs v11_sm_dpo vs v11_sm_grpo).
#
# Run full pipeline without LLM judge:
#   bash scripts/run_v11_mi300x.sh
#
# Or run with a staged 32B/70B vLLM judge (recommended on 192GB MI300X):
#   STAGE=sample bash scripts/run_v11_mi300x.sh
#   # Start vLLM: vllm serve Qwen/Qwen3-32B --dtype bfloat16 --gpu-memory-utilization 0.85 --port 8000
#   STAGE=judge JUDGE_URL=http://127.0.0.1:8000/v1 JUDGE_MODEL=Qwen/Qwen3-32B bash scripts/run_v11_mi300x.sh
#   # Stop vLLM to reclaim full 192GB, then run DPO + GRPO + eval:
#   STAGE=train bash scripts/run_v11_mi300x.sh
set -euo pipefail

STAGE="${STAGE:-all}"
PYTHON_BIN="${PYTHON_BIN:-.venv_v11_rocm/bin/python}"
BASE_CKPT="${BASE_CKPT:-checkpoints/v10_sm_hq.safetensors}"
TOKENIZER="${TOKENIZER:-checkpoints/tokenizer_v10.json}"
JUDGE_URL="${JUDGE_URL:-}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3-32B}"
N_PROMPTS="${N_PROMPTS:-4000}"
DPO_ITERS="${DPO_ITERS:-2000}"
GRPO_STEPS="${GRPO_STEPS:-300}"

mkdir -p checkpoints/v11 data/v11 outputs/v11

ensure_assets() {
  if [ ! -f "$BASE_CKPT" ]; then
    echo "[v11] Downloading base champion checkpoint v10_sm_hq.safetensors..."
    "$PYTHON_BIN" scripts/download_weights.py --source hf --model v10_sm_hq
  fi
  if [ ! -f "data/v10/poems.jsonl" ]; then
    echo "[v11] Building 320k poetry corpus for full title pool & OOD bigram table..."
    "$PYTHON_BIN" src/prepare_data_v10.py
  fi
  if [ ! -f "data/v10/diction_ngram.json" ]; then
    echo "[v11] Building diction_ngram.json from data/v10/poems.jsonl..."
    "$PYTHON_BIN" src/build_diction_ngram.py --poems data/v10/poems.jsonl
  fi
}

run_sample() {
  ensure_assets
  echo "=== Stage 1: Batched candidate sampling (${N_PROMPTS} prompts x 8 candidates, 15% Song Ci) ==="
  "$PYTHON_BIN" src/build_v11_pref_pairs.py sample \
    --ckpt "$BASE_CKPT" \
    --tokenizer "$TOKENIZER" \
    --n-prompts "$N_PROMPTS" \
    --k-free 6 \
    --k-constrained 2 \
    --ci-ratio 0.15 \
    --enforce-inner-tone \
    --out data/v11/candidates.jsonl
}

run_judge() {
  echo "=== Stage 2: Scoring candidates & building preference pairs ==="
  JUDGE_ARGS=()
  if [ -n "$JUDGE_URL" ] && curl -sf "${JUDGE_URL}/models" >/dev/null 2>&1; then
    echo "[v11] Using live LLM judge at ${JUDGE_URL} (${JUDGE_MODEL})"
    JUDGE_ARGS=(--judge-base-url "$JUDGE_URL" --judge-model "$JUDGE_MODEL" --judge-workers 32)
  else
    echo "[v11] No live LLM judge configured; scoring with composite rule Reward."
  fi
  "$PYTHON_BIN" src/build_v11_pref_pairs.py judge \
    --candidates data/v11/candidates.jsonl \
    --out data/v11/pref_pairs.jsonl \
    --min-margin 0.08 \
    --max-pairs-per-prompt 3 \
    "${JUDGE_ARGS[@]}"
}

run_train() {
  ensure_assets
  echo "=== Stage 3: Large-scale DPO alignment (${DPO_ITERS} iters, bf16, dropout off) ==="
  "$PYTHON_BIN" src/dpo_v10.py train \
    --ckpt "$BASE_CKPT" \
    --tokenizer "$TOKENIZER" \
    --pairs data/v11/pref_pairs.jsonl \
    --max_iters "$DPO_ITERS" \
    --batch_size 16 \
    --lr 2e-6 \
    --beta 0.1 \
    --bf16 \
    --out checkpoints/v11/v11_sm_dpo.safetensors

  echo "=== Stage 4: Multi-step Prompt-Batched GRPO (${GRPO_STEPS} steps, 8 prompts x G=8, mu=2) ==="
  "$PYTHON_BIN" src/grpo_v11.py \
    --ckpt checkpoints/v11/v11_sm_dpo.safetensors \
    --tokenizer "$TOKENIZER" \
    --steps "$GRPO_STEPS" \
    --prompts-per-step 8 \
    --group-size 8 \
    --ppo-epochs 2 \
    --ci-ratio 0.15 \
    --lr 1e-5 \
    --kl-beta 0.04 \
    --bf16 \
    --out checkpoints/v11/v11_sm_grpo.safetensors

  echo "=== Stage 5: Side-by-side strict evaluation (v10_sm_hq vs v11_sm_dpo vs v11_sm_grpo) ==="
  "$PYTHON_BIN" src/eval_v10_models.py \
    --ckpt "$BASE_CKPT" \
    --ckpt checkpoints/v11/v11_sm_dpo.safetensors \
    --ckpt checkpoints/v11/v11_sm_grpo.safetensors \
    --tokenizer "$TOKENIZER" \
    --mode baseline \
    --per_format 50 \
    --out outputs/v11/v11_baseline_compare.json

  "$PYTHON_BIN" src/eval_v10_models.py \
    --ckpt checkpoints/v11/v11_sm_grpo.safetensors \
    --tokenizer "$TOKENIZER" \
    --mode rerank \
    --per_format 50 \
    --out outputs/v11/v11_grpo_rerank.json
}

case "$STAGE" in
  sample) run_sample ;;
  judge)  run_judge ;;
  train)  run_train ;;
  all)
    run_sample
    run_judge
    run_train
    ;;
  *)
    echo "Unknown STAGE=$STAGE (expected: all | sample | judge | train)" >&2
    exit 1
    ;;
esac

echo "[ok] v11 stage=$STAGE complete."
