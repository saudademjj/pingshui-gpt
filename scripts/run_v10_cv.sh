#!/usr/bin/env bash
set -euo pipefail

# v10 训练编排（主线 H 容量梯度 + A 格律辅助损失）：
#   多容量候选 (v10_s/m/l) × 交叉验证折 + 前名补满 + final 重训。
#   全程开启格律辅助损失（--aux_loss），保留无辅助损失对照可单独跑。
#
# 前置：先在本机/远端跑数据扩容
#   python src/prepare_data_v10.py              # 全唐诗+宋诗+宋词 → data/v10
#   python src/build_diction_ngram.py --poems data/v10/poems.jsonl  # 雅词表（用扩容后语料）
#
# 用法（远端 GPU）：
#   bash scripts/run_v10_cv.sh
# 环境变量：
#   PYTHON_BIN  默认 python3
#   SEED        默认 2026
#   VARIANTS    默认 "v10_s v10_m v10_l"
#   CV_FOLDS    默认 "0 1 2"
#   FINALISTS   默认 "v10_m v10_s"
#   AUX         默认 "--aux_loss"（设为空字符串可关掉辅助损失做对照）

PYTHON_BIN="${PYTHON_BIN:-python3}"
SEED="${SEED:-2026}"
VARIANTS="${VARIANTS:-v10_s v10_m v10_l v10_xl}"
CV_FOLDS="${CV_FOLDS:-0 1 2}"
FINALISTS="${FINALISTS:-v10_m v10_s}"
AUX="${AUX:---aux_loss}"

cd "$(dirname "$0")/.."
mkdir -p checkpoints/v10 outputs/v10/logs outputs/v10/samples outputs/v10/configs outputs/v10/curves

LOGROOT="outputs/v10/logs"
MASTER_LOG="${LOGROOT}/run_v10_cv.console.log"
log() { echo "[v10] $*" | tee -a "${MASTER_LOG}"; }

if [ ! -f data/v10/tokenizer_v10.json ]; then
  log "data/v10 未就绪，先运行：python src/prepare_data_v10.py（或 --from_v9 离线兜底）"
  exit 1
fi

log "==== v10 training queue started at $(date -Is) ===="
log "python=${PYTHON_BIN} seed=${SEED} aux=${AUX}"
log "variants=${VARIANTS} cv_folds=${CV_FOLDS} finalists=${FINALISTS}"
"${PYTHON_BIN}" -c "import torch; print('[v10] torch', torch.__version__, 'cuda', torch.cuda.is_available())" | tee -a "${MASTER_LOG}"

run_one() {
  local variant="$1" fold="$2"
  local name
  if [ "${fold}" = "final" ]; then name="${variant}_final"; else name="${variant}_fold${fold}"; fi
  log ">>> ${name} started at $(date -Is)"
  "${PYTHON_BIN}" -u src/train_5090_v10.py \
    --variant "${variant}" --fold "${fold}" --seed "${SEED}" ${AUX} --resume --sample \
    2>&1 | tee "${LOGROOT}/${name}.console.log"
  log "<<< ${name} finished at $(date -Is)"
}

for variant in ${VARIANTS}; do
  for fold in ${CV_FOLDS}; do
    run_one "${variant}" "${fold}"
  done
done

for variant in ${FINALISTS}; do
  for fold in 3 4; do
    run_one "${variant}" "${fold}"
  done
  run_one "${variant}" "final"
done

log "==== v10 training queue finished at $(date -Is) ===="
log "下一步：课程微调 + DPO + 评测"
log "  python src/finetune_v10_hq.py --ckpt checkpoints/v10/v10_m_final.pt"
log "  python src/dpo_v10.py build-pairs --ckpt checkpoints/v10/v10_m_hq.pt"
log "  python src/dpo_v10.py train --ckpt checkpoints/v10/v10_m_hq.pt"
log "  python src/eval_v10_models.py --ckpt checkpoints/v10/v10_m_dpo.pt --mode rerank --per_format 100"
