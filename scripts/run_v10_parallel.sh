#!/usr/bin/env bash
set -uo pipefail

# v10 并行训练编排（RTX Pro 6000 96GB 吃满卡）。
# 分两组按显存特性调度：
#   轻量组 v10_s（~22GB/job）：受控并发 LIGHT_PARALLEL 路，吃满 SM；
#   重型组 v10_m/l/xl（~68/74/87GB/job）：单路串行（单 job 已吃 2/3~9/10 卡）。
# 每 job 独立 checkpoint/日志。重型组开 grad_checkpoint（由 train 脚本按 variant 自动判定）。
#
# 用法（远端 GPU）：
#   bash scripts/run_v10_parallel.sh
# 环境变量：
#   PYTHON_BIN      默认 .venv_v10/bin/python
#   SEED            默认 2026
#   LIGHT_PARALLEL  默认 4（v10_s 并发路数）
#   AUX             默认 "--aux_loss"
#   LIGHT_VARIANTS  默认 "v10_s"
#   HEAVY_VARIANTS  默认 "v10_m v10_l v10_xl"
#   CV_FOLDS        默认 "0 1 2"
#   FINALISTS       默认 "v10_m"（补 3,4 + final）

PYTHON_BIN="${PYTHON_BIN:-.venv_v10/bin/python}"
SEED="${SEED:-2026}"
LIGHT_PARALLEL="${LIGHT_PARALLEL:-4}"
AUX="${AUX:---aux_loss}"
LIGHT_VARIANTS="${LIGHT_VARIANTS:-v10_s}"
HEAVY_VARIANTS="${HEAVY_VARIANTS:-v10_m v10_l v10_xl}"
CV_FOLDS="${CV_FOLDS:-0 1 2}"
FINALISTS="${FINALISTS:-v10_m}"
OMP_THREADS="${OMP_THREADS:-8}"

cd "$(dirname "$0")/.."
mkdir -p checkpoints/v10 outputs/v10/logs outputs/v10/samples outputs/v10/configs outputs/v10/curves
LOGROOT="outputs/v10/logs"
MASTER_LOG="${LOGROOT}/run_v10_parallel.console.log"
log() { echo "[v10p $(date +%H:%M:%S)] $*" | tee -a "${MASTER_LOG}"; }

if [ ! -f data/v10/tokenizer_v10.json ]; then
  log "data/v10 未就绪：先 python src/prepare_data_v10.py（或同步本机 data/v10）"
  exit 1
fi

log "==== v10 parallel start $(date -Is) | light_parallel=${LIGHT_PARALLEL} seed=${SEED} aux=${AUX} ===="
"${PYTHON_BIN}" -c "import torch; print('[v10p] torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" | tee -a "${MASTER_LOG}"

run_one() {
  local variant="$1" fold="$2"
  local name
  if [ "${fold}" = "final" ]; then name="${variant}_final"; else name="${variant}_fold${fold}"; fi
  log ">>> ${name} start"
  OMP_NUM_THREADS="${OMP_THREADS}" "${PYTHON_BIN}" -u src/train_5090_v10.py \
    --variant "${variant}" --fold "${fold}" --seed "${SEED}" ${AUX} --resume --sample \
    > "${LOGROOT}/${name}.console.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then log "<<< ${name} done"; else log "!!! ${name} FAILED rc=${rc} (见 ${name}.console.log)"; fi
}

# ---- 轻量组：受控并发 ----
running=0
for v in ${LIGHT_VARIANTS}; do
  for f in ${CV_FOLDS}; do
    run_one "$v" "$f" &
    running=$((running+1))
    if [ "${running}" -ge "${LIGHT_PARALLEL}" ]; then
      wait -n 2>/dev/null || wait
      running=$((running-1))
    fi
  done
done
wait
log "轻量组完成"

# ---- 重型组：单路串行（单 job 已吃大部分显存）----
for v in ${HEAVY_VARIANTS}; do
  for f in ${CV_FOLDS}; do
    run_one "$v" "$f"
  done
done

# ---- finalists 补满 5 折 + final ----
for v in ${FINALISTS}; do
  for f in 3 4 final; do
    run_one "$v" "$f"
  done
done

log "==== v10 parallel finished $(date -Is) ===="
log "checkpoints:"; ls -1 checkpoints/v10/*.pt 2>/dev/null | tee -a "${MASTER_LOG}"
log "下一步：finetune_v10_hq → dpo_v10 → eval_v10_models（见 V10_PROGRESS.md 操作手册）"
