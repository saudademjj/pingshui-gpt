#!/usr/bin/env bash
set -euo pipefail

# Bootstrap a CUDA PyTorch env for v10 on a fresh remote GPU machine.
# 用法: bash scripts/bootstrap_v10_remote.sh
# 默认 cu124；若新卡(Blackwell sm_120)不识别，改 TORCH_INDEX_URL=cu128/nightly。

cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv_v10}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "[error] Python not found: ${PYTHON_BIN}" >&2; exit 1
fi
[ -d "${VENV_DIR}" ] || "${PYTHON_BIN}" -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip wheel setuptools
python -m pip install -r requirements.txt
python -m pip install --index-url "${TORCH_INDEX_URL}" torch

python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))
    free, total = torch.cuda.mem_get_info()
    print(f"vram_total_GB {total/1e9:.1f}")
PY

echo "[ok] bootstrap complete: ${VENV_DIR}/bin/python"
echo "[next] 数据扩容（联网，一次性）："
echo "  python src/prepare_data_v10.py                 # 全唐诗+宋诗+宋词 → data/v10"
echo "  python src/build_diction_ngram.py --poems data/v10/poems.jsonl  # 雅词表用扩容语料重建"
echo "[next] 训练 + 微调 + 对齐 + 评测："
echo "  bash scripts/run_v10_cv.sh"
