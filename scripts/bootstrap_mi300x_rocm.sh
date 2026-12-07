#!/usr/bin/env bash
# Bootstrap AMD Instinct MI300X (192GB HBM3, ROCm) environment for Pingshui-GPT v11.
set -euo pipefail

ROCM_INDEX="${ROCM_INDEX:-https://download.pytorch.org/whl/rocm6.2}"
VENV_DIR="${VENV_DIR:-.venv_v11_rocm}"

echo "[v11-rocm] Creating venv at $VENV_DIR"
python3 -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip

echo "[v11-rocm] Installing PyTorch for ROCm ($ROCM_INDEX)"
pip install --index-url "$ROCM_INDEX" torch
pip install "numpy>=1.24.0" "fastapi>=0.110.0" "uvicorn[standard]>=0.27.0" "pydantic>=2.0.0" "OpenCC>=1.1.9"

python - <<'EOF'
import torch
print("PyTorch:", torch.__version__)
print("ROCm/CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Device:", torch.cuda.get_device_name(0))
    mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"Total VRAM: {mem_gb:.1f} GB")
EOF

echo "[v11-rocm] Ready. Activate with: source $VENV_DIR/bin/activate"
