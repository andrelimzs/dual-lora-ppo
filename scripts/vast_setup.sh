#!/usr/bin/env bash
# Bootstrap dual-lora-ppo on a Vast.ai H100 instance.
# Keeps HF cache, pip cache, and venv on /workspace so the root overlay never fills up.
#
# Usage (on the Vast.ai box inside /workspace/dual-lora-ppo):
#   bash scripts/vast_setup.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_ROOT="${CACHE_ROOT:-/workspace/.cache}"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/.venv}"

mkdir -p "${CACHE_ROOT}/huggingface" "${CACHE_ROOT}/pip" "${CACHE_ROOT}/vllm"

export HF_HOME="${CACHE_ROOT}/huggingface"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
export VLLM_CACHE_ROOT="${CACHE_ROOT}/vllm"

echo "=== [1/5] GPU & Disk Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h / /workspace 2>/dev/null || df -h /

echo "=== [2/5] Creating Python venv (${VENV_DIR}) ==="
PYTHON_BIN="$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)"
echo "Using Python: $(${PYTHON_BIN} --version)"

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
pip install --upgrade pip wheel setuptools

echo "=== [3/5] Installing dual-lora-ppo + vLLM ==="
pip install -e "${REPO_DIR}[vllm,dev]"

echo "=== [4/5] Persisting cache & venv env vars to ~/.bashrc ==="
if ! grep -q "dual-lora-ppo Vast.ai env" ~/.bashrc 2>/dev/null; then
  cat >> ~/.bashrc <<EOF

# dual-lora-ppo Vast.ai env
export HF_HOME="${CACHE_ROOT}/huggingface"
export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
export VLLM_CACHE_ROOT="${CACHE_ROOT}/vllm"
export TOKENIZERS_PARALLELISM=false
EOF
fi

echo "=== [5/5] Running unit tests (verifiers + PyTorch PPO/GAE math) ==="
pytest -v "${REPO_DIR}/tests"

echo ""
echo "Setup complete! Next steps:"
echo "  source ${VENV_DIR}/bin/activate"
echo "  export WANDB_API_KEY=<your_key>   # optional (or pass --no-wandb)"
echo "  # 2-step smoke test:"
echo "  python3 scripts/train.py --config configs/countdown_grpo.yaml --max-steps 2 --no-wandb"
echo "  # Full GRPO baselines:"
echo "  python3 scripts/train.py --config configs/countdown_grpo.yaml"
echo "  python3 scripts/train.py --config configs/logic_rl_grpo.yaml"
