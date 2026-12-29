#!/usr/bin/env bash
# Launch 2-GPU training: GPU 0 runs TRL vLLM server, GPU 1 runs Dual-LoRA PPO / GRPO trainer.
# Usage: bash scripts/launch_2gpu.sh configs/logic_rl_ppo.yaml [extra train.py args...]

set -euo pipefail

CONFIG="${1:?Usage: bash scripts/launch_2gpu.sh <config.yaml> [extra train.py args...]}"
shift

MODEL="${MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${VLLM_PORT:-8000}"

echo "[launch_2gpu] Starting trl vllm-serve on GPU 0 (model=${MODEL}, port=${PORT})..."
CUDA_VISIBLE_DEVICES=0 trl vllm-serve \
  --model "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --gpu-memory-utilization 0.85 \
  > vllm_server.log 2>&1 &
VLLM_PID=$!

cleanup() {
  echo "[launch_2gpu] Stopping vLLM server (PID ${VLLM_PID})..."
  kill "${VLLM_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "[launch_2gpu] Waiting for vLLM server on http://127.0.0.1:${PORT}/health/ ..."
for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:${PORT}/health/" >/dev/null 2>&1; then
    echo "[launch_2gpu] vLLM server is ready."
    break
  fi
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "[launch_2gpu] vLLM server exited early. Check vllm_server.log:"
    tail -n 40 vllm_server.log
    exit 1
  fi
  sleep 2
done

echo "[launch_2gpu] Starting training on GPU 1 with ${CONFIG}..."
CUDA_VISIBLE_DEVICES=1 python3 scripts/train.py \
  --config "${CONFIG}" \
  --vllm-mode server \
  --vllm-server-host 127.0.0.1 \
  --vllm-server-port "${PORT}" \
  "$@"
