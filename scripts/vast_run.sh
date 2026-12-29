#!/usr/bin/env bash
# Sync repo to a Vast.ai H100 instance, bootstrap, run a 2-step smoke test,
# and launch training inside a detached tmux session.
#
# Usage:
#   bash scripts/vast_run.sh <HOST> <PORT> [CONFIG_YAML]
#
# Examples:
#   WANDB_API_KEY=... bash scripts/vast_run.sh ssh5.vast.ai 12345 configs/countdown_grpo.yaml
#   WANDB_API_KEY=... bash scripts/vast_run.sh ssh5.vast.ai 12345 configs/logic_rl_grpo.yaml
#
# Optional env vars:
#   WANDB_API_KEY   Forwarded to remote session (if unset, passes --no-wandb)
#   HF_TOKEN        Optional HuggingFace token to avoid Hub rate limits
#   SKIP_SMOKE=1    Skip the 2-step dry run
#   RUN_BASE_EVAL=1 Run scripts/evaluate.py on base model before training (default: 1)
#   SESSION_NAME    Remote tmux session name (default: trl-run)

set -euo pipefail

HOST="${1:?Usage: bash scripts/vast_run.sh <HOST> <PORT> [CONFIG_YAML]}"
PORT="${2:?Usage: bash scripts/vast_run.sh <HOST> <PORT> [CONFIG_YAML]}"
CONFIG="${3:-configs/countdown_grpo.yaml}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_DIR="/workspace/dual-lora-ppo"
SESSION_NAME="${SESSION_NAME:-trl-run}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
RUN_BASE_EVAL="${RUN_BASE_EVAL:-1}"
SSH_OPTS=(-p "${PORT}" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30)

# Infer env name from config for base eval
if [[ "${CONFIG}" == *"logic_rl"* ]]; then
  EVAL_ENV="knights_and_knaves"
  EVAL_OUT="outputs/eval_kk_base.json"
else
  EVAL_ENV="countdown"
  EVAL_OUT="outputs/eval_countdown_base.json"
fi

WANDB_FLAG=""
if [[ -z "${WANDB_API_KEY:-}" ]]; then
  WANDB_FLAG="--no-wandb"
fi

echo "=== [1/4] Syncing ${REPO_DIR} -> root@${HOST}:${REMOTE_DIR} (port ${PORT}) ==="
rsync -avz --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude 'outputs' \
  --exclude 'checkpoints' \
  --exclude 'wandb' \
  --exclude '__pycache__' \
  -e "ssh -p ${PORT} -o StrictHostKeyChecking=accept-new" \
  "${REPO_DIR}/" "root@${HOST}:${REMOTE_DIR}/"

echo "=== [2/4] Bootstrapping Vast.ai environment & running tests ==="
ssh "${SSH_OPTS[@]}" "root@${HOST}" "cd ${REMOTE_DIR} && bash scripts/vast_setup.sh"

if [[ "${SKIP_SMOKE}" != "1" ]]; then
  echo "=== [3/4] Running 2-step smoke test (${CONFIG}) ==="
  ssh "${SSH_OPTS[@]}" "root@${HOST}" \
    "cd ${REMOTE_DIR} && source .venv/bin/activate && \
     HF_HOME=/workspace/.cache/huggingface \
     VLLM_CACHE_ROOT=/workspace/.cache/vllm \
     TOKENIZERS_PARALLELISM=false \
     HF_TOKEN='${HF_TOKEN:-}' \
     python3 scripts/train.py --config '${CONFIG}' --max-steps 2 --no-wandb"
else
  echo "=== [3/4] Skipping 2-step smoke test (SKIP_SMOKE=1) ==="
fi

echo "=== [4/4] Launching remote tmux session '${SESSION_NAME}' ==="
REMOTE_SCRIPT="${REMOTE_DIR}/run_remote_job.sh"
ssh "${SSH_OPTS[@]}" "root@${HOST}" "cat > ${REMOTE_SCRIPT} <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
cd ${REMOTE_DIR}
source .venv/bin/activate
export HF_HOME=/workspace/.cache/huggingface
export PIP_CACHE_DIR=/workspace/.cache/pip
export VLLM_CACHE_ROOT=/workspace/.cache/vllm
export TOKENIZERS_PARALLELISM=false
EOF
chmod +x ${REMOTE_SCRIPT}"

# Inject optional secrets safely without printing them to local stdout
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  printf 'export WANDB_API_KEY=%q\n' "${WANDB_API_KEY}" | ssh "${SSH_OPTS[@]}" "root@${HOST}" "cat >> ${REMOTE_SCRIPT}"
fi
if [[ -n "${HF_TOKEN:-}" ]]; then
  printf 'export HF_TOKEN=%q\n' "${HF_TOKEN}" | ssh "${SSH_OPTS[@]}" "root@${HOST}" "cat >> ${REMOTE_SCRIPT}"
fi

ssh "${SSH_OPTS[@]}" "root@${HOST}" "cat >> ${REMOTE_SCRIPT} <<'EOF'

if [[ '${RUN_BASE_EVAL}' == '1' && ! -f '${EVAL_OUT}' ]]; then
  echo '[vast_run] Evaluating base model on ${EVAL_ENV}...'
  python3 scripts/evaluate.py --env '${EVAL_ENV}' --save-json '${EVAL_OUT}'
fi

echo '[vast_run] Starting training: ${CONFIG}'
python3 scripts/train.py --config '${CONFIG}' ${WANDB_FLAG} 2>&1 | tee train.log
echo '[vast_run] Training finished!'
EOF"

ssh "${SSH_OPTS[@]}" "root@${HOST}" \
  "command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux); \
   tmux kill-session -t '${SESSION_NAME}' 2>/dev/null || true; \
   tmux new-session -d -s '${SESSION_NAME}' 'bash ${REMOTE_SCRIPT}; exec bash'"

echo ""
echo "Launched! Useful commands:"
echo "  Attach to logs:  ssh -p ${PORT} -t root@${HOST} 'tmux attach -t ${SESSION_NAME}'"
echo "  Tail train.log:  ssh -p ${PORT} root@${HOST} 'tail -f ${REMOTE_DIR}/train.log'"
echo "  Pull outputs:    rsync -avz -e 'ssh -p ${PORT}' root@${HOST}:${REMOTE_DIR}/outputs/ ./outputs/"
