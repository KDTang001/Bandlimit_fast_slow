#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/home/user/Bandlimit_fast_slow"
VLLM_PY="/home/user/anaconda3/envs/vllm_srv/bin/python"
PORT="${VLLM_PORT:-8000}"
HOST="${VLLM_HOST:-127.0.0.1}"
MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-2048}"
GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-}"
SERVED_NAME="${VLLM_SERVED_NAME:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_DIR="${VLLM_MODEL_DIR:-${ROOT_DIR}/models/Qwen2.5-7B-Instruct}"
LOG_FILE="${ROOT_DIR}/results/vllm_server.log"
PID_FILE="${ROOT_DIR}/results/vllm_server.pid"

mkdir -p "${ROOT_DIR}/results"

# Check if already running and healthy
if curl -sf "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "[start_vllm] vLLM server already healthy on http://${HOST}:${PORT}"
    exit 0
fi

# Fallback to AWQ directory if primary bf16 dir does not exist
if [ ! -d "${MODEL_DIR}" ] && [ -d "${ROOT_DIR}/models/Qwen2.5-7B-Instruct-AWQ" ]; then
    MODEL_DIR="${ROOT_DIR}/models/Qwen2.5-7B-Instruct-AWQ"
fi

# Auto-select safe gpu-memory-utilization if not explicitly overridden
if [ -z "${GPU_MEM_UTIL}" ]; then
    if [[ "${MODEL_DIR}" == *AWQ* ]] || [[ "${MODEL_DIR}" == *awq* ]]; then
        GPU_MEM_UTIL="0.16"
    else
        GPU_MEM_UTIL="0.26"
    fi
fi

if [ ! -d "${MODEL_DIR}" ]; then
    echo "[start_vllm] ERROR: Model directory not found: ${MODEL_DIR}" >&2
    exit 1
fi

if [ ! -x "${VLLM_PY}" ]; then
    echo "[start_vllm] ERROR: vLLM Python not found: ${VLLM_PY}" >&2
    exit 1
fi

# Check free VRAM on GPU 0 to respect H100 co-tenants
FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
TOTAL_MIB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')
echo "[start_vllm] GPU 0 free VRAM: ${FREE_MIB} MiB / ${TOTAL_MIB} MiB"

# Ensure requested gpu-memory-utilization leaves >= 4 GiB headroom
REQ_MIB=$(python3 -c "print(int(${TOTAL_MIB} * float(${GPU_MEM_UTIL})))")
if [ "${FREE_MIB}" -lt $((REQ_MIB + 2048)) ]; then
    echo "[start_vllm] ERROR: Insufficient free VRAM (${FREE_MIB} MiB) for utilization=${GPU_MEM_UTIL} (~${REQ_MIB} MiB + 2 GiB headroom)" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
export HF_HUB_OFFLINE=1

# Ensure Triton JIT (used by xgrammar & torch.compile) can link -lcuda without root
VLLM_ENV_LIB="/home/user/anaconda3/envs/vllm_srv/lib"
if [ ! -e "${VLLM_ENV_LIB}/libcuda.so" ] && [ -e "/usr/lib/x86_64-linux-gnu/libcuda.so.1" ]; then
    ln -sf "/usr/lib/x86_64-linux-gnu/libcuda.so.1" "${VLLM_ENV_LIB}/libcuda.so"
fi
export LIBRARY_PATH="${VLLM_ENV_LIB}:/usr/local/cuda-12.4/lib64/stubs:${LIBRARY_PATH:-}"

echo "[start_vllm] Launching ${SERVED_NAME} from ${MODEL_DIR} on ${HOST}:${PORT} (gpu_mem_util=${GPU_MEM_UTIL}, max_model_len=${MAX_MODEL_LEN})"

nohup "${VLLM_PY}" -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_DIR}" \
    --served-model-name "${SERVED_NAME}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --dtype auto \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-seqs 32 \
    --enforce-eager \
    --disable-log-requests \
    > "${LOG_FILE}" 2>&1 < /dev/null &

SERVER_PID=$!
echo "${SERVER_PID}" > "${PID_FILE}"
echo "[start_vllm] Started PID=${SERVER_PID}, waiting for /v1/models..."

for i in $(seq 1 180); do
    if curl -sf "http://${HOST}:${PORT}/v1/models" >/dev/null 2>&1; then
        echo "[start_vllm] Server READY in ${i}s (PID=${SERVER_PID})"
        nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader
        exit 0
    fi
    if ! kill -0 "${SERVER_PID}" >/dev/null 2>&1; then
        echo "[start_vllm] ERROR: vLLM process exited prematurely. Last 40 lines of log:" >&2
        tail -n 40 "${LOG_FILE}" >&2 || true
        exit 1
    fi
    sleep 1
done

echo "[start_vllm] ERROR: Timed out waiting for vLLM server after 180s. Last 40 lines of log:" >&2
tail -n 40 "${LOG_FILE}" >&2 || true
exit 1
