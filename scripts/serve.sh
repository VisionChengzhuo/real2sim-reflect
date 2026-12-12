#!/usr/bin/env bash
set -euo pipefail
: "${MODEL:?}" "${PORT:?}" "${MODEL_NAME:?}" "${CUDA_VISIBLE_DEVICES:?}"
[[ "$PORT" =~ ^[0-9]+$ && "$CUDA_VISIBLE_DEVICES" != *,* ]]
root="$(cd "$(dirname "$0")/.." && pwd -P)"
export PYTHONPATH="$root/scripts/inline${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 NCCL_SHM_DISABLE=1
exec python -m sglang.launch_server --host 127.0.0.1 --port "$PORT" \
  --model-path "$MODEL" --served-model-name "$MODEL_NAME" --load-format safetensors \
  --tp-size 1 --enable-multimodal --dtype bfloat16 --random-seed 0 \
  --mem-fraction-static "${MEM_FRACTION:-0.93}" --max-running-requests 4 \
  --max-total-tokens 16384 --context-length 12288 --chunked-prefill-size 1024 \
  --mm-processor-worker-num 1 --mm-feature-transport cpu --mm-attention-backend sdpa \
  --sampling-backend pytorch --attention-backend triton --mamba-backend triton \
  --disable-custom-all-reduce --disable-cuda-graph --disable-piecewise-cuda-graph \
  --disable-radix-cache --skip-server-warmup --log-level warning
