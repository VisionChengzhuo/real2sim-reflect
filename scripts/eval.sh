#!/usr/bin/env bash
# One client shard. Activate the matching Python environment for each panel.
set -euo pipefail
umask 077
: "${MODEL_NAME:?}" "${ROSTERS:?}" "${RESULT_DIR:?}"
root="$(cd "$(dirname "$0")/.." && pwd -P)"
panel=${1:?regular, dynamic, plus or clevr}
shard=${2:?index of a frozen shard}
[[ "$MODEL_NAME" =~ ^[a-zA-Z0-9_-]+$ && "$shard" =~ ^[0-9]+$ ]]
[[ "$(realpath -m "$RESULT_DIR")/" != /dev/shm/* ]]
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
case "$panel" in
  regular|dynamic|plus|pool)
    : "${PEAR_ROOT:?}"
    export PYTHONPATH="$PYTHONPATH:$PEAR_ROOT"
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_PLATFORM=device GALLIUM_DRIVER=llvmpipe
    export LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
    args=(-m real2sim_reflect.embodied --panel "$panel" --workers "${SIM_WORKERS:-4}")
    if [[ "${REUSE_FRAMES:-0}" == 1 ]]; then args+=(--reuse-frames); fi
    if [[ "${SEQUENTIAL_SCENE:-0}" == 1 ]]; then args+=(--sequential); fi
    ;;
  clevr) args=(-m real2sim_reflect.vqa) ;;
  *) echo 'Unknown panel' >&2; exit 2 ;;
esac
case "${3:-}" in
  --preflight) args+=(--preflight) ;;
  '') args+=(--port "${PORT:?}") ;;
  *) exit 2 ;;
esac
exec python "${args[@]}" --model "$MODEL_NAME" --roster "$ROSTERS/$panel.jsonl" \
  --shard "$shard" --output "$RESULT_DIR/$panel/$MODEL_NAME/part$shard"
