#!/usr/bin/env bash
# All optimization, distributed training and checkpointing are owned by ms-swift.
set -euo pipefail
umask 077
root="$(cd "$(dirname "$0")/.." && pwd -P)"
: "${MODEL:?Set MODEL to the base model or a released S1 checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to a verified ms-swift JSONL}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a new run directory}"
: "${NPROC_PER_NODE:?Set the number of devices assigned to this process}"
case "${STAGE:-1}" in
  1) lr=1e-5; batch=32; epochs=2; length=8192; template=reflect_qwen; extra=() ;;
  2) lr=5e-6; batch=64; epochs=1.5; length=12288; template=reflect_qwen_s2
     extra=(--is_binary_loss_scale false) ;;
  *) echo "STAGE must be 1 or 2" >&2; exit 2;;
esac
[[ -s "$MODEL/config.json" && -s "$MODEL/model.safetensors.index.json" && -s "$TRAIN_FILE" ]]
[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ && ${NNODES:-1} =~ ^[1-9][0-9]*$ ]]
world=$((NPROC_PER_NODE * ${NNODES:-1}))
(( batch % world == 0 )) || { echo "Global batch must be divisible by world size" >&2; exit 2; }
if (( ${NNODES:-1} > 1 )); then
  : "${MASTER_ADDR:?}" "${MASTER_PORT:?}" "${NODE_RANK:?}"
fi
case "$(realpath -m "$OUTPUT_DIR")/" in /dev/shm/*) exit 2;; esac
[[ ! -e "$OUTPUT_DIR" ]] || { echo "Use a fresh run directory" >&2; exit 2; }
export NPROC_PER_NODE NCCL_SHM_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" TOKENIZERS_PARALLELISM=false
export IMAGE_MAX_TOKEN_NUM=256
case "${1:-}" in
  --print-command) print_only=1 ;;
  '') print_only=0 ;;
  *) echo "Use --print-command for an offline argument check" >&2; exit 2 ;;
esac
if [[ "${STAGE:-1}" = 2 && "$print_only" = 0 ]]; then
  : "${BASELINE_REPORT:?}" "${BASELINE_NAME:?}"
  "${SWIFT_PYTHON:-python}" -m real2sim_reflect.promotion --stage 2 \
    --baseline "$BASELINE_REPORT" --model "$BASELINE_NAME"
fi
if [[ -n "${MAX_STEPS:-}" ]]; then
  [[ "$MAX_STEPS" =~ ^[1-9][0-9]*$ ]]
  extra+=(--max_steps "$MAX_STEPS")
fi
if [[ -n "${RESUME_FROM:-}" ]]; then
  [[ -s "$RESUME_FROM/trainer_state.json" && -s "$RESUME_FROM/latest" ]]
  extra+=(--resume_from_checkpoint "$RESUME_FROM")
fi
save_limit=${SAVE_TOTAL_LIMIT:-2}
[[ "$save_limit" =~ ^[1-9][0-9]*$ ]] || { echo "SAVE_TOTAL_LIMIT must be a positive integer" >&2; exit 2; }
if [[ -n "${SAVE_STEPS:-}" ]]; then
  [[ "$SAVE_STEPS" =~ ^[1-9][0-9]*$ ]]
  extra+=(--save_strategy steps --save_steps "$SAVE_STEPS")
else
  extra+=(--save_strategy epoch)
fi
if [[ -n "${SWIFT_PYTHON:-}" ]]; then
  cli=("$SWIFT_PYTHON" -m swift.cli.main)
else
  cli=(swift)
fi
args=(sft \
  --model "$MODEL" --model_type qwen3_5 --dataset "$TRAIN_FILE" --output_dir "$OUTPUT_DIR" \
  --external_plugins "$root/src/real2sim_reflect/swift_plugin.py" --template "$template" \
  --tuner_type full --freeze_vit true --freeze_aligner false --freeze_llm false \
  --deepspeed "${ZERO_CONFIG:-$root/configs/zero3.json}" --torch_dtype bfloat16 --bf16 true \
  --check_model false --attn_impl "${ATTN_IMPL:-sdpa}" --gradient_checkpointing true \
  --per_device_train_batch_size 1 --gradient_accumulation_steps "$((batch / world))" \
  --num_train_epochs "${EPOCHS:-$epochs}" --learning_rate "$lr" --lr_scheduler_type cosine \
  --warmup_ratio 0.05 --weight_decay 0.01 --max_grad_norm 1.0 \
  --optim adamw_torch_fused --max_length "$length" --truncation_strategy delete --strict true \
  --loss_scale last_round --enable_thinking false --preserve_thinking false \
  --packing false --dataloader_num_workers 0 --dataset_num_proc 1 --split_dataset_ratio 0 \
  --seed 0 --data_seed 0 --logging_steps 1 --eval_strategy no --save_only_model false \
  --save_total_limit "$save_limit" --add_version false --report_to none "${extra[@]}")
if ((print_only)); then
  printf '%q ' "${cli[@]}" "${args[@]}"
  printf '\n'
  exit 0
fi
exec "${cli[@]}" "${args[@]}"
