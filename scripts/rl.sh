#!/usr/bin/env bash
# PEAR provides the actor, reference policy, sampler, simulator manager and GRPO update.
set -euo pipefail
umask 077
: "${PEAR_ROOT:?}" "${MODEL:?}" "${RL_EPISODES:?}" "${OUTPUT_DIR:?}"
root="$(cd "$(dirname "$0")/.." && pwd -P)"
pear="$(realpath -e "$PEAR_ROOT")"
episodes="$(realpath -e "$RL_EPISODES")"
model="$(realpath -e "$MODEL")"
out="$(realpath -m "$OUTPUT_DIR")"
[[ -f "$episodes/train.json" && -f "$episodes/development.json" && -f "$model/config.json" ]]
[[ "$out/" != /dev/shm/* ]]
export PEAR_LOG_DIR="$out/sim"
export PYTHONPATH="$root/src:$pear:$pear/3rdparty/verl/src${PYTHONPATH:+:$PYTHONPATH}"
modules=pear.rollout.server,real2sim_reflect.rl
case "${1:---config}" in
  --config)
    export CUDA_VISIBLE_DEVICES=''
    control=(--cfg job)
    ;;
  --train)
    : "${BASELINE_REPORT:?}" "${BASELINE_NAME:?}" "${STUDENT_REPORT:?}" "${STUDENT_NAME:?}"
    : "${REFLECTION_REVIEWS:?}" "${REVIEWS_SHA:?}" "${EPISODES_SHA:?}"
    : "${RAY_ADDRESS:?}" "${LIBERO_CONFIG_PATH:?}" "${LIBERO_PYTHON:?}" "${LIBERO_MESA_DIR:?}"
    [[ ! -e "$out" && -s "$model/model.safetensors.index.json" ]]
    python -m real2sim_reflect.promotion --stage 3 --baseline "$BASELINE_REPORT" --model "$BASELINE_NAME" \
      --candidate "$STUDENT_REPORT" --student "$STUDENT_NAME" \
      --reviews "$REFLECTION_REVIEWS" --reviews-sha "$REVIEWS_SHA" \
      --episodes "$episodes" --episodes-sha "$EPISODES_SHA"
    export VERL_USE_EXTERNAL_MODULES="$modules"
    control=()
    ;;
  *) echo 'Use --config or --train' >&2; exit 2 ;;
esac
cd "$pear"
env_key=+ray_kwargs.ray_init.runtime_env.env_vars
batch=${RL_BATCH:-32}
devices=${GPUS_PER_NODE:-8}
steps=${RL_STEPS:-50}
[[ "$batch" =~ ^[1-9][0-9]*$ && "$devices" =~ ^[1-9][0-9]*$ && "$steps" =~ ^[1-9][0-9]*$ ]]
exec python -m pear.trainer.main "${control[@]}" \
  +qwen3_5=config "run_dir=$out" "hydra.run.dir=$out/hydra" \
  "data.train_files=[$episodes/train.json]" "data.val_files=[$episodes/development.json]" \
  data.max_prompt_length=4096 data.max_response_length=28672 "data.train_batch_size=$batch" \
  +data.apply_chat_template_kwargs.enable_thinking=false \
  "actor_rollout_ref.model.path=$model" +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  "actor_rollout_ref.actor.ppo_mini_batch_size=$batch" \
  actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.fsdp_config.use_gpu_backend=false \
  "actor_rollout_ref.actor.fsdp_config.fsdp_size=$devices" \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768 \
  actor_rollout_ref.rollout.n=8 "actor_rollout_ref.rollout.nnodes=${ROLLOUT_NNODES:-1}" \
  "actor_rollout_ref.rollout.n_gpus_per_node=$devices" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 actor_rollout_ref.rollout.max_model_len=32768 \
  +actor_rollout_ref.rollout.limit_images=64 \
  actor_rollout_ref.rollout.multi_turn.format=reflect_control \
  "actor_rollout_ref.rollout.multi_turn.tool_config_path=$root/configs/rl-tools.yaml" \
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=$root/configs/rl-agent.yaml" \
  actor_rollout_ref.rollout.agent.default_agent_loop=reflect_control \
  "trainer.n_gpus_per_node=$devices" "trainer.nnodes=${TRAINER_NNODES:-1}" \
  "trainer.total_training_steps=$steps" trainer.total_epochs=100 'trainer.logger=[console]' \
  trainer.experiment_name=reflect_grpo "trainer.default_local_dir=$out/checkpoints" \
  run_sizes.sessions_per_replica=8 \
  "$env_key.VERL_USE_EXTERNAL_MODULES='$modules'" \
  "$env_key.PYTHONPATH='$pear/pear/utils/sitecustomize:$PYTHONPATH'" \
  "$env_key.LIBERO_CONFIG_PATH='${LIBERO_CONFIG_PATH:-}'" \
  "$env_key.LIBERO_PYTHON='${LIBERO_PYTHON:-}'" \
  "$env_key.LIBERO_MESA_DIR='${LIBERO_MESA_DIR:-}'"
