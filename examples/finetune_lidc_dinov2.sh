#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${RUN_ROOT:-./runs}"
WANDB_MODE="${WANDB_MODE:-offline}"
PRETRAIN_CKPT="${PRETRAIN_CKPT:-}"

export WANDB_MODE

BACKBONE_ARGS=()
if [[ -n "${PRETRAIN_CKPT}" ]]; then
  BACKBONE_ARGS+=(--init_backbone_ckpt "${PRETRAIN_CKPT}")
fi

python scripts/main_train.py \
  --dataset LIDC \
  --model DinoV2ClassifierSlice \
  --path_root_output "${RUN_ROOT}" \
  --based_benchmark AUC_ROC \
  --fold "${FOLD:-0}" \
  --batch_size "${BATCH_SIZE:-2}" \
  --accum_steps "${ACCUM_STEPS:-1}" \
  --epochs "${EPOCHS:-50}" \
  --workers "${WORKERS:-4}" \
  "${BACKBONE_ARGS[@]}"
