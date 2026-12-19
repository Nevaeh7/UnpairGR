#!/usr/bin/env bash
set -euo pipefail

ROOT=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
read -r -a datasets <<< "${DATASETS:-Arts Games Instruments}"
read -r -a modes <<< "${MODES:-TO IO Random}"
read -r -a ratios <<< "${RATIOS:-25 50 75 100}"
args=(
  --data-root "${DATA_ROOT:-$ROOT/data}"
  --out-base "${OUT_BASE:-$ROOT/outputs/missing_modality}"
  --datasets "${datasets[@]}" --modes "${modes[@]}" --ratios "${ratios[@]}"
  --seed "${SEED:-2026}" --protocol "${PROTOCOL:-paper}"
  --fusion-temperature "${FUSION_TEMPERATURE:-0.30}"
  --device "${DEVICE:-auto}"
  --tokenizer-epochs "${TOKENIZER_EPOCHS:-200}"
  --epochs "${EPOCHS:-200}"
  --build "${RUN_BUILD:-1}" --train "${RUN_TRAIN:-1}" --evaluate "${RUN_EVAL:-1}"
)
if [[ -n "${MASK_SEED:-}" ]]; then
  args+=(--mask-seed "$MASK_SEED")
fi
if [[ -n "${MANIFEST_ROOT:-}" ]]; then
  args+=(--manifest-root "$MANIFEST_ROOT")
fi
CUDA_VISIBLE_DEVICES="${GPU:-0}" exec "${PY:-python3}" "$ROOT/train_missing.py" "${args[@]}" "$@"
