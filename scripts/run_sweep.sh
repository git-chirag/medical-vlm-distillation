#!/usr/bin/env bash
# Compression curves for arm A (seed 0 by default), then evaluation of every sweep run. Skips finished runs.
#   Capacity: other student backbones, same 5-epoch recipe as the main runs -> runs/A_<arch>_s<seed>
#   Data:     nested subsets of the unlabeled training images, trained for the SAME number of optimizer steps as
#             the full 5-epoch run (more epochs on fewer images), so only the number of distinct images changes
#             -> runs/A_n<N>_s<seed>
# The full-size ResNet-18 point is the main run runs/A_s<seed> (scripts/run_all.sh).
# Then: uv run python scripts/sweep.py
# Usage: scripts/run_sweep.sh  |  ARCHS="resnet34" SIZES="" scripts/run_sweep.sh  |  ARMS="A B" SEEDS="0 1 2" ...
set -euo pipefail
cd "$(dirname "$0")/.."
ARMS=${ARMS:-A}
ARCHS=${ARCHS-mobilenet_v3_small mobilenet_v3_large resnet34}
SIZES=${SIZES-1000 5000 20000}
BATCH=128
FULL_STEPS=$((5 * (78025 / BATCH)))  # 5 epochs over the 78,025 training images, drop_last: 3045 steps

train() {  # train <name> <args...>; skips runs that already finished
  local name=$1; shift
  [ -e "runs/$name/preds.pt" ] && return
  rm -rf "runs/$name"
  echo "train $name"
  uv run python -m medical_vlm_distillation.train "$@" --name "$name" > /dev/null
}

tags=()
for seed in ${SEEDS:-0}; do
  for arm in $ARMS; do
    for arch in $ARCHS; do
      train "${arm}_${arch}_s${seed}" "$arm" --arch "$arch" --epochs 5 --seed "$seed"
    done
    for n in $SIZES; do
      spe=$((n / BATCH))
      epochs=$(( (FULL_STEPS + spe - 1) / spe ))
      every=$(( (epochs + 9) / 10 ))  # about 10 val checks per run
      train "${arm}_n${n}_s${seed}" "$arm" --n-train "$n" --epochs "$epochs" --monitor-every "$every" --seed "$seed"
    done
  done
  for t in $ARCHS; do tags+=("_$t:$seed"); done
  for n in $SIZES; do tags+=("_n$n:$seed"); done
done
for ts in "${tags[@]}"; do
  echo "evaluate ${ts%%:*} seed ${ts##*:}"
  uv run python scripts/evaluate.py --tag "${ts%%:*}" --seed "${ts##*:}" > /dev/null
done
echo SWEEP_DONE
