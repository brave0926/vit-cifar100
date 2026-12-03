#!/usr/bin/env bash
# Official runs: ResNet-56 vs ViT on CIFAR-100, same budget
# (same data, augmentation, epochs, batch size, seed, AMP; ~0.85M parameters each),
# then plot the curves and write the results table.
#
# Usage:
#   ./run_all.sh                              # full run: 164 epochs each, results in runs/
#   EPOCHS=1 OUT=runs_test ./run_all.sh       # quick check: 1 epoch each, results in runs_test/
#
# Environment variables:
#   EPOCHS   epochs per model        (default 164)
#   OUT      output directory        (default runs)
#   WORKERS  data loader workers     (default 8)
#
# Output: $OUT/{resnet56,vit}/{log.csv,config.json,model.pt},
#         $OUT/curves.png, $OUT/results.md
# Stops at the first error (set -e).

set -e

EPOCHS="${EPOCHS:-164}"
OUT="${OUT:-runs}"
WORKERS="${WORKERS:-8}"

echo "EPOCHS=$EPOCHS OUT=$OUT WORKERS=$WORKERS"

python train.py --model resnet56 --epochs "$EPOCHS" --out "$OUT" --workers "$WORKERS"
python train.py --model vit      --epochs "$EPOCHS" --out "$OUT" --workers "$WORKERS"
python plot.py --runs "$OUT"
