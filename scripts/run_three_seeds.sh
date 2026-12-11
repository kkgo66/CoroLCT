#!/usr/bin/env bash
set -euo pipefail

DEVICE="${1:-cuda:0}"

for SEED in 42 123 2027; do
  python scripts/train_detector.py \
    --config configs/detector.yaml \
    --seed "${SEED}" \
    --device "${DEVICE}"

  python scripts/train_association.py \
    --config configs/association.yaml \
    --seed "${SEED}" \
    --device "${DEVICE}" \
    --detector-checkpoint "runs/detector/seed_${SEED}/best.pt"

  python scripts/train_transport.py \
    --config configs/transport.yaml \
    --seed "${SEED}" \
    --device "${DEVICE}" \
    --association-checkpoint "runs/association/seed_${SEED}/best.pt"
done