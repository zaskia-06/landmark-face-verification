#!/usr/bin/env bash
# Ablation: 6 konfigurasi x 3 seed (sesuaikan SEEDS bila perlu)
set -e
SEEDS="0 1 2"
for cfg in "softmax none" "arcface none" "softmax se" "softmax ca" "cosface ca" "arcface ca"; do
  set -- $cfg
  for seed in $SEEDS; do
    python train.py --loss $1 --attn $2 --seed $seed --train data/train.npz --test data/test.npz --out results
  done
done
python aggregate.py results
