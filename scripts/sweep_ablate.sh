#!/usr/bin/env bash
set -e

# Heads sweep
for H in 2 4 8; do
  python -m src.train --config configs/base.yaml --override n_heads=${H} --exp_name sweep_heads_${H} --seed 2025
done

# d_model sweep
for D in 128 256 384; do
  python -m src.train --config configs/base.yaml --override d_model=${D} --exp_name sweep_dmodel_${D} --seed 2025
done
