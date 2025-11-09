#!/usr/bin/env bash
set -e

python -m src.train --config configs/base.yaml --seed 42 --exp_name exp_base

# Ablation: no positional encoding
python -m src.train --config configs/base.yaml --override positional_encoding=none --seed 42 --exp_name ablate_no_pos

# Challenge: RoPE
python -m src.train --config configs/base.yaml --override positional_encoding=rope --seed 42 --exp_name rope_relpos
