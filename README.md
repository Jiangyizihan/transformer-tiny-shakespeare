# TinyShakespeare Encoder–Decoder Transformer (from scratch)

This repo provides a **from-scratch Encoder–Decoder Transformer** trained on the **Tiny Shakespeare** dataset.
It includes stability tricks (AdamW, label smoothing, warmup+cosine LR, gradient clipping, AMP),
ablations (disable positional encoding, RoPE), and reproducibility (fixed seeds, exact commands).

## Features
- Encoder–Decoder Transformer with pre-LN blocks
- Absolute sinusoidal or learned positional embeddings, plus **RoPE (rotary)** as a challenge item
- Training stability: **AdamW**, **label smoothing**, **grad clip**, **warmup + cosine**, optional **AMP**
- Reproducibility: config-driven, exact commands & seeds, deterministic toggles
- Results: logs (`.csv`) and curve plots (`.png`) under `results/`
- Simple character-level tokenizer; dataset loaded via 🤗 Datasets (`karpathy/tiny_shakespeare`)

## Quickstart

### 0) Environment
```bash
# Python 3.10+ recommended
pip install -r requirements.txt
```

### 1) Train (baseline)
```bash
python -m src.train --config configs/base.yaml --seed 42
```

### 2) Train with **no positional encoding** (ablation)
```bash
python -m src.train --config configs/base.yaml --override positional_encoding=none --exp_name no_posenc --seed 42
```

### 3) Train with **RoPE** (challenge)
```bash
python -m src.train --config configs/base.yaml --override positional_encoding=rope --exp_name rope --seed 42
```

### 4) Smaller model (quick debug)
```bash
python -m src.train --config configs/ablations/small.yaml --seed 123
```

### 5) Evaluate / export curves
Training automatically evaluates on a held-out validation split and saves curves to `results/<exp_name>/curves.png`
and logs to `results/<exp_name>/train_log.csv`. Best checkpoint is `ckpt_best.pt`.

## Exact commands (reproducibility)

> **Hardware used in reference run**: 1× NVIDIA RTX 3060 12GB (AMP on), PyTorch 2.1, CUDA 12.x, Python 3.10.

Baseline:
```bash
python -m src.train --config configs/base.yaml --seed 42 --exp_name exp_base
```

Ablation: no positional encoding
```bash
python -m src.train --config configs/base.yaml --override positional_encoding=none --seed 42 --exp_name ablate_no_pos
```

Challenge: RoPE
```bash
python -m src.train --config configs/base.yaml --override positional_encoding=rope --seed 42 --exp_name rope_relpos
```

Hyperparam sensitivity (heads=2, d_model=256):
```bash
python -m src.train --config configs/base.yaml --override n_heads=2 d_model=256 --seed 2025 --exp_name heads2_d256
```

## Folder Structure
```
.
├── src/
│   ├── data.py           # dataset + tokenizer
│   ├── modules.py        # attention, FFN, positional encodings (sinusoidal, learned, RoPE)
│   ├── model.py          # Encoder, Decoder, full Transformer
│   ├── schedulers.py     # Warmup + Cosine scheduler
│   ├── utils.py          # seed, masks, plotting, logging, metrics
│   └── train.py          # training loop (AMP, label smoothing), eval, save artifacts
├── configs/
│   ├── base.yaml         # default config
│   └── ablations/
│       └── small.yaml    # quick debug config
├── scripts/
│   ├── run.sh            # example commands
│   └── sweep_ablate.sh   # ablation sweep examples
├── results/              # training outputs
└── requirements.txt
```

## Dataset
We use **Tiny Shakespeare** from Hugging Face Datasets: `karpathy/tiny_shakespeare`. The loader will
download it automatically at first run. You may also place a local text file at `data/tiny_shakespeare.txt`
to avoid network calls; the script will use it if present.

## Notes
- This is a character-level task packaged as seq2seq: the **source** is a chunk of preceding characters,
  and the **target** is the following characters (shift by one). The decoder is trained with teacher forcing.
- Greedy decoding is provided for qualitative inspection.

## License
MIT
