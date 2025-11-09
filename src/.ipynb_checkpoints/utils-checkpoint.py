\
import os, math, random, csv, json
import numpy as np
import torch
from dataclasses import dataclass
import matplotlib.pyplot as plt

def set_seed(seed: int = 42, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def save_config(config: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

def save_csv_log(rows, header, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(header)
        for r in rows:
            w.writerow(r)

def plot_curves(log_csv_path: str, out_png_path: str):
    import pandas as pd
    df = pd.read_csv(log_csv_path)
    plt.figure(figsize=(7,5))
    if 'train_loss' in df.columns:
        plt.plot(df['step'], df['train_loss'], label='train_loss')
    if 'val_loss' in df.columns:
        plt.plot(df['step'], df['val_loss'], label='val_loss')
    if 'val_ppl' in df.columns:
        plt.plot(df['step'], df['val_ppl'], label='val_ppl')
    plt.xlabel("step")
    plt.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png_path), exist_ok=True)
    plt.savefig(out_png_path, dpi=150)
    plt.close()

def generate_square_subsequent_mask(sz: int, device=None):
    # (sz, sz) upper triangular mask: 1 for allowed, 0 for masked
    mask = torch.triu(torch.ones((sz, sz), device=device), diagonal=1)
    mask = (mask == 0)  # True where allowed (lower triangle incl diagonal)
    return mask

def create_padding_mask(lengths, max_len=None, device=None):
    if max_len is None:
        max_len = int(max(lengths))
    batch_size = len(lengths)
    idxs = torch.arange(0, max_len, device=device).unsqueeze(0).expand(batch_size, -1)
    lens = torch.tensor(lengths, device=device).unsqueeze(1)
    mask = idxs < lens  # True where valid token
    return mask  # shape (B, L), bool

class LabelSmoothingLoss(torch.nn.Module):
    def __init__(self, classes, smoothing=0.0, ignore_index=-100):
        super().__init__()
        assert 0.0 <= smoothing < 1.0
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.cls = classes
        self.ignore_index = ignore_index

    def forward(self, pred, target):
        # pred: (B*L, C), target: (B*L,)
        pred = pred.log_softmax(dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.cls - 1))
            ignore = target == self.ignore_index
            target = target.clone()
            target[ignore] = 0
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
            true_dist[ignore] = 0
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def perplexity(loss_value: float):
    try:
        return math.exp(loss_value)
    except OverflowError:
        return float("inf")
