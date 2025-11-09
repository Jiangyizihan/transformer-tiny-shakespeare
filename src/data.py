\
import os, io, math
from typing import List, Tuple
import torch
from torch.utils.data import Dataset
try:
    from datasets import load_dataset
except Exception:
    load_dataset = None

SPECIAL_TOKENS = {
    "PAD": "<pad>",
    "BOS": "<bos>",
    "EOS": "<eos>",
    "UNK": "<unk>",
}

class CharTokenizer:
    def __init__(self, text: str):
        vocab = sorted(list(set(text)))
        self.itos = [SPECIAL_TOKENS["PAD"], SPECIAL_TOKENS["BOS"], SPECIAL_TOKENS["EOS"], SPECIAL_TOKENS["UNK"]] + vocab
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}

        self.pad_id = self.stoi[SPECIAL_TOKENS["PAD"]]
        self.bos_id = self.stoi[SPECIAL_TOKENS["BOS"]]
        self.eos_id = self.stoi[SPECIAL_TOKENS["EOS"]]
        self.unk_id = self.stoi[SPECIAL_TOKENS["UNK"]]

    def encode(self, s: str, add_bos=False, add_eos=False) -> List[int]:
        ids = [self.stoi.get(ch, self.unk_id) for ch in s]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[i] for i in ids if i < len(self.itos) and i not in [self.pad_id, self.bos_id, self.eos_id])

    def __len__(self):
        return len(self.itos)

def _load_tiny_shakespeare(local_path="data/tiny_shakespeare.txt") -> str:
    if os.path.exists(local_path):
        with open(local_path, "r", encoding="utf-8") as f:
            return f.read()
    if load_dataset is None:
        raise RuntimeError("datasets library not available and no local tiny_shakespeare.txt found.")
    ds = load_dataset("karpathy/tiny_shakespeare")
    text = ds["train"][0]["text"]
    return text

def split_text(text: str, val_ratio=0.1, seed=42):
    import random
    random.seed(seed)
    n = len(text)
    split = int(n * (1 - val_ratio))
    return text[:split], text[split:]

class TinySeq2SeqDataset(Dataset):
    """
    Seq2Seq pairs on Tiny Shakespeare: src is chunk[i:i+L], tgt is chunk[i+1:i+L+1].
    """
    def __init__(self, text: str, tokenizer: CharTokenizer, seq_len=128, stride=128, lowercase=False):
        if lowercase:
            text = text.lower()
        self.tok = tokenizer
        self.seq_len = seq_len
        self.src_sequences = []
        self.tgt_sequences = []

        # build paired sequences
        step = stride if stride > 0 else seq_len
        for i in range(0, max(0, len(text) - (seq_len + 1)), step):
            src = text[i : i + seq_len]
            tgt = text[i + 1 : i + 1 + seq_len]
            if len(src) < seq_len or len(tgt) < seq_len:
                continue
            self.src_sequences.append(self.tok.encode(src, add_bos=False, add_eos=False))
            # Decoder expects BOS at start + EOS at end for teacher forcing
            tgt_ids = self.tok.encode(tgt, add_bos=False, add_eos=True)
            tgt_ids = [self.tok.bos_id] + tgt_ids  # BOS + tgt + EOS
            self.tgt_sequences.append(tgt_ids)

    def __len__(self):
        return len(self.src_sequences)

    def __getitem__(self, idx):
        return torch.tensor(self.src_sequences[idx], dtype=torch.long), torch.tensor(self.tgt_sequences[idx], dtype=torch.long)

def collate_fn(batch, pad_id: int):
    # batch of (src, tgt) where tgt includes BOS ... EOS (length seq_len+1)
    srcs, tgts = zip(*batch)
    src_lens = [len(s) for s in srcs]
    tgt_lens = [len(t) for t in tgts]
    max_src = max(src_lens)
    max_tgt = max(tgt_lens)

    src_pad = torch.full((len(batch), max_src), pad_id, dtype=torch.long)
    tgt_pad = torch.full((len(batch), max_tgt), pad_id, dtype=torch.long)
    for i, (s, t) in enumerate(zip(srcs, tgts)):
        src_pad[i, :len(s)] = s
        tgt_pad[i, :len(t)] = t

    return src_pad, tgt_pad, src_lens, tgt_lens
