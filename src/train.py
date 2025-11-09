\
import os, sys, math, time, json, argparse, copy
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler

from .data import _load_tiny_shakespeare, split_text, CharTokenizer, TinySeq2SeqDataset, collate_fn
from .model import TransformerSeq2Seq
from .utils import set_seed, save_config, save_csv_log, plot_curves, generate_square_subsequent_mask, create_padding_mask, LabelSmoothingLoss, count_parameters, perplexity
from .schedulers import WarmupCosine

def parse_kv_overrides(kvs):
    # parse CLI overrides like key=val key=val (flat, top-level)
    out = {}
    for kv in kvs:
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        # try cast to int/float/bool
        if v.lower() in ["true", "false"]:
            v = (v.lower() == "true")
        else:
            try:
                if "." in v:
                    v = float(v)
                else:
                    v = int(v)
            except ValueError:
                pass
        out[k] = v
    return out

def build_model(vocab_size, cfg):
    model = TransformerSeq2Seq(
        vocab_size=vocab_size,
        d_model=int(cfg.get('d_model', 256)),
        n_heads=int(cfg.get('n_heads', 4)),
        d_ff=int(cfg.get('d_ff', 1024)),
        num_encoder_layers=int(cfg.get('num_encoder_layers', 4)),
        num_decoder_layers=int(cfg.get('num_decoder_layers', 4)),
        dropout=float(cfg.get('dropout', 0.1)),
        max_len=int(cfg.get('max_len', 512)),
        posenc=str(cfg.get('positional_encoding', 'sinusoidal')),
        # ↓↓↓ 透传消融开关 ↓↓↓
        disable_ffn=bool(cfg.get('disable_ffn', False)),
        disable_layernorm=bool(cfg.get('disable_layernorm', False)),
        disable_residual_attn=bool(cfg.get('disable_residual_attn', False)),
        disable_residual_ffn=bool(cfg.get('disable_residual_ffn', False)),
        layernorm_layout=str(cfg.get('layernorm_layout', 'pre')),
        disable_cross_attn=bool(cfg.get('disable_cross_attn', False)),
    )
    return model


def greedy_decode(model, src, tok, max_len=128, device='cpu'):
    model.eval()
    with torch.no_grad():
        src_mask = create_padding_mask([src.size(1)], max_len=src.size(1), device=device)
        memory = model.encoder(src, src_key_padding_mask=src_mask)
        ys = torch.tensor([[tok.bos_id]], device=device, dtype=torch.long)
        for i in range(max_len):
            tgt_mask = torch.tril(torch.ones((ys.size(1), ys.size(1)), device=device)).bool()
            logits = model.decoder(ys, memory, tgt_mask=tgt_mask, tgt_key_padding_mask=None, memory_key_padding_mask=src_mask)
            probs = torch.softmax(logits[:, -1, :], dim=-1)
            next_id = torch.argmax(probs, dim=-1, keepdim=True)  # greedy
            ys = torch.cat([ys, next_id], dim=1)
            if next_id.item() == tok.eos_id:
                break
        return tok.decode(ys[0].tolist())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="Path to YAML config")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exp_name", type=str, default=None)
    ap.add_argument("--override", nargs="*", default=[], help="key=value overrides, flat top-level")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Apply overrides
    overrides = parse_kv_overrides(args.override)
    cfg.update(overrides)

    # Experiment name / output dir
    exp_name = args.exp_name or cfg.get("exp_name", "exp")
    out_dir = cfg.get("output_dir", f"results/{exp_name}")
    out_dir = os.path.join(out_dir)  # ensure string
    os.makedirs(out_dir, exist_ok=True)

    # Reproducibility
    set_seed(int(args.seed))

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_enabled = bool(cfg.get("amp", True)) and (device == "cuda")

    # Data
    text = _load_tiny_shakespeare()
    train_text, val_text = split_text(text, val_ratio=0.1, seed=int(args.seed))
    tok = CharTokenizer(train_text)
    seq_len = int(cfg.get("seq_len", 128))
    stride = int(cfg.get("stride", 128))
    lowercase = bool(cfg.get("lowercase", False))

    train_ds = TinySeq2SeqDataset(train_text, tok, seq_len=seq_len, stride=stride, lowercase=lowercase)
    val_ds = TinySeq2SeqDataset(val_text, tok, seq_len=seq_len, stride=stride, lowercase=lowercase)

    bs = int(cfg.get("batch_size", 64))
    num_workers = int(cfg.get("num_workers", 2))
    pad_id = tok.pad_id

    def collate(batch):
        return collate_fn(batch, pad_id)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=num_workers, collate_fn=collate, pin_memory=(device=='cuda'))
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=num_workers, collate_fn=collate, pin_memory=(device=='cuda'))

    # Model
    model = build_model(len(tok), cfg).to(device)
    n_params = count_parameters(model)
    print(f"[Model] params: {n_params/1e6:.2f}M | vocab: {len(tok)} | device: {device}")

    # Optim & loss
    lr = float(cfg.get("lr", 3e-4))
    wd = float(cfg.get("weight_decay", 0.01))
    betas = tuple(cfg.get("betas", [0.9, 0.98]))
    eps = float(cfg.get("eps", 1e-9))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas, eps=eps)
    total_steps = int(cfg.get("epochs", 10)) * max(1, len(train_loader))
    scheduler = WarmupCosine(optimizer,
                             warmup_steps=int(cfg.get("warmup_steps", 500)),
                             total_steps=total_steps,
                             base_lr=lr,
                             min_lr=float(cfg.get("cosine_min_lr", 1e-5)))

    smoothing = float(cfg.get("label_smoothing", 0.1))
    criterion = LabelSmoothingLoss(classes=len(tok), smoothing=smoothing, ignore_index=pad_id)

    scaler = GradScaler('cuda', enabled=amp_enabled)
    grad_clip = float(cfg.get("grad_clip", 1.0))

    # Logging
    log_csv = os.path.join(out_dir, "train_log.csv")
    ckpt_best = os.path.join(out_dir, "ckpt_best.pt")
    ckpt_last = os.path.join(out_dir, "ckpt_last.pt")
    save_config(cfg, os.path.join(out_dir, "config_merged.json"))

    best_val = float("inf")
    global_step = 0
    eval_every = int(cfg.get("eval_every_steps", 500))

    for epoch in range(1, int(cfg.get("epochs", 10)) + 1):
        model.train()
        running = 0.0
        for batch in train_loader:
            global_step += 1
            src, tgt, src_lens, tgt_lens = batch
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)

            # Build masks
            src_key_padding_mask = (src != pad_id)
            tgt_key_padding_mask = (tgt != pad_id)

            # decoder causal mask (L, L)
            L = tgt.size(1)
            tgt_mask = torch.tril(torch.ones((L, L), device=device)).bool()

            # Shift target for teacher forcing: input excludes last token, labels exclude first
            decoder_in = tgt[:, :-1]
            labels = tgt[:, 1:].contiguous()

            optimizer.zero_grad(set_to_none=True)
            if amp_enabled:
                with autocast('cuda'):
                    logits = model(src, decoder_in,
                                   src_key_padding_mask=src_key_padding_mask,
                                   tgt_mask=tgt_mask[:decoder_in.size(1), :decoder_in.size(1)],
                                   tgt_key_padding_mask=(decoder_in != pad_id))
                    loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(src, decoder_in,
                               src_key_padding_mask=src_key_padding_mask,
                               tgt_mask=tgt_mask[:decoder_in.size(1), :decoder_in.size(1)],
                               tgt_key_padding_mask=(decoder_in != pad_id))
                loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            lr_now = scheduler.step()
            running += loss.item()

            if global_step % eval_every == 0:
                # Validation
                val_loss = evaluate(model, val_loader, pad_id, criterion, device)
                row = [global_step, epoch, running/eval_every, val_loss, perplexity(val_loss), lr_now]
                save_csv_log([row], header=["step","epoch","train_loss","val_loss","val_ppl","lr"], path=log_csv)
                running = 0.0
                # Save best
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save({"model": model.state_dict(),
                                "tok": {"itos": tok.itos}}, ckpt_best)
        # end epoch

        # End-of-epoch evaluation and checkpoint
        val_loss = evaluate(model, val_loader, pad_id, criterion, device)
        row = [global_step, epoch, None, val_loss, perplexity(val_loss), None]
        save_csv_log([row], header=["step","epoch","train_loss","val_loss","val_ppl","lr"], path=log_csv)
        torch.save({"model": model.state_dict(),
                    "tok": {"itos": tok.itos}}, ckpt_last)

    # Curves
    try:
        plot_curves(log_csv, os.path.join(out_dir, "curves.png"))
    except Exception as e:
        print(f"[warn] failed to plot curves: {e}")

    # A quick sample decode
    sample_src = next(iter(val_loader))[0][:1].to(device)  # one example
    sample_text = greedy_decode(model, sample_src, tok, max_len=seq_len, device=device)
    with open(os.path.join(out_dir, "sample.txt"), "w", encoding="utf-8") as f:
        f.write(sample_text)
    print(f"[done] best val loss={best_val:.4f} | outputs saved to {out_dir}")

def evaluate(model, loader, pad_id, criterion, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            src, tgt, src_lens, tgt_lens = batch
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            src_key_padding_mask = (src != pad_id)
            L = tgt.size(1)
            tgt_mask = torch.tril(torch.ones((L, L), device=device)).bool()
            decoder_in = tgt[:, :-1]
            labels = tgt[:, 1:].contiguous()
            logits = model(src, decoder_in,
                           src_key_padding_mask=src_key_padding_mask,
                           tgt_mask=tgt_mask[:decoder_in.size(1), :decoder_in.size(1)],
                           tgt_key_padding_mask=(decoder_in != pad_id))
            loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            total += loss.item()
            count += 1
    model.train()
    return total / max(1, count)

if __name__ == "__main__":
    main()
