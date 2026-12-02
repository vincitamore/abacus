"""Evaluate a nanoGPT character-level checkpoint under abacus's protocol.

Run with the CUDA venv's python:
  <venv python> nanogpt_eval.py --ckpt <ckpt.pt> --data-dir <clone>/data/shakespeare_char \
      --out <json> --f32 <per-position-losses.f32> [--meta <json>] [--device cuda]

Reports, in nats per character over the validation split (last 10% of the text):
  (A) FULL CONTEXT: every validation position i is predicted from the 256
      characters immediately before it (the first 256 positions reach back
      into the tail of the training text).  Mean, std (ddof=0), standard error
      std/sqrt(N), N; the per-position losses go to --f32, in order, as
      little-endian float32 with no header, which `abacus compare` reads.
  (B) WINDOWED: consecutive non-overlapping 256-character blocks, inputs
      val[k*256 : k*256+256], targets shifted by one (as nanoGPT's get_batch),
      averaged over every position of every block.
  (C) nanoGPT's own estimate_loss val figure, as stored in the checkpoint
      (best_val_loss, written by train.py when it saved the best checkpoint).

Deterministic: eval mode (no dropout), no grad, float32 (no autocast, no TF32).
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BLOCK = 256


def load_model(ckpt_path, src, device):
    sys.path.insert(0, str(src))
    from model import GPT, GPTConfig  # nanoGPT's own model.py

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["model_args"])
    model = GPT(cfg)
    sd = ckpt["model"]
    prefix = "_orig_mod."
    sd = {(k[len(prefix):] if k.startswith(prefix) else k): v for k, v in sd.items()}
    model.load_state_dict(sd)
    model.to(device).eval()
    return model, ckpt


@torch.no_grad()
def full_context_losses(model, data, n_train, device, batch=256):
    """Loss of position g's prediction from data[g-256:g], for g in the val range."""
    n_val = len(data) - n_train
    out = np.empty(n_val, dtype=np.float32)
    t = torch.from_numpy(data.astype(np.int64))
    for s in range(0, n_val, batch):
        e = min(s + batch, n_val)
        g = torch.arange(n_train + s, n_train + e)
        idx = g[:, None] + torch.arange(-BLOCK, 0)[None, :]
        x = t[idx].to(device)
        y = t[g].to(device)
        logits, _ = model(x)  # no targets: logits of the last position only
        lp = F.log_softmax(logits[:, -1, :].float(), dim=-1)
        out[s:e] = (-lp.gather(1, y[:, None]).squeeze(1)).cpu().numpy()
    return out


@torch.no_grad()
def windowed_losses(model, val, device, batch=64):
    n_blocks = (len(val) - 1) // BLOCK
    t = torch.from_numpy(val.astype(np.int64))
    total, count = 0.0, 0
    for s in range(0, n_blocks, batch):
        ks = torch.arange(s, min(s + batch, n_blocks))
        base = ks[:, None] * BLOCK + torch.arange(BLOCK)[None, :]
        x = t[base].to(device)
        y = t[base + 1].to(device)
        logits, _ = model(x, y)
        lp = F.log_softmax(logits.float(), dim=-1)
        nll = -lp.gather(2, y[:, :, None]).squeeze(2)
        total += nll.double().sum().item()
        count += nll.numel()
    return total / count, count, n_blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--f32", required=True)
    ap.add_argument("--src", help="nanoGPT clone root (default: data-dir/../..)")
    ap.add_argument("--meta", help="JSON merged under key 'train' (wall time, commands, ...)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    data_dir = Path(a.data_dir)
    src = Path(a.src) if a.src else data_dir.parent.parent
    train = np.fromfile(data_dir / "train.bin", dtype=np.uint16)
    val = np.fromfile(data_dir / "val.bin", dtype=np.uint16)
    data = np.concatenate([train, val])

    model, ckpt = load_model(a.ckpt, src, a.device)
    n_params = sum(p.numel() for p in model.parameters())

    loss_a = full_context_losses(model, data, len(train), a.device)
    n = len(loss_a)
    mean_a = float(loss_a.astype(np.float64).mean())
    std_a = float(loss_a.astype(np.float64).std())
    se_a = std_a / math.sqrt(n)
    Path(a.f32).parent.mkdir(parents=True, exist_ok=True)
    loss_a.astype("<f4").tofile(a.f32)

    mean_b, n_b, blocks = windowed_losses(model, val, a.device)

    result = {
        "checkpoint": Path(a.ckpt).as_posix(),
        "checkpoint_iter": int(ckpt.get("iter_num", -1)),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else "cpu",
        "param_count": int(n_params),
        "n_train_tokens": int(len(train)),
        "n_val_tokens": int(len(val)),
        "precision": "float32 eval, eval mode, no_grad, TF32 off",
        "A_fullctx": {
            "mean": mean_a,
            "std": std_a,
            "std_ddof": 0,
            "se": se_a,
            "N": int(n),
            "per_position_losses": Path(a.f32).as_posix(),
        },
        "B_windowed": {"mean": mean_b, "N": int(n_b), "blocks": int(blocks), "block_size": BLOCK},
        "C_nanogpt_estimate_loss_val": float(ckpt["best_val_loss"]),
    }
    if a.meta:
        with open(a.meta) as f:
            result["train"] = json.load(f)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: result[k] for k in ("A_fullctx", "B_windowed", "C_nanogpt_estimate_loss_val")}, indent=2))


if __name__ == "__main__":
    main()
