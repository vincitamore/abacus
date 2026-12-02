"""Matched-data 16M Causal Transformer Control (`tier="baseline_nn"`) for Abacus v2.

Trained strictly on the SAME BPE `fit_docs` split (`m4-16m`, `m4-64m`, `wt103_v2_64m`)
with checkpoint selection strictly on `dev_docs` (eliminating Wave 8 M1's 7x data
confound), then evaluated deterministically in strict fp32 (`TF32` off, deterministic
algorithms on, fixed-chunk `det_mm` + explicit manual RoPE sliding-window attention)
through the exact `Predictor` protocol and 24-bit multi-symbol range coder.

Default full architecture at V = 16,384:
  - d_model = 384, n_heads = 6 (head_dim = 64), n_layers = 6, d_ff = 1344
  - Weight-tied token embedding & lm_head (+ 1 dedicated <BOS> input row)
  - Exact parameter count: 16,029,696 (~16.03M params), ctx_len = 512.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .dasan import configure_determinism, det_mm, use_f64_inference
except ImportError:
    from dasan import configure_determinism, det_mm, use_f64_inference


@dataclass
class TransformerConfig:
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    d_ff: int = 1344
    ctx_len: int = 512
    dropout: float = 0.1
    lr: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    batch_size: int = 16
    target_epochs: float = 6.0
    max_steps: int = 2400
    eval_interval: int = 100
    eval_batches: int = 32
    early_stop_patience: int = 5
    warmup_frac: float = 0.05
    grad_clip: float = 1.0
    rope_theta: float = 10000.0
    det_chunk_rows: int = 32
    seed: int = 20261123
    device: str = "cpu"

    @classmethod
    def smoke(cls, device: str = "cpu") -> "TransformerConfig":
        return cls(
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            ctx_len=64,
            dropout=0.0,
            lr=2e-3,
            min_lr=2e-4,
            batch_size=16,
            target_epochs=4.0,
            max_steps=40,
            eval_interval=20,
            eval_batches=8,
            early_stop_patience=0,
            det_chunk_rows=16,
            device=device,
        )

    @classmethod
    def full(cls, device: str = "cuda", max_steps: int = 1500) -> "TransformerConfig":
        # `run_step1.py` passes legacy bs=64 step caps (600 for 16m, 1500 for 64m);
        # scale cleanly for bs=16 (4x more updates/epoch) so 16m converges properly!
        eff_max_steps = min(max_steps * 4, 5000) if max_steps <= 1500 else max_steps
        return cls(
            d_model=384,
            n_heads=6,
            n_layers=6,
            d_ff=1344,
            ctx_len=512,
            dropout=0.1,
            lr=1e-3,
            min_lr=1e-4,
            weight_decay=0.1,
            batch_size=16,
            target_epochs=6.0,
            max_steps=eff_max_steps,
            eval_interval=100,
            eval_batches=32,
            early_stop_patience=5,
            det_chunk_rows=64 if device.startswith("cuda") else 16,
            device=device,
        )


def _build_rope_cache(
    seq_len: int, head_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float64, device=device) / float(half)))
    pos = torch.arange(seq_len, dtype=torch.float64, device=device)
    freqs = torch.outer(pos, inv_freq)  # (seq_len, half)
    return torch.cos(freqs).float(), torch.sin(freqs).float()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply RoPE to x of shape (B, H, T, D) with cos/sin of shape (T, D//2) or (B, T, D//2)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    if cos.ndim == 2:
        c = cos[None, None, :, :]
        s = sin[None, None, :, :]
    else:
        c = cos[:, None, :, :]
        s = sin[:, None, :, :]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class _RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and use_f64_inference(x.device):
            x64 = x.double()
            ms = (x64 * x64).mean(dim=-1, keepdim=True)
            return (x64 * torch.rsqrt(ms + self.eps)).float() * self.weight
        ms = (x * x).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(ms + self.eps) * self.weight


class _DetLinear(nn.Linear):
    """Linear layer using fixed-chunk `det_mm` during eval for 0-ULP batch-vs-1 parity."""

    def forward_det(self, x: torch.Tensor, chunk_rows: int) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        y2 = det_mm(x2, self.weight.T, chunk_rows)
        if self.bias is not None:
            y2 = y2 + self.bias
        return y2.reshape(*orig_shape, self.out_features)


class _TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.ctx_len = cfg.ctx_len
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = _RMSNorm(cfg.d_model)
        self.qkv = _DetLinear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.o_proj = _DetLinear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

        self.norm2 = _RMSNorm(cfg.d_model)
        self.fc1 = _DetLinear(cfg.d_model, cfg.d_ff, bias=False)
        self.fc2 = _DetLinear(cfg.d_ff, cfg.d_model, bias=False)

    def forward_train(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # Standard causal attention over ctx_len window
        att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        idx = torch.arange(T, device=x.device)
        diff = idx[:, None] - idx[None, :]
        mask = (diff < 0) | (diff >= self.ctx_len)
        att = att.masked_fill(mask[None, None, :, :], float("-inf"))
        att = self.attn_drop(F.softmax(att, dim=-1))
        y = torch.matmul(att, v).transpose(1, 2).reshape(B, T, C)
        x = x + self.resid_drop(self.o_proj(y))

        h2 = self.norm2(x)
        x = x + self.resid_drop(self.fc2(F.gelu(self.fc1(h2), approximate="tanh")))
        return x

    def forward_step_ring(
        self,
        x_step: torch.Tensor,
        cos_step: torch.Tensor,
        sin_step: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        idx_t: torch.Tensor,
        pos: torch.Tensor,
        full_batch: bool,
        slot_idx: torch.Tensor,
        chunk_rows: int,
    ) -> torch.Tensor:
        """Exact deterministic O(1) ring-buffer 1-step forward with matmul attention.

        Writes new (k, v) in-place at `slot = pos % ctx_len` (zero O(ctx_len) cache shift copy!)
        and uses `torch.matmul` (fp64 on CPU for 0-ULP AVX2 parity; strict fp32 on CUDA to avoid
        L4's 1:64 FP64 bottleneck and 4D broadcast temporaries).
        """
        B, C = x_step.shape
        H, D = self.n_heads, self.head_dim
        W = self.ctx_len
        dev = x_step.device

        h = self.norm1(x_step)
        qkv = self.qkv.forward_det(h, chunk_rows).reshape(B, 3, H, D)
        q = qkv[:, 0].unsqueeze(2)  # (B, H, 1, D)
        k = qkv[:, 1].unsqueeze(2)
        v = qkv[:, 2].unsqueeze(2)
        q = _apply_rope(q, cos_step[:, None, :], sin_step[:, None, :])
        k = _apply_rope(k, cos_step[:, None, :], sin_step[:, None, :])

        # O(1) in-place ring-buffer update at slot = pos % W (deterministic index_copy_ on CUDA)
        write_slot = pos % W
        uniform_pos = bool((pos == pos[0]).all().item())
        k_sq = k.squeeze(2)
        v_sq = v.squeeze(2)
        if full_batch and uniform_pos:
            s0 = int(write_slot[0].item())
            k_cache[:, :, s0, :] = k_sq
            v_cache[:, :, s0, :] = v_sq
            k_src = k_cache
            v_src = v_cache
        else:
            if uniform_pos:
                s0 = int(write_slot[0].item())
                k_cache.select(2, s0).index_copy_(0, idx_t, k_sq)
                v_cache.select(2, s0).index_copy_(0, idx_t, v_sq)
            else:
                for b_i in range(B):
                    bi = int(idx_t[b_i].item())
                    si = int(write_slot[b_i].item())
                    k_cache[bi, :, si, :] = k_sq[b_i]
                    v_cache[bi, :, si, :] = v_sq[b_i]
            k_src = k_cache if full_batch else k_cache.index_select(0, idx_t)
            v_src = v_cache if full_batch else v_cache.index_select(0, idx_t)

        # Valid ring slots: [0 .. min(pos, W - 1)] -> exact single predicate slot_idx <= pos!
        valid_mask = slot_idx[None, :] <= pos[:, None]  # (B, W)

        if use_f64_inference(dev):
            scores = torch.matmul(q.double(), k_src.double().transpose(-2, -1)).squeeze(2) * self.scale
            scores = scores.masked_fill(~valid_mask[:, None, :], -1e9)
            alpha = F.softmax(scores, dim=-1)
            y = torch.matmul(alpha.unsqueeze(2), v_src.double()).squeeze(2).float().reshape(B, C)
        else:
            scores = torch.matmul(q, k_src.transpose(-2, -1)).squeeze(2) * self.scale
            scores = scores.masked_fill(~valid_mask[:, None, :], -1e9)
            alpha = F.softmax(scores, dim=-1)
            y = torch.matmul(alpha.unsqueeze(2), v_src).squeeze(2).reshape(B, C)

        x_out = x_step + self.o_proj.forward_det(y, chunk_rows)
        h2 = self.norm2(x_out)
        fc1_out = self.fc1.forward_det(h2, chunk_rows)
        act = (
            F.gelu(fc1_out.double(), approximate="tanh").float()
            if use_f64_inference(fc1_out.device)
            else F.gelu(fc1_out, approximate="tanh")
        )
        mlp = self.fc2.forward_det(act, chunk_rows)
        return x_out + mlp

    def forward_doc_det(
        self,
        x_doc: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        chunk_rows: int,
    ) -> torch.Tensor:
        """Exact deterministic sliding-window forward on a single doc (T, C).

        Uses `torch.matmul` matching `forward_step_ring` (fp64 on CPU, strict fp32 on CUDA).
        """
        T, C = x_doc.shape
        H, D = self.n_heads, self.head_dim
        W = self.ctx_len
        dev = x_doc.device

        h = self.norm1(x_doc)
        qkv = self.qkv.forward_det(h, chunk_rows).reshape(T, 3, H, D)
        q = qkv[:, 0].transpose(0, 1).unsqueeze(0)  # (1, H, T, D)
        k = qkv[:, 1].transpose(0, 1).unsqueeze(0)
        v = qkv[:, 2].transpose(0, 1).unsqueeze(0)
        q = _apply_rope(q, cos, sin).squeeze(0).transpose(0, 1)  # (T, H, D)
        k = _apply_rope(k, cos, sin).squeeze(0).transpose(0, 1)  # (T, H, D)
        v = v.squeeze(0).transpose(0, 1)                         # (T, H, D)

        # Pad W-1 zeros on left so every position t has exact chronological window [t-(W-1)..t]
        k_pad = torch.cat([torch.zeros((W - 1, H, D), dtype=torch.float32, device=dev), k], dim=0)
        v_pad = torch.cat([torch.zeros((W - 1, H, D), dtype=torch.float32, device=dev), v], dim=0)

        y_out = torch.empty((T, C), dtype=torch.float32, device=dev)
        slot_offsets = torch.arange(W, device=dev)[None, :]  # (1, W)
        use_f64 = use_f64_inference(dev)
        q_tile = 64
        for s in range(0, T, q_tile):
            e = min(s + q_tile, T)
            qt = q[s:e]  # (b, H, D)
            t_idx = torch.arange(s, e, device=dev)  # (b,)
            win_idx = t_idx[:, None] + slot_offsets  # (b, W)
            k_win = k_pad[win_idx].transpose(1, 2)   # (b, H, W, D)
            v_win = v_pad[win_idx].transpose(1, 2)   # (b, H, W, D)
            valid_len = (t_idx + 1).clamp_max(W)
            valid_mask = slot_offsets >= (W - valid_len[:, None])  # (b, W)

            if use_f64:
                scores = torch.matmul(qt.unsqueeze(2).double(), k_win.double().transpose(-2, -1)).squeeze(2) * self.scale
                scores = scores.masked_fill(~valid_mask[:, None, :], -1e9)
                alpha = F.softmax(scores, dim=-1)
                y_out[s:e] = torch.matmul(alpha.unsqueeze(2), v_win.double()).squeeze(2).float().reshape(e - s, C)
            else:
                scores = torch.matmul(qt.unsqueeze(2), k_win.transpose(-2, -1)).squeeze(2) * self.scale
                scores = scores.masked_fill(~valid_mask[:, None, :], -1e9)
                alpha = F.softmax(scores, dim=-1)
                y_out[s:e] = torch.matmul(alpha.unsqueeze(2), v_win).squeeze(2).reshape(e - s, C)

        x_out = x_doc + self.o_proj.forward_det(y_out, chunk_rows)
        h2 = self.norm2(x_out)
        fc1_out = self.fc1.forward_det(h2, chunk_rows)
        act = (
            F.gelu(fc1_out.double(), approximate="tanh").float()
            if use_f64_inference(fc1_out.device)
            else F.gelu(fc1_out, approximate="tanh")
        )
        mlp = self.fc2.forward_det(act, chunk_rows)
        return x_out + mlp


class _CausalTransformerModel(nn.Module):
    def __init__(self, vocab_size: int, cfg: TransformerConfig) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.cfg = cfg
        # vocab_size + 1 rows: rows 0..V-1 tied with lm_head, row V is dedicated <BOS>
        self.tok_emb = nn.Embedding(vocab_size + 1, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([_TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = _RMSNorm(cfg.d_model)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        # GPT-2 residual projection scaling
        resid_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
        for blk in self.blocks:
            nn.init.normal_(blk.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(blk.fc2.weight, mean=0.0, std=resid_std)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_train(self, x_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.tok_emb(x_ids))
        for blk in self.blocks:
            x = blk.forward_train(x, cos, sin)
        x = self.norm_f(x)
        # Weight-tied output logits over 0..V-1 only (never predict BOS)
        return F.linear(x, self.tok_emb.weight[: self.vocab_size])

    def forward_doc_det(
        self, x_ids: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, chunk_rows: int
    ) -> torch.Tensor:
        x = self.tok_emb(x_ids)  # (T, C)
        for blk in self.blocks:
            x = blk.forward_doc_det(x, cos, sin, chunk_rows)
        x = self.norm_f(x)
        lm_w_t = self.tok_emb.weight[: self.vocab_size].T
        return det_mm(x, lm_w_t, chunk_rows)


class BaselineTransformer:
    """Matched-data 16M Causal Transformer implementing Abacus v2 `Predictor` protocol."""

    def __init__(self, cfg: Optional[TransformerConfig] = None, name: str = "tf_16m") -> None:
        self.cfg = cfg if cfg is not None else TransformerConfig.smoke()
        self.name = name
        self.tier = "baseline_nn"
        self.device = torch.device(self.cfg.device)
        self.vocab_size: int = 0
        self.model: Optional[_CausalTransformerModel] = None
        self.param_count: int = 0
        self.best_dev_loss: float = float("inf")
        self.trained_steps: int = 0

        self._rope_cos: Optional[torch.Tensor] = None
        self._rope_sin: Optional[torch.Tensor] = None

        # Streaming state
        self._batch_size: int = 0
        self._step_pos: Optional[torch.Tensor] = None
        self._slot_idx: Optional[torch.Tensor] = None
        self._k_caches: list[torch.Tensor] = []
        self._v_caches: list[torch.Tensor] = []
        self._cur_probs: Optional[torch.Tensor] = None
        self.best_step: int = 0

    def _ensure_rope(self, min_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cos is None or self._rope_cos.shape[0] < min_len:
            alloc = max(min_len, 4096)
            head_dim = self.cfg.d_model // self.cfg.n_heads
            self._rope_cos, self._rope_sin = _build_rope_cache(
                alloc, head_dim, self.cfg.rope_theta, self.device
            )
        assert self._rope_cos is not None and self._rope_sin is not None
        return self._rope_cos, self._rope_sin

    @staticmethod
    def _pack_stream(docs: list[np.ndarray], bos_id: int) -> tuple[np.ndarray, np.ndarray]:
        """Pack docs into contiguous (inp, tgt) stream with <BOS> prefix before each doc."""
        total = sum(len(d) for d in docs)
        inp = np.empty(total, dtype=np.int64)
        tgt = np.empty(total, dtype=np.int64)
        off = 0
        for d in docs:
            n = len(d)
            if n == 0:
                continue
            inp[off] = bos_id
            if n > 1:
                inp[off + 1 : off + n] = d[:-1]
            tgt[off : off + n] = d
            off += n
        return inp, tgt

    def fit(self, train_docs: list[np.ndarray], dev_docs: list[np.ndarray], vocab_size: int) -> None:
        """Train strictly on `train_docs`, select best checkpoint strictly on `dev_docs`."""
        configure_determinism(self.cfg.seed)
        cfg = self.cfg
        self.vocab_size = vocab_size
        self.model = _CausalTransformerModel(vocab_size, cfg).to(self.device)
        self.param_count = self.model.param_count()

        inp_tr, tgt_tr = self._pack_stream(train_docs, self.model.bos_id)
        inp_dv, tgt_dv = self._pack_stream(dev_docs, self.model.bos_id)
        n_tr = len(inp_tr)
        n_dv = len(inp_dv)
        if n_tr < 2:
            self.model.eval()
            return

        seq_len = min(cfg.ctx_len, max(n_tr - 1, 1))
        batch_sz = cfg.batch_size
        toks_per_step = max(batch_sz * seq_len, 1)
        epoch_steps = max(1, int(round((n_tr * cfg.target_epochs) / float(toks_per_step))))
        total_steps = min(cfg.max_steps, max(epoch_steps, min(cfg.max_steps, 40)))
        warmup_steps = max(1, int(total_steps * cfg.warmup_frac))

        # Decay only >= 2D weight tensors
        decay_p = [p for p in self.model.parameters() if p.requires_grad and p.ndim >= 2]
        nodecay_p = [p for p in self.model.parameters() if p.requires_grad and p.ndim < 2]
        optimizer = torch.optim.AdamW(
            [{"params": decay_p, "weight_decay": cfg.weight_decay}, {"params": nodecay_p, "weight_decay": 0.0}],
            lr=cfg.lr,
            betas=(0.9, 0.95),
        )

        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        cos_all, sin_all = self._ensure_rope(max(seq_len, cfg.ctx_len) + 16)
        cos_s = cos_all[:seq_len]
        sin_s = sin_all[:seq_len]

        rng = np.random.default_rng(cfg.seed)

        def _sample_batch(inp_arr: np.ndarray, tgt_arr: np.ndarray, bsz: int) -> tuple[torch.Tensor, torch.Tensor]:
            max_start = max(len(inp_arr) - seq_len, 1)
            starts = rng.integers(0, max_start, size=bsz)
            offsets = np.arange(seq_len)[None, :]
            idx = (starts[:, None] + offsets) % len(inp_arr)
            xb = torch.from_numpy(inp_arr[idx]).to(self.device)
            yb = torch.from_numpy(tgt_arr[idx]).to(self.device)
            return xb, yb

        @torch.no_grad()
        def _eval_dev() -> float:
            assert self.model is not None
            if n_dv < 2:
                return 0.0
            self.model.eval()
            ev_rng = np.random.default_rng(cfg.seed + 777)
            max_s = max(n_dv - seq_len, 1)
            n_b = min(cfg.eval_batches, max(1, n_dv // max(batch_sz * seq_len, 1) + 1))
            tot_loss = 0.0
            for _ in range(n_b):
                starts = ev_rng.integers(0, max_s, size=min(batch_sz, max(1, n_dv // seq_len)))
                idx = (starts[:, None] + np.arange(seq_len)[None, :]) % n_dv
                xb = torch.from_numpy(inp_dv[idx]).to(self.device)
                yb = torch.from_numpy(tgt_dv[idx]).to(self.device)
                with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = self.model.forward_train(xb, cos_s, sin_s)
                    loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
                tot_loss += float(loss.item())
            self.model.train()
            return tot_loss / float(n_b)

        best_state = copy.deepcopy(self.model.state_dict())
        best_dev = _eval_dev()
        best_step = 0
        no_improve = 0
        final_step = 0

        # Temporarily relax deterministic_algorithms warn_only during CUDA training backward
        # (nll_loss/embedding backward can warn on some CUDA builds), then restore strict True for eval!
        if self.device.type == "cuda":
            torch.use_deterministic_algorithms(True, warn_only=True)

        self.model.train()
        for step in range(1, total_steps + 1):
            final_step = step
            # Cosine LR schedule
            if step <= warmup_steps:
                lr = cfg.lr * (step / float(warmup_steps))
            else:
                prog = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
                lr = cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            xb, yb = _sample_batch(inp_tr, tgt_tr, batch_sz)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = self.model.forward_train(xb, cos_s, sin_s)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            optimizer.step()

            if step % cfg.eval_interval == 0 or step == total_steps:
                dv = _eval_dev()
                if dv < best_dev:
                    best_dev = dv
                    best_step = step
                    no_improve = 0
                    best_state = copy.deepcopy(self.model.state_dict())
                else:
                    no_improve += 1
                    if cfg.early_stop_patience > 0 and no_improve >= cfg.early_stop_patience:
                        break

        # Restore strict determinism & fp32 eval mode
        configure_determinism(cfg.seed)
        self.model.load_state_dict(best_state)
        self.model.float().eval()
        self.best_dev_loss = best_dev
        self.best_step = best_step
        self.trained_steps = final_step

    @torch.no_grad()
    def predict_doc_probs(self, doc_tokens: np.ndarray) -> np.ndarray:
        """Strict deterministic fp32 doc probabilities (len(doc_tokens), V)."""
        assert self.model is not None
        self.model.eval()
        N = len(doc_tokens)
        if N == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)

        inp = np.empty(N, dtype=np.int64)
        inp[0] = self.model.bos_id
        if N > 1:
            inp[1:] = doc_tokens[:-1]
        x_ids = torch.from_numpy(inp).to(self.device)
        cos, sin = self._ensure_rope(N + 1)
        logits = self.model.forward_doc_det(x_ids, cos[:N], sin[:N], self.cfg.det_chunk_rows)
        if use_f64_inference(logits.device):
            probs = F.softmax(logits.double(), dim=-1).float()
        else:
            probs = F.softmax(logits, dim=-1)
        return probs.cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def _run_step_on_indices(
        self,
        idx_t: torch.Tensor,
        tok_t: torch.Tensor,
        pos: torch.Tensor,
        full_batch: bool = False,
    ) -> torch.Tensor:
        """Advance O(1) ring-buffer KV caches for `idx_t` on `tok_t` at positions `pos`."""
        assert self.model is not None and self._slot_idx is not None
        cfg = self.cfg
        max_pos = int(pos.max().item()) + 1
        cos_all, sin_all = self._ensure_rope(max_pos + 16)
        cos_step = cos_all[pos]  # (B_act, D//2)
        sin_step = sin_all[pos]

        x = self.model.tok_emb(tok_t)  # (B_act, C)
        for l_idx, blk in enumerate(self.model.blocks):
            x = blk.forward_step_ring(
                x,
                cos_step,
                sin_step,
                self._k_caches[l_idx],
                self._v_caches[l_idx],
                idx_t,
                pos,
                full_batch,
                self._slot_idx,
                cfg.det_chunk_rows,
            )

        x = self.model.norm_f(x)
        lm_w_t = self.model.tok_emb.weight[: self.vocab_size].T
        logits = det_mm(x, lm_w_t, cfg.det_chunk_rows)
        if use_f64_inference(logits.device):
            return F.softmax(logits.double(), dim=-1).float()
        return F.softmax(logits, dim=-1)

    @torch.no_grad()
    def reset_batch(self, batch_size: int) -> None:
        """Initialize O(1) ring-buffer KV caches and run step 0 on <BOS> for `batch_size` docs."""
        assert self.model is not None
        self.model.eval()
        cfg = self.cfg
        dev = self.device
        H = cfg.n_heads
        D = cfg.d_model // H
        W = cfg.ctx_len

        self._batch_size = batch_size
        self._step_pos = torch.zeros(batch_size, dtype=torch.long, device=dev)
        self._slot_idx = torch.arange(W, dtype=torch.long, device=dev)
        self._k_caches = [
            torch.zeros((batch_size, H, W, D), dtype=torch.float32, device=dev)
            for _ in range(cfg.n_layers)
        ]
        self._v_caches = [
            torch.zeros((batch_size, H, W, D), dtype=torch.float32, device=dev)
            for _ in range(cfg.n_layers)
        ]
        self._cur_probs = torch.zeros((batch_size, self.vocab_size), dtype=torch.float32, device=dev)

        if batch_size > 0:
            # Compute <BOS> step once for slot 0 (writes ring slot 0) and broadcast across all docs!
            idx0 = torch.zeros(1, dtype=torch.long, device=dev)
            bos0 = torch.full((1,), self.model.bos_id, dtype=torch.long, device=dev)
            pos0 = torch.zeros(1, dtype=torch.long, device=dev)
            p0 = self._run_step_on_indices(idx0, bos0, pos0, full_batch=(batch_size == 1))
            self._cur_probs[:] = p0.expand(batch_size, self.vocab_size)
            for l_idx in range(cfg.n_layers):
                self._k_caches[l_idx][:, :, 0, :] = self._k_caches[l_idx][0:1, :, 0, :].expand(batch_size, H, D)
                self._v_caches[l_idx][:, :, 0, :] = self._v_caches[l_idx][0:1, :, 0, :].expand(batch_size, H, D)
            self._step_pos.fill_(1)  # Next observed token w_0 enters at absolute pos = 1 (ring slot 1)!

    @torch.no_grad()
    def step_predict_batch(self, active_idx: np.ndarray) -> np.ndarray:
        """Return float32 (len(active_idx), V) predicting next token w_t for active docs."""
        assert self._cur_probs is not None
        idx_np = np.asarray(active_idx, dtype=np.int64)
        B_act = len(idx_np)
        if B_act == 0:
            return np.empty((0, self.vocab_size), dtype=np.float32)
        if B_act == self._batch_size and np.array_equal(idx_np, np.arange(B_act, dtype=np.int64)):
            return self._cur_probs.cpu().numpy().astype(np.float32)
        idx_t = torch.from_numpy(idx_np).to(self.device)
        return self._cur_probs.index_select(0, idx_t).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def step_observe_batch(self, active_idx: np.ndarray, tokens: np.ndarray) -> None:
        """Observe newly decoded token w_t and compute next-step predictions w_{t+1}."""
        assert self._step_pos is not None and self._cur_probs is not None
        idx_np = np.asarray(active_idx, dtype=np.int64)
        tok_np = np.asarray(tokens, dtype=np.int64)
        B_act = len(idx_np)
        if B_act == 0:
            return
        full_batch = (
            B_act == self._batch_size
            and np.array_equal(idx_np, np.arange(B_act, dtype=np.int64))
        )
        idx_t = torch.from_numpy(idx_np).to(self.device)
        tok_t = torch.from_numpy(tok_np).to(self.device)
        pos = self._step_pos if full_batch else self._step_pos.index_select(0, idx_t)
        p_next = self._run_step_on_indices(idx_t, tok_t, pos, full_batch=full_batch)
        if full_batch:
            self._cur_probs.copy_(p_next)
            self._step_pos.add_(1)
        else:
            self._cur_probs.index_copy_(0, idx_t, p_next)
            self._step_pos.index_copy_(0, idx_t, pos + 1)
