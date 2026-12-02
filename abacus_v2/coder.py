"""Deterministic 64-bit-state multi-symbol 24-bit-CDF range coder & fail-closed certification.

Uses a 56-bit carry-propagating range coder inside uint64:
- CDF_BITS = 24, CDF_TOTAL = 1 << 24 = 16,777,216
- TOP = 1 << 48, so before every symbol range >= 2^48 and step = range >> 24 >= 2^24.
- Zero underflow, zero 64-bit overflow (low < 2^57, bit 56 is carry), exact bit-for-bit
  round-trip decoding across arbitrary symbol distributions and vocabulary sizes.
"""

from __future__ import annotations

import hashlib
import math
import struct
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numba
import numpy as np

if TYPE_CHECKING:
    from .bpe import ByteBPE
    from .eval_harness import Predictor

CDF_BITS: int = 24
CDF_TOTAL: int = 1 << CDF_BITS  # 16,777,216
ARCHIVE_MAGIC: bytes = b"ABV2"
CERT_FAIL_EXIT_CODE: int = 70

_TOP = np.uint64(1 << 48)
_MASK48 = np.uint64((1 << 48) - 1)
_INIT_RANGE = np.uint64(1 << 56)


class CertificationError(RuntimeError):
    """Raised on any round-trip decode or contract failure (CLI must exit 70)."""

    exit_code: int = CERT_FAIL_EXIT_CODE


@dataclass
class CertResult:
    passed: bool
    n_docs: int
    total_tokens: int
    total_bytes: int
    header_bytes: int
    stream_bytes: int
    compressed_bytes: int
    bits_per_byte: float
    nats_per_byte: float
    model_nats_per_byte: float
    cdf_nats_per_byte: float
    token_ppl: float
    encode_secs: float
    decode_secs: float
    archive_sha256: str
    probe_max_abs_diff: float
    doc_token_nats: list[np.ndarray]
    archive_bytes: bytes | None = None


_INF = math.inf


@numba.njit(cache=True)
def _probs_to_cdf_row(row_in: np.ndarray, row_out: np.ndarray) -> None:
    V = len(row_in)
    rem = float(CDF_TOTAL - V)
    s = 0.0
    for v in range(V):
        val = float(row_in[v])
        if val > 0.0 and val < _INF:
            s += val

    row_out[0] = np.int32(0)
    if s <= 0.0:
        inv_v = 1.0 / float(V)
        c_base = np.int64(1) + np.int64(inv_v * rem)
        leftover = np.int64(CDF_TOTAL) - c_base * np.int64(V)
        acc = c_base + leftover
        row_out[1] = np.int32(acc)
        for v in range(1, V):
            acc += c_base
            row_out[v + 1] = np.int32(acc)
        return

    inv_s = 1.0 / s
    best_idx = 0
    best_p = -1.0
    acc = np.int64(0)
    for v in range(V):
        val = float(row_in[v])
        if val > 0.0 and val < _INF:
            p = val * inv_s
        else:
            p = 0.0
        if p > best_p:
            best_p = p
            best_idx = v
        c = np.int64(1) + np.int64(p * rem)
        acc += c
        row_out[v + 1] = np.int32(acc)

    leftover = np.int32(np.int64(CDF_TOTAL) - acc)
    if leftover != 0:
        for v in range(best_idx + 1, V + 1):
            row_out[v] += leftover


@numba.njit(parallel=True, cache=True)
def _probs_to_cdf_2d_par(probs: np.ndarray, out_cdf: np.ndarray) -> None:
    B = probs.shape[0]
    for b in numba.prange(B):
        _probs_to_cdf_row(probs[b], out_cdf[b])


@numba.njit(cache=True)
def _probs_to_cdf_2d_seq(probs: np.ndarray, out_cdf: np.ndarray) -> None:
    B = probs.shape[0]
    for b in range(B):
        _probs_to_cdf_row(probs[b], out_cdf[b])


def probs_to_cdf(probs: np.ndarray) -> np.ndarray:
    """Convert probability vector (V,) or batch (B, V) to exact int32 CDF summing to 2^24."""
    arr = np.asarray(probs)
    if arr.ndim == 1:
        v = arr.shape[0]
        if v < 1 or v > CDF_TOTAL:
            raise ValueError(f"Vocabulary size {v} out of valid range [1, {CDF_TOTAL}]")
        out = np.empty(v + 1, dtype=np.int32)
        _probs_to_cdf_row(np.ascontiguousarray(arr), out)
        return out
    if arr.ndim == 2:
        b, v = arr.shape
        if v < 1 or v > CDF_TOTAL:
            raise ValueError(f"Vocabulary size {v} out of valid range [1, {CDF_TOTAL}]")
        out = np.empty((b, v + 1), dtype=np.int32)
        if b > 0:
            c_arr = np.ascontiguousarray(arr)
            if b >= 8:
                _probs_to_cdf_2d_par(c_arr, out)
            else:
                _probs_to_cdf_2d_seq(c_arr, out)
        return out
    raise ValueError(f"probs_to_cdf expects 1D or 2D array, got shape {arr.shape}")


@numba.njit(cache=True)
def _buf_append(buf: np.ndarray, pos: np.int64, byte_val: np.uint8) -> tuple[np.ndarray, np.int64]:
    if pos >= len(buf):
        nb = np.empty(len(buf) * 2, dtype=np.uint8)
        nb[: len(buf)] = buf
        buf = nb
    buf[pos] = byte_val
    return buf, pos + 1


@numba.njit(cache=True)
def _shift_low(
    low: np.uint64,
    cache: np.int32,
    ff_num: np.int64,
    buf: np.ndarray,
    buf_pos: np.int64,
) -> tuple[np.uint64, np.int32, np.int64, np.ndarray, np.int64]:
    carry = np.uint32(low >> np.uint64(56))
    byte_val = np.int32((low >> np.uint64(48)) & np.uint64(0xFF))
    if cache < 0:
        # First byte emitted: invariant low + range <= 2^56 guarantees carry == 0.
        cache = byte_val
    elif carry != 0 or byte_val < 0xFF:
        buf, buf_pos = _buf_append(buf, buf_pos, np.uint8((cache + np.int32(carry)) & 0xFF))
        fill = np.uint8(0x00 if carry != 0 else 0xFF)
        if ff_num > 0:
            need = buf_pos + ff_num
            if need > len(buf):
                new_cap = len(buf) * 2
                while new_cap < need:
                    new_cap *= 2
                nb = np.empty(new_cap, dtype=np.uint8)
                nb[:buf_pos] = buf[:buf_pos]
                buf = nb
            for _ in range(ff_num):
                buf[buf_pos] = fill
                buf_pos += 1
        cache = byte_val
        ff_num = np.int64(0)
    else:
        ff_num += 1
    low = (low & _MASK48) << np.uint64(8)
    return low, cache, ff_num, buf, buf_pos


@numba.njit(cache=True)
def _encode_one(
    lo_c: np.int32,
    hi_c: np.int32,
    low: np.uint64,
    rng: np.uint64,
    cache: np.int32,
    ff_num: np.int64,
    buf: np.ndarray,
    buf_pos: np.int64,
) -> tuple[np.uint64, np.uint64, np.int32, np.int64, np.ndarray, np.int64]:
    step = rng >> np.uint64(CDF_BITS)
    low = low + step * np.uint64(lo_c)
    rng = step * np.uint64(hi_c - lo_c)
    while rng < _TOP:
        low, cache, ff_num, buf, buf_pos = _shift_low(low, cache, ff_num, buf, buf_pos)
        rng = rng << np.uint64(8)
    return low, rng, cache, ff_num, buf, buf_pos


@numba.njit(cache=True)
def _encode_batch_numba(
    syms: np.ndarray,
    cdfs: np.ndarray,
    low: np.uint64,
    rng: np.uint64,
    cache: np.int32,
    ff_num: np.int64,
    buf: np.ndarray,
    buf_pos: np.int64,
) -> tuple[np.uint64, np.uint64, np.int32, np.int64, np.ndarray, np.int64]:
    B = len(syms)
    # Pre-ensure enough buffer space for worst-case 4 bytes/symbol + existing pending ff_num
    need_cap = buf_pos + ff_num + np.int64(B) * np.int64(5) + np.int64(64)
    if need_cap > len(buf):
        new_cap = len(buf) * 2
        while new_cap < need_cap:
            new_cap *= 2
        nb = np.empty(new_cap, dtype=np.uint8)
        nb[:buf_pos] = buf[:buf_pos]
        buf = nb

    for i in range(B):
        s = syms[i]
        lo_c = cdfs[i, s]
        hi_c = cdfs[i, s + 1]
        step = rng >> np.uint64(CDF_BITS)
        low = low + step * np.uint64(lo_c)
        rng = step * np.uint64(hi_c - lo_c)
        while rng < _TOP:
            carry = np.uint32(low >> np.uint64(56))
            byte_val = np.int32((low >> np.uint64(48)) & np.uint64(0xFF))
            if cache < 0:
                cache = byte_val
            elif carry != 0 or byte_val < 0xFF:
                buf[buf_pos] = np.uint8((cache + np.int32(carry)) & 0xFF)
                buf_pos += 1
                if ff_num > 0:
                    fill = np.uint8(0x00 if carry != 0 else 0xFF)
                    for _ in range(ff_num):
                        buf[buf_pos] = fill
                        buf_pos += 1
                    ff_num = np.int64(0)
                cache = byte_val
            else:
                ff_num += 1
            low = (low & _MASK48) << np.uint64(8)
            rng = rng << np.uint64(8)
    return low, rng, cache, ff_num, buf, buf_pos


@numba.njit(cache=True)
def _probs_to_cdf_checked_row(
    row_in: np.ndarray, row_out: np.ndarray, sum_tol: float
) -> tuple[np.int32, float]:
    """Validate finite >= 0 and |sum - 1| <= sum_tol while converting row to exact int32 CDF."""
    V = len(row_in)
    rem = float(CDF_TOTAL - V)
    s = 0.0
    for v in range(V):
        val = float(row_in[v])
        if not (val >= 0.0 and val < _INF):
            return np.int32(1), val
        s += val
    if abs(s - 1.0) > sum_tol:
        return np.int32(2), s

    inv_s = 1.0 / s
    best_idx = 0
    best_p = -1.0
    acc = np.int64(0)
    row_out[0] = np.int32(0)
    for v in range(V):
        p = float(row_in[v]) * inv_s
        if p > best_p:
            best_p = p
            best_idx = v
        c = np.int64(1) + np.int64(p * rem)
        acc += c
        row_out[v + 1] = np.int32(acc)

    leftover = np.int32(np.int64(CDF_TOTAL) - acc)
    if leftover != 0:
        for v in range(best_idx + 1, V + 1):
            row_out[v] += leftover
    return np.int32(0), 0.0


@numba.njit(parallel=True, cache=True)
def _probs_to_cdf_checked_par(
    probs: np.ndarray, out_cdf: np.ndarray, sum_tol: float, err_code: np.ndarray, err_val: np.ndarray
) -> None:
    B = probs.shape[0]
    for b in numba.prange(B):
        ec, ev = _probs_to_cdf_checked_row(probs[b], out_cdf[b], sum_tol)
        err_code[b] = ec
        err_val[b] = ev


@numba.njit(cache=True)
def _probs_to_cdf_checked_seq(
    probs: np.ndarray, out_cdf: np.ndarray, sum_tol: float, err_code: np.ndarray, err_val: np.ndarray
) -> None:
    B = probs.shape[0]
    for b in range(B):
        ec, ev = _probs_to_cdf_checked_row(probs[b], out_cdf[b], sum_tol)
        err_code[b] = ec
        err_val[b] = ev


def _probs_to_cdf_strict(probs: np.ndarray, sum_tol: float = 1e-3) -> tuple[np.ndarray, int, int, float]:
    b, v = probs.shape
    out = np.empty((b, v + 1), dtype=np.int32)
    err_code = np.zeros(b, dtype=np.int32)
    err_val = np.zeros(b, dtype=np.float64)
    if b >= 8:
        _probs_to_cdf_checked_par(probs, out, sum_tol, err_code, err_val)
    elif b > 0:
        _probs_to_cdf_checked_seq(probs, out, sum_tol, err_code, err_val)
    bad = np.nonzero(err_code != 0)[0]
    if len(bad) > 0:
        r = int(bad[0])
        return out, r, int(err_code[r]), float(err_val[r])
    return out, -1, 0, 0.0


@numba.njit(cache=True)
def _extract_step_nlls_numba(
    probs: np.ndarray, cdfs: np.ndarray, syms: np.ndarray, out_coded_nll: np.ndarray
) -> tuple[float, float]:
    """Record exact bitstream-certified coded c_nll per token; also accumulate raw model NLL."""
    B = len(syms)
    inv_cdf = 1.0 / float(CDF_TOTAL)
    sum_m = 0.0
    sum_c = 0.0
    for j in range(B):
        s = syms[j]
        c_cnt = int(cdfs[j, s + 1] - cdfs[j, s])
        c_nll = -math.log(float(c_cnt) * inv_cdf)
        p_raw = float(probs[j, s])
        if p_raw > 0.0 and p_raw < _INF:
            m_nll = -math.log(p_raw)
        else:
            m_nll = c_nll
        out_coded_nll[j] = c_nll
        sum_m += m_nll
        sum_c += c_nll
    return sum_m, sum_c


@numba.njit(cache=True)
def _finish_numba(
    low: np.uint64,
    cache: np.int32,
    ff_num: np.int64,
    buf: np.ndarray,
    buf_pos: np.int64,
) -> tuple[np.ndarray, np.int64]:
    for _ in range(7):
        low, cache, ff_num, buf, buf_pos = _shift_low(low, cache, ff_num, buf, buf_pos)
    if cache >= 0:
        buf, buf_pos = _buf_append(buf, buf_pos, np.uint8(cache & 0xFF))
    if ff_num > 0:
        for _ in range(ff_num):
            buf, buf_pos = _buf_append(buf, buf_pos, np.uint8(0xFF))
    return buf, buf_pos


@numba.njit(cache=True)
def _decode_one(
    cdf: np.ndarray,
    code: np.uint64,
    rng: np.uint64,
    src: np.ndarray,
    src_pos: np.int64,
) -> tuple[np.int32, np.uint64, np.uint64, np.int64]:
    v = len(cdf) - 1
    step = rng >> np.uint64(CDF_BITS)
    target = code // step
    if target >= np.uint64(CDF_TOTAL):
        target = np.uint64(CDF_TOTAL - 1)
    t32 = np.int32(target)

    # Binary search for unique sym with cdf[sym] <= t32 < cdf[sym + 1]
    lo = np.int32(0)
    hi = np.int32(v)
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if cdf[mid] <= t32:
            lo = mid
        else:
            hi = mid
    sym = lo

    lo_c = cdf[sym]
    hi_c = cdf[sym + 1]
    code = code - step * np.uint64(lo_c)
    rng = step * np.uint64(hi_c - lo_c)
    src_len = len(src)
    while rng < _TOP:
        b = np.uint64(src[src_pos]) if src_pos < src_len else np.uint64(0)
        src_pos += 1
        code = (code << np.uint64(8)) | b
        rng = rng << np.uint64(8)
    return sym, code, rng, src_pos


@numba.njit(cache=True)
def _decode_batch_numba(
    cdfs: np.ndarray,
    out_syms: np.ndarray,
    code: np.uint64,
    rng: np.uint64,
    src: np.ndarray,
    src_pos: np.int64,
) -> tuple[np.uint64, np.uint64, np.int64]:
    B = cdfs.shape[0]
    for i in range(B):
        sym, code, rng, src_pos = _decode_one(cdfs[i], code, rng, src, src_pos)
        out_syms[i] = sym
    return code, rng, src_pos


class RangeEncoder:
    """Deterministic 64-bit-state multi-symbol 24-bit-CDF range encoder."""

    def __init__(self, initial_capacity: int = 65536) -> None:
        self._low = np.uint64(0)
        self._rng = _INIT_RANGE
        self._cache = np.int32(-1)
        self._ff_num = np.int64(0)
        self._buf = np.empty(max(1024, initial_capacity), dtype=np.uint8)
        self._buf_pos = np.int64(0)
        self._finished = False

    def encode_symbol(self, sym: int, cdf: np.ndarray) -> None:
        if self._finished:
            raise RuntimeError("RangeEncoder already finished")
        s = int(sym)
        if s < 0 or s + 1 >= len(cdf):
            raise ValueError(f"Symbol {s} out of range for CDF of len {len(cdf)}")
        lo_c = np.int32(cdf[s])
        hi_c = np.int32(cdf[s + 1])
        if not (0 <= lo_c < hi_c <= CDF_TOTAL):
            raise ValueError(f"Invalid CDF interval [{lo_c}, {hi_c}) for symbol {s}")
        (
            self._low,
            self._rng,
            self._cache,
            self._ff_num,
            self._buf,
            self._buf_pos,
        ) = _encode_one(
            lo_c,
            hi_c,
            self._low,
            self._rng,
            self._cache,
            self._ff_num,
            self._buf,
            self._buf_pos,
        )

    def encode_batch(self, syms: np.ndarray, cdfs: np.ndarray) -> None:
        if self._finished:
            raise RuntimeError("RangeEncoder already finished")
        s_arr = np.ascontiguousarray(syms, dtype=np.int32)
        c_arr = np.ascontiguousarray(cdfs, dtype=np.int32)
        if len(s_arr) == 0:
            return
        (
            self._low,
            self._rng,
            self._cache,
            self._ff_num,
            self._buf,
            self._buf_pos,
        ) = _encode_batch_numba(
            s_arr,
            c_arr,
            self._low,
            self._rng,
            self._cache,
            self._ff_num,
            self._buf,
            self._buf_pos,
        )

    def finish(self) -> bytes:
        if self._finished:
            raise RuntimeError("RangeEncoder already finished")
        self._finished = True
        self._buf, self._buf_pos = _finish_numba(
            self._low, self._cache, self._ff_num, self._buf, self._buf_pos
        )
        return self._buf[: int(self._buf_pos)].tobytes()


class RangeDecoder:
    """Deterministic 64-bit-state multi-symbol 24-bit-CDF range decoder."""

    def __init__(self, payload: bytes) -> None:
        self._src = np.ascontiguousarray(np.frombuffer(payload, dtype=np.uint8))
        self._src_pos = np.int64(0)
        self._rng = _INIT_RANGE
        code = np.uint64(0)
        n = len(self._src)
        for _ in range(7):
            b = np.uint64(self._src[self._src_pos]) if self._src_pos < n else np.uint64(0)
            self._src_pos += 1
            code = (code << np.uint64(8)) | b
        self._code = code

    def decode_symbol(self, cdf: np.ndarray) -> int:
        c_arr = np.ascontiguousarray(cdf, dtype=np.int32)
        sym, self._code, self._rng, self._src_pos = _decode_one(
            c_arr, self._code, self._rng, self._src, self._src_pos
        )
        return int(sym)

    def decode_batch(self, cdfs: np.ndarray) -> np.ndarray:
        c_arr = np.ascontiguousarray(cdfs, dtype=np.int32)
        out = np.empty(c_arr.shape[0], dtype=np.int32)
        if c_arr.shape[0] == 0:
            return out
        self._code, self._rng, self._src_pos = _decode_batch_numba(
            c_arr, out, self._code, self._rng, self._src, self._src_pos
        )
        return out


def pack_archive(doc_lens: Sequence[int], stream_bytes: bytes) -> bytes:
    n_docs = len(doc_lens)
    header = struct.pack(f"<4sI{n_docs}I", ARCHIVE_MAGIC, n_docs, *[int(x) for x in doc_lens])
    return header + stream_bytes


def unpack_archive(archive: bytes) -> tuple[list[int], bytes, int]:
    if len(archive) < 8:
        raise CertificationError("Archive truncated before magic/n_docs header")
    magic, n_docs = struct.unpack_from("<4sI", archive, 0)
    if magic != ARCHIVE_MAGIC:
        raise CertificationError(f"Invalid archive magic: {magic!r} (expected {ARCHIVE_MAGIC!r})")
    header_bytes = 8 + 4 * n_docs
    if len(archive) < header_bytes:
        raise CertificationError("Archive truncated inside doc length table")
    doc_lens = list(struct.unpack_from(f"<{n_docs}I", archive, 8))
    return doc_lens, archive[header_bytes:], header_bytes


def decode_archive(archive: bytes, predictor: Predictor) -> list[np.ndarray]:
    """Decode token sequences strictly from compressed archive bytes (zero access to originals)."""
    doc_lens, payload, _ = unpack_archive(archive)
    n_docs = len(doc_lens)
    max_len = max(doc_lens) if doc_lens else 0
    decoded_docs = [np.empty(L, dtype=np.int32) for L in doc_lens]
    if n_docs == 0 or max_len == 0:
        return decoded_docs

    decoder = RangeDecoder(payload)
    predictor.reset_batch(n_docs)
    lens_arr = np.asarray(doc_lens, dtype=np.int32)

    for step in range(max_len):
        active_idx = np.nonzero(lens_arr > step)[0].astype(np.int32)
        probs = np.asarray(predictor.step_predict_batch(active_idx), dtype=np.float32)
        cdfs = probs_to_cdf(probs)
        syms = decoder.decode_batch(cdfs)
        for j in range(len(active_idx)):
            decoded_docs[int(active_idx[j])][step] = syms[j]
        predictor.step_observe_batch(active_idx, syms)
    return decoded_docs


def certify_round_trip(
    docs: Sequence[np.ndarray],
    raw_docs: Sequence[bytes],
    predictor: Predictor,
    bpe: ByteBPE,
    *,
    verify_probe_docs: int = 2,
    probe_atol: float = 1e-5,
    strict_probe_cdf: bool | None = None,
    return_archive: bool = False,
) -> CertResult:
    """Encode all docs in parallel lockstep, decode strictly from bytes, fail-closed on any mismatch."""
    if len(docs) != len(raw_docs):
        raise CertificationError(f"docs length {len(docs)} != raw_docs length {len(raw_docs)}")
    n_docs = len(docs)
    doc_arrays = [np.ascontiguousarray(d, dtype=np.int32) for d in docs]
    doc_lens = [int(len(d)) for d in doc_arrays]
    total_tokens = int(sum(doc_lens))
    total_bytes = int(sum(len(r) for r in raw_docs))
    if total_bytes <= 0 or total_tokens <= 0:
        raise CertificationError("Cannot certify empty corpus")

    # Select probe docs (first + last up to verify_probe_docs) to verify batch vs stream consistency.
    probe_indices: list[int] = []
    if verify_probe_docs > 0 and n_docs > 0:
        probe_indices.append(0)
        if verify_probe_docs >= 2 and n_docs > 1:
            probe_indices.append(n_docs - 1)
        for idx in range(1, n_docs - 1):
            if len(probe_indices) >= verify_probe_docs:
                break
            probe_indices.append(idx)
    probe_set = set(probe_indices)
    probe_stream_probs: dict[int, list[np.ndarray]] = {i: [] for i in probe_indices}

    # --- ENCODE PASS ---
    t_enc0 = time.perf_counter()
    encoder = RangeEncoder(initial_capacity=max(65536, total_bytes // 4))
    predictor.reset_batch(n_docs)
    lens_arr = np.asarray(doc_lens, dtype=np.int32)
    max_len = max(doc_lens)

    doc_token_nats = [np.empty(L, dtype=np.float64) for L in doc_lens]
    total_model_nats = 0.0
    total_cdf_nats = 0.0

    for step in range(max_len):
        active_idx = np.nonzero(lens_arr > step)[0].astype(np.int32)
        probs = np.ascontiguousarray(predictor.step_predict_batch(active_idx), dtype=np.float32)
        if probs.ndim != 2 or probs.shape[0] != len(active_idx) or probs.shape[1] != bpe.vocab_size:
            raise CertificationError(
                f"step_predict_batch returned shape {probs.shape}, expected ({len(active_idx)}, {bpe.vocab_size})"
            )
        cdfs, bad_row, bad_code, bad_val = _probs_to_cdf_strict(probs, 1e-3)
        if bad_row >= 0:
            doc_id = int(active_idx[bad_row])
            if bad_code == 1:
                raise CertificationError(
                    f"Invalid probability value {bad_val} in doc {doc_id} at step {step}"
                )
            raise CertificationError(
                f"Unnormalized probability row in doc {doc_id} at step {step}: sum={bad_val:.6f} (tol=1e-3)"
            )
        syms = np.array([doc_arrays[int(b)][step] for b in active_idx], dtype=np.int32)
        if int(syms.min()) < 0 or int(syms.max()) >= bpe.vocab_size:
            raise CertificationError(f"Token out of vocab range [0, {bpe.vocab_size}) at step {step}")

        step_coded_nll = np.empty(len(active_idx), dtype=np.float64)
        sm, sc = _extract_step_nlls_numba(probs, cdfs, syms, step_coded_nll)
        total_model_nats += sm
        total_cdf_nats += sc
        for j in range(len(active_idx)):
            b = int(active_idx[j])
            doc_token_nats[b][step] = step_coded_nll[j]
            if b in probe_set:
                probe_stream_probs[b].append(probs[j].copy())

        encoder.encode_batch(syms, cdfs)
        predictor.step_observe_batch(active_idx, syms)

    stream_bytes = encoder.finish()
    archive = pack_archive(doc_lens, stream_bytes)
    header_bytes = len(archive) - len(stream_bytes)
    encode_secs = time.perf_counter() - t_enc0

    # --- PROBE EQUIVALENCE CHECK (predict_doc_probs vs step_predict_batch) ---
    if strict_probe_cdf is None:
        dev = str(getattr(predictor, "device", "cpu")).lower()
        strict_probe_cdf = not dev.startswith("cuda")

    probe_max_abs_diff = 0.0
    for idx in probe_indices:
        p_doc = np.asarray(predictor.predict_doc_probs(doc_arrays[idx]), dtype=np.float32)
        p_str = np.stack(probe_stream_probs[idx], axis=0)
        if p_doc.shape != p_str.shape:
            raise CertificationError(
                f"Probe doc {idx} shape mismatch: predict_doc_probs {p_doc.shape} vs stream {p_str.shape}"
            )
        diff = float(np.max(np.abs(p_doc.astype(np.float64) - p_str.astype(np.float64))))
        if diff > probe_max_abs_diff:
            probe_max_abs_diff = diff
        if not np.allclose(p_doc, p_str, atol=probe_atol, rtol=0.0):
            raise CertificationError(
                f"Probe doc {idx} batch-vs-stream prob mismatch: max_abs_diff={diff:.3e} > {probe_atol:.3e}"
            )
        if strict_probe_cdf:
            if not np.array_equal(probs_to_cdf(p_doc), probs_to_cdf(p_str)):
                raise CertificationError(
                    f"Probe doc {idx} exact CDF mismatch between predict_doc_probs and step_predict_batch"
                )

    # --- DECODE PASS (FROM SCRATCH, STRICTLY FROM ARCHIVE BYTES) ---
    t_dec0 = time.perf_counter()
    decoded_docs = decode_archive(archive, predictor)
    decode_secs = time.perf_counter() - t_dec0

    if len(decoded_docs) != n_docs:
        raise CertificationError(f"Decoded {len(decoded_docs)} docs, expected {n_docs}")
    for i in range(n_docs):
        if not np.array_equal(decoded_docs[i], doc_arrays[i]):
            mismatch = np.nonzero(decoded_docs[i] != doc_arrays[i])[0]
            first_pos = int(mismatch[0]) if len(mismatch) > 0 else -1
            raise CertificationError(
                f"ROUND TRIP FAILED: token mismatch in doc {i} at token {first_pos} "
                f"(decoded={decoded_docs[i][first_pos] if first_pos >= 0 else 'len'}, "
                f"expected={doc_arrays[i][first_pos] if first_pos >= 0 else 'len'})"
            )
        decoded_raw = bpe.decode(decoded_docs[i])
        if decoded_raw != raw_docs[i]:
            raise CertificationError(
                f"ROUND TRIP FAILED: byte mismatch in doc {i} "
                f"(decoded {len(decoded_raw)} B vs expected {len(raw_docs[i])} B)"
            )

    compressed_bytes = len(archive)
    bits_per_byte = (compressed_bytes * 8.0) / float(total_bytes)
    nats_per_byte = bits_per_byte * math.log(2.0)
    archive_sha256 = hashlib.sha256(archive).hexdigest()

    return CertResult(
        passed=True,
        n_docs=n_docs,
        total_tokens=total_tokens,
        total_bytes=total_bytes,
        header_bytes=header_bytes,
        stream_bytes=len(stream_bytes),
        compressed_bytes=compressed_bytes,
        bits_per_byte=bits_per_byte,
        nats_per_byte=nats_per_byte,
        model_nats_per_byte=total_model_nats / float(total_bytes),
        cdf_nats_per_byte=total_cdf_nats / float(total_bytes),
        token_ppl=math.exp(total_cdf_nats / float(total_tokens)),
        encode_secs=encode_secs,
        decode_secs=decode_secs,
        archive_sha256=archive_sha256,
        probe_max_abs_diff=probe_max_abs_diff,
        doc_token_nats=doc_token_nats,
        archive_bytes=archive if return_archive else None,
    )
