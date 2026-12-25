"""kquants.py - numpy codecs for the GGUF block types that carry the edited tensors of Unsloth's Qwen4-35B-A3B GGUFs:
Q8_0 (the dense projections), Q4_K / Q5_K / Q6_K (the routed experts' down projection).

Layouts are llama.cpp's (the decoders follow Strata's tools/strata_quants.py, which is bit-identical to gguf-py):
  Q8_0  32 weights,  34 B: fp16 d, int8 q[32]                      y = d * q
  Q4_K 256 weights, 144 B: fp16 d, fp16 dmin, 12 B of eight 6-bit scales and eight 6-bit mins, 128 B of nibbles:
                            eight sub-blocks of 32, the low nibbles of each 32-byte group first   y = d * s * q - dmin * m, q in 0..15
  Q5_K 256 weights, 176 B: as Q4_K with 32 B of fifth bits before the nibbles                   q in 0..31
                            (bit j of byte i of the fifth bits belongs to weight i of sub-block j)
  Q6_K 256 weights, 210 B: 128 B low nibbles, 64 B high bit pairs, int8 scale[16], fp16 d: sixteen sub-blocks of 16
                                                                                               y = d * s * (q - 32), q in 0..63 (the codes cover -32..31)
The encoders are least-squares round-to-nearest with a few refinement passes.  They reproduce their own output
(decode(encode(decode(x))) == decode(x)); test_kquants.py checks that on the real tensors.
"""
from __future__ import annotations

import numpy as np

BLOCK = {"Q8_0": (32, 34), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210)}
f32 = np.float32
f16 = np.float16


def _f32(h):
    return np.ascontiguousarray(h).view("<f2").astype(f32)


def _f16_bytes(h):
    return np.ascontiguousarray(h.astype(f16)).view(np.uint8).reshape(-1, 2)


def _r(x):
    """round half away from zero, as llama.cpp's roundf"""
    return np.trunc(x + np.copysign(f32(0.5), x))


def _pack_scales(s, m):
    """eight scales and eight mins in 0..63 ([n, 8] each) -> the 12 B of a Q4_K / Q5_K block."""
    s = s.astype(np.uint8)
    m = m.astype(np.uint8)
    d4 = (s[:, :4] & 0x3F) | ((s[:, 4:] & 0x30) << 2)
    m4 = (m[:, :4] & 0x3F) | ((m[:, 4:] & 0x30) << 2)
    md = (s[:, 4:] & 0x0F) | ((m[:, 4:] & 0x0F) << 4)
    return np.concatenate([d4, m4, md], axis=1)


def _unpack_scales(sc):
    d, m, md = sc[:, 0:4], sc[:, 4:8], sc[:, 8:12]
    s = np.concatenate([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], axis=1)
    mn = np.concatenate([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], axis=1)
    return s, mn


def _pack_nibbles(low):
    """low nibbles [n, 8, 32] (sub-blocks of 32) -> 128 B: sub-block 2g in the low nibbles of group g, 2g+1 in the high"""
    n = low.shape[0]
    qs = np.empty((n, 4, 32), dtype=np.uint8)
    for g in range(4):
        qs[:, g, :] = low[:, 2 * g, :] | (low[:, 2 * g + 1, :] << 4)
    return qs.reshape(n, 128)


# ----------------------------------------------------------------------------------------------------------- decode
def decode(raw: np.ndarray, name: str) -> np.ndarray:
    """block bytes -> float32 values, in file order."""
    _bs, bb = BLOCK[name]
    b = np.ascontiguousarray(raw, dtype=np.uint8).reshape(-1, bb)
    n = b.shape[0]
    if name == "Q8_0":
        return (np.ascontiguousarray(b[:, 2:]).view(np.int8).astype(f32) * _f32(b[:, :2])).reshape(-1)
    if name in ("Q4_K", "Q5_K"):
        d, dmin = _f32(b[:, :2]).reshape(-1), _f32(b[:, 2:4]).reshape(-1)
        s, m = _unpack_scales(b[:, 4:16])
        dd = (d[:, None] * s.astype(f32))[:, :, None]              # [n, 8, 1]
        dm = (dmin[:, None] * m.astype(f32))[:, :, None]
        qs = b[:, 16:] if name == "Q4_K" else b[:, 48:]
        lo = ((qs.reshape(n, 4, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, 8, 32)
        if name == "Q5_K":
            hb = ((b[:, 16:48].reshape(n, 1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)) & np.uint8(1)).reshape(n, 8, 32)
            lo = lo | (hb << np.uint8(4))
        return (dd * lo.astype(f32) - dm).reshape(-1)
    if name == "Q6_K":
        ql, qh, sc = b[:, :128], b[:, 128:192], b[:, 192:208]
        d = _f32(b[:, 208:]).reshape(-1)
        lo = ((ql.reshape(n, 2, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, 8, 32)
        hi = ((qh.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & np.uint8(0x03)).reshape(n, 8, 32)
        q = ((lo | (hi << np.uint8(4))).astype(np.int8).astype(np.int16) - 32).astype(f32)
        dl = (d[:, None] * sc.view(np.int8).astype(f32))[:, :, None]      # [n, 16, 1]
        return (dl * q.reshape(n, 16, 16)).reshape(-1)
    raise ValueError(name)


# ----------------------------------------------------------------------------------------------------------- encode
def _encode_q8_0(wb):
    """wb [n, 32] -> bytes [n, 34]"""
    n = wb.shape[0]
    rows = np.arange(n)
    ax = np.abs(wb)
    idx = ax.argmax(axis=1)
    largest = ax[rows, idx]
    pos = largest > 0
    d = np.where(pos, largest / f32(127.0), f32(0.0)).astype(f16)
    # Match llama.cpp quantize_row_q8_0_ref: compute inv = 127.0 / amax in FP32 before casting d to FP16
    inv = np.where(pos, f32(127.0) / np.where(pos, largest, f32(1.0)), f32(0.0))[:, None]
    q = np.clip(_r(wb * inv), -127, 127)
    x0 = wb[rows, idx]
    bad = (x0 * q[rows, idx] <= 0) & pos                     # the largest value lost its sign or was clamped: fit the scale to the codes
    if bad.any():
        sx = (wb * q).sum(axis=1)
        sy = (q * q).sum(axis=1)
        d2 = np.where(sy > 0, sx / np.maximum(sy, 1e-30), f32(1e-5)).astype(f16)
        d2 = np.where(d2 == 0, f16(1e-5), d2).astype(f16)
        d = np.where(bad, d2, d).astype(f16)
        d32b = d.astype(f32)
        q = np.where(bad[:, None], np.clip(_r(wb / d32b[:, None]), -127, 127), q)
    out = np.empty((n, 34), dtype=np.uint8)
    out[:, :2] = _f16_bytes(d)
    out[:, 2:] = q.astype(np.int8).view(np.uint8)
    return out


def _encode_q6_k(wb, rounds=3):
    """wb [n, 256] -> bytes [n, 210].  d is chosen so the largest 16-group starts with an int8 scale near 112: the least-squares
    rounds may move it by a few percent either way without reaching the int8 limit."""
    n = wb.shape[0]
    xg = wb.reshape(n, 16, 16)
    amax = np.abs(wb).max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        d32 = np.maximum(np.where(amax > 0, amax / f32(32.0 * 112.0), f32(1.0)), f32(5.96e-8))     # the smallest fp16 subnormal
    d = d32.astype(f16)
    d32 = d.astype(f32)
    samp = np.abs(xg).max(axis=2)                            # [n, 16]
    s = np.clip(_r(samp / (f32(32.0) * d32[:, None])), 1, 127)
    for _ in range(rounds):
        a = (d32[:, None] * s)[:, :, None]                   # [n, 16, 1]
        l = np.clip(_r(xg / a), -32, 31)
        den = (l * l).sum(axis=2)
        num = (xg * l).sum(axis=2)
        s = np.where(den > 0, _r(num / np.maximum(den, 1e-30) / d32[:, None]), s)
        s = np.clip(s, 1, 127)
    # a least-squares scale fitted to clipped codes is too small to hold the largest weight: try the neighbouring integer scales
    # with their real (clipped) codes and keep the one with the least squared error
    best_err = best_l = best_s = None
    for ds in (-2, -1, 0, 1, 2):
        sc = np.clip(s + ds, 1, 127).astype(f32)
        aa = (d32[:, None] * sc)[:, :, None]
        l = np.clip(_r(xg / aa), -32, 31)
        err = ((xg - aa * l) ** 2).sum(axis=2)
        if best_err is None:
            best_err, best_l, best_s = err, l, sc
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_l = np.where(better[:, :, None], l, best_l)
            best_s = np.where(better, sc, best_s)
    s, l = best_s, best_l.astype(np.int32) + 32                 # codes 0..63
    q = l.reshape(n, 256)
    lo = (q & 0xF).astype(np.uint8)
    hi = (q >> 4).astype(np.uint8)
    ql = np.empty((n, 128), dtype=np.uint8)
    qh = np.empty((n, 64), dtype=np.uint8)
    for h in range(2):                                       # half h holds weights 128h .. 128h+127: low nibbles of the first 64, high of the last 64
        part = lo[:, 128 * h:128 * (h + 1)]
        ql[:, 64 * h:64 * (h + 1)] = part[:, :64] | (part[:, 64:] << 4)
        hp = hi[:, 128 * h:128 * (h + 1)].reshape(n, 4, 32)
        qh[:, 32 * h:32 * (h + 1)] = hp[:, 0] | (hp[:, 1] << 2) | (hp[:, 2] << 4) | (hp[:, 3] << 6)
    out = np.empty((n, 210), dtype=np.uint8)
    out[:, :128] = ql
    out[:, 128:192] = qh
    out[:, 192:208] = s.astype(np.int8).view(np.uint8)
    out[:, 208:] = _f16_bytes(d)
    return out


def _encode_qk(wb, levels, rounds=3, shrinks=(1.0,)):
    """wb [n, 256] -> the Q4_K (levels 15) or Q5_K (levels 31) blocks: (q [n, 8, 32], scales [n, 8], mins [n, 8], d, dmin).
    Each sub-block of 32 is a line x ~ d*s*q - dmin*m; a, b are that line's float scale and offset before they are rounded
    into the 6-bit integers.  `shrinks` are trial factors on the per-sub-block range (the neighbour search below makes more than
    the plain 1.0 unnecessary)."""
    n = wb.shape[0]
    xg = wb.reshape(n, 8, 32)
    lo0 = xg.min(axis=2)
    hi0 = xg.max(axis=2)
    best = None
    two = lo0 < 0                                             # the line's offset is <= 0 (the mins are unsigned): a sub-block that
    span = hi0 - lo0                                           # does not reach below zero is anchored at zero and covers up to its maximum
    for r in shrinks:
        a = np.where(two, span * f32(r) / f32(float(levels)), hi0 / f32(float(levels)))
        a = np.maximum(a, f32(1e-20))
        b = np.where(two, -(lo0 + (f32(1.0) - f32(r)) * span / f32(2.0)), f32(0.0))
        b = np.maximum(b, f32(0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            d = (a.max(axis=1) / f32(63.0)).astype(f16)
            dmin = (b.max(axis=1) / f32(63.0)).astype(f16)
            d32, dm32 = d.astype(f32)[:, None], dmin.astype(f32)[:, None]
            ok = (d.astype(f32) > 0) & (dmin.astype(f32) > 0)
            for _ in range(rounds):
                s = np.clip(_r(a / d32), 1, 63)
                m = np.clip(_r(b / dm32), 0, 63)
                aa = d32 * s
                bb = -dm32 * m
                q = np.clip(_r((xg - bb[:, :, None]) / aa[:, :, None]), 0, levels)
                qm, xm = q.mean(axis=2), xg.mean(axis=2)           # the least-squares line through the codes of each sub-block
                cq, cx = q - qm[:, :, None], xg - xm[:, :, None]
                den = (cq * cq).sum(axis=2)
                a = np.where(den > 0, (cq * cx).sum(axis=2) / np.maximum(den, 1e-30), a)
                b = np.where(den > 0, -(xm - a * qm), b)               # the intercept, kept as the positive magnitude the min carries
                a = np.maximum(a, f32(1e-20))
                b = np.maximum(b, f32(0.0))
            s0 = np.clip(_r(a / d32), 1, 63)
            m0 = np.clip(_r(b / dm32), 0, 63)
            best_err = best_q = best_s = best_m = None       # the neighbours of the rounded scale and min, with their real codes
            for ds in (-1, 0, 1):
                for dm in (-1, 0, 1):
                    sc = np.clip(s0 + ds, 1, 63)
                    mn = np.clip(m0 + dm, 0, 63)
                    aa = d32 * sc
                    bb = -dm32 * mn
                    q = np.clip(_r((xg - bb[:, :, None]) / aa[:, :, None]), 0, levels)
                    err = ((xg - (aa[:, :, None] * q + bb[:, :, None])) ** 2).sum(axis=2)
                    if best_err is None:
                        best_err, best_q, best_s, best_m = err, q, sc, mn
                    else:
                        better = err < best_err
                        best_err = np.where(better, err, best_err)
                        best_q = np.where(better[:, :, None], q, best_q)
                        best_s = np.where(better, sc, best_s)
                        best_m = np.where(better, mn, best_m)
            q, s, m = best_q, best_s, best_m
            aa = d32 * s
            bb = -dm32 * m
        err = np.where(ok, ((xg - (aa[:, :, None] * q + bb[:, :, None])) ** 2).sum(axis=(1, 2)), np.inf)
        cand = [err, q, s, m, d, dmin]
        if best is None:
            best = cand
        else:
            better = err < best[0]
            best = [np.where(better.reshape((-1,) + (1,) * (v.ndim - 1)), v, bv) for v, bv in zip(cand, best)]
    q, s, m, d, dmin = best[1:]
    clean = lambda v: np.nan_to_num(v, nan=0.0).astype(np.uint8)   # a block without a usable scale carries no information either way
    return clean(q).reshape(n, 256), clean(s), clean(m), d.astype(f16), dmin.astype(f16)


def encode(w: np.ndarray, name: str) -> np.ndarray:
    """float32 values (a multiple of the block size) -> block bytes [n, block bytes]"""
    w = np.asarray(w, dtype=np.float32)
    bs, _bb = BLOCK[name]
    n = w.size // bs
    wb = w.reshape(n, bs)
    if name == "Q8_0":
        return _encode_q8_0(wb)
    if name == "Q6_K":
        return _encode_q6_k(wb)
    if name in ("Q4_K", "Q5_K"):
        q, s, m, d, dmin = _encode_qk(wb, 15 if name == "Q4_K" else 31)
        head = np.concatenate([_f16_bytes(d), _f16_bytes(dmin), _pack_scales(s, m)], axis=1)
        q5 = q.reshape(n, 8, 32)
        low = _pack_nibbles(q5 & 0x0F)
        if name == "Q4_K":
            return np.concatenate([head, low], axis=1)
        bits = ((q5 >> 4) & 1) << np.arange(8, dtype=np.uint8).reshape(1, 8, 1)      # bit j of byte i: weight i of sub-block j
        qh = np.bitwise_or.reduce(bits, axis=1)
        return np.concatenate([head, qh, low], axis=1)
    raise ValueError(name)
