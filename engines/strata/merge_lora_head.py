"""merge_lora_head.py - a PEFT LoRA on lm_head merged into `output.weight` of a GGUF trunk: a new trunk file.

    python -I merge_lora_head.py --lora adapter_model.safetensors --src-trunk IN.gguf --out-trunk OUT.gguf
                                [--scale 1.0] [--tensor output.weight] [--vocab vocab.json] [--records OUT.json] [--limit-rows N]

Strata's engine takes no LoRA at run time, so the adapter goes into the weights.  OUT is a byte copy of IN except for the one tensor.
PEFT's rule for it: W += scale * alpha / r * B @ A, one row of B per vocabulary token (a row of W is one token's weights over the
hidden size).  Every row whose B row is not all zero is decoded, moved and encoded again in the tensor's own format (Q8_0, Q4_K, Q5_K,
Q6_K, with kquants.py); the other rows keep their bytes.  The GGUF header (version 3) is read here; nothing else in the file is touched.
--vocab (a tokenizer's vocab.json, token -> id) only names sample rows in the record.  --limit-rows N tries the first N rows and
reports without writing.  alpha and r come from adapter_config.json beside the adapter unless --scale is given."""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kquants  # noqa: E402

GGML_NAMES = {8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def read_gguf_header(path):
    """(version, data_start, {tensor name: (type id, dims, offset)}) of a version-3 GGUF; the key-values are skipped except the alignment."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise SystemExit("%s is not a GGUF" % path)
        version, = struct.unpack("<I", f.read(4))
        if version != 3:
            raise SystemExit("GGUF version %d: this script reads version 3" % version)
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

        def rstr():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                return [rval(et) for _ in range(n)]
            return struct.unpack(SCALARS[t], f.read(struct.calcsize(SCALARS[t])))[0]

        alignment = 32
        for _ in range(n_kv):
            key = rstr()
            t, = struct.unpack("<I", f.read(4))
            value = rval(t)
            if key == "general.alignment":
                alignment = int(value)
        tensors = {}
        for _ in range(n_tensors):
            name = rstr()
            n_dims, = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<%dQ" % n_dims, f.read(8 * n_dims))
            ttype, = struct.unpack("<I", f.read(4))
            off, = struct.unpack("<Q", f.read(8))
            tensors[name] = (ttype, list(dims), off)
        end = f.tell()
    return version, (end + alignment - 1) // alignment * alignment, tensors


def read_safetensors(path):
    """{name: float32 array} of a safetensors file (BF16, F16, F32)."""
    raw = open(path, "rb").read()
    n, = struct.unpack("<Q", raw[:8])
    head = json.loads(raw[8:8 + n].decode("utf-8"))
    out = {}
    base = 8 + n
    for name, info in head.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        if info["dtype"] == "BF16":
            x = (np.frombuffer(raw[base + a:base + b], dtype="<u2").astype(np.uint32) << 16).view(np.float32)
        else:
            x = np.frombuffer(raw[base + a:base + b], dtype={"F32": "<f4", "F16": "<f2", "F64": "<f8", "I64": "<i8"}[info["dtype"].upper()]).astype(np.float32)
        out[name] = x.reshape(tuple(info["shape"]))
    return out


def sha_region(path, start, length):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        left = length
        while left > 0:
            chunk = f.read(min(left, 32 << 20))
            h.update(chunk)
            left -= len(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lora", required=True, help="adapter_model.safetensors")
    ap.add_argument("--src-trunk", required=True)
    ap.add_argument("--out-trunk", required=True)
    ap.add_argument("--scale", type=float, default=None, help="strength; default alpha / r of the adapter")
    ap.add_argument("--tensor", default="output.weight")
    ap.add_argument("--vocab", default=None)
    ap.add_argument("--records", default=None)
    ap.add_argument("--limit-rows", type=int, default=0)
    a = ap.parse_args()

    ad = read_safetensors(a.lora)
    a_key = next(k for k in ad if k.endswith("lora_A.weight"))
    b_key = next(k for k in ad if k.endswith("lora_B.weight"))
    A, B = ad[a_key], ad[b_key]                                   # [r, hidden], [vocab, r]
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(a.lora)), "adapter_config.json")
    cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.isfile(cfg_path) else {}
    ratio = float(cfg.get("lora_alpha", 1)) / float(cfg.get("r", 1))
    scale = a.scale if a.scale is not None else ratio
    targets = cfg.get("target_modules")
    log("adapter: %s %s, %s %s, alpha %s r %s, targets %s, scale %s" % (a_key.rsplit(".", 2)[-3], A.shape, b_key.rsplit(".", 2)[-3], B.shape,
                                                                      cfg.get("lora_alpha"), cfg.get("r"), targets, scale))

    version, data_start, tensors = read_gguf_header(a.src_trunk)
    if a.tensor not in tensors:
        raise SystemExit("%s has no tensor %r (first names: %s)" % (a.src_trunk, a.tensor, list(tensors)[:6]))
    ttype, dims, offset = tensors[a.tensor]
    name = GGML_NAMES.get(ttype)
    if name is None:
        raise SystemExit("%s is GGML type %d: only Q8_0, Q4_K, Q5_K, Q6_K are handled" % (a.tensor, ttype))
    hidden, vocab = dims[0], dims[1]
    if hidden != A.shape[1] or vocab != B.shape[0]:
        raise SystemExit("shapes differ: tensor %s, adapter %s" % (dims, (B.shape[0], A.shape[1])))
    bs, bb = kquants.BLOCK[name]
    if hidden % bs:
        raise SystemExit("hidden %d is not a multiple of the %s block" % (hidden, name))
    row_bytes = hidden // bs * bb
    length = vocab * row_bytes
    start = data_start + offset
    nz = (B != 0).any(axis=1)
    changed = np.flatnonzero(nz)
    if a.limit_rows:
        changed = changed[changed < a.limit_rows]
    log("%s: GGUF v%d, %d tensors; %s %s %s at %d, %d B (%d rows of %d B); %d of %d rows change" % (
        os.path.basename(a.src_trunk), version, len(tensors), a.tensor, name, dims, start, length, vocab, row_bytes, len(changed), vocab))

    # what the adapter does, read off B: the language of each column by the tokens it leaves alone
    ids_by_tok = json.load(open(a.vocab, encoding="utf-8")) if a.vocab else {}
    tok_by_id = {i: t for t, i in ids_by_tok.items()}
    cols = []
    for k in range(B.shape[1]):
        zero_here = np.flatnonzero((B[:, k] == 0) & nz)
        hanzi = int((B[:, k] < -4.0).sum())
        cols.append({"column": k, "nonzero_rows": int((B[:, k] != 0).sum()), "below_-4": hanzi,
                     "left_alone_samples": [tok_by_id.get(int(i), "<id %d>" % i) for i in zero_here[:: max(1, len(zero_here) // 8)][:8]]})

    written = not a.limit_rows
    if written:
        if os.path.abspath(a.src_trunk) == os.path.abspath(a.out_trunk):
            raise SystemExit("the merged trunk is a new file: --out-trunk must differ from --src-trunk")
        t0 = time.time()
        shutil.copyfile(a.src_trunk, a.out_trunk)
        log("copied %s -> %s in %.0f s" % (a.src_trunk, a.out_trunk, time.time() - t0))
    before = sha_region(a.src_trunk, start, length)

    mm = np.memmap(a.out_trunk if written else a.src_trunk, dtype=np.uint8, mode="r+" if written else "r", offset=start, shape=(vocab, row_bytes))
    delta = B @ A                                               # [vocab, hidden], float32
    step_rows = max(1, (16 << 20) // row_bytes)
    stats = {"rows_changed": int(len(changed)), "weight_rms": [], "delta_rms": [], "quant_err_rms": [], "delta_zero_rows_kept": int(vocab - int(nz.sum()))}
    t0 = time.time()
    for r0 in range(0, vocab, step_rows):
        r1 = min(vocab, r0 + step_rows)
        sel = np.flatnonzero(nz[r0:r1])
        if a.limit_rows:
            sel = sel[sel + r0 < a.limit_rows]
        if sel.size == 0:
            continue
        w = kquants.decode(mm[r0:r1].reshape(-1), name).reshape(r1 - r0, hidden)
        moved = w[sel] + np.float32(scale) * delta[r0 + sel]
        new = kquants.encode(moved, name).reshape(sel.size, row_bytes)
        back = kquants.decode(new.reshape(-1), name).reshape(sel.size, hidden)
        stats["weight_rms"].append(float(np.sqrt((w[sel].astype(np.float64) ** 2).mean())))
        stats["delta_rms"].append(float(np.sqrt(((moved - w[sel]).astype(np.float64) ** 2).mean())))
        stats["quant_err_rms"].append(float(np.sqrt(((back - moved).astype(np.float64) ** 2).mean())))
        if written:
            part = mm[r0:r1]
            part[sel] = new
        if (r0 // step_rows) % 40 == 0:
            log("  rows %d-%d: %d changed, %.0f s" % (r0, r1, sel.size, time.time() - t0))
    if written:
        mm.flush()
    del mm
    after = sha_region(a.out_trunk if written else a.src_trunk, start, length)
    if written:
        same_outside = open(a.src_trunk, "rb").read(start) == open(a.out_trunk, "rb").read(start)   # the header and the tensors before it
        size_ok = os.path.getsize(a.src_trunk) == os.path.getsize(a.out_trunk)
    else:
        same_outside = size_ok = None
    rec = {"src": a.src_trunk, "out": a.out_trunk if written else None, "written": written, "tensor": a.tensor, "format": name, "dims": dims,
           "file_offset": start, "bytes": length, "adapter": {"lora": a.lora, "A": a_key, "B": b_key, "alpha": cfg.get("lora_alpha"), "r": cfg.get("r"),
                                                              "target_modules": targets, "scale": scale},
           "sha256_before": before, "sha256_after": after, "header_and_earlier_tensors_identical": same_outside, "same_file_size": size_ok,
           "rows_changed": int(len(changed)), "rows_total": int(vocab), "seconds": round(time.time() - t0, 1),
           "weight_rms": float(np.mean(stats["weight_rms"])) if stats["weight_rms"] else None,
           "delta_rms": float(np.mean(stats["delta_rms"])) if stats["delta_rms"] else None,
           "quant_err_rms_of_moved_rows": float(np.mean(stats["quant_err_rms"])) if stats["quant_err_rms"] else None,
           "columns": cols}
    log("done: %d rows changed in %.0f s; sha256 %s -> %s; header and earlier tensors identical: %s; same size: %s" % (
        rec["rows_changed"], rec["seconds"], before[:16], after[:16], same_outside, size_ok))
    if stats["weight_rms"]:
        log("  moved rows: weight rms %.5f, delta rms %.5f, re-encoding error rms %.6f" % (rec["weight_rms"], rec["delta_rms"], rec["quant_err_rms_of_moved_rows"]))
    for c in cols:
        log("  column %2d: %6d rows non-zero, %6d below -4; left alone: %s" % (c["column"], c["nonzero_rows"], c["below_-4"], " ".join(c["left_alone_samples"])[:150]))
    if a.records:
        json.dump(rec, open(a.records, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        log("record: %s" % a.records)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
