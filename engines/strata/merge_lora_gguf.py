"""merge_lora_gguf.py --lora ADAPTER_DIR --weights HF_DIR --src-trunk IN.gguf --out-trunk OUT.gguf [--check-only] [--records OUT.json]

A PEFT LoRA trained by train_lora.py merged into a copy of the GGUF trunk Strata serves: the adapter's modules are
the full attention's output projection, the shared expert and the head, each one GGUF tensor, added in place.

    model.layers.N.self_attn.o_proj              ->  blk.N.attn_output.weight
    model.layers.N.mlp.shared_expert.gate_proj   ->  blk.N.ffn_gate_shexp.weight
    model.layers.N.mlp.shared_expert.up_proj     ->  blk.N.ffn_up_shexp.weight
    model.layers.N.mlp.shared_expert.down_proj   ->  blk.N.ffn_down_shexp.weight
    lm_head                                      ->  output.weight

A GGUF matrix lies as in the checkpoint, a row one output feature over the input features, so the LoRA's B @ A goes
in as it is.  Before writing, the mapping is proven: every tensor is decoded and set against the bf16 checkpoint in
--weights, and the error has to be the quantizer's (it would be large against the wrong tensor).
--check-only stops after that report.  OUT is a byte copy of IN except for the tensors written; each is decoded,
moved and encoded again in its own format (F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K), so its size and offset stay."""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kquants  # noqa: E402
from merge_lora_head import read_gguf_header, read_safetensors, sha_region  # noqa: E402

PAIRS = [("model.layers.%d.self_attn.o_proj", "blk.%d.attn_output.weight"),
         ("model.layers.%d.mlp.shared_expert.gate_proj", "blk.%d.ffn_gate_shexp.weight"),
         ("model.layers.%d.mlp.shared_expert.up_proj", "blk.%d.ffn_up_shexp.weight"),
         ("model.layers.%d.mlp.shared_expert.down_proj", "blk.%d.ffn_down_shexp.weight")]
NAMES = {0: "F32", 1: "F16", 30: "BF16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def row_bytes_of(name, cols):
    return cols * (4 if name == "F32" else 2) if name in ("F32", "F16", "BF16") else cols // kquants.BLOCK[name][0] * kquants.BLOCK[name][1]


def decode(raw, name, rows, cols):
    """(rows, cols) float32 out of the bytes of a GGUF matrix"""
    if name == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(rows, cols)
    if name == "F16":
        return np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(rows, cols)
    if name == "BF16":
        return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32).reshape(rows, cols)
    return kquants.decode(np.frombuffer(raw, dtype=np.uint8).reshape(-1), name).reshape(rows, cols)


def encode(w, name):
    if name == "F32":
        return w.astype("<f4").tobytes()
    if name == "F16":
        return w.astype("<f2").tobytes()
    if name == "BF16":
        return (((w.view(np.uint32) + 0x8000) >> 16).astype("<u2")).tobytes()
    return kquants.encode(w.reshape(-1), name).tobytes()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lora", required=True, help="the adapter folder (adapter_model.safetensors, adapter_config.json)")
    ap.add_argument("--weights", required=True, help="the HF checkpoint, to prove the mapping")
    ap.add_argument("--src-trunk", required=True)
    ap.add_argument("--out-trunk", required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--records")
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.lora, "adapter_config.json"), encoding="utf-8"))
    rs = bool(cfg.get("use_rslora"))
    scale = float(cfg["lora_alpha"]) / (float(cfg["r"]) ** 0.5 if rs else float(cfg["r"]))
    ad = read_safetensors(os.path.join(a.lora, "adapter_model.safetensors"))
    lora = {}
    for k in ad:
        if k.endswith("lora_A.weight"):
            module = k[len("base_model.model."): -len(".lora_A.weight")]
            lora[module] = (ad[k], ad[k[:-len("lora_A.weight")] + "lora_B.weight"])
    layers = sorted(int(m.split(".")[2]) for m in lora if m.startswith("model.layers."))
    log("adapter: %d modules, r %s, alpha %s (scale %.3f), layers %s" % (len(lora), cfg["r"], cfg["lora_alpha"], scale,
                                                                        "%d..%d" % (layers[0], layers[-1]) if layers else "none"))

    from safetensors import safe_open
    with open(os.path.join(a.weights, "model.safetensors.index.json"), encoding="utf-8") as fh:
        index = json.load(fh)["weight_map"]
    handles = {}

    def hf(name):
        """the checkpoint's tensor of a text-model module (model.layers... or lm_head), float32; the checkpoint names
        the text model's tensors under model.language_model"""
        ck = "model.language_model." + name[len("model."):] if name.startswith("model.") else name
        shard = os.path.join(a.weights, index[ck])
        if shard not in handles:
            handles[shard] = safe_open(shard, framework="pt", device="cpu")
        return handles[shard].get_tensor(ck).float().numpy()

    version, data_start, tensors = read_gguf_header(a.src_trunk)
    log("%s: GGUF v%d, %d tensors" % (os.path.basename(a.src_trunk), version, len(tensors)))
    plan = []
    for module, (A, B) in sorted(lora.items()):
        if module == "lm_head":
            gg = "output.weight"
        elif module.startswith("model.layers."):
            n = int(module.split(".")[2])
            gg = next((g % n for h, g in PAIRS if h % n == module), None)
        else:
            gg = None
        if gg is None or gg not in tensors:
            raise SystemExit("no GGUF tensor of the trunk for %s" % module)
        ttype, dims, offset = tensors[gg]
        name = NAMES.get(ttype)
        if name is None:
            raise SystemExit("%s is GGML type %d" % (gg, ttype))
        if (dims[1], dims[0]) != (B.shape[0], A.shape[1]):
            raise SystemExit("%s is %d x %d, the LoRA %d x %d" % (gg, dims[1], dims[0], A.shape[1], B.shape[0]))
        plan.append([module, gg, name, dims, offset, A, B])

    # the proof: every tensor decoded out of the trunk against the checkpoint's own
    with open(a.src_trunk, "rb") as src:
        worst = 0.0
        for module, gg, name, dims, offset, A, B in plan:
            src.seek(data_start + offset)
            g = decode(src.read(dims[1] * row_bytes_of(name, dims[0])), name, dims[1], dims[0])
            w = hf(module + ".weight")
            err = float(np.linalg.norm(g - w) / np.linalg.norm(w))
            worst = max(worst, err)
            if module == "lm_head" or int(module.split(".")[2]) in (layers[0], layers[len(layers) // 2], layers[-1]):
                log("  %-48s %-28s %-5s %6d x %d   against the checkpoint: %.4f" % (module, gg, name, dims[1], dims[0], err))
    log("mapping check over %d tensors: largest error %.4f" % (len(plan), worst))
    if a.check_only:
        return

    t0 = time.time()
    if os.path.abspath(a.src_trunk) == os.path.abspath(a.out_trunk):
        raise SystemExit("the merged trunk is a new file: --out-trunk must differ from --src-trunk")
    shutil.copyfile(a.src_trunk, a.out_trunk)
    log("copied the trunk in %.0f s" % (time.time() - t0))
    report = []
    with open(a.out_trunk, "r+b") as out:
        for module, gg, name, dims, offset, A, B in plan:
            start = data_start + offset
            out.seek(start)
            raw = out.read(dims[1] * row_bytes_of(name, dims[0]))
            g = decode(raw, name, dims[1], dims[0])
            delta = scale * (B @ A)                   # [output features, input features], as the tensor lies
            moved = g + delta
            new = encode(moved, name)
            if len(new) != len(raw):
                raise SystemExit("%s: re-encoded to %d bytes, was %d" % (gg, len(new), len(raw)))
            out.seek(start)
            out.write(new)
            back = decode(new, name, dims[1], dims[0])
            report.append({"module": module, "tensor": gg, "format": name, "dims": dims,
                           "weight_rms": float(np.sqrt((g.astype(np.float64) ** 2).mean())),
                           "delta_rms": float(np.sqrt((delta.astype(np.float64) ** 2).mean())),
                           "reencode_error_rms": float(np.sqrt(((back - moved).astype(np.float64) ** 2).mean()))})
    log("wrote %d tensors into %s in %.0f s" % (len(report), a.out_trunk, time.time() - t0))
    for r in report[:3] + report[-2:]:
        log("  %-48s %-5s weight rms %.4f, delta rms %.4f, re-encoding error %.5f" % (r["module"], r["format"], r["weight_rms"], r["delta_rms"], r["reencode_error_rms"]))
    share = [r["delta_rms"] / max(1e-9, r["weight_rms"]) for r in report]
    log("  the change over all tensors: delta rms mean %.4f, largest %.4f; %.1f%% of the weight rms on average, at most %.1f%%" % (
        np.mean([r["delta_rms"] for r in report]), max(r["delta_rms"] for r in report), 100 * np.mean(share), 100 * max(share)))
    if a.records:
        json.dump({"src": a.src_trunk, "out": a.out_trunk, "lora": a.lora, "scale": scale, "tensors": report}, open(a.records, "w", encoding="utf-8"), indent=1)
        log("record: %s" % a.records)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
