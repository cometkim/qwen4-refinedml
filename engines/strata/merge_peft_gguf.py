"""merge_peft_gguf.py --lora ADAPTER_DIR --weights HF_DIR --src-trunk IN.gguf --out-trunk OUT.gguf [--check-only] [--scale S] [--records OUT.json]

Any PEFT LoRA of this checkpoint (Qwen4-35B-A3B) merged into a copy of the GGUF trunk Strata serves - whatever its
target modules, their ranks and their alphas (rank_pattern, alpha_pattern, rsLoRA).  merge_lora_gguf.py does it for the
trainer's own adapters, whose five modules are one GGUF tensor each, in the checkpoint's order; this does it for an
adapter made elsewhere:

  * every module is found its GGUF tensor in the block (a table: q/k/v, the output projection, the shared experts, the
    router, the five of the linear attention, the hyper-connections, the two of the n-gram layer, the head);
  * how that tensor lies against the checkpoint's is READ, not assumed: its rows are set against the checkpoint's matrix
    and against its transpose, and where every row of one is one row of the other - by a random projection, then row for
    row - the order of the rows is had, and the order of the columns the same way (llama.cpp keeps the attention's
    query, key and value as the checkpoint's transpose, and some with their heads re-ordered);
  * the module's change, scale x B A (the scale alpha / r, or alpha / sqrt(r) under rsLoRA, a module's own where the
    patterns give one), is re-ordered the same way and added to the decoded tensor, which is encoded again in its format
    (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K), so that its size and offset stay.
--check-only stops after the reading of every tensor: where it lies, how far it is from the checkpoint (the quantizer's
error and no more), and what the adapter would change in it.
--edit JSON bakes static weight edits in through the same road: a DeltaNet or attention head scaled by scaling its
block of columns in its readout (`deltanet_heads` / `attention_heads`), a routed expert evicted by scaling its router
row (`router_rows`). Either --lora or --edit or both. The edit is taken against the checkpoint's (the base trunk's)
matrix and the adapter's change is added on top of the edited matrix, as the trainer and the 64K probe apply it to
the loaded weights before the adapter is attached (edited base + adapter delta)."""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kquants  # noqa: E402
import merge_lora_gguf as MG  # noqa: E402
from merge_lora_head import read_gguf_header  # noqa: E402

TABLE = {  # a module of a block, after "layers.N.", -> its tensor in blk.N
    "self_attn.q_proj": "attn_q.weight", "self_attn.k_proj": "attn_k.weight", "self_attn.v_proj": "attn_v.weight", "self_attn.o_proj": "attn_output.weight",
    "linear_attn.in_proj_qkv": "attn_qkv.weight", "linear_attn.in_proj_z": "attn_gate.weight", "linear_attn.in_proj_b": "ssm_beta.weight",
    "linear_attn.in_proj_a": "ssm_alpha.weight", "linear_attn.out_proj": "ssm_out.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight", "mlp.shared_expert.up_proj": "ffn_up_shexp.weight", "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    "mlp.gate": "ffn_gate_inp.weight", "mlp.shared_expert_gate": "ffn_gate_inp_shexp.weight",
    "attn_hyper_connection.input_mix_weight_down": "hc_attn_down.weight", "attn_hyper_connection.input_mix_weight_up": "hc_attn_up.weight",
    "attn_hyper_connection.block_inject_weight": "hc_attn_inject.weight",
    "mlp_hyper_connection.input_mix_weight_down": "hc_ffn_down.weight", "mlp_hyper_connection.input_mix_weight_up": "hc_ffn_up.weight",
    "mlp_hyper_connection.block_inject_weight": "hc_ffn_inject.weight",
    "ple.key_proj": "ple_key.weight", "ple.value_proj": "ple_value.weight",
    "self_attn.indexer.index_qk_proj": ("indexer.q_proj.weight", "indexer.k_proj.weight")}
FUSED_VIEWS = {  # fused GGUF tensor suffix -> ((sub_suffix, rows), ...) stacked contiguously along dim 1
    "attn_qkv_gate.weight": (("attn_qkv.weight", 8192), ("attn_gate.weight", 4096)),
    "ssm_beta_alpha.weight": (("ssm_beta.weight", 32), ("ssm_alpha.weight", 32)),
    "hc_attn_down_inject.weight": (("hc_attn_down.weight", 256), ("hc_attn_inject.weight", 4)),
    "hc_ffn_down_inject.weight": (("hc_ffn_down.weight", 256), ("hc_ffn_inject.weight", 4)),
}
rng = np.random.default_rng(2026)


def _expand_fused_views(tensors):
    """Add contiguous row-slice views for Unsloth fused Qwen4 GGUF tensors (self-verified against HF weights)."""
    for name, (ttype, dims, offset) in list(tensors.items()):
        if not name.startswith("blk.") or len(dims) != 2:
            continue
        prefix, _, suffix = name.partition(".")
        blk_num, _, tail = suffix.partition(".")
        spec = FUSED_VIEWS.get(tail)
        if not spec:
            continue
        fmt = MG.NAMES.get(ttype)
        if fmt is None or sum(r for _, r in spec) != dims[1]:
            continue
        rb = MG.row_bytes_of(fmt, dims[0])
        cur = offset
        for sub_tail, sub_rows in spec:
            sub_name = f"blk.{blk_num}.{sub_tail}"
            if sub_name not in tensors:
                tensors[sub_name] = (ttype, [dims[0], sub_rows], cur)
            cur += sub_rows * rb


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def gap(a, b):
    """the size of A - B against the size of B"""
    return float(np.linalg.norm(a.astype(np.float64) - b)) / max(1e-30, float(np.linalg.norm(b)))


def order_of(a, b):
    """how the rows of A lie against the rows of B (as many columns each): (an array with A's row i B's row order[i],
    and whether that is B's own order), or None where the rows cannot be told apart"""
    if a.shape == b.shape and gap(a, b) < 0.05:
        return np.arange(a.shape[0]), True
    if a.shape[1] != b.shape[1] or a.shape[0] > b.shape[0] or b.shape[0] < 2:
        return None
    p = rng.standard_normal((a.shape[1], 128)).astype(np.float32)
    fa, fb = a @ p, b @ p
    far = (fb * fb).sum(axis=1)
    order = np.empty(a.shape[0], dtype=np.int64)
    for s in range(0, a.shape[0], 4096):
        f = fa[s:s + 4096]
        d2 = (f * f).sum(axis=1)[:, None] + far[None, :] - 2.0 * (f @ fb.T)
        two = np.argsort(d2, axis=1)[:, :2]
        # a row of A has one row of B the quantizer's error from it and every other a row's length away: the nearest
        # is a quarter of the next at most, or the rows are not told apart
        if not (np.sqrt(d2[np.arange(len(f)), two[:, 0]]) <= 0.25 * np.sqrt(d2[np.arange(len(f)), two[:, 1]])).all():
            return None
        order[s:s + 4096] = two[:, 0]
    return (order, False) if len(np.unique(order)) == len(order) else None


def pair_rows(a, b):
    """the rows of A against the rows of B where the columns may be re-ordered too (a row's entries are the other's in
    another order): each row of A is set against every row of B with both sorted - the nearest, and that one a quantizer's
    error away while any other is a row's length away; an array with A's row i B's row order[i], or None"""
    if a.shape != b.shape or b.shape[0] < 2:
        return None
    sa, sb = np.sort(a, axis=1).astype(np.float64), np.sort(b, axis=1).astype(np.float64)
    nb2 = (sb * sb).sum(axis=1)
    order = np.empty(a.shape[0], dtype=np.int64)
    for s in range(0, a.shape[0], 4096):
        f = sa[s:s + 4096]
        d2 = (f * f).sum(axis=1)[:, None] + nb2[None, :] - 2.0 * (f @ sb.T)
        two = np.argsort(d2, axis=1)[:, :2]
        if not (np.sqrt(d2[np.arange(len(f)), two[:, 0]]) <= 0.25 * np.sqrt(d2[np.arange(len(f)), two[:, 1]])).all():
            return None
        order[s:s + 4096] = two[:, 0]
    near = np.linalg.norm(sa - sb[order], axis=1) / np.maximum(1e-30, np.linalg.norm(sb[order], axis=1))
    return (order, False) if (near < 0.05).all() and len(np.unique(order)) == len(order) else None


def read(g, w):
    """how the tensor G ([rows, cols], as the file holds it) lies against the checkpoint's matrix W ([output, input]):
    None, or (turned, rows, cols, error) - turned: G is the checkpoint's matrix as its transpose; rows[i] the row of that
    matrix that G's row i is; cols[j] the column that G's column j is; the error of G against the matrix so re-ordered.
    The rows first, as they lie or paired by their entries where the columns are re-ordered too; then the columns against
    the matrix's rows as found"""
    # Fast exact-check paths for Qwen4 DeltaNet 16x2 V-head group transposition (handles zero-norm rows in ssm_alpha)
    # and contiguous split projections (e.g. index_qk_proj -> q_proj[:512], k_proj[512:]).
    if g.shape[1] == w.shape[1] and g.shape[0] < w.shape[0]:
        for start in (0, w.shape[0] - g.shape[0]):
            err = gap(g, w[start:start + g.shape[0]])
            if err < 0.05:
                return False, np.arange(start, start + g.shape[0], dtype=np.int64), np.arange(g.shape[1], dtype=np.int64), err
    if g.shape == w.shape:
        perm32 = np.arange(32, dtype=np.int64).reshape(16, 2).T.reshape(32)
        col4096 = (perm32[:, None] * 128 + np.arange(128, dtype=np.int64)[None, :]).reshape(-1)
        if g.shape[0] == 32:
            err = gap(g, w[perm32])
            if err < 0.05:
                return False, perm32, np.arange(g.shape[1], dtype=np.int64), err
        if g.shape[0] == 4096:
            err = gap(g, w[col4096])
            if err < 0.05:
                return False, col4096, np.arange(g.shape[1], dtype=np.int64), err
        if g.shape[1] == 4096:
            err = gap(g, w[:, col4096])
            if err < 0.05:
                return False, np.arange(g.shape[0], dtype=np.int64), col4096, err
        if g.shape[0] == 8192:
            qkv_perm = np.concatenate([np.arange(4096, dtype=np.int64), 4096 + col4096])
            err = gap(g, w[qkv_perm])
            if err < 0.05:
                return False, qkv_perm, np.arange(g.shape[1], dtype=np.int64), err
    cands = []
    if g.shape[1] == w.shape[1] and g.shape[0] <= w.shape[0]:
        cands.append((w, False))
    if g.shape[1] == w.shape[0] and g.shape[0] <= w.shape[1]:
        cands.append((np.ascontiguousarray(w.T), True))
    for m, turned in cands:
        got = order_of(g, m)
        if got is None:
            got = pair_rows(g, m)
        if got is None:
            continue
        rows = got[0]
        cols, _ = order_of(np.ascontiguousarray(g.T), np.ascontiguousarray(m[rows].T)) or (None, None)
        err = gap(g, m[rows][:, cols]) if cols is not None else 1.0
        if cols is None or err > 0.1:
            continue
        return turned, rows, cols, err
    return None


def gguf_of(module):
    """the checkpoint's tensor name(s) of a module and its block (None for the head): a module as PEFT names it under
    base_model.model - model.language_model.layers.N.<rest> or the trainer's model.layers.N.<rest> - or lm_head"""
    m = module[len("model.language_model."):] if module.startswith("model.language_model.") else module[len("model."):] if module.startswith("model.") else module
    if m == "lm_head":
        return ["output.weight"], None
    block, _, rest = m[len("layers."):].partition(".") if m.startswith("layers.") else (None, None, None)
    if block is None or rest not in TABLE:
        raise SystemExit("no GGUF tensor of the trunk is known for %s" % module)
    tgt = TABLE[rest]
    ggs = ["blk.%s.%s" % (block, t) for t in (tgt if isinstance(tgt, tuple) else (tgt,))]
    return ggs, int(block)


STATIC_GROUPS = {  # a group of --edit -> (what is scaled, the module it reads or routes through)
    "deltanet_heads": ("linear_attn.out_proj", "a DeltaNet value head: the columns its readout reads it with"),
    "attention_heads": ("self_attn.o_proj", "an attention head: the columns its output projection reads it with"),
    "router_rows": ("mlp.gate", "a routed expert: its row of the router, so its logit is scaled everywhere"),
}


def static_deltas(edit: dict, weight) -> dict:
    """the change of the static edits in the checkpoint's layout: module -> [output features, input features].

    `weight(module)` gives the matrix the edit is applied to (the checkpoint's, or the checkpoint's with its
    adapter already added). A head is scaled with `factor` by scaling its block of columns, a routed expert by
    scaling its row; a list item may carry its own factor as a third element.
    """
    out = {}
    for key, (rest, what) in STATIC_GROUPS.items():
        grp = edit.get(key) or {}
        if not grp.get("heads") and not grp.get("rows"):
            continue
        head_dim = int(grp.get("head_dim") or 0)
        by_layer = {}
        for item in grp.get("heads") or grp.get("rows"):
            by_layer.setdefault(int(item[0]), []).append((int(item[1]), float(item[2]) if len(item) > 2 else float(grp["factor"])))
        for layer, items in by_layer.items():
            module = "model.language_model.layers.%d.%s" % (layer, rest)
            w = weight(module)
            delta = np.zeros(w.shape, dtype=np.float32)
            for unit, factor in items:
                lo, hi = (unit * head_dim, (unit + 1) * head_dim) if head_dim else (unit, unit + 1)
                if unit < 0 or hi > (w.shape[1] if head_dim else w.shape[0]):
                    raise SystemExit("%s: %s %d is outside %s (%d into %d)" % (key, what, unit, module, *w.shape))
                if head_dim:
                    delta[:, lo:hi] = (factor - 1.0) * w[:, lo:hi]
                else:
                    delta[lo:hi, :] = (factor - 1.0) * w[lo:hi, :]
            out[module] = delta
    return out


def trunk_changes(lora_changes: dict, edit: dict | None, weight) -> tuple[dict, set]:
    """the change added to each matrix of the trunk and the modules an edit touches.

    The edit is taken against the checkpoint's matrix (`weight`), not the adapter-merged one, and the adapter's
    change is added on top: the trainer and the 64K probe apply the edit to the loaded weights before the adapter
    is attached, so the model they read has the edited base plus the adapter delta.
    """
    changes = {m: np.asarray(d, dtype=np.float32) for m, d in lora_changes.items()}
    edited = static_deltas(edit, weight) if edit else {}
    for module, delta in edited.items():
        changes[module] = (changes.get(module, 0.0) + delta).astype(np.float32)
    return changes, set(edited)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lora", default="", help="the adapter folder (adapter_model.safetensors, adapter_config.json)")
    ap.add_argument("--edit", default="", help="JSON of static edits baked in against the base checkpoint's matrix (the adapter's change is added on top), in the checkpoint's layout: "
                    "deltanet_heads / attention_heads {head_dim, factor, heads: [[layer, head, factor?], ...]} scale a head's block of "
                    "columns in its readout; router_rows {factor, rows: [[layer, expert, factor?], ...]} scales a routed expert's router row")
    ap.add_argument("--weights", required=True, help="the HF checkpoint, to read every tensor against")
    ap.add_argument("--src-trunk", required=True)
    ap.add_argument("--out-trunk", required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--scale", type=float, default=1.0, help="the adapter's strength on top of its own scale")
    ap.add_argument("--base-source", choices=("auto", "bf16", "trunk"), default="auto",
                    help="base matrix to add delta onto before re-encoding: 'bf16' uses exact HF BF16 weights to avoid Q8_0 dead-zone grid-snapping, "
                         "'trunk' uses decoded trunk weights (for QAT-shifted trunks), 'auto' uses bf16 for Q8_0 tensors within 1.5%% of HF BF16 else trunk (default: auto)")
    ap.add_argument("--records")
    a = ap.parse_args()
    if not a.lora and not a.edit:
        raise SystemExit("nothing to merge: give --lora and/or --edit")
    try:
        from refinedml.models.settings import RefinedMLSettings

        _s = RefinedMLSettings()
        for name in ("lora", "edit", "weights", "src_trunk", "out_trunk", "records"):
            if getattr(a, name):
                setattr(a, name, str(_s.resolve(getattr(a, name))))
    except Exception:
        pass
    lora, rank_of, scale_of = {}, {}, {}
    if a.lora:
        cfg = json.load(open(os.path.join(a.lora, "adapter_config.json"), encoding="utf-8"))
        if cfg.get("modules_to_save"):
            raise SystemExit("an adapter with modules to save whole: not taken here (only LoRA)")
        rank_pattern, alpha_pattern, rs = cfg.get("rank_pattern") or {}, cfg.get("alpha_pattern") or {}, bool(cfg.get("use_rslora"))
        ad = MG.read_safetensors(os.path.join(a.lora, "adapter_model.safetensors"))
        for k in ad:
            if k.endswith(".lora_A.weight"):
                module = k[len("base_model.model."): -len(".lora_A.weight")]
                lora[module] = (ad[k], ad[k[:-len(".lora_A.weight")] + ".lora_B.weight"])
    with open(os.path.join(a.weights, "model.safetensors.index.json"), encoding="utf-8") as fh:
        index = json.load(fh)["weight_map"]
    handles = {}

    def hf(module):
        """the checkpoint's matrix of the module, float32 [output features, input features]"""
        ck = module + ".weight" if module.startswith("model.language_model.") or module == "lm_head" else "model.language_model." + module[len("model."):] + ".weight"
        shard = os.path.join(a.weights, index[ck])
        if shard not in handles:
            handles[shard] = safe_open(shard, framework="pt", device="cpu")
        return handles[shard].get_tensor(ck).to(torch.float32).numpy()

    changes = {}                                        # module -> its change in the checkpoint's layout
    for module, (A, B) in lora.items():
        r = int(rank_pattern.get(module, cfg["r"]))
        scale = float(alpha_pattern.get(module, cfg["lora_alpha"])) / (r ** 0.5 if rs else r) * a.scale
        w = hf(module)
        if A.shape[0] != r or B.shape[1] != r:
            raise SystemExit("%s: the LoRA is %d x %d and %d x %d, its rank %d" % (module, *A.shape, *B.shape, r))
        if (A.shape[1], B.shape[0]) != (w.shape[1], w.shape[0]):
            raise SystemExit("%s: the LoRA is over %d features into %d, the checkpoint's matrix %d into %d" % (module, A.shape[1], B.shape[0], w.shape[1], w.shape[0]))
        changes[module] = (scale * (B.astype(np.float64) @ A.astype(np.float64))).astype(np.float32)   # [output features, input features]
        rank_of[module], scale_of[module] = r, scale
    edit_json = None
    if a.edit:
        with open(a.edit, encoding="utf-8") as fh:
            edit_json = json.load(fh)
    changes, edited = trunk_changes(changes, edit_json, hf)

    version, data_start, tensors = read_gguf_header(a.src_trunk)
    _expand_fused_views(tensors)
    log("%s: GGUF v%d, %d tensors; the adapter: %d modules%s%s%s%s; static edits in %d modules" % (
        os.path.basename(a.src_trunk), version, len(tensors), len(lora),
        (", r %s, alpha %s" % (cfg["r"], cfg["lora_alpha"])) if lora else "", (", rsLoRA" if lora and rs else ""),
        (", ranks by module" if lora and rank_pattern else ""), (", alphas by module" if lora and alpha_pattern else ""), len(edited)))
    plan, report = [], []
    with open(a.src_trunk, "rb") as src:
        for module in sorted(changes, key=lambda m: (gguf_of(m)[1] if gguf_of(m)[1] is not None else -1, m)):
            ggs, block = gguf_of(module)
            for gg in ggs:
                if gg not in tensors:
                    raise SystemExit("the trunk holds no tensor %s (for %s)" % (gg, module))
            w = hf(module)
            delta0 = changes[module]
            for gg in ggs:
                ttype, dims, offset = tensors[gg]
                name = MG.NAMES.get(ttype)
                if name is None:
                    raise SystemExit("%s is GGML type %d" % (gg, ttype))
                n_cols = int(dims[0])
                n_rows = int(dims[1]) if len(dims) >= 2 else 1
                src.seek(data_start + offset)
                g = MG.decode(src.read(n_rows * MG.row_bytes_of(name, n_cols)), name, n_rows, n_cols)      # [rows, cols] as the file holds it
                w_2d = w.reshape(1, -1) if w.ndim == 1 else w
                d_2d = delta0.reshape(1, -1) if delta0.ndim == 1 else delta0
                got = read(g, w_2d)
                if got is None or got[3] > 0.1:
                    raise SystemExit("%s (%s, %d x %d) does not lie against the checkpoint's %s (%d into %d): error %s - not merged" % (
                        gg, name, n_rows, n_cols, module, *w_2d.shape, None if got is None else round(got[3], 4)))
                turned, rows, cols, err = got
                delta = np.ascontiguousarray(d_2d.T) if turned else d_2d
                w_ord = (np.ascontiguousarray(w_2d.T) if turned else w_2d)[rows][:, cols]
                if a.base_source == "bf16":
                    use_bf16_base = True
                elif a.base_source == "auto" and name == "Q8_0":
                    # Exact PTQ identity test: confirm trunk tensor `g` matches plain PTQ `Q8_0(W_bf16)`
                    # (bit-exact `ptq_gap ~ 0.0000` with FP32 inv matching llama.cpp; QAT shifts sit >= 0.004).
                    g_ptq = MG.decode(MG.encode(w_ord.astype(np.float32), "Q8_0"), "Q8_0", n_rows, n_cols)
                    ptq_gap = gap(g, g_ptq)
                    use_bf16_base = ptq_gap < 0.002 and ptq_gap < 0.5 * err
                else:
                    use_bf16_base = False
                base_mat = w_ord if use_bf16_base else g
                moved = (base_mat.astype(np.float64) + delta[rows][:, cols].astype(np.float64)).astype(np.float32)
                plan.append([module, gg, name, [n_cols, n_rows], offset, moved])
                report.append({"module": module, "tensor": gg, "format": name, "dims": list(dims), "turned": bool(turned),
                               "rows_in_order": bool((rows == np.arange(len(rows))).all()), "cols_in_order": bool((cols == np.arange(len(cols))).all()),
                               "against_the_checkpoint": err, "base_source": "bf16" if use_bf16_base else "trunk",
                               "rank": rank_of.get(module), "scale": scale_of.get(module), "edited": module in edited,
                               "weight_rms": float(np.sqrt((base_mat.astype(np.float64) ** 2).mean())), "delta_rms": float(np.sqrt((delta[rows][:, cols].astype(np.float64) ** 2).mean()))})
    seen = set()
    for x in report:
        kind = (x["tensor"].split(".", 2)[-1], x["turned"], x["rows_in_order"], x["cols_in_order"], x["format"])
        if kind in seen and x is not report[0] and x is not report[-1]:
            continue
        seen.add(kind)
        log("  %-62s %-26s %-5s %5d x %-5d %srows %s, columns %s: against the checkpoint %.4f (%s); the change %.2f %% of the weight%s" % (
            x["module"].removeprefix("model.language_model.").removeprefix("model."), x["tensor"], x["format"],
            x["dims"][1] if len(x["dims"]) >= 2 else 1, x["dims"][0], "turned, " if x["turned"] else "",
            "in order" if x["rows_in_order"] else "re-ordered", "in order" if x["cols_in_order"] else "re-ordered", x["against_the_checkpoint"],
            x.get("base_source", "trunk"),
            100 * x["delta_rms"] / max(1e-30, x["weight_rms"]), " (static edit)" if x["edited"] and x["rank"] is None else " (adapter + static edit)" if x["edited"] else ""))
    share = [x["delta_rms"] / max(1e-30, x["weight_rms"]) for x in report]
    log("the reading of %d tensors: the largest error against the checkpoint %.4f; %d turned, %d with rows re-ordered, %d with columns re-ordered; ranks %s; the change over all: %.1f %% of the weight rms on average, at most %.1f %%" % (
        len(report), max(x["against_the_checkpoint"] for x in report), sum(x["turned"] for x in report), sum(not x["rows_in_order"] for x in report),
        sum(not x["cols_in_order"] for x in report), sorted({x["rank"] for x in report if x["rank"] is not None}), 100 * float(np.mean(share)), 100 * max(share)))
    if a.check_only:
        return
    t0 = time.time()
    if os.path.abspath(a.src_trunk) == os.path.abspath(a.out_trunk):
        raise SystemExit("the merged trunk is a new file: --out-trunk must differ from --src-trunk")
    os.makedirs(os.path.dirname(os.path.abspath(a.out_trunk)), exist_ok=True)
    shutil.copyfile(a.src_trunk, a.out_trunk)
    log("copied the trunk in %.0f s" % (time.time() - t0))
    with open(a.out_trunk, "r+b") as out:
        for (module, gg, name, dims, offset, moved), x in zip(plan, report):
            start, size = data_start + offset, dims[1] * MG.row_bytes_of(name, dims[0])
            new = MG.encode(moved, name)
            if len(new) != size:
                raise SystemExit("%s: re-encoded to %d bytes, was %d" % (gg, len(new), size))
            out.seek(start)
            out.write(new)
            out.seek(start)
            back = MG.decode(out.read(size), name, dims[1], dims[0])
            x["reencode_error_rms"] = float(np.sqrt(((back - moved).astype(np.float64) ** 2).mean()))
    log("wrote %d tensors into %s in %.0f s; the re-encoding error at most %.5f of the weight rms" % (
        len(report), a.out_trunk, time.time() - t0, max(x["reencode_error_rms"] / max(1e-30, x["weight_rms"]) for x in report)))
    if a.records:
        os.makedirs(os.path.dirname(os.path.abspath(a.records)), exist_ok=True)
        json.dump({"src": a.src_trunk, "out": a.out_trunk, "lora": a.lora, "scale": a.scale, "rslora": rs if lora else None, "edit": a.edit, "tensors": report},
                  open(a.records, "w", encoding="utf-8"), indent=1)
        log("record: %s" % a.records)


if __name__ == "__main__":
    main()
