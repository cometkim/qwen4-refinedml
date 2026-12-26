"""train_mopd.py WEIGHTS ROLLOUTS.jsonl --teacher-t1 DIR --teacher-t2 DIR --out RUNDIR [options]

Stage 2 Multi-Teacher On-Policy Distillation (MOPD, arXiv:2606.30406v1, Eq. 4) for Qwen4-35B-A3B-RefinedML.

Fuses three specialized same-base teachers into one student LoRA in a SINGLE 65.5 GiB BF16 base model load
on DGX Spark GB10 (zero extra base VRAM):
  - `t1` : Short 22-language translation + natural transliteration/SFX specialist LoRA (`--teacher-t1`)
  - `t2` : Long-document + structured batch localization specialist LoRA (`--teacher-t2`)
  - `t3` : Unmodified `stock` Qwen4-35B-A3B self (`disable_adapter()`) for coding/math/reasoning/agentic

Key design guarantees (from MOPD paper & our verified Spark findings):
  1. **Bit-exact `0.00e+00` deterministic forward** (`use_cache=False` + deterministic FP32 MoE reduction in
     `train_lora.py`) so teacher logprobs, initial student logprobs, and training steps have zero forward noise.
  2. **1ms `11.8 MB` LoRA hot-swap precomputation:** Precomputes exact per-token BF16 teacher logprobs
     `log pi_{T(d)}(y_t)` (cached to disk as compact FP16 `.pt` tensor list) by swapping `t1`/`t2`/`disabled`
     on the single loaded base before optimization starts, plus logs the exact `§4.4.2` initial KL distance
     `mean(log pi_init - log pi_{T(d)})` per domain as a pre-fusion health gate.
  3. **Per-sequence `1/|y|` length-normalized reverse-KL PG loss (Eq. 4):**
        A_t = clip(log pi_{T(d)}(y_t) - log pi_theta(y_t), -adv_clip, +adv_clip)   (detached)
        L_MOPD(y) = -(1 / |y|) * sum_t A_t * log pi_theta(y_t) - entropy_coef * H(pi_theta)
     Normalizing by `1/|y|` prevents long `t2`/`t3` sequences from starving short `t1` translations.
  4. **Explicit per-step domain ratio stratification** (`--domain-ratios t1:0.35,t2:0.35,t3:0.30`).
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_lora as TL
import train_rl as TRL


def mopd_sequence_loss(
    student_tok_lp: torch.Tensor,
    teacher_tok_lp: torch.Tensor,
    mean_ent: torch.Tensor,
    *,
    adv_clip: float = 5.0,
    entropy_coef: float = 0.001,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Per-sequence `1/|y|` length-normalized reverse-KL policy gradient loss (MOPD Eq. 4).

    When teacher logp > student logp, `adv > 0`, so minimizing `-mean(sg(adv) * student_tok_lp)` pushes
    `student_tok_lp` UP toward the teacher; when teacher logp < student logp, `adv < 0`, pulling it DOWN.
    """
    if student_tok_lp.ndim != 1 or teacher_tok_lp.shape != student_tok_lp.shape:
        raise ValueError(
            f"mopd_sequence_loss: shape mismatch student={tuple(student_tok_lp.shape)} vs teacher={tuple(teacher_tok_lp.shape)}"
        )
    if student_tok_lp.numel() == 0:
        raise ValueError("mopd_sequence_loss: zero learned tokens")
    with torch.no_grad():
        raw_adv = teacher_tok_lp.float() - student_tok_lp.detach().float()
        adv = raw_adv.clamp(-adv_clip, adv_clip)
        clip_frac = float((raw_adv.abs() > adv_clip).float().mean().item())
        # Empirical reverse-KL proxy per token: E_{y ~ pi_s}[log pi_s(y_t) - log pi_T(y_t)]
        rev_kl_est = float((-raw_adv).mean().item())
        abs_gap = float(raw_adv.abs().mean().item())
    pg_loss = -(adv.to(student_tok_lp.dtype) * student_tok_lp).mean()
    loss = pg_loss - entropy_coef * mean_ent
    return loss, {
        "loss": float(loss.detach().item()),
        "pg": float(pg_loss.detach().item()),
        "rev_kl": rev_kl_est,
        "abs_gap": abs_gap,
        "clip_frac": clip_frac,
        "ent": float(mean_ent.detach().item()),
    }


def parse_domain_ratios(spec: str) -> dict[str, float]:
    """Parse `--domain-ratios t1:0.35,t2:0.35,t3:0.30` into normalized positive weights."""
    out: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":", 1)
        val = float(v.strip())
        if val <= 0.0:
            raise ValueError(f"domain ratio must be > 0, got {part!r}")
        out[k.strip()] = val
    if not out:
        raise ValueError("empty domain ratios")
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()}


def build_domain_step_plan(
    by_domain: dict[str, list[int]],
    ratios: dict[str, float],
    *,
    accum: int,
    total_steps: int,
    rng: random.Random,
) -> list[list[int]]:
    """Build explicit per-step stratified domain batches matching `ratios` across `total_steps`."""
    active = {d: list(idxs) for d, idxs in by_domain.items() if idxs and d in ratios}
    if not active:
        raise ValueError("No active domain rollouts matching ratios")
    # Allocate integer slots per step proportional to ratios (Hamilton largest-remainder rounding)
    norm_tot = sum(ratios[d] for d in active)
    exact = {d: accum * (ratios[d] / norm_tot) for d in active}
    slots = {d: max(1, math.floor(v)) for d, v in exact.items()}
    while sum(slots.values()) > accum:
        cand = max((d for d in slots if slots[d] > 1), key=lambda d: slots[d] - exact[d])
        slots[cand] -= 1
    while sum(slots.values()) < accum:
        cand = max(slots, key=lambda d: exact[d] - slots[d])
        slots[cand] += 1

    pools: dict[str, list[int]] = {}
    cursors: dict[str, int] = {}
    for d, idxs in active.items():
        p = list(idxs)
        rng.shuffle(p)
        pools[d] = p
        cursors[d] = 0

    plan: list[list[int]] = []
    for _ in range(total_steps):
        batch: list[int] = []
        for d in sorted(slots):
            for _ in range(slots[d]):
                if cursors[d] >= len(pools[d]):
                    rng.shuffle(pools[d])
                    cursors[d] = 0
                batch.append(pools[d][cursors[d]])
                cursors[d] += 1
        rng.shuffle(batch)
        plan.append(batch)
    return plan


def token_logp_and_entropy(
    inner: Any,
    ids: list[int],
    labels: list[int],
    *,
    device: str,
    head_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-learned-token log-probabilities `[n_tok]` and scalar mean token entropy in one chunked pass."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    inp = torch.tensor([ids], dtype=torch.long, device=device)
    lab = torch.tensor([labels], dtype=torch.long, device=device)
    take = lab[:, 1:] != -100
    q4m.Qwen4MoeTextExperts.pad_rows = None
    hidden = inner.model(input_ids=inp, use_cache=False).last_hidden_state
    states = hidden[:, :-1][take]
    want = lab[:, 1:][take]
    if int(want.numel()) == 0:
        raise ValueError("token_logp_and_entropy: zero learned tokens")

    def piece(s: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = inner.lm_head(s).float()
        logp_all = F.log_softmax(logits, dim=-1)
        tok_lp = logp_all.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        tok_ent = -(logp_all.exp() * logp_all).sum(dim=-1)
        return torch.stack([tok_lp, tok_ent], dim=-1)

    if not head_chunk or states.shape[0] <= head_chunk:
        packed = piece(states, want)
    elif not torch.is_grad_enabled():
        packed = torch.cat(
            [piece(states[i : i + head_chunk], want[i : i + head_chunk]) for i in range(0, states.shape[0], head_chunk)],
            dim=0,
        )
    else:
        packed = torch.cat(
            [
                checkpoint(piece, states[i : i + head_chunk], want[i : i + head_chunk], use_reentrant=False)
                for i in range(0, states.shape[0], head_chunk)
            ],
            dim=0,
        )
    return packed[:, 0], packed[:, 1].mean()


def _load_adapter_tensors(adapter_dir: str) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    raw = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    return {k.replace(".default.", "."): v.cpu() for k, v in raw.items()}


def _copy_adapter_into_model(model: Any, tensors: dict[str, torch.Tensor], device: str) -> int:
    named = {k.replace(".default.", "."): p for k, p in model.named_parameters() if p.requires_grad}
    copied = 0
    with torch.no_grad():
        for nk, p in named.items():
            if nk in tensors:
                p.copy_(tensors[nk].to(device, p.dtype))
                copied += 1
    return copied


def _zero_lora_b_init(model: Any) -> None:
    """Re-initialize LoRA B weights to zero so fresh student starts identically at unmodified `stock`."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and "lora_B" in name:
                p.zero_()


def _teachers_fingerprint(teacher_dirs: dict[str, str]) -> str:
    h = hashlib.sha256()
    for dom in sorted(teacher_dirs):
        tdir = teacher_dirs[dom]
        h.update(f"{dom}:".encode())
        if tdir == "stock":
            h.update(b"stock|")
        else:
            h.update(TRL._adapter_fingerprint(tdir).encode())
            h.update(b"|")
    return h.hexdigest()[:20]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="Base Qwen4-35B-A3B HF weights directory")
    ap.add_argument("rollouts", help="On-policy rollouts JSONL with `domain` in {t1, t2, t3}")
    ap.add_argument("--teacher-t1", required=True, help="Specialist T1 LoRA adapter directory (short/translit)")
    ap.add_argument("--teacher-t2", required=True, help="Specialist T2 LoRA adapter directory (long-doc/batch)")
    ap.add_argument("--init-adapter", default="", help="Optional student init LoRA (empty = fresh stock init)")
    ap.add_argument("--out", required=True, help="Output directory for MOPD student adapter & log.jsonl")
    ap.add_argument("--domain-ratios", default="t1:0.35,t2:0.35,t3:0.30")
    ap.add_argument("--steps", type=int, default=60, help="Total optimizer steps")
    ap.add_argument("--accum", type=int, default=16, help="Rollout sequences per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--adv-clip", type=float, default=5.0, help="MOPD Eq. 4 token advantage clip")
    ap.add_argument("--entropy-coef", type=float, default=0.001)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--head-chunk", type=int, default=512)
    ap.add_argument("--teacher-cache", default="", help="Optional .pt cache path for precomputed BF16 teacher tok_lp")
    ap.add_argument("--log-every", type=int, default=4)
    ap.add_argument("--save-every", type=int, default=30)
    ap.add_argument("--eval-vals", default="", help="Comma-separated val JSONLs to evaluate after training")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--experts", choices=("bf16", "int8"), default="bf16")
    ap.add_argument("--ngram", choices=("cuda", "cpu", "file"), default="file")
    ap.add_argument("--mem-cap", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--optimizer", choices=("auto", "adamw_fused", "adamw_bf16"), default="adamw_bf16")
    ap.add_argument("--lora-dtype", choices=("fp32", "bf16"), default="bf16")
    ap.add_argument("--blackwell-fuse", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--triton-grouped-mm", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fla-conv1d", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tito-probe", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    rng = random.Random(a.seed)
    ratios = parse_domain_ratios(a.domain_ratios)

    from refinedml.train.router_lora import (
        build_target_regex,
        infer_peft_targets_from_adapter,
        save_router_lora,
    )

    # Verify T1 and T2 share identical LoRA architecture (r, alpha, rslora, targets) for clean single-load hot-swap
    with open(os.path.join(a.teacher_t1, "adapter_config.json"), encoding="utf-8") as fh1:
        cfg1 = json.loads(fh1.read())
    with open(os.path.join(a.teacher_t2, "adapter_config.json"), encoding="utf-8") as fh2:
        cfg2 = json.loads(fh2.read())
    t1_targets = infer_peft_targets_from_adapter(a.teacher_t1)
    t2_targets = infer_peft_targets_from_adapter(a.teacher_t2)
    if (
        int(cfg1["r"]) != int(cfg2["r"])
        or int(cfg1["lora_alpha"]) != int(cfg2["lora_alpha"])
        or bool(cfg1.get("use_rslora", False)) != bool(cfg2.get("use_rslora", False))
        or t1_targets != t2_targets
    ):
        sys.exit(
            f"[mopd] Teacher LoRA config mismatch: T1=({cfg1['r']},{cfg1['lora_alpha']},{t1_targets}) "
            f"vs T2=({cfg2['r']},{cfg2['lora_alpha']},{t2_targets})"
        )
    rank = int(cfg1["r"])
    alpha = int(cfg1["lora_alpha"])
    rslora = bool(cfg1.get("use_rslora", False))
    targets = t1_targets

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(a.weights, "tokenizer-compat"))
    if a.tito_probe:
        from refinedml.eval.tito_probe import probe_chat_template

        tito_rep = probe_chat_template(tok)
        print(
            f"[mopd] tito_probe: ok={tito_rep.ok} effort_think={tito_rep.effort_opens_think} "
            f"tool_think={tito_rep.tool_chain_keeps_think} preserve_think={tito_rep.preserve_thinking_keeps_think}",
            flush=True,
        )
        if not tito_rep.ok:
            sys.exit("tito_probe failed: " + "; ".join(tito_rep.issues))

    # Load flat or grouped on-policy rollouts
    items: list[dict[str, Any]] = []
    dropped = 0
    with open(a.rollouts, encoding="utf-8") as rfh:
        for ln in rfh:
            if not ln.strip():
                continue
            rec = json.loads(ln)
            dom = str(rec.get("domain") or "").strip()
            if dom not in ("t1", "t2", "t3"):
                dropped += 1
                continue
            cands = rec.get("rollouts") if isinstance(rec.get("rollouts"), list) else [rec]
            for c_idx, cand in enumerate(cands):
                if str(cand.get("finish") or "").startswith("error:"):
                    dropped += 1
                    continue
                enc = TRL.encode_rollout_candidate(
                    tok,
                    rec["prompt_turns"],
                    cand,
                    effort=str(rec.get("effort", "high")),
                    tools=rec.get("tools", False),
                    max_len=a.max_len,
                )
                if enc is None:
                    dropped += 1
                    continue
                ids, labels = enc
                n_learn = sum(1 for x in labels[1:] if x != -100)
                if n_learn == 0:
                    dropped += 1
                    continue
                items.append(
                    {
                        "id": f"{rec['id']}#{c_idx}",
                        "domain": dom,
                        "ids": ids,
                        "labels": labels,
                        "n_learn": n_learn,
                    }
                )

    by_domain: dict[str, list[int]] = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_domain[it["domain"]].append(i)
    dom_counts = {d: len(v) for d, v in sorted(by_domain.items())}
    plan = build_domain_step_plan(by_domain, ratios, accum=a.accum, total_steps=a.steps, rng=rng)
    print(
        f"[mopd] Loaded {len(items)} rollouts ({dom_counts}, {dropped} dropped) | "
        f"{a.steps} steps x {a.accum} seq/step | ratios={ratios} | lr={a.lr} clip={a.adv_clip} targets={targets}",
        flush=True,
    )
    if a.dry_run:
        lens = sorted(len(it["ids"]) for it in items)
        print(
            f"[mopd] DRY RUN OK: seq_len med={lens[len(lens)//2]} max={lens[-1]} steps={len(plan)}",
            flush=True,
        )
        return

    torch.cuda.set_per_process_memory_fraction(a.mem_cap, torch.cuda.current_device())
    model = TL.load_int8(a.weights, a.device, a.experts, a.ngram)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        model,
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            use_rslora=rslora,
            target_modules=build_target_regex(targets),
        ),
    )
    inner = model.base_model.model

    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    from refinedml.train.adamw_bf16 import AdamWBF16, clip_and_step
    from refinedml.train.triton_kernels import enable_blackwell_fusions, warmup_fla_causal_conv1d

    q4m.Qwen4MoeTextExperts.live_rows = None
    if a.triton_grouped_mm is not None:
        q4m.Qwen4MoeTextExperts.use_triton_grouped_mm = bool(a.triton_grouped_mm)
    if a.blackwell_fuse and str(a.device).startswith("cuda"):
        fused_counts = enable_blackwell_fusions(inner, enabled=True, use_fla_conv1d=a.fla_conv1d)
        print(f"[mopd] blackwell_fuse: {fused_counts}", flush=True)
        if fused_counts["fla_causal_conv1d"]:
            warmup_fla_causal_conv1d(a.device, next(inner.parameters()).dtype)

    if a.lora_dtype == "bf16":
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad and p.dtype != torch.bfloat16:
                    p.data = p.data.to(torch.bfloat16)

    # Save fresh initial student LoRA snapshot (or --init-adapter) before hot-swapping teachers
    if a.init_adapter:
        init_tensors = _load_adapter_tensors(a.init_adapter)
        print(f"[mopd] Student init: {a.init_adapter} ({len(init_tensors)} tensors)", flush=True)
    else:
        _zero_lora_b_init(model)
        init_tensors = {
            k.replace(".default.", "."): p.detach().cpu().clone()
            for k, p in model.named_parameters()
            if p.requires_grad
        }
        print("[mopd] Student init: fresh stock (lora_B=0)", flush=True)

    # Step 1: Precompute exact BF16 per-token teacher logprobs via 1ms LoRA hot-swap (single base load!)
    teacher_dirs = {"t1": a.teacher_t1, "t2": a.teacher_t2, "t3": "stock"}
    tfp = _teachers_fingerprint(teacher_dirs)
    cached_lps: dict[str, torch.Tensor] = {}
    if a.teacher_cache and os.path.isfile(a.teacher_cache):
        blob = torch.load(a.teacher_cache, map_location="cpu", weights_only=True)
        if isinstance(blob, dict) and blob.get("teachers_fp") == tfp and isinstance(blob.get("items"), dict):
            cached_lps = blob["items"]
            print(f"[mopd] Loaded teacher logp cache ({len(cached_lps)} entries) from {a.teacher_cache}", flush=True)

    t_pre = time.time()
    model.eval()
    t1_tensors = _load_adapter_tensors(a.teacher_t1)
    t2_tensors = _load_adapter_tensors(a.teacher_t2)
    cache_miss = 0

    with torch.no_grad():
        for dom in ("t1", "t2", "t3"):
            dom_idxs = by_domain.get(dom, [])
            if not dom_idxs:
                continue
            need_idxs = []
            for idx in dom_idxs:
                ck = TRL._item_cache_key(items[idx]["id"], 0, items[idx]["ids"], items[idx]["labels"])
                items[idx]["ckey"] = ck
                if ck in cached_lps:
                    items[idx]["teacher_lp"] = cached_lps[ck]
                else:
                    need_idxs.append(idx)
            if not need_idxs:
                continue
            if dom == "t1":
                _copy_adapter_into_model(model, t1_tensors, a.device)
                ctx = None
            elif dom == "t2":
                _copy_adapter_into_model(model, t2_tensors, a.device)
                ctx = None
            else:
                ctx = model.disable_adapter()
            if ctx is not None:
                ctx.__enter__()
            try:
                for k_cnt, idx in enumerate(need_idxs, 1):
                    tlp, _ = token_logp_and_entropy(
                        inner, items[idx]["ids"], items[idx]["labels"], device=a.device, head_chunk=a.head_chunk
                    )
                    tlp_cpu = tlp.to(torch.float16).cpu()
                    items[idx]["teacher_lp"] = tlp_cpu
                    cached_lps[items[idx]["ckey"]] = tlp_cpu
                    cache_miss += 1
                    if k_cnt % 50 == 0 or k_cnt == len(need_idxs):
                        print(
                            f"[mopd] Precomputed teacher={dom} logp: {k_cnt}/{len(need_idxs)} ({time.time() - t_pre:.1f}s)",
                            flush=True,
                        )
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)

    del t1_tensors, t2_tensors
    if a.teacher_cache and cache_miss > 0:
        cdir = os.path.dirname(os.path.abspath(a.teacher_cache))
        if cdir:
            os.makedirs(cdir, exist_ok=True)
        torch.save({"teachers_fp": tfp, "items": cached_lps}, a.teacher_cache)
        print(f"[mopd] Saved teacher logp cache ({len(cached_lps)} entries) -> {a.teacher_cache}", flush=True)

    # Restore student initial weights & log §4.4.2 initial teacher-student KL gap on sample per domain
    _copy_adapter_into_model(model, init_tensors, a.device)
    del init_tensors
    model.eval()
    with torch.no_grad():
        for dom in ("t1", "t2", "t3"):
            sample = by_domain.get(dom, [])[:16]
            if not sample:
                continue
            gaps, rkl = [], []
            for idx in sample:
                slp, _ = token_logp_and_entropy(
                    inner, items[idx]["ids"], items[idx]["labels"], device=a.device, head_chunk=a.head_chunk
                )
                tlp = items[idx]["teacher_lp"].to(slp.device, torch.float32)
                diff = slp.float() - tlp
                rkl.append(float(diff.mean().item()))
                gaps.append(float(diff.abs().mean().item()))
            print(
                f"[mopd] init_kl_gate domain={dom} (n={len(sample)}): "
                f"mean_rev_kl={sum(rkl)/len(rkl):+.4f} nats, mean_abs_gap={sum(gaps)/len(gaps):.4f} nats",
                flush=True,
            )
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Optimizer & cosine LR schedule
    base_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in base_named]
    param_groups = [{"params": params, "param_names": [n for n, _ in base_named], "lr": a.lr}]
    has_bf16 = any(p.dtype == torch.bfloat16 for p in params)
    if a.optimizer == "adamw_bf16" or (a.optimizer == "auto" and has_bf16):
        opt = AdamWBF16(param_groups, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        print(f"[mopd] optimizer: {opt.describe()}", flush=True)
    else:
        opt = torch.optim.AdamW(
            [{"params": g["params"], "lr": g["lr"]} for g in param_groups], a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True
        )
    warm = max(1, a.steps // 10)

    def lr_factor(step_idx: int) -> float:
        if step_idx < warm:
            return (step_idx + 1) / warm
        t = (step_idx - warm) / max(1, a.steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "log.jsonl")

    t0 = time.time()
    step_t0 = time.time()
    acc = {"loss": 0.0, "rev_kl": 0.0, "abs_gap": 0.0, "clip": 0.0, "ent": 0.0, "n": 0, "tok": 0}
    dom_gap_acc: dict[str, list[float]] = collections.defaultdict(list)

    for step, batch_idxs in enumerate(plan, 1):
        model.train(True)
        valid = 0
        scale = 1.0 / float(max(1, len(batch_idxs)))
        for idx in batch_idxs:
            it = items[idx]
            grad_snap = [None if prm.grad is None else prm.grad.detach().clone() for prm in params]
            try:
                slp, ent = token_logp_and_entropy(
                    inner, it["ids"], it["labels"], device=a.device, head_chunk=a.head_chunk
                )
                tlp = it["teacher_lp"].to(slp.device, torch.float32)
                loss, m = mopd_sequence_loss(
                    slp, tlp, ent, adv_clip=a.adv_clip, entropy_coef=a.entropy_coef
                )
                (loss * scale).backward()
                acc["loss"] += m["loss"]
                acc["rev_kl"] += m["rev_kl"]
                acc["abs_gap"] += m["abs_gap"]
                acc["clip"] += m["clip_frac"]
                acc["ent"] += m["ent"]
                acc["n"] += 1
                acc["tok"] += len(it["ids"])
                dom_gap_acc[it["domain"]].append(m["abs_gap"])
                valid += 1
            except torch.cuda.OutOfMemoryError:
                print(f"[mopd] OOM on {it['id']}, rolling back grad", flush=True)
                for prm, g_old in zip(params, grad_snap, strict=True):
                    prm.grad = g_old
                gc.collect()
                torch.cuda.empty_cache()
            finally:
                del grad_snap
        if valid > 0:
            if valid < len(batch_idxs):
                rescale = float(len(batch_idxs)) / float(valid)
                for prm in params:
                    if prm.grad is not None:
                        prm.grad.mul_(rescale)
            gnorm = float(clip_and_step(opt, params, a.grad_clip))
            sched.step()
        else:
            gnorm = 0.0
        opt.zero_grad(set_to_none=True)

        if step % a.log_every == 0 or step == 1 or step == a.steps:
            n = max(1, acc["n"])
            dt = max(1e-3, time.time() - step_t0)
            per_dom = {d: round(sum(v) / len(v), 4) for d, v in sorted(dom_gap_acc.items()) if v}
            rec = {
                "algo": "mopd",
                "step": step,
                "of": a.steps,
                "loss": round(acc["loss"] / n, 5),
                "rev_kl": round(acc["rev_kl"] / n, 5),
                "abs_gap": round(acc["abs_gap"] / n, 4),
                "dom_gap": per_dom,
                "clip_frac": round(acc["clip"] / n, 4),
                "ent": round(acc["ent"] / n, 4),
                "gnorm": round(gnorm, 3),
                "lr": sched.get_last_lr()[0],
                "tok_s": round(acc["tok"] / dt, 1),
                "min": round((time.time() - t0) / 60.0, 2),
                "peak_gib": round(torch.cuda.max_memory_allocated(a.device) / 2**30, 1),
            }
            print(json.dumps(rec), flush=True)
            with open(log_path, "a", encoding="utf-8") as lfh:
                lfh.write(json.dumps(rec) + "\n")
            acc = {"loss": 0.0, "rev_kl": 0.0, "abs_gap": 0.0, "clip": 0.0, "ent": 0.0, "n": 0, "tok": 0}
            dom_gap_acc.clear()
            step_t0 = time.time()
        if step % a.save_every == 0 or step == a.steps:
            save_dir = os.path.join(a.out, "final" if step == a.steps else f"step-{step}")
            model.save_pretrained(save_dir)
            save_router_lora(inner, save_dir)

    if a.eval_vals.strip():
        model.eval()
        for vp in [p.strip() for p in a.eval_vals.split(",") if p.strip()]:
            if os.path.isfile(vp):
                print(f"[mopd] === BF16 val: {os.path.basename(vp)} ===", flush=True)
                eval_ns = argparse.Namespace(
                    eval_only=True,
                    resume=a.teacher_t1,  # triggers stock ref_kl logging inside TL.evaluate
                    device=a.device,
                    max_len=a.max_len,
                    head_chunk=a.head_chunk,
                    val=vp,
                )
                TL.evaluate(eval_ns, tok, model, path=vp)


if __name__ == "__main__":
    main()
