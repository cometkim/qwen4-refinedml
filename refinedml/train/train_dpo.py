"""train_dpo.py WEIGHTS PAIRS.jsonl --resume STAGE1_ADAPTER --out RUNDIR [options]

Stage 2 Teacher-Guided On-Policy DPO trainer for Qwen4-35B-A3B-RefinedML.

Design highlights:
  - Reuses `train_lora.load_int8` (frozen bf16/int8 routed experts + mapped n-gram table) so it fits
    comfortably on a single DGX Spark GB10 (128 GB unified memory) with zero extra base VRAM.
  - Precomputes exact Stage-1 reference log-probabilities (`ref_chosen_logp`, `ref_rejected_logp`)
    once before optimization starts (2 floats per pair) -> exact pi_ref = Stage 1 checkpoint AND
    zero reference forward overhead during training!
  - Uses chunked `lm_head` with `torch.utils.checkpoint` so 248K-vocab logits never blow up VRAM.
  - Supports length-normalized DPO (`--avg-logp`, default True) + small chosen-NLL anchor (`--sft-weight`,
    default 0.15) to avoid length/brevity hacking while preventing chosen log-prob collapse.
  - Supports both thinking (`effort=medium/high`) and non-thinking (`effort=off`) pairs, tool calls,
    and raw unclosed `<think>` rejected rollouts (`rejected.raw_gen`).
"""

from __future__ import annotations

import argparse
import gc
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


def mask_shared_learned_prefix(
    c_ids: list[int],
    c_lab: list[int],
    r_ids: list[int],
    r_lab: list[int],
) -> tuple[list[int], list[int]]:
    """Mask identical leading learned tokens shared by chosen and rejected (e.g., shared <think> on teacher-edit pairs).

    Under `--avg-logp`, identical shared <think> tokens fail to cancel whenever `len(chosen) != len(rejected)`,
    injecting a negative gradient on shared chosen <think> tokens when `len(chosen) > len(rejected)`. Masking the
    common learned prefix for the DPO contrast term restores exact cancellation while keeping full chosen labels for
    the optional SFT NLL anchor. Falls back to unmasked labels if masking would empty either side.
    """
    c_pos = [i for i, x in enumerate(c_lab) if x >= 0]
    r_pos = [i for i, x in enumerate(r_lab) if x >= 0]
    shared = 0
    for cp, rp in zip(c_pos, r_pos, strict=False):
        if c_ids[cp] == r_ids[rp] and c_lab[cp] == r_lab[rp]:
            shared += 1
        else:
            break
    if shared == 0 or shared >= len(c_pos) or shared >= len(r_pos):
        return list(c_lab), list(r_lab)
    c_out = list(c_lab)
    r_out = list(r_lab)
    for k in range(shared):
        c_out[c_pos[k]] = -100
        r_out[r_pos[k]] = -100
    return c_out, r_out


def encode_pair_side(
    tok: Any,
    prompt_turns: list[dict[str, Any]],
    side: dict[str, Any],
    *,
    effort: str,
    tools: Any,
    max_len: int,
    mask_empty_think: bool = False,
) -> tuple[list[int], list[int]] | None:
    """Encode (prompt_turns + one assistant side) into (input_ids, labels) with loss only on the final assistant side.

    Preserves prior assistant `<think>` in context (`preserve_thinking=True`) to match rollout sampling and eval
    (TITO parity), while restricting loss strictly to the final candidate turn.
    """
    if "raw_gen" in side and side["raw_gen"] is not None:
        tool_defs = tools if isinstance(tools, list) else ([TL.WRITE] if tools else None)
        preserve = effort != "off"
        msgs, _ = TL._normalize_chat_messages(prompt_turns, effort=effort, preserve=preserve)
        try:
            prompt_txt = tok.apply_chat_template(
                msgs,
                tools=tool_defs,
                add_generation_prompt=True,
                tokenize=False,
                reasoning_effort=effort,
                preserve_thinking=preserve,
            )
        except TypeError:
            prompt_txt = tok.apply_chat_template(
                msgs, tools=tool_defs, add_generation_prompt=True, tokenize=False, reasoning_effort=effort
            )
        raw_txt = str(side["raw_gen"])
        if effort != "off" and raw_txt and not raw_txt.startswith(TL.NL):
            raw_txt = TL.NL + raw_txt
        p_ids = tok(prompt_txt, add_special_tokens=False)["input_ids"]
        g_ids = tok(raw_txt, add_special_tokens=False)["input_ids"]
        if not g_ids or len(p_ids) + len(g_ids) > max_len:
            return None
        ids = p_ids + g_ids
        labels = [-100] * len(p_ids) + g_ids
        return ids, labels

    # Structured assistant turn: preserve prior <think> in context, learn only the final candidate turn.
    ass_turn: dict[str, Any] = {
        "role": "assistant",
        "think": side.get("think") or "",
        "answer": side.get("answer") or "",
    }
    if side.get("tool_calls"):
        ass_turn["tool_calls"] = side["tool_calls"]
    conv_ex = {
        "effort": effort,
        "tools": tools,
        "history": "drop",
        "preserve_thinking": effort != "off",
        "turns": [*prompt_turns, ass_turn],
    }
    return TL.encode_conv(tok, conv_ex, max_len, mask_empty_think=mask_empty_think)


def dpo_loss_fn(
    pol_chosen: torch.Tensor,
    pol_rejected: torch.Tensor,
    ref_chosen: torch.Tensor,
    ref_rejected: torch.Tensor,
    *,
    beta: float,
    sft_weight: float = 0.0,
    chosen_avg_logp: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute scalar DPO loss (+ optional chosen-NLL anchor) and diagnostic metrics."""
    chosen_delta = pol_chosen - ref_chosen
    rejected_delta = pol_rejected - ref_rejected
    margin = beta * (chosen_delta - rejected_delta)
    dpo = -F.logsigmoid(margin)
    nll = -(chosen_avg_logp if chosen_avg_logp is not None else pol_chosen)
    loss = dpo + sft_weight * nll if sft_weight > 0.0 else dpo
    metrics = {
        "dpo": float(dpo.detach()),
        "nll": float(nll.detach()),
        "margin": float(margin.detach()),
        "acc": 1.0 if float(margin.detach()) > 0.0 else 0.0,
        "c_delta": float(chosen_delta.detach()),
        "r_delta": float(rejected_delta.detach()),
    }
    return loss, metrics


def sequence_logp(
    inner: Any,
    ids: list[int],
    labels: list[int],
    *,
    device: str,
    head_chunk: int = 512,
    avg_logp: bool = True,
    dpo_labels: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute (score_logp, full_avg_logp) over learned positions of one sequence using chunked lm_head.

    When `dpo_labels` is provided (e.g., shared-<think>-prefix masked under `--avg-logp`), `score_logp` is computed
    strictly over `dpo_labels != -100` while `full_avg_logp` still averages over all `labels != -100` for the SFT anchor.
    """
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    inp = torch.tensor([ids], dtype=torch.long, device=device)
    lab = torch.tensor([labels], dtype=torch.long, device=device)
    take = lab[:, 1:] != -100
    q4m.Qwen4MoeTextExperts.pad_rows = None
    hidden = inner.model(input_ids=inp).last_hidden_state
    states = hidden[:, :-1][take]
    want = lab[:, 1:][take]
    n_tok = int(want.numel())
    if n_tok == 0:
        raise ValueError("sequence_logp: zero learned tokens")

    def piece(s: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = inner.lm_head(s).float()
        return -F.cross_entropy(logits, y, reduction="none")

    if not head_chunk or states.shape[0] <= head_chunk:
        tok_lp = piece(states, want)
    elif not torch.is_grad_enabled():
        tok_lp = torch.cat(
            [piece(states[i : i + head_chunk], want[i : i + head_chunk]) for i in range(0, states.shape[0], head_chunk)]
        )
    else:
        tok_lp = torch.cat(
            [
                checkpoint(piece, states[i : i + head_chunk], want[i : i + head_chunk], use_reentrant=False)
                for i in range(0, states.shape[0], head_chunk)
            ]
        )
    full_avg_lp = tok_lp.sum() / float(n_tok)
    if dpo_labels is not None:
        dlab = torch.tensor([dpo_labels], dtype=torch.long, device=device)
        d_keep = (dlab[:, 1:] != -100)[take]
        if int(d_keep.sum().item()) == 0:
            raise ValueError("sequence_logp: zero learned tokens after shared-prefix mask")
        d_lp = tok_lp[d_keep]
        d_score = d_lp.mean() if avg_logp else d_lp.sum()
        return d_score, full_avg_lp
    return (full_avg_lp if avg_logp else tok_lp.sum()), full_avg_lp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="Base Qwen4-35B-A3B HF weights directory")
    ap.add_argument("pairs", help="DPO preference pairs JSONL")
    ap.add_argument("--resume", required=True, help="Stage 1 LoRA adapter directory (also used as exact pi_ref!)")
    ap.add_argument("--out", required=True, help="Output directory for DPO adapter & log.jsonl")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument(
        "--beta", type=float, default=0.5, help="DPO temperature (0.5-1.0 for --avg-logp; 0.1 for sum-logp)"
    )
    ap.add_argument(
        "--sft-weight", type=float, default=0.15, help="Chosen-NLL anchor weight (prevents chosen logp drift)"
    )
    ap.add_argument(
        "--avg-logp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Length-normalized per-token logp (prevents brevity hacking)",
    )
    ap.add_argument("--accum", type=int, default=8, help="Pairs per optimizer step")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--head-chunk", type=int, default=512)
    ap.add_argument("--save-every", type=int, default=40)
    ap.add_argument("--log-every", type=int, default=4)
    ap.add_argument("--bench", type=int, default=0, help="Run N optimizer steps and exit without saving")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--experts", choices=("bf16", "int8"), default="bf16")
    ap.add_argument("--ngram", choices=("cuda", "cpu", "file"), default="file")
    ap.add_argument("--mem-cap", type=float, default=0.82)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--router-lora-rank", type=int, default=0, help="attach fresh mlp.gate Router LoRA if Stage 1 did not have one (0 keeps Stage-1 setting)")
    ap.add_argument("--router-lora-alpha", type=float, default=4.0, help="alpha for fresh mlp.gate Router LoRA")
    ap.add_argument("--router-lora-layers", default="", help="optional layer range/list for fresh Router LoRA (e.g. '12..39')")
    ap.add_argument("--router-lr-mult", type=float, default=0.25, help="LR multiplier for mlp.gate Router LoRA params relative to --lr")
    ap.add_argument("--optimizer", choices=("auto", "adamw_fused", "adamw_bf16"), default="auto")
    ap.add_argument("--lora-dtype", choices=("fp32", "bf16"), default="fp32")
    ap.add_argument("--blackwell-fuse", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--triton-grouped-mm", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fla-conv1d", action=argparse.BooleanOptionalAction, default=True,
                    help="route the DeltaNet causal conv1d through fla.modules.causal_conv1d (Triton) instead of the "
                         "F.conv1d reference fallback (default: True when FLA is importable)")
    ap.add_argument("--tito-probe", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--static-edit", default="", help="a JSON of static weight edits against loops (refinedml.train.static_edit): in the weights, frozen, "
                                                     "under the Stage-1 adapter - the edit the stage's checkpoints are served under")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)

    # Read adapter config from Stage 1 resume checkpoint so rank/alpha/rslora/targets/router_lora match 100%
    from refinedml.train.router_lora import (
        attach_router_lora,
        build_target_regex,
        infer_peft_targets_from_adapter,
        load_router_lora,
        parse_layer_ids,
        save_router_lora,
    )

    with open(os.path.join(a.resume, "adapter_config.json"), encoding="utf-8") as cfg_fh:
        acfg = json.loads(cfg_fh.read())
    rank = int(acfg["r"])
    alpha = int(acfg["lora_alpha"])
    rslora = bool(acfg.get("use_rslora", False))
    targets = infer_peft_targets_from_adapter(a.resume)
    has_lm_head = "lm_head" in targets

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(a.weights, "tokenizer-compat"))
    if a.tito_probe:
        from refinedml.eval.tito_probe import probe_chat_template

        tito_rep = probe_chat_template(tok)
        print(
            f"[dpo] tito_probe: ok={tito_rep.ok} effort_think={tito_rep.effort_opens_think} "
            f"tool_think={tito_rep.tool_chain_keeps_think} preserve_think={tito_rep.preserve_thinking_keeps_think}",
            flush=True,
        )
        if not tito_rep.ok:
            sys.exit("tito_probe failed: " + "; ".join(tito_rep.issues))
    with open(a.pairs, encoding="utf-8") as pairs_fh:
        raw_rows = [json.loads(ln) for ln in pairs_fh if ln.strip()]
    pairs_enc: list[dict[str, Any]] = []
    dropped = 0
    for r in raw_rows:
        ch = encode_pair_side(
            tok, r["prompt_turns"], r["chosen"], effort=r["effort"], tools=r.get("tools", False), max_len=a.max_len
        )
        rj = encode_pair_side(
            tok, r["prompt_turns"], r["rejected"], effort=r["effort"], tools=r.get("tools", False), max_len=a.max_len
        )
        if ch is None or rj is None:
            dropped += 1
            continue
        c_dpo_lab, r_dpo_lab = (
            mask_shared_learned_prefix(ch[0], ch[1], rj[0], rj[1]) if a.avg_logp else (ch[1], rj[1])
        )
        pairs_enc.append(
            {"id": r["id"], "group": r.get("group", "dpo"), "c": ch, "r": rj, "c_dpo_lab": c_dpo_lab, "r_dpo_lab": r_dpo_lab}
        )

    print(
        f"[dpo] Loaded {len(pairs_enc)} pairs ({dropped} dropped > max_len {a.max_len}); "
        f"adapter r={rank} alpha={alpha} rslora={rslora} lm_head={has_lm_head}; "
        f"beta={a.beta} sft_weight={a.sft_weight} avg_logp={a.avg_logp}",
        flush=True,
    )
    if not pairs_enc:
        sys.exit("No valid DPO pairs.")
    if a.dry_run:
        steps = max(1, round(math.ceil(len(pairs_enc) / a.accum) * a.epochs))
        c_lens = [len(p["c"][0]) for p in pairs_enc]
        r_lens = [len(p["r"][0]) for p in pairs_enc]
        print(
            f"[dpo] DRY RUN OK: {steps} steps, chosen len med={sorted(c_lens)[len(c_lens) // 2]} max={max(c_lens)}, rejected len med={sorted(r_lens)[len(r_lens) // 2]} max={max(r_lens)}",
            flush=True,
        )
        return

    torch.cuda.set_per_process_memory_fraction(a.mem_cap, torch.cuda.current_device())
    model = TL.load_int8(a.weights, a.device, a.experts, a.ngram)
    if a.static_edit:
        # the same edit Stage 1 trained under, before the adapter goes on (the reference model is this edited model)
        from refinedml.train.static_edit import apply_static_edit, load_edit

        print(f"[dpo] the static edit {a.static_edit}: {apply_static_edit(model, load_edit(a.static_edit))} matrices scaled", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file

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
    saved = load_file(os.path.join(a.resume, "adapter_model.safetensors"))
    named = {k.replace(".default.", "."): p for k, p in model.named_parameters() if p.requires_grad}
    copied = 0
    with torch.no_grad():
        for k, v in saved.items():
            nk = k.replace(".default.", ".")
            if nk in named:
                named[nk].copy_(v.to(a.device, named[nk].dtype))
                copied += 1
    inner = model.base_model.model
    router_params, rtr_meta = load_router_lora(inner, a.resume, a.device)
    if not router_params and a.router_lora_rank > 0:
        rtr_layers = parse_layer_ids(a.router_lora_layers, len(inner.model.layers))
        router_params = attach_router_lora(
            inner,
            rank=a.router_lora_rank,
            alpha=a.router_lora_alpha,
            rslora=rslora,
            layer_ids=rtr_layers,
        )
        rtr_meta = {"r": a.router_lora_rank, "lora_alpha": a.router_lora_alpha, "layers": len(rtr_layers), "fresh": True}
    print(
        f"[dpo] Loaded {copied}/{len(named)} Stage-1 adapter tensors from {a.resume} "
        f"(targets={targets}, router_lora={rtr_meta or 'none'})",
        flush=True,
    )
    model.print_trainable_parameters()
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    from refinedml.train.adamw_bf16 import AdamWBF16, clip_and_step
    from refinedml.train.triton_kernels import enable_blackwell_fusions, warmup_fla_causal_conv1d

    q4m.Qwen4MoeTextExperts.live_rows = None
    if a.triton_grouped_mm is not None:
        q4m.Qwen4MoeTextExperts.use_triton_grouped_mm = bool(a.triton_grouped_mm)
    if a.blackwell_fuse and str(a.device).startswith("cuda"):
        fused_counts = enable_blackwell_fusions(inner, enabled=True, use_fla_conv1d=a.fla_conv1d)
        print(f"[dpo] blackwell_fuse: compiled {fused_counts}", flush=True)
        if fused_counts["fla_causal_conv1d"]:
            print(f"[dpo] fla_causal_conv1d: warmed up in "
                  f"{warmup_fla_causal_conv1d(a.device, next(inner.parameters()).dtype):.1f}s", flush=True)

    rtr_set = {id(p) for p in router_params}
    if a.lora_dtype == "bf16":
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad and id(p) not in rtr_set and p.dtype != torch.bfloat16:
                    p.data = p.data.to(torch.bfloat16)

    # Step 1: Precompute exact Stage-1 reference logps once (in the exact same dtype & dropout=0 as policy!)
    t_ref = time.time()
    model.eval()
    ref_cache: list[tuple[float, float]] = []
    with torch.no_grad():
        for idx, p in enumerate(pairs_enc):
            rc_lp, _ = sequence_logp(
                inner,
                p["c"][0],
                p["c"][1],
                device=a.device,
                head_chunk=a.head_chunk,
                avg_logp=a.avg_logp,
                dpo_labels=p["c_dpo_lab"],
            )
            rr_lp, _ = sequence_logp(
                inner,
                p["r"][0],
                p["r"][1],
                device=a.device,
                head_chunk=a.head_chunk,
                avg_logp=a.avg_logp,
                dpo_labels=p["r_dpo_lab"],
            )
            ref_cache.append((float(rc_lp), float(rr_lp)))
            if (idx + 1) % 50 == 0 or idx + 1 == len(pairs_enc):
                print(
                    f"[dpo] Precomputed ref logps: {idx + 1}/{len(pairs_enc)} ({time.time() - t_ref:.1f}s)", flush=True
                )
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: DPO optimization
    base_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad and id(p) not in rtr_set]
    rtr_named = [(f"router_lora.{i}", p) for i, p in enumerate(router_params)]
    base_params = [p for _, p in base_named]
    params = base_params + list(router_params)
    param_groups = [{"params": base_params, "param_names": [n for n, _ in base_named], "lr": a.lr}]
    if router_params:
        param_groups.append(
            {"params": list(router_params), "param_names": [n for n, _ in rtr_named], "lr": a.lr * a.router_lr_mult}
        )
    has_bf16_trainable = any(p.dtype == torch.bfloat16 for p in params)
    use_adamw_bf16 = a.optimizer == "adamw_bf16" or (a.optimizer == "auto" and has_bf16_trainable)
    if use_adamw_bf16:
        opt = AdamWBF16(param_groups, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        print(f"[dpo] optimizer: {opt.describe()}", flush=True)
    else:
        opt = torch.optim.AdamW(
            [{"params": g["params"], "lr": g["lr"]} for g in param_groups],
            a.lr,
            betas=(0.9, 0.95),
            weight_decay=0.0,
            fused=True,
        )
        print(f"[dpo] optimizer: torch.optim.AdamW(fused=True), {len(params)} fp32 tensors", flush=True)
    steps_per_epoch = math.ceil(len(pairs_enc) / a.accum)
    total_steps = max(1, round(steps_per_epoch * a.epochs))
    warm = max(1, total_steps // 10)

    def lr_factor(step_idx: int) -> float:
        if step_idx < warm:
            return (step_idx + 1) / warm
        t = (step_idx - warm) / max(1, total_steps - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "log.jsonl")
    print(
        f"the plan: {total_steps} steps of {a.accum} pairs ({len(pairs_enc)} pairs, {a.epochs} ep, lr {a.lr}, beta {a.beta})",
        flush=True,
    )

    step = 0
    t0 = time.time()
    step_t0 = time.time()
    acc_stats = {"loss": 0.0, "dpo": 0.0, "nll": 0.0, "margin": 0.0, "acc": 0.0, "n": 0, "tok": 0}
    done = False
    while not done:
        order = list(range(len(pairs_enc)))
        random.shuffle(order)
        for b in range(0, len(order), a.accum):
            batch_idx = order[b : b + a.accum]
            model.train(True)
            valid = 0
            for idx in batch_idx:
                p = pairs_enc[idx]
                rc_val, rr_val = ref_cache[idx]
                grad_snap = [None if prm.grad is None else prm.grad.detach().clone() for prm in params]
                try:
                    pc_lp, pc_avg = sequence_logp(
                        inner,
                        p["c"][0],
                        p["c"][1],
                        device=a.device,
                        head_chunk=a.head_chunk,
                        avg_logp=a.avg_logp,
                        dpo_labels=p["c_dpo_lab"],
                    )
                    pr_lp, _ = sequence_logp(
                        inner,
                        p["r"][0],
                        p["r"][1],
                        device=a.device,
                        head_chunk=a.head_chunk,
                        avg_logp=a.avg_logp,
                        dpo_labels=p["r_dpo_lab"],
                    )
                    rc_t = torch.tensor(rc_val, device=pc_lp.device, dtype=pc_lp.dtype)
                    rr_t = torch.tensor(rr_val, device=pr_lp.device, dtype=pr_lp.dtype)
                    loss, m = dpo_loss_fn(
                        pc_lp, pr_lp, rc_t, rr_t, beta=a.beta, sft_weight=a.sft_weight, chosen_avg_logp=pc_avg
                    )
                    (loss / float(len(batch_idx))).backward()
                    acc_stats["loss"] += float(loss.detach())
                    for k in ("dpo", "nll", "margin", "acc"):
                        acc_stats[k] += m[k]
                    acc_stats["n"] += 1
                    acc_stats["tok"] += len(p["c"][0]) + len(p["r"][0])
                    valid += 1
                except torch.cuda.OutOfMemoryError:
                    print(f"[dpo] OOM on pair {p['id']}, rolling back partial grads & skipping", flush=True)
                    for prm, g_old in zip(params, grad_snap, strict=True):
                        prm.grad = g_old
                    gc.collect()
                    torch.cuda.empty_cache()
                finally:
                    del grad_snap
            if valid:
                if valid < len(batch_idx):
                    rescale = float(len(batch_idx)) / float(valid)
                    for prm in params:
                        if prm.grad is not None:
                            prm.grad.mul_(rescale)
                clip_and_step(opt, params, 1.0)
                sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == 1 or a.bench:
                n = max(1, acc_stats["n"])
                dt = max(1e-3, time.time() - step_t0)
                rec = {
                    "step": step,
                    "of": total_steps,
                    "loss": round(acc_stats["loss"] / n, 4),
                    "dpo": round(acc_stats["dpo"] / n, 4),
                    "nll": round(acc_stats["nll"] / n, 4),
                    "margin": round(acc_stats["margin"] / n, 4),
                    "acc": round(acc_stats["acc"] / n, 3),
                    "tok_s": round(acc_stats["tok"] / dt, 1),
                    "lr": sched.get_last_lr()[0],
                    "min": round((time.time() - t0) / 60, 1),
                    "peak_gib": round(torch.cuda.max_memory_allocated(a.device) / 2**30, 1),
                }
                print(json.dumps(rec), flush=True)
                with open(log_path, "a", encoding="utf-8") as log_fh:
                    log_fh.write(json.dumps(rec) + "\n")
                acc_stats = {"loss": 0.0, "dpo": 0.0, "nll": 0.0, "margin": 0.0, "acc": 0.0, "n": 0, "tok": 0}
                step_t0 = time.time()
            if a.bench and step >= a.bench:
                done = True
                break
            if not a.bench and (step % a.save_every == 0 or step == total_steps):
                save_dir = os.path.join(a.out, "final" if step == total_steps else f"step-{step}")
                model.save_pretrained(save_dir)
                save_router_lora(inner, save_dir)
            if step >= total_steps:
                done = True
                break


if __name__ == "__main__":
    main()
