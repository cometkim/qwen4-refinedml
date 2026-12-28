"""train_rl.py WEIGHTS ROLLOUTS.jsonl --algo gspo|oapl --resume STAGE1_ADAPTER --out RUNDIR [options]

Unified Stage 2 RL trainer for Qwen4-35B-A3B-RefinedML supporting head-to-head controlled A/B between:
  - **GSPO** (Group Sequence Policy Optimization, Zheng et al. 2025, arXiv:2507.18071):
      Sequence-level geometric-mean importance ratio `s_i = exp(avg_lp_i - old_avg_lp_i)` with tight
      sequence clipping (`eps_low=3e-4, eps_high=4e-4`), unbiased non-negative Schulman k3 KL anchor
      against `--resume`, and matched entropy bonus.
  - **OAPL** (Optimal Advantage-based Policy Optimization with Lagged Inference policy, Ritter et al., ICLR 2027):
      Off-policy least-squares regression onto `r_i - V*(x)` where `V*(x) = beta1 * log(mean(exp(r_i/beta1)))`
      and `beta2 * (sum_lp_i - old_sum_lp_i)` provides a linear self-quenching restoring force with zero IS
      ratios, zero clipping, and automatic KL anchoring on zero-contrast (`all-pass` preservation) groups.

Design highlights:
  - Reuses `train_lora.load_int8` (`experts=bf16`, mapped n-gram table) + Blackwell Triton fusions + `AdamWBF16`
    so it runs cleanly on a single 128 GB DGX Spark GB10 with ~74 GiB peak VRAM and 0 OOM.
  - Precomputes exact BF16 `old_logp` (`sum_logp`, `avg_logp`, `entropy`, `n_tok`) under `--resume` once
    before optimization (exact BF16 parity per GEPO Appx B.1, zero extra frozen reference model in VRAM).
  - Exact sequence-by-sequence group accumulation: both GSPO and OAPL objectives decompose linearly across
    the `G` rollouts once group advantages (`A_i` or `A*_i`) are computed, giving exact group gradients at
    batch=1 sequence VRAM.
  - Optional post-training validation via `train_lora.evaluate()` on `val-r5-core` / `val-r5-preserve`.
"""

from __future__ import annotations

import argparse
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
import train_dpo as TD
import train_lora as TL


def compute_gspo_advantages(rewards: list[float], *, std_floor: float = 0.10) -> list[float]:
    """Compute within-group advantages with a std floor to prevent micro-noise blow-up on continuous rewards."""
    if not rewards:
        return []
    if max(rewards) - min(rewards) < 1e-6:
        return [0.0] * len(rewards)
    mean_r = sum(rewards) / float(len(rewards))
    var_r = sum((r - mean_r) ** 2 for r in rewards) / float(len(rewards))
    denom = max(math.sqrt(var_r), std_floor) if std_floor > 0.0 else (math.sqrt(var_r) + 1e-8)
    return [(r - mean_r) / denom for r in rewards]


def compute_oapl_vstar_and_advantages(rewards: list[float], *, beta1: float = 1.0) -> tuple[float, list[float]]:
    """Compute exact OAPL optimal value estimate V*(x) = beta1 * log(mean(exp(r/beta1))) and A*_i = r_i - V*."""
    if not rewards:
        return 0.0, []
    scaled = [r / beta1 for r in rewards]
    m = max(scaled)
    lse = m + math.log(sum(math.exp(x - m) for x in scaled) / float(len(scaled)))
    v_star = beta1 * lse
    return v_star, [r - v_star for r in rewards]


def gspo_item_loss(
    pol_avg_lp: torch.Tensor,
    old_avg_lp: torch.Tensor,
    adv: float,
    ent: torch.Tensor,
    *,
    eps_low: float = 3e-4,
    eps_high: float = 4e-4,
    kl_beta: float = 0.01,
    entropy_coef: float = 0.001,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sequence-level GSPO loss for one rollout: clipped seq ratio + non-negative Schulman k3 KL + entropy bonus."""
    log_ratio = pol_avg_lp - old_avg_lp
    ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
    clipped = ratio.clamp(1.0 - eps_low, 1.0 + eps_high)
    if abs(adv) > 1e-9:
        adv_t = pol_avg_lp.new_tensor(adv)
        surr1 = ratio * adv_t
        surr2 = clipped * adv_t
        pg_loss = -torch.minimum(surr1, surr2)
        is_clipped = float((adv > 0.0 and float(ratio.detach()) > 1.0 + eps_high) or (adv < 0.0 and float(ratio.detach()) < 1.0 - eps_low))
    else:
        pg_loss = pol_avg_lp.new_zeros(())
        is_clipped = 0.0

    # Non-negative Schulman k3 KL surrogate: exp(-Delta) - 1 + Delta >= 0
    neg_delta = (-log_ratio).clamp(-20.0, 20.0)
    kl_k3 = torch.exp(neg_delta) - 1.0 - neg_delta
    loss = pg_loss + kl_beta * kl_k3 - entropy_coef * ent
    return loss, {
        "loss": float(loss.detach()),
        "pg": float(pg_loss.detach()),
        "kl": float(kl_k3.detach()),
        "ent": float(ent.detach()),
        "ratio": float(ratio.detach()),
        "clipped": is_clipped,
        "delta_abs": float(log_ratio.detach().abs()),
    }


def oapl_item_loss(
    pol_sum_lp: torch.Tensor,
    old_sum_lp: torch.Tensor,
    pol_avg_lp: torch.Tensor,
    old_avg_lp: torch.Tensor,
    adv_star: float,
    ent: torch.Tensor,
    *,
    beta2: float = 1e-3,
    entropy_coef: float = 0.001,
    length_norm: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Off-policy OAPL squared regression loss for one rollout: (beta2 * Delta - A*)^2 - entropy_coef * H."""
    delta = (pol_avg_lp - old_avg_lp) if length_norm else (pol_sum_lp - old_sum_lp)
    adv_t = pol_avg_lp.new_tensor(adv_star)
    residual = beta2 * delta - adv_t
    mse_loss = residual.pow(2)
    loss = mse_loss - entropy_coef * ent
    # Track per-token k3 KL for apples-to-apples comparison with GSPO
    avg_delta = (pol_avg_lp - old_avg_lp).detach()
    neg_d = (-avg_delta).clamp(-20.0, 20.0)
    kl_k3 = float((torch.exp(neg_d) - 1.0 - neg_d).item())
    return loss, {
        "loss": float(loss.detach()),
        "mse": float(mse_loss.detach()),
        "kl": kl_k3,
        "ent": float(ent.detach()),
        "ratio": float(torch.exp(avg_delta.clamp(-20.0, 20.0)).item()),
        "clipped": 0.0,
        "delta_abs": float(avg_delta.abs().item()),
        "res_abs": float(residual.detach().abs().item()),
    }


def sequence_logp_and_entropy(
    inner: Any,
    ids: list[int],
    labels: list[int],
    *,
    device: str,
    head_chunk: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Compute (sum_logp, avg_logp, mean_token_entropy, n_tok) in one chunked lm_head pass."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    inp = torch.tensor([ids], dtype=torch.long, device=device)
    lab = torch.tensor([labels], dtype=torch.long, device=device)
    take = lab[:, 1:] != -100
    q4m.Qwen4MoeTextExperts.pad_rows = None
    hidden = inner.model(input_ids=inp, use_cache=False).last_hidden_state
    states = hidden[:, :-1][take]
    want = lab[:, 1:][take]
    n_tok = int(want.numel())
    if n_tok == 0:
        raise ValueError("sequence_logp_and_entropy: zero learned tokens")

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
    tok_lp = packed[:, 0]
    tok_ent = packed[:, 1]
    sum_lp = tok_lp.sum()
    avg_lp = sum_lp / float(n_tok)
    mean_ent = tok_ent.mean()
    return sum_lp, avg_lp, mean_ent, n_tok


def _item_cache_key(group_id: str, item_idx: int, ids: list[int], labels: list[int]) -> str:
    """Stable cryptographic key verifying exact token & label match for an old_logp cache entry."""
    h = hashlib.sha256()
    h.update(f"{group_id}:{item_idx}:{len(ids)}:".encode())
    h.update(",".join(map(str, ids)).encode("ascii"))
    h.update(b"|")
    h.update(",".join(map(str, labels)).encode("ascii"))
    return h.hexdigest()[:24]


def _adapter_fingerprint(resume_dir: str) -> str:
    """SHA-256 prefix of adapter_model.safetensors so old_logp cache never crosses checkpoints."""
    path = os.path.join(resume_dir, "adapter_model.safetensors")
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()[:16]


def encode_rollout_candidate(
    tok: Any,
    prompt_turns: list[dict[str, Any]],
    rollout: dict[str, Any],
    *,
    effort: str,
    tools: Any,
    max_len: int,
    mask_empty_think: bool = False,
) -> tuple[list[int], list[int]] | None:
    """Encode one rollout candidate; uses raw_gen when truncated inside <think> to avoid hallucinating </think>."""
    finish = str(rollout.get("finish") or "")
    think = str(rollout.get("think") or "")
    answer = str(rollout.get("answer") or "")
    tcs = rollout.get("tool_calls") or []
    if finish == "length" and not answer.strip() and not tcs and think.strip():
        side: dict[str, Any] = {"raw_gen": think}
    else:
        side = {"think": think, "answer": answer}
        if tcs:
            side["tool_calls"] = tcs
    return TD.encode_pair_side(
        tok, prompt_turns, side, effort=effort, tools=tools, max_len=max_len, mask_empty_think=mask_empty_think
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", help="Base Qwen4-35B-A3B HF weights directory")
    ap.add_argument("rollouts", help="Scored group rollouts JSONL from rollout_rl.py")
    ap.add_argument("--algo", choices=("gspo", "oapl"), required=True)
    ap.add_argument("--resume", required=True, help="Stage 1 LoRA adapter directory (also exact pi_old reference)")
    ap.add_argument("--out", required=True, help="Output directory for RL adapter & log.jsonl")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--accum-groups", type=int, default=8, help="Prompt groups per optimizer step")
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--head-chunk", type=int, default=512)
    # GSPO knobs
    ap.add_argument("--eps-low", type=float, default=3e-4, help="GSPO lower sequence clip (Zheng et al. 2025)")
    ap.add_argument("--eps-high", type=float, default=4e-4, help="GSPO upper sequence clip (Zheng et al. 2025)")
    ap.add_argument("--kl-beta", type=float, default=0.01, help="GSPO Schulman k3 KL anchor coefficient")
    ap.add_argument("--adv-std-floor", type=float, default=0.10, help="GSPO std floor for advantage normalization")
    # OAPL knobs
    ap.add_argument("--beta1", type=float, default=1.0, help="OAPL V* logsumexp temperature")
    ap.add_argument("--beta2", type=float, default=1e-3, help="OAPL KL regression coefficient")
    ap.add_argument("--oapl-length-norm", action="store_true", help="Use avg_logp instead of sum_logp in OAPL")
    # Shared knobs
    ap.add_argument("--entropy-coef", type=float, default=0.001, help="Matched token entropy bonus for both algos")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--log-every", type=int, default=2)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--eval-vals", default="", help="Comma-separated val JSONLs to evaluate after training")
    ap.add_argument("--old-logp-cache", default="", help="Optional JSON cache path to share exact BF16 old_logp across A/B runs")
    ap.add_argument("--parity-tol", type=float, default=1e-4, help="Max allowed |train - eval| avg_logp diff at step 0")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--experts", choices=("bf16", "int8"), default="bf16")
    ap.add_argument("--ngram", choices=("cuda", "cpu", "file"), default="file")
    ap.add_argument("--mem-cap", type=float, default=0.85)
    ap.add_argument("--seed", type=int, default=0)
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

    from refinedml.train.router_lora import (
        build_target_regex,
        infer_peft_targets_from_adapter,
        load_router_lora,
        save_router_lora,
    )

    with open(os.path.join(a.resume, "adapter_config.json"), encoding="utf-8") as cfg_fh:
        acfg = json.loads(cfg_fh.read())
    rank = int(acfg["r"])
    alpha = int(acfg["lora_alpha"])
    rslora = bool(acfg.get("use_rslora", False))
    targets = infer_peft_targets_from_adapter(a.resume)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(a.weights, "tokenizer-compat"))
    if a.tito_probe:
        from refinedml.eval.tito_probe import probe_chat_template

        tito_rep = probe_chat_template(tok)
        print(
            f"[rl:{a.algo}] tito_probe: ok={tito_rep.ok} effort_think={tito_rep.effort_opens_think} "
            f"tool_think={tito_rep.tool_chain_keeps_think} preserve_think={tito_rep.preserve_thinking_keeps_think}",
            flush=True,
        )
        if not tito_rep.ok:
            sys.exit("tito_probe failed: " + "; ".join(tito_rep.issues))

    with open(a.rollouts, encoding="utf-8") as rfh:
        raw_groups = [json.loads(ln) for ln in rfh if ln.strip()]

    groups: list[dict[str, Any]] = []
    dropped_rollouts = 0
    for g in raw_groups:
        items = []
        for r in g.get("rollouts") or []:
            if str(r.get("finish") or "").startswith("error:"):
                dropped_rollouts += 1
                continue
            enc = encode_rollout_candidate(
                tok,
                g["prompt_turns"],
                r,
                effort=str(g.get("effort", "high")),
                tools=g.get("tools", False),
                max_len=a.max_len,
            )
            if enc is None:
                dropped_rollouts += 1
                continue
            ids, labels = enc
            n_learn = sum(1 for x in labels[1:] if x != -100)
            if n_learn == 0:
                dropped_rollouts += 1
                continue
            items.append({"ids": ids, "labels": labels, "reward": float(r["reward"]), "n_learn": n_learn})
        if len(items) < 2:
            continue
        rewards = [x["reward"] for x in items]
        if a.algo == "gspo":
            advs = compute_gspo_advantages(rewards, std_floor=a.adv_std_floor)
            v_star = sum(rewards) / float(len(rewards))
        else:
            v_star, advs = compute_oapl_vstar_and_advantages(rewards, beta1=a.beta1)
        for x, adv in zip(items, advs, strict=True):
            x["adv"] = adv
        groups.append(
            {
                "id": g["id"],
                "slice": g.get("slice", "unk"),
                "v_star": v_star,
                "has_contrast": (max(rewards) - min(rewards)) > 1e-6,
                "items": items,
            }
        )

    n_items = sum(len(g["items"]) for g in groups)
    n_contrast = sum(1 for g in groups if g["has_contrast"])
    steps_per_ep = max(1, math.ceil(len(groups) / a.accum_groups))
    total_steps = max(1, round(steps_per_ep * a.epochs))
    print(
        f"[rl:{a.algo}] Loaded {len(groups)} groups ({n_items} rollouts, {n_contrast} with contrast, "
        f"{dropped_rollouts} dropped) | {total_steps} steps ({a.epochs} ep x {a.accum_groups} groups/step) | "
        f"lr={a.lr} ent={a.entropy_coef} targets={targets}",
        flush=True,
    )
    if not groups:
        sys.exit("No valid RL rollout groups.")
    if a.dry_run:
        lens = [len(x["ids"]) for g in groups for x in g["items"]]
        print(
            f"[rl:{a.algo}] DRY RUN OK: seq_len med={sorted(lens)[len(lens) // 2]} max={max(lens)} "
            f"contrast={n_contrast}/{len(groups)}",
            flush=True,
        )
        return

    torch.cuda.set_per_process_memory_fraction(a.mem_cap, torch.cuda.current_device())
    model = TL.load_int8(a.weights, a.device, a.experts, a.ngram)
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
    print(f"[rl:{a.algo}] Loaded {copied}/{len(named)} Stage-1 adapter tensors from {a.resume} (router={rtr_meta or 'none'})", flush=True)
    model.print_trainable_parameters()

    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m

    from refinedml.train.adamw_bf16 import AdamWBF16, clip_and_step
    from refinedml.train.triton_kernels import enable_blackwell_fusions, warmup_fla_causal_conv1d

    q4m.Qwen4MoeTextExperts.live_rows = None
    if a.triton_grouped_mm is not None:
        q4m.Qwen4MoeTextExperts.use_triton_grouped_mm = bool(a.triton_grouped_mm)
    if a.blackwell_fuse and str(a.device).startswith("cuda"):
        fused_counts = enable_blackwell_fusions(inner, enabled=True, use_fla_conv1d=a.fla_conv1d)
        print(f"[rl:{a.algo}] blackwell_fuse: {fused_counts}", flush=True)
        if fused_counts["fla_causal_conv1d"]:
            warmup_fla_causal_conv1d(a.device, next(inner.parameters()).dtype)

    rtr_set = {id(p) for p in router_params}
    if a.lora_dtype == "bf16":
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad and id(p) not in rtr_set and p.dtype != torch.bfloat16:
                    p.data = p.data.to(torch.bfloat16)

    # Step 1: Precompute (or load verified cached) exact BF16 old_logp & baseline entropy under --resume once
    t_ref = time.time()
    resume_fp = _adapter_fingerprint(a.resume)
    cache_entries: dict[str, dict[str, Any]] = {}
    cache_loaded = False
    if a.old_logp_cache and os.path.isfile(a.old_logp_cache):
        with open(a.old_logp_cache, encoding="utf-8") as cfh:
            cdata = json.loads(cfh.read())
        if cdata.get("resume_fp") == resume_fp and isinstance(cdata.get("items"), dict):
            cache_entries = cdata["items"]
            cache_loaded = True

    model.eval()
    init_ents: list[float] = []
    cache_hits = 0
    with torch.no_grad():
        done_cnt = 0
        for g in groups:
            for item_idx, item in enumerate(g["items"]):
                ckey = _item_cache_key(g["id"], item_idx, item["ids"], item["labels"])
                cached = cache_entries.get(ckey) if cache_loaded else None
                if cached is not None:
                    item["old_sum_lp"] = float(cached["old_sum_lp"])
                    item["old_avg_lp"] = float(cached["old_avg_lp"])
                    item["old_ent"] = float(cached["old_ent"])
                    item["n_tok"] = int(cached["n_tok"])
                    cache_hits += 1
                else:
                    s_lp, a_lp, m_ent, n_tok = sequence_logp_and_entropy(
                        inner, item["ids"], item["labels"], device=a.device, head_chunk=a.head_chunk
                    )
                    item["old_sum_lp"] = float(s_lp.item())
                    item["old_avg_lp"] = float(a_lp.item())
                    item["old_ent"] = float(m_ent.item())
                    item["n_tok"] = n_tok
                    cache_entries[ckey] = {
                        "old_sum_lp": item["old_sum_lp"],
                        "old_avg_lp": item["old_avg_lp"],
                        "old_ent": item["old_ent"],
                        "n_tok": item["n_tok"],
                    }
                init_ents.append(item["old_ent"])
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == n_items:
                    print(
                        f"[rl:{a.algo}] Precomputed BF16 old_logp: {done_cnt}/{n_items} "
                        f"(hits={cache_hits}, {time.time() - t_ref:.1f}s, mean_init_ent={sum(init_ents)/len(init_ents):.3f})",
                        flush=True,
                    )
    if a.old_logp_cache and cache_hits < n_items:
        cache_dir = os.path.dirname(os.path.abspath(a.old_logp_cache))
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        tmp_cache = a.old_logp_cache + ".tmp"
        with open(tmp_cache, "w", encoding="utf-8") as cfh:
            json.dump({"resume_fp": resume_fp, "n_items": len(cache_entries), "items": cache_entries}, cfh)
        os.replace(tmp_cache, a.old_logp_cache)
        print(f"[rl:{a.algo}] Saved BF16 old_logp cache ({len(cache_entries)} items) -> {a.old_logp_cache}", flush=True)

    # Step 1b: Fail-fast step-0 train-vs-eval logp parity check (guards GSPO tight eps_low/eps_high against forward drift)
    probe_item = groups[0]["items"][0]
    model.train(True)
    with torch.enable_grad():
        p_sum, p_avg, _, _ = sequence_logp_and_entropy(
            inner, probe_item["ids"], probe_item["labels"], device=a.device, head_chunk=a.head_chunk
        )
        avg_diff = abs(float(p_avg.detach().item()) - probe_item["old_avg_lp"])
        sum_diff = abs(float(p_sum.detach().item()) - probe_item["old_sum_lp"])
        del p_sum, p_avg
    print(f"[rl:{a.algo}] step0_logp_parity: |train - old| avg={avg_diff:.6f} sum={sum_diff:.6f}", flush=True)
    if a.parity_tol > 0.0 and avg_diff > a.parity_tol:
        sys.exit(
            f"[rl:{a.algo}] FATAL step0_logp_parity mismatch: |train - old| avg={avg_diff:.6f} > tol={a.parity_tol}"
        )
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Optimizer & cosine LR schedule
    base_named = [(n, p) for n, p in model.named_parameters() if p.requires_grad and id(p) not in rtr_set]
    base_params = [p for _, p in base_named]
    params = base_params + list(router_params)
    param_groups = [{"params": base_params, "param_names": [n for n, _ in base_named], "lr": a.lr}]
    if router_params:
        param_groups.append(
            {"params": list(router_params), "param_names": [f"router_lora.{i}" for i in range(len(router_params))], "lr": a.lr * 0.25}
        )
    has_bf16 = any(p.dtype == torch.bfloat16 for p in params)
    if a.optimizer == "adamw_bf16" or (a.optimizer == "auto" and has_bf16):
        opt = AdamWBF16(param_groups, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
        print(f"[rl:{a.algo}] optimizer: {opt.describe()}", flush=True)
    else:
        opt = torch.optim.AdamW(
            [{"params": g["params"], "lr": g["lr"]} for g in param_groups], a.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True
        )
    warm = max(1, total_steps // 10)

    def lr_factor(step_idx: int) -> float:
        if step_idx < warm:
            return (step_idx + 1) / warm
        t = (step_idx - warm) / max(1, total_steps - warm)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "log.jsonl")

    step = 0
    t0 = time.time()
    step_t0 = time.time()
    acc = {"loss": 0.0, "kl": 0.0, "ent": 0.0, "ratio": 0.0, "clipped": 0.0, "delta": 0.0, "n": 0, "tok": 0}
    done = False
    while not done:
        order = list(range(len(groups)))
        random.shuffle(order)
        for b in range(0, len(order), a.accum_groups):
            batch_g = [groups[i] for i in order[b : b + a.accum_groups]]
            model.train(True)
            total_batch_items = sum(len(g["items"]) for g in batch_g)
            valid_items = 0
            for g in batch_g:
                g_scale = 1.0 / float(max(1, len(batch_g) * len(g["items"])))
                for item in g["items"]:
                    grad_snap = [None if prm.grad is None else prm.grad.detach().clone() for prm in params]
                    try:
                        s_lp, a_lp, m_ent, _ = sequence_logp_and_entropy(
                            inner, item["ids"], item["labels"], device=a.device, head_chunk=a.head_chunk
                        )
                        old_s = s_lp.new_tensor(item["old_sum_lp"])
                        old_a = a_lp.new_tensor(item["old_avg_lp"])
                        if a.algo == "gspo":
                            loss, m = gspo_item_loss(
                                a_lp,
                                old_a,
                                item["adv"],
                                m_ent,
                                eps_low=a.eps_low,
                                eps_high=a.eps_high,
                                kl_beta=a.kl_beta,
                                entropy_coef=a.entropy_coef,
                            )
                        else:
                            loss, m = oapl_item_loss(
                                s_lp,
                                old_s,
                                a_lp,
                                old_a,
                                item["adv"],
                                m_ent,
                                beta2=a.beta2,
                                entropy_coef=a.entropy_coef,
                                length_norm=a.oapl_length_norm,
                            )
                        (loss * g_scale).backward()
                        acc["loss"] += m["loss"]
                        acc["kl"] += m["kl"]
                        acc["ent"] += m["ent"]
                        acc["ratio"] += m["ratio"]
                        acc["clipped"] += m["clipped"]
                        acc["delta"] += m["delta_abs"]
                        acc["n"] += 1
                        acc["tok"] += len(item["ids"])
                        valid_items += 1
                    except torch.cuda.OutOfMemoryError:
                        print(f"[rl:{a.algo}] OOM on group {g['id']}, rolling back item grad", flush=True)
                        for prm, g_old in zip(params, grad_snap, strict=True):
                            prm.grad = g_old
                        gc.collect()
                        torch.cuda.empty_cache()
                    finally:
                        del grad_snap
            if valid_items > 0:
                if valid_items < total_batch_items:
                    rescale = float(total_batch_items) / float(valid_items)
                    for prm in params:
                        if prm.grad is not None:
                            prm.grad.mul_(rescale)
                grad_norm = float(clip_and_step(opt, params, a.grad_clip))
                sched.step()
            else:
                grad_norm = 0.0
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == 1 or step == total_steps:
                n = max(1, acc["n"])
                dt = max(1e-3, time.time() - step_t0)
                rec = {
                    "algo": a.algo,
                    "step": step,
                    "of": total_steps,
                    "loss": round(acc["loss"] / n, 5),
                    "kl": round(acc["kl"] / n, 5),
                    "ent": round(acc["ent"] / n, 4),
                    "ratio": round(acc["ratio"] / n, 5),
                    "clip_frac": round(acc["clipped"] / n, 4),
                    "delta_abs": round(acc["delta"] / n, 5),
                    "gnorm": round(grad_norm, 3),
                    "lr": sched.get_last_lr()[0],
                    "tok_s": round(acc["tok"] / dt, 1),
                    "min": round((time.time() - t0) / 60.0, 2),
                    "peak_gib": round(torch.cuda.max_memory_allocated(a.device) / 2**30, 1),
                }
                print(json.dumps(rec), flush=True)
                with open(log_path, "a", encoding="utf-8") as lfh:
                    lfh.write(json.dumps(rec) + "\n")
                acc = {"loss": 0.0, "kl": 0.0, "ent": 0.0, "ratio": 0.0, "clipped": 0.0, "delta": 0.0, "n": 0, "tok": 0}
                step_t0 = time.time()
            if step % a.save_every == 0 or step == total_steps:
                save_dir = os.path.join(a.out, "final" if step == total_steps else f"step-{step}")
                model.save_pretrained(save_dir)
                save_router_lora(inner, save_dir)
            if step >= total_steps:
                done = True
                break

    # Optional BF16 validation directly against val-r5-* splits (including stock ref_kl!)
    if a.eval_vals.strip():
        model.eval()
        for vp in [p.strip() for p in a.eval_vals.split(",") if p.strip()]:
            if os.path.isfile(vp):
                print(f"[rl:{a.algo}] === BF16 val: {os.path.basename(vp)} ===", flush=True)
                eval_ns = argparse.Namespace(
                    eval_only=True,
                    resume=a.resume,
                    device=a.device,
                    max_len=a.max_len,
                    head_chunk=a.head_chunk,
                    val=vp,
                )
                TL.evaluate(eval_ns, tok, model, path=vp)


if __name__ == "__main__":
    main()
