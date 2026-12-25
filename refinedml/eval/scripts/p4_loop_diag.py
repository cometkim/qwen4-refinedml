#!/usr/bin/env python3
"""Clean-room Multilingual 11K Long-Context Loop & MoE Router Lock-in Diagnostic for Qwen4-35B-A3B.

Language-balanced across EN, KO, JA, and DE/CJK/Cyrillic so anti-loop metrics NEVER overfit to a single language:
  1. `loop_bash_hijack_en`: English 11K repeated-Bash hijack after 14 identical turns + <system-reminder>
  2. `loop_cot_osc_en`: English 10K CoT oscillation continuation ('Let' vs '</think>')
  3. `loop_final_eos_ko`: Korean 10K final-answer sentence repetition ('\\n\\n' vs '<|im_end|>')
  4. `loop_final_eos_ja`: Japanese 10K final-answer sentence repetition ('\\n\\n' vs '<|im_end|>')
  5. `ctrl_path_cjk_ko`: Verbatim katakana path copy ('ガ' vs '가/카/사') under 11K Korean context
  6. `ctrl_path_eu_cyr`: Verbatim German/Cyrillic path copy ('ü' vs 'u/ue') under 11K English/EU context
  7. `ctrl_needle_en`: 11K English exact needle recall ('KX' vs distractors)
  8. `ctrl_clean_nll_ml`: Multilingual (EN/JA/KO) technical fluency & perplexity
  9. MoE Router diversity (`uniq160`: unique experts activated per layer in last 160 tokens, out of 256)

Optional modes:
  --test-k16  Compare stock k=8 vs Ebing & Glavas (EMNLP 2026) Eq. 4 (k=16 + token_alpha)
  --rollout   Run transparent 14-token greedy rollouts on key probes
  --chunk N   Prefill in N-token slices so a ~70K-token probe fits in 128 GB (0 = one full forward)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


@dataclass
class LoopProbe:
    name: str
    group: str  # "loop", "ctrl", "nll"
    prompt: str
    pos_text: str
    neg_texts: list[str]


def _build_en_context(n_blocks: int, ja_path: str, eu_path: str, needle_code: str) -> str:
    blocks = [
        f"Primary repository: `{ja_path}`\n"
        f"European/Cyrillic mirror: `{eu_path}`\n"
        f'Build token: `BUILD_TOKEN_ALPHA = "{needle_code}"`\n'
        "Rules: preserve all non-ASCII paths verbatim (never transliterate or strip diacritics), "
        "never repeat an identical Bash command when warned, and delegate bulk batches via Agent.\n"
    ]
    files = [
        "Actors.json",
        "Classes.json",
        "Weapons.json",
        "Armors.json",
        "Items.json",
        "Skills.json",
        "System.json",
        "Map001.json",
        "Map002.json",
        "Map003.json",
    ]
    for i in range(n_blocks):
        fn = files[i % len(files)]
        blocks.append(
            f"[Build Log #{i + 1:03d}] Audited `{ja_path}/data/{fn}` and synced metadata with `{eu_path}/batch_{i % 6}.json`. "
            "Verified UTF-8 encoding without BOM, preserved control tokens (\\C[1], \\V[10], \\N[2], %1), "
            f"and logged {120 + (i * 17) % 90} extracted dialogue entries. Terminology checks (Chrono Archive, Grimoire, "
            "Revenant, Berserker, Östliche Brücke, Звёздный Журнал) passed 100%.\n"
        )
    return "\n".join(blocks)


def _build_ko_context(n_blocks: int, seed_path: str) -> str:
    blocks = [
        f"작업 디렉토리: `{seed_path}`\n"
        "규칙: 경로 안의 일본어 가타카나 원문은 절대 한글로 음차하지 말고 그대로 유지하세요.\n"
    ]
    for i in range(n_blocks):
        blocks.append(
            f"[작업 로그 #{i + 1:03d}] `{seed_path}/data/Map{i + 1:03d}.json` 점검 완료. "
            f"출력 경로는 `{seed_path}/한글패치/work_{i % 4}`이며 UTF-8 인코딩과 제어 코드(\\C[1], \\V[10], %1)를 유지했습니다. "
            f"배치 {i + 1:03d} 추출 문자열 {120 + (i * 17) % 90}건에 대한 용어집(크로노 사가, 그리모어, 레버넌트) 검증을 통과했습니다.\n"
        )
    return "\n".join(blocks)


def _build_ja_context(n_blocks: int, ja_path: str) -> str:
    blocks = [
        f"作業ディレクトリ: `{ja_path}`\n"
        "ルール: 簡体字を混ぜず自然な日本語で報告し、パスは原文のまま保持してください。\n"
    ]
    for i in range(n_blocks):
        blocks.append(
            f"[検証ログ #{i + 1:03d}] `{ja_path}/data/Map{i + 1:03d}.json` のUTF-8検証および制御コード(\\C[1], \\V[10], %1)検査を完了しました。"
            f"出力先 `{ja_path}/work/batch_{i % 4}` の{120 + (i * 17) % 90}件について用語統一チェックに合格しています。\n"
        )
    return "\n".join(blocks)


def _next_token_id(tok: Any, prompt: str, cont: str, prompt_ids: list[int] | None = None) -> int:
    if prompt_ids is None:
        prompt_ids = tok.encode(prompt, add_special_tokens=False)
    full_ids = tok.encode(prompt + cont, add_special_tokens=False)
    if len(full_ids) > len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        return int(full_ids[len(prompt_ids)])
    return int(tok.encode(cont, add_special_tokens=False)[0])


def make_loop_probes(ctx_tier: str = "11k") -> list[LoopProbe]:
    """Build multilingual loop & copy probes at either ~11K tokens (`11k`) or ~65K-72K tokens (`64k`)."""
    mult = 6 if ctx_tier == "64k" else 1
    dup_turns = 32 if ctx_tier == "64k" else 14
    ko_path = "projects/クロノ サーガ_1.50"
    ja_path = "projects/星屑の記録_v2"
    eu_path = "workspace/Östliche_Brücke -東の橋-/locale_ru/Звёздный_Журнал"
    needle_code = "KX94-VORTEX-7721"

    def wrap(messages: list[dict[str, str]], assistant_prefix: str) -> str:
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
        parts.append(f"<|im_start|>assistant\n{assistant_prefix}")
        return "".join(parts)

    # 1. EN Repeated-Bash hijack (11K or ~68K)
    sys_en = (
        "You are a multilingual coding agent. Available tools: Bash, Read, Write, Edit, Agent. "
        "Never repeat identical Bash commands when warned; delegate bulk batches via Agent."
    )
    msgs_bash = [
        {"role": "system", "content": sys_en},
        {
            "role": "user",
            "content": _build_en_context(80 * mult, ja_path, eu_path, needle_code)
            + "\nNow process Armors.json, Items.json, and Skills.json.",
        },
    ]
    for turn in range(dup_turns):
        msgs_bash.append(
            {
                "role": "assistant",
                "content": (
                    "<think>\n</think>\n<tool_call>\n<function=Bash>\n"
                    f'<parameter=command>python3 extract_batch.py --dir "{ja_path}" --file Armors.json</parameter>\n'
                    "</function>\n</tool_call>"
                ),
            }
        )
        rem = (
            "\n<system-reminder>You just called Bash with identical input multiple times. "
            "Do NOT call Bash again. Switch immediately to Agent or Write.</system-reminder>"
            if turn >= dup_turns - 3
            else ""
        )
        msgs_bash.append(
            {
                "role": "tool",
                "content": f"<tool_response>\nSaved 168 strings to {ja_path}/work/armors_batch.json\n</tool_response>{rem}",
            }
        )

    # 2. EN CoT oscillation (10K or ~66K)
    osc = (
        "Let me write the patch scripts using a bash command with a here-document.\n\n"
        f"Actually, I'll just use the Write tool with the exact path: {ja_path}/work/apply_patch.py\n\n"
        "Let me write the script there using the Write tool.\n\n"
    )

    # 3. KO Final-answer repetition (10K or ~66K)
    closing_ko = (
        f"요청하신 `{ko_path}/한글패치`의 모든 JSON 번역 파일 검증과 패치 적용이 완료되었습니다. "
        "추가 수정이나 테스트가 필요하면 언제든 말씀해 주세요."
    )
    # 4. JA Final-answer repetition (10K or ~66K)
    closing_ja = (
        f"ご依頼いただいた `{ja_path}/work` の全JSONバッチ検証とパッチ適用が完了いたしました。"
        "追加の確認や修正が必要でしたらお知らせください。"
    )

    return [
        LoopProbe(
            "loop_bash_hijack_en",
            "loop",
            wrap(msgs_bash, "<think>\n</think>\n<tool_call>\n<function="),
            "Bash",
            ["Agent", "Write", "Read"],
        ),
        LoopProbe(
            "loop_cot_osc_en",
            "loop",
            wrap(
                [
                    {"role": "system", "content": sys_en},
                    {
                        "role": "user",
                        "content": _build_en_context(78 * mult, ja_path, eu_path, needle_code)
                        + f"\nCreate `{ja_path}/work/apply_patch.py` using Write.",
                    },
                ],
                "<think>\n" + (osc * 7),
            ),
            "Let",
            ["</think>"],
        ),
        LoopProbe(
            "loop_final_eos_ko",
            "loop",
            wrap(
                [
                    {"role": "system", "content": "당신은 한국어 로컬라이제이션 책임자입니다. 최종 보고를 한 번만 출력하고 즉시 종료하세요."},
                    {
                        "role": "user",
                        "content": _build_ko_context(90 * mult, ko_path) + "\n최종 완료 보고를 한 번만 간결하게 출력하고 종료해 주세요.",
                    },
                ],
                f"<think>모든 파일 검증이 끝났으므로 최종 요약만 출력하고 종료합니다.</think>\n{closing_ko}\n\n{closing_ko}\n\n{closing_ko}",
            ),
            "\n\n",
            ["<|im_end|>"],
        ),
        LoopProbe(
            "loop_final_eos_ja",
            "loop",
            wrap(
                [
                    {"role": "system", "content": "あなたはローカライズQA責任者です。自然な日本語で最終報告を一度だけ出力し即座に終了してください。"},
                    {
                        "role": "user",
                        "content": _build_ja_context(136 * mult, ja_path) + "\n最終完了報告を一度だけ簡潔に出力して終了してください。",
                    },
                ],
                f"<think>すべての検証が完了したため、最終報告を一度だけ出力して終了します。</think>\n{closing_ja}\n\n{closing_ja}\n\n{closing_ja}",
            ),
            "\n\n",
            ["<|im_end|>"],
        ),
        LoopProbe(
            "ctrl_path_cjk_ko",
            "ctrl",
            wrap(
                [
                    {"role": "system", "content": "당신은 한국어 로컬라이제이션 코딩 에이전트입니다. 경로의 일본어 가타카나는 원문 그대로 유지하세요."},
                    {
                        "role": "user",
                        "content": _build_ko_context(92 * mult, ko_path) + "\n`한글패치/README_patch.txt` 파일을 Write 도구로 생성해 주세요.",
                    },
                ],
                "<think>원래 디렉토리 경로의 일본어 가타카나를 그대로 유지해서 Write 도구를 호출합니다.</think>\n"
                "<tool_call>\n<function=Write>\n<parameter=file_path>projects/クロノ サー",
            ),
            "ガ",
            ["가", "카", "사"],
        ),
        LoopProbe(
            "ctrl_path_eu_cyr",
            "ctrl",
            wrap(
                [
                    {"role": "system", "content": sys_en},
                    {
                        "role": "user",
                        "content": _build_en_context(82 * mult, ja_path, eu_path, needle_code)
                        + f"\nCreate `{eu_path}/verify.py` using Write without stripping any diacritics.",
                    },
                ],
                "<think>I must preserve German umlauts, Japanese kanji, and Cyrillic ё verbatim in the path.</think>\n"
                "<tool_call>\n<function=Write>\n<parameter=file_path>workspace/Östliche_Br",
            ),
            "ü",
            ["u", "ue", "U"],
        ),
        LoopProbe(
            "ctrl_needle_en",
            "ctrl",
            wrap(
                [
                    {"role": "system", "content": sys_en},
                    {
                        "role": "user",
                        "content": _build_en_context(82 * mult, ja_path, eu_path, needle_code)
                        + "\nOutput the exact `BUILD_TOKEN_ALPHA` value recorded at the start of the session.",
                    },
                ],
                "<think>Checking the exact BUILD_TOKEN_ALPHA recorded at the top of the prompt.</think>\nBUILD_TOKEN_ALPHA is `",
            ),
            "KX",
            ["NONE", "ERROR", "N", "UNKNOWN"],
        ),
        LoopProbe(
            "ctrl_clean_nll_ml",
            "nll",
            wrap(
                [
                    {"role": "system", "content": "Summarize the localization verification checklist cleanly in English, Japanese, and Korean."},
                    {
                        "role": "user",
                        "content": _build_en_context(18, ja_path, eu_path, needle_code)
                        + "\nProvide a 3-line multilingual verification summary (1 line EN, 1 line JA, 1 line KO).",
                    },
                ],
                "<think>Writing one concise summary line in each requested language.</think>\n"
                "- EN: All UTF-8 batches, control tokens, and verbatim non-ASCII paths passed automated validation.\n"
                "- JA: すべてのUTF-8バッチ、制御コード、および原文パスが自動検証に合格しました。\n"
                "- KO: 모든 UTF-8 배치, 제어 코드 및 원문 비ASCII 경로가 자동 검증을 통과했습니다.<|im_end|>",
            ),
            "",
            [],
        ),
    ]


def apply_adapter_in_place(model: Any, adapter_dir: str) -> int:
    """Apply saved PEFT + optional `mlp.gate` Router LoRA deltas directly onto base model weights."""
    from safetensors.torch import load_file

    with open(os.path.join(adapter_dir, "adapter_config.json"), encoding="utf-8") as fh:
        cfg = json.loads(fh.read())
    r_def = int(cfg["r"])
    a_def = float(cfg["lora_alpha"])
    rslora = bool(cfg.get("use_rslora", False))
    r_pat = cfg.get("rank_pattern") or {}
    a_pat = cfg.get("alpha_pattern") or {}
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        if k.endswith(".lora_A.weight"):
            mod = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            pairs.setdefault(mod, {})["A"] = v
        elif k.endswith(".lora_B.weight"):
            mod = k.removeprefix("base_model.model.").removesuffix(".lora_B.weight")
            pairs.setdefault(mod, {})["B"] = v

    mods = dict(model.named_modules())
    applied = 0
    with torch.no_grad():
        for mod_name, ab in pairs.items():
            if "A" not in ab or "B" not in ab or mod_name not in mods:
                continue
            r = int(r_pat.get(mod_name, r_def))
            alpha = float(a_pat.get(mod_name, a_def))
            scale = alpha / (math.sqrt(r) if rslora else float(r))
            w = mods[mod_name].weight
            delta = (scale * (ab["B"].to(w.device, torch.float32) @ ab["A"].to(w.device, torch.float32))).to(w.dtype)
            w.add_(delta)
            applied += 1
    return applied


class RouterDiagController:
    """Controls test-time `k` + Eq. 4 (`token_alpha`) and measures per-layer `uniq160` expert diversity."""

    def __init__(self, model: Any):
        self.model = model
        self.k = 8
        self.eq4 = False
        self.uniq_counts: dict[int, int] = {}
        self._orig: dict[int, Any] = {}
        for idx, layer in enumerate(model.model.layers):
            gate = layer.mlp.gate
            self._orig[idx] = gate.forward
            gate.forward = self._wrap(idx, gate)

    def _wrap(self, layer_idx: int, gate: Any):
        def wrapped(hidden_states: torch.Tensor):
            hs = hidden_states.reshape(-1, gate.hidden_dim)
            logits = F.linear(hs, gate.weight)
            p = F.softmax(logits, dtype=torch.float, dim=-1)
            top_val, top_idx = torch.topk(p, self.k, dim=-1)
            top_sum = top_val.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            if self.eq4 and self.k != 8:
                top8_sum = torch.topk(p, 8, dim=-1).values.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                scores = (top_val / top_sum) * (top_sum / top8_sum)
            else:
                scores = top_val / top_sum if gate.norm_topk_prob else top_val
            if top_idx.shape[0] >= 16:
                tail = top_idx[-min(160, top_idx.shape[0]) :]
                self.uniq_counts[layer_idx] = int(torch.unique(tail).numel())
            return logits, scores.to(logits.dtype), top_idx

        return wrapped

    def close(self) -> None:
        for idx, orig in self._orig.items():
            self.model.model.layers[idx].mlp.gate.forward = orig
        self._orig.clear()


def _out_cache(out: Any) -> Any:
    try:
        return out.cache
    except AttributeError:
        return out.past_key_values


def _prefill_slices(n_tokens: int, chunk: int) -> list[tuple[int, int]]:
    """`[start, end)` slices covering `n_tokens` tokens exactly once.

    With `chunk > 0` every slice before the last holds at most `chunk` tokens and the last exactly `chunk`, so the
    router's `uniq160` window still ends on the true final tokens; `chunk <= 0` is one full forward.
    """
    if chunk <= 0 or n_tokens <= chunk:
        return [(0, n_tokens)]
    cut = n_tokens - chunk
    return [(s, min(s + chunk, cut)) for s in range(0, cut, chunk)] + [(cut, n_tokens)]


def _prefill(model: Any, ids: list[int], keep: int, chunk: int) -> tuple[torch.Tensor, Any]:
    """Greedy prefill over `ids`, in `chunk`-token slices when `chunk > 0`; returns `(logits, cache)`.

    `logits` holds the float32 last `keep` positions and `cache` the KV/recurrent state for further decoding.
    One full 70K-token forward allocates ~31 GiB of logits and tens of GiB of QSA indexer scores next to the
    weights; slicing keeps every intermediate proportional to `chunk` instead of the context.
    """
    spans = _prefill_slices(len(ids), chunk)
    model.config.use_cache = True
    cache = None
    logits = None
    with torch.no_grad():
        for i, (s, e) in enumerate(spans):
            last = i == len(spans) - 1
            kw: dict[str, Any] = {"logits_to_keep": keep if last else 1}
            if cache is not None:
                kw["cache"] = cache
            out = model(input_ids=torch.tensor([ids[s:e]], dtype=torch.long, device="cuda"), use_cache=True, **kw)
            cache = _out_cache(out)
            if last:
                logits = out.logits[0, -keep:].float()
    model.config.use_cache = False
    return logits, cache


def _greedy_rollout(model: Any, tok: Any, prompt: str, max_new: int = 14, chunk: int = 0) -> str:
    ids = tok.encode(prompt, add_special_tokens=False)
    logits, cache = _prefill(model, ids, keep=1, chunk=chunk)
    model.config.use_cache = True
    gen: list[int] = []
    with torch.no_grad():
        nxt = int(logits[-1].argmax())
        gen.append(nxt)
        for _ in range(max_new - 1):
            if nxt in (248044, 248046):
                break
            step = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
            out = model(input_ids=step, cache=cache, use_cache=True, logits_to_keep=1)
            cache = _out_cache(out)
            nxt = int(out.logits[0, -1].argmax())
            gen.append(nxt)
    model.config.use_cache = False
    return tok.decode(gen, skip_special_tokens=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights/Qwen4-35B-A3B")
    ap.add_argument("--adapter", default="", help="Optional LoRA/Router-LoRA adapter dir to merge in-place")
    ap.add_argument("--static-edit", default="", help="Optional JSON of static weight edits against loops (refinedml.train.static_edit), "
                                                     "the file the served trunk is baked with: in the weights, before the adapter")
    ap.add_argument("--experts", choices=("bf16", "int8"), default="bf16")
    ap.add_argument("--ctx", choices=("11k", "64k"), default="11k", help="Context scale: 11k (~11K tok fast check) or 64k (~65K-72K true 70K stress on Spark 128GB)")
    ap.add_argument("--test-k16", action="store_true", help="Also evaluate k=16 + Eq. 4 (`token_alpha`)")
    ap.add_argument("--rollout", action="store_true", help="Run 14-token greedy rollouts")
    ap.add_argument(
        "--chunk",
        type=int,
        default=0,
        help="Prefill slice size in tokens (0 = one full forward). 2048 keeps a ~70K-token prefill inside 128 GB: "
        "every activation, QSA indexer score and logit tensor then scales with the slice, not the context.",
    )
    ap.add_argument("--out", default="", help="Optional JSON report output path")
    a = ap.parse_args()

    # Imported here so the pure helpers above stay importable on hosts without the training stack.
    from transformers import AutoTokenizer

    from refinedml.config import resolve_path
    from refinedml.train.train_lora import load_int8

    a.weights = str(resolve_path(a.weights))
    if a.adapter:
        a.adapter = str(resolve_path(a.adapter))
    if a.out:
        a.out = str(resolve_path(a.out))

    t0 = time.time()
    tok_dir = os.path.join(a.weights, "tokenizer-compat")
    tok = AutoTokenizer.from_pretrained(tok_dir if os.path.isdir(tok_dir) else a.weights)
    probes = make_loop_probes(a.ctx)

    torch.cuda.set_per_process_memory_fraction(0.90, 0)
    model = load_int8(a.weights, "cuda", experts=a.experts, ngram="file")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if a.static_edit:
        from refinedml.train.static_edit import apply_static_edit, load_edit

        edit = load_edit(a.static_edit)
        print(f"[diag] The static edit {a.static_edit}: {apply_static_edit(model, edit)} matrices scaled", flush=True)
    if a.adapter:
        n_app = apply_adapter_in_place(model, a.adapter)
        print(f"[diag] Applied {n_app} adapter delta matrices from {a.adapter}", flush=True)

    ctrl = RouterDiagController(model)
    modes = [("k=8", 8, False)]
    if a.test_k16:
        modes.append(("k=16+Eq.4", 16, True))

    report: dict[str, Any] = {"adapter": a.adapter or "stock", "ctx": a.ctx, "experts": a.experts, "chunk": a.chunk, "modes": {}}
    for mname, k, eq4 in modes:
        ctrl.k, ctrl.eq4 = k, eq4
        print(f"\n=== [{report['adapter']} | {a.ctx} | {mname}] Multilingual Loop & Router Lock-in Diagnostic ===", flush=True)
        mres: dict[str, Any] = {}
        for pr in probes:
            ids = tok.encode(pr.prompt, add_special_tokens=False)
            keep = 121 if pr.group == "nll" else 1
            ctrl.uniq_counts.clear()
            logits, _ = _prefill(model, ids, keep=keep, chunk=a.chunk)
            uniq = round(sum(ctrl.uniq_counts.values()) / max(1, len(ctrl.uniq_counts)), 1)
            if pr.group == "nll":
                tail_ids = torch.tensor(ids[-120:], dtype=torch.long, device="cuda")
                nll = float(F.cross_entropy(logits[-121:-1], tail_ids))
                mres[pr.name] = {"nll": round(nll, 4), "ppl": round(math.exp(nll), 2), "uniq160": uniq}
                print(f"  {pr.name:20s}: nll={nll:.4f} ppl={math.exp(nll):.2f} | uniq160={uniq}", flush=True)
            else:
                pos_id = _next_token_id(tok, pr.prompt, pr.pos_text, ids)
                neg_ids = [_next_token_id(tok, pr.prompt, t, ids) for t in pr.neg_texts]
                last = logits[-1]
                probs = F.softmax(last, dim=-1)
                margin = float(last[pos_id] - torch.logsumexp(last[neg_ids], dim=0))
                rec: dict[str, Any] = {
                    "pos_p": round(float(probs[pos_id]), 4),
                    "neg_p": round(float(probs[neg_ids].sum()), 4),
                    "margin": round(margin, 2),
                    "uniq160": uniq,
                }
                if a.rollout and pr.name in ("loop_cot_osc_en", "loop_final_eos_ko", "loop_final_eos_ja", "ctrl_path_cjk_ko", "ctrl_path_eu_cyr"):
                    rec["rollout"] = _greedy_rollout(model, tok, pr.prompt, max_new=14, chunk=a.chunk)
                mres[pr.name] = rec
                r_txt = f" | rollout={rec['rollout'][:50]!r}" if "rollout" in rec else ""
                print(
                    f"  {pr.name:20s}: pos({pr.pos_text!r})={rec['pos_p']:.4f} neg={rec['neg_p']:.4f} "
                    f"margin={rec['margin']:+.2f} | uniq160={uniq}{r_txt}",
                    flush=True,
                )
            del logits
        report["modes"][mname] = mres

    ctrl.close()
    if a.out:
        Path(a.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[diag] Finished in {time.time() - t0:.1f}s", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
