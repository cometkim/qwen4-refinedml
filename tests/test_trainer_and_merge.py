# ruff: noqa: RUF001, RUF003
"""Behavioral unit tests for trainer loss/batching invariants and single-round Q8_0 GGUF merge math."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_combine_pass_losses_supports_pure_kl_only_and_mixed() -> None:
    from refinedml.train.train_lora import combine_pass_losses

    # 1. Pure kl_only pass (n_ce == 0): must NOT raise ValueError.
    klo_sum = torch.tensor(0.8, requires_grad=True)
    out_pure = combine_pass_losses(ce=None, n_ce=0.0, kl_only_sum=klo_sum, n_kl_only=4.0, kl_only_weight=0.5)
    assert float(out_pure) == pytest.approx(0.5 * (0.8 / 4.0), rel=1e-6)

    # 2. Mixed pass: unified `n_ce` denominator keeps per-token KL/CE == kl_anchor & script-ban == ban_scale/eng_scale.
    ce = torch.tensor(6.0, requires_grad=True)
    kl = torch.tensor(0.4, requires_grad=True)
    ban = torch.tensor(0.9, requires_grad=True)
    words = torch.tensor(0.6, requires_grad=True)
    out_mix = combine_pass_losses(
        ce=ce,
        n_ce=3.0,
        kl_sum=kl,
        n_kl=20.0,
        kl_anchor=0.1,
        kl_only_sum=klo_sum,
        n_kl_only=4.0,
        kl_only_weight=0.5,
        banned=ban,
        n_ban=2,
        ban_scale=0.55,
        words=words,
        n_eng=1,
        eng_scale=0.50,
    )
    expected = (6.0 / 3.0) + 0.1 * (0.4 / 3.0) + 0.55 * (0.9 / 3.0) + 0.50 * (0.6 / 3.0) + 0.5 * (0.8 / 4.0)
    assert float(out_mix) == pytest.approx(expected, rel=1e-6)

    # 2b. Multi-pass exact parity: splitting a high-think pass (n_ce=100) + off pass (n_ce=200)
    #     weighted by n_ce(g) / sum_p n_ce(p) matches single-pass full-batch loss identically.
    l_hi = combine_pass_losses(ce=torch.tensor(120.0), n_ce=100.0, kl_sum=torch.tensor(40.0), n_kl=700.0, kl_anchor=0.1)
    l_off = combine_pass_losses(ce=torch.tensor(180.0), n_ce=200.0, kl_sum=torch.tensor(20.0), n_kl=180.0, kl_anchor=0.1)
    l_both = combine_pass_losses(ce=torch.tensor(300.0), n_ce=300.0, kl_sum=torch.tensor(60.0), n_kl=880.0, kl_anchor=0.1)
    l_split = (100.0 / 300.0) * l_hi + (200.0 / 300.0) * l_off
    assert float(l_split) == pytest.approx(float(l_both), rel=1e-6)

    # 3. Empty pass with nothing active still raises.
    with pytest.raises(ValueError):
        combine_pass_losses(ce=None, n_ce=0.0, kl_only_sum=0.0, n_kl_only=0.0, kl_only_weight=0.5)


def test_plan_epoch_stratifies_kl_only_into_every_step_as_dedicated_pass() -> None:
    import random

    from refinedml.train.train_lora import plan_epoch

    random.seed(0)
    data = [([1] * 100, [1] * 50) for _ in range(16)] + [([2] * 2000, [2] * 400) for _ in range(3)]
    klo_rows = {16, 17, 18}
    steps = plan_epoch(data, accum=4, batch=4, token_cap=8192, bucket=4, kl_only_rows=klo_rows, kl_only_per_step=1)
    assert len(steps) == 4
    for st in steps:
        sup_passes = [g for g in st if not any(k in klo_rows for k in g)]
        klo_passes = [g for g in st if all(k in klo_rows for k in g)]
        mixed_passes = [g for g in st if any(k in klo_rows for k in g) and not all(k in klo_rows for k in g)]
        assert len(mixed_passes) == 0, "kl_only rows must never share a padded pass with supervised rows"
        assert len(sup_passes) >= 1
        assert len(klo_passes) == 1 and len(klo_passes[0]) == 1


def test_dataset_kl_only_flag_and_trainer_cli_arg_forwarding(tmp_path: Path) -> None:
    from refinedml.models.config import TrainHyperparams
    from refinedml.models.dataset import parse_training_row
    from refinedml.train.cli import _trainer_args

    row = parse_training_row(
        {
            "id": "klo-code-1",
            "group": "preserve-coding",
            "effort": "high",
            "kl_only": True,
            "turns": [
                {"role": "user", "content": "Write fib(n) in Python."},
                {"role": "assistant", "think": "Simple iterative loop.", "answer": "def fib(n): ..."},
            ],
        }
    )
    assert row.kl_only is True

    hp = TrainHyperparams(
        kl_anchor=0.10,
        think_ce_weight=0.0,
        think_kl_weight=0.15,
        kl_only_weight=0.75,
        kl_only_per_step=2,
        script_ban_answer=0.45,
        script_ban_english_answer=0.40,
    )
    args = _trainer_args(
        hp,
        weights=tmp_path / "weights",
        train_jsonl=tmp_path / "train.jsonl",
        val_jsonl=None,
        out_dir=tmp_path / "out",
        resume=None,
    )
    assert "--think-ce-weight" in args and args[args.index("--think-ce-weight") + 1] == "0.0"
    assert "--think-kl-weight" in args and args[args.index("--think-kl-weight") + 1] == "0.15"
    assert "--kl-only-weight" in args and args[args.index("--kl-only-weight") + 1] == "0.75"
    assert "--kl-only-per-step" in args and args[args.index("--kl-only-per-step") + 1] == "2"
    assert "--script-ban-detach" not in args


def test_single_round_q8_from_bf16_eliminates_dead_zone_attenuation() -> None:
    """Verify Q8_0(W_bf16 + delta) preserves unbiased delta expectation vs Q8_0(Q8_0(W) + delta) dead-zone."""
    rng = np.random.default_rng(42)
    w_bf16 = rng.normal(0.0, 0.02, size=(64, 2048)).astype(np.float32)
    u = rng.normal(0.0, 1.0, size=(64, 16)).astype(np.float32)
    v = rng.normal(0.0, 1.0, size=(16, 2048)).astype(np.float32)
    delta = u @ v
    delta = delta * (0.00010 / float(np.sqrt(np.mean(delta**2))))

    def q8_0(mat: np.ndarray) -> np.ndarray:
        x = mat.reshape(-1, 32)
        s = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True), 1e-30) / 127.0
        s16 = s.astype(np.float16).astype(np.float32)
        q = np.clip(np.round(x / np.maximum(s16, 1e-30)), -127, 127)
        return (q * s16).reshape(mat.shape)

    g = q8_0(w_bf16)
    x_in = rng.normal(0.0, 1.0, size=(32, 2048)).astype(np.float32)
    y_true_delta = x_in @ delta.T
    y_from_q8_delta = x_in @ (q8_0(g + delta) - g).T
    y_from_bf16_delta = x_in @ (q8_0(w_bf16 + delta) - g).T

    def proj_ratio(y_hat: np.ndarray, y_ref: np.ndarray) -> float:
        return float(np.sum(y_hat * y_ref) / (np.sum(y_ref * y_ref) + 1e-30))

    ret_q8 = proj_ratio(y_from_q8_delta, y_true_delta)
    ret_bf16 = proj_ratio(y_from_bf16_delta, y_true_delta)
    assert ret_q8 < 0.70, f"expected dead-zone attenuation from Q8_0(g+delta), got {ret_q8:.3f}"
    assert abs(ret_bf16 - 1.0) < 0.15, f"expected unbiased retention from Q8_0(W_bf16+delta), got {ret_bf16:.3f}"


def test_audit_regressions_dataset_plan_merge_and_lang_detection() -> None:
    """Regression guards for P1/P2 audit findings: masked-last history=drop, kl_only_per_step=0,
    1D tensor order_of/pair_rows, parenthetical gloss language detection, and Indonesian/Malay oracle."""
    import random

    from pydantic import ValidationError

    from engines.strata.merge_peft_gguf import order_of, pair_rows
    from refinedml.data.build_r5_corpus import check_multilingual_answer, detect_text_lang
    from refinedml.models.dataset import parse_training_row
    from refinedml.train.train_lora import plan_epoch

    # 1. P1-3: history='drop' with turns[-1].mask=True has 0 effective learned turns -> must reject at schema validation
    with pytest.raises(ValidationError):
        parse_training_row(
            {
                "id": "bad-drop-mask",
                "group": "test",
                "effort": "high",
                "history": "drop",
                "turns": [
                    {"role": "user", "content": "q1"},
                    {"role": "assistant", "think": "t1", "answer": "a1"},
                    {"role": "user", "content": "q2"},
                    {"role": "assistant", "think": "", "answer": "a2", "mask": True},
                ],
            }
        )

    # 2. P1-4: kl_only_per_step=0 disables stratification instead of silently dropping kl_only rows
    random.seed(0)
    data = [([1] * 80, [1] * 40) for _ in range(10)]
    steps = plan_epoch(data, accum=4, batch=4, token_cap=8192, bucket=4, kl_only_rows={8, 9}, kl_only_per_step=0)
    seen = {k for st in steps for g in st for k in g}
    assert seen == set(range(10))

    # 3. P2-2: 1D tensor (n_rows=1) with gap >= 0.05 must return None cleanly without IndexError
    a = np.ones((1, 64), dtype=np.float32)
    b = np.full((1, 64), 2.0, dtype=np.float32)
    assert order_of(a, b) is None
    assert pair_rows(a, b) is None

    # 4. P1-7 & P1-6: parenthetical non-Latin gloss does not hijack English; valid Indonesian passes even if lingua scores ms
    en_with_hi_gloss = "Neelam Deo (born 14 May 1962) authored a book ('ग्रामीण भारत की चुनौतियाँ') on rural policy."
    assert detect_text_lang(en_with_hi_gloss) == "en"
    id_text = "Matahari Kairo menggantung rendah dan berat, melemparkan bayang-bayang panjang keemasan di atas debu."
    assert check_multilingual_answer(id_text, "id", "Translate into Indonesian.") is None


def test_audit2_oracle_hardening_mixed_script_greek_enclitics_and_think_loops() -> None:
    """Verify Audit-2 oracle upgrades catch glued mixed-script splices, Greek ortho errors, and `<think>` loops
    without false positives on CJK/Korean/Arabic acronyms, valid Greek enclitic accents, or SQL dividers."""
    from refinedml.data.build_r5_corpus import (
        GLUED_MIXED_SCRIPT_RX,
        GREEK_BAD_ORTHO_RX,
        check_multilingual_answer,
        has_think_loop,
    )

    # 1. Glued mixed-script catches Greek/Cyrillic+Latin monsters but allows CJK/Korean/Thai/Arabic `وT2`
    assert GLUED_MIXED_SCRIPT_RX.search("τις şiddερές καταιγίδες") is not None
    assert GLUED_MIXED_SCRIPT_RX.search("memperkenalkanώντας σε μαθητές") is not None
    assert GLUED_MIXED_SCRIPT_RX.search("густих неnewtonian рідин") is not None
    assert GLUED_MIXED_SCRIPT_RX.search("TIG溶接とRPG의官方App وT2") is None

    # 2. Greek ortho catches mid-word final sigma, mid-word uppercase, non-enclitic double accent,
    #    while permitting valid enclitic double accentuation (`όραμά σου`, `πλήκτρών σας`).
    assert GREEK_BAD_ORTHO_RX.search("το φλάςιν του") is not None
    assert GREEK_BAD_ORTHO_RX.search("από το υποΔαφος") is not None
    assert GREEK_BAD_ORTHO_RX.search("εκείνο το πάζάρι, Μάρκο") is not None
    assert GREEK_BAD_ORTHO_RX.search("Πλάσε το όραμά σου και τα πλήκτρών σας") is None
    assert check_multilingual_answer("Πλάσε το όραμά σου, άναψε το πάθος σου.", "el", "Translate into Greek.") is None

    # 3. `<think>` loop detector catches `(no)` oscillations & prose repetition loops, ignores ASCII dividers
    assert has_think_loop('Use "vletovat" (no). ' * 10) == "think_no_loop"
    assert has_think_loop('Drafting: "густих, в\'язких неnewtonian fluids" -> ' * 10) == "think_ngram_loop"
    assert has_think_loop(("-- " + "=" * 40 + "\nSELECT 1;\n") * 8) is None


def test_audit3_contamination_guard_and_kl_only_purity(tmp_path: Path) -> None:
    """Verify Audit-3 fixes: ContaminationGuard ingests list[dict] prompts (sandglass) and original_text (meme),
    and kl_only purity guard rejects Basalt runtime thinking-budget cutoffs, UTF-8 corruption, and EN script leaks."""
    import json

    from refinedml.data.build_r5_corpus import ContaminationGuard, check_kl_only_rollout_purity

    sg = tmp_path / "sandglass.jsonl"
    sg.write_text(
        json.dumps(
            {
                "prompt": [
                    {"role": "system", "content": "Translate cleanly."},
                    {"role": "user", "content": "The weathered lighthouse keeper logged every storm surge along the rocky cape."},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    mm = tmp_path / "meme.jsonl"
    mm.write_text(
        json.dumps({"original_text": "When the nightly build passes on the first try without a single flaky retry."}) + "\n",
        encoding="utf-8",
    )
    g = ContaminationGuard()
    g._ingest_jsonl_fields("sg", sg, ("prompt", "source_text"))
    g._ingest_jsonl_fields("mm", mm, ("original_text",))
    assert g.is_contaminated("Translate:\n\nThe weathered lighthouse keeper logged every storm surge along the rocky cape.")
    assert g.is_contaminated("When the nightly build passes on the first try without a single flaky retry.")

    assert check_kl_only_rollout_purity("mid-word\n\nI have thought about this long enough; time to give my answer.", "ok", "Implement LRU") == "basalt_cutoff_think"
    assert check_kl_only_rollout_purity("Paul\ufffd Grendler", "Answer text.", "History question") == "utf8_replacement_think"
    assert check_kl_only_rollout_purity("Clean think.", "Later 莱比锡 vs Vienna.", "History question") == "non_latin_leak_answer"
    assert check_kl_only_rollout_purity("Test UTF-8 string '日本'.", "Handles UTF-8 '日本' properly.", "Debug UTF-8 log truncation in Go") is None


def test_script_ban_cone_convergence_n_eng_and_qat_guard() -> None:
    """Verify full-normalizer script_ban_loss converges cleanly on a positive-cone frozen lm_head (no norm collapse),
    n_eng counts strictly non-Latin (gid > 0) active tokens, and Q8_0 PTQ identity guard rejects subtle QAT shifts."""
    from engines.strata.merge_peft_gguf import MG, gap
    from refinedml.train.train_lora import script_ban_loss

    # 1. n_eng excludes Latin (gid == 0) tokens and banned tokens receive positive gradient
    group_of = torch.tensor([0, 0, 2, 2, 1, 0], dtype=torch.long)  # 0=latin, 1=han, 2=kana
    foreign = torch.zeros((9, 6), dtype=torch.bool)
    foreign[2, 4] = True  # han (tok 4) foreign to kana (gid 2)
    foreign[0, 2] = True  # kana (tok 2) foreign to latin (gid 0)
    english = torch.tensor([False, True, False, False, False, True], dtype=torch.bool)  # tok 1 & 5 are English words

    logits = torch.tensor(
        [
            [2.0, 0.5, 1.5, 0.1, 0.1, 0.1],
            [0.2, 1.8, 2.5, 1.0, 1.6, 0.2],
            [0.1, 0.1, 2.0, 1.0, 0.1, 0.1],
        ],
        requires_grad=True,
    )
    want = torch.tensor([0, 2, 3], dtype=torch.long)
    tot, n_ban, words, n_eng = script_ban_loss(logits, want, group_of, foreign, 3e-4, english, "hinge")
    assert n_ban == 3 and n_eng == 2, f"expected n_ban=3, n_eng=2 (non-Latin only), got {n_ban}, {n_eng}"
    (tot + words).backward()
    grad = logits.grad
    assert grad is not None
    assert float(grad[1, 4]) > 1e-3
    assert float(grad[1, 1]) > 1e-3

    # 2. Multi-step convergence under correlated positive-cone frozen lm_head (cos ~ +0.33, like Qwen4)
    torch.manual_seed(0)
    v_sz, d_sz = 400, 32
    cone = torch.nn.functional.normalize(torch.randn(d_sz), dim=0)
    w_head = torch.nn.functional.normalize(0.6 * cone[None, :] + 0.8 * torch.randn(v_sz, d_sz), dim=-1) * 3.0
    g_cone = torch.full((v_sz,), 2, dtype=torch.long)
    g_cone[200:] = 1
    f_cone = torch.zeros((9, v_sz), dtype=torch.bool)
    f_cone[2, 200:] = True
    h = (w_head[0] / w_head[0].norm() * 4.0).clone().detach().requires_grad_(True)
    opt = torch.optim.SGD([h], lr=0.15)
    want_cone = torch.tensor([0, 0], dtype=torch.long)
    p_f_init = float(torch.softmax(h.detach() @ w_head.T, dim=-1)[200:].sum())
    for _ in range(30):
        opt.zero_grad()
        z = (h @ w_head.T).unsqueeze(0).expand(2, -1)
        ce = torch.nn.functional.cross_entropy(z[:1], want_cone[:1])
        b_loss, _, _, _ = script_ban_loss(z, want_cone, g_cone, f_cone, 3e-4)
        (ce + 0.85 * b_loss).backward()
        opt.step()
    p_f_final = float(torch.softmax(h.detach() @ w_head.T, dim=-1)[200:].sum())
    assert p_f_final < p_f_init * 0.15 and float(h.norm()) >= 3.5

    # 3. Q8_0 PTQ identity guard rejects 0.6% QAT shift while accepting direct PTQ Q8_0
    rng = np.random.default_rng(7)
    w = rng.normal(0.0, 0.02, size=(64, 512)).astype(np.float32)
    g_ptq = MG.decode(MG.encode(w, "Q8_0"), "Q8_0", 64, 512)
    err_ptq = gap(g_ptq, w)
    pg_ptq = gap(g_ptq, g_ptq)
    assert pg_ptq < 0.002 and pg_ptq < 0.5 * err_ptq

    g_qat = MG.decode(
        MG.encode((w + rng.normal(0.0, 0.006 * np.sqrt(np.mean(w**2)), w.shape)).astype(np.float32), "Q8_0"),
        "Q8_0",
        64,
        512,
    )
    err_qat = gap(g_qat, w)
    pg_qat = gap(g_qat, g_ptq)
    assert not (pg_qat < 0.002 and pg_qat < 0.5 * err_qat)


def test_evaluate_eval_only_with_resume_runs_without_nameerror(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression guard for peer-review v2 P0: evaluate() must import disable_router_lora cleanly, tolerate blank lines,
    and print both val loss and ref_kl when eval_only=True and resume is set."""
    import contextlib
    import json
    import types

    from refinedml.train import train_lora as tl

    class _MiniTok:
        def apply_chat_template(self, msgs, **_kw):
            out = ""
            for m in msgs:
                if m["role"] == "user":
                    out += f"<|im_start|>user\n{m['content']}<|im_end|>\n"
                elif m["role"] == "assistant":
                    out += f"<|im_start|>assistant\n<think></think>\n\n{m.get('content', '')}<|im_end|>\n"
            return out

        def __call__(self, text, **_kw):
            return {
                "input_ids": [min(31, max(1, ord(c) % 31)) for c in text],
                "offset_mapping": [(i, i + 1) for i in range(len(text))],
            }

    class _MiniHead(torch.nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = scale

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return h * self.scale

    class _MiniBackbone(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor):
            emb = torch.nn.functional.one_hot(input_ids % 32, num_classes=32).float()
            return types.SimpleNamespace(last_hidden_state=emb)

    class _MiniModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.adapter_on = True
            self.model = _MiniBackbone()
            self.base_head = _MiniHead(1.0)
            self.lm_head = self._head_wrap()
            self.base_model = types.SimpleNamespace(model=self)

        def _head_wrap(self):
            parent = self

            class _W(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.base_layer = parent.base_head

                def forward(self, h: torch.Tensor) -> torch.Tensor:
                    return h * (1.5 if parent.adapter_on else 1.0)

            return _W()

        @contextlib.contextmanager
        def disable_adapter(self):
            prev = self.adapter_on
            self.adapter_on = False
            try:
                yield
            finally:
                self.adapter_on = prev

    val_p = tmp_path / "val.jsonl"
    row = {
        "id": "v1",
        "group": "coding-preserve",
        "effort": "off",
        "turns": [{"role": "user", "content": "hi"}, {"role": "assistant", "think": "", "answer": "ok"}],
    }
    val_p.write_text("\n" + json.dumps(row) + "\n\n", encoding="utf-8")
    args = types.SimpleNamespace(
        val=str(val_p), max_len=256, device="cpu", eval_only=True, resume="fake-ckpt", head_chunk=64
    )
    vals = tl.evaluate(args, _MiniTok(), _MiniModel(), str(val_p))
    out = capsys.readouterr().out
    assert len(vals) == 1 and vals[0] > 0.0
    assert "val loss " in out and "ans_loss " in out and "ref_kl " in out and "ans_ref_kl " in out and "coding" in out


def test_encode_conv_qwen4_tight_protocol_and_script_ban_short_circuit() -> None:
    """Verify blind-reviewer fixes: encode_conv() matches Qwen4 tight protocol (zero padding newlines around
    <think>/<tool_call>) and script_ban_loss short-circuits zero-weight positions identically."""
    from refinedml.train import train_lora as tl

    class _TightQwen4Tok:
        def apply_chat_template(self, msgs, *, tools=None, reasoning_effort="high", preserve_thinking=True, **_kw):
            out = f"<|im_start|>system\nReasoning effort is set to {reasoning_effort}.<|im_end|>\n"
            for m in msgs:
                r = m["role"]
                if r == "user":
                    out += f"<|im_start|>user\n{m['content']}<|im_end|>\n"
                elif r == "tool":
                    out += f"<|im_start|>tool\n{m['content']}\n<|im_end|>\n"
                elif r == "assistant":
                    th = (m.get("reasoning_content") or "").strip() if preserve_thinking and reasoning_effort != "off" else ""
                    co = (m.get("content") or "").strip()
                    tcs = tl.tool_call_text(
                        [{"name": c["function"]["name"], "arguments": c["function"]["arguments"]} for c in m.get("tool_calls") or []]
                    )
                    out += f"<|im_start|>assistant\n<think>{th}</think>{co}{tcs}<|im_end|>\n"
            return out

        def __call__(self, text, **_kw):
            ids = [ord(c) for c in text]
            return {"input_ids": ids, "offset_mapping": [(i, i + 1) for i in range(len(text))]}

        def decode(self, ids, **_kw):
            return "".join(chr(int(i)) for i in ids)

    tok = _TightQwen4Tok()
    for row in (
        {"id": "off1", "effort": "off", "turns": [{"role": "user", "content": "Hi"}, {"role": "assistant", "think": "", "answer": "Bonjour."}]},
        {"id": "hi1", "effort": "high", "turns": [{"role": "user", "content": "Hi"}, {"role": "assistant", "think": "Plan tone.", "answer": "Bonjour."}]},
        {
            "id": "tc1",
            "effort": "high",
            "tools": True,
            "kl_only": True,
            "turns": [
                {"role": "user", "content": "Edit"},
                {
                    "role": "assistant",
                    "think": "",
                    "answer": "",
                    "tool_calls": [
                        {"id": "c1", "name": "Write", "arguments": {"path": "a.py", "content": "1"}},
                        {"id": "c2", "name": "Write", "arguments": {"path": "b.py", "content": "2"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                {"role": "tool", "tool_call_id": "c2", "content": "ok"},
                {"role": "assistant", "think": "Done.", "answer": "Updated."},
            ],
        },
    ):
        ids, _ = tl.encode_conv(tok, row, 4096, mask_empty_think=True)
        msgs, _ = tl._normalize_chat_messages(row["turns"], effort=row["effort"], preserve=row["effort"] != "off")
        ref = tok.apply_chat_template(msgs, reasoning_effort=row["effort"], preserve_thinking=row["effort"] != "off")
        assert tok.decode(ids) == ref, f"Protocol mismatch on {row['id']}"
        assert "</think>\n\n" not in ref
        assert "</tool_call>\n<tool_call>" not in ref

    # Verify script_ban_loss returns exact 0.0 (and zero grad) when all pos_w == 0
    group_of = torch.tensor([0, 2, 1, 0], dtype=torch.long)
    foreign = torch.zeros((9, 4), dtype=torch.bool)
    foreign[2, 2] = True
    logits = torch.tensor([[1.0, 2.0, 3.0, 0.5], [0.5, 2.0, 3.0, 1.0]], requires_grad=True)
    want = torch.tensor([1, 1], dtype=torch.long)
    tot, n_ban, words, n_eng = tl.script_ban_loss(
        logits, want, group_of, foreign, 3e-4, pos_w=torch.zeros(2)
    )
    assert n_ban == 0 and n_eng == 0 and float(tot) == 0.0 and float(words) == 0.0


def test_script_ban_loss_blocks_cross_row_eos_bridge() -> None:
    """P1-2 guard: `<|im_end|>` must never act as neutral punctuation bridging into the next batch row."""
    from refinedml.train import train_lora as tl

    # vocab: 0=EOS (neutral -1), 1=JA (group 2), 2=Latin (group 0, foreign to group 2)
    eos_id = 0
    group_of = torch.tensor([-1, 2, 0], dtype=torch.long)
    foreign = torch.zeros((9, 3), dtype=torch.bool)
    foreign[2, 2] = True
    # Batch concatenates row0=[1, EOS] + row1=[2]: token 0 (JA) is followed by EOS then next row's Latin token 2.
    want = torch.tensor([1, eos_id, 2], dtype=torch.long)
    logits = torch.tensor([[0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float32)

    tot_bridged, _, _, _ = tl.script_ban_loss(logits, want, group_of, foreign, 3e-4, eos_id=None)
    tot_blocked, _, _, _ = tl.script_ban_loss(logits, want, group_of, foreign, 3e-4, eos_id=eos_id)
    assert float(tot_bridged) == 0.0  # old cross-row bridge falsely exempted position 0
    assert float(tot_blocked) > 0.5   # with eos_id, position 0 is NOT exempted across <|im_end|>


def test_p4_qe_mt5_regression_ties_shared_embeddings(tmp_path: Path, monkeypatch) -> None:
    """P0-1 guard: MetricX-24 MT5ForRegression must tie encoder/decoder embed_tokens to self.shared under transformers 5."""
    from transformers.models.mt5 import modeling_mt5 as m

    from refinedml.eval.scripts import p4_qe

    cfg = m.MT5Config(
        vocab_size=32,
        d_model=16,
        d_kv=8,
        d_ff=32,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=2,
        tie_word_embeddings=True,
    )
    model_dir = tmp_path / "metricx"
    model_dir.mkdir()
    cfg.save_pretrained(model_dir)

    # Build a synthetic state dict that mirrors Google MetricX-24 (shared.weight present, encoder/decoder.embed_tokens omitted)
    ref = m.MT5ForConditionalGeneration(cfg)
    sd = {
        k: v.clone()
        for k, v in ref.state_dict().items()
        if k not in ("encoder.embed_tokens.weight", "decoder.embed_tokens.weight")
    }
    sd["shared.weight"].fill_(3.25)
    torch.save(sd, model_dir / "pytorch_model.bin")

    monkeypatch.setattr(p4_qe, "MODEL", str(model_dir))
    monkeypatch.setattr(p4_qe, "TOKENIZER", str(model_dir))
    monkeypatch.setattr(
        "transformers.T5Tokenizer.from_pretrained",
        staticmethod(lambda *_a, **_kw: object()),
    )
    loaded, _ = p4_qe.load_model("cpu")
    assert loaded.encoder.embed_tokens.weight is loaded.shared.weight
    assert loaded.decoder.embed_tokens.weight is loaded.shared.weight
    assert torch.allclose(loaded.encoder.embed_tokens.weight, torch.full_like(loaded.shared.weight, 3.25))

    # Also guard against transformers 5 silently forcing tie_word_embeddings=True when config.json sets it to false
    # (which divides MetricX-24 MQM scores by sqrt(d_model) = 32 on Large!).
    import json

    cfg_path = model_dir / "config.json"
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    raw_cfg["tie_word_embeddings"] = False
    cfg_path.write_text(json.dumps(raw_cfg), encoding="utf-8")
    loaded_untied, _ = p4_qe.load_model("cpu")
    assert loaded_untied.config.tie_word_embeddings is False
    assert loaded_untied.encoder.embed_tokens.weight is loaded_untied.shared.weight
    assert loaded_untied.decoder.embed_tokens.weight is loaded_untied.shared.weight


def test_remote_merge_tagged_script_merges_multiple_tags(tmp_path: Path) -> None:
    """P0-2 guard: _remote_merge_tagged_script must merge multiple tags (e.g., [tag, stock]) with (tag, id) dedup."""
    import json
    import subprocess
    import sys

    from refinedml.result_sync import _remote_merge_tagged_script

    target = tmp_path / "runs.jsonl"
    incoming = tmp_path / "push.jsonl"
    target.write_text(json.dumps({"tag": "stock", "id": "t1", "ok": True}) + "\n", encoding="utf-8")
    incoming.write_text(
        "\n".join(
            [
                json.dumps({"tag": "stock", "id": "t1", "ok": True}),  # duplicate
                json.dumps({"tag": "stock", "id": "t2", "ok": True}),  # new stock
                json.dumps({"tag": "r5a0", "id": "t1", "ok": True}),   # new r5a0 with same id as stock!
                json.dumps({"tag": "other", "id": "t9", "ok": True}),  # ignored tag
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    script = _remote_merge_tagged_script(str(target), str(incoming), ["r5a0", "stock"])
    res = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, text=True)
    stats = json.loads(res.stdout.strip().splitlines()[-1])
    assert stats == {"added": 2, "duplicates": 1}
    merged = [json.loads(ln) for ln in target.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert {(r["tag"], r["id"]) for r in merged} == {("stock", "t1"), ("stock", "t2"), ("r5a0", "t1")}


def test_p4_judge_fails_nonzero_when_tag_missing(tmp_path: Path, monkeypatch) -> None:
    """P0-2 guard: p4_judge.py must exit non-zero instead of silent exit 0 when paired baseline rows are absent."""
    import json

    from refinedml.eval.scripts import p4_judge

    runs_p = tmp_path / "runs.jsonl"
    judge_p = tmp_path / "judge.json"
    runs_p.write_text(json.dumps({"id": "c4-instr-01", "tag": "r5a0", "ok": True, "out": "hi"}) + "\n", encoding="utf-8")
    monkeypatch.setattr(p4_judge, "JUDGE", str(judge_p))
    monkeypatch.setattr(
        "sys.argv",
        ["p4_judge.py", str(runs_p), "--tags", "stock,r5a0"],
    )
    with pytest.raises(SystemExit) as exc:
        p4_judge.main()
    assert exc.value.code != 0






