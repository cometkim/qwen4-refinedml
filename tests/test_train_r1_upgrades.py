"""Unit tests for Stage 1 trainer upgrades:
- Pydantic TrainRecipeConfig & CLI arg forwarding for r1-kl-sft
- <tool_call> and fenced code block script-ban exemptions
- Exact forward/reverse KL divergence values and gradients (when torch is installed)
- Zero script-ban loss/n_ban on exempted positions (when torch is installed)
"""

from __future__ import annotations

from pathlib import Path

import pytest

from refinedml.config import load_typed_toml
from refinedml.models.config import TrainRecipeConfig
from refinedml.preflight import estimate_memory_gib
from refinedml.train.cli import _trainer_args

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_all_train_configs_validate() -> None:
    for rel in (
        "configs/train-refinedml.toml",
        "configs/train-int8-lowmem.toml",
        "configs/train-r1-kl-sft.toml",
    ):
        cfg = load_typed_toml(REPO_ROOT / rel, TrainRecipeConfig)
        assert cfg.train.rank >= 1
        assert cfg.train.epochs > 0


def test_r1_kl_sft_config_and_cli_args() -> None:
    cfg = load_typed_toml(REPO_ROOT / "configs/train-r1-kl-sft.toml", TrainRecipeConfig)
    hp = cfg.train
    assert hp.rank == 16
    assert hp.alpha == 16
    assert hp.rslora is True
    assert hp.no_lm_head is True
    assert hp.exempt_tool_calls is True
    assert hp.kl_anchor == pytest.approx(0.10)
    assert hp.kl_mode == "forward"
    assert hp.kl_exempt_focus is True
    assert hp.script_ban == 0.0
    assert hp.script_ban_answer == pytest.approx(0.50)

    args = _trainer_args(
        hp,
        weights=Path("weights/Qwen4-35B-A3B"),
        train_jsonl=Path("runs/assembled/train.jsonl"),
        val_jsonl=None,
        out_dir=Path("runs/train/r1a"),
        resume=None,
    )
    for flag in (
        "--rslora",
        "--no-lm-head",
        "--exempt-tool-calls",
        "--kl-anchor",
        "--kl-mode",
        "--kl-exempt-focus",
        "--head-chunk",
    ):
        assert flag in args
    assert args[args.index("--kl-mode") + 1] == "forward"
    assert args[args.index("--head-chunk") + 1] == "512"

    # Memory estimate shrinks LoRA+optim significantly when lm_head is frozen
    mem_no_head = estimate_memory_gib(hp)
    hp_with_head = hp.model_copy(update={"no_lm_head": False})
    mem_with_head = estimate_memory_gib(hp_with_head)
    assert mem_no_head.lora_and_optim_gib < mem_with_head.lora_and_optim_gib


def test_fla_conv1d_flag_defaults_on_and_maps_to_the_trainer() -> None:
    cfg = load_typed_toml(REPO_ROOT / "configs/train-r2a-kl-sft.toml", TrainRecipeConfig)
    hp = cfg.train
    # The FLA causal conv1d route replaces the F.conv1d reference fallback, so new rounds opt in by default.
    assert hp.fla_conv1d is True
    common = dict(
        weights=Path("weights/Qwen4-35B-A3B"),
        train_jsonl=Path("runs/assembled/train.jsonl"),
        val_jsonl=None,
        out_dir=Path("runs/train/r2a"),
        resume=None,
    )
    assert "--fla-conv1d" in _trainer_args(hp, **common)
    off = _trainer_args(hp.model_copy(update={"fla_conv1d": False}), **common)
    assert "--no-fla-conv1d" in off
    assert "--fla-conv1d" not in off
    # Empty-think masking is opt-in: off in the shipped recipes, forwarded when a recipe asks for it.
    assert hp.mask_empty_think is False
    assert "--mask-empty-think" not in _trainer_args(hp, **common)
    assert "--mask-empty-think" in _trainer_args(hp.model_copy(update={"mask_empty_think": True}), **common)


class _CharTokenizer:
    """Character-level stand-in for the chat tokenizer: enough of `apply_chat_template` and `__call__` for encode_conv."""

    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False, reasoning_effort="high", **_):
        out = []
        for m in msgs:
            if m["role"] == "assistant":
                out.append("<|im_start|>assistant\n<think>" + ("</think>" if reasoning_effort == "off" else "") + "\n" + m.get("content", "") + "<|im_end|>\n")
            else:
                out.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
        return "".join(out)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def _row(effort: str, think: str) -> dict:
    return {
        "id": "x",
        "effort": effort,
        "history": "keep",
        "tools": False,
        "turns": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "think": think, "answer": "Hi there.", "tool_calls": []},
        ],
    }


def test_mask_empty_think_drops_only_the_closing_of_an_empty_think() -> None:
    pytest.importorskip("torch")
    from refinedml.train import train_lora as tl

    tok = _CharTokenizer()
    close = tok(tl.NL + tl.NL + "</think>")["input_ids"]
    base = len(tok(tok.apply_chat_template([{"role": "user", "content": "Hello"}], reasoning_effort="high") + tl.HEAD)["input_ids"])

    plain_ids, plain = tl.encode_conv(tok, _row("high", ""), 4096)
    assert plain_ids[base : base + len(close)] == close and plain[base] >= 0  # learned: "close the thinking at once"

    ids, masked = tl.encode_conv(tok, _row("high", ""), 4096, mask_empty_think=True)
    assert ids == plain_ids
    assert masked[base : base + len(close)] == [-100] * len(close)
    learned_after = [x for x in masked[base + len(close) :] if x >= 0]
    assert "".join(chr(c) for c in learned_after).startswith(tl.NL * 2 + "Hi there.")  # the answer is still learned

    # A turn that reasons, and a non-thinking row, are untouched by the option.
    for effort, think in (("high", "Let me greet the user in their language."), ("off", "")):
        a_ids, a_lab = tl.encode_conv(tok, _row(effort, think), 4096)
        b_ids, b_lab = tl.encode_conv(tok, _row(effort, think), 4096, mask_empty_think=True)
        assert (a_ids, a_lab) == (b_ids, b_lab) and any(x >= 0 for x in b_lab)


def test_exempt_tool_calls_and_kl_math_with_torch() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from refinedml.train import train_lora as tl

    # 1. Exact forward & reverse KL value and gradient parity
    torch.manual_seed(42)
    logits = torch.randn(17, 256, requires_grad=True)
    ref_logits = torch.randn(17, 256)

    # Forward KL: KL(p_ref || p_theta)
    got_fwd = tl.kl_token_loss(logits, ref_logits, mode="forward")
    ref_fwd = F.kl_div(
        F.log_softmax(logits, dim=-1),
        F.log_softmax(ref_logits, dim=-1),
        log_target=True,
        reduction="none",
    ).sum(dim=-1)
    assert torch.allclose(got_fwd, ref_fwd, atol=1e-5, rtol=1e-5)

    g1 = torch.autograd.grad(got_fwd.sum(), logits, retain_graph=True)[0]
    g2 = torch.autograd.grad(ref_fwd.sum(), logits, retain_graph=True)[0]
    assert torch.allclose(g1, g2, atol=1e-5, rtol=1e-5)

    # Zero KL when policy == ref
    zero_kl = tl.kl_token_loss(ref_logits.clone(), ref_logits, mode="forward")
    assert float(zero_kl.abs().max()) < 1e-5

    # Reverse KL: KL(p_theta || p_ref)
    got_rev = tl.kl_token_loss(logits, ref_logits, mode="reverse")
    lp = F.log_softmax(logits, dim=-1)
    rp = F.log_softmax(ref_logits, dim=-1)
    ref_rev = (lp.exp() * (lp - rp)).sum(dim=-1)
    assert torch.allclose(got_rev, ref_rev, atol=1e-5, rtol=1e-5)

    # 2. Exempt spans cover <tool_call>...</tool_call> and ```...``` fenced code blocks
    class CharTok:
        """Minimal deterministic 1-char tokenizer with exact offset_mapping."""

        def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
            ids = [ord(c) for c in text]
            out = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
            return out

        def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
            return "".join(chr(i) for i in ids)

    tok = CharTok()
    sample = (
        "분석을 완료했습니다.\n"
        "```bash\nls 'Archive -星屑の記録-'\n```\n"
        "계속 진행합니다."
        "<tool_call>\n<function=Bash>\n<parameter=command>\nls 'Archive -星屑の記録-'\n</parameter>\n</function>\n</tool_call>"
    )
    ids = tok(sample)["input_ids"]
    ex_pos = set(tl.exempt_token_positions(tok, sample, ids))

    # Every character of Japanese path inside ```bash``` and <tool_call> MUST be exempted
    for sub in (
        "```bash\nls 'Archive -星屑の記録-'\n```",
        "<tool_call>\n<function=Bash>\n<parameter=command>\nls 'Archive -星屑の記録-'\n</parameter>\n</function>\n</tool_call>",
    ):
        start = sample.index(sub)
        for p in range(start, start + len(sub)):
            assert p in ex_pos

    # Prose outside code fence and tool_call MUST NOT be exempted
    for prose in ("분석을 완료했습니다.", "계속 진행합니다."):
        start = sample.index(prose)
        for p in range(start, start + len(prose)):
            assert p not in ex_pos

    # 3. script_ban_loss produces exact 0 loss and 0 n_ban when g_override == -1
    vocab = 16
    group_of = torch.zeros(vocab, dtype=torch.long)  # all Latin (0)
    foreign = torch.zeros(len(tl.GROUPS), vocab, dtype=torch.bool)
    foreign[0, 8:] = True  # tokens 8..15 are foreign to Latin
    english = torch.zeros(vocab, dtype=torch.bool)
    english[4:8] = True

    want = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    fake_logits = torch.zeros(4, vocab)
    fake_logits[:, 8:] = 5.0  # massive foreign probability spike

    # Without exemption: non-zero ban loss and n_ban == 4
    loss_raw, n_raw, _ = tl.script_ban_loss(fake_logits, want, group_of, foreign, eps=1e-3, english=english)
    assert float(loss_raw) > 0.0
    assert n_raw == 4

    # With all positions exempted (g_override = -1): exact 0.0 loss and n_ban == 0
    g_exempt = torch.full_like(want, -1)
    loss_ex, n_ex, words_ex = tl.script_ban_loss(
        fake_logits, want, group_of, foreign, eps=1e-3, english=english, g_override=g_exempt
    )
    assert float(loss_ex) == 0.0
    assert float(words_ex) == 0.0
    assert n_ex == 0
