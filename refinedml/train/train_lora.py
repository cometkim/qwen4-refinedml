"""train_lora.py WEIGHTS TRAIN.jsonl --out RUNDIR [--val VAL.jsonl] [--epochs 2] [--lr 1e-4] [--rank 32] [--alpha 64]
        [--accum 8] [--max-len 4096] [--limit N] [--save-every STEPS] [--bench N]

A LoRA on the Uncensored checkpoint for a machine where its bf16 weights do not fit beside their activations (the
DGX Spark): the routed experts (256 x 40 layers, 64 GB in bf16) and the n-gram embedding table (41 GB) are loaded
row by row as int8 with one scale a row and turned back into bf16 as they are used; everything else stays bf16.
Only the LoRA weights learn: the output projection of the full attention, the shared expert, and the head (the head is
where the script of the answer is decided).  Each is one GGUF tensor as it stands, so the adapter merges back into
the served trunk; the output projection of the linear attention (ssm_out) is left alone for that reason.

The LoRA learns only what the model generates.  TRAIN.jsonl lines are {"effort", "prompt", "generation"} (build_sft.py):
the prompt is rendered with the chat template for that reasoning effort, and the generation and the end token are
the learned tokens; or, of the fourth pilot (p4_build.py), {"effort", "tools", "history", "turns"}: a conversation of
user, assistant (reasoning, answer, a tool call) and tool turns, rendered by the chat template, every assistant turn
learned, or the last one only where "history" is "drop" (the context as a client gives it back, without the reasoning).
Every --save-every optimizer steps the
adapter is written to RUNDIR/step-N, and always at the end to RUNDIR/final; RUNDIR/log.jsonl gets a line an optimizer
step (loss, tokens a second, memory).  --bench runs N optimizer steps on the data and exits without saving."""
import argparse
import collections
import contextlib
import gc
import json
import math
import os
import random
import re
import struct
import sys
import time

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
TARGETS = ["self_attn.o_proj", "shared_expert.gate_proj", "shared_expert.up_proj",
           "shared_expert.down_proj", "lm_head"]   # every one a GGUF tensor without a head permutation (ssm_out has one)
EXPERT_SETS = ("experts.gate_up_proj", "experts.down_proj")


def row8(q, s, dtype):
    """an int8 tensor with a scale a row, back into `dtype`"""
    if dtype == torch.bfloat16:
        return q.to(torch.bfloat16) * s.to(torch.bfloat16)
    return (q.to(torch.float16) * s.to(torch.float16)).to(dtype)


def int8_rows(block):
    """(int8 rows, fp32 scale a row) of a block already on the GPU; a zero row keeps a zero scale"""
    block = block.float()
    s = block.abs().amax(dim=-1, keepdim=True) / 127.0
    q = torch.round(block / s.clamp_min(1e-12)).clamp_(-127, 127).to(torch.int8)
    return q, s


def int8_gpu(w):
    """(int8 rows, scales) of a weight already on the GPU, a block of rows at a time, so that a 41 GB table never
    sits there in float"""
    width = w.shape[-1]
    flat = w.reshape(-1, width)
    q = torch.empty(flat.shape, dtype=torch.int8, device=w.device)
    s = torch.empty((flat.shape[0], 1), dtype=torch.float32, device=w.device)
    span = max(1, (1 << 26) // width)          # 64 Mi elements of float a block
    for lo in range(0, flat.shape[0], span):
        hi = min(flat.shape[0], lo + span)
        q[lo:hi], s[lo:hi] = int8_rows(flat[lo:hi])
    return q.view(w.shape), s.view(w.shape[:-1] + (1,))


def int8_experts_forward_loop(self, hidden_states, top_k_index, top_k_weights):
    """the experts forward of transformers over int8 rows, an expert at a time (the reference for --selftest)"""
    final_hidden_states = torch.zeros_like(hidden_states)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        gate, up = F.linear(current_state, row8(self.gate_up_q[expert_idx], self.gate_up_s[expert_idx], current_state.dtype)).chunk(2, dim=-1)
        current = self.act_fn(gate) * up
        current = F.linear(current, row8(self.down_q[expert_idx], self.down_s[expert_idx], current.dtype))
        current = current * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current.to(final_hidden_states.dtype))
    return final_hidden_states


def experts_weight(self, which):
    """a layer's experts' bf16 weights [experts (+ the zero row), out, in]: the table as it lies, or its int8 rows
    read back"""
    w = getattr(self, which + "_w", None)
    return w if w is not None else row8(getattr(self, which + "_q"), getattr(self, which + "_s"), torch.bfloat16)


def experts_parts(self, which):
    """(the numbers the matmul runs on, the scale a row of them or None): with int8 rows the integers as bf16, which
    is exact, and the row scales apart.  A row of the weights is one output feature, so its scale goes on the
    output of the matmul, a small tensor, as well as on the weights, a huge one"""
    if getattr(self, which + "_w", None) is not None:
        return getattr(self, which + "_w"), None
    return getattr(self, which + "_q").to(torch.bfloat16), getattr(self, which + "_s").transpose(1, 2)   # the scales [experts, 1, out]


class FrozenGroupedMM(torch.autograd.Function):
    """grouped GEMM (torch._grouped_mm) for frozen expert weights: x [M, K] bf16 against w_t [E, K, N] bf16 with
    per-expert exclusive end offsets offs [E] int32.  Because the routed experts are frozen, backward computes only dx
    (no dW) and saves no input activations for the weight gradient, avoiding both the padded bmm slab and host syncs."""

    @staticmethod
    def forward(ctx, x, w_t, offs):
        ctx.save_for_backward(w_t, offs)
        return torch._grouped_mm(x.contiguous(), w_t, offs=offs)

    @staticmethod
    def backward(ctx, grad_out):
        w_t, offs = ctx.saved_tensors
        dx = torch._grouped_mm(grad_out.contiguous(), w_t.transpose(1, 2), offs=offs)
        return dx, None, None


def int8_experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """the experts forward of transformers: with bf16 weights on CUDA (training), runs zero-sync Triton grouped GEMM
    on Blackwell SM120/SM121 (or torch._grouped_mm elsewhere) over the sorted live token-expert rows; otherwise falls
    back to the padded bmm slab.  Precomputed `live_rows` (1-D int64 indices set once per pass in loss_of) eliminates
    per-layer `aten::nonzero` host synchronizations."""
    from refinedml.train.triton_kernels import TritonFrozenGroupedMM, should_use_triton_grouped_mm

    n, k = hidden_states.shape[0], top_k_index.shape[-1]
    experts = (self.gate_up_q if hasattr(self, "gate_up_q") else self.gate_up_w).shape[0]
    live_rows = getattr(self, "live_rows", None)
    if live_rows is not None:
        if live_rows.numel() == 0:
            return torch.zeros_like(hidden_states)
        idx_use = top_k_index[live_rows]
        wt_use = top_k_weights[live_rows]
        n_live = live_rows.shape[0]
        order = torch.argsort(idx_use.reshape(-1), stable=True)
        e = idx_use.reshape(-1)[order].long()
        t = live_rows[torch.arange(n_live, device=e.device).repeat_interleave(k)[order]]
        weight = wt_use.reshape(-1)[order].to(hidden_states.dtype)
    else:
        order = torch.argsort(top_k_index.reshape(-1), stable=True)
        e = top_k_index.reshape(-1)[order].long()
        t = torch.arange(n, device=e.device).repeat_interleave(k)[order]
        weight = top_k_weights.reshape(-1)[order].to(hidden_states.dtype)
        pad = getattr(self, "pad_rows", None)             # legacy fallback when live_rows is not precomputed
        if pad is not None:
            live = ~pad[t]      # padded rows all route the same way and would crowd a few experts; they earn nothing
            e, t, weight = e[live], t[live], weight[live]
        if e.numel() == 0:
            return torch.zeros_like(hidden_states)
    counts = torch.bincount(e, minlength=experts)
    w1, s1 = self.parts("gate_up")
    w2, s2 = self.parts("down")
    if s1 is None and s2 is None and hidden_states.is_cuda and hasattr(torch, "_grouped_mm"):
        offs = torch.cumsum(counts, 0, dtype=torch.int32)
        x = hidden_states[t].to(torch.bfloat16)
        use_triton_gmm = getattr(self, "use_triton_grouped_mm", None)
        if use_triton_gmm is None:
            use_triton_gmm = should_use_triton_grouped_mm(hidden_states.device)
        if use_triton_gmm:
            h = TritonFrozenGroupedMM.apply(x, w1, offs)
            gate, up = h.chunk(2, dim=-1)
            y = TritonFrozenGroupedMM.apply(self.act_fn(gate) * up, w2, offs)
        else:
            h = FrozenGroupedMM.apply(x, w1.transpose(1, 2), offs)
            gate, up = h.chunk(2, dim=-1)
            y = FrozenGroupedMM.apply(self.act_fn(gate) * up, w2.transpose(1, 2), offs)
        final_hidden_states = torch.zeros_like(hidden_states)
        return final_hidden_states.index_add(0, t, y.to(hidden_states.dtype) * weight[:, None])
    start = torch.cumsum(counts, 0) - counts
    most = int(counts.max())                         # the one read back to the host a layer (int8 fallback only)
    slot = e * most + (torch.arange(e.shape[0], device=e.device) - start[e])
    x = torch.zeros(experts * most, hidden_states.shape[1], device=e.device, dtype=torch.bfloat16)
    x[slot] = hidden_states[t].to(torch.bfloat16)
    x = x.view(experts, most, -1)
    h = torch.bmm(x, w1.transpose(1, 2))
    if s1 is not None:
        h = h.float() * s1
    gate, up = h.chunk(2, dim=-1)
    y = torch.bmm((self.act_fn(gate) * up).to(w2.dtype), w2.transpose(1, 2))
    if s2 is not None:
        y = y.float() * s2
    final_hidden_states = torch.zeros_like(hidden_states)
    return final_hidden_states.index_add(0, t, y.reshape(-1, y.shape[-1])[slot].to(hidden_states.dtype) * weight[:, None])


def selftest():
    """the batched experts (int8 bmm and bf16 grouped_mm, including zero-count experts) against the loop, values and gradients"""
    torch.manual_seed(0)
    experts, inter, hidden, n, k = 16, 8, 16, 37, 4

    class Fake:
        pass

    m = Fake()
    m.num_experts, m.act_fn = experts, F.silu          # an attribute of the instance, as in the real module
    m.parts = lambda which, m=m: experts_parts(m, which)
    for name, shape in (("gate_up", (experts + 1, 2 * inter, hidden)), ("down", (experts + 1, hidden, inter))):
        w = torch.randn(shape, device="cuda")
        s = w.abs().amax(dim=-1, keepdim=True) / 127.0
        setattr(m, name + "_s", s.float())
        setattr(m, name + "_q", torch.round(w / s.clamp_min(1e-12)).clamp_(-127, 127).to(torch.int8))
        getattr(m, name + "_q")[experts] = 0
    h = torch.randn(n, hidden, device="cuda")
    idx = torch.randint(0, experts + 1, (n, k), device="cuda")
    idx[idx == 0] = 1                                  # force zero-count expert at start, middle, end
    idx[idx == 7] = 2
    idx[idx == experts] = 3
    w = torch.rand(n, k, device="cuda")
    outs = []
    for fn in (int8_experts_forward_loop, int8_experts_forward):
        x = h.clone().requires_grad_()
        y = fn(m, x, idx, w)
        y.square().sum().backward()
        outs.append((y.detach(), x.grad.detach()))
    err = float((outs[0][0] - outs[1][0]).abs().max() / outs[0][0].abs().max())
    gerr = float((outs[0][1] - outs[1][1]).abs().max() / outs[0][1].abs().max())
    print("batched int8 experts against the loop: largest output difference %.2e, gradient difference %.2e" % (err, gerr))
    if err > 2e-2 or gerr > 5e-2:
        raise SystemExit("the batched int8 experts do not match the loop")
    # bf16 grouped_mm parity against the loop (using the dequantized bf16 weights)
    mb = Fake()
    mb.num_experts, mb.act_fn = experts, F.silu
    mb.parts = lambda which, m=mb: experts_parts(m, which)
    for name in ("gate_up", "down"):
        setattr(mb, name + "_w", row8(getattr(m, name + "_q"), getattr(m, name + "_s"), torch.bfloat16))
    for n_test in (1, 7, 37):
        ht = torch.randn(n_test, hidden, device="cuda", dtype=torch.bfloat16)
        it = torch.randint(1, experts - 1, (n_test, k), device="cuda")   # expert 0 and experts-1..experts have 0 tokens
        wt = torch.rand(n_test, k, device="cuda", dtype=torch.bfloat16)
        x0 = ht.clone().requires_grad_()
        y0 = int8_experts_forward_loop(m, x0, it, wt)
        y0.float().square().sum().backward()
        x1 = ht.clone().requires_grad_()
        y1 = int8_experts_forward(mb, x1, it, wt)
        y1.float().square().sum().backward()
        eb = float((y0 - y1).detach().abs().max() / y0.detach().abs().max().clamp_min(1e-6))
        gb = float((x0.grad - x1.grad).abs().max() / x0.grad.abs().max().clamp_min(1e-6))
        print("grouped_mm bf16 (n=%d) against the loop: output diff %.2e, grad diff %.2e" % (n_test, eb, gb))
        if eb > 3e-2 or gb > 5e-2:
            raise SystemExit("grouped_mm bf16 does not match the loop (n=%d)" % n_test)
    h1 = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    m2 = Fake()
    m2.num_experts, m2.act_fn = 256, F.silu
    m2.parts = lambda which, m=m2: experts_parts(m, which)
    for name, shape in (("gate_up", (257, 1024, 2048)), ("down", (257, 2048, 512))):
        setattr(m2, name + "_w", torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02)
    idx = torch.randint(0, 256, (2048, 8), device="cuda")
    w = torch.rand(2048, 8, device="cuda", dtype=torch.bfloat16)
    torch.cuda.synchronize()
    int8_experts_forward(m2, h1, idx, w)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(5):
        y = int8_experts_forward(m2, h1, idx, w)
    torch.cuda.synchronize()
    print("  grouped_mm bf16 2048 tokens: %.4f s a layer" % ((time.time() - t0) / 5))


def mapped(path, dtype):
    """a file mapped read-only, as a tensor: the page cache holds what fits of it and gives it up under pressure"""
    import mmap
    fh = open(path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    t = torch.frombuffer(mm, dtype=dtype)
    t._file = (fh, mm)                     # the mapping lives as long as the tensor does
    return t


class Int8Embedding(nn.Module):
    """an embedding table as int8 rows, read back in bf16; on the host it leaves 20 GiB to the device and sends it the
    rows a pass asks for (a pass gathers a hundredth of the table at most)"""

    def __init__(self, q, s):
        super().__init__()
        self.q = nn.Buffer(q)
        self.s = nn.Buffer(s)
        self.weight = self.q

    def forward(self, ids):
        if self.q.device != ids.device:
            here = ids.device
            ids = ids.cpu()
            return row8(self.q[ids].to(here), self.s[ids].to(here), torch.bfloat16)
        return row8(self.q[ids], self.s[ids], torch.bfloat16)


def load_int8(path, device, experts="int8", ngram="cuda"):
    """the text model of the checkpoint on `device`: the n-gram table in int8 rows, the experts in bf16 (--experts
    bf16, 32 GB more in memory and none of the reading back that a step spends most of its time in) or int8 rows"""
    from accelerate import init_empty_weights
    from transformers import Qwen4MoeConfig, Qwen4MoeForCausalLM
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
    from refinedml.train.triton_kernels import precompute_live_rows

    cfg = Qwen4MoeConfig.from_pretrained(path).get_text_config()
    cfg._attn_implementation = "sdpa"
    cfg.use_cache = False
    with init_empty_weights(include_buffers=False):
        model = Qwen4MoeForCausalLM(cfg)
    with open(os.path.join(path, "model.safetensors.index.json"), encoding="utf-8") as fh:
        index = json.load(fh)["weight_map"]
    source = {}
    for name in index:
        if name.startswith("model.language_model."):
            source["model." + name[len("model.language_model."):]] = name
        elif name == "lm_head.weight":
            source[name] = name
    # the tensors are read plainly out of the files, never through a mapping: on the Spark a copy into the GPU out of
    # a mapped file pins the file's pages, and the whole checkpoint ends up locked in memory
    headers = {}
    dtypes = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64, "I64": torch.int64,
              "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool}

    def read(ck):
        """the checkpoint's tensor `ck` on the device"""
        shard = index[ck]
        if shard not in headers:
            with open(os.path.join(path, shard), "rb") as fh:
                n, = struct.unpack("<Q", fh.read(8))
                headers[shard] = (json.loads(fh.read(n)), 8 + n)
        info, base = headers[shard][0][ck], headers[shard][1]
        a, b = info["data_offsets"]
        with open(os.path.join(path, shard), "rb") as fh:
            fh.seek(base + a)
            buf = bytearray(fh.read(b - a))
        w = torch.frombuffer(buf, dtype=torch.uint8).view(dtypes[info["dtype"]]).reshape(info["shape"]).to(device)
        del buf
        return w

    def raw(name):
        return read(source[name])

    q4m.Qwen4MoeTextExperts.forward = int8_experts_forward
    q4m.Qwen4MoeTextExperts.weight = experts_weight
    q4m.Qwen4MoeTextExperts.parts = experts_parts
    # the n-gram table comes in 128 parts that are the table's rows in a row
    parts = sorted((k for k in index if ".ngram_embedding.shard_" in k), key=lambda k: int(k.rsplit("_", 1)[1].split(".")[0]))
    used, loaded = set(), 0
    for name, module in list(model.named_modules()):
        for param_name, p in list(module._parameters.items()) + list(module._buffers.items()):
            full = (name + "." + param_name) if name else param_name
            if p is None:
                continue
            if p.device.type != "meta":
                # a buffer worked out at construction: the checkpoint's own when it has it, else that one
                if full in source:
                    module._buffers[param_name] = raw(full).to(device)
                    loaded += p.numel()
                    used.add(full)
                else:
                    module._buffers[param_name] = p.to(device)
                continue
            if full not in source and not full.endswith("ngram_embedding.weight"):
                raise SystemExit("the checkpoint has no tensor for %s" % full)
            if full.endswith(EXPERT_SETS):
                w = raw(full)
                if w.shape != tuple(p.shape):
                    raise SystemExit("%s: checkpoint %s, model %s" % (full, tuple(w.shape), tuple(p.shape)))
                short = "gate_up" if "gate_up" in param_name else "down"
                pad = torch.zeros((1,) + w.shape[1:], dtype=w.dtype, device=device)
                if experts == "bf16":
                    setattr(module, short + "_w", nn.Buffer(torch.cat([w, pad])))
                else:
                    q, s = int8_gpu(w)
                    setattr(module, short + "_q", nn.Buffer(torch.cat([q, pad.to(torch.int8)])))
                    setattr(module, short + "_s", nn.Buffer(torch.cat([s, s.new_zeros((1,) + s.shape[1:])])))
                    del q, s
                del w, pad
                del module._parameters[param_name]
                if short == "down":
                    print("  layer %s: %.1f GiB allocated, %.1f GiB reserved" % (name.split(".")[2], torch.cuda.memory_allocated(device) / 2 ** 30,
                                                                                 torch.cuda.memory_reserved(device) / 2 ** 30), flush=True)
            elif full.endswith("ngram_embedding.weight"):
                if type(module) is not nn.Embedding or p.shape[0] > 200_000_000:
                    raise SystemExit("%s is not the n-gram table" % full)
                # the table is filled a part at a time on the device (fast) and laid down on the host when asked for: a
                # table made whole on the device and moved leaves its room in the allocator's cache, and with the experts
                # in bf16 that cache and the table together push the host into swap
                home = "cpu" if ngram == "cpu" else device
                if ngram == "file":
                    # kept in two files next to the checkpoint and mapped: the kernel's page cache holds what fits and
                    # gives the rest up when the device wants the memory, where a table in anonymous memory is swapped
                    fq = os.path.join(path, "ngram-table.int8")
                    fs = os.path.join(path, "ngram-table.scale.f32")
                    if not (os.path.isfile(fq) and os.path.getsize(fq) == p.numel() and os.path.isfile(fs) and os.path.getsize(fs) == p.shape[0] * 4):
                        with open(fq, "wb") as fhq, open(fs, "wb") as fhs:
                            for part in parts:
                                w = read(part)
                                qi, si = int8_rows(w)
                                del w
                                fhq.write(qi.cpu().numpy().tobytes())
                                fhs.write(si.cpu().numpy().tobytes())
                                del qi, si
                    q = mapped(fq, torch.int8).view(p.shape)      # (torch.from_file gives an empty tensor for a file this size)
                    s = mapped(fs, torch.float32).view(p.shape[0], 1)
                    model.get_submodule(name.rsplit(".", 1)[0]).ngram_embedding = Int8Embedding(q, s)
                    loaded += p.numel()
                    used.add(full)
                    continue
                q = torch.empty(p.shape, dtype=torch.int8, device=home)
                s = torch.empty((p.shape[0], 1), dtype=torch.float32, device=home)
                rows = 0
                for part in parts:
                    w = read(part)
                    qi, si = int8_rows(w)
                    del w
                    q[rows:rows + qi.shape[0]], s[rows:rows + si.shape[0]] = qi.to(home), si.to(home)
                    rows += qi.shape[0]
                    width = qi.shape[1]
                    del qi, si
                if rows != p.shape[0] or width != p.shape[1]:
                    raise SystemExit("the %d parts of the n-gram table give %d x %d, the model wants %s" % (len(parts), rows, width, tuple(p.shape)))
                model.get_submodule(name.rsplit(".", 1)[0]).ngram_embedding = Int8Embedding(q, s)
            else:
                w = raw(full)
                if w.shape != tuple(p.shape):
                    raise SystemExit("%s: checkpoint %s, model %s" % (full, tuple(w.shape), tuple(p.shape)))
                # a meta parameter takes no .data: the parameter is replaced, floating point in bf16 as stored
                module._parameters[param_name] = nn.Parameter(w.to(torch.bfloat16) if w.is_floating_point() else w, requires_grad=p.requires_grad)
                del w
            loaded += p.numel()
            used.add(full)
    for name in model.state_dict():
        if name in source and name not in used:
            raise SystemExit("not loaded: %s" % name)
    # the blocks the loader left in the allocator's cache are of sizes the training never asks for again
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    print("loaded %.2f B parameters, %.1f GiB on %s" % (loaded / 1e9, torch.cuda.memory_allocated(device) / 2 ** 30, device), flush=True)
    return model


def ids_of(x):
    """the token ids of one text out of whatever the tokenizer returned (a list, a list of lists, a BatchEncoding)"""
    if hasattr(x, "keys"):
        x = x["input_ids"]
    while x and isinstance(x[0], list):
        x = x[0]
    return list(x)


def encode(tok, ex, max_len):
    """(ids, labels) of one training line: the prompt as the chat template renders it for the line's reasoning
    effort (it ends on the opening of the assistant's turn), then the generation and the end token, which are the
    learned tokens; None when the two together are longer than max_len"""
    prompt = ids_of(tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}], tokenize=True, add_generation_prompt=True,
                                           reasoning_effort=ex["effort"]))
    tail = ids_of(tok(ex["generation"], add_special_tokens=False)) + [tok.convert_tokens_to_ids("<|im_end|>")]
    if len(prompt) + len(tail) > max_len:
        return None
    return prompt + tail, [-100] * len(prompt) + tail


WRITE = {"type": "function", "function": {
    "name": "Write", "description": "Write a file to the local filesystem, overwriting it if it already exists.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "Path of the file to write."},
                                                    "content": {"type": "string", "description": "Content to write to the file."}},
                   "required": ["path", "content"]}}}
HEAD = "<|im_start|>assistant" + chr(10) + "<think>"
END = "<|im_end|>"
NL = chr(10)


def tool_call_text(calls):
    """a tool call the way the Qwen4 chat template renders it (tight `</tool_call><tool_call>`, no separator newline)."""
    blocks = []
    for c in calls:
        out = "<tool_call>" + NL + "<function=%s>" % c["name"] + NL
        for k, v in (c.get("arguments") or {}).items():
            out += "<parameter=%s>" % k + NL + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) + NL + "</parameter>" + NL
        out += "</function>" + NL + "</tool_call>"
        blocks.append(out)
    return "".join(blocks)


def _normalize_chat_messages(turns, *, effort, preserve):
    """Normalize training row turns into Qwen4 chat-template messages (preserving prior reasoning when requested)."""
    msgs, assist = [], []
    for t in turns:
        if t["role"] == "assistant":
            m = {"role": "assistant", "content": (t.get("answer") if "answer" in t else t.get("content") or "").strip()}
            if preserve and effort != "off" and (t.get("think") or "").strip():
                m["reasoning_content"] = t["think"].strip()
            if t.get("tool_calls"):
                m["tool_calls"] = [
                    {
                        "id": c.get("id", "call_0"),
                        "type": "function",
                        "function": {"name": c["name"], "arguments": dict(c["arguments"])},
                    }
                    for c in t["tool_calls"]
                ]
            msgs.append(m)
            assist.append(t)
        elif t["role"] == "tool":
            msgs.append({"role": "tool", "tool_call_id": t.get("tool_call_id", "call_0"), "content": t.get("content", "")})
        else:
            msgs.append({"role": t["role"], "content": t.get("content", "")})
    return msgs, assist


def gen_offsets(tok, gen, ids):
    """the tokenizer's offsets of GEN's tokens where they are IDS's (the line's own call); None where the tokenizer
    tells no offsets or cuts otherwise than the line did"""
    try:
        enc = tok(gen, add_special_tokens=False, return_offsets_mapping=True)
    except (TypeError, ValueError):
        return None
    return enc["offset_mapping"] if list(enc["input_ids"]) == list(ids) else None


def token_range(tok, gen, c0, c1, ids):
    """the positions - among IDS, the tokens of GEN - of the tokens whose letters lie in [c0, c1) of GEN; None without
    the tokenizer's offsets"""
    if c1 <= c0:
        return []
    offs = gen_offsets(tok, gen, ids)
    return None if offs is None else [p for p, (s, e) in enumerate(offs) if s < c1 and c0 < e]


def focus_positions(tok, gen, a0, ranges, ids):
    """[(position, weight)] - among IDS, the tokens of GEN - of the tokens that lie in one of the answer's focus ranges
    ([from, to) letters of the answer, from A0 on in GEN; a range's third element the weight it asks for, else 1.0;
    where ranges overlap a token takes the most they ask); None without the tokenizer's offsets"""
    offs = gen_offsets(tok, gen, ids)
    if offs is None:
        return None
    spans = [(a0 + s, a0 + e, r[0] if r else 1.0) for s, e, *r in ranges]
    return [(p, max(w for s, e, w in spans if s < b and a < e)) for p, (a, b) in enumerate(offs) if any(s < b and a < e for s, e, w in spans)]


EXEMPT_SPAN_RX = re.compile(r"<tool_call>[\s\S]*?</tool_call>|```[\s\S]*?```|(?<!`)`[^`\n]+`(?!`)")


def exempt_token_positions(tok, gen, ids, extra_char_spans=(), segment_spans=None):
    """sorted token positions inside IDS that overlap any <tool_call>...</tool_call>, fenced code block (```...```),
    inline backtick span (`...`), or explicit EXTRA_CHAR_SPANS in GEN.  Scans SEGMENT_SPANS independently when
    provided so an unclosed fence in `<think>` can never span across `</think>` into `<answer>`."""
    spans = []
    segs = segment_spans if segment_spans is not None else ((0, len(gen)),)
    for seg_s, seg_e in segs:
        if seg_e <= seg_s:
            continue
        sub = gen[seg_s:seg_e]
        for m in EXEMPT_SPAN_RX.finditer(sub):
            spans.append((seg_s + m.start(), seg_s + m.end()))
    for s, e in extra_char_spans:
        if e > s:
            spans.append((s, e))
    if not spans:
        return []
    offs = gen_offsets(tok, gen, ids)
    if offs is not None:
        return [p for p, (a, b) in enumerate(offs) if any(s < b and a < e for s, e in spans)]
    # Fallback when fast-tokenizer offset_mapping is unavailable
    out = []
    cur = 0
    for p, tid in enumerate(ids):
        piece_txt = tok.decode([int(tid)], skip_special_tokens=False)
        nxt = cur + len(piece_txt)
        if any(s < nxt and cur < e for s, e in spans):
            out.append(p)
        cur = nxt
    return out


def encode_conv(tok, ex, max_len, focus=None, marks=None, exempt=None, mask_empty_think=False):
    """(ids, labels) of a line with turns: the conversation as the chat template renders it, and where an assistant
    turn is learned, what the model generates for it (after the template's "<think>": the reasoning, the end of the
    thinking, the answer, a tool call, the end token) in place of the template's compact rendering of that turn.
    FOCUS, a dict {"pos": [], "lost": 0}: the positions of the tokens that lie in a learned turn's "focus" ranges (letters
    of its answer - where a teacher corrected the model's words) are added to its "pos", each with the weight its
    range asks, a turn whose ranges cannot be placed counted in "lost".  MARKS, a list, gets for each learned assistant
    turn (think_from, think_to, answer_from, answer_to) - the positions among IDS of its reasoning's tokens and of
    its answer's (tool calls with them), None where the tokenizer places neither.  EXEMPT, a list, gets the positions
    among IDS of tokens inside <tool_call>...</tool_call> or fenced code blocks (```...```) so script-ban ignores them.
    MASK_EMPTY_THINK: a learned turn of the thinking mode that carries no reasoning has the tokens that close its
    <think> dropped from the labels, so the row teaches its answer and tool call but never "close the thinking at once"."""
    tools = ex["tools"] if isinstance(ex.get("tools"), list) else ([WRITE] if ex.get("tools") else None)
    effort = ex["effort"]
    hist_mode = ex.get("history") or "keep"
    keep = hist_mode == "keep"
    preserve = bool(ex["preserve_thinking"]) if ex.get("preserve_thinking") is not None else (effort != "off")
    learn_last_n = ex.get("learn_last_n")
    msgs, assist = _normalize_chat_messages(ex["turns"], effort=effort, preserve=preserve)
    try:
        full = tok.apply_chat_template(
            msgs, tools=tools, add_generation_prompt=False, tokenize=False, reasoning_effort=effort, preserve_thinking=preserve
        )
    except TypeError:
        full = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=False, tokenize=False, reasoning_effort=effort)
    head = HEAD + ("</think>" if effort == "off" else "")
    ids, labels, pos, k = [], [], 0, 0

    def piece(text, learn):
        p = tok(text, add_special_tokens=False)["input_ids"]
        ids.extend(p)
        labels.extend(p if learn else [-100] * len(p))

    while True:
        a = full.find(head, pos)
        if a < 0:
            break
        b = full.find(END, a)
        if b < 0:
            raise ValueError(f"encode_conv: unclosed assistant turn in {ex.get('id')}")
        if k >= len(assist):
            raise ValueError(f"encode_conv: assistant head overflow ({k + 1} > {len(assist)}) in {ex.get('id')}")
        piece(full[pos:a + len(head)], False)
        t = assist[k]
        if t.get("mask"):
            learned = False
        elif learn_last_n is not None:
            learned = k >= len(assist) - int(learn_last_n)
        else:
            learned = keep or k == len(assist) - 1
        if not learned:
            at_end = []
            piece(full[a + len(head):b], False)          # the template's own compact form of an earlier turn
        else:
            # Match Qwen4 official tight protocol (`encoding_qwen4.py` & `chat_template.jinja`):
            # zero padding newlines around `<think>`, `</think>`, `content`, or consecutive `<tool_call>` blocks.
            calls = tool_call_text(t.get("tool_calls") or [])
            answer = (t.get("answer") or "").strip()
            think_txt = (t.get("think") or "").strip()
            body = answer + calls
            if effort == "off":
                gen = body
            else:
                gen = think_txt + "</think>" + body
            base = len(ids)
            piece(gen, True)
            if mask_empty_think and not ex.get("kl_only") and effort != "off" and not think_txt:
                close = tok("</think>", add_special_tokens=False)["input_ids"]
                if ids[base : base + len(close)] == close:
                    labels[base : base + len(close)] = [-100] * len(close)
            a0 = len(gen) - len(body)
            if focus is not None and answer and t.get("focus"):
                found = focus_positions(tok, gen, a0, t["focus"], ids[base:])
                if found is None:
                    focus["lost"] += 1
                else:
                    focus["pos"].extend((base + p, w) for p, w in found)
            # a range empty at the answer's end: what a teacher took off the end (scripts/p4_focus.py); the end token weighs there
            at_end = [r[0] for s, e, *r in t.get("focus") or [] if s == e == len(answer) and r] if focus is not None and answer else []
            if marks is not None:
                think_end = len(think_txt) if effort != "off" else 0
                think = token_range(tok, gen, 0, think_end, ids[base:])
                said = token_range(tok, gen, a0, len(gen), ids[base:])
                marks.append(None if think is None or said is None else ([base + p for p in think], [base + p for p in said]))
            if exempt is not None:
                calls_start = len(gen) - len(calls)
                extra = ((calls_start, len(gen)),) if calls else ()
                if effort != "off":
                    think_end = len(think_txt)
                    segs = ((0, think_end), (a0, calls_start))
                else:
                    segs = ((a0, calls_start),)
                exempt.extend(
                    base + p
                    for p in exempt_token_positions(tok, gen, ids[base:], extra_char_spans=extra, segment_spans=segs)
                )
        piece(END, learned)
        if at_end and focus is not None and learned:
            focus["pos"].extend((len(ids) - 1, w) for w in at_end)   # the label of the end token, predicted from the state before it
        pos = b + len(END)
        k += 1
    if k != len(assist):
        raise ValueError(f"encode_conv: aligned {k}/{len(assist)} assistant turns in {ex.get('id')}")
    piece(full[pos:], False)
    if not ex.get("kd") and not any(x >= 0 for x in labels):
        raise ValueError(f"encode_conv: zero learned tokens in {ex.get('id')}")
    return (ids, labels) if len(ids) <= max_len else None


def encode_exit(tok, ex, max_len, marks=None, exempt=None):
    """(ids, labels) of a line that teaches the way out of a reasoning loop (p4_exit_build.py): the prompt as the chat
    template renders it, with the answer's head; then "prefix" - the model's own reasoning up to where a sentence has come
    three times, which is not learned (the loop is not what to teach); then "learn" - what it says next: the sentences that
    notice the circle and settle the matter, the end of the thinking, the answer - and the end token, learned"""
    tools = ex["tools"] if isinstance(ex.get("tools"), list) else ([WRITE] if ex.get("tools") else None)
    msgs, _ = _normalize_chat_messages(ex["turns"], effort=ex["effort"], preserve=True)
    try:
        text = tok.apply_chat_template(
            msgs, tools=tools, add_generation_prompt=True, tokenize=False, reasoning_effort=ex["effort"], preserve_thinking=True
        )
    except TypeError:
        text = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False, reasoning_effort=ex["effort"])
    if not text.endswith(HEAD):
        sys.exit("an exit line whose prompt does not end in the head: %s" % ex.get("id"))
    prefix_txt = ex["prefix"]
    learn_txt = ex["learn"]
    if prefix_txt and learn_txt and not prefix_txt[-1].isspace() and not learn_txt[0].isspace():
        learn_txt = NL + learn_txt
    pre_ids = tok(text, add_special_tokens=False)["input_ids"] + tok(prefix_txt, add_special_tokens=False)["input_ids"]
    end_ids = tok(END, add_special_tokens=False)["input_ids"]
    if marks is not None and "</think>" in learn_txt:
        before, sep, after = learn_txt.partition("</think>")
        b_ids = tok(before + sep, add_special_tokens=False)["input_ids"]
        a_ids = tok(after, add_special_tokens=False)["input_ids"]
        learned = b_ids + a_ids + end_ids
        ans_start = len(pre_ids) + len(b_ids)
        ans_end = ans_start + len(a_ids)
        if len(pre_ids) + len(learned) <= max_len:
            marks.append((None, list(range(ans_start, ans_end))))
            if exempt is not None:
                exempt.extend(len(pre_ids) + p for p in exempt_token_positions(tok, before + sep, b_ids))
                exempt.extend(ans_start + p for p in exempt_token_positions(tok, after, a_ids))
    else:
        l_ids = tok(learn_txt, add_special_tokens=False)["input_ids"]
        learned = l_ids + end_ids
        if exempt is not None and len(pre_ids) + len(learned) <= max_len:
            exempt.extend(len(pre_ids) + p for p in exempt_token_positions(tok, learn_txt, l_ids))
    ids = pre_ids + learned
    return (ids, [-100] * (len(ids) - len(learned)) + learned) if len(ids) <= max_len else None


def head_edit(head, scale):
    """(A, B, scale) of a LoRA on the output head that was not trained: the edit a round trains under, frozen.  A is
    [r, hidden], B [vocabulary, r]; scale is alpha / r times the strength asked (merge_lora_gguf.py's)"""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(head, "adapter_config.json"), encoding="utf-8"))
    ad = load_file(os.path.join(head, "adapter_model.safetensors"))
    if len(ad) != 2:
        raise ValueError("%d tensors in it: a LoRA on the output head alone has two" % len(ad))
    a_key = next(k for k in ad if k.endswith("lora_A.weight"))
    b_key = a_key[:-len("lora_A.weight")] + "lora_B.weight"
    return ad[a_key], ad[b_key], float(cfg["lora_alpha"]) / float(cfg["r"]) * scale


SCRIPTS = {"hangul": "[\uac00-\ud7af]", "kana": "[\u3040-\u30ff]", "hanzi": "[\u3400-\u4dbf\u4e00-\u9fff]", "thai": "[\u0e00-\u0e7f]",
           "arabic": "[\u0600-\u06ff\u0750-\u077f]", "devanagari": "[\u0900-\u0963\u0966-\u097f]", "cyrillic": "[\u0400-\u052f]",
           "greek": "[\u0370-\u03ff\u1f00-\u1fff]"}
LATIN = "[A-Za-z\u00c0-\u024f\u1e00-\u1eff]"
SPECIAL_TOK = r"^<(?:\|[^|]+\||/?(?:think|tool_call|tool_response))>$"
GROUPS = ("latin", "han", "kana", "hangul", "cyrillic", "arabic", "thai", "devanagari", "greek")


ENGLISH_SHORT = ("am", "is", "to", "of", "in", "on", "at", "by", "or", "as", "be", "do", "if", "it", "so", "we", "an", "no", "up", "me", "us")


def script_ban_tables(weights):
    """(group_of, foreign, english) of the vocabulary for the script-ban loss, out of the checkpoint's token texts
    (token-texts.json): group_of [v] an int64 - the one script a token writes (0 Latin letters, 1 Han, 2 Kana, 3 Hangul,
    4 Cyrillic, 5 Arabic, 6 Thai, 7 Devanagari, 8 Greek; a token with Han and Kana letters counts as Han), -1 where no
    one script is to be read (special/control tokens such as <|im_end|>, </think>, <tool_call>, punctuation, digits,
    whitespace); foreign [9, v] a bool - the tokens with letters of a script that group never writes (single-letter
    Greek math symbols like alpha/pi/delta are not marked foreign to non-Greek scripts, while 2+ letter Greek tokens
    are); english [v] a bool - the tokens that are an English word in small letters (or capitalized)."""
    import re
    texts = json.load(open(os.path.join(weights, "token-texts.json"), encoding="utf-8"))
    special = [bool(re.match(SPECIAL_TOK, t)) for t in texts]
    has = {k: [bool(re.search(cl, t)) and not special[i] for i, t in enumerate(texts)] for k, cl in SCRIPTS.items()}
    has["latin"] = [bool(re.search(LATIN, t)) and not special[i] for i, t in enumerate(texts)]
    greek_rx = re.compile(SCRIPTS["greek"])
    greek_multi = [len(greek_rx.findall(t)) >= 2 and not special[i] for i, t in enumerate(texts)]
    _here = os.path.dirname(os.path.abspath(__file__))
    simp_path = os.path.join(_here, "assets", "zh_simplified_only.json")
    if not os.path.isfile(simp_path):
        simp_path = os.path.join(_here, "zh_simplified_only.json")
    simp_cps = set(json.load(open(simp_path, encoding="utf-8"))) if os.path.isfile(simp_path) else set()
    zh_simp_only = [bool(simp_cps) and any(ord(ch) in simp_cps for ch in t) and not special[i] for i, t in enumerate(texts)]
    bopomofo_rx = re.compile("[\u3100-\u312f\u31a0-\u31bf]")
    has_bopomofo = [bool(bopomofo_rx.search(t)) and not special[i] for i, t in enumerate(texts)]
    v = len(texts)
    group_of = torch.full((v,), -1, dtype=torch.long)
    foreign = torch.zeros(len(GROUPS), v, dtype=torch.bool)
    base_non_latin = ("hangul", "kana", "hanzi", "thai", "arabic", "devanagari", "cyrillic")
    non_latin_all = [any(has[k][i] for k in base_non_latin) or has["greek"][i] for i in range(v)]
    non_latin_foreign = [any(has[k][i] for k in base_non_latin) or greek_multi[i] for i in range(v)]
    for i in range(v):
        if special[i]:
            continue
        h, k = has["hanzi"][i], has["kana"][i]
        if h:
            group_of[i] = 1
        elif k:
            group_of[i] = 2
        else:
            for gid, name in ((3, "hangul"), (4, "cyrillic"), (5, "arabic"), (6, "thai"), (7, "devanagari")):
                if has[name][i]:
                    group_of[i] = gid
                    break
            else:
                # Only 2+ letter Greek tokens belong to group 8; single Greek symbols (μ in μ's, α, β, π, Ω, Δ) stay
                # neutral (-1) so they never trigger script-ban either as target or as context in any language.
                if greek_multi[i]:
                    group_of[i] = 8
                elif has["latin"][i] and not non_latin_foreign[i]:
                    group_of[i] = 0
    alone = {name: [has[name][i] and not has["hanzi"][i] and not has["kana"][i] for i in range(v)]
             for name in ("hangul", "cyrillic", "arabic", "thai", "devanagari", "greek")}
    han_or_kana = [has["hanzi"][i] or has["kana"][i] for i in range(v)]
    for gid, name in enumerate(GROUPS):
        if gid == 0:
            row = non_latin_foreign
        elif gid == 1:
            row = [non_latin_foreign[i] and not han_or_kana[i] for i in range(v)]
        elif gid == 2:
            # Japanese (kana + promoted Japanese Kanji): ban non-CJK scripts AND Simplified-Chinese-only Hanzi / Bopomofo
            row = [(non_latin_foreign[i] and not han_or_kana[i]) or zh_simp_only[i] or has_bopomofo[i] for i in range(v)]
        elif gid == 8:
            row = [any(has[k][i] for k in base_non_latin) for i in range(v)]
        else:
            row = [non_latin_foreign[i] and not alone[name][i] for i in range(v)]
        foreign[gid] = torch.tensor(row)
    word = re.compile(r" ?([a-z]+)")
    english = []
    for i, t in enumerate(texts):
        if special[i]:
            english.append(False)
            continue
        m = word.fullmatch(t)
        english.append(bool(m) and (len(m.group(1)) >= 3 or m.group(1) in ENGLISH_SHORT))
    # a word with its first letter a capital where the word in small letters is one of them (Delivery, Coming: an English
    # word that begins a sentence inside another language); a name or an acronym in capitals is not among them
    index = {t: i for i, t in enumerate(texts)}
    capital = re.compile(r" ?([A-Z][a-z]+)")
    for i, t in enumerate(texts):
        if special[i]:
            continue
        m = capital.fullmatch(t)
        if m and not english[i]:
            j = index.get((" " if t.startswith(" ") else "") + m.group(1).lower())
            if j is not None and english[j]:
                english[i] = True
    return group_of, foreign, torch.tensor(english)


def kl_token_loss(logits, ref_logits, mode="forward"):
    """Exact full-vocabulary per-token KL divergence between policy LOGITS [C, V] and frozen reference REF_LOGITS [C, V].
    - forward: KL(p_ref || p_theta) = sum(p_ref * log p_ref) + lse(logits) - sum(p_ref * logits)
      (mode-covering: prevents entropy collapse and keeps stock stopping/path/register policies alive without
      materializing log_softmax(logits) or a second [C, V] autograd tensor).
    - reverse: KL(p_theta || p_ref) = sum(p_theta * (log p_theta - log p_ref))."""
    with torch.no_grad():
        ref_lse = torch.logsumexp(ref_logits, dim=-1, keepdim=True)
        ref_logp = ref_logits - ref_lse
        if mode == "forward":
            ref_p = ref_logp.exp()
            ref_neg_h = (ref_p * ref_logp).sum(dim=-1)
            del ref_logp, ref_lse
    if mode == "forward":
        return ref_neg_h + torch.logsumexp(logits, dim=-1) - (ref_p * logits).sum(dim=-1)
    logp = F.log_softmax(logits, dim=-1)
    return (logp.exp() * (logp - ref_logp)).sum(dim=-1)


def ban_term(log_mass, lse, eps, form, summed=True):
    """the script-ban loss of the positions it is taken at, summed, from the log of the banned mass there (LOG_MASS - LSE):
    a hinge on the log of it over the margin eps - what is under costs nothing, and over it the push is the same whether
    the mass is a hair over or a hundred times (a floor is driven down as hard as a spike); a hinge squared - the push
    grows with the spike in nats over the margin, and is small a hair over; or the unlikelihood of the mass itself over
    the margin, -log(1 - (P - eps)) - a push in proportion to the mass (Welleck et al. 2020), which at a mass near
    the margin is that mass times a hinge's.  Not SUMMED: a value a position, for a weight a position"""
    if form == "unlike":
        over = (log_mass - lse).exp() - eps
        t = -torch.log1p(-over.clamp(0.0, 1.0 - 1e-6))
    else:
        over = (log_mass - lse - math.log(eps)).clamp_min(0)
        t = 0.5 * over * over if form == "square" else over
    return t.sum() if summed else t


def script_ban_loss(logits, want, group_of, foreign, eps, english=None, form="hinge", detach=False, pos_w=None, word_w=None, g_override=None, eos_id=None):
    """the script-ban loss of a chunk's tokens, summed; how many tokens carry it; and the English part of it, summed:
    where a token of one script is to come, the probability of a token of a script that one never writes, brought under
    EPS and no further (a hinge: what is under it costs nothing, so the model keeps a Chinese name in brackets or a Latin
    acronym where it belongs).  Not taken where the learned text itself goes on with a token of the banned set - a quote
    of the source in an English reasoning, a term kept in English: there the cross-entropy is alone, for a hinge that
    weighs more than it would win there and the model would unlearn what the text keeps (the round p4s was trained
    without this).  With ENGLISH (the table's row of the English words) the same hinge on those tokens
    where a token of a script other than Latin is to come - a part of its own, on the same condition.
    POS_W, WORD_W: a weight a position (aligned with WANT; ones where None) - the hinge of an answer's tokens weighed
    against a reasoning's (loss_of, --script-ban-answer): a position's term is multiplied by it, and its gradient too.
    DETACH (--script-ban-detach): the log of the banned mass is taken over a sum over every token whose allowed part is
    held fast - the same value, the same gradient on the banned tokens, and none on an allowed one.  Without it the
    hinge is the cross-entropy of the allowed set as a whole, and its gradient on an allowed token j is -(lambda - 1) p_j:
    every token the model already favours among those allowed is pushed up in proportion to its probability, the right
    one and a wrong one alike, and where a wrong one leads the right one by more than 1 / (lambda - 1) the wrong one
    gains on it - the cross-entropy is reversed (lambda 6 where the two hinges are both over the margin: a lead of 0.2 is
    enough).  The round p4t's validation loss, 0.591 against p4j's 0.495 with the exemption in, is that: the loops of
    the reasoning are its habit tokens pushed up.  The research feedback of 2026-12-08, second answer"""
    lse = torch.logsumexp(logits, dim=-1)

    def whole(of, at):
        """the log of the sum over every token at the positions AT, for the hinge on the log of the banned mass: the
        softmax's own, or - DETACH - the banned mass OF over a sum whose allowed part is held fast (the whole less the
        banned: no tensor the vocabulary wide is made for it).  The mass is held under one: at one exactly, by rounding -
        the allowed tokens a hair above nothing - the log of what is left would be void (NaN), and the loss with it.
        For the form "logit" (the log of the banned mass against the allowed, on the condition DETACH is on): the log of
        the allowed sum alone, held fast - the banned mass's logit is log Z_F - log Z_A, and its gradient on a banned
        token is p(k | F) at every mass, where the log's is (1 - P_F) p(k | F): a log hinge pushes a hair over the margin
        as hard as a spike and nothing at all at the top; the logit's pushes at the top too, never more than the weight"""
        if not detach:
            return lse[at]
        allowed = lse[at] + torch.log1p(-(of - lse[at]).exp().clamp(0.0, 1.0 - 1e-7))
        if form == "logit":
            return allowed.detach() if detach else allowed
        return torch.logaddexp(of, allowed.detach())

    total = logits.new_zeros(())
    of_english = logits.new_zeros(())
    n = 0
    n_eng = 0
    g = group_of[want] if g_override is None else g_override
    if want.numel() > 1:
        nxt = foreign[g[:-1].clamp_min(0), want[1:]]     # does the learned text go on with a token the script before it never writes
        if want.numel() > 2:
            # 2-token punctuation-skipping exemption: e.g. "그룹 「ラブライブ」", "명암법 (Chiaroscuro)", "문장... Ok"
            # Never bridge across <|im_end|> (row boundary in batched passes).
            neut_next = group_of[want[1:-1]] < 0
            if eos_id is not None:
                neut_next = neut_next & (want[1:-1] != eos_id)
            nxt2 = neut_next & foreign[g[:-2].clamp_min(0), want[2:]]
            nxt = nxt.clone()
            nxt[:-1] |= nxt2
    else:
        nxt = torch.zeros(0, dtype=torch.bool, device=want.device)
    if english is not None and want.numel() > 1:
        word_next = english[want[1:]]
        if want.numel() > 2:
            neut_next = group_of[want[1:-1]] < 0
            if eos_id is not None:
                neut_next = neut_next & (want[1:-1] != eos_id)
            word_next = word_next.clone()
            word_next[:-1] |= (neut_next & english[want[2:]])
    else:
        word_next = None
    for gid in g.unique().tolist():
        if gid < 0:
            continue
        rows = (g == gid).nonzero(as_tuple=True)[0]
        if pos_w is None:
            n += int(rows.numel())
        else:
            n += int((pos_w[rows] > 0).sum().item())
        if english is not None and gid != 0:
            if word_w is None:
                n_eng += int(rows.numel())
            else:
                n_eng += int((word_w[rows] > 0).sum().item())
        inside = rows < want.numel() - 1                # the last position of a chunk sees no next token: no hinge there
        exempt = ~inside
        exempt[inside] = nxt[rows[inside]]
        kept = rows[~exempt]
        if pos_w is not None and kept.numel():
            kept = kept[pos_w[kept] > 0]
        if kept.numel():
            of_foreign = torch.logsumexp(logits[kept].masked_fill(~foreign[gid], float("-inf")), dim=-1)
            t_ = ban_term(of_foreign, whole(of_foreign, kept), eps, form, pos_w is None)
            total = total + (t_ if pos_w is None else (t_ * pos_w[kept]).sum())
        if english is not None and gid != 0:            # on every position of the script, whatever the other hinge: its own condition
            exempt_words = ~inside                      # no hinge where the learned text goes on with an English word
            if word_next is not None:
                exempt_words[inside] = word_next[rows[inside]]
            kept = rows[~exempt_words]
            if word_w is not None and kept.numel():
                kept = kept[word_w[kept] > 0]
            if kept.numel():
                of_words = torch.logsumexp(logits[kept].masked_fill(~english, float("-inf")), dim=-1)
                t_ = ban_term(of_words, whole(of_words, kept), eps, form, word_w is None)
                of_english = of_english + (t_ if word_w is None else (t_ * word_w[kept]).sum())
    return total, n, of_english, n_eng


def combine_pass_losses(
    *,
    ce=None,
    n_ce=0.0,
    kl_sum=0.0,
    n_kl=0.0,
    kl_anchor=0.0,
    kl_only_sum=0.0,
    n_kl_only=0.0,
    kl_only_weight=0.0,
    banned=None,
    n_ban=0,
    ban_scale=0.0,
    words=None,
    n_eng=None,
    eng_scale=0.0,
    kd_loss=None,
    kd_norm=0.0,
    kd_weight=1.0,
):
    """Combine supervised CE + unified-denominator KL/script-ban auxiliaries + independent kl_only preservation KL.
    Normalizing all supervised terms by the single effective CE denominator `n_ce` preserves exact per-token ratios
    (KL/CE == `kl_anchor` on both `high` and `off` answers; `<think>` CE/KL == `think_ce_weight / kl_anchor`; script-ban
    per token == `ban_scale`/`eng_scale` without `n_ce/n_ban` inflation) and guarantees exact multi-pass gradient parity
    when passes inside a step are weighted by `n_ce(g) / sum_p n_ce(p)`."""
    sup_loss = None
    if ce is not None and float(n_ce) > 0.0:
        denom = float(n_ce)
        sup_loss = ce / denom
        if kl_anchor > 0.0 and n_kl > 0.0:
            sup_loss = sup_loss + float(kl_anchor) * (kl_sum / denom)
        if banned is not None and ban_scale > 0.0 and n_ban > 0:
            sup_loss = sup_loss + float(ban_scale) * (banned / denom)
        eff_n_eng = n_ban if n_eng is None else n_eng
        if words is not None and eng_scale > 0.0 and eff_n_eng > 0:
            sup_loss = sup_loss + float(eng_scale) * (words / denom)
    klo_loss = None
    if kl_only_weight > 0.0 and n_kl_only > 0.0:
        klo_loss = float(kl_only_weight) * (kl_only_sum / float(n_kl_only))
    if sup_loss is not None and kd_loss is not None and kd_norm > 0.0:
        w_kd = float(kd_norm) * float(kd_weight)
        out = (sup_loss * float(n_ce) + kd_loss * w_kd) / (float(n_ce) + w_kd)
        return out + klo_loss if klo_loss is not None else out
    if sup_loss is not None:
        return sup_loss + klo_loss if klo_loss is not None else sup_loss
    if kd_loss is not None:
        return kd_loss + klo_loss if klo_loss is not None else kd_loss
    if klo_loss is not None:
        return klo_loss
    raise ValueError("combine_pass_losses: pass has neither supervised CE, kl_only, nor KD tokens")


def ban_banner(a, group_of, foreign, english):
    """what is printed when the script-ban loss goes on: its weights - in a reasoning, and in an answer where they differ
    (--script-ban-answer) - and the tables.  A function of its own, that it can be read without the model: written inline
    it stopped the round p4w's smoke run (one argument more than the format took)"""
    eng_on = a.script_ban_english > 0 or a.script_ban_english_answer > 0
    said = ""
    if a.script_ban_answer != a.script_ban or (eng_on and a.script_ban_english_answer != a.script_ban_english):
        said = "; in an answer at %.2f%s" % (a.script_ban_answer, ", the English words at %.2f" % a.script_ban_english_answer if eng_on else "")
    return "the script-ban loss on, at %.2f (under %.0e%s%s%s%s): the tokens with letters of a script a group never writes: %s" % (
        a.script_ban, a.script_ban_eps, "; the English words at %.2f" % a.script_ban_english if eng_on else "",
        "" if a.script_ban_form == "hinge" else "; %s" % a.script_ban_form, said,
        "; the allowed part of its normalizer held fast (no push on an allowed token)" if a.script_ban_detach else "",
        ", ".join("%s %d" % (g, int(foreign[i].sum())) for i, g in enumerate(GROUPS)))


def plan_epoch(data, accum, batch, token_cap, bucket, kl_only_rows=None, kl_only_per_step=1):
    """the optimizer steps of one epoch over the examples, each the list of its passes: the step's examples sorted by
    length and cut into passes of up to `batch` examples that padded stay under `token_cap` tokens; with --bucket the
    examples sorted by length and shuffled inside windows of bucket x accum examples, so that a step's examples are of
    much the same length and little of a padded pass is padding, the steps themselves shuffled.
    When `kl_only_rows` is non-empty and `kl_only_per_step > 0`, `kl_only` preservation anchors are stratified evenly
    into every supervised optimizer step as dedicated pass(es) (preventing pure-kl_only AdamW oscillation and avoiding
    padding short translation rows to long coding/agentic anchor lengths)."""
    def pack_group(seq):
        groups, group = [], []
        for k in sorted(seq, key=lambda m: len(data[m][0])):
            if group and (len(group) == batch or (len(group) + 1) * len(data[k][0]) > token_cap):
                groups.append(group)
                group = []
            group.append(k)
        if group:
            groups.append(group)
        return groups

    def steps_of(seq):
        for b in range(0, len(seq), accum):
            yield pack_group(seq[b:b + accum])

    klo_set = set(kl_only_rows or ()) if kl_only_per_step > 0 else set()
    sup_seq = [i for i in range(len(data)) if i not in klo_set]
    klo_seq = [i for i in range(len(data)) if i in klo_set]
    if not sup_seq:
        sup_seq, klo_seq = klo_seq, []
    if bucket <= 1:
        random.shuffle(sup_seq)
        out = list(steps_of(sup_seq))
    else:
        w = bucket * accum
        ordered = sorted(sup_seq, key=lambda m: len(data[m][0]))
        out = []
        for i in range(0, len(ordered), w):
            block = ordered[i:i + w]
            random.shuffle(block)
            out += list(steps_of(block))
        random.shuffle(out)
    if klo_seq and kl_only_per_step > 0 and out:
        pool = list(klo_seq)
        random.shuffle(pool)
        cur = 0
        for step_passes in out:
            picked = []
            for _ in range(int(kl_only_per_step)):
                if cur >= len(pool):
                    random.shuffle(pool)
                    cur = 0
                picked.append(pool[cur])
                cur += 1
            step_passes.extend(pack_group(picked))
    return out


def dry_run(a, tok, data, kd_of, rows, long, unmatched, exempt_of=None, focus_of=None, exit_rows=None, dropped_by_group=None, kl_only_rows=None, think_of=None):     # rows: the lines kept, in the order of data
    """--dry-run: everything checked that can be checked without the model - the lines, the teacher's signals, the
    checkpoint gone on from, the validation file, the output folder - and the plan printed with its cost; exits 1 on
    anything that would waste the run"""
    bad, warn = [], []

    def fail(text):
        bad.append(text)

    def caution(text):
        warn.append(text)

    if not data:
        fail("no line is left to learn")
    groups, learned_by = {}, {}
    for k, (ids, lab) in enumerate(data):
        r = rows[k]
        g = r.get("group", r.get("id", "?")).split("-")[0]
        groups[g] = groups.get(g, 0) + 1
        learned_by[g] = learned_by.get(g, 0) + (len(kd_of[k]["ids"]) if k in kd_of else sum(1 for x in lab if x >= 0))
    if long > 0.03 * max(1, len(rows)):
        fail("%d of %d lines are longer than --max-len %d and would be dropped" % (long, len(rows), a.max_len))
    if dropped_by_group:
        for grp_name, n_drop in sorted(dropped_by_group.items()):
            if n_drop <= 0:
                continue
            n_kept = sum(1 for r in rows if (r.get("group") or "?") == grp_name)
            tot_grp = n_kept + n_drop
            if n_drop > 0.10 * max(1, tot_grp):
                fail("group `%s` lost %d/%d (%.0f%%) lines to --max-len %d" % (grp_name, n_drop, tot_grp, 100.0 * n_drop / tot_grp, a.max_len))
    if unmatched > 0.03 * max(1, sum(1 for r in rows if r.get("kd"))):
        fail("%d distillation lines would be left out: their tokens are not found in the line" % unmatched)
    k_of, judged = None, {"translation": 0, "original": 0}
    for k, r in enumerate(rows):
        if k in kd_of:
            judged["original" if r["group"].startswith("self-") else "translation"] += len(kd_of[k]["ids"])
            t = kd_of[k]
            if not (len(t["ids"]) == len(t["logp"]) == t["toplogp"].shape[0] == t["top"].shape[0]):
                fail("line %s: the teacher's signals are not one per token" % r["id"])
            k = int(t["top"].shape[1])
            if k_of is None:
                k_of = k
            elif k != k_of:
                fail("line %s: the teacher's best-k is %d, %d in the others - they cannot be concatenated" % (r["id"], k, k_of))
            if not (torch.isfinite(t["logp"]).all() and torch.isfinite(t["toplogp"]).all() and (t["logp"] <= 0).all() and (t["toplogp"][:, 0] <= 1e-4).all()):
                fail("line %s: a signal is not a finite log-probability" % r["id"])
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids):
        caution("%d lines share an id with another (meant, where a line is put in several times?)" % (len(ids) - len(set(ids))))
    if a.val:
        try:
            vrows = [json.loads(l) for l in open(a.val, encoding="utf-8") if l.strip()]
            vdrop = sum(1 for r in vrows if (encode_exit(tok, r, a.max_len) if "prefix" in r else encode_conv(tok, r, a.max_len) if "turns" in r else encode(tok, r, a.max_len)) is None)
            if not vrows:
                fail("the validation file has no line")
            print("validation: %d lines, %d of them longer than --max-len (asked without their loss)" % (len(vrows), vdrop))
        except (OSError, ValueError) as ex:
            fail("the validation file %s: %r" % (a.val, ex))
    if a.resume:
        try:
            cfg = json.load(open(os.path.join(a.resume, "adapter_config.json"), encoding="utf-8"))
            from safetensors import safe_open
            with safe_open(os.path.join(a.resume, "adapter_model.safetensors"), framework="pt") as fh:
                keys = list(fh.keys())
                rank = fh.get_slice(next(k for k in keys if "lora_A" in k)).get_shape()[0]     # lora_A is [r, in]
            if int(cfg.get("r", rank)) != a.rank or int(cfg.get("lora_alpha", a.alpha)) != a.alpha:
                fail("the checkpoint %s is rank %s alpha %s; this run says --rank %d --alpha %d" % (a.resume, cfg.get("r"), cfg.get("lora_alpha"), a.rank, a.alpha))
            if bool(cfg.get("use_rslora", False)) != bool(a.rslora):
                fail("the checkpoint %s has use_rslora=%s; this run says --rslora=%s" % (a.resume, cfg.get("use_rslora", False), a.rslora))
            has_head = any("lm_head" in k and "lora_A" in k for k in keys)
            if has_head == bool(a.no_lm_head):
                fail("the checkpoint %s %s lm_head LoRA; this run says --no-lm-head=%s" % (a.resume, "has" if has_head else "has no", a.no_lm_head))
            if not any("lora_A" in k for k in keys):
                fail("the checkpoint %s holds no LoRA tensor" % a.resume)
            print("gone on from %s: rank %d, alpha %d, rslora=%s, lm_head=%s, %d tensors" % (
                a.resume, rank, int(cfg.get("lora_alpha", a.alpha)), bool(cfg.get("use_rslora", False)), has_head, len(keys)))
        except Exception as ex:  # noqa: BLE001 - anything wrong there is a reason not to start
            fail("the checkpoint to go on from (%s): %r" % (a.resume, ex))
    if os.path.isdir(os.path.join(a.out, "final")):
        fail("%s/final is there already: another run's last checkpoint (give this run its own --out)" % a.out)
    if os.path.isfile(os.path.join(a.out, "log.jsonl")):
        caution("%s/log.jsonl is there already: an earlier run wrote there" % a.out)
    if a.head_edit:
        try:
            A, B, s = head_edit(a.head_edit, a.head_scale)
            print("the head edit: %s, A %s, B %s, at %.3f - in the model, frozen, while it trains" % (a.head_edit, tuple(A.shape), tuple(B.shape), s))
        except Exception as ex:  # noqa: BLE001 - anything wrong there is a reason not to start
            fail("the head edit (%s): %r" % (a.head_edit, ex))
    if a.script_ban > 0 or a.script_ban_answer > 0:
        eng_on = a.script_ban_english > 0 or a.script_ban_english_answer > 0
        try:
            group_of, foreign, english = script_ban_tables(a.weights)
            klo_set_dry = set(kl_only_rows or ())
            learned = sum(sum(1 for x in lab if x >= 0) for j, (_, lab) in enumerate(data) if j not in klo_set_dry)
            carrying = sum(int((group_of[torch.tensor([x for x in lab if x >= 0], dtype=torch.long)] >= 0).sum()) for j, (_, lab) in enumerate(data) if j not in klo_set_dry)
            print("the script-ban loss at %.2f (under %.0e%s): %d of %d learned tokens carry it; the tokens with letters of a script a group never writes: %s%s" % (
                a.script_ban, a.script_ban_eps, "; and at %.2f on the English words" % a.script_ban_english if eng_on else "", carrying, learned,
                ", ".join("%s %d" % (g, int(foreign[i].sum())) for i, g in enumerate(GROUPS)),
                "; English words %d" % int(english.sum()) if eng_on else ""))
            if a.script_ban_answer != a.script_ban or (eng_on and a.script_ban_english_answer != a.script_ban_english):
                print("  and in an answer: the script-ban at %.2f%s" % (a.script_ban_answer, ", the English words at %.2f" % a.script_ban_english_answer if eng_on else ""))
            if exempt_of:
                print("  exempted (<tool_call> + fenced code): %d tokens across %d lines" % (sum(len(v) for v in exempt_of.values()), len(exempt_of)))
        except Exception as ex:  # noqa: BLE001
            fail("the script-ban loss: %r" % ex)
    from refinedml.train.router_lora import parse_target_list

    targets = parse_target_list(getattr(a, "targets", ""), TARGETS, no_lm_head=a.no_lm_head)
    scale_eff = float(a.alpha) / (float(a.rank) ** 0.5 if a.rslora else float(a.rank))
    rtr_info = f" router_lora=r{a.router_lora_rank}/a{a.router_lora_alpha:g}(x{a.router_lr_mult:g})" if getattr(a, "router_lora_rank", 0) > 0 else ""
    print("LoRA: r=%d alpha=%d rslora=%s (scale %.2f) targets=%s%s" % (a.rank, a.alpha, a.rslora, scale_eff, targets, rtr_info))
    if a.kl_anchor > 0:
        klo_set_dry = set(kl_only_rows or ())
        n_learn_tot = sum(sum(1 for x in lab if x >= 0) for j, (_, lab) in enumerate(data) if j not in klo_set_dry)
        n_exit_tok = sum(sum(1 for x in data[j][1] if x >= 0) for j in (exit_rows or ()) if j not in klo_set_dry)
        n_foc_tok = sum(len(v) for j, v in (focus_of or {}).items() if j not in (exit_rows or ()) and j not in klo_set_dry) if a.kl_exempt_focus else 0
        n_th_tok = sum(len(v) for j, v in (think_of or {}).items() if j not in (exit_rows or ()) and j not in klo_set_dry) if a.think_kl_weight == 0.0 else 0
        print("KL anchor: %.3f (%s), exempt_focus=%s, exempt_think=%d tok, exempt_exit_rows=%d (%d tok), exempt_focus_tok=%d, active_kl_tok~%d/%d" % (
            a.kl_anchor, a.kl_mode, a.kl_exempt_focus, n_th_tok, len(exit_rows or ()), n_exit_tok, n_foc_tok,
            max(0, n_learn_tot - n_exit_tok - n_foc_tok - n_th_tok), n_learn_tot))
    if kl_only_rows:
        n_klo_tok = sum(sum(1 for x in data[j][1] if x >= 0) for j in kl_only_rows)
        print("kl_only preservation anchors: %d rows (%d learned tok), weight=%.3f, %d/step (stratified, CE=0, script_ban=OFF)" % (
            len(kl_only_rows), n_klo_tok, a.kl_only_weight, a.kl_only_per_step))
    if a.think_ce_weight != 1.0 or a.think_kl_weight != 1.0:
        print("think weights: think_ce_weight=%.3f, think_kl_weight=%.3f (unified n_ce denominator)" % (a.think_ce_weight, a.think_kl_weight))
    p = plan_epoch(data, a.accum, a.batch, a.token_cap, a.bucket, kl_only_rows=kl_only_rows, kl_only_per_step=a.kl_only_per_step)
    passes = [g for st in p for g in st]
    real = sum(len(data[j][0]) for g in passes for j in g)
    padded = sum(len(g) * max(len(data[j][0]) for j in g) for g in passes)
    widest = max((max(len(data[j][0]) for j in g) for g in passes), default=0)
    alone_long = sum(1 for g in passes if len(g) == 1 and len(data[g[0]][0]) > 6000)
    if not p:
        fail("the plan has no step")
    if alone_long:
        caution("%d passes hold one example of more than 6,000 tokens alone (the memory's tightest moments)" % alone_long)
    print("lines by kind: %s" % dict(sorted(groups.items())))
    print("learned tokens by kind: %s" % dict(sorted(learned_by.items())))
    print("tokens judged, by teacher: %s" % judged)
    print("the plan: %d optimizer steps over %d examples, %d passes; %d real tokens in %d padded positions (padding %.2f); the widest pass %d tokens; the longest example %d tokens" % (
        len(p), len(data), len(passes), real, padded, padded / max(1, real), widest, max((len(x) for x, _ in data), default=0)))
    print("at the 110 tokens a second the Spark has done so far: about %.0f minutes (%.1f hours) of training" % (real / 110 / 60, real / 110 / 3600))
    for text in warn:
        print("CAUTION: " + text)
    for text in bad:
        print("FAIL: " + text)
    print("DRY RUN FAILED (%d)" % len(bad) if bad else "DRY RUN OK", flush=True)
    if bad:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights", nargs="?")
    ap.add_argument("train", nargs="?")
    ap.add_argument("--val")
    ap.add_argument("--eval-val", action="append", help="with --eval-only: one or more validation jsonl files evaluated in a single model load")
    ap.add_argument("--out")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--bench", type=int, help="run this many optimizer steps, print the speed, save nothing")
    ap.add_argument("--profile", help="no training: the optimizer steps that hold the passes I,J,... of the plan (numbers of the plan_epoch order) run once "
                                       "each as training runs them - a forward and a backward for every pass, the step's update too - timed part by "
                                       "part, and once more under the kernel profiler (the kernels and the operations by the time they take)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--experts", choices=("bf16", "int8"), default="int8", help="the routed experts in bf16 or in int8 rows")
    ap.add_argument("--mem-cap", type=float, default=0.85, help="the share of the device's memory the run may take; past it a step fails instead of taking the machine down")
    ap.add_argument("--batch", type=int, default=1, help="examples a pass, the shorter the more: a pass is seconds whatever its length")
    ap.add_argument("--token-cap", type=int, default=8192, help="padded positions a pass may hold at most")
    ap.add_argument("--bucket", type=int, default=0, help="with N above 1: the examples sorted by length and shuffled inside windows of N x accum, so that a step's examples are of much the same length")
    ap.add_argument("--ngram", choices=("cuda", "cpu", "file"), default="cuda", help="where the n-gram table waits: on the host 20 GiB are left to the device (cpu, or file: mapped from two files next to the checkpoint, which the page cache gives up under pressure) - file with the experts in bf16")
    ap.add_argument("--head-chunk", type=int, default=1024, help="learned tokens a chunk of the head's logits (0: all of a pass at once)")
    ap.add_argument("--kd-weight", type=float, default=1.0, help="what the on-policy distillation lines weigh against the others, a token for a token")
    ap.add_argument("--kd-conf", type=float, default=0.0, help="a judged token weighs its teacher's certainty (the probability of its best token) to this power: 0 every token alike, 2 where the teacher is sure counts, where it guesses hardly")
    ap.add_argument("--dry-run", action="store_true", help="check the lines, the signals, the checkpoint and the output folder, print the plan and its cost, and stop before the model is loaded (exit 1 when something would waste the run)")
    ap.add_argument("--check-kd", action="store_true", help="on a few distillation lines: the model's own log p of its answer tokens read off the states the loss uses and off their neighbours, then go on")
    ap.add_argument("--resume", help="a saved adapter directory (RUNDIR/step-N) to go on from, with the optimizer and the schedule from the start")
    ap.add_argument("--check-head", action="store_true", help="the chunked head against the whole one on a few examples, then train")
    ap.add_argument("--head-edit", help="a LoRA on the output head that was not trained (a directory with adapter_model.safetensors and adapter_config.json): "
                                        "in the model, frozen, while it trains - the edit the round will be served under, so that what it learns stands with it")
    ap.add_argument("--head-scale", type=float, default=1.0, help="that edit's strength on top of alpha / r")
    ap.add_argument("--static-edit", default="", help="a JSON of static weight edits against loops (refinedml.train.static_edit; the file the served trunk is "
                                                     "baked with): in the weights, frozen, while it trains - loop heads' readout columns and router rows scaled")
    ap.add_argument("--script-ban", type=float, default=0.0, help="the weight of the script-ban loss beside the cross-entropy: where a token of one script is to come, the "
                                                                 "probability of a token of a script that one never writes (the LoRA learns what the head edit overrides; no head edit then)")
    ap.add_argument("--script-ban-eps", type=float, default=1e-3, help="that probability is brought under this and no further")
    ap.add_argument("--script-ban-english", type=float, default=0.0, help="the weight of the same hinge on the tokens of the English words, where a token of a "
                                                                         "script other than Latin is to come and the learned text does not go on with one")
    ap.add_argument("--script-ban-answer", type=float, default=None, help="the weight of the script-ban loss at the tokens of an answer (a learned turn's after "
                                                                          "the end of its thinking, tool calls with them): --script-ban where not given.  A hinge of one weight in the "
                                                                          "reasoning and a stronger one in the answer - a strong one in the reasoning pushes its habit tokens up "
                                                                          "(the bloat and the loops of the rounds p4s and p4t: the gradient -(lambda - 1) p on an allowed token)")
    ap.add_argument("--script-ban-english-answer", type=float, default=None, help="the like for the hinge on the English words: --script-ban-english in an answer where not given")
    ap.add_argument("--focus-weight", type=float, default=1.0, help="what a token weighs in the cross-entropy where it lies in a learned turn's \"focus\" ranges "
                                                                  "(letters of its answer: the words a teacher put right in the model's own draft), times what the range itself "
                                                                  "asks (its third element, scripts/p4_focus.py --by-kind; 1.0 where it says nothing); 1: the ranges weigh as the rest")
    ap.add_argument("--selftest", action="store_true", help="check the batched experts against the loop and time both, then exit")
    ap.add_argument("--parity", action="store_true", help="the losses of a few examples alone against the same in padded passes, then exit")
    ap.add_argument("--eval-only", action="store_true", help="no training: the cross-entropy of --resume's adapter (the original model without "
                                                          "--resume) on --val's lines, printed as at a round's end and by kind of line, then exit")
    ap.add_argument("--script-ban-form", choices=("hinge", "square", "unlike", "logit"), default="hinge", help="the shape of the script-ban loss over its margin: a hinge on the log of the "
                                                    "banned mass (the same push a hair over the margin as at a spike, and nothing at the top), that hinge squared (the push "
                                                    "grows with the spike), the unlikelihood of the mass itself (the push in proportion to the mass), or a hinge on the "
                                                    "logit of the mass with --script-ban-detach (the push p(k | F) at every mass: ban_term, script_ban_loss's whole)")
    ap.add_argument("--script-ban-detach", action="store_true", help="the script-ban loss pushes the banned tokens down and none of the allowed ones up (the "
                                                     "allowed part of its normalizer held fast: script_ban_loss, DETACH) - without it every token the model "
                                                     "already favours among the allowed ones is pushed up in proportion to its probability, the wrong ones too")
    ap.add_argument("--diag", action="append", help="with --eval-only: a file of lines to read under the adapter for the probability of the other "
                                                    "scripts' tokens at every token of a script (forb_diag); once for every file")
    ap.add_argument("--diag-limit", type=int, default=0, help="only the first N lines of a --diag file")
    ap.add_argument("--diag-batch", type=int, default=1, help="lines of a --diag file in a pass: 1, a line alone as the validation reads it (with the "
                                                     "experts in int8, the evaluation's way, a padded pass of four ran out of memory on the Spark: 9 GiB for "
                                                     "one expert's slab)")
    ap.add_argument("--checkpoint", action="store_true", help="start every pass with gradient checkpointing enabled (avoids wasted uncheckpointed OOM attempts)")
    ap.add_argument("--no-lm-head", action="store_true", help="freeze lm_head (exclude lm_head from LoRA targets)")
    ap.add_argument("--targets", default="", help="comma-separated LoRA target suffixes or regexes (e.g. self_attn.o_proj,self_attn.q_proj,linear_attn.out_proj,shared_expert.gate_proj,shared_expert.up_proj,shared_expert.down_proj)")
    ap.add_argument("--router-lora-rank", type=int, default=0, help="attach low-rank Router LoRA onto mlp.gate (Qwen4MoeTextTopKRouter); 0 disables")
    ap.add_argument("--router-lora-alpha", type=float, default=4.0, help="alpha for mlp.gate Router LoRA")
    ap.add_argument("--router-lora-layers", default="", help="optional layer range/list for Router LoRA (e.g. '12..39'; empty = all 40 layers)")
    ap.add_argument("--router-lr-mult", type=float, default=0.25, help="LR multiplier for mlp.gate Router LoRA params relative to --lr")
    ap.add_argument("--rslora", action="store_true", help="enable rank-stabilized LoRA scaling (alpha / sqrt(r))")
    ap.add_argument("--exempt-tool-calls", action=argparse.BooleanOptionalAction, default=True,
                    help="exempt tokens inside <tool_call>...</tool_call> and fenced code blocks (```...```) from script-ban losses (default: True)")
    ap.add_argument("--kl-anchor", type=float, default=0.0,
                    help="selective reference-model KL anchor weight against base stock weights via disable_adapter() (0.0 disables)")
    ap.add_argument("--kl-mode", choices=("forward", "reverse"), default="forward",
                    help="KL direction: forward KL(p_ref || p_theta) is mode-covering (default); reverse KL(p_theta || p_ref) is mode-seeking")
    ap.add_argument("--kl-exempt-focus", action=argparse.BooleanOptionalAction, default=True,
                    help="set KL weight to 0 on teacher-edited focus spans (and always on loop-exit antidote rows) so stock does not fight teacher edits (default: True)")
    ap.add_argument("--think-ce-weight", type=float, default=1.0,
                    help="CE weight on <think> tokens (0.0-1.0; default 1.0). 0.0 eliminates off-policy CoT CE completely.")
    ap.add_argument("--think-kl-weight", type=float, default=1.0,
                    help="Relative KL weight on <think> tokens under unified n_ce denominator (default 1.0; e.g. 0.15 balances long <think> KL with answer KL).")
    ap.add_argument("--kl-only-weight", type=float, default=0.5,
                    help="Forward-KL weight for `kl_only=true` preservation anchor rows (CE=0, script_ban=OFF; default 0.5)")
    ap.add_argument("--kl-only-per-step", type=int, default=1,
                    help="number of stratified `kl_only` preservation anchors injected per optimizer step (0 disables stratification; default 1)")
    ap.add_argument("--checkpoint-above", type=int, default=0,
                    help="enable gradient checkpointing proactively whenever a pass has > N padded tokens (0 disables; avoids wasted OOM retries on wide batches)")
    ap.add_argument("--optimizer", choices=("auto", "adamw_fused", "adamw_bf16"), default="auto",
                    help="optimizer backend: auto uses AdamWBF16 (SM90/SM100/SM120/SM121 fused Triton SR) whenever any trainable param is bf16, else fused fp32 AdamW")
    ap.add_argument("--lora-dtype", choices=("fp32", "bf16"), default="fp32",
                    help="parameter dtype for PEFT LoRA weights (bf16 halves optimizer memory and pairs automatically with AdamWBF16 stochastic rounding)")
    ap.add_argument("--blackwell-fuse", action=argparse.BooleanOptionalAction, default=True,
                    help="selectively torch.compile Qwen4 RMSNorm, RMSNormGated, and 4-stream GatedResidual mHC blocks on CUDA+Triton (default: True)")
    ap.add_argument("--triton-grouped-mm", action=argparse.BooleanOptionalAction, default=None,
                    help="use zero-sync Triton grouped GEMM for frozen bf16 experts (default: auto-enabled on SM120/SM121)")
    ap.add_argument("--fla-conv1d", action=argparse.BooleanOptionalAction, default=True,
                    help="route the DeltaNet causal conv1d through fla.modules.causal_conv1d (Triton) instead of the "
                         "F.conv1d reference fallback (default: True when FLA is importable)")
    ap.add_argument("--tito-probe", action=argparse.BooleanOptionalAction, default=True,
                    help="run fail-fast startup probe verifying chat template thinking-carry and TITO prefix stability (default: True)")
    ap.add_argument("--mask-empty-think", action=argparse.BooleanOptionalAction, default=False,
                    help="a learned thinking-mode turn that carries no reasoning does not learn the tokens that close its <think> "
                         "(default: False). Rows that reason are untouched; the model is only never taught to close the thinking at once.")
    a = ap.parse_args()
    if a.script_ban_answer is None:
        a.script_ban_answer = a.script_ban
    if a.script_ban_english_answer is None:
        a.script_ban_english_answer = a.script_ban_english
    if a.selftest:
        selftest()
        return
    if not a.eval_only and not (a.weights and a.train and a.out):
        ap.error("weights, train and --out are required")
    if a.eval_only and not (a.weights and (a.val or a.eval_val or a.diag)):
        ap.error("--eval-only takes weights and --val, --eval-val or --diag")
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.join(a.weights, "tokenizer-compat"))   # the checkpoint's own tokenizer wants tiktoken
    if a.tito_probe and not a.eval_only:
        from refinedml.eval.tito_probe import probe_chat_template

        tito_rep = probe_chat_template(tok)
        print(
            "tito_probe: ok=%s effort_think=%s tool_think=%s preserve_think=%s tito_tool=%s tito_nudge=%s"
            % (
                tito_rep.ok,
                tito_rep.effort_opens_think,
                tito_rep.tool_chain_keeps_think,
                tito_rep.preserve_thinking_keeps_think,
                tito_rep.tito_tool_prefix_exact,
                tito_rep.tito_nudge_prefix_exact,
            ),
            flush=True,
        )
        if not tito_rep.ok:
            sys.exit("tito_probe failed: " + "; ".join(tito_rep.issues))
        # Verify encode_conv() matches tok.apply_chat_template() byte-for-byte across off, high, and tool-call turns
        for _probe_ex in (
            {"id": "_probe_off", "effort": "off", "turns": [{"role": "user", "content": "Hi"}, {"role": "assistant", "think": "", "answer": "Hello."}]},
            {"id": "_probe_hi", "effort": "high", "turns": [{"role": "user", "content": "Hi"}, {"role": "assistant", "think": "Plan.", "answer": "Hello."}]},
            {
                "id": "_probe_tc",
                "effort": "high",
                "tools": True,
                "turns": [
                    {"role": "user", "content": "Save"},
                    {"role": "assistant", "think": "", "answer": "", "tool_calls": [{"id": "c1", "name": "Write", "arguments": {"path": "a.txt", "content": "x"}}]},
                    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                    {"role": "assistant", "think": "Done.", "answer": "Saved."},
                ],
            },
            {
                "id": "_probe_tc_multi",
                "effort": "high",
                "tools": True,
                "turns": [
                    {"role": "user", "content": "Save two files"},
                    {
                        "role": "assistant",
                        "think": "Write both.",
                        "answer": "Writing a.txt and b.txt now.",
                        "tool_calls": [
                            {"id": "c1", "name": "Write", "arguments": {"path": "a.txt", "content": "x"}},
                            {"id": "c2", "name": "Write", "arguments": {"path": "b.txt", "content": "y"}},
                        ],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                    {"role": "tool", "tool_call_id": "c2", "content": "ok"},
                    {"role": "assistant", "think": "Both done.", "answer": "Done."},
                ],
            },
        ):
            _p_ids, _ = encode_conv(tok, _probe_ex, 2048)
            _p_msgs, _ = _normalize_chat_messages(_probe_ex["turns"], effort=_probe_ex["effort"], preserve=_probe_ex["effort"] != "off")
            _p_tools = [WRITE] if _probe_ex.get("tools") else None
            _p_ref = tok.apply_chat_template(_p_msgs, tools=_p_tools, add_generation_prompt=False, tokenize=False, reasoning_effort=_probe_ex["effort"], preserve_thinking=_probe_ex["effort"] != "off")
            _p_got = tok.decode(_p_ids, skip_special_tokens=False)
            if _p_got != _p_ref:
                sys.exit(f"encode_conv parity mismatch on {_probe_ex['id']}:\n  got={_p_got!r}\n  ref={_p_ref!r}")
        print("encode_conv_parity: ok=True (off, high, multi-turn tool_calls exact byte parity with Qwen4 chat template)", flush=True)
    rows = [] if a.eval_only else [json.loads(l) for l in open(a.train, encoding="utf-8") if l.strip()]
    if a.limit:
        rows = rows[: a.limit]
    data, kd_of, long, unmatched, kept, focus_of, unplaced = [], {}, 0, 0, [], {}, 0
    dropped_by_group = {}
    said_of = {}                                   # a line -> the positions of its learned answers' tokens (encode_conv's marks), for the hinges' weight in an answer
    think_of = {}                                  # a line -> the positions of its learned <think> tokens (encode_conv's marks), for --think-ce-weight
    exempt_of = {}                                 # a line -> sorted token positions inside <tool_call> or fenced code blocks, exempted from script-ban
    exit_rows = set()                              # line indices of loop-exit antidote ("prefix") rows, exempted from stock KL anchor
    kl_only_rows = set()                           # line indices of pure Forward-KL preservation anchor rows (CE=0, script_ban=OFF)
    for r in rows:
        # where the teacher corrected the model's words (a learned turn's "focus" ranges, each with the weight it asks):
        # the positions of those tokens
        foc = {"pos": [], "lost": 0} if ("turns" in r and any(t.get("focus") for t in r["turns"] if t.get("role") == "assistant")) else None
        marks = [] if ("turns" in r and not r.get("kd")) else None
        ex_pos = [] if (a.exempt_tool_calls and "turns" in r and not r.get("kd")) else None
        ex = encode_exit(tok, r, a.max_len, marks, ex_pos) if "prefix" in r else encode_conv(tok, r, a.max_len, foc, marks, ex_pos, mask_empty_think=a.mask_empty_think) if "turns" in r else encode(tok, r, a.max_len)
        if ex is None:
            long += 1
            grp_k = r.get("group") or "?"
            dropped_by_group[grp_k] = dropped_by_group.get(grp_k, 0) + 1
            continue
        if r.get("kd"):
            # a line of on-policy distillation (teacher_score.py, p4_kd_build.py): the student's own reasoning and answer,
            # with a translation teacher's judgement on the answer's tokens, which end the sequence.  Nothing of the line
            # is learned by heart: the judgement is its loss.  Where the sequence does not end in the teacher's tokens the
            # line is left out
            ids, labels = ex
            n = len(r["kd"]["ids"])
            # where the judged tokens lie in the line: said by the scorer where it says (base_score.py: any run the
            # trainer learns), else found in the ids themselves, for the template puts a line break after the last
            # turn's end token too, so the answer's tokens do not end the sequence; the state before the first of them
            # is one earlier
            pos = r["kd"].get("pos")
            if pos is not None and len(pos) == n and min(pos) >= 1 and [ids[p] for p in pos] == list(r["kd"]["ids"]):
                pos = [int(p) for p in pos]
            else:
                pos = None
            if pos is None:
                start = next((s for s in range(len(ids) - n, 0, -1) if ids[s:s + n] == r["kd"]["ids"]), None)
                pos = list(range(start, start + n)) if start is not None else None
            if n < 2 or pos is None:
                unmatched += 1
                continue
            kd_of[len(data)] = {k: torch.tensor(v, dtype=torch.long if k in ("ids", "top") else torch.float32) for k, v in r["kd"].items() if k != "pos"}
            kd_of[len(data)]["w"] = torch.exp(kd_of[len(data)]["toplogp"][:, 0]).pow(a.kd_conf)   # what a token weighs: the teacher's certainty, to a power
            kd_of[len(data)]["pos"] = torch.tensor(pos, dtype=torch.long)
            data.append((ids, [-100] * len(labels)))
            kept.append(r)
        else:
            if r.get("kl_only") and a.kl_only_weight <= 0:
                continue
            data.append(ex)
            kept.append(r)
            idx = len(data) - 1
            if "prefix" in r:
                exit_rows.add(idx)
            if r.get("kl_only"):
                kl_only_rows.add(idx)
            if marks:
                said = [p for m in marks if m and m[1] for p in m[1]]
                if said:
                    said_of[idx] = said
                th_pos = [p for m in marks if m and m[0] for p in m[0]]
                if th_pos:
                    think_of[idx] = th_pos
            if ex_pos:
                exempt_of[idx] = sorted(set(ex_pos))
            if foc:
                unplaced += foc["lost"]
                if foc["pos"]:
                    focus_of[idx] = foc["pos"]
    n_tokens = sum(len(ids) for ids, _ in data)
    n_learn = sum(sum(1 for x in lab if x >= 0) for _, lab in data)
    n_kd = sum(len(kd_of[k]["ids"]) for k in kd_of)
    print("%d examples (%d dropped as longer than %d tokens), %.0f tokens each, %.0f of them learned; %d lines of on-policy distillation (%d tokens judged, %d left out: the teacher's tokens are not in the line)" % (
        len(data), long, a.max_len, n_tokens / max(1, len(data)), n_learn / max(1, len(data)), len(kd_of), n_kd, unmatched), flush=True)
    if a.mask_empty_think and not a.eval_only:
        # a learned turn of the thinking mode that carries no reasoning has its <think> closed for it; that closing is left out
        n_unlearned_close = 0
        for r in kept:
            if "turns" not in r or r.get("kd") or r.get("kl_only") or r.get("effort") == "off":
                continue
            said = [t for t in r["turns"] if t.get("role") == "assistant"]
            keep = (r.get("history") or "keep") == "keep"
            lln = r.get("learn_last_n")
            for k, t in enumerate(said):
                if t.get("mask"):
                    continue
                learned_t = (k >= len(said) - int(lln)) if lln is not None else (keep or k == len(said) - 1)
                if learned_t and not (t.get("think") or "").strip():
                    n_unlearned_close += 1
        print("the closing of %d empty <think> blocks is not learned (mask-empty-think)" % n_unlearned_close, flush=True)
    ban_on = a.script_ban > 0 or a.script_ban_answer > 0
    eng_on = a.script_ban_english > 0 or a.script_ban_english_answer > 0
    if ban_on and (a.script_ban_answer != a.script_ban or (eng_on and a.script_ban_english_answer != a.script_ban_english)):
        n_said = sum(len(v) for v in said_of.values())
        with_turns = sum(1 for r in kept if "turns" in r and not r.get("kd"))
        print("the hinges' weight in an answer: the script-ban at %.2f (at %.2f in a reasoning)%s; %d of the %d learned tokens lie in an answer, in %d lines%s" % (
            a.script_ban_answer, a.script_ban, "; the English words at %.2f (at %.2f in a reasoning)" % (a.script_ban_english_answer, a.script_ban_english) if eng_on else "",
            n_said, n_learn, len(said_of),
            "" if len(said_of) == with_turns else " (%d of the %d lines with turns have none the tokenizer places: their tokens weigh as a reasoning's)" % (with_turns - len(said_of), with_turns)), flush=True)
    if exempt_of:
        print("script-ban exemptions (<tool_call> + fenced code): %d of %d learned tokens in %d lines" % (
            sum(len(v) for v in exempt_of.values()), n_learn, len(exempt_of)), flush=True)
    if focus_of or unplaced:
        asked = collections.Counter(round(w * a.focus_weight, 3) for v in focus_of.values() for _, w in v)
        print("the focus: %d tokens of %d lines lie in the focus ranges, weighing %s%s" % (
            sum(len(v) for v in focus_of.values()), len(focus_of), ", ".join("%.2f x%d" % kv for kv in sorted(asked.items())),
            "" if not unplaced else " (%d turns whose ranges the tokenizer could not place)" % unplaced), flush=True)
    if a.kl_anchor > 0 and not a.eval_only:
        n_sup_learn = sum(sum(1 for x in lab if x >= 0) for j, (_, lab) in enumerate(data) if j not in kl_only_rows)
        n_exit_tok = sum(sum(1 for x in data[j][1] if x >= 0) for j in exit_rows if j not in kl_only_rows)
        n_foc_tok = sum(len(v) for j, v in focus_of.items() if j not in exit_rows and j not in kl_only_rows) if a.kl_exempt_focus else 0
        n_th_zero = sum(len(v) for j, v in think_of.items() if j not in exit_rows and j not in kl_only_rows) if a.think_kl_weight == 0.0 else 0
        print("selective KL anchor: %.3f (%s), exempt_focus=%s (%d tok), exempt_think=%d tok, exempt_exit=%d rows (%d tok), active~%d/%d supervised learned tokens" % (
            a.kl_anchor, a.kl_mode, a.kl_exempt_focus, n_foc_tok, n_th_zero, len(exit_rows), n_exit_tok,
            max(0, n_sup_learn - n_exit_tok - n_foc_tok - n_th_zero), n_sup_learn), flush=True)
    if a.dry_run:
        dry_run(a, tok, data, kd_of, kept, long, unmatched, exempt_of=exempt_of, focus_of=focus_of, exit_rows=exit_rows, dropped_by_group=dropped_by_group, kl_only_rows=kl_only_rows, think_of=think_of)
        return

    from refinedml.train.router_lora import (
        attach_router_lora,
        build_target_regex,
        disable_router_lora,
        infer_peft_targets_from_adapter,
        load_router_lora,
        parse_layer_ids,
        parse_target_list,
        save_router_lora,
    )

    inferred_targets: list[str] = []
    if a.eval_only and a.resume:
        # Auto-match LoRA rank, alpha, rsLoRA, exact target modules, and router_lora from the checkpoint being evaluated.
        cfg_path = os.path.join(a.resume, "adapter_config.json")
        if os.path.isfile(cfg_path):
            rcfg = json.load(open(cfg_path, encoding="utf-8"))
            a.rank = int(rcfg.get("r", a.rank))
            a.alpha = int(rcfg.get("lora_alpha", a.alpha))
            a.rslora = bool(rcfg.get("use_rslora", a.rslora))
            inferred_targets = infer_peft_targets_from_adapter(a.resume)
            a.no_lm_head = "lm_head" not in inferred_targets
            print("eval-only auto-matched adapter config: r=%d alpha=%d rslora=%s targets=%s router_lora=%s" % (
                a.rank, a.alpha, a.rslora, inferred_targets, bool(rcfg.get("router_lora"))), flush=True)

    torch.cuda.set_per_process_memory_fraction(a.mem_cap, torch.cuda.current_device())
    model = load_int8(a.weights, a.device, a.experts, a.ngram)
    if a.static_edit:
        # the edit the checkpoint is trained, probed and served under, in the weights the loss reads; frozen - the
        # round's LoRA learns on top of it, and the KL anchor holds to this edited model
        from refinedml.train.static_edit import apply_static_edit, load_edit

        edit = load_edit(a.static_edit)
        print("the static edit %s: %d matrices scaled" % (a.static_edit, apply_static_edit(model, edit)), flush=True)
    if a.head_edit:
        # the edit the round will be served under, in the weight the loss reads: scale x B A on the output head, as
        # merge_lora_gguf.py adds it to the served trunk (the round's own LoRA is added after it there: sums are free
        # of order); frozen - the LoRA on the head that this round trains learns on top of it
        A, B, s = head_edit(a.head_edit, a.head_scale)
        with torch.no_grad():
            W = model.lm_head.weight
            delta = (s * (B.to(W.device, torch.float32) @ A.to(W.device, torch.float32))).to(W.dtype)
            rms = float(delta.float().pow(2).mean().sqrt())
            W.add_(delta)
            del delta
            base = float(W[:20000].float().pow(2).mean().sqrt())
            print("the head edit on the output head: %.3f x B A added (delta rms %.5f against the weight's %.5f over its first rows)" % (s, rms, base), flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    targets = inferred_targets or parse_target_list(a.targets, TARGETS, no_lm_head=a.no_lm_head)
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                                             use_rslora=a.rslora,
                                             target_modules=build_target_regex(targets)))
    inner_base = model.base_model.model
    router_params = []
    if a.resume:
        from safetensors.torch import load_file
        saved = load_file(os.path.join(a.resume, "adapter_model.safetensors"))
        named = {k.replace(".default.", "."): p for k, p in model.named_parameters() if p.requires_grad}
        loras = {k: v for k, v in saved.items() if k.replace(".default.", ".") in named}   # (the checkpoint also carries the head's own weight: peft saves it with the adapter)
        with torch.no_grad():
            for k, v in loras.items():
                t = named[k.replace(".default.", ".")]
                t.copy_(v.to(a.device, t.dtype))
        if not loras:
            sys.exit("resume: no tensor of %s is one of the model's: %s... against %s..." % (
                a.resume, sorted(saved)[:2], sorted(named)[:2]))
        router_params, rtr_meta = load_router_lora(inner_base, a.resume, a.device)
        print("resume: %d adapter tensors of %d in %s copied, among the model's %d that learn (router_lora=%s)" % (
            len(loras), len(saved), a.resume, len(named), rtr_meta or "none"), flush=True)
    if not router_params and a.router_lora_rank > 0:
        rtr_layers = parse_layer_ids(a.router_lora_layers, len(inner_base.model.layers))
        router_params = attach_router_lora(
            inner_base,
            rank=a.router_lora_rank,
            alpha=a.router_lora_alpha,
            rslora=a.rslora,
            layer_ids=rtr_layers,
        )
        print("router_lora: attached r=%d alpha=%.1f rslora=%s on %d layers (%d params, lr_mult=%.2f)" % (
            a.router_lora_rank, a.router_lora_alpha, a.rslora, len(rtr_layers),
            sum(p.numel() for p in router_params), a.router_lr_mult), flush=True)
    model.print_trainable_parameters()
    from refinedml.train.adamw_bf16 import AdamWBF16, clip_and_step
    from refinedml.train.triton_kernels import enable_blackwell_fusions, precompute_live_rows, warmup_fla_causal_conv1d
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
    from refinedml.train.triton_kernels import precompute_live_rows

    if a.triton_grouped_mm is not None:
        q4m.Qwen4MoeTextExperts.use_triton_grouped_mm = bool(a.triton_grouped_mm)
    if a.blackwell_fuse and not a.eval_only and str(a.device).startswith("cuda"):
        fused_counts = enable_blackwell_fusions(inner_base, enabled=True, use_fla_conv1d=a.fla_conv1d)
        print("blackwell_fuse: compiled %s" % fused_counts, flush=True)
        if fused_counts["fla_causal_conv1d"]:
            print("fla_causal_conv1d: warmed up in %.1fs" % warmup_fla_causal_conv1d(
                a.device, next(inner_base.parameters()).dtype), flush=True)
    if a.eval_only:
        val_files = ([a.val] if a.val else []) + list(a.eval_val or [])
        for vpath in val_files:
            if len(val_files) > 1:
                print("=== val %s ===" % os.path.basename(vpath), flush=True)
            evaluate(a, tok, model, vpath)
        for path in a.diag or []:
            forb_diag(a, tok, model, path)
        return
    rtr_set = {id(p) for p in router_params}
    if a.lora_dtype == "bf16":
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad and id(p) not in rtr_set and p.dtype != torch.bfloat16:
                    p.data = p.data.to(torch.bfloat16)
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
        print("optimizer: %s" % opt.describe(), flush=True)
    else:
        opt = torch.optim.AdamW(
            [{"params": g["params"], "lr": g["lr"]} for g in param_groups],
            a.lr,
            betas=(0.9, 0.95),
            weight_decay=0.0,
            fused=True,
        )
        print("optimizer: torch.optim.AdamW(fused=True), %d fp32 tensors" % len(params), flush=True)
    sup_count = max(1, len(data) - len(kl_only_rows)) if kl_only_rows and a.kl_only_per_step > 0 else len(data)
    steps_per_epoch = math.ceil(sup_count / a.accum)
    total_steps = max(1, round(steps_per_epoch * a.epochs))
    warm = max(1, total_steps // 30)

    def lr_factor(step):
        if step < warm:
            return (step + 1) / warm
        t = (step - warm) / max(1, total_steps - warm)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "log.jsonl"), "a", encoding="utf-8")
    pad_id = tok.convert_tokens_to_ids("<|im_end|>")
    learned = [len(kd_of[k]["ids"]) if k in kd_of else sum(1 for x in lab if x >= 0) for k, (_, lab) in enumerate(data)]
    # Exact per-row effective CE denominator `n_ce` (matches `loss_of()` bit-for-bit) so multi-pass accumulation
    # weights every supervised pass by `n_ce(g) / sum_p n_ce(p)`, yielding exact single-pass gradient parity.
    sup_ce_w = []
    for k, (_, lab) in enumerate(data):
        if k in kl_only_rows:
            sup_ce_w.append(0.0)
            continue
        if k in kd_of:
            sup_ce_w.append(float(len(kd_of[k]["ids"])))
            continue
        w_row = [1.0 if x >= 0 else 0.0 for x in lab[1:]]
        if a.think_ce_weight != 1.0 and k in think_of:
            for pos in think_of[k]:
                if 1 <= pos <= len(w_row) and lab[pos] >= 0:
                    w_row[pos - 1] = float(a.think_ce_weight)
        for pos, fw in focus_of.get(k, ()):
            if 1 <= pos <= len(w_row) and lab[pos] >= 0:
                w_row[pos - 1] = min(1.0, float(fw) * a.focus_weight)
        sup_ce_w.append(float(sum(w_row)))

    stat = [0, 0]                                                # real tokens, padded positions, since the last log line
    ban_acc = [0.0, 0]                                            # the script-ban loss, summed, and its tokens, since the last log line
    word_acc = [0.0, 0]                                           # its English part, summed, and the tokens that carry it
    kl_acc = [0.0, 0.0]                                           # the KL anchor loss, summed, and its active token weight, since the last log line
    klo_acc = [0.0, 0.0]                                          # the kl_only preservation anchor loss, summed, and its active token weight
    timed = {"on": False, "handles": [], "fwd": 0.0, "head": 0.0, "bwd": 0.0, "prep": 0.0, "wall": 0.0, "ngram": 0.0, "linear": 0.0, "full": 0.0,
             "experts": 0.0, "shared": 0.0, "faults": 0}

    def region(name):
        """--profile: a stretch of a pass named for the kernel profiler; nothing at all while nothing is profiled"""
        return torch.profiler.record_function(name) if timed["on"] else contextlib.nullcontext()

    def major_faults():
        """the process's major page faults so far: pages that had to be read back from the disk (a mapped table the page
        cache could not hold gives them by the thousand)"""
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_majflt

    def timed_hooks(install):
        """--profile: forward hooks on the n-gram table, the linear and the full attention, the routed and the shared
        experts of every layer, each call timed between two synchronizations (so a pass runs slow while it is timed); at
        the n-gram table the major page faults of its read are counted too"""
        for h in timed.pop("handles", []):
            h.remove()
        if not install:
            return
        for name, module in inner.model.named_modules():
            kind = ("ngram" if "ngram_embedding" in name else "experts" if name.endswith("experts") else "linear" if name.endswith("linear_attn") else
                    "full" if name.endswith("self_attn") else "shared" if name.endswith("shared_expert") else None)
            if kind:
                def pre(module, args, kind=kind):
                    torch.cuda.synchronize()
                    module._t = time.time()
                    module._f = major_faults() if kind == "ngram" else 0

                def post(module, args, out, kind=kind):
                    torch.cuda.synchronize()
                    timed[kind] += time.time() - module._t
                    if kind == "ngram":
                        timed["faults"] += major_faults() - module._f
                timed["handles"] = timed.get("handles", []) + [module.register_forward_pre_hook(pre), module.register_forward_hook(post)]
    group_of = foreign = english = None
    ban_scale = max(a.script_ban, a.script_ban_answer)
    eng_scale = max(a.script_ban_english, a.script_ban_english_answer)
    if ban_scale > 0:
        # the script-ban loss's tables, on the device: the LoRA learns what the head edit would override (the base model
        # writes tokens of other scripts under uncertainty: the rows of its output head are a sixth longer for Han and
        # Latin letters than for Hangul, Cyrillic, Arabic, Thai - scripts/head_readout.py, records/p4/head-norms.txt)
        group_of, foreign, english = script_ban_tables(a.weights)
        group_of, foreign, english = group_of.to(a.device), foreign.to(a.device), english.to(a.device) if eng_scale > 0 else None
        print(ban_banner(a, group_of, foreign, english), flush=True)

    def padded(group):
        """the examples of one pass as right-padded tensors with their mask: padding comes after every real
        position, so it never reaches one in a causal model, and its labels and mask are void"""
        width = max(len(data[j][0]) for j in group)
        ids = torch.full((len(group), width), pad_id, dtype=torch.long)
        lab = torch.full((len(group), width), -100, dtype=torch.long)
        mask = torch.zeros((len(group), width), dtype=torch.long)
        for r, j in enumerate(group):
            ids[r, :len(data[j][0])] = torch.tensor(data[j][0])
            lab[r, :len(data[j][1])] = torch.tensor(data[j][1])
            mask[r, :len(data[j][0])] = 1
        stat[0] += sum(len(data[j][0]) for j in group)
        stat[1] += len(group) * width
        return {"input_ids": ids.to(a.device), "attention_mask": mask.to(a.device), "labels": lab.to(a.device)}

    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
    from refinedml.train.triton_kernels import precompute_live_rows
    inner = model.base_model.model                  # the causal LM under the LoRA: its text model and its head

    def loss_of(g, chunk=True):
        """the mean cross-entropy over the learned tokens of a pass.  The head runs on those positions only, and
        when there are more than --head-chunk of them in chunks whose logits are made again in the backward: a
        token keeps 248,000 logits in bf16, as the float copy and as the softmax's output, 2.4 MiB, so a long
        example alone asks for 25 GiB of them (which is what did not fit and was left out)"""
        t = padded(g)
        if os.environ.get("DEBUG_PASS"):
            print("pass %d x %d: %s" % (t["input_ids"].shape[0], t["input_ids"].shape[1],
                                      [(str(kept[j].get("id", "?"))[:26], len(data[j][0]), learned[j]) for j in g]), flush=True)
        lab = t["labels"]
        take = lab[:, 1:] != -100                       # the label at p + 1 is predicted from the state at p
        q4m.Qwen4MoeTextExperts.pad_rows = None
        q4m.Qwen4MoeTextExperts.live_rows = precompute_live_rows(t["attention_mask"])
        # no attention mask goes in: the padding of a row comes after its real positions and a causal model never looks
        # ahead, so the real positions see what they would without it - while with a mask the kernel falls back to one
        # that writes the whole attention out (10 GiB and 25 times slower at 8,000 positions on the Spark; the longest
        # examples did not fit because of it)
        on = timed["on"]                                     # --profile: the forward timed whole, the hooks the parts of it
        if on:
            torch.cuda.synchronize()
            timed["prep"] += time.time() - timed["t0"]       # the padding and the move to the device (attempt set the start; it stays: attempt reads it again at the pass's end)
            t_ = time.time()
        with region("pass.forward"):
            hidden = inner.model(input_ids=t["input_ids"]).last_hidden_state
        has_klo = bool(kl_only_rows) and any(j in kl_only_rows for j in g)
        all_klo = bool(kl_only_rows) and all(j in kl_only_rows for j in g)
        with_kl = (a.kl_anchor > 0 or (has_klo and a.kl_only_weight > 0)) and torch.is_grad_enabled() and bool(take.any()) and not all(j in exit_rows for j in g)
        ref_states = None
        if with_kl:
            was_train = inner.training
            inner.eval()
            try:
                with region("pass.ref_forward"), torch.no_grad(), model.disable_adapter(), disable_router_lora(inner):
                    ref_hidden = inner.model(input_ids=t["input_ids"]).last_hidden_state
                ref_states = ref_hidden[:, :-1][take]
                del ref_hidden
            finally:
                inner.train(was_train)
        if on:
            torch.cuda.synchronize()
            timed["fwd"] += time.time() - t_
            t_ = time.time()
        ce_val = banned_val = words_val = kd_loss = None
        n_ce = 0.0
        n_ban_val = n_eng_val = 0
        kl_sum_val = n_kl_val = klo_sum_val = n_klo_val = kd_norm_val = 0.0
        if take.any():                                  # the lines learned by heart: the cross-entropy of their tokens, and the script-ban loss on them
            states, want = hidden[:, :-1][take], lab[:, 1:][take]
            n_ce = float(take.sum().item())
            with_ban = group_of is not None and torch.is_grad_enabled() and not all_klo      # validation and pure kl_only passes skip script-ban
            wt = None
            need_wt = torch.is_grad_enabled() and (bool(focus_of) or has_klo or a.think_ce_weight != 1.0)
            if need_wt:
                wt_full = torch.ones_like(lab[:, 1:], dtype=torch.float32)
                for row, j in enumerate(g):
                    if j in kl_only_rows:
                        wt_full[row] = 0.0
                        continue
                    if a.think_ce_weight != 1.0 and j in think_of:
                        for pos in think_of[j]:
                            if 1 <= pos <= wt_full.shape[1]:
                                wt_full[row, pos - 1] = float(a.think_ce_weight)
                    for pos, w in focus_of.get(j, ()):
                        if 1 <= pos <= wt_full.shape[1]:           # the label at pos is predicted from the state at pos - 1
                            wt_full[row, pos - 1] = w * a.focus_weight   # what the turn's range asks, times --focus-weight
                wt = wt_full[take]
                # clamp_max(1.0) keeps focus>1.0 boosts undiluted while normalizing down-weighted <think> and zeroed kl_only cleanly
                n_ce = float(wt.clamp_max(1.0).sum().item())
            kl_w = klo_w = None
            n_kl = n_klo = 0.0
            if with_kl:
                kl_full = torch.zeros_like(lab[:, 1:], dtype=torch.float32)
                klo_full = torch.zeros_like(lab[:, 1:], dtype=torch.float32)
                for row, j in enumerate(g):
                    if j in exit_rows:
                        continue
                    if j in kl_only_rows:
                        if a.kl_only_weight > 0:
                            klo_full[row] = 1.0
                    elif a.kl_anchor > 0:
                        kl_full[row] = 1.0
                        if a.think_kl_weight != 1.0 and j in think_of:
                            for pos in think_of[j]:
                                if 1 <= pos <= kl_full.shape[1]:
                                    kl_full[row, pos - 1] = float(a.think_kl_weight)
                        if a.kl_exempt_focus and j in focus_of:
                            for pos, _w in focus_of[j]:
                                if 1 <= pos <= kl_full.shape[1]:
                                    kl_full[row, pos - 1] = 0.0
                kl_w = kl_full[take]
                klo_w = klo_full[take]
                n_kl = float(kl_w.sum())
                n_klo = float(klo_w.sum())
                if n_kl <= 0.0:
                    kl_w = None
                if n_klo <= 0.0:
                    klo_w = None
                if kl_w is None and klo_w is None:
                    with_kl = False
                    ref_states = None
            pw = pwe = None                                # the hinges' weight a position: an answer's tokens against a reasoning's (--script-ban-answer)
            if with_ban and said_of and torch.is_grad_enabled() and (a.script_ban_answer != a.script_ban or (eng_scale > 0 and a.script_ban_english_answer != a.script_ban_english)):
                an = torch.zeros(lab[:, 1:].shape, dtype=torch.bool, device=lab.device)
                for row, j in enumerate(g):
                    if j in kl_only_rows:
                        continue
                    for pos in said_of.get(j, ()):
                        if 1 <= pos <= an.shape[1]:       # the label at pos is predicted from the state at pos - 1
                            an[row, pos - 1] = True
                an = an[take]
                if a.script_ban_answer != a.script_ban and ban_scale > 0:
                    pw = torch.full(an.shape, a.script_ban / ban_scale, device=an.device, dtype=torch.float32)
                    pw[an] = a.script_ban_answer / ban_scale
                if english is not None and a.script_ban_english_answer != a.script_ban_english and eng_scale > 0:
                    pwe = torch.full(an.shape, a.script_ban_english / eng_scale, device=an.device, dtype=torch.float32)
                    pwe[an] = a.script_ban_english_answer / eng_scale

            g_ov = None
            if with_ban:
                # Promote Han (gid 1) -> Japanese (gid 2) inside rows whose learned tokens are Japanese
                # (>=3 Kana tokens and Kana >= 1/5 of Han) so Simplified-Chinese-only Hanzi is banned at
                # Japanese Kanji positions too without ever affecting Chinese (gid 1) rows.
                # Also set g = -1 on exempted <tool_call>, fenced-code, and kl_only positions so script-ban never
                # penalizes paths/commands/code/anchors or inflates n_ban.
                g_full = group_of[lab[:, 1:].clamp_min(0)]
                changed_g = False
                exempt_full = None
                if exempt_of and any(j in exempt_of for j in g):
                    exempt_full = torch.zeros(lab[:, 1:].shape, dtype=torch.bool, device=lab.device)
                    for row, j in enumerate(g):
                        for pos in exempt_of.get(j, ()):
                            if 1 <= pos <= exempt_full.shape[1]:
                                exempt_full[row, pos - 1] = True
                for row_i, j in enumerate(g):
                    if j in kl_only_rows:
                        if not changed_g:
                            g_full = g_full.clone()
                            changed_g = True
                        g_full[row_i] = -1
                        continue
                    rt = take[row_i] if exempt_full is None else (take[row_i] & ~exempt_full[row_i])
                    if not rt.any():
                        continue
                    # Measure language dominance on the row's answer positions when available so <think> or quoted
                    # Japanese titles inside Korean/English answers never mis-promote Han -> Japanese.
                    ans_mask = None
                    if said_of and j in said_of:
                        am = torch.zeros(lab.shape[1] - 1, dtype=torch.bool, device=lab.device)
                        for pos in said_of[j]:
                            if 1 <= pos <= am.shape[0]:
                                am[pos - 1] = True
                        if (rt & am).any():
                            ans_mask = rt & am
                    probe_mask = ans_mask if ans_mask is not None else rt
                    r_toks = lab[row_i, 1:][probe_mask]
                    rg = g_full[row_i][probe_mask]
                    n_kana = int((rg == 2).sum())
                    n_han = int((rg == 1).sum())
                    n_hangul = int((rg == 3).sum())
                    has_zh_simp = bool((foreign[2, r_toks] & (rg == 1)).any())
                    if n_kana >= 3 and n_kana * 5 >= n_han and n_kana > n_hangul and not has_zh_simp:
                        if not changed_g:
                            g_full = g_full.clone()
                            changed_g = True
                        m_han = probe_mask & (g_full[row_i] == 1)
                        g_full[row_i][m_han] = 2
                if exempt_full is not None and exempt_full.any():
                    if not changed_g:
                        g_full = g_full.clone()
                        changed_g = True
                    g_full[exempt_full] = -1
                if changed_g:
                    g_ov = g_full[take]

            def piece(s, y, w=None, p=None, q=None, go=None, rs=None, kw=None, kow=None):        # the chunk's cross-entropy, script-ban, and KL losses, summed
                logits = inner.lm_head(s).float()
                ce = (
                    logits.new_zeros(())
                    if n_ce <= 0.0
                    else (F.cross_entropy(logits, y, reduction="sum") if w is None else (F.cross_entropy(logits, y, reduction="none") * w).sum())
                )
                kl_val = logits.new_zeros(())
                klo_val = logits.new_zeros(())
                if rs is not None and (kw is not None or kow is not None):
                    with torch.no_grad():
                        ref_logits = (inner.lm_head.base_layer(rs) if hasattr(inner.lm_head, "base_layer") else inner.lm_head(rs)).float()
                    tok_kl = kl_token_loss(logits, ref_logits, a.kl_mode)
                    if kw is not None:
                        kl_val = (tok_kl * kw).sum()
                    if kow is not None:
                        klo_val = (tok_kl * kow).sum()
                    del ref_logits
                if not with_ban:                            # zeros, that the chunks' pieces sum (None would not)
                    return ce, 0.0, 0, 0.0, 0, kl_val, klo_val
                banned, n_ban, words, n_eng = script_ban_loss(logits, y, group_of, foreign, a.script_ban_eps, english, a.script_ban_form, a.script_ban_detach, p, q, go, eos_id=pad_id)
                return ce, banned, n_ban, words, n_eng, kl_val, klo_val
            if not (chunk and a.head_chunk and states.shape[0] > a.head_chunk):
                ce, banned, n_ban, words, n_eng, kl_sum, klo_sum = piece(states, want, wt, None if pw is None else pw, None if pwe is None else pwe, g_ov, ref_states, kl_w, klo_w)
            else:
                cuts = [(states[i:i + a.head_chunk], want[i:i + a.head_chunk], None if wt is None else wt[i:i + a.head_chunk],
                         None if pw is None else pw[i:i + a.head_chunk], None if pwe is None else pwe[i:i + a.head_chunk],
                         None if g_ov is None else g_ov[i:i + a.head_chunk],
                         None if ref_states is None else ref_states[i:i + a.head_chunk],
                         None if kl_w is None else kl_w[i:i + a.head_chunk],
                         None if klo_w is None else klo_w[i:i + a.head_chunk])
                        for i in range(0, states.shape[0], a.head_chunk)]
                if not torch.is_grad_enabled():
                    ce, banned, n_ban, words, n_eng, kl_sum, klo_sum = (sum(x) for x in zip(*(piece(s, y, w, p, q, go, rs, kw, kow) for s, y, w, p, q, go, rs, kw, kow in cuts)))
                else:
                    ce, banned, n_ban, words, n_eng, kl_sum, klo_sum = (sum(x) for x in zip(*(checkpoint(piece, s, y, w, p, q, go, rs, kw, kow, use_reentrant=False) for s, y, w, p, q, go, rs, kw, kow in cuts)))
            ce_val = ce if n_ce > 0.0 else None
            if with_kl and n_kl > 0.0:
                kl_sum_val = kl_sum
                n_kl_val = n_kl
                kl_acc[0] += float(kl_sum.detach())
                kl_acc[1] += n_kl
            if with_kl and n_klo > 0.0:
                klo_sum_val = klo_sum
                n_klo_val = n_klo
                klo_acc[0] += float(klo_sum.detach())
                klo_acc[1] += n_klo
            if banned is not None and n_ban:
                banned_val = banned
                n_ban_val = n_ban
                ban_acc[0] += float(banned.detach())
                ban_acc[1] += n_ban
            if english is not None and eng_scale > 0 and n_eng:
                words_val = words
                n_eng_val = n_eng
                word_acc[0] += float(words.detach())
                word_acc[1] += n_eng
        if on:
            torch.cuda.synchronize()
            timed["head"] += time.time() - t_
        judged = [(r, j) for r, j in enumerate(g) if j in kd_of]
        if judged:
            # the lines of on-policy distillation: the state before each of the answer's tokens is taken (the state at
            # p is what comes out of reading token p and asks for token p + 1), and the head is asked for the teacher's
            # best k tokens there: the forward KL, the teacher's distribution over its best k against the student's,
            # summed over the tokens
            n_kd = sum(len(kd_of[j]["ids"]) for _, j in judged)
            sel = hidden[[r for r, j in judged for _ in range(len(kd_of[j]["ids"]))],
                         [int(kd_of[j]["pos"][i]) - 1 for r, j in judged for i in range(len(kd_of[j]["ids"]))]]   # the states before the judged tokens, in order
            top = torch.cat([kd_of[j]["top"] for _, j in judged]).to(sel.device)
            topl = torch.cat([kd_of[j]["toplogp"] for _, j in judged]).to(sel.device)
            wt = torch.cat([kd_of[j]["w"] for _, j in judged]).to(sel.device)
            norm = float(wt.sum())

            def judged_piece(s, tp, tl, w):                  # the tokens' losses, each weighed as the teacher is certain there
                return -(w[:, None] * tl.exp() * F.log_softmax(inner.lm_head(s).float(), dim=-1).gather(1, tp)).sum()
            if not (chunk and a.head_chunk) or n_kd <= a.head_chunk:
                kd_loss = judged_piece(sel, top, topl, wt) / norm
            elif not torch.is_grad_enabled():
                kd_loss = sum(judged_piece(sel[i:i + a.head_chunk], top[i:i + a.head_chunk], topl[i:i + a.head_chunk], wt[i:i + a.head_chunk])
                              for i in range(0, n_kd, a.head_chunk)) / norm
            else:
                kd_loss = sum(checkpoint(judged_piece, sel[i:i + a.head_chunk], top[i:i + a.head_chunk], topl[i:i + a.head_chunk], wt[i:i + a.head_chunk],
                                         use_reentrant=False) for i in range(0, n_kd, a.head_chunk)) / norm
            kd_norm_val = norm
        return combine_pass_losses(
            ce=ce_val,
            n_ce=n_ce,
            kl_sum=kl_sum_val,
            n_kl=n_kl_val,
            kl_anchor=a.kl_anchor if with_kl else 0.0,
            kl_only_sum=klo_sum_val,
            n_kl_only=n_klo_val,
            kl_only_weight=a.kl_only_weight if with_kl else 0.0,
            banned=banned_val,
            n_ban=n_ban_val,
            ban_scale=ban_scale,
            words=words_val,
            n_eng=n_eng_val,
            eng_scale=eng_scale if (english is not None and eng_scale > 0) else 0.0,
            kd_loss=kd_loss,
            kd_norm=kd_norm_val,
            kd_weight=a.kd_weight,
        )

    def attempt(g, weight, keep):
        """the mean loss of a pass as a float once its backward, times `weight`, is gathered; None when the device ran
        out on it.  With `keep` the model is in its training mode for the pass: the layers keep only their inputs and
        make the rest again in the backward, which takes a third of the memory and a third more time.  Nothing of a
        failed pass stays allocated: the error leaves the try (the frames it holds keep the pass's tensors alive while it
        is handled), and the cycles there may be are collected before the cache is emptied"""
        model.train(bool(keep))
        try:
            if timed["on"]:
                torch.cuda.synchronize()
                timed["t0"] = time.time()
            one = loss_of(g)
            if timed["on"]:
                torch.cuda.synchronize()
                t_ = time.time()
            with region("pass.backward"):
                (one * weight).backward()
            if timed["on"]:
                torch.cuda.synchronize()
                timed["bwd"] += time.time() - t_
                t_ = time.time()
            value = float(one.detach())
            if timed["on"]:
                timed["wall"] += time.time() - timed.pop("t0")   # (the second profile's second run, 2026-12-09 15:24, stopped here: the start was popped above and read again)
        except torch.cuda.OutOfMemoryError:
            value = None
        model.train(False)
        if value is None:
            gc.collect()
            torch.cuda.empty_cache()
        return value

    if a.parity:
        model.eval()
        picks = sorted(range(min(len(data), 16)), key=lambda k: len(data[k][0]))
        with torch.no_grad():
            alone = [(float(loss_of([k])), learned[k]) for k in picks]
            print("parity: each example's loss and learned tokens: %s" % ["%.4f (%d)" % x for x in alone], flush=True)
            for size in (4, 8, 16):
                for b in range(0, len(picks), size):
                    g = picks[b:b + size]
                    together = float(loss_of(g))
                    singles = sum(l * w for l, w in alone[b:b + size]) / sum(w for _, w in alone[b:b + size])
                    print("parity: a padded pass of %d: loss %.4f, the same examples alone (a mean over their tokens) %.4f: %.2f %% apart" % (
                        len(g), together, singles, 100 * abs(together - singles) / singles), flush=True)
        return

    if a.check_kd and kd_of:
        # the states the distillation loss reads must be the ones that ask for the answer's tokens: the model's own log
        # probability of its own token there, read off that state and off the ones next to it - the right one is the highest
        model.eval()
        with torch.no_grad():
            for k in list(kd_of)[:4]:
                t = padded([k])
                q4m.Qwen4MoeTextExperts.pad_rows = (t["attention_mask"] == 0).reshape(-1)
                row = inner.model(input_ids=t["input_ids"]).last_hidden_state[0]
                want = torch.tensor(kd_of[k]["ids"], device=row.device)
                got = {}
                for name, shift in (("two before", -2), ("the state before", -1), ("the token's own state", 0), ("one after", 1)):
                    pos = kd_of[k]["pos"] + shift
                    logits = torch.cat([inner.lm_head(row[pos[i:i + 256]]).float() for i in range(0, len(want), 256)])
                    got[name] = float(F.log_softmax(logits, dim=-1).gather(1, want[:, None])[:, 0].mean())
                print("kd check, %d answer tokens: the model's mean log p of its own token, read off %s" % (
                    len(want), ", ".join("%s %+.3f" % (n_, v) for n_, v in got.items())), flush=True)
        model.train(False)
    if a.check_head:
        # the example with the most learned tokens, alone: the chunked loss against the whole one (both without
        # gradients), then one backward through the chunks, as it is or with the layers keeping only their inputs:
        # every LoRA tensor must come away with a gradient.  Nothing of it stops the training: what does not fit here
        # is what the training leaves out
        pick = max(range(len(data)), key=lambda k: learned[k])
        try:
            model.eval()
            with torch.no_grad():
                pieces = float(loss_of([pick]))

            def whole_of():
                try:
                    with torch.no_grad():
                        return float(loss_of([pick], chunk=False))
                except torch.cuda.OutOfMemoryError:
                    return None
            gc.collect()
            torch.cuda.empty_cache()
            whole = whole_of()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(a.device)
            opt.zero_grad(set_to_none=True)
            got, how = attempt([pick], 1.0, False), "as it is"
            if got is None:
                got, how = attempt([pick], 1.0, True), "with its layers keeping only their inputs"
            have = sum(1 for p in params if p.grad is not None and float(p.grad.abs().sum()) > 0)
            print("check head: %d tokens, %d learned: loss %.5f in chunks of %d against %s whole; the example alone with its backward %s (%s), gradients on %d of %d LoRA tensors, peak %.1f GiB" % (
                len(data[pick][0]), learned[pick], pieces, a.head_chunk, "%.5f" % whole if whole is not None else "one that does not fit",
                "fits" if got is not None else "does not fit", how, have, len(params), torch.cuda.max_memory_allocated(a.device) / 2 ** 30), flush=True)
        except torch.cuda.OutOfMemoryError:
            print("check head: the longest example (%d tokens) does not fit; such are left out" % len(data[pick][0]), flush=True)
        gc.collect()
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    if a.profile:
        # --profile I,J,...: the optimizer steps that hold the passes I, J, ... (numbers of the plan_epoch order) run once
        # each as training runs them - every pass a forward and a backward, the step's update too, nothing learned - and
        # timed part by part; then the first of them once more under the kernel profiler.  Where a pass's seconds go on
        # this machine (the Spark's 110 tokens a second asked it: the research feedback of 2026-12-08, B).  The first
        # profile (2026-12-08) ran its passes without the hooks' lessons and never came past the head: the forward alone
        # was timed, a ninth of a pass, and the rest called "the backward, spread" without a reading.
        plan = list(plan_epoch(data, a.accum, a.batch, a.token_cap, a.bucket, kl_only_rows=kl_only_rows, kl_only_per_step=a.kl_only_per_step))
        flat = [g for pass_of in plan for g in pass_of]
        wanted = [min(int(x), len(flat) - 1) for x in a.profile.split(",") if x.strip().isdigit()]
        steps = sorted({s for s, pass_of in enumerate(plan) for i in wanted if flat[i] in pass_of} or {min(wanted[0] if wanted else 0, len(plan) - 1)})
        keys = ("fwd", "head", "bwd", "prep", "wall", "ngram", "linear", "full", "experts", "shared")
        gc_time = {"s": 0.0, "n": [0, 0, 0]}

        def gc_count(phase, info):
            """the garbage collector's time and its collections by generation while a pass runs"""
            if phase == "start":
                gc_count.t = time.time()
            else:
                gc_time["s"] += time.time() - gc_count.t
                gc_time["n"][info["generation"]] += 1

        def allocs():
            """the allocator's doings: the device's memory taken from the driver and given back, and the retrievals"""
            s = torch.cuda.memory_stats()
            return [int(s.get(k, 0)) for k in ("num_device_alloc", "num_device_free", "num_alloc_retries")], torch.cuda.memory_reserved(a.device) / 2 ** 30

        def shares(one):
            """a pass's loss by its learned tokens' share of the step's; ONE a pass or a step's whole list of passes
            (the first run of this block, 2026-12-09 15:20, gave it the list where a pass was meant and stopped)"""
            flat = [k for g in one for k in (g if isinstance(g, list) else [g])]
            return sum(learned[k] for k in flat) / max(1, total)

        gc.callbacks.append(gc_count)
        try:
            timed_hooks(True)
            for s in steps:
                pass_of = plan[s]
                total = sum(learned[k] for g in pass_of for k in g)
                for n, g in enumerate(pass_of):
                    for k in keys:
                        timed[k] = 0.0
                    timed["faults"] = 0
                    gc_time["s"], gc_time["n"] = 0.0, [0, 0, 0]
                    took, (before, reserved0) = [], allocs()
                    torch.cuda.synchronize()
                    t0, f0 = time.time(), major_faults()
                    timed["on"] = True
                    value = attempt(g, shares(pass_of), a.checkpoint)
                    if value is None and not a.checkpoint:    # as in training: once more with the layers keeping their inputs
                        took.append("it did not fit whole; again with its layers checkpointed")
                        for k in keys:                        # the failed try's reading is dropped: the line tells of the pass that ran
                            timed[k] = 0.0
                        timed["faults"] = 0
                        value = attempt(g, shares(pass_of), True)
                    torch.cuda.synchronize()
                    timed["on"] = False
                    (after, reserved1) = allocs()
                    print("profile: step %d of %d, pass %d of %d%s - %d lines, %d tokens, %d learned: %.1f s; the padding and the move %.1f; the model's forward %.1f "
                          "(in it the n-gram table %.1f, the linear attention %.1f, the full attention %.1f, the routed experts %.1f, the shared experts %.1f); "
                          "the head and the loss %.1f; the backward %.1f; %.1f beside these; the garbage collector %.2f s (%d, %d and %d collections by generation); "
                          "the device's memory taken %d times and given back %d, the allocator's retries %d; reserved %.1f -> %.1f GiB; major page faults %d "
                          "(while the n-gram table was read %d); the peak %.1f GiB" % (
                              s, len(plan), n, len(pass_of), "".join(" (" + x + ")" for x in took), len(g), sum(len(data[k][0]) for k in g), sum(learned[k] for k in g),
                              time.time() - t0, timed["prep"], timed["fwd"], timed["ngram"], timed["linear"], timed["full"], timed["experts"], timed["shared"],
                              timed["head"], timed["bwd"], timed["wall"] - timed["prep"] - timed["fwd"] - timed["head"] - timed["bwd"], gc_time["s"], *gc_time["n"],
                              after[0] - before[0], after[1] - before[1], after[2] - before[2], reserved0, reserved1,
                              major_faults() - f0, timed["faults"], torch.cuda.max_memory_allocated(a.device) / 2 ** 30), flush=True)
                for k in keys:
                    timed[k] = 0.0
                timed["on"] = True
                torch.cuda.synchronize()
                t0 = time.time()
                with region("pass.step"):
                    clip_and_step(opt, params, 1.0)
                    opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                timed["on"] = False
                print("profile: the step's clipping, update and zeroing: %.1f s" % (time.time() - t0), flush=True)
            timed_hooks(False)
            # the same step under the kernel profiler: every operation and kernel by the time it took, with the shapes
            try:
                from torch.profiler import ProfilerActivity, profile
                pass_of = plan[steps[0]]
                total = sum(learned[k] for g in pass_of for k in g)
                for k in keys:
                    timed[k] = 0.0
                if attempt(pass_of[0], shares(pass_of), a.checkpoint) is None and not a.checkpoint:
                    attempt(pass_of[0], shares(pass_of), True)
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t0 = time.time()
                timed["on"] = True
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
                    for g in pass_of:
                        if attempt(g, shares(pass_of), a.checkpoint) is None and not a.checkpoint:
                            attempt(g, shares(pass_of), True)
                    with region("pass.step"):
                        clip_and_step(opt, params, 1.0)
                        opt.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                timed["on"] = False
                print("profile: the kernel profiler on step %d - %.1f s under the profiler" % (steps[0], time.time() - t0), flush=True)
                for title, table in (("the regions", prof.key_averages().table(sort_by="cuda_time_total", row_limit=400, max_name_column_width=160)),
                                     ("the operations by the time on the device, a shape a row", prof.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=60, max_name_column_width=160)),
                                     ("the operations by the time on the processor", prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=40, max_name_column_width=160))):
                    rows = [l for l in table.splitlines() if l.strip()]
                    if title == "the regions":
                        rows = [l for l in rows if "pass." in l or "Name" in l or "---" in l]
                    print("--- %s\n%s" % (title, "\n".join(rows)), flush=True)
            except Exception as ex:  # noqa: BLE001 - the reading above stands without the kernel table
                print("the kernel profiler did not run: %r" % (ex,), flush=True)
        finally:
            if gc_count in gc.callbacks:
                gc.callbacks.remove(gc_count)
            timed["on"] = False
            timed_hooks(False)
        print("profile over %s" % time.strftime("%H:%M:%S"), flush=True)
        return

    step = passes = 0
    tokens = 0
    t0 = time.time()
    loss_sum, w_sum = 0.0, 0.0
    oom_stat = [0, 0, 0]   # [total OOM retries, recovered by full-pass checkpointing, recovered by 1-by-1 split]

    def snap_grads():
        return [None if p.grad is None else p.grad.detach().clone() for p in params]

    def restore_grads(snap):
        for p, g_ in zip(params, snap):
            p.grad = None if g_ is None else g_.clone()

    done = False
    while not done:
        for pass_of in plan_epoch(data, a.accum, a.batch, a.token_cap, a.bucket, kl_only_rows=kl_only_rows, kl_only_per_step=a.kl_only_per_step):
            sup_total = sum(sup_ce_w[k] for g in pass_of for k in g if k not in kl_only_rows)
            klo_total = float(sum(learned[k] for g in pass_of for k in g if k in kl_only_rows))
            sup_step_w = klo_step_w = 0.0
            sup_rescaled = False
            for g in pass_of:
                is_klo_pass = bool(kl_only_rows) and all(k in kl_only_rows for k in g)
                # Rescale supervised partial-OOM grads right before trailing kl_only passes so kl_only grads stay exact
                if is_klo_pass and not sup_rescaled:
                    sup_rescaled = True
                    if 0.0 < sup_step_w < sup_total:
                        rescale = float(sup_total) / float(sup_step_w)
                        for prm in params:
                            if prm.grad is not None:
                                prm.grad.mul_(rescale)
                denom = klo_total if is_klo_pass else sup_total
                whole = float(sum(learned[k] for k in g)) if is_klo_pass else sum(sup_ce_w[k] for k in g)
                share = whole / max(1e-9, denom)     # exact n_ce-weighted mean across supervised passes & token mean across kl_only
                loss, got = None, 0.0                      # the pass's mean loss over its effective weight, and how much landed
                pre_snap = snap_grads() if len(pass_of) > 1 else None
                pass_padded = len(g) * max(len(data[k][0]) for k in g)
                use_ckpt = a.checkpoint or (a.checkpoint_above > 0 and pass_padded > a.checkpoint_above)
                loss = attempt(g, share, use_ckpt)
                if loss is not None:
                    got = whole
                else:
                    oom_stat[0] += 1
                    if pre_snap is not None:
                        restore_grads(pre_snap)
                    else:
                        opt.zero_grad(set_to_none=True)
                    # Try the whole pass with gradient checkpointing first before splitting 1-by-1
                    loss = None if use_ckpt else attempt(g, share, True)
                    if loss is not None:
                        oom_stat[1] += 1
                        got = whole
                    else:
                        oom_stat[2] += 1
                        if pre_snap is not None:
                            restore_grads(pre_snap)
                        else:
                            opt.zero_grad(set_to_none=True)
                        parts, left = [], []
                        todo = sorted(g, key=lambda k: len(data[k][0]), reverse=True)
                        while todo:
                            broke = False
                            for k in todo:
                                row_w = float(learned[k]) if is_klo_pass else sup_ce_w[k]
                                weight = share * row_w / max(1e-9, whole)
                                one = attempt([k], weight, bool(a.checkpoint))
                                if one is None and not a.checkpoint:
                                    one = attempt([k], weight, True)
                                if one is None:
                                    left.append(k)
                                    todo = [m for m in todo if m != k]
                                    if pre_snap is not None:
                                        restore_grads(pre_snap)
                                    else:
                                        opt.zero_grad(set_to_none=True)
                                    parts, broke = [], True
                                    break
                                parts.append((one, row_w))
                            if not broke:
                                break
                        for k in left:
                            print("out of memory on %s (%d tokens): left out" % (kept[k]["id"], len(data[k][0])), flush=True)
                        got = sum(w for _, w in parts)
                        loss = sum(l * w for l, w in parts) / got if got else None
                del pre_snap
                if is_klo_pass:
                    klo_step_w += got
                else:
                    if got:
                        loss_sum += loss * got
                    w_sum += got
                    sup_step_w += got
                tokens += sum(len(data[k][0]) for k in g)
                passes += 1
            if sup_step_w > 0 or klo_step_w > 0:
                if not sup_rescaled and 0.0 < sup_step_w < sup_total:
                    rescale = float(sup_total) / float(sup_step_w)
                    for prm in params:
                        if prm.grad is not None:
                            prm.grad.mul_(rescale)
                clip_and_step(opt, params, 1.0)
                sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % a.log_every == 0 or step == 1 or a.bench:
                dt = time.time() - t0
                rec = {"step": step, "of": total_steps, "loss": round(loss_sum / max(1, w_sum), 4), "lr": sched.get_last_lr()[0],
                       "passes": passes, "tok_per_s": round(tokens / dt), "min": round(dt / 60, 1),
                       "peak_gib": round(torch.cuda.max_memory_allocated(a.device) / 2 ** 30, 1),
                       "reserved_gib": round(torch.cuda.memory_reserved(a.device) / 2 ** 30, 1),
                       "pad": round(stat[1] / max(1, stat[0]), 2), "oom": list(oom_stat)}
                oom_stat[:] = [0, 0, 0]
                if ban_scale > 0:
                    rec["ban"] = round(ban_acc[0] / max(1, ban_acc[1]), 4)      # the script-ban loss over the tokens that carry it
                    rec["ban_tokens"] = ban_acc[1]
                    ban_acc[0], ban_acc[1] = 0.0, 0
                    if eng_scale > 0:                        # its English part over the same tokens
                        rec["words"] = round(word_acc[0] / max(1, word_acc[1]), 4)
                        word_acc[0], word_acc[1] = 0.0, 0
                if a.kl_anchor > 0:
                    rec["kl"] = round(kl_acc[0] / max(1e-9, kl_acc[1]), 5)
                    rec["kl_tokens"] = int(round(kl_acc[1]))
                    kl_acc[0], kl_acc[1] = 0.0, 0.0
                if kl_only_rows and a.kl_only_weight > 0:
                    rec["kl_only"] = round(klo_acc[0] / max(1e-9, klo_acc[1]), 5)
                    rec["kl_only_tokens"] = int(round(klo_acc[1]))
                    klo_acc[0], klo_acc[1] = 0.0, 0.0
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                loss_sum, w_sum = 0.0, 0.0
                stat[0] = stat[1] = 0
            if a.bench and step >= a.bench:
                done = True
                break
            if step % a.save_every == 0 or step == total_steps:
                save_dir = os.path.join(a.out, "final" if step == total_steps else "step-%d" % step)
                model.save_pretrained(save_dir)
                save_router_lora(inner, save_dir)
            if step >= total_steps:
                done = True
                break
    if a.val and not a.bench:
        evaluate(a, tok, model)


def evaluate(a, tok, model, path=None):
    """the cross-entropy on --val's lines, each alone (a validation example goes in alone, nothing of it padding: the last
    training pass's mask, left there, is of another size - a longer example read past it: the fault the smoke run of p4h
    caught): the mean over the lines as every round's end prints it, then by kind of line - what tells the rounds
    apart on one and the same lines (scripts/_evals.sh on the Spark, --eval-only)"""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
    from refinedml.train.router_lora import disable_router_lora
    from refinedml.train.triton_kernels import precompute_live_rows
    model.eval()
    q4m.Qwen4MoeTextExperts.pad_rows = None
    q4m.Qwen4MoeTextExperts.live_rows = None
    vals, by = [], collections.defaultdict(list)
    ans_vals, think_vals = [], []
    ref_vals, ref_kls, ans_ref_vals, ans_ref_kls = [], [], [], []
    has_ref = hasattr(model, "disable_adapter") and bool(getattr(a, "eval_only", False)) and bool(getattr(a, "resume", None))
    inner = model.base_model.model if hasattr(model, "base_model") else model
    chunk_sz = max(64, int(getattr(a, "head_chunk", 512) or 512))
    with torch.no_grad():
        for l in open(path or a.val, encoding="utf-8"):
            if not l.strip():
                continue
            row = json.loads(l)
            marks = [] if "turns" in row else None
            ex = encode_exit(tok, row, a.max_len) if "prefix" in row else encode_conv(tok, row, a.max_len, marks=marks) if "turns" in row else encode(tok, row, a.max_len)
            if ex is not None:
                inp = torch.tensor([ex[0]], device=a.device)
                lbl = torch.tensor([ex[1]], device=a.device)
                take = lbl[:, 1:] != -100
                if not take.any():
                    continue
                h_cur = inner.model(input_ids=inp).last_hidden_state[:, :-1][take]
                y_tok = lbl[:, 1:][take]
                h_ref = None
                if has_ref:
                    with model.disable_adapter(), disable_router_lora(inner):
                        h_ref = inner.model(input_ids=inp).last_hidden_state[:, :-1][take]
                # Map taken positions to answer vs think masks when marks are available
                ans_mask_take = think_mask_take = None
                if marks:
                    am = torch.zeros_like(take)
                    tm = torch.zeros_like(take)
                    for m in marks:
                        if not m:
                            continue
                        for p in m[0]:
                            if 1 <= p <= tm.shape[1]:
                                tm[0, p - 1] = True
                        for p in m[1]:
                            if 1 <= p <= am.shape[1]:
                                am[0, p - 1] = True
                    ans_mask_take = am[take]
                    think_mask_take = tm[take]
                ce_tot = ref_ce_tot = kl_tot = 0.0
                ans_ce_tot = ans_ref_tot = ans_kl_tot = think_ce_tot = 0.0
                n_ans_tok = n_think_tok = 0
                n_tok = int(y_tok.numel())
                for i in range(0, n_tok, chunk_sz):
                    lc = inner.lm_head(h_cur[i:i + chunk_sz]).float()
                    yi = y_tok[i:i + chunk_sz]
                    ce_vec = F.cross_entropy(lc, yi, reduction="none")
                    ce_tot += float(ce_vec.sum())
                    am_i = ans_mask_take[i:i + chunk_sz] if ans_mask_take is not None else None
                    tm_i = think_mask_take[i:i + chunk_sz] if think_mask_take is not None else None
                    if am_i is not None and am_i.any():
                        ans_ce_tot += float(ce_vec[am_i].sum())
                        n_ans_tok += int(am_i.sum())
                    if tm_i is not None and tm_i.any():
                        think_ce_tot += float(ce_vec[tm_i].sum())
                        n_think_tok += int(tm_i.sum())
                    if h_ref is not None:
                        lr_ = (inner.lm_head.base_layer(h_ref[i:i + chunk_sz]) if hasattr(inner.lm_head, "base_layer") else inner.lm_head(h_ref[i:i + chunk_sz])).float()
                        ref_vec = F.cross_entropy(lr_, yi, reduction="none")
                        kl_vec = kl_token_loss(lc, lr_, "forward")
                        ref_ce_tot += float(ref_vec.sum())
                        kl_tot += float(kl_vec.sum())
                        if am_i is not None and am_i.any():
                            ans_ref_tot += float(ref_vec[am_i].sum())
                            ans_kl_tot += float(kl_vec[am_i].sum())
                        del lr_, ref_vec, kl_vec
                    del lc, ce_vec
                del h_cur, h_ref
                loss = ce_tot / n_tok
                vals.append(loss)
                by[(row.get("group") or "?").split("-")[0]].append(loss)
                if n_ans_tok > 0:
                    ans_vals.append(ans_ce_tot / n_ans_tok)
                if n_think_tok > 0:
                    think_vals.append(think_ce_tot / n_think_tok)
                if has_ref:
                    ref_vals.append(ref_ce_tot / n_tok)
                    ref_kls.append(kl_tot / n_tok)
                    if n_ans_tok > 0:
                        ans_ref_vals.append(ans_ref_tot / n_ans_tok)
                        ans_ref_kls.append(ans_kl_tot / n_ans_tok)
    ans_str = f" | ans_loss {sum(ans_vals) / len(ans_vals):.4f}" if ans_vals else ""
    th_str = f" | think_loss {sum(think_vals) / len(think_vals):.4f}" if think_vals else ""
    print("val loss %.4f on %d%s%s" % (sum(vals) / max(1, len(vals)), len(vals), ans_str, th_str), flush=True)
    if ref_vals:
        m_val = sum(vals) / max(1, len(vals))
        m_ref = sum(ref_vals) / max(1, len(ref_vals))
        m_kl = sum(ref_kls) / max(1, len(ref_kls))
        ans_ref_str = ""
        if ans_ref_vals:
            ma_val = sum(ans_vals) / len(ans_vals)
            ma_ref = sum(ans_ref_vals) / len(ans_ref_vals)
            ma_kl = sum(ans_ref_kls) / len(ans_ref_kls)
            ans_ref_str = f" | ans_ref_kl {ma_kl:.5f} (ans_stock {ma_ref:.4f}, ans_delta {ma_val - ma_ref:+.4f})"
        print("  ref_kl %.5f (stock_loss %.4f, delta %+.4f)%s" % (m_kl, m_ref, m_val - m_ref, ans_ref_str), flush=True)
    for k in sorted(by):
        print("  %-12s n %3d  loss %.4f" % (k, len(by[k]), sum(by[k]) / len(by[k])), flush=True)
    return vals


def diag_lines(tok, rows, max_len):
    """[(the line's number, its ids, its labels, its segments)] of a --diag file: the lines as encode_conv renders them,
    each position -1, the tokens of a learned assistant turn's reasoning 0 and of its answer 1 (encode_conv's marks; a
    turn without a reasoning marks none)"""
    lined = []
    for n, row in enumerate(rows):
        marks = []
        ex = encode_conv(tok, row, max_len, marks=marks) if "turns" in row else None
        if ex is None:
            continue
        seg = torch.full((len(ex[0]),), -1, dtype=torch.long)
        for m in marks:
            if m:
                seg[torch.tensor(m[0], dtype=torch.long)] = 0
                seg[torch.tensor(m[1], dtype=torch.long)] = 1
        lined.append((n, ex[0], ex[1], seg))
    return lined


def diag_groups(lined, batch):
    """the lines in passes of up to BATCH (8,192 padded positions at most), the shorter together - as a training pass's"""
    groups = []
    for k in sorted(range(len(lined)), key=lambda k: len(lined[k][1])):
        if groups and len(groups[-1]) < batch and (len(groups[-1]) + 1) * len(lined[k][1]) <= 8192:
            groups[-1].append(k)
        else:
            groups.append([k])
    return groups


def diag_read(inner, tok, rows, lined, groups, group_of, foreign, english, pad_id, step, device):
    """the passes under the adapter (a mock's may stand in for INNER on a machine without a GPU to spare: diag_test.py):
    per learned token of a script the banned mass and the English words' mass, at T = 1 and at 0.7, the learned token's
    probability and the entropy - the columns of the report, one entry a token - and the greatest spikes seen, each with
    its three greatest banned tokens"""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as q4m
    from refinedml.train.triton_kernels import precompute_live_rows
    cols = {k: [] for k in ("line", "seg", "g", "y", "pf", "pe", "pw", "h", "pf7", "pe7", "cos")}
    spikes, n_tokens = [], 0
    no = float("-inf")

    def forward(grp, ids, mask, width):
        """the hidden states of a pass, its padding costing no expert (as a training pass); at a pass that does not fit -
        with the n-gram table on the device there is little room - the lines one at a time, each alone"""
        q4m.Qwen4MoeTextExperts.pad_rows = None
        q4m.Qwen4MoeTextExperts.live_rows = precompute_live_rows(mask.to(device))
        try:
            return inner.model(input_ids=ids.to(device)).last_hidden_state
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if len(grp) == 1:
                raise
            parts_ = []
            for r, k in enumerate(grp):
                q4m.Qwen4MoeTextExperts.pad_rows = None
                q4m.Qwen4MoeTextExperts.live_rows = None
                parts_.append(inner.model(input_ids=ids[r:r + 1, :len(lined[k][1])].to(device)).last_hidden_state)
            out = parts_[0].new_zeros((len(grp), width, parts_[0].shape[-1]))
            for r, p in enumerate(parts_):
                out[r, :p.shape[1]] = p
            return out
        finally:
            q4m.Qwen4MoeTextExperts.pad_rows = None
            q4m.Qwen4MoeTextExperts.live_rows = None

    with torch.no_grad():
        for grp in groups:
            width = max(len(lined[k][1]) for k in grp)
            ids = torch.full((len(grp), width), pad_id, dtype=torch.long)
            lab = torch.full((len(grp), width), -100, dtype=torch.long)
            mask = torch.zeros((len(grp), width), dtype=torch.long)
            for r, k in enumerate(grp):
                ids[r, :len(lined[k][1])] = torch.tensor(lined[k][1])
                lab[r, :len(lined[k][2])] = torch.tensor(lined[k][2])
                mask[r, :len(lined[k][1])] = 1
            hidden = forward(grp, ids, mask, width)
            take = (lab[:, 1:] != -100).to(device)
            at, where = (x.tolist() for x in take.nonzero(as_tuple=True))     # at: the row of the pass; where: the column c, the label at c + 1 predicted from the state at c
            if not where:
                continue
            states, want = hidden[:, :-1][take], lab[:, 1:].to(device)[take]
            n_tokens += len(want)
            cols["line"].append(torch.tensor([lined[grp[r]][0] for r in at], dtype=torch.long))
            cols["seg"].append(torch.stack([lined[grp[r]][3][c + 1] for r, c in zip(at, where)]))
            cols["g"].append(group_of[want].cpu())
            cols["y"].append(want.cpu())
            for i in range(0, states.shape[0], step):
                logits = inner.lm_head(states[i:i + step]).float()
                y = want[i:i + logits.shape[0]]
                f = foreign[group_of[y].clamp_min(0)]
                lse = torch.logsumexp(logits, dim=-1)
                pf = (torch.logsumexp(logits.masked_fill(~f, no), dim=-1) - lse).exp()
                pe = (torch.logsumexp(logits.masked_fill(~english, no), dim=-1) - lse).exp()
                cols["pf"].append(pf.cpu())
                cols["pe"].append(pe.cpu())
                cols["pw"].append((logits.gather(1, y[:, None])[:, 0] - lse).exp().cpu())
                cols["h"].append((lse - (torch.softmax(logits, dim=-1) * logits).sum(dim=-1)).cpu())
                cold = logits / 0.7
                lse7 = torch.logsumexp(cold, dim=-1)
                cols["pf7"].append((torch.logsumexp(cold.masked_fill(~f, no), dim=-1) - lse7).exp().cpu())
                cols["pe7"].append((torch.logsumexp(cold.masked_fill(~english, no), dim=-1) - lse7).exp().cpu())
                # the ban's gradient reaches the state in the direction of the banned tokens' mean row (their shares among
                # themselves times the head's rows): how far the learned token's own row lies that way - near it, and the
                # push that lowers the banned lowers it too (the research feedback's A(1), 2026-12-08)
                rows_w = inner.lm_head.weight
                mean_banned = torch.softmax(logits.masked_fill(~f, no), dim=-1) @ rows_w.to(torch.float32)
                mine_w = rows_w[y].float()
                cols["cos"].append(((mine_w * mean_banned).sum(-1) / (mine_w.norm(dim=-1) * mean_banned.norm(dim=-1) + 1e-9)).cpu())
                pf_valid = pf.masked_fill(group_of[y] < 0, -1.0)
                for k in pf_valid.topk(min(2, len(pf_valid))).indices.tolist():     # the chunk's greatest: what it is and where
                    if float(pf_valid[k]) < 0:
                        continue
                    r, c, own = at[i + k], where[i + k], lined[grp[at[i + k]]][1]
                    best = logits[k].masked_fill(~f[k], no).topk(3)
                    spikes.append((float(pf[k]), int(lined[grp[r]][3][c + 1]), rows[lined[grp[r]][0]],
                                   tok.decode(own[max(0, c + 1 - 10):c + 1]), tok.decode([own[c + 1]]), tok.decode(own[c + 2:c + 6]),
                                   [(tok.decode([int(j)]), round(float(math.exp(float(v) - lse[k])), 4)) for v, j in zip(best.values, best.indices)]))
    return cols, spikes, n_tokens


def diag_report(path, resume, kept, eps, seconds, cols, spikes, n_tokens):
    """the table of what diag_read read: by part (reasoning, answer) and script (Latin, the others) the banned mass over
    an answer at T = 1 and at 0.7, its quantiles, the share of positions over the margin and where the mass lies - spikes
    from 1e-2 up, 1e-3..1e-2, the margin..1e-3, under it -, the cross-entropy and the entropy of the same positions, the
    English words' mass where a non-Latin token is to come; then the greatest spikes"""
    line, seg, g = (torch.cat(cols[k]) for k in ("line", "seg", "g"))
    pf, pe, pw, h, pf7, pe7 = (torch.cat(cols[k]).double() for k in ("pf", "pe", "pw", "h", "pf7", "pe7"))
    print("=== %s under %s: %d lines, %d learned tokens (%.0f tok/s), %d of a script; margin %.0e" % (
        os.path.basename(path), resume or "the original", len(kept), n_tokens, n_tokens / max(1e-6, seconds), int((g >= 0).sum()), eps), flush=True)
    if not len(g):
        return
    for part, s in (("reasoning", 0), ("answer", 1)):
        for script, m in (("latin", g == 0), ("other", g > 0)):
            sel = (seg == s) & m
            n, lines = int(sel.sum()), max(1, len(torch.unique(line[sel])))
            if not n:
                continue
            v, v7 = pf[sel], pf7[sel]
            total = float(v.sum())
            q = torch.quantile(v, torch.tensor([0.5, 0.9, 0.99, 0.999], dtype=torch.float64)).tolist()
            print("  %-9s %-5s n %6d in %3d lines | slips a line %.4f (at 0.7: %.4f) | mean %.1e p50 %.1e p90 %.1e p99 %.1e p99.9 %.1e | above %.1f %% | "
                  "the mass: >=1e-2 %.0f %%, 1e-3..1e-2 %.0f %%, margin..1e-3 %.0f %%, under %.0f %% | CE %.4f H %.3f" % (
                      part, script, n, lines, total / lines, float(v7.sum()) / lines,
                      float(v.mean()), q[0], q[1], q[2], q[3], 100.0 * float((v > eps).double().mean()),
                      *(100.0 * float(v[mask].sum()) / max(total, 1e-30) for mask in (v >= 1e-2, (v >= 1e-3) & (v < 1e-2), (v >= eps) & (v < 1e-3), v < eps)),
                      float(-pw[sel].log().mean()), float(h[sel].mean())), flush=True)
            if script == "other":
                e, e7 = pe[sel], pe7[sel]
                print("  %-9s %-5s   English words: a line %.4f (at 0.7: %.4f), mean %.1e, p99 %.1e, above %.1f %%" % (
                    part, script, float(e.sum()) / lines, float(e7.sum()) / lines, float(e.mean()), float(torch.quantile(e, 0.99)), 100.0 * float((e > eps).double().mean())), flush=True)
    cos = torch.cat(cols["cos"]).double() if cols.get("cos") and len(torch.cat(cols["cos"])) == len(g) else None
    over = (g >= 0) & (pf > eps)
    if cos is not None and int(over.sum()) >= 6:
        # where the ban pushes, how far the learned token's row lies in the direction of the push: near it, the push that
        # lowers the banned tokens lowers it too; the cross-entropy at the nearest third against the farthest
        c, ce = cos[over], (-pw[over].log()).double()
        high, low = c >= torch.quantile(c, 2.0 / 3), c <= torch.quantile(c, 1.0 / 3)
        print("  the learned token's cosine to the banned tokens' mean row, at the %d positions over the margin: mean %.3f, 0.3 or more %.1f %%, 0.5 or more %.1f %%; the cross-entropy at the nearest third %.3f against the farthest third %.3f" % (
            int(over.sum()), float(c.mean()), 100.0 * float((c >= 0.3).double().mean()), 100.0 * float((c >= 0.5).double().mean()), float(ce[high].mean()), float(ce[low].mean())), flush=True)
    for s in sorted(spikes, key=lambda s: -s[0])[:12]:
        print("    %.3f  %s  %s %s  …%s [%s] %s…  banned: %s" % (s[0], ("reasoning", "answer", "other")[s[1]], s[2].get("id", "?")[:34], s[2].get("tgt", ""),
                                                                 s[3].replace("\n", " ")[-24:], s[4], s[5].replace("\n", " ")[:16], " ".join("%s %.3f" % x for x in s[6])), flush=True)


def forb_diag(a, tok, model, path):
    """--diag: the lines of a file read as they come under the adapter on the model, and at every learned token of one
    script (Latin letters, Han, Kana, Hangul, Cyrillic, Arabic, Thai, Devanagari) the probability the model gives there
    to the tokens of a script that one never writes - the mass a sample slips into: its sum over an answer, and how it
    is spread, spikes from 1e-2 up or a floor under the script-ban's margin - and, where a token of a script other than
    Latin is to come, to the English words; with the cross-entropy and the entropy of the same positions, what a hinge
    costs where it is taken.  At the model's own temperature and at 0.7, the one the answers are sampled at.  The
    reasoning and the answer apart (diag_lines, diag_read, diag_report)"""
    group_of, foreign, english = script_ban_tables(a.weights)
    group_of, foreign, english = group_of.to(a.device), foreign.to(a.device), english.to(a.device)
    eps = a.script_ban_eps if a.script_ban_eps > 0 else 3e-4
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if a.diag_limit:
        rows = rows[: a.diag_limit]
    model.eval()
    t0 = time.time()
    lined = diag_lines(tok, rows, a.max_len)
    cols, spikes, n_tokens = diag_read(model.base_model.model, tok, rows, lined, diag_groups(lined, a.diag_batch), group_of, foreign, english,
                                       tok.convert_tokens_to_ids("<|im_end|>"), a.head_chunk or 1024, a.device)
    diag_report(path, a.resume, [rows[k[0]] for k in lined], eps, time.time() - t0, cols, spikes, n_tokens)


if __name__ == "__main__":
    main()
