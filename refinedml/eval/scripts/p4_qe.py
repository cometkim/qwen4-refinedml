"""p4_qe.py TAG[,TAG ...] [--kinds trans,ldoc,instr] [--limit N] [--device auto|cuda|cpu] [--batch 8] [--out FILE]

An estimate of the translations' quality apart from the teacher: MetricX-24 (hybrid, large, v2p6 -
google/metricx-24-hybrid-large-v2p6, Apache-2.0), a reference-free metric (QE) on the MQM scale, 0 a perfect
translation and 25 the worst.  The chrF of every table here is taken against the teacher's translation, which the
trained lines learned: a likeness for them, and no measure of an outside model's.  This one sees the source and the
answer only.

The input is the model's own form, "source: S candidate: H", cut at 1,536 tokens and the end token taken off, as its
published predict.py does; the answer is scored as the user gets it, a preamble or a note about the translation in it.
The weights are read by torch.load(weights_only=True) - a plain state dictionary and nothing else; were anything else
in the file the script stops, it does not load it.

The runs: pilot/p4/runs.jsonl, a tag's first run of a held-out task.  The source of a translation task is what stands
after the first blank line of its request (p4_compose.py: the request, two newlines, the text).  A row a score goes
to --out (pilot/p4/qe.jsonl): the tag, the task, the kind, the languages, the score.  Printed: the mean and the median
a tag and a kind, by the answer's language, and the paired difference of every tag against the first with its range.

  uv run --no-project --python pilot/venv/Scripts/python.exe --with sentencepiece --with protobuf python -I scripts/p4_qe.py ...
"""
import argparse
import copy
import json
import os
import statistics
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, os.path.join("scripts"))

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import env_paths as EP  # noqa: E402

MODEL = EP.HF_METRICX_DIR
TOKENIZER = EP.HF_MT5_TOK_DIR
MAX_INPUT = 1536
SCORE_TOKEN = 250089                 # <extra_id_10>: the logit of it is the score


def load_model(device):
    import torch
    from torch import nn
    import transformers
    from transformers.models.mt5 import modeling_mt5 as m

    class MT5ForRegression(m.MT5PreTrainedModel):
        """as google-research/metricx metricx24/models.py has it (Apache-2.0): the encoder, one step of the decoder over
        its states, and the logit of one token of the vocabulary as the prediction"""

        _tied_weights_keys = {
            "encoder.embed_tokens.weight": "shared.weight",
            "decoder.embed_tokens.weight": "shared.weight",
        }

        def __init__(self, config):
            super().__init__(config)
            self.model_dim = config.d_model
            self.shared = nn.Embedding(config.vocab_size, config.d_model)
            encoder_config = copy.deepcopy(config)
            encoder_config.is_decoder = False
            encoder_config.use_cache = False
            encoder_config.is_encoder_decoder = False
            self.encoder = m.MT5Stack(encoder_config)
            self.encoder.embed_tokens = self.shared
            decoder_config = copy.deepcopy(config)
            decoder_config.is_decoder = True
            decoder_config.is_encoder_decoder = False
            decoder_config.num_layers = config.num_decoder_layers
            self.decoder = m.MT5Stack(decoder_config)
            self.decoder.embed_tokens = self.shared
            self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
            self.post_init()

        def forward(self, input_ids, attention_mask):
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)[0]
            step = torch.zeros((input_ids.size(0), 1), dtype=torch.long, device=hidden.device)
            out = self.decoder(input_ids=step, encoder_hidden_states=hidden, encoder_attention_mask=attention_mask, use_cache=False)[0]
            if self.config.tie_word_embeddings:
                out = out * self.model_dim ** -0.5
            return self.lm_head(out)[:, 0, SCORE_TOKEN].clamp(0, 25)

    config = m.MT5Config.from_pretrained(MODEL)
    # transformers 5.x silently forces MT5Config.tie_word_embeddings=True even when the checkpoint's config.json
    # explicitly sets `"tie_word_embeddings": false` (as google/metricx-24-hybrid-*-v2p6 does), which wrongly
    # rescales decoder outputs by d_model**-0.5 (1/32 for Large) and collapses the 0..25 MQM scale to ~0..0.78.
    cfg_json_path = os.path.join(MODEL, "config.json")
    if os.path.isfile(cfg_json_path):
        with open(cfg_json_path, encoding="utf-8") as cfh:
            raw_cfg = json.load(cfh)
        if "tie_word_embeddings" in raw_cfg:
            config.tie_word_embeddings = bool(raw_cfg["tie_word_embeddings"])
    state = torch.load(os.path.join(MODEL, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(hasattr(v, "shape") for v in state.values()):
        raise SystemExit("the weights are not a plain state dictionary: not loaded")
    model = MT5ForRegression(config)
    missing, unexpected = model.load_state_dict(state, strict=False)
    left = [k for k in missing if k not in ("encoder.embed_tokens.weight", "decoder.embed_tokens.weight")]
    if left or unexpected:
        raise SystemExit("the state dictionary does not fit the model: missing %s, unexpected %s" % (left[:6], list(unexpected)[:6]))
    if (
        model.encoder.embed_tokens.weight is not model.shared.weight
        or model.decoder.embed_tokens.weight is not model.shared.weight
    ):
        raise SystemExit("MT5ForRegression embedding tying failed: encoder/decoder embed_tokens are not tied to shared")
    model.eval().to(device)
    tokenizer = transformers.T5Tokenizer.from_pretrained(TOKENIZER)       # the class named: the folder has no tokenizer.json
    return model, tokenizer


def score_pairs(pairs, device, batch, loaded=None):
    """pairs: [(source, hypothesis)] -> their scores, in order"""
    import torch
    model, tok = loaded if loaded is not None else load_model(device)
    enc = []
    for src, hyp in pairs:
        ids = tok("source: " + src + " candidate: " + hyp, max_length=MAX_INPUT, truncation=True)["input_ids"]
        enc.append(ids[:-1] if ids[-1] == tok.eos_token_id else ids)        # as predict.py: the end token comes off
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = [None] * len(enc)
    with torch.inference_mode():
        for a in range(0, len(order), batch):
            rows = [enc[i] for i in order[a:a + batch]]
            width = max(len(r) for r in rows)
            ids = torch.zeros((len(rows), width), dtype=torch.long)
            mask = torch.zeros((len(rows), width), dtype=torch.long)
            for j, r in enumerate(rows):
                ids[j, :len(r)] = torch.tensor(r)
                mask[j, :len(r)] = 1
            got = model(ids.to(device), mask.to(device)).float().cpu().tolist()
            for i, s in zip(order[a:a + batch], got):
                out[i] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags")
    ap.add_argument("--kinds", default="trans,ldoc,instr")
    ap.add_argument("--limit", type=int, default=0, help="the shortest N tasks of every kind only (a try of the script)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(EP.P4_DIR, "qe.jsonl"))
    ap.add_argument("--again", action="store_true", help="pairs scored before are scored again (the first of a tag and a task is kept otherwise)")
    ap.add_argument("--summary-only", action="store_true", help="nothing scored: the table of what the file holds")
    a = ap.parse_args()
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    tags, kinds = a.tags.split(","), a.kinds.split(",")

    def jsonl(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)

    def answer_of(r):                      # as p4_eval.answer_of, which is not imported: it brings the whole scoring in
        call = next((c for x in r["turns"] if x["role"] == "assistant" for c in x.get("tool_calls") or []), None)
        return call["arguments"].get("content", "") if call else next((x["answer"] for x in r["turns"] if x["role"] == "assistant"), "")

    tasks = {r["id"]: r for r in jsonl(os.path.join(EP.DATA_EVAL_DIR, "tasks_eval.jsonl")) if r["kind"] in kinds}
    runs = {}
    for r in jsonl(os.path.join(EP.P4_DIR, "runs.jsonl")):
        if r.get("tag") in tags and r.get("ok") and r["id"] in tasks:
            runs.setdefault(r["tag"], {}).setdefault(r["id"], r)
    old = [json.loads(l) for l in open(a.out, encoding="utf-8") if l.strip()] if os.path.isfile(a.out) else []
    have = {(r["tag"], r["id"]) for r in old if r["kind"] in kinds}
    rows = []
    loaded = None
    t0 = time.time()
    for tag in ([] if a.summary_only else tags):
        if tag not in runs:
            print("no run of %s on these tasks" % tag)
            continue
        mine = []
        for i, r in sorted(runs[tag].items()):
            task = tasks[i]
            if "\n\n" not in task["turns"][0].get("content", ""):
                continue
            source = task["turns"][0]["content"].split("\n\n", 1)[1].strip()
            if not a.limit and (tag, i) in have and not a.again:
                continue                                   # scored once: a run of a tag and a task
            said = answer_of(r)
            if task["kind"] == "ldoc":
                # a whole document is more than the 1,536 tokens of the input: the candidate was cut off whole, and every
                # model read the same (0.54 each, on 2026-12-09 06:31; those rows are taken out of the file).  So the head
                # of the document: paragraphs of the source until some 1,600 letters, and as many of the answer - a leading
                # line shorter than 80 letters before a first paragraph of 200 and more taken for a preamble and left out
                ps = [p.strip() for p in source.split("\n\n") if p.strip()]
                source, n = [], 0
                for p in ps:
                    source.append(p)
                    n += len(p)
                    if n > 1600 or len(source) == 4:
                        break
                qs = [q.strip() for q in said.split("\n\n") if q.strip()]
                if len(qs) > 1 and ps and len(ps[0]) >= 200 and len(qs[0]) < 80:
                    qs = qs[1:]
                source, said = "\n\n".join(source), "\n\n".join(qs[:len(source)])
            mine.append((i, task, source, said))
        if a.limit:
            mine = sorted(mine, key=lambda x: len(x[2]) + len(x[3]))[:a.limit]
        if mine and loaded is None:
            loaded = load_model(device)
        scores = score_pairs([(s, h) for _, _, s, h in mine], device, a.batch, loaded=loaded) if mine else []
        for (i, task, _, _), s in zip(mine, scores):
            rows.append({"tag": tag, "id": i, "kind": task["kind"], "src": task.get("src"), "tgt": task["tgt"], "score": s})
        print("%s: %d pairs scored in %.0f s on %s%s" % (tag, len(mine), time.time() - t0, device, "" if mine or tag not in runs else " (every one of them was scored before: --again scores them again)"))
    done = {(r["tag"], r["id"]) for r in rows}
    if rows and not a.summary_only:
        with open(a.out, "w", encoding="utf-8") as fh:
            for r in [x for x in old if (x["tag"], x["id"]) not in done] + rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    rows = [x for x in old if (x["tag"], x["id"]) not in done] + rows
    rows = [r for r in rows if r["kind"] in kinds]
    every = [t for t in tags + ["stock"] + sorted({r["tag"] for r in rows}) if t in {r["tag"] for r in rows}]
    seen = set()
    every = [t for t in every if not (t in seen or seen.add(t))]
    first = "stock" if "stock" in every else (every[0] if every else tags[0])
    print("MetricX-24 QE on %s, the MQM scale (0 the best, 25 the worst): mean / median" % ",".join(kinds))
    langs = sorted({r["tgt"] for r in rows})
    for kind in kinds:
        here = [r for r in rows if r["kind"] == kind]
        if not here:
            continue
        print("%s (%d tasks a tag)" % (kind, len({r["id"] for r in here})))
        for tag in every:
            v = [r["score"] for r in here if r["tag"] == tag]
            if not v:
                continue
            by = "  ".join("%s %.1f" % (l, statistics.mean(r["score"] for r in here if r["tag"] == tag and r["tgt"] == l)) for l in langs if any(r["tag"] == tag and r["tgt"] == l for r in here))
            print("  %-12s %5.2f / %5.2f   by the answer's language: %s" % (tag, statistics.mean(v), statistics.median(v), by))
        base = {r["id"]: r["score"] for r in here if r["tag"] == first}
        for tag in every:
            if tag == first:
                continue
            d = [r["score"] - base[r["id"]] for r in here if r["tag"] == tag and r["id"] in base]
            if len(d) > 1:
                spread = 1.96 * statistics.pstdev(d) / len(d) ** 0.5
                better = sum(1 for x in d if x < -0.5)
                worse = sum(1 for x in d if x > 0.5)
                print("  %-12s against %s: %+.2f [%+.2f, %+.2f] over %d pairs; better by more than 0.5 in %d, worse in %d" % (
                    tag, first, statistics.mean(d), statistics.mean(d) - spread, statistics.mean(d) + spread, len(d), better, worse))
    print("rows: %s" % a.out)


if __name__ == "__main__":
    main()
