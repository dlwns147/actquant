"""E-0061 GSM8K runner: the E-0054 harness settings (hybridquant scripts/run_gsm8k.py: first 200 problems of the saved
subset, thinking mode, chat template + 'Please reason step by step, and put your final answer within \\boxed{}.',
sampling T 1.0 / top-p 0.95 / top-k 20 / min-p 0, max_new_tokens 4096, left padding, model.generate; score = last
\\boxed{} (else last number after </think>) == gold after normalize_answer), with the E-0061 cache session (KIVI KV +
S8EF state, e61.Sess61) applied by a logits processor after every forward call instead of hybridquant's store hooks.
Signals: an lm_head forward hook keeps the top-5 log-probs of the RAW logits at every step; per problem the row
records the first-answer-token signals (the first token of the final \\boxed{...} content: top1 - top2 log-prob
margin, log p of the generated token if in the top 5). Rows -> <out>/rows_gsm8k.jsonl (resumable on (idx, cell)).
"""
import argparse
import base64
import json
import os
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from transformers import DynamicCache, LogitsProcessor, LogitsProcessorList  # noqa: E402

from common59 import load_model, log  # noqa: E402
from e61 import CELLS, Sess61, WeightSets, wkey, write_jsonl  # noqa: E402
from hybridquant.eval import extract_answer, normalize_answer, repeat_ratio  # noqa: E402

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
SUBSET = "/SSD/actquant_rloop/E-0054/hybridquant/results/gsm8k_subset200.json"
GEN = dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=20, min_p=0.0)

ap = argparse.ArgumentParser()
ap.add_argument("--cells", default="all")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--bs", type=int, default=200)
ap.add_argument("--max_new", type=int, default=4096)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
want = list(CELLS) if a.cells == "all" else a.cells.split(",")
assert all(w in CELLS for w in want), want

from datasets import load_dataset  # noqa: E402

ds = load_dataset("openai/gsm8k", "main", split="test")
idx = json.load(open(SUBSET))["indices"][:200][a.start:a.start + a.n]
problems = [(i, ds[i]["question"], normalize_answer(ds[i]["answer"].split("####")[-1])) for i in idx]
model, tok, impl = load_model()
tok.padding_side = "left"
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
wkeys = []
for c in want:
    k = wkey(CELLS[c])
    if k not in wkeys:
        wkeys.append(k)
ws = WeightSets(model, wkeys)
log("cells", want, "weight sets", wkeys, "problems", len(problems))
fname = os.path.join(a.out, "rows_gsm8k.jsonl")
done = set()
if os.path.exists(fname):
    for x in open(fname):
        r = json.loads(x)
        done.add((r["idx"], r["cell"]))

SIG = []


def lm_hook(m, inp, out):
    lp = torch.log_softmax(out[:, -1].float(), -1)
    v, i = torch.topk(lp, 5, -1)
    SIG.append((v.half(), i.int()))


class SessProc(LogitsProcessor):
    def __init__(self, sess, cache, pmask):
        self.sess, self.cache, self.pmask = sess, cache, pmask
        self.n = 0

    def __call__(self, input_ids, scores):
        n_cache = self.cache.layers[self.sess.att[0]].keys.shape[-2]
        B = self.pmask.shape[0]
        extra = n_cache - self.pmask.shape[1]
        valid = torch.cat([self.pmask, torch.ones(B, extra, dtype=torch.bool, device=self.pmask.device)], 1)
        self.sess.after_forward(self.cache, valid, record=(self.n == 0))
        self.n += 1
        return scores


def first_answer_pos(ids, text):
    """Token index of the first token of the final \\boxed{...} content (None if no boxed answer)."""
    c = text.rfind("\\boxed{")
    if c < 0:
        return None
    c += len("\\boxed{")
    lo, hi = 0, len(ids) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if len(tok.decode(ids[:mid + 1], skip_special_tokens=True)) > c:
            hi = mid
        else:
            lo = mid + 1
    return lo


hk = model.lm_head.register_forward_hook(lm_hook)
for c in want:
    cc = CELLS[c]
    ws.set(wkey(cc))
    todo = [p for p in problems if (p[0], c) not in done]
    log("cell", c, "todo", len(todo))
    ncor = 0
    for b in range(0, len(todo), a.bs):
        batch = todo[b:b + a.bs]
        prompts = [tok.apply_chat_template([{"role": "user", "content": q + PROMPT_SUFFIX}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True) for _, q, _ in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda:0")
        cache = DynamicCache(config=model.config)
        sess = Sess61(model, cc)
        proc = SessProc(sess, cache, enc["attention_mask"].bool())
        SIG.clear()
        torch.manual_seed(a.seed * 1_000_003 + batch[0][0])
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, past_key_values=cache, max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id,
                                 logits_processor=LogitsProcessorList([proc]), **GEN)
        dt = time.time() - t0
        P0 = enc["input_ids"].shape[1]
        new = out[:, P0:].tolist()
        sv = torch.stack([s[0] for s in SIG], 0).float().cpu()  # [T, B, 5]
        si = torch.stack([s[1] for s in SIG], 0).cpu()
        rows = []
        for j, ((i, q, gold), ids) in enumerate(zip(batch, new)):
            if tok.pad_token_id != tok.eos_token_id and tok.pad_token_id in ids:
                ids = ids[:ids.index(tok.pad_token_id)]
            text = tok.decode(ids, skip_special_tokens=True)
            ans = extract_answer(text)
            ok = normalize_answer(ans) == gold
            ncor += ok
            fp = first_answer_pos(ids, text)
            sig = dict(fa_pos=fp, margin=None, fa_lp=None, fa_top5_ids=None, fa_top5_lp=None)
            if fp is not None and fp < sv.shape[0]:
                v, ii = sv[fp, j], si[fp, j]
                sig.update(margin=float(v[0] - v[1]), fa_top5_ids=[int(x) for x in ii],
                           fa_top5_lp=[round(float(x), 4) for x in v],
                           fa_lp=(float(v[(ii == ids[fp]).nonzero()[0, 0]]) if (ii == ids[fp]).any() else None),
                           fa_token=tok.decode([ids[fp]]))
            hit = len(ids) >= a.max_new
            no_box = "\\boxed{" not in text
            ftype = "correct" if ok else ("cap" if hit and no_box else ("no_answer" if ans is None else "wrong_number"))
            rows.append(dict(idx=i, task="gsm8k", cell=c, w=cc["w"], wq=cc["wq"], kv=cc["kv"], state=cc["state"],
                             gold=gold, answer=ans, correct=int(ok), ftype=ftype, n_tokens=len(ids), hit_budget=hit,
                             boxed=not no_box, repeat_ratio=repeat_ratio(ids), **sig,
                             text_zlib_b64=base64.b64encode(zlib.compress(text.encode())).decode(),
                             sec_batch=round(dt, 1), bs=len(batch), sec=round(dt / len(batch), 2),
                             state_relerr_prefill=(sum(sess.stats["state_relerr"].values()) /
                                                   max(1, len(sess.stats["state_relerr"])))
                             if sess.stats["state_relerr"] else None, seed=a.seed))
        write_jsonl(fname, rows)
        log("cell", c, f"batch {b}: {len(batch)} problems {dt:.0f}s steps {len(SIG)}",
            "acc", round(sum(r["correct"] for r in rows) / len(rows), 3),
            "mean tok", round(sum(r["n_tokens"] for r in rows) / len(rows)))
        del cache, sess, proc, out
        torch.cuda.empty_cache()
    if todo:
        log("cell", c, "acc", round(ncor / len(todo), 3), "on", len(todo))
hk.remove()
log("done")
