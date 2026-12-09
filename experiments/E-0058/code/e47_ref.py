"""E-0057 copy of experiments/E-0047/code/common.py (reference implementation for the overlap check and the s3_dec
equality sanity test; only the search_tf5 path changed).

E-0047 shared helpers: model loading, the synthetic multi-record lookup generator, arm runner, failure typing."""
from __future__ import annotations

import json
import os
import random
import string
import sys
import time

os.environ["USE_HUB_KERNELS"] = "NO"  # no hub kernels (offline; the stock torch GDN / Mamba2 paths)
import torch  # noqa: E402

sys.path.insert(0, "/SSD/actquant_rloop/work/search_tf5")  # E-0057: path fixed to the live tf5 copy (site notes)
from model.hybrid import HybridQ, prefill, clone_cache  # noqa: E402

MODELS = {
    "Qwen3.5-4B": "/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B",
    "Nemotron-3-Nano-4B": "/SSD/huggingface/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
}
WIKI = ("/SSD/huggingface/hub/datasets--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/"
        "wikitext-2-raw-v1/{split}-00000-of-00001.parquet")

ADJ = ("silver golden crimson amber violet scarlet copper purple orange yellow green brown black white gray pink "
       "bright quiet gentle silent rapid frozen hidden ancient broken empty heavy hollow lucky mighty noble proud "
       "rough smooth sharp sweet tiny vast wild young bold brave calm clever eager fancy happy jolly kind lazy").split()
ANI = ("falcon tiger rabbit otter badger eagle salmon beaver turtle spider monkey donkey camel zebra lizard parrot "
       "pigeon wolf bear fox horse mouse goose duck snake shark whale frog sheep goat lion cat dog owl deer bee "
       "crab seal swan crow hawk moth ant bat cow pig rat").split()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load(name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = MODELS[name]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda:0")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    impl = getattr(model.config, "_attn_implementation", None)
    tc = getattr(model.config, "text_config", None)
    if tc is not None:
        impl = f"{impl}/text:{getattr(tc, '_attn_implementation', None)}"
    log("loaded", name, type(model).__name__, "attn", impl)
    return model, tok, impl


def single_token_words(tok, words):
    out = []
    for w in words:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            out.append((w, ids[0]))
    return out


def wiki_paragraphs(split="train"):
    import pandas as pd
    df = pd.read_parquet(WIKI.format(split=split))
    paras = [t.strip() for t in df["text"].tolist() if len(t.strip()) > 200 and not t.strip().startswith("=")]
    return paras


def chat_text(tok, user, prefix):
    try:
        t = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    except Exception:
        t = f"{user}\n\n"
    return t + prefix


def make_prompts(tok, n, seed, lengths, paras, n_rec=16, prefix_rng=(4, 8)):
    """Synthetic multi-record lookup: n_rec records whose keys share a P-char prefix (P in prefix_rng), inside
    wikitext filler of ~L tokens. Value = '<adj> <animal>' (each a single token; unique adj and animal per prompt)."""
    rng = random.Random(seed)
    adjs = single_token_words(tok, ADJ)
    anis = single_token_words(tok, ANI)
    assert len(adjs) >= n_rec and len(anis) >= n_rec, (len(adjs), len(anis))
    alnum = string.ascii_uppercase + string.digits
    out = []
    for i in range(n):
        L = lengths[i % len(lengths)]
        P = rng.randint(*prefix_rng)
        pre = "".join(rng.choice(alnum) for _ in range(P))
        sufs = set()
        while len(sufs) < n_rec:
            sufs.add("".join(rng.choice(alnum) for _ in range(3)))
        sufs = sorted(sufs)  # sets iterate in PYTHONHASHSEED order: sort first so prompts are identical across processes
        rng.shuffle(sufs)
        keys = [pre + s for s in sufs]
        A = rng.sample(adjs, n_rec)
        N = rng.sample(anis, n_rec)
        recs = [dict(key=k, adj=a[0], ani=b[0], adj_id=a[1], ani_id=b[1]) for k, a, b in zip(keys, A, N)]
        # filler to ~L tokens (1.3 tokens/word rough; trimmed by tokens below)
        start = rng.randrange(len(paras))
        fill, ntok, j = [], 0, start
        while ntok < L - 120 - 16 * 16:
            p = paras[j % len(paras)]
            fill.append(p)
            ntok += len(tok.encode(p, add_special_tokens=False))
            j += 1
        sents = []
        for p in fill:
            sents.extend([s.strip() + "." for s in p.split(" . ") if s.strip()])
        pos = sorted(rng.sample(range(len(sents) + 1), n_rec))
        order = list(range(n_rec))
        rng.shuffle(order)
        body, k = [], 0
        for si in range(len(sents) + 1):
            while k < n_rec and pos[k] == si:
                r = recs[order[k]]
                body.append(f"The value of record {r['key']} is {r['adj']} {r['ani']}.")
                k += 1
            if si < len(sents):
                body.append(sents[si])
        target = rng.randrange(n_rec)
        q = recs[target]
        ctx = ("Below is a long document. Some sentences store the values of records.\n\n" + " ".join(body))
        question = f"\n\nQuestion: What is the value of record {q['key']}? Answer with the value only."
        full = chat_text(tok, ctx + question, f"The value of record {q['key']} is")
        cut = full.index("\n\nQuestion:")
        ctx_ids = tok.encode(full[:cut], add_special_tokens=False)
        q_ids = tok.encode(full[cut:], add_special_tokens=False)
        out.append(dict(pid=f"s{seed}-{i}", seed=seed, L=L, P=P, n_ctx=len(ctx_ids), n_q=len(q_ids), target=target,
                        depth=pos[order.index(target)] / max(1, len(sents)), recs=recs, ctx_ids=ctx_ids, q_ids=q_ids,
                        gold=f"{q['adj']} {q['ani']}", gold_ids=[q["adj_id"], q["ani_id"]]))
    return out


def classify(text, pr):
    """correct / wrong_record / splice / malformed, and the parsed record id (index) or None."""
    w = [x.strip(".,;:!?'\"*()").lower() for x in text.strip().split()]
    w = [x for x in w if x]
    adj = {r["adj"]: i for i, r in enumerate(pr["recs"])}
    ani = {r["ani"]: i for i, r in enumerate(pr["recs"])}
    if len(w) >= 2 and w[0] in adj and w[1] in ani:
        a, b = adj[w[0]], ani[w[1]]
        if a == b:
            return ("correct" if a == pr["target"] else "wrong_record"), a
        return "splice", None
    return "malformed", None


@torch.no_grad()
def run_arm(model, sess_cfg, ctx_cache, pr, ctx_logits, gen_tokens=6, eos_ids=()):
    """From an FP context cache: snapshot-quantize, feed the question token by token (writeback if the regime says so),
    read the first-answer-token margin, teacher-force the gold answer (NLL), and greedily generate."""
    dev = next(model.parameters()).device
    s = HybridQ(model, sess_cfg)
    cache = clone_cache(ctx_cache)
    s.snapshot(cache, record=True)
    logits = None
    for t in pr["q_ids"]:
        logits = s.step(torch.tensor([[t]], device=dev), cache)
    lp = torch.log_softmax(logits[0], -1)
    first_ids = [r["adj_id"] for r in pr["recs"]]
    g = pr["target"]
    rec_lp = lp[first_ids]
    others = torch.cat([rec_lp[:g], rec_lp[g + 1:]])
    margin = float(rec_lp[g] - others.max())
    top_rec = int(rec_lp.argmax())
    p_gold_first = float(rec_lp[g].exp())
    # teacher-forced gold answer NLL (second token conditioned on the gold first token)
    c2 = clone_cache(cache)
    s2 = s.fork()
    l2 = s2.step(torch.tensor([[pr["gold_ids"][0]]], device=dev), c2)
    gold_lp = [float(lp[pr["gold_ids"][0]]), float(torch.log_softmax(l2[0], -1)[pr["gold_ids"][1]])]
    nll = -sum(gold_lp)
    del c2
    # greedy generation
    gen = []
    cur = int(logits[0].argmax())
    for _ in range(gen_tokens):
        gen.append(cur)
        if cur in eos_ids:
            break
        lg = s.step(torch.tensor([[cur]], device=dev), cache)
        cur = int(lg[0].argmax())
    del cache
    return dict(margin=margin, top_rec=top_rec, p_gold_first=p_gold_first, nll=nll, gold_lp=gold_lp, gen_ids=gen,
                state_relerr=s.stats["state_relerr"])


def write_jsonl(path, rows, mode="a"):
    with open(path, mode) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
