"""E-0059 shared helpers. Lines between the markers are copied unchanged from experiments/E-0058/code/common58.py
(= E-0057's generator with extended word lists, locked answer rule with case-preserving match, newline / EOS stops,
chunked prefill, answer()). E-0059 additions (MK-NIAH 16K generator, weight arms 8/3/2-bit RTN g128 with 8-bit
group-granular restores, byte accounting) are at the end. The hybrid stack is imported read-only from search_tf5.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import string
import sys
import time

os.environ["USE_HUB_KERNELS"] = "NO"  # offline: the stock torch GDN path (as E-0047)
import torch  # noqa: E402

sys.path.insert(0, "/SSD/actquant_rloop/work/search_tf5")
from model.hybrid import HybridQ, clone_cache  # noqa: E402,F401
from model.hybrid.hybridq import decoder_layers, fq_asym, layer_kinds  # noqa: E402,F401

MODEL_PATH = "/SSD/huggingface/Qwen/Qwen3.5-2B"
WIKI = ("/SSD/huggingface/hub/datasets--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/"
        "wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
CHUNK = 64
N_REC = 64
SEED = 59001
LENGTHS = (8192,)
N_PER_LEN = 100
GEN_CAP = 64

# ===== copied from E-0058 common58.py (ADJ / ANI / PUNCT and log .. write_jsonl) =====
ADJ = ("silver golden crimson amber violet scarlet copper purple orange yellow green brown black white gray pink "
       "bright quiet gentle silent rapid frozen hidden ancient broken empty heavy hollow lucky mighty noble proud "
       "rough smooth sharp sweet tiny vast wild young bold brave calm clever eager fancy happy jolly kind lazy "
       "red blue dark light cold warm hot dry wet soft hard loud slow fast strong weak rich poor clean dirty "
       "fresh old new long short tall small big huge thin thick deep flat round square narrow wide royal "
       "magic secret simple strange famous honest polite rare common modern classic grand humble loyal fierce "
       "shiny dusty rusty misty sunny rainy windy snowy stormy cloudy foggy icy fiery steady cheap free safe").split()
ANI = ("falcon tiger rabbit otter badger eagle salmon beaver turtle spider monkey donkey camel zebra lizard parrot "
       "pigeon wolf bear fox horse mouse goose duck snake shark whale frog sheep goat lion cat dog owl deer bee "
       "crab seal swan crow hawk moth ant bat cow pig rat "
       "dolphin elephant giraffe kangaroo leopard panther penguin raccoon squirrel hamster chicken rooster "
       "lobster octopus oyster pelican buffalo cheetah gorilla hippo jaguar koala llama moose mule panda puppy "
       "kitten pony bull ox lamb calf hen fish worm snail beetle wasp fly flea tick toad newt eel cod trout "
       "tuna bass carp squid jelly hound mare stag boar hare mole vole wren lark robin finch dove raven "
       "goat yak elk bison ape").split()
PUNCT = ".,;:!?'\"*()`_[]{}<>"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_PATH)


def load_model():
    from transformers import AutoModelForCausalLM
    tok = load_tok()
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda:0")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    impl = getattr(model.config, "_attn_implementation", None)
    tc = getattr(model.config, "text_config", None)
    if tc is not None:
        impl = f"{impl}/text:{getattr(tc, '_attn_implementation', None)}"
    log("loaded", MODEL_PATH, type(model).__name__, "attn", impl)
    return model, tok, impl


def single_token_words(tok, words):
    out, seen = [], set()
    for w in words:
        if w in seen:
            continue
        seen.add(w)
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            out.append((w, ids[0]))
    return out


def word_lists(tok):
    adjs = single_token_words(tok, ADJ)
    anis = single_token_words(tok, ANI)
    clash = {w for w, _ in adjs} & {w for w, _ in anis}
    assert not clash, clash
    assert len(adjs) >= N_REC and len(anis) >= N_REC, (len(adjs), len(anis))
    return adjs, anis


def wiki_paragraphs(split="train"):
    import pandas as pd
    df = pd.read_parquet(WIKI.format(split=split))
    return [t.strip() for t in df["text"].tolist() if len(t.strip()) > 200 and not t.strip().startswith("=")]


def chat_text(tok, user, prefix):
    t = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True,
                                enable_thinking=False)
    return t + prefix


def make_prompts(tok, paras, n_per_len=N_PER_LEN, seed=SEED, lengths=LENGTHS, n_rec=N_REC, prefix_rng=(4, 8)):
    """E-0047's generator with 64 records: keys share a P-char prefix (P in 4..8); value '<adj> <animal>' (each one
    token; unique adj and animal per prompt) inside wikitext filler of ~L tokens. Prompts alternate lengths:
    index i has length lengths[i % len(lengths)], so 2 * n_per_len prompts in all."""
    rng = random.Random(seed)
    adjs, anis = word_lists(tok)
    alnum = string.ascii_uppercase + string.digits
    out = []
    for i in range(n_per_len * len(lengths)):
        L = lengths[i % len(lengths)]
        P = rng.randint(*prefix_rng)
        pre = "".join(rng.choice(alnum) for _ in range(P))
        sufs = set()
        while len(sufs) < n_rec:
            sufs.add("".join(rng.choice(alnum) for _ in range(3)))
        sufs = sorted(sufs)
        rng.shuffle(sufs)
        keys = [pre + s for s in sufs]
        A = rng.sample(adjs, n_rec)
        N = rng.sample(anis, n_rec)
        recs = [dict(key=k, adj=a[0], ani=b[0], adj_id=a[1], ani_id=b[1]) for k, a, b in zip(keys, A, N)]
        start = rng.randrange(len(paras))
        fill, ntok, j = [], 0, start
        budget = L - 160 - n_rec * 22  # records take ~20 tokens each
        while ntok < budget:
            p = paras[j % len(paras)]
            fill.append(p)
            ntok += len(tok.encode(p, add_special_tokens=False))
            j += 1
        sents = []
        for p in fill:
            sents.extend([s.strip() + "." for s in p.split(" . ") if s.strip()])
        pos = sorted(rng.sample(range(len(sents) + 1), n_rec))
        order = list(range(n_rec))
        rng.shuffle(order)  # order[k] = record placed k-th in the document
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
        ctx = "Below is a long document. Some sentences store the values of records.\n\n" + " ".join(body)
        question = f"\n\nQuestion: What is the value of record {q['key']}? Answer with the value only."
        full = chat_text(tok, ctx + question, f"The value of record {q['key']} is")
        cut = full.index("\n\nQuestion:")
        ctx_ids = tok.encode(full[:cut], add_special_tokens=False)
        q_ids = tok.encode(full[cut:], add_special_tokens=False)
        doc_rank = [order.index(r) for r in range(n_rec)]  # rank of record r in document order
        out.append(dict(pid=f"s{seed}-{i}", seed=seed, L=L, P=P, n_ctx=len(ctx_ids), n_q=len(q_ids), target=target,
                        depth=pos[order.index(target)] / max(1, len(sents)), doc_rank=doc_rank, recs=recs,
                        ctx_ids=ctx_ids, q_ids=q_ids, gold=f"{q['adj']} {q['ani']}",
                        gold_ids=[q["adj_id"], q["ani_id"]], text_sha=hashlib.sha256(full.encode()).hexdigest()))
    return out


def ids_sha(pr):
    return hashlib.sha256(json.dumps([pr["ctx_ids"], pr["q_ids"]]).encode()).hexdigest()


def position_third(pr):
    r = pr["doc_rank"][pr["target"]]
    return "first" if r < N_REC / 3 else ("middle" if r < 2 * N_REC / 3 else "last")


# ------------------------------------------------------------------------------------------------ locked answer rule
def norm_answer(ans: str) -> str:
    """Locked rule: strip only allowed punctuation and whitespace at the ENDS; case and internal whitespace are kept
    (exec_3, launch_2 issue 1: no lowercasing, no whitespace collapsing)."""
    s = ans.split("\n", 1)[0]
    return s.strip(PUNCT + " \t\r\f\v")


def classify(ans: str, pr):
    """Locked rule: the COMPLETE scored answer (generated text up to the newline / EOS stop or the 64-token cap), after
    stripping allowed punctuation / whitespace at its ends, must equal one record value. Returns (ftype, record idx,
    subtype) with ftype in correct / wrong_record / malformed; subtype 'splice' marks a malformed answer that is the
    adj of one record and the animal of another (reported in the breakdown, scored malformed)."""
    s = norm_answer(ans)
    vals = {f"{r['adj']} {r['ani']}": i for i, r in enumerate(pr["recs"])}
    if s in vals:
        i = vals[s]
        return ("correct" if i == pr["target"] else "wrong_record"), i, None
    w = s.split(" ")
    if len(w) == 2:
        adj = {r["adj"]: i for i, r in enumerate(pr["recs"])}
        ani = {r["ani"]: i for i, r in enumerate(pr["recs"])}
        if w[0] in adj and w[1] in ani:
            return "malformed", None, "splice"
    return "malformed", None, None


def stop_ids(tok):
    """EOS ids and every token whose decoded text contains a newline."""
    s = set(x for x in [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                        tok.convert_tokens_to_ids("<|endoftext|>")] if isinstance(x, int) and x >= 0)
    n = len(tok)
    for i in range(n):
        if "\n" in tok.decode([i]):
            s.add(i)
    return s


@torch.no_grad()
def chunked_prefill(model, ctx_ids, sess=None, chunk=CHUNK):
    """Prefill ctx_ids in `chunk`-token forward calls. With sess (ingestion writeback) the recurrent state is rounded
    after every chunk (the last, possibly shorter, chunk included = the end-of-prefill snapshot point); the rounding
    error of the last call is recorded in sess.stats['state_relerr']."""
    dev = next(model.parameters()).device
    cache, logits = None, None
    n = len(ctx_ids)
    for a in range(0, n, chunk):
        ids = torch.tensor([ctx_ids[a:a + chunk]], device=dev)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        logits = out.logits[:, -1].float()
        if sess is not None:
            sess.quant_state(cache, record=(a + chunk >= n))
    return cache, logits


@torch.no_grad()
def answer(model, sess, cache, pr, stops, gen_cap=GEN_CAP, after_q=None):
    """Question token by token (writeback after each if the regime says so; KIVI after each), read the first answer
    token's signals, then greedy generation up to a stop token (EOS / any newline token) or gen_cap tokens."""
    dev = next(model.parameters()).device
    logits = None
    for t in pr["q_ids"]:
        logits = sess.step(torch.tensor([[t]], device=dev), cache)
    lp = torch.log_softmax(logits[0], -1)
    first_ids = [r["adj_id"] for r in pr["recs"]]
    g = pr["target"]
    rec_lp = lp[first_ids]
    others = torch.cat([rec_lp[:g], rec_lp[g + 1:]])
    top5 = torch.topk(lp, 5)
    sig = dict(margin=float(rec_lp[g] - others.max()), top_rec=int(rec_lp.argmax()),
               gold_first_lp=float(lp[pr["gold_ids"][0]]), p_gold_first=float(lp[pr["gold_ids"][0]].exp()),
               top5_ids=[int(x) for x in top5.indices], top5_lp=[round(float(x), 4) for x in top5.values])
    q_logits = logits.clone()
    if after_q is not None:  # E-0058: key capture at the query position (cache = context + question, before decoding)
        after_q(cache)
    gen, stopped = [], None
    cur = int(logits[0].argmax())
    for _ in range(gen_cap):
        gen.append(cur)
        if cur in stops:
            stopped = cur
            break
        lg = sess.step(torch.tensor([[cur]], device=dev), cache)
        cur = int(lg[0].argmax())
    return sig, gen, stopped, q_logits


def scored_text(tok, gen):
    """The scored answer: generated text up to the stop. A terminal EOS token (eos / <|im_end|> / <|endoftext|>) is
    dropped; the remaining tokens are decoded with skip_special_tokens=False (so a non-stop special token inside the
    answer stays in the text) and the text before the first newline is kept (exec_3, launch_2 issue 2)."""
    gen = list(gen)
    if gen and gen[-1] in eos_ids(tok):
        gen = gen[:-1]
    t = tok.decode(gen, skip_special_tokens=False)
    return t.split("\n", 1)[0]


def eos_ids(tok):
    return set(x for x in [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                           tok.convert_tokens_to_ids("<|endoftext|>")] if isinstance(x, int) and x >= 0)


def write_jsonl(path, rows, mode="a"):
    with open(path, mode) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ===== end of copy =====


# ===================================================================================================== E-0059 additions
MK_SEED, LK_SEED = 59101, 59001          # development evaluation items (100 each)
MK_DEV_SEED, LK_DEV_SEED = 59201, 59002  # Fisher development prompts (separate)
MK_LEN, LK_LEN = 16384, 8192
N_NEEDLE = 4  # RULER niah_multikey_1: 1 queried needle + 3 distractor needles with other keys
W_GROUP = 128
SKIP = ("lm_head", "embed", "visual", "mtp")
PF_CHUNK = 1024


def make_mk(tok, paras, n=100, seed=MK_SEED, L=MK_LEN):
    """RULER-style MK-NIAH (multikey_1): N_NEEDLE sentences 'One of the special magic numbers for <adj>-<animal> is:
    <7-digit>.' at uniform random depths in wikitext filler of ~L tokens; one key is queried. Values in a prompt have
    distinct first digits (so the first answer token separates them); keys use distinct words. The answer prefix
    ends with ' is ' so the first generated token is the value's first digit."""
    rng = random.Random(seed)
    adjs, anis = word_lists(tok)
    tid = {str(d): tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)}
    out = []
    for i in range(n):
        A, N = rng.sample(adjs, N_NEEDLE), rng.sample(anis, N_NEEDLE)
        firsts = rng.sample("123456789", N_NEEDLE)
        recs = []
        for a, b, d in zip(A, N, firsts):
            v = d + "".join(rng.choice(string.digits) for _ in range(6))
            recs.append(dict(key=f"{a[0]}-{b[0]}", value=v, adj_id=tid[d]))
        start = rng.randrange(len(paras))
        fill, ntok, j = [], 0, start
        budget = L - 200 - N_NEEDLE * 30
        while ntok < budget:
            p = paras[j % len(paras)]
            fill.append(p)
            ntok += len(tok.encode(p, add_special_tokens=False))
            j += 1
        sents = []
        for p in fill:
            sents.extend([s.strip() + "." for s in p.split(" . ") if s.strip()])
        pos = sorted(rng.sample(range(len(sents) + 1), N_NEEDLE))
        order = list(range(N_NEEDLE))
        rng.shuffle(order)
        body, k = [], 0
        for si in range(len(sents) + 1):
            while k < N_NEEDLE and pos[k] == si:
                r = recs[order[k]]
                body.append(f"One of the special magic numbers for {r['key']} is: {r['value']}.")
                k += 1
            if si < len(sents):
                body.append(sents[si])
        target = rng.randrange(N_NEEDLE)
        q = recs[target]
        ctx = ("Some special magic numbers are hidden within the following text. Make sure to memorize them. "
               "I will quiz you about the numbers afterwards.\n\n" + " ".join(body))
        question = (f"\n\nWhat is the special magic number for {q['key']} mentioned in the provided text?")
        full = chat_text(tok, ctx + question, f"The special magic number for {q['key']} mentioned in the provided text is ")
        cut = full.index("\n\nWhat is the special magic number")
        ctx_ids = tok.encode(full[:cut], add_special_tokens=False)
        q_ids = tok.encode(full[cut:], add_special_tokens=False)
        depth = pos[order.index(target)] / max(1, len(sents))
        out.append(dict(pid=f"mk{seed}-{i}", task="mkniah16k", seed=seed, L=L, n_ctx=len(ctx_ids), n_q=len(q_ids),
                        target=target, depth=depth, recs=recs, ctx_ids=ctx_ids, q_ids=q_ids, gold=q["value"],
                        gold_ids=[q["adj_id"]], text_sha=hashlib.sha256(full.encode()).hexdigest()))
    return out


def make_lk(tok, paras, n=100, seed=LK_SEED, L=LK_LEN):
    P = make_prompts(tok, paras, n_per_len=n, seed=seed, lengths=(L,))
    for p in P:
        p["task"] = "lookup8k"
    return P


def classify_mk(ans, pr):
    """Exact match of the extracted value: the first run of digits in the scored answer (after the locked newline /
    EOS stop). correct = gold value; wrong_record = another needle's value; malformed otherwise."""
    m = re.search(r"\d+", ans)
    if not m:
        return "malformed", None, "no_digits"
    v = m.group(0)
    for i, r in enumerate(pr["recs"]):
        if v == r["value"]:
            return ("correct" if i == pr["target"] else "wrong_record"), i, None
    return "malformed", None, ("partial" if v[:3] == pr["gold"][:3] else "other_number")


def score(ans, pr):
    return classify_mk(ans, pr) if pr["task"] == "mkniah16k" else classify(ans, pr)


def decile(pr):
    return min(9, int(pr["depth"] * 10))


# ----------------------------------------------------------------------------------------------------- weight arms
def linear_names(model):
    _, layers = decoder_layers(model)
    return [(n, m) for n, m in layers.named_modules()
            if isinstance(m, torch.nn.Linear) and not any(x in n for x in SKIP)]


def group_of(W):
    return W_GROUP if W.shape[1] % W_GROUP == 0 else W.shape[1]


def row_bytes(cols, bits, g=W_GROUP):
    """Resident bytes of one output row at `bits`: packed codes + one fp16 scale and one fp16 zero per group."""
    g = min(g, cols)
    return cols * bits / 8 + (cols // g) * 4


def group_delta(bits_hi, bits_lo, g=W_GROUP):
    return g * (bits_hi - bits_lo) / 8


class WeightArms:
    """BF16 + RTN copies (asymmetric min-max, groups of 128 along the input dim = hybridq.quantize_weights) of every
    decoder nn.Linear. spec = {"base": 16|8|3|2, "restore": {name: {"rows": [...], "partial": [row, n_groups] | None}},
    "restore_bits": 8 | 16}. Restored rows take the restore_bits copy; a partial row takes it on its first n groups."""

    @torch.no_grad()
    def __init__(self, model, bits=(8, 3, 2)):
        self.model = model
        self.mods = dict(linear_names(model))
        self.fp = {n: m.weight.data for n, m in self.mods.items()}
        self.q = {b: {n: fq_asym(W, b, group_of(W), -1) for n, W in self.fp.items()} for b in bits}
        self.q[16] = self.fp

    @torch.no_grad()
    def build(self, spec):
        base = self.q[spec["base"]]
        rb = self.q[spec.get("restore_bits", 8)] if spec.get("restore") else None
        t = dict(base)
        for name, r in (spec.get("restore") or {}).items():
            W = base[name].clone()
            rows = r.get("rows") or []
            if rows:
                idx = torch.tensor(rows, device=W.device)
                W[idx] = rb[name][idx]
            if r.get("partial"):
                row, ng = r["partial"]
                c = ng * group_of(W)
                W[row, :c] = rb[name][row, :c]
            t[name] = W
        return t

    @torch.no_grad()
    def set(self, spec):
        t = self.build(spec)
        for name, m in self.mods.items():
            m.weight.data = t[name]

    def bytes(self, spec):
        """Resident decoder-linear weight bytes of the arm (embeddings / LM head excluded: BF16 in every arm)."""
        b0, rbits = spec["base"], spec.get("restore_bits", 8)
        tot = 0.0
        for name, W in self.fp.items():
            R, C = W.shape
            g = group_of(W)
            tot += R * (C * 2 if b0 >= 16 else row_bytes(C, b0, g))
            r = (spec.get("restore") or {}).get(name)
            if r and b0 < 16:
                tot += len(r.get("rows") or []) * (row_bytes(C, rbits, g) - row_bytes(C, b0, g))
                if r.get("partial"):
                    tot += r["partial"][1] * group_delta(rbits, b0, g)
        return tot


def full_restore(wa, names):
    return {n: {"rows": list(range(wa.fp[n].shape[0])), "partial": None} for n in names}


@torch.no_grad()
def prefill(model, ctx_ids, chunk=PF_CHUNK):
    return chunked_prefill(model, ctx_ids, chunk=chunk)
