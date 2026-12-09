"""E-0058 shared helpers, copied from experiments/E-0057/code/common57.py (unchanged generator, word lists, locked
answer rule with case-preserving match, newline / EOS stops, B=1 chunked prefill, answer()); E-0058 changes: SEED 58058,
answer() takes an optional callback after the question (key capture), and the weight-arm machinery at the end
(W4 RTN g128 per linear, BF16 row restores, KIVI configs, byte exchange).

E-0057's file was derived from experiments/E-0047/code/common.py (copied, not imported). The hybrid stack (HybridQ: state fake quant,
KIVI) is imported unchanged from /SSD/actquant_rloop/work/search_tf5/model/hybrid; ingestion writeback is done here by
calling HybridQ.quant_state after every 64-token prefill chunk, so no file of search_tf5 changes.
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
from model.hybrid import HybridQ, clone_cache  # noqa: E402
from model.hybrid.hybridq import layer_kinds  # noqa: E402

MODEL_PATH = "/SSD/huggingface/Qwen/Qwen3.5-2B"
WIKI = ("/SSD/huggingface/hub/datasets--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/"
        "wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
CHUNK = 64
N_REC = 64
SEED = 58058
LENGTHS = (8192, 32768)
N_PER_LEN = 200
GEN_CAP = 64

# E-0047's lists extended (E-0047 had 48 / 48 candidates); filtered below to words that are ONE token (" word") under
# the Qwen3.5-2B tokenizer; >= 64 must remain in each list (asserted).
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


# ----------------------------------------------------------------------------------------------------- arms & runner
# (E-0057's state-arm configs removed; E-0058's arms are defined at the end of this file)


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
def batched_ingest(model, ctx_ids, cfgs, chunk=CHUNK):
    """Ingestion writeback for several state arms at once: one batch row per arm (same tokens), 64-token chunked
    prefill, and after every chunk each row's recurrent state is rounded with ITS arm's bits (fq_state, groups along
    the key dim as HybridQ.quant_state). Returns one B=1 cache per arm and the per-layer rounding error of the last
    (end-of-prefill) rounding per arm. Batching changes only bf16 kernel numerics (measured in sanity.py)."""
    from model.hybrid.hybridq import fq_state, state_key_dim
    kd = state_key_dim(model)
    dev = next(model.parameters()).device
    B = len(cfgs)
    cache = None
    n = len(ctx_ids)
    relerr = [dict() for _ in cfgs]
    for a in range(0, n, chunk):
        ids = torch.tensor([ctx_ids[a:a + chunk]] * B, device=dev)
        out = model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        last = a + chunk >= n
        for i, lay in enumerate(cache.layers):
            rs = getattr(lay, "recurrent_states", None)
            if rs is None or rs.get(0) is None or not lay.has_previous_state.get(0, False):
                continue
            S = rs[0]
            for b, cfg in enumerate(cfgs):
                st = cfg.get("state") or {}
                bits = st.get(i, st.get(str(i), 16))
                if bits is None or bits >= 16:
                    continue
                Sb = S[b:b + 1]
                Q = fq_state(Sb, bits, cfg.get("state_group", 128), kd)
                if last:
                    relerr[b][i] = float((Q.float() - Sb.float()).norm() / Sb.float().norm().clamp_min(1e-12))
                Sb.copy_(Q)
    return [split_row(cache, b, B) for b in range(B)], relerr


def split_row(cache, b, B):
    """A B=1 copy of batch row b of a DynamicCache (tensors with leading dim B are sliced and cloned; dicts copied)."""
    import copy as _copy

    def sl(v):
        if torch.is_tensor(v):
            return v[b:b + 1].clone() if v.dim() >= 1 and v.shape[0] == B else v.clone()
        if isinstance(v, dict):
            return {k: sl(x) for k, x in v.items()}
        return v
    c = _copy.copy(cache)
    c.layers = []
    for lay in cache.layers:
        l2 = _copy.copy(lay)
        for k, v in vars(lay).items():
            setattr(l2, k, sl(v))
        c.layers.append(l2)
    return c


def state_drift(cache, ref_cache):
    """Per recurrent layer ||S - S_fp|| / ||S_fp|| (accumulated relative state error vs the FP chunked prefill)."""
    out = {}
    for i, (la, lb) in enumerate(zip(cache.layers, ref_cache.layers)):
        ra, rb = getattr(la, "recurrent_states", None), getattr(lb, "recurrent_states", None)
        if ra is None or rb is None or ra.get(0) is None or rb.get(0) is None:
            continue
        A, B = ra[0].float(), rb[0].float()
        out[i] = float((A - B).norm() / B.norm().clamp_min(1e-12))
    return out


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


# ===================================================================================================== E-0058 additions
from model.hybrid.hybridq import decoder_layers, fq_asym  # noqa: E402

W_BITS, W_GROUP = 4, 128
KV_G = KV_R = 32
SKIP = ("lm_head", "embed", "visual", "mtp")  # as hybridq.quantize_weights
ARMS = ["fp", "b0", "prodW", "attnQK", "k8", "prodW_aff"]
LTAG = {8192: "8k", 32768: "32k"}
PF_CHUNK = 1024  # prefill call size (B=1); the same in every arm


def kv_cfg(att_layers, kbits):
    return {"kv": {i: (kbits, 4) for i in att_layers}, "kv_group": KV_G, "kv_residual": KV_R}


def producer_rows(model):
    """{decoder-relative linear name: number of leading in_proj_qkv rows that produce q and k} per GDN layer (rows
    [0, key_dim) -> query, [key_dim, 2 key_dim) -> key, as Qwen3_5GatedDeltaNet.forward splits mixed_qkv)."""
    _, layers = decoder_layers(model)
    out = {}
    for i, k in layer_kinds(model).items():
        if k == "recurrent":
            la = layers[i].linear_attn
            out[f"{i}.linear_attn.in_proj_qkv"] = 2 * la.key_dim
    return out


class WeightArms:
    """Keeps the BF16 and the W4 (RTN, asymmetric, groups of 128 along the input dim; = hybridq.quantize_weights)
    copy of every decoder nn.Linear and swaps model weights per arm: set(spec) with spec = {"w4": bool,
    "rows": {name: LongTensor of rows restored to BF16}, "full": [names restored to BF16]}."""

    @torch.no_grad()
    def __init__(self, model):
        self.model = model
        _, layers = decoder_layers(model)
        self.mods, self.fp, self.q = {}, {}, {}
        for name, m in layers.named_modules():
            if not isinstance(m, torch.nn.Linear) or any(x in name for x in SKIP):
                continue
            W = m.weight.data
            g = W_GROUP if W.shape[1] % W_GROUP == 0 else W.shape[1]
            self.mods[name], self.fp[name], self.q[name] = m, W, fq_asym(W, W_BITS, g, -1)
        self.cache = {}

    @torch.no_grad()
    def tensors(self, key, spec):
        if key not in self.cache:
            t = {}
            for name in spec.get("full", []):
                t[name] = self.fp[name]
            for name, rows in spec.get("rows", {}).items():
                W = self.q[name].clone()
                W[rows] = self.fp[name][rows]
                t[name] = W
            self.cache[key] = t
        return self.cache[key]

    @torch.no_grad()
    def set(self, key, spec):
        t = self.tensors(key, spec) if spec.get("w4") else {}
        for name, m in self.mods.items():
            m.weight.data = t.get(name, self.q[name] if spec.get("w4") else self.fp[name])


@torch.no_grad()
def row_relerr(wa, prod):
    """Per producer row ||W - Q(W)|| / ||W|| (fp32). Returns a list of (err, name, row)."""
    out = []
    for name, n in prod.items():
        W, Q = wa.fp[name][:n].float(), wa.q[name][:n].float()
        e = ((W - Q).norm(dim=1) / W.norm(dim=1).clamp_min(1e-12)).cpu().tolist()
        out += [(e[r], name, r) for r in range(n)]
    return out


def arm_specs(model, exch, L):
    """Weight / KV spec of every registered arm at length L (prodW_aff rows from the locked exchange.json)."""
    kinds = layer_kinds(model)
    att = [i for i, k in kinds.items() if k == "attention"]
    prod = producer_rows(model)
    aff = {}
    for name, r in exch["prodW_aff_rows"][LTAG[L]]:
        aff.setdefault(name, []).append(r)
    dev = next(model.parameters()).device
    return {
        "fp": dict(w={"w4": False}, wkey="fp", kv={}),
        "b0": dict(w={"w4": True}, wkey="w4", kv=kv_cfg(att, 2)),
        "k8": dict(w={"w4": True}, wkey="w4", kv=kv_cfg(att, 8)),
        "prodW": dict(w={"w4": True, "rows": {n: torch.arange(k, device=dev) for n, k in prod.items()}},
                      wkey="prodW", kv=kv_cfg(att, 2)),
        "attnQK": dict(w={"w4": True, "full": [f"{i}.self_attn.{p}" for i in att for p in ("q_proj", "k_proj")]},
                       wkey="attnQK", kv=kv_cfg(att, 2)),
        "prodW_aff": dict(w={"w4": True, "rows": {n: torch.tensor(sorted(r), device=dev) for n, r in aff.items()}},
                          wkey=f"prodW_aff_{LTAG[L]}", kv=kv_cfg(att, 2)),
    }


@torch.no_grad()
def prefill(model, ctx_ids, chunk=PF_CHUNK):
    """B=1 prefill in `chunk`-token calls (same in every arm); KV stays BF16 during prefill (KIVI at the snapshot)."""
    return chunked_prefill(model, ctx_ids, chunk=chunk)


def capture_keys(att_layers, rec_layers):
    """Callback for answer(after_q=...): copies of the attention keys and recurrent states at the query position."""
    box = {}

    def cb(cache):
        box["K"] = {i: cache.layers[i].keys.detach().clone() for i in att_layers}
        box["S"] = {i: cache.layers[i].recurrent_states[0].detach().clone() for i in rec_layers}
    return box, cb


def key_errors(box, ref):
    """Per attention layer: relative error of the key at the query position (last question token) and of the whole
    stored key cache (context + question, as stored: KIVI-rounded where the arm rounds) vs fp; per recurrent layer the
    relative state error vs fp at the query position."""
    kq, ks, sd = {}, {}, {}
    for i, K in box["K"].items():
        R = ref["K"][i]
        a, b = K[..., -1, :].float(), R[..., -1, :].float()
        kq[str(i)] = round(float((a - b).norm() / b.norm().clamp_min(1e-12)), 5)
        ks[str(i)] = round(float((K.float() - R.float()).norm() / R.float().norm().clamp_min(1e-12)), 5)
    for i, S in box["S"].items():
        R = ref["S"][i].float()
        sd[str(i)] = round(float((S.float() - R).norm() / R.norm().clamp_min(1e-12)), 5)
    return kq, ks, sd
