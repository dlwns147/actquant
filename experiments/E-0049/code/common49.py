"""E-0049 shared code: Qwen3.5-4B loading, the STEP-style dual-axis state quantizer (arXiv:2609.38169 §4.3 / App. C,
as used by GGA arXiv:2610.39931 §5.1), and a batched quantized-writeback GDN recurrence (GGA Eq. 3-4) in which every
batch row is one ARM with its own per-head bit table.

Writeback semantics (Eq. 3-4): tokens before WB.start run the stock FP chunk path; the state at the boundary (S_0 = end
of prefill) is quantized once; every later token computes S_cand = A_t Ŝ_{t-1} + B_t, reads o_t = S_candᵀ q_t, and stores
Ŝ_t = Q(S_cand). Later forward calls (decode) start from the stored quantized state (WB.qdone)."""
from __future__ import annotations

import json
import os
import random
import string
import sys
import time

os.environ["USE_HUB_KERNELS"] = "NO"
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

MODEL_PATH = "/SSD/actquant_rloop/models/Qwen/Qwen3.5-4B"
WIKI = ("/SSD/huggingface/hub/datasets--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/"
        "wikitext-2-raw-v1/{split}-00000-of-00001.parquet")
EXP = "/SSD/actquant_rloop/work/rloop/experiments/E-0049"
MATH = EXP + "/results/data/math500_test.jsonl"
FP_BITS, PIV_BITS = 32, 16
GAMMA = 0.25  # STEPQuant row-impact tempering


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 device_map="cuda:0")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    impl = getattr(model.config, "_attn_implementation", None)
    tc = getattr(model.config, "text_config", None)
    if tc is not None:
        impl = f"{impl}/text:{getattr(tc, '_attn_implementation', None)}"
    log("loaded", type(model).__name__, "attn", impl)
    return model, tok, impl


def gdn_layers(model):
    sys.path.insert(0, "/SSD/actquant_rloop/work/search_tf5")
    from model.hybrid.hybridq import decoder_layers, layer_kinds
    _, layers = decoder_layers(model)
    kinds = layer_kinds(model)
    return layers, [i for i, k in kinds.items() if k == "recurrent"]


# --------------------------------------------------------------------------------------------------- quantizer
def _levels(y, qm, is2):
    """nearest code: symmetric integers |z| <= qm (b >= 4); signed-magnitude {±1, ±3} for INT2."""
    zi = torch.minimum(torch.maximum(torch.round(y), -qm), qm)
    z2 = (2 * torch.round((y - 1) / 2) + 1).clamp(-3, 3)
    return torch.where(is2, z2, zi)


def q_state(X, bits, w, naive=None, iters=2):
    """X [N,H,dk,dv] fp32; bits [N,H] int (2/4/6/8 integer, 16 = FP16 pivot, 32 = FP); w [H,dk] row-impact factors
    (geometric mean 1 per head); naive [N] bool -> the paper's naive INT (symmetric, per key row, group 128 along the
    value axis) instead of STEP. Returns the reconstructed state (fp32)."""
    N, H, dk, dv = X.shape
    b = bits.to(X.device).view(N, H, 1, 1)
    is2 = b == 2
    qm = torch.where(is2, torch.full_like(b, 3), (2 ** (b.clamp(max=8) - 1) - 1)).float()
    wv = w.view(1, H, dk, 1)
    # row factors r_i = m_i^1/2 w_i^-1/2 (INT2: per value group of 32)
    m = X.abs().mean(-1, keepdim=True)
    m2 = X.abs().view(N, H, dk, dv // 32, 32).mean(-1, keepdim=True).expand(N, H, dk, dv // 32, 32).reshape(N, H, dk, dv)
    R = torch.where(is2, m2, m.expand_as(X)).clamp_min(1e-20).sqrt() * wv.rsqrt()
    R = R.half().float().clamp_min(1e-12)
    Y = X / R
    c = (Y.abs().amax(-2, keepdim=True) / qm).half().float().clamp_min(1e-12)  # [N,H,1,dv]
    w2 = wv ** 2
    for _ in range(iters):
        z = _levels(Y / c, qm, is2)
        v = R * z
        num = (w2 * v * X).sum(-2, keepdim=True)
        den = (w2 * v * v).sum(-2, keepdim=True)
        cn = num / den.clamp_min(1e-30)
        c = torch.where((den > 0) & (cn > 1e-12), cn, c).half().float().clamp_min(1e-12)
    z = _levels(Y / c, qm, is2)
    out = R * c * z
    if naive is not None and bool(naive.any()):
        s = (X.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-12).half().float()  # INT4 naive (qm 7); arms use 4b
        nq = torch.round(X / s).clamp(-7, 7) * s
        out = torch.where(naive.view(N, 1, 1, 1).to(X.device), nq, out)
    out = torch.where(b == PIV_BITS, X.half().float(), out)
    out = torch.where(b >= FP_BITS, X, out)
    return out


# ------------------------------------------------------------------------------------- writeback controller / patch
class WBState:
    def __init__(self):
        self.active = False
        self.capture = None      # list to append recurrence inputs to (calibration)
        self.start = 0           # first stepped token index in the FIRST call
        self.bits = None         # {layer: [N,H] int tensor}
        self.naive = None        # [N] bool
        self.w = None            # {layer: [H,dk]}
        self.qdone = {}
        self.cur = None
        self.relerr = {}         # layer -> [N] rel err of the boundary quantization (S_0)

    def reset(self, start):
        self.start, self.qdone, self.relerr = start, {}, {}


WB = WBState()
_ORIG = {}


def _prep(query, key, value, g, beta):
    nk, nv = key.shape[2], value.shape[2]
    if nk != nv:
        query = query.repeat_interleave(nv // nk, dim=2)
        key = key.repeat_interleave(nv // nk, dim=2)
    q, k, v, b, gg = [x.transpose(1, 2).float().contiguous() for x in (query, key, value, beta, g)]
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    q = q / (q.shape[-1] ** 0.5)
    return q, k, v, b, gg


def _quant(S, l):
    return q_state(S, WB.bits[l], WB.w[l], WB.naive)


def _wb_run(query, key, value, g, beta, initial_state, output_final_state, start, kw):
    l = WB.cur
    T = query.shape[1]
    s = min(start, T)
    parts = []
    state = initial_state
    if s > 0:
        o1, state = _ORIG["chunk"](query[:, :s], key[:, :s], value[:, :s], g=g[:, :s], beta=beta[:, :s],
                                   initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)
        parts.append(o1)
    B, H, dk, dv = value.shape[0], value.shape[2], key.shape[-1], value.shape[-1]
    if state is None:
        state = torch.zeros(B, H, dk, dv, device=value.device, dtype=torch.float32)
    state = state.float()
    if not WB.qdone.get(l, False):
        Q = _quant(state, l)
        WB.relerr[l] = ((Q - state).flatten(1).norm(dim=1) / state.flatten(1).norm(dim=1).clamp_min(1e-12)).tolist()
        state = Q
        WB.qdone[l] = True
    if s < T:
        q, k, v, b, gg = _prep(query[:, s:], key[:, s:], value[:, s:], g[:, s:], beta[:, s:])
        out = torch.empty_like(v)
        for t in range(T - s):
            state = state * gg[:, :, t].exp()[..., None, None]
            kt = k[:, :, t]
            kv_mem = (state * kt.unsqueeze(-1)).sum(-2)
            delta = (v[:, :, t] - kv_mem) * b[:, :, t].unsqueeze(-1)
            state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
            out[:, :, t] = (state * q[:, :, t].unsqueeze(-1)).sum(-2)   # readout from S_cand (Eq. 4)
            state = _quant(state, l)                                    # writeback Ŝ_t = Q(S_cand)
        parts.append(out.transpose(1, 2).contiguous().to(query.dtype))
    o = torch.cat(parts, dim=1)
    return o, (state if output_final_state else None)


def patched_chunk(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                  use_qk_l2norm_in_kernel=False, **kw):
    if WB.capture is not None:
        WB.capture.append([x.detach() for x in (query, key, value, g, beta)])
    if not WB.active:
        return _ORIG["chunk"](query, key, value, g=g, beta=beta, chunk_size=chunk_size, initial_state=initial_state,
                              output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
    start = WB.start if not WB.qdone.get(WB.cur, False) else 0
    return _wb_run(query, key, value, g, beta, initial_state, output_final_state, start, kw)


def patched_rec(query, key, value, g, beta, initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=False, **kw):
    if not WB.active:
        return _ORIG["rec"](query, key, value, g=g, beta=beta, initial_state=initial_state,
                            output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kw)
    start = WB.start if not WB.qdone.get(WB.cur, False) else 0
    return _wb_run(query, key, value, g, beta, initial_state, output_final_state, start, kw)


def install(model):
    import transformers.models.qwen3_5.modeling_qwen3_5 as mq
    if not _ORIG:
        _ORIG["chunk"], _ORIG["rec"] = mq.torch_chunk_gated_delta_rule, mq.torch_recurrent_gated_delta_rule
        mq.torch_chunk_gated_delta_rule, mq.torch_recurrent_gated_delta_rule = patched_chunk, patched_rec
    layers, rec = gdn_layers(model)
    for l in rec:
        def pre(mod, args, kwargs, l=l):
            WB.cur = l
        layers[l].linear_attn.register_forward_pre_hook(pre, with_kwargs=True)
    return layers, rec


# --------------------------------------------------------------------------------------------------- arms
ARMS = ["fp", "naive4", "uni4", "uni4p", "gga4_eq", "gga4", "uni6", "uni6p", "gga6_eq", "gga6"]


def arm_tables(alloc, rec, H=32):
    """{arm: {layer: [H] bits}} from calib/alloc.json."""
    out = {}
    piv4 = {(l, h) for l, h in alloc["pivots"]["4"]}
    piv6 = {(l, h) for l, h in alloc["pivots"]["6"]}
    for a in ARMS:
        t = {}
        for li, l in enumerate(rec):
            if a == "fp":
                row = [FP_BITS] * H
            elif a in ("naive4", "uni4"):
                row = [4] * H
            elif a == "uni6":
                row = [6] * H
            elif a == "uni4p":
                row = [PIV_BITS if (l, h) in piv4 else 4 for h in range(H)]
            elif a == "uni6p":
                row = [PIV_BITS if (l, h) in piv6 else 6 for h in range(H)]
            else:
                row = alloc["alloc"][a][li]
            t[l] = row
        out[a] = t
    return out


def set_arms(arms, tables, rec, w, dev="cuda:0"):
    WB.bits = {l: torch.tensor([tables[a][l] for a in arms], device=dev, dtype=torch.int64) for l in rec}
    WB.naive = torch.tensor([a.startswith("naive") for a in arms], device=dev)
    WB.w = w


def load_w(path, rec, dev="cuda:0"):
    w = torch.load(path)
    return {l: w[li].to(dev).float() for li, l in enumerate(rec)}


# --------------------------------------------------------------------------------------------------- data
def wiki_text(split="train"):
    import pandas as pd
    return "\n\n".join(pd.read_parquet(WIKI.format(split=split))["text"].tolist())


def wiki_paragraphs(split="train"):
    import pandas as pd
    df = pd.read_parquet(WIKI.format(split=split))
    return [t.strip() for t in df["text"].tolist() if len(t.strip()) > 200 and not t.strip().startswith("=")]


def math_items(n=200, seed=490490):
    rows = [json.loads(x) for x in open(MATH)]
    idx = sorted(random.Random(seed).sample(range(len(rows)), n))
    return [dict(rows[i], idx=i) for i in idx]


MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def math_prompt(tok, problem, thinking):
    return tok.apply_chat_template([{"role": "user", "content": problem + MATH_SUFFIX}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=thinking)


# synthetic lookups (copied from E-0047 code/common.py, unchanged logic)
ADJ = ("silver golden crimson amber violet scarlet copper purple orange yellow green brown black white gray pink "
       "bright quiet gentle silent rapid frozen hidden ancient broken empty heavy hollow lucky mighty noble proud "
       "rough smooth sharp sweet tiny vast wild young bold brave calm clever eager fancy happy jolly kind lazy").split()
ANI = ("falcon tiger rabbit otter badger eagle salmon beaver turtle spider monkey donkey camel zebra lizard parrot "
       "pigeon wolf bear fox horse mouse goose duck snake shark whale frog sheep goat lion cat dog owl deer bee "
       "crab seal swan crow hawk moth ant bat cow pig rat").split()


def _single(tok, words):
    out = []
    for w in words:
        ids = tok.encode(" " + w, add_special_tokens=False)
        if len(ids) == 1:
            out.append((w, ids[0]))
    return out


def make_lookups(tok, n, seed, lengths, paras, n_rec=16, prefix_rng=(4, 8)):
    rng = random.Random(seed)
    adjs, anis = _single(tok, ADJ), _single(tok, ANI)
    alnum = string.ascii_uppercase + string.digits
    out = []
    for i in range(n):
        L = lengths[i % len(lengths)]
        P = rng.randint(*prefix_rng)
        pre = "".join(rng.choice(alnum) for _ in range(P))
        sufs = set()
        while len(sufs) < n_rec:
            sufs.add("".join(rng.choice(alnum) for _ in range(3)))
        sufs = sorted(sufs)
        rng.shuffle(sufs)
        keys = [pre + s for s in sufs]
        A, N_ = rng.sample(adjs, n_rec), rng.sample(anis, n_rec)
        recs = [dict(key=k, adj=a[0], ani=b[0], adj_id=a[1], ani_id=b[1]) for k, a, b in zip(keys, A, N_)]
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
        ctx = "Below is a long document. Some sentences store the values of records.\n\n" + " ".join(body)
        question = f"\n\nQuestion: What is the value of record {q['key']}? Answer with the value only."
        full = tok.apply_chat_template([{"role": "user", "content": ctx + question}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) + f"The value of record {q['key']} is"
        cut = full.index("\n\nQuestion:")
        ctx_ids = tok.encode(full[:cut], add_special_tokens=False)
        q_ids = tok.encode(full[cut:], add_special_tokens=False)
        out.append(dict(pid=f"s{seed}-{i}", L=L, P=P, n_ctx=len(ctx_ids), target=target, recs=recs, ctx_ids=ctx_ids,
                        q_ids=q_ids, gold=f"{q['adj']} {q['ani']}", gold_ids=[q["adj_id"], q["ani_id"]]))
    return out


def classify(text, pr):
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


def write_jsonl(path, rows, mode="a"):
    with open(path, mode) as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
