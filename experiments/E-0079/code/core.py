"""E-0079 core. KIVI KV rule of E-0068 (e61.Sess61.quant_kv): K per channel over groups of 32 tokens, V per token over
groups of 32 channels, the last 32 tokens (and incomplete groups) BF16, applied after a forward call. Fed in aligned
blocks of 32 tokens: at n = 32k the rule's target is 32(k-1) and it does not change until n = 32(k+1), so a block reads
exactly the rounded rows that step-by-step decoding reads; but the BF16 kernels differ in the last bits and 2-bit rounding
amplifies that (unit.py: up to 5.5e-3 nats per trace, over the registered 1e-3), so every scored stream uses step = 1."""
import copy, os, sys, time
import torch
sys.path.insert(0, "/SSD/actquant_rloop/work/search_tf5")
from model.hybrid.hybridq import fq_asym
from transformers import AutoModelForCausalLM, DynamicCache
G = 32; W = 512; WINS = (2048, 7680); END = 8192
ATT = list(range(3, 32, 4)); REC = [i for i in range(32) if i not in ATT]


def load():
    m = AutoModelForCausalLM.from_pretrained(os.environ["M4B"], dtype=torch.bfloat16, device_map="cuda",
                                             attn_implementation="sdpa").eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m


def new_cache(m): return DynamicCache(config=m.config)


def qk(x, b): return x if b >= 16 else fq_asym(x, b, G, -2)
def qv(x, b): return x if b >= 16 else fq_asym(x, b, G, -1)


class Rec:
    def __init__(s): s.nll, s.mar, s.am = {}, {}, {}
    def add(s, p, logits, tgt):
        for w in WINS:
            if w <= p < w + W:
                lf = logits.float()
                n = torch.logsumexp(lf, -1) - lf.gather(-1, tgt[..., None])[..., 0]
                t2 = lf.topk(2, -1)
                s.nll.setdefault(w, []).append(n); s.mar.setdefault(w, []).append(t2.values[..., 0] - t2.values[..., 1])
                s.am.setdefault(w, []).append(t2.indices[..., 0])
    def out(s):
        return {f"{k}.{w}": torch.cat(v, 1).cpu().numpy() for k, d in (("nll", s.nll), ("mar", s.mar), ("am", s.am))
                for w, v in d.items()}


def forward(m, ids, cache, p, L, rec):
    hot = rec is not None and any(w <= p < w + W for w in WINS)
    lo = m(input_ids=ids[:, p:p + L], past_key_values=cache, use_cache=True, logits_to_keep=0 if hot else 1).logits
    if hot: rec.add(p, lo, ids[:, p + 1:p + L + 1])


def quant(cache, widths, done, raw=None):
    for l in ATT:
        b = widths.get(l, 16)
        if b >= 16 and raw is None: continue
        lay = cache.layers[l]; n = lay.keys.shape[-2]
        t = ((n - G) // G) * G if n > G else 0
        d = done.get(l, 0)
        if t <= d: continue
        if raw is not None:
            raw.setdefault(l, []).append((lay.keys[:, :, d:t].clone(), lay.values[:, :, d:t].clone()))
        lay.keys[:, :, d:t] = qk(lay.keys[:, :, d:t], b); lay.values[:, :, d:t] = qv(lay.values[:, :, d:t], b)
        done[l] = t


@torch.no_grad()
def run(m, ids, widths, cache=None, start=0, end=END, snaps=None, snap_at=(), raw=None, step=1):
    """Incremental stream: feeds ids[start:end] in `step`-token calls, KIVI at widths[l] after every call."""
    cache = new_cache(m) if cache is None else cache
    done = {l: ((start - G) // G) * G for l in ATT} if start else {}
    rec = Rec()
    for p in range(start, end, step):
        if p in snap_at: snaps[p] = copy.deepcopy(cache)
        forward(m, ids, cache, p, step, rec)
        quant(cache, widths, done, raw)
    return rec.out(), cache


@torch.no_grad()
def run_read(m, ids, w, snap, clean, widths, step=1):
    """READ-ONLY: window [w, w+W) from the FP cache at w; every attention layer reads FP rows (its own new rows are
    replaced by the FP rows too, so nothing propagates into rows); layer l's complete groups rounded once to widths[l]."""
    cache = copy.deepcopy(snap); rec = Rec()
    Q = {l: (qk(clean[l][0][:, :, :w + W], b), qv(clean[l][1][:, :, :w + W], b)) for l, b in widths.items() if b < 16}
    def mk(l, lay):
        def upd(k, v, *a, **kw):
            n0 = lay.keys.shape[-2]; n1 = n0 + k.shape[-2]; t = ((n0 - G) // G) * G
            K, V = clean[l]
            if l in Q:
                lay.keys = torch.cat([Q[l][0][:, :, :t], K[:, :, t:n1]], 2); lay.values = torch.cat([Q[l][1][:, :, :t], V[:, :, t:n1]], 2)
            else:
                lay.keys, lay.values = K[:, :, :n1], V[:, :, :n1]
            return lay.keys, lay.values
        return upd
    for l in ATT: cache.layers[l].update = mk(l, cache.layers[l])
    for p in range(w, w + W, step): forward(m, ids, cache, p, step, rec)
    return rec.out()


def splice(state_snap, rows, b):
    """Copy of state_snap (its recurrent / conv states) whose KV rows are rows[l] = (K, V) [w tokens, unrounded], complete
    groups rounded to b bits, last 32 rows as they are."""
    c = copy.deepcopy(state_snap)
    for l in ATT:
        K, V = rows[l]; lay = c.layers[l]; assert K.shape == lay.keys.shape, (K.shape, lay.keys.shape)
        t = K.shape[2] - G
        lay.keys = torch.cat([qk(K[:, :, :t], b), K[:, :, t:]], 2); lay.values = torch.cat([qv(V[:, :, :t], b), V[:, :, t:]], 2)
    return c


def raw_rows(raw, snap, w):
    """Unrounded rows [0, w): the recorded pre-rounding rows of [0, w-32) + the snapshot's last 32."""
    o = {}
    for l in ATT:
        K = torch.cat([k for k, _ in raw[l]], 2)[:, :, :w - G]; V = torch.cat([v for _, v in raw[l]], 2)[:, :, :w - G]
        o[l] = (torch.cat([K, snap.layers[l].keys[:, :, w - G:w]], 2), torch.cat([V, snap.layers[l].values[:, :, w - G:w]], 2))
    return o


@torch.no_grad()
def write_cleanstate(m, ids, b, w, log=None):
    """KV at b bits, step by step; after every token the GDN layers' recurrent and conv states are overwritten by those
    of a lockstep full-precision stream. Returns (raw rows, snapshot at w of this stream, FP-step snapshot at w)."""
    cq, cf, done, raw = new_cache(m), new_cache(m), {}, {}
    for p in range(w):
        for c in (cq, cf): m(input_ids=ids[:, p:p + 1], past_key_values=c, use_cache=True, logits_to_keep=1)
        for i in REC:
            cq.layers[i].recurrent_states[0].copy_(cf.layers[i].recurrent_states[0])
            cq.layers[i].conv_states[0].copy_(cf.layers[i].conv_states[0])
        quant(cq, {l: b for l in ATT}, done, raw)
        if log and p % 1024 == 0: print(log, p, time.strftime("%T"), flush=True)
    return raw, cq, cf
