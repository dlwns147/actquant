"""E-0117 Stage A pass-2 rerun (run117c = run117f + position fix): run117 / run117b advanced the linear layers' cumulative_length_linear
(= the position source, cache.get_seq_length(0)) by 512 per pass, so every pass after the first ran at positions shifted by +512 per earlier
pass (pass 1 of run117b was correct; its shortlist is reused). Here install_rows resets the counter of every layer to t and run_pass asserts
get_seq_length == t at the start and t + horizon at the end. --dtype bf16: one pass with both bases (74 rows, as run117 pass 2), floor =
run117b pass 1 (batch 68, correct positions) vs this pass (batch 74). --dtype fp32: model, KV and codec outputs fp32, same single pass + a
floor pass for KV3 with 3 extra null rows (batch 40).

Original docstring: E-0117 Stage A: teacher-forced replay of simultaneous (state head + K block set) demotions, Qwen3.5-4B W4 awqclipstd (fake BF16 checkpoint =
the vLLM runner's model), HF transformers 5.26 sdpa, fp32 GDN state, KIVI g128 + Hadamard-256 KV at base widths 3 and 2 (both in one batch).

Per prefix (prep117.json: trace, history length t = prompt + n, multiple of 128):
  1. prefill prompt + gen[:n] at batch 1 in 4096-token chunks (BF16 KV inside the prefill, fp32 state = the vLLM prompt path), then code every
     group g with (g + 2) 128 <= t at the base width (vllm111 rule: a decode query at p sees ((p - 128) // 128) 128 coded tokens).
     KV codec = vllm111.fq_reference arithmetic on the Hadamard-rotated K / V (K per channel over the group's 128 tokens, V per token over
     128-channel groups), stored un-rotated (q . unrot(c) = (q H) . c, the rotated-domain attention of vllm111 up to bf16 rounding).
  2. pass 1 (shortlist): rows per base = [base, null, 16 state singles, 16 key singles]; pass 2 (measurement): [base, null, top-5 state, top-5 key,
     25 joint] where top-5 = lowest pass-1 single dNLL. Candidates are sampled per prefix (seed = sha of the prefix key), the same for both bases:
       state head = (GDN layer j of 24, value head h of 32): fp32 -> int8 (asym, per v column over the 128 k entries, fp32 min / max, the
                    fq_reference arithmetic at 8 bits); persistent: re-coded after every decode step (the head is STORED int8 from now on).
       K set      = (attention layer a of 8, three distinct coded groups): K re-coded b -> b-1 bits from its STORED values (rot(stored) -> fq at
                    b-1 -> unrot), V and every other group untouched; later groups are coded at b as usual.
  3. 512 teacher-forced decode steps on the trace (token gen[n+i] fed at position t+i; NLL of gen[n+i+1]); before each step the vllm111 pre
     rule codes group p/128 - 2 at the base width (all rows). Per row and token: NLL (fp32 log-softmax), KL(base row || row), argmax change.
Known-answer checks (every prefix, recorded): null row dNLL == 0 exactly; state-only head == codec(base head) and every other state entry
equal; key-only K == codec_{b-1}(rot(stored)) on the 3 groups and equal elsewhere, V equal; joint row == union of its two singles at the
snapshot; the demoted head stays on its int8 grid after the last step.
usage: python run117.py --pre prep117.json --out DIR [--shard i/n] [--limit N] [--horizon 512] [--smoke]"""
import argparse, hashlib, json, math, os, random, sys, time
p = argparse.ArgumentParser()
p.add_argument('--pre', required=True); p.add_argument('--out', required=True); p.add_argument('--shard', default='0/1'); p.add_argument('--limit', type=int, default=0)
p.add_argument('--horizon', type=int, default=512); p.add_argument('--n1', type=int, default=16); p.add_argument('--top', type=int, default=5)
p.add_argument('--bases', default='3,2'); p.add_argument('--smoke', action='store_true'); p.add_argument('--reuse', required=True); p.add_argument('--dtype', default='bf16', choices=['bf16', 'fp32']); p.add_argument('--floor', action='store_true')
p.add_argument('--rows', default='/SSD/actquant_rloop/E-0115/rows/PK_pt.jsonl'); p.add_argument('--items', default='/SSD/actquant_rloop/E-0115/items/calib113.json')
p.add_argument('--model', default='/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
a = p.parse_args()
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
KVG, BLK = 128, 3
dev = torch.device('cuda')
BASES = [int(b) for b in a.bases.split(',')]


# ------------------------------------------------------------------ codecs (vllm111.fq_reference / hadamard, copied)
_HM = {}
def hadamard(n):
    if n not in _HM:
        h = torch.ones(1, 1, dtype=torch.float32)
        while h.shape[0] < n: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _HM[n] = (h / math.sqrt(n)).to(device=dev, dtype=torch.float32)
    return _HM[n]


def fq_reference(x, bits, dim_tokens):
    xt = x.float().movedim(-2 if dim_tokens else -1, -1); shp = xt.shape; n = shp[-1]
    xg = xt.reshape(*shp[:-1], n // KVG, KVG); mn = xg.amin(-1, keepdim=True); mx = xg.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1; scale = ((mx - mn) / qmax).clamp_min(1e-10)
    q = torch.round((xg - mn) / scale).clamp_(0, qmax)
    return (q * scale + mn).reshape(shp).movedim(-1, -2 if dim_tokens else -1).to(x.dtype)


DT = torch.float32 if a.dtype == 'fp32' else torch.bfloat16
def rot(x): return (x.float() @ hadamard(x.shape[-1])).to(DT)
def unrot(x): return (x.float() @ hadamard(x.shape[-1]).T).to(DT)
def code_k(Kseg, bits): return unrot(fq_reference(rot(Kseg), bits, True))       # Kseg [..., 128 tokens, 256]
def code_v(Vseg, bits): return unrot(fq_reference(rot(Vseg), bits, False))


def state_codec(S):
    """int8 asym per v column over the k entries; S [..., 128(k), 128(v)] fp32 -> fp32 on the int8 grid."""
    mn = S.amin(-2, keepdim=True); mx = S.amax(-2, keepdim=True); scale = ((mx - mn) / 255).clamp_min(1e-10)
    q = torch.round((S - mn) / scale).clamp_(0, 255)
    return q * scale + mn


# ------------------------------------------------------------------ data
pre = json.load(open(a.pre))['prefixes']
si, sn = (int(x) for x in a.shard.split('/')); pre = pre[si::sn]
if a.limit: pre = pre[:a.limit]
need = {(q['id'], q['k']) for q in pre}
traces = {}
for l in open(a.rows):
    r = json.loads(l)
    if (r['id'], r['k']) in need: traces[(r['id'], r['k'])] = r
items = {x['id']: x for x in json.load(open(a.items))}
tok = AutoTokenizer.from_pretrained(a.model)
t00 = time.time()
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=DT, device_map='cuda', attn_implementation='sdpa', use_kernels=False).eval()
for q_ in model.parameters(): q_.requires_grad_(False)
cfg = model.config.get_text_config()
ATT = [i for i, t in enumerate(cfg.layer_types) if t == 'full_attention']; GDN = [i for i, t in enumerate(cfg.layer_types) if t != 'full_attention']
assert len(ATT) == 8 and len(GDN) == 24
print(f'[e117c] model {time.time() - t00:.0f}s {type(model).__name__} ATT {ATT} prefixes {len(pre)} shard {a.shard}', flush=True)


def prompt_ids(r):
    x = items[r['id']]
    ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True),
              add_special_tokens=False).input_ids
    assert len(ids) == r['prompt_len'], (len(ids), r['prompt_len']); return ids


# ------------------------------------------------------------------ cache surgery
def snapshot(cache):
    s = {}
    for i in ATT: s[i] = (cache.layers[i].keys.clone(), cache.layers[i].values.clone())
    for i in GDN: s[i] = (cache.layers[i].conv_states[0].clone(), cache.layers[i].recurrent_states[0].clone())
    return s


def release(cache):
    """drop the pass buffers: the per-layer update closure references its layer (a cycle), so views and closure are removed explicitly."""
    import gc
    for i in ATT:
        L = cache.layers[i]
        for nm in ('_kb', '_vb', 'update'):
            if nm in L.__dict__: delattr(L, nm)
        L.keys = L.values = None
    for i in GDN: cache.layers[i].conv_states[0] = cache.layers[i].recurrent_states[0] = None
    gc.collect(); torch.cuda.empty_cache()


def install_rows(cache, snaps, nrows, Tmax):
    """snaps: list over bases of (snapshot, nrows_b) -> batch = concat of each base's snapshot repeated nrows_b times; attention layers get a
    preallocated buffer (update writes in place, returns the [:n] views)."""
    for i in ATT:
        L = cache.layers[i]; t = snaps[0][0][i][0].shape[-2]
        kb = torch.empty(sum(nrows), *snaps[0][0][i][0].shape[1:2], Tmax, snaps[0][0][i][0].shape[-1], dtype=DT, device=dev); vb = torch.empty_like(kb)
        o = 0
        for (sn, _), nr in zip(snaps, nrows):
            kb[o:o + nr, :, :t] = sn[i][0]; vb[o:o + nr, :, :t] = sn[i][1]; o += nr
        L._kb, L._vb, L._n = kb, vb, t; L.keys, L.values = kb[:, :, :t], vb[:, :, :t]
        def upd(k, v, *x, _L=L, **kw):
            n = _L._n; m = k.shape[-2]; _L._kb[:, :, n:n + m] = k; _L._vb[:, :, n:n + m] = v; _L._n = n + m
            _L.keys, _L.values = _L._kb[:, :, :n + m], _L._vb[:, :, :n + m]; return _L.keys, _L.values
        L.update = upd
    for i in range(len(cache.layers)):
        if hasattr(cache.layers[i], 'cumulative_length_linear'): cache.layers[i].cumulative_length_linear = torch.tensor(t, dtype=torch.int64)
    for i in GDN:
        L = cache.layers[i]
        L.conv_states[0] = torch.cat([sn[i][0].expand(nr, *sn[i][0].shape[1:]) for (sn, _), nr in zip(snaps, nrows)]).contiguous()
        L.recurrent_states[0] = torch.cat([sn[i][1].expand(nr, *sn[i][1].shape[1:]) for (sn, _), nr in zip(snaps, nrows)]).contiguous()


@torch.no_grad()
def prefill(ids):
    cache = None; out = None
    for o in range(0, len(ids), 4096):
        x = torch.tensor([ids[o:o + 4096]], device=dev)
        out = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1); cache = out.past_key_values
    return cache, out.logits[0, -1].float()


def code_base(sn, t, bits):
    """codes every group with (g + 2) 128 <= t at `bits` (K and V) in a copy of the snapshot."""
    ng = t // KVG - 1; s = dict(sn)
    for i in ATT:
        K, V = sn[i][0].clone(), sn[i][1].clone(); e = ng * KVG
        if ng > 0:
            K[:, :, :e] = code_k(K[:, :, :e], bits); V[:, :, :e] = code_v(V[:, :, :e], bits)
        s[i] = (K, V)
    return s, ng


def sample_cands(key, ng):
    rg = random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
    heads = rg.sample([(j, h) for j in range(24) for h in range(32)], a.n1)
    ksets = []
    while len(ksets) < a.n1:
        la = rg.randrange(8); gs = tuple(sorted(rg.sample(range(ng), BLK)))
        if (la, gs) not in ksets: ksets.append((la, gs))
    return heads, ksets


def apply_rows(cache, rowspecs, base_bits_of_row):
    """rowspecs[r] = (head or None, kset or None). State: code head now; K: re-code the 3 groups at b-1 from stored values."""
    for r, (hd, ks) in enumerate(rowspecs):
        if hd is not None:
            j, h = hd; S = cache.layers[GDN[j]].recurrent_states[0]; S[r, h] = state_codec(S[r, h])
        if ks is not None:
            la, gs = ks; L = cache.layers[ATT[la]]; b = base_bits_of_row[r]
            for g in gs: L._kb[r, :, g * KVG:(g + 1) * KVG] = code_k(L._kb[r, :, g * KVG:(g + 1) * KVG], b - 1)


def check_snapshot(cache, rowspecs, bits_of_row, base_row_of):
    """known-answer checks at the snapshot (after apply_rows). Returns dict of booleans / max diffs."""
    out = dict(state_single_ok=True, state_other_equal=True, key_single_ok=True, key_other_equal=True, v_equal=True, joint_union_ok=True)
    singles_s, singles_k = {}, {}
    for r, (hd, ks) in enumerate(rowspecs):
        b0 = base_row_of[r]
        if hd is not None:
            j, h = hd; S = cache.layers[GDN[j]].recurrent_states[0]
            ok = torch.equal(S[r, h], state_codec(S[b0, h])); out['state_single_ok'] &= ok
            msk = torch.ones(32, dtype=torch.bool, device=dev); msk[h] = False
            out['state_other_equal'] &= torch.equal(S[r][msk], S[b0][msk])
            for jj in range(24):
                if jj != j: out['state_other_equal'] &= torch.equal(cache.layers[GDN[jj]].recurrent_states[0][r], cache.layers[GDN[jj]].recurrent_states[0][b0])
        else:
            for jj in range(24): out['state_other_equal'] &= torch.equal(cache.layers[GDN[jj]].recurrent_states[0][r], cache.layers[GDN[jj]].recurrent_states[0][b0])
        for la in range(8):
            L = cache.layers[ATT[la]]; n = L._n
            out['v_equal'] &= torch.equal(L._vb[r, :, :n], L._vb[b0, :, :n])
            m = torch.ones(n, dtype=torch.bool, device=dev)
            if ks is not None and ks[0] == la:
                for g in ks[1]:
                    m[g * KVG:(g + 1) * KVG] = False
                    out['key_single_ok'] &= torch.equal(L._kb[r, :, g * KVG:(g + 1) * KVG], code_k(L._kb[b0, :, g * KVG:(g + 1) * KVG], bits_of_row[r] - 1))
            out['key_other_equal'] &= torch.equal(L._kb[r, :, :n][:, m], L._kb[b0, :, :n][:, m])
        if hd is not None and ks is None: singles_s[(b0, hd)] = r
        if ks is not None and hd is None: singles_k[(b0, ks)] = r
    for r, (hd, ks) in enumerate(rowspecs):
        if hd is not None and ks is not None and (base_row_of[r], hd) in singles_s and (base_row_of[r], ks) in singles_k:
            rs, rk = singles_s[(base_row_of[r], hd)], singles_k[(base_row_of[r], ks)]
            j, h = hd; L = cache.layers[ATT[ks[0]]]; n = L._n
            out['joint_union_ok'] &= torch.equal(cache.layers[GDN[j]].recurrent_states[0][r, h], cache.layers[GDN[j]].recurrent_states[0][rs, h])
            out['joint_union_ok'] &= torch.equal(L._kb[r, :, :n], L._kb[rk, :, :n])
    return {k: bool(v) for k, v in out.items()}


@torch.no_grad()
def run_pass(sn_by_base, t, gen, n, rowspecs_by_base, horizon):
    """sn_by_base[b] = coded snapshot; rowspecs_by_base[b] = list of (head, kset) (row 0 = base, row 1 = null). Returns per-row arrays."""
    BL = list(rowspecs_by_base); nrows = [len(rowspecs_by_base[b]) for b in BL]
    cache = sn_by_base['cache']
    install_rows(cache, [(sn_by_base[b], None) for b in BL], nrows, t + horizon + 1)
    rowspecs, bits_of_row, base_row_of = [], [], []
    o = 0
    for b, nr in zip(BL, nrows):
        rowspecs += rowspecs_by_base[b]; bits_of_row += [b] * nr; base_row_of += [o] * nr; o += nr
    assert cache.get_seq_length() == t, (cache.get_seq_length(), t)
    apply_rows(cache, rowspecs, bits_of_row)
    chk = check_snapshot(cache, rowspecs, bits_of_row, base_row_of)
    demoted = [(r, GDN[hd[0]], hd[1]) for r, (hd, ks) in enumerate(rowspecs) if hd is not None]
    B = len(rowspecs); base_idx = torch.tensor(base_row_of, device=dev)
    NLL = torch.zeros(B, horizon, device=dev); KL = torch.zeros(B, horizon, device=dev); AM = torch.zeros(B, horizon, dtype=torch.bool, device=dev)
    bits_t = torch.tensor(bits_of_row, device=dev)
    torch.cuda.synchronize(); ts = time.time()
    for i in range(horizon):
        pos = t + i
        if pos % KVG == 0 and pos >= 2 * KVG:                    # vllm111 pre rule: code group pos/128 - 2 (already coded at t)
            g = pos // KVG - 2
            if g >= t // KVG - 1:
                for la in range(8):
                    L = cache.layers[ATT[la]]
                    for b in BL:
                        rr = (bits_t == b).nonzero().view(-1)
                        L._kb[rr, :, g * KVG:(g + 1) * KVG] = code_k(L._kb[rr, :, g * KVG:(g + 1) * KVG], b)
                        L._vb[rr, :, g * KVG:(g + 1) * KVG] = code_v(L._vb[rr, :, g * KVG:(g + 1) * KVG], b)
        x = torch.full((B, 1), gen[n + i], dtype=torch.long, device=dev)
        lg = model(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].float()
        lp = torch.log_softmax(lg, -1)
        NLL[:, i] = -lp[:, gen[n + i + 1]]
        lpb = lp[base_idx]; KL[:, i] = (lpb.exp() * (lpb - lp)).sum(-1); AM[:, i] = lg.argmax(-1) != lg[base_idx].argmax(-1)
        for r, l, h in demoted:                                   # demoted head is stored int8: re-code after every update
            S = cache.layers[l].recurrent_states[0]; S[r, h] = state_codec(S[r, h])
    torch.cuda.synchronize(); dt = time.time() - ts
    assert cache.get_seq_length() == t + horizon, (cache.get_seq_length(), t + horizon)
    ge = 0.0                                                      # demoted heads after the last step: distance to the int8 grid / step
    for r, l, h in demoted:
        S = cache.layers[l].recurrent_states[0][r, h]; st = ((S.amax(-2) - S.amin(-2)) / 255).clamp_min(1e-10)
        ge = max(ge, float(((state_codec(S) - S).abs() / st[None]).max()))
    chk['state_grid_err_steps'] = ge; chk['state_grid_ok'] = ge < 1e-2
    out = dict(nll=NLL.cpu(), kl=KL.cpu(), am=AM.cpu(), rowspecs=rowspecs, bits=bits_of_row, base_row=base_row_of, checks=chk, sec=dt, ms_per_step=1000 * dt / horizon, B=B)
    release(cache)
    return out


# ------------------------------------------------------------------ smoke-only: stepping plumbing vs one-shot forward (BF16, no codec)
@torch.no_grad()
def plumbing_check(ids, gen, n, H=64):
    full = ids + gen[:n + H + 1]
    x = torch.tensor([full[:len(ids) + n + H]], device=dev); cache = None; lps = []
    for o in range(0, x.shape[1], 4096):
        out = model(input_ids=x[:, o:o + 4096], past_key_values=cache, use_cache=True); cache = out.past_key_values
        lps.append(torch.log_softmax(out.logits[0].float(), -1))
    lp = torch.cat(lps); t = len(ids) + n
    ref = torch.stack([-lp[t + i, full[t + i + 1]] for i in range(H)])
    c2, _ = prefill(ids + gen[:n]); sn = snapshot(c2); sn = {b: sn for b in BASES} | {'cache': c2}
    nb = {b: [(None, None)] * 3 for b in BASES}
    o = run_pass(sn, t, gen, n, nb, H)
    return dict(oneshot_vs_step_max=float((o['nll'][0] - ref.cpu()).abs().max()), oneshot_mean=float(ref.mean()), step_mean=float(o['nll'][0].mean()),
                rows_equal=bool(torch.equal(o['nll'][0], o['nll'][1])))


os.makedirs(a.out, exist_ok=True)
for q in pre:
    fo = f"{a.out}/{q['key'].replace('|', '_').replace('#', '_')}.pt"
    if os.path.exists(fo): continue
    r = traces[(q['id'], q['k'])]; ids = prompt_ids(r); gen = r['gen_ids']; n, t = q['n'], q['t']
    assert len(ids) + n == t and n + a.horizon + 1 <= len(gen)
    T0 = time.time(); rec = dict(pre=q, horizon=a.horizon)
    if a.smoke: rec['plumbing'] = plumbing_check(ids, gen, n); print('[e117c] plumbing', rec['plumbing'], flush=True)
    torch.cuda.synchronize(); tp = time.time()
    cache, _ = prefill(ids + gen[:n]); raw = snapshot(cache); torch.cuda.synchronize(); rec['prefill_s'] = time.time() - tp
    snb = {}; ng = None
    for b in BASES: snb[b], ng = code_base(raw, t, b)
    del raw
    snb['cache'] = cache
    R0 = torch.load(f"{a.reuse}/{os.path.basename(fo)}", weights_only=False); top = R0['top']; rec['cands'] = R0['cands']
    p2 = {b: [(None, None), (None, None)] + [(h, None) for h in top[b][0]] + [(None, k) for k in top[b][1]] + [(h, k) for h in top[b][0] for k in top[b][1]] for b in BASES}
    o2 = run_pass(snb, t, gen, n, p2, a.horizon)
    fl = run_pass(snb, t, gen, n, {3: p2[3] + [(None, None)] * 3}, a.horizon) if a.floor else None
    o1 = R0['pass1'] if a.dtype == 'bf16' else None
    rec.update(dtype=a.dtype, pass1=o1, pass1_src='run117b pass 1 (reused)' if o1 is not None else None, pass2=o2, floor_pass=fl, top=top, wall_s=time.time() - T0)
    torch.save(rec, fo)
    del cache, snb; import gc; gc.collect(); torch.cuda.empty_cache()
    s2 = o2['nll'].double().sum(1)[:37]; flm = float('nan')
    if fl is not None: sf = fl['nll'].double().sum(1); flm = float(((sf[:37] - sf[0]) - (s2 - s2[0])).abs().max())
    print(f"[e117c] {a.dtype} {q['key']} t {t} {o2['ms_per_step']:.0f} ms/step B {o2['B']} checks {o2['checks']} null {float(s2[1] - s2[0]):.3g} "
          f"floor max {flm:.3g} wall {rec['wall_s']:.0f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
print(f'[e117c] done {time.time() - t00:.0f}s', flush=True)
