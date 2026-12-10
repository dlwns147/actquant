"""E-0094 exec_3 step 3: the OLD objective of arms 2 / 3 re-priced under the engine93sp3 fake rule (Q-034).
Objective code and data = the project's J as E-0062 score62.phase_j / E-0051 run51.phase_j: JSD(FP || quantized) per token over the
LAST 512 tokens of each of the 16 gov_report documents x 8,192 tokens (E-0051 results/inputs/qwen3.pt 'gov', sha in its manifest),
per-document token mean, mean over documents. Knapsack costs = search_mckp.py's marginals: reference arch = every module at its
max-quality option (W4 everywhere; K and V (8, 128), prune 0), d_m(o) = J(ref with m := o) - J(ref) (clamped at 0 inside the DP,
as search_mckp; the raw values are stored).
sp3 rule (sim94b = fake93k3, validated by check94b / check94c): the first n = 8,192 - 512 tokens are the prompt (prompt queries read
raw K / V), positions >= n are decode steps: a decode query at p reads K quantized for j < (p // 128) * 128 and V for j < p - 128,
the rest raw; masks from sim94b.mask_src (prompt forward) at the layer's prune dim; rotated quantizer of sim94b.quant_k / quant_v.
Deviations from phase_j (written in report.md): (1) per-token decode thresholds of the sp3 engine instead of phase_j's prefill +
4 stride-128 chunks through the old KIVI cache; (2) the FP reference is the same bf16 simulator with nothing quantized (phase_j: a
separate fp16 model); (3) gov only (J_wiki of phase_j is not used by the knapsack's J).
Speed: a K / V option of layer l changes only rows >= n - 1 (prompt queries read raw K / V; rows < n - 1 are unchanged at every
layer), so K / V options run the 513 rows n - 1 .. T - 1 through layers l .. 35 against the stored raw prompt K / V of the reference
(--check compares this with the full forward). Their marginal is taken against the reference run on the SAME decode-row path at that
layer (row 'ref_fast'; the two paths differ by bf16 GEMM row-count rounding of ~5e-5, the size of a single-layer marginal).
W options change every row: full forward from layer l (layer-major cache of x_l), marginal against the full-path reference.
  python j94.py --mode marg --layers a:b --out <dir> [--ndoc 16]           marginals -> <out>/L<l>.jsonl (+ ref.json)
  python j94.py --mode arch --archs <json list of {name, arch}> --out <f>   J of full archs (grid arm)
  python j94.py --mode check --out <dir> [--ndoc 2]                        decode-row path vs full path, timing
(cwd = search_tf5, env E-0093 code/env.sh + E-0094 code on PYTHONPATH)"""
import argparse, json, math, os, sys, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
import torch.nn.functional as F
import engine85 as E85
from sim94b import Sim, R
ap = argparse.ArgumentParser(); ap.add_argument('--mode', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--layers', default='0:36'); ap.add_argument('--ndoc', type=int, default=16); ap.add_argument('--archs', default='')
ap.add_argument('--inputs', default='/SSD/actquant_rloop/E-0051/nas/actquant/rloop/experiments/E-0051/results/inputs/qwen3.pt')
a = ap.parse_args()
L, ANS = 36, 512
KV_OPTS = [(2, 32), (2, 64), (2, 128), (3, 32), (3, 64), (3, 128), (4, 128), (8, 128)]; PRUNE = [0, 16, 32, 48, 64]
REFKV = (8, 128, 0)
ev, cfg = E85.build_ev(); LIN = cfg['linear']


def mk(w=4, k=REFKV, v=REFKV, wl=None):
    A = dict(q=dict(w={l: [w] * L for l in LIN}, k=[list(k[:2])] * L, v=[list(v[:2])] * L), p=dict(k=[k[2]] * L, v=[v[2]] * L))
    if wl: A['q']['w'][wl[1]] = [wl[2] if i == wl[0] else w for i in range(L)]
    return A


REF = mk(); FPA = mk(w=16)
model = ev.sample(REF)
import model.KIVICache as KC
DOCS = torch.load(a.inputs)['gov'][:a.ndoc]; T = DOCS.shape[1]; n = T - ANS


def jsd_lp(lp, lq):
    mm_ = torch.logaddexp(lp, lq) - math.log(2.0)
    return 0.5 * ((lp.exp() * (lp - mm_)).sum(-1) + (lq.exp() * (lq - mm_)).sum(-1))


class JS(Sim):
    def att3(s, q, Kf, Vf, Kq, Vq, p0):
        """queries q at absolute positions p0.. ; keys / values [0, Tk): j < thrV -> (Kq, Vq), thrV <= j < thrK -> (Kq, V),
        thrK <= j <= p -> (K, V); thrK = (p // R) * R, thrV = p - R for p >= n, both 0 for prompt queries (raw only).
        Kq / Vq None = that part unquantized."""
        Kq = Kf if Kq is None else Kq; Vq = Vf if Vq is None else Vq
        Tk = Kf.shape[2]; dev = q.device; rep = s.nh // s.nkv
        K3 = torch.cat([Kq, Kq, Kf], 2).repeat_interleave(rep, 1); V3 = torch.cat([Vq, Vf, Vf], 2).repeat_interleave(rep, 1)
        j = torch.arange(Tk, device=dev); out = []
        for c0 in range(0, q.shape[2], s.qchunk):
            p = torch.arange(p0 + c0, p0 + min(q.shape[2], c0 + s.qchunk), device=dev)
            tk = torch.where(p >= n, (p // R) * R, 0); tv = torch.where(p >= n, (p - R).clamp_min(0), 0); assert bool((tv <= tk).all())
            m1 = j[None] < tv[:, None]; m2 = (j[None] >= tv[:, None]) & (j[None] < tk[:, None]); m3 = (j[None] >= tk[:, None]) & (j[None] <= p[:, None])
            M = torch.cat([m1, m2, m3], 1)[None, None]
            out.append(F.scaled_dot_product_attention(q[:, :, c0:c0 + len(p)], K3, V3, attn_mask=M, scale=s.hd ** -0.5))
        return torch.cat(out, 2)

    def layer(s, l, x, cs, kvr, KVp=None):
        """kvr = {'k': (b, g, M) | None, 'v': ...}. x = all rows (KVp None) or rows n-1.. (KVp = raw prompt K / V [:n-1] of layer l).
        returns (x', (k, v) raw of the given rows)."""
        q, k, v = s.qkv(l, x, cs)
        Kf, Vf = (k, v) if KVp is None else (torch.cat([KVp[0], k], 2), torch.cat([KVp[1], v], 2))
        Kq = s.quant_k(Kf, kvr['k'][2], *kvr['k'][:2]) if kvr['k'] else None
        Vq = s.quant_v(Vf, kvr['v'][2], *kvr['v'][:2]) if kvr['v'] else None
        if KVp is None:
            op = F.scaled_dot_product_attention(q[:, :, :n - 1], k[:, :, :n - 1], v[:, :, :n - 1], is_causal=True, enable_gqa=True, scale=s.hd ** -0.5)
            o = torch.cat([op, s.att3(q[:, :, n - 1:], Kf, Vf, Kq, Vq, n - 1)], 2)
        else:
            o = s.att3(q, Kf, Vf, Kq, Vq, n - 1)
        return s.post(l, x, o), (k, v)

    def lq(s, xr):
        return torch.log_softmax(s.m.lm_head(s.m.model.norm(xr[:, :ANS]))[0].float(), -1)


sim = JS(model, KC); dev = 'cuda'
ONES = torch.ones(8, 128, device=dev, dtype=torch.bfloat16)
REFR = {'k': (8, 128, ONES), 'v': (8, 128, ONES)}


def masks_for(arch, l, src):
    return {part: sim.mask(src, l, part, arch['p'][part][l]) for part in 'kv'}


@torch.no_grad()
def fp_lp():
    ev.sample(FPA); out = []
    for d in range(len(DOCS)):
        ids = DOCS[d].to(dev); x, cs = sim.embed(ids)
        for l in range(L): x = sim.layer_fp(l, x, cs)
        out.append(sim.lq(x[:, n - 1:]))
    ev.sample(REF); return out


@torch.no_grad()
def j_arch(arch, FL, docs=None):
    """full path J of a full arch (masks per layer from mask_src under this arch's weights)."""
    ev.sample(arch); vals = []
    for d in (docs if docs is not None else range(len(DOCS))):
        ids = DOCS[d].to(dev); x, cs = sim.embed(ids)
        need = any(arch['p'][p][l] > 0 for p in 'kv' for l in range(L)); src = sim.mask_src(ids.tolist(), n) if need else None
        for l in range(L):
            Ms = masks_for(arch, l, src) if need else {'k': ONES, 'v': ONES}
            kvr = {p: (arch['q'][p][l][0], arch['q'][p][l][1], Ms[p]) for p in 'kv'}
            x, _ = sim.layer(l, x, cs, kvr)
        vals.append(float(jsd_lp(FL[d], sim.lq(x[:, n - 1:])).mean()))
        del src
    return vals


t00 = time.time(); os.makedirs(a.out if a.mode != 'arch' else os.path.dirname(a.out) or '.', exist_ok=True)
FL = fp_lp(); print(f'[j94] fp pass {time.time() - t00:.0f}s docs {len(DOCS)} T {T} n {n}', flush=True)

if a.mode == 'arch':
    rows = []
    for it in json.load(open(a.archs)):
        t0 = time.time(); v = j_arch(it['arch'], FL); rows.append(dict(name=it['name'], J=float(np.mean(v)), per_doc=v, sec=time.time() - t0))
        print('[j94]', json.dumps(rows[-1]), flush=True); json.dump(rows, open(a.out, 'w'))
    sys.exit(0)

# ---- reference pass: x_l per doc (layer-major), raw prompt K / V per layer, J_ref
l0, l1 = map(int, a.layers.split(':'))
S = []
with torch.no_grad():
    for d in range(len(DOCS)):
        ids = DOCS[d].to(dev); x, cs = sim.embed(ids); kp = []; xl0 = None
        for l in range(L):
            if l == l0: xl0 = x
            x, (k, v) = sim.layer(l, x, cs, REFR); kp.append((k[:, :, :n - 1].contiguous(), v[:, :, :n - 1].contiguous()))
        S.append(dict(d=d, ids=ids, cs=cs, csr=(cs[0][:, n - 1:], cs[1][:, n - 1:]), x=xl0, kp=kp, jref=float(jsd_lp(FL[d], sim.lq(x[:, n - 1:])).mean())))
JREF = [s_['jref'] for s_ in S]
print(f'[j94] ref pass {time.time() - t00:.0f}s J_ref {np.mean(JREF):.6f} peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB', flush=True)


@torch.no_grad()
def kv_rows(s_, l, kvr_l):
    """K / V option at layer l: rows n-1.. through layers l..35 (other layers at REF)."""
    xr = s_['x'][:, n - 1:]
    for i in range(l, L): xr, _ = sim.layer(i, xr, s_['csr'], kvr_l if i == l else REFR, s_['kp'][i])
    return float(jsd_lp(FL[s_['d']], sim.lq(xr)).mean())


@torch.no_grad()
def w_full(s_, l):
    x = s_['x']
    for i in range(l, L): x, _ = sim.layer(i, x, s_['cs'], REFR)
    return float(jsd_lp(FL[s_['d']], sim.lq(x[:, n - 1:])).mean())


if a.mode == 'check':
    res = dict(J_ref=float(np.mean(JREF)), per_doc_ref=JREF, rows=[])
    # (1) REF through the full path from x_l0 == the ref pass (identity); (2) KV options: decode-row path vs full path (j_arch)
    res['ref_wfull_vs_refpass'] = [abs(w_full(s_, l0) - s_['jref']) for s_ in S]
    for part, b, g, p in (('k', 2, 32, 32), ('v', 2, 64, 48), ('k', 3, 128, 0)):
        A = mk(); A['q'][part] = [[b, g] if i == l0 else [8, 128] for i in range(L)]; A['p'][part] = [p if i == l0 else 0 for i in range(L)]
        t0 = time.time(); full = j_arch(A, FL); tf = time.time() - t0; ev.sample(REF); fast = []; t0 = time.time()
        rfast = [kv_rows(s_, l0, REFR) for s_ in S]
        for s_ in S:
            src = sim.mask_src(s_['ids'].tolist(), n); M = sim.mask(src, l0, part, p); del src
            kvr = dict(REFR); kvr[part] = (b, g, M); fast.append(kv_rows(s_, l0, kvr))
        res['rows'].append(dict(layer=l0, part=part, bits=b, group=g, prune=p, J_full=full, J_fast=fast, sec_full=tf, sec_fast=time.time() - t0,
                                max_abs=max(abs(u - v) for u, v in zip(full, fast)), ref_fast=rfast,
                                marg_full=[u - r for u, r in zip(full, JREF)], marg_fast=[u - r for u, r in zip(fast, rfast)],
                                marg_max_abs_diff=max(abs((u - r) - (v - rf)) for u, v, r, rf in zip(full, fast, JREF, rfast))))
        print('[j94 check]', json.dumps(res['rows'][-1]), flush=True)
    tw = time.time(); ev.sample(mk(wl=(l0, LIN[0], 2))); [w_full(s_, l0) for s_ in S]; res['sec_w_option'] = time.time() - tw; ev.sample(REF)
    json.dump(res, open(f'{a.out}/check.json', 'w'), indent=1); print('[j94 check] done', json.dumps({k: v for k, v in res.items() if k != 'rows'}), flush=True)
    sys.exit(0)

json.dump(dict(J_ref=float(np.mean(JREF)), per_doc=JREF, ref='W4, K/V (8,128) p0', ndoc=len(DOCS), T=T, n=n), open(f'{a.out}/ref.json', 'w'))
for l in range(l0, l1):
    f = f'{a.out}/L{l:02d}.jsonl'; tl = time.time(); nrow = 0
    if not os.path.exists(f'{a.out}/L{l:02d}.done'):
        out = open(f, 'w')
        with torch.no_grad():
            Ms = []
            for s_ in S:
                src = sim.mask_src(s_['ids'].tolist(), n); Ms.append({(part, p): sim.mask(src, l, part, p) for part in 'kv' for p in PRUNE}); del src
            RF = [kv_rows(s_, l, REFR) for s_ in S]
            out.write(json.dumps(dict(layer=l, part='ref_fast', J=float(np.mean(RF)), per_doc=RF)) + '\n')
            for part in 'kv':
                for b, g in KV_OPTS:
                    for p in PRUNE:
                        if (b, g, p) == REFKV: continue
                        t0 = time.time(); vals = []
                        for s_, M in zip(S, Ms):
                            kvr = dict(REFR); kvr[part] = (b, g, M[part, p]); vals.append(kv_rows(s_, l, kvr))
                        out.write(json.dumps(dict(layer=l, part=part, bits=b, group=g, prune=p, J=float(np.mean(vals)), marg=float(np.mean(vals) - np.mean(RF)),
                                                  per_doc=vals, sec=time.time() - t0)) + '\n'); nrow += 1
            out.flush(); del Ms
            for lin in LIN:
                for b in (2, 3):
                    t0 = time.time(); ev.sample(mk(wl=(l, lin, b))); vals = [w_full(s_, l) for s_ in S]
                    out.write(json.dumps(dict(layer=l, part='w', linear=lin, bits=b, J=float(np.mean(vals)), marg=float(np.mean(vals) - np.mean(JREF)),
                                              per_doc=vals, sec=time.time() - t0)) + '\n'); nrow += 1
            ev.sample(REF); out.close()
        open(f'{a.out}/L{l:02d}.done', 'w').write(f'{nrow} rows {time.time() - tl:.0f}s\n')
    with torch.no_grad():
        for s_ in S: s_['x'], _ = sim.layer(l, s_['x'], s_['cs'], REFR)
    print(f'[j94] layer {l}: {nrow} rows {time.time() - tl:.0f}s (total {time.time() - t00:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)', flush=True)
print(f'[j94] done {time.time() - t00:.0f}s', flush=True)
