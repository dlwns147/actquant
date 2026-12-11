"""E-0100 exec_1 pre-lock probe: prefix replay + mid-trace switch of KV (oldest n2 tokens KV4 -> KV2) or of the recurrent state (chosen GDN layers fp32 -> GGA@44).
KV: engine97 packed layout split in two segments per attention layer: [0, n2) at b2 bits, [n2, Tcap) at 4 bits (same kernels; partial pv sums concatenated then summed once).
State: selected layers are held between steps only as packed GGA@44 codes (E-0067 plan, E-0098 packed98 encode / decode), decoded one layer at a time.
usage: probe100.py sanity|pilot|gsanity|greedy [--arm R|K|S] [--t 2048,16384]
greedy (exec_2): argmax decoding, one continuation per eligible trace, run to <|im_end|> or TOTAL tokens (prompt + prefix + continuation), one Tmax for every arm and t."""
import argparse, json, os, sys, time, gc
from types import SimpleNamespace
import numpy as np
import torch
import hyb93b as H
import hyb93hp as HP
import engine93hq as Q
import engine97 as E
import packed98 as P98
import state98 as S98
import lib97, mathscore as M
from sampler import SEED_BASE, reference_warpers, inverse_cdf
sys.path.insert(0, S98.E67 + '/code')
import statecodecs as C

MF, W, G, SPLIT_T = HP.MF, HP.W, HP.G, HP.SPLIT_T
X = '/SSD/actquant_rloop/work/rloop/experiments/E-0100'
E97 = '/SSD/actquant_rloop/work/rloop/experiments/E-0097'
GEN, NS, KVTOK = 4096, 8, 4096          # continuation length, samples per trace, bytes freed per token by KV4 -> KV2 (8 layers x 4 heads x 256 x 2 x 2 bit)
up = lambda x, m: (x + m - 1) // m * m
tcap_of = lambda t: up(t + GEN + 64, 1024)
TOTAL = 32768; GTCAP = up(TOTAL + 64, 1024)


class SplitLayer(HP.PKLayer):
    def __init__(s, nkv, D, Tcap, n2, b2, dev):
        assert n2 % G == 0
        s.b = None; s.nkv, s.D, s.Tcap, s.n2, s.b2 = nkv, D, Tcap, n2, b2; s.is_initialized = True; s.lens = None; s.keys = s.values = None
        R_ = MF * nkv; bf = torch.bfloat16
        def seg(T, b):
            z = lambda *sh, dt=bf: torch.zeros(*sh, dtype=dt, device=dev)
            return SimpleNamespace(T=T, b=b, kc=z(R_, D, T * b // 32, dt=torch.int32), kx=z(R_, D, T // G), km=z(R_, D, T // G),
                                   vc=z(R_, T, D * b // 32, dt=torch.int32), vx=z(R_, T, D // G), vm=z(R_, T, D // G))
        s.lo = seg(n2, b2) if n2 else None; s.hi = seg(Tcap - n2, 4)
        s.wk = torch.zeros(MF, nkv, W, D, dtype=bf, device=dev); s.wv = torch.zeros_like(s.wk)

    def _seg_put(s, g, rows, K, V, o, e):
        kc, kx, km = Q.qpack(K.transpose(1, 2).contiguous(), g.b)
        g.kc[rows, :, o * g.b // 32:e * g.b // 32] = kc; g.kx[rows, :, o // G:e // G] = kx; g.km[rows, :, o // G:e // G] = km
        vc, vx, vm = Q.qpack(V.contiguous(), g.b)
        g.vc[rows, o:e] = vc; g.vx[rows, o:e] = vx; g.vm[rows, o:e] = vm

    def put(s, rows, K, V, o, e):
        """K, V [nkv, e - o, D] rotated bf16 of positions [o, e), quantized at the width of their segment."""
        c = min(e, s.n2)
        if o < c: s._seg_put(s.lo, rows, K[:, :c - o], V[:, :c - o], o, c)
        c = max(o, s.n2)
        if c < e: s._seg_put(s.hi, rows, K[:, c - o:], V[:, c - o:], c - s.n2, e - s.n2)

    def pack(s, r, d0, t):
        pos = torch.arange(d0, t, device=s.wk.device) % W
        s.put(slice(r * s.nkv, (r + 1) * s.nkv), s.wk[r][:, pos], s.wv[r][:, pos], d0, t)

    def seg_values(s, g, r, n):
        rows = slice(r * s.nkv, (r + 1) * s.nkv)
        return (Q.qunpack(g.kc[rows], g.kx[rows], g.km[rows], g.b).transpose(1, 2)[:, :n], Q.qunpack(g.vc[rows], g.vx[rows], g.vm[rows], g.b)[:, :n])

    def nbytes(s):
        ts = [s.wk, s.wv] + [x for g in (s.lo, s.hi) if g is not None for x in (g.kc, g.kx, g.km, g.vc, g.vx, g.vm)]
        return sum(t.numel() * t.element_size() for t in ts)


def switch_values(K, V, b2):
    """engine97pg switch rule applied to rotated raw values: KV4 store -> de-rotate -> re-rotate (what the b2 pack then quantizes)."""
    Hm = HP.hadamard(K.shape[-1], K.device)
    qc = Q.qpack(K.transpose(1, 2).contiguous(), 4); K4 = Q.qunpack(*qc, 4).transpose(1, 2).contiguous()
    qc = Q.qpack(V.contiguous(), 4); V4 = Q.qunpack(*qc, 4).contiguous()
    return HP.rot((K4.float() @ Hm.t()).to(torch.bfloat16)), HP.rot((V4.float() @ Hm.t()).to(torch.bfloat16))


class SplitSlice(Q.PKSliceQ):
    def __init__(s, eng, Tmax):
        import arms as A
        s.e = eng; s.cache = A.make_cache(eng.model); s.lens = torch.zeros(MF, dtype=torch.long); s.done = {}
        s.items = [None] * MF; s.lin_init = False; s.graph = None; s.Tcap = Tmax; s.st = {}
        for i in eng.att: s.cache.layers[i] = SplitLayer(eng.nkv, eng.hd, Tmax, eng.n2, eng.b2, eng.dev)
        s.done_dev = torch.zeros(MF, dtype=torch.long, device=eng.dev)

    def join(s, r, c1, L):
        """prefix of length L (batch-1 prefill) -> row r in R's format, then the switch: positions < n2 go to b2 bits from their 4-bit stored values."""
        t = s.e._target(L); ar = torch.arange(t, L)
        for i in s.e.att:
            Ly = s.cache.layers[i]; K, V = HP.rot(c1.layers[i].keys[0]), HP.rot(c1.layers[i].values[0])
            rows = slice(r * Ly.nkv, (r + 1) * Ly.nkv)
            o = 0
            while o < t:
                e = min(t, o + 4096, Ly.n2 if o < Ly.n2 else t)
                k, v = K[:, o:e], V[:, o:e]
                if o < Ly.n2 and Ly.b2 != 4: k, v = switch_values(k, v, Ly.b2)
                Ly.put(rows, k, v, o, e); o = e
            Ly.wk[r].zero_(); Ly.wv[r].zero_()
            Ly.wk[r][:, ar % W] = K[:, t:L]; Ly.wv[r][:, ar % W] = V[:, t:L]
        Q._join_rec(s, r, c1)
        s.lin_init = True; s.lens[r] = L; s.done[r] = t


class State:
    """kind 'gga' (packed GGA@44) or 'identity' (sanity) on the GDN layers `sel` (indices 0..23)."""
    def __init__(s, model, eng, sel, kind, base, check):
        s.eng, s.sel, s.kind, s.base, s.check = eng, list(sel), kind, base, check
        s.cur = None; s.mism = 0; s.nval = 0; s.handles = []
        s.keys = sorted(base.plan)
        gdn = [m for m in model.modules() if type(m).__name__.endswith('GatedDeltaNet')]
        assert len(gdn) == len(eng.rec) == len(s.keys)
        for j in s.sel:
            s.handles.append(gdn[j].register_forward_pre_hook(lambda mod, a, j=j: s._before(j)))
            s.handles.append(gdn[j].register_forward_hook(lambda mod, a, o, j=j: s._after(j)))

    def encode(s, j, x):
        if s.kind == 'identity': return dict(x=x.clone())
        bits, w = s.base.plan[s.keys[j]]; bits, w = bits.to(x.device), w.to(x.device)
        fake, z, r_full, c, _ = C.fit_codes(x, bits, w, s.base.group, None)
        o = SimpleNamespace(kind='S3_GGA44', base=s.base, last=(s.keys[j], z, r_full, c, bits))
        fake = fake.to(x.dtype); d = P98.StateStore.encode(o, fake)
        if s.check:
            s.mism += int((P98.StateStore.decode(o, d) != fake).sum()); s.nval += fake.numel()
        return d

    def decode(s, d):
        if s.kind == 'identity': return d['x'].clone()
        return P98.StateStore.decode(SimpleNamespace(kind='S3_GGA44', base=s.base), d)

    def rs(s, sl, j):
        rs = sl.cache.layers[s.eng.rec[j]].recurrent_states
        return rs, next(iter(rs))

    def switch(s, sl):
        for j in s.sel:
            rs, k = s.rs(sl, j); sl.st[j] = s.encode(j, rs[k]); rs[k] = None

    def _before(s, j):
        if s.cur is not None:
            rs, k = s.rs(s.cur, j); rs[k] = s.decode(s.cur.st[j])

    def _after(s, j):
        if s.cur is not None:
            rs, k = s.rs(s.cur, j); s.cur.st[j] = s.encode(j, rs[k]); rs[k] = None

    def remove(s):
        for h in s.handles: h.remove()


class SplitEngine(E.EnginePKQ97):
    slice_cls = SplitSlice

    def __init__(s, model, n2=0, b2=2):
        super().__init__(model, kvb={-1: (4, 4)}, pace_on=False, graph=False, pace=None)
        s.kvb = {i: (4, 4) for i in s.att}; s.n2, s.b2 = n2, b2; s.state = None

    def attend(s, module, q, k, v, scaling):
        Ly = s._cur_slice.cache.layers[module.layer_idx]
        _, Hh, _, D = q.shape; nkv = Ly.nkv; R_ = Hh // nkv; lens = s._cur_lens; done = s._cur_done; Hm = HP.hadamard(D, q.device)
        qr = q[:, :, 0].float() @ Hm; qf = qr.reshape(-1, D).contiguous(); segs = [g for g in (Ly.lo, Ly.hi) if g is not None]
        sc = torch.cat([HP.H_ext().qk_packed(qf, g.kc, g.kx, g.km, g.b, G, float(scaling))[:, :g.T] for g in segs], -1)
        ar = torch.arange(Ly.Tcap, device=q.device)
        sc = torch.where((ar[None] < done[:, None])[:, None], sc.reshape(MF, Hh, Ly.Tcap), float('-inf')).reshape(MF * Hh, Ly.Tcap)
        ws = (qr.view(MF, nkv, R_, D) @ Ly.wk.float().transpose(-1, -2)) * scaling
        j = torch.arange(W, device=q.device)
        wvalid = ((j[None] - done[:, None]) % W) <= (lens - done)[:, None]
        ws = torch.where(wvalid[:, None, None], ws, float('-inf')).reshape(MF * Hh, W)
        P = torch.softmax(torch.cat([sc, ws], -1), -1)
        parts = []; o0 = 0
        for g in segs:
            parts.append(HP.H_ext().pv_packed(P[:, o0:o0 + g.T].contiguous(), g.vc, g.vx, g.vm, g.b, G, up(g.T, SPLIT_T) // SPLIT_T)); o0 += g.T
        o = torch.cat(parts, 0).sum(0)
        o = o.view(MF, nkv, R_, D) + P[:, Ly.Tcap:].reshape(MF, nkv, R_, W) @ Ly.wv.float()
        return (o.reshape(MF, Hh, D) @ Hm.t()).to(q.dtype).unsqueeze(1)

    @torch.no_grad()
    def step(s, sl, toks):
        if s.state: s.state.cur = sl
        try: return super().step(sl, toks)
        finally:
            if s.state: s.state.cur = None


# ---------------------------------------------------------------- data, bytes, design
def traces(tok):
    its = {x['id']: x for x in json.load(open(f'{E97}/results/items/calib48.json'))}
    out = []
    for l in open('/SSD/actquant_rloop/E-0097/calib/fp.jsonl'):
        r = json.loads(l); x = its[r['id']]
        ids = tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids
        assert len(ids) == r['prompt_len']
        out.append(dict(id=r['id'], idx=r['idx'], level=r['level'], gold=r['gold'], prompt=ids, gen=r['gen_ids'], length=len(ids) + len(r['gen_ids'])))
    return out


def even(k, n=24):
    return [int((j + .5) * n / k) for j in range(k)]


def design(t, save):
    """save[j] = bytes per sequence freed by GGA@44 on GDN layer j. S: fewest evenly spaced layers reaching B (one fewer if that exceeds what KV older than t can free); K: n2 matched to S's bytes."""
    kvcap = t * KVTOK; B = min(kvcap, sum(save))
    kpi = next(k for k in range(1, 25) if sum(save[j] for j in even(k)) >= B - 1)
    k = kpi if sum(save[j] for j in even(kpi)) <= kvcap else kpi - 1
    sb = sum(save[j] for j in even(k)); n2 = min(t, int(round(sb / KVTOK / G)) * G)
    pn2 = min(t, up(int(np.ceil(B / KVTOK)), G))
    return dict(t=t, B=B, pi_rule=dict(k=kpi, S_bytes=sum(save[j] for j in even(kpi)), K_n2=pn2, K_bytes=pn2 * KVTOK), k=k, layers=even(k), S_bytes=sb, n2=n2, K_bytes=n2 * KVTOK, mismatch=(n2 * KVTOK - sb) / sb)


def prefill(eng, rt, tr, t):
    ids = (tr['prompt'] + tr['gen'])[:t]
    assert len(ids) == t and tr['length'] >= t + 512
    with torch.no_grad(), rt.context(): return eng.prefill(ids)


def run_slice(eng, rt, base, rows, t, arm, d, nstep, same=False, check=False, greedy=False, npad=0, tcap=None):
    """rows = [(trace, sample)] x 32. arm R / K / S (same=True: same-format switch). -> toks [32, nstep], marg, ent, info."""
    gc.collect(); torch.cuda.empty_cache(); t0 = time.time()
    eng.n2, eng.b2 = (1024, 4) if same else ((d['n2'], 2) if arm == 'K' else (0, 2))
    m0 = torch.cuda.memory_allocated()
    sl = SplitSlice(eng, tcap or tcap_of(t))
    st = None
    if same: st = State(eng.model, eng, range(24), 'identity', base, False)
    elif arm == 'S': st = State(eng.model, eng, d['layers'], 'gga', base, check)
    first, cache = [], {}
    for r, (tr, k) in enumerate(rows):
        if tr['id'] not in cache: cache = {tr['id']: prefill(eng, rt, tr, t)}
        c1, lg = cache[tr['id']]
        with torch.no_grad(), rt.context(): sl.join(r, c1, t)
        sl.items[r] = (tr['id'], k); first.append(lg)
    del cache, c1
    with torch.no_grad():
        if st: st.switch(sl)
    eng.state = st
    gc.collect(); torch.cuda.empty_cache(); held = torch.cuda.memory_allocated() - m0
    u = None if greedy else torch.stack([torch.rand(nstep, generator=torch.Generator().manual_seed(SEED_BASE + 1000003 * t + 16 * tr['idx'] + k + (7919 if arm == 'R2' else 0)), dtype=torch.float64) for tr, k in rows]).to(eng.dev)
    toks = torch.zeros(MF, nstep, dtype=torch.long); marg = torch.zeros(MF, nstep, device=eng.dev); ent = torch.zeros_like(marg)
    warp = reference_warpers(); lg = torch.stack(first); fin = torch.zeros(MF, dtype=torch.bool); t1 = time.time()
    if npad: fin[MF - npad:] = True                      # padding rows never hold the loop open
    with torch.no_grad(), rt.context():
        for n in range(nstep):
            lg = lg.float(); lp = torch.log_softmax(lg, -1); tv = torch.topk(lg, 2, -1).values
            marg[:, n] = tv[:, 0] - tv[:, 1]; ent[:, n] = -(lp.exp() * lp).sum(-1)
            j = (lg.argmax(-1) if greedy else inverse_cdf(torch.softmax(warp(None, lg), -1), u[:, n])).cpu(); toks[:, n] = j; fin |= j == M.IM_END
            if n == nstep - 1 or bool(fin.all()): break
            lg = eng.step(sl, j)
            if n % 500 == 0: print(f'  [{arm} t{t}] step {n} {time.time() - t1:.0f}s finished {int(fin[:MF - npad].sum())}/{MF - npad}', flush=True)
    info = dict(prefill_s=t1 - t0, decode_s=time.time() - t1, steps=n + 1, held_bytes_per_seq=held / MF, kv_bytes_per_seq=sum(sl.cache.layers[i].nbytes() for i in eng.att) / MF,
                gga_mismatch=st.mism if st else 0, gga_values=st.nval if st else 0)
    if st: st.remove()
    eng.state = None
    return toks[:, :n + 1], marg[:, :n + 1].cpu().numpy().astype(np.float16), ent[:, :n + 1].cpu().numpy().astype(np.float16), info, sl


def main():
    p = argparse.ArgumentParser(); p.add_argument('mode'); p.add_argument('--arm', default='R'); p.add_argument('--t', default='2048,16384'); p.add_argument('--ntr', type=int, default=12); a = p.parse_args()
    t00 = time.time()
    model, tok, rt, wck = lib97.load(); eng = SplitEngine(model)
    impl = model.config.get_text_config()._attn_implementation
    base = S98.make_method('S3_GGA44', model, tok); base = getattr(base, 'base', base)
    trs = traces(tok); print(f'ready {time.time() - t00:.0f}s wcheck {wck} attn {impl} layers {len(eng.rec)} plan keys {sorted(base.plan)[:4]}...', flush=True)
    elig = {t: [x for x in trs if x['length'] >= t + 512] for t in (2048, 8192, 16384)}
    tc = model.config.get_text_config(); shp = (tc.linear_num_value_heads, tc.linear_key_head_dim, tc.linear_value_head_dim)

    if a.mode == 'sanity':
        out = f'{X}/results/smoke'; os.makedirs(out, exist_ok=True); res = dict(wcheck=wck, attn=impl)
        # (b), (c): per-layer state bytes per sequence, tensors as the packed path stores them + allocator
        fp, gga, bf, alloc, mism = [], [], [], [], 0
        keep = []
        for j in range(24):
            x = torch.randn((MF,) + shp, device=eng.dev) * .1
            st = State.__new__(State); st.kind, st.base, st.check, st.keys, st.mism, st.nval = 'gga', base, True, sorted(base.plan), 0, 0
            m0 = torch.cuda.memory_allocated(); d = st.encode(j, x); keep.append(d); alloc.append((torch.cuda.memory_allocated() - m0) / MF)
            fp.append(x.numel() * 4 // MF); bf.append(x.numel() * 2 // MF); mism += st.mism
            gga.append(sum(v.numel() * v.element_size() for n, v in d.items() if n != 'bits') // MF)
        del keep
        save = [f - g for f, g in zip(fp, gga)]
        res['state_bytes_per_seq'] = dict(fp32=fp, gga=gga, gga_alloc=alloc, bf16=bf, gga_saving=save, bf16_saving=[f - b for f, b in zip(fp, bf)], gga_encode_mismatch=mism)
        # (a): KV bytes per sequence vs n (all 8 attention layers), layout formula and allocator, at Tcap of t = 16K
        T = tcap_of(16384); kv = []
        for n in (0, 1024, 2048, 4096, 8192, 10880, 16384):
            gc.collect(); torch.cuda.empty_cache(); m0 = torch.cuda.memory_allocated()
            ls = [SplitLayer(eng.nkv, eng.hd, T, n, 2, eng.dev) for _ in eng.att]
            kv.append(dict(n=n, layout=sum(l.nbytes() for l in ls) // MF, alloc=(torch.cuda.memory_allocated() - m0) // MF,
                           ring=sum(l.wk.numel() * 4 for l in ls) // MF, scales=sum((g.kx.numel() + g.km.numel() + g.vx.numel() + g.vm.numel()) * 2 for l in ls for g in (l.lo, l.hi) if g is not None) // MF))
            del ls
        res['kv_bytes_per_seq'] = kv
        res['design'] = {t: design(t, save) for t in elig}
        json.dump(res, open(f'{out}/bytes.json', 'w'), indent=1); print(json.dumps(res['design']), flush=True)
        # sanity: 4 units x 8 samples at t = 2K
        sel = [elig[2048][i] for i in (0, 11, 22, 33)]; rows = [(tr, k) for tr in sel for k in range(NS)]; d = res['design'][2048]; NST = 384
        runs = {}
        for name, kw in (('R', {}), ('R_again', {}), ('same', dict(same=True)), ('K', {}), ('S', dict(check=True))):
            arm = name if name in ('K', 'S') else 'R'
            tk, mg, en, info, sl = run_slice(eng, rt, base, rows, 2048, arm, d, NST, **kw); runs[name] = (tk, mg, en, info)
            if name == 'K':
                # stored 2-bit values == reference of the switch rule computed independently from the prefill K / V (row 0 and row 31)
                bad = {}
                for r in (0, 31):
                    with torch.no_grad(), rt.context(): c1, _ = eng.prefill((rows[r][0]['prompt'] + rows[r][0]['gen'])[:2048])
                    mm = nn = 0
                    for i in eng.att:
                        Ly = sl.cache.layers[i]; n = min(Ly.n2, eng._target(2048))
                        K, V = switch_values(HP.rot(c1.layers[i].keys[0])[:, :n], HP.rot(c1.layers[i].values[0])[:, :n], 2)
                        Kr = Q.qunpack(*Q.qpack(K.transpose(1, 2).contiguous(), 2), 2).transpose(1, 2); Vr = Q.qunpack(*Q.qpack(V.contiguous(), 2), 2)
                        Ks, Vs = Ly.seg_values(Ly.lo, r, n)
                        mm += int((Ks != Kr).sum() + (Vs != Vr).sum()); nn += 2 * Kr.numel()
                    bad[r] = [mm, nn]
                res['kv2_stored_vs_reference'] = bad
            del sl
        for name, (tk, mg, en, info) in runs.items():
            R = runs['R']; neq = int((tk != R[0]).any(1).sum()) if tk.shape == R[0].shape else -1
            res[name] = dict(rows_differ_from_R=neq, margins_equal_R=bool(tk.shape == R[0].shape and np.array_equal(mg, R[1])), ent_equal_R=bool(tk.shape == R[0].shape and np.array_equal(en, R[2])), **info)
            print(name, json.dumps(res[name]), flush=True)
        json.dump(res, open(f'{out}/sanity.json', 'w'), indent=1)
        ok = res['same']['rows_differ_from_R'] == 0 and res['same']['margins_equal_R'] and res['R_again']['rows_differ_from_R'] == 0 and all(v[0] == 0 for v in res['kv2_stored_vs_reference'].values()) and res['S']['gga_mismatch'] == 0
        print('SANITY', 'PASS' if ok else 'FAIL', flush=True); sys.exit(0 if ok else 1)

    if a.mode == 'gsanity':
        out = f'{X}/results/smoke'; B = json.load(open(f'{out}/bytes.json')); t = 2048; d = B['design'][str(t)]; NST = 256
        sel = [elig[t][i] for i in (0, 11, 22, 33)]; rows = [(tr, 0) for _ in range(8) for tr in sel]   # each trace in 8 slots
        res = dict(wcheck=wck, attn=impl, t=t, steps=NST, tcap=GTCAP); runs = {}
        for name, kw in (('R', {}), ('R_again', {}), ('same', dict(same=True)), ('K', {}), ('S', dict(check=True))):
            tk, mg, en, info, sl = run_slice(eng, rt, base, rows, t, name if name in ('K', 'S') else 'R', d, NST, greedy=True, tcap=GTCAP, **kw); del sl
            runs[name] = (tk, mg, en)
            R = runs['R']
            res[name] = dict(rows_differ_from_R=int((tk != R[0]).any(1).sum()), margins_equal_R=bool(np.array_equal(mg, R[1])),
                             rows_differ_across_slots=int(sum((tk[r] != tk[r % 4]).any() for r in range(MF))), **info)
            print(name, json.dumps(res[name]), flush=True)
        json.dump(res, open(f'{out}/gsanity.json', 'w'), indent=1)
        ok = all(res[n]['rows_differ_from_R'] == 0 and res[n]['margins_equal_R'] for n in ('R_again', 'same')) and res['S']['gga_mismatch'] == 0 and res['K']['rows_differ_from_R'] > 0 and res['S']['rows_differ_from_R'] > 0
        print('GSANITY', 'PASS' if ok else 'FAIL', flush=True); sys.exit(0 if ok else 1)

    if a.mode == 'greedy':
        out = f'{X}/results/greedy'; os.makedirs(out, exist_ok=True)
        B = json.load(open(f'{X}/results/smoke/bytes.json'))
        for t in map(int, a.t.split(',')):
            d = B['design'][str(t)]; el = sorted(elig[t], key=lambda x: (x['length'], x['idx']))   # similar reference lengths share a slice; same layout in every arm
            if t == 8192: el = el[:MF]      # 8K: one slice only (32 of 33; the longest-reference trace dropped) to stay within the 6 GPU-h of exec_2
            for s0 in range(0, len(el), MF):
                real = el[s0:s0 + MF]; npad = MF - len(real); rr = [(tr, 0) for tr in real] + [(real[0], 0)] * npad
                tk, mg, en, info, sl = run_slice(eng, rt, base, rr, t, a.arm, d, TOTAL - t, greedy=True, npad=npad, tcap=GTCAP); del sl
                tag = f'{a.arm}_t{t}_s{s0 // MF}'; np.savez_compressed(f'{out}/{tag}.npz', marg=mg[:len(real)], ent=en[:len(real)])
                with open(f'{out}/{a.arm}_t{t}.jsonl', 'a') as f:
                    for r, tr in enumerate(real):
                        g = tk[r].tolist(); finished = M.IM_END in g; g = g[:g.index(M.IM_END) + 1] if finished else g
                        pre = tr['gen'][:t - len(tr['prompt'])]; sc = M.score_ids(pre + g, tr['gold'], 10 ** 9, tok.decode)
                        f.write(json.dumps(dict(arm=a.arm, t=t, id=tr['id'], idx=tr['idx'], level=tr['level'], ref_left=tr['length'] - t, n=len(g), finished=finished, gen_ids=g,
                                                think_closed=sc['think_closed'], think_in_prefix=M.THINK_END in pre, answer=sc['answer'], correct=sc['correct'], ftype=sc['ftype'],
                                                tail=tok.decode(g[-60:]), npz=tag + '.npz', row=r)) + '\n')
                with open(f'{out}/timing_{a.arm}.jsonl', 'a') as f:
                    f.write(json.dumps(dict(arm=a.arm, t=t, slice=s0 // MF, B=MF, real_rows=len(real), attn=impl, **info)) + '\n')
                print(f'[{a.arm} t{t}] slice {s0 // MF} done {info}', flush=True)
        return

    out = f'{X}/results/pilot'; os.makedirs(out, exist_ok=True)
    B = json.load(open(f'{X}/results/smoke/bytes.json'))
    for t in map(int, a.t.split(',')):
        el = elig[t]; sel = [el[int((i + .5) * len(el) / a.ntr)] for i in range(a.ntr)]
        rows = [(tr, k) for tr in sel for k in range(NS)]; d = B['design'][str(t)]
        for s0 in range(0, len(rows), MF):
            rr = rows[s0:s0 + MF]; assert len(rr) == MF
            tk, mg, en, info, sl = run_slice(eng, rt, base, rr, t, a.arm, d, GEN); del sl
            np.savez_compressed(f'{out}/{a.arm}_t{t}_s{s0 // MF}.npz', marg=mg, ent=en)
            with open(f'{out}/{a.arm}_t{t}.jsonl', 'a') as f:
                for r, (tr, k) in enumerate(rr):
                    g = tk[r].tolist(); g = g[:g.index(M.IM_END) + 1] if M.IM_END in g else g
                    pre = tr['gen'][:t - len(tr['prompt'])]; sc = M.score_ids(pre + g, tr['gold'], 10 ** 9, tok.decode)
                    f.write(json.dumps(dict(arm=a.arm, t=t, id=tr['id'], idx=tr['idx'], sample=k, level=tr['level'], ref_left=tr['length'] - t, n=len(g), gen_ids=g, think_closed=sc['think_closed'],
                                            think_in_prefix=M.THINK_END in pre, answer=sc['answer'], correct=sc['correct'], ftype=sc['ftype'], npz=f'{a.arm}_t{t}_s{s0 // MF}.npz', row=r)) + '\n')
            with open(f'{out}/timing_{a.arm}.jsonl', 'a') as f:
                f.write(json.dumps(dict(arm=a.arm, t=t, slice=s0 // MF, B=MF, attn=impl, **info)) + '\n')
            print(f'[{a.arm} t{t}] slice {s0 // MF} done {info}', flush=True)


if __name__ == '__main__': main()
