"""E-0098 exec_6: QUALITY-ONLY (fake-path) generation for the rows with no packed layout: A3 (PM-KVQ), A6 (SealKV), S1-S4 (state codec + paired KV row).
Same items / prompt / sampler / per-item seeds / cap / row format as run97m.py. Engine = hyb93b's fixed 32-slot driver, W4 awqclipstd packed weights, BF16 slot K / V that are
overwritten with the quantized values at the positions and widths of the calibration scorer (score98._fqK / _fqV / SealKV encode_decode; specs = state98.kv_specs of the pick);
state codecs: statequant (PACE48, GGA, GGA+PW) on the model's GDN ops with per-slot positions / PureWrite queues, HybridQuant = state98._hq_store on the slot cache.
Usage: gen98.py --row A3|A6|S1_PACE48|S2_GGA_PW|S3_GGA44|S4_HybridQuant --rows-json <rows.json> --out <dir> --sel smoke|all [--items f] [--tag t] [--B 32]"""
import argparse, contextlib, gc, json, os, sys, time
import torch
import hyb93b as H
import hyb93hp as HP
import score98 as S8
import state98 as S98

MF, RING = H.MF, 512
SINK, WIN, BL = 128, 256, 16                      # SealKV (score98 defaults)


def t_seal(n):
    """positions [SINK, t) are shown coded to a query at position n (>= L)."""
    return max(SINK, ((n + 1 - WIN) // BL) * BL)


def kv_specs(label, pick, att, L):
    if label.startswith('U'):
        w = int(label[1]); return S8.specs_static(att, [w] * len(att), [w] * len(att))
    sp = S98.kv_specs(label, pick, att, L)
    for v in sp.values():
        if v['kind'] == 'keepma':
            assert v['kper'] == 0, 'MultiAlloc token protection (k > 0) has no generation path here'
            v['kind'] = 'static'
    return sp


class FLayer(H.SlotLayer):
    """slot K / V in the codec's rotated basis; SealKV also keeps unrotated and coded rings."""
    def __init__(s, eng, li, Tmax):
        z = torch.zeros(MF, eng.nkv, Tmax, eng.hd, dtype=torch.bfloat16, device=eng.dev)
        super().__init__(z, z.clone()); s.e, s.li = eng, li
        if eng.seal:
            r = torch.zeros(MF, eng.nkv, RING, eng.hd, dtype=torch.bfloat16, device=eng.dev)
            s.rawk, s.rawv, s.codk, s.codv = r, r.clone(), r.clone(), r.clone()

    def rot(s, x):
        return (x.float() @ s.e.Hm).to(x.dtype)

    def update(s, k, v, *a, **kw):
        ar = torch.arange(k.shape[0], device=k.device)
        s.keys[ar, :, s.lens] = s.rot(k)[:, :, 0]; s.values[ar, :, s.lens] = s.rot(v)[:, :, 0]
        if s.e.seal:
            p = s.lens % RING; s.rawk[ar, :, p] = k[:, :, 0]; s.rawv[ar, :, p] = v[:, :, 0]
        if s.e.capture is not None: s.e.capture.setdefault(s.li, []).append((k[0, :, 0].clone(), v[0, :, 0].clone()))
        return s.keys, s.values


class FSlice(HP._OrigSlice):              # H.Slice itself is hyb93hp's factory hook
    def __init__(s, eng, Tmax):
        import arms as A
        s.e = eng; s.cache = A.make_cache(eng.model); s.lens = torch.zeros(MF, dtype=torch.long); s.done = {}
        s.items = [None] * MF; s.lin_init = False
        for i in eng.att: s.cache.layers[i] = FLayer(eng, i, Tmax)
        s.specs = [None] * MF; s.stage = [dict() for _ in range(MF)]; s.shown = [SINK] * MF; s.coded = [SINK] * MF
        s.pw = {}; s.hqr = {}
        eng.slices.append(s)

    def join(s, r, c1, L):
        e = s.e
        s.specs[r] = e.specs_of(s.items_next, L) if e.specs_of else {}
        for i in e.att:
            Ly = s.cache.layers[i]; k, v = c1.layers[i].keys[0], c1.layers[i].values[0]
            if e.capture is not None: e.capture[i] = [(k[:, p].clone(), v[:, p].clone()) for p in range(L)]
            Ly.keys[r].zero_(); Ly.values[r].zero_(); Ly.keys[r, :, :L] = Ly.rot(k); Ly.values[r, :, :L] = Ly.rot(v)
        s.done[r] = 0; s.stage[r] = {}
        if e.seal:
            n16 = (L // BL) * BL; s.coded[r] = max(SINK, n16); s.shown[r] = SINK; t = t_seal(L)
            for i in e.att:
                Ly = s.cache.layers[i]
                for src, raw, cod, buf, part in ((c1.layers[i].keys, Ly.rawk, Ly.codk, Ly.keys, 'K'), (c1.layers[i].values, Ly.rawv, Ly.codv, Ly.values, 'V')):
                    pos = torch.arange(max(0, L - RING), L, device=e.dev); raw[r][:, pos % RING] = src[0][:, pos]
                    if n16 > SINK:
                        q = e.encode(i, part, src[0, :, SINK:n16])
                        if t > SINK: buf[r, :, SINK:t] = q[:, :t - SINK]
                        if n16 > t: cod[r][:, torch.arange(t, n16, device=e.dev) % RING] = q[:, t - SINK:]
            s.shown[r] = t
        else:
            e.quantize_row(s, r, L)
        # recurrent layers (hyb93b.Slice.join, recurrent part)
        import engine93hq as Q
        Q._join_rec(s, r, c1)
        s.lin_init = True; s.lens[r] = L
        if e.pw is not None: e.pw_join(s, r)
        if e.hq is not None: e.hq_join(s, r)


class FakeEngine(HP.EngineR):
    slice_cls = FSlice

    def __init__(s, model, specs_of, state=None, method=None, hq=None, capture=False):
        """specs_of(item, L) -> {layer: score98 spec} ({} or None = fp KV); state / method: state98 state row; hq = (bits, ef)."""
        super().__init__(model, kvb=None, pace_on=False)
        s.specs_of, s.state, s.method, s.hq = specs_of, state, method, hq
        probe = specs_of(dict(L=64), 64) if specs_of else {}
        s.seal = any(v['kind'] == 'seal' for v in probe.values()); s.sealsp = next((v for v in probe.values() if v['kind'] == 'seal'), None)
        if s.seal:
            S8._seal_quantizers(s.sealsp, s.hd)             # puts the reference repo on the path and picks the exact trellis
            from sealkv.rotation import matrices
            s.Hm, s.Hinv = matrices(s.dev, s.hd, 0); s.Qz = S8._seal_quantizers(s.sealsp, s.hd)
        else:
            s.Hm = HP.hadamard(s.hd, s.dev); s.Hinv = s.Hm.t()
        s.pw = method if method is not None and type(method).__name__ == 'PureWrite' else None
        s.capture = {} if capture else None; s.slices = []

    # ---- KV: static / chain quantization of the row's newly visible positions
    def quantize_row(s, sl, r, n):
        t = s._target(n); d0 = sl.done.get(r, 0)
        for i, sp in sl.specs[r].items():
            Ly = sl.cache.layers[i]; K, V = Ly.keys[r], Ly.values[r]
            if sp['kind'] == 'static':
                if t > d0:
                    if sp['bk'] is not None: K[:, d0:t] = S8._fqK(K[:, d0:t], sp['bk'])
                    if sp['bv'] is not None: V[:, d0:t] = S8._fqV(V[:, d0:t], sp['bv'])
            elif sp['kind'] == 'chain':
                st = S8.stage_of(n, sp['until']); cur = sl.stage[r].get(i, st)
                for x in range(cur + 1, st + 1):                  # re-quantize the stored values at every stage change
                    w = sp['ws'][x]
                    if w < 16 and d0: K[:, :d0] = S8._fqK(K[:, :d0], w); V[:, :d0] = S8._fqV(V[:, :d0], w)
                sl.stage[r][i] = st; w = sp['ws'][st]
                if t > d0 and w < 16: K[:, d0:t] = S8._fqK(K[:, d0:t], w); V[:, d0:t] = S8._fqV(V[:, d0:t], w)
            else: raise ValueError(sp['kind'])
        sl.done[r] = max(d0, t)

    # ---- SealKV: code complete blocks of all rows together (they become visible >= WIN tokens later), show them when due
    def encode(s, i, part, x):
        """x [nkv, n (multiple of 16), D] unrotated BF16 -> coded values in the rotated basis (BF16), as score98._seal_attn."""
        return s.Qz[part].encode_decode(x[None].to(torch.bfloat16))[0]

    def seal_step(s, sl, act):
        due = [r for r in act if t_seal(int(sl.lens[r])) > sl.coded[r]]
        if due:
            rows = [(r, sl.coded[r], (int(sl.lens[r]) // BL) * BL) for r in act]; rows = [x for x in rows if x[2] > x[1]]
            for i in s.att:
                Ly = sl.cache.layers[i]
                for raw, cod, part in ((Ly.rawk, Ly.codk, 'K'), (Ly.rawv, Ly.codv, 'V')):
                    pos = [torch.arange(a, b, device=s.dev) % RING for _, a, b in rows]
                    q = s.encode(i, part, torch.cat([raw[r][:, p] for (r, _, _), p in zip(rows, pos)], 1)); o = 0
                    for (r, _, _), p in zip(rows, pos): cod[r][:, p] = q[:, o:o + len(p)]; o += len(p)
            for r, _, b in rows: sl.coded[r] = b
        for r in act:
            t = t_seal(int(sl.lens[r])); a = sl.shown[r]
            if t > a:
                pos = torch.arange(a, t, device=s.dev)
                for i in s.att:
                    Ly = sl.cache.layers[i]; Ly.keys[r][:, pos] = Ly.codk[r][:, pos % RING]; Ly.values[r][:, pos] = Ly.codv[r][:, pos % RING]
                sl.shown[r] = t

    # ---- state codecs
    def pw_join(s, sl, r):
        """PureWrite: the batch-1 prefill left method.layers[l] = {O, Q: [], R: []}; row r of the slice gets that O and an empty (all-zero) queue."""
        for li, st in s.prefill_pw.items():
            d = sl.pw.get(li)
            if d is None: d = sl.pw[li] = dict(O=st['O'].new_zeros((MF,) + st['O'].shape[1:]), Q=[], R=[])
            d['O'][r] = st['O'][0]
            for p, v in d['Q']: p[r] = 0; v[r] = 0

    def hq_join(s, sl, r):
        for i in s.rec:
            for k, x in sl.cache.layers[i].recurrent_states.items():
                if not torch.is_tensor(x): continue
                res = sl.hqr.setdefault((i, k), torch.zeros(x.shape, dtype=torch.float32, device=x.device))
                r1 = torch.zeros_like(res[r:r + 1]); x[r:r + 1] = S98._hq_store(x[r:r + 1].clone(), r1, [s.hq]); res[r:r + 1] = r1

    @torch.no_grad()
    def prefill(s, ids):
        if s.pw is not None: s.pw.layers = {}
        out = super().prefill(ids)
        if s.pw is not None: s.prefill_pw = s.pw.layers; s.pw.layers = {}
        return out

    def attend(s, module, q, k, v, scaling):
        A_, Hh, _, D = q.shape; lens = s._cur_lens + 1
        qr = (q[:, :, 0].float() @ s.Hm).to(q.dtype).contiguous()
        if H.DEV_TRITON and q.is_cuda: o = H.attn_decode(qr, lens.to(torch.int32), k, v, s.nch, nkv=k.shape[1], G=Hh // k.shape[1])
        else: o = H.attn_ref(qr.cpu(), lens.cpu(), k.cpu(), v.cpu(), scaling).to(q.device)
        return (o.float() @ s.Hinv).to(q.dtype).unsqueeze(1)

    @torch.no_grad()
    def step(s, sl, toks):
        lens = sl.lens.to(s.dev)
        for i in s.att: sl.cache.layers[i].lens = lens
        if s.method is not None:                      # per-slot positions of the codec schedule (state98 does the same assignment)
            pos, nl = s.model._statequant_positions
            for li in range(nl): pos[li] = sl.lens.clone()
        if s.pw is not None: s.pw.layers = sl.pw
        s._cur_lens = lens; H._State.active = s; s.nch = max(1, (sl.cache.layers[s.att[0]].keys.shape[2] + H.CH - 1) // H.CH)
        try:
            lg = s.model(input_ids=toks.view(MF, 1).to(s.dev), position_ids=lens.view(MF, 1), past_key_values=sl.cache, use_cache=True,
                         attention_mask={'full_attention': None, 'linear_attention': None}, logits_to_keep=1).logits[:, -1].float()
        finally:
            H._State.active = None
        if s.hq is not None:
            for key, res in sl.hqr.items():
                x = sl.cache.layers[key[0]].recurrent_states[key[1]]; x.copy_(S98._hq_store(x, res, [s.hq] * MF))
        act = [r for r in range(MF) if sl.items[r] is not None]
        for r in act: sl.lens[r] += 1
        if s.seal: s.seal_step(sl, act)
        elif s.specs_of:
            for r in act: s.quantize_row(sl, r, int(sl.lens[r]))
        return lg

    def run(s, items, B, Tmax, choose, **kw):
        s.slices = []; admit_q = list(items); orig = s.prefill
        # FSlice.join needs the item being admitted (its own L for the specs): items are admitted in list order
        def pre(ids):
            it = admit_q.pop(0); assert it['ids'] is ids
            for sl in s.slices: sl.items_next = it
            return orig(ids)
        s.prefill = pre
        try: return super().run(items, B, Tmax, choose, **kw)
        finally: del s.prefill


def build(model, tok, att, label, kv_pick, state, **kw):
    """-> (engine, context manager). state: None | 'S1_PACE48' | 'S2_GGA_PW' | 'S3_GGA44' | (bits, ef) for HybridQuant."""
    specs_of = lambda it, L: kv_specs(label, kv_pick, att, L)
    hq = method = None
    if isinstance(state, (tuple, list)): hq = tuple(state) if state[0] < 16 else None
    elif state is not None: method = S98.make_method(state, model, tok)
    eng = FakeEngine(model, specs_of, state=state, method=method, hq=hq, **kw)
    if method is not None:
        import statequant as sq
        return eng, lambda: sq.apply(model, method)
    return eng, contextlib.nullcontext


def resolve(row, rows_json):
    e = None
    for f in rows_json.split(','):
        d = json.load(open(f))
        if row in d: e = d[row]
    assert e is not None, f'{row} not in {rows_json}'
    pk = e['pick']
    if row.startswith('A'): return row, pk, None, e
    lab = pk['pairing'].split('+')[0]; st = pk['state']
    if isinstance(st, dict): st = (st['bits'], st['ef'])
    return lab, pk.get('kv_pick'), st, e


def main():
    p = argparse.ArgumentParser(); p.add_argument('--row', required=True); p.add_argument('--rows-json', required=True); p.add_argument('--out', required=True)
    p.add_argument('--sel', required=True, choices=['smoke', 'all']); p.add_argument('--items', default=''); p.add_argument('--tag', default=''); p.add_argument('--name', default='')
    p.add_argument('--B', type=int, default=32); p.add_argument('--cap', type=int, default=32768); p.add_argument('--nitems', type=int, default=0); a = p.parse_args()
    assert a.sel == 'smoke' or a.cap == 32768
    import lib97, arms68 as R, mathscore as M
    from sampler import SEED_BASE, reference_warpers, inverse_cdf
    its = json.load(open(a.items or f'{lib97.E90}/results/items/items.json'))
    if a.sel == 'smoke': its = its[:(a.nitems or 2)]
    elif a.nitems: its = its[:a.nitems]
    label, kv_pick, state, entry = resolve(a.row, a.rows_json); name = a.name or a.row
    os.makedirs(a.out, exist_ok=True); fn = f'{a.out}/{name}{a.tag}.jsonl'; t00 = time.time()
    model, tok, rt, wck = lib97.load(); att = H.Engine(model).att
    eng, ctx = build(model, tok, att, label, kv_pick, state)
    impl = model.config.get_text_config()._attn_implementation
    print(f'[g98-{name}] kv {label} state {state} wcheck {wck} attn {impl} ready {time.time() - t00:.0f}s', flush=True)
    warp = reference_warpers()
    def choose(lg, it, n):
        s = lg.float().reshape(1, -1); lp = torch.log_softmax(s, -1); tv = torch.topk(s, 2, -1).values
        it['ent'].append(float(-(lp.exp() * lp).sum())); it['marg'].append(float(tv[0, 0] - tv[0, 1]))
        pr = torch.softmax(warp(None, s), -1); u = torch.rand(1, generator=it['gen'], dtype=torch.float64)
        j = int(inverse_cdf(pr, u)[0]); it['lp'].append(float(torch.log(pr[0, j].clamp_min(1e-30)))); return j
    done = {json.loads(l)['id'] for l in open(fn)} if os.path.exists(fn) else set()
    todo = [x for x in its if x['id'] not in done]
    if not todo: return
    items = [dict(ids=tok(tok.apply_chat_template([{'role': 'user', 'content': x['user']}], tokenize=False, add_generation_prompt=True, enable_thinking=True), add_special_tokens=False).input_ids,
                  cap=a.cap, key=x['idx'], x=x, stops=(M.IM_END,), ent=[], marg=[], lp=[], gen=torch.Generator().manual_seed(SEED_BASE + int(x['idx']))) for x in todo]
    Tmax = ((max(len(i['ids']) for i in items) + a.cap + 16 + 511) // 512) * 512; B = min(a.B, len(items))
    def on_done(it):
        x, g = it['x'], it['_gen']; stop = bool(g) and g[-1] == M.IM_END
        with open(fn, 'a') as f:
            f.write(json.dumps(dict(model='hybrid', engine='g98-fake-' + a.row, arm=name, path='quality-only fake', bench='math', id=x['id'], idx=x['idx'], gold=x['gold'], level=x['level'], subject=x['subject'], cap=a.cap,
                    n_tokens=len(g), gen_ids=g, hit_cap=not stop, prompt_len=len(it['ids']), margins=[round(v, 2) for v in it['marg']], lps=[round(v, 3) for v in it['lp']],
                    ents=[round(v, 3) for v in it['ent']], text=tok.decode(g, skip_special_tokens=False), B=B)) + '\n')
    tg = time.time(); torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), rt.context(), ctx(): res = eng.run(items, B, Tmax, choose, on_done=on_done, log=lambda m: print(m, f'peak {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB', flush=True))
    rec = dict(arm=name, kv=label, state=str(state), attn=impl, cap=a.cap, n=len(todo), B=B, Tmax=Tmax, calls=res['calls'], sec=time.time() - tg, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
               modeled_bytes_gib=entry.get('bytes_gib'), pick=entry.get('pick'), wcheck=wck)
    open(f'{a.out}/timing_{name}{a.tag}.jsonl', 'a').write(json.dumps(rec) + '\n')
    print(f'[g98-{name}] finished {rec["sec"]:.0f}s calls {res["calls"]} ({1e3 * rec["sec"] / max(1, res["calls"]):.1f} ms per call) peak {rec["peak_gib"]:.1f} GiB', flush=True)

if __name__ == '__main__': main()
