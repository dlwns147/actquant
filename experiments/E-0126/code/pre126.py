"""E-0126 p7 step 1: refill cost. Measured (p7 t1-t3, K2S5, ~100-token prompts): one-item prefill 100 ms forward (launch bound) + 100 ms join,
of which 98 % = state98f/engine98y FastStore.join: ~736 per-head python iterations (pack_codes ...).
 E126_VJ=1  vectorised FastStore.join: per layer one gather + one pack_codes + one index_put per width class (integer ops: bitwise equal; oracle E126_PRETEST=1).
 E126_BP=1  batched refill prefill: free rows are admitted in groups (>= E126_BPN free rows or the pool tail), prompts LEFT-padded to one forward
            (attention_mask + position_ids; GDN layers zero the padded positions), each item's cache / state rows then joined one by one from batch slices.
 E126_PRETEST=1  oracle (replaces the bench): first 32 items single vs batched prefill: logits max-abs diff / argmax agreement, joined state bytes
            (codes / aux) differing, and VJ vs original join on identical inputs (bitwise). Result -> $A126/p7/pretest.json.
Import after engine98y / kvh126 / pack126 (arms126.add())."""
import os, time, json, copy, types
import torch
import sched98t
import state98f as SF
import packed98 as P
import engine98f as EF
VJ = os.environ.get('E126_VJ', '1') == '1'; BP = os.environ.get('E126_BP', '1') == '1'; BPN = int(os.environ.get('E126_BPN', '8')); BPMAX = int(os.environ.get('E126_BPMAX', '16'))
PRETEST = os.environ.get('E126_PRETEST', '0') == '1'
_o = SF.FastStore.join
_PL = {}


def _plan(L, dev):
    k = id(L)
    if k not in _PL:
        g = {}
        for h, (b, co, ao, nb, na) in enumerate(L.heads): g.setdefault(b, []).append((h, co, ao, nb, na))
        pl = {}
        for b, v in g.items():
            nb, na = v[0][3], v[0][4]; assert all(x[3] == nb and x[4] == na for x in v)
            hs = torch.tensor([x[0] for x in v], device=dev); co = torch.tensor([x[1] for x in v], device=dev); ao = torch.tensor([x[2] for x in v], device=dev)
            pl[b] = (hs, (co[:, None] + torch.arange(nb, device=dev)[None]) if nb else None, ao[:, None] + torch.arange(na, device=dev)[None])
        _PL[k] = pl
    return _PL[k]


def vjoin(s, sl, r, c1):
    """FastStore.join (engine98y version, widths 2..16 + 32), one class at a time. Same values as the per-head loop."""
    if s.fast_kind != 'S2_GGA_PW': return _o(s, sl, r, c1)
    st = sl.state
    for j, i in enumerate(s.eng_rec):
        rs = c1.layers[i].recurrent_states; key = next(iter(rs)); d = st['S'][j]
        li = s.li_of[j]; assert li == j
        x = s.prefill_pw[li]['O']; _, z, r_full, c, bits = s.pre_codes[li]; L = s.lay[j]
        cr = d['codes'][r]; ar = d['aux'][r]
        for b, (hs, cidx, aidx) in _plan(L, x.device).items():
            n = hs.numel()
            if b == 32: ar[aidx] = x[0, hs].float().contiguous().view(torch.float16).reshape(n, -1); continue
            if b == 16: ar[aidx] = x[0, hs].half().reshape(n, -1); continue
            zz = z[0, hs]; off = (zz + 3) / 2 if b == 2 else zz + (2 ** (b - 1) - 1)
            cr[cidx] = P.pack_codes(off, b).reshape(n, -1)
            rr = r_full[0, hs][:, :, ::32] if b == 2 else r_full[0, hs][:, :, :1]
            ar[aidx] = torch.cat([rr.half().reshape(n, -1), c[0, hs].half().reshape(n, -1)], 1)
        for nme in ('qp', 'qps', 'qv', 'qvs'): d[nme][r] = 0
        rs[key] = None


if VJ: SF.FastStore.join = vjoin


# ---------------------------------------------------------------- batched prefill
@torch.no_grad()
def prefill_batch(s, idl):
    """-> (c1 batch cache, logits [n, V] fp32, (L_i), Lmax). Left padding; same wrappers as packed98.EngineArena.prefill."""
    import arms as A, hyb93b as H
    n = len(idl); Lm = max(len(i) for i in idl); dev = s.dev
    x = torch.full((n, Lm), s.pad_id, dtype=torch.long); m = torch.zeros((n, Lm), dtype=torch.long)
    for b, ids in enumerate(idl): x[b, Lm - len(ids):] = torch.tensor(ids); m[b, Lm - len(ids):] = 1
    x, m = x.to(dev), m.to(dev); pos = (m.cumsum(1) - 1).clamp(min=0)
    if s.state_store: s.state_store.begin_prefill()
    c1 = A.make_cache(s.model); H._State.active = None
    out = s.model(input_ids=x, attention_mask=m, position_ids=pos, past_key_values=c1, use_cache=True, logits_to_keep=1)
    if s.state_store: s.state_store.end_prefill()
    return c1, out.logits[:, -1].float(), [len(i) for i in idl], Lm


def row_view(s, c1, b, L, Lm):
    """batch-1 stand-in for row b of a batched prefill cache (what sl.join reads); also points the state store's prefill tensors at row b."""
    lay = {}
    for i in s.att:
        ly = types.SimpleNamespace(); ly.keys = c1.layers[i].keys[b:b + 1, :, Lm - L:]; ly.values = c1.layers[i].values[b:b + 1, :, Lm - L:]; lay[i] = ly
    for i in s.rec:
        src = c1.layers[i]; ly = copy.copy(src)
        for nme in ('conv_states', 'recurrent_states'):
            setattr(ly, nme, {k: (v[b:b + 1] if torch.is_tensor(v) else v) for k, v in getattr(src, nme).items()})
        lay[i] = ly
    return types.SimpleNamespace(layers=lay)


def point_state(s, bf, n):
    st = s.state_store
    if st is None or bf is None: return
    st.prefill_pw = {li: dict(v, O=v['O'][bf:bf + 1]) for li, v in st._pw_b.items()}
    st.pre_codes = {li: tuple(t[bf:bf + 1] if (k in (1, 2, 3) and torch.is_tensor(t)) else t for k, t in enumerate(v)) for li, v in st._pre_b.items()}


def run_bp(s, items, B, Tmax, choose_batch, on_done=None, log=None, window=0.0, log_every=30.0):
    """sched98t.run with batched refill: free rows are admitted together (>= BPN free rows, or the pool is short / nothing is live)."""
    MF = EF.MF; assert B <= MF, (B, MF)
    sl = s.slice_cls(s, Tmax); q = list(items); nxt = {}; t0 = time.time(); steps = 0; ntok = 0; npre = 0; tpre = 0.0
    hist = {}; lastlog = t0; lasttok = 0; trace = []; nb_ = [0]

    def fin(r):
        it = sl.items[r]; sl.items[r] = None; sl.lens[r] = 0; sl.done.pop(r, None); nxt.pop(r, None); sl.set_meta(r)
        if on_done: on_done(it)

    def admit_group(rows):
        nonlocal ntok, npre, tpre
        its = [q.pop(0) for _ in rows]; ta = time.time()
        c1, lg, Ls, Lm = prefill_batch(s, [it['ids'] for it in its])
        st = s.state_store
        if st is not None: st._pw_b = dict(st.prefill_pw); st._pre_b = dict(st.pre_codes)
        for b, (r, it) in enumerate(zip(rows, its)):
            point_state(s, b, len(rows)); sl.join(r, row_view(s, c1, b, Ls[b], Lm), Ls[b])
            it['_gen'] = []; sl.items[r] = it; sl.set_meta(r)
        toks = choose_batch(lg, [(it, 0) for it in its])
        for r, it, tok in zip(rows, its, toks):
            it['_gen'].append(tok); nxt[r] = tok; ntok += 1
        del c1
        for r in rows:
            it = sl.items[r]
            if len(it['_gen']) >= it['cap'] or it['_gen'][-1] in it.get('stops', ()): fin(r)
        tpre += time.time() - ta; npre += len(rows); nb_[0] += 1

    def fill():
        while q:
            fr = [r for r in range(B) if sl.items[r] is None]
            nlive = B - len(fr)
            if not fr or not (len(fr) >= BPN or len(q) <= len(fr) or nlive == 0): return
            admit_group(fr[:min(BPMAX, len(q))])
    fill()
    stopped = False
    while any(it is not None for it in sl.items):
        if window and time.time() - t0 >= window: stopped = True; break
        live = [r for r in range(MF) if sl.items[r] is not None]
        if s.tier_ok and not q:
            m = s.tier_of(len(live)); hi = [r for r in live if r >= m]
            if hi:
                free = [r for r in range(m) if sl.items[r] is None]
                for r, r2 in zip(hi, free):
                    tok = nxt.pop(r); s._move(sl, r, sl, r2); nxt[r2] = tok
                live = [r for r in range(MF) if sl.items[r] is not None]
        m = s.tier_of(max(live) + 1)
        toks = torch.full((m,), s.pad_id, dtype=torch.long)
        toks[live] = torch.tensor([nxt[r] for r in live], dtype=torch.long)
        lg = s.step(sl, toks, m); steps += 1; hist[len(live)] = hist.get(len(live), 0) + 1
        tk = choose_batch(lg, [(sl.items[r], len(sl.items[r]['_gen'])) if sl.items[r] is not None else None for r in range(m)])
        for r in live:
            it = sl.items[r]; tok = tk[r]
            it['_gen'].append(tok); nxt[r] = tok; ntok += 1
            if len(it['_gen']) >= it['cap'] or tok in it.get('stops', ()): fin(r)
        fill()
        now = time.time()
        if now - lastlog >= log_every:
            rate = (ntok - lasttok) / (now - lastlog); trace.append((round(now - t0, 1), len(live), round(rate)))
            if log: log(f'[e98t] {now - t0:.0f}s calls {steps} live {len(live)} pool {len(q)} tok {ntok} rate {rate:.0f} tok/s prefill {npre} ({tpre:.0f}s, {nb_[0]} groups) tiers {s.tstats}')
            lastlog, lasttok = now, ntok
    wall = time.time() - t0
    s._cur_slice = None
    if s.state_store is not None: s.state_store.cur = None
    return dict(calls=steps, wall=wall, tok=ntok, tok_per_s=ntok / wall, stopped_by_window=stopped, prefill_n=npre, prefill_s=tpre, prefill_groups=nb_[0],
                moves=s.stats['moves'], tiers=dict(s.tstats), live_hist=hist, trace=trace,
                unfinished=sum(1 for it in sl.items if it is not None), pool_left=len(q))


# ---------------------------------------------------------------- oracle
def pretest(s, items, B, Tmax, choose_batch, **kw):
    out = {}; sl = s.slice_cls(s, Tmax); n = int(os.environ.get("E126_PRETN", "32")); its = items[:n]; st = s.state_store
    t = time.time(); ref = []
    for k, it in enumerate(its):
        c1, lg = s.prefill(it['ids']); ref.append(lg.clone())
        sl.join(k, c1, len(it['ids'])); del c1
    torch.cuda.synchronize(); out['single_s'] = time.time() - t
    # batched
    t = time.time(); got = []
    for g in range(0, n, 16):
        sub = its[g:g + 16]
        c1, lg, Ls, Lm = prefill_batch(s, [i['ids'] for i in sub])
        if st is not None: st._pw_b = dict(st.prefill_pw); st._pre_b = dict(st.pre_codes)
        for b in range(len(sub)):
            point_state(s, b, len(sub)); sl.join(n + g + b, row_view(s, c1, b, Ls[b], Lm), Ls[b]); got.append(lg[b].clone())
        del c1
    torch.cuda.synchronize(); out['batch_s'] = time.time() - t
    d = [float((a - b).abs().max()) for a, b in zip(ref, got)]
    out['logit_maxabs'] = dict(mean=sum(d) / n, max=max(d)); out['argmax_agree'] = sum(int(a.argmax() == b.argmax()) for a, b in zip(ref, got)) / n
    out['logit_scale'] = float(torch.stack(ref).abs().max())
    if st is not None and hasattr(st, 'slices'):
        S = sl.state['S']; tot = dif = ta = da = 0
        for j, dd in S.items():
            for nme, cnt in (('codes', 'c'), ('aux', 'a')):
                a, b = dd[nme][:n], dd[nme][n:2 * n]
                df = (a != b).sum().item()
                if cnt == 'c': tot += a.numel(); dif += df
                else: ta += a.numel(); da += df
        out['state_codes_differing'] = [dif, tot]; out['state_aux_differing'] = [da, ta]
    out['row_len_ok'] = [int(sl.lens[k]) == int(sl.lens[n + k]) for k in range(n)].count(True)
    out['kv_done_equal'] = [int(sl.done.get(k, -1)) == int(sl.done.get(n + k, -2)) for k in range(n)].count(True)
    # VJ vs original join on identical inputs (only when the state store has the fast layout)
    if st is not None and getattr(st, 'fast_kind', '') == 'S2_GGA_PW':
        for k in range(4):
            it = its[k]; c1, lg = s.prefill(it['ids'])
            _o_engine(st, sl, 400 + k, c1)
            # re-run prefill for a second identical cache (join frees recurrent_states)
            c1b, _ = s.prefill(it['ids']); vjoin(st, sl, 440 + k, c1b)
            out.setdefault('vj_bitwise', []).append(all(bool((dd['codes'][400 + k] == dd['codes'][440 + k]).all() and (dd['aux'][400 + k] == dd['aux'][440 + k]).all()) for dd in sl.state['S'].values()))
    os.makedirs(os.environ['A126'] + '/p7', exist_ok=True); json.dump(out, open(os.environ['A126'] + '/p7/pretest.json', 'w'), indent=1)
    print('[e98t] pretest ' + json.dumps(out), flush=True)
    raise SystemExit(0)


_o_engine = _o
_run = sched98t.run


def run(s, items, B, Tmax, choose_batch, **kw):
    if PRETEST: return pretest(s, items, B, Tmax, choose_batch, **kw)
    if BP: return run_bp(s, items, B, Tmax, choose_batch, **kw)
    return _run(s, items, B, Tmax, choose_batch, **kw)


sched98t.run = run
