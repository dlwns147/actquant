"""test317.py (container, GPU, no model; k317e.sh u317 runs it; step 317 e): kern317.py / fill317.py on test300.py's set-up (its text read here, not edited), 2 layers, 6 rows
 each   test300.py's own check of 'each' rows beside FILL rows against the present path, with kern317 in the place of kern300
 all9   every head at 8 slots: the same writes, width steps (8 > 6 > 4 > 3 > 2) and a new text in a slot, once on kern300 + fill300 and once on kern317 + fill317: outputs, decode, codes, scales of all stores, ring, counters BITWISE
 mixed  periods 1, 2, 4, 9 mixed inside the pairs, at widths 8 6 4 3 2, 48 writes, against a plain torch loop of the recurrence (the twin of test300.fill with a period a head): slots lowered at 8 bit before the first write,
        width steps with slots going up and down, slots lowered alone while more writes are pending than the new period holds, a new text in a slot. All 20 (width, period) must have written
        teacher forced at the stored matrix after each fold / step, as test300.py. 'control': the reads of heads with pending writes against a twin that forgets them"""
import os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); _t = open(os.path.join(HERE, 'test300.py')).read(); _e = "if __name__ == '__main__':"
assert _t.count(_e) == 1, 'test300.py has changed'
_name = __name__; __name__ = 'test300_lib'
exec(compile(_t[:_t.index(_e)], os.path.join(HERE, 'test300.py'), 'exec'), globals())
__name__ = _name
import kern300, fill317

fill317.patch()
NEW = (fill300.init, fill300.take, fill300.convert_fill, kern300.launches)
OLD = fill317.DONE[0][:4]
SL = (8, 3, 1, 0)


def use(new):
    fill300.init, fill300.take, fill300.convert_fill, kern300.launches = NEW if new else OLD


def rig(m, rules):
    """test300.fill's set-up"""
    S, _ = prepare(m, NL, rules, False)
    cod = R.RD.CodecD(dev); wt = [[S.lay[j][k].wt.to(dev) for k in range(6)] for j in range(NL)]; ss = types.SimpleNamespace(dev=dev, lay=[S.lay[j][0] for j in range(NL)])
    base = lambda k: types.SimpleNamespace(dev=dev, lay=[S.lay[j][k] for j in range(NL)], base=types.SimpleNamespace(_pd={(j, dev): (torch.as_tensor(S.lay[j][k].bits).to(dev), wt[j][k]) for j in range(NL)}, plan=None, group=R.RP.GROUP))
    ss.base = base(0).base; S.use()
    for q, M_ in enumerate(X.M): M_.stub = base(q + 2); M_.F = {j: (torch.zeros(S.lay[j][q + 2].NA, device=dev), None) for j in range(NL)}
    X.eng = types.SimpleNamespace(state_store=ss); X.arr = np.full((6, m, 24, H), -1); X.err = np.full((6, m, 24, H), np.nan); X.kp = []; X.ev = 0; W.sw = {}
    item = lambda i, rid: dict(_gen=[], x=dict(rid=rid, meta=dict(wr=rules[i])))
    sl = types.SimpleNamespace(state=dict(S={j: S.d[j][0] for j in range(NL)}), items=[item(i, str(i)) for i in range(m)])
    return S, sl, item, cod, wt


def all9(m=6, n=40):
    """-> the two runs' every byte"""
    runs = []
    for new in (False, True):
        use(new); S, sl, item, _, _ = rig(m, ['fill'] * m); kind = torch.full((m,), 2, device=dev); got = []; X.sync_rows(sl)
        for s in range(n):
            modes(S, kind)
            if s == 25:
                sl.items[3] = item(3, 'new')
                for j in range(NL): X.at[j][3].zero_(); X.kq[j][3] = 8
                X.sync_rows(sl); modes(S, kind)
            for r in range(m):
                g = {5: {h: 4 for h in range(16)}, 12: {h: 4 for h in range(16, 32)}, 21: {h: 3 for h in range(H)}, 30: {h: 2 for h in range(16)}, 33: {h: 2 for h in range(16, 32)}}.get(s, {})
                if r == 5: g = {3: {h: 6 for h in range(16)}, 5: {h: 4 for h in range(16, 32)}, 14: {h: 4 for h in range(16)}, 21: {h: 3 for h in range(H)}, 30: {h: 2 for h in range(H)}}.get(s, {})
                if r == 3 and s > 25: g = {}
                g = {h: w for h, w in g.items() if w < WD[int(X.at[0][r, h])]}
                for w in sorted(set(g.values()), reverse=True):
                    hs = [32 * j + h for j in range(NL) for h, v in g.items() if v == w]; bad = []
                    S158.convert(X.eng, sl, r, (hs, (w, [8] * len(hs))), 100, chk=True, tally=lambda *a: None, bad=bad); assert not bad, bad
            modes(S, kind); inps = [inputs(m, 500 + s * NL + j) for j in range(NL)]; Z.on(); o = step(S, inps)
            now = {f'o{j}': o[j] for j in range(NL)}; now['Y'] = S.Y
            for j in range(NL):
                for k in range(6):
                    for q in ('codes', 'aux'): now[f'{j}.{k}.{q}'] = S.d[j][k][q]
                    now[f'{j}.{k}.cs'] = S.cs[j][k]
                for q in ('fk', 'fv', 'fvs', 'fg', 'fb', 'fn', 'ph', 'fc', 'push'): now[f'{j}.ring.{q}'] = X.F[j][q]
            got.append({q: raw(x).clone().cpu() for q, x in now.items()})
        Z.off(); folds = sum(int(X.F[j]['fc'].sum()) for j in range(NL)); runs.append((got, folds))
    use(True)
    (a, fa), (b, fb) = runs; bad = {}; tot = 0
    for s, (x, y) in enumerate(zip(a, b)):
        for q in x:
            d = int((x[q] != y[q]).sum()); tot += x[q].numel()
            if d and q not in bad: bad[q] = (s, d)
    print(f'[all9] {m} rows, {NL} layers, {n} writes, folds of single heads {fa} / {fb}: {tot} bytes, kern317 against kern300, differing: {bad or "none"}', flush=True)
    return not bad and fa == fb and fa > 0


def mixed(m=6, n=48):
    t0 = time.time(); use(True); rules = ['each', 'each'] + ['fill'] * (m - 2); S, sl, item, cod, wt = rig(m, rules); kind = torch.full((m,), 2, device=dev); rows = list(range(2, m))
    psi = [cod.psi([(j, h) for h in range(H)], dev) for j in range(NL)]; UT = BN.S.ut[0]; UT = UT[0] if UT.dim() == 4 else UT; U = UT[..., :8].float()
    P_ = lambda: S158.stores(sl.state['S'])
    rel = lambda a, b: ((a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1e-20)).tolist(); bf = lambda x: x.to(torch.bfloat16).float()
    adv = lambda M_, k, v, a, be: a[:, None, None] * (M_ - (be[:, None] * k)[:, :, None] * torch.einsum('hk,hkv->hv', k, M_)[:, None]) + (be[:, None] * k)[:, :, None] * v[:, None]
    stored = lambda r, j: S158.own_mat(P_(), r, j, int(d170.TT[r]) - 1)
    E = dict(read=[], ctl=[], write=[], elem=[], step=[], total=[]); fail = []; cnt = {}; slots = {}; M = {}; pht = {}; H_ = {(r, j): [] for r in rows for j in range(NL)}
    seen = set(); N = dict(folds=0, width=0, up=0, only=0, late=0)

    def reset(r):
        for j in range(NL): cnt[r, j] = torch.zeros(H, dtype=torch.long, device=dev); slots[r, j] = torch.full((H,), 8, dtype=torch.long, device=dev); H_[r, j] = []; pht[r, j] = torch.full((H,), int(d170.TT[r]) - 1, device=dev)

    def total(r, j):
        T = M[r, j]
        for age in range(int(cnt[r, j].max()), 0, -1):
            k, v, a, be = H_[r, j][-age]; on = (cnt[r, j] >= age)[:, None, None]; T = torch.where(on, adv(T, k, v, a, be), T)
        return T

    def steps(r, s, w0, q0):
        """{head: (width, slots)} of row r before write s; w0, q0 = the heads' present ones"""
        g = {}
        if s == 0: g = {h: (8, SL[(h + r) % 4]) for h in range(H) if SL[(h + r) % 4] != 8}
        for i, (at_, w) in enumerate(zip((7, 13, 21, 29) if r == 5 else (10, 18, 26, 34), (6, 4, 3, 2))):
            for h in range(H):
                if s == at_ + 2 * (h // 16) and w < w0[h]: g[h] = (w, SL[(h + h // 4 + r + i) % 4])
        if s in (4, 15, 23, 31, 41, 44):
            for h in range(H):
                if h % 3 == s % 3 and h not in g and q0[h]: g[h] = (w0[h], SL[SL.index(q0[h]) + 1])
        return g

    for r in rows: reset(r)
    X.sync_rows(sl)
    for s in range(n):
        modes(S, kind)
        if s == 25:
            sl.items[3] = item(3, 'new')
            for j in range(NL): X.at[j][3].zero_(); X.kq[j][3] = 8
            X.sync_rows(sl); reset(3); modes(S, kind)
        if s in (0, 25):
            for r in rows if s == 0 else (3,):
                for j in range(NL): M[r, j] = stored(r, j)
        for r in rows:
            if r == 3 and s > 25: continue
            w0 = [WD[int(x)] for x in X.at[0][r]]; q0 = slots[r, 0].tolist(); g = steps(r, s, w0, q0)      # the two layers alike
            for w in sorted({v[0] for v in g.values()}, reverse=True):
                hh = [h for h, v in g.items() if v[0] == w]; hs = [32 * j + h for j in range(NL) for h in hh]; Kn = [g[h][1] for j in range(NL) for h in hh]; want = {}
                for j in range(NL):
                    mv = torch.tensor([h for h in hh if w < w0[h]], dtype=torch.long, device=dev); kp = torch.tensor([h for h in hh if w == w0[h]], dtype=torch.long, device=dev); T = total(r, j); te = pht[r, j] + (cnt[r, j] > 0)
                    enc = cod.q(T[mv], torch.full((len(mv),), w, device=dev), wt[j][2 + X.wid.index(w)][mv], te[mv], psi[j][mv])[0] if len(mv) else None
                    want[j] = (mv, kp, enc, te, stored(r, j)[kp], cnt[r, j][kp].clone())
                bad = []; S158.convert(X.eng, sl, r, (hs, (w, Kn)), 100, chk=True, tally=lambda *a: None, bad=bad); fail.extend(bad)
                for j in range(NL):
                    mv, kp, enc, te, was, held = want[j]; O = stored(r, j); new = torch.tensor([g[h][1] for h in hh], device=dev); ix = torch.tensor(hh, device=dev)
                    N['up'] += int((new > slots[r, j][ix]).sum()); slots[r, j][ix] = new
                    if len(mv): pht[r, j][mv] = te[mv]; cnt[r, j][mv] = 0; E['step'] += rel(O[mv], enc); M[r, j] = torch.where(torch.zeros(H, dtype=torch.bool, device=dev).index_fill_(0, mv, True)[:, None, None], O, M[r, j]); N['width'] += len(mv)
                    if len(kp):
                        N['only'] += len(kp); N['late'] += int((held > slots[r, j][kp]).sum())
                        if not torch.equal(O[kp], was) or not torch.equal(X.F[j]['fn'][r][kp].long(), held): fail.append(('a slots-only step moved codes or pending writes', s, r, j))
                    if not torch.equal(X.F[j]['pn'][r].long(), slots[r, j] + 1) or not torch.equal(X.kq[j][r].long(), slots[r, j]): fail.append(('period, or K, after a step', s, r, j))
        modes(S, kind); inps = [inputs(m, 500 + s * NL + j) for j in range(NL)]; tt = d170.TT.clone(); Z.on(); o = step(S, inps)
        for j in range(NL):
            q_, k_, v_, g_, be_ = inps[j]; hk = lambda x: R.RP.l2n(x.float().view(m, Hk, 128)).repeat_interleave(H // Hk, 1); q = hk(q_) * 128 ** -.5; k = hk(k_); v = v_.float().view(m, H, 128); a = g_.float().view(m, H).exp(); be = be_.float().view(m, H)
            for r in rows:
                T = total(r, j); F_ = adv(T, k[r], v[r], a[r], be[r]); got = o[j][r].float(); (s < 3 and any(1 for x in rel(got, bf(torch.einsum('hk,hkv->hv', q[r], F_))) if x > 1e-3) and print('DBG read', s, r, j, [(h, int(slots[r,j][h]), int(cnt[r,j][h]), round(x, 4)) for h, x in enumerate(rel(got, bf(torch.einsum('hk,hkv->hv', q[r], F_)))) if x > 1e-3], flush=True)); E['read'] += rel(got, bf(torch.einsum('hk,hkv->hv', q[r], F_)))
                on = cnt[r, j] > 0
                if bool(on.any()): E['ctl'] += rel(got[on], bf(torch.einsum('hk,hkv->hv', q[r], adv(M[r, j], k[r], v[r], a[r], be[r])))[on])
                f = cnt[r, j] >= slots[r, j]
                seen |= {(WD[int(x)], int(y) + 1) for x, y in zip(X.at[j][r], slots[r, j])}
                H_[r, j].append((k[r], R.fp8(v[r], True), a[r], be[r])); H_[r, j] = H_[r, j][-9:]
                pht[r, j] = pht[r, j] + f; cnt[r, j] = torch.where(f, 0, cnt[r, j] + 1)
                O = S158.own_mat(P_(), r, j, int(tt[r]))
                if not torch.equal(X.F[j]['fn'][r].long(), cnt[r, j]) or bool((X.F[j]['push'][r] != 0).any()): fail.append(('count, or a key not put into the ring', s, r, j))
                if bool(f.any()):
                    bits = torch.tensor([WD[int(x)] for x in X.at[j][r]], device=dev); w_ = torch.stack([wt[j][int(x)][h] for h, x in enumerate(X.at[j][r])]); ix = f.nonzero()[:, 0]
                    ref = R.encode(cod, F_[ix], F_[ix], k[r][ix], a[r][ix], be[r][ix], bits[ix], w_[ix], pht[r, j][ix], psi[j][ix], torch.zeros(len(ix), 3, device=dev), U[ix])[0]      # as test300: the new codes' phase (pht already counts this fold)
                    E['write'] += rel(O[ix], ref); E['elem'] += ((O[ix] - ref).abs() > 1e-3 * F_[ix].abs().amax((1, 2))[:, None, None]).float().mean((1, 2)).tolist(); N['folds'] += len(ix)
                if j == NL - 1 and not torch.equal(S.Y[r], M[r, j]): fail.append(('the kernel\'s decode (Y) is not the torch decode of the stored codes', s, r, int((S.Y[r] != M[r, j]).sum())))
                M[r, j] = torch.where(f[:, None, None], O, M[r, j])
                if not torch.equal(M[r, j], O): (fail.append(('the stored matrix of a head moved without a fold', s, r, j)), len(fail) < 40 and print('DBG moved', s, r, j, [(h, WD[int(X.at[j][r,h])], int(slots[r,j][h]), int(cnt[r,j][h]), bool(f[h]), round(float((M[r,j][h]-O[h]).norm()/O[h].norm()), 6), bool(torch.isfinite(O[h]).all())) for h in range(H) if not torch.equal(M[r,j][h], O[h])], flush=True))
                if not (bool(torch.isfinite(O).all()) and bool(torch.isfinite(got).all())): fail.append(('not finite', s, r, j))
        for r in rows:
            for j in range(NL): E['total'] += rel(fill300.pending(M[r, j], j, r, torch.arange(H, device=dev), X.F[j]['fn'][r].long()), total(r, j))
    Z.off(); Qn = lambda x: 'median %.2g, 99 %% %.2g, largest %.2g' % tuple(np.quantile(np.array(x), (.5, .99, 1)))
    for k_, what in (('read', 'output of the write against plain torch'), ('total', 'stored total = matrix + pending, every write'), ('write', 'matrix after a fold, kernel - reference codec'), ('elem', 'share of its values on another level'), ('step', 'matrix after a width step, convert - reference')):
        print(f'[mixed] {what}: {Qn(E[k_])} ({len(E[k_])} heads)', flush=True)
    c, w = np.median(E['ctl']), np.median(E['read']); print(f'[mixed] control, reads against a twin that forgets the pending writes: median {c:.3g} (against the right one {w:.3g})')
    miss = sorted({(a_, b_ + 1) for a_ in (8, 6, 4, 3, 2) for b_ in SL} - seen)
    ok = not fail and not miss and min(N.values()) > 0 and np.quantile(E['read'], .99) < 1e-3 and np.quantile(E['total'], .99) < 1e-3 and np.quantile(E['elem'], .5) <= 2e-3 and np.mean(E['elem']) <= 1e-2 and max(E['step']) < 1e-3 and c > 10 * max(w, 1e-6)
    print(f'[mixed] {len(rows)} rows, {NL} layers, {n} writes: folds of single heads {N["folds"]}, width steps of heads {N["width"]}, slots-only steps {N["only"]} (with more pending than the new period holds {N["late"]}), heads whose slots went up {N["up"]}; (width, period) that never wrote: {miss or "none"}; failures {fail[:5]} ({time.time() - t0:.0f} s)', flush=True)
    return ok


KEEP = []
_rig = rig


def tensors(o, seen, out, name='', depth=0):
    """every GPU tensor reachable from a rig, once a storage"""
    if depth > 7: return
    if torch.is_tensor(o):
        if o.is_cuda and o.untyped_storage().data_ptr() not in seen: seen.add(o.untyped_storage().data_ptr()); out.append((name, o))
        return
    if isinstance(o, dict): it = o.items()
    elif isinstance(o, (list, tuple)): it = enumerate(o)
    elif isinstance(o, types.SimpleNamespace) or type(o).__module__.startswith('test300') or type(o).__name__ in ('S', 'Side', 'Store'): it = vars(o).items()
    else: return
    for k, v in it: tensors(v, seen, out, f'{name}.{k}', depth + 1)


def rig_keep(m, rules):
    o = _rig(m, rules); KEEP.append((o[0], o[1], X.F, X.at, X.kq, X.M)); return o


if __name__ == '__main__':
    """STRESS: all9 then mixed, N times; the encoder's every call is kept until the next conversion, so when a check fails the same input is encoded again: does it repeat, and which of the calls was wrong?"""
    print('STRESS', torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).uuid, flush=True)
    _S = fill300.S; enc0 = _S.encode; LOG = []

    def enc(*a):
        o = enc0(*a); LOG.append(([x.clone() if torch.is_tensor(x) else x for x in a], [x.clone() for x in o])); del LOG[:-4]; return o

    _S.encode = enc; conv0 = S158.convert

    def conv(*a, **k):
        bad = k.get('bad'); n = len(bad) if bad is not None else 0; o = conv0(*a, **k)
        if bad is not None and len(bad) > n:
            print('BAD', bad[n:], flush=True); torch.cuda.synchronize()
            for q, (x, y) in enumerate(LOG):
                r = [enc0(*x) for _ in range(3)]
                print('  call', q, 'layer', x[2], 'phase', x[3], 'values off a repeat:', [[int((raw(u) != raw(v)).sum()) for u, v in zip(z, y)] for z in r], 'input finite', bool(torch.isfinite(x[1]).all()), flush=True)
        return o

    S158.convert = conv; gate(False); Z.on(); Z.off(); c = [0, 0]
    import pre126 as PR
    fix = os.environ.get('FIX317') == '1'; plan0 = PR._plan; owner = {}; stale = [0, 0]

    def plan(L, dev_):      # the cache goes by id(L): an address given again to a NEW layout after the old one was freed brings the old layout's index tensors
        k = (id(L), str(dev_)); w = owner.get(k); same = w is not None and w() is L
        if w is not None and not same:
            stale[0] += 1
            hit = [q for q in PR._PL if (q[0] if isinstance(q, tuple) else q) == id(L)]
            if hit:
                old = {b: [t.clone() if torch.is_tensor(t) else t for t in v] for b, v in PR._PL[hit[0]].items()} if isinstance(PR._PL[hit[0]], dict) else None; kept = {q: PR._PL.pop(q) for q in hit}; new = plan0(L, dev_)
                eq = old is not None and set(old) == set(new) and all((torch.equal(x, y) if x.shape == y.shape else False) if torch.is_tensor(x) else x == y for b in old for x, y in zip(old[b], new[b])); stale[1] += not eq
                if not eq: print('STALE index tensors of another layout at', hex(id(L)), '-> put right' if fix else '-> left as the cache gives them', flush=True)
                if not fix: PR._PL.update(kept)
        owner[k] = weakref.ref(L); return plan0(L, dev_)

    import weakref; n_ = 0
    for m_ in list(sys.modules.values()):
        for q, f in list(getattr(m_, '__dict__', {}).items()):
            if f is plan0 and not (m_.__name__ == '__main__'): setattr(m_, q, plan); n_ += 1
    for q, f in list(globals().items()):
        if f is plan0 and q != 'plan0': globals()[q] = plan; n_ += 1
    print('FIX', fix, 'places of _plan patched', n_, flush=True)
    for i in range(int(os.environ.get('N317', '8'))):
        use(True); a = all9(); use(True); b = mixed(); c[0] += 1; c[1] += not (a and b); print('ROUND', i, 'all9', a, 'mixed', b, 'addresses given again', stale, flush=True)
    print('RESULT stress: rounds', c[0], 'failed', c[1], flush=True)
