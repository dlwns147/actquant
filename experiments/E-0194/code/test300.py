"""test300.py (container, GPU, no model; k300.sh s300 runs it; step 300): kern300.py / fuse300.py / fill300.py on the stores and inputs of gpu183.py, by test207.py's set-up (both texts read here, not edited), 2 layers
 each  rows of the deployed rule in a batch with FILL rows against the present path (no FILL row: fuse207 itself) on the same stores and inputs: outputs, codes, scales, queues of the 'each' rows, every byte equal
 fill  FILL rows against a plain torch twin of meas299b.py's class Plan (q = 1): total = exact recurrence of (stored matrix + pending writes), the newest v rounded to FP8, the 9th write folded by ONE encode. The encode is
       the engine's own reference codec (ref207.encode: fit, dither, RSR 32, correction zero) and the dither phase is the switch of fill300.PHASE, both run. meas299b.py itself prices with price293's codec, which needs the model; the recurrence is the same
       widths go down by state207.convert (patched by fill300): 8 > 4 > 3 > 2 (and 6 for one row) at given writes, halves of the heads apart, so counts differ; a slot takes a new text half way
       teacher forced AT THE STORED MATRIX: after each fold / step the twin takes the engine's codes, because a level turned by FP32 order sends two closed loops apart by the codec's noise (test285.py). Read before that
       'control': the same reads against a twin that forgets the pending writes must fail
       between folds the codes and scales of a head must not move; nothing may be NaN or inf
 speed one layer at 50 rows in a CUDA graph, all rows of one rule, heads spread over the widths: ms a step x 24 of the state's write, each against fill"""
import os, sys, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); _t = open(os.path.join(HERE, 'test207.py')).read(); _a, _b = "_f=os.path.join(HERE,'gpu183.py')", "def mix(m,n):"
assert _t.count(_a) == 1 and _t.count(_b) == 1; _t = _t[_t.index(_a):_t.index(_b)]
assert _t.count('fuse207 as Z') == 1, 'test207.py has changed'; _t = _t.replace('fuse207 as Z', 'fuse300 as Z')
import torch, numpy as np
exec(compile(_t, os.path.join(HERE, 'test207.py'), 'exec'), globals())
import fill300
X = S158.X
fill300.on(S158, [dict(meta=dict(wr='fill')), dict(meta=dict(wr='each'))])
QNAMES = ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs'); NL = 2; EACH = (0, 1); WD = [8, 0, 6, 4, 3, 2]


def prepare(m, nl, rules, spread):
    """two equal sides and the module state of a run; rules = rule of every row; spread = heads over the stores at random"""
    gate(False); A, B = setup(m, nl); XL.m[:] = 0; X.wid = [6, 4, 3, 2]; X.use = [np.ones((24, H), bool) for _ in range(4)]; X.xl = [np.zeros((24, H), np.float32) for _ in range(4)]; XL.X = np.zeros_like(XL.X); XL.F.clear()
    S158.__dict__.pop('step183', None); Z.drivers(); X.any_fill = True; fill300.init(m, nl, dev)
    if spread:
        r = np.random.RandomState(9)
        for j in range(nl): X.at[j].copy_(torch.tensor(r.choice([0, 2, 3, 4, 5], (m, H)).astype(np.int8)))
    for i in range(m): X.rid[i] = str(i); fill300.take(i, rules[i])
    return A, B


def step(S, inps):
    S.use(); o = []
    for j in range(S.nl): o.append(one(S, S158.step183, inps[j], 1, j).view(S.SS.shape[0], H, 128).clone())
    return o


def each(m, n):
    rules = ['each', 'each'] + ['fill'] * (m - 2); A, B = prepare(m, NL, rules, True); kind = torch.full((m,), 2, device=dev); bad = {}; tot = 0; i = torch.tensor(EACH, device=dev)
    for s in range(n):
        inps = [inputs(m, 100 + s * NL + j) for j in range(NL)]
        for S in (A, B): modes(S, kind)
        Z.on(); X.any_fill = False; oa = step(A, inps); d170.TT.sub_(1); X.any_fill = True; ob = step(B, inps)
        for j in range(NL):
            pairs = [('o', oa[j][i], ob[j][i]), ('Y', A.Y[i], B.Y[i])] if j == NL - 1 else [('o', oa[j][i], ob[j][i])]
            for k in range(6):
                for q in QNAMES:
                    a, b = A.d[j][k][q], B.d[j][k][q]
                    if q in ('codes', 'aux'): pairs.append((f'{k}.{q}', a[i], b[i]))
                    else: h = (X.at[j][i] == k); pairs.append((f'{k}.{q}', a.view(m, 8, H, -1)[i].transpose(1, 2)[h], b.view(m, 8, H, -1)[i].transpose(1, 2)[h]))
                pairs.append((f'{k}.CS', A.cs[j][k][i], B.cs[j][k][i]))
            for q, a, b in pairs:
                x = int((raw(a) != raw(b)).sum()); tot += raw(a).numel()
                if x and q not in bad: bad[q] = (s, j, x)
    Z.off(); print(f'[each] {len(EACH)} rows of the deployed rule beside {m - len(EACH)} FILL rows, {NL} layers, {n} writes: {tot} bytes against the present path, differing: {bad or "none"}', flush=True); return not bad


def fill(m, n):
    t0 = time.time(); rules = ['each', 'each'] + ['fill'] * (m - 2); A, _ = prepare(m, NL, rules, False); S = A; kind = torch.full((m,), 2, device=dev); rows = list(range(2, m))
    cod = R.RD.CodecD(dev); psi = [cod.psi([(j, h) for h in range(H)], dev) for j in range(NL)]; UT = BN.S.ut[0]; UT = UT[0] if UT.dim() == 4 else UT; U = UT[..., :8].float()
    wt = [[S.lay[j][k].wt.to(dev) for k in range(6)] for j in range(NL)]; ss = types.SimpleNamespace(dev=dev, lay=[S.lay[j][0] for j in range(NL)])
    base = lambda k: types.SimpleNamespace(dev=dev, lay=[S.lay[j][k] for j in range(NL)], base=types.SimpleNamespace(_pd={(j, dev): (torch.as_tensor(S.lay[j][k].bits).to(dev), wt[j][k]) for j in range(NL)}, plan=None, group=R.RP.GROUP))
    ss.base = base(0).base
    S.use()      # Side.use() is what puts this side's middle stores into X.M: the stubs must go on those objects (as test207.mix does), and the stores read before the first write must be this side's
    for q, M_ in enumerate(X.M): M_.stub = base(q + 2); M_.F = {j: (torch.zeros(S.lay[j][q + 2].NA, device=dev), None) for j in range(NL)}
    X.eng = types.SimpleNamespace(state_store=ss); X.arr = np.full((6, m, 24, H), -1); X.err = np.full((6, m, 24, H), np.nan); X.kp = []; X.ev = 0; W.sw = {}
    item = lambda i, rid: dict(_gen=[], x=dict(rid=rid, meta=dict(wr=rules[i])))
    sl = types.SimpleNamespace(state=dict(S={j: S.d[j][0] for j in range(NL)}), items=[item(i, str(i)) for i in range(m)]); P_ = lambda: S158.stores(sl.state['S'])
    rel = lambda a, b: ((a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1e-20)).tolist(); bf = lambda x: x.to(torch.bfloat16).float()
    adv = lambda M_, k, v, a, be: a[:, None, None] * (M_ - (be[:, None] * k)[:, :, None] * torch.einsum('hk,hkv->hv', k, M_)[:, None]) + (be[:, None] * k)[:, :, None] * v[:, None]
    stored = lambda r, j: S158.own_mat(P_(), r, j, int(d170.TT[r]) - 1)
    codes = lambda r, j: torch.cat([torch.cat([raw(S.d[j][k]['codes'][r]), raw(S.d[j][k]['aux'][r])]) for k in range(6)])
    E = dict(read=[], ctl=[], write=[], elem=[], step=[], total=[], slot=[]); fail = []; cnt = {}; M = {}; pht = {}; own = fill300.PHASE == 'write'; H_ = {(r, j): [] for r in rows for j in range(NL)}; folds = cuts = moved = 0      # pht: the twin's kept phase of 'fold' mode
    def reset(r):
        for j in range(NL): cnt[r, j] = torch.zeros(H, dtype=torch.long, device=dev); M[r, j] = None; H_[r, j] = []; pht[r, j] = torch.full((H,), int(d170.TT[r]) - 1, device=dev)
    for r in rows: reset(r)
    def total(r, j, exact=False):
        """the twin's total: stored matrix + pending writes; exact: v's scale FP32 instead of the slot's FP16 (gate and beta are the inputs' own FP32 / BF16 in both)"""
        T = M[r, j]
        for age in range(int(cnt[r, j].max()), 0, -1):
            k, v, a, be, vx = H_[r, j][-age]; v = vx if exact else v; on = (cnt[r, j] >= age)[:, None, None]; T = torch.where(on, adv(T, k, v, a, be), T)
        return T
    def cut(r, s):
        """{head: width} of row r at write s"""
        h0, h1 = range(16), range(16, 32)
        g = {5: {h: 4 for h in h0}, 12: {h: 4 for h in h1}, 21: {h: 3 for h in range(H)}, 30: {h: 2 for h in h0}, 33: {h: 2 for h in h1}}.get(s, {})
        if r == 5: g = {3: {h: 6 for h in h0}, 5: {h: 4 for h in h1}, 14: {h: 4 for h in h0}, 21: {h: 3 for h in range(H)}, 30: {h: 2 for h in range(H)}}.get(s, {})
        return g
    for s in range(n):
        modes(S, kind)
        if s == 25: sl.items[3] = item(3, 'new'); [X.at[j][3].zero_() for j in range(NL)]; X.sync_rows(sl); reset(3); modes(S, kind)
        if s == 0:
            X.sync_rows(sl)
            for r in rows:
                for j in range(NL): M[r, j] = stored(r, j)
        if s == 25:
            for j in range(NL): M[3, j] = stored(3, j)
        for r in rows:      # width steps, after the writes before this one
            g = cut(r, s) if not (r == 3 and s > 25) else {}
            g = {h: w for h, w in g.items() if w < WD[int(X.at[0][r, h])]}
            for w in sorted(set(g.values()), reverse=True):
                hs = [32 * j + h for j in range(NL) for h, v in g.items() if v == w]; want = {}
                for j in range(NL):
                    T = total(r, j); te = torch.full((H,), int(d170.TT[r]) - 1, device=dev) if own else pht[r, j] + (cnt[r, j] > 0); k_ = 2 + X.wid.index(w); ix = torch.tensor([h for h, v in g.items() if v == w], device=dev)
                    want[j] = (ix, cod.q(T[ix], torch.full((len(ix),), w, device=dev), wt[j][k_][ix], te[ix], psi[j][ix])[0], te)
                bad = []; S158.convert(X.eng, sl, r, (hs, (w, [8] * len(hs))), 100, chk=True, tally=lambda *a: None, bad=bad); fail.extend(bad)
                for j in range(NL):
                    ix, enc, te = want[j]; pht[r, j][ix] = te[ix]; cnt[r, j][ix] = 0; O = stored(r, j); E['step'] += rel(O[ix], enc); M[r, j] = O; cuts += len(ix)
                    if not bool((X.F[j]['fn'][r][ix] == 0).all()): fail.append(('slots after a width step', s, r))
        modes(S, kind); inps = [inputs(m, 500 + s * NL + j) for j in range(NL)]; before = {(r, j): codes(r, j) for r in rows for j in range(NL)}; tt = d170.TT.clone(); Z.on(); o = step(S, inps)
        for j in range(NL):
            q_, k_, v_, g_, be_ = inps[j]; hk = lambda x: R.RP.l2n(x.float().view(m, Hk, 128)).repeat_interleave(H // Hk, 1); q = hk(q_) * 128 ** -.5; k = hk(k_); v = v_.float().view(m, H, 128); a = g_.float().view(m, H).exp(); be = be_.float().view(m, H)
            for r in rows:
                T = total(r, j); F_ = adv(T, k[r], v[r], a[r], be[r]); got = o[j][r].float(); E['read'] += rel(got, bf(torch.einsum('hk,hkv->hv', q[r], F_)))
                if int(cnt[r, j].min()) > 0: E['ctl'] += rel(got, bf(torch.einsum('hk,hkv->hv', q[r], adv(M[r, j], k[r], v[r], a[r], be[r]))))
                f = cnt[r, j] == 8
                if bool(f.any()): E['slot'] += rel(F_[f], adv(total(r, j, True), k[r], v[r], a[r], be[r])[f])
                H_[r, j].append((k[r], R.fp8(v[r], True), a[r], be[r], R.fp8(v[r]))); H_[r, j] = H_[r, j][-9:]
                pht[r, j] = pht[r, j] + f; cnt[r, j] = torch.where(f, 0, cnt[r, j] + 1); after = codes(r, j)
                O = S158.own_mat(P_(), r, j, int(tt[r]))      # TT of the next write - 1
                if not torch.equal(X.F[j]['fn'][r].long(), cnt[r, j]) or bool((X.F[j]['push'][r] != 0).any()): fail.append(('count, or a key not put into the ring', s, r, j))
                if bool(f.any()):
                    bits = torch.tensor([WD[int(x)] for x in X.at[j][r]], device=dev); w_ = torch.stack([wt[j][int(x)][h] for h, x in enumerate(X.at[j][r])]); ix = f.nonzero()[:, 0]
                    ref = R.encode(cod, F_[ix], F_[ix], k[r][ix], a[r][ix], be[r][ix], bits[ix], w_[ix], (torch.full_like(pht[r, j], int(tt[r])) if own else pht[r, j])[ix], psi[j][ix], torch.zeros(len(ix), 3, device=dev), U[ix])[0]
                    E['write'] += rel(O[ix], ref); E['elem'] += ((O[ix] - ref).abs() > 1e-3 * F_[ix].abs().amax((1, 2))[:, None, None]).float().mean((1, 2)).tolist(); folds += len(ix)
                if j == NL - 1 and not torch.equal(S.Y[r], M[r, j]): fail.append(('the kernel\'s decode (Y) is not the torch decode of the stored codes', s, r, int((S.Y[r] != M[r, j]).sum())))
                M[r, j] = torch.where(f[:, None, None], O, M[r, j])
                if not torch.equal(M[r, j], O): fail.append(('the stored matrix of a head moved without a fold', s, r, j))
                if not bool(f.any()) and not torch.equal(before[r, j], after): moved += 1
                if not (bool(torch.isfinite(O).all()) and bool(torch.isfinite(got).all())): fail.append(('not finite', s, r, j))
        for r in rows:      # the total as fill300 reads the ring (TT has moved on) against the twin's
            for j in range(NL): E['total'] += rel(fill300.pending(M[r, j], j, r, torch.arange(H, device=dev), X.F[j]['fn'][r].long()), total(r, j))
    Z.off(); print(f'[fill] dither phase: {fill300.PHASE or "fold"}'); Qn = lambda x: 'median %.2g, 99 %% %.2g, largest %.2g' % tuple(np.quantile(np.array(x), (.5, .99, 1)))
    for k_, what in (('read', 'output of the write against plain torch'), ('total', 'stored total = matrix + pending, every write'), ('write', 'matrix after a fold, kernel - reference codec'), ('elem', 'share of its values on another level'), ('step', 'matrix after a width step, convert - reference')):
        print(f'[fill] {what}: {Qn(E[k_])} ({len(E[k_])} heads)', flush=True)
    print(f'[fill] size of the slot formats, told not judged: total at a fold with FP16 scales against FP32 scales, relative {Qn(E["slot"])} ({len(E["slot"])} heads)', flush=True)
    c, w = np.median(E['ctl']), np.median(E['read']); print(f'[fill] control, reads against a twin that forgets the pending writes: median {c:.3g} (against the right one {w:.3g})')
    ok = not fail and moved == 0 and folds > 0 and cuts > 0 and np.quantile(E['read'], .99) < 1e-3 and np.quantile(E['total'], .99) < 1e-3 and np.quantile(E['elem'], .5) <= 2e-3 and np.mean(E['elem']) <= 1e-2 and max(E['step']) < 1e-3 and c > 10 * max(w, 1e-6)
    print(f'[fill] {len(rows)} rows, {NL} layers, {n} writes: folds of single heads {folds}, heads cut {cuts}, row-layers with no fold whose codes moved {moved}; failures {fail[:5]} ({time.time() - t0:.0f} s)', flush=True); return ok


def bytes_(m=4):
    """bytes a row of what fill300.init allocates, measured on the tensors, x 24 layers; the deployed queue is what the ledger charges (8 slots)"""
    prepare(m, 1, ['fill'] * m, False); F = X.F[0]; per = lambda q: 24 * F[q].numel() * F[q].element_size() / m
    ring = sum(per(q) for q in ('fk', 'fv', 'fvs', 'fg', 'fb'))
    print(f"[bytes] a row, 24 layers: ring {ring:,.0f} B (ledger's queue 1,622,016), counters held beside it: pending counts {per('fn'):,.0f} B + kept phase {per('ph'):,.0f} B = {per('fn') + per('ph'):,.0f} B (charged to fill rows); not state: fold flags / diagnostic {per('push') + per('fc'):,.0f} B, fold scratch {F['tb'].numel() * 4:,.0f} B for the whole batch", flush=True)


def speed(m, reps=900):
    ms = {}
    for rule in ('each', 'fill'):
        A, _ = prepare(m, 1, [rule] * m, True); X.any_fill = rule == 'fill'; X.any_each = rule == 'each'
        kind = torch.full((m,), 2, device=dev); modes(A, kind); inp = inputs(m, 1); o = z(m * H, 128, t=torch.bfloat16); A.use(); Z.on(); L, d = A.lay[0][0], A.d[0][0]
        f = lambda: S158.step183(GS, None, 0, *inp, o, L, d, A.SS, True, m, H, Hk, 128, 128, 8, 4, {}, PER)
        f(); f(); torch.cuda.synchronize(); gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr): f()
        for _ in range(9): gr.replay()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(reps): gr.replay()
        torch.cuda.synchronize(); ms[rule] = (time.time() - t) / reps * 1000; del gr; Z.off()
    X.any_fill = X.any_each = True
    print(f"[speed] state write of one layer at {m} rows in a CUDA graph, heads over 8 6 4 3 2 bit, times 24 layers: each {24 * ms['each']:.2f} ms a step, fill {24 * ms['fill']:.2f} ms a step (mean over the 9-write cycle), fill / each {ms['fill'] / ms['each']:.2f}", flush=True); return True


if __name__ == '__main__':
    print(torch.cuda.get_device_name(), flush=True); gate(False); Z.on(); Z.off()
    a = each(6, 24); print('[each]', 'PASS' if a else 'FAIL', flush=True); b = True
    for ph in ('write', None):      # both settings of the phase switch; None = the default, one step a fold (speed below runs with it)
        fill300.PHASE = ph; ok = fill(6, 40); print(f"[fill] phase {ph or 'fold'}", 'PASS' if ok else 'FAIL', flush=True); b = b and ok
    print('[fill]', 'PASS' if b else 'FAIL', flush=True)
    try: bytes_(); speed(50)      # a time, not a check: its failure is told and does not fail the smoke
    except Exception:
        import traceback; traceback.print_exc(); print('[speed] NOT MEASURED', flush=True)
    print('test300 unit', 'PASS' if a and b else 'FAIL'); sys.exit(not (a and b))
