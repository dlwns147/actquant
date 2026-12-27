"""state183.py (step 183): the switch of kern183.py; replaces state180.py. on() does three things
 calls   the four calls of a coded write (cmp191k.m0, gdn126s.step(chk, msel=1), cmp191k.comp, gdn190r.step) are collected and launched together, with a gate a head OR a row: a driver on cmp191.step_cmp alone (joint179p) is taken too. The fp32-phase launch (msel = 0) -> _f32
 158     state158.step158 -> step2: joint179's two stores; hb itself is the gate table
 179     state179.step159 -> stepN: joint179w's stores (6, 4, 3, 2 bit, A2, 8 bit). at itself is the gate table: the 3 gate tensors and the clamp a store and layer (small launches) are gone; a middle store starts programs only for the heads its menu allows; of these a head that lives elsewhere ends at once
 loss    the drivers' xl_layer (extra loss of a write, about ten small launches a store and layer) goes into _k1
 state159b.py's own step (a loss x inside the store) is left as it is and goes through 'calls'
NOTHING IN THE GRAPH IS DROPPED: the captured graph replays every launch; an empty one costs its programs' start and three loads"""
import sys, torch
import gdn126s as GS, cmp191k as K9, gdn190r as G9, d170, kern183 as Q
O = {}; P = {}; SC = {}; HA = {}; N = dict(fused=0, fused_row=0, old=0, f32=0, launches=0, direct=0)
XT = '''def xl_layer(j,L,d):
    """both stores of layer j, before the launches of its write; in the graph: masks are tensors changed in place"""
    for k,(l,s) in enumerate(((L,d),(V2.W.L[j],V2.W.d[j])%s)):
        x=s['aux']
        if (k,j) not in XL.F: xl_f(k,j,l,x)
        %s;XL.acc[k,j].add_(u);x.copy_(x.float().mul_(1+XL.F[k,j]*u[:,XL.ix[k,j]]))
'''
XT = [XT % a for a in (('', "hb=S158.X.hb[j];u=(XL.m*(s['mode']>=2))[:,None]*(hb if k else ~hb)"), (",*((w.L[j],w.d[j]) for w in S158.X.M)", "u=(XL.m*(s['mode']>=2))[:,None]*(S158.X.at[j]==k)"))]      # joint161.py's, joint164m.py's
XL = {}; FX = {}
last = lambda j: int(j) == d170.NLAY[0] - 1


def scratch(m, H, dev):
    k = (m, H, str(dev))
    if k not in SC: SC[k] = torch.zeros(m, H, 11, 128, device=dev)
    return SC[k]


def heads(H, dev):
    if (H, dev) not in HA: HA[H, dev] = torch.arange(H, dtype=torch.int32, device=dev)
    return HA[H, dev]


def go(L, d, inp, o, Y, mode, at, ks, tt, ly, co, cs, kap, tau, ut, st, lam, dm, per, l2, Hk, M, only=None, loss=None):
    for f, g, a, k in Q.launches(L, d, inp, o, scratch(mode.shape[0], L.H, mode.device), Y, mode, at, ks, tt, ly, co, cs, kap, tau, ut, st, lam, dm, per, l2, Hk, M, last(ly), only, loss): N['launches'] += 1; f[g](*a, **k)


def fp32(f32, inp, o, H, mode, at, ks, l2, Hk, nw):
    f, g, a, k = Q.f32_launch(f32, inp, o, heads(H, mode.device), mode, at, ks, l2, Hk, nw); N['f32'] += 1; N['launches'] += 1; f[g](*a, **k)


def m0(L, d, Y, mode, tt, ly, dm, K=128, V=128):
    assert not P, 'a write was begun and not ended'; P.update(L=L, d=d, Y=Y, mode=mode, tt=tt, ly=int(ly), dm=dm)


def step(qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, **k):
    if not P:
        if k.get('msel') == 0 and k.get('qsh') == 0 and [int(c) for c, _ in cls] == [32] and DK == DV == 128 and k.get('mode') is not None and cls[0][1].numel() == Hh and d['aux'].numel() == m * Hh * DK * DV * 2:
            fp32(d['aux'].view(torch.float32).view(m, Hh, DK, DV), (qc, kc, vc, gc, bc), o, Hh, k['mode'], None, 0, l2, Hk, (k.get('nw') or {}).get(32, k.get('NW', 4))); return o
        N['old'] += 1; return O['step'](qc, kc, vc, gc, bc, o, L, d, X, cls, l2, m, Hh, Hk, DK, DV, MM, **k)
    assert k.get('msel') == 1 and k.get('chk') and L is P['L'] and d['codes'] is P['d']['codes'] and cls is L.xcls and k.get('qsh', 1) == 1 and k.get('only') is None and k.get('dm', 0) == P['dm'] and (not k.get('dm') or k['tt'] is P['tt'] and k['ly'] == P['ly']) and m == P['mode'].shape[0] and Hh == L.H and DK == DV == 128, 'not the launch that follows m0'
    P.update(inp=(qc, kc, vc, gc, bc), o=o, per=k['per'], l2=l2, Hk=Hk, M=MM, dq=d); return o


def comp(L, d, X, Y, kc, gc, bc, co, cs, mode, tt, kap, tau, ly, dm, l2, Hk, K=128, V=128):
    assert 'inp' in P and L is P['L'] and mode is P['mode'] and kc is P['inp'][1], 'comp without m0 and step'; P.update(co=co, cs=cs, kap=kap, tau=tau)


def rsr(L, d, X, mode, tt, ut, st, lam, ly, dm, K=128, V=128):
    if not P: N['old'] += 1; return O['rsr'](L, d, X, mode, tt, ut, st, lam, ly, dm, K, V)
    p = dict(P); P.clear(); assert 'co' in p and L is p['L'] and mode is p['mode'] and int(ly) == p['ly']; N['fused' if mode.dim() == 2 else 'fused_row'] += 1
    go(L, p['dq'], p['inp'], p['o'], p['Y'], mode, None, 0, tt, ly, p['co'], p['cs'], p['kap'], p['tau'], ut, st, lam, dm, p['per'], p['l2'], p['Hk'], p['M'])


def direct(S8, mids, table):
    """the step of a driver with several stores: middle stores, last store, first store, fp32 phase, count; as state158.step158 / state159b.step159 + cmp191.step_cmp"""
    C, W, BN, R = S8.C, S8.W, S8.BN, S8.d170
    def step_(GS_, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
        assert R is d170 and m == d['mode'].shape[0] and Hh == L.H and DK == DV == 128 and not C.KEEP_T and not P and not getattr(R, 'TEST', False)
        if 'Y' not in C.BUF: C.BUF['Y'] = torch.zeros_like(SS)
        if j not in C.CS: C.CS[j] = (torch.tensor(C.CO[j], device=SS.device).contiguous(), torch.zeros(m, Hh, 5, device=SS.device))
        Y, inp, ut = C.BUF['Y'], (qc, kc, vc, gc, bc), BN.S.ut[j]; T = table(j)
        for w, ks, only in (*mids(j), (W, 1, None)): N['direct'] += 1; go(w.L[j], w.d[j], inp, o, Y, w.d[j]['mode'], T, ks, R.TT, j, w.co[j], w.cs[j], w.kap, w.tau, ut, w.st[j], BN.LAM, R.DM, PER, l2, Hk, MM, only, loss(ks, j))
        if j == len(W.L) - 1: W.cnt.add_((W.d[j]['mode'] >= 2).int())
        N['fused'] += 1; go(L, d, inp, o, Y, d['mode'], T, 0, R.TT, j, *C.CS[j], C.KAP, C.TAU, ut, BN.S.st[j], BN.LAM, R.DM, PER, l2, Hk, MM, None, loss(0, j))
        fp32(d['f32'], inp, o, Hh, d['mode'], T, 0, l2, Hk, (NWC or {}).get(32, NW)); R.after(j)
    return step_


def loss(k, j):
    """(x [rows, H], on [rows], count [rows, H]) of store k, or None: the driver has no loss, or its own xl_layer runs"""
    if 'XL' not in XL: return None
    L = XL['XL']
    if (k, j) not in FX: x = torch.as_tensor(L.X[:, j] if k < 2 else XL['S158'].X.xl[k - 2][j], dtype=torch.float32, device=L.m.device); FX[k, j] = x.expand(len(L.X), 32).contiguous()      # one loss for all rows of a run (refill162c.py): it never changes
    return FX[k, j], L.m, L.acc[k, j]


def take(S8):
    """the driver's xl_layer (it stands in __main__: drivers are executed there) -> into _k1, if it is one of the two texts above, compared as compiled code"""
    g = sys.modules['__main__'].__dict__; f = g.get('xl_layer')
    if f is None or g.get('S158') is not S8: return
    def key(c): return c.co_code, c.co_names, c.co_varnames, tuple(key(x) if hasattr(x, 'co_code') else x for x in c.co_consts)
    for s in XT:
        n = {}; exec(s, n)
        if key(n['xl_layer'].__code__) == key(f.__code__): XL.update(XL=g['XL'], S158=S8); g['xl_layer'] = lambda j, L, d: None; N['loss_in_kernel'] = 1; return
    print('[k183] the driver has another xl_layer than joint161 / joint164m: it stays as it is', flush=True)


def stepN(S9):
    only = {}
    def mids(j):
        r = []
        for k, w in enumerate(S9.X.M):
            if (k, j) not in only: only[k, j] = [int(h) for h in S9.X.use[k][j].nonzero()[0]]
            r.append((w, 2 + k, only[k, j]))
        return r
    return direct(S9, mids, lambda j: S9.X.at[j])


def drivers():
    m = sys.modules.get('state158')
    if m is not None and not hasattr(m, 'step183'): m.step183 = m.step158 = direct(m, lambda j: (), lambda j, m=m: m.X.hb[j].view(torch.uint8)); take(m)
    m = sys.modules.get('state179')
    if m is not None and not hasattr(m, 'step183'): m.step183 = m.step159 = stepN(m); take(m)


def on():
    if not O: O.update(m0=getattr(K9.m0, '_orig', K9.m0), step=GS.step, comp=K9.comp, rsr=G9.step); K9.m0, GS.step, K9.comp, G9.step = m0, step, comp, rsr
    drivers()


def off():
    if O: K9.m0, GS.step, K9.comp, G9.step = O['m0'], O['step'], O['comp'], O['rsr']; O.clear(); P.clear()
