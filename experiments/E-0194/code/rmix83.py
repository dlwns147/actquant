"""rmix83.py (step 83) = rcmp78.py (codec + compensation + extra loss of old content while thinking) + mix79.py (freed layers on an FP32 slab, X' = law(X) + s R, per-head s), both imported or copied, none edited.
SPEC: rows as rcmp78 (meta.res = array of RES78.npz or null = no loss; meta.gate) with sched [[1, ['rsr']], [2, ['stopq@layers']]]; top level 'smap' = NAME: E-0191/specs/NAME.npz, s [24, 32] in 0 .. 1. Heads of layers not in stopq stay on the real codec.
LOSS, before every read and write of a layer, as rcmp78: the 128 column scales c of every head become c' = fp16(c (1 + x m)), m = 1 until </think> is the newest token. The decoded old matrix M0 = r c z is thereby multiplied by
c' / c, column by column; the queue of the last 8 writes is not touched, neither is the write of this step. In freed rows (their codes and scales are still written at every step, by the codec run that supplies R):
  s = 1  the slab := decode of the stored codes on the scales c' (the codec's own numbers, bit for bit)
  else   the slab column *= c' / c, the same factor the codec takes, fp16 rounding included (it moves small x: see 'applied' in the report)
then mix79's write runs on that slab: read, erase, exit of the oldest queue item, codec, law. So the law's a, b, c act on the matrix AFTER the loss, as the real codec does; effective factor (1 + x)(1 + a).
ENTRY as mix79 (auto): s = 0 heads take matrix + queue into the slab once at token 2, so the 8 items then queued meet loss and law up to 8 writes early; later items wait their 8 writes.
Output beside mix79's: OUT.loss.npz: n [row], applied [24, row, 32] (mean of c' / c - 1 over writes under the loss), slab (E194_LCHK=1: <after, before> / <before, before> - 1 of the freed slab itself), want.
usage: rmix83.py --spec S --out O | test [writes [kinds 0 1 2]] (CPU, about 9 s per write and kind, kernels' source on synthetic layers)"""
import os, sys, json, types
import numpy as np, torch
D0 = os.path.dirname(os.path.abspath(__file__)); P = os.path.dirname(os.path.dirname(D0)); sys.path[:0] = [D0, P + '/E-0191/code', P + '/E-0190/code', P + '/E-0190/codeq']; RT = '/SSD/actquant_rloop/E-0191/'


def cols(L, dev):
    """[H, 128] places of the column scales in aux"""
    assert all(b in (2, 3, 4, 6, 8) and na == (512 if b == 2 else 128) + 128 for b, _, _, _, na in L.heads); return torch.tensor([[ao + na - 128 + i for i in range(128)] for _, _, ao, _, na in L.heads], device=dev)


def loss(K9, L, d, M, Y, free, one, any1, f, ix, tt, ly, dm):
    """free [m] bool, one [H] bool (s == 1), any1 = one.any() as a python bool, f [m, H] = x m. In place on d['aux'] and M; Y scratch. -> c' / c [m, H, 128]"""
    c0 = d['aux'][:, ix].float(); g = (1 + f)[..., None]; c1 = (c0 * g).half(); d['aux'][:, ix] = c1; r = torch.where(c0 != 0, c1.float() / c0, g); fr = free[:, None]
    if any1: K9.m0(L, d, Y, (free.int() * 2).contiguous(), tt, ly, dm)
    M.mul_(torch.where((fr & ~one)[..., None], r, 1.)[:, :, None])
    if any1: M.copy_(torch.where((fr & one)[..., None, None], Y, M))
    return r


def test(N=8, *kinds):
    """kinds: every head s = 0 | s = 1 | the two in turn, 3 rows, all with loss in 3 of 4 heads, off from half time. s = 1 against rcmp78's order of the deployed kernels (scales, m0, step, comp, RSR), every byte; s = 0 against the matrices written out"""
    s = open(D0 + '/mix79.py').read(); X = types.ModuleType('mix79_part'); X.__file__ = D0 + '/mix79.py'; exec(compile(s[:s.index('\n# ---------------------------------------------------------------- driver')], 'mix79', 'exec'), X.__dict__)
    import trishim190 as TR, test190s1 as TS, replay187 as RP; f0 = TR.fake; TR.fake = lambda: X._more(f0()); mo = TR.load_mods(('gdn98k', 'gdn98x', 'gdn126s', 'gdn190r', 'cmp191k', 'mix70k')); GS, G9, K9, K7 = mo.gdn126s, mo.gdn190r, mo.cmp191k, mo.mix70k; os.environ.update(E163_RC0='1', E168_QUOT='1')
    per = GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max']); bits = [2, 3, 4, 6, 8, 2, 3, 2]; m, H, Hk, ly = 3, 8, 4, 3; dev = X.CPU; z = lambda *q: torch.zeros(*q); L, d = TS.make_layer(bits, m, dev, 13); D = {n: t.clone() for n, t in d.items()}
    tt = torch.arange(m, dtype=torch.int32) * 7 + 37; gn = torch.Generator().manual_seed(1); rd = lambda *q: torch.rand(*q, generator=gn); co = torch.stack([0 * rd(H), rd(H), rd(H)], 1).contiguous(); la = torch.stack([-.02 * rd(H), -.5 * rd(H), -.5 * rd(H)], 1).contiguous(); ut = TS.tables(None, ly + 1, H)[:, ly].contiguous()
    two = torch.full((m,), 2, dtype=torch.int32); mode = two * 0; Y, YD, SS, SD = (z(m, H, 128, 128) for _ in range(4)); K9.m0(L, d, Y, two, tt, ly, 1); b = X.new_buf(m, H, dev, Y.clone())
    for r in range(m): b['M'][r], b['P'][r], b['V'][r] = X.take(d, r, Y[r].clone())
    x = -.07 * rd(m, H); x[:, ::4] = 0; x[:, 1] = -.0008; ix = cols(L, dev); cs, cD, st, sD = z(m, H, 5), z(m, H, 5), z(m, H, 3), z(m, H, 3); bad = dict(codes=0, aux=0, M=0, P=0, V=0, o=0); em = ep = eo = el = 0.; n0 = n1 = 0; app = z(m, H); f8 = RP.fp8_rows
    kinds = kinds or (0, 1, 2)
    for kind in kinds:
        s_ = (torch.zeros(H), torch.ones(H), (torch.arange(H) % 2).float())[kind]
        d = {n: t.clone() for n, t in D.items()}; dD = {n: t.clone() for n, t in D.items()}; K9.m0(L, d, Y, two, tt, ly, 1); b = X.new_buf(m, H, dev, Y.clone()); t = tt.clone(); one = s_ == 1; b['s'][:] = s_
        for r in range(m): b['M'][r], b['P'][r], b['V'][r] = X.take(d, r, Y[r].clone())
        S0 = b['M'] + torch.einsum('mjhk,mjhv->mhkv', b['P'], b['V']); b['M'][:, ~one] = S0[:, ~one]; b['P'][:, :, ~one] = 0; b['V'][:, :, ~one] = 0; E = {n: b[n].double().clone() for n in 'MPV'}
        for i in range(N):
            inp = TS.inputs(m, H, Hk, dev, i); f = x * (i < N // 2); c0 = d['aux'][:, ix].float(); o, oD = (torch.zeros(m * H, 128, dtype=torch.bfloat16) for _ in 'ab')
            loss(K9, L, d, b['M'], Y, mode == 0, one, bool(one.any()), f, ix, t, ly, 1); rr = torch.where(c0 != 0, d['aux'][:, ix].float() / c0, 1.); app += (rr.mean(-1) - 1) * (i < N // 2) / (len(kinds) * (N // 2))
            X.free_write(K7, K9, G9, L, d, b, inp, o, SS, Y, mode, two, t, ly, per, co, cs, .5, .05, la, ut, st, 32., True, Hk)
            # rcmp78 / cmp191.step_cmp
            for h, (_, _, ao, _, na) in enumerate(L.heads): dD['aux'][:, ao + na - 128:ao + na] = (dD['aux'][:, ao + na - 128:ao + na].float() * (1 + f[:, h])[:, None]).half()
            K9.m0(L, dD, YD, two, t, ly, 1); GS.step(*inp, oD, L, dD, SD, L.xcls, True, m, H, Hk, 128, 128, 8, NW=4, per=per, mode=two.clamp(max=1), msel=1, chk=True, dm=1, tt=t, sb=t, ly=ly); K9.comp(L, dD, SD, YD, inp[1], inp[3], inp[4], co, cD, two, t, .5, .05, ly, 1, True, Hk); G9.step(L, dD, SD, two, t, ut, sD, 32., ly, 1); K9.m0(L, dD, YD, two, t + 1, ly, 1)
            q, k = (RP.l2n(inp[j].view(m, Hk, 128).float()).repeat_interleave(H // Hk, 1).double() for j in (0, 1)); q = q * 128 ** -.5; v = inp[2].view(m, H, 128).double(); g = inp[3].view(m, H).float().exp().double(); be = inp[4].view(m, H).double(); e = lambda y: y[..., None, None]; bk = be[..., None] * k
            for h, (_, c_, ao, nb, na) in enumerate(L.heads):
                if not one[h]: continue
                n1 += m; bad['codes'] += int((d['codes'][:, c_:c_ + nb] != dD['codes'][:, c_:c_ + nb]).sum()); bad['aux'] += int((d['aux'][:, ao:ao + na] != dD['aux'][:, ao:ao + na]).sum()); bad['M'] += int((b['M'][:, h] != YD[:, h]).sum()); bad['o'] += int((o.view(m, H, -1)[:, h] != oD.view(m, H, -1)[:, h]).sum())
                for r in range(m): _, p_, v_ = X.take(dD, r, None); bad['P'] += int((b['P'][r][:, h] != p_[:, h]).sum()); bad['V'] += int((b['V'][r][:, h] != v_[:, h]).sum())
            if one.all(): t += 1; continue
            hs = ~one; n0 += m * int(hs.sum()); M = E['M'] * rr.double()[:, :, None]; Sb = M + torch.einsum('mjhk,mjhv->mhkv', E['P'], E['V']); er = lambda Z: e(g) * (Z - bk[..., None] * torch.einsum('mhk,mhkv->mhv', k, Z)[:, :, None]); A = er(M); Pn = g[:, None, :, None] * (E['P'] - bk[:, None] * (k[:, None] * E['P']).sum(-1, keepdim=True)); Ex = Pn[:, 0, :, :, None] * E['V'][:, 0, :, None]
            l = la.double().T; E = dict(M=A + Ex + l[0][None, :, None, None] * M + l[1][None, :, None, None] * (A - M) + l[2][None, :, None, None] * Ex, P=torch.cat([Pn[:, 1:], bk[:, None]], 1), V=torch.cat([E['V'][:, 1:], v[:, None]], 1)); rel = lambda a, c: float(((a - c).flatten(2).abs().amax(-1) / c.flatten(2).abs().amax(-1).clamp_min(1e-30))[:, hs].max())
            Sn = er(Sb) + bk[..., None] * v[:, :, None]; eo = max(eo, rel(o.view(m, H, -1).double(), torch.einsum('mhk,mhkv->mhv', q, Sn))); em = max(em, rel(b['M'].double(), E['M'])); ep = max(ep, rel(b['P'].transpose(1, 2).double(), E['P'].transpose(1, 2)), rel(b['V'].transpose(1, 2).double(), E['V'].transpose(1, 2))); t += 1
        print(f'[test] kind {kind} done, {N} writes', flush=True)
    print(f'[test] s = 1, {n1} head-writes against rcmp78: values that differ {bad}\n[test] s = 0, {n0} head-writes against the written-out matrices: slab {em:.1e}, queue {ep:.1e}, output (bf16) {eo:.1e} of the largest element\n[test] applied loss minus wanted, by head: largest {float((app - x).abs().max()):.1e} (fp16 half step {2 ** -11:.1e}); wanted -.0008 is applied as {app[:, 1].tolist()}')
    assert not any(bad.values()) and em < 1e-4 and ep < 1e-4 and eo < 2e-2 and float((app - x).abs().max()) <= 2 ** -11 and n0 + n1


if __name__ == '__main__' and sys.argv[1:2] == ['test']: test(*map(int, sys.argv[2:])); print('[test] ALL PASS'); sys.exit()
# ---------------------------------------------------------------- driver
arg = lambda n: sys.argv[sys.argv.index(n) + 1]; J = json.load(open(arg('--spec'))); R = J['rows']; NM = J['smap']; assert not os.environ.get('E194_SMAP') and os.environ.get('E194_S', '0') == '0' and os.environ.get('E194_ENTRY', 'auto') == 'auto'
import mix79 as X
BN = X.BN; NR = len(R); LCHK = os.environ.get('E194_LCHK') == '1'; S_ = np.load(f'{RT}specs/{NM}.npz')['s'].astype(np.float32); assert S_.shape == (24, 32) and (S_ >= 0).all() and (S_ <= 1).all(); X.SM = torch.tensor(S_); X.SMAP = NM
Z = np.load(RT + 'out/coef/RES78.npz'); W = np.stack([Z[x['meta']['res']] if x['meta']['res'] else np.zeros((24, 32)) for x in R]).astype(np.float32); GT = np.array([x['meta']['gate'] for x in R]); assert (W <= 0).all() and set(GT) <= {0, 1}
for x in R:
    a = [q for _, ac in x['sched'] for q in ac if q.startswith('stopq')]; fr = {int(j) for q in a for j in q.split('@')[1].split(',')}; assert not x['actions'] and set(np.nonzero((S_ != 1).any(1))[0].tolist()) <= fr, ('a head with s < 1 in a layer that is not freed', x['rid'])
assert not (X.SHADOW and W.any()), 'the shadow knows no loss'
MK = {}; C = {}; ON = np.ones(NR, bool); WANT = np.zeros(NR); s0 = X.step70; b0 = BN.EI.build


def step83(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, *a):
    mode = d['mode']; B = X.CP.BUF; b = X.bufs(j, d); MK['acc'][j].add_(MK['m'])
    if 'Y' not in B: B['Y'] = torch.zeros_like(SS)
    if W[:, j].any():
        if j not in C: assert mode.shape[0] == NR; C[j] = dict(ix=cols(L, SS.device), f=torch.tensor(W[:, j], device=SS.device), one=X.SG[j] == 1, any1=bool((S_[j] == 1).any()), n=torch.zeros(NR, device=SS.device), app=torch.zeros(NR, L.H, device=SS.device), nf=torch.zeros(NR, device=SS.device), slab=torch.zeros(NR, L.H, device=SS.device))
        c = C[j]; free = mode == 0; old = b['M'].clone() if LCHK else None; on = MK['m'] * (mode != 1); r = loss(X.K9, L, d, b['M'], B['Y'], free, c['one'], c['any1'], c['f'] * MK['m'][:, None], c['ix'], X.d170.TT, j, X.d170.DM)
        c['n'].add_(on); c['app'].add_((r.mean(-1) - 1) * on[:, None])
        if LCHK: w = on * free; c['nf'].add_(w); c['slab'].add_((((b['M'] - old) * old).sum((-1, -2)) / (old * old).sum((-1, -2)).clamp_min(1e-30)) * w[:, None])
    return s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, *a)


def build(*a, **k):
    eng, c = b0(*a, **k); st0 = eng.step
    def step(sl, t, m=None):
        S = sl.state['S']
        if not MK: assert list(S) == list(range(24)); dv = S[0]['aux'].device; MK.update(m=torch.ones(NR, device=dv), acc=torch.zeros(24, NR, device=dv))
        for r in range(NR):
            it = sl.items[r]
            if it is None: continue
            assert it['x']['rid'] == R[r]['rid'], ('row moved', r)
            if ON[r] and GT[r] and it['_gen'] and it['_gen'][-1] == 248069: ON[r] = False; MK['m'][r] = 0.
            WANT[r] += ON[r]
        return st0(sl, t, m)
    eng.step = step; return eng, c


def report(out):
    acc = MK['acc'].cpu().numpy(); e = ~ON; w = W.transpose(1, 0, 2); g = lambda k, n: np.stack([(C[j][k] / C[j][n].clamp_min(1)[:, None]).cpu().numpy() if j in C else np.zeros((NR, 32)) for j in range(24)]); ap = g('app', 'n'); sl = g('slab', 'nf'); n = np.stack([C[j]['n'].cpu().numpy() if j in C else np.zeros(NR) for j in range(24)]); nf = np.stack([C[j]['nf'].cpu().numpy() if j in C else np.zeros(NR) for j in range(24)])
    np.savez(out + '.loss.npz', n=n, nf=nf, applied=ap, slab=sl, want=w, rids=np.array([x['rid'] for x in R]), smap=S_, smap_file=NM)
    print(f"[rmix83] map {NM}: heads s = 0 / between / 1: {int((S_ == 0).sum())} {int(((S_ > 0) & (S_ < 1)).sum())} {int((S_ == 1).sum())}; rows {NR}, heads with loss {int((W != 0).any(0).sum())}, thinking ended {int(e.sum())}; writes under the loss, graph minus wanted, over those rows: {np.abs(acc[:, e] - WANT[e]).max() if e.any() else -1:.0f} at most", flush=True)
    t = lambda y, k: f"sum per row {(y * k).sum((0, 2)).mean():.3f} (wanted {(w * k).sum((0, 2)).mean():.3f}), largest miss of a head {np.abs((y - w) * k).max():.1e}"; z = (S_ == 0)[:, None] * (n > 0)[..., None]; q = (S_ != 0)[:, None] * (n > 0)[..., None]
    if W.any(): print(f"[rmix83] mean loss applied per write to the column scales, heads with s = 0: {t(ap, z)}; the others: {t(ap, q)}" + (f"; measured on the FP32 slab, s = 0: {t(sl, z * (nf > 0)[..., None])}; freed s = 1: {t(sl, q * (nf > 0)[..., None])}" if LCHK else ''), flush=True)


if __name__ == '__main__': X.step70 = step83; BN.EI.build = build; X.main(); report(arg('--out'))
