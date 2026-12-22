"""E-0190 stage 0b: closed-loop offline replay of read-shaped rounding (RSR) beside HX, each head at its own HX1017 width. Built on replay187d (records, engine codec, fp8 queue, timing).
WRITE of every arm (own matrix O, one shared queue as in replay187d): om = a (O - beta k (k^T O)) + R_0 V_0^T; the codec fits rf, c and gives HX's codes on the arm's OWN om
  (RD.CodecD.q: nearest, quad phase at 2 bit). RSR then only re-chooses codes on that fixed grid; bytes, scales and decoder are unchanged.
RULE, per value column over rows j = 0..127, z = 0 at the start of every write: candidates = HX's code and the next level on the other side of x_j (2 bit: levels {-3,-1,1,3}, decoded
  rf c clamp(z - 2d, -3, 3)); take the one with the smaller e^2 + lam |z + e u_j|^2, then z += e u_j. If x_j lies outside the decodable range the second candidate does not exist: HX's
  code stays, counted as a clip. Written as a difference: switch iff  max(D, 0) + lam D |u_j|^2 + 2 lam (e' - e) u_j.z < 0,  D = e'^2 - e^2.
  - e is in REAL units (decoded - x). Step units (i1 section 4) are NOT equivalent: the step rf[j] c differs between the rows of a column, and tr(E^T W E) is in real units.
  - max(D, 0): HX's code is the nearest decoded level (D >= 0) except at the ends of the 2-bit range, where the codec thresholds before its decode clamp. There D < 0 is possible; counting it as
    0 makes lam = 0 HX bit for bit and keeps a plain 'better nearest' gain out of RSR. That gain alone is the DIAG arm.
LAYOUTS: HX | RSR-W: top 8 of W | RSR-Q: top 8 of E[qq^T] | RSR-16: top 16 of W | FLIP | DIAG | RAND (only with --rand).
  FLIP (control, partner/p1.md): D W D in place of W, D = a fixed random +-1 diagonal per value head (seed 0; same for all histories and folds): rows D_j U[j], W's own eigenvalue
    weights, same fold basis as RSR-W. Eigenvalues, diag(W) (row importance) and work are unchanged; only the sign relations between rows are broken.
  Scale of W_hat: rows u_j = U[j] sqrt(w), w = top-r eigenvalues x r / their sum, so sum w = r in every head and layout (lam comparable); RAND: 8 random orthonormal directions per value head, w = 1. (plan.md says trace 1: lam here = lam_plan / r.)
  DIAG: a diagonal weight multiplies D by 1 + lam w_j > 0, so its choice (switch iff D < 0) depends on neither lam nor the fold: ONE arm, = nearest decoded level.
FOLDS: every history is replayed with basis A and basis B; the scorer uses 'fitted on the other fold' for the report and 'fitted on the own fold' only to pick lam.
  Arms per head: HX 1 + DIAG 1 + (RSR-W, RSR-Q, RSR-16, FLIP) x 2 bases x 3 lam = 24 -> 26 states (+ 3 with --rand) x 768 heads x 257 writes x 24 histories.
Output [heads, arms], sums over the writes: rread, rread_late (writes >= 16), ferr (state error after the write), e2 = ||E||^2 (E = decoded - om, the write's rounding error),
  e2U = ||E^T U||^2 in the arm's own unweighted basis, e2U_HX = the same for HX's E in that basis; per-write means x T: clip (share of elements outside the range), flip (share changed from HX's rule);
  e2clip = the part of e2 on elements outside the range (no rule can choose there).
  SAME INPUT ('_s', every 8th write): the arm's rule applied to HX's own om of that write, so E differs by the choice only and not by the arm's own trajectory: e2_s, e2U_s, and HX's
  e2_s (arm 0) and e2U_HX_s on the same writes; flip_s = share of codes changed there (sum over the n_open sampled writes). The closed-loop e2 / e2U also contain the arm's changed state and scales.
ACCUMULATED AGAINST INDEPENDENT WRITES (arms of --track, default HX and RSR-W at every lam and fold; NaN elsewhere), as E-0186 accum186.py, E = the arm's matrix encode residual on its OWN trajectory:
  C <- A C + E: acc = sum over reads ||(A C)^T q||^2.   M <- A M A^T + E E^T: ind = sum over reads q^T (A M A^T) q = the same without the cross terms between writes.
  Read BEFORE the encode of the same step, as rread. Queue error is in neither. acc_late, ind_late: writes >= 16. C, M in fp64 (E E^T formed in the state dtype).
  Check: with the queue's own error state PE (replay187d's P), rdec = sum ||(A C + PE)^T q||^2 must equal rread (up to the state dtype's rounding); que = sum ||PE^T q||^2.
usage: replay190.py --jobs specs/replay_calho.txt --only rec_cal_ --root /SSD/actquant_rloop/E-0187 --basis out/basis --outdir out/replay [--shard 0/2] [--max 1] [--heads all|FILE]
       [--chunk 192] [--lams 2,8,32] [--dev cuda] [--fp64] [--profile N] [--rand] [--track HX,RSR-W]"""
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calw190 as CW
import replay187 as RP, replay187d as RD
K, V, M, TRANS, RMAX = RP.K, RP.V, RP.M, RP.TRANS, CW.RMAX; LAMS = (2.0, 8.0, 32.0); F64 = torch.float64
STATS = ['rread', 'rread_late', 'ferr', 'e2', 'e2U', 'e2U_HX', 'clip', 'flip', 'e2clip', 'e2_s', 'e2U_s', 'e2U_HX_s', 'flip_s']; TSTATS = ['acc', 'acc_late', 'ind', 'ind_late', 'rdec', 'que']; TRACK = ('HX', 'RSR-W'); OPEN = 8; RSRL = {'RSR-W': ('W', 8), 'RSR-Q': ('Q', 8), 'RSR-16': ('W', 16)}


def rand_basis(heads, r=8, seed=0):
    """random orthonormal U [nh, K, r], a function of (seed, layer, head) only"""
    G = torch.stack([torch.randn(K, r, dtype=F64, generator=torch.Generator().manual_seed(seed * 1000003 + j * 64 + h)) for j, h in heads]); return torch.linalg.qr(G)[0].float()


def flip_sign(heads, seed=0):
    """fixed random +-1 diagonal D [nh, K], a function of (seed, layer, head) only"""
    return torch.stack([torch.randint(0, 2, (K,), generator=torch.Generator().manual_seed(seed * 1000003 + 500009 + j * 64 + h)) for j, h in heads]).float() * 2 - 1


def weights(ev, r):
    """top-r eigenvalues scaled to sum to r [nh, r]"""
    e = torch.as_tensor(ev)[:, :r].double(); s = e.sum(1, keepdim=True); return torch.where(s > 0, e * r / s.clamp_min(1e-300), torch.ones_like(e)).float()


def build_arms(bases, sel, heads, lams=LAMS, rand=False):
    """(arms [(layout, fold, lam, basis index)], U unweighted [nh, nb, K, RMAX], sqrt weights [nh, nb, RMAX]); bases: fold -> basis npz dict, sel: rows of the basis for these heads.
    Basis 0 is the random one; HX and DIAG point to it only as a placeholder"""
    pad = lambda x: torch.nn.functional.pad(x, (0, RMAX - x.shape[-1])); U, w = [pad(rand_basis(heads))], [pad(torch.ones(len(heads), 8))]; arms = [('HX', '-', 0.0, 0), ('DIAG', '-', 0.0, 0)] + [('RAND', '-', l, 0) for l in lams if rand]; Ds = flip_sign(heads)[:, :, None]
    for f, b in bases.items():
        for L, (n, r) in {**RSRL, 'FLIP': RSRL['RSR-W']}.items():
            arms += [(L, f, l, len(U)) for l in lams]; U.append(pad(torch.tensor(b['U_' + n][sel][..., :r]) * (Ds if L == 'FLIP' else 1))); w.append(pad(weights(b['ev_' + n][sel], r)))
    return arms, torch.stack(U, 1), torch.stack(w, 1).sqrt()


def candidates(cod, x, bits, w, t, psi):
    """HX's encode of x and the level on the other side of x: (decoded, decoded alternative, ok = alternative exists, clip = x outside the decodable range)"""
    dec, z, rf, c = cod.q(x, bits, w, t, psi); qm, u = RD.levels(bits); sp = rf * c; e = dec - x; up = torch.where((e < 0) == (sp > 0), 1.0, -1.0); za = z + u * up; ok = (za.abs() <= qm) & (sp != 0) & (e != 0)
    alt = sp * za; i2 = (bits == 2).nonzero()[:, 0]
    if i2.numel(): alt[i2] = cod.D.dec_mode(1, sp[i2], za[i2], RP.quad(t[i2], psi[i2]))
    return dec, alt.to(x.dtype), ok, (za.abs() > qm) & (sp != 0) & (e != 0)


def rsr(e0, e1, ok, Ut, lam):
    """greedy choice between errors e0 (HX) and e1 [n, K, V]; Ut [n, K, r] weighted rows; lam [n]. Returns flip [n, K, V]. Row loop: fixed set of batched ops, no host sync"""
    l = lam[:, None, None]; D = e1 * e1 - e0 * e0; dl = e1 - e0
    G = torch.where(ok, 2 * l * dl, torch.zeros_like(dl)).transpose(0, 1).contiguous(); C = torch.where(ok, D.clamp_min(0) + l * D * (Ut * Ut).sum(-1, keepdim=True), torch.ones_like(D)).transpose(0, 1).contiguous()
    e0, dl, u = e0.transpose(0, 1).contiguous(), dl.transpose(0, 1).contiguous(), Ut.transpose(0, 1).contiguous(); flip = torch.zeros_like(ok).transpose(0, 1).contiguous()
    z = torch.zeros(e0.shape[1], e0.shape[2], Ut.shape[-1], dtype=e0.dtype, device=e0.device)
    for j in range(e0.shape[0]):
        uj = u[j][:, None]; f = (z * uj).sum(-1).mul_(G[j]).add_(C[j]) < 0; flip[j] = f; z.addcmul_((e0[j] + dl[j] * f)[..., None], uj)
    return flip.transpose(0, 1)


def run_chunk(R, heads, cod, dev, bases, sel, lams=LAMS, cdt=torch.float32, prof=0, dbg=None, rand=False, track=TRACK):
    """one history, one chunk of heads -> (dict of [nh, arms] arrays, arms)"""
    T, NL, H, Hk = R['T'], R['NL'], R['H'], R['Hk']; nh = len(heads); arms, U, sw = build_arms(bases, sel, heads, lams, rand); NA = len(arms); n = nh * NA; rep = lambda t: t.repeat_interleave(NA, 0)
    X = RP.prep(R['inputs'], heads, Hk, H, dev, R['layers'][0]['l2'], cdt); bits = rep(torch.tensor([int(R['layers'][j]['bits'][h]) for j, h in heads], device=dev)); wB = rep(torch.stack([R['layers'][j]['w'][h] for j, h in heads]).to(dev))
    O = rep(torch.stack([R['init'][j]['O0'][h] for j, h in heads]).to(dev).to(cdt)); deq = lambda c, sc: (c.view(torch.float8_e4m3fn).float() * sc[..., None]).to(cdt)
    P = torch.stack([deq(R['init'][j]['qp'][:, h], R['init'][j]['qps'][:, h]) for j, h in heads]).to(dev); Vq = torch.stack([deq(R['init'][j]['qv'][:, h], R['init'][j]['qvs'][:, h]) for j, h in heads]).to(dev)
    TT0 = R['init'][0]['TT0']; assert all(R['init'][j]['TT0'] == TT0 for j in range(NL)); psi = rep(cod.psi(heads, dev)); qsum = lambda P_, V_: torch.einsum('nmk,nmv->nkv', P_, V_); rd = lambda q_, S_: torch.einsum('nk,nkv->nv', q_, S_)
    Sex = O[::NA] + qsum(P, Vq); U, sw = U.to(dev).to(cdt), sw.to(dev).to(cdt); bi = torch.tensor([a[3] for a in arms], device=dev); lam = torch.tensor([a[2] for a in arms], device=dev, dtype=cdt).repeat(nh)
    Uo = U[:, bi].flatten(0, 1); g = (torch.arange(NA, device=dev) >= 2).repeat(nh).nonzero()[:, 0]; gi = torch.arange(1, n, NA, device=dev); Ug = (U * sw[:, :, None])[:, bi[2:]].flatten(0, 1); lg = lam[g]
    st = {k_: torch.zeros(n, dtype=F64, device=dev) for k_ in STATS}; tl = time.time(); sq = lambda E_: E_.pow(2).sum((-2, -1)).double()
    ta = [x for x, a_ in enumerate(arms) if a_[0] in track]; NT = len(ta); ti = (torch.arange(nh, device=dev)[:, None] * NA + torch.tensor(ta, dtype=torch.long, device=dev)).flatten(); rt = lambda t: t.repeat_interleave(NT, 0)
    ts = {k_: torch.zeros(nh * NT, dtype=F64, device=dev) for k_ in TSTATS}; C = torch.zeros(nh * NT, K, V, dtype=F64, device=dev); Mi = torch.zeros(nh * NT, K, K, dtype=F64, device=dev); PE = torch.zeros(nh, K, V, dtype=F64, device=dev)
    inU = lambda E_: sq(torch.einsum('nkv,nkr->nvr', E_, Uo)); inUH = lambda EH_: sq(torch.einsum('nkv,nbkr->nbvr', EH_, U))[:, bi].flatten()

    def choose(e0, e1, ok):
        """every arm's rule on [n, K, V] candidates"""
        fl = torch.zeros_like(ok); fl[gi] = ok[gi] & (e1[gi] * e1[gi] < e0[gi] * e0[gi])                                     # DIAG: D (1 + lam w_j) < 0
        if g.numel(): fl[g] = rsr(e0[g], e1[g], ok[g], Ug, lg)
        return fl
    for i in range(T):
        q, k, v, a, b = (X[z][i] for z in ('q', 'k', 'v', 'a', 'b')); qB, kB, aB = rep(q), rep(k), rep(a); bk = b[:, None] * k; bkB = rep(b)[:, None] * kB; Sex, _ = RP.gdn(Sex, k, v, a, b); SexB = rep(Sex)
        Ap = a[:, None, None] * (P - bk[:, None, :] * (k[:, None, :] * P).sum(-1, keepdim=True)); Rv = RP.fp8_rows(Ap); Pn = torch.cat([Rv[:, 1:], RP.fp8_rows(bk)[:, None]], 1); Vn = torch.cat([Vq[:, 1:], RP.fp8_rows(v)[:, None]], 1)
        roll = rep(Rv[:, 0, :, None] * Vq[:, 0, None, :]); post = rep(qsum(Pn, Vn)); pre = rep(qsum(Rv[:, 1:], Vq[:, 1:]) + bk[:, :, None] * v[:, None, :])
        om = aB[:, None, None] * (O - bkB[:, :, None] * rd(kB, O)[:, None, :]) + roll                                       # replay187d HX, same operation order
        dec, alt, ok, clip = candidates(cod, om, bits, wB, torch.full((n,), TT0 + i, device=dev), psi); e0, e1 = dec - om, alt - om; fl = choose(e0, e1, ok)
        On = torch.where(fl, alt, dec); E = On - om; EH = E[::NA]
        st['e2'] += sq(E); st['e2U'] += inU(E); st['e2U_HX'] += inUH(EH); st['e2clip'] += sq(E * clip)
        if i % OPEN == 0:
            h0, h1, hk = (rep(t_[::NA]) for t_ in (e0, e1, ok)); fs = choose(h0, h1, hk); Es = torch.where(fs, h1, h0); st['flip_s'] += fs.double().mean((-2, -1)); st['e2_s'] += sq(Es); st['e2U_s'] += inU(Es); st['e2U_HX_s'] += inUH(EH)
        if NT:                                                                                                               # accumulated and independent-write parts at the engine's read, then this write's E
            kd, ad, qd = k.double(), a.double(), q.double(); bd = b.double()[:, None] * kd; kt, at, bt, qt = rt(kd), rt(ad), rt(bd), rt(qd); Pd, Vd, Rd = P.double(), Vq.double(), Rv.double(); nw = bd[:, :, None] * v.double()[:, None, :]
            C = RD.applyA(C, kt, at, bt); Mi = RD.applyA(RD.applyA(Mi, kt, at, bt).transpose(1, 2), kt, at, bt); PE = RD.applyA(PE, kd, ad, bd) + qsum(Rd - ad[:, None, None] * (Pd - bd[:, None, :] * (kd[:, None, :] * Pd).sum(-1, keepdim=True)), Vd)
            rc, rp = rd(qt, C), rt(rd(qd, PE)); va, vi = rc.pow(2).sum(-1), (rd(qt, Mi) * qt).sum(-1); ts['acc'] += va; ts['ind'] += vi; ts['rdec'] += (rc + rp).pow(2).sum(-1); ts['que'] += rp.pow(2).sum(-1)
            if i >= TRANS: ts['acc_late'] += va; ts['ind_late'] += vi
            Et = E[ti]; C += Et; Mi += Et @ Et.transpose(1, 2); PE += Pn[:, -1].double()[:, :, None] * Vn[:, -1].double()[:, None, :] - nw
            if dbg is not None: dbg.setdefault('E', []).append(Et.double().cpu())
        st['clip'] += clip.double().mean((-2, -1)); st['flip'] += fl.double().mean((-2, -1)); e_ = rd(qB, om + pre - SexB).pow(2).sum(-1).double(); st['rread'] += e_; st['ferr'] += (On + post - SexB).pow(2).sum((-2, -1)).double()
        if i >= TRANS: st['rread_late'] += e_
        O, P, Vq = On, Pn, Vn
        if prof and i + 1 == prof:
            if dev.type == 'cuda': torch.cuda.synchronize()
            return dict(_prof=(time.time() - tl) / prof), arms
    if dbg is not None: dbg.update(O=O, om=om)
    out = {k_: v_.view(nh, NA).cpu().numpy() for k_, v_ in st.items()}
    for k_, v_ in ts.items(): out[k_] = np.full((nh, NA), np.nan); out[k_][:, ta] = v_.view(nh, NT).cpu().numpy()
    return out, arms


def load_bases(d):
    B = {f: dict(np.load(f'{d}/basis_{f}.npz')) for f in 'AB'}; a, b = (set(map(str, B[f]['fit_rids'])) for f in 'AB'); assert not a & b, 'the folds share histories'
    assert all(set(map(str, B[f]['eval_rids'])) == o for f, o in (('A', b), ('B', a))) and np.array_equal(B['A']['heads'], B['B']['heads']); return B


def main():
    p = argparse.ArgumentParser(); p.add_argument('--jobs', required=True); p.add_argument('--only', default=''); p.add_argument('--root', default=''); p.add_argument('--basis', required=True); p.add_argument('--outdir', required=True)
    p.add_argument('--shard', default='0/1'); p.add_argument('--max', type=int, default=0); p.add_argument('--heads', default='all'); p.add_argument('--chunk', type=int, default=192); p.add_argument('--lams', default='2,8,32')
    p.add_argument('--dev', default='cuda'); p.add_argument('--fp64', action='store_true'); p.add_argument('--profile', type=int, default=0); p.add_argument('--rand', action='store_true', help='add the RAND arms'); p.add_argument('--track', default=','.join(TRACK)); a = p.parse_args(); dev = torch.device(a.dev); cod = RD.CodecD(dev); cdt = F64 if a.fp64 else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; i, m = map(int, a.shard.split('/')); lams = tuple(map(float, a.lams.split(','))); B = load_bases(a.basis); pos = {tuple(x): n for n, x in enumerate(B['A']['heads'].tolist())}
    os.makedirs(a.outdir, exist_ok=True)
    for f, name in CW.job_list(a.jobs, a.only, a.root, a.max)[i::m]:
        out = os.path.join(a.outdir, name)
        if os.path.exists(out) and not a.profile: print(f'[replay190] skip {out} (exists)', flush=True); continue
        t0 = time.time(); R = torch.load(f, map_location='cpu', weights_only=False); assert R['kind'] == 'R'; heads = CW.head_list(R, a.heads); parts = []
        assert sum(str(R['rid']) in set(map(str, B[x]['fit_rids'])) for x in 'AB') == 1, f'{R["rid"]} is not in exactly one fitting fold'
        for c0 in range(0, len(heads), a.chunk):
            hs = heads[c0:c0 + a.chunk]; o, arms = run_chunk(R, hs, cod, dev, B, [pos[tuple(h)] for h in hs], lams, cdt, a.profile, rand=a.rand, track=a.track.split(','))
            if a.profile:
                print(json.dumps(dict(s_per_step=o['_prof'], est_s_per_history=o['_prof'] * R['T'] * -(-len(heads) // a.chunk), arms=len(arms), chunk=len(hs), dev=str(dev), peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else None)), flush=True); return
            parts.append(o)
        res = {k_: np.concatenate([o_[k_] for o_ in parts]) for k_ in STATS + TSTATS}
        res.update(heads=np.array(heads), w0=np.array([int(R['layers'][j]['bits'][h]) for j, h in heads]), arm_layout=np.array([x[0] for x in arms]), arm_fold=np.array([x[1] for x in arms]), arm_lam=np.array([x[2] for x in arms]),
                   T=np.array(R['T']), n_open=np.array(-(-R['T'] // OPEN)), rid=np.array(str(R['rid'])), fit_A=B['A']['fit_rids'], fit_B=B['B']['fit_rids'], cdt=np.array(str(cdt)), codec=np.array(cod.kind))
        tmp = out[:-4] + '.tmp.npz'; np.savez(tmp, **res); os.replace(tmp, out); mem = f', peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB' if dev.type == 'cuda' else ''
        print(f'[replay190] {R["rid"]} -> {out} {time.time() - t0:.0f}s{mem}', flush=True)


if __name__ == '__main__': main()
