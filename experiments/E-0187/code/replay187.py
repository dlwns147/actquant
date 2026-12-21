"""E-0187 step 3 offline shadow replay: the per-head (width x commit layout) read-error table from recorded kernel inputs (rec187.py).
A GDN value head's recursion is closed given its recorded inputs (q, k of its key head, v, a = exp g, beta) and value columns do not mix (E-0188
engine check 12-22 02:07), so each head is carried alone, at every width in WIDTHS and in every layout, from the same recorded boundary.
All arithmetic fp32 on the GPU, batched: one state tensor per layout holding (heads x widths) states; no host-side per-step linear algebra
(the per-step loop issues a fixed set of batched kernels; nothing is copied to the host until the history ends).
Codec = the engine's codec path exactly as stage-1's hook187.reenc / Z1 / Q9 rows used it: statecodecs.fit_codes as engine98y patches it (E168_REFFIT=1
-> fitref168.fit_codes_ref on GPU; the CPU unit tests use the unpatched statecodecs fit) with the
d170 quad subtractive dither on width-2 heads (dithlib170 key(layer, head), phase = encode count), group 32, the plan's per-head codec weights
L.w; fp8 = the kernel's Triton e4m3 cast (hook187.tl_fp8) on GPU (torch cast on CPU: unit tests only).
Layouts (per head, width w):
  HX   deployed: stored matrix O re-encoded EVERY write (phase TT0 + i) + the 8-slot PW queue (fp8 key factor + fp32 scale, fp8 value + fp32
       scale; key factors re-rounded to fp8 after A each write; the oldest entry rolls into the matrix): hook187 _ref_step 'D' arithmetic.
       Boundary: the recorded deployed O0 and queue (own width); at w != own width O0 is re-encoded once at w (phase TT0 - 1).
  Qp   (p = 1, 3, 5, 9) queue bytes re-purposed as p - 1 pending slots: boundary = the deployed effective state (O0 + queue terms) encoded once at
       phase TT0 (charged, as stage 1), then exact GDN writes; window write i commits iff (i + 1) % p == 0 (encode at phase TT0 + 1, + 2, ...);
       a non-commit write stores its value fp8 with an fp16 scale (S += beta k (v8 - v)^T), as hook187 'Q' (Q1 never stores a pending value).
  Qpx  (p = 3, 5, 9) diagnostic: as Qp but pending writes kept EXACT (isolates the fp8 pending storage).
  Exact reference: exact GDN writes from the deployed effective state at t_b, on the SAME inputs (the 'local' error).
Per (head, layout, width), summed over the W + 1 window writes (as hook187 stats, SST = 1): rerr = sum ||(S - S_ex)^T q||^2 (after the write,
q of this step), ferr = sum ||S - S_ex||_F^2, e2c = sum over encodes of ||dec(Q(x)) - x||^2, nc = encodes, sp2 = sum over encodes of the mean
squared grid spacing (r*c, x2 for width 2), e2init (Q layouts: the boundary encode); per head: wr2 = sum of the exact write energy
||beta k delta^T||^2, a1 = sum a, a2 = sum a^2, nst.
--parity (validation histories with an EX record): the exact path is also run on the EX row's OWN inputs from its own recorded F0, giving
  rerr_par = sum ||(S_HX,own width - S_EX,own inputs)^T q_R0||^2 (= what stage 1 measured for R0, up to replay arithmetic), and relative errors
  vs the engine snapshots (HX own width O and Seff; EX F) at the recorded snapshot steps.
--fp64 (r12): states and all pre-encode arithmetic in fp64; the codec input is still cast to fp32 (the engine codec's dtype). fp32 summation order
  flips isolated codec levels (CPU test: 35 of 2,872 codec events, first-flip input divergence <= 1.3e-7; forcing the codec outputs equal leaves
  1.5e-6); fp64 removes them (0 flips, 1.2e-15). Mode chosen by the GPU profile (step3.md G-R).
rerr_late (review v4 (4)): rerr over window writes i >= TRANS = 16 only (boundary-transient sensitivity).
--parity with a 4th job field (the Q9 row's own record): rerr_parQ9 = Q9 at own width from the Q9 row's own stopq boundary on its own inputs vs the
  exact path on the EX inputs (= what stage 1 measured for Q9), + snapshot errors vs the Q9 row's f32 slab.
usage: replay187.py --jobs jobs.txt [--fp64] [--heads all|FILE] [--chunk 96] [--dev cuda] [--profile N]
  jobs.txt lines: <R0 rec .pt> <out .npz> [<EX rec .pt> [<Q9 rec .pt>]]      (env: env187.sh for statecodecs / dithlib170 / hook187)"""
import os, sys, json, time, argparse
import numpy as np, torch

K = V = 128; M = 8; WIDTHS = [2, 3, 4, 6, 8]; GROUP = 32
LAYOUTS = ['HX', 'Q1', 'Q3', 'Q5', 'Q9', 'Q3x', 'Q5x', 'Q9x']
M32 = 0xFFFFFFFF; PHI32 = 0x9E3779B9
STATS = ['rerr', 'ferr', 'e2c', 'nc', 'sp2', 'e2init', 'rerr_late']
TRANS = 16                                       # boundary transient: rerr_late sums window writes i >= TRANS only (review v4 (4))


def l2n(x): return x * (1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6))


def fp8_rows(x, scale16=False):
    """hook187.fp8_rows: amax / 448 scale (fp16-rounded for pending values), the kernel's e4m3 cast -> the decoded values (fp32)"""
    dt = x.dtype; x = x.float(); amax = x.abs().amax(-1); s = amax / 448.0
    if scale16: s = s.to(torch.float16).float()
    safe = torch.where(s > 0, s, torch.ones_like(s)); y = (x / safe[..., None]).clamp(-448.0, 448.0)
    if y.is_cuda:
        import hook187 as HK7
        c = HK7.tl_fp8(y)
    else: c = y.to(torch.float8_e4m3fn)
    return (c.float() * torch.where(s > 0, safe, torch.zeros_like(safe))[..., None]).to(dt)


def quad(t, psi):
    """dithlib170.dither_quad for per-state counts t [n] (int64) and psi [n, K, V] (int64)"""
    t = t.long()[:, None, None]
    P = (((t * t) & M32) * PHI32 & M32) + ((t * psi) & M32)
    return ((P & M32) >> 8).float() * (2.0 ** -24) - 0.5


E67 = '/SSD/actquant_rloop/work/rloop/experiments/E-0067/code'


class Codec:
    """the engine's fit exactly as engine98y installs it: E168_REFFIT=1 (env170e default) -> fitref168.fit_codes_ref (the kernel's own Triton
    reference fit, ref163.fit_parts; GPU only), else E-0067 statecodecs.fit_codes (torch); d170 then adds the quad dither on width-2 heads."""
    def __init__(s, dev=torch.device('cpu')):
        if E67 not in sys.path: sys.path.insert(0, E67)
        import statecodecs as C, dithlib170 as D
        s.fit, s.D, s.kind = C.fit_codes, D, 'statecodecs(E-0067)'
        if os.environ.get('E168_REFFIT') == '1' and dev.type == 'cuda':
            from fitref168 import fit_codes_ref
            s.fit, s.kind = fit_codes_ref, 'fitref168(ref163.fit_parts)'
        s.trace = None                               # test hook: list collecting (fit input, decoded) per qdq call
        print(f'[replay187] codec fit = {s.kind}', flush=True)

    def psi(s, heads, dev):
        return torch.stack([s.D.psi32(s.D.keys(j, torch.tensor([h]), K, V, dev))[0] for j, h in heads])

    def qdq(s, x, bits, w, t, psi):
        """x [n, K, V] fp32; bits [n] int; w [n, K]; t [n] encode counts; psi [n, K, V] -> (decoded [n, K, V], mean spacing^2 [n])"""
        dt = x.dtype; x = x.float()                  # the engine codec runs on fp32 input; --fp64 only changes the arithmetic BEFORE the fit
        dec, z, rf, c, integer = s.fit(x[None], bits, w, GROUP, None)
        dec = dec[0].clone(); sp = (rf * c)[0]; two = bits == 2
        if bool(two.any()):
            i2 = two.nonzero()[:, 0]; d = quad(t[i2], psi[i2])
            _, dec2 = s.D.enc_mode(1, x[i2], sp[i2], d); dec[i2] = dec2
        sp2 = (sp * sp).mean((-2, -1)) * torch.where(two, 4.0, 1.0)
        if s.trace is not None: s.trace.append((x.cpu(), dec.float().cpu()))
        return dec.to(dt), sp2


def prep(inp, heads, Hk, H, dev, l2, cdt=torch.float32):
    """recorded raw inputs -> per-step per-head tensors [T, nh, .] in cdt (fp32 = hook187 arithmetic; l2n / scale done in fp32, then cast)"""
    REP = H // Hk; jj = torch.tensor([j for j, _ in heads]); hh = torch.tensor([h for _, h in heads])
    q = inp['q'][:, jj, hh // REP].to(dev).float(); k = inp['k'][:, jj, hh // REP].to(dev).float()
    if l2: q = l2n(q); k = l2n(k)
    q = q * (K ** -0.5)
    o = dict(q=q, k=k, v=inp['v'][:, jj, hh].to(dev).float(), a=inp['g'][:, jj, hh].to(dev).float().exp(), b=inp['b'][:, jj, hh].to(dev).float())
    return {k_: v_.to(cdt) for k_, v_ in o.items()}


def gdn(S, k, v, a, b):
    """exact GDN write: st = a S + k ((v - k.(a S)) beta)^T  -> (st, write energy ||k delta^T||^2)"""
    aS = a[:, None, None] * S; d = (v - torch.einsum('nk,nkv->nv', k, aS)) * b[:, None]
    return aS + k[:, :, None] * d[:, None, :], (k * k).sum(-1) * (d * d).sum(-1)


def run_chunk(R, E, heads, cod, dev, nw, prof=0, cdt=torch.float32, Q=None, tk=None):
    """one history, one chunk of heads: returns dict of numpy arrays. cdt = state / pre-encode arithmetic dtype (codec input is always fp32).
    Q = the Q9 row's own record (own-input Q9 parity, needs E). tk = test hook: list receiving one key (layout, step, rows) per codec call."""
    key = (lambda *k_: tk.append(k_)) if tk is not None else (lambda *k_: None)
    T = R['T']; NL = R['NL']; H = R['H']; Hk = R['Hk']; nh = len(heads); l2 = R['layers'][0]['l2']
    X = prep(R['inputs'], heads, Hk, H, dev, l2, cdt)
    w0 = torch.tensor([int(R['layers'][j]['bits'][h]) for j, h in heads], device=dev)
    wts = torch.stack([R['layers'][j]['w'][h] for j, h in heads]).to(dev)
    O0 = torch.stack([R['init'][j]['O0'][h] for j, h in heads]).to(dev).to(cdt)
    deq = lambda c, sc: (c.view(torch.float8_e4m3fn).float() * sc[..., None]).to(cdt)
    P0 = torch.stack([deq(R['init'][j]['qp'][:, h], R['init'][j]['qps'][:, h]) for j, h in heads]).to(dev)       # [nh, M, K]
    V0 = torch.stack([deq(R['init'][j]['qv'][:, h], R['init'][j]['qvs'][:, h]) for j, h in heads]).to(dev)       # [nh, M, V]
    TT0 = R['init'][0]['TT0']; assert all(R['init'][j]['TT0'] == TT0 for j in range(NL))
    eff0 = O0 + torch.einsum('nmk,nmv->nkv', P0, V0)
    psi = cod.psi(heads, dev)
    NW = len(WIDTHS); rep = lambda t: t.repeat_interleave(NW, 0)
    bits = torch.tensor(WIDTHS, device=dev).repeat(nh); wB = rep(wts); psiB = rep(psi); own = rep(w0) == bits
    st = {L: {k_: torch.zeros(nh * NW, dtype=torch.float64, device=dev) for k_ in STATS} for L in nw}
    # boundary states
    S = {}
    Oh = rep(O0).clone(); nown = ~own
    if bool(nown.any()):
        i_ = nown.nonzero()[:, 0]; key('HX', -1, tuple(i_.tolist())); Oh[i_] = cod.qdq(Oh[i_], bits[i_], wB[i_], torch.full((i_.numel(),), TT0 - 1, device=dev), psiB[i_])[0]
    HXs = dict(O=Oh, P=rep(P0).clone(), V=rep(V0).clone())
    tq0 = torch.full((nh * NW,), TT0, device=dev)
    x0 = rep(eff0); key('Q', -1, None); q0, _ = cod.qdq(x0, bits, wB, tq0, psiB)
    for L in nw:
        if L == 'HX': continue
        S[L] = q0.clone(); st[L]['e2init'] += (q0 - x0).pow(2).sum((-2, -1)).double()
    cc = TT0 + 1                                    # all Q layouts: commits at TT0 + 1, + 2, ... (own counter per layout)
    ccL = {L: cc for L in nw}
    Sex = eff0.clone()
    hs = dict(wr2=torch.zeros(nh, dtype=torch.float64, device=dev), a1=torch.zeros(nh, dtype=torch.float64, device=dev),
              a2=torch.zeros(nh, dtype=torch.float64, device=dev), nst=torch.zeros(nh, dtype=torch.float64, device=dev))
    par = None
    if E is not None:                               # parity: exact path on the EX row's own inputs from its own F0
        XE = prep(E['inputs'], heads, Hk, H, dev, l2, cdt)
        F0 = torch.stack([E['init'][j]['F0'][h] for j, h in heads]).to(dev).to(cdt)
        SexE = F0.clone(); iown = own.nonzero()[:, 0]
        par = dict(rerr_par=torch.zeros(nh, dtype=torch.float64, device=dev), rerr_par_late=torch.zeros(nh, dtype=torch.float64, device=dev),
                   init_rel=float(((eff0 - F0).norm() / F0.norm()).item()), snap={})
        if Q is not None:                           # own-input Q9 parity: the Q9 row's own inputs from its own stopq boundary, own width, p = 9
            assert Q['kind'] == 'Q' and Q['T'] == R['T']
            XQ = prep(Q['inputs'], heads, Hk, H, dev, l2, cdt)
            FQ = torch.stack([Q['init'][j]['F0'][h] for j, h in heads]).to(dev).to(cdt); TQ = Q['init'][0]['TT0']
            assert all(Q['init'][j]['TT0'] == TQ for j in range(NL))
            key('Qpar', -1, None); SQ, _ = cod.qdq(FQ, w0, wts, torch.full((nh,), TQ, device=dev), psi); ccQ = TQ + 1
            par.update(rerr_parQ9=torch.zeros(nh, dtype=torch.float64, device=dev), rerr_parQ9_late=torch.zeros(nh, dtype=torch.float64, device=dev),
                       initQ_rel=float(((FQ - F0).norm() / F0.norm()).item()), snapQ={})
    tl = time.time()
    for i in range(T):
        q, k, v, a, b = X['q'][i], X['k'][i], X['v'][i], X['a'][i], X['b'][i]
        qB, kB, vB, aB, bB = rep(q), rep(k), rep(v), rep(a), rep(b)
        Sex, e = gdn(Sex, k, v, a, b); hs['wr2'] += e.double(); hs['a1'] += a.double(); hs['a2'] += (a * a).double(); hs['nst'] += 1
        SexB = rep(Sex)
        for L in nw:
            if L == 'HX':
                O, P, Vq = HXs['O'], HXs['P'], HXs['V']; bk = bB[:, None] * kB
                Ap = aB[:, None, None] * (P - bk[:, None, :] * (kB[:, None, :] * P).sum(-1, keepdim=True)); Rv = fp8_rows(Ap)
                kO = torch.einsum('nk,nkv->nv', kB, O)
                om = aB[:, None, None] * (O - bk[:, :, None] * kO[:, None, :]) + Rv[:, 0, :, None] * Vq[:, 0, None, :]
                key('HX', i, None); On, sp2 = cod.qdq(om, bits, wB, torch.full((nh * NW,), TT0 + i, device=dev), psiB)
                st[L]['e2c'] += (On - om).pow(2).sum((-2, -1)).double(); st[L]['nc'] += 1; st[L]['sp2'] += sp2.double()
                P = torch.cat([Rv[:, 1:], fp8_rows(bk)[:, None]], 1); Vq = torch.cat([Vq[:, 1:], fp8_rows(vB)[:, None]], 1)
                HXs.update(O=On, P=P, V=Vq); Sf = On + torch.einsum('nmk,nmv->nkv', P, Vq)
            else:
                p = int(L[1]); exact_pend = L.endswith('x')
                s1, _ = gdn(S[L], kB, vB, aB, bB)
                if (i + 1) % p == 0:
                    key(L, i, None); sn, sp2 = cod.qdq(s1, bits, wB, torch.full((nh * NW,), ccL[L], device=dev), psiB); ccL[L] += 1
                    st[L]['e2c'] += (sn - s1).pow(2).sum((-2, -1)).double(); st[L]['nc'] += 1; st[L]['sp2'] += sp2.double(); s1 = sn
                elif not exact_pend:
                    s1 = s1 + bB[:, None, None] * kB[:, :, None] * (fp8_rows(vB, True) - vB)[:, None, :]
                S[L] = s1; Sf = s1
            err = Sf - SexB
            re_ = torch.einsum('nk,nkv->nv', qB, err).pow(2).sum(-1).double()
            st[L]['rerr'] += re_; st[L]['ferr'] += err.pow(2).sum((-2, -1)).double()
            if i >= TRANS: st[L]['rerr_late'] += re_
        if par is not None:
            qe, ke, ve, ae, be_ = XE['q'][i], XE['k'][i], XE['v'][i], XE['a'][i], XE['b'][i]
            SexE, _ = gdn(SexE, ke, ve, ae, be_)
            if 'HX' in nw:
                Sf_own = (HXs['O'] + torch.einsum('nmk,nmv->nkv', HXs['P'], HXs['V']))[iown]
                rp_ = torch.einsum('nk,nkv->nv', q, Sf_own - SexE).pow(2).sum(-1).double(); par['rerr_par'] += rp_
                if i >= TRANS: par['rerr_par_late'] += rp_
                if i in R['snap']:
                    par['snap'][i] = snap_rel(R, E, i, heads, HXs['O'][iown], Sf_own, SexE)
            if Q is not None:
                SQ, _ = gdn(SQ, XQ['k'][i], XQ['v'][i], XQ['a'][i], XQ['b'][i])
                if (i + 1) % 9 == 0:
                    key('Qpar', i, None); SQ, _ = cod.qdq(SQ, w0, wts, torch.full((nh,), ccQ, device=dev), psi); ccQ += 1
                else:
                    vq = XQ['v'][i]; SQ = SQ + XQ['b'][i][:, None, None] * XQ['k'][i][:, :, None] * (fp8_rows(vq, True) - vq)[:, None, :]
                rq_ = torch.einsum('nk,nkv->nv', XQ['q'][i], SQ - SexE).pow(2).sum(-1).double(); par['rerr_parQ9'] += rq_
                if i >= TRANS: par['rerr_parQ9_late'] += rq_
                if i in Q['snap']: par['snapQ'][i] = snap_relQ(Q, i, heads, SQ)
        if prof and i + 1 == prof:
            if dev.type == 'cuda': torch.cuda.synchronize()
            return dict(_prof_s_per_step=(time.time() - tl) / prof)
    out = {f'{k_}': torch.stack([st[L][k_].view(nh, NW) for L in nw], 1).cpu().numpy() for k_ in STATS}      # [nh, nL, nW]
    out.update({k_: v_.cpu().numpy() for k_, v_ in hs.items()})
    if par is not None:
        out['rerr_par'] = par['rerr_par'].cpu().numpy(); out['rerr_par_late'] = par['rerr_par_late'].cpu().numpy(); out['par_init_rel'] = np.array(par['init_rel'])
        for i_, d_ in par['snap'].items():
            for k_, v_ in d_.items(): out[f'snap{i_}_{k_}'] = v_
        if Q is not None:
            out['rerr_parQ9'] = par['rerr_parQ9'].cpu().numpy(); out['rerr_parQ9_late'] = par['rerr_parQ9_late'].cpu().numpy(); out['parQ_init_rel'] = np.array(par['initQ_rel'])
            for i_, v_ in par['snapQ'].items(): out[f'snapQ{i_}_S'] = v_
    return out


def snap_relQ(Q, i, heads, SQ):
    """relative error of the replayed own-input Q9 state vs the Q9 row's engine snapshot (f32 slab after the write) [nh] (NaN where not sampled)"""
    sh = [tuple(x) for x in Q['snap_heads'].tolist()]; o = np.full(len(heads), np.nan)
    for n, (j, h) in enumerate(heads):
        if (j, h) not in sh or j not in Q['snap'][i]: continue
        jj = [x for x in sh if x[0] == j].index((j, h)); ref = Q['snap'][i][j]['F'][jj]
        o[n] = float((SQ[n].float().cpu() - ref).norm() / ref.norm().clamp_min(1e-30))
    return o


def snap_rel(R, E, i, heads, O_own, Sf_own, SexE):
    """relative errors vs engine snapshots for the chunk heads that are in the snapshot sample: [n_sel] per quantity (NaN where not sampled)"""
    sh = [tuple(x) for x in R['snap_heads'].tolist()]; pos = {hd: n for n, hd in enumerate(sh)}
    o = dict(O=np.full(len(heads), np.nan), Seff=np.full(len(heads), np.nan), F=np.full(len(heads), np.nan))
    for n, (j, h) in enumerate(heads):
        if (j, h) not in pos: continue
        jj = [x for x in sh if x[0] == j].index((j, h))
        sR = R['snap'][i][j]; rel = lambda a_, b_: float((a_.cpu() - b_).norm() / b_.norm().clamp_min(1e-30))
        o['O'][n] = rel(O_own[n], sR['O'][jj]); o['Seff'][n] = rel(Sf_own[n], sR['Seff'][jj])
        if E is not None and i in E['snap']: o['F'][n] = rel(SexE[n], E['snap'][i][j]['F'][jj])
    return o


def main():
    p = argparse.ArgumentParser(); p.add_argument('--jobs', required=True); p.add_argument('--heads', default='all'); p.add_argument('--chunk', type=int, default=96)
    p.add_argument('--dev', default='cuda'); p.add_argument('--layouts', default=','.join(LAYOUTS)); p.add_argument('--profile', type=int, default=0)
    p.add_argument('--fp64', action='store_true', help='state / pre-encode arithmetic in fp64 (codec input still fp32); r12 decision in step3.md')
    a = p.parse_args(); dev = torch.device(a.dev); cod = Codec(dev); nw = a.layouts.split(','); cdt = torch.float64 if a.fp64 else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    jobs = [l.split() for l in open(a.jobs) if l.strip() and not l.startswith('#')]
    for jb in jobs:
        rf, out = jb[0], jb[1]; ef = jb[2] if len(jb) > 2 else None; qf = jb[3] if len(jb) > 3 else None
        if os.path.exists(out) and not a.profile: print(f'[replay187] skip {out} (exists)', flush=True); continue
        t0 = time.time(); R = torch.load(rf, map_location='cpu', weights_only=False); E = torch.load(ef, map_location='cpu', weights_only=False) if ef else None
        Qr = torch.load(qf, map_location='cpu', weights_only=False) if qf else None
        assert R['kind'] == 'R' and (E is None or (E['kind'] == 'EX' and E['T'] == R['T'])) and (Qr is None or E is not None)
        heads = [(j, h) for j in range(R['NL']) for h in range(R['H'])] if a.heads == 'all' else [tuple(x) for x in json.load(open(a.heads))]
        parts = []
        for c0 in range(0, len(heads), a.chunk):
            o = run_chunk(R, E, heads[c0:c0 + a.chunk], cod, dev, nw, a.profile, cdt, Qr)
            if a.profile:
                print(json.dumps(dict(profile=a.profile, chunk=len(heads[c0:c0 + a.chunk]), states=len(heads[c0:c0 + a.chunk]) * len(WIDTHS) * len(nw), dev=str(dev),
                                      cdt=str(cdt), s_per_step=o['_prof_s_per_step'], est_s_per_history=o['_prof_s_per_step'] * R['T'] * -(-len(heads) // a.chunk))), flush=True)
                return
            parts.append(o)
        res = {k_: np.concatenate([o_[k_] for o_ in parts]) for k_ in parts[0] if parts[0][k_].ndim > 0}
        if E is not None: res['par_init_rel'] = np.array([o_['par_init_rel'] for o_ in parts])
        if Qr is not None: res['parQ_init_rel'] = np.array([o_['parQ_init_rel'] for o_ in parts])
        res['cdt'] = np.array(str(cdt))
        res.update(heads=np.array(heads), w0=np.array([int(R['layers'][j]['bits'][h]) for j, h in heads]), widths=np.array(WIDTHS), layouts=np.array(nw),
                   T=np.array(R['T']), rid=np.array(R['rid']))
        np.savez(out, **res); print(f'[replay187] {R["rid"]} -> {out} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__': main()
