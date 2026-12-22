"""E-0190 exploratory replay (plan.md, "After BDR in stage 1"): direction and persistence of the read error, not only its power. Same records, engine codec, per-write grid, HX1017 widths, shared fp8 queue
and engine read timing as replay190 / replay190b (their functions are imported; loop structure and operation order are the same, so rread must equal their saved rread).
ARMS, one closed loop each: HX | RSR-W lam 32 | FLIP lam 32 (basis fitted on the OTHER fold, as score190 reports) | BDR eps_B 0.2 (main layout, quad kept).
READ i = 0..T-1, before the encode of write i: E_i = arm's effective state - exact state S_i (matrix + queue + the exact new write, as rread), o_i = q_i^T S_i, do_i = q_i^T E_i (value vectors, 128 long).
  Every arm starts from the recorded deployed state, which is also the start of the exact state: E = 0 there, and only error made inside the record (T writes) is seen.
SAVED: raw sums, [heads, arms, 4 quarters] ([heads, 4] for the exact state). Quarter = min(i // (T // 4), 3): at T = 257 reads 0-63, 64-127, 128-191, 192-256 (65 reads in the last).
  dd = sum |do|^2 (= rread)   do = sum <do, o>   oo = sum |o|^2   par = sum <do, o>^2 / |o|^2 (the part of |do|^2 along o_i, read by read)
  es = sum <E, S>   qs = the part of es from the queue's own error (the same matrix in every arm; es - qs = the accumulated matrix error alone)   ee = sum |E|^2   ss = sum |S|^2
  rread, do_tot = the same as dd, do over all reads, accumulated separately (check of the quarters); rread squares in the state dtype as replay190 does, the rest in fp64 (they differ by about 1e-8)
WINDOWS, W = 64, 256, non-overlapping from read 0, incomplete last window dropped (at T = 257 the last read is in no window): wW_n = |sum of do over the window|^2, wW_d = sum |do|^2 over it, [heads, arms, windows];
  oW_n, oW_d the same for o. Persistence = sum wW_n / sum wW_d = W x power of the window mean / total power: 1 for independent zero-mean errors, W for constant ones.
usage: replay190c.py --jobs specs/replay_calho.txt --only rec_cal_ --root /SSD/actquant_rloop/E-0187 --basis out/basis --outdir out/replay_c [--shard 0/2] [--max 1] [--heads all|FILE] [--chunk 192]
       [--dev cuda] [--fp64] [--profile N]"""
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay190 as R9, replay190b as RB
from replay190 import CW, RP, RD, K, V, F64
LAM, EPS, NQ, WINS = 32.0, 0.2, 4, (64, 256); ARMS = [('HX', 0.0), ('RSR-W', LAM), ('FLIP', LAM), ('BDR', EPS)]; NA = len(ARMS)
QA = ('dd', 'do', 'par', 'es', 'ee'); QE = ('oo', 'qs', 'ss'); TOT = ('rread', 'do_tot')


class Acc:
    """raw sums of one chunk. add() takes do [nh, arms, V], o [nh, V] and the per-read state sums"""
    def __init__(s, nh, na, T, dev, wins=WINS):
        z = lambda *x: torch.zeros(*x, dtype=F64, device=dev); assert T >= NQ; s.T, s.lq, s.wins = T, T // NQ, [w for w in wins if T >= w]
        s.a = {k: z(nh, na, NQ) for k in QA}; s.e = {k: z(nh, NQ) for k in QE}; s.t = {k: z(nh, na) for k in TOT}
        s.w = {w: dict(wn=z(nh, na, T // w), wd=z(nh, na, T // w), on=z(nh, T // w), od=z(nh, T // w), sd=z(nh, na, V), so=z(nh, V)) for w in s.wins}

    def add(s, i, do, o, **st):
        e2 = do.pow(2).sum(-1).double(); do, o = do.double(), o.double(); j = min(i // s.lq, NQ - 1); dd, x, oo = do.pow(2).sum(-1), (do * o[:, None]).sum(-1), o.pow(2).sum(-1)
        for k, v in dict(dd=dd, do=x, par=x * x / oo[:, None].clamp_min(1e-300), oo=oo, **st).items(): (s.a if k in s.a else s.e)[k][..., j] += v
        s.t['rread'] += e2; s.t['do_tot'] += x
        for w, b in s.w.items():
            n = i // w
            if n >= s.T // w: continue
            b['sd'] += do; b['so'] += o; b['wd'][..., n] += dd; b['od'][:, n] += oo
            if (i + 1) % w == 0: b['wn'][..., n] = b['sd'].pow(2).sum(-1); b['on'][:, n] = b['so'].pow(2).sum(-1); b['sd'].zero_(); b['so'].zero_()

    def out(s):
        o = {**s.a, **s.e, **s.t}
        for w, b in s.w.items(): o.update({f'w{w}_n': b['wn'], f'w{w}_d': b['wd'], f'o{w}_n': b['on'], f'o{w}_d': b['od']})
        return {k: v.cpu().numpy() for k, v in o.items()}


def other_fold(B, rid):
    """name of the fold whose basis was fitted WITHOUT this history"""
    own = [f for f in 'AB' if rid in set(map(str, B[f]['fit_rids']))]; assert len(own) == 1, f'{rid} is not in exactly one fitting fold'; return dict(A='B', B='A')[own[0]]


def run_chunk(R, heads, cod, dev, B, fold, sel, cdt=torch.float32, prof=0, dbg=None):
    """one history, one chunk of heads -> dict of arrays. fold: basis to use; sel: rows of the basis for these heads"""
    T, NL, H, Hk = R['T'], R['NL'], R['H'], R['Hk']; nh = len(heads); n = nh * NA; rep = lambda t: t.repeat_interleave(NA, 0); vw = lambda t: t.view(nh, NA, *t.shape[1:]); ix = {a[0]: torch.arange(m, n, NA, device=dev) for m, a in enumerate(ARMS)}
    X = RP.prep(R['inputs'], heads, Hk, H, dev, R['layers'][0]['l2'], cdt); bits = rep(torch.tensor([int(R['layers'][j]['bits'][h]) for j, h in heads], device=dev)); wB = rep(torch.stack([R['layers'][j]['w'][h] for j, h in heads]).to(dev))
    O = rep(torch.stack([R['init'][j]['O0'][h] for j, h in heads]).to(dev).to(cdt)); deq = lambda c, sc: (c.view(torch.float8_e4m3fn).float() * sc[..., None]).to(cdt)
    P = torch.stack([deq(R['init'][j]['qp'][:, h], R['init'][j]['qps'][:, h]) for j, h in heads]).to(dev); Vq = torch.stack([deq(R['init'][j]['qv'][:, h], R['init'][j]['qvs'][:, h]) for j, h in heads]).to(dev)
    TT0 = R['init'][0]['TT0']; assert all(R['init'][j]['TT0'] == TT0 for j in range(NL)); psi = rep(cod.psi(heads, dev)); qsum = lambda P_, V_: torch.einsum('nmk,nmv->nkv', P_, V_); rd = lambda q_, S_: torch.einsum('nk,nkv->nv', q_, S_)
    Sex = O[::NA] + qsum(P, Vq); u = RD.levels(bits)[1]; arms, U, sw = R9.build_arms({fold: B[fold]}, sel, heads, (LAM,)); bi = [next(a[3] for a in arms if a[0] == L) for L in ('RSR-W', 'FLIP')]
    g = torch.stack([ix['RSR-W'], ix['FLIP']], 1).flatten(); Ug = (U.to(dev).to(cdt) * sw.to(dev).to(cdt)[:, :, None])[:, bi].flatten(0, 1); lg = torch.full((len(g),), LAM, device=dev, dtype=cdt); gb = ix['BDR']
    A = Acc(nh, NA, T, dev); PE = torch.zeros(nh, K, V, dtype=F64, device=dev); tl = time.time()
    for i in range(T):
        q, k, v, a, b = (X[z][i] for z in ('q', 'k', 'v', 'a', 'b')); qB, kB, aB = rep(q), rep(k), rep(a)[:, None, None]; bk = b[:, None] * k; bkB = rep(b)[:, None] * kB; Sex, _ = RP.gdn(Sex, k, v, a, b); SexB = rep(Sex)
        Ap = a[:, None, None] * (P - bk[:, None, :] * (k[:, None, :] * P).sum(-1, keepdim=True)); Rv = RP.fp8_rows(Ap); Pn = torch.cat([Rv[:, 1:], RP.fp8_rows(bk)[:, None]], 1); Vn = torch.cat([Vq[:, 1:], RP.fp8_rows(v)[:, None]], 1)
        roll = rep(Rv[:, 0, :, None] * Vq[:, 0, None, :]); pre = rep(qsum(Rv[:, 1:], Vq[:, 1:]) + bk[:, :, None] * v[:, None, :])
        er = bkB[:, :, None] * rd(kB, O)[:, None, :]; AO = aB * (O - er); om = AO + roll                                     # replay190's HX, same operation order
        kd, ad, Pd, Vd, Rd = k.double(), a.double(), P.double(), Vq.double(), Rv.double(); bd = b.double()[:, None] * kd      # queue error as this read sees it (replay190b)
        PE = RD.applyA(PE, kd, ad, bd) + qsum(Rd - ad[:, None, None] * (Pd - bd[:, None, :] * (kd[:, None, :] * Pd).sum(-1, keepdim=True)), Vd)
        Er = om + pre - SexB; do = rd(qB, Er); o = rd(q, Sex); Ed, Sd = vw(Er).double(), Sex.double(); A.add(i, vw(do), o, es=(Ed * Sd[:, None]).sum((-2, -1)), ee=Ed.pow(2).sum((-2, -1)), qs=(PE * Sd).sum((-2, -1)), ss=Sd.pow(2).sum((-2, -1)))
        if dbg is not None: dbg.setdefault('do', []).append(vw(do).double().cpu()); dbg.setdefault('o', []).append(o.double().cpu()); dbg.setdefault('S', []).append(Sd.cpu()); dbg.setdefault('E', []).append(Ed.cpu())
        PE += Pn[:, -1].double()[:, :, None] * Vn[:, -1].double()[:, None, :] - bd[:, :, None] * v.double()[:, None, :]
        dec, alt, ok, _ = R9.candidates(cod, om, bits, wB, torch.full((n,), TT0 + i, device=dev), psi); fl = torch.zeros_like(ok); fl[g] = R9.rsr((dec - om)[g], (alt - om)[g], ok[g], Ug, lg)
        fl[gb] = RB.bdr(dec[gb], alt[gb], ok[gb], (u * cod.sp.abs())[gb], (aB * O)[gb], (roll - aB * er)[gb], EPS)[0]; O, P, Vq = torch.where(fl, alt, dec), Pn, Vn
        if prof and i + 1 == prof:
            if dev.type == 'cuda': torch.cuda.synchronize()
            return dict(_prof=(time.time() - tl) / prof)
    return A.out()


def main():
    p = argparse.ArgumentParser(); p.add_argument('--jobs', required=True); p.add_argument('--only', default=''); p.add_argument('--root', default=''); p.add_argument('--basis', required=True); p.add_argument('--outdir', required=True); p.add_argument('--shard', default='0/1')
    p.add_argument('--max', type=int, default=0); p.add_argument('--heads', default='all'); p.add_argument('--chunk', type=int, default=192); p.add_argument('--dev', default='cuda'); p.add_argument('--fp64', action='store_true'); p.add_argument('--profile', type=int, default=0); a = p.parse_args()
    dev = torch.device(a.dev); cod = RB.CodecB(dev); cdt = F64 if a.fp64 else torch.float32; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; i, m = map(int, a.shard.split('/')); os.makedirs(a.outdir, exist_ok=True)
    B = R9.load_bases(a.basis); pos = {tuple(x): n for n, x in enumerate(B['A']['heads'].tolist())}; mem = lambda: torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else 0.0
    for f, name in CW.job_list(a.jobs, a.only, a.root, a.max)[i::m]:
        out = os.path.join(a.outdir, name)
        if os.path.exists(out) and not a.profile: print(f'[replay190c] skip {out} (exists)', flush=True); continue
        t0 = time.time(); R = torch.load(f, map_location='cpu', weights_only=False); assert R['kind'] == 'R'; heads = CW.head_list(R, a.heads); parts = []; fo = other_fold(B, str(R['rid']))
        for c0 in range(0, len(heads), a.chunk):
            hs = heads[c0:c0 + a.chunk]; o = run_chunk(R, hs, cod, dev, B, fo, [pos[tuple(h)] for h in hs], cdt, a.profile)
            if a.profile: print(json.dumps(dict(s_per_step=o['_prof'], est_s_per_history=o['_prof'] * R['T'] * -(-len(heads) // a.chunk), arms=NA, chunk=len(hs), dev=str(dev), peak_gib=mem())), flush=True); return
            parts.append(o)
        res = {k_: np.concatenate([o_[k_] for o_ in parts]) for k_ in parts[0]}
        res.update(heads=np.array(heads), w0=np.array([int(R['layers'][j]['bits'][h]) for j, h in heads]), arm_layout=np.array([x[0] for x in ARMS]), arm_par=np.array([x[1] for x in ARMS]), basis_fold=np.array(fo), T=np.array(R['T']), t0=np.array(R['t0']), rid=np.array(str(R['rid'])), cdt=np.array(str(cdt)), codec=np.array(cod.kind))
        tmp = out[:-4] + '.tmp.npz'; np.savez(tmp, **res); os.replace(tmp, out); print(f'[replay190c] {R["rid"]} basis {fo} -> {out} {time.time() - t0:.0f}s, peak {mem():.2f} GiB', flush=True)


if __name__ == '__main__': main()
