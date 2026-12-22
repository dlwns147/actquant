"""E-0190 stage 0 control: Bounded Directional Rounding (BDR; "Preserving Updates in Low-Bit Recurrent State Quantization", arXiv 2610.15709v1, section 3.2, Eq. 9) in our closed-loop replay.
Same records, engine codec, per-write fitted grid, HX1017 widths, shared fp8 queue, read timing and statistics as replay190 (imported).
WHAT THIS IS: the ROUNDING RULE ONLY, at our cadence (every write). Their full method also has the low-rank bypass (LRB: FP16 factors, merge every m steps, +0.38-0.76 bit per element) and is
  INT4 with an asymmetric group grid. "BDR without LRB" is a row of their own ablation (Table 7: it helps INT4 alone, less than LRB does).
RULE (Eq. 9): Q(s+d) + sign(d) Delta if d~ d < 0 and |d| > eps_B Delta, else Q(s+d); d~ = Q(s+d) - s. Out of range: unchanged (their App. A.3; same legal range as RSR).
  Delta = the element's own grid spacing (u rf c, u = 2 at width 2). In a reversal Q(s+d) and s + d lie on opposite sides of s, so the moved level is RSR's second candidate.
WHICH s AND d: not ambiguous in the paper: s is the element of the DECAYED stored state A S^, d of the update (Eq. 7-8), and for Gated DeltaNet A = alpha I: decay only, with the erase inside the
  update, B = beta k (v - (A S)^T k)^T (Table 1). The before-decay reading is therefore not run. What IS open is the map onto our queue, where the value reaches the matrix 8 writes after its key's erase:
  BDR    s = a O,  d = everything else written into the matrix at this write = -a beta k (k^T O) + R_0 V_0^T   (their split; main reading)
  BDR-R  s = a (I - beta k k^T) O,  d = R_0 V_0^T, the rolled-in queue entry only (erase counted as transition, as StateQuant's A)
2 BIT: the quad phase moves each element's grid at every write. Eq. 9 is still defined (Q = quad encode + subtractive decode), but the phase already randomises the re-rounding shift that BDR corrects, so:
  BDR, BDR-R keep quad;  BDR-N = BDR with plain nearest {-3,-1,1,3} at width 2 (as BDR at widths >= 3);  HXN = HX with plain nearest at width 2, no BDR: the reference that separates the two changes.
eps_B in EPS = 0, 0.1, 0.2, 0.3, 0.4 (theirs for GDN: 0.30; reversals need |d| < Delta / 2, so 0.5 is off), picked on the fitting fold by score190b.py. No basis, so no fold here.
Arms: HX, HXN, (BDR, BDR-R, BDR-N) x 5 = 17 per head. Output [heads, arms] as replay190: rread, rread_late, ferr, e2, clip, flip, and rev = share of reversed elements (before eps_B and range), acc, acc_late,
  ind, ind_late (accumulated / independent-write matrix read error, layouts of --track, NaN elsewhere), rdec (matrix + queue part, must equal rread).
usage: replay190b.py --jobs specs/replay_calho.txt --only rec_cal_ --root /SSD/actquant_rloop/E-0187 --outdir out/replay_b [--shard 0/2] [--max 1] [--heads all|FILE] [--chunk 192] [--eps 0,0.1,..]
       [--track HX,BDR] [--dev cuda] [--fp64] [--profile N]"""
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay190 as R9
from replay190 import CW, RP, RD, K, V, TRANS, F64
EPS = (0.0, 0.1, 0.2, 0.3, 0.4); LAYS = ('BDR', 'BDR-R', 'BDR-N'); TRACK = ('HX', 'BDR'); INF = float('inf')
STATS = ['rread', 'rread_late', 'ferr', 'e2', 'clip', 'flip', 'rev']; TSTATS = ['acc', 'acc_late', 'ind', 'ind_late', 'rdec']
PSI0 = (0x80000000 - RP.PHI32) & RP.M32                    # with t = 1: quad phase exactly 0, i.e. plain nearest on {-3,-1,1,3} through the same encode / decode path


class CodecB(RD.CodecD):
    """RD.CodecD whose q() keeps the grid of its last call (R9.candidates does not return it)"""
    def q(s, x, bits, w, t, psi): o = super().q(x, bits, w, t, psi); s.sp = o[2] * o[3]; return o


def bdr(dec, alt, ok, step, s, d, eps):
    """Eq. 9: (switch to the neighbouring level alt, reversal). dec = Q(s+d), step = |Delta|, eps broadcastable; eps = inf never switches"""
    rev = (dec - s) * d < 0; return ok & rev & (d.abs() > eps * step) & ((alt - dec) * d > 0), rev


def arms_of(eps=EPS): return [('HX', INF), ('HXN', INF)] + [(L, e) for L in LAYS for e in eps]


def run_chunk(R, heads, cod, dev, eps=EPS, cdt=torch.float32, prof=0, track=TRACK):
    """one history, one chunk of heads -> (dict of [nh, arms] arrays, arms). Loop structure and operation order of replay190.run_chunk"""
    T, NL, H, Hk = R['T'], R['NL'], R['H'], R['Hk']; nh = len(heads); arms = arms_of(eps); NA = len(arms); n = nh * NA; rep = lambda t: t.repeat_interleave(NA, 0); arr = lambda f, dt: torch.tensor([f(a) for a in arms], device=dev, dtype=dt).repeat(nh)
    X = RP.prep(R['inputs'], heads, Hk, H, dev, R['layers'][0]['l2'], cdt); bits = rep(torch.tensor([int(R['layers'][j]['bits'][h]) for j, h in heads], device=dev)); wB = rep(torch.stack([R['layers'][j]['w'][h] for j, h in heads]).to(dev))
    O = rep(torch.stack([R['init'][j]['O0'][h] for j, h in heads]).to(dev).to(cdt)); deq = lambda c, sc: (c.view(torch.float8_e4m3fn).float() * sc[..., None]).to(cdt)
    P = torch.stack([deq(R['init'][j]['qp'][:, h], R['init'][j]['qps'][:, h]) for j, h in heads]).to(dev); Vq = torch.stack([deq(R['init'][j]['qv'][:, h], R['init'][j]['qvs'][:, h]) for j, h in heads]).to(dev)
    TT0 = R['init'][0]['TT0']; assert all(R['init'][j]['TT0'] == TT0 for j in range(NL)); qsum = lambda P_, V_: torch.einsum('nmk,nmv->nkv', P_, V_); rd = lambda q_, S_: torch.einsum('nk,nkv->nv', q_, S_); sq = lambda E_: E_.pow(2).sum((-2, -1)).double()
    near = arr(lambda a: a[0] in ('HXN', 'BDR-N'), torch.bool); ro = arr(lambda a: a[0] == 'BDR-R', torch.bool)[:, None, None]; ep = arr(lambda a: a[1], cdt)[:, None, None]; psi = torch.where(near[:, None, None], PSI0, rep(cod.psi(heads, dev))); u = RD.levels(bits)[1]
    Sex = O[::NA] + qsum(P, Vq); st = {k_: torch.zeros(n, dtype=F64, device=dev) for k_ in STATS}; ta = [x for x, a in enumerate(arms) if a[0] in track]; NT = len(ta); rt = lambda t: t.repeat_interleave(NT, 0)
    ti = (torch.arange(nh, device=dev)[:, None] * NA + torch.tensor(ta, dtype=torch.long, device=dev)).flatten(); ts = {k_: torch.zeros(nh * NT, dtype=F64, device=dev) for k_ in TSTATS}; tl = time.time()
    C = torch.zeros(nh * NT, K, V, dtype=F64, device=dev); Mi = torch.zeros(nh * NT, K, K, dtype=F64, device=dev); PE = torch.zeros(nh, K, V, dtype=F64, device=dev)
    for i in range(T):
        q, k, v, a, b = (X[z][i] for z in ('q', 'k', 'v', 'a', 'b')); qB, kB, aB = rep(q), rep(k), rep(a)[:, None, None]; bk = b[:, None] * k; bkB = rep(b)[:, None] * kB; Sex, _ = RP.gdn(Sex, k, v, a, b); SexB = rep(Sex)
        Ap = a[:, None, None] * (P - bk[:, None, :] * (k[:, None, :] * P).sum(-1, keepdim=True)); Rv = RP.fp8_rows(Ap); Pn = torch.cat([Rv[:, 1:], RP.fp8_rows(bk)[:, None]], 1); Vn = torch.cat([Vq[:, 1:], RP.fp8_rows(v)[:, None]], 1)
        roll = rep(Rv[:, 0, :, None] * Vq[:, 0, None, :]); post = rep(qsum(Pn, Vn)); pre = rep(qsum(Rv[:, 1:], Vq[:, 1:]) + bk[:, :, None] * v[:, None, :])
        er = bkB[:, :, None] * rd(kB, O)[:, None, :]; AO = aB * (O - er); om = AO + roll                                     # replay187d HX, same operation order
        dec, alt, ok, clip = R9.candidates(cod, om, bits, wB, torch.where(near, 1, TT0 + i), psi)
        fl, rev = bdr(dec, alt, ok, u * cod.sp.abs(), torch.where(ro, AO, aB * O), torch.where(ro, roll, roll - aB * er), ep); On = torch.where(fl, alt, dec); E = On - om
        st['e2'] += sq(E); st['ferr'] += sq(On + post - SexB); e_ = rd(qB, om + pre - SexB).pow(2).sum(-1).double(); st['rread'] += e_
        if i >= TRANS: st['rread_late'] += e_
        for k_, x_ in (('clip', clip), ('flip', fl), ('rev', rev)): st[k_] += x_.double().mean((-2, -1))
        if NT:                                                                                                               # as replay190: C, M, PE read before this write's E enters
            kd, ad, qd = k.double(), a.double(), q.double(); bd = b.double()[:, None] * kd; kt, at, bt, qt = rt(kd), rt(ad), rt(bd), rt(qd); Pd, Vd, Rd = P.double(), Vq.double(), Rv.double()
            C = RD.applyA(C, kt, at, bt); Mi = RD.applyA(RD.applyA(Mi, kt, at, bt).transpose(1, 2), kt, at, bt); PE = RD.applyA(PE, kd, ad, bd) + qsum(Rd - ad[:, None, None] * (Pd - bd[:, None, :] * (kd[:, None, :] * Pd).sum(-1, keepdim=True)), Vd)
            rc = rd(qt, C); va, vi = rc.pow(2).sum(-1), (rd(qt, Mi) * qt).sum(-1); ts['acc'] += va; ts['ind'] += vi; ts['rdec'] += (rc + rt(rd(qd, PE))).pow(2).sum(-1)
            if i >= TRANS: ts['acc_late'] += va; ts['ind_late'] += vi
            Et = E[ti]; C += Et; Mi += Et @ Et.transpose(1, 2); PE += Pn[:, -1].double()[:, :, None] * Vn[:, -1].double()[:, None, :] - bd[:, :, None] * v.double()[:, None, :]
        O, P, Vq = On, Pn, Vn
        if prof and i + 1 == prof:
            if dev.type == 'cuda': torch.cuda.synchronize()
            return dict(_prof=(time.time() - tl) / prof), arms
    out = {k_: v_.view(nh, NA).cpu().numpy() for k_, v_ in st.items()}
    for k_, v_ in ts.items(): out[k_] = np.full((nh, NA), np.nan); out[k_][:, ta] = v_.view(nh, NT).cpu().numpy()
    return out, arms


def main():
    p = argparse.ArgumentParser(); p.add_argument('--jobs', required=True); p.add_argument('--only', default=''); p.add_argument('--root', default=''); p.add_argument('--outdir', required=True); p.add_argument('--shard', default='0/1'); p.add_argument('--max', type=int, default=0)
    p.add_argument('--heads', default='all'); p.add_argument('--chunk', type=int, default=192); p.add_argument('--eps', default=','.join(map(str, EPS))); p.add_argument('--track', default=','.join(TRACK)); p.add_argument('--dev', default='cuda'); p.add_argument('--fp64', action='store_true')
    p.add_argument('--profile', type=int, default=0); a = p.parse_args(); dev = torch.device(a.dev); cod = CodecB(dev); cdt = F64 if a.fp64 else torch.float32; torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    i, m = map(int, a.shard.split('/')); eps = tuple(map(float, a.eps.split(','))); os.makedirs(a.outdir, exist_ok=True); mem = lambda: torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else 0.0
    for f, name in CW.job_list(a.jobs, a.only, a.root, a.max)[i::m]:
        out = os.path.join(a.outdir, name)
        if os.path.exists(out) and not a.profile: print(f'[replay190b] skip {out} (exists)', flush=True); continue
        t0 = time.time(); R = torch.load(f, map_location='cpu', weights_only=False); assert R['kind'] == 'R'; heads = CW.head_list(R, a.heads); parts = []
        for c0 in range(0, len(heads), a.chunk):
            hs = heads[c0:c0 + a.chunk]; o, arms = run_chunk(R, hs, cod, dev, eps, cdt, a.profile, a.track.split(','))
            if a.profile: print(json.dumps(dict(s_per_step=o['_prof'], est_s_per_history=o['_prof'] * R['T'] * -(-len(heads) // a.chunk), arms=len(arms), chunk=len(hs), dev=str(dev), peak_gib=mem())), flush=True); return
            parts.append(o)
        res = {k_: np.concatenate([o_[k_] for o_ in parts]) for k_ in STATS + TSTATS}
        res.update(heads=np.array(heads), w0=np.array([int(R['layers'][j]['bits'][h]) for j, h in heads]), arm_layout=np.array([x[0] for x in arms]), arm_eps=np.array([x[1] for x in arms]), T=np.array(R['T']), rid=np.array(str(R['rid'])), cdt=np.array(str(cdt)), codec=np.array(cod.kind))
        tmp = out[:-4] + '.tmp.npz'; np.savez(tmp, **res); os.replace(tmp, out); print(f'[replay190b] {R["rid"]} -> {out} {time.time() - t0:.0f}s, peak {mem():.2f} GiB', flush=True)


if __name__ == '__main__': main()
