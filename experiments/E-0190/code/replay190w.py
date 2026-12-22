"""E-0190 stage 5: per-head width costs under RSR, closed loop on the recorded calibration histories (plan.md "Stage 5" and its amendment).
Same records, engine codec, per-write fitted grid, shared fp8 queue, read timing and operation order as replay190 / replay190c (their functions are imported).
STATES per head: widths 2, 3, 4, 6, 8 x basis fold A, B (RSR-W, r 8, lam 32; build_arms of replay190). Quad phase dither at width 2 only (as CodecD.q). Each state keeps its own rounded matrix.
  Start: the recorded matrix O0 for EVERY width, not re-encoded (E = 0 at the start; the first write rounds at the state's width). No width gets a boundary advantage, and at the head's own width
  this is replay190 exactly.
  Fold use: a history's 'other-fold' basis is the out-of-sample one (held-out judging); its own fold's basis is what the cost of fold F is built from (gate190w.py).
READ i, before the encode of write i:  e_i = q^T (om + queue - S_exact)  (V = 128 long).  R = sum_i |e_i|^2  (= replay190's rread).
DELIVERED OUTPUT of head h (Qwen3.5 GatedDeltaNet.forward + Qwen3_5RMSNormGated, transformers 5.26, the path the engine runs: norm BEFORE gate, then out_proj):
  y_h(o) = W_h [ silu(z_h) * nw * o / sqrt(mean(o^2) + eps) ],  o = q^T S (the engine's kernel output), z = in_proj_z(hidden), nw = norm.weight [128] (one per layer),
  W_h = out_proj.weight[:, 128 h : 128 (h+1)],  eps = 1e-6.  Exact read o_i = q^T S_exact;  O = sum_i |y_h(o_i + e_i) - y_h(o_i)|^2, z held at the recorded value. fp32 (the engine's bf16 casts are left out).
CROSS-HEAD: per layer and basis fold, the Gram matrix G[(h,w),(g,x)] = sum_i <dy_h(w), dy_g(x)> over all heads and widths of the layer [H*5, H*5] (heads are replayed independently, their outputs add),
  so |sum_h dy_h(w_h)|^2 = v^T G v for any width plan. Time bins: reads i < 1024 and i >= 1024 (a short record has the first only).
NEEDS in the record: inputs z [T, NL, H, V] (rec190w.py; the E-0187 records do NOT have it) and the engine weights file <out>.gdnw.pt of rec190w.py. --R-only runs on the old records (R only).
usage: replay190w.py run  --jobs FILE [--root DIR] [--only S] --basis out/basis --outdir DIR [--weights F.gdnw.pt | --R-only] [--shard 0/1] [--max N] [--layers all|12,13] [--chunk-layers 6] [--dev cuda] [--fp64] [--profile N]
       replay190w.py check --new DIR --old out/replay [--tol 1e-5]                  R at the head's HX width against replay190's saved RSR-W rread (same basis fold, lam 32)
       replay190w.py live --jobs FILE [--root DIR] [--only S] --weights F --out live.json [--shard] [--max]    HX replay at the head's own width against the ENGINE's recorded kernel output x"""
import os, sys, json, time, glob, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay190 as R9
from replay190 import CW, RP, RD, K, V, F64

WIDTHS = [2, 3, 4, 6, 8]; NW = len(WIDTHS); FOLDS = 'AB'; NF = 2; NS = NF * NW; LAM = 32.0; TBIN = 1024


def load_weights(f, dev, dtype=torch.float32):
    """{layer j: (out_proj [n_out, H*V], norm weight [V], eps)} from rec190w.py's gdnw.pt"""
    d = torch.load(f, map_location='cpu', weights_only=False)
    return {int(j): (x['W'].to(dev).to(dtype), x['nw'].to(dev).to(dtype), float(x['eps'])) for j, x in d.items()}


def nrm(o, eps): return o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)


def delta_out(o, e, z, nw, eps):
    """gated-norm output of (o + e) minus that of o, per element: o [nh, V], e [nh, ns, V], z [nh, V], nw [nh, V] -> [nh, ns, V]"""
    return (nrm(o[:, None] + e, eps) - nrm(o, eps)[:, None]) * (nw * torch.nn.functional.silu(z))[:, None]


def rsr_weights(B, sel, heads, dev, cdt):
    """weighted rows U [n = nh * NS, K, RMAX], state order (head, fold, width); the numbers replay190 / replay190c use for their RSR-W arms"""
    o = []
    for f in FOLDS:
        arms, U, sw = R9.build_arms({f: B[f]}, sel, heads, (LAM,)); k = next(a[3] for a in arms if a[0] == 'RSR-W')
        o.append((U.to(dev).to(cdt) * sw.to(dev).to(cdt)[:, :, None])[:, k])
    nh = len(heads); return torch.stack(o, 1)[:, :, None].expand(nh, NF, NW, K, o[0].shape[-1]).reshape(nh * NS, K, o[0].shape[-1]).contiguous()


def start(R, heads, dev, cdt):
    """recorded matrix O0 [nh, K, V] and fp8 queue (P, Vq) [nh, M, .] at the record's first step"""
    deq = lambda c, sc: (c.view(torch.float8_e4m3fn).float() * sc[..., None]).to(cdt); NL = R['NL']; TT0 = R['init'][0]['TT0']; assert all(R['init'][j]['TT0'] == TT0 for j in range(NL))
    O = torch.stack([R['init'][j]['O0'][h] for j, h in heads]).to(dev).to(cdt)
    P = torch.stack([deq(R['init'][j]['qp'][:, h], R['init'][j]['qps'][:, h]) for j, h in heads]).to(dev); Vq = torch.stack([deq(R['init'][j]['qv'][:, h], R['init'][j]['qvs'][:, h]) for j, h in heads]).to(dev)
    return O, P, Vq, TT0


qsum = lambda P_, V_: torch.einsum('nmk,nmv->nkv', P_, V_)
rd = lambda q_, S_: torch.einsum('nk,nkv->nv', q_, S_)


def queue_step(k, v, a, b, P, Vq):
    """replay190's queue update for one write: (roll, pre, Pn, Vn) per head"""
    bk = b[:, None] * k; Ap = a[:, None, None] * (P - bk[:, None, :] * (k[:, None, :] * P).sum(-1, keepdim=True)); Rv = RP.fp8_rows(Ap)
    Pn = torch.cat([Rv[:, 1:], RP.fp8_rows(bk)[:, None]], 1); Vn = torch.cat([Vq[:, 1:], RP.fp8_rows(v)[:, None]], 1)
    return Rv[:, 0, :, None] * Vq[:, 0, None, :], qsum(Rv[:, 1:], Vq[:, 1:]) + bk[:, :, None] * v[:, None, :], Pn, Vn


def run_chunk(R, layers, cod, dev, B, sel, W=None, cdt=torch.float32, prof=0, dbg=None):
    """one history, whole layers. layers: layer indices j; sel: rows of the basis npz for their heads (layer-major); W: load_weights or None (R only).
    -> dict: Rc [nh, 2 folds, 5 widths, 2 bins], and with W: Oc (same shape), G [len(layers), 2, H*5, H*5, 2]"""
    T, NL, H, Hk = R['T'], R['NL'], R['H'], R['Hk']; heads = [(j, h) for j in layers for h in range(H)]; nh = len(heads); n = nh * NS; nl = len(layers); rep = lambda t: t.repeat_interleave(NS, 0)
    X = RP.prep(R['inputs'], heads, Hk, H, dev, R['layers'][0]['l2'], cdt); bits = torch.tensor(WIDTHS, device=dev).repeat(nh * NF); wB = rep(torch.stack([R['layers'][j]['w'][h] for j, h in heads]).to(dev))
    O0, P, Vq, TT0 = start(R, heads, dev, cdt); O = rep(O0); Sex = O0 + qsum(P, Vq); psi = rep(cod.psi(heads, dev)); Ug = rsr_weights(B, sel, heads, dev, cdt); lam = torch.full((n,), LAM, device=dev, dtype=cdt)
    nb = 2 if T > TBIN else 1; Rc = torch.zeros(nh, NS, 2, dtype=F64, device=dev)
    if W is not None:
        assert 'z' in R['inputs'], 'the record has no gate input z (and no engine output x): record again with rec190w.py, or use --R-only'
        jj = torch.tensor([j for j, _ in heads]); hh = torch.tensor([h for _, h in heads]); Z = R['inputs']['z'][:, jj, hh].to(dev).float()
        Wh = [W[j][0].reshape(-1, H, V).permute(1, 2, 0).contiguous() for j in layers]          # per layer [H, V, n_out]
        nwv = torch.stack([W[j][1] for j in layers]).repeat_interleave(H, 0); eps = W[layers[0]][2]; assert all(W[j][2] == eps for j in layers)
        Oc = torch.zeros(nh, NS, 2, dtype=F64, device=dev); G = torch.zeros(nl, NF, H * NW, H * NW, 2, dtype=F64, device=dev)
    tl = time.time()
    for i in range(T):
        q, k, v, a, b = (X[z][i] for z in ('q', 'k', 'v', 'a', 'b')); qB, kB, aB = rep(q), rep(k), rep(a); bkB = rep(b)[:, None] * kB; Sex, _ = RP.gdn(Sex, k, v, a, b); SexB = rep(Sex); bin_ = int(i >= TBIN)
        roll, pre, Pn, Vn = queue_step(k, v, a, b, P, Vq)
        om = aB[:, None, None] * (O - bkB[:, :, None] * rd(kB, O)[:, None, :]) + rep(roll)                               # replay190's HX, same operation order
        e = rd(qB, om + rep(pre) - SexB); Rc[:, :, bin_] += e.pow(2).sum(-1).double().view(nh, NS)
        if W is not None:
            o = rd(q, Sex).float(); d = delta_out(o, e.float().view(nh, NS, V), Z[i], nwv, eps)
            for x in range(nl):
                p = torch.bmm(d[x * H:(x + 1) * H], Wh[x])                                                               # [H, NS, n_out]
                Oc[x * H:(x + 1) * H, :, bin_] += p.pow(2).sum(-1).double()
                for f in range(NF):
                    pf = p[:, f * NW:(f + 1) * NW].reshape(H * NW, -1); G[x, f, :, :, bin_] += (pf @ pf.T).double()
            if dbg is not None: dbg.setdefault('o', []).append(o.cpu()); dbg.setdefault('e', []).append(e.float().view(nh, NS, V).cpu()); dbg.setdefault('z', []).append(Z[i].cpu())
        dec, alt, ok, _ = R9.candidates(cod, om, bits, wB, torch.full((n,), TT0 + i, device=dev), psi)
        O = torch.where(R9.rsr(dec - om, alt - om, ok, Ug, lam), alt, dec); P, Vq = Pn, Vn
        if prof and i + 1 == prof:
            if dev.type == 'cuda': torch.cuda.synchronize()
            return dict(_prof=(time.time() - tl) / prof)
    out = dict(Rc=Rc.view(nh, NF, NW, 2).cpu().numpy())
    if W is not None: out.update(Oc=Oc.view(nh, NF, NW, 2).cpu().numpy(), G=G[..., :nb].float().cpu().numpy())
    return out


def own_fold(B, rid):
    own = [f for f in FOLDS if rid in set(map(str, B[f]['fit_rids']))]; assert len(own) == 1, f'{rid} is not in exactly one fitting fold'; return own[0]


def jobs_of(a):
    i, m = map(int, a.shard.split('/')); return CW.job_list(a.jobs, a.only, a.root, a.max)[i::m]


def mem(dev): return torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == 'cuda' else 0.0


def cmd_run(a):
    dev = torch.device(a.dev); cod = RD.CodecD(dev); cdt = F64 if a.fp64 else torch.float32; os.makedirs(a.outdir, exist_ok=True); B = R9.load_bases(a.basis); pos = {tuple(x): n for n, x in enumerate(B['A']['heads'].tolist())}
    assert bool(a.weights) != a.R_only, 'give --weights (R and O) or --R-only (R alone), not both and not neither'
    W = None if a.R_only else load_weights(a.weights, dev)
    for f, name in jobs_of(a):
        out = os.path.join(a.outdir, name)
        if os.path.exists(out) and not a.profile: print(f'[replay190w] skip {out} (exists)', flush=True); continue
        t0 = time.time(); R = torch.load(f, map_location='cpu', weights_only=False); assert R['kind'] == 'R'; rid = str(R['rid']); own = own_fold(B, rid)
        layers = list(range(R['NL'])) if a.layers == 'all' else [int(x) for x in a.layers.split(',')]; parts = []
        for c0 in range(0, len(layers), a.chunk_layers):
            ls = layers[c0:c0 + a.chunk_layers]; sel = [pos[(j, h)] for j in ls for h in range(R['H'])]; o = run_chunk(R, ls, cod, dev, B, sel, W, cdt, a.profile)
            if a.profile: print(json.dumps(dict(s_per_step=o['_prof'], est_s_per_history=o['_prof'] * R['T'] * -(-len(layers) // a.chunk_layers), states=len(sel) * NS, T=R['T'], dev=str(dev), peak_gib=mem(dev))), flush=True); return
            parts.append(o)
        res = {k_: np.concatenate([p[k_] for p in parts]) for k_ in parts[0]}; heads = [(j, h) for j in layers for h in range(R['H'])]
        res.update(heads=np.array(heads), layers=np.array(layers), widths=np.array(WIDTHS), folds=np.array(list(FOLDS)), w0=np.array([int(R['layers'][j]['bits'][h]) for j, h in heads]),
                   T=np.array(R['T']), rid=np.array(rid), own=np.array(own), fit_A=B['A']['fit_rids'], fit_B=B['B']['fit_rids'], lam=np.array(LAM), cdt=np.array(str(cdt)), codec=np.array(cod.kind))
        tmp = out[:-4] + '.tmp.npz'; np.savez(tmp, **res); os.replace(tmp, out); print(f'[replay190w] {rid} (fold {own}) -> {out} {time.time() - t0:.0f}s, peak {mem(dev):.2f} GiB', flush=True)


def compare_old(new, old):
    """new: dict of a run file; old: dict of a replay190 file of the same history -> (relative difference [heads, 2 folds] of R at the head's HX width, w0 [heads])"""
    assert str(new['rid']) == str(old['rid']); pos = {tuple(x): n for n, x in enumerate(old['heads'].tolist())}; iw = {w: n for n, w in enumerate(new['widths'].tolist())}; rows = [pos[tuple(x)] for x in new['heads'].tolist()]
    w0 = new['w0']; assert np.array_equal(w0, old['w0'][rows]); d = np.zeros((len(rows), NF))
    for f, F in enumerate(FOLDS):
        k = [n for n, (l, x, lm) in enumerate(zip(old['arm_layout'], old['arm_fold'], old['arm_lam'])) if str(l) == 'RSR-W' and str(x) == F and float(lm) == LAM]; assert len(k) == 1
        ref = old['rread'][rows, k[0]]; got = new['Rc'][np.arange(len(rows)), f, [iw[int(w)] for w in w0]].sum(-1); d[:, f] = np.abs(got - ref) / np.maximum(np.abs(ref), 1e-30)
    return d, w0


def cmd_check(a):
    fs = sorted(x for x in glob.glob(a.new + '/*.npz') if '.tmp' not in x); assert fs, 'no new result files'; D, W0 = [], []
    for f in fs:
        d, w0 = compare_old(dict(np.load(f)), dict(np.load(os.path.join(a.old, os.path.basename(f))))); D.append(d); W0.append(w0); print(f'{os.path.basename(f)}: heads {len(w0)}, largest relative difference {d.max():.2e}', flush=True)
    d, w0 = np.concatenate(D), np.concatenate(W0); by = {int(w): float(d[w0 == w].max()) for w in np.unique(w0)}; ok = bool(d.max() <= a.tol)
    print(json.dumps(dict(files=len(fs), head_histories=len(w0), max_rel=float(d.max()), max_rel_by_hx_width=by, width2_head_histories=int((w0 == 2).sum()), tol=a.tol, verdict='PASS' if ok else 'FAIL'))); sys.exit(0 if ok else 1)


def live_chunk(R, layers, cod, dev, W, cdt=torch.float32):
    """HX (no RSR) at each head's own width, closed loop, against the engine's recorded kernel output x. -> [nh] sums over reads:
    diff = |o_rep - x|^2, x2 = |x|^2, err_eng = |x - o_exact|^2, err_rep = |o_rep - o_exact|^2, and the same two in delivered-output space (out_eng, out_rep)"""
    T, H, Hk = R['T'], R['H'], R['Hk']; heads = [(j, h) for j in layers for h in range(H)]; nh = len(heads)
    X = RP.prep(R['inputs'], heads, Hk, H, dev, R['layers'][0]['l2'], cdt); bits = torch.tensor([int(R['layers'][j]['bits'][h]) for j, h in heads], device=dev); wB = torch.stack([R['layers'][j]['w'][h] for j, h in heads]).to(dev)
    O, P, Vq, TT0 = start(R, heads, dev, cdt); Sex = O + qsum(P, Vq); psi = cod.psi(heads, dev)
    jj = torch.tensor([j for j, _ in heads]); hh = torch.tensor([h for _, h in heads]); Z = R['inputs']['z'][:, jj, hh].to(dev).float(); Xe = R['inputs']['x'][:, jj, hh].to(dev).float()
    nwv = torch.stack([W[j][1] for j in layers]).repeat_interleave(H, 0); eps = W[layers[0]][2]; Wh = [W[j][0].reshape(-1, H, V).permute(1, 2, 0).contiguous() for j in layers]
    S = {k: torch.zeros(nh, dtype=F64, device=dev) for k in ('diff', 'x2', 'err_eng', 'err_rep', 'out_eng', 'out_rep')}
    for i in range(T):
        q, k, v, a, b = (X[z][i] for z in ('q', 'k', 'v', 'a', 'b')); bk = b[:, None] * k; Sex, _ = RP.gdn(Sex, k, v, a, b); roll, pre, Pn, Vn = queue_step(k, v, a, b, P, Vq)
        om = a[:, None, None] * (O - bk[:, :, None] * rd(k, O)[:, None, :]) + roll; rep = rd(q, om + pre).float(); ex = rd(q, Sex).float(); x = Xe[i]; sq = lambda t: t.pow(2).sum(-1).double()
        S['diff'] += sq(rep - x); S['x2'] += sq(x); S['err_eng'] += sq(x - ex); S['err_rep'] += sq(rep - ex)
        d = delta_out(ex, torch.stack([x - ex, rep - ex], 1), Z[i], nwv, eps)
        for n, W_ in enumerate(Wh):
            p = torch.bmm(d[n * H:(n + 1) * H], W_).pow(2).sum(-1).double(); S['out_eng'][n * H:(n + 1) * H] += p[:, 0]; S['out_rep'][n * H:(n + 1) * H] += p[:, 1]
        dec = cod.q(om, bits, wB, torch.full((nh,), TT0 + i, device=dev), psi)[0]; O, P, Vq = dec, Pn, Vn
    return {k: v_.cpu().numpy() for k, v_ in S.items()}


def live_summary(S, w0, band=0.05):
    """per HX width class: pooled replay / engine error ratios, median per head; PASS = every pooled ratio within 1 +- band"""
    o = {}
    for w in np.unique(w0):
        m = w0 == w; o[int(w)] = dict(head_histories=int(m.sum()), rel_diff=float(np.sqrt(S['diff'][m].sum() / S['x2'][m].sum())), read_ratio=float(S['err_rep'][m].sum() / S['err_eng'][m].sum()),
                                      read_ratio_median=float(np.median(S['err_rep'][m] / np.maximum(S['err_eng'][m], 1e-30))), out_ratio=float(S['out_rep'][m].sum() / S['out_eng'][m].sum()))
    ok = all(abs(v_['read_ratio'] - 1) <= band and abs(v_['out_ratio'] - 1) <= band for v_ in o.values())
    return dict(by_width=o, band=band, verdict='PASS' if ok else 'FAIL')


def cmd_live(a):
    dev = torch.device(a.dev); cod = RD.CodecD(dev); W = load_weights(a.weights, dev); parts, w0s = [], []
    for f, name in jobs_of(a):
        t0 = time.time(); R = torch.load(f, map_location='cpu', weights_only=False); assert R['kind'] == 'R' and 'x' in R['inputs'], 'live check needs the engine output x (rec190w.py)'
        layers = list(range(R['NL'])) if a.layers == 'all' else [int(x) for x in a.layers.split(',')]
        for c0 in range(0, len(layers), a.chunk_layers):
            ls = layers[c0:c0 + a.chunk_layers]; parts.append(live_chunk(R, ls, cod, dev, W)); w0s.append(np.array([int(R['layers'][j]['bits'][h]) for j in ls for h in range(R['H'])]))
        print(f'[replay190w live] {R["rid"]} {time.time() - t0:.0f}s', flush=True)
    S = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}; o = live_summary(S, np.concatenate(w0s)); json.dump(o, open(a.out, 'w'), indent=1); print(json.dumps(o, indent=1)); sys.exit(0 if o['verdict'] == 'PASS' else 1)


def main():
    p = argparse.ArgumentParser(); s = p.add_subparsers(dest='cmd', required=True)
    for n in ('run', 'live'):
        q = s.add_parser(n); q.add_argument('--jobs', required=True); q.add_argument('--only', default=''); q.add_argument('--root', default=''); q.add_argument('--shard', default='0/1'); q.add_argument('--max', type=int, default=0)
        q.add_argument('--layers', default='all'); q.add_argument('--chunk-layers', type=int, default=6); q.add_argument('--dev', default='cuda'); q.add_argument('--weights', default='')
        if n == 'run': q.add_argument('--basis', required=True); q.add_argument('--outdir', required=True); q.add_argument('--R-only', action='store_true'); q.add_argument('--fp64', action='store_true'); q.add_argument('--profile', type=int, default=0)
        else: q.add_argument('--out', required=True)
    q = s.add_parser('check'); q.add_argument('--new', required=True); q.add_argument('--old', required=True); q.add_argument('--tol', type=float, default=1e-5)
    a = p.parse_args(); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    dict(run=cmd_run, live=cmd_live, check=cmd_check)[a.cmd](a)


if __name__ == '__main__': main()
