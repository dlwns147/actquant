"""q9_rsr.py (step 155 C; GPU): the RSR read-basis table of the 9B -> E-0194/q9/rsr/rsr_table_all.npz. In one job what E-0187 rec187.py + E-0190 fit190all.py did: the 24 histories are replayed in the engine
(br185, deployed codec state, uniform 4-bit plan, --no-graph), the kernel inputs q, k, v, gate, beta of every GDN layer are kept in RAM for the writes at written token 1,024 .. 1,280 (257 writes, as the 4B's records),
then calw190.hist_stats (horizon 64, step 4), calw190.fit and fit190all.table as for the 4B. No record file is written. (The 4B's 24 rows ran the HX1017 plan: a difference.)
usage (through q9_run.py): q9_rsr.py --spec rsr.json --out rec.jsonl --no-graph"""
import os, sys, json, time
import numpy as np, torch
import br185 as BR
import ls126, engine98i as EI
import calw190 as CW, fit190all as F
rows = json.load(open(sys.argv[sys.argv.index('--spec') + 1]))['rows']; R = len(rows); assert '--no-graph' in sys.argv and R == int(os.environ['E93_MF'])
T0, T1 = 1024, 1280; G = dict(on=False, n=-1); REC = {}; META = {}
s0 = ls126.step_ls


def step_ls(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a):
    if G['on']:
        assert m == R
        x = dict(q=qc.reshape(R, -1, 128), k=kc.reshape(R, -1, 128), v=vc.reshape(R, L.H, 128), g=gc.reshape(R, L.H), b=bc.reshape(R, L.H))
        if j not in REC: REC[j] = {n: torch.empty((T1 - T0 + 1,) + t.shape, dtype=t.dtype) for n, t in x.items()}; META[j] = dict(bits=[int(h[0]) for h in L.heads], l2=bool(l2))
        i = G['n'] - T0
        for n, t in x.items(): REC[j][n][i].copy_(t)
    return s0(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, *a)


ls126.step_ls = step_ls
b0 = EI.build; SEEN = set()


def build(*a, **k):
    eng, ctx = b0(*a, **k); st0 = eng.step

    def step(sl, toks, m=None):
        n = {len(it['_gen']) for it in sl.items if it is not None}; assert len(n) == 1, n; G['n'] = n.pop(); G['on'] = T0 <= G['n'] <= T1
        if G['on']: SEEN.add(G['n'])
        return st0(sl, toks, m)
    eng.step = step; return eng, ctx


EI.build = build
BR.main()
assert len(SEEN) == T1 - T0 + 1 and sorted(REC) == list(range(24)), (len(SEEN), sorted(REC))
P = torch.load(os.environ['E168_PLAN'], map_location='cpu', weights_only=False)['plan']; dev = torch.device('cuda'); NL = 24
H = REC[0]['v'].shape[2]; Hk = REC[0]['q'].shape[2]; torch.cuda.empty_cache(); st = {}
for r, x in enumerate(rows):
    t0 = time.time()
    Rd = dict(inputs={n: torch.stack([REC[j][n][:, r] for j in range(NL)], 1) for n in ('q', 'k', 'v', 'g', 'b')}, layers={j: dict(bits=META[j]['bits'], l2=META[j]['l2'], w=P[j][1]) for j in range(NL)}, T=T1 - T0 + 1, Hk=Hk, H=H, NL=NL, kind='R', rid=x['rid'])
    hd = CW.head_list(Rd, 'all'); st[x['rid']] = CW.hist_stats(Rd, hd, dev, 64, 4); print(f'[q9rsr] {x["rid"]} stats {time.time() - t0:.1f}s', flush=True)
rids = sorted(st); B = CW.fit(st, rids); Tb = F.table(B, hd, NL, H); assert bool(torch.isfinite(Tb).all())
out = os.path.dirname(sys.argv[sys.argv.index('--out') + 1])
np.savez(out + '/rsr_table_all.tmp.npz', UT=Tb.numpy(), fit_rids=np.array(rids), hor=64, step=4, r=8, kinds=np.array(['RSR-W', 'FLIP'])); os.replace(out + '/rsr_table_all.tmp.npz', out + '/rsr_table_all.npz')
tail = torch.stack([st[r][2] for r in rids]).mean(0)
print(f'[q9rsr] DONE: table {tuple(Tb.shape)} from {len(rids)} histories; share of the reads 33..64 in W, mean over heads {float(tail.mean()):.3f}', flush=True)
