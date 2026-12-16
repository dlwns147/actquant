"""E-0128 p37 C + D (gs15 aqrl_main, cwd E-0128): sub40 W4 traces, K3 KV + state plan DG82 / DW82 / D82, student W4 or W16, stride s.
per trace means over all trace positions: JSD, top-1 flip rate, drop of teacher-top-1 log prob (teacher lp1 - student log p(teacher top-1)), NLL gap on the trace token (student NLL - teacher NLL).
Paired DG82 - DW82 (and DG82 - D82) SE over 40 traces. usage: python3 code/ana_p37_CD.py <out.md> <w4|w16> [<w4|w16> ...] (strides read from p37/jsd_<st>)"""
import sys, os, json, glob, numpy as np, torch
out = sys.argv[1]; STS = sys.argv[2:]
TR = json.load(open('p6/traces118p6.json')); SUB = json.load(open('sub40.json'))
tf = torch.load('p24/teacher_bf16_120.pt', map_location='cpu', weights_only=False); pos = {x: k for k, x in enumerate(tf['ids'])}; base = tf['base']
L = np.array([len(TR[i]['gen_ids']) for i in SUB]); LM = L.max()
tlp1 = np.zeros((40, LM), np.float32); tnll = np.zeros((40, LM), np.float32)
for r, i in enumerate(SUB):
    k = pos[TR[i]['id']]; ids = tf['top_ids'][base[k]:base[k + 1]].long(); lp = tf['top_lp'][base[k]:base[k + 1]].float(); g = torch.tensor(TR[i]['gen_ids'])
    tlp1[r, :L[r]] = lp[:, 0].numpy(); hit = ids == g[:, None]; tnll[r, :L[r]] = (-torch.where(hit, lp, torch.zeros(())).sum(1)).numpy()   # absent from top-128 -> 0 (rare)
mask = np.arange(LM)[None] < L[:, None]
se = lambda x: x.std(ddof=1) / len(x) ** .5
res = []; o = lambda s='': (print(s), res.append(s))
def met(f):
    d = np.load(f); m = mask
    jsd = (d['jsd'] * m).sum(1) / L; flip = ((1 - d['top1'].astype(float)) * m).sum(1) / L
    drop = (((tlp1 - d['lpt1']) * m).sum(1) / L) if 'lpt1' in d.files else None
    gap = (((d['nll'] - tnll) * m).sum(1) / L)
    return dict(jsd=jsd, flip=flip, drop=drop, gap=gap)
for st in STS:
    for s in sorted({int(os.path.basename(f).split('_s')[-1][:-4]) for f in glob.glob(f'p37/jsd_{st}/PLAN_*_s*.npz')}):
        M = {}
        for p in ('DG82', 'DW82', 'D82'):
            f = f'p37/jsd_{st}/PLAN_{p}_m1000_s{s}.npz'
            if os.path.exists(f): M[p] = met(f)
        if len(M) < 2: continue
        o(f'\n## student {st.upper()}, stride {s}: per-trace means over all positions (40 traces, {int(L.sum())} tokens)')
        o('| plan | JSD ×1e-4 | top-1 flip % | teacher-top-1 logp drop (nats ×1e-3) | NLL gap on trace token (nats ×1e-3) |'); o('|---|---|---|---|---|')
        for p, v in M.items(): o(f'| {p} | {v["jsd"].mean()*1e4:.3f} ± {se(v["jsd"])*1e4:.3f} | {v["flip"].mean()*100:.3f} ± {se(v["flip"])*100:.3f} | {v["drop"].mean()*1e3:.3f} ± {se(v["drop"])*1e3:.3f} | {v["gap"].mean()*1e3:.3f} ± {se(v["gap"])*1e3:.3f} |')
        o('| pair (paired over traces) | ΔJSD ×1e-4 | Δflip pp | Δdrop ×1e-3 | ΔNLL gap ×1e-3 |'); o('|---|---|---|---|---|')
        for a, b in (('DG82', 'DW82'), ('DG82', 'D82'), ('D82', 'DW82')):
            if a in M and b in M:
                c = lambda k, sc: (lambda x: f'{x.mean()*sc:+.3f} ± {se(x)*sc:.3f} (z {x.mean()/se(x):+.1f})')(M[a][k] - M[b][k])
                o(f'| {a} − {b} | {c("jsd",1e4)} | {c("flip",100)} | {c("drop",1e3)} | {c("gap",1e3)} |')
open(out, 'w').write('\n'.join(res))
