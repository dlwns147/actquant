"""E-0128 p37 B (gs15 aqrl_main, cwd E-0128): on-policy teacher scoring of DG82 / DW82 own generations (p29 step-5 teacher dumps, p26_math30 x 2 seeds, bf16 W16 teacher top-128).
per row: per-position NLL of the student token under the teacher (absent from top-128 -> lower bound -lp[128th]); 1K-block mean NLL; drift onset = first 1K block after the first 2K whose mean NLL > 2x mean of first 2K; teacher p(<|im_end|>) on non-stopped rows.
usage: python3 code/ana_p37_B.py <dir> <out.md> [p29|p27]  (p29: dir has acc29/ gen/ teacher dumps; p27: dir = p37 base with gen/teacher_P37_* and acc12/ pm files)"""
import json, sys, numpy as np, torch
D, outf = sys.argv[1:3]; MODE = sys.argv[3] if len(sys.argv) > 3 else 'p29'; IM = 248046
KS = (0, 1) if MODE == 'p29' else (0, 1, 2, 3); SETDESC = 'p26_math30 x seeds 0,1' if MODE == 'p29' else 'fresh120_p12 40-item subset x seeds 0-3'
rows = {}
for p in ('DG82', 'DW82'):
    fl = [f'{D}/acc29/G29_{p}_pm.jsonl'] if MODE == 'p29' else [f'{D}/acc12/{p}_pm.jsonl', f'{D}/acc12/{p}r_pm.jsonl']
    for f in fl:
        for l in open(f):
            r = json.loads(l); rows[(p, r['id'], r['k'])] = r
per = {}
for p in ('DG82', 'DW82'):
    for k in KS:
        tf = torch.load(f'{D}/gen/teacher_{"G29" if MODE == "p29" else "P37"}_{p}_k{k}.pt', map_location='cpu', weights_only=False)
        for i, id_ in enumerate(tf['ids']):
            ti = tf['top_ids'][tf['base'][i]:tf['base'][i + 1]]; tl = tf['top_lp'][tf['base'][i]:tf['base'][i + 1]].float(); r = rows[(p, id_, k)]
            g = torch.tensor(r['gen_ids']); L = len(g); assert ti.shape[0] == L, (ti.shape, L)
            hit = ti.long() == g[:, None]; lp = torch.where(hit, tl, torch.full_like(tl, 0.)).sum(1); present = hit.any(1)
            nll = torch.where(present, -lp, -tl[:, -1]).numpy(); pe = (tl.exp() * (ti.long() == IM)).sum(1).numpy()
            nb = L // 1000; blk = np.array([nll[b * 1000:(b + 1) * 1000].mean() for b in range(nb)])
            base = nll[:2000].mean() if L >= 2000 else np.nan; on = np.nan
            if L >= 3000:
                for b in range(2, nb):
                    if blk[b] > 2 * base: on = b * 1000; break
            per[(p, id_, k)] = dict(cap=bool(r['hit_cap']), n=L, nll=nll, pe=pe, blk=blk, f2k=nll[:2000].mean() if L >= 2000 else np.nan, first1k=nll[:1000].mean(), onset=on, absent=float((~present).float().mean()),
                nll_last2k=nll[-2000:].mean() if L >= 4000 else np.nan, nllall=nll.mean(), pe_mean_nonstop=pe.mean() if r['hit_cap'] else np.nan, pe_max_nonstop=pe.max() if r['hit_cap'] else np.nan)
keys = sorted({(i, k) for (p, i, k) in per if p == 'DG82'} & {(i, k) for (p, i, k) in per if p == 'DW82'})
out = []; o = lambda s='': (print(s), out.append(s))
se = lambda x: x.std(ddof=1) / len(x) ** .5
o(f'## B. on-policy teacher scoring ({SETDESC}; rows with n_gen>=512; paired pairs {len(keys)})')
for p in ('DG82', 'DW82'):
    v = [per[(p, i, k)] for (i, k) in keys]
    o(f'{p}: mean per-token teacher NLL (all tokens) {np.mean([x["nllall"] for x in v]):.4f}, first 1K {np.nanmean([x["first1k"] for x in v]):.4f}, first 2K {np.nanmean([x["f2k"] for x in v]):.4f}, absent-from-top128 {100*np.mean([x["absent"] for x in v]):.2f} %, rows with drift onset {sum(1 for x in v if not np.isnan(x["onset"]))}/{sum(1 for x in v if x["n"]>=3000)} (n>=3000)')
def pair(f, name, filt=None):
    x = []
    for (i, k) in keys:
        a, b = per[('DG82', i, k)], per[('DW82', i, k)]
        va, vb = f(a), f(b)
        if va is None or vb is None or np.isnan(va) or np.isnan(vb): continue
        if filt and not filt(a, b): continue
        x.append(va - vb)
    x = np.array(x, float)
    if len(x) > 1: o(f'- {name}: n {len(x)}, DG82 − DW82 = {x.mean():+.4g} ± {se(x):.3g} (z {x.mean()/se(x):+.1f})')
pair(lambda d: d['first1k'], 'teacher NLL of student tokens, first 1K (before drift)')
pair(lambda d: d['f2k'], 'teacher NLL of student tokens, first 2K (before drift)')
pair(lambda d: d['nllall'], 'teacher NLL, whole generation')
pair(lambda d: d['nll_last2k'], 'teacher NLL, last 2K (n>=4000)')
pair(lambda d: d['onset'], 'drift onset position (rows where both drift)')
pair(lambda d: float(not np.isnan(d['onset'])), 'has drift onset (0/1), rows with n>=3000 both', lambda a, b: a['n'] >= 3000 and b['n'] >= 3000)
pair(lambda d: d['pe_mean_nonstop'], 'teacher p(<|im_end|>) mean over positions, capped rows (both capped)')
pair(lambda d: d['pe_max_nonstop'], 'teacher p(<|im_end|>) max over positions, capped rows (both capped)')
# NLL by position block, paired
o('\n### per-1K-block teacher NLL (paired over rows with both having that block)')
o('| block (K tokens) | n | DG82 | DW82 | DG−DW ± SE |'); o('|---|---|---|---|---|')
for b in range(0, 16):
    xs = [(per[('DG82', i, k)]['blk'][b], per[('DW82', i, k)]['blk'][b]) for (i, k) in keys if len(per[('DG82', i, k)]['blk']) > b and len(per[('DW82', i, k)]['blk']) > b]
    if len(xs) < 5: continue
    a = np.array(xs); d = a[:, 0] - a[:, 1]; o(f'| {b}-{b+1} | {len(xs)} | {a[:,0].mean():.4f} | {a[:,1].mean():.4f} | {d.mean():+.4f} ± {se(d):.4f} |')
# split: rows where DW capped and DG not, etc.
o('\n### same-row split by who capped')
for lab, f in (('only DW82 capped', lambda a, b: b['cap'] and not a['cap']), ('only DG82 capped', lambda a, b: a['cap'] and not b['cap']), ('both capped', lambda a, b: a['cap'] and b['cap']), ('neither', lambda a, b: not a['cap'] and not b['cap'])):
    for name, g in (('NLL first 2K', lambda d: d['f2k']), ('NLL whole', lambda d: d['nllall'])):
        pair(g, f'{lab}: {name}', f)
open(outf, 'w').write('\n'.join(out))
