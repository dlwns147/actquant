"""E-0128 p29 step 5: free-running divergence DG82 vs DW82 on p26_math30 (2 seeds). Input dir p29/ pulled locally: acc29/G29_*_pm.jsonl, gen/teacher_G29_<plan>_k<k>.pt, gen/traces_*.json.
per row: hit_cap, n_gen, first position where a 64-token n-gram repeats an earlier 64-gram, teacher (bf16 W16) P(student token) and P(<|im_end|>) over the last 512 tokens before the end (top-128 only; absent = counted as 0 and reported)."""
import json, sys, numpy as np, torch
D = sys.argv[1]; IM_END = 248046; N = 64
def first_repeat(g):
    seen = {}
    for t in range(N, len(g) + 1):
        k = tuple(g[t - N:t])
        if k in seen and seen[k] <= t - N: return t - N   # position where the repeated window starts (second occurrence)
        seen.setdefault(k, t - N)
    return None
rows = {}
for p in ('DG82', 'DW82'):
    for l in open(f'{D}/acc29/G29_{p}_pm.jsonl'):
        r = json.loads(l); rows[(p, r['id'], r['k'])] = r
T = {}
for p in ('DG82', 'DW82'):
    for k in (0, 1):
        try:
            tf = torch.load(f'{D}/gen/teacher_G29_{p}_k{k}.pt', map_location='cpu', weights_only=False)
            for i, id_ in enumerate(tf['ids']): T[(p, id_, k)] = (tf['top_ids'][tf['base'][i]:tf['base'][i + 1]], tf['top_lp'][tf['base'][i]:tf['base'][i + 1]])
        except FileNotFoundError: print('no teacher', p, k)
out = []; o = lambda s='': (print(s), out.append(s))
keys = sorted({(i, k) for (p, i, k) in rows}); per = {}
for p in ('DG82', 'DW82'):
    for (i, k) in keys:
        r = rows[(p, i, k)]; g = r['gen_ids']; fr = first_repeat(g); d = dict(cap=r['hit_cap'], n=r['n_gen'], rep=fr, rep_frac=(None if fr is None else 1 - fr / len(g)))
        if (p, i, k) in T:
            ti, tl = T[(p, i, k)]; L = len(g); a = max(0, L - 512); gi = torch.tensor(g[a:L])
            hit = (ti[a:L] == gi[:, None]); pn = torch.where(hit, tl[a:L].exp(), torch.zeros(())).sum(1); pe = torch.where(ti[a:L] == IM_END, tl[a:L].exp(), torch.zeros(())).sum(1)
            d.update(p_next=float(pn.mean()), nll_next=float(-torch.log(pn.clamp_min(1e-6)).mean()), p_eos=float(pe.mean()), p_eos_max=float(pe.max()), eos_in_top=float((ti[a:L] == IM_END).any(1).float().mean()), absent=float((~hit.any(1)).float().mean()))
        per[(p, i, k)] = d
o('## rows: per plan (60 = 30 items x 2 seeds)')
for p in ('DG82', 'DW82'):
    v = [per[(p, i, k)] for (i, k) in keys]; capn = sum(x['cap'] for x in v); rp = [x for x in v if x['rep'] is not None]
    o(f'{p}: n {len(v)}, cap hit {capn} ({100*capn/len(v):.1f} %), mean n_gen {np.mean([x["n"] for x in v]):.0f}, rows with a 64-gram repeat {len(rp)}, of cap-hit rows with repeat {sum(1 for x in v if x["cap"] and x["rep"] is not None)}/{capn}; of non-cap rows with repeat {sum(1 for x in v if (not x["cap"]) and x["rep"] is not None)}/{len(v)-capn}')
    c = [x for x in v if x['cap'] and 'p_next' in x]
    if c: o(f'   cap-hit rows (teacher-scored, last 512 before cap): P_teacher(student token) {np.mean([x["p_next"] for x in c]):.3f}, mean NLL of student token {np.mean([x["nll_next"] for x in c]):.3f}, P_teacher(EOS) mean {np.mean([x["p_eos"] for x in c]):.2e} max-in-window mean {np.mean([x["p_eos_max"] for x in c]):.2e}, absent-from-top128 {np.mean([x["absent"] for x in c]):.3f}; median first-repeat pos of cap rows {np.median([x["rep"] for x in c if x["rep"] is not None]) if any(x["rep"] is not None for x in c) else None}')
o('\n## paired DG82 - DW82 per (item, seed); SE over 60 pairs')
def pair(f, name, filt=None):
    x = []
    for (i, k) in keys:
        a, b = per[('DG82', i, k)], per[('DW82', i, k)]
        try: va, vb = f(a), f(b)
        except KeyError: continue
        if va is None or vb is None: continue
        if filt and not filt(a, b): continue
        x.append(va - vb)
    x = np.array(x, float)
    if len(x) > 1: o(f'{name}: n {len(x)}, mean {x.mean():+.4g} ± {x.std(ddof=1)/np.sqrt(len(x)):.3g}')
pair(lambda d: float(d['cap']), 'cap hit (0/1)'); pair(lambda d: d['n'], 'n_gen')
pair(lambda d: d['rep'], 'first 64-gram repeat position (both repeat)', lambda a, b: a['rep'] is not None and b['rep'] is not None)
pair(lambda d: float(d['rep'] is not None), 'has 64-gram repeat (0/1)')
pair(lambda d: d['p_next'], 'P_teacher(student next token), last 512 (all rows)'); pair(lambda d: d['nll_next'], 'NLL_teacher(student next token), last 512')
pair(lambda d: d['p_eos'], 'P_teacher(EOS), mean over last 512'); pair(lambda d: d['p_eos_max'], 'P_teacher(EOS), max over last 512'); pair(lambda d: d['p_eos'], 'P_teacher(EOS) mean, rows where either capped', lambda a, b: a['cap'] or b['cap']); pair(lambda d: d['nll_next'], 'NLL_teacher, rows where either capped', lambda a, b: a['cap'] or b['cap'])
o('\n## per-row table (cap, n_gen, first repeat, p_next, p_eos)')
o('| item | k | DG82 cap/n/rep/p_next/p_eos | DW82 cap/n/rep/p_next/p_eos |'); o('|---|---|---|---|')
f = lambda d: f'{int(d["cap"])}/{d["n"]}/{d["rep"]}/{d.get("p_next", float("nan")):.2f}/{d.get("p_eos", float("nan")):.1e}'
for (i, k) in keys:
    a, b = per[('DG82', i, k)], per[('DW82', i, k)]
    if a['cap'] or b['cap']: o(f'| {i} | {k} | {f(a)} | {f(b)} |')
open(f'{D}/step5.md', 'w').write('\n'.join(out))
