# 11-28 (zero GPU) FAILURE TYPES BEHIND EQUAL-J RULER DIFFERENCES (Qwen3 pool, 86 configs, m_ruler16k_pro seed 0). Per item: recall = share of
# references found; INTRUSION = a value of the reference format (7-digit number for niah, token for vt / cwe / fwe) not among references; LOOP =
# a line repeated >= 3 times; per answer token: mean chosen-token margin (top-1 minus top-2 logp, stored topk). Per config: rates per family. Then
# within equal-memory pairs (1 %) that J calls tied (|ln J ratio| <= 0.05): which failure type moves with which part (origin correlation of the
# pair differences, config bootstrap). Designs the next metric from the mechanism; nothing here is a selection rule.
import os, sys, json, csv, re, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/dopt_design.py').read(); exec(src[src.index('from utils.func import get_net_info'):src.index('B = [')])
FAM = {'niah': [f'niah_{x}' for x in ('multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery', 'single_1', 'single_2', 'single_3')], 'vt': ['ruler_vt'], 'aggr': ['ruler_cwe', 'ruler_fwe'], 'qa': ['ruler_qa_squad', 'ruler_qa_hotpot']}
J = {(x['dir'], str(x['idx'])): np.mean(x['src']['chat:gov_report']['jsd']) for x in map(json.loads, open(f'save/multimetric/{m}.jsonl'))}
def typ(x, fam):
    p, refs = x['prediction'], [str(r) for r in x['references']]; low = p.lower()
    rec = np.mean([r.lower() in low for r in refs])
    if fam == 'niah': cand = set(re.findall(r'\b\d{5,8}\b', p)); intr = len(cand - set(refs)) > 0
    elif fam in ('vt', 'aggr'): cand = set(w.lower() for w in re.findall(r'[A-Za-z]{3,}', p)) if fam == 'aggr' else set(re.findall(r'\b[A-Z]{5}\b', p)); intr = (len(cand - set(r.lower() if fam == 'aggr' else r for r in refs)) > (3 if fam == 'aggr' else 0))
    else: intr = False
    lines = [l.strip() for l in p.split('\n') if l.strip()]; loop = any(lines.count(l) >= 3 for l in set(lines))
    mg = np.mean([t['margin'] for t in x.get('topk', [])]) if x.get('topk') else np.nan
    return rec, intr, loop, mg, x['generated_tokens']
rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        f = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = key(a)
        if k in seen or (D, r['idx']) not in J or not os.path.exists(f) or (r.get('who') or '').startswith(('knap', 'grid')): continue
        seen.add(k); per = {fm: [] for fm in FAM}; inv = {t: fm for fm, ts in FAM.items() for t in ts}
        for x in map(json.loads, open(f)):
            if x['task'] in inv: per[inv[x['task']]].append(typ(x, inv[x['task']]) + (float(x['score']),))
        F = {}
        for fm, v in per.items():
            v = np.array(v, dtype=float); F.update({f'{fm}_score': 100 * v[:, 5].mean(), f'{fm}_recall': 100 * v[:, 0].mean(), f'{fm}_intr': 100 * v[:, 1].mean(), f'{fm}_loop': 100 * v[:, 2].mean(), f'{fm}_margin': np.nanmean(v[:, 3]), f'{fm}_len': v[:, 4].mean()})
        p = parts(a); rows.append(dict(mem=mem(a), lnJ=np.log(J[(D, r['idx'])]), attW=p[0], mlpW=p[1], Kb=p[2], Vb=p[3], Kk=p[4], Vk=p[5], **F))
n = len(rows); keys = list(rows[0]); V = {k: np.array([r[k] for r in rows]) for k in keys}
print(f'== {m}: {n} configs; pool means: ' + ' '.join(f'{k} {V[k].mean():.1f}' for k in keys if k.endswith(('_score', '_intr', '_loop'))))
pr = [(i, j) for i in range(n) for j in range(i + 1, n) if abs(V['mem'][i] - V['mem'][j]) / V['mem'][i] < 0.01 and abs(V['lnJ'][i] - V['lnJ'][j]) <= 0.05]
A, B = np.array(pr).T; print(f'  {len(pr)} equal-memory J-tied pairs over {len(set(A) | set(B))} configs')
oc = lambda x, y: (x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum() + 1e-12)
rng = np.random.default_rng(0); P = ['attW', 'mlpW', 'Kb', 'Vb', 'Kk', 'Vk']
for fm in FAM:
    for t in ('score', 'recall', 'intr', 'loop', 'margin', 'len'):
        y = V[f'{fm}_{t}']; dy = y[A] - y[B]; s = f'  {fm:4s} {t:6s} rms d {np.sqrt((dy ** 2).mean()):6.2f} |'
        for q in P:
            dx = V[q][A] - V[q][B]; bs = []
            for _ in range(300):
                w = np.bincount(rng.integers(0, n, n), minlength=n); ww = w[A] * w[B]; bs.append(oc(dx * np.sqrt(ww), dy * np.sqrt(ww)))
            lo, hi = np.percentile(bs, [2.5, 97.5]); s += f' {q} {oc(dx, dy):+.2f}{"*" if lo > 0 or hi < 0 else " "}'
        print(s)
