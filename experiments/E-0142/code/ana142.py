"""E-0142 p1 analysis. usage (cwd /SSD/actquant_rloop/E-0142, vllm venv python): ana142.py <result dir>
Reads out/{QQ,FF}_pm.jsonl, out/pu_{QQ,FF}.jsonl (score121 / finalize87; capped = 0) and the original P52DB7 rows. Writes ana.json and transcripts.md."""
import json, sys, math
import numpy as np
from transformers import AutoTokenizer
OUT = sys.argv[1]; T0 = 4096
tok = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16')
L = lambda f: {(r['id'], r['k']): r for r in map(json.loads, open(f))}
units = [tuple(u) for u in json.load(open('units.json'))]
A = {t: L(f'out/{t}_pm.jsonl') for t in ('QQ', 'FF')}
V = {t: L(f'out/pu_{t}.jsonl') for t in ('QQ', 'FF')}
A['orig'] = L('/SSD/actquant_rloop/E-0132/acc52/P52DB7_pm.jsonl'); V['orig'] = L('/SSD/actquant_rloop/E-0132/acc52/pu_P52DB7.jsonl')
assert all(u in A[t] and u in V[t] for t in A for u in units)
for u in units:
    for t in ('QQ', 'FF'):
        assert A[t][u]['preempted'] == 0 and A[t][u]['gen_ids'][:T0] == A['orig'][u]['gen_ids'][:T0]
val = {t: np.array([V[t][u]['value'] for u in units]) for t in A}
cap = {t: np.array([float(A[t][u]['hit_cap']) for u in units]) for t in A}
ids = np.array([u[0] for u in units]); items = sorted(set(ids))


def clustered(d, sel=None):
    """mean of d (points) with 95% CI clustered by MATH item: cluster-robust t interval and percentile cluster bootstrap."""
    sel = np.ones(len(d), bool) if sel is None else sel
    x, c = d[sel] * 100, ids[sel]; cl = sorted(set(c)); G = len(cl); n = len(x); m = x.mean()
    S = np.array([x[c == g].sum() for g in cl]); N = np.array([(c == g).sum() for g in cl])
    se = math.sqrt(G / (G - 1) * ((S - m * N) ** 2).sum()) / n if G > 1 else float('nan')
    df = max(G - 1, 1); tq = 1.959964 + 2.3723 / df + 2.82 / df ** 2      # t_{0.975, df} expansion (no scipy in the venv)
    h = tq * se if G > 1 else float('nan')
    rng = np.random.default_rng(0); ix = rng.integers(0, G, (20000, G)); b = S[ix].sum(1) / N[ix].sum(1)
    return dict(n=int(n), items=G, mean=float(m), se=float(se), ci=[float(m - h), float(m + h)], boot=[float(v) for v in np.percentile(b, [2.5, 97.5])])


def block(sel):
    r = dict(n=int(sel.sum()), items=len(set(ids[sel])))
    for t in ('QQ', 'FF', 'orig'):
        r[f'acc_{t}'] = float(val[t][sel].mean() * 100); r[f'cap_{t}'] = float(cap[t][sel].mean() * 100)
    r['FF-QQ'] = clustered(val['FF'] - val['QQ'], sel)
    r['QQ_only'] = int(((val['QQ'] == 1) & (val['FF'] == 0) & sel).sum()); r['FF_only'] = int(((val['FF'] == 1) & (val['QQ'] == 0) & sel).sum())
    return r


al = np.ones(len(units), bool)
res = dict(all=block(al))
res['QQ-orig'] = clustered(val['QQ'] - val['orig']); res['FF-orig'] = clustered(val['FF'] - val['orig'])
res['cap_FF-QQ'] = clustered(cap['FF'] - cap['QQ'])
res['seed'] = {k: block(np.array([u[1] == k for u in units])) for k in (6, 7)}
lv = np.array([A['orig'][u]['level'] for u in units])
res['level'] = {str(k): block(lv == k) for k in sorted(set(lv))}
ng = np.array([A['orig'][u]['n_gen'] for u in units]); hc = cap['orig'] == 1
res['orig_len'] = {name: block(s) for name, s in (('4k-8k', (ng <= 8192) & ~hc), ('8k-16k', (ng > 8192) & ~hc), ('capped-16k', hc)) if s.sum() > 1}
res['orig_preempted'] = int(sum(A['orig'][u]['preempted'] > 0 for u in units))
res['qq_first_diff_after_t0'] = [float(v) for v in np.percentile([A['QQ'][u]['same_prefix_after_t0'] for u in units], [10, 50, 90])]
res['qq_64_match_share'] = float(np.mean([A['QQ'][u]['same_prefix_after_t0'] >= 64 for u in units]) * 100)
res['qq_final_equal_orig_share'] = float(np.mean(val['QQ'] == val['orig']) * 100)
# state diagnostics at t0 (carried deployed state vs fp32 rebuild), per GDN layer
E = np.array([A['FF'][u]['state_err']['err'] for u in units]); R = np.array([A['FF'][u]['state_err']['ratio'] for u in units]); H = np.array([A['FF'][u]['state_err']['head'] for u in units])
res['state'] = dict(err_median=[float(v) for v in np.median(E, 0)], ratio_median=[float(v) for v in np.median(R, 0)], ratio_p90=[float(v) for v in np.percentile(R, 90, axis=0)],
                    share_ratio_gt10=[float(v) for v in (R > 10).mean(0) * 100], worst_head_mode=[int(np.bincount(H[:, l]).argmax()) for l in range(24)],
                    worst_head_mode_share=[float(np.bincount(H[:, l]).max() / len(units) * 100) for l in range(24)])
blow = R.max(1) > 10
res['state']['share_items_any_layer_gt10'] = float(blow.mean() * 100)
res['by_blowup'] = {name: block(s) for name, s in (('some layer >10x', blow), ('none >10x', ~blow)) if s.sum() > 1}
json.dump(res, open(f'{OUT}/ana.json', 'w'), indent=1)
json.dump([dict(id=u[0], k=u[1], level=A['orig'][u]['level'], orig_n_gen=A['orig'][u]['n_gen'], **{f'v_{t}': float(V[t][u]['value']) for t in A},
                **{f'n_{t}': A[t][u]['n_gen'] for t in ('QQ', 'FF')}) for u in units], open(f'{OUT}/units.json', 'w'))
# transcripts: first 5 (sorted by id) of each class, distinct items
pick = {}
for name, m in (('FF rescues (FF correct, QQ wrong)', (val['FF'] == 1) & (val['QQ'] == 0)), ('neither (both wrong)', (val['FF'] == 0) & (val['QQ'] == 0))):
    seen, P = set(), []
    for i in np.flatnonzero(m):
        if units[i][0] in seen: continue
        seen.add(units[i][0]); P.append(units[i])
        if len(P) == 5: break
    pick[name] = P
with open(f'{OUT}/transcripts.md', 'w') as f:
    f.write('# E-0142 p1 transcripts: first 200 tokens after t0 = 4096 (first 5 units by id per class)\n')
    for name, P in pick.items():
        f.write(f'\n## {name}\n')
        for u in P:
            f.write(f"\n### {u[0]} seed {u[1]} ({A['orig'][u]['level']}; gold {A['orig'][u]['gold']})\n")
            for t in ('QQ', 'FF'):
                r = A[t][u]
                f.write(f"\n**{t}** (n_gen {r['n_gen']}{', cap hit' if r['hit_cap'] else ''}, value {V[t][u]['value']:.0f})\n\n````text\n{tok.decode(r['gen_ids'][T0:T0 + 200], skip_special_tokens=False)}\n````\n")
print(json.dumps({k: res[k] for k in ('all', 'QQ-orig', 'seed', 'qq_first_diff_after_t0', 'qq_64_match_share')}, indent=1))
