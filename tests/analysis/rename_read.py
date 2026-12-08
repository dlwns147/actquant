# 12-02 R17 reader (registered rule in PROJECT.md): per prompt and arm, with the identity prediction a (wrong, valid label) of class c:
# under each map k (1..3) the arm's new prediction p_k: SAME-STRING if p_k == a (and a != new gold) -> +1; SAME-CLASS if p_k == map_k(a) -> -1;
# else 0. Score = mean over k; prompts where the identity prediction is correct or invalid score 0 (common population: every distinct prompt).
# Primary: s0le - knapsack, task-equal mean, query-cluster bootstrap. Also: incidence of each transition, accuracy per map, and the old-vs-new
# name log-odds on the prompts where the stored arms erred (corroboration).
import json, glob, numpy as np
MAPS = json.load(open('save/rename/maps.json'))
from collections import defaultdict
rng = np.random.default_rng(0)
A = {}
for f in glob.glob('save/rename/Qwen3-8B_*.jsonl'):
    for x in map(json.loads, open(f)):
        A[(x['tag'], x['task'])] = {r['h']: r for r in x['recs']}
TASKS = ['icl_trec_coarse', 'icl_trec_fine', 'icl_banking77', 'icl_clinic150']
def maps_of(r):                                     # rebuild the label maps from (identity gold, mapped gold) is not enough -> use the stored preds
    return r['maps']
def score(r, task):
    m0 = r['maps'][0]; a = m0['pred']
    if m0['ok'] >= 1 or not a or not a.isdigit(): return 0.0, 0.0, 0.0
    M = MAPS[f"{task}|{r['h']}"]
    assert all(M[k][r['gold']] == r['maps'][k]['gold'] for k in range(4)), 'rebuilt map does not reproduce the probe map'
    if a not in M[0]: return 0.0, 0.0, 0.0                         # identity prediction is not a legal label of this prompt
    ss = sc = 0
    for k, mk in enumerate(r['maps'][1:], start=1):
        p = mk['pred']; b = M[k][a]                                   # b = new name of the class that a named under the identity
        if p == a and a != mk['gold']: ss += 1                       # SAME STRING persists (now a different class) and is wrong
        elif p == b and b != mk['gold']: sc += 1                     # SAME CLASS persists under its new name and is wrong
    n = len(r['maps']) - 1
    return (ss - sc) / n, ss / n, sc / n
out = {}
for tag in sorted({t for t, _ in A}):
    for task in TASKS:
        R = A.get((tag, task))
        if not R: continue
        out[(tag, task)] = {h: score(r, task) for h, r in R.items()}
        acc = [np.mean([r['maps'][k]['ok'] for r in R.values()]) for k in range(4)]
        print(f'{tag:10s} {task:16s} n {len(R):3d} acc identity {acc[0]:.3f} renamed {np.mean(acc[1:]):.3f} | same-string {np.mean([v[1] for v in out[(tag, task)].values()]):.3f} same-class {np.mean([v[2] for v in out[(tag, task)].values()]):.3f}')
for s_, k_, lab in (('s0le:6', 'finals:13', '5.762'), ('s0le:3', 'finals:7', '5.155')):
    tasks = [t for t in TASKS if (s_, t) in out and (k_, t) in out]
    if not tasks: continue
    H = {t: sorted(set(out[(s_, t)]) & set(out[(k_, t)])) for t in tasks}
    def stat(idx=None, j=0):
        return np.mean([np.mean([out[(s_, t)][h][j] - out[(k_, t)][h][j] for h in (H[t] if idx is None else [H[t][i] for i in idx[t]])]) for t in tasks])
    base = [stat(None, j) for j in range(3)]; bs = [[] for _ in range(3)]
    for _ in range(2000):
        idx = {t: rng.integers(0, len(H[t]), len(H[t])) for t in tasks}
        for j in range(3): bs[j].append(stat(idx, j))
    ci = [np.percentile(b, [2.5, 97.5]) for b in bs]
    print(f'{lab} s0le - knapsack ({len(tasks)} tasks): signed {base[0]:+.4f} [{ci[0][0]:+.4f}, {ci[0][1]:+.4f}] | same-string {base[1]:+.4f} [{ci[1][0]:+.4f}, {ci[1][1]:+.4f}] | same-class {base[2]:+.4f} [{ci[2][0]:+.4f}, {ci[2][1]:+.4f}]')
