# 11-26 WINNER'S CURSE / OVERFIT-TO-SEARCH-DOCUMENTS CHECK (zero GPU; stored rows save/multimetric/Qwen3-8B.jsonl, job 1598242's pool).
# Our pick at each budget is the lowest J of ~10^4 configs on the 16 search documents; the knapsack's is not selected on them. If our
# J advantage over the knapsack is partly selection on those documents (optimizer's curse, Smith & Winkler 2006), it must SHRINK on
# documents the search never saw. Per budget: 100 ln(J_ours / J_knapsack) on the search documents (gov 4K) and on three unseen sources
# (wikitext2 4K, c4 4K, gov_report 16K, 16 / 16 / 8 documents), 95 % CI by document bootstrap (paired: same documents both configs).
import json, glob, csv, numpy as np
R = {r['who']: r['idx'] for r in csv.DictReader(open(glob.glob('save/awq_table/2611262200_Qwen3-8B_*_wcur/archs.csv')[0]))}   # ours + knapsack, one run (wcurg job)
B = [r['budget'] for r in csv.DictReader(open(glob.glob('save/awq_table/2611231600_Qwen3-8B_*_s0le/archs.csv')[0]))]
KN = ['knapsack_b0', 'knap_3', 'knap_5', 'knapsack_b3', 'knapsack_b4', 'knap_11', 'knapsack_b6', 'knap_15', 'knap_17', 'knap_19']
OU = ['ours_s0le_b0', 's0le_1', 's0le_2', 'ours_s0le_b3', 'ours_s0le_b4', 's0le_5', 'ours_s0le_b6', 's0le_7', 's0le_8', 's0le_9']
D = {}
for l in open('save/multimetric/Qwen3-8B_wcur.jsonl'):
    d = json.loads(l); D[str(d['idx'])] = d['src']
SRC = ['chat:gov_report', 'wikitext2', 'c4', 'gov16k']; rng = np.random.default_rng(0); acc = {s: [] for s in SRC}
print('== Qwen3: 100 ln(J ours / J knapsack) per source [95 % document bootstrap]; negative = ours lower J')
print('  budget  | ' + ' | '.join(f'{s:>24s}' for s in ['search docs (gov 4K)', 'wikitext2', 'c4', 'gov 16K']))
for b, k, o in zip(B, KN, OU):
    if R.get(k) not in D or R.get(o) not in D: print(f'  {b}: missing'); continue
    cells = []
    for s in SRC:
        jo, jk = np.array(D[R[o]][s]['jsd']), np.array(D[R[k]][s]['jsd']); n = len(jo)
        est = 100 * np.log(jo.mean() / jk.mean()); acc[s].append(est)
        bs = [100 * np.log(jo[i].mean() / jk[i].mean()) for i in (rng.integers(0, n, n) for _ in range(2000))]
        cells.append(f'{est:+7.1f} [{np.percentile(bs, 2.5):+6.1f},{np.percentile(bs, 97.5):+6.1f}]')
    print(f'  {b}   | ' + ' | '.join(f'{c:>24s}' for c in cells))
print('  median  | ' + ' | '.join(f'{np.median(acc[s]):+24.1f}' for s in SRC))
print('RULE (written before the read): winner\'s curse matters if the median unseen-source gap is less negative than the search-document gap by more than half of it.')
