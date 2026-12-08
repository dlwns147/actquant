# 12-01 (user: all budgets, all tasks, generated tokens, logits -- never the average alone): knapsack - s0le at EVERY budget x task, HELMET-200 where
# it exists (4.548 / 5.155 / 5.357 / 5.762), else HELMET-50; LongBench 16K full. Per cell: score diff + 95 % paired CI (Holm over 18 tasks within
# a budget, * if < 0.05), mean generated-token difference, and output types of the items that flip. Writes save/rule/all_budget_task_tokens.json.
import os, re, json, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0)
S0 = f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le'; KN = f'save/awq_table/2611101700_Qwen3-8B_{T}_finals'
BUD = ['4.548', '4.750', '4.953', '5.155', '5.357', '5.560', '5.762', '5.964', '6.166', '6.368']
TK = ['H:json_kv', 'H:kilt_nq', 'H:kilt_triviaqa', 'H:kilt_hotpotqa', 'H:kilt_popqa', 'H:msmarco_rerank_psg', 'H:icl_trec_coarse', 'H:icl_trec_fine', 'H:icl_banking77', 'H:icl_clinic150',
      'L:qasper', 'L:trec', 'L:triviaqa', 'L:samsum', 'L:qmsum', 'L:multi_news', 'L:lcc', 'L:repobench-p']
def otype(s):
    s = s.strip(); w = s.split()
    if not s: return 'empty'
    if len(w) >= 12 and len(set(zip(w, w[1:], w[2:]))) < 0.5 * (len(w) - 2): return 'repeat'
    if re.search(r'\[answer\]', s): return 'placeholder'
    if re.search(r'unanswerable|cannot be answered|not mentioned', s, re.I): return 'abstain'
    return 'other'
def load(D, i, t, h200):
    hd = 'm_helmet200_a100' if h200 else 'm_helmet50_a100'
    f = f'{D}/{hd}/helmet_{i}_len16384/{t[2:]}.jsonl' if t[0] == 'H' else f'{D}/m_lb16k_a100/longbench_{i}/pred/{t[2:]}.jsonl'
    if not os.path.exists(f): return None
    return {x['input_sha256']: (100 * float(x['score']), x.get('generated_tokens', 0), str(x.get('output', x.get('pred', '')))) for x in map(json.loads, open(f)) if 'score' in x}
OUT = {}
for b in range(10):
    h200 = os.path.exists(f'{S0}/m_helmet200_a100/helmet_{b}_len16384') and os.path.exists(f'{KN}/m_helmet200_a100/helmet_{2 * b + 1}_len16384')
    rows = []
    for t in TK:
        a, k = load(S0, b, t, h200), load(KN, 2 * b + 1, t, h200)
        if a is None or k is None: rows.append(None); continue
        ks = sorted(set(a) & set(k)); d = np.array([k[x][0] - a[x][0] for x in ks]); dt = np.array([k[x][1] - a[x][1] for x in ks])
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]); lo, hi = np.percentile(bs, [2.5, 97.5]); p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        kw, sw = {}, {}
        for x in ks:
            if k[x][0] > a[x][0] + 50: kw[otype(a[x][2])] = kw.get(otype(a[x][2]), 0) + 1
            if a[x][0] > k[x][0] + 50: sw[otype(k[x][2])] = sw.get(otype(k[x][2]), 0) + 1
        rows.append(dict(task=t, n=len(ks), s0le=float(np.mean([a[x][0] for x in ks])), knap=float(np.mean([k[x][0] for x in ks])), d=float(d.mean()), lo=float(lo), hi=float(hi), p=float(p),
                         dtok=float(dt.mean()), tok_s0le=float(np.mean([a[x][1] for x in ks])), knap_only=kw, s0le_only=sw))
    ok = [r for r in rows if r]; order = sorted(range(len(ok)), key=lambda i: ok[i]['p']); run = 0
    for r_, i in enumerate(order): run = max(run, min(1, (len(ok) - r_) * ok[i]['p'])); ok[i]['holm'] = run
    OUT[BUD[b]] = dict(helmet='200' if h200 else '50', rows=rows)
json.dump(OUT, open('save/rule/all_budget_task_tokens.json', 'w'))
print('knapsack - s0le score per task x budget (* Holm < 0.05; HELMET-200 at budgets marked +, else HELMET-50)')
print(f'{"task":20s}' + ''.join(f'{B + ("+" if OUT[B]["helmet"] == "200" else " "):>9s}' for B in BUD))
for j, t in enumerate(TK):
    print(f'{t[2:]:20s}' + ''.join((f'{OUT[B]["rows"][j]["d"]:+7.1f}{"*" if OUT[B]["rows"][j]["holm"] < 0.05 else " "} ' if OUT[B]['rows'][j] else '     -   ') for B in BUD))
print('\nmean generated-token difference (knapsack - s0le) per task x budget')
for j, t in enumerate(TK):
    print(f'{t[2:]:20s}' + ''.join((f'{OUT[B]["rows"][j]["dtok"]:+8.1f} ' if OUT[B]['rows'][j] else '     -   ') for B in BUD))
print('\nflipped items with a NON-ordinary losing output (empty / repeat / placeholder / abstain), per budget: knapsack-only-right (s0le output types) | s0le-only-right (knapsack output types)')
for B in BUD:
    kw, sw = {}, {}
    for r in OUT[B]['rows']:
        if not r: continue
        for k_, v in r['knap_only'].items(): kw[k_] = kw.get(k_, 0) + v
        for k_, v in r['s0le_only'].items(): sw[k_] = sw.get(k_, 0) + v
    print(f'  {B}: {kw} | {sw}')
