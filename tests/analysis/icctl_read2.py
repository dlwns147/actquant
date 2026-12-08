# 12-01 icctl read v2 (Codex R2c fixes): one common item set (unique input hashes present in EVERY config, duplicates checked for
# consistency), ONE joint cluster bootstrap applied to all configs -> rule (a) CI, rule (b) CI of G_single - 0.5 G_MLP, rule (c) interaction CI.
import csv, json, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0); TK = ('icl_trec_coarse', 'icl_trec_fine'); NB = 4000
S0 = f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le/m_helmet200_a100'; KN = f'save/awq_table/2611101700_Qwen3-8B_{T}_finals/m_helmet200_a100'
SW = f'save/awq_table/2612011430_Qwen3-8B_{T}_icswap'; CT = f'save/awq_table/2612011600_Qwen3-8B_{T}_icctl'
def load(D, i):
    o = {}
    for t in TK:
        o[t] = {}; bad = 0
        for x in map(json.loads, open(f'{D}/helmet_{i}_len16384/{t}.jsonl')):
            k = x['input_sha256']
            if k in o[t] and o[t][k] != x['score']: bad += 1
            o[t][k] = x['score']
        assert bad == 0, f'inconsistent duplicate scores in {D} {i} {t}'
    return o
sw = {(r['budget'], r['part']): r['idx'] for r in csv.DictReader(open(SW + '/archs.csv'))}; ct = {(r['budget'], r['part']): r['idx'] for r in csv.DictReader(open(CT + '/archs.csv'))}
for b, kb, B in (('3', '7', '5.155'), ('6', '13', '5.762')):
    Y = {'s0le': load(S0, b), 'knap': load(KN, kb), 'mlpW': load(SW + '/m_helmet200_a100', sw[(B, 'mlpW')]), 'attW': load(SW + '/m_helmet200_a100', sw[(B, 'attW')])}
    for p in ('rev_mlpW', 'only_gate', 'only_up', 'only_down', 'attW+mlpW'): Y[p] = load(CT + '/m_helmet200_a100', ct[(B, p)])
    ks = {t: sorted(set.intersection(*[set(Y[c][t]) for c in Y])) for t in TK}
    M = {c: {t: np.array([Y[c][t][k] for k in ks[t]]) * 100 for t in TK} for c in Y}
    idx = [{t: rng.integers(0, len(ks[t]), len(ks[t])) for t in TK} for _ in range(NB)]
    def stat(f):   # f(config means dict) -> scalar; point + joint-bootstrap CI
        pt = f({c: np.mean([M[c][t].mean() for t in TK]) for c in M})
        bs = np.array([f({c: np.mean([M[c][t][ix[t]].mean() for t in TK]) for c in M}) for ix in idx])
        return pt, np.percentile(bs, [2.5, 97.5])
    print(f'== {B}: common unique items coarse {len(ks["icl_trec_coarse"])} fine {len(ks["icl_trec_fine"])}; trec mean ' + ' '.join(f'{c} {np.mean([M[c][t].mean() for t in TK]):.1f}' for c in M))
    e, ci = stat(lambda m: m['rev_mlpW'] - m['knap']); print(f'  (a) rev_mlpW - knapsack {e:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]')
    for p in ('only_gate', 'only_up', 'only_down'):
        e, ci = stat(lambda m, p=p: m[p] - m['s0le']); h, hci = stat(lambda m, p=p: (m[p] - m['s0le']) - 0.5 * (m['mlpW'] - m['s0le']))
        print(f'  (b) {p:9s} - s0le {e:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | G - 0.5 G_MLP {h:+.2f} [{hci[0]:+.2f}, {hci[1]:+.2f}]')
    e, ci = stat(lambda m: (m['only_gate'] + m['only_up'] + m['only_down'] - 3 * m['s0le']) - (m['mlpW'] - m['s0le'])); print(f'  sum of singles - full MLP swap {e:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] (projection additivity check)')
    e, ci = stat(lambda m: m['attW+mlpW'] - m['attW'] - m['mlpW'] + m['s0le']); print(f'  (c) interaction I {e:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]')
