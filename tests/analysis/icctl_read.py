# 12-01 read of the ICL CAUSAL CONTROLS (rules in PROJECT.md 12-01): trec mean, items = unique input hashes (clusters), paired 95 % bootstrap.
import os, csv, json, numpy as np
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0); TK = ('icl_trec_coarse', 'icl_trec_fine')
S0 = f'save/awq_table/2611231600_Qwen3-8B_{T}_s0le/m_helmet200_a100'; KN = f'save/awq_table/2611101700_Qwen3-8B_{T}_finals/m_helmet200_a100'
SW = f'save/awq_table/2612011430_Qwen3-8B_{T}_icswap'; CT = f'save/awq_table/2612011600_Qwen3-8B_{T}_icctl'
def load(D, i): return {t: {x['input_sha256']: x['score'] for x in map(json.loads, open(f'{D}/helmet_{i}_len16384/{t}.jsonl'))} for t in TK}
sw = {(r['budget'], r['part']): r['idx'] for r in csv.DictReader(open(SW + '/archs.csv'))}; ct = {(r['budget'], r['part']): r['idx'] for r in csv.DictReader(open(CT + '/archs.csv'))}
def diff(A, B, nb=4000):   # mean over the two tasks of mean(B - A) over common hashes; bootstrap hashes within task
    ks = {t: sorted(set(A[t]) & set(B[t])) for t in TK}; d = {t: np.array([B[t][k] - A[t][k] for k in ks[t]]) * 100 for t in TK}
    est = np.mean([d[t].mean() for t in TK]); bs = [np.mean([d[t][rng.integers(0, len(d[t]), len(d[t]))].mean() for t in TK]) for _ in range(nb)]
    return est, np.percentile(bs, [2.5, 97.5]), bs
for b, kb, B in (('3', '7', '5.155'), ('6', '13', '5.762')):
    s0, kn = load(S0, b), load(KN, kb); Y = {'s0le': s0, 'knap': kn}
    Y['mlpW'] = load(SW + '/m_helmet200_a100', sw[(B, 'mlpW')]); Y['attW'] = load(SW + '/m_helmet200_a100', sw[(B, 'attW')])
    for p in ('rev_mlpW', 'only_gate', 'only_up', 'only_down', 'attW+mlpW'):
        f = f'{CT}/m_helmet200_a100/helmet_{ct[(B, p)]}_len16384'
        if os.path.exists(f + '/icl_trec_fine.jsonl'): Y[p] = load(CT + '/m_helmet200_a100', ct[(B, p)])
    print(f'== {B}: trec mean ' + ' '.join(f'{k} {np.mean([100*np.mean(list(v[t].values())) for t in TK]):.1f}' for k, v in Y.items()))
    full, _, fb = diff(s0, Y['mlpW'])
    if 'rev_mlpW' in Y:
        e, ci, _ = diff(kn, Y['rev_mlpW']); print(f'  (a) rev_mlpW - knapsack {e:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] {"donor effect transfers" if ci[1] < 0 else "not shown"}')
    for p in ('only_gate', 'only_up', 'only_down'):
        if p in Y:
            e, ci, _ = diff(s0, Y[p]); print(f'  (b) {p:9s} - s0le {e:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] = {e / full:+.2f} of the full MLP swap ({full:+.2f}) {"CARRIES >= half" if ci[0] > 0 and e >= 0.5 * full else ""}')
    if 'attW+mlpW' in Y:
        _, _, a1 = diff(s0, Y['attW+mlpW']); _, _, a2 = diff(s0, Y['attW']); e = np.mean(a1) - np.mean(a2) - np.mean(fb)
        I = np.array(a1) - np.array(a2) - np.array(fb)   # same-seed bootstraps are independent draws; approximate CI
        print(f'  (c) interaction I = Y(att+mlp) - Y(att) - Y(mlp) + Y(s0le) {diff(s0, Y["attW+mlpW"])[0] - diff(s0, Y["attW"])[0] - full:+.2f} (approx. CI [{np.percentile(I, 2.5):+.2f}, {np.percentile(I, 97.5):+.2f}])')
