"""E-0097 exec_5: merge shards -> results/scores/long_dnll.json; summary -> results/scores/long_dnll_summary.json + printed tables."""
import json, os, random, statistics as st, numpy as np
from scipy.stats import spearmanr
X = os.environ['E97']; rows = [json.loads(l) for k in (0, 1) for l in open(f'/SSD/actquant_rloop/E-0097/long/shard{k}.jsonl')]
key = lambda r: (r['layer_j'], r['part'], r['w'])
tr = sorted({r['trace'] for r in rows}); assert len(tr) == 48 and len(rows) == 2304, (len(tr), len(rows))
info = {}; per = {}
for r in rows: per.setdefault(key(r), {})[r['trace']] = r; info[r['trace']] = dict(id=r['id'], m=r['m'], hit_cap=r['hit_cap'])
comps = []
for k in sorted(per):
    v = [per[k][t]['dnll_long'] for t in tr]
    comps.append(dict(layer_j=k[0], layer=per[k][tr[0]]['layer'], part=k[1], w=k[2], mean=float(np.mean(v)), per_trace=v, mean_short1024=float(np.mean([per[k][t]['dnll_short'] for t in tr])),
                      mean_quarters=[float(np.mean([per[k][t]['quarters'][q] for t in tr])) for q in range(4)]))
json.dump(dict(traces=[dict(trace=t, **info[t]) for t in tr], comps=comps, note='dNLL = mean over all generated tokens of lp_fp - lp_q (nats/token), W4 packed, state fp32, other KV fp; per_trace in trace-index order'),
          open(f'{X}/results/scores/long_dnll.json', 'w'), indent=1)
D = {(c['layer_j'], c['part'], c['w']): c for c in comps}; S = {(c['layer_j'], c['part'], c['w']): c['mean'] for c in json.load(open(f'{X}/results/scores/short_kl.json'))['comps']}
out = {}; print('mean dNLL_long (nats/token x 1e-3) rows = layer j; per-trace SE in ()')
for w in (2, 3, 4):
    print('width', w)
    for j in range(8):
        print(j, *[f"{part}{1e3*D[(j,part,w)]['mean']:7.3f}({1e3*np.std(D[(j,part,w)]['per_trace'],ddof=1)/48**.5:.3f})" for part in 'KV'])
for w in (2, 3, 4):
    ks = [(j, p) for j in range(8) for p in 'KV']; lv = [D[(j, p, w)]['mean'] for j, p in ks]; sv = [S[(j, p, w)] for j, p in ks]
    rk = sorted(ks, key=lambda k: -D[(k[0], k[1], w)]['mean']); lay = [sum(D[(j, p, w)]['mean'] for p in 'KV') for j in range(8)]
    sp = spearmanr(lv, sv); rkl = sorted(range(8), key=lambda j: -lay[j]); sls = [sum(S[(j, p, w)] for p in 'KV') for j in range(8)]; spl = spearmanr(lay, sls)
    rs = random.Random(w); n = 48; top1 = {}; sps = []
    for _ in range(1000):
        b = [rs.randrange(n) for _ in range(n)]; m = {k: np.mean([D[(k[0], k[1], w)]['per_trace'][i] for i in b]) for k in ks}; top1[max(m, key=m.get)] = top1.get(max(m, key=m.get), 0) + 1
        sps.append(spearmanr([m[k] for k in ks], lv)[0])
    toprows = []
    for k in rk[:4]:
        v = np.array(D[(k[0], k[1], w)]['per_trace']); caps = np.array([info[t]['hit_cap'] for t in tr]); ms = np.array([info[t]['m'] for t in tr])
        toprows.append(dict(comp=k, mean=float(v.mean()), median=float(np.median(v)), sd=float(v.std(ddof=1)), frac_pos=float((v > 0).mean()), max_share=float(v.max() / v.sum()) if v.sum() > 0 else None,
                            top5_share=float(np.sort(v)[-5:].sum() / v.sum()) if v.sum() > 0 else None, mean_wo_top3=float(np.sort(v)[:-3].mean()), argmax_trace=int(np.argmax(v)), argmax_len=int(ms[np.argmax(v)]),
                            mean_capped=float(v[caps].mean()), mean_finished=float(v[~caps].mean()), corr_len=float(spearmanr(ms, v)[0])))
    out[w] = dict(rank=rk, layer_sum=lay, layer_rank=rkl, max_min_layer=max(lay) / min(lay) if min(lay) > 0 else None, top_layer_share=max(lay) / sum(lay), spearman_comp=[float(sp[0]), float(sp[1])], spearman_layer=[float(spl[0]), float(spl[1])],
                  boot_top1={str(k): v for k, v in top1.items()}, boot_mean_spearman=float(np.mean(sps)), top=toprows, n_neg_comps=sum(v < 0 for v in lv), se_median=float(np.median([np.std(D[(k[0], k[1], w)]['per_trace'], ddof=1) / 48 ** .5 for k in ks])))
    print('\nw', w, 'rank', rk[:6], '\n layer sum x1e3', [round(1e3 * x, 3) for x in lay], 'rank', rkl, 'max/min', out[w]['max_min_layer'], 'top share', round(out[w]['top_layer_share'], 3),
          '\n spearman comps (16) vs short_kl', [round(x, 3) for x in out[w]['spearman_comp']], 'layers (8)', [round(x, 3) for x in out[w]['spearman_layer']], 'boot top1', out[w]['boot_top1'], 'boot mean sp', round(out[w]['boot_mean_spearman'], 3),
          '\n neg comps', out[w]['n_neg_comps'], 'median per-comp SE x1e3', round(1e3 * out[w]['se_median'], 3))
    for t in toprows: print('  top', {k: (round(v, 5) if isinstance(v, float) else v) for k, v in t.items()})
json.dump(out, open(f'{X}/results/scores/long_dnll_summary.json', 'w'), indent=1, default=str)
