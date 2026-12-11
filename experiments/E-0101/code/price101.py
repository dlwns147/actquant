"""E-0101 step 1 + 4 (CPU, tiny): count items >=16K input that fit a 32K decode cap, and price the paired comparisons.
Reads E-0099 manifest.json (read-only). Writes results/count.json and results/pricing.md."""
import json, math
M = json.load(open('experiments/E-0099/results/probes/manifest.json'))['cells']
Z, ZB = 1.96, 0.8416
out = {}
for cell, v in M.items():
    it = v.get('items')
    if not it or not isinstance(it[0], dict) or 'n_in' not in it[0] or cell.split('|')[1].startswith('he_'): continue
    m, t = cell.split('|')
    lim = v['limit']
    ge = [i for i in it if i['n_in'] >= 16384]
    fit = [i for i in ge if i['n_in'] + 32768 <= lim]
    out[cell] = dict(limit=lim, think=v['think'][0], cap=v['cap'][0], n_pool=len(it), ge16k=len(ge), ge16k_fit32k=len(fit),
                     docs_fit=len({i['doc'] for i in fit}), nin_min_max=[min(i['n_in'] for i in it), max(i['n_in'] for i in it)])
json.dump(out, open('experiments/E-0101/results/count.json', 'w'), indent=1)
L = ['| cell | ctx limit | thinking | cap | pool | >=16K | >=16K and n_in+32768<=limit | docs |', '|---|---|---|---|---|---|---|---|']
for c, r in out.items():
    if r['ge16k']: L.append(f"| {c} | {r['limit']} | {r['think']} | {r['cap']} | {r['n_pool']} | {r['ge16k']} | {r['ge16k_fit32k']} | {r['docs_fit']} |")
def hw(n, d, delta=0.0): return 100 * Z * math.sqrt(max(d - delta**2, 0) / n)
def n_ni(d, margin=0.02): return math.ceil(Z**2 * d / margin**2)
def n_sup(d, delta=0.05): return math.ceil((Z + ZB)**2 * (d - delta**2) / delta**2)
L += ['', 'Paired binary outcomes, var(mean diff) = (d - delta^2)/n, d = discordant share. 95% two-sided half-width at a tie (points):', '',
      '| n | d=2% | 5% | 7.3% | 10% | 15% | 20% |', '|---|---|---|---|---|---|---|']
for n in (48, 89, 159, 300, 700, 960):
    L.append(f'| {n} | ' + ' | '.join(f'{hw(n, d):.2f}' for d in (.02, .05, .073, .10, .15, .20)) + ' |')
L += ['', 'Items needed (n): KVTuner non-inferiority (tie, lower bound >= -2) and PM-KVQ superiority (+5, 80% power):', '',
      '| d | n for NI -2 | n for +5 superiority |', '|---|---|---|']
for d in (.02, .05, .073, .10, .15, .20, .25):
    L.append(f'| {d:.3f} | {n_ni(d)} | {n_sup(d)} |')
L.append(f'\nLargest d at which a tie clears -2 with n items: d_max = (0.02/1.96)^2 n -> n=89: {100*(0.02/Z)**2*89:.2f}%, n=700: {100*(0.02/Z)**2*700:.2f}%, n=960: {100*(0.02/Z)**2*960:.2f}%.')
open('experiments/E-0101/results/pricing.md', 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
