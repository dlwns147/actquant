"""E-0048: packed (new) vs fake against the noise floor fake32 vs fake, per model x configuration, paired over the 32
prompts (same units). Prints a markdown table: agree / |dlp| / identical for new and fake32, the paired difference
new - fake32 with a 95% bootstrap CI (2000 resamples of prompts, seed 0), and whether the CI contains 0 or lies on the
favourable side ('within floor' = CI of the agree difference has upper >= 0 AND CI of the |dlp| difference has lower <= 0).
  python3 floor.py <results dir>"""
import json, os, random, sys
from collections import defaultdict

R = sys.argv[1]
V = defaultdict(dict)  # (model, config, metric) -> {(arm, unit): value}
for l in open(os.path.join(R, 'per_unit.jsonl')):
    r = json.loads(l)
    if r['group'] in ('new', 'fake32') and r['metric'] in ('tf_top1_agree', 'dlogp_abs_mean', 'greedy_identical'):
        V[(r['by']['model'], r['by']['config'], r['metric'])][(r['group'], r['unit'])] = r['value']
rng = random.Random(0)


def ci(d):
    n = len(d); bs = []
    for _ in range(2000):
        s = [d[rng.randrange(n)] for _ in range(n)]; bs.append(sum(s) / n)
    bs.sort()
    return sum(d) / n, bs[49], bs[1949]


keys = sorted({(m, c) for m, c, _ in V})
print('| model | config | agree new / fake32 | Δ agree [95% CI] | mean \\|Δlog p\\| new / fake32 | Δ \\|Δlog p\\| [95% CI] | identical new / fake32 | within floor |')
print('|---|---|---|---|---|---|---|---|')
cnt = defaultdict(int)
for m, c in keys:
    out = {}
    for met in ('tf_top1_agree', 'dlogp_abs_mean', 'greedy_identical'):
        d = V[(m, c, met)]
        units = sorted({u for (a, u) in d if (('new', u) in d and ('fake32', u) in d)})
        a = [d[('new', u)] for u in units]; b = [d[('fake32', u)] for u in units]
        out[met] = (sum(a) / len(a), sum(b) / len(b), ci([x - y for x, y in zip(a, b)]))
    ag, dl, idn = out['tf_top1_agree'], out['dlogp_abs_mean'], out['greedy_identical']
    within = ag[2][2] >= 0 and dl[2][1] <= 0
    cnt[(m, within)] += 1
    print(f'| {m} | {c} | {ag[0]:.4f} / {ag[1]:.4f} | {ag[2][0]:+.4f} [{ag[2][1]:+.4f}, {ag[2][2]:+.4f}] | {dl[0]:.4f} / {dl[1]:.4f} | '
          f'{dl[2][0]:+.4f} [{dl[2][1]:+.4f}, {dl[2][2]:+.4f}] | {idn[0]:.3f} / {idn[1]:.3f} | {"yes" if within else "NO"} |')
print('\nwithin floor per model: ' + ', '.join(f'{m}: {cnt[(m, True)]}/{cnt[(m, True)] + cnt[(m, False)]}' for m in sorted({k[0] for k in cnt})))
