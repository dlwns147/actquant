"""E-0169 p2: apply the frozen rule (rule169.json) to out/{ctl,a1}_{short,long}_<cand>_s{1,2}.jsonl. usage: select169.py ctl|a1 [--partial]. Needs the prompts of every part; --partial uses the prompts present in all 16 files.
Statistic = prompt-mean (over prompts) of the 2-seed mean of 'no </think>'. Paired SE vs DB7 = SE of the per-prompt difference. Tie-break Eq. 8 then name (Eq. 8 values only read if a tie occurs; none supplied here -> name)."""
import json, sys, glob, math
sel = sys.argv[1]; P = '/SSD/actquant_rloop/E-0169/p2/out'
C = ['DB7', 'B1', 'a', 'b', 'c', 'd', 'HX1017', 'G7']
miss = {c: {} for c in C}
for c in C:
    for s in (1, 2):
        for part in (('short_', 'long_') if sel == 'ctl' else ('',)):   # a1 ran as one file per candidate and seed
            try:
                for l in open(f'{P}/{sel}_{part}{c}_s{s}.jsonl'):
                    r = json.loads(l); miss[c].setdefault(r['idx'], {})[s] = 0 if r['think_end'] else 1
            except FileNotFoundError: pass
ids = set.intersection(*[{i for i, v in miss[c].items() if len(v) == 2} for c in C])
print('prompts complete in all 16 files:', len(ids))
if len(ids) < 512 and '--partial' not in sys.argv: sys.exit('incomplete: pass --partial to use the prompts present')
ids = sorted(ids); f = {c: [sum(miss[c][i].values()) / 2 for i in ids] for c in C}
out = {}
for c in C:
    m = sum(f[c]) / len(ids); d = [a - b for a, b in zip(f[c], f['DB7'])]; md = sum(d) / len(d)
    se = math.sqrt(sum((x - md) ** 2 for x in d) / (len(d) - 1) / len(d)) if c != 'DB7' else 0.0
    ps = {s: sum(miss[c][i][s] for i in ids) / len(ids) for s in (1, 2)}
    out[c] = dict(stat=m, paired_diff_vs_DB7=md, paired_se=se, per_seed=ps); print(f'{c:7s} {m:.5f} diff-vs-DB7 {md:+.5f} SE {se:.5f} seeds {ps[1]:.5f} {ps[2]:.5f}')
best = sorted(C, key=lambda c: (out[c]['stat'], c)); print('winner (ties by name; Eq. 8 not applied unless tied):', best[0], 'next', best[1], 'gap', out[best[1]]['stat'] - out[best[0]]['stat'])
json.dump(out, open(f'/SSD/actquant_rloop/E-0169/p2/select_{sel}.json', 'w'), indent=1)
