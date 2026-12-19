"""E-0172 p1: apply the frozen empty-history selector rule (results/lock/rule172.json) to out/ctl_{short,long}_<plan>_s{1,2}.jsonl.
statistic per plan = prompt-mean over the 512 prompts of the 2-seed mean of 'no </think> within 16,384' (= missing-exit share). Lower is better.
order = (statistic, Eq. 8, name). Paired SE of a difference = SE of the per-prompt difference of the 2-seed means (prompt-clustered, n-1). 'Separable' = runner-up minus best >= 2 x paired SE.
If not separable, the pick is the lowest-Eq. 8 plan in T = {p : stat_p - stat_best < 2 x paired SE(p, best)} and the result is flagged 'unseparated' (no pick by noise).
usage: select172.py [--partial] -> /SSD/actquant_rloop/E-0172/select172.json"""
import json, sys, math
E = '/SSD/actquant_rloop/E-0172'; pool = json.load(open(f'{E}/plans/pool172.json')); C = list(pool); eq8 = {c: pool[c]['eq8'] for c in C}
miss = {c: {} for c in C}; nrow = {c: 0 for c in C}
for c in C:
    for s in (1, 2):
        for part in ('short', 'long'):
            try:
                for l in open(f'{E}/out/ctl_{part}_{c}_s{s}.jsonl'):
                    r = json.loads(l); miss[c].setdefault(r['idx'], {})[s] = 0 if r['think_end'] else 1; nrow[c] += 1
            except FileNotFoundError: pass
ids = sorted(set.intersection(*[{i for i, v in miss[c].items() if len(v) == 2} for c in C])); print('prompts complete for all plans and both seeds:', len(ids))
if len(ids) < 512 and '--partial' not in sys.argv: sys.exit('incomplete')
f = {c: [sum(miss[c][i].values()) / 2 for i in ids] for c in C}; n = len(ids)
def pse(a, b):
    d = [x - y for x, y in zip(f[a], f[b])]; m = sum(d) / n; return m, math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
st = {c: sum(f[c]) / n for c in C}; order = sorted(C, key=lambda c: (round(st[c], 12), eq8[c], c)); best, run = order[0], order[1]
out = {c: dict(stat=st[c], missing_exit_count=int(round(st[c] * 2 * n)), of=2 * n, per_seed={s: sum(miss[c][i][s] for i in ids) / n for s in (1, 2)}, eq8=eq8[c], bytes=pool[c]['bytes'], vs_DB7=dict(zip(('diff', 'se'), pse(c, 'DB7'))), vs_runner_up=dict(zip(('diff', 'se'), pse(c, run) if c != run else (0.0, 0.0))), vs_best=dict(zip(('diff', 'se'), pse(c, best)))) for c in C}
d, se = pse(run, best); sep = d >= 2 * se
T = [c for c in C if c == best or (lambda m, s: (m < 2 * s))(*pse(c, best))]
pick = best if sep else sorted(T, key=lambda c: (eq8[c], c))[0]
res = dict(n_prompts=n, order=order, best=best, runner_up=run, gap=d, paired_se_best_vs_runner=se, separable=sep, tie_set=T, pick=pick, flag='separated' if sep else 'unseparated: pick = lowest Eq. 8 in tie set', plans=out)
json.dump(res, open(f'{E}/select172.json', 'w'), indent=1)
print(f"{'plan':7s} {'stat':8s} {'miss':>9s} {'s1':>7s} {'s2':>7s} {'dDB7':>8s} {'seDB7':>7s} {'dRun':>8s} {'seRun':>7s} {'Eq8':>8s}")
for c in order: o = out[c]; print(f"{c:7s} {o['stat']:.5f} {o['missing_exit_count']:4d}/{o['of']} {o['per_seed'][1]:.4f} {o['per_seed'][2]:.4f} {o['vs_DB7']['diff']:+.5f} {o['vs_DB7']['se']:.5f} {o['vs_runner_up']['diff']:+.5f} {o['vs_runner_up']['se']:.5f} {eq8[c]:8.4f}")
print('best', best, 'runner-up', run, 'gap', d, 'paired SE', se, 'separable', sep, 'tie set', T, 'PICK', pick)
