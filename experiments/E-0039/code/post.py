"""E-0039 post-processing: metrics.json, per_unit.jsonl, figure (byte gap of exact compensation) from results/cert/result.json."""
import json, os, sys, itertools
sys.path.insert(0, '/login2-data/leesangjun/SJ/actquant/search/tests/rloop')
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
res = json.load(open(os.path.join(R, 'cert', 'result.json')))
assert res['path'] == 'empty_support_certificate' and res['fixture']['pass']
b = res['bounds']
json.dump({'macro_delta_lower_pp': {'compound_vs_repaired': [b['macro_delta_lower_pp']]},
           'macro_delta_upper_pp': {'compound_vs_repaired': [b['macro_delta_upper_pp']]}}, open(os.path.join(R, 'metrics.json'), 'w'), indent=1)
with open(os.path.join(R, 'per_unit.jsonl'), 'w') as f:
    for m in ('macro_delta_lower_pp', 'macro_delta_upper_pp'):
        f.write(json.dumps(dict(metric=m, group='compound_vs_repaired', unit='seed-119-locked-pick-pair', value=b[m], split='eval',
                                basis='empty_support_certificate')) + '\n')
# figure: for each upgrade delta, the closest reachable sum of <=4 cache decreases (value relaxation, superset of slot-distinct sums)
import csv, e0013_frame as F
csv.field_size_limit(10 ** 9)
cfg = F.load_cfg(); rows = list(csv.DictReader(open('/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv')))
inc = json.loads(next(r for r in rows if r['idx'] == res['incumbent']['idx'])['arch_json'])
vals = set()
for tg in 'kv':
    for l in range(36):
        c0 = F.kv_cost(cfg, tg, inc['q'][tg][l][0], inc['q'][tg][l][1], inc['p'][tg][l])
        for (bb, g) in F.KV_BITS_GS:
            for p in F.PRUNE:
                d = c0 - F.kv_cost(cfg, tg, bb, g, p)
                if d > 0: vals.add(d)
fr = {0}; reach = set()
for k in range(4): fr = {x + v for x in fr for v in vals}; reach |= fr
gap = {}
for dw in (524288, 2097152, 6291456):
    gap[dw] = min(abs(x - dw) for x in reach)
json.dump(dict(closest_gap_bytes={str(k): v for k, v in gap.items()}, n_reachable=len(reach), max_single_decrease=max(vals)), open(os.path.join(R, 'cert', 'closest_gap.json'), 'w'), indent=1)
os.makedirs(os.path.join(R, 'figures'), exist_ok=True)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
sl = [r['final_slack_to_target'] for r in res['ordinary_schedule']]
ax.bar([f'+{k // 1024} KiB\nupgrade' for k in gap], list(gap.values()), color='tab:blue', label='compound: closest |sum of <=4 cache decreases - upgrade|')
ax.set_yscale('log')
for i, v in enumerate(gap.values()): ax.text(i, v * 1.15, f'{v} B', ha='center', fontsize=8)
ax.scatter([3.0] * len(sl), sl, color='tab:orange', zorder=3, label='repaired ordinary proposals: bytes below target (8)')
ax.set_xticks(list(range(3)) + [3.0]); ax.set_xticklabels([f'+{k // 1024} KiB\nupgrade' for k in gap] + ['repaired\narm'])
ax.set_ylabel('byte gap to exact balance (bytes, log scale)'); ax.set_title('E-0039: no exact compound balance exists (gap > 0 for all upgrades)', fontsize=9)
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(R, 'figures', 'balance_gap.png'), dpi=110)
open(os.path.join(R, 'figures.yaml'), 'w').write(
    "- file: figures/balance_gap.png\n  title: Exact byte balance is unreachable for every one-bit weight upgrade\n"
    "  caption: Blue bars = smallest distance (bytes, log scale) between each weight-upgrade size and any sum of up to four byte-decreasing cache changes from the 5.762 GiB s0le incumbent (relaxed, slots may repeat, so this is a lower bound on the true gap). Orange = remaining bytes below target for the 8 greedy-repaired ordinary proposals (seed 119).\n"
    "  how_to_read: Every blue bar is above zero, so no compound exchange exists and both arms keep the common incumbent; the repaired arm also never hits the target exactly.\n"
    "  claim: C-0135\n")
print(gap, len(reach))
