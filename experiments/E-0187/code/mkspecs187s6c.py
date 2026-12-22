"""mkspecs187s6c.py: step 6c specs from the 6b HX rows still open 4,096 tokens after the boundary."""
import json, glob
D = '/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0187/'; TE = 248069
H = sorted((r for f in glob.glob(D + 'out/s6/s6_[0-9][0-9].jsonl') for r in map(json.loads, open(f)) if r['meta']['arm'] == 'HX' and len(r['gen']) >= r['t_b'] + 4096 and TE not in r['gen'][r['t_b']:r['t_b'] + 4096]), key=lambda r: (r['t_b'], r['rid']))
print('open prefixes', len(H), 'items', len({r['group'] for r in H})); P = 8; n = 0
for b in range(0, len(H), P):
    R = []
    for r in H[b:b + P]:
        t = r['t_b'] + 4096; k = r['rid']; src = f'{k}_c_EX_s0'
        for s in (0, 1):
            for arm, sch in (('EX', [[1, ['stopq']]]), ('SW', [[t, ['f32_from:' + src]]]), ('ST', [[t, ['stopq']]]), ('HX', [])):
                R.append(dict(rid=f'{k}_c_{arm}_s{s}', group=r['group'], prompt_ids=r['prompt_ids'], hist=r['gen'][:t], kind='Q', t_b=t, actions=[], sched=sch, after='free', seed=720000 + 1000 * s + 10 * int(r['group'][-3:]) + r['meta']['s'], n_end=t + 4096,
                              klref=None if arm == 'EX' else f'{k}_c_EX_s{s}', meta=dict({m: r['meta'][m] for m in ('item', 'idx', 'task', 'gold')}, arm=arm, s=s, t=t, prefix=k)))
    json.dump(dict(plan='HX1017', rows=R), open(D + f'specs/s6_c{n:02d}.json', 'w')); n += 1
print('batches', n)
